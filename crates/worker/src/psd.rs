//! Phase 5B base-excited random vibration (power spectral density, PSD).
//!
//! A random vibration study shares the modal pipeline (validation, meshing, supports), extracts
//! up to `max_modes` natural modes of the supported structure with
//! [`fieldcraft_solver::solve_frequency`] and superposes them under a one-sided base-acceleration
//! PSD with [`fieldcraft_solver::solve_psd`] (full cross-modal correlation, Segalman–Preumont RMS
//! von Mises stress).
//!
//! The wire PSD table is in `[Hz, g²/Hz]`; FieldCraft takes SI `[Hz, (m/s²)²/Hz]`, so each
//! density is multiplied by `g₀² = 9.80665²`.
//!
//! Results:
//! - `surface_field.bin` (`FXSF` v2) has two frames: `1σ RMS` and `3σ Peak`, each with the RMS
//!   relative displacement vector, `von_mises_avg` (Pa), `disp_mag`, `disp_x/y/z` (m).
//! - `volume_field.bin` (`FXVF` v1) holds the `3σ Peak` field for section cuts.
//! - [`WirePsdSummary`] carries the input RMS acceleration (g), the 1σ / 3σ peaks, the modal
//!   frequencies and the modal RMS amplitudes; the summary's maxima and safety factor are the
//!   3σ values.
//!
//! Analytical oracle (J. W. Miles, J. Aeronaut. Sci. 21(11):753, 1954): a lightly damped mode
//! under white base noise `S₀` responds with `x_rms = √(π f S₀ / (4 ζ (2π f)⁴))`; a uniform
//! cantilever's first mode puts `Γ₁ φ₁(L) = 1.566` of it at the tip (Chopra, *Dynamics of
//! Structures*, 5th ed., §16.3).

use std::f64::consts::PI;
use std::time::Instant;

use fieldcraft_solver::{FrequencyOptions, FrequencyResult, Mode, PsdDamping, PsdInput, PsdInterpolation, PsdResult, solve_frequency, solve_psd};
use fx_sim_wire::{
    FieldLocation, PROTOCOL_VERSION, SurfaceFrame, WireAnalysisType, WireBodySummary, WireJob, WirePsdSummary, WireResultSummary, WireStage,
    WireSurfaceField, WireVolumeField,
};

use crate::assembly::{Assembly, BodyLayout};
use crate::errors::WorkerError;
use crate::joint_check;
use crate::oracles::{self, Check, OracleResult};
use crate::{
    Prepared, ProgressSink, SolveOutput, SurfaceMesh, active_constraints, build_box_geometry_mm, diagnostics, label_index, modal, scalar_field,
    solver_limits, surface_tie_warnings, validate_common, vec3_norm, volume_field, vtu, worker_info,
};

/// Name of the FieldCraft frequency step of a random vibration study.
pub const PSD_STEP: &str = "psd_modes";
/// Warning added when a random vibration job carries static loads.
pub const LOADS_IGNORED_WARNING: &str = "Static loads are ignored during random vibration analysis";
/// Most modes one random vibration study may superpose.
pub const MAX_PSD_MODES: u32 = 60;
/// Standard gravity `g₀` (m/s²): converts `g²/Hz` to `(m/s²)²/Hz` and `m/s²` to `g`.
pub const G0: f64 = 9.806_65;
/// Most breakpoints a PSD table may have (FieldCraft's own cap).
pub const MAX_PSD_POINTS: usize = fieldcraft_solver::psd::MAX_PSD_POINTS;
/// Label of the 1σ surface frame.
pub const FRAME_1SIGMA: &str = "1σ RMS";
/// Label of the 3σ surface frame.
pub const FRAME_3SIGMA: &str = "3σ Peak";

/// The settings of a random vibration study.
#[derive(Debug, Clone, PartialEq)]
pub struct PsdSettings {
    pub direction: [f64; 3],
    pub damping_ratio: f64,
    /// `[Hz, g²/Hz]`, as on the wire.
    pub psd_table: Vec<[f64; 2]>,
    pub log_log: bool,
    pub max_modes: u32,
}

impl PsdSettings {
    /// The settings of a [`WireAnalysisType::RandomVibration`] study.
    pub fn of(analysis: &WireAnalysisType) -> Result<Self, WorkerError> {
        match analysis {
            WireAnalysisType::RandomVibration { direction, damping_ratio, psd_table, log_log, max_modes } => Ok(PsdSettings {
                direction: *direction,
                damping_ratio: *damping_ratio,
                psd_table: psd_table.clone(),
                log_log: *log_log,
                max_modes: *max_modes,
            }),
            _ => Err(WorkerError::Internal("random vibration settings of a study that is not a random vibration".into())),
        }
    }

    /// The PSD table in SI `[Hz, (m/s²)²/Hz]`.
    pub fn si_table(&self) -> Vec<[f64; 2]> {
        self.psd_table.iter().map(|&[f, s]| [f, s * G0 * G0]).collect()
    }

    /// FieldCraft's PSD input.
    pub fn input(&self) -> PsdInput {
        PsdInput {
            direction: self.direction,
            damping: PsdDamping::Uniform(self.damping_ratio),
            table: self.si_table(),
            interpolation: if self.log_log { PsdInterpolation::LogLog } else { PsdInterpolation::Linear },
            max_modes: usize::try_from(self.max_modes).ok(),
        }
    }

    fn shaking(&self) -> joint_check::Shaking<'_> {
        joint_check::Shaking { table: &self.psd_table, log_log: self.log_log, damping: self.damping_ratio }
    }
}

/// The checks of a random vibration study before meshing: the common checks, the PSD settings,
/// every body's density and at least one (mechanical) support for the base to shake.
pub fn validate_psd_job(job: &WireJob, asm: &Assembly<'_>, s: &PsdSettings) -> Result<(), WorkerError> {
    validate_common(job, asm)?;
    let owner = Some("analysis");
    if !(1..=MAX_PSD_MODES).contains(&s.max_modes) {
        return Err(WorkerError::invalid_hint(
            owner,
            format!("a random vibration study superposes 1 to {MAX_PSD_MODES} modes, but {} were asked for", s.max_modes),
            format!("Ask for between 1 and {MAX_PSD_MODES} modes."),
        ));
    }
    if !(s.damping_ratio.is_finite() && s.damping_ratio > 0.0 && s.damping_ratio < 1.0) {
        return Err(WorkerError::invalid_hint(
            owner,
            format!("the modal damping ratio must lie strictly between 0 and 1, got {}", s.damping_ratio),
            "Use a damping ratio such as 0.02 (2% of critical).",
        ));
    }
    if !s.direction.iter().all(|c| c.is_finite()) || vec3_norm(s.direction) == 0.0 {
        return Err(WorkerError::invalid_hint(
            owner,
            "the base-excitation direction must be a finite, non-zero vector",
            "Give the direction the base shakes in, such as [0, 0, 1].",
        ));
    }
    validate_table(&s.psd_table)?;
    for body in &asm.bodies {
        let m = body.material;
        if !m.density_kg_m3.is_some_and(|d| d.is_finite() && d > 0.0) {
            return Err(WorkerError::invalid_hint(
                Some(&m.name),
                format!("a random vibration study needs the material's mass, but material '{}' has no positive density", m.name),
                format!("Give material '{}' a positive density (kg/m³).", m.name),
            ));
        }
    }
    if active_constraints(job).is_empty() {
        return Err(WorkerError::invalid_hint(
            owner,
            "a random vibration study shakes the structure through its supports, but it has none",
            "Fix the faces that are mounted on the shaking base.",
        ));
    }
    Ok(())
}

/// A PSD table: 2 to [`MAX_PSD_POINTS`] breakpoints with finite frequencies `>= 0` that strictly
/// increase, finite densities `>= 0` and some density above zero.
pub fn validate_table(table: &[[f64; 2]]) -> Result<(), WorkerError> {
    let owner = Some("analysis");
    let hint = "Give the base PSD as [frequency Hz, density g²/Hz] pairs in increasing frequency, such as [[20, 0.01], [2000, 0.01]].";
    if !(2..=MAX_PSD_POINTS).contains(&table.len()) {
        return Err(WorkerError::invalid_hint(owner, format!("the PSD table needs 2 to {MAX_PSD_POINTS} breakpoints, got {}", table.len()), hint));
    }
    let mut previous: Option<f64> = None;
    for (k, &[f, psd]) in table.iter().enumerate() {
        if !(f.is_finite() && f >= 0.0) {
            return Err(WorkerError::invalid_hint(
                owner,
                format!("PSD breakpoint {} has frequency {f}; it must be a finite number >= 0 Hz", k + 1),
                hint,
            ));
        }
        if !(psd.is_finite() && psd >= 0.0) {
            return Err(WorkerError::invalid_hint(
                owner,
                format!("PSD breakpoint {} has density {psd}; it must be a finite number >= 0 g²/Hz", k + 1),
                hint,
            ));
        }
        if previous.is_some_and(|p| f <= p) {
            return Err(WorkerError::invalid_hint(
                owner,
                format!("the PSD frequencies must strictly increase (breakpoint {} at {f} Hz)", k + 1),
                hint,
            ));
        }
        previous = Some(f);
    }
    if table.iter().all(|p| p[1] == 0.0) {
        return Err(WorkerError::invalid_hint(owner, "every density of the PSD table is zero, so nothing shakes", hint));
    }
    Ok(())
}

/// Per mesh node (0-based; mesh node `i` is solver label `i + 1`): the values of `per_label`
/// (in `labels` order), zero where the solve has none.
fn per_mesh_node<T: Copy + Default>(n: usize, labels: &[u32], per_label: &[T]) -> Vec<T> {
    let index = label_index(labels);
    (0..n).map(|i| u32::try_from(i + 1).ok().and_then(|l| index.get(&l)).and_then(|&k| per_label.get(k)).copied().unwrap_or_default()).collect()
}

/// Peak of `values`, or `NaN` when any entry is non-finite so missing/corrupt stress is never
/// mistaken for zero stress.
pub(crate) fn slice_peak_or_nan(values: &[f64]) -> f64 {
    if values.iter().any(|v| !v.is_finite()) { f64::NAN } else { values.iter().copied().fold(0.0, f64::max) }
}

/// Per-body 3σ displacement, 3σ von Mises stress and safety factor for a multi-body PSD study
/// (empty for a single body).
fn nodal_body_summaries(layout: &BodyLayout, disp_mag: &[f64], von_mises: &[f64]) -> Vec<WireBodySummary> {
    if !layout.is_multi() {
        return Vec::new();
    }
    layout
        .ids
        .iter()
        .enumerate()
        .map(|(b, id)| {
            let nodes = layout.node_ranges.get(b).cloned().unwrap_or(0..0);
            let max_u = disp_mag.get(nodes.clone()).map_or(0.0, finite_max);
            let max_vm = von_mises.get(nodes.clone()).map_or(f64::NAN, slice_peak_or_nan);
            let yield_pa = layout.materials.get(b).and_then(|m| m.yield_pa);
            WireBodySummary {
                id: id.clone(),
                node_count: nodes.len(),
                element_count: layout.elem_ranges.get(b).map_or(0, |r| r.len()),
                max_displacement_m: max_u,
                max_von_mises_pa: max_vm,
                min_safety_factor: crate::body_safety_factor(yield_pa, max_vm),
                min_temperature_c: None,
                max_temperature_c: None,
            }
        })
        .collect()
}

/// A surface frame from per-mesh-node displacement vectors and von Mises stress.
pub fn nodal_frame(surface: &SurfaceMesh, label: &str, displacement: &[[f64; 3]], von_mises: &[f64]) -> SurfaceFrame {
    let at = |n: u32| n as usize;
    let u: Vec<[f64; 3]> = surface.mesh_node.iter().map(|&n| displacement.get(at(n)).copied().unwrap_or_default()).collect();
    let mag: Vec<f32> = u.iter().map(|v| vec3_norm(*v) as f32).collect();
    let vm: Vec<f32> = surface.mesh_node.iter().map(|&n| von_mises.get(at(n)).copied().unwrap_or(0.0) as f32).collect();
    let comp = |c: usize| u.iter().map(|v| v[c] as f32).collect::<Vec<f32>>();
    let max_displacement_m = mag.iter().copied().filter(|v| v.is_finite()).fold(0.0, f32::max);
    SurfaceFrame {
        label: label.to_string(),
        displacements_m: u.iter().map(|v| v.map(|c| c as f32)).collect(),
        max_displacement_m,
        fields: vec![
            scalar_field(volume_field::VON_MISES, "Pa", FieldLocation::Node, vm),
            scalar_field(volume_field::DISP_MAG, "m", FieldLocation::Node, mag),
            scalar_field("disp_x", "m", FieldLocation::Node, comp(0)),
            scalar_field("disp_y", "m", FieldLocation::Node, comp(1)),
            scalar_field("disp_z", "m", FieldLocation::Node, comp(2)),
        ],
        value: None,
        sample_index: None,
    }
}

fn finite_max(values: &[f64]) -> f64 {
    values.iter().copied().filter(|v| v.is_finite()).fold(0.0, f64::max)
}

/// The superposed modes' parts of the response.
fn mode_parts<'a>(settings: &PsdSettings, freq: &'a FrequencyResult, res: &PsdResult) -> Vec<joint_check::ModePart<'a>> {
    // The superposed modes are the elastic ones: any rigid ones come first.
    let superposed = freq.modes.iter().take(settings.max_modes as usize);
    let rigid = superposed.len().saturating_sub(res.modal_rms.len());
    let participation = |mode: &Mode| mode.participation.iter().zip(res.direction).map(|(p, d)| p * d).sum::<f64>();
    let part = |(mode, rms): (&'a Mode, &f64)| joint_check::ModePart {
        amplitude: rms * participation(mode).signum(),
        eigenvalue: mode.eigenvalue,
        shape: &mode.shape,
    };
    superposed.skip(rigid).zip(&res.modal_rms).map(part).collect()
}

/// Share of the counted modes' inertia force above which the force of the mass no counted mode
/// carries is reported. That force follows the base and hardly keeps step with the resonances, so
/// the two add as squares: at 0.3 the total grows by 4%.
const LEFT_OUT_WARN_REL: f64 = 0.30;

/// The highest frequency (Hz) at which the table still shakes the base.
fn highest_shaken_hz(table: &[[f64; 2]]) -> f64 {
    let last = table.iter().rposition(|p| p[1] > 0.0);
    last.and_then(|i| table.get(i + 1).or_else(|| table.get(i))).map_or(0.0, |p| p[0])
}

/// What the response leaves out: resonances between the highest counted mode and the top of the
/// PSD, and the force of the mass that no counted mode carries, `(M − Σ Γᵢ²) a_rms`, against the
/// counted modes' own, `√Σ (Γᵢ ωᵢ² q_rms,i)²`.
fn left_out_warnings(settings: &PsdSettings, freq: &FrequencyResult, res: &PsdResult, parts: &[joint_check::ModePart<'_>]) -> Vec<String> {
    let along = |v: &[f64; 3]| v.iter().zip(res.direction).map(|(x, d)| x * d).sum::<f64>();
    let counted = settings.max_modes as usize;
    let highest = freq.modes.iter().take(counted).map(|m| m.frequency).filter(|f| f.is_finite()).fold(0.0, f64::max);
    let top = highest_shaken_hz(&settings.psd_table);
    let more = if settings.max_modes < MAX_PSD_MODES {
        format!("Raise the number of modes (up to {MAX_PSD_MODES})")
    } else {
        "This is the most modes a study can combine, so limit the input to the frequencies that matter or check the part another way".to_string()
    };
    let mut out = Vec::new();
    if freq.modes.len() >= counted && highest < top {
        out.push(format!(
            "The {counted} modes combined reach only {highest:.0} Hz, but the shaking goes up to {top:.0} Hz. Resonances above {highest:.0} Hz are left out, so displacement and stress may be too low. {more}."
        ));
    }
    let mass: f64 = freq.total_mass_axis.iter().zip(res.direction).map(|(m, d)| m * d * d).sum();
    let carried: f64 = freq.modes.iter().take(counted).map(|m| along(&m.participation).powi(2)).sum();
    let missing = (mass - carried).max(0.0);
    let resonant = freq
        .modes
        .iter()
        .take(counted)
        .skip(counted.min(freq.modes.len()).saturating_sub(parts.len()))
        .zip(&res.modal_rms)
        .map(|(m, rms)| (along(&m.participation) * m.eigenvalue * rms).powi(2))
        .sum::<f64>()
        .sqrt();
    let rigid = missing * res.input_rms_acceleration;
    if mass > 0.0 && rigid > LEFT_OUT_WARN_REL * resonant {
        let force = if rigid > resonant {
            "more force than was counted".to_string()
        } else {
            format!("a force of about {:.0}% of the one counted", 100.0 * rigid / resonant)
        };
        out.push(format!(
            "{:.0}% of the mass moves with modes that were not combined. It would add {force}, so displacement and stress may be too low. {more}.",
            100.0 * missing / mass
        ));
    }
    out
}

/// Solve a prepared random vibration study: the modes, their PSD superposition, the 1σ / 3σ
/// fields and the summary.
pub fn solve_psd_job(job: &WireJob, prepared: Prepared, progress: ProgressSink<'_>) -> Result<SolveOutput, WorkerError> {
    let Prepared { qmesh, model, mut warnings, mesh_elapsed_ms, cad_volume_error_rel, layout, tie_names, tie_mortar_weights, dual_ties, .. } =
        prepared;
    let settings = PsdSettings::of(&job.analysis)?;
    progress(WireStage::Solving, "Extracting natural frequencies", 0.5);
    let solve_start = Instant::now();
    let (limits, threads) = solver_limits(job);
    let freq = fieldcraft_parallel::with_threads(threads, || solve_frequency(&model, Some(PSD_STEP), &FrequencyOptions::default(), &limits))?;
    warnings.extend(freq.warnings.iter().cloned());
    surface_tie_warnings(&mut warnings, &tie_names);
    progress(WireStage::Solving, "Superposing the modes under the base PSD", 0.7);
    let input = settings.input();
    let res = fieldcraft_parallel::with_threads(threads, || solve_psd(&model, &freq, &input, &limits))?;
    let solve_elapsed_ms = solve_start.elapsed().as_millis() as u64;
    warnings.extend(res.warnings.iter().cloned());
    let modes = mode_parts(&settings, &freq, &res);
    warnings.extend(left_out_warnings(&settings, &freq, &res, &modes));
    let dual = joint_check::DualTies { ties: &dual_ties, names: &tie_names, weights: &tie_mortar_weights };
    warnings.extend(fieldcraft_parallel::with_threads(threads, || {
        joint_check::mode_warnings(&dual, &model, PSD_STEP, &qmesh, &modes, &settings.shaking(), &limits)
    })?);

    progress(WireStage::RecoveringStress, "Recovering 1σ and 3σ fields", 0.85);
    let n = qmesh.points.len();
    let disp_1 = per_mesh_node(n, &res.nodes, &res.displacement_1sigma);
    let disp_3 = per_mesh_node(n, &res.nodes, &res.displacement_3sigma);
    let vm_1 = per_mesh_node(n, &res.nodes, &res.von_mises_1sigma);
    let vm_3 = per_mesh_node(n, &res.nodes, &res.von_mises_3sigma);
    let mag_3 = per_mesh_node(n, &res.nodes, &res.displacement_mag_3sigma);

    let surface = SurfaceMesh::new(&qmesh);
    let frames = vec![nodal_frame(&surface, FRAME_1SIGMA, &disp_1, &vm_1), nodal_frame(&surface, FRAME_3SIGMA, &disp_3, &vm_3)];
    let surface_max_von_mises_pa = frames
        .last()
        .and_then(|f| f.fields.first())
        .map_or(0.0, |f| f.values.iter().copied().filter(|v| v.is_finite()).fold(0.0f32, f32::max) as f64);
    let surface_field: WireSurfaceField = surface.into_field(&layout.faces, frames);
    let volume_field: Option<WireVolumeField> = volume_field::or_warn(
        volume_field::build(&qmesh, &disp_3, &[(volume_field::VON_MISES, &vm_3), (volume_field::DISP_MAG, &mag_3)]),
        &mut warnings,
    );
    let volume_vtu = if job.export_volume_vtu {
        let mag_1 = per_mesh_node(n, &res.nodes, &res.displacement_mag_1sigma);
        let component = |c: usize| disp_3.iter().map(|u| u[c]).collect::<Vec<f64>>();
        let (dx, dy, dz) = (component(0), component(1), component(2));
        Some(vtu::psd_volume_vtu(
            &qmesh,
            &disp_3,
            &[
                (volume_field::VON_MISES, &vm_3),
                (volume_field::DISP_MAG, &mag_3),
                ("disp_x", &dx),
                ("disp_y", &dy),
                ("disp_z", &dz),
                ("von_mises_1sigma_pa", &vm_1),
                ("disp_mag_1sigma_m", &mag_1),
            ],
            &layout.cell_body_ids(),
        )?)
    } else {
        None
    };

    let modal_frequencies_hz: Vec<f64> =
        freq.modes.iter().take(settings.max_modes as usize).map(|m| m.frequency).filter(|f| *f >= modal::RIGID_BODY_HZ).collect();
    let psd = WirePsdSummary {
        direction: res.direction,
        modes_used: res.modes_used,
        input_rms_g: res.input_rms_acceleration / G0,
        max_disp_1sigma_m: finite_max(&res.displacement_mag_1sigma),
        max_disp_3sigma_m: finite_max(&res.displacement_mag_3sigma),
        max_von_mises_1sigma_pa: finite_max(&res.von_mises_1sigma),
        max_von_mises_3sigma_pa: finite_max(&res.von_mises_3sigma),
        modal_frequencies_hz,
        modal_rms: res.modal_rms.clone(),
    };
    let body_summaries = nodal_body_summaries(&layout, &mag_3, &vm_3);
    let min_safety_factor = if layout.is_multi() {
        crate::complete_safety_factor(body_summaries.iter().map(|b| (b.id.as_str(), b.max_von_mises_pa, b.min_safety_factor)), &mut warnings)
    } else {
        crate::body_safety_factor(job.material.yield_pa, psd.max_von_mises_3sigma_pa)
    };
    let summary = WireResultSummary {
        protocol_version: PROTOCOL_VERSION,
        job_id: job.job_id.clone(),
        study_id: job.study_id.clone(),
        node_count: n,
        element_count: qmesh.elements.len(),
        dof_count: freq.stats.dofs,
        equation_count: freq.stats.equations,
        factor_entries: freq.stats.factor_entries,
        mesh_volume_m3: qmesh.report.volume,
        cad_volume_error_rel,
        min_scaled_jacobian: qmesh.report.output.min_scaled_jacobian,
        straightened_edges: qmesh.report.straightened,
        unsnapped_vertices: qmesh.report.unsnapped,
        max_displacement_m: psd.max_disp_3sigma_m,
        max_von_mises_pa: psd.max_von_mises_3sigma_pa,
        min_safety_factor,
        applied_force_n: [0.0; 3],
        reaction_force_n: [0.0; 3],
        equilibrium_error_rel: 0.0,
        strain_energy_j: 0.0,
        mesh_elapsed_ms,
        solve_elapsed_ms,
        warnings,
        notes: Vec::new(),
        surface_field_file: Some("surface_field.bin".into()),
        surface_max_von_mises_pa,
        stress_is_nodal_averaged: true,
        worker_fingerprint: worker_info().cache_fingerprint(),
        mesh_quality: Some(diagnostics::mesh_quality(&qmesh)),
        stress_jump: None,
        volume_vtu_file: None,
        modal: Some(modal::modal_summary(&freq)),
        buckling: None,
        body_summaries,
        thermal: None,
        nonlinear: None,
        transient_thermal: None,
        harmonic: None,
        fatigue: None,
        volume_field_file: None,
        topology: None,
        drop_test: None,
        psd: Some(psd),
        cfd: None,
        equilibrium_force_residual_n: None,
        equilibrium_force_scale_n: None,
        moment_equilibrium_error_rel: None,
        moment_equilibrium_residual_n_m: None,
    };
    Ok(SolveOutput { summary, surface_field, volume_vtu: volume_vtu.map(String::into_bytes), volume_field })
}

// ---------------------------------------------------------------- analytical oracle

/// White-noise base PSD of the oracle (g²/Hz) and its band (Hz).
pub const ORACLE_S0_G2_HZ: f64 = 0.01;
pub const ORACLE_BAND_HZ: (f64, f64) = (20.0, 1000.0);
/// Damping ratio of the oracle.
pub const ORACLE_ZETA: f64 = 0.02;
/// `Γ₁ φ₁(L)` of a uniform clamped–free beam's first mode (mass-normalized).
pub const CANTILEVER_TIP_PARTICIPATION: f64 = 1.566;

/// Miles' RMS relative displacement `√(π f S₀ / (4 ζ ω⁴))` (m) of a mode at `f_hz` under white
/// base noise `s0_si` ((m/s²)²/Hz).
pub fn miles_rms_m(f_hz: f64, s0_si: f64, zeta: f64) -> f64 {
    let omega = 2.0 * PI * f_hz;
    (PI * f_hz * s0_si / (4.0 * zeta * omega.powi(4))).sqrt()
}

/// The `200 × 10 × 10 mm` steel cantilever (clamped at `X_MIN`) shaken along `y` by white base
/// noise of `0.01 g²/Hz` from 20 to 1000 Hz, 2% damping, 10 modes.
pub fn psd_cantilever_job() -> WireJob {
    let mut job = oracles::job(
        "oracle-psd-cantilever",
        build_box_geometry_mm(modal::BAR_L_M * 1e3, modal::BAR_B_M * 1e3, modal::BAR_H_M * 1e3),
        oracles::mesh(0.004),
        vec![oracles::fixed("Clamp", &["X_MIN"])],
        Vec::new(),
    );
    job.analysis = WireAnalysisType::RandomVibration {
        direction: [0.0, 1.0, 0.0],
        damping_ratio: ORACLE_ZETA,
        psd_table: vec![[ORACLE_BAND_HZ.0, ORACLE_S0_G2_HZ], [ORACLE_BAND_HZ.1, ORACLE_S0_G2_HZ]],
        log_log: true,
        max_modes: 10,
    };
    job
}

/// Gate 14 (2): the PSD cantilever's input RMS, its 3σ = 3 × 1σ fields, the tip's 1σ RMS
/// displacement against Miles' first-mode estimate and the `FXSF` / `FXVF` round trips.
pub fn psd_cantilever_oracle() -> OracleResult<Vec<Check>> {
    let job = psd_cantilever_job();
    let out = crate::SimBackend::solve(&crate::FieldCraftBackend, &job, &mut crate::no_progress())?;
    psd_cantilever_checks(&out)
}

/// The largest relative error of the 1σ von Mises stress on the shaken faces, between 15% and 60%
/// of the length, against the first mode's bending stress `E (h/2) |ψ''(x)| Γ₁ q₁`, where
/// `ψ'' = β² (cosh βx + cos βx − σ (sinh βx + sin βx))` and `q₁` is Miles' response. The second
/// mode lies above the band and adds under 0.2% there.
fn bending_stress_error(surface: &WireSurfaceField, young_pa: f64, miles_m: f64) -> OracleResult<f64> {
    let frame = surface.frames.first().ok_or("no 1σ frame")?;
    let vm = frame.fields.iter().find(|f| f.name == volume_field::VON_MISES).ok_or("no 1σ stress")?;
    let low = |axis: usize| surface.positions_m.iter().map(|p| f64::from(p[axis])).fold(f64::INFINITY, f64::min);
    let (x0, y0) = (low(0), low(1));
    let bl = modal::BETA1_CLAMPED_FREE;
    let beta = bl / modal::BAR_L_M;
    let sigma = (bl.cosh() + bl.cos()) / (bl.sinh() + bl.sin());
    let gamma = 2.0 * sigma / bl;
    let (mut worst, mut seen) = (0.0_f64, 0_usize);
    for (p, &got) in surface.positions_m.iter().zip(&vm.values) {
        let (x, y) = (f64::from(p[0]) - x0, f64::from(p[1]) - y0);
        let on_face = y.abs() < 1e-6 || (y - modal::BAR_H_M).abs() < 1e-6;
        if !on_face || !(0.15..=0.6).contains(&(x / modal::BAR_L_M)) {
            continue;
        }
        let bx = beta * x;
        let curvature = beta * beta * (bx.cosh() + bx.cos() - sigma * (bx.sinh() + bx.sin())) * gamma * miles_m;
        let expected = young_pa * 0.5 * modal::BAR_H_M * curvature;
        worst = worst.max((f64::from(got) / expected - 1.0).abs());
        seen += 1;
    }
    if seen < 20 { Err("too few surface points on the shaken faces".into()) } else { Ok(worst) }
}

pub fn psd_cantilever_checks(out: &SolveOutput) -> OracleResult<Vec<Check>> {
    let p = out.summary.psd.as_ref().ok_or("the random vibration study wrote no PSD summary")?;
    let f1 = p.modal_frequencies_hz.first().copied().ok_or("no elastic mode was extracted")?;
    let (lo, hi) = ORACLE_BAND_HZ;
    let input_rms_g = (ORACLE_S0_G2_HZ * (hi - lo)).sqrt();
    let s0_si = ORACLE_S0_G2_HZ * G0 * G0;
    let miles_tip = CANTILEVER_TIP_PARTICIPATION * miles_rms_m(f1, s0_si, ORACLE_ZETA);
    let surface = WireSurfaceField::from_bytes(&out.surface_field.to_bytes()?)?;
    let stress_error = bending_stress_error(&surface, psd_cantilever_job().material.young_pa, miles_rms_m(f1, s0_si, ORACLE_ZETA))?;
    let frames_ok = surface.frames.len() == 2
        && surface.frames.first().is_some_and(|f| f.label == FRAME_1SIGMA)
        && surface.frames.get(1).is_some_and(|f| f.label == FRAME_3SIGMA)
        && surface.frames.iter().all(|f| f.fields.iter().any(|x| x.name == volume_field::VON_MISES));
    let volume = WireVolumeField::from_bytes(&out.volume_field.as_ref().ok_or("no volume field")?.to_bytes()?)?;
    let volume_ok = volume.field(volume_field::VON_MISES).is_some() && volume.field(volume_field::DISP_MAG).is_some();
    let rel = |a: f64, b: f64| ((a - b) / b.abs().max(f64::MIN_POSITIVE)).abs();
    Ok(vec![
        Check::new("input RMS acceleration (g) vs √(S₀ Δf) = 3.1305", p.input_rms_g, input_rms_g, 0.005),
        Check::at_most("|max disp 3σ / (3 × 1σ) − 1|", rel(p.max_disp_3sigma_m, 3.0 * p.max_disp_1sigma_m), 1e-6),
        Check::at_most("|max σ_vm 3σ / (3 × 1σ) − 1|", rel(p.max_von_mises_3sigma_pa, 3.0 * p.max_von_mises_1sigma_pa), 1e-6),
        Check::new("1σ tip displacement (m) vs Miles 1.566·√(π f₁ S₀ / 4ζω₁⁴)", p.max_disp_1sigma_m, miles_tip, 0.02),
        Check::at_least("modes superposed", p.modes_used as f64, 2.0),
        Check::at_most("largest |1σ bending stress / first mode's exact − 1| on the shaken faces", stress_error, 0.05),
        Check::new("FXSF v2 frames '1σ RMS' and '3σ Peak' decode", f64::from(u8::from(frames_ok)), 1.0, 0.0),
        Check::new("FXVF v1 3σ field decodes", f64::from(u8::from(volume_ok)), 1.0, 0.0),
    ])
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;
    use crate::{FieldCraftBackend, SimBackend, no_progress};
    use fx_sim_wire::{WireErrorCode, WireLoad};

    fn assert_checks(checks: &[Check]) {
        for c in checks {
            println!("{}", c.line());
        }
        for c in checks {
            assert!(c.passes(), "{}", c.line());
        }
    }

    fn refused(job: &WireJob) -> fx_sim_wire::WireError {
        match FieldCraftBackend.solve(job, &mut no_progress()) {
            Ok(_) => panic!("the job solved"),
            Err(e) => e.to_wire(),
        }
    }

    fn with(mut job: WireJob, edit: impl FnOnce(&mut WireAnalysisType)) -> WireJob {
        edit(&mut job.analysis);
        job
    }

    #[test]
    fn psd_cantilever_matches_miles() {
        let out = FieldCraftBackend.solve(&psd_cantilever_job(), &mut no_progress()).expect("psd solves");
        let p = out.summary.psd.clone().expect("psd summary");
        println!("{p:?}");
        assert_checks(&psd_cantilever_checks(&out).expect("checks"));
        assert_eq!(out.summary.max_displacement_m, p.max_disp_3sigma_m);
        assert_eq!(out.summary.max_von_mises_pa, p.max_von_mises_3sigma_pa);
        let sf = out.summary.min_safety_factor.expect("steel has a yield stress");
        assert!((sf - 250e6 / p.max_von_mises_3sigma_pa).abs() < 1e-9 * sf);
        assert!(out.summary.modal.is_some());
        let left_out = |w: &String| w.contains("left out") || w.contains("not combined");
        assert!(!out.summary.warnings.iter().any(left_out), "{:?}", out.summary.warnings);
    }

    /// Too few modes for the band is said, and so is mass that no counted mode moves.
    #[test]
    fn what_the_modes_leave_out_is_said() {
        let said = |modes: u32, top: f64, direction: [f64; 3]| {
            let job = with(psd_cantilever_job(), |a| {
                if let WireAnalysisType::RandomVibration { max_modes, psd_table, direction: d, .. } = a {
                    (*max_modes, *d) = (modes, direction);
                    *psd_table = vec![[20.0, 0.01], [top, 0.01]];
                }
            });
            let warnings = FieldCraftBackend.solve(&job, &mut no_progress()).unwrap().summary.warnings;
            println!("{modes} modes to {top} Hz along {direction:?}: {warnings:?}");
            (warnings.iter().any(|w| w.contains("are left out")), warnings.iter().any(|w| w.contains("were not combined")))
        };
        // The second pair of bending modes is near 1280 Hz.
        assert!(said(2, 1000.0, [0.0, 1.0, 0.0]).0);
        assert_eq!(said(4, 1000.0, [0.0, 1.0, 0.0]), (false, false));
        assert!(said(4, 3000.0, [0.0, 1.0, 0.0]).0);
        // Along the bar the first four modes only bend: nothing counted moves its mass.
        assert_eq!(said(4, 1000.0, [1.0, 0.0, 0.0]), (false, true));
        assert_eq!(highest_shaken_hz(&[[20.0, 0.1], [50.0, 0.1], [80.0, 0.0], [90.0, 0.0]]), 80.0);
    }

    /// The modes' parts, combined as the check of bonded joints combines them, are the solver's
    /// own RMS stress at every node. The bar is 10 mm by 10.3 mm and shaken along the diagonal, so
    /// its two first bending modes are close and move partly together.
    #[test]
    fn the_modes_parts_make_up_the_whole_response() {
        use fieldcraft_solver::system::Mesh;
        let mut job = psd_cantilever_job();
        job.geometry = build_box_geometry_mm(modal::BAR_L_M * 1e3, modal::BAR_B_M * 1e3, 1.03 * modal::BAR_H_M * 1e3);
        if let WireAnalysisType::RandomVibration { direction, .. } = &mut job.analysis {
            *direction = [0.0, 1.0, 1.0];
        }
        let settings = PsdSettings::of(&job.analysis).unwrap();
        let model = crate::prepare_model(&job, &mut no_progress()).unwrap().model;
        let (limits, _) = solver_limits(&job);
        let freq = solve_frequency(&model, Some(PSD_STEP), &FrequencyOptions::default(), &limits).unwrap();
        let res = solve_psd(&model, &freq, &settings.input(), &limits).unwrap();
        let mesh = Mesh::new(&model, &model.resolve().unwrap(), limits.max_dofs).unwrap();
        let parts = mode_parts(&settings, &freq, &res);
        let hertz: Vec<f64> = parts.iter().map(|m| m.eigenvalue.sqrt() / (2.0 * PI)).collect();
        let together = settings.shaking().together(&hertz).unwrap();
        assert!(hertz[0] / hertz[1] > 0.95 && (0.3..0.9).contains(&together[0][1]), "{hertz:?} {together:?}");
        let stress = |m: &joint_check::ModePart<'_>| {
            let moved: Vec<[f64; 3]> = m.shape.iter().map(|u| u.map(|x| m.amplitude * x)).collect();
            crate::consistent::stresses(&mesh, &moved).unwrap().1
        };
        let stresses: Vec<Vec<[f64; 6]>> = parts.iter().map(stress).collect();
        let largest = finite_max(&res.von_mises_1sigma);
        let (mut off, mut independent) = (0.0_f64, 0.0_f64);
        for (n, solver) in res.von_mises_1sigma.iter().enumerate() {
            let here: Vec<(usize, [f64; 6])> = stresses.iter().enumerate().map(|(i, s)| (i, s[n])).collect();
            off = off.max((joint_check::rms_von_mises(&here, &together) - solver).abs() / largest);
            independent = independent.max((joint_check::rms_von_mises(&here, &[]) - solver).abs() / largest);
        }
        println!("off by {off:.2e}; as independent modes by {independent:.2e}");
        assert!(off < 1e-3, "{off}");
        assert!(independent > 0.05, "{independent}");
    }

    #[test]
    fn hostile_psd_settings_are_refused() {
        let cases: Vec<WireJob> = vec![
            with(psd_cantilever_job(), |a| {
                if let WireAnalysisType::RandomVibration { psd_table, .. } = a {
                    *psd_table = vec![[20.0, 0.01]];
                }
            }),
            with(psd_cantilever_job(), |a| {
                if let WireAnalysisType::RandomVibration { psd_table, .. } = a {
                    *psd_table = vec![[100.0, 0.01], [20.0, 0.01]];
                }
            }),
            with(psd_cantilever_job(), |a| {
                if let WireAnalysisType::RandomVibration { psd_table, .. } = a {
                    *psd_table = vec![[20.0, -0.01], [200.0, 0.01]];
                }
            }),
            with(psd_cantilever_job(), |a| {
                if let WireAnalysisType::RandomVibration { psd_table, .. } = a {
                    *psd_table = vec![[f64::NAN, 0.01], [200.0, 0.01]];
                }
            }),
            with(psd_cantilever_job(), |a| {
                if let WireAnalysisType::RandomVibration { psd_table, .. } = a {
                    *psd_table = vec![[20.0, 0.0], [200.0, 0.0]];
                }
            }),
            with(psd_cantilever_job(), |a| {
                if let WireAnalysisType::RandomVibration { damping_ratio, .. } = a {
                    *damping_ratio = 0.0;
                }
            }),
            with(psd_cantilever_job(), |a| {
                if let WireAnalysisType::RandomVibration { damping_ratio, .. } = a {
                    *damping_ratio = 1.0;
                }
            }),
            with(psd_cantilever_job(), |a| {
                if let WireAnalysisType::RandomVibration { max_modes, .. } = a {
                    *max_modes = 0;
                }
            }),
            with(psd_cantilever_job(), |a| {
                if let WireAnalysisType::RandomVibration { max_modes, .. } = a {
                    *max_modes = 61;
                }
            }),
            with(psd_cantilever_job(), |a| {
                if let WireAnalysisType::RandomVibration { direction, .. } = a {
                    *direction = [0.0; 3];
                }
            }),
            {
                let mut j = psd_cantilever_job();
                j.material.density_kg_m3 = None;
                j
            },
            {
                let mut j = psd_cantilever_job();
                j.constraints.clear();
                j
            },
        ];
        for job in &cases {
            let err = refused(job);
            assert_eq!(err.code, WireErrorCode::InvalidInput, "{err:?}");
        }
    }

    #[test]
    fn loads_are_ignored_with_one_warning() {
        let mut job = psd_cantilever_job();
        job.mesh = oracles::mesh(0.01);
        job.loads.push(WireLoad::Gravity { name: "g".into(), acceleration_m_s2: [0.0, 0.0, -9.81] });
        let out = FieldCraftBackend.solve(&job, &mut no_progress()).expect("solves");
        assert!(out.summary.warnings.iter().any(|w| w == LOADS_IGNORED_WARNING), "{:?}", out.summary.warnings);
    }

    #[test]
    fn wire_table_converts_to_si() {
        let s = PsdSettings::of(&psd_cantilever_job().analysis).expect("settings");
        let si = s.si_table();
        assert!((si[0][1] - 0.01 * G0 * G0).abs() < 1e-12);
        assert_eq!(si[1][0], 1000.0);
    }

    #[test]
    fn single_body_without_yield_does_not_warn_with_internal_id() {
        let mut job = psd_cantilever_job();
        job.mesh = oracles::mesh(0.01);
        job.material.yield_pa = None;
        let out = FieldCraftBackend.solve(&job, &mut no_progress()).expect("psd solves");
        assert!(out.summary.max_von_mises_pa > 0.0);
        assert!(out.summary.min_safety_factor.is_none());
        assert!(out.summary.body_summaries.is_empty());
        assert!(
            !out.summary.warnings.iter().any(|w| w.contains("yield strength") || w.contains("Body0")),
            "single-body study without yield strength should not emit assembly warning: {:?}",
            out.summary.warnings
        );
    }

    #[test]
    fn multibody_psd_withholds_safety_factor_when_stressed_body_lacks_yield() {
        let mut base = crate::tied::composite_bar_job();
        base.loads.clear();
        for body in &mut base.bodies {
            body.mesh = Some(oracles::mesh(0.008));
        }
        base.analysis = WireAnalysisType::RandomVibration {
            direction: [0.0, 1.0, 0.0],
            damping_ratio: ORACLE_ZETA,
            psd_table: vec![[ORACLE_BAND_HZ.0, ORACLE_S0_G2_HZ], [ORACLE_BAND_HZ.1, ORACLE_S0_G2_HZ]],
            log_log: true,
            max_modes: 6,
        };

        let full = FieldCraftBackend.solve(&base, &mut no_progress()).expect("full assembly psd solves");
        assert_eq!(full.summary.body_summaries.len(), 2);
        let sf0 = full.summary.body_summaries[0].min_safety_factor.expect("Steel has yield");
        let sf1 = full.summary.body_summaries[1].min_safety_factor.expect("Aluminium has yield");
        assert_eq!(full.summary.min_safety_factor, Some(sf0.min(sf1)));
        assert!(full.summary.body_summaries.iter().all(|b| b.max_displacement_m > 0.0 && b.max_von_mises_pa > 0.0));

        let mut missing = base;
        missing.bodies[1].material.yield_pa = None;
        let out = FieldCraftBackend.solve(&missing, &mut no_progress()).expect("missing-yield assembly psd solves");
        let s = &out.summary;
        assert_eq!(s.body_summaries.len(), 2);
        assert!(s.body_summaries[0].min_safety_factor.is_some());
        assert!(s.body_summaries[1].max_von_mises_pa > 0.0);
        assert!(s.body_summaries[1].min_safety_factor.is_none());
        assert!(s.min_safety_factor.is_none());
        assert!(
            s.warnings.iter().any(|w| w.contains("Aluminium") && w.contains("yield strength")),
            "expected warning naming Aluminium: {:?}",
            s.warnings
        );
    }
}
