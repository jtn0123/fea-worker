//! Phase 3A modal (natural frequency) analysis.
//!
//! A modal study shares the static pipeline's validation, CDT + curved Tet10 meshing, boundary
//! grouping and supports ([`crate::prepare_model`]), then solves a FieldCraft `Frequency` step
//! with [`fieldcraft_solver::solve_frequency`] (shift-inverted block Lanczos). A free or partly
//! supported body is valid: FieldCraft shifts below zero when the stiffness is singular, so its
//! rigid-body modes come out at (near) zero frequency instead of failing.
//!
//! Results:
//! - `surface_field.bin` (`FXSF` v2) carries one frame per mode, each shape scaled to unit peak
//!   surface amplitude (dimensionless), with `disp_mag`, `disp_x`, `disp_y`, `disp_z` fields.
//! - [`WireModalSummary`] carries frequencies, eigenvalues, participation factors and effective
//!   masses (A. K. Chopra, *Dynamics of Structures*, 5th ed., 2017, §13.2).
//! - `mesh.vtu`, when asked for, carries every mode shape on the whole volume mesh.
//!
//! Analytical oracles (Euler–Bernoulli beam, S. S. Rao, *Vibration of Continuous Systems*, 2nd
//! ed., 2019, §11.5): the natural frequencies of a uniform beam are
//! `f_n = (β_n L)² / (2 π L²) · √(E I / (ρ A))`, with `β_1 L = 1.87510407` clamped–free and
//! `β_1 L = 4.73004074` free–free.

use std::f64::consts::PI;
use std::time::Instant;

use fieldcraft_mesh::tet::QualityMesh;
use fieldcraft_solver::{FrequencyOptions, FrequencyResult, Mode, solve_frequency};
use fx_sim_wire::{
    FieldLocation, PROTOCOL_VERSION, SurfaceFrame, WireAnalysisType, WireConstraint, WireJob, WireModalSummary, WireModeInfo, WireResultSummary,
    WireStage, WireSurfaceField,
};

use crate::assembly::{Assembly, BodyLayout};
use crate::errors::WorkerError;
use crate::oracles::{Check, OracleResult};
use crate::{
    MODAL_STEP, Prepared, ProgressSink, SolveOutput, SurfaceMesh, build_box_geometry_mm, count_body_summaries, diagnostics, label_index, oracles,
    scalar_field, solver_limits, surface_tie_warnings, validate_common, vec3_norm, vtu, worker_info,
};

/// Warning added when a modal job carries static loads.
pub const LOADS_IGNORED_WARNING: &str = "Static loads are ignored during modal analysis";

/// Most modes one modal study may ask for.
pub const MAX_MODES: u32 = 64;

/// A mode below this frequency (Hz) is a rigid-body mode of a free or partly supported body.
pub const RIGID_BODY_HZ: f64 = 1e-2;

/// Below this total axis mass (kg) the effective mass ratio along that axis is reported as zero.
const MIN_AXIS_MASS_KG: f64 = 1e-18;

/// Checks of a modal job on top of [`validate_common`]: the mode count, the frequency range and
/// the density. The static six-motion support check is deliberately skipped.
pub fn validate_modal_job(job: &WireJob, asm: &Assembly<'_>, modes: u32, min_hz: Option<f64>, max_hz: Option<f64>) -> Result<(), WorkerError> {
    validate_common(job, asm)?;
    if !(1..=MAX_MODES).contains(&modes) {
        return Err(WorkerError::invalid_hint(
            Some("analysis"),
            format!("a modal analysis extracts 1 to {MAX_MODES} modes, but {modes} were asked for"),
            format!("Ask for between 1 and {MAX_MODES} modes."),
        ));
    }
    if let Some(lo) = min_hz
        && !(lo.is_finite() && lo >= 0.0)
    {
        return Err(WorkerError::invalid(Some("analysis"), format!("the lowest frequency must be a finite number >= 0 Hz, got {lo}")));
    }
    if let Some(hi) = max_hz
        && !(hi.is_finite() && hi > 0.0)
    {
        return Err(WorkerError::invalid(Some("analysis"), format!("the highest frequency must be a finite number > 0 Hz, got {hi}")));
    }
    if let (Some(lo), Some(hi)) = (min_hz, max_hz)
        && lo >= hi
    {
        return Err(WorkerError::invalid_hint(
            Some("analysis"),
            format!("the frequency range is empty: the lowest frequency ({lo} Hz) is not below the highest ({hi} Hz)"),
            "Make the lowest frequency smaller than the highest, or leave one of them out.",
        ));
    }
    // Every body's material needs a mass (each body of an assembly has its own).
    for body in &asm.bodies {
        let m = body.material;
        if !m.density_kg_m3.is_some_and(|d| d.is_finite() && d > 0.0) {
            return Err(WorkerError::invalid_hint(
                Some(&m.name),
                format!("a modal analysis needs the material's mass, but material '{}' has no positive density", m.name),
                format!("Modal analysis requires a positive material density (kg/m³); give material '{}' a density.", m.name),
            ));
        }
    }
    Ok(())
}

/// True for a rigid-body mode (free or partly supported body).
pub fn is_rigid_body(mode: &Mode) -> bool {
    mode.frequency < RIGID_BODY_HZ
}

/// The surface frame label of mode `index` (0-based).
pub fn mode_label(index: usize, mode: &Mode) -> String {
    if is_rigid_body(mode) {
        format!("Mode {} (rigid, {:.3} Hz)", index + 1, mode.frequency)
    } else {
        format!("Mode {} ({:.2} Hz)", index + 1, mode.frequency)
    }
}

/// Solve a prepared modal study: natural frequencies, normalized mode shapes, the modal summary
/// and (when asked for) the volume export.
pub fn solve_modal_job(job: &WireJob, prepared: Prepared, progress: ProgressSink<'_>) -> Result<SolveOutput, WorkerError> {
    let Prepared { qmesh, model, mut warnings, mesh_elapsed_ms, cad_volume_error_rel, layout, tie_names, .. } = prepared;
    progress(WireStage::Solving, "Extracting natural frequencies", 0.55);
    let solve_start = Instant::now();
    let (limits, threads) = solver_limits(job);
    let freq = fieldcraft_parallel::with_threads(threads, || solve_frequency(&model, Some(MODAL_STEP), &FrequencyOptions::default(), &limits))?;
    let solve_elapsed_ms = solve_start.elapsed().as_millis() as u64;
    warnings.extend(freq.warnings.iter().cloned());
    surface_tie_warnings(&mut warnings, &tie_names);
    if freq.modes.is_empty() {
        warnings.push("No natural frequencies were found in the requested range".into());
    }

    progress(WireStage::RecoveringStress, "Normalizing mode shapes", 0.85);
    let ModeShapes { surface_field, volume_vtu, max_displacement_m } =
        mode_shapes(job, &qmesh, &layout, &freq.nodes, &freq.modes, mode_label, |m| m.frequency)?;

    let summary = WireResultSummary {
        protocol_version: PROTOCOL_VERSION,
        job_id: job.job_id.clone(),
        study_id: job.study_id.clone(),
        node_count: qmesh.points.len(),
        element_count: qmesh.elements.len(),
        dof_count: freq.stats.dofs,
        equation_count: freq.stats.equations,
        factor_entries: freq.stats.factor_entries,
        mesh_volume_m3: qmesh.report.volume,
        cad_volume_error_rel,
        min_scaled_jacobian: qmesh.report.output.min_scaled_jacobian,
        straightened_edges: qmesh.report.straightened,
        unsnapped_vertices: qmesh.report.unsnapped,
        max_displacement_m,
        max_von_mises_pa: 0.0,
        min_safety_factor: None,
        applied_force_n: [0.0; 3],
        reaction_force_n: [0.0; 3],
        equilibrium_error_rel: 0.0,
        strain_energy_j: 0.0,
        mesh_elapsed_ms,
        solve_elapsed_ms,
        warnings,
        notes: Vec::new(),
        surface_field_file: Some("surface_field.bin".into()),
        surface_max_von_mises_pa: 0.0,
        stress_is_nodal_averaged: false,
        worker_fingerprint: worker_info().cache_fingerprint(),
        mesh_quality: Some(diagnostics::mesh_quality(&qmesh)),
        stress_jump: None,
        // Set once `results/mesh.vtu` is on disk (`run_job_folder`).
        volume_vtu_file: None,
        modal: Some(modal_summary(&freq)),
        buckling: None,
        body_summaries: count_body_summaries(&layout),
        thermal: None,
        nonlinear: None,
        transient_thermal: None,
        harmonic: None,
        fatigue: None,
        volume_field_file: None,
        topology: None,
        drop_test: None,
        psd: None,
        cfd: None,
        equilibrium_force_residual_n: None,
        equilibrium_force_scale_n: None,
        moment_equilibrium_error_rel: None,
        moment_equilibrium_residual_n_m: None,
    };
    Ok(SolveOutput { summary, surface_field, volume_vtu: volume_vtu.map(String::into_bytes), volume_field: None })
}

/// The normalized mode shapes of an eigen solve (modal or buckling), ready to write.
pub struct ModeShapes {
    /// One `FXSF` frame per mode.
    pub surface_field: WireSurfaceField,
    /// Every mode shape on the whole volume mesh, when the job asks for it.
    pub volume_vtu: Option<String>,
    /// `1.0` when any shape is not zero (unit peak amplitude), else `0.0`.
    pub max_displacement_m: f64,
}

/// Scale each of `modes` (shapes per node in `solver_nodes` order) to unit peak surface
/// amplitude and build its `FXSF` frame (labelled by `label(index, mode)`, identified by
/// `value(mode)` and its index in `modes`), plus the volume export when the job asks for it.
pub fn mode_shapes(
    job: &WireJob,
    qmesh: &QualityMesh,
    layout: &BodyLayout,
    solver_nodes: &[u32],
    modes: &[Mode],
    label: impl Fn(usize, &Mode) -> String,
    value: impl Fn(&Mode) -> f64,
) -> Result<ModeShapes, WorkerError> {
    let solver_idx = label_index(solver_nodes);
    // Mesh node `i` is solver node label `i + 1`.
    let shape_at = |mode: &Mode, mesh_node: usize| -> [f64; 3] {
        u32::try_from(mesh_node + 1).ok().and_then(|label| solver_idx.get(&label)).and_then(|&k| mode.shape.get(k)).copied().unwrap_or_default()
    };
    let surface = SurfaceMesh::new(qmesh);
    let mut frames = Vec::with_capacity(modes.len());
    let mut volume_shapes = Vec::new();
    for (k, mode) in modes.iter().enumerate() {
        let shape: Vec<[f64; 3]> = surface.mesh_node.iter().map(|&n| shape_at(mode, n as usize)).collect();
        let peak = shape.iter().map(|u| vec3_norm(*u)).filter(|v| v.is_finite()).fold(0.0, f64::max);
        let scale = if peak > 0.0 { 1.0 / peak } else { 1.0 };
        let mut frame = mode_frame(label(k, mode), &shape, scale, peak > 0.0);
        frame.value = Some(value(mode)).filter(|v| v.is_finite());
        frame.sample_index = u32::try_from(k).ok();
        frames.push(frame);
        if job.export_volume_vtu {
            volume_shapes.push((0..qmesh.points.len()).map(|i| shape_at(mode, i).map(|c| c * scale)).collect::<Vec<_>>());
        }
    }
    let max_displacement_m = if frames.iter().any(|f| f.max_displacement_m > 0.0) { 1.0 } else { 0.0 };
    let volume_vtu = if job.export_volume_vtu { Some(vtu::modal_volume_vtu(qmesh, &volume_shapes, &layout.cell_body_ids())?) } else { None };
    let surface_field = surface.into_field(&layout.faces, frames);
    Ok(ModeShapes { surface_field, volume_vtu, max_displacement_m })
}

/// One `FXSF` frame of a mode: its surface shape times `scale` (unit peak amplitude), with
/// dimensionless `disp_mag`, `disp_x`, `disp_y`, `disp_z` node fields.
pub fn mode_frame(label: String, shape: &[[f64; 3]], scale: f64, nonzero: bool) -> SurfaceFrame {
    let scaled: Vec<[f64; 3]> = shape.iter().map(|u| u.map(|c| c * scale)).collect();
    let displacements_m: Vec<[f32; 3]> = scaled.iter().map(|u| u.map(|c| c as f32)).collect();
    let magnitude: Vec<f32> = scaled.iter().map(|u| vec3_norm(*u) as f32).collect();
    let comp = |c: usize| scaled.iter().map(|u| u[c] as f32).collect::<Vec<f32>>();
    SurfaceFrame {
        label,
        displacements_m,
        max_displacement_m: if nonzero { 1.0 } else { 0.0 },
        fields: vec![
            scalar_field("disp_mag", "", FieldLocation::Node, magnitude),
            scalar_field("disp_x", "", FieldLocation::Node, comp(0)),
            scalar_field("disp_y", "", FieldLocation::Node, comp(1)),
            scalar_field("disp_z", "", FieldLocation::Node, comp(2)),
        ],
        value: None,
        sample_index: None,
    }
}

/// Frequencies, participation factors and effective masses of a frequency solve.
pub fn modal_summary(freq: &FrequencyResult) -> WireModalSummary {
    let ratio = |axis: usize, mass: f64| {
        let total = freq.total_mass_axis.get(axis).copied().unwrap_or(0.0);
        if total > MIN_AXIS_MASS_KG { mass / total } else { 0.0 }
    };
    let modes: Vec<WireModeInfo> = freq
        .modes
        .iter()
        .enumerate()
        .map(|(k, mode)| WireModeInfo {
            mode_number: k + 1,
            frequency_hz: mode.frequency,
            eigenvalue: mode.eigenvalue,
            is_rigid_body: is_rigid_body(mode),
            participation: mode.participation,
            effective_mass_kg: mode.effective_mass,
            effective_mass_ratio: [0, 1, 2].map(|a| ratio(a, mode.effective_mass[a])),
            rotation_participation: mode.rotation_participation,
            rotation_effective_mass: mode.rotation_effective_mass,
        })
        .collect();
    let mut cumulative_mass_ratio = [0.0; 3];
    for m in &modes {
        for (acc, r) in cumulative_mass_ratio.iter_mut().zip(m.effective_mass_ratio) {
            *acc += r;
        }
    }
    WireModalSummary {
        total_mass_kg: freq.total_mass,
        total_mass_axis_kg: freq.total_mass_axis,
        center_of_mass_m: freq.center_of_mass,
        rigid_body_mode_count: modes.iter().filter(|m| m.is_rigid_body).count(),
        modes,
        cumulative_mass_ratio,
    }
}

// ---------------------------------------------------------------- analytical oracles

/// Beam length, width and height (m) of the modal oracle bar (`200 × 10 × 10 mm`).
pub const BAR_L_M: f64 = 0.2;
pub const BAR_B_M: f64 = 0.01;
pub const BAR_H_M: f64 = 0.01;
/// `β_1 L` of a clamped–free (cantilever) Euler–Bernoulli beam.
pub const BETA1_CLAMPED_FREE: f64 = 1.875_104_07;
/// `β_1 L` of a free–free Euler–Bernoulli beam.
pub const BETA1_FREE_FREE: f64 = 4.730_040_74;
/// Element size of the modal oracle bar (m).
const MODAL_MESH_M: f64 = 0.004;

/// Euler–Bernoulli natural frequency `(β L)² / (2 π L²) · √(E I / (ρ A))` (Hz) of the oracle bar.
pub fn euler_bernoulli_hz(beta_l: f64, e: f64, rho: f64) -> f64 {
    let i = BAR_B_M * BAR_H_M.powi(3) / 12.0;
    let a = BAR_B_M * BAR_H_M;
    beta_l * beta_l / (2.0 * PI * BAR_L_M * BAR_L_M) * (e * i / (rho * a)).sqrt()
}

/// The `200 × 10 × 10 mm` steel bar as a modal study asking for `modes` modes.
pub fn modal_bar_job(id: &str, constraints: Vec<WireConstraint>, modes: u32) -> WireJob {
    let mut job =
        oracles::job(id, build_box_geometry_mm(BAR_L_M * 1e3, BAR_B_M * 1e3, BAR_H_M * 1e3), oracles::mesh(MODAL_MESH_M), constraints, Vec::new());
    job.analysis = WireAnalysisType::Modal { modes, min_hz: None, max_hz: None };
    job
}

/// The bar clamped at `X_MIN`, 6 modes.
pub fn cantilever_modal_job() -> WireJob {
    modal_bar_job("oracle-modal-cantilever", vec![oracles::fixed("Clamp", &["X_MIN"])], 6)
}

/// The bar with no supports at all, 10 modes (6 rigid-body + 4 elastic).
pub fn free_free_modal_job() -> WireJob {
    modal_bar_job("oracle-modal-free-free", Vec::new(), 10)
}

fn solve(job: &WireJob) -> OracleResult<SolveOutput> {
    Ok(crate::SimBackend::solve(&crate::FieldCraftBackend, job, &mut crate::no_progress())?)
}

fn modal_of(out: &SolveOutput) -> OracleResult<&WireModalSummary> {
    out.summary.modal.as_ref().ok_or_else(|| "a modal solve returned no modal summary".into())
}

fn mode_hz(modal: &WireModalSummary, number: usize) -> OracleResult<f64> {
    modal.modes.get(number - 1).map(|m| m.frequency_hz).ok_or_else(|| format!("mode {number} was not extracted ({} modes)", modal.modes.len()).into())
}

/// Mass and surface-field checks every modal oracle shares.
fn common_checks(job: &WireJob, out: &SolveOutput, modal: &WireModalSummary) -> Vec<Check> {
    let rho = job.material.density_kg_m3.unwrap_or(0.0);
    let frames = &out.surface_field.frames;
    let fields_ok = frames.iter().all(|f| {
        f.fields.iter().map(|x| x.name.as_str()).eq(["disp_mag", "disp_x", "disp_y", "disp_z"])
            && f.fields.iter().all(|x| x.unit.is_empty() && x.location == FieldLocation::Node)
    });
    let peak = frames.iter().map(|f| f.fields.first().map_or(0.0, |x| f64::from(x.max_val))).fold(f64::NAN, f64::max);
    vec![
        Check::new("total mass (kg) vs ρ L b h", modal.total_mass_kg, rho * BAR_L_M * BAR_B_M * BAR_H_M, 1e-3),
        Check::new("FXSF frames (one per extracted mode)", frames.len() as f64, modal.modes.len() as f64, 0.0),
        Check::new(
            "frames with disp_mag/x/y/z (dimensionless) fields",
            usize::from(fields_ok) as f64 * frames.len() as f64,
            frames.len() as f64,
            0.0,
        ),
        Check::new("peak normalized shape amplitude", peak, 1.0, 1e-6),
    ]
}

/// Clamped–free bar: the first two (Y and Z) bending frequencies against Euler–Bernoulli, no
/// rigid-body modes, the mass and the first bending pair's effective mass (`0.6131 m` each).
pub fn cantilever_modal_checks(job: &WireJob, out: &SolveOutput) -> OracleResult<Vec<Check>> {
    let modal = modal_of(out)?;
    let f1 = euler_bernoulli_hz(BETA1_CLAMPED_FREE, job.material.young_pa, job.material.density_kg_m3.unwrap_or(0.0));
    // The square section makes modes 1 and 2 a degenerate pair; their summed Y + Z effective
    // mass is basis-independent: 2 × 0.6131 of the mass (Chopra §16.3, a uniform cantilever).
    let pair_ratio: f64 = modal.modes.iter().take(2).map(|m| m.effective_mass_ratio[1] + m.effective_mass_ratio[2]).sum();
    let mut checks = vec![
        Check::new("cantilever mode 1 (Hz) vs Euler–Bernoulli", mode_hz(modal, 1)?, f1, 0.02),
        Check::new("cantilever mode 2 (Hz) vs Euler–Bernoulli", mode_hz(modal, 2)?, f1, 0.02),
        Check::at_most("cantilever rigid-body modes", modal.rigid_body_mode_count as f64, 0.0),
        Check::new("cantilever modes 1+2 effective mass ratio (Y+Z)", pair_ratio, 2.0 * 0.613_1, 0.03),
    ];
    checks.extend(common_checks(job, out, modal));
    Ok(checks)
}

/// Free–free bar: six rigid-body modes, the first elastic (bending) pair against Euler–Bernoulli
/// and the rigid modes carrying all of the translational mass.
pub fn free_free_modal_checks(job: &WireJob, out: &SolveOutput) -> OracleResult<Vec<Check>> {
    let modal = modal_of(out)?;
    let f1 = euler_bernoulli_hz(BETA1_FREE_FREE, job.material.young_pa, job.material.density_kg_m3.unwrap_or(0.0));
    let rigid_peak = modal.modes.iter().take(6).map(|m| m.frequency_hz).fold(f64::NAN, f64::max);
    let rigid_flags = modal.modes.iter().take(6).filter(|m| m.is_rigid_body).count();
    let rigid_mass: Vec<f64> = (0..3).map(|a| modal.modes.iter().filter(|m| m.is_rigid_body).map(|m| m.effective_mass_ratio[a]).sum()).collect();
    let mut checks = vec![
        Check::new("free-free rigid-body modes", modal.rigid_body_mode_count as f64, 6.0, 0.0),
        Check::new("free-free modes 1-6 flagged rigid", rigid_flags as f64, 6.0, 0.0),
        Check::at_most("free-free highest rigid-body frequency (Hz)", rigid_peak, RIGID_BODY_HZ),
        Check::new("free-free mode 7 (Hz) vs Euler–Bernoulli", mode_hz(modal, 7)?, f1, 0.02),
        Check::new("free-free mode 8 (Hz) vs Euler–Bernoulli", mode_hz(modal, 8)?, f1, 0.02),
        Check::new("free-free rigid modes' X mass ratio", rigid_mass[0], 1.0, 1e-3),
        Check::new("free-free rigid modes' Y mass ratio", rigid_mass[1], 1.0, 1e-3),
        Check::new("free-free rigid modes' Z mass ratio", rigid_mass[2], 1.0, 1e-3),
    ];
    checks.extend(common_checks(job, out, modal));
    Ok(checks)
}

pub fn cantilever_modal_oracle() -> OracleResult<Vec<Check>> {
    let job = cantilever_modal_job();
    cantilever_modal_checks(&job, &solve(&job)?)
}

pub fn free_free_modal_oracle() -> OracleResult<Vec<Check>> {
    let job = free_free_modal_job();
    free_free_modal_checks(&job, &solve(&job)?)
}

/// The modal oracles `fea-worker self-test` runs (Gate 6).
pub fn all_modal_oracles() -> Vec<(&'static str, oracles::Oracle)> {
    vec![
        ("Cantilever natural frequencies (Euler–Bernoulli, β₁L = 1.8751)", cantilever_modal_oracle),
        ("Free-free bar: 6 rigid-body modes + 1st bending (β₁L = 4.7300)", free_free_modal_oracle),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use fx_sim_wire::{WireErrorCode, WireLoad, WireSurfaceField};

    fn assert_checks(checks: &[Check]) {
        for c in checks {
            println!("{}", c.line());
        }
        for c in checks {
            assert!(c.passes(), "{}", c.line());
        }
    }

    fn print_modes(modal: &WireModalSummary) {
        for m in &modal.modes {
            println!("  mode {:>2}: {:>12.4} Hz  rigid={} eff_ratio={:?}", m.mode_number, m.frequency_hz, m.is_rigid_body, m.effective_mass_ratio);
        }
    }

    #[test]
    fn euler_bernoulli_reference_frequencies() {
        let f_cant = euler_bernoulli_hz(BETA1_CLAMPED_FREE, 200e9, 7850.0);
        let f_free = euler_bernoulli_hz(BETA1_FREE_FREE, 200e9, 7850.0);
        assert!((f_cant - 203.85).abs() < 0.05, "{f_cant}");
        assert!((f_free - 1297.2).abs() < 0.5, "{f_free}");
    }

    #[test]
    fn cantilever_matches_euler_bernoulli_and_writes_normalized_frames() {
        let job = cantilever_modal_job();
        let out = solve(&job).expect("cantilever modal solves");
        let modal = out.summary.modal.as_ref().expect("modal summary");
        print_modes(modal);
        assert_checks(&cantilever_modal_checks(&job, &out).expect("checks"));

        assert_eq!(modal.modes.len(), 6);
        assert_eq!(modal.rigid_body_mode_count, 0);
        assert!(modal.modes.windows(2).all(|w| w[0].frequency_hz <= w[1].frequency_hz), "modes are not sorted");
        for (k, m) in modal.modes.iter().enumerate() {
            assert_eq!(m.mode_number, k + 1);
            let lambda = (2.0 * PI * m.frequency_hz).powi(2);
            assert!(((m.eigenvalue - lambda) / lambda).abs() < 1e-9, "eigenvalue {} vs ω² {lambda}", m.eigenvalue);
            assert!(m.effective_mass_ratio.iter().all(|r| (0.0..=1.0 + 1e-9).contains(r)));
        }
        assert!(modal.cumulative_mass_ratio.iter().all(|r| (0.0..=1.0 + 1e-9).contains(r)));

        // The summary is honest about what a modal study has and has not computed.
        let s = &out.summary;
        assert_eq!(s.max_displacement_m, 1.0);
        assert_eq!((s.max_von_mises_pa, s.surface_max_von_mises_pa, s.strain_energy_j), (0.0, 0.0, 0.0));
        assert_eq!(s.min_safety_factor, None);
        assert_eq!(s.stress_jump, None);
        assert!(!s.stress_is_nodal_averaged);
        assert!(s.mesh_quality.is_some());
        assert!(s.dof_count > 0 && s.equation_count > 0 && s.factor_entries > 0);
        assert!(s.cad_volume_error_rel.is_some_and(|e| e < 1e-6));

        // Multi-frame FXSF v2 round-trips, one labelled frame per mode, unit peak amplitude.
        let field = &out.surface_field;
        let bytes = field.to_bytes().expect("encode");
        assert_eq!(&WireSurfaceField::from_bytes(&bytes).expect("decode"), field);
        assert_eq!(field.frames.len(), 6);
        for (k, m) in modal.modes.iter().enumerate() {
            let frame = field.frame(k).expect("mode frame");
            assert_eq!(frame.label, format!("Mode {} ({:.2} Hz)", k + 1, m.frequency_hz));
            assert_eq!((frame.value, frame.sample_index), (Some(m.frequency_hz), Some(k as u32)));
            assert_eq!(frame.max_displacement_m, 1.0);
            let names: Vec<&str> = frame.fields.iter().map(|f| f.name.as_str()).collect();
            assert_eq!(names, ["disp_mag", "disp_x", "disp_y", "disp_z"]);
            let mag = &frame.fields[0];
            assert!(mag.min_val >= 0.0 && (mag.max_val - 1.0).abs() < 1e-6, "{} .. {}", mag.min_val, mag.max_val);
            let peak = frame.displacements_m.iter().map(|u| u.iter().map(|c| c * c).sum::<f32>().sqrt()).fold(0.0, f32::max);
            assert!((peak - 1.0).abs() < 1e-6);
            // The clamped face does not move.
            let clamp = field.face_names.iter().position(|n| n == "X_MIN").expect("X_MIN") as u32;
            for (t, tri) in field.tri_indices.iter().enumerate() {
                if field.tri_face[t] == clamp {
                    for &v in tri {
                        assert_eq!(mag.values[v as usize], 0.0);
                    }
                }
            }
        }
        assert!(field.frame(6).is_none());
    }

    #[test]
    fn free_free_bar_has_six_rigid_modes_then_free_free_bending() {
        let job = free_free_modal_job();
        assert!(job.constraints.is_empty());
        let out = solve(&job).expect("a free body is valid in a modal study");
        let modal = out.summary.modal.as_ref().expect("modal summary");
        print_modes(modal);
        assert_checks(&free_free_modal_checks(&job, &out).expect("checks"));

        assert_eq!(modal.modes.len(), 10);
        assert_eq!(modal.rigid_body_mode_count, 6);
        for (k, m) in modal.modes.iter().enumerate() {
            assert_eq!(m.is_rigid_body, k < 6, "mode {} at {} Hz", k + 1, m.frequency_hz);
            let label = &out.surface_field.frames[k].label;
            if k < 6 {
                assert!(label.starts_with(&format!("Mode {} (rigid, ", k + 1)) && label.ends_with(" Hz)"), "{label}");
            } else {
                assert_eq!(label, &format!("Mode {} ({:.2} Hz)", k + 1, m.frequency_hz));
            }
        }
        assert!(out.summary.warnings.iter().any(|w| w.contains("rigid-body modes")), "{:?}", out.summary.warnings);
    }

    fn small_modal_job(id: &str) -> WireJob {
        let mut job =
            oracles::job(id, build_box_geometry_mm(100.0, 10.0, 10.0), oracles::mesh(0.01), vec![oracles::fixed("Clamp", &["X_MIN"])], Vec::new());
        job.analysis = WireAnalysisType::Modal { modes: 3, min_hz: None, max_hz: None };
        job
    }

    fn wire_error(job: &WireJob) -> fx_sim_wire::WireError {
        match solve(job) {
            Ok(_) => panic!("{} solved although it is invalid", job.job_id),
            Err(e) => e.downcast::<WorkerError>().expect("a worker error").to_wire(),
        }
    }

    #[test]
    fn modal_without_density_is_refused_with_a_hint() {
        for density in [None, Some(0.0), Some(-1.0), Some(f64::NAN)] {
            let mut job = small_modal_job("no-density");
            job.material.density_kg_m3 = density;
            let err = wire_error(&job);
            assert_eq!(err.code, WireErrorCode::InvalidInput, "{density:?}");
            let hint = err.hint.expect("density hint");
            assert!(hint.contains("density"), "{hint}");
            assert!(hint.contains("Modal analysis requires a positive material density"), "{hint}");
        }
    }

    #[test]
    fn bad_modal_settings_and_supports_fail_cleanly() {
        let modal = |modes, min_hz, max_hz| WireAnalysisType::Modal { modes, min_hz, max_hz };
        for analysis in [
            modal(0, None, None),
            modal(65, None, None),
            modal(6, Some(-1.0), None),
            modal(6, Some(f64::NAN), None),
            modal(6, None, Some(0.0)),
            modal(6, None, Some(f64::INFINITY)),
            modal(6, Some(500.0), Some(100.0)),
            modal(6, Some(100.0), Some(100.0)),
        ] {
            let mut job = small_modal_job("bad-settings");
            job.analysis = analysis.clone();
            assert_eq!(wire_error(&job).code, WireErrorCode::InvalidInput, "{analysis:?}");
        }
        // Support face names are still checked.
        let mut job = small_modal_job("typo");
        job.constraints = vec![oracles::fixed("Clamp", &["X_MINN"])];
        let err = wire_error(&job);
        assert_eq!(err.code, WireErrorCode::UnknownFace);
        assert_eq!(err.owner.as_deref(), Some("Clamp"));
        // So is the protocol.
        let mut job = small_modal_job("old");
        job.protocol_version = 1;
        assert_eq!(wire_error(&job).code, WireErrorCode::ProtocolMismatch);
    }

    #[test]
    fn static_loads_are_ignored_with_a_warning() {
        let plain = solve(&small_modal_job("plain")).expect("solves");
        let mut job = small_modal_job("loaded");
        // Even a load on a face that does not exist is ignored, not refused.
        job.loads = vec![
            WireLoad::ForceOnFaces { name: "Tip".into(), face_refs: Vec::new(), face_names: vec!["X_MAX".into()], force_n: [0.0, 0.0, -1e6] },
            WireLoad::Pressure { name: "Stale".into(), face_refs: Vec::new(), face_names: vec!["GONE".into()], pressure_pa: 1e9 },
        ];
        let loaded = solve(&job).expect("loads do not stop a modal study");
        assert!(loaded.summary.warnings.iter().any(|w| w == LOADS_IGNORED_WARNING), "{:?}", loaded.summary.warnings);
        assert!(!plain.summary.warnings.iter().any(|w| w == LOADS_IGNORED_WARNING));
        let hz = |o: &SolveOutput| o.summary.modal.as_ref().map(|m| m.modes.iter().map(|x| x.frequency_hz).collect::<Vec<_>>());
        assert_eq!(hz(&plain), hz(&loaded));
        assert_eq!(loaded.summary.applied_force_n, [0.0; 3]);
    }

    #[test]
    fn a_frequency_window_keeps_only_modes_inside_it() {
        let all = solve(&small_modal_job("all")).expect("solves");
        let all_hz: Vec<f64> = all.summary.modal.as_ref().expect("modal").modes.iter().map(|m| m.frequency_hz).collect();
        let lowest = all_hz[0];
        let mut job = small_modal_job("window");
        job.analysis = WireAnalysisType::Modal { modes: 3, min_hz: Some(lowest * 1.5), max_hz: None };
        let out = solve(&job).expect("solves");
        let modal = out.summary.modal.as_ref().expect("modal");
        assert!(!modal.modes.is_empty());
        assert!(modal.modes.iter().all(|m| m.frequency_hz >= lowest * 1.5), "{:?}", modal.modes);
    }

    fn vtu_array(doc: &str, name: &str) -> Vec<f64> {
        let open = format!("Name=\"{name}\"");
        let start = doc.find(&open).unwrap_or_else(|| panic!("no array {name}"));
        let body = &doc[start..];
        let body = &body[body.find('>').expect("tag end") + 1..];
        let body = &body[..body.find("</DataArray>").expect("array end")];
        body.split_whitespace().map(|v| v.parse().expect("number")).collect()
    }

    #[test]
    fn run_folder_writes_modal_results_and_mode_shape_vtu() {
        let dir = std::env::temp_dir().join(format!("fea-worker-modal-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("job dir");
        let mut job = small_modal_job("modal-folder");
        job.export_volume_vtu = true;
        std::fs::write(dir.join("request.json"), serde_json::to_vec(&job).expect("job")).expect("request");
        crate::run_job_folder(&dir, Some(2)).expect("run");

        let summary: WireResultSummary =
            serde_json::from_slice(&std::fs::read(dir.join("results/summary.json")).expect("summary")).expect("summary json");
        let modal = summary.modal.as_ref().expect("modal summary on disk");
        assert_eq!(modal.modes.len(), 3);
        assert_eq!(summary.volume_vtu_file.as_deref(), Some("mesh.vtu"));
        let field = WireSurfaceField::from_bytes(&std::fs::read(dir.join("results/surface_field.bin")).expect("field")).expect("FXSF");
        assert_eq!(field.frames.len(), 3);

        let doc = std::fs::read_to_string(dir.join("results/mesh.vtu")).expect("mesh.vtu");
        assert!(doc.contains("<PointData Vectors=\"Mode_1_Shape\" Scalars=\"Mode_1_Mag\">"));
        let points = vtu_array(&doc, "Points").len() / 3;
        for k in 1..=3 {
            let shape = vtu_array(&doc, &format!("Mode_{k}_Shape"));
            let mag = vtu_array(&doc, &format!("Mode_{k}_Mag"));
            assert_eq!(shape.len(), 3 * points);
            assert_eq!(mag.len(), points);
            let peak = mag.iter().copied().fold(0.0, f64::max);
            // Normalized by the peak surface amplitude: the volume peak is that same node.
            assert!((peak - 1.0).abs() < 1e-9, "mode {k} volume peak {peak}");
            for (i, m) in mag.iter().enumerate() {
                let u = &shape[3 * i..3 * i + 3];
                assert!((m - (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt()).abs() < 1e-12);
            }
        }
        assert!(!doc.contains("Mode_4_Shape"));
        assert!(!doc.contains("von_mises"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
