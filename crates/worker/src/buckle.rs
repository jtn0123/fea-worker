//! Phase 3B linear (eigenvalue) buckling analysis.
//!
//! A buckling study shares the static pipeline's validation (including the six-motion support
//! check: the preload is a linear static solve, so `K` must be positive definite), CDT + curved
//! Tet10 meshing, boundary grouping, supports and loads ([`crate::prepare_model`]), then solves a
//! FieldCraft `Buckle` step with [`fieldcraft_solver::solve_buckle`]: the job's loads are applied
//! as a linear preload, their stresses give the initial-stress stiffness `K_σ`, and block Lanczos
//! finds the load factors `λ` with `(K + λ K_σ) φ = 0` (K.-J. Bathe, *Finite Element Procedures*,
//! 2nd ed., 2014, §6.8.2).
//!
//! Results:
//! - `surface_field.bin` (`FXSF` v2) carries one frame per buckling mode, each shape scaled to
//!   unit peak surface amplitude (dimensionless), with `disp_mag`, `disp_x`, `disp_y`, `disp_z`.
//! - [`WireBucklingSummary`] carries the positive load factors (ascending), the converged
//!   negative ones (the reversed load), the shift and its Sylvester inertia count.
//! - `mesh.vtu`, when asked for, carries every mode shape on the whole volume mesh.
//!
//! **No positive load factor.** When the loads only stiffen the part (a column in tension:
//! `K_σ` is positive semi-definite), every load factor is negative and FieldCraft's unshifted
//! Lanczos, which looks for positive ones, never converges. The worker therefore first extracts
//! with a bounded Lanczos budget ([`probe_vectors`]); if that does not converge, it solves the
//! exactly reversed problem (every load and prescribed motion negated, so each `λ` becomes `−λ`).
//! When the reversed problem buckles and has no negative factor of its own, the original has no
//! positive one: its negative load factors are reported with a warning. Otherwise (or when a
//! load cannot be reversed, as a centrifugal load) the original is solved with the full budget.
//!
//! Analytical oracle (Euler column, S. P. Timoshenko, J. M. Gere, *Theory of Elastic
//! Stability*, 2nd ed., 1961, §2.1): a column clamped at one end and free at the other buckles at
//! `P_cr = π² E I / (4 L²)`.

use std::f64::consts::PI;
use std::time::Instant;

use fieldcraft_model::{BoundaryCondition, Load, Model, Procedure};
use fieldcraft_solver::{Buckling, BucklingResult, Limits, Mode, solve_buckle};
use fx_sim_wire::{
    FieldLocation, PROTOCOL_VERSION, WireAnalysisType, WireBuckleModeInfo, WireBucklingSummary, WireJob, WireLoad, WireResultSummary, WireStage,
};

use crate::assembly::Assembly;
use crate::errors::WorkerError;
use crate::modal::{ModeShapes, mode_shapes};
use crate::oracles::{Check, OracleResult};
use crate::{
    BUCKLE_STEP, Prepared, ProgressSink, SolveOutput, active_loads, build_box_geometry_mm, check_rigid_body_restraint, count_body_summaries,
    diagnostics, oracles, solver_limits, surface_tie_warnings, validate_common, worker_info,
};

/// Added to every buckling result (summary warning and [`WireBucklingSummary::conservative_warning`]).
pub const CONSERVATIVE_WARNING: &str = "Linear eigenvalue buckling is an upper bound: real parts with geometric imperfections, eccentric loads, or material yielding buckle below this load factor (often 20-50% lower for thin-walled structures).";

/// Hint of a buckling study without loads.
pub const NO_LOADS_HINT: &str = "Linear buckling requires at least one preload force, pressure, or body load.";

/// Most modes one buckling study may ask for.
pub const MAX_MODES: u32 = 64;

/// Lanczos vectors of the first, bounded extraction: a fixed part plus a part per mode (a
/// `200 × 10 × 10 mm` Tet10 column converges its first 4 modes within 54 vectors).
const PROBE_BASE_VECTORS: usize = 400;
const PROBE_VECTORS_PER_MODE: usize = 40;

/// Lanczos vectors of the first, bounded extraction of `modes` modes.
pub fn probe_vectors(modes: u32) -> usize {
    PROBE_BASE_VECTORS + PROBE_VECTORS_PER_MODE * usize::try_from(modes).unwrap_or(usize::MAX / PROBE_VECTORS_PER_MODE)
}

/// Checks of a buckling job: everything a static job is checked for (protocol, values, face
/// names, density of body loads, and supports that hold all six rigid-body motions), plus the
/// mode count, the shift and at least one load.
pub fn validate_buckle_job(job: &WireJob, asm: &Assembly<'_>, modes: u32, shift: Option<f64>) -> Result<(), WorkerError> {
    validate_common(job, asm)?;
    if !(1..=MAX_MODES).contains(&modes) {
        return Err(WorkerError::invalid_hint(
            Some("analysis"),
            format!("a buckling analysis extracts 1 to {MAX_MODES} modes, but {modes} were asked for"),
            format!("Ask for between 1 and {MAX_MODES} modes."),
        ));
    }
    if let Some(s) = shift
        && !s.is_finite()
    {
        return Err(WorkerError::invalid(Some("analysis"), format!("the buckling shift must be a finite number, got {s}")));
    }
    // Heat loads do not preload a buckling study.
    if active_loads(job).is_empty() {
        return Err(WorkerError::invalid_hint(Some("analysis"), "a linear buckling analysis has no loads to buckle under", NO_LOADS_HINT));
    }
    check_rigid_body_restraint(job, asm)
}

/// The surface frame label of buckling mode `index` (0-based).
pub fn buckle_label(index: usize, mode: &Mode) -> String {
    format!("Mode {} (BLF {:.3})", index + 1, mode.eigenvalue)
}

/// The warning of a part the loads only pull on: it would buckle under the reversed loads.
pub fn tension_warning(negative: f64) -> String {
    format!(
        "No positive buckling load factor was found: the applied loads put the part in tension, which stiffens it. \
         It would buckle only if the loads were reversed, at {:.3} times their size (load factor {negative:.4}).",
        negative.abs()
    )
}

/// Solve a prepared buckling study: load factors, normalized mode shapes, the buckling summary
/// and (when asked for) the volume export.
pub fn solve_buckle_job(job: &WireJob, prepared: Prepared, progress: ProgressSink<'_>) -> Result<SolveOutput, WorkerError> {
    let Prepared { qmesh, model, mut warnings, mesh_elapsed_ms, cad_volume_error_rel, layout, tie_names, .. } = prepared;
    progress(WireStage::Solving, "Extracting buckling load factors", 0.55);
    let solve_start = Instant::now();
    let (limits, threads) = solver_limits(job);
    let mut res = fieldcraft_parallel::with_threads(threads, || extract(&model, &limits))?;
    let solve_elapsed_ms = solve_start.elapsed().as_millis() as u64;
    res.modes.sort_by(|a, b| a.eigenvalue.total_cmp(&b.eigenvalue));
    warnings.extend(res.warnings.iter().cloned());
    surface_tie_warnings(&mut warnings, &tie_names);
    warnings.push(CONSERVATIVE_WARNING.to_string());
    if res.modes.is_empty() {
        match res.found.negative.first() {
            Some(&negative) => warnings.push(tension_warning(negative)),
            None => warnings.push("No buckling load factors were found".into()),
        }
    }

    progress(WireStage::RecoveringStress, "Normalizing buckling mode shapes", 0.85);
    let ModeShapes { surface_field, volume_vtu, max_displacement_m } =
        mode_shapes(job, &qmesh, &layout, &res.nodes, &res.modes, buckle_label, |m| m.eigenvalue)?;

    let summary = WireResultSummary {
        protocol_version: PROTOCOL_VERSION,
        job_id: job.job_id.clone(),
        study_id: job.study_id.clone(),
        node_count: qmesh.points.len(),
        element_count: qmesh.elements.len(),
        dof_count: res.stats.dofs,
        equation_count: res.stats.equations,
        factor_entries: res.stats.factor_entries,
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
        modal: None,
        buckling: Some(buckling_summary(&res)),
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

/// Solve the buckling step, turning a part the loads only stiffen into a result with no
/// positive mode and the reversed load's factors in `found.negative` (see the module notes).
fn extract(model: &Model, limits: &Limits) -> Result<BucklingResult, WorkerError> {
    let step = model.step(BUCKLE_STEP).ok_or_else(|| WorkerError::Internal("the buckling step is missing".into()))?;
    let Procedure::Buckle { modes, shift } = step.procedure else {
        return Err(WorkerError::Internal("the buckling step has another procedure".into()));
    };
    let probe = Limits { max_lanczos_vectors: limits.max_lanczos_vectors.min(probe_vectors(modes)), ..*limits };
    if probe.max_lanczos_vectors < limits.max_lanczos_vectors {
        match solve_buckle(model, Some(BUCKLE_STEP), &probe) {
            Ok(res) => return Ok(res),
            Err(fieldcraft_solver::Error::NotConverged(_)) => {}
            Err(e) => return Err(e.into()),
        }
        if let Some(reversed) = reversed_model(model)? {
            match solve_buckle(&reversed, Some(BUCKLE_STEP), &probe) {
                // The reversed loads buckle the part and nothing buckles it the other way: every
                // load factor of the original is negative.
                Ok(rev) if !rev.modes.is_empty() && rev.found.negative.is_empty() => {
                    let negative = rev.modes.iter().map(|m| -m.eigenvalue).collect();
                    return Ok(BucklingResult {
                        step: rev.step,
                        nodes: rev.nodes,
                        reference_points: rev.reference_points,
                        modes: Vec::new(),
                        stats: rev.stats,
                        warnings: Vec::new(),
                        found: Buckling { negative, shift: shift.filter(|s| *s != 0.0), below_shift: None },
                    });
                }
                Ok(_) | Err(fieldcraft_solver::Error::NotConverged(_)) => {}
                Err(e) => return Err(e.into()),
            }
        }
    }
    Ok(solve_buckle(model, Some(BUCKLE_STEP), limits)?)
}

/// `model` with every load and prescribed motion negated and the buckling step unshifted, so its
/// load factors are those of `model` negated. `None` when a load cannot be reversed (a
/// centrifugal load pulls outward whichever way the part spins).
fn reversed_model(model: &Model) -> Result<Option<Model>, WorkerError> {
    let neg = |v: [f64; 3]| v.map(|c| -c);
    let mut rev = model.clone();
    for (name, load) in model.loads() {
        let flipped = match load.clone() {
            Load::Traction { set, vector } => Load::Traction { set, vector: neg(vector) },
            Load::Pressure { set, magnitude } => Load::Pressure { set, magnitude: -magnitude },
            Load::Gravity { acceleration, set } => Load::Gravity { acceleration: neg(acceleration), set },
            Load::RemoteLoad { set, point, force, moment } => Load::RemoteLoad { set, point, force: neg(force), moment: neg(moment) },
            Load::BearingLoad { set, origin, axis, force } => Load::BearingLoad { set, origin, axis, force: neg(force) },
            _ => return Ok(None),
        };
        rev.replace_load(name, flipped)?;
    }
    let flip = |v: Option<f64>| v.map(|x| -x);
    for (name, bc) in model.boundary_conditions() {
        let flipped = match bc.clone() {
            BoundaryCondition::Displacement { target, values } => BoundaryCondition::Displacement { target, values: values.map(flip) },
            BoundaryCondition::Cylindrical { target, origin, axis, radial, axial, tangential } => {
                BoundaryCondition::Cylindrical { target, origin, axis, radial: flip(radial), axial: flip(axial), tangential: flip(tangential) }
            }
            BoundaryCondition::Fixed { .. } | BoundaryCondition::Frictionless { .. } | BoundaryCondition::Symmetry { .. } => continue,
            _ => return Ok(None),
        };
        rev.replace_boundary_condition(name, flipped)?;
    }
    let mut step = rev.step(BUCKLE_STEP).cloned().ok_or_else(|| WorkerError::Internal("the buckling step is missing".into()))?;
    if let Procedure::Buckle { modes, .. } = step.procedure {
        step.procedure = Procedure::Buckle { modes, shift: None };
    }
    rev.replace_step(step)?;
    Ok(Some(rev))
}

/// The load factors of a buckling solve (modes already sorted ascending).
pub fn buckling_summary(res: &BucklingResult) -> WireBucklingSummary {
    WireBucklingSummary {
        modes: res.modes.iter().enumerate().map(|(k, m)| WireBuckleModeInfo { mode_number: k + 1, load_factor: m.eigenvalue }).collect(),
        negative_load_factors: res.found.negative.clone(),
        shift: res.found.shift,
        below_shift: res.found.below_shift,
        conservative_warning: CONSERVATIVE_WARNING.to_string(),
    }
}

// ---------------------------------------------------------------- analytical oracles

/// Column length, width and height (m) of the buckling oracle (`200 × 10 × 10 mm`).
pub const COLUMN_L_M: f64 = 0.2;
pub const COLUMN_B_M: f64 = 0.01;
pub const COLUMN_H_M: f64 = 0.01;
/// Axial end load of the oracle column (N); compressive when applied along `-X` on `X_MAX`.
pub const COLUMN_LOAD_N: f64 = 1000.0;
/// Element size of the buckling oracle column (m).
const BUCKLE_MESH_M: f64 = 0.004;

/// Euler critical load `π² E I / (4 L²)` (N) of the clamped–free oracle column.
pub fn euler_clamped_free_n(e: f64) -> f64 {
    let i = COLUMN_B_M * COLUMN_H_M.powi(3) / 12.0;
    PI * PI * e * i / (4.0 * COLUMN_L_M * COLUMN_L_M)
}

/// The `200 × 10 × 10 mm` steel column clamped at `X_MIN` with the end force `force_n` spread
/// over `X_MAX`, as a buckling study asking for 4 modes.
pub fn euler_column_job(id: &str, force_n: [f64; 3]) -> WireJob {
    let mut job = oracles::job(
        id,
        build_box_geometry_mm(COLUMN_L_M * 1e3, COLUMN_B_M * 1e3, COLUMN_H_M * 1e3),
        oracles::mesh(BUCKLE_MESH_M),
        vec![oracles::fixed("Clamp", &["X_MIN"])],
        vec![WireLoad::ForceOnFaces { name: "End load".into(), face_refs: Vec::new(), face_names: vec!["X_MAX".into()], force_n }],
    );
    job.analysis = WireAnalysisType::Buckle { modes: 4, shift: None };
    job
}

/// The column under `1000 N` of end compression.
pub fn compressed_column_job() -> WireJob {
    euler_column_job("oracle-buckle-euler-column", [-COLUMN_LOAD_N, 0.0, 0.0])
}

/// The column under `1000 N` of end tension (it buckles only under the reversed load).
pub fn tension_column_job() -> WireJob {
    euler_column_job("oracle-buckle-tension-column", [COLUMN_LOAD_N, 0.0, 0.0])
}

fn solve(job: &WireJob) -> OracleResult<SolveOutput> {
    Ok(crate::SimBackend::solve(&crate::FieldCraftBackend, job, &mut crate::no_progress())?)
}

fn buckling_of(out: &SolveOutput) -> OracleResult<&WireBucklingSummary> {
    out.summary.buckling.as_ref().ok_or_else(|| "a buckling solve returned no buckling summary".into())
}

fn blf(b: &WireBucklingSummary, number: usize) -> OracleResult<f64> {
    b.modes.get(number - 1).map(|m| m.load_factor).ok_or_else(|| format!("buckling mode {number} was not extracted ({} modes)", b.modes.len()).into())
}

/// The theoretical buckling load factor of the oracle column under [`COLUMN_LOAD_N`].
pub fn euler_blf(job: &WireJob) -> f64 {
    euler_clamped_free_n(job.material.young_pa) / COLUMN_LOAD_N
}

/// Compressed clamped–free column: modes 1 and 2 (the degenerate Y / Z bending pair) against
/// Euler, the conservative warning and the normalized `FXSF` frames.
pub fn compressed_column_checks(job: &WireJob, out: &SolveOutput) -> OracleResult<Vec<Check>> {
    let b = buckling_of(out)?;
    let expected = euler_blf(job);
    let frames = &out.surface_field.frames;
    let fields_ok = frames.iter().all(|f| {
        f.fields.iter().map(|x| x.name.as_str()).eq(["disp_mag", "disp_x", "disp_y", "disp_z"])
            && f.fields.iter().all(|x| x.unit.is_empty() && x.location == FieldLocation::Node)
    });
    let peak = frames.iter().map(|f| f.fields.first().map_or(0.0, |x| f64::from(x.max_val))).fold(f64::NAN, f64::max);
    let warned = !b.conservative_warning.is_empty() && out.summary.warnings.contains(&b.conservative_warning);
    Ok(vec![
        Check::new("column mode 1 BLF vs Euler π²EI/(4L²P)", blf(b, 1)?, expected, 0.02),
        Check::new("column mode 2 BLF vs Euler (symmetric pair)", blf(b, 2)?, expected, 0.02),
        Check::new("column buckling modes extracted", b.modes.len() as f64, 4.0, 0.0),
        Check::new("conservative warning given", usize::from(warned) as f64, 1.0, 0.0),
        Check::new("FXSF frames (one per buckling mode)", frames.len() as f64, b.modes.len() as f64, 0.0),
        Check::new(
            "frames with disp_mag/x/y/z (dimensionless) fields",
            usize::from(fields_ok) as f64 * frames.len() as f64,
            frames.len() as f64,
            0.0,
        ),
        Check::new("peak normalized shape amplitude", peak, 1.0, 1e-6),
    ])
}

/// Column in tension: no positive load factor, and the reversed load's factor against Euler.
pub fn tension_column_checks(job: &WireJob, out: &SolveOutput) -> OracleResult<Vec<Check>> {
    let b = buckling_of(out)?;
    let negative = b.negative_load_factors.first().copied().ok_or("the tension column found no negative load factor")?;
    let warned = out.summary.warnings.contains(&tension_warning(negative));
    Ok(vec![
        Check::at_most("tension column positive buckling modes", b.modes.len() as f64, 0.0),
        Check::new("tension column negative BLF vs −Euler", negative, -euler_blf(job), 0.02),
        Check::new("reversed-load warning given", usize::from(warned) as f64, 1.0, 0.0),
    ])
}

pub fn compressed_column_oracle() -> OracleResult<Vec<Check>> {
    let job = compressed_column_job();
    compressed_column_checks(&job, &solve(&job)?)
}

pub fn tension_column_oracle() -> OracleResult<Vec<Check>> {
    let job = tension_column_job();
    tension_column_checks(&job, &solve(&job)?)
}

/// The buckling oracles `fea-worker self-test` runs (Gate 7).
pub fn all_buckle_oracles() -> Vec<(&'static str, oracles::Oracle)> {
    vec![
        ("Clamped-free Euler column, 1000 N compression (P_cr = π²EI/4L²)", compressed_column_oracle),
        ("Clamped-free Euler column, 1000 N tension (reversed-load factor)", tension_column_oracle),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use fx_sim_wire::{WireConstraint, WireErrorCode, WireSurfaceField};

    /// A support set that leaves the column free to slide along X.
    fn sliding_supports() -> Vec<WireConstraint> {
        vec![oracles::roller("Slide", &["X_MIN"], [None, Some(0.0), Some(0.0)])]
    }

    fn assert_checks(checks: &[Check]) {
        for c in checks {
            println!("{}", c.line());
        }
        for c in checks {
            assert!(c.passes(), "{}", c.line());
        }
    }

    fn print_buckling(b: &WireBucklingSummary) {
        for m in &b.modes {
            println!("  mode {:>2}: BLF {:>12.6}", m.mode_number, m.load_factor);
        }
        println!("  negative: {:?}  shift: {:?}  below_shift: {:?}", b.negative_load_factors, b.shift, b.below_shift);
    }

    #[test]
    fn euler_reference_load() {
        let p = euler_clamped_free_n(200e9);
        assert!((p - 10_280.84).abs() < 0.01, "{p}");
        assert!((euler_blf(&compressed_column_job()) - 10.28084).abs() < 1e-5);
    }

    #[test]
    fn compressed_column_matches_euler_and_writes_normalized_frames() {
        let job = compressed_column_job();
        let out = solve(&job).expect("the column buckles");
        let b = out.summary.buckling.as_ref().expect("buckling summary");
        print_buckling(b);
        assert_checks(&compressed_column_checks(&job, &out).expect("checks"));

        assert_eq!(b.modes.len(), 4);
        assert!(b.modes.windows(2).all(|w| w[0].load_factor <= w[1].load_factor), "modes are not sorted");
        assert!(b.modes.iter().all(|m| m.load_factor > 0.0));
        for (k, m) in b.modes.iter().enumerate() {
            assert_eq!(m.mode_number, k + 1);
        }
        assert_eq!((b.shift, b.below_shift), (None, None));
        assert_eq!(b.conservative_warning, CONSERVATIVE_WARNING);
        assert!(out.summary.warnings.iter().any(|w| w == CONSERVATIVE_WARNING), "{:?}", out.summary.warnings);
        assert!(out.summary.modal.is_none());

        // The summary is honest about what a buckling study has and has not computed.
        let s = &out.summary;
        assert_eq!(s.max_displacement_m, 1.0);
        assert_eq!((s.max_von_mises_pa, s.surface_max_von_mises_pa, s.strain_energy_j), (0.0, 0.0, 0.0));
        assert_eq!((s.applied_force_n, s.reaction_force_n, s.equilibrium_error_rel), ([0.0; 3], [0.0; 3], 0.0));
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
        assert_eq!(field.frames.len(), 4);
        let clamp = field.face_names.iter().position(|n| n == "X_MIN").expect("X_MIN") as u32;
        for (k, m) in b.modes.iter().enumerate() {
            let frame = field.frame(k).expect("mode frame");
            assert_eq!(frame.label, format!("Mode {} (BLF {:.3})", k + 1, m.load_factor));
            assert_eq!((frame.value, frame.sample_index), (Some(m.load_factor), Some(k as u32)));
            assert_eq!(frame.max_displacement_m, 1.0);
            let names: Vec<&str> = frame.fields.iter().map(|f| f.name.as_str()).collect();
            assert_eq!(names, ["disp_mag", "disp_x", "disp_y", "disp_z"]);
            assert!(frame.fields.iter().all(|f| f.unit.is_empty() && f.location == FieldLocation::Node));
            let mag = &frame.fields[0];
            assert!(mag.min_val >= 0.0 && (mag.max_val - 1.0).abs() < 1e-6, "{} .. {}", mag.min_val, mag.max_val);
            let peak = frame.displacements_m.iter().map(|u| u.iter().map(|c| c * c).sum::<f32>().sqrt()).fold(0.0, f32::max);
            assert!((peak - 1.0).abs() < 1e-6);
            // The clamped face does not move.
            for (t, tri) in field.tri_indices.iter().enumerate() {
                if field.tri_face[t] == clamp {
                    for &v in tri {
                        assert_eq!(mag.values[v as usize], 0.0);
                    }
                }
            }
        }
        // Modes 1 and 2 bend sideways (Y and Z), not along the column.
        for frame in &field.frames[..2] {
            let max_abs = |f: usize| frame.fields[f].values.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            assert!(max_abs(1) < 0.2 * max_abs(2).max(max_abs(3)), "first modes are not sideways bending");
        }
        assert!(field.frame(4).is_none());
    }

    #[test]
    fn tension_column_reports_the_reversed_load_factor() {
        let job = tension_column_job();
        let out = solve(&job).expect("a column in tension still solves");
        let b = out.summary.buckling.as_ref().expect("buckling summary");
        print_buckling(b);
        assert_checks(&tension_column_checks(&job, &out).expect("checks"));
        assert!(b.modes.is_empty());
        assert!(out.surface_field.frames.is_empty());
        assert_eq!(out.summary.max_displacement_m, 0.0);
        assert!(b.negative_load_factors.iter().all(|l| *l < 0.0));
        let warnings = &out.summary.warnings;
        assert!(warnings.iter().any(|w| w == CONSERVATIVE_WARNING), "{warnings:?}");
        assert!(warnings.iter().any(|w| w.contains("tension") && w.contains("reversed")), "{warnings:?}");
    }

    /// A short column on a coarse mesh: quick, for the settings and refusal tests.
    fn small_buckle_job(id: &str) -> WireJob {
        let mut job = oracles::job(
            id,
            build_box_geometry_mm(100.0, 10.0, 10.0),
            oracles::mesh(0.01),
            vec![oracles::fixed("Clamp", &["X_MIN"])],
            vec![WireLoad::ForceOnFaces {
                name: "Push".into(),
                face_refs: Vec::new(),
                face_names: vec!["X_MAX".into()],
                force_n: [-1000.0, 0.0, 0.0],
            }],
        );
        job.analysis = WireAnalysisType::Buckle { modes: 3, shift: None };
        job
    }

    fn wire_error(job: &WireJob) -> fx_sim_wire::WireError {
        match solve(job) {
            Ok(_) => panic!("{} solved although it is invalid", job.job_id),
            Err(e) => e.downcast::<WorkerError>().expect("a worker error").to_wire(),
        }
    }

    #[test]
    fn buckling_without_loads_is_refused_with_a_hint() {
        let mut job = small_buckle_job("no-loads");
        job.loads.clear();
        let err = wire_error(&job);
        assert_eq!(err.code, WireErrorCode::InvalidInput);
        assert_eq!(err.hint.as_deref(), Some(NO_LOADS_HINT));
        // A heat load is no preload.
        job.loads = vec![WireLoad::HeatFlux { name: "Heater".into(), face_names: vec!["X_MAX".into()], face_refs: Vec::new(), flux_w_m2: 1e3 }];
        let err = wire_error(&job);
        assert_eq!(err.code, WireErrorCode::InvalidInput);
        assert_eq!(err.hint.as_deref(), Some(NO_LOADS_HINT));
    }

    #[test]
    fn under_supported_buckling_is_refused_before_meshing() {
        for (constraints, what) in [(Vec::new(), "no supports"), (sliding_supports(), "free to slide along X")] {
            let mut job = small_buckle_job("under-supported");
            job.constraints = constraints;
            let err = wire_error(&job);
            assert_eq!(err.code, WireErrorCode::UnderConstrained, "{what}");
            assert!(err.hint.is_some(), "{what}");
        }
    }

    #[test]
    fn bad_buckling_settings_and_references_fail_cleanly() {
        let buckle = |modes, shift| WireAnalysisType::Buckle { modes, shift };
        for analysis in [buckle(0, None), buckle(65, None), buckle(4, Some(f64::NAN)), buckle(4, Some(f64::INFINITY))] {
            let mut job = small_buckle_job("bad-settings");
            job.analysis = analysis.clone();
            assert_eq!(wire_error(&job).code, WireErrorCode::InvalidInput, "{analysis:?}");
        }
        // Load and support face names are checked (unlike a modal study, loads are used).
        let mut job = small_buckle_job("load-typo");
        job.loads = vec![WireLoad::Pressure { name: "Stale".into(), face_refs: Vec::new(), face_names: vec!["GONE".into()], pressure_pa: 1e6 }];
        let err = wire_error(&job);
        assert_eq!(err.code, WireErrorCode::UnknownFace);
        assert_eq!(err.owner.as_deref(), Some("Stale"));
        let mut job = small_buckle_job("support-typo");
        job.constraints = vec![oracles::fixed("Clamp", &["X_MINN"])];
        assert_eq!(wire_error(&job).code, WireErrorCode::UnknownFace);
        // A body load needs a density; a face load does not.
        let mut job = small_buckle_job("gravity-no-density");
        job.material.density_kg_m3 = None;
        job.loads.push(WireLoad::Gravity { name: "Weight".into(), acceleration_m_s2: [-9.81, 0.0, 0.0] });
        let err = wire_error(&job);
        assert_eq!(err.code, WireErrorCode::InvalidInput);
        assert!(err.hint.unwrap_or_default().contains("density"));
        let mut job = small_buckle_job("face-load-no-density");
        job.material.density_kg_m3 = None;
        assert!(solve(&job).is_ok(), "a face-loaded buckling study needs no density");
        // So is the protocol.
        let mut job = small_buckle_job("old");
        job.protocol_version = 1;
        assert_eq!(wire_error(&job).code, WireErrorCode::ProtocolMismatch);
    }

    #[test]
    fn a_shift_counts_the_load_factors_below_it() {
        let plain = solve(&small_buckle_job("plain")).expect("solves");
        let plain = plain.summary.buckling.expect("buckling");
        print_buckling(&plain);
        let first = plain.modes[0].load_factor;
        let second = plain.modes[1].load_factor;
        let third = plain.modes[2].load_factor;
        assert!(third > 1.5 * second, "the pair is not separated from mode 3: {:?}", plain.modes);

        let shift = 0.5 * (second + third);
        let mut job = small_buckle_job("shifted");
        job.analysis = WireAnalysisType::Buckle { modes: 2, shift: Some(shift) };
        let out = solve(&job).expect("solves");
        let b = out.summary.buckling.as_ref().expect("buckling");
        print_buckling(b);
        assert_eq!(b.shift, Some(shift));
        assert_eq!(b.below_shift, Some(2), "the pair at {first} and {second} lies below {shift}");
        assert!(!b.modes.is_empty());
        assert!(b.modes.iter().all(|m| m.load_factor > shift), "{:?}", b.modes);
        assert!(((b.modes[0].load_factor - third) / third).abs() < 1e-6, "{} vs {third}", b.modes[0].load_factor);
        assert!(out.summary.warnings.iter().any(|w| w.contains("between 0 and the shift")), "{:?}", out.summary.warnings);
    }

    #[test]
    fn a_shifted_study_of_a_part_in_tension_reports_the_reversed_factors() {
        let plain = solve(&small_buckle_job("compressed")).expect("solves");
        let first = plain.summary.buckling.expect("buckling").modes[0].load_factor;
        let mut job = small_buckle_job("shifted-tension");
        job.loads = vec![WireLoad::ForceOnFaces {
            name: "Pull".into(),
            face_refs: Vec::new(),
            face_names: vec!["X_MAX".into()],
            force_n: [1000.0, 0.0, 0.0],
        }];
        job.analysis = WireAnalysisType::Buckle { modes: 2, shift: Some(5.0) };
        let out = solve(&job).expect("a shifted study of a part in tension still solves");
        let b = out.summary.buckling.as_ref().expect("buckling");
        print_buckling(b);
        assert!(b.modes.is_empty());
        assert_eq!((b.shift, b.below_shift), (Some(5.0), None));
        let negative = b.negative_load_factors.first().copied().expect("reversed factor");
        assert!(((negative + first) / first).abs() < 1e-6, "{negative} vs -{first}");
        assert!(out.summary.warnings.contains(&tension_warning(negative)), "{:?}", out.summary.warnings);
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
    fn run_folder_writes_buckling_results_and_mode_shape_vtu() {
        let dir = std::env::temp_dir().join(format!("fea-worker-buckle-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("job dir");
        let mut job = small_buckle_job("buckle-folder");
        job.export_volume_vtu = true;
        std::fs::write(dir.join("request.json"), serde_json::to_vec(&job).expect("job")).expect("request");
        crate::run_job_folder(&dir, Some(2)).expect("run");

        let summary: WireResultSummary =
            serde_json::from_slice(&std::fs::read(dir.join("results/summary.json")).expect("summary")).expect("summary json");
        let b = summary.buckling.as_ref().expect("buckling summary on disk");
        assert_eq!(b.modes.len(), 3);
        assert_eq!(b.conservative_warning, CONSERVATIVE_WARNING);
        assert!(summary.modal.is_none());
        assert_eq!(summary.volume_vtu_file.as_deref(), Some("mesh.vtu"));
        let field = WireSurfaceField::from_bytes(&std::fs::read(dir.join("results/surface_field.bin")).expect("field")).expect("FXSF");
        assert_eq!(field.frames.len(), 3);
        assert!(field.frames[0].label.starts_with("Mode 1 (BLF "));

        let doc = std::fs::read_to_string(dir.join("results/mesh.vtu")).expect("mesh.vtu");
        assert!(doc.contains("<PointData Vectors=\"Mode_1_Shape\" Scalars=\"Mode_1_Mag\">"));
        let points = vtu_array(&doc, "Points").len() / 3;
        for k in 1..=3 {
            let shape = vtu_array(&doc, &format!("Mode_{k}_Shape"));
            let mag = vtu_array(&doc, &format!("Mode_{k}_Mag"));
            assert_eq!(shape.len(), 3 * points);
            assert_eq!(mag.len(), points);
            let peak = mag.iter().copied().fold(0.0, f64::max);
            assert!((peak - 1.0).abs() < 1e-9, "mode {k} volume peak {peak}");
        }
        assert!(!doc.contains("Mode_4_Shape"));
        assert!(!doc.contains("von_mises"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
