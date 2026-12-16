//! Phase 5B explicit dynamics drop test: a free body dropped onto a rigid floor plane.
//!
//! The study is solved by FieldCraft's explicit central-difference solver
//! ([`fieldcraft_explicit::solve_explicit`]; Belytschko, Liu, Moran, Elkhodary, *Nonlinear Finite
//! Elements for Continua and Structures*, 2nd ed., 2014, Box 6.1) on linear Bonet–Burton
//! average-nodal-pressure tetrahedra, so the mesh is always linear (Tet4): a quadratic setting is
//! ignored with a warning.
//!
//! - Every node starts with the drop velocity: the given `initial_velocity_m_s`, or else
//!   `√(2 g₀ h)` toward the floor (`h` the drop height, `g₀ = 9.80665 m/s²`).
//! - The floor is a rigid wall perpendicular to the unit `floor_normal` `n`, `floor_offset_m`
//!   below the lowest node (`min_i x_i · n`), acting on every node with Coulomb friction.
//! - Gravity `−g₀ n` acts unless the study has its own gravity load; other mechanical loads act
//!   as constant forces. Supports are ignored: the floor is the body's only support.
//! - With a yield stress and a hardening modulus the material is bilinear J2 plastic.
//!
//! Results: `surface_field.bin` (`FXSF` v2) has up to `frames` frames labelled by time with
//! `von_mises_avg`, `disp_mag`, `disp_x/y/z` and, when plastic, `plastic_strain`;
//! `volume_field.bin` (`FXVF` v1) holds the frame of the peak stress; [`WireDropSummary`] has the
//! peaks, the wall force history, the deceleration `F / (m g₀)` and the energy balance.

use std::collections::BTreeMap;
use std::time::Instant;

use fieldcraft_explicit::{ExplicitResult, Frame, Limits as ExplicitLimits, solve_explicit};
use fieldcraft_model::{ExplicitDynamic, Friction, InitialVelocity, Load, Procedure, RigidWall, Set};
use fx_sim_wire::{
    FIELD_PLASTIC_STRAIN, FieldLocation, PROTOCOL_VERSION, SurfaceFrame, WireAnalysisType, WireDropHistoryPoint, WireDropSummary, WireJob, WireLoad,
    WireResultSummary, WireStage, WireSurfaceField, WireVolumeField,
};

use crate::assembly::Assembly;
use crate::errors::WorkerError;
use crate::oracles::{self, Check, OracleResult};
use crate::psd::{G0, min_safety_factor, nodal_frame};
use crate::{
    Prepared, ProgressSink, SolveOutput, SurfaceMesh, active_loads, build_box_geometry_mm, count_body_summaries, diagnostics, label_index, nonlinear,
    scalar_field, solver_limits, validate_common, vec3_norm, volume_field, vtu, worker_info,
};

/// Name of the FieldCraft explicit dynamic step of a drop test.
pub const DROP_STEP: &str = "drop";
/// Name of the set of every node (initial velocity and floor contact).
const ALL_NODES_SET: &str = "DROP_ALL_NODES";
/// Name of the gravity load the study adds when it has none of its own.
const GRAVITY_LOAD: &str = "DROP_GRAVITY";
/// Cap on the explicit time increments of one drop test.
pub const MAX_DROP_INCREMENTS: u64 = 500_000;
/// Output frames of a drop test (`FXSF`).
pub const DROP_FRAMES: (u32, u32) = (2, 60);
/// Longest simulated duration (s).
pub const MAX_DURATION_S: f64 = 1.0;
/// Largest floor friction coefficient.
pub const MAX_FLOOR_FRICTION: f64 = 2.0;
/// Largest drop height (m) and clearance (m).
pub const MAX_DROP_HEIGHT_M: f64 = 1_000.0;
/// History samples over the step (energies and the floor force).
const HISTORY_SAMPLES: f64 = 2_000.0;
/// Warning when a quadratic mesh setting is replaced by linear tetrahedra.
pub const LINEAR_MESH_WARNING: &str = "The drop test meshes with linear tetrahedra (Tet4): the explicit solver integrates average-nodal-pressure Tet4 elements, so the quadratic element setting is ignored";

/// The settings of a drop test.
#[derive(Debug, Clone, PartialEq)]
pub struct DropSettings {
    pub drop_height_m: f64,
    pub initial_velocity_m_s: [f64; 3],
    pub floor_normal: [f64; 3],
    pub floor_offset_m: f64,
    pub floor_friction: f64,
    pub duration_s: f64,
    pub frames: u32,
    pub dt_scale: f64,
    pub nonlinear_geometry: bool,
}

impl DropSettings {
    /// The settings of a [`WireAnalysisType::DropTest`] study.
    pub fn of(analysis: &WireAnalysisType) -> Result<Self, WorkerError> {
        match *analysis {
            WireAnalysisType::DropTest {
                drop_height_m,
                initial_velocity_m_s,
                floor_normal,
                floor_offset_m,
                floor_friction,
                duration_s,
                frames,
                dt_scale,
                nonlinear_geometry,
            } => Ok(DropSettings {
                drop_height_m,
                initial_velocity_m_s,
                floor_normal,
                floor_offset_m,
                floor_friction,
                duration_s,
                frames,
                dt_scale,
                nonlinear_geometry,
            }),
            _ => Err(WorkerError::Internal("drop test settings of a study that is not a drop test".into())),
        }
    }

    /// The unit floor normal (`None` when zero or not finite).
    pub fn unit_normal(&self) -> Option<[f64; 3]> {
        let len = vec3_norm(self.floor_normal);
        (len.is_finite() && len > 0.0).then(|| self.floor_normal.map(|c| c / len))
    }

    /// The velocity every node starts with: the given one when not zero, else `√(2 g₀ h)`
    /// toward the floor.
    pub fn initial_velocity(&self) -> [f64; 3] {
        if vec3_norm(self.initial_velocity_m_s) > 0.0 {
            return self.initial_velocity_m_s;
        }
        let speed = (2.0 * G0 * self.drop_height_m.max(0.0)).sqrt();
        self.unit_normal().map_or([0.0; 3], |n| n.map(|c| -speed * c))
    }

    /// The explicit step without its floor and initial velocity (added once the mesh is known).
    pub fn placeholder_procedure(&self) -> Procedure {
        let mut step = ExplicitDynamic::new(self.duration_s);
        step.dt_scale = self.dt_scale;
        step.max_increments = MAX_DROP_INCREMENTS;
        step.output_interval = Some(self.duration_s / f64::from(self.frames.saturating_sub(1).max(1)));
        step.history_interval = Some(self.duration_s / HISTORY_SAMPLES);
        step.nonlinear_geometry = self.nonlinear_geometry;
        Procedure::ExplicitDynamic(step)
    }
}

/// The job with linear elements on every body, and the warning when that changed a setting.
pub fn linear_job(job: &WireJob) -> (WireJob, Option<String>) {
    let mut linear = job.clone();
    let mut changed = linear.mesh.quadratic;
    linear.mesh.quadratic = false;
    for body in &mut linear.bodies {
        if let Some(mesh) = body.mesh.as_mut() {
            changed |= mesh.quadratic;
            mesh.quadratic = false;
        }
    }
    (linear, changed.then(|| LINEAR_MESH_WARNING.to_string()))
}

/// The checks of a drop test before meshing: the common checks, the settings, a density and a
/// valid hardening on every body, and no ties (the explicit solver does not bond faces yet).
pub fn validate_drop_test_job(job: &WireJob, asm: &Assembly<'_>, s: &DropSettings) -> Result<(), WorkerError> {
    validate_common(job, asm)?;
    let owner = Some("analysis");
    if !(s.drop_height_m.is_finite() && (0.0..=MAX_DROP_HEIGHT_M).contains(&s.drop_height_m)) {
        return Err(WorkerError::invalid(owner, format!("the drop height must lie between 0 and {MAX_DROP_HEIGHT_M} m, got {}", s.drop_height_m)));
    }
    if !s.initial_velocity_m_s.iter().all(|c| c.is_finite()) {
        return Err(WorkerError::invalid(owner, "the initial velocity must be finite"));
    }
    if s.unit_normal().is_none() {
        return Err(WorkerError::invalid_hint(
            owner,
            "the floor normal must be a finite, non-zero vector",
            "Give the direction from the floor up toward the part, such as [0, 0, 1].",
        ));
    }
    if vec3_norm(s.initial_velocity()) == 0.0 {
        return Err(WorkerError::invalid_hint(
            owner,
            "the part starts at rest: the drop height and the initial velocity are both zero",
            "Give a drop height (m) or an initial velocity toward the floor.",
        ));
    }
    if !(s.floor_offset_m.is_finite() && (0.0..=MAX_DROP_HEIGHT_M).contains(&s.floor_offset_m)) {
        return Err(WorkerError::invalid(
            owner,
            format!("the floor clearance must lie between 0 and {MAX_DROP_HEIGHT_M} m, got {}", s.floor_offset_m),
        ));
    }
    if !(s.floor_friction.is_finite() && (0.0..=MAX_FLOOR_FRICTION).contains(&s.floor_friction)) {
        return Err(WorkerError::invalid(owner, format!("the floor friction must lie between 0 and {MAX_FLOOR_FRICTION}, got {}", s.floor_friction)));
    }
    if !(s.duration_s.is_finite() && s.duration_s > 0.0 && s.duration_s <= MAX_DURATION_S) {
        return Err(WorkerError::invalid_hint(
            owner,
            format!("the simulated duration must lie in (0, {MAX_DURATION_S}] s, got {}", s.duration_s),
            "An impact lasts micro- to milliseconds; a duration such as 0.002 s covers it.",
        ));
    }
    let (lo, hi) = DROP_FRAMES;
    if !(lo..=hi).contains(&s.frames) {
        return Err(WorkerError::invalid(owner, format!("a drop test writes {lo} to {hi} frames, got {}", s.frames)));
    }
    if !(s.dt_scale.is_finite() && s.dt_scale > 0.1 && s.dt_scale <= 1.0) {
        return Err(WorkerError::invalid_hint(
            owner,
            format!("the time step scale must lie in (0.1, 1], got {}", s.dt_scale),
            "Use a fraction of the stable time step such as 0.85.",
        ));
    }
    for body in &asm.bodies {
        let m = body.material;
        if !m.density_kg_m3.is_some_and(|d| d.is_finite() && d > 0.0) {
            return Err(WorkerError::invalid_hint(
                Some(&m.name),
                format!("a drop test needs the material's mass, but material '{}' has no positive density", m.name),
                format!("Give material '{}' a positive density (kg/m³).", m.name),
            ));
        }
        nonlinear::validate_hardening(m)?;
    }
    if let Some(tie) = job.ties.first() {
        return Err(WorkerError::invalid_hint(
            Some(&tie.name),
            "a drop test cannot bond bodies with ties yet",
            "Drop each body on its own, or merge the bodies into one part.",
        ));
    }
    Ok(())
}

/// Maps an explicit solver failure onto the worker's errors (its kinds match the implicit ones).
fn explicit_error(e: fieldcraft_explicit::Error) -> WorkerError {
    use fieldcraft_explicit::Error as E;
    use fieldcraft_solver::Error as S;
    WorkerError::Solver(match e {
        E::Model(m) => S::Model(m),
        E::Invalid(m) => S::Invalid(m),
        E::NotSupported(m) => S::NotSupported(m),
        E::Element { label, source } => S::Element { label, source },
        E::Limit(m) => S::Limit(m),
        E::Unstable(m) => S::NotConverged(format!("the explicit solution became unstable ({m}); lower the time step scale")),
        E::Internal(m) => S::Internal(m),
    })
}

/// Per mesh node: the mean of `per_element` (in `labels` order, element label `e + 1` for mesh
/// element `e`) over the elements around it.
fn element_to_nodes(elements: &[Vec<u32>], n: usize, labels: &BTreeMap<u32, usize>, per_element: &[f64]) -> Vec<f64> {
    let mut sum = vec![0.0; n];
    let mut count = vec![0u32; n];
    for (e, conn) in elements.iter().enumerate() {
        let Some(v) = u32::try_from(e + 1).ok().and_then(|l| labels.get(&l)).and_then(|&k| per_element.get(k)).copied() else {
            continue;
        };
        if !v.is_finite() {
            continue;
        }
        for &node in conn {
            if let (Some(s), Some(c)) = (sum.get_mut(node as usize), count.get_mut(node as usize)) {
                *s += v;
                *c += 1;
            }
        }
    }
    sum.iter().zip(&count).map(|(s, &c)| if c > 0 { s / f64::from(c) } else { 0.0 }).collect()
}

/// One explicit frame per mesh node.
struct NodalFrame {
    time: f64,
    displacement: Vec<[f64; 3]>,
    von_mises: Vec<f64>,
    plastic_strain: Option<Vec<f64>>,
}

impl NodalFrame {
    fn new(frame: &Frame, qmesh_elements: &[Vec<u32>], n: usize, nodes: &BTreeMap<u32, usize>, elements: &BTreeMap<u32, usize>) -> Self {
        let displacement = (0..n)
            .map(|i| u32::try_from(i + 1).ok().and_then(|l| nodes.get(&l)).and_then(|&k| frame.displacement.get(k)).copied().unwrap_or_default())
            .collect();
        let vm_elem: Vec<f64> = frame.stress.iter().map(fieldcraft_fem::von_mises).collect();
        let von_mises = element_to_nodes(qmesh_elements, n, elements, &vm_elem);
        let plastic_strain = (!frame.plastic_strain.is_empty()).then(|| element_to_nodes(qmesh_elements, n, elements, &frame.plastic_strain));
        NodalFrame { time: frame.time, displacement, von_mises, plastic_strain }
    }

    fn max_displacement(&self) -> f64 {
        self.displacement.iter().map(|u| vec3_norm(*u)).filter(|v| v.is_finite()).fold(0.0, f64::max)
    }

    fn max_von_mises(&self) -> f64 {
        self.von_mises.iter().copied().filter(|v| v.is_finite()).fold(0.0, f64::max)
    }
}

/// `t = 0.25 ms`: the label of a frame at `time` seconds.
pub fn time_label(time: f64) -> String {
    if time.abs() < 1e-3 { format!("t={:.2} µs", time * 1e6) } else { format!("t={:.3} ms", time * 1e3) }
}

/// The index of the history sample nearest `time`.
fn nearest_sample(times: &[f64], time: f64) -> Option<usize> {
    let at = times.partition_point(|t| *t < time);
    [at.checked_sub(1), Some(at)].into_iter().flatten().filter(|&k| k < times.len()).min_by(|&a, &b| {
        let da = times.get(a).map_or(f64::INFINITY, |t| (t - time).abs());
        let db = times.get(b).map_or(f64::INFINITY, |t| (t - time).abs());
        da.total_cmp(&db)
    })
}

/// Solve a prepared drop test (with its linear mesh): place the floor under the lowest node,
/// start every node at the drop velocity, integrate in time and write the frames and summary.
pub fn solve_drop_test_job(
    job: &WireJob,
    prepared: Prepared,
    extra_warning: Option<String>,
    progress: ProgressSink<'_>,
) -> Result<SolveOutput, WorkerError> {
    let Prepared { qmesh, mut model, mut warnings, mesh_elapsed_ms, cad_volume_error_rel, layout, .. } = prepared;
    let s = DropSettings::of(&job.analysis)?;
    warnings.extend(extra_warning);
    let n_unit = s.unit_normal().ok_or_else(|| WorkerError::invalid(Some("analysis"), "the floor normal must not be zero"))?;
    let v0 = s.initial_velocity();
    if layout.is_multi() {
        warnings.push("The bodies of a drop test fall together but do not touch each other: only the floor is in contact".into());
    }

    // The floor: `floor_offset_m` below the lowest node along the normal.
    let min_proj = qmesh.points.iter().map(|p| p[0] * n_unit[0] + p[1] * n_unit[1] + p[2] * n_unit[2]).fold(f64::INFINITY, f64::min);
    if !min_proj.is_finite() {
        return Err(WorkerError::Internal("the drop test mesh has no nodes".into()));
    }
    let wall_point = n_unit.map(|c| (min_proj - s.floor_offset_m) * c);
    let labels: Vec<u32> = (1..=qmesh.points.len()).filter_map(|i| u32::try_from(i).ok()).collect();
    model.add_set(ALL_NODES_SET, Set { nodes: labels, ..Set::default() })?;

    // Gravity toward the floor unless the study brings its own.
    let own_gravity: Option<[f64; 3]> = active_loads(job).into_iter().find_map(|l| match l {
        WireLoad::Gravity { acceleration_m_s2, .. } => Some(*acceleration_m_s2),
        _ => None,
    });
    let gravity = match own_gravity {
        Some(g) => g,
        None => {
            let g = n_unit.map(|c| -G0 * c);
            model.add_load(GRAVITY_LOAD, Load::Gravity { acceleration: g, set: None })?;
            model.set_load_active(DROP_STEP, GRAVITY_LOAD, true)?;
            g
        }
    };

    let mut step = model.step(DROP_STEP).cloned().ok_or_else(|| WorkerError::Internal("the drop test has no explicit step".into()))?;
    let Procedure::ExplicitDynamic(explicit) = &mut step.procedure else {
        return Err(WorkerError::Internal("the drop test step is not explicit".into()));
    };
    explicit.initial_velocities = vec![InitialVelocity { set: ALL_NODES_SET.into(), velocity: v0 }];
    explicit.rigid_walls = vec![RigidWall {
        set: ALL_NODES_SET.into(),
        point: wall_point,
        normal: n_unit,
        friction: if s.floor_friction == 0.0 { Friction::NONE } else { Friction::coulomb(s.floor_friction) },
    }];
    model.replace_step(step)?;

    progress(WireStage::Solving, "Integrating the impact in time", 0.5);
    let solve_start = Instant::now();
    let (limits, threads) = solver_limits(job);
    let explicit_limits = ExplicitLimits { max_increments: MAX_DROP_INCREMENTS, max_dofs: limits.max_dofs, ..ExplicitLimits::default() };
    let res = fieldcraft_parallel::with_threads(threads, || solve_explicit(&model, Some(DROP_STEP), &explicit_limits)).map_err(explicit_error)?;
    let solve_elapsed_ms = solve_start.elapsed().as_millis() as u64;
    warnings.extend(res.warnings.iter().cloned());
    if !res.completed {
        warnings.push(format!(
            "The drop test stopped at its cap of {MAX_DROP_INCREMENTS} time increments, at t = {:.4e} s of {:.4e} s; shorten the duration or coarsen the mesh",
            res.time, s.duration_s
        ));
    }

    progress(WireStage::RecoveringStress, "Recovering the impact frames", 0.85);
    finish(job, &s, &qmesh, &layout, &res, v0, gravity, warnings, (mesh_elapsed_ms, solve_elapsed_ms, cad_volume_error_rel))
}

/// The frames, summary and fields of a solved drop test.
#[allow(clippy::too_many_arguments)]
fn finish(
    job: &WireJob,
    s: &DropSettings,
    qmesh: &fieldcraft_mesh::tet::QualityMesh,
    layout: &crate::assembly::BodyLayout,
    res: &ExplicitResult,
    v0: [f64; 3],
    gravity: [f64; 3],
    mut warnings: Vec<String>,
    timing: (u64, u64, Option<f64>),
) -> Result<SolveOutput, WorkerError> {
    let (mesh_elapsed_ms, solve_elapsed_ms, cad_volume_error_rel) = timing;
    let n_unit = s.unit_normal().unwrap_or([0.0, 0.0, 1.0]);
    let n = qmesh.points.len();
    let node_index = label_index(&res.nodes);
    let element_index = label_index(&res.elements);
    let nodal: Vec<NodalFrame> = res.frames.iter().map(|f| NodalFrame::new(f, &qmesh.elements, n, &node_index, &element_index)).collect();
    let plastic = layout.materials.iter().any(|m| nonlinear::fieldcraft_plastic(&job.analysis, m).is_some());

    // The floor force along its normal at every history sample.
    let h = &res.history;
    let contact: Vec<f64> = h.constraint_force.iter().map(|f| (f[0] * n_unit[0] + f[1] * n_unit[1] + f[2] * n_unit[2]).max(0.0)).collect();
    let peak_contact_force_n = contact.iter().copied().filter(|v| v.is_finite()).fold(0.0, f64::max);
    if peak_contact_force_n == 0.0 {
        warnings.push("The part did not reach the floor within the simulated duration; lengthen the duration or lower the floor clearance".into());
    }
    let mass = res.total_mass;
    let peak_deceleration_g = if mass > 0.0 { peak_contact_force_n / (mass * G0) } else { 0.0 };
    let min_dt_s = h.increment.iter().copied().filter(|d| d.is_finite() && *d > 0.0).fold(res.initial_increment, f64::min);
    let history: Vec<WireDropHistoryPoint> = nodal
        .iter()
        .map(|f| {
            let k = nearest_sample(&h.time, f.time);
            let energies = k.and_then(|k| h.energies.get(k)).copied().unwrap_or_default();
            WireDropHistoryPoint {
                time_s: f.time,
                max_displacement_m: f.max_displacement(),
                max_von_mises_pa: f.max_von_mises(),
                kinetic_energy_j: energies.kinetic,
                internal_energy_j: energies.internal,
                contact_force_n: k.and_then(|k| contact.get(k)).copied().unwrap_or(0.0),
            }
        })
        .collect();
    let peak = nodal.iter().enumerate().max_by(|a, b| a.1.max_von_mises().total_cmp(&b.1.max_von_mises())).map(|(k, _)| k);
    let peak_frame = peak.and_then(|k| nodal.get(k)).ok_or_else(|| WorkerError::Internal("the drop test wrote no frames".into()))?;
    let peak_von_mises_pa = peak_frame.max_von_mises();
    let peak_displacement_m = nodal.iter().map(NodalFrame::max_displacement).fold(0.0, f64::max);

    // Clearance fallen under the gravity toward the floor before the impact.
    let toward = -(gravity[0] * n_unit[0] + gravity[1] * n_unit[1] + gravity[2] * n_unit[2]);
    let impact_velocity_m_s = (vec3_norm(v0).powi(2) + 2.0 * toward.max(0.0) * s.floor_offset_m).sqrt();

    // Frames: at most `frames`, evenly thinned, keeping the first and the last.
    let surface = SurfaceMesh::new(qmesh);
    let frames: Vec<SurfaceFrame> = nonlinear::thin_indices(nodal.len(), s.frames as usize)
        .into_iter()
        .filter_map(|k| nodal.get(k))
        .map(|f| {
            let mut frame = nodal_frame(&surface, &time_label(f.time), &f.displacement, &f.von_mises);
            if plastic && let Some(p) = &f.plastic_strain {
                let values = surface.mesh_node.iter().map(|&m| p.get(m as usize).copied().unwrap_or(0.0) as f32).collect();
                frame.fields.push(scalar_field(FIELD_PLASTIC_STRAIN, "", FieldLocation::Node, values));
            }
            frame
        })
        .collect();
    let surface_max_von_mises_pa = frames
        .iter()
        .filter_map(|f| f.fields.first())
        .map(|f| f.values.iter().copied().filter(|v| v.is_finite()).fold(0.0f32, f32::max) as f64)
        .fold(0.0, f64::max);
    let surface_field: WireSurfaceField = surface.into_field(&layout.faces, frames);

    // The section-cut field and the volume export at the frame of the peak stress.
    let disp_mag: Vec<f64> = peak_frame.displacement.iter().map(|u| vec3_norm(*u)).collect();
    let mut volume_fields: Vec<(&str, &[f64])> = vec![(volume_field::VON_MISES, &peak_frame.von_mises), (volume_field::DISP_MAG, &disp_mag)];
    if plastic && let Some(p) = &peak_frame.plastic_strain {
        volume_fields.push((FIELD_PLASTIC_STRAIN, p));
    }
    let volume_field: Option<WireVolumeField> =
        volume_field::or_warn(volume_field::build(qmesh, &peak_frame.displacement, &volume_fields), &mut warnings);
    let volume_vtu = if job.export_volume_vtu {
        Some(vtu::fields_volume_vtu(qmesh, &peak_frame.displacement, &volume_fields, &layout.cell_body_ids())?)
    } else {
        None
    };

    let drop = WireDropSummary {
        impact_velocity_m_s,
        duration_s: res.time,
        increments: res.increments,
        min_dt_s,
        peak_von_mises_pa,
        peak_displacement_m,
        peak_contact_force_n,
        peak_deceleration_g,
        energy_balance_rel: res.energy.relative_error(res.initial_kinetic),
        history,
    };
    let dofs = 3 * res.nodes.len();
    let summary = WireResultSummary {
        protocol_version: PROTOCOL_VERSION,
        job_id: job.job_id.clone(),
        study_id: job.study_id.clone(),
        node_count: n,
        element_count: qmesh.elements.len(),
        dof_count: dofs,
        equation_count: dofs,
        factor_entries: 0,
        mesh_volume_m3: qmesh.report.volume,
        cad_volume_error_rel,
        min_scaled_jacobian: qmesh.report.output.min_scaled_jacobian,
        straightened_edges: qmesh.report.straightened,
        unsnapped_vertices: qmesh.report.unsnapped,
        max_displacement_m: peak_displacement_m,
        max_von_mises_pa: peak_von_mises_pa,
        min_safety_factor: min_safety_factor(layout, &peak_frame.von_mises),
        applied_force_n: [0.0; 3],
        reaction_force_n: [0.0; 3],
        equilibrium_error_rel: 0.0,
        strain_energy_j: res.energy.internal,
        mesh_elapsed_ms,
        solve_elapsed_ms,
        warnings,
        surface_field_file: Some("surface_field.bin".into()),
        surface_max_von_mises_pa,
        stress_is_nodal_averaged: true,
        worker_fingerprint: worker_info().cache_fingerprint(),
        mesh_quality: Some(diagnostics::mesh_quality(qmesh)),
        stress_jump: None,
        volume_vtu_file: None,
        modal: None,
        buckling: None,
        body_summaries: count_body_summaries(layout),
        thermal: None,
        nonlinear: None,
        transient_thermal: None,
        harmonic: None,
        fatigue: None,
        volume_field_file: None,
        topology: None,
        drop_test: Some(drop),
        psd: None,
        cfd: None,
    };
    Ok(SolveOutput { summary, surface_field, volume_vtu, volume_field })
}

// ---------------------------------------------------------------- analytical oracle

/// Impact speed of the oracle block (m/s).
pub const ORACLE_SPEED_M_S: f64 = 2.0;

/// A `20 × 20 × 20 mm` steel block (linear Tet4 of 4 mm) moving at 2 m/s onto a frictionless
/// floor `0.1 mm` below it, `0.25 ms`, 10 frames.
pub fn drop_block_job() -> WireJob {
    let mut job = oracles::job(
        "oracle-drop-block",
        build_box_geometry_mm(20.0, 20.0, 20.0),
        fx_sim_wire::WireMeshSettings { quadratic: false, ..oracles::mesh(0.004) },
        Vec::new(),
        Vec::new(),
    );
    job.analysis = WireAnalysisType::DropTest {
        drop_height_m: 0.0,
        initial_velocity_m_s: [0.0, 0.0, -ORACLE_SPEED_M_S],
        floor_normal: [0.0, 0.0, 1.0],
        floor_offset_m: 0.0001,
        floor_friction: 0.0,
        duration_s: 0.00025,
        frames: 10,
        dt_scale: 0.85,
        nonlinear_geometry: true,
    };
    job
}

/// Gate 14 (1): the block hits the floor (a wall force, a stress and a deceleration above 10 g),
/// conserves energy to 5%, rebounds, and writes `FXSF` (≥ 5 frames) and `FXVF` fields that
/// decode. The plane-wave stress `ρ c_L v` bounds the peak stress from below to within the
/// mesh's smearing.
pub fn drop_block_oracle() -> OracleResult<Vec<Check>> {
    let out = crate::SimBackend::solve(&crate::FieldCraftBackend, &drop_block_job(), &mut crate::no_progress())?;
    drop_block_checks(&out)
}

pub fn drop_block_checks(out: &SolveOutput) -> OracleResult<Vec<Check>> {
    let d = out.summary.drop_test.as_ref().ok_or("the drop test wrote no drop summary")?;
    let surface = WireSurfaceField::from_bytes(&out.surface_field.to_bytes()?)?;
    let volume = WireVolumeField::from_bytes(&out.volume_field.as_ref().ok_or("no volume field")?.to_bytes()?)?;
    let frames_ok = surface.frames.iter().all(|f| f.fields.iter().any(|x| x.name == volume_field::VON_MISES));
    let volume_ok = volume.field(volume_field::VON_MISES).is_some() && volume.tet_corners.len() == out.summary.element_count;
    let first_ke = d.history.first().map_or(0.0, |p| p.kinetic_energy_j);
    let last_ke = d.history.last().map_or(0.0, |p| p.kinetic_energy_j);
    Ok(vec![
        Check::at_least("peak floor contact force (N) > 0", d.peak_contact_force_n, 1.0),
        Check::at_least("peak von Mises stress (Pa) > 0", d.peak_von_mises_pa, 1.0),
        Check::at_least("peak deceleration (g) > 10", d.peak_deceleration_g, 10.0),
        Check::at_most("energy balance (relative) < 5%", d.energy_balance_rel, 0.05),
        Check::new("impact velocity (m/s) ≈ 2.0", d.impact_velocity_m_s, ORACLE_SPEED_M_S, 0.01),
        Check::at_least("rebound keeps kinetic energy (KE_end / KE_0)", last_ke / first_ke.max(f64::MIN_POSITIVE), 0.5),
        Check::at_least("FXSF v2 frames (≥ 5)", surface.frames.len() as f64, 5.0),
        Check::new("FXSF frames carry von_mises_avg", f64::from(u8::from(frames_ok)), 1.0, 0.0),
        Check::new("FXVF v1 peak-stress field decodes", f64::from(u8::from(volume_ok)), 1.0, 0.0),
    ])
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;
    use crate::{FieldCraftBackend, SimBackend, no_progress};
    use fx_sim_wire::WireErrorCode;

    fn assert_checks(checks: &[Check]) {
        for c in checks {
            println!("{}", c.line());
        }
        for c in checks {
            assert!(c.passes(), "{}", c.line());
        }
    }

    fn edit(edit: impl FnOnce(&mut DropSettings)) -> WireJob {
        let mut job = drop_block_job();
        let mut s = DropSettings::of(&job.analysis).unwrap();
        edit(&mut s);
        job.analysis = WireAnalysisType::DropTest {
            drop_height_m: s.drop_height_m,
            initial_velocity_m_s: s.initial_velocity_m_s,
            floor_normal: s.floor_normal,
            floor_offset_m: s.floor_offset_m,
            floor_friction: s.floor_friction,
            duration_s: s.duration_s,
            frames: s.frames,
            dt_scale: s.dt_scale,
            nonlinear_geometry: s.nonlinear_geometry,
        };
        job
    }

    #[test]
    fn steel_block_rebounds_from_the_floor() {
        let out = FieldCraftBackend.solve(&drop_block_job(), &mut no_progress()).expect("drop test solves");
        let d = out.summary.drop_test.clone().expect("drop summary");
        println!("{:?}", DropSummaryLine(&d));
        println!("warnings: {:?}", out.summary.warnings);
        assert_checks(&drop_block_checks(&out).expect("checks"));
        assert!(!out.summary.warnings.iter().any(|w| w == LINEAR_MESH_WARNING));
    }

    struct DropSummaryLine<'a>(&'a WireDropSummary);
    impl std::fmt::Debug for DropSummaryLine<'_> {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            let d = self.0;
            write!(
                f,
                "v={} t={} inc={} dt_min={:e} vm={:e} u={:e} F={:e} g={} balance={:e} frames={}",
                d.impact_velocity_m_s,
                d.duration_s,
                d.increments,
                d.min_dt_s,
                d.peak_von_mises_pa,
                d.peak_displacement_m,
                d.peak_contact_force_n,
                d.peak_deceleration_g,
                d.energy_balance_rel,
                d.history.len()
            )
        }
    }

    #[test]
    fn drop_height_gives_the_free_fall_speed() {
        let s = DropSettings::of(
            &edit(|s| {
                s.initial_velocity_m_s = [0.0; 3];
                s.drop_height_m = 0.203_943;
                s.floor_normal = [0.0, 0.0, 2.0];
            })
            .analysis,
        )
        .unwrap();
        let v = s.initial_velocity();
        assert!(v[0] == 0.0 && v[1] == 0.0 && (v[2] + 2.0).abs() < 1e-5, "{v:?}");
    }

    #[test]
    fn quadratic_meshes_become_linear_with_a_warning() {
        let mut job = drop_block_job();
        job.mesh.quadratic = true;
        let (linear, warning) = linear_job(&job);
        assert!(!linear.mesh.quadratic);
        assert_eq!(warning.as_deref(), Some(LINEAR_MESH_WARNING));
        assert_eq!(linear_job(&drop_block_job()).1, None);
    }

    #[test]
    fn hostile_drop_settings_are_refused() {
        let cases = vec![
            edit(|s| s.floor_normal = [0.0; 3]),
            edit(|s| s.floor_normal = [f64::NAN, 0.0, 1.0]),
            edit(|s| {
                s.initial_velocity_m_s = [0.0; 3];
                s.drop_height_m = 0.0;
            }),
            edit(|s| s.drop_height_m = -1.0),
            edit(|s| s.initial_velocity_m_s = [f64::INFINITY, 0.0, 0.0]),
            edit(|s| s.floor_offset_m = -1e-3),
            edit(|s| s.floor_friction = 2.5),
            edit(|s| s.duration_s = 0.0),
            edit(|s| s.duration_s = 5.0),
            edit(|s| s.frames = 1),
            edit(|s| s.frames = 61),
            edit(|s| s.dt_scale = 0.1),
            edit(|s| s.dt_scale = 1.5),
            {
                let mut j = drop_block_job();
                j.material.density_kg_m3 = None;
                j
            },
        ];
        for job in &cases {
            let err = match FieldCraftBackend.solve(job, &mut no_progress()) {
                Ok(_) => panic!("{:?} solved", job.analysis),
                Err(e) => e.to_wire(),
            };
            assert_eq!(err.code, WireErrorCode::InvalidInput, "{:?}: {err:?}", job.analysis);
        }
    }

    #[test]
    fn a_shell_drop_test_is_refused_cleanly() {
        let mut job = drop_block_job();
        job.shell = Some(fx_sim_wire::WireShellSection { face_names: Vec::new(), thickness_m: 0.001, offset: 0.0 });
        let err = match FieldCraftBackend.solve(&job, &mut no_progress()) {
            Ok(_) => panic!("a shell drop test solved"),
            Err(e) => e.to_wire(),
        };
        assert_eq!(err.code, WireErrorCode::InvalidInput, "{err:?}");
        assert!(err.message.contains("drop test"), "{}", err.message);
    }

    #[test]
    fn time_labels_read_in_micro_or_milliseconds() {
        assert_eq!(time_label(2.5e-4), "t=250.00 µs");
        assert_eq!(time_label(1.5e-3), "t=1.500 ms");
    }

    #[test]
    fn nearest_sample_picks_the_closest_time() {
        let t = [0.0, 1.0, 2.0, 3.0];
        assert_eq!(nearest_sample(&t, 1.4), Some(1));
        assert_eq!(nearest_sample(&t, 1.6), Some(2));
        assert_eq!(nearest_sample(&t, 9.0), Some(3));
        assert_eq!(nearest_sample(&[], 1.0), None);
    }
}
