//! Phase 5B explicit dynamics drop test: a free body dropped onto a rigid floor plane.
//!
//! The study is solved by FieldCraft's explicit central-difference solver
//! ([`fieldcraft_explicit::solve_explicit`]; Belytschko, Liu, Moran, Elkhodary, *Nonlinear Finite
//! Elements for Continua and Structures*, 2nd ed., 2014, Box 6.1) on linear Bonet–Burton
//! average-nodal-pressure tetrahedra, so the mesh is always linear (Tet4): a quadratic setting is
//! ignored with a warning.
//!
//! - Every node starts with the drop velocity: by default (`AddToDropHeight`), `√(2 g₀ h)` toward
//!   the floor (`h` the drop height, `g₀ = 9.80665 m/s²`) plus `initial_velocity_m_s`; in
//!   `ReplaceDropHeight` mode, `initial_velocity_m_s` directly (`drop_height_m` is ignored).
//! - The floor is a rigid wall perpendicular to the unit `floor_normal` `n`, `floor_offset_m`
//!   below the lowest node (`min_i x_i · n`), acting on every node with Coulomb friction.
//! - Gravity `−g₀ n` acts unless the study has its own gravity load; other mechanical loads act
//!   as constant forces. Supports are ignored: the floor is the body's only support.
//! - With a yield stress and a hardening modulus the material is bilinear J2 plastic.
//!
//! Warnings that keep the peak stress honest:
//!
//! - an elastic material (a yield stress but no hardening modulus) whose peak von Mises stress is
//!   above its yield stress: the model cannot yield, so stress above yield is not physical;
//! - a point contact ([`point_contact`]): the part first meets the floor at a corner (at most
//!   [`POINT_CONTACT_NODES`] lowest nodes), at the peak stress at most that many nodes touch the
//!   floor, and the peak-stress node is next to them, so the whole floor force passes through one
//!   point and the elastic stress there is a singularity that keeps rising as the mesh is refined
//!   (with plasticity, the struck body's plastic strain there depends on the mesh);
//! - a time-step collapse: the smallest stable increment below [`DT_COLLAPSE_RATIO`] of the first,
//!   an element squashed to a fraction of its size. The final increment of a run, cut short to
//!   land on the step's end, is left out of the smallest increment ([`smallest_increment`]).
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
    FIELD_PLASTIC_STRAIN, FieldLocation, PROTOCOL_VERSION, SurfaceFrame, WireAnalysisType, WireBodySummary, WireConstraint, WireDropHistoryPoint,
    WireDropSummary, WireDropVelocityMode, WireJob, WireLoad, WireMaterial, WireResultSummary, WireStage, WireSurfaceField, WireVolumeField,
};

use crate::assembly::Assembly;
use crate::errors::WorkerError;
use crate::oracles::{self, Check, OracleResult};
use crate::psd::{G0, nodal_frame, slice_peak_or_nan};
use crate::{
    Prepared, ProgressSink, SolveOutput, SurfaceMesh, active_loads, build_box_geometry_mm, diagnostics, label_index, nonlinear, scalar_field,
    solver_limits, validate_common, vec3_norm, volume_field, vtu, worker_info,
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
/// Numbers the impact pass may keep in its frames together (8 bytes each): its frame spacing
/// grows past one time step only when every step's frame would not fit.
pub const IMPACT_OUTPUT_VALUES: usize = 12_000_000;
/// The stable time increment of a run falling below this share of its first one means an element
/// was squashed to a fraction of its size. A linear tetrahedron's critical increment is its
/// smallest height over the dilatational wave speed (Belytschko et al. 2014, §6.3), and the wave
/// speed of an elastic or hardening material does not rise under load, so a quarter means an
/// element compressed to a quarter of its height: 75% strain, far past what a small-strain
/// material law represents. The bulk viscosity alone takes the increment to about 0.94 of its
/// value at rest in a compression wave, and the 2% squeeze of a corner element under a 3 m/s
/// impact moves it by about as much, so the threshold sits well clear of an undistorted run.
pub const DT_COLLAPSE_RATIO: f64 = 0.25;
/// At the peak stress, a floor contact through at most this many mesh nodes is a point contact:
/// a corner (one node), or a corner meshed across an element face or a short edge of a coarse
/// mesh (two or three); a longer edge or a face touching puts a row or a patch of nodes on the
/// floor.
pub const POINT_CONTACT_NODES: usize = 3;
/// A point contact's peak-stress node lies within this many local element sizes (the longest edge
/// of the elements at the touching nodes) of a touching node. A node's von Mises stress is the
/// mean of its elements', so the singular stress of the elements at the contact node shows at
/// every node of those elements, one element size away; the second size allows for the next ring
/// of a graded mesh and for the stress wave spreading from the contact between output frames.
/// A peak farther away is not the contact's.
const PEAK_NEAR_CONTACT_SIZES: f64 = 2.0;
/// A node within this share of the mesh's bounding-box diagonal of the floor plane is on it (the
/// kinematic wall lands a node exactly on the plane, to round-off).
const ON_FLOOR_TOLERANCE: f64 = 1e-6;
/// Warning when a quadratic mesh setting is replaced by linear tetrahedra.
pub const LINEAR_MESH_WARNING: &str = "The drop test meshes with linear tetrahedra (Tet4): the explicit solver integrates average-nodal-pressure Tet4 elements, so the quadratic element setting is ignored";

/// The settings of a drop test.
#[derive(Debug, Clone, PartialEq)]
pub struct DropSettings {
    pub drop_height_m: f64,
    pub initial_velocity_m_s: [f64; 3],
    /// The resolved mode ([`WireDropVelocityMode::resolve`]): a job without `velocity_mode` and a
    /// non-zero initial velocity replaces the drop height, as before the field existed.
    pub velocity_mode: WireDropVelocityMode,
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
                velocity_mode,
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
                velocity_mode: WireDropVelocityMode::resolve(velocity_mode, initial_velocity_m_s),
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

    /// The velocity every node starts with:
    /// - [`WireDropVelocityMode::AddToDropHeight`]: `√(2 g₀ h)` toward the floor (`-floor_normal`)
    ///   plus `initial_velocity_m_s`;
    /// - [`WireDropVelocityMode::ReplaceDropHeight`]: `initial_velocity_m_s` directly
    ///   (`drop_height_m` is ignored).
    pub fn initial_velocity(&self) -> [f64; 3] {
        match self.velocity_mode {
            WireDropVelocityMode::AddToDropHeight => {
                let speed = (2.0 * G0 * self.drop_height_m.max(0.0)).sqrt();
                let v_drop = self.unit_normal().map_or([0.0; 3], |n| n.map(|c| -speed * c));
                std::array::from_fn(|k| v_drop[k] + self.initial_velocity_m_s[k])
            }
            WireDropVelocityMode::ReplaceDropHeight => self.initial_velocity_m_s,
        }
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
        return match s.velocity_mode {
            WireDropVelocityMode::ReplaceDropHeight => Err(WorkerError::invalid_hint(
                owner,
                "the part starts at rest: velocity_mode is replace_drop_height, so drop_height_m is ignored and initial_velocity_m_s is zero",
                "Give a non-zero initial velocity, or use velocity_mode add_to_drop_height with a positive drop height.",
            )),
            WireDropVelocityMode::AddToDropHeight => {
                let message = if s.drop_height_m == 0.0 && vec3_norm(s.initial_velocity_m_s) == 0.0 {
                    "the part starts at rest: the drop height and the initial velocity are both zero"
                } else {
                    "the part starts at rest: the drop-height fall velocity and initial_velocity_m_s cancel to zero"
                };
                Err(WorkerError::invalid_hint(owner, message, "Give a drop height (m) or an initial velocity toward the floor."))
            }
        };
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
        E::Unstable(m) => S::NotConverged(format!(
            "the explicit solution became unstable ({m}); try a slightly coarser mesh, a shorter duration, or a lower drop height"
        )),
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

/// Warning when mechanical supports are attached to a drop test: the body falls freely onto
/// the rigid floor (its only support), so mechanical supports are ignored.
fn ignored_supports_warning(constraints: &[WireConstraint]) -> Option<String> {
    let names: Vec<String> = constraints
        .iter()
        .filter(|c| {
            matches!(
                c,
                WireConstraint::Fixed { .. }
                    | WireConstraint::Displacement { .. }
                    | WireConstraint::Cylindrical { .. }
                    | WireConstraint::Frictionless { .. }
                    | WireConstraint::Symmetry { .. }
            )
        })
        .map(|c| format!("'{}'", c.name()))
        .collect();
    if names.is_empty() {
        return None;
    }
    let (subject, verb, pronoun) = if names.len() == 1 { ("Mechanical support", "is", "it") } else { ("Mechanical supports", "are", "them") };
    Some(format!(
        "{subject} {} {verb} ignored in a drop test: the body falls freely onto the rigid floor, which is its only support; remove {pronoun} if a free drop was not intended",
        names.join(", ")
    ))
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
    warnings.extend(job.analysis.legacy_drop_velocity_warning(&job.study_id));
    warnings.extend(ignored_supports_warning(&job.constraints));
    let v0 = s.initial_velocity();
    if layout.is_multi() {
        warnings.push("The bodies of a drop test fall together but do not touch each other: only the floor is in contact".into());
    }

    let gravity = drop_model(job, &s, &qmesh, &mut model)?;

    progress(WireStage::Solving, "Integrating the impact in time", 0.5);
    let solve_start = Instant::now();
    let (limits, threads) = solver_limits(job);
    let explicit_limits = ExplicitLimits { max_increments: MAX_DROP_INCREMENTS, max_dofs: limits.max_dofs, ..ExplicitLimits::default() };
    let res = crate::progress::Relay::new(WireStage::Solving, "Integrating the impact in time", 0.5, 0.75)
        .label(&|st| time_progress_label("Impact time", st))
        .run(progress, || crate::progress::with_threads(threads, || solve_explicit(&model, Some(DROP_STEP), &explicit_limits)))?
        .map_err(explicit_error)?;
    let solve_elapsed_ms = solve_start.elapsed().as_millis() as u64;
    warnings.extend(res.warnings.iter().cloned());
    if !res.completed {
        warnings.push(format!(
            "The drop test stopped at its cap of {MAX_DROP_INCREMENTS} time increments, at t = {:.4e} s of {:.4e} s; shorten the duration or coarsen the mesh",
            res.time, s.duration_s
        ));
    }

    progress(WireStage::RecoveringStress, "Tracking the impact peak at every time step", 0.75);
    let peak_start = Instant::now();
    let impact = crate::progress::Relay::new(WireStage::RecoveringStress, "Tracking the impact peak at every time step", 0.75, 0.85)
        .label(&|st| time_progress_label("Impact peak pass", st))
        .run(progress, || {
            crate::progress::with_threads(threads, || impact_pass(job, &s, &model, &qmesh, &layout, &res, v0, gravity, &explicit_limits))
        })??;
    let solve_elapsed_ms = solve_elapsed_ms + peak_start.elapsed().as_millis() as u64;

    progress(WireStage::RecoveringStress, "Recovering the impact frames", 0.85);
    finish(job, &s, &qmesh, &layout, &res, impact, v0, warnings, (mesh_elapsed_ms, solve_elapsed_ms, cad_volume_error_rel))
}

/// How an explicit run's progress snapshot reads: `Impact time 1.20 ms of 5.00 ms`, or in µs
/// for a run shorter than a millisecond (FieldCraft counts the simulated time of its `Time` stage).
fn time_progress_label(what: &str, st: &fieldcraft_model::progress::State) -> String {
    match st.total {
        Some(end) if st.stage == "Time" && end < 1e-3 => format!("{what} {:.1} µs of {:.1} µs", st.done * 1e6, end * 1e6),
        Some(end) if st.stage == "Time" => format!("{what} {:.2} ms of {:.2} ms", st.done * 1e3, end * 1e3),
        _ => st.line(),
    }
}

/// Completes a prepared drop test's model: the floor `floor_offset_m` below the lowest node,
/// every node at the drop velocity, and gravity toward the floor unless the study has its own.
/// Returns the gravity that acts.
fn drop_model(
    job: &WireJob,
    s: &DropSettings,
    qmesh: &fieldcraft_mesh::tet::QualityMesh,
    model: &mut fieldcraft_model::Model,
) -> Result<[f64; 3], WorkerError> {
    let n_unit = s.unit_normal().ok_or_else(|| WorkerError::invalid(Some("analysis"), "the floor normal must not be zero"))?;
    let v0 = s.initial_velocity();
    let wall_point = floor_point(s, qmesh, n_unit).ok_or_else(|| WorkerError::Internal("the drop test mesh has no nodes".into()))?;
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
    Ok(gravity)
}

/// A point on the floor: `floor_offset_m` below the lowest node along the unit normal `n`.
fn floor_point(s: &DropSettings, qmesh: &fieldcraft_mesh::tet::QualityMesh, n: [f64; 3]) -> Option<[f64; 3]> {
    let min_proj = qmesh.points.iter().map(|p| p[0] * n[0] + p[1] * n[1] + p[2] * n[2]).fold(f64::INFINITY, f64::min);
    min_proj.is_finite().then(|| n.map(|c| (min_proj - s.floor_offset_m) * c))
}

/// The smallest time increment of a run's history (`initial` its first increment), leaving out
/// the last sample: the solver cuts the final increment short to land exactly on the step's end,
/// so it can be any sliver of a stable step and says nothing about the elements.
fn smallest_increment(increments: &[f64], initial: f64) -> f64 {
    let stable = increments.split_last().map_or(increments, |(_, rest)| rest);
    stable.iter().copied().filter(|d| d.is_finite() && *d > 0.0).fold(initial, f64::min)
}

/// The warning when the stable time increment fell below [`DT_COLLAPSE_RATIO`] of the first one.
fn time_step_collapse_warning(min_dt_s: f64, initial_dt_s: f64) -> Option<String> {
    (initial_dt_s > 0.0 && min_dt_s.is_finite() && min_dt_s < DT_COLLAPSE_RATIO * initial_dt_s).then(|| {
        format!(
            "The stable time step fell to {:.2}% of its starting value during the impact ({:.3e} µs from {:.3e} µs): an element was squashed \
to a fraction of its size, most likely at the contact, so the peak stress there is unreliable; refine the mesh at the contact (+ Refine Face in \
the Mesh section) or round the corner or edge that strikes first",
            100.0 * min_dt_s / initial_dt_s,
            min_dt_s * 1e6,
            initial_dt_s * 1e6
        )
    })
}

/// The plane tolerance for `points`: [`ON_FLOOR_TOLERANCE`] of their bounding-box diagonal.
fn floor_tolerance(points: &[[f64; 3]]) -> f64 {
    let (lo, hi) = points.iter().fold(([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]), |(lo, hi), p| {
        (std::array::from_fn(|k| lo[k].min(p[k])), std::array::from_fn(|k| hi[k].max(p[k])))
    });
    ON_FLOOR_TOLERANCE * vec3_norm(std::array::from_fn(|k| hi[k] - lo[k]))
}

/// A floor contact through at most [`POINT_CONTACT_NODES`] nodes that carries the peak stress.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PointContact {
    /// Mesh nodes on the floor at the peak stress.
    touching: usize,
    /// The touching node nearest the peak-stress node (0-based).
    node: usize,
}

/// The point contact at the peak stress, if there is one, of a mesh with node `points` and
/// element connectivity `elements` (0-based), displaced by `displacement` with nodal von Mises
/// stress `von_mises`, against the floor plane through `wall_point` with unit normal `n`. All of:
///
/// - the part first meets the floor at no more than [`POINT_CONTACT_NODES`] nodes: its lowest
///   nodes along the normal (the drop is a translation until it strikes), so a flat face that
///   lands level never counts, whatever few nodes still touch as it rebounds;
/// - at the peak stress 1 to [`POINT_CONTACT_NODES`] nodes touch the floor;
/// - the peak-stress node lies within [`PEAK_NEAR_CONTACT_SIZES`] local element sizes of one of
///   them, so the peak is the contact's and not one elsewhere in the part.
fn point_contact(
    points: &[[f64; 3]],
    elements: &[Vec<u32>],
    frame: (&[[f64; 3]], &[f64]),
    wall_point: [f64; 3],
    n: [f64; 3],
) -> Option<PointContact> {
    let (displacement, von_mises) = frame;
    let tolerance = floor_tolerance(points);
    let along = |p: [f64; 3]| (0..3).map(|k| p[k] * n[k]).sum::<f64>();
    let lowest = points.iter().map(|&p| along(p)).fold(f64::INFINITY, f64::min);
    if !lowest.is_finite() || points.iter().filter(|&&p| along(p) <= lowest + tolerance).count() > POINT_CONTACT_NODES {
        return None;
    }
    let deformed = |i: usize| -> Option<[f64; 3]> {
        let (p, u) = (points.get(i)?, displacement.get(i)?);
        Some(std::array::from_fn(|k| p[k] + u[k]))
    };
    let floor = along(wall_point);
    let touching: Vec<usize> = (0..points.len()).filter(|&i| deformed(i).is_some_and(|q| along(q) - floor <= tolerance)).collect();
    if !(1..=POINT_CONTACT_NODES).contains(&touching.len()) {
        return None;
    }
    let peak = von_mises.iter().enumerate().filter(|(_, v)| v.is_finite()).max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i)?;
    // The local element size: the longest edge of the elements at the touching nodes.
    let mut size = 0.0f64;
    for conn in elements.iter().filter(|c| c.iter().any(|&v| touching.contains(&(v as usize)))) {
        for (a, &i) in conn.iter().enumerate() {
            for &j in conn.iter().skip(a + 1) {
                if let (Some(p), Some(q)) = (points.get(i as usize), points.get(j as usize)) {
                    size = size.max(vec3_norm(std::array::from_fn(|k| p[k] - q[k])));
                }
            }
        }
    }
    let at = deformed(peak)?;
    let (distance, node) = touching
        .iter()
        .filter_map(|&i| deformed(i).map(|q| (vec3_norm(std::array::from_fn(|k| q[k] - at[k])), i)))
        .min_by(|a, b| a.0.total_cmp(&b.0))?;
    (size > 0.0 && distance <= PEAK_NEAR_CONTACT_SIZES * size).then_some(PointContact { touching: touching.len(), node })
}

/// The warning for a point contact through `touching` nodes; `plastic` when the struck body's
/// material can yield.
fn point_contact_warning(touching: usize, plastic: bool) -> Option<String> {
    let consequence = if plastic {
        "the plastic strain there gathers in the few elements at that point and changes with the mesh size"
    } else {
        "in an elastic model the stress under a point load has no finite limit and keeps rising as the mesh is refined, so the peak stress at the \
contact is not a reliable value"
    };
    // One node is a corner; two or three can be a corner meshed across an element face or a
    // short edge of a coarse mesh.
    let (struck, through, round) = if touching == 1 {
        ("a corner struck first", "one point", "the corner")
    } else {
        ("a corner or a short edge struck first", "a point or a short edge", "the corner or edge")
    };
    (1..=POINT_CONTACT_NODES).contains(&touching).then(|| {
        format!(
            "At the peak stress only {touching} mesh node{} touched the floor, next to the most stressed point ({struck}), so the whole floor force \
went through {through}: {consequence}; refine the mesh at the contact (+ Refine Face in the Mesh section) to see the trend, or round {round} so \
the load spreads over an area",
            if touching == 1 { "" } else { "s" }
        )
    })
}

/// The warning when the peak von Mises stress `peak_pa` of an elastic material `m` (a yield stress
/// but no hardening modulus) is above its yield stress.
fn elastic_above_yield_warning(m: &WireMaterial, peak_pa: f64) -> Option<String> {
    let yield_pa = m.yield_pa.filter(|y| y.is_finite() && *y > 0.0)?;
    (m.hardening_modulus_pa.is_none() && peak_pa.is_finite() && peak_pa > yield_pa).then(|| {
        format!(
            "The peak von Mises stress in '{}' ({:.0} MPa) is above its yield strength ({:.0} MPa), but the material is elastic in this drop test \
(it has a yield strength and no hardening modulus), so stress above yield is not physical: the real part would yield locally, which caps the \
stress near the yield strength and absorbs energy; give the material a hardening modulus (0 for perfectly plastic) to model yielding",
            m.name,
            peak_pa * 1e-6,
            yield_pa * 1e-6
        )
    })
}

/// What the impact pass found: the peak at (nearly) every explicit time step through the impact,
/// which the output frames (`duration / (frames − 1)` apart) can step over.
struct ImpactPeak {
    /// The frame of the highest nodal von Mises stress, on the main run's time axis and
    /// displacement (`None` when no stress built up).
    frame: Option<NodalFrame>,
    /// Floor force (N) and energies at that frame.
    contact_force_n: f64,
    energies: fieldcraft_explicit::Energies,
    /// Largest floor force along the normal over every step (N), averaged over
    /// [`FORCE_WINDOW_TRANSITS`] critical increments.
    peak_contact_force_n: f64,
    /// First and last time with a floor force (s), at step resolution.
    contact: Option<(f64, f64)>,
    /// Observed center-of-mass speed immediately before first floor contact (m/s), when contact occurred.
    observed_impact_speed_m_s: Option<f64>,
    /// Time between the pass's frames (s) and the smallest time step it took (s).
    spacing_s: f64,
    min_dt_s: f64,
    /// Per-body peak nodal von Mises stress (Pa) and displacement (m) across every step of the
    /// impact pass (empty for a single-body study).
    body_peak_vm: Vec<f64>,
    body_peak_disp: Vec<f64>,
}

/// Observed center-of-mass speed magnitude `|momentum| / total_mass` immediately before the first
/// history sample with a positive normal floor force (or at sample 0 when the body starts touching
/// the floor). Returns `None` when no floor contact occurred in `history`.
fn observed_contact_speed(history: &fieldcraft_explicit::History, total_mass: f64, n_unit: [f64; 3]) -> Option<f64> {
    if !(total_mass.is_finite() && total_mass > 0.0) {
        return None;
    }
    let first = history.constraint_force.iter().position(|f| {
        let fn_n = f[0] * n_unit[0] + f[1] * n_unit[1] + f[2] * n_unit[2];
        fn_n.is_finite() && fn_n > 0.0
    })?;
    let pre = first.saturating_sub(1);
    let p = history.momentum.get(pre)?;
    let speed = vec3_norm(*p) / total_mass;
    speed.is_finite().then_some(speed)
}

fn max_preserving_nan(a: f64, b: f64) -> f64 {
    if !a.is_finite() || !b.is_finite() { f64::NAN } else { a.max(b) }
}

/// Element wave transits (critical time increments) the reported floor force is averaged over.
///
/// The rigid floor stops the first layer of nodes within one time step, so the per-step force
/// starts with a spike of about `m_layer v / Δt` (two to six times the plane-wave force
/// `ρ c_L v A`, depending on where the touch falls within the step): a mesh artefact. Averaging
/// over ten transits of a wave through one element removes it while keeping any feature longer
/// than ten elements, such as the plateau of the impact.
pub const FORCE_WINDOW_TRANSITS: f64 = 10.0;

/// The largest mean of `values` over a trailing window `window` long (time-weighted: each sample
/// holds over the step before it), over samples at `times`.
fn windowed_peak(times: &[f64], values: &[f64], window: f64) -> f64 {
    let n = times.len().min(values.len());
    let mut cum = Vec::with_capacity(n);
    let mut sum = 0.0;
    for k in 0..n {
        let dt = if k == 0 { 0.0 } else { times.get(k).copied().unwrap_or(0.0) - times.get(k - 1).copied().unwrap_or(0.0) };
        let v = values.get(k).copied().filter(|v| v.is_finite()).unwrap_or(0.0);
        sum += v * dt.max(0.0);
        cum.push(sum);
    }
    let raw = values.iter().copied().filter(|v| v.is_finite()).fold(0.0, f64::max);
    if window.is_nan() || window <= 0.0 || n < 2 {
        return raw;
    }
    let mut best: f64 = 0.0;
    let mut j = 0;
    for i in 1..n {
        let ti = times.get(i).copied().unwrap_or(0.0);
        while j + 1 < i && times.get(j + 1).copied().unwrap_or(0.0) <= ti - window {
            j += 1;
        }
        let span = ti - times.get(j).copied().unwrap_or(0.0);
        if span >= 0.5 * window {
            best = best.max((cum.get(i).copied().unwrap_or(0.0) - cum.get(j).copied().unwrap_or(0.0)) / span);
        }
    }
    // Samples sparser than the window: the window holds one sample, so its value stands.
    if best > 0.0 { best } else { raw }
}

/// The first time `t > 0` the lowest node of a body in free flight, `offset` above the floor and
/// moving at `v0`, reaches the floor under `gravity` (`None` when it never does).
fn free_flight_contact_time(offset: f64, v0: [f64; 3], gravity: [f64; 3], n: [f64; 3]) -> Option<f64> {
    if offset <= 0.0 {
        return Some(0.0);
    }
    // offset + (v0·n) t + ½ (g·n) t² = 0.
    let b = v0[0] * n[0] + v0[1] * n[1] + v0[2] * n[2];
    let a = 0.5 * (gravity[0] * n[0] + gravity[1] * n[1] + gravity[2] * n[2]);
    if a.abs() <= f64::EPSILON * b.abs().max(1.0) {
        return (b < 0.0).then(|| -offset / b);
    }
    let disc = b * b - 4.0 * a * offset;
    if disc < 0.0 {
        return None;
    }
    let r = disc.sqrt();
    [(-b - r) / (2.0 * a), (-b + r) / (2.0 * a)].into_iter().filter(|t| t.is_finite() && *t > 0.0).reduce(f64::min)
}

/// Bar-wave contact time `2 L / c` of the stiffest body (`L` the mesh's extent along the floor
/// normal, `c = √(E / ρ)`): how long a stiff compact part touches a rigid floor (s).
fn bar_wave_contact_time(qmesh: &fieldcraft_mesh::tet::QualityMesh, layout: &crate::assembly::BodyLayout, n: [f64; 3]) -> Option<f64> {
    let along = qmesh.points.iter().map(|p| p[0] * n[0] + p[1] * n[1] + p[2] * n[2]);
    let (lo, hi) = along.fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), x| (lo.min(x), hi.max(x)));
    let c = layout
        .materials
        .iter()
        .filter_map(|m| m.density_kg_m3.filter(|d| *d > 0.0).map(|d| (m.young_pa / d).sqrt()))
        .filter(|c| c.is_finite() && *c > 0.0)
        .reduce(f64::max)?;
    let t = 2.0 * (hi - lo) / c;
    (t.is_finite() && t > 0.0).then_some(t)
}

/// Re-runs the impact with a frame at every time step (or as close as [`IMPACT_OUTPUT_VALUES`]
/// allows) and finds its peak nodal von Mises stress and floor force.
///
/// When gravity is the only load, the part falls without deforming until it touches, so the
/// pass starts at the free-flight contact time `t_c` with the velocity `v0 + g t_c`, the floor
/// against the lowest node and no stress, and covers the impact alone. Otherwise it replays the
/// main run from `t = 0` (bit for bit: the time steps do not depend on the output) to the end of
/// the contact.
#[allow(clippy::too_many_arguments)]
fn impact_pass(
    job: &WireJob,
    s: &DropSettings,
    model: &fieldcraft_model::Model,
    qmesh: &fieldcraft_mesh::tet::QualityMesh,
    layout: &crate::assembly::BodyLayout,
    res: &ExplicitResult,
    v0: [f64; 3],
    gravity: [f64; 3],
    limits: &ExplicitLimits,
) -> Result<Option<ImpactPeak>, WorkerError> {
    let n_unit = s.unit_normal().unwrap_or([0.0, 0.0, 1.0]);
    let h = &res.history;
    let along = |f: &[f64; 3]| (f[0] * n_unit[0] + f[1] * n_unit[1] + f[2] * n_unit[2]).max(0.0);
    let touched: Vec<f64> = h.time.iter().zip(&h.constraint_force).filter(|(_, f)| along(f) > 0.0).map(|(t, _)| *t).collect();
    let sample_gap = s.duration_s / HISTORY_SAMPLES;
    let bar = bar_wave_contact_time(qmesh, layout, n_unit).unwrap_or(sample_gap);
    let gravity_only = active_loads(job).iter().all(|l| matches!(l, WireLoad::Gravity { .. }));
    let shift = if gravity_only { free_flight_contact_time(s.floor_offset_m, v0, gravity, n_unit) } else { None };
    let first = match (shift, touched.first()) {
        (Some(t), _) => t,
        (None, Some(&t)) => (t - sample_gap).max(0.0),
        (None, None) => return Ok(None),
    };
    if first >= res.time {
        return Ok(None);
    }
    // The impact: to a sample past the last floor force, and at least two bar-wave times.
    let last_touch = touched.last().copied().unwrap_or(first);
    let end = (last_touch + 2.0 * sample_gap).max(first + 2.0 * bar).min(res.time);
    let start = shift.unwrap_or(0.0);
    let span = end - start;
    if span.is_nan() || span <= 0.0 {
        return Ok(None);
    }
    let dt = res.initial_increment.max(f64::MIN_POSITIVE);
    let per_frame = 6 * res.nodes.len() + 9 * res.elements.len() + 1;
    let frames_fit = ((IMPACT_OUTPUT_VALUES / per_frame).max(2) as f64).min(0.99 * fieldcraft_model::steps::MAX_FRAMES);
    // Below the smallest step: a frame at every step (the run keeps one per step at most).
    let spacing = span / frames_fit;

    let mut pass = model.clone();
    let mut step = pass.step(DROP_STEP).cloned().ok_or_else(|| WorkerError::Internal("the drop test has no explicit step".into()))?;
    let Procedure::ExplicitDynamic(explicit) = &mut step.procedure else {
        return Err(WorkerError::Internal("the drop test step is not explicit".into()));
    };
    explicit.end_time = span;
    explicit.output_interval = Some(spacing);
    explicit.history_interval = Some((0.5 * dt).min(span / (0.99 * fieldcraft_model::steps::MAX_HISTORY_SAMPLES)));
    let rigid = if let Some(tc) = shift {
        let vc: [f64; 3] = std::array::from_fn(|k| v0[k] + gravity[k] * tc);
        explicit.initial_velocities = vec![InitialVelocity { set: ALL_NODES_SET.into(), velocity: vc }];
        for wall in &mut explicit.rigid_walls {
            // The lowest node is on the floor at t_c.
            let p = wall.point;
            wall.point = std::array::from_fn(|k| p[k] + s.floor_offset_m * n_unit[k]);
        }
        std::array::from_fn(|k| v0[k] * tc + 0.5 * gravity[k] * tc * tc)
    } else {
        [0.0; 3]
    };
    pass.replace_step(step)?;
    let out = solve_explicit(&pass, Some(DROP_STEP), limits).map_err(explicit_error)?;

    let node_index = label_index(&out.nodes);
    let element_index = label_index(&out.elements);
    let n = qmesh.points.len();
    let mut best: Option<(&Frame, f64)> = None;
    let mut body_peak_vm = if layout.is_multi() { vec![0.0_f64; layout.ids.len()] } else { Vec::new() };
    let mut body_peak_disp = if layout.is_multi() { vec![0.0_f64; layout.ids.len()] } else { Vec::new() };
    for f in &out.frames {
        let vm_elem: Vec<f64> = f.stress.iter().map(fieldcraft_fem::von_mises).collect();
        let vm_nodes = element_to_nodes(&qmesh.elements, n, &element_index, &vm_elem);
        let peak = vm_nodes.iter().copied().filter(|v| v.is_finite()).fold(0.0, f64::max);
        if peak > 0.0 && best.is_none_or(|(_, b)| peak > b) {
            best = Some((f, peak));
        }
        if layout.is_multi() {
            for (b, range) in layout.node_ranges.iter().enumerate() {
                let b_vm = vm_nodes.get(range.clone()).map_or(f64::NAN, slice_peak_or_nan);
                if let Some(slot) = body_peak_vm.get_mut(b) {
                    *slot = max_preserving_nan(*slot, b_vm);
                }
                for node in range.clone() {
                    if let Some(&ri) = u32::try_from(node + 1).ok().and_then(|l| node_index.get(&l))
                        && let Some(u) = f.displacement.get(ri)
                    {
                        let u_abs = std::array::from_fn(|k| u[k] + rigid[k]);
                        if let Some(slot) = body_peak_disp.get_mut(b) {
                            *slot = slot.max(vec3_norm(u_abs));
                        }
                    }
                }
            }
        }
    }
    let best = best.map(|(f, _)| f);
    let oh = &out.history;
    let contact: Vec<f64> = oh.constraint_force.iter().map(along).collect();
    let crit = out.initial_increment / s.dt_scale.max(f64::MIN_POSITIVE);
    let peak_contact_force_n = windowed_peak(&oh.time, &contact, FORCE_WINDOW_TRANSITS * crit);
    let times: Vec<f64> = oh.time.iter().map(|t| t + start).collect();
    let touching = || times.iter().zip(&contact).filter(|(_, f)| **f > 0.0).map(|(t, _)| *t);
    let contact_span = touching().next().zip(touching().next_back());
    let frame = best.map(|f| {
        let mut nf = NodalFrame::new(f, &qmesh.elements, n, &node_index, &element_index);
        nf.time += start;
        for u in &mut nf.displacement {
            *u = std::array::from_fn(|k| u[k] + rigid[k]);
        }
        nf
    });
    let at = frame.as_ref().and_then(|f| nearest_sample(&times, f.time));
    let min_dt_s = smallest_increment(&oh.increment, out.initial_increment);
    let observed_impact_speed_m_s = observed_contact_speed(oh, out.total_mass, n_unit);
    Ok(Some(ImpactPeak {
        frame,
        contact_force_n: at.and_then(|k| contact.get(k)).copied().unwrap_or(0.0),
        energies: at.and_then(|k| oh.energies.get(k)).copied().unwrap_or_default(),
        peak_contact_force_n,
        contact: contact_span,
        observed_impact_speed_m_s,
        spacing_s: spacing,
        min_dt_s,
        body_peak_vm,
        body_peak_disp,
    }))
}

/// The frames, summary and fields of a solved drop test.
#[allow(clippy::too_many_arguments)]
fn finish(
    job: &WireJob,
    s: &DropSettings,
    qmesh: &fieldcraft_mesh::tet::QualityMesh,
    layout: &crate::assembly::BodyLayout,
    res: &ExplicitResult,
    impact: Option<ImpactPeak>,
    v0: [f64; 3],
    mut warnings: Vec<String>,
    timing: (u64, u64, Option<f64>),
) -> Result<SolveOutput, WorkerError> {
    let (mesh_elapsed_ms, solve_elapsed_ms, cad_volume_error_rel) = timing;
    let n_unit = s.unit_normal().unwrap_or([0.0, 0.0, 1.0]);
    let n = qmesh.points.len();
    let node_index = label_index(&res.nodes);
    let element_index = label_index(&res.elements);
    let mut nodal: Vec<NodalFrame> = res.frames.iter().map(|f| NodalFrame::new(f, &qmesh.elements, n, &node_index, &element_index)).collect();
    let plastic = layout.materials.iter().any(|m| nonlinear::fieldcraft_plastic(&job.analysis, m).is_some());

    // The floor force along its normal at every history sample.
    let h = &res.history;
    let contact: Vec<f64> = h.constraint_force.iter().map(|f| (f[0] * n_unit[0] + f[1] * n_unit[1] + f[2] * n_unit[2]).max(0.0)).collect();
    let sampled_contact_force_n = contact.iter().copied().filter(|v| v.is_finite()).fold(0.0, f64::max);
    // The impact pass covers every floor contact of the run (to past the last one), at every step.
    let peak_contact_force_n = impact.as_ref().map_or(sampled_contact_force_n, |p| p.peak_contact_force_n);
    let floor_contact_detected = peak_contact_force_n > 0.0;
    if !floor_contact_detected {
        warnings.push(
            "No floor contact occurred during the simulated interval: the part did not reach the floor; lengthen the duration, lower the floor \
clearance, or direct the initial velocity toward the floor"
                .into(),
        );
    }
    let mass = res.total_mass;
    let launch_speed_m_s = Some(vec3_norm(v0));
    let observed_impact_speed_m_s = if floor_contact_detected {
        impact.as_ref().and_then(|p| p.observed_impact_speed_m_s).or_else(|| observed_contact_speed(h, mass, n_unit)).or(launch_speed_m_s)
    } else {
        None
    };
    let impact_velocity_m_s = observed_impact_speed_m_s.unwrap_or(0.0);
    let peak_deceleration_g = if mass > 0.0 { peak_contact_force_n / (mass * G0) } else { 0.0 };
    let min_dt_s = smallest_increment(&h.increment, res.initial_increment);
    let min_dt_s = impact.as_ref().map_or(min_dt_s, |p| p.min_dt_s.min(min_dt_s));
    warnings.extend(time_step_collapse_warning(min_dt_s, res.initial_increment));
    let mut history: Vec<WireDropHistoryPoint> = nodal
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
    let frame_peak = nodal.iter().map(NodalFrame::max_von_mises).fold(0.0, f64::max);

    // Frames `duration / (frames − 1)` apart can step over a stiff part's impact entirely; the
    // impact pass's peak (at every time step through it) joins the frames when it is higher.
    let frame_spacing = s.duration_s / f64::from(s.frames.saturating_sub(1).max(1));
    let mut peak_kept: Option<usize> = None;
    let (mut impact_body_vm, mut impact_body_disp) = (Vec::new(), Vec::new());
    if let Some(p) = impact {
        impact_body_vm = p.body_peak_vm;
        impact_body_disp = p.body_peak_disp;
        if let Some((t0, t1)) = p.contact {
            let lasted = (t1 - t0).max(p.min_dt_s);
            if frame_spacing > lasted {
                warnings.push(format!(
                    "The output frames are {:.1} µs apart, longer than the impact (the floor force lasted about {:.1} µs): the peak stress, safety \
factor and floor force are tracked at every {} through the impact instead, and the peak-stress frame is added to the frames",
                    frame_spacing * 1e6,
                    lasted * 1e6,
                    if p.spacing_s <= p.min_dt_s { "time step".to_owned() } else { format!("{:.2} µs", p.spacing_s * 1e6) }
                ));
            }
        }
        if p.spacing_s > p.min_dt_s {
            warnings.push(format!(
                "The impact peak was sampled every {:.2} µs, not at every {:.3} µs time step, to bound the memory of a large mesh; a finer \
peak needs a coarser mesh",
                p.spacing_s * 1e6,
                p.min_dt_s * 1e6
            ));
        }
        if let Some(f) = p.frame
            && f.max_von_mises() > frame_peak
        {
            let at = nodal.partition_point(|x| x.time <= f.time);
            history.insert(
                at,
                WireDropHistoryPoint {
                    time_s: f.time,
                    max_displacement_m: f.max_displacement(),
                    max_von_mises_pa: f.max_von_mises(),
                    kinetic_energy_j: p.energies.kinetic,
                    internal_energy_j: p.energies.internal,
                    contact_force_n: p.contact_force_n,
                },
            );
            nodal.insert(at, f);
            peak_kept = Some(at);
        }
    }
    let peak = peak_kept.or_else(|| nodal.iter().enumerate().max_by(|a, b| a.1.max_von_mises().total_cmp(&b.1.max_von_mises())).map(|(k, _)| k));
    let peak_frame = peak.and_then(|k| nodal.get(k)).ok_or_else(|| WorkerError::Internal("the drop test wrote no frames".into()))?;
    let peak_von_mises_pa = peak_frame.max_von_mises();
    let peak_displacement_m = nodal.iter().map(NodalFrame::max_displacement).fold(0.0, f64::max);
    if let Some(wall) = floor_point(s, qmesh, n_unit)
        && let Some(c) = point_contact(&qmesh.points, &qmesh.elements, (&peak_frame.displacement, &peak_frame.von_mises), wall, n_unit)
    {
        // The struck body's material says whether the contact yields.
        let struck = layout.node_ranges.iter().position(|r| r.contains(&c.node)).and_then(|b| layout.materials.get(b)).unwrap_or(&job.material);
        warnings.extend(point_contact_warning(c.touching, nonlinear::fieldcraft_plastic(&job.analysis, struck).is_some()));
    }

    // Frames: at most `frames`, evenly thinned, keeping the first and the last.
    let surface = SurfaceMesh::new(qmesh);
    // The peak frame is always kept (one frame over `frames` at most).
    let mut kept: Vec<usize> = match peak_kept {
        Some(at) => {
            let others: Vec<usize> = (0..nodal.len()).filter(|&k| k != at).collect();
            nonlinear::thin_indices(others.len(), s.frames as usize).into_iter().filter_map(|k| others.get(k).copied()).collect()
        }
        None => nonlinear::thin_indices(nodal.len(), s.frames as usize),
    };
    kept.extend(peak_kept);
    kept.sort_unstable();
    kept.dedup();
    let frames: Vec<SurfaceFrame> = kept
        .into_iter()
        .filter_map(|k| nodal.get(k).map(|f| (k, f)))
        .map(|(k, f)| {
            let mut frame = nodal_frame(&surface, &time_label(f.time), &f.displacement, &f.von_mises);
            frame.value = Some(f.time).filter(|t| t.is_finite());
            frame.sample_index = u32::try_from(k).ok();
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
        // The surface frames' own field keys: the volume export names them as the surface export
        // does, and writes the displacement's magnitude and components as the frames have them.
        let mut vtu_fields: Vec<(&str, &[f64])> = vec![(volume_field::VON_MISES, &peak_frame.von_mises)];
        if plastic && let Some(p) = &peak_frame.plastic_strain {
            vtu_fields.push((FIELD_PLASTIC_STRAIN, p));
        }
        Some(vtu::fields_volume_vtu(qmesh, &peak_frame.displacement, true, &vtu_fields, &layout.cell_body_ids())?)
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
        launch_speed_m_s,
        observed_impact_speed_m_s,
        floor_contact_detected,
    };
    let body_summaries: Vec<WireBodySummary> = if !layout.is_multi() {
        Vec::new()
    } else {
        layout
            .ids
            .iter()
            .enumerate()
            .map(|(b, id)| {
                let nodes = layout.node_ranges.get(b).cloned().unwrap_or(0..0);
                let mut max_u = impact_body_disp.get(b).copied().unwrap_or(0.0);
                let mut max_vm = impact_body_vm.get(b).copied().unwrap_or(0.0);
                for f in &nodal {
                    if let Some(disp) = f.displacement.get(nodes.clone()) {
                        let f_u = disp.iter().map(|u| vec3_norm(*u)).filter(|v| v.is_finite()).fold(0.0, f64::max);
                        max_u = max_u.max(f_u);
                    }
                    let f_vm = f.von_mises.get(nodes.clone()).map_or(f64::NAN, slice_peak_or_nan);
                    max_vm = max_preserving_nan(max_vm, f_vm);
                }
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
    };
    let min_safety_factor = if layout.is_multi() {
        // One warning per material, at the highest peak of its bodies.
        let mut peaks: BTreeMap<&str, (&WireMaterial, f64)> = BTreeMap::new();
        for (b, m) in body_summaries.iter().zip(&layout.materials) {
            let entry = peaks.entry(m.name.as_str()).or_insert((m, b.max_von_mises_pa));
            entry.1 = max_preserving_nan(entry.1, b.max_von_mises_pa);
        }
        warnings.extend(peaks.values().filter_map(|(m, peak)| elastic_above_yield_warning(m, *peak)));
        crate::complete_safety_factor(body_summaries.iter().map(|b| (b.id.as_str(), b.max_von_mises_pa, b.min_safety_factor)), &mut warnings)
    } else {
        warnings.extend(elastic_above_yield_warning(&job.material, peak_von_mises_pa));
        crate::body_safety_factor(job.material.yield_pa, peak_von_mises_pa)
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
        min_safety_factor,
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
        body_summaries,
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
        equilibrium_force_residual_n: None,
        equilibrium_force_scale_n: None,
        moment_equilibrium_error_rel: None,
        moment_equilibrium_residual_n_m: None,
    };
    Ok(SolveOutput { summary, surface_field, volume_vtu: volume_vtu.map(String::into_bytes), volume_field })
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
        velocity_mode: Some(WireDropVelocityMode::AddToDropHeight),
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

/// Gate 14 (1): the block hits the floor with the plane-wave force, a peak stress between the
/// plane-wave bounds, conserves energy to 5%, rebounds, and writes `FXSF` (≥ 5 frames) and
/// `FXVF` fields that decode.
///
/// At the first touch the contact face is in uniaxial strain, so a plane wave of axial stress
/// `σ = ρ c_L v` runs up the block, `c_L = √(E (1 − ν) / ((1 + ν)(1 − 2ν) ρ))` the dilatational
/// wave speed (K. F. Graff, *Wave Motion in Elastic Solids*, 1975, §2.1 and §5.1); the floor
/// force is `σ A` until lateral release from the free sides lowers it toward the bar value
/// `ρ c v A`, `c = √(E / ρ)`. For this block `ρ c_L v A = 36.8 kN`.
///
/// - Floor force (the per-step force averaged over ten element transits, so the one-step spike
///   of the first node layer stopping is not counted): within 10 % of `ρ c_L v A`. Measured
///   −5.1 % on this 4 mm mesh (−8 %, −5 %, −4 %, +1 %, +3 % from 5 mm to 2 mm meshes: the plateau
///   rises as the averaging window and the front sharpen); 10 % is twice the error at 4 mm.
///   The deceleration is the same force over `m g₀`, so the same band.
/// - Peak von Mises stress (nodal average, every time step): at least the uniaxial-strain value
///   `ρ c_L v (1 − 2ν)/(1 − ν)` = 52.6 MPa (the contact face at the first touch, in the
///   continuum) and at most `1.5 ρ c_L v` = 138 MPa: the axial stress plus the central-difference
///   overshoot at a stress front. Measured 121 MPa = 1.31 `ρ c_L v` (107–135 MPa from 5 mm to
///   2 mm meshes); a factor-of-two scaling error in either direction fails.
///
/// The bands hold a mesh change between platforms: the tet mesh and the explicit run are
/// deterministic, and libm differences move these numbers far below a percent.
pub fn drop_block_oracle() -> OracleResult<Vec<Check>> {
    let out = crate::SimBackend::solve(&crate::FieldCraftBackend, &drop_block_job(), &mut crate::no_progress())?;
    drop_block_checks(&out)
}

pub fn drop_block_checks(out: &SolveOutput) -> OracleResult<Vec<Check>> {
    let d = out.summary.drop_test.as_ref().ok_or("the drop test wrote no drop summary")?;
    let surface = WireSurfaceField::from_bytes(&out.surface_field.to_bytes()?)?;
    let volume = WireVolumeField::from_bytes(&out.volume_field.as_ref().ok_or("no volume field")?.to_bytes()?)?;
    let frames_ok = surface.frames.iter().all(|f| f.fields.iter().any(|x| x.name == volume_field::VON_MISES));
    // Each frame carries its exact time and saved-sample index, both rising.
    let identity_ok = surface.frames.iter().all(|f| f.value.is_some() && f.sample_index.is_some())
        && surface.frames.windows(2).all(|w| w[0].value < w[1].value && w[0].sample_index < w[1].sample_index);
    let volume_ok = volume.field(volume_field::VON_MISES).is_some() && volume.tet_corners.len() == out.summary.element_count;
    let first_ke = d.history.first().map_or(0.0, |p| p.kinetic_energy_j);
    let last_ke = d.history.last().map_or(0.0, |p| p.kinetic_energy_j);
    let (rho, e, nu): (f64, f64, f64) = (7850.0, 200e9, 0.3);
    let c_l = (e * (1.0 - nu) / ((1.0 + nu) * (1.0 - 2.0 * nu) * rho)).sqrt();
    let plane_wave_stress = rho * c_l * d.impact_velocity_m_s;
    let (area, mass) = (0.02 * 0.02, rho * 0.02 * 0.02 * 0.02);
    let plane_wave_force = plane_wave_stress * area;
    Ok(vec![
        Check::new("peak floor force ≈ ρ c_L v A (N)", d.peak_contact_force_n, plane_wave_force, 0.10),
        Check::new("peak deceleration ≈ ρ c_L v A / (m g₀) (g)", d.peak_deceleration_g, plane_wave_force / (mass * G0), 0.10),
        Check::at_least("peak von Mises ≥ ρ c_L v (1−2ν)/(1−ν) (Pa)", d.peak_von_mises_pa, plane_wave_stress * (1.0 - 2.0 * nu) / (1.0 - nu)),
        Check::at_most("peak von Mises ≤ 1.5 ρ c_L v (Pa)", d.peak_von_mises_pa, 1.5 * plane_wave_stress),
        Check::at_most("energy balance (relative) < 5%", d.energy_balance_rel, 0.05),
        Check::new("impact velocity (m/s) ≈ 2.0", d.impact_velocity_m_s, ORACLE_SPEED_M_S, 0.01),
        Check::at_least("rebound keeps kinetic energy (KE_end / KE_0)", last_ke / first_ke.max(f64::MIN_POSITIVE), 0.5),
        Check::at_least("FXSF frames (≥ 5)", surface.frames.len() as f64, 5.0),
        Check::new("FXSF frames carry von_mises_avg", f64::from(u8::from(frames_ok)), 1.0, 0.0),
        Check::new("FXSF frames carry rising times and sample indices", f64::from(u8::from(identity_ok)), 1.0, 0.0),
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
            velocity_mode: Some(s.velocity_mode),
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
        // A flat face lands on a patch of nodes, below yield, with a steady time step.
        for quiet in ["touched the floor", "above its yield strength", "stable time step fell"] {
            assert!(!out.summary.warnings.iter().any(|w| w.contains(quiet)), "{quiet}: {:?}", out.summary.warnings);
        }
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

    /// The block of the oracle with the floor 0.12 mm below it: it touches at 60 µs and leaves
    /// by about 69 µs, between the 55.6 µs and 83.3 µs frames, so frames alone miss the impact.
    fn missed_impact_job() -> WireJob {
        edit(|s| {
            s.floor_offset_m = 0.00012;
            s.duration_s = 0.0001;
            s.frames = 4;
        })
    }

    /// Every step of `job`'s explicit run from `t = 0`: the highest nodal von Mises stress of any
    /// step and the largest per-step floor force along the normal.
    fn step_level_peaks(job: &WireJob) -> (f64, Vec<(f64, f64)>, f64) {
        let (linear, _) = linear_job(job);
        let prepared = crate::prepare_model(&linear, &mut no_progress()).expect("prepared");
        let s = DropSettings::of(&linear.analysis).unwrap();
        let mut model = prepared.model;
        drop_model(&linear, &s, &prepared.qmesh, &mut model).expect("drop model");
        let mut step = model.step(DROP_STEP).cloned().unwrap();
        let Procedure::ExplicitDynamic(explicit) = &mut step.procedure else { panic!("explicit") };
        explicit.output_interval = Some(s.duration_s / 9_999.0);
        explicit.history_interval = Some(s.duration_s / 999_999.0);
        model.replace_step(step).unwrap();
        let limits = ExplicitLimits { max_increments: MAX_DROP_INCREMENTS, max_output_values: usize::MAX / 16, ..ExplicitLimits::default() };
        let res = solve_explicit(&model, Some(DROP_STEP), &limits).unwrap();
        assert!(res.frames.len() as u64 > res.increments, "a frame at every step");
        let n = prepared.qmesh.points.len();
        let (nodes, elements) = (label_index(&res.nodes), label_index(&res.elements));
        let vm = res.frames.iter().map(|f| NodalFrame::new(f, &prepared.qmesh.elements, n, &nodes, &elements).max_von_mises()).fold(0.0, f64::max);
        let force = res.history.time.iter().zip(&res.history.constraint_force).map(|(t, f)| (*t, f[2].max(0.0))).collect();
        (vm, force, res.initial_increment / s.dt_scale)
    }

    /// The frames step over this impact; the reported peak is the step-level one.
    #[test]
    fn the_impact_peak_is_tracked_at_every_time_step() {
        let job = missed_impact_job();
        let out = FieldCraftBackend.solve(&job, &mut no_progress()).expect("solves");
        let d = out.summary.drop_test.clone().expect("drop summary");
        let (step_vm, force, crit) = step_level_peaks(&job);
        let step_force = force.iter().map(|f| f.1).fold(0.0, f64::max);
        let frame_max = d.history.iter().map(|p| p.max_von_mises_pa).fold(0.0, f64::max);
        let first_frames: Vec<f64> = d.history.iter().map(|p| p.time_s).collect();
        println!("reported {:.6e} step-level {:.6e} frames {:?}", d.peak_von_mises_pa, step_vm, first_frames);
        println!("reported force {:.6e} step-level raw {:.6e} warnings {:?}", d.peak_contact_force_n, step_force, out.summary.warnings);
        // The reported peak is at least every frame's and is the step-level peak: the pass
        // starts at the free-flight contact time instead of t = 0, so its steps fall a fraction
        // of a step apart from the full run's (0.01 % measured).
        assert!(d.peak_von_mises_pa >= frame_max);
        assert!((d.peak_von_mises_pa - step_vm).abs() <= 0.01 * step_vm, "{} vs {}", d.peak_von_mises_pa, step_vm);
        // The frames alone step over the impact: their peak is ringing after it.
        let frames_only = d.history.iter().filter(|p| p.max_von_mises_pa < d.peak_von_mises_pa).map(|p| p.max_von_mises_pa).fold(0.0, f64::max);
        assert!(frames_only < 0.9 * step_vm, "frames alone {frames_only} vs {step_vm}");
        assert!(out.summary.warnings.iter().any(|w| w.contains("longer than the impact")), "{:?}", out.summary.warnings);
        // The floor force, averaged over ten element transits, against the full run's per-step
        // force averaged the same way (the one-step spike as the floor stops the first node layer
        // carries the same momentum m v wherever it falls in a step, so the means agree).
        let times: Vec<f64> = force.iter().map(|f| f.0).collect();
        let values: Vec<f64> = force.iter().map(|f| f.1).collect();
        let step_avg = windowed_peak(&times, &values, FORCE_WINDOW_TRANSITS * crit);
        println!("windowed step-level force {step_avg:.6e}");
        assert!((d.peak_contact_force_n - step_avg).abs() <= 0.02 * step_avg, "{} vs {step_avg}", d.peak_contact_force_n);
        assert!(d.peak_contact_force_n < 0.6 * step_force, "the one-step spike is averaged out");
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

    #[test]
    fn single_body_drop_without_yield_does_not_warn_with_internal_id() {
        let mut job = drop_block_job();
        job.mesh = fx_sim_wire::WireMeshSettings { quadratic: false, ..oracles::mesh(0.008) };
        job.material.yield_pa = None;
        let out = FieldCraftBackend.solve(&job, &mut no_progress()).expect("drop solves");
        assert!(out.summary.max_von_mises_pa > 0.0);
        assert!(out.summary.min_safety_factor.is_none());
        assert!(out.summary.body_summaries.is_empty());
        assert!(
            !out.summary.warnings.iter().any(|w| w.contains("yield strength") || w.contains("Body0")),
            "single-body drop test without yield strength should not emit assembly warning: {:?}",
            out.summary.warnings
        );
    }

    fn staggered_drop_assembly(second_z_mm: f64, second_yield_pa: Option<f64>) -> WireJob {
        let mut al = crate::tied::aluminium_no_poisson();
        al.yield_pa = second_yield_pa;
        let mut job = crate::tied::assembly_job(
            "drop-staggered",
            vec![
                crate::tied::box_body("Steel", [20.0, 20.0, 20.0], [0.0, 0.0, 0.0], crate::steel(), None),
                crate::tied::box_body("Aluminium", [20.0, 20.0, 20.0], [40.0, 0.0, second_z_mm], al, None),
            ],
            Vec::new(),
            0.008,
            Vec::new(),
            Vec::new(),
        );
        job.mesh.quadratic = false;
        job.analysis = WireAnalysisType::DropTest {
            drop_height_m: 0.0,
            initial_velocity_m_s: [0.0, 0.0, -ORACLE_SPEED_M_S],
            velocity_mode: Some(WireDropVelocityMode::AddToDropHeight),
            floor_normal: [0.0, 0.0, 1.0],
            floor_offset_m: 0.0001,
            floor_friction: 0.0,
            duration_s: 0.00025,
            frames: 6,
            dt_scale: 0.85,
            nonlinear_geometry: true,
        };
        job
    }

    #[test]
    fn multibody_staggered_drop_tracks_later_body_for_safety_factor() {
        // Steel is 0.1 mm above the floor (hits at ~50 µs, global peak frame);
        // Aluminium starts 0.2 mm higher (hits at ~150 µs, well after Steel's peak).
        let missing = staggered_drop_assembly(0.2, None);
        let out = FieldCraftBackend.solve(&missing, &mut no_progress()).expect("staggered missing-yield drop solves");
        let s = &out.summary;
        assert_eq!(s.body_summaries.len(), 2);
        assert!(s.body_summaries[0].max_von_mises_pa > 1e6, "Steel must impact: {:?}", s.body_summaries);
        assert!(s.body_summaries[0].min_safety_factor.is_some());
        assert!(s.body_summaries[1].max_von_mises_pa > 1e6, "later-impacting Aluminium must be tracked: {:?}", s.body_summaries);
        assert!(s.body_summaries[1].min_safety_factor.is_none());
        assert!(s.min_safety_factor.is_none(), "missing yield on stressed Aluminium must withhold assembly SF: {s:?}");
        assert!(
            s.warnings.iter().any(|w| w.contains("Aluminium") && w.contains("yield strength")),
            "expected warning naming Aluminium: {:?}",
            s.warnings
        );

        // With a low yield on Aluminium, its later impact must govern the assembly safety factor
        // even though Steel has the higher overall stress peak.
        let low_yield = staggered_drop_assembly(0.2, Some(10e6));
        let out_low = FieldCraftBackend.solve(&low_yield, &mut no_progress()).expect("staggered low-yield drop solves");
        assert!(out_low.summary.body_summaries[0].max_von_mises_pa > out_low.summary.body_summaries[1].max_von_mises_pa);
        let sf_steel = out_low.summary.body_summaries[0].min_safety_factor.expect("Steel SF");
        let sf_al = out_low.summary.body_summaries[1].min_safety_factor.expect("Aluminium SF");
        assert!(sf_al < sf_steel, "Aluminium ({sf_al}) should govern over Steel ({sf_steel})");
        assert_eq!(out_low.summary.min_safety_factor, Some(sf_al));
    }

    /// Two bodies on a floor tilted to `(0.35, 0.25, 1)`: the plastic Steel block's corner at the
    /// origin strikes first, the elastic Aluminium block (no yield strength) never touches. The
    /// point-contact warning speaks of the struck body's plastic strain, not of an elastic
    /// singularity, though not every body can yield.
    #[test]
    fn a_multibody_point_contact_words_the_struck_bodys_material() {
        let mut job = staggered_drop_assembly(0.2, None);
        job.bodies[0].material.hardening_modulus_pa = Some(2e9);
        if let WireAnalysisType::DropTest { floor_normal, duration_s, .. } = &mut job.analysis {
            *floor_normal = [0.35, 0.25, 1.0];
            *duration_s = 1.2e-4;
        }
        let out = FieldCraftBackend.solve(&job, &mut no_progress()).expect("tilted two-body drop solves");
        let w = &out.summary.warnings;
        let contact = w.iter().find(|w| w.contains("touched the floor")).unwrap_or_else(|| panic!("{w:?}"));
        assert!(contact.contains("plastic strain") && !contact.contains("elastic model"), "{contact}");
    }

    #[test]
    fn mechanical_supports_on_drop_test_warn_and_still_solve() {
        let mut job = drop_block_job();
        job.mesh = fx_sim_wire::WireMeshSettings { quadratic: false, ..oracles::mesh(0.008) };
        job.constraints = vec![oracles::fixed("Base Clamp", &["Z_MIN"]), oracles::roller("Side Guide", &["X_MIN"], [Some(0.0), None, None])];
        let out = FieldCraftBackend.solve(&job, &mut no_progress()).expect("drop test with supports solves");
        let drop = out.summary.drop_test.as_ref().expect("drop summary");
        assert!(drop.peak_contact_force_n > 0.0, "body still falls freely onto the rigid floor");
        let warn = out
            .summary
            .warnings
            .iter()
            .find(|w| w.contains("Base Clamp") && w.contains("Side Guide"))
            .unwrap_or_else(|| panic!("expected domain warning naming both supports, got {:?}", out.summary.warnings));
        assert!(warn.contains("rigid floor") && warn.contains("ignored") && warn.contains("free drop"), "{warn}");

        // Thermal-only constraint does not trigger the mechanical-supports warning.
        let thermal_only =
            [WireConstraint::Temperature { name: "Hot Face".into(), face_names: vec!["Z_MAX".into()], face_refs: Vec::new(), temperature_c: 50.0 }];
        assert!(ignored_supports_warning(&thermal_only).is_none());
    }

    /// A `40 × 20 × 20 mm` elastic steel block (yield 250 MPa, no hardening modulus) dropped 0.5 m
    /// onto a floor tilted to the normal `(0.35, 0.25, 1)`, so its corner at the origin strikes
    /// first, on linear tetrahedra of `mesh_m`, for `duration_s` (the impact runs from about 32 to
    /// 95 µs).
    fn corner_job(mesh_m: f64, duration_s: f64) -> WireJob {
        let mut job = oracles::job(
            "corner-drop",
            build_box_geometry_mm(40.0, 20.0, 20.0),
            fx_sim_wire::WireMeshSettings { quadratic: false, ..oracles::mesh(mesh_m) },
            Vec::new(),
            Vec::new(),
        );
        job.analysis = WireAnalysisType::DropTest {
            drop_height_m: 0.5,
            initial_velocity_m_s: [0.0; 3],
            velocity_mode: Some(WireDropVelocityMode::AddToDropHeight),
            floor_normal: [0.35, 0.25, 1.0],
            floor_offset_m: 0.0001,
            floor_friction: 0.0,
            duration_s,
            frames: 20,
            dt_scale: 0.85,
            nonlinear_geometry: true,
        };
        job
    }

    /// A corner impact goes through one node: the run warns that the point-load stress is not
    /// reliable and that the elastic stress above yield is not physical. Its time step stays
    /// steady (no element is crushed: the corner element is squeezed about 2%), and the reported
    /// smallest step is a real one, not the sliver that lands the run on its end time.
    #[test]
    fn a_corner_drop_warns_about_its_point_contact_and_elastic_yield() {
        let job = corner_job(0.005, 1.2e-4);
        let out = FieldCraftBackend.solve(&job, &mut no_progress()).expect("corner drop solves");
        let d = out.summary.drop_test.clone().expect("drop summary");
        let w = &out.summary.warnings;
        assert!(w.iter().any(|w| w.starts_with("At the peak stress only 1 mesh node touched the floor") && w.contains("round the corner")), "{w:?}");
        let yield_warning = w.iter().find(|w| w.contains("above its yield strength")).unwrap_or_else(|| panic!("{w:?}"));
        assert!(yield_warning.contains("not physical") && yield_warning.contains("hardening modulus"), "{yield_warning}");
        assert!(d.peak_von_mises_pa > 250e6, "{}", d.peak_von_mises_pa);
        assert!(!w.iter().any(|w| w.contains("stable time step fell")), "{w:?}");
        // Counting the sliver that lands the run on its end time made this as small as 1.7e-3 of
        // the mean step (the 2.5 mm demo of this drop: 7.6e-11 s against 44 ns).
        let mean_dt = d.duration_s / d.increments as f64;
        assert!(d.min_dt_s > 0.5 * mean_dt, "min {} mean {mean_dt}", d.min_dt_s);

        // With a hardening modulus it yields: no elastic warning, and the point contact names the
        // plastic strain instead.
        let mut plastic = job;
        plastic.material.hardening_modulus_pa = Some(2e9);
        let out = FieldCraftBackend.solve(&plastic, &mut no_progress()).expect("plastic corner drop solves");
        let w = &out.summary.warnings;
        assert!(!w.iter().any(|w| w.contains("above its yield strength")), "{w:?}");
        assert!(w.iter().any(|w| w.contains("touched the floor") && w.contains("plastic strain")), "{w:?}");
    }

    /// The point-contact test on a 10 mm cube of five tetrahedra (node `i + 2j + 4k` at
    /// `(i, j, k) · 10 mm`) and one far node 100 mm out along x: a tilted floor that meets the
    /// corner at the origin first is a point contact when the peak stress is at that corner or one
    /// element away, not when the peak is at the far node; a level floor under the bottom face never
    /// is, however few nodes touch at the peak.
    #[test]
    fn a_point_contact_needs_a_corner_strike_and_the_peak_beside_it() {
        let a = 0.01;
        let mut points: Vec<[f64; 3]> = (0..8).map(|i| [f64::from(i & 1) * a, f64::from((i >> 1) & 1) * a, f64::from((i >> 2) & 1) * a]).collect();
        points.push([10.0 * a, 0.0, 0.0]);
        let elements: Vec<Vec<u32>> =
            vec![vec![0, 1, 2, 4], vec![3, 1, 2, 7], vec![5, 1, 4, 7], vec![6, 2, 4, 7], vec![1, 2, 4, 7], vec![1, 3, 5, 8]];
        let at_rest = vec![[0.0; 3]; points.len()];
        let peak_at = |node: usize| -> Vec<f64> { (0..points.len()).map(|i| if i == node { 300e6 } else { 10e6 }).collect() };
        let len = (0.35f64 * 0.35 + 0.25 * 0.25 + 1.0).sqrt();
        let tilted = [0.35 / len, 0.25 / len, 1.0 / len];
        // The floor through the origin corner: only node 0 touches.
        let contact = |vm: &[f64]| point_contact(&points, &elements, (&at_rest, vm), [0.0; 3], tilted);
        assert_eq!(contact(&peak_at(0)), Some(PointContact { touching: 1, node: 0 }));
        // Node 1 is one 10 mm edge away, within 2 × the √2 · 10 mm face diagonal of the corner tetrahedron.
        assert_eq!(contact(&peak_at(1)), Some(PointContact { touching: 1, node: 0 }));
        assert_eq!(contact(&peak_at(8)), None, "a peak 100 mm from the contact is not the contact's");
        // A level floor under the bottom face (four lowest nodes): never a point contact, even when
        // the part has tipped so that only one node still touches at the peak.
        let level = [0.0, 0.0, 1.0];
        assert_eq!(point_contact(&points, &elements, (&at_rest, &peak_at(0)), [0.0; 3], level), None);
        let mut tipped = at_rest.clone();
        for u in tipped.iter_mut().skip(1) {
            u[2] = 1e-4;
        }
        assert_eq!(point_contact(&points, &elements, (&tipped, &peak_at(0)), [0.0; 3], level), None);
        // Nothing on the floor at the peak (the part has bounced off): no contact.
        let lifted = vec![[0.0, 0.0, 1e-3]; points.len()];
        assert_eq!(contact(&peak_at(0)).map(|c| c.touching), Some(1));
        assert_eq!(point_contact(&points, &elements, (&lifted, &peak_at(0)), [0.0; 3], tilted), None);
        // Two or three nodes word the strike as a corner or a short edge.
        let w = point_contact_warning(2, false).expect("two nodes warn");
        assert!(w.starts_with("At the peak stress only 2 mesh nodes touched the floor") && w.contains("a corner or a short edge"), "{w}");
        assert!(point_contact_warning(1, true).is_some_and(|w| w.contains("(a corner struck first)") && w.contains("plastic strain")));
        assert!(point_contact_warning(4, false).is_none());
    }

    #[test]
    fn the_smallest_increment_leaves_out_the_final_sliver() {
        // The last increment lands the run on its end time.
        assert_eq!(smallest_increment(&[5.0e-8, 4.7e-8, 5.0e-8, 1.0e-11], 5.2e-8), 4.7e-8);
        assert_eq!(smallest_increment(&[1.0e-11], 5.2e-8), 5.2e-8);
        assert_eq!(smallest_increment(&[], 5.2e-8), 5.2e-8);
        assert_eq!(smallest_increment(&[f64::NAN, 0.0, 6.0e-8, 1.0e-11], 5.2e-8), 5.2e-8);
    }

    #[test]
    fn a_collapsed_time_step_warns_with_its_ratio() {
        let w = time_step_collapse_warning(0.1e-8, 5.0e-8).expect("a fall to 2% warns");
        assert!(w.contains("2.00%") && w.contains("squashed") && w.contains("Refine Face") && w.contains("round the corner"), "{w}");
        assert!(time_step_collapse_warning(0.94 * 5.0e-8, 5.0e-8).is_none(), "the bulk viscosity's dip is normal");
        assert!(time_step_collapse_warning(0.3 * 5.0e-8, 5.0e-8).is_none());
        assert!(time_step_collapse_warning(f64::NAN, 5.0e-8).is_none());
        assert!(time_step_collapse_warning(1e-9, 0.0).is_none());
    }

    #[test]
    fn only_an_elastic_material_above_yield_warns() {
        let steel = oracles::job("m", build_box_geometry_mm(1.0, 1.0, 1.0), oracles::mesh(0.001), Vec::new(), Vec::new()).material;
        assert_eq!((steel.yield_pa, steel.hardening_modulus_pa), (Some(250e6), None));
        let w = elastic_above_yield_warning(&steel, 400e6).expect("400 MPa on an elastic 250 MPa steel warns");
        assert!(w.contains("(400 MPa)") && w.contains("(250 MPa)") && w.contains("yield locally"), "{w}");
        assert!(elastic_above_yield_warning(&steel, 200e6).is_none(), "below yield");
        assert!(elastic_above_yield_warning(&steel, f64::NAN).is_none());
        let plastic = WireMaterial { hardening_modulus_pa: Some(2e9), ..steel.clone() };
        assert!(elastic_above_yield_warning(&plastic, 400e6).is_none(), "a plastic material yields");
        let no_yield = WireMaterial { yield_pa: None, ..steel };
        assert!(elastic_above_yield_warning(&no_yield, 400e6).is_none(), "no yield strength to compare");
    }

    #[test]
    fn unstable_explicit_error_suggests_panel_controls() {
        let err = explicit_error(fieldcraft_explicit::Error::Unstable("energy blew up".into()));
        let msg = err.to_string();
        assert!(!msg.contains("time step scale"), "{msg}");
        assert!(msg.contains("coarser mesh") && msg.contains("shorter duration") && msg.contains("lower drop height"), "{msg}");
    }

    #[test]
    fn the_impact_and_its_peak_pass_report_live_time_inside_their_bands() {
        let (_, events) = crate::progress::capture::solve(&drop_block_job());
        crate::progress::capture::band(&events, "Impact time ", 0.5, 0.75, 3);
        crate::progress::capture::band(&events, "Impact peak pass ", 0.75, 0.85, 1);
        assert!(events.iter().any(|e| e.1.starts_with("Impact time ") && e.1.ends_with(" µs")), "the 0.25 ms drop reads in µs: {events:?}");
    }

    #[test]
    fn add_to_drop_height_adds_downward_velocity_and_increases_impact() {
        let make = |v_z: f64| {
            let mut job = edit(|s| {
                s.drop_height_m = 1.0;
                s.initial_velocity_m_s = [0.0, 0.0, v_z];
                s.velocity_mode = WireDropVelocityMode::AddToDropHeight;
                s.floor_offset_m = 0.0001;
                s.floor_friction = 0.2;
                s.duration_s = 0.0005;
                s.frames = 6;
            });
            job.mesh = fx_sim_wire::WireMeshSettings { quadratic: false, ..oracles::mesh(0.008) };
            job
        };
        let v_drop = (2.0 * G0 * 1.0_f64).sqrt();
        let drop_only = FieldCraftBackend.solve(&make(0.0), &mut no_progress()).expect("drop-only solves");
        let drop_plus = FieldCraftBackend.solve(&make(-0.5), &mut no_progress()).expect("drop+downward solves");
        let d0 = drop_only.summary.drop_test.as_ref().expect("drop summary 0");
        let d1 = drop_plus.summary.drop_test.as_ref().expect("drop summary 1");

        assert!(d0.floor_contact_detected && d1.floor_contact_detected);
        assert!((d0.launch_speed_m_s.expect("launch 0") - v_drop).abs() < 1e-6, "{d0:?}");
        assert!((d1.launch_speed_m_s.expect("launch 1") - (v_drop + 0.5)).abs() < 1e-6, "{d1:?}");
        let v0_obs = d0.observed_impact_speed_m_s.expect("observed 0");
        let v1_obs = d1.observed_impact_speed_m_s.expect("observed 1");
        assert!((d0.impact_velocity_m_s - v0_obs).abs() < 1e-12);
        assert!((d1.impact_velocity_m_s - v1_obs).abs() < 1e-12);
        assert!((v1_obs - (v0_obs + 0.5)).abs() < 1e-2, "1m + 0.5 m/s downward must be ~0.5 m/s faster: {v0_obs} vs {v1_obs}");
        assert!(
            d1.peak_von_mises_pa > d0.peak_von_mises_pa,
            "added downward velocity must increase peak stress: {} vs {}",
            d1.peak_von_mises_pa,
            d0.peak_von_mises_pa
        );
        assert!(d1.peak_contact_force_n > d0.peak_contact_force_n, "added downward velocity must increase floor force");
    }

    #[test]
    fn replace_drop_height_ignores_drop_height_and_refuses_zero_velocity() {
        let mut job = edit(|s| {
            s.drop_height_m = 1.0;
            s.initial_velocity_m_s = [0.0, 0.0, -0.5];
            s.velocity_mode = WireDropVelocityMode::ReplaceDropHeight;
            s.floor_offset_m = 0.0001;
            s.duration_s = 0.0005;
            s.frames = 6;
        });
        job.mesh = fx_sim_wire::WireMeshSettings { quadratic: false, ..oracles::mesh(0.008) };
        let out = FieldCraftBackend.solve(&job, &mut no_progress()).expect("replace mode solves");
        let d = out.summary.drop_test.as_ref().expect("drop summary");
        assert!(d.floor_contact_detected);
        assert!((d.launch_speed_m_s.expect("launch") - 0.5).abs() < 1e-9, "{d:?}");
        let obs = d.observed_impact_speed_m_s.expect("observed");
        assert!((obs - 0.5).abs() < 0.01, "expected ~0.502 m/s ignoring 1m drop height, got {obs}");
        assert_eq!(d.impact_velocity_m_s, obs);
        assert!(!out.summary.warnings.iter().any(|w| w.contains("has no velocity_mode")), "{:?}", out.summary.warnings);

        // A job from before `velocity_mode` existed (no field, non-zero velocity) runs as it did
        // then: the initial velocity replaces the drop height, with one warning saying so.
        let mut legacy = job.clone();
        if let WireAnalysisType::DropTest { velocity_mode, .. } = &mut legacy.analysis {
            *velocity_mode = None;
        }
        assert_eq!(DropSettings::of(&legacy.analysis).unwrap(), DropSettings::of(&job.analysis).unwrap());
        let old = FieldCraftBackend.solve(&legacy, &mut no_progress()).expect("legacy job solves");
        let d_old = old.summary.drop_test.as_ref().expect("legacy drop summary");
        assert_eq!(d_old.launch_speed_m_s, d.launch_speed_m_s, "{d_old:?}");
        let legacy_warnings: Vec<&String> = old.summary.warnings.iter().filter(|w| w.contains("has no velocity_mode")).collect();
        assert_eq!(legacy_warnings.len(), 1, "{:?}", old.summary.warnings);
        assert!(legacy_warnings[0].contains(&legacy.study_id) && legacy_warnings[0].contains("add_to_drop_height"), "{}", legacy_warnings[0]);

        // ReplaceDropHeight with zero initial_velocity_m_s must be refused even with drop_height_m > 0.
        let zero = edit(|s| {
            s.drop_height_m = 1.0;
            s.initial_velocity_m_s = [0.0; 3];
            s.velocity_mode = WireDropVelocityMode::ReplaceDropHeight;
        });
        let err = FieldCraftBackend.solve(&zero, &mut no_progress()).err().expect("refused").to_wire();
        assert_eq!(err.code, WireErrorCode::InvalidInput, "{err:?}");
        assert!(err.message.contains("replace_drop_height"), "{}", err.message);
    }

    #[test]
    fn lateral_only_no_contact_reports_none_observed_impact_and_warns() {
        let mut job = edit(|s| {
            s.drop_height_m = 1.0;
            s.initial_velocity_m_s = [1.0, 0.0, 0.0];
            s.velocity_mode = WireDropVelocityMode::ReplaceDropHeight;
            s.floor_offset_m = 0.0001;
            s.duration_s = 0.0005;
            s.frames = 6;
        });
        job.mesh = fx_sim_wire::WireMeshSettings { quadratic: false, ..oracles::mesh(0.008) };
        let out = FieldCraftBackend.solve(&job, &mut no_progress()).expect("lateral no-contact solves");
        let d = out.summary.drop_test.as_ref().expect("drop summary");
        assert!(!d.floor_contact_detected, "{d:?}");
        assert_eq!(d.launch_speed_m_s, Some(1.0));
        assert_eq!(d.observed_impact_speed_m_s, None);
        assert_eq!(d.impact_velocity_m_s, 0.0);
        assert_eq!(d.peak_contact_force_n, 0.0);
        assert!(
            out.summary.warnings.iter().any(|w| w.contains("No floor contact occurred") && w.contains("did not reach the floor")),
            "expected no-contact warning: {:?}",
            out.summary.warnings
        );
    }

    #[test]
    fn drop_volume_vtu_aligns_field_names_with_surface_vtu() {
        let mut job = drop_block_job();
        job.mesh = fx_sim_wire::WireMeshSettings { quadratic: false, ..oracles::mesh(0.008) };
        job.export_volume_vtu = true;
        let elastic = FieldCraftBackend.solve(&job, &mut no_progress()).expect("elastic drop solves");
        let doc = elastic.volume_vtu.as_deref().and_then(|b| std::str::from_utf8(b).ok()).expect("ASCII volume VTU");
        assert!(doc.contains("Vectors=\"Displacement\" Scalars=\"von_mises_avg_pa\""), "{doc}");
        for want in [
            "Name=\"Displacement\"",
            "Name=\"von_mises_avg_pa\"",
            "Name=\"disp_mag_m\"",
            "Name=\"disp_x_m\"",
            "Name=\"disp_y_m\"",
            "Name=\"disp_z_m\"",
        ] {
            assert!(doc.contains(want), "missing {want}");
        }
        assert!(!doc.contains("Name=\"von_mises_avg\""), "unaligned bare von_mises_avg name");
        assert!(!doc.contains("Name=\"disp_mag\""), "unaligned bare disp_mag name");
        // FXVF section-cut field keeps its internal field keys.
        let vf = elastic.volume_field.as_ref().expect("FXVF");
        assert!(vf.field(volume_field::VON_MISES).is_some() && vf.field(volume_field::DISP_MAG).is_some());

        // Plastic drop adds PlasticStrain_PEEQ (not bare plastic_strain).
        job.material.hardening_modulus_pa = Some(2e9);
        let plastic = FieldCraftBackend.solve(&job, &mut no_progress()).expect("plastic drop solves");
        let pdoc = plastic.volume_vtu.as_deref().and_then(|b| std::str::from_utf8(b).ok()).expect("plastic VTU");
        assert!(pdoc.contains("Name=\"PlasticStrain_PEEQ\""), "missing PlasticStrain_PEEQ");
        assert!(!pdoc.contains("Name=\"plastic_strain\""), "unaligned bare plastic_strain name");
    }
}
