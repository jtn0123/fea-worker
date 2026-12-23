//! Phase 5B explicit dynamics drop test: a free body dropped onto a rigid floor plane.
//!
//! The study is solved by FieldCraft's explicit central-difference operators
//! ([`fieldcraft_explicit`]; Belytschko, Liu, Moran, Elkhodary, *Nonlinear Finite Elements for
//! Continua and Structures*, 2nd ed., 2014, Box 6.1) on linear Bonet–Burton average-nodal-pressure
//! tetrahedra, so the mesh is always linear (Tet4): a quadratic setting is ignored with a warning.
//! Integration runs in a single streaming pass over the full simulated duration, accumulating
//! floor-contact events, windowed peak floor force, global peak-stress frame and per-body peak
//! stresses and displacements at every explicit time step with O(N + E) bounded memory.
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
//!   land on the step's end, is left out of the smallest increment ([`record_stable_increment`]).
//!
//! Results: `surface_field.bin` (`FXSF` v2) has up to `frames` frames (plus the peak-stress frame
//! if it fell between scheduled frames) labelled by time with `von_mises_avg`, `disp_mag`,
//! `disp_x/y/z` and, when plastic, `plastic_strain`; `volume_field.bin` (`FXVF` v1) holds the
//! frame of the peak stress; [`WireDropSummary`] has the peaks, the wall force history, the
//! deceleration `F / (m g₀)` and the energy balance.

use std::collections::{BTreeMap, VecDeque};
use std::ops::Range;
use std::time::Instant;

use fieldcraft_explicit::contact::{Evaluation, Interface};
use fieldcraft_explicit::elements::{ElementState, Motion, State, Workspace, internal_forces};
use fieldcraft_explicit::integrate::{BALANCE_TOLERANCE, CONTROLLING, HOURGLASS_TOLERANCE};
use fieldcraft_explicit::system::{NODE_DOFS, System, Wall};
use fieldcraft_explicit::{ControllingElement, Energies, Limits as ExplicitLimits};
use fieldcraft_model::{ExplicitDynamic, Friction, InitialVelocity, Load, Procedure, RigidWall, Set};
use fx_sim_wire::{
    FIELD_PLASTIC_STRAIN, FieldLocation, PROTOCOL_VERSION, SurfaceFrame, WireAnalysisType, WireBodySummary, WireConstraint, WireDropHistoryPoint,
    WireDropSummary, WireDropVelocityMode, WireJob, WireLoad, WireMaterial, WireResultSummary, WireStage, WireSurfaceField, WireVolumeField,
};

use crate::assembly::Assembly;
use crate::errors::WorkerError;
use crate::oracles::{self, Check, OracleResult};
use crate::psd::{G0, nodal_frame};
use crate::{
    Prepared, ProgressSink, SolveOutput, SurfaceMesh, active_loads, build_box_geometry_mm, diagnostics, nonlinear, scalar_field, solver_limits,
    validate_common, vec3_norm, volume_field, vtu, worker_info,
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
/// Increments between progress reports (matching `fieldcraft_explicit::integrate`).
const PROGRESS_EVERY: u64 = 64;
/// Relative tolerance for comparing integration times against scheduled boundaries.
const SAME_TIME: f64 = 1e-12;
/// Hourglass energy below this fraction of the run's largest energy is round-off.
const HOURGLASS_ROUND_OFF: f64 = 1e-9;
/// Squared length of a rigid wall normal's free projection below which every component is held.
const FREE_NORMAL_FLOOR: f64 = 1e-20;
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

/// One explicit frame per mesh node.
struct NodalFrame {
    time: f64,
    displacement: Vec<[f64; 3]>,
    von_mises: Vec<f64>,
    plastic_strain: Option<Vec<f64>>,
}

impl NodalFrame {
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
/// start every node at the drop velocity, integrate in time in a single streaming pass (tracking
/// floor contacts, per-body peak stresses and displacements, and the peak-stress frame at every
/// explicit time step with bounded memory), and write the frames and summary.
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

    drop_model(job, &s, &qmesh, &mut model)?;

    progress(WireStage::Solving, "Integrating the impact in time", 0.5);
    let solve_start = Instant::now();
    let (limits, threads) = solver_limits(job);
    let explicit_limits = ExplicitLimits { max_increments: MAX_DROP_INCREMENTS, max_dofs: limits.max_dofs, ..ExplicitLimits::default() };
    let run = crate::progress::Relay::new(WireStage::Solving, "Integrating the impact in time", 0.5, 0.85)
        .label(&|st| time_progress_label("Impact time", st))
        .run(progress, || crate::progress::with_threads(threads, || integrate_drop_streaming(&s, &model, &qmesh, &layout, &explicit_limits)))??;
    let solve_elapsed_ms = solve_start.elapsed().as_millis() as u64;

    progress(WireStage::RecoveringStress, "Recovering the impact frames", 0.85);
    finish(job, &s, &qmesh, &layout, run, v0, warnings, (mesh_elapsed_ms, solve_elapsed_ms, cad_volume_error_rel))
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
fn drop_model(
    job: &WireJob,
    s: &DropSettings,
    qmesh: &fieldcraft_mesh::tet::QualityMesh,
    model: &mut fieldcraft_model::Model,
) -> Result<(), WorkerError> {
    let n_unit = s.unit_normal().ok_or_else(|| WorkerError::invalid(Some("analysis"), "the floor normal must not be zero"))?;
    let v0 = s.initial_velocity();
    let wall_point = floor_point(s, qmesh, n_unit).ok_or_else(|| WorkerError::Internal("the drop test mesh has no nodes".into()))?;
    let labels: Vec<u32> = (1..=qmesh.points.len()).filter_map(|i| u32::try_from(i).ok()).collect();
    model.add_set(ALL_NODES_SET, Set { nodes: labels, ..Set::default() })?;

    // Gravity toward the floor unless the study brings its own.
    let has_own_gravity = active_loads(job).into_iter().any(|l| matches!(l, WireLoad::Gravity { .. }));
    if !has_own_gravity {
        let g = n_unit.map(|c| -G0 * c);
        model.add_load(GRAVITY_LOAD, Load::Gravity { acceleration: g, set: None })?;
        model.set_load_active(DROP_STEP, GRAVITY_LOAD, true)?;
    }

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
    Ok(())
}

/// A point on the floor: `floor_offset_m` below the lowest node along the unit normal `n`.
fn floor_point(s: &DropSettings, qmesh: &fieldcraft_mesh::tet::QualityMesh, n: [f64; 3]) -> Option<[f64; 3]> {
    let min_proj = qmesh.points.iter().map(|p| p[0] * n[0] + p[1] * n[1] + p[2] * n[2]).fold(f64::INFINITY, f64::min);
    min_proj.is_finite().then(|| n.map(|c| (min_proj - s.floor_offset_m) * c))
}

/// Updates the running smallest stable time increment, leaving out the final increment cut short
/// to land exactly on the step's end (`is_final_sliver`).
fn record_stable_increment(min_dt: &mut f64, dt: f64, is_final_sliver: bool) {
    if !is_final_sliver && dt.is_finite() && dt > 0.0 {
        *min_dt = min_dt.min(dt);
    }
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

/// Streaming time-weighted trailing-window peak tracker: exact streaming equivalent of a batch
/// trailing-window mean over `(time, value)` samples, keeping only samples inside the active
/// window (typically ~15 entries) instead of the entire time history.
struct WindowedPeakTracker {
    window: f64,
    samples: VecDeque<(f64, f64)>,
    last_time: Option<f64>,
    cum: f64,
    raw: f64,
    best: f64,
}

impl WindowedPeakTracker {
    fn new(window: f64) -> Self {
        Self { window, samples: VecDeque::new(), last_time: None, cum: 0.0, raw: 0.0, best: 0.0 }
    }

    fn push(&mut self, time: f64, value: f64) {
        let v = if value.is_finite() { value } else { 0.0 };
        self.raw = self.raw.max(v);
        if let Some(prev_t) = self.last_time {
            let dt = (time - prev_t).max(0.0);
            self.cum += v * dt;
        }
        self.last_time = Some(time);
        if self.window.is_finite() && self.window > 0.0 {
            self.samples.push_back((time, self.cum));
            while self.samples.len() > 2 && self.samples.get(1).is_some_and(|&(t_next, _)| t_next <= time - self.window) {
                self.samples.pop_front();
            }
            if self.samples.len() >= 2
                && let Some(&(t_front, cum_front)) = self.samples.front()
            {
                let span = time - t_front;
                if span >= 0.5 * self.window {
                    self.best = self.best.max((self.cum - cum_front) / span);
                }
            }
        }
    }

    fn peak(&self) -> f64 {
        if self.best > 0.0 { self.best } else { self.raw }
    }
}

/// Tracks floor-contact episodes and pre-impact center-of-mass speed at every explicit step in O(1)
/// memory.
#[derive(Debug, Default, Clone)]
struct ContactTracker {
    detected: bool,
    in_contact: bool,
    episode_start: f64,
    episode_end: f64,
    episode_count: usize,
    shortest_episode_s: Option<f64>,
    observed_impact_speed_m_s: Option<f64>,
    prev_momentum: [f64; 3],
}

impl ContactTracker {
    fn needs_momentum(&self) -> bool {
        self.observed_impact_speed_m_s.is_none()
    }

    fn record(&mut self, time: f64, contact_force_n: f64, momentum: Option<[f64; 3]>, total_mass: f64, is_start: bool) {
        if is_start {
            self.prev_momentum = momentum.unwrap_or([0.0; 3]);
        }
        if contact_force_n.is_finite() && contact_force_n > 0.0 {
            if self.observed_impact_speed_m_s.is_none() && total_mass.is_finite() && total_mass > 0.0 {
                let speed = vec3_norm(self.prev_momentum) / total_mass;
                if speed.is_finite() {
                    self.observed_impact_speed_m_s = Some(speed);
                }
            }
            self.detected = true;
            if !self.in_contact {
                self.in_contact = true;
                self.episode_start = time;
            }
            self.episode_end = time;
        } else if self.in_contact {
            self.close_episode();
        }
        if !is_start
            && self.observed_impact_speed_m_s.is_none()
            && let Some(m) = momentum
        {
            self.prev_momentum = m;
        }
    }

    fn close_episode(&mut self) {
        if self.in_contact {
            self.in_contact = false;
            self.episode_count += 1;
            let dur = (self.episode_end - self.episode_start).max(0.0);
            self.shortest_episode_s = Some(self.shortest_episode_s.map_or(dur, |old| old.min(dur)));
        }
    }
}

/// One captured explicit frame together with its exact time-step energies and normal floor force.
struct DropFrame {
    nodal: NodalFrame,
    energies: Energies,
    contact_force_n: f64,
}

/// Precomputed solver-to-mesh index tables for zero-allocation per-step stress and displacement
/// peak tracking across single- and multi-body assemblies.
struct MeshMapping {
    n_mesh_nodes: usize,
    num_bodies: usize,
    node_ranges: Vec<Range<usize>>,
    sys_node_to_mesh: Vec<Option<usize>>,
    sys_node_to_body: Vec<Option<usize>>,
    elem_nodes_flat: Vec<usize>,
    elem_node_spans: Vec<Range<usize>>,
    body_sys_elems: Vec<Vec<usize>>,
    inv_node_elem_count: Vec<f64>,
}

impl MeshMapping {
    fn new(qmesh: &fieldcraft_mesh::tet::QualityMesh, layout: &crate::assembly::BodyLayout, sys: &System) -> Self {
        let n_mesh_nodes = qmesh.points.len();
        let node_ranges = if layout.is_multi() { layout.node_ranges.clone() } else { std::iter::once(0..n_mesh_nodes).collect() };
        let num_bodies = node_ranges.len();
        let mut mesh_node_to_body = vec![None; n_mesh_nodes];
        for (b, range) in node_ranges.iter().enumerate() {
            for ni in range.clone() {
                if let Some(slot) = mesh_node_to_body.get_mut(ni) {
                    *slot = Some(b);
                }
            }
        }
        let sys_node_to_mesh: Vec<Option<usize>> =
            sys.labels.iter().map(|&l| l.checked_sub(1).and_then(|i| usize::try_from(i).ok()).filter(|&i| i < n_mesh_nodes)).collect();
        let sys_node_to_body: Vec<Option<usize>> =
            sys_node_to_mesh.iter().map(|m| m.and_then(|ni| mesh_node_to_body.get(ni).copied().flatten())).collect();
        let mut elem_nodes_flat = Vec::with_capacity(sys.elements.len().saturating_mul(4));
        let mut elem_node_spans = Vec::with_capacity(sys.elements.len());
        let mut body_sys_elems = vec![Vec::new(); num_bodies];
        let mut node_elem_count = vec![0u32; n_mesh_nodes];
        for (k, &label) in sys.elements.iter().enumerate() {
            let start = elem_nodes_flat.len();
            if let Some(e) = label.checked_sub(1).and_then(|i| usize::try_from(i).ok())
                && let Some(conn) = qmesh.elements.get(e)
            {
                for &node in conn {
                    let ni = node as usize;
                    if ni < n_mesh_nodes {
                        elem_nodes_flat.push(ni);
                        if let Some(c) = node_elem_count.get_mut(ni) {
                            *c = c.saturating_add(1);
                        }
                    }
                }
                let b = if layout.is_multi() { layout.body_of_element(e) } else { 0 };
                if let Some(list) = body_sys_elems.get_mut(b) {
                    list.push(k);
                }
            }
            elem_node_spans.push(start..elem_nodes_flat.len());
        }
        let inv_node_elem_count: Vec<f64> = node_elem_count.into_iter().map(|c| if c > 0 { 1.0 / f64::from(c) } else { 0.0 }).collect();
        Self {
            n_mesh_nodes,
            num_bodies,
            node_ranges,
            sys_node_to_mesh,
            sys_node_to_body,
            elem_nodes_flat,
            elem_node_spans,
            body_sys_elems,
            inv_node_elem_count,
        }
    }

    fn compute_body_nodal_vm(
        &self,
        body: usize,
        elements: &[ElementState],
        all_finite: bool,
        vm_scratch: &mut [f64],
        count_scratch: &mut [u32],
    ) -> f64 {
        let Some(node_range) = self.node_ranges.get(body).cloned() else {
            return 0.0;
        };
        let Some(sys_elems) = self.body_sys_elems.get(body) else {
            return 0.0;
        };
        if let Some(slice) = vm_scratch.get_mut(node_range.clone()) {
            slice.fill(0.0);
        }
        if all_finite {
            for &k in sys_elems {
                let Some(es) = elements.get(k) else { continue };
                let Some(span) = self.elem_node_spans.get(k).cloned() else { continue };
                let v = fieldcraft_fem::von_mises(&es.point.stress);
                if let Some(nodes) = self.elem_nodes_flat.get(span) {
                    for &ni in nodes {
                        if let Some(slot) = vm_scratch.get_mut(ni) {
                            *slot += v;
                        }
                    }
                }
            }
            let mut peak = 0.0_f64;
            for ni in node_range {
                if let (Some(slot), Some(&inv)) = (vm_scratch.get_mut(ni), self.inv_node_elem_count.get(ni)) {
                    *slot *= inv;
                    peak = max_preserving_nan(peak, *slot);
                }
            }
            peak
        } else {
            if let Some(slice) = count_scratch.get_mut(node_range.clone()) {
                slice.fill(0);
            }
            for &k in sys_elems {
                let Some(es) = elements.get(k) else { continue };
                let Some(span) = self.elem_node_spans.get(k).cloned() else { continue };
                let v = fieldcraft_fem::von_mises(&es.point.stress);
                if !v.is_finite() {
                    continue;
                }
                if let Some(nodes) = self.elem_nodes_flat.get(span) {
                    for &ni in nodes {
                        if let (Some(slot), Some(c)) = (vm_scratch.get_mut(ni), count_scratch.get_mut(ni)) {
                            *slot += v;
                            *c = c.saturating_add(1);
                        }
                    }
                }
            }
            let mut peak = 0.0_f64;
            for ni in node_range {
                if let (Some(slot), Some(&c)) = (vm_scratch.get_mut(ni), count_scratch.get(ni)) {
                    *slot = if c > 0 { *slot / f64::from(c) } else { 0.0 };
                    peak = max_preserving_nan(peak, *slot);
                }
            }
            peak
        }
    }

    fn element_scalar_to_nodes(&self, elements: &[ElementState], value_of: impl Fn(&ElementState) -> f64) -> Vec<f64> {
        let mut sum = vec![0.0; self.n_mesh_nodes];
        let mut count = vec![0u32; self.n_mesh_nodes];
        for (k, es) in elements.iter().enumerate() {
            let v = value_of(es);
            if !v.is_finite() {
                continue;
            }
            if let Some(span) = self.elem_node_spans.get(k).cloned()
                && let Some(nodes) = self.elem_nodes_flat.get(span)
            {
                for &ni in nodes {
                    if let (Some(s), Some(c)) = (sum.get_mut(ni), count.get_mut(ni)) {
                        *s += v;
                        *c = c.saturating_add(1);
                    }
                }
            }
        }
        sum.iter().zip(&count).map(|(s, &c)| if c > 0 { s / f64::from(c) } else { 0.0 }).collect()
    }

    fn build_nodal_frame(&self, time: f64, u: &[f64], elements: &[ElementState], plastic: bool) -> NodalFrame {
        let mut displacement = vec![[0.0; 3]; self.n_mesh_nodes];
        for (i, chunk) in u.as_chunks::<NODE_DOFS>().0.iter().enumerate() {
            if let Some(ni) = self.sys_node_to_mesh.get(i).copied().flatten()
                && let Some(slot) = displacement.get_mut(ni)
            {
                *slot = *chunk;
            }
        }
        let von_mises = self.element_scalar_to_nodes(elements, |es| fieldcraft_fem::von_mises(&es.point.stress));
        let plastic_strain = plastic.then(|| self.element_scalar_to_nodes(elements, |es| es.point.plastic_strain));
        NodalFrame { time, displacement, von_mises, plastic_strain }
    }
}

/// Streaming per-step tracker for global and per-body peak stresses and displacements.
///
/// Uses the exact inequality that a body's nodal-averaged von Mises stress cannot exceed the
/// maximum element von Mises stress in that body (bodies have disjoint node and element sets),
/// skipping nodal averaging on quiet or post-rebound steps without ever missing a peak.
struct PeakTracker {
    global_peak_vm: f64,
    global_peak_disp_sq: f64,
    body_peak_vm: Vec<f64>,
    body_peak_disp_sq: Vec<f64>,
    peak_frame: Option<DropFrame>,
    vm_scratch: Vec<f64>,
    count_scratch: Vec<u32>,
}

impl PeakTracker {
    fn new(mapping: &MeshMapping) -> Self {
        Self {
            global_peak_vm: 0.0,
            global_peak_disp_sq: 0.0,
            body_peak_vm: vec![0.0; mapping.num_bodies],
            body_peak_disp_sq: vec![0.0; mapping.num_bodies],
            peak_frame: None,
            vm_scratch: vec![0.0; mapping.n_mesh_nodes],
            count_scratch: vec![0; mapping.n_mesh_nodes],
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn observe_step(
        &mut self,
        time: f64,
        u: &[f64],
        elements: &[ElementState],
        inelastic: bool,
        energies: Energies,
        contact_force_n: f64,
        mapping: &MeshMapping,
    ) {
        for (i, chunk) in u.as_chunks::<NODE_DOFS>().0.iter().enumerate() {
            let d2 = chunk[0] * chunk[0] + chunk[1] * chunk[1] + chunk[2] * chunk[2];
            if d2.is_finite() {
                self.global_peak_disp_sq = self.global_peak_disp_sq.max(d2);
                if let Some(b) = mapping.sys_node_to_body.get(i).copied().flatten()
                    && let Some(slot) = self.body_peak_disp_sq.get_mut(b)
                {
                    *slot = slot.max(d2);
                }
            }
        }
        let mut new_global_peak = false;
        for b in 0..mapping.num_bodies {
            let Some(sys_elems) = mapping.body_sys_elems.get(b) else { continue };
            let mut elem_max = 0.0_f64;
            let mut all_finite = true;
            for &k in sys_elems {
                let Some(es) = elements.get(k) else { continue };
                let v = fieldcraft_fem::von_mises(&es.point.stress);
                if v.is_finite() {
                    elem_max = elem_max.max(v);
                } else {
                    all_finite = false;
                }
            }
            let cur_body = self.body_peak_vm.get(b).copied().unwrap_or(0.0);
            let needs_body = !all_finite || (cur_body.is_finite() && elem_max > cur_body);
            let needs_global = elem_max > self.global_peak_vm;
            if needs_body || needs_global {
                let b_peak = mapping.compute_body_nodal_vm(b, elements, all_finite, &mut self.vm_scratch, &mut self.count_scratch);
                if let Some(slot) = self.body_peak_vm.get_mut(b) {
                    *slot = max_preserving_nan(*slot, b_peak);
                }
                if b_peak.is_finite() && b_peak > self.global_peak_vm {
                    self.global_peak_vm = b_peak;
                    new_global_peak = true;
                }
            }
        }
        if new_global_peak {
            let nodal = mapping.build_nodal_frame(time, u, elements, inelastic);
            self.peak_frame = Some(DropFrame { nodal, energies, contact_force_n });
        }
    }
}

/// Times at a fixed interval: whether `t` has reached the next one.
struct Schedule {
    interval: f64,
    next: f64,
}

impl Schedule {
    fn due(&mut self, t: f64) -> bool {
        if t < self.next * (1.0 - SAME_TIME) {
            return false;
        }
        self.next = ((t / self.interval).floor() + 1.0) * self.interval;
        true
    }
}

/// Velocity constraints over an increment of length `dt` (matching
/// `fieldcraft_explicit::integrate::constrain`), additionally marking each body whose nodes
/// received a rigid-wall impulse.
#[allow(clippy::too_many_arguments)]
fn constrain(
    sys: &System,
    u: &[f64],
    v: &mut [f64],
    dt: f64,
    mass: &[f64],
    rates: &[f64],
    sys_node_to_body: &[Option<usize>],
    body_contacted: &mut [bool],
) -> f64 {
    for (c, p) in v.iter_mut().zip(&sys.prescribed) {
        if let Some(p) = p {
            *c = *p;
        }
    }
    for &(dof, k, value) in &sys.scaled_prescribed {
        if let (Some(c), Some(rate)) = (v.get_mut(dof), rates.get(k)) {
            *c = value * rate;
        }
    }
    let mut dissipated = 0.0;
    if dt > 0.0 && !sys.walls.is_empty() {
        let is_held = |dof: usize| {
            sys.prescribed.get(dof).is_some_and(Option::is_some)
                || (!sys.scaled_prescribed.is_empty() && sys.scaled_prescribed.iter().any(|&(d, _, _)| d == dof))
        };
        for w in &sys.walls {
            for &node in &w.nodes {
                let x = sys.xyz.get(node).copied().unwrap_or_default();
                let at = |k: usize| NODE_DOFS * node + k;
                let gap: f64 = (0..3).map(|k| (x[k] + u.get(at(k)).copied().unwrap_or(0.0) - w.point[k]) * w.normal[k]).sum();
                let normal: f64 = (0..3).map(|k| v.get(at(k)).copied().unwrap_or(0.0) * w.normal[k]).sum();
                if gap + dt * normal < 0.0 {
                    let held = [0, 1, 2].map(|k| is_held(at(k)));
                    let n_free = [0, 1, 2].map(|k| if held[k] { 0.0 } else { w.normal[k] });
                    let denom: f64 = n_free.iter().map(|c| c * c).sum();
                    if denom <= FREE_NORMAL_FLOOR {
                        continue;
                    }
                    let impulse = (-gap / dt - normal) / denom;
                    for (k, (&is_h, &nf)) in held.iter().zip(&n_free).enumerate() {
                        if !is_h && let Some(c) = v.get_mut(at(k)) {
                            *c += impulse * nf;
                        }
                    }
                    if let Some(b) = sys_node_to_body.get(node).copied().flatten()
                        && let Some(flag) = body_contacted.get_mut(b)
                    {
                        *flag = true;
                    }
                    if !w.friction.is_frictionless() {
                        dissipated += wall_friction(v, node, w, &held, &n_free, denom, impulse, mass.get(at(0)).copied().unwrap_or(0.0));
                    }
                }
            }
        }
    }
    for row in &sys.planes {
        row.project(v);
    }
    dissipated
}

/// Coulomb friction of a node stopped by a rigid wall (matching
/// `fieldcraft_explicit::integrate::wall_friction`).
#[allow(clippy::too_many_arguments)]
fn wall_friction(v: &mut [f64], node: usize, w: &Wall, held: &[bool; 3], n_free: &[f64; 3], denom: f64, impulse: f64, mass: f64) -> f64 {
    let at = |k: usize| NODE_DOFS * node + k;
    let vel = [0, 1, 2].map(|k| if held[k] { 0.0 } else { v.get(at(k)).copied().unwrap_or(0.0) });
    let vn = (0..3).map(|k| vel[k] * n_free[k]).sum::<f64>() / denom;
    let tangential = [0, 1, 2].map(|k| vel[k] - vn * n_free[k]);
    let slide = tangential.iter().map(|c| c * c).sum::<f64>().sqrt();
    if slide == 0.0 {
        return 0.0;
    }
    let cap = w.friction.coefficient(slide) * impulse;
    let keep = if slide <= cap { 0.0 } else { 1.0 - cap / slide };
    for (k, ((&is_h, &nf), &t_k)) in held.iter().zip(n_free).zip(&tangential).enumerate() {
        if !is_h && let Some(c) = v.get_mut(at(k)) {
            *c = vn * nf + keep * t_k;
        }
    }
    0.5 * mass * slide * slide * (1.0 - keep * keep)
}

/// `v_out = v_in + dt M⁻¹ (f_ext + f_contact − f_int)`.
fn accelerate(external: &[f64], ws: &Workspace, mass: &[f64], v_in: &[f64], dt: f64, v_out: &mut [f64]) {
    let internal = ws.stress_force.iter().zip(&ws.hourglass_force).zip(&ws.viscous_force);
    for ((((out, v), m), e), ((s, h), q)) in v_out.iter_mut().zip(v_in).zip(mass).zip(external).zip(internal) {
        *out = v + dt * ((e - (s + h + q)) / m);
    }
    if !ws.contact_force.is_empty() {
        for ((out, m), c) in v_out.iter_mut().zip(mass).zip(&ws.contact_force) {
            *out += dt * (c / m);
        }
    }
}

/// Evaluates explicit contact interfaces into `ws.contact_force`.
#[allow(clippy::too_many_arguments)]
fn contact_forces(
    contacts: &mut [Interface],
    sys: &System,
    u: &[f64],
    du: &[f64],
    dt_prev: f64,
    dt: f64,
    mass: &[f64],
    state: &State,
    ws: &mut Workspace,
) -> Vec<Evaluation> {
    ws.contact_force.fill(0.0);
    contacts.iter_mut().map(|c| c.forces(&sys.xyz, u, du, dt_prev, dt, mass, state, &mut ws.contact_force)).collect()
}

/// Constraint reactions `M (v_constrained − v_free) / Δt`, into `r`.
fn impulses(mass: &[f64], free: &[f64], constrained: &[f64], dt: f64, r: &mut [f64]) {
    for (r, (m, (f, c))) in r.iter_mut().zip(mass.iter().zip(free.iter().zip(constrained))) {
        *r = if c == f { 0.0 } else { m * (c - f) / dt };
    }
}

/// Sum of the constraint reactions projected onto the outward floor normal `n_unit`, clamped >= 0.
fn normal_reaction(reaction: &[f64], n_unit: [f64; 3]) -> f64 {
    let mut sum = [0.0; 3];
    for c in reaction.as_chunks::<NODE_DOFS>().0 {
        sum[0] += c[0];
        sum[1] += c[1];
        sum[2] += c[2];
    }
    let fn_n = sum[0] * n_unit[0] + sum[1] * n_unit[1] + sum[2] * n_unit[2];
    if fn_n.is_finite() { fn_n.max(0.0) } else { 0.0 }
}

/// Total linear momentum `Σ m_i v_i`.
fn total_momentum(v: &[f64], mass: &[f64]) -> [f64; 3] {
    let mut s = [0.0; 3];
    for (node, c) in v.as_chunks::<NODE_DOFS>().0.iter().enumerate() {
        for (k, (&ck, sk)) in c.iter().zip(&mut s).enumerate() {
            let m = mass.get(fieldcraft_explicit::discrete::dof(node, k)).copied().unwrap_or(0.0);
            *sk += m * ck;
        }
    }
    s
}

/// Result of the single-pass streaming explicit drop integration.
struct DropRun {
    dof_count: usize,
    frames: Vec<DropFrame>,
    peak_frame: Option<DropFrame>,
    initial_increment: f64,
    min_dt_s: f64,
    increments: u64,
    time: f64,
    completed: bool,
    total_mass: f64,
    energy: Energies,
    initial_kinetic: f64,
    peak_contact_force_n: f64,
    peak_displacement_m: f64,
    contact: ContactTracker,
    body_contacted: Vec<bool>,
    body_peak_vm: Vec<f64>,
    body_peak_disp: Vec<f64>,
    warnings: Vec<String>,
}

/// Runs the explicit central-difference drop integration in a single streaming pass over
/// `[0, duration_s]`, tracking every floor contact, per-body peak stress and displacement,
/// windowed peak floor force, and the global peak-stress frame at every time step with bounded
/// memory.
fn integrate_drop_streaming(
    s: &DropSettings,
    model: &fieldcraft_model::Model,
    qmesh: &fieldcraft_mesh::tet::QualityMesh,
    layout: &crate::assembly::BodyLayout,
    limits: &ExplicitLimits,
) -> Result<DropRun, WorkerError> {
    let resolved = model.resolve().map_err(|e| explicit_error(fieldcraft_explicit::Error::Model(e)))?;
    let step = model.step(DROP_STEP).ok_or_else(|| WorkerError::Internal("the drop test has no explicit step".into()))?;
    let Procedure::ExplicitDynamic(settings) = &step.procedure else {
        return Err(WorkerError::Internal("the drop test step is not explicit".into()));
    };
    let mut sys = System::new(model, &resolved, step, settings, limits).map_err(explicit_error)?;
    let n_unit = s.unit_normal().unwrap_or([0.0, 0.0, 1.0]);
    let end = settings.end_time;
    let scale = settings.dt_scale;
    let bulk = settings.bulk_viscosity;
    let max_increments = settings.max_increments.min(limits.max_increments);
    let mut warnings = sys.warnings.clone();

    let mut critical: Vec<ControllingElement> = sys
        .hexes
        .iter()
        .map(|h| (h.label, h.length, h.material, h.mass_factor, None))
        .chain(sys.tets.iter().map(|t| (t.label, t.length, t.material, t.mass_factor, None)))
        .chain(sys.quads.iter().map(|q| (q.label, q.length, q.material, q.mass_factor, Some(q.theory))))
        .chain(sys.tris.iter().map(|t| (t.label, t.length, t.material, t.mass_factor, Some(t.theory))))
        .chain(sys.rods.iter().map(|r| (r.label, r.length, r.material, 1.0, None)))
        .map(|(label, length, m, f, theory)| {
            let c = sys.materials.get(m).map_or(f64::INFINITY, |mat| match theory {
                Some(t) => mat.plane_wave_speed(t),
                None => mat.wave_speed,
            });
            ControllingElement { label, increment: length * f.sqrt() / c }
        })
        .collect();
    critical.sort_by(|a, b| a.increment.total_cmp(&b.increment).then(a.label.cmp(&b.label)));
    critical.truncate(CONTROLLING);

    let n = sys.dofs();
    let mass = sys.dof_mass();
    if let Some(d) = mass.iter().position(|m| !(*m > 0.0 && m.is_finite())) {
        let (node_idx, dir) = fieldcraft_explicit::discrete::node_direction(d);
        let label = sys.labels.get(node_idx).copied().unwrap_or(0);
        return Err(explicit_error(fieldcraft_explicit::Error::Invalid(format!(
            "node {label} has no mass in direction {}; explicit dynamics needs a mass at every node (give the nodes only springs or dashpots use a point mass)",
            dir + 1
        ))));
    }
    let elements_smallest = critical.first().map(|c| c.increment);
    if let Some((l, name)) = &sys.discrete_increment
        && elements_smallest.is_none_or(|e| *l < e)
    {
        warnings.push(format!("spring or dashpot `{name}` limits the time increment to {l:.3e} (before the scale factor)"));
    }
    let smallest = elements_smallest
        .into_iter()
        .chain(sys.discrete_increment.as_ref().map(|l| l.0))
        .reduce(f64::min)
        .filter(|d| *d > 0.0 && d.is_finite())
        .ok_or_else(|| {
            explicit_error(fieldcraft_explicit::Error::Invalid(
                "no element has a finite, positive critical time increment (check the material constants)".into(),
            ))
        })?;
    let estimate = end / (scale * smallest);
    if estimate > max_increments as f64 {
        let first = critical.first().map_or(0, |c| c.label);
        return Err(explicit_error(fieldcraft_explicit::Error::Limit(format!(
            "the step needs about {estimate:.3e} increments of {:.3e} (element {first} controls it), more than the cap of {max_increments}",
            scale * smallest
        ))));
    }

    let frames_est = (end / settings.output_interval()).ceil() + 3.0;
    let per_frame = 6 * sys.labels.len() + 6 * sys.elements.len();
    let values = frames_est * per_frame as f64;
    if values > limits.max_output_values as f64 {
        return Err(explicit_error(fieldcraft_explicit::Error::Limit(format!(
            "the output would hold {values:.3e} numbers; the limit is {} (lengthen the output interval, or request fewer frames)",
            limits.max_output_values
        ))));
    }

    let mapping = MeshMapping::new(qmesh, layout, &sys);
    let total_mass: f64 = sys.mass.iter().sum::<f64>() + sys.discrete.mass.iter().sum::<f64>() / 3.0;
    let mut ws = Workspace::new(&sys);
    let mut previous = Workspace::new(&sys);
    let mut contacts = std::mem::take(&mut sys.contacts);
    let mut state = State::new(&sys);
    let mut eroded_count = 0usize;
    let mut u = vec![0.0; n];
    let mut du = vec![0.0; n];
    let v0 = sys.initial_velocity.clone();
    let initial_kinetic = 0.5 * v0.iter().zip(&mass).map(|(v, m)| m * v * v).sum::<f64>();
    let inelastic = sys.materials.iter().any(|m| m.j2.as_ref().is_some_and(|j| j.flow.is_some()));

    let start_motion = Motion { u: &u, du: &du, v: &v0, dt: 0.0, time: 0.0, bulk: &bulk };
    let crit = internal_forces(&sys, &start_motion, &mut state, &mut ws).map_err(explicit_error)?;
    let mut dt_half = (scale * crit).min(end);
    let initial_increment = dt_half;
    let mut min_dt_s = initial_increment;
    if !contacts.is_empty() {
        let _ = contact_forces(&mut contacts, &sys, &u, &du, 0.0, scale * crit, &mass, &state, &mut ws);
    }

    let timed = !sys.scaled_external.is_empty();
    let mut force = sys.external.clone();
    sys.applied_force(0.0, &mut force);
    let mut force_before = force.clone();
    let mut rates = Vec::with_capacity(sys.amplitudes.len());
    sys.amplitude_rates(0.0, dt_half, 0.0, &mut rates);

    let mut v_half = vec![0.0; n];
    accelerate(&force, &ws, &mass, &v0, 0.5 * dt_half, &mut v_half);
    let mut free = v_half.clone();
    let mut body_contacted = vec![false; mapping.num_bodies];
    let wall_friction = constrain(&sys, &u, &mut v_half, dt_half, &mass, &rates, &mapping.sys_node_to_body, &mut body_contacted);
    let mut reaction = vec![0.0; n];
    impulses(&mass, &free, &v_half, 0.5 * dt_half, &mut reaction);

    let impulse_work = |r: &[f64], before: &[f64], after: &[f64], dt: f64| -> f64 {
        dt * r.iter().zip(before.iter().zip(after)).map(|(r, (a, b))| r * 0.5 * (a + b)).sum::<f64>()
    };
    let mut energy = Energies {
        kinetic: initial_kinetic,
        constraint: impulse_work(&reaction, &v0, &v_half, 0.5 * dt_half),
        friction: wall_friction,
        ..Energies::default()
    };

    let crit_window = FORCE_WINDOW_TRANSITS * (initial_increment / scale.max(f64::MIN_POSITIVE));
    let mut windowed_force = WindowedPeakTracker::new(crit_window);
    let mut contact_tracker = ContactTracker::default();
    let mut peak_tracker = PeakTracker::new(&mapping);

    let contact_force_0 = normal_reaction(&reaction, n_unit);
    windowed_force.push(0.0, contact_force_0);
    contact_tracker.record(0.0, contact_force_0, Some(total_momentum(&v0, &mass)), total_mass, true);

    let mut frames_due = Schedule { interval: settings.output_interval(), next: settings.output_interval() };
    let mut out_frames = Vec::with_capacity(s.frames as usize + 2);
    out_frames.push(DropFrame {
        nodal: mapping.build_nodal_frame(0.0, &u, &state.elements, inelastic),
        energies: energy,
        contact_force_n: contact_force_0,
    });

    let mut t = 0.0;
    let mut increments = 0u64;
    let mut peak_internal: f64 = 0.0;
    let mut v_now = v0;
    let mut completed = true;
    let mut v_new = vec![0.0; n];
    fieldcraft_model::progress::stage("Time", Some(end), "");
    loop {
        if increments.is_multiple_of(PROGRESS_EVERY) {
            fieldcraft_model::progress::count(t);
            fieldcraft_model::progress::check().map_err(|e| explicit_error(fieldcraft_explicit::Error::Model(e)))?;
        }
        if increments >= max_increments {
            completed = false;
            warnings.push(format!("stopped at time {t:.6e} after {increments} increments (the cap); the step ends at {end:.6e}"));
            break;
        }
        for ((x, dx), v) in u.iter_mut().zip(du.iter_mut()).zip(&v_half) {
            *dx = dt_half * v;
            *x += *dx;
        }
        t += dt_half;
        increments += 1;
        std::mem::swap(&mut ws, &mut previous);
        let motion = Motion { u: &u, du: &du, v: &v_half, dt: dt_half, time: t, bulk: &bulk };
        let crit = internal_forces(&sys, &motion, &mut state, &mut ws).map_err(explicit_error)?;
        for &(index, _) in &state.eroded {
            let internal = state.elements.get(index).map_or(0.0, |e| e.energy);
            energy.eroded += internal;
            eroded_count += 1;
        }
        let remaining = end - t;
        let last = remaining <= SAME_TIME * end;
        record_stable_increment(&mut min_dt_s, dt_half, last);
        let dt_next = if last { 0.0 } else { (scale * crit).min(remaining) };
        let dt_n = 0.5 * (dt_half + dt_next);
        if !contacts.is_empty() {
            let found = contact_forces(&mut contacts, &sys, &u, &du, dt_half, scale * crit, &mass, &state, &mut ws);
            for e in &found {
                energy.friction += e.dissipation;
            }
        }
        if timed {
            std::mem::swap(&mut force, &mut force_before);
            sys.applied_force(t, &mut force);
        }
        sys.amplitude_rates(t, dt_next, dt_half, &mut rates);
        accelerate(&force, &ws, &mass, &v_half, dt_n, &mut v_new);
        free.clone_from(&v_new);
        energy.friction += constrain(&sys, &u, &mut v_new, dt_next, &mass, &rates, &mapping.sys_node_to_body, &mut body_contacted);
        impulses(&mass, &free, &v_new, dt_n, &mut reaction);

        let weight = 0.5 * dt_half / dt_n;
        let [mut internal, mut hourglass, mut viscous, mut external, mut constraint, mut kinetic] = [0.0; 6];
        let forces = ws.stress_force.iter().zip(&ws.hourglass_force).zip(&ws.viscous_force);
        let before = previous.stress_force.iter().zip(&previous.hourglass_force).zip(&previous.viscous_force);
        let per_dof = v_now.iter_mut().zip(&v_half).zip(&v_new).zip(&mass).zip(&du).zip(force.iter().zip(&force_before)).zip(&reaction);
        for ((((((((now, vh), vn), m), dx), (e, e0)), r), ((s, h), q)), ((s0, h0), q0)) in per_dof.zip(forces).zip(before) {
            *now = vh + weight * (vn - vh);
            internal += dx * (s0 + s);
            hourglass += dx * (h0 + h);
            viscous += dx * (q0 + q);
            external += dx * (0.5 * (e0 + e));
            constraint += r * 0.5 * (vh + vn);
            kinetic += m * *now * *now;
        }
        energy.internal += 0.5 * internal;
        energy.hourglass += 0.5 * hourglass;
        energy.viscous += 0.5 * viscous;
        energy.external += external;
        energy.constraint += dt_n * constraint;
        energy.kinetic = 0.5 * kinetic;
        if !sys.added_mass.is_empty() {
            let per_node = v_now.as_chunks::<NODE_DOFS>().0.iter().zip(&sys.added_mass);
            energy.added_kinetic = 0.5 * per_node.map(|(v, m)| m * (v[0] * v[0] + v[1] * v[1] + v[2] * v[2])).sum::<f64>();
        }
        if !ws.contact_force.is_empty() {
            let work: f64 = du.iter().zip(ws.contact_force.iter().zip(&previous.contact_force)).map(|(d, (c, c0))| d * (c0 + c)).sum();
            energy.contact -= 0.5 * work;
        }
        peak_internal = peak_internal.max(energy.internal.abs());
        energy.balance = energy.kinetic + energy.internal + energy.hourglass + energy.viscous + energy.contact
            - energy.external
            - energy.constraint
            - initial_kinetic;
        if !(energy.balance.is_finite() && !crit.is_nan()) {
            return Err(explicit_error(fieldcraft_explicit::Error::Unstable(format!(
                "the solution is not finite at time {t:.6e} (increment {increments})"
            ))));
        }

        let contact_force_n = normal_reaction(&reaction, n_unit);
        windowed_force.push(t, contact_force_n);
        let mom = contact_tracker.needs_momentum().then(|| total_momentum(&v_now, &mass));
        contact_tracker.record(t, contact_force_n, mom, total_mass, false);
        peak_tracker.observe_step(t, &u, &state.elements, inelastic, energy, contact_force_n, &mapping);

        if frames_due.due(t) || last {
            energy.plastic = state.elements.iter().map(|e| e.plastic_work).sum::<f64>();
            out_frames.push(DropFrame { nodal: mapping.build_nodal_frame(t, &u, &state.elements, inelastic), energies: energy, contact_force_n });
        }
        std::mem::swap(&mut v_half, &mut v_new);
        dt_half = dt_next;
        if last {
            break;
        }
    }
    if !completed && out_frames.last().map(|f| f.nodal.time) != Some(t) {
        energy.plastic = state.elements.iter().map(|e| e.plastic_work).sum::<f64>();
        let contact_force_n = normal_reaction(&reaction, n_unit);
        out_frames.push(DropFrame { nodal: mapping.build_nodal_frame(t, &u, &state.elements, inelastic), energies: energy, contact_force_n });
    }
    contact_tracker.close_episode();
    energy.plastic = state.elements.iter().map(|e| e.plastic_work).sum::<f64>();
    if eroded_count > 0 {
        warnings.push(format!("{eroded_count} elements eroded (their material failed); their internal energy at erosion was {:.4e}", energy.eroded));
    }
    let error = energy.relative_error(initial_kinetic);
    if error > BALANCE_TOLERANCE {
        warnings.push(format!("the energy balance is off by {:.2}% of the largest energy (kinetic, internal or work)", 100.0 * error));
    }
    let floor = HOURGLASS_ROUND_OFF
        * [initial_kinetic, energy.kinetic, peak_internal, energy.external.abs(), energy.constraint.abs()].into_iter().fold(0.0, f64::max);
    if energy.hourglass.abs() > HOURGLASS_TOLERANCE * peak_internal && energy.hourglass.abs() > floor {
        warnings.push(format!(
            "hourglass energy is {:.1}% of the largest internal energy; refine the mesh or change the hourglass control",
            100.0 * energy.hourglass.abs() / peak_internal.max(f64::MIN_POSITIVE)
        ));
    }

    let body_peak_disp: Vec<f64> = peak_tracker.body_peak_disp_sq.into_iter().map(f64::sqrt).collect();
    Ok(DropRun {
        dof_count: n,
        frames: out_frames,
        peak_frame: peak_tracker.peak_frame,
        initial_increment,
        min_dt_s,
        increments,
        time: t,
        completed,
        total_mass,
        energy,
        initial_kinetic,
        peak_contact_force_n: windowed_force.peak(),
        peak_displacement_m: peak_tracker.global_peak_disp_sq.sqrt(),
        contact: contact_tracker,
        body_contacted,
        body_peak_vm: peak_tracker.body_peak_vm,
        body_peak_disp,
        warnings,
    })
}

/// The frames, summary and fields of a solved drop test.
#[allow(clippy::too_many_arguments)]
fn finish(
    job: &WireJob,
    s: &DropSettings,
    qmesh: &fieldcraft_mesh::tet::QualityMesh,
    layout: &crate::assembly::BodyLayout,
    mut run: DropRun,
    v0: [f64; 3],
    mut warnings: Vec<String>,
    timing: (u64, u64, Option<f64>),
) -> Result<SolveOutput, WorkerError> {
    let (mesh_elapsed_ms, solve_elapsed_ms, cad_volume_error_rel) = timing;
    let n_unit = s.unit_normal().unwrap_or([0.0, 0.0, 1.0]);
    let n = qmesh.points.len();
    warnings.append(&mut run.warnings);
    if !run.completed {
        warnings.push(format!(
            "The drop test stopped at its cap of {MAX_DROP_INCREMENTS} time increments, at t = {:.4e} s of {:.4e} s; shorten the duration or coarsen the mesh",
            run.time, s.duration_s
        ));
    }

    let plastic = layout.materials.iter().any(|m| nonlinear::fieldcraft_plastic(&job.analysis, m).is_some());
    let peak_contact_force_n = run.peak_contact_force_n;
    let floor_contact_detected = run.contact.detected || peak_contact_force_n > 0.0;
    if !floor_contact_detected {
        warnings.push(
            "No floor contact occurred during the simulated interval: the part did not reach the floor; lengthen the duration, lower the floor \
clearance, or direct the initial velocity toward the floor"
                .into(),
        );
    }
    let mass = run.total_mass;
    let launch_speed_m_s = Some(vec3_norm(v0));
    let observed_impact_speed_m_s = if floor_contact_detected { run.contact.observed_impact_speed_m_s.or(launch_speed_m_s) } else { None };
    let impact_velocity_m_s = observed_impact_speed_m_s.unwrap_or(0.0);
    let peak_deceleration_g = if mass > 0.0 { peak_contact_force_n / (mass * G0) } else { 0.0 };
    let min_dt_s = run.min_dt_s;
    warnings.extend(time_step_collapse_warning(min_dt_s, run.initial_increment));

    let mut nodal = run.frames;
    let frame_peak = nodal.iter().map(|f| f.nodal.max_von_mises()).fold(0.0, f64::max);

    // Frames `duration / (frames − 1)` apart can step over a stiff part's impact entirely; the
    // streaming per-step peak joins the frames whenever it is higher than the scheduled frames.
    let frame_spacing = s.duration_s / f64::from(s.frames.saturating_sub(1).max(1));
    if let Some(shortest) = run.contact.shortest_episode_s {
        let lasted = shortest.max(min_dt_s);
        if frame_spacing > lasted {
            let impact_desc = if run.contact.episode_count > 1 {
                format!("{} floor impacts, shortest about {:.1} µs", run.contact.episode_count, lasted * 1e6)
            } else {
                format!("the floor force lasted about {:.1} µs", lasted * 1e6)
            };
            let scope =
                if run.completed { "throughout the run".to_owned() } else { format!("up to t = {:.4e} s (stopped at the increment cap)", run.time) };
            warnings.push(format!(
                "The output frames are {:.1} µs apart, longer than the impact ({impact_desc}): the peak stress, safety factor and floor force are \
tracked at every time step {scope} instead, and the peak-stress frame is added to the frames",
                frame_spacing * 1e6
            ));
        }
    }

    let mut peak_kept: Option<usize> = None;
    if let Some(pf) = run.peak_frame
        && pf.nodal.max_von_mises() > frame_peak
    {
        let at = nodal.partition_point(|x| x.nodal.time <= pf.nodal.time);
        nodal.insert(at, pf);
        peak_kept = Some(at);
    }

    let history: Vec<WireDropHistoryPoint> = nodal
        .iter()
        .map(|f| WireDropHistoryPoint {
            time_s: f.nodal.time,
            max_displacement_m: f.nodal.max_displacement(),
            max_von_mises_pa: f.nodal.max_von_mises(),
            kinetic_energy_j: f.energies.kinetic,
            internal_energy_j: f.energies.internal,
            contact_force_n: f.contact_force_n,
        })
        .collect();

    let peak =
        peak_kept.or_else(|| nodal.iter().enumerate().max_by(|a, b| a.1.nodal.max_von_mises().total_cmp(&b.1.nodal.max_von_mises())).map(|(k, _)| k));
    let peak_frame = peak.and_then(|k| nodal.get(k)).ok_or_else(|| WorkerError::Internal("the drop test wrote no frames".into()))?;
    let peak_von_mises_pa = peak_frame.nodal.max_von_mises();
    let peak_displacement_m = run.peak_displacement_m.max(nodal.iter().map(|f| f.nodal.max_displacement()).fold(0.0, f64::max));
    if let Some(wall) = floor_point(s, qmesh, n_unit)
        && let Some(c) = point_contact(&qmesh.points, &qmesh.elements, (&peak_frame.nodal.displacement, &peak_frame.nodal.von_mises), wall, n_unit)
    {
        // The struck body's material says whether the contact yields.
        let struck = layout.node_ranges.iter().position(|r| r.contains(&c.node)).and_then(|b| layout.materials.get(b)).unwrap_or(&job.material);
        warnings.extend(point_contact_warning(c.touching, nonlinear::fieldcraft_plastic(&job.analysis, struck).is_some()));
    }

    // Frames: at most `frames`, evenly thinned, keeping the first, the last, and the peak frame.
    let surface = SurfaceMesh::new(qmesh);
    let mut kept: Vec<usize> = match peak {
        Some(at) => {
            let others: Vec<usize> = (0..nodal.len()).filter(|&k| k != at).collect();
            nonlinear::thin_indices(others.len(), s.frames as usize).into_iter().filter_map(|k| others.get(k).copied()).collect()
        }
        None => nonlinear::thin_indices(nodal.len(), s.frames as usize),
    };
    kept.extend(peak);
    kept.sort_unstable();
    kept.dedup();
    let frames: Vec<SurfaceFrame> = kept
        .into_iter()
        .filter_map(|k| nodal.get(k).map(|f| (k, &f.nodal)))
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
    let disp_mag: Vec<f64> = peak_frame.nodal.displacement.iter().map(|u| vec3_norm(*u)).collect();
    let mut volume_fields: Vec<(&str, &[f64])> = vec![(volume_field::VON_MISES, &peak_frame.nodal.von_mises), (volume_field::DISP_MAG, &disp_mag)];
    if plastic && let Some(p) = &peak_frame.nodal.plastic_strain {
        volume_fields.push((FIELD_PLASTIC_STRAIN, p));
    }
    let volume_field: Option<WireVolumeField> =
        volume_field::or_warn(volume_field::build(qmesh, &peak_frame.nodal.displacement, &volume_fields), &mut warnings);
    let volume_vtu = if job.export_volume_vtu {
        // The surface frames' own field keys: the volume export names them as the surface export
        // does, and writes the displacement's magnitude and components as the frames have them.
        let mut vtu_fields: Vec<(&str, &[f64])> = vec![(volume_field::VON_MISES, &peak_frame.nodal.von_mises)];
        if plastic && let Some(p) = &peak_frame.nodal.plastic_strain {
            vtu_fields.push((FIELD_PLASTIC_STRAIN, p));
        }
        Some(vtu::fields_volume_vtu(qmesh, &peak_frame.nodal.displacement, true, &vtu_fields, &layout.cell_body_ids())?)
    } else {
        None
    };

    let drop = WireDropSummary {
        impact_velocity_m_s,
        duration_s: run.time,
        increments: run.increments,
        min_dt_s,
        peak_von_mises_pa,
        peak_displacement_m,
        peak_contact_force_n,
        peak_deceleration_g,
        energy_balance_rel: run.energy.relative_error(run.initial_kinetic),
        history,
        launch_speed_m_s,
        observed_impact_speed_m_s,
        floor_contact_detected,
    };
    let has_non_gravity_load = active_loads(job).iter().any(|l| !matches!(l, WireLoad::Gravity { .. }));
    let mut uncontacted_bodies: Vec<&str> = Vec::new();
    let body_summaries: Vec<WireBodySummary> = if !layout.is_multi() {
        Vec::new()
    } else {
        layout
            .ids
            .iter()
            .enumerate()
            .map(|(b, id)| {
                let nodes = layout.node_ranges.get(b).cloned().unwrap_or(0..0);
                let max_u = run.body_peak_disp.get(b).copied().unwrap_or(0.0);
                let max_vm = run.body_peak_vm.get(b).copied().unwrap_or(0.0);
                let contacted = run.body_contacted.get(b).copied().unwrap_or(false);
                if !contacted {
                    uncontacted_bodies.push(id.as_str());
                }
                let yield_pa = layout.materials.get(b).and_then(|m| m.yield_pa);
                let min_safety_factor = if contacted || has_non_gravity_load { crate::body_safety_factor(yield_pa, max_vm) } else { None };
                WireBodySummary {
                    id: id.clone(),
                    node_count: nodes.len(),
                    element_count: layout.elem_ranges.get(b).map_or(0, |r| r.len()),
                    max_displacement_m: max_u,
                    max_von_mises_pa: max_vm,
                    min_safety_factor,
                    min_temperature_c: None,
                    max_temperature_c: None,
                }
            })
            .collect()
    };

    if layout.is_multi() {
        // One elastic-above-yield warning per material, at the highest peak of its bodies.
        let mut peaks: BTreeMap<&str, (&WireMaterial, f64)> = BTreeMap::new();
        for (b, m) in body_summaries.iter().zip(&layout.materials) {
            let entry = peaks.entry(m.name.as_str()).or_insert((m, b.max_von_mises_pa));
            entry.1 = max_preserving_nan(entry.1, b.max_von_mises_pa);
        }
        warnings.extend(peaks.values().filter_map(|(m, peak)| elastic_above_yield_warning(m, *peak)));
    } else {
        warnings.extend(elastic_above_yield_warning(&job.material, peak_von_mises_pa));
    }

    if floor_contact_detected && !uncontacted_bodies.is_empty() {
        for name in &uncontacted_bodies {
            warnings.push(format!(
                "Body '{name}' did not contact the floor during the simulated interval ({:.4e} s): its floor impact was not captured; lengthen the \
duration if every body should strike the floor",
                run.time
            ));
        }
    }

    let min_safety_factor = if !run.completed {
        warnings.push(
            "Safety factor withheld: the drop test stopped at the increment cap before reaching the requested duration, so later impacts or peak \
stresses may not have been captured"
                .into(),
        );
        None
    } else if !floor_contact_detected {
        None
    } else if layout.is_multi() && !uncontacted_bodies.is_empty() {
        warnings.push("Assembly safety factor withheld: not every body contacted the floor during the simulated interval".into());
        None
    } else if layout.is_multi() {
        crate::complete_safety_factor(body_summaries.iter().map(|b| (b.id.as_str(), b.max_von_mises_pa, b.min_safety_factor)), &mut warnings)
    } else {
        crate::body_safety_factor(job.material.yield_pa, peak_von_mises_pa)
    };

    let dofs = run.dof_count;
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
        strain_energy_j: run.energy.internal,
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
    use fieldcraft_explicit::{Frame, solve_explicit};

    use super::*;
    use crate::{FieldCraftBackend, SimBackend, label_index, no_progress};
    use fx_sim_wire::WireErrorCode;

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

    fn frame_to_nodal(
        frame: &Frame,
        qmesh_elements: &[Vec<u32>],
        n: usize,
        nodes: &BTreeMap<u32, usize>,
        elements: &BTreeMap<u32, usize>,
    ) -> NodalFrame {
        let displacement = (0..n)
            .map(|i| u32::try_from(i + 1).ok().and_then(|l| nodes.get(&l)).and_then(|&k| frame.displacement.get(k)).copied().unwrap_or_default())
            .collect();
        let vm_elem: Vec<f64> = frame.stress.iter().map(fieldcraft_fem::von_mises).collect();
        let von_mises = element_to_nodes(qmesh_elements, n, elements, &vm_elem);
        let plastic_strain = (!frame.plastic_strain.is_empty()).then(|| element_to_nodes(qmesh_elements, n, elements, &frame.plastic_strain));
        NodalFrame { time: frame.time, displacement, von_mises, plastic_strain }
    }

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
        if best > 0.0 { best } else { raw }
    }

    fn smallest_increment(increments: &[f64], initial: f64) -> f64 {
        let mut min_dt = initial;
        for (idx, &dt) in increments.iter().enumerate() {
            record_stable_increment(&mut min_dt, dt, idx + 1 == increments.len());
        }
        min_dt
    }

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
        let vm = res.frames.iter().map(|f| frame_to_nodal(f, &prepared.qmesh.elements, n, &nodes, &elements).max_von_mises()).fold(0.0, f64::max);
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
    fn a_drop_test_of_bonded_bodies_is_refused() {
        // The checks of the stress at bonded joints do not cover drop tests.
        use crate::tied::{assembly_job, box_body, face, tie};
        let mut job = assembly_job(
            "bonded",
            vec![box_body("Lower", [20.0; 3], [0.0; 3], crate::steel(), None), box_body("Upper", [20.0; 3], [0.0, 0.0, 20.0], crate::steel(), None)],
            vec![tie("Glue", face(0, "Z_MAX"), face(1, "Z_MIN"))],
            0.01,
            Vec::new(),
            Vec::new(),
        );
        job.analysis = drop_block_job().analysis;
        let err = FieldCraftBackend.solve(&job, &mut no_progress()).err().map(|e| e.to_wire());
        assert!(err.as_ref().is_some_and(|e| e.message.contains("cannot bond bodies with ties")), "{err:?}");
    }

    #[test]
    fn time_labels_read_in_micro_or_milliseconds() {
        assert_eq!(time_label(2.5e-4), "t=250.00 µs");
        assert_eq!(time_label(1.5e-3), "t=1.500 ms");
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
    fn the_impact_reports_live_time_inside_its_band() {
        let (_, events) = crate::progress::capture::solve(&drop_block_job());
        crate::progress::capture::band(&events, "Impact time ", 0.5, 0.85, 3);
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

    #[test]
    fn windowed_peak_tracker_matches_batch_windowed_peak() {
        let cases: Vec<(Vec<f64>, Vec<f64>, f64)> = vec![
            // Single impact with initial one-step spike followed by plateau.
            (
                (0..40).map(|i| i as f64 * 0.2e-6).collect(),
                (0..40)
                    .map(|i| {
                        if i == 10 {
                            200_000.0
                        } else if (11..25).contains(&i) {
                            40_000.0
                        } else {
                            0.0
                        }
                    })
                    .collect(),
                2.0e-6,
            ),
            // Two staggered impacts separated by a long quiet gap.
            (
                (0..200).map(|i| i as f64 * 0.25e-6).collect(),
                (0..200)
                    .map(|i| {
                        if (5..15).contains(&i) {
                            30_000.0
                        } else if (150..165).contains(&i) {
                            55_000.0
                        } else {
                            0.0
                        }
                    })
                    .collect(),
                2.5e-6,
            ),
            // Sparse samples wider than the window: falls back to raw peak.
            (vec![0.0, 1e-3, 2e-3], vec![0.0, 12_345.0, 0.0], 1e-5),
            // Non-finite samples ignored cleanly.
            (vec![0.0, 1e-6, 2e-6, 3e-6], vec![0.0, f64::NAN, 5_000.0, 5_000.0], 2e-6),
        ];
        for (times, values, window) in cases {
            let batch = windowed_peak(&times, &values, window);
            let mut tracker = WindowedPeakTracker::new(window);
            for (&t, &v) in times.iter().zip(&values) {
                tracker.push(t, v);
            }
            let streamed = tracker.peak();
            assert!((streamed - batch).abs() <= 1e-12 * batch.max(1.0), "streamed={streamed} batch={batch}");
        }
    }

    /// Regression for B1 (06_deep_probes.json commands 1-7): extending the drop duration from
    /// 0.5 ms to 50 ms on a staggered two-body assembly must still capture the later-impacting
    /// weak body's peak stress, yield warning, and governing assembly safety factor.
    #[test]
    fn b1_staggered_long_duration_matches_short_control_and_flags_weak_body() {
        let steel = WireMaterial {
            name: "Steel".into(),
            young_pa: 200e9,
            poisson: 0.3,
            density_kg_m3: Some(7850.0),
            yield_pa: Some(250e6),
            hardening_modulus_pa: None,
            ..crate::steel()
        };
        let weak_al = WireMaterial {
            name: "WeakAl".into(),
            young_pa: 70e9,
            poisson: 0.33,
            density_kg_m3: Some(2700.0),
            yield_pa: Some(30e6),
            hardening_modulus_pa: None,
            ..crate::steel()
        };
        let make = |id: &str, duration_s: f64| {
            let mut job = crate::tied::assembly_job(
                id,
                vec![
                    crate::tied::box_body("BoxA", [20.0, 20.0, 20.0], [0.0, 0.0, 0.0], steel.clone(), None),
                    crate::tied::box_body("BoxB", [20.0, 20.0, 20.0], [40.0, 0.0, 0.58], weak_al.clone(), None),
                ],
                Vec::new(),
                0.02,
                Vec::new(),
                Vec::new(),
            );
            job.mesh.quadratic = false;
            job.analysis = WireAnalysisType::DropTest {
                drop_height_m: 1.0,
                initial_velocity_m_s: [0.0; 3],
                velocity_mode: Some(WireDropVelocityMode::AddToDropHeight),
                floor_normal: [0.0, 0.0, 1.0],
                floor_offset_m: 0.00003,
                floor_friction: 0.0,
                duration_s,
                frames: 6,
                dt_scale: 0.85,
                nonlinear_geometry: true,
            };
            job
        };

        let ctrl = FieldCraftBackend.solve(&make("drop-mb-ctrl", 0.0005), &mut no_progress()).expect("short control solves");
        let long = FieldCraftBackend.solve(&make("drop-mb-long", 0.05), &mut no_progress()).expect("long duration solves");

        let dc = ctrl.summary.drop_test.as_ref().expect("ctrl drop summary");
        let dl = long.summary.drop_test.as_ref().expect("long drop summary");
        assert!(dc.floor_contact_detected && dl.floor_contact_detected);
        assert_eq!(ctrl.summary.body_summaries.len(), 2);
        assert_eq!(long.summary.body_summaries.len(), 2);

        // Extending duration must never erase an earlier body or assembly maximum.
        for (bc, bl) in ctrl.summary.body_summaries.iter().zip(&long.summary.body_summaries) {
            assert!(
                bl.max_von_mises_pa >= bc.max_von_mises_pa * (1.0 - 1e-12),
                "body {} peak stress dropped on longer duration: short={} long={}",
                bc.id,
                bc.max_von_mises_pa,
                bl.max_von_mises_pa
            );
            assert!(
                bl.max_displacement_m >= bc.max_displacement_m * (1.0 - 1e-12),
                "body {} peak displacement dropped on longer duration: short={} long={}",
                bc.id,
                bc.max_displacement_m,
                bl.max_displacement_m
            );
        }
        assert!(dl.peak_von_mises_pa >= dc.peak_von_mises_pa * (1.0 - 1e-12));
        assert!(dl.peak_contact_force_n >= dc.peak_contact_force_n * (1.0 - 1e-12));
        assert!(dl.peak_displacement_m >= dc.peak_displacement_m * (1.0 - 1e-12));

        // WeakAl (BoxB) yields above 30 MPa and governs the failing assembly safety factor in both runs.
        assert!(long.summary.body_summaries[1].max_von_mises_pa > 30e6, "BoxB missed impact: {:?}", long.summary.body_summaries[1]);
        let sf_ctrl = ctrl.summary.min_safety_factor.expect("ctrl assembly SF");
        let sf_long = long.summary.min_safety_factor.expect("long assembly SF");
        assert!(sf_ctrl < 1.0 && sf_long < 1.0, "WeakAl must fail in both runs: ctrl={sf_ctrl}, long={sf_long}");
        assert!(sf_long <= sf_ctrl * (1.0 + 1e-12), "extending duration raised SF: ctrl={sf_ctrl}, long={sf_long}");
        assert!(
            long.summary.warnings.iter().any(|w| w.contains("WeakAl") && w.contains("above its yield strength")),
            "expected WeakAl yield warning in long run: {:?}",
            long.summary.warnings
        );
    }

    /// Regression for B1: extending duration on a drop test with an extra non-gravity mechanical
    /// force must never miss the impact or reduce earlier maxima.
    #[test]
    fn duration_extension_with_extra_force_preserves_peaks() {
        let make = |duration_s: f64| {
            let mut job = edit(|s| {
                s.drop_height_m = 0.0;
                s.initial_velocity_m_s = [0.0, 0.0, -2.0];
                s.velocity_mode = WireDropVelocityMode::ReplaceDropHeight;
                s.floor_offset_m = 0.00003;
                s.duration_s = duration_s;
                s.frames = 6;
            });
            job.mesh = fx_sim_wire::WireMeshSettings { quadratic: false, ..oracles::mesh(0.02) };
            job.loads = vec![WireLoad::ForceOnFaces {
                name: "DownPush".into(),
                face_refs: Vec::new(),
                face_names: vec!["Z_MAX".into()],
                force_n: [0.0, 0.0, -50.0],
            }];
            job
        };

        let short = FieldCraftBackend.solve(&make(0.0005), &mut no_progress()).expect("short drop with load solves");
        let long = FieldCraftBackend.solve(&make(0.025), &mut no_progress()).expect("long drop with load solves");
        let ds = short.summary.drop_test.as_ref().expect("short drop summary");
        let dl = long.summary.drop_test.as_ref().expect("long drop summary");
        assert!(ds.floor_contact_detected && dl.floor_contact_detected);
        assert!(dl.peak_von_mises_pa >= ds.peak_von_mises_pa * (1.0 - 1e-12), "short={} long={}", ds.peak_von_mises_pa, dl.peak_von_mises_pa);
        assert!(
            dl.peak_contact_force_n >= ds.peak_contact_force_n * (1.0 - 1e-12),
            "short={} long={}",
            ds.peak_contact_force_n,
            dl.peak_contact_force_n
        );
        assert!(dl.peak_displacement_m >= ds.peak_displacement_m * (1.0 - 1e-12));
        let sf_s = short.summary.min_safety_factor.expect("short SF");
        let sf_l = long.summary.min_safety_factor.expect("long SF");
        assert!(sf_l <= sf_s * (1.0 + 1e-12), "short SF={sf_s} long SF={sf_l}");
    }

    /// When a multi-body drop ends before a higher body reaches the floor, the worker must warn
    /// and withhold the assembly safety factor rather than claiming a passing verdict.
    #[test]
    fn uncontacted_body_in_multibody_drop_withholds_assembly_safety_factor_and_warns() {
        let mut job = staggered_drop_assembly(10.0, Some(30e6));
        if let WireAnalysisType::DropTest { duration_s, .. } = &mut job.analysis {
            *duration_s = 0.0002;
        }
        let out = FieldCraftBackend.solve(&job, &mut no_progress()).expect("partial-contact drop solves");
        let d = out.summary.drop_test.as_ref().expect("drop summary");
        assert!(d.floor_contact_detected, "Steel must still impact");
        assert_eq!(out.summary.body_summaries.len(), 2);
        assert!(out.summary.body_summaries[0].max_von_mises_pa > 1e6);
        assert!(out.summary.body_summaries[0].min_safety_factor.is_some());
        assert!(out.summary.body_summaries[1].min_safety_factor.is_none(), "uncontacted body must not report a noise-derived SF");
        assert!(out.summary.min_safety_factor.is_none(), "assembly SF must be withheld when Aluminium never contacted the floor");
        assert!(
            out.summary.warnings.iter().any(|w| w.contains("Aluminium") && w.contains("did not contact the floor")),
            "expected warning naming uncontacted Aluminium: {:?}",
            out.summary.warnings
        );
    }

    /// When no floor contact occurs during a gravity fall, numerical noise in free flight must
    /// not produce a misleading safety factor.
    #[test]
    fn no_contact_free_fall_withholds_safety_factor_despite_numerical_noise() {
        let mut job = edit(|s| {
            s.drop_height_m = 0.0;
            s.initial_velocity_m_s = [0.0, 0.0, -0.01];
            s.velocity_mode = WireDropVelocityMode::ReplaceDropHeight;
            s.floor_offset_m = 0.01;
            s.duration_s = 0.001;
            s.frames = 6;
        });
        job.mesh = fx_sim_wire::WireMeshSettings { quadratic: false, ..oracles::mesh(0.02) };
        let out = FieldCraftBackend.solve(&job, &mut no_progress()).expect("no-contact free fall solves");
        let d = out.summary.drop_test.as_ref().expect("drop summary");
        assert!(!d.floor_contact_detected);
        assert!(d.observed_impact_speed_m_s.is_none());
        assert!(out.summary.min_safety_factor.is_none(), "no-contact drop must withhold safety factor");
        assert!(out.summary.warnings.iter().any(|w| w.contains("No floor contact occurred")), "{:?}", out.summary.warnings);
    }
}
