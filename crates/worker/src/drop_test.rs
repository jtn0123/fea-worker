//! Phase 5B explicit dynamics drop test: a free body dropped onto a rigid floor plane.
//!
//! The motion is integrated by explicit central differences (Belytschko, Liu, Moran, Elkhodary,
//! *Nonlinear Finite Elements for Continua and Structures*, 2nd ed., 2014, Box 6.1) on quadratic
//! tetrahedra, or on FieldCraft's average-nodal-pressure linear ones when the study asks for them
//! ([`crate::drop_elements`]). One pass over the simulated time follows the floor contacts and the
//! displacement peaks at every step, and the stress and floor force through an averaging window
//! that belongs to the part, not to the mesh ([`crate::drop_window`]). A part that strikes the
//! floor with a rounded surface, a corner or a yielding edge gets a finer mesh there
//! ([`crate::drop_contact`]).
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
//!   land on the step's end, is left out of the smallest increment ([`record_stable_increment`]);
//! - a contact whose patch the mesh cannot resolve, or whose shape gives no size to resolve
//!   ([`contact_mesh_warning`]);
//! - a flat landing with too few elements through the wall over it or across it, whose force reads
//!   low ([`flat_warning`]);
//! - the stress of a wave that crosses a wall with fewer than three elements through it
//!   ([`wave_stress_warning`]);
//! - a flat face that lands a hair off level, whose force depends strongly on the angle
//!   ([`tilt_warning`]);
//! - a peak that comes from a place the mesh was not made for, such as a second blow
//!   ([`elsewhere_warning`]);
//! - a peak where a rounded surface touches along a line: the force is sound, the stress off by a
//!   quarter or more ([`line_warning`]);
//! - a peak stress at a sharp inner corner ([`inner_corner_warning`]);
//! - elements that disagree about the peak stress ([`stress_spread_warning`]);
//! - a stress spike shorter than the averaging window that alone passes the yield strength
//!   ([`spike_remark`]);
//! - bodies whose own averaging windows differ widely ([`window_warning`]);
//! - a run that ends while the part still presses on the floor, comes down for another blow
//!   ([`next_blow_warning`]) or carries a stress that may still rise ([`late_peak_warning`]).
//!
//! These are judged for each body and each place it lands on, and name the body when there are
//! several, and listed with the gravest first ([`Doubt`]). What does not question a result is a note:
//! how fast the part left the floor and what energy the model's floor took ([`rebound_note`]), spikes
//! below the yield strength, frames too far apart to show the impact, and which elements were used. A drop too large to finish is
//! refused before it starts: [`MAX_DROP_INCREMENTS`], [`MAX_ELEMENT_UPDATES`], [`MAX_DROP_MEMORY`].
//!
//! Results: `surface_field.bin` (`FXSF` v2) has up to `frames` frames (plus the peak-stress frame
//! if it fell between scheduled frames) labelled by time with `von_mises_avg`, `disp_mag`,
//! `disp_x/y/z` and, when plastic, `plastic_strain`; `volume_field.bin` (`FXVF` v1) holds the
//! frame of the peak stress; [`WireDropSummary`] has the peaks, the wall force history, the
//! deceleration `F / (m g₀)` and the energy balance.

use std::collections::{BTreeMap, VecDeque};
use std::ops::Range;
use std::time;

use fieldcraft_explicit::elements::Motion;
use fieldcraft_explicit::integrate::BALANCE_TOLERANCE;
use fieldcraft_explicit::system::{NODE_DOFS, System};
use fieldcraft_explicit::{Energies, Limits as ExplicitLimits};
use fieldcraft_mesh::size::LocalSize;
use fieldcraft_model::{ExplicitDynamic, Friction, InitialVelocity, Load, MassScaling, Procedure, RigidWall, Set};
use fx_sim_wire::{
    FIELD_PLASTIC_STRAIN, FieldLocation, PROTOCOL_VERSION, SurfaceFrame, WireAnalysisType, WireBodySummary, WireConstraint, WireDropHistoryPoint,
    WireDropSummary, WireDropVelocityMode, WireJob, WireLoad, WireMaterial, WireResultSummary, WireStage, WireSurfaceField, WireVolumeField,
};

use crate::assembly::Assembly;
use crate::drop_contact::{self, Budget, ELEMENT_VOLUME, Flat, PAD_ELEMENTS, Patch, Refinement, Strike, Unresolved};
use crate::drop_elements::{self, AddedMass, Elements, Forces};
use crate::drop_swing::Swing;
use crate::drop_window::{self, DropFrame, Instant, NodalFrame, Observer, StressPeak};
use crate::errors::WorkerError;
use crate::oracles::{self, Check, OracleResult};
use crate::psd::{G0, nodal_frame};
use crate::{
    Prepared, ProgressSink, SolveOutput, SurfaceMesh, active_loads, build_box_geometry_mm, diagnostics, nonlinear, scalar_field, solver_limits,
    validate_common, vec3_norm, volume_field, vtu, worker_info,
};

/// The threads worth using on an impact of `elements` elements, of the `most` allowed. A run is
/// thousands of short steps, and handing out a step costs more than it gains on a small mesh:
/// 405 elements ran fastest on 2 threads, 1371 on 6, 6097 on 6 (17 took twice as long on 1371),
/// 24 000 nearly so on 12 and 98 000 on all 17. The result does not depend on them.
fn useful_threads(elements: usize, most: usize) -> usize {
    let few = elements.div_ceil(256).min(6);
    most.min(few.max(elements / 2000)).max(1)
}

/// Name of the FieldCraft explicit dynamic step of a drop test.
pub const DROP_STEP: &str = "drop";
/// Name of the set of every node (initial velocity and floor contact).
const ALL_NODES_SET: &str = "DROP_ALL_NODES";
/// Name of the gravity load the study adds when it has none of its own.
const GRAVITY_LOAD: &str = "DROP_GRAVITY";
/// Cap on the explicit time increments of one drop test.
pub const MAX_DROP_INCREMENTS: u64 = 2_000_000;
/// Cap on the element updates (elements times time increments) of one drop test. A quadratic element
/// takes 0.35 to 0.45 µs per increment on two threads of an Apple M-series processor, the averaging
/// window and the search for the peaks included, so this is two to two and a half hours there. The
/// last run of a convergence study needs some 20 times the updates of the study itself (1.5 times
/// finer elements, a quarter of the increment): a 25 mm cube over 2 ms needs 1.3e10. Each of its nine
/// runs has this cap to itself.
pub const MAX_ELEMENT_UPDATES: f64 = 2e10;
/// A drop test with more element updates than this (a quarter of an hour, see
/// [`MAX_ELEMENT_UPDATES`]) gets its smallest elements made heavier, since the smallest one sets the
/// time increment of the whole mesh and a detailed part has a few far smaller than the rest: only as
/// much as brings the run to this size, and at most [`MAX_ADDED_MASS`] of the part's mass.
const LONG_RUN_UPDATES: f64 = 2e9;
const MAX_ADDED_MASS: f64 = 5e-3;
/// Cap on the memory a drop test may need for its elements, averaging window and frames (bytes).
pub const MAX_DROP_MEMORY: f64 = 4e9;
/// Output frames of a drop test (`FXSF`).
pub const DROP_FRAMES: (u32, u32) = (2, 60);
/// Longest simulated duration (s).
pub const MAX_DURATION_S: f64 = 1.0;
/// Largest floor friction coefficient.
pub const MAX_FLOOR_FRICTION: f64 = 2.0;
/// Largest drop height (m) and clearance (m).
pub const MAX_DROP_HEIGHT_M: f64 = 1_000.0;
/// Time between progress reports, when a run also learns that it was told to stop.
const PROGRESS_EVERY: time::Duration = time::Duration::from_millis(200);
/// Relative tolerance for comparing integration times against scheduled boundaries.
const SAME_TIME: f64 = 1e-12;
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
/// Share of a part's bounding-box diagonal its elements measure at the automatic mesh size; the
/// mesh at a rounded contact scales with the study's size against it.
const AUTO_SIZE_FRACTION: f64 = 0.06;
/// The largest share of the stable increment a run takes, whatever the study asks for.
const MAX_DT_SCALE: f64 = 0.95;
/// The share of the stable increment a contact mesh is sized for. The study's own share must not
/// change the mesh, or a time-step study would change both.
const USUAL_DT_SCALE: f64 = 0.85;
/// Elements that disagree about the peak stress by more than this share of it do not resolve it.
/// On the graded meshes of an elastic sphere whose exact stress is known, the peak was within 7%
/// where they agreed to 13%, and 14-16% off where they disagreed by 21% or more.
const STRESS_SPREAD_WARN: f64 = 0.2;
/// A stress shorter than the averaging window is reported when it exceeds the averaged peak by
/// more than this share.
const SPIKE_WARN: f64 = 0.1;
/// A body whose centre still comes down at more than this share of the speed of the impact when the run
/// ends has another blow before it.
const NEXT_BLOW_SPEED: f64 = 0.02;
/// Goes with every result on quadratic elements: older versions used linear ones without saying so, and
/// reported the highest value of any single time step.
const QUADRATIC_NOTE: &str = "This drop test used quadratic elements, as the study's mesh settings ask. Earlier versions used linear elements \
whatever the setting said, and gave the highest stress and force of any single time step instead of a mean over a short time. A study run again \
gives other numbers, usually closer ones, and takes two to seven times as long";
/// Goes with every result on linear elements.
const LINEAR_NOTE: &str = "The peak stress and floor force are means over a short time set by the part. Earlier versions gave the highest of any \
single time step, which depended on the mesh, so a study run again gives other numbers, usually lower ones. This drop test used linear elements, \
as the study's mesh settings ask; quadratic ones are more accurate";
/// A stress that is still this share of the peak as the run ends may be on its way to a higher one.
const STILL_HIGH: f64 = 0.9;
/// Quadratic elements through a wall that resolve the stress of a wave that crosses it.
const STRESS_WALL_ELEMENTS: f64 = 3.0;
/// A flat that lands a little off level is told once its force is lower than the level one by this.
const TILT_LOSS_WARN: f64 = 0.05;
/// Facets up to this share of the half width `a` of a contact give a curved surface's force and stress:
/// facets `e` wide stay `e²/8R` off a surface that is pressed in by `a²/R`, here 3% of it. At 1.07 half
/// widths a ball gave 8% too much force and 20% too much stress, at 2.1 a stress 2.2 times too high.
const FACETS_ACROSS: f64 = 0.5;
/// Times in a run at which the bend of the bodies is read.
const BENDS_READ: f64 = 1000.0;
/// The mesh at a contact may be coarser than the size asked for by this factor: the mesher grades it.
const MESHED: f64 = 1.2;
/// Bodies whose averaging windows differ by more than this factor are reported: the shortest is
/// used for all of them.
const WINDOWS_DIFFER: f64 = 1.5;
/// A flat landing with fewer than this share of the elements it needs gets a warning.
const ENOUGH_ELEMENTS: f64 = 0.85;
/// Elements a flat landing needs through the wall over it when they are linear: with three the plate
/// of [`drop_contact::WALL_ELEMENTS`] has its force within 3%, with two it is 6% low.
const LINEAR_WALL_ELEMENTS: f64 = 3.0;
/// A peak force of which this share comes from places the mesh was not made for is reported.
const ELSEWHERE_WARN: f64 = 0.1;
/// The floor taking more than this share of the impact's energy is a doubt about the rebound.
const FLOOR_LOSS_WARN: f64 = 0.05;

/// What a warning says may be wrong, the gravest first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Doubt {
    /// The run has not seen the whole impact.
    Run,
    /// The floor force, and the stress with it.
    Force,
    /// The peak stress or the safety factor.
    Stress,
    /// The mesh or the settings, whatever that does to the results.
    Setup,
}

/// What a result says beside its numbers.
#[derive(Default)]
struct Remarks {
    warnings: Vec<(Doubt, String)>,
    /// Remarks that do not question a result.
    notes: Vec<String>,
}

impl Remarks {
    fn warn(&mut self, doubt: Doubt, messages: impl IntoIterator<Item = String>) {
        self.warnings.extend(messages.into_iter().map(|m| (doubt, m)));
    }

    /// The warnings, the gravest first, and the notes.
    fn lists(mut self) -> (Vec<String>, Vec<String>) {
        self.warnings.sort_by_key(|(doubt, _)| *doubt);
        (self.warnings.into_iter().map(|(_, m)| m).collect(), self.notes)
    }
}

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

    /// The speed toward the floor (m/s) at which the part reaches it under `gravity` toward it
    /// (m/s²), and the time (s) it takes. `None` when it never does.
    fn landing(&self, gravity: f64) -> Option<(f64, f64)> {
        let n = self.unit_normal()?;
        let launch = -self.initial_velocity().iter().zip(n).map(|(v, n)| v * n).sum::<f64>();
        let square = launch * launch + 2.0 * gravity * self.floor_offset_m;
        let speed = (square >= 0.0).then(|| square.sqrt())?;
        if self.floor_offset_m == 0.0 {
            return Some((launch.max(0.0), 0.0));
        }
        (launch + speed > 0.0).then(|| (speed, 2.0 * self.floor_offset_m / (launch + speed)))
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

/// The acceleration (m/s²) toward the floor of unit normal `n`: the study's own gravity, or the
/// standard one it gets without any.
fn gravity_toward_floor(job: &WireJob, n: [f64; 3]) -> f64 {
    let own: Vec<f64> = active_loads(job)
        .into_iter()
        .filter_map(|l| match l {
            WireLoad::Gravity { acceleration_m_s2, .. } => Some(-acceleration_m_s2.iter().zip(n).map(|(a, n)| a * n).sum::<f64>()),
            _ => None,
        })
        .collect();
    if own.is_empty() { G0 } else { own.iter().sum() }
}

/// A place where a body meets the floor, with the mesh its contact needs.
type Landing = (Strike, Option<Refinement>);

/// The places where each body of `asm` first meets the floor.
fn landings(job: &WireJob, asm: &Assembly<'_>, s: &DropSettings) -> Vec<Vec<Landing>> {
    let Some(n) = s.unit_normal() else { return Vec::new() };
    let speed = s.landing(gravity_toward_floor(job, n)).map_or(0.0, |(speed, _)| speed);
    let of_body = |body: &crate::assembly::BodyRef<'_>| {
        let automatic = AUTO_SIZE_FRACTION * box_diagonal(&body.geometry.positions_m);
        let mesh_size = body.mesh.target_size_m.unwrap_or(automatic);
        let budget = dilatational_wave_speed(body.material).map(|wave_speed| Budget {
            coarseness: (mesh_size / automatic).clamp(0.5, 1.5),
            mesh_size,
            wall_elements: wall_elements(body.mesh.quadratic),
            time_s: s.duration_s / USUAL_DT_SCALE,
            wave_speed,
        });
        let strikes = drop_contact::strikes(body.geometry, body.material, speed, n);
        // Linear elements are there to give what older versions gave; a flat landing they do not
        // resolve is told, with quadratic elements as the way out.
        let ours = |strike: &Strike| body.mesh.quadratic || !matches!(strike, Strike::Face(_));
        strikes.into_iter().map(|strike| (budget.filter(|_| ours(&strike)).and_then(|b| strike.refinement(b)), strike)).map(|(r, s)| (s, r)).collect()
    };
    asm.bodies.iter().map(of_body).collect()
}

/// Elements a flat landing needs through the wall over it.
fn wall_elements(quadratic: bool) -> f64 {
    if quadratic { drop_contact::WALL_ELEMENTS } else { LINEAR_WALL_ELEMENTS }
}

/// Makes the mesh of each body fine enough at every place where it first strikes the floor.
pub fn refine_contacts(job: &WireJob, asm: &Assembly<'_>, locals: &mut [Vec<LocalSize>]) -> Result<(), WorkerError> {
    let s = DropSettings::of(&job.analysis)?;
    for (landings, locals) in landings(job, asm, &s).into_iter().zip(locals) {
        let finer = landings.into_iter().filter_map(|(_, r)| r).filter_map(|r| r.region.map(|region| LocalSize { region, size: r.size }));
        locals.extend(finer);
    }
    Ok(())
}

/// The speed of a plane compression wave, `√(E (1 − ν) / ((1 + ν)(1 − 2ν) ρ))`.
fn dilatational_wave_speed(m: &WireMaterial) -> Option<f64> {
    let stiffness = m.young_pa * (1.0 - m.poisson) / ((1.0 + m.poisson) * (1.0 - 2.0 * m.poisson));
    Some((stiffness / m.density_kg_m3?).sqrt()).filter(|c| c.is_finite() && *c > 0.0)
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

/// Solve a prepared drop test: place the floor under the lowest node,
/// start every node at the drop velocity, integrate in time in a single streaming pass (tracking
/// floor contacts, per-body peak stresses and displacements, and the peak-stress frame at every
/// explicit time step with bounded memory), and write the frames and summary.
pub fn solve_drop_test_job(job: &WireJob, prepared: Prepared, progress: ProgressSink<'_>) -> Result<SolveOutput, WorkerError> {
    let Prepared { qmesh, mut model, mut warnings, mesh_elapsed_ms, cad_volume_error_rel, layout, .. } = prepared;
    let s = DropSettings::of(&job.analysis)?;
    warnings.extend(job.analysis.legacy_drop_velocity_warning(&job.study_id));
    warnings.extend(ignored_supports_warning(&job.constraints));
    let v0 = s.initial_velocity();
    if layout.is_multi() {
        warnings.push("The bodies of a drop test fall together but do not touch each other: only the floor is in contact".into());
    }

    drop_model(job, &s, &qmesh, &mut model)?;
    let landings = landings(job, &Assembly::new(job), &s);
    let gravity = gravity_toward_floor(job, s.unit_normal().unwrap_or([0.0, 0.0, 1.0]));

    progress(WireStage::Solving, "Integrating the impact in time", 0.5);
    let solve_start = time::Instant::now();
    let (limits, threads) = solver_limits(job);
    let threads = useful_threads(qmesh.elements.len(), threads);
    let explicit_limits = ExplicitLimits { max_increments: MAX_DROP_INCREMENTS, max_dofs: limits.max_dofs, ..ExplicitLimits::default() };
    let run = crate::progress::Relay::new(WireStage::Solving, "Integrating the impact in time", 0.5, 0.85)
        .label(&|st| time_progress_label("Impact time", st))
        .run(progress, || {
            crate::progress::with_threads(threads, || integrate_drop_streaming(&s, &model, &qmesh, &layout, &explicit_limits, (&landings, gravity)))
        })??;
    let solve_elapsed_ms = solve_start.elapsed().as_millis() as u64;

    progress(WireStage::RecoveringStress, "Recovering the impact frames", 0.85);
    finish(job, &s, &qmesh, &layout, &landings, run, v0, warnings, (mesh_elapsed_ms, solve_elapsed_ms, cad_volume_error_rel))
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
    ON_FLOOR_TOLERANCE * box_diagonal(points)
}

fn box_diagonal(points: &[[f64; 3]]) -> f64 {
    let (lo, hi) = points.iter().fold(([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]), |(lo, hi), p| {
        (std::array::from_fn(|k| lo[k].min(p[k])), std::array::from_fn(|k| hi[k].max(p[k])))
    });
    vec3_norm(std::array::from_fn(|k| hi[k] - lo[k]))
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

/// The warning for a peak stress at a sharp corner on the floor that touches it through more nodes
/// than a point contact; `plastic` when the struck body's material can yield, `of_body` names it.
fn corner_warning(of_body: &str, plastic: bool) -> String {
    let consequence = if plastic {
        "the plastic strain there gathers in the few elements at the corner and changes with the mesh size"
    } else {
        "at an ideal corner it has no finite limit and keeps rising as the mesh is refined"
    };
    format!(
        "The peak stress{of_body} is where a sharp corner struck the floor: {consequence}, so it is not a reliable value there; round the corner (a real \
one has a radius), or read the stress away from it"
    )
}

/// The warning for a peak stress at a rounded surface that touches the floor along a line, with
/// elements of `size` there. The mesh there is sized for the force: elements fit for the stress would be
/// too many. On the validation cylinders the force was within 1% from one mesh to the next and the
/// stress within 25%. With elements of 0.4 half widths a steel roller of 10 by 3 mm gave 1.58
/// times Hertz's stress of a long roller at its ends, where the material is free to give way sideways, and
/// 1.03 times half way between them.
fn line_warning(of_body: &str, patch: &Patch, size: f64) -> Option<String> {
    (size > MESHED * patch.stress_size()).then(|| {
        format!(
            "The peak stress{of_body} is where a rounded surface touches the floor along a line, over a strip only about {:.3} mm wide. The \
elements there are about {:.3} mm, fine enough for the floor force but not for the stress. Along the strip it may be off by a quarter. At an \
end of the strip, or when the strip lies at an angle to the floor, the stress is far higher, about 1.6 times at the square end of a level roller, \
and such a mesh can miss that. For a closer value, add a mesh of about {:.3} mm on that strip {REFINE_CONTACT}",
            2e3 * patch.half_width,
            1e3 * size,
            0.9e3 * patch.stress_size()
        )
    })
}

/// Whether mesh node `node` is within [`PEAK_NEAR_CONTACT_SIZES`] element sizes, or half widths, of
/// the contact `patch` in the undeformed mesh.
fn near(qmesh: &fieldcraft_mesh::tet::QualityMesh, node: usize, patch: &Patch) -> bool {
    let Some(peak) = qmesh.points.get(node) else { return false };
    patch.distance(*peak) <= PEAK_NEAR_CONTACT_SIZES * longest_edge_at(qmesh, node).max(patch.half_width)
}

/// How far the elements at mesh node `node` reach from it (m).
fn longest_edge_at(qmesh: &fieldcraft_mesh::tet::QualityMesh, node: usize) -> f64 {
    let Some(at) = qmesh.points.get(node) else { return 0.0 };
    let around = qmesh.elements.iter().filter(|c| c.contains(&(node as u32))).flatten().filter_map(|&i| qmesh.points.get(i as usize));
    around.map(|p| vec3_norm(std::array::from_fn(|k| p[k] - at[k]))).fold(0.0, f64::max)
}

/// A duration (s) in milliseconds that is no longer than it, to three digits.
fn no_longer_ms(duration_s: f64) -> String {
    let ms = 1e3 * duration_s;
    if !(ms.is_finite() && ms >= 1e-9) {
        return "0".into();
    }
    let step = 10f64.powf(ms.log10().floor() - 2.0);
    let digits = (-step.log10().round()).clamp(0.0, 12.0) as usize;
    format!("{:.digits$}", (ms / step * (1.0 + 1e-9)).floor() * step)
}

/// How to refine around a contact. A mesh size belongs to a whole face, and a ball or a roller has one
/// face that is far larger than its contact: on all of it such elements would be too many for the caps.
const REFINE_CONTACT: &str = "(+ Refine Face in the Mesh section; if the face is much larger than the contact, first divide it with Split Face so that \
only the part around the contact gets this mesh)";

/// The size of the elements around a place, and what the run needs of its duration.
#[derive(Debug, Clone, Copy)]
struct Seen {
    /// The mean size of the elements at the contact (m).
    size: f64,
    /// The smaller half width of the contact as the run had it (m), for a surface whose shape gives none.
    half_width: f64,
    duration_s: f64,
    /// A run shorter than this would lose the peak of the floor force; of the stress as well.
    force_s: f64,
    stress_s: f64,
}

impl Seen {
    /// What to do about a mesh that a run of this `duration_s` (if there is one short enough) would refine
    /// by itself: shorten the run if that keeps both peaks, else do as `refine` says for those it loses.
    fn advice(&self, duration_s: Option<f64>, refine: &str) -> String {
        let Some(d) = duration_s.filter(|d| *d >= self.force_s) else { return format!("To resolve it, {refine}") };
        let ms = no_longer_ms(d);
        if d >= self.stress_s {
            format!("Shorten the simulated duration to about {ms} ms, which refines the mesh there automatically")
        } else {
            let late = if self.stress_s.is_finite() {
                format!("comes {:.3} ms into the run", 1e3 * self.stress_s)
            } else {
                "may come after the end of this run".into()
            };
            format!(
                "The highest stress {late}, too late for a run that could afford smaller ones. For the floor force, run the first \
{ms} ms in a study of its own, which refines the mesh there automatically; for the stress, {refine}"
            )
        }
    }
}

/// The warning when the mesh does not resolve a place where a body (`of_body` names it) lands.
fn contact_mesh_warning(of_body: &str, strike: &Strike, refinement: Option<&Refinement>, seen: Seen) -> Option<String> {
    match strike {
        Strike::Rounded(patch) | Strike::Corner(patch) | Strike::Edge(patch)
            if patch.half_width > 0.0 && seen.size > MESHED * patch.coarsest_size() =>
        {
            let small = format!(
                "The surface{of_body} that strikes the floor touches it over a patch only about {:.3} mm wide, and the elements there are about \
{:.3} mm: the floor force and the stress at the contact are not reliable. ",
                2e3 * patch.half_width,
                1e3 * seen.size
            );
            let finer = format!("add a mesh of about {:.3} mm around the contact {REFINE_CONTACT}", 1e3 * patch.wanted_size());
            Some(match refinement.and_then(|r| r.unresolved) {
                Some(Unresolved::Length) => format!(
                    "{small}A line of contact this long needs too many smaller ones, however short the run: drop a shorter piece of the part, with its \
share of the mass, or {finer} and compare"
                ),
                why => {
                    let shorter = why.and_then(|w| if let Unresolved::Duration(share) = w { Some(share * seen.duration_s) } else { None });
                    format!("{small}{}", seen.advice(shorter, &finer))
                }
            })
        }
        Strike::Edge(patch) if patch.half_width > 0.0 => Some(format!(
            "A sharp edge{of_body} strikes the floor first: the plastic strain there gathers in the few elements along it and changes with the mesh \
size; model the edge with its real radius for a value that settles"
        )),
        Strike::Edge(_) => Some(format!(
            "A sharp edge{of_body} strikes the floor first. A sharp edge touches a rigid floor along a line of no width, so the stress there has \
no finite limit and keeps rising as the mesh is refined, and the floor force changes slowly with it; model the edge with its real radius for \
values that settle"
        )),
        Strike::Freeform(_) if seen.size > MESHED * drop_contact::POINT_RESOLVED * drop_contact::POINT_SIZE * seen.half_width => {
            let wide = if seen.half_width > 0.5 * seen.size {
                format!("It touched over about {:.3} mm", 2e3 * seen.half_width)
            } else {
                "It touched through hardly more than one mesh node".into()
            };
            Some(format!(
                "The curved surface{of_body} that strikes the floor is not a sphere, cylinder or torus, so the mesh there was not refined for it. \
{wide}, and the elements there are about {:.3} mm: the floor force and the stress at the contact may depend on the mesh. Add a mesh of about \
{:.3} mm around the contact {REFINE_CONTACT} and compare",
                1e3 * seen.size,
                1e3 * (drop_contact::POINT_SIZE * seen.half_width).max(seen.size / 4.0)
            ))
        }
        _ => None,
    }
}

/// The warning when a curved surface whose shape the study does not carry touched the floor over a patch of
/// this `half_width` (m) with too few of the flat facets, `across` wide, that stand for it. The mesh follows
/// them, so a finer one settles on the values of a body with facets.
fn facet_warning(of_body: &str, across: Option<f64>, half_width: f64) -> Option<String> {
    let across = across.filter(|a| *a > FACETS_ACROSS * half_width)?;
    let wanted = 0.8 * FACETS_ACROSS * half_width;
    Some(format!(
        "The curved surface{of_body} that strikes the floor is not a sphere, cylinder or torus, so the solver knows it only as flat facets, about \
{:.3} mm across there, and it touched over about {:.3} mm. The floor force and the stress are those of the facets and their edges, however fine \
the mesh is, and may be far off. Give the part a sphere, cylinder or torus there, or solve again with a chord tolerance about {:.0} times smaller \
(`tolerance_absolute_mm` or `tolerance_relative` of `sim.solve`), which makes the facets there about {:.3} mm",
        1e3 * across,
        2e3 * half_width,
        (across / wanted).powi(2).ceil(),
        1e3 * wanted
    ))
}

/// The mean size of the elements of a body (mesh elements `range`) that have a corner within `reach` of
/// a place, at least of those nearest to it: `distance` gives how far a point is from the place.
fn element_size_at(qmesh: &fieldcraft_mesh::tet::QualityMesh, range: &Range<usize>, reach: f64, distance: impl Fn([f64; 3]) -> f64) -> Option<f64> {
    let elements = || {
        qmesh.elements.get(range.clone()).unwrap_or_default().iter().filter_map(|c| {
            let corner = |k: usize| qmesh.points.get(*c.get(k)? as usize).copied();
            Some([corner(0)?, corner(1)?, corner(2)?, corner(3)?])
        })
    };
    let far = |c: &[[f64; 3]; 4]| c.iter().map(|p| distance(*p)).fold(f64::INFINITY, f64::min);
    let nearest = elements().map(|c| far(&c)).fold(f64::INFINITY, f64::min);
    let within = reach.max(nearest * (1.0 + 1e-9));
    let (volume, count) = elements().filter(|c| far(c) <= within).fold((0.0, 0usize), |(v, n), c| (v + tet_volume(&c), n + 1));
    (count > 0).then(|| (volume / count as f64 / ELEMENT_VOLUME).cbrt())
}

fn tet_volume([p, q, r, s]: &[[f64; 3]; 4]) -> f64 {
    let edge = |a: &[f64; 3]| -> [f64; 3] { std::array::from_fn(|k| a[k] - p[k]) };
    let ([a, b, c], [d, e, f], [g, h, i]) = (edge(q), edge(r), edge(s));
    (a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)).abs() / 6.0
}

/// The mesh nodes of a body (mesh nodes `range`) that touched the floor in the `first_blow` and are
/// nearer to `strike` than to its other `places`.
fn touched_nearest(
    qmesh: &fieldcraft_mesh::tet::QualityMesh,
    range: Option<&Range<usize>>,
    first_blow: &[bool],
    strike: &Strike,
    places: &[Landing],
) -> Vec<[f64; 3]> {
    let touched = range.into_iter().flat_map(|r| r.clone()).filter(|i| first_blow.get(*i).copied().unwrap_or(false));
    let points = touched.filter_map(|i| qmesh.points.get(i).copied());
    points.filter(|p| places.iter().all(|(other, _)| strike.distance(*p) <= other.distance(*p))).collect()
}

/// The smaller half width of an even patch with the points `touched`, seen along `n`: twice the least
/// spread of its points about their middle, which is right for an ellipse.
fn least_half_width(touched: &[[f64; 3]], n: [f64; 3]) -> f64 {
    let count = touched.len().max(1) as f64;
    let middle: [f64; 3] = std::array::from_fn(|k| touched.iter().map(|p| p[k]).sum::<f64>() / count);
    let e1 = if n[0].abs() < 0.6 { [0.0, n[2], -n[1]] } else { [-n[2], 0.0, n[0]] };
    let e1 = e1.map(|c| c / vec3_norm(e1));
    let e2 = [n[1] * e1[2] - n[2] * e1[1], n[2] * e1[0] - n[0] * e1[2], n[0] * e1[1] - n[1] * e1[0]];
    let (mut xx, mut xy, mut yy) = (0.0, 0.0, 0.0);
    for p in touched {
        let along = |e: [f64; 3]| (0..3).map(|k| (p[k] - middle[k]) * e[k]).sum::<f64>();
        let (x, y) = (along(e1), along(e2));
        (xx, xy, yy) = (xx + x * x / count, xy + x * y / count, yy + y * y / count);
    }
    let least = 0.5 * (xx + yy) - (0.25 * (xx - yy).powi(2) + xy * xy).sqrt();
    2.0 * least.max(0.0).sqrt()
}

/// The mean size of the elements that lie on `flat`, one of the landings of the body with the mesh
/// elements `range`: the side of a tetrahedron of a good mesh with their mean volume.
fn element_size_on(qmesh: &fieldcraft_mesh::tet::QualityMesh, range: &Range<usize>, flat: &Flat) -> Option<f64> {
    let point = |i: u32| qmesh.points.get(i as usize).copied();
    let tolerance = floor_tolerance(&qmesh.points);
    let (mut volume, mut count) = (0.0, 0usize);
    for face in qmesh.boundary.iter().filter(|f| range.contains(&(f.tet as usize))) {
        let Some(corners) = qmesh.elements.get(face.tet as usize).and_then(|c| c.get(..4)) else { continue };
        let on = |(k, i): (usize, &u32)| k == usize::from(face.opposite) || point(*i).is_some_and(|p| flat.distance(p) <= tolerance);
        if !corners.iter().enumerate().all(on) {
            continue;
        }
        if let [Some(p), Some(q), Some(r), Some(s)] = [corners[0], corners[1], corners[2], corners[3]].map(point) {
            volume += tet_volume(&[p, q, r, s]);
            count += 1;
        }
    }
    (count > 0).then(|| (volume / count as f64 / ELEMENT_VOLUME).cbrt())
}

/// What a flat landing gives by the theory of plane waves, for its warning.
struct PlaneWave {
    /// The floor force `ρ c_L v A` (N), less what the echo of a thin wall takes off it within the
    /// averaging window, and the force the run gave.
    force_n: f64,
    given_n: f64,
}

/// The warning when a body (`of_body` names it) lands flat on a wall or a small pad that elements of
/// size `h` do not resolve. A wave through fewer than [`wall_elements`] is smeared over a time as
/// long as the wall stays on the floor, so its force reads low.
fn flat_warning(of_body: &str, flat: &Flat, quadratic: bool, wave: Option<PlaneWave>, shorten: Option<f64>, seen: Seen) -> Option<String> {
    let h = seen.size;
    let needed = wall_elements(quadratic);
    let (wall, width) = (flat.wall(), flat.width);
    let thin = wall < ENOUGH_ELEMENTS * needed * h;
    let small = width < ENOUGH_ELEMENTS * PAD_ELEMENTS * h;
    if !thin && !small {
        return None;
    }
    // A face that comes down over a longer time than the wave stays in the wall gives the same force
    // however the mesh smears the wave.
    let low = flat.is_level() || wave.as_ref().is_some_and(|w| w.given_n < w.force_n);
    let what = if thin {
        format!(
            "The part{of_body} lands flat on a wall about {:.3} mm thick with only about {:.1} elements through it ({needed} are needed): the mesh \
smears the pressure wave, and the peak floor force {}",
            1e3 * wall,
            wall / h,
            if low { "reads low" } else { "may depend on the mesh" }
        )
    } else {
        format!(
            "The part{of_body} lands on a flat only about {:.3} mm wide with about {:.1} elements across it ({PAD_ELEMENTS} are needed): the floor \
force and the stress there may depend on the mesh",
            1e3 * width,
            width / h
        )
    };
    let theory = wave.filter(|w| thin && w.given_n < w.force_n).map_or(String::new(), |w| {
        format!(
            ". It lies between the {} given here and the {} of a plane wave (ρ c v A, the most an elastic plate can give), up to {:.0}% higher",
            force_label(w.given_n),
            force_label(w.force_n),
            100.0 * (w.force_n / w.given_n - 1.0)
        )
    });
    let size = (wall / needed).min(width / PAD_ELEMENTS);
    let finer = format!("use a mesh size of about {:.2} mm on that face", 1e3 * size);
    let advice = if quadratic { seen.advice(shorten, &finer) } else { format!("Switch the study to quadratic elements, or {finer}") };
    Some(format!("{what}{theory}. The peak stress is not reliable either. {advice}"))
}

/// The warning when the peak stress of a body is that of the wave from its flat landing, and the wall it
/// crosses has too few quadratic elements of `size` through it for the stress though enough for the
/// force. Two gave stresses 17 to 24% above a finite-difference solution, three 3%.
fn wave_stress_warning(of_body: &str, flat: &Flat, size: f64) -> Option<String> {
    let wall = flat.wall();
    (wall < ENOUGH_ELEMENTS * STRESS_WALL_ELEMENTS * size).then(|| {
        format!(
            "The peak stress{of_body} comes as the pressure wave of the landing crosses a wall about {:.3} mm thick with only about {:.1} elements \
through it: enough for the floor force, but the stress may read up to about a quarter high. Use a mesh of about {:.2} mm on that face for the stress",
            1e3 * wall,
            wall / size,
            1e3 * wall / STRESS_WALL_ELEMENTS
        )
    })
}

/// The warning when a flat face lands almost but not quite level, and the floor force falls more than
/// [`TILT_LOSS_WARN`] short of the `level` one of a plane wave (N): a part that lands level all at
/// once may give many times the force of one that is off by a hair. It touches all over within `sweep`
/// averaging windows. A force that sets in evenly over that time loses half of `sweep` at most, so a
/// quicker one has no part in a shortfall: a block falls short of a plane wave when level, too.
fn tilt_warning(of_body: &str, flat: &Flat, given_n: f64, level: Option<f64>, sweep: f64) -> Option<String> {
    if flat.is_level() || sweep <= 2.0 * TILT_LOSS_WARN || level.is_some_and(|l| given_n >= (1.0 - TILT_LOSS_WARN) * l) {
        return None;
    }
    let degrees = flat.tilt.to_degrees();
    let digits = (2.0 - degrees.log10().floor()).clamp(0.0, 9.0) as usize;
    let much = level.map_or_else(
        || "exactly level it may be many times higher".into(),
        |l| format!("{} here, and up to {} (a plane wave, ρ c v A) if it lands exactly level", force_label(given_n), force_label(l)),
    );
    Some(format!(
        "The flat face{of_body} that strikes the floor is {degrees:.digits$}° off level, so one side touches first and the contact runs across it. \
The floor force depends strongly on so small an angle, and on the mesh: {much}. Make the face level with the floor, or compare a few angles"
    ))
}

/// The warning when a line of contact is so far off level that its floor force falls clearly short of a
/// level one: one end is higher by more than the depth the blow would press it in. A stiff rod on an
/// even row of springs then loses 4%, and half at five times that; a steel roller solved at 5.4 times
/// lost 46%.
fn line_tilt_warning(of_body: &str, patch: &Patch, n: [f64; 3]) -> Option<String> {
    (patch.is_line() && patch.off_level > 1.0).then(|| {
        let line: [f64; 3] = std::array::from_fn(|k| patch.to[k] - patch.from[k]);
        let rise = (0..3).map(|k| line[k] * n[k]).sum::<f64>().abs();
        let degrees = (rise / vec3_norm(line)).clamp(0.0, 1.0).asin().to_degrees();
        let digits = (2.0 - degrees.log10().floor()).clamp(0.0, 9.0) as usize;
        format!(
            "The rounded side{of_body} that strikes the floor is {degrees:.digits$}° off level along its length, so one end touches first. The floor \
force depends strongly on so small an angle, and exactly level it may be up to about twice as high. Make the side level with the floor, or compare a \
few angles"
        )
    })
}

/// A force with at least three digits.
fn force_label(n: f64) -> String {
    let (value, unit) = if n >= 1e3 { (1e-3 * n, "kN") } else { (n, "N") };
    let digits = if value >= 100.0 {
        0
    } else if value >= 10.0 {
        1
    } else {
        2
    };
    format!("{value:.digits$} {unit}")
}

/// The warning when the peak floor force or the peak stress of `bodies` comes from a place the mesh
/// was not made for, at `time_s` after the part first touched the floor: `share` of the force.
fn elsewhere_warning(share: f64, bodies: &[String], after_s: f64) -> Option<String> {
    let force = share > ELSEWHERE_WARN;
    if !force && bodies.is_empty() {
        return None;
    }
    let stress = if bodies.is_empty() { String::new() } else { format!("the peak stress{}", bodies.join(" and")) };
    let what = match (force, bodies.is_empty()) {
        (true, true) => "The peak floor force comes".to_owned(),
        (true, false) => format!("The peak floor force and {stress} come"),
        _ => format!("{}{} comes", stress.get(..1).unwrap_or_default().to_uppercase(), stress.get(1..).unwrap_or_default()),
    };
    Some(format!(
        "{what} from outside the place that struck first, {:.1} µs after it: the part struck again there, or its contact spread. Only the places \
that strike first get a finer mesh, so these values may depend on the mesh; add a finer mesh on the face that strikes there (+ Refine Face in the \
Mesh section) and compare, or drop the part on that face in a study of its own",
        1e6 * after_s
    ))
}

/// How the part left the floor, and what the model's floor took from it. Nodes stop dead on the
/// rigid floor and lose their kinetic energy; that is a loss of the model, not of the part, and
/// shrinks with the elements at the contact.
fn rebound_note(run: &DropRun, speed: Option<f64>) -> Option<String> {
    let energy = 0.5 * run.total_mass * run.contact.observed_impact_speed_m_s?.powi(2);
    if !(energy > 0.0 && run.contact.detected) {
        return None;
    }
    let taken = (-run.energy.constraint - run.energy.friction).max(0.0) / energy;
    let left = run
        .rebound_m_s
        .zip(speed)
        .filter(|(out, v)| *v > 0.0 && *out > 0.0 && !run.ended_in_contact && run.completed)
        .map(|(out, v)| format!("The part left the floor at {out:.3} m/s, {:.2} of the {v:.3} m/s it came with. ", out / v));
    let friction =
        if run.energy.friction > 1e-3 * energy { format!(", and friction {:.1}%", 100.0 * run.energy.friction / energy) } else { String::new() };
    let doubt = if taken > FLOOR_LOSS_WARN { ", so the rebound reads low" } else { "" };
    Some(format!(
        "{}The model's rigid floor took {:.1}% of the energy of the impact by stopping mesh nodes, which shrinks with a finer mesh{doubt}{friction}",
        left.unwrap_or_default(),
        100.0 * taken
    ))
}

/// What a long run's shortcut did.
fn added_mass_note(added: AddedMass) -> String {
    format!(
        "To finish sooner, the {} smallest elements were made heavier, which added {:.2}% to the mass of the model and lets the whole mesh take longer \
time steps",
        added.elements,
        100.0 * added.share
    )
}

/// The warning when the elements around the peak stress of some bodies disagree about it: `doubtful`
/// has each body's name in a warning and by how much.
fn stress_spread_warning(doubtful: &[(String, f64)], quadratic: bool) -> Option<String> {
    let (_, worst) = doubtful.iter().max_by(|a, b| a.1.total_cmp(&b.1))?;
    let names: Vec<&str> = doubtful.iter().map(|(name, _)| name.as_str()).collect();
    Some(format!(
        "The mesh does not resolve the peak stress{} well: the elements that meet there differ from it by up to {:.0}%; {}",
        names.join(" and"),
        100.0 * worst,
        if quadratic {
            "refine the mesh there and compare the results"
        } else {
            "linear elements hold one stress value each, so switch the study to quadratic elements, or refine the mesh and compare the results"
        }
    ))
}

/// The remark when the mean stress of a body of `material` over an eighth of the averaging window
/// (`spike`, Pa) exceeds its reported `peak` (Pa), and whether it questions a result. Every flat landing
/// has such a spike: a wave front is shorter than any window that belongs to the part. It questions
/// the result only when it alone passes the yield strength.
fn spike_remark(of_body: &str, window_s: f64, (spike, peak): (f64, f64), material: &WireMaterial) -> Option<(bool, String)> {
    if spike.is_nan() || spike <= (1.0 + SPIKE_WARN) * peak {
        return None;
    }
    let above = material.yield_pa.is_some_and(|y| peak <= y && y < spike);
    let said = format!(
        "The stress{of_body} is averaged over {:.2} µs, a time set by the part's size and sound speed: {:.0} MPa. Averaged over an eighth of that, \
as a wave front passes, it reached about {:.0} MPa{}, and single instants may go higher; such short spikes depend on the mesh and on how squarely \
the part lands",
        window_s * 1e6,
        peak * 1e-6,
        spike * 1e-6,
        if above { ", which is above the yield strength" } else { "" }
    );
    Some((above, said))
}

/// The warning when the bodies of an assembly are too different in size or sound speed for one
/// averaging window: `windows` (s) and `ids` per body.
fn window_warning(windows: &[f64], ids: &[String]) -> Option<String> {
    let shortest = windows.iter().copied().fold(f64::INFINITY, f64::min);
    let longer: Vec<String> =
        windows.iter().zip(ids).filter(|(w, _)| **w > WINDOWS_DIFFER * shortest).map(|(w, id)| format!("'{id}' ({:.1} µs)", w * 1e6)).collect();
    (!longer.is_empty()).then(|| {
        format!(
            "The stress and floor force are averaged over {:.1} µs, the time set by the smallest or stiffest body. The time that suits {} is \
longer, so the peaks there read high and depend more on the mesh; drop bodies this different in studies of their own",
            shortest * 1e6,
            longer.join(", ")
        )
    })
}

/// The warning when the part was still on the floor as the run ended.
fn still_in_contact_warning(run: &DropRun) -> Option<String> {
    (run.completed && run.ended_in_contact).then(|| {
        "The part was still pressing on the floor when the simulated time ended: the peak stress and floor force may come later; lengthen the \
duration until the part has rebounded"
            .into()
    })
}

/// The warning when some bodies had not swung back from the blow as the run ended, or their stress
/// peaked in its last averaging window or was still nearly as high there: a higher one may follow.
fn late_peak_warning(run: &DropRun, name: impl Fn(usize) -> String) -> Option<String> {
    let late = |b: &usize| {
        let (Some(peak), Some(last)) = (run.body_peak.get(*b), run.body_last.get(*b)) else { return false };
        let struck = run.body_contacted.get(*b) == Some(&true) && peak.von_mises > 0.0;
        let bends = run.swing.turned_at(*b).is_some_and(|t| t > run.time);
        struck && (bends || peak.at >= run.time - run.window_s || *last >= STILL_HIGH * peak.von_mises)
    };
    let bodies: Vec<String> = (0..run.body_peak.len()).filter(late).map(name).collect();
    (run.completed && !run.ended_in_contact && !bodies.is_empty()).then(|| {
        let of = bodies.join(" and");
        let back = (0..run.body_peak.len()).filter_map(|b| run.swing.turned_at(b)).fold(0.0, f64::max);
        let least = if back > run.time { format!(" to at least {} ms and", no_longer_ms(1.01 * back)) } else { String::new() };
        format!(
            "The highest stress{of} may come later than the simulated time: as it ended, the part{of} had not swung back from the blow yet, or its stress was \
at or near its highest; lengthen the duration{least} until the part has swung back"
        )
    })
}

/// The warning when bodies that have struck the floor still come down as the run ends, though the
/// floor carries nothing: a tilted part between the blow of one end and the blow of the other.
fn next_blow_warning(run: &DropRun, name: impl Fn(usize) -> String) -> Option<String> {
    let speed = run.contact.observed_impact_speed_m_s?;
    let falls = |b: usize| run.body_contacted.get(b) == Some(&true) && run.leaving_m_s.get(b).is_some_and(|v| *v < -NEXT_BLOW_SPEED * speed);
    let falling: Vec<String> = (0..run.leaving_m_s.len()).filter(|&b| falls(b)).map(&name).collect();
    let fastest = run.leaving_m_s.iter().copied().fold(0.0, f64::min);
    (run.completed && !run.ended_in_contact && !falling.is_empty()).then(|| {
        format!(
            "The centre{} was still moving toward the floor at {:.3} m/s when the simulated time ended: another blow follows, and it may be harder than \
the ones counted here; lengthen the duration until the part has rebounded",
            falling.join(" and"),
            -fastest
        )
    })
}

/// The warning for a peak stress at a sharp inner corner of the part, such as that between a wall and
/// its foot; `plastic` when the material of the body (`of_body` names it) can yield.
fn inner_corner_warning(of_body: &str, plastic: bool) -> String {
    let consequence = if plastic {
        "the plastic strain there gathers in the elements at the corner and changes with the mesh size"
    } else {
        "it has no finite limit there and keeps rising as the mesh is refined"
    };
    format!(
        "The peak stress{of_body} is at a sharp inner corner: {consequence}, so it is not a reliable value; model the corner with its real fillet"
    )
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

/// The largest mean of a value over any window of a fixed length, from its mean over every step.
///
/// The value is taken as constant over each step, so its integral is linear between samples and the
/// largest mean is over a window that starts or ends at a sample; both are tried. The blow with
/// which the floor stops the first nodes lasts one step and carries a good part of the force's mean:
/// a window that moved by whole steps would lose it by chance. Only the samples of one window are
/// kept.
struct WindowedPeakTracker {
    window: f64,
    /// Time, and the integrals of the value and of a part of it up to it.
    samples: VecDeque<(f64, f64, f64)>,
    raw: f64,
    best: f64,
    /// The part's share of the largest mean, and the end of its window.
    share: f64,
    at: f64,
}

impl WindowedPeakTracker {
    fn new(window: f64) -> Self {
        Self { window, samples: VecDeque::new(), raw: 0.0, best: 0.0, share: 0.0, at: 0.0 }
    }

    /// Takes in the mean `value` over the step that ends at `time`, and the `part` of it to follow.
    fn push(&mut self, time: f64, value: f64, part: f64) {
        let finite = |v: f64| if v.is_finite() { v } else { 0.0 };
        let (v, p) = (finite(value), finite(part));
        self.raw = self.raw.max(v);
        let Some(&(last, sum, parts)) = self.samples.back() else {
            self.samples.push_back((time, 0.0, 0.0));
            return;
        };
        if !(time > last && self.window.is_finite() && self.window > 0.0) {
            return;
        }
        self.samples.push_back((time, sum + v * (time - last), parts + p * (time - last)));
        // Windows that start at a sample and end within this step.
        while let Some(&(start, before, parts_before)) = self.samples.front()
            && start + self.window <= time
        {
            if start + self.window >= last {
                let into = start + self.window - last;
                self.take(sum + v * into - before, parts + p * into - parts_before, start + self.window);
            }
            match self.samples.get(1) {
                Some(&(next, ..)) if next + self.window <= time => self.samples.pop_front(),
                _ => break,
            };
        }
        // The window that ends with this step.
        if let (Some(&(start, before, parts_before)), Some(&(next, after, parts_after))) = (self.samples.front(), self.samples.get(1))
            && start + self.window <= time
        {
            let into = (time - self.window - start) / (next - start);
            let from = |a: f64, b: f64| a + into * (b - a);
            self.take(sum + v * (time - last) - from(before, after), parts + p * (time - last) - from(parts_before, parts_after), time);
        }
    }

    /// Compares the integral over a window that ends at `at` with the best.
    fn take(&mut self, integral: f64, part: f64, at: f64) {
        if integral / self.window > self.best {
            (self.best, self.share, self.at) = (integral / self.window, part / integral, at);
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
    /// The floor force may stop for this long within one impact: as its first wave passes, a part
    /// can leave the floor for a few increments.
    pause: f64,
    detected: bool,
    in_contact: bool,
    /// When the floor first carried force.
    first: f64,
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
            if !self.detected {
                self.first = time;
            }
            self.detected = true;
            if !self.in_contact {
                self.in_contact = true;
                self.episode_start = time;
            }
            self.episode_end = time;
        } else if self.in_contact && time - self.episode_end > self.pause {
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

/// Says when [`PROGRESS_EVERY`] has passed. A count of increments would not do: one of a large mesh
/// takes a thousand times as long as one of a small one.
#[derive(Default)]
struct Pulse(Option<time::Instant>);

impl Pulse {
    fn due(&mut self, now: time::Instant) -> bool {
        let due = self.0.is_none_or(|last| now.duration_since(last) >= PROGRESS_EVERY);
        if due {
            self.0 = Some(now);
        }
        due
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

/// The rigid floor of a run.
struct Floor {
    point: [f64; 3],
    normal: [f64; 3],
    friction: f64,
}

impl Floor {
    /// Keeps every node above the floor over an increment of length `dt`: a node that would end it
    /// below lands on the plane instead (the kinematic wall of `fieldcraft_explicit`, for a node
    /// free in every direction), with Coulomb friction from the same impulse. Marks the nodes touched.
    fn stop(&self, xyz: &[[f64; 3]], u: &[f64], v: &mut [f64], dt: f64, touched: &mut impl FnMut(usize)) {
        if dt <= 0.0 {
            return;
        }
        let n = self.normal;
        let nodes = xyz.iter().zip(u.as_chunks::<NODE_DOFS>().0).zip(v.as_chunks_mut::<NODE_DOFS>().0);
        for (node, ((x, u), v)) in nodes.enumerate() {
            let gap: f64 = (0..3).map(|k| (x[k] + u[k] - self.point[k]) * n[k]).sum();
            let normal: f64 = (0..3).map(|k| v[k] * n[k]).sum();
            if gap + dt * normal >= 0.0 {
                continue;
            }
            let landing = -gap / dt;
            let impulse = landing - normal;
            let slip: [f64; 3] = std::array::from_fn(|k| v[k] - normal * n[k]);
            let speed = vec3_norm(slip);
            let keep = if self.friction == 0.0 || speed == 0.0 { 1.0 } else { (1.0 - self.friction * impulse / speed).max(0.0) };
            *v = std::array::from_fn(|k| landing * n[k] + keep * slip[k]);
            touched(node);
        }
    }
}

/// The nodes of a mesh that lie outside the places it was made to land on, as they touch the floor.
struct Elsewhere {
    expected: Vec<bool>,
    points: Vec<[f64; 3]>,
    /// The longest edge of the elements at each node.
    size: Vec<f64>,
    /// Those that have touched, and when last (s).
    touched: BTreeMap<u32, f64>,
    seen: Vec<StressPeak>,
    /// When the peak stress of each body last rose, if beside one of them (s).
    peak_beside: Vec<Option<f64>>,
}

impl Elsewhere {
    fn new(qmesh: &fieldcraft_mesh::tet::QualityMesh, bodies: &[Range<usize>], landings: &[Vec<Landing>]) -> Self {
        let points = qmesh.points.clone();
        let mut size = vec![0.0f64; points.len()];
        for c in &qmesh.elements {
            let corners: Vec<[f64; 3]> = c.iter().take(4).filter_map(|&i| points.get(i as usize).copied()).collect();
            let edges = corners.iter().enumerate().flat_map(|(k, a)| corners.iter().skip(k + 1).map(move |b| (a, b)));
            let longest = edges.map(|(a, b)| vec3_norm(std::array::from_fn(|k| a[k] - b[k]))).fold(0.0, f64::max);
            for &i in c {
                if let Some(s) = size.get_mut(i as usize) {
                    *s = s.max(longest);
                }
            }
        }
        let expected = points.iter().zip(&size).enumerate().map(|(i, (p, size))| {
            let places = bodies.iter().position(|r| r.contains(&i)).and_then(|b| landings.get(b));
            places.is_none_or(|places| places.is_empty() || places.iter().any(|(strike, _)| strike.covers(*p, *size)))
        });
        let expected = expected.collect();
        Self {
            expected,
            points,
            size,
            touched: BTreeMap::new(),
            seen: vec![StressPeak::default(); bodies.len()],
            peak_beside: vec![None; bodies.len()],
        }
    }

    fn touch(&mut self, node: usize, t: f64) {
        if !self.expected.get(node).copied().unwrap_or(true) {
            self.touched.insert(node as u32, t);
        }
    }

    /// Notes where the peaks that rose by the time `t` are: beside such a node that touched the floor
    /// in the averaging window or the one before.
    fn follow(&mut self, peaks: &[StressPeak], t: f64, window: f64) {
        for ((peak, seen), beside) in peaks.iter().zip(&mut self.seen).zip(&mut self.peak_beside) {
            if peak == seen {
                continue;
            }
            *seen = *peak;
            let near = |i: u32| {
                let (at, p) = (self.points.get(peak.node)?, self.points.get(i as usize)?);
                let size = self.size.get(peak.node)?.max(*self.size.get(i as usize)?);
                Some(vec3_norm(std::array::from_fn(|k| at[k] - p[k])) <= PEAK_NEAR_CONTACT_SIZES * size)
            };
            *beside = self.touched.iter().any(|(i, last)| t - last <= 2.0 * window && near(*i).unwrap_or(false)).then_some(t);
        }
    }
}

/// `v_out = v_in + dt M⁻¹ (f_ext − f_int)`.
fn accelerate(external: &[f64], forces: &Forces, mass: &[f64], v_in: &[f64], dt: f64, v_out: &mut [f64]) {
    let nodes = v_out.as_chunks_mut::<NODE_DOFS>().0.iter_mut().zip(v_in.as_chunks::<NODE_DOFS>().0).zip(mass);
    let internal = forces.stress.as_chunks::<NODE_DOFS>().0.iter().zip(forces.viscous.as_chunks::<NODE_DOFS>().0);
    for ((((out, v), m), e), (s, q)) in nodes.zip(external.as_chunks::<NODE_DOFS>().0).zip(internal) {
        *out = std::array::from_fn(|k| v[k] + dt * ((e[k] - (s[k] + q[k])) / m));
    }
}

/// Total linear momentum `Σ m_i v_i`.
fn total_momentum(v: &[f64], mass: &[f64]) -> [f64; 3] {
    let mut s = [0.0; 3];
    for (c, m) in v.as_chunks::<NODE_DOFS>().0.iter().zip(mass) {
        for (s, c) in s.iter_mut().zip(c) {
            *s += m * c;
        }
    }
    s
}

/// Result of the explicit drop integration.
struct DropRun {
    dof_count: usize,
    frames: Vec<DropFrame>,
    peak_frame: Option<DropFrame>,
    window_s: f64,
    initial_increment: f64,
    min_dt_s: f64,
    increments: u64,
    time: f64,
    completed: bool,
    total_mass: f64,
    /// What a long run's smallest elements were made heavier by.
    added_mass: Option<AddedMass>,
    energy: Energies,
    initial_kinetic: f64,
    peak_contact_force_n: f64,
    peak_displacement_m: f64,
    contact: ContactTracker,
    /// The floor carried force in the last averaging window.
    ended_in_contact: bool,
    /// The speed away from the floor (m/s) of the centre of mass as the part last left it, when
    /// only gravity acted since.
    rebound_m_s: Option<f64>,
    /// How fast the centre of mass of each body moves away from the floor at the end (m/s).
    leaving_m_s: Vec<f64>,
    /// The share of the peak floor force that came from places the mesh was not made for, and when
    /// its window ended (s).
    elsewhere_share: f64,
    peak_force_at: f64,
    /// When the peak stress of each body last rose beside such a place, if its peak is there (s).
    body_peak_elsewhere: Vec<Option<f64>>,
    body_contacted: Vec<bool>,
    body_peak: Vec<StressPeak>,
    /// Highest stress of each body over the last window of the run (Pa).
    body_last: Vec<f64>,
    /// How the bodies bend after the blow.
    swing: Swing,
    /// The nodes that touched the floor in the first blow.
    first_blow: Vec<bool>,
    /// Highest stress of each body over an eighth of the window (Pa).
    body_momentary: Vec<f64>,
    body_peak_disp: Vec<f64>,
    warnings: Vec<(Doubt, String)>,
}

/// The averaging window of the stress and floor force that suits each body: `3 V / (A c_L)`
/// ([`crate::drop_window`]). The shortest is used for all.
fn averaging_windows(qmesh: &fieldcraft_mesh::tet::QualityMesh, layout: &crate::assembly::BodyLayout) -> Vec<f64> {
    let point = |i: u32| qmesh.points.get(i as usize).copied();
    let bodies = layout.elem_ranges.len();
    let (mut volume, mut area) = (vec![0.0; bodies], vec![0.0; bodies]);
    let minus = |a: [f64; 3], b: [f64; 3]| -> [f64; 3] { std::array::from_fn(|k| a[k] - b[k]) };
    let cross = |a: [f64; 3], b: [f64; 3]| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    for (b, range) in layout.elem_ranges.iter().enumerate() {
        for c in qmesh.elements.get(range.clone()).unwrap_or_default() {
            if let [p, q, r, s, ..] = *c.as_slice()
                && let (Some(p), Some(q), Some(r), Some(s)) = (point(p), point(q), point(r), point(s))
                && let Some(v) = volume.get_mut(b)
            {
                let n = cross(minus(q, p), minus(r, p));
                let s = minus(s, p);
                *v += (n[0] * s[0] + n[1] * s[1] + n[2] * s[2]).abs() / 6.0;
            }
        }
    }
    for face in &qmesh.boundary {
        let e = face.tet as usize;
        let corners: Vec<[f64; 3]> = qmesh
            .elements
            .get(e)
            .into_iter()
            .flat_map(|c| c.iter().take(4).enumerate().filter(|(k, _)| *k != usize::from(face.opposite)).filter_map(|(_, &n)| point(n)))
            .collect();
        if let [p, q, r] = *corners.as_slice()
            && let Some(a) = layout.elem_ranges.iter().position(|r| r.contains(&e)).and_then(|b| area.get_mut(b))
        {
            *a += 0.5 * vec3_norm(cross(minus(q, p), minus(r, p)));
        }
    }
    let window = |((v, a), m): ((&f64, &f64), &WireMaterial)| dilatational_wave_speed(m).map_or(f64::NAN, |c| 3.0 * v / a / c);
    volume.iter().zip(&area).zip(&layout.materials).map(window).collect()
}

/// The size of a drop test's run.
#[derive(Debug, Clone, Copy)]
struct RunSize {
    elements: usize,
    /// Expected increments, and how many of them come after the part has reached the floor (until
    /// then its elements need no evaluation).
    increments: f64,
    loaded: f64,
    duration_s: f64,
    quadratic: bool,
}

/// The increments a run may take, or why it is refused: too many of them, or too many element
/// updates. The increment shrinks a little as waves pass, so a run may take a tenth more updates than
/// expected of it at the most.
fn allowed_increments(run: RunSize, max_increments: u64) -> Result<u64, WorkerError> {
    let falling = run.increments - run.loaded;
    let updates = run.elements as f64 * run.loaded;
    // The share of the duration both caps allow, with 1% to spare, so that following the advice is enough.
    let share = 0.99 * (max_increments as f64).min(falling + MAX_ELEMENT_UPDATES / run.elements.max(1) as f64) / run.increments;
    let refuse = |message: String| {
        WorkerError::Solver(fieldcraft_solver::Error::Limit(format!(
            "the drop test {message}; shorten the simulated duration from {:.3} ms to below about {} ms, or use a larger element size (one small \
element sets the time increment of the whole mesh){}",
            1e3 * run.duration_s,
            no_longer_ms(run.duration_s * share),
            if run.quadratic { "; linear elements take about a third of the time, on a mesh fine enough for them" } else { "" }
        )))
    };
    if run.increments.is_nan() || run.increments > max_increments as f64 {
        return Err(refuse(format!("needs about {:.1e} time increments, more than its cap of {max_increments}", run.increments)));
    }
    if updates > MAX_ELEMENT_UPDATES {
        return Err(refuse(format!(
            "would run for hours: about {:.0} time increments of {} elements, {updates:.1e} element updates against its cap of {MAX_ELEMENT_UPDATES:.0e}",
            run.loaded, run.elements
        )));
    }
    Ok(max_increments.min((falling + 1.1 * MAX_ELEMENT_UPDATES / run.elements.max(1) as f64) as u64))
}

/// Refuses a run whose elements, averaging window and frames would need more than
/// [`MAX_DROP_MEMORY`].
fn check_memory(qmesh: &fieldcraft_mesh::tet::QualityMesh, frames: u32) -> Result<(), WorkerError> {
    let samples = if qmesh.kind == fieldcraft_model::ElementKind::Tet10 { 4 } else { 1 };
    let need = qmesh.elements.len() as f64 * (drop_elements::element_bytes(samples) + drop_window::element_bytes(samples)) as f64
        + qmesh.points.len() as f64 * drop_window::node_bytes(frames as usize) as f64;
    if need <= MAX_DROP_MEMORY {
        return Ok(());
    }
    Err(WorkerError::Solver(fieldcraft_solver::Error::Limit(format!(
        "the drop test would need about {:.1} GB of memory for {} elements and {frames} frames, more than its cap of {:.0} GB; use a larger element \
size or fewer frames",
        need * 1e-9,
        qmesh.elements.len(),
        MAX_DROP_MEMORY * 1e-9
    ))))
}

/// The elements of the job's mesh with the loads on their nodes: quadratic ones here, linear ones
/// from FieldCraft. Those of a long run may be heavier than their material ([`LONG_RUN_UPDATES`]).
fn elements_and_loads(
    s: &DropSettings,
    model: &fieldcraft_model::Model,
    qmesh: &fieldcraft_mesh::tet::QualityMesh,
    layout: &crate::assembly::BodyLayout,
    limits: &ExplicitLimits,
) -> Result<(Elements, Vec<f64>, Vec<String>), WorkerError> {
    let resolved = model.resolve().map_err(|e| explicit_error(fieldcraft_explicit::Error::Model(e)))?;
    let step = model.step(DROP_STEP).ok_or_else(|| WorkerError::Internal("the drop test has no explicit step".into()))?;
    let Procedure::ExplicitDynamic(settings) = &step.procedure else {
        return Err(WorkerError::Internal("the drop test step is not explicit".into()));
    };
    // The increment to raise the elements to, when the run is long and that is worth doing.
    let longer_increment = |elements: &Elements| {
        let wanted = elements.element_count() as f64 * settings.end_time / (settings.dt_scale.min(MAX_DT_SCALE) * LONG_RUN_UPDATES);
        (wanted > elements.rest_increment).then(|| elements.increment_within(wanted, MAX_ADDED_MASS)).filter(|t| *t > elements.rest_increment)
    };
    if qmesh.kind != fieldcraft_model::ElementKind::Tet10 {
        let system = System::new(model, &resolved, step, settings, limits).map_err(explicit_error)?;
        let (external, warnings) = (system.external.clone(), system.warnings.clone());
        let elements = Elements::linear(system, qmesh)?;
        let Some(increment) = longer_increment(&elements) else { return Ok((elements, external, warnings)) };
        let scaling = MassScaling { target_increment: settings.dt_scale * increment, set: None };
        let heavier = ExplicitDynamic { mass_scaling: Some(scaling), ..settings.clone() };
        let system = System::new(model, &resolved, step, &heavier, limits).map_err(explicit_error)?;
        let external = system.external.clone();
        return Ok((Elements::linear(system, qmesh)?, external, warnings));
    }
    let mut bodies = Vec::with_capacity(layout.elem_ranges.len());
    for range in &layout.elem_ranges {
        let material = u32::try_from(range.start + 1).ok().and_then(|label| {
            let of_body = |s: &&fieldcraft_model::Section| resolved.sets.get(&s.set).is_some_and(|set| set.elements.binary_search(&label).is_ok());
            model.sections().values().find(of_body).and_then(|s| model.material(&s.material))
        });
        bodies.push((range.clone(), material.ok_or_else(|| WorkerError::Internal("a body without a material".into()))?));
    }
    let mut elements = Elements::quadratic(qmesh, &bodies, s.nonlinear_geometry)?;
    if let Some(increment) = longer_increment(&elements) {
        elements.add_mass(increment);
    }
    // Gravity acts on the lumped masses, so that a falling body carries no stress; the other loads
    // are the static ones.
    let mut others = step.clone();
    others.loads.retain(|name| !matches!(model.load(name), Some(Load::Gravity { .. })));
    let mesh = fieldcraft_solver::system::Mesh::new(model, &resolved, limits.max_dofs)?;
    let free = vec![true; mesh.dofs()];
    let mut external = fieldcraft_solver::system::loads(model, &resolved, &mesh, &others, &free)?;
    if external.len() != NODE_DOFS * elements.mass.len() {
        return Err(WorkerError::Internal("the drop test's loads do not match its mesh".into()));
    }
    for name in &step.loads {
        if let Some(Load::Gravity { acceleration, .. }) = model.load(name) {
            for (f, m) in external.as_chunks_mut::<NODE_DOFS>().0.iter_mut().zip(&elements.mass) {
                for (f, g) in f.iter_mut().zip(acceleration) {
                    *f += m * g;
                }
            }
        }
    }
    Ok((elements, external, resolved.warnings.iter().map(ToString::to_string).collect()))
}

/// Runs the explicit central-difference drop integration in a single pass over `[0, duration_s]`,
/// tracking every floor contact, the displacement peaks of every step, and the windowed peaks of
/// the stress and floor force, with memory for one window. `landings` are the places each body was
/// meshed to land on, and `gravity` its acceleration toward the floor.
fn integrate_drop_streaming(
    s: &DropSettings,
    model: &fieldcraft_model::Model,
    qmesh: &fieldcraft_mesh::tet::QualityMesh,
    layout: &crate::assembly::BodyLayout,
    limits: &ExplicitLimits,
    (landings, gravity): (&[Vec<Landing>], f64),
) -> Result<DropRun, WorkerError> {
    check_memory(qmesh, s.frames)?;
    let (mut elements, external, warnings) = elements_and_loads(s, model, qmesh, layout, limits)?;
    let mut warnings: Vec<(Doubt, String)> = warnings.into_iter().map(|w| (Doubt::Setup, w)).collect();
    let step = model.step(DROP_STEP).ok_or_else(|| WorkerError::Internal("the drop test has no explicit step".into()))?;
    let Procedure::ExplicitDynamic(settings) = &step.procedure else {
        return Err(WorkerError::Internal("the drop test step is not explicit".into()));
    };
    let n_unit = s.unit_normal().unwrap_or([0.0, 0.0, 1.0]);
    let floor = Floor {
        point: floor_point(s, qmesh, n_unit).ok_or_else(|| WorkerError::Internal("the drop test mesh has no nodes".into()))?,
        normal: n_unit,
        friction: s.floor_friction,
    };
    let end = settings.end_time;
    // The bound on the stable increment of the quadratic elements has 0.7% to spare at worst, and the
    // element's own softening none.
    let scale = settings.dt_scale.min(MAX_DT_SCALE);
    let bulk = settings.bulk_viscosity;
    let windows = averaging_windows(qmesh, layout);
    let window = windows.iter().copied().filter(|w| w.is_finite() && *w > 0.0).reduce(f64::min);
    let window = window.ok_or_else(|| WorkerError::Internal("the drop test mesh has no volume".into()))?;
    warnings.extend(window_warning(&windows, &layout.ids).map(|w| (Doubt::Force, w)));

    let mass = elements.mass.clone();
    let n = NODE_DOFS * mass.len();
    // Until it touches the floor a body under gravity alone moves as one: its elements carry no
    // stress and need no evaluation.
    let falls_freely = !step.loads.iter().any(|name| !matches!(model.load(name), Some(Load::Gravity { .. })));
    let falling = if falls_freely { s.landing(gravity).map_or(end, |(_, time)| time) } else { 0.0 };
    let increments = end / (scale * elements.rest_increment);
    let size = RunSize {
        elements: elements.element_count(),
        increments,
        loaded: increments * (1.0 - falling / end).clamp(0.0, 1.0),
        duration_s: end,
        quadratic: qmesh.kind == fieldcraft_model::ElementKind::Tet10,
    };
    let max_increments = allowed_increments(size, settings.max_increments.min(limits.max_increments))?;
    let node_ranges: Vec<Range<usize>> = if layout.is_multi() { layout.node_ranges.clone() } else { std::iter::once(0..mass.len()).collect() };
    let mut body_contacted = vec![false; node_ranges.len()];
    let mut body_peak_disp_sq = vec![0.0f64; node_ranges.len()];
    let total_mass: f64 = mass.iter().sum();
    let mut elsewhere = Elsewhere::new(qmesh, &node_ranges, landings);
    let mut forces = Forces::zeros(n);
    let mut previous = Forces::zeros(n);
    let mut u = vec![0.0; n];
    let mut du = vec![0.0; n];
    let v0: Vec<f64> = mass.iter().flat_map(|_| s.initial_velocity()).collect();
    let kinetic = |v: &[f64]| -> f64 {
        0.5 * v.as_chunks::<NODE_DOFS>().0.iter().zip(&mass).map(|(v, m)| m * (v[0] * v[0] + v[1] * v[1] + v[2] * v[2])).sum::<f64>()
    };
    let initial_kinetic = kinetic(&v0);
    // Floor force along the normal, `Σ m (v_stopped − v_free) · n / Δt`: in all, and at the nodes of
    // places the mesh was not made for.
    let floor_force = |free: &[f64], stopped: &[f64], dt: f64, elsewhere: &Elsewhere| -> (f64, f64) {
        let nodes = free.as_chunks::<NODE_DOFS>().0.iter().zip(stopped.as_chunks::<NODE_DOFS>().0).zip(&mass);
        let push = |((f, c), m): ((&[f64; 3], &[f64; 3]), &f64)| m * (0..3).map(|k| (c[k] - f[k]) * n_unit[k]).sum::<f64>() / dt;
        let all: f64 = nodes.clone().map(push).sum();
        let part = if elsewhere.touched.is_empty() {
            0.0
        } else {
            let pushed = |i: &u32| {
                let at = NODE_DOFS * *i as usize;
                let part = |v: &[f64]| v.get(at..at + 3).map_or(0.0, |v| (0..3).map(|k| v[k] * n_unit[k]).sum::<f64>());
                mass.get(*i as usize).map_or(0.0, |m| m * (part(stopped) - part(free)) / dt)
            };
            elsewhere.touched.keys().map(pushed).sum()
        };
        (all, part)
    };
    // Work of the floor over a step from velocities `a` to `stopped`: in all, and what friction took
    // of it (a node that sticks takes nothing).
    let floor_work = |free: &[f64], a: &[f64], stopped: &[f64]| -> (f64, f64) {
        let nodes = free.as_chunks::<NODE_DOFS>().0.iter().zip(stopped.as_chunks::<NODE_DOFS>().0).zip(a.as_chunks::<NODE_DOFS>().0).zip(&mass);
        let along = |v: [f64; 3]| (0..3).map(|k| v[k] * n_unit[k]).sum::<f64>();
        let work = nodes.map(|(((f, c), a), m)| {
            let (push, way): ([f64; 3], [f64; 3]) = (std::array::from_fn(|k| c[k] - f[k]), std::array::from_fn(|k| a[k] + c[k]));
            let all = 0.5 * m * (0..3).map(|k| push[k] * way[k]).sum::<f64>();
            (all, 0.5 * m * along(push) * along(way) - all)
        });
        work.fold((0.0, 0.0), |(all, friction), w| (all + w.0, friction + w.1))
    };
    let body_of = |node: usize| node_ranges.iter().position(|r| r.contains(&node));

    let start = Motion { u: &u, du: &du, v: &v0, dt: 0.0, time: 0.0, bulk: &bulk };
    let crit = elements.forces(&start, &mut forces).map_err(explicit_error)?;
    let mut dt_half = (scale * crit).min(end);
    let initial_increment = dt_half;
    let mut min_dt_s = initial_increment;

    let mut touching = false;
    let mut first_blow = vec![false; mass.len()];
    let touch = |node: usize, blows: &mut Vec<bool>| {
        if let Some(t) = blows.get_mut(node) {
            *t = true;
        }
    };
    let mut free = vec![0.0; n];
    accelerate(&external, &forces, &mass, &v0, 0.5 * dt_half, &mut free);
    let mut v_half = free.clone();
    let mut touched = |node: usize| {
        touching = true;
        elsewhere.touch(node, 0.0);
        touch(node, &mut first_blow);
        if let Some(flag) = body_of(node).and_then(|b| body_contacted.get_mut(b)) {
            *flag = true;
        }
    };
    floor.stop(&qmesh.points, &u, &mut v_half, dt_half, &mut touched);
    let (constraint, friction) = floor_work(&free, &v0, &v_half);
    let mut energy = Energies { kinetic: initial_kinetic, constraint, friction, ..Energies::default() };

    let mut windowed_force = WindowedPeakTracker::new(window);
    let mut contact_tracker = ContactTracker { pause: window, ..ContactTracker::default() };
    let force_0 = floor_force(&free, &v_half, 0.5 * dt_half, &elsewhere).0.max(0.0);
    let blow = if force_0 > 0.0 { (dt_half, 0.5 * dt_half * force_0) } else { (0.0, 0.0) };
    let mut observer = Observer::new(&elements, node_ranges.clone(), window, blow);
    // The floor carried nothing before the run. A part that starts on it is stopped at time zero:
    // that impulse is taken over the increment before it, as every later one is.
    windowed_force.push(-window, 0.0, 0.0);
    windowed_force.push(-dt_half, 0.0, 0.0);
    windowed_force.push(0.0, 0.5 * force_0, 0.0);
    contact_tracker.record(0.0, force_0, Some(total_momentum(&v0, &mass)), total_mass, true);
    observer.request_frame(Instant { time: 0.0, u: &u, energies: energy }, &elements);
    let mut stressed = !falls_freely;

    let mut swing = Swing::new(&node_ranges);
    let mut swing_due = Schedule { interval: end / BENDS_READ, next: 0.0 };
    let mut frames_due = Schedule { interval: settings.output_interval(), next: settings.output_interval() };
    let mut t = 0.0;
    let mut increments = 0u64;
    let mut v_now = v0;
    let mut completed = true;
    let mut v_new = vec![0.0; n];
    let mut pulse = Pulse::default();
    fieldcraft_model::progress::stage("Time", Some(end), "");
    loop {
        if pulse.due(time::Instant::now()) {
            fieldcraft_model::progress::count(t);
            fieldcraft_model::progress::check().map_err(|e| explicit_error(fieldcraft_explicit::Error::Model(e)))?;
        }
        if increments >= max_increments {
            completed = false;
            warnings.push((Doubt::Run, format!("stopped at time {t:.6e} after {increments} increments (the cap); the step ends at {end:.6e}")));
            break;
        }
        for ((x, dx), v) in u.iter_mut().zip(du.iter_mut()).zip(&v_half) {
            *dx = dt_half * v;
            *x += *dx;
        }
        t += dt_half;
        increments += 1;
        stressed |= touching;
        let crit = if stressed {
            std::mem::swap(&mut forces, &mut previous);
            let motion = Motion { u: &u, du: &du, v: &v_half, dt: dt_half, time: t, bulk: &bulk };
            elements.forces(&motion, &mut forces).map_err(explicit_error)?
        } else {
            elements.rest_increment
        };
        let remaining = end - t;
        let last = remaining <= SAME_TIME * end || increments >= max_increments;
        record_stable_increment(&mut min_dt_s, dt_half, last);
        let dt_next = if last { 0.0 } else { (scale * crit).min(remaining) };
        let dt_n = 0.5 * (dt_half + dt_next);
        accelerate(&external, &forces, &mass, &v_half, dt_n, &mut free);
        v_new.clone_from(&free);
        let first = contact_tracker.episode_count == 0;
        let mut touched = |node: usize| {
            touching = true;
            elsewhere.touch(node, t);
            if first {
                touch(node, &mut first_blow);
            }
            if let Some(flag) = body_of(node).and_then(|b| body_contacted.get_mut(b)) {
                *flag = true;
            }
        };
        floor.stop(&qmesh.points, &u, &mut v_new, dt_next, &mut touched);

        let weight = 0.5 * dt_half / dt_n;
        let [mut internal, mut viscous, mut loads] = [0.0; 3];
        let both = forces.stress.iter().zip(&forces.viscous).zip(previous.stress.iter().zip(&previous.viscous));
        for ((dx, e), ((s, q), (s0, q0))) in du.iter().zip(&external).zip(both) {
            internal += dx * (s0 + s);
            viscous += dx * (q0 + q);
            loads += dx * e;
        }
        for ((now, vh), vn) in v_now.iter_mut().zip(&v_half).zip(&v_new) {
            *now = vh + weight * (vn - vh);
        }
        energy.internal += 0.5 * internal;
        energy.viscous += 0.5 * viscous;
        energy.external += loads;
        let (floor_took, friction) = floor_work(&free, &v_half, &v_new);
        energy.constraint += floor_took;
        energy.friction += friction;
        energy.kinetic = kinetic(&v_now);
        energy.balance = energy.kinetic + energy.internal + energy.viscous - energy.external - energy.constraint - initial_kinetic;
        if !(energy.balance.is_finite() && !crit.is_nan()) {
            return Err(explicit_error(fieldcraft_explicit::Error::Unstable(format!(
                "the solution is not finite at time {t:.6e} (increment {increments})"
            ))));
        }

        let (force, part) = floor_force(&free, &v_new, dt_n, &elsewhere);
        let force = if force.is_finite() { force.max(0.0) } else { 0.0 };
        windowed_force.push(t, force, part);
        let mom = contact_tracker.needs_momentum().then(|| total_momentum(&v_now, &mass));
        contact_tracker.record(t, force, mom, total_mass, false);
        for (range, peak) in node_ranges.iter().zip(&mut body_peak_disp_sq) {
            for d in u.as_chunks::<NODE_DOFS>().0.get(range.clone()).unwrap_or_default() {
                *peak = peak.max(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
            }
        }
        if stressed && (swing_due.due(t) || last) {
            swing.follow(&qmesh.points, (&u, &forces.stress), &mass, &body_contacted, t);
        }
        let now = Instant { time: t, u: &u, energies: energy };
        if frames_due.due(t) || last {
            observer.request_frame(now, &elements);
        }
        if stressed || touching {
            observer.observe(now, dt_n, force, &elements, last);
            elsewhere.follow(&observer.peaks, t, window);
        }
        std::mem::swap(&mut v_half, &mut v_new);
        dt_half = dt_next;
        if remaining <= SAME_TIME * end {
            break;
        }
    }
    let ended_in_contact = contact_tracker.detected && t - contact_tracker.episode_end < window;
    // The centre of mass has fallen freely since the part left the floor.
    let out: f64 = total_momentum(&v_now, &mass).iter().zip(n_unit).map(|(p, n)| p * n).sum::<f64>() / total_mass;
    let rebound_m_s = (falls_freely && !layout.is_multi()).then_some(out + gravity * (t - contact_tracker.episode_end));
    let leaving_m_s = node_ranges.iter().map(|r| {
        let (v, mass) = (v_now.get(NODE_DOFS * r.start..NODE_DOFS * r.end).unwrap_or_default(), mass.get(r.clone()).unwrap_or_default());
        let along: f64 = total_momentum(v, mass).iter().zip(n_unit).map(|(p, n)| p * n).sum();
        along / mass.iter().sum::<f64>()
    });
    let leaving_m_s = leaving_m_s.collect();
    contact_tracker.close_episode();
    let error = energy.relative_error(initial_kinetic);
    if error > BALANCE_TOLERANCE {
        let off = format!("the energy balance is off by {:.2}% of the largest energy (kinetic, internal or work)", 100.0 * error);
        warnings.push((Doubt::Force, off));
    }
    let body_peak_disp: Vec<f64> = body_peak_disp_sq.into_iter().map(f64::sqrt).collect();
    let Observer { frames, peak_frame, momentary: body_momentary, peaks: body_peak, .. } = observer;
    // The last frame was asked for at the end of the run: its stress is the mean over the last window.
    let last = frames.last().map(|f| f.nodal.von_mises.as_slice()).unwrap_or_default();
    let highest_of = |r: &Range<usize>| last.get(r.clone()).unwrap_or_default().iter().copied().filter(|v| v.is_finite()).fold(0.0, f64::max);
    let body_last = node_ranges.iter().map(highest_of).collect();
    Ok(DropRun {
        dof_count: n,
        frames,
        peak_frame,
        window_s: window,
        initial_increment,
        min_dt_s,
        increments,
        time: t,
        completed,
        total_mass,
        added_mass: elements.added_mass,
        energy,
        initial_kinetic,
        peak_contact_force_n: windowed_force.peak(),
        peak_displacement_m: body_peak_disp.iter().copied().fold(0.0, f64::max),
        contact: contact_tracker,
        ended_in_contact,
        rebound_m_s,
        leaving_m_s,
        elsewhere_share: windowed_force.share,
        peak_force_at: windowed_force.at,
        body_peak_elsewhere: elsewhere.peak_beside,
        body_contacted,
        body_peak,
        body_last,
        swing,
        first_blow,
        body_momentary,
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
    landings: &[Vec<Landing>],
    mut run: DropRun,
    v0: [f64; 3],
    warnings: Vec<String>,
    timing: (u64, u64, Option<f64>),
) -> Result<SolveOutput, WorkerError> {
    let (mesh_elapsed_ms, solve_elapsed_ms, cad_volume_error_rel) = timing;
    let n_unit = s.unit_normal().unwrap_or([0.0, 0.0, 1.0]);
    let n = qmesh.points.len();
    let mut said = Remarks::default();
    said.warn(Doubt::Setup, warnings);
    said.warnings.append(&mut run.warnings);
    if !run.completed {
        let stopped = format!(
            "The drop test stopped at its cap of {} time increments, at t = {:.4e} s of {:.4e} s; shorten the duration or coarsen the mesh",
            run.increments, run.time, s.duration_s
        );
        said.warn(Doubt::Run, [stopped]);
    }

    let plastic = layout.materials.iter().any(|m| nonlinear::fieldcraft_plastic(&job.analysis, m).is_some());
    let peak_contact_force_n = run.peak_contact_force_n;
    let floor_contact_detected = run.contact.detected || peak_contact_force_n > 0.0;
    if !floor_contact_detected {
        let missed = "No floor contact occurred during the simulated interval: the part did not reach the floor; lengthen the duration, lower the \
floor clearance, or direct the initial velocity toward the floor";
        said.warn(Doubt::Run, [missed.into()]);
    }
    let mass = run.total_mass;
    let launch_speed_m_s = Some(vec3_norm(v0));
    let observed_impact_speed_m_s = if floor_contact_detected { run.contact.observed_impact_speed_m_s.or(launch_speed_m_s) } else { None };
    let impact_velocity_m_s = observed_impact_speed_m_s.unwrap_or(0.0);
    let peak_deceleration_g = if mass > 0.0 { peak_contact_force_n / (mass * G0) } else { 0.0 };
    let min_dt_s = run.min_dt_s;
    said.warn(Doubt::Stress, time_step_collapse_warning(min_dt_s, run.initial_increment));

    let mut nodal = std::mem::take(&mut run.frames);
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
            said.notes.push(format!(
                "The output frames are {:.1} µs apart, longer than the impact ({impact_desc}): the peak stress, safety factor and floor force are \
tracked at every time step {scope} instead, and the peak-stress frame is added to the frames",
                frame_spacing * 1e6
            ));
        }
    }

    let mut peak_kept: Option<usize> = None;
    if let Some(pf) = run.peak_frame.take()
        && pf.nodal.max_von_mises() > frame_peak
    {
        let at = nodal.partition_point(|x| x.nodal.time < pf.nodal.time);
        match nodal.get_mut(at).filter(|f| f.nodal.time == pf.nodal.time) {
            Some(same) => *same = pf,
            None => nodal.insert(at, pf),
        }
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
    let material = |body: usize| layout.materials.get(body).unwrap_or(&job.material);
    let yields = |body: usize| nonlinear::fieldcraft_plastic(&job.analysis, material(body)).is_some();
    let mut at_a_point = None;
    if let Some(wall) = floor_point(s, qmesh, n_unit)
        && let Some(c) = point_contact(&qmesh.points, &qmesh.elements, (&peak_frame.nodal.displacement, &peak_frame.nodal.von_mises), wall, n_unit)
    {
        // The struck body's material says whether the contact yields.
        let struck = layout.node_ranges.iter().position(|r| r.contains(&c.node)).unwrap_or(0);
        at_a_point = Some(struck);
        said.warn(Doubt::Stress, point_contact_warning(c.touching, yields(struck)));
    }
    let quadratic = qmesh.kind == fieldcraft_model::ElementKind::Tet10;
    let name = |b: usize| if layout.is_multi() { layout.ids.get(b).map(|id| format!(" of body '{id}'")).unwrap_or_default() } else { String::new() };
    let late = late_peak_warning(&run, name);
    // A run that ends sooner after a peak could not show that it was one.
    let settled = |at: f64| at + 1.25 * run.window_s;
    let force_s = if run.ended_in_contact { f64::INFINITY } else { settled(run.peak_force_at) };
    let swung = (0..run.body_peak.len()).filter_map(|b| run.swing.turned_at(b)).fold(0.0, f64::max);
    let stress_s =
        if late.is_some() { f64::INFINITY } else { settled(run.body_peak.iter().map(|p| p.at).fold(0.0, f64::max)).max(force_s).max(swung) };
    let mut doubtful = Vec::new();
    for (b, places) in landings.iter().enumerate() {
        let name = name(b);
        let Some(peak) = run.body_peak.get(b) else { continue };
        let range = layout.elem_ranges.get(b).cloned().unwrap_or(0..0);
        // A body that never reached the floor has no contact to resolve.
        let struck = run.body_contacted.get(b).copied().unwrap_or(false);
        let speed = dilatational_wave_speed(material(b)).unwrap_or(0.0);
        let ratio = speed / impact_velocity_m_s.max(f64::MIN_POSITIVE);
        // The floor force of plane waves in every flat, with the waves `ratio` times faster than the
        // body; with a ratio of zero all of them land at once.
        let wave_force = |ratio: f64| -> f64 {
            let area = |strike: &Strike| if let Strike::Face(f) = strike { f.pressed_area(speed * run.window_s, ratio) } else { 0.0 };
            let pressed: f64 = places.iter().map(|(strike, _)| area(strike)).sum();
            material(b).density_kg_m3.unwrap_or(0.0) * speed * impact_velocity_m_s * pressed
        };
        let flats = || places.iter().map(|(s, _)| if let Strike::Face(f) = s { Some(f) } else { None });
        let only_flat = !layout.is_multi() && flats().all(|f| f.is_some());
        let theory_holds = only_flat && flats().flatten().all(|f| f.outruns_waves(ratio));
        let mut of_places: Vec<(Doubt, String)> = Vec::new();
        let geometry = if job.bodies.is_empty() { Some(&job.geometry) } else { job.bodies.get(b).map(|b| &b.geometry) };
        for (strike, refinement) in places.iter().filter(|_| struck) {
            let half_width = match strike {
                Strike::Face(_) => 0.0,
                Strike::Freeform(_) => least_half_width(&touched_nearest(qmesh, layout.node_ranges.get(b), &run.first_blow, strike, places), n_unit),
                Strike::Rounded(patch) | Strike::Corner(patch) | Strike::Edge(patch) => patch.half_width,
            };
            let size = match strike {
                Strike::Face(flat) => element_size_on(qmesh, &range, flat),
                _ => element_size_at(qmesh, &range, half_width, |p| strike.distance(p)),
            };
            let Some(size) = size else { continue };
            let seen = Seen { size, half_width, duration_s: s.duration_s, force_s, stress_s };
            let facets = if let (Strike::Freeform(at), Some(g)) = (strike, geometry) { drop_contact::facets_near(g, *at, half_width) } else { None };
            let facets = facet_warning(&name, facets, half_width.max(0.25 * size));
            let unresolved = facets.or_else(|| contact_mesh_warning(&name, strike, refinement.as_ref(), seen));
            let beside = |patch: &Patch| near(qmesh, peak.node, patch);
            match strike {
                Strike::Corner(patch) if at_a_point != Some(b) && beside(patch) => {
                    of_places.push((Doubt::Stress, corner_warning(&name, yields(b))));
                }
                Strike::Rounded(patch) if patch.off_level > 1.0 => {
                    of_places.extend(line_tilt_warning(&name, patch, n_unit).map(|w| (Doubt::Force, w)));
                    if unresolved.is_none() && beside(patch) {
                        of_places.extend(line_warning(&name, patch, size).map(|w| (Doubt::Stress, w)));
                    }
                }
                // Of a line that was not resolved, not even the force is sound, and that has been said.
                Strike::Rounded(patch) if patch.is_line() && unresolved.is_none() && beside(patch) => {
                    of_places.extend(line_warning(&name, patch, size).map(|w| (Doubt::Stress, w)));
                }
                Strike::Face(flat) => {
                    let level = only_flat.then(|| wave_force(0.0));
                    let sweep = flat.rise(n_unit) / (impact_velocity_m_s * run.window_s).max(f64::MIN_POSITIVE);
                    of_places.extend(tilt_warning(&name, flat, peak_contact_force_n, level, sweep).map(|w| (Doubt::Force, w)));
                    let wave = theory_holds.then(|| PlaneWave { force_n: wave_force(ratio), given_n: peak_contact_force_n });
                    let shorten = refinement.as_ref().and_then(|r| if let Some(Unresolved::Duration(d)) = r.unresolved { Some(d) } else { None });
                    let w = flat_warning(&name, flat, quadratic, wave, shorten.map(|share| share * s.duration_s), seen);
                    // The stress of the first wave, up to the return of its echo from the top.
                    let echo = run.contact.first + 1.5 * (run.window_s + 2.0 * flat.wall() / speed);
                    let thin = || (quadratic && peak.at <= echo).then(|| wave_stress_warning(&name, flat, size)).flatten();
                    of_places.extend(w.map(|w| (Doubt::Force, w)).or_else(|| Some((Doubt::Stress, thin()?))));
                }
                _ => {}
            }
            of_places.extend(unresolved.map(|w| (Doubt::Force, w)));
        }
        if let (Some(g), Some(p)) = (geometry, qmesh.points.get(peak.node))
            && drop_contact::inner_corner_near(g, *p, longest_edge_at(qmesh, peak.node))
        {
            of_places.push((Doubt::Stress, inner_corner_warning(&name, yields(b))));
        }
        // Equal places have equal doubts.
        for w in of_places {
            if !said.warnings.contains(&w) {
                said.warnings.push(w);
            }
        }
        if peak.von_mises > 0.0 && peak.spread > STRESS_SPREAD_WARN {
            doubtful.push((name.clone(), peak.spread));
        }
        let spike = run.body_momentary.get(b).copied().unwrap_or(0.0);
        match spike_remark(&name, run.window_s, (spike, peak.von_mises), material(b)) {
            Some((true, w)) => said.warn(Doubt::Stress, [w]),
            Some((false, note)) => said.notes.push(note),
            None => {}
        }
    }
    said.warn(Doubt::Stress, stress_spread_warning(&doubtful, quadratic));
    let beside: Vec<(usize, f64)> = run.body_peak_elsewhere.iter().enumerate().filter_map(|(b, t)| t.map(|t| (b, t))).collect();
    let after = if run.elsewhere_share > ELSEWHERE_WARN { run.peak_force_at } else { beside.first().map_or(0.0, |(_, t)| *t) };
    let bodies: Vec<String> = beside.iter().map(|(b, _)| name(*b)).collect();
    let doubt = if run.elsewhere_share > ELSEWHERE_WARN { Doubt::Force } else { Doubt::Stress };
    said.warn(doubt, elsewhere_warning(run.elsewhere_share, &bodies, (after - run.contact.first).max(0.0)));
    said.warn(Doubt::Run, still_in_contact_warning(&run));
    said.warn(Doubt::Run, next_blow_warning(&run, name));
    said.warn(Doubt::Run, late);
    said.notes.extend(rebound_note(&run, observed_impact_speed_m_s));
    said.notes.extend(run.added_mass.map(added_mass_note));
    said.notes.push(if quadratic { QUADRATIC_NOTE } else { LINEAR_NOTE }.into());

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
    let mut unwritten = Vec::new();
    let volume_field: Option<WireVolumeField> =
        volume_field::or_warn(volume_field::build(qmesh, &peak_frame.nodal.displacement, &volume_fields), &mut unwritten);
    said.warn(Doubt::Setup, unwritten);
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
                let max_vm = run.body_peak.get(b).map_or(0.0, |p| p.von_mises);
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
        said.warn(Doubt::Stress, peaks.values().filter_map(|(m, peak)| elastic_above_yield_warning(m, *peak)));
    } else {
        said.warn(Doubt::Stress, elastic_above_yield_warning(&job.material, peak_von_mises_pa));
    }

    if floor_contact_detected && !uncontacted_bodies.is_empty() {
        for name in &uncontacted_bodies {
            let missed = format!(
                "Body '{name}' did not contact the floor during the simulated interval ({:.4e} s): its floor impact was not captured; lengthen the \
duration if every body should strike the floor",
                run.time
            );
            said.warn(Doubt::Run, [missed]);
        }
    }

    let mut withheld: Vec<String> = Vec::new();
    let min_safety_factor = if !run.completed {
        withheld.push(
            "Safety factor withheld: the drop test stopped at the increment cap before reaching the requested duration, so later impacts or peak \
stresses may not have been captured"
                .into(),
        );
        None
    } else if !floor_contact_detected {
        None
    } else if layout.is_multi() && !uncontacted_bodies.is_empty() {
        withheld.push("Assembly safety factor withheld: not every body contacted the floor during the simulated interval".into());
        None
    } else if layout.is_multi() {
        crate::complete_safety_factor(body_summaries.iter().map(|b| (b.id.as_str(), b.max_von_mises_pa, b.min_safety_factor)), &mut withheld)
    } else {
        crate::body_safety_factor(job.material.yield_pa, peak_von_mises_pa)
    };

    said.warn(Doubt::Run, withheld);
    let (warnings, notes) = said.lists();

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
        notes,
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
/// - Floor force (the largest mean over the averaging window, 1.7 µs here): within 10 % of
///   `ρ c_L v A`. The sides release the wave while the window passes, so the exact answer is
///   itself lower: a finite-difference solution of the same block gives 34.0 kN (−7.7 %) through
///   this window. The deceleration is the same force over `m g₀`, so the same band.
/// - Peak von Mises stress (nodal, the same window): at least the uniaxial-strain value
///   `ρ c_L v (1 − 2ν)/(1 − ν)` = 52.6 MPa (the contact face at the first touch, in the
///   continuum) and at most `1.5 ρ c_L v` = 138 MPa. The finite-difference solution gives
///   117.5 MPa; a factor-of-two scaling error in either direction fails.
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
    use fieldcraft_explicit::solve_explicit;

    use super::*;
    use crate::{FieldCraftBackend, SimBackend, no_progress};
    use fx_sim_wire::WireErrorCode;

    /// The largest mean of the steps' `values` over any window of length `window`, the plain way: the
    /// value at each of many instants, summed over windows that start at each of them.
    fn windowed_peak(times: &[f64], values: &[f64], window: f64) -> f64 {
        const PER_WINDOW: usize = 400;
        let tick = window / PER_WINDOW as f64;
        let (first, last) = (times[0], times[times.len() - 1]);
        let mut step = 1;
        let instants: Vec<f64> = (0..((last - first) / tick) as usize)
            .map(|k| {
                let t = first + (k as f64 + 0.5) * tick;
                while times[step] < t {
                    step += 1;
                }
                if values[step].is_finite() { values[step] } else { 0.0 }
            })
            .collect();
        instants.windows(PER_WINDOW).map(|w| w.iter().sum::<f64>() / PER_WINDOW as f64).fold(0.0, f64::max)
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

    /// The peaks of `job` from FieldCraft's own integrator, every step from `t = 0` kept: the
    /// highest nodal von Mises stress of the stresses averaged over a window ending at any step,
    /// the floor force of every step, and the window.
    fn step_level_peaks(job: &WireJob) -> (f64, Vec<(f64, f64)>, f64) {
        let prepared = crate::prepare_model(job, &mut no_progress()).expect("prepared");
        let s = DropSettings::of(&job.analysis).unwrap();
        let mut model = prepared.model;
        drop_model(job, &s, &prepared.qmesh, &mut model).expect("drop model");
        let mut step = model.step(DROP_STEP).cloned().unwrap();
        let Procedure::ExplicitDynamic(explicit) = &mut step.procedure else { panic!("explicit") };
        explicit.output_interval = Some(s.duration_s / 9_999.0);
        explicit.history_interval = Some(s.duration_s / 999_999.0);
        model.replace_step(step).unwrap();
        let limits = ExplicitLimits { max_increments: MAX_DROP_INCREMENTS, max_output_values: usize::MAX / 16, ..ExplicitLimits::default() };
        let res = solve_explicit(&model, Some(DROP_STEP), &limits).unwrap();
        assert!(res.frames.len() as u64 > res.increments, "a frame at every step");
        let window = averaging_windows(&prepared.qmesh, &prepared.layout)[0];
        let (elements, _, _) = elements_and_loads(&s, &model, &prepared.qmesh, &prepared.layout, &limits).unwrap();
        let elastic = vec![false; elements.element_count()];
        // `∫ σ dt` up to every step, and the window's mean from two of them.
        let mut integral = vec![vec![[0.0; 6]; elements.element_count()]];
        for pair in res.frames.windows(2) {
            let span = pair[1].time - pair[0].time;
            let next = integral.last().unwrap().iter().zip(&pair[1].stress).map(|(i, s)| std::array::from_fn(|k| i[k] + span * s[k])).collect();
            integral.push(next);
        }
        let mut from = 0;
        let mut peak = 0.0f64;
        for (to, frame) in res.frames.iter().enumerate() {
            while res.frames[from + 1].time <= frame.time - window {
                from += 1;
            }
            let start = res.frames[from].time;
            if to <= from || frame.time - start < window {
                continue;
            }
            let mean: Vec<[f64; 6]> =
                integral[to].iter().zip(&integral[from]).map(|(b, a)| std::array::from_fn(|k| (b[k] - a[k]) / (frame.time - start))).collect();
            peak = elements.nodal_stress(&mean, &elastic).iter().map(fieldcraft_fem::von_mises).fold(peak, f64::max);
        }
        let force = res.history.time.iter().zip(&res.history.constraint_force).map(|(t, f)| (*t, f[2].max(0.0))).collect();
        (peak, force, window)
    }

    /// The frames step over this impact; the reported peaks are those of every step, averaged over
    /// the window.
    #[test]
    fn the_impact_peak_is_tracked_at_every_time_step() {
        let job = missed_impact_job();
        let out = FieldCraftBackend.solve(&job, &mut no_progress()).expect("solves");
        let d = out.summary.drop_test.clone().expect("drop summary");
        let (step_vm, force, window) = step_level_peaks(&job);
        let step_force = force.iter().map(|f| f.1).fold(0.0, f64::max);
        let frame_max = d.history.iter().map(|p| p.max_von_mises_pa).fold(0.0, f64::max);
        let first_frames: Vec<f64> = d.history.iter().map(|p| p.time_s).collect();
        println!("reported {:.6e} step-level {:.6e} frames {:?}", d.peak_von_mises_pa, step_vm, first_frames);
        println!("reported force {:.6e} step-level raw {:.6e} warnings {:?}", d.peak_contact_force_n, step_force, out.summary.warnings);
        // The reported peak is at least every frame's and is the peak of every step.
        assert!(d.peak_von_mises_pa >= frame_max);
        assert!((d.peak_von_mises_pa - step_vm).abs() <= 0.01 * step_vm, "{} vs {}", d.peak_von_mises_pa, step_vm);
        // The frames alone step over the impact: their peak is ringing after it.
        let frames_only = d.history.iter().filter(|p| p.max_von_mises_pa < d.peak_von_mises_pa).map(|p| p.max_von_mises_pa).fold(0.0, f64::max);
        assert!(frames_only < 0.9 * step_vm, "frames alone {frames_only} vs {step_vm}");
        assert!(out.summary.notes.iter().any(|w| w.contains("longer than the impact")), "{:?}", out.summary.notes);
        // The floor force against the full run's per-step force averaged over the same window (the one-step spike as the floor stops the first node layer
        // carries the same momentum m v wherever it falls in a step, so the means agree).
        let times: Vec<f64> = force.iter().map(|f| f.0).collect();
        let values: Vec<f64> = force.iter().map(|f| f.1).collect();
        let step_avg = windowed_peak(&times, &values, window);
        println!("windowed step-level force {step_avg:.6e}");
        assert!((d.peak_contact_force_n - step_avg).abs() <= 0.02 * step_avg, "{} vs {step_avg}", d.peak_contact_force_n);
        assert!(d.peak_contact_force_n < 0.6 * step_force, "the one-step spike is averaged out");
        // Independent of this code: the window of a cube of side a is a/(2 c_L), and a finite-difference
        // solution of this block gives 34.0 kN and 117.5 MPa through it.
        let wave = (200e9f64 * 0.7 / (1.3 * 0.4 * 7850.0)).sqrt();
        assert!((window / (0.02 / (2.0 * wave)) - 1.0).abs() < 1e-9, "{window}");
        assert!((d.peak_contact_force_n / 34.0e3 - 1.0).abs() < 0.10 && (d.peak_von_mises_pa / 117.5e6 - 1.0).abs() < 0.15, "{d:?}");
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

    /// The element setting is the study's: both elements give the block's impact, the quadratic one
    /// on a coarser mesh.
    #[test]
    fn quadratic_and_linear_elements_agree_on_the_block() {
        let solve = |quadratic: bool, size: f64| {
            let mut job = drop_block_job();
            job.mesh = fx_sim_wire::WireMeshSettings { quadratic, ..oracles::mesh(size) };
            FieldCraftBackend.solve(&job, &mut no_progress()).expect("solves").summary
        };
        let (linear, quadratic) = (solve(false, 0.004), solve(true, 0.007));
        assert!(quadratic.node_count > 5 * quadratic.element_count / 4, "mid-edge nodes: {} {}", quadratic.node_count, quadratic.element_count);
        let (l, q) = (linear.drop_test.unwrap(), quadratic.drop_test.unwrap());
        println!(
            "force {:.4e} {:.4e} stress {:.4e} {:.4e}",
            l.peak_contact_force_n, q.peak_contact_force_n, l.peak_von_mises_pa, q.peak_von_mises_pa
        );
        assert!((l.peak_contact_force_n / q.peak_contact_force_n - 1.0).abs() < 0.10);
        assert!((l.peak_von_mises_pa / q.peak_von_mises_pa - 1.0).abs() < 0.15);
        assert!(q.energy_balance_rel < 0.01, "{}", q.energy_balance_rel);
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

    fn impact(geometry: fx_sim_wire::WireGeometry, material: WireMaterial, mesh_m: f64, speed: f64, duration_s: f64) -> WireJob {
        let mut job = oracles::job("impact", geometry, oracles::mesh(mesh_m), Vec::new(), Vec::new());
        assert!(job.mesh.quadratic);
        job.material = material;
        job.analysis = WireAnalysisType::DropTest {
            drop_height_m: 0.0,
            initial_velocity_m_s: [0.0, 0.0, -speed],
            velocity_mode: Some(WireDropVelocityMode::ReplaceDropHeight),
            floor_normal: [0.0, 0.0, 1.0],
            floor_offset_m: 1e-7,
            floor_friction: 0.0,
            duration_s,
            frames: 30,
            dt_scale: 0.85,
            nonlinear_geometry: true,
        };
        job
    }

    /// Small meshes run on few threads, large ones on all, and the job's own cap holds.
    #[test]
    fn small_drops_use_few_threads() {
        let used = [0, 405, 1371, 6097, 24_188, 98_425].map(|n| useful_threads(n, 17));
        assert_eq!(used, [1, 2, 6, 6, 12, 17]);
        assert_eq!(useful_threads(98_425, 4), 4);
    }

    /// A ball on a rigid floor: Hertz's quasi-static impact gives the force
    /// `F = k δ^1.5`, `δ = (5 m v²/(4 k))^(2/5)`, `k = 4/3 E* √R`. The mesh size asked for is that
    /// of the part (3 mm); the contact is 1.7 mm wide and is refined on its own. Before that, the
    /// force of this ball depended on the mesh.
    #[test]
    fn a_dropped_ball_follows_hertz() {
        let (radius, speed, young, poisson, density) = (0.01f64, 10.0f64, 70e9, 0.33, 2700.0);
        let material =
            WireMaterial { young_pa: young, poisson, density_kg_m3: Some(density), yield_pa: None, hardening_modulus_pa: None, ..crate::steel() };
        let stiffness = 4.0 / 3.0 * young / (1.0 - poisson * poisson) * radius.sqrt();
        let mass = 4.0 / 3.0 * std::f64::consts::PI * radius.powi(3) * density;
        let approach = (1.25 * mass * speed * speed / stiffness).powf(0.4);
        let force = stiffness * approach.powf(1.5);
        let job = impact(crate::drop_contact::tests::sphere(radius, 24), material, 0.003, speed, 1.2 * 2.94 * approach / speed);
        let out = FieldCraftBackend.solve(&job, &mut no_progress()).expect("the ball solves");
        let d = out.summary.drop_test.expect("drop summary");
        println!("force {:.1} N, Hertz {force:.1} N, {} increments, {:?}", d.peak_contact_force_n, d.increments, out.summary.warnings);
        assert!((d.peak_contact_force_n / force - 1.0).abs() < 0.05, "{} against {force}", d.peak_contact_force_n);
        assert!(d.energy_balance_rel < 1e-3);
        assert!(
            !out.summary.warnings.iter().any(|w| w.contains("patch only about") || w.contains("simulated time ended")),
            "{:?}",
            out.summary.warnings
        );
    }

    /// The blow that stops the lowest nodes of a thin plate lasts one step and is an eighth of the
    /// peak force. It counts in full wherever in a step the plate lands, and when the plate starts on
    /// the floor (where it was lost: the force read 14% low).
    #[test]
    fn the_first_blow_counts_wherever_it_falls_in_a_step() {
        let peaks: Vec<f64> = [0.0, 1e-7, 2.3e-7, 5e-7]
            .into_iter()
            .map(|gap| {
                let mut job = impact(build_box_geometry_mm(12.0, 12.0, 2.0), crate::steel(), 0.002, 2.0, 2e-6);
                if let WireAnalysisType::DropTest { floor_offset_m, .. } = &mut job.analysis {
                    *floor_offset_m = gap;
                }
                let out = FieldCraftBackend.solve(&job, &mut no_progress()).expect("the plate solves");
                out.summary.drop_test.expect("drop summary").peak_contact_force_n
            })
            .collect();
        println!("{peaks:?}");
        for f in &peaks {
            assert!((f / peaks[1] - 1.0).abs() < 0.01, "{peaks:?}");
        }
    }

    /// The doubts about a peak stress are each body's own: a body that lands on a sharp corner is
    /// named though another, landing flat and harder, has the highest stress of the study.
    #[test]
    fn the_doubts_of_every_body_are_told() {
        let mut job = staggered_drop_assembly(0.0, None);
        job.mesh = oracles::mesh(0.008);
        // The second block, of a light and soft material, stands on a corner.
        let turned = &mut job.bodies[1];
        turned.material = WireMaterial { young_pa: 3e9, density_kg_m3: Some(1200.0), poisson: 0.3, ..turned.material.clone() };
        let (a, b) = (0.5f64.sqrt(), (1.0f64 / 3.0).sqrt());
        let (low, points) = {
            let origin = turned.geometry.positions_m[0];
            let turn = |p: &[f64; 3]| {
                let q: [f64; 3] = std::array::from_fn(|k| p[k] - origin[k]);
                // The body diagonal becomes the vertical.
                [a * (q[0] - q[1]) + 0.05, (q[0] + q[1] - 2.0 * q[2]) * a * b, b * (q[0] + q[1] + q[2])]
            };
            let points: Vec<[f64; 3]> = turned.geometry.positions_m.iter().map(turn).collect();
            (points.iter().map(|p| p[2]).fold(f64::INFINITY, f64::min), points)
        };
        turned.geometry.positions_m = points.into_iter().map(|p| [p[0], p[1], p[2] - low]).collect();
        let out = FieldCraftBackend.solve(&job, &mut no_progress()).expect("two bodies solve");
        let (w, bodies) = (&out.summary.warnings, &out.summary.body_summaries);
        println!("{bodies:?}\n{w:?}");
        assert!(bodies[0].max_von_mises_pa > bodies[1].max_von_mises_pa, "{bodies:?}");
        assert!(w.iter().any(|w| w.contains("of body 'Aluminium'") && w.contains("sharp corner struck the floor")), "{w:?}");
        assert!(!w.iter().any(|w| w.contains("of body 'Steel'") && w.contains("sharp corner")), "{w:?}");
        // Their windows differ by the ratio of their sound speeds, 5860 to 1830 m/s.
        assert!(w.iter().any(|w| w.contains("'Aluminium' (") && w.contains("studies of their own")), "{w:?}");
    }

    /// A run that would take hours or more memory than a desktop has is refused with what to change.
    #[test]
    fn a_run_too_large_to_finish_is_refused() {
        let run = |elements: usize, increments: f64, loaded: f64| RunSize { elements, increments, loaded, duration_s: 0.002, quadratic: true };
        assert_eq!(allowed_increments(run(2_000, 1e5, 9e4), 2_000_000).unwrap(), 2_000_000);
        // Its increments may shrink a little as it runs: a tenth more updates, and the fall on top.
        assert_eq!(allowed_increments(run(100_000, 6e4, 5e4), 2_000_000).unwrap(), 230_000);
        // A long free fall costs nothing.
        assert!(allowed_increments(run(400_000, 1e6, 2e4), 2_000_000).is_ok());
        for (size, says) in [(run(200_000, 2e5, 2e5), "run for hours"), (run(500, 5e6, 5e6), "time increments, more than its cap of 2000000")] {
            let refused = allowed_increments(size, 2_000_000).unwrap_err().to_wire();
            println!("{} | {:?}", refused.message, refused.hint);
            assert_eq!(refused.code, WireErrorCode::LimitExceeded);
            assert!(refused.message.contains(says) && refused.message.contains("below about"), "{refused:?}");
            assert!(refused.hint.as_deref().is_some_and(|h| h.contains("duration")), "{refused:?}");
        }
        let prepared = crate::prepare_model(&drop_block_job(), &mut no_progress()).expect("prepared");
        let mut mesh = prepared.qmesh;
        assert!(check_memory(&mesh, 60).is_ok());
        mesh.kind = fieldcraft_model::ElementKind::Tet10;
        let one = mesh.elements[0].clone();
        mesh.elements = vec![one; 3_000_000];
        let refused = check_memory(&mesh, 60).unwrap_err().to_wire();
        assert!(refused.code == WireErrorCode::LimitExceeded && refused.message.contains("GB of memory"), "{refused:?}");
    }

    /// A roller lands on its side, once on a corner line of its tessellation and once on a facet of
    /// it. The force is the same. Its peak stress is not resolved by a mesh the run can afford (on
    /// one such mesh it read 22% high with elements that agreed), so it is never given without a
    /// word.
    #[test]
    fn a_roller_gives_one_force_and_a_warned_stress() {
        let side = Some(fx_sim_wire::WireAnalyticSurface::Cylinder { origin_m: [0.0; 3], axis: [0.0, 1.0, 0.0], radius_m: 0.006 });
        let force = |facet_down: bool| {
            let job = impact(crate::drop_contact::tests::roller(0.006, 0.012, 48, facet_down, side), crate::steel(), 0.004, 1.5, 1.5e-5);
            let summary = FieldCraftBackend.solve(&job, &mut no_progress()).expect("the roller solves").summary;
            assert!(summary.warnings.iter().any(|w| w.contains("touches the floor along a line")), "{:?}", summary.warnings);
            summary.drop_test.expect("drop summary").peak_contact_force_n
        };
        let (line, facet) = (force(false), force(true));
        println!("{line} {facet}");
        assert!((facet / line - 1.0).abs() < 0.03, "{facet} against {line}");
    }

    /// A bar that yields as it strikes: the one-dimensional theory of a plastic wave gives the
    /// stress on the floor `σ = σy + ρ c_p (v − σy/(ρ c))`, `c_p = √(E_t/ρ)`, `E_t = E H/(E + H)`,
    /// over an area grown by the plastic strain.
    #[test]
    fn a_yielding_bar_carries_the_plastic_wave_force() {
        let (young, density, yield_pa, hardening, speed): (f64, f64, f64, f64, f64) = (200e9, 7850.0, 300e6, 20e9, 30.0);
        let (side, length) = (0.01, 0.1);
        let tangent = young * hardening / (young + hardening);
        let (c, plastic) = ((young / density).sqrt(), (tangent / density).sqrt());
        let excess = speed - yield_pa / (density * c);
        let stress = yield_pa + density * plastic * excess;
        let strain = yield_pa / young + excess / plastic - stress / young;
        let force = stress * side * side * strain.exp();
        let material = WireMaterial {
            young_pa: young,
            density_kg_m3: Some(density),
            yield_pa: Some(yield_pa),
            hardening_modulus_pa: Some(hardening),
            ..crate::steel()
        };
        let echo = 2.0 * length / c;
        let job = impact(build_box_geometry_mm(10.0, 10.0, 100.0), material, 0.005, speed, 0.9 * echo);
        let out = FieldCraftBackend.solve(&job, &mut no_progress()).expect("the bar solves");
        let d = out.summary.drop_test.expect("drop summary");
        let plateau: Vec<f64> = d.history.iter().filter(|h| h.time_s > 0.35 * echo).map(|h| h.contact_force_n).collect();
        let mean = plateau.iter().sum::<f64>() / plateau.len() as f64;
        println!("force {mean:.0} N, theory {force:.0} N, {:?}", out.summary.warnings);
        assert!((mean / force - 1.0).abs() < 0.05, "{mean} against {force}");
        // The run ends while the bar still presses on the floor, and says so.
        assert!(out.summary.warnings.iter().any(|w| w.contains("still pressing on the floor")), "{:?}", out.summary.warnings);
    }

    /// The force of a corner landing does not follow the mesh of the part, and the stress there is
    /// marked as unreliable. The unrefined mesh gave three to five times the force.
    #[test]
    fn a_corner_landing_has_one_force_on_every_mesh() {
        let force = |mesh_m: f64| {
            let mut job = impact(build_box_geometry_mm(20.0, 20.0, 20.0), crate::steel(), mesh_m, 8.0, 60e-6);
            job.material.yield_pa = None;
            if let WireAnalysisType::DropTest { floor_normal, initial_velocity_m_s, .. } = &mut job.analysis {
                let k = 1.0 / 3f64.sqrt();
                (*floor_normal, *initial_velocity_m_s) = ([k; 3], [-8.0 * k; 3]);
            }
            let out = FieldCraftBackend.solve(&job, &mut no_progress()).expect("the corner solves");
            assert!(out.summary.warnings.iter().any(|w| w.contains("corner")), "{:?}", out.summary.warnings);
            out.summary.drop_test.expect("drop summary").peak_contact_force_n
        };
        let (coarse, fine) = (force(0.008), force(0.005));
        println!("coarse {coarse:.0} N, fine {fine:.0} N");
        assert!((coarse / fine - 1.0).abs() < 0.15, "{coarse} against {fine}");
    }

    /// A floor force that stops for less than the averaging window belongs to one impact; a longer
    /// stop ends it.
    #[test]
    fn a_short_break_in_the_floor_force_does_not_split_an_impact() {
        let mut tracker = ContactTracker { pause: 2.5, ..ContactTracker::default() };
        for (t, force) in [0.0, 5.0, 0.0, 0.0, 5.0, 5.0, 0.0, 0.0, 0.0, 0.0, 5.0, 0.0].into_iter().enumerate() {
            tracker.record(t as f64, force, None, 1.0, t == 0);
        }
        tracker.close_episode();
        assert_eq!((tracker.episode_count, tracker.shortest_episode_s), (2, Some(0.0)));
        assert_eq!(tracker.episode_end, 10.0);
    }

    /// Each contact the mesh cannot settle is named; a level face is not.
    #[test]
    fn contacts_that_do_not_settle_are_named() {
        use crate::drop_contact::tests::{sphere, strike};
        let up = [0.0, 0.0, 1.0];
        let elastic = WireMaterial { yield_pa: None, ..crate::steel() };
        let cube = build_box_geometry_mm(20.0, 20.0, 20.0);
        let seen = |size: f64, duration_s: f64, force_s: f64, stress_s: f64| Seen { size, half_width: 1e-4, duration_s, force_s, stress_s };
        let of = |s: Strike| contact_mesh_warning("", &s, None, seen(1e-3, 1e-3, 0.0, 0.0));
        assert_eq!(of(strike(&cube, &elastic, 1.0, up)), None);
        assert!(of(strike(&cube, &elastic, 1.0, [0.6, 0.0, 0.8])).is_some_and(|w| w.contains("no finite limit")));
        assert!(of(Strike::Freeform([0.0; 3])).is_some_and(|w| w.contains("Refine Face")));
        // A ball known only by its facets is told so until they are small beside the patch, 1.1 mm wide.
        let facets = |rings: u32| {
            let mut ball = sphere(0.009, rings);
            ball.faces.iter_mut().for_each(|f| f.analytic = None);
            facet_warning("", drop_contact::facets_near(&ball, [0.0, 0.0, -0.009], 5.5e-4), 5.5e-4)
        };
        assert!(facets(24).is_some_and(|w| w.contains("1.175 mm across") && w.contains("29 times smaller")), "{:?}", facets(24));
        assert!(facets(72).is_some() && facets(108).is_none(), "{:?}", facets(108));
        // Lines too long for any run say so, and do not ask for a shorter one.
        let ball = strike(&sphere(0.01, 24), &elastic, 1.0, up);
        let refinement = Refinement { region: None, size: 1e-3, unresolved: Some(Unresolved::Length) };
        let w = contact_mesh_warning("", &ball, Some(&refinement), seen(1e-3, 0.1, 1e-4, 1e-4)).expect("not resolved");
        assert!(w.contains("not reliable") && w.contains("however short the run") && !w.contains("horten the"), "{w}");
        // Nor does an impact that would be cut off.
        let late = Refinement { unresolved: Some(Unresolved::Duration(0.5)), ..refinement };
        let of =
            |force_s: f64, stress_s: f64| contact_mesh_warning("", &ball, Some(&late), seen(1e-3, 0.1, force_s, stress_s)).expect("not resolved");
        assert!(of(0.01, 0.02).contains("Shorten the simulated duration to about 50.0 ms"));
        assert!(!of(0.06, 0.06).contains("horten the") && of(f64::INFINITY, f64::INFINITY).contains("Refine Face"));
        // A run that has room for the peak of the force only is no replacement for this one.
        let w = of(0.01, 0.06);
        assert!(!w.contains("horten the") && w.contains("60.000 ms into the run") && w.contains("first 50.0 ms in a study of its own"), "{w}");
        // The mesh the run has decides, whatever was planned for it: once the face is refined as told,
        // the doubt is gone.
        let told = 1e-3 * number_after(&w, "add a mesh of about");
        for size in [told, 1.4 * told] {
            assert_eq!(contact_mesh_warning("", &ball, Some(&late), seen(size, 0.1, 0.01, 0.06)), None);
        }
        assert!(contact_mesh_warning("", &ball, None, seen(1.8 * told, 0.1, 0.01, 0.06)).is_some());
    }

    /// A run reports, and learns that it was stopped, by the clock.
    #[test]
    fn a_run_listens_by_the_clock() {
        let (start, mut pulse) = (time::Instant::now(), Pulse::default());
        let due: Vec<u64> = (0..20u64).map(|k| 50 * k).filter(|ms| pulse.due(start + time::Duration::from_millis(*ms))).collect();
        assert_eq!(due, [0, 200, 400, 600, 800]);
    }

    /// The gravest doubt comes first, and equal ones keep their order.
    #[test]
    fn the_gravest_warning_comes_first() {
        let mut said = Remarks::default();
        for (doubt, text) in [(Doubt::Setup, "a"), (Doubt::Stress, "b"), (Doubt::Force, "c"), (Doubt::Stress, "d"), (Doubt::Run, "e")] {
            said.warn(doubt, [text.to_owned()]);
        }
        said.notes.push("f".into());
        assert_eq!(said.lists(), (["e", "c", "b", "d", "a"].map(String::from).to_vec(), vec!["f".to_owned()]));
    }

    /// The default steel, with a yield strength above the stress of the drops here.
    fn hard_steel() -> WireMaterial {
        WireMaterial { yield_pa: Some(500e6), ..crate::steel() }
    }

    /// An ordinary part whose results are sound has no warning: what goes with every result is a note.
    /// The cube has all the defaults of a new study but the duration, 0.1 ms and not 2 ms; its mesh
    /// does not depend on it, and it touches the floor for 10 µs only. Steel that would yield gives
    /// the one warning that says so.
    #[test]
    fn a_plain_cube_has_no_warning() {
        let solve = |material: WireMaterial, quadratic: bool| {
            let mut job = impact(build_box_geometry_mm(25.0, 25.0, 25.0), material, 0.005, 0.0, 1e-4);
            (job.mesh.target_size_m, job.mesh.quadratic) = (None, quadratic);
            if let WireAnalysisType::DropTest { drop_height_m, initial_velocity_m_s, velocity_mode, .. } = &mut job.analysis {
                (*drop_height_m, *initial_velocity_m_s, *velocity_mode) = (1.0, [0.0; 3], Some(WireDropVelocityMode::AddToDropHeight));
            }
            FieldCraftBackend.solve(&job, &mut no_progress()).expect("the cube solves").summary
        };
        let hard = solve(hard_steel(), true);
        println!("{:#?}", hard.notes);
        assert_eq!(hard.warnings, Vec::<String>::new());
        for says in ["averaged over", "left the floor at", "used quadratic elements"] {
            assert!(hard.notes.iter().any(|n| n.contains(says)), "{says}: {:?}", hard.notes);
        }
        let soft = solve(WireMaterial { yield_pa: Some(100e6), ..crate::steel() }, true);
        assert!(soft.warnings.len() == 1 && soft.warnings[0].contains("above its yield strength"), "{:?}", soft.warnings);
        // Linear elements give other numbers than older versions as well.
        let linear = solve(hard_steel(), false);
        assert!(linear.notes.iter().any(|n| n.contains("used linear elements") && n.contains("Earlier versions")), "{:?}", linear.notes);
        assert!(!linear.notes.iter().any(|n| n.contains("used quadratic elements")), "{:?}", linear.notes);
    }

    /// A spike of stress that alone passes the yield strength questions the result; a lower one, which
    /// every flat landing has, does not.
    #[test]
    fn a_spike_is_a_warning_only_above_yield() {
        let of = |spike: f64| spike_remark("", 1e-6, (spike, 300e6), &hard_steel()).map(|(doubt, text)| (doubt, text.contains("yield strength")));
        assert_eq!([of(320e6), of(450e6), of(550e6)], [None, Some((false, false)), Some((true, true))]);
    }

    /// Four feet that land together each get their mesh, and the floor force no longer follows the
    /// mesh of the part: it stays within the 7% that the documentation gives for flat faces.
    #[test]
    fn four_feet_land_with_one_force_on_every_mesh() {
        let feet = [(2.0, 2.0), (32.0, 2.0), (2.0, 22.0), (32.0, 22.0)].map(|(x, y)| [x, y, 0.0, x + 6.0, y + 6.0, 3.0]);
        let table = crate::drop_contact::tests::blocks(&[&[[0.0, 0.0, 3.0, 40.0, 30.0, 8.0]], feet.as_slice()].concat());
        let of = |mesh_m: f64| {
            let job = impact(table.clone(), hard_steel(), mesh_m, 2.0, 1.5e-5);
            let places = sizes_at_contacts(&job);
            assert!(places.len() == 4 && places.iter().all(|(s, r, h)| matches!(s, Strike::Face(_)) && r.is_some() && *h < 1.7e-3), "{places:?}");
            FieldCraftBackend.solve(&job, &mut no_progress()).expect("the table solves").summary
        };
        let (coarse, fine) = (of(0.005), of(0.002));
        let force = |s: &WireResultSummary| s.drop_test.as_ref().unwrap().peak_contact_force_n;
        println!("{} {}: {} {}, {:?}", coarse.element_count, fine.element_count, force(&coarse), force(&fine), coarse.warnings);
        assert!((force(&coarse) / force(&fine) - 1.0).abs() < 0.07, "{} against {}", force(&coarse), force(&fine));
        assert!(!coarse.warnings.iter().any(|w| w.contains("lands")), "{:?}", coarse.warnings);
    }

    /// A block on one small pad: the pad is four elements wide whatever the mesh of the part, and the
    /// force is sound. The stress peaks at the sharp inner corner between the two, and that is said.
    #[test]
    fn a_small_pad_has_a_sound_force_and_a_doubted_stress() {
        let part = crate::drop_contact::tests::blocks(&[[0.0, 0.0, 3.0, 24.0, 24.0, 15.0], [9.0, 9.0, 0.0, 15.0, 15.0, 3.0]]);
        let of = |mesh_m: f64| {
            let job = impact(part.clone(), hard_steel(), mesh_m, 2.0, 4e-5);
            let [(Strike::Face(flat), _, size)] = &sizes_at_contacts(&job)[..] else { panic!("one flat") };
            assert!(*size < 1.15 * flat.width / PAD_ELEMENTS, "{size}");
            FieldCraftBackend.solve(&job, &mut no_progress()).expect("the block solves").summary
        };
        let (coarse, fine) = (of(0.005), of(0.0014));
        let force = |s: &WireResultSummary| s.drop_test.as_ref().unwrap().peak_contact_force_n;
        println!("{} {}: {} {}", coarse.element_count, fine.element_count, force(&coarse), force(&fine));
        assert!((force(&coarse) / force(&fine) - 1.0).abs() < 0.07, "{} against {}", force(&coarse), force(&fine));
        for s in [coarse, fine] {
            assert!(s.warnings.iter().any(|w| w.contains("sharp inner corner")), "{:?}", s.warnings);
            assert!(!s.warnings.iter().any(|w| w.contains("lands on a flat")), "{:?}", s.warnings);
        }
    }

    /// An arm on a post: as the post lands the arm bends on, and the highest stress is in the sharp inner
    /// corner between them, which is said. The post without the arm has no such corner.
    #[test]
    fn a_peak_in_an_inner_corner_is_doubted() {
        let post = [0.0, 0.0, 0.0, 8.0, 10.0, 10.0];
        let of = |boxes: &[[f64; 6]]| {
            let job = impact(crate::drop_contact::tests::blocks(boxes), hard_steel(), 0.0025, 2.5, 6e-5);
            let summary = FieldCraftBackend.solve(&job, &mut no_progress()).expect("the part solves").summary;
            println!("{:?}", summary.warnings);
            summary.warnings.iter().any(|w| w.contains("peak stress is at a sharp inner corner"))
        };
        assert!(of(&[post, [0.0, 0.0, 10.0, 40.0, 10.0, 14.0]]) && !of(&[post]));
    }

    /// A plate that lands a hair off level. The references come from a separate finite-difference
    /// solution of the plate over a floor that starts as far below each column as the tilt puts it: 53.8,
    /// 45.0 and 4.86 kN. The force is right, or a warning says that it depends on so small an angle. A
    /// tilt of 1e-5 was enough to lose the finer mesh and every word about it.
    #[test]
    fn a_plate_a_hair_off_level_is_right_or_told() {
        for (tilt, reference) in [(1e-5f64, 53.8e3), (1e-4, 45.0e3), (1e-3, 4.86e3)] {
            let mut job = impact(build_box_geometry_mm(20.0, 20.0, 2.0), hard_steel(), 0.004, 3.0, 8e-6);
            if let WireAnalysisType::DropTest { floor_normal, initial_velocity_m_s, .. } = &mut job.analysis {
                let (sin, cos) = tilt.sin_cos();
                (*floor_normal, *initial_velocity_m_s) = ([sin, 0.0, cos], [-3.0 * sin, 0.0, -3.0 * cos]);
            }
            let [(Strike::Face(_), Some(_), size)] = &sizes_at_contacts(&job)[..] else { panic!("a flat landing") };
            assert!(*size < 1.15e-3, "{size}");
            let summary = FieldCraftBackend.solve(&job, &mut no_progress()).expect("the plate solves").summary;
            let force = summary.drop_test.as_ref().unwrap().peak_contact_force_n;
            let told = summary.warnings.iter().find(|w| w.contains("off level"));
            println!("{tilt}: {force:.0} N against {reference} N, {told:?}");
            assert!((force / reference - 1.0).abs() < 0.05 || told.is_some(), "{force} against {reference}: {:?}", summary.warnings);
            assert!(tilt < 1e-4 || told.is_some_and(|w| w.contains("exactly level")), "{:?}", summary.warnings);
        }
    }

    /// A block never has all of the plane wave's force, level or not: its edges let go within the averaging
    /// window. A tilt that it lands over in far less than that window is not blamed for it.
    #[test]
    fn a_block_a_hair_off_level_is_not_doubted() {
        let run = |tilt: f64| {
            let mut job = impact(build_box_geometry_mm(25.0, 25.0, 25.0), hard_steel(), 0.005, 3.0, 2e-5);
            if let WireAnalysisType::DropTest { floor_normal, initial_velocity_m_s, .. } = &mut job.analysis {
                let (sin, cos) = tilt.sin_cos();
                (*floor_normal, *initial_velocity_m_s) = ([sin, 0.0, cos], [-3.0 * sin, 0.0, -3.0 * cos]);
            }
            let summary = FieldCraftBackend.solve(&job, &mut no_progress()).expect("the block solves").summary;
            (summary.drop_test.unwrap().peak_contact_force_n, summary.warnings.iter().any(|w| w.contains("off level")))
        };
        let ((level, _), (hair, doubted), (tilted, told)) = (run(0.0), run(4e-6), run(1e-3));
        println!("{level:.0} N level, {hair:.0} N, {tilted:.0} N");
        assert!((hair / level - 1.0).abs() < 0.02 && !doubted, "{hair} against {level}");
        assert!(tilted < (1.0 - TILT_LOSS_WARN) * level && told, "{tilted} against {level}");
    }

    /// A roller of 24 mm that is 0.06° off level has about half the force of a level one, as a stiff rod on
    /// a row of springs has, and that is said. A hundredth of that angle changes nothing.
    #[test]
    fn a_roller_off_level_is_told() {
        let side = Some(fx_sim_wire::WireAnalyticSurface::Cylinder { origin_m: [0.0; 3], axis: [0.0, 1.0, 0.0], radius_m: 0.006 });
        let run = |tilt: f64| {
            let mut job = impact(crate::drop_contact::tests::roller(0.006, 0.024, 48, false, side), hard_steel(), 0.004, 2.0, 6e-5);
            if let WireAnalysisType::DropTest { floor_normal, initial_velocity_m_s, .. } = &mut job.analysis {
                let (sin, cos) = tilt.sin_cos();
                (*floor_normal, *initial_velocity_m_s) = ([0.0, sin, cos], [0.0, -2.0 * sin, -2.0 * cos]);
            }
            let summary = FieldCraftBackend.solve(&job, &mut no_progress()).expect("the roller solves").summary;
            let told = summary.warnings.iter().find(|w| w.contains("off level along its length")).cloned();
            (summary.drop_test.unwrap().peak_contact_force_n, told)
        };
        let ((level, none), (hair, no), (tilted, told)) = (run(0.0), run(1e-5), run(1e-3));
        println!("{level:.0} N level, {hair:.0} N, {tilted:.0} N, {told:?}");
        assert!(none.is_none() && no.is_none() && (hair / level - 1.0).abs() < 0.03, "{hair} against {level}");
        assert!((0.45..0.6).contains(&(tilted / level)) && told.is_some_and(|w| w.contains("0.0573°")), "{tilted} against {level}");
    }

    /// A highest stress that may come after the run has no time to quote.
    #[test]
    fn advice_for_a_peak_still_to_come_gives_no_time() {
        let seen = Seen { size: 1e-3, half_width: 0.0, duration_s: 2e-3, force_s: 1e-5, stress_s: f64::INFINITY };
        let told = seen.advice(Some(2e-4), "refine");
        assert!(told.contains("may come after the end of this run") && told.contains("0.200 ms") && !told.contains("inf"), "{told}");
    }

    /// A run that ends before the slender arm of a part has swung out and back says that a higher stress
    /// may come. These all missed the highest one, by a quarter to two fifths, and the stress of each had
    /// fallen well below its peak as it ended.
    #[test]
    fn a_run_that_ends_before_the_part_has_swung_back_is_told() {
        let part = crate::drop_contact::tests::blocks(&[[0.0, 0.0, 0.0, 20.0, 10.0, 20.0], [20.0, 0.0, 10.0, 60.0, 10.0, 11.5]]);
        let of = |duration_s: f64| {
            let job = impact(part.clone(), hard_steel(), 0.004, 2.0, duration_s);
            let summary = FieldCraftBackend.solve(&job, &mut no_progress()).expect("the part solves").summary;
            let told = summary.warnings.iter().find(|w| w.contains("may come later than the simulated time")).cloned();
            println!("{duration_s}: {:.4e} Pa, {told:?}", summary.max_von_mises_pa);
            (summary.max_von_mises_pa, told)
        };
        let (highest, told) = of(1e-3);
        assert_eq!(told, None);
        for duration_s in [8e-5, 1.6e-4, 2.2e-4] {
            let (peak, told) = of(duration_s);
            assert!(peak < 0.8 * highest && told.is_some_and(|w| w.contains("to at least")), "{duration_s}: {peak} of {highest}");
        }
    }

    /// The mesh sizes around the places where `job` lands, with the refinement each was given.
    fn sizes_at_contacts(job: &WireJob) -> Vec<(Strike, Option<Refinement>, f64)> {
        let prepared = crate::prepare_model(job, &mut no_progress()).expect("prepared");
        let range = prepared.layout.elem_ranges.first().cloned().unwrap_or(0..prepared.qmesh.elements.len());
        let places = landings(job, &Assembly::new(job), &DropSettings::of(&job.analysis).unwrap()).remove(0);
        let size = |strike: &Strike| match strike {
            Strike::Face(flat) => element_size_on(&prepared.qmesh, &range, flat),
            Strike::Rounded(p) | Strike::Corner(p) | Strike::Edge(p) => element_size_at(&prepared.qmesh, &range, p.half_width, |q| p.distance(q)),
            Strike::Freeform(_) => element_size_at(&prepared.qmesh, &range, 0.0, |q| strike.distance(q)),
        };
        places.into_iter().map(|(strike, refinement)| (strike.clone(), refinement, size(&strike).expect("elements there"))).collect()
    }

    /// The elements at a contact have the size asked for, or less, up to the factor the warnings
    /// allow: a contact whose mesh was planned well enough is not doubted.
    #[test]
    fn the_mesh_at_a_contact_is_the_one_asked_for() {
        use crate::drop_contact::tests::{roller, sphere};
        let side = Some(fx_sim_wire::WireAnalyticSurface::Cylinder { origin_m: [0.0; 3], axis: [0.0, 1.0, 0.0], radius_m: 0.006 });
        let elastic = WireMaterial { yield_pa: None, ..crate::steel() };
        let of = |geometry, mesh_m, speed, duration_s, n: [f64; 3]| {
            let mut job = impact(geometry, elastic.clone(), mesh_m, speed, duration_s);
            if let WireAnalysisType::DropTest { floor_normal, initial_velocity_m_s, .. } = &mut job.analysis {
                (*floor_normal, *initial_velocity_m_s) = (n, n.map(|c| -c * speed));
            }
            sizes_at_contacts(&job)
        };
        let up = [0.0, 0.0, 1.0];
        for (what, places) in [
            ("ball", of(sphere(0.01, 24), 0.003, 1.0, 5e-5, up)),
            ("ball, longer", of(sphere(0.01, 24), 0.003, 1.0, 2e-4, up)),
            ("ball, longer still", of(sphere(0.01, 24), 0.003, 1.0, 3e-4, up)),
            ("small ball", of(sphere(0.004, 24), 0.0015, 3.0, 4e-5, up)),
            ("large ball", of(sphere(0.05, 32), 0.01, 4.43, 5e-4, up)),
            ("roller", of(roller(0.006, 0.012, 48, false, side), 0.004, 1.5, 1.5e-5, up)),
            ("roller, longer", of(roller(0.006, 0.012, 48, true, side), 0.004, 1.5, 1.5e-4, up)),
            ("corner", of(build_box_geometry_mm(20.0, 20.0, 20.0), 0.004, 3.0, 6e-5, [0.6, 0.48, 0.64])),
            ("plate", of(build_box_geometry_mm(30.0, 20.0, 2.0), 0.004, 3.0, 5e-6, up)),
        ] {
            for (strike, refinement, size) in places {
                let r = refinement.expect("refined");
                println!("{what}: asked for {:.4} mm, got {:.4} mm, {:.3}", 1e3 * r.size, 1e3 * size, size / r.size);
                assert!(size < MESHED * r.size, "{what}: {size} {r:?}");
                let seen = Seen { size, half_width: 0.0, duration_s: 1e-3, force_s: 0.0, stress_s: 0.0 };
                assert_eq!(contact_mesh_warning("", &strike, Some(&r), seen).filter(|w| w.contains("not reliable")), None, "{what}");
            }
        }
    }

    /// The first number after `text` in `message`.
    fn number_after(message: &str, text: &str) -> f64 {
        let rest = &message[message.find(text).unwrap_or_else(|| panic!("no '{text}' in {message}")) + text.len()..];
        rest.trim_start().split(' ').next().unwrap().parse().unwrap_or_else(|_| panic!("no number after '{text}' in {message}"))
    }

    /// A run told to be shortened is not told again when it is. The duration used to be given 1/0.85
    /// too long, so following the advice brought it back.
    #[test]
    fn a_run_shortened_as_told_resolves_its_contact() {
        let elastic = WireMaterial { yield_pa: None, ..crate::steel() };
        let lands = |geometry: &fx_sim_wire::WireGeometry, duration_s: f64| {
            let job = impact(geometry.clone(), elastic.clone(), 0.003, 1.0, duration_s);
            let places = landings(&job, &Assembly::new(&job), &DropSettings::of(&job.analysis).unwrap());
            places[0][0].clone()
        };
        for (geometry, duration_s) in [
            (crate::drop_contact::tests::sphere(0.01, 24), 0.1),
            (crate::drop_contact::tests::sphere(0.004, 24), 1.234e-3),
            (build_box_geometry_mm(200.0, 100.0, 1.5), 2e-3),
        ] {
            let told = |duration_s: f64| {
                let (strike, refinement) = lands(&geometry, duration_s);
                // The part's own mesh where the run cannot afford one that resolves the contact.
                let size = refinement.as_ref().filter(|r| r.region.is_some()).map_or(0.003, |r| r.size);
                let seen = Seen { size, half_width: 0.0, duration_s, force_s: 0.0, stress_s: 0.0 };
                match &strike {
                    Strike::Face(flat) => {
                        let shorten = refinement.and_then(|r| r.unresolved).map(|why| {
                            let Unresolved::Duration(share) = why else { panic!("{why:?}") };
                            share * duration_s
                        });
                        shorten.and_then(|d| flat_warning("", flat, true, None, Some(d), seen))
                    }
                    _ => contact_mesh_warning("", &strike, refinement.as_ref(), seen),
                }
            };
            let w = told(duration_s).expect("too long to resolve");
            println!("{w}");
            let shorter = 1e-3 * number_after(&w, "horten the simulated duration to about");
            assert!(shorter > 0.0 && shorter < duration_s, "{w}");
            assert_eq!(told(shorter), None);
        }
        // The caps' advice as well.
        // The fall before the contact takes the same 5000 increments however long the run is.
        let run = |elements: usize, duration_s: f64| RunSize {
            elements,
            increments: 1e8 * duration_s,
            loaded: 1e8 * duration_s - 5e3,
            duration_s,
            quadratic: true,
        };
        for elements in [300, 200_000] {
            let refused = allowed_increments(run(elements, 0.0317), 2_000_000).unwrap_err().to_wire();
            let shorter = 1e-3 * number_after(&refused.message, "to below about");
            assert!(allowed_increments(run(elements, shorter), 2_000_000).is_ok(), "{refused:?}");
        }
        for (s, text) in [
            (0.07139e-3, "0.0713"),
            (2.6999, "2690"),
            (1e-3, "1.00"),
            (0.123456e-3, "0.123"),
            (0.0, "0"),
            (-1.0, "0"),
            (f64::INFINITY, "0"),
            (f64::NAN, "0"),
            (3.33e-12, "0.00000000333"),
        ] {
            let t = no_longer_ms(s);
            assert!(t == "0" || 1e-3 * t.parse::<f64>().unwrap() <= s * (1.0 + 1e-9), "{t}");
            assert_eq!(t, text);
        }
    }

    /// A plate that lands flat carries `ρ c_L v A` until the echo returns from its top, after `2 t/c_L`:
    /// longer than the averaging window. The mesh asked for has one element through it, with which the
    /// force read 13% low; two are made of it.
    #[test]
    fn a_thin_plate_has_the_force_of_the_plane_wave() {
        let speed = 3.0;
        let material = WireMaterial { yield_pa: None, ..crate::steel() };
        let theory = material.density_kg_m3.unwrap() * dilatational_wave_speed(&material).unwrap() * speed * 0.02 * 0.02;
        let job = impact(build_box_geometry_mm(20.0, 20.0, 2.0), material, 0.004, speed, 3e-6);
        let out = FieldCraftBackend.solve(&job, &mut no_progress()).expect("the plate solves").summary;
        let force = out.drop_test.expect("drop summary").peak_contact_force_n;
        println!("force {force:.0} N, theory {theory:.0} N, {} elements, {:?}", out.element_count, out.warnings);
        assert!((force / theory - 1.0).abs() < 0.05, "{force} against {theory}");
        assert!(!out.warnings.iter().any(|w| w.contains("lands flat")), "{:?}", out.warnings);
    }

    /// A plate in a run too long for a finer mesh is told how far its force may be off.
    #[test]
    fn a_plate_with_too_few_elements_through_it_says_how_low_it_reads() {
        let job = impact(build_box_geometry_mm(100.0, 60.0, 2.0), crate::steel(), 0.007, 4.4287, 2e-3);
        let s = DropSettings::of(&job.analysis).unwrap();
        let landings = landings(&job, &Assembly::new(&job), &s);
        let [(Strike::Face(flat), Some(refinement))] = landings[0].as_slice() else { panic!("{landings:?}") };
        assert!(refinement.region.is_none() && refinement.unresolved.is_some());
        let prepared = crate::prepare_model(&job, &mut no_progress()).expect("prepared");
        let range = prepared.layout.elem_ranges[0].clone();
        let h = element_size_on(&prepared.qmesh, &range, flat).expect("elements on the floor");
        let wave = || Some(PlaneWave { force_n: 1222e3, given_n: 1027e3 });
        let seen = |size: f64| Seen { size, half_width: 0.0, duration_s: 2e-3, force_s: 1e-5, stress_s: 1e-5 };
        let w = flat_warning("", flat, true, wave(), Some(1.5e-4), seen(h)).expect("one element through the wall");
        println!("{h} {w}");
        for says in ["2.000 mm thick", "reads low", "1027 kN", "1222 kN", "19% higher", "0.150 ms"] {
            assert!(w.contains(says), "{says}: {w}");
        }
        // Where no shorter run helps, the size does.
        let w = flat_warning("", flat, true, wave(), None, seen(h)).expect("one element through the wall");
        assert!(w.contains("1.00 mm on that face") && !w.contains("horten"), "{w}");
        assert_eq!(flat_warning("", flat, true, wave(), None, seen(0.001)), None);
        // Linear elements need three through the wall and are not refined.
        let w = flat_warning("", flat, false, wave(), None, seen(0.001)).expect("two linear elements through the wall");
        assert!(w.contains("3 are needed") && w.contains("quadratic elements"), "{w}");
        let mut linear = job.clone();
        linear.mesh.quadratic = false;
        assert!(super::landings(&linear, &Assembly::new(&linear), &s)[0].iter().all(|(_, r)| r.is_none()));
    }

    /// Both ends of a dumb-bell get a finer mesh; only one of them did.
    #[test]
    fn both_feet_get_a_finer_mesh() {
        let ball = crate::drop_contact::tests::sphere(0.008, 24);
        let mut two = ball.clone();
        two.positions_m.extend(ball.positions_m.iter().map(|p| [p[0] + 0.024, p[1], p[2]]));
        two.triangles.extend(ball.triangles.iter().map(|t| t.map(|i| i + ball.positions_m.len() as u32)));
        two.tri_face.extend(ball.tri_face.iter().map(|_| 1));
        two.faces.push(ball.faces[0].clone());
        if let Some(fx_sim_wire::WireAnalyticSurface::Sphere { center_m, .. }) = &mut two.faces[1].analytic {
            center_m[0] = 0.024;
        }
        let job = impact(two, crate::steel(), 0.003, 2.0, 6e-5);
        let mut locals = vec![Vec::new()];
        refine_contacts(&job, &Assembly::new(&job), &mut locals).expect("refined");
        for x in [0.0, 0.024] {
            assert!(locals[0].iter().any(|l| l.region.distance([x, 0.0, -0.008]) == 0.0 && l.size < 2e-4), "{x}: {locals:?}");
        }
    }

    /// A bar that lands on one end and then slaps down on its side: the slap hits harder, on a mesh
    /// that was made for the first blow only, and the result says where its peak comes from. The first
    /// blow on its own does not.
    #[test]
    fn a_harder_second_blow_is_told() {
        let of = |duration_s: f64| {
            let mut job = impact(build_box_geometry_mm(40.0, 8.0, 8.0), crate::steel(), 0.004, 5.0, duration_s);
            job.material.yield_pa = None;
            if let WireAnalysisType::DropTest { floor_normal, initial_velocity_m_s, .. } = &mut job.analysis {
                let (sin, cos) = 0.01f64.sin_cos();
                (*floor_normal, *initial_velocity_m_s) = ([sin, 0.0, cos], [-5.0 * sin, 0.0, -5.0 * cos]);
            }
            FieldCraftBackend.solve(&job, &mut no_progress()).expect("the bar solves").summary
        };
        let told = |s: &WireResultSummary| s.warnings.iter().find(|w| w.contains("from outside the place that struck first")).cloned();
        let (first, both) = (of(1.2e-5), of(1.2e-4));
        let force = |s: &WireResultSummary| s.drop_test.as_ref().unwrap().peak_contact_force_n;
        println!("{} {} {:?} {:?}", force(&first), force(&both), told(&first), told(&both));
        assert!(force(&both) > 1.2 * force(&first));
        assert_eq!(told(&first), None);
        // Between the blows the bar has left the floor and still comes down.
        let between = of(4e-5);
        assert!(between.warnings.iter().any(|w| w.contains("another blow follows")), "{:?}", between.warnings);
        let w = told(&both).expect("the slap is told");
        assert!(w.contains("peak floor force") && number_after(&w, "struck first,") > 12.0, "{w}");
    }

    /// The part falls under the gravity the study gives it: none, and it comes at the speed it was
    /// launched with; on another planet, faster.
    #[test]
    fn the_studys_own_gravity_brings_the_part_down() {
        let mut job = edit(|s| {
            s.initial_velocity_m_s = [0.0, 0.0, -1.0];
            s.floor_offset_m = 0.05;
        });
        let landing = |job: &WireJob| {
            let g = gravity_toward_floor(job, [0.0, 0.0, 1.0]);
            (g, DropSettings::of(&job.analysis).unwrap().landing(g))
        };
        let (g, Some((speed, time))) = landing(&job) else { panic!("lands") };
        assert!(g == G0 && (speed - (1.0 + 0.1 * G0).sqrt()).abs() < 1e-12 && (time - (speed - 1.0) / G0).abs() < 1e-12);
        let mut own = |a: f64| {
            job.loads = vec![WireLoad::Gravity { name: "Weight".into(), acceleration_m_s2: [0.0, 3.0, a] }];
            landing(&job)
        };
        assert_eq!(own(0.0), (0.0, Some((1.0, 0.05))));
        let (g, Some((speed, _))) = own(-24.8) else { panic!("lands") };
        assert!(g == 24.8 && (speed - (1.0 + 2.0 * 24.8 * 0.05f64).sqrt()).abs() < 1e-12);
        // Pulled away from the floor it turns round on the way.
        assert_eq!(own(20.0).1, None);
    }

    /// The bound on the stable increment has less than 1% to spare, so a run asked to use all of it
    /// takes a little less.
    #[test]
    fn a_full_time_step_keeps_a_margin() {
        let run = |dt_scale: f64| {
            let mut job = impact(build_box_geometry_mm(10.0, 10.0, 10.0), crate::steel(), 0.004, 2.0, 6e-6);
            if let WireAnalysisType::DropTest { dt_scale: scale, .. } = &mut job.analysis {
                *scale = dt_scale;
            }
            FieldCraftBackend.solve(&job, &mut no_progress()).expect("solves").summary.drop_test.expect("drop summary")
        };
        let (full, most, usual) = (run(1.0), run(MAX_DT_SCALE), run(0.85));
        assert_eq!((full.increments, full.peak_von_mises_pa), (most.increments, most.peak_von_mises_pa));
        assert!(usual.increments > full.increments);
    }

    /// A corner impact goes through a few nodes: the run warns that the point-load stress is not
    /// reliable and that the elastic stress above yield is not physical. Its time step stays
    /// steady (no element is crushed: the corner element is squeezed about 2%), and the reported
    /// smallest step is a real one, not the sliver that lands the run on its end time.
    #[test]
    fn a_corner_drop_warns_about_its_point_contact_and_elastic_yield() {
        let job = corner_job(0.005, 1.2e-4);
        let out = FieldCraftBackend.solve(&job, &mut no_progress()).expect("corner drop solves");
        let d = out.summary.drop_test.clone().expect("drop summary");
        let w = &out.summary.warnings;
        // The mesh there is fine enough for the nodes beside the corner to land as well.
        let corner = w.iter().find(|w| w.contains("a sharp corner struck the floor")).unwrap_or_else(|| panic!("{w:?}"));
        assert!(corner.contains("not a reliable value") && corner.contains("round the corner"), "{corner}");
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
        assert!(corner_warning("", true).contains("plastic strain") && !corner_warning("", false).contains("plastic strain"));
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

    /// Friction can take no more than the energy of the sliding: a node that sticks to the floor loses
    /// nothing to it, however often the floor stops it again.
    #[test]
    fn friction_takes_no_more_than_the_sliding_had() {
        let mut job = edit(|s| {
            s.floor_friction = 1.0;
            s.initial_velocity_m_s = [0.3, 0.0, -ORACLE_SPEED_M_S];
        });
        job.mesh.quadratic = true;
        let out = FieldCraftBackend.solve(&job, &mut no_progress()).expect("drop test solves");
        let note = out.summary.notes.iter().find(|n| n.contains("and friction")).expect("a note on the energy");
        let share: f64 = note.split("and friction ").nth(1).and_then(|n| n.split('%').next()).and_then(|n| n.parse().ok()).expect("a percentage");
        let sliding = 100.0 * (0.3 / ORACLE_SPEED_M_S).powi(2);
        assert!(share > 0.0 && share < sliding, "friction {share}% of the blow, sliding had {sliding}%");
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
        // Reports come every fifth of a second, so the run must take a second on an idle machine too.
        let mut job = drop_block_job();
        job.mesh.target_size_m = job.mesh.target_size_m.map(|h| 0.5 * h);
        let (_, events) = crate::progress::capture::solve(&job);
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
            // Sparse samples wider than the window: the raw peak.
            (vec![0.0, 1e-3, 2e-3], vec![0.0, 12_345.0, 0.0], 1e-5),
            // Non-finite samples ignored cleanly.
            (vec![0.0, 1e-6, 2e-6, 3e-6], vec![0.0, f64::NAN, 5_000.0, 5_000.0], 2e-6),
        ];
        for (times, values, window) in cases {
            let batch = windowed_peak(&times, &values, window);
            let mut tracker = WindowedPeakTracker::new(window);
            for (&t, &v) in times.iter().zip(&values) {
                tracker.push(t, v, 0.25 * v);
            }
            let streamed = tracker.peak();
            // The plain sum has 400 instants to a window.
            assert!((streamed - batch).abs() <= 6e-3 * batch.max(1.0), "streamed={streamed} batch={batch}");
        }
        // A half sine of height 1 that lasts T has its largest mean over W about its middle:
        // sin(πW/2T)/(πW/2T). The second half of it is the part to follow, which then has half of it.
        let (lasts, window) = (1.0f64, 0.4f64);
        let mut tracker = WindowedPeakTracker::new(window);
        let steps = 5000;
        for k in 0..=2 * steps {
            let t = lasts * k as f64 / steps as f64;
            let middle = t - 0.5 * lasts / steps as f64;
            let v = if t <= lasts { (std::f64::consts::PI * middle / lasts).sin().max(0.0) } else { 0.0 };
            tracker.push(t, v, if t > 0.5 * lasts { v } else { 0.0 });
        }
        let x = std::f64::consts::PI * window / (2.0 * lasts);
        assert!((tracker.peak() - x.sin() / x).abs() < 1e-6, "{} {}", tracker.peak(), x.sin() / x);
        assert!((tracker.share - 0.5).abs() < 1e-3 && (tracker.at - 0.7).abs() < 1e-3, "{} {}", tracker.share, tracker.at);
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
