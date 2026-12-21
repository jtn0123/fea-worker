//! Phase 5D SIMP topology optimization (light-weighting).
//!
//! The classical minimum-compliance problem: find element densities `0 < ρ_e ≤ 1` that make the
//! part as stiff as possible (smallest compliance `C = fᵀu`) while keeping only a fraction of its
//! volume, `Σ ρ_e V_e ≤ v* Σ V_e`. Following M. P. Bendsøe and O. Sigmund, *Topology
//! Optimization: Theory, Methods and Applications*, Springer 2003 (§1.2–1.5):
//!
//! - **SIMP** (solid isotropic material with penalization): element `e`'s stiffness is
//!   `E(ρ_e) = E_min + ρ_e^p (E_0 − E_min)` with `E_min = 10⁻³ E_0`, so its matrix is
//!   `s_e K_e⁰` with `s_e = E(ρ_e) / E_0` and `K_e⁰` the unit-density stiffness.
//! - **Sensitivity**: `∂C/∂ρ_e = −p ρ_e^(p−1) (1 − 10⁻³) u_eᵀ K_e⁰ u_e`.
//! - **Mesh-independence filter** (Sigmund): the sensitivity *densities* `∂C/∂ρ_j / V_j` are
//!   averaged over the elements whose centroids lie within `r_min` with the linear weights
//!   `H_ej = max(0, r_min − |c_e − c_j|)`:
//!   `dĉ_e = V_e Σ_j H_ej ρ_j (∂C/∂ρ_j / V_j) / (max(ρ_e, 10⁻³) Σ_j H_ej)`. On a uniform mesh this
//!   is exactly the textbook filter; dividing by `V_j` keeps it consistent on graded tetrahedral
//!   meshes. `r_min` defaults to `1.8 h̄`, `h̄` the mean element size `V_e^(1/3)`.
//! - **Optimality criteria** update with move limit `0.2`:
//!   `ρ_e ← clamp(ρ_e √(−dĉ_e / (λ V_e)), max(ρ_e − 0.2, 10⁻³), min(ρ_e + 0.2, 1))`, the Lagrange
//!   multiplier `λ` found by bisection so the kept volume meets the target.
//!
//! With crisp edges (density filter, Heaviside projection, `β` continuation; see [`DesignMap`])
//! the optimality-criteria update runs on the design variables with per-variable move limits
//! that shrink when a variable's step reverses and grow back when it keeps its direction
//! ([`MoveLimits`]), so the sharp projection's boundary settles instead of flipping every other
//! update. Convergence is judged on the physical densities, or, at the final `β`, on a
//! compliance that has stopped improving ([`compliance_stalled`]). A run that does not settle
//! (it stalls or reaches its iteration limit) delivers its stiffest volume-feasible design at the
//! last `β` it reached when its last design is clearly less stiff ([`stiffer_iterate`]), says so,
//! and ends its compliance history at that design.
//!
//! The volume mesh, the load vector, every element's `K_e⁰`, volume and centroid, the reduced
//! (free degree of freedom) sparse pattern with a nested-dissection order, and the filter's
//! neighbour lists are built once; each iteration only re-scales the element matrices into that
//! pattern, factors it with FieldCraft's supernodal Cholesky and solves. Every sum runs in a fixed
//! order, so the result is the same bit for bit on any number of threads.
//!
//! Two optional design restrictions:
//!
//! - **Preserved regions** (`preserve_bc_regions`, on by default): every element with a node on a
//!   supported or loaded face is passive, held at `ρ = 1` throughout, so bolt pads, lugs and load
//!   faces never erode; the optimality-criteria bisection then meets the volume target with the
//!   free elements alone. Symmetry supports are cut planes, not attachments, and are not
//!   preserved. When the passive elements alone would take more than the target volume fraction
//!   less [`PASSIVE_MARGIN`] (a coarse mesh where every element touches an end face), the study
//!   warns and optimizes every element freely.
//! - **Mirror symmetry** (`symmetry_plane`): each element is paired with the element whose
//!   centroid lies nearest its centroid mirrored across the mesh's bounding-box midplane, found
//!   through the filter's grid. Elements joined through those pairs form a group (on a mesh that
//!   is not itself symmetric a pairing need not be mutual, so a group may hold more than two),
//!   and every group shares one filtered sensitivity per unit volume and one density, its
//!   volume-weighted mean over its free elements, before the volume is checked. Each element
//!   then has exactly its mirror's density, and the averaging keeps each group's volume.
//!
//! Outputs: a multi-frame `FXSF` surface field (up to [`MAX_FRAMES`] evenly spaced iterations,
//! always the first and the delivered one, labelled `"iter k"` and `"final"`) carrying
//! [`FIELD_DENSITY`] (node-averaged, volume-weighted density), `disp_mag` and `von_mises_avg`
//! (the density-scaled stress `s_e σ⁰`), the `FXVF` section-cut field of the final design with the
//! same fields, and optionally the volume VTU with `density` point and `Density_elem` cell data.

#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unimplemented, clippy::todo, clippy::unreachable)]
#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use fieldcraft_fem::DofKind;
use fieldcraft_fem::element::extrapolation;
use fieldcraft_mesh::tet::QualityMesh;
use fieldcraft_solver::cholesky::{Factor, FactorError, UpperColumns};
use fieldcraft_solver::sparse::NodeGraph;
use fieldcraft_solver::system::{Kernel, Mesh};
use fieldcraft_solver::{ElementStress, Limits, StaticResult, Stats};
use fx_sim_wire::{
    FIELD_DENSITY, FIELD_DENSITY_FILTERED, FieldLocation, SurfaceFrame, TOPOLOGY_PROJECTION_BETA_MAX, TOPOLOGY_PROJECTION_ETA,
    TOPOLOGY_THICKNESS_TO_RADIUS, WireConstraint, WireJob, WireLoad, WireStage, WireSymmetryAxis, WireTopologySummary,
};

use crate::assembly::Assembly;
use crate::errors::WorkerError;
use crate::{
    Prepared, ProgressSink, STATIC_STEP, SolveOutput, SurfaceMesh, Timing, active_constraints, active_loads, scalar_field, solver_limits,
    static_frame, static_results, supports, validate_job, volume_field, vtu,
};

/// Owner of the study's errors.
pub const OWNER: &str = "topology optimization";
/// `E_min / E_0`: the stiffness ratio of a void element, keeping the matrix positive definite.
const E_MIN_RATIO: f64 = 1e-3;
/// Largest density change of one element in one optimality-criteria update.
const MOVE_LIMIT: f64 = 0.2;
/// Lowest density an element can take.
const RHO_MIN: f64 = 1e-3;
/// The design has converged when no (physical) density changes by more than this in one update...
const CHANGE_TOLERANCE: f64 = 0.01;
/// ...after at least this many updates.
const MIN_ITERATIONS: u32 = 3;
/// Most surface frames (iteration snapshots) the result carries.
pub const MAX_FRAMES: usize = 10;
/// The automatic filter radius as a multiple of the mean element size `h = V_e^(1/3)`.
///
/// `h` is the tetrahedral counterpart of the element width of the textbook filter radius
/// (`r_min ≈ 1.5–3` elements on a grid): neighbouring tetrahedron centroids lie about `0.4 ×`
/// an edge apart, so a radius in edge lengths would reach over four or five element layers and
/// blur a coarse mesh's design grey. For a regular tetrahedron `h ≈ 0.49 ×` its edge.
const FILTER_SIZE_FACTOR: f64 = 1.8;
/// Relative width of the Lagrange multiplier bracket at which the bisection stops.
const BISECTION_TOLERANCE: f64 = 1e-6;
/// Most bisection (and bracket-growing) steps of one update.
const MAX_BISECTIONS: usize = 200;
/// Most element-matrix entries kept in memory (8 bytes each, plus a 4-byte scatter slot).
const MAX_ELEMENT_ENTRIES: usize = 50_000_000;
/// Most filter neighbour pairs kept in memory.
const MAX_FILTER_PAIRS: usize = 100_000_000;
/// Elements per parallel task.
const GRAIN: usize = 64;
/// Upper-triangle matrix slots assembled per parallel task.
const ASSEMBLE_CHUNK: usize = 4096;
/// Stack buffer capacity for element displacement vectors (Tet4 = 12, Tet10 = 30 DOFs).
const STACK_ELEM_DOFS: usize = 30;
/// Minimum wall time between intermediate per-iteration progress emissions.
const PROGRESS_MIN_INTERVAL: Duration = Duration::from_millis(150);
/// A scatter slot of an entry that couples a prescribed degree of freedom.
const NOT_FREE: u32 = u32::MAX;
/// `|n_k|` above which a symmetry plane normal is taken as the axis `k`.
const AXIS_ALIGNED: f64 = 1.0 - 1e-9;
/// The passive (preserved) elements must leave at least this volume fraction below the target
/// for the free elements to optimize; otherwise every element is optimized freely.
const PASSIVE_MARGIN: f64 = 0.02;
/// Most grid rings searched around a mirrored centroid for its nearest element.
const MAX_MIRROR_RINGS: i64 = 64;
/// Doublings of the projection sharpness from `β = 1` to [`TOPOLOGY_PROJECTION_BETA_MAX`].
const BETA_DOUBLINGS: u32 = 6;
/// Share of the iteration limit over which the continuation raises `β` to its cap, leaving the
/// rest for the sharp design to settle.
const CONTINUATION_SHARE: f64 = 0.6;
/// Largest design-variable change of one crisp-edge update.
const CRISP_MOVE_LIMIT: f64 = 0.1;
/// Factor on a crisp-edge variable's move limit when its step reverses direction...
const MOVE_SHRINK: f64 = 0.7;
/// ...and when it keeps its direction (up to [`CRISP_MOVE_LIMIT`]).
const MOVE_GROW: f64 = 1.2;
/// Smallest move limit of a crisp-edge variable: a hundredth of [`CHANGE_TOLERANCE`]. The
/// projection's steepest slope at `β = 64` is about `32` (see [`MoveLimits`]), so a variable damped
/// to this limit moves its physical density by at most `0.0032`, under the convergence test.
const MIN_MOVE_LIMIT: f64 = 0.01 * CHANGE_TOLERANCE;
/// Updates at the final sharpness over which a crisp-edge design's compliance is compared...
const STALL_WINDOW: u32 = 5;
/// ...and the relative spread `(max − min) / C` below which it has stopped improving.
const STALL_TOLERANCE: f64 = 1e-3;
/// An unconverged crisp-edge run delivers its stiffest sharp iterate instead of its last one when
/// the last is more than this relatively less stiff.
const BEST_ITERATE_MARGIN: f64 = 0.005;

/// The settings of a topology optimization study.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TopologySettings {
    pub volume_fraction: f64,
    pub penalty: f64,
    pub filter_radius_m: f64,
    pub max_iterations: u32,
    /// Hold the elements touching supported or loaded faces at `ρ = 1`.
    pub preserve_bc_regions: bool,
    /// Make the design mirror-symmetric across the bounding-box midplane normal to this axis.
    pub symmetry_plane: Option<WireSymmetryAxis>,
    /// Density filter and Heaviside projection with β-continuation (crisp solid/void edges).
    pub crisp_edges: bool,
    /// Minimum member thickness in metres (`0` = none).
    pub min_member_thickness_m: f64,
}

impl TopologySettings {
    /// Checks the settings' ranges.
    pub fn validate(&self) -> Result<(), WorkerError> {
        let bad = |message: String, hint: &str| Err(WorkerError::invalid_hint(Some(OWNER), message, hint));
        if !(self.volume_fraction.is_finite() && self.volume_fraction > 0.05 && self.volume_fraction <= 0.95) {
            return bad(
                format!("the target volume fraction must lie in (0.05, 0.95], got {}", self.volume_fraction),
                "Keep between 5% and 95% of the part's volume (0.40 keeps 40%).",
            );
        }
        if !(self.penalty.is_finite() && (1.0..=5.0).contains(&self.penalty)) {
            return bad(format!("the SIMP penalty must lie in [1, 5], got {}", self.penalty), "Use a penalty of 3, the usual choice.");
        }
        if !(self.filter_radius_m.is_finite() && self.filter_radius_m >= 0.0) {
            return bad(
                format!("the filter radius must be a finite length of 0 m or more, got {}", self.filter_radius_m),
                "Give the filter radius in metres, or 0 to pick it from the mesh size.",
            );
        }
        if !(1..=100).contains(&self.max_iterations) {
            return bad(format!("the iteration limit must lie in 1..=100, got {}", self.max_iterations), "Use 25 iterations, the default.");
        }
        if !(self.min_member_thickness_m.is_finite() && self.min_member_thickness_m >= 0.0) {
            return bad(
                format!("the minimum member thickness must be a finite length of 0 m or more, got {}", self.min_member_thickness_m),
                "Give the thinnest wall or strut you can make in metres (0.003 is 3 mm), or 0 for no minimum.",
            );
        }
        Ok(())
    }

    /// Checks the minimum member thickness against the part: a member must fit inside its
    /// cross-section, the middle one of its bounding box's three extents.
    pub fn validate_against_part(&self, positions_m: &[[f64; 3]]) -> Result<(), WorkerError> {
        let t = self.min_member_thickness_m;
        if t <= 0.0 {
            return Ok(());
        }
        let mut extents = [0, 1, 2].map(|a| {
            let (lo, hi) = positions_m
                .iter()
                .filter_map(|p| p.get(a).copied())
                .filter(|x| x.is_finite())
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), x| (l.min(x), h.max(x)));
            if hi >= lo { hi - lo } else { 0.0 }
        });
        extents.sort_by(f64::total_cmp);
        let across = extents[1];
        if t >= across {
            return Err(WorkerError::invalid_hint(
                Some(OWNER),
                format!(
                    "the minimum member thickness {:.1} mm is as large as the part, which is only {:.1} mm across: no layout could leave material out",
                    t * 1e3,
                    across * 1e3
                ),
                "Use a minimum thickness well below the part's size (a third of it or less), or 0 for no minimum.",
            ));
        }
        Ok(())
    }

    /// The filter radius for a mesh whose automatic radius is `auto_m`: the study's radius (or the
    /// automatic one), raised to the minimum member thickness's.
    fn filter_radius(&self, auto_m: f64) -> f64 {
        let base = if self.filter_radius_m > 0.0 { self.filter_radius_m } else { auto_m };
        base.max(TOPOLOGY_THICKNESS_TO_RADIUS * self.min_member_thickness_m)
    }
}

/// The checks of a topology optimization study before meshing: its settings, a single solid
/// body, at least one load and support, loads that do not depend on the design (no gravity or
/// spin) and supports that hold fixed directions, then every static study's checks.
pub fn validate_topology_job(job: &WireJob, asm: &Assembly<'_>, settings: &TopologySettings) -> Result<(), WorkerError> {
    settings.validate()?;
    settings.validate_against_part(&asm.geometry.positions_m)?;
    if asm.is_multi() || !job.ties.is_empty() {
        return Err(WorkerError::invalid_hint(
            Some(OWNER),
            "topology optimization works on a single solid body, not on an assembly",
            "Optimize one body on its own; hold it where it meets the other parts.",
        ));
    }
    validate_job(job, asm)?;
    let loads = active_loads(job);
    if loads.is_empty() {
        return Err(WorkerError::invalid_hint(
            Some(OWNER),
            "a topology optimization needs at least one load",
            "Add the forces or pressures the part must carry.",
        ));
    }
    for l in loads {
        if matches!(l, WireLoad::Gravity { .. } | WireLoad::Centrifugal { .. }) {
            return Err(WorkerError::invalid_hint(
                Some(l.name()),
                "gravity and spin loads change with the design and cannot drive a topology optimization yet",
                "Remove the gravity or centrifugal load, or replace it with forces on faces.",
            ));
        }
    }
    let constraints = active_constraints(job);
    if constraints.is_empty() {
        return Err(WorkerError::invalid_hint(
            Some(OWNER),
            "a topology optimization needs at least one support",
            "Add the supports that hold the part.",
        ));
    }
    for c in constraints {
        match c {
            WireConstraint::Fixed { .. } | WireConstraint::Symmetry { .. } => {}
            WireConstraint::Displacement { values_m, .. } => {
                if values_m.iter().flatten().any(|v| *v != 0.0) {
                    return Err(WorkerError::invalid_hint(
                        Some(c.name()),
                        "a topology optimization holds supports in place; prescribed displacements must be zero",
                        "Set the prescribed displacements to 0, or replace them with forces.",
                    ));
                }
            }
            WireConstraint::Frictionless { .. } | WireConstraint::Cylindrical { .. } | WireConstraint::Temperature { .. } => {
                return Err(WorkerError::invalid_hint(
                    Some(c.name()),
                    "a topology optimization supports fixed, displacement (zero) and symmetry supports only",
                    "Replace the frictionless or cylindrical support with a fixed or displacement support.",
                ));
            }
        }
    }
    Ok(())
}

/// One design element with its stiffness terms (global upper position, value), built in parallel.
type BuiltElement = (DesignElement, Vec<(u32, f64)>);

/// One element of the optimization: its global degrees of freedom, unit-density upper-triangle
/// stiffness, volume and centroid.
struct DesignElement {
    /// Index of the element in [`Mesh::elements`] (label order).
    index: usize,
    dofs: Vec<usize>,
    /// Packed upper triangle of `K_e⁰` (`0 ≤ a ≤ b < n`, row-major, `n(n + 1)/2` entries).
    ke_upper: Vec<f64>,
    volume: f64,
    centroid: [f64; 3],
}

/// The reduced (free degree of freedom) system's fixed upper-triangle structure.
struct Reduced {
    /// Free equation of each degree of freedom (`usize::MAX` when prescribed).
    eq_of_dof: Vec<usize>,
    neq: usize,
    /// Upper-triangle column pattern (`val` zeroed; cloned once into [`SolveWorkspace`]).
    upper: UpperColumns,
}

/// Gather map from elements' upper-triangle stiffness entries into [`UpperColumns::val`].
///
/// For each upper-triangle slot `s`, `elem[ptr[s]..ptr[s + 1]]` lists every contributing element
/// in ascending element index order alongside its unit-density stiffness contribution `val[...]`.
/// Assembling each slot independently therefore accumulates in exact element order, making
/// parallel assembly bit-for-bit identical across any thread count.
struct UpperGather {
    ptr: Vec<usize>,
    elem: Vec<u32>,
    val: Vec<f64>,
}

/// Reusable per-solve workspace across topology optimization iterations.
struct SolveWorkspace {
    upper: UpperColumns,
    gather: UpperGather,
    rhs_reduced: Vec<f64>,
    q: Vec<f64>,
    scales: Vec<f64>,
}

impl SolveWorkspace {
    fn new(reduced: &Reduced, gather: UpperGather, f: &[f64], n_elements: usize) -> Self {
        let mut rhs_reduced = vec![0.0; reduced.neq];
        for (dof, &eq) in reduced.eq_of_dof.iter().enumerate() {
            if let Some(slot) = rhs_reduced.get_mut(eq) {
                *slot = f.get(dof).copied().unwrap_or(0.0);
            }
        }
        SolveWorkspace { upper: reduced.upper.clone(), gather, rhs_reduced, q: vec![0.0; reduced.neq], scales: vec![0.0; n_elements] }
    }
}

/// One kept iteration: its design and displacements.
struct Snapshot {
    iteration: u32,
    rho: Vec<f64>,
    u: Vec<f64>,
    /// The crisp-edge design variables (empty without crisp edges) and their sharpness `β`.
    design: Vec<f64>,
    beta: f64,
}

/// The stiffest volume-feasible crisp-edge design at the run's current sharpness (since `β` last
/// rose).
struct BestIterate {
    iteration: u32,
    rho: Vec<f64>,
    x: Vec<f64>,
    solved: Solved,
}

/// Whether the last `window + 1` compliances lie within [`STALL_TOLERANCE`] of the latest: the
/// spread `max − min` over the window, not a difference of two values, so a design flipping
/// between two states never passes.
fn compliance_stalled(history: &[f64], window: u32) -> bool {
    let n = window as usize + 1;
    let Some(tail) = history.len().checked_sub(n).and_then(|start| history.get(start..)) else {
        return false;
    };
    let (lo, hi) = tail.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &c| (lo.min(c), hi.max(c)));
    let last = tail.last().copied().unwrap_or(f64::NAN);
    last.is_finite() && last > 0.0 && hi - lo <= STALL_TOLERANCE * last
}

/// How a crisp-edge or grey-edged run ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RunEnd {
    /// No physical density changed by [`CHANGE_TOLERANCE`] or more: the design has settled.
    Settled,
    /// The compliance stopped changing at the final sharpness ([`compliance_stalled`]) while the
    /// densities still moved: it may have plateaued above an earlier design's.
    Stalled,
    /// The iteration limit cut the run off.
    IterationLimit,
}

/// The best iterate a run delivers instead of its last design `last` (iteration `iterations`):
/// only when the run did not settle (it stalled or hit its iteration limit) and the last design is
/// more than [`BEST_ITERATE_MARGIN`] less stiff, so a run that is still improving keeps its latest,
/// most settled design, and a settled one keeps the design it settled on.
fn stiffer_iterate(end: RunEnd, iterations: u32, last: &Solved, best: Option<BestIterate>) -> Option<BestIterate> {
    let margin = best_iterate_margin();
    best.filter(|b| end != RunEnd::Settled && b.iteration != iterations && last.compliance > (1.0 + margin) * b.solved.compliance)
}

#[cfg(test)]
thread_local! {
    /// A test's replacement for [`BEST_ITERATE_MARGIN`], so a whole run can be made to deliver an
    /// earlier iterate (the adaptive move limits leave few real runs that need it).
    static TEST_BEST_ITERATE_MARGIN: std::cell::Cell<Option<f64>> = const { std::cell::Cell::new(None) };
}

/// [`BEST_ITERATE_MARGIN`], or a test's replacement for it.
fn best_iterate_margin() -> f64 {
    #[cfg(test)]
    if let Some(m) = TEST_BEST_ITERATE_MARGIN.with(std::cell::Cell::get) {
        return m;
    }
    BEST_ITERATE_MARGIN
}

/// At most [`MAX_FRAMES`] − 1 evenly spaced iterations (every `stride`-th, the stride doubling
/// whenever the list fills up), iteration 0 always among them.
struct Snapshots {
    stride: u32,
    kept: Vec<Snapshot>,
}

impl Snapshots {
    fn offer(&mut self, iteration: u32, rho: &[f64], u: &[f64], design: &[f64], beta: f64) {
        if !iteration.is_multiple_of(self.stride) {
            return;
        }
        self.kept.push(Snapshot { iteration, rho: rho.to_vec(), u: u.to_vec(), design: design.to_vec(), beta });
        if self.kept.len() > MAX_FRAMES - 1 {
            self.stride = self.stride.saturating_mul(2);
            let stride = self.stride;
            self.kept.retain(|s| s.iteration.is_multiple_of(stride));
        }
    }
}

/// `E(ρ) / E_0`.
fn stiffness_scale(rho: f64, penalty: f64) -> f64 {
    E_MIN_RATIO + rho.powf(penalty) * (1.0 - E_MIN_RATIO)
}

fn element_error(label: u32, e: fieldcraft_fem::Error) -> WorkerError {
    WorkerError::Solver(fieldcraft_solver::Error::element(label, e))
}

fn limit(message: String) -> WorkerError {
    WorkerError::Solver(fieldcraft_solver::Error::Limit(message))
}

fn factor_error(e: FactorError) -> WorkerError {
    match e {
        FactorError::NotPositiveDefinite { .. } | FactorError::Singular { .. } => WorkerError::Solver(fieldcraft_solver::Error::Singular(
            "the stiffness matrix of the design is singular; check that the supports hold the part".into(),
        )),
        FactorError::TooLarge { entries, limit: max } => {
            limit(format!("the factorization needs {entries} entries; the limit is {max} entries (use a larger element size or linear elements)"))
        }
        FactorError::OutOfMemory { entries } => limit(format!("the memory for a factor of {entries} entries could not be had")),
        FactorError::Cancelled => WorkerError::Cancelled,
        FactorError::Internal(m) => WorkerError::Internal(format!("factorization: {m}")),
    }
}

/// The 0-based mesh nodes on each global B-rep face of the volume mesh.
fn face_nodes(qmesh: &QualityMesh) -> Result<BTreeMap<u32, Vec<u32>>, WorkerError> {
    let kind_faces = qmesh.kind.faces();
    let mut out: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    for b in &qmesh.boundary {
        let Some(ef) = b.element_face() else { continue };
        let (Some(conn), Some(slots)) = (qmesh.elements.get(b.tet as usize), kind_faces.get(usize::from(ef).wrapping_sub(1))) else {
            return Err(WorkerError::Internal(format!("boundary face {ef} of element {} is outside the mesh", b.tet + 1)));
        };
        let list = out.entry(b.face).or_default();
        for &slot in *slots {
            list.push(conn.get(slot).copied().ok_or_else(|| WorkerError::Internal(format!("element {} has no node slot {slot}", b.tet + 1)))?);
        }
    }
    for list in out.values_mut() {
        list.sort_unstable();
        list.dedup();
    }
    Ok(out)
}

/// Which degrees of freedom the supports hold (`true` = prescribed to zero).
fn prescribed_dofs(job: &WireJob, qmesh: &QualityMesh, mesh: &Mesh) -> Result<Vec<bool>, WorkerError> {
    let asm = Assembly::new(job);
    let by_face = face_nodes(qmesh)?;
    let mut fixed = vec![false; mesh.dofs()];
    const KINDS: [DofKind; 3] = [DofKind::Ux, DofKind::Uy, DofKind::Uz];
    for c in active_constraints(job) {
        let name = c.name();
        let fids = asm.resolve(name, &c.resolved_face_refs())?;
        let held: [bool; 3] = match c {
            WireConstraint::Fixed { .. } => [true; 3],
            WireConstraint::Displacement { values_m, .. } => values_m.map(|v| v.is_some()),
            WireConstraint::Symmetry { normal, .. } => {
                let n = supports::symmetry_normal(&asm.geometry, name, &fids, *normal)?;
                let axis = n.iter().position(|c| c.abs() >= AXIS_ALIGNED).ok_or_else(|| {
                    WorkerError::invalid_hint(
                        Some(name),
                        "a topology optimization takes symmetry planes normal to X, Y or Z only",
                        "Align the symmetry plane with a coordinate plane, or model the whole part.",
                    )
                })?;
                [axis == 0, axis == 1, axis == 2]
            }
            WireConstraint::Frictionless { .. } | WireConstraint::Cylindrical { .. } | WireConstraint::Temperature { .. } => {
                return Err(WorkerError::invalid(Some(name), "this support cannot hold a topology optimization"));
            }
        };
        for fid in fids {
            let nodes = by_face.get(&fid).ok_or_else(|| WorkerError::EmptyBoundaryFace { owner: name.to_string(), face: asm.face_label(fid) })?;
            for &n in nodes {
                let slot = mesh.node(n + 1).ok_or_else(|| WorkerError::Internal(format!("mesh node {n} has no solver node")))?;
                for (kind, _) in KINDS.iter().zip(held).filter(|(_, h)| *h) {
                    let dof = mesh.dof(slot, *kind)?;
                    if let Some(f) = fixed.get_mut(dof) {
                        *f = true;
                    }
                }
            }
        }
    }
    Ok(fixed)
}

/// Per solver node slot: `true` when the node lies on a face that a (non-symmetry) support holds
/// or a load acts on: the regions a topology optimization preserves.
fn bc_region_slots(job: &WireJob, qmesh: &QualityMesh, mesh: &Mesh) -> Result<Vec<bool>, WorkerError> {
    let asm = Assembly::new(job);
    let by_face = face_nodes(qmesh)?;
    let mut faces: Vec<(&str, Vec<u32>)> = Vec::new();
    for c in active_constraints(job) {
        // A symmetry plane is a cut through the part, not an attachment worth keeping.
        if matches!(c, WireConstraint::Symmetry { .. }) {
            continue;
        }
        faces.push((c.name(), asm.resolve(c.name(), &c.resolved_face_refs())?));
    }
    for l in active_loads(job) {
        faces.push((l.name(), asm.resolve(l.name(), &l.resolved_face_refs())?));
    }
    let mut on = vec![false; mesh.labels.len()];
    for (name, fids) in faces {
        for fid in fids {
            let nodes = by_face.get(&fid).ok_or_else(|| WorkerError::EmptyBoundaryFace { owner: name.to_string(), face: asm.face_label(fid) })?;
            for &n in nodes {
                let slot = mesh.node(n + 1).ok_or_else(|| WorkerError::Internal(format!("mesh node {n} has no solver node")))?;
                if let Some(flag) = on.get_mut(slot) {
                    *flag = true;
                }
            }
        }
    }
    Ok(on)
}

/// Per design element: `true` when one of its nodes is in `slots` (see [`bc_region_slots`]).
fn passive_elements(mesh: &Mesh, elements: &[DesignElement], slots: &[bool]) -> Vec<bool> {
    elements.iter().map(|e| mesh.elements.get(e.index).is_some_and(|el| el.nodes.iter().any(|&n| slots.get(n).copied().unwrap_or(false)))).collect()
}

/// The free equations in nested-dissection order and the reduced upper-triangle column pattern
/// (column `k` holds rows `r ≤ k` in ascending order).
fn reduced_pattern(mesh: &Mesh, fixed: &[bool]) -> Result<Reduced, WorkerError> {
    let nodes = mesh.labels.len();
    let graph = NodeGraph::new(nodes, mesh.elements.iter().map(|e| e.nodes.as_slice()));
    let order = fieldcraft_solver::ordering::fill_reducing_order(&mesh.xyz, &graph.adjacency);
    const KINDS: [DofKind; 3] = [DofKind::Ux, DofKind::Uy, DofKind::Uz];
    let mut eq_of_dof = vec![usize::MAX; mesh.dofs()];
    let mut neq = 0usize;
    for &node in &order {
        for kind in KINDS {
            let dof = mesh.dof(node, kind)?;
            if !fixed.get(dof).copied().unwrap_or(true)
                && let Some(slot) = eq_of_dof.get_mut(dof)
            {
                *slot = neq;
                neq += 1;
            }
        }
    }
    if neq == 0 {
        return Err(WorkerError::invalid(Some(OWNER), "every degree of freedom is held; there is nothing to optimize"));
    }
    let mut cols_by_eq: Vec<Vec<usize>> = vec![Vec::new(); neq];
    for (a, adjacent) in graph.adjacency.iter().enumerate() {
        let mut cols = Vec::with_capacity(adjacent.len() * 3);
        for &b in adjacent {
            for kind in KINDS {
                let eq = eq_of_dof.get(mesh.dof(b, kind)?).copied().unwrap_or(usize::MAX);
                if eq != usize::MAX {
                    cols.push(eq);
                }
            }
        }
        cols.sort_unstable();
        for kind in KINDS {
            let eq = eq_of_dof.get(mesh.dof(a, kind)?).copied().unwrap_or(usize::MAX);
            if let Some(col) = cols_by_eq.get_mut(eq) {
                let end = cols.partition_point(|&r| r <= eq);
                col.extend_from_slice(cols.get(..end).unwrap_or_default());
            }
        }
    }
    let total: usize = cols_by_eq.iter().map(Vec::len).sum();
    if total >= NOT_FREE as usize {
        return Err(limit(format!("the stiffness matrix has {total} upper-triangle entries, more than a topology optimization handles")));
    }
    let mut ptr = Vec::with_capacity(neq + 1);
    ptr.push(0usize);
    let mut idx = Vec::with_capacity(total);
    for col in cols_by_eq {
        idx.extend_from_slice(&col);
        ptr.push(idx.len());
    }
    let val = vec![0.0; idx.len()];
    Ok(Reduced { eq_of_dof, neq, upper: UpperColumns { n: neq, ptr, idx, val } })
}

/// Every element's compact upper-triangle unit-density stiffness, volume, centroid and the
/// deterministic gather map into [`UpperColumns::val`].
fn design_elements(mesh: &Mesh, reduced: &Reduced) -> Result<(Vec<DesignElement>, UpperGather), WorkerError> {
    let entries: usize = mesh.elements.iter().map(|e| (3 * e.nodes.len()).pow(2)).sum();
    if entries > MAX_ELEMENT_ENTRIES {
        return Err(limit(format!(
            "the element matrices hold {entries} numbers (limit {MAX_ELEMENT_ENTRIES}); use a coarser mesh or linear elements for the topology optimization"
        )));
    }
    let upper = &reduced.upper;
    let position = |ei: usize, ej: usize| -> u32 {
        let (row, col) = if ei <= ej { (ei, ej) } else { (ej, ei) };
        let (a, b) = (upper.ptr.get(col).copied().unwrap_or(0), upper.ptr.get(col + 1).copied().unwrap_or(0));
        upper.idx.get(a..b).and_then(|rows| rows.binary_search(&row).ok()).and_then(|k| u32::try_from(a + k).ok()).unwrap_or(NOT_FREE)
    };
    const KINDS: [DofKind; 3] = [DofKind::Ux, DofKind::Uy, DofKind::Uz];
    let built: Vec<Result<BuiltElement, WorkerError>> = fieldcraft_parallel::map_grained(mesh.elements.len(), GRAIN, |index| {
        let e = mesh.elements.get(index).ok_or_else(|| WorkerError::Internal("element index".into()))?;
        let kernel = e.kernel()?;
        let Kernel::Solid(solid) = &kernel else {
            return Err(WorkerError::invalid(Some(OWNER), format!("element {} is not a solid", e.label)));
        };
        let k = kernel.stiffness(&e.d).map_err(|err| element_error(e.label, err))?;
        let volume = solid.volume().map_err(|err| element_error(e.label, err))?;
        let n = 3 * e.nodes.len();
        if k.n != n || k.data.len() != n * n {
            return Err(WorkerError::Internal(format!("element {} has a {}×{} stiffness for {n} unknowns", e.label, k.n, k.n)));
        }
        let mut dofs = Vec::with_capacity(n);
        for &node in &e.nodes {
            for kind in KINDS {
                dofs.push(mesh.dof(node, kind)?);
            }
        }
        let corners = e.xyz.get(..4).ok_or_else(|| WorkerError::Internal(format!("element {} has fewer than four nodes", e.label)))?;
        let mut centroid = [0.0; 3];
        for p in corners {
            for (c, x) in centroid.iter_mut().zip(p) {
                *c += x / 4.0;
            }
        }
        let tri_len = n * (n + 1) / 2;
        let mut ke_upper = Vec::with_capacity(tri_len);
        let mut terms = Vec::with_capacity(tri_len);
        for (a, &da) in dofs.iter().enumerate() {
            let ea = reduced.eq_of_dof.get(da).copied().unwrap_or(usize::MAX);
            for (b_off, &db) in dofs.get(a..).unwrap_or_default().iter().enumerate() {
                let b = a + b_off;
                let kij = k.data.get(a * n + b).copied().unwrap_or(0.0);
                ke_upper.push(kij);
                if ea == usize::MAX {
                    continue;
                }
                let eb = reduced.eq_of_dof.get(db).copied().unwrap_or(usize::MAX);
                if eb == usize::MAX {
                    continue;
                }
                let slot = position(ea, eb);
                if slot != NOT_FREE {
                    let contrib = if b_off > 0 && ea == eb { 2.0 * kij } else { kij };
                    terms.push((slot, contrib));
                }
            }
        }
        if !(volume.is_finite() && volume > 0.0) {
            return Err(WorkerError::MeshQuality(format!("element {} has volume {volume}", e.label)));
        }
        Ok((DesignElement { index, dofs, ke_upper, volume, centroid }, terms))
    });
    let built: Vec<(DesignElement, Vec<(u32, f64)>)> = built.into_iter().collect::<Result<_, _>>()?;
    let nnz = upper.idx.len();
    let mut counts = vec![0usize; nnz];
    for (_, terms) in &built {
        for &(slot, _) in terms {
            if let Some(c) = counts.get_mut(slot as usize) {
                *c += 1;
            }
        }
    }
    let mut ptr = Vec::with_capacity(nnz + 1);
    ptr.push(0usize);
    let mut total = 0usize;
    for &c in &counts {
        total += c;
        ptr.push(total);
    }
    let mut cursor = ptr.get(..nnz).unwrap_or_default().to_vec();
    let mut elem = vec![0u32; total];
    let mut val = vec![0.0; total];
    let mut elements = Vec::with_capacity(built.len());
    for (e_idx, (el, terms)) in built.into_iter().enumerate() {
        let e_u32 = u32::try_from(e_idx).map_err(|_| limit(format!("too many elements ({e_idx}) for topology optimization")))?;
        for (slot, kij) in terms {
            if let Some(pos) = cursor.get_mut(slot as usize) {
                let at = *pos;
                *pos += 1;
                if let (Some(edst), Some(vdst)) = (elem.get_mut(at), val.get_mut(at)) {
                    *edst = e_u32;
                    *vdst = kij;
                }
            }
        }
        elements.push(el);
    }
    Ok((elements, UpperGather { ptr, elem, val }))
}

/// The mean element size `h = V_e^(1/3)` of the mesh.
fn mean_element_size(elements: &[DesignElement]) -> f64 {
    if elements.is_empty() {
        return 0.0;
    }
    elements.iter().map(|e| e.volume.cbrt()).sum::<f64>() / elements.len() as f64
}

/// The element centroids binned in a uniform grid of cell size `r`: the filter's neighbour search
/// and the mirror-symmetry pairing.
struct CentroidGrid {
    r: f64,
    cells: BTreeMap<[i64; 3], Vec<usize>>,
}

impl CentroidGrid {
    fn new(elements: &[DesignElement], r: f64) -> Self {
        let mut grid = CentroidGrid { r, cells: BTreeMap::new() };
        for (j, e) in elements.iter().enumerate() {
            let key = grid.cell(e.centroid);
            grid.cells.entry(key).or_default().push(j);
        }
        grid
    }

    fn cell(&self, c: [f64; 3]) -> [i64; 3] {
        c.map(|x| (x / self.r).floor() as i64)
    }

    /// The element whose centroid lies nearest `p` (lowest index on a tie), searching rings of
    /// cells outwards until one more ring cannot hold a nearer centroid.
    fn nearest(&self, elements: &[DesignElement], p: [f64; 3]) -> Option<usize> {
        let [cx, cy, cz] = self.cell(p);
        let mut best: Option<(f64, usize)> = None;
        for ring in 0..=MAX_MIRROR_RINGS {
            for dx in -ring..=ring {
                for dy in -ring..=ring {
                    for dz in -ring..=ring {
                        if dx.abs().max(dy.abs()).max(dz.abs()) != ring {
                            continue;
                        }
                        let Some(list) = self.cells.get(&[cx + dx, cy + dy, cz + dz]) else { continue };
                        for &j in list {
                            let Some(o) = elements.get(j) else { continue };
                            let d2 = p.iter().zip(&o.centroid).map(|(a, b)| (a - b) * (a - b)).sum::<f64>();
                            if best.is_none_or(|(bd, bj)| d2 < bd || (d2 == bd && j < bj)) {
                                best = Some((d2, j));
                            }
                        }
                    }
                }
            }
            // Every centroid outside the searched block lies at least `ring · r` away.
            if let Some((d2, _)) = best
                && d2.sqrt() <= ring as f64 * self.r
            {
                break;
            }
        }
        best.map(|(_, j)| j)
    }
}

/// Per element: the element nearest its centroid mirrored across the mesh's bounding-box
/// midplane normal to `axis` (itself when nothing is found).
fn mirror_map(elements: &[DesignElement], grid: &CentroidGrid, points: &[[f64; 3]], axis: usize) -> Vec<usize> {
    let (lo, hi) = points.iter().filter_map(|p| p.get(axis).copied()).fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), x| (a.min(x), b.max(x)));
    let mid = 0.5 * (lo + hi);
    fieldcraft_parallel::map_grained(elements.len(), GRAIN, |e| {
        let Some(el) = elements.get(e) else { return e };
        let mut p = el.centroid;
        if let Some(c) = p.get_mut(axis) {
            *c = 2.0 * mid - *c;
        }
        if !mid.is_finite() {
            return e;
        }
        grid.nearest(elements, p).unwrap_or(e)
    })
}

/// The mirror groups: per element, the lowest element index joined to it through `mirror`
/// (union–find over the pairs `e – mirror[e]`).
fn mirror_groups(mirror: &[usize]) -> Vec<usize> {
    let mut parent: Vec<usize> = (0..mirror.len()).collect();
    fn root(parent: &mut [usize], mut e: usize) -> usize {
        let mut r = e;
        while let Some(&p) = parent.get(r) {
            if p == r {
                break;
            }
            r = p;
        }
        // Path compression.
        while let Some(&p) = parent.get(e) {
            if p == r {
                break;
            }
            if let Some(slot) = parent.get_mut(e) {
                *slot = r;
            }
            e = p;
        }
        r
    }
    for (e, &m) in mirror.iter().enumerate() {
        if m >= mirror.len() {
            continue;
        }
        let (a, b) = (root(&mut parent, e), root(&mut parent, m));
        let (lo, hi) = (a.min(b), a.max(b));
        if let Some(slot) = parent.get_mut(hi) {
            *slot = lo;
        }
    }
    (0..mirror.len()).map(|e| root(&mut parent, e)).collect()
}

/// Every mirror group's members that `keep` share one value per unit volume: with `extensive`
/// (sensitivities, which scale with an element's volume) `x_e ← V_e Σx / ΣV`, otherwise
/// (densities) the volume-weighted mean `x_e ← Σ V x / ΣV`. Others keep their value.
fn symmetrize(x: &[f64], groups: &[usize], elements: &[DesignElement], keep: impl Fn(usize) -> bool, extensive: bool) -> Vec<f64> {
    let mut sum = vec![0.0; x.len()];
    let mut volume = vec![0.0; x.len()];
    for (e, (&v, el)) in x.iter().zip(elements).enumerate() {
        if !keep(e) {
            continue;
        }
        let Some(&g) = groups.get(e) else { continue };
        if let (Some(s), Some(w)) = (sum.get_mut(g), volume.get_mut(g)) {
            *s += if extensive { v } else { el.volume * v };
            *w += el.volume;
        }
    }
    x.iter()
        .zip(elements)
        .enumerate()
        .map(|(e, (&v, el))| {
            let g = groups.get(e).copied().unwrap_or(e);
            let (s, w) = (sum.get(g).copied().unwrap_or(0.0), volume.get(g).copied().unwrap_or(0.0));
            let shared = keep(e) && w > 0.0;
            if !shared {
                return v;
            }
            if extensive { el.volume * s / w } else { s / w }
        })
        .collect()
}

/// The sensitivity filter's neighbour lists: element `e`'s neighbours `j` (itself included) with
/// `H_ej = r − |c_e − c_j| > 0`, sorted by `j`, found through a uniform grid of cell size `r`.
struct Filter {
    ptr: Vec<usize>,
    idx: Vec<usize>,
    weight: Vec<f64>,
}

impl Filter {
    fn new(elements: &[DesignElement], grid: &CentroidGrid) -> Result<Self, WorkerError> {
        let r = grid.r;
        let lists = fieldcraft_parallel::map_grained(elements.len(), GRAIN, |i| {
            let mut out: Vec<(usize, f64)> = Vec::new();
            let Some(e) = elements.get(i) else { return out };
            let [cx, cy, cz] = grid.cell(e.centroid);
            for dx in -1..=1 {
                for dy in -1..=1 {
                    for dz in -1..=1 {
                        let Some(list) = grid.cells.get(&[cx + dx, cy + dy, cz + dz]) else { continue };
                        for &j in list {
                            let Some(o) = elements.get(j) else { continue };
                            let d = e.centroid.iter().zip(&o.centroid).map(|(a, b)| (a - b) * (a - b)).sum::<f64>().sqrt();
                            let w = r - d;
                            if w > 0.0 {
                                out.push((j, w));
                            }
                        }
                    }
                }
            }
            out.sort_by_key(|(j, _)| *j);
            out
        });
        let pairs: usize = lists.iter().map(Vec::len).sum();
        if pairs > MAX_FILTER_PAIRS {
            return Err(limit(format!("the sensitivity filter links {pairs} element pairs (limit {MAX_FILTER_PAIRS}); use a smaller filter radius")));
        }
        let mut f = Filter { ptr: Vec::with_capacity(elements.len() + 1), idx: Vec::with_capacity(pairs), weight: Vec::with_capacity(pairs) };
        f.ptr.push(0);
        for list in lists {
            for (j, w) in list {
                f.idx.push(j);
                f.weight.push(w);
            }
            f.ptr.push(f.idx.len());
        }
        Ok(f)
    }

    /// The filtered sensitivities `dĉ` of `dc` at the design `rho` (see the module docs).
    fn apply(&self, elements: &[DesignElement], rho: &[f64], dc: &[f64]) -> Vec<f64> {
        fieldcraft_parallel::map_grained(elements.len(), GRAIN, |e| {
            let (a, b) = (self.ptr.get(e).copied().unwrap_or(0), self.ptr.get(e + 1).copied().unwrap_or(0));
            let (mut num, mut den) = (0.0, 0.0);
            for (&j, &w) in self.idx.get(a..b).unwrap_or_default().iter().zip(self.weight.get(a..b).unwrap_or_default()) {
                let (rj, dj, vj) = (rho.get(j).copied().unwrap_or(0.0), dc.get(j).copied().unwrap_or(0.0), elements.get(j).map_or(1.0, |o| o.volume));
                num += w * rj * dj / vj;
                den += w;
            }
            let (re, ve) = (rho.get(e).copied().unwrap_or(1.0), elements.get(e).map_or(1.0, |o| o.volume));
            if den > 0.0 { ve * num / (re.max(RHO_MIN) * den) } else { dc.get(e).copied().unwrap_or(0.0) }
        })
    }
}

/// What one solve of a design gives.
#[derive(Clone)]
struct Solved {
    /// Displacements of every degree of freedom (zero where prescribed).
    u: Vec<f64>,
    /// `fᵀu`.
    compliance: f64,
    /// `u_eᵀ K_e⁰ u_e` per element.
    energy: Vec<f64>,
    factor_entries: usize,
}

/// `uᵀ K u` for a symmetric `n × n` matrix `K` stored as packed upper triangle (`0 ≤ a ≤ b < n`).
fn quadratic_form_upper(ke_upper: &[f64], ue: &[f64]) -> f64 {
    let n = ue.len();
    let mut w = 0.0;
    let mut offset = 0usize;
    for (a, &ua) in ue.iter().enumerate() {
        let len = n - a;
        let row = ke_upper.get(offset..offset + len).unwrap_or_default();
        offset += len;
        if let Some((&diag, off)) = row.split_first() {
            let rest = ue.get(a + 1..).unwrap_or_default();
            let off_sum: f64 = off.iter().zip(rest).map(|(&kab, &ub)| kab * ub).sum();
            w += ua * (diag * ua + 2.0 * off_sum);
        }
    }
    w
}

/// Element strain energy `u_eᵀ K_e⁰ u_e` using a stack buffer for Tet4/Tet10 elements.
fn element_energy(e: &DesignElement, u: &[f64]) -> f64 {
    let n = e.dofs.len();
    if n <= STACK_ELEM_DOFS {
        let mut buf = [0.0; STACK_ELEM_DOFS];
        if let Some(ue) = buf.get_mut(..n) {
            for (dst, &d) in ue.iter_mut().zip(&e.dofs) {
                *dst = u.get(d).copied().unwrap_or(0.0);
            }
            return quadratic_form_upper(&e.ke_upper, ue);
        }
    }
    let ue: Vec<f64> = e.dofs.iter().map(|&d| u.get(d).copied().unwrap_or(0.0)).collect();
    quadratic_form_upper(&e.ke_upper, &ue)
}

/// `scale · K u` for a symmetric `n × n` matrix `K` stored as packed upper triangle (`0 ≤ a ≤ b < n`).
fn sym_matvec_upper(ke_upper: &[f64], ue: &[f64], scale: f64) -> Vec<f64> {
    let n = ue.len();
    let mut out = vec![0.0; n];
    let mut offset = 0usize;
    for a in 0..n {
        let len = n - a;
        let row = ke_upper.get(offset..offset + len).unwrap_or_default();
        offset += len;
        let ua = ue.get(a).copied().unwrap_or(0.0);
        if let Some((&diag, off)) = row.split_first() {
            let mut row_acc = diag * ua;
            for (k, &kab) in off.iter().enumerate() {
                let b = a + 1 + k;
                let ub = ue.get(b).copied().unwrap_or(0.0);
                row_acc += kab * ub;
                if let Some(yb) = out.get_mut(b) {
                    *yb += kab * ua;
                }
            }
            if let Some(ya) = out.get_mut(a) {
                *ya += row_acc;
            }
        }
    }
    for y in &mut out {
        *y *= scale;
    }
    out
}

/// Assembles `Σ s_e K_e⁰` into `ws.upper` in parallel (upper triangle only, deterministic element
/// order), factors it and solves for the load. Must run inside the active thread pool scope.
fn solve_design_in_pool(
    elements: &[DesignElement],
    reduced: &Reduced,
    f: &[f64],
    rho: &[f64],
    penalty: f64,
    limits: &Limits,
    ws: &mut SolveWorkspace,
) -> Result<Solved, WorkerError> {
    fieldcraft_model::progress::check()?;
    if ws.scales.len() != elements.len() {
        ws.scales.resize(elements.len(), 0.0);
    }
    for (s, &r) in ws.scales.iter_mut().zip(rho) {
        *s = stiffness_scale(r, penalty);
    }
    ws.upper.val.fill(0.0);
    let gather = &ws.gather;
    let scales = &ws.scales;
    fieldcraft_parallel::chunks_mut(&mut ws.upper.val, ASSEMBLE_CHUNK, |chunk_idx, block| {
        let base = chunk_idx * ASSEMBLE_CHUNK;
        let Some(ptrs) = gather.ptr.get(base..=base + block.len()) else { return };
        for (offset, dst) in block.iter_mut().enumerate() {
            let (Some(&a), Some(&b)) = (ptrs.get(offset), ptrs.get(offset + 1)) else { continue };
            let (Some(elems), Some(vals)) = (gather.elem.get(a..b), gather.val.get(a..b)) else { continue };
            let mut sum = 0.0;
            for (&e, &kij) in elems.iter().zip(vals) {
                if let Some(&s) = scales.get(e as usize) {
                    sum += s * kij;
                }
            }
            *dst = sum;
        }
    });
    if ws.q.len() != ws.rhs_reduced.len() {
        ws.q.resize(ws.rhs_reduced.len(), 0.0);
    }
    ws.q.copy_from_slice(&ws.rhs_reduced);
    let factor = Factor::new(&ws.upper, limits.max_factor_entries).map_err(factor_error)?;
    factor.solve(&mut ws.q)?;
    let factor_entries = factor.entries();
    if ws.q.iter().any(|x| !x.is_finite()) {
        return Err(WorkerError::Solver(fieldcraft_solver::Error::Singular("the design's solution is not finite".into())));
    }
    let q = &ws.q;
    let u: Vec<f64> = reduced.eq_of_dof.iter().map(|&eq| q.get(eq).copied().unwrap_or(0.0)).collect();
    let compliance = f.iter().zip(&u).map(|(a, b)| a * b).sum();
    let energy = fieldcraft_parallel::map_grained(elements.len(), GRAIN, |i| {
        let Some(e) = elements.get(i) else { return 0.0 };
        element_energy(e, &u)
    });
    Ok(Solved { u, compliance, energy, factor_entries })
}

/// The design restrictions of the optimality-criteria update: passive elements held at `ρ = 1`
/// and optional mirror groups ([`mirror_groups`]).
struct Restrictions {
    passive: Vec<bool>,
    mirror: Option<Vec<usize>>,
}

/// The optimality-criteria update of `rho` with the filtered sensitivities `dc_hat`: the new
/// design (meeting the volume target, passive elements at `1`, mirror pairs averaged) and its
/// largest density change.
fn oc_update(elements: &[DesignElement], rho: &[f64], dc_hat: &[f64], target_volume: f64, restrict: &Restrictions) -> (Vec<f64>, f64) {
    let candidate = |lambda: f64| -> Vec<f64> {
        let raw: Vec<f64> = elements
            .iter()
            .zip(rho.iter().zip(dc_hat))
            .enumerate()
            .map(|(i, (e, (&r, &d)))| {
                if restrict.passive.get(i).copied().unwrap_or(false) {
                    return 1.0;
                }
                let b = (-d / (lambda * e.volume)).max(0.0);
                let lo = (r - MOVE_LIMIT).max(RHO_MIN);
                let hi = (r + MOVE_LIMIT).min(1.0);
                (r * b.sqrt()).clamp(lo, hi)
            })
            .collect();
        match &restrict.mirror {
            Some(groups) => symmetrize(&raw, groups, elements, |e| !restrict.passive.get(e).copied().unwrap_or(false), false),
            None => raw,
        }
    };
    let volume = |x: &[f64]| elements.iter().zip(x).map(|(e, r)| e.volume * r).sum::<f64>();
    let (mut l1, mut l2) = (0.0_f64, 1e9_f64);
    // Grow the bracket until the upper multiplier removes enough material.
    for _ in 0..MAX_BISECTIONS {
        if volume(&candidate(l2)) <= target_volume || !l2.is_finite() {
            break;
        }
        l1 = l2;
        l2 *= 10.0;
    }
    for _ in 0..MAX_BISECTIONS {
        if (l2 - l1) <= BISECTION_TOLERANCE * (l1 + l2) {
            break;
        }
        let mid = 0.5 * (l1 + l2);
        if volume(&candidate(mid)) > target_volume {
            l1 = mid;
        } else {
            l2 = mid;
        }
    }
    let next = candidate(l2);
    let change = next.iter().zip(rho).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
    (next, change)
}

/// Precomputed constants of the smoothed Heaviside projection `H_β` for a fixed `β`.
#[derive(Clone, Copy)]
struct Projection {
    beta: f64,
    eta: f64,
    a: f64,
    inv_denom: f64,
}

impl Projection {
    fn new(beta: f64) -> Self {
        let eta = TOPOLOGY_PROJECTION_ETA;
        let a = (beta * eta).tanh();
        let b = (beta * (1.0 - eta)).tanh();
        let denom = a + b;
        Projection { beta, eta, a, inv_denom: if denom != 0.0 { 1.0 / denom } else { 0.0 } }
    }

    #[inline]
    fn eval(&self, filtered: f64) -> f64 {
        ((self.a + (self.beta * (filtered - self.eta)).tanh()) * self.inv_denom).clamp(0.0, 1.0)
    }

    #[inline]
    fn slope(&self, filtered: f64) -> f64 {
        let t = (self.beta * (filtered - self.eta)).tanh();
        self.beta * (1.0 - t * t) * self.inv_denom
    }
}

/// The smoothed Heaviside projection `H_β(ρ̃) = (tanh βη + tanh β(ρ̃ − η)) / (tanh βη + tanh β(1 − η))`
/// with threshold `η` = [`TOPOLOGY_PROJECTION_ETA`] (F. Wang, B. S. Lazarov and O. Sigmund, *On
/// projection methods, convergence and robust formulations in topology optimization*, Struct.
/// Multidisc. Optim. 43, 2011): `H(0) = 0`, `H(1) = 1`, a step at `η` as `β → ∞`.
#[cfg(test)]
fn project(filtered: f64, beta: f64) -> f64 {
    Projection::new(beta).eval(filtered)
}

/// `dH_β/dρ̃ = β (1 − tanh² β(ρ̃ − η)) / (tanh βη + tanh β(1 − η))`.
#[cfg(test)]
fn project_slope(filtered: f64, beta: f64) -> f64 {
    Projection::new(beta).slope(filtered)
}

/// The filtered density whose projection is `rho` (the inverse of [`project`]).
fn unproject(rho: f64, beta: f64) -> f64 {
    let eta = TOPOLOGY_PROJECTION_ETA;
    let (a, b) = ((beta * eta).tanh(), (beta * (1.0 - eta)).tanh());
    let arg = (rho.clamp(0.0, 1.0) * (a + b) - a).clamp(-1.0 + 1e-15, 1.0 - 1e-15);
    eta + arg.atanh() / beta
}

/// The projection sharpness `β = 2^level`.
fn beta_of(level: u32) -> f64 {
    f64::from(1u32 << level.min(BETA_DOUBLINGS)).min(TOPOLOGY_PROJECTION_BETA_MAX)
}

/// The continuation's ramp: the first `⌊0.6 n_iter⌋` updates. Raising `β` makes the design
/// jump (grey regions snap to solid or void), so the rest of the iteration limit is left for the
/// sharp design to settle.
fn continuation_ramp(n_iter: u32) -> u32 {
    (CONTINUATION_SHARE * f64::from(n_iter)).floor() as u32
}

/// The continuation level the schedule asks for at update `k` of `n_iter`: `β` doubles from `1`
/// every `max(1, ⌊n_ramp / 6⌋)` updates of the ramp ([`continuation_ramp`]) and stays at its cap
/// after it. A run too short for six doublings in its ramp (under ten iterations) doubles every
/// update and stops at `2^n_ramp` (the summary reports the `β` reached).
fn scheduled_level(k: u32, n_iter: u32) -> u32 {
    let ramp = continuation_ramp(n_iter);
    let interval = (ramp / BETA_DOUBLINGS).max(1);
    (k.saturating_sub(1) / interval).min(BETA_DOUBLINGS).min(ramp)
}

/// The crisp-edge design map (Wang, Lazarov and Sigmund 2011; the density filter of T. E. Bruns
/// and D. A. Tortorelli, 2001, and B. Bourdin, 2001):
///
/// 1. the design variables `x` are filtered, `ρ̃_e = Σ_j H_ej V_j x_j / Σ_j H_ej V_j`, with the
///    sensitivity filter's cone weights `H_ej = max(0, r − |c_e − c_j|)`;
/// 2. a mirror group's free members share their volume-weighted mean `ρ̃` (see [`symmetrize`]);
/// 3. the physical density is the projection `ρ̄_e = H_β(ρ̃_e)`, passive elements `1`.
///
/// The physical densities drive the stiffness (`s_e = E(ρ̄_e) / E_0`) and the volume; the
/// sensitivities follow the chain `∂f/∂x_j = Σ_e (∂ρ̃_e/∂x_j) (∂ρ̄_e/∂ρ̃_e) ∂f/∂ρ̄_e` back through
/// all three steps ([`DesignMap::backward`]).
struct DesignMap<'a> {
    elements: &'a [DesignElement],
    filter: &'a Filter,
    restrict: &'a Restrictions,
    /// `Σ_j H_ej V_j` of each element's filter row.
    norm: Vec<f64>,
}

impl<'a> DesignMap<'a> {
    fn new(elements: &'a [DesignElement], filter: &'a Filter, restrict: &'a Restrictions) -> Self {
        let norm = fieldcraft_parallel::map_grained(elements.len(), GRAIN, |e| {
            let (a, b) = (filter.ptr.get(e).copied().unwrap_or(0), filter.ptr.get(e + 1).copied().unwrap_or(0));
            let idx = filter.idx.get(a..b).unwrap_or_default();
            let w = filter.weight.get(a..b).unwrap_or_default();
            idx.iter().zip(w).map(|(&j, &w)| w * elements.get(j).map_or(0.0, |o| o.volume)).sum::<f64>()
        });
        DesignMap { elements, filter, restrict, norm }
    }

    fn passive(&self, e: usize) -> bool {
        self.restrict.passive.get(e).copied().unwrap_or(false)
    }

    /// `ρ̃` of the design `x` written into `out` (zero allocations when there is no mirror plane).
    fn filtered_into(&self, x: &[f64], out: &mut [f64]) {
        let f = self.filter;
        fieldcraft_parallel::chunks_mut(out, GRAIN, |chunk_idx, block| {
            let base = chunk_idx * GRAIN;
            for (offset, dst) in block.iter_mut().enumerate() {
                let e = base + offset;
                let n = self.norm.get(e).copied().unwrap_or(0.0);
                if n <= 0.0 {
                    *dst = x.get(e).copied().unwrap_or(0.0);
                    continue;
                }
                let (a, b) = (f.ptr.get(e).copied().unwrap_or(0), f.ptr.get(e + 1).copied().unwrap_or(0));
                let idx = f.idx.get(a..b).unwrap_or_default();
                let w = f.weight.get(a..b).unwrap_or_default();
                let sum: f64 =
                    idx.iter().zip(w).map(|(&j, &w)| w * self.elements.get(j).map_or(0.0, |o| o.volume) * x.get(j).copied().unwrap_or(0.0)).sum();
                *dst = sum / n;
            }
        });
        if let Some(groups) = &self.restrict.mirror {
            let sym = symmetrize(out, groups, self.elements, |e| !self.passive(e), false);
            if sym.len() == out.len() {
                out.copy_from_slice(&sym);
            }
        }
    }

    /// `ρ̃` of the design `x` (steps 1 and 2).
    fn filtered(&self, x: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; self.elements.len()];
        self.filtered_into(x, &mut out);
        out
    }

    /// `ρ̄` of the filtered densities `rt` (step 3).
    #[cfg(test)]
    fn physical(&self, rt: &[f64], beta: f64) -> Vec<f64> {
        self.physical_with(rt, Projection::new(beta))
    }

    fn physical_with(&self, rt: &[f64], proj: Projection) -> Vec<f64> {
        rt.iter().enumerate().map(|(e, &r)| if self.passive(e) { 1.0 } else { proj.eval(r) }).collect()
    }

    /// `∂f/∂x` from `g = ∂f/∂ρ̄` at the filtered densities `rt`.
    fn backward(&self, rt: &[f64], beta: f64, g: &[f64]) -> Vec<f64> {
        let proj = Projection::new(beta);
        let through_projection: Vec<f64> =
            g.iter().zip(rt).enumerate().map(|(e, (&ge, &r))| if self.passive(e) { 0.0 } else { ge * proj.slope(r) }).collect();
        // The mirror averaging `y_e = Σ_g V_k x_k / Σ_g V_k` has the transpose
        // `(Sᵀ y)_k = V_k Σ_g y / Σ_g V`: the extensive form of [`symmetrize`].
        let through_mirror = match &self.restrict.mirror {
            Some(groups) => symmetrize(&through_projection, groups, self.elements, |e| !self.passive(e), true),
            None => through_projection,
        };
        // The filter's transpose: `∂f/∂x_j = V_j Σ_e H_je (∂f/∂ρ̃_e) / Σ_k H_ek V_k`, the cone
        // weights being symmetric and every neighbour list mutual.
        let f = self.filter;
        fieldcraft_parallel::map_grained(self.elements.len(), GRAIN, |j| {
            let (a, b) = (f.ptr.get(j).copied().unwrap_or(0), f.ptr.get(j + 1).copied().unwrap_or(0));
            let idx = f.idx.get(a..b).unwrap_or_default();
            let w = f.weight.get(a..b).unwrap_or_default();
            let sum: f64 = idx
                .iter()
                .zip(w)
                .map(|(&e, &w)| {
                    let n = self.norm.get(e).copied().unwrap_or(0.0);
                    if n > 0.0 { w * through_mirror.get(e).copied().unwrap_or(0.0) / n } else { 0.0 }
                })
                .sum();
            self.elements.get(j).map_or(0.0, |o| o.volume) * sum
        })
    }

    #[cfg(test)]
    fn volume(&self, rho: &[f64]) -> f64 {
        self.elements.iter().zip(rho).map(|(e, r)| e.volume * r).sum()
    }

    fn projected_volume(&self, rt: &[f64], proj: Projection) -> f64 {
        self.elements.iter().zip(rt).enumerate().map(|(e, (el, &r))| el.volume * if self.passive(e) { 1.0 } else { proj.eval(r) }).sum()
    }
}

/// One crisp-edge update's new design: the design variables, their filtered and physical
/// densities and the largest physical density change.
struct CrispStep {
    x: Vec<f64>,
    filtered: Vec<f64>,
    rho: Vec<f64>,
    change: f64,
}

/// Per-variable move limits of the crisp-edge updates, adapted as K. Svanberg adapts the
/// asymptotes of the method of moving asymptotes (*The method of moving asymptotes — a new method
/// for structural optimization*, Int. J. Numer. Meth. Eng. 24, 1987, §4): a variable whose step
/// reverses direction is oscillating, so its limit shrinks by [`MOVE_SHRINK`]; one that keeps its
/// direction is still travelling, so its limit grows by [`MOVE_GROW`] up to [`CRISP_MOVE_LIMIT`].
///
/// A fixed limit cannot suit every `β`: the projection's slope at the threshold is
/// `β / (tanh βη + tanh β(1 − η))`, about `32` at `β = 64`, so a design-variable step of `0.1`
/// near the solid/void boundary moves its physical density by up to `3`, a full flip. The
/// optimality-criteria fixed point then overshoots both ways and the boundary elements flip
/// every other update, a two-cycle that never settles. Shrinking only the reversing variables'
/// limits damps that cycle while the rest of the design keeps its full step.
struct MoveLimits {
    limit: Vec<f64>,
    /// Each variable's previous step (`0` before its first).
    last_step: Vec<f64>,
}

impl MoveLimits {
    fn new(n: usize) -> Self {
        MoveLimits { limit: vec![CRISP_MOVE_LIMIT; n], last_step: vec![0.0; n] }
    }

    /// Back to the full limit and no step history, when `β` rises: the sharper projection moves
    /// the optimum, so the design must travel again.
    fn reset(&mut self) {
        self.limit.iter_mut().for_each(|m| *m = CRISP_MOVE_LIMIT);
        self.last_step.iter_mut().for_each(|s| *s = 0.0);
    }

    /// Adapt each limit to the step `next − x` just taken.
    fn adapt(&mut self, x: &[f64], next: &[f64]) {
        for ((m, last), (&a, &b)) in self.limit.iter_mut().zip(self.last_step.iter_mut()).zip(x.iter().zip(next)) {
            let step = b - a;
            let turn = step * *last;
            if turn < 0.0 {
                *m = (*m * MOVE_SHRINK).max(MIN_MOVE_LIMIT);
            } else if turn > 0.0 {
                *m = (*m * MOVE_GROW).min(CRISP_MOVE_LIMIT);
            }
            if step != 0.0 {
                *last = step;
            }
        }
    }
}

/// The optimality-criteria update of the design variables `x` with the compliance and volume
/// sensitivities `dc`, `dv` (both with respect to `x`):
/// `x_j ← clamp(x_j √(−dc_j / (λ dv_j)), max(x_j − m_j, 10⁻³), min(x_j + m_j, 1))` with the
/// variable's move limit `m_j` ([`MoveLimits`]), mirror groups then
/// sharing their volume-weighted mean, the multiplier `λ` found by bisection so the *projected*
/// design meets the volume target.
fn oc_update_crisp(map: &DesignMap<'_>, x: &[f64], rho: &[f64], grad: [&[f64]; 2], target_volume: f64, beta: f64, moves: &[f64]) -> CrispStep {
    let [dc, dv] = grad;
    let proj = Projection::new(beta);
    let n = x.len();
    let mut cand = vec![0.0; n];
    let mut rt_buf = vec![0.0; n];
    let fill_candidate = |lambda: f64, dst: &mut [f64]| {
        for (i, (out, (&r, (&c, &v)))) in dst.iter_mut().zip(x.iter().zip(dc.iter().zip(dv))).enumerate() {
            if map.passive(i) {
                *out = 1.0;
                continue;
            }
            // A variable with no volume sensitivity left (a saturated projection) stays put.
            let b = if v > 0.0 && c.is_finite() && lambda > 0.0 { (-c / (lambda * v)).max(0.0) } else { 1.0 };
            let m = moves.get(i).copied().unwrap_or(CRISP_MOVE_LIMIT);
            let lo = (r - m).max(RHO_MIN);
            let hi = (r + m).min(1.0);
            let next = r * b.sqrt();
            *out = if next.is_finite() { next.clamp(lo, hi) } else { hi };
        }
        if let Some(groups) = &map.restrict.mirror {
            let sym = symmetrize(dst, groups, map.elements, |e| !map.passive(e), false);
            if sym.len() == dst.len() {
                dst.copy_from_slice(&sym);
            }
        }
    };
    let mut volume_at = |lambda: f64| -> f64 {
        fill_candidate(lambda, &mut cand);
        map.filtered_into(&cand, &mut rt_buf);
        map.projected_volume(&rt_buf, proj)
    };
    let (mut l1, mut l2) = (0.0_f64, 1e9_f64);
    for _ in 0..MAX_BISECTIONS {
        if volume_at(l2) <= target_volume || !l2.is_finite() {
            break;
        }
        l1 = l2;
        l2 *= 10.0;
    }
    for _ in 0..MAX_BISECTIONS {
        if (l2 - l1) <= BISECTION_TOLERANCE * (l1 + l2) {
            break;
        }
        let mid = 0.5 * (l1 + l2);
        if volume_at(mid) > target_volume {
            l1 = mid;
        } else {
            l2 = mid;
        }
    }
    fill_candidate(l2, &mut cand);
    map.filtered_into(&cand, &mut rt_buf);
    let next = map.physical_with(&rt_buf, proj);
    let change = next.iter().zip(rho).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
    CrispStep { x: cand, filtered: rt_buf, rho: next, change }
}

/// The grey measure `M_n = 4 Σ V_e ρ_e (1 − ρ_e) / Σ V_e` over the free (not passive) elements
/// (Sigmund's measure of non-discreteness, volume weighted for graded meshes).
fn grey_measure(elements: &[DesignElement], rho: &[f64], passive: &[bool]) -> f64 {
    let (mut num, mut den) = (0.0, 0.0);
    for (e, (el, &r)) in elements.iter().zip(rho).enumerate() {
        if passive.get(e).copied().unwrap_or(false) {
            continue;
        }
        let r = r.clamp(0.0, 1.0);
        num += el.volume * 4.0 * r * (1.0 - r);
        den += el.volume;
    }
    if den > 0.0 { num / den } else { 0.0 }
}

/// The density filter evaluated at the mesh nodes: per 0-based mesh node, its neighbouring
/// elements `j` (centroid within `r`) and cone weights `H_j V_j`.
struct NodeFilter {
    ptr: Vec<usize>,
    idx: Vec<usize>,
    weight: Vec<f64>,
    /// Nodes of passive elements: always solid.
    held: Vec<bool>,
}

impl NodeFilter {
    fn new(points: &[[f64; 3]], elements: &[DesignElement], grid: &CentroidGrid, held: Vec<bool>) -> Result<Self, WorkerError> {
        let r = grid.r;
        let lists = fieldcraft_parallel::map_grained(points.len(), GRAIN, |i| {
            let mut out: Vec<(usize, f64)> = Vec::new();
            let Some(&p) = points.get(i) else { return out };
            let [cx, cy, cz] = grid.cell(p);
            for dx in -1..=1 {
                for dy in -1..=1 {
                    for dz in -1..=1 {
                        let Some(list) = grid.cells.get(&[cx + dx, cy + dy, cz + dz]) else { continue };
                        for &j in list {
                            let Some(o) = elements.get(j) else { continue };
                            let d = p.iter().zip(&o.centroid).map(|(a, b)| (a - b) * (a - b)).sum::<f64>().sqrt();
                            if r - d > 0.0 {
                                out.push((j, (r - d) * o.volume));
                            }
                        }
                    }
                }
            }
            out.sort_by_key(|(j, _)| *j);
            out
        });
        let pairs: usize = lists.iter().map(Vec::len).sum();
        if pairs > MAX_FILTER_PAIRS {
            return Err(limit(format!(
                "the nodal density filter links {pairs} node–element pairs (limit {MAX_FILTER_PAIRS}); use a smaller filter radius"
            )));
        }
        let mut f = NodeFilter { ptr: Vec::with_capacity(points.len() + 1), idx: Vec::with_capacity(pairs), weight: Vec::with_capacity(pairs), held };
        f.ptr.push(0);
        for list in lists {
            for (j, w) in list {
                f.idx.push(j);
                f.weight.push(w);
            }
            f.ptr.push(f.idx.len());
        }
        Ok(f)
    }

    /// Per node: the filtered design `ρ̃` (`fallback` where no centroid lies within the radius)
    /// and its projection `H_β(ρ̃)`; nodes of passive elements are `1` in both.
    fn apply(&self, x: &[f64], beta: f64, fallback: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let n = self.ptr.len().saturating_sub(1);
        let filtered: Vec<f64> = fieldcraft_parallel::map_grained(n, GRAIN, |i| {
            if self.held.get(i).copied().unwrap_or(false) {
                return 1.0;
            }
            let (a, b) = (self.ptr.get(i).copied().unwrap_or(0), self.ptr.get(i + 1).copied().unwrap_or(0));
            let (mut num, mut den) = (0.0, 0.0);
            for (&j, &w) in self.idx.get(a..b).unwrap_or_default().iter().zip(self.weight.get(a..b).unwrap_or_default()) {
                num += w * x.get(j).copied().unwrap_or(0.0);
                den += w;
            }
            if den > 0.0 { num / den } else { unproject(fallback.get(i).copied().unwrap_or(0.0), beta) }
        });
        let proj = Projection::new(beta);
        let projected =
            filtered.iter().enumerate().map(|(i, &r)| if self.held.get(i).copied().unwrap_or(false) { 1.0 } else { proj.eval(r) }).collect();
        (projected, filtered)
    }
}

/// Per 0-based mesh node: `true` when a passive element touches it.
fn held_nodes(qmesh: &QualityMesh, mesh: &Mesh, elements: &[DesignElement], passive: &[bool]) -> Vec<bool> {
    let mut held = vec![false; qmesh.points.len()];
    for (e, _) in elements.iter().zip(passive).filter(|(_, p)| **p) {
        let Some(el) = mesh.elements.get(e.index) else { continue };
        for &slot in &el.nodes {
            if let Some(flag) = mesh.labels.get(slot).and_then(|&label| (label as usize).checked_sub(1)).and_then(|i| held.get_mut(i)) {
                *flag = true;
            }
        }
    }
    held
}

/// The volume-weighted average density of the elements around each 0-based mesh node.
fn nodal_density(qmesh: &QualityMesh, mesh: &Mesh, elements: &[DesignElement], rho: &[f64]) -> Vec<f64> {
    let n = qmesh.points.len();
    let (mut num, mut den) = (vec![0.0; n], vec![0.0; n]);
    for (e, &r) in elements.iter().zip(rho) {
        let Some(el) = mesh.elements.get(e.index) else { continue };
        for &slot in &el.nodes {
            // Mesh node `i` is solver label `i + 1`.
            let Some(i) = mesh.labels.get(slot).and_then(|&label| (label as usize).checked_sub(1)) else { continue };
            if let (Some(a), Some(b)) = (num.get_mut(i), den.get_mut(i)) {
                *a += e.volume * r;
                *b += e.volume;
            }
        }
    }
    num.iter().zip(&den).map(|(a, b)| if *b > 0.0 { (a / b).clamp(0.0, 1.0) } else { 0.0 }).collect()
}

/// The [`StaticResult`] of a design: displacements, density-scaled stresses (integration points,
/// extrapolated, nodal averages and von Mises), reactions and totals.
#[allow(clippy::too_many_arguments)]
fn design_result(
    mesh: &Mesh,
    elements: &[DesignElement],
    reduced: &Reduced,
    f: &[f64],
    rho: &[f64],
    u: &[f64],
    penalty: f64,
    stats: &Stats,
    threads: usize,
) -> Result<StaticResult, WorkerError> {
    let nodes = mesh.labels.len();
    let at = |slot: usize, kind: DofKind| mesh.dof(slot, kind).ok().and_then(|d| u.get(d)).copied().unwrap_or(0.0);
    let displacement: Vec<[f64; 3]> = (0..nodes).map(|s| [at(s, DofKind::Ux), at(s, DofKind::Uy), at(s, DofKind::Uz)]).collect();
    let computed = fieldcraft_parallel::with_threads(threads, || {
        fieldcraft_parallel::map_grained(elements.len(), GRAIN, |i| -> Result<_, WorkerError> {
            let de = elements.get(i).ok_or_else(|| WorkerError::Internal("element index".into()))?;
            let e = mesh.elements.get(de.index).ok_or_else(|| WorkerError::Internal("element index".into()))?;
            let kernel = e.kernel()?;
            let ue: Vec<[f64; 3]> = e.nodes.iter().map(|&n| displacement.get(n).copied().unwrap_or_default()).collect();
            let s = stiffness_scale(rho.get(i).copied().unwrap_or(1.0), penalty);
            let mut points = kernel.stresses_with(&e.d, &ue, None).map_err(|err| element_error(e.label, err))?;
            for p in &mut points {
                p.stress = p.stress.map(|v| v * s);
            }
            // Internal forces s K⁰ u of the element, for the reactions.
            let uv: Vec<f64> = de.dofs.iter().map(|&d| u.get(d).copied().unwrap_or(0.0)).collect();
            let forces = sym_matvec_upper(&de.ke_upper, &uv, s);
            Ok((points, kernel.ty(), kernel.rule(), forces))
        })
    });
    let mut internal = vec![0.0; f.len()];
    let mut extrapolations = Vec::new();
    let mut element_stress = Vec::with_capacity(elements.len());
    let (mut sum, mut count) = (vec![[0.0; 6]; nodes], vec![0u32; nodes]);
    for (de, c) in elements.iter().zip(computed) {
        let (points, ty, rule, forces) = c?;
        let e = mesh.elements.get(de.index).ok_or_else(|| WorkerError::Internal("element index".into()))?;
        for (&d, g) in de.dofs.iter().zip(&forces) {
            if let Some(slot) = internal.get_mut(d) {
                *slot += g;
            }
        }
        let cached = extrapolations.iter().position(|(t, r, _): &(&'static fieldcraft_fem::ElementType, _, _)| std::ptr::eq(*t, ty) && *r == rule);
        let index = match cached {
            Some(k) => k,
            None => {
                extrapolations.push((ty, rule, extrapolation(ty, rule).map_err(|err| element_error(e.label, err))?));
                extrapolations.len() - 1
            }
        };
        let values: Vec<[f64; 6]> = points.iter().map(|p| p.stress).collect();
        let nodal = extrapolations.get(index).map(|(_, _, x)| x.apply(&values)).unwrap_or_default();
        for (&n, s) in e.nodes.iter().zip(&nodal) {
            if let (Some(acc), Some(c)) = (sum.get_mut(n), count.get_mut(n)) {
                for (a, v) in acc.iter_mut().zip(s) {
                    *a += v;
                }
                *c += 1;
            }
        }
        element_stress.push(ElementStress { label: e.label, kind: e.kind, points, nodal, plastic_strain: Vec::new() });
    }
    element_stress.sort_by_key(|e| e.label);
    let stress: Vec<[f64; 6]> = sum.iter().zip(&count).map(|(s, c)| s.map(|v| if *c > 0 { v / f64::from(*c) } else { 0.0 })).collect();
    let von_mises = stress.iter().map(fieldcraft_fem::von_mises).collect();
    // Reactions K u − f at the held degrees of freedom; the totals by direction.
    let mut reaction = vec![[0.0; 3]; nodes];
    let (mut applied_total, mut reaction_total) = ([0.0; 3], [0.0; 3]);
    for slot in 0..nodes {
        for (k, kind) in [DofKind::Ux, DofKind::Uy, DofKind::Uz].into_iter().enumerate() {
            let dof = mesh.dof(slot, kind)?;
            let fd = f.get(dof).copied().unwrap_or(0.0);
            if let Some(a) = applied_total.get_mut(k) {
                *a += fd;
            }
            if reduced.eq_of_dof.get(dof).is_some_and(|&eq| eq == usize::MAX) {
                let r = internal.get(dof).copied().unwrap_or(0.0) - fd;
                if let (Some(rn), Some(rt)) = (reaction.get_mut(slot).and_then(|v| v.get_mut(k)), reaction_total.get_mut(k)) {
                    *rn = r;
                    *rt += r;
                }
            }
        }
    }
    Ok(StaticResult {
        step: STATIC_STEP.into(),
        nodes: mesh.labels.clone(),
        displacement,
        rotation: vec![[0.0; 3]; nodes],
        reaction,
        reaction_moment: vec![[0.0; 3]; nodes],
        stress,
        von_mises,
        elements: element_stress,
        shells: Vec::new(),
        beams: Vec::new(),
        reference_points: Vec::new(),
        applied_total,
        reaction_total,
        stats: stats.clone(),
        warnings: Vec::new(),
        table_ranges: Vec::new(),
        temperature: None,
        nonlinear: None,
        contacts: Vec::new(),
    })
}

/// Run a prepared topology optimization: the SIMP loop and its frames, fields and summary.
pub fn solve_topology_job(
    job: &WireJob,
    prepared: Prepared,
    settings: &TopologySettings,
    progress: ProgressSink<'_>,
) -> Result<SolveOutput, WorkerError> {
    let Prepared { qmesh, model, mut warnings, mesh_elapsed_ms, cad_volume_error_rel, layout, tie_names, .. } = prepared;
    progress(WireStage::Assembling, "Building the element matrices", 0.5);
    let solve_start = Instant::now();
    let (limits, threads) = solver_limits(job);
    let resolved = model.resolve()?;
    let mesh = Mesh::new(&model, &resolved, limits.max_dofs)?;
    if mesh.dofs() != 3 * mesh.labels.len() || !mesh.structural.is_empty() || !mesh.trusses.is_empty() {
        return Err(WorkerError::invalid(Some(OWNER), "topology optimization works on solid elements only"));
    }
    warnings.extend(resolved.warnings.iter().map(ToString::to_string));
    warnings.extend(mesh.warnings.iter().cloned());
    let step = model.step(STATIC_STEP).ok_or_else(|| WorkerError::Internal("the static step is missing".into()))?;
    let f = fieldcraft_solver::system::loads(&model, &resolved, &mesh, step, &vec![true; mesh.dofs()])?;
    let fixed = prescribed_dofs(job, &qmesh, &mesh)?;
    let reduced = reduced_pattern(&mesh, &fixed)?;
    let (elements, gather) = fieldcraft_parallel::with_threads(threads, || design_elements(&mesh, &reduced))?;
    let total_volume: f64 = elements.iter().map(|e| e.volume).sum();
    if !(total_volume.is_finite() && total_volume > 0.0) {
        return Err(WorkerError::MeshQuality("the mesh has no volume".into()));
    }
    let h_mean = mean_element_size(&elements);
    let filter_radius_m = settings.filter_radius(FILTER_SIZE_FACTOR * h_mean);
    if !(filter_radius_m.is_finite() && filter_radius_m > 0.0) {
        return Err(WorkerError::MeshQuality("the mesh has no edge length to size the sensitivity filter".into()));
    }
    let grid = CentroidGrid::new(&elements, filter_radius_m);
    let filter = fieldcraft_parallel::with_threads(threads, || Filter::new(&elements, &grid))?;
    let (p, vf, n_iter) = (settings.penalty, settings.volume_fraction, settings.max_iterations);
    let target_volume = vf * total_volume;

    // The preserved (passive) elements, unless they would leave the free ones nothing to remove.
    let mut passive = if settings.preserve_bc_regions {
        passive_elements(&mesh, &elements, &bc_region_slots(job, &qmesh, &mesh)?)
    } else {
        vec![false; elements.len()]
    };
    let passive_volume: f64 = elements.iter().zip(&passive).filter(|(_, p)| **p).map(|(e, _)| e.volume).sum();
    let passive_fraction = passive_volume / total_volume;
    if passive_fraction > vf - PASSIVE_MARGIN {
        warnings.push(format!(
            "The elements touching the supported and loaded faces take {:.0}% of the volume, too much for a {:.0}% target; they are optimized like the rest (refine the mesh to keep them solid)",
            100.0 * passive_fraction,
            100.0 * vf
        ));
        passive.iter_mut().for_each(|p| *p = false);
    }
    let passive_volume: f64 = elements.iter().zip(&passive).filter(|(_, p)| **p).map(|(e, _)| e.volume).sum();
    let mirror = settings
        .symmetry_plane
        .map(|axis| mirror_groups(&fieldcraft_parallel::with_threads(threads, || mirror_map(&elements, &grid, &qmesh.points, axis.axis()))));
    let restrict = Restrictions { passive, mirror };
    let map = fieldcraft_parallel::with_threads(threads, || DesignMap::new(&elements, &filter, &restrict));

    // Iteration 0: passive elements solid, the free ones uniform so the target volume is met. With
    // crisp edges the design variables start where their projection at `β = 1` is that density.
    let free_volume = total_volume - passive_volume;
    let rho_free = if free_volume > 0.0 { ((target_volume - passive_volume) / free_volume).clamp(RHO_MIN, 1.0) } else { vf };
    let mut rho: Vec<f64> = restrict.passive.iter().map(|&p| if p { 1.0 } else { rho_free }).collect();
    let crisp = settings.crisp_edges;
    let mut level = scheduled_level(1, n_iter);
    let mut x: Vec<f64> = if crisp {
        let start = unproject(rho_free, beta_of(level)).clamp(RHO_MIN, 1.0);
        restrict.passive.iter().map(|&p| if p { 1.0 } else { start }).collect()
    } else {
        Vec::new()
    };
    let mut filtered = if crisp { fieldcraft_parallel::with_threads(threads, || map.filtered(&x)) } else { Vec::new() };
    let volumes: Vec<f64> = if crisp { elements.iter().map(|e| e.volume).collect() } else { Vec::new() };
    let mut ws = SolveWorkspace::new(&reduced, gather, &f, elements.len());
    let fc_progress = fieldcraft_model::progress::current();
    // After `prepare_model`'s "Building the analysis model" (0.45), so the bar never goes back.
    let progress_at = |k: u32| (0.55 + 0.4 * k as f32 / n_iter.max(1) as f32).min(0.95);
    progress(WireStage::Solving, &format!("Topology iteration 0 of {n_iter}"), progress_at(0));
    let mut last_progress = Instant::now();
    let mut solved = {
        let fc = fc_progress.clone();
        fieldcraft_parallel::with_threads(threads, || {
            fieldcraft_model::progress::scoped(fc, || solve_design_in_pool(&elements, &reduced, &f, &rho, p, &limits, &mut ws))
        })?
    };
    let compliance_initial_j = solved.compliance;
    let mut history = vec![solved.compliance];
    let mut snapshots = Snapshots { stride: 1, kept: Vec::new() };
    snapshots.offer(0, &rho, &solved.u, &x, beta_of(level));
    let (mut iterations, mut converged) = (0u32, false);
    let mut end = RunEnd::IterationLimit;
    let mut beta = beta_of(level);
    let mut moves = MoveLimits::new(x.len());
    let mut moves_level = level;
    // The first update at the run's current `β` level and the stiffest design since then.
    let mut level_since = 1u32;
    let mut best: Option<BestIterate> = None;
    for k in 1..=n_iter {
        if crisp {
            level = level.max(scheduled_level(k, n_iter));
            beta = beta_of(level);
            if level != moves_level {
                moves.reset();
                moves_level = level;
                level_since = k;
                best = None;
            }
        }
        let fc = fc_progress.clone();
        let (next_solved, change) = fieldcraft_parallel::with_threads(threads, || -> Result<(Solved, f64), WorkerError> {
            fieldcraft_model::progress::scoped(fc, || {
                // ∂C/∂ρ_e = −p ρ_e^(p−1) (1 − E_min/E_0) u_eᵀ K_e⁰ u_e at the solved (physical) design.
                let dc: Vec<f64> = rho.iter().zip(&solved.energy).map(|(&r, &w)| -p * r.powf(p - 1.0) * (1.0 - E_MIN_RATIO) * w).collect();
                let change = if crisp {
                    let mut dc_x = map.backward(&filtered, beta, &dc);
                    let mut dv_x = map.backward(&filtered, beta, &volumes);
                    if let Some(m) = &restrict.mirror {
                        dc_x = symmetrize(&dc_x, m, &elements, |_| true, true);
                        dv_x = symmetrize(&dv_x, m, &elements, |_| true, true);
                    }
                    let step = oc_update_crisp(&map, &x, &rho, [&dc_x, &dv_x], target_volume, beta, &moves.limit);
                    moves.adapt(&x, &step.x);
                    x = step.x;
                    filtered = step.filtered;
                    rho = step.rho;
                    step.change
                } else {
                    let mut dc_hat = filter.apply(&elements, &rho, &dc);
                    if let Some(m) = &restrict.mirror {
                        dc_hat = symmetrize(&dc_hat, m, &elements, |_| true, true);
                    }
                    let (next, change) = oc_update(&elements, &rho, &dc_hat, target_volume, &restrict);
                    rho = next;
                    change
                };
                let next_solved = solve_design_in_pool(&elements, &reduced, &f, &rho, p, &limits, &mut ws)?;
                Ok((next_solved, change))
            })
        })?;
        solved = next_solved;
        history.push(solved.compliance);
        iterations = k;
        let sharp = !crisp || level >= BETA_DOUBLINGS;
        if crisp {
            let volume = elements.iter().zip(&rho).map(|(e, r)| e.volume * r).sum::<f64>();
            let feasible = volume <= target_volume * (1.0 + BISECTION_TOLERANCE) + f64::EPSILON * total_volume;
            if feasible && solved.compliance.is_finite() && best.as_ref().is_none_or(|b| solved.compliance < b.solved.compliance) {
                best = Some(BestIterate { iteration: k, rho: rho.clone(), x: x.clone(), solved: solved.clone() });
            }
        }
        let stalled = crisp && sharp && k >= level_since + STALL_WINDOW && compliance_stalled(&history, STALL_WINDOW);
        let is_converged = sharp && k >= MIN_ITERATIONS && (change < CHANGE_TOLERANCE || stalled);
        if is_converged || k == n_iter || last_progress.elapsed() >= PROGRESS_MIN_INTERVAL {
            progress(WireStage::Solving, &format!("Topology iteration {k} of {n_iter}"), progress_at(k));
            last_progress = Instant::now();
        }
        if is_converged {
            converged = true;
            end = if change < CHANGE_TOLERANCE { RunEnd::Settled } else { RunEnd::Stalled };
            break;
        }
        // A design that settles during the ramp moves on to the next `β` early.
        if crisp && change < CHANGE_TOLERANCE && level < BETA_DOUBLINGS && k < continuation_ramp(n_iter) {
            level += 1;
        }
        if k < n_iter {
            snapshots.offer(k, &rho, &solved.u, &x, beta);
        }
    }
    if !compliance_initial_j.is_finite() || !solved.compliance.is_finite() {
        return Err(WorkerError::Solver(fieldcraft_solver::Error::Singular("the compliance is not finite".into())));
    }
    let solve_elapsed_ms = solve_start.elapsed().as_millis() as u64;
    // A run that did not settle ends wherever the iteration limit cut it off or its compliance
    // levelled out, which can be above an earlier design's; when that design is clearly less stiff
    // than the best found at the same sharpness, deliver the best. Every output below (the
    // surface frames, the section field, the volume export, the grey measure, the volume
    // achieved, the compliance history) is then that design's.
    let mut delivered = iterations;
    if let Some(b) = stiffer_iterate(end, iterations, &solved, best.take()) {
        let why = match end {
            RunEnd::Stalled => {
                format!("The topology optimization's compliance stopped improving by iteration {iterations}, above an earlier design's")
            }
            _ => format!("The topology optimization reached its {n_iter} iteration limit before the densities settled"),
        };
        let advice = if end == RunEnd::Stalled { "" } else { "; raise the iteration limit for a design that settles" };
        warnings.push(format!(
            "{why}; the result is iteration {}'s design (compliance {:.4} J), the stiffest found at the run's last edge sharpness (projection β = {beta}), because the last iteration's was less stiff ({:.4} J){advice}",
            b.iteration, b.solved.compliance, solved.compliance
        ));
        delivered = b.iteration;
        rho = b.rho;
        x = b.x;
        solved = b.solved;
        // The history ends at the delivered design, so its curve ends at the final compliance;
        // `iterations` still counts the updates run.
        history.truncate(delivered as usize + 1);
    } else if !converged && n_iter > MIN_ITERATIONS {
        warnings.push(format!(
            "The topology optimization reached its {n_iter} iteration limit before the densities settled; raise the iteration limit for a crisper design"
        ));
    }

    // Nodal densities: with crisp edges the filter and projection evaluated at the nodes (so the
    // solid/void boundary stays sharp between elements), otherwise the node-averaged density.
    let node_filter = if crisp {
        let held = held_nodes(&qmesh, &mesh, &elements, &restrict.passive);
        Some(fieldcraft_parallel::with_threads(threads, || NodeFilter::new(&qmesh.points, &elements, &grid, held))?)
    } else {
        None
    };
    let nodal_of = |rho: &[f64], x: &[f64], beta: f64| -> (Vec<f64>, Option<Vec<f64>>) {
        let averaged = nodal_density(&qmesh, &mesh, &elements, rho);
        match &node_filter {
            Some(nf) if x.len() == elements.len() => {
                let (projected, filtered) = fieldcraft_parallel::with_threads(threads, || nf.apply(x, beta, &averaged));
                (projected, Some(filtered))
            }
            _ => (averaged, None),
        }
    };

    // Results: the final design, then the kept iterations as surface frames.
    progress(WireStage::RecoveringStress, "Recovering stresses", 0.96);
    let stats = Stats { dofs: mesh.dofs(), equations: reduced.neq, factor_entries: solved.factor_entries, lanczos_vectors: 0 };
    let final_res = design_result(&mesh, &elements, &reduced, &f, &rho, &solved.u, p, &stats, threads)?;
    let (nodal, nodal_filtered) = nodal_of(&rho, &x, beta);
    let timing = Timing { mesh_elapsed_ms, solve_elapsed_ms, cad_volume_error_rel };
    let crate::StaticResults { mut summary, mut surface_field, .. } = static_results(job, &qmesh, &layout, &final_res, warnings, &tie_names, timing);
    let compliance_final_j = solved.compliance;
    summary.strain_energy_j = 0.5 * compliance_final_j;
    let achieved = elements.iter().zip(&rho).map(|(e, r)| e.volume * r).sum::<f64>() / total_volume;
    summary.topology = Some(WireTopologySummary {
        volume_fraction_target: vf,
        volume_fraction_achieved: achieved,
        penalty: p,
        filter_radius_m,
        compliance_initial_j,
        compliance_final_j,
        iterations,
        converged,
        compliance_history_j: history,
        grey_measure: Some(grey_measure(&elements, &rho, &restrict.passive)),
        projection_beta: crisp.then_some(beta),
    });

    let surface = SurfaceMesh::new(&qmesh);
    let mut frames: Vec<SurfaceFrame> = Vec::with_capacity(MAX_FRAMES);
    let density_frame = |res: &StaticResult, nodal: &[f64], label: &str| -> SurfaceFrame {
        let mut frame = static_frame(&surface, res, label);
        let values: Vec<f32> = surface.mesh_node.iter().map(|&n| nodal.get(n as usize).copied().unwrap_or(0.0) as f32).collect();
        frame.fields.insert(0, scalar_field(FIELD_DENSITY, "", FieldLocation::Node, values));
        frame
    };
    for snap in snapshots.kept.iter().filter(|s| s.iteration < delivered) {
        let res = design_result(&mesh, &elements, &reduced, &f, &snap.rho, &snap.u, p, &stats, threads)?;
        let (snap_nodal, _) = nodal_of(&snap.rho, &snap.design, snap.beta);
        let mut frame = density_frame(&res, &snap_nodal, &format!("iter {}", snap.iteration));
        frame.value = Some(snap.iteration as f64);
        frames.push(frame);
    }
    frames.push(density_frame(&final_res, &nodal, "final"));
    surface_field.frames = frames;

    let mut extra: Vec<(&str, &[f64])> = vec![(FIELD_DENSITY, &nodal)];
    if let Some(level_field) = &nodal_filtered {
        extra.push((FIELD_DENSITY_FILTERED, level_field));
    }
    let volume_field = volume_field::from_static(&qmesh, &final_res, &extra, &mut summary.warnings);
    let volume_vtu = if job.export_volume_vtu {
        // Element `e` of the mesh is label `e + 1`, the order of `elements`.
        let mut element_density = vec![0.0; qmesh.elements.len()];
        for (e, &r) in elements.iter().zip(&rho) {
            if let Some(el) = mesh.elements.get(e.index)
                && let Some(slot) = (el.label as usize).checked_sub(1).and_then(|i| element_density.get_mut(i))
            {
                *slot = r;
            }
        }
        Some(vtu::topology_volume_vtu(&qmesh, &final_res, &layout.cell_body_ids(), &nodal, &element_density)?)
    } else {
        None
    };
    Ok(SolveOutput { summary, surface_field, volume_vtu: volume_vtu.map(String::into_bytes), volume_field })
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;
    use crate::oracles::{self, fixed, topology_cantilever_job};
    use crate::{FieldCraftBackend, SimBackend, no_progress};
    use fx_sim_wire::{WireAnalysisType, WireSurfaceField, WireVolumeField};

    fn with_analysis(mut job: WireJob, analysis: WireAnalysisType) -> WireJob {
        job.analysis = analysis;
        job
    }

    fn settings(job: &WireJob) -> TopologySettings {
        match job.analysis {
            WireAnalysisType::TopologyOpt {
                volume_fraction,
                penalty,
                filter_radius_m,
                max_iterations,
                preserve_bc_regions,
                symmetry_plane,
                crisp_edges,
                min_member_thickness_m,
            } => TopologySettings {
                volume_fraction,
                penalty,
                filter_radius_m,
                max_iterations,
                preserve_bc_regions,
                symmetry_plane,
                crisp_edges,
                min_member_thickness_m,
            },
            _ => panic!("not a topology job"),
        }
    }

    fn refused(job: &WireJob) -> String {
        match FieldCraftBackend.solve(job, &mut no_progress()) {
            Ok(_) => panic!("the job should be refused"),
            Err(e) => e.to_string(),
        }
    }

    #[test]
    fn settings_out_of_range_are_refused() {
        let base = topology_cantilever_job(false);
        let ok = settings(&base);
        assert!(ok.validate().is_ok());
        for bad in [
            TopologySettings { volume_fraction: 0.05, ..ok },
            TopologySettings { volume_fraction: 0.96, ..ok },
            TopologySettings { volume_fraction: f64::NAN, ..ok },
            TopologySettings { penalty: 0.5, ..ok },
            TopologySettings { penalty: 5.5, ..ok },
            TopologySettings { filter_radius_m: -1e-3, ..ok },
            TopologySettings { filter_radius_m: f64::INFINITY, ..ok },
            TopologySettings { max_iterations: 0, ..ok },
            TopologySettings { max_iterations: 101, ..ok },
            TopologySettings { min_member_thickness_m: -1e-3, ..ok },
            TopologySettings { min_member_thickness_m: f64::NAN, ..ok },
            TopologySettings { min_member_thickness_m: f64::INFINITY, ..ok },
            TopologySettings { min_member_thickness_m: f64::NEG_INFINITY, ..ok },
        ] {
            assert!(bad.validate().is_err(), "{bad:?} should be refused");
        }
        assert!(
            TopologySettings {
                volume_fraction: 0.95,
                penalty: 1.0,
                filter_radius_m: 0.0,
                max_iterations: 100,
                preserve_bc_regions: true,
                symmetry_plane: None,
                crisp_edges: true,
                min_member_thickness_m: 0.0,
            }
            .validate()
            .is_ok()
        );
        let job = with_analysis(
            base,
            WireAnalysisType::TopologyOpt {
                volume_fraction: 0.99,
                penalty: 3.0,
                filter_radius_m: 0.0,
                max_iterations: 10,
                preserve_bc_regions: true,
                symmetry_plane: None,
                crisp_edges: true,
                min_member_thickness_m: 0.0,
            },
        );
        assert!(refused(&job).contains("volume fraction"));
    }

    /// The study with its minimum member thickness set to `t` metres.
    fn with_min_thickness(mut job: WireJob, t: f64) -> WireJob {
        if let WireAnalysisType::TopologyOpt { min_member_thickness_m, .. } = &mut job.analysis {
            *min_member_thickness_m = t;
        }
        job
    }

    /// Hostile minimum member thicknesses are refused with a message, before meshing: not a
    /// finite length of 0 or more, or as large as the part's cross-section (the 100 × 30 × 10 mm
    /// cantilever's middle extent is 30 mm).
    #[test]
    fn hostile_min_member_thickness_is_refused_cleanly() {
        let base = topology_cantilever_job(false);
        for t in [f64::NAN, -0.002, f64::INFINITY, f64::NEG_INFINITY] {
            let why = refused(&with_min_thickness(base.clone(), t));
            assert!(why.contains("minimum member thickness") && why.contains("finite"), "{t}: {why}");
        }
        for t in [0.03, 0.05, 1e6] {
            let why = refused(&with_min_thickness(base.clone(), t));
            assert!(why.contains("minimum member thickness") && why.contains("as large as the part"), "{t}: {why}");
        }
        let ok = settings(&with_min_thickness(base.clone(), 0.008));
        assert!(ok.validate().is_ok() && ok.validate_against_part(&base.geometry.positions_m).is_ok());
        // An empty or degenerate geometry cannot hold any member.
        assert!(ok.validate_against_part(&[]).is_err());
        assert!(ok.validate_against_part(&[[f64::NAN, f64::NAN, f64::INFINITY], [f64::NAN, 0.0, 0.0]]).is_err());
    }

    /// The projection is `0` and `1` at the ends, `1/2` at the threshold, monotone, its slope
    /// matches a central difference, and [`unproject`] inverts it.
    #[test]
    fn projection_slope_and_inverse_match() {
        for beta in [1.0, 4.0, 16.0, 64.0] {
            assert!(project(0.0, beta).abs() < 1e-12 && (project(1.0, beta) - 1.0).abs() < 1e-12);
            assert!((project(TOPOLOGY_PROJECTION_ETA, beta) - 0.5).abs() < 1e-12);
            // Inside (0, 1): the projection is clamped to [0, 1] outside it.
            for k in 1..20 {
                let r = f64::from(k) / 20.0;
                let h = 1e-6;
                let fd = (project(r + h, beta) - project(r - h, beta)) / (2.0 * h);
                assert!((fd - project_slope(r, beta)).abs() <= 1e-5 * (1.0 + fd.abs()), "β {beta} ρ̃ {r}: {fd} vs {}", project_slope(r, beta));
                let back = project(unproject(project(r, beta), beta), beta);
                assert!((back - project(r, beta)).abs() < 1e-9, "β {beta} ρ̃ {r}");
            }
        }
        assert_eq!(beta_of(BETA_DOUBLINGS), TOPOLOGY_PROJECTION_BETA_MAX);
        // The schedule: 25 iterations reach the cap at update 13; 6 stop at β = 8.
        assert_eq!((1..=25).map(|k| scheduled_level(k, 25)).collect::<Vec<_>>().iter().position(|&l| l == BETA_DOUBLINGS), Some(12));
        assert_eq!(scheduled_level(6, 6), 3);
        assert_eq!(scheduled_level(1, 1), 0);
    }

    /// The compliance and volume sensitivities through projection ∘ mirror averaging ∘ density
    /// filter, with passive elements, match central finite differences of the real compliance
    /// `C(x) = fᵀu` and volume `Σ V ρ̄(x)` on the cantilever.
    #[test]
    fn crisp_sensitivities_match_finite_differences() {
        let job = restricted(Some(WireSymmetryAxis::Y), 0.45);
        let st = settings(&job);
        let prepared = crate::prepare_model(&job, &mut no_progress()).expect("meshes");
        let (limits, threads) = solver_limits(&job);
        let resolved = prepared.model.resolve().expect("resolves");
        let mesh = Mesh::new(&prepared.model, &resolved, limits.max_dofs).expect("mesh");
        let step = prepared.model.step(STATIC_STEP).expect("static step");
        let f = fieldcraft_solver::system::loads(&prepared.model, &resolved, &mesh, step, &vec![true; mesh.dofs()]).expect("loads");
        let reduced = reduced_pattern(&mesh, &prescribed_dofs(&job, &prepared.qmesh, &mesh).expect("supports")).expect("pattern");
        let (elements, gather) = design_elements(&mesh, &reduced).expect("elements");
        let mut ws = SolveWorkspace::new(&reduced, gather, &f, elements.len());
        let grid = CentroidGrid::new(&elements, FILTER_SIZE_FACTOR * mean_element_size(&elements));
        let filter = Filter::new(&elements, &grid).expect("filter");
        let passive = passive_elements(&mesh, &elements, &bc_region_slots(&job, &prepared.qmesh, &mesh).expect("regions"));
        assert!(passive.iter().any(|p| *p) && passive.iter().any(|p| !*p));
        let mirror = Some(mirror_groups(&mirror_map(&elements, &grid, &prepared.qmesh.points, 1)));
        let restrict = Restrictions { passive, mirror };
        let map = DesignMap::new(&elements, &filter, &restrict);
        // A non-uniform design around the threshold, where the projection is steepest.
        let x: Vec<f64> =
            (0..elements.len()).map(|e| if restrict.passive[e] { 1.0 } else { 0.35 + 0.3 * ((e as f64 * 0.7311).sin() * 0.5 + 0.5) }).collect();
        let beta = 8.0;
        let filtered = map.filtered(&x);
        let rho = map.physical(&filtered, beta);
        let solved = fieldcraft_parallel::with_threads(threads, || solve_design_in_pool(&elements, &reduced, &f, &rho, st.penalty, &limits, &mut ws))
            .expect("solves");
        let dc: Vec<f64> = rho.iter().zip(&solved.energy).map(|(&r, &w)| -st.penalty * r.powf(st.penalty - 1.0) * (1.0 - E_MIN_RATIO) * w).collect();
        let dc_x = map.backward(&filtered, beta, &dc);
        let volumes: Vec<f64> = elements.iter().map(|e| e.volume).collect();
        let dv_x = map.backward(&filtered, beta, &volumes);
        let free: Vec<usize> = (0..elements.len()).filter(|&e| !restrict.passive[e]).collect();
        let mut checked = 0;
        let mut compliance = |x: &[f64]| {
            let rho = map.physical(&map.filtered(x), beta);
            fieldcraft_parallel::with_threads(threads, || solve_design_in_pool(&elements, &reduced, &f, &rho, st.penalty, &limits, &mut ws))
                .expect("solves")
                .compliance
        };
        for &j in free.iter().step_by((free.len() / 12).max(1)) {
            let h = 1e-6;
            let (mut up, mut down) = (x.clone(), x.clone());
            up[j] += h;
            down[j] -= h;
            let fd_c = (compliance(&up) - compliance(&down)) / (2.0 * h);
            let fd_v = (map.volume(&map.physical(&map.filtered(&up), beta)) - map.volume(&map.physical(&map.filtered(&down), beta))) / (2.0 * h);
            assert!(
                (fd_c - dc_x[j]).abs() <= 1e-4 * fd_c.abs().max(1e-6 * solved.compliance),
                "element {j}: dC/dx {} vs finite difference {fd_c}",
                dc_x[j]
            );
            assert!((fd_v - dv_x[j]).abs() <= 1e-6 * fd_v.abs().max(1e-12), "element {j}: dV/dx {} vs finite difference {fd_v}", dv_x[j]);
            assert!(dc_x[j] <= 0.0 && dv_x[j] >= 0.0);
            checked += 1;
        }
        assert!(checked >= 10, "{checked} elements checked");
        // Passive elements' design variables do not move the physical design.
        let j = restrict.passive.iter().position(|p| *p).expect("a passive element");
        assert_eq!(map.physical(&map.filtered(&x), beta)[j], 1.0);
    }

    /// A minimum member thickness above the automatic filter radius sets the radius (8 mm on the
    /// cantilever, whose automatic radius is about 5.6 mm), still meets the volume and stays crisp;
    /// one below it leaves the automatic radius.
    #[test]
    fn min_member_thickness_sets_the_filter_radius() {
        let thick = FieldCraftBackend.solve(&with_min_thickness(gate_job(true), 0.008), &mut no_progress()).expect("solves");
        let t = thick.summary.topology.clone().expect("topology summary");
        assert!((t.filter_radius_m - 0.008 * TOPOLOGY_THICKNESS_TO_RADIUS).abs() < 1e-12, "{t:?}");
        assert!((t.volume_fraction_achieved - 0.45).abs() < 0.02 && t.grey_measure.is_some_and(|g| g < 0.1), "{t:?}");
        assert!(t.compliance_final_j < 0.7 * t.compliance_initial_j, "{t:?}");
        let thin = FieldCraftBackend.solve(&with_min_thickness(gate_job(true), 0.001), &mut no_progress()).expect("solves");
        let auto = FieldCraftBackend.solve(&gate_job(true), &mut no_progress()).expect("solves");
        assert_eq!(thin.summary.topology.map(|t| t.filter_radius_m), auto.summary.topology.map(|t| t.filter_radius_m));
    }

    #[test]
    fn unsupported_studies_are_refused_before_meshing() {
        let base = topology_cantilever_job(false);
        // No load.
        let mut job = base.clone();
        job.loads.clear();
        assert!(refused(&job).contains("at least one load"));
        // A design-dependent gravity load.
        let mut job = base.clone();
        job.loads.push(WireLoad::Gravity { name: "g".into(), acceleration_m_s2: [0.0, -9.81, 0.0] });
        assert!(refused(&job).contains("gravity"));
        // A frictionless support.
        let mut job = base.clone();
        job.constraints.push(oracles::frictionless("Slide", &["Z_MIN"]));
        assert!(refused(&job).contains("fixed, displacement (zero) and symmetry"));
        // A non-zero prescribed displacement.
        let mut job = base.clone();
        job.constraints.push(oracles::roller("Push", &["Z_MIN"], [None, None, Some(1e-4)]));
        assert!(refused(&job).contains("must be zero"));
        // An assembly.
        let mut job = base.clone();
        job.bodies = vec![
            fx_sim_wire::WireBody { id: "A".into(), geometry: base.geometry.clone(), material: base.material.clone(), mesh: None, shell: None },
            fx_sim_wire::WireBody {
                id: "B".into(),
                geometry: crate::translate_geometry(base.geometry.clone(), [0.2, 0.0, 0.0]),
                material: base.material.clone(),
                mesh: None,
                shell: None,
            },
        ];
        job.constraints = vec![fixed("Clamp", &["A/X_MIN"]), fixed("Clamp B", &["B/X_MIN"])];
        assert!(refused(&job).contains("single solid body"));
        // A shell idealization.
        let mut job = base;
        job.shell = Some(fx_sim_wire::WireShellSection { face_names: Vec::new(), thickness_m: 0.001, offset: 0.0 });
        assert!(refused(&job).contains("topology optimization"));
    }

    #[test]
    fn snapshots_stay_evenly_spaced_and_bounded() {
        let mut s = Snapshots { stride: 1, kept: Vec::new() };
        for k in 0..100 {
            s.offer(k, &[0.0], &[0.0], &[], 1.0);
        }
        assert!(s.kept.len() < MAX_FRAMES);
        assert_eq!(s.kept.first().map(|x| x.iteration), Some(0));
        let gaps: Vec<u32> = s.kept.windows(2).map(|w| w[1].iteration - w[0].iteration).collect();
        assert!(gaps.windows(2).all(|g| g[0] == g[1]), "{gaps:?}");
    }

    fn decoded(out: &SolveOutput) -> (WireSurfaceField, WireVolumeField) {
        let sf = WireSurfaceField::from_bytes(&out.surface_field.to_bytes().expect("encode")).expect("FXSF decodes");
        let vf = WireVolumeField::from_bytes(&out.volume_field.as_ref().expect("FXVF").to_bytes().expect("encode")).expect("FXVF decodes");
        (sf, vf)
    }

    /// Quadratic Tet10 elements run the same loop: the compliance falls, the volume target is met
    /// and the fields decode.
    #[test]
    fn tet10_design_improves_and_meets_the_volume() {
        let mut job = topology_cantilever_job(true);
        job.mesh.target_size_m = Some(0.01);
        job.export_volume_vtu = true;
        job.analysis = WireAnalysisType::TopologyOpt {
            volume_fraction: 0.5,
            penalty: 3.0,
            filter_radius_m: 0.0,
            max_iterations: 6,
            preserve_bc_regions: true,
            symmetry_plane: None,
            crisp_edges: true,
            min_member_thickness_m: 0.0,
        };
        let out = FieldCraftBackend.solve(&job, &mut no_progress()).expect("Tet10 topology solves");
        let t = out.summary.topology.clone().expect("topology summary");
        assert!((t.volume_fraction_achieved - 0.5).abs() < 0.02, "{t:?}");
        assert!(t.compliance_final_j < t.compliance_initial_j, "{t:?}");
        assert_history_ends_at_the_delivered_design(&t);
        assert!(out.summary.equilibrium_error_rel < 1e-4, "{}", out.summary.equilibrium_error_rel);
        let (sf, vf) = decoded(&out);
        assert_eq!(sf.frames.last().map(|f| f.label.as_str()), Some("final"));
        assert_eq!(sf.frames.first().map(|f| f.label.as_str()), Some("iter 0"));
        assert!(vf.field(FIELD_DENSITY).is_some_and(|d| d.values.iter().all(|v| (0.0..=1.0).contains(v))));
        let vtu = String::from_utf8(out.volume_vtu.expect("volume VTU")).expect("ASCII mesh.vtu");
        assert!(vtu.contains("Name=\"density\"") && vtu.contains("Name=\"Density_elem\""));
    }

    /// The same study gives the same design bit for bit, whatever the thread count.
    #[test]
    fn the_design_is_deterministic() {
        let mut job = topology_cantilever_job(false);
        job.mesh.target_size_m = Some(0.01);
        job.analysis = WireAnalysisType::TopologyOpt {
            volume_fraction: 0.4,
            penalty: 3.0,
            filter_radius_m: 0.0,
            max_iterations: 4,
            preserve_bc_regions: true,
            symmetry_plane: None,
            crisp_edges: true,
            min_member_thickness_m: 0.0,
        };
        let mut one = job.clone();
        one.limits.max_threads = Some(1);
        let a = FieldCraftBackend.solve(&one, &mut no_progress()).expect("solves");
        let mut many = job;
        many.limits.max_threads = Some(4);
        let b = FieldCraftBackend.solve(&many, &mut no_progress()).expect("solves");
        assert_eq!(a.summary.topology, b.summary.topology);
        assert_eq!(a.surface_field.to_bytes().expect("encode"), b.surface_field.to_bytes().expect("encode"));
    }
    /// The compliance history runs from iteration 0 to the delivered design: the whole run
    /// (`iterations + 1` values) unless an earlier, stiffer iterate was delivered (with its warning),
    /// and it always ends at the final compliance.
    fn assert_history_ends_at_the_delivered_design(t: &WireTopologySummary) {
        let h = &t.compliance_history_j;
        assert!(!h.is_empty() && h.len() <= t.iterations as usize + 1, "{t:?}");
        assert_eq!(h.last().copied(), Some(t.compliance_final_j), "{t:?}");
        assert_eq!(h.first().copied(), Some(t.compliance_initial_j), "{t:?}");
    }

    /// The Gate 13 cantilever with crisp edges on or off.
    fn gate_job(crisp_edges: bool) -> WireJob {
        let mut job = topology_cantilever_job(false);
        if let WireAnalysisType::TopologyOpt { crisp_edges: c, .. } = &mut job.analysis {
            *c = crisp_edges;
        }
        job
    }

    /// Crisp edges (density filter, Heaviside projection, β-continuation) leave the Gate 13
    /// design far less grey than the sensitivity-filtered SIMP (`M_n < 0.1`, under half the
    /// earlier measure) at no more than 10% more compliance, and end at the full sharpness.
    #[test]
    fn crisp_edges_cut_the_grey_measure_without_losing_stiffness() {
        let solve =
            |crisp: bool| FieldCraftBackend.solve(&gate_job(crisp), &mut no_progress()).expect("solves").summary.topology.expect("topology summary");
        let (old, crisp) = (solve(false), solve(true));
        assert_eq!(old.projection_beta, None);
        assert_eq!(crisp.projection_beta, Some(TOPOLOGY_PROJECTION_BETA_MAX));
        let (grey_old, grey_crisp) = (old.grey_measure.expect("grey"), crisp.grey_measure.expect("grey"));
        assert!(grey_crisp < 0.1 && grey_crisp < 0.5 * grey_old, "M_n {grey_crisp} against {grey_old}");
        assert!(crisp.compliance_final_j <= 1.10 * old.compliance_final_j, "{crisp:?} against {old:?}");
        assert!((crisp.volume_fraction_achieved - 0.45).abs() < 0.02, "{crisp:?}");
        assert_history_ends_at_the_delivered_design(&old);
        assert_history_ends_at_the_delivered_design(&crisp);
    }

    /// A variable whose step reverses has its move limit shrunk (down to the floor), one that
    /// keeps its direction has it grown back up to the crisp-edge cap, and a rise of `β` resets
    /// every limit.
    #[test]
    fn move_limits_shrink_on_reversal_and_grow_on_travel() {
        let mut moves = MoveLimits::new(2);
        // Variable 0 flips +, −, +, …; variable 1 keeps rising.
        let mut x = vec![0.5, 0.2];
        for k in 0..60 {
            let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
            let next = vec![x[0] + sign * moves.limit[0], (x[1] + moves.limit[1]).min(0.9)];
            moves.adapt(&x, &next);
            x = next;
            if k == 2 {
                assert!((moves.limit[0] - CRISP_MOVE_LIMIT * MOVE_SHRINK * MOVE_SHRINK).abs() < 1e-15, "{:?}", moves.limit);
            }
        }
        assert_eq!(moves.limit[0], MIN_MOVE_LIMIT);
        assert_eq!(moves.limit[1], CRISP_MOVE_LIMIT);
        // A shrunk limit grows back once the variable travels one way again.
        for _ in 0..40 {
            let next = vec![x[0] + 1e-3, x[1]];
            moves.adapt(&x, &next);
            x = next;
        }
        assert_eq!(moves.limit[0], CRISP_MOVE_LIMIT);
        moves.limit[0] = MIN_MOVE_LIMIT;
        moves.reset();
        assert_eq!(moves.limit, vec![CRISP_MOVE_LIMIT; 2]);
        assert_eq!(moves.last_step, vec![0.0; 2]);
    }

    /// The stall test needs the whole window within the tolerance: a two-state flip never passes,
    /// however its ends compare.
    #[test]
    fn compliance_stall_needs_a_flat_window() {
        let flat = [0.2, 0.15, 0.10478, 0.10475, 0.10472, 0.1047, 0.1047, 0.10469];
        assert!(compliance_stalled(&flat, STALL_WINDOW));
        let flipping = [0.2, 0.1077, 0.1096, 0.1077, 0.1096, 0.1077, 0.1096, 0.1077];
        assert!(!compliance_stalled(&flipping, STALL_WINDOW));
        assert!(!compliance_stalled(&flat[..STALL_WINDOW as usize], STALL_WINDOW), "too short a history");
        assert!(!compliance_stalled(&[f64::NAN; 8], STALL_WINDOW));
    }

    /// A run that did not settle hands back its stiffest sharp iterate only when the last design
    /// is clearly less stiff; a settled run, or a last design within the margin, is kept.
    #[test]
    fn an_unsettled_run_delivers_its_stiffest_sharp_iterate() {
        let solved = |compliance: f64| Solved { u: Vec::new(), compliance, energy: Vec::new(), factor_entries: 0 };
        let best = |iteration: u32, compliance: f64| Some(BestIterate { iteration, rho: Vec::new(), x: Vec::new(), solved: solved(compliance) });
        let limit = RunEnd::IterationLimit;
        // The 04 demo before the fix: the last iterate 0.1164 J against 0.1074 J at iteration 72.
        assert_eq!(stiffer_iterate(limit, 100, &solved(0.1164), best(72, 0.1074)).map(|b| b.iteration), Some(72));
        assert!(stiffer_iterate(RunEnd::Settled, 100, &solved(0.1164), best(72, 0.1074)).is_none(), "a settled run keeps its design");
        assert!(stiffer_iterate(limit, 100, &solved(0.1076), best(72, 0.1074)).is_none(), "within the margin");
        assert!(stiffer_iterate(limit, 100, &solved(0.1074), best(100, 0.1074)).is_none(), "the last is the best");
        assert!(stiffer_iterate(limit, 100, &solved(0.1164), None).is_none());
    }

    /// A compliance that drifts up and then levels out passes the stall test, so the run ends
    /// "converged" on its plateau; that ending is not a settled design, so the stiffer earlier
    /// sharp iterate is still delivered. With the plateau within the margin of the best, or a
    /// run that settled (no density moving), the last design is kept.
    #[test]
    fn a_stalled_run_on_a_worse_plateau_delivers_the_stiffer_iterate() {
        // Best 0.1000 J at update 40, then a drift up to a flat 0.1030 J (3% worse) from 45 to 50.
        let mut history = vec![0.5; 40];
        history.extend([0.1000, 0.1006, 0.1012, 0.1018, 0.1024, 0.1030, 0.10301, 0.10302, 0.10300, 0.10301, 0.10302]);
        assert_eq!(history.len(), 51);
        assert!(compliance_stalled(&history, STALL_WINDOW), "the plateau stalls");
        let solved = |compliance: f64| Solved { u: Vec::new(), compliance, energy: Vec::new(), factor_entries: 0 };
        let best = |compliance: f64| Some(BestIterate { iteration: 40, rho: Vec::new(), x: Vec::new(), solved: solved(compliance) });
        assert_eq!(stiffer_iterate(RunEnd::Stalled, 50, &solved(0.10302), best(0.1000)).map(|b| b.iteration), Some(40));
        assert!(stiffer_iterate(RunEnd::Stalled, 50, &solved(0.10302), best(0.1027)).is_none(), "a plateau within 0.5% keeps its design");
        assert!(stiffer_iterate(RunEnd::Settled, 50, &solved(0.10302), best(0.1000)).is_none(), "a settled design is kept");
    }

    /// The Gate 13 cantilever with room to settle (60 iterations, `β = 64` by update 37):
    /// the adaptive move limits damp the sharp phase's flip-flop, so its compliance never rises
    /// more than 0.5% from one update to the next, the run converges before its limit and its
    /// design is the stiffest of its sharp iterates to within the stall tolerance.
    #[test]
    fn the_sharp_phase_settles_without_oscillating() {
        let mut job = gate_job(true);
        if let WireAnalysisType::TopologyOpt { max_iterations, .. } = &mut job.analysis {
            *max_iterations = 60;
        }
        let t = FieldCraftBackend.solve(&job, &mut no_progress()).expect("solves").summary.topology.expect("topology summary");
        assert!(t.converged && t.iterations < 60, "{t:?}");
        assert_eq!(t.projection_beta, Some(TOPOLOGY_PROJECTION_BETA_MAX));
        // Ramp ⌊0.6 · 60⌋ = 36 updates, β doubling every 36 / 6 = 6: level 6 (β = 64) from update
        // 6 · 6 + 1 = 37 at the latest (a design that settles early moves on sooner).
        let sharp = t.compliance_history_j.get(37..).expect("a sharp phase");
        for w in sharp.windows(2) {
            assert!(w[1] <= 1.005 * w[0], "the compliance rose from {} to {}: {sharp:?}", w[0], w[1]);
        }
        let best = sharp.iter().copied().fold(f64::INFINITY, f64::min);
        assert!(t.compliance_final_j <= (1.0 + STALL_TOLERANCE) * best, "{} against {best}: {sharp:?}", t.compliance_final_j);
        assert_history_ends_at_the_delivered_design(&t);
    }

    /// With the margin at zero a run delivers its stiffest iterate whenever its last is any less
    /// stiff: the Gate 13 cantilever cut off at 24 iterations (measured: iteration 23 delivered),
    /// and at a 60% volume over 30 iterations, which stalls at update 29 (measured: iteration 27
    /// delivered). Every output is the delivered design's: the warning names it, the history ends
    /// at its compliance, the surface frames before "final" are all earlier iterations, the volume
    /// meets the target and the volume export is written.
    #[test]
    fn a_delivered_earlier_iterate_is_the_whole_result() {
        TEST_BEST_ITERATE_MARGIN.with(|m| m.set(Some(0.0)));
        for (n, target, ending) in [(24u32, 0.45, "reached its 24 iteration limit"), (30, 0.6, "stopped improving by iteration 29")] {
            let mut job = gate_job(true);
            job.export_volume_vtu = true;
            if let WireAnalysisType::TopologyOpt { max_iterations, volume_fraction, .. } = &mut job.analysis {
                *max_iterations = n;
                *volume_fraction = target;
            }
            let out = FieldCraftBackend.solve(&job, &mut no_progress()).expect("solves");
            let t = out.summary.topology.clone().expect("topology summary");
            let warnings = &out.summary.warnings;
            let w =
                warnings.iter().find(|w| w.contains("the stiffest found at the run's last edge sharpness")).unwrap_or_else(|| panic!("{warnings:?}"));
            assert!(w.contains(ending) && w.contains("(projection β = 64)"), "{w}");
            let delivered = t.compliance_history_j.len() - 1;
            assert!(delivered < t.iterations as usize, "{t:?}");
            assert!(w.contains(&format!("the result is iteration {delivered}'s design")), "{w}");
            assert_history_ends_at_the_delivered_design(&t);
            assert_eq!(out.summary.strain_energy_j, 0.5 * t.compliance_final_j);
            assert!((t.volume_fraction_achieved - target).abs() < 0.02, "{t:?}");
            let (sf, _) = decoded(&out);
            let (last, earlier) = sf.frames.split_last().expect("frames");
            assert_eq!(last.label, "final");
            assert_eq!((last.value, last.sample_index), (None, None));
            for f in earlier {
                let k: usize = f.label.strip_prefix("iter ").and_then(|k| k.parse().ok()).unwrap_or_else(|| panic!("{}", f.label));
                assert_eq!((f.value, f.sample_index), (Some(k as f64), None), "{}", f.label);
                assert!(k < delivered, "frame {} after the delivered iteration {delivered}", f.label);
            }
            assert!(out.volume_vtu.is_some());
        }
        TEST_BEST_ITERATE_MARGIN.with(|m| m.set(None));
    }

    /// The cantilever at 10 mm with `preserve_bc_regions` and the mirror plane given.
    fn restricted(symmetry_plane: Option<WireSymmetryAxis>, volume_fraction: f64) -> WireJob {
        let mut job = topology_cantilever_job(false);
        job.mesh.target_size_m = Some(0.01);
        job.analysis = WireAnalysisType::TopologyOpt {
            volume_fraction,
            penalty: 3.0,
            filter_radius_m: 0.0,
            max_iterations: 12,
            preserve_bc_regions: true,
            symmetry_plane,
            crisp_edges: true,
            min_member_thickness_m: 0.0,
        };
        job
    }

    /// The clamped `X_MIN` and loaded `X_MAX` faces stay solid: every node on them keeps
    /// ρ ≥ 0.99 (each touches only passive elements), while the design still meets its volume.
    #[test]
    fn supported_and_loaded_faces_stay_solid() {
        let out = FieldCraftBackend.solve(&restricted(None, 0.45), &mut no_progress()).expect("solves");
        let t = out.summary.topology.clone().expect("topology summary");
        assert!((t.volume_fraction_achieved - 0.45).abs() < 0.02, "{t:?}");
        assert!(t.compliance_final_j < t.compliance_initial_j, "{t:?}");
        assert!(!out.summary.warnings.iter().any(|w| w.contains("supported and loaded")), "{:?}", out.summary.warnings);
        let (_, vf) = decoded(&out);
        let density = vf.field(FIELD_DENSITY).expect("density");
        let mut on_faces = 0;
        for (x, rho) in vf.positions_m.iter().zip(&density.values) {
            if x[0].abs() < 1e-6 || (x[0] - 0.1).abs() < 1e-6 {
                on_faces += 1;
                assert!(*rho >= 0.99, "node {x:?} has ρ = {rho}");
            }
        }
        assert!(on_faces >= 8, "{on_faces} nodes on X_MIN and X_MAX");
        // The free design is not uniformly solid: somewhere it is void.
        assert!(density.values.iter().any(|v| *v < 0.25));
    }

    /// When the faces' elements alone would nearly fill the target, they are optimized like the
    /// rest, with a warning.
    #[test]
    fn too_large_a_preserved_region_is_freed_with_a_warning() {
        let out = FieldCraftBackend.solve(&restricted(None, 0.12), &mut no_progress()).expect("solves");
        assert!(out.summary.warnings.iter().any(|w| w.contains("supported and loaded")), "{:?}", out.summary.warnings);
        let t = out.summary.topology.clone().expect("topology summary");
        assert!((t.volume_fraction_achieved - 0.12).abs() < 0.02, "{t:?}");
    }

    /// Each element's own density (`Density_elem` of the volume VTU) and its centroid.
    fn element_densities(job: &WireJob) -> Vec<([f64; 3], f64)> {
        let mut job = job.clone();
        job.export_volume_vtu = true;
        let out = FieldCraftBackend.solve(&job, &mut no_progress()).expect("solves");
        let t = out.summary.topology.clone().expect("topology summary");
        assert!((t.volume_fraction_achieved - 0.45).abs() < 0.02, "{t:?}");
        let (_, vf) = decoded(&out);
        let vtu = String::from_utf8(out.volume_vtu.expect("volume VTU")).expect("ASCII mesh.vtu");
        let start = vtu.find("Name=\"Density_elem\"").expect("Density_elem");
        let body = &vtu[start..];
        let body = &body[body.find('\n').expect("array body") + 1..];
        let body = &body[..body.find("</DataArray>").expect("array end")];
        let rho: Vec<f64> = body.split_whitespace().map(|v| v.parse().expect("a number")).collect();
        assert_eq!(rho.len(), vf.tet_corners.len());
        vf.tet_corners
            .iter()
            .zip(rho)
            .map(|(t, r)| {
                let p = t.map(|v| vf.positions_m[v as usize].map(f64::from));
                ([0, 1, 2].map(|a| p.iter().map(|x| x[a]).sum::<f64>() / 4.0), r)
            })
            .collect()
    }

    /// The mean over the elements of `|ρ_e − ρ_m|`, `m` the element whose centroid lies nearest
    /// `e`'s mirrored across `y = H / 2`.
    fn mirror_mismatch(elements: &[([f64; 3], f64)], height: f64) -> f64 {
        let total: f64 = elements
            .iter()
            .map(|(c, rho)| {
                let m = [c[0], height - c[1], c[2]];
                let d2 = |x: &[f64; 3]| (0..3).map(|a| (x[a] - m[a]).powi(2)).sum::<f64>();
                let twin = elements.iter().min_by(|a, b| d2(&a.0).total_cmp(&d2(&b.0))).expect("an element");
                (rho - twin.1).abs()
            })
            .sum();
        total / elements.len() as f64
    }

    /// Mirror symmetry about the bounding box's Y midplane: |ρ(y) − ρ(H − y)| < 0.05 on average
    /// over the elements (exactly 0 up to the single-precision centroids), whereas the free
    /// design under the downward tip load is not mirror-symmetric on this unsymmetric mesh.
    #[test]
    fn a_y_symmetry_plane_mirrors_the_design() {
        let height = 0.03;
        let symmetric = mirror_mismatch(&element_densities(&restricted(Some(WireSymmetryAxis::Y), 0.45)), height);
        let free = mirror_mismatch(&element_densities(&restricted(None, 0.45)), height);
        println!("mean |ρ(y) − ρ(H − y)|: symmetric {symmetric:.5}, free {free:.5}");
        assert!(symmetric < 0.05, "symmetric {symmetric}");
        assert!(symmetric < 0.25 * free, "symmetric {symmetric} against free {free}");
    }

    /// A non-mutual mirror pairing (0 → 1, 1 → 2, 2 → 1, 3 → 3) groups {0, 1, 2} and {3}; the
    /// group shares its volume-weighted density (keeping its volume) and its sensitivity per unit
    /// volume, and a passive member keeps its value.
    #[test]
    fn mirror_groups_share_one_density_and_keep_their_volume() {
        let element = |volume: f64, x: f64| DesignElement { index: 0, dofs: Vec::new(), ke_upper: Vec::new(), volume, centroid: [x, 0.0, 0.0] };
        let elements = vec![element(1.0, 0.0), element(2.0, 1.0), element(1.0, 2.0), element(1.0, 3.0)];
        let groups = mirror_groups(&[1, 2, 1, 3]);
        assert_eq!(groups, vec![0, 0, 0, 3]);
        let rho = symmetrize(&[0.2, 0.5, 0.8, 0.3], &groups, &elements, |_| true, false);
        let shared = (0.2 + 2.0 * 0.5 + 0.8) / 4.0;
        for r in &rho[..3] {
            assert!((r - shared).abs() < 1e-15, "{rho:?}");
        }
        assert_eq!(rho[3], 0.3);
        let volume = |x: &[f64]| x.iter().zip(&elements).map(|(r, e)| r * e.volume).sum::<f64>();
        assert!((volume(&rho) - volume(&[0.2, 0.5, 0.8, 0.3])).abs() < 1e-15);
        let dc = symmetrize(&[-1.0, -4.0, -3.0, -2.0], &groups, &elements, |_| true, true);
        assert!(dc[..3].iter().zip(&elements).all(|(d, e)| (d / e.volume + 2.0).abs() < 1e-15), "{dc:?}");
        let held = symmetrize(&[1.0, 0.5, 0.8, 0.3], &groups, &elements, |e| e != 0, false);
        assert_eq!(held[0], 1.0);
        assert!((held[1] - 0.6).abs() < 1e-15 && (held[2] - 0.6).abs() < 1e-15, "{held:?}");
    }

    /// Multi-thread (`max_threads = 4`) and single-thread (`max_threads = 1`) topology runs
    /// produce bit-identical compliance, volume fraction, and element/nodal densities across
    /// both Tet4 crisp-edge and Tet10 studies.
    #[test]
    fn multi_thread_and_single_thread_topology_match() {
        let mut jobs = Vec::new();
        let mut tet4_crisp = topology_cantilever_job(false);
        tet4_crisp.export_volume_vtu = true;
        jobs.push(("tet4_crisp", tet4_crisp));

        let mut tet10 = topology_cantilever_job(true);
        tet10.mesh.target_size_m = Some(0.01);
        tet10.export_volume_vtu = true;
        if let WireAnalysisType::TopologyOpt { max_iterations, crisp_edges, .. } = &mut tet10.analysis {
            *max_iterations = 6;
            *crisp_edges = false;
        }
        jobs.push(("tet10_simp", tet10));

        for (label, base) in jobs {
            let mut single = base.clone();
            single.limits.max_threads = Some(1);
            let mut multi = base;
            multi.limits.max_threads = Some(4);

            let out1 = FieldCraftBackend.solve(&single, &mut no_progress()).expect("1-thread solves");
            let out4 = FieldCraftBackend.solve(&multi, &mut no_progress()).expect("4-thread solves");
            let t1 = out1.summary.topology.as_ref().expect("topology summary 1t");
            let t4 = out4.summary.topology.as_ref().expect("topology summary 4t");

            assert_eq!(t1.compliance_initial_j.to_bits(), t4.compliance_initial_j.to_bits(), "{label}: initial compliance");
            assert_eq!(t1.compliance_final_j.to_bits(), t4.compliance_final_j.to_bits(), "{label}: final compliance");
            assert_eq!(t1.volume_fraction_achieved.to_bits(), t4.volume_fraction_achieved.to_bits(), "{label}: volume fraction");
            assert_eq!(t1.compliance_history_j, t4.compliance_history_j, "{label}: history");
            assert_eq!(out1.surface_field.to_bytes().expect("encode 1t"), out4.surface_field.to_bytes().expect("encode 4t"), "{label}: surface");
            let (_, vf1) = decoded(&out1);
            let (_, vf4) = decoded(&out4);
            assert_eq!(
                vf1.field(FIELD_DENSITY).expect("density 1t").values,
                vf4.field(FIELD_DENSITY).expect("density 4t").values,
                "{label}: nodal densities"
            );
            assert_eq!(out1.volume_vtu, out4.volume_vtu, "{label}: element densities in VTU");
        }
    }

    /// Progress reporting always emits iteration 0 and the final (or converged) iteration while
    /// throttling intermediate emissions on fast meshes, and `FactorError::TooLarge` gives a
    /// user-facing meshing hint rather than an internal parameter name.
    #[test]
    fn progress_is_throttled_and_factor_limit_hint_is_user_facing() {
        let mut job = topology_cantilever_job(false);
        job.mesh.target_size_m = Some(0.01);
        let mut messages: Vec<String> = Vec::new();
        let mut fractions: Vec<f32> = Vec::new();
        let mut all: Vec<f32> = Vec::new();
        let mut sink = |stage: WireStage, msg: &str, frac: f32| {
            all.push(frac);
            if stage == WireStage::Solving && msg.starts_with("Topology iteration ") {
                messages.push(msg.to_string());
                fractions.push(frac);
            }
        };
        let out = FieldCraftBackend.solve(&job, &mut sink).expect("solves");
        let top = out.summary.topology.expect("topology summary");
        assert!(messages.len() >= 2, "expected at least iter 0 and final, got {messages:?}");
        assert_eq!(messages.first().map(String::as_str), Some("Topology iteration 0 of 20"));
        assert_eq!(messages.last().map(String::as_str), Some(format!("Topology iteration {} of 20", top.iterations).as_str()));
        assert!(messages.len() < top.iterations as usize + 1, "fast mesh should throttle intermediate progress: {messages:?}");
        assert!(fractions.iter().all(|f| (0.55..=0.95).contains(f)), "iteration fractions leave their band: {fractions:?}");
        assert!(fractions.windows(2).all(|w| w[0] < w[1]), "iteration fractions must increase: {fractions:?}");
        assert!(all.windows(2).all(|w| w[0] <= w[1]), "the overall bar went backwards: {all:?}");

        let err = factor_error(FactorError::TooLarge { entries: 100, limit: 50 }).to_string();
        assert!(err.contains("use a larger element size or linear elements"), "{err}");
        assert!(!err.contains("max_factor_entries"), "{err}");
    }
}
