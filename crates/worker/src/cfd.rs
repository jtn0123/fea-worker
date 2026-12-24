//! Phase 5A: internal and external airflow and conjugate heat transfer (CHT) on FieldCraft's
//! D3Q19 lattice Boltzmann solver ([`fieldcraft_lbm::solve_fluid`]).
//!
//! A CFD study needs no volume mesh: the CAD bodies are voxelised on a uniform grid of cubic
//! cells.
//!
//! - **External flow** (`WireFlowMode::External`): a wind tunnel around the bodies, every body an
//!   obstacle. It has its own solver on nested grids ([`tunnel`]), fine at the bodies and reaching
//!   far enough to stand for open air. The study's cell size (`cell_size_m`) is not that solver's:
//!   it is the size of the one uniform grid the results are given on, and the solver's own cells
//!   at the bodies, on which the heat is solved too, are 8/3 times finer (32 across a compact
//!   body that an automatic size gives 12, and an automatic size may give thin sections finer
//!   ones still).
//!   The results' box reaches 3 D upstream, 3 D downstream and 2 D to every side of the bodies,
//!   snapped to whole cells; D is the frontal size of the largest body, or of the largest group
//!   standing close together (the square root of the area their bounding box shows the flow).
//! - **Internal flow** (`WireFlowMode::Internal`): the box is the bodies' bounding box. A body
//!   whose bore runs through it (a hollow part: fluid cells outside the body, not connected to
//!   the walls, forming a path from the inlet layer to the outlet layer) is an obstacle and the
//!   flow runs through its bore; otherwise the solid block is taken as the fluid volume itself (a
//!   duct's air). The mode detected is reported in a warning. Every box face but the inlet and
//!   the outlet is a no-slip wall, and any cells the flow may not enter are blocked with box
//!   obstacles. The inlet and the outlet are the box faces at either end of `flow_axis`, or the
//!   box faces that named CAD faces (`inlet_face_refs`/`outlet_face_refs`, body-qualified, else
//!   `inlet_faces`/`outlet_faces`) look out of: their area-weighted normal is snapped to the
//!   nearest box face, so an L-bend (in on `XMin`, out on `YMax`) or any other pair of distinct
//!   box faces works; the inlet blows inward along its face's normal. A named port opens its box
//!   face only over the selected passage: for a fluid-volume model, fluid cells belonging to a
//!   picked face's body whose centres lie inside that face's projected triangles (preserving
//!   concavities and holes) on the port layer; for a hollow part, bore openings enclosed by and
//!   connected to the selected wall faces on that layer. Other fluid cells on that box face are
//!   blocked, with a warning. Faces of one port looking out of different sides are refused.
//! - **CHT** (`thermal_coupling`): the fluid carries heat, entering at `inlet_temp_c`; every
//!   obstacle body with a density, a conductivity and a specific heat conducts heat and
//!   generates its volume's share of `solid_heat_power_w`.
//!
//! **Walls** follow the bodies' true surfaces: the lattice's bounce-back is interpolated to
//! where each link crosses the surface ([`WallTreatment::Interpolated`]), CAD cylinders, cones
//! and spheres being solved exactly, not on their display triangles. A part that is itself the
//! fluid gets a [`casing`] with the part's surface as its inside; walls that lie on cell faces
//! act as the plain halfway bounce-back does. Interpolated walls do not conserve mass exactly,
//! and the inlet's cells never add up to a round bore's area, so an internal flow's inlet speed
//! is set from the opening's true area ([`inlet_areas`]) and a short balancing run
//! ([`balance_inlet`]) makes up what the walls lose: the flow through the middle of the passage
//! is the study's `U A`.
//!
//! The time step keeps the inlet's lattice Mach number at 0.069 at most for external flow and 0.038 for
//! internal flow, whose centreline and bend corners run at up to about 2.4× the inlet speed (at
//! most 0.139 when the grid's viscosity needs it, with a warning above 0.069), and the
//! relaxation times above their stability floors (the regularised collision close to ½): a
//! flow too fast for the grid to resolve laminarly gets Smagorinsky's subgrid model (with the
//! regularised collision), reported in a warning. The fluid starts at rest and its inlet rises
//! over 2.5 of the box's acoustic periods `4 L / c_s` along the flow (FieldCraft's `inlet_ramp`; that length
//! cancels the start-up pressure wave's fundamental), so no start-up wave rings through the box
//! and the air's density stays within 2 % of its rest value while it is set moving.
//!
//! Heat (CHT) never changes the flow, which is solved at one temperature with the air's real
//! conductivity. In a wind tunnel it is solved on the tunnel's own cells, halved again next to the
//! walls where the film of warm air is thin ([`heat`]): once, in the mean flow, when that stands
//! still, and stepped along with the flow in a wake that sheds, whose eddies carry heat no mean
//! flow knows of.
//!
//! In internal flow a monolithic cell-centered finite-volume advection–diffusion solver
//! ([`cht::solve_cht`]) takes the velocity on the flow's cells:
//! - The LBM flow solve always runs isothermally (no artificial thermal diffusivity boost and no
//!   solid heat-capacity scaling).
//! - Steady (or second-half time-averaged, for LES) cell-centered fluid velocities are projected
//!   onto staggered MAC faces via a D-ILU(0)-preconditioned CG Poisson solve so every fluid cell
//!   satisfies discrete mass conservation `Σ F_f = 0` to `< 1e-10`.
//! - Solid and fluid energy equations are assembled monolithically over `fluid ∪ conducting_solid`
//!   using real fluid conductivity `k_f` (plus Smagorinsky eddy conductivity `k_t` when LES is
//!   active), harmonic-mean face conductances across solid–fluid interfaces, and the Patankar
//!   Power-Law scheme (strict M-matrix for all Péclet numbers -> zero numerical undershoot below
//!   `T_inlet`), solved with row-equilibrated D-ILU(0) + BiCGSTAB.
//!
//! The run stops once the flow is steady or after `max_steps` time steps. Steady means the
//! whole velocity field (and, with heat, the temperature of the fluid and the conducting solids)
//! and the reported force (the bodies' drag, or the duct walls' force) each changed by less than
//! 10⁻³ of their size over a window of a quarter flow-through, two windows running, after the
//! inlet ramp; a duct flow with the subgrid model is judged on running means instead, and a wind
//! tunnel's by its own rule on window means ([`tunnel`]): also a wake that keeps shedding settles
//! once its mean forces do, and a warning says that they are time means and over how long. The summary
//! records why the run stopped and each quantity's last change, and a run stopped by its limit
//! says so in a "Not converged" warning.
//!
//! Results:
//! - [`WireCfdSummary`]: the peak speed, the mean inlet and outlet pressures and their drop,
//!   the drag and lift on the bodies (the force the fluid exerts, along and across the flow),
//!   the Reynolds number ρ U L / μ, the temperatures (°C) and up to 16 streamlines. A wind
//!   tunnel's forces and flow are means over the same last windows of its run; a duct's forces
//!   and inlet and outlet pressures are means over the run's second half: the weakly
//!   compressible scheme's start-up pressure waves, and eddies, make single readings swing
//!   several times the mean drag. The inlet and outlet pressures are those at the centres
//!   of the first and the last layer of cells (a duct's inlet from the line through the layers
//!   after it, [`INLET_FIT_LAYERS`]), so the drop spans the box's length less one cell. L is the
//!   bodies' larger side extent (external flow), the
//!   duct's hydraulic diameter (a solid block taken as the fluid) or the bore's equivalent
//!   diameter (a hollow part).
//! - `surface_field.bin` (`FXSF` v2), one frame: the CAD faces, then a mid-plane slice (holding
//!   the flow axis and the box's longer side axis, or the inlet's and the outlet's axes when they
//!   differ), with `velocity_mag` (m/s), `pressure` (Pa) and, with heat, `temperature` (°C) at
//!   every node, and zero displacements.
//! - `volume_field.bin` (`FXVF` v1), for SolidCraft's live section-cut plane: a regular grid of
//!   at most 22 × 18 × 18 vertices over the box, each grid cube split into five tetrahedra
//!   (alternating with the parity of `i + j + k`, so neighbouring cubes share their face
//!   diagonals and the mesh has no cracks), with the same fields and the velocity components
//!   `velocity_x`, `velocity_y`, `velocity_z` (m/s, zero inside solids) sampled trilinearly from
//!   the lattice. A wind tunnel keeps the whole box, its bodies included; internal flow keeps only
//!   the cubes that reach into the fluid (or, with heat, a conducting wall), so a cut through a
//!   bend shows the duct and not the empty corner of its box.
//! - `mesh.vtu`, when the job asks for the volume export: the full-resolution lattice, one
//!   `VTK_VOXEL` per cell (fluid and solid), with the velocity, speed, pressure and (with heat)
//!   temperature of the summary's frame and the `solid` and `body_id` cell markers
//!   ([`vtu::lattice_volume_vtu`]); a lattice over [`VOLUME_VTU_MAX_CELLS`] cells is left out with
//!   a warning, and the export falls back to the section field.

#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unimplemented, clippy::todo, clippy::unreachable)]
#![forbid(unsafe_code)]

mod cht;
mod heat;
mod multigrid;
mod octree;
mod tunnel;

pub use tunnel::drag_accuracy_oracle;

use std::collections::VecDeque;
use std::time::Instant;

use fieldcraft_lbm::voxel::{Grid, decide_near_curved, voxelise};
use fieldcraft_lbm::{FluidResult, Limits, Obstacle, StopReason, solve_fluid};
use fieldcraft_mesh::surface::{BoundarySurface, SurfaceOptions};
use fieldcraft_mesh::tet::geometry::AnalyticSurface;
use fieldcraft_model::steps::MAX_MONITOR_FACES;
use fieldcraft_model::units::CELSIUS_ZERO;
use fieldcraft_model::{
    Averaging, BoxFace, BoxFaces, Collision, FaceCondition, FlowMonitor, Fluid, FluidBoundary, FluidDomain, GeometryRef, Material, Model, Outflow,
    Procedure, Profile, Steady, Step, Turbulence, WallTreatment,
};
use fx_sim_wire::{
    FIELD_PRESSURE, FIELD_TEMPERATURE, FIELD_VELOCITY_MAG, FIELD_VELOCITY_X, FIELD_VELOCITY_Y, FIELD_VELOCITY_Z, FieldLocation, PROTOCOL_VERSION,
    SurfaceFrame, WireAnalysisType, WireCfdConvergence, WireCfdResidual, WireCfdStopReason, WireCfdSummary, WireFaceRef, WireFlowAxis, WireFlowMode,
    WireGeometry, WireJob, WireMaterial, WireResultSummary, WireStage, WireStreamline, WireSurfaceField, WireVolumeField, WireVolumeScalar,
};

use crate::assembly::Assembly;
use crate::errors::WorkerError;
use crate::oracles::{Check, OracleResult};
use crate::{ProgressSink, SolveOutput, scalar_field, vtu, worker_info};

/// The owner named in a CFD study's input errors.
const OWNER: &str = "CFD study";
/// The fluid domain, its step and its material in the FieldCraft model.
const DOMAIN: &str = "Channel";
const STEP: &str = "Flow";
const FLUID_MATERIAL: &str = "Fluid";

/// The most cells an automatically sized grid has; the spacing grows until it fits.
const AUTO_MAX_CELLS: usize = 200_000;
/// The same for a wind tunnel, whose padding is most of its cells.
const EXTERNAL_AUTO_MAX_CELLS: usize = 320_000;
/// The most cells a grid of a given cell size may have.
const MAX_CELLS: usize = 4_000_000;
/// Cells across the bodies' frontal size ([`frontal_size`], external flow) or across the duct's
/// hydraulic or the bore's equivalent diameter (internal flow) when the cell size is automatic.
const EXTERNAL_CELLS_ACROSS: f64 = 12.0;
const INTERNAL_CELLS_ACROSS: f64 = 10.0;
/// The least τ − ½ an automatically sized internal grid keeps at [`INTERNAL_LATTICE_SPEED`],
/// budget permitting, and the largest cell Reynolds number `U Δx / ν` that gives it
/// (τ − ½ = 3 u_lat / Re_cell). A 60 × 20 × 20 mm leg with a 20 × 40 × 20 mm riser at 0.2 m/s
/// diverged on the 2.3 mm cells that ten across the duct would give (Re_cell 30, τ − ½ = 0.006).
const INTERNAL_AUTO_TAU_EXCESS: f64 = 0.01;
const INTERNAL_AUTO_CELL_RE: f64 = 3.0 * INTERNAL_LATTICE_SPEED / INTERNAL_AUTO_TAU_EXCESS;
/// The padding of the grid a wind tunnel's results are given on, in frontal sizes
/// ([`frontal_size`]). The tunnel itself reaches further ([`tunnel::Nest`]).
const PAD_UPSTREAM: f64 = 3.0;
const PAD_DOWNSTREAM: f64 = 3.0;
const PAD_SIDE: f64 = 2.0;
/// The fewest cells across a duct's cross-section.
const MIN_CELLS_ACROSS: usize = 3;

/// The inlet's lattice speed u Δt / Δx: the preferred one, and the bounds (Mach = u √3, so
/// 0.04 is Mach 0.069 and 0.08 is Mach 0.139). A bluff body speeds the flow up around its
/// edges by about 1.4×, which keeps the largest local Mach number below FieldCraft's
/// compressibility warning at 0.1 (Gate 15's cube: 0.096).
const LATTICE_SPEED: f64 = 0.04;
/// The preferred inlet lattice speed of internal flow (Mach 0.038). A duct's flow runs up to
/// about 2.4× its mean speed on its centreline and round a bend's inner corner, which at 0.04
/// reached a local Mach number of 0.13 and a 2 % density spread (Gate 15's duct and the L-bend
/// test); at 0.022 the peak stays below Mach 0.1 and the spread below 1 %. A grid whose
/// viscosity needs it (τ − ½ at least [`TAU_MARGIN`]) runs faster.
const INTERNAL_LATTICE_SPEED: f64 = 0.022;
const MAX_LATTICE_SPEED: f64 = 0.08;
const MIN_LATTICE_SPEED: f64 = 0.01;
/// The inlet ramp in acoustic periods `4 L / c_s` of the box. FieldCraft's `inlet_ramp` leaves
/// `|cos(π m)| / |4 m² − 1|` of a sudden start's pressure wave, zero at m = 1.5, 2.5, …; 2.5
/// also keeps the pressure that accelerates the box's air, about `3 L du/dt ≈ 0.68 u / m` in
/// lattice density, below FieldCraft's 2 % low-Mach envelope (1.5 leaves 2–3 %).
const RAMP_PERIODS: f64 = 2.5;
/// The longest share of the run the inlet ramp may take.
const MAX_RAMP_SHARE: f64 = 0.5;
/// The least τ − ½ kept for a laminar flow and for the fluid's heat (FieldCraft refuses below
/// 0.005).
const TAU_MARGIN: f64 = 0.006;
/// Below this τ − ½ a laminar flow uses the regularized collision, which damps the non-hydrodynamic
/// modes that grow from a sharp corner at a relaxation time this close to ½ (the bend above on
/// 1.5 mm cells, τ − ½ = 0.006: BGK diverges, regularized runs).
const TAU_REGULARIZED: f64 = 0.008;
/// The least τ − ½ with the subgrid model (FieldCraft refuses below 0.0001).
const TAU_MARGIN_TURBULENT: f64 = 0.0002;
/// Smagorinsky's constant (Lilly's value) and the turbulent Prandtl number.
const SMAGORINSKY: f64 = 0.17;
const TURBULENT_PRANDTL: f64 = 0.9;
/// The steady-state rule's relative change: every monitored quantity's relative spread over a
/// window (FieldCraft's measure: `‖max q − min q‖ / max ‖q‖` over the window's samples, the
/// whole velocity and temperature fields included) must stay below it for two windows running.
const STEADY_TOLERANCE: f64 = 1e-3;
/// The steady-state window in flow-through times `L / U` (L the box's length along the flow, or
/// along the inlet's and the outlet's axes of a bend). A window fixed in flow time, not a share of
/// the step limit, gives the tolerance one meaning whatever the limit: a field drifting toward its
/// steady state (Gate 15's duct and the L-bend settle about one flow-through per e-fold) is within
/// about 0.4 % of it when the rule fires.
const STEADY_WINDOW_FLOWS: f64 = 0.25;
/// A flow with the subgrid model (a wake that sheds eddies) never stops fluctuating, so its rule
/// judges running means instead (statistically steady): they start this many flow-throughs after
/// the inlet ramp, once the start-up has been carried out of the box. Gate 15's cube (Re 2640)
/// keeps a 2.6e-3 field and a 1.5e-2 drag spread per window however long it runs.
const STEADY_AVERAGE_FLOWS: f64 = 1.0;
/// The frames the solve writes after the initial field: the pressures are averaged over those
/// in the run's second half, where start-up pressure waves have mostly left.
const FRAMES: u32 = 8;
/// A box wall within this share of a cell of the part's own face stands on it.
const WALL_FIT: f64 = 1e-6;
/// The most cells of the grid that looks for a bore ([`find_bore`]).
const SURVEY_MAX_CELLS: usize = 1_500_000;
/// Interpolated walls send back a little more or less fluid than they receive, most where the
/// uniform inlet meets a wall between cell centres. A short run of this many flow-throughs after
/// the inlet ramp measures it, and the inlet makes up for it when it exceeds the tolerance.
const BALANCE_FLOWS: f64 = 0.5;
const BALANCE_TOLERANCE: f64 = 0.01;
/// The largest correction the balance makes to the inlet's speed.
const BALANCE_LIMIT: f64 = 0.2;
/// A flow that changes by more than this between the inlet and the outlet is reported.
const LEAK_WARNING: f64 = 0.03;
/// Openings with less than this share of the largest one's area do not size the grid, and are
/// not reported as narrow ([`openings`]).
const MINOR_OPENING: f64 = 0.1;
/// The cells between a box face and the plane its flow is measured on ([`flow_through`]).
const FLOW_DEPTH: usize = 2;
/// A duct's inlet pressure is read off the line through this many layers of cells after the
/// first: the uniform inlet meets the walls in the first layer, whose own pressure spikes on
/// cells coarse for the flow (a square duct at Re 400 on 24 cells: by a sixth of the whole drop;
/// at Re 50 and 100 the layer lies on the line to 0.6 %). The layers must hold as many fluid
/// cells as the first, to within one part in [`INLET_FIT_SAME_PASSAGE`].
const INLET_FIT_LAYERS: usize = 5;
const INLET_FIT_SAME_PASSAGE: usize = 10;
/// The cell Reynolds number above which a laminar duct is reported as coarsely resolved: the
/// thin layers after a uniform inlet ring and can diverge (Re 400: +13 to +16 % at 15 to 17, +6 %
/// at 12.5, before the inlet line).
const COARSE_CELL_RE: f64 = 13.0;
/// A passage with fewer cells than this across its narrowest place is reported. A round bore at
/// Re 20 and 50 loses 4 % of its flow to its walls on 8 cells, but 12 to 29 % on 4 to 6, where
/// some runs diverge.
const NARROW_CELLS: usize = 7;
/// The share of wall links left halfway from which FieldCraft's note reaches the user.
const HALFWAY_SHARE: f64 = 0.1;
/// The Reynolds number above which duct flow is turbulent (Reynolds' classical value).
const TURBULENT_DUCT_RE: f64 = 2300.0;
/// The finer cells per cell side that measure the inlet's true area ([`inlet_areas`]), and the
/// most of them in all.
const AREA_SUBCELLS: usize = 16;
const AREA_MAX_CELLS: usize = 4_000_000;
/// The obstacle around a part taken as the fluid ([`casing`]), and its outside.
const CASING: &str = "Casing";
const CASING_OUTER_FACE: &str = "casing_outside";
/// The most box obstacles that block cells the flow may not enter.
const MAX_BLOCKS: usize = 4000;

/// Streamlines: seeds per side of the inlet grid, points per line, the step in cells and the
/// central share of the inlet the seeds span.
const SEEDS_PER_SIDE: usize = 4;
const STREAMLINE_POINTS: usize = 48;
const STREAMLINE_STEP: f64 = 0.6;
const STREAMLINE_SPAN: f64 = 0.7;
/// A streamline stops where the speed falls below this share of the inlet's.
const STREAMLINE_STALL: f64 = 1e-5;

/// The FXSF face name of the mid-plane slice (after the CAD faces).
pub const SLICE_FACE: &str = "cfd_mid_plane";

/// The `FXVF` section-cut grid: most vertices along the box's longest axis and along the others,
/// and most tetrahedra.
const VOLUME_LONG_VERTICES: usize = 22;
const VOLUME_SHORT_VERTICES: usize = 18;
const VOLUME_MAX_TETS: usize = 25_000;
/// Most lattice cells the volume export (`mesh.vtu`) writes. The appended binary voxel costs
/// about 79 bytes (eight `Int32` connectivity indices, its offset and type, five or six `Float32`
/// values, its `solid` and `body_id` markers, and a `Float32` corner point; measured: the CFD
/// demo's 152 064 cells write 12.0 MB in a few milliseconds), so this cap keeps the document
/// under about 80 MB, a sixth of the app's 512 MiB result cache, and far inside the `Int32`
/// indices; a finer lattice than that is a study whose volume is better cut than exported. The
/// automatic grid ([`AUTO_MAX_CELLS`]) always fits.
const VOLUME_VTU_MAX_CELLS: usize = 1_000_000;

/// A CFD study's inputs, read from [`WireAnalysisType::CfdFlow`].
#[derive(Debug, Clone, Copy)]
struct CfdParams {
    mode: WireFlowMode,
    axis: WireFlowAxis,
    /// The box faces the flow enters and leaves by (the ends of `axis` unless an internal study
    /// names its inlet or outlet faces; see [`ports`]).
    inlet: BoxFace,
    outlet: BoxFace,
    velocity: f64,
    outlet_pressure: f64,
    density: f64,
    viscosity: f64,
    conductivity: f64,
    specific_heat: f64,
    cell_size: f64,
    max_steps: u32,
    thermal: bool,
    inlet_temp_c: f64,
    power: f64,
    turbulence: bool,
}

impl CfdParams {
    fn of(job: &WireJob) -> Result<CfdParams, WorkerError> {
        match job.analysis {
            WireAnalysisType::CfdFlow {
                mode,
                flow_axis,
                inlet_velocity_m_s,
                outlet_pressure_pa,
                fluid_density_kg_m3,
                fluid_viscosity_pa_s,
                fluid_conductivity_w_m_k,
                fluid_specific_heat_j_kg_k,
                cell_size_m,
                max_steps,
                thermal_coupling,
                inlet_temp_c,
                solid_heat_power_w,
                turbulence,
                ..
            } => Ok(CfdParams {
                mode,
                axis: flow_axis,
                inlet: BoxFace::of(flow_axis.axis(), flow_axis.sign() < 0.0),
                outlet: BoxFace::of(flow_axis.axis(), flow_axis.sign() > 0.0),
                velocity: inlet_velocity_m_s,
                outlet_pressure: outlet_pressure_pa,
                density: fluid_density_kg_m3,
                viscosity: fluid_viscosity_pa_s,
                conductivity: fluid_conductivity_w_m_k,
                specific_heat: fluid_specific_heat_j_kg_k,
                cell_size: cell_size_m,
                max_steps,
                thermal: thermal_coupling,
                inlet_temp_c,
                power: solid_heat_power_w,
                turbulence,
            }),
            _ => Err(WorkerError::Internal("the CFD pipeline was given a study that is not a CFD flow".into())),
        }
    }

    /// The flow's inputs in range; the thermal ones only with heat.
    fn validate(&self) -> Result<(), WorkerError> {
        let bad = |message: String, hint: &str| Err(WorkerError::invalid_hint(Some(OWNER), message, hint));
        if !(self.velocity > 0.0 && self.velocity <= 200.0) {
            return bad(format!("the inlet velocity must be above 0 and at most 200 m/s, got {}", self.velocity), "Give an inlet speed in m/s.");
        }
        if !self.outlet_pressure.is_finite() || self.outlet_pressure.abs() > 1e9 {
            return bad(format!("the outlet pressure is {} Pa", self.outlet_pressure), "Give a gauge outlet pressure in Pa (0 for ambient).");
        }
        if !(self.density > 0.0 && self.density.is_finite()) {
            return bad(format!("the fluid density must be positive, got {}", self.density), "Air at 20 °C is 1.204 kg/m³.");
        }
        if !(self.viscosity > 0.0 && self.viscosity.is_finite()) {
            return bad(format!("the fluid viscosity must be positive, got {}", self.viscosity), "Air at 20 °C is 1.825e-5 Pa·s.");
        }
        if !(50..=50_000).contains(&self.max_steps) {
            return bad(format!("the step count must be 50 to 50000, got {}", self.max_steps), "Give at most 50000 time steps.");
        }
        if !(self.cell_size >= 0.0 && self.cell_size.is_finite()) {
            return bad(format!("the cell size must be 0 (automatic) or positive, got {}", self.cell_size), "Give 0 for an automatic cell size.");
        }
        if self.thermal {
            if !(self.conductivity > 0.0 && self.conductivity.is_finite()) {
                return bad(format!("the fluid conductivity must be positive, got {}", self.conductivity), "Air at 20 °C is 0.0257 W/(m·K).");
            }
            if !(self.specific_heat > 0.0 && self.specific_heat.is_finite()) {
                return bad(format!("the fluid specific heat must be positive, got {}", self.specific_heat), "Air at 20 °C is 1007 J/(kg·K).");
            }
            if !(self.inlet_temp_c >= -CELSIUS_ZERO && self.inlet_temp_c <= 5000.0) {
                return bad(
                    format!("the inlet temperature must be −273.15 to 5000 °C, got {}", self.inlet_temp_c),
                    "Give the inlet temperature in °C.",
                );
            }
            if !(self.power >= 0.0 && self.power <= 1e7) {
                return bad(format!("the solid heat power must be 0 to 1e7 W, got {}", self.power), "Give the heat the parts generate in W.");
            }
        }
        Ok(())
    }

    fn kinematic_viscosity(&self) -> f64 {
        self.viscosity / self.density
    }

    /// The unit vector the flow enters along: into the box through the inlet face.
    fn inlet_dir(&self) -> [f64; 3] {
        inward(self.inlet)
    }
}

/// The unit vector pointing into the box through `face`.
fn inward(face: BoxFace) -> [f64; 3] {
    let mut d = [0.0; 3];
    if let Some(c) = d.get_mut(face.axis()) {
        *c = if face.is_max() { -1.0 } else { 1.0 };
    }
    d
}

/// The index of the layer of cells next to `face`.
fn face_layer(grid: &Grid, face: BoxFace) -> usize {
    if face.is_max() { grid.cells[face.axis()].saturating_sub(1) } else { 0 }
}

/// The CAD faces of an internal study's named inlet or outlet: their area and their
/// area-weighted centroid and outward normal, and each face on its own.
#[derive(Debug, Clone)]
struct PortFaces {
    area: f64,
    centroid: [f64; 3],
    normal: [f64; 3],
    faces: Vec<PickedFace>,
}

/// One picked CAD face of a port: its global name (for messages), its 0-based body index, its
/// area, its area-weighted outward normal vector (length = net projected area) and its
/// triangulation in metres.
#[derive(Debug, Clone, Default)]
struct PickedFace {
    name: String,
    body: usize,
    area: f64,
    vector: [f64; 3],
    triangles: Vec<[[f64; 3]; 3]>,
}

/// The global face indices of a port: its body-qualified `refs` when there are any, else its
/// `names` (global names, or a name of the first body's faces); an unknown one is an input
/// error naming `owner`.
fn port_ids(asm: &Assembly<'_>, owner: &str, names: &[String], refs: &[WireFaceRef]) -> Result<Vec<u32>, WorkerError> {
    if !refs.is_empty() {
        return asm.resolve(owner, refs);
    }
    let g: &WireGeometry = &asm.geometry;
    names
        .iter()
        .map(|name| {
            let global = g.faces.iter().position(|f| f.persistent_name == *name).and_then(|i| u32::try_from(i).ok());
            let local = || asm.face_id(&WireFaceRef { body: 0, face: name.clone() });
            global.or_else(local).ok_or_else(|| WorkerError::UnknownFace { owner: owner.to_string(), face: name.clone() })
        })
        .collect()
}

/// The area, centroid and unit outward normal of the CAD faces `ids` of the assembly's
/// geometry, and each face's own, or an input error naming `owner`.
fn port_faces(asm: &Assembly<'_>, owner: &str, ids: &[u32]) -> Result<PortFaces, WorkerError> {
    let g: &WireGeometry = &asm.geometry;
    let mut faces: Vec<PickedFace> = ids
        .iter()
        .map(|&id| PickedFace {
            name: g.faces.get(id as usize).map_or_else(|| id.to_string(), |f| f.persistent_name.clone()),
            body: asm.body_of_face(id),
            ..PickedFace::default()
        })
        .collect();
    let (mut area, mut moment, mut vector) = (0.0, [0.0; 3], [0.0; 3]);
    for (tri, face) in g.triangles.iter().zip(&g.tri_face) {
        let Some(picked) = ids.iter().position(|id| id == face).and_then(|k| faces.get_mut(k)) else {
            continue;
        };
        let [a, b, c] = tri.map(|v| g.positions_m.get(v as usize).copied().unwrap_or([0.0; 3]));
        let n = cross(sub(b, a), sub(c, a));
        let da = 0.5 * norm(n);
        area += da;
        picked.area += da;
        picked.triangles.push([a, b, c]);
        for k in 0..3 {
            moment[k] += da * (a[k] + b[k] + c[k]) / 3.0;
            vector[k] += 0.5 * n[k];
            picked.vector[k] += 0.5 * n[k];
        }
    }
    let length = norm(vector);
    if !(area > 0.0 && area.is_finite() && length > 1e-9 * area) {
        return Err(WorkerError::invalid_hint(
            Some(owner),
            "the named faces have no area facing out of the part",
            "Name the flat end faces the flow enters or leaves by.",
        ));
    }
    Ok(PortFaces { area, centroid: moment.map(|m| m / area), normal: vector.map(|v| v / length), faces })
}

/// The box face a port's outward normal looks out of (its largest component's axis and sign).
fn snap(normal: [f64; 3]) -> BoxFace {
    let axis = (0..3).fold(0, |best, a| if normal[a].abs() > normal[best].abs() { a } else { best });
    BoxFace::of(axis, normal[axis] > 0.0)
}

/// One triangle of a named port face projected onto its box face's transverse plane `(u, v)`,
/// together with its corners' axial coordinates along the box face's normal axis.
#[derive(Debug, Clone, Copy)]
struct PortTriangle {
    uv: [[f64; 2]; 3],
    axial: [f64; 3],
    bbox: [f64; 4],
    area2: f64,
}

impl PortTriangle {
    fn from_3d(tri: [[f64; 3]; 3], axis: usize, [u, v]: [usize; 2]) -> Option<PortTriangle> {
        if !tri.iter().flatten().all(|c| c.is_finite()) {
            return None;
        }
        let uv = tri.map(|p| [p[u], p[v]]);
        let area2 = cross2(uv[0], uv[1], uv[2]);
        if !area2.is_finite() || area2.abs() <= 1e-24 {
            return None;
        }
        let u_min = uv[0][0].min(uv[1][0]).min(uv[2][0]);
        let v_min = uv[0][1].min(uv[1][1]).min(uv[2][1]);
        let u_max = uv[0][0].max(uv[1][0]).max(uv[2][0]);
        let v_max = uv[0][1].max(uv[1][1]).max(uv[2][1]);
        Some(PortTriangle { uv, axial: tri.map(|p| p[axis]), bbox: [u_min, v_min, u_max, v_max], area2 })
    }

    /// If `q` lies inside the projected triangle or within `eps` of its boundary, returns the
    /// linearly interpolated axial coordinate of the triangle at `q`.
    fn axial_at(&self, q: [f64; 2], eps: f64) -> Option<f64> {
        if q[0] < self.bbox[0] - eps || q[0] > self.bbox[2] + eps || q[1] < self.bbox[1] - eps || q[1] > self.bbox[3] + eps {
            return None;
        }
        let [a, b, c] = self.uv;
        let inv = 1.0 / self.area2;
        let w0 = cross2(b, c, q) * inv;
        let w1 = cross2(c, a, q) * inv;
        let w2 = cross2(a, b, q) * inv;
        if w0 >= 0.0 && w1 >= 0.0 && w2 >= 0.0 {
            return Some(w0 * self.axial[0] + w1 * self.axial[1] + w2 * self.axial[2]);
        }
        if segment_distance(a, b, q) <= eps || segment_distance(b, c, q) <= eps || segment_distance(c, a, q) <= eps {
            let c0 = w0.max(0.0);
            let c1 = w1.max(0.0);
            let c2 = w2.max(0.0);
            let sum = c0 + c1 + c2;
            if sum > 0.0 {
                return Some((c0 * self.axial[0] + c1 * self.axial[1] + c2 * self.axial[2]) / sum);
            }
        }
        None
    }
}

/// One picked CAD face projected onto its box face, keeping its owning body and exact
/// triangulation (preserving concavities and holes).
#[derive(Debug, Clone)]
struct PortFace {
    body: usize,
    bbox: [f64; 4],
    triangles: Vec<PortTriangle>,
}

impl PortFace {
    fn new(face: BoxFace, picked: &PickedFace) -> Option<PortFace> {
        if !picked.area.is_finite() || picked.area <= 0.0 {
            return None;
        }
        let axis = face.axis();
        let uv = transverse(axis);
        let triangles: Vec<PortTriangle> = picked.triangles.iter().filter_map(|&t| PortTriangle::from_3d(t, axis, uv)).collect();
        let first = triangles.first()?;
        let bbox = triangles
            .iter()
            .skip(1)
            .fold(first.bbox, |acc, t| [acc[0].min(t.bbox[0]), acc[1].min(t.bbox[1]), acc[2].max(t.bbox[2]), acc[3].max(t.bbox[3])]);
        Some(PortFace { body: picked.body, bbox, triangles })
    }

    /// Whether `q` (in transverse `(u, v)` coordinates) lies on one of this face's triangles
    /// whose axial coordinate sits within the port's box-face cell layer `[0, spacing]`.
    fn covers_in_layer(&self, q: [f64; 2], face: BoxFace, box_plane: f64, spacing: f64, eps: f64) -> bool {
        if q[0] < self.bbox[0] - eps || q[0] > self.bbox[2] + eps || q[1] < self.bbox[1] - eps || q[1] > self.bbox[3] + eps {
            return false;
        }
        self.triangles.iter().any(|tri| {
            let Some(axial) = tri.axial_at(q, eps) else {
                return false;
            };
            let depth = if face.is_max() { box_plane - axial } else { axial - box_plane };
            depth >= -eps && depth <= spacing + eps
        })
    }
}

/// A named port's extent on its box face: each picked CAD face's owning body and exact
/// projected triangles in the face's two transverse coordinates ([`transverse`]).
#[derive(Debug, Clone)]
struct PortMask {
    /// `"inlet"` or `"outlet"`, for messages.
    what: &'static str,
    face: BoxFace,
    faces: Vec<PortFace>,
}

impl PortMask {
    fn new(what: &'static str, face: BoxFace, port: &PortFaces) -> PortMask {
        let faces = port.faces.iter().filter_map(|f| PortFace::new(face, f)).collect();
        PortMask { what, face, faces }
    }
}

/// An internal study's named ports: the inlet's equivalent diameter (when it is named) and
/// the extent of each named port on its box face.
#[derive(Debug, Clone, Default)]
struct Ports {
    inlet_diameter: Option<f64>,
    masks: Vec<PortMask>,
}

/// `(b − a) × (c − a)` in the plane.
fn cross2(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

/// Distance from `q` to the segment `[a, b]` in the plane.
fn segment_distance(a: [f64; 2], b: [f64; 2], q: [f64; 2]) -> f64 {
    let d = [b[0] - a[0], b[1] - a[1]];
    let len2 = d[0] * d[0] + d[1] * d[1];
    let t = if len2 > 0.0 { (((q[0] - a[0]) * d[0] + (q[1] - a[1]) * d[1]) / len2).clamp(0.0, 1.0) } else { 0.0 };
    let (x, y) = (a[0] + t * d[0] - q[0], a[1] + t * d[1] - q[1]);
    (x * x + y * y).sqrt()
}

/// The coordinate of box face `face` along its normal axis.
fn box_plane(grid: &Grid, face: BoxFace) -> f64 {
    let a = face.axis();
    grid.origin[a] + if face.is_max() { grid.cells[a] as f64 * grid.spacing } else { 0.0 }
}

/// An internal study's inlet and outlet box faces from its named faces (the ends of the flow
/// axis for a port left unnamed), the inlet's equivalent diameter `2 √(A / π)` when it is
/// named, and each named port's extent on its box face. A port's faces are its body-qualified
/// refs when there are any, else its names. External studies ignore the names with a warning.
fn ports(job: &WireJob, asm: &Assembly<'_>, p: &mut CfdParams, bounds: [[f64; 3]; 2], warnings: &mut Vec<String>) -> Result<Ports, WorkerError> {
    let (inlet_ids, outlet_ids) = match &job.analysis {
        WireAnalysisType::CfdFlow { inlet_faces, outlet_faces, inlet_face_refs, outlet_face_refs, .. } => {
            let named = !(inlet_faces.is_empty() && outlet_faces.is_empty() && inlet_face_refs.is_empty() && outlet_face_refs.is_empty());
            if named && p.mode == WireFlowMode::External {
                warnings.push(
                    "Named inlet and outlet faces act in an internal flow only; the wind tunnel takes its inlet from the flow axis".to_string(),
                );
                return Ok(Ports::default());
            }
            (port_ids(asm, "CFD inlet", inlet_faces, inlet_face_refs)?, port_ids(asm, "CFD outlet", outlet_faces, outlet_face_refs)?)
        }
        _ => return Ok(Ports::default()),
    };
    // A port off the bodies' bounding box (more than 5 % of the box inside it) opens the box
    // face its normal looks out of, over its outline there.
    let [lo, hi] = bounds;
    let mut off_box = |what: &str, port: &PortFaces, face: BoxFace| {
        let a = face.axis();
        let plane = if face.is_max() { hi[a] } else { lo[a] };
        if (port.centroid[a] - plane).abs() > 0.05 * (hi[a] - lo[a]) {
            warnings.push(format!(
                "The {what} faces lie inside the parts' bounding box; the flow {}s through the box face {} over their outline",
                if what == "inlet" { "enter" } else { "leave" },
                face.name()
            ));
        }
    };
    let mut out = Ports::default();
    if !inlet_ids.is_empty() {
        let port = port_faces(asm, "CFD inlet", &inlet_ids)?;
        p.inlet = snap(port.normal);
        one_side("inlet", &port, p.inlet)?;
        off_box("inlet", &port, p.inlet);
        out.inlet_diameter = Some(2.0 * (port.area / std::f64::consts::PI).sqrt());
        out.masks.push(PortMask::new("inlet", p.inlet, &port));
    }
    if !outlet_ids.is_empty() {
        let port = port_faces(asm, "CFD outlet", &outlet_ids)?;
        p.outlet = snap(port.normal);
        one_side("outlet", &port, p.outlet)?;
        off_box("outlet", &port, p.outlet);
        out.masks.push(PortMask::new("outlet", p.outlet, &port));
    }
    if p.inlet == p.outlet {
        return Err(WorkerError::invalid_hint(
            Some(OWNER),
            format!("the inlet and the outlet both open on the box face {}", p.inlet.name()),
            "Name inlet and outlet faces that look out of different sides of the part.",
        ));
    }
    Ok(out)
}

/// Every face of a port that faces a side at all (a net outward normal above 10⁻⁹ of its area)
/// looks out of the port's box face `side`; a port spread over two sides is an input error.
fn one_side(what: &str, port: &PortFaces, side: BoxFace) -> Result<(), WorkerError> {
    for f in &port.faces {
        let length = norm(f.vector);
        if f.area > 0.0 && length > 1e-9 * f.area && snap(f.vector) != side {
            return Err(WorkerError::invalid_hint(
                Some(if what == "inlet" { "CFD inlet" } else { "CFD outlet" }),
                format!(
                    "the {what} face '{}' looks out of the box face {}, not {} like the rest of the {what}",
                    f.name,
                    snap(f.vector).name(),
                    side.name()
                ),
                "Name only faces on one side of the part for each opening.",
            ));
        }
    }
    Ok(())
}

/// For a hollow-pipe internal study (`Layout::Hollow`), returns a 2D mask over the port's box
/// face (`nu × nv`, index `iu + nu * iv`) marking the fluid cells belonging to bore openings
/// enclosed by and connected to the selected wall faces of `mask`.
fn open_hollow_port_cells(grid: &Grid, mask: &PortMask, body_masks: &[Vec<bool>], fluid: &[bool]) -> Vec<bool> {
    let axis = mask.face.axis();
    let [u, v] = transverse(axis);
    let layer = face_layer(grid, mask.face);
    let (nu, nv) = (grid.cells[u], grid.cells[v]);
    let count = nu * nv;
    if count == 0 {
        return Vec::new();
    }
    let plane = box_plane(grid, mask.face);
    let eps = 1e-9 * grid.spacing.max(1e-12);
    let cell_of = |iu: usize, iv: usize| {
        let mut ijk = [0usize; 3];
        ijk[axis] = layer;
        ijk[u] = iu;
        ijk[v] = iv;
        grid.index(ijk)
    };
    let idx_of = |iu: usize, iv: usize| iu + nu * iv;

    // 1. Classify every 2D cell on the port plane: fluid bore vs selected wall cell.
    let mut is_fluid = vec![false; count];
    let mut wall_selected = vec![false; count];
    let mut wall_bodies: Vec<Vec<usize>> = vec![Vec::new(); count];
    for iv in 0..nv {
        for iu in 0..nu {
            let idx = idx_of(iu, iv);
            let c = cell_of(iu, iv);
            if fluid.get(c).copied().unwrap_or(false) {
                is_fluid[idx] = true;
                continue;
            }
            let x = grid.centre(c);
            let q = [x[u], x[v]];
            for pf in &mask.faces {
                if body_masks.get(pf.body).and_then(|m| m.get(c)).copied().unwrap_or(false)
                    && pf.covers_in_layer(q, mask.face, plane, grid.spacing, eps)
                {
                    wall_selected[idx] = true;
                    if !wall_bodies[idx].contains(&pf.body) {
                        wall_bodies[idx].push(pf.body);
                    }
                }
            }
        }
    }

    // 2. Partition fluid cells on the port plane into 4-connected bore openings.
    let mut bore_id: Vec<Option<usize>> = vec![None; count];
    let mut bore_count = 0usize;
    let mut queue = VecDeque::new();
    for start in 0..count {
        if !is_fluid[start] || bore_id[start].is_some() {
            continue;
        }
        let id = bore_count;
        bore_count += 1;
        bore_id[start] = Some(id);
        queue.push_back(start);
        while let Some(cur) = queue.pop_front() {
            let (iu, iv) = (cur % nu, cur / nu);
            for (du, dv) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
                let (Some(nu_i), Some(nv_i)) = (iu.checked_add_signed(du), iv.checked_add_signed(dv)) else {
                    continue;
                };
                if nu_i >= nu || nv_i >= nv {
                    continue;
                }
                let next = idx_of(nu_i, nv_i);
                if is_fluid[next] && bore_id[next].is_none() {
                    bore_id[next] = Some(id);
                    queue.push_back(next);
                }
            }
        }
    }
    if bore_count == 0 {
        return vec![false; count];
    }

    // 3. Partition selected wall cells into 8-connected components so disconnected concentric
    //    pipes are evaluated independently (an 8-connected thin wall still blocks a 4-connected
    //    outside flood).
    let mut wall_seen = vec![false; count];
    let mut open_bore = vec![false; bore_count];
    for start in 0..count {
        if !wall_selected[start] || wall_seen[start] {
            continue;
        }
        let mut comp_cells = Vec::new();
        let mut comp_bodies = Vec::new();
        let mut in_comp = vec![false; count];
        wall_seen[start] = true;
        in_comp[start] = true;
        queue.push_back(start);
        while let Some(cur) = queue.pop_front() {
            comp_cells.push(cur);
            for &b in &wall_bodies[cur] {
                if !comp_bodies.contains(&b) {
                    comp_bodies.push(b);
                }
            }
            let (iu, iv) = (cur % nu, cur / nu);
            for dv in -1isize..=1 {
                for du in -1isize..=1 {
                    if du == 0 && dv == 0 {
                        continue;
                    }
                    let (Some(nu_i), Some(nv_i)) = (iu.checked_add_signed(du), iv.checked_add_signed(dv)) else {
                        continue;
                    };
                    if nu_i >= nu || nv_i >= nv {
                        continue;
                    }
                    let next = idx_of(nu_i, nv_i);
                    if wall_selected[next] && !wall_seen[next] {
                        wall_seen[next] = true;
                        in_comp[next] = true;
                        queue.push_back(next);
                    }
                }
            }
        }

        // 3a. Flood outside the wall component from the 2D port boundary using 4-connectivity.
        //     Cells not reached (and not in the wall component) are enclosed by it.
        let mut outside = vec![false; count];
        for iv in 0..nv {
            for iu in 0..nu {
                if iu == 0 || iu + 1 == nu || iv == 0 || iv + 1 == nv {
                    let idx = idx_of(iu, iv);
                    if !in_comp[idx] && !outside[idx] {
                        outside[idx] = true;
                        queue.push_back(idx);
                    }
                }
            }
        }
        while let Some(cur) = queue.pop_front() {
            let (iu, iv) = (cur % nu, cur / nu);
            for (du, dv) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
                let (Some(nu_i), Some(nv_i)) = (iu.checked_add_signed(du), iv.checked_add_signed(dv)) else {
                    continue;
                };
                if nu_i >= nu || nv_i >= nv {
                    continue;
                }
                let next = idx_of(nu_i, nv_i);
                if !in_comp[next] && !outside[next] {
                    outside[next] = true;
                    queue.push_back(next);
                }
            }
        }
        let enclosed: Vec<bool> = in_comp.iter().zip(&outside).map(|(w, o)| !*w && !*o).collect();

        // 3b. Tier 1: open every bore opening enclosed by this wall component and directly
        //     4-adjacent to it.
        let mut found = false;
        for &w in &comp_cells {
            let (iu, iv) = (w % nu, w / nu);
            for (du, dv) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
                let (Some(nu_i), Some(nv_i)) = (iu.checked_add_signed(du), iv.checked_add_signed(dv)) else {
                    continue;
                };
                if nu_i >= nu || nv_i >= nv {
                    continue;
                }
                let next = idx_of(nu_i, nv_i);
                if enclosed[next]
                    && let Some(bid) = bore_id[next]
                {
                    open_bore[bid] = true;
                    found = true;
                }
            }
        }

        // 3c. Tier 2: only when Tier 1 found nothing (e.g. a chamfered/filleted inner lip of
        //     the same body separates the flat end face from the bore), expand through enclosed
        //     solid cells of the component's body(ies) to find its enclosed bore.
        if !found {
            let mut expanded = in_comp;
            for &w in &comp_cells {
                queue.push_back(w);
            }
            while let Some(cur) = queue.pop_front() {
                let (iu, iv) = (cur % nu, cur / nu);
                for (du, dv) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
                    let (Some(nu_i), Some(nv_i)) = (iu.checked_add_signed(du), iv.checked_add_signed(dv)) else {
                        continue;
                    };
                    if nu_i >= nu || nv_i >= nv {
                        continue;
                    }
                    let next = idx_of(nu_i, nv_i);
                    if !enclosed[next] {
                        continue;
                    }
                    if let Some(bid) = bore_id[next] {
                        open_bore[bid] = true;
                    } else if !expanded[next] && !is_fluid[next] {
                        let c = cell_of(nu_i, nv_i);
                        let same_body = comp_bodies.iter().any(|&b| body_masks.get(b).and_then(|m| m.get(c)).copied().unwrap_or(false));
                        if same_body {
                            expanded[next] = true;
                            queue.push_back(next);
                        }
                    }
                }
            }
        }
    }

    bore_id.into_iter().map(|b| b.is_some_and(|bid| open_bore[bid])).collect()
}

/// Close the fluid cells of each named port's box face that do not belong to the named port's
/// passage (other openings on that side), turning them into blocked cells; a port with no fluid
/// cell left is an input error.
fn mask_ports(
    grid: &Grid,
    layout: Layout,
    body_masks: &[Vec<bool>],
    masks: &[PortMask],
    fluid: &mut [bool],
    blocked: &mut [bool],
    warnings: &mut Vec<String>,
) -> Result<(), WorkerError> {
    let eps = 1e-9 * grid.spacing.max(1e-12);
    for mask in masks {
        let plane = box_plane(grid, mask.face);
        let axis = mask.face.axis();
        let [u, v] = transverse(axis);
        let (mut open, mut closed) = (0usize, 0usize);
        match layout {
            Layout::Hollow => {
                let keep = open_hollow_port_cells(grid, mask, body_masks, fluid);
                let layer = face_layer(grid, mask.face);
                let (nu, nv) = (grid.cells[u], grid.cells[v]);
                for iv in 0..nv {
                    for iu in 0..nu {
                        let mut ijk = [0usize; 3];
                        ijk[axis] = layer;
                        ijk[u] = iu;
                        ijk[v] = iv;
                        let c = grid.index(ijk);
                        let (Some(f), Some(b)) = (fluid.get_mut(c), blocked.get_mut(c)) else { continue };
                        if !*f {
                            continue;
                        }
                        if keep.get(iu + nu * iv).copied().unwrap_or(false) {
                            open += 1;
                        } else {
                            (*f, *b) = (false, true);
                            closed += 1;
                        }
                    }
                }
            }
            Layout::FluidVolume | Layout::External => {
                for c in (0..grid.len()).filter(|c| on_face(grid, *c, mask.face)) {
                    let (Some(f), Some(b)) = (fluid.get_mut(c), blocked.get_mut(c)) else { continue };
                    if !*f {
                        continue;
                    }
                    let x = grid.centre(c);
                    let q = [x[u], x[v]];
                    let covered = mask.faces.iter().any(|pf| {
                        body_masks.get(pf.body).and_then(|m| m.get(c)).copied().unwrap_or(false)
                            && pf.covers_in_layer(q, mask.face, plane, grid.spacing, eps)
                    });
                    if covered {
                        open += 1;
                    } else {
                        (*f, *b) = (false, true);
                        closed += 1;
                    }
                }
            }
        }
        if open == 0 {
            return Err(WorkerError::invalid_hint(
                Some(if mask.what == "inlet" { "CFD inlet" } else { "CFD outlet" }),
                format!("the {} faces cover no fluid cell of the box face {}", mask.what, mask.face.name()),
                "Name the end faces of the passage, or give a smaller cell size.",
            ));
        }
        if closed > 0 {
            warnings.push(format!(
                "The flow {}s only through the named {} faces: {closed} other fluid cells on the box face {} are closed",
                if mask.what == "inlet" { "enter" } else { "leave" },
                mask.what,
                mask.face.name()
            ));
        }
    }
    Ok(())
}

/// One CAD body as the lattice sees it.
struct Body<'a> {
    /// `Part{i}` in the FieldCraft model.
    name: String,
    /// The user's body id in an assembly (`None` for a single part), for messages.
    id: Option<String>,
    surface: BoundarySurface,
    faces: Vec<String>,
    exact: Vec<Option<AnalyticSurface>>,
    volume: f64,
    material: &'a WireMaterial,
}

/// The fluid box: its corners, its spacing and its cells per axis.
#[derive(Debug, Clone, Copy)]
struct Plan {
    min: [f64; 3],
    max: [f64; 3],
    spacing: f64,
    cells: [usize; 3],
}

impl Plan {
    fn grid(&self) -> Grid {
        Grid { origin: self.min, spacing: self.spacing, cells: self.cells }
    }

    fn total(&self) -> usize {
        self.cells.iter().product()
    }
}

/// The two axes across the flow.
fn transverse(axis: usize) -> [usize; 2] {
    [(axis + 1) % 3, (axis + 2) % 3]
}

/// The box planned for spacing `h`: per axis, the bodies' extent `[lo, hi]` rounded up to whole
/// cells (the rounding split evenly on both sides), then `pad[axis] = [before, after]` whole
/// cells.
fn plan_box(lo: [f64; 3], hi: [f64; 3], h: f64, pad: [[f64; 2]; 3]) -> Plan {
    let mut min = [0.0; 3];
    let mut max = [0.0; 3];
    let mut cells = [1usize; 3];
    for a in 0..3 {
        let extent = hi[a] - lo[a];
        let body = whole_cells(extent / h).max(1);
        let slop = body as f64 * h - extent;
        let before = whole_cells(pad[a][0] / h);
        let after = whole_cells(pad[a][1] / h);
        min[a] = lo[a] - 0.5 * slop - before as f64 * h;
        cells[a] = before + body + after;
        max[a] = min[a] + cells[a] as f64 * h;
    }
    Plan { min, max, spacing: h, cells }
}

/// The whole cells that cover `n` cells' worth of length, forgiving rounding below 10⁻⁹.
fn whole_cells(n: f64) -> usize {
    if n.is_finite() && n > 0.0 { (n - 1e-9).ceil().max(0.0) as usize } else { 0 }
}

/// The side of the square with the frontal area of the bodies' bounding box `e1 × e2`: the wind
/// tunnel's padding and its cells are sized by it, so a long or a thin body does not spend them
/// on its length.
fn frontal_size(e1: f64, e2: f64) -> f64 {
    (e1 * e2).sqrt()
}

/// The plan with one cell more outside every wall face of the box that does not lie on the
/// part's own faces (`lo`, `hi`), for a part taken as the fluid: its true walls then lie inside
/// the box, where [`casing`] puts them.
fn pad_walls(p: &CfdParams, plan: &Plan, lo: [f64; 3], hi: [f64; 3]) -> Plan {
    let mut out = *plan;
    for face in BoxFace::ALL.into_iter().filter(|f| *f != p.inlet && *f != p.outlet) {
        let a = face.axis();
        let gap = if face.is_max() { plan.max[a] - hi[a] } else { lo[a] - plan.min[a] };
        if gap <= WALL_FIT * plan.spacing {
            continue;
        }
        out.cells[a] += 1;
        if face.is_max() {
            out.max[a] += plan.spacing;
        } else {
            out.min[a] -= plan.spacing;
        }
    }
    out
}

/// An opening of a passage in one layer of cells.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Opening {
    cells: usize,
    /// The cells across its widest place, by the shorter of the runs along the layer's two axes.
    width: usize,
}

impl Opening {
    /// The size (m) its flow's cells are measured by: the diameter of the circle of its area, or
    /// its width when that is less (a slot). The width may be a cell short of the true one.
    fn size(self, spacing: f64) -> f64 {
        let round = 2.0 * (self.cells as f64 / std::f64::consts::PI).sqrt();
        spacing * round.min(self.width as f64 + 1.0)
    }
}

/// The separate openings of the cells `open` in layer `index` across `axis`, without the minor
/// ones ([`MINOR_OPENING`]).
fn openings(grid: &Grid, axis: usize, index: usize, open: &[bool]) -> Vec<Opening> {
    let [u, v] = transverse(axis);
    let (nu, nv) = (grid.cells[u], grid.cells[v]);
    let layer: Vec<bool> = (0..nu * nv)
        .map(|i| {
            let mut ijk = [0usize; 3];
            (ijk[axis], ijk[u], ijk[v]) = (index, i % nu, i / nu);
            open.get(grid.index(ijk)).copied().unwrap_or(false)
        })
        .collect();
    // The length of the run of open cells through each cell, along `u` and along `v`.
    let runs = |lines: usize, along: usize, at: &dyn Fn(usize, usize) -> usize| {
        let mut out = vec![0usize; nu * nv];
        for line in 0..lines {
            let mut start = 0;
            for k in 0..=along {
                if k < along && layer[at(line, k)] {
                    continue;
                }
                for j in start..k {
                    out[at(line, j)] = k - start;
                }
                start = k + 1;
            }
        }
        out
    };
    let along_u = runs(nv, nu, &|iv, iu| iu + nu * iv);
    let along_v = runs(nu, nv, &|iu, iv| iu + nu * iv);
    let mut seen = vec![false; nu * nv];
    let mut found = Vec::new();
    for start in 0..nu * nv {
        if !layer[start] || seen[start] {
            continue;
        }
        seen[start] = true;
        let mut queue = vec![start];
        let mut opening = Opening { cells: 0, width: 0 };
        while let Some(at) = queue.pop() {
            opening.cells += 1;
            opening.width = opening.width.max(along_u[at].min(along_v[at]));
            let (iu, iv) = (at % nu, at / nu);
            let near = [(iu > 0).then(|| at - 1), (iu + 1 < nu).then(|| at + 1), (iv > 0).then(|| at - nu), (iv + 1 < nv).then(|| at + nu)];
            for next in near.into_iter().flatten() {
                if layer[next] && !seen[next] {
                    seen[next] = true;
                    queue.push(next);
                }
            }
        }
        found.push(opening);
    }
    let largest = found.iter().map(|o| o.cells).max().unwrap_or(0) as f64;
    found.retain(|o| o.cells as f64 >= MINOR_OPENING * largest);
    found
}

/// The fewest cells across a passage: across each opening the flow enters by, and across the
/// widest opening of every layer it has to cross (a throat). `through` holds the cells joined to
/// both ends. In a bend those are the layers from the inlet to the nearest cell of the outlet's
/// opening, and from the outlet to the nearest of the inlet's: layers beyond may only graze the
/// outside of the curve. `None` without a flow.
fn narrowest(grid: &Grid, p: &CfdParams, through: &[bool]) -> Option<usize> {
    let widths = |axis: usize, index: usize| openings(grid, axis, index, through).into_iter().map(|o| o.width);
    let throat = |from: BoxFace, to: BoxFace| {
        let axis = from.axis();
        let start = face_layer(grid, from);
        let end = (0..grid.len())
            .filter(|c| through.get(*c).copied().unwrap_or(false) && on_face(grid, *c, to))
            .map(|c| grid.coords(c)[axis])
            .min_by_key(|i| i.abs_diff(start))?;
        (start.min(end)..=start.max(end)).filter_map(|i| widths(axis, i).max()).min()
    };
    let enter = widths(p.inlet.axis(), face_layer(grid, p.inlet)).min();
    [enter, throat(p.inlet, p.outlet), throat(p.outlet, p.inlet)].into_iter().flatten().min()
}

/// Whether the walls of an air volume made of `bodies` lie anywhere but on cell faces, so that
/// blocking whole cells only follows them in steps. Faces where two of the bodies meet have air on
/// both sides, and the ends at the inlet and the outlet are open; neither is a wall.
fn walls_off_cells(grid: &Grid, p: &CfdParams, bodies: &[Body<'_>], fluid: &[bool]) -> bool {
    let h = grid.spacing;
    let air = |q: [f64; 3]| {
        let mut ijk = [0usize; 3];
        for a in 0..3 {
            let i = ((q[a] - grid.origin[a]) / h).floor();
            if !(i >= 0.0 && i < grid.cells[a] as f64) {
                return false;
            }
            ijk[a] = i as usize;
        }
        fluid.get(grid.index(ijk)).copied().unwrap_or(false)
    };
    bodies.iter().any(|b| {
        let points = b.surface.points();
        b.surface.triangles().iter().any(|t| {
            let [Some(p0), Some(p1), Some(p2)] = t.map(|v| points.get(v as usize).copied()) else { return false };
            let normal = cross(sub(p1, p0), sub(p2, p0));
            let size = norm(normal);
            if size.is_nan() || size <= 0.0 {
                return false;
            }
            let unit = normal.map(|n| n / size);
            let centre = [0, 1, 2].map(|a| (p0[a] + p1[a] + p2[a]) / 3.0);
            if let Some(a) = (0..3).find(|a| unit[*a].abs() > 1.0 - 1e-9) {
                let open_end = [p.inlet, p.outlet].into_iter().any(|f| f.axis() == a && (centre[a] - box_plane(grid, f)).abs() <= h);
                let layers = (centre[a] - grid.origin[a]) / h;
                if open_end || (layers - layers.round()).abs() <= WALL_FIT {
                    return false;
                }
            }
            let beside = |by: f64| [0, 1, 2].map(|a| centre[a] + by * h * unit[a]);
            !(air(beside(0.75)) && air(beside(-0.75)))
        })
    })
}

/// Whether an internal study's flow runs through a bore of the parts, and the size of the
/// smallest opening it enters by ([`Opening::size`]), counting only those the named inlet faces
/// open (`masks`); `None` when there is no bore (the part is the fluid itself).
fn find_bore(p: &CfdParams, plan: &Plan, lo: [f64; 3], hi: [f64; 3], bodies: &[Body<'_>], masks: &[PortMask]) -> Result<Option<f64>, WorkerError> {
    // Up to three times finer than the flow's grid, so a bore narrower than its cells is seen.
    let finer = (SURVEY_MAX_CELLS as f64 / plan.total() as f64).cbrt().floor().clamp(1.0, 3.0);
    let spacing = plan.spacing / finer;
    // Whole cells inside the parts' box: one past its end would join the bore to the outside.
    let cells = [0, 1, 2].map(|a| (((hi[a] - lo[a]) / spacing + 1e-9).floor() as usize).clamp(1, plan.cells[a] * finer as usize));
    let grid = Grid { origin: lo, spacing, cells };
    let n = grid.len();
    let mut inside = vec![false; n];
    let mut body_masks = Vec::with_capacity(bodies.len());
    for b in bodies {
        let mut mine = vec![false; n];
        mark_inside(&b.surface, &b.exact, &grid, &mut mine)?;
        for (all, m) in inside.iter_mut().zip(&mine) {
            *all |= *m;
        }
        body_masks.push(mine);
    }
    let outside: Vec<bool> = inside.iter().map(|i| !i).collect();
    let exterior = flood(&grid, &outside, (0..n).filter(|c| on_wall(&grid, *c, p)));
    let bore: Vec<bool> = outside.iter().zip(&exterior).map(|(o, e)| *o && !e).collect();
    let from_inlet = flood(&grid, &bore, (0..n).filter(|c| on_face(&grid, *c, p.inlet)));
    if !(0..n).any(|c| from_inlet[c] && on_face(&grid, c, p.outlet)) {
        return Ok(None);
    }
    let mut through = flood(&grid, &from_inlet, (0..n).filter(|c| on_face(&grid, *c, p.outlet)));
    let (axis, layer) = (p.inlet.axis(), face_layer(&grid, p.inlet));
    for mask in masks.iter().filter(|m| m.face == p.inlet) {
        let keep = open_hollow_port_cells(&grid, mask, &body_masks, &through);
        // A port this grid does not find keeps every opening: the smallest is then the safe one.
        if keep.contains(&true) {
            let [u, v] = transverse(axis);
            for c in (0..n).filter(|c| in_layer(&grid, *c, axis, layer)) {
                let ijk = grid.coords(c);
                through[c] = through[c] && keep[ijk[u] + grid.cells[u] * ijk[v]];
            }
        }
    }
    Ok(openings(&grid, axis, layer, &through).into_iter().map(|o| o.size(grid.spacing)).reduce(f64::min))
}

/// The grid for the study: the given cell size, or one sized from the bodies (then grown until
/// the grid has at most [`AUTO_MAX_CELLS`] or [`EXTERNAL_AUTO_MAX_CELLS`] cells). An internal
/// study sizes its cells across the inlet: `inlet_diameter` when its inlet faces are named or it
/// has a bore, else the box's extent across. A wind tunnel sizes its cells and its room by the
/// frontal size of the largest body ([`tunnel::Stand`]) given in the same place, else of all.
fn plan_grid(p: &CfdParams, lo: [f64; 3], hi: [f64; 3], inlet_diameter: Option<f64>) -> Result<(Plan, f64), WorkerError> {
    let axis = match p.mode {
        WireFlowMode::External => p.axis.axis(),
        WireFlowMode::Internal => p.inlet.axis(),
    };
    let [t1, t2] = transverse(axis);
    let ext = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
    let (e1, e2) = (ext[t1], ext[t2]);
    if !(e1 > 0.0 && e2 > 0.0 && ext[axis] > 0.0) {
        return Err(WorkerError::invalid_hint(
            Some("geometry"),
            "the bodies have no extent across or along the flow",
            "Give a solid part with a volume.",
        ));
    }
    let (length, auto_size, most, pad) = match p.mode {
        WireFlowMode::External => {
            let reference = inlet_diameter.unwrap_or(frontal_size(e1, e2));
            let (up, down) = (PAD_UPSTREAM * reference, PAD_DOWNSTREAM * reference);
            let flow = if p.axis.sign() > 0.0 { [up, down] } else { [down, up] };
            let mut pad = [[PAD_SIDE * reference; 2]; 3];
            pad[axis] = flow;
            (e1.max(e2), reference / EXTERNAL_CELLS_ACROSS, EXTERNAL_AUTO_MAX_CELLS, pad)
        }
        WireFlowMode::Internal => {
            let across = inlet_diameter.filter(|d| *d > 0.0 && d.is_finite()).unwrap_or(2.0 * e1 * e2 / (e1 + e2));
            (across, across / INTERNAL_CELLS_ACROSS, AUTO_MAX_CELLS, [[0.0; 2]; 3])
        }
    };
    let plan = if p.cell_size > 0.0 {
        let plan = plan_box(lo, hi, p.cell_size, pad);
        if plan.total() > MAX_CELLS {
            return Err(WorkerError::invalid_hint(
                Some(OWNER),
                format!("a cell size of {} m gives {} cells, above the limit of {MAX_CELLS}", p.cell_size, plan.total()),
                "Give a larger cell size, or 0 for an automatic one.",
            ));
        }
        plan
    } else {
        let mut h = auto_size;
        if p.mode == WireFlowMode::Internal {
            if p.velocity > 0.0 {
                h = h.min(INTERNAL_AUTO_CELL_RE * p.kinematic_viscosity() / p.velocity);
            }
            // A whole number of cells across the narrower side puts a rectangular duct's walls
            // on cell faces.
            let narrow = e1.min(e2);
            h = narrow / whole_cells(narrow / h).max(1) as f64;
        }
        let mut plan = plan_box(lo, hi, h, pad);
        for _ in 0..32 {
            if plan.total() <= most {
                break;
            }
            h *= (plan.total() as f64 / most as f64).cbrt().max(1.01);
            plan = plan_box(lo, hi, h, pad);
        }
        plan
    };
    if p.mode == WireFlowMode::Internal && (plan.cells[t1] < MIN_CELLS_ACROSS || plan.cells[t2] < MIN_CELLS_ACROSS) {
        return Err(WorkerError::invalid_hint(
            Some(OWNER),
            format!("the duct is only {} × {} cells across", plan.cells[t1], plan.cells[t2]),
            "Give a smaller cell size so at least 3 cells span the duct.",
        ));
    }
    Ok((plan, length))
}

/// The lattice's time step and its subgrid model.
#[derive(Debug, Clone, Copy)]
struct Lattice {
    time_step: f64,
    /// The inlet's lattice speed u Δt / Δx.
    speed: f64,
    les: bool,
    /// Whether the collision is the regularized one (with the subgrid model, or at a τ close to ½).
    regularized: bool,
}

/// The time step that keeps the flow stable on spacing `h`, with the warnings it implies.
fn choose_lattice(p: &CfdParams, h: f64, warnings: &mut Vec<String>) -> Result<Lattice, WorkerError> {
    let nu = p.kinematic_viscosity();
    let cell_re = p.velocity * h / nu;
    // τ⁺ − ½ = 3 ν Δt / Δx² = 3 u_lat / Re_cell.
    let laminar_need = TAU_MARGIN * cell_re / 3.0;
    let turbulent_need = TAU_MARGIN_TURBULENT * cell_re / 3.0;
    // Internal flow slows to its preferred speed only as far as τ − ½ stays at the
    // regularized collision's threshold: closer to ½ its pressure waves ring harder than the
    // lower Mach number saves (Gate 15's duct on 2 mm cells at τ − ½ = 0.006: a 1.3 % density
    // spread, against under 1 % at 0.009).
    let target = match p.mode {
        WireFlowMode::External => LATTICE_SPEED,
        WireFlowMode::Internal => INTERNAL_LATTICE_SPEED.max(TAU_REGULARIZED * cell_re / 3.0 * (1.0 + 1e-9)).min(LATTICE_SPEED),
    };
    let preferred = (cell_re / 6.0 * (1.0 - 1e-9)).clamp(MIN_LATTICE_SPEED, target);
    let (speed, les) = if laminar_need <= MAX_LATTICE_SPEED {
        (preferred.max(laminar_need).min(MAX_LATTICE_SPEED), p.turbulence)
    } else if turbulent_need <= MAX_LATTICE_SPEED {
        if !p.turbulence {
            warnings.push(format!(
                "The flow is too fast for this grid to resolve laminarly (cell Reynolds number {cell_re:.0}); Smagorinsky's subgrid turbulence model was switched on"
            ));
        }
        (preferred.max(turbulent_need).min(MAX_LATTICE_SPEED), true)
    } else {
        return Err(WorkerError::invalid_hint(
            Some(OWNER),
            format!("the grid cannot resolve this flow even with a turbulence model (cell Reynolds number {cell_re:.0})"),
            "Give a smaller cell size or a slower inlet velocity.",
        ));
    };
    // The wind tunnel's solver holds its own speed at any viscosity.
    let speed = if p.mode == WireFlowMode::External { tunnel::stream_speed(cell_re) } else { speed };
    let time_step = speed * h / p.velocity;
    let regularized = les || 3.0 * speed / cell_re < TAU_REGULARIZED;
    Ok(Lattice { time_step, speed, les, regularized })
}

/// How the bodies sit in the flow.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Layout {
    /// The bodies are obstacles in a wind tunnel.
    External,
    /// The bodies are obstacles and the flow runs through their bore.
    Hollow,
    /// The bodies are the fluid volume.
    FluidVolume,
}

/// Whether cell `c` lies in layer `index` along `axis`.
fn in_layer(grid: &Grid, c: usize, axis: usize, index: usize) -> bool {
    grid.coords(c).get(axis).is_some_and(|i| *i == index)
}

/// The face-neighbours of a cell.
fn neighbours(grid: &Grid, c: usize) -> impl Iterator<Item = usize> + '_ {
    let ijk = grid.coords(c);
    (0..6).filter_map(move |n| {
        let a = n / 2;
        let mut q = ijk;
        if n % 2 == 0 {
            q[a] = q[a].checked_sub(1)?;
        } else {
            q[a] += 1;
            if q[a] >= grid.cells[a] {
                return None;
            }
        }
        Some(grid.index(q))
    })
}

/// Flood `open` cells from `seeds` (6-connectivity).
fn flood(grid: &Grid, open: &[bool], seeds: impl Iterator<Item = usize>) -> Vec<bool> {
    let mut reached = vec![false; open.len()];
    let mut queue = VecDeque::new();
    for s in seeds {
        if open.get(s).copied().unwrap_or(false) && !reached[s] {
            reached[s] = true;
            queue.push_back(s);
        }
    }
    while let Some(c) = queue.pop_front() {
        for n in neighbours(grid, c) {
            if open.get(n).copied().unwrap_or(false) && !reached[n] {
                reached[n] = true;
                queue.push_back(n);
            }
        }
    }
    reached
}

/// Whether cell `c` lies in the layer of cells next to box face `face`.
fn on_face(grid: &Grid, c: usize, face: BoxFace) -> bool {
    in_layer(grid, c, face.axis(), face_layer(grid, face))
}

/// Whether cell `c` lies next to one of the box's walls (every face but the inlet and outlet).
fn on_wall(grid: &Grid, c: usize, p: &CfdParams) -> bool {
    BoxFace::ALL.iter().any(|f| *f != p.inlet && *f != p.outlet && on_face(grid, c, *f))
}

/// Greedy merge of the `blocked` cells into boxes `[lo, hi)` of cell indices.
fn merge_blocks(grid: &Grid, blocked: &[bool]) -> Vec<([usize; 3], [usize; 3])> {
    let [nx, ny, nz] = grid.cells;
    let mut used = vec![false; blocked.len()];
    let free = |used: &[bool], c: usize| blocked.get(c).copied().unwrap_or(false) && !used.get(c).copied().unwrap_or(true);
    let mut boxes = Vec::new();
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                if !free(&used, grid.index([i, j, k])) {
                    continue;
                }
                let mut i1 = i + 1;
                while i1 < nx && free(&used, grid.index([i1, j, k])) {
                    i1 += 1;
                }
                let mut j1 = j + 1;
                'y: while j1 < ny {
                    for ii in i..i1 {
                        if !free(&used, grid.index([ii, j1, k])) {
                            break 'y;
                        }
                    }
                    j1 += 1;
                }
                let mut k1 = k + 1;
                'z: while k1 < nz {
                    for jj in j..j1 {
                        for ii in i..i1 {
                            if !free(&used, grid.index([ii, jj, k1])) {
                                break 'z;
                            }
                        }
                    }
                    k1 += 1;
                }
                for kk in k..k1 {
                    for jj in j..j1 {
                        for ii in i..i1 {
                            if let Some(u) = used.get_mut(grid.index([ii, jj, kk])) {
                                *u = true;
                            }
                        }
                    }
                }
                boxes.push(([i, j, k], [i1, j1, k1]));
            }
        }
    }
    boxes
}

/// The face names of a box obstacle, by tag.
const BOX_FACES: [&str; 6] = ["x_min", "x_max", "y_min", "y_max", "z_min", "z_max"];

/// A closed axis-aligned box surface from `lo` to `hi`, its triangles facing outward; faces
/// tagged as [`BOX_FACES`].
fn cuboid_surface(lo: [f64; 3], hi: [f64; 3]) -> Result<BoundarySurface, WorkerError> {
    let corner = |k: usize| [0, 1, 2].map(|a| if k >> a & 1 == 1 { hi[a] } else { lo[a] });
    let positions: Vec<[f64; 3]> = (0..8).map(corner).collect();
    let mut triangles: Vec<[u32; 3]> = Vec::with_capacity(12);
    let mut tags = Vec::with_capacity(12);
    for axis in 0..3 {
        let (t1, t2) = ((axis + 1) % 3, (axis + 2) % 3);
        for side in 0..2usize {
            let v = |a: usize, b: usize| (side << axis | a << t1 | b << t2) as u32;
            for mut tri in [[v(0, 0), v(1, 0), v(1, 1)], [v(0, 0), v(1, 1), v(0, 1)]] {
                let [a, b, c] = tri.map(|i| positions.get(i as usize).copied().unwrap_or([0.0; 3]));
                let n = cross(sub(b, a), sub(c, a));
                let outward = if side == 1 { 1.0 } else { -1.0 };
                if n[axis] * outward < 0.0 {
                    tri.swap(1, 2);
                }
                triangles.push(tri);
                tags.push((2 * axis + side) as u32);
            }
        }
    }
    Ok(BoundarySurface::new(&positions, &triangles, &tags, &SurfaceOptions::default())?)
}

/// The solid around a part taken as the fluid: a block one cell larger than the box all round,
/// with the part's surface turned inside out as its cavity. `None` when the two do not make a
/// valid closed surface.
fn casing(b: &Body<'_>, plan: &Plan) -> Option<Obstacle> {
    let h = plan.spacing;
    let outer = cuboid_surface(plan.min.map(|x| x - h), plan.max.map(|x| x + h)).ok()?;
    let mut positions = b.surface.points().to_vec();
    let offset = u32::try_from(positions.len()).ok()?;
    let outer_tag = u32::try_from(b.faces.len()).ok()?;
    positions.extend_from_slice(outer.points());
    let mut triangles: Vec<[u32; 3]> = b.surface.triangles().iter().map(|t| [t[0], t[2], t[1]]).collect();
    triangles.extend(outer.triangles().iter().map(|t| t.map(|v| v + offset)));
    let mut tags = b.surface.tri_face().to_vec();
    tags.extend(outer.triangles().iter().map(|_| outer_tag));
    let surface = BoundarySurface::new(&positions, &triangles, &tags, &SurfaceOptions::default()).ok()?;
    let mut faces = b.faces.clone();
    faces.push(CASING_OUTER_FACE.to_string());
    let mut exact = b.exact.clone();
    exact.push(None);
    Some(Obstacle { body: CASING.to_string(), surface, faces, exact })
}

/// The inlet's area as its cells have it and as the passage has it (m²), and whether the
/// passage's walls cut through cells there.
struct InletAreas {
    cells: f64,
    passage: f64,
    cut: bool,
}

/// The open area of the inlet's cells and of the passage they stand for (m²). A cell is fluid
/// when its centre is, so a round or off-grid passage's cells cover up to a tenth more or less
/// than its true section; the passage's own area is counted on cells [`AREA_SUBCELLS`] times
/// finer, over the inlet's cells and the wall cells next to them.
fn inlet_areas(grid: &Grid, p: &CfdParams, layout: Layout, bodies: &[Body<'_>], fluid: &[bool], solid: &[bool]) -> Result<InletAreas, WorkerError> {
    let axis = p.inlet.axis();
    let [u, v] = transverse(axis);
    let layer = face_layer(grid, p.inlet);
    let (nu, nv) = (grid.cells[u], grid.cells[v]);
    let cell = |iu: usize, iv: usize| {
        let mut ijk = [0usize; 3];
        ijk[axis] = layer;
        ijk[u] = iu;
        ijk[v] = iv;
        grid.index(ijk)
    };
    let h = grid.spacing;
    let open = (0..nu * nv).filter(|i| fluid[cell(i % nu, i / nu)]).count() as f64 * h * h;
    let k = ((AREA_MAX_CELLS as f64 / (nu * nv) as f64).sqrt().floor() as usize).clamp(1, AREA_SUBCELLS);
    let fine_h = h / k as f64;
    let mut fine = Grid { origin: grid.origin, spacing: fine_h, cells: [1; 3] };
    fine.origin[axis] = grid.centre_along(axis, layer) - 0.5 * fine_h;
    fine.cells[u] = nu * k;
    fine.cells[v] = nv * k;
    let mut inside = vec![false; fine.len()];
    for b in bodies {
        let mut mine = vec![false; fine.len()];
        mark_inside(&b.surface, &b.exact, &fine, &mut mine)?;
        for (all, m) in inside.iter_mut().zip(&mine) {
            *all |= *m;
        }
    }
    // Which cells may hold a part of the passage, and the finer cells it is flooded through.
    let coarse = |c: usize| {
        let ijk = fine.coords(c);
        (ijk[u] / k, ijk[v] / k)
    };
    let near_inlet = |iu: usize, iv: usize| {
        (iu.saturating_sub(1)..=(iu + 1).min(nu - 1)).any(|a| (iv.saturating_sub(1)..=(iv + 1).min(nv - 1)).any(|b| fluid[cell(a, b)]))
    };
    let passage: Vec<bool> = (0..fine.len())
        .map(|c| {
            let (iu, iv) = coarse(c);
            let here = cell(iu, iv);
            let wall = if layout == Layout::Hollow { solid[here] } else { !solid[here] };
            (inside[c] == (layout != Layout::Hollow)) && (fluid[here] || (wall && near_inlet(iu, iv)))
        })
        .collect();
    let reached = flood(
        &fine,
        &passage,
        (0..fine.len()).filter(|c| {
            let (iu, iv) = coarse(*c);
            fluid[cell(iu, iv)]
        }),
    );
    let mut filled = vec![0usize; nu * nv];
    for c in (0..fine.len()).filter(|c| reached[*c]) {
        let (iu, iv) = coarse(c);
        filled[iu + nu * iv] += 1;
    }
    let area = filled.iter().sum::<usize>() as f64 * fine_h * fine_h;
    Ok(InletAreas { cells: open, passage: area, cut: filled.iter().any(|f| *f != 0 && *f != k * k) })
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross(u: [f64; 3], v: [f64; 3]) -> [f64; 3] {
    [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]
}

fn dot(u: [f64; 3], v: [f64; 3]) -> f64 {
    u[0] * v[0] + u[1] * v[1] + u[2] * v[2]
}

fn norm(u: [f64; 3]) -> f64 {
    dot(u, u).sqrt()
}

fn speed_of(v: [f32; 3]) -> f64 {
    norm(v.map(f64::from))
}

/// A FieldCraft lattice error as a worker error.
fn lbm_error(e: fieldcraft_lbm::Error) -> WorkerError {
    use fieldcraft_lbm::Error as E;
    match e {
        E::Invalid(m) | E::NotFound(m) => {
            WorkerError::invalid_hint(Some(OWNER), m, "Check the fluid's properties, the inlet velocity and the cell size.")
        }
        E::Limit(m) => WorkerError::invalid_hint(Some(OWNER), m, "Give a larger cell size or fewer time steps."),
        E::Unstable(m) => WorkerError::NotConverged { message: format!("the flow became unstable: {m}") },
        E::Model(m) => WorkerError::Model(m),
        E::Mesh(m) => WorkerError::Mesh(m),
        other => WorkerError::Internal(other.to_string()),
    }
}

/// The CAD bodies with their lattice surfaces, and their bounding box.
/// The bodies and the corners of their bounding box.
type BodiesInBox<'a> = (Vec<Body<'a>>, [f64; 3], [f64; 3]);

fn bodies<'a>(asm: &Assembly<'a>) -> Result<BodiesInBox<'a>, WorkerError> {
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    let mut out = Vec::with_capacity(asm.bodies.len());
    for (i, b) in asm.bodies.iter().enumerate() {
        let g: &WireGeometry = b.geometry;
        for p in &g.positions_m {
            for a in 0..3 {
                lo[a] = lo[a].min(p[a]);
                hi[a] = hi[a].max(p[a]);
            }
        }
        let opts = SurfaceOptions { weld_distance: g.weld_distance_m, ..SurfaceOptions::default() };
        let surface = BoundarySurface::new(&g.positions_m, &g.triangles, &g.tri_face, &opts)?;
        let volume = surface.volume();
        out.push(Body {
            name: format!("Part{i}"),
            id: asm.is_multi().then(|| b.id.to_string()),
            faces: g.faces.iter().map(|f| f.persistent_name.clone()).collect(),
            exact: g.faces.iter().map(|f| f.analytic.map(crate::to_analytic)).collect(),
            surface,
            volume,
            material: b.material,
        });
    }
    if !(lo.iter().chain(hi.iter()).all(|v| v.is_finite())) {
        return Err(WorkerError::invalid_hint(Some("geometry"), "the bodies have no vertices", "Send a closed CAD triangulation."));
    }
    Ok((out, lo, hi))
}

/// A body's conducting properties: density, conductivity and specific heat, all positive.
fn solid_properties(m: &WireMaterial) -> Option<(f64, f64, f64)> {
    let ok = |v: Option<f64>| v.filter(|x| *x > 0.0 && x.is_finite());
    Some((ok(m.density_kg_m3)?, ok(m.conductivity_w_m_k)?, ok(m.specific_heat_j_kg_k)?))
}

/// The study's fluid model, its obstacles and what the post-processing needs to know.
struct Built {
    model: Model,
    obstacles: Vec<Obstacle>,
    layout: Layout,
    /// The CAD bodies that conduct heat (`Part{i}`).
    conducting: Vec<String>,
    /// Conducting solid bodies (voxel masks, conductivities, heat powers) for monolithic FVM CHT.
    conducting_bodies: Vec<cht::ConductingBody>,
    /// The length of the Reynolds number.
    length: f64,
    /// The steady rule's extra monitors (after `velocity`).
    monitors: Vec<String>,
    /// Lattice steps per steady-state window.
    window_steps: u64,
    /// The inlet cells' speed over the study's: the passage's true area over theirs.
    inlet_scale: f64,
    /// The passage's true area at the inlet over its cells'.
    area_scale: f64,
    /// The volume flow the inlet should blow (m³/s; internal flow).
    flow_rate: f64,
    /// Whether the walls of a part taken as the fluid cut through cells but follow the cells'
    /// faces, in steps.
    stepped: bool,
    /// The fewest cells across the passage ([`narrowest`]; internal flow).
    narrowest: Option<usize>,
    /// The short run that measures what the interpolated walls take from it, where they may.
    balance: Option<Model>,
    /// Whether the rule judges running means (a flow with the subgrid model).
    averaged: bool,
    /// Whether Smagorinsky's subgrid turbulence model is enabled.
    les: bool,
    /// Per lattice cell: the 0-based body whose volume holds it (the first, where bodies
    /// overlap), `-1` for none.
    body_cell: Vec<i32>,
}

/// That a flow which ended for `reason` with the velocities `velocity` is one: asked before any
/// heat is solved in it.
fn check_flow(reason: Option<StopReason>, velocity: &[[f32; 3]]) -> Result<(), WorkerError> {
    if reason == Some(StopReason::Diverged) || velocity.iter().flatten().any(|v| !v.is_finite()) {
        return Err(WorkerError::NotConverged {
            message: "the flow diverged before it became steady. Give a smaller cell size or a slower inlet velocity.".into(),
        });
    }
    Ok(())
}

/// Extract the steady (or second-half time-averaged, when `averaged == true`) cell-centered
/// velocity field from a converged or stopped LBM result.
fn extract_steady_velocity(result: &FluidResult, averaged: bool) -> Result<Vec<[f64; 3]>, WorkerError> {
    let last = result.frames.last().ok_or_else(|| WorkerError::Internal("the flow solve wrote no frame".into()))?;
    let n = result.grid.len();
    if averaged {
        let late: Vec<&fieldcraft_lbm::Frame> = result.frames.iter().filter(|f| f.time >= 0.5 * last.time).collect();
        if !late.is_empty() {
            let inv = 1.0 / late.len() as f64;
            let mut mean = vec![[0.0; 3]; n];
            for f in late {
                for (m, v) in mean.iter_mut().zip(&f.velocity) {
                    m[0] += f64::from(v[0]) * inv;
                    m[1] += f64::from(v[1]) * inv;
                    m[2] += f64::from(v[2]) * inv;
                }
            }
            return Ok(mean);
        }
    }
    Ok(last.velocity.iter().map(|v| v.map(f64::from)).collect())
}

/// Where the flow solve's live progress starts in the overall bar.
const FLOW_PROGRESS_LO: f32 = 0.3;
/// The share of the flow solve's progress the inlet's balancing run takes.
const BALANCE_PROGRESS: f32 = 0.3;
/// Where the heat-transfer solve starts (and the flow solve ends) with thermal coupling.
const HEAT_PROGRESS_LO: f32 = 0.8;
/// Where the solve phase ends, just below "Writing the flow results".
const SOLVE_PROGRESS_HI: f32 = 0.88;

/// How a flow-solve progress snapshot reads: `Flow step 1200 of 10000`.
fn flow_label(st: &fieldcraft_model::progress::State) -> String {
    match st.total {
        Some(total) if st.stage == "Fluid steps" => {
            format!("Flow step {} of {}", crate::progress::count_text(st.done), crate::progress::count_text(total))
        }
        _ => st.line(),
    }
}

/// Solve a CFD study.
pub fn solve_cfd_job(job: &WireJob, progress: ProgressSink<'_>) -> Result<SolveOutput, WorkerError> {
    Ok(solve_cfd_inner(job, progress)?.0)
}

/// The study's grid ([`plan_grid`]), fitted to its passage: cells sized across the bore the flow
/// runs through, and room for the true walls of a part taken as the fluid.
fn fit_grid(
    p: &CfdParams,
    lo: [f64; 3],
    hi: [f64; 3],
    bodies: &[Body<'_>],
    named: &Ports,
    stand: Option<&tunnel::Stand>,
) -> Result<(Plan, f64), WorkerError> {
    if let Some(stand) = stand {
        return plan_grid(p, lo, hi, Some(stand.size()));
    }
    let (plan, length) = plan_grid(p, lo, hi, named.inlet_diameter)?;
    match find_bore(p, &plan, lo, hi, bodies, &named.masks)? {
        Some(bore) if p.cell_size <= 0.0 => plan_grid(p, lo, hi, Some(bore)),
        Some(_) => Ok((plan, length)),
        None if bodies.len() == 1 => Ok((pad_walls(p, &plan, lo, hi), length)),
        None => Ok((plan, length)),
    }
}

/// Solve a CFD study, returning the wire output along with raw CHT diagnostics when thermal
/// coupling is enabled.
fn solve_cfd_inner(job: &WireJob, progress: ProgressSink<'_>) -> Result<(SolveOutput, Option<cht::ChtOutput>), WorkerError> {
    progress(WireStage::Validating, "Checking the flow study", 0.05);
    let p = CfdParams::of(job)?;
    if crate::shell::is_shell_job(job) {
        return Err(WorkerError::invalid_hint(
            Some(OWNER),
            "a CFD study needs solid bodies, not a thin-wall shell",
            "Remove the shell idealization from the study.",
        ));
    }
    p.validate()?;
    let asm = Assembly::new(job);
    crate::validate_common(job, &asm)?;
    let mut warnings = Vec::new();
    let mut p = p;
    if !job.loads.is_empty() || !job.constraints.is_empty() {
        warnings.push("Loads and supports do not act in a CFD study and are ignored".to_string());
    }
    if !p.thermal && p.power > 0.0 {
        warnings.push("The solid heat power acts only with thermal coupling and is ignored".to_string());
    }

    let mesh_start = Instant::now();
    progress(WireStage::Meshing, "Voxelising the bodies", 0.12);
    let (bodies, lo, hi) = bodies(&asm)?;
    let named = ports(job, &asm, &mut p, [lo, hi], &mut warnings)?;
    let stand = if p.mode == WireFlowMode::External {
        let surfaces: Vec<&BoundarySurface> = bodies.iter().map(|b| &b.surface).collect();
        Some(crate::with_job_threads(job, || tunnel::Stand::new(&surfaces, lo, hi, p.axis.axis(), p.axis.sign() > 0.0))?)
    } else {
        None
    };
    let (plan, length) = fit_grid(&p, lo, hi, &bodies, &named, stand.as_ref())?;
    let mut tunnel = stand.map(|stand| tunnel::Study::new(&p, &plan, stand));
    if let Some(study) = tunnel.as_mut() {
        study.names = bodies.iter().map(|b| b.id.clone()).collect();
    }
    let lattice = choose_lattice(&p, tunnel.as_ref().map_or(plan.spacing, |t| t.nest.wall_spacing()), &mut warnings)?;
    if let Some(study) = tunnel.as_mut().filter(|_| lattice.les) {
        study.air.smagorinsky = SMAGORINSKY;
    }
    let mut built = build_model(&p, &plan, bodies, &named.masks, length, &lattice, crate::job_threads(job), &mut warnings)?;
    let mesh_elapsed_ms = mesh_start.elapsed().as_millis() as u64;

    progress(WireStage::Solving, "Solving the flow (lattice Boltzmann)", FLOW_PROGRESS_LO);
    let solve_start = Instant::now();
    // On the job's thread cap like every other analysis, not the default pool of every core.
    let flow_hi = if p.thermal { HEAT_PROGRESS_LO } else { SOLVE_PROGRESS_HI };
    let flow_lo = if let Some(probe) = built.balance.take() {
        let hi = FLOW_PROGRESS_LO + BALANCE_PROGRESS * (flow_hi - FLOW_PROGRESS_LO);
        let trial = crate::progress::Relay::new(WireStage::Solving, "Balancing the inlet flow", FLOW_PROGRESS_LO, hi)
            .label(&flow_label)
            .run(progress, || crate::with_job_threads(job, || solve_fluid(&probe, Some(STEP), &built.obstacles, &Limits::default())))?
            .map_err(lbm_error)?;
        balance_inlet(&p, &mut built, &trial)?;
        hi
    } else {
        FLOW_PROGRESS_LO
    };
    let (result, heating) = crate::progress::Relay::new(WireStage::Solving, "Solving the flow (lattice Boltzmann)", flow_lo, flow_hi)
        .label(&flow_label)
        .run(progress, || {
            crate::with_job_threads(job, || match &tunnel {
                Some(study) => {
                    let solid: Vec<bool> = built.body_cell.iter().map(|b| *b >= 0).collect();
                    let air = heat::Air {
                        density: p.density,
                        viscosity: p.viscosity,
                        conductivity: p.conductivity,
                        specific_heat: p.specific_heat,
                        inlet: p.inlet_temp_c,
                    };
                    let heated = tunnel::Heated { bodies: &built.conducting_bodies, air };
                    let (result, heating) = tunnel::solve(study, &built.obstacles, &plan.grid(), &solid, p.thermal.then_some(&heated))?;
                    Ok::<_, WorkerError>((result, heating))
                }
                None => Ok((solve_fluid(&built.model, Some(STEP), &built.obstacles, &Limits::default()).map_err(lbm_error)?, None)),
            })
        })??;
    if let Some(report) = result.steady.as_ref().filter(|_| tunnel.is_some()) {
        // The tunnel names its own quantities and window.
        built.window_steps = (report.window / result.stats.time_step).round() as u64;
        (built.averaged, built.monitors) = (true, Vec::new());
    }
    if let Some(last) = result.frames.last() {
        check_flow(result.steady.as_ref().map(|s| s.reason), &last.velocity)?;
    }
    let cht_out = if p.thermal {
        progress(WireStage::Solving, "Solving conjugate heat transfer (FVM)", HEAT_PROGRESS_LO);
        let relay = crate::progress::Relay::new(WireStage::Solving, "Solving conjugate heat transfer (FVM)", HEAT_PROGRESS_LO, SOLVE_PROGRESS_HI)
            .label(&cht::heat_label);
        let out = if let Some(heating) = &heating {
            relay.run(progress, || crate::with_job_threads(job, || heating.finish(&result.grid, &result.solid)))??
        } else {
            let velocity = extract_steady_velocity(&result, built.averaged)?;
            let fluid: Vec<bool> = (0..result.grid.len()).map(|c| !result.solid.get(c).copied().unwrap_or(true)).collect();
            let input = cht::ChtInput {
                grid: &result.grid,
                fluid: &fluid,
                velocity: &velocity,
                bodies: &built.conducting_bodies,
                inlet: p.inlet,
                outlet: p.outlet,
                inlet_velocity: p.inlet_dir().map(|d| d * p.velocity * built.area_scale),
                density: p.density,
                viscosity: p.viscosity,
                conductivity: p.conductivity,
                specific_heat: p.specific_heat,
                inlet_temp_c: p.inlet_temp_c,
                les: built.les,
                char_length: built.length,
            };
            relay.run(progress, || cht::solve_cht(&input))??
        };
        warnings.extend(out.warnings.iter().cloned());
        Some(out)
    } else {
        None
    };
    let solve_elapsed_ms = solve_start.elapsed().as_millis() as u64;

    progress(WireStage::WritingResults, "Writing the flow results", 0.9);
    let post = post_process(&p, &plan, &built, tunnel.as_ref(), &result, cht_out.as_ref())?;
    warnings.extend(accuracy_warnings(&p, &plan, tunnel.as_ref(), &built, &post.summary, &result));
    warnings.extend(not_converged_warning(&post.summary, p.max_steps));
    for w in &result.warnings {
        if !warnings.contains(w) && !few_halfway_links(w) {
            warnings.push(w.clone());
        }
    }
    let surface_field = surface_field(&p, &asm.geometry, &result, &post, cht_out.as_ref())?;
    let volume_field = volume_field(&p, &plan, &result, &post, cht_out.as_ref())?;
    let volume_vtu = if job.export_volume_vtu { volume_vtu(&p, &result, &built, &post, cht_out.as_ref(), &mut warnings)? } else { None };
    let fluid_volume = post.fluid_cells as f64 * plan.spacing.powi(3);
    let summary = WireResultSummary {
        protocol_version: PROTOCOL_VERSION,
        job_id: job.job_id.clone(),
        study_id: job.study_id.clone(),
        node_count: plan.total(),
        element_count: post.fluid_cells,
        dof_count: 0,
        equation_count: 0,
        factor_entries: 0,
        mesh_volume_m3: fluid_volume,
        cad_volume_error_rel: None,
        min_scaled_jacobian: 1.0,
        straightened_edges: 0,
        unsnapped_vertices: 0,
        max_displacement_m: 0.0,
        max_von_mises_pa: 0.0,
        min_safety_factor: None,
        applied_force_n: [0.0; 3],
        reaction_force_n: post.summary.total_force_n,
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
        mesh_quality: None,
        stress_jump: None,
        volume_vtu_file: None,
        modal: None,
        buckling: None,
        body_summaries: Vec::new(),
        thermal: None,
        nonlinear: None,
        transient_thermal: None,
        harmonic: None,
        fatigue: None,
        volume_field_file: Some("volume_field.bin".into()),
        topology: None,
        drop_test: None,
        psd: None,
        cfd: Some(post.summary),
        equilibrium_force_residual_n: None,
        equilibrium_force_scale_n: None,
        moment_equilibrium_error_rel: None,
        moment_equilibrium_residual_n_m: None,
    };
    progress(WireStage::WritingResults, "Flow results ready", 1.0);
    Ok((SolveOutput { summary, surface_field, volume_vtu, volume_field: Some(volume_field) }, cht_out))
}

/// Mark the cells whose centres lie inside `surface`, curved faces by their exact surface: the
/// same cells FieldCraft's flow gives an obstacle of that surface.
fn mark_inside(surface: &BoundarySurface, exact: &[Option<AnalyticSurface>], grid: &Grid, inside: &mut [bool]) -> Result<(), WorkerError> {
    voxelise(surface, grid, inside).map_err(lbm_error)?;
    decide_near_curved(surface, exact, grid, inside).map_err(lbm_error)?;
    Ok(())
}

/// Voxelise the bodies, decide the layout, close the port faces' cells off the named ports
/// (`masks`) and build the FieldCraft model and its obstacles.
#[allow(clippy::too_many_arguments)]
fn build_model(
    p: &CfdParams,
    plan: &Plan,
    bodies: Vec<Body<'_>>,
    masks: &[PortMask],
    length: f64,
    lattice: &Lattice,
    threads: usize,
    warnings: &mut Vec<String>,
) -> Result<Built, WorkerError> {
    let grid = plan.grid();
    let n = grid.len();
    // The bodies voxelise in parallel on the job's thread cap, in body order; the first failing
    // body's error is the one reported.
    let body_masks = crate::assembly::map_bodies_parallel(bodies.iter().collect(), threads, |b: &Body<'_>| {
        let mut mine = vec![false; n];
        mark_inside(&b.surface, &b.exact, &grid, &mut mine)?;
        if !mine.contains(&true) {
            let what = b.id.as_ref().map_or_else(|| "a body".to_string(), |id| format!("body '{id}'"));
            return Err(WorkerError::invalid_hint(
                Some(b.id.as_deref().unwrap_or("geometry")),
                format!("{what} is thinner than one cell ({:.3} mm) and would not block the flow", plan.spacing * 1e3),
                "Give a smaller cell size, or leave a body that small out and study it by itself.",
            ));
        }
        Ok(mine)
    })?;
    let mut inside = vec![false; n];
    let mut body_cell = vec![-1i32; n];
    for (b, mine) in body_masks.iter().enumerate() {
        let id = i32::try_from(b).unwrap_or(i32::MAX);
        for ((all, owner), m) in inside.iter_mut().zip(body_cell.iter_mut()).zip(mine) {
            if *m && !*all {
                *owner = id;
            }
            *all |= *m;
        }
    }

    // The layout, the cells the flow may not enter (besides the CAD obstacles) and the fluid.
    let outside: Vec<bool> = inside.iter().map(|i| !i).collect();
    let (layout, mut blocked, mut fluid) = match p.mode {
        WireFlowMode::External => (Layout::External, vec![false; n], outside),
        WireFlowMode::Internal => {
            let exterior = flood(&grid, &outside, (0..n).filter(|c| on_wall(&grid, *c, p)));
            let bore: Vec<bool> = outside.iter().zip(&exterior).map(|(o, e)| *o && !e).collect();
            let bore_from_inlet = flood(&grid, &bore, (0..n).filter(|c| on_face(&grid, *c, p.inlet)));
            let hollow = (0..n).any(|c| bore_from_inlet[c] && on_face(&grid, c, p.outlet));
            if hollow {
                warnings.push("Internal flow: the part is hollow, so the flow runs through its bore and the part is a wall".to_string());
                (Layout::Hollow, exterior, bore)
            } else {
                warnings.push(
                    "Internal flow: the part has no bore from inlet to outlet, so its solid volume is taken as the fluid (a duct's air)".to_string(),
                );
                (Layout::FluidVolume, outside, inside.clone())
            }
        }
    };
    if !fluid.iter().any(|f| *f) {
        return Err(WorkerError::invalid_hint(Some(OWNER), "the flow has no fluid cells", "Give a smaller cell size."));
    }
    mask_ports(&grid, layout, &body_masks, masks, &mut fluid, &mut blocked, warnings)?;
    let from_inlet = flood(&grid, &fluid, (0..n).filter(|c| on_face(&grid, *c, p.inlet)));
    if !(0..n).any(|c| from_inlet[c] && on_face(&grid, c, p.outlet)) {
        return Err(WorkerError::invalid_hint(
            Some(OWNER),
            "no fluid path joins the inlet to the outlet",
            "Check the flow direction, or give a smaller cell size so the passage is resolved.",
        ));
    }

    // The inlet blows the study's flow rate, its velocity times the passage's true area, through
    // the inlet's cells.
    let inlet = if layout == Layout::External {
        InletAreas { cells: 1.0, passage: 1.0, cut: false }
    } else {
        inlet_areas(&grid, p, layout, &bodies, &fluid, &inside)?
    };
    let inlet_scale = if inlet.cells > 0.0 && inlet.passage > 0.0 { inlet.passage / inlet.cells } else { 1.0 };

    // Obstacles: the CAD bodies (unless they are the fluid), then the blocking boxes.
    let mut obstacles = Vec::new();
    let mut names = Vec::new();
    let mut stepped = false;
    let mut conducting = Vec::new();
    let mut conducting_bodies = Vec::new();
    let mut model = Model::default();
    if layout != Layout::FluidVolume {
        let total_volume: f64 = bodies.iter().map(|b| b.volume.abs()).sum();
        for (b, mask) in bodies.into_iter().zip(body_masks) {
            if p.thermal {
                match solid_properties(b.material) {
                    Some((_density, k, _c)) => {
                        let share = if total_volume > 0.0 { b.volume.abs() / total_volume } else { 0.0 };
                        conducting_bodies.push(cht::ConductingBody {
                            name: b.id.clone(),
                            obstacle: obstacles.len(),
                            cells: mask,
                            conductivity_w_m_k: k,
                            power_w: p.power * share,
                            volume_m3: b.volume.abs(),
                        });
                        conducting.push(b.name.clone());
                    }
                    None if p.power > 0.0 => {
                        return Err(WorkerError::invalid_hint(
                            Some(&b.material.name),
                            "a heated part needs a density, a conductivity and a specific heat",
                            "Give the part's material its thermal properties, or set the solid heat power to 0.",
                        ));
                    }
                    None => warnings.push(format!(
                        "Material '{}' has no density, conductivity or specific heat, so its part is an adiabatic wall",
                        b.material.name
                    )),
                }
            }
            names.push(b.name.clone());
            obstacles.push(Obstacle { body: b.name, surface: b.surface, faces: b.faces, exact: b.exact });
        }
    } else {
        if p.thermal && p.power > 0.0 {
            warnings.push("Internal flow through the part's own volume has no solid to heat; the solid heat power is ignored".to_string());
        }
        // The passage's true walls: a block around the part with the part's own surface as its
        // cavity. Several bodies may touch, which no single surface describes, so their walls
        // stay the cell faces of the blocking boxes below.
        stepped = walls_off_cells(&grid, p, &bodies, &fluid);
        if let [b] = bodies.as_slice()
            && let Some(casing) = casing(b, plan)
        {
            let mut covered = vec![false; n];
            mark_inside(&casing.surface, &casing.exact, &grid, &mut covered)?;
            if covered.contains(&true) && covered.iter().zip(&inside).all(|(c, i)| *c != *i) {
                for (b, c) in blocked.iter_mut().zip(&covered) {
                    *b = *b && !*c;
                }
                names.push(casing.body.clone());
                obstacles.push(casing);
                stepped = false;
            }
        }
    }
    let boxes = merge_blocks(&grid, &blocked);
    if boxes.len() > MAX_BLOCKS {
        return Err(WorkerError::invalid_hint(
            Some(OWNER),
            format!("the passage needs {} blocking boxes, above the limit of {MAX_BLOCKS}", boxes.len()),
            "Give a larger cell size.",
        ));
    }
    let h = plan.spacing;
    for (i, (blo, bhi)) in boxes.iter().enumerate() {
        let mut lo = [0.0; 3];
        let mut hi = [0.0; 3];
        for a in 0..3 {
            lo[a] = plan.min[a] + blo[a] as f64 * h - if blo[a] == 0 { h } else { 0.0 };
            hi[a] = plan.min[a] + bhi[a] as f64 * h + if bhi[a] == plan.cells[a] { h } else { 0.0 };
        }
        let name = format!("Block{i}");
        names.push(name.clone());
        obstacles.push(Obstacle {
            body: name,
            surface: cuboid_surface(lo, hi)?,
            faces: BOX_FACES.iter().map(|s| s.to_string()).collect(),
            exact: Vec::new(),
        });
    }

    // The fluid and its box (always isothermal in LBM; CHT runs on the solved velocity field).
    model.add_material(
        FLUID_MATERIAL,
        Material { density: Some(p.density), fluid: Some(Fluid::Newtonian { viscosity: p.viscosity }), thermal: None, ..Material::default() },
    )?;
    let velocity = p.inlet_dir().map(|d| d * p.velocity * inlet_scale);
    let (inlet_face, outlet_face) = (p.inlet, p.outlet);
    let side = if layout == Layout::External { FaceCondition::Slip {} } else { FaceCondition::Wall {} };
    let mut faces = BoxFaces { x_min: side, x_max: side, y_min: side, y_max: side, z_min: side, z_max: side };
    *faces.get_mut(inlet_face) = FaceCondition::Velocity { velocity, profile: Profile::Uniform };
    *faces.get_mut(outlet_face) = FaceCondition::Pressure { pressure: p.outlet_pressure, outflow: Outflow::Convective, sigma: None };
    let domain = FluidDomain {
        material: FLUID_MATERIAL.into(),
        min: plan.min,
        max: plan.max,
        spacing: h,
        faces,
        obstacles: names,
        surfaces: Vec::new(),
        // At rest: the inlet ramp below starts the flow without a pressure wave.
        initial_velocity: [0.0; 3],
        acceleration: [0.0; 3],
        tolerance: None,
        thermal: None,
        porous: Vec::new(),
        fans: Vec::new(),
        actuator_disks: Vec::new(),
        baffles: Vec::new(),
        free_surface: None,
        layers: Vec::new(),
        refinement: Vec::new(),
    };
    model.add_fluid_domain(DOMAIN, domain)?;
    let ramp = inlet_ramp(p, plan, lattice.time_step, p.max_steps);
    let (steady, monitors) = steady_rule(p, plan, layout, &obstacles, ramp, lattice.les);
    let averaged = steady.averaging.is_some();
    let window_steps = steady.window.map_or(0, |w| (w / lattice.time_step).round().max(1.0) as u64);
    let collision = lattice.regularized.then_some(Collision::Regularized);
    let turbulence =
        lattice.les.then_some(Turbulence::Smagorinsky { constant: SMAGORINSKY, prandtl: TURBULENT_PRANDTL, van_driest: None, wall_model: None });
    let procedure = |steps: u64, frames: u32, steady: Option<Steady>| Procedure::Fluid {
        domain: DOMAIN.into(),
        end_time: None,
        steps: Some(steps),
        time_step: Some(lattice.time_step),
        frames,
        magic: None,
        sigma: None,
        collision,
        turbulence,
        steady,
        // Curved walls, and flat ones between cell centres, where the CAD has them.
        walls: WallTreatment::Interpolated,
        inlet_ramp: Some(ramp),
        trace_bulk_one: false,
    };
    // The balancing run is the same flow, stopped early.
    let balance_steps = ((ramp + BALANCE_FLOWS * flow_length(p, plan) / p.velocity.max(f64::MIN_POSITIVE)) / lattice.time_step).ceil();
    let balance = if layout != Layout::External && inlet.cut && !lattice.les && balance_steps < f64::from(p.max_steps) {
        let mut probe = model.clone();
        probe.add_step(Step::new(STEP, procedure(balance_steps.max(1.0) as u64, 1, None)), None)?;
        Some(probe)
    } else {
        None
    };
    model.add_step(Step::new(STEP, procedure(u64::from(p.max_steps), FRAMES, Some(steady))), None)?;

    let length = match layout {
        Layout::Hollow => {
            // The bore's equivalent diameter, from its middle cross-section along a straight
            // flow, or from the inlet layer of a bend (counting only cells reachable from the
            // open inlet, so closed parallel or coaxial bores are excluded).
            let axis = p.inlet.axis();
            let at = if p.outlet.axis() == axis { grid.cells[axis] / 2 } else { face_layer(&grid, p.inlet) };
            let cells = (0..n).filter(|c| from_inlet[*c] && in_layer(&grid, *c, axis, at)).count();
            2.0 * (cells as f64 * h * h / std::f64::consts::PI).sqrt()
        }
        Layout::External | Layout::FluidVolume => length,
    };
    if lattice.speed > LATTICE_SPEED + 1e-9 {
        warnings.push(format!(
            "The lattice Mach number is {:.3}: compressibility errors of a few percent are possible",
            lattice.speed / 3f64.sqrt().recip()
        ));
    }
    Ok(Built {
        model,
        obstacles,
        layout,
        conducting,
        conducting_bodies,
        length,
        monitors,
        window_steps,
        inlet_scale,
        area_scale: inlet_scale,
        flow_rate: p.velocity * inlet.passage,
        stepped,
        narrowest: if layout == Layout::External {
            None
        } else {
            narrowest(&grid, p, &flood(&grid, &from_inlet, (0..n).filter(|c| on_face(&grid, *c, p.outlet))))
        },
        balance,
        averaged,
        les: lattice.les,
        body_cell,
    })
}

/// The volume flow (m³/s) past the plane `depth` cells inside box face `face` (into the box at
/// the inlet, out of it at the outlet, when `outward`), through the grid's fluid cells.
fn flow_through(result: &FluidResult, face: BoxFace, depth: usize, outward: bool) -> Option<f64> {
    let grid = &result.grid;
    let a = face.axis();
    let layer = if face.is_max() { grid.cells[a].checked_sub(1 + depth)? } else { depth };
    let velocity = &result.frames.last()?.velocity;
    let sign = if face.is_max() == outward { 1.0 } else { -1.0 };
    let sum: f64 = (0..grid.len())
        .filter(|c| in_layer(grid, *c, a, layer) && !result.solid.get(*c).copied().unwrap_or(true))
        .filter_map(|c| velocity.get(c))
        .map(|v| f64::from(v[a]))
        .sum();
    Some(sign * sum * grid.spacing * grid.spacing).filter(|q| q.is_finite())
}

/// The volume flows just inside the inlet and the outlet of an internal flow.
fn end_flows(p: &CfdParams, result: &FluidResult) -> Option<(f64, f64)> {
    Some((flow_through(result, p.inlet, FLOW_DEPTH, false)?, flow_through(result, p.outlet, FLOW_DEPTH, true)?))
}

/// Raise or lower the inlet's speed by what the `trial` run lost to its walls or gained from
/// them, so the passage carries the study's flow.
fn balance_inlet(p: &CfdParams, built: &mut Built, trial: &FluidResult) -> Result<(), WorkerError> {
    let Some((first, last)) = end_flows(p, trial) else { return Ok(()) };
    let mean = 0.5 * (first + last);
    if !(mean > 0.0 && built.flow_rate > 0.0) {
        return Ok(());
    }
    let scale = built.flow_rate / mean;
    if (scale - 1.0).abs() <= BALANCE_TOLERANCE || (scale - 1.0).abs() > BALANCE_LIMIT {
        return Ok(());
    }
    built.inlet_scale *= scale;
    if let Some(mut domain) = built.model.fluid_domain(DOMAIN).cloned() {
        let velocity = p.inlet_dir().map(|d| d * p.velocity * built.inlet_scale);
        *domain.faces.get_mut(p.inlet) = FaceCondition::Velocity { velocity, profile: Profile::Uniform };
        built.model.replace_fluid_domain(DOMAIN, domain)?;
    }
    Ok(())
}

/// The box's length along the flow: along the inlet's axis, plus along the outlet's when the
/// flow turns (an L-bend).
fn flow_length(p: &CfdParams, plan: &Plan) -> f64 {
    let along = |a: usize| plan.max.get(a).zip(plan.min.get(a)).map_or(0.0, |(hi, lo)| (hi - lo).max(0.0));
    let (inlet, outlet) = (p.inlet.axis(), p.outlet.axis());
    along(inlet) + if outlet == inlet { 0.0 } else { along(outlet) }
}

/// The steady-state rule: FieldCraft's velocity field monitor (and, with heat, its temperature
/// field monitor over the fluid and the conducting solids), plus the force the summary reports
/// (the bodies' drag in a wind tunnel; in a duct the force on its walls, which balances the
/// pressure drop), each to [`STEADY_TOLERANCE`] over a window of [`STEADY_WINDOW_FLOWS`]
/// flow-throughs, never before the inlet ramp (`ramp` seconds) has ended. With the subgrid model
/// (`les`) the rule judges running means from [`STEADY_AVERAGE_FLOWS`] flow-throughs after the
/// ramp. Returns the rule and the names of its extra monitors, in order.
fn steady_rule(p: &CfdParams, plan: &Plan, layout: Layout, obstacles: &[Obstacle], ramp: f64, les: bool) -> (Steady, Vec<String>) {
    let mut faces = Vec::new();
    if layout != Layout::External {
        faces.extend(BoxFace::ALL.iter().filter(|f| **f != p.inlet && **f != p.outlet).map(|f| FluidBoundary::Box(*f)));
    }
    for o in obstacles.iter().filter(|o| o.body.starts_with("Part") || o.body == CASING) {
        faces.extend(o.faces.iter().filter_map(|f| GeometryRef::face(o.body.as_str(), f.as_str()).ok()).map(FluidBoundary::Surface));
    }
    let mut monitors = Vec::new();
    let mut names = Vec::new();
    // Any thousand of the faces show whether the force still changes.
    faces.truncate(MAX_MONITOR_FACES);
    if !faces.is_empty() {
        monitors.push(FlowMonitor::Force { faces });
        names.push(if layout == Layout::External { "drag" } else { "wall force" }.to_string());
    }
    let flow_time = if p.velocity > 0.0 { flow_length(p, plan) / p.velocity } else { 0.0 };
    let window = (STEADY_WINDOW_FLOWS * flow_time).is_finite().then_some(STEADY_WINDOW_FLOWS * flow_time).filter(|w| *w > 0.0);
    let ramp = if ramp.is_finite() { ramp.max(0.0) } else { 0.0 };
    let min_time = (ramp > 0.0).then_some(ramp);
    let start = ramp + STEADY_AVERAGE_FLOWS * flow_time;
    let averaging = ((les || layout == Layout::External) && start.is_finite()).then_some(Averaging { start });
    (Steady { monitors, tolerance: STEADY_TOLERANCE, window, min_time, divergence: None, averaging }, names)
}

/// The inlet ramp's length in seconds: [`RAMP_PERIODS`] acoustic periods `4 L / c_s` of the
/// box's longest side, at most [`MAX_RAMP_SHARE`] of the run.
fn inlet_ramp(p: &CfdParams, plan: &Plan, time_step: f64, max_steps: u32) -> f64 {
    let longest = plan.cells.get(p.inlet.axis()).copied().unwrap_or(1) as f64;
    // c_s = 1/√3 cells per step.
    let period = 4.0 * longest * 3f64.sqrt() * time_step;
    (RAMP_PERIODS * period).min(MAX_RAMP_SHARE * f64::from(max_steps) * time_step)
}

/// What the post-processing found.
struct Post {
    summary: WireCfdSummary,
    fluid_cells: usize,
    /// Per cell: a fluid cell, or a conducting solid's cell.
    fluid: Vec<bool>,
    conducting: Vec<bool>,
    /// The final frame's index.
    frame: usize,
}

/// The least-squares line through evenly spaced `values`, read one step before the first.
fn line_before(values: &[f64]) -> f64 {
    let n = values.len() as f64;
    let mid = 0.5 * (n - 1.0);
    let mean = values.iter().sum::<f64>() / n.max(1.0);
    let (up, across) = values.iter().enumerate().fold((0.0, 0.0), |(u, a), (i, v)| {
        let x = i as f64 - mid;
        (u + x * (v - mean), a + x * x)
    });
    if across > 0.0 { mean - up / across * (mid + 1.0) } else { mean }
}

/// The summary of a solved flow.
fn post_process(
    p: &CfdParams,
    plan: &Plan,
    built: &Built,
    tunnel: Option<&tunnel::Study>,
    result: &FluidResult,
    cht_out: Option<&cht::ChtOutput>,
) -> Result<Post, WorkerError> {
    let frame_index = result.frames.len().checked_sub(1).ok_or_else(|| WorkerError::Internal("the flow solve wrote no frame".into()))?;
    let frame = result.frames.get(frame_index).ok_or_else(|| WorkerError::Internal("the flow solve wrote no frame".into()))?;
    let reason = result.steady.as_ref().map(|s| s.reason);
    let grid = &result.grid;
    let n = grid.len();
    let fluid: Vec<bool> = (0..n).map(|c| !result.solid.get(c).copied().unwrap_or(true)).collect();
    let fluid_cells = fluid.iter().filter(|f| **f).count();
    let conducting = cht_out.map_or_else(|| vec![false; n], |c| c.conducting.clone());

    // The peak speed, leaving out the inlet and outlet layers (a pressure outlet's layer).
    let speed = |c: usize| frame.velocity.get(c).map_or(0.0, |v| speed_of(*v));
    let interior = (0..n).filter(|c| fluid[*c] && !result.in_open_layer(*c)).map(speed).fold(0.0, f64::max);
    let max_velocity = if interior > 0.0 { interior } else { (0..n).filter(|c| fluid[*c]).map(speed).fold(0.0, f64::max) };

    // The mean pressure of the inlet and outlet layers, averaged over the frames of the run's
    // second half (the weakly compressible scheme's start-up pressure waves ring for a while).
    let late: Vec<&fieldcraft_lbm::Frame> = result.frames.iter().filter(|f| f.time >= 0.5 * frame.time).collect();
    let layer_pressure = |face: BoxFace, depth: usize| {
        let a = face.axis();
        let layer = if face.is_max() { grid.cells[a].checked_sub(1 + depth)? } else { depth };
        let cells: Vec<usize> = (0..n).filter(|c| fluid[*c] && in_layer(grid, *c, a, layer)).collect();
        let (sum, count) =
            late.iter().flat_map(|f| cells.iter().filter_map(|c| f.pressure.get(*c))).fold((0.0, 0usize), |(s, k), v| (s + f64::from(*v), k + 1));
        (count > 0).then(|| (sum / count as f64, cells.len()))
    };
    let first = layer_pressure(p.inlet, 0);
    let inlet_p = match (p.mode, first) {
        (WireFlowMode::Internal, Some((read, cells))) => {
            let next: Vec<f64> = (1..=INLET_FIT_LAYERS)
                .map_while(|k| layer_pressure(p.inlet, k))
                .filter(|(_, k)| k.abs_diff(cells) <= cells / INLET_FIT_SAME_PASSAGE)
                .map(|(v, _)| v)
                .collect();
            if next.len() == INLET_FIT_LAYERS { line_before(&next) } else { read }
        }
        (_, first) => first.map_or(0.0, |(v, _)| v),
    };
    let outlet_p = layer_pressure(p.outlet, 0).map_or(0.0, |(v, _)| v);

    // The force the fluid exerts on the bodies (external) or on every wall (internal), averaged
    // over the run's second half: start-up pressure waves and eddies make single readings swing
    // well beyond the mean.
    let open = [BOX_FACES.get(p.inlet.index()), BOX_FACES.get(p.outlet.index())];
    let end_time = result.history_times.last().copied().unwrap_or(0.0);
    let window: Vec<usize> = result.history_times.iter().enumerate().filter(|(_, t)| **t >= 0.5 * end_time).map(|(i, _)| i).collect();
    let mut total = [0.0; 3];
    for f in &result.forces {
        let counts = match built.layout {
            Layout::External => f.body.as_deref().is_some_and(|b| b.starts_with("Part")),
            Layout::Hollow | Layout::FluidVolume => f.body.is_some() || !open.iter().any(|o| o.is_some_and(|o| *o == f.name)),
        };
        if !counts {
            continue;
        }
        let samples: Vec<&[f64; 3]> = window.iter().filter_map(|i| f.force.get(*i)).collect();
        let mean = if samples.is_empty() {
            f.force.last().copied().unwrap_or([0.0; 3])
        } else {
            [0, 1, 2].map(|a| samples.iter().map(|v| v[a]).sum::<f64>() / samples.len() as f64)
        };
        for a in 0..3 {
            total[a] += mean[a];
        }
    }
    let dir = p.inlet_dir();
    let drag = dot(total, dir);
    let lift = norm(sub(total, dir.map(|d| d * drag)));

    let (min_t, max_t, max_solid) = if let Some(cht) = cht_out {
        let t = |c: usize| cht.temperature_c.get(c).copied();
        let range = (0..n)
            .filter(|c| fluid[*c] || conducting[*c])
            .filter_map(t)
            .filter(|v| v.is_finite())
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| (lo.min(v), hi.max(v)));
        let solid = (0..n).filter(|c| conducting[*c]).filter_map(t).filter(|v| v.is_finite()).fold(f64::NEG_INFINITY, f64::max);
        (
            range.0.is_finite().then_some(range.0),
            range.1.is_finite().then_some(cht.hottest_c.map_or(range.1, |t| t.max(range.1))),
            cht.hottest_c.or((!built.conducting.is_empty() && solid.is_finite()).then_some(solid)),
        )
    } else {
        (None, None, None)
    };

    let streamlines = streamlines(p, plan, result, frame_index, &fluid);
    let summary = WireCfdSummary {
        mode: p.mode,
        grid_dims: grid.cells,
        cell_size_m: grid.spacing,
        fluid_cells,
        steps_run: frame.step,
        steady_converged: reason == Some(StopReason::Steady),
        max_velocity_m_s: max_velocity,
        mean_inlet_pressure_pa: inlet_p,
        mean_outlet_pressure_pa: outlet_p,
        pressure_drop_pa: inlet_p - outlet_p,
        drag_force_n: drag,
        lift_force_n: lift,
        total_force_n: total,
        reynolds_number: p.density * p.velocity * tunnel.map_or(built.length, tunnel::Study::width) / p.viscosity,
        min_temperature_c: min_t,
        max_temperature_c: max_t,
        max_solid_temperature_c: max_solid,
        streamlines,
        convergence: convergence(result, built),
        fluid_conductivity_factor: None,
    };
    Ok(Post { summary, fluid_cells, fluid, conducting, frame: frame_index })
}

/// The convergence record of a run with a stop rule: why it stopped and each monitored
/// quantity's relative change over the last full window it measured.
fn convergence(result: &FluidResult, built: &Built) -> Option<WireCfdConvergence> {
    let report = result.steady.as_ref()?;
    let stop_reason = if report.reason == StopReason::Steady { WireCfdStopReason::Steady } else { WireCfdStopReason::StepLimit };
    // FieldCraft's own field monitors come first, then the rule's monitors in order.
    let fields = report.quantities.len().saturating_sub(built.monitors.len());
    let residuals = report
        .quantities
        .iter()
        .enumerate()
        .filter_map(|(i, label)| {
            let quantity = if i < fields { label.clone() } else { built.monitors.get(i - fields)?.clone() };
            let value = report.samples.iter().rev().find_map(|s| s.changes.get(i).copied().flatten())?;
            Some(WireCfdResidual { quantity, value })
        })
        .collect();
    Some(WireCfdConvergence { stop_reason, tolerance: report.tolerance, window_steps: built.window_steps, averaged: built.averaged, residuals })
}

/// The warning of a run that reached its step limit before the flow settled, naming the
/// quantity furthest from settling and its last relative change.
fn not_converged_warning(c: &WireCfdSummary, max_steps: u32) -> Option<String> {
    let record = c.convergence.as_ref()?;
    if record.stop_reason == WireCfdStopReason::Steady {
        return None;
    }
    let mean = if record.averaged { "time-averaged " } else { "" };
    let change = match record.largest_residual() {
        Some(r) => format!(
            "its {mean}{} still changed by {:.1e} over the last {} steps (the steady tolerance is {:.0e})",
            r.quantity, r.value, record.window_steps, record.tolerance
        ),
        None if record.averaged => "it ended before its running means began".to_string(),
        None => "the run was too short to measure its change".to_string(),
    };
    let kind = if record.averaged { "means" } else { "a snapshot" };
    Some(format!(
        "Not converged: the flow did not settle within the {max_steps}-step limit; {change}, so the results are {kind} of a flow still changing. Raise the step limit and solve again"
    ))
}

/// Whether `warning` is FieldCraft's note that interpolated walls kept some links halfway
/// (`interpolated walls: 112 of 40536 wall links …`) and they are too few to matter: every
/// passage has some, in its corners.
fn few_halfway_links(warning: &str) -> bool {
    let Some(rest) = warning.strip_prefix("interpolated walls: ") else { return false };
    let mut counts = rest.split(' ').filter_map(|w| w.parse::<f64>().ok());
    counts.next().zip(counts.next()).is_some_and(|(kept, all)| kept < HALFWAY_SHARE * all)
}

/// What a user should know of the results' accuracy: how far the wind tunnel's drag stands off a
/// measured body's, a turbulent flow the grid does not resolve, and a duct whose walls leak.
fn accuracy_warnings(
    p: &CfdParams,
    plan: &Plan,
    tunnel: Option<&tunnel::Study>,
    built: &Built,
    c: &WireCfdSummary,
    result: &FluidResult,
) -> Vec<String> {
    if let Some(study) = tunnel {
        return study.notes(built.les, c.reynolds_number);
    }
    let mut out = Vec::new();
    if c.reynolds_number > TURBULENT_DUCT_RE {
        out.push(format!(
            "The flow in the duct is turbulent (Reynolds number {:.0}, above {TURBULENT_DUCT_RE:.0}) and this grid does not resolve its thin wall layer: the pressure drop can come out several times too high, and the wall temperatures are rough estimates. Use a published friction factor for a design value",
            c.reynolds_number
        ));
    }
    let cell_re = p.velocity * plan.spacing / p.kinematic_viscosity();
    if !built.les && cell_re > COARSE_CELL_RE {
        out.push(format!(
            "The cells are coarse for this flow (cell Reynolds number {cell_re:.0}, best kept under {COARSE_CELL_RE:.0}): the pressure drop can be 10 % or more off and a long run can diverge. Give a cell size of {:.2} mm or less",
            1e3 * plan.spacing * COARSE_CELL_RE / cell_re
        ));
    }
    if let Some((first, last)) = end_flows(p, result)
        && built.flow_rate > 0.0
        && !built.les
        && c.steady_converged
    {
        let change = (last - first) / built.flow_rate;
        if change.abs() > LEAK_WARNING {
            out.push(format!(
                "The flow through the duct {} by {:.0} % from the inlet to the outlet: the cells are coarse for its walls. Use smaller cells for a sharper pressure drop",
                if change < 0.0 { "falls" } else { "rises" },
                100.0 * change.abs()
            ));
        }
    }
    out.extend(flow_warning(built.flow_rate, end_flows(p, result)));
    if built.stepped {
        out.push(
            "The walls of the air volume follow the cells in steps, not the CAD surface: the pressure drop can read 10 to 25 % high. Give the air as one body, or change the cell size slightly"
                .to_string(),
        );
    }
    if let Some(cells) = built.narrowest.filter(|n| *n < NARROW_CELLS) {
        out.push(format!(
            "The narrowest place of the passage is only {cells} cells across: the pressure drop through it is a rough estimate. Give a cell size of {:.3} mm or less",
            1e3 * plan.spacing * cells as f64 / NARROW_CELLS as f64
        ));
    }
    out
}

/// The warning for a passage that does not carry the study's flow: its pressure drop belongs to
/// the flow it does carry. The inlet balance corrects only up to [`BALANCE_LIMIT`].
fn flow_warning(asked: f64, ends: Option<(f64, f64)>) -> Option<String> {
    let (first, last) = ends?;
    let share = 0.5 * (first + last) / asked;
    (asked > 0.0 && (share - 1.0).abs() > LEAK_WARNING).then(|| {
        if !(0.0..=2.0).contains(&share) {
            return "The flow through the passage is unstable on these cells: do not use its pressure drop or temperatures. Use smaller cells".to_string();
        }
        format!(
            "The passage carries {:.0} % of the flow the study asks for, so the pressure drop and the cooling are those of that flow. Use smaller cells",
            100.0 * share
        )
    })
}

/// The cells around `p` and their trilinear weights over the cell centres (clamped to the
/// grid); `None` outside the box.
fn stencil(grid: &Grid, p: [f64; 3]) -> Option<[(usize, f64); 8]> {
    let mut base = [0usize; 3];
    let mut next = [0usize; 3];
    let mut frac = [0.0f64; 3];
    for a in 0..3 {
        let n = grid.cells[a];
        let t = (p[a] - grid.origin[a]) / grid.spacing;
        if !(t >= -1e-9 && t <= n as f64 + 1e-9) {
            return None;
        }
        let t = (t - 0.5).clamp(0.0, n.saturating_sub(1) as f64);
        let i0 = (t.floor() as usize).min(n.saturating_sub(2));
        base[a] = i0;
        next[a] = (i0 + 1).min(n.saturating_sub(1));
        frac[a] = if next[a] > i0 { (t - i0 as f64).clamp(0.0, 1.0) } else { 0.0 };
    }
    let mut out = [(0usize, 0.0f64); 8];
    for (k, slot) in out.iter_mut().enumerate() {
        let mut ijk = [0usize; 3];
        let mut w = 1.0;
        for a in 0..3 {
            let high = k >> a & 1 == 1;
            ijk[a] = if high { next[a] } else { base[a] };
            w *= if high { frac[a] } else { 1.0 - frac[a] };
        }
        *slot = (grid.index(ijk), w);
    }
    Some(out)
}

/// The weighted mean of `value` over the stencil's cells that `keep`; `None` if none is kept.
fn masked(st: &[(usize, f64); 8], keep: &[bool], value: impl Fn(usize) -> Option<f64>) -> Option<f64> {
    let (mut sum, mut weight) = (0.0, 0.0);
    for (c, w) in st {
        if *w > 0.0
            && keep.get(*c).copied().unwrap_or(false)
            && let Some(v) = value(*c)
        {
            sum += w * v;
            weight += w;
        }
    }
    (weight > 1e-12).then(|| sum / weight)
}

/// The velocity at `p` (trilinear over the cell centres; zero in solid cells).
fn velocity_at(grid: &Grid, velocity: &[[f32; 3]], p: [f64; 3]) -> Option<[f64; 3]> {
    let st = stencil(grid, p)?;
    let mut v = [0.0; 3];
    for (c, w) in st {
        let cell = velocity.get(c)?;
        for a in 0..3 {
            v[a] += w * f64::from(cell[a]);
        }
    }
    Some(v)
}

/// Up to 16 streamlines seeded on a 4 × 4 grid one cell inside the inlet, over the inlet's
/// central 70 %, traced with the midpoint (RK2) rule in steps of 0.6 cells and stored every few
/// steps so 48 points can span the box.
fn streamlines(p: &CfdParams, plan: &Plan, result: &FluidResult, frame: usize, fluid: &[bool]) -> Vec<WireStreamline> {
    let Some(f) = result.frames.get(frame) else {
        return Vec::new();
    };
    let grid = &result.grid;
    let h = grid.spacing;
    let axis = p.inlet.axis();
    let sign = p.inlet_dir()[axis];
    let [t1, t2] = transverse(axis);
    let inlet = if sign > 0.0 { plan.min[axis] } else { plan.max[axis] };
    // The path a line may need: along the inlet axis, and on to the outlet across a bend.
    let length = plan.max[axis] - plan.min[axis] + if p.outlet.axis() == axis { 0.0 } else { plan.max[p.outlet.axis()] - plan.min[p.outlet.axis()] };
    let ds = STREAMLINE_STEP * h;
    let stride = ((length / (ds * (STREAMLINE_POINTS - 1) as f64)).ceil() as usize).max(1);
    let stall = STREAMLINE_STALL * p.velocity;
    // The seeds span the central 70 % of the inlet layer's fluid cells.
    let layer = face_layer(grid, p.inlet);
    let mut span = [[f64::INFINITY, f64::NEG_INFINITY]; 3];
    for c in (0..grid.len()).filter(|c| fluid.get(*c).copied().unwrap_or(false) && in_layer(grid, *c, axis, layer)) {
        let x = grid.centre(c);
        for a in 0..3 {
            span[a] = [span[a][0].min(x[a] - 0.5 * h), span[a][1].max(x[a] + 0.5 * h)];
        }
    }
    if !span[t1].iter().chain(&span[t2]).all(|v| v.is_finite()) {
        return Vec::new();
    }
    let at = |s: usize, a: usize| {
        let share = (1.0 - STREAMLINE_SPAN) / 2.0 + STREAMLINE_SPAN * s as f64 / (SEEDS_PER_SIDE - 1) as f64;
        span[a][0] + share * (span[a][1] - span[a][0])
    };
    let mut lines = Vec::new();
    for s1 in 0..SEEDS_PER_SIDE {
        for s2 in 0..SEEDS_PER_SIDE {
            let mut x = [0.0; 3];
            x[axis] = inlet + sign * 1.5 * h;
            x[t1] = at(s1, t1);
            x[t2] = at(s2, t2);
            if !grid.cell_at(x).is_some_and(|c| fluid.get(c).copied().unwrap_or(false)) {
                continue;
            }
            let mut points = Vec::with_capacity(STREAMLINE_POINTS);
            let mut speeds = Vec::with_capacity(STREAMLINE_POINTS);
            let Some(v0) = velocity_at(grid, &f.velocity, x) else {
                continue;
            };
            points.push(x);
            speeds.push(norm(v0));
            let mut step = 0usize;
            while points.len() < STREAMLINE_POINTS && step < stride * STREAMLINE_POINTS * 2 {
                step += 1;
                let Some(v) = velocity_at(grid, &f.velocity, x) else { break };
                let speed = norm(v);
                if speed < stall {
                    break;
                }
                let dt = ds / speed;
                let mid = [0, 1, 2].map(|a| x[a] + 0.5 * dt * v[a]);
                let Some(vm) = velocity_at(grid, &f.velocity, mid) else { break };
                if norm(vm) < stall {
                    break;
                }
                let next = [0, 1, 2].map(|a| x[a] + dt * vm[a]);
                if !grid.cell_at(next).is_some_and(|c| fluid.get(c).copied().unwrap_or(false)) {
                    break;
                }
                x = next;
                if step.is_multiple_of(stride) {
                    points.push(x);
                    speeds.push(velocity_at(grid, &f.velocity, x).map_or(speed, norm));
                }
            }
            if points.len() >= 2 {
                lines.push(WireStreamline { points_m: points, speed_m_s: speeds });
            }
        }
    }
    lines
}

/// The nearest cell to `p` that `keep`s, within three cells of the one holding it.
fn nearest_cell(grid: &Grid, p: [f64; 3], keep: impl Fn(usize) -> bool) -> Option<usize> {
    let mut home = [0i64; 3];
    for a in 0..3 {
        let t = ((p[a] - grid.origin[a]) / grid.spacing).floor();
        home[a] = (t as i64).clamp(0, grid.cells[a] as i64 - 1);
    }
    let mut best: Option<(f64, usize)> = None;
    for r in 0..=3i64 {
        for dk in -r..=r {
            for dj in -r..=r {
                for di in -r..=r {
                    if di.abs().max(dj.abs()).max(dk.abs()) != r {
                        continue;
                    }
                    let q = [home[0] + di, home[1] + dj, home[2] + dk];
                    if (0..3).any(|a| q[a] < 0 || q[a] >= grid.cells[a] as i64) {
                        continue;
                    }
                    let c = grid.index(q.map(|v| v as usize));
                    if !keep(c) {
                        continue;
                    }
                    let d = norm(sub(grid.centre(c), p));
                    if best.is_none_or(|(bd, _)| d < bd) {
                        best = Some((d, c));
                    }
                }
            }
        }
        if best.is_some() {
            break;
        }
    }
    best.map(|(_, c)| c)
}

/// The `FXSF` v2 field: the CAD faces, then the mid-plane slice, with the final frame's speed,
/// pressure and (with heat) temperature at every node.
fn surface_field(
    p: &CfdParams,
    cad: &WireGeometry,
    result: &FluidResult,
    post: &Post,
    cht_out: Option<&cht::ChtOutput>,
) -> Result<WireSurfaceField, WorkerError> {
    let frame = result.frames.get(post.frame).ok_or_else(|| WorkerError::Internal("the flow solve wrote no frame".into()))?;
    let grid = &result.grid;
    let celsius = |c: usize| cht_out.and_then(|cht| cht.temperature_c.get(c).copied());
    let heat_cells: Vec<bool> = post.fluid.iter().zip(&post.conducting).map(|(f, s)| *f || *s).collect();

    let mut positions: Vec<[f64; 3]> = Vec::new();
    let mut tris: Vec<[u32; 3]> = Vec::new();
    let mut tri_face: Vec<u32> = Vec::new();
    let mut speed = Vec::new();
    let mut pressure = Vec::new();
    let mut temperature = Vec::new();

    // The CAD faces: the nearest fluid cell's flow, the solid's own temperature.
    for x in &cad.positions_m {
        let near = nearest_cell(grid, *x, |c| post.fluid.get(c).copied().unwrap_or(false));
        speed.push(near.and_then(|c| frame.velocity.get(c)).map_or(0.0, |v| speed_of(*v)));
        pressure.push(near.and_then(|c| frame.pressure.get(c)).map_or(0.0, |v| f64::from(*v)));
        if p.thermal {
            let home = nearest_cell(grid, *x, |c| post.conducting.get(c).copied().unwrap_or(false))
                .filter(|c| norm(sub(grid.centre(*c), *x)) <= grid.spacing)
                .or(near);
            temperature.push(home.and_then(celsius).unwrap_or(p.inlet_temp_c));
        }
        positions.push(*x);
    }
    tris.extend(cad.triangles.iter().copied());
    tri_face.extend(cad.tri_face.iter().copied());

    // The mid-plane slice: the flow axis by the box's longer side axis, at the middle of the
    // shorter one; across a bend, the inlet's axis by the outlet's.
    let axis = p.inlet.axis();
    let [t1, t2] = transverse(axis);
    let (wide, normal) = if p.outlet.axis() != axis {
        (p.outlet.axis(), 3 - axis - p.outlet.axis())
    } else if grid.cells[t2] > grid.cells[t1] {
        (t2, t1)
    } else {
        (t1, t2)
    };
    let at_normal = grid.origin[normal] + 0.5 * grid.cells[normal] as f64 * grid.spacing;
    let (na, nw) = (grid.cells[axis], grid.cells[wide]);
    let offset = positions.len() as u32;
    let slice_face = cad.faces.len() as u32;
    let mut alive = Vec::with_capacity(na * nw);
    for j in 0..nw {
        for i in 0..na {
            let mut x = [0.0; 3];
            x[axis] = grid.centre_along(axis, i);
            x[wide] = grid.centre_along(wide, j);
            x[normal] = at_normal;
            let st = stencil(grid, x);
            let flow = st.as_ref().and_then(|st| {
                let v = [0, 1, 2].map(|a| masked(st, &post.fluid, |c| frame.velocity.get(c).map(|v| f64::from(v[a]))));
                let pr = masked(st, &post.fluid, |c| frame.pressure.get(c).map(|v| f64::from(*v)))?;
                Some((norm(v.map(|x| x.unwrap_or(0.0))), pr))
            });
            let t = if p.thermal { st.as_ref().and_then(|st| masked(st, &heat_cells, celsius)) } else { None };
            alive.push(flow.is_some() || t.is_some());
            let (s, pr) = flow.unwrap_or((0.0, p.outlet_pressure));
            speed.push(s);
            pressure.push(pr);
            if p.thermal {
                temperature.push(t.unwrap_or(p.inlet_temp_c));
            }
            positions.push(x);
        }
    }
    let node = |i: usize, j: usize| offset + (i + na * j) as u32;
    for j in 0..nw.saturating_sub(1) {
        for i in 0..na.saturating_sub(1) {
            let quad = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)];
            if !quad.iter().any(|(a, b)| alive.get(a + na * b).copied().unwrap_or(false)) {
                continue;
            }
            tris.push([node(i, j), node(i + 1, j), node(i + 1, j + 1)]);
            tris.push([node(i, j), node(i + 1, j + 1), node(i, j + 1)]);
            tri_face.extend([slice_face; 2]);
        }
    }

    let mut face_names: Vec<String> = cad.faces.iter().map(|f| f.persistent_name.clone()).collect();
    face_names.push(SLICE_FACE.to_string());
    let as_f32 = |v: Vec<f64>| v.into_iter().map(|x| x as f32).collect::<Vec<f32>>();
    let mut fields = vec![
        scalar_field(FIELD_VELOCITY_MAG, "m/s", FieldLocation::Node, as_f32(speed)),
        scalar_field(FIELD_PRESSURE, "Pa", FieldLocation::Node, as_f32(pressure)),
    ];
    if p.thermal {
        fields.push(scalar_field(FIELD_TEMPERATURE, "C", FieldLocation::Node, as_f32(temperature)));
    }
    let label = if post.summary.steady_converged { "Steady flow".to_string() } else { format!("Flow at step {}", post.summary.steps_run) };
    Ok(WireSurfaceField {
        positions_m: positions.iter().map(|x| x.map(|v| v as f32)).collect(),
        tri_indices: tris,
        tri_face,
        face_names,
        element_edges: Vec::new(),
        frames: vec![SurfaceFrame {
            label,
            displacements_m: vec![[0.0; 3]; positions.len()],
            max_displacement_m: 0.0,
            fields,
            value: None,
            sample_index: None,
        }],
    })
}

/// The `FXVF` section-cut grid's vertices per axis: at most [`VOLUME_LONG_VERTICES`] along the
/// box's longest side and [`VOLUME_SHORT_VERTICES`] along the others, at one spacing (grown
/// until the grid has at most [`VOLUME_MAX_TETS`] tetrahedra), at least 2 per axis.
fn volume_vertices(plan: &Plan) -> [usize; 3] {
    let ext = [0, 1, 2].map(|a| (plan.max[a] - plan.min[a]).max(0.0));
    let longest = ext.iter().copied().fold(0.0, f64::max);
    if !(longest > 0.0 && longest.is_finite()) {
        return [2; 3];
    }
    let long_axis = (0..3).fold(0, |best, a| if ext[a] > ext[best] { a } else { best });
    let mut spacing = longest / (VOLUME_LONG_VERTICES - 1) as f64;
    let mut counts = [2; 3];
    for _ in 0..64 {
        counts = [0, 1, 2].map(|a| {
            let cap = if a == long_axis { VOLUME_LONG_VERTICES } else { VOLUME_SHORT_VERTICES };
            ((ext[a] / spacing).round() as usize + 1).clamp(2, cap)
        });
        let tets = 5 * counts.iter().map(|v| v - 1).product::<usize>();
        if tets <= VOLUME_MAX_TETS {
            break;
        }
        spacing *= 1.05;
    }
    counts
}

/// The five tetrahedra of a grid cube, as corner offsets `(i, j, k)` bit masks (bit 0 = +i,
/// bit 1 = +j, bit 2 = +k): a central tetrahedron and the four corners it cuts off. Cubes of
/// even and odd `i + j + k` use the two mirror splits, so neighbours share face diagonals.
const EVEN_TETS: [[usize; 4]; 5] = [[1, 2, 4, 7], [0, 1, 2, 4], [3, 1, 2, 7], [5, 1, 4, 7], [6, 2, 4, 7]];
const ODD_TETS: [[usize; 4]; 5] = [[0, 3, 5, 6], [1, 0, 3, 5], [2, 0, 3, 6], [4, 0, 5, 6], [7, 3, 5, 6]];

/// The `FXVF` v1 field for section cuts: a regular grid of tetrahedra over the box (internal
/// flow: only the cubes that reach into a fluid or conducting cell, with no unused vertices)
/// with the final frame's speed, velocity components (`velocity_x`, `velocity_y`, `velocity_z`,
/// zero inside solids), pressure and (with heat) temperature, sampled trilinearly from
/// the lattice (fluid cells for the flow, fluid and conducting cells for the heat), and zero
/// displacements.
fn volume_field(
    p: &CfdParams,
    plan: &Plan,
    result: &FluidResult,
    post: &Post,
    cht_out: Option<&cht::ChtOutput>,
) -> Result<WireVolumeField, WorkerError> {
    let frame = result.frames.get(post.frame).ok_or_else(|| WorkerError::Internal("the flow solve wrote no frame".into()))?;
    let grid = &result.grid;
    let celsius = |c: usize| cht_out.and_then(|cht| cht.temperature_c.get(c).copied());
    let heat_cells: Vec<bool> = post.fluid.iter().zip(&post.conducting).map(|(f, s)| *f || *s).collect();
    let is_fluid = |c: usize| post.fluid.get(c).copied().unwrap_or(false);

    let counts = volume_vertices(plan);
    let [nx, ny, nz] = counts;
    let vertex = |i: usize, j: usize, k: usize| i + nx * (j + ny * k);
    let mut positions = Vec::with_capacity(nx * ny * nz);
    let (mut speed, mut pressure, mut temperature) = (Vec::new(), Vec::new(), Vec::new());
    let mut velocity: [Vec<f32>; 3] = Default::default();
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                let ijk = [i, j, k];
                let x = [0, 1, 2].map(|a| plan.min[a] + (plan.max[a] - plan.min[a]) * ijk[a] as f64 / (counts[a] - 1) as f64);
                let st = stencil(grid, x);
                let flow = st.as_ref().and_then(|st| {
                    let v = [0, 1, 2].map(|a| masked(st, &post.fluid, |c| frame.velocity.get(c).map(|v| f64::from(v[a]))));
                    let pr = masked(st, &post.fluid, |c| frame.pressure.get(c).map(|v| f64::from(*v)))?;
                    Some((v.map(|x| x.unwrap_or(0.0)), pr))
                });
                // Inside a solid: no flow, and the nearest fluid cell's pressure.
                let (v, pr) = flow.unwrap_or_else(|| {
                    let near = nearest_cell(grid, x, is_fluid);
                    ([0.0; 3], near.and_then(|c| frame.pressure.get(c)).map_or(p.outlet_pressure, |v| f64::from(*v)))
                });
                speed.push(norm(v) as f32);
                for (component, value) in velocity.iter_mut().zip(v) {
                    component.push(value as f32);
                }
                pressure.push(pr as f32);
                if p.thermal {
                    let t = st.as_ref().and_then(|st| masked(st, &heat_cells, celsius));
                    temperature.push(t.unwrap_or(p.inlet_temp_c) as f32);
                }
                positions.push(x);
            }
        }
    }
    let at = |v: usize| positions.get(v).copied().unwrap_or([0.0; 3]);
    // Internal flow keeps only the cubes that reach into a cell the results describe (fluid,
    // and with heat a conducting wall), so a section cut shows the duct and not the empty box
    // round a bend; a wind tunnel keeps the whole box, its bodies included.
    let described = if p.thermal { &heat_cells } else { &post.fluid };
    let keep_cube = |i: usize, j: usize, k: usize| {
        p.mode == WireFlowMode::External || {
            let lo = [i, j, k].map(|v| v as f64);
            let range = |a: usize| {
                let x0 = plan.min[a] + (plan.max[a] - plan.min[a]) * lo[a] / (counts[a] - 1) as f64;
                let x1 = plan.min[a] + (plan.max[a] - plan.min[a]) * (lo[a] + 1.0) / (counts[a] - 1) as f64;
                let first = ((x0 - grid.origin[a]) / grid.spacing + 1e-9).floor().max(0.0) as usize;
                let end = ((x1 - grid.origin[a]) / grid.spacing - 1e-9).ceil().max(0.0) as usize;
                first.min(grid.cells[a])..end.min(grid.cells[a])
            };
            let (ri, rj, rk) = (range(0), range(1), range(2));
            rk.clone().any(|ck| rj.clone().any(|cj| ri.clone().any(|ci| described.get(grid.index([ci, cj, ck])).copied().unwrap_or(false))))
        }
    };
    let mut tets = Vec::with_capacity(5 * (nx - 1) * (ny - 1) * (nz - 1));
    for k in 0..nz - 1 {
        for j in 0..ny - 1 {
            for i in 0..nx - 1 {
                if !keep_cube(i, j, k) {
                    continue;
                }
                let corner = |m: usize| vertex(i + (m & 1), j + (m >> 1 & 1), k + (m >> 2 & 1));
                let split = if (i + j + k).is_multiple_of(2) { &EVEN_TETS } else { &ODD_TETS };
                for t in split {
                    let mut v = t.map(corner);
                    let [a, b, c, d] = v.map(at);
                    if dot(cross(sub(b, a), sub(c, a)), sub(d, a)) < 0.0 {
                        v.swap(1, 2);
                    }
                    tets.push(v.map(|x| x as u32));
                }
            }
        }
    }
    let [vx, vy, vz] = velocity;
    let mut fields = vec![
        WireVolumeScalar { name: FIELD_VELOCITY_MAG.into(), values: speed },
        WireVolumeScalar { name: FIELD_VELOCITY_X.into(), values: vx },
        WireVolumeScalar { name: FIELD_VELOCITY_Y.into(), values: vy },
        WireVolumeScalar { name: FIELD_VELOCITY_Z.into(), values: vz },
        WireVolumeScalar { name: FIELD_PRESSURE.into(), values: pressure },
    ];
    if p.thermal {
        fields.push(WireVolumeScalar { name: FIELD_TEMPERATURE.into(), values: temperature });
    }
    // Drop the vertices no kept tetrahedron uses and number the rest from zero, in grid order.
    let mut used = vec![false; positions.len()];
    for v in tets.iter().flatten() {
        if let Some(u) = used.get_mut(*v as usize) {
            *u = true;
        }
    }
    if used.iter().any(|u| !u) {
        let kept: Vec<usize> = (0..positions.len()).filter(|v| used.get(*v).copied().unwrap_or(false)).collect();
        let mut renumber = vec![0u32; positions.len()];
        for (new, old) in kept.iter().enumerate() {
            if let Some(r) = renumber.get_mut(*old) {
                *r = new as u32;
            }
        }
        for v in tets.iter_mut().flatten() {
            *v = renumber.get(*v as usize).copied().unwrap_or(0);
        }
        for f in &mut fields {
            f.values = kept.iter().map(|v| f.values.get(*v).copied().unwrap_or(0.0)).collect();
        }
        positions = kept.iter().map(|v| at(*v)).collect();
    }
    Ok(WireVolumeField {
        displacements_m: vec![[0.0; 3]; positions.len()],
        positions_m: positions.iter().map(|x| x.map(|v| v as f32)).collect(),
        tet_corners: tets,
        fields,
    })
}

/// The warning when a lattice of `cells` cells is over [`VOLUME_VTU_MAX_CELLS`] for `mesh.vtu`.
fn lattice_too_large_warning(cells: usize) -> Option<String> {
    (cells > VOLUME_VTU_MAX_CELLS).then(|| {
        format!(
            "The flow lattice has {cells} cells, above the {VOLUME_VTU_MAX_CELLS} of a volume export: too large for a volume .vtu; export uses the \
coarse section field (a larger cell size gives the full lattice)"
        )
    })
}

/// The volume export (`mesh.vtu`): the whole lattice at the summary's frame, one voxel per cell
/// ([`vtu::lattice_volume_vtu`]), solid cells with zero velocity and the outlet's reference
/// pressure (their lattice pressure is not a flow value). A lattice over
/// [`VOLUME_VTU_MAX_CELLS`] is left out with a warning.
fn volume_vtu(
    p: &CfdParams,
    result: &FluidResult,
    built: &Built,
    post: &Post,
    cht_out: Option<&cht::ChtOutput>,
    warnings: &mut Vec<String>,
) -> Result<Option<Vec<u8>>, WorkerError> {
    let grid = &result.grid;
    let n = grid.len();
    if let Some(w) = lattice_too_large_warning(n) {
        warnings.push(w);
        return Ok(None);
    }
    let frame = result.frames.get(post.frame).ok_or_else(|| WorkerError::Internal("the flow solve wrote no frame".into()))?;
    let solid: Vec<bool> = post.fluid.iter().map(|f| !f).collect();
    let reference = p.outlet_pressure as f32;
    let pressure: Vec<f32> = (0..n)
        .map(|c| if post.fluid.get(c).copied().unwrap_or(false) { frame.pressure.get(c).copied().unwrap_or(reference) } else { reference })
        .collect();
    let temperature = if p.thermal { cht_out.map(|c| c.temperature_c.as_slice()) } else { None };
    let doc = vtu::lattice_volume_vtu(&vtu::LatticeCells {
        origin: grid.origin,
        spacing: grid.spacing,
        cells: grid.cells,
        velocity_m_s: &frame.velocity,
        pressure_pa: &pressure,
        temperature_c: temperature,
        solid: &solid,
        body_id: &built.body_cell,
    })?;
    Ok(Some(doc))
}

// ---------------------------------------------------------------- Gate 15 oracles

/// Gate 15 (1): the duct, 100 × 20 × 20 mm along +X, its block taken as the air, on 1.25 mm
/// cells: fine enough (cell Reynolds number 8.2) for internal flow's preferred lattice speed
/// with BGK, so the centreline's peak stays below Mach 0.1. 2 mm cells need a lattice speed of
/// at least 0.035 and peak at Mach 0.115.
pub const DUCT_MM: [f64; 3] = [100.0, 20.0, 20.0];
pub const DUCT_VELOCITY: f64 = 0.1;
pub const DUCT_CELL_M: f64 = 0.00125;
/// Gate 15's step limits. The release `self-test` gives each gate room to reach its steady
/// stop (the duct settles near 9000 steps; the cube's restless wake, whose means wander by a few per
/// cent, met the rule before step 14,000 in one run, not by then in a second and at 24,750 in a
/// third); a debug build, where the unit tests run `self-test` unoptimized, keeps cheap limits, and its gates
/// check instead that the run reports it did not converge.
pub const DUCT_STEPS: u32 = if cfg!(debug_assertions) { 3000 } else { 15_000 };
/// Gate 15 (2): a 20 mm aluminium cube in a 2 m/s stream at 20 °C, generating 5 W.
pub const BLOCK_MM: f64 = 20.0;
pub const BLOCK_VELOCITY: f64 = 2.0;
pub const BLOCK_POWER_W: f64 = 5.0;
pub const BLOCK_INLET_C: f64 = 20.0;
pub const BLOCK_STEPS: u32 = if cfg!(debug_assertions) { 250 } else { 30_000 };

/// Air at 20 °C, flowing along +X at `velocity`.
fn air_flow(mode: WireFlowMode, velocity: f64, cell_size_m: f64, max_steps: u32, thermal: bool, power: f64) -> WireAnalysisType {
    WireAnalysisType::CfdFlow {
        mode,
        flow_axis: WireFlowAxis::PlusX,
        inlet_velocity_m_s: velocity,
        outlet_pressure_pa: 0.0,
        fluid_density_kg_m3: 1.204,
        fluid_viscosity_pa_s: 1.825e-5,
        fluid_conductivity_w_m_k: AIR_CONDUCTIVITY,
        fluid_specific_heat_j_kg_k: 1007.0,
        cell_size_m,
        max_steps,
        thermal_coupling: thermal,
        inlet_temp_c: BLOCK_INLET_C,
        solid_heat_power_w: power,
        turbulence: false,
        inlet_faces: Vec::new(),
        outlet_faces: Vec::new(),
        inlet_face_refs: Vec::new(),
        outlet_face_refs: Vec::new(),
    }
}

/// Gate 15 (1)'s job: internal flow through the duct's own volume.
pub fn duct_job() -> WireJob {
    let [lx, ly, lz] = DUCT_MM;
    let mut job =
        crate::oracles::job("oracle-cfd-duct", crate::build_box_geometry_mm(lx, ly, lz), crate::oracles::mesh(0.004), Vec::new(), Vec::new());
    job.analysis = air_flow(WireFlowMode::Internal, DUCT_VELOCITY, DUCT_CELL_M, DUCT_STEPS, false, 0.0);
    job
}

/// Aluminium with its thermal properties.
pub fn aluminium() -> WireMaterial {
    WireMaterial {
        name: "Aluminium".into(),
        young_pa: 69e9,
        poisson: 0.33,
        density_kg_m3: Some(2700.0),
        yield_pa: Some(95e6),
        conductivity_w_m_k: Some(200.0),
        thermal_expansion_1_k: None,
        reference_temp_c: None,
        hardening_modulus_pa: None,
        specific_heat_j_kg_k: Some(900.0),
    }
}

/// Gate 15 (2)'s job: external flow past the heated cube, with conjugate heat transfer.
pub fn heated_block_job() -> WireJob {
    let mut job = crate::oracles::job(
        "oracle-cfd-heated-block",
        crate::build_box_geometry_mm(BLOCK_MM, BLOCK_MM, BLOCK_MM),
        crate::oracles::mesh(0.004),
        Vec::new(),
        Vec::new(),
    );
    job.material = aluminium();
    job.analysis = air_flow(WireFlowMode::External, BLOCK_VELOCITY, 0.0, BLOCK_STEPS, true, BLOCK_POWER_W);
    job
}

/// Whether the `FXVF` field round-trips with every named field finite at every vertex, zero
/// displacements and positive tetrahedra, within the 22 × 18 × 18 grid's budget.
fn fxvf_has(out: &SolveOutput, names: &[&str]) -> OracleResult<bool> {
    let Some(field) = out.volume_field.as_ref() else { return Ok(false) };
    let bytes = field.to_bytes()?;
    let volume = WireVolumeField::from_bytes(&bytes)?;
    let nodes = volume.positions_m.len();
    let at = |v: u32| volume.positions_m.get(v as usize).map_or([0.0; 3], |x| x.map(f64::from));
    Ok(out.summary.volume_field_file.as_deref() == Some("volume_field.bin")
        && bytes.len() < 1 << 20
        && volume.tet_corners.len() <= VOLUME_MAX_TETS
        && volume.displacements_m.iter().all(|d| *d == [0.0; 3])
        && volume.tet_corners.iter().all(|t| {
            let [a, b, c, d] = t.map(at);
            dot(cross(sub(b, a), sub(c, a)), sub(d, a)) > 0.0
        })
        && names.iter().all(|name| volume.field(name).is_some_and(|f| f.values.len() == nodes && f.values.iter().all(|v| v.is_finite()))))
}

/// Whether the `FXSF` field round-trips and its frame has every named field.
fn fxsf_has(out: &SolveOutput, names: &[&str]) -> OracleResult<bool> {
    let surface = WireSurfaceField::from_bytes(&out.surface_field.to_bytes()?)?;
    let nodes = surface.positions_m.len();
    Ok(surface.frames.len() == 1
        && surface.face_names.last().is_some_and(|n| n == SLICE_FACE)
        && surface.frames.iter().all(|f| {
            f.displacements_m.len() == nodes
                && names
                    .iter()
                    .all(|name| f.fields.iter().any(|x| x.name == *name && x.values.len() == nodes && x.values.iter().all(|v| v.is_finite())))
        }))
}

/// Gate 15's convergence check. With the release limits the run reaches its steady stop before
/// the limit, with a steady convergence record of measured residuals and no "Not converged"
/// warning; a debug build's cheap limit comes first, so there the run must say so: the flag, a
/// step-limit record and the warning.
fn convergence_check(out: &SolveOutput, c: &WireCfdSummary, max_steps: u32) -> Check {
    let warned = out.summary.warnings.iter().any(|w| w.starts_with("Not converged"));
    let record = c.convergence.as_ref();
    let stop = record.map(|r| r.stop_reason);
    let measured = record.is_some_and(|r| !r.residuals.is_empty() && r.window_steps > 0);
    if cfg!(debug_assertions) {
        let honest = !c.steady_converged && warned && stop == Some(WireCfdStopReason::StepLimit) && c.steps_run == u64::from(max_steps);
        Check::new("debug step limit: reported as not converged (flag, record, warning)", f64::from(u8::from(honest)), 1.0, 0.0)
    } else {
        let steady = c.steady_converged && !warned && measured && stop == Some(WireCfdStopReason::Steady) && c.steps_run < u64::from(max_steps);
        Check::new("steady stop before the step limit (flag, record, no warning)", f64::from(u8::from(steady)), 1.0, 0.0)
    }
}

/// Shah's apparent Fanning friction for laminar flow developing from a uniform inlet in a
/// square duct (Shah 1978; Shah & London, *Laminar Flow Forced Convection in Ducts*, 1978):
/// `f_app Re = 3.44/√x⁺ + (fRe + K(∞)/(4x⁺) − 3.44/√x⁺)/(1 + C/x⁺²)` with `x⁺ = L/(D_h Re)`
/// and, for the square duct, `fRe = 14.227`, `K(∞) = 1.43`, `C = 2.9e-4`. It folds the
/// developing boundary layers' extra shear and the core's acceleration into one friction
/// factor; Shah gives it as within ±2.4 % of the numerical solutions it fits. The pressure
/// drop over `L` is `4 f_app (L/D_h) ½ρU²`.
fn square_duct_developing_pressure_drop(density: f64, viscosity: f64, velocity: f64, side: f64, length: f64) -> f64 {
    const FRE: f64 = 14.227;
    const K_INF: f64 = 1.43;
    const C: f64 = 2.9e-4;
    let re = density * velocity * side / viscosity;
    let x_plus = length / (side * re);
    let short = 3.44 / x_plus.sqrt();
    let f_app_re = short + (FRE + K_INF / (4.0 * x_plus) - short) / (1.0 + C / (x_plus * x_plus));
    4.0 * f_app_re / re * (length / side) * 0.5 * density * velocity * velocity
}

/// The relative band of the duct's pressure drop about [`square_duct_developing_pressure_drop`]
/// (0.02067 Pa for the gate's duct): Shah's own ±2.4 %; about 3 % for the lattice, whose
/// half-way bounce-back puts the walls within a small fraction of a cell of the faces (16
/// cells across, and Δp ∝ 1/D_h² at a fixed mean speed); and about 2 % for the uniform-velocity
/// inlet and fixed-pressure outlet planes, which the correlation does not model. The run gives
/// 0.021663 Pa (+4.8 %) on macOS arm64; the 3.2 % left over is far more than the platforms can
/// differ by, since the run stops on a 1e-3 steady tolerance and the floating-point sums of
/// Linux x86-64 and macOS arm64 differ by parts in 10¹².
const DUCT_DP_BAND: f64 = 0.08;

/// The duct's peak speed over the inlet speed, release build. The top is the fully developed
/// square-duct peak 2.096 U plus 3 % for the lattice: flow entering at a uniform speed
/// accelerates its core monotonically toward it. The run is at `x⁺ = L/(D_h Re) = 0.038`,
/// about two-fifths of the square duct's entrance length (`x⁺ ≈ 0.09` for 99 % of the developed
/// peak), and gives 1.939 U; no closed form for the developing peak is used, so the floor sits
/// 7 % below that measured value (the same allowance as the pressure drop's band, which the
/// same boundary layers set), at 1.80 U.
const DUCT_PEAK_BAND: (f64, f64) = (1.80, 2.096 * 1.03);

/// Gate 15 (1): the duct's pressure drop against Shah's developing-flow friction
/// ([`DUCT_DP_BAND`]), its peak speed against the developing square-duct profile
/// ([`DUCT_PEAK_BAND`]), the Reynolds number on the hydraulic diameter, its steady stop
/// ([`convergence_check`]), a flow free of compressibility warnings (Mach, density spread,
/// low-Mach envelope) and the streamlines and `FXSF` and `FXVF` round trips. A debug build stops
/// at its cheap step limit before the flow develops, so there only the loose plausibility
/// bands apply (a positive drop, 1.4–2.3 U).
pub fn cfd_duct_oracle() -> OracleResult<Vec<Check>> {
    let out = crate::SimBackend::solve(&crate::FieldCraftBackend, &duct_job(), &mut crate::no_progress())?;
    let c = out.summary.cfd.as_ref().ok_or("the CFD study wrote no CFD summary")?;
    let re = 1.204 * DUCT_VELOCITY * 0.02 / 1.825e-5;
    let fxsf = fxsf_has(&out, &[FIELD_VELOCITY_MAG, FIELD_PRESSURE])?;
    let fxvf = fxvf_has(&out, &[FIELD_VELOCITY_MAG, FIELD_VELOCITY_X, FIELD_VELOCITY_Y, FIELD_VELOCITY_Z, FIELD_PRESSURE])?;
    let compressible = out.summary.warnings.iter().filter(|w| ["Mach", "density varies", "envelope"].iter().any(|k| w.contains(k))).count();
    let peak = c.max_velocity_m_s / DUCT_VELOCITY;
    let mut checks = if cfg!(debug_assertions) {
        vec![
            Check::at_least("pressure drop inlet → outlet (Pa) > 0", c.pressure_drop_pa, 1e-6),
            Check::at_least("peak speed / U ≥ 1.4 (developing duct flow)", peak, 1.4),
            Check::at_most("peak speed / U ≤ 2.3 (fully developed 2.096)", peak, 2.3),
        ]
    } else {
        let [lx, side, _] = DUCT_MM.map(|mm| mm * 1e-3);
        let shah = square_duct_developing_pressure_drop(1.204, 1.825e-5, DUCT_VELOCITY, side, lx);
        vec![
            Check::new("pressure drop (Pa): Shah's developing square-duct friction ± 8 %", c.pressure_drop_pa, shah, DUCT_DP_BAND),
            Check::at_least("peak speed / U ≥ 1.80 (developing, x⁺ = 0.038)", peak, DUCT_PEAK_BAND.0),
            Check::at_most("peak speed / U ≤ 2.16 (fully developed 2.096 + 3 %)", peak, DUCT_PEAK_BAND.1),
        ]
    };
    checks.extend([
        Check::new("Reynolds number ρ U D_h / μ = 131.9", c.reynolds_number, re, 1e-9),
        convergence_check(&out, c, DUCT_STEPS),
        Check::at_most("compressibility warnings (Mach, density spread)", compressible as f64, 0.0),
        Check::at_least("streamlines traced", c.streamlines.len() as f64, 1.0),
        Check::new("FXSF v2 velocity_mag + pressure decode", f64::from(u8::from(fxsf)), 1.0, 0.0),
        Check::new("FXVF v1 velocity_mag + velocity_x/y/z + pressure decode", f64::from(u8::from(fxvf)), 1.0, 0.0),
    ]);
    Ok(checks)
}

/// The cube's drag coefficient band, release build: a guard against regressions, not a check of
/// accuracy (that is [`drag_accuracy_oracle`]). At the gate's Reynolds number, 2639, published
/// values for a sharp-edged cube face-on do not agree well enough for one:
///
/// - 0.83: the correlation of Hölzer and Sommerfeld (*Powder Technology* 184, 2008), which Khan
///   et al. (*Exp. Therm. Fluid Sci.* 93, 2018) found close to their measurements on a cube, 0.63
///   to 0.89 between Re 500 and 55 000.
/// - 1.05: Hoerner, *Fluid-Dynamic Drag*, for Re above about 10⁴. Simulations at Re 1000 give up to
///   0.98 (arXiv:2512.17534, table SI 5).
///
/// The band, 0.780 to 1.230, spans those two with 6 % to spare and an allowance for a narrower
/// tunnel than today's (Maskell's correction, 4 % of the cross-section filled). The grid does not
/// resolve the boundary layers at this speed either: it runs with the subgrid model.
const CUBE_DRAG_BAND: (f64, f64) = (0.83 * 0.94, 1.05 * (1.0 + 2.5 * 1.05 * 0.04) * 1.06);

/// The gate fluid's conductivity: air at 20 °C, W/(m·K).
const AIR_CONDUCTIVITY: f64 = 0.0257;

/// The ceiling on the heated cube's solid temperature rise: the same 5 W conducted away
/// through a still, unbounded fluid of the lattice's conductivity from a sphere inscribed in
/// the cube, `P / (2π L k_lat)`, plus `P / (k_s L)` for the aluminium's own spread. Flow only
/// carries heat away faster than still fluid conducts it (forced convection's Nusselt number
/// rises from its still-fluid value with the Péclet number), and the cube's surface encloses
/// the sphere's, so its still-fluid rise is lower still. The bound uses the raised
/// conductivity the run reports, because that is the fluid the lattice solved; with the
/// gate's ×31.48 it is 50.4 K, against a measured rise of 9.15 K.
fn cube_conduction_rise_ceiling(power: f64, side: f64, lattice_conductivity: f64, solid_conductivity: f64) -> f64 {
    power / (2.0 * std::f64::consts::PI * side * lattice_conductivity) + power / (solid_conductivity * side)
}

/// Gate 15 (2): the heated cube's drag coefficient inside a wide band that guards against
/// regressions ([`CUBE_DRAG_BAND`]); its steady stop on window means ([`convergence_check`]); its coupled
/// FVM CHT temperatures (solved on real air conductivity with `fluid_conductivity_factor == None`,
/// discrete global energy balance within 1%, zero numerical undershoot `coldest ≥ T_inlet − 1e-6`,
/// the cube as the hottest point, and a physically realistic forced-convection temperature rise
/// well below the real-air still-fluid conduction ceiling); a flow free of compressibility
/// warnings with a local Mach number below 0.15; and the streamlines and the `FXSF` and `FXVF`
/// round trips with temperature. A debug build stops at its cheap step limit, mid-way through the
/// wake's development, so there the drag keeps the loose 0.3–3 plausibility band.
pub fn cfd_heated_block_oracle() -> OracleResult<Vec<Check>> {
    let (out, cht_out) = solve_cfd_inner(&heated_block_job(), &mut crate::no_progress())?;
    let c = out.summary.cfd.as_ref().ok_or("the CFD study wrote no CFD summary")?;
    let cht = cht_out.as_ref().ok_or("the heated cube wrote no CHT output")?;
    let side = BLOCK_MM * 1e-3;
    let cd = c.drag_force_n / (0.5 * 1.204 * BLOCK_VELOCITY * BLOCK_VELOCITY * side * side);
    let solid = c.max_solid_temperature_c.ok_or("the heated cube has no solid temperature")?;
    let hottest = c.max_temperature_c.ok_or("the flow has no temperature")?;
    let coldest = c.min_temperature_c.ok_or("the flow has no temperature")?;
    let real_conductivity = c.fluid_conductivity_factor.is_none();
    let solid_k = aluminium().conductivity_w_m_k.ok_or("aluminium has no conductivity")?;
    let ceiling = cube_conduction_rise_ceiling(BLOCK_POWER_W, side, AIR_CONDUCTIVITY, solid_k);
    let fields = [FIELD_VELOCITY_MAG, FIELD_PRESSURE, FIELD_TEMPERATURE];
    let fxsf = fxsf_has(&out, &fields)?;
    let fxvf = fxvf_has(&out, &[FIELD_VELOCITY_MAG, FIELD_VELOCITY_X, FIELD_VELOCITY_Y, FIELD_VELOCITY_Z, FIELD_PRESSURE, FIELD_TEMPERATURE])?;
    let mach_warnings = out.summary.warnings.iter().filter(|w| w.contains("Mach")).count();
    // The tunnel runs its stream at the preferred lattice speed (Mach = u_lat √3).
    let local_mach = c.max_velocity_m_s / BLOCK_VELOCITY * LATTICE_SPEED * 3f64.sqrt();
    let solid_rise = solid - BLOCK_INLET_C;
    let mut checks = vec![Check::at_least("drag on the cube (N) > 0", c.drag_force_n, 1e-9), convergence_check(&out, c, BLOCK_STEPS)];
    if cfg!(debug_assertions) {
        checks.push(Check::at_least("drag coefficient ≥ 0.3 (a cube's is about 0.8 to 1.05)", cd, 0.3));
        checks.push(Check::at_most("drag coefficient ≤ 3", cd, 3.0));
    } else {
        checks.push(Check::at_least("regression guard, not an accuracy check: drag coefficient ≥ 0.780", cd, CUBE_DRAG_BAND.0));
        checks.push(Check::at_most("regression guard, not an accuracy check: drag coefficient ≤ 1.230", cd, CUBE_DRAG_BAND.1));
    }
    checks.extend([
        Check::at_least("solid temperature rise (K) ≥ 25 (real-air forced convection, 94 to 101 K)", solid_rise, 25.0),
        Check::at_most("solid temperature rise (K) ≤ 120 (well below still-air ceiling)", solid_rise, 120.0_f64.min(ceiling)),
        Check::at_least("peak solid − peak temperature (K) ≥ −1e-6 (the cube is the hottest)", solid - hottest, -1e-6),
        Check::at_least("lowest temperature (°C) ≥ T_inlet − 1e-6 (M-matrix zero undershoot)", coldest, BLOCK_INLET_C - 1e-6),
        Check::new("real fluid conductivity used (fluid_conductivity_factor is None)", f64::from(u8::from(real_conductivity)), 1.0, 0.0),
        Check::at_most("CHT energy balance |Q_out − Q_in| / Q_in < 1%", cht.energy_balance_err, 1e-2),
        Check::at_most("CHT linear solver relative residual < 1e-4", cht.residual, 1e-4),
        Check::at_most("MAC velocity projection max divergence < 1e-9", cht.max_div, 1e-9),
        Check::at_most("peak local Mach number < 0.15", local_mach, 0.15),
        Check::at_most("compressibility (Mach) warnings", mach_warnings as f64, 0.0),
        Check::at_least("streamlines traced", c.streamlines.len() as f64, 1.0),
        Check::new("FXSF v2 velocity_mag + pressure + temperature decode", f64::from(u8::from(fxsf)), 1.0, 0.0),
        Check::new("FXVF v1 velocity_mag + velocity_x/y/z + pressure + temperature decode", f64::from(u8::from(fxvf)), 1.0, 0.0),
    ]);
    Ok(checks)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;
    use crate::{FieldCraftBackend, SimBackend, build_box_geometry_mm, no_progress, translate_geometry};
    use fx_sim_wire::{WireBody, WireErrorCode, WireFace, WireShellSection};

    fn solve(job: &WireJob) -> Result<SolveOutput, WorkerError> {
        FieldCraftBackend.solve(job, &mut no_progress())
    }

    fn with_flow(mut job: WireJob, edit: impl FnOnce(&mut WireAnalysisType)) -> WireJob {
        edit(&mut job.analysis);
        job
    }

    fn set(analysis: &mut WireAnalysisType, f: impl FnOnce(&mut CfdParamsMut<'_>)) {
        if let WireAnalysisType::CfdFlow {
            inlet_velocity_m_s,
            fluid_density_kg_m3,
            fluid_viscosity_pa_s,
            fluid_conductivity_w_m_k,
            cell_size_m,
            max_steps,
            thermal_coupling,
            inlet_temp_c,
            solid_heat_power_w,
            flow_axis,
            ..
        } = analysis
        {
            f(&mut CfdParamsMut {
                velocity: inlet_velocity_m_s,
                density: fluid_density_kg_m3,
                viscosity: fluid_viscosity_pa_s,
                conductivity: fluid_conductivity_w_m_k,
                cell: cell_size_m,
                steps: max_steps,
                thermal: thermal_coupling,
                inlet_c: inlet_temp_c,
                power: solid_heat_power_w,
                axis: flow_axis,
            });
        } else {
            panic!("not a CFD study");
        }
    }

    struct CfdParamsMut<'a> {
        velocity: &'a mut f64,
        density: &'a mut f64,
        viscosity: &'a mut f64,
        conductivity: &'a mut f64,
        cell: &'a mut f64,
        steps: &'a mut u32,
        thermal: &'a mut bool,
        inlet_c: &'a mut f64,
        power: &'a mut f64,
        axis: &'a mut WireFlowAxis,
    }

    fn assert_invalid(job: &WireJob, needle: &str) {
        match solve(job) {
            Err(e) => {
                let w = e.to_wire();
                assert_eq!(w.code, WireErrorCode::InvalidInput, "{e}");
                assert!(e.to_string().contains(needle) || w.message.contains(needle), "{e} should mention {needle}");
            }
            Ok(_) => panic!("expected an input error mentioning {needle}"),
        }
    }

    #[test]
    fn hostile_flow_inputs_are_refused_without_solving() {
        type Edit = Box<dyn Fn(&mut CfdParamsMut<'_>)>;
        let cases: Vec<(&str, Edit)> = vec![
            ("inlet velocity", Box::new(|p| *p.velocity = 0.0)),
            ("inlet velocity", Box::new(|p| *p.velocity = 250.0)),
            ("inlet velocity", Box::new(|p| *p.velocity = f64::NAN)),
            ("density", Box::new(|p| *p.density = 0.0)),
            ("viscosity", Box::new(|p| *p.viscosity = -1.0)),
            ("step count", Box::new(|p| *p.steps = 10)),
            ("step count", Box::new(|p| *p.steps = 60_000)),
            ("cell size", Box::new(|p| *p.cell = -0.001)),
            ("cell size", Box::new(|p| *p.cell = f64::INFINITY)),
            (
                "conductivity",
                Box::new(|p| {
                    *p.thermal = true;
                    *p.conductivity = 0.0;
                }),
            ),
            (
                "inlet temperature",
                Box::new(|p| {
                    *p.thermal = true;
                    *p.inlet_c = -300.0;
                }),
            ),
            (
                "heat power",
                Box::new(|p| {
                    *p.thermal = true;
                    *p.power = -1.0;
                }),
            ),
        ];
        for (needle, edit) in cases {
            let job = with_flow(duct_job(), |a| set(a, |p| edit(p)));
            assert_invalid(&job, needle);
        }
    }

    #[test]
    fn a_shell_study_and_an_unheatable_part_are_refused() {
        let mut shell = duct_job();
        shell.shell = Some(WireShellSection { face_names: vec!["Z_MAX".into()], thickness_m: 0.001, offset: 0.0 });
        assert_invalid(&shell, "shell");
        // Steel without a conductivity cannot carry the 5 W.
        let mut block = heated_block_job();
        block.material = crate::steel();
        assert_invalid(&block, "specific heat");
    }

    #[test]
    fn too_fine_a_grid_is_refused() {
        let job = with_flow(heated_block_job(), |a| set(a, |p| *p.cell = 2e-4));
        assert_invalid(&job, "above the limit");
    }

    #[test]
    fn the_wind_tunnel_pads_whole_cells_around_the_body() {
        let p = CfdParams::of(&heated_block_job()).unwrap();
        let (plan, length) = plan_grid(&p, [0.0; 3], [0.02; 3], None).unwrap();
        assert!((length - 0.02).abs() < 1e-15);
        assert_eq!(plan.cells, [84, 60, 60]);
        let h = plan.spacing;
        for a in 0..3 {
            let n = (plan.max[a] - plan.min[a]) / h;
            assert!((n - plan.cells[a] as f64).abs() < 1e-6, "axis {a}: {n} cells");
            // The cube's faces sit on cell faces.
            let k = (0.0 - plan.min[a]) / h;
            assert!((k - k.round()).abs() < 1e-6, "axis {a}: {k}");
        }
        // 3 sizes upstream and downstream along +X, 2 on each side.
        assert!((plan.min[0] + 0.06).abs() < 1e-9 && (plan.max[0] - 0.08).abs() < 1e-9, "{plan:?}");
        assert!((plan.min[1] + 0.04).abs() < 1e-9 && (plan.max[1] - 0.06).abs() < 1e-9, "{plan:?}");
        // Flowing along −Y turns the tunnel with it.
        let mut q = p;
        q.axis = WireFlowAxis::MinusY;
        let (plan, _) = plan_grid(&q, [0.0; 3], [0.02; 3], None).unwrap();
        assert!((plan.max[1] - 0.08).abs() < 1e-9 && (plan.min[1] + 0.06).abs() < 1e-9, "{plan:?}");
        assert!((plan.min[0] + 0.04).abs() < 1e-9 && (plan.max[0] - 0.06).abs() < 1e-9, "{plan:?}");
    }

    #[test]
    fn a_fast_flow_gets_a_subgrid_model_without_artificial_heat_boost() {
        let p = CfdParams::of(&heated_block_job()).unwrap();
        let mut warnings = Vec::new();
        let h = 0.02 / 12.0;
        let l = choose_lattice(&p, h, &mut warnings).unwrap();
        assert!(l.les);
        assert!(l.speed <= MAX_LATTICE_SPEED && l.speed > 0.0);
        let nu = p.kinematic_viscosity();
        assert!(3.0 * nu * l.time_step / (h * h) >= TAU_MARGIN_TURBULENT);
        // Only the LES subgrid turbulence warning is emitted; real fluid conductivity is kept
        // untouched because CHT runs on the monolithic FVM solver instead of the LBM thermal lattice.
        assert_eq!(warnings.len(), 1, "{warnings:?}");
        assert!(warnings[0].contains("Smagorinsky"), "{warnings:?}");
        // The slow duct stays laminar with τ⁺ − ½ ≥ 0.006 and no warning.
        let p = CfdParams::of(&duct_job()).unwrap();
        let mut warnings = Vec::new();
        let l = choose_lattice(&p, DUCT_CELL_M, &mut warnings).unwrap();
        assert!(!l.les && warnings.is_empty());
        assert!(3.0 * p.kinematic_viscosity() * l.time_step / (DUCT_CELL_M * DUCT_CELL_M) >= TAU_MARGIN - 1e-12);
    }

    #[test]
    fn blocked_cells_merge_into_disjoint_boxes_that_cover_them() {
        let grid = Grid { origin: [0.0; 3], spacing: 1.0, cells: [7, 5, 4] };
        let blocked: Vec<bool> = (0..grid.len())
            .map(|c| {
                let [i, j, k] = grid.coords(c);
                (i + 2 * j + 3 * k) % 5 < 2 || (j == 0) || (i > 4 && k > 1)
            })
            .collect();
        let boxes = merge_blocks(&grid, &blocked);
        let mut covered = vec![0u32; grid.len()];
        for (lo, hi) in &boxes {
            for k in lo[2]..hi[2] {
                for j in lo[1]..hi[1] {
                    for i in lo[0]..hi[0] {
                        covered[grid.index([i, j, k])] += 1;
                    }
                }
            }
        }
        for c in 0..grid.len() {
            assert_eq!(covered[c], u32::from(blocked[c]), "cell {:?}", grid.coords(c));
        }
        assert!(boxes.len() < blocked.iter().filter(|b| **b).count());
    }

    #[test]
    fn a_flow_that_blew_up_is_refused_before_its_heat() {
        let good = [[0.1f32, 0.0, -0.2]; 3];
        for reason in [None, Some(StopReason::Steady), Some(StopReason::MaxTime)] {
            check_flow(reason, &good).unwrap();
            let e = check_flow(reason, &[good[0], [0.0, f32::NAN, 0.0]]).unwrap_err();
            assert!(e.to_string().contains("the flow diverged"), "{e}");
        }
        let e = check_flow(Some(StopReason::Diverged), &good).unwrap_err();
        assert!(e.to_string().contains("Give a smaller cell size"), "{e}");
    }

    #[test]
    fn a_box_obstacle_is_closed_and_faces_outward() {
        let s = cuboid_surface([0.0, 0.0, 0.0], [1.0, 2.0, 3.0]).unwrap();
        assert!((s.volume() - 6.0).abs() < 1e-12, "{}", s.volume());
    }

    #[test]
    fn the_trilinear_stencil_is_a_partition_of_unity() {
        let grid = Grid { origin: [0.0; 3], spacing: 0.5, cells: [4, 3, 2] };
        for p in [[0.1, 0.2, 0.3], [1.9, 1.4, 0.99], [1.0, 0.75, 0.5]] {
            let st = stencil(&grid, p).unwrap();
            let sum: f64 = st.iter().map(|(_, w)| w).sum();
            assert!((sum - 1.0).abs() < 1e-12);
            assert!(st.iter().all(|(c, w)| *c < grid.len() && *w >= 0.0));
        }
        assert!(stencil(&grid, [2.5, 0.0, 0.0]).is_none());
        // A linear field is reproduced between the centres.
        let field: Vec<[f32; 3]> = (0..grid.len()).map(|c| [grid.centre(c)[0] as f32, 0.0, 0.0]).collect();
        let v = velocity_at(&grid, &field, [1.1, 0.75, 0.5]).unwrap();
        assert!((v[0] - 1.1).abs() < 1e-6, "{v:?}");
    }

    /// A 40 mm square tube along X (20 × 20 outside, a 10 × 10 bore) built from four slabs.
    fn tube_job() -> WireJob {
        let slab = |id: &str, size: [f64; 3], at_mm: [f64; 3]| WireBody {
            id: id.into(),
            geometry: translate_geometry(build_box_geometry_mm(size[0], size[1], size[2]), at_mm.map(|v| v * 1e-3)),
            material: aluminium(),
            mesh: None,
            shell: None,
        };
        let mut job = duct_job();
        job.bodies = vec![
            slab("Bottom", [40.0, 20.0, 5.0], [0.0, 0.0, 0.0]),
            slab("Top", [40.0, 20.0, 5.0], [0.0, 0.0, 15.0]),
            slab("Left", [40.0, 5.0, 10.0], [0.0, 0.0, 5.0]),
            slab("Right", [40.0, 5.0, 10.0], [0.0, 15.0, 5.0]),
        ];
        set(&mut job.analysis, |p| {
            *p.cell = 0.0025;
            *p.steps = 200;
        });
        job
    }

    #[test]
    fn a_hollow_part_carries_the_flow_through_its_bore() {
        let out = solve(&tube_job()).unwrap();
        let c = out.summary.cfd.as_ref().unwrap();
        assert!(out.summary.warnings.iter().any(|w| w.contains("hollow")), "{:?}", out.summary.warnings);
        assert_eq!(c.mode, WireFlowMode::Internal);
        // 16 × 8 × 8 cells, the bore 4 × 4 of them across.
        assert_eq!(c.grid_dims, [16, 8, 8]);
        assert_eq!(c.fluid_cells, 16 * 4 * 4);
        // The bore's equivalent diameter, 2 √(A / π), for the Reynolds number.
        let d = 2.0 * (1e-4 / std::f64::consts::PI).sqrt();
        assert!((c.reynolds_number / (1.204 * 0.1 * d / 1.825e-5) - 1.0).abs() < 1e-9);
        assert!(c.pressure_drop_pa > 0.0, "{c:?}");
        assert!(c.max_velocity_m_s > 0.1 && c.max_velocity_m_s < 0.3, "{c:?}");
        assert!(c.drag_force_n > 0.0, "wall shear pulls the tube downstream: {c:?}");
        assert!(c.max_temperature_c.is_none());
    }

    /// The steady rule: the bore's flow settles long before a generous limit and stops there with
    /// a steady record (every residual under the tolerance, the walls' force among them) and no
    /// warning; a tiny limit stops it first, and the run says so (the flag, a step-limit record
    /// whose worst residual the warning names).
    #[test]
    fn a_steady_flow_stops_early_and_a_cut_short_one_says_it_did_not_converge() {
        let long = with_flow(tube_job(), |a| set(a, |p| *p.steps = 50_000));
        let out = solve(&long).unwrap();
        let c = out.summary.cfd.as_ref().unwrap();
        let r = c.convergence.as_ref().unwrap();
        assert!(c.steady_converged && r.stop_reason == WireCfdStopReason::Steady, "{c:?}");
        assert!(c.steps_run < 50_000 && c.steps_run >= 2 * r.window_steps, "{} steps, window {}", c.steps_run, r.window_steps);
        assert!(!r.averaged, "a laminar flow is judged on its instantaneous fields");
        let names: Vec<&str> = r.residuals.iter().map(|x| x.quantity.as_str()).collect();
        assert_eq!(names, ["velocity", "wall force"]);
        assert!(r.residuals.iter().all(|x| x.value < r.tolerance), "{r:?}");
        assert!(!out.summary.warnings.iter().any(|w| w.contains("Not converged")), "{:?}", out.summary.warnings);

        let cut_at = u32::try_from(3 * r.window_steps).unwrap();
        let short = with_flow(tube_job(), |a| set(a, |p| *p.steps = cut_at));
        let out = solve(&short).unwrap();
        let c = out.summary.cfd.as_ref().unwrap();
        let cut = c.convergence.as_ref().unwrap();
        assert!(!c.steady_converged && cut.stop_reason == WireCfdStopReason::StepLimit, "{c:?}");
        assert_eq!(c.steps_run, u64::from(cut_at));
        let worst = cut.largest_residual().unwrap();
        assert!(worst.value > cut.tolerance, "{cut:?}");
        let warning = out.summary.warnings.iter().find(|w| w.starts_with("Not converged")).unwrap();
        assert!(warning.contains(&format!("{}-step limit", c.steps_run)) && warning.contains(&worst.quantity), "{warning}");
        assert!(warning.contains("Raise the step limit"), "{warning}");
        // The compressibility filters of Gate 15 and the L-bend never match it.
        assert!(!["Mach", "density varies", "envelope"].iter().any(|k| warning.contains(k)), "{warning}");
    }

    /// The wind tunnel gives the same bits on one thread and on four.
    #[test]
    fn a_wind_tunnel_does_not_depend_on_its_threads() {
        let run = |threads: usize| {
            let mut job = heated_block_job();
            set(&mut job.analysis, |p| {
                *p.cell = 0.004;
                *p.steps = 60;
                *p.thermal = false;
            });
            job.limits.max_threads = Some(threads);
            let out = solve(&job).unwrap();
            let c = out.summary.cfd.unwrap();
            (c.drag_force_n.to_bits(), c.lift_force_n.to_bits(), out.surface_field.to_bytes().unwrap())
        };
        assert!(run(1) == run(4));
    }

    #[test]
    fn a_flow_along_minus_z_writes_its_fields_and_slice() {
        let mut job = heated_block_job();
        set(&mut job.analysis, |p| {
            *p.axis = WireFlowAxis::MinusZ;
            *p.cell = 0.004;
            *p.steps = 60;
        });
        job.export_volume_vtu = true;
        let out = solve(&job).unwrap();
        let c = out.summary.cfd.as_ref().unwrap();
        assert_eq!(c.grid_dims[2], 15 + 5 + 15);
        assert_lattice_vtu(out.volume_vtu.as_deref().unwrap(), c, true);
        let field = WireSurfaceField::from_bytes(&out.surface_field.to_bytes().unwrap()).unwrap();
        assert_eq!(field.face_names.last().map(String::as_str), Some(SLICE_FACE));
        let frame = field.frames.first().unwrap();
        for name in [FIELD_VELOCITY_MAG, FIELD_PRESSURE, FIELD_TEMPERATURE] {
            let f = frame.fields.iter().find(|f| f.name == name).unwrap();
            assert_eq!(f.values.len(), field.positions_m.len());
            assert!(f.values.iter().all(|v| v.is_finite()));
        }
        assert!(frame.displacements_m.iter().all(|d| *d == [0.0; 3]));
        // The section-cut volume: within its budget, every tetrahedron positive, and the fields
        // finite at every vertex.
        assert_eq!(out.summary.volume_field_file.as_deref(), Some("volume_field.bin"));
        let bytes = out.volume_field.as_ref().unwrap().to_bytes().unwrap();
        assert!(bytes.len() < 1 << 20, "{} bytes", bytes.len());
        let volume = WireVolumeField::from_bytes(&bytes).unwrap();
        assert!(volume.tet_corners.len() <= VOLUME_MAX_TETS);
        assert!(volume.displacements_m.iter().all(|d| *d == [0.0; 3]));
        for name in [FIELD_VELOCITY_MAG, FIELD_VELOCITY_X, FIELD_VELOCITY_Y, FIELD_VELOCITY_Z, FIELD_PRESSURE, FIELD_TEMPERATURE] {
            let f = volume.field(name).unwrap();
            assert_eq!(f.values.len(), volume.positions_m.len());
            assert!(f.values.iter().all(|v| v.is_finite()));
        }
        // The components make up the speed at every vertex (zero inside the block), and the
        // flow runs along −Z.
        let component = |name: &str| &volume.field(name).unwrap().values;
        let (speed, vx, vy, vz) =
            (component(FIELD_VELOCITY_MAG), component(FIELD_VELOCITY_X), component(FIELD_VELOCITY_Y), component(FIELD_VELOCITY_Z));
        for (((s, x), y), z) in speed.iter().zip(vx).zip(vy).zip(vz) {
            let from_components = (x * x + y * y + z * z).sqrt();
            assert!((from_components - s).abs() <= 1e-5 * (1.0 + s), "|({x}, {y}, {z})| = {from_components} against {s}");
            if *s == 0.0 {
                assert_eq!([*x, *y, *z], [0.0; 3]);
            }
        }
        assert!(speed.contains(&0.0), "some vertices lie inside the block");
        assert!(vz.iter().sum::<f32>() < 0.0, "the flow runs along −Z");
        let at = |v: u32| volume.positions_m[v as usize].map(f64::from);
        let mut total = 0.0;
        for t in &volume.tet_corners {
            let [a, b, c, d] = t.map(at);
            let six_v = dot(cross(sub(b, a), sub(c, a)), sub(d, a));
            assert!(six_v > 0.0, "{t:?}");
            total += six_v / 6.0;
        }
        let g = &c.grid_dims;
        let box_volume = g[0] as f64 * g[1] as f64 * g[2] as f64 * c.cell_size_m.powi(3);
        assert!((total / box_volume - 1.0).abs() < 1e-4, "{total} of {box_volume}");
        for line in &c.streamlines {
            assert!(line.points_m.len() >= 2 && line.points_m.len() <= STREAMLINE_POINTS);
            assert_eq!(line.points_m.len(), line.speed_m_s.len());
            // The seeds sit one cell inside the +Z inlet and the lines run downstream (−Z).
            let first = line.points_m.first().unwrap();
            let last = line.points_m.last().unwrap();
            assert!(last[2] < first[2], "{line:?}");
        }
        assert!(c.streamlines.len() <= SEEDS_PER_SIDE * SEEDS_PER_SIDE);
    }
    /// The CFD `mesh.vtu` (appended raw binary, decoded by [`vtu::appended::read`], which also
    /// checks that every array sits at the offset its XML names): one `VTK_VOXEL` per lattice cell
    /// in lattice order on the shared corner points, its corners in VTK's x-fastest order, the
    /// speed the velocity's magnitude, solid cells (the block's, every one inside body 0) still
    /// with zero velocity, and the fluid cells those of the summary.
    fn assert_lattice_vtu(bytes: &[u8], c: &WireCfdSummary, thermal: bool) {
        let [nx, ny, nz] = c.grid_dims;
        let (cells, points) = (nx * ny * nz, (nx + 1) * (ny + 1) * (nz + 1));
        let doc = vtu::appended::read(bytes);
        assert_eq!((doc.points, doc.cells), (points, cells));
        assert!(doc.xml.starts_with("<?xml version=\"1.0\"?>\n<VTKFile type=\"UnstructuredGrid\""));
        assert!(doc.xml.contains("<CellData Vectors=\"Velocity_m_s\" Scalars=\"Speed_m_s\">"));
        assert_eq!(doc.get("Points").ty, "Float32", "a lattice near the origin writes single-precision points");
        let floats = |name: &str| -> Vec<f64> { doc.get(name).values.clone() };
        let ints = |name: &str| -> Vec<i64> { doc.get(name).values.iter().map(|v| *v as i64).collect() };
        let (velocity, speed, pressure) = (floats("Velocity_m_s"), floats("Speed_m_s"), floats("Pressure_Pa"));
        let (solid, body, conn, offsets, types) = (ints("solid"), ints("body_id"), ints("connectivity"), ints("offsets"), ints("types"));
        let xyz = floats("Points");
        assert_eq!((velocity.len(), speed.len(), pressure.len(), solid.len(), body.len()), (3 * cells, cells, cells, cells, cells));
        assert_eq!((xyz.len(), conn.len(), offsets.len(), types.len()), (3 * points, 8 * cells, cells, cells));
        assert!(types.iter().all(|t| *t == i64::from(vtu::VTK_VOXEL)));
        assert!(offsets.iter().enumerate().all(|(k, o)| *o == 8 * (k as i64 + 1)));
        assert_eq!(doc.arrays.contains_key("Temperature_C"), thermal);
        if thermal {
            let t = floats("Temperature_C");
            assert!(t.len() == cells && t.iter().all(|t| t.is_finite()));
            assert!(t.iter().copied().fold(f64::NEG_INFINITY, f64::max) > BLOCK_INLET_C, "the heated block is warmer than the inlet");
        }
        let h = c.cell_size_m;
        let point = |p: i64| -> [f64; 3] { std::array::from_fn(|a| xyz[3 * p as usize + a]) };
        let origin = point(conn[0]);
        for cell in 0..cells {
            let corners: Vec<[f64; 3]> = conn[8 * cell..8 * cell + 8].iter().map(|p| point(*p)).collect();
            // Lattice order: cell (i, j, k) at index i + nx (j + ny k), its lowest corner first.
            let ijk = [cell % nx, cell / nx % ny, cell / (nx * ny)];
            for a in 0..3 {
                assert!((corners[0][a] - origin[a] - ijk[a] as f64 * h).abs() < 1e-4 * h, "cell {cell} {ijk:?}");
            }
            // VTK_VOXEL: corner m is the lowest corner moved by bit 0 along x, 1 along y, 2 along z.
            for (m, q) in corners.iter().enumerate() {
                for a in 0..3 {
                    let step = if m >> a & 1 == 1 { h } else { 0.0 };
                    assert!((q[a] - corners[0][a] - step).abs() < 1e-4 * h, "cell {cell} corner {m}: {q:?} from {:?}", corners[0]);
                }
            }
        }
        // The shared corner points are distinct, so neighbours share faces and there are no cracks.
        let mut seen = std::collections::HashSet::new();
        for p in 0..points as i64 {
            assert!(seen.insert(point(p).map(|v| (v / h).round() as i64)), "point {p} repeats");
        }
        let mut solids = 0;
        for cell in 0..cells {
            let v = &velocity[3 * cell..3 * cell + 3];
            let magnitude = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            assert!((magnitude - speed[cell]).abs() <= 1e-6 * (1.0 + speed[cell]), "cell {cell}: |{v:?}| against {}", speed[cell]);
            assert!(pressure[cell].is_finite());
            match solid[cell] {
                1 => {
                    solids += 1;
                    assert_eq!((v, speed[cell]), (&[0.0; 3][..], 0.0), "solid cell {cell}");
                    assert_eq!(body[cell], 0, "a wind tunnel's solid cells are the block's");
                }
                0 => assert_eq!(body[cell], -1, "the air is in no body"),
                other => panic!("solid = {other}"),
            }
        }
        assert_eq!(cells - solids, c.fluid_cells);
        assert!(solids > 0 && velocity.chunks(3).map(|v| v[2]).sum::<f64>() < 0.0, "the block is solid and the flow runs along −Z");
    }

    #[test]
    fn only_a_lattice_over_the_cap_skips_its_volume_export() {
        assert!(lattice_too_large_warning(VOLUME_VTU_MAX_CELLS).is_none());
        assert!(lattice_too_large_warning(AUTO_MAX_CELLS).is_none(), "an automatic grid always exports");
        let w = lattice_too_large_warning(VOLUME_VTU_MAX_CELLS + 1).unwrap();
        assert!(w.contains("1000001 cells") && w.contains("too large for a volume .vtu; export uses the coarse section field"), "{w}");
    }

    #[test]
    fn the_volume_grid_keeps_to_its_budget_and_splits_cubes_without_cracks() {
        // Gate 15's wind tunnel: 22 vertices along, the same spacing across. A cube would need
        // 22 × 18 × 18 (30 345 tetrahedra), so its spacing grows to 18³. A thin plate keeps 2.
        for (max, expected) in [([0.08, 0.048, 0.048], [22, 14, 14]), ([1.0, 1.0, 1.0], [18, 18, 18]), ([0.002, 0.1, 0.05], [2, 22, 12])] {
            let plan = Plan { min: [0.0; 3], max, spacing: 0.001, cells: [1, 1, 1] };
            let v = volume_vertices(&plan);
            assert_eq!(v, expected);
            assert!(5 * v.iter().map(|n| n - 1).product::<usize>() <= VOLUME_MAX_TETS, "{v:?}");
        }
        // Each split's five tetrahedra fill the unit cube (one third + four sixths).
        let corner = |m: usize| [(m & 1) as f64, (m >> 1 & 1) as f64, (m >> 2 & 1) as f64];
        for split in [EVEN_TETS, ODD_TETS] {
            let vol: f64 = split
                .iter()
                .map(|t| {
                    let [a, b, c, d] = t.map(corner);
                    dot(cross(sub(b, a), sub(c, a)), sub(d, a)).abs() / 6.0
                })
                .sum();
            assert!((vol - 1.0).abs() < 1e-12, "{vol}");
        }
        // Neighbouring cubes of opposite parity cut their shared face along the same diagonal:
        // the even cube's +X face (corners 1, 3, 5, 7) is the odd cube's −X face (0, 2, 4, 6).
        let diagonal = |split: &[[usize; 4]; 5], face: [usize; 4]| {
            split
                .iter()
                .filter_map(|t| {
                    let on: Vec<usize> = t.iter().copied().filter(|m| face.contains(m)).collect();
                    (on.len() == 3).then_some(on)
                })
                .flat_map(|tri| {
                    let pairs: Vec<[usize; 2]> = vec![[tri[0], tri[1]], [tri[0], tri[2]], [tri[1], tri[2]]];
                    pairs.into_iter().filter(|[a, b]| (a ^ b).count_ones() == 2).map(|[a, b]| [a.min(b), a.max(b)])
                })
                .collect::<std::collections::BTreeSet<_>>()
        };
        let even = diagonal(&EVEN_TETS, [1, 3, 5, 7]).into_iter().map(|[a, b]| [a - 1, b - 1]).collect::<std::collections::BTreeSet<_>>();
        let odd = diagonal(&ODD_TETS, [0, 2, 4, 6]);
        assert_eq!(even.len(), 1);
        assert_eq!(even, odd);
    }

    /// An L-bend from two blocks: a leg 40 × 10 × 10 mm along X and a riser 10 × 30 × 10 mm up
    /// Y from its far end; the air enters the leg's X_MIN end and leaves the riser's Y_MAX end.
    /// 1 mm cells (cell Reynolds number 6.6) run at internal flow's preferred lattice speed.
    fn l_bend_job() -> WireJob {
        let block = |id: &str, size: [f64; 3], at_mm: [f64; 3]| WireBody {
            id: id.into(),
            geometry: translate_geometry(build_box_geometry_mm(size[0], size[1], size[2]), at_mm.map(|v| v * 1e-3)),
            material: aluminium(),
            mesh: None,
            shell: None,
        };
        let mut job = duct_job();
        job.bodies = vec![block("Leg", [40.0, 10.0, 10.0], [0.0; 3]), block("Riser", [10.0, 30.0, 10.0], [30.0, 10.0, 0.0])];
        if let WireAnalysisType::CfdFlow { inlet_faces, outlet_faces, cell_size_m, max_steps, .. } = &mut job.analysis {
            *inlet_faces = vec!["Leg::X_MIN".into()];
            *outlet_faces = vec!["Riser::Y_MAX".into()];
            *cell_size_m = 0.001;
            *max_steps = 3000;
        }
        job
    }

    #[test]
    fn named_ports_turn_the_flow_round_an_l_bend() {
        let job = l_bend_job();
        let asm = Assembly::new(&job);
        let mut p = CfdParams::of(&job).unwrap();
        let mut warnings = Vec::new();
        let d = ports(&job, &asm, &mut p, [[0.0; 3], [0.04, 0.04, 0.01]], &mut warnings).unwrap();
        assert_eq!((p.inlet, p.outlet), (BoxFace::XMin, BoxFace::YMax));
        assert_eq!(p.inlet_dir(), [1.0, 0.0, 0.0]);
        assert_eq!(d.masks.iter().map(|m| (m.what, m.face)).collect::<Vec<_>>(), [("inlet", BoxFace::XMin), ("outlet", BoxFace::YMax)]);
        let d = d.inlet_diameter.unwrap();
        assert!((d - 2.0 * (1e-4 / std::f64::consts::PI).sqrt()).abs() < 1e-12, "{d}");
        assert!(warnings.is_empty(), "{warnings:?}");

        let out = solve(&job).unwrap();
        let c = out.summary.cfd.as_ref().unwrap();
        assert!(out.summary.warnings.iter().any(|w| w.contains("solid volume is taken as the fluid")), "{:?}", out.summary.warnings);
        assert_eq!(c.grid_dims, [40, 40, 10]);
        assert_eq!(c.fluid_cells, 40 * 10 * 10 + 10 * 30 * 10);
        assert!(c.pressure_drop_pa > 0.0, "{c:?}");
        assert!(c.max_velocity_m_s > 0.1 && c.max_velocity_m_s < 0.4, "{c:?}");
        // The bend's centreline and inner corner run at about 2× the inlet speed, still below
        // FieldCraft's Mach 0.1 and 1 % density warnings at internal flow's lattice speed.
        let compressible = ["Mach", "density varies", "envelope"];
        assert!(!out.summary.warnings.iter().any(|w| compressible.iter().any(|k| w.contains(k))), "{:?}", out.summary.warnings);
        // 3000 steps are under half of what the bend needs to settle (about 7000): the run says
        // it did not converge rather than passing its snapshot off as steady.
        assert!(!c.steady_converged, "{c:?}");
        assert_eq!(c.convergence.as_ref().map(|r| r.stop_reason), Some(WireCfdStopReason::StepLimit));
        assert!(out.summary.warnings.iter().any(|w| w.starts_with("Not converged")), "{:?}", out.summary.warnings);
        // The flow turns: the lines start in the leg and end up the riser.
        assert!(!c.streamlines.is_empty());
        for line in &c.streamlines {
            let first = line.points_m.first().unwrap();
            assert!(first[0] < 0.01 && first[1] < 0.01, "{line:?}");
        }
        assert!(c.streamlines.iter().any(|l| l.points_m.last().is_some_and(|x| x[1] > 0.02)), "{:?}", c.streamlines);
        // The slice spans the bend (X by Y).
        let field = WireSurfaceField::from_bytes(&out.surface_field.to_bytes().unwrap()).unwrap();
        assert_eq!(field.face_names.last().map(String::as_str), Some(SLICE_FACE));

        // The section-cut volume keeps the duct and drops the empty corner its box leaves
        // beside the bend (x < 30 mm, y > 10 mm), with every vertex used.
        let volume = WireVolumeField::from_bytes(&out.volume_field.as_ref().unwrap().to_bytes().unwrap()).unwrap();
        let nodes = volume.positions_m.len();
        assert!(nodes > 0 && !volume.tet_corners.is_empty());
        assert_eq!(volume.displacements_m.len(), nodes);
        for name in [FIELD_VELOCITY_MAG, FIELD_PRESSURE] {
            let f = volume.field(name).unwrap();
            assert_eq!(f.values.len(), nodes);
            assert!(f.values.iter().all(|v| v.is_finite()));
        }
        let mut used = vec![false; nodes];
        for v in volume.tet_corners.iter().flatten() {
            used[*v as usize] = true;
        }
        assert!(used.iter().all(|u| *u), "{} of {nodes} vertices unused", used.iter().filter(|u| !**u).count());
        let plan = Plan { min: [0.0; 3], max: [0.04, 0.04, 0.01], spacing: c.cell_size_m, cells: c.grid_dims };
        let counts = volume_vertices(&plan);
        let cube = [0, 1, 2].map(|a| (plan.max[a] - plan.min[a]) / (counts[a] - 1) as f64);
        assert!(volume.tet_corners.len() < 5 * counts.iter().map(|n| n - 1).product::<usize>(), "{counts:?}");
        // A cube that reaches into the duct is kept whole so the cut meets the wall; none lies
        // wholly in the dead corner, so no centroid sits more than one cube inside it.
        let at = |v: u32| volume.positions_m[v as usize].map(f64::from);
        let mut total = 0.0;
        for t in &volume.tet_corners {
            let [a, b, cc, d] = t.map(at);
            let six_v = dot(cross(sub(b, a), sub(cc, a)), sub(d, a));
            assert!(six_v > 0.0, "{t:?}");
            total += six_v / 6.0;
            let centroid = [0, 1].map(|k| (a[k] + b[k] + cc[k] + d[k]) / 4.0);
            assert!(!(centroid[0] < 0.03 - cube[0] && centroid[1] > 0.01 + cube[1]), "a tetrahedron in the dead corner at {centroid:?}");
        }
        // The kept cubes cover the duct's 7 cm³ and leave out most of the corner's 9 cm³.
        let (duct, corner) = (7e-6, 9e-6);
        assert!(total >= duct * (1.0 - 1e-6) && total < duct + 0.5 * corner, "{total}");
    }

    #[test]
    fn an_automatic_duct_grid_keeps_tau_clear_of_a_half_round_a_bend() {
        // The bend at 0.2 m/s: ten cells across its duct would give a cell Reynolds number of
        // 15, too close to ½ at internal flow's lattice speed.
        let mut job = l_bend_job();
        if let WireAnalysisType::CfdFlow { cell_size_m, inlet_velocity_m_s, .. } = &mut job.analysis {
            *cell_size_m = 0.0;
            *inlet_velocity_m_s = 0.2;
        }
        let asm = Assembly::new(&job);
        let mut p = CfdParams::of(&job).unwrap();
        let mut warnings = Vec::new();
        let bounds = [[0.0; 3], [0.04, 0.04, 0.01]];
        let d = ports(&job, &asm, &mut p, bounds, &mut warnings).unwrap();
        let d = d.inlet_diameter;
        let (plan, _) = plan_grid(&p, bounds[0], bounds[1], d).unwrap();
        let nu = p.kinematic_viscosity();
        let cell_re = p.velocity * plan.spacing / nu;
        assert!(plan.spacing < d.unwrap() / INTERNAL_CELLS_ACROSS, "{plan:?}");
        assert!(cell_re <= INTERNAL_AUTO_CELL_RE * (1.0 + 1e-9), "{cell_re}");
        assert!(plan.total() <= AUTO_MAX_CELLS, "{plan:?}");
        let l = choose_lattice(&p, plan.spacing, &mut warnings).unwrap();
        let tau_excess = 3.0 * nu * l.time_step / (plan.spacing * plan.spacing);
        assert!(tau_excess >= INTERNAL_AUTO_TAU_EXCESS - 1e-12, "{tau_excess}");
        assert!((l.speed - INTERNAL_LATTICE_SPEED).abs() < 1e-12, "{l:?}");
        assert!(!l.les && !l.regularized && warnings.is_empty(), "{l:?} {warnings:?}");

        // A chosen cell too coarse for the preferred speed slows only to τ − ½ = 0.008 (BGK's
        // threshold); one that leaves τ − ½ at the floor gets the regularized collision, still
        // laminar.
        let l = choose_lattice(&p, 0.001, &mut warnings).unwrap();
        let tau_excess = 3.0 * nu * l.time_step / (0.001 * 0.001);
        assert!(l.speed > INTERNAL_LATTICE_SPEED && (tau_excess - TAU_REGULARIZED).abs() < 1e-6 && !l.regularized, "{tau_excess} {l:?}");
        let l = choose_lattice(&p, 0.0015, &mut warnings).unwrap();
        let tau_excess = 3.0 * nu * l.time_step / (0.0015 * 0.0015);
        assert!(tau_excess < TAU_REGULARIZED && l.regularized && !l.les, "{tau_excess} {l:?}");
        // The duct gate's cells run at the preferred speed with BGK; the wind tunnel keeps its own.
        let duct = CfdParams::of(&duct_job()).unwrap();
        let l = choose_lattice(&duct, DUCT_CELL_M, &mut warnings).unwrap();
        assert!(!l.regularized && (l.speed - INTERNAL_LATTICE_SPEED).abs() < 1e-12, "{l:?}");
        assert!(warnings.is_empty(), "{warnings:?}");
    }

    #[test]
    fn bad_port_names_are_refused() {
        let mut unknown = l_bend_job();
        if let WireAnalysisType::CfdFlow { inlet_faces, .. } = &mut unknown.analysis {
            *inlet_faces = vec!["Leg::NOPE".into()];
        }
        match solve(&unknown) {
            Err(e @ WorkerError::UnknownFace { .. }) => assert!(e.to_string().contains("Leg::NOPE"), "{e}"),
            Err(e) => panic!("expected an unknown face, got {e}"),
            Ok(_) => panic!("expected an unknown face"),
        }
        let mut same = l_bend_job();
        if let WireAnalysisType::CfdFlow { outlet_faces, .. } = &mut same.analysis {
            // The riser's inner side faces −X, as the inlet does.
            *outlet_faces = vec!["Riser::X_MIN".into()];
        }
        assert_invalid(&same, "both open on the box face");
        // A single-body study may name its own faces plainly.
        let mut duct = duct_job();
        if let WireAnalysisType::CfdFlow { inlet_faces, outlet_faces, .. } = &mut duct.analysis {
            *inlet_faces = vec!["X_MAX".into()];
            *outlet_faces = vec!["X_MIN".into()];
        }
        let asm = Assembly::new(&duct);
        let mut p = CfdParams::of(&duct).unwrap();
        let mut warnings = Vec::new();
        ports(&duct, &asm, &mut p, [[0.0; 3], [0.1, 0.02, 0.02]], &mut warnings).unwrap();
        assert_eq!((p.inlet, p.outlet, p.inlet_dir()), (BoxFace::XMax, BoxFace::XMin, [-1.0, 0.0, 0.0]));
        // A wind tunnel ignores them, with a warning.
        let mut external = heated_block_job();
        if let WireAnalysisType::CfdFlow { inlet_faces, .. } = &mut external.analysis {
            *inlet_faces = vec!["X_MAX".into()];
        }
        let asm = Assembly::new(&external);
        let mut p = CfdParams::of(&external).unwrap();
        let mut warnings = Vec::new();
        let named = ports(&external, &asm, &mut p, [[0.0; 3], [0.02; 3]], &mut warnings).unwrap();
        assert!(named.inlet_diameter.is_none() && named.masks.is_empty());
        assert_eq!(p.inlet, BoxFace::XMin);
        assert_eq!(warnings.len(), 1);
    }

    /// A 40 × 10 × 10 mm block (a straight passage along X) as body `id`, its corner at `at_mm`.
    fn passage(id: &str, at_mm: [f64; 3]) -> WireBody {
        WireBody {
            id: id.into(),
            geometry: translate_geometry(build_box_geometry_mm(40.0, 10.0, 10.0), at_mm.map(|v| v * 1e-3)),
            material: aluminium(),
            mesh: None,
            shell: None,
        }
    }

    fn set_ports(job: &mut WireJob, inlet: Vec<WireFaceRef>, outlet: Vec<WireFaceRef>) {
        if let WireAnalysisType::CfdFlow { inlet_face_refs, outlet_face_refs, .. } = &mut job.analysis {
            (*inlet_face_refs, *outlet_face_refs) = (inlet, outlet);
        }
    }

    fn face(body: u32, name: &str) -> WireFaceRef {
        WireFaceRef { body, face: name.into() }
    }

    /// Audit C2: two copies of one block, the second turned 180° about Z, share the local face
    /// names. A port picked on the second copy keeps its body: its `X_MIN` looks out of the
    /// box's +X side, where the first copy's `X_MIN` looks out of −X.
    #[test]
    fn body_qualified_ports_keep_their_body() {
        let mut turned = passage("Turned", [0.0; 3]);
        // (x, y, z) → (40 mm − x, 30 mm − y, z): a half turn about Z, beside the first copy.
        for v in &mut turned.geometry.positions_m {
            *v = [0.04 - v[0], 0.03 - v[1], v[2]];
        }
        let mut job = duct_job();
        job.bodies = vec![passage("Upright", [0.0; 3]), turned];
        let bounds = [[0.0; 3], [0.04, 0.03, 0.01]];
        let sides = |job: &WireJob| {
            let asm = Assembly::new(job);
            let mut p = CfdParams::of(job).unwrap();
            ports(job, &asm, &mut p, bounds, &mut Vec::new()).map(|_| (p.inlet, p.outlet))
        };
        set_ports(&mut job, vec![face(1, "X_MIN")], vec![face(1, "X_MAX")]);
        assert_eq!(sides(&job).unwrap(), (BoxFace::XMax, BoxFace::XMin));
        set_ports(&mut job, vec![face(0, "X_MIN")], vec![face(0, "X_MAX")]);
        assert_eq!(sides(&job).unwrap(), (BoxFace::XMin, BoxFace::XMax));
        // The refs replace the plain names, which resolve on body 0.
        if let WireAnalysisType::CfdFlow { inlet_faces, outlet_faces, .. } = &mut job.analysis {
            (*inlet_faces, *outlet_faces) = (vec!["X_MIN".into()], vec!["X_MAX".into()]);
        }
        set_ports(&mut job, Vec::new(), Vec::new());
        assert_eq!(sides(&job).unwrap(), (BoxFace::XMin, BoxFace::XMax));
        set_ports(&mut job, vec![face(1, "X_MIN")], vec![face(1, "X_MAX")]);
        assert_eq!(sides(&job).unwrap(), (BoxFace::XMax, BoxFace::XMin));
        // A ref to a missing face or body names it.
        for bad in [face(1, "NOPE"), face(5, "X_MIN")] {
            set_ports(&mut job, vec![bad], Vec::new());
            match sides(&job) {
                Err(WorkerError::UnknownFace { owner, .. }) => assert_eq!(owner, "CFD inlet"),
                other => panic!("expected an unknown face, got {other:?}"),
            }
        }
    }

    /// Audit B6: two parallel passages open on the same X_MIN end plane; the inlet names only
    /// the first one's end. The second's inlet-layer cells (5 × 5 at 2 mm) are closed, so the
    /// fluid is the two passages' 2 × 20 × 5 × 5 cells less those 25, and the second passage,
    /// open only at the outlet, carries no through-flow.
    #[test]
    fn a_named_inlet_opens_only_its_own_passage() {
        let mut job = duct_job();
        job.bodies = vec![passage("Open", [0.0; 3]), passage("Shut", [0.0, 20.0, 0.0])];
        if let WireAnalysisType::CfdFlow { cell_size_m, max_steps, .. } = &mut job.analysis {
            (*cell_size_m, *max_steps) = (0.002, 800);
        }
        set_ports(&mut job, vec![face(0, "X_MIN")], Vec::new());
        let out = solve(&job).unwrap();
        let c = out.summary.cfd.as_ref().unwrap();
        assert_eq!(c.grid_dims, [20, 15, 5]);
        assert_eq!(c.fluid_cells, 2 * 20 * 5 * 5 - 5 * 5);
        assert!(
            out.summary.warnings.iter().any(|w| w.contains("25 other fluid cells on the box face x_min are closed")),
            "{:?}",
            out.summary.warnings
        );
        // Mean speed over each passage's middle (y 2.5–7.5 mm and 22.5–27.5 mm).
        let speeds = |out: &SolveOutput| {
            let volume = WireVolumeField::from_bytes(&out.volume_field.as_ref().unwrap().to_bytes().unwrap()).unwrap();
            let speed = volume.field(FIELD_VELOCITY_MAG).unwrap();
            let mean_in = |lo: f32, hi: f32| {
                let v: Vec<f64> =
                    volume.positions_m.iter().zip(&speed.values).filter(|(x, _)| x[1] > lo && x[1] < hi).map(|(_, s)| f64::from(*s)).collect();
                assert!(!v.is_empty());
                v.iter().sum::<f64>() / v.len() as f64
            };
            (mean_in(0.0025, 0.0075), mean_in(0.0225, 0.0275))
        };
        let (open, shut) = speeds(&out);
        assert!(open > 0.5 * DUCT_VELOCITY && shut < 0.05 * open, "open {open}, shut {shut}");
        // Naming both ends opens both passages over the whole end plane again, and the two
        // mirror-image passages carry the same flow.
        set_ports(&mut job, vec![face(0, "X_MIN"), face(1, "X_MIN")], Vec::new());
        let out = solve(&job).unwrap();
        assert_eq!(out.summary.cfd.as_ref().unwrap().fluid_cells, 2 * 20 * 5 * 5);
        assert!(!out.summary.warnings.iter().any(|w| w.contains("are closed")), "{:?}", out.summary.warnings);
        let (first, second) = speeds(&out);
        assert!(first > 0.5 * DUCT_VELOCITY && (second / first - 1.0).abs() < 0.05, "first {first}, second {second}");
    }

    /// A port spread over two sides of the box is refused rather than snapped to one of them.
    #[test]
    fn a_port_over_two_sides_is_refused() {
        let mut job = duct_job();
        job.bodies = vec![passage("Open", [0.0; 3]), passage("Shut", [0.0, 20.0, 0.0])];
        // X_MIN is 100 mm² facing −X, Y_MIN 400 mm² facing −Y: together they snap to −Y.
        set_ports(&mut job, vec![face(0, "X_MIN"), face(0, "Y_MIN")], Vec::new());
        assert_invalid(&job, "looks out of the box face x_min, not y_min");
    }

    /// Builds a watertight, outward-facing `WireGeometry` for the union of occupied cells on a
    /// regular grid `origin_mm + (ix * step_mm[0], iy * step_mm[1], iz * step_mm[2])`.
    /// Boundary quads on `ix == 0` take face index `x_min_face(iy, iz)` (normally `0`, `"X_MIN"`);
    /// quads on `ix + 1 == dims[0]` take `1` (`"X_MAX"`); all other exposed quads take `2` (`"SIDE"`).
    fn voxel_mesh_mm(
        origin_mm: [f64; 3],
        step_mm: [f64; 3],
        dims: [usize; 3],
        occ: impl Fn(usize, usize, usize) -> bool,
        x_min_face: impl Fn(usize, usize) -> u32,
        extra_faces: &[&str],
    ) -> WireGeometry {
        let [nx, ny, nz] = dims;
        let mut vert_map: std::collections::BTreeMap<(usize, usize, usize), u32> = std::collections::BTreeMap::new();
        let mut positions_m: Vec<[f64; 3]> = Vec::new();
        let mut vertex = |ix: usize, iy: usize, iz: usize| -> u32 {
            if let Some(&id) = vert_map.get(&(ix, iy, iz)) {
                return id;
            }
            let id = positions_m.len() as u32;
            positions_m.push([
                (origin_mm[0] + ix as f64 * step_mm[0]) * 1e-3,
                (origin_mm[1] + iy as f64 * step_mm[1]) * 1e-3,
                (origin_mm[2] + iz as f64 * step_mm[2]) * 1e-3,
            ]);
            vert_map.insert((ix, iy, iz), id);
            id
        };
        let mut triangles: Vec<[u32; 3]> = Vec::new();
        let mut tri_face: Vec<u32> = Vec::new();
        let mut quad = |a: u32, b: u32, c: u32, d: u32, f: u32| {
            triangles.push([a, b, c]);
            triangles.push([a, c, d]);
            tri_face.extend([f, f]);
        };
        let filled = |ix: isize, iy: isize, iz: isize| -> bool {
            if ix < 0 || iy < 0 || iz < 0 {
                return false;
            }
            let (ux, uy, uz) = (ix as usize, iy as usize, iz as usize);
            ux < nx && uy < ny && uz < nz && occ(ux, uy, uz)
        };
        let mut cells = 0usize;
        for iz in 0..nz {
            for iy in 0..ny {
                for ix in 0..nx {
                    if !occ(ix, iy, iz) {
                        continue;
                    }
                    cells += 1;
                    let (six, siy, siz) = (ix as isize, iy as isize, iz as isize);
                    if !filled(six - 1, siy, siz) {
                        let (a, b, c, d) = (vertex(ix, iy, iz), vertex(ix, iy, iz + 1), vertex(ix, iy + 1, iz + 1), vertex(ix, iy + 1, iz));
                        let f = if ix == 0 { x_min_face(iy, iz) } else { 2 };
                        quad(a, b, c, d, f);
                    }
                    if !filled(six + 1, siy, siz) {
                        let (a, b, c, d) =
                            (vertex(ix + 1, iy, iz), vertex(ix + 1, iy + 1, iz), vertex(ix + 1, iy + 1, iz + 1), vertex(ix + 1, iy, iz + 1));
                        let f = if ix + 1 == nx { 1 } else { 2 };
                        quad(a, b, c, d, f);
                    }
                    if !filled(six, siy - 1, siz) {
                        let (a, b, c, d) = (vertex(ix, iy, iz), vertex(ix + 1, iy, iz), vertex(ix + 1, iy, iz + 1), vertex(ix, iy, iz + 1));
                        quad(a, b, c, d, 2);
                    }
                    if !filled(six, siy + 1, siz) {
                        let (a, b, c, d) =
                            (vertex(ix, iy + 1, iz), vertex(ix, iy + 1, iz + 1), vertex(ix + 1, iy + 1, iz + 1), vertex(ix + 1, iy + 1, iz));
                        quad(a, b, c, d, 2);
                    }
                    if !filled(six, siy, siz - 1) {
                        let (a, b, c, d) = (vertex(ix, iy, iz), vertex(ix, iy + 1, iz), vertex(ix + 1, iy + 1, iz), vertex(ix + 1, iy, iz));
                        quad(a, b, c, d, 2);
                    }
                    if !filled(six, siy, siz + 1) {
                        let (a, b, c, d) =
                            (vertex(ix, iy, iz + 1), vertex(ix + 1, iy, iz + 1), vertex(ix + 1, iy + 1, iz + 1), vertex(ix, iy + 1, iz + 1));
                        quad(a, b, c, d, 2);
                    }
                }
            }
        }
        let faces: Vec<WireFace> = ["X_MIN", "X_MAX", "SIDE"]
            .into_iter()
            .chain(extra_faces.iter().copied())
            .map(|name| WireFace { persistent_name: name.into(), inferred: false, cad_area_m2: None, analytic: None })
            .collect();
        let cell_vol = step_mm[0] * step_mm[1] * step_mm[2] * 1e-9;
        WireGeometry { positions_m, triangles, tri_face, faces, cad_volume_m3: Some(cells as f64 * cell_vol), weld_distance_m: 0.0 }
    }

    fn wire_body(id: &str, geometry: WireGeometry) -> WireBody {
        WireBody { id: id.into(), geometry, material: aluminium(), mesh: None, shell: None }
    }

    fn box_body(id: &str, size_mm: [f64; 3], at_mm: [f64; 3]) -> WireBody {
        wire_body(id, translate_geometry(build_box_geometry_mm(size_mm[0], size_mm[1], size_mm[2]), at_mm.map(|v| v * 1e-3)))
    }

    /// Runs internal-flow voxelisation, layout detection, port masking and connectivity without
    /// stepping LBM, so fine grids and exact cell counts are checked in milliseconds.
    type Classified = (Grid, Layout, Vec<bool>, Vec<bool>, Vec<Vec<bool>>, Vec<String>);

    fn classify_internal(job: &WireJob) -> Result<Classified, WorkerError> {
        let mut p = CfdParams::of(job)?;
        p.validate()?;
        let asm = Assembly::new(job);
        crate::validate_common(job, &asm)?;
        let mut warnings = Vec::new();
        let (body_list, lo, hi) = bodies(&asm)?;
        let named = ports(job, &asm, &mut p, [lo, hi], &mut warnings)?;
        let (plan, _) = plan_grid(&p, lo, hi, named.inlet_diameter)?;
        let grid = plan.grid();
        let n = grid.len();
        let body_masks: Vec<Vec<bool>> = body_list
            .iter()
            .map(|b| {
                let mut mine = vec![false; n];
                let marked = voxelise(&b.surface, &grid, &mut mine).map_err(lbm_error)?;
                assert!(marked > 0);
                Ok(mine)
            })
            .collect::<Result<_, WorkerError>>()?;
        let mut inside = vec![false; n];
        for mine in &body_masks {
            for (all, m) in inside.iter_mut().zip(mine) {
                *all |= *m;
            }
        }
        let outside: Vec<bool> = inside.iter().map(|i| !i).collect();
        let exterior = flood(&grid, &outside, (0..n).filter(|c| on_wall(&grid, *c, &p)));
        let bore: Vec<bool> = outside.iter().zip(&exterior).map(|(o, e)| *o && !e).collect();
        let bore_from_inlet = flood(&grid, &bore, (0..n).filter(|c| on_face(&grid, *c, p.inlet)));
        let hollow = (0..n).any(|c| bore_from_inlet[c] && on_face(&grid, c, p.outlet));
        let (layout, mut blocked, mut fluid) = if hollow { (Layout::Hollow, exterior, bore) } else { (Layout::FluidVolume, outside, inside) };
        mask_ports(&grid, layout, &body_masks, &named.masks, &mut fluid, &mut blocked, &mut warnings)?;
        let from_inlet = flood(&grid, &fluid, (0..n).filter(|c| on_face(&grid, *c, p.inlet)));
        if !(0..n).any(|c| from_inlet[c] && on_face(&grid, c, p.outlet)) {
            return Err(WorkerError::invalid_hint(Some(OWNER), "no fluid path joins the inlet to the outlet", ""));
        }
        Ok((grid, layout, fluid, blocked, body_masks, warnings))
    }

    /// Mean speed on the middle X slice (`i == nx / 2`) over all fluid cells matching `pred`.
    fn vtu_mid_mean_speed(bytes: &[u8], dims: [usize; 3], h: f64, pred: impl Fn([f64; 3], i64) -> bool) -> f64 {
        let [nx, ny, nz] = dims;
        let doc = vtu::appended::read(bytes);
        let speed = &doc.get("Speed_m_s").values;
        let solid = &doc.get("solid").values;
        let body = &doc.get("body_id").values;
        let xyz = &doc.get("Points").values;
        let origin = [xyz[0], xyz[1], xyz[2]];
        let mid_i = nx / 2;
        let (mut sum, mut count) = (0.0, 0usize);
        for k in 0..nz {
            for j in 0..ny {
                let c = mid_i + nx * (j + ny * k);
                if solid[c] as i64 != 0 {
                    continue;
                }
                let centre = [origin[0] + (mid_i as f64 + 0.5) * h, origin[1] + (j as f64 + 0.5) * h, origin[2] + (k as f64 + 0.5) * h];
                if pred(centre, body[c] as i64) {
                    sum += speed[c];
                    count += 1;
                }
            }
        }
        assert!(count > 0, "no fluid cells matched region predicate");
        sum / count as f64
    }

    #[test]
    fn port_triangles_respect_concavities_holes_and_layer_depth() {
        // Concave U-shape on XMin (x = 0): bottom [0..3, 0..1], left [0..1, 1..3], right [2..3, 1..3].
        let rect = |u0: f64, v0: f64, u1: f64, v1: f64, x: f64| -> [[[f64; 3]; 3]; 2] {
            [[[x, u0, v0], [x, u1, v0], [x, u1, v1]], [[x, u0, v0], [x, u1, v1], [x, u0, v1]]]
        };
        let mut u_tris = Vec::new();
        u_tris.extend(rect(0.0, 0.0, 3.0, 1.0, 0.0));
        u_tris.extend(rect(0.0, 1.0, 1.0, 3.0, 0.0));
        u_tris.extend(rect(2.0, 1.0, 3.0, 3.0, 0.0));
        // Degenerate zero-area and non-finite triangles are dropped cleanly.
        u_tris.push([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 2.0, 0.0]]);
        u_tris.push([[0.0, f64::NAN, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
        let picked = PickedFace { name: "U".into(), body: 0, area: 7.0, vector: [-7.0, 0.0, 0.0], triangles: u_tris };
        let pf = PortFace::new(BoxFace::XMin, &picked).unwrap();
        let h = 0.2;
        let eps = 1e-9 * h;
        // Interior, shared diagonal (0.5, 0.5), and U-arms are covered.
        assert!(pf.covers_in_layer([0.5, 0.5], BoxFace::XMin, 0.0, h, eps));
        assert!(pf.covers_in_layer([0.5, 2.5], BoxFace::XMin, 0.0, h, eps));
        assert!(pf.covers_in_layer([2.5, 2.5], BoxFace::XMin, 0.0, h, eps));
        // Concavity U-gap (inside convex hull!) and small near-gap outside are NOT covered.
        assert!(!pf.covers_in_layer([1.5, 2.0], BoxFace::XMin, 0.0, h, eps));
        assert!(!pf.covers_in_layer([3.02, 0.5], BoxFace::XMin, 0.0, h, eps));
        // A face recessed past the port cell layer (`depth > h`) is rejected on both min and max.
        let recessed =
            PickedFace { name: "Recessed".into(), body: 0, area: 1.0, vector: [-1.0, 0.0, 0.0], triangles: rect(0.0, 0.0, 1.0, 1.0, 0.5).to_vec() };
        let pf_rec = PortFace::new(BoxFace::XMin, &recessed).unwrap();
        assert!(!pf_rec.covers_in_layer([0.5, 0.5], BoxFace::XMin, 0.0, h, eps));
        assert!(pf_rec.covers_in_layer([0.5, 0.5], BoxFace::XMin, 0.45, h, eps));
        let pf_max = PortFace::new(BoxFace::XMax, &recessed).unwrap();
        assert!(!pf_max.covers_in_layer([0.5, 0.5], BoxFace::XMax, 1.0, h, eps));
        assert!(pf_max.covers_in_layer([0.5, 0.5], BoxFace::XMax, 0.55, h, eps));
    }

    /// Audit B9 (Case 1A + Control 1B): U-shaped FluidVolume duct with a separate duct sitting
    /// inside the U concavity (and shifted outside as control), checked at 2 mm and finer 1 mm.
    #[test]
    fn concave_u_duct_and_outer_control_keep_unselected_duct_closed() {
        let u_geom = voxel_mesh_mm([0.0; 3], [40.0, 2.0, 2.0], [1, 15, 12], |_, iy, iz| !((4..11).contains(&iy) && iz >= 4), |_, _| 0, &[]);
        let make_job = |second_z_mm: f64, cell_size_m: f64, steps: u32| {
            let mut job = duct_job();
            job.bodies = vec![wire_body("UDuct", u_geom.clone()), box_body("OtherDuct", [40.0, 6.0, 8.0], [0.0, 12.0, second_z_mm])];
            set(&mut job.analysis, |p| {
                *p.cell = cell_size_m;
                *p.steps = steps;
            });
            set_ports(&mut job, vec![face(0, "X_MIN")], Vec::new());
            job.export_volume_vtu = true;
            job
        };

        for (cell_size_m, expected_u, expected_other) in [(0.002, 124usize, 12usize), (0.001, 496, 48)] {
            for z_mm in [12.0, 28.0] {
                let job = make_job(z_mm, cell_size_m, 120);
                let (grid, layout, fluid, _, body_masks, warnings) = classify_internal(&job).unwrap();
                assert_eq!(layout, Layout::FluidVolume);
                let u_open = (0..grid.len()).filter(|&c| on_face(&grid, c, BoxFace::XMin) && body_masks[0][c] && fluid[c]).count();
                let other_open = (0..grid.len()).filter(|&c| on_face(&grid, c, BoxFace::XMin) && body_masks[1][c] && fluid[c]).count();
                assert_eq!((u_open, other_open), (expected_u, 0), "z={z_mm} h={cell_size_m}");
                assert!(
                    warnings.iter().any(|w| w.contains(&format!("{expected_other} other fluid cells on the box face x_min are closed"))),
                    "{warnings:?}"
                );
            }
        }

        // End-to-end solve on Case 1A (inner duct inside U-gap): inner duct carries zero flow.
        let out = solve(&make_job(12.0, 0.002, 160)).unwrap();
        let c = out.summary.cfd.as_ref().unwrap();
        assert_eq!(c.fluid_cells, 2708);
        let bytes = out.volume_vtu.as_deref().unwrap();
        let u_speed = vtu_mid_mean_speed(bytes, c.grid_dims, c.cell_size_m, |_, b| b == 0);
        let inner_speed = vtu_mid_mean_speed(bytes, c.grid_dims, c.cell_size_m, |_, b| b == 1);
        assert!(u_speed > 0.02 && inner_speed < 1e-6, "u={u_speed} inner={inner_speed}");
    }

    /// Audit B9 (Case 2A + Control 2A-C): annular ring FluidVolume (vented mid-length so both
    /// ends are closed 360° rings) with a separate central duct inside the ring hole, naming
    /// both inlet and outlet on the ring, at 2 mm and finer 1 mm.
    #[test]
    fn ring_fluid_volume_and_outer_control_exclude_central_passage() {
        let ring_geom = voxel_mesh_mm(
            [0.0; 3],
            [4.0, 4.0, 4.0],
            [10, 8, 8],
            |ix, iy, iz| {
                let in_hole = (2..6).contains(&iy) && (2..6).contains(&iz);
                let in_vent = (4..6).contains(&ix) && iy >= 6 && (3..5).contains(&iz);
                !in_hole && !in_vent
            },
            |_, _| 0,
            &[],
        );
        let make_job = |second_y_mm: f64, cell_size_m: f64, steps: u32| {
            let mut job = duct_job();
            job.bodies = vec![wire_body("RingDuct", ring_geom.clone()), box_body("OtherDuct", [40.0, 8.0, 8.0], [0.0, second_y_mm, 12.0])];
            set(&mut job.analysis, |p| {
                *p.cell = cell_size_m;
                *p.steps = steps;
            });
            set_ports(&mut job, vec![face(0, "X_MIN")], vec![face(0, "X_MAX")]);
            job.export_volume_vtu = true;
            job
        };

        for (cell_size_m, expected_ring, expected_other) in [(0.002, 192usize, 16usize), (0.001, 768, 64)] {
            for y_mm in [12.0, 36.0] {
                let job = make_job(y_mm, cell_size_m, 120);
                let (grid, layout, fluid, _, body_masks, warnings) = classify_internal(&job).unwrap();
                assert_eq!(layout, Layout::FluidVolume);
                for end in [BoxFace::XMin, BoxFace::XMax] {
                    let ring_open = (0..grid.len()).filter(|&c| on_face(&grid, c, end) && body_masks[0][c] && fluid[c]).count();
                    let other_open = (0..grid.len()).filter(|&c| on_face(&grid, c, end) && body_masks[1][c] && fluid[c]).count();
                    assert_eq!((ring_open, other_open), (expected_ring, 0), "y={y_mm} h={cell_size_m} end={end:?}");
                }
                assert!(
                    warnings.iter().any(|w| w.contains(&format!("{expected_other} other fluid cells on the box face x_min are closed"))),
                    "{warnings:?}"
                );
                assert!(
                    warnings.iter().any(|w| w.contains(&format!("{expected_other} other fluid cells on the box face x_max are closed"))),
                    "{warnings:?}"
                );
            }
        }

        // End-to-end solve on Case 2A (center duct inside ring hole): center duct has zero flow.
        let out = solve(&make_job(12.0, 0.002, 160)).unwrap();
        let c = out.summary.cfd.as_ref().unwrap();
        assert_eq!(c.fluid_cells, 4064);
        let bytes = out.volume_vtu.as_deref().unwrap();
        let ring_speed = vtu_mid_mean_speed(bytes, c.grid_dims, c.cell_size_m, |_, b| b == 0);
        let center_speed = vtu_mid_mean_speed(bytes, c.grid_dims, c.cell_size_m, |_, b| b == 1);
        assert!(ring_speed > 0.02 && center_speed < 1e-6, "ring={ring_speed} center={center_speed}");
    }

    /// Audit B9 (Cases 2C-outer, 2C-inner, 2B and `tube_job` hollow controls): coaxial hollow
    /// pipes open only the bore enclosed by and connected to the named pipe wall, with zero
    /// tolerance bleed into adjacent bores, while preserving single-bore and cored hollow controls.
    #[test]
    fn coaxial_and_cored_hollow_pipes_open_only_the_selected_bore() {
        let outer_pipe =
            voxel_mesh_mm([0.0; 3], [40.0, 4.0, 4.0], [1, 9, 9], |_, iy, iz| !((1..8).contains(&iy) && (1..8).contains(&iz)), |_, _| 0, &[]);
        let inner_pipe =
            voxel_mesh_mm([0.0, 8.0, 8.0], [40.0, 4.0, 4.0], [1, 5, 5], |_, iy, iz| !((1..4).contains(&iy) && (1..4).contains(&iz)), |_, _| 0, &[]);
        let in_inner_bore = |x: [f64; 3]| x[1] > 0.012 && x[1] < 0.024 && x[2] > 0.012 && x[2] < 0.024;
        let in_outer_bore = |x: [f64; 3]| {
            x[1] > 0.004 && x[1] < 0.032 && x[2] > 0.004 && x[2] < 0.032 && !(x[1] > 0.008 && x[1] < 0.028 && x[2] > 0.008 && x[2] < 0.028)
        };
        let make_coaxial = |inlet: Vec<WireFaceRef>, cell_size_m: f64, steps: u32| {
            let mut job = duct_job();
            job.bodies = vec![wire_body("OuterPipe", outer_pipe.clone()), wire_body("InnerPipe", inner_pipe.clone())];
            set(&mut job.analysis, |p| {
                *p.cell = cell_size_m;
                *p.steps = steps;
            });
            set_ports(&mut job, inlet, Vec::new());
            job.export_volume_vtu = true;
            job
        };

        // 2C-outer and 2C-inner at 2 mm and finer 1 mm.
        for (cell_size_m, outer_n, inner_n) in [(0.002, 96usize, 36usize), (0.001, 384, 144)] {
            // Naming OuterPipe opens outer_annular_bore only, closing inner_central_bore.
            let (grid, layout, fluid, _, _, warnings) = classify_internal(&make_coaxial(vec![face(0, "X_MIN")], cell_size_m, 120)).unwrap();
            assert_eq!(layout, Layout::Hollow);
            let outer_open = (0..grid.len()).filter(|&c| on_face(&grid, c, BoxFace::XMin) && fluid[c] && in_outer_bore(grid.centre(c))).count();
            let inner_open = (0..grid.len()).filter(|&c| on_face(&grid, c, BoxFace::XMin) && fluid[c] && in_inner_bore(grid.centre(c))).count();
            assert_eq!((outer_open, inner_open), (outer_n, 0), "2C-outer h={cell_size_m}");
            assert!(warnings.iter().any(|w| w.contains(&format!("{inner_n} other fluid cells on the box face x_min are closed"))), "{warnings:?}");

            // Naming InnerPipe opens inner_central_bore only, closing ALL of outer_annular_bore (zero bleed).
            let (grid, layout, fluid, _, _, warnings) = classify_internal(&make_coaxial(vec![face(1, "X_MIN")], cell_size_m, 120)).unwrap();
            assert_eq!(layout, Layout::Hollow);
            let outer_open = (0..grid.len()).filter(|&c| on_face(&grid, c, BoxFace::XMin) && fluid[c] && in_outer_bore(grid.centre(c))).count();
            let inner_open = (0..grid.len()).filter(|&c| on_face(&grid, c, BoxFace::XMin) && fluid[c] && in_inner_bore(grid.centre(c))).count();
            assert_eq!((outer_open, inner_open), (0, inner_n), "2C-inner h={cell_size_m}");
            assert!(warnings.iter().any(|w| w.contains(&format!("{outer_n} other fluid cells on the box face x_min are closed"))), "{warnings:?}");

            // Naming both pipes opens both bores with zero closed cells.
            let (grid, layout, fluid, _, _, warnings) =
                classify_internal(&make_coaxial(vec![face(0, "X_MIN"), face(1, "X_MIN")], cell_size_m, 120)).unwrap();
            assert_eq!(layout, Layout::Hollow);
            let outer_open = (0..grid.len()).filter(|&c| on_face(&grid, c, BoxFace::XMin) && fluid[c] && in_outer_bore(grid.centre(c))).count();
            let inner_open = (0..grid.len()).filter(|&c| on_face(&grid, c, BoxFace::XMin) && fluid[c] && in_inner_bore(grid.centre(c))).count();
            assert_eq!((outer_open, inner_open), (outer_n, inner_n), "2C-both h={cell_size_m}");
            assert!(!warnings.iter().any(|w| w.contains("are closed")), "{warnings:?}");
        }

        // End-to-end solves verify zero flow in the unselected bore and accurate active-bore Re.
        let out_outer = solve(&make_coaxial(vec![face(0, "X_MIN")], 0.002, 160)).unwrap();
        let c_outer = out_outer.summary.cfd.as_ref().unwrap();
        let d_outer = 2.0 * (96.0 * 0.002 * 0.002 / std::f64::consts::PI).sqrt();
        assert!((c_outer.reynolds_number / (1.204 * DUCT_VELOCITY * d_outer / 1.825e-5) - 1.0).abs() < 1e-9);
        let bytes = out_outer.volume_vtu.as_deref().unwrap();
        let v_outer = vtu_mid_mean_speed(bytes, c_outer.grid_dims, c_outer.cell_size_m, |x, b| b == -1 && in_outer_bore(x));
        let v_inner = vtu_mid_mean_speed(bytes, c_outer.grid_dims, c_outer.cell_size_m, |x, b| b == -1 && in_inner_bore(x));
        assert!(v_outer > 0.02 && v_inner < 1e-6, "2C-outer: outer={v_outer} inner={v_inner}");

        let out_inner = solve(&make_coaxial(vec![face(1, "X_MIN")], 0.002, 160)).unwrap();
        let c_inner = out_inner.summary.cfd.as_ref().unwrap();
        let d_inner = 2.0 * (36.0 * 0.002 * 0.002 / std::f64::consts::PI).sqrt();
        assert!((c_inner.reynolds_number / (1.204 * DUCT_VELOCITY * d_inner / 1.825e-5) - 1.0).abs() < 1e-9);
        let bytes = out_inner.volume_vtu.as_deref().unwrap();
        let v_outer = vtu_mid_mean_speed(bytes, c_inner.grid_dims, c_inner.cell_size_m, |x, b| b == -1 && in_outer_bore(x));
        let v_inner = vtu_mid_mean_speed(bytes, c_inner.grid_dims, c_inner.cell_size_m, |x, b| b == -1 && in_inner_bore(x));
        assert!(v_inner > 0.02 && v_outer < 1e-6, "2C-inner: outer={v_outer} inner={v_inner}");

        // Case 2B control: unvented hollow ring with a solid central rod.
        let unvented_ring =
            voxel_mesh_mm([0.0; 3], [40.0, 4.0, 4.0], [1, 8, 8], |_, iy, iz| !((2..6).contains(&iy) && (2..6).contains(&iz)), |_, _| 0, &[]);
        let mut cored = duct_job();
        cored.bodies = vec![wire_body("RingPipe", unvented_ring), box_body("CoreRod", [40.0, 8.0, 8.0], [0.0, 12.0, 12.0])];
        set(&mut cored.analysis, |p| *p.cell = 0.002);
        set_ports(&mut cored, vec![face(0, "X_MIN")], Vec::new());
        let (grid, layout, fluid, _, _, warnings) = classify_internal(&cored).unwrap();
        assert_eq!(layout, Layout::Hollow);
        let open_2b = (0..grid.len()).filter(|&c| on_face(&grid, c, BoxFace::XMin) && fluid[c]).count();
        assert_eq!(open_2b, 48);
        assert!(!warnings.iter().any(|w| w.contains("are closed")), "{warnings:?}");
        // Naming the solid rod (which encloses no bore) is refused.
        set_ports(&mut cored, vec![face(1, "X_MIN")], Vec::new());
        assert_invalid(&cored, "cover no fluid cell");

        // Hollow 4-slab control (`tube_job` with all four end faces named): keeps its 16-cell bore.
        let mut named_tube = tube_job();
        set_ports(&mut named_tube, (0..4).map(|b| face(b, "X_MIN")).collect(), Vec::new());
        let (grid, layout, fluid, _, _, warnings) = classify_internal(&named_tube).unwrap();
        assert_eq!(layout, Layout::Hollow);
        let tube_open = (0..grid.len()).filter(|&c| on_face(&grid, c, BoxFace::XMin) && fluid[c]).count();
        assert_eq!(tube_open, 16);
        assert!(!warnings.iter().any(|w| w.contains("are closed")), "{warnings:?}");
    }

    /// Audit B9 (Case 3, sub-cell near-gap and single-body multi-face concave duct): flush and
    /// sub-cell near-gap ducts never bleed into an unselected neighbour, even within one body.
    #[test]
    fn flush_and_near_gap_ducts_do_not_bleed_into_neighbouring_passage() {
        // Case 3: flush touching LeftDuct [0..10] and RightDuct [10..20] at 2 mm cell size.
        let mut flush = duct_job();
        flush.bodies = vec![box_body("LeftDuct", [40.0, 10.0, 10.0], [0.0; 3]), box_body("RightDuct", [40.0, 10.0, 10.0], [0.0, 10.0, 0.0])];
        set(&mut flush.analysis, |p| {
            *p.cell = 0.002;
            *p.steps = 160;
        });
        set_ports(&mut flush, vec![face(0, "X_MIN")], Vec::new());
        flush.export_volume_vtu = true;
        let out = solve(&flush).unwrap();
        let c = out.summary.cfd.as_ref().unwrap();
        assert_eq!(c.fluid_cells, 1000 - 25);
        assert!(
            out.summary.warnings.iter().any(|w| w.contains("25 other fluid cells on the box face x_min are closed")),
            "{:?}",
            out.summary.warnings
        );
        let bytes = out.volume_vtu.as_deref().unwrap();
        let doc = vtu::appended::read(bytes);
        let solid = &doc.get("solid").values;
        let [nx, ny, nz] = c.grid_dims;
        let (mut left_open_vtu, mut right_open_vtu) = (0usize, 0usize);
        for k in 0..nz {
            for j in 0..ny {
                let cell = nx * (j + ny * k); // i = 0 (x_min)
                if solid[cell] as i64 == 0 {
                    if (j as f64 + 0.5) * c.cell_size_m < 0.010 {
                        left_open_vtu += 1;
                    } else {
                        right_open_vtu += 1;
                    }
                }
            }
        }
        assert_eq!((left_open_vtu, right_open_vtu), (25, 0));

        // Sub-cell near-gap (0.2 mm gap on a 2 mm grid: RightDuct's first cell centre sits only
        // 0.4 mm = 0.2 h from LeftDuct's boundary).
        let mut near_gap = duct_job();
        near_gap.bodies = vec![box_body("LeftDuct", [40.0, 10.6, 10.0], [0.0; 3]), box_body("RightDuct", [40.0, 9.2, 10.0], [0.0, 10.8, 0.0])];
        set(&mut near_gap.analysis, |p| *p.cell = 0.002);
        set_ports(&mut near_gap, vec![face(0, "X_MIN")], Vec::new());
        let (grid, layout, fluid, _, body_masks, _) = classify_internal(&near_gap).unwrap();
        assert_eq!(layout, Layout::FluidVolume);
        let left_open = (0..grid.len()).filter(|&c| on_face(&grid, c, BoxFace::XMin) && body_masks[0][c] && fluid[c]).count();
        let right_open = (0..grid.len()).filter(|&c| on_face(&grid, c, BoxFace::XMin) && body_masks[1][c] && fluid[c]).count();
        assert_eq!((left_open, right_open), (25, 0));

        // Single-body concave U-duct joined at the far end to an inner prong with its own X_MIN
        // face ("PRONG_INLET"): naming only "X_MIN" (the U-face) closes all 12 prong cells even
        // though both faces belong to body 0.
        let single_body_u = voxel_mesh_mm(
            [0.0; 3],
            [4.0, 2.0, 2.0],
            [10, 15, 12],
            |ix, iy, iz| {
                let in_u_arm = !((4..11).contains(&iy) && iz >= 4);
                let in_prong = (6..9).contains(&iy) && (6..10).contains(&iz);
                let in_bridge = ix >= 8 && (4..11).contains(&iy) && (4..10).contains(&iz);
                in_u_arm || in_prong || in_bridge
            },
            |iy, iz| if (6..9).contains(&iy) && (6..10).contains(&iz) { 3 } else { 0 },
            &["PRONG_INLET"],
        );
        let mut single = duct_job();
        single.bodies = vec![wire_body("Manifold", single_body_u)];
        set(&mut single.analysis, |p| *p.cell = 0.002);
        set_ports(&mut single, vec![face(0, "X_MIN")], Vec::new());
        let (grid, layout, fluid, _, _, warnings) = classify_internal(&single).unwrap();
        assert_eq!(layout, Layout::FluidVolume);
        let u_open = (0..grid.len()).filter(|&c| on_face(&grid, c, BoxFace::XMin) && fluid[c]).count();
        assert_eq!(u_open, 124);
        assert!(warnings.iter().any(|w| w.contains("12 other fluid cells on the box face x_min are closed")), "{warnings:?}");
    }

    /// Audit B9 (Cases 4A/4B and Case 5): a blind inlet pocket does not invert a FluidVolume
    /// duct into a broken hollow solve, and a recessed off-box named face is refused rather than
    /// opening a disconnected body in front of it.
    #[test]
    fn blind_inlet_pocket_and_recessed_off_box_port_behave_honestly() {
        // Case 4A vs 4B: solid duct with a 6 mm blind pocket on XMin must stay FluidVolume in
        // both +X (pocket on inlet) and -X (pocket on outlet) directions.
        let blind = voxel_mesh_mm(
            [0.0; 3],
            [2.0, 2.0, 2.0],
            [20, 10, 10],
            |ix, iy, iz| !(ix < 3 && (3..7).contains(&iy) && (3..7).contains(&iz)),
            |_, _| 0,
            &[],
        );
        for axis in [WireFlowAxis::PlusX, WireFlowAxis::MinusX] {
            let mut job = duct_job();
            job.bodies = vec![wire_body("BlindDuct", blind.clone())];
            set(&mut job.analysis, |p| {
                *p.axis = axis;
                *p.cell = 0.002;
                *p.steps = 80;
            });
            let (_, layout, fluid, _, _, _) = classify_internal(&job).unwrap();
            assert_eq!(layout, Layout::FluidVolume, "axis={axis:?}");
            assert_eq!(fluid.iter().filter(|f| **f).count(), 1952, "axis={axis:?}");
        }

        // Case 5: Recessed (body 0, x in [10..40]) behind Bypass (body 1, x in [0..6] bridging to
        // x = 40); naming body 0's recessed X_MIN face must NOT open body 1 on x_min.
        let bypass = voxel_mesh_mm(
            [0.0; 3],
            [2.0, 10.0, 2.0],
            [20, 1, 11],
            |ix, _, iz| (ix < 3 && iz < 5) || ((1..3).contains(&ix) && (5..11).contains(&iz)) || (ix >= 1 && (7..11).contains(&iz)),
            |_, _| 0,
            &[],
        );
        let mut recessed = duct_job();
        recessed.bodies = vec![box_body("Recessed", [30.0, 10.0, 10.0], [10.0, 0.0, 0.0]), wire_body("Bypass", bypass)];
        set(&mut recessed.analysis, |p| *p.cell = 0.002);
        set_ports(&mut recessed, vec![face(0, "X_MIN")], Vec::new());
        assert_invalid(&recessed, "cover no fluid cell");
    }

    #[test]
    fn a_heated_part_uses_monolithic_cht_and_the_inlet_ramps() {
        let job = heated_block_job();
        let p = CfdParams::of(&job).unwrap();
        let asm = Assembly::new(&job);
        let (b, lo, hi) = bodies(&asm).unwrap();
        let (plan, length) = plan_grid(&p, lo, hi, None).unwrap();
        let mut warnings = Vec::new();
        let lattice = choose_lattice(&p, plan.spacing, &mut warnings).unwrap();
        let built = build_model(&p, &plan, b, &[], length, &lattice, 1, &mut warnings).unwrap();
        // LBM model runs isothermally while conducting solid body metadata is retained for FVM CHT.
        assert_eq!(built.conducting.len(), 1);
        assert_eq!(built.conducting_bodies.len(), 1);
        assert!((built.conducting_bodies[0].conductivity_w_m_k - 200.0).abs() < 1e-12);
        assert!((built.conducting_bodies[0].power_w - BLOCK_POWER_W).abs() < 1e-12);
        assert!(built.conducting_bodies[0].cells.iter().any(|c| *c));
        assert!(built.les);
        assert!(!warnings.iter().any(|w| w.contains("heat capacity was scaled")), "{warnings:?}");
        // 2.5 periods of 4 L / c_s along the longest side, capped at half the run.
        let dt = 4.6e-5;
        let plan = Plan { min: [0.0; 3], max: [0.08, 0.048, 0.048], spacing: 1e-3, cells: [66, 48, 48] };
        let ramp = inlet_ramp(&p, &plan, dt, 14_000);
        assert!((ramp - 2.5 * 4.0 * 66.0 * 3f64.sqrt() * dt).abs() < 1e-12, "{ramp}");
        assert!((inlet_ramp(&p, &plan, dt, 500) - 0.5 * 500.0 * dt).abs() < 1e-12);
    }

    /// An aluminium block along X, `length` long and `2 (radius + wall)` square across, with a round
    /// bore on its axis: the bore a CAD cylinder drawn with 32 facets, its triangles facing out of
    /// the metal.
    fn bored_block(length: f64, radius: f64, wall: f64) -> WireGeometry {
        const N: u32 = 32;
        let half = radius + wall;
        let mut g = WireGeometry {
            positions_m: Vec::new(),
            triangles: Vec::new(),
            tri_face: Vec::new(),
            faces: ["BORE", "OUTSIDE", "X_MIN", "X_MAX"]
                .map(|name| WireFace { persistent_name: name.into(), inferred: false, cad_area_m2: None, analytic: None })
                .to_vec(),
            cad_volume_m3: None,
            weld_distance_m: 1e-9,
        };
        g.faces[0].analytic = Some(fx_sim_wire::WireAnalyticSurface::Cylinder { origin_m: [0.0; 3], axis: [1.0, 0.0, 0.0], radius_m: radius });
        for i in 0..N {
            let (s, c) = (2.0 * std::f64::consts::PI * f64::from(i) / f64::from(N)).sin_cos();
            let out = half / c.abs().max(s.abs());
            for x in [0.0, length] {
                g.positions_m.push([x, radius * c, radius * s]);
                g.positions_m.push([x, out * c, out * s]);
            }
        }
        for i in 0..N {
            // Bore and outside at x = 0, then at x = length, of this column and the next.
            let [a, b, c, d] = [0, 1, 2, 3].map(|k| 4 * i + k);
            let [e, f, g2, h] = [0, 1, 2, 3].map(|k| 4 * ((i + 1) % N) + k);
            for (face, [p, q, u, v]) in [(0, [a, c, g2, e]), (1, [b, f, h, d]), (2, [a, e, f, b]), (3, [c, d, h, g2])] {
                g.triangles.extend([[p, q, u], [p, u, v]]);
                g.tri_face.extend([face, face]);
            }
        }
        g
    }

    /// `duct_job` with the air at Reynolds number `re` in a round bore of radius 5 mm, `length`
    /// long.
    fn bore_job(re: f64, length: f64, cell: f64, steps: u32) -> WireJob {
        let mut job = duct_job();
        job.geometry = bored_block(length, 0.005, 0.0025);
        set(&mut job.analysis, |p| {
            *p.velocity = re * 1.825e-5 / 1.204 / 0.01;
            *p.cell = cell;
            *p.steps = steps;
        });
        job.export_volume_vtu = true;
        job
    }

    /// The flow through the middle of a passage of area `area`, as a share of the inlet's `U A`.
    fn middle_flow(out: &SolveOutput, velocity: f64, area: f64) -> f64 {
        let c = out.summary.cfd.as_ref().unwrap();
        let mean = vtu_mid_mean_speed(out.volume_vtu.as_deref().unwrap(), c.grid_dims, c.cell_size_m, |_, _| true);
        let doc = vtu::appended::read(out.volume_vtu.as_deref().unwrap());
        let [nx, ny, nz] = c.grid_dims;
        let open = (0..ny * nz).filter(|jk| doc.get("solid").values[nx / 2 + nx * jk] as i64 == 0).count();
        mean * open as f64 * c.cell_size_m * c.cell_size_m / (velocity * area)
    }

    /// A round bore on eight cells carries the study's flow and reads the pressure drop of
    /// developing laminar pipe flow: Hagen-Poiseuille's 64 x⁺ plus the entrance loss, together
    /// 7.648 dynamic pressures at x⁺ = L / (D Re) = 0.1 (marching the boundary-layer equations
    /// from a uniform inlet; the entrance loss tends to 1.249). A staircase wall and the unscaled
    /// inlet read 19 % too much here, on 5 to 9 % too little flow. Limits: 8 % and 3 %.
    #[test]
    fn a_round_bore_carries_its_flow_at_the_laminar_pressure_drop() {
        let out = solve(&bore_job(50.0, 0.05, 0.00125, 10_000)).unwrap();
        let c = out.summary.cfd.as_ref().unwrap();
        assert!(c.steady_converged, "{c:?}");
        let u = 50.0 * 1.825e-5 / 1.204 / 0.01;
        let ratio = c.pressure_drop_pa / (7.648 * 0.5 * 1.204 * u * u);
        assert!((ratio - 1.0).abs() <= 0.08, "pressure drop {ratio} of the reference");
        let flow = middle_flow(&out, u, std::f64::consts::PI * 0.005 * 0.005);
        assert!((flow - 1.0).abs() <= 0.03, "flow {flow} of the inlet's");
    }

    /// A square duct whose walls fall between cell centres keeps them where they are: the part
    /// taken as the air gets a casing in a box one cell larger, not a box rounded to whole cells
    /// (8 cells of 1.29 mm for 10 mm: 6.5 % more area). Shah and London's developing friction
    /// (K∞ = 1.43, C = 0.00029, f Re = 56.908), to 8 %.
    #[test]
    fn a_duct_off_the_grid_keeps_its_true_walls() {
        let mut job = duct_job();
        job.geometry = build_box_geometry_mm(50.0, 10.0, 10.0);
        let u = 50.0 * 1.825e-5 / 1.204 / 0.01;
        set(&mut job.analysis, |p| {
            *p.velocity = u;
            *p.cell = 0.01 / 7.75;
            *p.steps = 10_000;
        });
        job.export_volume_vtu = true;
        let out = solve(&job).unwrap();
        let c = out.summary.cfd.as_ref().unwrap();
        assert!(c.grid_dims[1] > 8 && c.grid_dims[2] > 8, "{:?}", c.grid_dims);
        let expected = square_duct_developing_pressure_drop(1.204, 1.825e-5, u, 0.01, 0.05);
        assert!((c.pressure_drop_pa / expected - 1.0).abs() <= 0.08, "{} against {expected} Pa", c.pressure_drop_pa);
        let flow = middle_flow(&out, u, 1e-4);
        assert!((flow - 1.0).abs() <= 0.03, "flow {flow} of the inlet's");
    }

    /// Cells are sized by the bore, not by the block around it, and a bore narrower than the
    /// block's own cells is still found: a 4 mm bore in a 40 mm block.
    #[test]
    fn a_small_bore_sizes_the_grid() {
        let mut job = bore_job(20.0, 0.02, 0.0, 1000);
        job.geometry = bored_block(0.02, 0.002, 0.018);
        let mut p = CfdParams::of(&job).unwrap();
        let asm = Assembly::new(&job);
        let (b, lo, hi) = bodies(&asm).unwrap();
        let (coarse, _) = plan_grid(&p, lo, hi, None).unwrap();
        let d = find_bore(&p, &coarse, lo, hi, &b, &[]).unwrap().unwrap();
        assert!((d / 0.004 - 1.0).abs() < 0.15, "a bore of {d} m");
        let (fine, length) = plan_grid(&p, lo, hi, Some(d)).unwrap();
        assert!((length - d).abs() < 1e-12 && fine.total() <= AUTO_MAX_CELLS, "{fine:?}");
        assert!(d / fine.spacing > 1.5 * d / coarse.spacing, "{} against {} cells across the bore", d / fine.spacing, d / coarse.spacing);
        // A solid block has none.
        job.geometry = build_box_geometry_mm(20.0, 40.0, 40.0);
        p.cell_size = 0.004;
        let asm = Assembly::new(&job);
        let (b, lo, hi) = bodies(&asm).unwrap();
        let (plan, _) = plan_grid(&p, lo, hi, None).unwrap();
        assert!(find_bore(&p, &plan, lo, hi, &b, &[]).unwrap().is_none());
    }

    /// A named 4 mm port beside a 20 mm bore on the same side sizes the cells by itself, not by
    /// the larger bore or both. With no port named, the smaller of two like bores sizes them, but
    /// not one with 4 % of the other's area.
    #[test]
    fn a_named_small_port_beside_a_large_bore_sizes_the_grid() {
        let mut job = duct_job();
        set(&mut job.analysis, |p| *p.cell = 0.0);
        let mut across = |radius: f64, inlet: Vec<WireFaceRef>| {
            let large = bored_block(0.04, radius, 0.002);
            let small = translate_geometry(bored_block(0.04, 0.002, 0.002), [0.0, radius + 0.010, 0.0]);
            job.bodies = vec![wire_body("Large", large), wire_body("Small", small)];
            set_ports(&mut job, inlet, Vec::new());
            let mut p = CfdParams::of(&job).unwrap();
            p.velocity = 0.05;
            let asm = Assembly::new(&job);
            let (b, lo, hi) = bodies(&asm).unwrap();
            let named = ports(&job, &asm, &mut p, [lo, hi], &mut Vec::new()).unwrap();
            let (plan, _) = fit_grid(&p, lo, hi, &b, &named, None).unwrap();
            (plan.spacing, plan.total())
        };
        let (small, total) = across(0.010, vec![face(1, "X_MIN")]);
        // The cell cap, not the port, may set the size: the block is 36 mm wide.
        assert!(0.004 / small >= INTERNAL_CELLS_ACROSS - 1.0 || total > AUTO_MAX_CELLS * 9 / 10, "{small} m cells, {total} of them");
        assert!(0.004 / small > 6.0, "{} cells across the 4 mm port", 0.004 / small);
        let (large, _) = across(0.010, vec![face(0, "X_MIN")]);
        assert!(large > 1.5 * small, "{large} m cells for the large bore, {small} m for the small one");
        let (both, _) = across(0.010, Vec::new());
        assert!((both / large - 1.0).abs() < 0.1, "{both} m cells for both bores, {large} m for the large one");
        let (like, _) = across(0.004, Vec::new());
        let (named, _) = across(0.004, vec![face(1, "X_MIN")]);
        assert!((like / named - 1.0).abs() < 0.05, "{like} m cells for two like bores, {named} m for the smaller one");
    }

    /// A slot is measured by its width, a square by its side and a disc by its diameter; a
    /// pinhole beside them does not count, and a throat along the passage does.
    #[test]
    fn openings_are_measured_across_their_narrow_side() {
        let grid = Grid { origin: [0.0; 3], spacing: 1.0, cells: [3, 60, 30] };
        let open = |test: &dyn Fn([usize; 3]) -> bool| -> Vec<bool> { (0..grid.len()).map(|c| test(grid.coords(c))).collect() };
        let slot = open(&|[_, y, z]| (5..45).contains(&y) && (10..14).contains(&z));
        assert_eq!(openings(&grid, 0, 0, &slot), [Opening { cells: 160, width: 4 }]);
        assert!((openings(&grid, 0, 0, &slot)[0].size(0.5) - 2.5).abs() < 1e-12);
        let disc = open(&|[_, y, z]| {
            let (dy, dz) = (y as f64 + 0.5 - 15.0, z as f64 + 0.5 - 15.0);
            dy * dy + dz * dz < 100.0
        });
        assert!((openings(&grid, 0, 0, &disc)[0].size(1.0) / 20.0 - 1.0).abs() < 0.02);
        let with_pinhole = open(&|[x, y, z]| slot[grid.index([x, y, z])] || (y, z) == (50, 25));
        assert_eq!(openings(&grid, 0, 0, &with_pinhole).len(), 1);
        let two = open(&|[x, y, z]| slot[grid.index([x, y, z])] || ((50..52).contains(&y) && (10..25).contains(&z)));
        assert_eq!(openings(&grid, 0, 0, &two).len(), 2);
        let p = CfdParams::of(&duct_job()).unwrap();
        assert_eq!(narrowest(&grid, &p, &slot), Some(4));
        assert_eq!(narrowest(&grid, &p, &two), Some(2));
        let throat = open(&|[x, y, z]| slot[grid.index([x, y, z])] && (x != 1 || z < 13));
        assert_eq!(narrowest(&grid, &p, &throat), Some(3));
        // A bend from X_MIN to Y_MAX, 12 cells deep: its leg to the outlet is 4 cells wide, and
        // the layers beside that leg and past it are not across the flow.
        let grid = Grid { origin: [0.0; 3], spacing: 1.0, cells: [40, 40, 12] };
        let bend = |leg: usize, spur: bool| -> Vec<bool> {
            (0..grid.len())
                .map(|c| {
                    let [x, y, _] = grid.coords(c);
                    (y < 12 && x < 20 + leg) || (20..20 + leg).contains(&x) || (spur && y == 0)
                })
                .collect()
        };
        let mut p = p;
        (p.inlet, p.outlet) = (BoxFace::XMin, BoxFace::YMax);
        assert_eq!(narrowest(&grid, &p, &bend(4, false)), Some(4));
        assert_eq!(narrowest(&grid, &p, &bend(14, false)), Some(12));
        assert_eq!(narrowest(&grid, &p, &bend(14, true)), Some(12));
    }

    /// A passage that carries less or more than the study's flow says so, by how much.
    #[test]
    fn a_passage_short_of_its_flow_is_reported() {
        assert!(flow_warning(1.0, Some((0.74, 0.76))).unwrap().contains("carries 75 % of the flow"));
        assert!(flow_warning(1.0, Some((1.2, 1.2))).unwrap().contains("carries 120 %"));
        assert!(flow_warning(1.0, Some((-1.2, -1.0))).unwrap().contains("unstable"));
        assert_eq!(flow_warning(1.0, Some((0.99, 0.98))), None);
        assert_eq!(flow_warning(0.0, Some((0.0, 0.0))), None);
        assert_eq!(flow_warning(1.0, None), None);
    }

    /// An air volume of two touching bodies has no one surface for its walls, so walls between
    /// cell faces stay stepped, which is reported; on cell faces the steps are exact.
    #[test]
    fn stepped_walls_of_an_air_volume_are_reported() {
        let warned = |second: [f64; 3], cell: f64| {
            let mut job = duct_job();
            job.bodies = vec![passage("First", [0.0; 3]), passage("Second", second)];
            set(&mut job.analysis, |p| {
                *p.cell = cell;
                *p.steps = 60;
            });
            let out = solve(&job).unwrap();
            out.summary.warnings.iter().any(|w| w.contains("follow the cells in steps"))
        };
        assert!(!warned([40.0, 0.0, 0.0], 0.00125));
        assert!(warned([40.0, 0.0, 0.0], 0.0013));
        // The second body's walls alone are off the cells: 0.6 mm to the side.
        assert!(warned([40.0, 0.6, 0.0], 0.00125));
    }

    #[test]
    fn the_inlet_line_reads_one_step_before_its_first_value() {
        assert!((line_before(&[9.0, 8.0, 7.0, 6.0, 5.0]) - 10.0).abs() < 1e-12);
        assert!((line_before(&[3.0]) - 3.0).abs() < 1e-12);
        assert!(line_before(&[]).abs() < 1e-12);
    }

    /// What the results say of their own accuracy: a wind tunnel names its cells and its walls, a
    /// turbulent duct and one on coarse cells say their pressure drop is not to be trusted, and
    /// a slow flow in a fine duct says none of it.
    #[test]
    fn results_say_how_far_to_trust_them() {
        let warnings = |job: &WireJob| solve(job).unwrap().summary.warnings;
        let has = |w: &[String], text: &str| w.iter().any(|x| x.contains(text));
        let mut tunnel = heated_block_job();
        set(&mut tunnel.analysis, |p| {
            *p.velocity = 0.05;
            *p.cell = 0.004;
            *p.steps = 60;
        });
        let w = warnings(&tunnel);
        assert!(has(&w, "Drag accuracy: 13 cells across the body, in a wind tunnel") && has(&w, "Use a cell size of 1.66 mm or less"), "{w:?}");
        let block = |y: f64| translate_geometry(crate::build_box_geometry_mm(20.0, 20.0, 20.0), [0.0, y, 0.0]);
        tunnel.bodies = vec![wire_body("Left", block(0.0)), wire_body("Right", block(0.0215))];
        let w = warnings(&tunnel);
        assert!(has(&w, "Unproven for several bodies apart") && has(&w, "narrowest gap between the bodies' surfaces, 1.5 mm, is 1.0 of"), "{w:?}");
        assert!(has(&w, "Cooling accuracy: unproven for this shape or grid"), "{w:?}");
        // A body no cell of the results lies in is refused by its name.
        tunnel.bodies =
            vec![wire_body("Left", block(0.0)), wire_body("Pin", translate_geometry(crate::build_box_geometry_mm(0.5, 0.5, 0.5), [0.0, 0.05, 0.0]))];
        let refused = solve(&tunnel).err().unwrap().to_string();
        assert!(refused.contains("body 'Pin' is thinner than one cell (4.000 mm)"), "{refused}");
        let duct = |velocity: f64| {
            let mut job = duct_job();
            set(&mut job.analysis, |p| {
                *p.velocity = velocity;
                *p.cell = 0.0025;
                *p.steps = 60;
            });
            warnings(&job)
        };
        let slow = duct(0.02);
        assert!(!has(&slow, "is turbulent") && !has(&slow, "cells are coarse"), "{slow:?}");
        let coarse = duct(0.12);
        assert!(has(&coarse, "cells are coarse for this flow (cell Reynolds number 20") && !has(&coarse, "is turbulent"), "{coarse:?}");
        assert!(!has(&slow, "narrowest place") && !has(&slow, "in steps"), "{slow:?}");
        let narrow = warnings(&bore_job(20.0, 0.02, 0.0025, 60));
        assert!(has(&narrow, "narrowest place of the passage is only 4 cells across"), "{narrow:?}");
        let turbulent = duct(3.0);
        assert!(has(&turbulent, "is turbulent") && has(&turbulent, "several times too high"), "{turbulent:?}");
        assert!(few_halfway_links("interpolated walls: 9 of 100 wall links") && !few_halfway_links("interpolated walls: 11 of 100 wall links"));
        assert!(!few_halfway_links("the density varies by 2 %"));
    }

    #[test]
    fn flow_and_heat_transfer_report_live_steps_inside_their_bands() {
        let mut job = heated_block_job();
        set(&mut job.analysis, |p| {
            *p.cell = 0.004;
            *p.steps = 300;
        });
        let (_, events) = crate::progress::capture::solve(&job);
        crate::progress::capture::band(&events, "Flow step ", FLOW_PROGRESS_LO, HEAT_PROGRESS_LO, 3);
        assert!(events.iter().any(|e| e.1.starts_with("Flow step ") && e.1.contains(" of ")), "{events:?}");
        crate::progress::capture::band(&events, "Heat transfer: ", HEAT_PROGRESS_LO, SOLVE_PROGRESS_HI, 1);
    }
}
