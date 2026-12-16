//! Phase 5A: internal and external airflow and conjugate heat transfer (CHT) on FieldCraft's
//! D3Q19 lattice Boltzmann solver ([`fieldcraft_lbm::solve_fluid`]).
//!
//! A CFD study needs no volume mesh: the CAD bodies are voxelised on a uniform grid of cubic
//! cells.
//!
//! - **External flow** (`WireFlowMode::External`): a wind-tunnel box around the bodies, padded
//!   1.5 L upstream, 3 L downstream and 1.5 L on every side (L the bodies' largest extent),
//!   snapped to whole cells. The upstream face is a uniform velocity inlet, the downstream face a
//!   convective pressure outlet, the four side faces slip walls; every body is an obstacle.
//! - **Internal flow** (`WireFlowMode::Internal`): the box is the bodies' bounding box. A body
//!   whose bore runs through it (a hollow part: fluid cells outside the body, not connected to
//!   the side faces, in the inlet layer) is an obstacle and the flow runs through its bore;
//!   otherwise the solid block is taken as the fluid volume itself (a duct's air). The mode
//!   detected is reported in a warning. The side faces are no-slip walls, and any cells the flow
//!   may not enter are blocked with box obstacles.
//! - **CHT** (`thermal_coupling`): the fluid carries heat, entering at `inlet_temp_c`; every
//!   obstacle body with a density, a conductivity and a specific heat conducts heat and
//!   generates its volume's share of `solid_heat_power_w`.
//!
//! The time step keeps the lattice Mach number below 0.15 and the relaxation times above their
//! stability floors: a flow too fast for the grid to resolve laminarly gets Smagorinsky's
//! subgrid model (with the regularised collision), and a fluid whose heat the grid cannot
//! resolve gets a raised effective conductivity; both are reported in warnings. The run stops
//! once the flow is steady (relative change below 10⁻³) or after `max_steps` time steps.
//!
//! Results:
//! - [`WireCfdSummary`]: the peak speed, the mean inlet and outlet pressures and their drop,
//!   the drag and lift on the bodies (the force the fluid exerts, along and across the flow),
//!   the Reynolds number ρ U L / μ, the temperatures (°C) and up to 16 streamlines. The forces
//!   and the inlet and outlet pressures are means over the run's second half: the weakly
//!   compressible scheme's start-up pressure waves, and eddies, make single readings swing
//!   several times the mean drag. L is the bodies' larger side extent (external flow), the
//!   duct's hydraulic diameter (a solid block taken as the fluid) or the bore's equivalent
//!   diameter (a hollow part).
//! - `surface_field.bin` (`FXSF` v2), one frame: the CAD faces, then a mid-plane slice (holding
//!   the flow axis and the box's longer side axis), with `velocity_mag` (m/s), `pressure` (Pa)
//!   and, with heat, `temperature` (°C) at every node, and zero displacements.

#![deny(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unimplemented,
    clippy::todo,
    clippy::unreachable
)]
#![forbid(unsafe_code)]

use std::collections::VecDeque;
use std::time::Instant;

use fieldcraft_lbm::voxel::{Grid, voxelise};
use fieldcraft_lbm::{FluidResult, Limits, Obstacle, StopReason, solve_fluid};
use fieldcraft_mesh::surface::{BoundarySurface, SurfaceOptions};
use fieldcraft_model::units::CELSIUS_ZERO;
use fieldcraft_model::{
    BoxFace, BoxFaces, Collision, ConductingSolid, Directional, FaceCondition, Fluid, FluidDomain, FluidThermal, Material, Model,
    Outflow, Procedure, Profile, Steady, Step, Thermal, ThermalCondition, Turbulence,
};
use fx_sim_wire::{
    FIELD_PRESSURE, FIELD_TEMPERATURE, FIELD_VELOCITY_MAG, FieldLocation, PROTOCOL_VERSION, SurfaceFrame, WireAnalysisType,
    WireCfdSummary, WireFlowAxis, WireFlowMode, WireGeometry, WireJob, WireMaterial, WireResultSummary, WireStage, WireStreamline,
    WireSurfaceField,
};

use crate::assembly::Assembly;
use crate::errors::WorkerError;
use crate::oracles::{Check, OracleResult};
use crate::{ProgressSink, SolveOutput, scalar_field, worker_info};

/// The owner named in a CFD study's input errors.
const OWNER: &str = "CFD study";
/// The fluid domain, its step and its material in the FieldCraft model.
const DOMAIN: &str = "Channel";
const STEP: &str = "Flow";
const FLUID_MATERIAL: &str = "Fluid";

/// The most cells an automatically sized grid has; the spacing grows until it fits.
const AUTO_MAX_CELLS: usize = 200_000;
/// The most cells a grid of a given cell size may have.
const MAX_CELLS: usize = 4_000_000;
/// Cells across the bodies' largest side extent (external flow) or across the duct's hydraulic
/// diameter (internal flow) when the cell size is automatic.
const EXTERNAL_CELLS_ACROSS: f64 = 12.0;
const INTERNAL_CELLS_ACROSS: f64 = 10.0;
/// The wind tunnel's padding in body lengths.
const PAD_UPSTREAM: f64 = 1.5;
const PAD_DOWNSTREAM: f64 = 3.0;
const PAD_SIDE: f64 = 1.5;
/// The fewest cells across a duct's cross-section.
const MIN_CELLS_ACROSS: usize = 3;

/// The inlet's lattice speed u Δt / Δx: the preferred one, and the bounds (Mach = u / 0.577,
/// so 0.085 is Mach 0.147).
const LATTICE_SPEED: f64 = 0.07;
const MAX_LATTICE_SPEED: f64 = 0.085;
const MIN_LATTICE_SPEED: f64 = 0.01;
/// The least τ − ½ kept for a laminar flow and for the fluid's heat (FieldCraft refuses below
/// 0.005).
const TAU_MARGIN: f64 = 0.006;
/// The least τ − ½ with the subgrid model (FieldCraft refuses below 0.0001).
const TAU_MARGIN_TURBULENT: f64 = 0.0002;
/// Smagorinsky's constant (Lilly's value) and the turbulent Prandtl number.
const SMAGORINSKY: f64 = 0.17;
const TURBULENT_PRANDTL: f64 = 0.9;
/// The steady-state rule's relative change.
const STEADY_TOLERANCE: f64 = 1e-3;
/// The frames the solve writes after the initial field: the pressures are averaged over those
/// in the run's second half, where start-up pressure waves have mostly left.
const FRAMES: u32 = 8;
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

/// A CFD study's inputs, read from [`WireAnalysisType::CfdFlow`].
#[derive(Debug, Clone, Copy)]
struct CfdParams {
    mode: WireFlowMode,
    axis: WireFlowAxis,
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
            } => Ok(CfdParams {
                mode,
                axis: flow_axis,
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
                return bad(format!("the inlet temperature must be −273.15 to 5000 °C, got {}", self.inlet_temp_c), "Give the inlet temperature in °C.");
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
}

/// One CAD body as the lattice sees it.
struct Body<'a> {
    /// `Part{i}` in the FieldCraft model.
    name: String,
    surface: BoundarySurface,
    faces: Vec<String>,
    exact: Vec<Option<fieldcraft_mesh::tet::geometry::AnalyticSurface>>,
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

/// The grid for the study: the given cell size, or one sized from the bodies (then grown until
/// the grid has at most [`AUTO_MAX_CELLS`] cells).
fn plan_grid(p: &CfdParams, lo: [f64; 3], hi: [f64; 3]) -> Result<(Plan, f64), WorkerError> {
    let axis = p.axis.axis();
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
    let (length, cells_across, pad) = match p.mode {
        WireFlowMode::External => {
            let reference = ext.iter().copied().fold(0.0, f64::max);
            let (up, down) = (PAD_UPSTREAM * reference, PAD_DOWNSTREAM * reference);
            let flow = if p.axis.sign() > 0.0 { [up, down] } else { [down, up] };
            let mut pad = [[PAD_SIDE * reference; 2]; 3];
            pad[axis] = flow;
            (e1.max(e2), EXTERNAL_CELLS_ACROSS, pad)
        }
        WireFlowMode::Internal => (2.0 * e1 * e2 / (e1 + e2), INTERNAL_CELLS_ACROSS, [[0.0; 2]; 3]),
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
        let mut h = length / cells_across;
        let mut plan = plan_box(lo, hi, h, pad);
        for _ in 0..32 {
            if plan.total() <= AUTO_MAX_CELLS {
                break;
            }
            h *= (plan.total() as f64 / AUTO_MAX_CELLS as f64).cbrt().max(1.01);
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

/// The lattice's time step, its subgrid model and the fluid's effective conductivity.
#[derive(Debug, Clone, Copy)]
struct Lattice {
    time_step: f64,
    /// The inlet's lattice speed u Δt / Δx.
    speed: f64,
    les: bool,
    conductivity: f64,
}

/// The time step that keeps the flow stable on spacing `h`, with the warnings it implies.
fn choose_lattice(p: &CfdParams, h: f64, warnings: &mut Vec<String>) -> Result<Lattice, WorkerError> {
    let nu = p.kinematic_viscosity();
    let cell_re = p.velocity * h / nu;
    // τ⁺ − ½ = 3 ν Δt / Δx² = 3 u_lat / Re_cell.
    let laminar_need = TAU_MARGIN * cell_re / 3.0;
    let turbulent_need = TAU_MARGIN_TURBULENT * cell_re / 3.0;
    let preferred = (cell_re / 6.0).clamp(MIN_LATTICE_SPEED, LATTICE_SPEED);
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
    let time_step = speed * h / p.velocity;
    let mut conductivity = p.conductivity;
    if p.thermal {
        let rho_c = p.density * p.specific_heat;
        let alpha = p.conductivity / rho_c;
        let tau_t = 4.0 * alpha * time_step / (h * h);
        if tau_t < TAU_MARGIN {
            let floor = TAU_MARGIN * h * h / (4.0 * time_step) * rho_c * 1.001;
            warnings.push(format!(
                "The grid cannot resolve the fluid's heat transport at this speed (cell Péclet number {:.0}); the fluid's conductivity was raised {:.2}× to {floor:.4} W/(m·K) for stability, which spreads heat more than the real fluid would",
                p.velocity * h / alpha,
                floor / p.conductivity
            ));
            conductivity = floor;
        }
    }
    Ok(Lattice { time_step, speed, les, conductivity })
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

/// The cells of the inlet (`max == false`) or outlet layer along `axis`.
fn layer_index(grid: &Grid, axis: usize, sign: f64, outlet: bool) -> usize {
    let last = grid.cells[axis].saturating_sub(1);
    if (sign > 0.0) != outlet { 0 } else { last }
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

/// Whether cell `c` is on one of the faces across the flow.
fn on_side(grid: &Grid, c: usize, axis: usize) -> bool {
    let ijk = grid.coords(c);
    transverse(axis).iter().any(|a| ijk[*a] == 0 || ijk[*a] + 1 == grid.cells[*a])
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
    /// The length of the Reynolds number.
    length: f64,
}

/// Solve a CFD study.
pub fn solve_cfd_job(job: &WireJob, progress: ProgressSink<'_>) -> Result<SolveOutput, WorkerError> {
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
    if !job.loads.is_empty() || !job.constraints.is_empty() {
        warnings.push("Loads and supports do not act in a CFD study and are ignored".to_string());
    }
    if !p.thermal && p.power > 0.0 {
        warnings.push("The solid heat power acts only with thermal coupling and is ignored".to_string());
    }

    let mesh_start = Instant::now();
    progress(WireStage::Meshing, "Voxelising the bodies", 0.12);
    let (bodies, lo, hi) = bodies(&asm)?;
    let (plan, length) = plan_grid(&p, lo, hi)?;
    let lattice = choose_lattice(&p, plan.spacing, &mut warnings)?;
    let built = build_model(&p, &plan, bodies, length, &lattice, &mut warnings)?;
    let mesh_elapsed_ms = mesh_start.elapsed().as_millis() as u64;

    progress(WireStage::Solving, "Solving the flow (lattice Boltzmann)", 0.3);
    let solve_start = Instant::now();
    let result = solve_fluid(&built.model, Some(STEP), &built.obstacles, &Limits::default()).map_err(lbm_error)?;
    let solve_elapsed_ms = solve_start.elapsed().as_millis() as u64;

    progress(WireStage::WritingResults, "Writing the flow results", 0.9);
    let post = post_process(&p, &plan, &built, &result)?;
    for w in &result.warnings {
        if !warnings.contains(w) {
            warnings.push(w.clone());
        }
    }
    let surface_field = surface_field(&p, &asm.geometry, &result, &post)?;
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
        volume_field_file: None,
        topology: None,
        drop_test: None,
        psd: None,
        cfd: Some(post.summary),
    };
    progress(WireStage::WritingResults, "Flow results ready", 1.0);
    Ok(SolveOutput { summary, surface_field, volume_vtu: None, volume_field: None })
}

/// Voxelise the bodies, decide the layout and build the FieldCraft model and its obstacles.
fn build_model(
    p: &CfdParams,
    plan: &Plan,
    bodies: Vec<Body<'_>>,
    length: f64,
    lattice: &Lattice,
    warnings: &mut Vec<String>,
) -> Result<Built, WorkerError> {
    let grid = plan.grid();
    let n = grid.len();
    let axis = p.axis.axis();
    let sign = p.axis.sign();
    let mut inside = vec![false; n];
    for b in &bodies {
        let mut mine = vec![false; n];
        let marked = voxelise(&b.surface, &grid, &mut mine).map_err(lbm_error)?;
        if marked == 0 {
            return Err(WorkerError::invalid_hint(
                Some("geometry"),
                format!("a body is thinner than one cell ({:.3} mm) and would not block the flow", plan.spacing * 1e3),
                "Give a smaller cell size.",
            ));
        }
        for (all, m) in inside.iter_mut().zip(&mine) {
            *all |= *m;
        }
    }

    // The layout, the cells the flow may not enter (besides the CAD obstacles) and the fluid.
    let inlet = layer_index(&grid, axis, sign, false);
    let outlet = layer_index(&grid, axis, sign, true);
    let outside: Vec<bool> = inside.iter().map(|i| !i).collect();
    let (layout, blocked, fluid) = match p.mode {
        WireFlowMode::External => (Layout::External, vec![false; n], outside),
        WireFlowMode::Internal => {
            let exterior = flood(&grid, &outside, (0..n).filter(|c| on_side(&grid, *c, axis)));
            let bore: Vec<bool> = outside.iter().zip(&exterior).map(|(o, e)| *o && !e).collect();
            let hollow = (0..n).any(|c| bore[c] && in_layer(&grid, c, axis, inlet));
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
    let from_inlet = flood(&grid, &fluid, (0..n).filter(|c| in_layer(&grid, *c, axis, inlet)));
    if !(0..n).any(|c| from_inlet[c] && in_layer(&grid, c, axis, outlet)) {
        return Err(WorkerError::invalid_hint(
            Some(OWNER),
            "no fluid path joins the inlet to the outlet",
            "Check the flow direction, or give a smaller cell size so the passage is resolved.",
        ));
    }

    // Obstacles: the CAD bodies (unless they are the fluid), then the blocking boxes.
    let mut obstacles = Vec::new();
    let mut names = Vec::new();
    let mut conducting = Vec::new();
    let mut solids = Vec::new();
    let mut model = Model::default();
    if layout != Layout::FluidVolume {
        let total_volume: f64 = bodies.iter().map(|b| b.volume.abs()).sum();
        for (i, b) in bodies.into_iter().enumerate() {
            if p.thermal {
                match solid_properties(b.material) {
                    Some((density, k, c)) => {
                        let material = format!("Solid{i}");
                        model.add_material(
                            &material,
                            Material {
                                density: Some(density),
                                thermal: Some(Thermal { conductivity: Some(Directional::Isotropic(k)), specific_heat: Some(c), ..Thermal::default() }),
                                ..Material::default()
                            },
                        )?;
                        let share = if total_volume > 0.0 { b.volume.abs() / total_volume } else { 0.0 };
                        solids.push(ConductingSolid { body: b.name.clone(), material, power: p.power * share, limit: None, radiation: None });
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
            let exact = if layout == Layout::External { b.exact } else { Vec::new() };
            obstacles.push(Obstacle { body: b.name, surface: b.surface, faces: b.faces, exact });
        }
    } else if p.thermal && p.power > 0.0 {
        warnings.push("Internal flow through the part's own volume has no solid to heat; the solid heat power is ignored".to_string());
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

    // The fluid and its box.
    model.add_material(
        FLUID_MATERIAL,
        Material {
            density: Some(p.density),
            fluid: Some(Fluid::Newtonian { viscosity: p.viscosity }),
            thermal: p.thermal.then(|| Thermal {
                conductivity: Some(Directional::Isotropic(lattice.conductivity)),
                specific_heat: Some(p.specific_heat),
                ..Thermal::default()
            }),
            ..Material::default()
        },
    )?;
    let dir = p.axis.unit();
    let velocity = dir.map(|d| d * p.velocity);
    let inlet_face = BoxFace::of(axis, sign < 0.0);
    let outlet_face = BoxFace::of(axis, sign > 0.0);
    let side = if layout == Layout::External { FaceCondition::Slip {} } else { FaceCondition::Wall {} };
    let mut faces = BoxFaces { x_min: side, x_max: side, y_min: side, y_max: side, z_min: side, z_max: side };
    *faces.get_mut(inlet_face) = FaceCondition::Velocity { velocity, profile: Profile::Uniform };
    *faces.get_mut(outlet_face) = FaceCondition::Pressure { pressure: p.outlet_pressure, outflow: Outflow::Convective, sigma: None };
    let thermal = p.thermal.then(|| {
        let inlet_k = p.inlet_temp_c + CELSIUS_ZERO;
        let mut t = FluidThermal { initial_temperature: inlet_k, solids, ..FluidThermal::default() };
        *t.faces.get_mut(inlet_face) = ThermalCondition::Temperature { value: inlet_k };
        t
    });
    let domain = FluidDomain {
        material: FLUID_MATERIAL.into(),
        min: plan.min,
        max: plan.max,
        spacing: h,
        faces,
        obstacles: names,
        surfaces: Vec::new(),
        initial_velocity: velocity,
        acceleration: [0.0; 3],
        tolerance: None,
        thermal,
        porous: Vec::new(),
        fans: Vec::new(),
        actuator_disks: Vec::new(),
        baffles: Vec::new(),
        free_surface: None,
        layers: Vec::new(),
        refinement: Vec::new(),
    };
    model.add_fluid_domain(DOMAIN, domain)?;
    let (collision, turbulence) = if lattice.les {
        (
            Some(Collision::Regularized),
            Some(Turbulence::Smagorinsky { constant: SMAGORINSKY, prandtl: TURBULENT_PRANDTL, van_driest: None, wall_model: None }),
        )
    } else {
        (None, None)
    };
    let procedure = Procedure::Fluid {
        domain: DOMAIN.into(),
        end_time: None,
        steps: Some(u64::from(p.max_steps)),
        time_step: Some(lattice.time_step),
        frames: FRAMES,
        magic: None,
        sigma: None,
        collision,
        turbulence,
        steady: Some(Steady { monitors: Vec::new(), tolerance: STEADY_TOLERANCE, window: None, min_time: None, divergence: None, averaging: None }),
        walls: Default::default(),
        inlet_ramp: None,
        trace_bulk_one: false,
    };
    model.add_step(Step::new(STEP, procedure), None)?;

    let length = match layout {
        Layout::Hollow => {
            // The bore's equivalent diameter, from its middle cross-section.
            let mid = grid.cells[axis] / 2;
            let cells = (0..n).filter(|c| fluid[*c] && in_layer(&grid, *c, axis, mid)).count();
            2.0 * (cells as f64 * h * h / std::f64::consts::PI).sqrt()
        }
        Layout::External | Layout::FluidVolume => length,
    };
    if lattice.speed > LATTICE_SPEED + 1e-9 {
        warnings.push(format!("The lattice Mach number is {:.3}: compressibility errors of a few percent are possible", lattice.speed / 3f64.sqrt().recip()));
    }
    Ok(Built { model, obstacles, layout, conducting, length })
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

/// The summary of a solved flow.
fn post_process(p: &CfdParams, plan: &Plan, built: &Built, result: &FluidResult) -> Result<Post, WorkerError> {
    let frame_index = result.frames.len().checked_sub(1).ok_or_else(|| WorkerError::Internal("the flow solve wrote no frame".into()))?;
    let frame = result.frames.get(frame_index).ok_or_else(|| WorkerError::Internal("the flow solve wrote no frame".into()))?;
    let reason = result.steady.as_ref().map(|s| s.reason);
    let hint = "Give a smaller cell size or a slower inlet velocity.";
    if reason == Some(StopReason::Diverged) || frame.velocity.iter().any(|v| !v.iter().all(|x| x.is_finite())) {
        return Err(WorkerError::NotConverged { message: format!("the flow diverged before it became steady. {hint}") });
    }
    let grid = &result.grid;
    let n = grid.len();
    let fluid: Vec<bool> = (0..n).map(|c| !result.solid.get(c).copied().unwrap_or(true)).collect();
    let fluid_cells = fluid.iter().filter(|f| **f).count();
    let mut conducting = vec![false; n];
    for s in &result.solids {
        for c in &s.cells {
            if let Some(x) = conducting.get_mut(*c as usize) {
                *x = true;
            }
        }
    }

    // The peak speed, leaving out the inlet and outlet layers (a pressure outlet's layer).
    let speed = |c: usize| frame.velocity.get(c).map_or(0.0, |v| speed_of(*v));
    let interior = (0..n).filter(|c| fluid[*c] && !result.in_open_layer(*c)).map(speed).fold(0.0, f64::max);
    let max_velocity = if interior > 0.0 { interior } else { (0..n).filter(|c| fluid[*c]).map(speed).fold(0.0, f64::max) };

    let axis = p.axis.axis();
    let sign = p.axis.sign();
    // The mean pressure of the inlet and outlet layers, averaged over the frames of the run's
    // second half (the weakly compressible scheme's start-up pressure waves ring for a while).
    let late: Vec<&fieldcraft_lbm::Frame> = result.frames.iter().filter(|f| f.time >= 0.5 * frame.time).collect();
    let mean_pressure = |index: usize| {
        let cells: Vec<usize> = (0..n).filter(|c| fluid[*c] && in_layer(grid, *c, axis, index)).collect();
        let (sum, count) = late
            .iter()
            .flat_map(|f| cells.iter().filter_map(|c| f.pressure.get(*c)))
            .fold((0.0, 0usize), |(s, k), v| (s + f64::from(*v), k + 1));
        if count > 0 { sum / count as f64 } else { 0.0 }
    };
    let inlet_p = mean_pressure(layer_index(grid, axis, sign, false));
    let outlet_p = mean_pressure(layer_index(grid, axis, sign, true));

    // The force the fluid exerts on the bodies (external) or on every wall (internal), averaged
    // over the run's second half: start-up pressure waves and eddies make single readings swing
    // well beyond the mean.
    let open = [BOX_FACES.get(BoxFace::of(axis, false).index()), BOX_FACES.get(BoxFace::of(axis, true).index())];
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
    let dir = p.axis.unit();
    let drag = dot(total, dir);
    let lift = norm(sub(total, dir.map(|d| d * drag)));

    let (min_t, max_t, max_solid) = if p.thermal {
        let kelvin = result.temperatures(frame);
        let t = |c: usize| kelvin.get(c).map(|k| k - CELSIUS_ZERO);
        let range = (0..n).filter(|c| fluid[*c] || conducting[*c]).filter_map(t).fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| (lo.min(v), hi.max(v)));
        let solid = (0..n).filter(|c| conducting[*c]).filter_map(t).fold(f64::NEG_INFINITY, f64::max);
        (
            range.0.is_finite().then_some(range.0),
            range.1.is_finite().then_some(range.1),
            (!built.conducting.is_empty() && solid.is_finite()).then_some(solid),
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
        reynolds_number: p.density * p.velocity * built.length / p.viscosity,
        min_temperature_c: min_t,
        max_temperature_c: max_t,
        max_solid_temperature_c: max_solid,
        streamlines,
    };
    Ok(Post { summary, fluid_cells, fluid, conducting, frame: frame_index })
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
        if *w > 0.0 && keep.get(*c).copied().unwrap_or(false) && let Some(v) = value(*c) {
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
    let axis = p.axis.axis();
    let sign = p.axis.sign();
    let [t1, t2] = transverse(axis);
    let inlet = if sign > 0.0 { plan.min[axis] } else { plan.max[axis] };
    let length = plan.max[axis] - plan.min[axis];
    let ds = STREAMLINE_STEP * h;
    let stride = ((length / (ds * (STREAMLINE_POINTS - 1) as f64)).ceil() as usize).max(1);
    let stall = STREAMLINE_STALL * p.velocity;
    let at = |s: usize, a: usize| {
        let share = (1.0 - STREAMLINE_SPAN) / 2.0 + STREAMLINE_SPAN * s as f64 / (SEEDS_PER_SIDE - 1) as f64;
        plan.min[a] + share * (plan.max[a] - plan.min[a])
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
fn surface_field(p: &CfdParams, cad: &WireGeometry, result: &FluidResult, post: &Post) -> Result<WireSurfaceField, WorkerError> {
    let frame = result.frames.get(post.frame).ok_or_else(|| WorkerError::Internal("the flow solve wrote no frame".into()))?;
    let grid = &result.grid;
    let kelvin = if p.thermal { result.temperatures(frame) } else { Vec::new() };
    let celsius = |c: usize| kelvin.get(c).map(|k| k - CELSIUS_ZERO);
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
    // shorter one.
    let axis = p.axis.axis();
    let [t1, t2] = transverse(axis);
    let (wide, normal) = if grid.cells[t2] > grid.cells[t1] { (t2, t1) } else { (t1, t2) };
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
        frames: vec![SurfaceFrame { label, displacements_m: vec![[0.0; 3]; positions.len()], max_displacement_m: 0.0, fields }],
    })
}

// ---------------------------------------------------------------- Gate 15 oracles

/// Gate 15 (1): the duct, 100 × 20 × 20 mm along +X, its block taken as the air.
pub const DUCT_MM: [f64; 3] = [100.0, 20.0, 20.0];
pub const DUCT_VELOCITY: f64 = 0.1;
pub const DUCT_CELL_M: f64 = 0.002;
pub const DUCT_STEPS: u32 = 2000;
/// Gate 15 (2): a 20 mm aluminium cube in a 2 m/s stream at 20 °C, generating 5 W.
pub const BLOCK_MM: f64 = 20.0;
pub const BLOCK_VELOCITY: f64 = 2.0;
pub const BLOCK_POWER_W: f64 = 5.0;
pub const BLOCK_INLET_C: f64 = 20.0;
pub const BLOCK_STEPS: u32 = 1500;

/// Air at 20 °C, flowing along +X at `velocity`.
fn air_flow(mode: WireFlowMode, velocity: f64, cell_size_m: f64, max_steps: u32, thermal: bool, power: f64) -> WireAnalysisType {
    WireAnalysisType::CfdFlow {
        mode,
        flow_axis: WireFlowAxis::PlusX,
        inlet_velocity_m_s: velocity,
        outlet_pressure_pa: 0.0,
        fluid_density_kg_m3: 1.204,
        fluid_viscosity_pa_s: 1.825e-5,
        fluid_conductivity_w_m_k: 0.0257,
        fluid_specific_heat_j_kg_k: 1007.0,
        cell_size_m,
        max_steps,
        thermal_coupling: thermal,
        inlet_temp_c: BLOCK_INLET_C,
        solid_heat_power_w: power,
        turbulence: false,
    }
}

/// Gate 15 (1)'s job: internal flow through the duct's own volume.
pub fn duct_job() -> WireJob {
    let [lx, ly, lz] = DUCT_MM;
    let mut job = crate::oracles::job("oracle-cfd-duct", crate::build_box_geometry_mm(lx, ly, lz), crate::oracles::mesh(0.004), Vec::new(), Vec::new());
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

/// Whether the `FXSF` field round-trips and its frame has every named field.
fn fxsf_has(out: &SolveOutput, names: &[&str]) -> OracleResult<bool> {
    let surface = WireSurfaceField::from_bytes(&out.surface_field.to_bytes()?)?;
    let nodes = surface.positions_m.len();
    Ok(surface.frames.len() == 1
        && surface.face_names.last().is_some_and(|n| n == SLICE_FACE)
        && surface.frames.iter().all(|f| {
            f.displacements_m.len() == nodes
                && names.iter().all(|name| f.fields.iter().any(|x| x.name == *name && x.values.len() == nodes && x.values.iter().all(|v| v.is_finite())))
        }))
}

/// Gate 15 (1): the duct's pressure drop, its peak speed against the developing square-duct
/// profile (the fully developed peak is 2.096 U), the Reynolds number on the hydraulic diameter
/// and the streamlines and `FXSF` round trip.
pub fn cfd_duct_oracle() -> OracleResult<Vec<Check>> {
    let out = crate::SimBackend::solve(&crate::FieldCraftBackend, &duct_job(), &mut crate::no_progress())?;
    let c = out.summary.cfd.as_ref().ok_or("the CFD study wrote no CFD summary")?;
    let re = 1.204 * DUCT_VELOCITY * 0.02 / 1.825e-5;
    let fxsf = fxsf_has(&out, &[FIELD_VELOCITY_MAG, FIELD_PRESSURE])?;
    Ok(vec![
        Check::at_least("pressure drop inlet → outlet (Pa) > 0", c.pressure_drop_pa, 1e-6),
        Check::at_least("peak speed / U ≥ 1.4 (developing duct flow)", c.max_velocity_m_s / DUCT_VELOCITY, 1.4),
        Check::at_most("peak speed / U ≤ 2.3 (fully developed 2.096)", c.max_velocity_m_s / DUCT_VELOCITY, 2.3),
        Check::new("Reynolds number ρ U D_h / μ = 131.9", c.reynolds_number, re, 1e-9),
        Check::at_least("streamlines traced", c.streamlines.len() as f64, 1.0),
        Check::new("FXSF v2 velocity_mag + pressure decode", f64::from(u8::from(fxsf)), 1.0, 0.0),
    ])
}

/// Gate 15 (2): the heated cube's drag (and its drag coefficient's plausibility), its peak
/// temperature above the inlet's and the streamlines and `FXSF` round trip with temperature.
pub fn cfd_heated_block_oracle() -> OracleResult<Vec<Check>> {
    let out = crate::SimBackend::solve(&crate::FieldCraftBackend, &heated_block_job(), &mut crate::no_progress())?;
    let c = out.summary.cfd.as_ref().ok_or("the CFD study wrote no CFD summary")?;
    let side = BLOCK_MM * 1e-3;
    let cd = c.drag_force_n / (0.5 * 1.204 * BLOCK_VELOCITY * BLOCK_VELOCITY * side * side);
    let solid = c.max_solid_temperature_c.ok_or("the heated cube has no solid temperature")?;
    let hottest = c.max_temperature_c.ok_or("the flow has no temperature")?;
    let fxsf = fxsf_has(&out, &[FIELD_VELOCITY_MAG, FIELD_PRESSURE, FIELD_TEMPERATURE])?;
    Ok(vec![
        Check::at_least("drag on the cube (N) > 0", c.drag_force_n, 1e-9),
        Check::at_least("drag coefficient ≥ 0.3 (a cube's is about 1.05)", cd, 0.3),
        Check::at_most("drag coefficient ≤ 3", cd, 3.0),
        Check::at_least("peak solid temperature (°C) > 20.5", solid, 20.5),
        Check::at_most("peak solid temperature (°C) < 500", solid, 500.0),
        Check::at_least("peak temperature (°C) > inlet 20", hottest, BLOCK_INLET_C + 1e-6),
        Check::at_least("streamlines traced", c.streamlines.len() as f64, 1.0),
        Check::new("FXSF v2 velocity_mag + pressure + temperature decode", f64::from(u8::from(fxsf)), 1.0, 0.0),
    ])
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;
    use crate::{FieldCraftBackend, SimBackend, build_box_geometry_mm, no_progress, translate_geometry};
    use fx_sim_wire::{WireBody, WireErrorCode, WireShellSection};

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
            ("conductivity", Box::new(|p| {
                *p.thermal = true;
                *p.conductivity = 0.0;
            })),
            ("inlet temperature", Box::new(|p| {
                *p.thermal = true;
                *p.inlet_c = -300.0;
            })),
            ("heat power", Box::new(|p| {
                *p.thermal = true;
                *p.power = -1.0;
            })),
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
        let (plan, length) = plan_grid(&p, [0.0; 3], [0.02; 3]).unwrap();
        assert!((length - 0.02).abs() < 1e-15);
        assert_eq!(plan.cells, [66, 48, 48]);
        let h = plan.spacing;
        for a in 0..3 {
            let n = (plan.max[a] - plan.min[a]) / h;
            assert!((n - plan.cells[a] as f64).abs() < 1e-6, "axis {a}: {n} cells");
            // The cube's faces sit on cell faces.
            let k = (0.0 - plan.min[a]) / h;
            assert!((k - k.round()).abs() < 1e-6, "axis {a}: {k}");
        }
        // 1.5 L upstream, 3 L downstream along +X.
        assert!((plan.min[0] + 0.03).abs() < 1e-9 && (plan.max[0] - 0.08).abs() < 1e-9, "{plan:?}");
        // Flowing along −Y swaps the padding.
        let mut q = p;
        q.axis = WireFlowAxis::MinusY;
        let (plan, _) = plan_grid(&q, [0.0; 3], [0.02; 3]).unwrap();
        assert!((plan.max[1] - 0.05).abs() < 1e-9 && (plan.min[1] + 0.06).abs() < 1e-9, "{plan:?}");
    }

    #[test]
    fn a_fast_flow_gets_a_subgrid_model_and_a_heat_floor() {
        let p = CfdParams::of(&heated_block_job()).unwrap();
        let mut warnings = Vec::new();
        let h = 0.02 / 12.0;
        let l = choose_lattice(&p, h, &mut warnings).unwrap();
        assert!(l.les);
        assert!(l.speed <= MAX_LATTICE_SPEED && l.speed > 0.0);
        let nu = p.kinematic_viscosity();
        assert!(3.0 * nu * l.time_step / (h * h) >= TAU_MARGIN_TURBULENT);
        let alpha = l.conductivity / (p.density * p.specific_heat);
        assert!(4.0 * alpha * l.time_step / (h * h) >= TAU_MARGIN);
        assert!(l.conductivity > p.conductivity);
        assert_eq!(warnings.len(), 2, "{warnings:?}");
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

    #[test]
    fn a_flow_along_minus_z_writes_its_fields_and_slice() {
        let mut job = heated_block_job();
        set(&mut job.analysis, |p| {
            *p.axis = WireFlowAxis::MinusZ;
            *p.cell = 0.004;
            *p.steps = 60;
        });
        let out = solve(&job).unwrap();
        let c = out.summary.cfd.as_ref().unwrap();
        assert_eq!(c.grid_dims[2], 8 + 5 + 15);
        let field = WireSurfaceField::from_bytes(&out.surface_field.to_bytes().unwrap()).unwrap();
        assert_eq!(field.face_names.last().map(String::as_str), Some(SLICE_FACE));
        let frame = field.frames.first().unwrap();
        for name in [FIELD_VELOCITY_MAG, FIELD_PRESSURE, FIELD_TEMPERATURE] {
            let f = frame.fields.iter().find(|f| f.name == name).unwrap();
            assert_eq!(f.values.len(), field.positions_m.len());
            assert!(f.values.iter().all(|v| v.is_finite()));
        }
        assert!(out.summary.volume_field_file.is_none() && out.volume_field.is_none());
        assert!(frame.displacements_m.iter().all(|d| *d == [0.0; 3]));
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
}
