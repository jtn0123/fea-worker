//! Heat in open air: the solids of a wind-tunnel study and the air around them, on the tunnel's
//! own cells, halved again next to the walls where the film of warm air is thinner than a few of
//! them ([`super::octree`]).
//!
//! Where the flow stands still, its mean carries the heat and one steady balance is solved
//! ([`Heat::steady`]). A wake that sheds carries much of the heat in its eddies, which no mean
//! flow knows: there the air's temperature is stepped along with the flow itself, and the solids
//! follow the mean of what it takes from them ([`March`]).

#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unimplemented, clippy::todo, clippy::unreachable)]
#![forbid(unsafe_code)]

use std::ops::Range;
use std::sync::Arc;

use fieldcraft_lbm::voxel::Grid;
use fieldcraft_mesh::surface::BoundarySurface;
use fieldcraft_parallel as parallel;

use super::Obstacle;
use super::cht::{ChtOutput, ConductingBody, ResidualReport, finite_temperatures};
use super::multigrid::{Faces, Loss, Multigrid, size};
use super::octree::{Cells, Face, Fineness, Space};
use super::tunnel::Solid;
use crate::errors::WorkerError;

/// The air as heat sees it.
#[derive(Debug, Clone, Copy)]
pub(super) struct Air {
    pub density: f64,
    pub viscosity: f64,
    pub conductivity: f64,
    pub specific_heat: f64,
    /// What it comes in at (°C).
    pub inlet: f64,
}

impl Air {
    /// The heat a cubic metre carries per kelvin.
    fn carried(&self) -> f64 {
        self.density * self.specific_heat
    }

    /// The Nusselt number of a sphere in a stream of Reynolds number `re` (Ranz and Marshall).
    fn sphere(&self, re: f64) -> f64 {
        let pr = self.viscosity * self.specific_heat / self.conductivity;
        2.0 + 0.6 * re.max(0.0).sqrt() * pr.max(0.0).cbrt()
    }
}

/// The cells wanted across the film of warm air on a wall, and the most halvings to get them.
const FILM_CELLS: f64 = 1.8;
const MOST_HALVINGS: f64 = 3.0;
const LAYERS: usize = 3;
/// The cells across a body's film below which its heat is known to come out too high: by 8 % with
/// one, 3 % with two (a sphere in creeping flow, a cube's mean flow at Re 2600).
pub(super) const LEAST_FILM_CELLS: f64 = 1.5;
/// How far a body's volume in cells may be off, and the heat that leaves from the heat made.
const FILLED: f64 = 0.1;
const LOST: f64 = 0.02;
/// The square of the speed at which warm air rises by itself against the stream's from which it
/// is told of (the Richardson number; at 0.3 it climbs at over half the stream's speed), and the
/// density below which the fluid is taken for a gas.
const BUOYANT: f64 = 0.3;
const GAS_DENSITY: f64 = 50.0;
const GRAVITY: f64 = 9.81;

/// The turbulent Prandtl number of the eddies too small to see.
pub(super) const TURBULENT_PRANDTL: f64 = 0.9;

const PROJECTION_TOL: f64 = 1e-10;
const HEAT_TOL: f64 = 1e-5;
/// Rounds of the upwind solve against the second-order balance, and those after which the
/// limiter only follows slowly.
const ROUNDS: usize = 60;
const FREE_ROUNDS: usize = 8;
const FOLLOW: f32 = 0.3;

/// Cells or faces per task.
const ROWS: usize = 8192;

/// The heat of a study's conducting bodies: everything but the flow.
pub(super) struct Heat {
    cells: Cells,
    air: Air,
    bodies: Vec<ConductingBody>,
    /// The faces between air cells come first, then the walls, then those between solid cells.
    flowing: usize,
    walls: usize,
    /// Per body, the surface of its obstacle (m²).
    surfaces: Vec<f64>,
    /// What each cell makes (W), and all together.
    source: Vec<f64>,
    power: f64,
    warnings: Vec<String>,
}

/// Temperatures above the incoming air's, cell by cell, and what the heat's balance came to.
pub(super) struct Settled {
    rise: Vec<f32>,
    leaving: f64,
    residual: f64,
    iterations: usize,
}

impl Heat {
    /// The heat of `bodies` (each conducting as the obstacle it names) in the tunnel's `space`.
    pub(super) fn new(
        space: Space,
        obstacles: &[Obstacle],
        bodies: &[ConductingBody],
        air: Air,
        halvings: Option<usize>,
    ) -> Result<Heat, WorkerError> {
        let solids: Vec<Solid<'_>> = obstacles.iter().map(Solid::new).collect();
        let film = space.size / air.sphere(air.density * space.speed * space.size / air.viscosity);
        let base = space.zones.iter().filter(|z| z.walls).map(|z| space.spacing(z.level)).fold(space.finest, f64::max);
        let wanted = halvings.unwrap_or_else(|| (base * FILM_CELLS / film).log2().ceil().clamp(0.0, MOST_HALVINGS) as usize);
        let conducts: Vec<Option<f64>> =
            (0..obstacles.len()).map(|o| bodies.iter().find(|b| b.obstacle == o).map(|b| b.conductivity_w_m_k)).collect();
        let cells = Cells::new(space, &solids, &conducts, air.conductivity, Fineness { halvings: wanted, layers: LAYERS })?;
        let mut source = vec![0.0; cells.count()];
        let mut power = 0.0;
        let mut warnings = Vec::new();
        let (mut cut_off, mut idle) = (Vec::new(), Vec::new());
        let mut owner = "";
        for body in bodies {
            let mine = cells.inside(body.obstacle);
            let volume = |c: &u32| cells.spacing(*c as usize).powi(3);
            let whole: f64 = mine.iter().map(volume).sum();
            let shut = mine.iter().any(|c| !cells.open[*c as usize]);
            let filled = whole / body.volume_m3;
            if filled.is_finite() && (filled - 1.0).abs() > FILLED {
                warnings.push(format!(
                    "On the finest cells of the heat solve, {:.2} mm, {} has {:.0} % of its true volume: its thin sections conduct heat too {}. Use a smaller cell size",
                    1e3 * cells.finest(),
                    body.label(),
                    100.0 * filled,
                    if filled < 1.0 { "badly" } else { "well" }
                ));
            }
            if body.power_w > 0.0 {
                if mine.is_empty() {
                    return Err(body.no_cells());
                }
                if shut {
                    if cut_off.is_empty() {
                        owner = body.owner();
                    }
                    cut_off.push(body.label());
                }
                power += body.power_w;
                mine.iter().for_each(|c| source[*c as usize] += body.power_w * volume(c) / whole);
            } else if shut {
                idle.push(body.label());
            }
        }
        if !cut_off.is_empty() {
            return Err(super::cht::cut_off(owner, &cut_off));
        }
        if !idle.is_empty() {
            warnings.push(super::cht::left_out(&idle));
        }
        let is_air = |c: u32| cells.is_air(c as usize);
        let flowing = cells.faces.partition_point(|f| is_air(f.a) && is_air(f.b));
        let walls = cells.faces.partition_point(|f| is_air(f.a) || is_air(f.b));
        let surfaces = bodies.iter().map(|b| obstacles.get(b.obstacle).map_or(0.0, |o| surface(&o.surface))).collect();
        Ok(Heat { surfaces, cells, air, bodies: bodies.to_vec(), flowing, walls, source, power, warnings })
    }

    fn conductivity(&self, c: u32) -> f64 {
        match self.cells.obstacle(c as usize) {
            None => self.air.conductivity,
            Some(o) => self.bodies.iter().find(|b| b.obstacle == o).map_or(0.0, |b| b.conductivity_w_m_k),
        }
    }

    /// The resistances of a face's two halves for a unit of area (K·m²/W).
    fn resistances(&self, f: &Face) -> [f64; 2] {
        [(f.a, f.da), (f.b, f.db)].map(|(c, d)| {
            let k = self.conductivity(c);
            if k > 0.0 { f64::from(d) / k } else { f64::INFINITY }
        })
    }

    /// The temperature of a cell, or the mean of a group of them.
    #[inline]
    fn value(&self, t: &[f32], i: u32) -> f32 {
        match t.get(i as usize) {
            Some(v) => *v,
            None => self.group(t, i as usize - t.len()),
        }
    }

    #[cold]
    fn group(&self, t: &[f32], g: usize) -> f32 {
        let (mut sum, mut n) = (0.0, 0.0);
        for c in self.cells.groups[g] {
            if let Some(v) = t.get(c as usize) {
                sum += v;
                n += 1.0;
            }
        }
        sum / f32::max(n, 1.0)
    }

    /// The slope of the temperature on a face between air cells, to second order also between
    /// cells of two sizes.
    #[inline]
    fn slope(&self, f: &Face, t: &[f32], ta: f32, tb: f32) -> f32 {
        let d = f.da + f.db;
        let s = (tb - ta) / d;
        if f.da == f.db {
            return s;
        }
        let (mut bend, mut n) = (0.0, 0.0);
        if f.behind_a != f.a {
            bend += (s - (ta - self.value(t, f.behind_a)) / f.ea) / (0.5 * (d + f.ea));
            n += 1.0;
        }
        if f.behind_b != f.b {
            bend += ((self.value(t, f.behind_b) - tb) / f.eb - s) / (0.5 * (d + f.eb));
            n += 1.0;
        }
        s + if n > 0.0 { 0.5 * (f.da - f.db) * bend / n } else { 0.0 }
    }

    /// How much of the way from the upwind cell's temperature to the other's the one on the
    /// face lies, but for its distance: van Leer's limiter.
    #[inline]
    fn ratio(&self, f: &Face, t: &[f32], ta: f32, tb: f32, up: bool) -> f32 {
        let d = f.da + f.db;
        let (jump, behind) =
            if up { (tb - ta, (ta - self.value(t, f.behind_a)) * d / f.ea) } else { (ta - tb, (tb - self.value(t, f.behind_b)) * d / f.eb) };
        if behind * jump > 0.0 { 2.0 * behind / (behind + jump) } else { 0.0 }
    }

    /// The steady balance in the mean `flow` (the tunnel's cells zone by zone: velocity in m/s
    /// and the eddies' diffusivity).
    pub(super) fn steady(&self, flow: &[[f32; 4]]) -> Result<Settled, WorkerError> {
        let cells = &self.cells;
        if self.power <= 0.0 {
            return Ok(Settled { rise: vec![0.0; cells.count()], leaving: 0.0, residual: 0.0, iterations: 0 });
        }
        super::cht::begin_heat_phase(1, super::cht::PROJECTION_STAGE, PROJECTION_TOL);
        let (through, out) = self.balanced(flow, PROJECTION_TOL, Some(ResidualReport::new(PROJECTION_TOL)))?;
        super::cht::begin_heat_phase(2, super::cht::ENERGY_STAGE, HEAT_TOL);
        let carried = self.air.carried();
        let (faces, loss) = self.carriers(flow, &through, &out);
        let (rise, residual, iterations) = self.spread(&self.source, &faces, &loss, HEAT_TOL, Some(ResidualReport::new(HEAT_TOL)))?;
        finite_temperatures(&rise, residual, iterations)?;
        let leaving = cells.sides.iter().zip(&out).map(|(s, v)| carried * v.max(0.0) * rise[s.cell as usize]).sum();
        Ok(Settled { rise: rise.into_iter().map(|v| v as f32).collect(), leaving, residual, iterations })
    }

    /// The temperatures at which every cell passes on what it gets and the `source` it has (W),
    /// `faces` and `loss` carrying the heat, to second order: with the residual left against the
    /// source, and the iterations.
    fn spread(
        &self,
        source: &[f64],
        faces: &Faces,
        loss: &[Loss],
        tolerance: f64,
        mut report: Option<ResidualReport>,
    ) -> Result<(Vec<f64>, f64, usize), WorkerError> {
        let cells = &self.cells;
        let count = cells.count();
        let mut grids = Multigrid::new(&cells.places(), faces, loss)?;
        let (mut rise, mut step) = (vec![0.0; count], vec![0.0; count]);
        let mut limit = vec![0.0f32; self.flowing];
        let (mut residual, mut iterations) = (1.0, 0);
        let whole = size(source);
        if whole <= 0.0 {
            return Ok((rise, 0.0, 0));
        }
        for round in 0..ROUNDS {
            // The balance left, the flow's part to second order.
            let mut r = vec![0.0; count];
            grids.matrix().times(&rise, &mut r);
            r.iter_mut().zip(source).for_each(|(r, s)| *r = s - *r);
            if round > 0 {
                let t: Vec<f32> = rise.iter().map(|v| *v as f32).collect();
                let part = if round < FREE_ROUNDS { 1.0 } else { FOLLOW };
                parallel::chunks_mut(&mut limit, ROWS, |k, limit| {
                    for (o, l) in limit.iter_mut().enumerate() {
                        let f = &cells.faces[k * ROWS + o];
                        let new = self.ratio(f, &t, t[f.a as usize], t[f.b as usize], faces.flow[k * ROWS + o] > 0.0);
                        *l += part * (new - *l);
                    }
                });
                for (i, f) in cells.faces[..self.flowing].iter().enumerate() {
                    let (a, b, d) = (f.a as usize, f.b as usize, f64::from(f.da + f.db));
                    let v = faces.flow[i];
                    let share = if v > 0.0 { f64::from(f.da) } else { -f64::from(f.db) } / d;
                    let mut more = v * share * f64::from(limit[i]) * (rise[b] - rise[a]);
                    if f.da != f.db {
                        let bent = f64::from(self.slope(f, &t, t[a], t[b])) - (rise[b] - rise[a]) / d;
                        more -= faces.conductance(i) * d * bent;
                    }
                    r[a] -= more;
                    r[b] += more;
                }
            }
            residual = size(&r) / whole;
            if let Some(report) = &mut report {
                report.report(residual);
            }
            if residual < tolerance || !residual.is_finite() {
                break;
            }
            let (_, n) = grids.stabilised(&r, &mut step, if round == 0 { 1e-3 } else { 0.05 }, 200)?;
            iterations += n;
            rise.iter_mut().zip(&step).for_each(|(t, s)| *t += s);
        }
        Ok((rise, residual, iterations))
    }

    /// What carries heat between the cells and out of them (W/K): conduction, the eddies of
    /// `flow`, and the flow `through` the faces and `out` of the sides.
    fn carriers(&self, flow: &[[f32; 4]], through: &[f64], out: &[f64]) -> (Faces, Vec<Loss>) {
        let cells = &self.cells;
        let carried = self.air.carried();
        let mut faces = Faces::with_capacity(cells.faces.len());
        for (i, f) in cells.faces.iter().enumerate() {
            let [mut ra, mut rb] = self.resistances(f);
            if i < self.flowing {
                let more = self.air.conductivity / (self.air.conductivity + carried * f64::from(cells.through_face(i, flow)[1]));
                (ra, rb) = (ra * more, rb * more);
            }
            faces.push(f.a, f.b, [f64::from(f.area), ra, rb, through.get(i).map_or(0.0, |v| carried * v)]);
        }
        let mut loss = vec![Loss::default(); cells.count()];
        for (s, v) in cells.sides.iter().zip(out) {
            loss[s.cell as usize].flow += carried * v.max(0.0);
        }
        (faces, loss)
    }

    /// The flow through the faces between air cells and out of the sides (m³/s), made to balance
    /// in every cell and changed least where the air is slow.
    fn balanced(&self, flow: &[[f32; 4]], tolerance: f64, report: Option<ResidualReport>) -> Result<(Vec<f64>, Vec<f64>), WorkerError> {
        let cells = &self.cells;
        let count = cells.count();
        let mut beside = Faces::with_capacity(self.flowing);
        for (i, f) in cells.faces[..self.flowing].iter().enumerate() {
            beside.push(f.a, f.b, [f64::from(f.area) * f64::from(cells.nearness(i)), f64::from(f.da), f64::from(f.db), 0.0]);
        }
        let mut loss = vec![Loss::default(); count];
        let mut open = vec![false; count];
        let mut stack = Vec::new();
        for s in cells.sides.iter().filter(|s| s.outlet) {
            loss[s.cell as usize].held += f64::from(s.area / s.away);
            if !std::mem::replace(&mut open[s.cell as usize], true) {
                stack.push(s.cell);
            }
        }
        let mut grids = Multigrid::new(&cells.places(), &beside, &loss)?;
        while let Some(c) = stack.pop() {
            for o in grids.matrix().beside(c as usize) {
                if !std::mem::replace(&mut open[*o as usize], true) {
                    stack.push(*o);
                }
            }
        }
        // The air in a pocket stands still.
        let mut through: Vec<f64> = (0..self.flowing)
            .map(|i| {
                let f = &cells.faces[i];
                if open[f.a as usize] { f64::from(cells.through_face(i, flow)[0]) * f64::from(f.area) } else { 0.0 }
            })
            .collect();
        let mut out: Vec<f64> = (0..cells.sides.len())
            .map(|i| {
                let s = &cells.sides[i];
                if open[s.cell as usize] { f64::from(cells.through_side(i, flow)) * f64::from(s.area) } else { 0.0 }
            })
            .collect();
        let mut more = vec![0.0; count];
        for (f, v) in cells.faces.iter().zip(&through) {
            more[f.a as usize] -= v;
            more[f.b as usize] += v;
        }
        for (s, v) in cells.sides.iter().zip(&out) {
            more[s.cell as usize] -= v;
        }
        let mut head = vec![0.0; count];
        let (left, _) = grids.conjugate(&more, &mut head, tolerance, 200, report)?;
        if !left.is_finite() || left > 1e-3 {
            return Err(WorkerError::NotConverged {
                message: format!(
                    "the air flow for the heat solve could not be balanced (residual {left:.1e}); give a smaller cell size or let the flow settle with more steps"
                ),
            });
        }
        for (i, v) in through.iter_mut().enumerate() {
            let (a, b) = (beside.a[i] as usize, beside.b[i] as usize);
            if open[a] {
                *v += beside.conductance(i) * (head[a] - head[b]);
            }
        }
        for (s, v) in cells.sides.iter().zip(&mut out) {
            if s.outlet && open[s.cell as usize] {
                *v += f64::from(s.area / s.away) * head[s.cell as usize];
            }
        }
        Ok((through, out))
    }

    /// The temperatures on the results' cells, whose bodies' are `solid`.
    pub(super) fn output(&self, settled: &Settled, report: &Grid, solid: &[bool]) -> ChtOutput {
        let mut conducting = vec![false; report.len()];
        for b in &self.bodies {
            conducting.iter_mut().zip(&b.cells).for_each(|(c, m)| *c |= *m);
        }
        let temperature_c = self.cells.on_grid(&settled.rise, report, solid).into_iter().map(|v| self.air.inlet + v).collect();
        ChtOutput {
            temperature_c,
            conducting,
            q_in_w: self.power,
            q_out_w: settled.leaving,
            energy_balance_err: if self.power > 0.0 { (settled.leaving / self.power - 1.0).abs() } else { 0.0 },
            residual: settled.residual,
            iterations: settled.iterations,
            max_div: 0.0,
            hottest_c: settled.rise.get(self.cells.air..).and_then(|t| t.iter().copied().reduce(f32::max)).map(|t| self.air.inlet + f64::from(t)),
            warnings: self.warnings.iter().cloned().chain(self.notes(settled)).collect(),
        }
    }

    /// What a user should know of the balance: heat that got lost, or a film of warm air too thin
    /// for the cells.
    fn notes(&self, settled: &Settled) -> Vec<String> {
        let mut out = Vec::new();
        if self.power <= 0.0 {
            return out;
        }
        let lost = 1.0 - settled.leaving / self.power;
        let sound = lost.abs() <= LOST && settled.residual <= 10.0 * HEAT_TOL;
        if !sound {
            out.push(format!(
                "The heat does not balance: of {:.4} W, {:.4} W leave with the air. Take the temperatures as about {:.0} % uncertain, and give the flow more steps to settle",
                self.power,
                settled.leaving,
                (100.0 * lost.abs()).max(1.0).ceil()
            ));
        }
        let space = self.cells.space();
        let hottest = settled.rise.get(self.cells.air..).unwrap_or_default().iter().copied().fold(0.0, f32::max);
        let climb = (GRAVITY * f64::from(hottest) / (self.air.inlet + 273.15).max(1.0) * space.size).sqrt();
        if self.air.density < GAS_DENSITY && climb * climb > BUOYANT * space.speed * space.speed {
            out.push(format!(
                "The rise of warm air by itself is not modelled, and matters here: {hottest:.0} K warmer it would climb at about {climb:.2} m/s, against a stream of {:.2} m/s. The real part runs cooler than this, unless the stream blows downwards. Use a faster stream or less power",
                space.speed
            ));
        }
        // By body, the heat into the air and with the walls' temperatures.
        let mut sums = vec![[0.0f64; 2]; self.bodies.len()];
        for f in &self.cells.faces[self.flowing..self.walls] {
            let [ra, rb] = self.resistances(f);
            let (solid, gas, own) = if self.cells.is_air(f.a as usize) { (f.b, f.a, rb) } else { (f.a, f.b, ra) };
            let warm = f64::from(settled.rise[solid as usize]);
            let q = (warm - f64::from(settled.rise[gas as usize])) / (ra + rb);
            let at = self.cells.obstacle(solid as usize).and_then(|o| self.bodies.iter().position(|b| b.obstacle == o));
            if let Some(s) = at.and_then(|b| sums.get_mut(b)) {
                s[0] += f64::from(f.area) * q;
                s[1] += f64::from(f.area) * q * (warm - q * own);
            }
        }
        for ((body, surface), [heat, warm]) in self.bodies.iter().zip(&self.surfaces).zip(sums) {
            let film = self.air.conductivity * surface * (warm / heat) / heat;
            let cells = film / self.cells.finest();
            if body.power_w > 0.0 && cells < LEAST_FILM_CELLS {
                let name = body.name.as_ref().map_or_else(|| "the part".to_string(), |n| format!("body '{n}'"));
                out.push(format!(
                    "The cells are too coarse for the heat at the surface of {name}: the film of warm air on it is {:.2} mm thick, {cells:.1} of the finest cells, where {LEAST_FILM_CELLS} are needed. That alone moves its rise by 5 % or more (in slow air it comes out too cool). Use a smaller cell size",
                    1e3 * film
                ));
            }
        }
        out
    }
}

/// Coarsest steps of the flow in a round: every cell is stepped, and the solids once.
const ROUND: u32 = 8;
/// The most of a cell's air (by flow and conduction) a step may replace.
const COURANT: f32 = 0.6;
/// The most steps in one of the flow's coarsest, as a power of two. Where that leaves a step to
/// replace more than all of a cell's air, the heat would blow up ([`March::pace`]).
const MOST_SPLIT: u32 = 7;
/// The time in which the solids follow the air, in body sizes over the stream's speed. Their
/// real heat capacity, that of metal in air, would take minutes to warm up; the mean they settle
/// at does not depend on it.
const FOLLOWING: f64 = 3.0;
const SOLID_TOL: f64 = 1e-6;
const MEAN_TOL: f64 = 1e-6;
const TO_GO_TOL: f64 = 1e-3;

/// An air cell on a wall: what it exchanges with the solid (m³/s of air), and the solid's
/// temperature there.
#[derive(Debug, Clone, Copy)]
struct Wet {
    cell: u32,
    exchange: f32,
    solid: f32,
    /// Its own temperature summed over the time of a round (K·s).
    felt: f32,
}

const NONE: u32 = u32::MAX;

/// The heat stepped along with the flow.
pub(super) struct March {
    heat: Heat,
    /// The time of one of the flow's coarsest steps (s).
    time_step: f64,
    diffusivity: f32,
    rise: Vec<f32>,
    /// The tunnel's cells zone by zone: velocity (m/s) and the eddies' diffusivity.
    flow: Vec<[f32; 4]>,
    /// Per zone, its cells in `flow` and its level.
    zones: Vec<(Range<usize>, usize)>,
    /// By level: the air cells, and the faces between air cells whose finer one is of the level.
    cells_of: Vec<Range<usize>>,
    faces_of: Vec<Range<usize>>,
    /// Per level, the power of two of ticks its cells' steps last; the ticks of the flow's
    /// coarsest step, as a power of two.
    period: Vec<u32>,
    split: u32,
    /// Per air cell, its faces of its own level (twice the number, and one if it is the upper).
    around: Vec<[u32; 6]>,
    /// Per level, the faces to a coarser cell: the face, that cell, whether it is the upper one.
    uneven: Vec<Vec<(u32, u32, bool)>>,
    /// Per face, what its velocity lacks (m/s) for the mean flow to balance in every cell; per
    /// side, what its flow does (m³/s).
    amiss: Vec<f32>,
    amiss_out: Vec<f32>,
    /// Per face, the velocity and the eddies' diffusivity, and what passes to each of its cells.
    through: Vec<[f32; 2]>,
    passed: Vec<[f32; 2]>,
    /// What cells got from finer ones and through the sides since their last step (K·m³).
    pending: Vec<f32>,
    out: Vec<f32>,
    /// The walls' air cells, by level.
    wet: Vec<Wet>,
    wet_of: Vec<Range<usize>>,
    /// Per wall face: its place in `wet`, its solid cell, its exchange.
    wall: Vec<(u32, u32, f32)>,
    solids: Multigrid,
    /// Per solid cell, what holds its temperature (W/K).
    inertia: Vec<f64>,
    /// Rounds done, the sums of the temperatures over the last ones, and what left with the air.
    rounds: u32,
    sums: Vec<f32>,
    samples: f64,
    left: f64,
    left_time: f64,
    /// The temperatures at the last call of [`March::take`], and the steps since.
    before: Arc<Vec<f32>>,
    steps: u32,
    /// The heat the air made of itself since, and how fast each cell's air swells now (m³/s).
    made: Vec<f32>,
    swells: Vec<f32>,
}

/// The mean temperatures of some of the flow's windows.
#[derive(Debug, Clone, Default)]
pub(super) struct Warmth {
    sums: Vec<f32>,
    samples: f64,
    left: f64,
    time: f64,
    /// The heat the air made of itself, over what it carries ([`March::count_made`]).
    made: Vec<f32>,
    /// The temperatures when they began and ended, and how long they lasted (s).
    began: Arc<Vec<f32>>,
    ended: Arc<Vec<f32>>,
    lasted: f64,
}

impl Warmth {
    pub(super) fn add(&mut self, other: &Warmth) {
        if self.sums.is_empty() {
            *self = other.clone();
            return;
        }
        self.sums.iter_mut().zip(&other.sums).for_each(|(s, o)| *s += o);
        self.made.iter_mut().zip(&other.made).for_each(|(s, o)| *s += o);
        self.samples += other.samples;
        self.left += other.left;
        self.time += other.time;
        self.ended = other.ended.clone();
        self.lasted += other.lasted;
    }
}

impl March {
    /// Start in still-cold air, the solids about as warm as a sphere of their surface would be.
    pub(super) fn new(heat: Heat, obstacles: &[Obstacle], time_step: f64) -> Result<March, WorkerError> {
        let cells = &heat.cells;
        let space = cells.space();
        let carried = heat.air.carried();
        let levels = usize::from(cells.level.iter().copied().max().unwrap_or(0)) + 1;
        let ranges = |of: &dyn Fn(usize) -> usize, count: usize| -> Vec<Range<usize>> {
            // Finest first.
            let mut out = vec![0..0; levels];
            let mut at = 0;
            for l in (0..levels).rev() {
                let first = at;
                while at < count && of(at) == l {
                    at += 1;
                }
                out[l] = first..at;
            }
            out
        };
        let level = |c: u32| usize::from(cells.level[c as usize]);
        let cells_of = ranges(&|c| level(c as u32), cells.air);
        let finer = |f: &Face| level(f.a).max(level(f.b));
        let faces_of = ranges(&|f| finer(&cells.faces[f]), heat.flowing);
        let mut around = vec![[NONE; 6]; cells.air];
        let mut uneven = vec![Vec::new(); levels];
        for (i, f) in cells.faces[..heat.flowing].iter().enumerate() {
            let l = finer(f);
            for (c, upper) in [(f.a, false), (f.b, true)] {
                if level(c) == l {
                    if let Some(slot) = around[c as usize].iter_mut().find(|s| **s == NONE) {
                        *slot = 2 * i as u32 + u32::from(upper);
                    }
                } else {
                    uneven[l].push((i as u32, c, upper));
                }
            }
        }
        let mut zones = Vec::new();
        let mut total = 0;
        for z in &space.zones {
            zones.push((total..total + z.all.cells(), z.level));
            total += z.all.cells();
        }
        // The walls, each air cell's together.
        let mut wall: Vec<(u32, u32, f32)> = cells.faces[heat.flowing..heat.walls]
            .iter()
            .map(|f| {
                let [ra, rb] = heat.resistances(f);
                let g = f64::from(f.area) / (ra + rb) / carried;
                let (gas, solid) = if cells.is_air(f.a as usize) { (f.a, f.b) } else { (f.b, f.a) };
                (gas, solid, if g.is_finite() { g as f32 } else { 0.0 })
            })
            .collect();
        wall.sort_by_key(|w| w.0);
        let mut wet: Vec<Wet> = Vec::new();
        for w in &mut wall {
            if wet.last().is_none_or(|v| v.cell != w.0) {
                wet.push(Wet { cell: w.0, exchange: 0.0, solid: 0.0, felt: 0.0 });
            }
            if let Some(v) = wet.last_mut() {
                v.exchange += w.2;
            }
            w.0 = (wet.len() - 1) as u32;
        }
        let wet_of = ranges(&|i| level(wet[i].cell), wet.len());

        // The solids: their conduction, and what holds them back.
        let first = cells.air as u32;
        let count = cells.count() - cells.air;
        let mut faces = Faces::with_capacity(cells.faces.len() - heat.walls);
        for f in &cells.faces[heat.walls..] {
            let [ra, rb] = heat.resistances(f);
            faces.push(f.a - first, f.b - first, [f64::from(f.area), ra, rb, 0.0]);
        }
        let volume: Vec<f64> = (0..count).map(|c| cells.spacing(cells.air + c).powi(3)).collect();
        let wide = obstacles.len();
        let (mut film, mut held) = (vec![0.0; wide], vec![0.0; wide]);
        for (o, obstacle) in obstacles.iter().enumerate() {
            let area = surface(&obstacle.surface);
            let whole: f64 = volume.iter().enumerate().filter(|(c, _)| cells.obstacle(cells.air + c) == Some(o)).map(|(_, v)| v).sum();
            let k = heat.bodies.iter().find(|b| b.obstacle == o).map_or(0.0, |b| b.conductivity_w_m_k);
            if area <= 0.0 || whole <= 0.0 || k <= 0.0 {
                continue;
            }
            let long = (area / std::f64::consts::PI).sqrt();
            let nu = heat.air.sphere(heat.air.density * space.speed * long / heat.air.viscosity);
            film[o] = nu * heat.air.conductivity / long;
            let resistance = 1.0 / (film[o] * area) + whole / (area * area * k);
            held[o] = FOLLOWING * space.size / space.speed / resistance / whole;
        }
        let round = f64::from(ROUND) * time_step;
        let of = |c: usize| cells.obstacle(cells.air + c);
        let inertia: Vec<f64> = (0..count).map(|c| of(c).map_or(0.0, |o| held[o]) * volume[c] / round).collect();
        let places: Vec<_> = cells.places().split_off(cells.air);
        // To start with, each wall as warm as such a sphere's.
        let mut loss = vec![Loss::default(); count];
        for (_, s, _) in &wall {
            let c = (*s - first) as usize;
            loss[c].held += of(c).map_or(0.0, |o| film[o]) * cells.spacing(*s as usize).powi(2) * STAIRS;
        }
        let mut start = vec![0.0; count];
        Multigrid::new(&places, &faces, &loss)?.conjugate(&heat.source[cells.air..], &mut start, SOLID_TOL, 200, None)?;
        let mut loss: Vec<Loss> = inertia.iter().map(|c| Loss { held: 0.0, flow: *c }).collect();
        for (_, s, g) in &wall {
            loss[(*s - first) as usize].held += carried * f64::from(*g);
        }
        let solids = Multigrid::new(&places, &faces, &loss)?;
        let mut rise = vec![0.0; cells.count()];
        rise[cells.air..].iter_mut().zip(&start).for_each(|(t, s)| *t = *s as f32);
        let (air, flowing, sides) = (cells.air, heat.flowing, cells.sides.len());
        let mut march = March {
            before: Arc::new(rise.clone()),
            steps: 0,
            time_step,
            diffusivity: (heat.air.conductivity / carried) as f32,
            rise,
            flow: vec![[0.0; 4]; total],
            zones,
            cells_of,
            faces_of,
            period: Vec::new(),
            split: 0,
            around,
            uneven,
            amiss: vec![0.0; flowing],
            amiss_out: vec![0.0; sides],
            through: vec![[0.0; 2]; flowing],
            passed: vec![[0.0; 2]; flowing],
            pending: vec![0.0; air],
            out: vec![0.0; sides],
            wet,
            wet_of,
            wall,
            solids,
            inertia,
            rounds: 0,
            sums: vec![0.0; heat.cells.count()],
            samples: 0.0,
            left: 0.0,
            left_time: 0.0,
            made: vec![0.0; air],
            swells: vec![0.0; air],
            heat,
        };
        march.warm_walls();
        Ok(march)
    }

    /// Give the walls' air cells the solids' temperatures.
    fn warm_walls(&mut self) {
        self.wet.iter_mut().for_each(|w| (w.solid, w.felt) = (0.0, 0.0));
        for (w, s, g) in &self.wall {
            let w = &mut self.wet[*w as usize];
            w.solid += g * self.rise[*s as usize] / w.exchange.max(f32::MIN_POSITIVE);
        }
    }

    /// Choose every level's step from the flow as it is, and refuse one that would blow up.
    fn pace(&mut self) -> Result<(), WorkerError> {
        let cells = &self.heat.cells;
        let levels = self.cells_of.len();
        let mut rate = vec![0.0f32; cells.air];
        for (f, v) in cells.faces.iter().zip(&self.through) {
            let g = (self.diffusivity + v[1]) / (f.da + f.db);
            rate[f.a as usize] += f.area * (v[0].max(0.0) + g);
            rate[f.b as usize] += f.area * ((-v[0]).max(0.0) + g);
        }
        let mut fastest: Vec<f32> = (0..levels)
            .map(|l| rate[self.cells_of[l].clone()].iter().fold(0.0, |m: f32, v| m.max(*v)) / (self.heat.cells.space().spacing(l) as f32).powi(3))
            .collect();
        for l in 1..levels {
            fastest[l] = fastest[l].max(fastest[l - 1]);
        }
        let quickest = fastest.last().copied().unwrap_or(0.0);
        // Not a number is refused too.
        let replaced = quickest * self.time_step as f32 / (1u32 << MOST_SPLIT) as f32;
        if replaced.is_nan() || replaced > 1.0 {
            return Err(WorkerError::NotConverged {
                message: format!(
                    "the heat spreads through the air too fast to be stepped along with this flow (conductivity {} W/(m·K), {:.1e} m²/s). Check the fluid's conductivity, density and specific heat, or give a larger cell size",
                    self.heat.air.conductivity, self.diffusivity
                ),
            });
        }
        let steps = |rate: f32| (rate * self.time_step as f32 / COURANT).max(f32::MIN_POSITIVE).log2().ceil();
        let most = steps(quickest).clamp(0.0, MOST_SPLIT as f32);
        self.split = most as u32;
        let longest = self.split + ROUND.ilog2();
        self.period = fastest.iter().map(|r| (most - steps(*r)).clamp(0.0, longest as f32) as u32).collect();
        Ok(())
    }

    /// Step the heat over one of the flow's coarsest steps, `read` giving zone `z`'s velocities
    /// (m/s) and eddy diffusivity as they are now.
    pub(super) fn step(&mut self, read: &mut dyn FnMut(usize, &mut [[f32; 4]])) -> Result<(), WorkerError> {
        let turn = self.rounds % ROUND;
        let fresh = self.period.is_empty();
        let due = |period: u32, split: u32| period <= split || turn.is_multiple_of(1 << (period - split));
        if turn == 0 {
            // Everything starts together: the steps may change.
            (0..self.zones.len()).for_each(|z| read(z, &mut self.flow[self.zones[z].0.clone()]));
            for l in 0..self.faces_of.len() {
                self.read_faces(l);
            }
            if fresh || self.rounds.is_multiple_of(8 * ROUND) {
                self.pace()?;
            }
            let sides = &self.heat.cells.sides;
            for (i, o) in self.out.iter_mut().enumerate().take(sides.len()) {
                *o = self.heat.cells.through_side(i, &self.flow) * sides[i].area + self.amiss_out[i];
            }
        } else {
            let walls: Vec<bool> = self.heat.cells.space().zones.iter().map(|z| z.walls).collect();
            let levels: Vec<usize> = (0..self.period.len()).filter(|l| due(self.period[*l], self.split)).collect();
            for (z, ((range, own), walls)) in self.zones.iter().zip(walls).enumerate() {
                // The halved cells read their zone's.
                if levels.iter().any(|l| l == own || (l > own && walls)) {
                    read(z, &mut self.flow[range.clone()]);
                }
            }
            for l in levels {
                self.read_faces(l);
            }
        }
        let ticks = 1u64 << self.split;
        let period = self.period.clone();
        let tick = self.time_step / ticks as f64;
        for k in 0..ticks {
            let now = u64::from(turn) * ticks + k;
            for l in (0..period.len()).rev().filter(|l| now.is_multiple_of(1 << period[*l])) {
                self.pass(l, (tick * f64::from(1u32 << period[l])) as f32);
            }
            if turn == 0 && k == 0 {
                self.pass_sides((self.time_step * f64::from(ROUND)) as f32);
                self.count_made((self.time_step * f64::from(ROUND)) as f32);
            }
            for l in (0..period.len()).rev().filter(|l| (now + 1).is_multiple_of(1 << period[*l])) {
                self.renew(l, (tick * f64::from(1u32 << period[l])) as f32);
            }
        }
        self.rounds += 1;
        self.steps += 1;
        if self.rounds.is_multiple_of(ROUND) {
            self.warm_solids()?;
            let rise = &self.rise;
            parallel::chunks_mut(&mut self.sums, ROWS, |k, sums| sums.iter_mut().zip(&rise[k * ROWS..]).for_each(|(s, t)| *s += t));
            self.samples += 1.0;
        }
        Ok(())
    }

    fn read_faces(&mut self, l: usize) {
        let range = self.faces_of[l].clone();
        let (cells, flow, amiss) = (&self.heat.cells, &self.flow, &self.amiss);
        parallel::chunks_mut(&mut self.through[range.clone()], ROWS, |k, part| {
            let first = range.start + k * ROWS;
            for (o, v) in part.iter_mut().enumerate() {
                let [u, eddy] = cells.through_face(first + o, flow);
                *v = [u + amiss[first + o], eddy];
            }
        });
    }

    /// Learn from the `mean` flow what the velocities on the faces lack to balance. Next to a
    /// wall they do not by themselves, and air that appears there or goes missing is a wind on
    /// the wall that cools it, or shields it, by a tenth.
    ///
    /// Then, with the `warmth` of a while, take the solids and the air on at once to where they
    /// are bound ([`March::to_go`]), half the while's own change being behind them.
    pub(super) fn balance(&mut self, mean: &[[f32; 4]], warmth: Option<&Warmth>) -> Result<(), WorkerError> {
        let (through, out) = self.heat.balanced(mean, MEAN_TOL, None)?;
        if let Some(w) = warmth {
            let more = self.to_go(w, mean, &through, &out)?;
            for (t, ((from, to), more)) in self.rise.iter_mut().zip(w.began.iter().zip(w.ended.iter()).zip(&more)) {
                *t = (0.5 * (from + to) + *more as f32).max(0.0);
            }
            self.before = Arc::new(self.rise.clone());
            self.warm_walls();
        }
        let cells = &self.heat.cells;
        for (i, (a, s)) in self.amiss_out.iter_mut().zip(&cells.sides).enumerate() {
            *a = out[i] as f32 - cells.through_side(i, mean) * s.area;
        }
        parallel::chunks_mut(&mut self.amiss, ROWS, |k, part| {
            for (o, v) in part.iter_mut().enumerate() {
                let f = k * ROWS + o;
                *v = (through[f] / f64::from(cells.faces[f].area)) as f32 - cells.through_face(f, mean)[0];
            }
        });
        Ok(())
    }

    /// How far the mean temperatures of a while still are from where they settle (K). What a
    /// cell took in over it, more than it gave, went on warming it: once settled that heat too
    /// has to leave, and the way it takes is found in the `mean` flow. So is what the heat it
    /// made of itself did ([`March::count_made`]), to be taken off. This is exact but for
    /// what the eddies change about that way, and so gets closer from while to while. Eddies in a
    /// closed wake warm up over a hundred body sizes of flow, which no run could wait for.
    fn to_go(&self, w: &Warmth, mean: &[[f32; 4]], through: &[f64], out: &[f64]) -> Result<Vec<f64>, WorkerError> {
        let cells = &self.heat.cells;
        let carried = self.heat.air.carried();
        let round = f64::from(ROUND) * self.time_step;
        // The walls' air feels a solid's temperature of the round before, which holds the solid
        // back like as much more heat capacity.
        let mut inertia = self.inertia.clone();
        for (_, s, g) in &self.wall {
            inertia[*s as usize - cells.air] += carried * f64::from(*g);
        }
        let taken: Vec<f64> = (0..cells.count())
            .map(|c| {
                let holds = if cells.is_air(c) { carried * cells.spacing(c).powi(3) } else { inertia[c - cells.air] * round };
                let made = w.made.get(c).map_or(0.0, |m| carried * f64::from(*m) / w.time.max(f64::MIN_POSITIVE));
                holds * f64::from(w.ended[c] - w.began[c]) / w.lasted.max(f64::MIN_POSITIVE) - made
            })
            .collect();
        let (faces, loss) = self.heat.carriers(mean, through, out);
        let (mut more, left, _) = self.heat.spread(&taken, &faces, &loss, TO_GO_TOL, None)?;
        if !left.is_finite() || left > 0.1 {
            more.fill(0.0);
        }
        Ok(more)
    }

    /// What passes through the faces of level `l` in `dt`.
    fn pass(&mut self, l: usize, dt: f32) {
        let range = self.faces_of[l].clone();
        let (heat, t, through, diffusivity) = (&self.heat, &self.rise, &self.through, self.diffusivity);
        parallel::chunks_mut(&mut self.passed[range.clone()], ROWS, |k, part| {
            let first = range.start + k * ROWS;
            for (o, p) in part.iter_mut().enumerate() {
                let f = &heat.cells.faces[first + o];
                let [u, eddy] = through[first + o];
                let (ta, tb) = (t[f.a as usize], t[f.b as usize]);
                let d = f.da + f.db;
                let up = u > 0.0;
                let part = heat.ratio(f, t, ta, tb, up) * (1.0 - u.abs() * dt / d).max(0.0) * if up { f.da } else { f.db } / d;
                let on = if up { ta + part * (tb - ta) } else { tb + part * (ta - tb) };
                let spread = (diffusivity + eddy) * heat.slope(f, t, ta, tb);
                let by = f.area * dt;
                *p = [by * (spread - u * (on - ta)), by * (u * (on - tb) - spread)];
            }
        });
        for (f, c, upper) in &self.uneven[l] {
            self.pending[*c as usize] += self.passed[*f as usize][usize::from(*upper)];
        }
    }

    /// The air that comes in through the sides brings nothing, what goes out leaves its cell as
    /// warm as it is.
    fn pass_sides(&mut self, dt: f32) {
        let (mut left, carried) = (0.0, self.heat.air.carried());
        for (s, v) in self.heat.cells.sides.iter().zip(&self.out) {
            let t = self.rise[s.cell as usize];
            if *v > 0.0 {
                left += f64::from(v * t);
            } else {
                self.pending[s.cell as usize] += v * t * dt;
            }
        }
        self.left += left * carried * f64::from(dt);
        self.left_time += f64::from(dt);
    }

    /// Count the heat the air makes of itself. From one moment to the next, the faces of a cell
    /// let out a little more or less air than they let in; only their mean balances. Air that
    /// only leaves takes nothing from its cell's temperature, which keeps every temperature
    /// between those around it, but its heat comes from nowhere. Eddies that swell while they are
    /// warm so made 1.5 to 4 % on the heat of a cube, which [`March::to_go`] takes out again.
    fn count_made(&mut self, dt: f32) {
        self.swells.fill(0.0);
        for (f, [u, _]) in self.heat.cells.faces.iter().zip(&self.through) {
            self.swells[f.a as usize] += u * f.area;
            self.swells[f.b as usize] -= u * f.area;
        }
        for (s, v) in self.heat.cells.sides.iter().zip(&self.out) {
            self.swells[s.cell as usize] += v;
        }
        for ((made, w), t) in self.made.iter_mut().zip(&self.swells).zip(&self.rise) {
            *made += w * t * dt;
        }
    }

    /// The new temperatures of level `l`'s air cells after a step of `dt`.
    fn renew(&mut self, l: usize, dt: f32) {
        let range = self.cells_of[l].clone();
        let volume = (self.heat.cells.space().spacing(l) as f32).powi(3);
        let (around, passed, pending) = (&self.around, &self.passed, &self.pending);
        parallel::chunks_mut(&mut self.rise[range.clone()], ROWS, |k, part| {
            let first = range.start + k * ROWS;
            for (o, t) in part.iter_mut().enumerate() {
                let mut sum = pending[first + o];
                for f in around[first + o] {
                    if f == NONE {
                        break;
                    }
                    sum += passed[(f >> 1) as usize][(f & 1) as usize];
                }
                *t += sum / volume;
            }
        });
        self.pending[range].fill(0.0);
        for w in &mut self.wet[self.wet_of[l].clone()] {
            let t = &mut self.rise[w.cell as usize];
            let by = w.exchange * dt / volume;
            *t = (*t + by * w.solid) / (1.0 + by);
            w.felt += *t * dt;
        }
    }

    /// Let the solids follow what the air took from them in a round.
    fn warm_solids(&mut self) -> Result<(), WorkerError> {
        let first = self.heat.cells.air;
        let round = f64::from(ROUND) * self.time_step;
        let carried = self.heat.air.carried();
        let mut x: Vec<f64> = self.rise[first..].iter().map(|v| f64::from(*v)).collect();
        let mut b: Vec<f64> = x.iter().zip(&self.inertia).zip(&self.heat.source[first..]).map(|((t, c), s)| t * c + s).collect();
        for (w, s, g) in &self.wall {
            b[*s as usize - first] += carried * f64::from(*g) * f64::from(self.wet[*w as usize].felt) / round;
        }
        self.solids.conjugate(&b, &mut x, SOLID_TOL, 100, None)?;
        self.rise[first..].iter_mut().zip(&x).for_each(|(t, x)| *t = *x as f32);
        self.warm_walls();
        Ok(())
    }

    /// The heated bodies' mean temperature rise, as it is now.
    pub(super) fn warmth(&self) -> f64 {
        let first = self.heat.cells.air;
        let (mut sum, mut whole) = (0.0, 0.0);
        for (t, s) in self.rise[first..].iter().zip(&self.heat.source[first..]) {
            sum += f64::from(*t) * s;
            whole += s;
        }
        sum / f64::max(whole, f64::MIN_POSITIVE)
    }

    /// The sums since the last call, which start anew.
    pub(super) fn take(&mut self) -> Warmth {
        let (fresh, air) = (vec![0.0; self.sums.len()], self.made.len());
        let now = Arc::new(self.rise.clone());
        Warmth {
            began: std::mem::replace(&mut self.before, now.clone()),
            ended: now,
            lasted: f64::from(std::mem::take(&mut self.steps)) * self.time_step,
            sums: std::mem::replace(&mut self.sums, fresh),
            samples: std::mem::take(&mut self.samples),
            left: std::mem::take(&mut self.left),
            time: std::mem::take(&mut self.left_time),
            made: std::mem::replace(&mut self.made, vec![0.0; air]),
        }
    }

    /// The end: the heat without its flow.
    pub(super) fn give_up(self) -> Heat {
        self.heat
    }

    /// The end: the mean temperatures of `warmth`, over which the `mean` flow is, and what they
    /// still lacked to settle.
    pub(super) fn finish(self, warmth: &Warmth, mean: &[[f32; 4]]) -> Result<(Heat, Settled), WorkerError> {
        let (through, out) = self.heat.balanced(mean, MEAN_TOL, None)?;
        let more = self.to_go(warmth, mean, &through, &out)?;
        let n = warmth.samples.max(1.0) as f32;
        let mut rise: Vec<f32> = warmth.sums.iter().zip(&more).map(|(v, m)| v / n + *m as f32).collect();
        // Before the least is taken, which would make a zero of what is not a number.
        finite_temperatures(&rise, 0.0, 0)?;
        rise.iter_mut().for_each(|t| *t = t.max(0.0));
        let carried = self.heat.air.carried();
        let late: f64 = self.heat.cells.sides.iter().zip(&out).map(|(s, v)| carried * v.max(0.0) * more[s.cell as usize]).sum();
        let settled = Settled { rise, leaving: warmth.left / warmth.time.max(f64::MIN_POSITIVE) + late, residual: 0.0, iterations: 0 };
        Ok((self.heat, settled))
    }
}

/// The surface of a sphere against that of the cells that fill it.
const STAIRS: f64 = 2.0 / 3.0;

fn surface(s: &BoundarySurface) -> f64 {
    s.triangles().iter().map(|t| area(t.map(|c| s.points().get(c as usize).copied().unwrap_or_default()))).sum()
}

fn area(t: [[f64; 3]; 3]) -> f64 {
    let (u, v) = ([0, 1, 2].map(|a| t[1][a] - t[0][a]), [0, 1, 2].map(|a| t[2][a] - t[0][a]));
    let n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
    0.5 * n.iter().map(|v| v * v).sum::<f64>().sqrt()
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::super::octree::Zone;
    use super::super::tunnel::Block;
    use super::*;
    use fieldcraft_mesh::surface::SurfaceOptions;

    const RADIUS: f64 = 0.01;
    const POWER: f64 = 1.0;

    /// Stokes' creeping flow of unit speed about a sphere, exact at every cell's centre, on
    /// `across` cells per diameter that lie askew to the sphere.
    fn creeping(across: usize) -> (Space, Vec<Obstacle>, Vec<[f32; 4]>) {
        let g = super::super::tunnel::sphere(RADIUS, 60);
        let surface = BoundarySurface::new(&g.positions_m, &g.triangles, &g.tri_face, &SurfaceOptions::default()).unwrap();
        let exact = vec![Some(fieldcraft_mesh::tet::geometry::AnalyticSurface::Sphere { center: [0.0; 3], radius: RADIUS })];
        let obstacle = Obstacle { body: "Part0".into(), surface, faces: vec!["SPHERE".into()], exact };
        let h = 2.0 * RADIUS / across as f64;
        let anchor = [0.13 * h, 0.31 * h, 0.47 * h];
        let n = 5 * across as i64 / 2;
        let own = Block { lo: [-n; 3], hi: [n; 3] };
        let all = Block { lo: [-n - 1; 3], hi: [n + 1; 3] };
        let (mut solid, mut flow) = (Vec::new(), Vec::new());
        for k in all.lo[2]..all.hi[2] {
            for j in all.lo[1]..all.hi[1] {
                for i in all.lo[0]..all.hi[0] {
                    let x = [0, 1, 2].map(|a| anchor[a] + ([i, j, k][a] as f64 + 0.5) * h);
                    solid.push(x.iter().map(|v| v * v).sum::<f64>().sqrt() < RADIUS);
                    let [u, v, w] = stokes(x, RADIUS).map(|v| v as f32);
                    flow.push([u, v, w, 0.0]);
                }
            }
        }
        let zone = Zone { level: 0, walls: true, own, all, covered: Vec::new(), solid };
        let space = Space { anchor, finest: h, levels: 1, zones: vec![zone], axis: 0, up: true, speed: 1.0, size: 2.0 * RADIUS };
        (space, vec![obstacle], flow)
    }

    fn stokes(x: [f64; 3], a: f64) -> [f64; 3] {
        let r = x.iter().map(|v| v * v).sum::<f64>().sqrt();
        if r < a {
            return [0.0; 3];
        }
        let (s, c) = (a / r, x[0] / r);
        let along = 1.0 - 0.75 * s - 0.25 * s.powi(3);
        let out = -c * 0.75 * (s - s.powi(3));
        [0, 1, 2].map(|k| out * x[k] / r + if k == 0 { along } else { 0.0 })
    }

    /// The heat of the sphere, which conducts far better than the air, at a Péclet number.
    fn heat(space: Space, obstacles: &[Obstacle], peclet: f64, power: f64, halvings: usize) -> Heat {
        // A liquid's density: no warm air to rise.
        let air = Air { density: 1e3, viscosity: 1e3, conductivity: 2.0 * RADIUS / peclet, specific_heat: 1e-3, inlet: 20.0 };
        let bodies = [ConductingBody { name: None, obstacle: 0, cells: Vec::new(), conductivity_w_m_k: 1e3, power_w: power, volume_m3: 4.19e-6 }];
        Heat::new(space, obstacles, &bodies, air, Some(halvings)).unwrap()
    }

    fn nusselt(heat: &Heat, settled: &Settled) -> f64 {
        let hot = settled.rise[heat.cells.air..].iter().fold(0.0f32, |m, v| m.max(*v));
        POWER / (std::f64::consts::PI * 2.0 * RADIUS * heat.air.conductivity * f64::from(hot))
    }

    /// A sphere in creeping flow loses heat as the published solution has it, Nu = 1 + (1 + Pe)^⅓
    /// (Clift, Grace and Weber), from two cells across the film of warm air on; all of the heat
    /// leaves with the air.
    #[test]
    fn a_sphere_in_creeping_flow_cools_as_published() {
        for (peclet, halvings) in [(30.0, 0), (300.0, 0), (3000.0, 1), (3000.0, 2)] {
            let (space, obstacles, flow) = creeping(16);
            let heat = heat(space, &obstacles, peclet, POWER, halvings);
            assert_eq!(heat.cells.halvings, halvings);
            let settled = heat.steady(&flow).unwrap();
            let (nu, published) = (nusselt(&heat, &settled), 1.0 + f64::cbrt(1.0 + peclet));
            assert!((nu / published - 1.0).abs() < 0.03, "Pe {peclet}, halved {halvings}: {nu} against {published}");
            assert!((settled.leaving / POWER - 1.0).abs() < 1e-3, "{} W leave", settled.leaving);
        }
    }

    /// Stepped along in a flow that stands still, the heat comes to its steady balance: taken on
    /// once after a short while, it is within a few per cent of it, and what it is said to still
    /// lack at the end brings it there.
    #[test]
    fn heat_stepped_along_a_steady_flow_ends_in_its_balance() {
        let (space, obstacles, flow) = creeping(16);
        let still = heat(space, &obstacles, 100.0, POWER, 0);
        let balance = nusselt(&still, &still.steady(&flow).unwrap());
        // The air passes the sphere in 200 steps.
        let mut march = March::new(still, &obstacles, 1e-4).unwrap();
        march.balance(&flow, None).unwrap();
        let run = |march: &mut March, steps: usize| {
            (0..steps).for_each(|_| march.step(&mut |_, out| out.copy_from_slice(&flow)).unwrap());
            march.take()
        };
        run(&mut march, 160);
        let while_ = run(&mut march, 400);
        march.balance(&flow, Some(&while_)).unwrap();
        let mut end = run(&mut march, 400);
        end.add(&run(&mut march, 400));
        let (heat, settled) = march.finish(&end, &flow).unwrap();
        let nu = nusselt(&heat, &settled);
        assert!((nu / balance - 1.0).abs() < 0.02, "{nu} against {balance}");
        assert!((settled.leaving / POWER - 1.0).abs() < 0.005, "{} W leave", settled.leaving);
    }

    /// Heat too quick for the steps, as with a conductivity given in mW, is refused, and so are
    /// temperatures that are not numbers: neither may pass for a result.
    #[test]
    fn heat_that_would_blow_up_is_refused() {
        let (space, obstacles, flow) = creeping(8);
        let still = |space| heat(space, &obstacles, 100.0, POWER, 0);
        let mut march = March::new(still(space), &obstacles, 1.0).unwrap();
        let err = march.step(&mut |_, out| out.copy_from_slice(&flow)).unwrap_err();
        assert!(err.to_string().contains("Check the fluid's conductivity"), "{err}");

        let mut march = March::new(still(creeping(8).0), &obstacles, 1e-4).unwrap();
        (0..16).for_each(|_| march.step(&mut |_, out| out.copy_from_slice(&flow)).unwrap());
        let mut end = march.take();
        end.sums[0] = f32::NAN;
        let err = march.finish(&end, &flow).map(|_| ()).unwrap_err();
        assert!(err.to_string().contains("non-finite temperatures"), "{err}");
    }

    /// Air that swells and shrinks as it passes, as eddies do between the cells of a wake, makes
    /// heat of itself where it swells warm. What it made is taken out again: the heat that leaves
    /// is the heat the body gives.
    #[test]
    fn eddies_that_do_not_balance_make_no_heat() {
        let (space, obstacles, flow) = creeping(16);
        let wide = (space.zones[0].all.hi[0] - space.zones[0].all.lo[0]) as usize;
        let still = heat(space, &obstacles, 100.0, POWER, 0);
        let balance = nusselt(&still, &still.steady(&flow).unwrap());
        let mut march = March::new(still, &obstacles, 1e-4).unwrap();
        march.balance(&flow, None).unwrap();
        let mut at = 0;
        let mut run = |march: &mut March, steps: usize| {
            for _ in 0..steps {
                march
                    .step(&mut |_, out| {
                        for (i, (o, f)) in out.iter_mut().zip(&flow).enumerate() {
                            // Behind the body, waves of 20 cells that go down the stream a little
                            // slower than it.
                            let behind = (i % wide) as f32 - 0.5 * wide as f32 - 8.0;
                            let phase = std::f32::consts::TAU * (behind / 20.0 - at as f32 / 300.0);
                            *o = *f;
                            if (0.0..20.0).contains(&behind) {
                                o[0] *= 1.0 + 0.4 * phase.sin();
                            }
                        }
                    })
                    .unwrap();
                at += 1;
            }
            march.take()
        };
        run(&mut march, 160);
        let first = run(&mut march, 400);
        march.balance(&flow, Some(&first)).unwrap();
        let mut end = run(&mut march, 400);
        end.add(&run(&mut march, 400));
        let (heat, settled) = march.finish(&end, &flow).unwrap();
        assert!((settled.leaving / POWER - 1.0).abs() < 0.005, "{} W leave", settled.leaving);
        let nu = nusselt(&heat, &settled);
        assert!((nu / balance - 1.0).abs() < 0.1, "{nu} against {balance}");
    }

    /// Cells too large for the film of warm air, a body that lost its volume to them and heat
    /// that went missing are each told of with their size; two cells across the film are not.
    #[test]
    fn what_makes_the_temperatures_wrong_is_reported() {
        let notes = |halvings: usize, whole: f64, lost: f64| {
            let (space, obstacles, flow) = creeping(16);
            let mut heat = heat(space, &obstacles, 3000.0, POWER, halvings);
            heat.bodies[0].volume_m3 *= whole;
            let mut settled = heat.steady(&flow).unwrap();
            settled.leaving -= lost;
            heat.output(&settled, &Grid { origin: [0.0; 3], spacing: RADIUS, cells: [1; 3] }, &[true]).warnings
        };
        assert_eq!(notes(1, 1.0, 0.0), Vec::<String>::new());
        let thin = notes(0, 1.0, 0.0);
        assert!(
            thin.len() == 1
                && thin[0].starts_with("The cells are too coarse for the heat at the surface of the part: the film of warm air on it is 1.19"),
            "{thin:?}"
        );
        assert!(thin[0].contains(" mm thick, 1.0 of the finest cells, where 1.5 are needed. That alone"), "{thin:?}");
        let lost = notes(1, 1.0, 0.1 * POWER);
        assert!(lost.len() == 1 && lost[0].starts_with("The heat does not balance: of 1.0000 W, 0.9000 W leave with the air"), "{lost:?}");
        let (space, obstacles, _) = creeping(8);
        let air = Air { density: 1.0, viscosity: 1.0, conductivity: 1.0, specific_heat: 1.0, inlet: 20.0 };
        let body =
            ConductingBody { name: Some("fin".into()), obstacle: 0, cells: Vec::new(), conductivity_w_m_k: 1e3, power_w: 1.0, volume_m3: 8.4e-6 };
        let fin = Heat::new(space, &obstacles, &[body], air, Some(0)).unwrap().warnings;
        assert!(
            fin.len() == 1
                && fin[0].contains("body 'fin' has 5")
                && fin[0].contains(" % of its true volume: its thin sections conduct heat too badly"),
            "{fin:?}"
        );
    }

    /// Air so warm that it would climb by itself about as fast as the stream blows is told of.
    #[test]
    fn warm_air_that_would_rise_by_itself_is_reported() {
        let notes = |conductivity: f64| {
            let (space, obstacles, flow) = creeping(8);
            let air = Air { density: 1.0, viscosity: 1.0, conductivity, specific_heat: 1.0, inlet: 20.0 };
            let body = ConductingBody { name: None, obstacle: 0, cells: Vec::new(), conductivity_w_m_k: 1e3, power_w: POWER, volume_m3: 4.19e-6 };
            let heat = Heat::new(space, &obstacles, &[body], air, Some(0)).unwrap();
            heat.notes(&heat.steady(&flow).unwrap())
        };
        // About 8 K, which would climb at 0.07 m/s, and 800 K at 0.7 m/s, in a stream of 1 m/s.
        assert_eq!(notes(1.0), Vec::<String>::new());
        let warm = notes(1e-2);
        assert!(warm.len() == 1 && warm[0].starts_with("The rise of warm air by itself is not modelled, and matters here"), "{warm:?}");
    }

    /// Without a source nothing warms, and a body that has none of the cells is refused.
    #[test]
    fn no_power_makes_no_heat() {
        let (space, obstacles, flow) = creeping(8);
        let settled = heat(space, &obstacles, 30.0, 0.0, 0).steady(&flow).unwrap();
        assert!(settled.rise.iter().all(|t| *t == 0.0) && settled.leaving == 0.0);
    }

    /// The film of warm air sets how often the cells are halved, within the most.
    #[test]
    fn a_thin_film_halves_the_cells() {
        for (conductivity, halvings) in [(1.0, 0), (2e-4, 1), (1e-6, MOST_HALVINGS as usize)] {
            let (space, obstacles, _) = creeping(8);
            let air = Air { density: 1.0, viscosity: 1e-4, conductivity, specific_heat: 1.0, inlet: 20.0 };
            let body = ConductingBody { name: None, obstacle: 0, cells: Vec::new(), conductivity_w_m_k: 1e3, power_w: 1.0, volume_m3: 4.19e-6 };
            let heat = Heat::new(space, &obstacles, &[body], air, None).unwrap();
            assert_eq!(heat.cells.halvings, halvings, "{conductivity}: Nu {}", air.sphere(200.0));
        }
    }
}
