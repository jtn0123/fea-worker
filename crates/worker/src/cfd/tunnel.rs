//! The wind tunnel's own flow solver: a lattice Boltzmann scheme on nested grids, fine at the
//! bodies and coarse far from them, so the open air around them reaches far enough not to squeeze
//! the flow.
//!
//! FieldCraft's flow solve runs one uniform grid (its refined levels take no obstacles), on which
//! a box wide enough for free air leaves too few cells for the thin layers that carry the drag.
//! This module steps the levels itself. It takes from FieldCraft what decides the bodies' walls:
//! the voxelisation, each wall link's crossing with the exact surface ([`link_fraction`]) and
//! Bouzidi's interpolated bounce-back.
//!
//! # Scheme
//! - **Lattice**: D3Q19, stored as deviations from the weights at rest (P. A. Skordos, *Phys. Rev.
//!   E* 48:4823, 1993).
//! - **Collision**: the recursive regularised one, with the third-order Hermite terms D3Q19 can
//!   carry (O. Malaspinas, arXiv:1505.06900, 2015; J. Jacob, O. Malaspinas, P. Sagaut, *J. Turbul.*
//!   19:1051, 2018). The trace of the stress relaxes at once, which damps sound and leaves an
//!   incompressible flow's stress as it is. The model of the eddies too small to see, when on, is
//!   Smagorinsky's with the shear that lasts taken off, so that a laminar layer on a wall keeps
//!   the air's own viscosity (E. Lévêque et al., *J. Fluid Mech.* 570:491, 2007; the lasting
//!   shear as a running mean: A. Cahuzac et al., *Phys. Fluids* 22:125104, 2010). It takes the
//!   strain rate from the stress.
//! - **Levels**: each twice as fine as the one around it, in space and in time. A level is one box
//!   round all the bodies, or several apart where the bodies stand apart, each body's finest cells
//!   sized by its own thinnest section ([`Part`], [`Nest`]). A finer level has
//!   two layers of ghost cells: its two steps use one each, so nothing is interpolated in time
//!   (M. Schornbaum, U. Rüde, *SIAM J. Sci. Comput.* 38:C96, 2016). The ghosts take density,
//!   velocity and strain rate from the coarser cells by quadratic interpolation, and the coarser
//!   cells just inside the finer box take the mean of their eight; the stress is rebuilt from the
//!   strain rate at each level's own relaxation time (A. Dupuis, B. Chopard, *Phys. Rev. E*
//!   67:066707, 2003).
//! - **Walls**: M. Bouzidi, M. Firdaouss, P. Lallemand, *Phys. Fluids* 13:3452, 2001, quadratic
//!   where the flow has the cells for it, else linear, else halfway. For a wall in the far half of
//!   the link the quadratic rule goes over into the linear one ([`far_half`]), as by itself it
//!   blows up in thin air.
//! - **Force**: momentum exchange over the wall links (A. J. C. Ladd, *J. Fluid Mech.* 271:285, 1994).
//! - **Outer box**: the study's velocity at the inlet, its pressure at the outlet, slip on the
//!   sides, each with the non-equilibrium part of the cell inside (Z. Guo, C. Zheng, B. Shi, *Chin.
//!   Phys.* 11:366, 2002).
//! - **Start**: the air is brought up to speed everywhere at once by a uniform acceleration (the
//!   same as the bodies moving off in still air), added as the exact difference of two equilibria
//!   (A. L. Kupershtokh et al., *Comput. Math. Appl.* 58:965, 2009), so no wave crosses the box.
//!
//! Every value is computed by one task in an order that does not depend on the threads, so a run
//! gives the same result on any number of them.

use std::collections::{BTreeMap, VecDeque};

use fieldcraft_lbm::flow::{bouzidi, bouzidi_quadratic};
use fieldcraft_lbm::voxel::{Grid, TriangleTree, link_fraction};
use fieldcraft_lbm::{FluidResult, FluidStats, ForceHistory, Frame, MonitorSample, Obstacle, SteadyReport, StopReason};
use fieldcraft_mesh::surface::BoundarySurface;
use fieldcraft_model::{BoxFace, Collision, progress};
use fieldcraft_parallel as parallel;
use fx_sim_wire::{WireAnalyticSurface, WireFace, WireFlowMode, WireGeometry};

use super::heat::{Heat, March, Settled, Warmth};
use super::octree::Space;
use super::{CfdParams, Plan, mark_inside};
use crate::errors::WorkerError;
use crate::oracles::{Check, OracleResult};

/// The populations' number type: deviations from rest keep single precision ample.
type Real = f32;

const Q: usize = 19;
/// The directions, in opposite pairs after the rest one.
const C: [[i32; 3]; Q] = [
    [0, 0, 0],
    [1, 0, 0],
    [-1, 0, 0],
    [0, 1, 0],
    [0, -1, 0],
    [0, 0, 1],
    [0, 0, -1],
    [1, 1, 0],
    [-1, -1, 0],
    [1, -1, 0],
    [-1, 1, 0],
    [1, 0, 1],
    [-1, 0, -1],
    [1, 0, -1],
    [-1, 0, 1],
    [0, 1, 1],
    [0, -1, -1],
    [0, 1, -1],
    [0, -1, 1],
];
const W0: Real = 1.0 / 3.0;
const W1: Real = 1.0 / 18.0;
const W2: Real = 1.0 / 36.0;
/// Cells stepped together.
const LANES: usize = 16;
/// A finer level's ghost layers, and the outer box's layer of boundary cells.
const GHOSTS: i64 = 2;
const RIM: i64 = 1;

fn opposite(q: usize) -> usize {
    match q {
        0 => 0,
        q if q % 2 == 1 => q + 1,
        q => q - 1,
    }
}

/// A cell's density (less 1), velocity and strain rate (xx yy zz xy xz yz) per step.
type State = [Real; VALUES];
const VALUES: usize = 11;

/// The macroscopic state of `L` cells at once.
struct Macro<const L: usize> {
    rho: [Real; L],
    u: [[Real; L]; 3],
    /// The non-equilibrium momentum flux without its trace: xx yy zz xy xz yz.
    p: [[Real; L]; 6],
}

/// Density, velocity and traceless non-equilibrium momentum flux of the populations `f`.
#[inline(always)]
fn moments<const L: usize>(f: &[[Real; L]; Q]) -> Macro<L> {
    let mut m = Macro { rho: [0.0; L], u: [[0.0; L]; 3], p: [[0.0; L]; 6] };
    (0..L).for_each(|i| {
        let sum = |a: usize| f[a][i] + f[a + 1][i];
        let dif = |a: usize| f[a][i] - f[a + 1][i];
        let (sx, sy, sz) = (sum(1), sum(3), sum(5));
        let (sxy, sxm, sxz, szm, syz, sym) = (sum(7), sum(9), sum(11), sum(13), sum(15), sum(17));
        let (dxy, dxm, dxz, dzm, dyz, dym) = (dif(7), dif(9), dif(11), dif(13), dif(15), dif(17));
        let d = f[0][i] + sx + sy + sz + sxy + sxm + sxz + szm + syz + sym;
        let inv = 1.0 / (1.0 + d);
        let ux = (dif(1) + dxy + dxm + dxz + dzm) * inv;
        let uy = (dif(3) + dxy - dxm + dyz + dym) * inv;
        let uz = (dif(5) + dxz - dzm + dyz - dym) * inv;
        let r = 1.0 + d;
        let xx = sx + sxy + sxm + sxz + szm - r * ux * ux;
        let yy = sy + sxy + sxm + syz + sym - r * uy * uy;
        let zz = sz + sxz + szm + syz + sym - r * uz * uz;
        let third = (xx + yy + zz) * (1.0 / 3.0);
        m.rho[i] = d;
        m.u[0][i] = ux;
        m.u[1][i] = uy;
        m.u[2][i] = uz;
        m.p[0][i] = xx - third;
        m.p[1][i] = yy - third;
        m.p[2][i] = zz - third;
        m.p[3][i] = sxy - sxm - r * ux * uy;
        m.p[4][i] = sxz - szm - r * ux * uz;
        m.p[5][i] = syz - sym - r * uy * uz;
    });
    m
}

/// The populations of density `1 + rho`, velocity `u` and non-equilibrium momentum flux `p`.
#[inline(always)]
fn populations<const L: usize>(m: &Macro<L>, f: &mut [[Real; L]; Q]) {
    (0..L).for_each(|i| {
        let d = m.rho[i];
        let r = 1.0 + d;
        let (x, y, z) = (m.u[0][i], m.u[1][i], m.u[2][i]);
        let p = [m.p[0][i], m.p[1][i], m.p[2][i], m.p[3][i], m.p[4][i], m.p[5][i]];
        // Second order: the whole momentum flux less its isotropic part.
        let (xx, yy, zz) = (r * x * x + p[0], r * y * y + p[1], r * z * z + p[2]);
        let (xy, xz, yz) = (r * x * y + p[3], r * x * z + p[4], r * y * z + p[5]);
        let base = d - 1.5 * (xx + yy + zz);
        // Third order: a_abc = ρ u_a u_b u_c + u_a p_bc + u_b p_ac + u_c p_ab.
        let xyy = r * x * y * y + 2.0 * y * p[3] + x * p[1];
        let xzz = r * x * z * z + 2.0 * z * p[4] + x * p[2];
        let yxx = r * y * x * x + 2.0 * x * p[3] + y * p[0];
        let yzz = r * y * z * z + 2.0 * z * p[5] + y * p[2];
        let zxx = r * z * x * x + 2.0 * x * p[4] + z * p[0];
        let zyy = r * z * y * y + 2.0 * y * p[5] + z * p[1];
        let (px, mx) = (4.5 * (xyy + xzz), 4.5 * (xyy - xzz));
        let (py, my) = (4.5 * (yxx + yzz), 4.5 * (yxx - yzz));
        let (pz, mz) = (4.5 * (zxx + zyy), 4.5 * (zxx - zyy));
        let (jx, jy, jz) = (3.0 * r * x, 3.0 * r * y, 3.0 * r * z);
        f[0][i] = W0 * base;
        let mut pair = |a: usize, w: Real, even: Real, odd: Real| {
            f[a][i] = w * (even + odd);
            f[a + 1][i] = w * (even - odd);
        };
        pair(1, W1, base + 4.5 * xx, jx - 2.0 * px);
        pair(3, W1, base + 4.5 * yy, jy - 2.0 * py);
        pair(5, W1, base + 4.5 * zz, jz - 2.0 * pz);
        pair(7, W2, base + 4.5 * (xx + yy + 2.0 * xy), jx + jy + (px + mx) + (py + my));
        pair(9, W2, base + 4.5 * (xx + yy - 2.0 * xy), jx - jy + (px + mx) - (py + my));
        pair(11, W2, base + 4.5 * (xx + zz + 2.0 * xz), jx + jz + (px - mx) + (pz + mz));
        pair(13, W2, base + 4.5 * (xx + zz - 2.0 * xz), jx - jz + (px - mx) - (pz + mz));
        pair(15, W2, base + 4.5 * (yy + zz + 2.0 * yz), jy + jz + (py - my) + (pz - mz));
        pair(17, W2, base + 4.5 * (yy + zz - 2.0 * yz), jy - jz + (py - my) - (pz - mz));
    });
}

/// The further values a cell keeps for the subgrid model: τ and the mean strain rate.
const EDDY: usize = 7;

/// How a level's cells relax: τ of the fluid's own viscosity, and `18 √2 C_s²` (0: no subgrid model).
#[derive(Debug, Clone, Copy)]
struct Relax {
    tau: Real,
    subgrid: Real,
    /// The part of the mean strain rate a step renews.
    renew: Real,
}

impl Relax {
    /// τ with the subgrid model where the stress before the collision is `p` and the mean strain
    /// rate so far `mean`, which gains the present one: τ₀ + 3 C_s² √2 (|S| − |⟨S⟩|).
    #[inline(always)]
    fn tau_of_stress(&self, rho: Real, p: [Real; 6], mean: &mut [Real; 6]) -> Real {
        let size = |p: &[Real; 6]| (p[0] * p[0] + p[1] * p[1] + p[2] * p[2] + 2.0 * (p[3] * p[3] + p[4] * p[4] + p[5] * p[5])).sqrt();
        let still = self.tau - self.subgrid * size(mean) / 6.0;
        let tau = (0.5 * (still + (still * still + self.subgrid * size(&p) / (1.0 + rho)).sqrt())).max(self.tau);
        let k = -1.5 / ((1.0 + rho) * tau);
        for (m, p) in mean.iter_mut().zip(p) {
            *m += self.renew * (k * p - *m);
        }
        tau
    }

    /// The stress after a collision at the strain rate `s` and `eddy` more than the air's own τ
    /// (`p = −⅔ ρ τ S`, times `1 − 1/τ`).
    #[inline(always)]
    fn stress(&self, rho: Real, s: [Real; 6], eddy: Real) -> ([Real; 6], Real) {
        let tau = self.tau + eddy;
        let k = -(2.0 / 3.0) * (1.0 + rho) * (tau - 1.0);
        (s.map(|v| k * v), tau)
    }

    /// The strain rate behind the stress `p` left by a collision at `tau`.
    #[inline(always)]
    fn strain(&self, rho: Real, p: [Real; 6], tau: Real) -> [Real; 6] {
        let k = -1.5 / ((1.0 + rho) * (tau - 1.0));
        p.map(|v| k * v)
    }
}

/// Collide the arrived populations `f`, the fluid's velocity raised by `push`; the relaxation
/// time of each cell goes to `tau`.
#[inline(always)]
fn collide<const L: usize>(f: &mut [[Real; L]; Q], relax: Relax, push: [Real; 3], tau: &mut [Real; L], mean: &mut [[Real; L]; 6]) {
    let mut m = moments(f);
    if relax.subgrid > 0.0 {
        for (i, t) in tau.iter_mut().enumerate() {
            let mut own = std::array::from_fn(|a| mean[a][i]);
            *t = relax.tau_of_stress(m.rho[i], std::array::from_fn(|a| m.p[a][i]), &mut own);
            for (row, v) in mean.iter_mut().zip(own) {
                row[i] = v;
            }
        }
    } else {
        *tau = [relax.tau; L];
    }
    for p in &mut m.p {
        for (v, t) in p.iter_mut().zip(&*tau) {
            *v *= 1.0 - 1.0 / t;
        }
    }
    for (u, d) in m.u.iter_mut().zip(push) {
        for v in u.iter_mut() {
            *v += d;
        }
    }
    populations(&m, f);
}

/// A box of cells in its level's own coordinates (cells counted from the anchor), `lo..hi`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Block {
    pub lo: [i64; 3],
    pub hi: [i64; 3],
}

impl Block {
    /// Its cells, `usize::MAX` when they are more.
    pub(super) fn cells(&self) -> usize {
        (0..3).fold(1, |n: usize, a| n.saturating_mul(usize::try_from(self.hi[a].saturating_sub(self.lo[a])).unwrap_or(0)))
    }

    pub(super) fn holds(&self, p: [i64; 3]) -> bool {
        (0..3).all(|a| (self.lo[a]..self.hi[a]).contains(&p[a]))
    }

    /// This box in the cells of the next coarser level.
    fn halved(&self) -> Block {
        Block { lo: self.lo.map(|v| v.div_euclid(2)), hi: self.hi.map(|v| v.div_euclid(2)) }
    }

    fn grown(&self, by: i64) -> Block {
        Block { lo: self.lo.map(|v| v.saturating_sub(by)), hi: self.hi.map(|v| v.saturating_add(by)) }
    }

    /// The smallest box around both.
    fn around(&self, other: &Block) -> Block {
        Block { lo: [0, 1, 2].map(|a| self.lo[a].min(other.lo[a])), hi: [0, 1, 2].map(|a| self.hi[a].max(other.hi[a])) }
    }

    /// The cells between the two boxes along the axis they stand furthest apart on (negative
    /// where they overlap).
    fn apart(&self, other: &Block) -> i64 {
        (0..3).map(|a| self.lo[a].max(other.lo[a]).saturating_sub(self.hi[a].min(other.hi[a]))).fold(i64::MIN, i64::max)
    }
}

/// One box of a level's cells, inside one of the next coarser level's.
#[derive(Debug, Clone, PartialEq)]
struct Zone {
    own: Block,
    level: usize,
    /// The zone it lies in (its own number for the outermost).
    parent: usize,
    /// Whether some body's walls lie on its cells, and not on a finer zone's inside it.
    walls: bool,
}

/// The nested boxes: zone 0 (level 0) the whole tunnel, each further level half the spacing of
/// the last, every zone after the one it lies in.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Nest {
    /// Where every level counts its cells from.
    pub anchor: [f64; 3],
    /// The finest level's spacing.
    pub finest: f64,
    levels: usize,
    zones: Vec<Zone>,
    /// The level each part's walls lie on.
    part_levels: Vec<usize>,
}

impl Nest {
    pub(super) fn spacing(&self, level: usize) -> f64 {
        self.finest * self.coarser(level)
    }

    /// A level's spacing in the finest level's.
    fn coarser(&self, level: usize) -> f64 {
        2f64.powi((self.levels - 1).saturating_sub(level).min(1000) as i32)
    }

    /// Cell updates in one step of the coarsest level.
    pub(super) fn work(&self) -> usize {
        self.zones
            .iter()
            .fold(0, |n: usize, z| n.saturating_add(z.own.cells().saturating_mul(1usize.checked_shl(z.level as u32).unwrap_or(usize::MAX))))
    }

    pub(super) fn cells(&self) -> usize {
        self.zones.iter().fold(0, |n: usize, z| n.saturating_add(z.own.cells()))
    }

    /// The boxes of the finer zones in zone `z`, in its own cells.
    fn covered(&self, z: usize) -> Vec<Block> {
        self.zones.iter().skip(z + 1).filter(|f| f.parent == z).map(|f| f.own.halved()).collect()
    }

    /// The spacing at part `p`'s walls.
    fn part_spacing(&self, p: usize) -> f64 {
        self.spacing(self.part_levels.get(p).copied().unwrap_or(self.levels - 1))
    }

    /// The coarsest spacing at any body's walls.
    pub(super) fn wall_spacing(&self) -> f64 {
        (0..self.part_levels.len()).map(|p| self.part_spacing(p)).fold(self.finest, f64::max)
    }
}

/// A wall link of a cell: the population `q` that comes back from the wall.
#[derive(Debug, Clone, Copy)]
struct Link {
    q: u8,
    /// 0 halfway, 1 linear, 2 quadratic (in the link's far half as far as [`far_half`] goes).
    order: u8,
    /// The fluid's share of the link.
    share: Real,
    body: u32,
}

/// The most weight the rule for a wall in a link's far half may take off with the next cell.
///
/// By itself the quadratic rule takes off up to a third, and grows noise at cells whose one link
/// ends just short of the next centre. On 21 bars turned against the cells by up to 45° about one
/// or two axes, 0.33 blew up from τ − ½ = 0.02 down, 0.2 from 0.008 and 0.15 from 0.002; with 0.1
/// all kept as smooth as with the linear rule down to 0.0005, with the subgrid model and without.
const FAR_WEIGHT: f64 = 0.1;

/// Bouzidi's rule for a wall at `share` ≥ ½ of a link: the quadratic one as far as [`FAR_WEIGHT`]
/// allows, the rest linear. `out` leaves for the wall, `same` and `next_same` leave the cell and
/// the next one away from it.
#[inline(always)]
fn far_half(share: f64, out: f64, same: f64, next_same: f64) -> f64 {
    let linear = bouzidi(share, out, 0.0, same, 0.0);
    let off = (2.0 * share - 1.0) / (2.0 * share + 1.0);
    let part = if off > FAR_WEIGHT { FAR_WEIGHT / off } else { 1.0 };
    linear + part * (bouzidi_quadratic(share, out, 0.0, 0.0, same, next_same) - linear)
}

/// A cell at a wall: its place in its slab and its links.
#[derive(Debug, Clone, Copy)]
struct WallCell {
    at: u32,
    first: u32,
    last: u32,
}

/// One slab's cells: runs of plain cells `(start, length)`, and those at walls.
#[derive(Debug, Clone, Default)]
struct Slab {
    runs: Vec<(u32, u32)>,
    walls: Vec<WallCell>,
}

/// One level's cells. Populations are stored slab by slab (`z`), then by direction, then by row,
/// so that a slab is one contiguous part written by one task.
struct Level {
    /// The cells it owns, and with its ghosts or its rim.
    own: Block,
    all: Block,
    n: [usize; 3],
    /// Values per slab: a plane for every direction, and one for τ with the subgrid model.
    slab: usize,
    f: Vec<Real>,
    g: Vec<Real>,
    slabs: Vec<Slab>,
    links: Vec<Link>,
    /// Its cells inside the bodies whose walls lie on it (empty for none).
    solid: Vec<bool>,
    relax: Relax,
    /// Sums of density and velocity over the samples of a window.
    sums: Vec<[f32; 4]>,
}

/// The transfer between a level and the next finer one.
struct Seam {
    /// Coarse cells whose state the ghosts read (level cell numbers).
    read: Vec<u32>,
    /// Per ring cell (a coarse cell just outside the finer box): its 27 places in `read`.
    ring: Vec<[u32; 27]>,
    /// Per finer slab: `(place in the slab, ring cell × 8 + child)`.
    ghosts: Vec<Vec<(u32, u32)>>,
    /// Per coarse slab: `(place in the slab, first child's place in the finer level)`.
    covered: Vec<Vec<(u32, [u32; 3])>>,
    states: Vec<State>,
    children: Vec<[[Real; 8]; Q + 1]>,
}

impl Level {
    /// `own` a box of a nest whose cells keep to [`MOST_CELLS`].
    fn new(own: Block, margin: i64, relax: Relax) -> Level {
        let all = own.grown(margin);
        let n = [0, 1, 2].map(|a| (all.hi[a] - all.lo[a]).max(0) as usize);
        let planes = Q + if relax.subgrid > 0.0 { EDDY } else { 0 };
        let slab = planes * n[0] * n[1];
        let total = slab * n[2];
        Level {
            own,
            all,
            n,
            slab,
            f: vec![0.0; total],
            g: vec![0.0; total],
            slabs: vec![Slab::default(); n[2]],
            links: Vec::new(),
            solid: Vec::new(),
            relax,
            sums: vec![[0.0; 4]; n[0] * n[1] * n[2]],
        }
    }

    fn plane(&self) -> usize {
        self.n[0] * self.n[1]
    }

    fn is_solid(&self, p: [i64; 3]) -> bool {
        self.solid.get(self.number(p)).copied().unwrap_or(false)
    }

    fn number(&self, p: [i64; 3]) -> usize {
        let q = [0, 1, 2].map(|a| (p[a] - self.all.lo[a]) as usize);
        q[0] + self.n[0] * (q[1] + self.n[1] * q[2])
    }

    fn place(&self, c: usize) -> [i64; 3] {
        let [nx, ny, _] = self.n;
        [self.all.lo[0] + (c % nx) as i64, self.all.lo[1] + ((c / nx) % ny) as i64, self.all.lo[2] + (c / (nx * ny)) as i64]
    }

    /// Where population `q` of cell `c` is stored.
    #[inline(always)]
    fn at(&self, c: usize, q: usize) -> usize {
        let plane = self.plane();
        (c / plane) * self.slab + q * plane + c % plane
    }

    /// The states of up to [`LANES`] `cells`.
    fn states(&self, f: &[Real], cells: &[u32], out: &mut [State]) {
        let plane = self.plane();
        let mut lanes = [[0.0; LANES]; Q];
        let mut tau = [self.relax.tau; LANES];
        for (i, c) in cells.iter().enumerate().take(LANES) {
            let first = (*c as usize / plane) * self.slab + *c as usize % plane;
            for (q, lane) in lanes.iter_mut().enumerate() {
                lane[i] = f[first + q * plane];
            }
            if self.relax.subgrid > 0.0 {
                tau[i] = f[first + Q * plane];
            }
        }
        let m = moments(&lanes);
        for (i, s) in out.iter_mut().enumerate().take(LANES) {
            let e = self.relax.strain(m.rho[i], m.p.map(|v| v[i]), tau[i]);
            *s = [m.rho[i], m.u[0][i], m.u[1][i], m.u[2][i], e[0], e[1], e[2], e[3], e[4], e[5], tau[i] - self.relax.tau];
        }
    }

    /// Split the level's cells into runs and wall cells: those it owns or steps as ghosts, less
    /// the `solid` ones and those the next level's boxes cover.
    fn sort_cells(&mut self, covered: &[Block], links: &[(u32, Link)], solid: Vec<bool>) {
        // Every cell but the outermost layer steps.
        let inner = self.all.grown(-1);
        let plane = self.plane();
        let mut firsts = links.iter().map(|(c, _)| *c as usize).peekable();
        let mut slabs = vec![Slab::default(); self.n[2]];
        let mut next = 0u32;
        for (k, slab) in slabs.iter_mut().enumerate() {
            for r in 0..plane {
                let c = k * plane + r;
                let p = self.place(c);
                let first = next;
                while firsts.peek() == Some(&c) {
                    firsts.next();
                    next += 1;
                }
                if !inner.holds(p) || solid.get(c).copied().unwrap_or(false) || covered.iter().any(|b| b.holds(p)) {
                    continue;
                }
                if next > first {
                    slab.walls.push(WallCell { at: r as u32, first, last: next });
                } else if let Some((_, len)) = slab.runs.last_mut().filter(|(s, l)| (*s + *l) as usize == r && r % self.n[0] != 0) {
                    *len += 1;
                } else {
                    slab.runs.push((r as u32, 1));
                }
            }
        }
        self.slabs = slabs;
        self.links = links.iter().map(|(_, l)| *l).collect();
        self.solid = solid;
    }

    /// One time step: every cell takes its neighbours' populations and collides. `forces` gains
    /// the momentum the walls took, by body.
    fn step(&mut self, push: [Real; 3], forces: &mut [[f64; 3]]) {
        let plane = self.plane();
        let planes = self.slab / plane;
        let nx = self.n[0] as i64;
        let (src, relax, links, slabs) = (&self.f, self.relax, &self.links, &self.slabs);
        let slab_len = self.slab;
        // Where each direction comes from, against this cell's own place.
        let from: [i64; Q] =
            std::array::from_fn(|q| q as i64 * plane as i64 - i64::from(C[q][0]) - nx * i64::from(C[q][1]) - slab_len as i64 * i64::from(C[q][2]));
        let bodies = forces.len();
        let mut tasks: Vec<(&mut [Real], Vec<[f64; 3]>)> = self.g.chunks_mut(slab_len).map(|s| (s, Vec::new())).collect();
        parallel::for_each_mut(&mut tasks, |k, (out, force)| {
            let Some(slab) = slabs.get(k) else { return };
            let base = (k * slab_len) as i64;
            let mut f = [[0.0; LANES]; Q];
            let mut tau = [0.0; LANES];
            let mut mean = [[0.0; LANES]; 6];
            let of_mean = |a: usize, r: usize| (Q + 1 + a) * plane + r;
            for &(start, len) in &slab.runs {
                let (mut r, end) = (start as usize, (start + len) as usize);
                while r < end {
                    // A long run's last lanes go over some of its cells again, to the same result.
                    if end - r < LANES && len as usize >= LANES {
                        r = end - LANES;
                    }
                    let w = (end - r).min(LANES);
                    let read = |q: usize| &src[(base + from[q] + r as i64) as usize..];
                    // Whole lanes copy without a call for each.
                    if w == LANES {
                        for (q, lane) in f.iter_mut().enumerate() {
                            if let Some(cells) = read(q).first_chunk::<LANES>() {
                                *lane = *cells;
                            }
                        }
                        if planes > Q {
                            for (a, lane) in mean.iter_mut().enumerate() {
                                let s = base as usize + of_mean(a, r);
                                lane[..w].copy_from_slice(&src[s..s + w]);
                            }
                        }
                        collide(&mut f, relax, push, &mut tau, &mut mean);
                        for (q, lane) in f.iter().enumerate() {
                            if let Some(cells) = out[q * plane + r..].first_chunk_mut::<LANES>() {
                                *cells = *lane;
                            }
                        }
                    } else {
                        for (q, lane) in f.iter_mut().enumerate() {
                            lane[..w].copy_from_slice(&read(q)[..w]);
                        }
                        if planes > Q {
                            for (a, lane) in mean.iter_mut().enumerate() {
                                let s = base as usize + of_mean(a, r);
                                lane[..w].copy_from_slice(&src[s..s + w]);
                            }
                        }
                        collide(&mut f, relax, push, &mut tau, &mut mean);
                        for (q, lane) in f.iter().enumerate() {
                            out[q * plane + r..q * plane + r + w].copy_from_slice(&lane[..w]);
                        }
                    }
                    if planes > Q {
                        out[Q * plane + r..Q * plane + r + w].copy_from_slice(&tau[..w]);
                        for (a, lane) in mean.iter().enumerate() {
                            out[of_mean(a, r)..of_mean(a, r) + w].copy_from_slice(&lane[..w]);
                        }
                    }
                    r += w;
                }
            }
            if slab.walls.is_empty() {
                return;
            }
            force.resize(bodies, [0.0; 3]);
            let mut one = [[0.0; 1]; Q];
            let mut tau = [0.0; 1];
            for cell in &slab.walls {
                let r = cell.at as i64;
                for (q, v) in one.iter_mut().enumerate() {
                    v[0] = src[(base + from[q] + r) as usize];
                }
                let here = base + r;
                for l in &links[cell.first as usize..cell.last as usize] {
                    let q = l.q as usize;
                    let back = opposite(q);
                    // A step further from the wall, along `q`.
                    let away = q as i64 * plane as i64 - from[q];
                    let read = |q: usize, n: i64| src[(here + q as i64 * plane as i64 + n * away) as usize];
                    let out = f64::from(read(back, 0));
                    let share = f64::from(l.share);
                    let v = match l.order {
                        2 if share < 0.5 => bouzidi_quadratic(share, out, f64::from(read(back, 1)), f64::from(read(back, 2)), 0.0, 0.0),
                        2 => far_half(share, out, f64::from(read(q, 0)), f64::from(read(q, 1))),
                        1 if share < 0.5 => bouzidi(share, out, f64::from(read(back, 1)), 0.0, 0.0),
                        1 => bouzidi(share, out, 0.0, f64::from(read(q, 0)), 0.0),
                        _ => out,
                    };
                    one[q][0] = v as Real;
                    if let Some(total) = force.get_mut(l.body as usize) {
                        for a in 0..3 {
                            total[a] -= f64::from(C[q][a]) * (out + v);
                        }
                    }
                }
                let mut mean: [[Real; 1]; 6] = Default::default();
                if planes > Q {
                    mean = std::array::from_fn(|a| [src[base as usize + of_mean(a, cell.at as usize)]]);
                }
                collide(&mut one, relax, push, &mut tau, &mut mean);
                for (q, v) in one.iter().enumerate() {
                    out[q * plane + cell.at as usize] = v[0];
                }
                if planes > Q {
                    out[Q * plane + cell.at as usize] = tau[0];
                    for (a, v) in mean.iter().enumerate() {
                        out[of_mean(a, cell.at as usize)] = v[0];
                    }
                }
            }
        });
        for (_, part) in &tasks {
            for (sum, p) in forces.iter_mut().zip(part) {
                for a in 0..3 {
                    sum[a] += p[a];
                }
            }
        }
        drop(tasks);
        std::mem::swap(&mut self.f, &mut self.g);
    }

    /// Set the outer box's rim: `stream` at the inlet, the reference density at the outlet, slip
    /// on the sides (the stream's own speed through them).
    fn set_rim(&mut self, rim: &[(u32, u32)], ports: Ports, stream: [Real; 3]) {
        for &(cell, inside) in rim {
            let cell = cell as usize;
            let mut state = [[0.0; VALUES]; 1];
            self.states(&self.f, &[inside], &mut state);
            let [mut s] = state;
            let p = self.place(cell);
            for a in 0..3 {
                if a != ports.axis && (p[a] < self.own.lo[a] || p[a] >= self.own.hi[a]) {
                    s[1 + a] = stream[a];
                }
            }
            if ports.is_inlet(&self.own, p) {
                s[1..4].copy_from_slice(&stream);
            } else if ports.is_outlet(&self.own, p) {
                s[0] = 0.0;
            }
            self.write(cell, s);
        }
    }

    fn write(&mut self, c: usize, s: State) {
        let (p, tau) = self.relax.stress(s[0], [s[4], s[5], s[6], s[7], s[8], s[9]], s[10]);
        let mut f = [[0.0; 1]; Q];
        populations(&Macro { rho: [s[0]], u: [[s[1]], [s[2]], [s[3]]], p: p.map(|v| [v]) }, &mut f);
        for (q, v) in f.iter().enumerate() {
            let at = self.at(c, q);
            self.f[at] = v[0];
        }
        if self.relax.subgrid > 0.0 {
            let at = self.at(c, Q);
            self.f[at] = tau;
        }
    }

    /// Add every cell's present density and velocity to its sums (between steps the ghosts, the
    /// rim and the covered cells next to the finer box hold the flow's state too).
    fn sample(&mut self) {
        let plane = self.plane();
        let (src, slab_len) = (&self.f, self.slab);
        parallel::chunks_mut(&mut self.sums, plane, |k, sums| {
            for (i, part) in sums.chunks_mut(LANES).enumerate() {
                let mut f = [[0.0; LANES]; Q];
                for (q, lane) in f.iter_mut().enumerate() {
                    let s = k * slab_len + q * plane + i * LANES;
                    lane[..part.len()].copy_from_slice(&src[s..s + part.len()]);
                }
                let m = moments(&f);
                for (o, s) in part.iter_mut().enumerate() {
                    *s = [s[0] + m.rho[o], s[1] + m.u[0][o], s[2] + m.u[1][o], s[3] + m.u[2][o]];
                }
            }
        });
    }
}

impl Level {
    /// Every cell's present velocity, times `to_speed`, and its eddy diffusivity, what τ is
    /// above the air's own times `to_spread`.
    fn read(&self, to_speed: f64, to_spread: f64, out: &mut [[f32; 4]]) {
        let plane = self.plane();
        let (to_speed, to_spread) = (to_speed as f32, to_spread as f32);
        parallel::chunks_mut(out, plane, |k, out| {
            for (i, part) in out.chunks_mut(LANES).enumerate() {
                let first = k * self.slab + i * LANES;
                let mut f = [[0.0; LANES]; Q];
                for (q, lane) in f.iter_mut().enumerate() {
                    let s = first + q * plane;
                    lane[..part.len()].copy_from_slice(&self.f[s..s + part.len()]);
                }
                let m = moments(&f);
                for (o, v) in part.iter_mut().enumerate() {
                    let eddy = if self.relax.subgrid > 0.0 { (self.f[first + Q * plane + o] - self.relax.tau).max(0.0) * to_spread } else { 0.0 };
                    *v = [m.u[0][o] * to_speed, m.u[1][o] * to_speed, m.u[2][o] * to_speed, eddy];
                }
            }
        });
    }
}

/// The inlet and the outlet of the outer box.
#[derive(Debug, Clone, Copy)]
struct Ports {
    axis: usize,
    /// Whether the flow runs up the axis.
    up: bool,
}

impl Ports {
    fn is_inlet(&self, own: &Block, p: [i64; 3]) -> bool {
        if self.up { p[self.axis] < own.lo[self.axis] } else { p[self.axis] >= own.hi[self.axis] }
    }

    fn is_outlet(&self, own: &Block, p: [i64; 3]) -> bool {
        if self.up { p[self.axis] >= own.hi[self.axis] } else { p[self.axis] < own.lo[self.axis] }
    }
}

/// Quadratic interpolation weights of the coarse cells before, at and after, a quarter of a cell
/// before (`0`) or after (`1`) the middle one's centre.
const QUARTER: [[Real; 3]; 2] = [[0.15625, 0.9375, -0.09375], [-0.09375, 0.9375, 0.15625]];

impl Seam {
    fn new(coarse: &Level, fine: &Level) -> Seam {
        let inner = fine.own.halved();
        let outer = inner.grown(1);
        let mut read = Vec::new();
        let mut number = vec![u32::MAX; coarse.n.iter().product()];
        let mut ring = Vec::new();
        let mut ghosts = vec![Vec::new(); fine.n[2]];
        let plane = fine.plane();
        for z in outer.lo[2]..outer.hi[2] {
            for y in outer.lo[1]..outer.hi[1] {
                for x in outer.lo[0]..outer.hi[0] {
                    if inner.holds([x, y, z]) {
                        continue;
                    }
                    let r = ring.len() as u32;
                    ring.push(std::array::from_fn(|i| {
                        let c = coarse.number([x + (i % 3) as i64 - 1, y + ((i / 3) % 3) as i64 - 1, z + (i / 9) as i64 - 1]);
                        if number[c] == u32::MAX {
                            number[c] = read.len() as u32;
                            read.push(c as u32);
                        }
                        number[c]
                    }));
                    for child in 0..8u32 {
                        let c = fine.number([2 * x + i64::from(child & 1), 2 * y + i64::from((child >> 1) & 1), 2 * z + i64::from(child >> 2)]);
                        ghosts[c / plane].push(((c % plane) as u32, 8 * r + child));
                    }
                }
            }
        }
        // The first layer inside the finer box: what the coarser cells outside stream from and
        // the ghosts interpolate from.
        let deep = inner.grown(-1);
        let mut covered = vec![Vec::new(); coarse.n[2]];
        let coarse_plane = coarse.plane();
        for z in inner.lo[2]..inner.hi[2] {
            for y in inner.lo[1]..inner.hi[1] {
                for x in inner.lo[0]..inner.hi[0] {
                    if deep.holds([x, y, z]) {
                        continue;
                    }
                    let c = coarse.number([x, y, z]);
                    let first = [x, y, z].map(|v| 2 * v);
                    let at = [0, 1, 2].map(|a| (first[a] - fine.all.lo[a]) as u32);
                    covered[c / coarse_plane].push(((c % coarse_plane) as u32, at));
                }
            }
        }
        let (states, children) = (vec![[0.0; VALUES]; read.len()], vec![[[0.0; 8]; Q + 1]; ring.len()]);
        Seam { read, ring, ghosts, covered, states, children }
    }

    /// Fill the finer level's ghosts from the coarser one.
    fn refine(&mut self, coarse: &Level, fine: &mut Level) {
        let read = &self.read;
        parallel::chunks_mut(&mut self.states, 32 * LANES, |k, part| {
            for (out, cells) in part.chunks_mut(LANES).zip(read[k * 32 * LANES..].chunks(LANES)) {
                coarse.states(&coarse.f, cells, out);
            }
        });
        let (states, ring, relax) = (&self.states, &self.ring, fine.relax);
        parallel::chunks_mut(&mut self.children, 128, |k, part| {
            for (out, cells) in part.iter_mut().zip(&ring[k * 128..]) {
                // One axis after the other: 27 values, 2 × 9, 4 × 3, 8.
                let get = |i: usize| states[cells[i] as usize];
                let line =
                    |a: &State, b: &State, c: &State, w: [Real; 3]| -> State { std::array::from_fn(|v| w[0] * a[v] + w[1] * b[v] + w[2] * c[v]) };
                let mut rows = [[0.0; VALUES]; 18];
                for r in 0..9 {
                    let (a, b, c) = (get(3 * r), get(3 * r + 1), get(3 * r + 2));
                    rows[2 * r] = line(&a, &b, &c, QUARTER[0]);
                    rows[2 * r + 1] = line(&a, &b, &c, QUARTER[1]);
                }
                let mut planes = [[0.0; VALUES]; 12];
                for (o, plane) in planes.iter_mut().enumerate() {
                    let (z, y, x) = (o / 4, (o >> 1) & 1, o & 1);
                    *plane = line(&rows[6 * z + x], &rows[6 * z + 2 + x], &rows[6 * z + 4 + x], QUARTER[y]);
                }
                let mut m = Macro { rho: [0.0; 8], u: [[0.0; 8]; 3], p: [[0.0; 8]; 6] };
                for o in 0..8 {
                    let s = line(&planes[o & 3], &planes[4 + (o & 3)], &planes[8 + (o & 3)], QUARTER[o >> 2]);
                    m.rho[o] = s[0];
                    for a in 0..3 {
                        m.u[a][o] = s[1 + a];
                    }
                    // A strain rate per finer step is half that per coarser step.
                    let (p, tau) = relax.stress(s[0], [4, 5, 6, 7, 8, 9].map(|a| 0.5 * s[a]), (0.5 * s[10]).max(0.0));
                    for (row, v) in m.p.iter_mut().zip(p) {
                        row[o] = v;
                    }
                    out[Q][o] = tau;
                }
                if let Some(f) = out.first_chunk_mut::<Q>() {
                    populations(&m, f);
                }
            }
        });
        let (ghosts, children, plane, planes) = (&self.ghosts, &self.children, fine.plane(), (fine.slab / fine.plane()).min(Q + 1));
        parallel::chunks_mut(&mut fine.f, fine.slab, |k, slab| {
            for &(at, from) in ghosts.get(k).into_iter().flatten() {
                let child = &children[from as usize / 8];
                for q in 0..planes {
                    slab[q * plane + at as usize] = child[q][from as usize % 8];
                }
            }
        });
    }

    /// Set the coarser cells just inside the finer box to the mean of their eight.
    fn coarsen(&self, coarse: &mut Level, fine: &Level) {
        let (plane, planes, relax) = (coarse.plane(), coarse.slab / coarse.plane(), coarse.relax);
        let covered = &self.covered;
        parallel::chunks_mut(&mut coarse.f, coarse.slab, |k, slab| {
            for &(at, first) in covered.get(k).into_iter().flatten() {
                let first = first.map(|v| v as usize);
                let cells: [u32; 8] = std::array::from_fn(|o| {
                    (first[0] + (o & 1) + fine.n[0] * (first[1] + ((o >> 1) & 1) + fine.n[1] * (first[2] + (o >> 2)))) as u32
                });
                let mut children = [[0.0; VALUES]; 8];
                fine.states(&fine.f, &cells, &mut children);
                let s: State = std::array::from_fn(|v| children.iter().map(|c| c[v]).sum::<Real>() * if v < 4 { 0.125 } else { 0.25 });
                let (p, tau) = relax.stress(s[0], [s[4], s[5], s[6], s[7], s[8], s[9]], s[10]);
                let mut f = [[0.0; 1]; Q];
                populations(&Macro { rho: [s[0]], u: [[s[1]], [s[2]], [s[3]]], p: p.map(|v| [v]) }, &mut f);
                for (q, v) in f.iter().enumerate() {
                    slab[q * plane + at as usize] = v[0];
                }
                if planes > Q {
                    slab[Q * plane + at as usize] = tau;
                }
            }
        });
    }
}

/// The zones, stepped together.
struct Tunnel {
    zones: Vec<Level>,
    /// Per zone: its level, the zones inside it, and what a step's force on it counts in one step
    /// of the coarsest level, in the finest level's lattice units.
    depth: Vec<usize>,
    inner: Vec<Vec<usize>>,
    share: Vec<f64>,
    /// Per zone, its transfer with the one around it (`None` for the outermost).
    seams: Vec<Option<Seam>>,
    /// The outer rim's cells, each with the cell inside it whose state it takes.
    rim: Vec<(u32, u32)>,
    ports: Ports,
    /// The momentum each body took in one step of the coarsest level (finest lattice units).
    forces: Vec<[f64; 3]>,
}

/// How a run's walls came out.
#[derive(Debug, Clone, Copy, Default)]
struct WallCount {
    links: usize,
    halfway: usize,
}

/// `Err` when the study was cancelled.
pub(super) fn go_on() -> Result<(), WorkerError> {
    progress::check().map_err(WorkerError::Model)
}

/// `f(i)` for `i` in `0..count` in index order, in parallel by `batch`; a cancelled study stops
/// between two batches.
fn map_cancellable<T: Send>(count: usize, batch: usize, f: impl Fn(usize) -> T + Sync + Send) -> Result<Vec<T>, WorkerError> {
    let mut out = Vec::with_capacity(count);
    for part in parallel::blocks(count, batch) {
        go_on()?;
        out.extend(parallel::map(part.len(), |i| f(part.start + i)));
    }
    Ok(out)
}

impl Tunnel {
    fn new(
        nest: &Nest,
        obstacles: &[Obstacle],
        axis: usize,
        up: bool,
        tau_excess: f64,
        smagorinsky: f64,
        calm: f64,
    ) -> Result<(Tunnel, WallCount), WorkerError> {
        let subgrid = (18.0 * 2f64.sqrt() * smagorinsky * smagorinsky) as Real;
        let mut walls = WallCount::default();
        let solids: Vec<Solid<'_>> = obstacles.iter().map(Solid::new).collect();
        let mut zones: Vec<Level> = Vec::with_capacity(nest.zones.len());
        for (z, zone) in nest.zones.iter().enumerate() {
            go_on()?;
            let excess = tau_excess / nest.coarser(zone.level);
            let mut level = Level::new(
                zone.own,
                if z == 0 { RIM } else { GHOSTS },
                Relax { tau: (0.5 + excess) as Real, subgrid, renew: (calm * 2f64.powi(-(zone.level.min(60) as i32))) as Real },
            );
            let covered = nest.covered(z);
            let (solid, links) =
                if zone.walls { wall_links(&level, nest, zone.level, &covered, &solids, &mut walls)? } else { (Vec::new(), Vec::new()) };
            level.sort_cells(&covered, &links, solid);
            zones.push(level);
        }
        let mut seams = Vec::with_capacity(zones.len());
        for (z, zone) in nest.zones.iter().enumerate() {
            go_on()?;
            seams.push(zones.get(zone.parent).zip(zones.get(z)).filter(|_| zone.parent < z).map(|(coarse, fine)| Seam::new(coarse, fine)));
        }
        let mut rim = Vec::new();
        if let Some(outer) = zones.first() {
            for c in 0..outer.n.iter().product() {
                let p = outer.place(c);
                if !outer.own.holds(p) {
                    let inside = [0, 1, 2].map(|a| p[a].clamp(outer.own.lo[a], outer.own.hi[a] - 1));
                    rim.push((c as u32, outer.number(inside) as u32));
                }
            }
        }
        let count = zones.len();
        let inner = (0..count).map(|z| (z + 1..count).filter(|f| nest.zones.get(*f).is_some_and(|f| f.parent == z)).collect()).collect();
        // A force per step scales with the spacing's square, and a level takes 2^level steps.
        let share = nest.zones.iter().map(|z| nest.coarser(z.level).powi(2) / 2f64.powi(z.level.min(1000) as i32)).collect();
        let depth = nest.zones.iter().map(|z| z.level).collect();
        let forces = vec![[0.0; 3]; obstacles.len()];
        Ok((Tunnel { zones, depth, inner, share, seams, rim, ports: Ports { axis, up }, forces }, walls))
    }

    /// One step of the coarsest level (and of every finer one inside it), the outer box's speed
    /// ending at `stream`, up by `push`.
    fn step(&mut self, stream: [Real; 3], push: [Real; 3]) {
        self.forces.fill([0.0; 3]);
        self.advance(0, stream, push);
    }

    fn advance(&mut self, z: usize, stream: [Real; 3], push: [Real; 3]) {
        let Some(level) = self.zones.get_mut(z) else { return };
        if level.links.is_empty() {
            level.step(push, &mut []);
        } else {
            let mut forces = vec![[0.0; 3]; self.forces.len()];
            level.step(push, &mut forces);
            let share = self.share.get(z).copied().unwrap_or(1.0);
            for (sum, f) in self.forces.iter_mut().zip(forces) {
                for a in 0..3 {
                    sum[a] += share * f[a];
                }
            }
        }
        if z == 0 {
            level.set_rim(&self.rim, self.ports, stream);
        }
        let inner = self.inner.get(z).cloned().unwrap_or_default();
        let half = push.map(|v| 0.5 * v);
        for f in &inner {
            self.advance(*f, stream, half);
            self.advance(*f, stream, half);
        }
        // A ghost may read a coarse cell another finer box covers: all of those first.
        for back in [true, false] {
            for f in &inner {
                let (upper, lower) = self.zones.split_at_mut(*f);
                if let (Some(coarse), Some(fine), Some(Some(seam))) = (upper.get_mut(z), lower.first_mut(), self.seams.get_mut(*f)) {
                    if back {
                        seam.coarsen(coarse, fine);
                    } else {
                        seam.refine(coarse, fine);
                    }
                }
            }
        }
    }
}

/// Wall links, each after the number of its fluid cell.
type CellLinks = Vec<(u32, Link)>;

/// A body with its triangles' tree and its bounding box.
pub(super) struct Solid<'a> {
    pub obstacle: &'a Obstacle,
    pub tree: TriangleTree,
    pub lo: [f64; 3],
    pub hi: [f64; 3],
}

impl Solid<'_> {
    pub(super) fn new(obstacle: &Obstacle) -> Solid<'_> {
        let (lo, hi) = bounds(obstacle.surface.points());
        Solid { obstacle, tree: TriangleTree::new(&obstacle.surface), lo, hi }
    }
}

/// The corners of the box around `points`.
fn bounds(points: &[[f64; 3]]) -> ([f64; 3], [f64; 3]) {
    points
        .iter()
        .fold(([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]), |(lo, hi), p| ([0, 1, 2].map(|a| lo[a].min(p[a])), [0, 1, 2].map(|a| hi[a].max(p[a]))))
}

/// A zone's solid cells and its wall links, by cell, outside the finer boxes that `covered` it.
fn wall_links(
    zone: &Level,
    nest: &Nest,
    level: usize,
    covered: &[Block],
    solids: &[Solid<'_>],
    walls: &mut WallCount,
) -> Result<(Vec<bool>, CellLinks), WorkerError> {
    let h = nest.spacing(level);
    let grid = Grid { origin: [0, 1, 2].map(|a| nest.anchor[a] + zone.all.lo[a] as f64 * h), spacing: h, cells: zone.n };
    let n = grid.len();
    let mut owner = vec![u32::MAX; n];
    // The further bodies of cells that several share.
    let mut shared: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    for (b, s) in solids.iter().enumerate() {
        go_on()?;
        if (0..3).any(|a| s.hi[a] < grid.origin[a] || s.lo[a] > grid.origin[a] + grid.cells[a] as f64 * h) {
            continue;
        }
        let mut mine = vec![false; n];
        mark_inside(&s.obstacle.surface, &s.obstacle.exact, &grid, &mut mine)?;
        for (c, own) in owner.iter_mut().enumerate().filter(|(c, _)| mine[*c]) {
            if *own == u32::MAX {
                *own = b as u32;
            } else {
                shared.entry(c as u32).or_default().push(b as u32);
            }
        }
    }
    let solid: Vec<bool> = owner.iter().map(|o| *o != u32::MAX).collect();
    let inner = zone.all.grown(-1);
    let neighbour = |p: [i64; 3], q: usize, n: i64| {
        let t = [0, 1, 2].map(|a| p[a] + n * i64::from(C[q][a]));
        zone.all.holds(t).then(|| zone.number(t))
    };
    let plane = zone.plane();
    let parts = map_cancellable(zone.n[2], 32, |k| {
        let mut out = Vec::new();
        for c in k * plane..(k + 1) * plane {
            let p = zone.place(c);
            if solid[c] || !inner.holds(p) || covered.iter().any(|b| b.holds(p)) {
                continue;
            }
            for q in 1..Q {
                let Some(wall) = neighbour(p, opposite(q), 1).filter(|w| solid[*w]) else { continue };
                // Where bodies overlap, the wall is the first of their surfaces the link meets.
                let others = shared.get(&(wall as u32)).into_iter().flatten();
                let (body, share) = std::iter::once(&owner[wall])
                    .chain(others)
                    .filter_map(|b| {
                        let s = solids.get(*b as usize)?;
                        let faces = s.obstacle.surface.tri_face();
                        Some((*b, link_fraction(&s.tree, faces, &s.obstacle.exact, grid.centre(c), grid.centre(wall))?))
                    })
                    .reduce(|a, b| if b.1 < a.1 { b } else { a })
                    .map_or((owner[wall], None), |(b, s)| (b, Some(s)));
                let fluid = |n: i64| neighbour(p, q, n).is_some_and(|t| !solid[t]);
                let order = match share {
                    None => 0,
                    Some(s) if s < 0.5 && fluid(1) && fluid(2) => 2,
                    Some(s) if s < 0.5 && fluid(1) => 1,
                    Some(s) if s < 0.5 => 0,
                    Some(_) if fluid(1) => 2,
                    Some(_) => 1,
                };
                out.push((c as u32, Link { q: q as u8, order, share: share.unwrap_or(0.5) as Real, body }));
            }
        }
        out
    })?;
    let links: CellLinks = parts.into_iter().flatten().collect();
    walls.links += links.len();
    walls.halfway += links.iter().filter(|(_, l)| l.order == 0).count();
    Ok((solid, links))
}

/// Cells at the bodies per side of the study's own cells, which only hold the results: 32 across a
/// body the automatic size puts 12 across.
const CELLS_PER_CELL: f64 = USUAL_CELLS / super::EXTERNAL_CELLS_ACROSS;
/// The cells an automatic grid wants across a body's thinnest section, by how much it may miss
/// them (further off, finer cells cost time and still resolve nothing), and the most cell updates
/// per frontal size of flow and part it may spend to get them (a cube's grid takes 2.9e8).
const THIN_CELLS: f64 = 16.0;
const THIN_SHORT: f64 = 2.0;
const THIN_WORK: f64 = 5e8;
/// The most cell updates an automatic grid may take while the flow passes the bodies
/// ([`Stand::stay`]): larger ones give way.
const MOST_WORK: f64 = 2e9;
/// The most cells of all levels together (about 4.5 GB with the mean fields a restless wake keeps;
/// a cube's automatic grid has 0.9 million):
/// finer sizes give way.
const MOST_CELLS: usize = 12_000_000;
/// The most where heat is solved on them too, on about half as many again once those at the walls
/// are halved, which takes some four times the memory a cell: as much in all.
const MOST_HEATED_CELLS: usize = 2_000_000;
/// The levels' margins around the bodies in their own cells, upstream, downstream and to the
/// sides: the finest level's, the next one's and that of every other but the outermost.
const MARGINS: [[f64; 3]; 3] = [[11.0, 26.0, 11.0], [13.0, 40.0, 13.0], [16.0, 48.0, 16.0]];
/// The outermost level's margins, and the size its cells come nearest to by doubling the finest,
/// in reaches of the bodies ([`Stand::reach`]).
const OPEN_AIR: [f64; 3] = [8.0, 12.0, 8.0];
const OPEN_CELL: f64 = 0.25;
/// The fewest of its own cells between a level's edge and the next finer box.
const LEAST_MARGIN: i64 = 6;
/// Two boxes of a level with fewer of its cells between them become one.
const LEAST_APART: i64 = 8;

/// The points spread over a body to measure its sections and the gaps beside it, and the share of
/// them a section or a gap must have to count: a body's sharp edges and tips and the wedge of air
/// around a point of contact have less.
const PROBES: usize = 4096;
const PROBE_SHARE: f64 = 0.01;
/// How far a surface's normal may turn from the ray's for the two to face each other (its cosine).
const FACING: f64 = 0.5;
/// Surfaces nearer than this share of a body's diagonal touch.
const TOUCH: f64 = 1e-3;
/// More parts than this share one box.
const MOST_PARTS: usize = 64;

/// A piece of the bodies that stands in the air by itself: a body, several that touch, or one of a
/// body's separate lumps.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Part {
    pub lo: [f64; 3],
    pub hi: [f64; 3],
    /// Its thinnest section: straight in from its exposed surface to the far side, the thinnest
    /// [`PROBE_SHARE`] of the surface left out.
    pub thin: f64,
    /// The narrowest gap from it to another body or to itself, measured the same way outwards
    /// (infinite for none).
    pub gap: f64,
    /// The first of the bodies it is made of.
    pub body: usize,
}

impl Part {
    fn joined(&self, other: &Part) -> Part {
        Part {
            lo: [0, 1, 2].map(|a| self.lo[a].min(other.lo[a])),
            hi: [0, 1, 2].map(|a| self.hi[a].max(other.hi[a])),
            thin: self.thin.min(other.thin),
            gap: self.gap.min(other.gap),
            body: self.body.min(other.body),
        }
    }

    /// Its frontal size in a flow along `axis`.
    fn size(&self, axis: usize) -> f64 {
        let [a, b] = super::transverse(axis).map(|a| self.hi[a] - self.lo[a]);
        super::frontal_size(a, b)
    }
}

/// `parts`, those joined whose boxes stand nearer each other than `near` of the two.
fn join(mut parts: Vec<Part>, near: impl Fn(&Part, &Part) -> f64) -> Vec<Part> {
    let mut i = 0;
    while i < parts.len() {
        let one = parts[i];
        let other = parts.iter().enumerate().skip(i + 1).find(|(_, p)| {
            let apart = (0..3).map(|a| one.lo[a].max(p.lo[a]) - one.hi[a].min(p.hi[a])).fold(f64::NEG_INFINITY, f64::max);
            apart <= near(&one, p)
        });
        if let Some((j, p)) = other {
            parts[i] = one.joined(p);
            parts.swap_remove(j);
            // The larger one may now reach any of the others.
            i = 0;
        } else {
            i += 1;
        }
    }
    parts
}

/// A triangle of the bodies' outer surfaces: a corner, the edges from it, the outward normal.
#[derive(Debug, Clone, Copy)]
struct Facet {
    at: [f64; 3],
    edges: [[f64; 3]; 2],
    normal: [f64; 3],
    area: f64,
}

/// A box of facets: `first..first + count` of the order, or with no count the nodes `first` and
/// `first + 1`.
#[derive(Debug, Clone, Copy)]
struct Bin {
    lo: [f64; 3],
    hi: [f64; 3],
    first: usize,
    count: usize,
}

/// Facets sorted into nested boxes, to shoot rays at.
struct Targets {
    facets: Vec<Facet>,
    order: Vec<u32>,
    bins: Vec<Bin>,
}

impl Targets {
    fn new(facets: Vec<Facet>) -> Targets {
        let corners = |f: &Facet| [f.at, [0, 1, 2].map(|a| f.at[a] + f.edges[0][a]), [0, 1, 2].map(|a| f.at[a] + f.edges[1][a])];
        let around = |ids: &[u32]| {
            let points: Vec<[f64; 3]> = ids.iter().filter_map(|i| facets.get(*i as usize)).flat_map(corners).collect();
            bounds(&points)
        };
        let middle = |i: u32, a: usize| facets.get(i as usize).map_or(0.0, |f| 3.0 * f.at[a] + f.edges[0][a] + f.edges[1][a]);
        let mut order: Vec<u32> = (0..facets.len() as u32).collect();
        let (lo, hi) = around(&order);
        let mut bins = vec![Bin { lo, hi, first: 0, count: order.len() }];
        let mut next = 0;
        while let Some(Bin { lo, hi, first, count }) = bins.get(next).copied() {
            next += 1;
            let Some(ids) = order.get_mut(first..first + count).filter(|_| count > 4) else { continue };
            let axis = (1..3).fold(0, |m, a| if hi[a] - lo[a] > hi[m] - lo[m] { a } else { m });
            ids.sort_unstable_by(|a, b| middle(*a, axis).total_cmp(&middle(*b, axis)).then(a.cmp(b)));
            let half = count / 2;
            let (left, right) = ids.split_at(half);
            let ((llo, lhi), (rlo, rhi)) = (around(left), around(right));
            bins[next - 1] = Bin { lo, hi, first: bins.len(), count: 0 };
            bins.push(Bin { lo: llo, hi: lhi, first, count: half });
            bins.push(Bin { lo: rlo, hi: rhi, first: first + half, count: count - half });
        }
        Targets { facets, order, bins }
    }

    /// Where the ray from `p` along the unit `dir` meets facets other than `own`, nearest first:
    /// the distance, and the cosine between it and the outward normal (positive where the ray
    /// leaves a body).
    fn hits(&self, p: [f64; 3], dir: [f64; 3], own: usize) -> Vec<(f64, f64)> {
        let mut out = Vec::new();
        let mut stack = vec![0];
        while let Some(bin) = stack.pop().and_then(|i: usize| self.bins.get(i)) {
            let (mut near, mut far) = (0.0f64, f64::INFINITY);
            for a in 0..3 {
                if dir[a] == 0.0 {
                    if p[a] < bin.lo[a] || p[a] > bin.hi[a] {
                        far = -1.0;
                    }
                    continue;
                }
                let (s, t) = ((bin.lo[a] - p[a]) / dir[a], (bin.hi[a] - p[a]) / dir[a]);
                near = near.max(s.min(t));
                far = far.min(s.max(t));
            }
            // Room for rounding: a flat box has no thickness.
            if near > far * (1.0 + 1e-9) + f64::MIN_POSITIVE {
                continue;
            }
            if bin.count == 0 {
                stack.extend([bin.first, bin.first + 1]);
                continue;
            }
            for i in self.order.get(bin.first..bin.first + bin.count).unwrap_or_default() {
                let Some(f) = self.facets.get(*i as usize).filter(|_| *i as usize != own) else { continue };
                let along = super::cross(dir, f.edges[1]);
                let det = super::dot(f.edges[0], along);
                if det == 0.0 {
                    continue;
                }
                let from = super::sub(p, f.at);
                let u = super::dot(from, along) / det;
                let turned = super::cross(from, f.edges[0]);
                let v = super::dot(dir, turned) / det;
                let t = super::dot(f.edges[1], turned) / det;
                if u >= 0.0 && v >= 0.0 && u + v <= 1.0 && t >= 0.0 {
                    out.push((t, super::dot(dir, f.normal)));
                }
            }
        }
        out.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        out
    }

    /// What lies either side of the bodies' surface at a point `p` of facet `own`: how thick the
    /// solid behind it is and how wide the air before it, up to the first surface that faces it
    /// (infinite for none). `None` where another body touches or covers the point.
    fn probe(&self, p: [f64; 3], own: usize, touch: f64) -> Option<(f64, f64)> {
        let out = self.facets.get(own)?.normal;
        // The bodies about a place on the ray are those it leaves from there on, less those it enters.
        let bodies = |hits: &[(f64, f64)], from: f64| hits.iter().filter(|h| h.0 > from).map(|h| if h.1 > 0.0 { 1i64 } else { -1 }).sum::<i64>();
        let hits = self.hits(p, out, own);
        if bodies(&hits, touch) != 0 {
            return None;
        }
        let gap = hits.iter().find(|h| h.0 > touch).map_or(f64::INFINITY, |h| if h.1 < -FACING { h.0 } else { f64::INFINITY });
        let hits = self.hits(p, out.map(|v| -v), own);
        let least = 1e-6 * touch;
        let mut count = bodies(&hits, least);
        if count < 1 {
            return None;
        }
        let behind = hits.iter().filter(|h| h.0 > least);
        for ((t, cos), next) in behind.clone().zip(behind.skip(1).map(Some).chain([None])) {
            count += if *cos > 0.0 { -1 } else { 1 };
            // A body that touches the last one carries on from it.
            if count <= 0 && !next.is_some_and(|n| n.0 - t <= touch && n.1 < 0.0) {
                return Some((if *cos > FACING { *t } else { f64::INFINITY }, gap));
            }
        }
        None
    }
}

/// The lumps of `surface` that face the air around it, each as its triangles; the walls of a
/// hollow closed inside a lump face inwards and are left out.
fn lumps(surface: &BoundarySurface) -> Vec<Vec<Facet>> {
    let points = surface.points();
    let mut group: Vec<usize> = (0..points.len()).collect();
    fn root(group: &mut [usize], mut v: usize) -> usize {
        while group[v] != v {
            group[v] = group[group[v]];
            v = group[v];
        }
        v
    }
    let inside = |t: &&[u32; 3]| t.iter().all(|v| (*v as usize) < points.len());
    for t in surface.triangles().iter().filter(inside) {
        let first = root(&mut group, t[0] as usize);
        for v in &t[1..] {
            let r = root(&mut group, *v as usize);
            group[r] = first;
        }
    }
    let mut lumps: BTreeMap<usize, (f64, Vec<Facet>)> = BTreeMap::new();
    for t in surface.triangles().iter().filter(inside) {
        let [a, b, c] = t.map(|v| points[v as usize]);
        let edges = [super::sub(b, a), super::sub(c, a)];
        let twice = super::cross(edges[0], edges[1]);
        let size = super::norm(twice);
        let lump = lumps.entry(root(&mut group, t[0] as usize)).or_default();
        lump.0 += super::dot(a, super::cross(b, c)) / 6.0;
        if size > 0.0 {
            lump.1.push(Facet { at: a, edges, normal: twice.map(|v| v / size), area: 0.5 * size });
        }
    }
    let outward = lumps.values().any(|l| l.0 > 0.0);
    lumps.into_values().filter(|l| !l.1.is_empty() && (l.0 > 0.0 || !outward)).map(|l| l.1).collect()
}

/// The value below which [`PROBE_SHARE`] of `all` lie.
fn least(mut all: Vec<f64>) -> f64 {
    all.sort_unstable_by(f64::total_cmp);
    all.get((PROBE_SHARE * all.len() as f64) as usize).copied().unwrap_or(f64::INFINITY)
}

/// The parts the bodies of `surfaces` make in a flow along `axis`, their sections and gaps
/// measured by rays through them all, straight in and out from points spread evenly over them.
fn parts(surfaces: &[&BoundarySurface], axis: usize) -> Result<Vec<Part>, WorkerError> {
    let (owners, lumps): (Vec<usize>, Vec<Vec<Facet>>) =
        surfaces.iter().enumerate().flat_map(|(b, s)| lumps(s).into_iter().map(move |l| (b, l))).unzip();
    let mut firsts = Vec::with_capacity(lumps.len());
    let mut count = 0;
    for l in &lumps {
        firsts.push(count);
        count += l.len();
    }
    let targets = Targets::new(lumps.iter().flatten().copied().collect());
    let probes = (PROBES * MOST_PARTS / lumps.len().max(1)).clamp(256, PROBES);
    let mut out = Vec::with_capacity(lumps.len());
    for ((lump, first), body) in lumps.iter().zip(firsts).zip(owners) {
        go_on()?;
        let corners: Vec<[f64; 3]> =
            lump.iter().flat_map(|f| [f.at, [0, 1, 2].map(|a| f.at[a] + f.edges[0][a]), [0, 1, 2].map(|a| f.at[a] + f.edges[1][a])]).collect();
        let (lo, hi) = bounds(&corners);
        let touch = TOUCH * super::norm(super::sub(hi, lo));
        let area: f64 = lump.iter().map(|f| f.area).sum();
        // Points at even steps of area, spread over their facets by the plane's golden ratios.
        let mut points = Vec::with_capacity(probes);
        let (mut own, mut passed) = (0, 0.0);
        for i in 0..probes {
            let target = (i as f64 + 0.5) * area / probes as f64;
            while own + 1 < lump.len() && passed + lump[own].area < target {
                passed += lump[own].area;
                own += 1;
            }
            let u = (0.5 + (i as f64 + 1.0) * 0.754_877_666_246_692_7).fract().sqrt();
            let v = u * (0.5 + (i as f64 + 1.0) * 0.569_840_290_998_053_2).fract();
            let f = lump[own];
            points.push((first + own, [0, 1, 2].map(|a| f.at[a] + (1.0 - u) * f.edges[0][a] + v * f.edges[1][a])));
        }
        let probed = parallel::map(probes, |i| points.get(i).and_then(|(own, p)| targets.probe(*p, *own, touch)));
        let (sections, gaps): (Vec<f64>, Vec<f64>) = probed.into_iter().flatten().unzip();
        out.push(Part { lo, hi, thin: least(sections), gap: least(gaps), body });
    }
    let touching = |a: &Part, b: &Part| TOUCH * super::norm(super::sub(a.hi, a.lo)).min(super::norm(super::sub(b.hi, b.lo)));
    let mut out = join(out, touching);
    if out.len() > MOST_PARTS {
        out = out.into_iter().reduce(|a, b| a.joined(&b)).into_iter().collect();
    }
    for p in &mut out {
        // No section is wider than the whole part, also where no ray found one.
        let [a, b] = super::transverse(axis).map(|a| p.hi[a] - p.lo[a]);
        p.thin = p.thin.min(a).min(b);
    }
    Ok(out)
}

/// The bodies in the air: their bounding box and parts, and the flow's axis and sense.
#[derive(Debug, Clone)]
pub(super) struct Stand {
    lo: [f64; 3],
    hi: [f64; 3],
    axis: usize,
    up: bool,
    parts: Vec<Part>,
    /// The frontal size of the largest part, or of the largest group of parts nearer each other
    /// than their own frontal sizes.
    size: f64,
    /// The widest any part or group is across the flow.
    width: f64,
}

impl Stand {
    /// The bodies of `surfaces` between `lo` and `hi` in a flow along `axis`.
    pub(super) fn new(surfaces: &[&BoundarySurface], lo: [f64; 3], hi: [f64; 3], axis: usize, up: bool) -> Result<Stand, WorkerError> {
        Ok(Stand::of_parts(parts(surfaces, axis)?, lo, hi, axis, up))
    }

    fn of_parts(mut parts: Vec<Part>, lo: [f64; 3], hi: [f64; 3], axis: usize, up: bool) -> Stand {
        if parts.is_empty() {
            let [a, b] = super::transverse(axis).map(|a| hi[a] - lo[a]);
            parts.push(Part { lo, hi, thin: a.min(b), gap: f64::INFINITY, body: 0 });
        }
        let groups = join(parts.clone(), |a, b| a.size(axis).max(b.size(axis)));
        let size = groups.iter().map(|g| g.size(axis)).fold(0.0, f64::max);
        let width = groups.iter().flat_map(|g| super::transverse(axis).map(|a| g.hi[a] - g.lo[a])).fold(0.0, f64::max);
        Stand { lo, hi, axis, up, parts, size, width }
    }

    fn across(&self) -> [f64; 2] {
        super::transverse(self.axis).map(|a| self.hi[a] - self.lo[a])
    }

    fn along(&self) -> f64 {
        self.hi[self.axis] - self.lo[self.axis]
    }

    pub(super) fn size(&self) -> f64 {
        self.size
    }

    /// The size the open air around the bodies is measured in: their frontal size, and at least
    /// half their span, whose flow a slender body disturbs as far out, and an eighth of their
    /// length, along which their boundary layers grow.
    fn reach(&self) -> f64 {
        let [a, b] = self.across();
        self.size.max(0.5 * a.max(b)).max(0.125 * self.along())
    }

    /// The length of flow that times a run: the frontal size, and at least a quarter of the
    /// bodies' length, which the flow must pass several times before its boundary layers and what
    /// a body feels of one upstream stand still.
    fn stay(&self) -> f64 {
        self.size.max(0.25 * self.along())
    }

    /// Whether they are what the drag was checked with: one body about as wide as high, solid
    /// right through, and from as long as wide to three times that.
    fn is_compact(&self) -> bool {
        let [a, b] = self.across();
        let wide = a.max(b);
        matches!(self.parts.as_slice(), [p] if p.thin > 0.9 * wide && p.gap.is_infinite()) && (0.9..=3.1).contains(&(self.along() / wide))
    }
}

/// A box of a level while its nest is built.
#[derive(Debug, Clone)]
struct Draft {
    /// The corners of the parts it holds.
    lo: [f64; 3],
    hi: [f64; 3],
    /// Levels from the finest one inside it.
    age: usize,
    /// The finer boxes in it.
    inner: Vec<usize>,
    walls: bool,
    own: Block,
}

/// How a level's cells are laid: where they count from, their size, and the bodies' margins in
/// metres by a box's age.
struct Layer<'a> {
    stand: &'a Stand,
    anchor: [f64; 3],
    spacing: f64,
    margins: &'a dyn Fn(usize) -> [f64; 3],
}

impl Layer<'_> {
    /// The cells around `d`'s parts and the finer boxes inside it.
    fn fit(&self, d: &Draft, finer: &[Zone]) -> Block {
        let [front, back, side] = (self.margins)(d.age);
        let mut b = Block { lo: [0; 3], hi: [0; 3] };
        for (a, origin) in self.anchor.into_iter().enumerate() {
            let (before, after) = match (a == self.stand.axis, self.stand.up) {
                (false, _) => (side, side),
                (true, true) => (front, back),
                (true, false) => (back, front),
            };
            // An extreme size stops at a value the arithmetic below has room for.
            let cell = |v: f64| v.clamp(-1e15, 1e15) as i64;
            b.lo[a] = cell(((d.lo[a] - origin - before) / self.spacing + 1e-6).floor());
            b.hi[a] = cell(((d.hi[a] - origin + after) / self.spacing - 1e-6).ceil());
            for f in d.inner.iter().filter_map(|i| finer.get(*i)) {
                b.lo[a] = b.lo[a].min(f.own.lo[a].div_euclid(2) - LEAST_MARGIN);
                b.hi[a] = b.hi[a].max(f.own.hi[a].div_euclid(2) + LEAST_MARGIN);
            }
            // Whole cells of the level outside.
            b.lo[a] = 2 * b.lo[a].div_euclid(2);
            b.hi[a] = -2 * (-b.hi[a]).div_euclid(2);
        }
        b
    }

    /// The box of the two drafts' parts.
    fn join(&self, a: &Draft, b: &Draft, finer: &[Zone]) -> Draft {
        let mut one = Draft {
            lo: [0, 1, 2].map(|k| a.lo[k].min(b.lo[k])),
            hi: [0, 1, 2].map(|k| a.hi[k].max(b.hi[k])),
            age: a.age.max(b.age),
            inner: a.inner.iter().chain(&b.inner).copied().collect(),
            walls: a.walls || b.walls,
            own: a.own,
        };
        one.own = self.fit(&one, finer);
        one
    }
}

impl Nest {
    /// The levels around the bodies for a study's cell size `h`, cells counted from `anchor`. An
    /// `automatic` size gives every part [`USUAL_CELLS`] across, and finer ones where its thinnest
    /// section needs them and the work allows it; a given one holds for all. Either gives way
    /// where the cells grow more than `most`.
    pub(super) fn plan(stand: &Stand, anchor: [f64; 3], h: f64, automatic: bool, most: usize) -> Nest {
        // One part's cells are those of the study's grid, which gives way for a long one.
        let given = h / CELLS_PER_CELL;
        let single = !automatic || stand.parts.len() < 2;
        let usual: Vec<f64> = stand.parts.iter().map(|p| if single { given } else { p.size(stand.axis) / USUAL_CELLS }).collect();
        if automatic {
            let mut ease = 1.0;
            while ease <= THIN_SHORT {
                let sizes: Vec<f64> = stand.parts.iter().zip(&usual).map(|(p, u)| u.min(ease * p.thin / THIN_CELLS)).collect();
                if sizes == usual {
                    break;
                }
                let nest = Nest::with_cells(stand, anchor, &sizes);
                let work = (THIN_WORK * stand.parts.len() as f64).min(MOST_WORK * stand.size / stand.stay());
                if nest.work_per_size(stand) <= work && nest.cells() <= most {
                    return nest;
                }
                ease *= 1.05;
            }
        }
        let mut nest = Nest::with_cells(stand, anchor, &usual);
        // The finest cells give way first: a small part must not coarsen a large one's.
        let mut least = usual.iter().copied().fold(f64::INFINITY, f64::min);
        while nest.cells() > most || (automatic && nest.work_per_size(stand) * stand.stay() > MOST_WORK * stand.size) {
            least *= 1.05;
            let sizes: Vec<f64> = usual.iter().map(|u| u.max(least)).collect();
            nest = Nest::with_cells(stand, anchor, &sizes);
            // Cells as large as the bodies' reach need no fewer.
            if nest.finest > stand.reach() {
                break;
            }
        }
        nest
    }

    /// The nest that gives each part cells of its size in `sizes` or up to half that.
    fn with_cells(stand: &Stand, anchor: [f64; 3], sizes: &[f64]) -> Nest {
        let finest = sizes.iter().copied().fold(f64::INFINITY, f64::min);
        let reach = stand.reach();
        // Levels outside the finest, and the one each part's walls lie on, counted from it.
        let outer = (OPEN_CELL * reach / finest).log2().round().clamp(1.0, 24.0) as usize;
        let steps: Vec<usize> = sizes.iter().map(|s| ((s / finest).log2() + 1e-9).floor().clamp(0.0, (outer - 1) as f64) as usize).collect();
        let mut held: Vec<Option<usize>> = vec![None; steps.len()];
        // Finest first.
        let mut zones: Vec<Zone> = Vec::new();
        let mut drafts: Vec<Draft> = Vec::new();
        let mut first = 0;
        for l in 0..=outer {
            let spacing = finest * 2f64.powi(l as i32);
            let margins = |age: usize| match MARGINS.get(age.min(MARGINS.len() - 1)) {
                Some(cells) if l < outer => cells.map(|m| m * spacing),
                _ => OPEN_AIR.map(|m| m * reach),
            };
            let layer = Layer { stand, anchor, spacing, margins: &margins };
            let part = |i: usize| stand.parts.get(i).map_or((stand.lo, stand.hi), |p| (p.lo, p.hi));
            for (z, d) in drafts.iter_mut().enumerate() {
                *d = Draft { age: d.age + 1, inner: vec![first + z], walls: false, ..d.clone() };
            }
            for (i, at) in held.iter_mut().enumerate().filter(|(i, at)| at.is_none() && steps.get(*i) == Some(&l)) {
                let (lo, hi) = part(i);
                *at = Some(l);
                drafts.push(Draft { lo, hi, age: 0, inner: Vec::new(), walls: true, own: Block { lo: [0; 3], hi: [0; 3] } });
            }
            for d in &mut drafts {
                d.own = layer.fit(d, &zones);
            }
            if l == outer {
                let all = drafts.into_iter().reduce(|a, b| layer.join(&a, &b, &zones));
                drafts = all.into_iter().collect();
            }
            let mut i = 0;
            while i < drafts.len() {
                // A part that waits for a coarser level but stands in the way comes in here.
                let near = drafts[i].own.grown(LEAST_APART);
                let waiting = held.iter().enumerate().filter(|(_, at)| at.is_none()).map(|(p, _)| p).find(|p| {
                    let (lo, hi) = part(*p);
                    (0..3).all(|a| (hi[a] - anchor[a]) / spacing > near.lo[a] as f64 && (lo[a] - anchor[a]) / spacing < near.hi[a] as f64)
                });
                if let Some(p) = waiting {
                    let (lo, hi) = part(p);
                    held[p] = Some(l);
                    drafts[i] = layer.join(&drafts[i], &Draft { lo, hi, age: 0, inner: Vec::new(), walls: true, own: near }, &zones);
                    i = 0;
                    continue;
                }
                let one = &drafts[i];
                let other = (i + 1..drafts.len()).find(|j| {
                    let b = &drafts[*j].own;
                    one.own.apart(b) < LEAST_APART || one.own.around(b).cells() <= one.own.cells().saturating_add(b.cells())
                });
                if let Some(j) = other {
                    drafts[i] = layer.join(&drafts[i], &drafts[j], &zones);
                    drafts.swap_remove(j);
                    i = 0;
                } else {
                    i += 1;
                }
            }
            first = zones.len();
            for (z, d) in drafts.iter().enumerate() {
                for f in &d.inner {
                    if let Some(f) = zones.get_mut(*f) {
                        f.parent = first + z;
                    }
                }
                zones.push(Zone { own: d.own, level: outer - l, parent: first + z, walls: d.walls });
            }
        }
        // Coarsest first.
        let top = zones.len().saturating_sub(1);
        zones.reverse();
        zones.iter_mut().for_each(|z| z.parent = top - z.parent);
        let part_levels = held.iter().map(|l| outer - l.unwrap_or(0)).collect();
        Nest { anchor, finest, levels: outer + 1, zones, part_levels }
    }

    /// Cell updates while the stream passes one frontal size at its usual lattice speed.
    fn work_per_size(&self, stand: &Stand) -> f64 {
        self.work() as f64 * stand.size / (SPEED * self.spacing(0))
    }

    /// The tunnel's side lengths.
    pub(super) fn extent(&self) -> [f64; 3] {
        let h = self.spacing(0);
        self.zones.first().map_or([0.0; 3], |z| [0, 1, 2].map(|a| (z.own.hi[a] - z.own.lo[a]) as f64 * h))
    }
}

/// The air and how long it may blow.
#[derive(Debug, Clone, Copy)]
pub(super) struct Air {
    pub velocity: f64,
    pub viscosity: f64,
    pub density: f64,
    pub outlet_pressure: f64,
    /// The most steps of the coarsest level.
    pub max_steps: u32,
    /// Smagorinsky's constant, 0 for none.
    pub smagorinsky: f64,
    /// The steady tolerance.
    pub tolerance: f64,
}

/// The stream's speed on every level's lattice (Mach 0.069), and the most τ − ½ of the finest
/// level: near τ = 1 a collision leaves no stress behind for another level to read.
const SPEED: f64 = 0.04;
const MOST_EXCESS: f64 = 0.4;
/// Times in frontal sizes over the stream's speed ([`Study::pace`]): the start's acceleration, and the side gust
/// that passes with it.
const START: f64 = 2.0;
const GUST_TIME: f64 = 4.0;
/// Times in the lengths of [`Stand::stay`] over the stream's speed: the window a mean is taken
/// over, and the time after which an unsteady wake's windows count.
const WINDOW: f64 = 2.5;
const SETTLE: f64 = 15.0;
/// The gust's strength on the two axes across the flow, in shares of the stream's speed: a wake
/// that sheds does so soon after it, where a perfectly symmetric start would keep it standing in
/// an unstable balance for some 35 body lengths of flow (a cube at Re 1000).
const GUST: [f64; 2] = [0.015, 0.01];
/// The windows sound takes to ring once along the tunnel: twice from the inlet, which holds the
/// speed, to the outlet, which holds the pressure, and back (6 to 8 body lengths of flow). A steady
/// drag keeps that ringing long after the flow stands still, ±0.2 % on a cylinder three diameters
/// long, so it has also settled when its mean over so many windows has.
const RING_WINDOWS: usize = 3;
/// An unsteady wake has settled when its mean drag over this many windows is within the tolerance
/// of that over as many before them, and its side force within the other of the whole force. A cube
/// at Re 1000 watched for 300 lengths of flow (mean drag coefficient 0.962): stopping by this rule
/// from any of 16 starts, after 72 lengths in the mean, its mean stood 0.5 % off that (rms) and
/// 0.8 % at worst; with 8 windows, up to 3.5 %.
const BLOCK_WINDOWS: usize = 10;
const BLOCK_TOLERANCE: f64 = 0.01;
const BLOCK_SIDE_TOLERANCE: f64 = 0.05;
/// The blocks an unsteady wake's means are taken over, the last one still filling: from the 20
/// windows judged up to 30.
const KEPT_BLOCKS: usize = 3;
/// The slowest eddies a bluff body sheds, in stream speeds over its size (their Strouhal number):
/// what changes slower than that is the flow's mean to the subgrid model.
const SHEDDING: f64 = 0.2;
/// Steps of the coarsest level between samples of the field.
const SAMPLE_EVERY: u64 = 4;
/// A lattice speed no sound run comes near.
const RUNAWAY: f64 = 0.4;

/// The bodies' forces summed over a window's steps.
#[derive(Debug, Clone, Default)]
struct Push {
    forces: Vec<[f64; 3]>,
    steps: f64,
}

impl Push {
    fn new(bodies: usize) -> Push {
        Push { forces: vec![[0.0; 3]; bodies], steps: 0.0 }
    }

    fn add(&mut self, forces: &[[f64; 3]], steps: f64) {
        for (s, f) in self.forces.iter_mut().zip(forces) {
            for a in 0..3 {
                s[a] += f[a];
            }
        }
        self.steps += steps;
    }

    /// Several windows in one.
    fn over(windows: &[Push]) -> Push {
        let mut all = Push::new(windows.first().map_or(0, |w| w.forces.len()));
        windows.iter().for_each(|w| all.add(&w.forces, w.steps));
        all
    }

    /// The whole force on the bodies per step.
    fn total(&self) -> [f64; 3] {
        let steps = self.steps.max(1.0);
        self.forces.iter().fold([0.0; 3], |t, f| [0, 1, 2].map(|a| t[a] + f[a] / steps))
    }
}

/// How a run ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum End {
    /// By its step limit.
    Limit,
    Diverged,
    /// Neither the flow nor the drag changed from window to window.
    Steady,
    /// An unsteady wake's mean forces held from one block of windows to the next.
    Unsteady,
}

/// How far an unsteady wake's mean force is from settling: the part of it furthest off, against
/// that part's own tolerance.
#[derive(Debug, Clone, Copy)]
struct Drift {
    part: &'static str,
    change: f64,
    tolerance: f64,
}

/// Every zone's density and velocity summed over the samples of some windows.
#[derive(Debug, Clone, Default)]
struct Field {
    sums: Vec<Vec<[f32; 4]>>,
    samples: f64,
    windows: usize,
    /// The temperatures over the same windows, where the heat is stepped along.
    warmth: Option<Warmth>,
}

impl Field {
    fn add(&mut self, other: &Field) {
        if self.samples == 0.0 {
            *self = other.clone();
            return;
        }
        for (s, o) in self.sums.iter_mut().flatten().zip(other.sums.iter().flatten()) {
            for a in 0..4 {
                s[a] += o[a];
            }
        }
        self.samples += other.samples;
        self.windows += other.windows;
        if let (Some(w), Some(o)) = (&mut self.warmth, &other.warmth) {
            w.add(o);
        }
    }

    /// The largest velocity component of the mean, infinite when a value is not a number.
    fn peak(&self) -> f64 {
        let largest = |m: f64, v: &f32| if v.is_finite() { m.max(f64::from(v.abs())) } else { f64::INFINITY };
        self.sums.iter().flatten().flat_map(|s| &s[1..]).fold(0.0, largest) / self.samples.max(1.0)
    }
}

/// The whole mean forces over the last `n` windows and over the `n` before them.
fn last_blocks(windows: &[Push], n: usize) -> Option<([f64; 3], [f64; 3])> {
    let from = windows.len().checked_sub(2 * n)?;
    let (early, late) = windows.get(from..)?.split_at(n);
    Some((Push::over(late).total(), Push::over(early).total()))
}

/// `|a − b| / |b|`.
fn change(a: [f64; 3], b: [f64; 3]) -> f64 {
    let size = |v: [f64; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    size([0, 1, 2].map(|k| a[k] - b[k])) / size(b).max(f64::MIN_POSITIVE)
}

/// The drift between two blocks' mean forces `a` and `b`: along the flow against
/// [`BLOCK_TOLERANCE`], and across it, as a share of the whole force, against
/// [`BLOCK_SIDE_TOLERANCE`].
fn drift(a: [f64; 3], b: [f64; 3], axis: usize) -> Drift {
    let along = (a[axis] / b[axis] - 1.0).abs();
    let mut across = a;
    across[axis] = b[axis];
    let side = Drift { part: "side force", change: change(across, b), tolerance: BLOCK_SIDE_TOLERANCE };
    let drag = Drift { part: "drag", change: along, tolerance: BLOCK_TOLERANCE };
    if side.change / side.tolerance > drag.change / drag.tolerance { side } else { drag }
}

/// A run's mean flow and forces, both over the same windows: those of the `blocks` where they
/// hold any, else the `n` last fields. `windows` are the forces of every window up to the end.
fn means(last: &VecDeque<Field>, n: usize, blocks: &VecDeque<Field>, windows: &[Push]) -> (Field, Push) {
    let mut field = Field::default();
    blocks.iter().for_each(|f| field.add(f));
    if field.windows == 0 {
        last.iter().skip(last.len().saturating_sub(n)).for_each(|f| field.add(f));
    }
    let mean = Push::over(windows.get(windows.len().saturating_sub(field.windows)..).unwrap_or_default());
    (field, mean)
}

/// What a wake that keeps shedding is told by: means over `seconds`, in which the air passed
/// `sizes` body sizes.
fn shedding_note(seconds: f64, sizes: f64) -> String {
    format!(
        "The wake does not stand still: the forces, the flow and any temperatures are time means over the last {} s, in which the air passed {sizes:.0} body sizes, and not values at an instant",
        short(seconds)
    )
}

impl Tunnel {
    /// The zones' sums over a window, which start anew.
    fn take_field(&mut self, samples: f64) -> Field {
        let sums = self.zones.iter_mut().map(|l| {
            let fresh = vec![[0.0; 4]; l.sums.len()];
            std::mem::replace(&mut l.sums, fresh)
        });
        Field { sums: sums.collect(), samples, windows: 1, warmth: None }
    }

    /// The root mean square difference of two mean velocity fields over the box of the levels
    /// inside the outermost, by volume, in stream speeds.
    fn field_change(&self, a: &Field, b: &Field, speed: f64) -> f64 {
        let (mut sum, mut volume) = (0.0, 0.0);
        let (ia, ib) = (1.0 / a.samples.max(1.0), 1.0 / b.samples.max(1.0));
        for (z, level) in self.zones.iter().enumerate().skip(1) {
            let covered: Vec<Block> = self.inner.get(z).into_iter().flatten().filter_map(|f| Some(self.zones.get(*f)?.own.halved())).collect();
            let cell = 0.125f64.powi(self.depth.get(z).copied().unwrap_or(0).min(1000) as i32);
            let (Some(fa), Some(fb)) = (a.sums.get(z), b.sums.get(z)) else { continue };
            let plane = level.plane();
            let parts = parallel::map(level.n[2], |k| {
                let (mut s, mut n) = (0.0, 0.0);
                for c in k * plane..(k + 1) * plane {
                    let p = level.place(c);
                    if !level.own.holds(p) || covered.iter().any(|b| b.holds(p)) {
                        continue;
                    }
                    for d in 1..4 {
                        let v = f64::from(fa[c][d]) * ia - f64::from(fb[c][d]) * ib;
                        s += v * v;
                    }
                    n += 1.0;
                }
                (s, n)
            });
            for (s, n) in parts {
                sum += s * cell;
                volume += n * cell;
            }
        }
        (sum / f64::max(volume, f64::MIN_POSITIVE)).sqrt() / speed
    }
}

/// A wind-tunnel study: its levels, its bodies' place and its air.
#[derive(Debug, Clone)]
pub(super) struct Study {
    pub nest: Nest,
    /// The most cells it may have.
    most: usize,
    stand: Stand,
    pub air: Air,
    /// The cell size the user gave (0 for none).
    asked: f64,
    /// Whether the air carries heat too, and whether there is any.
    heated: bool,
    warmed: bool,
    /// About the smallest cell size whose results grid stays within the worker's limit.
    least_cell: f64,
    /// The bodies' names, for messages (none for a single part).
    pub names: Vec<Option<String>>,
}

/// The stream's lattice speed on finest cells of Reynolds number `cell_re`.
pub(super) fn stream_speed(cell_re: f64) -> f64 {
    SPEED.min(MOST_EXCESS * cell_re / 3.0)
}

impl Study {
    /// The study of the bodies in `stand`, its results on the grid of `plan`; no subgrid model.
    pub(super) fn new(p: &CfdParams, plan: &Plan, stand: Stand) -> Study {
        let air = Air {
            velocity: p.velocity,
            viscosity: p.kinematic_viscosity(),
            density: p.density,
            outlet_pressure: p.outlet_pressure,
            max_steps: p.max_steps,
            smagorinsky: 0.0,
            tolerance: super::STEADY_TOLERANCE,
        };
        let least_cell = 1.05 * plan.spacing * (plan.total() as f64 / super::MAX_CELLS as f64).cbrt();
        let most = if p.thermal { MOST_HEATED_CELLS } else { MOST_CELLS };
        let nest = Nest::plan(&stand, plan.min, plan.spacing, p.cell_size <= 0.0, most);
        Study {
            nest,
            most,
            stand,
            air,
            asked: p.cell_size.max(0.0),
            heated: p.thermal,
            warmed: p.thermal && p.power > 0.0,
            least_cell,
            names: Vec::new(),
        }
    }

    /// What a user should know of the drag's accuracy.
    pub(super) fn notes(&self, les: bool, reynolds: f64) -> Vec<String> {
        // A study made for a round number is at it, whatever its last digits.
        let reynolds = (1e3 * reynolds).round() / 1e3;
        let mut out = vec![self.accuracy_note(les, reynolds)];
        if self.warmed {
            out.push(self.cooling_note(les, reynolds));
        }
        out.extend(self.gap_note());
        out.extend(self.small_part_note());
        let used = self.nest.finest * CELLS_PER_CELL;
        if self.asked > 0.0 && used > 1.001 * self.asked {
            out.push(format!(
                "The cell size asked for, {:.3} mm, needs more than the {} million cells the wind tunnel may use{}: the flow and the drag were solved as for {:.3} mm",
                1e3 * self.asked,
                self.most / 1_000_000,
                if self.heated { " with heat" } else { "" },
                1e3 * used
            ));
        }
        out
    }

    /// The cells across the thinnest section of any part, and that section.
    fn fewest_cells(&self) -> (f64, f64) {
        let cells = |(i, p): (usize, &Part)| (p.thin / self.nest.part_spacing(i), p.thin);
        self.stand.parts.iter().enumerate().map(cells).fold((f64::INFINITY, 0.0), |a, b| if b.0 < a.0 { b } else { a })
    }

    /// The narrowest gap in the cells beside it, and in metres.
    fn narrowest_gap(&self) -> (f64, f64) {
        let gap = |(i, p): (usize, &Part)| (p.gap / self.nest.part_spacing(i), p.gap);
        self.stand.parts.iter().enumerate().map(gap).fold((f64::INFINITY, f64::INFINITY), |a, b| if b.0 < a.0 { b } else { a })
    }

    /// The widest the bodies' largest part or group is across the flow, the length of the Reynolds
    /// number: bodies far apart each stand in the flow alone.
    pub(super) fn width(&self) -> f64 {
        self.stand.width
    }

    /// How to get `cells` across a place, which takes a cell size of `wanted`.
    fn advice(&self, wanted: f64, cells: f64) -> String {
        let size = short_down(1e3 * wanted);
        if wanted >= self.least_cell {
            format!("Use a cell size of {size} mm or less for {cells:.0} cells across it")
        } else {
            format!(
                "{cells:.0} cells across it take a cell size of {size} mm, and the smallest this study takes is about {} mm",
                short(1e3 * self.least_cell)
            )
        }
    }

    /// A gap too narrow for the cells, which the air then passes wrongly or not at all.
    fn gap_note(&self) -> Option<String> {
        let (cells, gap) = self.narrowest_gap();
        (cells < GAP_CELLS * (1.0 - 1e-6)).then(|| {
            let what =
                if cells < 1.0 { "closes it to the air, wholly or in places" } else { "is too few for the air in it and the heat it carries off" };
            format!(
                "The narrowest gap between the bodies' surfaces, {} mm, is {cells:.1} of the wind tunnel's cells wide, which {what}. {}",
                short(1e3 * gap),
                self.advice(gap / GAP_CELLS * CELLS_PER_CELL, GAP_CELLS)
            )
        })
    }

    /// A small part beside a larger one, whose cells gave way so that the larger one keeps its own.
    fn small_part_note(&self) -> Option<String> {
        let size = |p: &Part| p.size(self.stand.axis);
        let largest = self.stand.parts.iter().map(size).fold(0.0, f64::max);
        let short_of = |(i, p): (usize, &Part)| (size(p) / self.nest.part_spacing(i), *p);
        let poor: Vec<(f64, Part)> =
            self.stand.parts.iter().enumerate().map(short_of).filter(|(cells, p)| *cells < THIN_CELLS && size(p) < 0.5 * largest).collect();
        let (cells, worst) = poor.iter().copied().reduce(|a, b| if b.0 < a.0 { b } else { a })?;
        let name = self.names.get(worst.body).cloned().flatten().map_or_else(|| "The small part".to_string(), |n| format!("Body '{n}'"));
        let more = if poor.len() > 1 { format!(", the worst of {} such parts,", poor.len()) } else { String::new() };
        Some(format!(
            "{name}{more} is {} mm across and too small beside the largest part to be resolved with it: the wind tunnel has {cells:.1} cells across it, where {THIN_CELLS:.0} are needed. Do not rely on its own drag, heat loss or temperature; the larger parts keep their cells. For its own results, study it by itself",
            short(1e3 * size(&worst))
        ))
    }

    /// How many cells the bodies' thinnest section gets and how large the tunnel is, and how far
    /// bodies measured or computed elsewhere stood off, if these are such bodies on such a grid;
    /// otherwise that the accuracy is unproven, and why.
    fn accuracy_note(&self, les: bool, reynolds: f64) -> String {
        let (cells, thin) = self.fewest_cells();
        let front: f64 = self.stand.parts.iter().map(|p| p.size(self.stand.axis).powi(2)).sum();
        let extent = self.nest.extent();
        let [a, b] = super::transverse(self.stand.axis).map(|a| extent[a]);
        let compact = self.stand.is_compact();
        let place = if compact { "the body".to_string() } else { format!("the thinnest section exposed to the air ({} mm)", short(1e3 * thin)) };
        let digits = usize::from(cells < 9.95);
        let mut note =
            format!("Drag accuracy: {cells:.digits$} cells across {place}, in a wind tunnel {:.0} times the frontal area. ", a * b / front);
        let advice = |cells: f64| self.advice(thin / cells * CELLS_PER_CELL, cells);
        if compact && !les && cells >= CHECKED_CELLS && CHECKED_RE.contains(&reynolds) {
            note.push_str(CHECKED_NOTE);
        } else if les {
            note.push_str("Unproven: this grid does not resolve the thin boundary layers of a flow this fast, so take the drag as an estimate");
        } else if !compact {
            let what = if self.stand.parts.len() > 1 { "several bodies apart" } else { "a body this long, thin or open" };
            note.push_str(&format!("Unproven for {what}: only single compact bodies were checked"));
            if cells < THIN_CELLS {
                note.push_str(&format!(", and on more cells. {}", advice(THIN_CELLS)));
            }
        } else if cells < CHECKED_CELLS {
            note.push_str(&format!("Unproven on so few cells, which raise the drag; it was checked on {USUAL_CELLS:.0}. {}", advice(USUAL_CELLS)));
        } else {
            note.push_str(&format!(
                "Unproven at this speed: the drag was checked at Reynolds numbers of {:.0} to {:.0} only",
                CHECKED_RE.start(),
                CHECKED_RE.end()
            ));
        }
        note
    }

    /// How far the temperatures of heated bodies measured elsewhere stood off on such a grid, or
    /// that nothing like this one was compared.
    fn cooling_note(&self, les: bool, reynolds: f64) -> String {
        let (cells, thin) = self.fewest_cells();
        let few = cells < THIN_CELLS;
        let thinnest;
        let said = if few || !self.stand.is_compact() || cells < CHECKED_CELLS {
            let mut note = "unproven for this shape or grid. Only single compact bodies with 28 cells across or more were checked".to_string();
            if few {
                let part = self.stand.parts.iter().enumerate().find(|(i, p)| p.thin / self.nest.part_spacing(*i) <= cells);
                let name = part
                    .and_then(|(_, p)| self.names.get(p.body).cloned().flatten())
                    .map_or_else(|| "the body".to_string(), |n| format!("body '{n}'"));
                // A third more cells show whether the temperature still moves.
                let more = (4.0 * cells / 3.0).ceil();
                let advice = self.advice(thin / more * CELLS_PER_CELL, more);
                note.push_str(&format!(
                    ", and {name} has {cells:.1} across its thinnest section ({} mm). {advice}; a finer run shows how far the temperature still moves",
                    short(1e3 * thin)
                ));
            }
            thinnest = note;
            thinnest.as_str()
        } else if !les && COOLED_SLOW_RE.contains(&reynolds) {
            if reynolds > COOLED_COARSE_RE { COOLED_COARSE_NOTE } else { COOLED_NOTE }
        } else if COOLED_FAST_RE.contains(&reynolds) && les {
            COOLED_FAST_NOTE
        } else if reynolds > COOLED_COARSE_RE {
            COOLED_HOT_NOTE
        } else {
            "unproven at this speed on such a grid. Heated spheres were checked at Reynolds numbers of 20 to 7050"
        };
        format!("Cooling accuracy: {said}. Heat lost by radiation is not counted")
    }

    /// Steps of the coarsest level per window of the steady rule.
    fn window_steps(&self) -> u64 {
        (WINDOW * self.pace(self.stand.stay())).ceil().max(1.0) as u64
    }

    /// The stream's lattice speed, and τ − ½ on the finest level.
    fn speed(&self) -> (f64, f64) {
        let cell_re = self.air.velocity * self.nest.finest / self.air.viscosity;
        let speed = stream_speed(cell_re);
        (speed, 3.0 * speed / cell_re)
    }

    /// The steps in which the air is brought up to its speed.
    fn ramp_steps(&self) -> f64 {
        (START * self.pace(self.stand.size)).ceil().max(1.0)
    }

    /// The steps in which a flow around `length` answers to a change: the stream passes it, or,
    /// sooner in creeping flow, its momentum spreads that far (`L² / ν`).
    fn pace(&self, length: f64) -> f64 {
        self.turn(length) * (self.air.velocity * length / self.air.viscosity).min(1.0)
    }

    /// What a run of `steps` is told that ended before the air had its speed.
    fn slow_start_note(&self, steps: u64) -> Option<String> {
        let ramp = self.ramp_steps();
        let t = steps as f64 / ramp;
        (t < 1.0).then(|| {
            let circle = 2.0 * std::f64::consts::PI;
            format!(
                "The run ended while the air was still being brought up to speed: it had reached {:.0} % of the speed the study asks for. The drag and any temperatures are not those of the study. Raise the step limit to {:.0} or more",
                100.0 * (t - (circle * t).sin() / circle),
                1e3 * ((ramp + 4.0 * self.window_steps() as f64) / 1e3).ceil()
            )
        })
    }

    /// The steps in which the stream passes `length`.
    fn turn(&self, length: f64) -> f64 {
        length / (self.speed().0 * self.nest.spacing(0))
    }
}

/// A length to three figures, as a user would write it.
fn short(v: f64) -> String {
    if !v.is_finite() || v <= 0.0 {
        return format!("{v:.2}");
    }
    let digits = (2.0 - v.log10().floor()).clamp(0.0, 6.0) as usize;
    let text = format!("{v:.digits$}");
    if text.contains('.') { text.trim_end_matches('0').trim_end_matches('.').to_string() } else { text }
}

/// [`short`] rounded down, for a size not to be exceeded: rounded up, it would miss what it is for.
fn short_down(v: f64) -> String {
    let text = short(v);
    let step = 10f64.powi((v.log10().floor() as i32 - 2).max(-6));
    match text.parse::<f64>() {
        Ok(near) if near > v * (1.0 + 1e-9) => short(near - step),
        _ => text,
    }
}

/// The cells across a body, the Reynolds numbers and the results behind the note on accuracy:
/// spheres, a cube and a cylinder on the automatic grid, usually on 32 cells and at least on 28
/// (docs/fx-fea-verification.md, "Drag in the wind tunnel").
const USUAL_CELLS: f64 = 32.0;
const CHECKED_CELLS: f64 = 28.0;
const CHECKED_RE: std::ops::RangeInclusive<f64> = 20.0..=1000.0;
const CHECKED_NOTE: &str =
    "Spheres, a cube and a cylinder at Reynolds numbers of 20 to 1000 read within about 5 % of published values on such a grid";
/// The same for the temperatures ("Cooling in the wind tunnel" there), and the faster flows whose
/// eddies are modelled.
const COOLED_NOTE: &str =
    "on such a grid, heated spheres at Reynolds numbers of 20 to 500 and a cube at 80 and 160 lost heat within 5 % of published values";
/// Above this the wake sheds and spheres lose less heat than measured, on finer cells too (a
/// quarter smaller, the one at 885 lost 3 % more).
const COOLED_COARSE_RE: f64 = 500.0;
const COOLED_COARSE_NOTE: &str = "heated spheres at Reynolds numbers of 885 and 1200 lost 6 to 11 % less heat than published values, so the real part may run cooler: about 10 % less warm above the air";
const COOLED_SLOW_RE: std::ops::RangeInclusive<f64> = 20.0..=1300.0;
const COOLED_FAST_RE: std::ops::RangeInclusive<f64> = 1300.0..=7100.0;
const COOLED_FAST_NOTE: &str = "a rough estimate, and probably too hot. Heated spheres at Reynolds numbers of 1760 to 7050 lost 9 to 22 % less heat than published values, the fastest the least, so their rise in temperature came out up to 28 % too high. A cube lost about 40 % less heat than a formula for turbulent air gives. Use the result to compare designs, not to prove a temperature";
/// Faster still, or on a grid that was not checked at the speed.
const COOLED_HOT_NOTE: &str = "unproven at this speed on such a grid, and probably too hot. Heated spheres at Reynolds numbers of 885 to 7050 lost 6 to 22 % less heat than published values, the fastest the least";
/// The fewest cells across a gap that carry air through it at all well.
const GAP_CELLS: f64 = 3.0;

/// Blow the study's air past the `obstacles` until the drag and the flow settle; the result is
/// the settled flow's mean on the `report` grid, and through its faces. `solid` marks its cells
/// inside the bodies.
pub(super) fn solve(
    study: &Study,
    obstacles: &[Obstacle],
    report: &Grid,
    solid: &[bool],
    heated: Option<&Heated<'_>>,
) -> Result<(FluidResult, Option<Heating>), WorkerError> {
    let Study { nest, stand, air, .. } = study;
    let h = nest.finest;
    let (speed, excess) = study.speed();
    let calm = 2.0 * std::f64::consts::PI / 3f64.sqrt() * SHEDDING / study.pace(stand.size);
    let (mut tunnel, walls) = Tunnel::new(nest, obstacles, stand.axis, stand.up, excess, air.smagorinsky, calm)?;
    let coarse = nest.spacing(0);
    let time_step = speed * coarse / air.velocity;
    let sign = if stand.up { 1.0 } else { -1.0 };
    let ramp = study.ramp_steps();
    let window = study.window_steps();
    let settle = (SETTLE * study.pace(stand.stay())).ceil() as u64;
    let total = u64::from(air.max_steps);
    // The air's speed after a step: smoothly up to the stream's (the integral of 1 − cos), with a
    // passing side gust.
    let gust = GUST_TIME * study.pace(stand.size);
    let air_at = |step: u64| {
        let t = (step as f64 / ramp).min(1.0);
        let circle = 2.0 * std::f64::consts::PI;
        let side = 0.5 * speed * (1.0 - (circle * (step as f64 / gust).min(1.0)).cos());
        let mut u = [0.0; 3];
        u[stand.axis] = sign * speed * (t - (circle * t).sin() / circle);
        for (k, share) in GUST.into_iter().enumerate() {
            u[(stand.axis + 1 + k) % 3] = share * side;
        }
        u
    };

    // Metres per second per lattice unit; what τ is above the air's own as the eddies' diffusivity.
    let to_speed = air.velocity / speed;
    let to_spread = to_speed / 3.0 / super::heat::TURBULENT_PRANDTL;
    // The mean flow over the last windows, zone by zone.
    let recent = |tunnel: &Tunnel, last: &VecDeque<Field>| {
        let mut mean = Field::default();
        last.iter().for_each(|f| mean.add(f));
        tunnel.mean_flow(&mean, to_speed, |l| to_spread * nest.spacing(l))
    };

    progress::stage("Fluid steps", Some(total as f64), "");
    let mut now = Push::new(obstacles.len());
    let mut sampled = 0.0;
    // Every window's forces; the fields of the last ones, and of the blocks an unsteady wake fills.
    let mut windows: Vec<Push> = Vec::new();
    let mut last: VecDeque<Field> = VecDeque::new();
    let mut blocks: VecDeque<Field> = VecDeque::new();
    let (mut counted, mut calm) = (0usize, 0u32);
    // The windows a steady drag is the mean of.
    let mut steady_windows = 1;
    let mut samples = Vec::new();
    let mut end = End::Limit;
    let mut wander: Option<Drift> = None;
    let mut step = 0u64;
    let mut march: Option<March> = None;
    let (mut warm_from, mut warmed_by) = (0u64, 0u64);
    // The temperatures since the march began, but for its first window.
    let mut since = Warmth::default();
    // Without a source everything is as warm as the air that comes in.
    let marched = heated.filter(|h| h.bodies.iter().any(|b| b.power_w > 0.0));
    // The heated bodies' mean temperature rise in every window.
    let mut warm: Vec<f64> = Vec::new();
    while step < total {
        if step.is_multiple_of(16) {
            progress::check().map_err(WorkerError::Model)?;
            progress::count(step as f64);
        }
        let (before, after) = (air_at(step), air_at(step + 1));
        tunnel.step(after.map(|v| v as Real), [0, 1, 2].map(|a| (after[a] - before[a]) as Real));
        step += 1;
        now.add(&tunnel.forces, 1.0);
        if step.is_multiple_of(SAMPLE_EVERY) || step == total {
            tunnel.zones.iter_mut().for_each(Level::sample);
            sampled += 1.0;
        }
        if let Some(heat) = &mut march {
            heat.step(&mut |z, out| {
                if let (Some(level), Some(l)) = (tunnel.zones.get(z), tunnel.depth.get(z)) {
                    level.read(to_speed, to_spread * nest.spacing(*l), out);
                }
            })?;
        }
        if !step.is_multiple_of(window) && step != total {
            continue;
        }
        let mut field = tunnel.take_field(std::mem::take(&mut sampled));
        let force = now.total();
        let peak = field.peak();
        let mut changes = windows.last().zip(last.back()).map(|(w, f)| [tunnel.field_change(&field, f, speed), change(force, w.total())]);
        windows.push(std::mem::replace(&mut now, Push::new(obstacles.len())));
        if let Some(heat) = &mut march {
            let warmth = heat.take();
            if step > warm_from + window && step <= warmed_by {
                since.add(&warmth);
            }
            field.warmth = Some(warmth);
            warm.push(heat.warmth());
        }
        steady_windows = 1;
        if let (Some([_, drag]), Some((late, early))) = (&mut changes, last_blocks(&windows, RING_WINDOWS)) {
            let ring = change(late, early);
            if *drag >= air.tolerance && ring < *drag {
                (*drag, steady_windows) = (ring, RING_WINDOWS);
            }
        }
        // A steady wake: neither the flow nor the drag moves, two windows running.
        let still = step as f64 > ramp + window as f64 && changes.is_some_and(|c| c.iter().all(|v| *v < air.tolerance));
        calm = if still { calm + 1 } else { 0 };
        if peak > RUNAWAY || !force.iter().all(|v| v.is_finite()) {
            end = End::Diverged;
        } else if calm >= 2 {
            end = End::Steady;
        } else if step > settle && (marched.is_none() || (march.is_some() && step > warmed_by)) {
            // An unsteady one: the means over two long blocks of windows agree.
            if counted.is_multiple_of(BLOCK_WINDOWS) {
                if blocks.len() >= KEPT_BLOCKS {
                    blocks.pop_front();
                }
                blocks.push_back(Field::default());
            }
            if let Some(block) = blocks.back_mut() {
                block.add(&field);
            }
            counted += 1;
            if counted >= 2 * BLOCK_WINDOWS {
                wander = last_blocks(&windows, BLOCK_WINDOWS).map(|(late, early)| drift(late, early, stand.axis));
                if let Some((late, early)) = warm.len().checked_sub(2 * BLOCK_WINDOWS).and_then(|n| warm.get(n..)).map(|w| w.split_at(BLOCK_WINDOWS))
                {
                    let [late, early] = [late, early].map(|w| w.iter().sum::<f64>());
                    let heat = Drift { part: "temperature", change: (early / late - 1.0).abs(), tolerance: WARMTH_TOLERANCE };
                    wander = wander.filter(|d| d.change / d.tolerance > heat.change / heat.tolerance).or(Some(heat));
                }
                if wander.is_some_and(|d| d.change < d.tolerance) {
                    end = End::Unsteady;
                }
            }
        }
        samples.push(MonitorSample {
            step,
            time: step as f64 * time_step,
            values: vec![vec![peak], force.to_vec()],
            changes: changes.map_or(vec![None, None], |c| c.map(Some).to_vec()),
        });
        if last.len() >= RING_WINDOWS {
            last.pop_front();
        }
        last.push_back(field);
        if end != End::Limit {
            break;
        }
        // A wake that has not come to rest by now may never: its eddies carry the heat, which
        // needs the rest of the time to settle.
        let restless = step > settle || changes.is_none_or(|c| c.iter().any(|v| *v > RESTLESS * air.tolerance));
        let ahead = step <= warmed_by && (step - warm_from).is_multiple_of(WARMING_WINDOWS * window);
        if let Some(heat) = march.as_mut().filter(|_| ahead || windows.len().is_multiple_of(BLOCK_WINDOWS)) {
            heat.balance(&recent(&tunnel, &last), ahead.then_some(&since))?;
            if ahead {
                since = Warmth::default();
            }
        }
        if let Some(heated) =
            marched.filter(|_| march.is_none() && step as f64 > ramp && step as f64 >= WARM * settle as f64 && restless && step < total)
        {
            let heat = Heat::new(tunnel.space(study), obstacles, heated.bodies, heated.air, None)?;
            let mut heat = March::new(heat, obstacles, time_step)?;
            heat.balance(&recent(&tunnel, &last), None)?;
            march = Some(heat);
            (warm_from, warmed_by) = (step, step + 2 * WARMING_WINDOWS * window);
        }
    }
    progress::count(step as f64);
    // A steady flow's last windows, else the late ones counted.
    if end == End::Steady {
        blocks.clear();
    }
    let (field, mean) = means(&last, steady_windows, &blocks, &windows);

    // The record: an unsteady wake's drift between blocks, else the changes from window to window.
    let wander = wander.filter(|_| end != End::Steady);
    let (quantities, tolerance, judged) = match wander {
        Some(d) => {
            samples.iter_mut().for_each(|s| s.changes = vec![None]);
            if let Some(s) = samples.last_mut() {
                s.changes = vec![Some(d.change)];
            }
            (vec![d.part.into()], d.tolerance, BLOCK_WINDOWS as u64 * window)
        }
        None => (vec!["velocity".into(), "drag".into()], air.tolerance, window),
    };

    let time = step as f64 * time_step;
    // Pascals per lattice unit.
    let to_force = air.density * to_speed * to_speed * h * h;
    let steps = mean.steps.max(1.0);
    let forces: Vec<ForceHistory> = obstacles
        .iter()
        .zip(&mean.forces)
        .map(|(o, f)| ForceHistory {
            name: o.faces.first().cloned().unwrap_or_default(),
            body: Some(o.body.clone()),
            force: vec![f.map(|v| v / steps * to_force)],
        })
        .collect();
    let flow = Flow { tunnel: &tunnel, nest, mean: &field, to_speed };
    let (velocity, pressure) = flow.on_cells(report, solid, air);
    let mut warnings = Vec::new();
    if end == End::Unsteady {
        let passed = mean.steps * time_step;
        warnings.push(shedding_note(passed, passed * air.velocity / stand.size));
    }
    warnings.extend(study.slow_start_note(step));
    if walls.halfway > 0 {
        warnings.push(format!("interpolated walls: {} of {} wall links stayed halfway", walls.halfway, walls.links));
    }
    let fluid_cells = solid.iter().filter(|s| !**s).count();
    let mut open_faces = [false; 6];
    for (o, f) in open_faces.iter_mut().zip(BoxFace::ALL) {
        *o = f.axis() == stand.axis;
    }
    let tau = 0.5 + excess;
    let result = FluidResult {
        port_properties: None,
        step: super::STEP.into(),
        grid: *report,
        solid: solid.to_vec(),
        open_faces,
        frames: vec![Frame {
            time,
            step,
            velocity,
            pressure,
            temperature: Vec::new(),
            fill: Vec::new(),
            density: Vec::new(),
            mass: air.density * fluid_cells as f64 * report.spacing.powi(3),
        }],
        history_times: vec![time],
        forces,
        heat: Vec::new(),
        baffles: Box::default(),
        zones: Vec::new(),
        stats: FluidStats {
            validity: None,
            cells: nest.cells(),
            fluid_cells,
            steps: step,
            time_step,
            end_time: time,
            tau_plus: tau,
            tau_minus: tau,
            magic: excess * excess,
            collision: Collision::Regularized,
            shear_dependent_tau: None,
            velocity: air.velocity,
            lattice_velocity: speed,
            mach: speed * 3f64.sqrt(),
            cell_updates: step.saturating_mul(nest.work() as u64),
            backend: "cpu".into(),
            tau_thermal: None,
            eddy_viscosity_ratio: None,
            frozen: None,
            free_surface: None,
            wall_links: None,
        },
        warnings,
        steady: Some(SteadyReport {
            reason: match end {
                End::Limit => StopReason::MaxTime,
                End::Diverged => StopReason::Diverged,
                End::Steady | End::Unsteady => StopReason::Steady,
            },
            tolerance,
            window: judged as f64 * time_step,
            quantities,
            samples,
            message: None,
            averages: Vec::new(),
        }),
        temperature_reference: 0.0,
        solids: Vec::new(),
        surface: None,
    };
    let heating = match heated {
        Some(heated) => {
            let mean = tunnel.mean_flow(&field, to_speed, |l| to_spread * nest.spacing(l));
            Some(match (march, field.warmth.as_ref()) {
                (Some(march), Some(warmth)) if end != End::Steady && end != End::Diverged => {
                    let (heat, settled) = march.finish(warmth, &mean)?;
                    Heating::Stepped(heat, settled)
                }
                (Some(march), _) => Heating::Still(march.give_up(), mean),
                (None, _) => Heating::Still(Heat::new(tunnel.space(study), obstacles, heated.bodies, heated.air, None)?, mean),
            })
        }
        None => None,
    };
    Ok((result, heating))
}

/// The bodies that conduct heat and the air that cools them.
pub(super) struct Heated<'a> {
    pub bodies: &'a [super::cht::ConductingBody],
    pub air: super::heat::Air,
}

/// The heat of a study when its flow has ended.
pub(super) enum Heating {
    /// Stepped along with the flow: the mean temperatures.
    Stepped(Heat, Settled),
    /// Still to be solved in the mean flow.
    Still(Heat, Vec<[f32; 4]>),
}

impl Heating {
    /// The temperatures on the `report` grid, whose bodies' cells are `solid`.
    pub(super) fn finish(&self, report: &Grid, solid: &[bool]) -> Result<super::cht::ChtOutput, WorkerError> {
        Ok(match self {
            Heating::Stepped(heat, settled) => heat.output(settled, report, solid),
            Heating::Still(heat, flow) => {
                let settled = heat.steady(flow)?;
                heat.output(&settled, report, solid)
            }
        })
    }
}

/// The heat of a restless wake is stepped along from this part of its settling time on, unless
/// its changes from window to window are within so many tolerances: it may be about to stand still.
const WARM: f64 = 2.0 / 3.0;
const RESTLESS: f64 = 3.0;
/// The windows after which, twice, the temperatures are taken on at once to about where they
/// settle.
const WARMING_WINDOWS: u64 = 4;
/// What the bodies' mean temperature rise may drift from one block of windows to the next. A cube
/// at Re 2639 watched for 247 lengths of flow warmed for the first 150, its blocks from 4.8 to 2 %
/// apart, and swayed by up to 5 % either way about its mean of 101 K from then on. Stopped by 3 %,
/// after 125, its mean stood 4 % short of that; 2 % took 247 lengths to be met together with the
/// drag's own rule.
const WARMTH_TOLERANCE: f64 = 0.03;

impl Tunnel {
    /// The velocity (m/s) in the mean `field`, zone by zone, and the eddies' diffusivity as it is
    /// now, `to_spread` of a level times what τ is above the air's own.
    fn mean_flow(&self, field: &Field, to_speed: f64, to_spread: impl Fn(usize) -> f64) -> Vec<[f32; 4]> {
        let per = to_speed / field.samples.max(1.0);
        let mut mean = Vec::with_capacity(field.sums.iter().map(Vec::len).sum());
        for ((level, sums), l) in self.zones.iter().zip(&field.sums).zip(&self.depth) {
            let mut now = vec![[0.0; 4]; sums.len()];
            level.read(to_speed, to_spread(*l), &mut now);
            mean.extend(sums.iter().zip(now).map(|(s, n)| {
                let [u, v, w] = [s[1], s[2], s[3]].map(|v| (f64::from(v) * per) as f32);
                [u, v, w, n[3]]
            }));
        }
        mean
    }

    /// The boxes and which of their cells are solid.
    fn space(&self, study: &Study) -> Space {
        let nest = &study.nest;
        let zones = self.zones.iter().enumerate().map(|(z, level)| super::octree::Zone {
            level: self.depth.get(z).copied().unwrap_or(0),
            walls: nest.zones.get(z).is_some_and(|z| z.walls),
            own: level.own,
            all: level.all,
            covered: nest.covered(z),
            solid: level.solid.clone(),
        });
        Space {
            anchor: nest.anchor,
            finest: nest.finest,
            levels: nest.levels,
            zones: zones.collect(),
            axis: study.stand.axis,
            up: study.stand.up,
            speed: study.air.velocity,
            size: study.stand.size,
        }
    }
}

/// Points per side of a report cell or face its mean is taken over.
const SPREAD: usize = 4;
/// The largest cells, in the report's, that are averaged over its cells, coarser ones being
/// interpolated: between the sizes the levels come in, 0.75 and 1.5 as planned.
const AVERAGED: f64 = 1.1;

/// The mean flow of a finished run.
struct Flow<'a> {
    tunnel: &'a Tunnel,
    nest: &'a Nest,
    mean: &'a Field,
    /// Metres per second per lattice unit.
    to_speed: f64,
}

impl Flow<'_> {
    /// Zone `z`'s mean density and velocity in its cell `p`, `None` in a body or outside it.
    fn value(&self, z: usize, p: [i64; 3]) -> Option<[f64; 4]> {
        let zone = self.tunnel.zones.get(z).filter(|l| l.all.holds(p) && !l.is_solid(p))?;
        let per = 1.0 / self.mean.samples.max(1.0);
        Some(self.mean.sums.get(z)?.get(zone.number(p))?.map(|v| f64::from(v) * per))
    }

    fn spacing(&self, z: usize) -> f64 {
        self.nest.spacing(self.tunnel.depth.get(z).copied().unwrap_or(0))
    }

    /// The finest zone that owns the place `x`.
    fn zone_at(&self, x: [f64; 3]) -> usize {
        let owns = |z: &usize| {
            let h = self.spacing(*z);
            self.tunnel.zones.get(*z).is_some_and(|l| l.own.holds([0, 1, 2].map(|a| ((x[a] - self.nest.anchor[a]) / h).floor() as i64)))
        };
        (0..self.tunnel.zones.len()).rev().find(owns).unwrap_or(0)
    }

    /// Density and velocity at `x`, between the centres of zone `z`'s cells: the density of the
    /// air among them, air standing still in the bodies.
    fn between(&self, z: usize, x: [f64; 3]) -> [f64; 4] {
        let h = self.spacing(z);
        let t = [0, 1, 2].map(|a| (x[a] - self.nest.anchor[a]) / h - 0.5);
        let (mut v, mut weight) = ([0.0; 4], 0.0);
        for o in 0..8 {
            let p = [0, 1, 2].map(|a| t[a].floor() as i64 + (o >> a & 1));
            let w: f64 = (0..3)
                .map(|a| {
                    let f = t[a] - t[a].floor();
                    if o >> a & 1 == 1 { f } else { 1.0 - f }
                })
                .product();
            if let Some(s) = self.value(z, p) {
                weight += w;
                for a in 0..4 {
                    v[a] += w * s[a];
                }
            }
        }
        v[0] /= f64::max(weight, f64::MIN_POSITIVE);
        v
    }

    /// Whether the finest cells throughout the cube of side `size` about `x` are zone `z`'s own.
    fn is_plain(&self, z: usize, x: [f64; 3], size: f64) -> bool {
        let cells = |z: usize| {
            let h = self.spacing(z);
            Block {
                lo: [0, 1, 2].map(|a| ((x[a] - 0.5 * size - self.nest.anchor[a]) / h).floor() as i64),
                hi: [0, 1, 2].map(|a| ((x[a] + 0.5 * size - self.nest.anchor[a]) / h).ceil() as i64),
            }
        };
        let within = |b: &Block, own: &Block| (0..3).all(|a| b.lo[a] >= own.lo[a] && b.hi[a] <= own.hi[a]);
        self.tunnel.zones.get(z).is_some_and(|l| within(&cells(z), &l.own))
            && self.tunnel.inner.get(z).into_iter().flatten().all(|f| self.tunnel.zones.get(*f).is_some_and(|l| cells(*f).apart(&l.own) >= 0))
    }

    /// Density and velocity over the cube of side `size` about `x`: the mean of the finest cells
    /// at points spread evenly over it (air standing still in the bodies), or, where those are
    /// coarser than it, the flow between their centres.
    fn over_cell(&self, x: [f64; 3], size: f64) -> [f64; 4] {
        let home = self.zone_at(x);
        let plain = self.is_plain(home, x, size);
        if self.spacing(home) >= AVERAGED * size {
            return self.between(home, x);
        }
        let (mut v, mut air, mut points) = ([0.0; 4], 0.0, 0.0);
        for o in 0..SPREAD * SPREAD * SPREAD {
            let at = [o % SPREAD, (o / SPREAD) % SPREAD, o / (SPREAD * SPREAD)];
            let y = [0, 1, 2].map(|a| x[a] + ((at[a] as f64 + 0.5) / SPREAD as f64 - 0.5) * size);
            // Next to the edge of a level the points lie in several zones, each read in its own.
            let z = if plain { home } else { self.zone_at(y) };
            let h = self.spacing(z);
            let p = [0, 1, 2].map(|a| ((y[a] - self.nest.anchor[a]) / h).floor() as i64);
            let Some(zone) = self.tunnel.zones.get(z).filter(|l| l.all.holds(p)) else { continue };
            points += 1.0;
            if zone.is_solid(p) {
                continue;
            }
            if let Some(s) = self.value(z, p) {
                air += 1.0;
                for a in 0..4 {
                    v[a] += s[a];
                }
            }
        }
        // The density over the fluid's share, the velocity over the whole cell.
        v[0] /= f64::max(air, 1.0);
        for u in &mut v[1..] {
            *u /= f64::max(points, 1.0);
        }
        v
    }

    /// The flow on the report grid (m/s and Pa): the mean over each of its cells where the level
    /// there is as fine (air standing still in the bodies), else between the coarser cells' centres.
    fn on_cells(&self, report: &Grid, solid: &[bool], air: &Air) -> (Vec<[f32; 3]>, Vec<f32>) {
        let to_pressure = air.density * self.to_speed * self.to_speed / 3.0;
        let plane = report.cells[0] * report.cells[1];
        let parts = parallel::map(report.cells[2], |k| {
            let mut out = Vec::with_capacity(plane);
            for c in k * plane..(k + 1) * plane {
                if solid.get(c).copied().unwrap_or(true) {
                    out.push(([0.0f32; 3], 0.0f32));
                    continue;
                }
                let x = report.centre(c);
                let v = self.over_cell(x, report.spacing);
                out.push(([1, 2, 3].map(|a| (v[a] * self.to_speed) as f32), (v[0] * to_pressure + air.outlet_pressure) as f32));
            }
            out
        });
        parts.into_iter().flatten().unzip()
    }
}

/// A sphere about the origin on `2 rings²` quadrilaterals, its face an exact one.
pub(super) fn sphere(radius: f64, rings: u32) -> WireGeometry {
    let around = 2 * rings;
    let mut positions_m = vec![[0.0, 0.0, radius], [0.0, 0.0, -radius]];
    let mut triangles = Vec::new();
    for i in 1..rings {
        let (s, c) = (std::f64::consts::PI * f64::from(i) / f64::from(rings)).sin_cos();
        for j in 0..around {
            let (sj, cj) = (2.0 * std::f64::consts::PI * f64::from(j) / f64::from(around)).sin_cos();
            positions_m.push([radius * s * cj, radius * s * sj, radius * c]);
        }
    }
    let at = |ring: u32, j: u32| 2 + (ring - 1) * around + j % around;
    for j in 0..around {
        triangles.push([0, at(1, j), at(1, j + 1)]);
        triangles.push([1, at(rings - 1, j + 1), at(rings - 1, j)]);
        for i in 1..rings - 1 {
            let [a, b, c, d] = [at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)];
            triangles.extend([[a, b, c], [a, c, d]]);
        }
    }
    WireGeometry {
        positions_m,
        tri_face: vec![0; triangles.len()],
        triangles,
        faces: vec![WireFace {
            persistent_name: "SPHERE".into(),
            inferred: false,
            cad_area_m2: None,
            analytic: Some(WireAnalyticSurface::Sphere { center_m: [0.0; 3], radius_m: radius }),
        }],
        cad_volume_m3: None,
        weld_distance_m: 1e-9,
    }
}

/// The accuracy gate's drag coefficients, at Reynolds numbers where published values agree.
///
/// - The sphere at Re 100: 1.087, the standard curve of Clift, Grace and Weber, `(24/Re)(1 +
///   0.1935 Re^0.6305)`, within 5 %.
/// - The cube face-on at Re 300: 0.831, the mean of 0.804 and 0.833 (Saha) and 0.855 (computed in
///   arXiv:2512.17534, whose table SI 5 lists all three), within 8 %: their spread is 3 % either way.
///
/// The bands were set before the runs they judge.
const SPHERE_DRAG: (f64, f64) = (1.087, 0.05);
const CUBE_DRAG: (f64, f64) = (0.831, 0.08);

/// Gate 15 (3): the drag of a sphere and a cube on the automatic grid against published values
/// ([`SPHERE_DRAG`], [`CUBE_DRAG`]), each run settled. A debug build cannot afford those runs: it
/// starts the sphere on coarse cells and checks that the drag is plausible and the run says that
/// it did not converge.
pub fn drag_accuracy_oracle() -> OracleResult<Vec<Check>> {
    const SIZE: f64 = 0.02;
    let run = |geometry: WireGeometry, reynolds: f64, area: f64, cell: f64, steps: u32| -> OracleResult<(f64, bool)> {
        let mut job = crate::oracles::job("oracle-cfd-drag", geometry, crate::oracles::mesh(0.004), Vec::new(), Vec::new());
        let velocity = reynolds * 1.825e-5 / (1.204 * SIZE);
        job.analysis = super::air_flow(WireFlowMode::External, velocity, cell, steps, false, 0.0);
        let out = crate::SimBackend::solve(&crate::FieldCraftBackend, &job, &mut crate::no_progress())?;
        let c = out.summary.cfd.as_ref().ok_or("the CFD study wrote no CFD summary")?;
        let warned = out.summary.warnings.iter().any(|w| w.starts_with("Not converged"));
        if c.steady_converged == warned {
            return Err("the run's convergence flag and its warning disagree".into());
        }
        Ok((c.drag_force_n / (0.5 * 1.204 * velocity * velocity * area), c.steady_converged))
    };
    let flag = |b: bool| f64::from(u8::from(b));
    let ball = sphere(0.5 * SIZE, 40);
    let disc = 0.25 * std::f64::consts::PI * SIZE * SIZE;
    if cfg!(debug_assertions) {
        let (drag, settled) = run(ball, 100.0, disc, SIZE / 3.0, 400)?;
        return Ok(vec![
            Check::at_least(
                "debug build, plausibility only and no accuracy check, sphere on coarse cells just started: drag coefficient ≥ 0.5",
                drag,
                0.5,
            ),
            Check::at_most(
                "debug build, plausibility only and no accuracy check, sphere on coarse cells just started: drag coefficient ≤ 3",
                drag,
                3.0,
            ),
            Check::new("debug step limit: reported as not converged", flag(!settled), 1.0, 0.0),
        ]);
    }
    let (ball_drag, ball_settled) = run(ball, 100.0, disc, 0.0, 10_000)?;
    let cube = crate::build_box_geometry_mm(1e3 * SIZE, 1e3 * SIZE, 1e3 * SIZE);
    let (cube_drag, cube_settled) = run(cube, 300.0, SIZE * SIZE, 0.0, 10_000)?;
    Ok(vec![
        Check::new("sphere at Re 100: drag coefficient 1.087 ± 5 %", ball_drag, SPHERE_DRAG.0, SPHERE_DRAG.1),
        Check::new("sphere at Re 100: settled before the step limit", flag(ball_settled), 1.0, 0.0),
        Check::new("cube face-on at Re 300: drag coefficient 0.831 ± 8 %", cube_drag, CUBE_DRAG.0, CUBE_DRAG.1),
        Check::new("cube face-on at Re 300: settled before the step limit", flag(cube_settled), 1.0, 0.0),
    ])
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    /// One solid block of `size` with a corner at the origin.
    fn stand(size: [f64; 3], axis: usize, up: bool) -> Stand {
        let thin = size.into_iter().fold(f64::INFINITY, f64::min);
        Stand::of_parts(vec![Part { lo: [0.0; 3], hi: size, thin, gap: f64::INFINITY, body: 0 }], [0.0; 3], size, axis, up)
    }

    /// Every one of `parts` as its triangles, moved by its offset, in an air stream along +X.
    fn bodies(parts: &[(WireGeometry, [f64; 3])]) -> Stand {
        let surfaces: Vec<BoundarySurface> = parts
            .iter()
            .map(|(g, d)| {
                let points: Vec<[f64; 3]> = g.positions_m.iter().map(|p| [0, 1, 2].map(|a| p[a] + d[a])).collect();
                BoundarySurface::new(&points, &g.triangles, &g.tri_face, &fieldcraft_mesh::surface::SurfaceOptions::default()).unwrap()
            })
            .collect();
        let points: Vec<[f64; 3]> = surfaces.iter().flat_map(|s| s.points().to_vec()).collect();
        let (lo, hi) = bounds(&points);
        Stand::new(&surfaces.iter().collect::<Vec<_>>(), lo, hi, 0, true).unwrap()
    }

    fn block(x: f64, y: f64, z: f64) -> WireGeometry {
        crate::build_box_geometry_mm(x, y, z)
    }

    /// The study of `stand` on results cells of `cell`, `asked` for by the user or not.
    fn study(stand: Stand, cell: f64, asked: bool) -> Study {
        let mut p = CfdParams::of(&super::super::heated_block_job()).unwrap();
        p.cell_size = if asked { cell } else { 0.0 };
        p.thermal = false;
        let pad = 2.0 * stand.size();
        let min = stand.lo.map(|v| v - pad);
        let max = stand.hi.map(|v| v + pad);
        let plan = Plan { min, max, spacing: cell, cells: [0, 1, 2].map(|a| ((max[a] - min[a]) / cell).ceil() as usize) };
        // The limit on the results' cells has a check of its own.
        Study { least_cell: 0.0, ..Study::new(&p, &plan, stand) }
    }

    /// Populations rebuilt from a state give that state back, and a collision keeps the mass and
    /// the momentum (up by the push).
    #[test]
    fn a_collision_keeps_mass_and_momentum_and_relaxes_the_stress() {
        let m = Macro { rho: [0.01], u: [[0.04], [-0.02], [0.03]], p: [[2e-4], [-3e-4], [1e-4], [5e-5], [-8e-5], [6e-5]] };
        let mut f = [[0.0; 1]; Q];
        populations(&m, &mut f);
        let same = |a: Real, b: Real| assert!((a - b).abs() < 2e-7, "{a} {b}");
        let back = moments(&f);
        same(back.rho[0], m.rho[0]);
        (0..3).for_each(|a| same(back.u[a][0], m.u[a][0]));
        (0..6).for_each(|a| same(back.p[a][0], m.p[a][0]));
        let push = [0.001, 0.0, -0.002];
        let mut tau = [0.0];
        collide(&mut f, Relax { tau: 0.8, subgrid: 0.0, renew: 0.0 }, push, &mut tau, &mut [[0.0]; 6]);
        let after = moments(&f);
        same(after.rho[0], m.rho[0]);
        (0..3).for_each(|a| same(after.u[a][0], m.u[a][0] + push[a]));
        (0..6).for_each(|a| same(after.p[a][0], -0.25 * m.p[a][0]));
    }

    /// The subgrid model's eddies grow with the strain a flow has beyond its mean one: a sudden
    /// shear gets all of Smagorinsky's, 3 C_s² √2 |S|, and one that stands, as in a boundary
    /// layer at rest, ends without any.
    #[test]
    fn a_shear_that_stands_makes_no_eddies() {
        let relax = Relax { tau: 0.51, subgrid: (18.0 * 2f64.sqrt() * 0.17 * 0.17) as Real, renew: 0.05 };
        let strain: [Real; 6] = [0.01, -0.02, 0.01, 0.005, 0.0, 0.003];
        let size = (6e-4 + 2.0 * 34e-6 as Real).sqrt();
        let full = relax.subgrid * size / 6.0;
        let mut mean = [0.0; 6];
        let mut tau = relax.tau + full;
        let stress = |tau: Real| strain.map(|s| -(2.0 / 3.0) * tau * s);
        for step in 0..400 {
            let next = relax.tau_of_stress(0.0, stress(tau), &mut mean);
            if step == 0 {
                assert!((next - tau).abs() < 1e-6, "{next} {tau}");
            }
            assert!(next >= relax.tau && next <= tau + 1e-6, "step {step}: {next} after {tau}");
            tau = next;
        }
        assert!(tau - relax.tau < 1e-3 * full, "{tau}");
        assert!(mean.iter().zip(strain).all(|(m, s)| (m - s).abs() < 1e-4), "{mean:?}");
    }

    /// Every level lies inside the next with cells to spare, starts and ends on whole cells of it
    /// and holds the bodies; the outermost reaches 8 sizes ahead and to the sides and 12 behind,
    /// whichever way the air blows; a cube has 32 cells across.
    #[test]
    fn the_levels_nest_around_the_bodies_and_reach_open_air() {
        for (axis, up) in [(0, true), (1, false), (2, true)] {
            let s = stand([0.02; 3], axis, up);
            let nest = Nest::plan(&s, [-0.06; 3], 0.02 / 12.0, true, MOST_CELLS);
            assert!((0.02 / nest.finest - 32.0).abs() < 1e-9);
            assert_eq!(nest.zones.len(), 4);
            for (z, w) in nest.zones.windows(2).enumerate() {
                let inner = w[1].own.halved();
                assert_eq!((w[1].level, w[1].parent), (z + 1, z));
                assert_eq!([inner.lo.map(|v| 2 * v), inner.hi.map(|v| 2 * v)], [w[1].own.lo, w[1].own.hi]);
                assert!((0..3).all(|a| inner.lo[a] - w[0].own.lo[a] >= LEAST_MARGIN && w[0].own.hi[a] - inner.hi[a] >= LEAST_MARGIN));
            }
            let h = nest.spacing(0);
            let outer = nest.zones[0].own;
            let gap = |a: usize, high: bool| if high { outer.hi[a] as f64 * h - 0.06 - 0.02 } else { 0.06 - outer.lo[a] as f64 * h } / 0.02;
            let near = |v: f64, sizes: f64| assert!(v >= sizes - 1e-6 && v < sizes + 0.6, "{v} against {sizes}");
            near(gap(axis, !up), 8.0);
            near(gap(axis, up), 12.0);
            for a in (0..3).filter(|a| *a != axis) {
                near(gap(a, true), 8.0);
                near(gap(a, false), 8.0);
            }
        }
    }

    /// A slender bar gets finer cells for its thin side and open air by its length, within the
    /// work limit; a size the user gave is kept while it fits the memory.
    #[test]
    fn a_slender_bar_gets_cells_across_its_thin_side_and_air_by_its_length() {
        let s = stand([0.02, 0.2, 0.02], 0, true);
        let size = (0.2f64 * 0.02).sqrt();
        let nest = Nest::plan(&s, [0.0; 3], size / 12.0, true, MOST_CELLS);
        let across = 0.02 / nest.finest;
        assert!((12.0..=16.0).contains(&across), "{across} cells");
        assert!(nest.work_per_size(&s) <= THIN_WORK);
        // Four spans of air on every side.
        assert!(nest.extent()[1] >= 9.0 * 0.2 && nest.extent()[2] >= 8.0 * 0.2, "{:?}", nest.extent());
        let given = Nest::plan(&s, [0.0; 3], size / 12.0, false, MOST_CELLS);
        assert!((size / given.finest - 32.0).abs() < 1e-9);
        let huge = Nest::plan(&s, [0.0; 3], size / 400.0, false, MOST_CELLS);
        assert!(huge.finest > size / 400.0 / CELLS_PER_CELL && huge.cells() <= MOST_CELLS && huge.cells() > MOST_CELLS / 2, "{}", huge.cells());
        // No proportions overflow the counts of cells and work.
        let needle = Nest::plan(&stand([1e6, 1e-6, 1e-6], 0, true), [0.0; 3], 1e-7, false, MOST_CELLS);
        assert!(needle.cells() <= MOST_CELLS && needle.work() >= needle.cells());
        let endless = Block { lo: [i64::MIN / 2; 3], hi: [i64::MAX / 2; 3] };
        assert_eq!(endless.cells(), usize::MAX);
        let nest = Nest {
            anchor: [0.0; 3],
            finest: 1.0,
            levels: 80,
            zones: vec![Zone { own: endless, level: 79, parent: 0, walls: false }; 3],
            part_levels: vec![],
        };
        assert_eq!((nest.cells(), nest.work()), (usize::MAX, usize::MAX));
    }

    /// Bodies far apart each get 32 cells across in fine boxes of their own, a small one finer
    /// ones than a large one; boxes of one level never touch, and each lies inside its parent.
    #[test]
    fn bodies_apart_get_fine_boxes_of_their_own() {
        let ball = sphere(0.01, 12);
        let two = bodies(&[(ball.clone(), [0.0; 3]), (ball.clone(), [0.0, 0.2, 0.2])]);
        assert_eq!(two.parts.len(), 2);
        let across = (0.02 * 0.02f64).sqrt() / two.size();
        assert!((across - 1.0).abs() < 0.02, "one ball's frontal size, not both's: {}", two.size());
        assert!((two.width / 0.02 - 1.0).abs() < 0.02, "one ball's diameter: {}", two.width);
        let one = Nest::plan(&bodies(&[(ball.clone(), [0.0; 3])]), [0.0; 3], two.size() / 12.0, true, MOST_CELLS);
        let nest = Nest::plan(&two, [0.0; 3], two.size() / 12.0, true, MOST_CELLS);
        for p in 0..2 {
            let cells = two.parts[p].size(0) / nest.part_spacing(p);
            assert!((31.9..=64.0).contains(&cells), "{cells}");
        }
        assert!(nest.cells() < 5 * one.cells(), "{} against {}", nest.cells(), one.cells());
        assert_eq!(nest.zones.iter().filter(|z| z.walls).count(), 2);
        let small = bodies(&[(ball.clone(), [0.0; 3]), (sphere(0.0025, 12), [0.0, 0.1, 0.0])]);
        let mixed = Nest::plan(&small, [0.0; 3], small.size() / 12.0, true, MOST_CELLS);
        assert_eq!(mixed.part_levels[1], mixed.part_levels[0] + 2);
        for n in [&nest, &mixed] {
            for (z, a) in n.zones.iter().enumerate().skip(1) {
                let (inner, outer) = (a.own.halved(), &n.zones[a.parent]);
                assert!(a.parent < z && outer.level + 1 == a.level);
                assert!((0..3).all(|k| inner.lo[k] - outer.own.lo[k] >= LEAST_MARGIN && outer.own.hi[k] - inner.hi[k] >= LEAST_MARGIN));
                assert!(n.zones[z + 1..].iter().filter(|b| b.level == a.level).all(|b| a.own.apart(&b.own) >= LEAST_APART));
            }
        }
        // Side by side with little between, they share one.
        let close = bodies(&[(ball.clone(), [0.0; 3]), (ball, [0.0, 0.021, 0.0])]);
        assert!((close.width / 0.041 - 1.0).abs() < 0.02, "the pair's width: {}", close.width);
        assert_eq!(Nest::plan(&close, [0.0; 3], close.size() / 12.0, true, MOST_CELLS).zones.iter().filter(|z| z.walls).count(), 1);
    }

    /// A small part beside a large one gives way first: the large one keeps the cells it gets
    /// alone, and the note names the small one and the cells it is left with.
    #[test]
    fn a_small_part_does_not_coarsen_a_large_one() {
        let ball = sphere(0.01, 24);
        let alone = bodies(&[(ball.clone(), [0.0; 3])]);
        let alone = alone.parts[0].thin / Nest::plan(&alone, [0.0; 3], alone.size() / 12.0, true, MOST_CELLS).part_spacing(0);
        for ratio in [4.0, 30.0, 100.0, 1000.0] {
            let pair = bodies(&[(ball.clone(), [0.0; 3]), (sphere(0.01 / ratio, 24), [0.0, 0.03, 0.0])]);
            let nest = Nest::plan(&pair, [0.0; 3], pair.size() / 12.0, true, MOST_CELLS);
            let main = pair.parts[0].thin / nest.part_spacing(0);
            assert!(main >= 0.999 * alone, "1:{ratio}: {main} cells across the large sphere, {alone} when it stands alone");
            let mut told = study(pair, 0.02 / 12.0, false);
            told.names = vec![Some("Housing".into()), Some("Pin".into())];
            let note = told.notes(false, 300.0).into_iter().find(|n| n.starts_with("Body 'Pin' is"));
            assert_eq!(note.is_some(), ratio > 10.0, "1:{ratio}: {note:?}");
            assert!(note.iter().all(|n| n.contains("where 16 are needed") && n.contains("study it by itself")), "{note:?}");
        }
    }

    /// Sections and gaps come from the bodies' own surfaces: a frame's bars and not its box, a
    /// hollow ball solid to the air, the gap between two blocks, none between two that touch or
    /// overlap, and a slot within one body.
    #[test]
    fn sections_and_gaps_are_measured_from_the_surfaces() {
        let near = |a: f64, b: f64| assert!((a / b - 1.0).abs() < 0.03, "{a} against {b}");
        let ball = bodies(&[(sphere(0.01, 40), [0.0; 3])]);
        near(ball.parts[0].thin, 0.02);
        assert!(ball.is_compact() && ball.parts[0].gap.is_infinite());
        let cube = bodies(&[(block(20.0, 20.0, 20.0), [0.0; 3])]);
        near(cube.parts[0].thin, 0.02);
        assert!(cube.is_compact());
        let slotted = |gap: f64| bodies(&[(block(20.0, 20.0, 20.0), [0.0; 3]), (block(20.0, 20.0, 20.0), [0.0, 0.02 + gap, 0.0])]);
        let pair = slotted(3e-4);
        assert!(!pair.is_compact());
        near(pair.parts.iter().map(|p| p.gap).fold(f64::INFINITY, f64::min), 3e-4);
        for touching in [slotted(0.0), slotted(-0.005)] {
            assert_eq!(touching.parts.len(), 1);
            assert!(touching.parts[0].gap.is_infinite(), "{touching:?}");
        }
        // One cube given as two halves that touch is that cube.
        let halves = bodies(&[(block(20.0, 10.0, 20.0), [0.0; 3]), (block(20.0, 10.0, 20.0), [0.0, 0.01, 0.0])]);
        near(halves.parts[0].thin, 0.02);
        assert!(halves.is_compact(), "{halves:?}");
        // Four bars that overlap at the corners into a frame of 100 mm.
        let bar = |x: f64, y: f64, d: [f64; 3]| (block(4.0, x, y), d);
        let frame =
            bodies(&[bar(100.0, 4.0, [0.0; 3]), bar(100.0, 4.0, [0.0, 0.0, 0.096]), bar(4.0, 100.0, [0.0; 3]), bar(4.0, 100.0, [0.0, 0.096, 0.0])]);
        assert_eq!(frame.parts.len(), 1);
        near(frame.parts[0].thin, 0.004);
        near(frame.parts[0].gap, 0.092);
        assert!(!frame.is_compact());
    }

    /// The note on accuracy: only one compact body on the automatic grid within the checked
    /// speeds quotes the checks. Anything else says that its accuracy is unproven, and gives the
    /// cells its thinnest section really gets.
    #[test]
    fn the_accuracy_note_quotes_only_what_was_checked() {
        let cube = || stand([0.02; 3], 0, true);
        let note = |cell: f64, les: bool, reynolds: f64| study(cube(), cell, cell != 0.02 / 12.0).accuracy_note(les, reynolds);
        let usual = note(0.02 / 12.0, false, 300.0);
        assert!(usual.starts_with("Drag accuracy: 32 cells across the body, in a wind tunnel 289 times"), "{usual}");
        assert!(usual.ends_with(CHECKED_NOTE) && !usual.contains("nproven"), "{usual}");
        for (other, says) in [
            (note(0.02 / 12.0, false, 1.0), "Unproven at this speed: the drag was checked at Reynolds numbers of 20 to 1000 only"),
            (note(0.02 / 12.0, true, 2639.0), "Unproven: this grid does not resolve the thin boundary layers"),
            (
                note(0.02 / 5.0, false, 300.0),
                "Unproven on so few cells, which raise the drag; it was checked on 32. Use a cell size of 1.66 mm or less",
            ),
        ] {
            assert!(other.contains(says) && !other.contains(CHECKED_NOTE), "{other}");
        }
        // Two balls, a ring's worth of box around a thin frame, and a long rod.
        let ball = sphere(0.01, 40);
        let two = bodies(&[(ball.clone(), [0.0; 3]), (ball, [0.0, 0.2, 0.2])]);
        let far = study(two, 0.02 / 12.0, false).accuracy_note(false, 550.0);
        assert!(far.contains("Unproven for several bodies apart: only single compact bodies were checked") && !far.contains(CHECKED_NOTE), "{far}");
        let sparse = Part { lo: [0.0; 3], hi: [0.004, 0.1, 0.1], thin: 0.002, gap: 0.09, body: 0 };
        let sparse = Stand::of_parts(vec![sparse], sparse.lo, sparse.hi, 0, true);
        let open = study(sparse, 0.1 / 12.0, true).accuracy_note(false, 300.0);
        assert!(open.starts_with("Drag accuracy: 0.6 cells across the thinnest section exposed to the air (2 mm)"), "{open}");
        assert!(
            open.contains("Unproven for a body this long, thin or open") && open.contains("Use a cell size of 0.333 mm or less for 16 cells"),
            "{open}"
        );
        let rod = study(stand([0.4, 0.005, 0.005], 0, true), 0.001, false).accuracy_note(false, 300.0);
        assert!(rod.contains("Unproven for a body this long, thin or open"), "{rod}");
        // A cell size the worker would refuse is not asked for.
        let mut bar = study(stand([0.02, 0.2, 0.02], 0, true), 0.004, true);
        bar.least_cell = 0.0053;
        let bar = bar.accuracy_note(false, 300.0);
        assert!(bar.contains("16 cells across it take a cell size of 3.33 mm, and the smallest this study takes is about 5.3 mm"), "{bar}");
    }

    /// The note on cooling: single compact bodies on enough cells quote the spheres checked, fast
    /// ones as an estimate; everything else is unproven.
    #[test]
    fn the_cooling_note_quotes_only_what_was_checked() {
        let cube = |cell: f64| study(stand([0.02; 3], 0, true), cell, cell != 0.02 / 12.0);
        for (note, says) in [
            (cube(0.02 / 12.0).cooling_note(false, 200.0), COOLED_NOTE),
            (cube(0.02 / 12.0).cooling_note(false, 885.0), COOLED_COARSE_NOTE),
            (cube(0.02 / 12.0).cooling_note(false, 1200.0), COOLED_COARSE_NOTE),
            (cube(0.02 / 12.0).cooling_note(true, 2639.0), COOLED_FAST_NOTE),
            (cube(0.02 / 12.0).cooling_note(true, 2e4), COOLED_HOT_NOTE),
            (cube(0.02 / 12.0).cooling_note(false, 2639.0), COOLED_HOT_NOTE),
            (cube(0.02 / 12.0).cooling_note(true, 200.0), "unproven at this speed"),
            (cube(0.02 / 12.0).cooling_note(false, 1.0), "unproven at this speed"),
            (cube(0.02 / 6.0).cooling_note(false, 200.0), "unproven for this shape or grid"),
            (study(stand([0.4, 0.005, 0.005], 0, true), 0.001, false).cooling_note(false, 200.0), "unproven for this shape or grid"),
        ] {
            assert!(note.starts_with(&format!("Cooling accuracy: {says}")), "{note}");
        }
        // Few cells across a section are named, with what to do about them.
        let mut sheet = study(stand([0.02, 0.02, 0.001], 0, true), 0.02 / 12.0, true);
        sheet.names = vec![Some("Fin".into())];
        let note = sheet.cooling_note(true, 2000.0);
        assert!(
            note.contains("and body 'Fin' has 1.6 across its thinnest section (1 mm). Use a cell size of 0.888 mm or less for 3 cells"),
            "{note}"
        );
    }

    /// A gap under three cells is reported with the size that opens it, which does; a cell size
    /// that gave way to the limit on the cells says so.
    #[test]
    fn narrow_gaps_and_coarsened_cells_are_reported() {
        let pair = || bodies(&[(block(20.0, 20.0, 20.0), [0.0; 3]), (block(20.0, 20.0, 20.0), [0.0, 0.0206, 0.0])]);
        let shut = study(pair(), 0.02 / 12.0, false);
        let note = shut.gap_note().unwrap();
        assert!(
            note.contains("0.6 mm, is") && note.contains("closes it to the air") && note.contains("Use a cell size of 0.533 mm or less"),
            "{note}"
        );
        assert!(shut.notes(false, 100.0).contains(&note));
        // The size it names is rounded down: 1.0667 mm given as 1.07 mm would leave the warning.
        let apart = |gap: f64| bodies(&[(block(20.0, 20.0, 20.0), [0.0; 3]), (block(20.0, 20.0, 20.0), [0.0, 0.02 + gap, 0.0])]);
        for (gap, size) in [(0.000_6, 0.533), (0.001_2, 1.06), (0.001_35, 1.2)] {
            let note = study(apart(gap), 0.02 / 12.0, false).gap_note().unwrap();
            assert!(note.contains(&format!("Use a cell size of {size} mm or less")), "{note}");
            assert_eq!(study(apart(gap), 1e-3 * size, true).gap_note(), None);
        }
        for (v, says) in [(1.0667, "1.06"), (0.8, "0.8"), (0.099_96, "0.0999"), (9.999, "9.99"), (123.6, "123"), (1.2 + 1e-12, "1.2")] {
            assert_eq!(short_down(v), says);
        }
        let open = study(pair(), 0.000_53, true);
        assert_eq!(open.gap_note(), None);
        assert_eq!(study(stand([0.02; 3], 0, true), 0.02 / 12.0, false).gap_note(), None);
        let says = |s: &Study| s.notes(false, 100.0).into_iter().find(|n| n.starts_with("The cell size asked for"));
        assert_eq!(says(&open), None);
        let capped = says(&study(stand([0.02; 3], 0, true), 0.000_1, true)).unwrap();
        assert!(capped.contains("asked for, 0.100 mm, needs more than the 12 million cells") && capped.contains("solved as for 0."), "{capped}");
    }

    /// The run's times follow the bodies' length along the flow once it is long, while a compact
    /// body's do not change.
    #[test]
    fn a_long_body_is_watched_for_its_length() {
        let steps = |size: [f64; 3]| {
            let s = study(stand(size, 0, true), 0.005 / 12.0, false);
            s.window_steps() as f64 * s.speed().0 * s.nest.spacing(0)
        };
        let near = |a: f64, b: f64| assert!((a / b - 1.0).abs() < 0.02, "{a} against {b}");
        near(steps([0.005; 3]), 2.5 * 0.005);
        near(steps([0.015, 0.005, 0.005]), 2.5 * 0.005);
        near(steps([0.4, 0.005, 0.005]), 2.5 * 0.1);
    }

    /// However slow the air, it reaches its speed well within the default step limit: a creeping
    /// flow's start is timed by its viscosity, not by the time the air takes to pass.
    #[test]
    fn slow_air_reaches_its_speed_within_the_default_steps() {
        for reynolds in [1e-3, 0.05, 0.19, 1.0, 20.0] {
            let mut s = study(stand([0.02; 3], 0, true), 0.02 / 12.0, false);
            s.air.velocity = reynolds * s.air.viscosity / 0.02;
            let ramp = s.ramp_steps();
            assert!(ramp <= 4000.0, "Re {reynolds}: {ramp} steps to reach full speed");
            assert_eq!(s.slow_start_note(ramp as u64), None);
            let early = s.slow_start_note(ramp as u64 / 2).unwrap();
            assert!(early.contains("it had reached 50 % of the speed") && early.contains("Raise the step limit to"), "{early}");
        }
    }

    /// An unsteady wake settles on its drag and its side force, each by its own tolerance.
    #[test]
    fn a_wake_settles_on_its_drag_and_its_side_force() {
        let d = drift([1.004, 0.02, 0.0], [1.0, 0.0, 0.0], 0);
        assert!(d.part == "drag" && (d.change - 0.004).abs() < 1e-12 && d.tolerance == BLOCK_TOLERANCE, "{d:?}");
        let d = drift([1.004, 0.0, -0.06], [1.0, 0.0, 0.0], 0);
        assert!(d.part == "side force" && (d.change - 0.06).abs() < 1e-12 && d.tolerance == BLOCK_SIDE_TOLERANCE, "{d:?}");
    }

    /// The mean flow and the mean forces come from the same windows: a steady run's last ones, a
    /// shedding wake's blocks; the warning says over how long.
    #[test]
    fn forces_and_flow_are_means_over_the_same_windows() {
        let field = |v: f32| Field { sums: vec![vec![[v; 4]]], samples: 1.0, windows: 1, warmth: None };
        let push = |v: f64| Push { forces: vec![[2.0 * v, 0.0, 0.0]], steps: 2.0 };
        let windows: Vec<Push> = (0..30).map(|k| push(f64::from(k))).collect();
        let last: VecDeque<Field> = [27.0, 28.0, 29.0].map(field).into();
        let block = |range: std::ops::Range<i32>| {
            let mut sum = Field::default();
            range.for_each(|k| sum.add(&field(k as f32)));
            sum
        };
        for (n, blocks, mean) in [
            (1, vec![], 29.0),
            (3, vec![], 28.0),
            (1, vec![block(0..10), block(10..20), block(20..30)], 14.5),
            (1, vec![block(5..15), block(15..25), block(25..30)], 17.0),
            (1, vec![block(23..30)], 26.0),
        ] {
            let (f, p) = means(&last, n, &blocks.into(), &windows);
            assert!((f64::from(f.sums[0][0][1]) / f.samples - mean).abs() < 1e-5 && (p.total()[0] - mean).abs() < 1e-12, "{mean}");
        }
        let note = shedding_note(1.2345, 50.2);
        assert!(note.contains("time means over the last 1.23 s, in which the air passed 50 body sizes"), "{note}");
    }

    /// Air that has nothing to blow around stays exactly uniform through every level and its
    /// start: the seams, the rim and the acceleration add nothing of their own.
    #[test]
    fn an_empty_tunnel_blows_uniformly_through_its_levels() {
        let nest = Nest {
            anchor: [0.0; 3],
            finest: 1.0,
            levels: 3,
            zones: vec![
                Zone { own: Block { lo: [-8; 3], hi: [16, 8, 8] }, level: 0, parent: 0, walls: false },
                Zone { own: Block { lo: [-8; 3], hi: [12, 8, 8] }, level: 1, parent: 0, walls: false },
                // A second box of the level beside it, which shares the coarse cells between.
                Zone { own: Block { lo: [20, -4, -4], hi: [26, 4, 4] }, level: 1, parent: 0, walls: false },
                Zone { own: Block { lo: [-6; 3], hi: [8, 6, 6] }, level: 2, parent: 1, walls: false },
            ],
            part_levels: Vec::new(),
        };
        for smagorinsky in [0.0, 0.17] {
            let (mut t, _) = Tunnel::new(&nest, &[], 0, true, 0.05, smagorinsky, 0.01).unwrap();
            for step in 0..60 {
                let speed = |s: u32| 0.04 * (f64::from(s) / 20.0).min(1.0);
                let stream = speed(step + 1) as Real;
                t.step([stream, 0.0, 0.0], [(speed(step + 1) - speed(step)) as Real, 0.0, 0.0]);
            }
            for level in &mut t.zones {
                level.sums.fill([0.0; 4]);
                level.sample();
                for (c, s) in level.sums.iter().enumerate() {
                    if level.own.holds(level.place(c)) && s != &[0.0; 4] {
                        assert!(s[0].abs() < 2e-6 && (s[1] - 0.04).abs() < 2e-6 && s[2].abs() < 2e-6 && s[3].abs() < 2e-6, "{s:?}");
                    }
                }
            }
        }
    }

    /// Two blocks of 8 mm that overlap by half, as obstacles, on cells of 1 mm.
    fn overlapping() -> (Nest, Vec<Obstacle>) {
        let block = |d: [f64; 3]| {
            let g = block(8.0, 8.0, 8.0);
            let points: Vec<[f64; 3]> = g.positions_m.iter().map(|p| [0, 1, 2].map(|a| p[a] + d[a])).collect();
            let surface = BoundarySurface::new(&points, &g.triangles, &g.tri_face, &fieldcraft_mesh::surface::SurfaceOptions::default()).unwrap();
            Obstacle { body: format!("{d:?}"), exact: vec![None; 6], surface, faces: Vec::new() }
        };
        let zones = vec![
            Zone { own: Block { lo: [-8; 3], hi: [16; 3] }, level: 0, parent: 0, walls: false },
            Zone { own: Block { lo: [-6; 3], hi: [22; 3] }, level: 1, parent: 0, walls: true },
        ];
        (
            Nest { anchor: [0.0; 3], finest: 0.001, levels: 2, zones, part_levels: vec![1, 1] },
            vec![block([0.0003; 3]), block([0.0023, 0.0003, 0.0003])],
        )
    }

    /// The rule for a link's far half is exact in a population that varies evenly along it, joins
    /// the halfway rule at its middle, and takes no more off than it may.
    #[test]
    fn the_far_half_of_a_link_is_interpolated_with_small_weights() {
        for share in [0.5, 0.55, 0.61, 0.62, 0.8, 1.0] {
            let weights = [far_half(share, 1.0, 0.0, 0.0), far_half(share, 0.0, 1.0, 0.0), far_half(share, 0.0, 0.0, 1.0)];
            assert!((weights.iter().sum::<f64>() - 1.0).abs() < 1e-12, "{share}: {weights:?}");
            assert!(weights[0] > 0.0 && weights[1] >= 0.0 && weights[2] <= 0.0 && weights[2] >= -FAR_WEIGHT - 1e-12, "{share}: {weights:?}");
            // Along the path into the wall and back the three leave from 0, 2 share and
            // 2 share + 1 cells on, and what arrives set out a cell before the second.
            let line = |x: f64| 3.0 - 0.7 * x;
            let got = far_half(share, line(0.0), line(2.0 * share), line(2.0 * share + 1.0));
            assert!((got - line(2.0 * share - 1.0)).abs() < 1e-12, "{share}: {got}");
        }
        assert!((far_half(0.5, 1.0, 5.0, 7.0) - 1.0).abs() < 1e-12);
    }

    /// Air of little viscosity along a wall that rows of cells touch by one slanted link each, near
    /// that link's far end, stays smooth: a square bar turned by 45°, 0.9 to 0.95 of a link from
    /// the last cells. (With the quadratic rule there the speed ran away within 400 steps, also on
    /// a sphere at Re 885 whose display triangles put it a little off the cells' symmetry.)
    #[test]
    fn a_slanted_wall_in_thin_air_makes_no_noise() {
        let half = 9.1;
        let g = block(28.0, 1.0, 1.0);
        let (lo, hi) = g.positions_m.iter().fold((f64::MAX, f64::MIN), |(lo, hi), p| (lo.min(p[1]), hi.max(p[1])));
        let turned = |p: &[f64; 3]| {
            let [y, z] = [p[1], p[2]].map(|v| half * ((v - lo) / (hi - lo) - 0.5));
            [p[0] + 0.0103, 0.018 + 1e-3 * (y - z), 0.018 + 1e-3 * (y + z)]
        };
        let points: Vec<[f64; 3]> = g.positions_m.iter().map(turned).collect();
        let surface = BoundarySurface::new(&points, &g.triangles, &g.tri_face, &fieldcraft_mesh::surface::SurfaceOptions::default()).unwrap();
        let bar = Obstacle { body: "bar".into(), exact: vec![None; 6], surface, faces: Vec::new() };
        let zones = vec![Zone { own: Block { lo: [0; 3], hi: [48, 36, 36] }, level: 0, parent: 0, walls: true }];
        let nest = Nest { anchor: [0.0; 3], finest: 0.001, levels: 1, zones, part_levels: vec![0] };
        let (mut t, _) = Tunnel::new(&nest, &[bar], 0, true, 0.0043, 0.0, 0.0).unwrap();
        assert!(t.zones[0].links.iter().any(|l| l.q > 6 && l.share > 0.9));
        let speed = |s: u32| 0.04 * (f64::from(s) / 200.0).min(1.0);
        for step in 0..500 {
            t.step([speed(step + 1) as Real, 0.0, 0.0], [(speed(step + 1) - speed(step)) as Real, 0.0, 0.0]);
        }
        let mut now = vec![[0.0; 4]; t.zones[0].sums.len()];
        t.zones[0].read(1.0 / 0.04, 0.0, &mut now);
        // Squeezed between the bar and the tunnel, air goes up to 1.7 times as fast.
        let fastest =
            now.iter().map(|v| v[..3].iter().map(|u| f64::from(*u).powi(2)).sum::<f64>().sqrt()).fold(0.0, |m, v| if v <= m { m } else { v });
        assert!(fastest > 1.2 && fastest < 1.9, "{fastest}");
    }

    /// Where bodies overlap, a wall lies on the outermost of their surfaces, whichever body comes
    /// first; a cancelled study stops while its walls are laid.
    #[test]
    fn overlapping_bodies_put_the_wall_on_the_outer_surface() {
        let (nest, mut bodies) = overlapping();
        let shares = |bodies: &[Obstacle]| {
            let (t, _) = Tunnel::new(&nest, bodies, 0, true, 0.05, 0.0, 0.0).unwrap();
            let mut all: Vec<f32> = t.zones[1].links.iter().filter(|l| usize::from(l.q) <= 6).map(|l| l.share).collect();
            all.sort_unstable_by(f32::total_cmp);
            all
        };
        let first = shares(&bodies);
        bodies.reverse();
        assert_eq!(first, shares(&bodies));
        // Faces at x.3 mm between centres at x.5: 0.8 of a link before the low sides and 0.2
        // behind the high ones.
        assert!(first.iter().all(|s| (s - 0.8).abs() < 1e-3 || (s - 0.2).abs() < 1e-3), "{first:?}");
        let cancel = progress::Progress::new();
        cancel.cancel();
        let out = progress::scoped(Some(cancel), || Tunnel::new(&nest, &bodies, 0, true, 0.05, 0.0, 0.0).map(|_| ()));
        assert!(matches!(out, Err(WorkerError::Model(_))), "{out:?}");
    }

    /// Results cells around a much finer zone, and across its edge, read the air there whole: the
    /// levels' cells that a finer box covers hold nothing and are not read.
    #[test]
    fn the_results_keep_the_air_around_much_finer_zones() {
        let zones = vec![
            Zone { own: Block { lo: [-8; 3], hi: [8; 3] }, level: 0, parent: 0, walls: false },
            Zone { own: Block { lo: [-10; 3], hi: [10; 3] }, level: 1, parent: 0, walls: false },
            Zone { own: Block { lo: [-12; 3], hi: [12; 3] }, level: 2, parent: 1, walls: false },
            Zone { own: Block { lo: [-14; 3], hi: [14; 3] }, level: 3, parent: 2, walls: false },
        ];
        let nest = Nest { anchor: [0.0; 3], finest: 0.125, levels: 4, zones, part_levels: Vec::new() };
        let (mut tunnel, _) = Tunnel::new(&nest, &[], 0, true, 0.05, 0.0, 0.0).unwrap();
        for _ in 0..3 {
            tunnel.step([0.04, 0.0, 0.0], [0.0; 3]);
        }
        // What a run leaves in the sums: the stream, and nothing in the cells it never steps.
        for (z, level) in tunnel.zones.iter_mut().enumerate() {
            let covered: Vec<Block> = nest.covered(z).iter().map(|b| b.grown(-1)).collect();
            for c in 0..level.sums.len() {
                let p = level.place(c);
                level.sums[c] = if covered.iter().any(|b| b.holds(p)) { [0.0; 4] } else { [0.3, 0.04, -0.02, 0.01] };
            }
        }
        let mean = tunnel.take_field(1.0);
        let flow = Flow { tunnel: &tunnel, nest: &nest, mean: &mean, to_speed: 10.0 };
        let air = Air { velocity: 0.4, viscosity: 1.0, density: 3.0, outlet_pressure: 0.0, max_steps: 1, smagorinsky: 0.0, tolerance: 1.0 };
        for spacing in [0.45, 0.6, 1.0, 1.3] {
            for start in [-7.0, -6.9, -6.7, -6.6] {
                let report = Grid { origin: [start; 3], spacing, cells: [(13.0 / spacing) as usize; 3] };
                let (velocity, _) = flow.on_cells(&report, &vec![false; report.len()], &air);
                let least = velocity.iter().map(|v| f64::from(v[0])).fold(f64::INFINITY, f64::min);
                assert!((least / 0.4 - 1.0).abs() < 1e-4, "cells of {spacing}: the slowest reads {:.0} % of the stream", 100.0 * least / 0.4);
            }
        }
    }

    /// Results cells as fine as a level or half as fine again read it by averages or between its
    /// centres, decided well clear of rounding, and give a uniform stream back either way.
    #[test]
    fn the_results_read_every_level_alike() {
        for ratio in [0.75, 1.5, 3.0] {
            assert!((ratio / AVERAGED - 1.0f64).abs() > 0.2);
        }
        let zones = vec![
            Zone { own: Block { lo: [-8; 3], hi: [8; 3] }, level: 0, parent: 0, walls: false },
            Zone { own: Block { lo: [-6; 3], hi: [6; 3] }, level: 1, parent: 0, walls: false },
        ];
        let nest = Nest { anchor: [0.0; 3], finest: 1.0, levels: 2, zones, part_levels: Vec::new() };
        let (mut tunnel, _) = Tunnel::new(&nest, &[], 0, true, 0.05, 0.0, 0.0).unwrap();
        for level in &mut tunnel.zones {
            level.sums.fill([0.3, 0.04, -0.02, 0.01]);
        }
        let mean = tunnel.take_field(1.0);
        let flow = Flow { tunnel: &tunnel, nest: &nest, mean: &mean, to_speed: 10.0 };
        for spacing in [1.0 / 1.5, 1.0 / 0.75] {
            let report = Grid { origin: [-10.0; 3], spacing, cells: [(20.0 / spacing) as usize; 3] };
            let air = Air { velocity: 0.4, viscosity: 1.0, density: 3.0, outlet_pressure: 0.0, max_steps: 1, smagorinsky: 0.0, tolerance: 1.0 };
            let (velocity, pressure) = flow.on_cells(&report, &vec![false; report.len()], &air);
            let same = |a: f64, b: f64| assert!((a - b).abs() < 1e-5, "{a} {b}");
            for v in velocity {
                (0..3).for_each(|a| same(f64::from(v[a]), [0.4, -0.2, 0.1][a]));
            }
            pressure.into_iter().for_each(|p| same(f64::from(p), 30.0));
        }
    }
}
