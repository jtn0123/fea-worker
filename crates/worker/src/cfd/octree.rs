//! The heat's cells: the wind tunnel's own, halved next to the walls, with the faces between them
//! and how the tunnel's flow is read on those.

#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unimplemented, clippy::todo, clippy::unreachable)]
#![forbid(unsafe_code)]

use std::collections::{BTreeMap, HashMap};

use fieldcraft_lbm::voxel::{Grid, link_fraction};
use fieldcraft_parallel as parallel;

use super::mark_inside;
use super::multigrid::Place;
use super::tunnel::{Block, Solid, go_on};
use crate::errors::WorkerError;

/// One of the tunnel's boxes with its mean flow.
pub(super) struct Zone {
    pub level: usize,
    pub walls: bool,
    /// The cells it owns, and with its ghosts or its rim.
    pub own: Block,
    pub all: Block,
    /// The boxes of the finer zones inside it, in its own cells.
    pub covered: Vec<Block>,
    /// Per cell of `all`: inside a body (empty where no wall lies on its cells).
    pub solid: Vec<bool>,
}

impl Zone {
    fn number(&self, p: [i64; 3]) -> Option<usize> {
        self.all.holds(p).then(|| {
            let n = [0, 1].map(|a| (self.all.hi[a] - self.all.lo[a]) as usize);
            let q = [0, 1, 2].map(|a| (p[a] - self.all.lo[a]) as usize);
            q[0] + n[0] * (q[1] + n[1] * q[2])
        })
    }

    /// The number of cell `p` where it holds air.
    fn air(&self, p: [i64; 3]) -> Option<usize> {
        self.number(p).filter(|c| !self.solid.get(*c).copied().unwrap_or(false))
    }
}

/// The tunnel's boxes and its stream.
pub(super) struct Space {
    pub anchor: [f64; 3],
    pub finest: f64,
    pub levels: usize,
    pub zones: Vec<Zone>,
    pub axis: usize,
    pub up: bool,
    /// The stream (m/s), and the size of the largest body or group across it.
    pub speed: f64,
    pub size: f64,
}

impl Space {
    /// The spacing of a level, those above the tunnel's finest halving it further.
    pub(super) fn spacing(&self, level: usize) -> f64 {
        self.finest * 2f64.powi((self.levels as i32 - 1).saturating_sub(level.min(1 << 20) as i32))
    }

    fn centre(&self, level: usize, p: [i64; 3]) -> [f64; 3] {
        let h = self.spacing(level);
        [0, 1, 2].map(|a| self.anchor[a] + (p[a] as f64 + 0.5) * h)
    }
}

const AIR: i32 = -1;
/// A cell with finer ones in its place that are another zone's.
const COVERED: u32 = u32::MAX;
const NONE: u32 = u32::MAX;

/// A cell of the octree: its place, its zone, what it is made of ([`AIR`] or a body) and the
/// first of its eight children (0 for none).
#[derive(Debug, Clone, Copy)]
struct Node {
    p: [i64; 3],
    level: u32,
    zone: u32,
    body: i32,
    child: u32,
}

/// The heat's cells: the tunnel's own, halved again and again next to the walls.
struct Tree {
    space: Space,
    /// Per zone, its first node; its cells follow in order.
    first: Vec<usize>,
    nodes: Vec<Node>,
    /// The further bodies of cells that several share.
    shared: BTreeMap<u32, Vec<u32>>,
}

/// The most cells a body is marked on at a time.
const TILE: i64 = 64;

impl Tree {
    fn new(space: Space, solids: &[Solid<'_>]) -> Result<Tree, WorkerError> {
        let mut tree = Tree { space, first: Vec::new(), nodes: Vec::new(), shared: BTreeMap::new() };
        for z in 0..tree.space.zones.len() {
            go_on()?;
            let first = tree.nodes.len();
            tree.first.push(first);
            let zone = &tree.space.zones[z];
            let (own, level, walls) = (zone.own, zone.level, zone.walls);
            for k in own.lo[2]..own.hi[2] {
                for j in own.lo[1]..own.hi[1] {
                    for i in own.lo[0]..own.hi[0] {
                        let p = [i, j, k];
                        let child = if zone.covered.iter().any(|b| b.holds(p)) { COVERED } else { 0 };
                        tree.nodes.push(Node { p, level: level as u32, zone: z as u32, body: AIR, child });
                    }
                }
            }
            if walls {
                let n = [0, 1].map(|a| (own.hi[a] - own.lo[a]) as usize);
                tree.mark(solids, level, own, |p| {
                    let q = [0, 1, 2].map(|a| (p[a] - own.lo[a]) as usize);
                    Some(first + q[0] + n[0] * (q[1] + n[1] * q[2]))
                })?;
            }
        }
        Ok(tree)
    }

    /// Give the cells of `level` in `block` whose centres lie in a body to it (the first of
    /// several); `node` finds a cell's node.
    fn mark(&mut self, solids: &[Solid<'_>], level: usize, block: Block, node: impl Fn([i64; 3]) -> Option<usize>) -> Result<(), WorkerError> {
        let h = self.space.spacing(level);
        for (b, s) in solids.iter().enumerate() {
            let cell = |x: f64, a: usize| ((x - self.space.anchor[a]) / h).floor();
            let lo = [0, 1, 2].map(|a| (cell(s.lo[a], a) as i64 - 1).max(block.lo[a]));
            let hi = [0, 1, 2].map(|a| (cell(s.hi[a], a) as i64 + 2).min(block.hi[a]));
            if (0..3).any(|a| lo[a] >= hi[a]) {
                continue;
            }
            go_on()?;
            let grid = Grid {
                origin: [0, 1, 2].map(|a| self.space.anchor[a] + lo[a] as f64 * h),
                spacing: h,
                cells: [0, 1, 2].map(|a| (hi[a] - lo[a]) as usize),
            };
            let mut mine = vec![false; grid.len()];
            mark_inside(&s.obstacle.surface, &s.obstacle.exact, &grid, &mut mine)?;
            for (c, _) in mine.iter().enumerate().filter(|(_, m)| **m) {
                let q = grid.coords(c);
                let Some(n) = node([0, 1, 2].map(|a| lo[a] + q[a] as i64)) else { continue };
                let Some(cell) = self.nodes.get_mut(n) else { continue };
                if cell.body == AIR {
                    cell.body = b as i32;
                } else {
                    self.shared.entry(n as u32).or_default().push(b as u32);
                }
            }
        }
        Ok(())
    }

    /// The node that holds cell `p` of `level`, or the coarser one there; `zone` is where to
    /// look first.
    #[inline]
    fn find(&self, zone: usize, level: usize, p: [i64; 3]) -> Option<usize> {
        let inside = |z: usize| {
            let zone = self.space.zones.get(z)?;
            let up = level.checked_sub(zone.level)?;
            let q = p.map(|v| v >> up);
            if !zone.own.holds(q) {
                return None;
            }
            let own = zone.own;
            let n = [0, 1].map(|a| (own.hi[a] - own.lo[a]) as usize);
            let o = [0, 1, 2].map(|a| (q[a] - own.lo[a]) as usize);
            Some((self.first.get(z)? + o[0] + n[0] * (o[1] + n[1] * o[2]), up))
        };
        let covers = |at: usize| self.nodes.get(at).is_none_or(|n| n.child == COVERED);
        let (mut at, mut up) = match inside(zone).filter(|(at, _)| !covers(*at)) {
            Some(v) => v,
            None => (0..self.space.zones.len()).rev().find_map(inside)?,
        };
        while up > 0 {
            let child = self.nodes.get(at)?.child;
            if child == 0 || child == COVERED {
                break;
            }
            up -= 1;
            let o = p.map(|v| ((v >> up) & 1) as usize);
            at = child as usize + o[0] + 2 * o[1] + 4 * o[2];
        }
        Some(at)
    }

    /// Halve the finest cells within `deep` cells of a wall in the air (and those a wall cuts
    /// off in the bodies): `false` when that makes more than `most` in all.
    fn halve(&mut self, solids: &[Solid<'_>], extra: usize, deep: usize, most: usize) -> Result<bool, WorkerError> {
        let finest = |t: &Tree, i: usize| {
            let n = t.nodes[i];
            (n.child == 0 && n.level as usize == t.space.zones[n.zone as usize].level + extra).then_some(n)
        };
        let around = |n: Node| (0..27).filter(|o| *o != 13).map(move |o| [n.p[0] + o % 3 - 1, n.p[1] + (o / 3) % 3 - 1, n.p[2] + o / 9 - 1]);
        // Of the cells next to a wall outwards, layer by layer.
        let mut taken = vec![false; self.nodes.len()];
        let this = &*self;
        let mut front: Vec<u32> = parallel::map(self.nodes.len().div_ceil(TILE as usize * 256), |k| {
            let size = TILE as usize * 256;
            (k * size..((k + 1) * size).min(this.nodes.len()))
                .filter(|i| {
                    finest(this, *i).filter(|n| this.space.zones[n.zone as usize].walls).is_some_and(|n| {
                        around(n)
                            .any(|p| this.find(n.zone as usize, n.level as usize, p).is_some_and(|m| (this.nodes[m].body == AIR) != (n.body == AIR)))
                    })
                })
                .map(|i| i as u32)
                .collect::<Vec<u32>>()
        })
        .into_iter()
        .flatten()
        .collect();
        front.iter().for_each(|i| taken[*i as usize] = true);
        let mut all = front.clone();
        for _ in 0..deep {
            go_on()?;
            let mut next = Vec::new();
            for i in &front {
                let n = self.nodes[*i as usize];
                if n.body != AIR {
                    continue;
                }
                for p in around(n) {
                    let Some(m) = self.find(n.zone as usize, n.level as usize, p) else { continue };
                    if !taken[m] && finest(self, m).is_some_and(|v| v.body == AIR && v.zone == n.zone) {
                        taken[m] = true;
                        next.push(m as u32);
                    }
                }
            }
            all.extend(&next);
            front = next;
        }
        // Neighbours differ by one halving at most.
        all.retain(|i| {
            let n = self.nodes[*i as usize];
            around(n).all(|p| {
                self.find(n.zone as usize, n.level as usize, p).is_some_and(|m| self.nodes[m].level == n.level && (self.nodes[m].zone == n.zone))
            })
        });
        all.sort_unstable();
        if self.nodes.len().saturating_add(all.len().saturating_mul(8)) > most {
            return Ok(false);
        }
        let mut tiles: BTreeMap<(u32, [i64; 3]), Vec<u32>> = BTreeMap::new();
        for i in &all {
            let n = self.nodes[*i as usize];
            let child = self.nodes.len() as u32;
            for o in 0..8 {
                let p = [0, 1, 2].map(|a| 2 * n.p[a] + (o >> a & 1));
                self.nodes.push(Node { p, level: n.level + 1, zone: n.zone, body: AIR, child: 0 });
            }
            self.nodes[*i as usize].child = child;
            self.shared.remove(i);
            tiles.entry((n.zone, n.p.map(|v| v.div_euclid(TILE)))).or_default().push(*i);
        }
        for ((zone, _), cells) in tiles {
            let mut block = Block { lo: [i64::MAX; 3], hi: [i64::MIN; 3] };
            let mut child: HashMap<[i64; 3], u32> = HashMap::with_capacity(cells.len());
            for i in cells {
                let n = self.nodes[i as usize];
                for a in 0..3 {
                    block.lo[a] = block.lo[a].min(2 * n.p[a]);
                    block.hi[a] = block.hi[a].max(2 * n.p[a] + 2);
                }
                child.insert(n.p, n.child);
            }
            let level = self.space.zones[zone as usize].level + extra + 1;
            self.mark(solids, level, block, |p| {
                let c = child.get(&p.map(|v| v >> 1))?;
                Some(*c as usize + (p[0] & 1) as usize + 2 * (p[1] & 1) as usize + 4 * (p[2] & 1) as usize)
            })?;
        }
        Ok(true)
    }
}

/// The distance from `p` to the triangle `t`.
fn to_triangle(p: [f64; 3], t: [[f64; 3]; 3]) -> f64 {
    let sub = |a: [f64; 3], b: [f64; 3]| [0, 1, 2].map(|k| a[k] - b[k]);
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let cross = |a: [f64; 3], b: [f64; 3]| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    let n = cross(sub(t[1], t[0]), sub(t[2], t[0]));
    let mut inside = dot(n, n) > 0.0;
    let mut best = f64::INFINITY;
    for k in 0..3 {
        let (a, b) = (t[k], t[(k + 1) % 3]);
        let (e, v) = (sub(b, a), sub(p, a));
        inside &= dot(cross(e, v), n) >= 0.0;
        let s = (dot(v, e) / dot(e, e).max(f64::MIN_POSITIVE)).clamp(0.0, 1.0);
        let d = [0, 1, 2].map(|a| v[a] - s * e[a]);
        best = best.min(dot(d, d));
    }
    if inside { dot(sub(p, t[0]), n).abs() / dot(n, n).sqrt() } else { best.sqrt() }
}

/// The distance from `x` to the nearest wall.
fn to_wall(solids: &[Solid<'_>], x: [f64; 3]) -> f64 {
    let mut best = f64::INFINITY;
    for s in solids {
        let far: f64 = (0..3).map(|a| (s.lo[a] - x[a]).max(x[a] - s.hi[a]).max(0.0).powi(2)).sum();
        if far.sqrt() >= best {
            continue;
        }
        let surface = &s.obstacle.surface;
        let Some(t) = s.tree.nearest(x) else { continue };
        let Some(corners) = surface.triangles().get(t as usize) else { continue };
        let flat = to_triangle(x, corners.map(|c| surface.points().get(c as usize).copied().unwrap_or(x)));
        let length = |k: usize| {
            let [a, b] = [corners[k], corners[(k + 1) % 3]].map(|c| surface.points().get(c as usize).copied().unwrap_or(x));
            (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f64>().sqrt()
        };
        // A curved face's own distance, where it is near what its triangle says.
        let exact = surface
            .tri_face()
            .get(t as usize)
            .and_then(|f| s.obstacle.exact.get(*f as usize).copied().flatten())
            .and_then(|e| e.project(x))
            .map(|q| (0..3).map(|a| (q[a] - x[a]).powi(2)).sum::<f64>().sqrt())
            .filter(|d| (d - flat).abs() <= 0.25 * (0..3).map(length).fold(0.0, f64::max));
        best = best.min(exact.unwrap_or(flat));
    }
    best
}

/// A face between two cells, `a` below `b` along its axis.
#[derive(Debug, Clone, Copy)]
pub(super) struct Face {
    pub a: u32,
    pub b: u32,
    /// What lies behind each across from the face (itself where nothing says how the
    /// temperature goes on: the edge of the domain, a wall no heat passes).
    pub behind_a: u32,
    pub behind_b: u32,
    pub axis: u8,
    pub area: f32,
    /// From each centre to the face, or to the wall between them.
    pub da: f32,
    pub db: f32,
    /// From each centre to what lies behind it, a solid's own resistance counted as air.
    pub ea: f32,
    pub eb: f32,
}

/// A side of the domain at an air cell; `out` is the way out along its axis.
#[derive(Debug, Clone, Copy)]
pub(super) struct Side {
    pub cell: u32,
    pub axis: u8,
    pub out: f32,
    pub area: f32,
    pub away: f32,
    pub outlet: bool,
}

/// How the flow at a place is read: the tunnel's cells and their weights.
#[derive(Debug, Clone, Default)]
struct Reads {
    first: Vec<u32>,
    cell: Vec<u32>,
    weight: Vec<f32>,
}

impl Reads {
    fn with_capacity(places: usize) -> Reads {
        let mut first = Vec::with_capacity(places + 1);
        first.push(0);
        Reads { first, ..Reads::default() }
    }

    fn push(&mut self, r: &Read) {
        for (c, w) in r.0.iter().zip(&r.1).filter(|(_, w)| **w != 0.0) {
            self.cell.push(*c);
            self.weight.push(*w);
        }
        self.first.push(self.cell.len() as u32);
    }

    /// Component `axis` of the velocity, and the mean eddy diffusivity, at place `i`.
    #[inline]
    fn at(&self, i: usize, axis: usize, flow: &[[f32; 4]]) -> [f32; 2] {
        let range = self.first[i] as usize..self.first[i + 1] as usize;
        let (mut u, mut eddy) = (0.0, 0.0);
        let cells = &self.cell[range.clone()];
        for (c, w) in cells.iter().zip(&self.weight[range]) {
            let v = flow.get(*c as usize).copied().unwrap_or_default();
            u += w * v[axis];
            eddy += v[3];
        }
        [u, eddy / cells.len().max(1) as f32]
    }
}

type Read = ([u32; 8], [f32; 8]);

/// Faces made at a time, to keep the memory of what they are made from small.
const AT_A_TIME: usize = 1 << 17;

/// How the cells next to the walls are made.
#[derive(Debug, Clone, Copy)]
pub(super) struct Fineness {
    /// Times they are halved.
    pub halvings: usize,
    /// The layers of air, in the cells being halved, that are.
    pub layers: usize,
}

/// The most cells there may be with the halved ones (about 1.5 KB each).
const MOST_CELLS: usize = 3_000_000;

/// The cells that carry heat, the faces between them, and how the flow is read there.
pub(super) struct Cells {
    tree: Tree,
    /// The node of every cell, and the cell of every node ([`NONE`] for none).
    leaves: Vec<u32>,
    number: Vec<u32>,
    /// What each is made of: [`AIR`] or the number of its obstacle.
    body: Vec<i32>,
    pub level: Vec<u8>,
    /// Whether heat can leave the cell for the open air.
    pub open: Vec<bool>,
    /// How many are air: they come before the solid ones, and the finest of each first.
    pub air: usize,
    /// Those between air cells first, then the walls, and by level, the finest first.
    pub faces: Vec<Face>,
    pub sides: Vec<Side>,
    /// Means of eight cells each, numbered after the cells ([`NONE`] for a child that is none).
    pub groups: Vec<[u32; 8]>,
    face_reads: Reads,
    side_reads: Reads,
    /// Times the cells next to the walls were halved.
    pub halvings: usize,
}

impl Cells {
    /// The cells of `space` around and in the `solids`, those conducting (W/(m·K)) that have a
    /// `conductivity`, in air that conducts `air`.
    pub(super) fn new(space: Space, solids: &[Solid<'_>], conductivity: &[Option<f64>], air: f64, fine: Fineness) -> Result<Cells, WorkerError> {
        let mut tree = Tree::new(space, solids)?;
        let mut halvings = 0;
        while halvings < fine.halvings && tree.halve(solids, halvings, fine.layers, MOST_CELLS)? {
            halvings += 1;
        }
        let conducts = |body: i32| if body == AIR { Some(air) } else { conductivity.get(body as usize).copied().flatten() };
        let mut number = vec![NONE; tree.nodes.len()];
        let mut leaves: Vec<u32> = Vec::new();
        let mut stack: Vec<u32> = Vec::new();
        for root in 0..tree.space.zones.iter().map(|z| z.own.cells()).sum::<usize>() {
            stack.push(root as u32);
            while let Some(i) = stack.pop() {
                let n = tree.nodes[i as usize];
                if n.child == COVERED {
                    continue;
                }
                if n.child != 0 {
                    stack.extend((0..8).rev().map(|o| n.child + o));
                } else if conducts(n.body).is_some() {
                    number[i as usize] = leaves.len() as u32;
                    leaves.push(i);
                }
            }
        }
        // The air first, and the finest cells of each first.
        leaves.sort_by_key(|i| {
            let n = tree.nodes[*i as usize];
            (n.body != AIR, std::cmp::Reverse(n.level))
        });
        leaves.iter().enumerate().for_each(|(c, i)| number[*i as usize] = c as u32);
        go_on()?;
        let count = leaves.len();
        let node = |c: u32| tree.nodes[leaves[c as usize] as usize];
        let air_cells = leaves.partition_point(|i| tree.nodes[*i as usize].body == AIR);
        let pairs = tree.pairs(&leaves, &number);
        let edges: Vec<(u32, u8)> = pairs.1.into_iter().filter(|(c, _)| node(*c).body == AIR).collect();
        let mut pairs = pairs.0;
        pairs.sort_by_key(|(a, b, _)| {
            let (a, b) = (node(*a), node(*b));
            ((a.body != AIR) as u8 + (b.body != AIR) as u8, std::cmp::Reverse(a.level.max(b.level)))
        });

        // What the open air can carry the heat of.
        let mut group: Vec<u32> = (0..count as u32).collect();
        fn root(group: &mut [u32], mut c: u32) -> u32 {
            while group[c as usize] != c {
                group[c as usize] = group[group[c as usize] as usize];
                c = group[c as usize];
            }
            c
        }
        for (a, b, _) in &pairs {
            let (a, b) = (root(&mut group, *a), root(&mut group, *b));
            group[a.max(b) as usize] = a.min(b);
        }
        let mut airy = vec![false; count];
        for (c, _) in &edges {
            let r = root(&mut group, *c);
            airy[r as usize] = true;
        }
        let open: Vec<bool> = (0..count as u32).map(|c| airy[root(&mut group, c) as usize]).collect();
        drop(group);
        pairs.retain(|(a, _, _)| open[*a as usize]);
        go_on()?;

        // The distance to the wall of the tunnel's cells next to the halved ones.
        let space = &tree.space;
        let mut offset = Vec::with_capacity(space.zones.len());
        let mut total = 0usize;
        for z in &space.zones {
            offset.push(total);
            total += z.all.cells();
        }
        let mut near: Vec<(u32, [i64; 3])> = Vec::new();
        for n in tree.nodes.iter().filter(|n| n.child != 0 && n.child != COVERED && n.level as usize == space.zones[n.zone as usize].level) {
            near.extend((0..27).map(|o| (n.zone, [n.p[0] + o % 3 - 1, n.p[1] + (o / 3) % 3 - 1, n.p[2] + o / 9 - 1])));
        }
        near.sort_unstable();
        near.dedup();
        let far = parallel::map(near.len(), |i| {
            let (z, p) = near[i];
            let level = space.zones[z as usize].level;
            (to_wall(solids, space.centre(level, p)) / space.spacing(level)) as f32
        });
        let far: HashMap<(u32, [i64; 3]), f32> = near.into_iter().zip(far).collect();
        go_on()?;

        let read = Reading { space, solids, offset: &offset, far: &far };
        let resistance = |d: f64, body: i32| conducts(body).filter(|k| *k > 0.0).map_or(f64::INFINITY, |k| d / k);
        // The way from the air cell `gas` to the wall towards the solid cell `solid`, and beyond.
        let to_solid = |gas: Node, solid: Node| {
            let [from, to] = [gas, solid].map(|n| space.centre(n.level as usize, n.p));
            let share = solids
                .get(solid.body as usize)
                .and_then(|s| link_fraction(&s.tree, s.obstacle.surface.tri_face(), &s.obstacle.exact, from, to))
                .unwrap_or(0.5);
            let whole = 0.5 * (space.spacing(gas.level as usize) + space.spacing(solid.level as usize));
            (share * whole, (1.0 - share) * whole)
        };
        // What lies behind cell `c`, `way` along `axis`: a cell, or a node whose children do.
        let behind = |c: u32, axis: usize, way: i64| -> (Result<u32, usize>, f64) {
            let n = node(c);
            let mut p = n.p;
            p[axis] += way;
            let h = space.spacing(n.level as usize);
            let none = (Ok(c), h);
            if n.body != AIR {
                return none;
            }
            let Some(m) = tree.find(n.zone as usize, n.level as usize, p) else { return none };
            let other = tree.nodes[m];
            if other.child == COVERED {
                return none;
            }
            if other.child != 0 {
                return (Err(m), h);
            }
            if other.body == AIR {
                return (Ok(number[m]), 0.5 * (h + space.spacing(other.level as usize)));
            }
            if number[m] == NONE {
                return none;
            }
            let (gas, solid) = to_solid(n, other);
            (Ok(number[m]), (gas + air * resistance(solid, other.body)).max(1e-3 * h))
        };
        type Made = (Face, [Option<u32>; 2], Read);
        let make = |(a, b, d): (u32, u32, u8)| -> Made {
            let axis = usize::from(d / 2);
            let (na, nb) = (node(a), node(b));
            let (ha, hb) = (space.spacing(na.level as usize), space.spacing(nb.level as usize));
            let h = ha.min(hb);
            let (mut da, mut db) = (0.5 * ha, 0.5 * hb);
            let mut reads: Read = Default::default();
            let mut far = [(Ok(a), h), (Ok(b), h)];
            if na.body == AIR && nb.body == AIR {
                far = [behind(a, axis, -1), behind(b, axis, 1)];
                let own = |n: Node| space.zones[n.zone as usize].level == n.level as usize;
                reads = if na.zone == nb.zone && own(na) && own(nb) {
                    read.pair(na.zone as usize, [na.p, nb.p])
                } else {
                    let (finer, up) = if na.level >= nb.level { (na, 0.5) } else { (nb, -0.5) };
                    let mut x = space.centre(finer.level as usize, finer.p);
                    x[axis] += up * h;
                    read.between(finer.zone as usize, x)
                };
            } else if na.body == AIR {
                (da, db) = to_solid(na, nb);
            } else if nb.body == AIR {
                (db, da) = to_solid(nb, na);
            }
            let cell = |r: Result<u32, usize>| r.map_or_else(|m| (NONE, Some(m as u32)), |c| (c, None));
            let ((behind_a, ga), (behind_b, gb)) = (cell(far[0].0), cell(far[1].0));
            let face = Face {
                a,
                b,
                behind_a,
                behind_b,
                axis: axis as u8,
                area: (h * h) as f32,
                da: da as f32,
                db: db as f32,
                ea: far[0].1 as f32,
                eb: far[1].1 as f32,
            };
            (face, [ga, gb], reads)
        };
        let mut groups: Vec<[u32; 8]> = Vec::new();
        let mut known: HashMap<u32, u32> = HashMap::new();
        let mut faces = Vec::with_capacity(pairs.len());
        let mut face_reads = Reads::with_capacity(pairs.len());
        for pairs in pairs.chunks(AT_A_TIME) {
            go_on()?;
            for (mut face, parents, read) in parallel::map_grained(pairs.len(), 256, |f| make(pairs[f])) {
                for (cell, own, parent) in [(&mut face.behind_a, face.a, parents[0]), (&mut face.behind_b, face.b, parents[1])] {
                    let Some(m) = parent else { continue };
                    *cell = *known.entry(m).or_insert_with(|| {
                        let child = tree.nodes[m as usize].child;
                        let air = std::array::from_fn(|o| {
                            let c = child as usize + o;
                            if tree.nodes[c].body == AIR { number[c] } else { NONE }
                        });
                        if air == [NONE; 8] {
                            return NONE;
                        }
                        groups.push(air);
                        (count + groups.len() - 1) as u32
                    });
                    if *cell == NONE {
                        *cell = own;
                    }
                }
                faces.push(face);
                face_reads.push(&read);
            }
        }
        drop(pairs);
        face_reads.cell.shrink_to_fit();
        face_reads.weight.shrink_to_fit();
        let mut sides = Vec::with_capacity(edges.len());
        let mut side_reads = Reads::with_capacity(edges.len());
        for (c, d) in &edges {
            let n = node(*c);
            let axis = usize::from(*d / 2);
            let up = *d % 2 == 1;
            let h = space.spacing(n.level as usize);
            sides.push(Side {
                cell: *c,
                axis: axis as u8,
                out: if up { 1.0 } else { -1.0 },
                area: (h * h) as f32,
                away: (0.5 * h) as f32,
                outlet: axis == space.axis && up == space.up,
            });
            let mut beyond = n.p;
            beyond[axis] += if up { 1 } else { -1 };
            side_reads.push(&read.pair(n.zone as usize, [n.p, beyond]));
        }
        let body = (0..count as u32).map(|c| node(c).body).collect();
        let level = (0..count as u32).map(|c| node(c).level.min(255) as u8).collect();
        Ok(Cells { tree, leaves, number, body, level, open, air: air_cells, faces, sides, groups, face_reads, side_reads, halvings })
    }

    pub(super) fn count(&self) -> usize {
        self.leaves.len()
    }

    pub(super) fn space(&self) -> &Space {
        &self.tree.space
    }

    #[inline]
    pub(super) fn is_air(&self, c: usize) -> bool {
        c < self.air
    }

    /// The size of the cells next to the walls.
    pub(super) fn finest(&self) -> f64 {
        self.tree.space.spacing(self.level.iter().copied().max().map_or(0, usize::from))
    }

    /// The obstacle a solid cell belongs to.
    pub(super) fn obstacle(&self, c: usize) -> Option<usize> {
        usize::try_from(self.body[c]).ok()
    }

    pub(super) fn spacing(&self, c: usize) -> f64 {
        self.tree.space.spacing(usize::from(self.level[c]))
    }

    /// The cells that lie in obstacle `o`, those it shares with others too.
    pub(super) fn inside(&self, o: usize) -> Vec<u32> {
        let shares = |c: usize| self.tree.shared.get(&self.leaves[c]).is_some_and(|s| s.contains(&(o as u32)));
        (0..self.count()).filter(|c| self.body[*c] == o as i32 || (!self.is_air(*c) && shares(*c))).map(|c| c as u32).collect()
    }

    pub(super) fn places(&self) -> Vec<Place> {
        self.leaves
            .iter()
            .map(|i| {
                let n = self.tree.nodes[*i as usize];
                Place { level: n.level as i32, p: n.p, material: n.body }
            })
            .collect()
    }

    /// The velocity (m/s) up the axis of face `f` and the eddies' diffusivity there, `flow`
    /// being the tunnel's cells zone by zone.
    #[inline]
    pub(super) fn through_face(&self, f: usize, flow: &[[f32; 4]]) -> [f32; 2] {
        self.face_reads.at(f, usize::from(self.faces[f].axis), flow)
    }

    /// How near to a wall face `f` lies: the share of its cells' speed the air has there.
    pub(super) fn nearness(&self, f: usize) -> f32 {
        let range = self.face_reads.first[f] as usize..self.face_reads.first[f + 1] as usize;
        self.face_reads.weight[range].iter().sum::<f32>().clamp(0.02, 1.0)
    }

    /// The velocity (m/s) out of the domain at side `i`.
    pub(super) fn through_side(&self, i: usize, flow: &[[f32; 4]]) -> f32 {
        let s = &self.sides[i];
        s.out * self.side_reads.at(i, usize::from(s.axis), flow)[0]
    }

    /// The means of `value` over the cells of `report`: over the solid ones' solid where `solid`
    /// says so, else over the air (or over what there is of the other); 0 where there is neither.
    pub(super) fn on_grid(&self, value: &[f32], report: &Grid, solid: &[bool]) -> Vec<f64> {
        const POINTS: u32 = 4;
        let space = self.space();
        let deepest = space.levels - 1 + self.halvings;
        let h = space.spacing(deepest);
        let plane = report.cells[0] * report.cells[1];
        parallel::map(report.cells[2], |k| {
            (k * plane..(k + 1) * plane)
                .map(|c| {
                    let x = report.centre(c);
                    let (mut sum, mut points) = ([0.0; 2], [0.0; 2]);
                    for o in 0..POINTS.pow(3) {
                        let at = [o % POINTS, (o / POINTS) % POINTS, o / (POINTS * POINTS)];
                        let p = [0, 1, 2].map(|a| {
                            let y = x[a] + ((f64::from(at[a]) + 0.5) / f64::from(POINTS) - 0.5) * report.spacing;
                            ((y - space.anchor[a]) / h).floor() as i64
                        });
                        let cell = self.tree.find(0, deepest, p).map(|m| self.number[m]).filter(|i| *i != NONE);
                        let Some(i) = cell.map(|i| i as usize) else { continue };
                        let s = usize::from(!self.is_air(i));
                        sum[s] += f64::from(value.get(i).copied().unwrap_or(0.0));
                        points[s] += 1.0;
                    }
                    let s = usize::from(solid.get(c).copied().unwrap_or(false));
                    let s = if points[s] > 0.0 { s } else { 1 - s };
                    if points[s] > 0.0 { sum[s] / points[s] } else { 0.0 }
                })
                .collect::<Vec<f64>>()
        })
        .into_iter()
        .flatten()
        .collect()
    }
}

/// Pairs of cells with a face between them, the lower first, and the cells at the domain's
/// sides; each with twice its axis, and one more for a face above the cell it was found from.
type Pairs = (Vec<(u32, u32, u8)>, Vec<(u32, u8)>);

impl Tree {
    fn pairs(&self, leaves: &[u32], number: &[u32]) -> Pairs {
        const CELLS: usize = 1 << 14;
        let found: Vec<Pairs> = parallel::map(leaves.len().div_ceil(CELLS), |k| {
            let (mut faces, mut sides) = (Vec::new(), Vec::new());
            for (c, leaf) in leaves.iter().enumerate().skip(k * CELLS).take(CELLS) {
                let n = self.nodes[*leaf as usize];
                for d in 0..6u8 {
                    let axis = usize::from(d / 2);
                    let up = d % 2 == 1;
                    let mut p = n.p;
                    p[axis] += if up { 1 } else { -1 };
                    let Some(m) = self.find(n.zone as usize, n.level as usize, p) else {
                        sides.push((c as u32, d));
                        continue;
                    };
                    // A face is made from its finer side, of two alike from the lower.
                    let other = number[m];
                    if self.nodes[m].child == 0 && other != NONE && (up || self.nodes[m].level != n.level) {
                        faces.push(if up { (c as u32, other, d) } else { (other, c as u32, d) });
                    }
                }
            }
            (faces, sides)
        });
        let mut out = Pairs::default();
        for (faces, sides) in found {
            out.0.extend(faces);
            out.1.extend(sides);
        }
        out
    }
}

/// What reading the flow takes.
struct Reading<'a> {
    space: &'a Space,
    solids: &'a [Solid<'a>],
    /// Per zone, the number of its first cell in the flow.
    offset: &'a [usize],
    /// The distance to the wall of the cells next to the halved ones, in their spacing.
    far: &'a HashMap<(u32, [i64; 3]), f32>,
}

/// The distance to the wall, in cells, up to which the air's speed is taken to grow with it.
const SHEARED: f64 = 2.0;

impl Reading<'_> {
    /// The mean of two cells.
    fn pair(&self, z: usize, cells: [[i64; 3]; 2]) -> Read {
        let mut out: Read = Default::default();
        for (i, p) in cells.into_iter().enumerate() {
            if let Some(c) = self.space.zones.get(z).and_then(|zone| zone.air(p)) {
                (out.0[i], out.1[i]) = ((self.offset[z] + c) as u32, 0.5);
            }
        }
        out
    }

    /// Between the centres of zone `z`'s cells around `x`; next to a wall the ratio of the
    /// velocity to the distance to it is what is taken to change evenly.
    fn between(&self, z: usize, x: [f64; 3]) -> Read {
        let mut out: Read = Default::default();
        let Some(zone) = self.space.zones.get(z) else { return out };
        let h = self.space.spacing(zone.level);
        let t = [0, 1, 2].map(|a| (x[a] - self.space.anchor[a]) / h - 0.5);
        let base = t.map(|v| v.floor() as i64);
        let s = [0, 1, 2].map(|a| t[a] - base[a] as f64);
        let d = if zone.walls { to_wall(self.solids, x) / h } else { f64::INFINITY };
        let mut whole = 0.0;
        for o in 0..8 {
            let q = [0, 1, 2].map(|a| base[a] + (o >> a & 1) as i64);
            let w: f64 = (0..3).map(|a| if o >> a & 1 == 1 { s[a] } else { 1.0 - s[a] }).product();
            let Some(c) = zone.air(q) else { continue };
            whole += w;
            let far = if d < SHEARED { self.far.get(&(z as u32, q)).map_or(d, |f| f64::from(*f).max(0.02)) } else { d };
            (out.0[o], out.1[o]) = ((self.offset[z] + c) as u32, if d < SHEARED { w * d / far } else { w } as f32);
        }
        if whole > 0.0 {
            out.1.iter_mut().for_each(|w| *w /= whole as f32);
        }
        out
    }
}
