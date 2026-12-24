//! Multigrid for the heat solve's cells: an aggregation hierarchy built from cells and the faces
//! between them, as the preconditioner of conjugate gradients (the velocity projection) and of
//! BiCGSTAB (the energy equation).
//!
//! Every coarser grid joins the cells of one octree parent that hold the same material. Its
//! faces are the finer ones added up, with twice their distances across: the flow through a face
//! is kept exactly, and the conduction is what cells twice as large would have between them.

#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unimplemented, clippy::todo, clippy::unreachable)]
#![forbid(unsafe_code)]

use std::collections::HashMap;

use fieldcraft_parallel as parallel;

use super::cht::ResidualReport;
use super::tunnel::go_on;
use crate::errors::WorkerError;

/// Rows per task of a parallel loop; sums are taken per block, so they do not depend on the
/// number of threads.
const ROWS: usize = 16_384;
/// The coarsest grid is solved directly once it is this small.
const DIRECT: usize = 400;
const MOST_GRIDS: usize = 40;

/// The faces between cells: `a` and `b` its cells, `area`, the resistance to conduction from
/// each centre to the face for a unit of area, and what the flow carries from `a` to `b`.
#[derive(Debug, Clone, Default)]
pub(super) struct Faces {
    pub a: Vec<u32>,
    pub b: Vec<u32>,
    pub area: Vec<f64>,
    pub ra: Vec<f64>,
    pub rb: Vec<f64>,
    pub flow: Vec<f64>,
}

impl Faces {
    pub(super) fn with_capacity(n: usize) -> Faces {
        let [area, ra, rb, flow] = std::array::from_fn(|_| Vec::with_capacity(n));
        Faces { a: Vec::with_capacity(n), b: Vec::with_capacity(n), area, ra, rb, flow }
    }

    /// Add the face between `a` and `b`: its area, its two resistances, what flows through it.
    pub(super) fn push(&mut self, a: u32, b: u32, [area, ra, rb, flow]: [f64; 4]) {
        self.a.push(a);
        self.b.push(b);
        self.area.push(area);
        self.ra.push(ra);
        self.rb.push(rb);
        self.flow.push(flow);
    }

    pub(super) fn len(&self) -> usize {
        self.a.len()
    }

    /// What the face conducts per unit of difference.
    #[inline]
    pub(super) fn conductance(&self, f: usize) -> f64 {
        let r = self.ra[f] + self.rb[f];
        if r > 0.0 && r.is_finite() { self.area[f] / r } else { 0.0 }
    }
}

/// What a cell loses per unit of its own value through the edges of the domain: by conduction to
/// a held value, and with the flow.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct Loss {
    pub held: f64,
    pub flow: f64,
}

/// Where a cell sits in the octree and what it is made of: cells of one parent and one material
/// are joined on the next coarser grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct Place {
    pub level: i32,
    pub p: [i64; 3],
    pub material: i32,
}

/// A sparse matrix by rows, the diagonal apart.
#[derive(Debug, Clone, Default)]
pub(super) struct Matrix {
    first: Vec<u32>,
    col: Vec<u32>,
    val: Vec<f64>,
    diag: Vec<f64>,
}

impl Matrix {
    /// The upwind matrix of `n` cells: each row the cell's own balance of conduction and flow.
    pub(super) fn new(n: usize, faces: &Faces, loss: &[Loss]) -> Matrix {
        let mut first = vec![0u32; n + 1];
        for c in faces.a.iter().chain(&faces.b) {
            first[*c as usize + 1] += 1;
        }
        for i in 0..n {
            first[i + 1] += first[i];
        }
        let entries = first[n] as usize;
        let (mut col, mut val) = (vec![0u32; entries], vec![0.0; entries]);
        let mut next = first.clone();
        let mut diag: Vec<f64> = loss.iter().map(|l| l.held + l.flow).collect();
        diag.resize(n, 0.0);
        for f in 0..faces.len() {
            let (g, flow) = (faces.conductance(f), faces.flow[f]);
            for (own, other, out) in [(faces.a[f], faces.b[f], flow), (faces.b[f], faces.a[f], -flow)] {
                let at = &mut next[own as usize];
                col[*at as usize] = other;
                val[*at as usize] = -(g + (-out).max(0.0));
                *at += 1;
                diag[own as usize] += g + out.max(0.0);
            }
        }
        // A cell without any exchange keeps its value.
        for d in &mut diag {
            if *d <= 0.0 || !d.is_finite() {
                *d = 1.0;
            }
        }
        Matrix { first, col, val, diag }
    }

    pub(super) fn len(&self) -> usize {
        self.diag.len()
    }

    #[inline]
    fn row(&self, i: usize, x: &[f64]) -> f64 {
        let (s, e) = (self.first[i] as usize, self.first[i + 1] as usize);
        self.col[s..e].iter().zip(&self.val[s..e]).map(|(c, v)| v * x[*c as usize]).sum()
    }

    /// The cells next to `i`.
    pub(super) fn beside(&self, i: usize) -> &[u32] {
        &self.col[self.first[i] as usize..self.first[i + 1] as usize]
    }

    pub(super) fn times(&self, x: &[f64], y: &mut [f64]) {
        parallel::chunks_mut(y, ROWS, |k, y| {
            for (o, y) in y.iter_mut().enumerate() {
                let i = k * ROWS + o;
                *y = self.diag[i] * x[i] + self.row(i, x);
            }
        });
    }
}

pub(super) fn dot(a: &[f64], b: &[f64]) -> f64 {
    parallel::map(a.len().div_ceil(ROWS), |k| {
        let to = ((k + 1) * ROWS).min(a.len());
        a[k * ROWS..to].iter().zip(&b[k * ROWS..to]).map(|(x, y)| x * y).sum::<f64>()
    })
    .into_iter()
    .sum()
}

pub(super) fn size(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

/// `y ← x + k y`.
fn grow(y: &mut [f64], k: f64, x: &[f64]) {
    parallel::chunks_mut(y, ROWS, |b, y| y.iter_mut().zip(&x[b * ROWS..]).for_each(|(y, x)| *y = x + k * *y));
}

/// `y ← y + k x`.
fn add(y: &mut [f64], k: f64, x: &[f64]) {
    parallel::chunks_mut(y, ROWS, |b, y| y.iter_mut().zip(&x[b * ROWS..]).for_each(|(y, x)| *y += k * x));
}

/// A dense matrix's factors, for the coarsest grid.
struct Dense {
    n: usize,
    lu: Vec<f64>,
    order: Vec<usize>,
}

impl Dense {
    fn new(m: &Matrix) -> Dense {
        let n = m.len();
        let mut lu = vec![0.0; n * n];
        for i in 0..n {
            lu[i * n + i] += m.diag[i];
            for e in m.first[i] as usize..m.first[i + 1] as usize {
                lu[i * n + m.col[e] as usize] += m.val[e];
            }
        }
        let mut order: Vec<usize> = (0..n).collect();
        for k in 0..n {
            let best = (k..n).fold(k, |b, i| if lu[i * n + k].abs() > lu[b * n + k].abs() { i } else { b });
            if best != k {
                order.swap(k, best);
                for j in 0..n {
                    lu.swap(k * n + j, best * n + j);
                }
            }
            // A singular grid (no way out of it): its last cell is held.
            if lu[k * n + k].abs() < 1e-300 {
                lu[k * n + k] = 1.0;
            }
            for i in k + 1..n {
                let f = lu[i * n + k] / lu[k * n + k];
                if f != 0.0 {
                    lu[i * n + k] = f;
                    for j in k + 1..n {
                        lu[i * n + j] -= f * lu[k * n + j];
                    }
                }
            }
        }
        Dense { n, lu, order }
    }

    fn solve(&self, b: &[f64], x: &mut [f64]) {
        let n = self.n;
        for i in 0..n {
            x[i] = b[self.order[i]] - (0..i).map(|j| self.lu[i * n + j] * x[j]).sum::<f64>();
        }
        for i in (0..n).rev() {
            x[i] = (x[i] - (i + 1..n).map(|j| self.lu[i * n + j] * x[j]).sum::<f64>()) / self.lu[i * n + i];
        }
    }
}

struct Grid {
    matrix: Matrix,
    /// Each cell's number on the next coarser grid (empty on the coarsest).
    to: Vec<u32>,
    x: Vec<f64>,
    b: Vec<f64>,
}

/// The grids, finest first.
pub(super) struct Multigrid {
    grids: Vec<Grid>,
    last: Option<Dense>,
}

/// The faces between joined cells: those of one pair added up, their distances doubled.
fn join(faces: &Faces, to: &[u32]) -> Faces {
    let mut keys: Vec<(u64, u32)> = Vec::with_capacity(faces.len() / 2);
    for f in 0..faces.len() {
        let (a, b) = (to[faces.a[f] as usize], to[faces.b[f] as usize]);
        if a != b {
            keys.push((u64::from(a.min(b)) << 32 | u64::from(a.max(b)), f as u32));
        }
    }
    keys.sort_unstable();
    let mut out = Faces::default();
    let mut last = u64::MAX;
    for (key, f) in keys {
        let f = f as usize;
        if key != last {
            last = key;
            out.a.push((key >> 32) as u32);
            out.b.push(key as u32);
            for v in [&mut out.area, &mut out.ra, &mut out.rb, &mut out.flow] {
                v.push(0.0);
            }
        }
        let turned = to[faces.a[f] as usize] != (key >> 32) as u32;
        let (ra, rb, flow) = if turned { (faces.rb[f], faces.ra[f], -faces.flow[f]) } else { (faces.ra[f], faces.rb[f], faces.flow[f]) };
        // Conductances add up; each side keeps its share of the resistance.
        let g = faces.conductance(f);
        let i = out.a.len() - 1;
        out.area[i] += g;
        out.ra[i] += g * ra / (ra + rb).max(f64::MIN_POSITIVE);
        out.rb[i] += g * rb / (ra + rb).max(f64::MIN_POSITIVE);
        out.flow[i] += flow;
    }
    for i in 0..out.len() {
        let g = out.area[i];
        if g > 0.0 {
            let (sa, sb) = (out.ra[i] / g, out.rb[i] / g);
            (out.area[i], out.ra[i], out.rb[i]) = (1.0, 2.0 * sa / g, 2.0 * sb / g);
        } else {
            (out.area[i], out.ra[i], out.rb[i]) = (0.0, 0.5, 0.5);
        }
    }
    out
}

impl Multigrid {
    pub(super) fn new(places: &[Place], faces: &Faces, loss: &[Loss]) -> Result<Multigrid, WorkerError> {
        let mut grids = Vec::new();
        let (mut places, mut faces, mut loss) = (places.to_vec(), std::borrow::Cow::Borrowed(faces), loss.to_vec());
        loop {
            go_on()?;
            let n = places.len();
            let matrix = Matrix::new(n, &faces, &loss);
            let mut to = Vec::new();
            let mut coarse: Vec<Place> = Vec::new();
            if n > DIRECT && grids.len() < MOST_GRIDS {
                let mut known: HashMap<Place, u32> = HashMap::with_capacity(n / 4);
                to = places
                    .iter()
                    .map(|c| {
                        let parent = Place { level: c.level - 1, p: c.p.map(|v| v.div_euclid(2)), material: c.material };
                        *known.entry(parent).or_insert_with(|| {
                            coarse.push(parent);
                            (coarse.len() - 1) as u32
                        })
                    })
                    .collect();
                if coarse.len() as f64 > 0.95 * n as f64 {
                    to.clear();
                }
            }
            let done = to.is_empty();
            if !done {
                let mut sum = vec![Loss::default(); coarse.len()];
                for (l, t) in loss.iter().zip(&to) {
                    let s = &mut sum[*t as usize];
                    s.held += 0.5 * l.held;
                    s.flow += l.flow;
                }
                loss = sum;
                faces = std::borrow::Cow::Owned(join(&faces, &to));
                places = coarse;
            }
            grids.push(Grid { matrix, to, x: vec![0.0; n], b: vec![0.0; n] });
            if done {
                break;
            }
        }
        let last = grids.last().filter(|g| g.matrix.len() <= DIRECT).map(|g| Dense::new(&g.matrix));
        Ok(Multigrid { grids, last })
    }

    pub(super) fn matrix(&self) -> &Matrix {
        // `new` always makes the finest grid.
        static NONE: Matrix = Matrix { first: Vec::new(), col: Vec::new(), val: Vec::new(), diag: Vec::new() };
        self.grids.first().map_or(&NONE, |g| &g.matrix)
    }

    /// `z ≈ A⁻¹ r`: one V cycle, symmetric for a symmetric matrix.
    fn cycle(&mut self, r: &[f64], z: &mut [f64]) {
        if let Some(g) = self.grids.first_mut() {
            g.b.copy_from_slice(r);
        }
        let count = self.grids.len();
        for l in 0..count {
            let (upper, lower) = self.grids.split_at_mut(l + 1);
            let Some(g) = upper.last_mut() else { return };
            let m = &g.matrix;
            let Some(next) = lower.first_mut() else {
                if let Some(d) = &self.last {
                    d.solve(&g.b, &mut g.x);
                } else {
                    g.x.fill(0.0);
                    for _ in 0..20 {
                        (0..m.len()).chain((0..m.len()).rev()).for_each(|i| g.x[i] = (g.b[i] - m.row(i, &g.x)) / m.diag[i]);
                    }
                }
                break;
            };
            // Forward from nothing: only the cells before have a value.
            g.x.fill(0.0);
            for i in 0..m.len() {
                g.x[i] = (g.b[i] - m.row(i, &g.x)) / m.diag[i];
            }
            next.b.fill(0.0);
            for i in 0..m.len() {
                next.b[g.to[i] as usize] += g.b[i] - m.diag[i] * g.x[i] - m.row(i, &g.x);
            }
        }
        for l in (0..count.saturating_sub(1)).rev() {
            let (upper, lower) = self.grids.split_at_mut(l + 1);
            let (Some(g), Some(next)) = (upper.last_mut(), lower.first()) else { return };
            let m = &g.matrix;
            for i in 0..m.len() {
                g.x[i] += next.x[g.to[i] as usize];
            }
            for i in (0..m.len()).rev() {
                g.x[i] = (g.b[i] - m.row(i, &g.x)) / m.diag[i];
            }
        }
        if let Some(g) = self.grids.first() {
            z.copy_from_slice(&g.x);
        }
    }

    /// Conjugate gradients for a symmetric matrix, from `x`: the residual left against `b`'s
    /// size, and the iterations; they are reported to `report`.
    pub(super) fn conjugate(
        &mut self,
        b: &[f64],
        x: &mut [f64],
        tol: f64,
        most: usize,
        mut report: Option<ResidualReport>,
    ) -> Result<(f64, usize), WorkerError> {
        let n = b.len();
        let whole = size(b);
        if whole <= 0.0 || !whole.is_finite() {
            return Ok((if whole == 0.0 { 0.0 } else { f64::NAN }, 0));
        }
        let (mut z, mut q) = (vec![0.0; n], vec![0.0; n]);
        self.matrix().times(x, &mut q);
        let mut r: Vec<f64> = b.iter().zip(&q).map(|(b, q)| b - q).collect();
        self.cycle(&r, &mut z);
        let mut p = z.clone();
        let mut rz = dot(&r, &z);
        let mut count = 0;
        while count < most && size(&r) > tol * whole {
            go_on()?;
            count += 1;
            self.matrix().times(&p, &mut q);
            let step = rz / dot(&p, &q);
            if !step.is_finite() {
                break;
            }
            add(x, step, &p);
            add(&mut r, -step, &q);
            if let Some(report) = &mut report {
                report.report(size(&r) / whole);
            }
            self.cycle(&r, &mut z);
            let now = dot(&r, &z);
            grow(&mut p, now / rz, &z);
            rz = now;
        }
        Ok((size(&r) / whole, count))
    }

    /// BiCGSTAB from nothing, to a residual of `tol` of `b`: the residual left and the iterations.
    pub(super) fn stabilised(&mut self, b: &[f64], x: &mut [f64], tol: f64, most: usize) -> Result<(f64, usize), WorkerError> {
        let n = b.len();
        x.fill(0.0);
        let whole = size(b);
        if whole <= 0.0 || !whole.is_finite() {
            return Ok((if whole == 0.0 { 0.0 } else { f64::NAN }, 0));
        }
        let mut r = b.to_vec();
        let shadow = r.clone();
        let mut p = r.clone();
        let (mut hat, mut v, mut t) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
        let mut rho = dot(&shadow, &r);
        let (mut left, mut count) = (1.0, 0);
        while count < most && left > tol {
            go_on()?;
            count += 1;
            self.cycle(&p, &mut hat);
            self.matrix().times(&hat, &mut v);
            let alpha = rho / dot(&shadow, &v);
            if !alpha.is_finite() {
                break;
            }
            add(x, alpha, &hat);
            add(&mut r, -alpha, &v);
            left = size(&r) / whole;
            if left <= tol {
                break;
            }
            self.cycle(&r, &mut hat);
            self.matrix().times(&hat, &mut t);
            let omega = dot(&t, &r) / dot(&t, &t);
            if !omega.is_finite() || omega == 0.0 {
                break;
            }
            add(x, omega, &hat);
            add(&mut r, -omega, &t);
            left = size(&r) / whole;
            let now = dot(&shadow, &r);
            let beta = now / rho * (alpha / omega);
            rho = now;
            if !beta.is_finite() {
                break;
            }
            add(&mut p, -omega, &v);
            grow(&mut p, beta, &r);
        }
        Ok((left, count))
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    /// `n³` cells in a stream along X that leaves at the far side, held at the near one, half of
    /// them of a body that conducts a thousand times as well.
    fn block(n: i64, wind: f64) -> (Vec<Place>, Faces, Vec<Loss>) {
        let cell = |p: [i64; 3]| (p[0] + n * (p[1] + n * p[2])) as u32;
        let body = |p: [i64; 3]| i32::from(p[2] < n / 2);
        let (mut places, mut faces, mut loss) = (Vec::new(), Faces::default(), Vec::new());
        for k in 0..n {
            for j in 0..n {
                for i in 0..n {
                    let p = [i, j, k];
                    places.push(Place { level: 5, p, material: body(p) });
                    let flow = if body(p) == 0 { wind } else { 0.0 };
                    loss.push(Loss { held: if i == 0 { 2.0 } else { 0.0 }, flow: if i == n - 1 { flow } else { 0.0 } });
                    for a in 0..3 {
                        let mut q = p;
                        q[a] += 1;
                        if q[a] < n {
                            let r = [p, q].map(|p| if body(p) == 0 { 0.5 } else { 0.0005 });
                            faces.push(cell(p), cell(q), [1.0, r[0], r[1], if a == 0 { flow } else { 0.0 }]);
                        }
                    }
                }
            }
        }
        (places, faces, loss)
    }

    fn left(grids: &Multigrid, b: &[f64], x: &[f64]) -> f64 {
        let mut y = vec![0.0; b.len()];
        grids.matrix().times(x, &mut y);
        size(&b.iter().zip(&y).map(|(b, y)| b - y).collect::<Vec<_>>()) / size(b)
    }

    /// Both solvers bring the residual they report down to what is asked, in a few rounds that
    /// hardly grow with the number of cells, in still and in moving air.
    #[test]
    fn the_solvers_reach_their_residual_in_a_few_rounds() {
        for n in [12, 24] {
            let b: Vec<f64> = (0..n * n * n).map(|c| f64::from((c * 7919 % 101) as u32) - 50.0).collect();
            let (places, faces, loss) = block(n, 0.0);
            let mut grids = Multigrid::new(&places, &faces, &loss).unwrap();
            let mut x = vec![0.0; b.len()];
            let (said, rounds) = grids.conjugate(&b, &mut x, 1e-9, 100, None).unwrap();
            assert!(said <= 1e-9 && left(&grids, &b, &x) < 1e-8 && rounds <= 40, "{n}: {said} after {rounds}");
            let (places, faces, loss) = block(n, 3.0);
            let mut grids = Multigrid::new(&places, &faces, &loss).unwrap();
            let (said, rounds) = grids.stabilised(&b, &mut x, 1e-9, 100).unwrap();
            assert!(said <= 1e-9 && left(&grids, &b, &x) < 1e-8 && rounds <= 30, "{n}: {said} after {rounds}");
        }
    }

    /// Nothing to solve and nothing solvable end without a round, not in a panic.
    #[test]
    fn an_empty_or_broken_balance_ends_at_once() {
        let (places, faces, loss) = block(6, 1.0);
        let mut grids = Multigrid::new(&places, &faces, &loss).unwrap();
        let mut x = vec![0.0; 216];
        assert_eq!(grids.conjugate(&[0.0; 216], &mut x, 1e-9, 9, None).unwrap(), (0.0, 0));
        assert_eq!(grids.stabilised(&[0.0; 216], &mut x, 1e-9, 9).unwrap(), (0.0, 0));
        assert!(grids.conjugate(&[f64::NAN; 216], &mut x, 1e-9, 9, None).unwrap().0.is_nan());
        assert!(Multigrid::new(&[], &Faces::default(), &[]).unwrap().stabilised(&[], &mut [], 1e-9, 9).is_ok());
    }
}
