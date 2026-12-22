//! Consistent mortar ties for isolated flat joints whose meshes are not nested.
//!
//! A mortar tie holds `∫ μ (u_s − u_m) dA = 0` for every multiplier μ, so the main side receives
//! `Mᵀ D⁻ᵀ f_s` from the forces `f_s` of the secondary side. FieldCraft ([`fieldcraft_solver::tie`])
//! takes the dual quadratic multipliers. They make D diagonal and reproduce a uniform traction,
//! but not a linear one: under bending the main side then gets the right force and moment spread
//! wrongly over its nodes, unless the secondary trace space contains the main one (the nested
//! case the worker resolves by its choice of sides).
//!
//! Here the multipliers are the secondary face's own quadratic shape functions,
//! `u_s = W u_m`, `W = D⁻¹ M`, `D_ab = ∫ N_a N_b dA`, `M_aj = ∫ N_a N_j dA`,
//! the standard mortar method (C. Bernardi, Y. Maday, A. T. Patera, *A new nonconforming approach
//! to domain decomposition: the mortar element method*, Collège de France Seminar XI, 13–51, 1994;
//! F. Ben Belgacem, *The mortar finite element method with Lagrange multipliers*, Numer. Math.
//! 84:173–197, 1999). On a fully covered flat patch of straight Tri6 faces W reproduces every
//! quadratic displacement. A quadratic traction t gives `f_s = D t`, hence
//! `Wᵀ f_s = Mᵀ t = ∫ N_m t dA`, the main side's own consistent forces. Uniform tension and pure
//! bending therefore cross the joint exactly whichever side is secondary. The price is that D⁻¹,
//! and so W, is dense over the interface; the dual basis avoids that (B. I. Wohlmuth, *A mortar
//! finite element method using dual spaces for the Lagrange multiplier*, SIAM J. Numer. Anal.
//! 38(3):989–1012, 2000), but no dual basis supported on the faces around its node reproduces
//! higher polynomials (P. Oswald, B. I. Wohlmuth, *On polynomial reproduction of dual FE bases*,
//! 13th Int. Conf. on Domain Decomposition Methods, 85–96, 2002).
//!
//! FieldCraft's static step takes only its own tie rows, so [`solve`] repeats that step from its
//! public parts for the solid models these joints occur in: the same loads, supports, element
//! kernels, elimination, factorization and stress recovery with these rows in place of its own.

use std::collections::{BTreeMap, BTreeSet};

use fieldcraft_fem::contact::{Aabb, Grid, bounds};
use fieldcraft_fem::element::{Extrapolation, extrapolation};
use fieldcraft_fem::mortar::integrate_faces;
use fieldcraft_fem::{DofKind, von_mises};
use fieldcraft_mesh::tet::QualityMesh;
use fieldcraft_model::{ElementFace, ElementKind, Model, Procedure, progress};
use fieldcraft_parallel as parallel;
use fieldcraft_solver::analysis::{ElementStress, Stats};
use fieldcraft_solver::cholesky::{Factor, FactorError, UpperColumns};
use fieldcraft_solver::constraints::{Budget, Reduction, support_rows, symmetry_rows};
use fieldcraft_solver::ordering::fill_reducing_order;
use fieldcraft_solver::sparse::{Csr, ElementMatrix, NodeGraph, Scatter};
use fieldcraft_solver::system::{self, Mesh};
use fieldcraft_solver::{Error, Limits, Result, StaticResult};

use crate::assembly::{MORTAR_NEGLIGIBLE, REFINEMENT_TOL, build_mortar_faces, straight_triangles_in_one_plane};

/// Nodes of a Tri6 face.
const TRI6: usize = 6;
/// Largest number of nodes on the larger side of a study's joints, all together.
///
/// The solve takes no longer than with FieldCraft's ties, but every node next to the joint is
/// coupled to all its main nodes, so memory grows with the square of the joint. Measured on
/// two bonded blocks of n × n × t cells, the worst (t = 2) had peaks of 1.3 → 2.7 GB at 1089 nodes,
/// 1.8 → 4.4 GB at 1521 and 2.8 → 7.6 GB at 2209; thick ones (t = n) 5.4 → 6.3 GB at 1089.
/// This keeps the extra memory below about 2 GB.
pub(crate) const MAX_NODES: usize = 1200;

/// Per 1-based secondary node: the main nodes it follows and their weights.
pub(crate) type Weights = BTreeMap<u32, Vec<(u32, f64)>>;

/// What the consistent formulation makes of a joint.
#[derive(Debug)]
pub(crate) enum Joint {
    /// The rows of `W`, and the number of nodes on the larger side.
    Weights(Weights, usize),
    /// It applies, but the larger side has this many nodes, more than the limit.
    TooLarge(usize),
    /// Not a fully overlapping pair of flat straight-sided Tri6 patches, or nested ones, which
    /// FieldCraft's own tie carries exactly.
    NotApplicable,
}

/// The consistent weights of the joint of two sets of element faces, at most `max_nodes` a side.
pub(crate) fn joint(qmesh: &QualityMesh, main_faces: &[ElementFace], secondary_faces: &[ElementFace], max_nodes: usize) -> Joint {
    let main = build_mortar_faces(qmesh, main_faces, None);
    let secondary = build_mortar_faces(qmesh, secondary_faces, None);
    if qmesh.kind != ElementKind::Tet10
        || main.len() != main_faces.len()
        || secondary.len() != secondary_faces.len()
        || !straight_triangles_in_one_plane(&main, &secondary)
    {
        return Joint::NotApplicable;
    }
    let number = |faces: &[crate::assembly::MortarFace]| -> BTreeMap<u32, usize> {
        let labels: BTreeSet<u32> = faces.iter().flat_map(|f| f.nodes.iter().copied()).collect();
        labels.into_iter().zip(0..).collect()
    };
    let (main_index, secondary_index) = (number(&main), number(&secondary));

    // ∫ N_a N_b and ∫ N_a N_j over the exact overlaps. Taking D over the overlaps too, rather than
    // over whole faces, makes W reproduce quadratics to round-off however the clipping rounds.
    let boxes: Vec<Aabb> = main.iter().map(|f| bounds(&f.xyz, f.reach)).collect();
    let grid = Grid::new(&boxes, 4 * boxes.len() + 64);
    let mut candidates = Vec::new();
    let mut covered = vec![0.0_f64; main.len()];
    let mut mass: Vec<BTreeMap<usize, f64>> = vec![BTreeMap::new(); secondary_index.len()];
    let mut mixed: Vec<Vec<(usize, f64)>> = vec![Vec::new(); main_index.len()];
    let mut nested = true;
    let whole = |covered: f64, area: f64| (covered / area - 1.0).abs() <= REFINEMENT_TOL;
    let area_of = |f: &crate::assembly::MortarFace| fieldcraft_fem::mortar::dot(f.area_vec, f.area_vec).sqrt();
    for sf in &secondary {
        let rows: Vec<usize> = sf.nodes.iter().filter_map(|n| secondary_index.get(n).copied()).collect();
        let own_area = area_of(sf);
        let (mut total, mut parents) = (0.0, 0);
        grid.candidates_in(&bounds(&sf.xyz, 0.0), &mut candidates);
        for &c in &candidates {
            let (Some(mf), Some(main_covered)) = (main.get(c as usize), covered.get_mut(c as usize)) else { continue };
            let mut own = [[0.0; TRI6]; TRI6];
            let mut cross = [[0.0; TRI6]; TRI6];
            let mut area = 0.0;
            integrate_faces(&sf.xyz, &mf.xyz, |p| {
                area += p.weight;
                for ((own, cross), a) in own.iter_mut().zip(&mut cross).zip(p.secondary) {
                    for (x, b) in own.iter_mut().zip(p.secondary) {
                        *x += p.weight * a * b;
                    }
                    for (x, j) in cross.iter_mut().zip(p.main) {
                        *x += p.weight * a * j;
                    }
                }
            });
            if area <= 0.0 {
                continue;
            }
            total += area;
            *main_covered += area;
            parents += usize::from(area > REFINEMENT_TOL * own_area);
            for ((&a, own), cross) in rows.iter().zip(&own).zip(&cross) {
                if let Some(row) = mass.get_mut(a) {
                    for (&b, v) in rows.iter().zip(own) {
                        *row.entry(b).or_insert(0.0) += v;
                    }
                }
                for (label, &v) in mf.nodes.iter().zip(cross) {
                    if let Some(column) = main_index.get(label).and_then(|&j| mixed.get_mut(j)) {
                        column.push((a, v));
                    }
                }
            }
        }
        if !whole(total, own_area) {
            return Joint::NotApplicable;
        }
        nested &= parents == 1;
    }
    if nested || !covered.iter().zip(&main).all(|(a, f)| whole(*a, area_of(f))) {
        return Joint::NotApplicable;
    }
    let largest = main_index.len().max(secondary_index.len());
    if largest > max_nodes {
        return Joint::TooLarge(largest);
    }
    let main_labels: Vec<u32> = main_index.into_keys().collect();
    match project(&mass, &mixed, &main_labels, &secondary_index) {
        Some(weights) if reproduces_positions(qmesh, &weights) => Joint::Weights(weights, largest),
        _ => Joint::NotApplicable,
    }
}

/// `W = D⁻¹ M` from D by rows and M by columns.
fn project(
    mass: &[BTreeMap<usize, f64>],
    mixed: &[Vec<(usize, f64)>],
    main_labels: &[u32],
    secondary_index: &BTreeMap<u32, usize>,
) -> Option<Weights> {
    let n = mass.len();
    let mut d = Csr { n, ptr: vec![0], idx: Vec::new(), val: Vec::new() };
    for row in mass {
        d.idx.extend(row.keys());
        d.val.extend(row.values());
        d.ptr.push(d.idx.len());
    }
    let factor = Factor::new(&UpperColumns::from_symmetric(&d), usize::MAX).ok()?;
    let mut columns: Vec<Vec<f64>> = mixed
        .iter()
        .map(|entries| {
            let mut column = vec![0.0; n];
            for &(a, v) in entries {
                if let Some(x) = column.get_mut(a) {
                    *x += v;
                }
            }
            column
        })
        .collect();
    factor.solve_many(&mut columns.iter_mut().map(Vec::as_mut_slice).collect::<Vec<_>>()).ok()?;
    let row = |a: usize| {
        let terms = main_labels.iter().zip(&columns).filter_map(|(&j, column)| column.get(a).map(|&w| (j, w)));
        // Not a number stays, for the check of the weights to refuse.
        terms.filter(|(_, w)| w.abs() > MORTAR_NEGLIGIBLE || w.is_nan()).collect()
    };
    Some(secondary_index.iter().map(|(&label, &a)| (label, row(a))).collect())
}

/// Every secondary node lies where its main nodes put it: rigid motions and uniform strains cross.
fn reproduces_positions(qmesh: &QualityMesh, weights: &Weights) -> bool {
    let point = |label: u32| (label as usize).checked_sub(1).and_then(|i| qmesh.points.get(i)).copied();
    weights.iter().all(|(&s, terms)| {
        let Some(at) = point(s) else { return false };
        // Relative to the node, so that a joint far from the origin loses no digits.
        let (mut sum, mut offset, mut size) = (0.0_f64, [0.0_f64; 3], 0.0_f64);
        for &(m, w) in terms {
            let Some(p) = point(m) else { return false };
            let r = fieldcraft_fem::mortar::sub(p, at);
            sum += w;
            for (o, x) in offset.iter_mut().zip(r) {
                *o += w * x;
            }
            size = size.max(fieldcraft_fem::mortar::dot(r, r).sqrt());
        }
        (sum - 1.0).abs() <= 1e-9 && offset.iter().all(|o| o.abs() <= 1e-9 * size)
    })
}

/// The joints of a model whose ties [`solve`] replaces, by FieldCraft tie name.
pub(crate) type Joints = BTreeMap<String, Weights>;

fn internal(what: &str) -> Error {
    Error::Internal(what.into())
}

/// The linear static step `step` of a model of solid elements, with the ties named in `joints`
/// held by their consistent weights and every other tie by FieldCraft's rows. The same as
/// [`fieldcraft_solver::solve_static`] when `joints` is empty; a model with anything but solid
/// elements, or with temperatures, is refused.
pub(crate) fn solve(model: &Model, step: &str, joints: &Joints, limits: &Limits) -> Result<StaticResult> {
    progress::check()?;
    let resolved = model.resolve()?;
    let step = model.select_step(Some(step), |p| matches!(p, Procedure::Static {}), "static")?;
    system::refuse_contact_in_step(model, step, "linear static")?;
    let mesh = Mesh::new(model, &resolved, limits.max_dofs)?;
    let solids_only = mesh.theory.is_none()
        && mesh.points.is_empty()
        && mesh.trusses.is_empty()
        && mesh.structural.is_empty()
        && mesh.discrete.springs.is_empty()
        && mesh.discrete.masses.is_empty()
        && model.initial_fields().is_empty()
        && system::temperature_loads(model, &resolved, &mesh, step)?.is_none();
    if !solids_only {
        return Err(Error::NotSupported("consistent mortar ties outside mechanical models of solid elements".into()));
    }
    let mut warnings: Vec<String> = resolved.warnings.iter().map(ToString::to_string).chain(mesh.warnings.iter().cloned()).collect();
    warnings.extend(system::inelastic_warnings(model));

    // Supports first, as the elimination takes them, then the ties. The joints' nodes stay free
    // here: no other constraint has them, so they can be eliminated from the reduced system.
    let mut rows = symmetry_rows(model, &resolved, &mesh, step, |_| true)?;
    rows.extend(support_rows(model, &resolved, &mesh, step, true, &mut warnings)?);
    rows.extend(fieldcraft_solver::tie::rows(model, &resolved, &mesh, &mut warnings)?.into_iter().filter(|r| !joints.contains_key(r.coupling)));

    let graph = NodeGraph::new(mesh.block_count(), mesh.blocks());
    let order = fill_reducing_order(&mesh.xyz, &graph.adjacency);
    let budget = Budget { max_bytes: limits.max_factor_entries.saturating_mul(8), pattern_entries: graph.entries(&mesh.layout), matrices: 1 };
    let reduction = Reduction::new(
        &mesh.layout,
        mesh.extra_dofs(),
        &order,
        &rows,
        |active| system::prescribed(model, &resolved, &mesh, step, true, active, &mut warnings),
        budget,
    )?;
    drop(rows);
    if reduction.neq() == 0 {
        return Err(Error::Invalid("every degree of freedom is prescribed; there is nothing to solve".into()));
    }
    let f = system::loads(model, &resolved, &mesh, step, &reduction.active)?;
    let k = stiffness(&mesh, &graph)?;
    let [reduced] = reduction.reduce([&k])?;
    let bonds = Bonds::new(&mesh, &reduction, joints)?;
    let columns = if joints.is_empty() { UpperColumns::from_symmetric(&reduced) } else { bonds.condense(&reduced, limits.max_factor_entries)? };
    drop(reduced);
    let factor = Factor::new(&columns, limits.max_factor_entries).map_err(|e| factor_error(&e))?;
    drop(columns);
    let mut q = bonds.restrict(&reduction.rhs(&f, &k));
    factor.solve(&mut q)?;
    let u = reduction.expand(&bonds.expand(&q), true);
    if u.iter().any(|x| !x.is_finite()) {
        return Err(Error::Singular("the solution is not finite; the model is ill-conditioned".into()));
    }
    let reactions = reduction.reactions(&k, &u, &f);
    let per_node = |full: &[f64]| -> Vec<[f64; 3]> {
        let value = |n: usize, kind| mesh.layout.dof(n, kind).and_then(|d| full.get(d)).copied().unwrap_or(0.0);
        (0..mesh.labels.len()).map(|n| [DofKind::Ux, DofKind::Uy, DofKind::Uz].map(|kind| value(n, kind))).collect()
    };
    let (displacement, reaction, applied) = (per_node(&u), per_node(&reactions), per_node(&f));
    let total = |v: &[[f64; 3]]| v.iter().fold([0.0; 3], |s, x| [s[0] + x[0], s[1] + x[1], s[2] + x[2]]);
    let (applied_total, reaction_total) = (total(&applied), total(&reaction));
    let imbalance = applied_total.iter().zip(&reaction_total).map(|(a, r)| (a + r).abs()).fold(0.0, f64::max);
    let scale = reaction.iter().chain([&applied_total, &reaction_total]).flatten().fold(0.0_f64, |m, v| m.max(v.abs()));
    let (elements, stress) = stresses(&mesh, &displacement)?;
    if scale > 0.0 && imbalance > system::BALANCE_TOLERANCE * scale {
        warnings.push(format!("loads and reactions differ by {imbalance:.3e} (relative {:.1e})", imbalance / scale));
    }
    let nodes = mesh.labels.len();
    Ok(StaticResult {
        step: step.name.clone(),
        nodes: mesh.labels.clone(),
        displacement,
        rotation: vec![[0.0; 3]; nodes],
        reaction,
        reaction_moment: vec![[0.0; 3]; nodes],
        von_mises: stress.iter().map(von_mises).collect(),
        stress,
        elements,
        shells: Vec::new(),
        beams: Vec::new(),
        reference_points: Vec::new(),
        applied_total,
        reaction_total,
        stats: Stats { dofs: mesh.dofs(), equations: q.len(), factor_entries: factor.entries(), lanczos_vectors: 0 },
        warnings,
        table_ranges: Vec::new(),
        temperature: None,
        nonlinear: None,
        contacts: Vec::new(),
    })
}

/// What the joints make of an equation of the system they are eliminated from.
#[derive(Clone, Copy)]
enum Role {
    /// Kept, with this number.
    Free(usize),
    /// Kept: component `.1` of main node `.0`. These follow the free ones. Every node next to a
    /// secondary face depends on every main node of its joint: last, the main nodes only add
    /// their rows to those columns; earlier, each would join all those nodes to one another.
    Main(usize, usize),
    /// Eliminated: component `.1` of secondary node `.0`.
    Secondary(usize, usize),
}

/// The joints' secondary nodes in terms of their main nodes: `u = T q`, T = 1 but for the rows W.
struct Bonds {
    roles: Vec<Role>,
    /// Per secondary node: its main nodes, ascending, and their weights.
    rows: Vec<Vec<(usize, f64)>>,
    /// The free equations and the main nodes.
    free: usize,
    main: usize,
}

/// Part of a dense row: its first column, and its values from there.
type Span = (usize, Vec<f64>);

/// Main nodes whose columns are made together, few enough to stay in the cache.
const TILE: usize = 16;

/// `y += a x` over the common length.
fn add_scaled(y: &mut [f64], a: f64, x: &[f64]) {
    for (y, x) in y.iter_mut().zip(x) {
        *y += a * x;
    }
}

impl Bonds {
    fn new(mesh: &Mesh, reduction: &Reduction, joints: &Joints) -> Result<Bonds> {
        let mut equation = vec![None; mesh.layout.dofs()];
        for (e, &dof) in reduction.eq_dof.iter().enumerate() {
            if let Some(slot) = equation.get_mut(dof) {
                *slot = Some(e);
            }
        }
        let mut roles = vec![None; reduction.neq()];
        let mut take = |label: u32, role: &dyn Fn(usize) -> Role| -> Result<()> {
            let slot = mesh.node(label).ok_or_else(|| internal("a tied node the mesh does not have"))?;
            for (c, kind) in [DofKind::Ux, DofKind::Uy, DofKind::Uz].into_iter().enumerate() {
                let e = equation.get(mesh.dof(slot, kind)?).copied().flatten();
                match e.and_then(|e| roles.get_mut(e)) {
                    Some(free @ None) => *free = Some(role(c)),
                    _ => return Err(Error::NotSupported(format!("a consistent mortar tie whose node {label} another constraint holds"))),
                }
            }
            Ok(())
        };
        let (mut rows, mut main) = (Vec::new(), 0);
        for weights in joints.values() {
            let labels: BTreeSet<u32> = weights.values().flatten().map(|t| t.0).collect();
            let index: BTreeMap<u32, usize> = labels.into_iter().zip(main..).collect();
            main += index.len();
            for (&label, &m) in &index {
                take(label, &|c| Role::Main(m, c))?;
            }
            for (&label, terms) in weights {
                take(label, &|c| Role::Secondary(rows.len(), c))?;
                let mut row: Vec<(usize, f64)> = terms.iter().filter_map(|(m, w)| Some((*index.get(m)?, *w))).collect();
                row.sort_unstable_by_key(|t| t.0);
                rows.push(row);
            }
        }
        let mut free = 0;
        let mut number = || {
            free += 1;
            Role::Free(free - 1)
        };
        let roles = roles.into_iter().map(|r| r.unwrap_or_else(&mut number)).collect();
        Ok(Bonds { roles, rows, free, main })
    }

    fn row(&self, secondary: usize) -> &[(usize, f64)] {
        self.rows.get(secondary).map(Vec::as_slice).unwrap_or_default()
    }

    /// The first main column of row `e` of `K T` and the end of the last, if it has any.
    fn reach(&self, k: &Csr, e: usize) -> Option<(usize, usize)> {
        let (mut first, mut end) = (usize::MAX, 0);
        for role in k.row(e).0.iter().filter_map(|c| self.roles.get(*c)) {
            let (a, b) = match *role {
                Role::Free(_) => continue,
                Role::Main(m, _) => (m, m),
                Role::Secondary(s, _) => match (self.row(s).first(), self.row(s).last()) {
                    (Some(a), Some(b)) => (a.0, b.0),
                    _ => continue,
                },
            };
            (first, end) = (first.min(3 * a), end.max(3 * b + 3));
        }
        (first < end).then_some((first, end))
    }

    /// The main columns of row `e` of `K T`, if it has any.
    fn product(&self, k: &Csr, e: usize) -> Option<Span> {
        let (columns, values) = k.row(e);
        let entries = || columns.iter().zip(values).filter_map(|(c, v)| Some((*self.roles.get(*c)?, *v)));
        let (first, end) = self.reach(k, e)?;
        let mut out = vec![0.0; end - first];
        let mut add = |m: usize, c: usize, v: f64| {
            if let Some(x) = (3 * m + c).checked_sub(first).and_then(|i| out.get_mut(i)) {
                *x += v;
            }
        };
        for (role, v) in entries() {
            match role {
                Role::Free(_) => {}
                Role::Main(m, c) => add(m, c, v),
                Role::Secondary(s, c) => self.row(s).iter().for_each(|&(m, w)| add(m, c, v * w)),
            }
        }
        Some((first, out))
    }

    /// The most 8-byte entries [`Bonds::condense`] holds for the joints: the dense rows of `K T`
    /// and the main nodes' triangle, and the value and index of each in the reduced matrix.
    fn coupling_entries(&self, k: &Csr) -> usize {
        let rows = (0..k.n).filter_map(|e| self.reach(k, e)).fold(0_usize, |sum, (first, end)| sum.saturating_add(end - first));
        let main = self.main.saturating_mul(3);
        rows.saturating_add(main.saturating_mul(main.saturating_add(1)) / 2).saturating_mul(3)
    }

    /// `Tᵀ K T`, as `K T` first and then `Tᵀ` of it: K's rows next to the joint times the dense W
    /// twice in a row would cost as many times more as a node has neighbours.
    fn condense(&self, k: &Csr, max_entries: usize) -> Result<UpperColumns> {
        let entries = self.coupling_entries(k);
        if entries > max_entries {
            return Err(Error::Limit(format!("coupling the bonded interfaces needs {entries} entries; the limit is {max_entries}")));
        }
        let products = parallel::map_grained(k.n, GRAIN, |e| self.product(k, e));
        progress::check()?;
        let mut secondary: Vec<[Option<&Span>; 3]> = vec![[None; 3]; self.rows.len()];
        let mut main: Vec<Option<&Span>> = vec![None; 3 * self.main];
        // The free rows with main columns, by number.
        let mut beside: Vec<(usize, &Span)> = Vec::new();
        let (mut ptr, mut idx, mut val) = (vec![0], Vec::new(), Vec::new());
        for (e, (role, product)) in self.roles.iter().zip(&products).enumerate() {
            match *role {
                Role::Free(number) => {
                    let (columns, values) = k.row(e);
                    for (c, v) in columns.iter().zip(values) {
                        if let Some(&Role::Free(c)) = self.roles.get(*c)
                            && c <= number
                        {
                            idx.push(c);
                            val.push(*v);
                        }
                    }
                    ptr.push(idx.len());
                    beside.extend(product.as_ref().map(|p| (number, p)));
                }
                Role::Main(m, c) => {
                    if let Some(slot) = main.get_mut(3 * m + c) {
                        *slot = product.as_ref();
                    }
                }
                Role::Secondary(s, c) => {
                    if let Some(slot) = secondary.get_mut(s).and_then(|s| s.get_mut(c)) {
                        *slot = product.as_ref();
                    }
                }
            }
        }
        let tiles = parallel::map_grained(self.main.div_ceil(TILE), 1, |tile| {
            let start = tile * TILE;
            let mut columns: Vec<Vec<f64>> = (3 * start..3 * (start + TILE).min(self.main)).map(|c| vec![0.0; c + 1]).collect();
            let mut add = |at: usize, w: f64, (first, x): &Span| {
                if let Some(y) = columns.get_mut(at).and_then(|y| y.get_mut(*first..)) {
                    add_scaled(y, w, x);
                }
            };
            for at in 0..3 * TILE {
                if let Some(span) = main.get(3 * start + at).copied().flatten() {
                    add(at, 1.0, span);
                }
            }
            for (terms, products) in self.rows.iter().zip(&secondary) {
                let own = terms.get(terms.partition_point(|t| t.0 < start)..terms.partition_point(|t| t.0 < start + TILE)).unwrap_or_default();
                for (c, span) in products.iter().enumerate() {
                    for (m, w) in own {
                        if let Some(span) = span {
                            add(3 * (m - start) + c, *w, span);
                        }
                    }
                }
            }
            columns
        });
        progress::check()?;
        // Far apart, nodes of a joint do not feel one another, and separate joints need not.
        let coupled = |x: &[f64]| x.iter().filter(|v| **v != 0.0).count();
        let more = beside.iter().map(|(_, (_, x))| coupled(x)).chain(tiles.iter().flatten().map(|x| coupled(x))).sum();
        idx.try_reserve_exact(more)
            .and_then(|()| val.try_reserve_exact(more))
            .map_err(|_| Error::Limit("not enough memory for the bonded interfaces".into()))?;
        for (c, column) in tiles.into_iter().flatten().enumerate() {
            let above = beside.iter().filter_map(|(number, (first, x))| Some((*number, *x.get(c.checked_sub(*first)?)?)));
            for (number, v) in above.chain((self.free..).zip(column)).filter(|(_, v)| *v != 0.0) {
                idx.push(number);
                val.push(v);
            }
            ptr.push(idx.len());
        }
        Ok(UpperColumns { n: self.free + 3 * self.main, ptr, idx, val })
    }

    /// `Tᵀ b`.
    fn restrict(&self, b: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; self.free + 3 * self.main];
        let mut add = |i: usize, v: f64| {
            if let Some(x) = out.get_mut(i) {
                *x += v;
            }
        };
        for (role, &v) in self.roles.iter().zip(b) {
            match *role {
                Role::Free(number) => add(number, v),
                Role::Main(m, c) => add(self.free + 3 * m + c, v),
                Role::Secondary(s, c) => self.row(s).iter().for_each(|&(m, w)| add(self.free + 3 * m + c, w * v)),
            }
        }
        out
    }

    /// `T q`.
    fn expand(&self, q: &[f64]) -> Vec<f64> {
        let value = |i: usize| q.get(i).copied().unwrap_or(0.0);
        let of = |role: &Role| match *role {
            Role::Free(number) => value(number),
            Role::Main(m, c) => value(self.free + 3 * m + c),
            Role::Secondary(s, c) => self.row(s).iter().map(|&(m, w)| w * value(self.free + 3 * m + c)).sum(),
        };
        self.roles.iter().map(of).collect()
    }
}

fn factor_error(e: &FactorError) -> Error {
    match e {
        FactorError::TooLarge { entries, limit } => Error::Limit(format!("the factorization needs {entries} entries; the limit is {limit}")),
        FactorError::OutOfMemory { entries } => Error::Limit(format!("not enough memory for the factorization ({entries} entries)")),
        FactorError::Cancelled => Error::Model(fieldcraft_model::Error::Cancelled),
        FactorError::Internal(what) => Error::Internal(what.clone()),
        FactorError::NotPositiveDefinite { .. } | FactorError::Singular { .. } => Error::Singular("the stiffness is singular".into()),
    }
}

/// Elements whose matrices are held at once, and per parallel task.
const ROUND: usize = 4096;
const GRAIN: usize = 16;

/// The stiffness of the solid elements.
fn stiffness(mesh: &Mesh, graph: &NodeGraph) -> Result<Csr> {
    let mut k = graph.zero_matrix(&mesh.layout);
    let mut scatter = Scatter::new(mesh.layout.slots());
    for elements in mesh.elements.chunks(ROUND) {
        let computed = parallel::map_grained(elements.len(), GRAIN, |i| {
            let e = elements.get(i).ok_or_else(|| internal("element index"))?;
            let kernel = e.kernel()?;
            Ok((kernel.dofs().node, kernel.stiffness(&e.d).map_err(|err| Error::element(e.label, err))?.data))
        })
        .into_iter()
        .collect::<Result<Vec<_>>>()?;
        let entries: Vec<ElementMatrix<'_>> =
            elements.iter().zip(&computed).map(|(e, (kinds, data))| ElementMatrix::Block { nodes: &e.nodes, kinds: *kinds, data }).collect();
        scatter.add(&mut k, &mesh.layout, &entries)?;
    }
    Ok(k)
}

/// The stresses of every element, and their averages at the nodes.
fn stresses(mesh: &Mesh, displacement: &[[f64; 3]]) -> Result<(Vec<ElementStress>, Vec<[f64; 6]>)> {
    let computed = parallel::map_grained(mesh.elements.len(), GRAIN, |i| {
        let e = mesh.elements.get(i).ok_or_else(|| internal("element index"))?;
        let kernel = e.kernel()?;
        let u: Vec<[f64; 3]> = e.nodes.iter().map(|n| displacement.get(*n).copied().unwrap_or_default()).collect();
        let points = kernel.stresses_from(&e.d, &u, &[], None, None).map_err(|err| Error::element(e.label, err))?;
        Ok::<_, Error>((points, kernel.ty(), kernel.rule()))
    });
    let mut recovery: Option<(&'static fieldcraft_fem::ElementType, fieldcraft_fem::quadrature::Rule, Extrapolation)> = None;
    let mut sums = vec![([0.0; 6], 0.0_f64); mesh.labels.len()];
    let mut elements = Vec::with_capacity(mesh.elements.len());
    for (e, computed) in mesh.elements.iter().zip(computed) {
        let (points, ty, rule) = computed?;
        if !recovery.as_ref().is_some_and(|(t, r, _)| std::ptr::eq(*t, ty) && *r == rule) {
            recovery = Some((ty, rule, extrapolation(ty, rule).map_err(|err| Error::element(e.label, err))?));
        }
        let values: Vec<[f64; 6]> = points.iter().map(|p| p.stress).collect();
        let nodal = recovery.as_ref().map(|(_, _, x)| x.apply(&values)).unwrap_or_default();
        for (n, s) in e.nodes.iter().zip(&nodal) {
            if let Some((sum, count)) = sums.get_mut(*n) {
                for (x, v) in sum.iter_mut().zip(s) {
                    *x += v;
                }
                *count += 1.0;
            }
        }
        elements.push(ElementStress { label: e.label, kind: e.kind, points, nodal, plastic_strain: Vec::new() });
    }
    Ok((elements, sums.into_iter().map(|(sum, count)| if count > 0.0 { sum.map(|v| v / count) } else { sum }).collect()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use fieldcraft_model::{BoundaryCondition, Distribution, Elastic, Load, Material, Section, SectionKind, Set, Step, Target, Tie};

    type Vec3 = [f64; 3];

    /// Two tied cubes of structured Tet10 cells: a cantilever 0.1 m long, 0.01 m square.
    struct Beam {
        /// Cells along each edge of each body, and whether the second body's diagonals are mirrored.
        divisions: [usize; 2],
        mirrored: bool,
        young: [f64; 2],
        poisson: [f64; 2],
        /// The orthonormal axes the beam is built on, and its root's centre.
        axes: [Vec3; 3],
        origin: Vec3,
        /// End traction `c0 + c1 y + c2 z` along the beam, in units of the outer fibre stress.
        traction: Vec3,
    }

    const LENGTH: f64 = 0.1;
    const DEPTH: f64 = 0.01;
    const PEAK: f64 = 2e7;
    const TILTED: [Vec3; 3] = [[1.0 / 3.0, 2.0 / 3.0, -2.0 / 3.0], [2.0 / 3.0, 1.0 / 3.0, 2.0 / 3.0], [2.0 / 3.0, -2.0 / 3.0, -1.0 / 3.0]];

    impl Beam {
        fn new(divisions: [usize; 2], mirrored: bool) -> Beam {
            Beam {
                divisions,
                mirrored,
                young: [200e9; 2],
                poisson: [0.0; 2],
                axes: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                origin: [0.0; 3],
                traction: [0.0, 0.0, 1.0],
            }
        }

        fn local(&self, p: Vec3) -> Vec3 {
            let r = fieldcraft_fem::mortar::sub(p, self.origin);
            self.axes.map(|a| fieldcraft_fem::mortar::dot(a, r))
        }

        fn global(&self, v: Vec3) -> Vec3 {
            std::array::from_fn(|i| (0..3).map(|k| self.axes[k][i] * v[k]).sum())
        }

        fn axial(&self, [_, y, z]: Vec3) -> f64 {
            PEAK * (self.traction[0] + (self.traction[1] * y + self.traction[2] * z) * 2.0 / DEPTH)
        }

        /// The exact displacement for the end traction when `ν/E` is the same in both bodies:
        /// uniform tension and Saint-Venant pure bending about y and z, joined at mid-length.
        fn exact(&self, p: Vec3) -> Vec3 {
            let [x, y, z] = self.local(p);
            let (near, far) = (x.min(LENGTH / 2.0), (x - LENGTH / 2.0).max(0.0));
            let [e0, e1] = self.young;
            let (stretch, slope) = (near / e0 + far / e1, near / e0 + far / e1);
            let sag = near * near / (2.0 * e0) + near * far / e0 + far * far / (2.0 * e1);
            let lateral = self.poisson[0] / e0;
            let [c0, cy, cz] = [self.traction[0] * PEAK, self.traction[1] * PEAK * 2.0 / DEPTH, self.traction[2] * PEAK * 2.0 / DEPTH];
            self.global([
                c0 * stretch + (cy * y + cz * z) * slope,
                -lateral * c0 * y - cy * (sag + lateral * (y * y - z * z) / 2.0) - cz * lateral * y * z,
                -lateral * c0 * z - cz * (sag + lateral * (z * z - y * y) / 2.0) - cy * lateral * y * z,
            ])
        }

        /// The model with side `main` of the joint as the tie's main face, and the end forces.
        fn model(&self, main: usize) -> (Model, QualityMesh, [Vec<ElementFace>; 2], BTreeMap<u32, f64>) {
            assert!((self.poisson[0] / self.young[0] - self.poisson[1] / self.young[1]).abs() < 1e-24);
            let mut model = Model::default();
            let mut joint = [Vec::new(), Vec::new()];
            let mut forces = BTreeMap::<u32, f64>::new();
            let mut root = Vec::new();
            for (side, &n) in self.divisions.iter().enumerate() {
                let cube = crate::build_tet10_cube_model(n).unwrap();
                let offset = model.nodes().len() as u32;
                let mirrored = self.mirrored && side == 1;
                for (&label, node) in cube.nodes() {
                    let [x, y, z] = node.xyz;
                    let y = if mirrored { 1.0 - y } else { y };
                    let p = self.global([LENGTH * (side as f64 + x) / 2.0, DEPTH * (y - 0.5), DEPTH * (z - 0.5)]);
                    model.set_node(offset + label, std::array::from_fn(|i| self.origin[i] + p[i])).unwrap();
                    if side == 0 && x == 0.0 {
                        root.push(offset + label);
                    }
                }
                let first = model.elements().len() as u32 + 1;
                for cell in cube.elements().values() {
                    let element = model.elements().len() as u32 + 1;
                    let mut own = cell.nodes.clone();
                    if mirrored {
                        own.swap(0, 1);
                        own.swap(5, 6);
                        own.swap(7, 8);
                    }
                    model.set_element(element, ElementKind::Tet10, own.iter().map(|id| offset + id).collect()).unwrap();
                    for (f, slots) in cell.kind.faces().iter().enumerate() {
                        let on = |x| slots.iter().all(|&i| cube.nodes()[&own[i]].xyz[0] == x);
                        if on(1.0 - side as f64) {
                            joint[side].push(ElementFace { element, face: (f + 1) as u8 });
                        } else if side == 1 && on(1.0) {
                            // N_i t integrated exactly on a straight Tri6 (barycentric moments).
                            let id = |i: usize| offset + own[slots[i]];
                            let t = |i| self.axial(self.local(model.nodes()[&id(i)].xyz));
                            let area = 0.5 * (DEPTH / n as f64).powi(2);
                            for i in 0..3 {
                                let (a, b, c) = (t(i), t((i + 1) % 3), t((i + 2) % 3));
                                *forces.entry(id(i)).or_default() += area * (2.0 * a - b - c) / 60.0;
                                *forces.entry(id(i + 3)).or_default() += area * (2.0 * a + 2.0 * b + c) / 15.0;
                            }
                        }
                    }
                }
                let (material, set) = (format!("Material{side}"), format!("Body{side}"));
                let elastic = Some(Elastic::Isotropic { young: self.young[side], poisson: self.poisson[side] });
                model.add_material(&material, Material { elastic, ..Material::default() }).unwrap();
                model.add_set(&set, Set { elements: (first..=model.elements().len() as u32).collect(), ..Set::default() }).unwrap();
                let kind = SectionKind::Solid {};
                model
                    .add_section(&set, Section { set: set.clone(), material, kind, formulation: Default::default(), reference_point: None })
                    .unwrap();
            }
            for (name, side) in [("Main", main), ("Secondary", 1 - main)] {
                assert_eq!(joint[side].len(), 2 * self.divisions[side].pow(2));
                model.add_set(name, Set { faces: joint[side].clone(), ..Set::default() }).unwrap();
            }
            model.add_tie("Bond", Tie { main: "Main".into(), secondary: "Secondary".into(), position_tolerance: None }).unwrap();
            model.add_step(Step::new("Load", Procedure::Static {}), None).unwrap();
            for id in root {
                let name = format!("Root{id}");
                let [x, y, z] = self.exact(model.nodes()[&id].xyz);
                model.add_set(&name, Set { nodes: vec![id], ..Set::default() }).unwrap();
                let values = [Some(x), Some(y), Some(z), None, None, None];
                model.add_boundary_condition(&name, BoundaryCondition::Displacement { target: Target::Set(name.clone()), values }).unwrap();
                model.set_boundary_condition_active("Load", &name, true).unwrap();
            }
            // Adjacent triangles can cancel exactly, and FieldCraft refuses a zero force.
            forces.retain(|_, f| f.abs() > 1e-14 * PEAK * DEPTH * DEPTH);
            for (&id, &f) in &forces {
                let name = format!("End{id}");
                model.add_set(&name, Set { nodes: vec![id], ..Set::default() }).unwrap();
                let vector = self.global([f, 0.0, 0.0]);
                model.add_load(&name, Load::Force { target: Target::Set(name.clone()), vector, distribution: Distribution::Total }).unwrap();
                model.set_load_active("Load", &name, true).unwrap();
            }
            let mesh = QualityMesh {
                points: model.nodes().values().map(|node| node.xyz).collect(),
                elements: model.elements().values().map(|cell| cell.nodes.iter().map(|n| n - 1).collect()).collect(),
                kind: ElementKind::Tet10,
                boundary: Vec::new(),
                report: Default::default(),
            };
            joint.swap(0, main);
            (model, mesh, joint, forces)
        }

        /// The largest relative errors of a result: displacement (of the tip travel), energy, and
        /// stress at the integration points and extrapolated to the joint's nodes (of the peak).
        fn errors(&self, model: &Model, res: &StaticResult, forces: &BTreeMap<u32, f64>) -> Errors {
            let exact: BTreeMap<u32, Vec3> = model.nodes().iter().map(|(&id, p)| (id, self.exact(p.xyz))).collect();
            let travel = exact.values().map(|u| crate::vec3_norm(*u)).fold(0.0, f64::max);
            let (mut u_err, mut work, mut exact_work) = (0.0_f64, 0.0, 0.0);
            let (mut net, mut moment, mut gross) = ([0.0; 3], [0.0; 3], 0.0);
            assert_eq!(res.nodes.len(), model.nodes().len());
            for ((id, u), r) in res.nodes.iter().zip(&res.displacement).zip(&res.reaction) {
                let at = fieldcraft_fem::mortar::sub(model.nodes()[id].xyz, self.origin);
                let d = fieldcraft_fem::mortar::sub(*u, exact[id]);
                assert!(d.iter().all(|v| v.is_finite()));
                u_err = u_err.max(crate::vec3_norm(d) / travel);
                let f = self.global([forces.get(id).copied().unwrap_or(0.0), 0.0, 0.0]);
                work += 0.5 * fieldcraft_fem::mortar::dot(f, *u);
                exact_work += 0.5 * fieldcraft_fem::mortar::dot(f, exact[id]);
                for v in [f, *r] {
                    let m = crate::vec3_cross(at, v);
                    for k in 0..3 {
                        net[k] += v[k];
                        moment[k] += m[k];
                    }
                    gross += crate::vec3_norm(v);
                }
            }
            // The stress in the beam's axes: σ_xx is the traction, everything else is zero.
            let miss = |s: [f64; 6], p: Vec3| {
                let t = [[s[0], s[3], s[4]], [s[3], s[1], s[5]], [s[4], s[5], s[2]]];
                let part = |a: Vec3, b: Vec3| (0..3).map(|i| (0..3).map(|j| a[i] * t[i][j] * b[j]).sum::<f64>()).sum::<f64>();
                let mut worst = 0.0_f64;
                for i in 0..3 {
                    for j in 0..3 {
                        let want = if i + j == 0 { self.axial(self.local(p)) } else { 0.0 };
                        let v = part(self.axes[i], self.axes[j]) - want;
                        assert!(v.is_finite());
                        worst = worst.max(v.abs() / PEAK);
                    }
                }
                worst
            };
            let (mut gauss, mut at_joint) = (0.0_f64, 0.0_f64);
            for es in &res.elements {
                assert_eq!((es.points.len(), es.nodal.len()), (4, 10));
                gauss = es.points.iter().map(|p| miss(p.stress, p.xyz)).fold(gauss, f64::max);
                for (id, &s) in model.elements()[&es.label].nodes.iter().zip(&es.nodal) {
                    let p = model.nodes()[id].xyz;
                    if (self.local(p)[0] - LENGTH / 2.0).abs() < 1e-12 {
                        at_joint = at_joint.max(miss(s, p));
                    }
                }
            }
            let balance = (crate::vec3_norm(net) / gross).max(crate::vec3_norm(moment) / (gross * DEPTH));
            Errors { u: u_err, energy: (work / exact_work - 1.0).abs(), gauss, joint: at_joint, balance }
        }
    }

    #[derive(Debug)]
    struct Errors {
        u: f64,
        energy: f64,
        gauss: f64,
        joint: f64,
        balance: f64,
    }

    fn weights_of(mesh: &QualityMesh, faces: &[Vec<ElementFace>; 2]) -> Weights {
        match joint(mesh, &faces[0], &faces[1], MAX_NODES) {
            Joint::Weights(w, _) => w,
            other => panic!("{other:?}"),
        }
    }

    /// `[dual, consistent]` errors of a beam with side `main` of the joint as the main one.
    fn compare(what: &str, beam: &Beam, main: usize) -> [Errors; 2] {
        let (model, mesh, faces, forces) = beam.model(main);
        let joints = Joints::from([("Bond".into(), weights_of(&mesh, &faces))]);
        let dual = fieldcraft_solver::solve_static(&model, Some("Load"), &Limits::default()).unwrap();
        let ours = solve(&model, "Load", &joints, &Limits::default()).unwrap();
        assert_eq!(ours.stats.dofs, dual.stats.dofs);
        assert_eq!(ours.stats.equations, dual.stats.equations);
        let errors = [dual, ours].map(|res| beam.errors(&model, &res, &forces));
        for (tie, e) in ["dual", "consistent"].iter().zip(&errors) {
            println!(
                "{what}, {:?} main {main}, {tie}: u={:.1e} U={:.1e} integration={:.1e} joint={:.1e} balance={:.1e}",
                beam.divisions, e.u, e.energy, e.gauss, e.joint, e.balance
            );
        }
        errors
    }

    fn assert_exact(e: &Errors) {
        assert!(e.u < 1e-8 && e.energy < 1e-8 && e.gauss < 1e-8 && e.joint < 1e-8 && e.balance < 1e-8, "{e:?}");
    }

    #[test]
    fn pure_bending_crosses_non_nested_ties_exactly_either_way() {
        // Non-nested divisions, and opposite diagonals on matching nodes.
        for (divisions, mirrored) in [([2, 3], false), ([3, 4], false), ([5, 7], false), ([2, 2], true), ([4, 4], true), ([2, 4], true)] {
            for main in 0..2 {
                let what = if mirrored { "opposite diagonals" } else { "same diagonals" };
                let [dual, ours] = compare(what, &Beam::new(divisions, mirrored), main);
                assert_exact(&ours);
                // What this formulation is for: the dual tie leaves a visible error here.
                assert!(dual.joint > 1e-3, "{dual:?}");
            }
        }
    }

    #[test]
    fn tension_and_bending_about_both_axes_cross_a_tilted_joint_of_unequal_materials() {
        let base = |traction| Beam { traction, ..Beam::new([3, 4], false) };
        let tilted = Beam { axes: TILTED, origin: [0.7, -0.3, 0.4], ..base([0.5, -0.6, 0.8]) };
        // The same ν/E on both sides: the same strain across the beam, so the exact solution has
        // no other stress at the joint.
        let two = |beam: Beam| Beam { young: [200e9, 50e9], poisson: [0.28, 0.07], ..beam };
        for (what, beam) in [
            ("uniform tension", base([1.0, 0.0, 0.0])),
            ("bending about z", base([0.0, 1.0, 0.0])),
            ("everything, tilted", tilted),
            ("two materials", two(base([0.0, 0.0, 1.0]))),
            ("two materials, everything, tilted", two(Beam { axes: TILTED, origin: [0.7, -0.3, 0.4], ..base([0.5, -0.6, 0.8]) })),
        ] {
            for main in 0..2 {
                assert_exact(&compare(what, &beam, main)[1]);
            }
        }
    }

    #[test]
    fn weights_reproduce_quadratic_displacements() {
        let beam = Beam { axes: TILTED, ..Beam::new([5, 4], true) };
        for main in 0..2 {
            let (_, mesh, faces, _) = beam.model(main);
            let at = |label: u32| beam.local(mesh.points[label as usize - 1]).map(|x| x / DEPTH);
            for field in [|_, _| 1.0, |y, _| y, |_, z| z, |y, _| y * y, |y, z| y * z, |_, z| z * z] as [fn(f64, f64) -> f64; 6] {
                let value = |label| field(at(label)[1], at(label)[2]);
                for (&s, terms) in &weights_of(&mesh, &faces) {
                    assert!((terms.iter().map(|&(m, w)| w * value(m)).sum::<f64>() - value(s)).abs() < 1e-11);
                }
            }
        }
    }

    #[test]
    fn only_non_nested_flat_fully_covered_joints_apply() {
        let (_, mesh, [main, secondary], _) = Beam::new([3, 4], false).model(0);
        let applies = |mesh: &QualityMesh, main: &[ElementFace], secondary: &[ElementFace]| match joint(mesh, main, secondary, MAX_NODES) {
            Joint::Weights(..) => true,
            Joint::NotApplicable => false,
            Joint::TooLarge(_) => panic!("too large"),
        };
        assert!(applies(&mesh, &main, &secondary) && applies(&mesh, &secondary, &main));
        // 81 nodes on the 4 × 4 side.
        assert!(matches!(joint(&mesh, &main, &secondary, 81), Joint::Weights(_, 81)));
        assert!(matches!(joint(&mesh, &main, &secondary, 80), Joint::TooLarge(81)));
        // Partial coverage of either side, a face listed twice, no faces.
        assert!(!applies(&mesh, &main[1..], &secondary) && !applies(&mesh, &main, &secondary[1..]));
        assert!(!applies(&mesh, &[&main[..], &main[..1]].concat(), &secondary));
        assert!(!applies(&mesh, &main, &[&secondary[..], &secondary[..1]].concat()));
        assert!(!applies(&mesh, &[], &secondary) && !applies(&mesh, &main, &[]) && !applies(&mesh, &[], &[]));
        // Faces the mesh does not have.
        assert!(!applies(&mesh, &main, &[&secondary[1..], &[ElementFace { element: u32::MAX, face: 9 }]].concat()));
        // A gap, a curved edge, a node that is not a number.
        let moved = |f: &dyn Fn(usize, Vec3) -> Vec3| {
            let points = mesh.points.iter().enumerate().map(|(i, &p)| f(i, p)).collect();
            QualityMesh { points, elements: mesh.elements.clone(), kind: mesh.kind, boundary: Vec::new(), report: Default::default() }
        };
        let first = mesh.elements[main[0].element as usize - 1].iter().map(|&n| n as usize).min().unwrap();
        let second_body = mesh.elements[secondary[0].element as usize - 1].iter().map(|&n| n as usize).min().unwrap();
        assert!(first < second_body);
        let offset = 7_usize.pow(3);
        assert!(!applies(&moved(&|i, [x, y, z]| [if i < offset { x } else { x + 1e-7 }, y, z]), &main, &secondary));
        let cell = &mesh.elements[main[0].element as usize - 1];
        let slots = ElementKind::Tet10.faces()[usize::from(main[0].face) - 1];
        let middle = cell[slots[3]] as usize;
        assert!(!applies(&moved(&|i, [x, y, z]| [x, if i == middle { y + 1e-5 } else { y }, z]), &main, &secondary));
        assert!(!applies(&moved(&|i, p| if i == middle { [f64::NAN; 3] } else { p }), &main, &secondary));
        // Nested and matching joints stay with FieldCraft's tie, which carries them exactly
        // with the finer side as secondary.
        for divisions in [[3, 3], [2, 4]] {
            let (_, mesh, [main, secondary], _) = Beam::new(divisions, false).model(0);
            assert!(!applies(&mesh, &main, &secondary));
        }
    }

    #[test]
    fn with_fieldcrafts_rows_the_solve_is_fieldcrafts() {
        let job = crate::tied::tied_cantilever_job();
        let prepared = crate::prepare_model(&job, &mut crate::no_progress()).unwrap();
        let (model, limits) = (&prepared.model, Limits::default());
        let theirs = fieldcraft_solver::solve_static(model, Some(crate::STATIC_STEP), &limits).unwrap();
        // The dual weights the worker keeps for heat accounts: FieldCraft's rows, which couple a
        // face's own nodes, solved for the secondary side.
        assert!(prepared.tie_mortar_weights.len() > 20);
        let dual = Joints::from([(prepared.tie_names[0].0.clone(), prepared.tie_mortar_weights.clone())]);
        for (what, joints) in [("no joint", Joints::new()), ("its rows", dual)] {
            let ours = solve(model, crate::STATIC_STEP, &joints, &limits).unwrap();
            assert_eq!((&ours.step, &ours.nodes, ours.stats.dofs), (&theirs.step, &theirs.nodes, theirs.stats.dofs));
            assert_eq!((ours.stats.equations, &ours.warnings), (theirs.stats.equations, &theirs.warnings));
            assert_eq!((ours.rotation.len(), ours.reaction_moment.len()), (theirs.rotation.len(), theirs.reaction_moment.len()));
            let far = |a: Vec<f64>, b: Vec<f64>| {
                assert_eq!(a.len(), b.len());
                let size = b.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
                a.iter().zip(&b).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max) / size
            };
            let flat = |v: &[Vec3]| v.iter().flatten().copied().collect::<Vec<f64>>();
            let points = |r: &StaticResult| r.elements.iter().flat_map(|e| e.points.iter().flat_map(|p| p.stress)).collect::<Vec<f64>>();
            let corners = |r: &StaticResult| r.elements.iter().flat_map(|e| e.nodal.iter().flatten().copied()).collect::<Vec<f64>>();
            let average = |r: &StaticResult| r.stress.iter().flatten().copied().collect::<Vec<f64>>();
            let energy = |r: &StaticResult| -> f64 {
                let point = |p: &fieldcraft_fem::element::PointStress| p.stress.iter().zip(p.strain).map(|(s, e)| s * e).sum::<f64>();
                r.elements.iter().flat_map(|e| &e.points).map(point).sum()
            };
            let differences = [
                far(flat(&ours.displacement), flat(&theirs.displacement)),
                far(flat(&ours.reaction), flat(&theirs.reaction)),
                far(points(&ours), points(&theirs)),
                far(corners(&ours), corners(&theirs)),
                far(average(&ours), average(&theirs)),
                far(ours.von_mises.clone(), theirs.von_mises.clone()),
                far(vec![energy(&ours)], vec![energy(&theirs)]),
                far(ours.applied_total.to_vec(), theirs.applied_total.to_vec()),
                far(ours.reaction_total.to_vec(), theirs.reaction_total.to_vec()),
            ];
            println!("{what}: {differences:?}");
            assert!(differences.iter().all(|d| *d < 1e-9), "{what}: {differences:?}");
        }
    }

    #[test]
    fn coupling_beyond_the_memory_limit_is_refused() {
        // Two free equations beside one main and one secondary node: rows 0–1 free, 2–4 main, 5–7 secondary.
        let roles = (0..2).map(Role::Free).chain((0..3).map(|c| Role::Main(0, c))).chain((0..3).map(|c| Role::Secondary(0, c))).collect();
        let bonds = Bonds { roles, rows: vec![vec![(0, 1.0)]], free: 2, main: 1 };
        // Diagonal, but for equation 1 coupled to the secondary node's x.
        let rows: [&[(usize, f64)]; 8] =
            [&[(0, 2.0)], &[(1, 2.0), (5, -1.0)], &[(2, 2.0)], &[(3, 2.0)], &[(4, 2.0)], &[(1, -1.0), (5, 2.0)], &[(6, 2.0)], &[(7, 2.0)]];
        let (mut ptr, mut idx, mut val) = (vec![0], Vec::new(), Vec::new());
        for row in rows {
            idx.extend(row.iter().map(|t| t.0));
            val.extend(row.iter().map(|t| t.1));
            ptr.push(idx.len());
        }
        let k = Csr { n: 8, ptr, idx, val };
        // Seven rows of K T three wide and a triangle of six, three entries for each.
        assert_eq!(bonds.coupling_entries(&k), 3 * (7 * 3 + 6));
        let columns = bonds.condense(&k, 81).unwrap();
        assert_eq!((columns.n, columns.ptr, columns.idx), (5, vec![0, 1, 2, 4, 5, 6], vec![0, 1, 1, 2, 3, 4]));
        assert_eq!(columns.val, [2.0, 2.0, -1.0, 4.0, 4.0, 4.0]);
        assert!(matches!(bonds.condense(&k, 80), Err(Error::Limit(_))));
    }

    #[test]
    fn a_joint_another_constraint_holds_is_refused() {
        let (model, mesh, faces, _) = Beam::new([2, 3], false).model(0);
        let mut weights = weights_of(&mesh, &faces);
        let held = model.nodes().iter().find(|(_, p)| p.xyz[0] == 0.0).map(|(&id, _)| id).unwrap();
        weights.values_mut().next().unwrap().push((held, 0.0));
        for (key, bad) in [("Bond", weights), ("Bond", Weights::from([(held, vec![(1, 1.0)])])), ("Bond", Weights::from([(u32::MAX, Vec::new())]))] {
            assert!(solve(&model, "Load", &Joints::from([(key.into(), bad)]), &Limits::default()).is_err());
        }
    }
}
