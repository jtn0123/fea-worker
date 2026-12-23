//! Standard mortar ties for flat joints whose meshes are not nested.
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
//! 84:173–197, 1999). On a covered flat patch of straight Tri6 faces W reproduces every
//! quadratic displacement. A quadratic traction t gives `f_s = D t`, hence
//! `Wᵀ f_s = Mᵀ t = ∫ N_m t dA`, the main side's own consistent forces. Uniform tension and pure
//! bending therefore cross the joint exactly whichever side is secondary, and whether or not the
//! main side reaches beyond the secondary one: only the overlap carries traction. The price is
//! that D⁻¹, and so W, is dense over the interface; the dual basis avoids that (B. I. Wohlmuth, *A
//! mortar finite element method using dual spaces for the Lagrange multiplier*, SIAM J. Numer.
//! Anal. 38(3):989–1012, 2000), but no dual basis supported on the faces around its node reproduces
//! higher polynomials (P. Oswald, B. I. Wohlmuth, *On polynomial reproduction of dual FE bases*,
//! 13th Int. Conf. on Domain Decomposition Methods, 85–96, 2002).
//!
//! **Supports.** Where a support holds a component of a secondary node, the joint must not hold it
//! again: that multiplier goes, and those of the nodes around it take over its share, extended
//! linearly, `ψ_f = N_f + Σ_p C_pf N_p` with C reproducing linear functions. The multipliers still
//! contain every linear traction, so uniform tension and bending stay exact, as they do for the
//! original method's multipliers of one degree less in the elements at an interface's ends
//! (Bernardi, Maday, Patera 1994). Then `u_f = G⁻¹ Eᵀ (M u_m − D_p u_p)` with `E = [1; C]`,
//! `G = Eᵀ D_f`, separately for each component. Supports of main nodes need nothing special.
//!
//! **Solution.** [`solve`] never forms W. The reduced stiffness `Tᵀ K T` is applied through
//! sparse K, M and D and the factor of D, and the equations are solved by conjugate gradients
//! preconditioned with the factor of the same model under FieldCraft's dual ties (M. R. Hestenes,
//! E. Stiefel, *Methods of conjugate gradients for solving linear systems*, J. Res. Natl. Bur.
//! Stand. 49(6):409–436, 1952). The two differ only next to the joint, so few iterations are
//! needed, and the memory is that of FieldCraft's own solve.
//!
//! FieldCraft's static step takes only its own tie rows, so [`solve`] repeats that step from its
//! public parts for the solid models these joints occur in: the same loads, supports, element
//! kernels, elimination, factorization and stress recovery.

use std::collections::{BTreeMap, BTreeSet};

use fieldcraft_fem::contact::{Aabb, Grid, bounds};
use fieldcraft_fem::element::{Extrapolation, extrapolation};
use fieldcraft_fem::mortar::{FaceSample, area_vector, dot, integrate_faces, sub};
use fieldcraft_fem::{DofKind, von_mises};
use fieldcraft_mesh::tet::QualityMesh;
use fieldcraft_model::{ElementFace, ElementKind, Model, Procedure, progress};
use fieldcraft_parallel as parallel;
use fieldcraft_solver::analysis::{ElementStress, Stats};
use fieldcraft_solver::cholesky::{Factor, FactorError, UpperColumns};
use fieldcraft_solver::constraints::{Budget, Reduction, Row, support_rows, symmetry_rows};
use fieldcraft_solver::ordering::fill_reducing_order;
use fieldcraft_solver::sparse::{Csr, ElementMatrix, NodeGraph, Scatter};
use fieldcraft_solver::system::{self, Mesh};
use fieldcraft_solver::{Error, Limits, Result, StaticResult};

use crate::assembly::{MortarFace, REFINEMENT_TOL, build_mortar_faces};

type Vec3 = [f64; 3];

/// Nodes of a Tri6 face.
const TRI6: usize = 6;
/// Distance of a joint's nodes from one plane, relative to a face's edge. It shifts the joint's
/// forces by as much, so moments balance to the same fraction.
const PLANE_TOL: f64 = 1e-8;
/// The part of every secondary face the main side must cover: all of it on matching outlines, a
/// little less where the two meshes follow a curved outline differently.
const MIN_FACE_COVERAGE: f64 = 0.8;
/// Most nodes of a joint a support may hold: their couplings are a dense matrix.
const MAX_HELD: usize = 2000;
/// Least determinant of the scatter of the points a multiplier is extended from.
const MIN_SPREAD: f64 = 1e-3;
/// Relative energy-norm error at which the iteration stops, and the most steps it may take.
/// Each costs about a thirtieth of the factorization.
const TOLERANCE: f64 = 1e-11;
const MAX_STEPS: usize = 200;
/// The steps after which [`ACCEPTED`] is enough: a stiff secondary side whose elements are larger
/// than those of a soft main side converges slowly.
const EASY_STEPS: usize = 60;
/// How often to begin again from the true residual.
const ROUNDS: usize = 3;
/// The error at which a solution is still taken after [`EASY_STEPS`], and when the iteration
/// converges but rounding in the model's own stiffness, as large as any direct solution of it
/// has, keeps the true residual from following (bodies of very unequal stiffness).
const ACCEPTED: f64 = 1e-6;
const ROUNDING: f64 = 1e-4;
/// Relative difference of values, and of positions by a joint's size, that rounding explains.
const SAME: f64 = 1e-9;
/// The other components of a support's direction, relative to the largest, below which it lies
/// along an axis of the model.
const ALONG_AXIS: f64 = 1e-9;

const NO_AREA: &str = "a bonded face has no area";
/// Why a joint whose equations the iteration does not solve is left to FieldCraft.
const UNSOLVED: &str = "its equations did not converge";
/// Why a joint whose equations exceed the study's limits is left to FieldCraft.
pub(crate) const TOO_LARGE: &str = "it needs more memory than the study allows";
const DISTORTED: &str = "a bonded face is too distorted";

fn unit(v: Vec3) -> Option<Vec3> {
    let n = dot(v, v).sqrt();
    (n > 0.0 && n.is_finite()).then(|| v.map(|x| x / n))
}

/// Sparse rows of (column, value).
type Rows = Vec<Vec<(usize, f64)>>;

/// A flat joint of two sets of Tri6 faces held by the standard mortar condition `D u_s = M u_m`.
#[derive(Debug)]
pub(crate) struct Joint {
    /// 1-based node labels of the main and secondary sides, ascending.
    pub main: Vec<u32>,
    pub secondary: Vec<u32>,
    /// `D` and `M` by secondary node.
    mass: Rows,
    mixed: Rows,
    /// The secondary nodes, and the normal of the faces around each.
    at: Vec<(Vec3, Vec3)>,
    /// Every secondary face lies in one main face: FieldCraft's tie is as exact.
    pub nested: bool,
}

/// `[L₂, L₃]` of a point of a Tri6 face from its shape functions there.
fn parent(n: &[f64]) -> [f64; 2] {
    let at = |i: usize| n.get(i).copied().unwrap_or(0.0);
    [at(1) + 0.5 * (at(3) + at(4)), at(2) + 0.5 * (at(4) + at(5))]
}

/// The Tri6 shape functions and their derivatives by L₂ and L₃.
fn tri6([r, s]: [f64; 2]) -> ([f64; TRI6], [[f64; 2]; TRI6]) {
    let t = 1.0 - r - s;
    let n = [t * (2.0 * t - 1.0), r * (2.0 * r - 1.0), s * (2.0 * s - 1.0), 4.0 * t * r, 4.0 * r * s, 4.0 * s * t];
    let d = [
        [1.0 - 4.0 * t, 1.0 - 4.0 * t],
        [4.0 * r - 1.0, 0.0],
        [0.0, 4.0 * s - 1.0],
        [4.0 * (t - r), -4.0 * r],
        [4.0 * s, 4.0 * r],
        [-4.0 * s, 4.0 * (t - s)],
    ];
    (n, d)
}

/// A flat Tri6 face in its plane's coordinates.
struct PlaneFace {
    x: [[f64; 2]; TRI6],
    straight: bool,
    /// The areas of its corner facets and its middle one.
    facets: [f64; 4],
}

impl PlaneFace {
    fn new(face: &MortarFace, on: &impl Fn(Vec3) -> [f64; 2]) -> Option<PlaneFace> {
        let p: [Vec3; TRI6] = face.xyz.as_slice().try_into().ok()?;
        let tol = REFINEMENT_TOL * face.max_edge;
        let straight = [(0, 1, 3), (1, 2, 4), (2, 0, 5)].into_iter().all(|(a, b, mid)| {
            let bend = sub(sub(p[mid], p[a]), sub(p[b], p[mid]));
            dot(bend, bend).sqrt() <= tol
        });
        let area = |a: usize, b: usize, c: usize| area_vector(&[p[a], p[b], p[c]]).map(|v| dot(v, v).sqrt());
        let facets = [area(0, 3, 5)?, area(3, 1, 4)?, area(5, 4, 2)?, area(3, 4, 5)?];
        Some(PlaneFace { x: p.map(on), straight, facets })
    }

    /// The point and the Jacobian `[∂x/∂L₂, ∂x/∂L₃]` at a parent point.
    fn map(&self, at: [f64; 2]) -> ([f64; 2], [[f64; 2]; 2]) {
        let (n, d) = tri6(at);
        let mut x = [0.0; 2];
        let mut j = [[0.0; 2]; 2];
        for ((p, n), d) in self.x.iter().zip(n).zip(d) {
            for k in 0..2 {
                x[k] += n * p[k];
                j[0][k] += d[0] * p[k];
                j[1][k] += d[1] * p[k];
            }
        }
        (x, j)
    }

    /// The parent point of plane point `x`, from the guess `at` (Newton's method; the face's
    /// shape functions extend a little beyond it).
    fn locate(&self, x: [f64; 2], mut at: [f64; 2]) -> [f64; 2] {
        for _ in 0..8 {
            let (p, j) = self.map(at);
            let det = j[0][0] * j[1][1] - j[0][1] * j[1][0];
            let e = [x[0] - p[0], x[1] - p[1]];
            let step = [(e[0] * j[1][1] - e[1] * j[1][0]) / det, (e[1] * j[0][0] - e[0] * j[0][1]) / det];
            at = [at[0] + step[0], at[1] + step[1]];
            if step[0].abs().max(step[1].abs()) <= 1e-15 {
                break;
            }
        }
        at
    }
}

fn first_six(n: &[f64]) -> [f64; TRI6] {
    std::array::from_fn(|i| n.get(i).copied().unwrap_or(0.0))
}

/// The weight and both faces' shape functions at an overlap's integration point. FieldCraft
/// integrates over the flat facets between a face's six nodes. Where an edge is curved, the point
/// of the secondary face itself replaces the facet's, with the area it stands for, and the main
/// face is evaluated there: both fields are then taken at one point, and linear ones match exactly.
fn sample(p: &FaceSample<f64>, secondary: &PlaneFace, main: &PlaneFace) -> (f64, [f64; TRI6], [f64; TRI6]) {
    if secondary.straight && main.straight {
        return (p.weight, first_six(&p.secondary), first_six(&p.main));
    }
    let at = parent(&p.secondary);
    let (x, j) = secondary.map(at);
    let corners = [1.0 - at[0] - at[1], at[0], at[1]];
    let facet = secondary.facets[corners.iter().position(|l| *l > 0.5).unwrap_or(3)];
    // A facet covers an eighth of the unit of parent coordinates.
    let weight = p.weight * (j[0][0] * j[1][1] - j[0][1] * j[1][0]).abs() / (8.0 * facet);
    (weight, first_six(&p.secondary), tri6(main.locate(x, parent(&p.main))).0)
}

/// The plane all faces lie in, as coordinates in it, or why they do not.
fn common_plane(main: &[MortarFace], secondary: &[MortarFace]) -> std::result::Result<impl Fn(Vec3) -> [f64; 2] + use<>, &'static str> {
    let first = main.first().ok_or(NO_AREA)?;
    let origin = first.xyz.first().copied().ok_or(NO_AREA)?;
    let normal = unit(first.area_vec).ok_or(NO_AREA)?;
    for (faces, sign) in [(main, 1.0), (secondary, -1.0)] {
        let mut seen = BTreeSet::new();
        for f in faces {
            let mut corners: Vec<u32> = f.nodes.iter().take(3).copied().collect();
            corners.sort_unstable();
            if !seen.insert(corners) {
                return Err("a face is selected twice");
            }
            if !(sign * dot(f.area_vec, normal) > 0.0 && f.xyz.iter().all(|&p| dot(sub(p, origin), normal).abs() <= PLANE_TOL * f.max_edge)) {
                return Err("the joint's faces are curved or do not lie in one plane");
            }
        }
    }
    let along = first.xyz.get(1).map(|&b| sub(b, origin)).and_then(unit).ok_or(NO_AREA)?;
    let across = crate::vec3_cross(normal, along);
    Ok(move |p: Vec3| {
        let r = sub(p, origin);
        [dot(r, along), dot(r, across)]
    })
}

/// The joint [`Joint::choose`] made, or why it is left to FieldCraft's own tie.
#[derive(Debug)]
pub(crate) enum Formulation {
    Standard(Joint),
    Dual(&'static str),
}

impl Joint {
    /// The joint of two sets of element faces. The main side may reach beyond the secondary one.
    pub(crate) fn choose(qmesh: &QualityMesh, main_faces: &[ElementFace], secondary_faces: &[ElementFace]) -> Formulation {
        if qmesh.kind != ElementKind::Tet10 {
            return Formulation::Dual("the mesh has linear elements");
        }
        let main = build_mortar_faces(qmesh, main_faces, None);
        let secondary = build_mortar_faces(qmesh, secondary_faces, None);
        if main.len() != main_faces.len() || secondary.len() != secondary_faces.len() || secondary.is_empty() {
            return Formulation::Dual(NO_AREA);
        }
        let on_main: BTreeSet<u32> = main.iter().flat_map(|f| f.nodes.iter().copied()).collect();
        if secondary.iter().flat_map(|f| &f.nodes).any(|n| on_main.contains(n)) {
            return Formulation::Dual("the joint's two sides share nodes");
        }
        let on = match common_plane(&main, &secondary) {
            Ok(on) => on,
            Err(why) => return Formulation::Dual(why),
        };
        let flat = |faces: &[MortarFace]| faces.iter().map(|f| PlaneFace::new(f, &on)).collect::<Option<Vec<_>>>();
        let (Some(main_flat), Some(secondary_flat)) = (flat(&main), flat(&secondary)) else { return Formulation::Dual(NO_AREA) };
        let straight = secondary_flat.iter().all(|f| f.straight);
        let at_point = |s: usize, m: usize, p: &FaceSample<f64>| Some(sample(p, secondary_flat.get(s)?, main_flat.get(m)?));
        match Joint::over(&main, &secondary, MIN_FACE_COVERAGE, at_point) {
            None => Formulation::Dual("one face does not lie wholly on the other"),
            Some(joint) if joint.reproduces_positions(qmesh) => Formulation::Standard(Joint { nested: joint.nested && straight, ..joint }),
            Some(_) => Formulation::Dual(DISTORTED),
        }
    }

    /// The joint of faces of any shape over the facets FieldCraft integrates on. On curved ones
    /// the two sides' points of a facet pair differ slightly, and so do rotations across it: a
    /// condition to compare a solution with, not to solve with.
    fn near(qmesh: &QualityMesh, main_faces: &[ElementFace], secondary_faces: &[ElementFace], tolerance: Option<f64>) -> Option<Joint> {
        let main = build_mortar_faces(qmesh, main_faces, tolerance);
        let secondary = build_mortar_faces(qmesh, secondary_faces, tolerance);
        Joint::over(&main, &secondary, 0.0, |s, m, p| {
            let (s, m) = (secondary.get(s)?, main.get(m)?);
            let facing = dot(s.area_vec, m.area_vec) < 0.0 && p.gap().abs() <= m.reach;
            facing.then(|| (p.weight, first_six(&p.secondary), first_six(&p.main)))
        })
    }

    /// The most exact condition there is for a joint: that of [`Joint::choose`], else
    /// [`Joint::near`]'s.
    pub(crate) fn best(qmesh: &QualityMesh, main_faces: &[ElementFace], secondary_faces: &[ElementFace], tolerance: Option<f64>) -> Option<Joint> {
        match Joint::choose(qmesh, main_faces, secondary_faces) {
            Formulation::Standard(joint) => Some(joint),
            Formulation::Dual(_) => Joint::near(qmesh, main_faces, secondary_faces, tolerance),
        }
    }

    /// The joint's matrices by `sample`: the weight and the shape functions of secondary and main
    /// face `.0` and `.1` at an integration point of their overlap. `None` when less than
    /// `coverage` of a secondary face is covered.
    fn over(
        main: &[MortarFace],
        secondary: &[MortarFace],
        coverage: f64,
        sample: impl Fn(usize, usize, &FaceSample<f64>) -> Option<(f64, [f64; TRI6], [f64; TRI6])>,
    ) -> Option<Joint> {
        let mut at: BTreeMap<u32, (Vec3, Vec3)> = BTreeMap::new();
        for f in secondary {
            for (&label, &p) in f.nodes.iter().zip(&f.xyz) {
                let (_, normal) = at.entry(label).or_insert((p, [0.0; 3]));
                normal.iter_mut().zip(f.area_vec).for_each(|(n, a)| *n += a);
            }
        }
        let secondary_index: BTreeMap<u32, usize> = at.keys().copied().zip(0..).collect();
        let boxes: Vec<Aabb> = main.iter().map(|f| bounds(&f.xyz, f.reach)).collect();
        let grid = Grid::new(&boxes, 4 * boxes.len() + 64);
        let mut candidates = Vec::new();
        let mut mass: Vec<BTreeMap<usize, f64>> = vec![BTreeMap::new(); at.len()];
        let mut mixed: Vec<BTreeMap<u32, f64>> = vec![BTreeMap::new(); at.len()];
        let mut nested = true;
        for (s, sf) in secondary.iter().enumerate() {
            let rows: Vec<usize> = sf.nodes.iter().filter_map(|n| secondary_index.get(n).copied()).collect();
            let mut own_area = 0.0;
            integrate_faces(&sf.xyz, &sf.xyz, |p| own_area += p.weight);
            let (mut total, mut parents) = (0.0, 0);
            grid.candidates_in(&bounds(&sf.xyz, 0.0), &mut candidates);
            for &m in &candidates {
                let Some(mf) = main.get(m as usize) else { continue };
                let mut own = [[0.0; TRI6]; TRI6];
                let mut cross = [[0.0; TRI6]; TRI6];
                let mut area = 0.0;
                integrate_faces(&sf.xyz, &mf.xyz, |p| {
                    let Some((weight, n_s, n_m)) = sample(s, m as usize, p) else { return };
                    area += p.weight;
                    for ((own, cross), a) in own.iter_mut().zip(&mut cross).zip(n_s) {
                        for (x, b) in own.iter_mut().zip(n_s) {
                            *x += weight * a * b;
                        }
                        for (x, j) in cross.iter_mut().zip(n_m) {
                            *x += weight * a * j;
                        }
                    }
                });
                if area <= 0.0 {
                    continue;
                }
                total += area;
                parents += usize::from(area > REFINEMENT_TOL * own_area);
                for ((&a, own), cross) in rows.iter().zip(&own).zip(&cross) {
                    if let Some(row) = mass.get_mut(a) {
                        for (&b, v) in rows.iter().zip(own) {
                            *row.entry(b).or_insert(0.0) += v;
                        }
                    }
                    if let Some(row) = mixed.get_mut(a) {
                        for (&label, v) in mf.nodes.iter().zip(cross) {
                            *row.entry(label).or_insert(0.0) += v;
                        }
                    }
                }
            }
            if total / own_area < coverage || !total.is_finite() {
                return None;
            }
            nested &= parents == 1 && total >= (1.0 - REFINEMENT_TOL) * own_area;
        }
        let main: Vec<u32> = mixed.iter().flat_map(|row| row.keys().copied()).collect::<BTreeSet<_>>().into_iter().collect();
        let main_index: BTreeMap<u32, usize> = main.iter().copied().zip(0..).collect();
        let mixed = mixed.into_iter().map(|row| row.into_iter().filter_map(|(label, v)| Some((*main_index.get(&label)?, v))).collect()).collect();
        let (secondary, at) = at.into_iter().unzip();
        Some(Joint { main, secondary, mass: mass.into_iter().map(|row| row.into_iter().collect()).collect(), mixed, at, nested })
    }

    /// The largest distance of a secondary node from the first.
    fn size(&self) -> f64 {
        self.at.iter().flat_map(|a| self.at.first().map(|b| sub(a.0, b.0))).map(|r| dot(r, r).sqrt()).fold(0.0, f64::max)
    }

    /// Whether the nodes of both sides satisfy the condition at their own places, so that rigid
    /// motions and uniform strains cross: `D x_s = M x_m`, by D's diagonal.
    fn reproduces_positions(&self, qmesh: &QualityMesh) -> bool {
        let point = |label: &u32| (*label as usize).checked_sub(1).and_then(|i| qmesh.points.get(i)).copied();
        let Some(origin) = self.main.first().and_then(point) else { return false };
        let relative = |labels: &[u32], k: usize| -> Option<Vec<f64>> {
            labels.iter().map(|l| point(l).and_then(|p| if k < 3 { sub(p, origin).get(k).copied() } else { Some(1.0) })).collect()
        };
        (0..4).all(|k| {
            let (Some(x_m), Some(x_s)) = (relative(&self.main, k), relative(&self.secondary, k)) else { return false };
            let tolerance = SAME * if k == 3 { 1.0 } else { self.size() };
            let off = times(&self.mass, &x_s).into_iter().zip(times(&self.mixed, &x_m)).map(|(a, b)| (a - b).abs());
            off.zip(&self.mass).enumerate().all(|(a, (off, row))| {
                let own = row.iter().find(|t| t.0 == a).map_or(0.0, |t| t.1);
                off <= tolerance * own
            })
        })
    }
}

impl Joint {
    /// The weights over nodes near secondary node `h` that a condition keeps (those `kept`
    /// numbers) which give every linear function its value there, of least squares; `None` when
    /// too few are kept.
    fn extend(&self, h: usize, kept: &[Option<usize>]) -> Option<Vec<(usize, f64)>> {
        let (centre, normal) = *self.at.get(h)?;
        let normal = unit(normal)?;
        // The model's axis furthest from the normal, laid into the plane, and the direction across.
        let least = (0..3).min_by(|&i, &j| normal[i].abs().total_cmp(&normal[j].abs()))?;
        let along = unit(std::array::from_fn(|i| f64::from(u8::from(i == least)) - normal[least] * normal[i]))?;
        let across = crate::vec3_cross(normal, along);
        let mut near = BTreeSet::from([h]);
        let mut ring = vec![h];
        while !ring.is_empty() {
            // The next nodes over: those sharing a face with the last ones.
            let next: BTreeSet<usize> = ring.iter().filter_map(|&a| self.mass.get(a)).flatten().map(|t| t.0).filter(|b| !near.contains(b)).collect();
            near.extend(&next);
            ring = next.into_iter().collect();
            let points: Vec<(usize, [f64; 2])> = near
                .iter()
                .filter_map(|&a| Some((kept.get(a).copied().flatten()?, sub(self.at.get(a)?.0, centre))))
                .map(|(f, r)| (f, [dot(r, along), dot(r, across)]))
                .collect();
            let size = points.iter().flat_map(|(_, p)| p).fold(0.0_f64, |m, x| m.max(x.abs()));
            // With rows p = [1, y, z]: weights P (PᵀP)⁻¹ [1, 0, 0].
            let rows: Vec<[f64; 3]> = points.iter().map(|(_, p)| [1.0, p[0] / size, p[1] / size]).collect();
            let count = rows.len() as f64;
            let gram: [[f64; 3]; 3] = std::array::from_fn(|i| std::array::from_fn(|j| rows.iter().map(|r| r[i] * r[j]).sum::<f64>() / count));
            // Points on or near one line extend across it badly: take more.
            if let Some((inverse, det)) = fieldcraft_fem::dense::inverse3(&gram)
                && det > MIN_SPREAD
            {
                return Some(points.iter().zip(rows).map(|((f, _), r)| (*f, (0..3).map(|i| r[i] * inverse[i][0]).sum::<f64>() / count)).collect());
            }
        }
        None
    }
}

/// The inverse of a dense matrix by its rows (Gauss and Jordan's elimination, partial pivoting).
fn inverse(mut a: Vec<Vec<f64>>) -> Option<Vec<Vec<f64>>> {
    let n = a.len();
    for (i, row) in a.iter_mut().enumerate() {
        row.extend((0..n).map(|j| f64::from(u8::from(i == j))));
    }
    for i in 0..n {
        let pivot = (i..n).max_by(|&p, &q| {
            a.get(p)
                .and_then(|r| r.get(i))
                .map(|x| x.abs())
                .unwrap_or(0.0)
                .total_cmp(&a.get(q).and_then(|r| r.get(i)).map(|x| x.abs()).unwrap_or(0.0))
        })?;
        a.swap(i, pivot);
        let scale = *a.get(i)?.get(i)?;
        if !(scale.abs() > 0.0 && scale.is_finite()) {
            return None;
        }
        let row: Vec<f64> = a.get(i)?.iter().map(|x| x / scale).collect();
        for (k, other) in a.iter_mut().enumerate() {
            if k == i {
                other.clone_from(&row);
            } else if let Some(&x) = other.get(i).filter(|x| **x != 0.0) {
                other.iter_mut().zip(&row).for_each(|(y, r)| *y -= x * r);
            }
        }
    }
    Some(a.into_iter().map(|mut row| row.split_off(n)).collect())
}

/// `y = A x` and `y += Aᵀ x` by A's rows.
fn times(rows: &Rows, x: &[f64]) -> Vec<f64> {
    rows.iter().map(|row| row.iter().map(|(j, v)| v * x.get(*j).copied().unwrap_or(0.0)).sum()).collect()
}

fn add_transposed(rows: &Rows, x: &[f64], y: &mut [f64], sign: f64) {
    for (row, x) in rows.iter().zip(x) {
        for (j, v) in row {
            if let Some(y) = y.get_mut(*j) {
                *y += sign * v * x;
            }
        }
    }
}

/// A joint's condition on one displacement component whose secondary nodes `held` a support holds.
struct Condition<'a> {
    joint: &'a Joint,
    /// The other secondary nodes, which follow the main ones, in the order that keeps `factor`
    /// sparse: D's is a surface's graph, but the mesher numbers its nodes with the volume's.
    free: Vec<usize>,
    held: Vec<usize>,
    /// By held node: the free ones (numbered in `free`) its multiplier goes to, C.
    extension: Rows,
    /// The factor of D over the free nodes.
    factor: Factor,
    /// `(1 + D_hf D_ff⁻¹ Cᵀ)⁻¹`, dense by rows: `G = D_ff + Cᵀ D_hf` differs from the symmetric
    /// D_ff by as many ranks as nodes are held (Sherman, Morrison and Woodbury's identity).
    correction: Rows,
}

impl<'a> Condition<'a> {
    /// The condition, or why it cannot be had; no factor beyond the study's limits.
    fn new(joint: &'a Joint, held: &[usize], limits: &Limits) -> Result<std::result::Result<Condition<'a>, &'static str>> {
        if held.len() > MAX_HELD {
            return Ok(Err("a support holds too many of the joint's nodes"));
        }
        let is_held: BTreeSet<usize> = held.iter().copied().collect();
        let mut free: Vec<usize> = (0..joint.secondary.len()).filter(|a| !is_held.contains(a)).collect();
        let numbers = |free: &[usize]| {
            let mut number: Vec<Option<usize>> = vec![None; joint.secondary.len()];
            for (i, &a) in free.iter().enumerate() {
                number.iter_mut().skip(a).take(1).for_each(|n| *n = Some(i));
            }
            number
        };
        let number = numbers(&free);
        let known = |b: &usize| number.get(*b).copied().flatten();
        let places: Vec<Vec3> = free.iter().filter_map(|&a| joint.at.get(a)).map(|a| a.0).collect();
        let neighbours: Vec<Vec<usize>> = free
            .iter()
            .filter_map(|&a| Some((a, joint.mass.get(a)?)))
            .map(|(a, row)| row.iter().filter(|t| t.0 != a).filter_map(|t| known(&t.0)).collect())
            .collect();
        free = fill_reducing_order(&places, &neighbours).into_iter().filter_map(|i| free.get(i).copied()).collect();
        let number = numbers(&free);
        let mut d = Csr { n: free.len(), ptr: vec![0], idx: Vec::new(), val: Vec::new() };
        for row in free.iter().filter_map(|&a| joint.mass.get(a)) {
            let mut row: Vec<(usize, f64)> = row.iter().filter_map(|(b, v)| Some((number.get(*b).copied().flatten()?, *v))).collect();
            row.sort_unstable_by_key(|t| t.0);
            d.idx.extend(row.iter().map(|t| t.0));
            d.val.extend(row.iter().map(|t| t.1));
            d.ptr.push(d.idx.len());
        }
        let Some(extension) = held.iter().map(|&h| joint.extend(h, &number)).collect::<Option<Rows>>() else {
            return Ok(Err("a support holds nearly all of the joint's nodes"));
        };
        let factor = match Factor::new(&UpperColumns::from_symmetric(&d), limits.max_factor_entries) {
            Ok(factor) => factor,
            Err(FactorError::TooLarge { .. } | FactorError::OutOfMemory { .. }) => return Ok(Err(TOO_LARGE)),
            Err(FactorError::NotPositiveDefinite { .. } | FactorError::Singular { .. }) => return Ok(Err(DISTORTED)),
            Err(e) => return Err(factor_error(&e)),
        };
        let mut condition = Condition { joint, free, held: held.to_vec(), extension, factor, correction: Vec::new() };
        // Column by column: 1 + D_hf D_ff⁻¹ Cᵀ.
        let mut dense = vec![vec![0.0; held.len()]; held.len()];
        for (column, row) in condition.extension.iter().enumerate() {
            let mut x = vec![0.0; condition.free.len()];
            for (f, c) in row {
                x.iter_mut().skip(*f).take(1).for_each(|x| *x += c);
            }
            condition.factor.solve(&mut x)?;
            for ((r, v), row) in condition.held_rows(&x).into_iter().enumerate().zip(&mut dense) {
                row.iter_mut().skip(column).take(1).for_each(|x| *x = v + f64::from(u8::from(r == column)));
            }
        }
        let Some(correction) = inverse(dense) else { return Ok(Err(DISTORTED)) };
        condition.correction = correction.into_iter().map(|row| row.into_iter().enumerate().collect()).collect();
        Ok(Ok(condition))
    }

    /// The values it holds, as a factor's entries count.
    fn entries(&self) -> usize {
        self.factor.entries() + 2 * self.held.len() * self.held.len()
    }

    /// `D_hf x`.
    fn held_rows(&self, x: &[f64]) -> Vec<f64> {
        let mut full = vec![0.0; self.joint.secondary.len()];
        self.spread(x, &mut full);
        self.held
            .iter()
            .filter_map(|&h| self.joint.mass.get(h))
            .map(|row| row.iter().map(|(b, v)| v * full.get(*b).copied().unwrap_or(0.0)).sum())
            .collect()
    }

    /// Free values to all secondary nodes.
    fn spread(&self, x: &[f64], full: &mut [f64]) {
        for (&a, x) in self.free.iter().zip(x) {
            if let Some(y) = full.get_mut(a) {
                *y = *x;
            }
        }
    }

    fn pick(&self, full: &[f64], of: &[usize]) -> Vec<f64> {
        of.iter().map(|&a| full.get(a).copied().unwrap_or(0.0)).collect()
    }

    /// The free secondary nodes' values from the main nodes' `u_m` and the held ones in `u_s`.
    fn follow(&self, u_m: &[f64], u_s: &mut [f64]) -> Result<()> {
        let mut r = times(&self.joint.mixed, u_m);
        for &h in &self.held {
            let u = u_s.get(h).copied().unwrap_or(0.0);
            for (a, v) in self.joint.mass.get(h).into_iter().flatten() {
                if let Some(r) = r.get_mut(*a) {
                    *r -= v * u;
                }
            }
        }
        // G x = E^T r.
        let mut x = self.pick(&r, &self.free);
        add_transposed(&self.extension, &self.pick(&r, &self.held), &mut x, 1.0);
        self.factor.solve(&mut x)?;
        if !self.held.is_empty() {
            let part = times(&self.correction, &self.held_rows(&x));
            let mut y = vec![0.0; x.len()];
            add_transposed(&self.extension, &part, &mut y, 1.0);
            self.factor.solve(&mut y)?;
            x.iter_mut().zip(y).for_each(|(x, y)| *x -= y);
        }
        self.spread(&x, u_s);
        Ok(())
    }

    /// The transpose: takes the free secondary nodes' forces out of `f_s` and gives them to the
    /// main nodes and the held ones.
    fn pass_on(&self, f_s: &mut [f64], f_m: &mut [f64]) -> Result<()> {
        // G^T y = f.
        let mut y = self.pick(f_s, &self.free);
        self.factor.solve(&mut y)?;
        if !self.held.is_empty() {
            let mut part = vec![0.0; self.held.len()];
            add_transposed(&self.correction, &times(&self.extension, &y), &mut part, 1.0);
            let mut full = vec![0.0; f_s.len()];
            self.add_mass(&self.held, &part, &mut full, 1.0);
            let mut z = self.pick(&full, &self.free);
            self.factor.solve(&mut z)?;
            y.iter_mut().zip(z).for_each(|(y, z)| *y -= z);
        }
        // The multiplier over all the joint's nodes, E y.
        let mut multiplier = vec![0.0; f_s.len()];
        self.spread(&y, &mut multiplier);
        for (&h, v) in self.held.iter().zip(times(&self.extension, &y)) {
            if let Some(x) = multiplier.get_mut(h) {
                *x = v;
            }
        }
        self.free.iter().for_each(|&a| {
            if let Some(f) = f_s.get_mut(a) {
                *f = 0.0;
            }
        });
        for &h in &self.held {
            let force: f64 = self.joint.mass.get(h).into_iter().flatten().map(|(b, v)| v * multiplier.get(*b).copied().unwrap_or(0.0)).sum();
            if let Some(f) = f_s.get_mut(h) {
                *f -= force;
            }
        }
        add_transposed(&self.joint.mixed, &multiplier, f_m, 1.0);
        Ok(())
    }

    /// `y += D[:, of] x`.
    fn add_mass(&self, of: &[usize], x: &[f64], y: &mut [f64], sign: f64) {
        for (&a, x) in of.iter().zip(x) {
            for (b, v) in self.joint.mass.get(a).into_iter().flatten() {
                if let Some(y) = y.get_mut(*b) {
                    *y += sign * v * x;
                }
            }
        }
    }
}

/// The displacement of the tied model: FieldCraft's own reduction with the joints' secondary
/// nodes put where the standard condition has them.
pub(crate) struct Motion<'a> {
    pub reduction: &'a Reduction,
    pub stiffness: &'a Csr,
    pub joints: Vec<Tied<'a>>,
}

/// A joint among the degrees of freedom: by component, those of its main and secondary nodes and
/// which of `conditions` they obey.
pub(crate) struct Tied<'a> {
    pub main: [Vec<usize>; 3],
    pub secondary: [Vec<usize>; 3],
    conditions: Vec<Condition<'a>>,
    of: [usize; 3],
}

impl<'a> Tied<'a> {
    /// `held` says which degrees of freedom supports hold.
    pub(crate) fn new(joint: &'a Joint, mesh: &Mesh, held: &[bool], limits: &Limits) -> Result<std::result::Result<Tied<'a>, &'static str>> {
        let dofs = |labels: &[u32], kind: DofKind| -> Result<Vec<usize>> {
            labels
                .iter()
                .map(|&l| mesh.node(l).ok_or_else(|| internal("a tied node the mesh does not have")).and_then(|n| mesh.dof(n, kind)))
                .collect()
        };
        let mut out = Tied { main: Default::default(), secondary: Default::default(), conditions: Vec::new(), of: [0; 3] };
        for (c, kind) in [DofKind::Ux, DofKind::Uy, DofKind::Uz].into_iter().enumerate() {
            let own = dofs(&joint.secondary, kind)?;
            let held: Vec<usize> = own.iter().enumerate().filter(|(_, d)| held.get(**d).copied().unwrap_or(false)).map(|(a, _)| a).collect();
            let of = match out.conditions.iter().position(|x| x.held == held) {
                Some(known) => known,
                None => match Condition::new(joint, &held, limits)? {
                    Ok(condition) => {
                        out.conditions.push(condition);
                        out.conditions.len() - 1
                    }
                    Err(why) => return Ok(Err(why)),
                },
            };
            let (Some(main), Some(secondary), Some(slot)) = (out.main.get_mut(c), out.secondary.get_mut(c), out.of.get_mut(c)) else { continue };
            (*main, *secondary, *slot) = (dofs(&joint.main, kind)?, own, of);
        }
        Ok(Ok(out))
    }

    /// Whether supports hold a main and a secondary node at one place at different values.
    fn torn(&self, joint: &Joint, mesh: &Mesh, at: impl Fn(usize) -> Option<f64>) -> bool {
        let place = |label: u32| mesh.node(label).and_then(|n| mesh.xyz.get(n)).copied();
        self.components().any(|(main, secondary, condition)| {
            condition.held.iter().any(|&h| {
                let (Some(v), Some(p)) = (secondary.get(h).and_then(|d| at(*d)), joint.secondary.get(h).and_then(|l| place(*l))) else {
                    return false;
                };
                main.iter().zip(&joint.main).any(|(d, l)| {
                    at(*d).is_some_and(|w| (v - w).abs() > SAME * v.abs().max(w.abs()))
                        && place(*l).is_some_and(|q| dot(sub(p, q), sub(p, q)).sqrt() <= SAME * joint.size())
                })
            })
        })
    }

    /// By component: the main and the secondary degrees of freedom, and their condition.
    fn components(&self) -> impl Iterator<Item = (&[usize], &[usize], &Condition<'a>)> {
        self.main.iter().zip(&self.secondary).zip(&self.of).filter_map(|((m, s), c)| Some((m.as_slice(), s.as_slice(), self.conditions.get(*c)?)))
    }
}

fn gather(x: &[f64], dofs: &[usize]) -> Vec<f64> {
    dofs.iter().map(|&d| x.get(d).copied().unwrap_or(0.0)).collect()
}

fn scatter(x: &mut [f64], dofs: &[usize], values: &[f64]) {
    for (&d, v) in dofs.iter().zip(values) {
        if let Some(x) = x.get_mut(d) {
            *x = *v;
        }
    }
}

impl Motion<'_> {
    /// Every degree of freedom from the free equations' values.
    fn expand(&self, q: &[f64], with_values: bool) -> Result<Vec<f64>> {
        self.follow(self.reduction.expand(q, with_values))
    }

    /// `u` with the joints' free secondary nodes put where their condition has them.
    pub(crate) fn follow(&self, mut u: Vec<f64>) -> Result<Vec<f64>> {
        for (main, secondary, condition) in self.joints.iter().flat_map(Tied::components) {
            let mut u_s = gather(&u, secondary);
            condition.follow(&gather(&u, main), &mut u_s)?;
            scatter(&mut u, secondary, &u_s);
        }
        Ok(u)
    }

    /// The transpose of the joints' part of [`Motion::expand`]: forces as FieldCraft's reduction
    /// then takes them.
    fn pass_on(&self, g: &mut [f64]) -> Result<()> {
        for (main, secondary, condition) in self.joints.iter().rev().flat_map(Tied::components) {
            let (mut f_m, mut f_s) = (gather(g, main), gather(g, secondary));
            condition.pass_on(&mut f_s, &mut f_m)?;
            scatter(g, secondary, &f_s);
            scatter(g, main, &f_m);
        }
        Ok(())
    }

    /// The out-of-balance forces `f − K u` on the free equations.
    fn residual(&self, f: &[f64], u: &[f64]) -> Result<Vec<f64>> {
        let mut g = self.product(u);
        g.iter_mut().zip(f).for_each(|(g, f)| *g = f - *g);
        self.pass_on(&mut g)?;
        Ok(self.reduction.restrict(&g))
    }

    fn product(&self, u: &[f64]) -> Vec<f64> {
        parallel::map_grained(self.stiffness.n, GRAIN * GRAIN, |r| {
            let (columns, values) = self.stiffness.row(r);
            columns.iter().zip(values).map(|(c, v)| v * u.get(*c).copied().unwrap_or(0.0)).sum()
        })
    }

    /// The displacement under the forces `f`, `base` plus what the free equations add: by
    /// conjugate gradients preconditioned with `factor`, of the same model under FieldCraft's
    /// ties, to `tolerance` in the norm of the strain energy, its own or if larger half `energy`.
    pub(crate) fn solve(&self, f: &[f64], base: &[f64], factor: &Factor, tolerance: f64, energy: f64) -> Result<Vec<f64>> {
        let displacement = |q: &[f64]| -> Result<Vec<f64>> { Ok(self.expand(q, false)?.iter().zip(base).map(|(u, b)| u + b).collect()) };
        let zero = vec![0.0; f.len()];
        let mut q = self.residual(f, base)?;
        factor.solve(&mut q)?;
        let mut u = displacement(&q)?;
        // Twice the strain energy, the measure of the error's.
        let energy = energy.max(dot_all(&u, &self.product(&u)));
        let mut left = MAX_STEPS;
        // Rounding makes the residual the iteration carries drift from the true one: begin again
        // from the true one until it is small itself.
        for round in 0.. {
            let mut r = self.residual(f, &u)?;
            let mut z = r.clone();
            factor.solve(&mut z)?;
            let mut size = dot_all(&r, &z);
            let goal = tolerance * tolerance * energy;
            let slowly = tolerance.max(ACCEPTED) * tolerance.max(ACCEPTED) * energy;
            if size <= if MAX_STEPS - left < EASY_STEPS { goal } else { slowly } {
                return Ok(u);
            }
            if round == ROUNDS || left == 0 {
                let error = (size / energy).sqrt();
                if left > 0 && error <= ROUNDING {
                    return Ok(u);
                }
                return Err(Error::Singular(format!("the bonded joints' equations did not converge (relative error {error:.1e})")));
            }
            let mut p = z.clone();
            let mut dq = vec![0.0; q.len()];
            while size > goal && left > 0 && (MAX_STEPS - left < EASY_STEPS || size > slowly) {
                left -= 1;
                progress::check()?;
                let r_p = self.residual(&zero, &self.expand(&p, false)?)?;
                let curvature = -dot_all(&p, &r_p);
                if !(curvature > 0.0 && curvature.is_finite()) {
                    return Err(Error::Singular("the bonded joints' equations are not positive definite".into()));
                }
                let step = size / curvature;
                dq.iter_mut().zip(&p).for_each(|(q, p)| *q += step * p);
                r.iter_mut().zip(&r_p).for_each(|(r, a)| *r += step * a);
                z.clone_from(&r);
                factor.solve(&mut z)?;
                let next = dot_all(&r, &z);
                let turn = next / size;
                size = next;
                p.iter_mut().zip(&z).for_each(|(p, z)| *p = z + turn * *p);
            }
            q.iter_mut().zip(&dq).for_each(|(q, d)| *q += d);
            u = displacement(&q)?;
        }
        Err(internal("the iteration's rounds"))
    }
}

fn dot_all(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn internal(what: &str) -> Error {
    Error::Internal(what.into())
}

/// The joints of a model that may take the standard condition, by FieldCraft tie name.
pub(crate) type Joints = BTreeMap<String, Joint>;

/// The joints left to FieldCraft's ties, and why.
pub(crate) type Left = BTreeMap<String, &'static str>;

/// The joints in an order in which none moves a node after another has followed it: a joint's
/// secondary nodes may be another's main nodes, but not its secondary ones, nor the main nodes
/// of a tie left to FieldCraft (whose rows would follow the wrong motion). Those that cannot be
/// placed go to `left`.
fn arrange<'a>(model: &Model, resolved: &fieldcraft_model::Resolved, joints: &'a Joints, left: &mut Left) -> Vec<(&'a str, &'a Joint)> {
    const SHARED: &str = "the joint shares nodes with another bonded joint";
    let nodes = |set: &str| -> BTreeSet<u32> {
        resolved.sets.get(set).map(|s| s.faces.iter().filter_map(|f| model.face_nodes(*f)).flatten().collect()).unwrap_or_default()
    };
    let ties: BTreeMap<&str, [BTreeSet<u32>; 2]> =
        model.ties().iter().map(|(name, t)| (name.as_str(), [nodes(&t.main), nodes(&t.secondary)])).collect();
    loop {
        let standard: Vec<(&str, &Joint)> = joints.iter().filter(|(name, _)| !left.contains_key(*name)).map(|(n, j)| (n.as_str(), j)).collect();
        let is_standard = |name: &str| standard.iter().any(|(n, _)| *n == name);
        let clash = standard.iter().find(|(name, joint)| {
            ties.iter().any(|(other, [main, secondary])| {
                other != name && joint.secondary.iter().any(|n| secondary.contains(n) || (!is_standard(other) && main.contains(n)))
            })
        });
        if let Some((name, _)) = clash {
            left.insert((*name).to_owned(), SHARED);
            continue;
        }
        // First those whose main nodes no remaining joint moves.
        let mut waiting = standard;
        let mut order = Vec::with_capacity(waiting.len());
        while let Some(next) = waiting.iter().position(|(name, joint)| {
            waiting.iter().all(|(other, moved)| other == name || joint.main.iter().all(|n| moved.secondary.binary_search(n).is_err()))
        }) {
            order.push(waiting.remove(next));
        }
        match waiting.first() {
            None => return order,
            Some((name, _)) => left.insert((*name).to_owned(), SHARED),
        };
    }
}

/// The linear static step `step` of a model of solid elements, with the ties named in `joints`
/// held by the standard condition where supports and other ties let it, and every other tie by
/// FieldCraft's rows; and which of `joints` were left to those, for one reason or because the
/// equations did not converge. The same as
/// [`fieldcraft_solver::solve_static`] when `joints` is empty; a model with anything but solid
/// elements, or with temperatures, is refused.
pub(crate) fn solve(model: &Model, step: &str, joints: &Joints, limits: &Limits) -> Result<(StaticResult, Left)> {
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

    // Supports first, as the elimination takes them, then the ties.
    let mut rows = symmetry_rows(model, &resolved, &mesh, step, |_| true)?;
    rows.extend(support_rows(model, &resolved, &mesh, step, true, &mut warnings)?);
    let (mut left, tied) = place(model, &resolved, &mesh, step, joints, &rows, limits)?;
    // Where a support holds a joint's secondary node, the joint does not hold it again. The
    // other rows of the joint serve the preconditioner; the joint's motion replaces theirs.
    let mut held = vec![false; mesh.dofs()];
    for (_, secondary, condition) in tied.iter().flat_map(Tied::components) {
        for d in condition.held.iter().filter_map(|&h| secondary.get(h)) {
            if let Some(x) = held.get_mut(*d) {
                *x = true;
            }
        }
    }
    let ties = fieldcraft_solver::tie::rows(model, &resolved, &mesh, &mut warnings)?;
    rows.extend(ties.into_iter().filter(|r| !held.get(r.pivot).copied().unwrap_or(false)));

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
    // The joints' own factors count towards the study's limit.
    let own: usize = tied.iter().flat_map(|t| &t.conditions).map(Condition::entries).sum();
    let factor = Factor::new(&UpperColumns::from_symmetric(&reduced), limits.max_factor_entries.saturating_sub(own)).map_err(|e| factor_error(&e))?;
    drop(reduced);
    let mut motion = Motion { reduction: &reduction, stiffness: &k, joints: tied };
    let follows = motion.joints.iter().flat_map(Tied::components).flat_map(|(_, s, c)| c.free.iter().filter_map(|&a| s.get(a)));
    if follows.copied().any(|d| reduction.eq_dof.binary_search(&d).is_ok()) {
        return Err(internal("a bonded node that is free"));
    }
    let dual = || -> Result<Vec<f64>> {
        let mut q = reduction.rhs(&f, &k);
        factor.solve(&mut q)?;
        Ok(reduction.expand(&q, true))
    };
    let solved = if motion.joints.is_empty() {
        None
    } else {
        let u = motion.solve(&f, &motion.expand(&vec![0.0; reduction.neq()], true)?, &factor, TOLERANCE, 0.0);
        // Without a support's node among the rows left out, the factor is that of FieldCraft's
        // own ties: their solution costs nothing more.
        if matches!(u, Err(Error::Singular(_))) && !held.contains(&true) { None } else { Some(u?) }
    };
    let u = match solved {
        Some(u) => u,
        None => {
            let unsolved = joints.iter().filter(|(name, joint)| !joint.nested && !left.contains_key(*name));
            left.extend(unsolved.map(|(name, _)| (name.clone(), UNSOLVED)).collect::<Vec<_>>());
            motion.joints.clear();
            dual()?
        }
    };
    if u.iter().any(|x| !x.is_finite()) {
        return Err(Error::Singular("the solution is not finite; the model is ill-conditioned".into()));
    }
    let mut out_of_balance = motion.product(&u);
    out_of_balance.iter_mut().zip(&f).for_each(|(g, f)| *g -= f);
    motion.pass_on(&mut out_of_balance)?;
    let reactions = reduction.reactions_of(&out_of_balance);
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
    let result = StaticResult {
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
        stats: Stats { dofs: mesh.dofs(), equations: reduction.neq(), factor_entries: factor.entries(), lanczos_vectors: 0 },
        warnings,
        table_ranges: Vec::new(),
        temperature: None,
        nonlinear: None,
        contacts: Vec::new(),
    };
    Ok((result, left))
}

/// The joints that can be held by the standard condition beside the supports `rows` and the
/// step's prescribed values, in the order of [`arrange`], and why the others cannot.
fn place<'a>(
    model: &Model,
    resolved: &fieldcraft_model::Resolved,
    mesh: &Mesh,
    step: &fieldcraft_model::Step,
    joints: &'a Joints,
    rows: &[Row<'_>],
    limits: &Limits,
) -> Result<(Left, Vec<Tied<'a>>)> {
    // The solver reports the supports' warnings itself.
    let fixed = system::prescribed(model, resolved, mesh, step, true, &vec![true; mesh.dofs()], &mut Vec::new())?;
    let at = |dof: usize| fixed.get(dof).copied().flatten();
    let mut held: Vec<bool> = (0..fixed.len()).map(|d| at(d).is_some()).collect();
    let mut leaning = BTreeSet::new();
    for row in rows {
        let largest = row.terms.iter().map(|t| t.1.abs()).fold(0.0, f64::max);
        if row.terms.iter().filter(|t| t.1.abs() > ALONG_AXIS * largest).count() > 1 {
            leaning.extend(row.terms.iter().map(|t| t.0));
        } else if let Some(x) = held.get_mut(row.pivot) {
            *x = true;
        }
    }
    let mut left = Left::new();
    loop {
        let known = left.len();
        let mut tied = Vec::new();
        for (name, joint) in arrange(model, resolved, joints, &mut left) {
            let made = match Tied::new(joint, mesh, &held, limits)? {
                Ok(t) if t.secondary.iter().flatten().any(|d| leaning.contains(d)) => {
                    Err("a support at an angle to the model's axes holds nodes of the joint")
                }
                // Refused by FieldCraft with its own message.
                Ok(t) if t.torn(joint, mesh, at) => Err("supports move the joint's two sides apart"),
                made => made,
            };
            match made {
                Ok(t) => tied.push(t),
                Err(why) => {
                    left.insert(name.to_owned(), why);
                }
            }
        }
        // One joint left out can keep another from its place.
        if left.len() == known || tied.is_empty() {
            return Ok((left, tied));
        }
    }
}

pub(crate) fn factor_error(e: &FactorError) -> Error {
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
pub(crate) fn stiffness(mesh: &Mesh, graph: &NodeGraph) -> Result<Csr> {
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
pub(crate) fn stresses(mesh: &Mesh, displacement: &[[f64; 3]]) -> Result<(Vec<ElementStress>, Vec<[f64; 6]>)> {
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
        /// Where the second body is cut into strips across y, which carry the load side by side.
        cuts: Vec<f64>,
        /// The components held at their exact values at a point (y, z in units of the depth).
        held: Held,
        /// End traction `c0 + c1 y + c2 z` along the beam, in units of the outer fibre stress.
        traction: Vec3,
        /// By body, the stress across the beam (along y) at the outer fibre, in units of the
        /// peak: `side · 2z/DEPTH`, applied on the faces y = ±DEPTH/2.
        across: [f64; 2],
    }

    /// The faces of a tie's main and secondary side.
    type Sides = [Vec<ElementFace>; 2];
    /// Which displacements a support holds at a place of the section.
    type Held = fn(f64, f64) -> [bool; 3];

    const LENGTH: f64 = 0.1;
    const DEPTH: f64 = 0.01;
    const PEAK: f64 = 2e7;
    const TILTED: [Vec3; 3] = [[1.0 / 3.0, 2.0 / 3.0, -2.0 / 3.0], [2.0 / 3.0, 1.0 / 3.0, 2.0 / 3.0], [2.0 / 3.0, -2.0 / 3.0, -1.0 / 3.0]];

    /// Adds `N_i t` over a straight Tri6 of nodes `at` for a linear traction `t` along `axis`,
    /// integrated exactly (barycentric moments).
    fn push(forces: &mut BTreeMap<u32, Vec3>, at: [u32; 6], axis: usize, area: f64, t: &dyn Fn(u32) -> f64) {
        for i in 0..3 {
            let (a, b, c) = (t(at[i]), t(at[(i + 1) % 3]), t(at[(i + 2) % 3]));
            forces.entry(at[i]).or_default()[axis] += area * (2.0 * a - b - c) / 60.0;
            forces.entry(at[i + 3]).or_default()[axis] += area * (2.0 * a + 2.0 * b + c) / 15.0;
        }
    }

    impl Beam {
        fn new(divisions: [usize; 2], mirrored: bool) -> Beam {
            Beam {
                divisions,
                mirrored,
                young: [200e9; 2],
                poisson: [0.0; 2],
                axes: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                origin: [0.0; 3],
                cuts: Vec::new(),
                held: |_, _| [false; 3],
                traction: [0.0, 0.0, 1.0],
                across: [0.0; 2],
            }
        }

        /// Bending about y of two materials of any constants, held flat across the joint. With
        /// `σ_xx = c z` and `σ_yy = bᵢ z` in body i and no other stress, equilibrium holds
        /// without body forces and the strains, linear in z, are compatible. The joint's plane
        /// deforms by `ε_yy = (bᵢ − νᵢ c) z/Eᵢ` and `ε_zz = −νᵢ (c + bᵢ) z/Eᵢ`: both are the same
        /// on its two sides for one pair b₁, b₂, which makes this the exact solution.
        fn unequal(divisions: [usize; 2], young: [f64; 2], poisson: [f64; 2]) -> Beam {
            let [n0, n1] = poisson;
            let d = n0 / young[0] - n1 / young[1];
            let first = d * (1.0 + n1) / (n1 - n0);
            Beam { young, poisson, across: [first * young[0], (first - d) * young[1]], ..Beam::new(divisions, false) }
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
        /// uniform tension and Saint-Venant pure bending about y and z, joined at mid-length; or
        /// that of [`Beam::unequal`].
        fn exact(&self, p: Vec3) -> Vec3 {
            let [x, y, z] = self.local(p);
            if self.across != [0.0; 2] {
                let c = PEAK * 2.0 / DEPTH;
                let strain = |i: usize| {
                    let (e, n, b) = (self.young[i], self.poisson[i], self.across[i]);
                    [(1.0 - n * b) * c / e, (b - n) * c / e, -n * (1.0 + b) * c / e]
                };
                let ([x0, y0, z0], [x1, y1, z1]) = (strain(0), strain(1));
                assert!((y0 - y1).abs() < 1e-12 * x0.abs() && (z0 - z1).abs() < 1e-12 * x0.abs());
                let (near, far) = (x.min(LENGTH / 2.0), (x - LENGTH / 2.0).max(0.0));
                let sag = near * near * x0 / 2.0 + near * far * x0 + far * far * x1 / 2.0;
                return self.global([(near * x0 + far * x1) * z, y0 * y * z, -sag - y0 * y * y / 2.0 + z0 * z * z / 2.0]);
            }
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

        /// The model with side `main` of the joint as the ties' main face, the faces of each tie
        /// (one per strip of the second body), and the end forces.
        fn model(&self, main: usize) -> (Model, QualityMesh, Vec<Sides>, BTreeMap<u32, Vec3>) {
            assert!(self.across != [0.0; 2] || (self.poisson[0] / self.young[0] - self.poisson[1] / self.young[1]).abs() < 1e-24);
            let mut model = Model::default();
            let ends: Vec<f64> = [&[0.0][..], &self.cuts, &[1.0]].concat();
            let bodies = std::iter::once((0, 0.0, 1.0)).chain(ends.windows(2).map(|w| (1, w[0], w[1])));
            let mut joint = [Vec::new(), Vec::new()];
            let mut strips = Vec::new();
            let mut forces = BTreeMap::<u32, Vec3>::new();
            let mut root = Vec::new();
            for (body, (side, from, to)) in bodies.enumerate() {
                let n = self.divisions[side];
                let cube = crate::build_tet10_cube_model(n).unwrap();
                let offset = model.nodes().len() as u32;
                let mirrored = self.mirrored && side == 1;
                for (&label, node) in cube.nodes() {
                    let [x, y, z] = node.xyz;
                    let y = if mirrored { 1.0 - y } else { y };
                    let p = self.global([LENGTH * (side as f64 + x) / 2.0, DEPTH * (from + (to - from) * y - 0.5), DEPTH * (z - 0.5)]);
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
                            let area = 0.5 * (DEPTH / n as f64).powi(2) * (to - from);
                            let at = std::array::from_fn(|i| offset + own[slots[i]]);
                            push(&mut forces, at, 0, area, &|id| self.axial(self.local(model.nodes()[&id].xyz)));
                        }
                        for (at, sign) in [(0.0, -1.0), (1.0, 1.0)] {
                            if self.across[side] != 0.0 && slots.iter().all(|&i| cube.nodes()[&own[i]].xyz[1] == at) {
                                assert!(self.cuts.is_empty() && !self.mirrored);
                                let area = 0.5 * LENGTH / 2.0 * DEPTH / (n * n) as f64;
                                let t = |id| sign * self.across[side] * PEAK * 2.0 / DEPTH * self.local(model.nodes()[&id].xyz)[2];
                                push(&mut forces, std::array::from_fn(|i| offset + own[slots[i]]), 1, area, &t);
                            }
                        }
                    }
                }
                let (material, set) = (format!("Material{body}"), format!("Body{body}"));
                let elastic = Some(Elastic::Isotropic { young: self.young[side], poisson: self.poisson[side] });
                model.add_material(&material, Material { elastic, ..Material::default() }).unwrap();
                model.add_set(&set, Set { elements: (first..=model.elements().len() as u32).collect(), ..Set::default() }).unwrap();
                let kind = SectionKind::Solid {};
                model
                    .add_section(&set, Section { set: set.clone(), material, kind, formulation: Default::default(), reference_point: None })
                    .unwrap();
                assert_eq!(joint[side].len(), 2 * n.pow(2));
                if side == 1 {
                    let mut faces = [joint[0].clone(), std::mem::take(&mut joint[1])];
                    faces.swap(0, main);
                    for (name, faces) in ["Main", "Secondary"].iter().zip(&faces) {
                        model.add_set(&format!("{name}{body}"), Set { faces: faces.clone(), ..Set::default() }).unwrap();
                    }
                    let tie = Tie { main: format!("Main{body}"), secondary: format!("Secondary{body}"), position_tolerance: None };
                    model.add_tie(&format!("Bond{body}"), tie).unwrap();
                    strips.push(faces);
                }
            }
            model.add_step(Step::new("Load", Procedure::Static {}), None).unwrap();
            let all: Vec<(u32, Vec3)> = model.nodes().iter().map(|(&id, p)| (id, p.xyz)).collect();
            for (id, p) in all {
                let [_, y, z] = self.local(p);
                let held = if root.contains(&id) { [true; 3] } else { (self.held)(y / DEPTH, z / DEPTH) };
                if held == [false; 3] {
                    continue;
                }
                let name = format!("Held{id}");
                let u = self.exact(p);
                model.add_set(&name, Set { nodes: vec![id], ..Set::default() }).unwrap();
                let values = std::array::from_fn(|i| held.get(i).copied().unwrap_or(false).then(|| u[i]));
                model.add_boundary_condition(&name, BoundaryCondition::Displacement { target: Target::Set(name.clone()), values }).unwrap();
                model.set_boundary_condition_active("Load", &name, true).unwrap();
            }
            // Adjacent triangles can cancel exactly, and FieldCraft refuses a zero force.
            forces.retain(|_, f| crate::vec3_norm(*f) > 1e-14 * PEAK * DEPTH * DEPTH);
            for (&id, &f) in &forces {
                let name = format!("End{id}");
                model.add_set(&name, Set { nodes: vec![id], ..Set::default() }).unwrap();
                let vector = self.global(f);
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
            (model, mesh, strips, forces)
        }

        /// The largest relative errors of a result: displacement (of the tip travel), energy, and
        /// stress at the integration points and extrapolated to the joint's nodes (of the peak).
        fn errors(&self, model: &Model, res: &StaticResult, forces: &BTreeMap<u32, Vec3>) -> Errors {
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
                let f = self.global(forces.get(id).copied().unwrap_or_default());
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
            // The stress in the beam's axes: σ_xx is the traction, σ_yy that across, the rest is zero.
            let miss = |side: usize, s: [f64; 6], p: Vec3| {
                let t = [[s[0], s[3], s[4]], [s[3], s[1], s[5]], [s[4], s[5], s[2]]];
                let part = |a: Vec3, b: Vec3| (0..3).map(|i| (0..3).map(|j| a[i] * t[i][j] * b[j]).sum::<f64>()).sum::<f64>();
                let mut worst = 0.0_f64;
                for i in 0..3 {
                    for j in 0..3 {
                        let want = match (i, j) {
                            (0, 0) => self.axial(self.local(p)),
                            (1, 1) => self.across[side] * PEAK * 2.0 / DEPTH * self.local(p)[2],
                            _ => 0.0,
                        };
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
                let side = usize::from(self.local(es.points[0].xyz)[0] > LENGTH / 2.0);
                gauss = es.points.iter().map(|p| miss(side, p.stress, p.xyz)).fold(gauss, f64::max);
                for (id, &s) in model.elements()[&es.label].nodes.iter().zip(&es.nodal) {
                    let p = model.nodes()[id].xyz;
                    if (self.local(p)[0] - LENGTH / 2.0).abs() < 1e-12 {
                        at_joint = at_joint.max(miss(side, s, p));
                    }
                }
            }
            let balance = (crate::vec3_norm(net) / gross).max(crate::vec3_norm(moment) / (gross * DEPTH));
            Errors { u: u_err, energy: (work / exact_work - 1.0).abs(), gauss, joint: at_joint, balance }
        }
    }

    impl Beam {
        fn assert_the_check_tells_the_dual_error(&self, main: usize) {
            // `the_check_tells_the_exact_error_between_unequal_materials` has errors enough above 1%.
            let (off, told) = self.dual_error(main);
            println!("  dual: von Mises stress off by {:.2}% of the joint's highest, the check says {:.2}%", 100.0 * off, 100.0 * told);
            assert!(off < 0.01 || (0.85..1.25).contains(&(told / off)), "{off} {told}");
        }

        /// The von Mises error of the dual tie at the joint's nodes against the exact solution,
        /// relative to the largest stress there, and what [`crate::joint_check`] says it is.
        fn dual_error(&self, main: usize) -> (f64, f64) {
            let (model, mesh, _, _) = self.model(main);
            let limits = Limits::default();
            let (res, _) = solve(&model, "Load", &Joints::new(), &limits).unwrap();
            let (mut largest, mut off) = (0.0_f64, 0.0_f64);
            for es in &res.elements {
                let side = usize::from(self.local(es.points[0].xyz)[0] > LENGTH / 2.0);
                for id in &model.elements()[&es.label].nodes {
                    let p = self.local(model.nodes()[id].xyz);
                    if (p[0] - LENGTH / 2.0).abs() < 1e-12 {
                        let exact = von_mises(&[self.axial(p), self.across[side] * PEAK * 2.0 / DEPTH * p[2], 0.0, 0.0, 0.0, 0.0]);
                        let got = res.von_mises[res.nodes.binary_search(id).unwrap()];
                        (largest, off) = (largest.max(got), off.max((got - exact).abs()));
                    }
                }
            }
            let mut weights = BTreeMap::<u32, Vec<(u32, f64)>>::new();
            let resolved = model.resolve().unwrap();
            let all = Mesh::new(&model, &resolved, limits.max_dofs).unwrap();
            let along: BTreeMap<usize, u32> = all.labels.iter().map(|&l| (all.dof(all.node(l).unwrap(), DofKind::Ux).unwrap(), l)).collect();
            for row in fieldcraft_solver::tie::rows(&model, &resolved, &all, &mut Vec::new()).unwrap() {
                if let Some(&own) = along.get(&row.pivot) {
                    let scale = row.terms.iter().find(|t| t.0 == row.pivot).unwrap().1;
                    weights.insert(own, row.terms.iter().filter(|t| t.0 != row.pivot).map(|(d, w)| (along[d], -w / scale)).collect());
                }
            }
            // FieldCraft's row of a mid-edge node names its secondary corners too; they follow main nodes only.
            let corners = weights.clone();
            for terms in weights.values_mut() {
                let mut on_main = BTreeMap::<u32, f64>::new();
                for &(node, w) in terms.iter() {
                    match corners.get(&node) {
                        Some(own) => own.iter().for_each(|(m, v)| *on_main.entry(*m).or_default() += w * v),
                        None => *on_main.entry(node).or_default() += w,
                    }
                }
                *terms = on_main.into_iter().collect();
            }
            let told = told(&model, "Load", &mesh, &res, "Bond1", &weights);
            (off / largest, told)
        }
    }

    /// What [`crate::joint_check`] makes of the dual tie's error in a result.
    fn told(model: &Model, step: &str, mesh: &QualityMesh, res: &StaticResult, tie: &str, weights: &BTreeMap<u32, Vec<(u32, f64)>>) -> f64 {
        use crate::joint_check::{Part, Solved, changes, share};
        let told = changes(&Solved::step(model, step, mesh, res), &[&Part::of(res, &|_| 1.0)], tie, weights, &Limits::default()).unwrap().unwrap();
        share(&told, &[])
    }

    #[derive(Debug)]
    struct Errors {
        u: f64,
        energy: f64,
        gauss: f64,
        joint: f64,
        balance: f64,
    }

    fn joint_of(mesh: &QualityMesh, faces: &Sides) -> Joint {
        match Joint::choose(mesh, &faces[0], &faces[1]) {
            Formulation::Standard(joint) => joint,
            Formulation::Dual(why) => panic!("{why}"),
        }
    }

    /// The errors of a beam with side `main` of the joint as the main one, its ties held by the
    /// standard condition or else FieldCraft's.
    fn errors(what: &str, beam: &Beam, main: usize, standard: bool) -> Errors {
        let (model, mesh, faces, forces) = beam.model(main);
        let joints: Joints = faces.iter().zip(1..).filter(|_| standard).map(|(f, body)| (format!("Bond{body}"), joint_of(&mesh, f))).collect();
        let (res, left) = solve(&model, "Load", &joints, &Limits::default()).unwrap();
        assert!(left.is_empty(), "{left:?}");
        let e = beam.errors(&model, &res, &forces);
        println!(
            "{what}, {:?} main {main}, {}: u={:.1e} U={:.1e} integration={:.1e} joint={:.1e} balance={:.1e}",
            beam.divisions,
            if standard { "standard" } else { "dual" },
            e.u,
            e.energy,
            e.gauss,
            e.joint,
            e.balance
        );
        e
    }

    fn assert_exact_either_way(what: &str, beam: &Beam) {
        for main in 0..2 {
            assert_exact(&errors(what, beam, main, true));
        }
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
                let beam = Beam::new(divisions, mirrored);
                assert_exact(&errors(what, &beam, main, true));
                beam.assert_the_check_tells_the_dual_error(main);
                // What this formulation is for: the dual tie leaves a visible error here.
                let dual = errors(what, &beam, main, false);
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
            assert_exact_either_way(what, &beam);
        }
    }

    #[test]
    fn bending_crosses_a_joint_of_unequal_moduli_and_poisson_ratios_exactly() {
        // Glass on steel, and a pair further apart; the stress along the joint's faces jumps.
        for (young, poisson) in [([70e9, 200e9], [0.22, 0.3]), ([200e9, 70e9], [0.3, 0.22]), ([110e9, 45e9], [0.26, 0.35])] {
            for divisions in [[2, 3], [4, 3], [5, 7]] {
                let beam = Beam { axes: TILTED, origin: [0.7, -0.3, 0.4], ..Beam::unequal(divisions, young, poisson) };
                assert!((beam.across[0] - beam.across[1]).abs() > 0.5, "{:?}", beam.across);
                for main in 0..2 {
                    let what = format!("E {young:?}, nu {poisson:?}, across {:.2?}", beam.across);
                    assert_exact(&errors(&what, &beam, main, true));
                    assert!(errors(&what, &beam, main, false).joint > 1e-3);
                    beam.assert_the_check_tells_the_dual_error(main);
                }
            }
        }
    }

    #[test]
    fn joints_covering_part_of_a_face_carry_bending_exactly() {
        // The cuts pass through the first body's elements.
        for (divisions, cuts) in [([3, 2], vec![0.4]), ([4, 3], vec![0.3]), ([5, 3], vec![0.13, 0.61])] {
            let beam = Beam { cuts, ..Beam::new(divisions, false) };
            assert_exact(&errors("strips", &beam, 0, true));
            let tilted = Beam { axes: TILTED, origin: [0.7, -0.3, 0.4], traction: [0.5, -0.6, 0.8], ..beam };
            assert_exact(&errors("strips, everything, tilted", &tilted, 0, true));
            let two = Beam { young: [200e9, 50e9], poisson: [0.28, 0.07], ..tilted };
            assert_exact(&errors("strips, two materials, everything, tilted", &two, 0, true));
        }
    }

    #[test]
    fn supports_on_the_joint_leave_bending_exact() {
        let supports: [(&str, Held); 5] = [
            ("one side held", |_, z| [z < -0.499; 3]),
            ("one side on rollers", |_, z| [false, false, z < -0.499]),
            ("two sides on rollers", |y, z| [false, y < -0.499, z < -0.499]),
            ("one side held along the beam, a corner line held", |y, z| [z < -0.499, y < -0.499 && z > 0.499, false]),
            ("all sides held", |y, z| [y.abs().max(z.abs()) > 0.499; 3]),
        ];
        for (what, held) in supports {
            for (divisions, mirrored) in [([2, 3], false), ([4, 3], false), ([4, 4], true), ([5, 7], false)] {
                assert_exact_either_way(what, &Beam { held, traction: [0.5, -0.6, 0.8], ..Beam::new(divisions, mirrored) });
            }
        }
    }

    #[test]
    fn the_condition_reproduces_quadratic_displacements() {
        let beam = Beam { axes: TILTED, ..Beam::new([5, 4], true) };
        for main in 0..2 {
            let (_, mesh, faces, _) = beam.model(main);
            let joint = joint_of(&mesh, &faces[0]);
            let at = |label: u32| beam.local(mesh.points[label as usize - 1]).map(|x| x / DEPTH);
            // Free, and with the nodes of the lower edge held where the field has them.
            let edge: Vec<usize> = joint.secondary.iter().enumerate().filter(|(_, l)| at(**l)[2] < -0.499).map(|(a, _)| a).collect();
            assert!(edge.len() > 8);
            for held in [&[][..], &edge] {
                let condition = Condition::new(&joint, held, &Limits::default()).unwrap().unwrap();
                for field in [|_, _| 1.0, |y, _| y, |_, z| z, |y, _| y * y, |y, z| y * z, |_, z| z * z] as [fn(f64, f64) -> f64; 6] {
                    let values = |labels: &[u32]| labels.iter().map(|&l| field(at(l)[1], at(l)[2])).collect::<Vec<f64>>();
                    let exact = values(&joint.secondary);
                    let mut u: Vec<f64> = (0..exact.len()).map(|a| if held.contains(&a) { exact[a] } else { f64::NAN }).collect();
                    condition.follow(&values(&joint.main), &mut u).unwrap();
                    assert!(u.iter().zip(&exact).all(|(a, b)| (a - b).abs() < 1e-11), "{u:?}");
                }
                // The transpose passes the same work on.
                let wave = |n: usize, k: f64| (0..n).map(|i| (i as f64 * k).sin()).collect::<Vec<f64>>();
                let (u_m, mut f_m) = (wave(joint.main.len(), 0.7), vec![0.0; joint.main.len()]);
                let mut u_s = wave(joint.secondary.len(), 1.3);
                let (f, held_u) = (wave(joint.secondary.len(), 2.1), u_s.clone());
                condition.follow(&u_m, &mut u_s).unwrap();
                let mut f_s = f.clone();
                condition.pass_on(&mut f_s, &mut f_m).unwrap();
                let done = dot_all(&f, &u_s);
                assert!((done - dot_all(&f_m, &u_m) - dot_all(&f_s, &held_u)).abs() < 1e-10 * done.abs().max(1.0));
            }
        }
    }

    #[test]
    fn only_flat_joints_with_a_covered_secondary_side_apply() {
        let (_, mesh, mut faces, _) = Beam::new([3, 4], false).model(0);
        let [main, secondary] = faces.remove(0);
        let why = |mesh: &QualityMesh, main: &[ElementFace], secondary: &[ElementFace]| match Joint::choose(mesh, main, secondary) {
            Formulation::Standard(joint) => {
                assert!(!joint.nested);
                ""
            }
            Formulation::Dual(why) => why,
        };
        assert_eq!((why(&mesh, &main, &secondary), why(&mesh, &secondary, &main)), ("", ""));
        // The main side may reach beyond the secondary one, not the other way round.
        assert_eq!(why(&mesh, &main, &secondary[1..]), "");
        assert!(why(&mesh, &main[1..], &secondary).contains("does not lie wholly"));
        // A face listed twice, no faces, faces the mesh does not have.
        assert!(why(&mesh, &[&main[..], &main[..1]].concat(), &secondary).contains("twice"));
        assert!(why(&mesh, &main, &[&secondary[..], &secondary[..1]].concat()).contains("twice"));
        for (a, b) in [(&[][..], &secondary[..]), (&main, &[]), (&[], &[])] {
            assert!(why(&mesh, a, b).contains("no area"));
        }
        assert!(why(&mesh, &main, &[&secondary[1..], &[ElementFace { element: u32::MAX, face: 9 }]].concat()).contains("no area"));
        assert!(why(&mesh, &main, &main).contains("share nodes"));
        // A gap, a node that is not a number.
        let moved = |f: &dyn Fn(usize, Vec3) -> Vec3| {
            let points = mesh.points.iter().enumerate().map(|(i, &p)| f(i, p)).collect();
            QualityMesh { points, elements: mesh.elements.clone(), kind: mesh.kind, boundary: Vec::new(), report: Default::default() }
        };
        let offset = 7_usize.pow(3);
        assert!(why(&moved(&|i, [x, y, z]| [if i < offset { x } else { x + 1e-7 }, y, z]), &main, &secondary).contains("one plane"));
        let cell = &mesh.elements[main[0].element as usize - 1];
        let middle = cell[ElementKind::Tet10.faces()[usize::from(main[0].face) - 1][3]] as usize;
        assert!(!why(&moved(&|i, p| if i == middle { [f64::NAN; 3] } else { p }), &main, &secondary).is_empty());
        // An edge curved in the plane keeps every linear field.
        let y_only = |i: usize, [x, y, z]: Vec3| [x, if i == middle { y + 1e-4 } else { y }, z];
        assert_eq!(why(&moved(&y_only), &main, &secondary), "");
        // A joint each secondary face of which lies in one main face.
        for divisions in [[3, 3], [2, 4]] {
            let (_, mesh, faces, _) = Beam::new(divisions, false).model(0);
            assert!(joint_of(&mesh, &faces[0]).nested);
        }
    }

    #[test]
    fn without_joints_the_solve_is_fieldcrafts() {
        let job = crate::tied::tied_cantilever_job();
        let prepared = crate::prepare_model(&job, &mut crate::no_progress()).unwrap();
        let (model, limits) = (&prepared.model, Limits::default());
        let theirs = fieldcraft_solver::solve_static(model, Some(crate::STATIC_STEP), &limits).unwrap();
        {
            let (ours, _) = solve(model, crate::STATIC_STEP, &Joints::new(), &limits).unwrap();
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
            println!("{differences:?}");
            assert!(differences.iter().all(|d| *d < 1e-9), "{differences:?}");
        }
    }

    /// A meshed job of two bonded bodies whose exact discrete solution is known: the nodal values
    /// of a displacement field, made so by the forces they need at every node less those a
    /// traction `σ n` over the joint, integrated here without the code under test, gives its two
    /// sides. What a tie then gets wrong is all that is off.
    struct Known {
        model: Model,
        mesh: QualityMesh,
        sides: Sides,
        tie: String,
        /// By node of the solver: the exact stress of these elements, averaged.
        stress: Vec<[f64; 6]>,
        weights: BTreeMap<u32, Vec<(u32, f64)>>,
    }

    /// A displacement (m) and its stress (Pa) at a point.
    #[derive(Clone, Copy)]
    struct Field {
        displacement: fn(Vec3, f64) -> Vec3,
        stress: fn(Vec3) -> [f64; 6],
    }

    /// The shape functions of a Tri3 or Tri6 face and their derivatives by L₂ and L₃.
    fn shape(nodes: usize, at: [f64; 2]) -> Vec<(f64, [f64; 2])> {
        let (n, d) = tri6(at);
        match nodes {
            3 => vec![(1.0 - at[0] - at[1], [-1.0, -1.0]), (at[0], [1.0, 0.0]), (at[1], [0.0, 1.0])],
            _ => n.into_iter().zip(d).collect(),
        }
    }

    /// The point of a face at `at` and its two tangents.
    fn on_face(xyz: &[Vec3], at: [f64; 2]) -> (Vec3, [Vec3; 2]) {
        let (mut x, mut t) = ([0.0; 3], [[0.0; 3]; 2]);
        for (p, (n, d)) in xyz.iter().zip(shape(xyz.len(), at)) {
            for k in 0..3 {
                x[k] += n * p[k];
                t[0][k] += d[0] * p[k];
                t[1][k] += d[1] * p[k];
            }
        }
        (x, t)
    }

    /// The face `x` lies on, by the foot of the perpendicular on each (Gauss and Newton's
    /// method), beginning with face `guess`.
    fn foot(faces: &[&MortarFace], x: Vec3, guess: usize) -> Option<(usize, [f64; 2])> {
        let mut best: Option<(f64, usize, [f64; 2])> = None;
        for (i, f) in faces.iter().enumerate().skip(guess).chain(faces.iter().enumerate().take(guess)) {
            let mut at = [1.0 / 3.0; 2];
            for _ in 0..30 {
                let (p, t) = on_face(&f.xyz, at);
                let e = sub(x, p);
                let (a, b, c) = (dot(t[0], t[0]), dot(t[0], t[1]), dot(t[1], t[1]));
                let (r, s) = (dot(t[0], e), dot(t[1], e));
                let step = [(c * r - b * s) / (a * c - b * b), (a * s - b * r) / (a * c - b * b)];
                at = [at[0] + step[0], at[1] + step[1]];
                if step[0].abs().max(step[1].abs()) < 1e-13 {
                    break;
                }
            }
            // The least barycentric coordinate: negative outside the face.
            let inside = at[0].min(at[1]).min(1.0 - at[0] - at[1]);
            if inside.is_finite() && best.is_none_or(|b| inside > b.0) {
                best = Some((inside, i, at));
            }
            if inside > -1e-9 {
                break;
            }
        }
        best.filter(|b| b.0 > -0.2).map(|(_, i, at)| (i, at))
    }

    /// Adds `∫ N t dA` over secondary faces for both sides' nodes, `t = σ n`. The main side's
    /// functions have kinks inside a secondary face: triangles are cut in four until each lies
    /// in one main face or is `2^-depth` of the face's size.
    fn joint_forces(main: &[MortarFace], secondary: &[MortarFace], stress: impl Fn(Vec3) -> [f64; 6], depth: usize) -> [BTreeMap<u32, Vec3>; 2] {
        let mut out = [BTreeMap::<u32, Vec3>::new(), BTreeMap::new()];
        for f in secondary {
            let (centre, _) = on_face(&f.xyz, [1.0 / 3.0; 2]);
            let near: Vec<&MortarFace> = main
                .iter()
                .filter(|m| {
                    let c = sub(on_face(&m.xyz, [1.0 / 3.0; 2]).0, centre);
                    dot(c, c).sqrt() < m.max_edge + f.max_edge
                })
                .collect();
            let mut work = vec![([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], 0)];
            while let Some((t, level)) = work.pop() {
                let mid = |a: usize, b: usize| [0, 1].map(|k| 0.5 * (t[a][k] + t[b][k]));
                let (ab, bc, ca) = (mid(0, 1), mid(1, 2), mid(2, 0));
                let mut last = 0;
                let of = [t[0], t[1], t[2], ab, bc, ca].map(|at| {
                    last = foot(&near, on_face(&f.xyz, at).0, last).expect("a main face").0;
                    last
                });
                if level < 3 || (level < depth && of.iter().any(|x| *x != of[0])) {
                    work.extend([[t[0], ab, ca], [ab, t[1], bc], [ca, bc, t[2]], [ab, bc, ca]].map(|t| (t, level + 1)));
                    continue;
                }
                let gauss = fieldcraft_fem::quadrature::gauss_legendre(if level < depth { 4 } else { 2 });
                let cross = (t[1][0] - t[0][0]) * (t[2][1] - t[0][1]) - (t[1][1] - t[0][1]) * (t[2][0] - t[0][0]);
                for (a, wa) in gauss {
                    for (b, wb) in gauss {
                        // A square folded onto the triangle.
                        let (r, s) = (0.5 * (1.0 + a), 0.5 * (1.0 + b));
                        let l = [r * (1.0 - s), s];
                        let weight = 0.25 * wa * wb * (1.0 - s) * cross;
                        let at = [0, 1].map(|k| t[0][k] + l[0] * (t[1][k] - t[0][k]) + l[1] * (t[2][k] - t[0][k]));
                        let (x, tangent) = on_face(&f.xyz, at);
                        let n = crate::vec3_cross(tangent[0], tangent[1]);
                        let s = stress(x);
                        let force = [
                            s[0] * n[0] + s[3] * n[1] + s[4] * n[2],
                            s[3] * n[0] + s[1] * n[1] + s[5] * n[2],
                            s[4] * n[0] + s[5] * n[1] + s[2] * n[2],
                        ];
                        let (m, on_main) = foot(&near, x, last).expect("a main face");
                        for (side, face, at) in [(0, near[m], on_main), (1, f, at)] {
                            for (label, (n, _)) in face.nodes.iter().zip(shape(face.nodes.len(), at)) {
                                let sum = out[side].entry(*label).or_default();
                                (0..3).for_each(|k| sum[k] += weight * n * force[k] * if side == 1 { 1.0 } else { -1.0 });
                            }
                        }
                    }
                }
            }
        }
        out
    }

    impl Known {
        /// `held` says which nodes keep their exact place.
        fn new(job: &fx_sim_wire::WireJob, field: Field, held: fn(Vec3) -> bool) -> Known {
            let crate::Prepared { mut model, qmesh: mesh, tie_names, tie_mortar_weights: weights, .. } =
                crate::prepare_model(job, &mut crate::no_progress()).unwrap();
            let tie = tie_names[0].0.clone();
            let poisson = job.bodies[0].material.poisson;
            let sides = [&model.ties()[&tie].main, &model.ties()[&tie].secondary].map(|s| model.sets()[s].faces.clone());
            let step = model.steps().iter().find(|s| s.name == crate::STATIC_STEP).unwrap().clone();
            let resolved = model.resolve().unwrap();
            let all = Mesh::new(&model, &resolved, usize::MAX).unwrap();
            let exact: Vec<Vec3> = all.xyz.iter().map(|&p| (field.displacement)(p, poisson)).collect();
            let (_, stress) = stresses(&all, &exact).unwrap();
            let k = stiffness(&all, &NodeGraph::new(all.block_count(), all.blocks())).unwrap();
            let kinds = [DofKind::Ux, DofKind::Uy, DofKind::Uz];
            let mut u = vec![0.0; all.dofs()];
            for (n, x) in exact.iter().enumerate() {
                kinds.iter().zip(x).for_each(|(kind, x)| u[all.dof(n, *kind).unwrap()] = *x);
            }
            let mut forces: Vec<Vec3> = (0..exact.len())
                .map(|n| {
                    kinds.map(|kind| {
                        let (columns, values) = k.row(all.dof(n, kind).unwrap());
                        columns.iter().zip(values).map(|(c, v)| v * u[*c]).sum()
                    })
                })
                .collect();
            let faces = sides.each_ref().map(|f| build_mortar_faces(&mesh, f, None));
            for part in joint_forces(&faces[0], &faces[1], field.stress, 7) {
                for (label, f) in part {
                    let n = all.node(label).unwrap();
                    (0..3).for_each(|k| forces[n][k] -= f[k]);
                }
            }
            let largest = forces.iter().map(|f| crate::vec3_norm(*f)).fold(0.0, f64::max);
            let (labels, places) = (all.labels.clone(), all.xyz.clone());
            for (i, &label) in labels.iter().enumerate() {
                let set = |model: &mut Model, name: &str| model.add_set(name, Set { nodes: vec![label], ..Set::default() }).unwrap();
                if held(places[i]) {
                    let name = format!("Held{label}");
                    set(&mut model, &name);
                    let values = [Some(exact[i][0]), Some(exact[i][1]), Some(exact[i][2]), None, None, None];
                    let values = std::array::from_fn(|k| values[k]);
                    model.add_boundary_condition(&name, BoundaryCondition::Displacement { target: Target::Set(name.clone()), values }).unwrap();
                    model.set_boundary_condition_active(crate::STATIC_STEP, &name, true).unwrap();
                } else if crate::vec3_norm(forces[i]) > 1e-13 * largest {
                    let name = format!("At{label}");
                    set(&mut model, &name);
                    model
                        .add_load(&name, Load::Force { target: Target::Set(name.clone()), vector: forces[i], distribution: Distribution::Total })
                        .unwrap();
                    model.set_load_active(crate::STATIC_STEP, &name, true).unwrap();
                }
            }
            for name in &step.loads {
                model.set_load_active(crate::STATIC_STEP, name, false).unwrap();
            }
            for name in &step.boundary_conditions {
                model.set_boundary_condition_active(crate::STATIC_STEP, name, false).unwrap();
            }
            Known { model, mesh, sides, tie, stress, weights }
        }

        /// The largest error of the von Mises stress at the joint's nodes, and of any stress
        /// component, relative to the largest von Mises stress there; by side.
        fn errors(&self, res: &StaticResult) -> [f64; 2] {
            let mut on = BTreeSet::new();
            for side in &self.sides {
                on.extend(build_mortar_faces(&self.mesh, side, None).iter().flat_map(|f| f.nodes.clone()));
            }
            let at: Vec<usize> = on.iter().map(|l| res.nodes.binary_search(l).unwrap()).collect();
            let largest = at.iter().map(|&i| von_mises(&self.stress[i])).fold(0.0, f64::max);
            let vm = at.iter().map(|&i| (res.von_mises[i] - von_mises(&self.stress[i])).abs()).fold(0.0, f64::max);
            let any = at.iter().flat_map(|&i| res.stress[i].iter().zip(&self.stress[i]).map(|(a, b)| (a - b).abs())).fold(0.0, f64::max);
            [vm / largest, any / largest]
        }

        /// The errors with the dual tie, and what the joint check makes of the first.
        fn dual(&self) -> ([f64; 2], f64) {
            let (res, _) = solve(&self.model, crate::STATIC_STEP, &Joints::new(), &Limits::default()).unwrap();
            (self.errors(&res), told(&self.model, crate::STATIC_STEP, &self.mesh, &res, &self.tie, &self.weights))
        }

        fn standard(&self) -> std::result::Result<[f64; 2], &'static str> {
            let joint = match Joint::choose(&self.mesh, &self.sides[0], &self.sides[1]) {
                Formulation::Standard(joint) => joint,
                Formulation::Dual(why) => return Err(why),
            };
            let (res, left) = solve(&self.model, crate::STATIC_STEP, &[(self.tie.clone(), joint)].into(), &Limits::default()).unwrap();
            assert!(left.is_empty(), "{left:?}");
            Ok(self.errors(&res))
        }
    }

    const E: f64 = 200e9;

    /// Stress and strain the same everywhere.
    const UNIFORM: Field = Field {
        displacement: |p, nu| {
            let s = (UNIFORM.stress)(p);
            let trace = s[0] + s[1] + s[2];
            let e = |k: usize| ((1.0 + nu) * s[k] - nu * trace) / E;
            let g = |k: usize| (1.0 + nu) * s[k] / E;
            [e(0) * p[0] + g(3) * p[1] + g(4) * p[2], g(3) * p[0] + e(1) * p[1] + g(5) * p[2], g(4) * p[0] + g(5) * p[1] + e(2) * p[2]]
        },
        stress: |_| [3e6, -5e6, 20e6, 4e6, 6e6, -7e6],
    };

    /// Bending about y with tension along z: `σ_zz = c (x + 2 mm)`.
    const BENDING: Field = Field {
        displacement: |[x, y, z], nu| {
            let (c, a) = (1e9 / E, 0.002);
            [-c * (z * z + nu * (x * x - y * y)) / 2.0 - nu * c * a * x, -nu * c * x * y - nu * c * a * y, c * (x + a) * z]
        },
        stress: |[x, _, _]| [0.0, 0.0, 1e9 * (x + 0.002), 0.0, 0.0, 0.0],
    };

    /// Bending about z with the beam along x: `σ_xx = c (y − 7.5 mm)`.
    const ACROSS: Field = Field {
        displacement: |[x, y, z], nu| {
            let (c, h) = (1e9 / E, y - 0.0075);
            [c * h * x, -c * (x * x + nu * (h * h - z * z)) / 2.0, -nu * c * h * z]
        },
        stress: |[_, y, _]| [1e9 * (y - 0.0075), 0.0, 0.0, 0.0, 0.0, 0.0],
    };

    /// Two bonded bodies of one steel, meshed: a round boss on a plate, two round bars or two
    /// quarter tubes end to end, one quarter tube round another, a square post on a block of
    /// linear elements. Which nodes keep their exact place is the second part.
    fn bonded(what: &str, sizes_m: [f64; 2], main: usize) -> (fx_sim_wire::WireJob, fn(Vec3) -> bool) {
        use crate::oracles::solid_cylinder_mm;
        use crate::tied::{assembly_job, box_body, face, fixed_refs, force_refs, tie};
        let size = |i: usize| Some(sizes_m[i]);
        let body = |i: usize, geometry, up| fx_sim_wire::WireBody {
            geometry: crate::translate_geometry(geometry, [0.0, 0.0, up]),
            ..box_body(["Lower", "Upper"][i], [1.0; 3], [0.0; 3], crate::steel(), size(i))
        };
        let tube = crate::build_quarter_cylinder_mm;
        let root: fn(Vec3) -> bool = |p| p[2] < 1e-9;
        let (bodies, on, clamp, held) = match what {
            "boss" => (
                [box_body("Lower", [24.0, 24.0, 6.0], [-13.0, -11.5, 0.0], crate::steel(), size(0)), body(1, solid_cylinder_mm(7.0, 8.0, 48), 0.006)],
                ["Z_MAX", "BOTTOM"],
                "Z_MIN",
                root,
            ),
            "bars" => {
                let bar = || solid_cylinder_mm(7.0, 8.0, 48);
                ([body(0, bar(), 0.0), body(1, bar(), 0.008)], ["TOP", "BOTTOM"], "BOTTOM", root)
            }
            "tubes" => {
                let tube = || tube(8.0, 16.0, 8.0, 16);
                ([body(0, tube(), 0.0), body(1, tube(), 0.008)], ["Z_MAX", "Z_MIN"], "Z_MIN", root)
            }
            "sleeve" => {
                let inside: fn(Vec3) -> bool = |p| p[0] * p[0] + p[1] * p[1] < 1.0001e-4;
                ([body(0, tube(10.0, 15.0, 8.0, 16), 0.0), body(1, tube(15.0, 20.0, 8.0, 16), 0.0)], ["OUTER_CYL", "INNER_CYL"], "INNER_CYL", inside)
            }
            _ => {
                // Without lateral contraction the joint's plane stays plane, as linear elements can.
                let post = |id: &str, width: f64, i: usize| {
                    box_body(id, [width, width, 10.0], [-width / 2.0, -width / 2.0, 10.0 * i as f64], crate::steel_no_poisson(), size(i))
                };
                ([post("Lower", 14.0, 0), post("Upper", 10.0, 1)], ["Z_MAX", "Z_MIN"], "Z_MIN", root)
            }
        };
        let sides = [face(0, on[0]), face(1, on[1])];
        let mut job = assembly_job(
            what,
            bodies.into(),
            vec![tie("Bond", sides[main].clone(), sides[1 - main].clone())],
            0.005,
            vec![fixed_refs("Clamp", vec![face(0, clamp)])],
            vec![force_refs("Tip", vec![face(0, clamp)], [0.0, 0.0, 1.0])],
        );
        if what == "linear post" {
            job.mesh.quadratic = false;
            job.bodies.iter_mut().filter_map(|b| b.mesh.as_mut()).for_each(|m| m.quadratic = false);
        }
        (job, held)
    }

    /// The check's ratio to the true error, and when it speaks up, on `cases`: (what, exact, told).
    fn assert_told(cases: &[(String, f64, f64)], ratio: std::ops::Range<f64>) -> usize {
        for (what, off, told) in cases {
            assert!(*off < 0.01 || ratio.contains(&(told / off)), "{what}: {off} {told}");
            let warns = *told > crate::joint_check::WARN_REL;
            assert!((*off <= 0.06 || warns) && (*off >= 0.03 || !warns), "{what}: {off} {told}");
        }
        cases.iter().filter(|(_, off, _)| *off >= 0.01).count()
    }

    #[test]
    fn round_joints_match_exact_solutions_and_the_check_their_dual_errors() {
        let mut dual_errors = Vec::new();
        for (what, sizes, main, limit) in [
            ("boss", [0.0045, 0.0028], 0, 1e-3),
            ("boss", [0.0022, 0.0042], 0, 1e-3),
            ("boss", [0.0034, 0.0061], 0, 1e-3),
            ("bars", [0.0036, 0.0027], 0, 5e-3),
            ("bars", [0.0036, 0.0027], 1, 5e-3),
            ("bars", [0.0026, 0.0048], 1, 5e-3),
            ("tubes", [0.0045, 0.0026], 0, 5e-3),
            ("tubes", [0.0045, 0.0026], 1, 5e-3),
        ] {
            let (job, held) = bonded(what, sizes, main);
            for (name, field) in [("uniform", UNIFORM), ("bending", BENDING)] {
                let what = format!("{what} {sizes:?} m, main {main}, {name}");
                let known = Known::new(&job, field, held);
                let [error, component] = known.standard().unwrap();
                let ([dual, _], told) = known.dual();
                println!(
                    "{what}: von Mises {:.4}%, component {:.4}%; dual {:.2}%, check {:.2}%",
                    100.0 * error,
                    100.0 * component,
                    100.0 * dual,
                    100.0 * told
                );
                assert!(error <= limit, "{what}: {error}");
                dual_errors.push((what, dual, told));
            }
        }
        assert!(assert_told(&dual_errors, 0.85..1.25) >= 2);
    }

    #[test]
    fn the_check_tells_the_exact_error_of_cylindrical_and_linear_joints() {
        for (what, cases, fields) in [
            ("sleeve", [([0.0032, 0.0023], 0), ([0.0032, 0.0023], 1), ([0.0022, 0.0044], 0)], vec![("uniform", UNIFORM), ("across", ACROSS)]),
            ("linear post", [([0.0027, 0.0019], 0), ([0.0018, 0.0037], 0), ([0.0015, 0.0055], 0)], vec![("bending", BENDING)]),
        ] {
            let mut errors = Vec::new();
            for (sizes, main) in cases {
                let (job, held) = bonded(what, sizes, main);
                for (name, field) in &fields {
                    let known = Known::new(&job, *field, held);
                    assert!(known.standard().is_err());
                    let ([dual, _], told) = known.dual();
                    let what = format!("{what} {sizes:?} m, main {main}, {name}");
                    println!("{what}: dual {:.2}%, check {:.2}%", 100.0 * dual, 100.0 * told);
                    errors.push((what, dual, told));
                }
            }
            assert!(assert_told(&errors, 0.85..1.25) >= 2);
        }
    }

    #[test]
    fn the_check_tells_the_exact_error_between_unequal_materials() {
        let mut errors = Vec::new();
        // ν/E nearly the same on both sides, so that bending leads and the dual tie's error shows.
        for (young, poisson) in [([105e9, 150e9], [0.21, 0.31]), ([190e9, 72e9], [0.29, 0.125])] {
            for divisions in [[2, 3], [2, 5], [3, 5], [5, 4]] {
                let beam = Beam::unequal(divisions, young, poisson);
                assert!(beam.across.iter().all(|a| a.abs() > 0.05), "{:?}", beam.across);
                for main in 0..2 {
                    let what = format!("E {young:?}, nu {poisson:?}, {divisions:?}, main {main}");
                    let (off, told) = beam.dual_error(main);
                    println!("{what}: dual {:.2}%, check {:.2}%", 100.0 * off, 100.0 * told);
                    errors.push((what, off, told));
                }
            }
        }
        assert!(assert_told(&errors, 0.97..1.03) >= 8);
        assert!(errors.iter().filter(|e| e.1 > 0.03).count() >= 4);
    }

    #[test]
    fn a_soft_main_side_with_a_coarser_stiff_secondary_one_is_still_accurate() {
        // Slow to converge: the iteration stops at `ACCEPTED`.
        let beam = Beam { young: [2e9, 200e9], poisson: [0.003, 0.3], ..Beam::new([7, 3], false) };
        let e = errors("soft main side", &beam, 0, true);
        assert!(e.joint < 1e-3 && e.gauss < 1e-3 && e.u < 1e-3, "{e:?}");
    }

    #[test]
    fn a_joints_own_factor_stays_sparse_within_the_limit() {
        // The mesher numbers a face's nodes with the whole body's: in that order the factor has
        // 930 entries per node here, and twice that on half the element size.
        use crate::tied::{assembly_job, box_body, face, fixed_refs, force_refs, tie};
        let job = assembly_job(
            "plates",
            vec![
                box_body("Lower", [50.0, 50.0, 2.0], [0.0; 3], crate::steel(), Some(0.004)),
                box_body("Upper", [50.0, 50.0, 1.5], [0.0, 0.0, 2.0], crate::steel(), Some(0.002)),
            ],
            vec![tie("Plates", face(0, "Z_MAX"), face(1, "Z_MIN"))],
            0.005,
            vec![fixed_refs("Clamp", vec![face(0, "X_MIN")])],
            vec![force_refs("Tip", vec![face(1, "X_MAX")], [0.0, 0.0, 1.0])],
        );
        let prepared = crate::prepare_model(&job, &mut crate::no_progress()).unwrap();
        let joint = prepared.joints.values().next().unwrap();
        let nodes = joint.secondary.len();
        let entries = Condition::new(joint, &[], &Limits::default()).unwrap().unwrap().entries();
        println!("{nodes} secondary nodes, {entries} entries");
        assert!(nodes > 2000 && entries < 50 * nodes);
        // Beyond the study's limit the joint is left to FieldCraft, for that reason; and one
        // without a proper matrix for its own.
        let why = |joint: &Joint, max_factor_entries| Condition::new(joint, &[], &Limits { max_factor_entries, ..Limits::default() }).unwrap().err();
        assert_eq!((why(joint, entries), why(joint, entries - 1)), (None, Some(TOO_LARGE)));
        let (_, mesh, faces, _) = Beam::new([2, 3], false).model(0);
        let mut broken = joint_of(&mesh, &faces[0]);
        broken.mass.iter_mut().flatten().for_each(|(_, v)| *v = -*v);
        assert_eq!(why(&broken, usize::MAX), Some(DISTORTED));
    }
}
