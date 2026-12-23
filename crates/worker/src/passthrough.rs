//! Whether contact surfaces passed through each other.
//!
//! With large deformation FieldCraft pairs the faces of a contact again at every iteration, and
//! takes a pair deeper than [`DEPTH_FRACTION`] of the main element's thickness for surfaces that
//! face each other through a body: it drops the pair, and with it the contact force. A first
//! Newton correction that presses a body in that deep therefore loses the contact, and Newton may
//! converge with the bodies inside each other. Nothing in that result says so: the contact is
//! open. This module looks for it: a node of one contact surface that lies inside the other body,
//! deeper under its contact surface than any pair the solver keeps.
//!
//! A body that passed all the way through and out again is not seen here.

use std::collections::{BTreeMap, BTreeSet};

use fieldcraft_model::contact::ContactSurfaces;
use fieldcraft_model::{ElementFace, ElementKind, Model};
use fieldcraft_solver::StaticResult;
use fieldcraft_solver::contact::DEPTH_FRACTION;

use crate::vec3_norm;

type Vec3 = [f64; 3];

/// The contact pairs of a study with large deformation, ready to be checked.
pub struct Watch {
    /// The mesh's node labels, sorted, and their positions before the load.
    labels: Vec<u32>,
    start: Vec<Vec3>,
    pairs: Vec<Pair>,
}

/// One contact pair: its secondary nodes against the main body, and the other way round.
struct Pair {
    name: String,
    sides: [Side; 2],
}

/// A contact surface's nodes, its faces as in [`Side`], and the bodies it belongs to.
struct Surface {
    nodes: Vec<usize>,
    faces: Vec<([usize; 3], f64)>,
    bodies: BTreeSet<usize>,
}

/// The nodes of one surface, and the body they must stay out of. Indices are into [`Watch::labels`].
struct Side {
    nodes: Vec<usize>,
    /// The other surface's faces by their corners, each with the depth a pair with it is kept to.
    faces: Vec<([usize; 3], f64)>,
    /// The other body's elements by their corners.
    elements: Vec<[usize; 4]>,
}

impl Watch {
    /// The contact pairs of `model`; pairs on elements that are not tetrahedra are left out.
    pub fn new(model: &Model) -> Watch {
        let labels: Vec<u32> = model.nodes().keys().copied().collect();
        let start: Vec<Vec3> = model.nodes().values().map(|n| n.xyz).collect();
        let at = |label: &u32| labels.binary_search(label).ok();
        let mut elements = BTreeMap::new();
        let mut parts = Parts((0..labels.len()).collect());
        for (label, e) in model.elements() {
            if !matches!(e.kind, ElementKind::Tet4 | ElementKind::Tet10) {
                continue;
            }
            let nodes: Vec<usize> = e.nodes.iter().filter_map(at).collect();
            let Some(&corners) = nodes.first_chunk::<4>() else { continue };
            nodes.iter().for_each(|&n| parts.join(corners[0], n));
            elements.insert(*label, corners);
        }
        let surface = |set: &str| -> Option<Surface> {
            let (mut nodes, mut faces, mut bodies) = (BTreeSet::new(), Vec::new(), BTreeSet::new());
            for face in &model.set(set)?.faces {
                let (corners, element) = (face_corners(model, *face, &labels)?, elements.get(&face.element)?);
                let area = vec3_norm(cross(sub(start[corners[1]], start[corners[0]]), sub(start[corners[2]], start[corners[0]]))) / 2.0;
                let depth = DEPTH_FRACTION * volume(element.map(|n| start[n])) / area;
                if !(depth.is_finite() && depth > 0.0) {
                    return None;
                }
                nodes.extend(corners);
                faces.push((corners, depth));
                bodies.insert(parts.of(corners[0]));
            }
            Some(Surface { nodes: nodes.into_iter().collect(), faces, bodies })
        };
        let inside = |bodies: &BTreeSet<usize>| elements.values().filter(|c| bodies.contains(&parts.of(c[0]))).copied().collect();
        let pair = |name: &str, main: &str, secondary: &str| -> Option<Pair> {
            let (main, mut other) = (surface(main)?, surface(secondary)?);
            // A body in contact with itself is inside itself.
            if !main.bodies.is_disjoint(&other.bodies) {
                return None;
            }
            // A main node is as deep in the other body as that one is under the main surface.
            let deepest = main.faces.iter().map(|f| f.1).fold(0.0, f64::max);
            other.faces.iter_mut().for_each(|f| f.1 = deepest);
            let sides = [
                Side { nodes: other.nodes, faces: main.faces, elements: inside(&main.bodies) },
                Side { nodes: main.nodes, faces: other.faces, elements: inside(&other.bodies) },
            ];
            Some(Pair { name: name.into(), sides })
        };
        let pairs = model
            .contacts()
            .iter()
            .filter_map(|(name, c)| match &c.surfaces {
                ContactSurfaces::Pair { main, secondary } => pair(name, main, secondary),
                ContactSurfaces::General { .. } => None,
            })
            .collect();
        Watch { labels, start, pairs }
    }

    /// Whether the surfaces of a contact pair are inside each other in `res`, further than they
    /// were before the load.
    pub fn passed(&self, res: &StaticResult) -> bool {
        // The mesh's nodes are the result's, in the same order.
        if res.nodes != self.labels {
            return false;
        }
        let moved: Vec<Vec3> = self.start.iter().zip(&res.displacement).map(|(x, u)| std::array::from_fn(|k| x[k] + u[k])).collect();
        self.pairs.iter().any(|pair| {
            // A closed node is paired, however deep.
            let closed: BTreeSet<u32> = res
                .contacts
                .iter()
                .filter(|c| c.name == pair.name)
                .flat_map(|c| c.nodes.iter().zip(&c.status))
                .filter(|(_, s)| s.is_closed())
                .map(|(n, _)| *n)
                .collect();
            pair.sides.iter().any(|side| {
                let mut deep = side.deep(&moved);
                deep.retain(|&n| !closed.contains(&self.labels[n]));
                !deep.is_empty() && {
                    let before = side.deep(&self.start);
                    deep.iter().any(|n| !before.contains(n))
                }
            })
        })
    }
}

impl Side {
    /// The nodes inside the other body and out of reach of its contact faces, at positions `x`.
    fn deep(&self, x: &[Vec3]) -> Vec<usize> {
        let mut inside = self.inside(x);
        inside.retain(|&n| self.faces.iter().all(|(face, depth)| distance_beyond(x[n], face.map(|c| x[c]), *depth)));
        inside
    }

    /// The nodes inside an element of the other body.
    fn inside(&self, x: &[Vec3]) -> Vec<usize> {
        // In order along the axis they spread most on, so an element looks at few of them.
        let spread = |k: usize| {
            let (lo, hi) = self.nodes.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &n| (lo.min(x[n][k]), hi.max(x[n][k])));
            hi - lo
        };
        let axis = (0..3).max_by(|&a, &b| spread(a).total_cmp(&spread(b))).unwrap_or(0);
        let mut nodes = self.nodes.clone();
        nodes.sort_by(|&a, &b| x[a][axis].total_cmp(&x[b][axis]));
        let mut found = BTreeSet::new();
        for corners in &self.elements {
            let tet = corners.map(|c| x[c]);
            let lo: Vec3 = std::array::from_fn(|k| tet.iter().map(|p| p[k]).fold(f64::INFINITY, f64::min));
            let hi: Vec3 = std::array::from_fn(|k| tet.iter().map(|p| p[k]).fold(f64::NEG_INFINITY, f64::max));
            let from = nodes.partition_point(|&n| x[n][axis] < lo[axis]);
            for &n in nodes[from..].iter().take_while(|&&n| x[n][axis] <= hi[axis]) {
                if (0..3).all(|k| (lo[k]..=hi[k]).contains(&x[n][k])) && contains(tet, x[n]) {
                    found.insert(n);
                }
            }
        }
        found.into_iter().collect()
    }
}

/// Nodes joined into bodies by the elements they share: per node the one that leads it.
struct Parts(Vec<usize>);

impl Parts {
    fn of(&self, mut n: usize) -> usize {
        while self.0[n] != n {
            n = self.0[n];
        }
        n
    }

    fn join(&mut self, a: usize, b: usize) {
        let (a, b) = (self.shorten(a), self.shorten(b));
        self.0[a.max(b)] = a.min(b);
    }

    /// [`Self::of`], halving the path on the way.
    fn shorten(&mut self, mut n: usize) -> usize {
        while self.0[n] != n {
            self.0[n] = self.0[self.0[n]];
            n = self.0[n];
        }
        n
    }
}

/// The corners of an element's triangular face, as indices into `labels`.
fn face_corners(model: &Model, face: ElementFace, labels: &[u32]) -> Option<[usize; 3]> {
    let nodes = model.face_nodes(face)?;
    let corners: Vec<usize> = nodes.iter().take(3).filter_map(|n| labels.binary_search(n).ok()).collect();
    corners.first_chunk().copied()
}

fn sub(a: Vec3, b: Vec3) -> Vec3 {
    std::array::from_fn(|k| a[k] - b[k])
}

fn dot(a: Vec3, b: Vec3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: Vec3, b: Vec3) -> Vec3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn volume([a, b, c, d]: [Vec3; 4]) -> f64 {
    (dot(sub(b, a), cross(sub(c, a), sub(d, a))) / 6.0).abs()
}

/// Whether `p` lies in a tetrahedron or on its surface: on the same side of every face as the
/// corner across from it.
fn contains(tet: [Vec3; 4], p: Vec3) -> bool {
    (0..4).all(|i| {
        let [a, b, c] = [1, 2, 3].map(|k| tet[(i + k) % 4]);
        let n = cross(sub(b, a), sub(c, a));
        dot(n, sub(p, a)) * dot(n, sub(tet[i], a)) >= 0.0
    })
}

/// Whether `p` is further than `reach` from every point of the triangle.
fn distance_beyond(p: Vec3, triangle: [Vec3; 3], reach: f64) -> bool {
    // Outside the triangle's box by that much, which most are, it is.
    let clear = (0..3).any(|k| {
        let (lo, hi) = triangle.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), c| (lo.min(c[k]), hi.max(c[k])));
        p[k] < lo - reach || p[k] > hi + reach
    });
    clear || distance(p, triangle) > reach
}

/// The distance of `p` from a triangle: from its plane where it is over the triangle, from the
/// nearest edge where it is not.
fn distance(p: Vec3, [a, b, c]: [Vec3; 3]) -> f64 {
    let n = cross(sub(b, a), sub(c, a));
    let over = [(a, b), (b, c), (c, a)].iter().all(|&(s, e)| dot(cross(sub(e, s), sub(p, s)), n) >= 0.0);
    let size = dot(n, n).sqrt();
    if over && size > 0.0 {
        return (dot(sub(p, a), n) / size).abs();
    }
    let from_edge = |(s, e): (Vec3, Vec3)| {
        let (along, to) = (sub(e, s), sub(p, s));
        let length = dot(along, along);
        let t = if length > 0.0 { (dot(to, along) / length).clamp(0.0, 1.0) } else { 0.0 };
        vec3_norm(std::array::from_fn(|k| to[k] - t * along[k]))
    };
    [(a, b), (b, c), (c, a)].map(from_edge).into_iter().fold(f64::INFINITY, f64::min)
}

#[cfg(test)]
mod tests {
    use super::*;

    const TRIANGLE: [Vec3; 3] = [[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];

    #[test]
    fn distances_from_a_triangle() {
        for (p, want) in [([0.25, 0.25, -0.5], 0.5), ([0.25, -0.3, 0.4], 0.5), ([1.0, 1.0, 0.0], 0.5f64.sqrt()), ([-3.0, -4.0, 0.0], 5.0)] {
            assert!((distance(p, TRIANGLE) - want).abs() < 1e-15, "{p:?}");
            assert!(!distance_beyond(p, TRIANGLE, want + 1e-9) && distance_beyond(p, TRIANGLE, want - 1e-9), "{p:?}");
        }
        // A face with no area has edges only.
        assert_eq!(distance([0.0, 2.0, 0.0], [[0.0; 3], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]), 2.0);
    }

    #[test]
    fn a_tetrahedron_contains_its_inside_either_way_round() {
        for tet in [[[0.0; 3], TRIANGLE[1], TRIANGLE[2], [0.0, 0.0, 1.0]], [[0.0; 3], TRIANGLE[2], TRIANGLE[1], [0.0, 0.0, 1.0]]] {
            assert!(contains(tet, [0.1, 0.1, 0.1]) && contains(tet, [0.0; 3]));
            assert!(!contains(tet, [0.5, 0.5, 0.5]) && !contains(tet, [0.1, 0.1, -0.1]));
            assert!((volume(tet) - 1.0 / 6.0).abs() < 1e-15);
        }
    }

    #[test]
    fn joined_nodes_are_one_part() {
        let mut parts = Parts((0..6).collect());
        for (a, b) in [(4, 5), (1, 2), (5, 2)] {
            parts.join(a, b);
        }
        assert!([2, 4, 5].iter().all(|&n| parts.of(n) == 1) && parts.of(3) == 3 && parts.of(0) == 0);
    }

    #[test]
    fn a_body_inside_another_without_contact_is_found() {
        use crate::nonlinear::contact_blocks_job;
        use fieldcraft_solver::contact::Status;
        // A 12 mm block against the middle of a 20 mm one, moved into it by hand.
        let mut job = contact_blocks_job("watch", Some(1.0), None);
        let steel = job.bodies[0].material.clone();
        job.bodies[1] = crate::tied::box_body("B", [12.0; 3], [20.0, 4.0, 4.0], steel, Some(0.005));
        let prepared = crate::prepare_model(&job, &mut crate::no_progress()).expect("prepare");
        let watch = Watch::new(&prepared.model);
        assert_eq!(watch.pairs.len(), 1);
        let mut res = fieldcraft_solver::solve_nonlinear(&prepared.model, None, &fieldcraft_solver::Limits::default()).expect("solve");
        assert!(!watch.passed(&res));
        let still = res.displacement.clone();
        // The solver keeps a pair half of a 5 mm element deep: a millimetre or so.
        for (depth, closed, passed) in [(-1e-3, false, false), (1e-4, false, false), (3e-3, false, true), (1e-4, true, false), (8e-3, false, true)] {
            for ((u, was), x) in res.displacement.iter_mut().zip(&still).zip(&watch.start) {
                *u = *was;
                // Block A ends at 20 mm; the nodes on the face belong to either.
                u[0] -= if x[0] > 0.02 + 1e-9 { depth } else { 0.0 };
            }
            let on_b: BTreeSet<usize> = watch.pairs[0].sides[0].nodes.iter().copied().collect();
            on_b.iter().for_each(|&n| res.displacement[n][0] = still[n][0] - depth);
            for status in res.contacts.iter_mut().flat_map(|c| &mut c.status) {
                *status = if closed { Status::Stick } else { Status::Open };
            }
            assert_eq!(watch.passed(&res), passed, "{depth} m, closed {closed}");
        }
    }
}
