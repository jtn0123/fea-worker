//! Whether contact surfaces passed through each other.
//!
//! With large deformation FieldCraft pairs the faces of a contact again at every iteration, and
//! takes a pair deeper than [`DEPTH_FRACTION`] of the main element's thickness for surfaces that
//! face each other through a body: it drops the pair, and with it the contact force. A first
//! Newton correction that presses a body in that deep therefore loses the contact, and Newton may
//! converge with the bodies inside each other. Nothing in that result says so: the contact is
//! open. This module looks at every converged increment for
//!
//! - a node of one contact surface that lies inside the other body, deeper under its contact
//!   surface than any pair the solver keeps ([`Watch::passed`]), and
//! - where the whole contact is open at the end, a node whose way since the increment before went
//!   through the other contact surface from its front to well behind it: a thin body may be
//!   behind it altogether.
//!
//! Elements are taken by their corners. A curved face lies off its corners' triangle by up to the
//! offset of its mid-side nodes, so a node that close to one does not count as inside. Bodies may
//! also touch on faces that are not in the contact, where round-off puts a node on either side:
//! one no deeper than [`TOUCH`] under any face on the body's outside only touches it. The load may
//! press it in that far with no force against it, which [`Watch::unsupported`] tells.
//!
//! **Not seen:** a node that is this deep before the load ([`Watch::overlapping`] names such
//! contacts), a thin body passed by part of a contact while the rest of it holds, and bodies
//! whose edges cross without a node of either inside the other.

use std::collections::{BTreeMap, BTreeSet};

use fieldcraft_fem::contact::{Aabb, Grid, bounds};
use fieldcraft_model::contact::ContactSurfaces;
use fieldcraft_model::{ElementFace, ElementKind, Model};
use fieldcraft_solver::contact::{ContactResult, DEPTH_FRACTION};
use fieldcraft_solver::{Error, StaticResult};

use crate::vec3_norm;

type Vec3 = [f64; 3];

/// A node this far under a face on the outside of a body, over the thickness V/A of the element
/// under the face, touches the body and is not in it. That is a tenth of the depth at which the
/// solver drops a pair. A contact face itself gives way by p V/A / (30 G) under a pressure p (the
/// solver's penalty), which is less for every pressure below 1.5 times the shear modulus G.
const TOUCH: f64 = 0.05;
/// The same over the face's longest edge, for an element that is all but flat.
const LEAST_TOUCH: f64 = 1e-6;
/// The part of the depth that still counts as touching up to which nothing is said of a node
/// pressed into a face that is not in its contact: a thousandth of V/A.
const UNSAID: f64 = 0.02;

/// The contact pairs of a study with large deformation, ready to be checked. Nodes are indices
/// into `labels` throughout.
pub struct Watch {
    /// The labels of the elements' nodes, sorted, and their positions before the load. A mesh may
    /// have nodes of no element, which the solver leaves out of its results.
    labels: Vec<u32>,
    start: Vec<Vec3>,
    /// Every body with a contact surface. The pairs share them.
    bodies: Vec<Body>,
    pairs: Vec<Pair>,
    /// The contacts that cannot be checked.
    unwatched: Vec<String>,
    /// For tests of what follows: the first contact counts as passed in every state with a larger
    /// displacement (m).
    #[cfg(test)]
    pub lost_above: f64,
}

/// The elements of a body.
#[derive(Default)]
struct Body {
    /// Their corners.
    elements: Vec<[u32; 4]>,
    /// The faces on its outside, contact surface or not. Their `depth` is the one up to which a
    /// node touches the body ([`TOUCH`]).
    outside: Vec<Face>,
}

/// One contact pair: its secondary nodes against the main body, and the other way round.
struct Pair {
    /// Its name in the model, and the one the user gave it.
    name: String,
    shown: String,
    /// The secondary nodes in label order, as the solver reports them, corners or not.
    sides: [Side; 2],
}

/// The nodes of one contact surface, and the surface and bodies they must stay out of.
struct Side {
    nodes: Vec<usize>,
    faces: Vec<Face>,
    /// Indices into [`Watch::bodies`].
    bodies: Vec<usize>,
    /// The nodes that are deep in the other body before the load.
    deep_before: Vec<usize>,
}

/// A triangular face of a contact surface.
#[derive(Clone, Copy)]
struct Face {
    corners: [usize; 3],
    /// The mid-side nodes of a quadratic element.
    middles: Option<[usize; 3]>,
    /// The element's corner across from the face: the body is on that side.
    behind: usize,
    /// How deep a node under it still belongs to it: for a contact surface, how deep the solver
    /// keeps a pair.
    depth: f64,
}

/// A contact surface's nodes and faces, and the bodies it belongs to.
struct Surface {
    nodes: Vec<usize>,
    faces: Vec<Face>,
    bodies: BTreeSet<usize>,
}

impl Watch {
    /// The contact pairs of `model`. General contact, and surfaces on elements other than
    /// tetrahedra, cannot be checked ([`Watch::unwatched`]). `names` has the user's names of the
    /// contacts, which the reports use, by those in the model.
    pub fn new(model: &Model, names: &[(String, String)]) -> Result<Watch, Error> {
        let shown = |name: &String| names.iter().find(|(own, _)| own == name).map_or(name, |(_, shown)| shown).clone();
        let mut labels: Vec<u32> = model.elements().values().flat_map(|e| &e.nodes).copied().collect();
        labels.sort_unstable();
        labels.dedup();
        let start: Option<Vec<Vec3>> = labels.iter().map(|label| model.nodes().get(label).map(|n| n.xyz)).collect();
        let start = start.ok_or_else(|| Error::Internal("an element with a node that is not in the mesh".into()))?;
        let at = |label: &u32| labels.binary_search(label).ok();
        let mut parts = Parts((0..labels.len()).collect());
        for e in model.elements().values() {
            let mut nodes = e.nodes.iter().filter_map(at);
            if let Some(first) = nodes.next() {
                nodes.for_each(|n| parts.join(first, n));
            }
        }
        let surface = |set: &str| -> Option<Surface> {
            let (mut nodes, mut faces, mut bodies) = (BTreeSet::new(), Vec::new(), BTreeSet::new());
            for face in model.set(set).into_iter().flat_map(|s| &s.faces) {
                let (face, tet) = read_face(model, *face, &labels)?;
                nodes.extend(face.corners);
                bodies.insert(parts.of(face.corners[0]));
                let depth = DEPTH_FRACTION * face.thickness(tet, &start);
                // Nothing can be in contact with a face of no area.
                if depth.is_finite() && depth > 0.0 {
                    faces.push(Face { depth, ..face });
                }
            }
            Some(Surface { nodes: nodes.into_iter().collect(), faces, bodies })
        };
        let (mut surfaces, mut unwatched) = (Vec::new(), Vec::new());
        for (name, contact) in model.contacts() {
            let both = match &contact.surfaces {
                ContactSurfaces::Pair { main, secondary } => surface(main).zip(surface(secondary)),
                ContactSurfaces::General { .. } => None,
            };
            match both {
                Some((main, secondary)) => surfaces.push((name, main, secondary)),
                None => unwatched.push(shown(name)),
            }
        }

        let index: BTreeMap<usize, usize> =
            surfaces.iter().flat_map(|(_, m, s)| m.bodies.iter().chain(&s.bodies)).copied().collect::<BTreeSet<_>>().into_iter().zip(0..).collect();
        let mut bodies: Vec<Body> = index.iter().map(|_| Body::default()).collect();
        // Every face of the bodies' elements: its body, sorted corners, element and place in it.
        let mut faces: Vec<(usize, [u32; 3], &[u32], usize)> = Vec::new();
        for e in model.elements().values().filter(|e| matches!(e.kind, ElementKind::Tet4 | ElementKind::Tet10)) {
            let Some(tet) = corners(&e.nodes, &labels) else { continue };
            let Some(&b) = index.get(&parts.of(tet[0])) else { continue };
            let Some(body) = bodies.get_mut(b) else { continue };
            let [Ok(p), Ok(q), Ok(r), Ok(s)] = tet.map(u32::try_from) else { return Err(Error::Internal("too many nodes".into())) };
            let tet = [p, q, r, s];
            body.elements.push(tet);
            for (behind, across) in ACROSS.iter().enumerate() {
                let mut key = across.map(|k| tet[k]);
                key.sort_unstable();
                faces.push((b, key, &e.nodes, behind));
            }
        }
        // Two elements share a face inside the body.
        faces.sort_unstable();
        for same in faces.chunk_by(|a, b| (a.0, a.1) == (b.0, b.1)) {
            if let [(b, _, nodes, behind)] = same
                && let Some((face, body)) = outer_face(nodes, *behind, &labels, &start).zip(bodies.get_mut(*b))
            {
                body.outside.push(face);
            }
        }
        let side = |nodes: Vec<usize>, other: Vec<Face>, inside: &BTreeSet<usize>| Side {
            nodes,
            faces: other,
            bodies: inside.iter().filter_map(|b| index.get(b)).copied().collect(),
            deep_before: Vec::new(),
        };
        let pairs = surfaces
            .into_iter()
            .map(|(name, main, mut other)| {
                // A main node is as deep in the other body as that one is under the main surface.
                let deepest = main.faces.iter().map(|f| f.depth).fold(0.0, f64::max);
                other.faces.iter_mut().for_each(|f| f.depth = deepest);
                Pair {
                    name: name.clone(),
                    shown: shown(name),
                    sides: [side(other.nodes, main.faces, &main.bodies), side(main.nodes, other.faces, &other.bodies)],
                }
            })
            .collect();
        let mut watch = Watch {
            labels,
            start,
            bodies,
            pairs,
            unwatched,
            #[cfg(test)]
            lost_above: f64::INFINITY,
        };
        let before = watch.deep(&watch.start, &vec![BTreeSet::new(); watch.pairs.len()], 1.0);
        for (side, deep) in watch.pairs.iter_mut().flat_map(|p| &mut p.sides).zip(before) {
            side.deep_before = deep;
        }
        Ok(watch)
    }

    /// The contacts whose parts overlap before the load where the solver does not look for contact
    /// (too deep, or under a face that is not in it), so those nodes carry none and are not watched.
    pub fn overlapping(&self) -> impl Iterator<Item = &str> {
        self.pairs.iter().filter(|p| p.sides.iter().any(|s| !s.deep_before.is_empty())).map(|p| p.shown.as_str())
    }

    /// The contacts one of whose surfaces the load has pressed into a face that is not in the
    /// contact, by less than counts as inside: no force resists it there.
    pub fn unsupported(&self, res: &StaticResult) -> Result<Vec<&str>, Error> {
        let x = self.moved(&res.nodes, &res.displacement)?;
        let closed: Vec<BTreeSet<usize>> = self.pairs.iter().map(|p| self.closed(p, &res.contacts)).collect();
        let deep = self.deep(&x, &closed, UNSAID);
        let mut sides = deep.iter();
        let pressed = |p: &&Pair| {
            p.sides.iter().zip(sides.by_ref()).fold(false, |any, (s, deep)| any | deep.iter().any(|n| s.deep_before.binary_search(n).is_err()))
        };
        Ok(self.pairs.iter().filter(pressed).map(|p| p.shown.as_str()).collect())
    }

    /// The contacts that cannot be checked.
    pub fn unwatched(&self) -> &[String] {
        &self.unwatched
    }

    /// The name of a contact whose surfaces are inside each other in `res`, or passed through
    /// each other, at the end or at an increment before it.
    pub fn passed(&self, res: &StaticResult) -> Result<Option<&str>, Error> {
        #[cfg(test)]
        if res.displacement.iter().any(|u| vec3_norm(*u) > self.lost_above) {
            return Ok(self.pairs.first().map(|p| p.shown.as_str()));
        }
        let frames = res.nonlinear.iter().flat_map(|h| &h.frames);
        let mut before: Option<Vec<Vec3>> = None;
        // The solver may stop keeping frames, so the end counts on its own (twice does no harm).
        for (moves, contacts) in frames.map(|f| (&f.displacement, f.contacts.as_slice())).chain([(&res.displacement, res.contacts.as_slice())]) {
            let x = self.moved(&res.nodes, moves)?;
            // A frame without contacts is the state before the first load, or one too many to keep.
            if !contacts.is_empty()
                && let Some(name) = self.inside(&x, contacts)
            {
                return Ok(Some(name));
            }
            if let Some(before) = &before
                && let Some(name) = self.crossed(before, &x, &res.contacts)
            {
                return Ok(Some(name));
            }
            before = Some(x);
        }
        Ok(None)
    }

    /// The positions of the mesh's nodes, moved by `moves` of `nodes`.
    fn moved(&self, nodes: &[u32], moves: &[Vec3]) -> Result<Vec<Vec3>, Error> {
        let add = |x: &Vec3, u: &Vec3| std::array::from_fn(|k| x[k] + u[k]);
        if nodes == self.labels && moves.len() == nodes.len() {
            return Ok(self.start.iter().zip(moves).map(|(x, u)| add(x, u)).collect());
        }
        let find = |label: &u32| nodes.binary_search(label).ok().and_then(|i| moves.get(i));
        let moved = self.labels.iter().zip(&self.start).map(|(label, x)| Some(add(x, find(label)?))).collect::<Option<_>>();
        moved.ok_or_else(|| Error::Internal("a result without the motion of every node".into()))
    }

    /// A contact with a node deep inside the other body at positions `x`.
    fn inside(&self, x: &[Vec3], contacts: &[ContactResult]) -> Option<&str> {
        let closed: Vec<BTreeSet<usize>> = self.pairs.iter().map(|p| self.closed(p, contacts)).collect();
        let deep = self.deep(x, &closed, 1.0);
        let sides = self.pairs.iter().flat_map(|p| p.sides.iter().map(move |s| (p, s)));
        sides.zip(deep).find(|((_, side), deep)| deep.iter().any(|n| side.deep_before.binary_search(n).is_err())).map(|((p, _), _)| p.shown.as_str())
    }

    /// The closed secondary nodes of `pair`.
    fn closed(&self, pair: &Pair, contacts: &[ContactResult]) -> BTreeSet<usize> {
        let results = contacts.iter().filter(|c| c.name == pair.name);
        let closed = results.flat_map(|c| c.nodes.iter().zip(&c.status)).filter(|(_, s)| s.is_closed());
        closed.filter_map(|(n, _)| self.labels.binary_search(n).ok()).collect()
    }

    /// Per side of every pair: its nodes inside the other body and out of reach of its contact
    /// faces, at positions `x`. `closed` has the closed secondary nodes of every pair. A node under
    /// another face touches the body up to `part` of that face's depth.
    fn deep(&self, x: &[Vec3], closed: &[BTreeSet<usize>], part: f64) -> Vec<Vec<usize>> {
        let mut far: Vec<(Vec<usize>, &Side)> = Vec::new();
        for (pair, closed) in self.pairs.iter().zip(closed) {
            let [secondary, main] = &pair.sides;
            // A closed node is paired, however deep.
            let mut nodes = secondary.nodes.clone();
            nodes.retain(|n| !closed.contains(n));
            far.push((secondary.out_of_reach(nodes, x, &BTreeSet::new()), secondary));
            far.push((main.out_of_reach(main.nodes.clone(), x, closed), main));
        }
        let mut asked = vec![Vec::new(); self.bodies.len()];
        for (nodes, side) in &far {
            for &b in &side.bodies {
                asked[b].extend(nodes);
            }
        }
        let inside: Vec<BTreeSet<usize>> = self.bodies.iter().zip(asked).map(|(body, nodes)| body.inside(nodes, x, part)).collect();
        far.into_iter()
            .map(|(mut nodes, side)| {
                nodes.retain(|n| side.bodies.iter().filter_map(|&b| inside.get(b)).any(|found| found.contains(n)));
                nodes
            })
            .collect()
    }

    /// A contact that is open altogether at the end (`contacts`), and one of whose nodes went
    /// through the other surface between positions `from` and `to`.
    fn crossed(&self, from: &[Vec3], to: &[Vec3], contacts: &[ContactResult]) -> Option<&str> {
        let open = |p: &&Pair| contacts.iter().any(|c| c.name == p.name && c.closed() == 0);
        self.pairs.iter().filter(open).find(|p| p.sides.iter().any(|s| s.crossed(from, to))).map(|p| p.shown.as_str())
    }
}

impl Body {
    /// Those of `nodes` inside it at positions `x` that do not only touch it, which they do up to
    /// `part` of the depth of its faces. In a contact of a body with itself the nodes are its own:
    /// their own faces are no others they could touch.
    fn inside(&self, nodes: Vec<usize>, x: &[Vec3], part: f64) -> BTreeSet<usize> {
        let mut found = nodes_inside(&self.elements, nodes, x);
        if found.is_empty() {
            return found;
        }
        let reach: Vec<f64> = self.outside.iter().map(|f| Face { depth: part * f.depth, ..*f }.reach(x)).collect();
        let grid = FaceGrid::new(&self.outside, reach, x);
        found.retain(|&n| !grid.near(n, x, |f| !f.corners.contains(&n)));
        found
    }
}

impl Face {
    fn at(&self, x: &[Vec3]) -> [Vec3; 3] {
        self.corners.map(|n| x[n])
    }

    /// The thickness V/A of its element, whose corners are `tet`.
    fn thickness(&self, tet: [usize; 4], x: &[Vec3]) -> f64 {
        let [a, b, c] = self.at(x);
        volume(tet.map(|n| x[n])) / (vec3_norm(cross(sub(b, a), sub(c, a))) / 2.0)
    }

    /// How far from its corners' triangle a node that belongs to it may be: its depth, and how far a curved face lies off the triangle (no further than 4/3 of its largest mid-side
    /// offset, which is what the shape functions give at its middle).
    fn reach(&self, x: &[Vec3]) -> f64 {
        let Some(middles) = self.middles else { return self.depth };
        let [a, b, c] = self.at(x);
        let offset = |(m, p, q): (usize, Vec3, Vec3)| vec3_norm(std::array::from_fn(|k| x[m][k] - 0.5 * (p[k] + q[k])));
        self.depth + 4.0 / 3.0 * [(middles[0], a, b), (middles[1], b, c), (middles[2], c, a)].map(offset).into_iter().fold(0.0, f64::max)
    }

    /// Its longest edge.
    fn size(&self, x: &[Vec3]) -> f64 {
        let [a, b, c] = self.at(x);
        [sub(b, a), sub(c, b), sub(a, c)].map(vec3_norm).into_iter().fold(0.0, f64::max)
    }

    /// The height of `p` over its plane, negative on the body's side.
    fn height(&self, x: &[Vec3], p: Vec3) -> f64 {
        let [a, b, c] = self.at(x);
        let n = cross(sub(b, a), sub(c, a));
        let size = vec3_norm(n);
        if size > 0.0 { -dot(n, sub(p, a)) / size * dot(n, sub(x[self.behind], a)).signum() } else { 0.0 }
    }
}

/// Faces with how far each reaches, sorted by place.
struct FaceGrid<'a> {
    faces: &'a [Face],
    reach: Vec<f64>,
    grid: Grid,
}

impl FaceGrid<'_> {
    fn new<'a>(faces: &'a [Face], reach: Vec<f64>, x: &[Vec3]) -> FaceGrid<'a> {
        let boxes: Vec<Aabb> = faces.iter().zip(&reach).map(|(f, r)| bounds(&f.at(x), *r)).collect();
        FaceGrid { faces, reach, grid: Grid::new(&boxes, 4 * boxes.len() + 64) }
    }

    /// Whether node `n` is in reach of one of the faces that `counts`.
    fn near(&self, n: usize, x: &[Vec3], counts: impl Fn(&Face) -> bool) -> bool {
        let faces = self.grid.candidates(x[n]).iter().filter_map(|&i| self.faces.get(i as usize).zip(self.reach.get(i as usize)));
        faces.filter(|(f, _)| counts(f)).any(|(f, r)| distance(x[n], f.at(x)) <= *r)
    }
}

impl Side {
    /// Those of `nodes` that no face reaches. A face with a node in `closed` works, so nodes
    /// within its size of it are not lost: a mesh finer than the face's own may dent it locally.
    fn out_of_reach(&self, mut nodes: Vec<usize>, x: &[Vec3], closed: &BTreeSet<usize>) -> Vec<usize> {
        let works = |f: &Face| f.corners.iter().any(|n| closed.contains(n));
        let reach: Vec<f64> = self.faces.iter().map(|f| if works(f) { f.reach(x).max(f.size(x)) } else { f.reach(x) }).collect();
        let grid = FaceGrid::new(&self.faces, reach, x);
        nodes.retain(|&n| !grid.near(n, x, |_| true));
        nodes
    }

    /// Whether a node went from the front of a face through it to further behind it than the
    /// solver keeps a pair, both moving straight from `from` to `to`.
    fn crossed(&self, from: &[Vec3], to: &[Vec3]) -> bool {
        let boxes: Vec<Aabb> = self.faces.iter().map(|f| bounds(&[f.at(from), f.at(to)].concat(), 0.0)).collect();
        let grid = Grid::new(&boxes, 4 * boxes.len() + 64);
        let mut candidates = Vec::new();
        self.nodes.iter().filter(|n| self.deep_before.binary_search(n).is_err()).any(|&n| {
            grid.candidates_in(&bounds(&[from[n], to[n]], 0.0), &mut candidates);
            candidates.iter().filter_map(|&i| self.faces.get(i as usize)).any(|f| {
                let (h0, h1) = (f.height(from, from[n]), f.height(to, to[n]));
                if h0 < -f.reach(from) || h1 >= -f.reach(to) {
                    return false;
                }
                let t = (h0 / (h0 - h1)).max(0.0);
                let between = |i: usize| -> Vec3 { std::array::from_fn(|k| (1.0 - t) * from[i][k] + t * to[i][k]) };
                over(between(n), f.corners.map(between))
            })
        })
    }
}

/// The nodes of `nodes` that lie inside one of `elements` they do not belong to, at positions `x`.
fn nodes_inside(elements: &[[u32; 4]], mut nodes: Vec<usize>, x: &[Vec3]) -> BTreeSet<usize> {
    let mut found = BTreeSet::new();
    nodes.sort_unstable();
    nodes.dedup();
    if nodes.is_empty() {
        return found;
    }
    let points: Vec<Vec3> = nodes.iter().map(|&n| x[n]).collect();
    let all = bounds(&points, 0.0);
    let boxes: Vec<Aabb> = points.iter().map(|&p| [p, p]).collect();
    // Points alone would make the cells far too small; about two to a cell is plenty.
    let grid = Grid::new(&boxes, nodes.len() / 2 + 1);
    let mut candidates = Vec::new();
    for corners in elements {
        let corners = corners.map(|c| c as usize);
        let tet = corners.map(|c| x[c]);
        let room = bounds(&tet, 0.0);
        if (0..3).any(|k| room[1][k] < all[0][k] || room[0][k] > all[1][k]) {
            continue;
        }
        grid.candidates_in(&room, &mut candidates);
        for n in candidates.iter().filter_map(|&i| nodes.get(i as usize)) {
            if !corners.contains(n) && (0..3).all(|k| (room[0][k]..=room[1][k]).contains(&x[*n][k])) && contains(tet, x[*n]) {
                found.insert(*n);
            }
        }
    }
    found
}

/// The faces of a tetrahedron: the corners across from each corner.
const ACROSS: [[usize; 3]; 4] = [[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]];

/// The face of the tetrahedron with `nodes` across from its corner `behind`, on the outside of its
/// body, with the depth up to which a node touches it.
fn outer_face(nodes: &[u32], behind: usize, labels: &[u32], x: &[Vec3]) -> Option<Face> {
    let at = |i: usize| nodes.get(i).and_then(|n| labels.binary_search(n).ok());
    let tet = corners(nodes, labels)?;
    let [a, b, c] = *ACROSS.get(behind)?;
    let middle = |a: usize, b: usize| match (a.min(b), a.max(b)) {
        (0, 1) => at(4),
        (1, 2) => at(5),
        (0, 2) => at(6),
        (0, 3) => at(7),
        (1, 3) => at(8),
        _ => at(9),
    };
    let middles = middle(a, b).zip(middle(b, c)).zip(middle(c, a)).map(|((p, q), r)| [p, q, r]);
    let face = Face { corners: [tet[a], tet[b], tet[c]], middles, behind: *tet.get(behind)?, depth: 0.0 };
    // A face without area says nothing of its element's thickness.
    let (size, touch) = (face.size(x), TOUCH * face.thickness(tet, x));
    let depth = if touch.is_finite() { touch.clamp(LEAST_TOUCH * size, size) } else { LEAST_TOUCH * size };
    Some(Face { depth, ..face })
}

/// The corners of a tetrahedron with `nodes`, as indices into `labels`.
fn corners(nodes: &[u32], labels: &[u32]) -> Option<[usize; 4]> {
    let &[a, b, c, d] = nodes.first_chunk::<4>()?;
    let at = |n: u32| labels.binary_search(&n).ok();
    Some([at(a)?, at(b)?, at(c)?, at(d)?])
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

/// A face of a tetrahedron (its depth still to be set) and the element's corners; `None` for
/// other elements.
fn read_face(model: &Model, face: ElementFace, labels: &[u32]) -> Option<(Face, [usize; 4])> {
    let element = model.elements().get(&face.element).filter(|e| matches!(e.kind, ElementKind::Tet4 | ElementKind::Tet10))?;
    let at = |nodes: &[u32]| -> Vec<usize> { nodes.iter().filter_map(|n| labels.binary_search(n).ok()).collect() };
    let nodes = at(&model.face_nodes(face)?);
    let corners = *nodes.first_chunk::<3>()?;
    let tet = self::corners(&element.nodes, labels)?;
    let behind = tet.into_iter().find(|n| !corners.contains(n))?;
    Some((Face { corners, middles: nodes.get(3..6).and_then(|m| m.first_chunk().copied()), behind, depth: 0.0 }, tet))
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
/// corner across from it. Nothing is inside a flat one.
fn contains(tet: [Vec3; 4], p: Vec3) -> bool {
    (0..4).all(|i| {
        let [a, b, c] = [1, 2, 3].map(|k| tet[(i + k) % 4]);
        let n = cross(sub(b, a), sub(c, a));
        let height = dot(n, sub(tet[i], a));
        height != 0.0 && dot(n, sub(p, a)) * height >= 0.0
    })
}

/// Whether `p` is over or under a triangle, or on its edge.
fn over(p: Vec3, [a, b, c]: [Vec3; 3]) -> bool {
    let n = cross(sub(b, a), sub(c, a));
    [(a, b), (b, c), (c, a)].iter().all(|&(s, e)| dot(cross(sub(e, s), sub(p, s)), n) >= 0.0)
}

/// The distance of `p` from a triangle: from its plane where it is over the triangle, from the
/// nearest edge where it is not.
fn distance(p: Vec3, [a, b, c]: [Vec3; 3]) -> f64 {
    let n = cross(sub(b, a), sub(c, a));
    let size = vec3_norm(n);
    if over(p, [a, b, c]) && size > 0.0 {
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
    fn nodes_inside_elements_are_found_but_not_their_own() {
        let mut x: Vec<Vec3> = TRIANGLE.to_vec();
        x.extend([[0.0, 0.0, 1.0], [0.1, 0.1, 0.1], [0.5, 0.5, 0.5], [2.0, 2.0, 2.0]]);
        // The second element, a flat one, has the node in the first as a corner, as a body that
        // folds may have.
        let elements = [[0, 1, 2, 3], [4, 5, 6, 0]];
        assert_eq!(nodes_inside(&elements, (0..7).collect(), &x), BTreeSet::from([4]));
        assert!(nodes_inside(&elements[1..], (0..7).collect(), &x).is_empty() && nodes_inside(&elements, Vec::new(), &x).is_empty());
    }

    /// Two boxes (corner and size, mm) of 5 mm elements, `sizes` (m) where given, in contact at
    /// A's `X_MAX` and B's `X_MIN`.
    fn boxes(a: [Vec3; 2], b: [Vec3; 2], sizes: [f64; 2]) -> Model {
        pressed_boxes(a, b, sizes, 1.0)
    }

    /// The same with the force (N) that presses B into A.
    fn pressed_boxes(a: [Vec3; 2], b: [Vec3; 2], sizes: [f64; 2], push_n: f64) -> Model {
        let mut job = crate::nonlinear::contact_blocks_job("watch", Some(push_n), None);
        let steel = job.bodies[0].material.clone();
        for (body, (id, ([at, size], mesh))) in job.bodies.iter_mut().zip(["A", "B"].into_iter().zip([a, b].into_iter().zip(sizes))) {
            *body = crate::tied::box_body(id, size, at, steel.clone(), Some(mesh));
        }
        crate::prepare_model(&job, &mut crate::no_progress()).expect("prepare").model
    }

    fn solved(model: &Model) -> StaticResult {
        fieldcraft_solver::solve_nonlinear(model, None, &fieldcraft_solver::Limits::default()).expect("solve")
    }

    /// Per node index: whether it belongs to body B.
    fn on_b(watch: &Watch) -> Vec<bool> {
        let mut found = vec![false; watch.labels.len()];
        let secondary = &watch.pairs[0].sides[0];
        let b = watch.pairs[0].sides[1].bodies[0];
        watch.bodies[b].elements.iter().flatten().for_each(|&n| found[n as usize] = true);
        assert!(secondary.nodes.iter().all(|&n| found[n]) && found.contains(&false));
        found
    }

    #[test]
    fn a_body_inside_another_without_contact_is_found() {
        use fieldcraft_solver::contact::Status;
        // A 12 mm block against the middle of a 20 mm one, moved into it by hand.
        let model = boxes([[0.0; 3], [20.0; 3]], [[20.0, 4.0, 4.0], [12.0; 3]], [0.005; 2]);
        let named = Watch::new(&model, &[]).expect("watch").pairs[0].name.clone();
        let watch = Watch::new(&model, &[(named, "Blocks".into())]).expect("watch");
        assert!(watch.pairs.len() == 1 && watch.unwatched().is_empty() && watch.overlapping().next().is_none());
        let mut res = solved(&model);
        let name = "Blocks";
        assert_eq!(watch.passed(&res).expect("passed"), None);
        let still = res.displacement.clone();
        let b = on_b(&watch);
        let push = |to: &mut Vec<Vec3>, depth: f64| {
            for ((u, was), b) in to.iter_mut().zip(&still).zip(&b) {
                *u = *was;
                u[0] -= if *b { depth } else { 0.0 };
            }
        };
        // The solver keeps a pair half of a 5 mm element deep: a millimetre or so. A body that
        // lifts off passed nothing.
        for (depth, closed, passed) in
            [(-1e-3, false, false), (-0.05, false, false), (1e-4, false, false), (3e-3, false, true), (1e-4, true, false), (8e-3, false, true)]
        {
            push(&mut res.displacement, depth);
            for status in res.contacts.iter_mut().flat_map(|c| &mut c.status) {
                *status = if closed { Status::Stick } else { Status::Open };
            }
            let want = passed.then_some(name);
            assert_eq!(watch.passed(&res).expect("passed"), want, "{depth} m, closed {closed}");
        }
        // An increment on the way counts as much as the end.
        push(&mut res.displacement, 0.0);
        let frame = res.nonlinear.as_mut().and_then(|h| h.frames.last_mut()).expect("a frame");
        push(&mut frame.displacement, 3e-3);
        frame.contacts.iter_mut().flat_map(|c| &mut c.status).for_each(|s| *s = Status::Open);
        assert_eq!(watch.passed(&res).expect("passed"), Some(name));
        // A result that does not fit the mesh is an error, not a pass.
        res.nodes.pop();
        res.displacement.pop();
        res.nonlinear = None;
        assert!(watch.passed(&res).is_err());
    }

    #[test]
    fn a_thin_plate_beyond_another_passed_through_it() {
        use fieldcraft_solver::contact::Status;
        // Two 1 mm plates. Once one is past the other, no node is inside anything.
        let model = boxes([[0.0; 3], [1.0, 20.0, 20.0]], [[1.0, 4.0, 4.0], [1.0, 12.0, 12.0]], [0.005; 2]);
        let watch = Watch::new(&model, &[]).expect("watch");
        let mut res = solved(&model);
        let (still, b) = (res.displacement.clone(), on_b(&watch));
        for (moved, closed, passed) in
            [([-5e-3, 0.0, 0.0], false, true), ([-5e-3, 0.0, 0.0], true, false), ([5e-3, 0.0, 0.0], false, false), ([1e-5, 0.03, 0.0], false, false)]
        {
            for ((u, was), b) in res.displacement.iter_mut().zip(&still).zip(&b) {
                *u = if *b { std::array::from_fn(|k| was[k] + moved[k]) } else { *was };
            }
            res.contacts.iter_mut().flat_map(|c| &mut c.status).for_each(|s| *s = if closed { Status::Stick } else { Status::Open });
            assert_eq!(watch.passed(&res).expect("passed").is_some(), passed, "{moved:?} m, closed {closed}");
        }
    }

    /// A fine body A against a coarse one B, whose face is hollow: bent to a radius of 10 mm
    /// around A. The edges of its elements are chords, on A's side of the surface by more than an
    /// element of A is thick.
    fn hollow() -> Model {
        let mut model = boxes([[0.0; 3], [4.0, 20.0, 8.0]], [[4.0, 4.0, 0.0], [4.0, 12.0, 8.0]], [0.0009, 0.004]);
        let nodes: Vec<(u32, Vec3)> = model.nodes().iter().map(|(label, n)| (*label, n.xyz)).collect();
        for (label, [x, y, z]) in nodes {
            model.set_node(label, [x - (y - 0.01).powi(2) / (2.0 * 0.01), y, z]).expect("bend");
        }
        model
    }

    #[test]
    fn a_fine_mesh_against_a_coarse_hollow_one_is_not_inside_it() {
        let mut watch = Watch::new(&hollow(), &[]).expect("watch");
        assert!(watch.overlapping().next().is_none());
        // Once the fine body has slid along the hollow, other nodes than before the load are there.
        let forget = |watch: &mut Watch| watch.pairs[0].sides.iter_mut().for_each(|s| s.deep_before.clear());
        forget(&mut watch);
        let start = watch.start.clone();
        assert_eq!(watch.inside(&start, &[]), None);
        // The same holds where the curved face is not in the contact, as far as that is so.
        watch.pairs[0].sides.iter_mut().flat_map(|s| &mut s.faces).for_each(|f| f.middles = None);
        assert_eq!(watch.inside(&start, &[]), None);
        // It is the bent edges that tell: with straight ones the bodies overlap.
        watch.bodies.iter_mut().flat_map(|b| &mut b.outside).for_each(|f| f.middles = None);
        assert!(watch.inside(&start, &[]).is_some());
    }

    #[test]
    fn a_bent_face_still_shows_a_body_inside_another() {
        let watch = Watch::new(&hollow(), &[]).expect("watch");
        let mut x = watch.start.clone();
        x.iter_mut().zip(on_b(&watch)).filter(|(_, b)| *b).for_each(|(x, _)| x[0] -= 1.5e-3);
        assert!(watch.inside(&x, &[]).is_some());
    }

    #[test]
    fn touching_beside_the_contact_is_no_overlap() {
        // Of A's face only one half is in the contact; B's nodes also lie on the rest of it, a
        // round-off in front of it, on it or behind it. All three have to end alike.
        let mut touch = pressed_boxes([[0.0; 3], [20.0; 3]], [[20.0, 4.0, 4.0], [12.0; 3]], [0.005; 2], 5e3);
        let mut step = touch.step(crate::nonlinear::NONLINEAR_STEP).expect("a step").clone();
        let fieldcraft_model::Procedure::NonlinearStatic(settings) = &mut step.procedure else { panic!("a nonlinear step") };
        settings.nonlinear_geometry = true;
        touch.replace_step(step).expect("replace");
        let contact = touch.contacts().values().next().expect("a contact").clone();
        let ContactSurfaces::Pair { main, secondary } = contact.surfaces.clone() else { panic!("a pair") };
        let main = touch.set(&main).expect("a set").clone();
        let on = |faces: &[ElementFace]| faces.iter().flat_map(|f| touch.face_nodes(*f).expect("nodes")).collect::<BTreeSet<u32>>();
        let half = |f: &&ElementFace| on(&[**f]).iter().all(|n| touch.nodes()[n].xyz[1] < 0.011);
        let faces: Vec<ElementFace> = main.faces.iter().filter(half).copied().collect();
        let (part, all) = (on(&faces), on(&main.faces));
        touch.add_set("PART", fieldcraft_model::Set { faces, ..Default::default() }).expect("a set");
        let contact = fieldcraft_model::Contact { surfaces: ContactSurfaces::Pair { main: "PART".into(), secondary }, ..contact };
        let name = touch.contacts().keys().next().expect("a contact").clone();
        touch.replace_contact(&name, contact).expect("replace");
        for off in [0.0, 1e-12, -1e-12] {
            let mut model = touch.clone();
            for label in all.difference(&part) {
                let [x, y, z] = model.nodes()[label].xyz;
                model.set_node(*label, [x + off, y, z]).expect("move a node");
            }
            let watch = Watch::new(&model, &[]).expect("watch");
            assert!(watch.pairs[0].sides.iter().all(|s| s.deep_before.is_empty()) && watch.overlapping().next().is_none(), "{off}");
            let res = solved(&model);
            // The load presses B into the uncovered part of A, though less than a contact gives way.
            let mut x = watch.moved(&res.nodes, &res.displacement).expect("moved");
            let secondary = &watch.pairs[0].sides[0];
            let pressed = nodes_inside(&watch.bodies[secondary.bodies[0]].elements, secondary.nodes.clone(), &x);
            assert!(pressed.iter().any(|&n| x[n][0] < 0.02 - 5e-6), "{off}");
            assert_eq!(watch.passed(&res).expect("passed"), None, "{off}");
            // No force resists it there, which is told once there is a load.
            assert_eq!(watch.unsupported(&res).expect("unsupported"), [watch.pairs[0].shown.as_str()], "{off}");
            let mut unloaded = res.clone();
            unloaded.displacement.iter_mut().for_each(|u| *u = [0.0; 3]);
            assert!(watch.unsupported(&unloaded).expect("unsupported").is_empty(), "{off}");
            // Deep in it, they count. A's elements are some 5 mm: the tolerance is below 0.1 mm.
            x.iter_mut().zip(on_b(&watch)).filter(|(_, b)| *b).for_each(|(x, _)| x[0] -= 2e-4);
            assert!(watch.inside(&x, &res.contacts).is_some(), "{off}");
        }
    }

    #[test]
    fn a_body_pushed_into_itself_is_found() {
        // The two blocks as parts of one body, as the arms of a clip are.
        let mut watch = Watch::new(&boxes([[0.0; 3], [20.0; 3]], [[20.0, 4.0, 4.0], [12.0; 3]], [0.005; 2]), &[]).expect("watch");
        let b = on_b(&watch);
        let all = Body {
            elements: watch.bodies.iter().flat_map(|b| b.elements.clone()).collect(),
            outside: watch.bodies.iter().flat_map(|b| b.outside.clone()).collect(),
        };
        watch.bodies = vec![all];
        watch.pairs[0].sides.iter_mut().for_each(|s| s.bodies = vec![0]);
        for (depth, found) in [(0.0, false), (1e-4, false), (3e-3, true)] {
            let mut x = watch.start.clone();
            x.iter_mut().zip(&b).filter(|(_, b)| **b).for_each(|(x, _)| x[0] -= depth);
            assert_eq!(watch.inside(&x, &[]).is_some(), found, "{depth} m");
        }
    }

    #[test]
    fn a_node_of_no_element_is_left_out() {
        let mut model = boxes([[0.0; 3], [20.0; 3]], [[20.0, 4.0, 4.0], [12.0; 3]], [0.005; 2]);
        let last = *model.nodes().keys().next_back().expect("a node");
        model.set_node(last + 1, [0.01; 3]).expect("a node");
        let res = solved(&model);
        assert_eq!(Watch::new(&model, &[]).expect("watch").passed(&res).expect("passed"), None);
    }

    #[test]
    fn parts_that_overlap_from_the_start_are_named_and_left_alone() {
        let watch = Watch::new(&boxes([[0.0; 3], [20.0; 3]], [[17.0, 4.0, 4.0], [12.0; 3]], [0.005; 2]), &[]).expect("watch");
        assert_eq!(watch.overlapping().collect::<Vec<_>>(), [watch.pairs[0].name.as_str()]);
        assert_eq!(watch.inside(&watch.start, &[]), None);
    }

    #[test]
    fn a_face_without_area_does_not_hide_the_rest() {
        let mut model = boxes([[0.0; 3], [20.0; 3]], [[20.0, 4.0, 4.0], [12.0; 3]], [0.005; 2]);
        let whole = Watch::new(&model, &[]).expect("watch");
        let [a, b, _] = whole.pairs[0].sides[0].faces[0].corners;
        model.set_node(whole.labels[a], whole.start[b]).expect("move a node");
        let watch = Watch::new(&model, &[]).expect("watch");
        let faces = |w: &Watch| w.pairs[0].sides[0].faces.len();
        assert!((1..faces(&whole)).contains(&faces(&watch)) && watch.unwatched().is_empty(), "{} of {} faces", faces(&watch), faces(&whole));
        let mut x = watch.start.clone();
        x.iter_mut().zip(on_b(&watch)).filter(|(_, b)| *b).for_each(|(x, _)| x[0] -= 3e-3);
        assert!(watch.inside(&x, &[]).is_some());
    }
}
