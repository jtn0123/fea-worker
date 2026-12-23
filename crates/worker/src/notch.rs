//! How fast the stress falls below the surface at a node of a solved solid, and what that means for
//! fatigue: whether the mesh resolves the peak, and Neuber's allowance for small notches.
//!
//! A small notch weakens a part less than its elastic peak stress `s₀` says. P. Kuhn and
//! H. F. Hardrath (NACA TN 2805, 1952) and P. Kuhn (NASA TM X-54535, 1964, eq. (2)) give the
//! fatigue notch factor `K_N = 1 + (K_T − 1) / (1 + √(ρ′/ρ))` with the notch radius `ρ` and a
//! length `ρ′` that depends on the tensile strength only ([`neuber_length_root`]). As a stress this
//! is the nominal stress plus a reduced excess over it:
//!
//! `s_N = s_nom + (s₀ − s_nom) / (1 + √(ρ′/ρ))`
//!
//! A solved part has no given `K_T` or `ρ`, so both come from the stress along a line that leaves
//! the node in the direction in which the stress falls fastest, up to the far side of the part ([`Mesh::probe`]):
//!
//! - `s` is the normal stress along the direction of the largest principal stress at the node;
//! - `ρ = (7/3) s₀ / (|ds/dx| − bending slope)`. A round hole in a wide pulled plate has exactly the
//!   slope `7 s₀ / 3ρ`; deeper notches fall by `2 s₀ / ρ`, which this reads as a larger radius and so
//!   a smaller allowance;
//! - `s_nom` is the larger of the surface value of the straight line through the profile (same force
//!   and moment as the profile, as in a pressure-vessel stress linearisation) and the stress at the
//!   depth `ρ`. A plate or a bent beam without a notch is that straight line, so it gets no allowance.
//!
//! The allowance fades out where the solved gradient cannot be trusted: where the mesh does not
//! resolve the radius (which includes every sharp inside corner, whose radius shrinks with the
//! mesh), where the surface turns sharply within an element or a curved face is meshed flat, and where it
//! carries a load.

use std::sync::OnceLock;

/// Slope of the stress at the edge of a round hole in a wide pulled plate, times `ρ / s₀` (Kirsch:
/// `s = S/2 (2 + (ρ/r)² + 3 (ρ/r)⁴)`).
const HOLE_SLOPE: f64 = 7.0 / 3.0;
/// Second derivative of the same stress, times `ρ² / s₀`.
const HOLE_BEND: f64 = 11.0;
/// Radius over element size at which the allowance starts, and at which it is complete.
const RESOLVED: [f64; 2] = [2.0, 4.0];
/// Traction on the surface over the peak stress up to which the allowance is complete, and at which
/// it is gone.
const LOADED: [f64; 2] = [0.1, 0.2];
/// Angle (rad) by which the surface turns at the node, along the stress, up to which the allowance is
/// complete (5°), and at which it is gone (9.7°): a sharp inside edge, or a curved face meshed flat.
const TURNED: [f64; 2] = [0.087, 0.17];
/// Steps a line may take through the mesh.
const MAX_STEPS: usize = 100_000;
/// Largest sine of the angle between the line and a face that it follows instead of leaving there.
const SLIDE: f64 = 0.5;
/// `1 − s_nom / s₀` up to which a stress counts as one without a notch, and from which the allowance is
/// complete: the scatter of a solved stress is no notch.
const NOTCHED: [f64; 2] = [0.01, 0.03];
/// Cosine of the angle (30°) within which two directions count as one.
const SAME_FACE: f64 = 0.866;
/// Cosine of the angle (2°) within which two faces count as parts of one plane.
const SAME_PLANE: f64 = 0.9994;
/// Most faces a line may follow.
const MAX_SLIDES: usize = 20;
const NONE: u32 = u32::MAX;

type V3 = [f64; 3];

fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn along(a: V3, t: f64, d: V3) -> V3 {
    [a[0] + t * d[0], a[1] + t * d[1], a[2] + t * d[2]]
}
fn length(a: V3) -> f64 {
    dot(a, a).sqrt()
}
fn unit(a: V3) -> Option<V3> {
    let l = length(a);
    (l > 0.0 && l.is_finite()).then(|| a.map(|v| v / l))
}
/// `σ n` for `[xx, yy, zz, xy, xz, yz]`.
fn traction(s: &[f64; 6], n: V3) -> V3 {
    let [xx, yy, zz, xy, xz, yz] = *s;
    [dot([xx, xy, xz], n), dot([xy, yy, yz], n), dot([xz, yz, zz], n)]
}

/// The part of `v` across the unit vector `t`, as a unit vector.
fn across(v: V3, t: V3) -> Option<V3> {
    unit(along(v, -dot(v, t), t))
}

/// Turns `d` so that it leaves none of the outside faces with the normals `walls`.
fn inside_walls(mut d: V3, walls: &[V3]) -> Option<V3> {
    for _ in 0..3 {
        for &n in walls {
            let out = dot(d, n);
            if out > -0.1 {
                d = unit(along(d, -out - 1e-4, n))?;
            }
        }
    }
    Some(d)
}

/// The mean normals of the smooth faces that meet at a node.
fn smooth_faces(walls: &[V3]) -> Vec<V3> {
    let mut sums: Vec<V3> = Vec::new();
    for &n in walls {
        match sums.iter_mut().find(|s| dot(**s, n) > SAME_FACE * length(**s)) {
            Some(sum) => *sum = along(*sum, 1.0, n),
            None => sums.push(n),
        }
    }
    sums.into_iter().filter_map(unit).collect()
}

/// A unit eigenvector of the stress `s` for its principal value `value`.
fn principal_direction(s: &[f64; 6], value: f64) -> Option<V3> {
    let [xx, yy, zz, xy, xz, yz] = *s;
    let rows = [[xx - value, xy, xz], [xy, yy - value, yz], [xz, yz, zz - value]];
    let longest = |v: [V3; 3]| v.into_iter().max_by(|a, b| dot(*a, *a).total_cmp(&dot(*b, *b)));
    let row = longest(rows)?;
    let size = length(row);
    let normal = longest([cross(rows[0], rows[1]), cross(rows[1], rows[2]), cross(rows[2], rows[0])])?;
    if length(normal) > 1e-9 * size * size {
        return unit(normal);
    }
    // Two equal principal stresses: any direction across the third one.
    let across = longest([cross(row, [1.0, 0.0, 0.0]), cross(row, [0.0, 1.0, 0.0]), cross(row, [0.0, 0.0, 1.0])])?;
    unit(across).or(Some([1.0, 0.0, 0.0]))
}

/// The stress at a node and along the line below it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Profile {
    /// Mean depth along the line of the elements at the node (m).
    pub element_size: f64,
    /// Radius of the round notch whose stress would fall this fast (m); infinite without a notch.
    pub radius: f64,
    /// `s_nom / s₀`, from 0 to 1.
    pub nominal: f64,
    /// Traction on the surface over `s₀`: the smaller of its values at the node and as a mean over the
    /// element faces there. A real load shows in both, a stress error seldom does.
    pub surface_load: f64,
    /// Length of the line (m): the thickness of the part below the node.
    pub depth: f64,
    /// Largest angle by which the surface turns inwards across the principal stress at the node or at a
    /// surface node of its elements (rad): 0 on a flat or curved face, the turn of a sharp inside edge.
    /// The peak at such an edge can settle on the node beside it.
    pub fold: f64,
    /// `fold`, or twice the angle at which the principal stress meets the surface at the node if that is
    /// more: a stress that does not run along the surface comes from a load, a support or a corner.
    pub turn: f64,
}

/// `0` up to the first of `range`, `1` from the second, straight between.
fn ramp(x: f64, range: [f64; 2]) -> f64 {
    ((x - range[0]) / (range[1] - range[0])).clamp(0.0, 1.0)
}

impl Profile {
    /// Relative error of a straight line across one element, for a stress that falls as at a round
    /// hole of this radius: `s'' h² / 8 s₀`.
    pub fn stress_error(&self) -> f64 {
        HOLE_BEND / 8.0 * (self.element_size / self.radius).powi(2)
    }

    /// How much a corner of this turn `θ` can raise the stress above that of a smooth surface. In M. L.
    /// Williams's stress field of a wedge (J. Appl. Mech. 19, 1952), `sin λγ = −λ sin γ`, a small turn
    /// `γ = π + θ` gives `λ = 1 − 2θ/π`: the stress grows as `x^(−2θ/π)` towards the corner, here
    /// from the size of the notch (or of the part) down to one element. A turn of up to 5° counts as
    /// the unevenness of a mesh, whose raised stress reaches no further than one element.
    pub fn corner_error(&self) -> f64 {
        if self.fold <= TURNED[0] {
            return 0.0;
        }
        (self.radius.min(self.depth) / self.element_size).max(1.0).powf(self.fold * std::f64::consts::FRAC_2_PI) - 1.0
    }

    /// How far the solved gradient can be trusted, from 0 to 1.
    pub fn trust(&self) -> f64 {
        ramp(self.radius / self.element_size, RESOLVED)
            * (1.0 - ramp(self.surface_load, LOADED))
            * (1.0 - ramp(self.turn, TURNED))
            * ramp(1.0 - self.nominal, NOTCHED)
    }

    /// Whether the stress falls like at a notch at all.
    pub fn notched(&self) -> bool {
        self.radius.is_finite() && 1.0 - self.nominal > NOTCHED[0]
    }

    /// `s_N / s₀` for Neuber's length `ρ′`, given as `√ρ′` in √m: 1 for no allowance.
    pub fn stress_factor(&self, length_root: f64) -> f64 {
        let part = self.trust() * length_root / self.radius.sqrt();
        self.nominal + (1.0 - self.nominal) / (1.0 + part)
    }
}

/// A solid mesh with its nodal stresses, ready to be probed.
pub struct Mesh<'a> {
    points: &'a [V3],
    elements: &'a [Vec<u32>],
    /// Averaged stress of each node.
    stress: &'a [[f64; 6]],
    links: OnceLock<Links>,
}

/// Which elements meet at each node and across each face.
struct Links {
    ends: Vec<usize>,
    around: Vec<u32>,
    /// The element across the face opposite each corner.
    across: Vec<[u32; 4]>,
    /// Nodes on the outside of the mesh.
    surface: Vec<bool>,
}

/// What a line needs to know about the node it leaves.
struct Surroundings<'s> {
    node: V3,
    /// From the node to the centre of the elements around it.
    centre: V3,
    elements: &'s [u32],
    /// Outward normals of the outside faces at the node.
    walls: &'s [V3],
    /// Traction on each of those faces.
    loads: &'s [V3],
    sigma: &'s [f64; 6],
    /// Direction of the largest principal stress, and that stress.
    t: V3,
    signed: f64,
    /// Largest inside fold of the surface at the node and at the surface nodes around it (rad).
    fold: f64,
}

/// An outside face at a node.
struct Outside {
    normal: V3,
    /// From the node to the middle of the face.
    middle: V3,
    corners: [u32; 3],
}

/// The part of the line inside one element.
struct Stretch {
    /// Depth below the node where it enters and leaves (m).
    from: f64,
    to: f64,
    /// Where it enters, and its direction.
    start: V3,
    d: V3,
    element: u32,
}

/// Corner pairs of the mid-side nodes of a ten-node tetrahedron.
const EDGES: [[usize; 2]; 6] = [[0, 1], [1, 2], [2, 0], [0, 3], [1, 3], [2, 3]];

/// An element's corner positions as a barycentric map: `L_i = value_i + gradient_i · x`.
struct Barycentric {
    gradient: [V3; 4],
    origin: V3,
    volume: f64,
}

impl Barycentric {
    fn at(&self, x: V3) -> [f64; 4] {
        let r = sub(x, self.origin);
        let [_, b, c, d] = self.gradient.map(|g| dot(g, r));
        [1.0 - b - c - d, b, c, d]
    }
}

impl<'a> Mesh<'a> {
    /// `None` when the mesh is not made of tetrahedra with one stress per node.
    pub fn new(points: &'a [V3], elements: &'a [Vec<u32>], stress: &'a [[f64; 6]]) -> Option<Self> {
        let nodes = points.len();
        let sound = |e: &Vec<u32>| matches!(e.len(), 4 | 10) && e.iter().all(|&n| (n as usize) < nodes);
        let sized = u32::try_from(elements.len()).is_ok_and(|n| n < NONE);
        (sized && stress.len() == nodes && !elements.is_empty() && elements.iter().all(sound)).then_some(Mesh {
            points,
            elements,
            stress,
            links: OnceLock::new(),
        })
    }

    fn links(&self) -> &Links {
        self.links.get_or_init(|| {
            let mut ends = vec![0usize; self.points.len() + 1];
            for &n in self.elements.iter().flatten() {
                ends[n as usize + 1] += 1;
            }
            for i in 1..ends.len() {
                ends[i] += ends[i - 1];
            }
            let mut next = ends.clone();
            let mut around = vec![0u32; ends.last().copied().unwrap_or(0)];
            let mut faces = Vec::with_capacity(4 * self.elements.len());
            for (e, conn) in self.elements.iter().enumerate() {
                for &n in conn {
                    around[next[n as usize]] = e as u32;
                    next[n as usize] += 1;
                }
                for f in 0..4usize {
                    let mut key = [conn[(f + 1) % 4], conn[(f + 2) % 4], conn[(f + 3) % 4]];
                    key.sort_unstable();
                    faces.push((key, e as u32, f as u8));
                }
            }
            faces.sort_unstable();
            let mut across = vec![[NONE; 4]; self.elements.len()];
            for pair in faces.windows(2) {
                if let [(a, e, f), (b, g, h)] = *pair
                    && a == b
                {
                    across[e as usize][f as usize] = g;
                    across[g as usize][h as usize] = e;
                }
            }
            let mut surface = vec![false; self.points.len()];
            for (conn, sides) in self.elements.iter().zip(&across) {
                for f in (0..4).filter(|&f| sides[f] == NONE) {
                    (0..4).filter(|&c| c != f).for_each(|c| surface[conn[c] as usize] = true);
                    for ([a, b], &mid) in EDGES.iter().zip(conn.iter().skip(4)) {
                        if *a != f && *b != f {
                            surface[mid as usize] = true;
                        }
                    }
                }
            }
            Links { ends, around, across, surface }
        })
    }

    /// Whether a node lies on the outside of the mesh.
    pub fn on_surface(&self, node: usize) -> bool {
        self.links().surface.get(node).copied().unwrap_or(false)
    }

    /// The nodes that share an element with `node`.
    pub fn neighbours(&self, node: usize) -> impl Iterator<Item = usize> {
        self.elements_at(node).iter().flat_map(|&e| &self.elements[e as usize]).map(|&n| n as usize)
    }

    fn corners(&self, e: u32) -> [V3; 4] {
        let conn = &self.elements[e as usize];
        [0, 1, 2, 3].map(|i| self.points[conn[i] as usize])
    }

    fn barycentric(&self, e: u32) -> Option<Barycentric> {
        let [a, b, c, d] = self.corners(e);
        let (u, v, w) = (sub(b, a), sub(c, a), sub(d, a));
        let six = dot(u, cross(v, w));
        if six == 0.0 || !six.is_finite() {
            return None;
        }
        let [gb, gc, gd] = [cross(v, w), cross(w, u), cross(u, v)].map(|g| g.map(|x| x / six));
        let ga = [0, 1, 2].map(|k| -gb[k] - gc[k] - gd[k]);
        Some(Barycentric { gradient: [ga, gb, gc, gd], origin: a, volume: six.abs() })
    }

    /// The outward unit normal at `node` of the face of element `e` opposite corner `f`, or `None`
    /// when the node is not on it.
    fn face_normal(&self, e: u32, f: usize, node: usize) -> Option<V3> {
        let conn = &self.elements[e as usize];
        let on = [(f + 1) % 4, (f + 2) % 4, (f + 3) % 4];
        let x = |i: usize| self.points[conn[i] as usize];
        let is = |i: usize| conn[i] as usize == node;
        let side = |a: usize, b: usize| EDGES.iter().position(|s| *s == [a, b] || *s == [b, a]).map(|i| i + 4).filter(|&i| i < conn.len());
        let mut l = [0.0; 3];
        if let Some(i) = on.iter().position(|&c| is(c)) {
            l[i] = 1.0;
        } else {
            let i = (0..3).find(|&i| side(on[i], on[(i + 1) % 3]).is_some_and(is))?;
            (l[i], l[(i + 1) % 3]) = (0.5, 0.5);
        }
        // Derivatives of the face's position along its three area coordinates.
        let along_l = [0, 1, 2].map(|i| {
            let (j, k) = ((i + 1) % 3, (i + 2) % 3);
            match (side(on[i], on[j]), side(on[i], on[k])) {
                (Some(ij), Some(ik)) => along(along(x(on[i]).map(|v| v * (4.0 * l[i] - 1.0)), 4.0 * l[j], x(ij)), 4.0 * l[k], x(ik)),
                _ => x(on[i]),
            }
        });
        let n = unit(cross(sub(along_l[1], along_l[0]), sub(along_l[2], along_l[0])))?;
        Some(if dot(n, sub(x(f), x(on[0]))) > 0.0 { n.map(|v| -v) } else { n })
    }

    /// The elements around a node.
    fn elements_at(&self, node: usize) -> &[u32] {
        let links = self.links();
        let end = |i: usize| links.ends.get(i).copied().unwrap_or(0);
        links.around.get(end(node)..end(node + 1)).unwrap_or_default()
    }

    /// The largest angle (rad) by which the surface turns inwards at `node` across the direction `t`, the
    /// principal stress. A fold along `t` leaves that stress as it is. A face that carries the stress
    /// (a symmetry plane) hides the other half of a fold, so there the fold of the mirrored part counts.
    fn fold(&self, node: usize, t: V3) -> f64 {
        let (links, p) = (self.links(), self.points[node]);
        let mut faces: Vec<Outside> = Vec::new();
        for &e in self.elements_at(node) {
            for f in (0..4usize).filter(|&f| links.across[e as usize][f] == NONE) {
                let Some(normal) = self.face_normal(e, f, node) else { continue };
                let corners = [1, 2, 3].map(|i| self.elements[e as usize][(f + i) % 4]);
                let middle = corners.iter().fold([0.0; 3], |m, &c| along(m, 1.0 / 3.0, sub(self.points[c as usize], p)));
                faces.push(Outside { normal, middle, corners });
            }
        }
        let mut largest = 0.0f64;
        for (i, a) in faces.iter().enumerate() {
            let planes = faces.iter().map(|b| b.normal).filter(|&n| dot(n, t).abs() > SAME_FACE && dot(n, a.normal) < SAME_PLANE);
            largest = planes.map(|n| 2.0 * dot(a.normal, n).clamp(0.0, 1.0).asin()).fold(largest, f64::max);
            // Two faces at one edge fold inwards when each rises above the other.
            for b in faces.iter().skip(i + 1).filter(|b| b.corners.iter().filter(|c| a.corners.contains(c)).count() == 2) {
                if dot(a.normal, b.middle) > 0.0 || dot(b.normal, a.middle) > 0.0 {
                    let angle = 2.0 * (0.5 * length(sub(a.normal, b.normal))).min(1.0).asin();
                    let lateral = unit(cross(a.normal, b.normal)).map_or(0.0, |edge| (1.0 - dot(edge, t).powi(2)).max(0.0).sqrt());
                    largest = largest.max(angle * lateral);
                }
            }
        }
        largest
    }

    /// The traction on the face of element `e` opposite corner `f`, as a mean over its nodes.
    fn face_traction(&self, e: u32, f: usize, normal: V3) -> V3 {
        let conn = &self.elements[e as usize];
        let corners = (0..4).filter(|&c| c != f).map(|c| conn[c]);
        let nodes: Vec<u32> =
            corners.chain(EDGES.iter().zip(conn.iter().skip(4)).filter(|([a, b], _)| *a != f && *b != f).map(|(_, &n)| n)).collect();
        nodes.iter().fold([0.0; 3], |sum, &n| along(sum, 1.0 / nodes.len() as f64, traction(&self.stress[n as usize], normal)))
    }

    /// The normal stress along `t` at a point of element `e`.
    fn value(&self, e: u32, l: [f64; 4], t: V3) -> f64 {
        let conn = &self.elements[e as usize];
        let s = |n: u32| dot(traction(&self.stress[n as usize], t), t);
        if conn.len() == 4 {
            return (0..4).map(|i| l[i] * s(conn[i])).sum();
        }
        let corners: f64 = (0..4).map(|i| l[i] * (2.0 * l[i] - 1.0) * s(conn[i])).sum();
        let sides: f64 = EDGES.iter().zip(&conn[4..]).map(|([a, b], &n)| 4.0 * l[*a] * l[*b] * s(n)).sum();
        corners + sides
    }

    /// The gradient of the normal stress along `t` at a point of element `e`.
    fn gradient(&self, e: u32, map: &Barycentric, l: [f64; 4], t: V3) -> V3 {
        let conn = &self.elements[e as usize];
        let s = |n: u32| dot(traction(&self.stress[n as usize], t), t);
        let mut g = [0.0; 3];
        for i in 0..4 {
            let shape = if conn.len() == 4 { 1.0 } else { 4.0 * l[i] - 1.0 };
            g = along(g, shape * s(conn[i]), map.gradient[i]);
        }
        for ([a, b], &n) in EDGES.iter().zip(conn.iter().skip(4)) {
            g = along(g, 4.0 * l[*a] * s(n), map.gradient[*b]);
            g = along(g, 4.0 * l[*b] * s(n), map.gradient[*a]);
        }
        g
    }

    /// The stress profile below `node`; `None` where the stress does not fall into the part, or
    /// the line does not span an element.
    pub fn probe(&self, node: usize) -> Option<Profile> {
        let links = self.links();
        let around = self.elements_at(node);
        let (p, sigma) = (*self.points.get(node)?, self.stress.get(node)?);
        let [s1, _, s3] = fieldcraft_fem::principal(sigma);
        let signed = if s1 >= -s3 { s1 } else { s3 };
        let peak = signed.abs();
        let t = principal_direction(sigma, signed)?;
        if !(peak > 0.0 && peak.is_finite()) {
            return None;
        }

        // Centre and stress gradient of the elements around the node, and the outside faces.
        let (mut centre, mut gradient, mut volume) = ([0.0; 3], [0.0; 3], 0.0);
        let (mut walls, mut loads): (Vec<V3>, Vec<V3>) = (Vec::new(), Vec::new());
        for &e in around {
            let x = self.corners(e);
            let Some(map) = self.barycentric(e) else { continue };
            gradient = along(gradient, map.volume, self.gradient(e, &map, map.at(p), t));
            x.iter().for_each(|&q| centre = along(centre, 0.25 * map.volume, q));
            volume += map.volume;
            for f in 0..4 {
                if links.across[e as usize][f] == NONE
                    && let Some(n) = self.face_normal(e, f, node)
                {
                    walls.push(n);
                    loads.push(self.face_traction(e, f, n));
                }
            }
        }
        if volume <= 0.0 || volume.is_nan() {
            return None;
        }
        let centre = centre.map(|v| v / volume);

        // The line follows the stress down, or goes straight in from one of the outer faces there: the
        // gradient at a single node can point along the face. The line along which the stress falls fastest
        // decides, also when the mesh does not resolve that fall: a gentler line would hide it.
        let steepest = along([0.0; 3], -signed.signum(), gradient);
        let sides = smooth_faces(&walls);
        let straight_in = |i: usize| {
            let others = sides.iter().enumerate().filter(|(j, _)| *j != i);
            others.fold(sides[i].map(|v| -v), |d, (_, &n)| along(d, -dot(d, n), n))
        };
        let mut near: Vec<usize> = self.neighbours(node).filter(|&n| self.on_surface(n)).collect();
        near.sort_unstable();
        near.dedup();
        let fold = near.iter().map(|&n| self.fold(n, t)).fold(0.0, f64::max);
        let around = Surroundings { node: p, centre: sub(centre, p), elements: around, walls: &walls, loads: &loads, sigma, t, signed, fold };
        let lines = std::iter::once(steepest).chain((0..sides.len()).map(straight_in));
        // A direction can vanish (no gradient across the stress), but a line that cannot be followed refuses.
        let directions = lines.filter_map(|d| inside_walls(across(d, t)?, &walls));
        let profiles = directions.map(|d| self.profile(&around, d)).collect::<Option<Vec<_>>>()?.into_iter();
        profiles.min_by(|a, b| b.notched().cmp(&a.notched()).then(a.radius.total_cmp(&b.radius)))
    }

    /// The stress along the line that leaves a node in the direction `d`.
    fn profile(&self, node: &Surroundings<'_>, mut d: V3) -> Option<Profile> {
        let Surroundings { node: p, centre, elements: around, walls, loads, sigma, t, signed, fold } = *node;
        let (links, peak) = (self.links(), signed.abs());
        // The surface above the line lies along the stress where it is smooth.
        let above = walls.iter().filter(|n| dot(d, **n) < -0.3).map(|&n| dot(n, t).abs()).fold(0.0, f64::max);
        let turn = fold.max(2.0 * above.min(1.0).asin());
        let carried: Vec<V3> = walls.iter().zip(loads).filter(|(n, _)| dot(d, **n) < -0.3).map(|(_, &load)| load).collect();
        let mean = carried.iter().fold([0.0; 3], |sum, &load| along(sum, 1.0 / carried.len() as f64, load));
        let at_node = length(traction(sigma, d));
        let surface_load = if carried.is_empty() { at_node } else { at_node.min(length(mean)) };
        let extent = |&e: &u32| {
            let reach = self.corners(e).map(|q| dot(q, d));
            reach.into_iter().fold(f64::NEG_INFINITY, f64::max) - reach.into_iter().fold(f64::INFINITY, f64::min)
        };
        let size = around.iter().map(extent).sum::<f64>() / around.len() as f64;
        let start = along(p, 1e-3 * size / length(centre).max(1e-3 * size), centre);
        let inside = |e: &&u32| self.barycentric(**e).map_or(f64::NEG_INFINITY, |m| m.at(start).into_iter().fold(f64::INFINITY, f64::min));
        let mut e = *around.iter().max_by(|a, b| inside(a).total_cmp(&inside(b)))?;

        // The stretches of the line in each element, to the far side. Where the line meets a face at a
        // small angle it goes on along it: it is to cross the part, not to leave it by the side.
        let mut line: Vec<Stretch> = Vec::new();
        let (mut at, mut x, mut slides, mut left) = (start, 0.0, 0, false);
        for _ in 0..MAX_STEPS {
            let map = self.barycentric(e)?;
            let (l, rate) = (map.at(at), map.gradient.map(|g| dot(g, d)));
            let exit = (0..4).filter(|&f| rate[f] < 0.0).map(|f| ((-l[f] / rate[f]).max(0.0), f)).min_by(|a, b| a.0.total_cmp(&b.0));
            let (step, face) = exit?;
            if step > 0.0 {
                line.push(Stretch { from: x, to: x + step, start: at, d, element: e });
                x += step;
                at = along(at, step, d);
            }
            let next = links.across[e as usize][face];
            if next != NONE {
                e = next;
                continue;
            }
            let n = unit(map.gradient[face].map(|v| -v))?;
            if slides == MAX_SLIDES || dot(d, n) > SLIDE {
                left = true;
                break;
            }
            slides += 1;
            d = unit(along(d, -dot(d, n) - 1e-4, n))?;
            let middle = self.corners(e).into_iter().fold([0.0; 3], |m, q| along(m, 0.25, q));
            at = along(at, 1e-3, sub(middle, at));
        }
        let depth = x;
        if !left || depth < 1.01 * size {
            return None;
        }
        let read = |s: &Stretch, x: f64| {
            let point = along(s.start, x - s.from, s.d);
            Some(signed.signum() * self.value(s.element, self.barycentric(s.element)?.at(point), t))
        };
        let below = |x: f64| read(line.get(line.partition_point(|s| s.to < x)).or(line.last())?, x);

        // Straight line with the profile's force and moment. In each element the stress is at most
        // quadratic and its moment cubic, which Simpson's rule integrates exactly.
        let (mut force, mut moment) = (0.0, 0.0);
        for part in &line {
            let (a, b) = (part.from, part.to);
            for (x, weight) in [(a, 1.0), (0.5 * (a + b), 4.0), (b, 1.0)] {
                let s = weight * (b - a) / 6.0 * read(part, x)?;
                force += s;
                moment += s * (0.5 * depth - x);
            }
        }
        let bending = 6.0 * moment / (depth * depth);
        let straight = force / depth + bending;

        // Slope at the surface through the node and two points half an element apart.
        let step = 0.5 * size;
        let slope = (3.0 * peak - 4.0 * below(step)? + below(2.0 * step)?) / (2.0 * step) - (2.0 * bending / depth).max(0.0);
        let radius = if slope > 0.0 { HOLE_SLOPE * peak / slope } else { f64::INFINITY };
        let deep = if radius < depth { below(radius)? } else { 0.0 };
        let nominal = if radius.is_finite() { (straight.max(deep) / peak).clamp(0.0, 1.0) } else { 1.0 };
        Some(Profile { element_size: size, radius, nominal, surface_load: surface_load / peak, depth, fold, turn })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A block of ten-node tetrahedra below the surface `y = height(x)`: `2 n` cells of `size` along
    /// `x`, 2 along `z` and `depth` below. `stress` gives the stress at `(x, distance below the
    /// surface)`. Returns the block and the node on the surface at its middle.
    struct Block {
        points: Vec<V3>,
        elements: Vec<Vec<u32>>,
        stress: Vec<[f64; 6]>,
        middle: usize,
    }

    fn block(size: f64, depth: usize, height: impl Fn(f64) -> f64, stress: impl Fn(f64, f64) -> [f64; 6]) -> Block {
        const N: usize = 3;
        // Nodes on a grid of half the cell size, which holds every mid-side node.
        let (nx, ny, nz) = (4 * N + 1, 2 * depth + 1, 5);
        let id = |i: usize, j: usize, k: usize| (i * ny * nz + j * nz + k) as u32;
        let (mut points, mut values) = (Vec::new(), Vec::new());
        for i in 0..nx {
            for j in 0..ny {
                for k in 0..nz {
                    let (x, below) = (0.5 * size * (i as f64 - 2.0 * N as f64), 0.5 * size * j as f64);
                    points.push([x, height(x) - below, 0.5 * size * k as f64]);
                    values.push(stress(x, below));
                }
            }
        }
        let mut elements = Vec::new();
        for (i, j, k) in (0..2 * N).flat_map(|i| (0..depth).flat_map(move |j| (0..2).map(move |k| (2 * i, 2 * j, 2 * k)))) {
            // Six tetrahedra around the diagonal of the cell.
            for path in [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]] {
                let mut corner = [i, j, k];
                let mut corners = vec![corner];
                for axis in path {
                    corner[axis] += 2;
                    corners.push(corner);
                }
                let mid = |[a, b]: [usize; 2]| [0, 1, 2].map(|c| (corners[a][c] + corners[b][c]) / 2);
                let all: Vec<[usize; 3]> = corners.iter().copied().chain(EDGES.map(mid)).collect();
                elements.push(all.into_iter().map(|[i, j, k]| id(i, j, k)).collect());
            }
        }
        Block { points, elements, stress: values, middle: id(2 * N, 0, 2) as usize }
    }

    fn probe(b: &Block) -> Profile {
        let mesh = Mesh::new(&b.points, &b.elements, &b.stress).expect("a sound mesh");
        assert!(mesh.on_surface(b.middle) && !mesh.on_surface(b.middle + 5 * 2));
        mesh.probe(b.middle).expect("a profile")
    }

    fn pull(s: f64) -> [f64; 6] {
        [s, 0.0, 0.0, 0.0, 0.0, 0.0]
    }

    /// Stress over its peak below the edge of a round hole of radius 1 in a wide pulled plate (Kirsch).
    fn hole(below: f64) -> f64 {
        let r = 1.0 + below;
        (2.0 + r.powi(-2) + 3.0 * r.powi(-4)) / 6.0
    }

    #[test]
    fn a_stress_without_a_notch_gets_no_allowance() {
        // Uniform, and bent about the middle of the depth of 4, in tension and in compression.
        for sign in [1.0, -1.0] {
            let uniform = probe(&block(0.5, 8, |_| 0.0, |_, _| pull(sign * 200.0)));
            let bent = probe(&block(0.5, 8, |_| 0.0, |_, y| pull(sign * 200.0 * (1.0 - 0.5 * y))));
            // A twisted shaft: shear that falls to nothing in the middle and turns round.
            let twisted = probe(&block(0.5, 8, |_| 0.0, |_, y| [0.0, 0.0, 0.0, 0.0, sign * 200.0 * (1.0 - 0.5 * y), 0.0]));
            for p in [uniform, bent, twisted] {
                // The line starts a thousandth of an element below the surface.
                assert!(p.stress_factor(10.0) > 1.0 - 1e-3 && p.stress_error() < 1e-6 && p.corner_error() < 1e-6, "{p:?}");
            }
        }
    }

    /// The published factor for a hole in a wide plate (`K_T = 3`) at every length: the allowance is
    /// never larger than it, and at most 15% smaller in stress.
    #[test]
    fn a_round_hole_gets_the_published_factor() {
        for (size, sign) in [(0.05, 1.0), (0.1, 1.0), (0.1, -1.0), (0.2, 1.0)] {
            let p = probe(&block(size, (12.0 / size) as usize, |_| 0.0, |_, y| pull(sign * 300.0 * hole(y))));
            assert!((p.radius - 1.0).abs() < 0.15 && p.trust() == 1.0, "{size}: {p:?}");
            for length_root in [0.0, 0.1, 0.5, 1.0, 3.0] {
                let exact = (1.0 + 2.0 / (1.0 + length_root)) / 3.0;
                let got = p.stress_factor(length_root);
                assert!(got > exact - 0.005 && got < 1.15 * exact, "{size} {length_root}: {got} vs {exact}");
            }
        }
    }

    /// The allowance fades out steadily with a coarser mesh, and is gone with two elements a radius.
    #[test]
    fn an_unresolved_radius_gets_no_allowance() {
        let trust = |size: f64| probe(&block(size, (12.0 / size) as usize, |_| 0.0, |_, y| pull(hole(y))));
        let steps: Vec<Profile> = [0.1, 0.25, 0.35, 0.6, 1.0].map(trust).to_vec();
        assert!(steps.windows(2).all(|w| w[1].trust() <= w[0].trust()), "{steps:?}");
        assert_eq!((steps[0].trust(), steps[4].trust(), steps[4].stress_factor(1.0)), (1.0, 0.0, 1.0));
        assert!(steps[0].stress_error() < 0.02 && steps[4].stress_error() > 0.1, "{steps:?}");
    }

    /// At an edge the stress can fall slowly below one face and too fast for the mesh below the other. The
    /// fast fall decides, or a peak the mesh does not resolve would get the allowance of the slow one.
    #[test]
    fn an_unresolved_steepest_line_refuses_whatever_the_other_lines_say() {
        let edge = |side_radius: f64| {
            let mut b = block(0.1, 120, |_| 0.0, |_, y| pull(hole(y)));
            for (s, p) in b.stress.iter_mut().zip(&b.points) {
                s[0] *= hole(p[2] / side_radius);
            }
            let node = b.points.iter().position(|p| p[0].abs() < 1e-9 && p[1].abs() < 1e-9 && p[2].abs() < 1e-9).expect("a node on the edge");
            Mesh::new(&b.points, &b.elements, &b.stress).expect("a sound mesh").probe(node).expect("a profile")
        };
        let slow = edge(1e6);
        assert!((slow.radius - 1.0).abs() < 0.2 && slow.trust() == 1.0, "{slow:?}");
        let fast = edge(0.05);
        assert!(fast.notched() && fast.radius < 0.3 && fast.trust() == 0.0 && fast.stress_factor(1.0) == 1.0, "{fast:?}");
    }

    #[test]
    fn a_loaded_surface_gets_no_allowance() {
        let pressed = |p: f64| probe(&block(0.1, 120, |_| 0.0, |_, y| [hole(y), -p, 0.0, 0.0, 0.0, 0.0]));
        assert_eq!((pressed(0.05).trust(), pressed(0.25).trust()), (1.0, 0.0));
        // One rough node on a free surface does not count as a load.
        let mut b = block(0.1, 120, |_| 0.0, |_, y| pull(hole(y)));
        b.stress[b.middle][1] = -0.4;
        assert!(probe(&b).surface_load < 0.1, "{:?}", probe(&b));
    }

    /// A fold in the surface is a sharp corner; a curved face with its mid-side nodes on it is not.
    #[test]
    fn a_folded_surface_is_a_corner_and_a_curved_one_is_not() {
        let fold = |degrees: f64| {
            let slope = (0.5 * degrees).to_radians().tan();
            probe(&block(0.1, 120, |x| slope * x.abs(), |_, y| pull(hole(y))))
        };
        let (slight, sharp) = (fold(2.0), fold(20.0));
        assert!((slight.turn.to_degrees() - 2.0).abs() < 0.3 && slight.trust() == 1.0 && slight.corner_error() == 0.0, "{slight:?}");
        assert!((sharp.turn.to_degrees() - 20.0).abs() < 1.0 && sharp.trust() == 0.0 && sharp.corner_error() > 0.1, "{sharp:?}");
        let curved = probe(&block(0.1, 120, |x| 0.5 * x * x, |_, y| pull(hole(y))));
        assert!(curved.turn < 0.01 && curved.trust() == 1.0, "{curved:?}");
        // The exponent of the corner's stress field: sin λγ = −λ sin γ for γ = π + θ.
        for turn in [0.05f64, 0.1, 0.17] {
            let gamma = std::f64::consts::PI + turn;
            let residual = |l: f64| (l * gamma).sin() + l * gamma.sin();
            let (mut low, mut high) = (0.6, 1.0 - 1e-6);
            for _ in 0..60 {
                let middle = 0.5 * (low + high);
                if residual(low) * residual(middle) <= 0.0 { high = middle } else { low = middle }
            }
            let exact = 1.0 - low;
            assert!((turn * std::f64::consts::FRAC_2_PI / exact - 1.0).abs() < 0.12, "{turn}: {exact}");
        }
    }

    /// A rough mesh can put the peak of a sharp corner on the node beside it, so a corner within one
    /// element counts, and one further away does not. At a symmetry plane only half of a corner is there.
    #[test]
    fn a_corner_beside_the_node_or_at_a_symmetry_plane_counts() {
        // The allowance is gone at 10°.
        assert_eq!(probe(&block(0.1, 120, |x| 5f64.to_radians().tan() * x.abs(), |_, y| pull(hole(y)))).trust(), 0.0);
        let slope = 10f64.to_radians().tan();
        let beside = |x0: f64| probe(&block(0.1, 120, |x| slope * (x - x0).abs(), |_, y| pull(hole(y))));
        for x0 in [-0.1, 0.1] {
            let p = beside(x0);
            assert!((p.turn.to_degrees() - 20.0).abs() < 1.0 && p.trust() == 0.0 && p.stress_factor(1.0) == 1.0, "{x0}: {p:?}");
            // The steep line is still the one kept, so that the caller can say why there is no allowance.
            assert!(p.notched() && p.radius < 1.5, "{x0}: {p:?}");
        }
        // On a slope of 10° the stress along x meets the surface at that angle.
        assert!(beside(0.2).turn.to_degrees() < 20.5);
        for (slope, turn) in [(slope, 20.0), (-slope, 0.0), (0.0, 0.0), (1.0, 90.0), (4.0, 151.9)] {
            let b = block(0.1, 20, |x| slope * x, |_, y| pull(hole(y)));
            let mesh = Mesh::new(&b.points, &b.elements, &b.stress).expect("a sound mesh");
            let end = b.points.iter().position(|p| (p[0] + 0.3).abs() < 1e-9 && (p[1] + 0.3 * slope).abs() < 1e-9 && (p[2] - 0.1).abs() < 1e-9);
            let got = mesh.fold(end.expect("a node on the end face"), [1.0, 0.0, 0.0]).to_degrees();
            assert!((got - turn).abs() < 0.1, "slope {slope}: {got}");
        }
    }

    /// The scatter of a solved stress is no notch: an excess of up to 1% over the straight line counts for
    /// nothing, and one from 3% in full.
    #[test]
    fn a_small_excess_is_no_notch() {
        let p = |nominal| Profile { element_size: 0.1, radius: 1.0, nominal, surface_load: 0.0, depth: 10.0, fold: 0.0, turn: 0.0 };
        assert!(!p(0.995).notched() && p(0.995).stress_factor(1.0) == 1.0);
        assert!(p(0.98).notched() && p(0.98).trust() > 0.0 && p(0.98).trust() < 1.0);
        assert!(p(0.96).trust() == 1.0 && (p(0.96).stress_factor(1.0) - 0.98).abs() < 1e-12);
    }

    #[test]
    fn hostile_meshes_are_refused_or_give_no_profile() {
        let good = block(0.5, 4, |_| 0.0, |_, y| pull(hole(y)));
        assert!(Mesh::new(&good.points, &good.elements, &good.stress[1..]).is_none());
        assert!(Mesh::new(&good.points, &[vec![0, 1, 2, 9_999_999]], &good.stress).is_none());
        assert!(Mesh::new(&good.points, &[vec![0, 1, 2]], &good.stress).is_none());
        assert!(Mesh::new(&[], &[], &[]).is_none());
        let flat = vec![[0.0; 3]; good.points.len()];
        let mesh = Mesh::new(&flat, &good.elements, &good.stress).expect("indices are sound");
        assert!(mesh.probe(good.middle).is_none() && mesh.probe(9_999_999).is_none());
        for bad in [f64::NAN, f64::INFINITY, 0.0] {
            let stress = vec![pull(bad); good.points.len()];
            let mesh = Mesh::new(&good.points, &good.elements, &stress).expect("indices are sound");
            assert!(mesh.probe(good.middle).is_none(), "{bad}");
        }
    }
}
