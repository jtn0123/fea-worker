//! Where a dropped part first meets the floor, and the mesh the contact there needs.
//!
//! A rounded surface meets a flat floor through a patch far smaller than the part: a steel ball of
//! 8 mm dropped 5 mm touches over a spot 0.24 mm wide. The force, the time of contact and the
//! stress all follow from that patch, so a mesh sized for the part gets them wrong. The patch is
//! estimated here from the classical theory of Hertz for the quasi-static impact of a body of the
//! part's mass (K. L. Johnson, *Contact Mechanics*, 1985, §4.2 and §11.4), and the mesh is made
//! finer around it.

use std::collections::BTreeMap;
use std::f64::consts::{FRAC_2_PI, FRAC_PI_2, PI};

use fieldcraft_mesh::size::Region;
use fieldcraft_mesh::tet::geometry::closest_on_triangle;
use fx_sim_wire::{WireAnalyticSurface, WireGeometry, WireMaterial};

use crate::vec3_norm;

type V3 = [f64; 3];

/// Two heights over the floor within this share of the part's size are the same.
const SAME_HEIGHT: f64 = 1e-6;
/// Two facets meeting at less than this cosine meet at an edge rather than approximate a curve.
const SMOOTH_COS: f64 = 0.8;
/// The elements at the contact, as shares of the patch's half width: at a point, along a line, and
/// at a sharp corner, where only the floor force can be resolved.
pub const POINT_SIZE: f64 = 0.3;
const LINE_SIZE: f64 = 2.0;
const CORNER_SIZE: f64 = 0.5;
/// The fine zone reaches this many half widths around the contact.
const REACH: f64 = 1.5;
/// A flat face counts as level while the line of contact runs over it faster than half as fast as a
/// wave: until then every part of it meets the floor as a flat landing, in a wave of its own.
const NEARLY_LEVEL: f64 = 2.0;
/// The tilt (rad) of a flat that counts as none.
const LEVEL: f64 = 1e-6;
/// A wave runs no farther than this share of the way of the line of contact while each part of a
/// tilted flat still gives the force of a level one: its corrections go with the square.
const LIKE_LEVEL: f64 = 0.25;
/// A rounded surface touches along a line while the line rises by no more than this many times the
/// depth to which the blow presses it.
const NEARLY_LEVEL_LINE: f64 = 10.0;
/// A line of contact gets at most this many elements along it.
const LINE_ELEMENTS: f64 = 150.0;
/// Elements this many times larger than those do not resolve the patch: along a line and at a corner
/// not the force, at a point not the stress.
const RESOLVED: f64 = 2.0;
pub const POINT_RESOLVED: f64 = 1.5;
/// The elements along a line, as a share of its half width, that resolve the stress there too.
const LINE_STRESS_SIZE: f64 = 0.45;
/// The mesh at a contact is sized so that the run takes no more than about this many increments.
const REFINED_INCREMENTS: f64 = 100_000.0;
/// The time increment, before the study's scale, of a quadratic mesh of element size `h` is about
/// this share of the time a wave takes to cross `h` (measured on the graded meshes of a sphere).
const INCREMENT_SHARE: f64 = 0.12;
/// Elements through the wall over a flat landing. A plate 2 mm thick has the force of the plane
/// wave within 3% with two and 13 to 16% low with one or less: the pulse of a coarse mesh is as long
/// as the time the plate stays on the floor.
pub const WALL_ELEMENTS: f64 = 2.0;
/// Elements across a small flat that lands.
pub const PAD_ELEMENTS: f64 = 4.0;
/// A mesh over a flat landing is made finer when the run then takes no more than about this many
/// element updates (some seven minutes), with this volume per element of size `h` as a share of `h³`
/// and this increment as a share of the time a wave takes to cross `h` (measured on plates).
const FLAT_UPDATES: f64 = 1e9;
pub const ELEMENT_VOLUME: f64 = 0.17;
const FLAT_INCREMENT_SHARE: f64 = 0.07;
/// Points of a flat at which the wall over it is measured, about.
const WALL_SAMPLES: usize = 200;

/// One place where a body meets the floor.
#[derive(Debug, Clone, PartialEq)]
pub enum Strike {
    /// Flat on a face.
    Face(Flat),
    /// On a rounded surface, with the patch it spreads over.
    Rounded(Patch),
    /// On a curved face whose curvature the study does not carry, around this point.
    Freeform(V3),
    /// On a sharp edge, with the flat pressed into it when the material yields (else its half width
    /// is zero).
    Edge(Patch),
    /// On a sharp corner, with the patch it is pressed into.
    Corner(Patch),
}

/// A flat that lands level.
#[derive(Debug, Clone, PartialEq)]
pub struct Flat {
    pub triangles: Vec<[V3; 3]>,
    /// Out of the body.
    pub normal: V3,
    /// The angle between it and the floor (rad).
    pub tilt: f64,
    /// Parts of its area with the thickness of the body over them.
    walls: Vec<Wall>,
    /// Four times its area over its perimeter: the side of a square.
    pub width: f64,
}

/// A part of a flat.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Wall {
    area: f64,
    /// The thickness of the body over it.
    thickness: f64,
    /// Its height over the lowest part.
    height: f64,
}

/// Whether a sharp inner corner of `g` runs within `reach` of `p`: an edge where two facets meet at
/// an angle inside the part, as between a wall and its foot. A fillet turns in smaller steps. The
/// facets need not share vertices: each CAD face may have its own.
pub fn inner_corner_near(g: &WireGeometry, p: V3, reach: f64) -> bool {
    let point = |i: u32| g.positions_m.get(i as usize).copied();
    let close = |t: &[V3; 3]| {
        (0..3).all(|k| {
            let (low, high) = t.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), q| (l.min(q[k]), h.max(q[k])));
            low - reach <= p[k] && p[k] <= high + reach
        })
    };
    let facets = g.triangles.iter().filter_map(|t| Some([point(t[0])?, point(t[1])?, point(t[2])?])).filter(close);
    let facets: Vec<([V3; 3], V3)> = facets.filter_map(|t| Some((t, unit(cross(minus(t[1], t[0]), minus(t[2], t[0])))?))).collect();
    let same = 1e-3 * reach;
    let at_one_point = |a: V3, b: V3| vec3_norm(minus(a, b)) <= same;
    facets.iter().enumerate().any(|(k, (a, na))| {
        facets.iter().skip(k + 1).filter(|(_, nb)| dot(*na, *nb) < SMOOTH_COS).any(|(b, _)| {
            let shared: Vec<V3> = a.iter().copied().filter(|q| b.iter().any(|r| at_one_point(*q, *r))).collect();
            let [from, to] = shared.as_slice() else { return false };
            let edge = Patch { from: *from, to: *to, half_width: 0.0, fineness: 1.0, coarsest: 1.0, off_level: 0.0 };
            let inside = b.iter().any(|r| dot(minus(*r, *from), *na) > same);
            inside && edge.distance(p) <= reach
        })
    })
}

/// How wide the facets of `g` within `reach` of `p` are that stand for a curved surface (m): the longest
/// way across one from an edge in which it meets its neighbour at a small angle. `None` if all is flat
/// or sharp there.
pub fn facets_near(g: &WireGeometry, p: V3, reach: f64) -> Option<f64> {
    let point = |i: u32| g.positions_m.get(i as usize).copied();
    let facets = || g.triangles.iter().filter_map(|t| Some([point(t[0])?, point(t[1])?, point(t[2])?]));
    let normal = |[a, b, c]: &[V3; 3]| unit(cross(minus(*b, *a), minus(*c, *a)));
    let apart = |[a, b, c]: &[V3; 3]| vec3_norm(minus(closest_on_triangle(p, *a, *b, *c), p));
    let nearest = facets().map(|t| apart(&t)).fold(f64::INFINITY, f64::min);
    let close: Vec<[V3; 3]> = facets().filter(|t| apart(t) <= reach.max(nearest * (1.0 + 1e-9))).collect();
    // Only a facet with a corner among theirs can share an edge with one of them.
    let ends = |k: usize| close.iter().flatten().map(|q| q[k]).fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), x| (l.min(x), h.max(x)));
    let size = close.iter().flatten().map(|q| vec3_norm(minus(*q, p))).fold(0.0, f64::max);
    let same = 1e-6 * size;
    let bounds = [ends(0), ends(1), ends(2)];
    let within = |q: &V3| q.iter().zip(bounds).all(|(x, (low, high))| low - same <= *x && *x <= high + same);
    let around: Vec<[V3; 3]> = facets().filter(|t| t.iter().any(within)).collect();
    let soup = WireGeometry {
        positions_m: around.iter().flatten().copied().collect(),
        triangles: (0..around.len() as u32).map(|t| [3 * t, 3 * t + 1, 3 * t + 2]).collect(),
        tri_face: vec![0; around.len()],
        faces: Vec::new(),
        cad_volume_m3: None,
        weld_distance_m: g.weld_distance_m,
    };
    /// A facet at an edge: whether it is close, its normal and how wide it is across the edge.
    type Beside = (bool, V3, f64);
    let mut edges: BTreeMap<(u32, u32), Vec<Beside>> = BTreeMap::new();
    for (t, [a, b, c]) in around.iter().zip(welded(&soup, same).triangles) {
        let Some(n) = normal(t) else { continue };
        let near = apart(t) <= reach.max(nearest * (1.0 + 1e-9));
        let area = vec3_norm(cross(minus(t[1], t[0]), minus(t[2], t[0])));
        for (from, to, long) in [(a, b, minus(t[1], t[0])), (b, c, minus(t[2], t[1])), (c, a, minus(t[0], t[2]))] {
            edges.entry((from.min(to), from.max(to))).or_default().push((near, n, area / vec3_norm(long)));
        }
    }
    let curved = |a: V3, b: V3| (1e-6..SMOOTH_COS.acos()).contains(&vec3_norm(cross(a, b)).atan2(dot(a, b)));
    let mut widest: Option<f64> = None;
    for meeting in edges.values() {
        for (k, (near, n, across)) in meeting.iter().enumerate() {
            // More than two facets at an edge are no surface; a few will do to see whether it turns.
            let turns = || meeting.iter().take(8).enumerate().any(|(other, (_, m, _))| other != k && curved(*n, *m));
            if *near && widest.is_none_or(|w| *across > w) && turns() {
                widest = Some(*across);
            }
        }
    }
    widest
}

/// An estimated contact patch: around a point, or along a line.
#[derive(Debug, Clone, PartialEq)]
pub struct Patch {
    /// The ends of the line where the surface first touches (equal for a point).
    pub from: V3,
    pub to: V3,
    /// The smaller half width at the largest force (m).
    pub half_width: f64,
    /// The size of its elements as a share of the half width.
    fineness: f64,
    /// The size of its elements, as a share of the half width, above which it is not resolved.
    coarsest: f64,
    /// How far one end of a line is above the other, as a share of the depth to which the blow would
    /// press a level one.
    pub off_level: f64,
}

fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn along(a: V3, s: f64, b: V3) -> V3 {
    std::array::from_fn(|k| a[k] + s * b[k])
}

fn minus(a: V3, b: V3) -> V3 {
    along(a, -1.0, b)
}

fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn unit(a: V3) -> Option<V3> {
    let l = vec3_norm(a);
    (l > 0.0 && l.is_finite()).then(|| a.map(|c| c / l))
}

/// The lowest line of a rounded surface: its ends, and the two principal radii there.
#[derive(Clone, Copy)]
struct Lowest {
    from: V3,
    to: V3,
    radii: [f64; 2],
}

/// Where the whole (untrimmed) surface `a` of a face with vertices `points` is lowest along `n`.
fn lowest_of(a: &WireAnalyticSurface, n: V3, points: &[V3]) -> Option<Lowest> {
    match *a {
        WireAnalyticSurface::Sphere { center_m, radius_m } => {
            let p = along(center_m, -radius_m, n);
            Some(Lowest { from: p, to: p, radii: [radius_m; 2] })
        }
        WireAnalyticSurface::Cylinder { origin_m, axis, radius_m } => {
            let axis = unit(axis)?;
            let at = points.iter().map(|&p| dot(minus(p, origin_m), axis));
            let (lo, hi) = at.fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), t| (lo.min(t), hi.max(t)));
            let foot = along(origin_m, -radius_m, unit(along(n, -dot(axis, n), axis))?);
            (lo < hi).then(|| Lowest { from: along(foot, lo, axis), to: along(foot, hi, axis), radii: [radius_m, f64::INFINITY] })
        }
        WireAnalyticSurface::Torus { center_m, axis, major_m, minor_m } => {
            let axis = unit(axis)?;
            let flat = along(n, -dot(n, axis), axis);
            let tilt = vec3_norm(flat);
            // Standing on its rim (`tilt` 0) it touches along a circle, which no line stands for.
            let out = unit(flat).filter(|_| tilt > 1e-3)?;
            let p = along(along(center_m, -major_m, out), -minor_m, n);
            Some(Lowest { from: p, to: p, radii: [minor_m, minor_m + major_m / tilt] })
        }
        WireAnalyticSurface::Plane { .. } | WireAnalyticSurface::Cone { .. } => None,
    }
}

/// What drives a body into the floor.
#[derive(Clone, Copy)]
struct Blow {
    mass: f64,
    /// Toward the floor (m/s).
    speed: f64,
    /// `E / (1 − ν²)`.
    modulus: f64,
    /// The mean pressure of a fully yielded contact, three times the yield stress (Johnson 1985,
    /// §6.3), for a material that can yield.
    hardness: Option<f64>,
}

impl Blow {
    /// The half width of the patch of the rounded surface `at`: the wider of the elastic patch and
    /// the one that takes up the kinetic energy at the hardness.
    fn on_rounded(&self, at: &Lowest) -> f64 {
        let Blow { mass, speed, modulus, hardness } = *self;
        let energy = 0.5 * mass * speed * speed;
        let [small, large] = at.radii;
        let length = vec3_norm(minus(at.to, at.from));
        if length > 0.0 {
            // A line: the approach is close to `4 F / (π E* L)`, a spring.
            let force = speed * (0.25 * PI * modulus * length * mass).sqrt();
            let elastic = (4.0 * force * small / (PI * modulus * length)).sqrt();
            return elastic.max(hardness.map_or(0.0, |p| (1.5 * energy * small / (p * length)).cbrt()));
        }
        let radius = (small * large).sqrt();
        let approach = (2.5 * energy / (4.0 / 3.0 * modulus * radius.sqrt())).powf(0.4);
        let elastic = (radius * approach).sqrt();
        elastic.max(hardness.map_or(0.0, |p| (4.0 * energy * radius / (PI * p)).powf(0.25))) * (small / large).cbrt()
    }

    /// The half width of the flat on an edge of this `length` whose faces rise from the floor at a
    /// mean cotangent `slope`, at the hardness.
    fn on_edge(&self, slope: f64, length: f64) -> Option<f64> {
        let energy = 0.5 * self.mass * self.speed * self.speed;
        self.hardness.map(|p| (energy * slope / (p * length)).sqrt())
    }

    /// The half width of the flat on a corner whose edges rise from the floor at a mean cotangent
    /// `slope`, taken as a cone: `F = (2/π) E* s δ²` over a radius `(2/π) s δ` (Johnson 1985,
    /// §5.2), or the hardness over a radius `s δ`.
    fn on_corner(&self, slope: f64) -> f64 {
        let energy = 0.5 * self.mass * self.speed * self.speed;
        let elastic = FRAC_2_PI * slope * (3.0 * energy * FRAC_PI_2 / (self.modulus * slope)).cbrt();
        elastic.max(self.hardness.map_or(0.0, |p| slope * (3.0 * energy / (PI * p * slope * slope)).cbrt()))
    }
}

/// `g` with the vertices within `same` of an earlier one replaced by it, in the triangles: a
/// tessellation may give each face, or each facet, points of its own.
fn welded(g: &WireGeometry, same: f64) -> WireGeometry {
    let mut out = g.clone();
    if !(same.is_finite() && same > 0.0) {
        return out;
    }
    let mut grid: BTreeMap<[i64; 3], Vec<(u32, V3)>> = BTreeMap::new();
    let mut first = Vec::with_capacity(g.positions_m.len());
    for (v, &p) in (0..).zip(&g.positions_m) {
        let cell = p.map(|c| (c / same).floor() as i64);
        let near = (0..27)
            .filter_map(|k: i64| {
                grid.get(&[cell[0].saturating_add(k % 3 - 1), cell[1].saturating_add(k / 3 % 3 - 1), cell[2].saturating_add(k / 9 - 1)])
            })
            .flatten()
            .filter(|(_, q)| vec3_norm(minus(*q, p)) <= same)
            .map(|(u, _)| *u)
            .min();
        if near.is_none() {
            grid.entry(cell).or_default().push((v, p));
        }
        first.push(near.unwrap_or(v));
    }
    for v in out.triangles.iter_mut().flatten() {
        *v = first.get(*v as usize).copied().unwrap_or(*v);
    }
    out
}

/// Vertices of a tessellation at one height, joined by its edges, with nothing lower beside them:
/// a corner, an edge or a flat that points at the floor.
struct Foot {
    vertices: Vec<u32>,
    /// The facets that meet them, with how many of their corners belong to them.
    facets: Vec<(usize, usize)>,
}

/// The local minima of the heights of `g`'s vertices along `n` up to `ceiling`. Heights within
/// `same` are one.
fn feet(g: &WireGeometry, heights: &[f64], ceiling: f64, same: f64) -> Vec<Foot> {
    let at = |v: u32| heights.get(v as usize).copied().unwrap_or(f64::INFINITY);
    let mut group: Vec<u32> = (0..heights.len() as u32).collect();
    fn root(group: &mut [u32], mut v: u32) -> u32 {
        while let Some(&up) = group.get(v as usize) {
            if up == v {
                break;
            }
            let next = group.get(up as usize).copied().unwrap_or(up);
            if let Some(slot) = group.get_mut(v as usize) {
                *slot = next;
            }
            v = next;
        }
        v
    }
    let edges = || g.triangles.iter().flat_map(|t| [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])]);
    for (a, b) in edges() {
        if at(a) <= ceiling && (at(a) - at(b)).abs() <= same {
            let (a, b) = (root(&mut group, a), root(&mut group, b));
            if let Some(slot) = group.get_mut(a as usize) {
                *slot = b;
            }
        }
    }
    let mut lower = vec![false; heights.len()];
    for (a, b) in edges() {
        for (high, low) in [(a, b), (b, a)] {
            if at(high) <= ceiling && at(low) < at(high) - same {
                let r = root(&mut group, high);
                if let Some(l) = lower.get_mut(r as usize) {
                    *l = true;
                }
            }
        }
    }
    let mut used = vec![false; heights.len()];
    for &v in g.triangles.iter().flatten() {
        if let Some(u) = used.get_mut(v as usize) {
            *u = true;
        }
    }
    let mut slot = vec![usize::MAX; heights.len()];
    let mut feet: Vec<Foot> = Vec::new();
    for v in 0..heights.len() as u32 {
        let r = root(&mut group, v) as usize;
        if !used.get(v as usize).is_some_and(|u| *u) || at(v) > ceiling || lower.get(r).is_none_or(|l| *l) {
            continue;
        }
        let Some(index) = slot.get_mut(r) else { continue };
        if *index == usize::MAX {
            *index = feet.len();
            feet.push(Foot { vertices: Vec::new(), facets: Vec::new() });
        }
        if let Some(foot) = feet.get_mut(*index) {
            foot.vertices.push(v);
        }
    }
    for (t, corners) in g.triangles.iter().enumerate() {
        let of: Vec<usize> = corners
            .iter()
            .filter(|v| at(**v) <= ceiling)
            .filter_map(|&v| slot.get(root(&mut group, v) as usize).copied())
            .filter(|&i| i != usize::MAX)
            .collect();
        for (k, &i) in of.iter().enumerate() {
            if !of.iter().take(k).any(|&j| j == i)
                && let Some(foot) = feet.get_mut(i)
            {
                foot.facets.push((t, of.iter().filter(|&&j| j == i).count()));
            }
        }
    }
    feet
}

/// The thickness of `g` over points of a flat of `triangles` along `n`: parts of its area with the
/// distance to the next facet above them.
fn walls(g: &WireGeometry, triangles: &[[V3; 3]], n: V3, same: f64) -> Vec<Wall> {
    // The facets over the flat, as edge functions in the plane.
    let Some(e1) = unit(cross(n, if n[0].abs() < 0.6 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] })) else { return Vec::new() };
    let e2 = cross(n, e1);
    let flat = |p: V3| [dot(p, e1), dot(p, e2), dot(p, n)];
    let point = |i: u32| g.positions_m.get(i as usize).copied();
    let above: Vec<[V3; 3]> = g.triangles.iter().filter_map(|t| Some([flat(point(t[0])?), flat(point(t[1])?), flat(point(t[2])?)])).collect();
    let area = |t: &[V3; 3]| 0.5 * vec3_norm(cross(minus(t[1], t[0]), minus(t[2], t[0])));
    let total: f64 = triangles.iter().map(area).sum();
    let mut out = Vec::new();
    // The largest facets carry the samples, each in proportion to its area.
    let mut order: Vec<(f64, &[V3; 3])> = triangles.iter().map(|t| (area(t), t)).collect();
    order.sort_by(|a, b| b.0.total_cmp(&a.0));
    for (a, t) in order.into_iter().take(WALL_SAMPLES) {
        let side = ((WALL_SAMPLES as f64 * a / total).sqrt().ceil() as usize).clamp(1, 16);
        let share = a / (side * side) as f64;
        let corner = |i: usize, j: usize, third: f64| -> V3 {
            let (s, r) = ((i as f64 + third) / side as f64, (j as f64 + third) / side as f64);
            std::array::from_fn(|k| t[0][k] + s * (t[1][k] - t[0][k]) + r * (t[2][k] - t[0][k]))
        };
        for i in 0..side {
            for j in 0..side - i {
                for (third, inside) in [(1.0 / 3.0, true), (2.0 / 3.0, i + j + 1 < side)] {
                    if !inside {
                        continue;
                    }
                    let p = flat(corner(i, j, third));
                    let up = above.iter().filter_map(|t| {
                        let side = |a: V3, b: V3| (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]);
                        let [u, v, w] = [side(t[1], t[2]), side(t[2], t[0]), side(t[0], t[1])];
                        let sum = u + v + w;
                        (sum != 0.0 && [u, v, w].iter().all(|x| x * sum >= 0.0)).then(|| (u * t[0][2] + v * t[1][2] + w * t[2][2]) / sum - p[2])
                    });
                    let wall = up.filter(|h| *h > 10.0 * same).fold(f64::INFINITY, f64::min);
                    if wall.is_finite() {
                        out.push(Wall { area: share, thickness: wall, height: p[2] });
                    }
                }
            }
        }
    }
    let low = out.iter().map(|w| w.height).fold(f64::INFINITY, f64::min);
    out.iter_mut().for_each(|w| w.height -= low);
    out
}

/// The `heights` of `g`'s vertices with every flat face that is level but for a `tilt` (rad) put at its
/// lowest.
fn levelled(g: &WireGeometry, n: V3, mut heights: Vec<f64>, tilt: f64) -> Vec<f64> {
    let point = |i: u32| g.positions_m.get(i as usize).copied();
    // Per CAD face: whether all its facets are that level and face the floor, and its lowest vertex.
    let mut faces: BTreeMap<u32, (bool, f64)> = BTreeMap::new();
    for (t, face) in g.triangles.iter().zip(&g.tri_face) {
        let [Some(a), Some(b), Some(c)] = [point(t[0]), point(t[1]), point(t[2])] else { continue };
        let Some(m) = unit(cross(minus(b, a), minus(c, a))) else { continue };
        let curved = !matches!(g.faces.get(*face as usize).and_then(|f| f.analytic.as_ref()), None | Some(WireAnalyticSurface::Plane { .. }));
        let level = !curved && dot(m, n) < 0.0 && vec3_norm(cross(m, n)) <= tilt;
        let low = [a, b, c].map(|p| dot(p, n)).into_iter().fold(f64::INFINITY, f64::min);
        let entry = faces.entry(*face).or_insert((true, f64::INFINITY));
        *entry = (entry.0 && level, entry.1.min(low));
    }
    for (t, face) in g.triangles.iter().zip(&g.tri_face) {
        if let Some((true, low)) = faces.get(face) {
            for v in t {
                if let Some(h) = heights.get_mut(*v as usize) {
                    *h = h.min(*low);
                }
            }
        }
    }
    heights
}

/// The places where a body of geometry `g` and `material` meets the floor of normal `n`, reaching it
/// at `speed`: the lowest, and every other that the give of the lowest lets touch in the same blow.
pub fn strikes(g: &WireGeometry, material: &WireMaterial, speed: f64, n: V3) -> Vec<Strike> {
    let point = |i: u32| g.positions_m.get(i as usize).copied();
    let Some(&first) = g.positions_m.first() else { return Vec::new() };
    let Some(density) = material.density_kg_m3 else { return Vec::new() };
    let heights: Vec<f64> = g.positions_m.iter().map(|&p| dot(p, n)).collect();
    let low = heights.iter().copied().fold(f64::INFINITY, f64::min);
    let size = g.positions_m.iter().map(|&p| vec3_norm(minus(p, first))).fold(0.0, f64::max);
    let same = SAME_HEIGHT * size;
    let g = &welded(g, same);
    let corners = |t: &[u32; 3]| Some([point(t[0])?, point(t[1])?, point(t[2])?]);
    let volume: f64 =
        g.triangles.iter().filter_map(corners).map(|[a, b, c]| dot(minus(a, first), cross(minus(b, first), minus(c, first))) / 6.0).sum();
    let blow = Blow {
        mass: volume.abs() * density,
        speed,
        modulus: material.young_pa / (1.0 - material.poisson * material.poisson),
        hardness: material.hardening_modulus_pa.and(material.yield_pa).map(|y| 3.0 * y),
    };

    // The rounded faces, by the surfaces they were tessellated from: height, lowest line, face.
    let mut rounded: Vec<(f64, Lowest, usize)> = Vec::new();
    for (f, face) in g.faces.iter().enumerate() {
        let Some(analytic) = face.analytic.as_ref().filter(|_| speed > 0.0) else { continue };
        let triangles: Vec<[V3; 3]> =
            g.triangles.iter().zip(&g.tri_face).filter(|(_, t)| **t as usize == f).filter_map(|(t, _)| corners(t)).collect();
        let points: Vec<V3> = triangles.iter().flatten().copied().collect();
        let Some(at) = lowest_of(analytic, n, &points) else { continue };
        // A line that rises too far touches at its end instead.
        let rise = dot(minus(at.to, at.from), n).abs();
        if rise > same && rise > NEARLY_LEVEL_LINE * blow.on_rounded(&at).powi(2) / at.radii[0] {
            continue;
        }
        // The face covers that line if its nearest facet is no farther than a facet's sagitta.
        let middle = along(at.from, 0.5, minus(at.to, at.from));
        let covered = triangles.iter().any(|t| {
            let edge = (0..3).map(|k| vec3_norm(minus(t[k], t[(k + 1) % 3]))).fold(0.0, f64::max);
            let sagitta = edge * edge / (4.0 * at.radii[0]);
            let [a, b, c] = *t;
            vec3_norm(minus(closest_on_triangle(middle, a, b, c), middle)) <= sagitta + same
        });
        // Two halves of one surface meet at the seam between them.
        let near = |a: V3, b: V3| vec3_norm(minus(a, b)) <= 10.0 * same;
        let twin = |b: &Lowest| (near(at.from, b.from) && near(at.to, b.to)) || (near(at.from, b.to) && near(at.to, b.from));
        if covered && !rounded.iter().any(|(_, b, _)| twin(b)) {
            rounded.push((dot(at.from, n).min(dot(at.to, n)), at, f));
        }
    }

    // How far the lowest place gives lets others touch: at least as far as the body moves while a
    // wave crosses it.
    let crossing = speed * size / (blow.modulus / density).sqrt();
    let heights = levelled(g, n, heights, NEARLY_LEVEL * crossing / size);
    let mut ceiling = low + same;
    let mut places = Vec::new();
    for _ in 0..2 {
        let found = places_up_to(g, n, &heights, (ceiling, same), &rounded);
        let share = Blow { mass: blow.mass / found.len().max(1) as f64, ..blow };
        let sized: Vec<(Strike, f64)> = found.into_iter().map(|p| p.sized(&share, (g, n), size, same)).collect();
        ceiling = low + sized.iter().map(|(_, give)| *give).fold(crossing, f64::max).max(same);
        places = sized.into_iter().map(|(strike, _)| strike).collect();
    }
    places
}

/// A place on the floor before the blow gives it a size.
enum Place {
    Flat(Vec<[V3; 3]>),
    Rounded(Lowest),
    Freeform(V3),
    /// An edge (or a corner, its ends the same) and the mean cotangent at which the surface rises
    /// from it.
    Sharp(V3, V3, f64),
}

impl Place {
    /// The strike of a body of this `size` with its share of the blow, and how far the body comes
    /// down over it.
    fn sized(self, blow: &Blow, (g, n): (&WireGeometry, V3), size: f64, same: f64) -> (Strike, f64) {
        match self {
            Place::Flat(triangles) => {
                let walls = walls(g, &triangles, n, same);
                let area = |t: &[V3; 3]| 0.5 * vec3_norm(cross(minus(t[1], t[0]), minus(t[2], t[0])));
                let same_point = |a: V3, b: V3| vec3_norm(minus(a, b)) <= same;
                let sides: Vec<(V3, V3)> = triangles.iter().flat_map(|t| [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])]).collect();
                // A side with a facet on both hands is inside the flat. Beyond a few hundred facets
                // the flat is a large one and its width does not matter.
                let rim: f64 = if sides.len() > 3000 {
                    0.0
                } else {
                    let inside = |a: V3, b: V3| sides.iter().any(|(c, d)| same_point(a, *d) && same_point(b, *c));
                    sides.iter().filter(|(a, b)| !inside(*a, *b)).map(|(a, b)| vec3_norm(minus(*a, *b))).sum()
                };
                let width = if rim > 0.0 { 4.0 * triangles.iter().map(area).sum::<f64>() / rim } else { size };
                let normal = triangles.iter().find_map(|t| unit(cross(minus(t[1], t[0]), minus(t[2], t[0])))).unwrap_or(n.map(|c| -c));
                let tilt = vec3_norm(cross(normal, n));
                (Strike::Face(Flat { triangles, normal, tilt, walls, width }), 0.0)
            }
            Place::Rounded(at) => {
                let half_width = blow.on_rounded(&at);
                let (fineness, times) = if at.from == at.to { (POINT_SIZE, POINT_RESOLVED) } else { (LINE_SIZE, RESOLVED) };
                let depth = half_width * half_width / at.radii[0];
                let off_level = dot(minus(at.to, at.from), n).abs() / depth;
                (Strike::Rounded(Patch { from: at.from, to: at.to, half_width, fineness, coarsest: times * fineness, off_level }), depth)
            }
            Place::Freeform(p) => (Strike::Freeform(p), 0.0),
            Place::Sharp(from, to, slope) if from == to => {
                let half_width = blow.on_corner(slope).min(0.25 * size);
                (
                    Strike::Corner(Patch { from, to, half_width, fineness: CORNER_SIZE, coarsest: RESOLVED * CORNER_SIZE, off_level: 0.0 }),
                    FRAC_PI_2 * half_width / slope.max(1e-3),
                )
            }
            Place::Sharp(from, to, slope) => {
                let half_width = blow.on_edge(slope, vec3_norm(minus(to, from))).map_or(0.0, |b| b.min(0.25 * size));
                (
                    Strike::Edge(Patch { from, to, half_width, fineness: LINE_SIZE, coarsest: RESOLVED * LINE_SIZE, off_level: 0.0 }),
                    half_width / slope.max(1e-3),
                )
            }
        }
    }
}

/// The places of `g` no higher than `ceiling`, with the lowest lines of its `rounded` faces.
fn places_up_to(g: &WireGeometry, n: V3, heights: &[f64], (ceiling, same): (f64, f64), rounded: &[(f64, Lowest, usize)]) -> Vec<Place> {
    let point = |i: u32| g.positions_m.get(i as usize).copied();
    let corners = |t: usize| g.triangles.get(t).and_then(|t| Some([point(t[0])?, point(t[1])?, point(t[2])?]));
    let normal = |[a, b, c]: [V3; 3]| unit(cross(minus(b, a), minus(c, a)));
    let face_of = |t: usize| g.tri_face.get(t).map_or(usize::MAX, |f| *f as usize);
    let down = n.map(|c| -c);
    let mut out = Vec::new();
    let mut flats: Vec<[V3; 3]> = Vec::new();
    for mut foot in feet(g, heights, ceiling, same) {
        // A facet without an area says nothing about the shape.
        foot.facets.retain(|&(t, _)| corners(t).and_then(normal).is_some());
        // A facet that lies on the floor is a flat face of the part only if its CAD face is flat: a
        // curved face lands as easily on a facet of its tessellation as on a vertex. A face of
        // unknown shape is flat if all of it lies on the floor, or if none of the facets around the
        // one on the floor carries on smoothly from it.
        let facing = |t: usize| corners(t).and_then(normal).map_or(-1.0, |m| dot(m, down));
        let curves_away = |f: usize| foot.facets.iter().any(|&(t, count)| face_of(t) == f && count < 3 && facing(t) > SMOOTH_COS);
        let smooth_neighbour = foot.facets.iter().any(|&(t, count)| count == 2 && facing(t) > SMOOTH_COS);
        let is_flat = |t: usize| match g.faces.get(face_of(t)).and_then(|face| face.analytic.as_ref()) {
            Some(WireAnalyticSurface::Plane { .. }) => true,
            Some(_) => false,
            None => !smooth_neighbour || !curves_away(face_of(t)),
        };
        let level: Vec<usize> = foot.facets.iter().filter(|(_, count)| *count == 3).map(|(t, _)| *t).collect();
        let flat: Vec<[V3; 3]> = level.iter().filter(|t| is_flat(**t)).filter_map(|&t| corners(t)).collect();
        if !flat.is_empty() {
            flats.extend(&flat);
            out.push(Place::Flat(flat));
            continue;
        }
        if foot.facets.iter().any(|&(t, _)| rounded.iter().any(|(h, _, f)| *f == face_of(t) && *h <= ceiling)) {
            continue;
        }
        // Along a line of contact only the facets that meet in it say whether it is an edge: at its
        // ends there are others.
        let along_line = foot.facets.iter().any(|(_, count)| *count == 2);
        let meeting: Vec<V3> =
            foot.facets.iter().filter(|(_, count)| !along_line || *count == 2).filter_map(|&(t, _)| corners(t).and_then(normal)).collect();
        let sharp = meeting.iter().any(|a| meeting.iter().any(|b| dot(*a, *b) < SMOOTH_COS));
        let touching: Vec<V3> = foot.vertices.iter().filter_map(|&v| point(v)).collect();
        // The ends of the edge (the same point for a corner), and the mean cotangent at which the
        // surface rises from it.
        let farthest = |from: V3| touching.iter().copied().max_by(|a, b| vec3_norm(minus(*a, from)).total_cmp(&vec3_norm(minus(*b, from))));
        let Some(from) = touching.first().and_then(|&p| farthest(p)) else { continue };
        let to = farthest(from).unwrap_or(from);
        if !level.is_empty() || !sharp {
            out.push(Place::Freeform(along(from, 0.5, minus(to, from))));
            continue;
        }
        let axis = unit(minus(to, from)).filter(|_| vec3_norm(minus(to, from)) > same);
        let rise = |p: V3| {
            let e = minus(p, from);
            let height = dot(e, n);
            let out = along(e, -height, n);
            vec3_norm(axis.map_or(out, |a| along(out, -dot(out, a), a))) / height.max(same)
        };
        let of_foot = |v: &u32| foot.vertices.contains(v);
        let others: Vec<V3> = foot
            .facets
            .iter()
            .filter_map(|&(t, _)| g.triangles.get(t))
            .flat_map(|t| t.iter().filter(|v| !of_foot(v)).filter_map(|&v| point(v)))
            .collect();
        let slope = others.iter().map(|p| rise(*p)).sum::<f64>() / others.len().max(1) as f64;
        out.push(Place::Sharp(from, if axis.is_some() { to } else { from }, slope));
    }
    // A fillet that runs into a flat on the floor is part of its rim.
    let on_a_flat = |p: V3| flats.iter().any(|[a, b, c]| vec3_norm(minus(closest_on_triangle(p, *a, *b, *c), p)) <= 100.0 * same);
    for (height, at, _) in rounded {
        if *height <= ceiling && !on_a_flat(along(at.from, 0.5, minus(at.to, at.from))) {
            out.push(Place::Rounded(*at));
        }
    }
    out
}

/// What a study leaves for the mesh at a contact.
#[derive(Debug, Clone, Copy)]
pub struct Budget {
    /// The study's mesh size over the automatic one, so that a mesh study refines the contact too.
    pub coarseness: f64,
    /// The study's mesh size on the body (m).
    pub mesh_size: f64,
    /// Elements wanted through the wall over a flat landing.
    pub wall_elements: f64,
    /// The simulated time over the usual share of the stable increment (s).
    pub time_s: f64,
    /// The dilatational wave speed of the body (m/s).
    pub wave_speed: f64,
}

/// Why a contact is not resolved.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Unresolved {
    /// The run is too long: this share of its duration would do.
    Duration(f64),
    /// Its line is too long for elements that small, however short the run.
    Length,
}

/// The mesh of a contact.
#[derive(Debug, Clone)]
pub struct Refinement {
    /// Where the mesh is made finer, if it is.
    pub region: Option<Region>,
    pub size: f64,
    /// Set when the budget does not resolve the contact.
    pub unresolved: Option<Unresolved>,
}

impl Strike {
    /// The mesh this place needs, as far as the run can afford it (`None`: the study's own will do,
    /// or its size is not known).
    pub fn refinement(&self, budget: Budget) -> Option<Refinement> {
        match self {
            Strike::Face(flat) => flat.refinement(budget),
            Strike::Rounded(patch) | Strike::Corner(patch) | Strike::Edge(patch) => (patch.half_width > 0.0).then(|| patch.refinement(budget)),
            Strike::Freeform(_) => None,
        }
    }

    /// The distance of `p` from the place, for a flat from its plane.
    pub fn distance(&self, p: V3) -> f64 {
        match self {
            Strike::Face(flat) => flat.distance(p),
            Strike::Rounded(patch) | Strike::Corner(patch) | Strike::Edge(patch) => patch.distance(p),
            Strike::Freeform(at) => vec3_norm(minus(p, *at)),
        }
    }

    /// Whether the study meant `p`, a point of the body as it was meshed, to touch the floor here;
    /// `slack` is the size of the elements around it.
    pub fn covers(&self, p: V3, slack: f64) -> bool {
        match self {
            // Every flat, not only this one: a point on the same level lands with it.
            Strike::Face(flat) => flat.distance(p) <= 1e-3 * slack,
            Strike::Rounded(patch) | Strike::Corner(patch) | Strike::Edge(patch) => patch.distance(p) <= RESOLVED * patch.half_width.max(slack),
            Strike::Freeform(at) => vec3_norm(minus(p, *at)) <= 3.0 * slack,
        }
    }
}

impl Flat {
    pub fn area(&self) -> f64 {
        self.triangles.iter().map(|t| 0.5 * vec3_norm(cross(minus(t[1], t[0]), minus(t[2], t[0])))).sum()
    }

    /// The thickness of the body over the thinnest quarter of the flat.
    pub fn wall(&self) -> f64 {
        let mut walls = self.walls.clone();
        walls.sort_by(|a, b| a.thickness.total_cmp(&b.thickness));
        let total: f64 = walls.iter().map(|w| w.area).sum();
        let mut sum = 0.0;
        for wall in walls {
            sum += wall.area;
            if sum >= 0.25 * total {
                return wall.thickness;
            }
        }
        f64::INFINITY
    }

    /// The distance of `p` from the plane of the flat.
    pub fn distance(&self, p: V3) -> f64 {
        self.triangles.first().map_or(f64::INFINITY, |t| dot(minus(p, t[0]), self.normal).abs())
    }

    /// The largest area that a plane wave keeps on the floor on average over the time in which it runs
    /// `path`. A part of the flat meets the floor when the wave, `ratio` times faster than the body
    /// comes down, has run `ratio` times its height, and the echo from the top of the wall lifts it off
    /// after twice the thickness.
    pub fn pressed_area(&self, path: f64, ratio: f64) -> f64 {
        let total: f64 = self.walls.iter().map(|w| w.area).sum();
        if self.walls.is_empty() || total <= 0.0 {
            return self.area();
        }
        let spans: Vec<(f64, f64, f64)> = self.walls.iter().map(|w| (w.area, ratio * w.height, ratio * w.height + 2.0 * w.thickness)).collect();
        // The mean rises until a part comes in and falls once one has left: the best window starts as
        // some part lands or ends as some part lifts off.
        let starts = spans.iter().flat_map(|(_, on, off)| [*on, off - path]);
        let pressed = |from: f64| spans.iter().map(|(a, on, off)| a * ((off.min(from + path) - on.max(from)) / path).max(0.0)).sum::<f64>();
        self.area() * starts.map(pressed).fold(0.0, f64::max) / total
    }

    /// How far its highest point is above its lowest along `n` (m).
    pub fn rise(&self, n: V3) -> f64 {
        let heights = self.triangles.iter().flatten().map(|p| dot(*p, n));
        let (low, high) = heights.fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), x| (l.min(x), h.max(x)));
        (high - low).max(0.0)
    }

    /// Whether it lands all at once.
    pub fn is_level(&self) -> bool {
        self.tilt <= LEVEL
    }

    /// Whether the line of contact runs over the flat so much faster than a wave that every part of it
    /// lands as if the whole were level: waves `ratio` times faster than the body comes down.
    pub fn outruns_waves(&self, ratio: f64) -> bool {
        self.tilt * ratio <= LIKE_LEVEL
    }

    /// Elements small enough for the wall over the flat and across it, where the run can afford
    /// them. A mesh between that and the study's own costs much and gains little, so there is none.
    fn refinement(&self, budget: Budget) -> Option<Refinement> {
        let wall = self.wall();
        let size = (wall / budget.wall_elements).min(self.width / PAD_ELEMENTS);
        if !(size > 0.0 && size < budget.mesh_size) {
            return None;
        }
        let elements = self.area() * wall.min(self.width) / (ELEMENT_VOLUME * size.powi(3));
        let increments = budget.time_s * budget.wave_speed / (FLAT_INCREMENT_SHARE * size);
        let share = FLAT_UPDATES / (elements * increments);
        let affordable = share >= 1.0;
        Some(Refinement {
            region: affordable.then(|| Region::Triangles(self.triangles.clone())),
            size,
            unresolved: (!affordable).then_some(Unresolved::Duration(share)),
        })
    }
}

impl Patch {
    /// Whether the surface touches along a line rather than at a point.
    pub fn is_line(&self) -> bool {
        self.from != self.to
    }

    /// The distance from `p` to the contact.
    pub fn distance(&self, p: V3) -> f64 {
        let line = minus(self.to, self.from);
        let at = if self.is_line() { (dot(minus(p, self.from), line) / dot(line, line)).clamp(0.0, 1.0) } else { 0.0 };
        vec3_norm(minus(p, along(self.from, at, line)))
    }

    /// The size of element it is meant to have.
    pub fn wanted_size(&self) -> f64 {
        self.fineness * self.half_width
    }

    /// The size of element above which it is not resolved.
    pub fn coarsest_size(&self) -> f64 {
        self.coarsest * self.half_width
    }

    /// The size of element that resolves the stress of a line of contact.
    pub fn stress_size(&self) -> f64 {
        LINE_STRESS_SIZE * self.half_width
    }

    /// The mesh the patch needs, as far as the run can afford it.
    fn refinement(&self, budget: Budget) -> Refinement {
        let length = vec3_norm(minus(self.to, self.from));
        let fine = self.wanted_size();
        let affordable = budget.time_s * budget.wave_speed / (INCREMENT_SHARE * REFINED_INCREMENTS);
        let along_line = length / LINE_ELEMENTS;
        let size = (budget.coarseness * fine).max(affordable).max(along_line);
        let coarsest = self.coarsest_size();
        let radius = REACH * self.half_width;
        Refinement {
            region: Some(if length > 0.0 {
                Region::Triangles(vec![[self.from, self.to, self.to]])
            } else {
                Region::Sphere { center: self.from, radius }
            }),
            size,
            unresolved: if along_line > coarsest {
                Some(Unresolved::Length)
            } else {
                (affordable > coarsest).then(|| Unresolved::Duration(coarsest / affordable))
            },
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
pub mod tests {
    use fx_sim_wire::WireFace;

    use super::*;

    /// A sphere about the origin, its poles on z.
    pub fn sphere(radius: f64, rings: u32) -> WireGeometry {
        let around = 2 * rings;
        let at = |ring: u32, j: u32| 2 + (ring - 1) * around + j % around;
        let mut positions_m = vec![[0.0, 0.0, radius], [0.0, 0.0, -radius]];
        let mut triangles = Vec::new();
        for ring in 1..rings {
            let (s, c) = (PI * f64::from(ring) / f64::from(rings)).sin_cos();
            for j in 0..around {
                let (sj, cj) = (2.0 * PI * f64::from(j) / f64::from(around)).sin_cos();
                positions_m.push([radius * s * cj, radius * s * sj, radius * c]);
            }
        }
        for j in 0..around {
            triangles.extend([[0, at(1, j), at(1, j + 1)], [1, at(rings - 1, j + 1), at(rings - 1, j)]]);
            for ring in 1..rings - 1 {
                let [a, b, c, d] = [at(ring, j), at(ring + 1, j), at(ring + 1, j + 1), at(ring, j + 1)];
                triangles.extend([[a, b, c], [a, c, d]]);
            }
        }
        WireGeometry {
            positions_m,
            tri_face: vec![0; triangles.len()],
            triangles,
            faces: vec![WireFace {
                persistent_name: "Sphere".into(),
                inferred: false,
                cad_area_m2: None,
                analytic: Some(WireAnalyticSurface::Sphere { center_m: [0.0; 3], radius_m: radius }),
            }],
            cad_volume_m3: Some(4.0 / 3.0 * PI * radius.powi(3)),
            weld_distance_m: 1e-9,
        }
    }

    fn steel() -> WireMaterial {
        WireMaterial { yield_pa: None, hardening_modulus_pa: None, ..crate::steel() }
    }

    fn toward(n: V3) -> V3 {
        unit(n).unwrap()
    }

    /// The one place where `g` lands.
    pub fn strike(g: &WireGeometry, material: &WireMaterial, speed: f64, n: V3) -> Strike {
        let mut places = strikes(g, material, speed, n);
        assert_eq!(places.len(), 1, "{places:?}");
        places.remove(0)
    }

    /// The union of `boxes` (corners in mm) that share whole or parts of faces, as a closed surface: the
    /// outside of the cells of the grid their sides make, each box with CAD faces of its own.
    pub fn blocks(boxes: &[[f64; 6]]) -> WireGeometry {
        let grid: [Vec<f64>; 3] = std::array::from_fn(|k| {
            let mut at: Vec<f64> = boxes.iter().flat_map(|b| [b[k], b[k + 3]]).collect();
            at.sort_by(f64::total_cmp);
            at.dedup();
            at
        });
        let owner = |cell: [isize; 3]| {
            let mut middle = [0.0; 3];
            for k in 0..3 {
                let i = usize::try_from(cell[k]).ok()?;
                middle[k] = 0.5 * (grid[k].get(i)? + grid[k].get(i + 1)?);
            }
            boxes.iter().position(|b| (0..3).all(|k| b[k] < middle[k] && middle[k] < b[k + 3]))
        };
        let (mut points, mut triangles, mut tri_face, mut names) = (BTreeMap::new(), Vec::new(), Vec::new(), BTreeMap::new());
        let cells = |k: usize| 0..grid[k].len() as isize - 1;
        for (x, y, z) in cells(0).flat_map(|x| cells(1).flat_map(move |y| cells(2).map(move |z| (x, y, z)))) {
            let cell = [x, y, z];
            let Some(of) = owner(cell) else { continue };
            for (axis, side) in (0..3).flat_map(|axis| [(axis, 0), (axis, 1)]) {
                let mut beyond = cell;
                beyond[axis] += 2 * side - 1;
                if owner(beyond).is_some() {
                    continue;
                }
                let (u, w) = ((axis + 1) % 3, (axis + 2) % 3);
                let mut corner = |du: isize, dw: isize| -> u32 {
                    let mut at = cell;
                    at[axis] += side;
                    at[u] += du;
                    at[w] += dw;
                    let next = points.len() as u32;
                    *points.entry(at).or_insert(next)
                };
                let [a, b, c, d] = [corner(0, 0), corner(1, 0), corner(1, 1), corner(0, 1)];
                triangles.extend(if side == 1 { [[a, b, c], [a, c, d]] } else { [[a, c, b], [a, d, c]] });
                let next = names.len() as u32;
                let face = *names.entry((of, axis, side, cell[axis])).or_insert(next);
                tri_face.extend([face; 2]);
            }
        }
        let mut positions_m = vec![[0.0; 3]; points.len()];
        for (at, i) in points {
            positions_m[i as usize] = std::array::from_fn(|k| 1e-3 * grid[k][at[k] as usize]);
        }
        let mut faces = vec![None; names.len()];
        for ((of, axis, side, at), i) in names {
            let (mut point_m, mut normal) = ([0.0; 3], [0.0; 3]);
            (point_m[axis], normal[axis]) = (1e-3 * grid[axis][(at + side) as usize], (2 * side - 1) as f64);
            let analytic = Some(WireAnalyticSurface::Plane { point_m, normal });
            faces[i as usize] = Some(WireFace { persistent_name: format!("{of}/{axis}/{side}/{at}"), inferred: false, cad_area_m2: None, analytic });
        }
        let volume = triangles.iter().map(|t: &[u32; 3]| {
            let [a, b, c] = t.map(|i| positions_m[i as usize]);
            dot(a, cross(b, c)) / 6.0
        });
        WireGeometry {
            cad_volume_m3: Some(volume.sum()),
            positions_m,
            triangles,
            tri_face,
            faces: faces.into_iter().flatten().collect(),
            weld_distance_m: 1e-9,
        }
    }

    /// Several parts side by side as one: each moved by its offset.
    fn together(parts: &[(WireGeometry, V3)]) -> WireGeometry {
        let mut all = WireGeometry { positions_m: Vec::new(), triangles: Vec::new(), tri_face: Vec::new(), faces: Vec::new(), ..parts[0].0.clone() };
        for (g, by) in parts {
            let (points, faces) = (all.positions_m.len() as u32, all.faces.len() as u32);
            all.positions_m.extend(g.positions_m.iter().map(|p| along(*p, 1.0, *by)));
            all.triangles.extend(g.triangles.iter().map(|t| t.map(|i| i + points)));
            all.tri_face.extend(g.tri_face.iter().map(|f| f + faces));
            all.faces.extend(g.faces.iter().map(|f| {
                let mut f = f.clone();
                match &mut f.analytic {
                    Some(WireAnalyticSurface::Sphere { center_m, .. }) => *center_m = along(*center_m, 1.0, *by),
                    Some(WireAnalyticSurface::Cylinder { origin_m, .. }) => *origin_m = along(*origin_m, 1.0, *by),
                    _ => {}
                }
                f
            }));
        }
        all
    }

    /// The patch of a dropped ball is that of Hertz's impact, `a = √(R δ)` with
    /// `δ = (5 m v² / (4 k))^(2/5)`, `k = 4/3 E* √R`, whatever way the floor faces.
    #[test]
    fn a_ball_touches_over_the_hertz_patch() {
        let (radius, speed) = (0.01f64, 2.0f64);
        let m = steel();
        let mass = 4.0 / 3.0 * PI * radius.powi(3) * m.density_kg_m3.unwrap();
        let stiffness = 4.0 / 3.0 * m.young_pa / (1.0 - m.poisson * m.poisson) * radius.sqrt();
        let expected = (radius * (1.25 * mass * speed * speed / stiffness).powf(0.4)).sqrt();
        for n in [[0.0, 0.0, 1.0], [0.3, -0.5, 0.7]] {
            let n = toward(n);
            let Strike::Rounded(patch) = strike(&sphere(radius, 24), &m, speed, n) else { panic!("not rounded") };
            assert!((patch.half_width / expected - 1.0).abs() < 0.01, "{} against {expected}", patch.half_width);
            assert!(vec3_norm(minus(patch.from, n.map(|c| -radius * c))) < 1e-12);
        }
    }

    /// A box lands on a face, an edge or a corner as the floor turns. Only a material that yields
    /// gives the edge a width.
    #[test]
    fn a_box_lands_on_a_face_an_edge_or_a_corner() {
        let g = crate::build_box_geometry_mm(20.0, 20.0, 20.0);
        let of = |m: &WireMaterial, n: V3| strike(&g, m, 2.0, toward(n));
        let elastic = steel();
        let yielding = WireMaterial { yield_pa: Some(250e6), hardening_modulus_pa: Some(2e9), ..steel() };
        assert!(matches!(of(&elastic, [0.0, 0.0, 1.0]), Strike::Face(_)));
        assert!(matches!(of(&elastic, [0.3, 0.0, 1.0]), Strike::Edge(p) if p.half_width == 0.0 && p.is_line()));
        let Strike::Edge(edge) = of(&yielding, [0.3, 0.0, 1.0]) else { panic!("no edge patch") };
        assert!((vec3_norm(minus(edge.from, edge.to)) - 0.02).abs() < 1e-12 && edge.half_width > 0.0 && edge.half_width < 0.002, "{edge:?}");
        let Strike::Corner(corner) = of(&elastic, [1.0, 1.0, 1.0]) else { panic!("no corner patch") };
        assert_eq!(corner.from, corner.to);
        assert!(corner.half_width > 0.0 && corner.half_width < 0.002, "{corner:?}");
    }

    /// A prism about the y axis with `sides` facets and a vertex or a facet at the bottom, its side
    /// face described by `side`.
    pub fn roller(radius: f64, length: f64, sides: u32, facet_down: bool, side: Option<WireAnalyticSurface>) -> WireGeometry {
        let turn = if facet_down { 0.5 } else { 0.0 };
        let mut positions_m = vec![[0.0, 0.0, 0.0], [0.0, length, 0.0]];
        for y in [0.0, length] {
            for j in 0..sides {
                let (s, c) = (2.0 * PI * (f64::from(j) + turn) / f64::from(sides)).sin_cos();
                positions_m.push([radius * s, y, -radius * c]);
            }
        }
        let (near, far) = (|j: u32| 2 + j % sides, |j: u32| 2 + sides + j % sides);
        let (mut triangles, mut tri_face) = (Vec::new(), Vec::new());
        for j in 0..sides {
            triangles.extend([[0, near(j), near(j + 1)], [1, far(j + 1), far(j)], [near(j), far(j), far(j + 1)], [near(j), far(j + 1), near(j + 1)]]);
            tri_face.extend([0, 1, 2, 2]);
        }
        let face = |name: &str, analytic| WireFace { persistent_name: name.into(), inferred: false, cad_area_m2: None, analytic };
        let end = |y: f64, side: f64| Some(WireAnalyticSurface::Plane { point_m: [0.0, y, 0.0], normal: [0.0, side, 0.0] });
        WireGeometry {
            positions_m,
            triangles,
            tri_face,
            faces: vec![face("Near", end(0.0, -1.0)), face("Far", end(length, 1.0)), face("Side", side)],
            cad_volume_m3: Some(PI * radius * radius * length),
            weld_distance_m: 1e-9,
        }
    }

    /// The facets that stand for a curved surface are measured across the edges at which it turns: along a
    /// roller they may be long. Flat and sharp places have none.
    #[test]
    fn the_facets_of_a_curved_surface_are_measured() {
        let (radius, sides) = (0.006, 48u32);
        let of = |g: &WireGeometry, p: V3| facets_near(g, p, 1e-4);
        let across = of(&roller(radius, 0.025, sides, false, None), [0.0, 0.01, -radius]).unwrap();
        assert!((across / (2.0 * radius * (PI / f64::from(sides)).sin()) - 1.0).abs() < 1e-6, "{across}");
        let cube = crate::build_box_geometry_mm(20.0, 20.0, 20.0);
        assert!(of(&cube, [0.01, 0.01, 0.0]).is_none() && of(&cube, [0.0; 3]).is_none());
    }

    /// A roller lands on its curved side whether a vertex or a flat facet of its tessellation is at
    /// the bottom. Taking the facet for a flat face left the contact unrefined without a word, and
    /// its stress a third low. A surface of another kind is named as such, not as an edge, and a
    /// real prism lies flat.
    #[test]
    fn a_curved_side_is_not_flat_for_landing_on_a_facet() {
        let (radius, length) = (0.006, 0.025);
        let cylinder = Some(WireAnalyticSurface::Cylinder { origin_m: [0.0; 3], axis: [0.0, 1.0, 0.0], radius_m: radius });
        let cone = Some(WireAnalyticSurface::Cone { apex_m: [0.0, -1e3, 0.0], axis: [0.0, 1.0, 0.0], half_angle_rad: 6e-6 });
        let of = |facet_down: bool, sides: u32, side: Option<WireAnalyticSurface>| {
            strike(&roller(radius, length, sides, facet_down, side), &steel(), 2.0, [0.0, 0.0, 1.0])
        };
        let (vertex, facet) = (of(false, 48, cylinder), of(true, 48, cylinder));
        assert!(matches!(&vertex, Strike::Rounded(p) if p.half_width > 0.0), "{vertex:?}");
        let (Strike::Rounded(a), Strike::Rounded(b)) = (&vertex, &facet) else { panic!("{facet:?}") };
        // The tessellated volumes are the same, so the patches are.
        assert!((a.half_width / b.half_width - 1.0).abs() < 1e-9 && a.from == b.from && a.to == b.to, "{a:?} {b:?}");
        for facet_down in [false, true] {
            assert!(matches!(of(facet_down, 48, cone), Strike::Freeform(_)));
            assert!(matches!(of(facet_down, 48, None), Strike::Freeform(_)));
        }
        assert!(matches!(of(true, 6, None), Strike::Face(_)));
        assert!(matches!(of(false, 6, None), Strike::Edge(p) if p.half_width == 0.0));
        // A flat face of unknown shape whose neighbours round away from it is still flat.
        let mut rounded_block = roller(radius, length, 48, true, None);
        let lowest = rounded_block.positions_m.iter().map(|p| p[2]).fold(f64::INFINITY, f64::min);
        for (t, f) in rounded_block.triangles.iter().zip(&mut rounded_block.tri_face) {
            if t.iter().all(|&i| rounded_block.positions_m[i as usize][2] < lowest + 1e-9) {
                *f = 3;
            }
        }
        let bottom = WireFace { persistent_name: "Bottom".into(), ..rounded_block.faces[2].clone() };
        rounded_block.faces.push(bottom);
        assert!(matches!(strike(&rounded_block, &steel(), 2.0, [0.0, 0.0, 1.0]), Strike::Face(_)));
    }

    /// Every place that the first blow presses on the floor counts, each with its share of the
    /// part: two balls side by side have the patches of one ball alone (half the mass each, so a
    /// patch by the energy of one), a foot a hair higher counts too, and one out of reach does not.
    /// Only the first of two feet used to get a fine mesh.
    #[test]
    fn every_foot_on_the_floor_is_a_place() {
        let up = [0.0, 0.0, 1.0];
        let ball = sphere(0.008, 24);
        let Strike::Rounded(alone) = strike(&ball, &steel(), 2.0, up) else { panic!("not rounded") };
        let pair = |lift: f64| strikes(&together(&[(ball.clone(), [0.0; 3]), (ball.clone(), [0.024, 0.0, lift])]), &steel(), 2.0, up);
        for lift in [0.0, 5e-6] {
            let two = pair(lift);
            assert_eq!(two.len(), 2, "{two:?}");
            for (strike, x) in two.iter().zip([0.0, 0.024]) {
                let Strike::Rounded(p) = strike else { panic!("{strike:?}") };
                assert!((p.half_width / alone.half_width - 1.0).abs() < 1e-9 && (p.from[0] - x).abs() < 1e-12, "{p:?} {alone:?}");
            }
        }
        assert_eq!(pair(1e-3).len(), 1);

        // Two lands of a grooved roller, and one roller whose side is cut in two along its length.
        let side = |radius: f64| Some(WireAnalyticSurface::Cylinder { origin_m: [0.0; 3], axis: [0.0, 1.0, 0.0], radius_m: radius });
        let land = roller(0.008, 0.016, 48, false, side(0.008));
        let lands = strikes(&together(&[(land.clone(), [0.0; 3]), (land, [0.0, 0.024, 0.0])]), &steel(), 2.0, up);
        assert!(lands.len() == 2 && lands.iter().all(|s| matches!(s, Strike::Rounded(p) if p.is_line())), "{lands:?}");
        let mut halves = roller(0.008, 0.016, 48, false, side(0.008));
        halves.faces.push(halves.faces[2].clone());
        for (t, f) in halves.triangles.iter().zip(&mut halves.tri_face) {
            if *f == 2 && t.iter().map(|&i| halves.positions_m[i as usize][0]).sum::<f64>() > 0.0 {
                *f = 3;
            }
        }
        assert!(matches!(strike(&halves, &steel(), 2.0, up), Strike::Rounded(_)));

        // Four sharp feet are four corners, not one edge between two of them.
        let foot = |x: f64, y: f64| {
            let mut g = crate::build_box_geometry_mm(6.0, 6.0, 6.0);
            for p in &mut g.positions_m {
                if p[2] == 0.0 {
                    *p = [0.003, 0.003, 0.0];
                }
            }
            (g, [x, y, 0.0])
        };
        // The bottom of each foot is one point given four times over, as an untidy import has it.
        let feet = together(&[foot(0.0, 0.0), foot(0.02, 0.0), foot(0.0, 0.03), foot(0.02, 0.03)]);
        let corners = strikes(&feet, &steel(), 2.0, up);
        assert!(corners.len() == 4 && corners.iter().all(|s| matches!(s, Strike::Corner(p) if p.half_width > 0.0)), "{corners:?}");
    }

    /// A flat knows the wall over it and its width, and how much of it a wave still presses on the
    /// floor. A wall too thin for the study's mesh gets a finer one while the run can afford it.
    #[test]
    fn a_flat_knows_the_wall_over_it() {
        let up = [0.0, 0.0, 1.0];
        let Strike::Face(plate) = strike(&crate::build_box_geometry_mm(60.0, 40.0, 2.0), &steel(), 2.0, up) else { panic!("not flat") };
        assert!((plate.wall() - 0.002).abs() < 1e-12 && (plate.width - 0.048).abs() < 1e-12 && (plate.area() - 0.0024).abs() < 1e-12);
        assert!((plate.pressed_area(0.003, 1000.0) / 0.0024 - 1.0).abs() < 1e-9 && (plate.pressed_area(0.008, 1000.0) / 0.0012 - 1.0).abs() < 1e-9);
        // Under a top that rises from 2 to 10 mm a quarter of the flat has less than 4 mm over it.
        let mut wedge = crate::build_box_geometry_mm(60.0, 40.0, 10.0);
        wedge.positions_m.iter_mut().filter(|p| p[0] == 0.0 && p[2] > 0.0).for_each(|p| p[2] = 0.002);
        let Strike::Face(flat) = strike(&wedge, &steel(), 2.0, up) else { panic!("not flat") };
        assert!((flat.wall() - 0.004).abs() < 2e-4, "{}", flat.wall());

        let budget = |time_s: f64| Budget { coarseness: 1.0, mesh_size: 0.004, wall_elements: WALL_ELEMENTS, time_s, wave_speed: 5900.0 };
        // The same when every facet has points of its own, a hair apart.
        let mut loose = crate::build_box_geometry_mm(60.0, 40.0, 2.0);
        let corners: Vec<V3> = loose.triangles.iter().flatten().map(|&i| loose.positions_m[i as usize]).collect();
        loose.positions_m = corners.iter().enumerate().map(|(i, p)| p.map(|c| c + 1e-10 * (i % 3) as f64)).collect();
        loose.triangles = (0..loose.triangles.len() as u32).map(|t| [3 * t, 3 * t + 1, 3 * t + 2]).collect();
        let lands = strikes(&loose, &steel(), 2.0, up);
        assert!(matches!(lands.as_slice(), [Strike::Face(f)] if (f.area() - plate.area()).abs() < 1e-9), "{lands:?}");

        let landing = Strike::Face(plate.clone());
        let short = landing.refinement(budget(20e-6)).expect("a wall of half an element");
        assert!((short.size - 0.001).abs() < 1e-12 && short.region.is_some() && short.unresolved.is_none(), "{short:?}");
        let long = landing.refinement(budget(2e-3)).expect("the same wall");
        let Some(Unresolved::Duration(share)) = long.unresolved else { panic!("{long:?}") };
        assert!(long.region.is_none() && share < 1.0);
        assert!(landing.refinement(budget(0.999 * share * 2e-3)).is_some_and(|r| r.unresolved.is_none() && r.region.is_some()));
        // A block is thick enough for the study's own mesh.
        let block = strike(&crate::build_box_geometry_mm(20.0, 20.0, 20.0), &steel(), 2.0, up);
        assert!(block.refinement(budget(2e-3)).is_none());
    }

    /// The contact mesh follows the patch while the run can afford it, and says how short a run
    /// would resolve it when it cannot.
    #[test]
    fn a_patch_too_small_for_the_run_names_a_duration_that_resolves_it() {
        let patch =
            Patch { from: [0.0; 3], to: [0.0; 3], half_width: 1e-4, fineness: POINT_SIZE, coarsest: POINT_RESOLVED * POINT_SIZE, off_level: 0.0 };
        let budget = |time_s: f64| Budget { coarseness: 1.0, mesh_size: 1e-3, wall_elements: WALL_ELEMENTS, time_s, wave_speed: 5900.0 };
        let short = patch.refinement(budget(50e-6));
        assert!((short.size - POINT_SIZE * 1e-4).abs() < 1e-12 && short.unresolved.is_none(), "{short:?}");
        let long = patch.refinement(budget(2e-3));
        let Some(Unresolved::Duration(share)) = long.unresolved else { panic!("{long:?}") };
        assert!(long.size > patch.coarsest_size() && share < 1.0, "{long:?}");
        assert!(patch.refinement(budget(0.999 * share * 2e-3)).unresolved.is_none());
        // Along a line of 1 m elements for a patch that narrow are too many, in the shortest run too.
        let line = Patch { to: [1.0, 0.0, 0.0], fineness: LINE_SIZE, coarsest: RESOLVED * LINE_SIZE, ..patch };
        for time_s in [1e-6, 2e-3] {
            assert_eq!(line.refinement(budget(time_s)).unresolved, Some(Unresolved::Length));
        }
    }

    /// The edge between the legs of an angle section is a sharp inner corner, whether or not its two
    /// faces share their vertices; its outer edges are not, nor is a fillet in steps of 15°.
    #[test]
    fn an_inner_corner_is_found_and_a_fillet_is_not() {
        // A profile in x-z, drawn counterclockwise seen from -y, extruded over 10 mm of y; each side
        // of it has its own vertices.
        let along_y = |profile: &[[f64; 2]]| {
            let (mut positions_m, mut triangles) = (Vec::new(), Vec::new());
            for (a, b) in profile.iter().zip(profile.iter().cycle().skip(1)) {
                let i = positions_m.len() as u32;
                positions_m.extend([[a[0], 0.0, a[1]], [b[0], 0.0, b[1]], [b[0], 0.01, b[1]], [a[0], 0.01, a[1]]]);
                triangles.extend([[i, i + 2, i + 1], [i, i + 3, i + 2]]);
            }
            WireGeometry { tri_face: vec![0; triangles.len()], positions_m, triangles, ..sphere(0.01, 4) }
        };
        let sharp = along_y(&[[0.0, 0.0], [0.03, 0.0], [0.03, 0.005], [0.005, 0.005], [0.005, 0.03], [0.0, 0.03]]);
        assert!(inner_corner_near(&sharp, [0.005, 0.004, 0.005], 0.001));
        assert!(inner_corner_near(&sharp, [0.0055, 0.0, 0.005], 0.001));
        for outer in [[0.0, 0.005, 0.0], [0.03, 0.005, 0.005], [0.015, 0.005, 0.005]] {
            assert!(!inner_corner_near(&sharp, outer, 0.001), "{outer:?}");
        }
        let fillet = (0..=6).map(|k| f64::from(k) * PI / 12.0).map(|a| [0.008 - 0.003 * a.sin(), 0.008 - 0.003 * a.cos()]);
        let mut profile = vec![[0.0, 0.0], [0.03, 0.0], [0.03, 0.005]];
        profile.extend(fillet);
        profile.extend([[0.005, 0.03], [0.0, 0.03]]);
        assert!(!inner_corner_near(&along_y(&profile), [0.0059, 0.004, 0.0059], 0.002));
    }
}
