//! How far the bodies of a drop test bend after the blow, and whether a run lasted until they swung back.
//!
//! The highest stress of a part with a slender arm or a wide thin plate often comes long after the
//! floor force: the blow sets the part swinging, and it bends on until its slowest vibration has gone
//! through a quarter of its period. The stress itself does not show this: faster vibrations ride on it,
//! so it may well fall while the part still bends. The bent shape does. It is the way `d` of each node
//! from where the body moved as a rigid one would have it, the rigid motion being the least-squares fit
//! over the nodes' masses, found by turning until no moment is left. It tells two things: whether its
//! largest `d` still grows, and how slow the vibration is. By Rayleigh's principle the forces `f` that
//! resist it give `ω² = Σ f·d / Σ m d²`, which is never less than the square of the slowest vibration
//! that `d` holds. Both are taken as sums over the time since the blow, for which the same holds and in
//! which the faster vibrations cancel. The least value met is the best one.

use std::ops::Range;

/// The bend counts as grown when it exceeds its record by this share: less is a ripple.
const GROWN: f64 = 0.05;
/// A bend that has not grown for this share of the time it took to grow has turned round.
const TURNED: f64 = 0.25;
/// Turns until no moment is left: the error after each is the square of the one before.
const TURNS: usize = 8;
/// The share of the slowest vibration's period in which the part bends to one side and back.
const ONE_SWING: f64 = 0.5;

type V3 = [f64; 3];

/// The bend of one body.
#[derive(Debug, Clone)]
struct Body {
    nodes: Range<usize>,
    /// When it first touched the floor (s).
    struck: Option<f64>,
    /// The rotation so far, by rows.
    turned: [V3; 3],
    /// The largest bend and when it last grew (m, s).
    most: f64,
    grew: f64,
    /// The sums of `d` and `f` of each node over the instants so far, turned with the body.
    sums: Vec<[V3; 2]>,
    /// The least square of the angular frequency that these had while the bend grew (1/s²).
    slowest: f64,
}

/// Follows the bend of every body.
#[derive(Debug, Clone)]
pub struct Swing {
    bodies: Vec<Body>,
}

fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn minus(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// `p` turned about the direction of `by` through the angle of its length (Rodrigues' formula).
fn turn(p: V3, by: V3) -> V3 {
    let angle = dot(by, by).sqrt();
    if angle == 0.0 {
        return p;
    }
    let axis = by.map(|c| c / angle);
    let ((sin, cos), side, along) = (angle.sin_cos(), cross(axis, p), dot(axis, p));
    std::array::from_fn(|k| p[k] * cos + side[k] * sin + axis[k] * along * (1.0 - cos))
}

/// The solution of `rows · x = b`, none if the rows are (nearly) dependent.
fn solve(rows: [V3; 3], b: V3) -> Option<V3> {
    let [r0, r1, r2] = rows;
    let (c0, c1, c2) = (cross(r1, r2), cross(r2, r0), cross(r0, r1));
    let det = dot(r0, c0);
    let size = dot(r0, r0).max(dot(r1, r1)).max(dot(r2, r2)).sqrt();
    (det.abs() > 1e-12 * size.powi(3)).then(|| std::array::from_fn(|k| (b[0] * c0[k] + b[1] * c1[k] + b[2] * c2[k]) / det))
}

impl Swing {
    /// For the bodies with these nodes.
    pub fn new(nodes: &[Range<usize>]) -> Self {
        let unturned = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let body = |nodes: &Range<usize>| Body {
            nodes: nodes.clone(),
            struck: None,
            turned: unturned,
            most: 0.0,
            grew: 0.0,
            sums: Vec::new(),
            slowest: f64::INFINITY,
        };
        Self { bodies: nodes.iter().map(body).collect() }
    }

    /// Notes the bends at the time `t` of the mesh `points` displaced by `u` against the inner `forces`,
    /// with nodal masses `mass`, of the bodies that have `struck` the floor.
    pub fn follow(&mut self, points: &[V3], (u, forces): (&[f64], &[f64]), mass: &[f64], struck: &[bool], t: f64) {
        let (moved, forces) = (u.as_chunks::<3>().0, forces.as_chunks::<3>().0);
        for (body, _) in self.bodies.iter_mut().zip(struck).filter(|(_, struck)| **struck) {
            let start = *body.struck.get_or_insert(t);
            let parts = (points.get(body.nodes.clone()), moved.get(body.nodes.clone()), forces.get(body.nodes.clone()), mass.get(body.nodes.clone()));
            let (Some(points), Some(moved), Some(forces), Some(mass)) = parts else { continue };
            body.sums.resize(points.len(), [[0.0; 3]; 2]);
            let bend = bend(points, moved, forces, mass, &mut body.turned, &mut body.sums);
            // Only while it grows do the forces resist it: a bend that stays after yielding has none.
            if bend > body.most {
                let (resisted, moving) =
                    body.sums.iter().zip(mass).fold((0.0, 0.0), |(r, m), ([d, f], mass)| (r + dot(*d, *f), m + mass * dot(*d, *d)));
                if resisted > 0.0 && moving > 0.0 {
                    body.slowest = body.slowest.min(resisted / moving);
                }
            }
            if bend > (1.0 + GROWN) * body.most {
                (body.most, body.grew) = (bend, t.max(start));
            }
        }
    }

    /// When it was plain that body `b` had stopped bending further (s): later than the end of a run that
    /// did not last so long. None for a body that never touched the floor.
    pub fn turned_at(&self, b: usize) -> Option<f64> {
        let body = self.bodies.get(b)?;
        let struck = body.struck?;
        let swing = ONE_SWING * std::f64::consts::TAU / body.slowest.sqrt();
        Some((body.grew + TURNED * (body.grew - struck)).max(struck + swing))
    }
}

/// The largest distance of a node from the rigid motion that fits all best, starting from the rotation
/// `turned`, which it brings up to date. Adds the ways of the nodes and the forces on them to `sums`.
fn bend(points: &[V3], moved: &[V3], forces: &[V3], mass: &[f64], turned: &mut [V3; 3], sums: &mut [[V3; 2]]) -> f64 {
    let nodes = || points.iter().zip(moved).zip(mass).map(|((x, u), m)| (*x, [x[0] + u[0], x[1] + u[1], x[2] + u[2]], *m));
    let mut whole = ([0.0; 3], [0.0; 3], 0.0);
    for (x, y, m) in nodes() {
        for k in 0..3 {
            whole.0[k] += m * x[k];
            whole.1[k] += m * y[k];
        }
        whole.2 += m;
    }
    let (middle, now) = (whole.0.map(|c| c / whole.2), whole.1.map(|c| c / whole.2));
    let placed = |x: V3, turned: &[V3; 3]| -> V3 {
        let r = minus(x, middle);
        turned.map(|row| dot(row, r))
    };
    for _ in 0..TURNS {
        // The moment of the nodes about the middle, and their inertia: `I ω = Σ m r × y`.
        let (mut moment, mut inertia) = ([0.0; 3], [[0.0; 3]; 3]);
        for (x, y, m) in nodes() {
            let (r, y) = (placed(x, turned), minus(y, now));
            let c = cross(r, y);
            let rr = dot(r, r);
            for k in 0..3 {
                moment[k] += m * c[k];
                for l in 0..3 {
                    inertia[k][l] += m * (if k == l { rr } else { 0.0 } - r[k] * r[l]);
                }
            }
        }
        let Some(by) = solve(inertia, moment) else { break };
        // The columns of the rotation turn; it is kept by rows.
        let columns: [V3; 3] = std::array::from_fn(|c| turn([turned[0][c], turned[1][c], turned[2][c]], by));
        *turned = std::array::from_fn(|r| [columns[0][r], columns[1][r], columns[2][r]]);
        if dot(by, by) < 1e-24 {
            break;
        }
    }
    let back = |v: V3| -> V3 { std::array::from_fn(|c| turned[0][c] * v[0] + turned[1][c] * v[1] + turned[2][c] * v[2]) };
    let mut most = 0.0f64;
    for (((x, y, _), f), sum) in nodes().zip(forces).zip(sums) {
        let d = minus(minus(y, now), placed(x, turned));
        most = most.max(dot(d, d));
        for (total, v) in sum.iter_mut().zip([back(d), back(*f)]) {
            *total = std::array::from_fn(|k| total[k] + v[k]);
        }
    }
    most.sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A bar that tumbles, flies and bends: only the bend is seen, and the run has to last until
    /// it is back, half a period of the vibration, or a quarter longer than it grows.
    #[test]
    fn the_bend_of_a_tumbling_bar_is_told_from_its_flight() {
        let points: Vec<V3> = (0..60).map(|i| [0.01 * f64::from(i / 6), 0.005 * f64::from(i % 3), 0.004 * f64::from(i % 6 / 3)]).collect();
        let mass = vec![1.0; points.len()];
        // Bends of the shape `(x/L)² − …` keep neither centre nor moment; the fit finds the least.
        let at = |t: f64, bend: f64| -> Vec<f64> {
            let place = |p: &V3| {
                let q = turn([p[0], p[1], p[2] + bend * (p[0] / 0.09 - 0.5).powi(2)], [0.3 * t, 2.0 * t, -0.7 * t]);
                std::array::from_fn::<f64, 3, _>(|k| q[k] + [3.0, -1.0, 2.0][k] * t - p[k])
            };
            points.iter().flat_map(place).collect()
        };
        // The forces of a vibration of the angular frequency `w` that bends the bar so.
        let forces = |t: f64, bend: f64, w: f64| -> Vec<f64> {
            points.iter().flat_map(|p| turn([0.0, 0.0, w * w * bend * (p[0] / 0.09 - 0.5).powi(2)], [0.3 * t, 2.0 * t, -0.7 * t])).collect()
        };
        let mut rigid = Swing::new(std::slice::from_ref(&(0..60)));
        let (mut swing, mut slack) = (rigid.clone(), rigid.clone());
        let half = std::f64::consts::PI;
        for k in 0..=100 {
            let t = 0.01 * f64::from(k);
            rigid.follow(&points, (&at(t, 0.0), &[0.0; 180]), &mass, &[true], t);
            let bend = 1e-3 * (half * t).sin();
            swing.follow(&points, (&at(t, bend), &forces(t, bend, half)), &mass, &[true], t);
            slack.follow(&points, (&at(t, bend), &forces(t, bend, 100.0)), &mass, &[true], t);
        }
        assert!(rigid.bodies[0].most < 1e-12, "{rigid:?}");
        // `1e-3 (s² − mean)` over the bar, largest at its ends.
        assert!((swing.bodies[0].most / 1.48e-4 - 1.0).abs() < 0.12, "{swing:?}");
        assert!((swing.turned_at(0).unwrap() - 1.0).abs() < 1e-3, "{swing:?}");
        let grown = slack.turned_at(0).unwrap();
        assert!((0.45..0.65).contains(&grown), "{grown}");
        assert_eq!(Swing::new(std::slice::from_ref(&(0..60))).turned_at(0), None);
    }
}
