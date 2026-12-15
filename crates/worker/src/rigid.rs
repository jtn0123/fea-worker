//! Pre-solve rigid-body check: do the supports stop all six rigid-body motions?
//!
//! Each constrained `(point, d)` pins the displacement component along the unit direction `d` at
//! `point`. A rigid motion with translation `t` and small rotation `θ / L` about the centroid `c`
//! moves `point` by `t + (θ / L) × (point − c)`, so the constrained component is
//! `d · t + d · ((θ / L) × (point − c)) = d · t + θ · ((point − c) × d) / L`: the sensitivity row
//! is `r = [d, (point − c) × d / L]`. The motions no support resists are the null space of the
//! 6 × 6 Gram matrix `G = Σ rᵀ r`; scaling rotations by the body size `L` keeps the translational
//! and rotational parts of `G` comparable. Fixed and roller supports pin global axes; frictionless,
//! symmetry and cylindrical supports pin a face normal or a radial, axial or tangential direction.

/// Relative eigenvalue below which a rigid-body mode counts as unrestrained.
const NULL_RELATIVE: f64 = 1e-10;
/// Absolute largest eigenvalue below which nothing is restrained at all.
const NULL_ABSOLUTE: f64 = 1e-12;

const MODE_NAMES: [&str; 6] = [
    "free to slide along X",
    "free to slide along Y",
    "free to slide along Z",
    "free to rotate about X",
    "free to rotate about Y",
    "free to rotate about Z",
];

type Mat6 = [[f64; 6]; 6];

/// Eigenvalues and eigenvectors (as the columns of the second result) of a symmetric 6 × 6
/// matrix by the cyclic Jacobi method.
pub fn jacobi_eigen(mut a: Mat6) -> ([f64; 6], Mat6) {
    let mut v = [[0.0; 6]; 6];
    for (i, row) in v.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    for _sweep in 0..64 {
        let off: f64 = (0..6).flat_map(|p| ((p + 1)..6).map(move |q| (p, q))).map(|(p, q)| a[p][q] * a[p][q]).sum();
        let diag: f64 = (0..6).map(|i| a[i][i] * a[i][i]).sum();
        if off <= 1e-32 * diag || !off.is_finite() {
            break;
        }
        for p in 0..5 {
            for q in (p + 1)..6 {
                let apq = a[p][q];
                if apq == 0.0 {
                    continue;
                }
                let theta = (a[q][q] - a[p][p]) / (2.0 * apq);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for row in a.iter_mut() {
                    let (akp, akq) = (row[p], row[q]);
                    row[p] = c * akp - s * akq;
                    row[q] = s * akp + c * akq;
                }
                let (row_p, row_q) = (a[p], a[q]);
                for (k, (apk, aqk)) in row_p.iter().zip(row_q.iter()).enumerate() {
                    a[p][k] = c * apk - s * aqk;
                    a[q][k] = s * apk + c * aqk;
                }
                for row in v.iter_mut() {
                    let (vkp, vkq) = (row[p], row[q]);
                    row[p] = c * vkp - s * vkq;
                    row[q] = s * vkp + c * vkq;
                }
            }
        }
    }
    (std::array::from_fn(|i| a[i][i]), v)
}

/// The groups of bodies `0..n` joined (directly or through others) by `links`, each sorted, in
/// order of their lowest body (a union-find over the ties of an assembly). Links naming a body
/// outside `0..n` are ignored.
pub fn clusters(n: usize, links: &[(usize, usize)]) -> Vec<Vec<usize>> {
    let mut parent: Vec<usize> = (0..n).collect();
    fn root(parent: &mut [usize], mut x: usize) -> usize {
        while let Some(&p) = parent.get(x) {
            if p == x {
                break;
            }
            // Path halving.
            let grand = parent.get(p).copied().unwrap_or(p);
            if let Some(slot) = parent.get_mut(x) {
                *slot = grand;
            }
            x = grand;
        }
        x
    }
    for &(a, b) in links {
        if a >= n || b >= n {
            continue;
        }
        let (ra, rb) = (root(&mut parent, a), root(&mut parent, b));
        if ra != rb {
            let (lo, hi) = (ra.min(rb), ra.max(rb));
            if let Some(slot) = parent.get_mut(hi) {
                *slot = lo;
            }
        }
    }
    let mut groups: std::collections::BTreeMap<usize, Vec<usize>> = std::collections::BTreeMap::new();
    for b in 0..n {
        let r = root(&mut parent, b);
        groups.entry(r).or_default().push(b);
    }
    groups.into_values().collect()
}

/// The unit vector along `v`, or `None` for a zero or non-finite one.
pub fn unit(v: [f64; 3]) -> Option<[f64; 3]> {
    let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    (n.is_finite() && n > 0.0).then(|| [v[0] / n, v[1] / n, v[2] / n])
}

/// The global axis `axis` (0, 1 or 2) as a unit direction.
pub fn cardinal(axis: usize) -> [f64; 3] {
    std::array::from_fn(|k| if k == axis { 1.0 } else { 0.0 })
}

/// Rigid-body motions the constrained `(point, direction)` pairs leave free, as plain
/// descriptions (empty when all six are restrained). Directions need not be of unit length (each
/// is normalized; zero ones are ignored). `centroid` and `length` (the body size) scale rotations.
pub fn free_rigid_motions(constrained: &[([f64; 3], [f64; 3])], centroid: [f64; 3], length: f64) -> Vec<String> {
    let l = if length.is_finite() && length > 0.0 { length } else { 1.0 };
    let mut g: Mat6 = [[0.0; 6]; 6];
    for &(p, dir) in constrained {
        let rel = [(p[0] - centroid[0]) / l, (p[1] - centroid[1]) / l, (p[2] - centroid[2]) / l];
        let Some(d) = unit(dir) else { continue };
        if rel.iter().any(|x| !x.is_finite()) {
            continue;
        }
        let r = [
            d[0],
            d[1],
            d[2],
            rel[1] * d[2] - rel[2] * d[1],
            rel[2] * d[0] - rel[0] * d[2],
            rel[0] * d[1] - rel[1] * d[0],
        ];
        for i in 0..6 {
            for j in 0..6 {
                g[i][j] += r[i] * r[j];
            }
        }
    }

    let (values, vectors) = jacobi_eigen(g);
    let max_ev = values.iter().copied().fold(0.0_f64, f64::max);
    let null: Vec<[f64; 6]> = if max_ev <= NULL_ABSOLUTE {
        (0..6).map(|k| std::array::from_fn(|i| if i == k { 1.0 } else { 0.0 })).collect()
    } else {
        (0..6)
            .filter(|&k| values[k] <= NULL_RELATIVE * max_ev)
            .map(|k| std::array::from_fn(|i| vectors[i][k]))
            .collect()
    };
    if null.is_empty() {
        return Vec::new();
    }

    // Projector onto the free subspace; name the pure axis motions it contains first.
    let mut proj: Mat6 = [[0.0; 6]; 6];
    for v in &null {
        for i in 0..6 {
            for j in 0..6 {
                proj[i][j] += v[i] * v[j];
            }
        }
    }
    let mut out = Vec::new();
    for (k, name) in MODE_NAMES.iter().enumerate() {
        if proj[k][k] > 1.0 - 1e-6 {
            out.push((*name).to_string());
            // e_k lies in the free subspace, so row and column k of the projector are e_k:
            // removing e_k e_kᵀ only clears the diagonal entry.
            proj[k][k] -= 1.0;
        }
    }
    if out.len() < null.len() {
        // What is left is oblique: rotations about off-centre axes or slides along skew directions.
        let (rest_values, rest_vectors) = jacobi_eigen(proj);
        for k in 0..6 {
            if rest_values[k] > 0.5 {
                let v: [f64; 6] = std::array::from_fn(|i| rest_vectors[i][k]);
                out.push(describe_motion(v, centroid, l));
            }
        }
    }
    out
}

fn axis_name(dir: [f64; 3]) -> String {
    let n = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
    let mut d = [dir[0] / n, dir[1] / n, dir[2] / n];
    let big = (0..3).fold(0, |b, i| if d[i].abs() > d[b].abs() { i } else { b });
    if d[big] < 0.0 {
        d = [-d[0], -d[1], -d[2]];
    }
    if d[big] > 1.0 - 1e-9 {
        return ["X", "Y", "Z"][big].to_string();
    }
    // Components that round to zero print as 0.000, never -0.000.
    let c = |x: f64| if x.abs() < 5e-4 { 0.0 } else { x };
    format!("direction ({:.3}, {:.3}, {:.3})", c(d[0]), c(d[1]), c(d[2]))
}

/// A free motion `[t, θ]` (rotation scaled by `1 / l`) in words.
fn describe_motion(v: [f64; 6], c: [f64; 3], l: f64) -> String {
    let t = [v[0], v[1], v[2]];
    let theta = [v[3], v[4], v[5]];
    let tn = (t[0] * t[0] + t[1] * t[1] + t[2] * t[2]).sqrt();
    let rn = (theta[0] * theta[0] + theta[1] * theta[1] + theta[2] * theta[2]).sqrt();
    if rn <= 1e-6 * tn.max(rn) {
        return format!("free to slide along {}", axis_name(t));
    }
    // Physical rotation ω = θ / l; the axis passes through q = c + (ω × t) / |ω|².
    let w = [theta[0] / l, theta[1] / l, theta[2] / l];
    let w2 = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];
    let wxt = [w[1] * t[2] - w[2] * t[1], w[2] * t[0] - w[0] * t[2], w[0] * t[1] - w[1] * t[0]];
    let q = [c[0] + wxt[0] / w2, c[1] + wxt[1] / w2, c[2] + wxt[2] / w2];
    let along = (t[0] * theta[0] + t[1] * theta[1] + t[2] * theta[2]) / rn;
    let mm = |x: f64| {
        let v = x * 1e3;
        if v.abs() < 5e-4 { 0.0 } else { v }
    };
    let mut text = format!(
        "free to rotate about an axis along {} through ({:.3}, {:.3}, {:.3}) mm",
        axis_name(theta),
        mm(q[0]),
        mm(q[1]),
        mm(q[2])
    );
    if along.abs() > 1e-6 * tn.max(rn) {
        text.push_str(" while sliding along it");
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid_on_plane(axis_fixed: usize, value: f64) -> Vec<[f64; 3]> {
        let mut pts = Vec::new();
        for i in 0..3 {
            for j in 0..3 {
                let (a, b) = (i as f64 * 0.005, j as f64 * 0.005);
                pts.push(match axis_fixed {
                    0 => [value, a, b],
                    1 => [a, value, b],
                    _ => [a, b, value],
                });
            }
        }
        pts
    }

    #[test]
    fn jacobi_reconstructs_a_symmetric_matrix() {
        let mut a = [[0.0; 6]; 6];
        for (i, row) in a.iter_mut().enumerate() {
            for (j, x) in row.iter_mut().enumerate() {
                *x = 1.0 / (1.0 + i as f64 + j as f64) + if i == j { 2.0 } else { 0.0 };
            }
        }
        let (vals, vecs) = jacobi_eigen(a);
        for i in 0..6 {
            for j in 0..6 {
                let rebuilt: f64 = (0..6).map(|k| vecs[i][k] * vals[k] * vecs[j][k]).sum();
                assert!((rebuilt - a[i][j]).abs() < 1e-12, "A[{i}][{j}]");
                let ortho: f64 = (0..6).map(|k| vecs[k][i] * vecs[k][j]).sum();
                assert!((ortho - if i == j { 1.0 } else { 0.0 }).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn clusters_join_tied_bodies_transitively() {
        assert_eq!(clusters(4, &[]), vec![vec![0], vec![1], vec![2], vec![3]]);
        assert_eq!(clusters(4, &[(3, 1), (1, 2)]), vec![vec![0], vec![1, 2, 3]]);
        assert_eq!(clusters(3, &[(0, 2), (2, 0), (1, 1), (7, 0)]), vec![vec![0, 2], vec![1]]);
        assert_eq!(clusters(0, &[(0, 1)]), Vec::<Vec<usize>>::new());
    }

    #[test]
    fn nothing_held_frees_all_six_motions() {
        assert_eq!(free_rigid_motions(&[], [0.0; 3], 1.0), MODE_NAMES.to_vec());
    }

    #[test]
    fn a_fixed_face_holds_everything() {
        let pts = grid_on_plane(0, 0.0);
        let dofs: Vec<_> = pts.iter().flat_map(|p| (0..3).map(move |a| (*p, cardinal(a)))).collect();
        assert!(free_rigid_motions(&dofs, [0.05, 0.005, 0.005], 0.1).is_empty());
    }

    #[test]
    fn a_hinge_line_off_centre_leaves_one_rotation() {
        // All three translations held along a line parallel to Z through (10, 0) mm.
        let dofs: Vec<_> =
            (0..4).flat_map(|k| (0..3).map(move |a| ([0.01, 0.0, k as f64 * 0.01], cardinal(a)))).collect();
        let free = free_rigid_motions(&dofs, [0.0, 0.0, 0.015], 0.05);
        assert_eq!(free, vec!["free to rotate about an axis along Z through (10.000, 0.000, 15.000) mm".to_string()]);
    }

    #[test]
    fn a_single_point_pin_leaves_three_rotations() {
        let dofs: Vec<_> = (0..3).map(|a| ([0.0, 0.0, 0.0], cardinal(a))).collect();
        let free = free_rigid_motions(&dofs, [0.0; 3], 0.1);
        assert_eq!(free, MODE_NAMES[3..].to_vec());
    }

    /// Points on a hole of radius 5 mm about Z, from z = 0 to 10 mm (centred on the centroid).
    fn hole() -> Vec<[f64; 3]> {
        let mut pts = Vec::new();
        for k in 0..3 {
            for i in 0..12 {
                let th = i as f64 * std::f64::consts::PI / 6.0;
                pts.push([0.005 * th.cos(), 0.005 * th.sin(), 0.005 * k as f64]);
            }
        }
        pts
    }

    /// Radial, axial and tangential directions held at each hole point.
    fn pin(radial: bool, axial: bool, tangential: bool) -> Vec<([f64; 3], [f64; 3])> {
        let mut out = Vec::new();
        for p in hole() {
            let r = unit([p[0], p[1], 0.0]).expect("off axis");
            if radial {
                out.push((p, r));
            }
            if axial {
                out.push((p, [0.0, 0.0, 1.0]));
            }
            if tangential {
                out.push((p, [-r[1], r[0], 0.0]));
            }
        }
        out
    }

    #[test]
    fn a_radial_pin_leaves_the_axial_slide_and_spin() {
        let free = free_rigid_motions(&pin(true, false, false), [0.0, 0.0, 0.005], 0.05);
        assert_eq!(free, vec!["free to slide along Z".to_string(), "free to rotate about Z".to_string()]);
        // Off the centroid the spin is about the hole's own axis.
        let free = free_rigid_motions(&pin(true, false, false), [0.02, 0.0, 0.005], 0.05);
        assert_eq!(
            free,
            vec!["free to slide along Z".to_string(), "free to rotate about an axis along Z through (0.000, 0.000, 5.000) mm".to_string()]
        );
    }

    #[test]
    fn a_radial_and_axial_pin_leaves_only_the_spin() {
        let free = free_rigid_motions(&pin(true, true, false), [0.0, 0.0, 0.005], 0.05);
        assert_eq!(free, vec!["free to rotate about Z".to_string()]);
    }

    #[test]
    fn a_fully_held_pin_or_a_pin_with_an_anti_rotation_stop_holds_everything() {
        assert!(free_rigid_motions(&pin(true, true, true), [0.0, 0.0, 0.005], 0.05).is_empty());
        let mut held = pin(true, true, false);
        held.push(([0.03, 0.0, 0.0], [0.0, 1.0, 0.0]));
        assert!(free_rigid_motions(&held, [0.0, 0.0, 0.005], 0.05).is_empty());
    }

    #[test]
    fn three_orthogonal_symmetry_planes_hold_everything() {
        let mut held = Vec::new();
        for axis in 0..3 {
            held.extend(grid_on_plane(axis, 0.0).into_iter().map(|p| (p, cardinal(axis))));
        }
        assert!(free_rigid_motions(&held, [0.005; 3], 0.02).is_empty());
        // Two planes leave the slide along their shared line.
        let two: Vec<_> = held.iter().copied().filter(|(_, d)| d[2] == 0.0).collect();
        assert_eq!(free_rigid_motions(&two, [0.005; 3], 0.02), vec!["free to slide along Z".to_string()]);
    }

    #[test]
    fn an_inclined_direction_holds_its_own_component() {
        // A single inclined plane (normal (1, 1, 0) / √2) through a 3 × 3 grid: the slide along
        // the normal is held, so X and Y each slide only together with the other.
        let n = [std::f64::consts::FRAC_1_SQRT_2, std::f64::consts::FRAC_1_SQRT_2, 0.0];
        let held: Vec<_> = (0..3)
            .flat_map(|i| (0..3).map(move |k| ([0.005 * i as f64, -0.005 * i as f64, 0.005 * k as f64], n)))
            .collect();
        let free = free_rigid_motions(&held, [0.005, -0.005, 0.005], 0.05);
        assert_eq!(free.len(), 3, "{free:?}");
        assert!(free.contains(&"free to slide along Z".to_string()), "{free:?}");
        assert!(free.contains(&"free to slide along direction (0.707, -0.707, 0.000)".to_string()), "{free:?}");
        assert!(free.iter().any(|m| m.starts_with("free to rotate about an axis along direction (0.707, 0.707, 0.000)")), "{free:?}");
    }
}
