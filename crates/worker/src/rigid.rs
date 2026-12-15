//! Pre-solve rigid-body check: do the supports stop all six rigid-body motions?
//!
//! Each constrained `(point, axis)` pins the displacement component `axis` at `point`. A rigid
//! motion with translation `t` and small rotation `θ / L` about the centroid `c` moves `point` by
//! `t + (θ / L) × (point − c)`, so the constrained component is `r · [t, θ]` with the sensitivity
//! row `r = [e_axis, (point − c) × e_axis / L]`. The motions no support resists are the null space
//! of the 6 × 6 Gram matrix `G = Σ rᵀ r`; scaling rotations by the body size `L` keeps the
//! translational and rotational parts of `G` comparable.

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

/// Rigid-body motions the constrained `(point, axis)` pairs leave free, as plain descriptions
/// (empty when all six are restrained). `centroid` and `length` (the body size) scale rotations.
pub fn free_rigid_motions(constrained: &[([f64; 3], usize)], centroid: [f64; 3], length: f64) -> Vec<String> {
    let l = if length.is_finite() && length > 0.0 { length } else { 1.0 };
    let mut g: Mat6 = [[0.0; 6]; 6];
    for &(p, axis) in constrained {
        let d = [(p[0] - centroid[0]) / l, (p[1] - centroid[1]) / l, (p[2] - centroid[2]) / l];
        if d.iter().any(|x| !x.is_finite()) {
            continue;
        }
        let mut r = [0.0; 6];
        match axis {
            0 => r = [1.0, 0.0, 0.0, 0.0, d[2], -d[1]],
            1 => r = [0.0, 1.0, 0.0, -d[2], 0.0, d[0]],
            2 => r = [0.0, 0.0, 1.0, d[1], -d[0], 0.0],
            _ => {}
        }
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
    format!("direction ({:.3}, {:.3}, {:.3})", d[0], d[1], d[2])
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
    fn nothing_held_frees_all_six_motions() {
        assert_eq!(free_rigid_motions(&[], [0.0; 3], 1.0), MODE_NAMES.to_vec());
    }

    #[test]
    fn a_fixed_face_holds_everything() {
        let pts = grid_on_plane(0, 0.0);
        let dofs: Vec<_> = pts.iter().flat_map(|p| (0..3).map(move |a| (*p, a))).collect();
        assert!(free_rigid_motions(&dofs, [0.05, 0.005, 0.005], 0.1).is_empty());
    }

    #[test]
    fn a_hinge_line_off_centre_leaves_one_rotation() {
        // All three translations held along a line parallel to Z through (10, 0) mm.
        let dofs: Vec<_> =
            (0..4).flat_map(|k| (0..3).map(move |a| ([0.01, 0.0, k as f64 * 0.01], a))).collect();
        let free = free_rigid_motions(&dofs, [0.0, 0.0, 0.015], 0.05);
        assert_eq!(free, vec!["free to rotate about an axis along Z through (10.000, 0.000, 15.000) mm".to_string()]);
    }

    #[test]
    fn a_single_point_pin_leaves_three_rotations() {
        let dofs: Vec<_> = (0..3).map(|a| ([0.0, 0.0, 0.0], a)).collect();
        let free = free_rigid_motions(&dofs, [0.0; 3], 0.1);
        assert_eq!(free, MODE_NAMES[3..].to_vec());
    }
}
