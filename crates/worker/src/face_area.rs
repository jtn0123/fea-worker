//! Boundary face areas that agree with how the solver integrates a traction.
//!
//! A `Load::Traction` is spread to the nodes as `∫ N_i dA` over each element face, integrated on
//! the face's own (curved, quadratic) geometry. A total force `F` turned into a uniform traction
//! `F / A` therefore only lands exactly on `F` when `A` is that same integral. On curved faces
//! the flat corner-triangle area is smaller than the quadratic surface area, so the applied force
//! came out short. Here the area of a six-node face is integrated with the same reference
//! triangle, P2 shape functions and degree-4 six-point Gauss rule (Dunavant 1985) the solver uses,
//! so `Σ ∫ N_i dA` (which equals the area, as `Σ N_i = 1`) agrees to round-off.

/// Degree-4 six-point symmetric rule on the reference triangle `ξ, η ≥ 0, ξ + η ≤ 1`, as
/// `(ξ, η, weight)` with the weights summing to the reference area `1/2`.
fn triangle_rule() -> [(f64, f64, f64); 6] {
    let (a1, w1) = (0.445_948_490_915_965, 0.223_381_589_678_011 / 2.0);
    let (a2, w2) = (0.091_576_213_509_771, 0.109_951_743_655_322 / 2.0);
    let (b1, b2) = (1.0 - 2.0 * a1, 1.0 - 2.0 * a2);
    [(a1, a1, w1), (a1, b1, w1), (b1, a1, w1), (a2, a2, w2), (a2, b2, w2), (b2, a2, w2)]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn norm(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

/// Flat triangle area.
pub fn flat_triangle_area(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    0.5 * norm(cross(ab, ac))
}

/// Area of a curved six-node triangle with nodes `[c0, c1, c2, m01, m12, m20]`
/// (corners, then the mid-edge nodes of edges 0-1, 1-2 and 2-0).
pub fn quadratic_triangle_area(x: &[[f64; 3]; 6]) -> f64 {
    let mut area = 0.0;
    for (xi, eta, w) in triangle_rule() {
        // Barycentrics L0 = 1 − ξ − η, L1 = ξ, L2 = η and their (∂/∂ξ, ∂/∂η).
        let l = [1.0 - xi - eta, xi, eta];
        let dl = [(-1.0, -1.0), (1.0, 0.0), (0.0, 1.0)];
        let mut dxi = [0.0; 6];
        let mut deta = [0.0; 6];
        for i in 0..3 {
            dxi[i] = (4.0 * l[i] - 1.0) * dl[i].0;
            deta[i] = (4.0 * l[i] - 1.0) * dl[i].1;
        }
        for (slot, (a, b)) in [(0usize, 1usize), (1, 2), (2, 0)].into_iter().enumerate() {
            dxi[3 + slot] = 4.0 * (dl[a].0 * l[b] + l[a] * dl[b].0);
            deta[3 + slot] = 4.0 * (dl[a].1 * l[b] + l[a] * dl[b].1);
        }
        let mut tx = [0.0; 3];
        let mut te = [0.0; 3];
        for (node, (dx, de)) in x.iter().zip(dxi.iter().zip(deta.iter())) {
            for k in 0..3 {
                tx[k] += dx * node[k];
                te[k] += de * node[k];
            }
        }
        area += w * norm(cross(tx, te));
    }
    area
}

/// Area of a boundary element face given its node coordinates in the element's face order:
/// three nodes (linear, flat) or six nodes (quadratic, curved). Other node counts fall back to
/// the flat triangle of the first three nodes, and fewer than three nodes have no area.
pub fn element_face_area(xyz: &[[f64; 3]]) -> f64 {
    match xyz {
        [a, b, c, m01, m12, m20] => quadratic_triangle_area(&[*a, *b, *c, *m01, *m12, *m20]),
        [a, b, c, ..] => flat_triangle_area(*a, *b, *c),
        _ => 0.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mid(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
        [(a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0, (a[2] + b[2]) / 2.0]
    }

    #[test]
    fn flat_six_node_triangle_has_its_flat_area() {
        let (a, b, c) = ([0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 3.0, 0.0]);
        let area = quadratic_triangle_area(&[a, b, c, mid(a, b), mid(b, c), mid(c, a)]);
        assert!((area - 3.0).abs() < 1e-14, "{area}");
        assert!((element_face_area(&[a, b, c]) - 3.0).abs() < 1e-14);
    }

    #[test]
    fn curved_face_area_matches_the_solver_traction_integral() {
        // A patch of a cylinder r = 1 about Z: corners at θ = 0, 0.6 (z = 0) and θ = 0.3 (z = 0.5),
        // mid-edge nodes on the cylinder (so the face bulges outward, as a snapped Tet10 face does).
        let on = |th: f64, z: f64| [th.cos(), th.sin(), z];
        let x = [on(0.0, 0.0), on(0.6, 0.0), on(0.3, 0.5), on(0.3, 0.0), on(0.45, 0.25), on(0.15, 0.25)];
        let ours = quadratic_triangle_area(&x);
        let mut solver = 0.0;
        fieldcraft_model::nodal::integrate_face(&x, |n, nda| {
            let da = norm(nda);
            solver += n.iter().map(|ni| ni * da).sum::<f64>();
        })
        .unwrap();
        assert!((ours - solver).abs() <= 1e-14 * solver, "ours {ours} solver {solver}");
        let flat = flat_triangle_area(x[0], x[1], x[2]);
        assert!(ours > flat * 1.001, "curved area {ours} should exceed the chord area {flat}");
    }
}
