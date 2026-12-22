//! "Can I trust this number?" diagnostics: output mesh quality with a scaled-Jacobian histogram,
//! and the element-to-element stress jump on the exterior surface (a discretization error
//! indicator).

use std::collections::BTreeSet;

use fieldcraft_mesh::quality::{Metric, element_quality};
use fieldcraft_mesh::tet::QualityMesh;
use fieldcraft_model::ElementKind;
use fieldcraft_solver::ElementStress;
use fx_sim_wire::{WireJob, WireMeshQuality, WireStressJumpStats, WireSurfaceField};

/// Upper bounds of the first four scaled-Jacobian bins; the fifth holds everything at or above
/// the last bound.
pub const JACOBIAN_BIN_EDGES: [f64; 4] = [0.1, 0.2, 0.4, 0.6];

/// How the warning for a large stress jump starts.
pub const STRESS_JUMP_WARNING: &str = "Large element-to-element stress jump";
/// A relative surface stress jump above this is reported as a warning.
pub const STRESS_JUMP_WARN_REL: f64 = 0.35;

/// The scaled Jacobian at the worst corner of a tetrahedron's four corners, exactly as
/// `fieldcraft-mesh` computes it for the quality report (`tet_quality_stats` measures every
/// element, Tet4 or Tet10, by its corners).
pub fn corner_scaled_jacobian(points: &[[f64; 3]], conn: &[u32]) -> Option<f64> {
    let corner = |k: usize| conn.get(k).and_then(|&n| points.get(n as usize)).copied();
    let corners = [corner(0)?, corner(1)?, corner(2)?, corner(3)?];
    element_quality(ElementKind::Tet4, &corners).ok()?.get(Metric::ScaledJacobian)
}

/// The histogram bin of a scaled Jacobian. Unreadable values (`NaN`) count as the worst bin.
pub fn jacobian_bin(sj: f64) -> usize {
    if sj.is_nan() {
        return 0;
    }
    JACOBIAN_BIN_EDGES.iter().position(|&edge| sj < edge).unwrap_or(JACOBIAN_BIN_EDGES.len())
}

/// The output mesh's quality: the report's corner metrics plus a histogram over every element.
pub fn mesh_quality(qmesh: &QualityMesh) -> WireMeshQuality {
    let out = &qmesh.report.output;
    let mut jacobian_bins = [0usize; 5];
    for conn in &qmesh.elements {
        let sj = corner_scaled_jacobian(&qmesh.points, conn).unwrap_or(f64::NAN);
        if let Some(bin) = jacobian_bins.get_mut(jacobian_bin(sj)) {
            *bin += 1;
        }
    }
    WireMeshQuality {
        min_scaled_jacobian: out.min_scaled_jacobian,
        mean_scaled_jacobian: out.mean_scaled_jacobian,
        min_dihedral_deg: out.min_dihedral,
        max_dihedral_deg: out.max_dihedral,
        min_radius_ratio: out.min_radius_ratio,
        sliver_count: out.slivers,
        inadmissible_count: out.inadmissible,
        jacobian_bins,
    }
}

/// The largest von Mises stress at any node of any element, from each element's own
/// extrapolated nodal stresses (before averaging), or `0.0` when there are none.
pub fn max_unaveraged_von_mises(elements: &[ElementStress]) -> f64 {
    elements.iter().flat_map(|es| es.nodal.iter()).map(fieldcraft_fem::von_mises).filter(|v| v.is_finite()).fold(0.0, f64::max)
}

fn rms(values: impl Iterator<Item = f64>) -> f64 {
    let (sum, n) = values.fold((0.0, 0usize), |(s, n), v| (s + v * v, n + 1));
    if n == 0 { 0.0 } else { (sum / n as f64).sqrt() }
}

/// Element-to-element stress jumps at the exterior surface vertices of `field` (frame 0).
///
/// Every display-triangle corner carries the unaveraged von Mises stress of the element it
/// belongs to (`von_mises_unavg`), so the spread of those values at one vertex is how much the
/// elements sharing it disagree. A vertex of a single element has no spread. `None` when the
/// field lacks the stress fields.
pub fn stress_jump(field: &WireSurfaceField, elements: &[ElementStress]) -> Option<WireStressJumpStats> {
    let unavg = field.field(0, "von_mises_unavg")?;
    let avg = field.field(0, "von_mises_avg")?;
    let nv = field.positions_m.len();
    let mut lo = vec![f64::INFINITY; nv];
    let mut hi = vec![f64::NEG_INFINITY; nv];
    for (t, tri) in field.tri_indices.iter().enumerate() {
        for (k, &v) in tri.iter().enumerate() {
            let Some(value) = unavg.values.get(t * 3 + k).map(|&x| f64::from(x)).filter(|x| x.is_finite()) else {
                continue;
            };
            if let (Some(l), Some(h)) = (lo.get_mut(v as usize), hi.get_mut(v as usize)) {
                *l = l.min(value);
                *h = h.max(value);
            }
        }
    }
    let jumps: Vec<f64> = lo.iter().zip(&hi).map(|(l, h)| if h >= l { (h - l).max(0.0) } else { 0.0 }).collect();

    // The first vertex with the largest jump (deterministic).
    let (worst, max_jump_pa) =
        jumps.iter().copied().enumerate().fold((None, 0.0), |(at, best), (v, j)| if j > best { (Some(v), j) } else { (at, best) });
    let max_jump_pos_m = worst.and_then(|v| field.positions_m.get(v)).map_or([0.0; 3], |p| p.map(f64::from));
    let max_jump_faces: Vec<String> = match worst {
        Some(v) => {
            let fids: BTreeSet<u32> =
                field.tri_indices.iter().zip(&field.tri_face).filter(|(tri, _)| tri.contains(&(v as u32))).map(|(_, &f)| f).collect();
            let names: BTreeSet<&String> = fids.iter().filter_map(|&f| field.face_names.get(f as usize)).collect();
            names.into_iter().cloned().collect()
        }
        None => Vec::new(),
    };

    let surface_max = f64::from(avg.max_val);
    let max_jump_rel = if surface_max > 1e-12 { max_jump_pa / surface_max } else { 0.0 };
    let rms_avg = rms(avg.values.iter().map(|&x| f64::from(x)).filter(|x| x.is_finite()));
    let rms_jump_rel = rms(jumps.iter().copied()) / rms_avg.max(1e-12);
    Some(WireStressJumpStats {
        max_jump_pa,
        max_jump_rel,
        rms_jump_rel,
        max_jump_pos_m,
        max_jump_faces,
        max_unaveraged_von_mises_pa: max_unaveraged_von_mises(elements),
    })
}

/// The warning for a large relative stress jump, if `stats` has one.
pub fn stress_jump_warning(stats: &WireStressJumpStats, job: &WireJob) -> Option<String> {
    if stats.max_jump_rel.is_nan() || stats.max_jump_rel <= STRESS_JUMP_WARN_REL {
        return None;
    }
    let near = if stats.max_jump_faces.is_empty() {
        let p = stats.max_jump_pos_m.map(|c| c * 1e3);
        format!("({:.3}, {:.3}, {:.3}) mm", p[0], p[1], p[2])
    } else {
        let names: Vec<String> = stats.max_jump_faces.iter().map(|f| format!("'{f}'")).collect();
        format!("face {}", names.join(", "))
    };
    let mut warning = format!(
        "{STRESS_JUMP_WARNING} ({:.1}% of peak) near {near} — refine the mesh or check for a sharp-corner singularity",
        stats.max_jump_rel * 100.0
    );
    // Match the surface's qualified names. Copies of a part can share every local face name.
    let at_tie = job.ties.iter().flat_map(|tie| tie.main.iter().chain(&tie.secondary)).any(|r| {
        if job.bodies.len() <= 1 {
            return r.body == 0 && stats.max_jump_faces.contains(&r.face);
        }
        let Some(body) = job.bodies.get(r.body as usize) else { return false };
        let label = crate::assembly::qualified_name(&body.id, &r.face);
        // Body IDs and local names may both contain "::". Only trust an unambiguous label.
        stats.max_jump_faces.contains(&label)
            && !job.bodies.iter().any(|other| {
                other.id != body.id
                    && label
                        .strip_prefix(&other.id)
                        .and_then(|s| s.strip_prefix("::"))
                        .is_some_and(|name| other.geometry.faces.iter().any(|face| face.persistent_name == name))
            })
    });
    if at_tie {
        warning.push_str(
            ". Local stress at a bonded joint can depend on which side is main. Refine both meshes and, for fully overlapping faces, compare both tie directions before relying on local stress.",
        );
    }
    Some(warning)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jacobian_bins_follow_the_documented_edges() {
        let cases = [
            (-0.5, 0),
            (0.0, 0),
            (0.0999, 0),
            (0.1, 1),
            (0.1999, 1),
            (0.2, 2),
            (0.3999, 2),
            (0.4, 3),
            (0.5999, 3),
            (0.6, 4),
            (1.0, 4),
            (1.2, 4),
            (f64::NAN, 0),
        ];
        for (sj, bin) in cases {
            assert_eq!(jacobian_bin(sj), bin, "scaled Jacobian {sj}");
        }
    }

    #[test]
    fn a_regular_tetrahedron_has_a_unit_scaled_jacobian_and_inverting_it_flips_the_sign() {
        let s = 1.0 / 2f64.sqrt();
        let points = [[1.0, 0.0, -s], [-1.0, 0.0, -s], [0.0, 1.0, s], [0.0, -1.0, s]];
        // det(p1 - p0, p2 - p0, p3 - p0) > 0 for [0, 2, 1, 3], < 0 for [0, 1, 2, 3].
        let positive = corner_scaled_jacobian(&points, &[0, 2, 1, 3]).expect("measured");
        let inverted = corner_scaled_jacobian(&points, &[0, 1, 2, 3]).expect("measured");
        assert!((positive - 1.0).abs() < 1e-12, "{positive}");
        assert!(inverted < 0.0, "{inverted}");
        assert_eq!(corner_scaled_jacobian(&points, &[0, 1, 2]), None);
        assert_eq!(corner_scaled_jacobian(&points, &[0, 1, 2, 9]), None);
    }
}
