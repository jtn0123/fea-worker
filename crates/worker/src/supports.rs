//! Geometry of the Phase 2C supports and loads, read from the CAD boundary triangulation and the
//! faces' exact analytic surfaces before meshing.
//!
//! - A **symmetry plane** is named by its normal: given explicitly, or the analytic plane of each
//!   bound face, or (for a face without an analytic surface) the area-weighted normal of its
//!   triangles when they are flat. Every bound face must give the same plane direction.
//! - A **cylindrical support** and a **bearing load** turn about an axis: given explicitly, or the
//!   analytic cylinder of the bound faces, which must all share one axis line.
//! - The **rigid-body check** ([`crate::rigid`]) needs, for every support, the directions it holds
//!   at each supported CAD vertex: a frictionless face's normal (the plane's, the cylinder's
//!   radial direction, or the averaged triangle normal), a symmetry plane's normal, or a
//!   cylindrical support's radial, axial and tangential directions.

use std::collections::{BTreeMap, BTreeSet};

use fx_sim_wire::{WireAnalyticSurface, WireGeometry};

use crate::errors::WorkerError;
use crate::rigid::unit;

/// Largest sine of the angle between two face normals (or cylinder axes) taken as parallel.
const PARALLEL_SIN: f64 = 1e-3;
/// Largest sine of the angle between a triangle's normal and its face's mean normal, and largest
/// out-of-plane distance relative to the face's size, for a face without an analytic surface to
/// count as flat.
const FLAT_TOLERANCE: f64 = 1e-2;
/// Largest distance of one cylinder's axis from another's, relative to the radius, for them to be
/// the same axis line.
const COAXIAL_RELATIVE: f64 = 1e-3;

pub fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

pub fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn norm(v: [f64; 3]) -> f64 {
    dot(v, v).sqrt()
}

/// The triangles (as corner positions) of the faces `fids`.
pub fn face_triangles(g: &WireGeometry, fids: &[u32]) -> Vec<[[f64; 3]; 3]> {
    let wanted: BTreeSet<u32> = fids.iter().copied().collect();
    g.triangles
        .iter()
        .zip(&g.tri_face)
        .filter(|(_, f)| wanted.contains(f))
        .filter_map(|(t, _)| {
            let p = |i: u32| g.positions_m.get(i as usize).copied();
            Some([p(t[0])?, p(t[1])?, p(t[2])?])
        })
        .collect()
}

/// The vertex indices of the triangles of face `fid`.
pub fn face_vertices(g: &WireGeometry, fid: u32) -> BTreeSet<u32> {
    g.triangles.iter().zip(&g.tri_face).filter(|(_, f)| **f == fid).flat_map(|(t, _)| t.iter().copied()).collect()
}

fn face_label(g: &WireGeometry, fid: u32) -> String {
    g.faces.get(fid as usize).map_or_else(|| format!("#{fid}"), |f| f.persistent_name.clone())
}

/// The unit normal of a flat face from its triangulation (sign as the triangles' orientation), or
/// `None` when the face has no area or is not flat.
pub fn flat_mesh_normal(g: &WireGeometry, fid: u32) -> Option<[f64; 3]> {
    let tris = face_triangles(g, &[fid]);
    let mut sum = [0.0; 3];
    let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for t in &tris {
        let c = cross(sub(t[1], t[0]), sub(t[2], t[0]));
        for k in 0..3 {
            sum[k] += c[k];
        }
        for p in t {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
    }
    let n = unit(sum)?;
    let size = norm(sub(hi, lo));
    let origin = tris.first()?[0];
    for t in &tris {
        if let Some(nt) = unit(cross(sub(t[1], t[0]), sub(t[2], t[0])))
            && norm(cross(nt, n)) > FLAT_TOLERANCE
        {
            return None;
        }
        if t.iter().any(|p| dot(sub(*p, origin), n).abs() > FLAT_TOLERANCE * size) {
            return None;
        }
    }
    Some(n)
}

/// The unit normal of a symmetry plane: `explicit`, or the plane shared by the faces `fids`.
pub fn symmetry_normal(
    g: &WireGeometry,
    owner: &str,
    fids: &[u32],
    explicit: Option<[f64; 3]>,
) -> Result<[f64; 3], WorkerError> {
    if let Some(n) = explicit {
        return unit(n).ok_or_else(|| {
            WorkerError::invalid(Some(owner), format!("the symmetry plane normal {n:?} must be finite and not zero"))
        });
    }
    let mut found: Option<([f64; 3], String)> = None;
    for &fid in fids {
        let analytic = g.faces.get(fid as usize).and_then(|f| f.analytic);
        let n = match analytic {
            Some(WireAnalyticSurface::Plane { normal, .. }) => unit(normal),
            Some(_) => None,
            None => flat_mesh_normal(g, fid),
        };
        let label = face_label(g, fid);
        let Some(n) = n else {
            return Err(WorkerError::invalid_hint(
                Some(owner),
                format!("face '{label}' is not flat, so it cannot be a symmetry plane"),
                "A symmetry support needs flat faces that lie on the mirror plane. Pick planar faces, or use a frictionless support on curved faces.",
            ));
        };
        match &found {
            None => found = Some((n, label)),
            Some((n0, label0)) if norm(cross(*n0, n)) > PARALLEL_SIN => {
                return Err(WorkerError::invalid_hint(
                    Some(owner),
                    format!("faces '{label0}' and '{label}' are not parallel, so they are not one symmetry plane"),
                    "Use one symmetry support per mirror plane.",
                ));
            }
            Some(_) => {}
        }
    }
    found.map(|(n, _)| n).ok_or_else(|| WorkerError::invalid(Some(owner), "a symmetry support needs at least one face"))
}

/// The axis line `(origin, unit axis)` of a cylindrical support or bearing load: each of
/// `origin`/`axis` given explicitly or taken from the faces' shared analytic cylinder.
pub fn cylinder_axis(
    g: &WireGeometry,
    owner: &str,
    what: &str,
    fids: &[u32],
    origin: Option<[f64; 3]>,
    axis: Option<[f64; 3]>,
) -> Result<([f64; 3], [f64; 3]), WorkerError> {
    if let Some(o) = origin
        && o.iter().any(|c| !c.is_finite())
    {
        return Err(WorkerError::invalid(Some(owner), format!("the {what} axis origin must be finite")));
    }
    if let (Some(o), Some(a)) = (origin, axis) {
        let a = unit(a).ok_or_else(|| {
            WorkerError::invalid(Some(owner), format!("the {what} axis {a:?} must be finite and not zero"))
        })?;
        return Ok((o, a));
    }
    if let Some(a) = axis
        && unit(a).is_none()
    {
        return Err(WorkerError::invalid(Some(owner), format!("the {what} axis {a:?} must be finite and not zero")));
    }
    let mut found: Option<([f64; 3], [f64; 3], f64, String)> = None;
    for &fid in fids {
        let label = face_label(g, fid);
        let Some(WireAnalyticSurface::Cylinder { origin_m, axis: a, radius_m }) =
            g.faces.get(fid as usize).and_then(|f| f.analytic)
        else {
            return Err(WorkerError::invalid_hint(
                Some(owner),
                format!("face '{label}' is not a cylinder, so the {what} has no axis"),
                "Bind the support to cylindrical faces (a hole or a pin), or give its axis origin and direction explicitly.",
            ));
        };
        let Some(a) = unit(a) else {
            return Err(WorkerError::invalid(Some(owner), format!("face '{label}' has a zero cylinder axis")));
        };
        match &found {
            None => found = Some((origin_m, a, radius_m.abs(), label)),
            Some((o0, a0, r0, label0)) => {
                let off = sub(origin_m, *o0);
                let dist = norm(cross(off, *a0));
                if norm(cross(*a0, a)) > PARALLEL_SIN || dist > COAXIAL_RELATIVE * r0.max(radius_m.abs()) {
                    return Err(WorkerError::invalid_hint(
                        Some(owner),
                        format!("faces '{label0}' and '{label}' are cylinders about different axes"),
                        format!("Bind one {what} to coaxial faces only, or give its axis explicitly."),
                    ));
                }
            }
        }
    }
    let Some((o, a, _, _)) = found else {
        return Err(WorkerError::invalid(Some(owner), format!("the {what} needs at least one face")));
    };
    Ok((origin.unwrap_or(o), axis.and_then(unit).unwrap_or(a)))
}

/// The radial (away from the axis), axial and tangential (axis × radial) unit directions at `p`;
/// radial and tangential are `None` on the axis.
pub fn cylindrical_frame(p: [f64; 3], origin: [f64; 3], axis: [f64; 3]) -> (Option<[f64; 3]>, [f64; 3], Option<[f64; 3]>) {
    let rel = sub(p, origin);
    let along = dot(rel, axis);
    let radial = [rel[0] - along * axis[0], rel[1] - along * axis[1], rel[2] - along * axis[2]];
    let scale = norm(rel).max(f64::MIN_POSITIVE);
    let e_r = (norm(radial) > 1e-9 * scale).then(|| unit(radial)).flatten();
    let e_t = e_r.and_then(|r| unit(cross(axis, r)));
    (e_r, axis, e_t)
}

/// The directions a frictionless support on face `fid` holds at each of its CAD vertices: the
/// analytic plane's normal, a cylinder's or sphere's radial direction, or otherwise the
/// area-weighted normal of the face's triangles around the vertex.
pub fn frictionless_directions(g: &WireGeometry, fid: u32) -> Vec<([f64; 3], [f64; 3])> {
    let pos = |v: u32| g.positions_m.get(v as usize).copied();
    let analytic = g.faces.get(fid as usize).and_then(|f| f.analytic);
    let verts = face_vertices(g, fid);
    match analytic {
        Some(WireAnalyticSurface::Plane { normal, .. }) => {
            verts.iter().filter_map(|&v| Some((pos(v)?, normal))).collect()
        }
        Some(WireAnalyticSurface::Cylinder { origin_m, axis, .. }) => {
            let Some(a) = unit(axis) else { return Vec::new() };
            verts
                .iter()
                .filter_map(|&v| {
                    let p = pos(v)?;
                    Some((p, cylindrical_frame(p, origin_m, a).0?))
                })
                .collect()
        }
        Some(WireAnalyticSurface::Sphere { center_m, .. }) => {
            verts.iter().filter_map(|&v| pos(v).map(|p| (p, sub(p, center_m)))).collect()
        }
        _ => {
            let mut normals: BTreeMap<u32, [f64; 3]> = BTreeMap::new();
            for (t, _) in g.triangles.iter().zip(&g.tri_face).filter(|(_, f)| **f == fid) {
                let (Some(a), Some(b), Some(c)) = (pos(t[0]), pos(t[1]), pos(t[2])) else { continue };
                let n = cross(sub(b, a), sub(c, a));
                for &v in t {
                    let e = normals.entry(v).or_insert([0.0; 3]);
                    for k in 0..3 {
                        e[k] += n[k];
                    }
                }
            }
            normals.into_iter().filter_map(|(v, n)| Some((pos(v)?, n))).collect()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fx_sim_wire::WireFace;

    /// A unit square in the plane z = `z` (two triangles), with an optional analytic surface.
    fn square(z: f64, tilt: f64, analytic: Option<WireAnalyticSurface>) -> WireGeometry {
        WireGeometry {
            positions_m: vec![[0.0, 0.0, z], [1.0, 0.0, z], [1.0, 1.0, z + tilt], [0.0, 1.0, z]],
            triangles: vec![[0, 1, 2], [0, 2, 3]],
            tri_face: vec![0, 0],
            faces: vec![WireFace { persistent_name: "F".into(), inferred: false, cad_area_m2: None, analytic }],
            cad_volume_m3: None,
            weld_distance_m: 0.0,
        }
    }

    #[test]
    fn symmetry_normal_comes_from_the_plane_or_the_flat_mesh() {
        let g = square(0.0, 0.0, None);
        let n = symmetry_normal(&g, "S", &[0], None).expect("flat face");
        assert!((n[2] - 1.0).abs() < 1e-12, "{n:?}");
        let g = square(0.0, 0.0, Some(WireAnalyticSurface::Plane { point_m: [0.0; 3], normal: [0.0, 0.0, -2.0] }));
        assert_eq!(symmetry_normal(&g, "S", &[0], None).expect("plane"), [0.0, 0.0, -1.0]);
        assert_eq!(symmetry_normal(&g, "S", &[0], Some([3.0, 0.0, 0.0])).expect("explicit"), [1.0, 0.0, 0.0]);
        // A visibly bent quad is not a plane.
        let g = square(0.0, 0.3, None);
        let e = symmetry_normal(&g, "S", &[0], None).expect_err("bent face");
        assert!(e.to_wire().hint.is_some());
        assert!(symmetry_normal(&g, "S", &[0], Some([0.0; 3])).is_err());
    }

    #[test]
    fn a_cylinder_axis_is_taken_from_the_analytic_or_given() {
        let cyl = WireAnalyticSurface::Cylinder { origin_m: [1.0, 2.0, 0.0], axis: [0.0, 0.0, 5.0], radius_m: 0.5 };
        let g = square(0.0, 0.0, Some(cyl));
        assert_eq!(cylinder_axis(&g, "P", "pin", &[0], None, None).expect("cyl"), ([1.0, 2.0, 0.0], [0.0, 0.0, 1.0]));
        assert_eq!(
            cylinder_axis(&g, "P", "pin", &[0], Some([0.0; 3]), None).expect("origin given"),
            ([0.0; 3], [0.0, 0.0, 1.0])
        );
        let flat = square(0.0, 0.0, None);
        let e = cylinder_axis(&flat, "P", "pin", &[0], None, None).expect_err("not a cylinder");
        assert_eq!(e.to_wire().owner.as_deref(), Some("P"));
        assert!(cylinder_axis(&flat, "P", "pin", &[0], Some([0.0; 3]), Some([1.0, 0.0, 0.0])).is_ok());
    }

    #[test]
    fn the_cylindrical_frame_is_right_handed() {
        let (r, a, t) = cylindrical_frame([0.0, 2.0, 3.0], [0.0; 3], [0.0, 0.0, 1.0]);
        assert_eq!(r, Some([0.0, 1.0, 0.0]));
        assert_eq!(a, [0.0, 0.0, 1.0]);
        let t = t.expect("off axis");
        assert!((t[0] + 1.0).abs() < 1e-15 && t[1].abs() < 1e-15 && t[2].abs() < 1e-15, "{t:?}");
        assert_eq!(cylindrical_frame([0.0, 0.0, 3.0], [0.0; 3], [0.0, 0.0, 1.0]).0, None);
    }
}
