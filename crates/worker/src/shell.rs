//! Phase 5C thin-wall shell idealization (FieldCraft `Tri3` MITC3 shells).
//!
//! A sheet-metal part or a thin-walled housing meshed with solid tetrahedra needs several
//! elements through its wall to bend correctly. A shell study instead takes the CAD faces the
//! user picked ([`WireShellSection::face_names`]: one skin, or the mid-surface, of each wall) as
//! the shell's reference surface. An empty face list, or picked faces that close around a volume
//! (every face of the solid), is refused: both skins and the edges would each become a shell of
//! the full wall thickness, a closed box section several times too stiff in bending. Two picked
//! faces that face each other about one thickness apart (both skins of one wall) get a warning.
//!
//! 1. The faces' CAD triangles are welded (coincident vertices within the geometry's weld
//!    distance become one node) and refined by conforming longest-edge bisection until no edge
//!    is longer than the study's element size, so a planar CAD face of two triangles becomes a
//!    proper shell mesh (M.-C. Rivara, *Algorithms for refining triangular grids suitable for
//!    adaptive and multigrid techniques*, IJNME 20(4):745–756, 1984).
//! 2. Each triangle is a FieldCraft `Tri3` element (the MITC3 shell, six unknowns per node) with
//!    a `Shell { thickness, offset, points: 5 }` section; its normal follows the CAD face's
//!    outward winding.
//! 3. Supports and loads keep naming CAD faces. A face's shell nodes are the shell nodes nearest
//!    to it: the nodes on it (distance zero, e.g. the clamped edge of a sheet where its thin side
//!    face `X_MIN` is fixed) or, for a face across the wall from the shell surface (distance up to
//!    the thickness), the nodes facing it. A fixed support clamps the rotations too. A pressure
//!    acts on each shell triangle along that triangle's own area vector (turned round for the
//!    skin across the wall), so on a curved wall it pushes where each facet faces.
//! 4. A static study recovers the shell's surface stresses at the bottom and top of the section
//!    (`res.shells`); each node takes the larger von Mises stress of the two skins over the
//!    elements around it, so the peak bending stress on either side is what the contour shows.
//!
//! The surface field (`FXSF` v2) is the shell mesh itself, with the static frame's eight fields
//! (or one frame per mode of a modal study).

#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unimplemented, clippy::todo, clippy::unreachable)]
#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

use fieldcraft_model::{
    BoundaryCondition, Distribution, Elastic, ElementKind, Formulation, Load, Material, Model, Procedure, Section, SectionKind, Set, Step, Target,
};
use fieldcraft_solver::{FrequencyOptions, solve_frequency, solve_static};
use fx_sim_wire::{
    FieldLocation, PROTOCOL_VERSION, SurfaceFrame, WireAnalysisType, WireAnalyticSurface, WireConstraint, WireGeometry, WireJob, WireLoad,
    WireResultSummary, WireShellSection, WireStage, WireSurfaceField,
};

use crate::assembly::Assembly;
use crate::errors::WorkerError;
use crate::supports::{cross, dot, sub};
use crate::{
    MODAL_STEP, ProgressSink, STATIC_STEP, SolveOutput, analysis_name, label_index, modal, sanitize_fc_name, scalar_field, solver_limits,
    validate_common, vec3_norm, worker_info,
};

/// Integration points through the shell's thickness.
pub const SHELL_POINTS: u32 = 5;
/// Thickest shell accepted (m).
pub const MAX_THICKNESS_M: f64 = 10.0;
/// Rounds of longest-edge bisection at most.
const MAX_REFINE_ROUNDS: usize = 64;
/// The element size of a study that gives none: this fraction of the shell's bounding diagonal.
const DEFAULT_SIZE_FRACTION: f64 = 1.0 / 25.0;
/// A face this much further from the shell than its thickness has no shell nodes.
const FACE_REACH: f64 = 1.01;
/// A skin across the wall holds the shell nodes up to this many times its nearest node's
/// distance: a curved wall's faceted skins are not one distance apart everywhere.
const FACING_SPREAD: f64 = 1.1;
/// Minimum cosine (`|n_shell · n_face|`) for a shell triangle to count as co-facing with a CAD
/// face (~31.8°), rejecting perpendicular walls at a bend while accepting curved faceted skins.
const FACING_COS_MIN: f64 = 0.85;
/// Minimum projected overlap area as a fraction of a shell triangle's projected area to include
/// the triangle on a planar opposite-skin face (excludes triangles touching only along an edge).
const OVERLAP_AREA_FRAC: f64 = 1e-12;
/// Maximum bisection depth per CAD triangle when integrating a curved opposite-skin face.
const MAX_CURVED_SUB_DEPTH: u8 = 10;
/// Maximum leaf sub-triangles generated while integrating one curved opposite-skin CAD face.
const MAX_CURVED_SUB_TRIS: usize = 100_000;

const OWNER: &str = "shell";

/// Refusal of a shell study with no faces.
pub const NO_SHELL_FACES: &str = "the thin-wall shell has no faces picked; every face of the solid would become a shell, so both skins and \
the edges would each get the full wall thickness and the part would come out several times too stiff";
/// Refusal of a shell whose faces close around a volume.
pub const CLOSED_SHELL_FACES: &str = "the thin-wall shell's faces close around a volume (they are the whole skin of the solid), so both skins \
and the edges would each get the full wall thickness and the part would come out several times too stiff";
/// What to do instead of an empty or closed face list.
const PICK_ONE_SKIN_HINT: &str =
    "Pick the faces of one skin of each wall (or its mid-surface) as the shell's faces; with a skin, an offset of 0.5 puts the wall behind it.";
/// Two picked faces closer than this many thicknesses that face each other are both skins of one wall.
const OPPOSED_SKIN_REACH: f64 = 1.5;

/// True when a job asks for the shell idealization (on the job or on a body).
pub fn is_shell_job(job: &WireJob) -> bool {
    job.shell.is_some() || job.bodies.iter().any(|b| b.shell.is_some())
}

/// The checks only a shell study has: one body, a static or modal study, a thickness and offset
/// in range, and no ties or contacts.
fn validate_shell(job: &WireJob) -> Result<&WireShellSection, WorkerError> {
    if !job.bodies.is_empty() {
        return Err(WorkerError::invalid_hint(
            Some(OWNER),
            "the shell idealization works on a single-body study, not on an assembly",
            "Solve the thin-walled body on its own as a shell study, or mesh the assembly as solids.",
        ));
    }
    let sh = job.shell.as_ref().ok_or_else(|| WorkerError::invalid(Some(OWNER), "the study has no shell section"))?;
    if !matches!(job.analysis, WireAnalysisType::Static | WireAnalysisType::Modal { .. }) {
        return Err(WorkerError::invalid_hint(
            Some(OWNER),
            format!("a {} study cannot use the shell idealization yet", analysis_name(&job.analysis)),
            "Use a static or modal study for a shell, or mesh the part as a solid.",
        ));
    }
    if !(sh.thickness_m.is_finite() && sh.thickness_m > 0.0 && sh.thickness_m <= MAX_THICKNESS_M) {
        return Err(WorkerError::invalid_hint(
            Some(OWNER),
            format!("the shell thickness must be a positive length up to {MAX_THICKNESS_M} m, got {}", sh.thickness_m),
            "Give the wall thickness in metres.",
        ));
    }
    if !(sh.offset.is_finite() && (-0.5..=0.5).contains(&sh.offset)) {
        return Err(WorkerError::invalid_hint(
            Some(OWNER),
            format!("the shell offset is a fraction of the thickness in -0.5..=0.5, got {}", sh.offset),
            "Use 0 for faces on the mid-surface, 0.5 or -0.5 for faces on one skin.",
        ));
    }
    if sh.face_names.is_empty() {
        return Err(WorkerError::invalid_hint(Some(OWNER), NO_SHELL_FACES, PICK_ONE_SKIN_HINT));
    }
    if !job.ties.is_empty() || !job.contacts.is_empty() {
        return Err(WorkerError::invalid(Some(OWNER), "a shell study has a single body, so it has no ties or contacts"));
    }
    if let Some(size) = job.mesh.target_size_m
        && !(size.is_finite() && size > 0.0)
    {
        return Err(WorkerError::invalid(Some("mesh"), "the element size must be a positive length"));
    }
    if job.mesh.max_tets == 0 {
        return Err(WorkerError::invalid(Some("mesh"), "the element limit must be at least 1"));
    }
    Ok(sh)
}

// ---------------------------------------------------------------- geometry helpers

fn add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn scale(a: [f64; 3], k: f64) -> [f64; 3] {
    [a[0] * k, a[1] * k, a[2] * k]
}

fn dist(a: [f64; 3], b: [f64; 3]) -> f64 {
    vec3_norm(sub(a, b))
}

fn unit_vec(v: [f64; 3]) -> Option<[f64; 3]> {
    let n = vec3_norm(v);
    (n > 0.0 && n.is_finite()).then(|| scale(v, 1.0 / n))
}

/// Closest point on the triangle `abc` to `p` (Voronoi regions; C. Ericson, *Real-Time Collision
/// Detection*, 2005, §5.1.5).
fn point_triangle_closest(p: [f64; 3], a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> [f64; 3] {
    let ab = sub(b, a);
    let ac = sub(c, a);
    let ap = sub(p, a);
    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = sub(p, b);
    let d3 = dot(ab, bp);
    let d4 = dot(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return add(a, scale(ab, v));
    }
    let cp = sub(p, c);
    let d5 = dot(ab, cp);
    let d6 = dot(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return add(a, scale(ac, w));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return add(b, scale(sub(c, b), w));
    }
    let denom = va + vb + vc;
    if denom.abs() > 0.0 {
        let v = vb / denom;
        let w = vc / denom;
        add(a, add(scale(ab, v), scale(ac, w)))
    } else {
        // A degenerate (flat) triangle: the nearest point on its three edges.
        let candidates = [segment_closest(p, a, b), segment_closest(p, b, c), segment_closest(p, c, a)];
        candidates.into_iter().min_by(|x, y| dist(p, *x).total_cmp(&dist(p, *y))).unwrap_or(a)
    }
}

/// Closest point on the segment `ab` to `p`.
fn segment_closest(p: [f64; 3], a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    let ab = sub(b, a);
    let len2 = dot(ab, ab);
    let t = if len2 > 0.0 { (dot(sub(p, a), ab) / len2).clamp(0.0, 1.0) } else { 0.0 };
    add(a, scale(ab, t))
}

/// Distance from `p` to the triangle `abc` (closest point by Voronoi regions; C. Ericson,
/// *Real-Time Collision Detection*, 2005, §5.1.5).
pub fn point_triangle_distance(p: [f64; 3], a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
    dist(p, point_triangle_closest(p, a, b, c))
}

fn cross2(a: [f64; 2], b: [f64; 2]) -> f64 {
    a[0] * b[1] - a[1] * b[0]
}

fn sub2(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] - b[0], a[1] - b[1]]
}

/// Orthonormal in-plane basis `(u, v)` perpendicular to unit normal `n` (`u × v = n`).
fn plane_basis(n: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    let ax = if n[0].abs() <= n[1].abs() && n[0].abs() <= n[2].abs() {
        [1.0, 0.0, 0.0]
    } else if n[1].abs() <= n[2].abs() {
        [0.0, 1.0, 0.0]
    } else {
        [0.0, 0.0, 1.0]
    };
    let u = unit_vec(cross(n, ax)).unwrap_or([1.0, 0.0, 0.0]);
    let v = cross(n, u);
    (u, v)
}

/// If every triangle of a CAD face lies in one plane, returns `(origin, unit_normal)`.
fn planar_face(tris: &[[[f64; 3]; 3]], tri_av: &[[f64; 3]], eps: f64) -> Option<([f64; 3], [f64; 3])> {
    let sum_av = tri_av.iter().fold([0.0; 3], |acc, v| add(acc, *v));
    let total_area: f64 = tri_av.iter().map(|v| vec3_norm(*v)).sum();
    if !(total_area > 0.0 && vec3_norm(sum_av) >= 0.999 * total_area) {
        return None;
    }
    let n = unit_vec(sum_av)?;
    for &av in tri_av {
        if let Some(nt) = unit_vec(av)
            && dot(nt, n) < 0.999
        {
            return None;
        }
    }
    let origin = tris.first()?[0];
    let size = bbox_diagonal(tris.iter().flat_map(|t| t.iter().copied()));
    let tol = (1e-3 * size).max(eps);
    for t in tris {
        if t.iter().any(|&p| dot(sub(p, origin), n).abs() > tol) {
            return None;
        }
    }
    Some((origin, n))
}

/// Clip a convex 2D polygon against the left half-plane of directed edge `e0 -> e1`.
fn clip_half_plane(poly: &[[f64; 2]], e0: [f64; 2], e1: [f64; 2], out: &mut Vec<[f64; 2]>) {
    out.clear();
    let Some(&last) = poly.last() else { return };
    if poly.len() < 3 {
        return;
    }
    let edge = sub2(e1, e0);
    let side = |p: [f64; 2]| cross2(edge, sub2(p, e0));
    let mut prev = last;
    let mut d_prev = side(prev);
    for &curr in poly {
        let d_curr = side(curr);
        let prev_in = d_prev >= 0.0;
        let curr_in = d_curr >= 0.0;
        if prev_in != curr_in {
            let denom = d_prev - d_curr;
            if denom.abs() > 0.0 {
                let t = (d_prev / denom).clamp(0.0, 1.0);
                out.push([prev[0] + t * (curr[0] - prev[0]), prev[1] + t * (curr[1] - prev[1])]);
            }
        }
        if curr_in {
            out.push(curr);
        }
        prev = curr;
        d_prev = d_curr;
    }
}

/// Area and centroid of a simple convex 2D polygon (`None` if empty or degenerate).
fn polygon_area_centroid(poly: &[[f64; 2]]) -> Option<(f64, [f64; 2])> {
    let &p0 = poly.first()?;
    if poly.len() < 3 {
        return None;
    }
    let mut signed_area = 0.0;
    let mut cx = 0.0;
    let mut cy = 0.0;
    for pair in poly.get(1..)?.windows(2) {
        if let [p1, p2] = *pair {
            let a = 0.5 * cross2(sub2(p1, p0), sub2(p2, p0));
            signed_area += a;
            cx += a * (p0[0] + p1[0] + p2[0]) / 3.0;
            cy += a * (p0[1] + p1[1] + p2[1]) / 3.0;
        }
    }
    let area = signed_area.abs();
    (area > 0.0 && area.is_finite()).then(|| (area, [cx / signed_area, cy / signed_area]))
}

/// Non-negative barycentric coordinates `[λ0, λ1, λ2]` (summing to 1) of `c` in triangle `tri`.
fn barycentric_2d(c: [f64; 2], [p0, p1, p2]: [[f64; 2]; 3]) -> Option<[f64; 3]> {
    let e1 = sub2(p1, p0);
    let e2 = sub2(p2, p0);
    let det = cross2(e1, e2);
    if !(det.abs() > 0.0 && det.is_finite()) {
        return None;
    }
    let d = sub2(c, p0);
    let l1 = cross2(d, e2) / det;
    let l2 = cross2(e1, d) / det;
    let l0 = 1.0 - l1 - l2;
    let clamped = [l0.max(0.0), l1.max(0.0), l2.max(0.0)];
    let sum = clamped[0] + clamped[1] + clamped[2];
    (sum > 0.0 && sum.is_finite()).then(|| [clamped[0] / sum, clamped[1] / sum, clamped[2] / sum])
}

/// Area vector `(b − a) × (c − a) / 2` of a triangle.
fn area_vector(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> [f64; 3] {
    scale(cross(sub(b, a), sub(c, a)), 0.5)
}

/// Exact unit normal of an analytic surface at `p`, oriented to agree with `ref_dir` when
/// `ref_dir` is non-zero.
fn analytic_unit_normal(surface: WireAnalyticSurface, p: [f64; 3], ref_dir: [f64; 3]) -> Option<[f64; 3]> {
    let raw = match surface {
        WireAnalyticSurface::Plane { normal, .. } => unit_vec(normal),
        WireAnalyticSurface::Cylinder { origin_m, axis, .. } => {
            let a = unit_vec(axis)?;
            let rel = sub(p, origin_m);
            let radial = sub(rel, scale(a, dot(rel, a)));
            unit_vec(radial)
        }
        WireAnalyticSurface::Sphere { center_m, .. } => unit_vec(sub(p, center_m)),
        WireAnalyticSurface::Cone { apex_m, axis, half_angle_rad } => {
            let a = unit_vec(axis)?;
            let rel = sub(p, apex_m);
            let z = dot(rel, a);
            let e_r = unit_vec(sub(rel, scale(a, z)))?;
            let sign = if z >= 0.0 { 1.0 } else { -1.0 };
            unit_vec(sub(scale(e_r, half_angle_rad.cos()), scale(a, sign * half_angle_rad.sin())))
        }
        WireAnalyticSurface::Torus { center_m, axis, major_m, .. } => {
            let a = unit_vec(axis)?;
            let rel = sub(p, center_m);
            let e_r = unit_vec(sub(rel, scale(a, dot(rel, a))))?;
            let ring_pt = add(center_m, scale(e_r, major_m));
            unit_vec(sub(p, ring_pt))
        }
    }?;
    Some(if dot(raw, ref_dir) < 0.0 { scale(raw, -1.0) } else { raw })
}

/// Möller–Trumbore intersection of ray `origin + s * dir` (`|dir| = 1`) with triangle `abc`.
/// Returns `(s, barycentric)` with Euclidean edge tolerance `eps` (allowing hits within `eps` of
/// triangle edges/vertices without depending on triangle size).
fn ray_triangle_intersect(origin: [f64; 3], dir: [f64; 3], a: [f64; 3], b: [f64; 3], c: [f64; 3], eps: f64) -> Option<(f64, [f64; 3])> {
    let e1 = sub(b, a);
    let e2 = sub(c, a);
    let h = cross(dir, e2);
    let det = dot(e1, h);
    let area2 = vec3_norm(cross(e1, e2));
    if !(area2 > 0.0 && det.abs() > 1e-12 * area2 && det.is_finite()) {
        return None;
    }
    let inv_det = 1.0 / det;
    let s_vec = sub(origin, a);
    let u = dot(s_vec, h) * inv_det;
    let q = cross(s_vec, e1);
    let v = dot(dir, q) * inv_det;
    let w = 1.0 - u - v;
    let t = dot(e2, q) * inv_det;
    if !t.is_finite() {
        return None;
    }
    let inside = if u >= 0.0 && v >= 0.0 && w >= 0.0 {
        true
    } else {
        let p_hit = add(origin, scale(dir, t));
        dist(p_hit, point_triangle_closest(p_hit, a, b, c)) <= eps
    };
    if !inside {
        return None;
    }
    let clamped = [w.max(0.0), u.max(0.0), v.max(0.0)];
    let sum = clamped[0] + clamped[1] + clamped[2];
    (sum > 0.0 && sum.is_finite()).then(|| (t, [clamped[0] / sum, clamped[1] / sum, clamped[2] / sum]))
}

/// Clamped non-negative barycentric coordinates `[λ0, λ1, λ2]` of the orthogonal projection of `p`
/// onto triangle `abc`.
fn triangle_barycentric_3d(p: [f64; 3], a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> Option<[f64; 3]> {
    let v0 = sub(b, a);
    let v1 = sub(c, a);
    let v2 = sub(p, a);
    let d00 = dot(v0, v0);
    let d01 = dot(v0, v1);
    let d11 = dot(v1, v1);
    let d20 = dot(v2, v0);
    let d21 = dot(v2, v1);
    let denom = d00 * d11 - d01 * d01;
    if !(denom.abs() > 0.0 && denom.is_finite()) {
        return None;
    }
    let v = (d11 * d20 - d01 * d21) / denom;
    let w = (d00 * d21 - d01 * d20) / denom;
    let u = 1.0 - v - w;
    let clamped = [u.max(0.0), v.max(0.0), w.max(0.0)];
    let sum = clamped[0] + clamped[1] + clamped[2];
    (sum > 0.0 && sum.is_finite()).then(|| [clamped[0] / sum, clamped[1] / sum, clamped[2] / sum])
}

/// Interior angle (radians) at vertex `a` of triangle `abc`.
fn corner_angle(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
    let (Some(u), Some(v)) = (unit_vec(sub(b, a)), unit_vec(sub(c, a))) else {
        return 0.0;
    };
    dot(u, v).clamp(-1.0, 1.0).acos()
}

/// Angle-weighted smooth unit normals at each triangle's three corners, smoothing only across
/// creases with `dot(n_a, n_b) >= FACING_COS_MIN` (so sharp bends stay crisp) and extrapolating
/// free-boundary/seam corners of curved facets by reflecting adjacent interior-crease normals
/// across the facet normal.
fn smooth_indexed_corner_normals(points: &[[f64; 3]], tris: &[[u32; 3]]) -> Vec<[[f64; 3]; 3]> {
    let mut face_n: Vec<[f64; 3]> = Vec::with_capacity(tris.len());
    let mut inc: Vec<Vec<(usize, f64)>> = vec![Vec::new(); points.len()];
    for (ti, &t) in tris.iter().enumerate() {
        let a = points.get(t[0] as usize).copied().unwrap_or_default();
        let b = points.get(t[1] as usize).copied().unwrap_or_default();
        let c = points.get(t[2] as usize).copied().unwrap_or_default();
        let n = unit_vec(area_vector(a, b, c)).unwrap_or([0.0; 3]);
        face_n.push(n);
        let angs = [corner_angle(a, b, c), corner_angle(b, c, a), corner_angle(c, a, b)];
        for (k, &v) in t.iter().enumerate() {
            if let Some(list) = inc.get_mut(v as usize) {
                list.push((ti, angs[k]));
            }
        }
    }

    // Pass 1: smooth-group interior-angle-weighted vertex normal per triangle corner.
    let mut raw: Vec<[[f64; 3]; 3]> = Vec::with_capacity(tris.len());
    for (ti, &t) in tris.iter().enumerate() {
        let n_t = face_n.get(ti).copied().unwrap_or([0.0; 3]);
        let mut cn = [n_t; 3];
        if n_t != [0.0; 3] {
            for (k, &v) in t.iter().enumerate() {
                let mut sum = [0.0; 3];
                for &(t2, ang) in inc.get(v as usize).map(Vec::as_slice).unwrap_or_default() {
                    let n2 = face_n.get(t2).copied().unwrap_or([0.0; 3]);
                    if dot(n2, n_t) >= FACING_COS_MIN {
                        sum = add(sum, scale(n2, ang));
                    }
                }
                cn[k] = unit_vec(sum).unwrap_or(n_t);
            }
        }
        raw.push(cn);
    }

    // Pass 2: extrapolate free-edge/seam corners of curved facets whose smooth-group neighborhood
    // is coplanar with `n_t`, by reflecting non-coplanar smooth normals from the same facet across
    // `n_t`. Planar faces and sharp bends have no non-coplanar smooth neighbors and stay unchanged.
    let mut out = raw.clone();
    for (ti, &t) in tris.iter().enumerate() {
        let n_t = face_n.get(ti).copied().unwrap_or([0.0; 3]);
        if n_t == [0.0; 3] {
            continue;
        }
        for (k, &v) in t.iter().enumerate() {
            let n_raw = raw.get(ti).map(|cn| cn[k]).unwrap_or(n_t);
            if dot(n_raw, n_t) < 1.0 - 1e-9 {
                continue;
            }
            let mut refl_sum = [0.0; 3];
            let mut refl_count = 0usize;
            for &(t2, _) in inc.get(v as usize).map(Vec::as_slice).unwrap_or_default() {
                let n2 = face_n.get(t2).copied().unwrap_or([0.0; 3]);
                if dot(n2, n_t) < 1.0 - 1e-6 {
                    continue;
                }
                if let Some(&cn2) = raw.get(t2) {
                    for &nu in &cn2 {
                        let c = dot(nu, n_t);
                        if (FACING_COS_MIN..1.0 - 1e-6).contains(&c) {
                            let refl = sub(scale(n_t, 2.0 * c), nu);
                            refl_sum = add(refl_sum, refl);
                            refl_count += 1;
                        }
                    }
                }
            }
            if refl_count > 0
                && let Some(extrap) = unit_vec(refl_sum)
                && let Some(slot) = out.get_mut(ti)
            {
                slot[k] = extrap;
            }
        }
    }
    out
}

/// Angle-weighted smooth unit vertex normals for a CAD face's triangles (welding vertices within
/// `weld`), with boundary-facet curvature extrapolation so curved non-analytic opposite skins
/// project onto the shell without seam or edge gaps.
fn smooth_face_vertex_normals(tris: &[[[f64; 3]; 3]], tri_av: &[[f64; 3]], weld: f64) -> Vec<[[f64; 3]; 3]> {
    let cell_w = weld.max(1e-12);
    let cell = |p: [f64; 3]| p.map(|c| (c / cell_w).floor() as i64);
    let mut pts: Vec<[f64; 3]> = Vec::new();
    let mut grid: BTreeMap<[i64; 3], Vec<u32>> = BTreeMap::new();
    let mut indexed: Vec<[u32; 3]> = Vec::with_capacity(tris.len());
    for tri in tris {
        let mut ids = [0u32; 3];
        for (slot, &p) in ids.iter_mut().zip(tri) {
            let c = cell(p);
            let mut found: Option<u32> = None;
            for dx in -1..=1 {
                for dy in -1..=1 {
                    for dz in -1..=1 {
                        let key = [c[0].saturating_add(dx), c[1].saturating_add(dy), c[2].saturating_add(dz)];
                        for &s in grid.get(&key).map(Vec::as_slice).unwrap_or_default() {
                            if pts.get(s as usize).is_some_and(|q| dist(*q, p) <= cell_w) && found.is_none_or(|f| s < f) {
                                found = Some(s);
                            }
                        }
                    }
                }
            }
            let id = match found {
                Some(s) => s,
                None => {
                    let s = u32::try_from(pts.len()).unwrap_or(u32::MAX);
                    pts.push(p);
                    grid.entry(c).or_default().push(s);
                    s
                }
            };
            *slot = id;
        }
        indexed.push(ids);
    }
    let smooth = smooth_indexed_corner_normals(&pts, &indexed);
    smooth
        .into_iter()
        .zip(tri_av)
        .map(|(cn, &av)| {
            let fallback = unit_vec(av).unwrap_or([0.0; 3]);
            cn.map(|n| if n != [0.0; 3] { n } else { fallback })
        })
        .collect()
}

/// Shape quality `4 √3 A / (l₁² + l₂² + l₃²)` of a triangle: 1 equilateral, 0 degenerate.
fn triangle_quality(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
    let l2 = [sub(b, a), sub(c, b), sub(a, c)].iter().map(|e| dot(*e, *e)).sum::<f64>();
    if l2 > 0.0 { 4.0 * 3f64.sqrt() * vec3_norm(area_vector(a, b, c)) / l2 } else { 0.0 }
}

// ---------------------------------------------------------------- the shell mesh

/// A welded, refined triangle mesh of the shell's reference surface.
#[derive(Debug, Clone)]
pub struct ShellMesh {
    pub points: Vec<[f64; 3]>,
    /// Triangles in the CAD faces' outward winding.
    pub tris: Vec<[u32; 3]>,
    /// The CAD face of each triangle.
    pub tri_face: Vec<u32>,
    /// Smooth CAD-surface unit normals at each triangle's three corners, computed on the unrefined
    /// welded CAD surface and spherically bisected during refinement so curved faceted shells keep
    /// accurate per-sheet normals at every interior, seam and free-edge node.
    tri_normals: Vec<[[f64; 3]; 3]>,
}

/// The ordered key of an edge.
fn edge_key(a: u32, b: u32) -> (u32, u32) {
    (a.min(b), a.max(b))
}

impl ShellMesh {
    /// The welded triangles of the CAD faces `fids`, refined until no edge exceeds `size`.
    pub fn build(g: &WireGeometry, fids: &BTreeSet<u32>, size: f64, weld: f64, max_tris: usize) -> Result<ShellMesh, WorkerError> {
        let mut mesh = ShellMesh::welded(g, fids, weld)?;
        mesh.refine(size, max_tris)?;
        Ok(mesh)
    }

    /// The CAD triangles of `fids`, with vertices closer than `weld` merged (the lowest index
    /// wins) and degenerate triangles dropped.
    fn welded(g: &WireGeometry, fids: &BTreeSet<u32>, weld: f64) -> Result<ShellMesh, WorkerError> {
        let mut points: Vec<[f64; 3]> = Vec::new();
        let mut of_vertex: BTreeMap<u32, u32> = BTreeMap::new();
        let mut grid: BTreeMap<[i64; 3], Vec<u32>> = BTreeMap::new();
        let cell = |p: [f64; 3]| p.map(|c| (c / weld).floor() as i64);
        let mut tris = Vec::new();
        let mut tri_face = Vec::new();
        for (t, &f) in g.triangles.iter().zip(&g.tri_face) {
            if !fids.contains(&f) {
                continue;
            }
            let mut corners = [0u32; 3];
            for (slot, &v) in corners.iter_mut().zip(t) {
                if let Some(&s) = of_vertex.get(&v) {
                    *slot = s;
                    continue;
                }
                let p =
                    g.positions_m.get(v as usize).copied().ok_or_else(|| WorkerError::invalid(Some(OWNER), "a triangle indexes a missing vertex"))?;
                let c = cell(p);
                let mut found: Option<u32> = None;
                for dx in -1..=1 {
                    for dy in -1..=1 {
                        for dz in -1..=1 {
                            let key = [c[0].saturating_add(dx), c[1].saturating_add(dy), c[2].saturating_add(dz)];
                            for &s in grid.get(&key).map(Vec::as_slice).unwrap_or_default() {
                                let near = points.get(s as usize).is_some_and(|q| dist(*q, p) <= weld);
                                if near && found.is_none_or(|f| s < f) {
                                    found = Some(s);
                                }
                            }
                        }
                    }
                }
                let s = match found {
                    Some(s) => s,
                    None => {
                        let s = u32::try_from(points.len()).map_err(|_| WorkerError::invalid(Some(OWNER), "the shell has too many vertices"))?;
                        points.push(p);
                        grid.entry(c).or_default().push(s);
                        s
                    }
                };
                of_vertex.insert(v, s);
                *slot = s;
            }
            let [a, b, c] = corners;
            if a == b || b == c || c == a {
                continue;
            }
            let at = |i: u32| points.get(i as usize).copied().unwrap_or_default();
            let area = vec3_norm(area_vector(at(a), at(b), at(c)));
            if area.is_nan() || area <= 0.0 {
                continue;
            }
            tris.push(corners);
            tri_face.push(f);
        }
        if tris.is_empty() {
            return Err(WorkerError::invalid_hint(
                Some(OWNER),
                "the shell's faces have no triangles",
                "Pick the faces that form the thin wall's surface.",
            ));
        }
        let tri_normals = smooth_indexed_corner_normals(&points, &tris);
        Ok(ShellMesh { points, tris, tri_face, tri_normals })
    }

    fn point(&self, i: u32) -> [f64; 3] {
        self.points.get(i as usize).copied().unwrap_or_default()
    }

    fn edge_len(&self, a: u32, b: u32) -> f64 {
        let (lo, hi) = edge_key(a, b);
        dist(self.point(lo), self.point(hi))
    }

    /// The index (0..3) of a triangle's longest edge `(t[k], t[k + 1])`, ties broken by the
    /// edge's node labels so both neighbours of an edge agree.
    fn longest_edge(&self, t: [u32; 3]) -> usize {
        let edge = |k: usize| (t[k], t[(k + 1) % 3]);
        let mut best = 0;
        for k in 1..3 {
            let (a, b) = edge(k);
            let (c, d) = edge(best);
            let (lk, lb) = (self.edge_len(a, b), self.edge_len(c, d));
            if lk > lb || (lk == lb && edge_key(a, b) < edge_key(c, d)) {
                best = k;
            }
        }
        best
    }

    /// Conforming longest-edge bisection: each round splits every edge longer than `size` (plus
    /// the longest edge of every triangle with a split edge, which keeps the mesh conforming),
    /// until no edge is longer than `size`.
    fn refine(&mut self, size: f64, max_tris: usize) -> Result<(), WorkerError> {
        for _ in 0..MAX_REFINE_ROUNDS {
            let mut split: BTreeSet<(u32, u32)> = BTreeSet::new();
            for t in &self.tris {
                for k in 0..3 {
                    let (a, b) = (t[k], t[(k + 1) % 3]);
                    if self.edge_len(a, b) > size {
                        split.insert(edge_key(a, b));
                    }
                }
            }
            if split.is_empty() {
                return Ok(());
            }
            // Closure: a triangle with any split edge splits its longest edge too.
            loop {
                let mut more = Vec::new();
                for &t in &self.tris {
                    let any = (0..3).any(|k| split.contains(&edge_key(t[k], t[(k + 1) % 3])));
                    let l = self.longest_edge(t);
                    let longest = edge_key(t[l], t[(l + 1) % 3]);
                    if any && !split.contains(&longest) {
                        more.push(longest);
                    }
                }
                if more.is_empty() {
                    break;
                }
                split.extend(more);
            }
            let mut mid: BTreeMap<(u32, u32), u32> = BTreeMap::new();
            for &(a, b) in &split {
                let m = u32::try_from(self.points.len()).map_err(|_| WorkerError::invalid(Some(OWNER), "the shell has too many vertices"))?;
                self.points.push(scale(add(self.point(a), self.point(b)), 0.5));
                mid.insert((a, b), m);
            }
            let mut tris = Vec::with_capacity(self.tris.len() * 2);
            let mut tri_face = Vec::with_capacity(self.tris.len() * 2);
            let mut tri_normals = Vec::with_capacity(self.tris.len() * 2);
            for ((&t, &f), &tn) in self.tris.iter().zip(&self.tri_face).zip(&self.tri_normals) {
                let l = self.longest_edge(t);
                // Rotated so the longest edge is (v0, v1): the winding is kept.
                let (v0, v1, v2) = (t[l], t[(l + 1) % 3], t[(l + 2) % 3]);
                let (n0, n1, n2) = (tn[l], tn[(l + 1) % 3], tn[(l + 2) % 3]);
                let Some(&m) = mid.get(&edge_key(v0, v1)) else {
                    tris.push(t);
                    tri_face.push(f);
                    tri_normals.push(tn);
                    continue;
                };
                let nm = unit_vec(add(n0, n1)).unwrap_or(n0);
                let q = mid.get(&edge_key(v2, v0)).copied();
                let p = mid.get(&edge_key(v1, v2)).copied();
                let mut push = |tri: [u32; 3], norms: [[f64; 3]; 3]| {
                    tris.push(tri);
                    tri_face.push(f);
                    tri_normals.push(norms);
                };
                match q {
                    Some(q) => {
                        let nq = unit_vec(add(n2, n0)).unwrap_or(n2);
                        push([v0, m, q], [n0, nm, nq]);
                        push([m, v2, q], [nm, n2, nq]);
                    }
                    None => push([v0, m, v2], [n0, nm, n2]),
                }
                match p {
                    Some(p) => {
                        let np = unit_vec(add(n1, n2)).unwrap_or(n1);
                        push([m, v1, p], [nm, n1, np]);
                        push([m, p, v2], [nm, np, n2]);
                    }
                    None => push([m, v1, v2], [nm, n1, n2]),
                }
            }
            if tris.len() > max_tris {
                return Err(WorkerError::invalid_hint(
                    Some("mesh"),
                    format!("the shell mesh needs more than {max_tris} elements at this element size"),
                    "Use a larger element size, or raise the element limit (max_tets).",
                ));
            }
            self.tris = tris;
            self.tri_face = tri_face;
            self.tri_normals = tri_normals;
        }
        Err(WorkerError::MeshQuality(format!("the shell mesh did not reach the element size {size} m")))
    }

    /// Unique element edges `[a, b]` (`a < b`).
    pub fn edges(&self) -> Vec<[u32; 2]> {
        let set: BTreeSet<(u32, u32)> = self.tris.iter().flat_map(|t| (0..3).map(move |k| edge_key(t[k], t[(k + 1) % 3]))).collect();
        set.into_iter().map(|(a, b)| [a, b]).collect()
    }

    fn corners(&self, t: [u32; 3]) -> [[f64; 3]; 3] {
        t.map(|i| self.point(i))
    }

    pub fn total_area(&self) -> f64 {
        self.tris
            .iter()
            .map(|&t| {
                let [a, b, c] = self.corners(t);
                vec3_norm(area_vector(a, b, c))
            })
            .sum()
    }

    /// Whether the mesh closes around a volume: it has triangles and every edge is shared by
    /// two or more of them (no free boundary).
    pub fn is_closed(&self) -> bool {
        let mut count: BTreeMap<(u32, u32), u32> = BTreeMap::new();
        for t in &self.tris {
            for k in 0..3 {
                *count.entry(edge_key(t[k], t[(k + 1) % 3])).or_default() += 1;
            }
        }
        !count.is_empty() && count.values().all(|&c| c >= 2)
    }

    pub fn min_quality(&self) -> f64 {
        self.tris
            .iter()
            .map(|&t| {
                let [a, b, c] = self.corners(t);
                triangle_quality(a, b, c)
            })
            .fold(1.0, f64::min)
    }

    /// Per-edge (`(min, max)`) and per-node unit outward normals of the shell reference surface,
    /// accumulated from adjacent shell triangles. Used to transfer full-thickness end-face loads
    /// from the physical wall mid-surface (`−offset · t · n`) to reference-surface nodes.
    fn edge_and_node_normals(&self) -> ShellNormals {
        let mut edge_sum: BTreeMap<(u32, u32), [f64; 3]> = BTreeMap::new();
        let mut node_sum: Vec<[f64; 3]> = vec![[0.0; 3]; self.points.len()];
        for &t in &self.tris {
            let [a, b, c] = self.corners(t);
            let Some(n) = unit_vec(area_vector(a, b, c)) else { continue };
            for k in 0..3 {
                let key = edge_key(t[k], t[(k + 1) % 3]);
                let slot = edge_sum.entry(key).or_insert([0.0; 3]);
                *slot = add(*slot, n);
                if let Some(ns) = node_sum.get_mut(t[k] as usize) {
                    *ns = add(*ns, n);
                }
            }
        }
        let edges = edge_sum.into_iter().filter_map(|(k, v)| unit_vec(v).map(|u| (k, u))).collect();
        let nodes = node_sum.into_iter().map(|v| unit_vec(v).unwrap_or([0.0; 3])).collect();
        ShellNormals { edges, nodes }
    }

    /// For each node on the shell's free boundary (incident to an edge belonging to only one
    /// shell triangle), the unit tangent vectors pointing from that node along each incident free
    /// boundary edge.
    fn boundary_edge_dirs(&self) -> BTreeMap<u32, Vec<[f64; 3]>> {
        let mut count: BTreeMap<(u32, u32), u32> = BTreeMap::new();
        for t in &self.tris {
            for k in 0..3 {
                *count.entry(edge_key(t[k], t[(k + 1) % 3])).or_default() += 1;
            }
        }
        let mut dirs: BTreeMap<u32, Vec<[f64; 3]>> = BTreeMap::new();
        for ((a, b), c) in count {
            if c == 1
                && let Some(d_ab) = unit_vec(sub(self.point(b), self.point(a)))
            {
                dirs.entry(a).or_default().push(d_ab);
                dirs.entry(b).or_default().push(scale(d_ab, -1.0));
            }
        }
        dirs
    }
}

/// Unit outward shell normals by edge key and by 0-based node index.
#[derive(Debug, Default)]
struct ShellNormals {
    edges: BTreeMap<(u32, u32), [f64; 3]>,
    nodes: Vec<[f64; 3]>,
}

/// The diagonal of the bounding box of some points.
fn bbox_diagonal(points: impl Iterator<Item = [f64; 3]>) -> f64 {
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for p in points {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    let d = vec3_norm(sub(hi, lo));
    if d.is_finite() { d } else { 0.0 }
}

// ---------------------------------------------------------------- supports and loads on the shell

/// A shell triangle covered (wholly or partly) by a CAD face.
#[derive(Debug, Clone, Copy)]
pub struct FaceTri {
    /// 0-based index into [`ShellMesh::tris`].
    pub tri: usize,
    /// Consistent nodal area weights `[w0, w1, w2]` (m²) at the triangle's three corners.
    /// For a wholly covered triangle on the shell surface each is `A / 3`; for an opposite-skin
    /// face (planar or curved), `w0 + w1 + w2` equals the physical CAD face area carried by this
    /// shell triangle (including inner/outer curvature scaling on curved walls).
    pub corner_areas: [f64; 3],
    /// Consistent nodal outward area vectors `[a0, a1, a2]` (m²) at the triangle's three corners
    /// (positive pressure pushes corner `k` along `−a_k`).
    pub corner_area_vecs: [[f64; 3]; 3],
    /// Area-weighted physical transfer offset `Σ (w_k · r_k)` (m³) at each corner, where
    /// `r_k = p_cad − p_ref` is the vector from the shell reference surface to the CAD face. A
    /// uniform traction `τ` transfers nodal moment `corner_weighted_offsets[k] × τ`.
    pub corner_weighted_offsets: [[f64; 3]; 3],
    /// Pressure-induced transfer moment per unit pressure `Σ (r_k × (−a_k))` (m³) at each corner.
    pub corner_pressure_moments: [[f64; 3]; 3],
}

impl FaceTri {
    fn zero(tri: usize) -> Self {
        Self {
            tri,
            corner_areas: [0.0; 3],
            corner_area_vecs: [[0.0; 3]; 3],
            corner_weighted_offsets: [[0.0; 3]; 3],
            corner_pressure_moments: [[0.0; 3]; 3],
        }
    }
}

/// A shell edge covered by a thin CAD side/end face, carrying its clipped strip area, outward
/// normal and effective through-thickness transfer offset.
#[derive(Debug, Clone, Copy)]
pub struct FaceEdge {
    /// 0-based shell node indices `[a, b]` (`a < b`).
    pub nodes: [u32; 2],
    /// Consistent nodal area weights `[w_a, w_b]` (m²) integrated over the clipped CAD face strip
    /// (`w_a + w_b = A_strip`).
    pub node_areas: [f64; 2],
    /// Local outward unit normal of the CAD side/end face on this strip (positive pressure pushes
    /// along `−outward`).
    pub outward: [f64; 3],
    /// Statically equivalent transfer offset vector (m) from the shell reference edge to the
    /// strip's effective line of action (`M_i = offset × F_i`).
    pub offset: [f64; 3],
}

/// How a CAD face meets the shell: its nodes and, among them, the shell triangles or edges it
/// covers.
#[derive(Debug, Clone, Default)]
pub struct FaceNodes {
    /// 0-based shell nodes, ascending.
    pub nodes: Vec<u32>,
    /// Shell triangles covered (wholly or partly) by the face, with consistent nodal area weights,
    /// area vectors and transfer offsets (a face of the shell surface, or the skin across the wall).
    pub tris: Vec<FaceTri>,
    /// Shell edges covered by a thin side/end face meeting the shell along a line, with clipped
    /// strip areas, local outward normals and through-thickness offsets.
    pub edges: Vec<FaceEdge>,
}

impl FaceNodes {
    /// Total physical CAD area (m²) represented by this face on the shell (`0.0` for point-only
    /// contact).
    fn total_area(&self) -> f64 {
        if !self.tris.is_empty() {
            self.tris.iter().map(|ft| ft.corner_areas[0] + ft.corner_areas[1] + ft.corner_areas[2]).sum()
        } else if !self.edges.is_empty() {
            self.edges.iter().map(|fe| fe.node_areas[0] + fe.node_areas[1]).sum()
        } else {
            0.0
        }
    }
}

/// Finds the shell nodes, triangles and edges of CAD faces by proximity, local orientation and
/// projected overlap.
struct FaceLocator<'a> {
    g: &'a WireGeometry,
    mesh: &'a ShellMesh,
    thickness: f64,
    offset: f64,
    shell_normals: &'a ShellNormals,
    /// Distance below which two points coincide.
    eps: f64,
}

impl FaceLocator<'_> {
    fn locate(&self, owner: &str, fid: u32, label: &str) -> Result<FaceNodes, WorkerError> {
        let tris: Vec<[[f64; 3]; 3]> = crate::supports::face_triangles(self.g, &[fid]);
        if tris.is_empty() {
            return Err(WorkerError::EmptyBoundaryFace { owner: owner.to_string(), face: label.to_string() });
        }
        let tri_av: Vec<[f64; 3]> = tris.iter().map(|[a, b, c]| area_vector(*a, *b, *c)).collect();
        let sum_normal = tri_av.iter().fold([0.0; 3], |acc, v| add(acc, *v));
        let face_normal = unit_vec(sum_normal).unwrap_or([0.0; 3]);
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for [a, b, c] in &tris {
            for p in [a, b, c] {
                for k in 0..3 {
                    lo[k] = lo[k].min(p[k]);
                    hi[k] = hi[k].max(p[k]);
                }
            }
        }
        let reach = FACE_REACH * self.thickness + self.eps;
        // Candidates up to the spread a curved skin across the wall needs.
        let far = FACING_SPREAD * reach;
        let near_box = |p: [f64; 3], pad: f64| (0..3).all(|k| p[k] >= lo[k] - pad && p[k] <= hi[k] + pad);

        // 1. Direct contact nodes (distance <= eps) and on-shell surface triangles.
        let mut on_nodes: BTreeMap<u32, [f64; 3]> = BTreeMap::new();
        let mut ds: Vec<f64> = Vec::with_capacity(tris.len());
        for (i, &p) in self.mesh.points.iter().enumerate() {
            if !near_box(p, self.eps) {
                continue;
            }
            ds.clear();
            ds.extend(tris.iter().map(|[a, b, c]| point_triangle_distance(p, *a, *b, *c)));
            let d = ds.iter().copied().fold(f64::INFINITY, f64::min);
            if d <= self.eps
                && let Ok(i) = u32::try_from(i)
            {
                let local = ds.iter().zip(&tri_av).filter(|(di, _)| **di <= d + self.eps).fold([0.0; 3], |acc, (_, v)| add(acc, *v));
                on_nodes.insert(i, local);
            }
        }
        if !on_nodes.is_empty() {
            let mut on_shell_tris: Vec<FaceTri> = Vec::new();
            for (k, &t) in self.mesh.tris.iter().enumerate() {
                if !t.iter().all(|i| on_nodes.contains_key(i)) {
                    continue;
                }
                let [a, b, c] = self.mesh.corners(t);
                let av = area_vector(a, b, c);
                let area = vec3_norm(av);
                let Some(n_tri) = unit_vec(av) else { continue };
                let c_t = scale(add(add(a, b), c), 1.0 / 3.0);
                ds.clear();
                ds.extend(tris.iter().map(|[pa, pb, pc]| point_triangle_distance(c_t, *pa, *pb, *pc)));
                let d_c = ds.iter().copied().fold(f64::INFINITY, f64::min);
                if d_c > self.eps {
                    continue;
                }
                let local = ds.iter().zip(&tri_av).filter(|(di, _)| **di <= d_c + self.eps).fold([0.0; 3], |acc, (_, v)| add(acc, *v));
                let Some(n_local) = unit_vec(local).or_else(|| unit_vec(face_normal)) else { continue };
                let align = dot(n_tri, n_local);
                if align.abs() < FACING_COS_MIN {
                    continue;
                }
                let side = if align < 0.0 { -1.0 } else { 1.0 };
                let out_vec = scale(n_tri, side * (area / 3.0));
                on_shell_tris.push(FaceTri {
                    tri: k,
                    corner_areas: [area / 3.0; 3],
                    corner_area_vecs: [out_vec; 3],
                    corner_weighted_offsets: [[0.0; 3]; 3],
                    corner_pressure_moments: [[0.0; 3]; 3],
                });
            }
            if !on_shell_tris.is_empty() {
                let nodes_set: BTreeSet<u32> =
                    on_shell_tris.iter().filter_map(|ft| self.mesh.tris.get(ft.tri)).flat_map(|t| t.iter().copied()).collect();
                return Ok(FaceNodes { nodes: nodes_set.into_iter().collect(), tris: on_shell_tris, edges: Vec::new() });
            }
        }

        // 2. Opposite-skin matching across the wall: restrict by local surface orientation and
        //    projected footprint overlap so perpendicular walls across a bend never participate.
        let planar = planar_face(&tris, &tri_av, self.eps);
        if let Some((origin, n_face)) = planar {
            if let Some(found) = self.locate_planar_opposite(&tris, origin, n_face, reach, far) {
                return Ok(found);
            }
        } else {
            let analytic = self.g.faces.get(fid as usize).and_then(|f| f.analytic);
            if let Some(found) = self.locate_curved_opposite(&tris, &tri_av, analytic, lo, hi, reach, far) {
                return Ok(found);
            }
        }

        // 3. Thin side/end face meeting the shell along edges (or single nodes) at distance <= eps.
        if !on_nodes.is_empty() {
            return Ok(self.locate_side_edges(&tris, &tri_av, planar, &on_nodes, face_normal));
        }

        Err(WorkerError::invalid_hint(
            Some(owner),
            format!("face '{label}' does not touch the shell (no shell node within the wall thickness of it)"),
            "Pick a face on the shell surface, an edge face of the wall, or the skin across the wall from it.",
        ))
    }

    /// Match a planar opposite-skin CAD face by orientation alignment, signed wall depth along
    /// `−n_face`, and exact 2D projected polygon overlap against the CAD face's triangles.
    fn locate_planar_opposite(&self, tris: &[[[f64; 3]; 3]], origin: [f64; 3], n_face: [f64; 3], reach: f64, far: f64) -> Option<FaceNodes> {
        let (u_ax, v_ax) = plane_basis(n_face);
        let proj2 = |p: [f64; 3]| {
            let d = sub(p, origin);
            [dot(d, u_ax), dot(d, v_ax)]
        };
        struct CadTri2d {
            verts: [[f64; 2]; 3],
            lo: [f64; 2],
            hi: [f64; 2],
        }
        struct PlanarCandidate {
            tri: usize,
            depth: f64,
            corner_depths: [f64; 3],
            area: f64,
            bary: [f64; 3],
        }
        let mut cad_2d: Vec<CadTri2d> = Vec::with_capacity(tris.len());
        let mut face_lo = [f64::INFINITY; 2];
        let mut face_hi = [f64::NEG_INFINITY; 2];
        for &[a, b, c] in tris {
            let mut q = [proj2(a), proj2(b), proj2(c)];
            let s2 = cross2(sub2(q[1], q[0]), sub2(q[2], q[0]));
            if s2.abs() <= 0.0 || !s2.is_finite() {
                continue;
            }
            if s2 < 0.0 {
                q.swap(1, 2);
            }
            let q_lo = [q[0][0].min(q[1][0]).min(q[2][0]), q[0][1].min(q[1][1]).min(q[2][1])];
            let q_hi = [q[0][0].max(q[1][0]).max(q[2][0]), q[0][1].max(q[1][1]).max(q[2][1])];
            for k in 0..2 {
                face_lo[k] = face_lo[k].min(q_lo[k]);
                face_hi[k] = face_hi[k].max(q_hi[k]);
            }
            cad_2d.push(CadTri2d { verts: q, lo: q_lo, hi: q_hi });
        }
        if cad_2d.is_empty() {
            return None;
        }

        let mut candidates: Vec<PlanarCandidate> = Vec::new();
        let mut buf_a: Vec<[f64; 2]> = Vec::with_capacity(8);
        let mut buf_b: Vec<[f64; 2]> = Vec::with_capacity(8);
        for (k, &t) in self.mesh.tris.iter().enumerate() {
            let corners = self.mesh.corners(t);
            let av = area_vector(corners[0], corners[1], corners[2]);
            let Some(n_tri) = unit_vec(av) else { continue };
            if dot(n_tri, n_face).abs() < FACING_COS_MIN {
                continue;
            }
            // Signed depth behind the CAD face (along −n_face, into the solid wall):
            // `p_cad_j = p_j + hs[j] * n_face`.
            let hs = corners.map(|p| dot(sub(origin, p), n_face));
            let h_mean = (hs[0] + hs[1] + hs[2]) / 3.0;
            if !(h_mean > self.eps && hs.iter().all(|&h| h >= -self.eps && h <= far)) {
                continue;
            }
            let t2 = corners.map(proj2);
            let t_lo = [t2[0][0].min(t2[1][0]).min(t2[2][0]), t2[0][1].min(t2[1][1]).min(t2[2][1])];
            let t_hi = [t2[0][0].max(t2[1][0]).max(t2[2][0]), t2[0][1].max(t2[1][1]).max(t2[2][1])];
            if t_hi[0] < face_lo[0] || t_lo[0] > face_hi[0] || t_hi[1] < face_lo[1] || t_lo[1] > face_hi[1] {
                continue;
            }
            let t2_area = 0.5 * cross2(sub2(t2[1], t2[0]), sub2(t2[2], t2[0])).abs();
            if !(t2_area > 0.0 && t2_area.is_finite()) {
                continue;
            }
            let mut ov_area = 0.0;
            let mut mom_u = 0.0;
            let mut mom_v = 0.0;
            for cad in &cad_2d {
                if t_hi[0] < cad.lo[0] || t_lo[0] > cad.hi[0] || t_hi[1] < cad.lo[1] || t_lo[1] > cad.hi[1] {
                    continue;
                }
                let q = cad.verts;
                buf_a.clear();
                buf_a.extend_from_slice(&t2);
                clip_half_plane(&buf_a, q[0], q[1], &mut buf_b);
                clip_half_plane(&buf_b, q[1], q[2], &mut buf_a);
                clip_half_plane(&buf_a, q[2], q[0], &mut buf_b);
                if let Some((a_clip, c_clip)) = polygon_area_centroid(&buf_b) {
                    ov_area += a_clip;
                    mom_u += a_clip * c_clip[0];
                    mom_v += a_clip * c_clip[1];
                }
            }
            if ov_area > OVERLAP_AREA_FRAC * t2_area {
                let c_ov = [mom_u / ov_area, mom_v / ov_area];
                if let Some(bary) = barycentric_2d(c_ov, t2) {
                    candidates.push(PlanarCandidate { tri: k, depth: h_mean, corner_depths: hs, area: ov_area, bary });
                }
            }
        }
        let h_min = candidates.iter().map(|c| c.depth).fold(f64::INFINITY, f64::min);
        if !h_min.is_finite() || h_min > reach {
            return None;
        }
        let max_h = FACING_SPREAD * h_min + self.eps;
        let mut face_tris: Vec<FaceTri> = Vec::new();
        let mut corner_nodes: BTreeSet<u32> = BTreeSet::new();
        for c in candidates {
            if c.depth > max_h {
                continue;
            }
            let w = [c.area * c.bary[0], c.area * c.bary[1], c.area * c.bary[2]];
            let area_vecs = [scale(n_face, w[0]), scale(n_face, w[1]), scale(n_face, w[2])];
            // Exact physical offset at corner j: `r_j = hs[j] * n_face`, weighted by `w[j]`.
            let weighted_offsets =
                [scale(n_face, w[0] * c.corner_depths[0]), scale(n_face, w[1] * c.corner_depths[1]), scale(n_face, w[2] * c.corner_depths[2])];
            face_tris.push(FaceTri {
                tri: c.tri,
                corner_areas: w,
                corner_area_vecs: area_vecs,
                corner_weighted_offsets: weighted_offsets,
                corner_pressure_moments: [[0.0; 3]; 3],
            });
            if let Some(&t) = self.mesh.tris.get(c.tri) {
                corner_nodes.extend(t);
            }
        }
        if face_tris.is_empty() {
            return None;
        }
        // Supported nodes on a planar opposite skin: only nodes whose orthogonal projection onto
        // the CAD face plane lands inside the CAD face footprint (within `eps`), preventing
        // straddling triangles from clamping nodes outside the physical face. If a tiny patch
        // contains no mesh vertex at all, fall back to the overlapping triangles' corners.
        let strict_nodes: Vec<u32> = corner_nodes
            .iter()
            .copied()
            .filter(|&i| {
                let p = self.mesh.point(i);
                let p_proj = add(p, scale(n_face, dot(sub(origin, p), n_face)));
                tris.iter().any(|[a, b, c]| point_triangle_distance(p_proj, *a, *b, *c) <= self.eps)
            })
            .collect();
        let nodes = if strict_nodes.is_empty() { corner_nodes.into_iter().collect() } else { strict_nodes };
        Some(FaceNodes { nodes, tris: face_tris, edges: Vec::new() })
    }

    /// Match a curved (non-planar) opposite-skin CAD face by integrating directly over the CAD
    /// face's triangles and projecting each quadrature point across the wall onto the shell mesh.
    /// This preserves the CAD face's true inner/outer area and resultant, counts multi-face seams
    /// exactly once, preserves through-thickness transfer moments, and clips support nodes
    /// strictly to the CAD face footprint.
    #[allow(clippy::too_many_arguments)]
    fn locate_curved_opposite(
        &self,
        tris: &[[[f64; 3]; 3]],
        tri_av: &[[f64; 3]],
        analytic: Option<WireAnalyticSurface>,
        lo: [f64; 3],
        hi: [f64; 3],
        reach: f64,
        far: f64,
    ) -> Option<FaceNodes> {
        struct ShellCand {
            tri: usize,
            corners: [[f64; 3]; 3],
            normal: [f64; 3],
        }
        struct CurvedHit {
            tri: usize,
            dist: f64,
            bary: [f64; 3],
            q: [f64; 3],
            p_hit: [f64; 3],
            weight: f64,
            outward: [f64; 3],
        }

        // 1. Collect candidate shell triangles whose bounding boxes overlap `[lo - far, hi + far]`.
        let mut cands: Vec<ShellCand> = Vec::new();
        let mut cand_boxes: Vec<([f64; 3], [f64; 3])> = Vec::new();
        let mut edge_sum = 0.0;
        let mut edge_count = 0usize;
        for (k, &t) in self.mesh.tris.iter().enumerate() {
            let corners = self.mesh.corners(t);
            let mut t_lo = [f64::INFINITY; 3];
            let mut t_hi = [f64::NEG_INFINITY; 3];
            for p in &corners {
                for axis in 0..3 {
                    t_lo[axis] = t_lo[axis].min(p[axis]);
                    t_hi[axis] = t_hi[axis].max(p[axis]);
                }
            }
            if (0..3).any(|axis| t_hi[axis] < lo[axis] - far || t_lo[axis] > hi[axis] + far) {
                continue;
            }
            let Some(normal) = unit_vec(area_vector(corners[0], corners[1], corners[2])) else { continue };
            edge_sum += dist(corners[0], corners[1]) + dist(corners[1], corners[2]) + dist(corners[2], corners[0]);
            edge_count += 3;
            cands.push(ShellCand { tri: k, corners, normal });
            cand_boxes.push((t_lo, t_hi));
        }
        if cands.is_empty() {
            return None;
        }

        // 2. Build a 3D spatial grid over candidate shell triangles for fast ray/closest queries.
        let diag = vec3_norm(sub(hi, lo));
        let h_shell = if edge_count > 0 { edge_sum / edge_count as f64 } else { diag * 0.05 };
        let cell_size = h_shell.max(far).max(self.eps * 100.0);
        let cell_of = |p: [f64; 3]| p.map(|c| (c / cell_size).floor() as i64);
        let mut grid: BTreeMap<[i64; 3], Vec<usize>> = BTreeMap::new();
        let mut large_cands: Vec<usize> = Vec::new();
        for (idx, &(t_lo, t_hi)) in cand_boxes.iter().enumerate() {
            let c_lo = cell_of([t_lo[0] - self.eps, t_lo[1] - self.eps, t_lo[2] - self.eps]);
            let c_hi = cell_of([t_hi[0] + self.eps, t_hi[1] + self.eps, t_hi[2] + self.eps]);
            let spans_ok = (0..3).all(|axis| c_hi[axis].saturating_sub(c_lo[axis]) <= 3);
            if spans_ok {
                for ix in c_lo[0]..=c_hi[0] {
                    for iy in c_lo[1]..=c_hi[1] {
                        for iz in c_lo[2]..=c_hi[2] {
                            grid.entry([ix, iy, iz]).or_default().push(idx);
                        }
                    }
                }
            } else {
                large_cands.push(idx);
            }
        }

        // Degree-4 six-point Dunavant quadrature rule on the reference triangle (all interior,
        // positive weights summing to 1.0).
        const A1: f64 = 0.445_948_490_915_965;
        const B1: f64 = 1.0 - 2.0 * A1;
        const W1: f64 = 0.223_381_589_678_011_47;
        const A2: f64 = 0.091_576_213_509_771;
        const B2: f64 = 1.0 - 2.0 * A2;
        const W2: f64 = (1.0 - 3.0 * W1) / 3.0;
        const QUAD6: [([f64; 3], f64); 6] =
            [([A1, A1, B1], W1), ([A1, B1, A1], W1), ([B1, A1, A1], W1), ([A2, A2, B2], W2), ([A2, B2, A2], W2), ([B2, A2, A2], W2)];

        let min_sub = (diag / 100.0).max(self.eps * 10.0);
        let max_sub = (0.25 * diag).max(min_sub);
        let h_sub = h_shell.clamp(min_sub, max_sub);
        let smooth_normals = if analytic.is_none() { smooth_face_vertex_normals(tris, tri_av, self.eps) } else { Vec::new() };
        let mut remaining_splits = MAX_CURVED_SUB_TRIS.saturating_sub(tris.len());
        type SubTriangle = ([[f64; 3]; 3], [[f64; 3]; 3], u8);
        let mut stack: Vec<SubTriangle> = Vec::with_capacity(64);
        let mut stamp: Vec<u64> = vec![0; cands.len()];
        let mut cur_stamp: u64 = 0;
        let mut hits: Vec<CurvedHit> = Vec::new();
        let lateral_tol = (0.25 * self.thickness).max(4.0 * self.eps);

        // 3. Subdivide each CAD triangle and project every interior quadrature point across the wall.
        for (r, (&cad_tri, &av)) in tris.iter().zip(tri_av).enumerate() {
            let Some(n_q) = unit_vec(av) else { continue };
            let v_norms = smooth_normals.get(r).copied().unwrap_or([n_q; 3]);
            stack.clear();
            stack.push((cad_tri, v_norms, 0));
            while let Some((sub_tri, sub_n, depth)) = stack.pop() {
                let l01 = dist(sub_tri[0], sub_tri[1]);
                let l12 = dist(sub_tri[1], sub_tri[2]);
                let l20 = dist(sub_tri[2], sub_tri[0]);
                let (longest_idx, longest_len) = if l01 >= l12 && l01 >= l20 {
                    (0usize, l01)
                } else if l12 >= l20 {
                    (1usize, l12)
                } else {
                    (2usize, l20)
                };
                if longest_len > h_sub && depth < MAX_CURVED_SUB_DEPTH && remaining_splits > 0 {
                    remaining_splits -= 1;
                    let i0 = longest_idx;
                    let i1 = (longest_idx + 1) % 3;
                    let i2 = (longest_idx + 2) % 3;
                    let mid_p = scale(add(sub_tri[i0], sub_tri[i1]), 0.5);
                    let mid_n = unit_vec(add(sub_n[i0], sub_n[i1])).unwrap_or(n_q);
                    stack.push(([sub_tri[i0], mid_p, sub_tri[i2]], [sub_n[i0], mid_n, sub_n[i2]], depth + 1));
                    stack.push(([mid_p, sub_tri[i1], sub_tri[i2]], [mid_n, sub_n[i1], sub_n[i2]], depth + 1));
                    continue;
                }
                let a_sub = vec3_norm(area_vector(sub_tri[0], sub_tri[1], sub_tri[2]));
                if !(a_sub > 0.0 && a_sub.is_finite()) {
                    continue;
                }
                for &(l, qw) in &QUAD6 {
                    let q = add(add(scale(sub_tri[0], l[0]), scale(sub_tri[1], l[1])), scale(sub_tri[2], l[2]));
                    let w_q = a_sub * qw;
                    let n_proj = analytic
                        .and_then(|s| analytic_unit_normal(s, q, n_q))
                        .or_else(|| unit_vec(add(add(scale(sub_n[0], l[0]), scale(sub_n[1], l[1])), scale(sub_n[2], l[2]))))
                        .unwrap_or(n_q);
                    let ray_dir = scale(n_proj, -1.0);
                    let ray_end = add(q, scale(ray_dir, far));
                    let r_lo = [q[0].min(ray_end[0]) - self.eps, q[1].min(ray_end[1]) - self.eps, q[2].min(ray_end[2]) - self.eps];
                    let r_hi = [q[0].max(ray_end[0]) + self.eps, q[1].max(ray_end[1]) + self.eps, q[2].max(ray_end[2]) + self.eps];
                    let c_lo = cell_of(r_lo);
                    let c_hi = cell_of(r_hi);

                    cur_stamp = cur_stamp.wrapping_add(1);
                    let mut best_ray: Option<(usize, f64, [f64; 3], [f64; 3])> = None;
                    let mut check_ray = |idx: usize| {
                        let Some(st) = stamp.get_mut(idx) else { return };
                        if *st == cur_stamp {
                            return;
                        }
                        *st = cur_stamp;
                        let Some(cand) = cands.get(idx) else { return };
                        if dot(cand.normal, n_q).abs() < FACING_COS_MIN {
                            return;
                        }
                        let [ta, tb, tc] = cand.corners;
                        if let Some((s, bary)) = ray_triangle_intersect(q, ray_dir, ta, tb, tc, self.eps)
                            && s > self.eps
                            && s <= far
                            && best_ray.is_none_or(|(_, bs, _, _)| s < bs)
                        {
                            let p_hit = add(q, scale(ray_dir, s));
                            best_ray = Some((cand.tri, s, bary, p_hit));
                        }
                    };
                    for ix in c_lo[0]..=c_hi[0] {
                        for iy in c_lo[1]..=c_hi[1] {
                            for iz in c_lo[2]..=c_hi[2] {
                                for &idx in grid.get(&[ix, iy, iz]).map(Vec::as_slice).unwrap_or_default() {
                                    check_ray(idx);
                                }
                            }
                        }
                    }
                    for &idx in &large_cands {
                        check_ray(idx);
                    }

                    // Fallback for tiny boundary faceting misses on non-analytic curved cuts.
                    let chosen = match best_ray {
                        Some(hit) => Some(hit),
                        None => {
                            let f_lo = cell_of([q[0] - far, q[1] - far, q[2] - far]);
                            let f_hi = cell_of([q[0] + far, q[1] + far, q[2] + far]);
                            cur_stamp = cur_stamp.wrapping_add(1);
                            let mut best_fb: Option<(usize, f64, [f64; 3], [f64; 3])> = None;
                            let mut check_fb = |idx: usize| {
                                let Some(st) = stamp.get_mut(idx) else { return };
                                if *st == cur_stamp {
                                    return;
                                }
                                *st = cur_stamp;
                                let Some(cand) = cands.get(idx) else { return };
                                if dot(cand.normal, n_q).abs() < FACING_COS_MIN {
                                    return;
                                }
                                let [ta, tb, tc] = cand.corners;
                                let p_c = point_triangle_closest(q, ta, tb, tc);
                                let v = sub(p_c, q);
                                let d = vec3_norm(v);
                                if !(d > self.eps && d <= far) {
                                    return;
                                }
                                let d_along = dot(v, ray_dir);
                                if d_along < FACING_COS_MIN * d {
                                    return;
                                }
                                let d_perp = vec3_norm(sub(v, scale(ray_dir, d_along)));
                                if d_perp > lateral_tol {
                                    return;
                                }
                                if best_fb.is_none_or(|(_, bd, _, _)| d < bd)
                                    && let Some(bary) = triangle_barycentric_3d(p_c, ta, tb, tc)
                                {
                                    best_fb = Some((cand.tri, d, bary, p_c));
                                }
                            };
                            for ix in f_lo[0]..=f_hi[0] {
                                for iy in f_lo[1]..=f_hi[1] {
                                    for iz in f_lo[2]..=f_hi[2] {
                                        for &idx in grid.get(&[ix, iy, iz]).map(Vec::as_slice).unwrap_or_default() {
                                            check_fb(idx);
                                        }
                                    }
                                }
                            }
                            for &idx in &large_cands {
                                check_fb(idx);
                            }
                            best_fb
                        }
                    };
                    if let Some((tri_idx, d_hit, bary, p_hit)) = chosen {
                        hits.push(CurvedHit { tri: tri_idx, dist: d_hit, bary, q, p_hit, weight: w_q, outward: n_q });
                    }
                }
            }
        }

        // 4. Keep hits within `FACING_SPREAD * d_min` and accumulate into per-triangle `FaceTri`s.
        let d_min = hits.iter().map(|h| h.dist).fold(f64::INFINITY, f64::min);
        if !d_min.is_finite() || d_min > reach {
            return None;
        }
        let max_d = (FACING_SPREAD * d_min).min(far) + self.eps;
        let mut tri_map: BTreeMap<usize, FaceTri> = BTreeMap::new();
        let mut corner_nodes: BTreeSet<u32> = BTreeSet::new();
        for h in hits {
            if h.dist > max_d {
                continue;
            }
            let r_q = sub(h.q, h.p_hit);
            let ft = tri_map.entry(h.tri).or_insert_with(|| FaceTri::zero(h.tri));
            for j in 0..3 {
                let wj = h.bary[j] * h.weight;
                let aj = scale(h.outward, wj);
                ft.corner_areas[j] += wj;
                ft.corner_area_vecs[j] = add(ft.corner_area_vecs[j], aj);
                ft.corner_weighted_offsets[j] = add(ft.corner_weighted_offsets[j], scale(r_q, wj));
                ft.corner_pressure_moments[j] = add(ft.corner_pressure_moments[j], cross(r_q, scale(aj, -1.0)));
            }
            if let Some(&t) = self.mesh.tris.get(h.tri) {
                for &node in &t {
                    corner_nodes.insert(node);
                }
            }
        }
        let face_tris: Vec<FaceTri> = tri_map.into_values().filter(|ft| ft.corner_areas[0] + ft.corner_areas[1] + ft.corner_areas[2] > 0.0).collect();
        if face_tris.is_empty() {
            return None;
        }

        // 5. Supported nodes on a curved opposite skin: test every shell vertex near the CAD face
        //    bounding box (not only quadrature-hit corners, so seam/edge strips on refined faceted
        //    shells are never missed) by shooting its through-wall normal ray (exact analytic
        //    surface normal when present, otherwise smooth CAD-interpolated corner normal) and
        //    keeping only vertices whose ray hits the CAD face footprint within Euclidean `eps`.
        let cad_normals: Vec<Option<[f64; 3]>> = tri_av.iter().map(|&av| unit_vec(av)).collect();
        let cad_boxes: Vec<([f64; 3], [f64; 3])> = tris
            .iter()
            .map(|t| {
                let mut b_lo = [f64::INFINITY; 3];
                let mut b_hi = [f64::NEG_INFINITY; 3];
                for p in t {
                    for axis in 0..3 {
                        b_lo[axis] = b_lo[axis].min(p[axis]);
                        b_hi[axis] = b_hi[axis].max(p[axis]);
                    }
                }
                (b_lo, b_hi)
            })
            .collect();
        let mut cand_node_normals: BTreeMap<u32, Vec<[f64; 3]>> = BTreeMap::new();
        for cand in &cands {
            let Some(&t) = self.mesh.tris.get(cand.tri) else { continue };
            let t_norms = self.mesh.tri_normals.get(cand.tri).copied().unwrap_or([cand.normal; 3]);
            for (j, &node) in t.iter().enumerate() {
                let p = self.mesh.point(node);
                if (0..3).any(|ax| p[ax] < lo[ax] - max_d - self.eps || p[ax] > hi[ax] + max_d + self.eps) {
                    continue;
                }
                let n_c = unit_vec(t_norms[j]).unwrap_or(cand.normal);
                let list = cand_node_normals.entry(node).or_default();
                if !list.iter().any(|&existing| dot(existing, n_c) > 0.9999) {
                    list.push(n_c);
                }
            }
        }
        let bdry_dirs = if analytic.is_none() { self.mesh.boundary_edge_dirs() } else { BTreeMap::new() };
        let mut strict_nodes: Vec<u32> = Vec::new();
        for (&i, node_norms) in &cand_node_normals {
            let p = self.mesh.point(i);
            let mut hit_normal: Option<[f64; 3]> = None;
            let mut best_s = f64::INFINITY;
            for &n_smooth in node_norms {
                let ray_axis = analytic.and_then(|s| analytic_unit_normal(s, p, n_smooth)).or(Some(n_smooth));
                let Some(axis) = ray_axis else { continue };
                for dir in [axis, scale(axis, -1.0)] {
                    let p_end = add(p, scale(dir, max_d));
                    let r_lo = [p[0].min(p_end[0]) - self.eps, p[1].min(p_end[1]) - self.eps, p[2].min(p_end[2]) - self.eps];
                    let r_hi = [p[0].max(p_end[0]) + self.eps, p[1].max(p_end[1]) + self.eps, p[2].max(p_end[2]) + self.eps];
                    for ((&[qa, qb, qc], &n_opt), &(b_lo, b_hi)) in tris.iter().zip(&cad_normals).zip(&cad_boxes) {
                        if (0..3).any(|ax| r_hi[ax] < b_lo[ax] || r_lo[ax] > b_hi[ax]) {
                            continue;
                        }
                        let Some(n_q) = n_opt else { continue };
                        if dot(n_q, n_smooth).abs() < FACING_COS_MIN {
                            continue;
                        }
                        if let Some((s, _)) = ray_triangle_intersect(p, dir, qa, qb, qc, self.eps)
                            && s > self.eps
                            && s <= max_d
                            && s < best_s
                        {
                            let q_hit = add(p, scale(dir, s));
                            if dot(sub(q_hit, p), n_q) > 0.0 {
                                best_s = s;
                                hit_normal = Some(n_q);
                            }
                        }
                    }
                }
            }
            if hit_normal.is_none()
                && analytic.is_none()
                && let Some(edge_dirs) = bdry_dirs.get(&i)
            {
                let mut best_bdry: Option<(f64, [f64; 3], [f64; 3])> = None;
                for ((&[qa, qb, qc], &n_opt), &(b_lo, b_hi)) in tris.iter().zip(&cad_normals).zip(&cad_boxes) {
                    if (0..3).any(|ax| p[ax] + max_d < b_lo[ax] || p[ax] - max_d > b_hi[ax]) {
                        continue;
                    }
                    let Some(n_q) = n_opt else { continue };
                    if !node_norms.iter().any(|&n_s| dot(n_q, n_s).abs() >= FACING_COS_MIN) {
                        continue;
                    }
                    let q_c = point_triangle_closest(p, qa, qb, qc);
                    let v = sub(q_c, p);
                    let d_c = vec3_norm(v);
                    if d_c > self.eps && d_c <= max_d && dot(v, n_q) >= FACING_COS_MIN * d_c && best_bdry.is_none_or(|(bd, _, _)| d_c < bd) {
                        best_bdry = Some((d_c, q_c, n_q));
                    }
                }
                if let Some((_, q_c, n_q)) = best_bdry
                    && edge_dirs.iter().all(|&e_in| dot(sub(q_c, p), e_in) >= -4.0 * self.eps)
                {
                    hit_normal = Some(n_q);
                }
            }
            if hit_normal.is_some() {
                strict_nodes.push(i);
            }
        }

        let nodes = if strict_nodes.is_empty() { corner_nodes.into_iter().collect() } else { strict_nodes };
        Some(FaceNodes { nodes, tris: face_tris, edges: Vec::new() })
    }

    /// Match a thin side/end CAD face meeting the shell along boundary edges, clipping the CAD
    /// face triangles onto each shell edge's wall-thickness strip to recover the actual partial
    /// area, local outward chord normal, and effective through-thickness transfer offset.
    fn locate_side_edges(
        &self,
        tris: &[[[f64; 3]; 3]],
        tri_av: &[[f64; 3]],
        planar: Option<([f64; 3], [f64; 3])>,
        on_nodes: &BTreeMap<u32, [f64; 3]>,
        face_normal: [f64; 3],
    ) -> FaceNodes {
        let raw_edges: Vec<(u32, u32)> =
            self.mesh.edges().into_iter().filter(|e| on_nodes.contains_key(&e[0]) && on_nodes.contains_key(&e[1])).map(|e| (e[0], e[1])).collect();
        let eccentricity = -self.offset * self.thickness;
        let mut face_edges: Vec<FaceEdge> = Vec::with_capacity(raw_edges.len());
        let mut buf_a: Vec<[f64; 2]> = Vec::with_capacity(8);
        let mut buf_b: Vec<[f64; 2]> = Vec::with_capacity(8);
        let mut ds: Vec<f64> = Vec::with_capacity(tris.len());
        let tri_normals: Vec<Option<[f64; 3]>> = tri_av.iter().map(|&av| unit_vec(av)).collect();

        for (a, b) in raw_edges {
            let p_a = self.mesh.point(a);
            let p_b = self.mesh.point(b);
            let e_vec = sub(p_b, p_a);
            let len = vec3_norm(e_vec);
            if !(len > self.eps && len.is_finite()) {
                continue;
            }
            let e_hat = scale(e_vec, 1.0 / len);
            let m_ab = scale(add(p_a, p_b), 0.5);
            let n_shell = self.shell_normals.edges.get(&edge_key(a, b)).copied().unwrap_or([0.0; 3]);

            // Require the edge midpoint to lie on the CAD face too, rejecting interior shell
            // diagonals that happen to connect two vertices on a curved rim or across a notch.
            ds.clear();
            ds.extend(tris.iter().map(|[qa, qb, qc]| point_triangle_distance(m_ab, *qa, *qb, *qc)));
            let d_mid = ds.iter().copied().fold(f64::INFINITY, f64::min);
            if d_mid > self.eps {
                continue;
            }

            // Outward unit normal of the side/end face along edge `(a, b)`, strictly orthogonal to
            // the edge chord `e_hat` so curved rims conserve projected force without vertex bias.
            let n_face_local = if let Some((_, n_plane)) = planar {
                n_plane
            } else {
                let local_av = ds.iter().zip(tri_av).filter(|(di, _)| **di <= d_mid + self.eps).fold([0.0; 3], |acc, (_, v)| add(acc, *v));
                let fallback_av = add(on_nodes.get(&a).copied().unwrap_or(face_normal), on_nodes.get(&b).copied().unwrap_or(face_normal));
                let raw = unit_vec(local_av).or_else(|| unit_vec(fallback_av)).unwrap_or(face_normal);
                let perp = sub(raw, scale(e_hat, dot(raw, e_hat)));
                unit_vec(perp).unwrap_or(raw)
            };
            let Some(n_face_unit) = unit_vec(n_face_local) else { continue };
            let u_ax = unit_vec(sub(e_hat, scale(n_face_unit, dot(e_hat, n_face_unit)))).unwrap_or(e_hat);
            let Some(v_raw) = unit_vec(cross(n_face_unit, u_ax)) else { continue };
            let v_ax = if dot(v_raw, n_shell) < 0.0 { scale(v_raw, -1.0) } else { v_raw };
            let has_shell_n = n_shell != [0.0; 3];
            let cos_vs = dot(v_ax, n_shell).abs();
            // Reject coplanar extensions outside the shell surface (not a through-thickness edge).
            if has_shell_n && cos_vs <= 1e-3 {
                continue;
            }
            let u_len = dot(e_vec, u_ax).abs();
            if !(u_len > self.eps && u_len.is_finite()) {
                continue;
            }
            let v_reach = self.thickness / cos_vs.max(0.25);
            let plane_tol = (0.25 * len).max(0.5 * self.thickness) + self.eps;
            let proj2 = |p: [f64; 3]| {
                let d = sub(p, p_a);
                [dot(d, u_ax), dot(d, v_ax)]
            };

            let mut strip_area = 0.0;
            let mut mom_u = 0.0;
            let mut mom_v = 0.0;
            let mut v_min_obs = f64::INFINITY;
            let mut v_max_obs = f64::NEG_INFINITY;
            for (&[qa, qb, qc], &n_opt) in tris.iter().zip(&tri_normals) {
                if planar.is_none() {
                    let Some(n_q) = n_opt else { continue };
                    if dot(n_q, n_face_unit) < FACING_COS_MIN {
                        continue;
                    }
                    let c_q = scale(add(add(qa, qb), qc), 1.0 / 3.0);
                    if dot(sub(c_q, m_ab), n_face_unit).abs() > plane_tol {
                        continue;
                    }
                }
                let mut q2 = [proj2(qa), proj2(qb), proj2(qc)];
                let s2 = cross2(sub2(q2[1], q2[0]), sub2(q2[2], q2[0]));
                if s2.abs() <= 0.0 || !s2.is_finite() {
                    continue;
                }
                if s2 < 0.0 {
                    q2.swap(1, 2);
                }
                buf_a.clear();
                buf_a.extend_from_slice(&q2);
                clip_half_plane(&buf_a, [0.0, -v_reach], [u_len, -v_reach], &mut buf_b);
                clip_half_plane(&buf_b, [u_len, -v_reach], [u_len, v_reach], &mut buf_a);
                clip_half_plane(&buf_a, [u_len, v_reach], [0.0, v_reach], &mut buf_b);
                clip_half_plane(&buf_b, [0.0, v_reach], [0.0, -v_reach], &mut buf_a);
                if let Some((a_clip, c_clip)) = polygon_area_centroid(&buf_a) {
                    strip_area += a_clip;
                    mom_u += a_clip * c_clip[0];
                    mom_v += a_clip * c_clip[1];
                    for &pt in &buf_a {
                        v_min_obs = v_min_obs.min(pt[1]);
                        v_max_obs = v_max_obs.max(pt[1]);
                    }
                }
            }
            if !(strip_area > OVERLAP_AREA_FRAC * u_len * self.thickness && strip_area.is_finite()) {
                continue;
            }
            let u_c = (mom_u / strip_area).clamp(0.0, u_len);
            let frac_b = (u_c / u_len).clamp(0.0, 1.0);
            let w_a = strip_area * (1.0 - frac_b);
            let w_b = strip_area * frac_b;
            let v_c = mom_v / strip_area;
            let r_cad = scale(v_ax, v_c);
            let offset_vec = if has_shell_n {
                let s_c = dot(r_cad, n_shell);
                let s_min = v_min_obs * cos_vs;
                let s_max = v_max_obs * cos_vs;
                // Identify which side of the reference surface the CAD wall occupies so a full-height
                // end face always lands on the shell mid-surface (`eccentricity = −offset · t`),
                // while a partial-height end face preserves its true eccentricity relative to the
                // wall's mid-surface.
                let s_cad_mid = if s_max <= self.eps && s_min < -self.eps {
                    -0.5 * self.thickness
                } else if s_min >= -self.eps && s_max > self.eps {
                    0.5 * self.thickness
                } else {
                    0.0
                };
                let s_eff = eccentricity + (s_c - s_cad_mid);
                let r_perp = sub(r_cad, scale(n_shell, s_c));
                add(r_perp, scale(n_shell, s_eff))
            } else {
                r_cad
            };
            face_edges.push(FaceEdge { nodes: [a, b], node_areas: [w_a, w_b], outward: n_face_unit, offset: offset_vec });
        }

        let nodes: Vec<u32> = on_nodes.keys().copied().collect();
        FaceNodes { nodes, tris: Vec::new(), edges: face_edges }
    }
}

fn add_nodal(map: &mut BTreeMap<u32, [f64; 3]>, node: u32, v: [f64; 3]) {
    let slot = map.entry(node).or_insert([0.0; 3]);
    *slot = add(*slot, v);
}

/// Consistent nodal forces and statically equivalent transfer moments of a uniform pressure
/// `pressure_pa` on CAD face `on` (positive pushes into the part, against the face's outward
/// normal). Covered shell triangles carry `−p · a_k` (and `p · m_k`) at each corner `k`; clipped
/// thin side/end face edges carry `−p · w · n_out` and transfer moment `offset × F`. Returns
/// `false` (and adds nothing) when the face meets the shell at single nodes only.
fn pressure_forces(
    mesh: &ShellMesh,
    on: &FaceNodes,
    pressure_pa: f64,
    forces: &mut BTreeMap<u32, [f64; 3]>,
    moments: &mut BTreeMap<u32, [f64; 3]>,
    gross_force_n: &mut f64,
) -> bool {
    if !on.tris.is_empty() {
        for ft in &on.tris {
            let Some(&t) = mesh.tris.get(ft.tri) else { continue };
            for (k, &node) in t.iter().enumerate() {
                let f = scale(ft.corner_area_vecs[k], -pressure_pa);
                add_nodal(forces, node, f);
                *gross_force_n += vec3_norm(f);
                let m = scale(ft.corner_pressure_moments[k], pressure_pa);
                if m.iter().any(|c| *c != 0.0) {
                    add_nodal(moments, node, m);
                }
            }
        }
    } else if !on.edges.is_empty() {
        for fe in &on.edges {
            for (node, w) in fe.nodes.into_iter().zip(fe.node_areas) {
                let f = scale(fe.outward, -pressure_pa * w);
                add_nodal(forces, node, f);
                *gross_force_n += vec3_norm(f);
                let m = cross(fe.offset, f);
                if m.iter().any(|c| *c != 0.0) {
                    add_nodal(moments, node, m);
                }
            }
        }
    } else {
        return false;
    }
    true
}

// ---------------------------------------------------------------- the study

/// Name of the shell element set, material and section.
const SHELL_SET: &str = "SHELL_ELEMS";
const SHELL_SECTION: &str = "SHELL_SEC";

/// The area vector, scalar area and area centroid of CAD face `f`'s triangles.
fn face_plane(g: &WireGeometry, f: u32) -> ([f64; 3], f64, [f64; 3]) {
    let (mut av, mut area, mut moment) = ([0.0; 3], 0.0, [0.0; 3]);
    for (t, _) in g.triangles.iter().zip(&g.tri_face).filter(|(_, tf)| **tf == f) {
        let [Some(a), Some(b), Some(c)] = t.map(|v| g.positions_m.get(v as usize).copied()) else {
            continue;
        };
        let v = area_vector(a, b, c);
        let s = vec3_norm(v);
        av = add(av, v);
        area += s;
        moment = add(moment, scale(add(add(a, b), c), s / 3.0));
    }
    let centroid = if area > 0.0 { scale(moment, 1.0 / area) } else { [0.0; 3] };
    (av, area, centroid)
}

/// A warning when two picked planar faces face each other at most [`OPPOSED_SKIN_REACH`]
/// thicknesses apart and overlap sideways: most likely both skins of one wall, which would make
/// two shells of the full thickness where there is one wall.
fn opposed_skins_warning(g: &WireGeometry, fids: &BTreeSet<u32>, thickness: f64, label: impl Fn(u32) -> String) -> Option<String> {
    /// Faces compared pairwise at most (the check is quadratic).
    const MAX_FACES: usize = 400;
    let planes: Vec<(u32, [f64; 3], f64, [f64; 3])> = fids
        .iter()
        .take(MAX_FACES)
        .filter_map(|&f| {
            let (av, area, c) = face_plane(g, f);
            let len = vec3_norm(av);
            // Planar: the area vector's length is (nearly) the area.
            (area > 0.0 && len >= 0.999 * area).then(|| (f, scale(av, 1.0 / len), area, c))
        })
        .collect();
    for (i, &(fa, na, sa, ca)) in planes.iter().enumerate() {
        for &(fb, nb, sb, cb) in planes.iter().skip(i + 1) {
            if dot(na, nb) > -0.99 {
                continue;
            }
            let d = sub(cb, ca);
            let gap = dot(d, na).abs();
            let lateral = vec3_norm(sub(d, scale(na, dot(d, na))));
            if gap > 0.0 && gap <= OPPOSED_SKIN_REACH * thickness && lateral <= 0.5 * (sa.sqrt() + sb.sqrt()) {
                return Some(format!(
                    "Shell faces {} and {} face each other {:.3} mm apart, about one wall thickness: if they are the two skins of one wall, \
keep only one of them, or the wall counts twice and comes out too stiff",
                    label(fa),
                    label(fb),
                    gap * 1e3
                ));
            }
        }
    }
    None
}

/// A shell model ready to solve, with what the results need.
struct ShellModel {
    mesh: ShellMesh,
    model: Model,
    warnings: Vec<String>,
    mesh_elapsed_ms: u64,
    /// Per-node applied forces from surface/edge loads (gravity is added during equilibrium check).
    nodal_forces: BTreeMap<u32, [f64; 3]>,
    /// Per-node applied moments from offset end-face transfers (gravity moments added separately).
    nodal_moments: BTreeMap<u32, [f64; 3]>,
    /// Sum of nodal force magnitudes from applied surface/edge loads prior to cancellation.
    gross_load_force_n: f64,
}

fn build_model(job: &WireJob, sh: &WireShellSection, progress: ProgressSink<'_>) -> Result<ShellModel, WorkerError> {
    let asm = Assembly::new(job);
    let mut warnings = Vec::new();
    let step: (&str, Procedure) = match job.analysis {
        WireAnalysisType::Modal { modes, min_hz, max_hz } => {
            modal::validate_modal_job(job, &asm, modes, min_hz, max_hz)?;
            if !job.loads.is_empty() {
                warnings.push(modal::LOADS_IGNORED_WARNING.to_string());
            }
            (MODAL_STEP, Procedure::Frequency { modes, min_hz, max_hz })
        }
        _ => {
            validate_common(job, &asm)?;
            (STATIC_STEP, Procedure::Static {})
        }
    };
    let is_modal = matches!(job.analysis, WireAnalysisType::Modal { .. });
    for c in &job.constraints {
        if !matches!(c, WireConstraint::Fixed { .. } | WireConstraint::Displacement { .. } | WireConstraint::Symmetry { .. }) {
            return Err(WorkerError::invalid_hint(
                Some(c.name()),
                "a shell study holds faces with fixed, prescribed-displacement or symmetry supports only",
                "Use a fixed or displacement support, or mesh the part as a solid.",
            ));
        }
    }
    if !is_modal {
        for l in &job.loads {
            if !matches!(l, WireLoad::ForceOnFaces { .. } | WireLoad::Pressure { .. } | WireLoad::Gravity { .. }) {
                return Err(WorkerError::invalid_hint(
                    Some(l.name()),
                    "a shell study takes forces, pressures and gravity only",
                    "Apply the load as a force or pressure on faces, or mesh the part as a solid.",
                ));
            }
        }
    }
    if !job.mesh.local_sizes.is_empty() {
        warnings.push("Local mesh sizes do not act in a shell study and are ignored".into());
    }
    if job.export_volume_vtu {
        warnings.push("A shell study has no volume mesh, so no volume VTK file is written".into());
    }
    let g = &job.geometry;

    // The shell faces (never empty: `validate_shell` refuses that).
    let refs: Vec<fx_sim_wire::WireFaceRef> = sh.face_names.iter().map(|n| fx_sim_wire::WireFaceRef { body: 0, face: n.clone() }).collect();
    let fids: BTreeSet<u32> = asm.resolve(OWNER, &refs)?.into_iter().collect();
    if !g.faces.is_empty() && fids.len() >= g.faces.len() {
        return Err(WorkerError::invalid_hint(Some(OWNER), CLOSED_SHELL_FACES, PICK_ONE_SKIN_HINT));
    }
    warnings.extend(opposed_skins_warning(g, &fids, sh.thickness_m, |f| asm.face_label(f)));

    progress(WireStage::Meshing, "Building the shell mesh", 0.15);
    let mesh_start = Instant::now();
    let selected = g.triangles.iter().zip(&g.tri_face).filter(|(_, f)| fids.contains(f)).flat_map(|(t, _)| t.iter());
    let diag = bbox_diagonal(selected.filter_map(|&v| g.positions_m.get(v as usize).copied()));
    let eps = (1e-6 * diag).max(1e-12);
    let weld = if g.weld_distance_m.is_finite() && g.weld_distance_m > 0.0 { g.weld_distance_m.max(eps) } else { eps };
    let size = job.mesh.target_size_m.unwrap_or(DEFAULT_SIZE_FRACTION * diag).max(4.0 * weld);
    let mesh = ShellMesh::build(g, &fids, size, weld, job.mesh.max_tets)?;
    if mesh.is_closed() {
        return Err(WorkerError::invalid_hint(Some(OWNER), CLOSED_SHELL_FACES, PICK_ONE_SKIN_HINT));
    }
    let mesh_elapsed_ms = mesh_start.elapsed().as_millis() as u64;

    progress(WireStage::Assembling, "Building the shell model", 0.45);
    let mut model = Model::default();
    for (i, &p) in mesh.points.iter().enumerate() {
        model.set_node(label(i)?, p)?;
    }
    for (k, t) in mesh.tris.iter().enumerate() {
        model.set_element(label(k)?, ElementKind::Tri3, t.iter().map(|&i| i + 1).collect())?;
    }
    let m = &job.material;
    let mat_name = sanitize_fc_name("MAT", &m.name);
    model.add_material(
        &mat_name,
        Material { elastic: Some(Elastic::Isotropic { young: m.young_pa, poisson: m.poisson }), density: m.density_kg_m3, ..Material::default() },
    )?;
    let elements: Vec<u32> = (0..mesh.tris.len()).map(label).collect::<Result<_, _>>()?;
    model.add_set(SHELL_SET, Set { elements, ..Set::default() })?;
    model.add_section(
        SHELL_SECTION,
        Section {
            set: SHELL_SET.into(),
            material: mat_name,
            kind: SectionKind::Shell { thickness: sh.thickness_m, offset: sh.offset, points: SHELL_POINTS },
            formulation: Formulation::default(),
            reference_point: None,
        },
    )?;
    model.add_step(Step::new(step.0, step.1), None)?;

    let shell_normals = mesh.edge_and_node_normals();
    let locator = FaceLocator { g, mesh: &mesh, thickness: sh.thickness_m, offset: sh.offset, shell_normals: &shell_normals, eps: eps.max(weld) };
    let mut located: BTreeMap<u32, FaceNodes> = BTreeMap::new();
    let mut nodes_of = |owner: &str, refs: &[fx_sim_wire::WireFaceRef]| -> Result<Vec<(u32, FaceNodes)>, WorkerError> {
        let mut out = Vec::new();
        for fid in asm.resolve(owner, refs)? {
            let on = match located.get(&fid) {
                Some(on) => on.clone(),
                None => {
                    let on = locator.locate(owner, fid, &asm.face_label(fid))?;
                    located.insert(fid, on.clone());
                    on
                }
            };
            out.push((fid, on));
        }
        Ok(out)
    };

    // Supports.
    for (idx, c) in job.constraints.iter().enumerate() {
        let name = c.name();
        let faces = nodes_of(name, &c.resolved_face_refs())?;
        let nodes: BTreeSet<u32> = faces.iter().flat_map(|(_, on)| on.nodes.iter().map(|&i| i + 1)).collect();
        let set_name = format!("BC_SET_{idx}");
        let bc_name = format!("BC_{idx}_{}", sanitize_fc_name("C", name));
        let bc_name = &bc_name[..bc_name.len().min(64)];
        let target = Target::Set(set_name.clone());
        let bc = match c {
            // A fixed face clamps the shell: translations and rotations.
            WireConstraint::Fixed { .. } => BoundaryCondition::Displacement { target, values: [Some(0.0); 6] },
            WireConstraint::Displacement { values_m, .. } => {
                BoundaryCondition::Displacement { target, values: [values_m[0], values_m[1], values_m[2], None, None, None] }
            }
            WireConstraint::Symmetry { normal, .. } => {
                let fids: Vec<u32> = faces.iter().map(|(f, _)| *f).collect();
                let n = crate::supports::symmetry_normal(g, name, &fids, *normal)?;
                let plane = fieldcraft_model::Symmetry::from_normal(n)
                    .ok_or_else(|| WorkerError::invalid(Some(name), "the symmetry plane normal must be finite and not zero"))?;
                BoundaryCondition::Symmetry { target, plane }
            }
            _ => return Err(WorkerError::invalid(Some(name), "this support does not act on a shell")),
        };
        model.add_set(&set_name, Set { nodes: nodes.into_iter().collect(), ..Set::default() })?;
        model.add_boundary_condition(bc_name, bc)?;
        model.set_boundary_condition_active(step.0, bc_name, true)?;
    }

    // Loads, as consistent nodal forces and offset transfer moments (a modal study has none).
    let mut nodal_forces: BTreeMap<u32, [f64; 3]> = BTreeMap::new();
    let mut nodal_moments: BTreeMap<u32, [f64; 3]> = BTreeMap::new();
    let mut gross_load_force_n = 0.0;
    if !is_modal {
        // FieldCraft's shell section puts the mid-surface at `e = −offset · t` along the element
        // normal from the reference-surface nodes (`ShellSection::new`). Each face's `FaceTri` and
        // `FaceEdge` records its physical area and transfer offset from the reference surface so
        // opposite-skin forces, mixed skin/edge groups and partial-height ends all preserve both
        // resultant forces and statically equivalent moments.
        let eccentricity = -sh.offset * sh.thickness_m;
        for (idx, l) in job.loads.iter().enumerate() {
            let name = l.name();
            match l {
                WireLoad::Gravity { acceleration_m_s2, .. } => {
                    let load_name = format!("LD_{idx}_{}", sanitize_fc_name("L", name));
                    let load_name = &load_name[..load_name.len().min(64)];
                    model.add_load(load_name, Load::Gravity { acceleration: *acceleration_m_s2, set: None })?;
                    model.set_load_active(step.0, load_name, true)?;
                }
                WireLoad::ForceOnFaces { force_n, .. } => {
                    let faces = nodes_of(name, &l.resolved_face_refs())?;
                    // Distribute one total force across every face in the group by its physical
                    // CAD area (skin overlap area + clipped edge-strip area), preserving each
                    // face's own through-thickness transfer moment.
                    let areas: Vec<f64> = faces.iter().map(|(_, on)| on.total_area()).collect();
                    let has_area = areas.iter().any(|&a| a > 0.0);
                    if has_area {
                        if let Some((&(fid, _), _)) = faces.iter().zip(&areas).find(|(_, a)| **a <= 0.0) {
                            return Err(WorkerError::invalid_hint(
                                Some(name),
                                format!(
                                    "cannot distribute one force across area faces and face '{}' which meets the shell at single nodes only",
                                    asm.face_label(fid)
                                ),
                                "Split point-contact faces into a separate force load.",
                            ));
                        }
                        let total_area: f64 = areas.iter().sum();
                        if !(total_area > 0.0 && total_area.is_finite()) {
                            return Err(WorkerError::invalid(Some(name), "the loaded faces have no finite area on the shell"));
                        }
                        let traction = scale(*force_n, 1.0 / total_area);
                        for (_, on) in &faces {
                            if !on.tris.is_empty() {
                                for ft in &on.tris {
                                    let Some(&t) = mesh.tris.get(ft.tri) else { continue };
                                    for (k, &node) in t.iter().enumerate() {
                                        let f = scale(traction, ft.corner_areas[k]);
                                        add_nodal(&mut nodal_forces, node, f);
                                        gross_load_force_n += vec3_norm(f);
                                        let m = cross(ft.corner_weighted_offsets[k], traction);
                                        if m.iter().any(|c| *c != 0.0) {
                                            add_nodal(&mut nodal_moments, node, m);
                                        }
                                    }
                                }
                            } else if !on.edges.is_empty() {
                                for fe in &on.edges {
                                    for (node, w) in fe.nodes.into_iter().zip(fe.node_areas) {
                                        let f = scale(traction, w);
                                        add_nodal(&mut nodal_forces, node, f);
                                        gross_load_force_n += vec3_norm(f);
                                        let m = cross(fe.offset, f);
                                        if m.iter().any(|c| *c != 0.0) {
                                            add_nodal(&mut nodal_moments, node, m);
                                        }
                                    }
                                }
                            }
                        }
                    } else {
                        let seen: BTreeSet<u32> = faces.iter().flat_map(|(_, on)| on.nodes.iter().copied()).collect();
                        let count = seen.len().max(1) as f64;
                        let f = scale(*force_n, 1.0 / count);
                        for i in seen {
                            add_nodal(&mut nodal_forces, i, f);
                            gross_load_force_n += vec3_norm(f);
                            if eccentricity != 0.0
                                && let Some(&n_shell) = shell_normals.nodes.get(i as usize)
                            {
                                let m = cross(scale(n_shell, eccentricity), f);
                                if m.iter().any(|c| *c != 0.0) {
                                    add_nodal(&mut nodal_moments, i, m);
                                }
                            }
                        }
                    }
                }
                WireLoad::Pressure { pressure_pa, .. } => {
                    for (_, on) in nodes_of(name, &l.resolved_face_refs())? {
                        if !pressure_forces(&mesh, &on, *pressure_pa, &mut nodal_forces, &mut nodal_moments, &mut gross_load_force_n) {
                            return Err(WorkerError::invalid_hint(
                                Some(name),
                                "the pressure's face meets the shell at single nodes only, so it has no area to act on",
                                "Apply the pressure on a face of the shell surface or on an edge face of the wall.",
                            ));
                        }
                    }
                }
                _ => return Err(WorkerError::invalid(Some(name), "this load does not act on a shell")),
            }
        }
        let loaded_nodes: BTreeSet<u32> = nodal_forces.keys().chain(nodal_moments.keys()).copied().collect();
        for i in loaded_nodes {
            let f = nodal_forces.get(&i).copied().unwrap_or([0.0; 3]);
            let m = nodal_moments.get(&i).copied().unwrap_or([0.0; 3]);
            let has_f = f.iter().any(|c| *c != 0.0);
            let has_m = m.iter().any(|c| *c != 0.0);
            if !has_f && !has_m {
                continue;
            }
            let set_name = format!("SHELL_LOAD_SET_{i}");
            model.add_set(&set_name, Set { nodes: vec![label(i as usize)?], ..Set::default() })?;
            if has_f {
                let load_name = format!("SHELL_LOAD_{i}");
                model.add_load(&load_name, Load::Force { target: Target::Set(set_name.clone()), vector: f, distribution: Distribution::Total })?;
                model.set_load_active(step.0, &load_name, true)?;
            }
            if has_m {
                let moment_name = format!("SHELL_MOMENT_{i}");
                model.add_load(&moment_name, Load::Moment { target: Target::Set(set_name), vector: m, distribution: Distribution::Total })?;
                model.set_load_active(step.0, &moment_name, true)?;
            }
        }
    }
    Ok(ShellModel { mesh, model, warnings, mesh_elapsed_ms, nodal_forces, nodal_moments, gross_load_force_n })
}

/// The 1-based FieldCraft label of 0-based index `i`.
fn label(i: usize) -> Result<u32, WorkerError> {
    u32::try_from(i + 1).map_err(|_| WorkerError::invalid(Some(OWNER), "the shell has too many nodes or elements"))
}

/// Solve a shell study (static or modal).
pub fn solve_shell_job(job: &WireJob, progress: ProgressSink<'_>) -> Result<SolveOutput, WorkerError> {
    progress(WireStage::Validating, "Checking the shell study", 0.05);
    let sh = validate_shell(job)?;
    let built = build_model(job, sh, progress)?;
    match job.analysis {
        WireAnalysisType::Modal { .. } => solve_modal(job, built, progress),
        _ => solve_static_shell(job, sh, built, progress),
    }
}

/// The summary fields every shell study shares.
fn base_summary(
    job: &WireJob,
    sh: &WireShellSection,
    mesh: &ShellMesh,
    stats: &fieldcraft_solver::Stats,
    warnings: Vec<String>,
    mesh_elapsed_ms: u64,
    solve_elapsed_ms: u64,
) -> WireResultSummary {
    WireResultSummary {
        protocol_version: PROTOCOL_VERSION,
        job_id: job.job_id.clone(),
        study_id: job.study_id.clone(),
        node_count: mesh.points.len(),
        element_count: mesh.tris.len(),
        dof_count: stats.dofs,
        equation_count: stats.equations,
        factor_entries: stats.factor_entries,
        mesh_volume_m3: mesh.total_area() * sh.thickness_m,
        cad_volume_error_rel: None,
        min_scaled_jacobian: mesh.min_quality(),
        straightened_edges: 0,
        unsnapped_vertices: 0,
        max_displacement_m: 0.0,
        max_von_mises_pa: 0.0,
        min_safety_factor: None,
        applied_force_n: [0.0; 3],
        reaction_force_n: [0.0; 3],
        equilibrium_error_rel: 0.0,
        strain_energy_j: 0.0,
        mesh_elapsed_ms,
        solve_elapsed_ms,
        warnings,
        notes: Vec::new(),
        surface_field_file: Some("surface_field.bin".into()),
        surface_max_von_mises_pa: 0.0,
        stress_is_nodal_averaged: false,
        worker_fingerprint: worker_info().cache_fingerprint(),
        mesh_quality: None,
        stress_jump: None,
        volume_vtu_file: None,
        modal: None,
        buckling: None,
        body_summaries: Vec::new(),
        thermal: None,
        nonlinear: None,
        transient_thermal: None,
        harmonic: None,
        fatigue: None,
        volume_field_file: None,
        topology: None,
        drop_test: None,
        psd: None,
        cfd: None,
        equilibrium_force_residual_n: None,
        equilibrium_force_scale_n: None,
        moment_equilibrium_error_rel: None,
        moment_equilibrium_residual_n_m: None,
    }
}

/// The shell mesh as a surface field with `frames`.
fn surface_field(job: &WireJob, mesh: &ShellMesh, frames: Vec<SurfaceFrame>) -> WireSurfaceField {
    WireSurfaceField {
        positions_m: mesh.points.iter().map(|p| p.map(|c| c as f32)).collect(),
        tri_indices: mesh.tris.clone(),
        tri_face: mesh.tri_face.clone(),
        face_names: job.geometry.faces.iter().map(|f| f.persistent_name.clone()).collect(),
        element_edges: mesh.edges(),
        frames,
    }
}

/// Per shell node and per element corner: the larger von Mises stress of the bottom and top
/// skins, and the extreme principal stresses of both skins.
struct SkinStress {
    /// Per node: the largest skin von Mises stress over the elements around it.
    node_vm: Vec<f64>,
    node_p_max: Vec<f64>,
    node_p_min: Vec<f64>,
    /// Per element corner (3 per triangle): that element's own skin envelope.
    corner_vm: Vec<f64>,
    /// Per node: the top and bottom skin stress tensors of every element around it.
    states: crate::fatigue::NodalStates,
}

fn skin_stress(mesh: &ShellMesh, res: &fieldcraft_solver::StaticResult) -> SkinStress {
    let n = mesh.points.len();
    let mut node_vm = vec![0.0f64; n];
    let mut node_p_max = vec![f64::NEG_INFINITY; n];
    let mut node_p_min = vec![f64::INFINITY; n];
    let mut corner_vm = vec![0.0f64; mesh.tris.len() * 3];
    let mut skins: Vec<Vec<[f64; 6]>> = vec![Vec::new(); n];
    for shell in &res.shells {
        let Some(e) = (shell.label as usize).checked_sub(1) else { continue };
        let Some(t) = mesh.tris.get(e) else { continue };
        for (k, &node) in t.iter().enumerate() {
            let (Some(top), Some(bottom)) = (shell.stress.top.get(k), shell.stress.bottom.get(k)) else { continue };
            let vm = fieldcraft_fem::von_mises(top).max(fieldcraft_fem::von_mises(bottom));
            let [t1, _, t3] = fieldcraft_fem::principal(top);
            let [b1, _, b3] = fieldcraft_fem::principal(bottom);
            if let Some(slot) = corner_vm.get_mut(e * 3 + k) {
                *slot = vm;
            }
            let i = node as usize;
            if let Some(v) = node_vm.get_mut(i) {
                *v = v.max(vm);
            }
            if let Some(v) = skins.get_mut(i) {
                v.extend([*top, *bottom]);
            }
            if let Some(v) = node_p_max.get_mut(i) {
                *v = v.max(t1.max(b1));
            }
            if let Some(v) = node_p_min.get_mut(i) {
                *v = v.min(t3.min(b3));
            }
        }
    }
    let finite_or_zero = |v: Vec<f64>| v.into_iter().map(|x| if x.is_finite() { x } else { 0.0 }).collect();
    let mut states = crate::fatigue::NodalStates::default();
    skins.into_iter().for_each(|s| states.push(s));
    SkinStress { node_vm, node_p_max: finite_or_zero(node_p_max), node_p_min: finite_or_zero(node_p_min), corner_vm, states }
}

/// The shell's strain energy `U = ½ Σₑ uₑᵀ Kₑ uₑ` (J) from each element's stiffness and its
/// nodes' displacements `u` and rotations `rot` (0-based shell nodes). Summed element by element
/// it counts every load alike, gravity and other body loads included, not only the nodal forces
/// the worker applied.
fn strain_energy(mesh: &ShellMesh, job: &WireJob, sh: &WireShellSection, u: &[[f64; 3]], rot: &[[f64; 3]]) -> Result<f64, WorkerError> {
    let elastic = Elastic::Isotropic { young: job.material.young_pa, poisson: job.material.poisson };
    let section = fieldcraft_fem::shell::ShellSection::new(sh.thickness_m, sh.offset, &elastic)
        .map_err(|e| WorkerError::Internal(format!("the shell section for the strain energy: {e}")))?;
    let mut energy = 0.0;
    for (k, &t) in mesh.tris.iter().enumerate() {
        let element = |e| fieldcraft_solver::Error::element(u32::try_from(k + 1).unwrap_or(u32::MAX), e);
        let kmat = fieldcraft_fem::shell::Shell::new(ElementKind::Tri3, &mesh.corners(t), section).and_then(|s| s.stiffness()).map_err(element)?;
        let ue: Vec<f64> = t
            .iter()
            .flat_map(|&i| {
                let d = u.get(i as usize).copied().unwrap_or_default();
                let r = rot.get(i as usize).copied().unwrap_or_default();
                [d[0], d[1], d[2], r[0], r[1], r[2]]
            })
            .collect();
        energy += 0.5 * kmat.mul_vec(&ue).iter().zip(&ue).map(|(f, x)| f * x).sum::<f64>();
    }
    Ok(if energy.is_finite() { energy } else { 0.0 })
}

/// Force and moment equilibrium diagnostics for a solved static shell study.
struct ShellEquilibrium {
    force_error_rel: f64,
    force_residual_n: f64,
    force_scale_n: f64,
    moment_error_rel: f64,
    moment_residual_n_m: f64,
}

/// Compute gross-scale force equilibrium and full 3D moment equilibrium about the mesh centroid,
/// including nodal transfer moments, gravity body forces/moments and support reaction moments.
#[allow(clippy::too_many_arguments)]
fn shell_equilibrium(
    mesh: &ShellMesh,
    job: &WireJob,
    sh: &WireShellSection,
    nodal_forces: &BTreeMap<u32, [f64; 3]>,
    nodal_moments: &BTreeMap<u32, [f64; 3]>,
    gross_load_force_n: f64,
    res: &fieldcraft_solver::StaticResult,
    index: &BTreeMap<u32, usize>,
) -> Result<ShellEquilibrium, WorkerError> {
    let n = mesh.points.len();
    let mut f_app: Vec<[f64; 3]> = vec![[0.0; 3]; n];
    let mut m_app: Vec<[f64; 3]> = vec![[0.0; 3]; n];
    for (&i, &f) in nodal_forces {
        if let Some(slot) = f_app.get_mut(i as usize) {
            *slot = add(*slot, f);
        }
    }
    for (&i, &m) in nodal_moments {
        if let Some(slot) = m_app.get_mut(i as usize) {
            *slot = add(*slot, m);
        }
    }
    let mut gross_app_f = gross_load_force_n;

    // Add consistent gravity forces and moments (which include offset eccentricity moments).
    let mut total_gravity_b = [0.0; 3];
    let mut has_gravity = false;
    if let Some(rho) = job.material.density_kg_m3 {
        for l in &job.loads {
            if let WireLoad::Gravity { acceleration_m_s2, .. } = l {
                total_gravity_b = add(total_gravity_b, scale(*acceleration_m_s2, rho));
                has_gravity = true;
            }
        }
    }
    if has_gravity && total_gravity_b.iter().any(|c| *c != 0.0) {
        let elastic = Elastic::Isotropic { young: job.material.young_pa, poisson: job.material.poisson };
        let section = fieldcraft_fem::shell::ShellSection::new(sh.thickness_m, sh.offset, &elastic)
            .map_err(|e| WorkerError::Internal(format!("the shell section for the equilibrium check: {e}")))?;
        for (k, &t) in mesh.tris.iter().enumerate() {
            let element = |e| fieldcraft_solver::Error::element(u32::try_from(k + 1).unwrap_or(u32::MAX), e);
            let bf = fieldcraft_fem::shell::Shell::new(ElementKind::Tri3, &mesh.corners(t), section)
                .and_then(|s| s.body_force(total_gravity_b))
                .map_err(element)?;
            for (local, &node) in t.iter().enumerate() {
                let base = 6 * local;
                let fi = [bf.get(base).copied().unwrap_or(0.0), bf.get(base + 1).copied().unwrap_or(0.0), bf.get(base + 2).copied().unwrap_or(0.0)];
                let mi =
                    [bf.get(base + 3).copied().unwrap_or(0.0), bf.get(base + 4).copied().unwrap_or(0.0), bf.get(base + 5).copied().unwrap_or(0.0)];
                gross_app_f += vec3_norm(fi);
                if let Some(slot) = f_app.get_mut(node as usize) {
                    *slot = add(*slot, fi);
                }
                if let Some(slot) = m_app.get_mut(node as usize) {
                    *slot = add(*slot, mi);
                }
            }
        }
    }

    let at = |i: usize| u32::try_from(i + 1).ok().and_then(|l| index.get(&l)).copied();
    let r_f: Vec<[f64; 3]> = (0..n).map(|i| at(i).and_then(|k| res.reaction.get(k)).copied().unwrap_or_default()).collect();
    let r_m: Vec<[f64; 3]> = (0..n).map(|i| at(i).and_then(|k| res.reaction_moment.get(k)).copied().unwrap_or_default()).collect();

    let applied = res.applied_total;
    let reaction = res.reaction_total;
    let force_residual_n = vec3_norm(add(applied, reaction));
    let gross_rxn_f: f64 = r_f.iter().map(|v| vec3_norm(*v)).sum();
    let raw_force_scale = gross_app_f.max(gross_rxn_f).max(vec3_norm(applied)).max(vec3_norm(reaction));

    let centroid = if n > 0 { scale(mesh.points.iter().fold([0.0; 3], |acc, p| add(acc, *p)), 1.0 / n as f64) } else { [0.0; 3] };
    let char_len = bbox_diagonal(mesh.points.iter().copied());

    let mut m_app_total = [0.0; 3];
    let mut m_rxn_total = [0.0; 3];
    let mut gross_app_m = 0.0;
    let mut gross_rxn_m = 0.0;
    for i in 0..n {
        let p = mesh.points.get(i).copied().unwrap_or_default();
        let d = sub(p, centroid);
        let fi = f_app.get(i).copied().unwrap_or_default();
        let mi = m_app.get(i).copied().unwrap_or_default();
        let rfi = r_f.get(i).copied().unwrap_or_default();
        let rmi = r_m.get(i).copied().unwrap_or_default();
        let m_af = cross(d, fi);
        let m_rf = cross(d, rfi);
        m_app_total = add(m_app_total, add(m_af, mi));
        m_rxn_total = add(m_rxn_total, add(m_rf, rmi));
        gross_app_m += vec3_norm(m_af) + vec3_norm(mi);
        gross_rxn_m += vec3_norm(m_rf) + vec3_norm(rmi);
    }
    let moment_residual_n_m = vec3_norm(add(m_app_total, m_rxn_total));
    let raw_moment_scale = gross_app_m.max(gross_rxn_m).max(vec3_norm(m_app_total)).max(vec3_norm(m_rxn_total));

    let force_scale_n = raw_force_scale.max(if char_len > 0.0 { raw_moment_scale / char_len } else { 0.0 });
    let moment_scale_n_m = raw_moment_scale.max(raw_force_scale * char_len);
    let force_error_rel = if force_scale_n > 0.0 { force_residual_n / force_scale_n } else { 0.0 };
    let moment_error_rel = if moment_scale_n_m > 0.0 { moment_residual_n_m / moment_scale_n_m } else { 0.0 };
    Ok(ShellEquilibrium { force_error_rel, force_residual_n, force_scale_n, moment_error_rel, moment_residual_n_m })
}

fn solve_static_shell(job: &WireJob, sh: &WireShellSection, built: ShellModel, progress: ProgressSink<'_>) -> Result<SolveOutput, WorkerError> {
    let ShellModel { mesh, model, mut warnings, mesh_elapsed_ms, nodal_forces, nodal_moments, gross_load_force_n } = built;
    progress(WireStage::Solving, "Solving the shell", 0.55);
    let solve_start = Instant::now();
    let (limits, threads) = solver_limits(job);
    let res = fieldcraft_parallel::with_threads(threads, || solve_static(&model, Some(STATIC_STEP), &limits))?;
    let solve_elapsed_ms = solve_start.elapsed().as_millis() as u64;
    warnings.extend(res.warnings.iter().cloned());

    progress(WireStage::RecoveringStress, "Recovering skin stresses", 0.85);
    let index = label_index(&res.nodes);
    let n = mesh.points.len();
    let at = |i: usize| u32::try_from(i + 1).ok().and_then(|l| index.get(&l)).copied();
    let u: Vec<[f64; 3]> = (0..n).map(|i| at(i).and_then(|k| res.displacement.get(k)).copied().unwrap_or_default()).collect();
    let skins = skin_stress(&mesh, &res);
    let change = crate::shape_change(&mesh.points, |i| u.get(i).copied(), 0..n);
    warnings.extend(crate::large_shape_change_warning(change, None, "Model it as a solid in a Nonlinear Static study with large deformation on."));

    let max_displacement_m = u.iter().map(|d| vec3_norm(*d)).filter(|v| v.is_finite()).fold(0.0, f64::max);
    let max_von_mises_pa = skins.node_vm.iter().copied().filter(|v| v.is_finite()).fold(0.0, f64::max);
    let applied = res.applied_total;
    let reaction = res.reaction_total;
    let eq = shell_equilibrium(&mesh, job, sh, &nodal_forces, &nodal_moments, gross_load_force_n, &res, &index)?;
    let rot: Vec<[f64; 3]> = (0..n).map(|i| at(i).and_then(|k| res.rotation.get(k)).copied().unwrap_or_default()).collect();
    let strain_energy_j = strain_energy(&mesh, job, sh, &u, &rot)?;

    let as_f32 = |v: &[f64]| v.iter().map(|x| *x as f32).collect::<Vec<f32>>();
    let displacements_m: Vec<[f32; 3]> = u.iter().map(|d| d.map(|c| c as f32)).collect();
    let comp = |c: usize| u.iter().map(|d| d[c] as f32).collect::<Vec<f32>>();
    let disp_mag: Vec<f32> = u.iter().map(|d| vec3_norm(*d) as f32).collect();
    let mut frame = SurfaceFrame {
        label: "Static".into(),
        displacements_m,
        max_displacement_m: max_displacement_m as f32,
        fields: vec![
            scalar_field("von_mises_avg", "Pa", FieldLocation::Node, as_f32(&skins.node_vm)),
            scalar_field("von_mises_unavg", "Pa", FieldLocation::TriangleCorner, as_f32(&skins.corner_vm)),
            scalar_field("principal_max", "Pa", FieldLocation::Node, as_f32(&skins.node_p_max)),
            scalar_field("principal_min", "Pa", FieldLocation::Node, as_f32(&skins.node_p_min)),
            scalar_field("disp_mag", "m", FieldLocation::Node, disp_mag),
            scalar_field("disp_x", "m", FieldLocation::Node, comp(0)),
            scalar_field("disp_y", "m", FieldLocation::Node, comp(1)),
            scalar_field("disp_z", "m", FieldLocation::Node, comp(2)),
        ],
        value: None,
        sample_index: None,
    };
    let mut summary = base_summary(job, sh, &mesh, &res.stats, warnings, mesh_elapsed_ms, solve_elapsed_ms);
    summary.max_displacement_m = max_displacement_m;
    summary.max_von_mises_pa = max_von_mises_pa;
    summary.surface_max_von_mises_pa = max_von_mises_pa;
    summary.min_safety_factor = crate::body_safety_factor(job.material.yield_pa, max_von_mises_pa);
    summary.applied_force_n = applied;
    summary.reaction_force_n = reaction;
    summary.equilibrium_error_rel = eq.force_error_rel;
    summary.equilibrium_force_residual_n = Some(eq.force_residual_n);
    summary.equilibrium_force_scale_n = Some(eq.force_scale_n);
    summary.moment_equilibrium_error_rel = Some(eq.moment_error_rel);
    summary.moment_equilibrium_residual_n_m = Some(eq.moment_residual_n_m);
    summary.strain_energy_j = strain_energy_j;
    let field = crate::fatigue::StressField { states: skins.states, points: &mesh.points, elements: &[], element_stress: &[] };
    if let Some(arrays) = crate::fatigue::evaluate_mesh(job, &mut summary, &field)? {
        arrays.add_to_frame(&mut frame, 0..n)?;
    }
    let surface_field = surface_field(job, &mesh, vec![frame]);
    Ok(SolveOutput { summary, surface_field, volume_vtu: None, volume_field: None })
}

fn solve_modal(job: &WireJob, built: ShellModel, progress: ProgressSink<'_>) -> Result<SolveOutput, WorkerError> {
    let sh = validate_shell(job)?;
    let ShellModel { mesh, model, mut warnings, mesh_elapsed_ms, .. } = built;
    progress(WireStage::Solving, "Extracting the shell's natural frequencies", 0.55);
    let solve_start = Instant::now();
    let (limits, threads) = solver_limits(job);
    let freq = fieldcraft_parallel::with_threads(threads, || solve_frequency(&model, Some(MODAL_STEP), &FrequencyOptions::default(), &limits))?;
    let solve_elapsed_ms = solve_start.elapsed().as_millis() as u64;
    warnings.extend(freq.warnings.iter().cloned());
    if freq.modes.is_empty() {
        warnings.push("No natural frequencies were found in the requested range".into());
    }

    progress(WireStage::RecoveringStress, "Normalizing mode shapes", 0.85);
    let index = label_index(&freq.nodes);
    let n = mesh.points.len();
    let mut frames = Vec::with_capacity(freq.modes.len());
    for (k, mode) in freq.modes.iter().enumerate() {
        let shape: Vec<[f64; 3]> = (0..n)
            .map(|i| u32::try_from(i + 1).ok().and_then(|l| index.get(&l)).and_then(|&j| mode.shape.get(j)).copied().unwrap_or_default())
            .collect();
        let peak = shape.iter().map(|d| vec3_norm(*d)).filter(|v| v.is_finite()).fold(0.0, f64::max);
        let scale = if peak > 0.0 { 1.0 / peak } else { 1.0 };
        let mut frame = modal::mode_frame(modal::mode_label(k, mode), &shape, scale, peak > 0.0);
        frame.value = Some(mode.frequency).filter(|v| v.is_finite());
        frame.sample_index = u32::try_from(k).ok();
        frames.push(frame);
    }
    let mut summary = base_summary(job, sh, &mesh, &freq.stats, warnings, mesh_elapsed_ms, solve_elapsed_ms);
    summary.max_displacement_m = if frames.iter().any(|f| f.max_displacement_m > 0.0) { 1.0 } else { 0.0 };
    summary.modal = Some(modal::modal_summary(&freq));
    let surface_field = surface_field(job, &mesh, frames);
    Ok(SolveOutput { summary, surface_field, volume_vtu: None, volume_field: None })
}

// ---------------------------------------------------------------- analytical oracle

/// Plate length, width and thickness (m) of the shell cantilever oracle: `100 × 20 × 1 mm`.
pub const PLATE: (f64, f64, f64) = (0.1, 0.02, 0.001);
/// Tip force (N) of the shell cantilever oracle.
pub const TIP_FORCE_N: f64 = 1.0;
/// Element size (m) of the shell cantilever oracle.
const PLATE_MESH_M: f64 = 0.0025;

/// The `100 × 20 × 1 mm` steel plate (`E = 200 GPa`, `ν = 0`) as a shell of its top face
/// `Z_MAX`, clamped along its thin end face `X_MIN` and loaded by `1 N` in `+z` on its other end
/// face `X_MAX`.
pub fn cantilever_shell_job() -> WireJob {
    let (l, b, t) = PLATE;
    let mut job = crate::oracles::job(
        "oracle-shell-cantilever",
        crate::build_box_geometry_mm(l * 1e3, b * 1e3, t * 1e3),
        crate::oracles::mesh(PLATE_MESH_M),
        vec![crate::oracles::fixed("Clamp", &["X_MIN"])],
        vec![WireLoad::ForceOnFaces {
            name: "Tip".into(),
            face_refs: Vec::new(),
            face_names: vec!["X_MAX".into()],
            force_n: [0.0, 0.0, TIP_FORCE_N],
        }],
    );
    job.material = crate::steel_no_poisson();
    job.shell = Some(WireShellSection { face_names: vec!["Z_MAX".into()], thickness_m: t, offset: 0.0 });
    job
}

/// Euler–Bernoulli tip deflection `F L³ / (3 E I)` with `I = b t³ / 12` (m).
pub fn cantilever_tip_deflection() -> f64 {
    let (l, b, t) = PLATE;
    TIP_FORCE_N * l.powi(3) / (3.0 * 200e9 * b * t.powi(3) / 12.0)
}

/// Root bending stress `6 F L / (b t²)` (Pa).
pub fn cantilever_root_stress() -> f64 {
    let (l, b, t) = PLATE;
    6.0 * TIP_FORCE_N * l / (b * t * t)
}

/// Gate 12 shell oracle: the plate's tip deflection (3 %) and peak skin stress (5 %).
pub fn shell_cantilever_oracle() -> crate::oracles::OracleResult<Vec<crate::oracles::Check>> {
    use crate::oracles::Check;
    let job = cantilever_shell_job();
    let out = crate::SimBackend::solve(&crate::FieldCraftBackend, &job, &mut crate::no_progress())?;
    let tip = tip_mean(&out.surface_field, "disp_z")?;
    Ok(vec![
        Check::new("shell tip deflection δ = FL³/3EI (m)", tip, cantilever_tip_deflection(), 0.03),
        Check::new("shell peak skin stress σ = 6FL/bt² (Pa)", out.summary.max_von_mises_pa, cantilever_root_stress(), 0.05),
        Check::new("shell applied force (N)", out.summary.applied_force_n[2], TIP_FORCE_N, 1e-9),
        Check::at_most("shell equilibrium error", out.summary.equilibrium_error_rel, 1e-6),
    ])
}

/// Side (m), thickness (m), Poisson's ratio and pressure (Pa) of the clamped square plate oracle:
/// a `100 × 100 × 1 mm` steel plate under `1 kPa`.
pub const CLAMPED_PLATE: (f64, f64, f64, f64) = (0.1, 0.001, 0.3, 1000.0);
/// Element size (m) of the clamped plate oracle.
const CLAMPED_PLATE_MESH_M: f64 = 0.005;
/// Centre deflection coefficient `α` of a clamped square Kirchhoff plate under a uniform
/// pressure, `w = α q a⁴ / D` (S. Timoshenko, S. Woinowsky-Krieger, *Theory of Plates and
/// Shells*, 2nd ed., 1959, §44 and Table 35: 0.00126; B. G. Galerkin's and T. H. Evans's series
/// give 0.001265).
pub const CLAMPED_SQUARE_PLATE_ALPHA: f64 = 0.001_265;

/// The `100 × 100 × 1 mm` steel plate (`E = 200 GPa`, `ν = 0.3`) as a shell of its top face
/// `Z_MAX`, clamped on its four thin side faces and pressed by `1 kPa` on `Z_MAX`: a plate in
/// two-way bending, so Poisson coupling and the plate rigidity `D = E t³ / 12 (1 − ν²)` both act.
pub fn clamped_plate_job() -> WireJob {
    let (a, t, nu, q) = CLAMPED_PLATE;
    let mut job = crate::oracles::job(
        "oracle-shell-clamped-plate",
        crate::build_box_geometry_mm(a * 1e3, a * 1e3, t * 1e3),
        crate::oracles::mesh(CLAMPED_PLATE_MESH_M),
        vec![crate::oracles::fixed("Clamp", &["X_MIN", "X_MAX", "Y_MIN", "Y_MAX"])],
        vec![WireLoad::Pressure { name: "Pressure".into(), face_refs: Vec::new(), face_names: vec!["Z_MAX".into()], pressure_pa: q }],
    );
    job.material = crate::steel_no_poisson();
    job.material.poisson = nu;
    job.shell = Some(WireShellSection { face_names: vec!["Z_MAX".into()], thickness_m: t, offset: 0.0 });
    job
}

/// Kirchhoff centre deflection `α q a⁴ / D` of the clamped plate oracle (m). With `a / t = 100`
/// the Mindlin shear correction is of order `(t / a)² ≈ 1e-4`, far below the tolerance.
pub fn clamped_plate_centre_deflection() -> f64 {
    let (a, t, nu, q) = CLAMPED_PLATE;
    let d = 200e9 * t.powi(3) / (12.0 * (1.0 - nu * nu));
    CLAMPED_SQUARE_PLATE_ALPHA * q * a.powi(4) / d
}

/// Gate 12 shell plate oracle: the clamped square plate's centre deflection against Kirchhoff
/// plate theory (3 %), and the load it carries.
pub fn shell_clamped_plate_oracle() -> crate::oracles::OracleResult<Vec<crate::oracles::Check>> {
    use crate::oracles::Check;
    let out = crate::SimBackend::solve(&crate::FieldCraftBackend, &clamped_plate_job(), &mut crate::no_progress())?;
    let (a, _, _, q) = CLAMPED_PLATE;
    let centre = -nearest_value(&out.surface_field, "disp_z", [0.5 * a, 0.5 * a])?;
    Ok(vec![
        Check::new("plate centre deflection w = α q a⁴ / D (m)", centre, clamped_plate_centre_deflection(), 0.03),
        Check::new("plate applied force q a² (N)", -out.summary.applied_force_n[2], q * a * a, 1e-9),
        Check::at_most("plate equilibrium error", out.summary.equilibrium_error_rel, 1e-6),
    ])
}

/// Node field `name` at the shell node nearest `(x, y)`.
fn nearest_value(field: &WireSurfaceField, name: &str, at: [f64; 2]) -> crate::oracles::OracleResult<f64> {
    let f = field.field(0, name).ok_or_else(|| format!("no {name} field"))?;
    let d2 = |p: &[f32; 3]| (f64::from(p[0]) - at[0]).powi(2) + (f64::from(p[1]) - at[1]).powi(2);
    let k = (0..field.positions_m.len().min(f.values.len()))
        .min_by(|&i, &j| d2(&field.positions_m[i]).total_cmp(&d2(&field.positions_m[j])))
        .ok_or("the shell has no nodes")?;
    Ok(f64::from(f.values[k]))
}

/// Mean of node field `name` over the shell nodes at `x = L` (the loaded tip).
fn tip_mean(field: &WireSurfaceField, name: &str) -> crate::oracles::OracleResult<f64> {
    let f = field.field(0, name).ok_or_else(|| format!("no {name} field"))?;
    let (l, _, _) = PLATE;
    let at_tip: Vec<f64> =
        field.positions_m.iter().zip(&f.values).filter(|(p, _)| (f64::from(p[0]) - l).abs() < 1e-7).map(|(_, v)| f64::from(*v)).collect();
    if at_tip.is_empty() {
        return Err("no shell node at the tip".into());
    }
    Ok(at_tip.iter().sum::<f64>() / at_tip.len() as f64)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;
    use crate::{FieldCraftBackend, SimBackend, no_progress};

    fn solve(job: &WireJob) -> Result<SolveOutput, WorkerError> {
        FieldCraftBackend.solve(job, &mut no_progress())
    }

    #[test]
    fn point_triangle_distance_regions() {
        let (a, b, c) = ([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]);
        let d = |p: [f64; 3]| point_triangle_distance(p, a, b, c);
        assert!((d([0.2, 0.2, 0.5]) - 0.5).abs() < 1e-12, "face");
        assert!((d([-1.0, -1.0, 0.0]) - 2f64.sqrt()).abs() < 1e-12, "vertex a");
        assert!((d([2.0, 0.0, 0.0]) - 1.0).abs() < 1e-12, "vertex b");
        assert!((d([0.0, 2.0, 0.0]) - 1.0).abs() < 1e-12, "vertex c");
        assert!((d([0.5, -1.0, 0.0]) - 1.0).abs() < 1e-12, "edge ab");
        assert!((d([-1.0, 0.5, 0.0]) - 1.0).abs() < 1e-12, "edge ca");
        assert!((d([1.0, 1.0, 0.0]) - 0.5f64.sqrt()).abs() < 1e-12, "edge bc");
        // Degenerate: a line.
        assert!((point_triangle_distance([0.5, 1.0, 0.0], a, b, b) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn refinement_is_conforming_and_reaches_the_size() {
        let job = cantilever_shell_job();
        let fids: BTreeSet<u32> = [5].into_iter().collect();
        let mesh = ShellMesh::build(&job.geometry, &fids, 0.0025, 1e-9, 1_000_000).expect("mesh");
        // Every edge at most the size; area preserved; winding kept (+z normals).
        for t in &mesh.tris {
            for k in 0..3 {
                assert!(mesh.edge_len(t[k], t[(k + 1) % 3]) <= 0.0025 * (1.0 + 1e-12));
            }
            let [a, b, c] = mesh.corners(*t);
            assert!(area_vector(a, b, c)[2] > 0.0, "winding flipped");
        }
        assert!((mesh.total_area() - 0.1 * 0.02).abs() < 1e-12);
        // Conforming: every interior edge has exactly two triangles, boundary edges one, and the
        // boundary is exactly the rectangle's perimeter.
        let mut count: BTreeMap<(u32, u32), usize> = BTreeMap::new();
        for t in &mesh.tris {
            for k in 0..3 {
                *count.entry(edge_key(t[k], t[(k + 1) % 3])).or_default() += 1;
            }
        }
        assert!(count.values().all(|&c| c == 1 || c == 2));
        let perimeter: f64 = count.iter().filter(|(_, c)| **c == 1).map(|((a, b), _)| mesh.edge_len(*a, *b)).sum();
        assert!((perimeter - 0.24).abs() < 1e-12, "perimeter {perimeter}");
        assert!(mesh.min_quality() > 0.2, "quality {}", mesh.min_quality());
    }

    #[test]
    fn welding_merges_coincident_vertices() {
        let mut g = crate::build_box_geometry_mm(10.0, 10.0, 1.0);
        // Duplicate every vertex of Z_MAX's second triangle with a tiny jitter.
        let base = g.positions_m.len() as u32;
        let t = g.triangles[11];
        for &v in &t {
            let p = g.positions_m[v as usize];
            g.positions_m.push([p[0] + 1e-12, p[1], p[2]]);
        }
        g.triangles[11] = [base, base + 1, base + 2];
        let fids: BTreeSet<u32> = [5].into_iter().collect();
        let mesh = ShellMesh::welded(&g, &fids, 1e-9).expect("welded");
        assert_eq!(mesh.points.len(), 4);
        assert_eq!(mesh.tris.len(), 2);
    }

    /// Gate 12 shell oracle.
    #[test]
    fn gate_12_shell_cantilever_oracle_passes() {
        let checks = shell_cantilever_oracle().expect("shell oracle runs");
        for c in &checks {
            println!("{}", c.line());
        }
        assert!(checks.iter().all(crate::oracles::Check::passes));
    }

    #[test]
    fn side_face_clamp_holds_only_the_edge_nodes() {
        let job = cantilever_shell_job();
        let sh = validate_shell(&job).expect("valid");
        let built = build_model(&job, sh, &mut no_progress()).expect("model");
        let fid = 0; // X_MIN
        let shell_normals = built.mesh.edge_and_node_normals();
        let locator =
            FaceLocator { g: &job.geometry, mesh: &built.mesh, thickness: 0.001, offset: sh.offset, shell_normals: &shell_normals, eps: 1e-9 };
        let on = locator.locate("Clamp", fid, "X_MIN").expect("located");
        assert!(on.nodes.len() >= 2);
        assert!(on.tris.is_empty() && !on.edges.is_empty());
        for &i in &on.nodes {
            assert!(built.mesh.points[i as usize][0].abs() < 1e-12);
        }
        // The skin across the wall (Z_MIN) faces every shell node.
        let on = locator.locate("Under", 4, "Z_MIN").expect("located");
        assert_eq!(on.nodes.len(), built.mesh.points.len());
        assert_eq!(on.tris.len(), built.mesh.tris.len());
    }

    #[test]
    fn pressure_on_the_shell_surface_balances() {
        let mut job = cantilever_shell_job();
        job.loads = vec![WireLoad::Pressure { name: "Push".into(), face_refs: Vec::new(), face_names: vec!["Z_MAX".into()], pressure_pa: 1000.0 }];
        let out = solve(&job).expect("solves");
        // 1 kPa on 100 × 20 mm pushes 2 N into the plate (−z on the +z face).
        assert!((out.summary.applied_force_n[2] + 2.0).abs() < 1e-9, "{:?}", out.summary.applied_force_n);
        assert!(out.summary.equilibrium_error_rel < 1e-6);
        // Uniform load q = p b: tip deflection q L⁴ / (8 E I).
        let (l, b, t) = PLATE;
        let expected = 1000.0 * b * l.powi(4) / (8.0 * 200e9 * b * t.powi(3) / 12.0);
        let tip = tip_mean(&out.surface_field, "disp_z").expect("tip");
        assert!((tip + expected).abs() / expected < 0.03, "tip {tip} vs {expected}");
    }

    /// Pressure from the skin across the wall (`Z_MIN`, outward `−z`) pushes the shell on `Z_MAX`
    /// up: `+p a b`.
    #[test]
    fn pressure_on_the_skin_across_a_flat_wall_pushes_up() {
        let mut job = cantilever_shell_job();
        job.loads = vec![WireLoad::Pressure { name: "Under".into(), face_refs: Vec::new(), face_names: vec!["Z_MIN".into()], pressure_pa: 1000.0 }];
        let out = solve(&job).expect("solves");
        assert!((out.summary.applied_force_n[2] - 2.0).abs() < 1e-9, "{:?}", out.summary.applied_force_n);
        assert!(out.summary.equilibrium_error_rel < 1e-6);
    }

    // ------------------------------------------------------------ curved walls

    /// Radius, height (m) and facets of the test cylinders.
    const TUBE_R: f64 = 0.010;
    const TUBE_H: f64 = 0.030;
    const TUBE_FACETS: usize = 48;
    const TUBE_T: f64 = 0.001;

    /// A cylinder sector about `z` (angles `0..span`, `span = 2π` closes it) of outer radius `r`,
    /// an optional bore of radius `r_in` and height `h`, faceted into `n` segments. Faces: `OUTER`
    /// (radially out), `INNER` (towards the axis, with a bore), `BOTTOM` (`−z`), `TOP` (`+z`)
    /// and, for an open sector, the flat cuts `CUT0` (at angle 0) and `CUT1` (at `span`).
    /// Every triangle is wound to its face's outward side.
    fn sector_geometry(r: f64, r_in: Option<f64>, h: f64, span: f64, n: usize) -> WireGeometry {
        let full = (span - std::f64::consts::TAU).abs() < 1e-12;
        let ring = |rad: f64, z: f64, k: usize| {
            let a = span * k as f64 / n as f64;
            [rad * a.cos(), rad * a.sin(), z]
        };
        let mut g = WireGeometry {
            positions_m: Vec::new(),
            triangles: Vec::new(),
            tri_face: Vec::new(),
            faces: Vec::new(),
            cad_volume_m3: None,
            weld_distance_m: 1e-9,
        };
        // Adds triangle pqr to face f, wound so its normal agrees with `out`.
        let tri = |g: &mut WireGeometry, f: u32, p: [f64; 3], q: [f64; 3], s: [f64; 3], out: [f64; 3]| {
            let (q, s) = if dot(area_vector(p, q, s), out) >= 0.0 { (q, s) } else { (s, q) };
            let base = g.positions_m.len() as u32;
            g.positions_m.extend([p, q, s]);
            g.triangles.push([base, base + 1, base + 2]);
            g.tri_face.push(f);
        };
        let mut names = vec!["OUTER", "BOTTOM", "TOP"];
        if r_in.is_some() {
            names.push("INNER");
        }
        if !full {
            names.extend(["CUT0", "CUT1"]);
        }
        let id = |name: &str| names.iter().position(|x| *x == name).unwrap() as u32;
        let inner = r_in.unwrap_or(0.0);
        for k in 0..n {
            let mid = span * (k as f64 + 0.5) / n as f64;
            let radial = [mid.cos(), mid.sin(), 0.0];
            let (a0, a1, b0, b1) = (ring(r, 0.0, k), ring(r, 0.0, k + 1), ring(r, h, k), ring(r, h, k + 1));
            tri(&mut g, id("OUTER"), a0, a1, b1, radial);
            tri(&mut g, id("OUTER"), a0, b1, b0, radial);
            let (c0, c1, d0, d1) = (ring(inner, 0.0, k), ring(inner, 0.0, k + 1), ring(inner, h, k), ring(inner, h, k + 1));
            if r_in.is_some() {
                let towards = radial.map(|c| -c);
                tri(&mut g, id("INNER"), c0, c1, d1, towards);
                tri(&mut g, id("INNER"), c0, d1, d0, towards);
                tri(&mut g, id("BOTTOM"), a0, a1, c1, [0.0, 0.0, -1.0]);
                tri(&mut g, id("BOTTOM"), a0, c1, c0, [0.0, 0.0, -1.0]);
                tri(&mut g, id("TOP"), b0, b1, d1, [0.0, 0.0, 1.0]);
                tri(&mut g, id("TOP"), b0, d1, d0, [0.0, 0.0, 1.0]);
            } else {
                tri(&mut g, id("BOTTOM"), [0.0; 3], a0, a1, [0.0, 0.0, -1.0]);
                tri(&mut g, id("TOP"), [0.0, 0.0, h], b0, b1, [0.0, 0.0, 1.0]);
            }
        }
        if !full {
            for (name, k, sign) in [("CUT0", 0, -1.0), ("CUT1", n, 1.0)] {
                let a = span * k as f64 / n as f64;
                let out = [-a.sin() * sign, a.cos() * sign, 0.0];
                let (p0, p1, q0, q1) = (ring(inner, 0.0, k), ring(r, 0.0, k), ring(inner, h, k), ring(r, h, k));
                tri(&mut g, id(name), p0, p1, q1, out);
                tri(&mut g, id(name), p0, q1, q0, out);
            }
        }
        g.faces = names
            .iter()
            .map(|n| fx_sim_wire::WireFace { persistent_name: (*n).into(), inferred: false, cad_area_m2: None, analytic: None })
            .collect();
        g
    }

    /// A shell of `OUTER` (1 mm steel), clamped along its top edge and pressed by `p` on `faces`.
    fn tube_shell_job(g: WireGeometry, faces: &[&str], p: f64) -> WireJob {
        let mut job = crate::oracles::job(
            "tube-shell",
            g,
            crate::oracles::mesh(0.0025),
            vec![crate::oracles::fixed("Clamp", &["TOP"])],
            vec![WireLoad::Pressure {
                name: "P".into(),
                face_refs: Vec::new(),
                face_names: faces.iter().map(|f| (*f).into()).collect(),
                pressure_pa: p,
            }],
        );
        job.material = crate::steel_no_poisson();
        job.material.poisson = 0.3;
        job.shell = Some(WireShellSection { face_names: vec!["OUTER".into()], thickness_m: TUBE_T, offset: 0.0 });
        job
    }

    /// Radial displacement and von Mises stress at the shell node nearest mid-height on the `+x`
    /// side.
    fn mid_wall(out: &SolveOutput) -> (f64, f64) {
        let sf = &out.surface_field;
        let target = [TUBE_R, 0.0, 0.5 * TUBE_H];
        let d2 = |p: &[f32; 3]| (0..3).map(|k| (f64::from(p[k]) - target[k]).powi(2)).sum::<f64>();
        let k = (0..sf.positions_m.len()).min_by(|&i, &j| d2(&sf.positions_m[i]).total_cmp(&d2(&sf.positions_m[j]))).unwrap();
        let frame = sf.frame0().unwrap();
        let p = sf.positions_m[k].map(f64::from);
        let u = frame.displacements_m[k].map(f64::from);
        let radial = (u[0] * p[0] + u[1] * p[1]) / (p[0] * p[0] + p[1] * p[1]).sqrt();
        (radial, f64::from(sf.field(0, "von_mises_avg").unwrap().values[k]))
    }

    /// Uniform pressure around a closed tube has no resultant: each facet pushes along its own
    /// area vector and those sum to zero round the tube. (One summed face normal, normalised and
    /// scaled by the whole area, once gave this tube a 1.875 N side push.) Locally it still acts:
    /// far from the clamp the wall carries the hoop stress `p R / t` (von Mises `p R / t` with no
    /// axial stress, the ends being open), up to the facets' own bending.
    #[test]
    fn uniform_pressure_round_a_closed_tube_has_no_resultant() {
        let p = 1000.0;
        let out = solve(&tube_shell_job(sector_geometry(TUBE_R, None, TUBE_H, std::f64::consts::TAU, TUBE_FACETS), &["OUTER"], p)).expect("solves");
        let gross = p * std::f64::consts::TAU * TUBE_R * TUBE_H;
        assert!(vec3_norm(out.summary.applied_force_n) < 1e-12 * gross, "{:?}", out.summary.applied_force_n);
        assert!(vec3_norm(out.summary.reaction_force_n) < 1e-9 * gross, "{:?}", out.summary.reaction_force_n);
        let (radial, vm) = mid_wall(&out);
        let hoop = p * TUBE_R / TUBE_T;
        assert!((vm - hoop).abs() < 0.15 * hoop, "mid-wall von Mises {vm} vs p R / t = {hoop}");
        // Outside pressure squeezes the tube in: u_r = −p R² / (E t).
        let expected = -p * TUBE_R * TUBE_R / (200e9 * TUBE_T);
        assert!((radial - expected).abs() < 0.1 * expected.abs(), "u_r {radial} vs {expected}");
    }

    /// Uniform pressure on half a tube pushes with `p` times its projected area `2 R H`, towards
    /// the axis (`−y`): the facets' area vectors sum exactly to the chord's.
    #[test]
    fn pressure_on_a_half_tube_pushes_its_projected_area() {
        let p = 1000.0;
        let out = solve(&tube_shell_job(sector_geometry(TUBE_R, None, TUBE_H, std::f64::consts::PI, TUBE_FACETS), &["OUTER"], p)).expect("solves");
        let expected = [0.0, -p * 2.0 * TUBE_R * TUBE_H, 0.0];
        let f = out.summary.applied_force_n;
        assert!(vec3_norm(sub(f, expected)) < 1e-9 * expected[1].abs(), "{f:?} vs {expected:?}");
        assert!(out.summary.equilibrium_error_rel < 1e-6, "{}", out.summary.equilibrium_error_rel);
    }

    /// The bore of a tube is the skin across the wall from the `OUTER` shell: each CAD facet of
    /// `INNER` transfers its true inner-radius pressure `p · dA_in` onto the outer shell, so a
    /// full tube has no resultant and swells (`σ_θ = p R_in / t`, `u_r = p R_in R_out / (E t)` on
    /// the `offset = 0` outer shell), a half tube is pushed out with `+p · 2 R_in H`, `INNER` plus
    /// `OUTER` leaves the wall-thickness imbalance `−p · 2 t H`, and adding the two cut end faces
    /// `CUT0`/`CUT1` completes hydrostatic equilibrium (zero net force).
    #[test]
    fn pressure_in_the_bore_pushes_each_facet_outwards() {
        let p = 1000.0;
        let r_in = TUBE_R - TUBE_T;
        let bore = Some(r_in);
        let tube = sector_geometry(TUBE_R, bore, TUBE_H, std::f64::consts::TAU, TUBE_FACETS);
        let out = solve(&tube_shell_job(tube.clone(), &["INNER"], p)).expect("solves");
        assert!(vec3_norm(out.summary.applied_force_n) < 1e-12 * p * r_in * TUBE_H, "{:?}", out.summary.applied_force_n);
        let (radial, vm) = mid_wall(&out);
        let expected = p * r_in * TUBE_R / (200e9 * TUBE_T);
        assert!((radial - expected).abs() < 0.1 * expected, "u_r {radial} vs {expected}");
        assert!(vm > 0.5 * p * r_in / TUBE_T, "{vm}");

        let half = sector_geometry(TUBE_R, bore, TUBE_H, std::f64::consts::PI, TUBE_FACETS);
        let out = solve(&tube_shell_job(half.clone(), &["INNER"], p)).expect("solves");
        let expected = [0.0, p * 2.0 * r_in * TUBE_H, 0.0];
        let f = out.summary.applied_force_n;
        assert!(vec3_norm(sub(f, expected)) < 1e-9 * expected[1], "{f:?} vs {expected:?}");

        let out = solve(&tube_shell_job(half.clone(), &["INNER", "OUTER"], p)).expect("solves");
        let diff_expected = [0.0, -p * 2.0 * TUBE_T * TUBE_H, 0.0];
        let f = out.summary.applied_force_n;
        assert!(vec3_norm(sub(f, diff_expected)) < 1e-9 * diff_expected[1].abs(), "{f:?} vs {diff_expected:?}");

        // Hydrostatic pressure on all four faces around the cross-section balances to zero.
        let out = solve(&tube_shell_job(half, &["INNER", "OUTER", "CUT0", "CUT1"], p)).expect("solves");
        assert!(vec3_norm(out.summary.applied_force_n) < 1e-12 * p * TUBE_R * TUBE_H, "{:?}", out.summary.applied_force_n);
    }

    // ------------------------------------------------------------ repeated faces and energy

    /// A face named twice in one load (by name or by body reference) is refused: it once doubled
    /// a shell pressure. Two loads on the same face still add.
    #[test]
    fn a_face_repeated_in_one_shell_load_is_refused() {
        let base = clamped_plate_job();
        let press = |face_names: Vec<String>, face_refs: Vec<fx_sim_wire::WireFaceRef>| WireLoad::Pressure {
            name: "Twice".into(),
            face_refs,
            face_names,
            pressure_pa: 1000.0,
        };
        let r = |f: &str| fx_sim_wire::WireFaceRef { body: 0, face: f.into() };
        for load in [press(vec!["Z_MAX".into(), "Z_MAX".into()], Vec::new()), press(Vec::new(), vec![r("Z_MAX"), r("Z_MAX")])] {
            let mut job = base.clone();
            job.loads = vec![load];
            let err = solve(&job).err().expect("a repeated face is refused").to_wire();
            assert_eq!(err.code, fx_sim_wire::WireErrorCode::InvalidInput, "{err:?}");
            assert!(err.message.contains("'Z_MAX' is listed more than once"), "{}", err.message);
            assert!(err.hint.as_deref().is_some_and(|h| h.contains("List each face once")), "{err:?}");
        }
        // Two separate 1 kPa loads on Z_MAX push 2 q a².
        let mut job = base.clone();
        let one = press(vec!["Z_MAX".into()], Vec::new());
        job.loads = vec![
            one.clone(),
            WireLoad::Pressure { name: "Again".into(), face_refs: Vec::new(), face_names: vec!["Z_MAX".into()], pressure_pa: 1000.0 },
        ];
        let out = solve(&job).expect("two loads solve");
        let (a, _, _, q) = CLAMPED_PLATE;
        assert!((out.summary.applied_force_n[2] + 2.0 * q * a * a).abs() < 1e-9, "{:?}", out.summary.applied_force_n);
    }

    /// Independent work `½ Σ f·u` of a cantilever plate's self-weight (each triangle's
    /// `ρ t A g` a third to each corner: the consistent load of a flat three-node element with
    /// no offset) and of a `+z` force `F` spread along its tip edge by length.
    fn plate_work(out: &SolveOutput, g: f64, tip_force: f64) -> f64 {
        let sf = &out.surface_field;
        let (l, b, t) = PLATE;
        let u: Vec<[f64; 3]> = sf.frame0().unwrap().displacements_m.iter().map(|d| d.map(f64::from)).collect();
        let at = |i: u32| sf.positions_m[i as usize].map(f64::from);
        let mut work = 0.0;
        for tri in &sf.tri_indices {
            let [p, q, s] = tri.map(at);
            let weight = 7850.0 * t * vec3_norm(area_vector(p, q, s)) * g / 3.0;
            work += tri.iter().map(|&i| -weight * u[i as usize][2]).sum::<f64>();
        }
        for e in &sf.element_edges {
            let (p, q) = (at(e[0]), at(e[1]));
            if (p[0] - l).abs() < 1e-7 && (q[0] - l).abs() < 1e-7 {
                work += tip_force * vec3_norm(sub(p, q)) / b * 0.5 * (u[e[0] as usize][2] + u[e[1] as usize][2]);
            }
        }
        0.5 * work
    }

    /// The plate under its own weight stores energy (it once reported exactly 0 J, gravity not
    /// being a nodal force the worker applied): `U = ½ Σ f·u` over the consistent gravity loads,
    /// and close to the beam's `q² L⁵ / 40 E I` with `q = ρ g b t`. With a tip force on top, `U`
    /// counts both loads' work.
    #[test]
    fn shell_strain_energy_counts_gravity() {
        let g = 9.81;
        let mut job = cantilever_shell_job();
        job.loads = vec![WireLoad::Gravity { name: "Weight".into(), acceleration_m_s2: [0.0, 0.0, -g] }];
        let out = solve(&job).expect("gravity solves");
        let u = out.summary.strain_energy_j;
        let work = plate_work(&out, g, 0.0);
        assert!(u > 0.0 && (u - work).abs() < 1e-5 * work, "U {u} vs ½ f·u {work}");
        let (l, b, t) = PLATE;
        let q = 7850.0 * g * b * t;
        let beam = q * q * l.powi(5) / (40.0 * 200e9 * b * t.powi(3) / 12.0);
        assert!((u - beam).abs() < 0.03 * beam, "U {u} vs beam {beam}");

        let mut job = cantilever_shell_job();
        job.loads.push(WireLoad::Gravity { name: "Weight".into(), acceleration_m_s2: [0.0, 0.0, -g] });
        let out = solve(&job).expect("gravity and tip force solve");
        let u = out.summary.strain_energy_j;
        let work = plate_work(&out, g, TIP_FORCE_N);
        assert!((u - work).abs() < 1e-5 * work, "U {u} vs ½ f·u {work}");
        // The tip force alone: U = F² L³ / 6 E I for the beam.
        let out = solve(&cantilever_shell_job()).expect("tip force solves");
        let alone = out.summary.strain_energy_j;
        assert!((alone - plate_work(&out, 0.0, TIP_FORCE_N)).abs() < 1e-5 * alone);
        let beam = TIP_FORCE_N * TIP_FORCE_N * l.powi(3) / (6.0 * 200e9 * b * t.powi(3) / 12.0);
        assert!((alone - beam).abs() < 0.03 * beam, "U {alone} vs beam {beam}");
    }

    #[test]
    fn shell_modal_matches_the_cantilever_frequency() {
        let mut job = cantilever_shell_job();
        job.analysis = WireAnalysisType::Modal { modes: 1, min_hz: None, max_hz: None };
        let out = solve(&job).expect("modal solves");
        let modal = out.summary.modal.expect("modal summary");
        let (l, b, t) = PLATE;
        let ei = 200e9 * b * t.powi(3) / 12.0;
        let rho_a = 7850.0 * b * t;
        let f1 = 1.875_104_07f64.powi(2) / (2.0 * std::f64::consts::PI * l * l) * (ei / rho_a).sqrt();
        let got = modal.modes.first().expect("a mode").frequency_hz;
        assert!((got - f1).abs() / f1 < 0.03, "f1 {got} vs {f1}");
        assert_eq!(out.surface_field.frames.len(), 1);
        // The frame carries its exact frequency and mode index, not only the rounded label.
        let frame = out.surface_field.frames.first().expect("a frame");
        assert_eq!(frame.value, Some(got));
        assert_eq!(frame.sample_index, Some(0));
    }

    #[test]
    fn fatigue_applies_to_a_static_shell() {
        let mut job = cantilever_shell_job();
        job.fatigue = Some(crate::fatigue::oracle_config(-1.0, fx_sim_wire::WireMeanStressCorrection::Goodman));
        let out = solve(&job).expect("solves");
        let f = out.summary.fatigue.expect("fatigue summary");
        // 30 MPa ≪ S_e = 200 MPa.
        assert!(f.infinite_life);
        assert!(out.surface_field.field(0, fx_sim_wire::FIELD_FATIGUE_SF).is_some());
        // Bending pulls one skin and pushes the other. The pulled one governs whichever way the
        // plate bends, so a cycle from zero needs its mean stress in the life: σ_a = σ_m = 15 MPa.
        for sign in [1.0, -1.0] {
            let mut job = cantilever_shell_job();
            job.fatigue = Some(crate::fatigue::oracle_config(0.0, fx_sim_wire::WireMeanStressCorrection::Goodman));
            for load in &mut job.loads {
                if let WireLoad::ForceOnFaces { force_n, .. } = load {
                    *force_n = force_n.map(|f| sign * f);
                }
            }
            let out = solve(&job).expect("solves");
            let g = out.summary.fatigue.and_then(|f| f.governing).expect("governing point");
            assert!((g.amplitude_pa - 0.5 * out.summary.max_von_mises_pa).abs() < 0.01 * g.amplitude_pa, "{g:?}");
            assert!((g.mean_pa - g.amplitude_pa).abs() < 0.01 * g.amplitude_pa, "the pulled skin: {g:?}");
        }
    }

    /// Gate 12 plate oracle: two-way bending with Poisson coupling against Kirchhoff.
    #[test]
    fn gate_12_clamped_plate_oracle_passes() {
        let checks = shell_clamped_plate_oracle().expect("plate oracle runs");
        for c in &checks {
            println!("{}", c.line());
        }
        assert!(checks.iter().all(crate::oracles::Check::passes));
    }

    /// An empty face list once meant every face: both skins and the edges of the plate became a
    /// closed box of full-thickness shells, about 8 times too stiff in bending
    /// (`2 t³/12 + 2 t (t/2)² = 2 t³/3` against `t³/12`). It is refused, and so is naming every face.
    #[test]
    fn an_empty_or_closed_shell_face_list_is_refused() {
        let mut job = clamped_plate_job();
        job.shell = Some(WireShellSection { face_names: Vec::new(), thickness_m: 0.001, offset: 0.0 });
        let err = solve(&job).err().expect("an empty face list is refused").to_wire();
        assert_eq!(err.code, fx_sim_wire::WireErrorCode::InvalidInput, "{err:?}");
        assert!(err.message.contains("no faces picked"), "{}", err.message);
        assert!(err.hint.as_deref().is_some_and(|h| h.contains("one skin")), "{err:?}");

        let every: Vec<String> = job.geometry.faces.iter().map(|f| f.persistent_name.clone()).collect();
        job.shell = Some(WireShellSection { face_names: every, thickness_m: 0.001, offset: 0.0 });
        let err = solve(&job).err().expect("every face is refused").to_wire();
        assert_eq!(err.code, fx_sim_wire::WireErrorCode::InvalidInput, "{err:?}");
        assert!(err.message.contains("close around a volume"), "{}", err.message);

        // The welded mesh of every face is closed; one skin is open.
        let all: BTreeSet<u32> = (0..6).collect();
        assert!(ShellMesh::build(&job.geometry, &all, 0.01, 1e-9, 1_000_000).expect("mesh").is_closed());
        let skin: BTreeSet<u32> = [5].into_iter().collect();
        assert!(!ShellMesh::build(&job.geometry, &skin, 0.01, 1e-9, 1_000_000).expect("mesh").is_closed());
    }

    #[test]
    fn both_skins_of_one_wall_warn() {
        let job = clamped_plate_job();
        let g = &job.geometry;
        let name = |f: u32| g.faces[f as usize].persistent_name.clone();
        let skins: BTreeSet<u32> = [4, 5].into_iter().collect(); // Z_MIN, Z_MAX: 1 mm apart.
        let w = opposed_skins_warning(g, &skins, 0.001, name).expect("both skins warn");
        assert!(w.contains("Z_MIN") && w.contains("Z_MAX") && w.contains("1.000 mm"), "{w}");
        // A skin and a side face, or two sides 100 mm apart, do not.
        assert_eq!(opposed_skins_warning(g, &[0, 5].into_iter().collect(), 0.001, name), None);
        assert_eq!(opposed_skins_warning(g, &[0, 1].into_iter().collect(), 0.001, name), None);
    }

    #[test]
    fn hostile_shell_studies_are_refused() {
        let base = cantilever_shell_job();
        let with = |f: &dyn Fn(&mut WireJob)| {
            let mut j = base.clone();
            f(&mut j);
            j
        };
        let cases: Vec<(&str, WireJob)> = vec![
            ("zero thickness", with(&|j| j.shell = Some(WireShellSection { face_names: vec![], thickness_m: 0.0, offset: 0.0 }))),
            ("NaN thickness", with(&|j| j.shell = Some(WireShellSection { face_names: vec![], thickness_m: f64::NAN, offset: 0.0 }))),
            ("huge thickness", with(&|j| j.shell = Some(WireShellSection { face_names: vec![], thickness_m: 11.0, offset: 0.0 }))),
            ("offset 0.6", with(&|j| j.shell = Some(WireShellSection { face_names: vec![], thickness_m: 0.001, offset: 0.6 }))),
            ("offset NaN", with(&|j| j.shell = Some(WireShellSection { face_names: vec![], thickness_m: 0.001, offset: f64::NAN }))),
            ("unknown face", with(&|j| j.shell = Some(WireShellSection { face_names: vec!["NOPE".into()], thickness_m: 0.001, offset: 0.0 }))),
            ("buckling", with(&|j| j.analysis = WireAnalysisType::Buckle { modes: 1, shift: None })),
            ("thermal", with(&|j| j.analysis = WireAnalysisType::Thermal)),
            ("frictionless", with(&|j| j.constraints = vec![crate::oracles::frictionless("F", &["X_MIN"])])),
            ("zero size", with(&|j| j.mesh.target_size_m = Some(0.0))),
            ("element cap", with(&|j| j.mesh.max_tets = 10)),
            (
                "remote load",
                with(&|j| {
                    j.loads = vec![WireLoad::RemoteLoad {
                        name: "R".into(),
                        face_refs: Vec::new(),
                        face_names: vec!["X_MAX".into()],
                        point_m: None,
                        force_n: [0.0, 0.0, 1.0],
                        moment_n_m: [0.0; 3],
                    }]
                }),
            ),
        ];
        for (what, job) in cases {
            let err = solve(&job).err().unwrap_or_else(|| panic!("{what} must be refused"));
            assert!(matches!(err, WorkerError::InvalidInput { .. } | WorkerError::UnknownFace { .. }), "{what}: {err:?}");
        }
        // A shell on an assembly body is refused, not ignored.
        let mut job = crate::tied::composite_bar_job();
        if let Some(b) = job.bodies.first_mut() {
            b.shell = Some(WireShellSection { face_names: vec![], thickness_m: 0.001, offset: 0.0 });
        }
        assert!(matches!(solve(&job), Err(WorkerError::InvalidInput { .. })));
    }

    // ------------------------------------------------------------ B8: offset end-face line of action

    /// An axial tension or end pressure on the full end face `X_MAX` of a `100 × 20 × 1 mm` plate
    /// must act through the wall's physical mid-surface regardless of `offset` (`0.0`, `+0.5`,
    /// `−0.5`) or which skin carries the shell (`Z_MAX` or `Z_MIN`), producing uniform `50 MPa`
    /// axial stress, `0.025 mm` axial extension, near-zero transverse bending and identical strain
    /// energy. By contrast, a tangential force applied directly on the offset skin `Z_MAX` itself
    /// intentionally produces eccentric bending.
    #[test]
    fn offset_end_face_loads_preserve_line_of_action() {
        let (l, b, t) = PLATE;
        let e_mod = 200e9;
        let axial_force = 1000.0;
        let expected_stress = axial_force / (b * t); // 50 MPa
        let expected_ext = axial_force * l / (e_mod * b * t); // 0.025 mm
        let expected_energy = 0.5 * axial_force * expected_ext; // 0.0125 J
        let end_pressure = expected_stress; // 50 MPa compressive -> -1000 N

        let base_plate = |shell_face: &str, offset: f64, load: WireLoad| {
            let mut job = crate::oracles::job(
                "offset-axial",
                crate::build_box_geometry_mm(l * 1e3, b * 1e3, t * 1e3),
                crate::oracles::mesh(0.005),
                vec![crate::oracles::fixed("Clamp", &["X_MIN"])],
                vec![load],
            );
            job.material = crate::steel_no_poisson();
            job.shell = Some(WireShellSection { face_names: vec![shell_face.into()], thickness_m: t, offset });
            job
        };

        let max_abs_disp_z = |out: &SolveOutput| -> f64 {
            out.surface_field.field(0, "disp_z").expect("disp_z").values.iter().map(|v| f64::from(*v).abs()).fold(0.0, f64::max)
        };

        // Centered reference solution.
        let centered = solve(&base_plate(
            "Z_MAX",
            0.0,
            WireLoad::ForceOnFaces { name: "Pull".into(), face_refs: Vec::new(), face_names: vec!["X_MAX".into()], force_n: [axial_force, 0.0, 0.0] },
        ))
        .expect("centered tension solves");

        for shell_face in ["Z_MAX", "Z_MIN"] {
            for offset in [0.0, 0.5, -0.5] {
                // 1. Axial tension (1,000 N ForceOnFaces on X_MAX).
                let out = solve(&base_plate(
                    shell_face,
                    offset,
                    WireLoad::ForceOnFaces {
                        name: "Pull".into(),
                        face_refs: Vec::new(),
                        face_names: vec!["X_MAX".into()],
                        force_n: [axial_force, 0.0, 0.0],
                    },
                ))
                .expect("axial tension solves");
                let ext = tip_mean(&out.surface_field, "disp_x").expect("tip disp_x");
                let bend = max_abs_disp_z(&out);
                assert!(
                    (out.summary.max_von_mises_pa - expected_stress).abs() < 1e-6 * expected_stress,
                    "{shell_face} offset={offset}: stress {} vs {expected_stress}",
                    out.summary.max_von_mises_pa
                );
                assert!((ext - expected_ext).abs() < 1e-6 * expected_ext, "{shell_face} offset={offset}: ext {ext} vs {expected_ext}");
                assert!(bend < 1e-6, "{shell_face} offset={offset}: spurious bending {bend}");
                assert!(
                    (out.summary.strain_energy_j - expected_energy).abs() < 1e-6 * expected_energy,
                    "{shell_face} offset={offset}: energy {} vs {expected_energy}",
                    out.summary.strain_energy_j
                );
                assert!(
                    (out.summary.strain_energy_j - centered.summary.strain_energy_j).abs() < 1e-6 * centered.summary.strain_energy_j,
                    "{shell_face} offset={offset}: energy differs from centered control"
                );
                assert!(out.summary.equilibrium_error_rel < 1e-9, "{shell_face} offset={offset}: force eq {}", out.summary.equilibrium_error_rel);
                assert!(
                    out.summary.moment_equilibrium_error_rel.unwrap() < 1e-9,
                    "{shell_face} offset={offset}: moment eq {:?}",
                    out.summary.moment_equilibrium_error_rel
                );

                // 2. End pressure (50 MPa Pressure on X_MAX -> -1,000 N axial compression).
                let out = solve(&base_plate(
                    shell_face,
                    offset,
                    WireLoad::Pressure { name: "EdgeP".into(), face_refs: Vec::new(), face_names: vec!["X_MAX".into()], pressure_pa: end_pressure },
                ))
                .expect("end pressure solves");
                let ext = tip_mean(&out.surface_field, "disp_x").expect("tip disp_x");
                let bend = max_abs_disp_z(&out);
                assert!(
                    (out.summary.applied_force_n[0] + axial_force).abs() < 1e-9,
                    "{shell_face} offset={offset}: applied {:?}",
                    out.summary.applied_force_n
                );
                assert!(
                    (out.summary.max_von_mises_pa - expected_stress).abs() < 1e-6 * expected_stress,
                    "{shell_face} offset={offset}: pressure stress {} vs {expected_stress}",
                    out.summary.max_von_mises_pa
                );
                assert!(
                    (ext + expected_ext).abs() < 1e-6 * expected_ext,
                    "{shell_face} offset={offset}: pressure contraction {ext} vs -{expected_ext}"
                );
                assert!(bend < 1e-6, "{shell_face} offset={offset}: pressure spurious bending {bend}");
                assert!(
                    (out.summary.strain_energy_j - centered.summary.strain_energy_j).abs() < 1e-6 * centered.summary.strain_energy_j,
                    "{shell_face} offset={offset}: pressure energy {} vs {}",
                    out.summary.strain_energy_j,
                    centered.summary.strain_energy_j
                );
                assert!(out.summary.equilibrium_error_rel < 1e-9);
                assert!(out.summary.moment_equilibrium_error_rel.unwrap() < 1e-9);
            }
        }

        // 3. Distinction check: an in-plane pull applied directly to the offset top skin `Z_MAX`
        //    (not the end face `X_MAX`) is an intentionally eccentric surface traction and must
        //    still bend the plate.
        let skin_pull = solve(&base_plate(
            "Z_MAX",
            0.5,
            WireLoad::ForceOnFaces {
                name: "SkinShear".into(),
                face_refs: Vec::new(),
                face_names: vec!["Z_MAX".into()],
                force_n: [axial_force, 0.0, 0.0],
            },
        ))
        .expect("skin pull solves");
        assert!(max_abs_disp_z(&skin_pull) > 1e-3, "eccentric skin traction must bend: {}", max_abs_disp_z(&skin_pull));
        assert!(skin_pull.summary.equilibrium_error_rel < 1e-9);
        assert!(skin_pull.summary.moment_equilibrium_error_rel.unwrap() < 1e-9);
    }

    // ------------------------------------------------------------ B9: L-bracket opposite-skin isolation

    /// Exact L-bracket geometry matching `02-shell-lbracket-facelocator-leak`:
    /// horizontal leg `[0, 50] × [0, 20] × [0, 2] mm` joined to vertical leg
    /// `[0, 2] × [0, 20] × [2, 50] mm` (wall thickness `2 mm`), every face wound outward.
    fn lbracket_geometry() -> WireGeometry {
        let (lx, ly, lz, t) = (0.050, 0.020, 0.050, 0.002);
        let mut g = WireGeometry {
            positions_m: Vec::new(),
            triangles: Vec::new(),
            tri_face: Vec::new(),
            faces: Vec::new(),
            cad_volume_m3: None,
            weld_distance_m: 1e-9,
        };
        let names = ["OUTER_BOTTOM", "OUTER_BACK", "INNER_FLOOR", "INNER_WALL", "TOP", "TIP", "SIDE_Y0", "SIDE_Y1"];
        let id = |name: &str| names.iter().position(|x| *x == name).unwrap() as u32;
        let mut add_quad = |face: &str, p0: [f64; 3], p1: [f64; 3], p2: [f64; 3], p3: [f64; 3], out: [f64; 3]| {
            let fid = id(face);
            for (a, b, c) in [(p0, p1, p2), (p0, p2, p3)] {
                let (b, c) = if dot(area_vector(a, b, c), out) >= 0.0 { (b, c) } else { (c, b) };
                let base = g.positions_m.len() as u32;
                g.positions_m.extend([a, b, c]);
                g.triangles.push([base, base + 1, base + 2]);
                g.tri_face.push(fid);
            }
        };
        add_quad("OUTER_BOTTOM", [0.0, 0.0, 0.0], [lx, 0.0, 0.0], [lx, ly, 0.0], [0.0, ly, 0.0], [0.0, 0.0, -1.0]);
        add_quad("OUTER_BACK", [0.0, 0.0, 0.0], [0.0, ly, 0.0], [0.0, ly, lz], [0.0, 0.0, lz], [-1.0, 0.0, 0.0]);
        add_quad("INNER_FLOOR", [t, 0.0, t], [lx, 0.0, t], [lx, ly, t], [t, ly, t], [0.0, 0.0, 1.0]);
        add_quad("INNER_WALL", [t, 0.0, t], [t, ly, t], [t, ly, lz], [t, 0.0, lz], [1.0, 0.0, 0.0]);
        add_quad("TOP", [0.0, 0.0, lz], [t, 0.0, lz], [t, ly, lz], [0.0, ly, lz], [0.0, 0.0, 1.0]);
        add_quad("TIP", [lx, 0.0, 0.0], [lx, ly, 0.0], [lx, ly, t], [lx, 0.0, t], [1.0, 0.0, 0.0]);
        add_quad("SIDE_Y0", [0.0, 0.0, 0.0], [lx, 0.0, 0.0], [lx, 0.0, t], [0.0, 0.0, t], [0.0, -1.0, 0.0]);
        add_quad("SIDE_Y0", [0.0, 0.0, t], [t, 0.0, t], [t, 0.0, lz], [0.0, 0.0, lz], [0.0, -1.0, 0.0]);
        add_quad("SIDE_Y1", [0.0, ly, 0.0], [lx, ly, 0.0], [lx, ly, t], [0.0, ly, t], [0.0, 1.0, 0.0]);
        add_quad("SIDE_Y1", [0.0, ly, t], [t, ly, t], [t, ly, lz], [0.0, ly, lz], [0.0, 1.0, 0.0]);
        g.faces = names
            .iter()
            .map(|n| fx_sim_wire::WireFace { persistent_name: (*n).into(), inferred: false, cad_area_m2: None, analytic: None })
            .collect();
        g
    }

    /// On an L-bracket with shell on its outer faces (`OUTER_BOTTOM`, `OUTER_BACK`), `1,000 Pa` on
    /// the `48 × 20 mm` inner horizontal floor `INNER_FLOOR` must produce exactly `−0.960 N` in `z`
    /// and zero lateral force (`|F_x| < 1e-9`, `|F_y| < 1e-9`) across coarse and fine meshes, with
    /// zero vertical-wall triangles participating. Fixed supports on `INNER_FLOOR` vs `OUTER_BOTTOM`
    /// stay strictly on the horizontal wall inside their respective footprints.
    #[test]
    fn lbracket_inner_face_pressure_and_supports_stay_on_horizontal_wall() {
        let g = lbracket_geometry();
        let thickness = 0.002;
        let expected_fz = -1000.0 * 0.048 * 0.020; // -0.960 N

        for target_size in [0.008, 0.004, 0.002, 0.001] {
            let mut job = crate::oracles::job(
                "lb-press",
                g.clone(),
                crate::oracles::mesh(target_size),
                vec![crate::oracles::fixed("Top", &["TOP"])],
                vec![WireLoad::Pressure {
                    name: "FloorP".into(),
                    face_refs: Vec::new(),
                    face_names: vec!["INNER_FLOOR".into()],
                    pressure_pa: 1000.0,
                }],
            );
            job.material = crate::steel_no_poisson();
            job.material.poisson = 0.3;
            job.shell = Some(WireShellSection { face_names: vec!["OUTER_BOTTOM".into(), "OUTER_BACK".into()], thickness_m: thickness, offset: 0.5 });
            let out = solve(&job).expect("L-bracket pressure solves");
            let f = out.summary.applied_force_n;
            assert!(f[0].abs() < 1e-9, "size={target_size}: lateral leak Fx={}", f[0]);
            assert!(f[1].abs() < 1e-9, "size={target_size}: lateral leak Fy={}", f[1]);
            assert!((f[2] - expected_fz).abs() < 1e-9, "size={target_size}: Fz={} vs {expected_fz}", f[2]);
            assert!(out.summary.equilibrium_error_rel < 1e-6, "size={target_size}: force eq {}", out.summary.equilibrium_error_rel);
            assert!(
                out.summary.moment_equilibrium_error_rel.unwrap() < 1e-6,
                "size={target_size}: moment eq {:?}",
                out.summary.moment_equilibrium_error_rel
            );
        }

        // Verify exact support node footprints for INNER_FLOOR vs OUTER_BOTTOM (at target_size = 1 mm).
        let mut fix_job = crate::oracles::job(
            "lb-fix",
            g.clone(),
            crate::oracles::mesh(0.001),
            vec![crate::oracles::fixed("InnerFloor", &["INNER_FLOOR"])],
            vec![WireLoad::ForceOnFaces { name: "Tip".into(), face_refs: Vec::new(), face_names: vec!["TOP".into()], force_n: [10.0, 0.0, 0.0] }],
        );
        fix_job.material = crate::steel_no_poisson();
        fix_job.shell = Some(WireShellSection { face_names: vec!["OUTER_BOTTOM".into(), "OUTER_BACK".into()], thickness_m: thickness, offset: 0.0 });
        let sh = validate_shell(&fix_job).expect("valid");
        let built = build_model(&fix_job, sh, &mut no_progress()).expect("built");
        let shell_normals = built.mesh.edge_and_node_normals();
        let locator = FaceLocator { g: &fix_job.geometry, mesh: &built.mesh, thickness, offset: sh.offset, shell_normals: &shell_normals, eps: 1e-7 };

        // INNER_FLOOR (fid = 2): only horizontal triangles (OUTER_BOTTOM, fid = 0) and only nodes
        // on z = 0 inside x ∈ [2 mm, 50 mm] — zero vertical wall leakage and zero bend-corner leak.
        let inner = locator.locate("InnerFloor", 2, "INNER_FLOOR").expect("inner located");
        assert!(!inner.tris.is_empty() && !inner.nodes.is_empty());
        for ft in &inner.tris {
            assert_eq!(built.mesh.tri_face[ft.tri], 0, "vertical wall triangle leaked into INNER_FLOOR");
        }
        for &node in &inner.nodes {
            let p = built.mesh.points[node as usize];
            assert!(p[2].abs() < 1e-9, "vertical wall node {p:?} leaked into INNER_FLOOR support");
            assert!(p[0] >= thickness - 1e-7, "horizontal node {p:?} outside INNER_FLOOR footprint");
        }

        // OUTER_BOTTOM (fid = 0): only horizontal triangles and all nodes on z = 0 (including bend line x = 0).
        let outer = locator.locate("OuterFloor", 0, "OUTER_BOTTOM").expect("outer located");
        assert!(!outer.tris.is_empty() && outer.nodes.len() > inner.nodes.len());
        for ft in &outer.tris {
            assert_eq!(built.mesh.tri_face[ft.tri], 0, "vertical wall triangle leaked into OUTER_BOTTOM");
        }
        for &node in &outer.nodes {
            let p = built.mesh.points[node as usize];
            assert!(p[2].abs() < 1e-9, "vertical wall node {p:?} leaked into OUTER_BOTTOM support");
        }
        assert!(outer.nodes.iter().any(|&i| built.mesh.points[i as usize][0].abs() < 1e-9), "OUTER_BOTTOM keeps bend-line nodes");

        // Both support studies solve cleanly with balanced forces and moments.
        let inner_out = solve(&fix_job).expect("lb-fix-inner solves");
        assert!(inner_out.summary.equilibrium_error_rel < 1e-6);
        assert!(inner_out.summary.moment_equilibrium_error_rel.unwrap() < 1e-6);
        fix_job.constraints = vec![crate::oracles::fixed("OuterFloor", &["OUTER_BOTTOM"])];
        let outer_out = solve(&fix_job).expect("lb-fix-outer solves");
        assert!(outer_out.summary.equilibrium_error_rel < 1e-6);
        assert!(outer_out.summary.moment_equilibrium_error_rel.unwrap() < 1e-6);
    }

    /// B9 pin: clamping the inner floor `INNER_FLOOR` (`x ∈ [2, 50] mm`, `z = 2 mm`) of the
    /// L-bracket shelled on its outer skins holds exactly the floor shell nodes (`z = 0`) whose
    /// projection lands in that footprint, `x ≥ 2 mm`: every one of them, no node of the vertical
    /// wall (`x = 0`, `z > 0`) and no floor node between the bend and `x = 2 mm`. Before B9 the
    /// support took every node within `1.1 ×` the wall thickness of the face, so it also clamped
    /// wall nodes at `z ≈ 1.6` and `2.3 mm` and floor nodes at `x ≈ 1.6 mm`, which shortened the
    /// wall's lever arm. With the exact set the free floor strip between the bend and the clamp
    /// carries the whole root moment `M = F · H`, so its skin stress is the beam value
    /// `6 M / (b t²) + F / (b t)` (ν = 0).
    #[test]
    fn lbracket_inner_floor_clamp_holds_exactly_the_floor_nodes_under_its_footprint() {
        let (t, b, h, force) = (0.002, 0.020, 0.050, 10.0);
        let mut job = crate::oracles::job(
            "lb-fix-inner",
            lbracket_geometry(),
            crate::oracles::mesh(0.001),
            vec![crate::oracles::fixed("InnerFloor", &["INNER_FLOOR"])],
            vec![WireLoad::ForceOnFaces { name: "Tip".into(), face_refs: Vec::new(), face_names: vec!["TOP".into()], force_n: [force, 0.0, 0.0] }],
        );
        job.material = crate::steel_no_poisson();
        job.shell = Some(WireShellSection { face_names: vec!["OUTER_BOTTOM".into(), "OUTER_BACK".into()], thickness_m: t, offset: 0.0 });
        let sh = validate_shell(&job).expect("valid");
        let built = build_model(&job, sh, &mut no_progress()).expect("built");
        let eps = 1e-7;
        let shell_normals = built.mesh.edge_and_node_normals();
        let locator = FaceLocator { g: &job.geometry, mesh: &built.mesh, thickness: t, offset: sh.offset, shell_normals: &shell_normals, eps };
        let held: BTreeSet<u32> = locator.locate("InnerFloor", 2, "INNER_FLOOR").expect("inner located").nodes.into_iter().collect();
        let expected: BTreeSet<u32> =
            (0u32..).zip(&built.mesh.points).filter(|(_, p)| p[2].abs() <= eps && p[0] >= t - eps).map(|(i, _)| i).collect();
        assert_eq!(held, expected, "INNER_FLOOR must hold exactly the floor nodes with x >= 2 mm");
        // The regular 1 mm mesh has node columns at multiples of 50/64 mm: the first held column is
        // x = 2.34375 mm, and the free columns x = 0, 0.78125, 1.5625 mm stay free.
        let min_x = held.iter().map(|&i| built.mesh.points[i as usize][0]).fold(f64::INFINITY, f64::min);
        assert!((min_x - 0.002_343_75).abs() < 1e-9, "first held column at x = {min_x}");
        assert!(built.mesh.points.iter().any(|p| p[2].abs() <= eps && (p[0] - 0.001_562_5).abs() < 1e-9), "free column x = 1.5625 mm exists");
        assert!(built.mesh.points.iter().any(|p| p[0].abs() <= eps && (p[2] - 0.002_343_75).abs() < 1e-9), "wall node z = 2.34 mm exists");

        let out = solve(&job).expect("lb-fix-inner solves");
        let beam = 6.0 * force * h / (b * t * t) + force / (b * t);
        let vm = out.summary.max_von_mises_pa;
        assert!((vm - beam).abs() < 0.02 * beam, "peak {vm} Pa vs free-strip beam stress {beam} Pa");
        assert!(out.summary.equilibrium_error_rel < 1e-6);
    }

    // ------------------------------------------------------------ B11: gross-scale and moment equilibrium

    /// Cancelling opposing loads (zero net applied force) and uniform pressure around a closed tube
    /// normalize force equilibrium by gross load scale rather than the vanishing net resultant,
    /// and check 3D moment equilibrium separately (including offset end-load transfer moments and
    /// gravity).
    #[test]
    fn shell_equilibrium_diagnostics_handle_canceling_loads_and_moments() {
        let (l, b, t) = PLATE;
        let mut job = crate::oracles::job(
            "canceling-forces",
            crate::build_box_geometry_mm(l * 1e3, b * 1e3, t * 1e3),
            crate::oracles::mesh(0.005),
            vec![crate::oracles::fixed("ClampY", &["Y_MIN"])],
            vec![
                WireLoad::ForceOnFaces {
                    name: "PullRight".into(),
                    face_refs: Vec::new(),
                    face_names: vec!["X_MAX".into()],
                    force_n: [1000.0, 0.0, 0.0],
                },
                WireLoad::ForceOnFaces {
                    name: "PullLeft".into(),
                    face_refs: Vec::new(),
                    face_names: vec!["X_MIN".into()],
                    force_n: [-1000.0, 0.0, 0.0],
                },
            ],
        );
        job.material = crate::steel_no_poisson();
        job.shell = Some(WireShellSection { face_names: vec!["Z_MAX".into()], thickness_m: t, offset: 0.5 });
        let out = solve(&job).expect("canceling loads solve");
        assert!(vec3_norm(out.summary.applied_force_n) < 1e-9, "{:?}", out.summary.applied_force_n);
        assert!(out.summary.equilibrium_force_scale_n.unwrap() >= 1999.0, "{:?}", out.summary.equilibrium_force_scale_n);
        assert!(out.summary.equilibrium_force_residual_n.unwrap() < 1e-9, "{:?}", out.summary.equilibrium_force_residual_n);
        assert!(out.summary.equilibrium_error_rel < 1e-9, "{}", out.summary.equilibrium_error_rel);
        assert!(out.summary.moment_equilibrium_error_rel.unwrap() < 1e-9, "{:?}", out.summary.moment_equilibrium_error_rel);
        assert!(out.summary.moment_equilibrium_residual_n_m.unwrap() < 1e-9, "{:?}", out.summary.moment_equilibrium_residual_n_m);

        // Closed tube under uniform pressure: net force is zero, gross scale is p · 2π R H.
        let p = 1000.0;
        let tube = solve(&tube_shell_job(sector_geometry(TUBE_R, None, TUBE_H, std::f64::consts::TAU, TUBE_FACETS), &["OUTER"], p))
            .expect("closed tube solves");
        assert!(tube.summary.equilibrium_force_scale_n.unwrap() > 1.5, "{:?}", tube.summary.equilibrium_force_scale_n);
        assert!(tube.summary.equilibrium_error_rel < 1e-9, "{}", tube.summary.equilibrium_error_rel);
        assert!(tube.summary.moment_equilibrium_error_rel.unwrap() < 1e-9, "{:?}", tube.summary.moment_equilibrium_error_rel);

        // Gravity combined with offset end-face tension balances both forces and moments.
        let mut grav_job = cantilever_shell_job();
        grav_job.shell = Some(WireShellSection { face_names: vec!["Z_MAX".into()], thickness_m: t, offset: 0.5 });
        grav_job.loads = vec![
            WireLoad::Gravity { name: "Weight".into(), acceleration_m_s2: [0.0, 0.0, -9.81] },
            WireLoad::ForceOnFaces { name: "Pull".into(), face_refs: Vec::new(), face_names: vec!["X_MAX".into()], force_n: [1000.0, 0.0, 0.0] },
        ];
        let grav_out = solve(&grav_job).expect("gravity + offset tension solves");
        assert!(grav_out.summary.equilibrium_error_rel < 1e-9);
        assert!(grav_out.summary.moment_equilibrium_error_rel.unwrap() < 1e-9);
    }

    // ------------------------------------------------------------ B2: opposite-skin tangential moments

    /// B2 regression (`exp01_opp_skin`): tangential forces on opposite skins of a thin wall carry
    /// their through-thickness lever arm `r = p_cad − p_ref` so:
    /// - pulling `Z_MAX` (`+x`, `1,000 N`) bends down (`u_z ≈ −5 mm`),
    /// - pulling `Z_MIN` (`+x`, `1,000 N`) bends up (`u_z ≈ +5 mm`) identically regardless of
    ///   whether `Z_MAX` or `Z_MIN` is the shell's reference skin,
    /// - symmetric `+500 N` on both skins cancels bending (`σ ≈ 50 MPa`, `|u_z| ≈ 0`), and
    /// - an equal-and-opposite `±1,000 N` couple (`1 N·m`) bends down by `u_z ≈ −10 mm` instead
    ///   of vanishing.
    #[test]
    fn opposite_skin_tangential_forces_preserve_transfer_moments() {
        let (l, b, t) = PLATE;
        let e_mod = 200e9;
        let ei = e_mod * b * t.powi(3) / 12.0;
        let force = 1000.0;
        let w_one_skin = (force * 0.5 * t) * l * l / (3.0 * ei); // 0.005 m
        let w_couple = 2.0 * w_one_skin; // 0.010 m
        let sigma_axial = force / (b * t); // 50 MPa root stress for linear N(x) = F (1 − x/L)
        let u_x_tip_expected = force * l / (2.0 * e_mod * b * t); // 0.0125 mm for uniform shear
        let energy_sym_expected = force * force * l / (6.0 * e_mod * b * t); // F² L / (6 E b t)

        // Use the cantilever oracle mesh size (`PLATE_MESH_M = 2.5 mm`): under uniform surface
        // shear the exact axial stress varies linearly from `50 MPa` at `x = 0` to `0` at `x = L`,
        // so constant-strain `Tri3` root elements sample `σ(x_c) = σ_root (1 − x_c / L)` with
        // `O(h / L)` boundary sampling error (~1.38% at 5 mm vs ~0.69% at 2.5 mm).
        let make_job = |shell_face: &str, loads: Vec<WireLoad>| {
            let mut job = crate::oracles::job(
                "b2-opp-skin",
                crate::build_box_geometry_mm(l * 1e3, b * 1e3, t * 1e3),
                crate::oracles::mesh(PLATE_MESH_M),
                vec![crate::oracles::fixed("Clamp", &["X_MIN"])],
                loads,
            );
            job.material = crate::steel_no_poisson();
            job.shell = Some(WireShellSection { face_names: vec![shell_face.into()], thickness_m: t, offset: 0.5 });
            job
        };
        let shear = |name: &str, faces: &[&str], fx: f64| WireLoad::ForceOnFaces {
            name: name.into(),
            face_refs: Vec::new(),
            face_names: faces.iter().map(|f| (*f).into()).collect(),
            force_n: [fx, 0.0, 0.0],
        };
        let max_abs_z = |out: &SolveOutput| -> f64 {
            out.surface_field.field(0, "disp_z").expect("disp_z").values.iter().map(|v| f64::from(*v).abs()).fold(0.0, f64::max)
        };

        let top_out = solve(&make_job("Z_MAX", vec![shear("TopShear", &["Z_MAX"], force)])).expect("top_skin");
        let top_uz = tip_mean(&top_out.surface_field, "disp_z").expect("tip z");
        assert!((top_uz + w_one_skin).abs() < 0.02 * w_one_skin, "top_skin uz={top_uz} vs -{w_one_skin}");

        let opp_out = solve(&make_job("Z_MAX", vec![shear("BotShear", &["Z_MIN"], force)])).expect("opp_skin");
        let opp_uz = tip_mean(&opp_out.surface_field, "disp_z").expect("tip z");
        assert!((opp_uz - w_one_skin).abs() < 0.02 * w_one_skin, "opp_skin uz={opp_uz} vs +{w_one_skin}");
        assert!(opp_out.summary.equilibrium_error_rel < 1e-9);
        assert!(opp_out.summary.moment_equilibrium_error_rel.unwrap() < 1e-9);

        let ctrl_bot = solve(&make_job("Z_MIN", vec![shear("BotShear", &["Z_MIN"], force)])).expect("ctrl_bot");
        let ctrl_uz = tip_mean(&ctrl_bot.surface_field, "disp_z").expect("tip z");
        assert!((opp_uz - ctrl_uz).abs() < 0.01 * w_one_skin, "opp_skin uz={opp_uz} vs ctrl_bot uz={ctrl_uz}");

        // Symmetric skins (separate loads and combined multi-face group): pure tension, zero bend.
        for sym_loads in [
            vec![shear("TopHalf", &["Z_MAX"], 0.5 * force), shear("BotHalf", &["Z_MIN"], 0.5 * force)],
            vec![shear("BothSkins", &["Z_MAX", "Z_MIN"], force)],
        ] {
            let sym = solve(&make_job("Z_MAX", sym_loads)).expect("sym_skins");
            let ux = tip_mean(&sym.surface_field, "disp_x").expect("tip x");
            assert!((ux - u_x_tip_expected).abs() < 1e-3 * u_x_tip_expected, "sym tip ux={ux} vs {u_x_tip_expected}");
            assert!(
                (sym.summary.strain_energy_j - energy_sym_expected).abs() < 1e-3 * energy_sym_expected,
                "sym U={} vs {energy_sym_expected}",
                sym.summary.strain_energy_j
            );
            assert!(
                (sym.summary.max_von_mises_pa - sigma_axial).abs() < 0.01 * sigma_axial,
                "sym vm={} vs {sigma_axial}",
                sym.summary.max_von_mises_pa
            );
            assert!(max_abs_z(&sym) < 1e-6, "sym spurious bend {}", max_abs_z(&sym));
            assert!(sym.summary.equilibrium_error_rel < 1e-9);
            assert!(sym.summary.moment_equilibrium_error_rel.unwrap() < 1e-9);
        }

        // Pure couple (+1000 N on Z_MAX, −1000 N on Z_MIN) on both reference skins.
        for shell_face in ["Z_MAX", "Z_MIN"] {
            let couple =
                solve(&make_job(shell_face, vec![shear("TopPull", &["Z_MAX"], force), shear("BotPush", &["Z_MIN"], -force)])).expect("couple_skins");
            let uz = tip_mean(&couple.surface_field, "disp_z").expect("tip z");
            assert!(vec3_norm(couple.summary.applied_force_n) < 1e-9, "{shell_face}: {:?}", couple.summary.applied_force_n);
            assert!((uz + w_couple).abs() < 0.02 * w_couple, "{shell_face}: couple uz={uz} vs -{w_couple}");
            assert!(couple.summary.equilibrium_error_rel < 1e-9, "{shell_face}: force eq {}", couple.summary.equilibrium_error_rel);
            assert!(
                couple.summary.moment_equilibrium_error_rel.unwrap() < 1e-9,
                "{shell_face}: moment eq {:?}",
                couple.summary.moment_equilibrium_error_rel
            );
        }
    }

    // ------------------------------------------------------------ B7: mixed skin + edge load groups

    /// B7 regression (`exp02_mixed`): a single `ForceOnFaces` mixing broad skin faces and thin
    /// side/end faces distributes force by true physical CAD area (`skin area + edge strip area`)
    /// while preserving each face's transfer moment, matching area-proportional split loads on
    /// both a plate and an L-bracket. Mixing an area face with a point-only face is refused.
    #[test]
    fn mixed_skin_and_edge_force_groups_distribute_by_area_with_moments() {
        let assert_close = |what: &str, a: &SolveOutput, b: &SolveOutput| {
            let rel = |x: f64, y: f64| (x - y).abs() / y.abs().max(1e-30);
            assert!(
                rel(a.summary.max_displacement_m, b.summary.max_displacement_m) < 1e-6,
                "{what}: disp {} vs {}",
                a.summary.max_displacement_m,
                b.summary.max_displacement_m
            );
            assert!(
                rel(a.summary.max_von_mises_pa, b.summary.max_von_mises_pa) < 1e-6,
                "{what}: vm {} vs {}",
                a.summary.max_von_mises_pa,
                b.summary.max_von_mises_pa
            );
            assert!(
                rel(a.summary.strain_energy_j, b.summary.strain_energy_j) < 1e-6,
                "{what}: U {} vs {}",
                a.summary.strain_energy_j,
                b.summary.strain_energy_j
            );
        };

        // 1. 20 × 20 × 4 mm plate: Z_MAX (400 mm²) + X_MAX (80 mm²) -> 5/6 and 1/6 shares.
        let plate_job = |loads: Vec<WireLoad>| {
            let mut job = crate::oracles::job(
                "b7-plate",
                crate::build_box_geometry_mm(20.0, 20.0, 4.0),
                crate::oracles::mesh(0.002),
                vec![crate::oracles::fixed("Clamp", &["X_MIN"])],
                loads,
            );
            job.material = crate::steel_no_poisson();
            job.shell = Some(WireShellSection { face_names: vec!["Z_MAX".into()], thickness_m: 0.004, offset: 0.5 });
            job
        };
        let force_on = |name: &str, faces: &[&str], f: [f64; 3]| WireLoad::ForceOnFaces {
            name: name.into(),
            face_refs: Vec::new(),
            face_names: faces.iter().map(|s| (*s).into()).collect(),
            force_n: f,
        };
        let pl_mixed_z = solve(&plate_job(vec![force_on("MixZ", &["Z_MAX", "X_MAX"], [0.0, 0.0, 100.0])])).expect("pl_mixed_z");
        let pl_only_z = solve(&plate_job(vec![force_on("OnlyZ", &["Z_MAX"], [0.0, 0.0, 100.0])])).expect("pl_only_z");
        let pl_split_z = solve(&plate_job(vec![
            force_on("ZPart", &["Z_MAX"], [0.0, 0.0, 100.0 * 400.0 / 480.0]),
            force_on("XPart", &["X_MAX"], [0.0, 0.0, 100.0 * 80.0 / 480.0]),
        ]))
        .expect("pl_split_z");
        assert!(pl_mixed_z.summary.max_displacement_m > 1.2 * pl_only_z.summary.max_displacement_m);
        assert_close("plate mixed transverse", &pl_mixed_z, &pl_split_z);

        // Tangential mixed load preserves distinct skin vs end-face transfer moments.
        let pl_mixed_x = solve(&plate_job(vec![force_on("MixX", &["Z_MAX", "X_MAX"], [100.0, 0.0, 0.0])])).expect("pl_mixed_x");
        let pl_split_x = solve(&plate_job(vec![
            force_on("ZPart", &["Z_MAX"], [100.0 * 400.0 / 480.0, 0.0, 0.0]),
            force_on("XPart", &["X_MAX"], [100.0 * 80.0 / 480.0, 0.0, 0.0]),
        ]))
        .expect("pl_split_x");
        assert_close("plate mixed axial", &pl_mixed_x, &pl_split_x);

        // 2. L-bracket: INNER_FLOOR (960 mm²) + TOP (40 mm²), and OUTER_BOTTOM (1000 mm²) + TOP (40 mm²).
        let lb_job = |loads: Vec<WireLoad>| {
            let mut job = crate::oracles::job(
                "b7-lb",
                lbracket_geometry(),
                crate::oracles::mesh(0.002),
                vec![crate::oracles::fixed("Floor", &["OUTER_BOTTOM"])],
                loads,
            );
            job.material = crate::steel_no_poisson();
            job.shell = Some(WireShellSection { face_names: vec!["OUTER_BOTTOM".into(), "OUTER_BACK".into()], thickness_m: 0.002, offset: 0.5 });
            job
        };
        let lb_mixed = solve(&lb_job(vec![force_on("Mix", &["INNER_FLOOR", "TOP"], [100.0, 0.0, 0.0])])).expect("lb_mixed");
        let lb_split =
            solve(&lb_job(vec![force_on("InnerPart", &["INNER_FLOOR"], [96.0, 0.0, 0.0]), force_on("TopPart", &["TOP"], [4.0, 0.0, 0.0])]))
                .expect("lb_split");
        assert!(lb_mixed.summary.max_displacement_m > 5e-5, "TOP edge load must not be dropped: {}", lb_mixed.summary.max_displacement_m);
        assert_close("L-bracket mixed inner+top", &lb_mixed, &lb_split);

        let lb_mixed_fix = solve(&lb_job(vec![force_on("MixFix", &["OUTER_BOTTOM", "TOP"], [100.0, 0.0, 0.0])])).expect("lb_mixed_fix");
        let lb_split_fix = solve(&lb_job(vec![
            force_on("BotPart", &["OUTER_BOTTOM"], [100.0 * 1000.0 / 1040.0, 0.0, 0.0]),
            force_on("TopPart", &["TOP"], [100.0 * 40.0 / 1040.0, 0.0, 0.0]),
        ]))
        .expect("lb_split_fix");
        assert_close("L-bracket mixed fixed+top", &lb_mixed_fix, &lb_split_fix);

        // 3. Refusal: mixing an area face with a point-only face in one ForceOnFaces group.
        let mut g = crate::build_box_geometry_mm(20.0, 20.0, 2.0);
        let base = g.positions_m.len() as u32;
        g.positions_m.extend([[0.020, 0.020, 0.002], [0.025, 0.020, 0.002], [0.020, 0.025, 0.002]]);
        let extra_fid = g.faces.len() as u32;
        g.triangles.push([base, base + 1, base + 2]);
        g.tri_face.push(extra_fid);
        g.faces.push(fx_sim_wire::WireFace { persistent_name: "POINT_TAB".into(), inferred: false, cad_area_m2: None, analytic: None });
        let mut bad = crate::oracles::job(
            "b7-refuse-point",
            g,
            crate::oracles::mesh(0.005),
            vec![crate::oracles::fixed("Clamp", &["X_MIN"])],
            vec![force_on("MixedPoint", &["Z_MAX", "POINT_TAB"], [0.0, 0.0, 10.0])],
        );
        bad.material = crate::steel_no_poisson();
        bad.shell = Some(WireShellSection { face_names: vec!["Z_MAX".into()], thickness_m: 0.002, offset: 0.5 });
        let err = solve(&bad).err().expect("mixing area and point-only faces must be refused").to_wire();
        assert_eq!(err.code, fx_sim_wire::WireErrorCode::InvalidInput, "{err:?}");
        assert!(err.message.contains("single nodes only"), "{}", err.message);
    }

    // ------------------------------------------------------------ B5 (S4): partial-height end face

    /// Stepped `100 × 20 × 2 mm` plate with the bottom half `[95, 100] × [0, 20] × [0, 1] mm`
    /// removed (matching `probe_b`), leaving a `20 × 1 mm` partial end face `X_MAX` (`z ∈ [1, 2]`)
    /// and `195 mm²` stepped side faces `Y_MIN` / `Y_MAX`.
    fn stepped_end_plate_geometry() -> WireGeometry {
        let (l, l_step, b, t, t_half) = (0.100, 0.095, 0.020, 0.002, 0.001);
        let mut g = WireGeometry {
            positions_m: Vec::new(),
            triangles: Vec::new(),
            tri_face: Vec::new(),
            faces: Vec::new(),
            cad_volume_m3: None,
            weld_distance_m: 1e-9,
        };
        let names = ["X_MIN", "X_MAX", "Y_MIN", "Y_MAX", "Z_MIN", "Z_MAX", "STEP_X", "STEP_Z"];
        let id = |name: &str| names.iter().position(|x| *x == name).unwrap() as u32;
        let mut add_quad = |face: &str, p0: [f64; 3], p1: [f64; 3], p2: [f64; 3], p3: [f64; 3], out: [f64; 3]| {
            let fid = id(face);
            for (a, b_pt, c) in [(p0, p1, p2), (p0, p2, p3)] {
                let (b_pt, c) = if dot(area_vector(a, b_pt, c), out) >= 0.0 { (b_pt, c) } else { (c, b_pt) };
                let base = g.positions_m.len() as u32;
                g.positions_m.extend([a, b_pt, c]);
                g.triangles.push([base, base + 1, base + 2]);
                g.tri_face.push(fid);
            }
        };
        add_quad("Z_MAX", [0.0, 0.0, t], [l, 0.0, t], [l, b, t], [0.0, b, t], [0.0, 0.0, 1.0]);
        add_quad("Z_MIN", [0.0, 0.0, 0.0], [l_step, 0.0, 0.0], [l_step, b, 0.0], [0.0, b, 0.0], [0.0, 0.0, -1.0]);
        add_quad("X_MIN", [0.0, 0.0, 0.0], [0.0, b, 0.0], [0.0, b, t], [0.0, 0.0, t], [-1.0, 0.0, 0.0]);
        add_quad("X_MAX", [l, 0.0, t_half], [l, b, t_half], [l, b, t], [l, 0.0, t], [1.0, 0.0, 0.0]);
        add_quad("STEP_X", [l_step, 0.0, 0.0], [l_step, b, 0.0], [l_step, b, t_half], [l_step, 0.0, t_half], [1.0, 0.0, 0.0]);
        add_quad("STEP_Z", [l_step, 0.0, t_half], [l, 0.0, t_half], [l, b, t_half], [l_step, b, t_half], [0.0, 0.0, -1.0]);
        add_quad("Y_MIN", [0.0, 0.0, 0.0], [l_step, 0.0, 0.0], [l_step, 0.0, t], [0.0, 0.0, t], [0.0, -1.0, 0.0]);
        add_quad("Y_MIN", [l_step, 0.0, t_half], [l, 0.0, t_half], [l, 0.0, t], [l_step, 0.0, t], [0.0, -1.0, 0.0]);
        add_quad("Y_MAX", [0.0, b, 0.0], [l_step, b, 0.0], [l_step, b, t], [0.0, b, t], [0.0, 1.0, 0.0]);
        add_quad("Y_MAX", [l_step, b, t_half], [l, b, t_half], [l, b, t], [l_step, b, t], [0.0, 1.0, 0.0]);
        g.faces = names
            .iter()
            .map(|n| fx_sim_wire::WireFace { persistent_name: (*n).into(), inferred: false, cad_area_m2: None, analytic: None })
            .collect();
        g
    }

    /// B5/S4 regression (`probe_b`): `50 MPa` on a `20 × 1 mm` partial end face of a `2 mm` shell
    /// applies `−1,000 N` (not `−2,000 N`) at its actual `z = 1.5 mm` centroid (`+0.5 mm` above
    /// the wall mid-surface), producing the analytical eccentric-compression upward tip deflection
    /// `M L² / (2 E I)` and matching an equivalent `ForceOnFaces`. A stepped side face (`195 mm²`)
    /// likewise integrates its actual clipped area.
    #[test]
    fn partial_height_end_face_uses_actual_area_and_offset() {
        let g = stepped_end_plate_geometry();
        let (l, b, t) = (0.100, 0.020, 0.002_f64);
        let e_mod = 200e9;
        let ei = e_mod * b * t.powi(3) / 12.0;

        let make_job = |load: WireLoad| {
            let mut job = crate::oracles::job(
                "b5-partial-end",
                g.clone(),
                crate::oracles::mesh(0.005),
                vec![crate::oracles::fixed("Clamp", &["X_MIN"])],
                vec![load],
            );
            job.material = crate::steel_no_poisson();
            job.shell = Some(WireShellSection { face_names: vec!["Z_MAX".into()], thickness_m: t, offset: 0.5 });
            job
        };

        let press_out =
            solve(&make_job(WireLoad::Pressure { name: "EndP".into(), face_refs: Vec::new(), face_names: vec!["X_MAX".into()], pressure_pa: 50e6 }))
                .expect("partial end pressure solves");
        assert!(vec3_norm(sub(press_out.summary.applied_force_n, [-1000.0, 0.0, 0.0])) < 1e-9, "{:?}", press_out.summary.applied_force_n);
        let tip_uz = tip_mean(&press_out.surface_field, "disp_z").expect("tip z");
        // Eccentric compression: F = -1000 N at +0.5 mm above mid-surface -> M = 0.5 N·m bending up.
        let expected_uz = 0.5 * l * l / (2.0 * ei); // +0.0009375 m
        assert!((tip_uz - expected_uz).abs() < 0.03 * expected_uz, "tip uz={tip_uz} vs {expected_uz}");
        let expected_vm = 1000.0 / (b * t) + 6.0 * 0.5 / (b * t * t); // 62.5 MPa
        assert!(
            (press_out.summary.max_von_mises_pa - expected_vm).abs() < 0.05 * expected_vm,
            "vm={} vs {expected_vm}",
            press_out.summary.max_von_mises_pa
        );
        assert!(press_out.summary.equilibrium_error_rel < 1e-9);
        assert!(press_out.summary.moment_equilibrium_error_rel.unwrap() < 1e-9);

        // Equivalent ForceOnFaces on the same partial end face matches pressure identically.
        let force_out = solve(&make_job(WireLoad::ForceOnFaces {
            name: "EndF".into(),
            face_refs: Vec::new(),
            face_names: vec!["X_MAX".into()],
            force_n: [-1000.0, 0.0, 0.0],
        }))
        .expect("partial end force solves");
        assert!(
            (force_out.summary.max_displacement_m - press_out.summary.max_displacement_m).abs() < 1e-6 * press_out.summary.max_displacement_m,
            "force disp {} vs press disp {}",
            force_out.summary.max_displacement_m,
            press_out.summary.max_displacement_m
        );
        assert!(
            (force_out.summary.strain_energy_j - press_out.summary.strain_energy_j).abs() < 1e-6 * press_out.summary.strain_energy_j,
            "force U {} vs press U {}",
            force_out.summary.strain_energy_j,
            press_out.summary.strain_energy_j
        );

        // Stepped side face Y_MAX (195 mm²): 1 MPa pressure produces -195 N (not -200 N).
        let side_out =
            solve(&make_job(WireLoad::Pressure { name: "SideP".into(), face_refs: Vec::new(), face_names: vec!["Y_MAX".into()], pressure_pa: 1e6 }))
                .expect("stepped side pressure solves");
        assert!(vec3_norm(sub(side_out.summary.applied_force_n, [0.0, -195.0, 0.0])) < 1e-9, "{:?}", side_out.summary.applied_force_n);
        assert!(side_out.summary.equilibrium_error_rel < 1e-9);
    }

    // ------------------------------------------------------------ B5 (S3): curved opposite skins, seams & supports

    /// Hollow cylinder sector split along an asymmetric vertical seam (`k_seam = round(n * seam_frac)`)
    /// into two outer faces (`OUTER_1`, `OUTER_2`) and two inner faces (`INNER_1`, `INNER_2`) up to
    /// `inner_z_max` (with an optional upper inner step above `inner_z_max` at `r_in + 0.05 mm`),
    /// matching `exp08_seam_washer`, `probe_c_qtube` and `exp03_tube`.
    #[allow(clippy::too_many_arguments)]
    fn split_pipe_geometry(
        r_out: f64,
        r_in: f64,
        h: f64,
        span: f64,
        seam_frac: f64,
        inner_z_max: f64,
        n: usize,
        with_analytic: bool,
    ) -> WireGeometry {
        let k_seam = ((n as f64) * seam_frac).round().clamp(1.0, (n - 1) as f64) as usize;
        let has_step = inner_z_max < h - 1e-9;
        let ring = |rad: f64, z: f64, k: usize| {
            let a = span * k as f64 / n as f64;
            [rad * a.cos(), rad * a.sin(), z]
        };
        let mut g = WireGeometry {
            positions_m: Vec::new(),
            triangles: Vec::new(),
            tri_face: Vec::new(),
            faces: Vec::new(),
            cad_volume_m3: None,
            weld_distance_m: 1e-9,
        };
        let mut names = vec!["OUTER_1", "OUTER_2", "INNER_1", "INNER_2", "BOTTOM", "TOP", "CUT0", "CUT1"];
        if has_step {
            names.extend(["INNER_TOP_1", "INNER_TOP_2"]);
        }
        let id = |name: &str| names.iter().position(|x| *x == name).unwrap() as u32;
        let mut add_quad = |face: &str, p0: [f64; 3], p1: [f64; 3], p2: [f64; 3], p3: [f64; 3], out: [f64; 3]| {
            let fid = id(face);
            for (a, b_pt, c) in [(p0, p1, p2), (p0, p2, p3)] {
                let (b_pt, c) = if dot(area_vector(a, b_pt, c), out) >= 0.0 { (b_pt, c) } else { (c, b_pt) };
                let base = g.positions_m.len() as u32;
                g.positions_m.extend([a, b_pt, c]);
                g.triangles.push([base, base + 1, base + 2]);
                g.tri_face.push(fid);
            }
        };
        for k in 0..n {
            let mid = span * (k as f64 + 0.5) / n as f64;
            let radial = [mid.cos(), mid.sin(), 0.0];
            let inward = radial.map(|c| -c);
            let outer_face = if k < k_seam { "OUTER_1" } else { "OUTER_2" };
            let inner_face = if k < k_seam { "INNER_1" } else { "INNER_2" };
            add_quad(outer_face, ring(r_out, 0.0, k), ring(r_out, 0.0, k + 1), ring(r_out, h, k + 1), ring(r_out, h, k), radial);
            add_quad(inner_face, ring(r_in, 0.0, k), ring(r_in, 0.0, k + 1), ring(r_in, inner_z_max, k + 1), ring(r_in, inner_z_max, k), inward);
            if has_step {
                let r_top = r_in + 0.00005;
                let top_inner = if k < k_seam { "INNER_TOP_1" } else { "INNER_TOP_2" };
                add_quad(top_inner, ring(r_top, inner_z_max, k), ring(r_top, inner_z_max, k + 1), ring(r_top, h, k + 1), ring(r_top, h, k), inward);
                add_quad("TOP", ring(r_out, h, k), ring(r_out, h, k + 1), ring(r_top, h, k + 1), ring(r_top, h, k), [0.0, 0.0, 1.0]);
            } else {
                add_quad("TOP", ring(r_out, h, k), ring(r_out, h, k + 1), ring(r_in, h, k + 1), ring(r_in, h, k), [0.0, 0.0, 1.0]);
            }
            add_quad("BOTTOM", ring(r_out, 0.0, k), ring(r_out, 0.0, k + 1), ring(r_in, 0.0, k + 1), ring(r_in, 0.0, k), [0.0, 0.0, -1.0]);
        }
        for (name, k, sign) in [("CUT0", 0, -1.0), ("CUT1", n, 1.0)] {
            let a = span * k as f64 / n as f64;
            let out = [-a.sin() * sign, a.cos() * sign, 0.0];
            add_quad(name, ring(r_in, 0.0, k), ring(r_out, 0.0, k), ring(r_out, h, k), ring(r_in, h, k), out);
        }
        g.faces = names
            .iter()
            .map(|&n_str| {
                let analytic = if with_analytic {
                    match n_str {
                        "OUTER_1" | "OUTER_2" => Some(WireAnalyticSurface::Cylinder { origin_m: [0.0; 3], axis: [0.0, 0.0, 1.0], radius_m: r_out }),
                        "INNER_1" | "INNER_2" => Some(WireAnalyticSurface::Cylinder { origin_m: [0.0; 3], axis: [0.0, 0.0, 1.0], radius_m: r_in }),
                        "INNER_TOP_1" | "INNER_TOP_2" => {
                            Some(WireAnalyticSurface::Cylinder { origin_m: [0.0; 3], axis: [0.0, 0.0, 1.0], radius_m: r_in + 0.00005 })
                        }
                        _ => None,
                    }
                } else {
                    None
                };
                fx_sim_wire::WireFace { persistent_name: n_str.into(), inferred: false, cad_area_m2: None, analytic }
            })
            .collect();
        g
    }

    /// B5/S3 regression (`hp_solve`, `probe_c_qtube`, `exp03_tube`, `washer`/`hdisk`):
    /// 1. Split-seam half-pipe inner bore (`R_in = 18 mm, H = 40 mm, p = 1 kPa`) yields exact
    ///    `[0, +1.44, 0] N` with zero seam double-counting and zero lateral `F_x` leak across
    ///    mesh refinements.
    /// 2. Partial-height quarter-tube inner bore (`z ∈ [0, 20 mm]`) yields exact `[+0.36, +0.36, 0] N`
    ///    with zero spill past `z = 20 mm`.
    /// 3. Partial-height curved opposite-skin support (`z ∈ [0, 20 mm]`) clamps zero nodes above
    ///    `z = 20 mm` (both with and without analytic cylinder metadata).
    /// 4. Split-seam curved rim pressure on a half-disk (`R = 20 mm, t = 1 mm, p = 1 MPa`) yields
    ///    exact `[0, −40, 0] N` with zero lateral bias.
    #[test]
    fn curved_opposite_skin_pressure_seam_and_partial_support_masks() {
        let (r_out, r_in, h, t) = (0.020, 0.018, 0.040, 0.002);

        // 1. Split-seam half-pipe inner pressure across refinements.
        let hp = split_pipe_geometry(r_out, r_in, h, std::f64::consts::PI, 0.2, h, 48, true);
        let hp_exact = [0.0, 1000.0 * 2.0 * r_in * h, 0.0]; // [0, 1.44, 0] N
        for size in [0.010, 0.005, 0.002] {
            let mut job = crate::oracles::job(
                "b5-hp-inner",
                hp.clone(),
                crate::oracles::mesh(size),
                vec![crate::oracles::fixed("TopFix", &["TOP"])],
                vec![WireLoad::Pressure {
                    name: "InnerP".into(),
                    face_refs: Vec::new(),
                    face_names: vec!["INNER_1".into(), "INNER_2".into()],
                    pressure_pa: 1000.0,
                }],
            );
            job.material = crate::steel_no_poisson();
            job.material.poisson = 0.3;
            job.shell = Some(WireShellSection { face_names: vec!["OUTER_1".into(), "OUTER_2".into()], thickness_m: t, offset: 0.5 });
            let out = solve(&job).expect("split-seam half-pipe solves");
            let f = out.summary.applied_force_n;
            assert!(vec3_norm(sub(f, hp_exact)) < 1e-6, "size={size}: F={f:?} vs {hp_exact:?}");
            assert!(out.summary.equilibrium_error_rel < 1e-9, "size={size}: eq {}", out.summary.equilibrium_error_rel);
            assert!(out.summary.moment_equilibrium_error_rel.unwrap() < 1e-9);
        }

        // 2. Partial-height quarter-tube inner pressure (z in [0, 20 mm], 90 deg arc).
        let qt = split_pipe_geometry(r_out, r_in, h, std::f64::consts::FRAC_PI_2, 0.35, 0.020, 24, true);
        let qt_exact = [1000.0 * r_in * 0.020, 1000.0 * r_in * 0.020, 0.0]; // [0.36, 0.36, 0] N
        for size in [0.010, 0.005, 0.002] {
            let mut job = crate::oracles::job(
                "b5-qtube",
                qt.clone(),
                crate::oracles::mesh(size),
                vec![crate::oracles::fixed("TopFix", &["TOP"])],
                vec![WireLoad::Pressure {
                    name: "BotBoreP".into(),
                    face_refs: Vec::new(),
                    face_names: vec!["INNER_1".into(), "INNER_2".into()],
                    pressure_pa: 1000.0,
                }],
            );
            job.material = crate::steel_no_poisson();
            job.shell = Some(WireShellSection { face_names: vec!["OUTER_1".into(), "OUTER_2".into()], thickness_m: t, offset: 0.5 });
            let out = solve(&job).expect("partial quarter-tube solves");
            let f = out.summary.applied_force_n;
            assert!(vec3_norm(sub(f, qt_exact)) < 1e-6, "size={size}: F={f:?} vs {qt_exact:?}");
            assert!(out.summary.equilibrium_error_rel < 1e-9);
        }

        // 3. Partial-height curved support mask (z <= 20 mm) with and without analytic cylinder.
        for with_analytic in [true, false] {
            let tube = split_pipe_geometry(r_out, r_in, h, std::f64::consts::PI, 0.2, 0.020, 36, with_analytic);
            let mut job = crate::oracles::job(
                "b5-tube-fix",
                tube,
                crate::oracles::mesh(0.002),
                vec![crate::oracles::fixed("BotBoreFix", &["INNER_1", "INNER_2"])],
                vec![WireLoad::ForceOnFaces {
                    name: "TopPull".into(),
                    face_refs: Vec::new(),
                    face_names: vec!["TOP".into()],
                    force_n: [0.0, 10.0, 0.0],
                }],
            );
            job.material = crate::steel_no_poisson();
            job.material.poisson = 0.3;
            job.shell = Some(WireShellSection { face_names: vec!["OUTER_1".into(), "OUTER_2".into()], thickness_m: t, offset: 0.5 });
            let sh = validate_shell(&job).expect("valid");
            let built = build_model(&job, sh, &mut no_progress()).expect("built");
            let eps = 1e-7;
            let shell_normals = built.mesh.edge_and_node_normals();
            let locator = FaceLocator { g: &job.geometry, mesh: &built.mesh, thickness: t, offset: sh.offset, shell_normals: &shell_normals, eps };
            let mut held: BTreeSet<u32> = BTreeSet::new();
            for (fid, lbl) in [(2u32, "INNER_1"), (3u32, "INNER_2")] {
                held.extend(locator.locate("BotBoreFix", fid, lbl).expect("located").nodes);
            }
            assert!(!held.is_empty(), "analytic={with_analytic}: held set must not be empty");
            let above: usize = held.iter().filter(|&&i| built.mesh.points[i as usize][2] > 0.020 + 1e-6).count();
            assert_eq!(above, 0, "analytic={with_analytic}: {above} nodes clamped above z = 20 mm");
            let missed: usize = (0u32..).zip(&built.mesh.points).filter(|(_, p)| p[2] <= 0.020 - 1e-6).filter(|(i, _)| !held.contains(i)).count();
            assert_eq!(missed, 0, "analytic={with_analytic}: {missed} interior nodes below z = 20 mm were missed");
            // Single-face seam isolation: INNER_1 alone (theta <= 35 deg, z <= 20 mm) must neither
            // leak past the seam into INNER_2 nor miss interior nodes inside its own arc.
            let seam_rad = std::f64::consts::PI * 7.0 / 36.0;
            let held_1: BTreeSet<u32> = locator.locate("BotBoreFix1", 2, "INNER_1").expect("located INNER_1").nodes.into_iter().collect();
            let seam_over: usize = held_1
                .iter()
                .filter(|&&i| {
                    let p = built.mesh.points[i as usize];
                    p[2] > 0.020 + 1e-6 || p[1].atan2(p[0]) > seam_rad + 1e-3
                })
                .count();
            assert_eq!(seam_over, 0, "analytic={with_analytic}: INNER_1 alone overconstrained {seam_over} nodes");
            let seam_missed: usize = (0u32..)
                .zip(&built.mesh.points)
                .filter(|(_, p)| p[2] <= 0.020 - 1e-6 && p[1].atan2(p[0]) <= seam_rad - 1e-3)
                .filter(|(i, _)| !held_1.contains(i))
                .count();
            assert_eq!(seam_missed, 0, "analytic={with_analytic}: INNER_1 alone missed {seam_missed} nodes");
            let out = solve(&job).expect("partial curved support solves");
            assert!(out.summary.equilibrium_error_rel < 1e-9);
            assert!(out.summary.moment_equilibrium_error_rel.unwrap() < 1e-9);
        }

        // 4. Split-seam curved rim pressure on a half-disk (R = 20 mm, t = 1 mm, p = 1 MPa -> -40 N).
        let washer = split_pipe_geometry(0.020, 0.017, 0.001, std::f64::consts::PI, 0.2, 0.001, 48, true);
        let mut rim_job = crate::oracles::job(
            "b5-washer-rim",
            washer,
            crate::oracles::mesh(0.005),
            vec![crate::oracles::fixed("CutFix", &["CUT0", "CUT1"])],
            vec![WireLoad::Pressure {
                name: "RimP".into(),
                face_refs: Vec::new(),
                face_names: vec!["OUTER_1".into(), "OUTER_2".into()],
                pressure_pa: 1e6,
            }],
        );
        rim_job.material = crate::steel_no_poisson();
        rim_job.material.poisson = 0.3;
        rim_job.shell = Some(WireShellSection { face_names: vec!["TOP".into()], thickness_m: 0.001, offset: 0.5 });
        let rim_out = solve(&rim_job).expect("split-seam rim pressure solves");
        assert!(vec3_norm(sub(rim_out.summary.applied_force_n, [0.0, -40.0, 0.0])) < 1e-9, "{:?}", rim_out.summary.applied_force_n);
        assert!(rim_out.summary.equilibrium_error_rel < 1e-9);
    }
}
