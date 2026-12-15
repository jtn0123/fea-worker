//! Phase 3C `fea-worker suggest-ties <dir>`: find the face pairs of separate bodies that touch,
//! as candidate bonded ties.
//!
//! Reads `<dir>/suggest_request.json` ([`WireSuggestTiesRequest`]) and atomically writes
//! `<dir>/suggestions.json` ([`WireSuggestTiesResponse`]); a failure is written to
//! `<dir>/error.json` ([`fx_sim_wire::WireError`]) instead.
//!
//! For every pair of bodies and every pair of their faces whose boxes (grown by the tolerance)
//! meet:
//! 1. **Exact analytic match** when both faces carry an analytic surface: two planes facing each
//!    other (`n_a · n_b ≤ −1 + 10⁻³`) no further apart than the tolerance; two cylinders with
//!    parallel axes no further apart than the tolerance, radii within the tolerance and opposite
//!    sides (a shaft in a bore); two concentric spheres of equal radius on opposite sides; two
//!    cones of one apex, axis and half angle on opposite sides. The gap is the analytic offset.
//! 2. **Mesh proximity** (`exact: false`) when either face has no analytic surface (or a torus):
//!    tessellation points within the tolerance of the other face whose triangle normals face each
//!    other (`n_a · n_b < −0.7`). The gap is the largest such distance.
//!
//! Either way the touching area is measured: the smaller face is sampled on a fine barycentric
//! grid and each sample counts when it lies within the tolerance (plus each face's chord sag
//! from its analytic surface) of the other face, facing it. A pair is suggested only when this
//! overlap exceeds [`MIN_OVERLAP_M2`]. The smaller face becomes the secondary side (on equal
//! areas, the face of the finer body mesh), as the mortar tie wants it.

use std::path::Path;

use fx_sim_wire::{
    PROTOCOL_VERSION, WireAnalyticSurface, WireBody, WireFaceRef, WireSuggestTiesRequest, WireSuggestTiesResponse,
    WireTieSuggestion,
};

use crate::errors::WorkerError;
use crate::supports::{cross, dot, sub};
use crate::write_atomic;

/// Request file name inside the folder.
pub const REQUEST_FILE: &str = "suggest_request.json";
/// Response file name inside the folder.
pub const RESPONSE_FILE: &str = "suggestions.json";
/// Failure file name inside the folder.
pub const ERROR_FILE: &str = "error.json";

/// Smallest touching area (m²) reported as a suggestion.
pub const MIN_OVERLAP_M2: f64 = 1e-10;

/// Two directions are opposite when `a · b ≤ −1 + PARALLEL_EPS`, parallel when `|a · b| ≥ 1 − PARALLEL_EPS`.
const PARALLEL_EPS: f64 = 1e-3;

/// Mesh-proximity faces must face each other at least this much (`n_a · n_b` below it).
const FACING_DOT: f64 = -0.7;

/// Cone half angles closer than this (rad) are one cone.
const CONE_ANGLE_EPS: f64 = 1e-3;

/// Samples aimed at per sampled face (the barycentric grid of each triangle is sized from it).
const TARGET_SAMPLES: f64 = 4096.0;

/// Most grid divisions of one triangle edge.
const MAX_DIVISIONS: usize = 64;

/// One face of one body: its triangles and what the search needs of them.
struct FaceData<'a> {
    name: &'a str,
    analytic: Option<WireAnalyticSurface>,
    tris: Vec<Tri>,
    area: f64,
    lo: [f64; 3],
    hi: [f64; 3],
    /// Largest distance of the tessellation from the analytic surface (0 without one).
    sag: f64,
    /// Mean tessellation edge length (a proxy of how finely the face is described).
    mean_edge: f64,
}

#[derive(Clone, Copy)]
struct Tri {
    p: [[f64; 3]; 3],
    normal: [f64; 3],
    area: f64,
    lo: [f64; 3],
    hi: [f64; 3],
}

fn norm(a: [f64; 3]) -> f64 {
    dot(a, a).sqrt()
}

fn unit(a: [f64; 3]) -> Option<[f64; 3]> {
    let n = norm(a);
    (n.is_finite() && n > 0.0).then(|| a.map(|c| c / n))
}

fn add_scaled(a: [f64; 3], b: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] + s * b[0], a[1] + s * b[1], a[2] + s * b[2]]
}

fn boxes_meet(alo: [f64; 3], ahi: [f64; 3], blo: [f64; 3], bhi: [f64; 3], grow: f64) -> bool {
    (0..3).all(|k| alo[k] - grow <= bhi[k] && blo[k] - grow <= ahi[k])
}

impl Tri {
    fn new(p: [[f64; 3]; 3]) -> Self {
        let c = cross(sub(p[1], p[0]), sub(p[2], p[0]));
        let twice = norm(c);
        let normal = if twice > 0.0 { c.map(|x| x / twice) } else { [0.0; 3] };
        let mut lo = p[0];
        let mut hi = p[0];
        for q in &p[1..] {
            for k in 0..3 {
                lo[k] = lo[k].min(q[k]);
                hi[k] = hi[k].max(q[k]);
            }
        }
        Tri { p, normal, area: 0.5 * twice, lo, hi }
    }

    /// Squared distance from `q` to the triangle (C. Ericson, *Real-Time Collision Detection*,
    /// 2005, §5.1.5, closest point by Voronoi regions).
    fn dist2(&self, q: [f64; 3]) -> f64 {
        let [a, b, c] = self.p;
        let ab = sub(b, a);
        let ac = sub(c, a);
        let ap = sub(q, a);
        let d1 = dot(ab, ap);
        let d2 = dot(ac, ap);
        let closest = if d1 <= 0.0 && d2 <= 0.0 {
            a
        } else {
            let bp = sub(q, b);
            let d3 = dot(ab, bp);
            let d4 = dot(ac, bp);
            if d3 >= 0.0 && d4 <= d3 {
                b
            } else {
                let vc = d1 * d4 - d3 * d2;
                if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
                    add_scaled(a, ab, d1 / (d1 - d3))
                } else {
                    let cp = sub(q, c);
                    let d5 = dot(ab, cp);
                    let d6 = dot(ac, cp);
                    if d6 >= 0.0 && d5 <= d6 {
                        c
                    } else {
                        let vb = d5 * d2 - d1 * d6;
                        if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
                            add_scaled(a, ac, d2 / (d2 - d6))
                        } else {
                            let va = d3 * d6 - d5 * d4;
                            if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
                                add_scaled(b, sub(c, b), (d4 - d3) / ((d4 - d3) + (d5 - d6)))
                            } else {
                                let denom = va + vb + vc;
                                if denom.abs() <= f64::MIN_POSITIVE {
                                    a
                                } else {
                                    let v = vb / denom;
                                    let w = vc / denom;
                                    add_scaled(add_scaled(a, ab, v), ac, w)
                                }
                            }
                        }
                    }
                }
            }
        };
        let d = sub(q, closest);
        dot(d, d)
    }
}

/// Distance of `q` from an analytic surface (`None` for a torus, which is not matched).
fn surface_distance(s: &WireAnalyticSurface, q: [f64; 3]) -> Option<f64> {
    match *s {
        WireAnalyticSurface::Plane { point_m, normal } => unit(normal).map(|n| dot(sub(q, point_m), n).abs()),
        WireAnalyticSurface::Cylinder { origin_m, axis, radius_m } => {
            unit(axis).map(|a| (radial(sub(q, origin_m), a).1 - radius_m).abs())
        }
        WireAnalyticSurface::Sphere { center_m, radius_m } => Some((norm(sub(q, center_m)) - radius_m).abs()),
        WireAnalyticSurface::Cone { apex_m, axis, half_angle_rad } => unit(axis).map(|a| {
            // Distance from the cone's generator line in the meridian plane of `q`.
            let v = sub(q, apex_m);
            let (_, r) = radial(v, a);
            let h = dot(v, a);
            (r * half_angle_rad.cos() - h * half_angle_rad.sin()).abs()
        }),
        WireAnalyticSurface::Torus { .. } => None,
    }
}

/// The part of `v` normal to the unit `axis`, and its length.
fn radial(v: [f64; 3], axis: [f64; 3]) -> ([f64; 3], f64) {
    let r = add_scaled(v, axis, -dot(v, axis));
    (r, norm(r))
}

/// The outward side of a curved face: `+1` when its triangle normals point away from the axis or
/// centre (a shaft, a ball), `−1` when they point towards it (a bore, a socket), `0` when unclear.
fn curved_side(face: &FaceData<'_>, centre: [f64; 3], axis: Option<[f64; 3]>) -> f64 {
    let mut s = 0.0;
    for t in &face.tris {
        let c = centroid(&t.p);
        let v = sub(c, centre);
        let out = match axis {
            Some(a) => radial(v, a).0,
            None => v,
        };
        if let Some(u) = unit(out) {
            s += t.area * dot(t.normal, u);
        }
    }
    if s > 0.0 {
        1.0
    } else if s < 0.0 {
        -1.0
    } else {
        0.0
    }
}

fn centroid(p: &[[f64; 3]; 3]) -> [f64; 3] {
    [0, 1, 2].map(|k| (p[0][k] + p[1][k] + p[2][k]) / 3.0)
}

/// Faces of `body`, with their triangles, boxes, areas and chord sag.
fn faces_of(body: &WireBody) -> Result<Vec<FaceData<'_>>, WorkerError> {
    let g = &body.geometry;
    if g.tri_face.len() != g.triangles.len() {
        return Err(WorkerError::invalid(
            Some(&body.id),
            format!("{} triangles but {} triangle face tags", g.triangles.len(), g.tri_face.len()),
        ));
    }
    let mut faces: Vec<FaceData<'_>> = g
        .faces
        .iter()
        .map(|f| FaceData {
            name: &f.persistent_name,
            analytic: f.analytic,
            tris: Vec::new(),
            area: 0.0,
            lo: [f64::INFINITY; 3],
            hi: [f64::NEG_INFINITY; 3],
            sag: 0.0,
            mean_edge: 0.0,
        })
        .collect();
    for (t, &fid) in g.triangles.iter().zip(&g.tri_face) {
        let vertex = |i: u32| -> Result<[f64; 3], WorkerError> {
            g.positions_m.get(i as usize).copied().filter(|p| p.iter().all(|c| c.is_finite())).ok_or_else(|| {
                WorkerError::invalid(Some(&body.id), format!("triangle vertex {i} is missing or not a finite point"))
            })
        };
        let face = faces.get_mut(fid as usize).ok_or_else(|| {
            WorkerError::invalid(Some(&body.id), format!("triangle face tag {fid} names no face"))
        })?;
        let tri = Tri::new([vertex(t[0])?, vertex(t[1])?, vertex(t[2])?]);
        for k in 0..3 {
            face.lo[k] = face.lo[k].min(tri.lo[k]);
            face.hi[k] = face.hi[k].max(tri.hi[k]);
        }
        face.area += tri.area;
        face.tris.push(tri);
    }
    for (face, wire) in faces.iter_mut().zip(&g.faces) {
        let mut edges = 0.0;
        for t in &face.tris {
            for k in 0..3 {
                let (a, b) = (t.p[k], t.p[(k + 1) % 3]);
                edges += norm(sub(b, a));
                if let Some(s) = &face.analytic {
                    let mid = [0, 1, 2].map(|c| 0.5 * (a[c] + b[c]));
                    face.sag = face.sag.max(surface_distance(s, mid).unwrap_or(0.0));
                }
            }
            if let Some(s) = &face.analytic {
                face.sag = face.sag.max(surface_distance(s, centroid(&t.p)).unwrap_or(0.0));
            }
        }
        if !face.tris.is_empty() {
            face.mean_edge = edges / (3 * face.tris.len()) as f64;
        }
        // The CAD area, when known, is the face's true size.
        if let Some(a) = wire.cad_area_m2.filter(|a| a.is_finite() && *a > 0.0) {
            face.area = a;
        }
    }
    Ok(faces)
}

/// The analytic contact of two faces: `Some(Some(gap))` when they lie on one surface (within
/// `tol`) from opposite sides, `Some(None)` when both are analytic but do not match, `None` when
/// either is not analytic (the mesh-proximity fallback decides).
fn analytic_gap(a: &FaceData<'_>, b: &FaceData<'_>, tol: f64) -> Option<Option<f64>> {
    use WireAnalyticSurface as S;
    let (sa, sb) = match (a.analytic, b.analytic) {
        (Some(S::Torus { .. }), _) | (_, Some(S::Torus { .. })) | (None, _) | (_, None) => return None,
        (Some(x), Some(y)) => (x, y),
    };
    let gap = match (sa, sb) {
        (S::Plane { point_m: pa, normal: na }, S::Plane { point_m: pb, normal: nb }) => {
            let (Some(na), Some(nb)) = (unit(na), unit(nb)) else { return Some(None) };
            if dot(na, nb) > -1.0 + PARALLEL_EPS {
                return Some(None);
            }
            let offset = dot(sub(pb, pa), na).abs();
            (offset <= tol).then_some(offset)
        }
        (S::Cylinder { origin_m: oa, axis: aa, radius_m: ra }, S::Cylinder { origin_m: ob, axis: ab, radius_m: rb }) => {
            let (Some(aa), Some(ab)) = (unit(aa), unit(ab)) else { return Some(None) };
            if dot(aa, ab).abs() < 1.0 - PARALLEL_EPS {
                return Some(None);
            }
            let axis_distance = radial(sub(ob, oa), aa).1;
            let dr = (ra - rb).abs();
            let opposite = curved_side(a, oa, Some(aa)) * curved_side(b, ob, Some(ab)) < 0.0;
            (axis_distance <= tol && dr <= tol && opposite).then_some(dr + axis_distance)
        }
        (S::Sphere { center_m: ca, radius_m: ra }, S::Sphere { center_m: cb, radius_m: rb }) => {
            let centre_distance = norm(sub(cb, ca));
            let dr = (ra - rb).abs();
            let opposite = curved_side(a, ca, None) * curved_side(b, cb, None) < 0.0;
            (centre_distance <= tol && dr <= tol && opposite).then_some(dr + centre_distance)
        }
        (
            S::Cone { apex_m: pa, axis: aa, half_angle_rad: ha },
            S::Cone { apex_m: pb, axis: ab, half_angle_rad: hb },
        ) => {
            let (Some(aa), Some(ab)) = (unit(aa), unit(ab)) else { return Some(None) };
            if dot(aa, ab) < 1.0 - PARALLEL_EPS {
                return Some(None);
            }
            let apex_distance = norm(sub(pb, pa));
            let opposite = curved_side(a, pa, Some(aa)) * curved_side(b, pb, Some(ab)) < 0.0;
            (apex_distance <= tol && (ha - hb).abs() <= CONE_ANGLE_EPS && opposite).then_some(apex_distance)
        }
        _ => None,
    };
    Some(gap)
}

/// Touching area of `small` against `big`, sampled on `small`, and the largest sample distance.
/// A sample counts when `big` lies within `reach` of it and the two triangle normals face each
/// other.
fn overlap(small: &FaceData<'_>, big: &FaceData<'_>, reach: f64) -> (f64, f64) {
    if small.area <= 0.0 {
        return (0.0, 0.0);
    }
    let mut covered = 0.0;
    let mut max_gap: f64 = 0.0;
    let total: f64 = small.tris.iter().map(|t| t.area).sum();
    for t in &small.tris {
        if t.area <= 0.0 || !boxes_meet(t.lo, t.hi, big.lo, big.hi, reach) {
            continue;
        }
        let share = if total > 0.0 { t.area / total } else { 0.0 };
        let n = ((TARGET_SAMPLES * share).sqrt().ceil() as usize).clamp(1, MAX_DIVISIONS);
        // `n²` sub-triangles of equal area: `n(n+1)/2` upright with centroids at barycentric
        // `((i+1/3)/n, (j+1/3)/n)` and `n(n−1)/2` inverted at `((i+2/3)/n, (j+2/3)/n)`.
        let piece = t.area / (n * n) as f64;
        let mut sample = |u: f64, v: f64| {
            let q = add_scaled(add_scaled(t.p[0], sub(t.p[1], t.p[0]), u), sub(t.p[2], t.p[0]), v);
            let mut best = f64::INFINITY;
            let mut facing = false;
            for o in &big.tris {
                if !boxes_meet(o.lo, o.hi, [q[0], q[1], q[2]], [q[0], q[1], q[2]], reach) {
                    continue;
                }
                let d2 = o.dist2(q);
                if d2 < best {
                    best = d2;
                    facing = dot(t.normal, o.normal) < FACING_DOT;
                }
            }
            let d = best.sqrt();
            if d <= reach && facing {
                covered += piece;
                max_gap = max_gap.max(d);
            }
        };
        let nf = n as f64;
        for i in 0..n {
            for j in 0..n - i {
                sample((i as f64 + 1.0 / 3.0) / nf, (j as f64 + 1.0 / 3.0) / nf);
                if i + j + 1 < n {
                    sample((i as f64 + 2.0 / 3.0) / nf, (j as f64 + 2.0 / 3.0) / nf);
                }
            }
        }
    }
    // The sampled tessellation area may differ slightly from the CAD area: scale to it.
    let scale = if total > 0.0 { small.area / total } else { 1.0 };
    (covered * scale, max_gap)
}

/// Suggested ties between the bodies of `req`.
pub fn suggest_ties(req: &WireSuggestTiesRequest) -> Result<WireSuggestTiesResponse, WorkerError> {
    if req.protocol_version != PROTOCOL_VERSION {
        return Err(WorkerError::ProtocolMismatch(req.protocol_version));
    }
    let tol = req.tolerance_m;
    if !(tol.is_finite() && tol > 0.0) {
        return Err(WorkerError::invalid(Some("tolerance_m"), format!("the tolerance must be a finite length > 0 m, got {tol}")));
    }
    let bodies: Vec<Vec<FaceData<'_>>> = req.bodies.iter().map(faces_of).collect::<Result<_, _>>()?;
    let fineness = |b: usize| req.bodies.get(b).and_then(|body| body.mesh.as_ref()).and_then(|m| m.target_size_m);
    let mut suggestions = Vec::new();
    for (i, faces_i) in bodies.iter().enumerate() {
        for (j, faces_j) in bodies.iter().enumerate().skip(i + 1) {
            for fa in faces_i {
                for fb in faces_j {
                    if fa.tris.is_empty() || fb.tris.is_empty() {
                        continue;
                    }
                    if !boxes_meet(fa.lo, fa.hi, fb.lo, fb.hi, tol + fa.sag + fb.sag) {
                        continue;
                    }
                    let (exact, gap) = match analytic_gap(fa, fb, tol) {
                        Some(Some(gap)) => (true, Some(gap)),
                        Some(None) => continue,
                        None => (false, None),
                    };
                    // The smaller face is the secondary side (on equal areas, the finer mesh).
                    let equal = (fa.area - fb.area).abs() <= 1e-9 * fa.area.max(fb.area);
                    let a_secondary = if equal {
                        match (fineness(i), fineness(j)) {
                            (Some(hi), Some(hj)) if hi != hj => hi < hj,
                            (Some(_), None) => true,
                            (None, Some(_)) => false,
                            _ => fa.mean_edge < fb.mean_edge,
                        }
                    } else {
                        fa.area < fb.area
                    };
                    let ((sec, sb), (main, mb)) = if a_secondary { ((fa, i), (fb, j)) } else { ((fb, j), (fa, i)) };
                    let reach = tol + fa.sag + fb.sag;
                    let (area, sampled_gap) = overlap(sec, main, reach);
                    if area.is_nan() || area <= MIN_OVERLAP_M2 {
                        continue;
                    }
                    let body_ref = |b: usize, f: &FaceData<'_>| WireFaceRef { body: b as u32, face: f.name.to_string() };
                    let body_id = |b: usize| req.bodies.get(b).map(|x| x.id.clone()).unwrap_or_default();
                    suggestions.push(WireTieSuggestion {
                        main: body_ref(mb, main),
                        secondary: body_ref(sb, sec),
                        main_body_id: body_id(mb),
                        secondary_body_id: body_id(sb),
                        gap_m: gap.unwrap_or(sampled_gap),
                        overlap_area_m2: area,
                        exact,
                    });
                }
            }
        }
    }
    Ok(WireSuggestTiesResponse { protocol_version: PROTOCOL_VERSION, suggestions })
}

/// `fea-worker suggest-ties <dir>`: `<dir>/suggest_request.json` to `<dir>/suggestions.json`.
pub fn run_suggest_folder(dir: &Path) -> Result<WireSuggestTiesResponse, WorkerError> {
    let bytes = std::fs::read(dir.join(REQUEST_FILE))?;
    // Check the protocol before the full decode, as `run` does.
    let raw: serde_json::Value = serde_json::from_slice(&bytes)?;
    match raw.get("protocol_version").and_then(serde_json::Value::as_u64) {
        Some(v) if v == u64::from(PROTOCOL_VERSION) => {}
        Some(v) => return Err(WorkerError::ProtocolMismatch(u32::try_from(v).unwrap_or(u32::MAX))),
        None => return Err(WorkerError::invalid(Some(REQUEST_FILE), "protocol_version is missing")),
    }
    let req: WireSuggestTiesRequest = serde_json::from_value(raw)?;
    let response = suggest_ties(&req)?;
    let out = serde_json::to_vec_pretty(&response).map_err(|e| WorkerError::Internal(e.to_string()))?;
    write_atomic(&dir.join(RESPONSE_FILE), &out)?;
    Ok(response)
}

/// The `suggest-ties` command line: exits 0 with `suggestions.json` written, 1 with `error.json`
/// written, 2 on a usage error. Stdout stays empty: the folder is the record.
pub fn suggest_ties_command(args: &[String]) -> ! {
    let Some(dir) = args.get(2).map(std::path::PathBuf::from) else {
        eprintln!("usage: fea-worker suggest-ties <dir>");
        std::process::exit(2);
    };
    // Stale results of an earlier attempt must not outlive this one.
    let _ = std::fs::remove_file(dir.join(ERROR_FILE));
    let _ = std::fs::remove_file(dir.join(RESPONSE_FILE));
    match run_suggest_folder(&dir) {
        Ok(_) => std::process::exit(0),
        Err(e) => {
            let wire = e.to_wire();
            let written = serde_json::to_vec_pretty(&wire)
                .map_err(std::io::Error::other)
                .and_then(|bytes| write_atomic(&dir.join(ERROR_FILE), &bytes));
            if let Err(w) = written {
                eprintln!("fea-worker: could not write {ERROR_FILE}: {w}");
            }
            eprintln!("fea-worker: error: {}", wire.message);
            std::process::exit(1);
        }
    }
}

/// A 10 mm steel cube moved by `offset_mm`.
fn block(id: &str, offset_mm: [f64; 3]) -> WireBody {
    crate::tied::box_body(id, [10.0; 3], offset_mm, crate::steel(), None)
}

/// Two 10 mm cubes touching at x = 10 mm and a third 10 mm clear of them.
pub fn three_blocks() -> WireSuggestTiesRequest {
    WireSuggestTiesRequest {
        protocol_version: PROTOCOL_VERSION,
        bodies: vec![block("A", [0.0, 0.0, 0.0]), block("B", [10.0, 0.0, 0.0]), block("C", [30.0, 0.0, 0.0])],
        tolerance_m: 1e-4,
    }
}

/// Self-test (Gate 8) of [`three_blocks`]: one suggestion, the touching pair, exact, no gap and
/// the full `100 mm²` face as the overlap.
pub fn self_test_checks() -> crate::oracles::OracleResult<Vec<crate::oracles::Check>> {
    use crate::oracles::Check;
    let res = suggest_ties(&three_blocks())?;
    let first = res.suggestions.first().ok_or("suggest-ties found no touching pair")?;
    let mut pair = [(first.main.body, first.main.face.as_str()), (first.secondary.body, first.secondary.face.as_str())];
    pair.sort();
    let yes = |b: bool| if b { 1.0 } else { 0.0 };
    Ok(vec![
        Check::new("suggest-ties suggestions (touching pair only)", res.suggestions.len() as f64, 1.0, 0.0),
        Check::new("suggest-ties pair is A::X_MAX / B::X_MIN, exact (1 = yes)", yes(pair == [(0, "X_MAX"), (1, "X_MIN")] && first.exact), 1.0, 0.0),
        Check::at_most("suggest-ties gap (m)", first.gap_m, 1e-9),
        Check::new("suggest-ties overlap area (m²)", first.overlap_area_m2, 1e-4, 1e-3),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{build_box_geometry_mm, steel, translate_geometry};
    use fx_sim_wire::mm_to_m;

    #[test]
    fn only_the_touching_pair_is_suggested_exactly() {
        let res = suggest_ties(&three_blocks()).expect("suggest");
        println!("{res:#?}");
        assert_eq!(res.suggestions.len(), 1, "{res:#?}");
        let s = &res.suggestions[0];
        let mut pair = [(s.main.body, s.main.face.as_str()), (s.secondary.body, s.secondary.face.as_str())];
        pair.sort();
        assert_eq!(pair, [(0, "X_MAX"), (1, "X_MIN")]);
        assert!(s.exact);
        assert!(s.gap_m < 1e-9, "gap {}", s.gap_m);
        assert!((s.overlap_area_m2 - 1e-4).abs() < 1e-4 * 1e-3, "overlap {}", s.overlap_area_m2);
        assert_eq!(s.main_body_id, if s.main.body == 0 { "A" } else { "B" });
    }

    #[test]
    fn partial_overlap_is_measured_and_the_smaller_face_is_secondary() {
        // A 10 mm cube (y, z in 0..10 mm) against a 20 mm cube at x = 10 mm spanning y in
        // 5..25 mm and z in 0..20 mm: they share half of the small cube's X_MAX face.
        let big = WireBody {
            id: "Big".into(),
            geometry: translate_geometry(build_box_geometry_mm(20.0, 20.0, 20.0), mm_to_m([10.0, 5.0, 0.0])),
            material: steel(),
            mesh: None,
            shell: None,
        };
        let req = WireSuggestTiesRequest {
            protocol_version: PROTOCOL_VERSION,
            bodies: vec![block("Cube", [0.0, 0.0, 0.0]), big],
            tolerance_m: 1e-4,
        };
        let res = suggest_ties(&req).expect("suggest");
        assert_eq!(res.suggestions.len(), 1, "{res:#?}");
        let s = &res.suggestions[0];
        assert_eq!(s.secondary, WireFaceRef { body: 0, face: "X_MAX".into() });
        assert_eq!(s.main, WireFaceRef { body: 1, face: "X_MIN".into() });
        // Shared patch: y in 5..10 mm, z in 0..10 mm = 50 mm².
        let expected = 50e-6;
        assert!((s.overlap_area_m2 - expected).abs() < 0.05 * expected, "overlap {}", s.overlap_area_m2);
    }

    #[test]
    fn a_shaft_in_a_bore_is_an_exact_cylinder_pair() {
        use crate::oracles::{ring_mm, solid_cylinder_mm};
        let body = |id: &str, geometry| WireBody { id: id.into(), geometry, material: steel(), mesh: None, shell: None };
        let req = WireSuggestTiesRequest {
            protocol_version: PROTOCOL_VERSION,
            bodies: vec![
                body("Shaft", solid_cylinder_mm(5.0, 10.0, 48)),
                body("Hub", ring_mm(5.0, 10.0, 10.0, 48, 0.0, 2.0 * std::f64::consts::PI)),
            ],
            tolerance_m: 1e-4,
        };
        let res = suggest_ties(&req).expect("suggest");
        assert_eq!(res.suggestions.len(), 1, "{res:#?}");
        let s = &res.suggestions[0];
        let mut pair = [(s.main.body, s.main.face.as_str()), (s.secondary.body, s.secondary.face.as_str())];
        pair.sort();
        assert_eq!(pair, [(0, "SIDE"), (1, "INNER_CYL")]);
        assert!(s.exact);
        assert!(s.gap_m < 1e-12, "gap {}", s.gap_m);
        let area = 2.0 * std::f64::consts::PI * 0.005 * 0.01;
        assert!((s.overlap_area_m2 - area).abs() < 1e-3 * area, "overlap {} vs {area}", s.overlap_area_m2);
    }

    #[test]
    fn faces_without_analytic_surfaces_fall_back_to_mesh_proximity() {
        let mut req = three_blocks();
        for body in &mut req.bodies {
            for f in &mut body.geometry.faces {
                f.analytic = None;
            }
        }
        let res = suggest_ties(&req).expect("suggest");
        assert_eq!(res.suggestions.len(), 1, "{res:#?}");
        let s = &res.suggestions[0];
        assert!(!s.exact);
        assert!(s.gap_m < 1e-9);
        assert!((s.overlap_area_m2 - 1e-4).abs() < 1e-7, "overlap {}", s.overlap_area_m2);
    }

    #[test]
    fn a_gap_wider_than_the_tolerance_is_not_suggested() {
        let req = WireSuggestTiesRequest {
            protocol_version: PROTOCOL_VERSION,
            bodies: vec![block("A", [0.0, 0.0, 0.0]), block("B", [10.2, 0.0, 0.0])],
            tolerance_m: 1e-4,
        };
        assert!(suggest_ties(&req).expect("suggest").suggestions.is_empty());
        let wide = WireSuggestTiesRequest { tolerance_m: 3e-4, ..req };
        let res = suggest_ties(&wide).expect("suggest");
        assert_eq!(res.suggestions.len(), 1);
        assert!((res.suggestions[0].gap_m - 2e-4).abs() < 1e-9);
    }

    #[test]
    fn bad_tolerance_and_protocol_are_refused() {
        let mut req = three_blocks();
        req.tolerance_m = f64::NAN;
        assert!(suggest_ties(&req).is_err());
        let mut req = three_blocks();
        req.protocol_version = PROTOCOL_VERSION + 1;
        assert!(matches!(suggest_ties(&req), Err(WorkerError::ProtocolMismatch(_))));
    }
}
