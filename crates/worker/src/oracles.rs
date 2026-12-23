//! Phase 2C analytical oracles: real supports and loads checked against closed-form mechanics.
//!
//! Each oracle builds a job, solves it with the FieldCraft backend and compares what the worker
//! reports with a textbook result. `fea-worker self-test` prints them (Gate 5) and the unit tests
//! assert each one.
//!
//! - **Cantilever**: tip deflection `F L³ / (3 E I) + F L / (κ G A)` (Euler–Bernoulli plus
//!   Timoshenko shear with Cowper's `κ = 10 (1 + ν) / (12 + 11 ν)` for a rectangle) and the
//!   bending stress `M c / I` at mid-span (S. P. Timoshenko, J. M. Gere, *Mechanics of
//!   Materials*; G. R. Cowper, J. Appl. Mech. 33(2):335, 1966).
//! - **Shaft torsion** by a remote moment: end twist `T L / (G J)` and surface von Mises
//!   `√3 T r / J`, `J = π r⁴ / 2`.
//! - **Symmetry parity**: a thick ring under internal pressure, solved whole and as a quarter with
//!   symmetry planes (axis-aligned and inclined), against the plane-strain Lamé solution.
//! - **Pinned ring**: a cylindrical support (radial = 0) and a frictionless support on the curved
//!   outer face, against the Lamé solution with `u_r(r_o) = 0`.
//! - **Spinning disk** (plane stress): centre stress `(3 + ν) / 8 ρ ω² R²` and rim displacement
//!   `(1 − ν) ρ ω² R³ / (4 E)` (Timoshenko & Goodier, *Theory of Elasticity*, §32).
//! - **Bearing load** on a bore with a fixed outer face: the applied force and equilibrium.

use std::collections::BTreeSet;
use std::f64::consts::PI;

use fx_sim_wire::{
    WireAnalysisType, WireAnalyticSurface, WireConstraint, WireFace, WireGeometry, WireJob, WireLimits, WireLoad, WireLocalMeshSize,
    WireMeshSettings, WireResultSummary, WireSurfaceField, mm_to_m,
};

use crate::{FieldCraftBackend, PROTOCOL_VERSION, SimBackend, build_box_geometry_mm, no_progress, steel, vec3_norm};

pub type OracleResult<T> = Result<T, Box<dyn std::error::Error>>;

/// An oracle: solves its jobs and returns its checks.
pub type Oracle = fn() -> OracleResult<Vec<Check>>;

/// One measured quantity against its analytical value (or an upper bound).
#[derive(Debug, Clone)]
pub struct Check {
    pub what: String,
    pub measured: f64,
    pub expected: f64,
    /// Allowed relative error; `None` makes `expected` a bound for `measured` (an upper bound
    /// unless `lower_bound`).
    pub tolerance: Option<f64>,
    /// With no tolerance: `expected` is a lower bound for `measured` instead of an upper one.
    pub lower_bound: bool,
}

impl Check {
    pub fn new(what: &str, measured: f64, expected: f64, tolerance: f64) -> Self {
        Check { what: what.into(), measured, expected, tolerance: Some(tolerance), lower_bound: false }
    }

    /// `measured` must not exceed `limit`.
    pub fn at_most(what: &str, measured: f64, limit: f64) -> Self {
        Check { what: what.into(), measured, expected: limit, tolerance: None, lower_bound: false }
    }

    /// `measured` must be at least `limit`.
    pub fn at_least(what: &str, measured: f64, limit: f64) -> Self {
        Check { what: what.into(), measured, expected: limit, tolerance: None, lower_bound: true }
    }

    pub fn rel_err(&self) -> f64 {
        ((self.measured - self.expected) / self.expected.abs().max(f64::MIN_POSITIVE)).abs()
    }

    pub fn passes(&self) -> bool {
        match self.tolerance {
            Some(tol) => self.rel_err().is_finite() && self.rel_err() <= tol,
            None if self.lower_bound => self.measured.is_finite() && self.measured >= self.expected,
            None => self.measured.is_finite() && self.measured <= self.expected,
        }
    }

    pub fn line(&self) -> String {
        let verdict = if self.passes() { "ok" } else { "FAIL" };
        match self.tolerance {
            Some(tol) => format!(
                "  {:<54} measured={:>13.6e} expected={:>13.6e} err={:>7.4}% (tol {:.1e}) {verdict}",
                self.what,
                self.measured,
                self.expected,
                self.rel_err() * 100.0,
                tol
            ),
            None => {
                let bound = if self.lower_bound { "at least" } else { "limit   " };
                format!("  {:<54} measured={:>13.6e} {bound}={:>13.6e} {verdict}", self.what, self.measured, self.expected)
            }
        }
    }
}

pub fn mesh(size_m: f64) -> WireMeshSettings {
    WireMeshSettings { target_size_m: Some(size_m), quadratic: true, max_tets: 400_000, layers_through_thickness: None, local_sizes: Vec::new() }
}

pub fn job(id: &str, geometry: WireGeometry, mesh: WireMeshSettings, constraints: Vec<WireConstraint>, loads: Vec<WireLoad>) -> WireJob {
    WireJob {
        protocol_version: PROTOCOL_VERSION,
        job_id: id.into(),
        study_id: id.into(),
        geometry,
        material: steel(),
        mesh,
        constraints,
        loads,
        limits: WireLimits::default(),
        export_volume_vtu: false,
        analysis: WireAnalysisType::Static,
        bodies: Vec::new(),
        ties: Vec::new(),
        contacts: Vec::new(),
        fatigue: None,
        shell: None,
    }
}

fn faces_of(names: &[&str]) -> Vec<String> {
    names.iter().map(|s| (*s).to_string()).collect()
}

pub fn fixed(name: &str, faces: &[&str]) -> WireConstraint {
    WireConstraint::Fixed { name: name.into(), face_refs: Vec::new(), face_names: faces_of(faces) }
}

pub fn roller(name: &str, faces: &[&str], values_m: [Option<f64>; 3]) -> WireConstraint {
    WireConstraint::Displacement { name: name.into(), face_refs: Vec::new(), face_names: faces_of(faces), values_m }
}

pub fn symmetry(name: &str, faces: &[&str]) -> WireConstraint {
    WireConstraint::Symmetry { name: name.into(), face_refs: Vec::new(), face_names: faces_of(faces), normal: None }
}

pub fn frictionless(name: &str, faces: &[&str]) -> WireConstraint {
    WireConstraint::Frictionless { name: name.into(), face_refs: Vec::new(), face_names: faces_of(faces) }
}

pub fn pin(name: &str, faces: &[&str], radial: Option<f64>, axial: Option<f64>, tangential: Option<f64>) -> WireConstraint {
    WireConstraint::Cylindrical {
        name: name.into(),
        face_refs: Vec::new(),
        face_names: faces_of(faces),
        origin_m: None,
        axis: None,
        radial_m: radial,
        axial_m: axial,
        tangential_m: tangential,
    }
}

pub fn solve(job: &WireJob) -> OracleResult<(WireResultSummary, WireSurfaceField)> {
    Ok(FieldCraftBackend.run_static(job, &mut no_progress())?)
}

fn rot_z(p: [f64; 3], angle: f64) -> [f64; 3] {
    let (s, c) = angle.sin_cos();
    [c * p[0] - s * p[1], s * p[0] + c * p[1], p[2]]
}

/// A thick ring sector about Z (radii `ri`, `ro`, height `h`, all mm) from angle `start` over
/// `sweep` (a full ring when `sweep` is 2π). Faces `INNER_CYL`, `OUTER_CYL`, `Z_MIN`, `Z_MAX` and,
/// for a sector, the cut planes `SIDE_A` (at `start`) and `SIDE_B` (at `start + sweep`).
pub fn ring_mm(ri: f64, ro: f64, h: f64, n_theta: usize, start: f64, sweep: f64) -> WireGeometry {
    let full = (sweep - 2.0 * PI).abs() < 1e-12;
    let per_ring = if full { n_theta } else { n_theta + 1 };
    let idx = |ring: usize, i: usize| (ring * per_ring + i % per_ring) as u32;
    let mut positions_m = Vec::new();
    for &(r, z) in &[(ri, 0.0), (ro, 0.0), (ri, h), (ro, h)] {
        for i in 0..per_ring {
            let th = start + sweep * i as f64 / n_theta as f64;
            positions_m.push(mm_to_m([r * th.cos(), r * th.sin(), z]));
        }
    }
    let mut triangles = Vec::new();
    let mut tri_face = Vec::new();
    for i in 0..n_theta {
        let j = i + 1;
        triangles.extend([[idx(0, i), idx(0, j), idx(1, j)], [idx(0, i), idx(1, j), idx(1, i)]]);
        tri_face.extend([2, 2]);
        triangles.extend([[idx(2, i), idx(3, j), idx(2, j)], [idx(2, i), idx(3, i), idx(3, j)]]);
        tri_face.extend([3, 3]);
        triangles.extend([[idx(1, i), idx(1, j), idx(3, j)], [idx(1, i), idx(3, j), idx(3, i)]]);
        tri_face.extend([1, 1]);
        triangles.extend([[idx(0, i), idx(2, j), idx(0, j)], [idx(0, i), idx(2, i), idx(2, j)]]);
        tri_face.extend([0, 0]);
    }
    let (rim, rom, hm) = (ri * 1e-3, ro * 1e-3, h * 1e-3);
    let annulus = sweep / 2.0 * (rom * rom - rim * rim);
    let cyl = |name: &str, r: f64| WireFace {
        persistent_name: name.into(),
        inferred: false,
        cad_area_m2: Some(sweep * r * hm),
        analytic: Some(WireAnalyticSurface::Cylinder { origin_m: [0.0; 3], axis: [0.0, 0.0, 1.0], radius_m: r }),
    };
    let plane = |name: &str, point_m: [f64; 3], normal: [f64; 3], area: f64| WireFace {
        persistent_name: name.into(),
        inferred: false,
        cad_area_m2: Some(area),
        analytic: Some(WireAnalyticSurface::Plane { point_m, normal }),
    };
    let mut faces = vec![
        cyl("INNER_CYL", rim),
        cyl("OUTER_CYL", rom),
        plane("Z_MIN", [0.0; 3], [0.0, 0.0, -1.0], annulus),
        plane("Z_MAX", [0.0, 0.0, hm], [0.0, 0.0, 1.0], annulus),
    ];
    if !full {
        let end = start + sweep;
        triangles.extend([[idx(0, 0), idx(1, 0), idx(3, 0)], [idx(0, 0), idx(3, 0), idx(2, 0)]]);
        tri_face.extend([4, 4]);
        triangles.extend([[idx(0, n_theta), idx(3, n_theta), idx(1, n_theta)], [idx(0, n_theta), idx(2, n_theta), idx(3, n_theta)]]);
        tri_face.extend([5, 5]);
        let side = (rom - rim) * hm;
        faces.push(plane("SIDE_A", [0.0; 3], [start.sin(), -start.cos(), 0.0], side));
        faces.push(plane("SIDE_B", [0.0; 3], [-end.sin(), end.cos(), 0.0], side));
    }
    WireGeometry { positions_m, triangles, tri_face, faces, cad_volume_m3: Some(annulus * hm), weld_distance_m: 1e-9 }
}

/// A solid cylinder about Z (radius `r`, length `l`, mm) with faces `SIDE`, `BOTTOM`, `TOP`.
pub fn solid_cylinder_mm(r: f64, l: f64, n_theta: usize) -> WireGeometry {
    let mut positions_m = vec![[0.0; 3], mm_to_m([0.0, 0.0, l])];
    let ring = |level: usize, i: usize| (2 + level * n_theta + i % n_theta) as u32;
    for z in [0.0, l] {
        for i in 0..n_theta {
            let th = 2.0 * PI * i as f64 / n_theta as f64;
            positions_m.push(mm_to_m([r * th.cos(), r * th.sin(), z]));
        }
    }
    let mut triangles = Vec::new();
    let mut tri_face = Vec::new();
    for i in 0..n_theta {
        let j = i + 1;
        triangles.extend([[ring(0, i), ring(0, j), ring(1, j)], [ring(0, i), ring(1, j), ring(1, i)]]);
        tri_face.extend([0, 0]);
        triangles.push([0, ring(0, j), ring(0, i)]);
        tri_face.push(1);
        triangles.push([1, ring(1, i), ring(1, j)]);
        tri_face.push(2);
    }
    let (rm, lm) = (r * 1e-3, l * 1e-3);
    let faces = vec![
        WireFace {
            persistent_name: "SIDE".into(),
            inferred: false,
            cad_area_m2: Some(2.0 * PI * rm * lm),
            analytic: Some(WireAnalyticSurface::Cylinder { origin_m: [0.0; 3], axis: [0.0, 0.0, 1.0], radius_m: rm }),
        },
        WireFace {
            persistent_name: "BOTTOM".into(),
            inferred: false,
            cad_area_m2: Some(PI * rm * rm),
            analytic: Some(WireAnalyticSurface::Plane { point_m: [0.0; 3], normal: [0.0, 0.0, -1.0] }),
        },
        WireFace {
            persistent_name: "TOP".into(),
            inferred: false,
            cad_area_m2: Some(PI * rm * rm),
            analytic: Some(WireAnalyticSurface::Plane { point_m: [0.0, 0.0, lm], normal: [0.0, 0.0, 1.0] }),
        },
    ];
    WireGeometry { positions_m, triangles, tri_face, faces, cad_volume_m3: Some(PI * rm * rm * lm), weld_distance_m: 1e-9 }
}

/// The box `[0, lx] × [0, ly] × [0, lz]` (mm) of [`build_box_geometry_mm`] (same face names,
/// order and analytic planes), with each face triangulated on a grid of about `spacing` mm, as a
/// CAD tessellation of a larger face is. Thin-wall sizing samples the wall thickness at these
/// vertices.
pub fn grid_box_mm(lx: f64, ly: f64, lz: f64, spacing: f64) -> WireGeometry {
    let lengths = [lx, ly, lz];
    let cells = lengths.map(|l| ((l / spacing).ceil() as usize).max(1));
    let mut index: std::collections::BTreeMap<[usize; 3], u32> = std::collections::BTreeMap::new();
    let mut positions_m = Vec::new();
    let mut vertex = |c: [usize; 3]| -> u32 {
        *index.entry(c).or_insert_with(|| {
            positions_m.push(mm_to_m(std::array::from_fn(|k| lengths[k] * c[k] as f64 / cells[k] as f64)));
            (positions_m.len() - 1) as u32
        })
    };
    // (fixed axis, at max?, u axis, v axis) with u × v the outward normal, in the face order
    // X_MIN, X_MAX, Y_MIN, Y_MAX, Z_MIN, Z_MAX.
    let sides = [(0, false, 2, 1), (0, true, 1, 2), (1, false, 0, 2), (1, true, 2, 0), (2, false, 1, 0), (2, true, 0, 1)];
    let mut triangles = Vec::new();
    let mut tri_face = Vec::new();
    for (face, &(fixed, at_max, u, v)) in sides.iter().enumerate() {
        let at = |i: usize, j: usize| {
            let mut c = [0usize; 3];
            c[fixed] = if at_max { cells[fixed] } else { 0 };
            c[u] = i;
            c[v] = j;
            c
        };
        for i in 0..cells[u] {
            for j in 0..cells[v] {
                let (a, b, c, d) = (vertex(at(i, j)), vertex(at(i + 1, j)), vertex(at(i + 1, j + 1)), vertex(at(i, j + 1)));
                triangles.extend([[a, b, c], [a, c, d]]);
                tri_face.extend([face as u32, face as u32]);
            }
        }
    }
    let coarse = build_box_geometry_mm(lx, ly, lz);
    WireGeometry { positions_m, triangles, tri_face, ..coarse }
}

/// Rotates a geometry (positions and analytic surfaces) about Z by `angle`.
pub fn rotate_geometry_z(mut g: WireGeometry, angle: f64) -> WireGeometry {
    for p in &mut g.positions_m {
        *p = rot_z(*p, angle);
    }
    for f in &mut g.faces {
        f.analytic = f.analytic.map(|a| match a {
            WireAnalyticSurface::Plane { point_m, normal } => {
                WireAnalyticSurface::Plane { point_m: rot_z(point_m, angle), normal: rot_z(normal, angle) }
            }
            WireAnalyticSurface::Cylinder { origin_m, axis, radius_m } => {
                WireAnalyticSurface::Cylinder { origin_m: rot_z(origin_m, angle), axis: rot_z(axis, angle), radius_m }
            }
            other => other,
        });
    }
    g
}

/// The values of a frame-0 node field as `f64`.
pub(crate) fn node_field(field: &WireSurfaceField, name: &str) -> OracleResult<Vec<f64>> {
    let f = field.field(0, name).ok_or_else(|| format!("surface field has no '{name}'"))?;
    Ok(f.values.iter().map(|v| f64::from(*v)).collect())
}

pub(crate) fn positions(field: &WireSurfaceField) -> Vec<[f64; 3]> {
    field.positions_m.iter().map(|p| p.map(f64::from)).collect()
}

pub(crate) fn displacements(field: &WireSurfaceField) -> OracleResult<Vec<[f64; 3]>> {
    let frame = field.frame0().ok_or("surface field has no frame 0")?;
    Ok(frame.displacements_m.iter().map(|u| u.map(f64::from)).collect())
}

/// Surface vertex indices on the CAD face `name`.
pub(crate) fn face_vertices(field: &WireSurfaceField, name: &str) -> OracleResult<BTreeSet<usize>> {
    let fid = field.face_names.iter().position(|n| n == name).ok_or_else(|| format!("no face '{name}'"))?;
    Ok(field.tri_indices.iter().zip(&field.tri_face).filter(|(_, f)| **f as usize == fid).flat_map(|(t, _)| t.iter().map(|&v| v as usize)).collect())
}

pub(crate) fn mean(values: impl Iterator<Item = f64>) -> f64 {
    let (sum, n) = values.fold((0.0, 0usize), |(s, n), v| (s + v, n + 1));
    if n == 0 { f64::NAN } else { sum / n as f64 }
}

/// Mean length of the display-triangle edges on the CAD face `name`.
pub fn mean_edge_on_face(field: &WireSurfaceField, name: &str) -> OracleResult<f64> {
    let fid = field.face_names.iter().position(|n| n == name).ok_or_else(|| format!("no face '{name}'"))?;
    let p = positions(field);
    let lengths = field.tri_indices.iter().zip(&field.tri_face).filter(|(_, f)| **f as usize == fid).flat_map(|(t, _)| {
        let p = &p;
        [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])].map(move |(a, b)| {
            let (a, b) = (p[a as usize], p[b as usize]);
            vec3_norm([a[0] - b[0], a[1] - b[1], a[2] - b[2]])
        })
    });
    Ok(mean(lengths))
}

/// Least-squares line `y = a + b x` through the points, evaluated at `x0`.
fn line_fit_at(points: &[(f64, f64)], x0: f64) -> f64 {
    let n = points.len() as f64;
    let (sx, sy) = points.iter().fold((0.0, 0.0), |(a, b), (x, y)| (a + x, b + y));
    let (mx, my) = (sx / n, sy / n);
    let (sxy, sxx) = points.iter().fold((0.0, 0.0), |(a, b), (x, y)| (a + (x - mx) * (y - my), b + (x - mx) * (x - mx)));
    my + sxy / sxx * (x0 - mx)
}

// ---------------------------------------------------------------- cantilever

pub const CANTILEVER_FORCE_N: f64 = -100.0;

pub fn cantilever_job() -> WireJob {
    job(
        "oracle-cantilever",
        build_box_geometry_mm(100.0, 10.0, 10.0),
        mesh(0.004),
        vec![fixed("Clamp", &["X_MIN"])],
        vec![WireLoad::ForceOnFaces {
            name: "Tip".into(),
            face_refs: Vec::new(),
            face_names: faces_of(&["X_MAX"]),
            force_n: [0.0, 0.0, CANTILEVER_FORCE_N],
        }],
    )
}

/// Tip deflection (Euler–Bernoulli + Timoshenko shear) and mid-span bending stress of a
/// 100 × 10 × 10 mm steel cantilever under a 100 N tip load.
pub fn cantilever_oracle() -> OracleResult<Vec<Check>> {
    let job = cantilever_job();
    let (summary, field) = solve(&job)?;
    let (e, nu) = (job.material.young_pa, job.material.poisson);
    let (l, b, h, f) = (0.1, 0.01, 0.01, CANTILEVER_FORCE_N);
    let i = b * h * h * h / 12.0;
    let g = e / (2.0 * (1.0 + nu));
    let kappa = 10.0 * (1.0 + nu) / (12.0 + 11.0 * nu);
    let bending = f * l * l * l / (3.0 * e * i);
    let shear = f * l / (kappa * g * b * h);
    let tip_expected = bending + shear;

    let p = positions(&field);
    let u = displacements(&field)?;
    let tip = mean(face_vertices(&field, "X_MAX")?.into_iter().map(|v| u[v][2]));

    // Top fibre (z = h) in tension, bottom in compression: σxx = M c / I with M = |F| (L − x).
    let sigma = |x: f64| f.abs() * (l - x) * (h / 2.0) / i;
    let s1 = node_field(&field, "principal_max")?;
    let s3 = node_field(&field, "principal_min")?;
    let fibre = |z: f64, values: &[f64]| -> Vec<(f64, f64)> {
        p.iter().zip(values).filter(|(q, _)| (q[2] - z).abs() < 1e-6 && q[0] > 0.3 * l && q[0] < 0.7 * l).map(|(q, v)| (q[0], *v)).collect()
    };
    let top = line_fit_at(&fibre(h, &s1), l / 2.0);
    let bottom = line_fit_at(&fibre(0.0, &s3), l / 2.0);
    Ok(vec![
        Check::new("cantilever tip deflection u_z (m)", tip, tip_expected, 0.02),
        Check::new("cantilever mid-span top fibre σ (Pa), M c / I", top, sigma(l / 2.0), 0.02),
        Check::new("cantilever mid-span bottom fibre σ (Pa), −M c / I", bottom, -sigma(l / 2.0), 0.02),
        Check::new("cantilever reaction R_z (N)", summary.reaction_force_n[2], -f, 1e-9),
    ])
}

// ---------------------------------------------------------------- torsion

pub const SHAFT_TORQUE_N_M: f64 = 10.0;

pub fn torsion_job() -> WireJob {
    job(
        "oracle-shaft-torsion",
        solid_cylinder_mm(10.0, 100.0, 48),
        mesh(0.004),
        vec![fixed("Base", &["BOTTOM"])],
        vec![WireLoad::RemoteLoad {
            name: "Torque".into(),
            face_refs: Vec::new(),
            face_names: faces_of(&["TOP"]),
            point_m: None,
            force_n: [0.0; 3],
            moment_n_m: [0.0, 0.0, SHAFT_TORQUE_N_M],
        }],
    )
}

/// End twist `T L / (G J)` and surface von Mises `√3 T r / J` of a solid steel shaft
/// (r = 10 mm, L = 100 mm) twisted by a remote torque on its end face.
pub fn torsion_oracle() -> OracleResult<Vec<Check>> {
    let job = torsion_job();
    let (summary, field) = solve(&job)?;
    let (e, nu) = (job.material.young_pa, job.material.poisson);
    let (r, l, t): (f64, f64, f64) = (0.01, 0.1, SHAFT_TORQUE_N_M);
    let g = e / (2.0 * (1.0 + nu));
    let j = PI * r.powi(4) / 2.0;
    let p = positions(&field);
    let u = displacements(&field)?;
    let twist = mean(face_vertices(&field, "TOP")?.into_iter().filter_map(|v| {
        let (q, d) = (p[v], u[v]);
        let rr = (q[0] * q[0] + q[1] * q[1]).sqrt();
        (rr > 0.5 * r).then(|| (q[0] * d[1] - q[1] * d[0]) / (rr * rr))
    }));
    let vm = node_field(&field, "von_mises_avg")?;
    let surface_vm = mean(face_vertices(&field, "SIDE")?.into_iter().filter(|&v| p[v][2] > 0.25 * l && p[v][2] < 0.75 * l).map(|v| vm[v]));
    Ok(vec![
        Check::new("shaft end twist θ = T L / (G J) (rad)", twist, t * l / (g * j), 0.02),
        Check::new("shaft surface von Mises √3 T r / J (Pa)", surface_vm, 3f64.sqrt() * t * r / j, 0.02),
        Check::new("shaft applied force stays zero (|F| + 1 N)", vec3_norm(summary.applied_force_n) + 1.0, 1.0, 1e-9),
    ])
}

// ---------------------------------------------------------------- symmetry parity

pub const RING_PRESSURE_PA: f64 = 10e6;

fn internal_pressure() -> Vec<WireLoad> {
    vec![WireLoad::Pressure { name: "Bore".into(), face_refs: Vec::new(), face_names: faces_of(&["INNER_CYL"]), pressure_pa: RING_PRESSURE_PA }]
}

fn plane_strain() -> Vec<WireConstraint> {
    vec![roller("PlaneStrain0", &["Z_MIN"], [None, None, Some(0.0)]), roller("PlaneStrain1", &["Z_MAX"], [None, None, Some(0.0)])]
}

/// The whole ring (ri 20, ro 40, h 10 mm), held in plane strain and against spinning by a
/// tangential-only cylindrical support on its outer face (which the axisymmetric answer meets).
pub fn full_ring_job() -> WireJob {
    let mut constraints = plane_strain();
    constraints.push(pin("NoSpin", &["OUTER_CYL"], None, None, Some(0.0)));
    job("oracle-ring-full", ring_mm(20.0, 40.0, 10.0, 48, 0.0, 2.0 * PI), mesh(0.005), constraints, internal_pressure())
}

/// A quarter of the ring with symmetry supports on its two cut planes, turned by `angle` about Z
/// (any angle not a multiple of 90° makes the planes inclined).
pub fn quarter_ring_job(angle: f64) -> WireJob {
    let mut constraints = plane_strain();
    constraints.push(symmetry("SymA", &["SIDE_A"]));
    constraints.push(symmetry("SymB", &["SIDE_B"]));
    let g = rotate_geometry_z(ring_mm(20.0, 40.0, 10.0, 12, 0.0, PI / 2.0), angle);
    job("oracle-ring-quarter", g, mesh(0.005), constraints, internal_pressure())
}

/// Plane-strain Lamé inner radial displacement and inner-surface von Mises of the ring.
fn lame_ring(e: f64, nu: f64) -> (f64, f64) {
    let (ri, ro, p) = (0.02, 0.04, RING_PRESSURE_PA);
    let ur = ((1.0 + nu) * p * ri / (e * (ro * ro - ri * ri))) * ((1.0 - 2.0 * nu) * ri * ri + ro * ro);
    let k = p * ri * ri / (ro * ro - ri * ri);
    let (sr, st) = (-p, k * (1.0 + ro * ro / (ri * ri)));
    let sz = nu * (sr + st);
    let vm = (0.5 * ((sr - st).powi(2) + (st - sz).powi(2) + (sz - sr).powi(2))).sqrt();
    (ur, vm)
}

/// Whole vs quarter (axis-aligned and inclined symmetry planes) ring under internal pressure.
pub fn symmetry_parity_oracle() -> OracleResult<Vec<Check>> {
    let full = full_ring_job();
    let (rf, _) = solve(&full)?;
    let (rq, _) = solve(&quarter_ring_job(0.0))?;
    let (ri, _) = solve(&quarter_ring_job(PI / 6.0))?;
    let (ur, vm) = lame_ring(full.material.young_pa, full.material.poisson);
    Ok(vec![
        Check::new("quarter vs full ring max displacement (m)", rq.max_displacement_m, rf.max_displacement_m, 0.01),
        Check::new("quarter vs full ring max von Mises (Pa)", rq.max_von_mises_pa, rf.max_von_mises_pa, 0.01),
        Check::new("inclined quarter (30°) vs full max displacement (m)", ri.max_displacement_m, rf.max_displacement_m, 0.01),
        Check::new("inclined quarter (30°) vs full max von Mises (Pa)", ri.max_von_mises_pa, rf.max_von_mises_pa, 0.01),
        Check::new("full ring u_r(ri) vs Lamé (m)", rf.max_displacement_m, ur, 0.01),
        Check::new("quarter ring u_r(ri) vs Lamé (m)", rq.max_displacement_m, ur, 0.01),
        Check::new("full ring max von Mises vs Lamé at ri (Pa)", rf.max_von_mises_pa, vm, 0.03),
        Check::new("full ring equilibrium (1 + err)", 1.0 + rf.equilibrium_error_rel, 1.0, 1e-6),
    ])
}

// ---------------------------------------------------------------- pinned ring

/// The quarter ring under internal pressure with its outer face held radially, by a
/// cylindrical support or a frictionless support.
pub fn pinned_ring_job(outer: WireConstraint) -> WireJob {
    let mut constraints = plane_strain();
    constraints.push(symmetry("SymA", &["SIDE_A"]));
    constraints.push(symmetry("SymB", &["SIDE_B"]));
    constraints.push(outer);
    job("oracle-ring-pinned", ring_mm(20.0, 40.0, 10.0, 12, 0.0, PI / 2.0), mesh(0.005), constraints, internal_pressure())
}

/// Plane-strain Lamé ring with `u_r(r_o) = 0`: `u = A r + B / r`, `B = −A r_o²`,
/// `σ_r(r_i) = 2 (λ + μ) A − 2 μ B / r_i² = −p`, so `u_r(r_i) = A (r_i − r_o² / r_i)`.
fn lame_ring_held_outside(e: f64, nu: f64) -> f64 {
    let (ri, ro, p) = (0.02, 0.04, RING_PRESSURE_PA);
    let lambda = e * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
    let mu = e / (2.0 * (1.0 + nu));
    let a = -p / (2.0 * (lambda + mu) + 2.0 * mu * ro * ro / (ri * ri));
    a * (ri - ro * ro / ri)
}

pub fn pinned_ring_oracle() -> OracleResult<Vec<Check>> {
    let (rc, _) = solve(&pinned_ring_job(pin("Pin", &["OUTER_CYL"], Some(0.0), None, None)))?;
    let (rf, _) = solve(&pinned_ring_job(frictionless("Slide", &["OUTER_CYL"])))?;
    let m = steel();
    let ur = lame_ring_held_outside(m.young_pa, m.poisson);
    Ok(vec![
        Check::new("cylindrical radial=0 outer: u_r(ri) vs Lamé (m)", rc.max_displacement_m, ur, 0.01),
        Check::new("frictionless curved outer: u_r(ri) vs Lamé (m)", rf.max_displacement_m, ur, 0.01),
        Check::new("frictionless vs cylindrical max von Mises (Pa)", rf.max_von_mises_pa, rc.max_von_mises_pa, 0.01),
        Check::new("pinned ring equilibrium (1 + err)", 1.0 + rc.equilibrium_error_rel, 1.0, 1e-6),
    ])
}

// ---------------------------------------------------------------- spinning disk

pub const DISK_OMEGA_RAD_S: f64 = 1000.0;

/// A steel disk R = 50 mm, 8 mm thick, modelled as its lower half (4 mm) with a symmetry
/// plane on the mid-plane, held against spinning by a tangential-only cylindrical rim support.
pub fn spinning_disk_job() -> WireJob {
    let mut m = mesh(0.004);
    m.layers_through_thickness = Some(1.0);
    job(
        "oracle-spinning-disk",
        solid_cylinder_mm(50.0, 4.0, 64),
        m,
        vec![symmetry("MidPlane", &["BOTTOM"]), pin("NoSpin", &["SIDE"], None, None, Some(0.0))],
        vec![WireLoad::Centrifugal { name: "Spin".into(), angular_velocity_rad_s: DISK_OMEGA_RAD_S, point_m: [0.0; 3], axis: [0.0, 0.0, 1.0] }],
    )
}

/// Plane-stress spinning disk: centre stress `(3 + ν) / 8 ρ ω² R²` (the von Mises peak) and
/// rim radial displacement `(1 − ν) ρ ω² R³ / (4 E)`.
pub fn spinning_disk_oracle() -> OracleResult<Vec<Check>> {
    let job = spinning_disk_job();
    let (summary, _) = solve(&job)?;
    let (e, nu) = (job.material.young_pa, job.material.poisson);
    let rho = job.material.density_kg_m3.unwrap_or(0.0);
    let (r, w) = (0.05, DISK_OMEGA_RAD_S);
    let q = rho * w * w * r * r;
    Ok(vec![
        Check::new("spinning disk σ_max = (3+ν)/8 ρω²R² (Pa)", summary.max_von_mises_pa, (3.0 + nu) / 8.0 * q, 0.03),
        Check::new("spinning disk rim u_r = (1−ν) ρω²R³/(4E) (m)", summary.max_displacement_m, (1.0 - nu) * q * r / (4.0 * e), 0.03),
    ])
}

// ---------------------------------------------------------------- bearing

pub const BEARING_FORCE_N: [f64; 3] = [1000.0, -500.0, 0.0];

pub fn bearing_job() -> WireJob {
    job(
        "oracle-bearing",
        ring_mm(10.0, 30.0, 10.0, 48, 0.0, 2.0 * PI),
        mesh(0.005),
        vec![fixed("Housing", &["OUTER_CYL"])],
        vec![WireLoad::BearingLoad {
            name: "Shaft".into(),
            face_refs: Vec::new(),
            face_names: faces_of(&["INNER_CYL"]),
            origin_m: None,
            axis: None,
            force_n: BEARING_FORCE_N,
        }],
    )
}

/// Largest axial leak of a bearing load's resultant, relative to |F| (see [`bearing_oracle`]).
pub const BEARING_AXIAL_LEAK_TOL: f64 = 1e-4;

/// The bearing load's pressure `p = cos φ (a + b sin φ)` is solved so that its resultant in the
/// plane normal to the bore axis (Z for `ring_mm`) equals F exactly: that part is held to
/// round-off (1e-6). Nothing constrains the resultant along the axis: it is the integral of
/// `-p n_z dA` over the loaded faces, zero on an exact cylinder and non-zero only through the
/// curved Tet10 faces' geometric error, which depends on the mesh and so on the platform's libm
/// (2.6e-5 |F| on Linux x86-64, 4e-8 on macOS arm64). It is checked against
/// `BEARING_AXIAL_LEAK_TOL`, about 4× the largest leak seen.
pub fn bearing_oracle() -> OracleResult<Vec<Check>> {
    let (summary, _) = solve(&bearing_job())?;
    let f = BEARING_FORCE_N;
    let applied = summary.applied_force_n;
    let in_plane_err = vec3_norm([applied[0] - f[0], applied[1] - f[1], 0.0]) / vec3_norm(f);
    let axial_leak = (applied[2] - f[2]).abs() / vec3_norm(f);
    Ok(vec![
        Check::new("bearing applied force normal to the axis (1 + rel err)", 1.0 + in_plane_err, 1.0, 1e-6),
        Check::at_most("bearing axial leak of the resultant (rel |F|)", axial_leak, BEARING_AXIAL_LEAK_TOL),
        Check::new("bearing equilibrium (1 + err)", 1.0 + summary.equilibrium_error_rel, 1.0, 1e-6),
    ])
}

// ---------------------------------------------------------------- mesh controls

/// A 40 × 20 × 10 mm block, clamped and pulled, with an optional local size on `X_MAX`.
pub fn local_size_job(local: Option<f64>) -> WireJob {
    let mut m = mesh(0.005);
    if let Some(size) = local {
        m.local_sizes.push(WireLocalMeshSize {
            name: "Fine end".into(),
            face_refs: Vec::new(),
            face_names: faces_of(&["X_MAX"]),
            target_size_m: size,
        });
    }
    job(
        "oracle-local-size",
        build_box_geometry_mm(40.0, 20.0, 10.0),
        m,
        vec![fixed("Clamp", &["X_MIN"])],
        vec![WireLoad::ForceOnFaces { name: "Pull".into(), face_refs: Vec::new(), face_names: faces_of(&["X_MAX"]), force_n: [100.0, 0.0, 0.0] }],
    )
}

/// A 60 × 40 × 4 mm plate with a coarse 8 mm size, `layers` elements through its thickness.
pub fn thin_wall_job(layers: f64) -> WireJob {
    let mut m = mesh(0.008);
    m.layers_through_thickness = Some(layers);
    job(
        "oracle-thin-wall",
        grid_box_mm(60.0, 40.0, 4.0, 4.0),
        m,
        vec![fixed("Clamp", &["X_MIN"])],
        vec![WireLoad::Pressure { name: "Load".into(), face_refs: Vec::new(), face_names: faces_of(&["Z_MAX"]), pressure_pa: 1e5 }],
    )
}

/// A local size refines its face (and only near it); more layers through a thin wall mesh the
/// wall finer.
pub fn mesh_controls_oracle() -> OracleResult<Vec<Check>> {
    let (coarse, coarse_field) = solve(&local_size_job(None))?;
    let (fine, fine_field) = solve(&local_size_job(Some(0.0015)))?;
    let near_coarse = mean_edge_on_face(&coarse_field, "X_MAX")?;
    let near_fine = mean_edge_on_face(&fine_field, "X_MAX")?;
    let far_fine = mean_edge_on_face(&fine_field, "X_MIN")?;
    let (one, one_field) = solve(&thin_wall_job(1.0))?;
    let (two, two_field) = solve(&thin_wall_job(2.0))?;
    let wall_one = mean_edge_on_face(&one_field, "Z_MAX")?;
    let wall_two = mean_edge_on_face(&two_field, "Z_MAX")?;
    Ok(vec![
        Check::at_most("local size: elements without / with (< 1)", coarse.element_count as f64 / fine.element_count as f64, 0.99),
        Check::at_most("local size: X_MAX edge with / without", near_fine / near_coarse, 0.6),
        Check::at_most("local size: X_MAX edge / far X_MIN edge", near_fine / far_fine, 0.6),
        Check::at_most("thin wall: elements 1 layer / 2 layers", one.element_count as f64 / two.element_count as f64, 0.67),
        Check::at_most("thin wall: Z_MAX edge 2 layers / 1 layer", wall_two / wall_one, 0.8),
    ])
}

/// The Gate 13 topology optimization study: a `100 × 30 × 10 mm` steel cantilever clamped on
/// `X_MIN` with a `1 kN` downward tip load on `X_MAX`, optimized for 45% of its volume
/// (`p = 3`, automatic filter radius, 20 iterations) on linear (`quadratic = false`) or quadratic
/// tetrahedra of `6 mm`.
pub fn topology_cantilever_job(quadratic: bool) -> WireJob {
    let mut job = job(
        "oracle-topology-cantilever",
        build_box_geometry_mm(100.0, 30.0, 10.0),
        WireMeshSettings { quadratic, ..mesh(0.006) },
        vec![fixed("Clamp", &["X_MIN"])],
        vec![WireLoad::ForceOnFaces { name: "Tip".into(), face_refs: Vec::new(), face_names: faces_of(&["X_MAX"]), force_n: [0.0, -1000.0, 0.0] }],
    );
    job.analysis = WireAnalysisType::TopologyOpt {
        volume_fraction: 0.45,
        penalty: 3.0,
        filter_radius_m: 0.0,
        max_iterations: 20,
        preserve_bc_regions: true,
        symmetry_plane: None,
        crisp_edges: true,
        min_member_thickness_m: 0.0,
    };
    job
}

/// Gate 13 (Phase 5D): SIMP on the Tet4 cantilever keeps 45% (±0.02) of the volume, makes the
/// part at least 30% stiffer than the uniform 45% block (`C_final < 0.70 C_initial`), separates
/// solid from void (at least 15% of the nodes above `ρ = 0.75` and 15% below `0.25`), keeps the
/// clamped and loaded faces solid (`preserve_bc_regions`: every node on `X_MIN` and `X_MAX` at
/// `ρ ≥ 0.99`), writes multi-frame `FXSF` and `FXVF` fields that decode with densities in
/// `[0, 1]`, and stays in equilibrium.
///
/// Crisp edges (the default: density filter, Heaviside projection, `β` doubling to 64 by
/// iteration 13 of 20) add:
///
/// - the grey measure `M_n = 4 mean ρ(1 − ρ)` at most `0.10`: the grey-edged SIMP leaves
///   `M_n ≈ 0.45`; at `β = 64` only elements whose filtered density lies within
///   `atanh(0.9) / 64 ≈ 0.023` of `η = 0.5` are grey, about `2 / β ≈ 3%` of the filter's
///   transition band (measured `0.008`: with the adaptive move limits the boundary settles
///   instead of flipping between updates, so few filtered densities are left near `η`; `0.035`
///   with a fixed move limit);
/// - `C_final / C_initial ≤ 0.194`, no more than 10% above the grey-edged design's `0.1757` on the
///   same mesh (measured `0.1287`, `0.1325` with a fixed move limit: a 0/1 design wastes no
///   penalized half-dense material);
/// - `β` at the cap and the FXVF filtered density `ρ̃` for the STL export;
/// - a minimum member thickness of 8 mm raises the filter radius from the automatic ≈ 5.6 mm to
///   `8 mm` (radius = thickness × 1.0: a design bar at least one radius wide keeps its full
///   width through the filter and the projection at `η = 0.5`), and that design still meets the
///   volume and stays crisp.
pub fn topology_cantilever_simp_gate() -> OracleResult<Vec<Check>> {
    use fx_sim_wire::{FIELD_DENSITY, FIELD_DENSITY_FILTERED, TOPOLOGY_PROJECTION_BETA_MAX, TOPOLOGY_THICKNESS_TO_RADIUS, WireVolumeField};
    let out = FieldCraftBackend.solve(&topology_cantilever_job(false), &mut no_progress())?;
    let t = out.summary.topology.clone().ok_or("the study wrote no topology summary")?;
    let surface = WireSurfaceField::from_bytes(&out.surface_field.to_bytes()?)?;
    let volume = WireVolumeField::from_bytes(&out.volume_field.as_ref().ok_or("the study wrote no volume field")?.to_bytes()?)?;
    let in_unit = |v: &f32| v.is_finite() && (0.0..=1.0).contains(v);
    let surface_ok = surface.frames.len() >= 2
        && surface.frames.first().is_some_and(|f| f.label == "iter 0")
        && surface.frames.last().is_some_and(|f| f.label == "final")
        && surface.frames.iter().all(|f| f.fields.iter().find(|x| x.name == FIELD_DENSITY).is_some_and(|d| d.values.iter().all(in_unit)));
    let density = volume.field(FIELD_DENSITY).ok_or("the volume field has no density")?;
    let volume_ok = density.values.iter().all(in_unit) && volume.field("von_mises_avg").is_some() && volume.field("disp_mag").is_some();
    let n = density.values.len().max(1) as f64;
    let solid = density.values.iter().filter(|&&v| v > 0.75).count() as f64 / n;
    let void = density.values.iter().filter(|&&v| v < 0.25).count() as f64 / n;
    let bc_nodes: Vec<f32> =
        volume.positions_m.iter().zip(&density.values).filter(|(x, _)| x[0].abs() < 1e-6 || (x[0] - 0.1).abs() < 1e-6).map(|(_, v)| *v).collect();
    let lowest_bc = bc_nodes.iter().copied().fold(if bc_nodes.is_empty() { 0.0 } else { 1.0 }, f32::min);
    let filtered_ok = volume.field(FIELD_DENSITY_FILTERED).is_some_and(|d| d.values.iter().all(in_unit));
    let mut thick_job = topology_cantilever_job(false);
    let min_thickness = 0.008;
    if let WireAnalysisType::TopologyOpt { min_member_thickness_m, .. } = &mut thick_job.analysis {
        *min_member_thickness_m = min_thickness;
    }
    let thick = FieldCraftBackend.solve(&thick_job, &mut no_progress())?.summary.topology.ok_or("the 8 mm study wrote no topology summary")?;
    Ok(vec![
        Check::at_most("|V_f achieved − 0.45|", (t.volume_fraction_achieved - 0.45).abs(), 0.02),
        Check::at_most("C_final / C_initial (≥ 30% stiffer)", t.compliance_final_j / t.compliance_initial_j, 0.70),
        Check::at_least("share of nodes with ρ > 0.75", solid, 0.15),
        Check::at_least("share of nodes with ρ < 0.25", void, 0.15),
        Check::at_least("lowest ρ on the clamped X_MIN and loaded X_MAX nodes", f64::from(lowest_bc), 0.99),
        Check::new("FXSF v2 frames decode with ρ in [0, 1]", f64::from(u8::from(surface_ok)), 1.0, 0.0),
        Check::new("FXVF v1 decodes with ρ in [0, 1]", f64::from(u8::from(volume_ok)), 1.0, 0.0),
        Check::at_most("equilibrium error (relative)", out.summary.equilibrium_error_rel, 1e-4),
        Check::at_most("grey measure M_n (crisp edges)", t.grey_measure.unwrap_or(1.0), 0.10),
        Check::at_most("C_final / C_initial (≤ 1.10 × grey-edged 0.1757)", t.compliance_final_j / t.compliance_initial_j, 0.194),
        Check::new("projection β reached its cap", t.projection_beta.unwrap_or(0.0), TOPOLOGY_PROJECTION_BETA_MAX, 0.0),
        Check::new("FXVF carries the filtered density ρ̃ in [0, 1]", f64::from(u8::from(filtered_ok)), 1.0, 0.0),
        Check::at_least("8 mm minimum thickness: filter radius (m)", thick.filter_radius_m, TOPOLOGY_THICKNESS_TO_RADIUS * min_thickness),
        Check::at_most("8 mm minimum thickness: |V_f achieved − 0.45|", (thick.volume_fraction_achieved - 0.45).abs(), 0.02),
        Check::at_most("8 mm minimum thickness: grey measure M_n", thick.grey_measure.unwrap_or(1.0), 0.10),
    ])
}

/// Gate 14 (Phase 5B): explicit drop test, random vibration PSD, bolt-style preload sequencing and
/// Riks arc-length control, by name.
pub fn phase5b_drop_psd_preload_riks_gates() -> Vec<(&'static str, Oracle)> {
    vec![
        ("Drop test: 20 mm steel block onto a rigid floor at 2 m/s (explicit, Tet4)", crate::drop_test::drop_block_oracle),
        ("Random vibration: 200×10×10 mm cantilever, 0.01 g²/Hz 20–1000 Hz (Miles)", crate::psd::psd_cantilever_oracle),
        ("Bolt-style preload: 1000 N preload then 100 N service on contact blocks", crate::nonlinear::preload_oracle),
        ("Riks arc length: large-deflection cantilever to λ = 1 vs load control", crate::nonlinear::riks_oracle),
    ]
}

/// Gate 15 (Phase 5A): internal duct flow (pressure drop, developing peak speed), external flow past
/// a heated aluminium cube (conjugate heat transfer) and the drag of a sphere and a cube against
/// published values.
pub fn phase5a_cfd_poiseuille_drag_and_cht_gates() -> Vec<(&'static str, Oracle)> {
    vec![
        ("CFD internal duct: 100×20×20 mm, air at 0.1 m/s (pressure drop, peak speed)", crate::cfd::cfd_duct_oracle),
        ("CFD external heated cube: 20 mm aluminium, air at 2 m/s, 5 W (CHT, drag guard)", crate::cfd::cfd_heated_block_oracle),
        ("CFD wind tunnel accuracy: sphere at Re 100, cube at Re 300 (published drag)", crate::cfd::drag_accuracy_oracle),
    ]
}

/// Every Phase 2C oracle, by name.
pub fn all_oracles() -> Vec<(&'static str, Oracle)> {
    vec![
        ("Cantilever bending (Euler–Bernoulli + Timoshenko)", cantilever_oracle),
        ("Shaft torsion by a remote torque", torsion_oracle),
        ("Quarter-symmetry parity (thick ring, Lamé)", symmetry_parity_oracle),
        ("Cylindrical pin & frictionless curved face (Lamé, u_r(ro) = 0)", pinned_ring_oracle),
        ("Spinning disk (centrifugal, plane stress)", spinning_disk_oracle),
        ("Bearing load on a bore", bearing_oracle),
        ("Mesh controls (local size, layers through thickness)", mesh_controls_oracle),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_all(checks: OracleResult<Vec<Check>>) {
        let checks = checks.expect("oracle solves");
        for c in &checks {
            println!("{}", c.line());
        }
        for c in &checks {
            assert!(c.passes(), "{}", c.line());
        }
    }

    #[test]
    fn cantilever_matches_beam_theory() {
        assert_all(cantilever_oracle());
    }

    #[test]
    fn remote_torque_twists_a_shaft_by_tl_over_gj() {
        assert_all(torsion_oracle());
    }

    #[test]
    fn quarter_symmetry_matches_the_whole_ring() {
        assert_all(symmetry_parity_oracle());
    }

    #[test]
    fn cylindrical_and_frictionless_outer_supports_match_lame() {
        assert_all(pinned_ring_oracle());
    }

    #[test]
    fn spinning_disk_matches_plane_stress_theory() {
        assert_all(spinning_disk_oracle());
    }

    #[test]
    fn bearing_load_carries_its_force_in_equilibrium() {
        assert_all(bearing_oracle());
    }

    #[test]
    fn local_sizes_and_wall_layers_refine_the_mesh() {
        assert_all(mesh_controls_oracle());
    }

    #[test]
    fn simp_cantilever_passes_gate_13() {
        assert_all(topology_cantilever_simp_gate());
    }

    #[test]
    fn cfd_duct_and_heated_block_pass_gate_15() {
        for (title, oracle) in phase5a_cfd_poiseuille_drag_and_cht_gates() {
            println!("{title}");
            assert_all(oracle());
        }
    }

    #[test]
    fn drop_psd_preload_and_riks_pass_gate_14() {
        for (title, oracle) in phase5b_drop_psd_preload_riks_gates() {
            println!("{title}");
            assert_all(oracle());
        }
    }
}
