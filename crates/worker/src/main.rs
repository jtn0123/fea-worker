mod assembly;
mod buckle;
mod cfd;
mod consistent;
mod diagnostics;
mod drop_contact;
mod drop_elements;
mod drop_swing;
mod drop_test;
mod drop_window;
mod errors;
mod face_area;
mod fatigue;
mod harmonic;
mod joint_check;
mod modal;
mod nonlinear;
mod notch;
mod oracles;
mod passthrough;
mod progress;
mod psd;
mod rigid;
mod seating;
mod shell;
mod suggest_ties;
mod supports;
mod thermal;
mod tied;
mod topology;
mod volume_field;
mod vtu;

use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use fieldcraft_mesh::cdt::{self, CdtOptions};
use fieldcraft_mesh::size::{LocalSize, Region};
use fieldcraft_mesh::surface::{BoundarySurface, SurfaceOptions};
use fieldcraft_mesh::tet::geometry::AnalyticSurface;
use fieldcraft_mesh::tet::{self, Order, QualityMesh, QualityOptions};
use fieldcraft_model::{
    BoundaryCondition, Elastic, ElementFace, ElementKind, Formulation, Load, Material, Model, Procedure, Section, SectionKind, Set, Step, Target,
};
use fieldcraft_solver::{Limits, solve_static};
use fx_sim_wire::{
    FIELDCRAFT_REV, FieldLocation, NamedScalarField, PROTOCOL_VERSION, SurfaceFrame, WireAnalysisType, WireAnalyticSurface, WireBodySummary,
    WireConstraint, WireErrorCode, WireFace, WireFaceRef, WireGeometry, WireJob, WireLimits, WireLoad, WireMaterial, WireMeshSettings, WireProgress,
    WireResultSummary, WireStage, WireSurfaceField, WireWorkerInfo, mm_to_m, mm2_to_m2, mm3_to_m3,
};

use assembly::{Assembly, BodyLayout, BodyRef};
use errors::WorkerError;

/// Element layers through a thin wall when the study does not say (`QualityOptions::proximity`).
const DEFAULT_LAYERS_THROUGH_THICKNESS: f64 = 2.0;

/// Identity of this worker build.
fn worker_info() -> WireWorkerInfo {
    WireWorkerInfo {
        protocol_version: PROTOCOL_VERSION,
        worker_version: env!("CARGO_PKG_VERSION").to_string(),
        worker_git_rev: env!("FX_WORKER_GIT_REV").to_string(),
        fieldcraft_rev: FIELDCRAFT_REV.to_string(),
        capabilities: fx_sim_wire::WORKER_CAPABILITIES.iter().map(|s| (*s).to_owned()).collect(),
    }
}

/// Receives `(stage, message, overall fraction)` as a job advances.
type ProgressSink<'a> = &'a mut dyn FnMut(WireStage, &str, f32);

/// Everything one solve (static or modal) produces.
struct SolveOutput {
    summary: WireResultSummary,
    surface_field: WireSurfaceField,
    /// The volumetric VTK XML document's bytes, when [`WireJob::export_volume_vtu`] asked for it
    /// (ASCII text, or a CFD lattice's appended raw binary).
    volume_vtu: Option<Vec<u8>>,
    /// The `FXVF` section-cut field of a solid static, thermal, thermal-stress or nonlinear
    /// static solve (Phase 5C); `None` for every other study or a mesh past the `FXVF` limits.
    volume_field: Option<fx_sim_wire::WireVolumeField>,
}

trait SimBackend {
    fn solve(&self, job: &WireJob, progress: ProgressSink<'_>) -> Result<SolveOutput, WorkerError>;

    /// [`Self::solve`] without the optional volume export.
    fn run_static(&self, job: &WireJob, progress: ProgressSink<'_>) -> Result<(WireResultSummary, WireSurfaceField), WorkerError> {
        self.solve(job, progress).map(|out| (out.summary, out.surface_field))
    }
}

struct FieldCraftBackend;

fn to_analytic(s: WireAnalyticSurface) -> AnalyticSurface {
    match s {
        WireAnalyticSurface::Plane { point_m, normal } => AnalyticSurface::Plane { point: point_m, normal },
        WireAnalyticSurface::Cylinder { origin_m, axis, radius_m } => AnalyticSurface::Cylinder { origin: origin_m, axis, radius: radius_m },
        WireAnalyticSurface::Cone { apex_m, axis, half_angle_rad } => AnalyticSurface::Cone { apex: apex_m, axis, half_angle: half_angle_rad },
        WireAnalyticSurface::Sphere { center_m, radius_m } => AnalyticSurface::Sphere { center: center_m, radius: radius_m },
        WireAnalyticSurface::Torus { center_m, axis, major_m, minor_m } => {
            AnalyticSurface::Torus { center: center_m, axis, major: major_m, minor: minor_m }
        }
    }
}

fn vec3_norm(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

fn vec3_cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

/// Bounding-box centroid and characteristic diagonal length (m) of `qmesh`.
fn mesh_centroid_and_diag(qmesh: &QualityMesh) -> ([f64; 3], f64) {
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for p in &qmesh.points {
        if p.iter().all(|c| c.is_finite()) {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
    }
    if !lo[0].is_finite() || !hi[0].is_finite() {
        return ([0.0; 3], 1.0);
    }
    let centroid = [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2])];
    let diag = vec3_norm([hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]]);
    let l_char = if diag.is_finite() && diag > 0.0 { diag } else { 1.0 };
    (centroid, l_char)
}

/// Characteristic length (bounding-box diagonal in m) of `qmesh`, or `1.0` if degenerate.
pub(crate) fn mesh_bbox_diag(qmesh: &QualityMesh) -> f64 {
    mesh_centroid_and_diag(qmesh).1
}

/// Sanitize a human-readable display name into a valid FieldCraft identifier
/// (1..=64 ASCII chars: starts with a letter, followed by letters, digits, `_`, or `-`).
fn sanitize_fc_name(prefix: &str, raw: &str) -> String {
    let mut out = String::new();
    for ch in raw.trim().chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' {
            out.push(ch);
        } else {
            out.push('_');
        }
        if out.len() >= 56 {
            break;
        }
    }
    if out.is_empty() || !out.chars().next().is_some_and(|c| c.is_ascii_alphabetic()) {
        out = format!("{prefix}_{out}");
    }
    out.truncate(64);
    out
}

/// The loads a job applies: a modal analysis ignores them (natural frequencies do not depend on
/// loads), so they are neither checked nor added to its model. Static and buckling studies apply
/// the mechanical loads, a steady thermal study the heat loads, and a thermal-stress study both.
fn active_loads(job: &WireJob) -> Vec<&WireLoad> {
    job.loads
        .iter()
        .filter(|l| match job.analysis {
            WireAnalysisType::Static
            | WireAnalysisType::Buckle { .. }
            | WireAnalysisType::NonlinearStatic { .. }
            | WireAnalysisType::TopologyOpt { .. } => !l.is_thermal(),
            // A CFD study's flow is set by its own settings, not by structural or heat loads.
            WireAnalysisType::Modal { .. } | WireAnalysisType::RandomVibration { .. } | WireAnalysisType::CfdFlow { .. } => false,
            // Constant mechanical loads act on the falling body throughout the impact.
            WireAnalysisType::DropTest { .. } => !l.is_thermal(),
            WireAnalysisType::Thermal | WireAnalysisType::TransientThermal { .. } => l.is_thermal(),
            WireAnalysisType::ThermalStress { .. } => true,
            // A spin speed does not vary harmonically: only the mechanical loads that can.
            WireAnalysisType::Harmonic { .. } => harmonic::is_harmonic_load(l),
        })
        .collect()
}

/// The supports a job applies: a steady thermal study only its prescribed temperatures, a
/// thermal-stress study every one, and every other study its mechanical supports.
fn active_constraints(job: &WireJob) -> Vec<&WireConstraint> {
    job.constraints
        .iter()
        .filter(|c| match job.analysis {
            WireAnalysisType::Thermal | WireAnalysisType::TransientThermal { .. } => c.is_thermal(),
            WireAnalysisType::ThermalStress { .. } => true,
            WireAnalysisType::Static
            | WireAnalysisType::Modal { .. }
            | WireAnalysisType::Buckle { .. }
            | WireAnalysisType::NonlinearStatic { .. }
            | WireAnalysisType::Harmonic { .. }
            | WireAnalysisType::TopologyOpt { .. }
            | WireAnalysisType::RandomVibration { .. } => !c.is_thermal(),
            // A dropped body is free: it is held only by the rigid floor; a CFD study's part
            // stands in the flow and needs no supports.
            WireAnalysisType::DropTest { .. } | WireAnalysisType::CfdFlow { .. } => false,
        })
        .collect()
}

/// The display name of a study kind, for warnings.
fn analysis_name(analysis: &WireAnalysisType) -> &'static str {
    match analysis {
        WireAnalysisType::Static => "static",
        WireAnalysisType::Modal { .. } => "modal",
        WireAnalysisType::Buckle { .. } => "buckling",
        WireAnalysisType::Thermal => "steady thermal",
        WireAnalysisType::ThermalStress { .. } => "thermal stress",
        WireAnalysisType::NonlinearStatic { .. } => "nonlinear static",
        WireAnalysisType::TransientThermal { .. } => "transient thermal",
        WireAnalysisType::Harmonic { .. } => "harmonic",
        WireAnalysisType::TopologyOpt { .. } => "topology optimization",
        WireAnalysisType::DropTest { .. } => "drop test",
        WireAnalysisType::RandomVibration { .. } => "random vibration",
        WireAnalysisType::CfdFlow { .. } => "CFD flow",
    }
}

/// The faces a job's constraints, active loads and local mesh sizes refer to (owner, face), in
/// the order given.
fn job_face_refs<'j>(job: &'j WireJob, asm: &Assembly<'_>) -> Vec<(&'j str, WireFaceRef)> {
    let mut refs = Vec::new();
    for c in &job.constraints {
        refs.extend(c.resolved_face_refs().into_iter().map(|r| (c.name(), r)));
    }
    for l in active_loads(job) {
        refs.extend(l.resolved_face_refs().into_iter().map(|r| (l.name(), r)));
    }
    for (local, local_refs) in asm.local_sizes(job) {
        refs.extend(local_refs.into_iter().map(|r| (local.name.as_str(), r)));
    }
    refs
}

fn all_finite(v: &[f64]) -> bool {
    v.iter().all(|c| c.is_finite())
}

/// Every body's material density, or a clean error naming the first body load that needs one.
fn require_density(asm: &Assembly<'_>, owner: &str, what: &str) -> Result<(), WorkerError> {
    for body in &asm.bodies {
        let m = body.material;
        match m.density_kg_m3 {
            Some(d) if d.is_finite() && d > 0.0 => {}
            _ => {
                return Err(WorkerError::invalid_hint(
                    Some(owner),
                    format!("{what} needs the material density, but material '{}' has none", m.name),
                    format!("Give material '{}' a positive density (kg/m³), or remove the {what}.", m.name),
                ));
            }
        }
    }
    Ok(())
}

/// Per-load and per-constraint value checks (finite numbers, required fields and density).
fn validate_values(job: &WireJob, asm: &Assembly<'_>) -> Result<(), WorkerError> {
    for l in active_loads(job) {
        let name = l.name();
        let ok = match l {
            WireLoad::ForceOnFaces { force_n, .. } => all_finite(force_n),
            WireLoad::Pressure { pressure_pa, .. } => pressure_pa.is_finite(),
            WireLoad::Gravity { acceleration_m_s2, .. } => all_finite(acceleration_m_s2),
            WireLoad::RemoteLoad { point_m, force_n, moment_n_m, .. } => {
                all_finite(force_n) && all_finite(moment_n_m) && point_m.is_none_or(|p| all_finite(&p))
            }
            WireLoad::BearingLoad { origin_m, axis, force_n, .. } => {
                all_finite(force_n) && origin_m.is_none_or(|p| all_finite(&p)) && axis.is_none_or(|a| all_finite(&a))
            }
            WireLoad::Centrifugal { angular_velocity_rad_s, point_m, axis, .. } => {
                angular_velocity_rad_s.is_finite() && all_finite(point_m) && all_finite(axis)
            }
            WireLoad::HeatFlux { flux_w_m2, .. } => flux_w_m2.is_finite(),
            WireLoad::Convection { film_w_m2_k, ambient_temp_c, .. } => film_w_m2_k.is_finite() && ambient_temp_c.is_finite(),
            WireLoad::HeatGeneration { power_w_m3, .. } => power_w_m3.is_finite(),
        };
        if !ok {
            return Err(WorkerError::invalid(Some(name), "load values must be finite"));
        }
        if !matches!(l, WireLoad::Gravity { .. } | WireLoad::Centrifugal { .. } | WireLoad::HeatGeneration { .. })
            && l.resolved_face_refs().is_empty()
        {
            return Err(WorkerError::invalid(Some(name), "the load is not applied to any face"));
        }
        match l {
            WireLoad::Gravity { .. } => {
                require_density(asm, name, "a gravity load")?;
            }
            WireLoad::Centrifugal { angular_velocity_rad_s, axis, .. } => {
                require_density(asm, name, "a centrifugal load")?;
                if *angular_velocity_rad_s == 0.0 {
                    return Err(WorkerError::invalid(Some(name), "the angular velocity must not be zero"));
                }
                if rigid::unit(*axis).is_none() {
                    return Err(WorkerError::invalid(Some(name), "the rotation axis must not be zero"));
                }
            }
            WireLoad::RemoteLoad { force_n, moment_n_m, .. } if force_n.iter().chain(moment_n_m).all(|c| *c == 0.0) => {
                return Err(WorkerError::invalid(Some(name), "a remote load needs a force or a moment that is not zero"));
            }
            WireLoad::BearingLoad { force_n, .. } if force_n.iter().all(|c| *c == 0.0) => {
                return Err(WorkerError::invalid(Some(name), "a bearing load needs a force that is not zero"));
            }
            WireLoad::HeatFlux { .. } | WireLoad::Convection { .. } | WireLoad::HeatGeneration { .. } => {
                thermal::validate_heat_load(l, asm)?;
            }
            _ => {}
        }
    }
    for c in &job.constraints {
        let name = c.name();
        if c.resolved_face_refs().is_empty() {
            return Err(WorkerError::invalid(Some(name), "the support is not applied to any face"));
        }
        match c {
            WireConstraint::Displacement { values_m, .. } if values_m.iter().flatten().any(|v| !v.is_finite()) => {
                return Err(WorkerError::invalid(Some(name), "prescribed displacements must be finite"));
            }
            WireConstraint::Symmetry { normal: Some(n), .. } if rigid::unit(*n).is_none() => {
                return Err(WorkerError::invalid(Some(name), "the symmetry plane normal must be finite and not zero"));
            }
            WireConstraint::Cylindrical { origin_m, axis, radial_m, axial_m, tangential_m, .. } => {
                let parts = [radial_m, axial_m, tangential_m];
                if parts.iter().all(|v| v.is_none()) {
                    return Err(WorkerError::invalid_hint(
                        Some(name),
                        "a cylindrical support holds nothing",
                        "Hold at least one of the radial, axial and tangential directions.",
                    ));
                }
                if parts.iter().copied().flatten().any(|v| !v.is_finite())
                    || origin_m.is_some_and(|p| !all_finite(&p))
                    || axis.is_some_and(|a| rigid::unit(a).is_none())
                {
                    return Err(WorkerError::invalid(Some(name), "the cylindrical support's values must be finite (and its axis not zero)"));
                }
            }
            WireConstraint::Temperature { temperature_c, .. } => {
                thermal::check_celsius(name, "the prescribed temperature", *temperature_c)?;
            }
            _ => {}
        }
    }
    for body in &asm.bodies {
        if let Some(layers) = body.mesh.layers_through_thickness
            && !(layers.is_finite() && layers >= 0.0)
        {
            return Err(WorkerError::invalid(Some("mesh"), "layers_through_thickness must be a finite number >= 0"));
        }
    }
    for (local, refs) in asm.local_sizes(job) {
        if !(local.target_size_m.is_finite() && local.target_size_m > 0.0) {
            return Err(WorkerError::invalid(Some(&local.name), "a local mesh size must be a positive length"));
        }
        if refs.is_empty() {
            return Err(WorkerError::invalid(Some(&local.name), "the local mesh size is not applied to any face"));
        }
    }
    Ok(())
}

/// Cheap checks before meshing: protocol, finite inputs, material, face references, ties and
/// whether the supports hold all six rigid-body motions of every group of tied bodies.
fn validate_job(job: &WireJob, asm: &Assembly<'_>) -> Result<(), WorkerError> {
    validate_common(job, asm)?;
    check_rigid_body_restraint(job, asm)
}

/// The geometry and material checks of one body (`owner` names it in errors). The elastic
/// constants are checked only when the study solves for displacements (`structural`).
fn validate_body(body: &BodyRef<'_>, owner: &str, structural: bool) -> Result<(), WorkerError> {
    let g = body.geometry;
    if g.positions_m.is_empty() || g.triangles.is_empty() {
        return Err(WorkerError::invalid(Some(owner), "the geometry has no triangles"));
    }
    if g.positions_m.iter().flatten().any(|c| !c.is_finite()) {
        return Err(WorkerError::invalid(Some(owner), "vertex positions must be finite"));
    }
    if g.tri_face.len() != g.triangles.len() {
        return Err(WorkerError::invalid(Some(owner), "tri_face must tag every triangle"));
    }
    let nv = g.positions_m.len();
    if g.triangles.iter().flatten().any(|&i| i as usize >= nv) {
        return Err(WorkerError::invalid(Some(owner), "a triangle indexes a missing vertex"));
    }
    if g.tri_face.iter().any(|&f| f as usize >= g.faces.len()) {
        return Err(WorkerError::invalid(Some(owner), "a triangle is tagged with a missing face"));
    }
    let m = body.material;
    if !structural {
        return Ok(());
    }
    if !(m.young_pa.is_finite() && m.young_pa > 0.0) {
        return Err(WorkerError::invalid(Some(&m.name), "Young's modulus must be positive"));
    }
    if !(m.poisson.is_finite() && m.poisson > -1.0 && m.poisson < 0.5) {
        return Err(WorkerError::invalid(Some(&m.name), "Poisson's ratio must lie between -1 and 0.5"));
    }
    Ok(())
}

/// True when `m`'s elastic constants are usable (a thermal-only study may leave them out).
fn has_valid_elasticity(m: &WireMaterial) -> bool {
    m.young_pa.is_finite() && m.young_pa > 0.0 && m.poisson.is_finite() && m.poisson > -1.0 && m.poisson < 0.5
}

/// The checks of the ties: faces on both sides that exist, no face tied to itself, no interface
/// tied twice (either way round) and a positive, finite position tolerance.
fn validate_ties(job: &WireJob, asm: &Assembly<'_>) -> Result<(), WorkerError> {
    let mut seen: BTreeMap<(BTreeSet<u32>, BTreeSet<u32>), &str> = BTreeMap::new();
    for tie in &job.ties {
        let name = tie.name.as_str();
        if tie.main.is_empty() || tie.secondary.is_empty() {
            return Err(WorkerError::invalid_hint(
                Some(name),
                "a tie needs faces on both its main and its secondary side",
                "Pick the faces of one body as the main side and the touching faces of the other body as the secondary side.",
            ));
        }
        let main: BTreeSet<u32> = asm.resolve(name, &tie.main)?.into_iter().collect();
        let secondary: BTreeSet<u32> = asm.resolve(name, &tie.secondary)?.into_iter().collect();
        if let Some(&both) = main.intersection(&secondary).next() {
            return Err(WorkerError::invalid_hint(
                Some(name),
                format!("face '{}' is on both sides of the tie (a face cannot be tied to itself)", asm.face_label(both)),
                "Put each face on one side of the tie only.",
            ));
        }
        if let Some(t) = tie.position_tolerance_m
            && !(t.is_finite() && t > 0.0)
        {
            return Err(WorkerError::invalid(Some(name), format!("a tie's position tolerance must be a positive length, got {t}")));
        }
        let key = if main <= secondary { (main, secondary) } else { (secondary, main) };
        if let Some(first) = seen.insert(key, name) {
            return Err(WorkerError::invalid_hint(
                Some(name),
                format!("tie '{name}' bonds the same faces as tie '{first}'"),
                "Tie each interface once, in one direction only; remove the duplicate tie.",
            ));
        }
    }
    Ok(())
}

/// The checks every analysis shares: protocol, every body's geometry and material, finite values,
/// face references (of the supports, active loads and local mesh sizes) and the ties.
fn validate_common(job: &WireJob, asm: &Assembly<'_>) -> Result<(), WorkerError> {
    if job.protocol_version != PROTOCOL_VERSION {
        return Err(WorkerError::ProtocolMismatch(job.protocol_version));
    }
    let mut ids = BTreeSet::new();
    for body in &asm.bodies {
        let owner = if asm.is_multi() { format!("body '{}'", body.id) } else { "geometry".to_string() };
        if asm.is_multi() && (body.id.trim().is_empty() || !ids.insert(body.id)) {
            return Err(WorkerError::invalid_hint(
                Some(&owner),
                "every body of an assembly needs its own, non-empty id",
                "Give each body a unique id.",
            ));
        }
        validate_body(body, &owner, job.analysis.uses_structural())?;
    }
    if asm.bodies.iter().any(|b| b.mesh.quadratic) && asm.bodies.iter().any(|b| !b.mesh.quadratic) {
        return Err(WorkerError::invalid_hint(
            Some("mesh"),
            "some bodies ask for quadratic elements and others for linear ones",
            "Use quadratic (or linear) elements on every body of the assembly.",
        ));
    }
    validate_values(job, asm)?;
    for (owner, r) in job_face_refs(job, asm) {
        asm.resolve(owner, std::slice::from_ref(&r))?;
    }
    validate_distinct_load_faces(job, asm)?;
    validate_ties(job, asm)?;
    nonlinear::validate_contacts(job, asm)
}

/// Refuses a load that names one face twice (by name or by body reference): a force is spread
/// over its faces' summed area, so a repeated face would halve it, and a shell pressure would act
/// twice on that face. Separate loads on one face still add up.
fn validate_distinct_load_faces(job: &WireJob, asm: &Assembly<'_>) -> Result<(), WorkerError> {
    for l in active_loads(job) {
        let refs = l.resolved_face_refs();
        let mut seen = BTreeSet::new();
        for (r, fid) in refs.iter().zip(asm.resolve(l.name(), &refs)?) {
            if !seen.insert(fid) {
                return Err(WorkerError::invalid_hint(
                    Some(l.name()),
                    format!(
                        "face '{}' is listed more than once in this load, so it would count twice and the load would act at the wrong strength",
                        asm.ref_label(r)
                    ),
                    "List each face once; to load a face harder, raise the load's value or add a separate load on it.",
                ));
            }
        }
    }
    Ok(())
}

/// The (point, direction) pairs the supports of one body hold.
type HeldPairs = Vec<([f64; 3], [f64; 3])>;

/// Per body: the (point, direction) pairs its supports hold, from the CAD triangulation's
/// vertices on each supported face (so it runs before meshing).
fn held_motions(job: &WireJob, asm: &Assembly<'_>) -> Result<Vec<HeldPairs>, WorkerError> {
    let g: &WireGeometry = &asm.geometry;
    let pos = |v: u32| g.positions_m.get(v as usize).copied();
    // Per body: the held (point, direction) pairs on its faces.
    let mut held: Vec<HeldPairs> = vec![Vec::new(); asm.bodies.len()];
    let push = |held: &mut Vec<HeldPairs>, body: usize, pair: ([f64; 3], [f64; 3])| {
        if let Some(list) = held.get_mut(body) {
            list.push(pair);
        }
    };
    for c in &job.constraints {
        let fids = asm.resolve(c.name(), &c.resolved_face_refs())?;
        let verts: BTreeSet<u32> = fids.iter().flat_map(|&f| supports::face_vertices(g, f)).collect();
        let points = || verts.iter().filter_map(|&v| pos(v).map(|p| (asm.body_of_vertex(v), p)));
        match c {
            WireConstraint::Fixed { .. } => {
                for (b, p) in points() {
                    for a in 0..3 {
                        push(&mut held, b, (p, rigid::cardinal(a)));
                    }
                }
            }
            WireConstraint::Displacement { values_m, .. } => {
                for (a, _) in values_m.iter().enumerate().filter(|(_, v)| v.is_some()) {
                    for (b, p) in points() {
                        push(&mut held, b, (p, rigid::cardinal(a)));
                    }
                }
            }
            WireConstraint::Frictionless { .. } => {
                for &f in &fids {
                    let b = asm.body_of_face(f);
                    for pair in supports::frictionless_directions(g, f) {
                        push(&mut held, b, pair);
                    }
                }
            }
            WireConstraint::Symmetry { name, normal, .. } => {
                let n = supports::symmetry_normal(g, name, &fids, *normal)?;
                for (b, p) in points() {
                    push(&mut held, b, (p, n));
                }
            }
            WireConstraint::Cylindrical { name, origin_m, axis, radial_m, axial_m, tangential_m, .. } => {
                let (o, a) = supports::cylinder_axis(g, name, "cylindrical support", &fids, *origin_m, *axis)?;
                for (b, p) in points() {
                    let (e_r, e_a, e_t) = supports::cylindrical_frame(p, o, a);
                    if let (Some(_), Some(d)) = (radial_m, e_r) {
                        push(&mut held, b, (p, d));
                    }
                    if axial_m.is_some() {
                        push(&mut held, b, (p, e_a));
                    }
                    if let (Some(_), Some(d)) = (tangential_m, e_t) {
                        push(&mut held, b, (p, d));
                    }
                }
            }
            // A prescribed temperature holds no motion.
            WireConstraint::Temperature { .. } => {}
        }
    }
    Ok(held)
}

/// The groups of bodies joined by `links` (directly or through other bodies,
/// [`rigid::clusters`]) that the supports `held` on their bodies leave free, with the motions
/// left free.
fn unheld_groups(asm: &Assembly<'_>, held: &[HeldPairs], links: &[(usize, usize)]) -> Vec<(Vec<usize>, Vec<String>)> {
    let g: &WireGeometry = &asm.geometry;
    let groups = rigid::clusters(asm.bodies.len(), links);
    let mut failures: Vec<(Vec<usize>, Vec<String>)> = Vec::new();
    for group in &groups {
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for &b in group {
            for p in g.positions_m.get(asm.body_vertices(b)).unwrap_or_default() {
                for k in 0..3 {
                    lo[k] = lo[k].min(p[k]);
                    hi[k] = hi[k].max(p[k]);
                }
            }
        }
        let centroid = [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2])];
        let diag = vec3_norm([hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]]);
        let length = if diag.is_finite() && diag > 0.0 { diag } else { 1.0 };
        let pairs: Vec<([f64; 3], [f64; 3])> = group.iter().filter_map(|&b| held.get(b)).flatten().copied().collect();
        let free = rigid::free_rigid_motions(&pairs, centroid, length);
        if !free.is_empty() {
            failures.push((group.clone(), free));
        }
    }
    failures
}

/// Fails with [`WorkerError::UnderConstrained`] when the supports leave a rigid-body motion free.
///
/// Bodies joined by ties (and, in a nonlinear static study, by contact pairs), directly or
/// through other bodies, move as one group ([`rigid::clusters`]); each group must be held in all
/// six motions by the supports on any of its bodies. Uses the CAD triangulation's vertices on
/// each supported face, so it runs before meshing.
fn check_rigid_body_restraint(job: &WireJob, asm: &Assembly<'_>) -> Result<(), WorkerError> {
    let held = held_motions(job, asm)?;
    let mut links = asm.tie_links(&job.ties);
    if job.analysis.is_nonlinear() {
        links.extend(asm.contact_links(&job.contacts));
    }
    let failures = unheld_groups(asm, &held, &links);
    if failures.is_empty() {
        return Ok(());
    }
    if !asm.is_multi() {
        let free_motions = failures.into_iter().flat_map(|(_, f)| f).collect::<Vec<_>>();
        let hint = if job.constraints.is_empty() {
            "Add at least one support: a fixed face, or roller/symmetry supports on enough faces to hold the part still.".to_string()
        } else {
            format!(
                "Add supports that also hold these motions ({}). A fixed face, or roller or symmetry supports on several non-parallel faces, holds all six.",
                free_motions.join("; ")
            )
        };
        return Err(WorkerError::UnderConstrained { free_motions, hint });
    }
    let mut free_motions = Vec::new();
    let mut groups_named = Vec::new();
    for (group, free) in &failures {
        let label = asm.bodies_label(group);
        free_motions.extend(free.iter().map(|m| format!("{label}: {m}")));
        groups_named.push(label);
    }
    let joined = if job.analysis.is_nonlinear() { "ties and contact pairs" } else { "ties" };
    let hint = format!(
        "{} {} not held still: tie {} to a supported body (bonded faces that touch), or add supports that hold {}. Bodies of an assembly are joined only by {joined}.",
        groups_named.join("; "),
        if groups_named.len() == 1 && failures.first().is_some_and(|(g, _)| g.len() == 1) { "is" } else { "are" },
        if groups_named.len() == 1 { "it" } else { "each" },
        if groups_named.len() == 1 { "it" } else { "them" },
    );
    Err(WorkerError::UnderConstrained { free_motions, hint })
}

/// Largest axial part of a bearing force, relative to the force, taken for round-off (FieldCraft
/// refuses anything above its own `BEARING_AXIAL_TOLERANCE`, 1e-8).
const BEARING_AXIAL_RELATIVE: f64 = 1e-9;

/// What a list of B-rep faces covers in the volume mesh.
#[derive(Default)]
struct BoundGroup {
    fids: Vec<u32>,
    nodes: BTreeSet<u32>,
    faces: Vec<ElementFace>,
    /// Curved (quadratic) area, as the solver integrates a traction.
    area: f64,
    /// `∫ x dA` and `∫ dA` over the faces.
    first_moment: [f64; 3],
    moment_area: f64,
}

impl BoundGroup {
    /// The area-weighted centroid of the faces on the mesh's own geometry.
    fn centroid(&self) -> Option<[f64; 3]> {
        (self.moment_area.is_finite() && self.moment_area > 0.0).then(|| self.first_moment.map(|m| m / self.moment_area))
    }
}

/// Name of the FieldCraft step of a static study.
const STATIC_STEP: &str = "Static";
/// Name of the FieldCraft step of a modal study.
const MODAL_STEP: &str = "Modal";
/// Name of the FieldCraft step of a linear buckling study.
const BUCKLE_STEP: &str = "Buckle";
/// Name of the FieldCraft steady heat transfer step of a thermal or thermal-stress study.
const THERMAL_STEP: &str = "thermal";
/// Name of the FieldCraft coupled temperature–displacement step of a thermal-stress study.
const THERMAL_STRESS_STEP: &str = "thermal_stress";
/// Name of the FieldCraft transient heat transfer step of a transient thermal study.
const TRANSIENT_THERMAL_STEP: &str = "transient_thermal";
/// Name of the FieldCraft harmonic step of a harmonic (frequency response) study.
const HARMONIC_STEP: &str = "harmonic";

/// The FieldCraft name of the `idx`-th active load (see [`active_loads`]) called `name`.
pub(crate) fn fc_load_name(idx: usize, name: &str) -> String {
    let mut out = format!("LD_{idx}_{}", sanitize_fc_name("L", name));
    out.truncate(64);
    out
}

/// A validated job's volume mesh and its supported (and, for a static or buckling study, loaded) model.
struct Prepared {
    /// Every body's mesh, merged with disjoint node and element ranges.
    qmesh: QualityMesh,
    model: Model,
    warnings: Vec<String>,
    mesh_elapsed_ms: u64,
    cad_volume_error_rel: Option<f64>,
    /// Where each body lives in `qmesh`, its material and the global CAD faces.
    layout: BodyLayout,
    /// Per tie: the FieldCraft tie name and the user's name.
    tie_names: Vec<(String, String)>,
    /// For every held 1-based secondary tie node: its eliminated mortar weights `[(main_label, w)]`
    /// purely in terms of main-side 1-based node labels (for transient theta heat accounting).
    tie_mortar_weights: BTreeMap<u32, Vec<(u32, f64)>>,
    /// The ties of a linear static study that may take the standard instead of the dual condition.
    joints: consistent::Joints,
    /// The other ties whose meshes are not nested, by FieldCraft name, and why they keep the dual one.
    dual_ties: consistent::Left,
    /// The contact pairs and stabilization springs of a nonlinear static study (empty otherwise).
    contacts: nonlinear::ContactModel,
}

impl SimBackend for FieldCraftBackend {
    fn solve(&self, job: &WireJob, progress: ProgressSink<'_>) -> Result<SolveOutput, WorkerError> {
        // Phase 5C: the fatigue settings are checked before any meshing, and a thin-wall shell
        // study takes its own (surface) pipeline.
        if let Some(cfg) = &job.fatigue {
            fatigue::validate(cfg)?;
        }
        let mut out = if job.analysis.is_cfd() {
            // Phase 5A: a lattice Boltzmann flow study takes its own (voxel) pipeline.
            cfd::solve_cfd_job(job, progress)?
        } else if shell::is_shell_job(job) {
            shell::solve_shell_job(job, progress)?
        } else {
            self.solve_solid(job, progress)?
        };
        if job.fatigue.is_some() && !fatigue::applies(&job.analysis) {
            out.summary.warnings.push(format!("Fatigue settings do not act in a {} study and are ignored", analysis_name(&job.analysis)));
        }
        Ok(out)
    }
}

impl FieldCraftBackend {
    /// Solve a solid (volume mesh) study.
    fn solve_solid(&self, job: &WireJob, progress: ProgressSink<'_>) -> Result<SolveOutput, WorkerError> {
        let prepared = prepare_model(job, progress)?;
        match job.analysis {
            WireAnalysisType::Static => solve_static_job(job, prepared, progress),
            WireAnalysisType::Modal { .. } => modal::solve_modal_job(job, prepared, progress),
            WireAnalysisType::Buckle { .. } => buckle::solve_buckle_job(job, prepared, progress),
            WireAnalysisType::Thermal => thermal::solve_thermal_job(job, prepared, progress),
            WireAnalysisType::ThermalStress { reference_temp_c } => thermal::solve_thermal_stress_job(job, prepared, reference_temp_c, progress),
            WireAnalysisType::NonlinearStatic { .. } => nonlinear::solve_nonlinear_job(job, prepared, progress),
            WireAnalysisType::TransientThermal { end_time_s, dt_s, initial_temp_c, theta } => {
                let settings = thermal::TransientSettings { end_time_s, dt_s, initial_temp_c, theta };
                thermal::solve_transient_thermal_job(job, prepared, &settings, progress)
            }
            WireAnalysisType::Harmonic { start_hz, stop_hz, points, damping_ratio, log_spacing } => {
                let settings = harmonic::HarmonicSettings { start_hz, stop_hz, points, damping_ratio, log_spacing };
                harmonic::solve_harmonic_job(job, prepared, &settings, progress)
            }
            WireAnalysisType::TopologyOpt {
                volume_fraction,
                penalty,
                filter_radius_m,
                max_iterations,
                preserve_bc_regions,
                symmetry_plane,
                crisp_edges,
                min_member_thickness_m,
            } => {
                let settings = topology::TopologySettings {
                    volume_fraction,
                    penalty,
                    filter_radius_m,
                    max_iterations,
                    preserve_bc_regions,
                    symmetry_plane,
                    crisp_edges,
                    min_member_thickness_m,
                };
                topology::solve_topology_job(job, prepared, &settings, progress)
            }
            WireAnalysisType::DropTest { .. } => drop_test::solve_drop_test_job(job, prepared, progress),
            WireAnalysisType::RandomVibration { .. } => psd::solve_psd_job(job, prepared, progress),
            WireAnalysisType::CfdFlow { .. } => cfd::solve_cfd_job(job, progress),
        }
    }
}

/// Solver limits and the thread cap of a job. Without a cap of its own, a job's factorization may
/// take what [`factor_entries_for_memory`] allows on this computer.
fn solver_limits(job: &WireJob) -> (Limits, usize) {
    let mut limits = Limits { max_factor_entries: factor_entries_for_memory(physical_memory_bytes()), ..Limits::default() };
    if let Some(max_dofs) = job.limits.max_dofs {
        limits.max_dofs = max_dofs;
    }
    if let Some(max_factor_entries) = job.limits.max_factor_entries {
        limits.max_factor_entries = max_factor_entries;
    }
    (limits, job.limits.max_threads.unwrap_or_else(default_worker_threads))
}

/// The job's thread cap: `limits.max_threads`, else [`default_worker_threads`].
fn job_threads(job: &WireJob) -> usize {
    solver_limits(job).1
}

/// Run `f` on the job's thread cap (`limits.max_threads`, else [`default_worker_threads`]), for
/// solvers that take their own limits type and so do not use [`solver_limits`]'s.
///
/// The calling thread's progress reporter goes along, so the solver's reports reach a
/// [`progress::Relay`].
fn with_job_threads<R: Send>(job: &WireJob, f: impl FnOnce() -> R + Send) -> R {
    progress::with_threads(job_threads(job), f)
}

/// Adds, for every tie FieldCraft reports with secondary nodes that stay free (no main face
/// within the position tolerance), a warning naming the tie as the user called it.
fn surface_tie_warnings(warnings: &mut Vec<String>, tie_names: &[(String, String)]) {
    let mut extra = Vec::new();
    for (fc_name, user_name) in tie_names {
        let quoted = format!("`{fc_name}`");
        if warnings.iter().any(|w| w.contains("stay free") && w.contains(&quoted)) {
            extra.push(format!(
                "Tie '{user_name}': some nodes of its secondary faces found no main face within the position tolerance and stay free (not bonded); check that the tied faces touch, or raise the tie's position tolerance"
            ));
        }
    }
    warnings.extend(extra);
}

/// Mesh one body (CDT + curved Tet10 quality pipeline) with its own settings and local sizes.
fn mesh_body(body: &BodyRef<'_>, locals: Vec<LocalSize>) -> Result<QualityMesh, WorkerError> {
    let g = body.geometry;
    let surf_opts = SurfaceOptions { weld_distance: g.weld_distance_m, ..SurfaceOptions::default() };
    let surface = BoundarySurface::new(&g.positions_m, &g.triangles, &g.tri_face, &surf_opts)?;
    let cdt_mesh = cdt::tetrahedralize(&surface, &CdtOptions::default())?;
    let analytics: Vec<Option<AnalyticSurface>> = g.faces.iter().map(|f| f.analytic.map(to_analytic)).collect();
    let qopts = QualityOptions {
        size: body.mesh.target_size_m,
        order: if body.mesh.quadratic { Order::Quadratic } else { Order::Linear },
        max_tets: body.mesh.max_tets,
        proximity: body.mesh.layers_through_thickness.unwrap_or(DEFAULT_LAYERS_THROUGH_THICKNESS),
        locals,
        ..QualityOptions::default()
    };
    Ok(tet::quality_mesh(&surface, &cdt_mesh, analytics, &qopts)?)
}

/// Validate a job, mesh every body on its own (CDT + curved Tet10 quality pipeline) and build its
/// FieldCraft model: one material and section per body, the supports, the ties and one analysis
/// step (`Static` or `Buckle` with the job's loads, or `Modal` without them). Static, modal and
/// buckling studies share every line of this.
fn prepare_model(job: &WireJob, progress: ProgressSink<'_>) -> Result<Prepared, WorkerError> {
    progress(WireStage::Validating, "Checking the study", 0.05);
    let mut warnings = Vec::new();
    let asm = Assembly::new(job);
    let steps: Vec<(&str, Procedure)> = match job.analysis {
        WireAnalysisType::Static => {
            validate_job(job, &asm)?;
            vec![(STATIC_STEP, Procedure::Static {})]
        }
        WireAnalysisType::Modal { modes, min_hz, max_hz } => {
            // A free or partly supported body is valid here: its rigid-body modes come out at
            // (near) zero frequency, so the static six-motion check is skipped.
            modal::validate_modal_job(job, &asm, modes, min_hz, max_hz)?;
            if !job.loads.is_empty() {
                warnings.push(modal::LOADS_IGNORED_WARNING.to_string());
            }
            vec![(MODAL_STEP, Procedure::Frequency { modes, min_hz, max_hz })]
        }
        WireAnalysisType::Buckle { modes, shift } => {
            // The preload is a static solve, so the same six-motion support check applies.
            buckle::validate_buckle_job(job, &asm, modes, shift)?;
            vec![(BUCKLE_STEP, Procedure::Buckle { modes, shift })]
        }
        WireAnalysisType::Thermal => {
            // Heat conduction has no rigid-body motion: only the temperature level must be held.
            thermal::validate_thermal_job(job, &asm)?;
            vec![(THERMAL_STEP, Procedure::HeatTransfer { transient: None })]
        }
        WireAnalysisType::ThermalStress { reference_temp_c } => {
            // Both the temperature level and all six rigid-body motions must be held.
            thermal::validate_thermal_stress_job(job, &asm, reference_temp_c)?;
            vec![(THERMAL_STEP, Procedure::HeatTransfer { transient: None }), (THERMAL_STRESS_STEP, Procedure::CoupledTemperatureDisplacement {})]
        }
        WireAnalysisType::NonlinearStatic {
            nonlinear_geometry,
            initial_increment,
            max_increments,
            line_search,
            ref arc_length,
            ref preload_loads,
        } => {
            // Contact pairs count as connections in the six-motion check (see `nonlinear`).
            nonlinear::validate_nonlinear_job(job, &asm, initial_increment, max_increments)?;
            nonlinear::validate_control(job, arc_length.as_ref(), preload_loads)?;
            nonlinear::warn_elastic_materials(&asm, &mut warnings);
            // The arc length and preload paths go on the step once its loads exist (see
            // `nonlinear::solve_nonlinear_job`).
            vec![(nonlinear::NONLINEAR_STEP, nonlinear::procedure(nonlinear_geometry, initial_increment, max_increments, line_search))]
        }
        WireAnalysisType::TransientThermal { end_time_s, dt_s, initial_temp_c, theta } => {
            // Like a steady study, but heat storage replaces the need for a temperature level.
            let settings = thermal::TransientSettings { end_time_s, dt_s, initial_temp_c, theta };
            thermal::validate_transient_thermal_job(job, &asm, &settings)?;
            vec![(TRANSIENT_THERMAL_STEP, settings.procedure())]
        }
        WireAnalysisType::Harmonic { start_hz, stop_hz, points, damping_ratio, log_spacing } => {
            // Inertia holds a free body at every frequency above zero, as in a modal study.
            let settings = harmonic::HarmonicSettings { start_hz, stop_hz, points, damping_ratio, log_spacing };
            harmonic::validate_harmonic_job(job, &asm, &settings)?;
            vec![(HARMONIC_STEP, settings.procedure())]
        }
        WireAnalysisType::TopologyOpt {
            volume_fraction,
            penalty,
            filter_radius_m,
            max_iterations,
            preserve_bc_regions,
            symmetry_plane,
            crisp_edges,
            min_member_thickness_m,
        } => {
            // A linear static model: the optimizer re-scales its element stiffnesses itself.
            let settings = topology::TopologySettings {
                volume_fraction,
                penalty,
                filter_radius_m,
                max_iterations,
                preserve_bc_regions,
                symmetry_plane,
                crisp_edges,
                min_member_thickness_m,
            };
            topology::validate_topology_job(job, &asm, &settings)?;
            vec![(STATIC_STEP, Procedure::Static {})]
        }
        WireAnalysisType::DropTest { .. } => {
            // A free body: the floor is added once the mesh is known (`drop_test`).
            let settings = drop_test::DropSettings::of(&job.analysis)?;
            drop_test::validate_drop_test_job(job, &asm, &settings)?;
            vec![(drop_test::DROP_STEP, settings.placeholder_procedure())]
        }
        WireAnalysisType::RandomVibration { max_modes, .. } => {
            // The modes of the supported structure, superposed under the base PSD (`psd`).
            let settings = psd::PsdSettings::of(&job.analysis)?;
            psd::validate_psd_job(job, &asm, &settings)?;
            if !job.loads.is_empty() {
                warnings.push(psd::LOADS_IGNORED_WARNING.to_string());
            }
            vec![(psd::PSD_STEP, Procedure::Frequency { modes: max_modes, min_hz: None, max_hz: None })]
        }
        WireAnalysisType::CfdFlow { .. } => {
            return Err(WorkerError::Internal("a CFD study is solved on a lattice, not on a volume mesh".into()));
        }
    };
    // Supports and loads a study does not apply (a modal study says so once, above).
    if !matches!(job.analysis, WireAnalysisType::Modal { .. } | WireAnalysisType::RandomVibration { .. }) {
        let study = analysis_name(&job.analysis);
        let (constraints, loads) = (active_constraints(job), active_loads(job));
        for c in job.constraints.iter().filter(|c| !constraints.iter().any(|a| std::ptr::eq(*a, *c))) {
            warnings.push(format!("Support '{}' does not act in a {study} study and is ignored", c.name()));
        }
        for l in job.loads.iter().filter(|l| !loads.iter().any(|a| std::ptr::eq(*a, *l))) {
            warnings.push(format!("Load '{}' does not act in a {study} study and is ignored", l.name()));
        }
    }
    // The steps a support or load acts in: heat items in the conducting steps, mechanical items
    // in the structural ones.
    let step_names = |thermal_item: bool| -> Vec<&str> {
        steps
            .iter()
            .filter(|(_, p)| {
                let conducts = matches!(p, Procedure::HeatTransfer { .. } | Procedure::CoupledTemperatureDisplacement {});
                let structural = !matches!(p, Procedure::HeatTransfer { .. });
                if thermal_item { conducts } else { structural }
            })
            .map(|(name, _)| *name)
            .collect()
    };

    // Resolve face references, flagging any inferred faces used by BCs, loads or ties.
    let resolve = |owner: &str, refs: &[WireFaceRef], warnings: &mut Vec<String>| -> Result<Vec<u32>, WorkerError> {
        let fids = asm.resolve(owner, refs)?;
        for &fid in &fids {
            if asm.geometry.faces.get(fid as usize).is_some_and(|f| f.inferred) {
                warnings.push(format!("{owner}: bound to inferred face '{}' (topology may shift after CAD edits)", asm.face_label(fid)));
            }
        }
        Ok(fids)
    };

    // 1. Volume mesh: each body on its own (no node is shared between bodies).
    progress(WireStage::Meshing, if asm.is_multi() { "Meshing the bodies" } else { "Meshing the part" }, 0.15);
    let mesh_start = Instant::now();
    let mut locals_by_body: Vec<Vec<LocalSize>> = vec![Vec::new(); asm.bodies.len()];
    for (local, refs) in asm.local_sizes(job) {
        let fids = resolve(&local.name, &refs, &mut warnings)?;
        let mut any = false;
        for (b, slot) in locals_by_body.iter_mut().enumerate() {
            let mine: Vec<u32> = fids.iter().copied().filter(|&f| asm.body_of_face(f) == b).collect();
            if mine.is_empty() {
                continue;
            }
            let tris = supports::face_triangles(&asm.geometry, &mine);
            if !tris.is_empty() {
                any = true;
                slot.push(LocalSize { region: Region::Triangles(tris), size: local.target_size_m });
            }
        }
        if !any {
            return Err(WorkerError::invalid(Some(&local.name), "the local mesh size's faces have no triangles"));
        }
    }
    if matches!(job.analysis, WireAnalysisType::DropTest { .. }) {
        drop_test::refine_contacts(job, &asm, &mut locals_by_body)?;
    }
    // The bodies mesh in parallel on the job's thread cap, each exactly as it would alone; the
    // meshes keep body order and the first failing body's error is the one reported.
    let multi = asm.is_multi();
    let meshes = assembly::map_bodies_parallel(asm.bodies.iter().zip(locals_by_body).collect(), job_threads(job), |(body, locals)| {
        let qmesh = mesh_body(body, locals)?;
        if qmesh.report.output.inadmissible > 0 {
            let which = if multi { format!(" of body '{}'", body.id) } else { String::new() };
            return Err(WorkerError::MeshQuality(format!("{} inadmissible elements in output mesh{which}", qmesh.report.output.inadmissible)));
        }
        Ok(qmesh)
    })?;
    let face_offsets: Vec<u32> = (0..asm.bodies.len()).map(|b| asm.face_offset(b)).collect();
    let assembly::Merged { mesh: qmesh, node_ranges, elem_ranges } = assembly::merge_meshes(meshes, &face_offsets)?;
    let mesh_elapsed_ms = mesh_start.elapsed().as_millis() as u64;

    // Check volume parity if CAD volume was supplied (for every body).
    let cad_volume_error_rel = asm.geometry.cad_volume_m3.map(|cad_v| ((qmesh.report.volume - cad_v) / cad_v.max(1e-30)).abs());
    if let Some(err) = cad_volume_error_rel
        && err > 0.05
    {
        warnings.push(format!("Mesh volume differs from CAD volume by {:.2}%", err * 100.0));
    }

    // 2. Assemble FieldCraft Model: strictly disjoint 1-based node and element labels per body.
    progress(WireStage::Assembling, "Building the analysis model", 0.45);
    let mut model = Model::default();
    for (i, &pt) in qmesh.points.iter().enumerate() {
        model.set_node((i + 1) as u32, pt)?;
    }
    for (i, conn) in qmesh.elements.iter().enumerate() {
        let label = (i + 1) as u32;
        let nodes_1based: Vec<u32> = conn.iter().map(|&n| n + 1).collect();
        model.set_element(label, qmesh.kind, nodes_1based)?;
    }

    // One material, element set and solid section per body.
    for (b, (body, elems)) in asm.bodies.iter().zip(&elem_ranges).enumerate() {
        let (mat_name, set_name, sec_name) = if asm.is_multi() {
            (sanitize_fc_name("MAT", &format!("MAT_{b}_{}", body.material.name)), format!("BODY_ELEMS_{b}"), format!("SOLID_SEC_{b}"))
        } else {
            (sanitize_fc_name("MAT", &body.material.name), "ALL_SOLIDS".to_string(), "SOLID_SEC".to_string())
        };
        let m = body.material;
        // A steady thermal study needs no elastic constants: they are passed on only when usable.
        let elastic =
            (job.analysis.uses_structural() || has_valid_elasticity(m)).then_some(Elastic::Isotropic { young: m.young_pa, poisson: m.poisson });
        model.add_material(
            &mat_name,
            Material {
                elastic,
                density: m.density_kg_m3,
                thermal: thermal::fieldcraft_thermal(&job.analysis, m),
                plastic: nonlinear::fieldcraft_plastic(&job.analysis, m),
                ..Material::default()
            },
        )?;
        let labels: Vec<u32> = elems.clone().map(|e| (e + 1) as u32).collect();
        model.add_set(&set_name, Set { elements: labels, ..Set::default() })?;
        model.add_section(
            &sec_name,
            Section { set: set_name, material: mat_name, kind: SectionKind::Solid {}, formulation: Formulation::default(), reference_point: None },
        )?;
    }
    for (name, procedure) in &steps {
        model.add_step(Step::new(*name, procedure.clone()), None)?;
    }

    // Group mesh boundary nodes and element faces by global B-rep face index. Face areas use the
    // curved quadratic geometry (same rule as the solver's traction integral) so a total
    // force spread as a uniform traction sums back to exactly the requested force.
    let mut face_nodes: BTreeMap<u32, BTreeSet<u32>> = BTreeMap::new();
    let mut face_elem_faces: BTreeMap<u32, Vec<ElementFace>> = BTreeMap::new();
    let mut face_areas: BTreeMap<u32, f64> = BTreeMap::new();
    let mut face_moments: BTreeMap<u32, ([f64; 3], f64)> = BTreeMap::new();
    let kind_faces = qmesh.kind.faces();
    for b in &qmesh.boundary {
        let elem_idx = b.tet as usize;
        let elem_label = b.tet + 1;
        let Some(ef_num) = b.element_face() else {
            continue;
        };
        let (Some(conn), Some(face_slots)) = (qmesh.elements.get(elem_idx), kind_faces.get((ef_num as usize).wrapping_sub(1))) else {
            return Err(WorkerError::Internal(format!("boundary face {ef_num} of element {elem_label} is outside the mesh")));
        };
        face_elem_faces.entry(b.face).or_default().push(ElementFace { element: elem_label, face: ef_num });

        let set = face_nodes.entry(b.face).or_default();
        let mut xyz = Vec::with_capacity(face_slots.len());
        for &slot in *face_slots {
            let node = conn.get(slot).copied().ok_or_else(|| WorkerError::Internal(format!("element {elem_label} has no node slot {slot}")))?;
            set.insert(node + 1);
            let p = qmesh
                .points
                .get(node as usize)
                .copied()
                .ok_or_else(|| WorkerError::Internal(format!("element {elem_label} references missing node {node}")))?;
            xyz.push(p);
        }
        *face_areas.entry(b.face).or_insert(0.0) += face_area::element_face_area(&xyz);
        // First moment ∫ x dA on the face's own (curved) geometry, with the solver's rule.
        let moment = face_moments.entry(b.face).or_insert(([0.0; 3], 0.0));
        fieldcraft_model::nodal::integrate_face(&xyz, |shape, nda| {
            let da = vec3_norm(nda);
            for (n, x) in shape.iter().zip(&xyz) {
                for (acc, xk) in moment.0.iter_mut().zip(x) {
                    *acc += n * xk * da;
                }
            }
            moment.1 += da;
        })?;
    }

    // Mesh nodes and element faces of a list of B-rep faces.
    let collect = |owner: &str, refs: &[WireFaceRef], warnings: &mut Vec<String>| -> Result<BoundGroup, WorkerError> {
        let mut out = BoundGroup::default();
        for fid in resolve(owner, refs, warnings)? {
            let empty = || WorkerError::EmptyBoundaryFace { owner: owner.to_string(), face: asm.face_label(fid) };
            out.nodes.extend(face_nodes.get(&fid).ok_or_else(empty)?.iter().copied());
            out.faces.extend_from_slice(face_elem_faces.get(&fid).ok_or_else(empty)?);
            out.area += face_areas.get(&fid).copied().unwrap_or(0.0);
            if let Some((m, a)) = face_moments.get(&fid) {
                for (acc, mk) in out.first_moment.iter_mut().zip(m) {
                    *acc += mk;
                }
                out.moment_area += a;
            }
            out.fids.push(fid);
        }
        Ok(out)
    };

    // Collect constraints, loads and ties before populating the model so thermal studies with
    // bonded interfaces can resolve compatible prescribed temperatures across tied edges without
    // duplicating Dirichlet constraints on secondary tie nodes (while still rejecting genuine
    // temperature conflicts with a thermal-specific hint).
    let g: &WireGeometry = &asm.geometry;
    let mut collected_constraints: Vec<(usize, &WireConstraint, BoundGroup)> = Vec::new();
    for (idx, c) in active_constraints(job).into_iter().enumerate() {
        let group = collect(c.name(), &c.resolved_face_refs(), &mut warnings)?;
        collected_constraints.push((idx, c, group));
    }

    // Apply loads (a modal study has none: see `active_loads`; a buckling study's are its preload).
    for (idx, load) in active_loads(job).into_iter().enumerate() {
        let name = load.name();
        let refs = load.resolved_face_refs();
        let set_name = format!("LOAD_SET_{idx}");
        let load_name = fc_load_name(idx, name);
        let load_name = load_name.as_str();
        let mut add_set = |set: Set| model.add_set(&set_name, set);
        let face_set = |group: &BoundGroup| Set { faces: group.faces.clone(), ..Set::default() };
        let fc_load = match load {
            WireLoad::ForceOnFaces { force_n, .. } => {
                let group = collect(name, &refs, &mut warnings)?;
                if !(group.area.is_finite() && group.area > 0.0) {
                    return Err(WorkerError::MeshQuality(format!("load '{name}' has zero face area")));
                }
                add_set(face_set(&group))?;
                let traction = force_n.map(|f| f / group.area);
                Load::Traction { set: set_name.clone(), vector: traction }
            }
            WireLoad::Pressure { pressure_pa, .. } => {
                add_set(face_set(&collect(name, &refs, &mut warnings)?))?;
                Load::Pressure { set: set_name.clone(), magnitude: *pressure_pa }
            }
            WireLoad::Gravity { acceleration_m_s2, .. } => Load::Gravity { acceleration: *acceleration_m_s2, set: None },
            WireLoad::RemoteLoad { point_m, force_n, moment_n_m, .. } => {
                let group = collect(name, &refs, &mut warnings)?;
                let point = match point_m {
                    Some(p) => *p,
                    None => group.centroid().ok_or_else(|| WorkerError::MeshQuality(format!("load '{name}' has zero face area")))?,
                };
                add_set(face_set(&group))?;
                Load::RemoteLoad { set: set_name.clone(), point, force: *force_n, moment: *moment_n_m }
            }
            WireLoad::BearingLoad { origin_m, axis, force_n, .. } => {
                let group = collect(name, &refs, &mut warnings)?;
                let (origin, axis) = supports::cylinder_axis(g, name, "bearing load", &group.fids, *origin_m, *axis)?;
                let f = vec3_norm(*force_n);
                if supports::dot(axis, *force_n).abs() > BEARING_AXIAL_RELATIVE * f {
                    return Err(WorkerError::invalid_hint(
                        Some(name),
                        "a bearing load's force must be perpendicular to the cylinder axis",
                        "Apply the axial part of the force as a separate force on the faces.",
                    ));
                }
                add_set(face_set(&group))?;
                Load::BearingLoad { set: set_name.clone(), origin, axis, force: *force_n }
            }
            WireLoad::Centrifugal { angular_velocity_rad_s, point_m, axis, .. } => {
                Load::Centrifugal { angular_velocity: *angular_velocity_rad_s, point: *point_m, axis: *axis, set: None }
            }
            // Heat loads act on element faces (flux, convection) or on the bodies' elements.
            WireLoad::HeatFlux { flux_w_m2, .. } => {
                add_set(face_set(&collect(name, &refs, &mut warnings)?))?;
                Load::SurfaceFlux { set: set_name.clone(), flux: *flux_w_m2 }
            }
            WireLoad::Convection { film_w_m2_k, ambient_temp_c, .. } => {
                add_set(face_set(&collect(name, &refs, &mut warnings)?))?;
                Load::Convection { set: set_name.clone(), film: *film_w_m2_k, sink: thermal::kelvin(*ambient_temp_c) }
            }
            WireLoad::HeatGeneration { body, power_w_m3, .. } => {
                let elements: Vec<u32> = elem_ranges
                    .iter()
                    .enumerate()
                    .filter(|(b, _)| body.is_none_or(|only| only as usize == *b))
                    .flat_map(|(_, r)| r.clone())
                    .filter_map(|e| u32::try_from(e + 1).ok())
                    .collect();
                if elements.is_empty() {
                    return Err(WorkerError::invalid(Some(name), "the heat generation acts on no elements"));
                }
                add_set(Set { elements, ..Set::default() })?;
                Load::HeatSource { set: set_name.clone(), power: *power_w_m3 }
            }
        };
        model.add_load(load_name, fc_load)?;
        for step in step_names(load.is_thermal()) {
            model.set_load_active(step, load_name, true)?;
        }
    }

    // Collect ties.
    let mut collected_ties: Vec<BoundTie<'_>> = Vec::with_capacity(job.ties.len());
    for (idx, tie) in job.ties.iter().enumerate() {
        let name = tie.name.as_str();
        let main = collect(name, &tie.main, &mut warnings)?;
        let secondary = collect(name, &tie.secondary, &mut warnings)?;
        collected_ties.push((idx, tie, main, secondary));
    }

    // B3: Validate all prescribed-temperature conflicts on shared nodes before any tie orientation
    // choice or redundant-node deduplication, regardless of tie direction or constraint order.
    let prescribed_temps = if job.analysis.uses_thermal() { collect_prescribed_temperatures(&collected_constraints)? } else { BTreeMap::new() };

    // B6 / B8 / B10: Analyze bonded ties, prefer the orientation that preserves linear conduction
    // and moment equilibrium (and avoids over-constrained secondary thermal faces), refuse
    // unsupported partial overhangs or structural gaps, and resolve compatible prescribed
    // temperatures across ties using curved sub-facets and exact mortar weights.
    let tie_mortar_weights = if !collected_ties.is_empty() {
        resolve_ties_and_thermal_bcs(&qmesh, job, &prescribed_temps, &mut collected_constraints, &mut collected_ties, &mut warnings)?
    } else {
        BTreeMap::new()
    };
    let mut formulations = tie_formulations(&qmesh, job, &collected_ties);

    // Apply constraints.
    for (idx, c, group) in collected_constraints {
        let name = c.name();
        if matches!(c, WireConstraint::Temperature { .. }) && group.nodes.is_empty() {
            // Every node of this temperature BC was a secondary tie node already held at the same
            // temperature through the tie's main side.
            continue;
        }
        let set_name = format!("BC_SET_{idx}");
        let bc_name = format!("BC_{idx}_{}", sanitize_fc_name("C", name));
        let bc_name = &bc_name[..bc_name.len().min(64)];
        let target = Target::Set(set_name.clone());
        let node_set = || Set { nodes: group.nodes.iter().copied().collect(), ..Set::default() };
        let (set, bc) = match c {
            WireConstraint::Fixed { .. } => {
                (node_set(), BoundaryCondition::Displacement { target, values: [Some(0.0), Some(0.0), Some(0.0), None, None, None] })
            }
            WireConstraint::Displacement { values_m, .. } => {
                (node_set(), BoundaryCondition::Displacement { target, values: [values_m[0], values_m[1], values_m[2], None, None, None] })
            }
            // FieldCraft holds each node along the averaged normal of the set's element faces
            // around it; the face-node list only satisfies the "set has nodes" check.
            WireConstraint::Frictionless { .. } => (
                Set { nodes: group.nodes.iter().copied().collect(), faces: group.faces.clone(), ..Set::default() },
                BoundaryCondition::Frictionless { target },
            ),
            WireConstraint::Symmetry { normal, .. } => {
                let n = supports::symmetry_normal(g, name, &group.fids, *normal)?;
                let plane = fieldcraft_model::Symmetry::from_normal(n)
                    .ok_or_else(|| WorkerError::invalid(Some(name), "the symmetry plane normal must be finite and not zero"))?;
                (node_set(), BoundaryCondition::Symmetry { target, plane })
            }
            WireConstraint::Cylindrical { origin_m, axis, radial_m, axial_m, tangential_m, .. } => {
                let (origin, axis) = supports::cylinder_axis(g, name, "cylindrical support", &group.fids, *origin_m, *axis)?;
                (node_set(), BoundaryCondition::Cylindrical { target, origin, axis, radial: *radial_m, axial: *axial_m, tangential: *tangential_m })
            }
            // FieldCraft temperatures are in kelvin.
            WireConstraint::Temperature { temperature_c, .. } => {
                (node_set(), BoundaryCondition::Temperature { target, value: thermal::kelvin(*temperature_c) })
            }
        };
        model.add_set(&set_name, set)?;
        model.add_boundary_condition(bc_name, bc)?;
        for step in step_names(c.is_thermal()) {
            model.set_boundary_condition_active(step, bc_name, true)?;
        }
    }

    // Bond tied faces: FieldCraft's dual mortar tie makes every secondary node follow the main
    // surface under it (static, modal, buckling and thermal steps alike).
    let mut tie_names = Vec::with_capacity(collected_ties.len());
    let (mut joints, mut dual_ties) = (consistent::Joints::new(), consistent::Left::new());
    for (idx, tie, main, secondary) in collected_ties {
        let name = tie.name.as_str();
        let (main_set, secondary_set) = (format!("TIE_MAIN_{idx}"), format!("TIE_SEC_{idx}"));
        model.add_set(&main_set, Set { faces: main.faces, ..Set::default() })?;
        model.add_set(&secondary_set, Set { faces: secondary.faces, ..Set::default() })?;
        let tie_name = format!("TIE_{idx}_{}", sanitize_fc_name("T", name));
        let tie_name = tie_name[..tie_name.len().min(64)].to_string();
        model.add_tie(&tie_name, fieldcraft_model::Tie { main: main_set, secondary: secondary_set, position_tolerance: tie.position_tolerance_m })?;
        match formulations.remove(&idx) {
            Some(consistent::Formulation::Standard(joint)) => {
                joints.insert(tie_name.clone(), joint);
            }
            Some(consistent::Formulation::Dual(why)) => {
                dual_ties.insert(tie_name.clone(), why);
            }
            None => {}
        }
        tie_names.push((tie_name, tie.name.clone()));
    }

    // Unilateral contact pairs (nonlinear static studies only; validated above): each pair's
    // secondary nodes against its main faces, frictionless or Coulomb.
    let mut contact_names = Vec::with_capacity(job.contacts.len());
    for (idx, contact) in job.contacts.iter().enumerate() {
        let name = contact.name.as_str();
        let main = collect(name, &contact.main, &mut warnings)?;
        let secondary = collect(name, &contact.secondary, &mut warnings)?;
        let (main_set, secondary_set) = (format!("CONTACT_MAIN_{idx}"), format!("CONTACT_SEC_{idx}"));
        model.add_set(&main_set, Set { faces: main.faces, ..Set::default() })?;
        model.add_set(&secondary_set, Set { faces: secondary.faces, ..Set::default() })?;
        let contact_name = format!("CONTACT_{idx}_{}", sanitize_fc_name("C", name));
        let contact_name = contact_name[..contact_name.len().min(64)].to_string();
        let fc = nonlinear::fieldcraft_contact(contact, main_set, secondary_set, &mut warnings);
        model.add_contact(&contact_name, fc)?;
        contact_names.push((contact_name, contact.name.clone()));
    }
    // Bodies held only through contact get weak grounded springs, so the first (still open)
    // contact iteration is not singular.
    let stabilization = if job.analysis.is_nonlinear() && !job.contacts.is_empty() {
        nonlinear::add_stabilization(job, &asm, &mut model, &node_ranges, &mut warnings)?
    } else {
        Vec::new()
    };

    let layout = BodyLayout {
        ids: asm.bodies.iter().map(|b| b.id.to_string()).collect(),
        materials: asm.bodies.iter().map(|b| b.material.clone()).collect(),
        node_ranges,
        elem_ranges,
        faces: asm.geometry.faces.clone(),
    };
    Ok(Prepared {
        qmesh,
        model,
        warnings,
        mesh_elapsed_ms,
        cad_volume_error_rel,
        layout,
        tie_names,
        tie_mortar_weights,
        joints,
        dual_ties,
        contacts: nonlinear::ContactModel { names: contact_names, stabilization },
    })
}

/// Temperature compatibility tolerance (K) for shared nodes and bonded thermal interfaces.
const TEMP_COMPAT_TOL_K: f64 = 1e-6;

/// One linear sub-facet of a main-side tie face (`tri3` or one of the 4 curved sub-triangles of a
/// `tri6` face) for curved/planar thermal BC compatibility checks.
struct ThermalTieSubFacet {
    /// 1-based node labels of the 3 sub-facet vertices.
    nodes: [u32; 3],
    corners: [[f64; 3]; 3],
    reach: f64,
    max_edge: f64,
}

/// B3: Collect every prescribed temperature by 1-based node label and reject any node assigned
/// conflicting temperatures by two boundary conditions before any tie deduplication happens.
fn collect_prescribed_temperatures(constraints: &[(usize, &WireConstraint, BoundGroup)]) -> Result<BTreeMap<u32, (f64, String)>, WorkerError> {
    let mut prescribed: BTreeMap<u32, (f64, String)> = BTreeMap::new();
    for (_, c, group) in constraints {
        if let WireConstraint::Temperature { name, temperature_c, .. } = c {
            let t_k = thermal::kelvin(*temperature_c);
            for &node_label in &group.nodes {
                if let Some((prev_k, prev_name)) = prescribed.get(&node_label) {
                    if (prev_k - t_k).abs() > TEMP_COMPAT_TOL_K {
                        return Err(WorkerError::invalid_hint(
                            Some(name),
                            format!(
                                "node {node_label} has conflicting prescribed temperatures ({:.2} °C from '{}' and {:.2} °C from '{}')",
                                thermal::celsius(*prev_k),
                                prev_name,
                                *temperature_c,
                                name,
                            ),
                            "Use matching temperatures where fixed-temperature boundaries meet, or remove one of the conflicting temperature boundaries.",
                        ));
                    }
                } else {
                    prescribed.insert(node_label, (t_k, name.clone()));
                }
            }
        }
    }
    Ok(prescribed)
}

/// Build the curved linear sub-facets of `main_faces` (`tri3` as 1 triangle; `tri6` split via
/// `fieldcraft_fem::mortar::facets(6)` into 4 triangles through the actual curved mid-side nodes).
fn build_main_subfacets(qmesh: &QualityMesh, main_faces: &[ElementFace], position_tolerance_m: Option<f64>) -> Vec<ThermalTieSubFacet> {
    let kind_faces = qmesh.kind.faces();
    let mut out = Vec::with_capacity(main_faces.len());
    let sub = |a: [f64; 3], b: [f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    for ef in main_faces {
        let Some(conn) = (ef.element as usize).checked_sub(1).and_then(|e| qmesh.elements.get(e)) else {
            continue;
        };
        let Some(slots) = (ef.face as usize).checked_sub(1).and_then(|f| kind_faces.get(f)) else {
            continue;
        };
        let mut nodes = Vec::with_capacity(slots.len());
        let mut pts = Vec::with_capacity(slots.len());
        let mut valid = true;
        for &slot in *slots {
            let Some(&n0) = conn.get(slot) else {
                valid = false;
                break;
            };
            let Some(&p) = qmesh.points.get(n0 as usize) else {
                valid = false;
                break;
            };
            nodes.push(n0 + 1);
            pts.push(p);
        }
        if !valid || pts.len() < 3 || conn.len() < 4 {
            continue;
        }
        let area_vec = fieldcraft_fem::mortar::face_area_vector(&pts).unwrap_or([0.0; 3]);
        let face_area = vec3_norm(area_vec);
        let max_face_edge = vec3_norm(sub(pts[1], pts[0])).max(vec3_norm(sub(pts[2], pts[0]))).max(vec3_norm(sub(pts[2], pts[1])));
        let tet_vol = match (
            qmesh.points.get(conn[0] as usize),
            qmesh.points.get(conn[1] as usize),
            qmesh.points.get(conn[2] as usize),
            qmesh.points.get(conn[3] as usize),
        ) {
            (Some(&a), Some(&b), Some(&c), Some(&d)) => {
                let (u, v, w) = (sub(b, a), sub(c, a), sub(d, a));
                let det = u[0] * (v[1] * w[2] - v[2] * w[1]) - u[1] * (v[0] * w[2] - v[2] * w[0]) + u[2] * (v[0] * w[1] - v[1] * w[0]);
                det.abs() / 6.0
            }
            _ => 0.0,
        };
        let thickness = if tet_vol > 0.0 && face_area > 0.0 { tet_vol / face_area } else { max_face_edge };
        let reach = position_tolerance_m.unwrap_or(0.5 * thickness);
        let Some(sub_facets) = fieldcraft_fem::mortar::facets(pts.len()) else {
            continue;
        };
        for facet in sub_facets {
            if facet.len() < 3 {
                continue;
            }
            let (Some(&n0), Some(&n1), Some(&n2)) = (nodes.get(facet[0]), nodes.get(facet[1]), nodes.get(facet[2])) else {
                continue;
            };
            let (Some(&p0), Some(&p1), Some(&p2)) = (pts.get(facet[0]), pts.get(facet[1]), pts.get(facet[2])) else {
                continue;
            };
            let max_edge = vec3_norm(sub(p1, p0)).max(vec3_norm(sub(p2, p0))).max(vec3_norm(sub(p2, p1)));
            out.push(ThermalTieSubFacet { nodes: [n0, n1, n2], corners: [p0, p1, p2], reach, max_edge });
        }
    }
    out
}

/// Result of projecting one prescribed secondary node onto the main surface's curved sub-facets.
enum SubFacetMatch {
    /// Prescribed main vertices cover `>= 95%` of the projection weights, interpolating to `t_k`.
    Prescribed(f64),
    /// A single prescribed main vertex carries `> 50%` of the weight and disagrees with `t_sec_k`.
    ConflictingVertex(f64),
    /// Main surface at this location is unconstrained (or no sub-facet was within reach).
    Unconstrained,
}

/// Project secondary node `s_label` (at `p_s`) onto the main sub-facets indexed by `grid`.
fn project_prescribed_onto_subfacets(
    s_label: u32,
    p_s: [f64; 3],
    t_sec_k: f64,
    subfacets: &[ThermalTieSubFacet],
    grid: &fieldcraft_fem::contact::Grid,
    candidates: &mut Vec<u32>,
    prescribed: &BTreeMap<u32, (f64, String)>,
) -> SubFacetMatch {
    const ACTIVE_EPS: f64 = 1e-6;
    const PRESCRIBED_COVER_MIN: f64 = 0.95;

    grid.candidates_in(&fieldcraft_fem::contact::bounds(&[p_s], 0.0), candidates);
    let mut best: Option<(&ThermalTieSubFacet, fieldcraft_fem::contact::Projection)> = None;
    for &c in candidates.iter() {
        let Some(sf) = subfacets.get(c as usize) else {
            continue;
        };
        if sf.nodes.contains(&s_label) {
            continue;
        }
        let Some(proj) = fieldcraft_fem::contact::closest_point(&sf.corners, p_s) else {
            continue;
        };
        let lateral_tol = 1e-2 * sf.max_edge.max(1e-6) + 1e-7;
        if proj.gap.abs() > sf.reach || proj.lateral > lateral_tol {
            continue;
        }
        if best.as_ref().is_none_or(|(_, prev)| proj.distance < prev.distance) {
            best = Some((sf, proj));
        }
    }
    let Some((sf, proj)) = best else {
        return SubFacetMatch::Unconstrained;
    };
    let mut w_pres = 0.0;
    let mut wt_pres = 0.0;
    let mut conflict_t = None;
    for (&node_label, &w) in sf.nodes.iter().zip(&proj.weights) {
        if w <= ACTIVE_EPS {
            continue;
        }
        if let Some(&(tk, _)) = prescribed.get(&node_label) {
            w_pres += w;
            wt_pres += w * tk;
            if w > 0.5 && (tk - t_sec_k).abs() > TEMP_COMPAT_TOL_K {
                conflict_t = Some(tk);
            }
        }
    }
    if w_pres >= PRESCRIBED_COVER_MIN {
        return SubFacetMatch::Prescribed(wt_pres / w_pres);
    }
    if let Some(tk) = conflict_t {
        return SubFacetMatch::ConflictingVertex(tk);
    }
    SubFacetMatch::Unconstrained
}

/// Count prescribed secondary nodes whose opposite main surface location is unconstrained (used to
/// prefer putting a prescribed-temperature tied face on the main side when both tie orientations
/// preserve linear conduction).
fn count_unmatched_prescribed_secondary(
    qmesh: &QualityMesh,
    main_faces: &[ElementFace],
    secondary_nodes: &BTreeSet<u32>,
    position_tolerance_m: Option<f64>,
    prescribed: &BTreeMap<u32, (f64, String)>,
) -> usize {
    if !secondary_nodes.iter().any(|n| prescribed.contains_key(n)) {
        return 0;
    }
    let subfacets = build_main_subfacets(qmesh, main_faces, position_tolerance_m);
    if subfacets.is_empty() {
        return 0;
    }
    let boxes: Vec<fieldcraft_fem::contact::Aabb> = subfacets.iter().map(|sf| fieldcraft_fem::contact::bounds(&sf.corners, sf.reach)).collect();
    let grid = fieldcraft_fem::contact::Grid::new(&boxes, 4 * boxes.len() + 64);
    let mut candidates = Vec::new();
    let mut unmatched = 0usize;
    for &s_label in secondary_nodes {
        let Some(&(t_sec_k, _)) = prescribed.get(&s_label) else {
            continue;
        };
        let Some(&p_s) = (s_label as usize).checked_sub(1).and_then(|i| qmesh.points.get(i)) else {
            continue;
        };
        if matches!(
            project_prescribed_onto_subfacets(s_label, p_s, t_sec_k, &subfacets, &grid, &mut candidates, prescribed),
            SubFacetMatch::Unconstrained
        ) {
            unmatched += 1;
        }
    }
    unmatched
}

type BoundTie<'a> = (usize, &'a fx_sim_wire::WireTie, BoundGroup, BoundGroup);

/// Reversing a nested tie changes which nodes FieldCraft eliminates. Keep the selected
/// order if either side interacts with a support, another tie or a coupled load.
/// Fatigue postprocessing leaves the underlying linear static solve eligible.
fn isolated_static_tie(job: &WireJob, constraints: &[(usize, &WireConstraint, BoundGroup)], ties: &[BoundTie<'_>], index: usize) -> bool {
    let Some((_, tie, main, secondary)) = ties.get(index) else { return false };
    let ([a], [b]) = (tie.main.as_slice(), tie.secondary.as_slice()) else { return false };
    let separate = |group: &BoundGroup| main.nodes.is_disjoint(&group.nodes) && secondary.nodes.is_disjoint(&group.nodes);
    job.analysis.is_static()
        && job.contacts.is_empty()
        && !job.loads.iter().any(|l| matches!(l, WireLoad::RemoteLoad { .. }))
        && a.body != b.body
        && constraints.iter().all(|(_, _, group)| separate(group))
        && ties.iter().enumerate().all(|(j, (_, _, m, s))| j == index || (separate(m) && separate(s)))
}

/// Whether a flat tie's main side is much softer than a secondary side of larger elements: the
/// standard condition's equations then converge slowly or not at all, but quickly with the roles
/// reversed, and are as exact.
fn converges_faster_reversed(qmesh: &QualityMesh, job: &WireJob, (_, tie, main, secondary): &BoundTie<'_>) -> bool {
    const MUCH: f64 = 10.0;
    let young = |refs: &[fx_sim_wire::WireFaceRef]| refs.first().and_then(|f| job.bodies.get(f.body as usize)).map(|b| b.material.young_pa);
    let size = |group: &BoundGroup| {
        let faces = assembly::build_mortar_faces(qmesh, &group.faces, None);
        faces.iter().map(|f| f.max_edge).sum::<f64>() / faces.len() as f64
    };
    let standard =
        |a: &BoundGroup, b: &BoundGroup| matches!(consistent::Joint::choose(qmesh, &a.faces, &b.faces), consistent::Formulation::Standard(_));
    matches!((young(&tie.main), young(&tie.secondary)), (Some(m), Some(s)) if s > MUCH * m)
        && size(secondary) > size(main)
        && standard(main, secondary)
        && standard(secondary, main)
}

/// How each tie whose meshes are not nested is held, by tie index: by the standard condition where
/// a linear static study and flat faces allow it, else by FieldCraft's dual one. That is exact on
/// nested meshes, whose ties are left out unless another joint is not nested: then all that can
/// take the standard condition do, as it wants no dual tie on its nodes.
fn tie_formulations(qmesh: &QualityMesh, job: &WireJob, ties: &[BoundTie<'_>]) -> BTreeMap<usize, consistent::Formulation> {
    use consistent::Formulation::{Dual, Standard};
    if !job.analysis.uses_structural() {
        return BTreeMap::new();
    }
    let linear = job.analysis.is_static() && job.contacts.is_empty();
    let mut out: BTreeMap<usize, consistent::Formulation> = ties
        .iter()
        .filter(|(_, _, main, secondary)| !main.faces.is_empty() && !secondary.faces.is_empty())
        .map(|(idx, _, main, secondary)| (*idx, consistent::Joint::choose(qmesh, &main.faces, &secondary.faces)))
        .collect();
    if !linear {
        out.retain(|_, f| !matches!(f, Standard(joint) if joint.nested));
        for f in out.values_mut().filter(|f| matches!(f, Standard(_))) {
            *f = Dual("it is available in linear static studies only");
        }
    } else if out.values().all(|f| !matches!(f, Standard(joint) if !joint.nested)) {
        out.retain(|_, f| matches!(f, Dual(_)));
    }
    out
}

/// B6 / B8 / B10: Analyze every bonded tie in both orientations, choose the orientation that
/// preserves linear fields and avoids over-constrained prescribed secondary faces, refuse
/// unsupported partial overhangs or structural gaps that cannot conserve, and resolve compatible
/// prescribed temperatures across ties. Returns the combined eliminated mortar weights per
/// secondary node for downstream diagnostics (transient theta heat accounting).
fn resolve_ties_and_thermal_bcs(
    qmesh: &QualityMesh,
    job: &WireJob,
    prescribed: &BTreeMap<u32, (f64, String)>,
    constraints: &mut [(usize, &WireConstraint, BoundGroup)],
    ties: &mut [BoundTie<'_>],
    warnings: &mut Vec<String>,
) -> Result<BTreeMap<u32, Vec<(u32, f64)>>, WorkerError> {
    let is_thermal = job.analysis.uses_thermal();
    let is_structural = job.analysis.uses_structural();
    // Nodes carrying a nonzero mechanical prescribed displacement (avoid moving these onto a
    // tie's secondary side when choosing between two otherwise clean orientations).
    let mut nonzero_disp_nodes: BTreeSet<u32> = BTreeSet::new();
    if is_structural {
        for (_, c, group) in constraints.iter() {
            match c {
                WireConstraint::Displacement { values_m, .. } if values_m.iter().any(|v| v.is_some_and(|x| x.abs() > 1e-12)) => {
                    nonzero_disp_nodes.extend(group.nodes.iter().copied());
                }
                WireConstraint::Cylindrical { radial_m, axial_m, tangential_m, .. }
                    if [radial_m, axial_m, tangential_m].iter().any(|v| v.is_some_and(|x| x.abs() > 1e-12)) =>
                {
                    nonzero_disp_nodes.extend(group.nodes.iter().copied());
                }
                _ => {}
            }
        }
    }

    let mut chosen_mortars: Vec<assembly::MortarTieAnalysis> = Vec::with_capacity(ties.len());
    for i in 0..ties.len() {
        // Check whether swapping tie `i` would collide with another tie's main or secondary nodes.
        let can_swap = {
            let new_sec = &ties[i].2.nodes;
            ties.iter()
                .enumerate()
                .filter(|&(j, _)| j != i)
                .all(|(_, (_, _, other_main, other_sec))| new_sec.is_disjoint(&other_main.nodes) && new_sec.is_disjoint(&other_sec.nodes))
        };

        let tie_ref = ties[i].1;
        let pos_tol = tie_ref.position_tolerance_m;
        let tie_name = tie_ref.name.as_str();
        let fwd = assembly::analyze_mortar_tie(qmesh, &ties[i].2.faces, &ties[i].3.faces, &ties[i].3.nodes, pos_tol);
        let rev = assembly::analyze_mortar_tie(qmesh, &ties[i].3.faces, &ties[i].2.faces, &ties[i].2.nodes, pos_tol);

        // Disjoint tie (no nodes within tolerance in either direction): let FieldCraft emit its
        // free-nodes warning without rejecting.
        if fwd.held_nodes == 0 && rev.held_nodes == 0 {
            chosen_mortars.push(fwd);
            continue;
        }

        let fwd_clean = fwd.preserves_linear();
        let rev_clean = rev.preserves_linear();
        let (swap, chosen) = match (fwd_clean, rev_clean) {
            (false, false) => {
                return Err(WorkerError::invalid_hint(
                    Some(tie_name),
                    format!(
                        "tie '{tie_name}' connects faces with a partial or mismatched overlap (forward covers {:.1}% of secondary area with {} uncovered node(s); reversed covers {:.1}% with {} uncovered node(s)) that cannot conserve linear conduction or moment equilibrium",
                        fwd.coverage_ratio * 100.0,
                        fwd.free_nodes,
                        rev.coverage_ratio * 100.0,
                        rev.free_nodes,
                    ),
                    "Split the overhanging faces along their shared contact boundary so one side lies wholly within the other, or make the bonded faces match.",
                ));
            }
            (false, true) => {
                if !can_swap {
                    return Err(WorkerError::invalid_hint(
                        Some(tie_name),
                        format!(
                            "tie '{tie_name}' has an overhanging secondary face ({:.1}% covered, {} uncovered node(s)) and cannot be reoriented because of another tie sharing its faces",
                            fwd.coverage_ratio * 100.0,
                            fwd.free_nodes,
                        ),
                        "Swap the tie's main and secondary faces, or split the overhanging face along the shared contact boundary.",
                    ));
                }
                (true, rev)
            }
            (true, false) => (false, fwd),
            // A coarse Tri6 displacement restricts exactly to each of its subdivisions.
            // With the fine side as main, projection onto the coarse mesh can instead
            // distort the linear traction of pure bending even at perfect moment balance.
            (true, true)
                if rev.secondary_refines_main
                    && !fwd.secondary_refines_main
                    && [&fwd, &rev].iter().all(|m| (m.coverage_ratio - 1.0).abs() <= 1e-9 && !m.has_structural_gap())
                    && isolated_static_tie(job, constraints, ties, i) =>
            {
                warnings.push(format!(
                    "Tie '{tie_name}' uses the finer mesh as secondary to preserve displacement across the joint. The solver reversed the roles of the two bonded faces without changing their selection."
                ));
                (true, rev)
            }
            (true, true)
                if [&fwd, &rev].iter().all(|m| (m.coverage_ratio - 1.0).abs() <= 1e-9 && !m.has_structural_gap())
                    && isolated_static_tie(job, constraints, ties, i)
                    && converges_faster_reversed(qmesh, job, &ties[i]) =>
            {
                warnings.push(format!(
                    "Tie '{tie_name}' uses the stiffer body as main so that the solution converges. The solver reversed the roles of the two bonded faces without changing their selection."
                ));
                (true, rev)
            }
            (true, true) => {
                // Both orientations preserve linear fields. For thermal studies, prefer putting a
                // face with unmatched prescribed temperatures on the main side so secondary nodes
                // are not over-constrained against a coarser unconstrained main mesh (B10).
                let prefer_swap = if is_thermal && !prescribed.is_empty() && can_swap {
                    let rev_hits_nonzero_disp = ties[i].2.nodes.iter().any(|n| nonzero_disp_nodes.contains(n));
                    if rev_hits_nonzero_disp {
                        false
                    } else {
                        let fwd_unmatched = count_unmatched_prescribed_secondary(qmesh, &ties[i].2.faces, &ties[i].3.nodes, pos_tol, prescribed);
                        let rev_unmatched = count_unmatched_prescribed_secondary(qmesh, &ties[i].3.faces, &ties[i].2.nodes, pos_tol, prescribed);
                        fwd_unmatched > rev_unmatched
                    }
                } else {
                    false
                };
                if prefer_swap { (true, rev) } else { (false, fwd) }
            }
        };

        if swap {
            let slot = &mut ties[i];
            std::mem::swap(&mut slot.2, &mut slot.3);
        }

        // B8: Structural mortar ties equate displacements without a rigid-arm moment offset across
        // a physical separation gap; refuse bridged gaps that cannot conserve moment equilibrium.
        if is_structural && chosen.has_structural_gap() {
            return Err(WorkerError::invalid_hint(
                Some(tie_name),
                format!(
                    "tie '{tie_name}' bridges a {:.3} mm gap between faces, which cannot transmit offset moments and would violate moment equilibrium",
                    chosen.mean_gap * 1e3,
                ),
                "Position the bonded faces so they touch directly, or model the bridged connection with solid geometry or a connector.",
            ));
        }

        chosen_mortars.push(chosen);
    }

    if is_thermal && !prescribed.is_empty() {
        resolve_thermal_tie_bcs(qmesh, prescribed, constraints, ties, &chosen_mortars)?;
    }

    let mut combined_weights: BTreeMap<u32, Vec<(u32, f64)>> = BTreeMap::new();
    for mortar in chosen_mortars {
        for (s_label, terms) in mortar.expanded_weights {
            combined_weights.entry(s_label).or_insert(terms);
        }
    }
    Ok(combined_weights)
}

/// For thermal studies with bonded ties, check every prescribed-temperature node on each tie's
/// secondary surface against both the curved sub-facets of the main surface and the exact mortar
/// weights:
/// - Compatible (`|T_sec − T_main| <= 1e-6 K`): drop the redundant Dirichlet constraint on the
///   secondary node so mortar elimination does not fail on a duplicate Kelvin constraint.
/// - Conflicting (`|T_sec − T_main| > 1e-6 K`): reject immediately with a thermal-specific error
///   and [`errors::THERMAL_TIE_PRESCRIBED_HINT`].
/// - Unconstrained on the main side: keep the secondary node's prescribed temperature.
fn resolve_thermal_tie_bcs(
    qmesh: &QualityMesh,
    prescribed: &BTreeMap<u32, (f64, String)>,
    constraints: &mut [(usize, &WireConstraint, BoundGroup)],
    ties: &[BoundTie<'_>],
    mortars: &[assembly::MortarTieAnalysis],
) -> Result<(), WorkerError> {
    let mut redundant: BTreeSet<u32> = BTreeSet::new();

    for ((_, tie, main_group, secondary_group), mortar) in ties.iter().zip(mortars) {
        if mortar.held_nodes == 0 {
            continue;
        }
        let subfacets = build_main_subfacets(qmesh, &main_group.faces, tie.position_tolerance_m);
        let boxes: Vec<fieldcraft_fem::contact::Aabb> = subfacets.iter().map(|sf| fieldcraft_fem::contact::bounds(&sf.corners, sf.reach)).collect();
        let grid = fieldcraft_fem::contact::Grid::new(&boxes, 4 * boxes.len() + 64);
        let mut candidates = Vec::new();

        let conflict_err = |t_sec_k: f64, sec_bc_name: &str, t_main_k: f64| {
            WorkerError::invalid_hint(
                Some(&tie.name),
                format!(
                    "tie '{}' connects conflicting prescribed temperatures ({:.2} °C from '{}' and {:.2} °C on the opposite side)",
                    tie.name,
                    thermal::celsius(t_sec_k),
                    sec_bc_name,
                    thermal::celsius(t_main_k),
                ),
                errors::THERMAL_TIE_PRESCRIBED_HINT,
            )
        };

        for &s_label in &secondary_group.nodes {
            let Some((t_sec_k, sec_bc_name)) = prescribed.get(&s_label) else {
                continue;
            };
            let Some(terms) = mortar.expanded_weights.get(&s_label) else {
                continue;
            };
            let Some(&p_s) = (s_label as usize).checked_sub(1).and_then(|i| qmesh.points.get(i)) else {
                continue;
            };

            // 1. Curved sub-facet projection check (handles planar and curved tri3/tri6 rims).
            match project_prescribed_onto_subfacets(s_label, p_s, *t_sec_k, &subfacets, &grid, &mut candidates, prescribed) {
                SubFacetMatch::Prescribed(t_main_k) => {
                    if (t_main_k - *t_sec_k).abs() <= TEMP_COMPAT_TOL_K {
                        redundant.insert(s_label);
                        continue;
                    }
                    return Err(conflict_err(*t_sec_k, sec_bc_name, t_main_k));
                }
                SubFacetMatch::ConflictingVertex(t_main_k) => {
                    return Err(conflict_err(*t_sec_k, sec_bc_name, t_main_k));
                }
                SubFacetMatch::Unconstrained => {}
            }

            // 2. Exact mortar-row fallback: catches any secondary node whose mortar support is
            //    dominated by prescribed main nodes (including near-repeated rows in FieldCraft).
            let mut w_pres_sum = 0.0;
            let mut wt_pres_sum = 0.0;
            let mut w_free_max = 0.0_f64;
            let mut w_gross = 0.0;
            for &(m_label, w) in terms {
                w_gross += w.abs();
                if let Some(&(tk, _)) = prescribed.get(&m_label) {
                    w_pres_sum += w;
                    wt_pres_sum += w * tk;
                } else {
                    w_free_max = w_free_max.max(w.abs());
                }
            }
            if w_pres_sum.abs() > 0.5 && w_free_max <= 1e-3 * w_gross {
                let t_mortar_k = wt_pres_sum / w_pres_sum;
                if (t_mortar_k - *t_sec_k).abs() <= TEMP_COMPAT_TOL_K {
                    redundant.insert(s_label);
                } else {
                    return Err(conflict_err(*t_sec_k, sec_bc_name, t_mortar_k));
                }
            } else if w_pres_sum > 0.5 {
                let mut sig_pres = terms.iter().filter(|&&(m, w)| w.abs() > 1e-3 * w_gross && prescribed.contains_key(&m)).peekable();
                let all_pres_conflict = sig_pres.peek().is_some()
                    && sig_pres.all(|&(m, _)| prescribed.get(&m).is_some_and(|&(tk, _)| (tk - *t_sec_k).abs() > TEMP_COMPAT_TOL_K));
                if all_pres_conflict {
                    return Err(conflict_err(*t_sec_k, sec_bc_name, wt_pres_sum / w_pres_sum));
                }
            }
        }
    }

    if !redundant.is_empty() {
        for (_, c, group) in constraints.iter_mut() {
            if matches!(c, WireConstraint::Temperature { .. }) {
                group.nodes.retain(|n| !redundant.contains(n));
            }
        }
    }
    Ok(())
}

/// Solve a prepared static study and recover its stresses, surface field and summary.
fn solve_static_job(job: &WireJob, prepared: Prepared, progress: ProgressSink<'_>) -> Result<SolveOutput, WorkerError> {
    let Prepared {
        qmesh,
        model,
        mut warnings,
        mesh_elapsed_ms,
        cad_volume_error_rel,
        layout,
        tie_names,
        tie_mortar_weights,
        joints,
        mut dual_ties,
        ..
    } = prepared;
    // 3. Solve static step (respecting thread cap).
    progress(WireStage::Solving, "Solving", 0.55);
    let solve_start = Instant::now();
    let (limits, threads) = solver_limits(job);
    let res = fieldcraft_parallel::with_threads(threads, || {
        if !joints.is_empty() {
            match consistent::solve(&model, STATIC_STEP, &joints, &limits) {
                Ok((res, left)) => {
                    dual_ties.extend(left);
                    return Ok(res);
                }
                Err(e @ fieldcraft_solver::Error::Model(fieldcraft_model::Error::Cancelled)) => return Err(e),
                Err(e) => {
                    warnings.push(format!(
                        "The most accurate stress transfer across the bonded interfaces did not solve ({e}); a less accurate one was used"
                    ));
                    let why = match e {
                        fieldcraft_solver::Error::Limit(_) => consistent::TOO_LARGE,
                        _ => "it did not solve",
                    };
                    dual_ties.extend(joints.iter().filter(|(_, j)| !j.nested).map(|(name, _)| (name.clone(), why)));
                }
            }
        }
        solve_static(&model, Some(STATIC_STEP), &limits)
    })?;
    let solve_elapsed_ms = solve_start.elapsed().as_millis() as u64;

    progress(WireStage::RecoveringStress, "Recovering stresses", 0.85);
    let timing = Timing { mesh_elapsed_ms, solve_elapsed_ms, cad_volume_error_rel };
    let mut results = static_results(job, &qmesh, &layout, &res, warnings, &tie_names, timing);
    apply_equilibrium_diagnostics(&mut results.summary, &model, STATIC_STEP, &qmesh, &layout, &res, 0.0);
    let dual = joint_check::DualTies { ties: &dual_ties, names: &tie_names, weights: &tie_mortar_weights };
    let (solved, part) = (joint_check::Solved::step(&model, STATIC_STEP, &qmesh, &res), joint_check::Part::of(&res, &|_| 1.0));
    results.summary.warnings.extend(fieldcraft_parallel::with_threads(threads, || joint_check::warnings(&dual, &solved, &part, &limits))?);
    let volume_vtu = if job.export_volume_vtu { Some(vtu::volume_vtu(&qmesh, &res, &layout.cell_body_ids())?) } else { None };
    results.finish(job, &qmesh, &res, volume_vtu, &[])
}

/// Relative force or moment equilibrium residual above which a trust warning is surfaced.
const EQUILIBRIUM_WARN_REL: f64 = 1e-3;

/// Append explicit equilibrium trust warnings when force or moment residuals exceed
/// [`EQUILIBRIUM_WARN_REL`], and remove FieldCraft's spurious relative-imbalance warning when
/// gross-scale force equilibrium is satisfied (e.g. opposing equal pressures whose net sum
/// cancels to zero).
fn apply_equilibrium_warnings(
    warnings: &mut Vec<String>,
    force_residual_n: f64,
    force_scale_n: f64,
    force_err_rel: f64,
    moment_residual_n_m: f64,
    moment_scale_n_m: f64,
    moment_err_rel: f64,
) {
    if force_err_rel <= 1e-6 {
        warnings.retain(|w| !w.starts_with("loads and reactions differ by "));
    }
    if moment_err_rel.is_finite() && moment_err_rel > EQUILIBRIUM_WARN_REL && moment_residual_n_m > 1e-12 {
        warnings.push(format!(
            "Moment equilibrium residual is {moment_residual_n_m:.3e} N·m ({:.2}% of scale {moment_scale_n_m:.3e} N·m) — check bonded ties, gaps, or supports before trusting the results",
            moment_err_rel * 100.0,
        ));
    }
    if force_err_rel.is_finite()
        && force_err_rel > EQUILIBRIUM_WARN_REL
        && force_residual_n > 1e-12
        && !warnings.iter().any(|w| w.starts_with("loads and reactions differ by "))
    {
        warnings.push(format!(
            "Force equilibrium residual is {force_residual_n:.3e} N ({:.2}% of scale {force_scale_n:.3e} N) — check supports, ties, or convergence before trusting the results",
            force_err_rel * 100.0,
        ));
    }
}

/// Compute exact gross-scale force equilibrium and centroidal moment equilibrium for a solved
/// static or thermal-stress step, populating Protocol v4's equilibrium fields on `summary`.
pub(crate) fn apply_equilibrium_diagnostics(
    summary: &mut WireResultSummary,
    model: &Model,
    step_name: &str,
    qmesh: &QualityMesh,
    layout: &BodyLayout,
    res: &fieldcraft_solver::StaticResult,
    min_force_scale_n: f64,
) {
    apply_equilibrium_diagnostics_full(summary, model, step_name, qmesh, layout, res, min_force_scale_n, false, &|_| 1.0, &[]);
}

/// Full equilibrium diagnostic supporting linear, thermal-stress and nonlinear static steps
/// (including deformed lever arms and follower pressures when `deformed == true`, per-load
/// factors/paths via `load_scale`, and grounded stabilization springs).
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_equilibrium_diagnostics_full(
    summary: &mut WireResultSummary,
    model: &Model,
    step_name: &str,
    qmesh: &QualityMesh,
    layout: &BodyLayout,
    res: &fieldcraft_solver::StaticResult,
    min_force_scale_n: f64,
    deformed: bool,
    load_scale: &dyn Fn(&str) -> f64,
    stabilization: &[nonlinear::Stabilized],
) {
    let (centroid, l_char) = mesh_centroid_and_diag(qmesh);
    let n = qmesh.points.len();
    let solver_idx = label_index(&res.nodes);
    let node_pos = |i0: usize| -> [f64; 3] {
        let p = qmesh.points.get(i0).copied().unwrap_or(centroid);
        if !deformed {
            return p;
        }
        let u = u32::try_from(i0 + 1).ok().and_then(|lbl| solver_idx.get(&lbl)).and_then(|&ri| res.displacement.get(ri)).copied().unwrap_or_default();
        [p[0] + u[0], p[1] + u[1], p[2] + u[2]]
    };

    let mut f_applied = vec![[0.0_f64; 3]; n];
    let add_node = |vec: &mut [[f64; 3]], label_1based: u32, force: [f64; 3], scale: f64| {
        if !(scale.is_finite() && scale != 0.0) {
            return;
        }
        if let Some(slot) = (label_1based as usize).checked_sub(1).and_then(|i| vec.get_mut(i)) {
            for (acc, &f) in slot.iter_mut().zip(&force) {
                let fk = f * scale;
                if fk.is_finite() {
                    *acc += fk;
                }
            }
        }
    };

    if let (Ok(resolved), Some(step)) = (model.resolve(), model.step(step_name)) {
        for load_name in &step.loads {
            let Some(load) = model.load(load_name) else { continue };
            let scale = load_scale(load_name);
            if !(scale.is_finite() && scale != 0.0) {
                continue;
            }
            match load {
                Load::Force { .. }
                | Load::Traction { .. }
                | Load::HydrostaticPressure { .. }
                | Load::BearingLoad { .. }
                | Load::RemoteLoad { .. } => {
                    for &(label, force) in resolved.nodal_loads.get(load_name).map(Vec::as_slice).unwrap_or_default() {
                        add_node(&mut f_applied, label, force, scale);
                    }
                }
                Load::Pressure { set, magnitude } => {
                    let faces = resolved.sets.get(set).map(|s| s.faces.as_slice()).unwrap_or_default();
                    for fc in faces {
                        let Some(labels) = model.face_nodes(*fc) else { continue };
                        let mut xyz = Vec::with_capacity(labels.len());
                        let mut ok = true;
                        for &lbl in &labels {
                            if let Some(i0) = (lbl as usize).checked_sub(1).filter(|&i| i < n) {
                                xyz.push(node_pos(i0));
                            } else {
                                ok = false;
                                break;
                            }
                        }
                        if !ok {
                            continue;
                        }
                        if let Ok(forces) = fieldcraft_fem::face::pressure(&xyz, *magnitude * scale) {
                            for (&lbl, force) in labels.iter().zip(forces) {
                                add_node(&mut f_applied, lbl, force, 1.0);
                            }
                        }
                    }
                }
                Load::Gravity { acceleration, set } => {
                    let chosen = set.as_ref().map(|s| resolved.sets.get(s).map(|r| r.elements.as_slice()).unwrap_or_default());
                    for (e, conn) in qmesh.elements.iter().enumerate() {
                        let label = (e + 1) as u32;
                        if chosen.is_some_and(|c| c.binary_search(&label).is_err()) {
                            continue;
                        }
                        let Some(rho) = layout.material_of_element(e).and_then(|m| m.density_kg_m3).filter(|d| d.is_finite() && *d > 0.0) else {
                            continue;
                        };
                        let mut xyz = Vec::with_capacity(conn.len());
                        let mut ok = true;
                        for &ni in conn {
                            if let Some(&p) = qmesh.points.get(ni as usize) {
                                xyz.push(p);
                            } else {
                                ok = false;
                                break;
                            }
                        }
                        if !ok {
                            continue;
                        }
                        if let Ok(solid) = fieldcraft_fem::element::Solid::new(qmesh.kind, &xyz, fieldcraft_fem::element::Formulation::Full)
                            && let Ok(forces) = solid.body_force(acceleration.map(|a| rho * a))
                        {
                            for (&ni, force) in conn.iter().zip(forces) {
                                add_node(&mut f_applied, ni + 1, force, scale);
                            }
                        }
                    }
                }
                Load::Centrifugal { angular_velocity, point, axis, set } => {
                    let chosen = set.as_ref().map(|s| resolved.sets.get(s).map(|r| r.elements.as_slice()).unwrap_or_default());
                    for (e, conn) in qmesh.elements.iter().enumerate() {
                        let label = (e + 1) as u32;
                        if chosen.is_some_and(|c| c.binary_search(&label).is_err()) {
                            continue;
                        }
                        let Some(rho) = layout.material_of_element(e).and_then(|m| m.density_kg_m3).filter(|d| d.is_finite() && *d > 0.0) else {
                            continue;
                        };
                        let mut xyz = Vec::with_capacity(conn.len());
                        let mut ok = true;
                        for &ni in conn {
                            if let Some(&p) = qmesh.points.get(ni as usize) {
                                xyz.push(p);
                            } else {
                                ok = false;
                                break;
                            }
                        }
                        if !ok {
                            continue;
                        }
                        if let Ok(solid) = fieldcraft_fem::element::Solid::new(qmesh.kind, &xyz, fieldcraft_fem::element::Formulation::Full)
                            && let Ok(forces) = solid.body_force_field(|x| {
                                fieldcraft_model::centrifugal_acceleration(*angular_velocity, *point, *axis, x).map(|a| rho * a)
                            })
                        {
                            for (&ni, force) in conn.iter().zip(forces) {
                                add_node(&mut f_applied, ni + 1, force, scale);
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }

    let mut nodal_applied_gross = 0.0_f64;
    let mut applied_moment = [0.0_f64; 3];
    let mut nodal_applied_moment_gross = 0.0_f64;
    for (i0, f) in f_applied.iter().enumerate() {
        let fn_norm = vec3_norm(*f);
        if fn_norm > 0.0 {
            nodal_applied_gross += fn_norm;
            let p = node_pos(i0);
            let r = [p[0] - centroid[0], p[1] - centroid[1], p[2] - centroid[2]];
            let m = vec3_cross(r, *f);
            for k in 0..3 {
                applied_moment[k] += m[k];
            }
            nodal_applied_moment_gross += vec3_norm(m);
        }
    }

    let mut nodal_reaction_gross = 0.0_f64;
    let mut reaction_moment = [0.0_f64; 3];
    let mut nodal_reaction_moment_gross = 0.0_f64;
    for (idx, &label) in res.nodes.iter().enumerate() {
        let rf = res.reaction.get(idx).copied().unwrap_or_default();
        let rm = res.reaction_moment.get(idx).copied().unwrap_or_default();
        let rf_norm = vec3_norm(rf);
        let rm_norm = vec3_norm(rm);
        if rf_norm > 0.0 || rm_norm > 0.0 {
            nodal_reaction_gross += rf_norm;
            let p = (label as usize).checked_sub(1).map_or(centroid, node_pos);
            let arm = [p[0] - centroid[0], p[1] - centroid[1], p[2] - centroid[2]];
            let cross_r = vec3_cross(arm, rf);
            let m = [cross_r[0] + rm[0], cross_r[1] + rm[1], cross_r[2] + rm[2]];
            for k in 0..3 {
                reaction_moment[k] += m[k];
            }
            nodal_reaction_moment_gross += vec3_norm(m);
        }
    }
    for rp in &res.reference_points {
        let rf = [rp.reaction[0], rp.reaction[1], rp.reaction[2]];
        let rm = [rp.reaction[3], rp.reaction[4], rp.reaction[5]];
        nodal_reaction_gross += vec3_norm(rf);
        let p0 = model.node(rp.label).map_or(centroid, |node| node.xyz);
        let p = if deformed { [p0[0] + rp.displacement[0], p0[1] + rp.displacement[1], p0[2] + rp.displacement[2]] } else { p0 };
        let arm = [p[0] - centroid[0], p[1] - centroid[1], p[2] - centroid[2]];
        let cross_r = vec3_cross(arm, rf);
        let m = [cross_r[0] + rm[0], cross_r[1] + rm[1], cross_r[2] + rm[2]];
        for k in 0..3 {
            reaction_moment[k] += m[k];
        }
        nodal_reaction_moment_gross += vec3_norm(m);
    }

    // Account for grounded stabilizing springs (contact-held nonlinear bodies).
    let mut ground_total = [0.0_f64; 3];
    for stab in stabilization {
        for &label in &stab.nodes {
            let Some(u) = solver_idx.get(&label).and_then(|&ri| res.displacement.get(ri)).copied() else {
                continue;
            };
            let fg = [-stab.stiffness_per_node * u[0], -stab.stiffness_per_node * u[1], -stab.stiffness_per_node * u[2]];
            let fg_norm = vec3_norm(fg);
            if fg_norm > 0.0 && fg_norm.is_finite() {
                for (acc, &v) in ground_total.iter_mut().zip(&fg) {
                    *acc += v;
                }
                nodal_reaction_gross += fg_norm;
                let p = (label as usize).checked_sub(1).map_or(centroid, node_pos);
                let arm = [p[0] - centroid[0], p[1] - centroid[1], p[2] - centroid[2]];
                let m = vec3_cross(arm, fg);
                for (acc, &v) in reaction_moment.iter_mut().zip(&m) {
                    *acc += v;
                }
                nodal_reaction_moment_gross += vec3_norm(m);
            }
        }
    }

    let force_residual_n = vec3_norm([
        res.applied_total[0] + res.reaction_total[0] + ground_total[0],
        res.applied_total[1] + res.reaction_total[1] + ground_total[1],
        res.applied_total[2] + res.reaction_total[2] + ground_total[2],
    ]);
    let moment_equiv_force = vec3_norm(applied_moment).max(vec3_norm(reaction_moment)) / l_char;
    let force_scale_n = nodal_applied_gross
        .max(nodal_reaction_gross)
        .max(vec3_norm(res.applied_total))
        .max(vec3_norm(res.reaction_total))
        .max(moment_equiv_force)
        .max(min_force_scale_n);
    let force_err_rel = if force_scale_n > 1e-12 { force_residual_n / force_scale_n } else { 0.0 };

    let moment_residual_n_m =
        vec3_norm([applied_moment[0] + reaction_moment[0], applied_moment[1] + reaction_moment[1], applied_moment[2] + reaction_moment[2]]);
    let raw_moment_scale = nodal_applied_moment_gross.max(nodal_reaction_moment_gross).max(vec3_norm(applied_moment)).max(vec3_norm(reaction_moment));
    let moment_scale_n_m = (if raw_moment_scale > 1e-12 { raw_moment_scale } else { force_scale_n * l_char }).max(min_force_scale_n * l_char);
    let moment_err_rel = if moment_scale_n_m > 1e-12 { moment_residual_n_m / moment_scale_n_m } else { 0.0 };

    summary.equilibrium_error_rel = force_err_rel;
    summary.equilibrium_force_residual_n = Some(force_residual_n);
    summary.equilibrium_force_scale_n = Some(force_scale_n);
    summary.moment_equilibrium_residual_n_m = Some(moment_residual_n_m);
    summary.moment_equilibrium_error_rel = Some(moment_err_rel);
    apply_equilibrium_warnings(
        &mut summary.warnings,
        force_residual_n,
        force_scale_n,
        force_err_rel,
        moment_residual_n_m,
        moment_scale_n_m,
        moment_err_rel,
    );
}

/// How long meshing and solving took, and how far the mesh volume is from the CAD volume.
#[derive(Debug, Clone, Copy)]
struct Timing {
    mesh_elapsed_ms: u64,
    solve_elapsed_ms: u64,
    cad_volume_error_rel: Option<f64>,
}

/// The surface retains its exact mesh-node mapping until all final-state
/// post-processing has finished, including nonlinear history assembly.
struct StaticResults {
    summary: WireResultSummary,
    surface_field: WireSurfaceField,
    surface_nodes: Vec<u32>,
}

impl StaticResults {
    fn finish(
        self,
        job: &WireJob,
        qmesh: &QualityMesh,
        res: &fieldcraft_solver::StaticResult,
        mut volume_vtu: Option<String>,
        extra: &[(&str, &[f64])],
    ) -> Result<SolveOutput, WorkerError> {
        let Self { mut summary, mut surface_field, surface_nodes } = self;
        let nodal = volume_field::NodalStatic::new(qmesh.points.len(), res);
        let field = fatigue::StressField {
            states: fatigue::NodalStates::averaged(&nodal.stress),
            points: &qmesh.points,
            elements: &qmesh.elements,
            element_stress: &res.elements,
        };
        let fatigue = fatigue::evaluate_mesh(job, &mut summary, &field)?;
        let mut fields = extra.to_vec();
        if let Some(arrays) = &fatigue {
            // For nonlinear statics only the last frame is the solved final state.
            let frame = surface_field.frames.last_mut().ok_or_else(|| WorkerError::Internal("missing final fatigue frame".into()))?;
            arrays.add_to_frame(frame, surface_nodes.iter().map(|&n| n as usize))?;
            fields.extend(arrays.fields());
            if let Some(doc) = &volume_vtu {
                volume_vtu = Some(fatigue::append_fatigue_to_vtu(doc, arrays)?);
            }
        }
        let volume_field = volume_field::from_nodal(qmesh, &nodal, &fields, &mut summary.warnings);
        Ok(SolveOutput { summary, surface_field, volume_vtu: volume_vtu.map(String::into_bytes), volume_field })
    }
}

/// The summary and frame 0 (`"Static"`) surface field of a solved static (or thermal stress)
/// step: displacements, stresses, safety factors, equilibrium, strain energy and diagnostics.
fn static_results(
    job: &WireJob,
    qmesh: &QualityMesh,
    layout: &BodyLayout,
    res: &fieldcraft_solver::StaticResult,
    mut warnings: Vec<String>,
    tie_names: &[(String, String)],
    timing: Timing,
) -> StaticResults {
    let Timing { mesh_elapsed_ms, solve_elapsed_ms, cad_volume_error_rel } = timing;
    warnings.extend(res.warnings.iter().cloned());
    surface_tie_warnings(&mut warnings, tie_names);

    let max_displacement_m = res.displacement.iter().map(|u| vec3_norm(*u)).fold(0.0_f64, f64::max);
    let max_von_mises_pa = res.von_mises.iter().copied().fold(0.0_f64, f64::max);
    // Per body, from that body's own nodes only (a multi-body assembly).
    let body_summaries = static_body_summaries(layout, res);
    let min_safety_factor = if layout.is_multi() {
        complete_safety_factor(body_summaries.iter().map(|b| (b.id.as_str(), b.max_von_mises_pa, b.min_safety_factor)), &mut warnings)
    } else {
        body_safety_factor(job.material.yield_pa, max_von_mises_pa)
    };

    if !matches!(job.analysis, WireAnalysisType::NonlinearStatic { nonlinear_geometry: true, .. }) {
        let solver_idx = label_index(&res.nodes);
        let moved = |n: usize| res.displacement.get(*solver_idx.get(&u32::try_from(n + 1).ok()?)?).copied();
        let remedy = "Use a Nonlinear Static study with large deformation on.";
        if layout.is_multi() {
            let bodies = layout.ids.iter().zip(&layout.node_ranges);
            warnings.extend(
                bodies.filter_map(|(id, nodes)| large_shape_change_warning(shape_change(&qmesh.points, moved, nodes.clone()), Some(id), remedy)),
            );
        } else {
            warnings.extend(large_shape_change_warning(shape_change(&qmesh.points, moved, 0..qmesh.points.len()), None, remedy));
        }
    }

    let applied = res.applied_total;
    let reaction = res.reaction_total;
    let force_residual_n = vec3_norm([applied[0] + reaction[0], applied[1] + reaction[1], applied[2] + reaction[2]]);
    let l_char = mesh_bbox_diag(qmesh);
    let reaction_gross: f64 = res.reaction.iter().map(|r| vec3_norm(*r)).filter(|v| v.is_finite()).sum();
    let load_gross: f64 = active_loads(job)
        .into_iter()
        .map(|l| match l {
            WireLoad::ForceOnFaces { force_n, .. } | WireLoad::BearingLoad { force_n, .. } => vec3_norm(*force_n),
            WireLoad::RemoteLoad { force_n, moment_n_m, .. } => vec3_norm(*force_n) + vec3_norm(*moment_n_m) / l_char,
            _ => 0.0,
        })
        .filter(|v| v.is_finite())
        .sum();
    let force_scale_n = vec3_norm(applied).max(vec3_norm(reaction)).max(reaction_gross).max(load_gross);
    let equilibrium_error_rel = if force_scale_n > 1e-12 { force_residual_n / force_scale_n } else { 0.0 };

    // Approximate external work U = 0.5 * sum(F_ext . u) using reaction + applied work check:
    // For uniform end load / pressure, compute strain energy from nodal stress/displacement or
    // directly from element integration points. Here compute 0.5 * sum(sigma : eps * dV) via
    // nodal reaction/work isn't available without f_ext vector, so compute from elastic tensor.
    let strain_energy_j = compute_strain_energy(&qmesh.points, &qmesh.elements, &res.elements, |e| {
        layout.material_of_element(e).map_or((job.material.young_pa, job.material.poisson), |m| (m.young_pa, m.poisson))
    });

    let (surface_field, surface_nodes) = extract_surface_field(qmesh, res, &layout.faces);
    let surface_max_von_mises_pa = f64::from(surface_field.max_von_mises_pa());
    if max_von_mises_pa > surface_max_von_mises_pa * 1.05 {
        warnings.push(format!(
            "Peak von Mises stress is inside the part ({:.4} MPa), {:.1}% above the highest surface value ({:.4} MPa); the surface contour does not show it",
            max_von_mises_pa * 1e-6,
            (max_von_mises_pa / surface_max_von_mises_pa.max(f64::MIN_POSITIVE) - 1.0) * 100.0,
            surface_max_von_mises_pa * 1e-6
        ));
    }

    // "Can I trust this number?": mesh shape quality and element-to-element stress jumps.
    let mesh_quality = diagnostics::mesh_quality(qmesh);
    let stress_jump = diagnostics::stress_jump(&surface_field, &res.elements);
    if let Some(warning) = stress_jump.as_ref().and_then(|stats| diagnostics::stress_jump_warning(stats, job)) {
        warnings.push(warning);
    }

    let summary = WireResultSummary {
        protocol_version: PROTOCOL_VERSION,
        job_id: job.job_id.clone(),
        study_id: job.study_id.clone(),
        node_count: qmesh.points.len(),
        element_count: qmesh.elements.len(),
        dof_count: res.stats.dofs,
        equation_count: res.stats.equations,
        factor_entries: res.stats.factor_entries,
        mesh_volume_m3: qmesh.report.volume,
        cad_volume_error_rel,
        min_scaled_jacobian: qmesh.report.output.min_scaled_jacobian,
        straightened_edges: qmesh.report.straightened,
        unsnapped_vertices: qmesh.report.unsnapped,
        max_displacement_m,
        max_von_mises_pa,
        min_safety_factor,
        applied_force_n: applied,
        reaction_force_n: reaction,
        equilibrium_error_rel,
        strain_energy_j,
        mesh_elapsed_ms,
        solve_elapsed_ms,
        warnings,
        notes: Vec::new(),
        surface_field_file: Some("surface_field.bin".into()),
        surface_max_von_mises_pa,
        stress_is_nodal_averaged: true,
        worker_fingerprint: worker_info().cache_fingerprint(),
        mesh_quality: Some(mesh_quality),
        stress_jump,
        // Set once `results/mesh.vtu` is on disk (`run_job_folder`).
        volume_vtu_file: None,
        modal: None,
        buckling: None,
        body_summaries,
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
        equilibrium_force_residual_n: Some(force_residual_n),
        equilibrium_force_scale_n: Some(force_scale_n),
        moment_equilibrium_error_rel: None,
        moment_equilibrium_residual_n_m: None,
    };

    StaticResults { summary, surface_field, surface_nodes }
}

/// Positive finite `yield_pa / stress_pa`, or `None` when either input is missing, non-positive
/// or non-finite.
fn body_safety_factor(yield_pa: Option<f64>, stress_pa: f64) -> Option<f64> {
    let sy = yield_pa.filter(|y| y.is_finite() && *y > 0.0)?;
    (stress_pa.is_finite() && stress_pa > 0.0).then(|| sy / stress_pa).filter(|v| v.is_finite() && *v > 0.0)
}

/// A zero-stress body cannot govern. Every stressed body must have a known factor.
fn complete_safety_factor<'a>(bodies: impl IntoIterator<Item = (&'a str, f64, Option<f64>)>, warnings: &mut Vec<String>) -> Option<f64> {
    let mut minimum: Option<f64> = None;
    let mut complete = true;
    for (name, stress, factor) in bodies {
        if stress == 0.0 {
            continue;
        }
        if let Some(value) = factor.filter(|v| v.is_finite() && *v > 0.0) {
            minimum = Some(minimum.map_or(value, |old| old.min(value)));
        } else {
            warnings.push(format!("Safety factor unavailable. Check yield strength for stressed body '{name}'."));
            complete = false;
        }
    }
    minimum.filter(|_| complete)
}

/// A body that changes shape or turns by more than this share of its own size is outside what a
/// small-displacement study can predict: an end-loaded cantilever at 0.1 is about 1% off, and the
/// error grows with the square.
const LARGE_SHAPE_CHANGE: f64 = 0.10;

/// The largest change of shape or turn of the nodes in `nodes` against their size: the range of
/// their displacements over the diagonal of their bounding box. A shift as a whole does not count.
pub(crate) fn shape_change(points: &[[f64; 3]], displacement: impl Fn(usize) -> Option<[f64; 3]>, nodes: std::ops::Range<usize>) -> f64 {
    let empty = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    let (mut at, mut moved) = (empty, empty);
    for n in nodes {
        let (Some(p), Some(u)) = (points.get(n), displacement(n)) else { continue };
        for (range, v) in [(&mut at, p), (&mut moved, &u)] {
            range.0 = std::array::from_fn(|c| range.0[c].min(v[c]));
            range.1 = std::array::from_fn(|c| range.1[c].max(v[c]));
        }
    }
    let span = |(lo, hi): ([f64; 3], [f64; 3])| vec3_norm([hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]]);
    let (size, change) = (span(at), span(moved));
    if size.is_finite() && size > 0.0 && change.is_finite() { change / size } else { 0.0 }
}

/// The warning for a small-displacement result whose shape changed too much, if it did.
pub(crate) fn large_shape_change_warning(change: f64, body: Option<&str>, remedy: &str) -> Option<String> {
    let what = body.map_or_else(|| "The part".to_string(), |b| format!("'{b}'"));
    (change > LARGE_SHAPE_CHANGE).then(|| {
        format!(
            "{what} bends or turns by {:.0}% of its size, too far for this study, which assumes small movement. Displacement and stress may be well off. {remedy}",
            100.0 * change
        )
    })
}

/// Per-body results of a solved multi-body static study (nothing for one body): each body's
/// node and element counts, and its largest displacement and nodal von Mises stress over its own
/// disjoint node range (the nodal average never crosses bodies, whose nodes are distinct).
fn static_body_summaries(layout: &BodyLayout, res: &fieldcraft_solver::StaticResult) -> Vec<WireBodySummary> {
    if !layout.is_multi() {
        return Vec::new();
    }
    let solver_idx = label_index(&res.nodes);
    layout
        .ids
        .iter()
        .enumerate()
        .map(|(b, id)| {
            let nodes = layout.node_ranges.get(b).cloned().unwrap_or(0..0);
            let (mut max_u, mut max_vm) = (0.0_f64, 0.0_f64);
            for n in nodes.clone() {
                let Some(&ri) = u32::try_from(n + 1).ok().and_then(|label| solver_idx.get(&label)) else { continue };
                if let Some(u) = res.displacement.get(ri) {
                    max_u = max_u.max(vec3_norm(*u));
                }
                if let Some(&vm) = res.von_mises.get(ri) {
                    max_vm = max_vm.max(vm);
                }
            }
            let yield_pa = layout.materials.get(b).and_then(|m| m.yield_pa);
            WireBodySummary {
                id: id.clone(),
                node_count: nodes.len(),
                element_count: layout.elem_ranges.get(b).map_or(0, |r| r.len()),
                max_displacement_m: max_u,
                max_von_mises_pa: max_vm,
                min_safety_factor: body_safety_factor(yield_pa, max_vm),
                min_temperature_c: None,
                max_temperature_c: None,
            }
        })
        .collect()
}

/// Per-body node and element counts of a multi-body eigen study (modal or buckling). Mode
/// shapes are normalized and carry no stress, so the displacement and stress entries are zero.
fn count_body_summaries(layout: &BodyLayout) -> Vec<WireBodySummary> {
    if !layout.is_multi() {
        return Vec::new();
    }
    layout
        .ids
        .iter()
        .enumerate()
        .map(|(b, id)| WireBodySummary {
            id: id.clone(),
            node_count: layout.node_ranges.get(b).map_or(0, |r| r.len()),
            element_count: layout.elem_ranges.get(b).map_or(0, |r| r.len()),
            max_displacement_m: 0.0,
            max_von_mises_pa: 0.0,
            min_safety_factor: None,
            min_temperature_c: None,
            max_temperature_c: None,
        })
        .collect()
}

/// The frame 0 (`"Static"`) scalar fields of `FXSF` v2, in wire order.
const STATIC_FIELD_NAMES: [&str; 8] =
    ["von_mises_avg", "von_mises_unavg", "principal_max", "principal_min", "disp_mag", "disp_x", "disp_y", "disp_z"];

/// Principal stresses `[σ1, σ2, σ3]` (largest first) of a FieldCraft stress 6-vector, whose
/// component order is `[σxx, σyy, σzz, τxy, τxz, τyz]` (see `fieldcraft_solver::StaticResult::stress`).
/// The eigenvalues of the symmetric 3×3 tensor come from FieldCraft's closed-form trigonometric
/// solution (O. K. Smith, Commun. ACM 4(4):168, 1961).
fn principal_stresses(s: &[f64; 6]) -> [f64; 3] {
    fieldcraft_fem::principal(s)
}

/// `(min, max)` over the finite values, or `(0, 0)` when there are none.
fn finite_range(values: &[f32]) -> (f32, f32) {
    let mut range: Option<(f32, f32)> = None;
    for &v in values.iter().filter(|v| v.is_finite()) {
        range = Some(range.map_or((v, v), |(lo, hi)| (lo.min(v), hi.max(v))));
    }
    range.unwrap_or((0.0, 0.0))
}

fn scalar_field(name: &str, unit: &str, location: FieldLocation, values: Vec<f32>) -> NamedScalarField {
    let (min_val, max_val) = finite_range(&values);
    NamedScalarField { name: name.into(), unit: unit.into(), location, min_val, max_val, values }
}

/// Extract a compact exterior boundary surface mesh ([`SurfaceMesh`]) with frame 0 (`"Static"`)
/// result fields.
///
/// `von_mises_unavg` is per triangle corner: `res.elements[e].nodal` holds the parent element's own
/// integration-point stress extrapolated to its nodes (in its node order), so each corner shows the
/// stress of the element it belongs to and element-to-element jumps stay visible. `von_mises_avg`,
/// `principal_max` and `principal_min` come from `res.stress`, the nodal average over the elements
/// sharing a node.
fn extract_surface_field(qmesh: &QualityMesh, res: &fieldcraft_solver::StaticResult, faces: &[WireFace]) -> (WireSurfaceField, Vec<u32>) {
    let mut surface = SurfaceMesh::new(qmesh);
    let frame = static_frame(&surface, res, "Static");
    let surface_nodes = std::mem::take(&mut surface.mesh_node);
    (surface.into_field(faces, vec![frame]), surface_nodes)
}

/// One static result frame labelled `label` on `surface`: the [`STATIC_FIELD_NAMES`] fields of
/// [`extract_surface_field`].
fn static_frame(surface: &SurfaceMesh, res: &fieldcraft_solver::StaticResult, label: &str) -> SurfaceFrame {
    // Map 1-based solver node label -> index into `res.displacement` / `res.stress`.
    let solver_idx_of = label_index(&res.nodes);

    let nv = surface.mesh_node.len();
    let mut displacements_m = Vec::with_capacity(nv);
    let mut vm_avg = Vec::with_capacity(nv);
    let mut p_max = Vec::with_capacity(nv);
    let mut p_min = Vec::with_capacity(nv);
    let mut disp_mag = Vec::with_capacity(nv);
    for &mesh_node in &surface.mesh_node {
        let ri = solver_idx_of.get(&(mesh_node + 1)).copied();
        let u = ri.and_then(|ri| res.displacement.get(ri)).copied().unwrap_or_default();
        let s = ri.and_then(|ri| res.stress.get(ri)).copied().unwrap_or_default();
        let vm = ri.and_then(|ri| res.von_mises.get(ri)).copied().unwrap_or(0.0);
        let [s1, _, s3] = principal_stresses(&s);
        displacements_m.push([u[0] as f32, u[1] as f32, u[2] as f32]);
        disp_mag.push(vec3_norm(u) as f32);
        vm_avg.push(vm as f32);
        p_max.push(s1 as f32);
        p_min.push(s3 as f32);
    }

    // Element label = mesh element index + 1; `res.elements` is sorted by label.
    let elem_stress = |elem: usize| {
        let label = u32::try_from(elem + 1).ok()?;
        let at = res.elements.binary_search_by_key(&label, |e| e.label).ok()?;
        res.elements.get(at)
    };
    let mut vm_unavg = Vec::with_capacity(surface.corner_src.len());
    for (k, &(elem, slot)) in surface.corner_src.iter().enumerate() {
        let own = elem_stress(elem).and_then(|es| es.nodal.get(slot)).map(fieldcraft_fem::von_mises);
        // Every solid element has its own nodal stresses; the averaged value is only a guard.
        let fallback = || {
            let corner = surface.tri_indices.get(k / 3).and_then(|t| t.get(k % 3)).copied().unwrap_or(0);
            vm_avg.get(corner as usize).copied().unwrap_or(0.0)
        };
        vm_unavg.push(own.map_or_else(fallback, |v| v as f32));
    }

    let (_, max_displacement_m) = finite_range(&disp_mag);
    let comp = |c: usize| displacements_m.iter().map(|u| u[c]).collect::<Vec<f32>>();
    let fields = vec![
        scalar_field("von_mises_avg", "Pa", FieldLocation::Node, vm_avg),
        scalar_field("von_mises_unavg", "Pa", FieldLocation::TriangleCorner, vm_unavg),
        scalar_field("principal_max", "Pa", FieldLocation::Node, p_max),
        scalar_field("principal_min", "Pa", FieldLocation::Node, p_min),
        scalar_field("disp_mag", "m", FieldLocation::Node, disp_mag),
        scalar_field("disp_x", "m", FieldLocation::Node, comp(0)),
        scalar_field("disp_y", "m", FieldLocation::Node, comp(1)),
        scalar_field("disp_z", "m", FieldLocation::Node, comp(2)),
    ];
    SurfaceFrame { label: label.into(), displacements_m, max_displacement_m: max_displacement_m.max(0.0), fields, value: None, sample_index: None }
}

/// 1-based solver node label -> its index in a solver result's per-node arrays.
fn label_index(labels: &[u32]) -> BTreeMap<u32, usize> {
    labels.iter().enumerate().map(|(i, &label)| (label, i)).collect()
}

/// The exterior boundary of a volume mesh as linear display triangles, shared by every result
/// frame of a [`WireSurfaceField`].
///
/// Quadratic Tet10 boundary faces (6 nodes: `[c0, c1, c2, m01, m12, m20]`) are subdivided 1 -> 4
/// into outward-oriented linear triangles so curved boundaries and quadratic fields render smoothly;
/// `element_edges` keeps only the six curved perimeter segments of each element face, never the
/// three internal subdivision edges.
struct SurfaceMesh {
    /// The 0-based volume mesh node of each surface vertex.
    mesh_node: Vec<u32>,
    positions_m: Vec<[f32; 3]>,
    tri_indices: Vec<[u32; 3]>,
    tri_face: Vec<u32>,
    /// Per display-triangle corner: (parent element index, node slot within that element).
    corner_src: Vec<(usize, usize)>,
    element_edges: Vec<[u32; 2]>,
}

impl SurfaceMesh {
    fn new(qmesh: &QualityMesh) -> Self {
        let mut mesh_to_surf: BTreeMap<u32, u32> = BTreeMap::new();
        let mut surf_mesh_node: Vec<u32> = Vec::new();
        let mut intern_node = |mesh_node_0: u32| -> u32 {
            if let Some(&sidx) = mesh_to_surf.get(&mesh_node_0) {
                return sidx;
            }
            let sidx = surf_mesh_node.len() as u32;
            mesh_to_surf.insert(mesh_node_0, sidx);
            surf_mesh_node.push(mesh_node_0);
            sidx
        };

        let kind_faces = qmesh.kind.faces();
        let mut tri_indices: Vec<[u32; 3]> = Vec::new();
        let mut tri_face: Vec<u32> = Vec::new();
        let mut corner_src: Vec<(usize, usize)> = Vec::new();
        let mut edges: BTreeSet<[u32; 2]> = BTreeSet::new();
        let mut add_edge = |a: u32, b: u32| {
            edges.insert([a.min(b), a.max(b)]);
        };

        for b in &qmesh.boundary {
            let Some(ef_num) = b.element_face() else {
                continue;
            };
            let elem = b.tet as usize;
            let (Some(conn), Some(slots)) = (qmesh.elements.get(elem), kind_faces.get((ef_num as usize).wrapping_sub(1))) else {
                continue;
            };
            let node_at = |k: usize| slots.get(k).and_then(|&s| conn.get(s).map(|&n| (s, n)));
            if slots.len() == 6 {
                let (Some(n0), Some(n1), Some(n2), Some(n01), Some(n12), Some(n20)) =
                    (node_at(0), node_at(1), node_at(2), node_at(3), node_at(4), node_at(5))
                else {
                    continue;
                };
                let (c0, c1, c2) = (intern_node(n0.1), intern_node(n1.1), intern_node(n2.1));
                let (m01, m12, m20) = (intern_node(n01.1), intern_node(n12.1), intern_node(n20.1));
                for (tri, src) in [
                    ([c0, m01, m20], [n0.0, n01.0, n20.0]),
                    ([m01, c1, m12], [n01.0, n1.0, n12.0]),
                    ([m20, m12, c2], [n20.0, n12.0, n2.0]),
                    ([m01, m12, m20], [n01.0, n12.0, n20.0]),
                ] {
                    tri_indices.push(tri);
                    tri_face.push(b.face);
                    corner_src.extend(src.map(|slot| (elem, slot)));
                }
                for (a, z) in [(c0, m01), (m01, c1), (c1, m12), (m12, c2), (c2, m20), (m20, c0)] {
                    add_edge(a, z);
                }
            } else if slots.len() >= 3 {
                let (Some(n0), Some(n1), Some(n2)) = (node_at(0), node_at(1), node_at(2)) else {
                    continue;
                };
                let (c0, c1, c2) = (intern_node(n0.1), intern_node(n1.1), intern_node(n2.1));
                tri_indices.push([c0, c1, c2]);
                tri_face.push(b.face);
                corner_src.extend([n0.0, n1.0, n2.0].map(|slot| (elem, slot)));
                for (a, z) in [(c0, c1), (c1, c2), (c2, c0)] {
                    add_edge(a, z);
                }
            }
        }

        let positions_m = surf_mesh_node
            .iter()
            .map(|&n| {
                let p = qmesh.points.get(n as usize).copied().unwrap_or_default();
                [p[0] as f32, p[1] as f32, p[2] as f32]
            })
            .collect();
        SurfaceMesh { mesh_node: surf_mesh_node, positions_m, tri_indices, tri_face, corner_src, element_edges: edges.into_iter().collect() }
    }

    /// The surface with its result frames and CAD face names.
    fn into_field(self, faces: &[WireFace], frames: Vec<SurfaceFrame>) -> WireSurfaceField {
        WireSurfaceField {
            positions_m: self.positions_m,
            tri_indices: self.tri_indices,
            tri_face: self.tri_face,
            face_names: faces.iter().map(|f| f.persistent_name.clone()).collect(),
            element_edges: self.element_edges,
            frames,
        }
    }
}

/// Computes elastic strain energy U = 0.5 * integral(sigma : eps dV) using element corner volume
/// and mean Gauss-point energy density (exact for constant-strain states, accurate for fine meshes).
/// `material(e)` is `(E, ν)` of mesh element `e` (each body of an assembly has its own).
fn compute_strain_energy(
    points: &[[f64; 3]],
    elements: &[Vec<u32>],
    elem_stresses: &[fieldcraft_solver::ElementStress],
    material: impl Fn(usize) -> (f64, f64),
) -> f64 {
    let mut total = 0.0;
    for (e, (conn, es)) in elements.iter().zip(elem_stresses.iter()).enumerate() {
        let (young, poisson) = material(e);
        let p0 = points[conn[0] as usize];
        let p1 = points[conn[1] as usize];
        let p2 = points[conn[2] as usize];
        let p3 = points[conn[3] as usize];
        let a = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let b = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
        let c = [p3[0] - p0[0], p3[1] - p0[1], p3[2] - p0[2]];
        let det = a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0]);
        let vol = det.abs() / 6.0;
        if es.points.is_empty() {
            continue;
        }
        let mut avg_density = 0.0;
        for pt in &es.points {
            let s = pt.stress;
            // Isotropic complementary strain energy density:
            // u = (1/(2E)) * (sxx^2 + syy^2 + szz^2 - 2*nu*(sxx*syy + syy*szz + szz*sxx) + 2*(1+nu)*(sxy^2 + sxz^2 + syz^2))
            let density = (s[0] * s[0] + s[1] * s[1] + s[2] * s[2] - 2.0 * poisson * (s[0] * s[1] + s[1] * s[2] + s[2] * s[0])
                + 2.0 * (1.0 + poisson) * (s[3] * s[3] + s[4] * s[4] + s[5] * s[5]))
                / (2.0 * young);
            avg_density += density;
        }
        avg_density /= es.points.len() as f64;
        total += avg_density * vol;
    }
    total
}

/// Builds a closed outward-oriented box `[0, lx] x [0, ly] x [0, lz]` in mm, converted to SI metres.
fn build_box_geometry_mm(lx: f64, ly: f64, lz: f64) -> WireGeometry {
    let verts_mm = [[0.0, 0.0, 0.0], [lx, 0.0, 0.0], [lx, ly, 0.0], [0.0, ly, 0.0], [0.0, 0.0, lz], [lx, 0.0, lz], [lx, ly, lz], [0.0, ly, lz]];
    let positions_m: Vec<[f64; 3]> = verts_mm.into_iter().map(mm_to_m).collect();
    // Outward-facing triangles for the 6 faces:
    // 0: X- (x=0), 1: X+ (x=lx), 2: Y- (y=0), 3: Y+ (y=ly), 4: Z- (z=0), 5: Z+ (z=lz)
    let triangles = vec![
        [0, 4, 7],
        [0, 7, 3], // X-
        [1, 2, 6],
        [1, 6, 5], // X+
        [0, 1, 5],
        [0, 5, 4], // Y-
        [3, 7, 6],
        [3, 6, 2], // Y+
        [0, 3, 2],
        [0, 2, 1], // Z-
        [4, 5, 6],
        [4, 6, 7], // Z+
    ];
    let tri_face = vec![0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5];
    let faces = vec![
        WireFace {
            persistent_name: "X_MIN".into(),
            inferred: false,
            cad_area_m2: Some(mm2_to_m2(ly * lz)),
            analytic: Some(WireAnalyticSurface::Plane { point_m: [0.0, 0.0, 0.0], normal: [-1.0, 0.0, 0.0] }),
        },
        WireFace {
            persistent_name: "X_MAX".into(),
            inferred: false,
            cad_area_m2: Some(mm2_to_m2(ly * lz)),
            analytic: Some(WireAnalyticSurface::Plane { point_m: mm_to_m([lx, 0.0, 0.0]), normal: [1.0, 0.0, 0.0] }),
        },
        WireFace {
            persistent_name: "Y_MIN".into(),
            inferred: false,
            cad_area_m2: Some(mm2_to_m2(lx * lz)),
            analytic: Some(WireAnalyticSurface::Plane { point_m: [0.0, 0.0, 0.0], normal: [0.0, -1.0, 0.0] }),
        },
        WireFace {
            persistent_name: "Y_MAX".into(),
            inferred: false,
            cad_area_m2: Some(mm2_to_m2(lx * lz)),
            analytic: Some(WireAnalyticSurface::Plane { point_m: mm_to_m([0.0, ly, 0.0]), normal: [0.0, 1.0, 0.0] }),
        },
        WireFace {
            persistent_name: "Z_MIN".into(),
            inferred: false,
            cad_area_m2: Some(mm2_to_m2(lx * ly)),
            analytic: Some(WireAnalyticSurface::Plane { point_m: [0.0, 0.0, 0.0], normal: [0.0, 0.0, -1.0] }),
        },
        WireFace {
            persistent_name: "Z_MAX".into(),
            inferred: false,
            cad_area_m2: Some(mm2_to_m2(lx * ly)),
            analytic: Some(WireAnalyticSurface::Plane { point_m: mm_to_m([0.0, 0.0, lz]), normal: [0.0, 0.0, 1.0] }),
        },
    ];
    WireGeometry { positions_m, triangles, tri_face, faces, cad_volume_m3: Some(mm3_to_m3(lx * ly * lz)), weld_distance_m: 1e-9 }
}

/// `g` moved rigidly by `offset_m` (metres): its vertices and every analytic surface's anchor.
fn translate_geometry(mut g: WireGeometry, offset_m: [f64; 3]) -> WireGeometry {
    let shift = |p: &mut [f64; 3]| {
        for (c, d) in p.iter_mut().zip(offset_m) {
            *c += d;
        }
    };
    g.positions_m.iter_mut().for_each(shift);
    for face in &mut g.faces {
        match &mut face.analytic {
            Some(WireAnalyticSurface::Plane { point_m, .. }) => shift(point_m),
            Some(WireAnalyticSurface::Cylinder { origin_m, .. }) => shift(origin_m),
            Some(WireAnalyticSurface::Cone { apex_m, .. }) => shift(apex_m),
            Some(WireAnalyticSurface::Sphere { center_m, .. }) | Some(WireAnalyticSurface::Torus { center_m, .. }) => shift(center_m),
            None => {}
        }
    }
    g
}

/// Builds a closed quarter thick-walled cylinder (0..pi/2) with inner radius `ri_mm`, outer radius `ro_mm`, height `h_mm`.
fn build_quarter_cylinder_mm(ri_mm: f64, ro_mm: f64, h_mm: f64, n_theta: usize) -> WireGeometry {
    let mut positions_m = Vec::new();
    // Ring layout: 4 rings of (n_theta + 1) points:
    // 0: inner bottom, 1: outer bottom, 2: inner top, 3: outer top
    let ring_len = n_theta + 1;
    let idx = |ring: usize, i: usize| (ring * ring_len + i) as u32;
    for &(r, z) in &[(ri_mm, 0.0), (ro_mm, 0.0), (ri_mm, h_mm), (ro_mm, h_mm)] {
        for i in 0..=n_theta {
            let th = (std::f64::consts::FRAC_PI_2) * (i as f64) / (n_theta as f64);
            positions_m.push(mm_to_m([r * th.cos(), r * th.sin(), z]));
        }
    }

    let mut triangles = Vec::new();
    let mut tri_face = Vec::new();
    // Faces: 0=INNER_CYL, 1=OUTER_CYL, 2=Z_MIN, 3=Z_MAX, 4=Y_MIN (th=0), 5=X_MIN (th=pi/2)
    for i in 0..n_theta {
        // Z_MIN (normal -Z): outer -> inner gives -Z
        triangles.push([idx(0, i), idx(0, i + 1), idx(1, i + 1)]);
        triangles.push([idx(0, i), idx(1, i + 1), idx(1, i)]);
        tri_face.extend([2, 2]);
        // Z_MAX (normal +Z)
        triangles.push([idx(2, i), idx(3, i + 1), idx(2, i + 1)]);
        triangles.push([idx(2, i), idx(3, i), idx(3, i + 1)]);
        tri_face.extend([3, 3]);
        // OUTER_CYL (normal +r)
        triangles.push([idx(1, i), idx(1, i + 1), idx(3, i + 1)]);
        triangles.push([idx(1, i), idx(3, i + 1), idx(3, i)]);
        tri_face.extend([1, 1]);
        // INNER_CYL (normal -r)
        triangles.push([idx(0, i), idx(2, i + 1), idx(0, i + 1)]);
        triangles.push([idx(0, i), idx(2, i), idx(2, i + 1)]);
        tri_face.extend([0, 0]);
    }
    // Y_MIN (y=0, normal -Y) at i=0
    triangles.push([idx(0, 0), idx(1, 0), idx(3, 0)]);
    triangles.push([idx(0, 0), idx(3, 0), idx(2, 0)]);
    tri_face.extend([4, 4]);
    // X_MIN (x=0, normal -X) at i=n_theta
    triangles.push([idx(0, n_theta), idx(3, n_theta), idx(1, n_theta)]);
    triangles.push([idx(0, n_theta), idx(2, n_theta), idx(3, n_theta)]);
    tri_face.extend([5, 5]);

    let ri_m = ri_mm * 1e-3;
    let ro_m = ro_mm * 1e-3;
    let h_m = h_mm * 1e-3;
    let cad_vol = 0.25 * std::f64::consts::PI * (ro_m * ro_m - ri_m * ri_m) * h_m;

    let faces = vec![
        WireFace {
            persistent_name: "INNER_CYL".into(),
            inferred: false,
            cad_area_m2: Some(0.5 * std::f64::consts::PI * ri_m * h_m),
            analytic: Some(WireAnalyticSurface::Cylinder { origin_m: [0.0, 0.0, 0.0], axis: [0.0, 0.0, 1.0], radius_m: ri_m }),
        },
        WireFace {
            persistent_name: "OUTER_CYL".into(),
            inferred: false,
            cad_area_m2: Some(0.5 * std::f64::consts::PI * ro_m * h_m),
            analytic: Some(WireAnalyticSurface::Cylinder { origin_m: [0.0, 0.0, 0.0], axis: [0.0, 0.0, 1.0], radius_m: ro_m }),
        },
        WireFace {
            persistent_name: "Z_MIN".into(),
            inferred: false,
            cad_area_m2: Some(0.25 * std::f64::consts::PI * (ro_m * ro_m - ri_m * ri_m)),
            analytic: Some(WireAnalyticSurface::Plane { point_m: [0.0, 0.0, 0.0], normal: [0.0, 0.0, -1.0] }),
        },
        WireFace {
            persistent_name: "Z_MAX".into(),
            inferred: false,
            cad_area_m2: Some(0.25 * std::f64::consts::PI * (ro_m * ro_m - ri_m * ri_m)),
            analytic: Some(WireAnalyticSurface::Plane { point_m: [0.0, 0.0, h_m], normal: [0.0, 0.0, 1.0] }),
        },
        WireFace {
            persistent_name: "Y_MIN".into(),
            inferred: false,
            cad_area_m2: Some((ro_m - ri_m) * h_m),
            analytic: Some(WireAnalyticSurface::Plane { point_m: [0.0, 0.0, 0.0], normal: [0.0, -1.0, 0.0] }),
        },
        WireFace {
            persistent_name: "X_MIN".into(),
            inferred: false,
            cad_area_m2: Some((ro_m - ri_m) * h_m),
            analytic: Some(WireAnalyticSurface::Plane { point_m: [0.0, 0.0, 0.0], normal: [-1.0, 0.0, 0.0] }),
        },
    ];

    WireGeometry { positions_m, triangles, tri_face, faces, cad_volume_m3: Some(cad_vol), weld_distance_m: 1e-9 }
}

fn steel_no_poisson() -> WireMaterial {
    WireMaterial {
        name: "Steel-NoPoisson".into(),
        young_pa: 200e9,
        poisson: 0.0,
        density_kg_m3: Some(7850.0),
        yield_pa: Some(250e6),
        conductivity_w_m_k: None,
        thermal_expansion_1_k: None,
        reference_temp_c: None,
        hardening_modulus_pa: None,
        specific_heat_j_kg_k: None,
    }
}

fn steel() -> WireMaterial {
    WireMaterial { name: "Steel".into(), poisson: 0.3, ..steel_no_poisson() }
}

/// 100 x 10 x 10 mm bar clamped at X_MIN and pulled 1000 N along +X on X_MAX.
fn axial_bar_job() -> WireJob {
    WireJob {
        protocol_version: PROTOCOL_VERSION,
        job_id: "axial-bar-100".into(),
        study_id: "axial-bar".into(),
        geometry: build_box_geometry_mm(100.0, 10.0, 10.0),
        material: steel_no_poisson(),
        mesh: WireMeshSettings {
            target_size_m: Some(0.006),
            quadratic: true,
            max_tets: 100_000,
            layers_through_thickness: None,
            local_sizes: Vec::new(),
        },
        constraints: vec![WireConstraint::Fixed { name: "Clamp".into(), face_refs: Vec::new(), face_names: vec!["X_MIN".into()] }],
        loads: vec![WireLoad::ForceOnFaces {
            name: "Pull".into(),
            face_refs: Vec::new(),
            face_names: vec!["X_MAX".into()],
            force_n: [1000.0, 0.0, 0.0],
        }],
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

/// Plane-strain quarter of a thick cylinder (ri 20, ro 40, h 20 mm) with symmetry supports.
fn quarter_cylinder_job(job_id: &str, loads: Vec<WireLoad>) -> WireJob {
    let roller = |name: &str, face: &str, values_m: [Option<f64>; 3]| WireConstraint::Displacement {
        name: name.into(),
        face_refs: Vec::new(),
        face_names: vec![face.into()],
        values_m,
    };
    WireJob {
        protocol_version: PROTOCOL_VERSION,
        job_id: job_id.into(),
        study_id: "quarter-cylinder".into(),
        geometry: build_quarter_cylinder_mm(20.0, 40.0, 20.0, 12),
        material: steel(),
        mesh: WireMeshSettings {
            target_size_m: Some(0.006),
            quadratic: true,
            max_tets: 100_000,
            layers_through_thickness: None,
            local_sizes: Vec::new(),
        },
        constraints: vec![
            roller("SymX", "X_MIN", [Some(0.0), None, None]),
            roller("SymY", "Y_MIN", [None, Some(0.0), None]),
            roller("PlaneStrainZ0", "Z_MIN", [None, None, Some(0.0)]),
            roller("PlaneStrainZ1", "Z_MAX", [None, None, Some(0.0)]),
        ],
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

/// The quarter cylinder with a total force spread over its curved outer face.
fn curved_force_job() -> WireJob {
    quarter_cylinder_job(
        "curved-force-normalization",
        vec![WireLoad::ForceOnFaces {
            name: "OuterPush".into(),
            face_refs: Vec::new(),
            face_names: vec!["OUTER_CYL".into()],
            force_n: [-600.0, -800.0, 0.0],
        }],
    )
}

/// The axial bar with only the given supports (for the rigid-body checks).
fn bar_with_supports(job_id: &str, constraints: Vec<WireConstraint>) -> WireJob {
    WireJob { job_id: job_id.into(), constraints, ..axial_bar_job() }
}

/// Under-supported bars and the free motions each must report.
fn under_constrained_cases() -> Vec<(WireJob, Vec<String>)> {
    let roller = |name: &str, face: &str, values_m: [Option<f64>; 3]| WireConstraint::Displacement {
        name: name.into(),
        face_refs: Vec::new(),
        face_names: vec![face.into()],
        values_m,
    };
    let names = |v: &[&str]| v.iter().map(|s| (*s).to_string()).collect::<Vec<_>>();
    vec![
        (
            bar_with_supports("unsupported-bar", Vec::new()),
            names(&[
                "free to slide along X",
                "free to slide along Y",
                "free to slide along Z",
                "free to rotate about X",
                "free to rotate about Y",
                "free to rotate about Z",
            ]),
        ),
        (
            bar_with_supports("x-only-bar", vec![roller("RollerX", "X_MIN", [Some(0.0), None, None])]),
            names(&["free to slide along Y", "free to slide along Z", "free to rotate about X"]),
        ),
        (
            // Pinned: every translation is held somewhere, but the bar can still swing about
            // the edge where X_MIN meets Y_MIN.
            bar_with_supports(
                "pinned-bar",
                vec![
                    roller("HoldX", "Y_MIN", [Some(0.0), None, None]),
                    roller("HoldY", "X_MIN", [None, Some(0.0), None]),
                    roller("HoldZ", "Z_MIN", [None, None, Some(0.0)]),
                ],
            ),
            names(&["free to rotate about an axis along Z through (0.000, 0.000, 5.000) mm"]),
        ),
    ]
}

fn check(ok: bool, what: &str) -> Result<(), String> {
    if ok { Ok(()) } else { Err(format!("self-test failed: {what}")) }
}

fn no_progress() -> impl FnMut(WireStage, &str, f32) {
    |_, _, _| {}
}

/// Relative error between the force the solver applied and the force requested.
fn force_error_rel(applied: [f64; 3], requested: [f64; 3]) -> f64 {
    let diff = [applied[0] - requested[0], applied[1] - requested[1], applied[2] - requested[2]];
    vec3_norm(diff) / vec3_norm(requested).max(f64::MIN_POSITIVE)
}

fn run_self_tests() -> Result<(), Box<dyn std::error::Error>> {
    let backend = FieldCraftBackend;

    // --- Gate 1A: 100x10x10 mm Axial Bar ---
    let bar_100 = axial_bar_job();
    let (r100, sf100) = backend.run_static(&bar_100, &mut no_progress())?;
    let sf_bytes = sf100.to_bytes().map_err(|e| format!("surface field encode: {e}"))?;
    let sf_decoded = WireSurfaceField::from_bytes(&sf_bytes).map_err(|e| format!("surface field decode: {e}"))?;
    check(sf100 == sf_decoded, "surface field binary roundtrip mismatch")?;
    check(!sf100.tri_indices.is_empty(), "empty surface field")?;
    println!("=== Gate 1A: Axial Bar 100x10x10 mm ===");
    println!(
        "  nodes={} elems={} dofs={} surf_verts={} surf_tris={} ({:.1} KiB) u_max={:.6} mm (expected 0.005000 mm) vm_max={:.4} MPa (expected 10.0000 MPa) vm_surf_max={:.4} MPa R_x={:.3} N (expected -1000.000 N) U={:.6} J (expected 0.002500 J) eq_err={:.2e}",
        r100.node_count,
        r100.element_count,
        r100.dof_count,
        sf100.positions_m.len(),
        sf100.tri_indices.len(),
        sf_bytes.len() as f64 / 1024.0,
        r100.max_displacement_m * 1e3,
        r100.max_von_mises_pa * 1e-6,
        r100.surface_max_von_mises_pa * 1e-6,
        r100.reaction_force_n[0],
        r100.strain_energy_j,
        r100.equilibrium_error_rel
    );
    check((r100.max_displacement_m - 5e-6).abs() / 5e-6 < 1e-4, "axial bar u mismatch")?;
    check((r100.max_von_mises_pa - 10e6).abs() / 10e6 < 1e-4, "axial bar sigma mismatch")?;
    check((r100.surface_max_von_mises_pa - 10e6).abs() / 10e6 < 1e-4, "axial bar surface sigma mismatch")?;
    check((r100.reaction_force_n[0] + 1000.0).abs() < 1e-4, "axial bar reaction mismatch")?;
    check((r100.strain_energy_j - 0.0025).abs() / 0.0025 < 1e-3, "axial bar energy mismatch")?;
    check(r100.equilibrium_error_rel < 1e-9, "axial bar equilibrium mismatch")?;
    check(r100.stress_is_nodal_averaged, "stress recovery flag")?;
    check(r100.worker_fingerprint == worker_info().cache_fingerprint(), "worker fingerprint")?;
    let names: Vec<&str> = sf100.frame0().map(|f| f.fields.iter().map(|x| x.name.as_str()).collect()).unwrap_or_default();
    check(names == STATIC_FIELD_NAMES, "FXSF v2 static field set")?;
    let field_max = |name: &str| sf100.field(0, name).map_or(f32::NAN, |f| f.max_val);
    println!(
        "  FXSF v2: faces={} edges={} principal_max={:.4} MPa vm_unavg_max={:.4} MPa disp_x_max={:.6} mm",
        sf100.face_names.len(),
        sf100.element_edges.len(),
        field_max("principal_max") * 1e-6,
        field_max("von_mises_unavg") * 1e-6,
        field_max("disp_x") * 1e3
    );
    check((field_max("principal_max") - 10e6).abs() / 10e6 < 1e-4, "axial bar principal_max mismatch")?;
    check((field_max("von_mises_unavg") - 10e6).abs() / 10e6 < 1e-4, "axial bar unaveraged sigma mismatch")?;
    check((field_max("disp_x") - 5e-6).abs() / 5e-6 < 1e-4, "axial bar disp_x mismatch")?;
    check(sf100.face_names.len() == bar_100.geometry.faces.len(), "FXSF v2 face names")?;

    // --- Gate 1B: Doubled Length (200x10x10 mm) ---
    let mut bar_200 = bar_100.clone();
    bar_200.job_id = "axial-bar-200".into();
    bar_200.geometry = build_box_geometry_mm(200.0, 10.0, 10.0);
    let (r200, _) = backend.run_static(&bar_200, &mut no_progress())?;
    println!("=== Gate 1B: Axial Bar 200x10x10 mm (Length Doubled) ===");
    println!(
        "  u_max={:.6} mm (expected 0.010000 mm) vm_max={:.4} MPa (expected 10.0000 MPa) R_x={:.3} N",
        r200.max_displacement_m * 1e3,
        r200.max_von_mises_pa * 1e-6,
        r200.reaction_force_n[0]
    );
    check((r200.max_displacement_m - 10e-6).abs() / 10e-6 < 1e-4, "doubled bar u mismatch")?;
    check((r200.max_von_mises_pa - 10e6).abs() / 10e6 < 1e-4, "doubled bar sigma mismatch")?;

    // --- Gate 1C: Gravity Self-Weight Unit Consistency ---
    let mut bar_grav = bar_100;
    bar_grav.job_id = "gravity-unit-check".into();
    bar_grav.loads = vec![WireLoad::Gravity { name: "Gravity".into(), acceleration_m_s2: [0.0, 0.0, -9.80665] }];
    let (rg, _) = backend.run_static(&bar_grav, &mut no_progress())?;
    let expected_weight = 7850.0 * (0.1 * 0.01 * 0.01) * 9.80665;
    println!("=== Gate 1C: Gravity Unit Consistency ===");
    println!("  R_z={:.6} N (expected {:.6} N) eq_err={:.2e}", rg.reaction_force_n[2], expected_weight, rg.equilibrium_error_rel);
    check((rg.reaction_force_n[2] - expected_weight).abs() / expected_weight < 1e-5, "gravity reaction mismatch")?;

    // --- Gate 2: Curved Thick-Walled Quarter Cylinder (Lamé Pressure + AnalyticSurface::Cylinder) ---
    let cyl = quarter_cylinder_job(
        "lame-quarter-cylinder",
        vec![WireLoad::Pressure { name: "InternalPressure".into(), face_refs: Vec::new(), face_names: vec!["INNER_CYL".into()], pressure_pa: 10e6 }],
    );
    let (rc, sfc) = backend.run_static(&cyl, &mut no_progress())?;
    check(!sfc.tri_indices.is_empty(), "curved cylinder surface field empty")?;
    // Plane-strain Lamé inner radial displacement:
    // u_r(ri) = ((1+nu)*p*ri / (E*(ro^2 - ri^2))) * ((1-2*nu)*ri^2 + ro^2)
    let (ri, ro, p, e, nu) = (0.02_f64, 0.04_f64, 10e6_f64, 200e9_f64, 0.3_f64);
    let expected_ur = ((1.0 + nu) * p * ri / (e * (ro * ro - ri * ri))) * ((1.0 - 2.0 * nu) * ri * ri + ro * ro);
    let ur_err = ((rc.max_displacement_m - expected_ur) / expected_ur).abs();
    println!("=== Gate 2: Curved Quarter Cylinder (Lamé Plane Strain, Tet10) ===");
    println!(
        "  nodes={} elems={} min_sj={:.3} straightened={} unsnapped={} vol_err={:.3}% u_r_max={:.6} mm (Lamé {:.6} mm, err={:.3}%) vm_max={:.3} MPa vm_surf_max={:.3} MPa eq_err={:.2e}",
        rc.node_count,
        rc.element_count,
        rc.min_scaled_jacobian,
        rc.straightened_edges,
        rc.unsnapped_vertices,
        rc.cad_volume_error_rel.unwrap_or(0.0) * 100.0,
        rc.max_displacement_m * 1e3,
        expected_ur * 1e3,
        ur_err * 100.0,
        rc.max_von_mises_pa * 1e-6,
        rc.surface_max_von_mises_pa * 1e-6,
        rc.equilibrium_error_rel
    );
    check(rc.min_scaled_jacobian > 0.0, "invalid curved tet10 Jacobian")?;
    check(rc.cad_volume_error_rel.unwrap_or(1.0) < 0.02, "curved cylinder volume error > 2%")?;
    check(ur_err < 0.01, "Lamé inner radial displacement error > 1%")?;
    check(rc.equilibrium_error_rel < 1e-6, "cylinder equilibrium error too high")?;

    // --- Gate 3: Total Force on a Curved Face Lands Exactly ---
    let cf = curved_force_job();
    let requested = match cf.loads.first() {
        Some(WireLoad::ForceOnFaces { force_n, .. }) => *force_n,
        _ => return Err("curved force job has no force load".into()),
    };
    let (rf, _) = backend.run_static(&cf, &mut no_progress())?;
    let force_err = force_error_rel(rf.applied_force_n, requested);
    println!("=== Gate 3: Force on Curved Face (OUTER_CYL, Tet10) ===");
    println!(
        "  applied=({:.9}, {:.9}, {:.9}) N requested=({:.1}, {:.1}, {:.1}) N rel_err={force_err:.3e} eq_err={:.2e}",
        rf.applied_force_n[0], rf.applied_force_n[1], rf.applied_force_n[2], requested[0], requested[1], requested[2], rf.equilibrium_error_rel
    );
    check(force_err < 1e-6, "curved-face applied force differs from requested by >= 1e-6")?;

    // --- Gate 4: Under-Supported Parts Fail Before Meshing ---
    println!("=== Gate 4: Rigid-Body Restraint Check ===");
    for (job, expected) in under_constrained_cases() {
        let t0 = Instant::now();
        match backend.run_static(&job, &mut no_progress()) {
            Err(e) => {
                let wire = e.to_wire();
                println!("  {}: {:?} {:?} ({:.1} ms)", job.job_id, wire.code, wire.free_motions, t0.elapsed().as_secs_f64() * 1e3);
                check(wire.code == WireErrorCode::UnderConstrained, "under-constrained code")?;
                check(wire.free_motions == expected, &format!("{} free motions {:?}", job.job_id, wire.free_motions))?;
            }
            Ok(_) => return Err(format!("{} solved although it is under-constrained", job.job_id).into()),
        }
    }

    // --- Gate 5: Phase 2C Real Boundary Conditions Against Analytical Oracles ---
    println!("=== Gate 5: Phase 2C Supports & Loads vs Analytical Oracles ===");
    for (title, oracle) in oracles::all_oracles() {
        let t0 = Instant::now();
        let checks = oracle()?;
        println!(" {title} ({:.0} ms)", t0.elapsed().as_secs_f64() * 1e3);
        for c in &checks {
            println!("{}", c.line());
        }
        if let Some(bad) = checks.iter().find(|c| !c.passes()) {
            return Err(format!("self-test failed: {title}: {}", bad.line().trim()).into());
        }
    }

    // --- Gate 6: Phase 3A Modal Analysis Against Euler–Bernoulli ---
    println!("=== Gate 6: Phase 3A Modal Analysis vs Euler–Bernoulli ===");
    for (title, oracle) in modal::all_modal_oracles() {
        let t0 = Instant::now();
        let checks = oracle()?;
        println!(" {title} ({:.0} ms)", t0.elapsed().as_secs_f64() * 1e3);
        for c in &checks {
            println!("{}", c.line());
        }
        if let Some(bad) = checks.iter().find(|c| !c.passes()) {
            return Err(format!("self-test failed: {title}: {}", bad.line().trim()).into());
        }
    }

    // --- Gate 7: Phase 3B Linear Buckling Against Euler Columns ---
    println!("=== Gate 7: Phase 3B Linear Buckling vs Euler Column Theory ===");
    for (title, oracle) in buckle::all_buckle_oracles() {
        let t0 = Instant::now();
        let checks = oracle()?;
        println!(" {title} ({:.0} ms)", t0.elapsed().as_secs_f64() * 1e3);
        for c in &checks {
            println!("{}", c.line());
        }
        if let Some(bad) = checks.iter().find(|c| !c.passes()) {
            return Err(format!("self-test failed: {title}: {}", bad.line().trim()).into());
        }
    }

    // --- Gate 8: Phase 3C Tied Multi-Body Assemblies ---
    println!("=== Gate 8: Phase 3C Tied Multi-Body Assemblies ===");
    for (title, oracle) in tied::all_tied_oracles() {
        let t0 = Instant::now();
        let checks = oracle()?;
        println!(" {title} ({:.0} ms)", t0.elapsed().as_secs_f64() * 1e3);
        for c in &checks {
            println!("{}", c.line());
        }
        if let Some(bad) = checks.iter().find(|c| !c.passes()) {
            return Err(format!("self-test failed: {title}: {}", bad.line().trim()).into());
        }
    }
    let t0 = Instant::now();
    let tie_checks = suggest_ties::self_test_checks()?;
    println!(" suggest-ties: two touching blocks and one 10 mm clear ({:.0} ms)", t0.elapsed().as_secs_f64() * 1e3);
    for c in &tie_checks {
        println!("{}", c.line());
    }
    if let Some(bad) = tie_checks.iter().find(|c| !c.passes()) {
        return Err(format!("self-test failed: suggest-ties: {}", bad.line().trim()).into());
    }

    // --- Gate 9: Phase 3D Steady Thermal & Thermal Stress ---
    println!("=== Gate 9: Phase 3D Steady Thermal & Thermal Stress vs Analytical Oracles ===");
    for (title, oracle) in thermal::all_thermal_oracles() {
        let t0 = Instant::now();
        let checks = oracle()?;
        println!(" {title} ({:.0} ms)", t0.elapsed().as_secs_f64() * 1e3);
        for c in &checks {
            println!("{}", c.line());
        }
        if let Some(bad) = checks.iter().find(|c| !c.passes()) {
            return Err(format!("self-test failed: {title}: {}", bad.line().trim()).into());
        }
    }

    // --- Gate 10: Phase 4A Nonlinear Static, Contact & Plasticity ---
    println!("=== Gate 10: Phase 4A Nonlinear Static, Contact & Plasticity vs Analytical Oracles ===");
    for (title, oracle) in nonlinear::all_nonlinear_oracles() {
        let t0 = Instant::now();
        let checks = oracle()?;
        println!(" {title} ({:.0} ms)", t0.elapsed().as_secs_f64() * 1e3);
        for c in &checks {
            println!("{}", c.line());
        }
        if let Some(bad) = checks.iter().find(|c| !c.passes()) {
            return Err(format!("self-test failed: {title}: {}", bad.line().trim()).into());
        }
    }

    // --- Gate 11: Phase 4C Transient Thermal & Harmonic Frequency Response ---
    println!("=== Gate 11: Phase 4C Transient Thermal & Harmonic Response vs Analytical Oracles ===");
    for (title, oracle) in thermal::all_transient_oracles().into_iter().chain(harmonic::all_harmonic_oracles()) {
        let t0 = Instant::now();
        let checks = oracle()?;
        println!(" {title} ({:.0} ms)", t0.elapsed().as_secs_f64() * 1e3);
        for c in &checks {
            println!("{}", c.line());
        }
        if let Some(bad) = checks.iter().find(|c| !c.passes()) {
            return Err(format!("self-test failed: {title}: {}", bad.line().trim()).into());
        }
    }

    // --- Gate 12: Phase 5C fatigue life, section-cut volume field and thin-wall shells ---
    println!("=== Gate 12: Phase 5C Fatigue (S–N), Section-Cut Volume Field & Shells vs Analytical Oracles ===");
    let gate_12: [(&str, oracles::Oracle); 4] = [
        ("Fatigue bar: Basquin S–N life, Goodman mean stress, endurance limit", fatigue::fatigue_oracle),
        ("Section-cut volume field (FXVF v1) of the axial bar", volume_field::volume_field_oracle),
        ("Shell cantilever 100×20×1 mm: tip deflection FL³/3EI and root stress 6FL/bt²", shell::shell_cantilever_oracle),
        ("Shell clamped square plate 100×100×1 mm, ν = 0.3, 1 kPa: centre deflection α q a⁴/D (Kirchhoff)", shell::shell_clamped_plate_oracle),
    ];
    for (title, oracle) in gate_12 {
        let t0 = Instant::now();
        let checks = oracle()?;
        println!(" {title} ({:.0} ms)", t0.elapsed().as_secs_f64() * 1e3);
        for c in &checks {
            println!("{}", c.line());
        }
        if let Some(bad) = checks.iter().find(|c| !c.passes()) {
            return Err(format!("self-test failed: {title}: {}", bad.line().trim()).into());
        }
    }

    // --- Gate 13: Phase 5D SIMP topology optimization ---
    println!("=== Gate 13: Phase 5D SIMP Topology Optimization (Light-Weighting) ===");
    let gate_13: [(&str, oracles::Oracle); 1] = [(
        "SIMP cantilever 100×30×10 mm, 45% volume: compliance, 0/1 separation, grey measure, min thickness, FXSF/FXVF density",
        oracles::topology_cantilever_simp_gate,
    )];
    for (title, oracle) in gate_13 {
        let t0 = Instant::now();
        let checks = oracle()?;
        println!(" {title} ({:.0} ms)", t0.elapsed().as_secs_f64() * 1e3);
        for c in &checks {
            println!("{}", c.line());
        }
        if let Some(bad) = checks.iter().find(|c| !c.passes()) {
            return Err(format!("self-test failed: {title}: {}", bad.line().trim()).into());
        }
    }

    // --- Gate 14: Phase 5B drop test, random vibration, preload and arc length ---
    println!("=== Gate 14: Phase 5B Drop Test, Random Vibration (PSD), Preload & Riks Arc Length ===");
    for (title, oracle) in oracles::phase5b_drop_psd_preload_riks_gates() {
        let t0 = Instant::now();
        let checks = oracle()?;
        println!(" {title} ({:.0} ms)", t0.elapsed().as_secs_f64() * 1e3);
        for c in &checks {
            println!("{}", c.line());
        }
        if let Some(bad) = checks.iter().find(|c| !c.passes()) {
            return Err(format!("self-test failed: {title}: {}", bad.line().trim()).into());
        }
    }

    // --- Gate 15: Phase 5A CFD internal duct, external drag and conjugate heat transfer ---
    println!("=== Gate 15: Phase 5A CFD Duct Flow, External Drag & Conjugate Heat Transfer ===");
    for (title, oracle) in oracles::phase5a_cfd_poiseuille_drag_and_cht_gates() {
        let t0 = Instant::now();
        let checks = oracle()?;
        println!(" {title} ({:.0} ms)", t0.elapsed().as_secs_f64() * 1e3);
        for c in &checks {
            println!("{}", c.line());
        }
        if let Some(bad) = checks.iter().find(|c| !c.passes()) {
            return Err(format!("self-test failed: {title}: {}", bad.line().trim()).into());
        }
    }

    println!("\nALL WORKER SELF-TESTS PASSED.");
    Ok(())
}

/// Entries a factorization may hold on a computer with `memory` bytes: a seventh of the
/// memory, since a solve was measured to peak at 3.2 times the factor's own size (20 GB for the 6 GB
/// factor of a thin-walled printed case at the automatic mesh), so this stays near half the
/// computer. Never less than the solver's own limit, which is also the answer when the memory is
/// not known.
fn factor_entries_for_memory(memory: Option<u64>) -> usize {
    let share = memory.map_or(0, |bytes| bytes / 7 / std::mem::size_of::<f64>() as u64);
    usize::try_from(share).unwrap_or(usize::MAX).max(Limits::MAX_FACTOR_ENTRIES)
}

/// The computer's installed memory, where the system tells it without unsafe code. Asked once.
fn physical_memory_bytes() -> Option<u64> {
    static MEMORY: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *MEMORY.get_or_init(|| {
        if cfg!(target_os = "macos") {
            let out = std::process::Command::new("sysctl").args(["-n", "hw.memsize"]).output().ok()?;
            return String::from_utf8_lossy(&out.stdout).trim().parse().ok();
        }
        let info = std::fs::read_to_string("/proc/meminfo").ok()?;
        let total = info.lines().find_map(|line| line.strip_prefix("MemTotal:"))?;
        total.split_whitespace().next()?.parse::<u64>().ok()?.checked_mul(1024)
    })
}

/// Default thread cap: on Apple Silicon use non-Efficiency cores (P-cores / Super cores),
/// leaving headroom when >4 cores are available so the parent CAD UI remains responsive.
/// `FIELDCRAFT_THREADS` sets another number, as when many tests run side by side.
fn default_worker_threads() -> usize {
    if let Some(n) = std::env::var(fieldcraft_parallel::ENV).ok().and_then(|v| fieldcraft_parallel::parse_threads(&v)) {
        return n;
    }
    #[cfg(target_os = "macos")]
    {
        let sysctl = |key: &str| -> Option<String> {
            let out = std::process::Command::new("sysctl").args(["-n", key]).output().ok()?;
            out.status.success().then(|| String::from_utf8_lossy(&out.stdout).trim().to_owned())
        };
        let mut p_cores = 0usize;
        for level in 0..=2 {
            let name = sysctl(&format!("hw.perflevel{level}.name"));
            let count = sysctl(&format!("hw.perflevel{level}.physicalcpu")).and_then(|s| s.parse::<usize>().ok());
            match (name.as_deref(), count) {
                (Some(n), Some(c)) if !n.eq_ignore_ascii_case("Efficiency") => p_cores += c,
                (None, Some(c)) if level == 0 => p_cores += c,
                _ => {}
            }
        }
        if p_cores > 0 {
            return if p_cores > 4 { p_cores - 1 } else { p_cores };
        }
    }
    let avail = std::thread::available_parallelism().map(usize::from).unwrap_or(1);
    if avail > 4 { avail - 1 } else { avail }
}

/// Exit when the parent closes our stdin (it died or cancelled the job). With a job folder,
/// leave a `cancelled` error behind so the parent never mistakes the folder for a result.
///
/// Everything before the exit is best effort: a parent that died has usually closed our stderr
/// too, and `eprintln!` panics on a closed pipe, which would end only this thread and leave the
/// solve running as an orphan.
fn spawn_stdin_eof_watchdog(job_dir: Option<PathBuf>) {
    std::thread::spawn(move || {
        use std::io::Read;
        let mut stdin = std::io::stdin().lock();
        let mut buf = [0u8; 64];
        let why = loop {
            match stdin.read(&mut buf) {
                Ok(0) => break "parent stdin closed (EOF)",
                Ok(_) => continue,
                Err(_) => break "parent stdin read error",
            }
        };
        log_stderr(format_args!("fea-worker: {why}; exiting"));
        if let Some(dir) = job_dir {
            write_error_json(&dir, &WorkerError::Cancelled);
        }
        std::process::exit(130);
    });
}

/// Build a structured `n x n x n` Tet10 unit cube (`(2n+1)^3` nodes, `6*n^3` Tet10 elements),
/// clamped at `z = 0` with total lateral force `F_x = 1000 N` on `z = 1`.
fn build_tet10_cube_model(n: usize) -> Result<Model, WorkerError> {
    let m = 2 * n + 1;
    let node_id = |i: usize, j: usize, k: usize| -> u32 { (1 + i + m * (j + m * k)) as u32 };
    let mut model = Model::default();
    let inv = 1.0 / (2 * n) as f64;
    for k in 0..m {
        for j in 0..m {
            for i in 0..m {
                model.set_node(node_id(i, j, k), [i as f64 * inv, j as f64 * inv, k as f64 * inv])?;
            }
        }
    }

    // Standard Kuhn 6-tet decomposition of each cube cell (positive orientation).
    // Corner offsets in double-grid indices (0 or 2).
    const TETS: [[[usize; 3]; 4]; 6] = [
        [[0, 0, 0], [2, 0, 0], [2, 2, 0], [2, 2, 2]],
        [[0, 0, 0], [2, 2, 0], [0, 2, 0], [2, 2, 2]],
        [[0, 0, 0], [0, 2, 0], [0, 2, 2], [2, 2, 2]],
        [[0, 0, 0], [0, 2, 2], [0, 0, 2], [2, 2, 2]],
        [[0, 0, 0], [0, 0, 2], [2, 0, 2], [2, 2, 2]],
        [[0, 0, 0], [2, 0, 2], [2, 0, 0], [2, 2, 2]],
    ];
    // Tet10 midside node edge pairs (CalculiX / FieldCraft C3D10 convention):
    // 4: (0,1), 5: (1,2), 6: (2,0), 7: (0,3), 8: (1,3), 9: (2,3)
    const EDGES: [(usize, usize); 6] = [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)];

    let mut elements = Vec::with_capacity(6 * n * n * n);
    let mut elem_label: u32 = 1;
    for cz in 0..n {
        for cy in 0..n {
            for cx in 0..n {
                let bx = 2 * cx;
                let by = 2 * cy;
                let bz = 2 * cz;
                for tet in &TETS {
                    let mut conn = Vec::with_capacity(10);
                    for c in tet {
                        conn.push(node_id(bx + c[0], by + c[1], bz + c[2]));
                    }
                    for &(a, b) in &EDGES {
                        let ca = tet[a];
                        let cb = tet[b];
                        conn.push(node_id(bx + (ca[0] + cb[0]) / 2, by + (ca[1] + cb[1]) / 2, bz + (ca[2] + cb[2]) / 2));
                    }
                    model.set_element(elem_label, ElementKind::Tet10, conn)?;
                    elements.push(elem_label);
                    elem_label += 1;
                }
            }
        }
    }

    let mut base_nodes = Vec::with_capacity(m * m);
    let mut top_nodes = Vec::with_capacity(m * m);
    for j in 0..m {
        for i in 0..m {
            base_nodes.push(node_id(i, j, 0));
            top_nodes.push(node_id(i, j, m - 1));
        }
    }

    model.add_material(
        "Steel",
        Material { elastic: Some(Elastic::Isotropic { young: 210e9, poisson: 0.3 }), density: Some(7850.0), ..Material::default() },
    )?;
    model.add_set("ALL", Set { elements, ..Set::default() })?;
    model.add_set("BASE", Set { nodes: base_nodes, ..Set::default() })?;
    model.add_set("TOP", Set { nodes: top_nodes, ..Set::default() })?;
    model.add_section(
        "SOLID",
        Section {
            set: "ALL".into(),
            material: "Steel".into(),
            kind: SectionKind::Solid {},
            formulation: Formulation::default(),
            reference_point: None,
        },
    )?;
    model.add_step(Step::new("Static", Procedure::Static {}), None)?;
    model.add_boundary_condition(
        "FixBase",
        BoundaryCondition::Displacement { target: Target::Set("BASE".into()), values: [Some(0.0), Some(0.0), Some(0.0), None, None, None] },
    )?;
    model.set_boundary_condition_active("Static", "FixBase", true)?;
    model.add_load(
        "PushTop",
        Load::Force { target: Target::Set("TOP".into()), vector: [1000.0, 0.0, 0.0], distribution: fieldcraft_model::Distribution::Total },
    )?;
    model.set_load_active("Static", "PushTop", true)?;
    Ok(model)
}

fn run_benchmark(n_cells: usize, max_threads: Option<usize>) -> Result<(), Box<dyn std::error::Error>> {
    let build_start = Instant::now();
    let model = build_tet10_cube_model(n_cells)?;
    let build_s = build_start.elapsed().as_secs_f64();
    let nodes = (2 * n_cells + 1).pow(3);
    let elems = 6 * n_cells.pow(3);
    let threads = max_threads.unwrap_or_else(fieldcraft_parallel::default_threads);
    println!(
        "Benchmark: Tet10 {n_cells}x{n_cells}x{n_cells} cube ({nodes} nodes, {elems} elems, ~{} DOFs), threads={threads}, model_build={build_s:.3}s",
        nodes * 3
    );

    let limits = Limits { max_dofs: usize::MAX, max_factor_entries: usize::MAX, ..Limits::default() };

    let solve_start = Instant::now();
    let res = fieldcraft_parallel::with_threads(threads, || solve_static(&model, Some("Static"), &limits))?;
    let solve_s = solve_start.elapsed().as_secs_f64();

    let eq_err = vec3_norm([
        res.applied_total[0] + res.reaction_total[0],
        res.applied_total[1] + res.reaction_total[1],
        res.applied_total[2] + res.reaction_total[2],
    ]) / vec3_norm(res.applied_total).max(1e-12);
    let factor_mb = (res.stats.factor_entries as f64 * 8.0) / (1024.0 * 1024.0);
    println!(
        "  dofs={} equations={} factor_entries={} ({factor_mb:.1} MiB L) solve_total={solve_s:.3}s eq_err={eq_err:.2e} R_x={:.4} N",
        res.stats.dofs, res.stats.equations, res.stats.factor_entries, res.reaction_total[0]
    );
    assert!(eq_err < 1e-8, "benchmark equilibrium failed: {eq_err:e}");
    Ok(())
}

/// File name of the volumetric export inside `results/`.
const VOLUME_VTU_FILE: &str = "mesh.vtu";

/// Write `bytes` to `path` via a sibling temporary file and a rename, so readers never see a
/// partial file.
fn write_atomic(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(".tmp");
    let tmp = PathBuf::from(tmp);
    std::fs::write(&tmp, bytes)?;
    std::fs::rename(&tmp, path)
}

/// Best effort: record `err` as `<job_dir>/results/error.json`.
fn write_error_json(job_dir: &Path, err: &WorkerError) {
    let results_dir = job_dir.join("results");
    let written = std::fs::create_dir_all(&results_dir)
        .and_then(|()| serde_json::to_vec_pretty(&err.to_wire()).map_err(std::io::Error::other))
        .and_then(|bytes| write_atomic(&results_dir.join("error.json"), &bytes));
    if let Err(e) = written {
        log_stderr(format_args!("fea-worker: could not write results/error.json: {e}"));
    }
}

/// One line on stderr, best effort: unlike `eprintln!`, a closed stderr (a parent that died)
/// never panics.
fn log_stderr(line: std::fmt::Arguments<'_>) {
    let _ = writeln!(std::io::stderr(), "{line}");
}

/// One newline-delimited [`WireProgress`] JSON object on stdout, flushed at once.
fn emit_progress(stage: WireStage, message: &str, fraction: f32) {
    let p = WireProgress { stage, message: message.to_string(), fraction: Some(fraction) };
    if let Ok(line) = serde_json::to_string(&p) {
        let mut out = std::io::stdout().lock();
        // A closed stdout must not fail the solve; the results folder is the record.
        let _ = writeln!(out, "{line}");
        let _ = out.flush();
    }
}

/// Run `<dir>/request.json`, writing `results/summary.json`, `results/surface_field.bin` and,
/// when the job asks for it, `results/mesh.vtu`. Stdout carries only progress lines.
fn run_job_folder(dir: &Path, max_threads_override: Option<usize>) -> Result<(), WorkerError> {
    let req_bytes = std::fs::read(dir.join("request.json"))?;
    // Check the protocol before the full decode, so an old or new request reports a mismatch
    // rather than a missing field.
    let raw: serde_json::Value = serde_json::from_slice(&req_bytes)?;
    match raw.get("protocol_version").and_then(serde_json::Value::as_u64) {
        Some(v) if v == u64::from(PROTOCOL_VERSION) => {}
        Some(v) => return Err(WorkerError::ProtocolMismatch(u32::try_from(v).unwrap_or(u32::MAX))),
        None => return Err(WorkerError::invalid(Some("request.json"), "protocol_version is missing")),
    }
    let mut job: WireJob = serde_json::from_value(raw).map_err(WorkerError::from_job_json)?;
    if let Some(t) = max_threads_override {
        job.limits.max_threads = Some(t);
    }
    let backend = FieldCraftBackend;
    // The bar only ever moves forward, whatever fraction a solver's checkpoint names.
    let mut reached = 0.0_f32;
    let mut forward = |stage: WireStage, message: &str, fraction: f32| {
        reached = reached.max(fraction);
        emit_progress(stage, message, reached);
    };
    let SolveOutput { mut summary, surface_field, volume_vtu, volume_field } = backend.solve(&job, &mut forward)?;

    forward(WireStage::WritingResults, "Writing results", 0.95);
    let results_dir = dir.join("results");
    std::fs::create_dir_all(&results_dir)?;
    let sf_bytes = surface_field.to_bytes().map_err(WorkerError::Internal)?;
    write_atomic(&results_dir.join("surface_field.bin"), &sf_bytes)?;
    let vtu_path = results_dir.join(VOLUME_VTU_FILE);
    match volume_vtu {
        Some(doc) => {
            write_atomic(&vtu_path, &doc)?;
            summary.volume_vtu_file = Some(VOLUME_VTU_FILE.into());
        }
        // A rerun without the export must not leave an older run's volume behind.
        None => match std::fs::remove_file(&vtu_path) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(e.into()),
            _ => {}
        },
    }
    let volume_field_path = results_dir.join(volume_field::VOLUME_FIELD_FILE);
    match volume_field {
        Some(field) => {
            write_atomic(&volume_field_path, &field.to_bytes().map_err(WorkerError::Internal)?)?;
            summary.volume_field_file = Some(volume_field::VOLUME_FIELD_FILE.into());
        }
        // A rerun of another study must not leave an older run's section-cut field behind.
        None => match std::fs::remove_file(&volume_field_path) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(e.into()),
            _ => {}
        },
    }
    write_atomic(&results_dir.join("summary.json"), &serde_json::to_vec_pretty(&summary)?)?;
    match (&summary.modal, &summary.buckling) {
        (_, Some(b)) => log_stderr(format_args!(
            "fea-worker: {} solved: {} nodes, {} elements, {} buckling modes: load factors {}",
            summary.job_id,
            summary.node_count,
            summary.element_count,
            b.modes.len(),
            b.modes.iter().map(|m| format!("{:.4}", m.load_factor)).collect::<Vec<_>>().join(", ")
        )),
        (Some(modal), None) => log_stderr(format_args!(
            "fea-worker: {} solved: {} nodes, {} elements, {} modes ({} rigid-body): {} Hz",
            summary.job_id,
            summary.node_count,
            summary.element_count,
            modal.modes.len(),
            modal.rigid_body_mode_count,
            modal.modes.iter().map(|m| format!("{:.2}", m.frequency_hz)).collect::<Vec<_>>().join(", ")
        )),
        (None, None) => log_stderr(format_args!(
            "fea-worker: {} solved: {} nodes, {} elements, max von Mises {:.4} MPa, max displacement {:.6} mm",
            summary.job_id,
            summary.node_count,
            summary.element_count,
            summary.max_von_mises_pa * 1e-6,
            summary.max_displacement_m * 1e3
        )),
    }
    Ok(())
}

/// `fea-worker run <job_dir> …`: on any failure write `results/error.json`, say why on stderr
/// and exit with status 1.
fn run_command(args: &[String]) -> ! {
    let Some(dir) = args.get(2).map(PathBuf::from) else {
        eprintln!("usage: fea-worker run <job_dir> [--max-threads N] [--watch-stdin]");
        std::process::exit(2);
    };
    let rest = args.get(3..).unwrap_or_default();
    // A stale error from an earlier attempt must not outlive this run.
    let _ = std::fs::remove_file(dir.join("results").join("error.json"));
    if rest.iter().any(|a| a == "--watch-stdin") {
        spawn_stdin_eof_watchdog(Some(dir.clone()));
    }
    let outcome = parse_flag_usize(rest, "--max-threads")
        .map_err(|m| WorkerError::invalid(Some("--max-threads"), m))
        .and_then(|threads| run_job_folder(&dir, threads));
    match outcome {
        Ok(()) => std::process::exit(0),
        Err(e) => {
            write_error_json(&dir, &e);
            let wire = e.to_wire();
            log_stderr(format_args!(
                "fea-worker: error [{}]: {}",
                serde_json::to_string(&wire.code).unwrap_or_default().trim_matches('"'),
                wire.message
            ));
            if let Some(hint) = &wire.hint {
                log_stderr(format_args!("fea-worker: hint: {hint}"));
            }
            std::process::exit(1);
        }
    }
}

fn version_command(args: &[String]) {
    let info = worker_info();
    if args.iter().skip(2).any(|a| a == "--json") {
        match serde_json::to_string(&info) {
            Ok(line) => println!("{line}"),
            Err(e) => {
                eprintln!("fea-worker: {e}");
                std::process::exit(1);
            }
        }
    } else {
        println!("fea-worker {}", info.worker_version);
        println!("  protocol version:  {}", info.protocol_version);
        println!("  git revision:      {}", info.worker_git_rev);
        println!("  FieldCraft:        {}", info.fieldcraft_rev);
        println!("  cache fingerprint: {}", info.cache_fingerprint());
        println!("  capabilities:      {}", info.capabilities.join(", "));
    }
}

fn parse_flag_usize(args: &[String], flag: &str) -> Result<Option<usize>, String> {
    if let Some(pos) = args.iter().position(|a| a == flag) {
        let val = args
            .get(pos + 1)
            .ok_or_else(|| format!("{flag} requires a positive integer"))?
            .parse::<usize>()
            .map_err(|_| format!("{flag} must be a positive integer"))?;
        if val == 0 {
            return Err(format!("{flag} must be >= 1"));
        }
        Ok(Some(val))
    } else {
        Ok(None)
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("self-test") => run_self_tests(),
        Some("version") => {
            version_command(&args);
            Ok(())
        }
        Some("run") => run_command(&args),
        Some("suggest-ties") => suggest_ties::suggest_ties_command(&args),
        Some("bench") => {
            let rest = args.get(2..).unwrap_or_default();
            let n_cells = parse_flag_usize(rest, "--cells")?.unwrap_or(23);
            let max_threads = parse_flag_usize(rest, "--max-threads")?;
            if rest.iter().any(|a| a == "--watch-stdin") {
                spawn_stdin_eof_watchdog(None);
            }
            run_benchmark(n_cells, max_threads)
        }
        _ => {
            eprintln!(
                "usage:\n  fea-worker self-test\n  fea-worker version [--json]\n  fea-worker run <job_dir> [--max-threads N] [--watch-stdin]\n  fea-worker suggest-ties <dir>\n  fea-worker bench [--cells N] [--max-threads N]"
            );
            std::process::exit(2);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(job: &WireJob) -> (Result<(WireResultSummary, WireSurfaceField), WorkerError>, Vec<WireStage>) {
        let mut stages = Vec::new();
        let out = FieldCraftBackend.run_static(job, &mut |stage, _, _| stages.push(stage));
        (out, stages)
    }

    #[test]
    fn force_on_curved_cylinder_face_lands_exactly() {
        let job = curved_force_job();
        let Some(WireLoad::ForceOnFaces { force_n, .. }) = job.loads.first() else {
            panic!("curved force job has no force load");
        };
        let requested = *force_n;
        let (out, _) = run(&job);
        let (summary, _) = out.expect("curved force job solves");
        let err = force_error_rel(summary.applied_force_n, requested);
        println!("curved-face applied force relative error = {err:.3e}");
        assert!(err < 1e-6, "applied {:?} vs requested {requested:?} ({err:e})", summary.applied_force_n);
        assert!(summary.equilibrium_error_rel < 1e-9);
    }

    #[test]
    fn under_constrained_bars_fail_before_meshing() {
        for (job, expected) in under_constrained_cases() {
            let (out, stages) = run(&job);
            let Err(e) = out else { panic!("{} solved although under-constrained", job.job_id) };
            let wire = e.to_wire();
            assert_eq!(wire.code, WireErrorCode::UnderConstrained, "{}: {wire:?}", job.job_id);
            assert_eq!(wire.free_motions, expected, "{}", job.job_id);
            assert!(wire.hint.is_some());
            assert_eq!(stages, vec![WireStage::Validating], "{} must fail before meshing", job.job_id);
        }
    }

    #[test]
    fn constrained_bar_and_curved_cylinder_pass_self_test() {
        run_self_tests().expect("self-test passes");
    }

    #[test]
    fn solve_reports_every_stage_in_order_and_honest_stress_fields() {
        let (out, stages) = run(&axial_bar_job());
        let (summary, field) = out.expect("axial bar solves");
        assert_eq!(stages, vec![WireStage::Validating, WireStage::Meshing, WireStage::Assembling, WireStage::Solving, WireStage::RecoveringStress]);
        assert_eq!(summary.surface_max_von_mises_pa, f64::from(field.max_von_mises_pa()));
        assert!(summary.stress_is_nodal_averaged);
        assert_eq!(summary.worker_fingerprint, worker_info().cache_fingerprint());
        assert!(!summary.warnings.iter().any(|w| w.contains("inside the part")), "{:?}", summary.warnings);
    }

    fn assert_principal(s: [f64; 6], expected: [f64; 3]) {
        let got = principal_stresses(&s);
        for (g, e) in got.iter().zip(expected) {
            assert!((g - e).abs() < 1e-9 * (1.0 + e.abs()), "principal({s:?}) = {got:?}, expected {expected:?}");
        }
    }

    #[test]
    fn principal_stresses_match_exact_eigenvalues() {
        // Uniaxial tension, biaxial, hydrostatic.
        assert_principal([10.0, 0.0, 0.0, 0.0, 0.0, 0.0], [10.0, 0.0, 0.0]);
        assert_principal([3.0, -2.0, 0.0, 0.0, 0.0, 0.0], [3.0, 0.0, -2.0]);
        assert_principal([-4.0, -4.0, -4.0, 0.0, 0.0, 0.0], [-4.0, -4.0, -4.0]);
        // Pure shear in each slot: ±τ and 0.
        assert_principal([0.0, 0.0, 0.0, 5.0, 0.0, 0.0], [5.0, 0.0, -5.0]);
        assert_principal([0.0, 0.0, 0.0, 0.0, 5.0, 0.0], [5.0, 0.0, -5.0]);
        assert_principal([0.0, 0.0, 0.0, 0.0, 0.0, 5.0], [5.0, 0.0, -5.0]);
        // Component order is FieldCraft's [xx, yy, zz, xy, xz, yz]: with σxx = 1 and slot 4 = 1 the
        // xz block [[1, 1], [1, 0]] gives the golden-ratio pair and 0; reading slot 4 as yz would
        // give 1 and ±1 instead.
        let phi = (1.0 + 5f64.sqrt()) / 2.0;
        assert_principal([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], [phi, 0.0, 1.0 - phi]);
        assert_principal([0.0, 1.0, 0.0, 0.0, 0.0, 1.0], [phi, 0.0, 1.0 - phi]);
        // A general rotated tensor: R diag(7, 2, -3) Rᵀ for R = Rz(0.4) Rx(0.9).
        let (cz, sz, cx, sx) = (0.4f64.cos(), 0.4f64.sin(), 0.9f64.cos(), 0.9f64.sin());
        let rz = [[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]];
        let rx = [[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]];
        let mut r = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                r[i][j] = (0..3).map(|k| rz[i][k] * rx[k][j]).sum();
            }
        }
        let d = [7.0, 2.0, -3.0];
        let t = |i: usize, j: usize| (0..3).map(|k| r[i][k] * d[k] * r[j][k]).sum::<f64>();
        let s = [t(0, 0), t(1, 1), t(2, 2), t(0, 1), t(0, 2), t(1, 2)];
        assert!(s[3].abs() > 0.1 && s[4].abs() > 0.1 && s[5].abs() > 0.1, "{s:?} is not general");
        assert_principal(s, [7.0, 2.0, -3.0]);
    }

    #[test]
    fn axial_bar_fxsf_v2_carries_every_static_field() {
        let job = axial_bar_job();
        let (out, _) = run(&job);
        let (summary, field) = out.expect("axial bar solves");
        let bytes = field.to_bytes().expect("encodes");
        assert_eq!(WireSurfaceField::from_bytes(&bytes).expect("decodes"), field);

        let frame = field.frame0().expect("frame 0");
        assert_eq!(field.frames.len(), 1);
        assert_eq!(frame.label, "Static");
        let nv = field.positions_m.len();
        let nt = field.tri_indices.len();
        let layout: Vec<(&str, &str, FieldLocation, usize)> =
            frame.fields.iter().map(|f| (f.name.as_str(), f.unit.as_str(), f.location, f.values.len())).collect();
        assert_eq!(
            layout,
            vec![
                ("von_mises_avg", "Pa", FieldLocation::Node, nv),
                ("von_mises_unavg", "Pa", FieldLocation::TriangleCorner, nt * 3),
                ("principal_max", "Pa", FieldLocation::Node, nv),
                ("principal_min", "Pa", FieldLocation::Node, nv),
                ("disp_mag", "m", FieldLocation::Node, nv),
                ("disp_x", "m", FieldLocation::Node, nv),
                ("disp_y", "m", FieldLocation::Node, nv),
                ("disp_z", "m", FieldLocation::Node, nv),
            ]
        );

        let all_near = |name: &str, want: f32, tol: f32| {
            let f = field.field(0, name).expect(name);
            for v in f.values.iter().chain([&f.min_val, &f.max_val]) {
                assert!((v - want).abs() <= tol, "{name}: {v} not within {tol} of {want}");
            }
        };
        // Uniform σxx = 10 MPa everywhere: averaged and per-element values agree.
        all_near("von_mises_avg", 10e6, 1e3);
        all_near("von_mises_unavg", 10e6, 1e3);
        all_near("principal_max", 10e6, 1e3);
        all_near("principal_min", 0.0, 1e3);
        let disp_x = field.field(0, "disp_x").expect("disp_x");
        assert!((disp_x.max_val - 5e-6).abs() / 5e-6 < 1e-4, "disp_x max {}", disp_x.max_val);
        assert!(disp_x.min_val.abs() < 1e-10, "disp_x min {}", disp_x.min_val);
        assert!((field.max_displacement_m() - 5e-6).abs() / 5e-6 < 1e-4);
        assert_eq!(summary.surface_max_von_mises_pa, f64::from(field.max_von_mises_pa()));

        let names: Vec<&str> = job.geometry.faces.iter().map(|f| f.persistent_name.as_str()).collect();
        assert_eq!(field.face_names, names);
        assert_eq!(field.face_names.len(), 6);
        assert!(field.tri_face.iter().all(|&f| (f as usize) < field.face_names.len()));

        // Element edges: canonical, sorted, unique, and only Tet10 perimeter segments.
        let edges = &field.element_edges;
        assert!(edges.iter().all(|e| e[0] < e[1]));
        assert!(edges.windows(2).all(|w| w[0] < w[1]), "edges not sorted and deduplicated");
        assert_eq!(nt % 4, 0, "Tet10 faces subdivide 1 -> 4");
        let internal: BTreeSet<[u32; 2]> = field
            .tri_indices
            .chunks(4)
            .filter_map(|c| c.get(3))
            .flat_map(|m| [[m[0], m[1]], [m[1], m[2]], [m[2], m[0]]])
            .map(|[a, b]| [a.min(b), a.max(b)])
            .collect();
        assert_eq!(internal.len(), 3 * nt / 4, "every subdivision edge belongs to one face");
        assert!(edges.iter().all(|e| !internal.contains(e)), "internal subdivision edge exported");
        // Closed surface: each perimeter segment is shared by two element faces (6 per face / 2).
        assert_eq!(edges.len(), 3 * nt / 4);
        let tri_edges: BTreeSet<[u32; 2]> =
            field.tri_indices.iter().flat_map(|t| [[t[0], t[1]], [t[1], t[2]], [t[2], t[0]]]).map(|[a, b]| [a.min(b), a.max(b)]).collect();
        assert!(edges.iter().all(|e| tri_edges.contains(e)));
        assert_eq!(tri_edges.len(), edges.len() + internal.len());
    }

    #[test]
    fn unaveraged_von_mises_shows_element_jumps() {
        let job = quarter_cylinder_job(
            "lame-jumps",
            vec![WireLoad::Pressure {
                name: "InternalPressure".into(),
                face_refs: Vec::new(),
                face_names: vec!["INNER_CYL".into()],
                pressure_pa: 10e6,
            }],
        );
        let (out, _) = run(&job);
        let (_, field) = out.expect("cylinder solves");
        let avg = field.field(0, "von_mises_avg").expect("avg");
        let unavg = field.field(0, "von_mises_unavg").expect("unavg");
        // The same vertex seen from different parent elements carries different stresses.
        let mut per_vertex: BTreeMap<u32, (f32, f32)> = BTreeMap::new();
        for (k, &v) in unavg.values.iter().enumerate() {
            let vertex = field.tri_indices[k / 3][k % 3];
            let e = per_vertex.entry(vertex).or_insert((v, v));
            *e = (e.0.min(v), e.1.max(v));
        }
        let biggest_jump = per_vertex.values().map(|(lo, hi)| hi - lo).fold(0.0f32, f32::max);
        assert!(biggest_jump > 1e3, "largest element-to-element jump {biggest_jump} Pa");
        // The nodal average lies within the spread of the elements around it (up to elements not
        // on the surface).
        assert!(avg.max_val > 0.0 && unavg.max_val > 0.0);
        let rel = (unavg.max_val - avg.max_val).abs() / avg.max_val;
        assert!(rel < 0.5, "unaveraged peak {} vs averaged {}", unavg.max_val, avg.max_val);
    }

    #[test]
    fn the_factor_cap_follows_the_memory_of_the_computer() {
        assert_eq!(factor_entries_for_memory(None), Limits::MAX_FACTOR_ENTRIES);
        assert_eq!(factor_entries_for_memory(Some(8 << 30)), Limits::MAX_FACTOR_ENTRIES);
        assert_eq!(factor_entries_for_memory(Some(56 << 30)), 1 << 30);
        if cfg!(any(target_os = "macos", target_os = "linux")) {
            assert!(physical_memory_bytes().is_some_and(|bytes| bytes > 1 << 30), "{:?}", physical_memory_bytes());
        }
        // A job's own cap still rules.
        let mut job = axial_bar_job();
        job.limits.max_factor_entries = Some(10);
        assert_eq!(solver_limits(&job).0.max_factor_entries, 10);
    }

    #[test]
    fn a_tight_factor_cap_is_a_limit_error() {
        let mut job = axial_bar_job();
        job.limits.max_factor_entries = Some(10);
        let (out, _) = run(&job);
        let Err(e) = out else { panic!("solved within a 10-entry factor cap") };
        let wire = e.to_wire();
        assert_eq!(wire.code, WireErrorCode::LimitExceeded, "{wire:?}");
        // The hint names panel controls (element size, element order), not raw limit keys.
        let hint = wire.hint.unwrap_or_default();
        assert!(hint.contains("larger element size") && !hint.contains("max_factor_entries"), "{hint}");
    }

    #[test]
    fn bad_references_and_inputs_are_typed() {
        let mut job = axial_bar_job();
        job.protocol_version = 1;
        assert_eq!(run(&job).0.err().map(|e| e.to_wire().code), Some(WireErrorCode::ProtocolMismatch));

        let mut job = axial_bar_job();
        job.loads = vec![WireLoad::ForceOnFaces {
            name: "Pull".into(),
            face_refs: Vec::new(),
            face_names: vec!["NO_SUCH_FACE".into()],
            force_n: [1.0, 0.0, 0.0],
        }];
        let wire = run(&job).0.err().map(|e| e.to_wire());
        assert_eq!(wire.as_ref().map(|w| w.code), Some(WireErrorCode::UnknownFace));
        assert_eq!(wire.and_then(|w| w.owner).as_deref(), Some("Pull"));

        let mut job = axial_bar_job();
        job.material.young_pa = f64::NAN;
        assert_eq!(run(&job).0.err().map(|e| e.to_wire().code), Some(WireErrorCode::InvalidInput));
    }

    /// A force spreads over its faces' summed area, so naming `X_MAX` twice in one 1000 N pull
    /// once applied 500 N. A face repeated in one load is refused before meshing, by name, by
    /// body reference, and on an assembly body; two separate loads on one face still add.
    #[test]
    fn a_face_repeated_in_one_load_is_refused_before_meshing() {
        let pull = |face_names: Vec<String>, face_refs: Vec<WireFaceRef>| WireLoad::ForceOnFaces {
            name: "Pull".into(),
            face_refs,
            face_names,
            force_n: [1000.0, 0.0, 0.0],
        };
        let r = |body: u32, f: &str| WireFaceRef { body, face: f.into() };
        let mut by_name = axial_bar_job();
        by_name.loads = vec![pull(vec!["X_MAX".into(), "X_MAX".into()], Vec::new())];
        let mut by_ref = axial_bar_job();
        by_ref.loads = vec![pull(Vec::new(), vec![r(0, "X_MAX"), r(0, "X_MAX")])];
        let mut on_assembly = crate::tied::composite_bar_job();
        on_assembly.loads = vec![pull(Vec::new(), vec![r(1, "X_MAX"), r(1, "X_MAX")])];
        for (job, label) in [(by_name, "'X_MAX'"), (by_ref, "'X_MAX'"), (on_assembly, "'Aluminium::X_MAX'")] {
            let (out, stages) = run(&job);
            let wire = out.err().map(|e| e.to_wire()).expect("a repeated face is refused");
            assert_eq!(wire.code, WireErrorCode::InvalidInput, "{wire:?}");
            assert_eq!(wire.owner.as_deref(), Some("Pull"));
            assert!(wire.message.contains(&format!("{label} is listed more than once")), "{}", wire.message);
            assert!(wire.hint.as_deref().is_some_and(|h| h.contains("List each face once")), "{wire:?}");
            assert!(!stages.contains(&WireStage::Meshing), "refused before meshing: {stages:?}");
        }
        // Two 500 N loads on X_MAX pull with 1000 N: δ = F L / E A = 1000 · 0.1 / (200e9 · 1e-4).
        let mut job = axial_bar_job();
        let half = |name: &str| WireLoad::ForceOnFaces {
            name: name.into(),
            face_refs: Vec::new(),
            face_names: vec!["X_MAX".into()],
            force_n: [500.0, 0.0, 0.0],
        };
        job.loads = vec![half("A"), half("B")];
        let (summary, _) = run(&job).0.expect("two loads solve");
        assert!((summary.applied_force_n[0] - 1000.0).abs() < 1e-9, "{:?}", summary.applied_force_n);
        assert!((summary.max_displacement_m - 5e-6).abs() < 5e-9, "{}", summary.max_displacement_m);
    }

    /// A cantilever's tip moving 0.06 and 0.16 of its length: only the second is said. Moving as a
    /// whole is no change of shape.
    #[test]
    fn a_shape_change_too_large_for_a_linear_study_is_said() {
        let warned = |force_n: f64| {
            let mut job = oracles::job(
                "large-bending",
                build_box_geometry_mm(200.0, 10.0, 10.0),
                oracles::mesh(0.008),
                vec![oracles::fixed("Clamp", &["X_MIN"])],
                Vec::new(),
            );
            job.loads = vec![WireLoad::ForceOnFaces {
                name: "Tip".into(),
                face_refs: Vec::new(),
                face_names: vec!["X_MAX".into()],
                force_n: [0.0, force_n, 0.0],
            }];
            let (summary, _) = run(&job).0.expect("the cantilever solves");
            println!("{} of the length: {:?}", summary.max_displacement_m / 0.2, summary.warnings);
            (summary.max_displacement_m / 0.2, summary.warnings.iter().any(|w| w.contains("bends or turns by")))
        };
        // F = 3 E I (w / L) / L².
        let per_share = 3.0
            * oracles::job("e", build_box_geometry_mm(1.0, 1.0, 1.0), oracles::mesh(1.0), Vec::new(), Vec::new()).material.young_pa
            * 0.01_f64.powi(4)
            / 12.0
            / 0.04;
        let (small, large) = (warned(0.06 * per_share), warned(0.16 * per_share));
        assert!((small.0 - 0.06).abs() < 0.003 && !small.1, "{small:?}");
        assert!((large.0 - 0.16).abs() < 0.008 && large.1, "{large:?}");
        let points = [[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        assert_eq!(shape_change(&points, |_| Some([5.0, 0.0, 0.0]), 0..3), 0.0);
    }

    fn code_and_hint(job: &WireJob) -> (WireErrorCode, Option<String>, Option<String>) {
        let wire = run(job).0.err().map(|e| e.to_wire()).expect("the job is refused");
        (wire.code, wire.owner, wire.hint)
    }

    #[test]
    fn a_radial_pin_alone_reports_the_axial_slide_and_spin_before_meshing() {
        let job = oracles::job(
            "radial-pin",
            oracles::ring_mm(10.0, 20.0, 5.0, 24, 0.0, 2.0 * std::f64::consts::PI),
            oracles::mesh(0.005),
            vec![oracles::pin("Pin", &["INNER_CYL"], Some(0.0), None, None)],
            Vec::new(),
        );
        let (out, stages) = run(&job);
        let wire = out.err().map(|e| e.to_wire()).expect("under-constrained");
        assert_eq!(wire.code, WireErrorCode::UnderConstrained);
        assert_eq!(wire.free_motions, vec!["free to slide along Z".to_string(), "free to rotate about Z".to_string()]);
        assert_eq!(stages, vec![WireStage::Validating]);
    }

    #[test]
    fn a_fully_held_pin_carries_a_side_load() {
        let job = oracles::job(
            "full-pin",
            oracles::ring_mm(10.0, 20.0, 5.0, 24, 0.0, 2.0 * std::f64::consts::PI),
            oracles::mesh(0.005),
            vec![oracles::pin("Pin", &["INNER_CYL"], Some(0.0), Some(0.0), Some(0.0))],
            vec![WireLoad::ForceOnFaces {
                name: "Side".into(),
                face_refs: Vec::new(),
                face_names: vec!["OUTER_CYL".into()],
                force_n: [0.0, 200.0, 50.0],
            }],
        );
        let (summary, _) = run(&job).0.expect("a fully held pin solves");
        assert!(summary.equilibrium_error_rel < 1e-6, "{}", summary.equilibrium_error_rel);
        assert!(force_error_rel(summary.applied_force_n, [0.0, 200.0, 50.0]) < 1e-9);
    }

    #[test]
    fn three_symmetry_planes_and_three_frictionless_faces_give_exact_uniform_tension() {
        // An eighth model (10 mm cube) and a bar on frictionless faces, both pulled 1000 N: σ = P / A.
        for (id, constraints, len_mm) in [
            (
                "eighth-cube",
                vec![oracles::symmetry("SymX", &["X_MIN"]), oracles::symmetry("SymY", &["Y_MIN"]), oracles::symmetry("SymZ", &["Z_MIN"])],
                10.0,
            ),
            ("frictionless-bar", vec![oracles::frictionless("Slide", &["X_MIN", "Y_MIN", "Z_MIN"])], 100.0),
        ] {
            let mut job = oracles::job(
                id,
                build_box_geometry_mm(len_mm, 10.0, 10.0),
                oracles::mesh(0.006),
                constraints,
                vec![WireLoad::ForceOnFaces {
                    name: "Pull".into(),
                    face_refs: Vec::new(),
                    face_names: vec!["X_MAX".into()],
                    force_n: [1000.0, 0.0, 0.0],
                }],
            );
            job.material = steel_no_poisson();
            let (r, _) = run(&job).0.expect("solves");
            let u = 1000.0 * len_mm * 1e-3 / (200e9 * 1e-4);
            assert!((r.max_displacement_m - u).abs() / u < 1e-6, "{id}: u {} vs {u}", r.max_displacement_m);
            assert!((r.max_von_mises_pa - 10e6).abs() / 10e6 < 1e-6, "{id}: σ {}", r.max_von_mises_pa);
            assert!(r.equilibrium_error_rel < 1e-9, "{id}: {}", r.equilibrium_error_rel);
        }
    }

    #[test]
    fn axis_aligned_symmetry_is_the_same_as_a_roller() {
        let pressure =
            || vec![WireLoad::Pressure { name: "P".into(), face_refs: Vec::new(), face_names: vec!["INNER_CYL".into()], pressure_pa: 10e6 }];
        let rollers = quarter_cylinder_job("rollers", pressure());
        let mut sym = rollers.clone();
        sym.constraints[0] = oracles::symmetry("SymX", &["X_MIN"]);
        sym.constraints[1] = oracles::symmetry("SymY", &["Y_MIN"]);
        let (a, _) = run(&rollers).0.expect("rollers");
        let (b, _) = run(&sym).0.expect("symmetry");
        assert!((a.max_displacement_m - b.max_displacement_m).abs() <= 1e-12 * a.max_displacement_m);
        assert!((a.max_von_mises_pa - b.max_von_mises_pa).abs() <= 1e-9 * a.max_von_mises_pa);
    }

    #[test]
    fn a_remote_force_lands_exactly_with_its_moment() {
        // A force off the end face's centroid: the face carries F and the moment (x_r - c) × F.
        let job = oracles::job(
            "remote-force",
            build_box_geometry_mm(50.0, 10.0, 10.0),
            oracles::mesh(0.005),
            vec![oracles::fixed("Clamp", &["X_MIN"])],
            vec![WireLoad::RemoteLoad {
                name: "Arm".into(),
                face_refs: Vec::new(),
                face_names: vec!["X_MAX".into()],
                point_m: Some([0.08, 0.005, 0.005]),
                force_n: [0.0, 0.0, -50.0],
                moment_n_m: [0.0; 3],
            }],
        );
        let (r, _) = run(&job).0.expect("solves");
        assert!(force_error_rel(r.applied_force_n, [0.0, 0.0, -50.0]) < 1e-9, "{:?}", r.applied_force_n);
        assert!(r.equilibrium_error_rel < 1e-9);
    }

    #[test]
    fn new_supports_and_loads_refuse_bad_input_cleanly() {
        let bar = axial_bar_job;

        // Body loads need a density.
        for load in [
            WireLoad::Gravity { name: "G".into(), acceleration_m_s2: [0.0, 0.0, -9.81] },
            WireLoad::Centrifugal { name: "Spin".into(), angular_velocity_rad_s: 100.0, point_m: [0.0; 3], axis: [1.0, 0.0, 0.0] },
        ] {
            let mut job = bar();
            job.material.density_kg_m3 = None;
            job.loads = vec![load];
            let (code, owner, hint) = code_and_hint(&job);
            assert_eq!(code, WireErrorCode::InvalidInput);
            assert!(owner.is_some());
            assert!(hint.unwrap_or_default().contains("density"));
        }
        let mut job = bar();
        job.loads = vec![WireLoad::Centrifugal { name: "Spin".into(), angular_velocity_rad_s: 0.0, point_m: [0.0; 3], axis: [1.0, 0.0, 0.0] }];
        assert_eq!(code_and_hint(&job).0, WireErrorCode::InvalidInput);
        job.loads = vec![WireLoad::Centrifugal { name: "Spin".into(), angular_velocity_rad_s: 9.0, point_m: [0.0; 3], axis: [0.0; 3] }];
        assert_eq!(code_and_hint(&job).0, WireErrorCode::InvalidInput);

        // A symmetry plane must be flat; a cylindrical support needs a cylinder or an axis.
        let mut job = curved_force_job();
        job.constraints.push(oracles::symmetry("Curved", &["OUTER_CYL"]));
        let (code, owner, hint) = code_and_hint(&job);
        assert_eq!((code, owner.as_deref()), (WireErrorCode::InvalidInput, Some("Curved")));
        assert!(hint.is_some());
        let mut job = bar();
        job.constraints.push(oracles::pin("FlatPin", &["X_MAX"], Some(0.0), None, None));
        let (code, owner, hint) = code_and_hint(&job);
        assert_eq!((code, owner.as_deref()), (WireErrorCode::InvalidInput, Some("FlatPin")));
        assert!(hint.unwrap_or_default().contains("axis"));
        let mut job = bar();
        job.constraints.push(oracles::pin("Nothing", &["X_MAX"], None, None, None));
        assert_eq!(code_and_hint(&job).0, WireErrorCode::InvalidInput);
        // Symmetry planes that are not parallel are two planes.
        let mut job = bar();
        job.constraints.push(oracles::symmetry("Corner", &["X_MAX", "Y_MAX"]));
        assert_eq!(code_and_hint(&job).0, WireErrorCode::InvalidInput);

        // A bearing force along the axis is refused; a zero remote load is refused.
        let mut job = oracles::bearing_job();
        if let Some(WireLoad::BearingLoad { force_n, .. }) = job.loads.first_mut() {
            *force_n = [100.0, 0.0, 10.0];
        }
        assert_eq!(code_and_hint(&job).0, WireErrorCode::InvalidInput);
        let mut job = bar();
        job.loads = vec![WireLoad::RemoteLoad {
            name: "Zero".into(),
            face_refs: Vec::new(),
            face_names: vec!["X_MAX".into()],
            point_m: None,
            force_n: [0.0; 3],
            moment_n_m: [0.0; 3],
        }];
        assert_eq!(code_and_hint(&job).0, WireErrorCode::InvalidInput);

        // Mesh controls: finite, positive, on existing faces.
        let mut job = bar();
        job.mesh.layers_through_thickness = Some(-1.0);
        assert_eq!(code_and_hint(&job).0, WireErrorCode::InvalidInput);
        let local = |faces: &[&str], size: f64| fx_sim_wire::WireLocalMeshSize {
            name: "Local".into(),
            face_refs: Vec::new(),
            face_names: faces.iter().map(|f| (*f).to_string()).collect(),
            target_size_m: size,
        };
        for (control, code) in [
            (local(&["X_MAX"], 0.0), WireErrorCode::InvalidInput),
            (local(&["X_MAX"], f64::NAN), WireErrorCode::InvalidInput),
            (local(&[], 0.001), WireErrorCode::InvalidInput),
            (local(&["NO_SUCH_FACE"], 0.001), WireErrorCode::UnknownFace),
        ] {
            let mut job = bar();
            job.mesh.local_sizes = vec![control];
            assert_eq!(code_and_hint(&job).0, code);
        }
    }

    // ------------------------------------------------ Phase 2D: "Can I trust this number?"

    /// Mesh a job's geometry exactly as the backend does (no solve).
    pub(crate) fn mesh_only(job: &WireJob) -> fieldcraft_mesh::tet::QualityMesh {
        let surf_opts = SurfaceOptions { weld_distance: job.geometry.weld_distance_m, ..SurfaceOptions::default() };
        let surface = BoundarySurface::new(&job.geometry.positions_m, &job.geometry.triangles, &job.geometry.tri_face, &surf_opts).expect("surface");
        let cdt_mesh = cdt::tetrahedralize(&surface, &CdtOptions::default()).expect("cdt");
        let analytics: Vec<Option<AnalyticSurface>> = job.geometry.faces.iter().map(|f| f.analytic.map(to_analytic)).collect();
        let qopts = QualityOptions {
            size: job.mesh.target_size_m,
            order: if job.mesh.quadratic { Order::Quadratic } else { Order::Linear },
            max_tets: job.mesh.max_tets,
            proximity: DEFAULT_LAYERS_THROUGH_THICKNESS,
            ..QualityOptions::default()
        };
        tet::quality_mesh(&surface, &cdt_mesh, analytics, &qopts).expect("quality mesh")
    }

    #[test]
    fn mesh_quality_histogram_matches_report() {
        for job in [axial_bar_job(), quarter_cylinder_job("quality-cyl", Vec::new())] {
            let qmesh = mesh_only(&job);
            let q = diagnostics::mesh_quality(&qmesh);
            let out = &qmesh.report.output;
            assert_eq!(q.jacobian_bins.iter().sum::<usize>(), qmesh.elements.len(), "{}", job.job_id);
            // The per-element corner formula is the report's own: same minimum, same mean.
            let sj: Vec<f64> =
                qmesh.elements.iter().map(|conn| diagnostics::corner_scaled_jacobian(&qmesh.points, conn).expect("measurable")).collect();
            let min = sj.iter().copied().fold(f64::INFINITY, f64::min);
            let mean = sj.iter().sum::<f64>() / sj.len() as f64;
            assert_eq!(min, out.min_scaled_jacobian, "{}", job.job_id);
            assert!((mean - out.mean_scaled_jacobian).abs() < 1e-12, "{mean} vs {}", out.mean_scaled_jacobian);
            assert_eq!(q.min_scaled_jacobian, out.min_scaled_jacobian);
            assert_eq!(q.mean_scaled_jacobian, out.mean_scaled_jacobian);
            // Every element is in the bin of its own value.
            let mut bins = [0usize; 5];
            for v in &sj {
                bins[diagnostics::jacobian_bin(*v)] += 1;
            }
            assert_eq!(bins, q.jacobian_bins);
            // Sane, finite angles and counts for a good mesh.
            assert!(q.min_dihedral_deg.is_finite() && q.max_dihedral_deg.is_finite());
            assert!(0.0 < q.min_dihedral_deg && q.min_dihedral_deg <= 70.6, "{q:?}");
            assert!(70.5 <= q.max_dihedral_deg && q.max_dihedral_deg < 180.0, "{q:?}");
            assert!(q.min_radius_ratio > 0.0 && q.min_radius_ratio <= 1.0, "{q:?}");
            assert!(q.min_scaled_jacobian > 0.0 && q.mean_scaled_jacobian <= 1.0, "{q:?}");
            assert_eq!(q.sliver_count, out.slivers);
            assert_eq!(q.inadmissible_count, 0);
            assert!(q.sliver_count < qmesh.elements.len() / 10 + 1, "{q:?}");
        }

        // The solved summary carries the same quality.
        let (out, _) = run(&axial_bar_job());
        let (summary, _) = out.expect("axial bar solves");
        let q = summary.mesh_quality.expect("mesh quality reported");
        assert_eq!(q.jacobian_bins.iter().sum::<usize>(), summary.element_count);
        assert_eq!(q.min_scaled_jacobian, summary.min_scaled_jacobian);
    }

    #[test]
    fn stress_jump_is_zero_for_uniform_bar_and_nonzero_for_bending() {
        let (out, _) = run(&axial_bar_job());
        let (summary, _) = out.expect("axial bar solves");
        let jump = summary.stress_jump.expect("stress jump reported");
        println!("uniform bar stress jump: {jump:?}");
        assert!(jump.max_jump_rel < 1e-3, "{jump:?}");
        assert!(jump.rms_jump_rel < 1e-3, "{jump:?}");
        assert!((jump.max_unaveraged_von_mises_pa - 10e6).abs() / 10e6 < 1e-4, "{jump:?}");
        assert!(!summary.warnings.iter().any(|w| w.contains("stress jump")), "{:?}", summary.warnings);

        let job = oracles::cantilever_job();
        let (out, _) = run(&job);
        let (summary, field) = out.expect("cantilever solves");
        let jump = summary.stress_jump.clone().expect("stress jump reported");
        println!("cantilever stress jump: {jump:?}");
        assert!(jump.max_jump_rel > 0.0 && jump.max_jump_pa > 0.0, "{jump:?}");
        assert!(jump.rms_jump_rel > 0.0 && jump.rms_jump_rel.is_finite(), "{jump:?}");
        assert!(
            jump.max_unaveraged_von_mises_pa >= summary.surface_max_von_mises_pa * 0.99,
            "unaveraged {} vs surface {}",
            jump.max_unaveraged_von_mises_pa,
            summary.surface_max_von_mises_pa
        );
        assert!((jump.max_jump_rel - jump.max_jump_pa / summary.surface_max_von_mises_pa).abs() < 1e-9);
        // The worst node is on the part's surface and on the faces it names.
        let p = jump.max_jump_pos_m;
        let inside = |v: f64, hi: f64| (-1e-9..=hi + 1e-9).contains(&v);
        assert!(inside(p[0], 0.1) && inside(p[1], 0.01) && inside(p[2], 0.01), "{p:?}");
        assert!(!jump.max_jump_faces.is_empty());
        let mut sorted = jump.max_jump_faces.clone();
        sorted.sort();
        sorted.dedup();
        assert_eq!(sorted, jump.max_jump_faces);
        assert!(jump.max_jump_faces.iter().all(|f| field.face_names.contains(f)));
        // The warning appears exactly when the relative jump is large.
        let warned = summary.warnings.iter().any(|w| w.contains("element-to-element stress jump"));
        assert_eq!(warned, jump.max_jump_rel > diagnostics::STRESS_JUMP_WARN_REL, "{:?}", summary.warnings);
    }

    #[test]
    fn nested_tie_role_changes_require_an_isolated_static_interface() {
        let mut job = tied::composite_bar_job();
        let group = |node| BoundGroup { nodes: BTreeSet::from([node]), ..BoundGroup::default() };
        let tie = job.ties[0].clone();
        let interface = || (0, &tie, group(1), group(2));
        let clamp = |node| (0, &job.constraints[0], group(node));
        let eligible = |job: &WireJob| isolated_static_tie(job, &[clamp(3)], &[interface()], 0);
        assert!(eligible(&job));
        for node in [1, 2] {
            assert!(!isolated_static_tie(&job, &[clamp(node)], &[interface()], 0));
            for (m, s) in [(node, 4), (4, node)] {
                assert!(!isolated_static_tie(&job, &[], &[interface(), (1, &tie, group(m), group(s))], 0));
            }
        }
        let mut multi = tie.clone();
        multi.main.push(tied::face(1, "Y_MIN"));
        assert!(!isolated_static_tie(&job, &[], &[(0, &multi, group(1), group(2))], 0));
        let mut multi_secondary = tie.clone();
        multi_secondary.secondary.push(tied::face(0, "Y_MIN"));
        assert!(!isolated_static_tie(&job, &[], &[(0, &multi_secondary, group(1), group(2))], 0));
        let mut same_body = tie.clone();
        same_body.secondary[0].body = same_body.main[0].body;
        assert!(!isolated_static_tie(&job, &[], &[(0, &same_body, group(1), group(2))], 0));
        for analysis in [
            WireAnalysisType::Thermal,
            WireAnalysisType::ThermalStress { reference_temp_c: 20.0 },
            WireAnalysisType::Modal { modes: 3, min_hz: None, max_hz: None },
            nonlinear::large_deflection_job(true).analysis,
        ] {
            job.analysis = analysis;
            assert!(!eligible(&job));
        }
        job.analysis = WireAnalysisType::Static;
        job.contacts.push(fx_sim_wire::WireContact {
            name: "Contact".into(),
            main: tie.main.clone(),
            secondary: tie.secondary.clone(),
            friction: 0.0,
            penalty_scale: None,
        });
        assert!(!eligible(&job));
        job.contacts.clear();
        job.loads.push(WireLoad::RemoteLoad {
            name: "Moment".into(),
            face_names: Vec::new(),
            face_refs: tie.main.clone(),
            point_m: None,
            force_n: [0.0; 3],
            moment_n_m: [1.0, 0.0, 0.0],
        });
        assert!(!eligible(&job));
    }

    #[test]
    fn stress_jump_warning_names_the_faces_or_the_point() {
        let job = oracles::cantilever_job();
        let mut stats = fx_sim_wire::WireStressJumpStats {
            max_jump_pa: 4e6,
            max_jump_rel: 0.4,
            rms_jump_rel: 0.05,
            max_jump_pos_m: [0.0, 0.01, 0.002],
            max_jump_faces: vec!["X_MIN".into(), "Y_MAX".into()],
            max_unaveraged_von_mises_pa: 12e6,
        };
        let w = diagnostics::stress_jump_warning(&stats, &job).expect("warns");
        assert!(w.contains("40.0% of peak") && w.contains("'X_MIN', 'Y_MAX'"), "{w}");
        stats.max_jump_faces.clear();
        let w = diagnostics::stress_jump_warning(&stats, &job).expect("warns");
        assert!(w.contains("(0.000, 10.000, 2.000) mm"), "{w}");
        stats.max_jump_rel = 0.35;
        assert_eq!(diagnostics::stress_jump_warning(&stats, &job), None);
        stats.max_jump_rel = f64::NAN;
        assert_eq!(diagnostics::stress_jump_warning(&stats, &job), None);
    }

    #[test]
    fn stress_jump_warning_recognizes_either_side_of_the_bond_by_body_and_face() {
        let mut job = tied::composite_bar_job();
        let mut stats = fx_sim_wire::WireStressJumpStats {
            max_jump_pa: 4e6,
            max_jump_rel: 0.4,
            rms_jump_rel: 0.05,
            max_jump_pos_m: [0.05, 0.01, 0.002],
            max_jump_faces: Vec::new(),
            max_unaveraged_von_mises_pa: 12e6,
        };
        for face in ["Aluminium::X_MIN", "Steel::X_MAX"] {
            stats.max_jump_faces = vec!["Steel::Y_MAX".into(), face.into()];
            let warning = diagnostics::stress_jump_warning(&stats, &job).unwrap();
            assert!(warning.contains("compare both tie directions"), "{warning}");
        }
        stats.max_jump_rel = 0.3;
        assert_eq!(diagnostics::stress_jump_warning(&stats, &job), None);
        stats.max_jump_rel = 0.4;
        stats.max_jump_faces = vec!["Steel::X_MIN".into(), "Aluminium::X_MAX".into()];
        let generic = diagnostics::stress_jump_warning(&stats, &job).unwrap();
        assert!(generic.ends_with("check for a sharp-corner singularity"), "{generic}");
        job.ties.clear();
        stats.max_jump_faces = vec!["Steel::X_MAX".into()];
        let generic = diagnostics::stress_jump_warning(&stats, &job).unwrap();
        assert!(generic.ends_with("check for a sharp-corner singularity"), "{generic}");
    }

    #[test]
    fn stress_jump_warning_skips_an_ambiguous_bond_label() {
        let mut job = tied::composite_bar_job();
        job.bodies[0].id = "A".into();
        job.bodies[1].id = "A::B".into();
        let stats = fx_sim_wire::WireStressJumpStats {
            max_jump_pa: 4e6,
            max_jump_rel: 0.4,
            rms_jump_rel: 0.05,
            max_jump_pos_m: [0.05, 0.01, 0.002],
            max_jump_faces: vec!["A::B::X_MIN".into()],
            max_unaveraged_von_mises_pa: 12e6,
        };
        let warning = diagnostics::stress_jump_warning(&stats, &job).unwrap();
        assert!(warning.contains("compare both tie directions"), "{warning}");
        let other = job.bodies[0].geometry.faces.iter_mut().find(|f| f.persistent_name == "Y_MAX").unwrap();
        other.persistent_name = "B::X_MIN".into();
        let generic = diagnostics::stress_jump_warning(&stats, &job).unwrap();
        assert!(generic.ends_with("check for a sharp-corner singularity"), "{generic}");
    }

    /// The text of one named `DataArray` (or the `Points` array), split into numbers.
    fn vtu_array(doc: &str, name: &str) -> Vec<f64> {
        let open = format!("Name=\"{name}\"");
        let start = doc.find(&open).unwrap_or_else(|| panic!("array {name} missing"));
        let body_start = start + doc[start..].find('>').expect("tag end") + 1;
        let body_end = body_start + doc[body_start..].find("</DataArray>").expect("array end");
        doc[body_start..body_end].split_whitespace().map(|t| t.parse::<f64>().expect("number")).collect()
    }

    /// Every element opens and closes in order (no XML library: a tag-balance check).
    fn assert_balanced_xml(doc: &str) {
        let mut stack: Vec<String> = Vec::new();
        let mut rest = doc;
        while let Some(at) = rest.find('<') {
            let end = rest[at..].find('>').expect("unterminated tag") + at;
            let tag = &rest[at + 1..end];
            rest = &rest[end + 1..];
            if tag.starts_with('?') {
                continue;
            }
            let name = tag.trim_start_matches('/').split_whitespace().next().unwrap_or_default().trim_end_matches('/').to_string();
            if let Some(closing) = tag.strip_prefix('/') {
                assert_eq!(stack.pop().as_deref(), Some(closing.trim()), "mismatched </{closing}>");
            } else if !tag.ends_with('/') {
                stack.push(name);
            }
        }
        assert!(stack.is_empty(), "unclosed elements {stack:?}");
    }

    #[test]
    fn volumetric_vtu_is_valid_xml_with_tet10_cells() {
        for (quadratic, cell_type, per_cell) in [(true, 24.0, 10usize), (false, 10.0, 4usize)] {
            let mut job = axial_bar_job();
            job.export_volume_vtu = true;
            job.mesh.quadratic = quadratic;
            let out = FieldCraftBackend.solve(&job, &mut no_progress()).expect("bar solves");
            let doc = String::from_utf8(out.volume_vtu.expect("volume exported")).expect("ASCII mesh.vtu");
            let (nodes, cells) = (out.summary.node_count, out.summary.element_count);
            assert!(doc.starts_with("<?xml version=\"1.0\"?>\n<VTKFile type=\"UnstructuredGrid\" version=\"0.1\" byte_order=\"LittleEndian\">"));
            assert!(doc.contains(&format!("<Piece NumberOfPoints=\"{nodes}\" NumberOfCells=\"{cells}\">")));
            assert!(doc.contains("<PointData Vectors=\"Displacement\" Scalars=\"von_mises_avg_pa\">"));
            assert!(doc.contains("<CellData Scalars=\"von_mises_elem_max_pa\">"));
            assert_balanced_xml(&doc);

            let points = vtu_array(&doc, "Points");
            let conn = vtu_array(&doc, "connectivity");
            let offsets = vtu_array(&doc, "offsets");
            let types = vtu_array(&doc, "types");
            assert_eq!(points.len(), nodes * 3);
            assert_eq!(conn.len(), cells * per_cell);
            assert_eq!(offsets.len(), cells);
            assert_eq!(offsets.last().copied(), Some((cells * per_cell) as f64));
            assert!(types.iter().all(|&t| t == cell_type) && types.len() == cells);
            assert_eq!(vtu_array(&doc, "Displacement").len(), nodes * 3);
            for name in ["von_mises_avg_pa", "principal_max_pa", "principal_min_pa"] {
                assert_eq!(vtu_array(&doc, name).len(), nodes, "{name}");
            }
            let elem_vm = vtu_array(&doc, "von_mises_elem_max_pa");
            assert_eq!(elem_vm.len(), cells);
            // Uniform 10 MPa tension everywhere, in every element and at every node.
            assert!(elem_vm.iter().all(|v| (v - 10e6).abs() / 10e6 < 1e-4));
            assert!(vtu_array(&doc, "von_mises_avg_pa").iter().all(|v| (v - 10e6).abs() / 10e6 < 1e-4));

            // Positive VTK orientation and (on this flat-sided bar) mid-side nodes at their edge
            // midpoints in VTK's slots: no inverted or twisted cells.
            let p = |n: f64| {
                let i = n as usize * 3;
                [points[i], points[i + 1], points[i + 2]]
            };
            let sub = |a: [f64; 3], b: [f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
            for cell in conn.chunks(per_cell) {
                let [a, b, c, d] = [p(cell[0]), p(cell[1]), p(cell[2]), p(cell[3])];
                let (u, v, w) = (sub(b, a), sub(c, a), sub(d, a));
                let det = u[0] * (v[1] * w[2] - v[2] * w[1]) - u[1] * (v[0] * w[2] - v[2] * w[0]) + u[2] * (v[0] * w[1] - v[1] * w[0]);
                assert!(det > 0.0, "inverted cell {cell:?}");
                if per_cell == 10 {
                    for (slot, (i, j)) in [(4, (0, 1)), (5, (1, 2)), (6, (2, 0)), (7, (0, 3)), (8, (1, 3)), (9, (2, 3))] {
                        let (pi, pj, m) = (p(cell[i]), p(cell[j]), p(cell[slot]));
                        let off = vec3_norm(sub(m, [(pi[0] + pj[0]) / 2.0, (pi[1] + pj[1]) / 2.0, (pi[2] + pj[2]) / 2.0]));
                        assert!(off < 1e-9, "slot {slot} is not the midpoint of {i}-{j} ({off})");
                    }
                }
            }
        }

        // Without the flag nothing is built.
        let out = FieldCraftBackend.solve(&axial_bar_job(), &mut no_progress()).expect("bar solves");
        assert!(out.volume_vtu.is_none());
        assert_eq!(out.summary.volume_vtu_file, None);
    }

    #[test]
    fn run_folder_writes_mesh_vtu_only_when_asked() {
        let dir = std::env::temp_dir().join(format!("fea-worker-vtu-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("job dir");
        let summary_of = || -> WireResultSummary {
            serde_json::from_slice(&std::fs::read(dir.join("results/summary.json")).expect("summary")).expect("summary json")
        };
        let mut job = axial_bar_job();
        job.export_volume_vtu = true;
        std::fs::write(dir.join("request.json"), serde_json::to_vec(&job).expect("job")).expect("request");
        run_job_folder(&dir, Some(2)).expect("run");
        assert_eq!(summary_of().volume_vtu_file.as_deref(), Some("mesh.vtu"));
        let doc = std::fs::read_to_string(dir.join("results/mesh.vtu")).expect("mesh.vtu written");
        assert!(doc.contains("<VTKFile type=\"UnstructuredGrid\""));
        assert!(!dir.join("results/mesh.vtu.tmp").exists());

        job.export_volume_vtu = false;
        std::fs::write(dir.join("request.json"), serde_json::to_vec(&job).expect("job")).expect("request");
        run_job_folder(&dir, Some(2)).expect("rerun");
        assert_eq!(summary_of().volume_vtu_file, None);
        assert!(!dir.join("results/mesh.vtu").exists(), "a stale volume export was left behind");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Solvers with their own limits type (CFD's lattice Boltzmann) run on the job's thread cap,
    /// not on the default pool of every core.
    #[test]
    fn with_job_threads_applies_the_job_thread_cap() {
        let mut job = axial_bar_job();
        job.limits.max_threads = Some(2);
        assert_eq!(with_job_threads(&job, fieldcraft_parallel::current_threads), 2);
        job.limits.max_threads = Some(1);
        assert_eq!(with_job_threads(&job, fieldcraft_parallel::current_threads), 1);
        job.limits.max_threads = None;
        assert_eq!(with_job_threads(&job, fieldcraft_parallel::current_threads), default_worker_threads());
    }

    /// Three tied bodies meshed in parallel on 4 threads come out exactly as on 1 thread (one body
    /// at a time), through the real `prepare_model` and the full solve.
    #[test]
    fn assembly_bodies_mesh_in_parallel_exactly_as_one_at_a_time() {
        use crate::tied::{assembly_job, box_body, face, fixed_refs, force_refs, tie};
        let base = assembly_job(
            "parallel-meshing-chain",
            vec![
                box_body("Left", [30.0, 10.0, 10.0], [0.0; 3], steel(), Some(0.004)),
                box_body("Middle", [30.0, 10.0, 10.0], [30.0, 0.0, 0.0], steel(), Some(0.005)),
                box_body("Right", [30.0, 10.0, 10.0], [60.0, 0.0, 0.0], steel(), Some(0.0045)),
            ],
            vec![tie("Left-Middle", face(1, "X_MIN"), face(0, "X_MAX")), tie("Middle-Right", face(1, "X_MAX"), face(2, "X_MIN"))],
            0.005,
            vec![fixed_refs("Clamp", vec![face(0, "X_MIN")])],
            vec![force_refs("Pull", vec![face(2, "X_MAX")], [1000.0, 0.0, 0.0])],
        );
        let with_threads = |n: usize| {
            let mut job = base.clone();
            job.limits.max_threads = Some(n);
            job
        };
        let (one, four) = (with_threads(1), with_threads(4));

        let p1 = prepare_model(&one, &mut no_progress()).expect("meshes on 1 thread");
        let p4 = prepare_model(&four, &mut no_progress()).expect("meshes on 4 threads");
        assert_eq!(p1.layout.ids, vec!["Left".to_string(), "Middle".to_string(), "Right".to_string()]);
        assert_eq!(p1.layout.ids, p4.layout.ids, "body order");
        let bits = |m: &QualityMesh| m.points.iter().flat_map(|p| p.map(f64::to_bits)).collect::<Vec<u64>>();
        assert_eq!(bits(&p1.qmesh), bits(&p4.qmesh), "node positions");
        assert_eq!(p1.qmesh.elements, p4.qmesh.elements, "elements");
        assert_eq!(p1.qmesh.report.volume.to_bits(), p4.qmesh.report.volume.to_bits(), "mesh volume");

        let o1 = FieldCraftBackend.solve(&one, &mut no_progress()).expect("solves on 1 thread");
        let o4 = FieldCraftBackend.solve(&four, &mut no_progress()).expect("solves on 4 threads");
        assert_eq!((o1.summary.node_count, o1.summary.element_count), (o4.summary.node_count, o4.summary.element_count));
        assert_eq!(o1.summary.max_displacement_m.to_bits(), o4.summary.max_displacement_m.to_bits(), "max displacement");
        assert_eq!(o1.summary.max_von_mises_pa.to_bits(), o4.summary.max_von_mises_pa.to_bits(), "max von Mises");
        assert_eq!(o1.surface_field.to_bytes().expect("encode 1t"), o4.surface_field.to_bytes().expect("encode 4t"), "surface field");
    }

    /// F1: worker advertises Protocol v4 and every capability in `WORKER_CAPABILITIES`, and JSON
    /// output round-trips them cleanly.
    #[test]
    fn f1_worker_info_advertises_protocol_v4_capabilities() {
        let info = worker_info();
        assert_eq!(info.protocol_version, PROTOCOL_VERSION);
        let expected: Vec<String> = fx_sim_wire::WORKER_CAPABILITIES.iter().map(|s| (*s).to_owned()).collect();
        assert_eq!(info.capabilities, expected);
        assert!(info.missing_capabilities(fx_sim_wire::WORKER_CAPABILITIES).is_empty());
        let json = serde_json::to_string(&info).expect("serialize worker info");
        let back: WireWorkerInfo = serde_json::from_str(&json).expect("deserialize worker info");
        assert_eq!(back, info);
    }

    /// B11: exact reproduction of `physics/03-pure-moment-equilibrium-blowup`: a 10 N·m pure
    /// bending moment on a 100×10×10 mm bar (σ = 60 MPa) has near-zero net force, so force
    /// equilibrium must normalize by a physical gross force scale rather than residual cancellation
    /// noise, and moment equilibrium must balance independently.
    #[test]
    fn b11_pure_moment_has_well_scaled_force_and_moment_equilibrium() {
        let mut job = oracles::job(
            "b11-pure-moment",
            build_box_geometry_mm(100.0, 10.0, 10.0),
            oracles::mesh(0.004),
            vec![oracles::fixed("Clamp", &["X_MIN"])],
            vec![WireLoad::RemoteLoad {
                name: "Moment".into(),
                face_refs: Vec::new(),
                face_names: vec!["X_MAX".into()],
                point_m: None,
                force_n: [0.0, 0.0, 0.0],
                moment_n_m: [0.0, 10.0, 0.0],
            }],
        );
        job.material = steel_no_poisson();
        let (summary, _) = run(&job).0.expect("pure moment solves");
        assert!((summary.max_von_mises_pa - 60e6).abs() / 60e6 < 1e-3, "von Mises {}", summary.max_von_mises_pa);
        assert!(summary.equilibrium_error_rel < 1e-6, "force eq err {} (was 610.77!)", summary.equilibrium_error_rel);
        let scale = summary.equilibrium_force_scale_n.expect("equilibrium_force_scale_n");
        let residual = summary.equilibrium_force_residual_n.expect("equilibrium_force_residual_n");
        assert!(scale > 50.0, "gross force scale should be physically large, got {scale}");
        assert!(residual < 1e-4, "force residual {residual}");
        let m_err = summary.moment_equilibrium_error_rel.expect("moment_equilibrium_error_rel");
        let m_res = summary.moment_equilibrium_residual_n_m.expect("moment_equilibrium_residual_n_m");
        assert!(m_err < 1e-6, "moment eq err {m_err}");
        assert!(m_res < 1e-6, "moment residual {m_res}");
    }

    /// B11: opposing equal forces whose resultant cancels to zero still have a physical gross load
    /// scale, and an ordinary single-force bar populates both force and moment equilibrium fields.
    #[test]
    fn b11_opposing_forces_and_single_force_bar_equilibrium() {
        // Opposing equal forces (+500 N on Y_MAX and -500 N on Y_MIN): net applied force is 0 N.
        let mut opposing = axial_bar_job();
        opposing.job_id = "b11-opposing".into();
        opposing.loads = vec![
            WireLoad::ForceOnFaces { name: "PushTop".into(), face_refs: Vec::new(), face_names: vec!["Y_MAX".into()], force_n: [0.0, 500.0, 0.0] },
            WireLoad::ForceOnFaces {
                name: "PushBottom".into(),
                face_refs: Vec::new(),
                face_names: vec!["Y_MIN".into()],
                force_n: [0.0, -500.0, 0.0],
            },
        ];
        let (s_opp, _) = run(&opposing).0.expect("opposing forces solve");
        assert!(vec3_norm(s_opp.applied_force_n) < 1e-6, "net applied should cancel: {:?}", s_opp.applied_force_n);
        assert!(s_opp.equilibrium_error_rel < 1e-6, "opposing eq err {}", s_opp.equilibrium_error_rel);
        assert!(s_opp.equilibrium_force_scale_n.is_some_and(|v| v > 999.0), "{:?}", s_opp.equilibrium_force_scale_n);
        assert!(s_opp.moment_equilibrium_error_rel.is_some_and(|v| v < 1e-6), "{:?}", s_opp.moment_equilibrium_error_rel);

        // Ordinary single-force bar.
        let (s_bar, _) = run(&axial_bar_job()).0.expect("axial bar solves");
        assert!(s_bar.equilibrium_error_rel < 1e-9, "bar eq err {}", s_bar.equilibrium_error_rel);
        assert!(s_bar.equilibrium_force_scale_n.is_some_and(|v| v > 999.0), "{:?}", s_bar.equilibrium_force_scale_n);
        assert!(s_bar.equilibrium_force_residual_n.is_some_and(|v| v < 1e-6), "{:?}", s_bar.equilibrium_force_residual_n);
        assert!(s_bar.moment_equilibrium_error_rel.is_some_and(|v| v < 1e-9), "{:?}", s_bar.moment_equilibrium_error_rel);
        assert!(s_bar.moment_equilibrium_residual_n_m.is_some_and(|v| v < 1e-6), "{:?}", s_bar.moment_equilibrium_residual_n_m);
    }

    /// E3: volume VTU for a fatigue study is augmented after fatigue post-processing and carries
    /// `fatigue_log_life_log10_n_`, `fatigue_damage`, and `fatigue_sf` matching the surface VTU.
    #[test]
    fn e3_fatigue_volume_vtu_includes_aligned_fatigue_arrays() {
        let mut job = fatigue::oracle_bar_job("e3-fatigue-vtu", 300e6, fatigue::oracle_config(-1.0, fx_sim_wire::WireMeanStressCorrection::Goodman));
        job.export_volume_vtu = true;
        let out = FieldCraftBackend.solve(&job, &mut no_progress()).expect("fatigue bar solves");
        let doc = String::from_utf8(out.volume_vtu.expect("volume VTU written")).expect("ASCII VTU");
        assert_balanced_xml(&doc);
        let nodes = out.summary.node_count;
        for name in [vtu::VTU_FATIGUE_LOG_LIFE, vtu::VTU_FATIGUE_DAMAGE, vtu::VTU_FATIGUE_SF] {
            let arr = vtu::extract_point_scalar(&doc, name).unwrap_or_else(|| panic!("missing `{name}` in volume VTU"));
            assert_eq!(arr.len(), nodes, "`{name}` node count mismatch");
            assert!(arr.iter().all(|v| v.is_finite()), "`{name}` has non-finite values");
        }
        let fat = out.summary.fatigue.as_ref().expect("fatigue summary");
        let sf = vtu::extract_point_scalar(&doc, vtu::VTU_FATIGUE_SF).expect("fatigue_sf");
        let min_vtu_sf = sf.iter().copied().fold(f64::INFINITY, f64::min);
        assert!((min_vtu_sf - fat.min_fatigue_sf).abs() < 1e-3, "volume min SF {min_vtu_sf} vs summary {}", fat.min_fatigue_sf);
    }

    /// Fully reversed axial loading and zero Poisson ratio give the same amplitude
    /// at every node. Rounding stress to f32 before fatigue would reverse the life
    /// classification in both cases, even though the final fields fit in f32.
    #[test]
    fn fatigue_near_the_knee_preserves_the_life_branch_in_every_nodal_export() {
        use fx_sim_wire::{FIELD_FATIGUE_DAMAGE, FIELD_FATIGUE_LOG_LIFE, FIELD_FATIGUE_SF, WireFatigueConfig, WireMeanStressCorrection};
        const KSI: f64 = 1_000.0 * 0.453_592_37 * 9.806_65 / (0.0254 * 0.0254);
        const CYCLES: f64 = 1e7;
        // 45 ksi rounds down to 310264064 Pa. The second amplitude rounds up to 310264096 Pa.
        for (peak, limit) in [(45.0 * KSI, 310_264_073.0), (310_264_085.0, 310_264_090.0)] {
            let cfg = WireFatigueConfig {
                load_ratio: -1.0,
                ultimate_pa: 117.0 * KSI,
                endurance_pa: limit,
                endurance_cycles: CYCLES,
                design_cycles: CYCLES,
                mean_stress: WireMeanStressCorrection::Goodman,
                sn_curve: Vec::new(),
                scatter: None,
                notch_material: None,
            };
            let infinite = peak <= limit;
            let life = if infinite { fatigue::INFINITE_LIFE } else { fatigue::basquin_life_exact(peak, cfg.ultimate_pa, limit, CYCLES) };
            let damage = if infinite { 0.0 } else { CYCLES / life };
            let mut job = fatigue::oracle_bar_job("fatigue-knee", peak, cfg);
            job.material.yield_pa = Some(98.5 * KSI);
            job.export_volume_vtu = true;
            let out = FieldCraftBackend.solve(&job, &mut no_progress()).expect("uniform axial fatigue solve");
            let f = out.summary.fatigue.as_ref().unwrap();
            assert_eq!(f.infinite_life, infinite, "peak {peak} Pa, limit {limit} Pa");
            assert!((f.min_life_cycles / life - 1.0).abs() < 1e-8 && (f.max_damage - damage).abs() < 1e-8, "{f:?}");
            let surface = &out.surface_field;
            let volume = out.volume_field.as_ref().unwrap();
            let doc = std::str::from_utf8(out.volume_vtu.as_deref().unwrap()).unwrap();
            for (name, vtu_name, expected) in [
                (FIELD_FATIGUE_LOG_LIFE, vtu::VTU_FATIGUE_LOG_LIFE, life.log10()),
                (FIELD_FATIGUE_DAMAGE, vtu::VTU_FATIGUE_DAMAGE, damage),
                (FIELD_FATIGUE_SF, vtu::VTU_FATIGUE_SF, limit / peak),
            ] {
                for (source, field, count) in [
                    ("FXSF", &surface.field(0, name).unwrap().values, surface.positions_m.len()),
                    ("FXVF", &volume.field(name).unwrap().values, volume.positions_m.len()),
                ] {
                    assert!(count > 0 && field.len() == count);
                    for (i, &value) in field.iter().enumerate() {
                        assert!((f64::from(value) - expected).abs() < 1e-6, "{source} {name}[{i}] = {value}, expected {expected}");
                    }
                }
                let values = vtu::extract_point_scalar(doc, vtu_name).unwrap();
                assert_eq!(values.len(), out.summary.node_count);
                for (i, value) in values.iter().enumerate() {
                    assert!((value - expected).abs() < 1e-8, "VTU {vtu_name}[{i}] = {value}, expected {expected}");
                }
            }
        }
    }

    /// B8: touching bonded shear control (`07i`) balances moments to machine precision without a
    /// moment warning, whereas a 1 mm separated gap (`07h`) is refused because mortar ties cannot
    /// transmit the offset couple, and a one-sided overhang (`07j`) automatically orients the tie
    /// to conserve moment equilibrium.
    #[test]
    fn b8_tied_gap_refused_and_touching_and_overhang_conserve_moments() {
        // 1. Touching shear control (`07i_static_tied_nogap_shear_moment_eq`): 1000 N shear.
        let touching = tied::assembly_job(
            "b8-touching-shear",
            vec![
                tied::box_body("Body1", [50.0, 10.0, 10.0], [0.0, 0.0, 0.0], steel(), Some(0.004)),
                tied::box_body("Body2", [50.0, 10.0, 10.0], [0.0, 10.0, 0.0], steel(), Some(0.005)),
            ],
            vec![tied::tie("Bond", tied::face(1, "Y_MIN"), tied::face(0, "Y_MAX"))],
            0.005,
            vec![tied::fixed_refs("Clamp", vec![tied::face(1, "Y_MAX")])],
            vec![tied::force_refs("Shear", vec![tied::face(0, "Y_MIN")], [1000.0, 0.0, 0.0])],
        );
        let (s_touch, _) = run(&touching).0.expect("touching shear solves");
        assert!(s_touch.equilibrium_error_rel < 1e-9, "force eq {}", s_touch.equilibrium_error_rel);
        assert!(s_touch.moment_equilibrium_error_rel.is_some_and(|e| e < 1e-9), "moment eq {:?}", s_touch.moment_equilibrium_error_rel);
        assert!(s_touch.moment_equilibrium_residual_n_m.is_some_and(|r| r < 1e-9), "moment res {:?}", s_touch.moment_equilibrium_residual_n_m);
        assert!(
            !s_touch.warnings.iter().any(|w| w.to_ascii_lowercase().contains("moment equilibrium")),
            "clean control must not emit moment warning: {:?}",
            s_touch.warnings
        );

        // 2. 1 mm separated gap (`07h_static_tied_gap_shear_moment_eq`): refused before solving.
        let mut gap_tie = tied::tie("Bond", tied::face(1, "Y_MIN"), tied::face(0, "Y_MAX"));
        gap_tie.position_tolerance_m = Some(0.002);
        let gapped = tied::assembly_job(
            "b8-gap-shear",
            vec![
                tied::box_body("Body1", [50.0, 10.0, 10.0], [0.0, 0.0, 0.0], steel(), Some(0.005)),
                tied::box_body("Body2", [50.0, 10.0, 10.0], [0.0, 11.0, 0.0], steel(), Some(0.005)),
            ],
            vec![gap_tie],
            0.005,
            vec![tied::fixed_refs("Clamp", vec![tied::face(1, "Y_MAX")])],
            vec![tied::force_refs("Shear", vec![tied::face(0, "Y_MIN")], [1000.0, 0.0, 0.0])],
        );
        let err = run(&gapped).0.expect_err("1 mm bridged structural gap must be refused").to_wire();
        assert_eq!(err.code, WireErrorCode::InvalidInput, "{err:?}");
        assert!(err.message.contains("gap") && err.message.contains("moment"), "{err:?}");

        // 3. One-sided overhang (`07j_static_overhang_tied_force`): automatically orients smaller
        //    face as secondary and preserves moment equilibrium.
        let overhang = tied::assembly_job(
            "b8-overhang-static",
            vec![
                tied::box_body("Body1", [50.0, 10.0, 14.0], [0.0, 0.0, 0.0], steel(), Some(0.005)),
                tied::box_body("Body2", [50.0, 10.0, 10.0], [0.0, 10.0, 0.0], steel(), Some(0.005)),
            ],
            vec![tied::tie("Bond", tied::face(1, "Y_MIN"), tied::face(0, "Y_MAX"))],
            0.005,
            vec![tied::fixed_refs("Clamp", vec![tied::face(1, "Y_MAX")])],
            vec![tied::force_refs("Pull", vec![tied::face(0, "X_MAX")], [1000.0, 0.0, 0.0])],
        );
        let (s_over, _) = run(&overhang).0.expect("one-sided overhang reorients and solves");
        assert!(s_over.moment_equilibrium_error_rel.is_some_and(|e| e < 1e-9), "overhang moment eq {:?}", s_over.moment_equilibrium_error_rel);

        // 4. Mutual partial overhang (neither side contained in the other): refused.
        let mutual = tied::assembly_job(
            "b6-mutual-overhang-static",
            vec![
                tied::box_body("Body1", [40.0, 10.0, 14.0], [0.0, 0.0, 0.0], steel(), Some(0.006)),
                tied::box_body("Body2", [40.0, 10.0, 10.0], [10.0, 10.0, 0.0], steel(), Some(0.006)),
            ],
            vec![tied::tie("Bond", tied::face(1, "Y_MIN"), tied::face(0, "Y_MAX"))],
            0.006,
            vec![tied::fixed_refs("Clamp", vec![tied::face(1, "Y_MAX")])],
            vec![tied::force_refs("Pull", vec![tied::face(0, "X_MAX")], [1000.0, 0.0, 0.0])],
        );
        let err = run(&mutual).0.expect_err("mutual partial overhang must be refused").to_wire();
        assert_eq!(err.code, WireErrorCode::InvalidInput, "{err:?}");
        assert!(err.message.contains("overlap"), "{err:?}");
    }

    /// B8 / balance note: moment residual trust warning triggers above threshold, stays silent on
    /// clean controls, and opposing static pressures (`04d`) normalize against individual loads
    /// without FieldCraft's spurious zero-net balance warning.
    #[test]
    fn b8_equilibrium_trust_warnings_and_static_opposing_pressure_scale() {
        let mut warnings = vec!["loads and reactions differ by 1.372e-12 (relative 1.0e0)".to_string()];
        apply_equilibrium_warnings(&mut warnings, 1e-12, 2000.0, 5e-16, 1e-14, 50.0, 2e-16);
        assert!(warnings.is_empty(), "spurious balance warning should be stripped: {warnings:?}");

        let mut bad_moment = Vec::new();
        apply_equilibrium_warnings(&mut bad_moment, 1e-11, 1664.0, 6e-15, 1.0, 21.0, 0.0476);
        assert!(
            bad_moment.iter().any(|w| w.contains("Moment equilibrium residual") && w.contains("4.76%")),
            "expected explicit moment residual trust warning: {bad_moment:?}"
        );

        let opp_p = oracles::job(
            "04d-static-opposing-pressure",
            build_box_geometry_mm(100.0, 10.0, 10.0),
            oracles::mesh(0.005),
            vec![oracles::frictionless("SX", &["X_MIN"]), oracles::frictionless("SY", &["Y_MIN"]), oracles::frictionless("SZ", &["Z_MIN"])],
            vec![
                WireLoad::Pressure { name: "Ptop".into(), face_refs: Vec::new(), face_names: vec!["Z_MAX".into()], pressure_pa: 1e6 },
                WireLoad::Pressure { name: "Pbot".into(), face_refs: Vec::new(), face_names: vec!["Z_MIN".into()], pressure_pa: 1e6 },
            ],
        );
        let (s, _) = run(&opp_p).0.expect("static opposing pressures solve");
        assert!(s.equilibrium_force_scale_n.is_some_and(|v| (v - 2000.0).abs() < 1.0), "{:?}", s.equilibrium_force_scale_n);
        assert!(s.equilibrium_error_rel < 1e-9, "eq={}", s.equilibrium_error_rel);
        assert!(s.moment_equilibrium_error_rel.is_some_and(|v| v < 1e-9), "{:?}", s.moment_equilibrium_error_rel);
        assert!(
            !s.warnings.iter().any(|w| w.starts_with("loads and reactions differ by ")),
            "spurious balance warning should not appear: {:?}",
            s.warnings
        );
    }
}
