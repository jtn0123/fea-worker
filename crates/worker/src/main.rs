use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::time::Instant;

use fieldcraft_mesh::cdt::{self, CdtOptions};
use fieldcraft_mesh::surface::{BoundarySurface, SurfaceOptions};
use fieldcraft_mesh::tet::geometry::AnalyticSurface;
use fieldcraft_mesh::tet::{self, Order, QualityOptions};
use fieldcraft_model::{
    BoundaryCondition, Elastic, ElementFace, ElementKind, Formulation, Load, Material, Model,
    Procedure, Section, SectionKind, Set, Step, Target,
};
use fieldcraft_solver::{Limits, solve_static};
use fx_sim_wire::{
    PROTOCOL_VERSION, WireAnalyticSurface, WireConstraint, WireFace, WireGeometry, WireJob,
    WireLimits, WireLoad, WireMaterial, WireMeshSettings, WireResultSummary, WireSurfaceField,
    mm_to_m, mm2_to_m2, mm3_to_m3,
};

#[derive(Debug, thiserror::Error)]
enum WorkerError {
    #[error("protocol mismatch: expected {PROTOCOL_VERSION}, got {0}")]
    ProtocolMismatch(u32),
    #[error("missing or unknown face referenced by {owner}: {face}")]
    UnknownFace { owner: String, face: String },
    #[error("boundary face {face} has zero mesh faces after volume meshing")]
    EmptyBoundaryFace { face: String },
    #[error("mesh parity check failed: {0}")]
    Parity(String),
    #[error("mesh error: {0}")]
    Mesh(#[from] fieldcraft_mesh::Error),
    #[error("model error: {0}")]
    Model(#[from] fieldcraft_model::Error),
    #[error("solver error: {0}")]
    Solver(#[from] fieldcraft_solver::Error),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
}

trait SimBackend {
    fn run_static(&self, job: &WireJob) -> Result<(WireResultSummary, WireSurfaceField), WorkerError>;
}

struct FieldCraftBackend;

fn to_analytic(s: WireAnalyticSurface) -> AnalyticSurface {
    match s {
        WireAnalyticSurface::Plane { point_m, normal } => {
            AnalyticSurface::Plane { point: point_m, normal }
        }
        WireAnalyticSurface::Cylinder { origin_m, axis, radius_m } => {
            AnalyticSurface::Cylinder { origin: origin_m, axis, radius: radius_m }
        }
        WireAnalyticSurface::Cone { apex_m, axis, half_angle_rad } => {
            AnalyticSurface::Cone { apex: apex_m, axis, half_angle: half_angle_rad }
        }
        WireAnalyticSurface::Sphere { center_m, radius_m } => {
            AnalyticSurface::Sphere { center: center_m, radius: radius_m }
        }
        WireAnalyticSurface::Torus { center_m, axis, major_m, minor_m } => {
            AnalyticSurface::Torus { center: center_m, axis, major: major_m, minor: minor_m }
        }
    }
}

fn tri_area(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let cx = ab[1] * ac[2] - ab[2] * ac[1];
    let cy = ab[2] * ac[0] - ab[0] * ac[2];
    let cz = ab[0] * ac[1] - ab[1] * ac[0];
    0.5 * (cx * cx + cy * cy + cz * cz).sqrt()
}

fn vec3_norm(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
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

impl SimBackend for FieldCraftBackend {
    fn run_static(&self, job: &WireJob) -> Result<(WireResultSummary, WireSurfaceField), WorkerError> {
        if job.protocol_version != PROTOCOL_VERSION {
            return Err(WorkerError::ProtocolMismatch(job.protocol_version));
        }

        let mut warnings = Vec::new();
        let name_to_face: BTreeMap<&str, u32> = job
            .geometry
            .faces
            .iter()
            .enumerate()
            .map(|(i, f)| (f.persistent_name.as_str(), i as u32))
            .collect();

        // Flag any inferred faces used by BCs or loads.
        let check_face = |owner: &str, name: &str, warnings: &mut Vec<String>| -> Result<u32, WorkerError> {
            let &idx = name_to_face.get(name).ok_or_else(|| WorkerError::UnknownFace {
                owner: owner.to_string(),
                face: name.to_string(),
            })?;
            if job.geometry.faces[idx as usize].inferred {
                warnings.push(format!(
                    "{owner}: bound to inferred face '{name}' (topology may shift after CAD edits)"
                ));
            }
            Ok(idx)
        };

        // 1. Volume mesh (CDT + curved Tet10 quality pipeline).
        let mesh_start = Instant::now();
        let surf_opts = SurfaceOptions {
            weld_distance: job.geometry.weld_distance_m,
            ..SurfaceOptions::default()
        };
        let surface = BoundarySurface::new(
            &job.geometry.positions_m,
            &job.geometry.triangles,
            &job.geometry.tri_face,
            &surf_opts,
        )?;
        let cdt_mesh = cdt::tetrahedralize(&surface, &CdtOptions::default())?;
        let analytics: Vec<Option<AnalyticSurface>> =
            job.geometry.faces.iter().map(|f| f.analytic.map(to_analytic)).collect();
        let qopts = QualityOptions {
            size: job.mesh.target_size_m,
            order: if job.mesh.quadratic { Order::Quadratic } else { Order::Linear },
            max_tets: job.mesh.max_tets,
            ..QualityOptions::default()
        };
        let qmesh = tet::quality_mesh(&surface, &cdt_mesh, analytics, &qopts)?;
        let mesh_elapsed_ms = mesh_start.elapsed().as_millis() as u64;

        if qmesh.report.output.inadmissible > 0 {
            return Err(WorkerError::Parity(format!(
                "{} inadmissible elements in output mesh",
                qmesh.report.output.inadmissible
            )));
        }

        // Check volume parity if CAD volume was supplied.
        let cad_volume_error_rel = job.geometry.cad_volume_m3.map(|cad_v| {
            ((qmesh.report.volume - cad_v) / cad_v.max(1e-30)).abs()
        });
        if let Some(err) = cad_volume_error_rel {
            if err > 0.05 {
                warnings.push(format!(
                    "Mesh volume differs from CAD volume by {:.2}%",
                    err * 100.0
                ));
            }
        }

        // 2. Assemble FieldCraft Model.
        let mut model = Model::default();
        for (i, &pt) in qmesh.points.iter().enumerate() {
            model.set_node((i + 1) as u32, pt)?;
        }
        let mut all_elements = Vec::with_capacity(qmesh.elements.len());
        for (i, conn) in qmesh.elements.iter().enumerate() {
            let label = (i + 1) as u32;
            let nodes_1based: Vec<u32> = conn.iter().map(|&n| n + 1).collect();
            model.set_element(label, qmesh.kind, nodes_1based)?;
            all_elements.push(label);
        }

        let mat_name = sanitize_fc_name("MAT", &job.material.name);
        model.add_material(
            &mat_name,
            Material {
                elastic: Some(Elastic::Isotropic {
                    young: job.material.young_pa,
                    poisson: job.material.poisson,
                }),
                density: job.material.density_kg_m3,
                ..Material::default()
            },
        )?;
        model.add_set("ALL_SOLIDS", Set { elements: all_elements, ..Set::default() })?;
        model.add_section(
            "SOLID_SEC",
            Section {
                set: "ALL_SOLIDS".into(),
                material: mat_name,
                kind: SectionKind::Solid {},
                formulation: Formulation::default(),
                reference_point: None,
            },
        )?;
        model.add_step(Step::new("Static", Procedure::Static {}), None)?;

        // Group mesh boundary nodes and element faces by B-rep face index.
        let mut face_nodes: BTreeMap<u32, BTreeSet<u32>> = BTreeMap::new();
        let mut face_elem_faces: BTreeMap<u32, Vec<ElementFace>> = BTreeMap::new();
        let mut face_areas: BTreeMap<u32, f64> = BTreeMap::new();
        let kind_faces = qmesh.kind.faces();
        for b in &qmesh.boundary {
            let elem_idx = b.tet as usize;
            let elem_label = b.tet + 1;
            let Some(ef_num) = b.element_face() else {
                continue;
            };
            face_elem_faces
                .entry(b.face)
                .or_default()
                .push(ElementFace { element: elem_label, face: ef_num });

            let conn = &qmesh.elements[elem_idx];
            let face_slots = kind_faces[(ef_num - 1) as usize];
            let set = face_nodes.entry(b.face).or_default();
            for &slot in face_slots {
                set.insert(conn[slot] + 1);
            }
            let a = qmesh.points[conn[face_slots[0]] as usize];
            let b_pt = qmesh.points[conn[face_slots[1]] as usize];
            let c = qmesh.points[conn[face_slots[2]] as usize];
            *face_areas.entry(b.face).or_insert(0.0) += tri_area(a, b_pt, c);
        }

        // Apply constraints.
        for (idx, c) in job.constraints.iter().enumerate() {
            let (name, faces, values) = match c {
                WireConstraint::Fixed { name, face_names } => {
                    (name, face_names, [Some(0.0), Some(0.0), Some(0.0), None, None, None])
                }
                WireConstraint::Displacement { name, face_names, values_m } => {
                    (name, face_names, [values_m[0], values_m[1], values_m[2], None, None, None])
                }
            };
            let mut nodes = BTreeSet::new();
            for fname in faces {
                let fid = check_face(name, fname, &mut warnings)?;
                let fset = face_nodes.get(&fid).ok_or_else(|| WorkerError::EmptyBoundaryFace {
                    face: fname.clone(),
                })?;
                nodes.extend(fset.iter().copied());
            }
            let set_name = format!("BC_SET_{idx}");
            let bc_name = format!("BC_{idx}_{}", sanitize_fc_name("C", name));
            let bc_name = &bc_name[..bc_name.len().min(64)];
            model.add_set(&set_name, Set { nodes: nodes.into_iter().collect(), ..Set::default() })?;
            model.add_boundary_condition(
                bc_name,
                BoundaryCondition::Displacement { target: Target::Set(set_name), values },
            )?;
            model.set_boundary_condition_active("Static", bc_name, true)?;
        }

        // Apply loads.
        for (idx, load) in job.loads.iter().enumerate() {
            match load {
                WireLoad::ForceOnFaces { name, face_names, force_n } => {
                    let mut efaces = Vec::new();
                    let mut total_area = 0.0;
                    for fname in face_names {
                        let fid = check_face(name, fname, &mut warnings)?;
                        let ef = face_elem_faces.get(&fid).ok_or_else(|| {
                            WorkerError::EmptyBoundaryFace { face: fname.clone() }
                        })?;
                        efaces.extend_from_slice(ef);
                        total_area += face_areas.get(&fid).copied().unwrap_or(0.0);
                    }
                    if total_area <= 0.0 {
                        return Err(WorkerError::Parity(format!(
                            "load '{name}' has zero face area"
                        )));
                    }
                    let traction = [
                        force_n[0] / total_area,
                        force_n[1] / total_area,
                        force_n[2] / total_area,
                    ];
                    let set_name = format!("LOAD_SET_{idx}");
                    let load_name = format!("LD_{idx}_{}", sanitize_fc_name("L", name));
                    let load_name = &load_name[..load_name.len().min(64)];
                    model.add_set(&set_name, Set { faces: efaces, ..Set::default() })?;
                    model.add_load(load_name, Load::Traction { set: set_name, vector: traction })?;
                    model.set_load_active("Static", load_name, true)?;
                }
                WireLoad::Pressure { name, face_names, pressure_pa } => {
                    let mut efaces = Vec::new();
                    for fname in face_names {
                        let fid = check_face(name, fname, &mut warnings)?;
                        let ef = face_elem_faces.get(&fid).ok_or_else(|| {
                            WorkerError::EmptyBoundaryFace { face: fname.clone() }
                        })?;
                        efaces.extend_from_slice(ef);
                    }
                    let set_name = format!("LOAD_SET_{idx}");
                    let load_name = format!("LD_{idx}_{}", sanitize_fc_name("L", name));
                    let load_name = &load_name[..load_name.len().min(64)];
                    model.add_set(&set_name, Set { faces: efaces, ..Set::default() })?;
                    model.add_load(
                        load_name,
                        Load::Pressure { set: set_name, magnitude: *pressure_pa },
                    )?;
                    model.set_load_active("Static", load_name, true)?;
                }
                WireLoad::Gravity { name, acceleration_m_s2 } => {
                    let load_name = format!("LD_{idx}_{}", sanitize_fc_name("L", name));
                    let load_name = &load_name[..load_name.len().min(64)];
                    model.add_load(
                        load_name,
                        Load::Gravity { acceleration: *acceleration_m_s2, set: None },
                    )?;
                    model.set_load_active("Static", load_name, true)?;
                }
            }
        }

        // 3. Solve static step (respecting thread cap).
        let solve_start = Instant::now();
        let mut limits = Limits::default();
        if let Some(max_dofs) = job.limits.max_dofs {
            limits.max_dofs = max_dofs;
        }
        let threads = job.limits.max_threads.unwrap_or_else(default_worker_threads);
        let res = fieldcraft_parallel::with_threads(threads, || {
            solve_static(&model, Some("Static"), &limits)
        })?;
        let solve_elapsed_ms = solve_start.elapsed().as_millis() as u64;

        warnings.extend(res.warnings.iter().cloned());

        let max_displacement_m = res
            .displacement
            .iter()
            .map(|u| vec3_norm(*u))
            .fold(0.0_f64, f64::max);
        let max_von_mises_pa = res.von_mises.iter().copied().fold(0.0_f64, f64::max);
        let min_safety_factor = job.material.yield_pa.and_then(|sy| {
            if max_von_mises_pa > 0.0 {
                Some(sy / max_von_mises_pa)
            } else {
                None
            }
        });

        let applied = res.applied_total;
        let reaction = res.reaction_total;
        let imbalance = [
            applied[0] + reaction[0],
            applied[1] + reaction[1],
            applied[2] + reaction[2],
        ];
        let applied_norm = vec3_norm(applied);
        let equilibrium_error_rel = if applied_norm > 1e-12 {
            vec3_norm(imbalance) / applied_norm
        } else {
            vec3_norm(imbalance)
        };

        // Approximate external work U = 0.5 * sum(F_ext . u) using reaction + applied work check:
        // For uniform end load / pressure, compute strain energy from nodal stress/displacement or
        // directly from element integration points. Here compute 0.5 * sum(sigma : eps * dV) via
        // nodal reaction/work isn't available without f_ext vector, so compute from elastic tensor.
        let strain_energy_j = compute_strain_energy(
            &qmesh.points,
            &qmesh.elements,
            qmesh.kind,
            &res.elements,
            job.material.young_pa,
            job.material.poisson,
        );

        let surface_field = extract_surface_field(&qmesh, &res);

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
            surface_field_file: Some("surface_field.bin".into()),
        };

        Ok((summary, surface_field))
    }
}

/// Extract a compact exterior boundary surface mesh with nodal displacement and von Mises stress.
/// Quadratic Tet10 boundary faces (6 nodes: `[c0, c1, c2, m01, m12, m20]`) are subdivided 1 -> 4
/// into outward-oriented linear triangles so curved boundaries and quadratic fields render smoothly.
fn extract_surface_field(
    qmesh: &fieldcraft_mesh::tet::QualityMesh,
    res: &fieldcraft_solver::StaticResult,
) -> WireSurfaceField {
    // Map 1-based solver node label -> index into `res.displacement` / `res.von_mises`.
    let mut solver_idx_of: BTreeMap<u32, usize> = BTreeMap::new();
    for (i, &label) in res.nodes.iter().enumerate() {
        solver_idx_of.insert(label, i);
    }

    let mut mesh_to_surf: BTreeMap<u32, u32> = BTreeMap::new();
    let mut positions_m: Vec<[f32; 3]> = Vec::new();
    let mut displacements_m: Vec<[f32; 3]> = Vec::new();
    let mut von_mises_pa: Vec<f32> = Vec::new();
    let mut min_vm = f32::INFINITY;
    let mut max_vm = 0.0_f32;
    let mut max_disp = 0.0_f32;

    let mut intern_node = |mesh_node_0: u32| -> u32 {
        if let Some(&sidx) = mesh_to_surf.get(&mesh_node_0) {
            return sidx;
        }
        let sidx = positions_m.len() as u32;
        mesh_to_surf.insert(mesh_node_0, sidx);
        let p = qmesh.points[mesh_node_0 as usize];
        positions_m.push([p[0] as f32, p[1] as f32, p[2] as f32]);
        let label = mesh_node_0 + 1;
        if let Some(&ri) = solver_idx_of.get(&label) {
            let u = res.displacement[ri];
            let uf = [u[0] as f32, u[1] as f32, u[2] as f32];
            let vm = res.von_mises[ri] as f32;
            let mag = (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt() as f32;
            if vm.is_finite() {
                min_vm = min_vm.min(vm);
                max_vm = max_vm.max(vm);
            }
            if mag.is_finite() {
                max_disp = max_disp.max(mag);
            }
            displacements_m.push(uf);
            von_mises_pa.push(vm);
        } else {
            displacements_m.push([0.0, 0.0, 0.0]);
            von_mises_pa.push(0.0);
        }
        sidx
    };

    let kind_faces = qmesh.kind.faces();
    let mut tri_indices: Vec<[u32; 3]> = Vec::new();
    let mut tri_face: Vec<u32> = Vec::new();

    for b in &qmesh.boundary {
        let Some(ef_num) = b.element_face() else {
            continue;
        };
        let conn = &qmesh.elements[b.tet as usize];
        let slots = kind_faces[(ef_num - 1) as usize];
        if slots.len() == 6 {
            let c0 = intern_node(conn[slots[0]]);
            let c1 = intern_node(conn[slots[1]]);
            let c2 = intern_node(conn[slots[2]]);
            let m01 = intern_node(conn[slots[3]]);
            let m12 = intern_node(conn[slots[4]]);
            let m20 = intern_node(conn[slots[5]]);
            tri_indices.push([c0, m01, m20]);
            tri_indices.push([m01, c1, m12]);
            tri_indices.push([m20, m12, c2]);
            tri_indices.push([m01, m12, m20]);
            tri_face.extend([b.face, b.face, b.face, b.face]);
        } else if slots.len() >= 3 {
            let c0 = intern_node(conn[slots[0]]);
            let c1 = intern_node(conn[slots[1]]);
            let c2 = intern_node(conn[slots[2]]);
            tri_indices.push([c0, c1, c2]);
            tri_face.push(b.face);
        }
    }

    if !min_vm.is_finite() {
        min_vm = 0.0;
    }

    WireSurfaceField {
        positions_m,
        displacements_m,
        von_mises_pa,
        tri_indices,
        tri_face,
        min_von_mises_pa: min_vm,
        max_von_mises_pa: max_vm,
        max_displacement_m: max_disp,
    }
}

/// Computes elastic strain energy U = 0.5 * integral(sigma : eps dV) using element corner volume
/// and mean Gauss-point energy density (exact for constant-strain states, accurate for fine meshes).
fn compute_strain_energy(
    points: &[[f64; 3]],
    elements: &[Vec<u32>],
    _kind: ElementKind,
    elem_stresses: &[fieldcraft_solver::ElementStress],
    young: f64,
    poisson: f64,
) -> f64 {
    let mut total = 0.0;
    for (conn, es) in elements.iter().zip(elem_stresses.iter()) {
        let p0 = points[conn[0] as usize];
        let p1 = points[conn[1] as usize];
        let p2 = points[conn[2] as usize];
        let p3 = points[conn[3] as usize];
        let a = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let b = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
        let c = [p3[0] - p0[0], p3[1] - p0[1], p3[2] - p0[2]];
        let det = a[0] * (b[1] * c[2] - b[2] * c[1])
            - a[1] * (b[0] * c[2] - b[2] * c[0])
            + a[2] * (b[0] * c[1] - b[1] * c[0]);
        let vol = det.abs() / 6.0;
        if es.points.is_empty() {
            continue;
        }
        let mut avg_density = 0.0;
        for pt in &es.points {
            let s = pt.stress;
            // Isotropic complementary strain energy density:
            // u = (1/(2E)) * (sxx^2 + syy^2 + szz^2 - 2*nu*(sxx*syy + syy*szz + szz*sxx) + 2*(1+nu)*(sxy^2 + sxz^2 + syz^2))
            let density = (s[0] * s[0] + s[1] * s[1] + s[2] * s[2]
                - 2.0 * poisson * (s[0] * s[1] + s[1] * s[2] + s[2] * s[0])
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
    let verts_mm = [
        [0.0, 0.0, 0.0],
        [lx, 0.0, 0.0],
        [lx, ly, 0.0],
        [0.0, ly, 0.0],
        [0.0, 0.0, lz],
        [lx, 0.0, lz],
        [lx, ly, lz],
        [0.0, ly, lz],
    ];
    let positions_m: Vec<[f64; 3]> = verts_mm.into_iter().map(mm_to_m).collect();
    // Outward-facing triangles for the 6 faces:
    // 0: X- (x=0), 1: X+ (x=lx), 2: Y- (y=0), 3: Y+ (y=ly), 4: Z- (z=0), 5: Z+ (z=lz)
    let triangles = vec![
        [0, 4, 7], [0, 7, 3], // X-
        [1, 2, 6], [1, 6, 5], // X+
        [0, 1, 5], [0, 5, 4], // Y-
        [3, 7, 6], [3, 6, 2], // Y+
        [0, 3, 2], [0, 2, 1], // Z-
        [4, 5, 6], [4, 6, 7], // Z+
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
    WireGeometry {
        positions_m,
        triangles,
        tri_face,
        faces,
        cad_volume_m3: Some(mm3_to_m3(lx * ly * lz)),
        weld_distance_m: 1e-9,
    }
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
            analytic: Some(WireAnalyticSurface::Cylinder {
                origin_m: [0.0, 0.0, 0.0],
                axis: [0.0, 0.0, 1.0],
                radius_m: ri_m,
            }),
        },
        WireFace {
            persistent_name: "OUTER_CYL".into(),
            inferred: false,
            cad_area_m2: Some(0.5 * std::f64::consts::PI * ro_m * h_m),
            analytic: Some(WireAnalyticSurface::Cylinder {
                origin_m: [0.0, 0.0, 0.0],
                axis: [0.0, 0.0, 1.0],
                radius_m: ro_m,
            }),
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

    WireGeometry {
        positions_m,
        triangles,
        tri_face,
        faces,
        cad_volume_m3: Some(cad_vol),
        weld_distance_m: 1e-9,
    }
}

fn run_self_tests() -> Result<(), Box<dyn std::error::Error>> {
    let backend = FieldCraftBackend;

    // --- Gate 1A: 100x10x10 mm Axial Bar ---
    let bar_100 = WireJob {
        protocol_version: PROTOCOL_VERSION,
        job_id: "phase0-axial-bar-100".into(),
        study_id: "axial-bar".into(),
        geometry: build_box_geometry_mm(100.0, 10.0, 10.0),
        material: WireMaterial {
            name: "Steel-NoPoisson".into(),
            young_pa: 200e9,
            poisson: 0.0,
            density_kg_m3: Some(7850.0),
            yield_pa: Some(250e6),
        },
        mesh: WireMeshSettings { target_size_m: Some(0.006), quadratic: true, max_tets: 100_000 },
        constraints: vec![WireConstraint::Fixed {
            name: "Clamp".into(),
            face_names: vec!["X_MIN".into()],
        }],
        loads: vec![WireLoad::ForceOnFaces {
            name: "Pull".into(),
            face_names: vec!["X_MAX".into()],
            force_n: [1000.0, 0.0, 0.0],
        }],
        limits: WireLimits::default(),
    };
    let (r100, sf100) = backend.run_static(&bar_100)?;
    let sf_bytes = sf100.to_bytes().map_err(|e| format!("surface field encode: {e}"))?;
    let sf_decoded = WireSurfaceField::from_bytes(&sf_bytes).map_err(|e| format!("surface field decode: {e}"))?;
    assert_eq!(sf100, sf_decoded, "surface field binary roundtrip mismatch");
    assert!(!sf100.tri_indices.is_empty(), "empty surface field");
    println!("=== Gate 1A: Axial Bar 100x10x10 mm ===");
    println!(
        "  nodes={} elems={} dofs={} surf_verts={} surf_tris={} ({:.1} KiB) u_max={:.6} mm (expected 0.005000 mm) vm_max={:.4} MPa (expected 10.0000 MPa) R_x={:.3} N (expected -1000.000 N) U={:.6} J (expected 0.002500 J) eq_err={:.2e}",
        r100.node_count,
        r100.element_count,
        r100.dof_count,
        sf100.positions_m.len(),
        sf100.tri_indices.len(),
        sf_bytes.len() as f64 / 1024.0,
        r100.max_displacement_m * 1e3,
        r100.max_von_mises_pa * 1e-6,
        r100.reaction_force_n[0],
        r100.strain_energy_j,
        r100.equilibrium_error_rel
    );
    assert!((r100.max_displacement_m - 5e-6).abs() / 5e-6 < 1e-4, "axial bar u mismatch");
    assert!((r100.max_von_mises_pa - 10e6).abs() / 10e6 < 1e-4, "axial bar sigma mismatch");
    assert!((r100.reaction_force_n[0] + 1000.0).abs() < 1e-4, "axial bar reaction mismatch");
    assert!((r100.strain_energy_j - 0.0025).abs() / 0.0025 < 1e-3, "axial bar energy mismatch");
    assert!(r100.equilibrium_error_rel < 1e-9, "axial bar equilibrium mismatch");

    // --- Gate 1B: Doubled Length (200x10x10 mm) ---
    let mut bar_200 = bar_100.clone();
    bar_200.job_id = "phase0-axial-bar-200".into();
    bar_200.geometry = build_box_geometry_mm(200.0, 10.0, 10.0);
    let (r200, _) = backend.run_static(&bar_200)?;
    println!("=== Gate 1B: Axial Bar 200x10x10 mm (Length Doubled) ===");
    println!(
        "  u_max={:.6} mm (expected 0.010000 mm) vm_max={:.4} MPa (expected 10.0000 MPa) R_x={:.3} N",
        r200.max_displacement_m * 1e3,
        r200.max_von_mises_pa * 1e-6,
        r200.reaction_force_n[0]
    );
    assert!((r200.max_displacement_m - 10e-6).abs() / 10e-6 < 1e-4, "doubled bar u mismatch");
    assert!((r200.max_von_mises_pa - 10e6).abs() / 10e6 < 1e-4, "doubled bar sigma mismatch");

    // --- Gate 1C: Gravity Self-Weight Unit Consistency ---
    let mut bar_grav = bar_100;
    bar_grav.job_id = "phase0-gravity-unit-check".into();
    bar_grav.loads = vec![WireLoad::Gravity {
        name: "Gravity".into(),
        acceleration_m_s2: [0.0, 0.0, -9.80665],
    }];
    let (rg, _) = backend.run_static(&bar_grav)?;
    let expected_weight = 7850.0 * (0.1 * 0.01 * 0.01) * 9.80665;
    println!("=== Gate 1C: Gravity Unit Consistency ===");
    println!(
        "  R_z={:.6} N (expected {:.6} N) eq_err={:.2e}",
        rg.reaction_force_n[2], expected_weight, rg.equilibrium_error_rel
    );
    assert!((rg.reaction_force_n[2] - expected_weight).abs() / expected_weight < 1e-5, "gravity reaction mismatch");

    // --- Gate 2: Curved Thick-Walled Quarter Cylinder (Lamé Pressure + AnalyticSurface::Cylinder) ---
    let cyl = WireJob {
        protocol_version: PROTOCOL_VERSION,
        job_id: "phase0-lame-quarter-cylinder".into(),
        study_id: "lame-cylinder".into(),
        geometry: build_quarter_cylinder_mm(20.0, 40.0, 20.0, 12),
        material: WireMaterial {
            name: "Steel".into(),
            young_pa: 200e9,
            poisson: 0.3,
            density_kg_m3: Some(7850.0),
            yield_pa: Some(250e6),
        },
        mesh: WireMeshSettings { target_size_m: Some(0.006), quadratic: true, max_tets: 100_000 },
        constraints: vec![
            WireConstraint::Displacement {
                name: "SymX".into(),
                face_names: vec!["X_MIN".into()],
                values_m: [Some(0.0), None, None],
            },
            WireConstraint::Displacement {
                name: "SymY".into(),
                face_names: vec!["Y_MIN".into()],
                values_m: [None, Some(0.0), None],
            },
            WireConstraint::Displacement {
                name: "PlaneStrainZ0".into(),
                face_names: vec!["Z_MIN".into()],
                values_m: [None, None, Some(0.0)],
            },
            WireConstraint::Displacement {
                name: "PlaneStrainZ1".into(),
                face_names: vec!["Z_MAX".into()],
                values_m: [None, None, Some(0.0)],
            },
        ],
        loads: vec![WireLoad::Pressure {
            name: "InternalPressure".into(),
            face_names: vec!["INNER_CYL".into()],
            pressure_pa: 10e6,
        }],
        limits: WireLimits::default(),
    };
    let (rc, sfc) = backend.run_static(&cyl)?;
    assert!(!sfc.tri_indices.is_empty(), "curved cylinder surface field empty");
    // Plane-strain Lamé inner radial displacement:
    // u_r(ri) = ((1+nu)*p*ri / (E*(ro^2 - ri^2))) * ((1-2*nu)*ri^2 + ro^2)
    let (ri, ro, p, e, nu) = (0.02_f64, 0.04_f64, 10e6_f64, 200e9_f64, 0.3_f64);
    let expected_ur = ((1.0 + nu) * p * ri / (e * (ro * ro - ri * ri))) * ((1.0 - 2.0 * nu) * ri * ri + ro * ro);
    let ur_err = ((rc.max_displacement_m - expected_ur) / expected_ur).abs();
    println!("=== Gate 2: Curved Quarter Cylinder (Lamé Plane Strain, Tet10) ===");
    println!(
        "  nodes={} elems={} min_sj={:.3} straightened={} unsnapped={} vol_err={:.3}% u_r_max={:.6} mm (Lamé {:.6} mm, err={:.3}%) eq_err={:.2e}",
        rc.node_count,
        rc.element_count,
        rc.min_scaled_jacobian,
        rc.straightened_edges,
        rc.unsnapped_vertices,
        rc.cad_volume_error_rel.unwrap_or(0.0) * 100.0,
        rc.max_displacement_m * 1e3,
        expected_ur * 1e3,
        ur_err * 100.0,
        rc.equilibrium_error_rel
    );
    assert!(rc.min_scaled_jacobian > 0.0, "invalid curved tet10 Jacobian");
    assert!(rc.cad_volume_error_rel.unwrap_or(1.0) < 0.02, "curved cylinder volume error > 2%");
    assert!(ur_err < 0.01, "Lamé inner radial displacement error > 1%");
    assert!(rc.equilibrium_error_rel < 1e-6, "cylinder equilibrium error too high");

    println!("\nALL PHASE 0 WORKER SELF-TESTS PASSED.");
    Ok(())
}

/// Default thread cap: on Apple Silicon use non-Efficiency cores (P-cores / Super cores),
/// leaving headroom when >4 cores are available so the parent CAD UI remains responsive.
fn default_worker_threads() -> usize {
    #[cfg(target_os = "macos")]
    {
        let sysctl = |key: &str| -> Option<String> {
            let out = std::process::Command::new("sysctl").args(["-n", key]).output().ok()?;
            out.status.success().then(|| String::from_utf8_lossy(&out.stdout).trim().to_owned())
        };
        let mut p_cores = 0usize;
        for level in 0..=2 {
            let name = sysctl(&format!("hw.perflevel{level}.name"));
            let count = sysctl(&format!("hw.perflevel{level}.physicalcpu"))
                .and_then(|s| s.parse::<usize>().ok());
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

fn spawn_stdin_eof_watchdog() {
    std::thread::spawn(|| {
        use std::io::Read;
        let mut stdin = std::io::stdin().lock();
        let mut buf = [0u8; 64];
        loop {
            match stdin.read(&mut buf) {
                Ok(0) => {
                    eprintln!("fea-worker: parent stdin closed (EOF); exiting");
                    std::process::exit(130);
                }
                Ok(_) => continue,
                Err(_) => {
                    eprintln!("fea-worker: parent stdin read error; exiting");
                    std::process::exit(130);
                }
            }
        }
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
                        conn.push(node_id(
                            bx + (ca[0] + cb[0]) / 2,
                            by + (ca[1] + cb[1]) / 2,
                            bz + (ca[2] + cb[2]) / 2,
                        ));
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
        Material {
            elastic: Some(Elastic::Isotropic { young: 210e9, poisson: 0.3 }),
            density: Some(7850.0),
            ..Material::default()
        },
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
        BoundaryCondition::Displacement {
            target: Target::Set("BASE".into()),
            values: [Some(0.0), Some(0.0), Some(0.0), None, None, None],
        },
    )?;
    model.set_boundary_condition_active("Static", "FixBase", true)?;
    model.add_load(
        "PushTop",
        Load::Force {
            target: Target::Set("TOP".into()),
            vector: [1000.0, 0.0, 0.0],
            distribution: fieldcraft_model::Distribution::Total,
        },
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

    let mut limits = Limits::default();
    limits.max_dofs = usize::MAX;
    limits.max_factor_entries = usize::MAX;

    let solve_start = Instant::now();
    let res = fieldcraft_parallel::with_threads(threads, || {
        solve_static(&model, Some("Static"), &limits)
    })?;
    let solve_s = solve_start.elapsed().as_secs_f64();

    let eq_err = vec3_norm([
        res.applied_total[0] + res.reaction_total[0],
        res.applied_total[1] + res.reaction_total[1],
        res.applied_total[2] + res.reaction_total[2],
    ]) / vec3_norm(res.applied_total).max(1e-12);
    let factor_mb = (res.stats.factor_entries as f64 * 8.0) / (1024.0 * 1024.0);
    println!(
        "  dofs={} equations={} factor_entries={} ({factor_mb:.1} MiB L) solve_total={solve_s:.3}s eq_err={eq_err:.2e} R_x={:.4} N",
        res.stats.dofs,
        res.stats.equations,
        res.stats.factor_entries,
        res.reaction_total[0]
    );
    assert!(eq_err < 1e-8, "benchmark equilibrium failed: {eq_err:e}");
    Ok(())
}

fn run_job_folder(
    dir: &Path,
    max_threads_override: Option<usize>,
    watch_stdin: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    if watch_stdin {
        spawn_stdin_eof_watchdog();
    }
    let req_bytes = std::fs::read(dir.join("request.json"))?;
    let mut job: WireJob = serde_json::from_slice(&req_bytes)?;
    if let Some(t) = max_threads_override {
        job.limits.max_threads = Some(t);
    }
    let backend = FieldCraftBackend;
    let (summary, surface_field) = backend.run_static(&job)?;
    let results_dir = dir.join("results");
    std::fs::create_dir_all(&results_dir)?;

    let sf_bytes = surface_field.to_bytes().map_err(|e| format!("surface_field encode: {e}"))?;
    let sf_tmp = results_dir.join("surface_field.bin.tmp");
    let sf_dst = results_dir.join("surface_field.bin");
    std::fs::write(&sf_tmp, sf_bytes)?;
    std::fs::rename(&sf_tmp, &sf_dst)?;

    let tmp = results_dir.join("summary.json.tmp");
    let dst = results_dir.join("summary.json");
    std::fs::write(&tmp, serde_json::to_vec_pretty(&summary)?)?;
    std::fs::rename(&tmp, &dst)?;
    println!("{}", serde_json::to_string_pretty(&summary)?);
    Ok(())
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
        Some("run") => {
            let dir = args.get(2).ok_or("usage: fea-worker run <job_dir> [--max-threads N] [--watch-stdin]")?;
            let max_threads = parse_flag_usize(&args[3..], "--max-threads")?;
            let watch_stdin = args[3..].iter().any(|a| a == "--watch-stdin");
            run_job_folder(Path::new(dir), max_threads, watch_stdin)
        }
        Some("bench") => {
            let n_cells = parse_flag_usize(&args[2..], "--cells")?.unwrap_or(23);
            let max_threads = parse_flag_usize(&args[2..], "--max-threads")?;
            if args[2..].iter().any(|a| a == "--watch-stdin") {
                spawn_stdin_eof_watchdog();
            }
            run_benchmark(n_cells, max_threads)
        }
        _ => {
            eprintln!("usage:\n  fea-worker self-test\n  fea-worker run <job_dir> [--max-threads N] [--watch-stdin]\n  fea-worker bench [--cells N] [--max-threads N]");
            std::process::exit(2);
        }
    }
}
