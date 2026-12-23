//! Phase 3C tied multi-body assemblies: analytical oracles (self-test Gate 8).
//!
//! Each body of an assembly is meshed on its own (its own material, mesh size and node and
//! element numbers), and bodies are joined only by bonded mortar ties (FieldCraft `Tie`). The
//! oracles check that a tie carries load as a perfect bond, that a split part behaves as the
//! whole, and that stresses are never averaged across a material interface.
//!
//! - **Two-material bar in series** (steel 4 mm mesh tied to aluminium 5 mm mesh, `ν = 0`): end
//!   displacement `δ = F L₁ / (E₁ A) + F L₂ / (E₂ A)` and the uniform stress `F / A` in each body
//!   (S. P. Timoshenko, J. M. Gere, *Mechanics of Materials*, §2.4, statically determinate bars).
//!   Both fields are linear across the tied plane, so the mortar tie reproduces them exactly.
//! - **Tied vs solid cantilever**: a `100 × 10 × 10 mm` steel cantilever split at `x = 50 mm`
//!   into two bodies with non-matching meshes deflects as the one-piece part does.
//! - **Bimetallic strip, no averaging** (steel tied along its length to aluminium, `ν = 0`, each
//!   end pulled by `E A ε` so both strain alike): each body carries `E ε` (`20 MPa` and `7 MPa`),
//!   ratio `E₁ / E₂ = 2.857`, and the nodal stress on either side of the interface keeps its own
//!   body's value. (End forces, not a prescribed end displacement: FieldCraft's own tie, which
//!   every study but a linear static one uses, refuses a nonzero prescribed value on nodes of its
//!   secondary face, since its row there also weighs main nodes off that boundary.)
//! - **Floating body**: an untied, unsupported second body fails the support check before
//!   meshing, naming the body.

use fx_sim_wire::{WireBody, WireConstraint, WireErrorCode, WireFaceRef, WireGeometry, WireJob, WireLoad, WireMaterial, WireTie, mm_to_m};

use crate::oracles::{self, Check, OracleResult, displacements, face_vertices, mean, node_field};
use crate::{FieldCraftBackend, SimBackend, build_box_geometry_mm, steel, steel_no_poisson, translate_geometry};

/// Axial force (N) of the two-material bar.
pub const BAR_FORCE_N: f64 = 1000.0;
/// Axial strain of the bimetallic strip.
pub const STRIP_STRAIN: f64 = 1e-4;

/// Aluminium with `ν = 0` (uniaxial oracles stay exact with clamped ends).
pub fn aluminium_no_poisson() -> WireMaterial {
    WireMaterial {
        name: "Aluminium-NoPoisson".into(),
        young_pa: 70e9,
        poisson: 0.0,
        density_kg_m3: Some(2700.0),
        yield_pa: Some(95e6),
        conductivity_w_m_k: None,
        thermal_expansion_1_k: None,
        reference_temp_c: None,
        hardening_modulus_pa: None,
        specific_heat_j_kg_k: None,
    }
}

/// A geometry with nothing in it: a multi-body job carries its geometry in `bodies`.
fn no_geometry() -> WireGeometry {
    WireGeometry {
        positions_m: Vec::new(),
        triangles: Vec::new(),
        tri_face: Vec::new(),
        faces: Vec::new(),
        cad_volume_m3: None,
        weld_distance_m: 1e-9,
    }
}

/// A box body `[0, lx] × [0, ly] × [0, lz]` mm moved by `offset_mm`, with an optional own mesh size.
pub fn box_body(id: &str, size_mm: [f64; 3], offset_mm: [f64; 3], material: WireMaterial, mesh_m: Option<f64>) -> WireBody {
    WireBody {
        id: id.into(),
        geometry: translate_geometry(build_box_geometry_mm(size_mm[0], size_mm[1], size_mm[2]), mm_to_m(offset_mm)),
        material,
        mesh: mesh_m.map(oracles::mesh),
        shell: None,
    }
}

pub fn face(body: u32, name: &str) -> WireFaceRef {
    WireFaceRef { body, face: name.into() }
}

pub fn tie(name: &str, main: WireFaceRef, secondary: WireFaceRef) -> WireTie {
    WireTie { name: name.into(), main: vec![main], secondary: vec![secondary], position_tolerance_m: None }
}

pub fn fixed_refs(name: &str, refs: Vec<WireFaceRef>) -> WireConstraint {
    WireConstraint::Fixed { name: name.into(), face_refs: refs, face_names: Vec::new() }
}

pub fn force_refs(name: &str, refs: Vec<WireFaceRef>, force_n: [f64; 3]) -> WireLoad {
    WireLoad::ForceOnFaces { name: name.into(), face_refs: refs, face_names: Vec::new(), force_n }
}

/// A multi-body static job (job-level mesh `mesh_m`, steel as the job material).
pub fn assembly_job(
    id: &str,
    bodies: Vec<WireBody>,
    ties: Vec<WireTie>,
    mesh_m: f64,
    constraints: Vec<WireConstraint>,
    loads: Vec<WireLoad>,
) -> WireJob {
    let mut job = oracles::job(id, no_geometry(), oracles::mesh(mesh_m), constraints, loads);
    job.bodies = bodies;
    job.ties = ties;
    job
}

// ---------------------------------------------------------------- two-material bar

/// Steel `[0, 50]` mm (4 mm mesh) tied at `x = 50 mm` to aluminium `[50, 100]` mm (5 mm mesh),
/// both `10 × 10 mm`, clamped at the steel end and pulled `1000 N` at the aluminium end.
pub fn composite_bar_job() -> WireJob {
    assembly_job(
        "oracle-tied-composite-bar",
        vec![
            box_body("Steel", [50.0, 10.0, 10.0], [0.0; 3], steel_no_poisson(), Some(0.004)),
            box_body("Aluminium", [50.0, 10.0, 10.0], [50.0, 0.0, 0.0], aluminium_no_poisson(), Some(0.005)),
        ],
        // The finer steel mesh is the secondary side.
        vec![tie("Interface", face(1, "X_MIN"), face(0, "X_MAX"))],
        0.005,
        vec![fixed_refs("Clamp", vec![face(0, "X_MIN")])],
        vec![force_refs("Pull", vec![face(1, "X_MAX")], [BAR_FORCE_N, 0.0, 0.0])],
    )
}

/// `δ = F L₁ / (E₁ A) + F L₂ / (E₂ A)` of the two-material bar (m).
pub fn composite_bar_delta() -> f64 {
    let (l, a) = (0.05, 1e-4);
    BAR_FORCE_N * l / (steel_no_poisson().young_pa * a) + BAR_FORCE_N * l / (aluminium_no_poisson().young_pa * a)
}

pub fn composite_bar_oracle() -> OracleResult<Vec<Check>> {
    let job = composite_bar_job();
    let (summary, field) = oracles::solve(&job)?;
    let u = displacements(&field)?;
    let ux = |name: &str| -> OracleResult<f64> { Ok(mean(face_vertices(&field, name)?.into_iter().map(|v| u[v][0]))) };
    let sigma = BAR_FORCE_N / 1e-4;
    let body = |k: usize| summary.body_summaries.get(k).ok_or_else(|| format!("no summary of body {k}"));
    let (steel_b, alu_b) = (body(0)?, body(1)?);
    let nodes: usize = summary.body_summaries.iter().map(|b| b.node_count).sum();
    let elems: usize = summary.body_summaries.iter().map(|b| b.element_count).sum();
    Ok(vec![
        Check::new("composite bar end δ (m), F L₁/(E₁A) + F L₂/(E₂A)", ux("Aluminium::X_MAX")?, composite_bar_delta(), 0.005),
        Check::new("composite bar interface u_x (m), F L₁/(E₁A)", ux("Steel::X_MAX")?, 2.5e-6, 0.005),
        Check::new("composite bar steel body max σ_vm (Pa), F/A", steel_b.max_von_mises_pa, sigma, 0.01),
        Check::new("composite bar aluminium body max σ_vm (Pa), F/A", alu_b.max_von_mises_pa, sigma, 0.01),
        Check::new("composite bar reaction R_x (N)", summary.reaction_force_n[0], -BAR_FORCE_N, 1e-8),
        Check::at_most("composite bar equilibrium error", summary.equilibrium_error_rel, 1e-8),
        Check::new("composite bar body node counts sum to the mesh", nodes as f64, summary.node_count as f64, 0.0),
        Check::new("composite bar body element counts sum to the mesh", elems as f64, summary.element_count as f64, 0.0),
    ])
}

// ---------------------------------------------------------------- tied vs solid cantilever

/// The Phase 2C oracle cantilever (`100 × 10 × 10 mm` steel, 4 mm, `−100 N` tip load) split at
/// `x = 50 mm`: the root keeps the 4 mm mesh, the tip half is meshed at 5 mm, and the two are tied.
pub fn tied_cantilever_job() -> WireJob {
    assembly_job(
        "oracle-tied-cantilever",
        vec![
            box_body("Root", [50.0, 10.0, 10.0], [0.0; 3], steel(), None),
            box_body("Tip", [50.0, 10.0, 10.0], [50.0, 0.0, 0.0], steel(), Some(0.005)),
        ],
        vec![tie("Split", face(1, "X_MIN"), face(0, "X_MAX"))],
        0.004,
        vec![fixed_refs("Clamp", vec![face(0, "X_MIN")])],
        vec![force_refs("Tip", vec![face(1, "X_MAX")], [0.0, 0.0, oracles::CANTILEVER_FORCE_N])],
    )
}

fn tip_uz(field: &fx_sim_wire::WireSurfaceField, name: &str) -> OracleResult<f64> {
    let u = displacements(field)?;
    Ok(mean(face_vertices(field, name)?.into_iter().map(|v| u[v][2])))
}

pub fn tied_vs_solid_oracle() -> OracleResult<Vec<Check>> {
    let (_, solid) = oracles::solve(&oracles::cantilever_job())?;
    let (tied_summary, tied) = oracles::solve(&tied_cantilever_job())?;
    Ok(vec![
        Check::new("tied cantilever tip u_z (m) vs one-piece part", tip_uz(&tied, "Tip::X_MAX")?, tip_uz(&solid, "X_MAX")?, 0.01),
        Check::new("tied cantilever reaction R_z (N)", tied_summary.reaction_force_n[2], -oracles::CANTILEVER_FORCE_N, 1e-8),
        Check::at_most("tied cantilever equilibrium error", tied_summary.equilibrium_error_rel, 1e-8),
    ])
}

// ---------------------------------------------------------------- bimetallic strip

/// Steel `y ∈ [0, 10]` mm (4 mm mesh) tied along `y = 10 mm` to aluminium `y ∈ [10, 20]` mm
/// (5 mm mesh), both `50 × 10 mm` long and deep, clamped at `x = 0` and each pulled at
/// `x = 50 mm` by `E A ε` (`2000 N` and `700 N`), so both strain [`STRIP_STRAIN`].
pub fn bimetallic_job() -> WireJob {
    let pull = |m: &WireMaterial| m.young_pa * 1e-4 * STRIP_STRAIN;
    assembly_job(
        "oracle-tied-bimetallic",
        vec![
            box_body("Steel", [50.0, 10.0, 10.0], [0.0; 3], steel_no_poisson(), Some(0.004)),
            box_body("Aluminium", [50.0, 10.0, 10.0], [0.0, 10.0, 0.0], aluminium_no_poisson(), Some(0.005)),
        ],
        vec![tie("Bond", face(1, "Y_MIN"), face(0, "Y_MAX"))],
        0.005,
        vec![fixed_refs("Clamp", vec![face(0, "X_MIN"), face(1, "X_MIN")])],
        vec![
            force_refs("Pull steel", vec![face(0, "X_MAX")], [pull(&steel_no_poisson()), 0.0, 0.0]),
            force_refs("Pull aluminium", vec![face(1, "X_MAX")], [pull(&aluminium_no_poisson()), 0.0, 0.0]),
        ],
    )
}

/// Stress ratio of the bimetallic strip: `E_steel / E_aluminium`.
pub fn bimetallic_ratio() -> f64 {
    steel_no_poisson().young_pa / aluminium_no_poisson().young_pa
}

pub fn bimetallic_oracle() -> OracleResult<Vec<Check>> {
    let job = bimetallic_job();
    let (summary, field) = oracles::solve(&job)?;
    let (s_steel, s_alu) = (steel_no_poisson().young_pa * STRIP_STRAIN, aluminium_no_poisson().young_pa * STRIP_STRAIN);
    let body = |k: usize| summary.body_summaries.get(k).ok_or_else(|| format!("no summary of body {k}"));
    let (steel_b, alu_b) = (body(0)?, body(1)?);
    // Nodal (averaged) von Mises on each side of the bonded interface: averaging stays inside a body.
    let vm = node_field(&field, "von_mises_avg")?;
    let side = |name: &str| -> OracleResult<f64> { Ok(mean(face_vertices(&field, name)?.into_iter().map(|v| vm[v]))) };
    let steel_side = side("Steel::Y_MAX")?;
    let alu_side = side("Aluminium::Y_MIN")?;
    Ok(vec![
        Check::new("bimetallic steel body σ_vm (Pa), E₁ ε", steel_b.max_von_mises_pa, s_steel, 0.01),
        Check::new("bimetallic aluminium body σ_vm (Pa), E₂ ε", alu_b.max_von_mises_pa, s_alu, 0.01),
        Check::new("bimetallic stress ratio σ₁/σ₂, E₁/E₂", steel_b.max_von_mises_pa / alu_b.max_von_mises_pa, bimetallic_ratio(), 0.01),
        Check::new("bimetallic interface σ_vm, steel side (Pa)", steel_side, s_steel, 0.01),
        Check::new("bimetallic interface σ_vm, aluminium side (Pa)", alu_side, s_alu, 0.01),
        Check::new("bimetallic interface side ratio (no averaging)", steel_side / alu_side, bimetallic_ratio(), 0.01),
        Check::at_most("bimetallic equilibrium error", summary.equilibrium_error_rel, 1e-8),
    ])
}

// ---------------------------------------------------------------- floating body

/// A clamped steel block and a second block 10 mm away with no tie and no support.
pub fn floating_body_job() -> WireJob {
    assembly_job(
        "oracle-tied-floating-body",
        vec![box_body("Held", [10.0, 10.0, 10.0], [0.0; 3], steel(), None), box_body("Loose", [10.0, 10.0, 10.0], [20.0, 0.0, 0.0], steel(), None)],
        Vec::new(),
        0.004,
        vec![fixed_refs("Clamp", vec![face(0, "X_MIN")])],
        vec![force_refs("Push", vec![face(0, "X_MAX")], [100.0, 0.0, 0.0])],
    )
}

/// The floating body is refused as under-constrained before meshing, naming the loose body.
pub fn floating_body_oracle() -> OracleResult<Vec<Check>> {
    let mut stages = Vec::new();
    let out = FieldCraftBackend.run_static(&floating_body_job(), &mut |stage, _, _| stages.push(stage));
    let Err(e) = out else { return Err("an untied floating body solved".into()) };
    let wire = e.to_wire();
    let refused = wire.code == WireErrorCode::UnderConstrained;
    let names_loose = wire.free_motions.len() == 6 && wire.free_motions.iter().all(|m| m.starts_with("body 'Loose': "));
    let before_meshing = stages == vec![fx_sim_wire::WireStage::Validating];
    let yes = |b: bool| if b { 1.0 } else { 0.0 };
    Ok(vec![
        Check::new("floating body refused as under-constrained (1 = yes)", yes(refused), 1.0, 0.0),
        Check::new("floating body: six free motions of body 'Loose' (1 = yes)", yes(names_loose), 1.0, 0.0),
        Check::new("floating body refused before meshing (1 = yes)", yes(before_meshing), 1.0, 0.0),
    ])
}

/// Every Phase 3C oracle, by name.
pub fn all_tied_oracles() -> Vec<(&'static str, oracles::Oracle)> {
    vec![
        ("Two-material bar in series (steel 4 mm tied to aluminium 5 mm)", composite_bar_oracle),
        ("Tied vs one-piece cantilever (non-matching meshes)", tied_vs_solid_oracle),
        ("Bimetallic strip: no stress averaging across the interface", bimetallic_oracle),
        ("Untied floating body refused before meshing", floating_body_oracle),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::errors::WorkerError;
    use crate::no_progress;
    use fx_sim_wire::{WireAnalysisType, WireError};

    fn with_analysis(mut job: WireJob, analysis: WireAnalysisType) -> WireJob {
        job.analysis = analysis;
        job
    }

    fn assert_all(checks: OracleResult<Vec<Check>>) {
        let checks = checks.expect("oracle solves");
        for c in &checks {
            println!("{}", c.line());
        }
        for c in &checks {
            assert!(c.passes(), "{}", c.line());
        }
    }

    fn refused(job: &WireJob) -> WireError {
        match FieldCraftBackend.run_static(job, &mut no_progress()) {
            Err(e) => e.to_wire(),
            Ok(_) => panic!("{} solved although it is invalid", job.job_id),
        }
    }

    #[test]
    fn two_material_bar_matches_series_springs() {
        assert_all(composite_bar_oracle());
    }

    #[test]
    fn tied_cantilever_matches_the_one_piece_part() {
        assert_all(tied_vs_solid_oracle());
    }

    // Feed the structured mesh to the same tie resolver as prepare_model. Labels in the
    // solver are one-based, while QualityMesh indices start at zero.
    fn resolve_bending_tie(
        model: &fieldcraft_model::Model,
        joint: &[Vec<fieldcraft_model::ElementFace>; 2],
        main: usize,
    ) -> Result<[Vec<fieldcraft_model::ElementFace>; 2], WorkerError> {
        use crate::BoundGroup;
        use fieldcraft_mesh::tet::QualityMesh;

        assert!(model.nodes().keys().copied().eq(1..=model.nodes().len() as u32));
        assert!(model.elements().keys().copied().eq(1..=model.elements().len() as u32));
        let mesh = QualityMesh {
            points: model.nodes().values().map(|node| node.xyz).collect(),
            elements: model.elements().values().map(|cell| cell.nodes.iter().map(|n| n - 1).collect()).collect(),
            kind: fieldcraft_model::ElementKind::Tet10,
            boundary: Vec::new(),
            report: Default::default(),
        };
        let bind = |faces| {
            let mut group = BoundGroup { faces, ..Default::default() };
            for f in &group.faces {
                let cell = &model.elements()[&f.element];
                for &i in cell.kind.faces()[usize::from(f.face) - 1] {
                    group.nodes.insert(cell.nodes[i]);
                }
            }
            group
        };
        let group = |side: usize| bind(joint[side].clone());
        if main == 1 {
            // Rotate the plane normal off all three axes, then translate the pair.
            let mut rotated = mesh.clone();
            for p in &mut rotated.points {
                let [x, y, z] = *p;
                *p = [0.125 + (x + 2.0 * y + 2.0 * z) / 3.0, -0.25 + (2.0 * x + y - 2.0 * z) / 3.0, 0.375 + (-2.0 * x + 2.0 * y - z) / 3.0];
            }
            let nested =
                |fine: BoundGroup| crate::assembly::analyze_mortar_tie(&rotated, &joint[0], &fine.faces, &fine.nodes, None).secondary_refines_main;
            assert!(nested(group(1)));
            assert!(!nested(bind(joint[1][1..].to_vec())));
            let mut duplicate = joint[1].clone();
            duplicate.push(duplicate[0]);
            assert!(!nested(bind(duplicate)));
        }
        // Only the support and tie definitions are needed here. The solver receives
        // consistent end tractions separately below.
        let mut job = tied_cantilever_job();
        job.loads.clear();
        let refs = [face(0, "X_MAX"), face(1, "X_MIN")];
        job.ties[0] = tie("Bond", refs[main].clone(), refs[1 - main].clone());
        let resolve = |blocked: Option<usize>| -> Result<_, WorkerError> {
            let mut ties = [(0, &job.ties[0], group(main), group(1 - main))];
            let nodes = model.nodes().iter().filter_map(|(&id, p)| (p.xyz[0] == 0.0).then_some(id)).collect();
            let mut constraints = vec![(0, &job.constraints[0], BoundGroup { nodes, ..Default::default() })];
            let fixed;
            if let Some(side) = blocked {
                fixed = fixed_refs("Interface support", vec![refs[side].clone()]);
                constraints.push((1, &fixed, group(side)));
            }
            let mut warnings = Vec::new();
            let weights = crate::resolve_ties_and_thermal_bcs(&mesh, &job, &Default::default(), &mut constraints, &mut ties, &mut warnings)?;
            let [(_, _, a, b)] = ties;
            assert!(weights.keys().eq(b.nodes.iter()));
            let swap = main == 1 && blocked.is_none();
            if swap {
                assert_eq!(warnings.len(), 1);
                assert!(warnings[0].contains("finer mesh as secondary"), "{warnings:?}");
            } else {
                assert!(warnings.is_empty(), "{warnings:?}");
            }
            let chosen = if swap { 1 - main } else { main };
            assert_eq!(a.faces, joint[chosen]);
            assert_eq!(b.faces, joint[1 - chosen]);
            Ok([a.faces, b.faces])
        };
        if main == 1 {
            // A support on either side must prevent reversal.
            resolve(Some(0))?;
            resolve(Some(1))?;
        }
        resolve(None)
    }

    // For ν = 0, u = (−κxz, 0, κx²/2) is an exact 3D solution, including at the clamp.
    // Use structured Tet10 cells to hold the face diagonals fixed. Only copy geometry and
    // connectivity from the cube benchmark. This exercises the same FieldCraft static solve
    // as the worker with a linearly varying traction unavailable as a wire load.
    #[test]
    fn pure_bending_across_matching_and_nested_tet10_ties() -> Result<(), Box<dyn std::error::Error>> {
        use fieldcraft_model::{
            BoundaryCondition, Distribution, Elastic, ElementFace, ElementKind, Load, Material, Model, Procedure, Section, SectionKind, Set, Step,
            Target, Tie,
        };
        use std::collections::BTreeMap;

        let (length, h, young, curvature) = (0.1_f64, 0.01_f64, 200e9, 0.02);
        let moment = young * curvature * h.powi(4) / 12.0;
        let peak = young * curvature * h / 2.0;
        let tip = curvature * length * length / 2.0;
        for (case, divisions, main, worker) in [
            ("one piece", &[4][..], 0, false),
            ("matching", &[2, 2], 0, false),
            ("coarse main", &[2, 4], 0, false),
            ("fine main", &[2, 4], 1, false),
            ("worker coarse main requested", &[2, 4], 0, true),
            ("worker fine main requested", &[2, 4], 1, true),
        ] {
            let mut model = Model::default();
            let mut joint = [Vec::new(), Vec::new()];
            let mut forces = BTreeMap::<u32, f64>::new();
            for (side, &n) in divisions.iter().enumerate() {
                let cube = crate::build_tet10_cube_model(n)?;
                let offset = model.nodes().len() as u32;
                for (&label, node) in cube.nodes() {
                    let [x, y, z] = node.xyz;
                    model.set_node(offset + label, [length * (side as f64 + x) / divisions.len() as f64, h * (y - 0.5), h * (z - 0.5)])?;
                }
                for cell in cube.elements().values() {
                    let element = model.elements().len() as u32 + 1;
                    model.set_element(element, ElementKind::Tet10, cell.nodes.iter().map(|id| offset + id).collect())?;
                    for (f, slots) in cell.kind.faces().iter().enumerate() {
                        let on = |x| slots.iter().all(|&i| cube.nodes()[&cell.nodes[i]].xyz[0] == x);
                        if divisions.len() == 2 && on(1.0 - side as f64) {
                            joint[side].push(ElementFace { element, face: (f + 1) as u8 });
                        }
                        if side + 1 != divisions.len() || !on(1.0) {
                            continue;
                        }
                        // Integrate N_i * t_x exactly on a straight Tri6 using barycentric
                        // moments. t_x = −Eκz, so the end load has no transverse shear.
                        let id = |i: usize| offset + cell.nodes[slots[i]];
                        let t = |i| -young * curvature * model.nodes()[&id(i)].xyz[2];
                        let area = 0.5 * (h / n as f64).powi(2);
                        for i in 0..3 {
                            let (a, b, c) = (t(i), t((i + 1) % 3), t((i + 2) % 3));
                            *forces.entry(id(i)).or_default() += area * (2.0 * a - b - c) / 60.0;
                            *forces.entry(id(i + 3)).or_default() += area * (2.0 * a + 2.0 * b + c) / 15.0;
                        }
                    }
                }
            }
            if divisions.len() == 2 {
                for (side, faces) in joint.iter().enumerate() {
                    assert_eq!(faces.len(), 2 * divisions[side].pow(2));
                }
                if worker {
                    joint = resolve_bending_tie(&model, &joint, main)?;
                } else {
                    joint.swap(0, main);
                }
                for (name, faces) in ["Main", "Secondary"].into_iter().zip(joint) {
                    model.add_set(name, Set { faces, ..Set::default() })?;
                }
                model.add_tie("Bond", Tie { main: "Main".into(), secondary: "Secondary".into(), position_tolerance: None })?;
            }
            let elements = model.elements().keys().copied().collect();
            let nodes = model.nodes().iter().filter_map(|(&id, p)| (p.xyz[0] == 0.0).then_some(id)).collect();
            model.add_material("Steel", Material { elastic: Some(Elastic::Isotropic { young, poisson: 0.0 }), ..Material::default() })?;
            model.add_set("All", Set { elements, ..Set::default() })?;
            model.add_set("Root", Set { nodes, ..Set::default() })?;
            model.add_section(
                "Solid",
                Section {
                    set: "All".into(),
                    material: "Steel".into(),
                    kind: SectionKind::Solid {},
                    formulation: Default::default(),
                    reference_point: None,
                },
            )?;
            model.add_step(Step::new("Bend", Procedure::Static {}), None)?;
            model.add_boundary_condition(
                "Clamp",
                BoundaryCondition::Displacement { target: Target::Set("Root".into()), values: [Some(0.0), Some(0.0), Some(0.0), None, None, None] },
            )?;
            model.set_boundary_condition_active("Bend", "Clamp", true)?;
            // Adjacent triangles can cancel exactly. FieldCraft rejects a zero force load.
            forces.retain(|_, fx| *fx != 0.0);
            let (mut my, mut mz) = (0.0, 0.0);
            for (&id, &fx) in &forces {
                let [_, y, z] = model.nodes()[&id].xyz;
                my += z * fx;
                mz -= y * fx;
                let name = format!("End{id}");
                model.add_set(&name, Set { nodes: vec![id], ..Set::default() })?;
                model
                    .add_load(&name, Load::Force { target: Target::Set(name.clone()), vector: [fx, 0.0, 0.0], distribution: Distribution::Total })?;
                model.set_load_active("Bend", &name, true)?;
            }
            assert!(forces.values().sum::<f64>().abs() < 1e-12 * moment / h);
            assert!((my + moment).abs() < 1e-12 * moment && mz.abs() < 1e-12 * moment);
            let res = fieldcraft_parallel::with_threads(1, || crate::solve_static(&model, Some("Bend"), &crate::Limits::default()))?;
            let (mut u_err, mut work, mut reaction) = (0.0_f64, 0.0, 0.0);
            assert_eq!(res.nodes.len(), model.nodes().len());
            for (i, id) in res.nodes.iter().enumerate() {
                let [x, _, z] = model.nodes()[id].xyz;
                let [ux, uy, uz] = res.displacement[i];
                assert!(res.displacement[i].iter().all(|v| v.is_finite()), "{case}: displacement at node {id}");
                u_err = u_err.max(crate::vec3_norm([ux + curvature * x * z, uy, uz - curvature * x * x / 2.0]) / tip);
                work += forces.get(id).copied().unwrap_or_default() * ux;
                reaction += z * res.reaction[i][0] - x * res.reaction[i][2];
            }
            let energy_err = (0.5 * work / (0.5 * moment * curvature * length) - 1.0).abs();
            assert!(crate::vec3_norm(res.reaction_total) < 1e-8 * moment / h && (reaction / moment - 1.0).abs() < 1e-8, "{case}");

            // Separate stress computed at integration points from extrapolation to nodes.
            // Normalize every component by outer-fiber stress, including at the neutral axis.
            let error = |mut s: [f64; 6], z: f64| {
                s[0] += young * curvature * z;
                assert!(s.iter().all(|v| v.is_finite()), "{case}: stress at z={z}");
                s.into_iter().map(f64::abs).fold(0.0, f64::max) / peak
            };
            let (mut gauss, mut joint_err, mut bulk_err) = (0.0_f64, 0.0_f64, 0.0_f64);
            assert_eq!(res.elements.len(), model.elements().len());
            for es in &res.elements {
                assert_eq!((es.points.len(), es.nodal.len()), (4, 10));
                for p in &es.points {
                    gauss = gauss.max(error(p.stress, p.xyz[2]));
                }
                for (&id, &s) in model.elements()[&es.label].nodes.iter().zip(&es.nodal) {
                    let [x, _, z] = model.nodes()[&id].xyz;
                    let worst = if x == length / 2.0 { &mut joint_err } else { &mut bulk_err };
                    *worst = worst.max(error(s, z));
                }
            }
            let stress = gauss.max(joint_err).max(bulk_err);
            let verdict = if stress < 0.01 { "PASS" } else { "UNQUALIFIED" };
            println!(
                "Pure bending {case}: u={u_err:e}, U={energy_err:e}, integration={gauss:e}, joint={joint_err:e}, off joint={bulk_err:e}, stress {verdict}"
            );
            // Only the raw fine-main case projects onto a coarser secondary trace space.
            if worker || main == 0 {
                assert!(u_err < 1e-8 && energy_err < 1e-8 && stress < 1e-8, "{case}");
            } else {
                assert!(u_err < 0.01 && energy_err < 0.01, "{case}");
            }
        }
        Ok(())
    }

    /// The names of a job's ties with consistent weights.
    fn consistent(job: &WireJob) -> Vec<String> {
        let prepared = crate::prepare_model(job, &mut no_progress()).expect("prepares");
        prepared.joints.keys().cloned().collect()
    }

    #[test]
    fn isolated_non_nested_ties_balance_force_and_moment_exactly() {
        // One joint, its sides swapped, and two joints in one study.
        let one = tied_cantilever_job();
        let mut swapped = one.clone();
        swapped.ties = vec![tie("Split", face(0, "X_MAX"), face(1, "X_MIN"))];
        let mut two = one.clone();
        two.bodies.push(box_body("End", [30.0, 10.0, 10.0], [100.0, 0.0, 0.0], steel(), None));
        two.ties.push(tie("Second", face(1, "X_MAX"), face(2, "X_MIN")));
        two.loads = vec![force_refs("Tip", vec![face(2, "X_MAX")], [30.0, 50.0, -100.0])];
        let mut energy = Vec::new();
        for (job, joints) in [(&one, 1), (&swapped, 1), (&two, 2)] {
            assert_eq!(consistent(job).len(), joints);
            let s = FieldCraftBackend.solve(job, &mut no_progress()).expect("solves").summary;
            println!("{joints} joints: {:?} {:?}", s.equilibrium_error_rel, s.moment_equilibrium_error_rel);
            assert!(s.equilibrium_error_rel < 1e-9 && s.moment_equilibrium_error_rel.is_some_and(|e| e < 1e-8), "{s:?}");
            energy.push(s.strain_energy_j);
        }
        assert!((energy[0] / energy[1] - 1.0).abs() < 1e-3, "{energy:?}");

        // Uniform tension across two joints of three materials: u = F/A Σ L/E.
        let mut bar = composite_bar_job();
        bar.bodies.push(box_body("End", [30.0, 10.0, 10.0], [100.0, 0.0, 0.0], steel_no_poisson(), Some(0.004)));
        bar.ties.push(tie("Second", face(1, "X_MAX"), face(2, "X_MIN")));
        bar.loads = vec![force_refs("Pull", vec![face(2, "X_MAX")], [BAR_FORCE_N, 0.0, 0.0])];
        assert_eq!(consistent(&bar).len(), 2);
        let s = FieldCraftBackend.solve(&bar, &mut no_progress()).expect("solves").summary;
        let delta = composite_bar_delta() + BAR_FORCE_N * 0.03 / (steel_no_poisson().young_pa * 1e-4);
        assert!((s.strain_energy_j / (0.5 * BAR_FORCE_N * delta) - 1.0).abs() < 1e-8, "{} vs {delta}", s.strain_energy_j);
        assert!(s.stress_jump.is_some_and(|j| j.max_jump_rel < 1e-8));
        assert!(s.body_summaries.iter().all(|b| (b.max_von_mises_pa / (BAR_FORCE_N / 1e-4) - 1.0).abs() < 1e-8));
    }

    #[test]
    fn joints_beside_supports_loads_and_other_joints_take_the_standard_condition() {
        let base = tied_cantilever_job();
        let with = |change: &dyn Fn(&mut WireJob)| {
            let mut job = base.clone();
            change(&mut job);
            job
        };
        let remote = WireLoad::RemoteLoad {
            name: "Arm".into(),
            face_refs: vec![face(1, "X_MAX")],
            face_names: Vec::new(),
            point_m: None,
            force_n: [0.0, 0.0, -10.0],
            moment_n_m: [0.0; 3],
        };
        for (what, job) in [
            ("a support on the interface's edge", bimetallic_job()),
            ("a support beside the interface", with(&|job| job.constraints.push(fixed_refs("Side", vec![face(1, "Y_MIN")])))),
            ("another tie on the same edges", {
                // Two bodies side by side on a third, with their own common face tied too.
                with(&|job| {
                    job.bodies = vec![
                        box_body("Base", [40.0, 10.0, 10.0], [0.0; 3], steel(), Some(0.004)),
                        box_body("Left", [20.0, 10.0, 10.0], [0.0, 0.0, 10.0], steel(), Some(0.005)),
                        box_body("Right", [20.0, 10.0, 10.0], [20.0, 0.0, 10.0], steel(), Some(0.0045)),
                    ];
                    job.ties = vec![tie("Left", face(0, "Z_MAX"), face(1, "Z_MIN")), tie("Right", face(0, "Z_MAX"), face(2, "Z_MIN"))];
                })
            }),
            ("partial coverage", with(&|job| job.bodies[1] = box_body("Tip", [50.0, 8.0, 8.0], [50.0, 1.0, 1.0], steel(), Some(0.005)))),
            ("a remote load", with(&|job| job.loads.push(remote.clone()))),
        ] {
            println!("{what}");
            let prepared = crate::prepare_model(&job, &mut no_progress()).expect("prepares");
            let (_, left) =
                crate::consistent::solve(&prepared.model, crate::STATIC_STEP, &prepared.joints, &crate::Limits::default()).expect("solves");
            assert!(prepared.joints.len() == job.ties.len() && prepared.dual_ties.is_empty() && left.is_empty(), "{what}: {left:?}");
            let s = FieldCraftBackend.solve(&job, &mut no_progress()).expect("solves").summary;
            assert!(s.equilibrium_error_rel < 1e-8 && s.moment_equilibrium_error_rel.is_some_and(|e| e < 1e-8), "{what}: {s:?}");
            assert!(!s.warnings.iter().any(|w| w.starts_with("Bonded joint '")), "{what}: {:?}", s.warnings);
        }
        for (why, job) in [
            ("selected twice", with(&|job| job.ties[0].main.push(face(1, "X_MIN")))),
            ("linear static studies only", with_analysis(base.clone(), WireAnalysisType::Modal { modes: 1, min_hz: None, max_hz: None })),
            ("curved", sleeve([0.004, 0.003], 0)),
            ("linear elements", linear_elements(base.clone())),
        ] {
            let prepared = crate::prepare_model(&job, &mut no_progress()).expect("prepares");
            assert!(
                prepared.joints.is_empty() && prepared.dual_ties.values().all(|w| w.contains(why)) && prepared.dual_ties.len() == 1,
                "{why}: {:?}",
                prepared.dual_ties
            );
            assert!(FieldCraftBackend.solve(&job, &mut no_progress()).is_ok(), "{why}");
        }
    }

    #[test]
    fn a_joint_not_solved_falls_back_with_a_warning() {
        let warned = |s: &fx_sim_wire::WireResultSummary, text: &str| s.warnings.iter().filter(|w| w.contains(text)).count();
        let job = tied_cantilever_job();
        let prepare = || crate::prepare_model(&job, &mut no_progress()).expect("prepares");
        let solve = |prepared| crate::solve_static_job(&job, prepared, &mut no_progress()).expect("solves").summary;
        let good = solve(prepare());
        assert_eq!(warned(&good, "accurate"), 0, "{:?}", good.warnings);
        let mut dual = prepare();
        dual.joints.clear();
        let dual = solve(dual);
        // A joint the solve refuses: a node the model does not have.
        let mut broken = prepare();
        broken.joints.values_mut().for_each(|j| j.main.push(u32::MAX));
        let broken = solve(broken);
        assert_eq!(warned(&broken, "did not solve"), 1, "{:?}", broken.warnings);
        assert_eq!((broken.strain_energy_j, broken.max_displacement_m), (dual.strain_energy_j, dual.max_displacement_m));
        assert_ne!(good.strain_energy_j, dual.strain_energy_j);

        // A main side too soft for the iteration beside a coarser secondary one: with the roles
        // reversed it is not. Where they cannot be, as beside a remote load, the dual tie takes over.
        let mut soft = flexure(200e6, [0.002, 0.005], 0);
        soft.loads = vec![force_refs("Tip", vec![face(1, "X_MAX")], [0.0, 0.0, -0.01])];
        let prepared = crate::prepare_model(&soft, &mut no_progress()).expect("prepares");
        let (res, left) = crate::consistent::solve(&prepared.model, crate::STATIC_STEP, &prepared.joints, &crate::Limits::default()).expect("solves");
        assert!(left.is_empty() && prepared.dual_ties.is_empty(), "{left:?}");
        // The stress at the joint against the beam's, F (L − x) z / I.
        let (outer, at) = (0.01 * 0.16 * 0.003 / (0.010 * 0.006_f64.powi(3) / 12.0), &prepared.qmesh.points);
        let off = res
            .nodes
            .iter()
            .zip(&res.von_mises)
            .filter(|(l, _)| (at[**l as usize - 1][0] - 0.04).abs() < 1e-9)
            .map(|(l, vm)| (vm - outer * (at[*l as usize - 1][2] / 0.003 - 1.0).abs()).abs() / outer);
        let off = off.fold(0.0, f64::max);
        println!("soft main side: joint stress off by {:.2}% of the outer fibre's", 100.0 * off);
        assert!(off < 0.05, "{off}");
        let soft = FieldCraftBackend.solve(&soft, &mut no_progress()).expect("solves").summary;
        assert_eq!((warned(&soft, "uses the stiffer body as main"), warned(&soft, "Bonded joint '")), (1, 0), "{:?}", soft.warnings);
        let mut kept = flexure(200e6, [0.002, 0.005], 0);
        kept.loads = vec![WireLoad::RemoteLoad {
            name: "Tip".into(),
            face_refs: vec![face(1, "X_MAX")],
            face_names: Vec::new(),
            point_m: None,
            force_n: [0.0, 0.0, -0.01],
            moment_n_m: [0.0; 3],
        }];
        let kept = FieldCraftBackend.solve(&kept, &mut no_progress()).expect("solves").summary;
        assert_eq!((warned(&kept, "uses the stiffer body as main"), warned(&kept, "its equations did not converge")), (0, 1), "{:?}", kept.warnings);

        // Many joint nodes are no reason to fall back.
        let mut plates = assembly_job(
            "tied-plates",
            vec![
                box_body("Lower", [10.0, 10.0, 1.0], [0.0; 3], steel(), Some(0.0006)),
                box_body("Upper", [10.0, 10.0, 1.0], [0.0, 0.0, 1.0], steel(), Some(0.0005)),
            ],
            vec![tie("Glue", face(0, "Z_MAX"), face(1, "Z_MIN"))],
            0.0005,
            vec![fixed_refs("Clamp", vec![face(0, "Z_MIN")])],
            vec![force_refs("Shear", vec![face(1, "Z_MAX")], [50.0, 0.0, 20.0])],
        );
        assert_eq!(consistent(&plates).len(), 1);
        let s = FieldCraftBackend.solve(&plates, &mut no_progress()).expect("solves").summary;
        assert_eq!(warned(&s, "Bonded joint '"), 0, "{:?}", s.warnings);
        assert!(s.equilibrium_error_rel < 1e-9);
        // The factorization's limit holds for it too.
        plates.limits.max_factor_entries = Some(1_000_000);
        assert!(matches!(FieldCraftBackend.solve(&plates, &mut no_progress()), Err(WorkerError::Solver(fieldcraft_solver::Error::Limit(_)))));
    }

    #[test]
    fn bimetallic_stresses_are_not_averaged_across_bodies() {
        assert_all(bimetallic_oracle());
    }

    #[test]
    fn untied_floating_body_is_under_constrained() {
        assert_all(floating_body_oracle());
        let wire = refused(&floating_body_job());
        assert!(wire.hint.as_deref().is_some_and(|h| h.contains("body 'Loose'")), "{wire:?}");
    }

    #[test]
    fn a_stressed_body_without_yield_withholds_the_assembly_factor() {
        let mut job = composite_bar_job();
        job.bodies[1].material.yield_pa = None;
        let out = FieldCraftBackend.solve(&job, &mut no_progress()).expect("solve");
        let s = &out.summary;
        assert!(s.body_summaries[0].min_safety_factor.is_some());
        assert!(s.body_summaries[1].max_von_mises_pa > 0.0);
        assert!(s.body_summaries[1].min_safety_factor.is_none());
        assert!(s.min_safety_factor.is_none());
        assert!(s.warnings.iter().any(|w| w.contains("Aluminium") && w.contains("yield strength")));
        let mut warnings = Vec::new();
        assert_eq!(crate::complete_safety_factor([("steel", 10.0, Some(25.0)), ("free", 0.0, None)], &mut warnings), Some(25.0));
        assert!(warnings.is_empty());
        assert_eq!(crate::body_safety_factor(Some(0.0), 10.0), None);
        assert_eq!(crate::body_safety_factor(Some(-5.0), 10.0), None);
        assert_eq!(crate::body_safety_factor(Some(f64::NAN), 10.0), None);
        assert_eq!(crate::body_safety_factor(Some(250e6), f64::NAN), None);
        assert_eq!(crate::body_safety_factor(Some(250e6), f64::INFINITY), None);
    }

    #[test]
    fn assembly_results_keep_bodies_apart() {
        let mut job = composite_bar_job();
        job.export_volume_vtu = true;
        let out = FieldCraftBackend.solve(&job, &mut no_progress()).expect("solve");
        let s = &out.summary;
        assert_eq!(s.body_summaries.len(), 2);
        assert_eq!(s.body_summaries[0].id, "Steel");
        assert_eq!(s.body_summaries[1].id, "Aluminium");
        assert!(s.body_summaries.iter().all(|b| b.node_count > 0 && b.element_count > 0));
        // Safety factors per body: steel 250 MPa / 10 MPa, aluminium 95 MPa / 10 MPa; the
        // assembly's is the smallest.
        let sf: Vec<f64> = s.body_summaries.iter().map(|b| b.min_safety_factor.expect("yield given")).collect();
        assert!((sf[0] - 25.0).abs() < 0.25 && (sf[1] - 9.5).abs() < 0.1, "{sf:?}");
        assert_eq!(s.min_safety_factor, Some(sf[0].min(sf[1])));
        // Face names are body-qualified.
        let names = &out.surface_field.face_names;
        assert!(names.iter().any(|n| n == "Steel::X_MAX") && names.iter().any(|n| n == "Aluminium::X_MIN"), "{names:?}");
        assert!(names.iter().all(|n| n.contains("::")));
        // The volume export tags every cell with its body.
        let vtu = String::from_utf8(out.volume_vtu.expect("vtu asked for")).expect("ASCII mesh.vtu");
        assert!(vtu.contains("Name=\"body_id\""), "no body_id in the VTU");
        // Strain energy: F δ / 2 with per-body materials.
        let expected = 0.5 * BAR_FORCE_N * composite_bar_delta();
        assert!((s.strain_energy_j - expected).abs() < 5e-3 * expected, "U = {} vs {expected}", s.strain_energy_j);
    }

    #[test]
    fn one_body_keeps_bare_face_names_and_no_body_summaries() {
        let (summary, field) = oracles::solve(&oracles::cantilever_job()).expect("solve");
        assert!(summary.body_summaries.is_empty());
        assert!(field.face_names.iter().all(|n| !n.contains("::")));
    }

    #[test]
    fn tied_modal_and_buckling_match_the_one_piece_part() {
        let freq = |job: WireJob| -> f64 {
            let modal = WireAnalysisType::Modal { modes: 2, min_hz: None, max_hz: None };
            let out = FieldCraftBackend.solve(&with_analysis(job, modal), &mut no_progress()).expect("modal");
            out.summary.modal.expect("modal summary").modes[0].frequency_hz
        };
        let (solid, tied) = (freq(oracles::cantilever_job()), freq(tied_cantilever_job()));
        println!("first natural frequency: one piece {solid:.3} Hz, tied {tied:.3} Hz");
        assert!((tied - solid).abs() < 0.01 * solid);

        let compress = |mut job: WireJob| -> WireJob {
            let buckle = WireAnalysisType::Buckle { modes: 1, shift: None };
            for l in &mut job.loads {
                if let WireLoad::ForceOnFaces { force_n, .. } = l {
                    *force_n = [-1000.0, 0.0, 0.0];
                }
            }
            with_analysis(job, buckle)
        };
        let blf = |job: WireJob| -> (f64, usize) {
            let out = FieldCraftBackend.solve(&compress(job), &mut no_progress()).expect("buckle");
            (out.summary.buckling.expect("buckling summary").modes[0].load_factor, out.summary.body_summaries.len())
        };
        let ((solid, solid_bodies), (tied, tied_bodies)) = (blf(oracles::cantilever_job()), blf(tied_cantilever_job()));
        println!("first buckling load factor: one piece {solid:.4}, tied {tied:.4}");
        assert!((tied - solid).abs() < 0.01 * solid);
        assert_eq!((solid_bodies, tied_bodies), (0, 2));
    }

    #[test]
    fn bad_ties_are_refused() {
        let base = composite_bar_job();
        let cases: Vec<(&str, Vec<WireTie>)> = vec![
            ("empty side", vec![WireTie { secondary: Vec::new(), ..tie("T", face(1, "X_MIN"), face(0, "X_MAX")) }]),
            ("unknown face", vec![tie("T", face(1, "NOPE"), face(0, "X_MAX"))]),
            ("unknown body", vec![tie("T", face(7, "X_MIN"), face(0, "X_MAX"))]),
            ("face to itself", vec![tie("T", face(0, "X_MAX"), face(0, "X_MAX"))]),
            ("both ways", vec![tie("T", face(1, "X_MIN"), face(0, "X_MAX")), tie("U", face(0, "X_MAX"), face(1, "X_MIN"))]),
            ("bad tolerance", vec![WireTie { position_tolerance_m: Some(-1.0), ..tie("T", face(1, "X_MIN"), face(0, "X_MAX")) }]),
        ];
        for (what, ties) in cases {
            let job = WireJob { ties, ..base.clone() };
            let wire = refused(&job);
            assert!(matches!(wire.code, WireErrorCode::InvalidInput | WireErrorCode::UnknownFace), "{what}: {wire:?}");
        }
        // Duplicate body ids are refused too.
        let mut job = composite_bar_job();
        job.bodies[1].id = "Steel".into();
        assert_eq!(refused(&job).code, WireErrorCode::InvalidInput);
    }

    #[test]
    fn a_nonzero_motion_on_a_tied_edge_solves_or_is_refused_with_advice() {
        let mut job = bimetallic_job();
        job.loads.clear();
        job.constraints.push(WireConstraint::Displacement {
            name: "Pull".into(),
            face_refs: vec![face(0, "X_MAX"), face(1, "X_MAX")],
            face_names: Vec::new(),
            values_m: [Some(5e-6), None, None],
        });
        // Linear static: both bodies strain alike, each to its own E ε.
        let length = 5e-6 / STRIP_STRAIN;
        let s = FieldCraftBackend.solve(&job, &mut no_progress()).expect("solves").summary;
        for (b, body) in s.body_summaries.iter().zip(&job.bodies) {
            let expected = body.material.young_pa * 5e-6 / length;
            assert!((b.max_von_mises_pa / expected - 1.0).abs() < 1e-6, "{}: {} vs {expected}", b.id, b.max_von_mises_pa);
        }
        let wire = refused(&with_analysis(job, WireAnalysisType::nonlinear_default()));
        assert_eq!(wire.code, WireErrorCode::InvalidInput, "{wire:?}");
        assert!(wire.hint.as_deref().is_some_and(|h| h.contains("secondary faces of a tie")), "{wire:?}");
    }

    #[test]
    fn a_tie_whose_faces_do_not_touch_warns_that_nodes_stay_free() {
        // The aluminium half 1 mm clear of the steel, with a 0.1 mm tolerance: no secondary node
        // finds a main face. Both ends are clamped so each body is held without the tie.
        let mut job = composite_bar_job();
        job.bodies[1] = box_body("Aluminium", [50.0, 10.0, 10.0], [51.0, 0.0, 0.0], aluminium_no_poisson(), Some(0.005));
        job.ties[0].position_tolerance_m = Some(1e-4);
        job.constraints.push(fixed_refs("Far clamp", vec![face(1, "X_MAX")]));
        job.loads = vec![force_refs("Push", vec![face(0, "Y_MAX")], [0.0, 10.0, 0.0])];
        match FieldCraftBackend.run_static(&job, &mut no_progress()) {
            Ok((summary, _)) => {
                assert!(summary.warnings.iter().any(|w| w.starts_with("Tie 'Interface'") && w.contains("stay free")), "{:?}", summary.warnings);
            }
            Err(WorkerError::Solver(e)) => panic!("solver refused the free tie: {e}"),
            Err(e) => panic!("{e}"),
        }
    }

    /// A flexure 40 mm long bonded to a beam of 160 mm, clamped at its end and bent at the tip.
    fn flexure(young: f64, sizes_m: [f64; 2], main: usize) -> WireJob {
        let ends = [face(0, "X_MAX"), face(1, "X_MIN")];
        let soft = WireMaterial { young_pa: young, ..steel_no_poisson() };
        assembly_job(
            "flexure",
            vec![
                box_body("Flexure", [40.0, 10.0, 6.0], [0.0; 3], soft, Some(sizes_m[0])),
                box_body("Beam", [160.0, 10.0, 6.0], [40.0, 0.0, 0.0], steel_no_poisson(), Some(sizes_m[1])),
            ],
            vec![tie("Bond", ends[main].clone(), ends[1 - main].clone())],
            0.005,
            vec![fixed_refs("Clamp", vec![face(0, "X_MIN")])],
            vec![force_refs("Tip", vec![face(1, "X_MAX")], [0.0, 0.0, -10.0])],
        )
    }

    /// A post off centre on a plate held at two ends: the joint covers part of the plate's top.
    fn post(sizes_m: [f64; 2], force_n: [f64; 3], plate: WireMaterial) -> WireJob {
        assembly_job(
            "post",
            vec![
                box_body("Plate", [40.0, 40.0, 5.0], [0.0; 3], plate, Some(sizes_m[0])),
                box_body("Post", [10.0, 10.0, 15.0], [14.0, 16.0, 5.0], steel(), Some(sizes_m[1])),
            ],
            vec![tie("Foot", face(0, "Z_MAX"), face(1, "Z_MIN"))],
            0.005,
            vec![fixed_refs("Clamp", vec![face(0, "X_MIN"), face(0, "X_MAX")])],
            vec![force_refs("Tip", vec![face(1, "Z_MAX")], force_n)],
        )
    }

    /// Two strips bonded along their length, one or both clamped at the end.
    fn lap(sizes_m: [f64; 2], main: usize, both_held: bool) -> WireJob {
        let sides = [face(0, "Z_MAX"), face(1, "Z_MIN")];
        let held = [face(0, "X_MIN"), face(1, "X_MIN")][..1 + usize::from(both_held)].to_vec();
        assembly_job(
            "lap",
            vec![
                box_body("Lower", [40.0, 10.0, 4.0], [0.0; 3], steel(), Some(sizes_m[0])),
                box_body("Upper", [40.0, 10.0, 4.0], [0.0, 0.0, 4.0], aluminium(), Some(sizes_m[1])),
            ],
            vec![tie("Seam", sides[main].clone(), sides[1 - main].clone())],
            0.005,
            vec![fixed_refs("Clamp", held)],
            vec![force_refs("Tip", vec![face(1, "X_MAX")], [0.0, 0.0, -20.0])],
        )
    }

    /// Two quarter tubes, one in the other, bonded on the cylinder between them.
    fn sleeve(sizes_m: [f64; 2], main: usize) -> WireJob {
        let sides = [face(0, "OUTER_CYL"), face(1, "INNER_CYL")];
        let tube = |id: &str, [inner, outer]: [f64; 2], material, size_m| WireBody {
            geometry: crate::build_quarter_cylinder_mm(inner, outer, 20.0, 16),
            ..box_body(id, [1.0; 3], [0.0; 3], material, Some(size_m))
        };
        assembly_job(
            "sleeve",
            vec![tube("Core", [10.0, 15.0], steel(), sizes_m[0]), tube("Sleeve", [15.0, 20.0], aluminium(), sizes_m[1])],
            vec![tie("Sleeve", sides[main].clone(), sides[1 - main].clone())],
            0.005,
            vec![fixed_refs("Clamp", vec![face(0, "Z_MIN")])],
            vec![force_refs("Push", vec![face(1, "Z_MAX")], [300.0, 0.0, 800.0])],
        )
    }

    fn aluminium() -> WireMaterial {
        WireMaterial { poisson: 0.33, ..aluminium_no_poisson() }
    }

    fn linear_elements(mut job: WireJob) -> WireJob {
        job.mesh.quadratic = false;
        job.bodies.iter_mut().filter_map(|b| b.mesh.as_mut()).for_each(|m| m.quadratic = false);
        job
    }

    /// The dual tie's difference at a job's one joint from the standard condition on the same
    /// mesh, relative to the largest von Mises stress there, and what the check makes of it: a
    /// test of the check's local solve, as both rest on [`crate::consistent`]. Its tests hold the
    /// check against exact solutions.
    fn joint_error(job: &WireJob) -> (f64, f64) {
        let prepared = crate::prepare_model(job, &mut no_progress()).expect("prepares");
        let limits = crate::Limits::default();
        let (tie, _) = &prepared.tie_names[0];
        let definition = &prepared.model.ties()[tie];
        let faces = |set: &str| &prepared.model.sets()[set].faces[..];
        // On faces the standard condition is not used on, it still tells what the dual one lacks.
        let joint = crate::consistent::Joint::best(&prepared.qmesh, faces(&definition.main), faces(&definition.secondary), None).expect("a joint");
        let nodes: Vec<u32> = joint.main.iter().chain(&joint.secondary).copied().collect();
        let run = |joints| crate::consistent::solve(&prepared.model, crate::STATIC_STEP, &joints, &limits).expect("solves");
        let ((dual, _), (standard, left)) = (run(crate::consistent::Joints::new()), run([(tie.clone(), joint)].into()));
        assert!(left.is_empty(), "{left:?}");
        let (mut largest, mut off) = (0.0_f64, 0.0_f64);
        for i in nodes.iter().map(|l| standard.nodes.binary_search(l).expect("a node")) {
            largest = largest.max(standard.von_mises[i]);
            off = off.max((standard.von_mises[i] - dual.von_mises[i]).abs());
        }
        let solved = crate::joint_check::Solved::step(&prepared.model, crate::STATIC_STEP, &prepared.qmesh, &dual);
        let part = crate::joint_check::Part::of(&dual, &|_| 1.0);
        let told = crate::joint_check::changes(&solved, &[&part], tie, &prepared.tie_mortar_weights, &limits).expect("checks").expect("can tell");
        (off / largest, crate::joint_check::share(&told, &[]))
    }

    #[test]
    fn the_joint_check_tracks_the_whole_models_difference_between_the_ties() {
        let (pull, push) = ([0.0, 0.0, 500.0], [100.0, 0.0, 0.0]);
        let flat = vec![
            ("flexure 4.4/3.1 mm, main flexure", flexure(200e9, [0.0044, 0.0031], 0)),
            ("flexure 4.4/3.1 mm, main beam", flexure(200e9, [0.0044, 0.0031], 1)),
            ("soft flexure 2.2/3.1 mm, main flexure", flexure(50e9, [0.0022, 0.0031], 0)),
            ("soft flexure 2.2/3.1 mm, main beam", flexure(50e9, [0.0022, 0.0031], 1)),
            ("soft flexure 2.1/4.5 mm, main flexure", flexure(50e9, [0.0021, 0.0045], 0)),
            ("soft flexure 2.1/4.5 mm, main beam", flexure(50e9, [0.0021, 0.0045], 1)),
            ("post 4.5/3.2 mm, pulled", post([0.0045, 0.0032], pull, steel())),
            ("post 4.5/3.2 mm, pushed, soft plate", post([0.0045, 0.0032], push, aluminium())),
            ("post 2.8/3.6 mm, pulled", post([0.0028, 0.0036], pull, steel())),
            ("post 2.8/3.6 mm, pushed, soft plate", post([0.0028, 0.0036], push, aluminium())),
            ("lap 3.5/2.6 mm, support beside the main side", lap([0.0035, 0.0026], 0, false)),
        ];
        let other = vec![
            ("lap 3.5/2.6 mm, support on the secondary side", lap([0.0035, 0.0026], 1, false)),
            ("lap 3.5/2.6 mm, support on both", lap([0.0035, 0.0026], 0, true)),
            ("lap 2.4/3.4 mm, support on both", lap([0.0024, 0.0034], 1, true)),
            ("sleeve 3.5/2.5 mm, main core", sleeve([0.0035, 0.0025], 0)),
            ("sleeve 3.5/2.5 mm, main sleeve", sleeve([0.0035, 0.0025], 1)),
            ("sleeve 2.5/3.6 mm, main core", sleeve([0.0025, 0.0036], 0)),
            ("linear flexure 3/2.2 mm, main flexure", linear_elements(flexure(200e9, [0.003, 0.0022], 0))),
            ("linear flexure 3/2.2 mm, main beam", linear_elements(flexure(200e9, [0.003, 0.0022], 1))),
            ("linear post 2.8/2.3 mm, pushed, soft plate", linear_elements(post([0.0028, 0.0023], push, aluminium()))),
        ];
        let mut misses = Vec::new();
        for (cases, range) in [(flat, 0.85..1.25), (other, 0.70..1.50)] {
            for (what, job) in cases {
                let (off, told) = joint_error(&job);
                let warns = told > crate::joint_check::WARN_REL;
                println!("{what}: difference {:.2}%, check {:.2}%, {}", 100.0 * off, 100.0 * told, if warns { "warns" } else { "silent" });
                if (off >= 0.01 && !range.contains(&(told / off))) || (off > 0.06 && !warns) || (off < 0.03 && warns) {
                    misses.push(what);
                }
            }
        }
        for job in [composite_bar_job(), bimetallic_job(), linear_elements(composite_bar_job())] {
            let (off, told) = joint_error(&job);
            assert!(off < 1e-6 && told < 1e-6, "{off} {told}");
        }
        assert!(misses.is_empty(), "{misses:?}");
    }

    /// The size of the error a warning gives.
    fn percent(warning: &str) -> f64 {
        warning.split("about ").nth(1).and_then(|w| w.split('%').next()).and_then(|n| n.parse().ok()).expect("a percentage")
    }

    #[test]
    fn a_study_names_the_joints_whose_stress_may_be_off() {
        let warnings = |job: &WireJob| -> Vec<String> {
            let summary = FieldCraftBackend.solve(job, &mut no_progress()).expect("solves").summary;
            summary.warnings.into_iter().filter(|w| w.starts_with("Bonded joint")).collect()
        };
        let nonlinear = |job: WireJob| with_analysis(job, WireAnalysisType::nonlinear_default());
        let coarse_secondary = || flexure(50e9, [0.002, 0.005], 0);
        // The accurate condition, a uniform traction and a good dual tie stay silent.
        let quiet = [
            ("linear static", coarse_secondary()),
            ("linear static, partial overlap", post([0.004, 0.005], [100.0, 0.0, 0.0], aluminium())),
            ("nonlinear, uniform", nonlinear(composite_bar_job())),
            ("nonlinear, fine secondary side", nonlinear(flexure(50e9, [0.0025, 0.005], 1))),
        ];
        for (what, job) in quiet {
            assert_eq!(warnings(&job), Vec::<String>::new(), "{what}");
        }

        let told = warnings(&nonlinear(coarse_secondary()));
        assert_eq!(told.len(), 1, "{told:?}");
        assert!(
            told[0].starts_with("Bonded joint 'Bond':") && told[0].contains("safety factor") && told[0].contains("linear static studies only"),
            "{told:?}"
        );
        assert!(told[0].ends_with("Give its secondary side elements about half the size of the main side's"), "{told:?}");
        let small = percent(&told[0]);
        assert!((25.0..=33.0).contains(&small), "{told:?}");
        // The same joint after the beam has turned: the stress acts on the displaced shape.
        let mut bent = coarse_secondary();
        bent.bodies.iter_mut().for_each(|b| b.material.young_pa /= 50.0);
        let told = warnings(&nonlinear(bent));
        assert!(told.len() == 1 && (percent(&told[0]) - small).abs() <= 3.0, "{told:?}");

        // A joint left to the dual tie in a linear static study, and random vibration.
        let told = warnings(&sleeve([0.0025, 0.0036], 1));
        assert!(told.len() == 1 && told[0].contains("curved") && told[0].contains("make that side the main one"), "{told:?}");
        let mut shaken = coarse_secondary();
        shaken.analysis = crate::psd::psd_cantilever_job().analysis;
        let told = warnings(&shaken);
        assert!(told.len() == 1 && told[0].starts_with("Bonded joint 'Bond':"), "{told:?}");
    }

    #[test]
    fn a_heated_joint_warns_of_its_mismatch_but_not_of_rounding() {
        let heated = |second: WireMaterial| {
            let mut job = lap([0.0025, 0.0036], 0, false);
            job.bodies[0].material = crate::thermal::thermal_steel();
            job.bodies[1].material = second;
            let hot = |body| WireConstraint::Temperature {
                name: format!("Hot {body}"),
                face_names: Vec::new(),
                face_refs: vec![face(body, "X_MAX")],
                temperature_c: 120.0,
            };
            let slide = |axis: &str| WireConstraint::Frictionless { name: axis.into(), face_names: Vec::new(), face_refs: vec![face(0, axis)] };
            job.constraints = vec![hot(0), hot(1), slide("X_MIN"), slide("Y_MIN"), slide("Z_MIN")];
            job.loads.clear();
            job.analysis = WireAnalysisType::ThermalStress { reference_temp_c: 20.0 };
            let s = FieldCraftBackend.solve(&job, &mut no_progress()).expect("solves").summary;
            (s.max_von_mises_pa, s.warnings.into_iter().filter(|w| w.starts_with("Bonded joint")).collect::<Vec<_>>())
        };
        let (stress, told) = heated(crate::thermal::thermal_steel());
        assert!(stress < 1e3 && told.is_empty(), "{stress} {told:?}");
        let (stress, told) = heated(crate::thermal::thermal_copper());
        assert!(stress > 1e7 && told.len() == 1 && told[0].starts_with("Bonded joint 'Seam':"), "{stress} {told:?}");
    }

    #[test]
    fn a_random_response_judges_each_joint_by_its_own_modes() {
        // A long and a short flexure side by side: they share no mode, and the long one's stress
        // is over ten times the short one's.
        let pair = |id: &str, lengths: [f64; 2], y: f64, first: u32| {
            let soft = WireMaterial { young_pa: 50e9, ..steel_no_poisson() };
            let bodies = vec![
                box_body(&format!("{id} flexure"), [lengths[0], 10.0, 6.0], [0.0, y, 0.0], soft, Some(0.002)),
                box_body(&format!("{id} beam"), [lengths[1], 10.0, 6.0], [lengths[0], y, 0.0], steel_no_poisson(), Some(0.005)),
            ];
            (bodies, tie(id, face(first, "X_MAX"), face(first + 1, "X_MIN")), face(first, "X_MIN"))
        };
        let job = |pairs: Vec<(Vec<WireBody>, WireTie, WireFaceRef)>| {
            let mut job = assembly_job("shaken", Vec::new(), Vec::new(), 0.005, Vec::new(), Vec::new());
            for (bodies, tie, clamp) in pairs {
                job.constraints.push(fixed_refs(&format!("Clamp {}", tie.name), vec![clamp]));
                job.bodies.extend(bodies);
                job.ties.push(tie);
            }
            job.analysis = crate::psd::psd_cantilever_job().analysis;
            if let WireAnalysisType::RandomVibration { direction, max_modes, .. } = &mut job.analysis {
                *direction = [0.0, 0.0, 1.0];
                *max_modes = 14;
            }
            job
        };
        let told = |job: &WireJob| -> Vec<String> {
            let s = FieldCraftBackend.solve(job, &mut no_progress()).expect("solves").summary;
            println!(
                "{:?} {:?}",
                s.psd.as_ref().map(|p| &p.modal_frequencies_hz),
                s.body_summaries.iter().map(|b| b.max_von_mises_pa).collect::<Vec<_>>()
            );
            s.warnings.into_iter().filter(|w| w.starts_with("Bonded joint")).collect()
        };
        let long = || pair("Long", [40.0, 160.0], 0.0, 0);
        let alone = told(&job(vec![pair("Short", [15.0, 25.0], 20.0, 0)]));
        let both = told(&job(vec![long(), pair("Short", [15.0, 25.0], 20.0, 2)]));
        println!("{alone:?}\n{both:?}");
        assert_eq!((alone.len(), both.len()), (1, 2), "{both:?}");
        let short = both.iter().find(|w| w.contains("'Short'")).expect("the short flexure's joint");
        assert!((percent(short) - percent(&alone[0])).abs() <= 2.0, "{short}\n{}", alone[0]);
    }

    #[test]
    fn a_joint_of_a_body_only_springs_hold_is_named_as_unchecked() {
        // Two blocks pressed together, one of them dragged and pushed sideways with nothing to
        // hold it along the push, and a post bonded to the other.
        let mut job = crate::nonlinear::contact_blocks_job("adrift", Some(1000.0), None);
        job.constraints.retain(|c| c.name() != "B on z");
        for c in &mut job.constraints {
            if let WireConstraint::Displacement { name, values_m, .. } = c
                && name == "B on y"
            {
                values_m[1] = Some(5e-2);
            }
        }
        if let WireAnalysisType::NonlinearStatic { nonlinear_geometry, .. } = &mut job.analysis {
            *nonlinear_geometry = false;
        }
        job.loads.push(force_refs("Side", vec![face(1, "Z_MAX")], [0.0, 0.0, 0.1]));
        job.bodies.push(box_body("Post", [10.0, 10.0, 10.0], [4.0, 6.0, 20.0], steel_no_poisson(), Some(0.003)));
        job.ties.push(tie("Foot", face(0, "Z_MAX"), face(2, "Z_MIN")));
        let s = FieldCraftBackend.solve(&job, &mut no_progress()).expect("solves").summary;
        println!("{:?}", s.warnings);
        let told: Vec<&String> = s.warnings.iter().filter(|w| w.starts_with("Bonded joint 'Foot'")).collect();
        assert!(told.len() == 1 && told[0].contains("not checked because only artificial springs hold a body"), "{:?}", s.warnings);
    }
}
