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
//!   body's value. (End forces, not a prescribed end displacement: FieldCraft refuses a nonzero
//!   prescribed value where a tie's secondary face meets the boundary condition, since the dual
//!   mortar row there also weighs main nodes off that boundary.)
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
    fn a_nonzero_motion_on_a_tied_edge_is_refused_with_advice() {
        let mut job = bimetallic_job();
        job.loads.clear();
        job.constraints.push(WireConstraint::Displacement {
            name: "Pull".into(),
            face_refs: vec![face(0, "X_MAX"), face(1, "X_MAX")],
            face_names: Vec::new(),
            values_m: [Some(5e-6), None, None],
        });
        let wire = refused(&job);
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
}
