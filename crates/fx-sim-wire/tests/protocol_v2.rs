//! Protocol v2 golden fixture: SolidCraft (`fx-fea-types`) mirrors these bytes exactly.
//!
//! Regenerate after an intentional protocol change with
//! `FX_UPDATE_GOLDEN=1 cargo test -p fx-sim-wire --test protocol_v2`.

use fx_sim_wire::*;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct GoldenBundle {
    worker_info: WireWorkerInfo,
    job: WireJob,
    progress: WireProgress,
    summary: WireResultSummary,
    error: WireError,
}

const GOLDEN_PATH: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/protocol_v2_golden.json");

fn golden_bundle() -> GoldenBundle {
    let worker_info = WireWorkerInfo {
        protocol_version: PROTOCOL_VERSION,
        worker_version: "0.1.0".into(),
        worker_git_rev: "abc1234".into(),
        fieldcraft_rev: FIELDCRAFT_REV.into(),
    };
    let job = WireJob {
        protocol_version: PROTOCOL_VERSION,
        job_id: "job-0001".into(),
        study_id: "study-bracket".into(),
        geometry: WireGeometry {
            positions_m: vec![[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.0, 0.01, 0.0], [0.0, 0.0, 0.01]],
            triangles: vec![[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]],
            tri_face: vec![0, 1, 2, 3],
            faces: vec![
                WireFace {
                    persistent_name: "Face_Base".into(),
                    inferred: false,
                    cad_area_m2: Some(5e-5),
                    analytic: Some(WireAnalyticSurface::Plane { point_m: [0.0, 0.0, 0.0], normal: [0.0, 0.0, -1.0] }),
                },
                WireFace {
                    persistent_name: "Face_Side".into(),
                    inferred: true,
                    cad_area_m2: None,
                    analytic: Some(WireAnalyticSurface::Cylinder {
                        origin_m: [0.0, 0.0, 0.0],
                        axis: [0.0, 0.0, 1.0],
                        radius_m: 0.02,
                    }),
                },
                WireFace { persistent_name: "Face_Slope".into(), inferred: false, cad_area_m2: None, analytic: None },
                WireFace {
                    persistent_name: "Face_Back".into(),
                    inferred: false,
                    cad_area_m2: Some(5e-5),
                    analytic: Some(WireAnalyticSurface::Plane { point_m: [0.0, 0.0, 0.0], normal: [-1.0, 0.0, 0.0] }),
                },
            ],
            cad_volume_m3: Some(1.6666666666666667e-7),
            weld_distance_m: 1e-9,
        },
        material: WireMaterial {
            name: "Steel".into(),
            young_pa: 200e9,
            poisson: 0.3,
            density_kg_m3: Some(7850.0),
            yield_pa: Some(250e6),
        },
        mesh: WireMeshSettings { target_size_m: Some(0.002), quadratic: true, max_tets: 500_000 },
        constraints: vec![
            WireConstraint::Fixed { name: "Fixed 1".into(), face_names: vec!["Face_Base".into()] },
            WireConstraint::Displacement {
                name: "Roller 1".into(),
                face_names: vec!["Face_Back".into()],
                values_m: [Some(0.0), None, None],
            },
        ],
        loads: vec![
            WireLoad::ForceOnFaces { name: "Force 1".into(), face_names: vec!["Face_Side".into()], force_n: [0.0, -100.0, 0.0] },
            WireLoad::Pressure { name: "Pressure 1".into(), face_names: vec!["Face_Slope".into()], pressure_pa: 1e6 },
            WireLoad::Gravity { name: "Gravity".into(), acceleration_m_s2: [0.0, 0.0, -9.80665] },
        ],
        limits: WireLimits { max_threads: Some(4), max_dofs: Some(2_000_000), max_factor_entries: Some(400_000_000) },
    };
    let progress = WireProgress { stage: WireStage::Solving, message: "Solving".into(), fraction: Some(0.55) };
    let summary = WireResultSummary {
        protocol_version: PROTOCOL_VERSION,
        job_id: "job-0001".into(),
        study_id: "study-bracket".into(),
        node_count: 730,
        element_count: 320,
        dof_count: 2190,
        equation_count: 2061,
        factor_entries: 123_456,
        mesh_volume_m3: 1e-5,
        cad_volume_error_rel: Some(0.00014),
        min_scaled_jacobian: 0.328,
        straightened_edges: 0,
        unsnapped_vertices: 0,
        max_displacement_m: 5e-6,
        max_von_mises_pa: 10.5e6,
        min_safety_factor: Some(23.80952380952381),
        applied_force_n: [1000.0, 0.0, 0.0],
        reaction_force_n: [-1000.0, 0.0, 0.0],
        equilibrium_error_rel: 5.55e-14,
        strain_energy_j: 0.0025,
        mesh_elapsed_ms: 42,
        solve_elapsed_ms: 17,
        warnings: vec![
            "Peak von Mises stress is inside the part (10.5000 MPa), 5.0% above the highest surface value (10.0000 MPa); the surface contour does not show it"
                .into(),
        ],
        surface_field_file: Some("surface_field.bin".into()),
        surface_max_von_mises_pa: 10e6,
        stress_is_nodal_averaged: true,
        worker_fingerprint: worker_info.cache_fingerprint(),
    };
    let error = WireError {
        protocol_version: PROTOCOL_VERSION,
        code: WireErrorCode::UnderConstrained,
        message: "the supports leave the part free to move: free to slide along Y; free to rotate about X".into(),
        owner: Some("constraints".into()),
        hint: Some(
            "Add supports that also hold these motions (free to slide along Y; free to rotate about X). A fixed face, or roller or symmetry supports on several non-parallel faces, holds all six."
                .into(),
        ),
        free_motions: vec!["free to slide along Y".into(), "free to rotate about X".into()],
    };
    GoldenBundle { worker_info, job, progress, summary, error }
}

fn golden_text(bundle: &GoldenBundle) -> String {
    let mut text = serde_json::to_string_pretty(bundle).expect("bundle serializes");
    text.push('\n');
    text
}

#[test]
fn golden_fixture_round_trips_byte_for_byte() {
    let expected = golden_bundle();
    if std::env::var_os("FX_UPDATE_GOLDEN").is_some() {
        std::fs::write(GOLDEN_PATH, golden_text(&expected)).expect("write golden");
    }
    let text = std::fs::read_to_string(GOLDEN_PATH).expect("golden fixture exists");
    let parsed: GoldenBundle = serde_json::from_str(&text).expect("golden parses");
    assert_eq!(parsed, expected, "fixture content drifted from the protocol types");
    assert_eq!(golden_text(&parsed), text, "re-serialization is not byte-identical");
    // Compare as JSON trees via text, since `to_value` would widen the f32 `fraction`.
    let value: serde_json::Value = serde_json::from_str(&text).expect("golden is JSON");
    let reparsed: serde_json::Value = serde_json::from_str(&golden_text(&parsed)).expect("reparse");
    assert_eq!(reparsed, value);
}

#[test]
fn golden_fixture_uses_the_frozen_tags() {
    let v: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(GOLDEN_PATH).expect("fixture")).expect("json");
    assert_eq!(v["worker_info"]["protocol_version"], 2);
    assert_eq!(v["progress"]["stage"], "solving");
    assert_eq!(v["error"]["code"], "under_constrained");
    assert_eq!(v["job"]["constraints"][0]["kind"], "fixed");
    assert_eq!(v["job"]["loads"][0]["kind"], "force_on_faces");
    assert_eq!(v["job"]["geometry"]["faces"][1]["analytic"]["kind"], "cylinder");
    assert!(v["job"]["geometry"]["triangles"].is_array());
    assert_eq!(v["summary"]["worker_fingerprint"], "p2:0.1.0:abc1234:cd61ee70");
}

#[test]
fn every_stage_and_error_code_has_its_snake_case_name() {
    let stages = [
        (WireStage::Validating, "validating"),
        (WireStage::Meshing, "meshing"),
        (WireStage::Assembling, "assembling"),
        (WireStage::Solving, "solving"),
        (WireStage::RecoveringStress, "recovering_stress"),
        (WireStage::WritingResults, "writing_results"),
    ];
    for (stage, name) in stages {
        assert_eq!(serde_json::to_value(stage).expect("stage"), name);
    }
    let codes = [
        (WireErrorCode::ProtocolMismatch, "protocol_mismatch"),
        (WireErrorCode::UnknownFace, "unknown_face"),
        (WireErrorCode::EmptyBoundaryFace, "empty_boundary_face"),
        (WireErrorCode::UnderConstrained, "under_constrained"),
        (WireErrorCode::SingularMatrix, "singular_matrix"),
        (WireErrorCode::MeshQuality, "mesh_quality"),
        (WireErrorCode::LimitExceeded, "limit_exceeded"),
        (WireErrorCode::InvalidInput, "invalid_input"),
        (WireErrorCode::Cancelled, "cancelled"),
        (WireErrorCode::Internal, "internal"),
    ];
    for (code, name) in codes {
        assert_eq!(serde_json::to_value(code).expect("code"), name);
    }
}

#[test]
fn optional_fields_are_omitted_and_defaulted() {
    let bare = WireError {
        protocol_version: PROTOCOL_VERSION,
        code: WireErrorCode::Internal,
        message: "boom".into(),
        owner: None,
        hint: None,
        free_motions: Vec::new(),
    };
    let text = serde_json::to_string(&bare).expect("serializes");
    assert_eq!(text, r#"{"protocol_version":2,"code":"internal","message":"boom"}"#);
    assert_eq!(serde_json::from_str::<WireError>(&text).expect("parses"), bare);

    let p = WireProgress { stage: WireStage::Meshing, message: "Meshing".into(), fraction: None };
    assert_eq!(serde_json::to_string(&p).expect("progress"), r#"{"stage":"meshing","message":"Meshing"}"#);

    let limits: WireLimits = serde_json::from_str("{}").expect("empty limits");
    assert_eq!(limits, WireLimits::default());
}

#[test]
fn v1_summary_without_new_fields_still_reads() {
    let mut v = serde_json::to_value(golden_bundle().summary).expect("summary");
    let obj = v.as_object_mut().expect("object");
    obj.remove("surface_max_von_mises_pa");
    obj.remove("stress_is_nodal_averaged");
    obj.remove("worker_fingerprint");
    let s: WireResultSummary = serde_json::from_value(v).expect("old summary parses");
    assert_eq!(s.surface_max_von_mises_pa, 0.0);
    assert!(!s.stress_is_nodal_averaged);
    assert!(s.worker_fingerprint.is_empty());
}
