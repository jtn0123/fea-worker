//! Protocol golden fixture (currently v4; filename kept as `protocol_v3_golden.json` for
//! downstream fixture-path compatibility): SolidCraft (`fx-fea-types`) mirrors these bytes
//! exactly.
//!
//! Regenerate after an intentional protocol change (and bump [`PROTOCOL_VERSION`]) with
//! `FX_UPDATE_GOLDEN=1 cargo test -p fx-sim-wire --test protocol_v3`, then copy the fixture to
//! SolidCraft's `crates/fx-fea-types/tests/fixtures/`.
//!
//! v2 -> v3: version bump (`protocol_version` 2 -> 3, worker fingerprint `p2:` -> `p3:`).
//! v3 -> v4: version bump (`protocol_version` 3 -> 4, worker fingerprint `p3:` -> `p4:`) and
//! `worker_info.capabilities` advertising [`WORKER_CAPABILITIES`].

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

const GOLDEN_PATH: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/protocol_v3_golden.json");

fn golden_bundle() -> GoldenBundle {
    let worker_info = WireWorkerInfo {
        protocol_version: PROTOCOL_VERSION,
        worker_version: "0.1.0".into(),
        worker_git_rev: "abc1234".into(),
        fieldcraft_rev: FIELDCRAFT_REV.into(),
        capabilities: WORKER_CAPABILITIES.iter().map(|c| (*c).into()).collect(),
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
                    analytic: Some(WireAnalyticSurface::Cylinder { origin_m: [0.0, 0.0, 0.0], axis: [0.0, 0.0, 1.0], radius_m: 0.02 }),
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
            conductivity_w_m_k: None,
            thermal_expansion_1_k: None,
            reference_temp_c: None,
            hardening_modulus_pa: None,
            specific_heat_j_kg_k: None,
        },
        mesh: WireMeshSettings {
            target_size_m: Some(0.002),
            quadratic: true,
            max_tets: 500_000,
            layers_through_thickness: None,
            local_sizes: Vec::new(),
        },
        constraints: vec![
            WireConstraint::Fixed { name: "Fixed 1".into(), face_refs: Vec::new(), face_names: vec!["Face_Base".into()] },
            WireConstraint::Displacement {
                name: "Roller 1".into(),
                face_refs: Vec::new(),
                face_names: vec!["Face_Back".into()],
                values_m: [Some(0.0), None, None],
            },
        ],
        loads: vec![
            WireLoad::ForceOnFaces {
                name: "Force 1".into(),
                face_refs: Vec::new(),
                face_names: vec!["Face_Side".into()],
                force_n: [0.0, -100.0, 0.0],
            },
            WireLoad::Pressure { name: "Pressure 1".into(), face_refs: Vec::new(), face_names: vec!["Face_Slope".into()], pressure_pa: 1e6 },
            WireLoad::Gravity { name: "Gravity".into(), acceleration_m_s2: [0.0, 0.0, -9.80665] },
        ],
        limits: WireLimits { max_threads: Some(4), max_dofs: Some(2_000_000), max_factor_entries: Some(400_000_000) },
        export_volume_vtu: false,
        analysis: WireAnalysisType::Static,
        bodies: Vec::new(),
        ties: Vec::new(),
        contacts: Vec::new(),
        fatigue: None,
        shell: None,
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
        notes: Vec::new(),
        surface_field_file: Some("surface_field.bin".into()),
        surface_max_von_mises_pa: 10e6,
        stress_is_nodal_averaged: true,
        worker_fingerprint: worker_info.cache_fingerprint(),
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
    let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(GOLDEN_PATH).expect("fixture")).expect("json");
    assert_eq!(v["worker_info"]["protocol_version"], 4);
    assert_eq!(v["worker_info"]["capabilities"], serde_json::json!(WORKER_CAPABILITIES));
    assert_eq!(v["progress"]["stage"], "solving");
    assert_eq!(v["error"]["code"], "under_constrained");
    assert_eq!(v["job"]["constraints"][0]["kind"], "fixed");
    assert_eq!(v["job"]["loads"][0]["kind"], "force_on_faces");
    assert_eq!(v["job"]["geometry"]["faces"][1]["analytic"]["kind"], "cylinder");
    assert!(v["job"]["geometry"]["triangles"].is_array());
    assert_eq!(v["summary"]["worker_fingerprint"], "p4:0.1.0:abc1234:cd61ee70");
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
    assert_eq!(text, r#"{"protocol_version":4,"code":"internal","message":"boom"}"#);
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

/// v3: a job field this build does not know is refused, never dropped. A stale worker that
/// silently ignored a newer `shell`, `contacts` or analysis setting would solve a different
/// study and report success. Summaries and errors (worker -> app) stay lenient.
#[test]
fn a_job_with_an_unknown_field_is_refused_at_every_level() {
    let job = serde_json::to_value(golden_bundle().job).expect("job");
    let refused = |edit: &dyn Fn(&mut serde_json::Value), field: &str| {
        let mut v = job.clone();
        edit(&mut v);
        let err = serde_json::from_value::<WireJob>(v).expect_err("unknown field must be refused").to_string();
        assert!(err.contains("unknown field") && err.contains(field), "{field}: {err}");
    };
    refused(&|v| v["shell_from_the_future"] = 1.into(), "shell_from_the_future");
    refused(&|v| v["geometry"]["sheen"] = 1.into(), "sheen");
    refused(&|v| v["geometry"]["faces"][0]["colour"] = "red".into(), "colour");
    refused(&|v| v["geometry"]["faces"][0]["analytic"]["tilt"] = 1.into(), "tilt");
    refused(&|v| v["material"]["creep"] = 1.into(), "creep");
    refused(&|v| v["mesh"]["adaptive"] = true.into(), "adaptive");
    refused(&|v| v["limits"]["max_gpus"] = 1.into(), "max_gpus");
    refused(&|v| v["constraints"][0]["stiffness"] = 1.into(), "stiffness");
    refused(&|v| v["loads"][0]["ramp"] = 1.into(), "ramp");
    refused(&|v| v["analysis"] = serde_json::json!({"kind": "modal", "modes": 3, "damping": 0.02}), "damping");
    refused(
        &|v| {
            v["contacts"] = serde_json::json!([{"name": "C", "main": [], "secondary": [], "friction": 0.1, "adhesion": 1.0}]);
        },
        "adhesion",
    );
    // An analysis kind this build does not know is refused as well.
    let mut v = job.clone();
    v["analysis"] = serde_json::json!({"kind": "acoustics"});
    let err = serde_json::from_value::<WireJob>(v).expect_err("unknown kind").to_string();
    assert!(err.contains("unknown variant"), "{err}");
    // The suggest-ties request is a job too.
    let err = serde_json::from_str::<WireSuggestTiesRequest>(r#"{"protocol_version":4,"bodies":[],"tolerance_m":0.001,"angle":5}"#)
        .expect_err("unknown field")
        .to_string();
    assert!(err.contains("unknown field `angle`"), "{err}");
    // The golden job itself still parses: deny_unknown_fields refuses only what is unknown.
    assert_eq!(serde_json::from_value::<WireJob>(job).expect("golden job"), golden_bundle().job);
    // Worker output stays lenient, so an older app can still read a newer summary.
    let mut summary = serde_json::to_value(golden_bundle().summary).expect("summary");
    summary["field_from_the_future"] = 1.into();
    assert!(serde_json::from_value::<WireResultSummary>(summary).is_ok());
}

/// Phase 2C additions: every new support, load and mesh control round-trips, uses its frozen
/// snake_case tag, and leaves unset optional fields out (so Phase 2B requests stay byte-identical).
#[test]
fn phase_2c_supports_loads_and_mesh_controls_round_trip() {
    let mut job = golden_bundle().job;
    job.job_id = "job-2c".into();
    job.mesh.layers_through_thickness = Some(2.0);
    job.mesh.local_sizes = vec![WireLocalMeshSize {
        name: "Fillet refinement".into(),
        face_refs: Vec::new(),
        face_names: vec!["Face_Side".into(), "Face_Slope".into()],
        target_size_m: 0.0005,
    }];
    job.constraints = vec![
        WireConstraint::Frictionless { name: "Slide 1".into(), face_refs: Vec::new(), face_names: vec!["Face_Back".into()] },
        WireConstraint::Symmetry { name: "Mirror inferred".into(), face_refs: Vec::new(), face_names: vec!["Face_Base".into()], normal: None },
        WireConstraint::Symmetry {
            name: "Mirror given".into(),
            face_refs: Vec::new(),
            face_names: vec!["Face_Back".into()],
            normal: Some([-1.0, 0.0, 0.0]),
        },
        WireConstraint::Cylindrical {
            name: "Pin inferred".into(),
            face_refs: Vec::new(),
            face_names: vec!["Face_Side".into()],
            origin_m: None,
            axis: None,
            radial_m: Some(0.0),
            axial_m: None,
            tangential_m: None,
        },
        WireConstraint::Cylindrical {
            name: "Pin given".into(),
            face_refs: Vec::new(),
            face_names: vec!["Face_Side".into()],
            origin_m: Some([0.0, 0.0, 0.0]),
            axis: Some([0.0, 0.0, 1.0]),
            radial_m: Some(0.0),
            axial_m: Some(1e-5),
            tangential_m: Some(0.0),
        },
    ];
    job.loads = vec![
        WireLoad::RemoteLoad {
            name: "Torque".into(),
            face_refs: Vec::new(),
            face_names: vec!["Face_Base".into()],
            point_m: None,
            force_n: [0.0; 3],
            moment_n_m: [0.0, 0.0, 10.0],
        },
        WireLoad::RemoteLoad {
            name: "Lever".into(),
            face_refs: Vec::new(),
            face_names: vec!["Face_Back".into()],
            point_m: Some([0.1, 0.0, 0.0]),
            force_n: [0.0, -50.0, 0.0],
            moment_n_m: [0.0; 3],
        },
        WireLoad::BearingLoad {
            name: "Shaft".into(),
            face_refs: Vec::new(),
            face_names: vec!["Face_Side".into()],
            origin_m: None,
            axis: None,
            force_n: [1000.0, 0.0, 0.0],
        },
        WireLoad::BearingLoad {
            name: "Shaft given".into(),
            face_refs: Vec::new(),
            face_names: vec!["Face_Side".into()],
            origin_m: Some([0.0; 3]),
            axis: Some([0.0, 0.0, 1.0]),
            force_n: [0.0, 1000.0, 0.0],
        },
        WireLoad::Centrifugal { name: "Spin".into(), angular_velocity_rad_s: 314.159, point_m: [0.0; 3], axis: [0.0, 0.0, 1.0] },
    ];

    let text = serde_json::to_string_pretty(&job).expect("serializes");
    let parsed: WireJob = serde_json::from_str(&text).expect("parses");
    assert_eq!(parsed, job);
    assert_eq!(serde_json::to_string_pretty(&parsed).expect("re-serializes"), text);

    let v: serde_json::Value = serde_json::from_str(&text).expect("json");
    let kinds =
        |key: &str| -> Vec<String> { v[key].as_array().expect("array").iter().map(|x| x["kind"].as_str().unwrap_or_default().to_string()).collect() };
    assert_eq!(kinds("constraints"), ["frictionless", "symmetry", "symmetry", "cylindrical", "cylindrical"]);
    assert_eq!(kinds("loads"), ["remote_load", "remote_load", "bearing_load", "bearing_load", "centrifugal"]);
    assert_eq!(v["mesh"]["layers_through_thickness"], 2.0);
    assert_eq!(v["mesh"]["local_sizes"][0]["target_size_m"], 0.0005);
    // Unset options are left out.
    let inferred_pin = v["constraints"][3].as_object().expect("pin");
    for key in ["origin_m", "axis", "axial_m", "tangential_m"] {
        assert!(!inferred_pin.contains_key(key), "{key} serialized although unset");
    }
    assert!(!v["constraints"][1].as_object().expect("sym").contains_key("normal"));
    assert!(!v["loads"][0].as_object().expect("remote").contains_key("point_m"));
    assert!(!v["loads"][2].as_object().expect("bearing").contains_key("axis"));

    // Minimal hand-written forms default their optional fields.
    let remote: WireLoad = serde_json::from_str(r#"{"kind":"remote_load","name":"T","face_names":["F"],"moment_n_m":[0,0,1]}"#).expect("remote");
    assert_eq!(
        remote,
        WireLoad::RemoteLoad {
            name: "T".into(),
            face_refs: Vec::new(),
            face_names: vec!["F".into()],
            point_m: None,
            force_n: [0.0; 3],
            moment_n_m: [0.0, 0.0, 1.0]
        }
    );
    let pin: WireConstraint = serde_json::from_str(r#"{"kind":"cylindrical","name":"P","face_names":["F"],"radial_m":0.0}"#).expect("pin");
    assert_eq!(pin.name(), "P");
    assert_eq!(pin.face_names(), ["F".to_string()]);
    let mesh: WireMeshSettings = serde_json::from_str(r#"{"target_size_m":null}"#).expect("mesh");
    assert_eq!(mesh.layers_through_thickness, None);
    assert!(mesh.local_sizes.is_empty());

    // A Phase 2B mesh block (no new fields) serializes exactly as before.
    let old =
        WireMeshSettings { target_size_m: Some(0.002), quadratic: true, max_tets: 500_000, layers_through_thickness: None, local_sizes: Vec::new() };
    assert_eq!(serde_json::to_string(&old).expect("mesh"), r#"{"target_size_m":0.002,"quadratic":true,"max_tets":500000}"#);
}

/// Phase 2D additions: mesh quality, stress-jump stats and the volume VTU flag round-trip, and
/// leave Phase 2C requests and summaries byte-identical when unset.
#[test]
fn phase_2d_mesh_quality_and_stress_jump_round_trip() {
    let quality = WireMeshQuality {
        min_scaled_jacobian: 0.328,
        mean_scaled_jacobian: 0.71,
        min_dihedral_deg: 18.5,
        max_dihedral_deg: 151.25,
        min_radius_ratio: 0.42,
        sliver_count: 0,
        inadmissible_count: 0,
        jacobian_bins: [0, 0, 3, 41, 276],
    };
    let jump = WireStressJumpStats {
        max_jump_pa: 1.25e6,
        max_jump_rel: 0.125,
        rms_jump_rel: 0.031,
        max_jump_pos_m: [0.0, 0.005, 0.01],
        max_jump_faces: vec!["Face_Base".into(), "Face_Side".into()],
        max_unaveraged_von_mises_pa: 10.75e6,
    };
    for (q, j) in [(quality.clone(), jump.clone()), (quality.clone(), WireStressJumpStats { max_jump_faces: Vec::new(), ..jump.clone() })] {
        let text = serde_json::to_string_pretty(&q).expect("quality");
        assert_eq!(serde_json::from_str::<WireMeshQuality>(&text).expect("quality parses"), q);
        let text = serde_json::to_string_pretty(&j).expect("jump");
        let parsed: WireStressJumpStats = serde_json::from_str(&text).expect("jump parses");
        assert_eq!(parsed, j);
        assert_eq!(serde_json::to_string_pretty(&parsed).expect("re-serializes"), text);
        assert_eq!(text.contains("max_jump_faces"), !j.max_jump_faces.is_empty());
    }
    let v = serde_json::to_value(&quality).expect("quality");
    assert_eq!(v["jacobian_bins"], serde_json::json!([0, 0, 3, 41, 276]));

    // A summary carrying every Phase 2D field round-trips byte for byte.
    let mut summary = golden_bundle().summary;
    summary.mesh_quality = Some(quality);
    summary.stress_jump = Some(jump);
    summary.volume_vtu_file = Some("mesh.vtu".into());
    let text = serde_json::to_string_pretty(&summary).expect("summary");
    let parsed: WireResultSummary = serde_json::from_str(&text).expect("summary parses");
    assert_eq!(parsed, summary);
    assert_eq!(serde_json::to_string_pretty(&parsed).expect("re-serializes"), text);
    let v: serde_json::Value = serde_json::from_str(&text).expect("json");
    assert_eq!(v["volume_vtu_file"], "mesh.vtu");
    assert_eq!(v["stress_jump"]["max_jump_faces"][1], "Face_Side");

    // Unset, the new summary fields are left out and default back to `None`.
    let bare = golden_bundle().summary;
    let v = serde_json::to_value(&bare).expect("summary");
    for key in ["mesh_quality", "stress_jump", "volume_vtu_file"] {
        assert!(!v.as_object().expect("object").contains_key(key), "{key} serialized although unset");
    }
    assert_eq!(serde_json::from_value::<WireResultSummary>(v).expect("parses"), bare);

    // The volume export flag is omitted when false and read back when true.
    let mut job = golden_bundle().job;
    assert!(!serde_json::to_value(&job).expect("job").as_object().expect("object").contains_key("export_volume_vtu"));
    job.export_volume_vtu = true;
    let v = serde_json::to_value(&job).expect("job");
    assert_eq!(v["export_volume_vtu"], true);
    assert_eq!(serde_json::from_value::<WireJob>(v).expect("job parses"), job);
}

/// Phase 3A additions: a modal job and a modal summary round-trip byte for byte, static jobs and
/// summaries stay byte-identical (no `analysis` or `modal` key), and the defaults fill in.
#[test]
fn phase_3a_modal_job_and_summary_round_trip() {
    // A static job leaves `analysis` out entirely.
    let job = golden_bundle().job;
    assert_eq!(job.analysis, WireAnalysisType::Static);
    assert!(WireAnalysisType::default().is_static());
    let v = serde_json::to_value(&job).expect("job");
    assert!(!v.as_object().expect("object").contains_key("analysis"), "static analysis serialized");

    // A modal job round-trips with its frozen tag and optional bounds.
    for analysis in [
        WireAnalysisType::Modal { modes: 10, min_hz: Some(5.0), max_hz: Some(2500.0) },
        WireAnalysisType::Modal { modes: 6, min_hz: None, max_hz: None },
    ] {
        let mut job = golden_bundle().job;
        job.analysis = analysis.clone();
        assert!(!job.analysis.is_static());
        let text = serde_json::to_string_pretty(&job).expect("modal job");
        let parsed: WireJob = serde_json::from_str(&text).expect("modal job parses");
        assert_eq!(parsed, job);
        assert_eq!(serde_json::to_string_pretty(&parsed).expect("re-serializes"), text);
        let v: serde_json::Value = serde_json::from_str(&text).expect("json");
        assert_eq!(v["analysis"]["kind"], "modal");
        let WireAnalysisType::Modal { min_hz, max_hz, .. } = analysis else { unreachable!() };
        let a = v["analysis"].as_object().expect("analysis object");
        assert_eq!(a.contains_key("min_hz"), min_hz.is_some());
        assert_eq!(a.contains_key("max_hz"), max_hz.is_some());
    }

    // `modes` defaults to 6; an explicit static tag reads back as static.
    let mut v = serde_json::to_value(golden_bundle().job).expect("job");
    v["analysis"] = serde_json::json!({ "kind": "modal" });
    let parsed: WireJob = serde_json::from_value(v.clone()).expect("bare modal parses");
    assert_eq!(parsed.analysis, WireAnalysisType::Modal { modes: 6, min_hz: None, max_hz: None });
    v["analysis"] = serde_json::json!({ "kind": "static" });
    assert_eq!(serde_json::from_value::<WireJob>(v).expect("static parses").analysis, WireAnalysisType::Static);

    // A modal summary round-trips byte for byte.
    let rigid = WireModeInfo {
        mode_number: 1,
        frequency_hz: 0.0,
        eigenvalue: -1.5e-7,
        is_rigid_body: true,
        participation: [0.0886, 0.0, 0.0],
        effective_mass_kg: [0.00785, 0.0, 0.0],
        effective_mass_ratio: [1.0, 0.0, 0.0],
        rotation_participation: [0.0, 0.0, 0.0],
        rotation_effective_mass: [0.0, 0.0, 0.0],
    };
    let bending = WireModeInfo {
        mode_number: 7,
        frequency_hz: 1299.25,
        eigenvalue: 6.664e7,
        is_rigid_body: false,
        participation: [0.0, 1.25e-9, 0.0],
        effective_mass_kg: [0.0, 1.5625e-18, 0.0],
        effective_mass_ratio: [0.0, 1.99e-16, 0.0],
        rotation_participation: [0.0, 0.0, 2.5e-5],
        rotation_effective_mass: [0.0, 0.0, 6.25e-10],
    };
    let modal = WireModalSummary {
        total_mass_kg: 0.157,
        total_mass_axis_kg: [0.157, 0.157, 0.157],
        center_of_mass_m: [0.1, 0.005, 0.005],
        modes: vec![rigid.clone(), bending],
        cumulative_mass_ratio: [1.0, 0.0, 0.0],
        rigid_body_mode_count: 1,
    };
    let mut summary = golden_bundle().summary;
    summary.modal = Some(modal.clone());
    let text = serde_json::to_string_pretty(&summary).expect("summary");
    let parsed: WireResultSummary = serde_json::from_str(&text).expect("modal summary parses");
    assert_eq!(parsed, summary);
    assert_eq!(serde_json::to_string_pretty(&parsed).expect("re-serializes"), text);
    let v: serde_json::Value = serde_json::from_str(&text).expect("json");
    assert_eq!(v["modal"]["modes"][1]["mode_number"], 7);
    assert_eq!(v["modal"]["modes"][0]["is_rigid_body"], true);
    assert_eq!(v["modal"]["rigid_body_mode_count"], 1);

    // The `#[serde(default)]` mode fields may be left out by an older writer.
    let mut m = serde_json::to_value(&rigid).expect("mode");
    for key in ["is_rigid_body", "rotation_participation", "rotation_effective_mass"] {
        m.as_object_mut().expect("object").remove(key);
    }
    let read: WireModeInfo = serde_json::from_value(m).expect("mode parses without defaults");
    assert!(!read.is_rigid_body);
    assert_eq!(read.rotation_effective_mass, [0.0; 3]);

    // A static summary leaves `modal` out.
    let v = serde_json::to_value(golden_bundle().summary).expect("summary");
    assert!(!v.as_object().expect("object").contains_key("modal"), "modal serialized although unset");
}

/// The multi-frame accessor returns every mode frame and `None` past the end.
#[test]
fn surface_field_frame_accessor_indexes_modal_frames() {
    let frame = |label: &str| SurfaceFrame {
        label: label.into(),
        displacements_m: vec![[0.0, 0.0, 1.0]],
        max_displacement_m: 1.0,
        fields: Vec::new(),
        ..SurfaceFrame::default()
    };
    let field = WireSurfaceField {
        positions_m: vec![[0.0; 3]],
        tri_indices: Vec::new(),
        tri_face: Vec::new(),
        face_names: Vec::new(),
        element_edges: Vec::new(),
        frames: vec![frame("Mode 1 (204.12 Hz)"), frame("Mode 2 (204.12 Hz)")],
    };
    assert_eq!(field.frame(0).map(|f| f.label.as_str()), Some("Mode 1 (204.12 Hz)"));
    assert_eq!(field.frame(1).map(|f| f.label.as_str()), Some("Mode 2 (204.12 Hz)"));
    assert!(field.frame(2).is_none());
    assert_eq!(field.frame(0), field.frame0());
    let bytes = field.to_bytes().expect("encode");
    assert_eq!(WireSurfaceField::from_bytes(&bytes).expect("decode"), field);
}

/// Phase 3B additions: a buckling job and a buckling summary round-trip byte for byte, the
/// defaults fill in, and static jobs and summaries stay byte-identical (no `buckling` key).
#[test]
fn phase_3b_buckle_job_and_summary_round_trip() {
    // A buckling job round-trips with its frozen tag and optional shift.
    for analysis in [WireAnalysisType::Buckle { modes: 8, shift: Some(2.5) }, WireAnalysisType::Buckle { modes: 4, shift: None }] {
        let mut job = golden_bundle().job;
        job.analysis = analysis.clone();
        assert!(!job.analysis.is_static());
        let text = serde_json::to_string_pretty(&job).expect("buckle job");
        let parsed: WireJob = serde_json::from_str(&text).expect("buckle job parses");
        assert_eq!(parsed, job);
        assert_eq!(serde_json::to_string_pretty(&parsed).expect("re-serializes"), text);
        let v: serde_json::Value = serde_json::from_str(&text).expect("json");
        assert_eq!(v["analysis"]["kind"], "buckle");
        let WireAnalysisType::Buckle { modes, shift } = analysis else { unreachable!() };
        assert_eq!(v["analysis"]["modes"], modes);
        assert_eq!(v["analysis"].as_object().expect("analysis object").contains_key("shift"), shift.is_some());
    }

    // `modes` defaults to 4 and `shift` to none.
    let mut v = serde_json::to_value(golden_bundle().job).expect("job");
    v["analysis"] = serde_json::json!({ "kind": "buckle" });
    let parsed: WireJob = serde_json::from_value(v).expect("bare buckle parses");
    assert_eq!(parsed.analysis, WireAnalysisType::Buckle { modes: 4, shift: None });

    // A buckling summary round-trips byte for byte, every optional field set.
    let full = WireBucklingSummary {
        modes: vec![WireBuckleModeInfo { mode_number: 1, load_factor: 10.2915 }, WireBuckleModeInfo { mode_number: 2, load_factor: 10.2917 }],
        negative_load_factors: vec![-10.2915, -10.2917],
        shift: Some(5.0),
        below_shift: Some(0),
        conservative_warning: "Linear eigenvalue buckling is an upper bound.".into(),
    };
    let mut summary = golden_bundle().summary;
    summary.buckling = Some(full.clone());
    let text = serde_json::to_string_pretty(&summary).expect("summary");
    let parsed: WireResultSummary = serde_json::from_str(&text).expect("buckling summary parses");
    assert_eq!(parsed, summary);
    assert_eq!(serde_json::to_string_pretty(&parsed).expect("re-serializes"), text);
    let v: serde_json::Value = serde_json::from_str(&text).expect("json");
    assert_eq!(v["buckling"]["modes"][1]["mode_number"], 2);
    assert_eq!(v["buckling"]["modes"][0]["load_factor"], 10.2915);
    assert_eq!(v["buckling"]["negative_load_factors"][0], -10.2915);
    assert_eq!(v["buckling"]["shift"], 5.0);
    assert_eq!(v["buckling"]["below_shift"], 0);

    // Empty negatives and no shift are left out, and an older writer may leave them out.
    let bare = WireBucklingSummary { negative_load_factors: Vec::new(), shift: None, below_shift: None, ..full };
    let v = serde_json::to_value(&bare).expect("bare");
    let keys: Vec<&str> = v.as_object().expect("object").keys().map(String::as_str).collect();
    assert_eq!(keys, ["conservative_warning", "modes"]);
    assert_eq!(serde_json::from_value::<WireBucklingSummary>(v).expect("bare parses"), bare);

    // A static summary leaves `buckling` out.
    let v = serde_json::to_value(golden_bundle().summary).expect("summary");
    assert!(!v.as_object().expect("object").contains_key("buckling"), "buckling serialized although unset");
}

#[test]
fn phase_3c_bodies_ties_face_refs_and_suggestions_round_trip() {
    let fr = |body: u32, face: &str| WireFaceRef { body, face: face.into() };
    let base = golden_bundle();

    // A two-body job with a tie, body-qualified supports, loads and a local size, round-trips
    // byte for byte.
    let mut job = base.job.clone();
    let mut second = WireBody { id: "Lid".into(), geometry: job.geometry.clone(), material: job.material.clone(), mesh: None, shell: None };
    second.material.name = "Aluminium".into();
    let first =
        WireBody { id: "Base".into(), geometry: job.geometry.clone(), material: job.material.clone(), mesh: Some(job.mesh.clone()), shell: None };
    job.bodies = vec![first, second];
    job.ties = vec![
        WireTie { name: "Glue".into(), main: vec![fr(1, "Face_Base")], secondary: vec![fr(0, "Face_Back")], position_tolerance_m: Some(1e-4) },
        WireTie { name: "Side".into(), main: vec![fr(0, "Face_Side")], secondary: vec![fr(1, "Face_Side")], position_tolerance_m: None },
    ];
    job.constraints = vec![WireConstraint::Fixed { name: "Clamp".into(), face_refs: vec![fr(0, "Face_Base")], face_names: Vec::new() }];
    job.loads = vec![
        WireLoad::ForceOnFaces { name: "Push".into(), face_refs: vec![fr(1, "Face_Slope")], face_names: Vec::new(), force_n: [0.0, 0.0, -5.0] },
        WireLoad::Pressure {
            name: "Squeeze".into(),
            face_refs: vec![fr(1, "Face_Back"), fr(0, "Face_Slope")],
            face_names: Vec::new(),
            pressure_pa: 1e5,
        },
    ];
    job.mesh.local_sizes =
        vec![WireLocalMeshSize { name: "Fine".into(), face_names: Vec::new(), face_refs: vec![fr(1, "Face_Side")], target_size_m: 0.001 }];
    let text = serde_json::to_string_pretty(&job).expect("assembly job");
    let parsed: WireJob = serde_json::from_str(&text).expect("assembly job parses");
    assert_eq!(parsed, job);
    assert_eq!(serde_json::to_string_pretty(&parsed).expect("re-serializes"), text);
    let v: serde_json::Value = serde_json::from_str(&text).expect("json");
    assert_eq!(v["bodies"][1]["id"], "Lid");
    assert!(!v["bodies"][1].as_object().expect("body").contains_key("mesh"), "absent body mesh serialized");
    assert_eq!(v["ties"][0]["main"][0]["body"], 1);
    assert_eq!(v["ties"][0]["position_tolerance_m"], 1e-4);
    assert!(!v["ties"][1].as_object().expect("tie").contains_key("position_tolerance_m"));
    assert_eq!(v["constraints"][0]["face_refs"][0]["face"], "Face_Base");
    assert_eq!(v["loads"][1]["face_refs"][1]["body"], 0);

    // Face references resolve: explicit refs win, bare names are body 0.
    assert_eq!(job.constraints[0].resolved_face_refs(), vec![fr(0, "Face_Base")]);
    let legacy = WireConstraint::Fixed { name: "Old".into(), face_refs: Vec::new(), face_names: vec!["Face_Back".into()] };
    assert_eq!(legacy.resolved_face_refs(), vec![fr(0, "Face_Back")]);
    assert_eq!(job.loads[1].resolved_face_refs(), vec![fr(1, "Face_Back"), fr(0, "Face_Slope")]);
    assert_eq!(job.mesh.local_sizes[0].resolved_face_refs(), vec![fr(1, "Face_Side")]);

    // A single-body job leaves every Phase 3C field out, and `face_names` may be left out by a
    // writer that sends only `face_refs`.
    let v = serde_json::to_value(&base.job).expect("single-body job");
    let o = v.as_object().expect("job object");
    assert!(!o.contains_key("bodies") && !o.contains_key("ties"));
    for c in v["constraints"].as_array().expect("constraints") {
        assert!(!c.as_object().expect("constraint").contains_key("face_refs"));
    }
    let only_refs = serde_json::json!({ "kind": "fixed", "name": "Clamp", "face_refs": [{ "body": 2, "face": "Top" }] });
    let parsed: WireConstraint = serde_json::from_value(only_refs).expect("face_refs only parses");
    assert_eq!(parsed.resolved_face_refs(), vec![fr(2, "Top")]);

    // Per-body summaries round-trip and are left out when empty.
    let mut summary = base.summary.clone();
    summary.body_summaries = vec![
        WireBodySummary {
            id: "Base".into(),
            node_count: 120,
            element_count: 40,
            max_displacement_m: 2.5e-6,
            max_von_mises_pa: 1e7,
            min_safety_factor: Some(25.0),
            min_temperature_c: None,
            max_temperature_c: None,
        },
        WireBodySummary {
            id: "Lid".into(),
            node_count: 80,
            element_count: 25,
            max_displacement_m: 9.6e-6,
            max_von_mises_pa: 1e7,
            min_safety_factor: None,
            min_temperature_c: None,
            max_temperature_c: None,
        },
    ];
    let text = serde_json::to_string_pretty(&summary).expect("summary");
    let parsed: WireResultSummary = serde_json::from_str(&text).expect("summary parses");
    assert_eq!(parsed, summary);
    assert_eq!(serde_json::to_string_pretty(&parsed).expect("re-serializes"), text);
    let v = serde_json::to_value(&base.summary).expect("summary");
    assert!(!v.as_object().expect("object").contains_key("body_summaries"));

    // The suggest-ties request (tolerance defaults to 0.1 mm) and response round-trip.
    let req = WireSuggestTiesRequest { protocol_version: PROTOCOL_VERSION, bodies: job.bodies.clone(), tolerance_m: 2e-4 };
    let text = serde_json::to_string(&req).expect("request");
    assert_eq!(serde_json::from_str::<WireSuggestTiesRequest>(&text).expect("request parses"), req);
    let mut v = serde_json::to_value(&req).expect("request");
    v.as_object_mut().expect("object").remove("tolerance_m");
    assert_eq!(serde_json::from_value::<WireSuggestTiesRequest>(v).expect("bare request").tolerance_m, 1e-4);
    let res = WireSuggestTiesResponse {
        protocol_version: PROTOCOL_VERSION,
        suggestions: vec![WireTieSuggestion {
            main: fr(1, "Face_Base"),
            secondary: fr(0, "Face_Back"),
            main_body_id: "Lid".into(),
            secondary_body_id: "Base".into(),
            gap_m: 0.0,
            overlap_area_m2: 5e-5,
            exact: true,
        }],
    };
    let text = serde_json::to_string_pretty(&res).expect("response");
    let parsed: WireSuggestTiesResponse = serde_json::from_str(&text).expect("response parses");
    assert_eq!(parsed, res);
    assert_eq!(serde_json::to_string_pretty(&parsed).expect("re-serializes"), text);
}

/// Phase 4C additions: the transient thermal and harmonic studies, the specific heat, and the
/// two new summary blocks round-trip, take their defaults, and stay out of older requests.
#[test]
fn phase_4c_transient_thermal_and_harmonic_round_trip() {
    // Both studies round-trip with their frozen tags.
    let transient = WireAnalysisType::TransientThermal { end_time_s: 120.0, dt_s: 2.0, initial_temp_c: 100.0, theta: 0.5 };
    let harmonic = WireAnalysisType::Harmonic { start_hz: 170.0, stop_hz: 250.0, points: 41, damping_ratio: 0.05, log_spacing: true };
    for (analysis, kind) in [(transient.clone(), "transient_thermal"), (harmonic.clone(), "harmonic")] {
        let mut job = golden_bundle().job;
        job.analysis = analysis;
        job.material.specific_heat_j_kg_k = Some(385.0);
        let text = serde_json::to_string_pretty(&job).expect("job");
        let parsed: WireJob = serde_json::from_str(&text).expect("job parses");
        assert_eq!(parsed, job);
        assert_eq!(serde_json::to_string_pretty(&parsed).expect("re-serializes"), text);
        let v: serde_json::Value = serde_json::from_str(&text).expect("json");
        assert_eq!(v["analysis"]["kind"], kind);
        assert_eq!(v["material"]["specific_heat_j_kg_k"], 385.0);
    }
    let v = serde_json::to_value(&transient).expect("transient");
    assert_eq!(v, serde_json::json!({ "kind": "transient_thermal", "end_time_s": 120.0, "dt_s": 2.0, "initial_temp_c": 100.0, "theta": 0.5 }));
    let v = serde_json::to_value(&harmonic).expect("harmonic");
    assert_eq!(
        v,
        serde_json::json!({ "kind": "harmonic", "start_hz": 170.0, "stop_hz": 250.0, "points": 41, "damping_ratio": 0.05, "log_spacing": true })
    );

    // Defaults: initial 20 °C, θ = 1 (backward Euler), 25 points, ζ = 0.02, linear spacing.
    let parsed: WireAnalysisType =
        serde_json::from_value(serde_json::json!({ "kind": "transient_thermal", "end_time_s": 10.0, "dt_s": 1.0 })).expect("bare transient");
    assert_eq!(parsed, WireAnalysisType::TransientThermal { end_time_s: 10.0, dt_s: 1.0, initial_temp_c: 20.0, theta: 1.0 });
    let parsed: WireAnalysisType =
        serde_json::from_value(serde_json::json!({ "kind": "harmonic", "start_hz": 10.0, "stop_hz": 100.0 })).expect("bare harmonic");
    assert_eq!(parsed, WireAnalysisType::Harmonic { start_hz: 10.0, stop_hz: 100.0, points: 25, damping_ratio: 0.02, log_spacing: false });
    assert_eq!((default_theta(), default_harmonic_points(), default_damping_ratio()), (1.0, 25, 0.02));
    // The end time, time step and frequencies have no defaults.
    assert!(serde_json::from_value::<WireAnalysisType>(serde_json::json!({ "kind": "transient_thermal", "dt_s": 1.0 })).is_err());
    assert!(serde_json::from_value::<WireAnalysisType>(serde_json::json!({ "kind": "harmonic", "start_hz": 1.0 })).is_err());

    // The helper truth table.
    let reference = WireAnalysisType::ThermalStress { reference_temp_c: 20.0 };
    let modal = WireAnalysisType::Modal { modes: 6, min_hz: None, max_hz: None };
    let buckle = WireAnalysisType::Buckle { modes: 4, shift: None };
    let nonlinear = WireAnalysisType::nonlinear_default();
    let table = [
        (&WireAnalysisType::Static, false, false, false, true),
        (&modal, false, false, false, true),
        (&buckle, false, false, false, true),
        (&WireAnalysisType::Thermal, false, false, true, false),
        (&reference, false, false, true, true),
        (&nonlinear, false, false, false, true),
        (&transient, true, false, true, false),
        (&harmonic, false, true, false, true),
    ];
    for (a, is_transient, is_harmonic, uses_thermal, uses_structural) in table {
        assert_eq!(a.is_transient_thermal(), is_transient, "{a:?}");
        assert_eq!(a.is_harmonic(), is_harmonic, "{a:?}");
        assert_eq!(a.uses_thermal(), uses_thermal, "{a:?}");
        assert_eq!(a.uses_structural(), uses_structural, "{a:?}");
        assert!(!(a.is_thermal() && (is_transient || is_harmonic)));
    }

    // A material without a specific heat, and a summary without the new blocks, leave them out.
    let base = golden_bundle();
    let v = serde_json::to_value(&base.job).expect("job");
    assert!(!v["material"].as_object().expect("material").contains_key("specific_heat_j_kg_k"));
    let v = serde_json::to_value(&base.summary).expect("summary");
    let obj = v.as_object().expect("summary");
    assert!(!obj.contains_key("transient_thermal") && !obj.contains_key("harmonic"));

    // Both summary blocks round-trip byte for byte.
    let mut summary = base.summary;
    summary.transient_thermal = Some(WireTransientThermalSummary {
        end_time_s: 120.0,
        dt_s: 2.0,
        initial_temp_c: 100.0,
        step_count: 60,
        min_temperature_c: 48.17,
        max_temperature_c: 48.18,
        history: vec![
            WireTimeTempPoint { time_s: 0.0, min_temperature_c: 100.0, max_temperature_c: 100.0 },
            WireTimeTempPoint { time_s: 2.0, min_temperature_c: 98.6, max_temperature_c: 98.7 },
        ],
        actual_dt_s: None,
        overall_min_temperature_c: None,
        overall_max_temperature_c: None,
    });
    summary.harmonic = Some(WireHarmonicSummary {
        start_hz: 170.0,
        stop_hz: 250.0,
        damping_ratio: 0.05,
        peak_frequency_hz: 204.0,
        peak_amplitude_m: 2.6e-5,
        sweep: vec![
            WireHarmonicPoint { frequency_hz: 170.0, max_amplitude_m: 8.1e-6, phase_deg: -2.3 },
            WireHarmonicPoint { frequency_hz: 204.0, max_amplitude_m: 2.6e-5, phase_deg: -90.0 },
        ],
    });
    let text = serde_json::to_string_pretty(&summary).expect("summary");
    let parsed: WireResultSummary = serde_json::from_str(&text).expect("summary parses");
    assert_eq!(parsed, summary);
    assert_eq!(serde_json::to_string_pretty(&parsed).expect("re-serializes"), text);
    let v: serde_json::Value = serde_json::from_str(&text).expect("json");
    assert_eq!(v["transient_thermal"]["step_count"], 60);
    assert_eq!(v["transient_thermal"]["history"][1]["time_s"], 2.0);
    assert_eq!(v["harmonic"]["peak_frequency_hz"], 204.0);
    assert_eq!(v["harmonic"]["sweep"][1]["phase_deg"], -90.0);
}

/// Phase 5C additions: the fatigue settings and summary, and the shell section on a job and on a
/// body, round-trip, take their defaults, and stay out of older requests and summaries.
#[test]
fn phase_5c_fatigue_and_shell_round_trip() {
    let base = golden_bundle();
    // Absent blocks are left out entirely, so older requests and summaries stay byte-identical.
    let v = serde_json::to_value(&base.job).expect("job");
    let obj = v.as_object().expect("job object");
    assert!(!obj.contains_key("fatigue") && !obj.contains_key("shell"));
    let v = serde_json::to_value(&base.summary).expect("summary");
    let obj = v.as_object().expect("summary object");
    assert!(!obj.contains_key("fatigue") && !obj.contains_key("volume_field_file"));

    // The fatigue settings and the job-level shell round-trip byte for byte.
    let mut job = base.job.clone();
    job.fatigue = Some(WireFatigueConfig {
        load_ratio: 0.0,
        ultimate_pa: 500e6,
        endurance_pa: 200e6,
        endurance_cycles: 1e6,
        design_cycles: 2e5,
        mean_stress: WireMeanStressCorrection::Gerber,
        sn_curve: vec![WireSnPoint { cycles: 1e4, amplitude_pa: 400e6 }, WireSnPoint { cycles: 1e6, amplitude_pa: 220e6 }],
        scatter: Some(WireFatigueScatter { log_life_sd: 0.2, survival_percent: 97.7, tests: Some(12) }),
        notch_material: Some(WireNotchMaterial::AluminiumHeatTreated),
    });
    job.shell = Some(WireShellSection { face_names: vec!["F1:+z".into()], thickness_m: 0.001, offset: 0.25 });
    let text = serde_json::to_string_pretty(&job).expect("job");
    let parsed: WireJob = serde_json::from_str(&text).expect("job parses");
    assert_eq!(parsed, job);
    assert_eq!(serde_json::to_string_pretty(&parsed).expect("re-serializes"), text);
    let v: serde_json::Value = serde_json::from_str(&text).expect("json");
    assert_eq!(v["fatigue"]["mean_stress"], "gerber");
    assert_eq!(v["shell"]["face_names"][0], "F1:+z");

    // Defaults: R = -1, N_e = N_design = 1e6, Goodman; a shell on every face at the mid-surface.
    let bare: WireFatigueConfig = serde_json::from_value(serde_json::json!({ "ultimate_pa": 500e6, "endurance_pa": 200e6 })).expect("bare fatigue");
    assert_eq!(
        bare,
        WireFatigueConfig {
            load_ratio: -1.0,
            ultimate_pa: 500e6,
            endurance_pa: 200e6,
            endurance_cycles: 1e6,
            design_cycles: 1e6,
            mean_stress: WireMeanStressCorrection::Goodman,
            sn_curve: Vec::new(),
            scatter: None,
            notch_material: None,
        }
    );
    // Settings without a measured curve, scatter or notch material are written as an older worker expects them.
    let written = serde_json::to_value(&bare).expect("fatigue");
    for key in ["sn_curve", "scatter", "notch_material"] {
        assert!(!written.as_object().expect("object").contains_key(key), "{key}");
    }
    for (m, tag) in [
        (WireNotchMaterial::Steel, "steel"),
        (WireNotchMaterial::AluminiumHeatTreated, "aluminium_heat_treated"),
        (WireNotchMaterial::AluminiumStrainHardened, "aluminium_strain_hardened"),
    ] {
        assert_eq!(serde_json::to_value(m).expect("tag"), serde_json::json!(tag));
    }
    assert!(serde_json::from_value::<WireFatigueConfig>(serde_json::json!({ "ultimate_pa": 1.0 })).is_err());
    let bare: WireShellSection = serde_json::from_value(serde_json::json!({ "thickness_m": 0.002 })).expect("bare shell");
    assert_eq!(bare, WireShellSection { face_names: Vec::new(), thickness_m: 0.002, offset: 0.0 });
    let v = serde_json::to_value(&bare).expect("shell");
    assert_eq!(v, serde_json::json!({ "thickness_m": 0.002, "offset": 0.0 }));
    for (m, tag) in [
        (WireMeanStressCorrection::None, "none"),
        (WireMeanStressCorrection::Goodman, "goodman"),
        (WireMeanStressCorrection::Gerber, "gerber"),
        (WireMeanStressCorrection::Soderberg, "soderberg"),
        (WireMeanStressCorrection::SmithWatsonTopper, "smith_watson_topper"),
    ] {
        assert_eq!(serde_json::to_value(m).expect("tag"), serde_json::json!(tag));
    }

    // A body's shell round-trips, and a body without one leaves it out.
    let body = WireBody {
        id: "Sheet".into(),
        geometry: base.job.geometry.clone(),
        material: base.job.material.clone(),
        mesh: None,
        shell: Some(WireShellSection { face_names: Vec::new(), thickness_m: 0.0015, offset: -0.5 }),
    };
    let text = serde_json::to_string(&body).expect("body");
    assert_eq!(serde_json::from_str::<WireBody>(&text).expect("body parses"), body);
    let plain = WireBody { shell: None, ..body };
    assert!(!serde_json::to_value(&plain).expect("plain body").as_object().expect("object").contains_key("shell"));

    // The summary blocks round-trip byte for byte.
    let mut summary = base.summary;
    summary.fatigue = Some(WireFatigueSummary {
        load_ratio: -1.0,
        mean_stress: WireMeanStressCorrection::Goodman,
        min_life_cycles: 84_506.0,
        max_damage: 11.83,
        min_fatigue_sf: 0.6667,
        design_cycles: 1e6,
        infinite_life: false,
        endurance_safety_factor: None,
        body_results: Vec::new(),
        governing: Some(WireFatigueGoverning {
            position_m: [0.01, 0.0, 0.002],
            amplitude_pa: 75e6,
            mean_pa: 60e6,
            mean_trace_pa: -20e6,
            equivalent_pa: 90e6,
            life_at_110_percent_cycles: 41_000.0,
            unaveraged_life_cycles: Some(70_000.0),
            yield_relaxed_life_cycles: None,
        }),
        median_life_cycles: Some(200_000.0),
        notch_estimate: Some(WireFatigueNotchEstimate {
            life_cycles: 150_000.0,
            safety_factor: 0.8,
            position_m: [0.01, 0.0, 0.002],
            stress_factor: 0.9,
            notch_radius_m: Some(0.5e-3),
        }),
    });
    summary.volume_field_file = Some("volume_field.bin".into());
    let text = serde_json::to_string_pretty(&summary).expect("summary");
    let parsed: WireResultSummary = serde_json::from_str(&text).expect("summary parses");
    assert_eq!(parsed, summary);
    assert_eq!(serde_json::to_string_pretty(&parsed).expect("re-serializes"), text);
    let v: serde_json::Value = serde_json::from_str(&text).expect("json");
    assert_eq!(v["volume_field_file"], "volume_field.bin");
    assert_eq!(v["fatigue"]["infinite_life"], false);
    assert_eq!((FIELD_FATIGUE_LOG_LIFE, FIELD_FATIGUE_DAMAGE, FIELD_FATIGUE_SF), ("fatigue_log_life", "fatigue_damage", "fatigue_sf"));
}

/// Phase 5D additions: the topology optimization study takes its defaults, round-trips byte for
/// byte, and its summary block stays out of older summaries.
#[test]
fn phase_5d_topology_round_trip() {
    let base = golden_bundle();
    let v = serde_json::to_value(&base.summary).expect("summary");
    assert!(!v.as_object().expect("summary object").contains_key("topology"));

    // Defaults: 40 % kept volume, p = 3, an auto filter radius and 25 iterations.
    let bare: WireAnalysisType = serde_json::from_value(serde_json::json!({ "kind": "topology_opt" })).expect("bare topology");
    assert_eq!(
        bare,
        WireAnalysisType::TopologyOpt {
            volume_fraction: 0.40,
            penalty: 3.0,
            filter_radius_m: 0.0,
            max_iterations: 25,
            preserve_bc_regions: true,
            symmetry_plane: None,
            crisp_edges: true,
            min_member_thickness_m: 0.0,
        }
    );
    assert_eq!(bare, WireAnalysisType::topology_default());
    assert!(bare.is_topology() && bare.uses_structural() && !bare.is_static());

    let mut job = base.job.clone();
    job.analysis = WireAnalysisType::TopologyOpt {
        volume_fraction: 0.45,
        penalty: 3.0,
        filter_radius_m: 0.004,
        max_iterations: 20,
        preserve_bc_regions: true,
        symmetry_plane: None,
        crisp_edges: true,
        min_member_thickness_m: 0.0,
    };
    let text = serde_json::to_string_pretty(&job).expect("job");
    let parsed: WireJob = serde_json::from_str(&text).expect("job parses");
    assert_eq!(parsed, job);
    assert_eq!(serde_json::to_string_pretty(&parsed).expect("re-serializes"), text);
    let v: serde_json::Value = serde_json::from_str(&text).expect("json");
    assert_eq!(v["analysis"]["kind"], "topology_opt");
    assert_eq!(v["analysis"]["volume_fraction"], 0.45);
    assert_eq!(v["analysis"]["max_iterations"], 20);

    let mut summary = base.summary;
    summary.topology = Some(WireTopologySummary {
        volume_fraction_target: 0.45,
        volume_fraction_achieved: 0.4499,
        penalty: 3.0,
        filter_radius_m: 0.0081,
        compliance_initial_j: 2.5e-2,
        compliance_final_j: 1.1e-2,
        iterations: 20,
        converged: false,
        compliance_history_j: vec![2.5e-2, 1.8e-2, 1.1e-2],
        grey_measure: Some(0.035),
        projection_beta: Some(64.0),
    });
    let text = serde_json::to_string_pretty(&summary).expect("summary");
    let parsed: WireResultSummary = serde_json::from_str(&text).expect("summary parses");
    assert_eq!(parsed, summary);
    assert_eq!(serde_json::to_string_pretty(&parsed).expect("re-serializes"), text);
    let v: serde_json::Value = serde_json::from_str(&text).expect("json");
    assert_eq!(v["topology"]["iterations"], 20);
    assert_eq!(v["topology"]["compliance_history_j"].as_array().map(Vec::len), Some(3));

    // An empty history is left out and comes back empty.
    let bare = WireTopologySummary { compliance_history_j: Vec::new(), ..summary.topology.clone().expect("topology") };
    let v = serde_json::to_value(&bare).expect("bare summary");
    assert!(!v.as_object().expect("object").contains_key("compliance_history_j"));
    assert_eq!(serde_json::from_value::<WireTopologySummary>(v).expect("parses"), bare);
    assert_eq!(FIELD_DENSITY, "density");
}

/// Crisp edges and the minimum member thickness: a Phase 5D/6 request without them parses with
/// crisp edges on and no minimum, their defaults stay out of the JSON (so the default request
/// is byte-identical), set values round-trip, and an older topology summary without the grey
/// measure or projection sharpness still parses.
#[test]
fn topology_crisp_edges_and_min_thickness_round_trip() {
    let old: WireAnalysisType = serde_json::from_str(
        r#"{"kind":"topology_opt","volume_fraction":0.45,"penalty":3.0,"filter_radius_m":0.004,"max_iterations":20,"symmetry_plane":"y"}"#,
    )
    .expect("older topology request");
    let WireAnalysisType::TopologyOpt { crisp_edges, min_member_thickness_m, symmetry_plane, .. } = old else {
        panic!("not a topology study");
    };
    assert!(crisp_edges);
    assert_eq!((min_member_thickness_m, symmetry_plane), (0.0, Some(WireSymmetryAxis::Y)));
    let text = serde_json::to_string(&WireAnalysisType::topology_default()).expect("serializes");
    assert_eq!(text, r#"{"kind":"topology_opt","volume_fraction":0.4,"penalty":3.0,"filter_radius_m":0.0,"max_iterations":25}"#);

    let custom: WireAnalysisType =
        serde_json::from_value(serde_json::json!({"kind": "topology_opt", "crisp_edges": false, "min_member_thickness_m": 0.003})).expect("custom");
    let text = serde_json::to_string(&custom).expect("serializes");
    assert!(text.contains("\"crisp_edges\":false") && text.contains("\"min_member_thickness_m\":0.003"), "{text}");
    assert_eq!(serde_json::from_str::<WireAnalysisType>(&text).expect("parses"), custom);

    let older = serde_json::json!({
        "volume_fraction_target": 0.45, "volume_fraction_achieved": 0.45, "penalty": 3.0, "filter_radius_m": 0.0056,
        "compliance_initial_j": 1.0, "compliance_final_j": 0.18, "iterations": 20, "converged": false
    });
    let parsed: WireTopologySummary = serde_json::from_value(older).expect("older summary parses");
    assert_eq!((parsed.grey_measure, parsed.projection_beta), (None, None));
    assert_eq!(FIELD_DENSITY_FILTERED, "density_filtered");
    assert_eq!((TOPOLOGY_PROJECTION_ETA, TOPOLOGY_PROJECTION_BETA_MAX), (0.5, 64.0));
}

/// Phase 5B additions: an older nonlinear request stays byte-identical, the arc length, preloads,
/// drop test and random vibration take their defaults and round-trip, and the new summary blocks
/// stay out of older summaries.
#[test]
fn phase_5b_drop_psd_preload_and_arc_length_round_trip() {
    let base = golden_bundle();
    let v = serde_json::to_value(&base.summary).expect("summary");
    let obj = v.as_object().expect("summary object");
    assert!(!obj.contains_key("drop_test") && !obj.contains_key("psd"));

    // A nonlinear study without arc length or preloads writes neither key.
    let v = serde_json::to_value(WireAnalysisType::nonlinear_default()).expect("nonlinear");
    let obj = v.as_object().expect("analysis object");
    assert!(!obj.contains_key("arc_length") && !obj.contains_key("preload_loads"));
    let old: WireAnalysisType =
        serde_json::from_value(serde_json::json!({ "kind": "nonlinear_static", "initial_increment": 0.1 })).expect("old nonlinear");
    let WireAnalysisType::NonlinearStatic { arc_length, preload_loads, .. } = &old else { panic!("{old:?}") };
    assert!(arc_length.is_none() && preload_loads.is_empty());

    // Arc length defaults: cylindrical, up to the full load.
    let arc: WireArcLength = serde_json::from_value(serde_json::json!({})).expect("bare arc");
    assert_eq!(arc, WireArcLength { spherical: false, max_load_factor: 1.0 });
    let mut job = base.job.clone();
    job.analysis = WireAnalysisType::NonlinearStatic {
        nonlinear_geometry: true,
        initial_increment: 0.1,
        max_increments: 50,
        line_search: false,
        arc_length: Some(WireArcLength { spherical: true, max_load_factor: 2.5 }),
        preload_loads: vec!["Bolt".into()],
    };
    let text = serde_json::to_string_pretty(&job).expect("job");
    let parsed: WireJob = serde_json::from_str(&text).expect("job parses");
    assert_eq!(parsed, job);
    assert_eq!(serde_json::to_string_pretty(&parsed).expect("re-serializes"), text);
    let v: serde_json::Value = serde_json::from_str(&text).expect("json");
    assert_eq!(v["analysis"]["arc_length"]["spherical"], true);
    assert_eq!(v["analysis"]["preload_loads"][0], "Bolt");

    // Drop test defaults.
    let drop: WireAnalysisType = serde_json::from_value(serde_json::json!({ "kind": "drop_test" })).expect("bare drop test");
    assert_eq!(
        drop,
        WireAnalysisType::DropTest {
            drop_height_m: 1.0,
            initial_velocity_m_s: [0.0; 3],
            velocity_mode: None,
            floor_normal: [0.0, 0.0, 1.0],
            floor_offset_m: 0.0005,
            floor_friction: 0.2,
            duration_s: 0.002,
            frames: 20,
            dt_scale: 0.85,
            nonlinear_geometry: true,
        }
    );
    assert!(drop.is_drop_test() && !drop.is_random_vibration() && drop.uses_structural());

    // Random vibration defaults.
    let psd: WireAnalysisType = serde_json::from_value(serde_json::json!({ "kind": "random_vibration" })).expect("bare psd");
    assert_eq!(
        psd,
        WireAnalysisType::RandomVibration { direction: [0.0, 0.0, 1.0], damping_ratio: 0.02, psd_table: Vec::new(), log_log: true, max_modes: 15 }
    );
    assert!(psd.is_random_vibration() && !psd.is_drop_test());

    let mut summary = base.summary;
    summary.drop_test = Some(WireDropSummary {
        impact_velocity_m_s: 4.43,
        duration_s: 0.002,
        increments: 12_000,
        min_dt_s: 1.6e-7,
        peak_von_mises_pa: 3.1e8,
        peak_displacement_m: 2.0e-3,
        peak_contact_force_n: 8.0e4,
        peak_deceleration_g: 1.3e5,
        energy_balance_rel: 4.6e-4,
        history: vec![WireDropHistoryPoint {
            time_s: 0.0,
            max_displacement_m: 0.0,
            max_von_mises_pa: 0.0,
            kinetic_energy_j: 0.125,
            internal_energy_j: 0.0,
            contact_force_n: 0.0,
        }],
        launch_speed_m_s: Some(4.43),
        observed_impact_speed_m_s: Some(4.43),
        floor_contact_detected: true,
    });
    summary.psd = Some(WirePsdSummary {
        direction: [0.0, 1.0, 0.0],
        modes_used: 10,
        input_rms_g: 3.1305,
        max_disp_1sigma_m: 8.3e-5,
        max_disp_3sigma_m: 2.5e-4,
        max_von_mises_1sigma_pa: 7.4e6,
        max_von_mises_3sigma_pa: 2.2e7,
        modal_frequencies_hz: vec![204.0, 1270.0],
        modal_rms: vec![8.3e-5, 1.0e-6],
    });
    let text = serde_json::to_string_pretty(&summary).expect("summary");
    let parsed: WireResultSummary = serde_json::from_str(&text).expect("summary parses");
    assert_eq!(parsed, summary);
    assert_eq!(serde_json::to_string_pretty(&parsed).expect("re-serializes"), text);
    let v: serde_json::Value = serde_json::from_str(&text).expect("json");
    assert_eq!(v["drop_test"]["increments"], 12_000);
    assert_eq!(v["psd"]["modes_used"], 10);

    // Empty histories and lists are left out and come back empty.
    let bare = WireDropSummary { history: Vec::new(), ..summary.drop_test.clone().expect("drop") };
    let v = serde_json::to_value(&bare).expect("bare drop");
    assert!(!v.as_object().expect("object").contains_key("history"));
    assert_eq!(serde_json::from_value::<WireDropSummary>(v).expect("parses"), bare);
    let bare = WirePsdSummary { modal_frequencies_hz: Vec::new(), modal_rms: Vec::new(), ..summary.psd.clone().expect("psd") };
    let v = serde_json::to_value(&bare).expect("bare psd");
    let obj = v.as_object().expect("object");
    assert!(!obj.contains_key("modal_frequencies_hz") && !obj.contains_key("modal_rms"));
    assert_eq!(serde_json::from_value::<WirePsdSummary>(v).expect("parses"), bare);
}

#[test]
fn phase_5a_cfd_flow_and_summary_round_trip() {
    // A bare CFD study takes air at 20 °C flowing at 1 m/s along +X past the part.
    let cfd: WireAnalysisType = serde_json::from_value(serde_json::json!({ "kind": "cfd_flow" })).expect("bare cfd");
    assert_eq!(
        cfd,
        WireAnalysisType::CfdFlow {
            mode: WireFlowMode::External,
            flow_axis: WireFlowAxis::PlusX,
            inlet_velocity_m_s: 1.0,
            outlet_pressure_pa: 0.0,
            fluid_density_kg_m3: 1.204,
            fluid_viscosity_pa_s: 1.825e-5,
            fluid_conductivity_w_m_k: 0.0257,
            fluid_specific_heat_j_kg_k: 1007.0,
            cell_size_m: 0.0,
            max_steps: 10_000,
            thermal_coupling: false,
            inlet_temp_c: 20.0,
            solid_heat_power_w: 0.0,
            turbulence: false,
            inlet_faces: Vec::new(),
            outlet_faces: Vec::new(),
            inlet_face_refs: Vec::new(),
            outlet_face_refs: Vec::new(),
        }
    );
    assert!(cfd.is_cfd() && !cfd.uses_structural() && !cfd.is_thermal());
    let internal: WireAnalysisType =
        serde_json::from_value(serde_json::json!({ "kind": "cfd_flow", "mode": "internal", "flow_axis": "minus_z", "thermal_coupling": true }))
            .expect("internal cfd");
    let text = serde_json::to_string(&internal).expect("serializes");
    assert!(text.contains("\"mode\":\"internal\"") && text.contains("\"flow_axis\":\"minus_z\""), "{text}");
    assert_eq!(serde_json::from_str::<WireAnalysisType>(&text).expect("parses"), internal);
    for (axis, index, sign) in [
        (WireFlowAxis::PlusX, 0, 1.0),
        (WireFlowAxis::MinusX, 0, -1.0),
        (WireFlowAxis::PlusY, 1, 1.0),
        (WireFlowAxis::MinusY, 1, -1.0),
        (WireFlowAxis::PlusZ, 2, 1.0),
        (WireFlowAxis::MinusZ, 2, -1.0),
    ] {
        assert_eq!((axis.axis(), axis.sign()), (index, sign));
        assert_eq!(axis.unit()[index], sign);
    }
    assert_eq!((FIELD_VELOCITY_MAG, FIELD_PRESSURE), ("velocity_mag", "pressure"));
    // The components pair into one vector as `<base>_x/_y/_z`, as the heat flux's do.
    assert_eq!((FIELD_VELOCITY_X, FIELD_VELOCITY_Y, FIELD_VELOCITY_Z), ("velocity_x", "velocity_y", "velocity_z"));
    assert_eq!((FIELD_HEAT_FLUX_X, FIELD_HEAT_FLUX_Y, FIELD_HEAT_FLUX_Z), ("heat_flux_x", "heat_flux_y", "heat_flux_z"));

    let mut summary = golden_bundle().summary;
    assert!(!serde_json::to_string(&summary).expect("summary").contains("\"cfd\""), "absent CFD results are left out");
    summary.cfd = Some(WireCfdSummary {
        mode: WireFlowMode::External,
        grid_dims: [66, 48, 48],
        cell_size_m: 0.02 / 12.0,
        fluid_cells: 150_336,
        steps_run: 1500,
        steady_converged: false,
        max_velocity_m_s: 2.73,
        mean_inlet_pressure_pa: 2.46,
        mean_outlet_pressure_pa: 0.0,
        pressure_drop_pa: 2.46,
        drag_force_n: 1.04e-3,
        lift_force_n: 1.0e-7,
        total_force_n: [1.04e-3, 1.0e-7, 0.0],
        reynolds_number: 2638.9,
        min_temperature_c: Some(18.0),
        max_temperature_c: Some(24.2),
        max_solid_temperature_c: Some(23.55),
        streamlines: vec![WireStreamline { points_m: vec![[-0.0275, 0.0, 0.0], [-0.026, 0.0, 0.0]], speed_m_s: vec![2.0, 2.0] }],
        convergence: None,
        fluid_conductivity_factor: Some(31.48),
    });
    let text = serde_json::to_string_pretty(&summary).expect("summary");
    let parsed: WireResultSummary = serde_json::from_str(&text).expect("summary parses");
    assert_eq!(parsed, summary);
    assert_eq!(serde_json::to_string_pretty(&parsed).expect("re-serializes"), text);
    let v: serde_json::Value = serde_json::from_str(&text).expect("json");
    assert_eq!(v["cfd"]["grid_dims"][0], 66);
    assert_eq!(v["cfd"]["mode"], "external");
    assert_eq!(v["cfd"]["fluid_conductivity_factor"], 31.48);

    // A flow without heat leaves its temperatures and an empty streamline list out.
    let bare = WireCfdSummary {
        min_temperature_c: None,
        max_temperature_c: None,
        max_solid_temperature_c: None,
        streamlines: Vec::new(),
        fluid_conductivity_factor: None,
        ..summary.cfd.clone().expect("cfd")
    };
    let v = serde_json::to_value(&bare).expect("bare cfd");
    let obj = v.as_object().expect("object");
    for key in ["min_temperature_c", "max_temperature_c", "max_solid_temperature_c", "streamlines", "convergence", "fluid_conductivity_factor"] {
        assert!(!obj.contains_key(key), "{key}");
    }
    assert_eq!(serde_json::from_value::<WireCfdSummary>(v).expect("parses"), bare);

    // The convergence record: why the run stopped and its final residuals, round-tripped; an
    // older summary without it still parses.
    let record = WireCfdConvergence {
        stop_reason: WireCfdStopReason::StepLimit,
        tolerance: 1e-3,
        window_steps: 412,
        averaged: true,
        residuals: vec![
            WireCfdResidual { quantity: "velocity".into(), value: 4.2e-3 },
            WireCfdResidual { quantity: "temperature".into(), value: 1.7e-2 },
            WireCfdResidual { quantity: "drag".into(), value: 9.0e-3 },
        ],
    };
    assert_eq!(record.largest_residual().map(|r| r.quantity.as_str()), Some("temperature"));
    let converged = WireCfdSummary { convergence: Some(record), ..bare.clone() };
    let v = serde_json::to_value(&converged).expect("converged cfd");
    assert_eq!(v["convergence"]["stop_reason"], "step_limit");
    assert_eq!(v["convergence"]["window_steps"], 412);
    assert_eq!(v["convergence"]["averaged"], true);
    assert_eq!(v["convergence"]["residuals"][1]["quantity"], "temperature");
    assert_eq!(serde_json::from_value::<WireCfdSummary>(v).expect("parses"), converged);
    let steady: WireCfdConvergence =
        serde_json::from_value(serde_json::json!({ "stop_reason": "steady", "tolerance": 1e-3, "window_steps": 900 })).expect("no residuals");
    assert_eq!(steady.stop_reason, WireCfdStopReason::Steady);
    assert!(!steady.averaged && steady.residuals.is_empty() && steady.largest_residual().is_none());
    let text = serde_json::to_string(&steady).expect("serializes");
    assert!(!text.contains("averaged") && !text.contains("residuals"), "{text}");
    let nan = WireCfdConvergence {
        residuals: vec![WireCfdResidual { quantity: "velocity".into(), value: 0.5 }, WireCfdResidual { quantity: "drag".into(), value: f64::NAN }],
        ..steady
    };
    assert_eq!(nan.largest_residual().map(|r| r.quantity.as_str()), Some("drag"), "a residual that is not a number is the worst");
    let old = serde_json::json!({
        "mode": "internal", "grid_dims": [80, 16, 16], "cell_size_m": 0.00125, "fluid_cells": 20480, "steps_run": 3000,
        "steady_converged": false, "max_velocity_m_s": 0.2, "mean_inlet_pressure_pa": 0.02, "mean_outlet_pressure_pa": 0.0,
        "pressure_drop_pa": 0.02, "drag_force_n": 1.3e-5, "lift_force_n": 0.0, "total_force_n": [1.3e-5, 0.0, 0.0], "reynolds_number": 131.9
    });
    assert_eq!(serde_json::from_value::<WireCfdSummary>(old).expect("an older summary parses").convergence, None);
}

/// Phase 6 polish additions: topology preserve regions and mirror symmetry, and named internal
/// CFD inlet/outlet faces. Their defaults stay out of the JSON, so Phase 5 requests are unchanged.
#[test]
fn phase_6_polish_topology_and_cfd_faces_round_trip() {
    let defaults = WireAnalysisType::topology_default();
    let text = serde_json::to_string(&defaults).expect("serializes");
    assert!(!text.contains("preserve_bc_regions") && !text.contains("symmetry_plane"), "{text}");
    assert_eq!(text, r#"{"kind":"topology_opt","volume_fraction":0.4,"penalty":3.0,"filter_radius_m":0.0,"max_iterations":25}"#);

    let custom: WireAnalysisType = serde_json::from_value(serde_json::json!({
        "kind": "topology_opt",
        "preserve_bc_regions": false,
        "symmetry_plane": "y"
    }))
    .expect("custom topology");
    let WireAnalysisType::TopologyOpt { preserve_bc_regions, symmetry_plane, .. } = custom.clone() else {
        panic!("not a topology study");
    };
    assert!(!preserve_bc_regions);
    assert_eq!(symmetry_plane, Some(WireSymmetryAxis::Y));
    assert_eq!(symmetry_plane.map(WireSymmetryAxis::axis), Some(1));
    let text = serde_json::to_string(&custom).expect("serializes");
    assert!(text.contains("\"preserve_bc_regions\":false") && text.contains("\"symmetry_plane\":\"y\""), "{text}");
    assert_eq!(serde_json::from_str::<WireAnalysisType>(&text).expect("parses"), custom);
    for (axis, name, index) in [(WireSymmetryAxis::X, "\"x\"", 0), (WireSymmetryAxis::Y, "\"y\"", 1), (WireSymmetryAxis::Z, "\"z\"", 2)] {
        assert_eq!(serde_json::to_string(&axis).expect("axis"), name);
        assert_eq!(axis.axis(), index);
    }

    let bare: WireAnalysisType = serde_json::from_value(serde_json::json!({ "kind": "cfd_flow" })).expect("bare cfd");
    let text = serde_json::to_string(&bare).expect("serializes");
    assert!(!text.contains("inlet_faces") && !text.contains("outlet_faces"), "{text}");
    let bend: WireAnalysisType = serde_json::from_value(serde_json::json!({
        "kind": "cfd_flow",
        "mode": "internal",
        "inlet_faces": ["X_MIN"],
        "outlet_faces": ["Y_MAX"]
    }))
    .expect("bend cfd");
    let WireAnalysisType::CfdFlow { inlet_faces, outlet_faces, .. } = bend.clone() else {
        panic!("not a CFD study");
    };
    assert_eq!((inlet_faces, outlet_faces), (vec!["X_MIN".to_string()], vec!["Y_MAX".to_string()]));
    let text = serde_json::to_string(&bend).expect("serializes");
    assert!(text.contains("\"inlet_faces\":[\"X_MIN\"]") && text.contains("\"outlet_faces\":[\"Y_MAX\"]"), "{text}");
    assert_eq!(serde_json::from_str::<WireAnalysisType>(&text).expect("parses"), bend);
}

/// Audit fixes D1, F1, H1 and C2: every addition is optional, left out when empty and read back
/// as empty from older JSON, so older results and requests stay byte-identical.
#[test]
fn audit_transient_extrema_body_references_and_port_refs_round_trip() {
    // F1: the final range stays distinct from the all-time range; requested vs actual step.
    let cooling = WireTransientThermalSummary {
        end_time_s: 120.0,
        dt_s: 35.0,
        initial_temp_c: 100.0,
        step_count: 4,
        min_temperature_c: 46.0,
        max_temperature_c: 46.36,
        history: vec![
            WireTimeTempPoint { time_s: 0.0, min_temperature_c: 100.0, max_temperature_c: 100.0 },
            WireTimeTempPoint { time_s: 120.0, min_temperature_c: 46.0, max_temperature_c: 46.36 },
        ],
        actual_dt_s: Some(30.0),
        overall_min_temperature_c: Some(46.0),
        overall_max_temperature_c: Some(100.0),
    };
    let v = serde_json::to_value(&cooling).expect("transient");
    assert_eq!((v["dt_s"].as_f64(), v["actual_dt_s"].as_f64()), (Some(35.0), Some(30.0)));
    assert_eq!((v["max_temperature_c"].as_f64(), v["overall_max_temperature_c"].as_f64()), (Some(46.36), Some(100.0)));
    assert_eq!(serde_json::from_value::<WireTransientThermalSummary>(v).expect("parses"), cooling);
    let older = WireTransientThermalSummary { actual_dt_s: None, overall_min_temperature_c: None, overall_max_temperature_c: None, ..cooling };
    let text = serde_json::to_string(&older).expect("older");
    assert!(!text.contains("actual_dt_s") && !text.contains("overall_"), "{text}");
    assert_eq!(serde_json::from_str::<WireTransientThermalSummary>(&text).expect("older parses"), older);

    // H1: the study's reference is the fallback; each body's effective value is listed.
    let thermal = WireThermalSummary {
        min_temperature_c: 35.0,
        max_temperature_c: 35.0,
        max_heat_flux_w_m2: 0.0,
        total_heat_in_w: 0.0,
        total_heat_out_w: 0.0,
        heat_balance_error_rel: 0.0,
        reference_temp_c: Some(35.0),
        body_reference_temps_c: vec![-10.0, 35.0],
        heat_balance_abs_w: None,
        heat_flow_negligible: false,
        boundary_heat_flows: Vec::new(),
    };
    let v = serde_json::to_value(&thermal).expect("thermal");
    assert_eq!(v["body_reference_temps_c"], serde_json::json!([-10.0, 35.0]));
    assert_eq!(serde_json::from_value::<WireThermalSummary>(v).expect("parses"), thermal);
    let steady = WireThermalSummary { reference_temp_c: None, body_reference_temps_c: Vec::new(), ..thermal };
    let text = serde_json::to_string(&steady).expect("steady");
    assert!(!text.contains("reference"), "{text}");
    assert_eq!(serde_json::from_str::<WireThermalSummary>(&text).expect("steady parses"), steady);

    // C2: body-qualified ports sit beside the plain names and are left out when empty.
    let ports: WireAnalysisType = serde_json::from_value(serde_json::json!({
        "kind": "cfd_flow",
        "mode": "internal",
        "inlet_face_refs": [{ "body": 1, "face": "X_MIN" }],
        "outlet_face_refs": [{ "body": 0, "face": "X_MIN" }]
    }))
    .expect("qualified ports");
    let WireAnalysisType::CfdFlow { inlet_faces, inlet_face_refs, outlet_face_refs, .. } = ports.clone() else {
        panic!("not a CFD study");
    };
    assert!(inlet_faces.is_empty());
    assert_eq!(inlet_face_refs, vec![WireFaceRef { body: 1, face: "X_MIN".into() }]);
    assert_eq!(outlet_face_refs, vec![WireFaceRef { body: 0, face: "X_MIN".into() }]);
    let text = serde_json::to_string(&ports).expect("serializes");
    assert!(text.contains(r#""inlet_face_refs":[{"body":1,"face":"X_MIN"}]"#), "{text}");
    assert_eq!(serde_json::from_str::<WireAnalysisType>(&text).expect("parses"), ports);
    let bare = serde_json::to_string(&serde_json::from_value::<WireAnalysisType>(serde_json::json!({ "kind": "cfd_flow" })).expect("bare"))
        .expect("bare serializes");
    assert!(!bare.contains("face_refs"), "{bare}");
    // A job still refuses a misspelt port field.
    assert!(serde_json::from_value::<WireAnalysisType>(serde_json::json!({ "kind": "cfd_flow", "inlet_refs": [] })).is_err());
}

/// Protocol v4 additions (F1, B1, B3, B5, B10, B11, B13): capability advertisement, drop velocity
/// mode & observed floor contact, design-life vs endurance fatigue & per-body summaries, net
/// boundary thermal heat flows & negligible-flow balance, and gross-scale / moment equilibrium
/// diagnostics all round-trip and stay backward-compatible with older JSON.
#[test]
fn protocol_v4_capabilities_drop_fatigue_thermal_and_equilibrium_round_trip() {
    assert_eq!(PROTOCOL_VERSION, 4);
    assert_eq!(
        WORKER_CAPABILITIES,
        &[
            "cfd_body_ports",
            "drop_velocity_mode",
            "fatigue_design_life_sf",
            "fatigue_measured_curve",
            "fatigue_notch_support",
            "fatigue_per_body",
            "fatigue_scatter",
            "fatigue_signed_stress",
            "shell_offset_end_load",
            "thermal_boundary_heat",
            "volume_aligned_fields",
        ]
    );

    // F1: older worker info without `capabilities` deserializes cleanly and omits empty vec.
    let old_info: WireWorkerInfo =
        serde_json::from_str(r#"{"protocol_version":3,"worker_version":"0.1.0","worker_git_rev":"41ff7d21","fieldcraft_rev":"cd61ee70"}"#)
            .expect("older worker info parses");
    assert!(old_info.capabilities.is_empty());
    assert!(!old_info.has_capability(CAP_CFD_BODY_PORTS));
    assert_eq!(old_info.missing_capabilities(&[CAP_CFD_BODY_PORTS, CAP_DROP_VELOCITY_MODE]), vec![CAP_CFD_BODY_PORTS, CAP_DROP_VELOCITY_MODE]);
    assert!(!serde_json::to_string(&old_info).expect("old info").contains("capabilities"));

    let v4_info = golden_bundle().worker_info;
    assert!(WORKER_CAPABILITIES.iter().all(|c| v4_info.has_capability(c)));
    assert!(v4_info.missing_capabilities(WORKER_CAPABILITIES).is_empty());

    // B1: WireDropVelocityMode tags, defaults, and no-contact drop summary.
    assert_eq!(serde_json::to_value(WireDropVelocityMode::AddToDropHeight).expect("add"), "add_to_drop_height");
    assert_eq!(serde_json::to_value(WireDropVelocityMode::ReplaceDropHeight).expect("replace"), "replace_drop_height");
    let replace_drop: WireAnalysisType = serde_json::from_value(serde_json::json!({
        "kind": "drop_test",
        "drop_height_m": 1.0,
        "initial_velocity_m_s": [1.0, 0.0, 0.0],
        "velocity_mode": "replace_drop_height"
    }))
    .expect("replace drop");
    let WireAnalysisType::DropTest { velocity_mode, .. } = &replace_drop else {
        panic!("not a drop test");
    };
    assert_eq!(*velocity_mode, Some(WireDropVelocityMode::ReplaceDropHeight));
    assert!(serde_json::from_value::<WireAnalysisType>(serde_json::json!({ "kind": "drop_test", "velocity_mode": "bogus" })).is_err());

    // The resolver: no mode with a non-zero velocity replaces the drop height (the rule before
    // `velocity_mode` existed); no mode with zero velocity adds (the fall alone); a given mode
    // is always honoured.
    let (add, replace) = (WireDropVelocityMode::AddToDropHeight, WireDropVelocityMode::ReplaceDropHeight);
    assert_eq!(WireDropVelocityMode::resolve(None, [0.0, 0.0, -2.0]), replace);
    assert_eq!(WireDropVelocityMode::resolve(None, [0.5, 0.0, 0.0]), replace);
    assert_eq!(WireDropVelocityMode::resolve(None, [0.0; 3]), add);
    for v in [[0.0; 3], [0.0, 0.0, -2.0]] {
        assert_eq!(WireDropVelocityMode::resolve(Some(add), v), add);
        assert_eq!(WireDropVelocityMode::resolve(Some(replace), v), replace);
    }
    // A job saved before the field existed still parses, runs with the older rule and warns;
    // it serializes without the field, as it came.
    let old_job_drop: WireAnalysisType =
        serde_json::from_value(serde_json::json!({ "kind": "drop_test", "drop_height_m": 0.2, "initial_velocity_m_s": [0.0, 0.0, -2.0] }))
            .expect("old drop");
    assert_eq!(old_job_drop.drop_velocity_mode(), Some(replace));
    let warning = old_job_drop.legacy_drop_velocity_warning("cube-drop").expect("legacy warning");
    assert!(warning.contains("`cube-drop`") && warning.contains("add_to_drop_height"), "{warning}");
    assert!(serde_json::to_value(&old_job_drop).expect("old drop json").get("velocity_mode").is_none());
    let bare_drop: WireAnalysisType = serde_json::from_value(serde_json::json!({ "kind": "drop_test" })).expect("bare drop");
    assert_eq!(bare_drop.drop_velocity_mode(), Some(add));
    assert!(bare_drop.legacy_drop_velocity_warning("bare").is_none() && replace_drop.legacy_drop_velocity_warning("explicit").is_none());
    assert_eq!(WireAnalysisType::Static.drop_velocity_mode(), None);

    let no_contact: WireDropSummary = serde_json::from_value(serde_json::json!({
        "impact_velocity_m_s": 0.0,
        "duration_s": 0.002,
        "increments": 100,
        "min_dt_s": 2e-5,
        "peak_von_mises_pa": 0.0,
        "peak_displacement_m": 0.002,
        "peak_contact_force_n": 0.0,
        "peak_deceleration_g": 0.0,
        "energy_balance_rel": 0.0,
        "launch_speed_m_s": 1.0,
        "floor_contact_detected": false
    }))
    .expect("no-contact drop summary");
    assert_eq!(no_contact.launch_speed_m_s, Some(1.0));
    assert_eq!(no_contact.observed_impact_speed_m_s, None);
    assert!(!no_contact.floor_contact_detected);
    let no_contact_v = serde_json::to_value(&no_contact).expect("no-contact json");
    assert!(no_contact_v.get("observed_impact_speed_m_s").is_none());
    assert_eq!(serde_json::from_value::<WireDropSummary>(no_contact_v).expect("round-trip"), no_contact);

    // Older drop summary JSON without v4 fields deserializes cleanly.
    let legacy_drop: WireDropSummary = serde_json::from_value(serde_json::json!({
        "impact_velocity_m_s": 4.43,
        "duration_s": 0.002,
        "increments": 100,
        "min_dt_s": 2e-5,
        "peak_von_mises_pa": 1e8,
        "peak_displacement_m": 1e-3,
        "peak_contact_force_n": 500.0,
        "peak_deceleration_g": 100.0,
        "energy_balance_rel": 1e-4
    }))
    .expect("legacy drop summary");
    assert_eq!((legacy_drop.launch_speed_m_s, legacy_drop.observed_impact_speed_m_s, legacy_drop.floor_contact_detected), (None, None, false));

    // B3 & B5: Fatigue design-life SF, endurance SF, and per-body results.
    let fatigue = WireFatigueSummary {
        load_ratio: 0.0,
        mean_stress: WireMeanStressCorrection::Soderberg,
        min_life_cycles: 149_448.0,
        max_damage: 0.0669,
        min_fatigue_sf: 1.42,
        design_cycles: 10_000.0,
        infinite_life: false,
        endurance_safety_factor: Some(0.80),
        body_results: vec![
            WireFatigueBodySummary {
                body_name: "SteelBar".into(),
                max_von_mises_pa: 150e6,
                max_stress_amplitude_pa: 75e6,
                min_cycles: 1e9,
                max_damage: 0.0,
                min_safety_factor: 1.86,
                endurance_safety_factor: Some(1.86),
                yield_pa: Some(250e6),
                uts_pa: Some(400e6),
            },
            WireFatigueBodySummary {
                body_name: "SoftSpacer".into(),
                max_von_mises_pa: 0.0,
                max_stress_amplitude_pa: 0.0,
                min_cycles: 1e9,
                max_damage: 0.0,
                min_safety_factor: 100.0,
                endurance_safety_factor: None,
                yield_pa: Some(30e6),
                uts_pa: None,
            },
        ],
        governing: None,
        median_life_cycles: None,
        notch_estimate: None,
    };
    let text = serde_json::to_string_pretty(&fatigue).expect("fatigue");
    assert_eq!(serde_json::from_str::<WireFatigueSummary>(&text).expect("fatigue parses"), fatigue);
    let legacy_fatigue: WireFatigueSummary = serde_json::from_value(serde_json::json!({
        "load_ratio": -1.0,
        "mean_stress": "goodman",
        "min_life_cycles": 1e9,
        "max_damage": 0.0,
        "min_fatigue_sf": 2.0,
        "design_cycles": 1e6,
        "infinite_life": true
    }))
    .expect("legacy fatigue");
    assert_eq!(legacy_fatigue.endurance_safety_factor, None);
    assert!(legacy_fatigue.body_results.is_empty() && legacy_fatigue.governing.is_none());

    // B10 & B13: Thermal net boundary heat flows and negligible-flow balance.
    let thermal = WireThermalSummary {
        min_temperature_c: 35.0,
        max_temperature_c: 35.0,
        max_heat_flux_w_m2: 0.0,
        total_heat_in_w: 0.0,
        total_heat_out_w: 0.0,
        heat_balance_error_rel: 0.0,
        reference_temp_c: None,
        body_reference_temps_c: Vec::new(),
        heat_balance_abs_w: Some(1e-13),
        heat_flow_negligible: true,
        boundary_heat_flows: vec![
            WireBoundaryHeatFlow { name: "EndA".into(), net_heat_w: 2.0 },
            WireBoundaryHeatFlow { name: "EndB".into(), net_heat_w: -2.0 },
        ],
    };
    let text = serde_json::to_string_pretty(&thermal).expect("thermal");
    assert_eq!(serde_json::from_str::<WireThermalSummary>(&text).expect("thermal parses"), thermal);

    // B11: Gross-scale and moment equilibrium diagnostics on WireResultSummary.
    let mut summary = golden_bundle().summary;
    summary.equilibrium_force_residual_n = Some(2.9e-9);
    summary.equilibrium_force_scale_n = Some(1000.0);
    summary.moment_equilibrium_error_rel = Some(1.2e-12);
    summary.moment_equilibrium_residual_n_m = Some(1.2e-11);
    let text = serde_json::to_string_pretty(&summary).expect("summary");
    assert_eq!(serde_json::from_str::<WireResultSummary>(&text).expect("summary parses"), summary);
}
