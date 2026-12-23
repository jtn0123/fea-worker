//! End-to-end checks of the `fea-worker` binary: `version --json`, and `run` writing either
//! results or a structured `results/error.json` with only progress JSON on stdout.

use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

use fx_sim_wire::*;

fn worker() -> Command {
    Command::new(env!("CARGO_BIN_EXE_fea-worker"))
}

fn job_dir(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("cli-tests").join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create job dir");
    dir
}

/// A 100 x 10 x 10 mm box (faces X_MIN, X_MAX, Y_MIN, Y_MAX, Z_MIN, Z_MAX) in metres.
fn box_job(job_id: &str, constraints: Vec<WireConstraint>) -> WireJob {
    let (lx, ly, lz) = (0.1, 0.01, 0.01);
    let positions_m =
        vec![[0.0, 0.0, 0.0], [lx, 0.0, 0.0], [lx, ly, 0.0], [0.0, ly, 0.0], [0.0, 0.0, lz], [lx, 0.0, lz], [lx, ly, lz], [0.0, ly, lz]];
    let triangles =
        vec![[0, 4, 7], [0, 7, 3], [1, 2, 6], [1, 6, 5], [0, 1, 5], [0, 5, 4], [3, 7, 6], [3, 6, 2], [0, 3, 2], [0, 2, 1], [4, 5, 6], [4, 6, 7]];
    let face = |name: &str| WireFace { persistent_name: name.into(), inferred: false, cad_area_m2: None, analytic: None };
    WireJob {
        protocol_version: PROTOCOL_VERSION,
        job_id: job_id.into(),
        study_id: "cli".into(),
        geometry: WireGeometry {
            positions_m,
            triangles,
            tri_face: vec![0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5],
            faces: ["X_MIN", "X_MAX", "Y_MIN", "Y_MAX", "Z_MIN", "Z_MAX"].map(face).to_vec(),
            cad_volume_m3: Some(lx * ly * lz),
            weld_distance_m: 1e-9,
        },
        material: WireMaterial {
            name: "Steel".into(),
            young_pa: 200e9,
            poisson: 0.0,
            density_kg_m3: Some(7850.0),
            yield_pa: Some(250e6),
            conductivity_w_m_k: None,
            thermal_expansion_1_k: None,
            reference_temp_c: None,
            hardening_modulus_pa: None,
            specific_heat_j_kg_k: None,
        },
        mesh: WireMeshSettings {
            target_size_m: Some(0.006),
            quadratic: true,
            max_tets: 100_000,
            layers_through_thickness: None,
            local_sizes: Vec::new(),
        },
        constraints,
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

fn run_job(dir: &Path, request: &serde_json::Value) -> Output {
    std::fs::write(dir.join("request.json"), serde_json::to_vec_pretty(request).expect("request")).expect("write request");
    worker().arg("run").arg(dir).stdin(Stdio::null()).output().expect("run worker")
}

fn progress_lines(out: &Output) -> Vec<WireProgress> {
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .map(|l| serde_json::from_str::<WireProgress>(l).unwrap_or_else(|e| panic!("stdout line {l:?} is not progress: {e}")))
        .collect()
}

fn read_error(dir: &Path) -> WireError {
    let bytes = std::fs::read(dir.join("results/error.json")).expect("error.json written");
    serde_json::from_slice(&bytes).expect("error.json is a WireError")
}

#[test]
fn version_json_is_worker_info() {
    let out = worker().args(["version", "--json"]).output().expect("run version");
    assert!(out.status.success());
    let text = String::from_utf8(out.stdout).expect("utf8");
    assert_eq!(text.lines().count(), 1, "single line: {text:?}");
    let info: WireWorkerInfo = serde_json::from_str(text.trim()).expect("WireWorkerInfo");
    assert_eq!(info.protocol_version, PROTOCOL_VERSION);
    assert_eq!(info.worker_version, env!("CARGO_PKG_VERSION"));
    assert_eq!(info.fieldcraft_rev, "cd61ee70");
    assert!(!info.worker_git_rev.is_empty());

    let plain = worker().arg("version").output().expect("run version");
    assert!(plain.status.success());
    assert!(String::from_utf8_lossy(&plain.stdout).contains(&info.cache_fingerprint()));
}

#[test]
fn run_streams_progress_and_writes_honest_summary() {
    let dir = job_dir("solves");
    let job = box_job("cli-ok", vec![WireConstraint::Fixed { name: "Clamp".into(), face_refs: Vec::new(), face_names: vec!["X_MIN".into()] }]);
    let out = run_job(&dir, &serde_json::to_value(&job).expect("job"));
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    let stages: Vec<WireStage> = progress_lines(&out).iter().map(|p| p.stage).collect();
    assert_eq!(
        stages,
        vec![
            WireStage::Validating,
            WireStage::Meshing,
            WireStage::Assembling,
            WireStage::Solving,
            WireStage::RecoveringStress,
            WireStage::WritingResults
        ]
    );
    let summary: WireResultSummary =
        serde_json::from_slice(&std::fs::read(dir.join("results/summary.json")).expect("summary")).expect("summary json");
    let info_out = worker().args(["version", "--json"]).output().expect("version");
    let info: WireWorkerInfo = serde_json::from_slice(&info_out.stdout).expect("info");
    assert_eq!(summary.worker_fingerprint, info.cache_fingerprint());
    assert!(summary.stress_is_nodal_averaged);
    assert!((summary.surface_max_von_mises_pa - 10e6).abs() / 10e6 < 1e-4);
    assert!(dir.join("results/surface_field.bin").exists());
    assert!(!dir.join("results/error.json").exists());
    // Phase 2D: quality and stress-jump diagnostics always; the volume export only on request.
    let quality = summary.mesh_quality.expect("mesh quality");
    assert_eq!(quality.jacobian_bins.iter().sum::<usize>(), summary.element_count);
    let jump = summary.stress_jump.expect("stress jump");
    assert!(jump.max_jump_rel < 1e-3, "{jump:?}");
    assert_eq!(summary.volume_vtu_file, None);
    assert!(!dir.join("results/mesh.vtu").exists());
    // Phase 5C: the section-cut volume field, one corner tetrahedron per element.
    assert_eq!(summary.volume_field_file.as_deref(), Some("volume_field.bin"));
    let volume = WireVolumeField::from_bytes(&std::fs::read(dir.join("results/volume_field.bin")).expect("fxvf")).expect("FXVF decodes");
    assert_eq!(volume.tet_corners.len(), summary.element_count);
    assert!(volume.field("von_mises_avg").is_some());
}

#[test]
fn fatigue_run_writes_fatigue_summary_and_fields() {
    let dir = job_dir("fatigue");
    let mut job =
        box_job("cli-fatigue", vec![WireConstraint::Fixed { name: "Clamp".into(), face_refs: Vec::new(), face_names: vec!["X_MIN".into()] }]);
    // 1000 N on 10 × 10 mm: 10 MPa, far below the 200 MPa endurance limit.
    job.fatigue = Some(WireFatigueConfig {
        load_ratio: -1.0,
        ultimate_pa: 500e6,
        endurance_pa: 200e6,
        endurance_cycles: 1e6,
        design_cycles: 1e6,
        mean_stress: WireMeanStressCorrection::Goodman,
        sn_curve: Vec::new(),
        scatter: None,
        notch_material: None,
    });
    let out = run_job(&dir, &serde_json::to_value(&job).expect("job"));
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    let summary: WireResultSummary =
        serde_json::from_slice(&std::fs::read(dir.join("results/summary.json")).expect("summary")).expect("summary json");
    let fatigue = summary.fatigue.expect("fatigue summary");
    assert!(fatigue.infinite_life);
    assert_eq!(fatigue.min_life_cycles, 1e9);
    let field = WireSurfaceField::from_bytes(&std::fs::read(dir.join("results/surface_field.bin")).expect("fxsf")).expect("fxsf");
    for name in [FIELD_FATIGUE_LOG_LIFE, FIELD_FATIGUE_DAMAGE, FIELD_FATIGUE_SF] {
        assert!(field.field(0, name).is_some(), "{name}");
    }
    let volume = WireVolumeField::from_bytes(&std::fs::read(dir.join("results/volume_field.bin")).expect("fxvf")).expect("fxvf");
    assert!(volume.field(FIELD_FATIGUE_SF).is_some());
}

#[test]
fn modal_run_removes_a_stale_volume_field() {
    let dir = job_dir("modal-volume");
    std::fs::create_dir_all(dir.join("results")).expect("results dir");
    std::fs::write(dir.join("results/volume_field.bin"), b"stale").expect("stale file");
    let mut job = box_job("cli-modal", vec![WireConstraint::Fixed { name: "Clamp".into(), face_refs: Vec::new(), face_names: vec!["X_MIN".into()] }]);
    job.analysis = WireAnalysisType::Modal { modes: 2, min_hz: None, max_hz: None };
    job.loads.clear();
    let out = run_job(&dir, &serde_json::to_value(&job).expect("job"));
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    let summary: WireResultSummary =
        serde_json::from_slice(&std::fs::read(dir.join("results/summary.json")).expect("summary")).expect("summary json");
    assert_eq!(summary.volume_field_file, None);
    assert!(!dir.join("results/volume_field.bin").exists());
}

#[test]
fn run_with_volume_export_writes_mesh_vtu() {
    let dir = job_dir("volume-vtu");
    let mut job = box_job("cli-vtu", vec![WireConstraint::Fixed { name: "Clamp".into(), face_refs: Vec::new(), face_names: vec!["X_MIN".into()] }]);
    job.export_volume_vtu = true;
    let request = serde_json::to_value(&job).expect("job");
    assert_eq!(request["export_volume_vtu"], true);
    let out = run_job(&dir, &request);
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    let summary: WireResultSummary =
        serde_json::from_slice(&std::fs::read(dir.join("results/summary.json")).expect("summary")).expect("summary json");
    assert_eq!(summary.volume_vtu_file.as_deref(), Some("mesh.vtu"));
    let doc = std::fs::read_to_string(dir.join("results/mesh.vtu")).expect("mesh.vtu written");
    assert!(doc.starts_with("<?xml version=\"1.0\"?>\n<VTKFile type=\"UnstructuredGrid\""));
    assert!(doc.contains(&format!("<Piece NumberOfPoints=\"{}\" NumberOfCells=\"{}\">", summary.node_count, summary.element_count)));
    let types_at = doc.find("Name=\"types\"").expect("types array");
    let types: Vec<&str> = doc[types_at..]
        .split_once('>')
        .and_then(|(_, rest)| rest.split_once("</DataArray>"))
        .map(|(body, _)| body.split_whitespace().collect())
        .expect("types body");
    assert_eq!(types.len(), summary.element_count);
    assert!(types.iter().all(|t| *t == "24"), "quadratic tetrahedra are VTK cell type 24");
    for name in ["Displacement", "von_mises_avg_pa", "principal_max_pa", "principal_min_pa", "von_mises_elem_max_pa"] {
        assert!(doc.contains(&format!("Name=\"{name}\"")), "{name} missing");
    }
    assert!(doc.trim_end().ends_with("</VTKFile>"));
}

#[test]
fn nonlinear_plastic_bar_writes_history_frames_and_peeq() {
    let dir = job_dir("nonlinear-plastic");
    let roller = |name: &str, face: &str, values_m: [Option<f64>; 3]| WireConstraint::Displacement {
        name: name.into(),
        face_refs: Vec::new(),
        face_names: vec![face.into()],
        values_m,
    };
    let mut job = box_job(
        "cli-nonlinear",
        vec![
            roller("Hold x", "X_MIN", [Some(0.0), None, None]),
            roller("Hold y", "Y_MIN", [None, Some(0.0), None]),
            roller("Hold z", "Z_MIN", [None, None, Some(0.0)]),
        ],
    );
    job.material.yield_pa = Some(200e6);
    job.material.hardening_modulus_pa = Some(20e9);
    job.loads =
        vec![WireLoad::ForceOnFaces { name: "Pull".into(), face_refs: Vec::new(), face_names: vec!["X_MAX".into()], force_n: [25_000.0, 0.0, 0.0] }];
    job.analysis = WireAnalysisType::NonlinearStatic {
        nonlinear_geometry: false,
        initial_increment: 0.25,
        max_increments: 40,
        line_search: false,
        arc_length: None,
        preload_loads: Vec::new(),
    };
    job.export_volume_vtu = true;
    let request = serde_json::to_value(&job).expect("job");
    assert_eq!(request["material"]["hardening_modulus_pa"], 20e9);
    let out = run_job(&dir, &request);
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    let summary: WireResultSummary =
        serde_json::from_slice(&std::fs::read(dir.join("results/summary.json")).expect("summary")).expect("summary json");
    let nl = summary.nonlinear.expect("nonlinear summary");
    assert!(!nl.nonlinear_geometry);
    assert_eq!(nl.final_load_factor, 1.0);
    assert!(nl.history.len() >= 2 && nl.history.len() == nl.converged_increments, "{:?}", nl.history);
    assert!(nl.history.windows(2).all(|w| w[0].load_factor < w[1].load_factor));
    assert!((nl.max_plastic_strain - 0.0025).abs() < 0.0025 * 0.01, "PEEQ {}", nl.max_plastic_strain);
    assert!(nl.contacts.is_empty());
    let field = WireSurfaceField::from_bytes(&std::fs::read(dir.join("results/surface_field.bin")).expect("fxsf")).expect("FXSF decodes");
    assert_eq!(field.frames.len(), nl.history.len());
    let last = field.frames.last().expect("frames");
    assert_eq!(last.label, "λ = 1.00");
    assert!(last.fields.iter().any(|f| f.name == FIELD_PLASTIC_STRAIN && f.unit.is_empty()));
    assert!(field.frames.iter().all(|f| f.fields.iter().any(|x| x.name == "von_mises_avg")));
    let doc = std::fs::read_to_string(dir.join("results/mesh.vtu")).expect("mesh.vtu written");
    assert!(doc.contains("Name=\"PlasticStrain_PEEQ\""));
    assert!(!doc.contains("ContactPressure_Pa"));
}

#[test]
fn unsupported_part_writes_under_constrained_error() {
    let dir = job_dir("unsupported");
    let out = run_job(&dir, &serde_json::to_value(box_job("cli-free", Vec::new())).expect("job"));
    assert_eq!(out.status.code(), Some(1));
    let stages: Vec<WireStage> = progress_lines(&out).iter().map(|p| p.stage).collect();
    assert_eq!(stages, vec![WireStage::Validating]);
    let err = read_error(&dir);
    assert_eq!(err.code, WireErrorCode::UnderConstrained);
    assert_eq!(err.free_motions.len(), 6);
    assert!(String::from_utf8_lossy(&out.stderr).contains("under_constrained"));
    assert!(!dir.join("results/summary.json").exists());
}

#[test]
fn old_protocol_request_is_a_protocol_mismatch() {
    let dir = job_dir("v1");
    let mut request = serde_json::to_value(box_job("cli-v1", Vec::new())).expect("job");
    request["protocol_version"] = 1.into();
    let out = run_job(&dir, &request);
    assert_eq!(out.status.code(), Some(1));
    let err = read_error(&dir);
    assert_eq!(err.code, WireErrorCode::ProtocolMismatch);
    assert!(err.hint.is_some());
}

/// A job written by a newer SolidCraft (same protocol version, one setting this worker does not
/// know) is refused with advice to update the worker, never solved without the setting.
#[test]
fn a_job_with_an_unknown_setting_is_refused_with_update_advice() {
    let dir = job_dir("unknown-setting");
    let mut request = serde_json::to_value(box_job(
        "cli-newer",
        vec![WireConstraint::Fixed { name: "Clamp".into(), face_refs: Vec::new(), face_names: vec!["X_MIN".into()] }],
    ))
    .expect("job");
    request["shell"] = serde_json::json!({ "thickness_m": 0.002, "offset_from_the_future": 0.5 });
    let out = run_job(&dir, &request);
    assert_eq!(out.status.code(), Some(1), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    let err = read_error(&dir);
    assert_eq!(err.code, WireErrorCode::ProtocolMismatch);
    assert!(err.message.contains("offset_from_the_future"), "{}", err.message);
    assert!(err.hint.as_deref().is_some_and(|h| h.contains("update fea-worker")), "{:?}", err.hint);
    assert!(!dir.join("results/summary.json").exists());
    // A protocol-2 request (any app from before the v3 bump) is refused the same way.
    request["protocol_version"] = 2.into();
    let out = run_job(&dir, &request);
    assert_eq!(out.status.code(), Some(1));
    let err = read_error(&dir);
    assert_eq!(err.code, WireErrorCode::ProtocolMismatch);
    assert!(err.hint.as_deref().is_some_and(|h| h.contains("update fea-worker")), "{:?}", err.hint);
}

/// A static job on the box with a finer mesh (about 0.6 s in release): long enough, next to the
/// watchdog's millisecond reaction, that a cancel always lands mid-solve, and short enough that
/// a broken watchdog fails the test quickly instead of hanging it.
fn slow_job(job_id: &str) -> WireJob {
    let mut job = box_job(job_id, vec![WireConstraint::Fixed { name: "Clamp".into(), face_refs: Vec::new(), face_names: vec!["X_MIN".into()] }]);
    job.mesh.target_size_m = Some(SLOW_MESH_SIZE_M);
    job.mesh.max_tets = 2_000_000;
    job
}

const SLOW_MESH_SIZE_M: f64 = 0.0025;

/// Wait up to `limit` for `child` to exit; kill it (so a failing test leaves no solver behind)
/// and return `None` if it does not.
fn wait_with_deadline(child: &mut std::process::Child, limit: std::time::Duration) -> Option<std::process::ExitStatus> {
    let start = std::time::Instant::now();
    while start.elapsed() < limit {
        if let Some(status) = child.try_wait().expect("try_wait") {
            return Some(status);
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    let _ = child.kill();
    let _ = child.wait();
    None
}

fn spawn_watched(dir: &Path, stderr: Stdio) -> std::process::Child {
    worker().arg("run").arg(dir).arg("--watch-stdin").stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(stderr).spawn().expect("spawn worker")
}

/// Cancel from the app: the job is running (its first progress line is out) when the parent
/// closes the worker's stdin. The worker stops at once with exit 130 and a `cancelled`
/// error.json, and leaves no summary for the parent to mistake for a result.
#[test]
fn closing_stdin_mid_solve_cancels_the_job() {
    use std::io::BufRead;
    let dir = job_dir("cancel-mid-solve");
    std::fs::write(dir.join("request.json"), serde_json::to_vec(&slow_job("cli-cancel")).expect("request")).expect("write request");
    let mut child = spawn_watched(&dir, Stdio::piped());
    let stdout = child.stdout.take().expect("stdout");
    let mut first = String::new();
    std::io::BufReader::new(stdout).read_line(&mut first).expect("first progress line");
    let p: WireProgress = serde_json::from_str(first.trim()).expect("progress");
    assert_eq!(p.stage, WireStage::Validating);
    drop(child.stdin.take());
    let status = wait_with_deadline(&mut child, std::time::Duration::from_secs(5)).expect("the worker exits within 5 s of a cancel");
    assert_eq!(status.code(), Some(130));
    assert_eq!(read_error(&dir).code, WireErrorCode::Cancelled);
    assert!(!dir.join("results/summary.json").exists());
}

/// The parent died: its end of the worker's stdin and stderr closed together. Writing the
/// watchdog's message to the dead stderr must not stop it from exiting (an `eprintln!` there
/// panicked and left the solve running as an orphan).
#[test]
fn parent_death_with_stderr_closed_still_exits() {
    let dir = job_dir("parent-died");
    std::fs::write(dir.join("request.json"), serde_json::to_vec(&slow_job("cli-orphan")).expect("request")).expect("write request");
    let mut child = spawn_watched(&dir, Stdio::piped());
    drop(child.stderr.take());
    drop(child.stdin.take());
    // The progress pipe stays open but unread, as a dead parent would leave it.
    let status = wait_with_deadline(&mut child, std::time::Duration::from_secs(5)).expect("the worker exits within 5 s of its parent");
    assert_eq!(status.code(), Some(130), "the watchdog must exit the process, not just its own thread");
    assert_eq!(read_error(&dir).code, WireErrorCode::Cancelled);
    assert!(!dir.join("results/summary.json").exists());
}

#[test]
fn garbage_request_is_invalid_input() {
    let dir = job_dir("garbage");
    std::fs::write(dir.join("request.json"), b"{ not json").expect("write");
    let out = worker().arg("run").arg(&dir).stdin(Stdio::null()).output().expect("run");
    assert_eq!(out.status.code(), Some(1));
    assert!(out.stdout.is_empty());
    assert_eq!(read_error(&dir).code, WireErrorCode::InvalidInput);
}

/// A cube of side `s` metres at `[x0, 0, 0]`, faces `X_MIN` … `Z_MAX` with their analytic planes.
fn cube_body(id: &str, x0: f64, s: f64) -> WireBody {
    let positions_m =
        vec![[x0, 0.0, 0.0], [x0 + s, 0.0, 0.0], [x0 + s, s, 0.0], [x0, s, 0.0], [x0, 0.0, s], [x0 + s, 0.0, s], [x0 + s, s, s], [x0, s, s]];
    let triangles =
        vec![[0, 4, 7], [0, 7, 3], [1, 2, 6], [1, 6, 5], [0, 1, 5], [0, 5, 4], [3, 7, 6], [3, 6, 2], [0, 3, 2], [0, 2, 1], [4, 5, 6], [4, 6, 7]];
    let planes = [
        ("X_MIN", [x0, 0.0, 0.0], [-1.0, 0.0, 0.0]),
        ("X_MAX", [x0 + s, 0.0, 0.0], [1.0, 0.0, 0.0]),
        ("Y_MIN", [x0, 0.0, 0.0], [0.0, -1.0, 0.0]),
        ("Y_MAX", [x0, s, 0.0], [0.0, 1.0, 0.0]),
        ("Z_MIN", [x0, 0.0, 0.0], [0.0, 0.0, -1.0]),
        ("Z_MAX", [x0, 0.0, s], [0.0, 0.0, 1.0]),
    ];
    let faces = planes
        .iter()
        .map(|(name, point_m, normal)| WireFace {
            persistent_name: (*name).into(),
            inferred: false,
            cad_area_m2: Some(s * s),
            analytic: Some(WireAnalyticSurface::Plane { point_m: *point_m, normal: *normal }),
        })
        .collect();
    WireBody {
        id: id.into(),
        geometry: WireGeometry {
            positions_m,
            triangles,
            tri_face: vec![0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5],
            faces,
            cad_volume_m3: Some(s * s * s),
            weld_distance_m: 1e-9,
        },
        material: WireMaterial {
            name: "Steel".into(),
            young_pa: 200e9,
            poisson: 0.0,
            density_kg_m3: Some(7850.0),
            yield_pa: Some(250e6),
            conductivity_w_m_k: None,
            thermal_expansion_1_k: None,
            reference_temp_c: None,
            hardening_modulus_pa: None,
            specific_heat_j_kg_k: None,
        },
        mesh: None,
        shell: None,
    }
}

#[test]
fn suggest_ties_writes_the_touching_pair() {
    let dir = job_dir("suggest-ties");
    let req = WireSuggestTiesRequest {
        protocol_version: PROTOCOL_VERSION,
        bodies: vec![cube_body("A", 0.0, 0.01), cube_body("B", 0.01, 0.01), cube_body("C", 0.03, 0.01)],
        tolerance_m: 1e-4,
    };
    std::fs::write(dir.join("suggest_request.json"), serde_json::to_vec_pretty(&req).expect("request")).expect("write");
    let out = worker().arg("suggest-ties").arg(&dir).stdin(Stdio::null()).output().expect("run worker");
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    assert!(out.stdout.is_empty(), "stdout: {}", String::from_utf8_lossy(&out.stdout));
    let res: WireSuggestTiesResponse =
        serde_json::from_slice(&std::fs::read(dir.join("suggestions.json")).expect("suggestions.json")).expect("decode");
    assert_eq!(res.protocol_version, PROTOCOL_VERSION);
    assert_eq!(res.suggestions.len(), 1, "{res:#?}");
    let s = &res.suggestions[0];
    assert!(s.exact && s.gap_m < 1e-9, "{s:?}");
    assert!((s.overlap_area_m2 - 1e-4).abs() < 1e-7, "{s:?}");
    let mut ids = [s.main_body_id.as_str(), s.secondary_body_id.as_str()];
    ids.sort();
    assert_eq!(ids, ["A", "B"]);
    assert!(!dir.join("error.json").exists());
}

#[test]
fn suggest_ties_with_an_old_protocol_writes_error_json() {
    let dir = job_dir("suggest-ties-old");
    let req = serde_json::json!({ "protocol_version": 1, "bodies": [] });
    std::fs::write(dir.join("suggest_request.json"), serde_json::to_vec(&req).expect("request")).expect("write");
    let out = worker().arg("suggest-ties").arg(&dir).stdin(Stdio::null()).output().expect("run worker");
    assert_eq!(out.status.code(), Some(1));
    let err: WireError = serde_json::from_slice(&std::fs::read(dir.join("error.json")).expect("error.json")).expect("decode");
    assert_eq!(err.code, WireErrorCode::ProtocolMismatch);
    assert!(!dir.join("suggestions.json").exists());
}

#[test]
fn run_tied_assembly_writes_body_summaries() {
    let dir = job_dir("tied-assembly");
    let mut job = box_job("tied-assembly", Vec::new());
    job.geometry = WireGeometry {
        positions_m: Vec::new(),
        triangles: Vec::new(),
        tri_face: Vec::new(),
        faces: Vec::new(),
        cad_volume_m3: None,
        weld_distance_m: 1e-9,
    };
    job.mesh.target_size_m = Some(0.004);
    job.bodies = vec![cube_body("Left", 0.0, 0.01), cube_body("Right", 0.01, 0.01)];
    let r = |body: u32, face: &str| WireFaceRef { body, face: face.into() };
    job.ties = vec![WireTie { name: "Glue".into(), main: vec![r(1, "X_MIN")], secondary: vec![r(0, "X_MAX")], position_tolerance_m: None }];
    job.constraints = vec![WireConstraint::Fixed { name: "Clamp".into(), face_refs: vec![r(0, "X_MIN")], face_names: Vec::new() }];
    job.loads =
        vec![WireLoad::ForceOnFaces { name: "Pull".into(), face_refs: vec![r(1, "X_MAX")], face_names: Vec::new(), force_n: [1000.0, 0.0, 0.0] }];
    let out = run_job(&dir, &serde_json::to_value(&job).expect("job"));
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    let summary: WireResultSummary =
        serde_json::from_slice(&std::fs::read(dir.join("results").join("summary.json")).expect("summary")).expect("decode");
    let ids: Vec<&str> = summary.body_summaries.iter().map(|b| b.id.as_str()).collect();
    assert_eq!(ids, ["Left", "Right"]);
    // 1000 N over 100 mm² is 10 MPa in each cube.
    for b in &summary.body_summaries {
        assert!((b.max_von_mises_pa - 10e6).abs() < 1e-3 * 10e6, "{b:?}");
    }
    let nodes: usize = summary.body_summaries.iter().map(|b| b.node_count).sum();
    assert_eq!(nodes, summary.node_count);
}
