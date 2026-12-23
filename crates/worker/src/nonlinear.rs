//! Nonlinear static studies (Phase 4A): large deformation, bilinear (isotropic hardening)
//! plasticity and unilateral (penalty, augmented) contact pairs, solved by FieldCraft's
//! incremental Newton procedure ([`fieldcraft_solver::solve_nonlinear`]).
//!
//! # Contact-held bodies
//! A contact pair counts as a connection in the six-motion support check, so a body pressed
//! against a supported one by a load is accepted. At the start of the step its contact is still
//! open (no pressure, no stiffness), so such a body would make the first tangent singular. Every
//! group of bodies that its own supports and ties leave free therefore gets weak grounded springs
//! on all its nodes ([`add_stabilization`]): `1e-4 · E · L` in all (`E` the group's smallest
//! Young's modulus, `L` its bounding-box diagonal), far below the body's own axial stiffness
//! `E A / L`. They only start the solve: [`crate::seating`] releases them once the contact has
//! closed, and the force they still carry at the end is reported as a warning.
//!
//! # Frames
//! The surface field holds up to [`MAX_NONLINEAR_FRAMES`] converged increments, thinned evenly and
//! always ending with the final one. Every frame has the displacements, `von_mises_avg`,
//! `disp_mag`, `disp_x/y/z` and, with contact pairs, `contact_pressure`; the final frame also has
//! `von_mises_unavg`, `principal_max`, `principal_min` and, when a material yields,
//! `plastic_strain`.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;
use std::time::Instant;

use fieldcraft_fem::element::{Extrapolation, element_type, extrapolation};
use fieldcraft_model::contact::PENALTY_SCALE_RANGE;
use fieldcraft_model::{
    ArcConstraint, ArcLength, Contact, ContactSurfaces, Direction, ElementKind, Friction, Hardening, InitialPenetration, MAX_NONLINEAR_INCREMENTS,
    Model, NonlinearStatic, Plastic, Procedure, Set, Spring, Target,
};
use fieldcraft_solver::ElementStress;
use fieldcraft_solver::nonlinear::Frame;
use fx_sim_wire::{
    FIELD_CONTACT_PRESSURE, FIELD_PLASTIC_STRAIN, FieldLocation, SurfaceFrame, WireAnalysisType, WireArcLength, WireConstraint, WireContact,
    WireContactSummary, WireErrorCode, WireFaceRef, WireIncrementPoint, WireJob, WireLoad, WireMaterial, WireNonlinearSummary, WireResultSummary,
    WireStage, WireSurfaceField, default_initial_increment,
};

use crate::assembly::{Assembly, BodyLayout};
use crate::errors::WorkerError;
use crate::joint_check;
use crate::oracles::{self, Check, OracleResult, face_vertices, mean};
use crate::seating;
use crate::{
    Prepared, ProgressSink, SolveOutput, SurfaceMesh, Timing, active_loads, build_box_geometry_mm, held_motions, label_index, scalar_field,
    solver_limits, static_results, steel_no_poisson, tied, unheld_groups, validate_job, vec3_norm, vtu,
};

/// Name of the FieldCraft step of a nonlinear static study.
pub const NONLINEAR_STEP: &str = "nonlinear";
/// Most result frames a nonlinear surface field holds (the final increment always among them;
/// well under the `FXSF` cap [`fx_sim_wire::MAX_SURFACE_FRAMES`]).
pub const MAX_NONLINEAR_FRAMES: usize = 32;
/// Fewest decimals of a load-factor label ([`label_decimals`] raises it as a series needs).
pub const LOAD_LABEL_DECIMALS: usize = 2;
/// The smallest increment a cutback may reach (fraction of the full load).
pub const MIN_INCREMENT: f64 = 1e-4;
/// Newton iterations allowed per increment.
pub const MAX_ITERATIONS: u32 = 25;
/// The largest increment, unless the first is larger.
const MAX_INCREMENT: f64 = 0.25;
/// Largest Coulomb friction coefficient a contact pair may have.
pub const MAX_FRICTION: f64 = 2.0;
/// The range of a contact pair's penalty scale on the wire (FieldCraft accepts at most 1).
pub const PENALTY_SCALE_LIMITS: (f64, f64) = (1e-4, 1e4);
/// Total stabilization stiffness of a contact-held body over `E · L` (see the module docs).
pub const STABILIZATION_FRACTION: f64 = 1e-4;
/// Why contact needs a nonlinear study.
pub const CONTACT_NEEDS_NONLINEAR: &str = "Contact pairs require a Nonlinear Static study; use Bonded Ties for linear studies";

/// The FieldCraft contact pairs and stabilization springs of a prepared study.
#[derive(Debug, Clone, Default)]
pub struct ContactModel {
    /// Per contact pair: the FieldCraft contact name and the user's name.
    pub names: Vec<(String, String)>,
    pub stabilization: Vec<Stabilized>,
}

/// A group of bodies held only through contact, and the springs that steady it.
#[derive(Debug, Clone)]
pub struct Stabilized {
    /// `'B'` or `'B', 'C'`.
    pub label: String,
    /// The 1-based node labels the springs act on.
    pub nodes: Vec<u32>,
    /// The FieldCraft node set of `nodes`, and the springs on it for x, y and z.
    pub set: String,
    pub springs: Vec<String>,
    /// Spring stiffness per node and direction (N/m).
    pub stiffness_per_node: f64,
}

// ---------------------------------------------------------------- validation and model

/// The checks of a nonlinear static study: its increment settings, every material's hardening
/// modulus, then the common checks and the six-motion check (contact pairs count as joins).
pub fn validate_nonlinear_job(job: &WireJob, asm: &Assembly<'_>, initial_increment: f64, max_increments: u32) -> Result<(), WorkerError> {
    if !(initial_increment.is_finite() && (MIN_INCREMENT..=1.0).contains(&initial_increment)) {
        return Err(WorkerError::invalid_hint(
            Some("analysis"),
            format!("the initial increment must lie between {MIN_INCREMENT} and 1 (a fraction of the load), got {initial_increment}"),
            format!("Use an initial increment such as {}.", default_initial_increment()),
        ));
    }
    if !(1..=MAX_NONLINEAR_INCREMENTS).contains(&max_increments) {
        return Err(WorkerError::invalid(
            Some("analysis"),
            format!("the maximum number of increments must lie between 1 and {MAX_NONLINEAR_INCREMENTS}, got {max_increments}"),
        ));
    }
    for body in &asm.bodies {
        validate_hardening(body.material)?;
    }
    validate_job(job, asm)
}

/// A material's hardening modulus: finite, `>= 0`, below Young's modulus, and only with a
/// positive yield stress.
pub fn validate_hardening(m: &WireMaterial) -> Result<(), WorkerError> {
    let Some(h) = m.hardening_modulus_pa else {
        return Ok(());
    };
    if !(h.is_finite() && h >= 0.0) {
        return Err(WorkerError::invalid(Some(&m.name), format!("the hardening modulus must be a finite value >= 0 Pa, got {h}")));
    }
    if h >= m.young_pa {
        return Err(WorkerError::invalid_hint(
            Some(&m.name),
            format!("the hardening modulus ({h:e} Pa) must be below Young's modulus ({:e} Pa)", m.young_pa),
            "The hardening modulus is the slope of stress against plastic strain after yield; it is a small fraction of Young's modulus for metals.",
        ));
    }
    match m.yield_pa {
        Some(y) if y.is_finite() && y > 0.0 => Ok(()),
        _ => Err(WorkerError::invalid_hint(
            Some(&m.name),
            "a hardening modulus needs a positive yield stress",
            format!("Give material '{}' its yield stress, or remove the hardening modulus.", m.name),
        )),
    }
}

/// Warns once per material that has a yield stress but no hardening modulus: it stays elastic.
pub fn warn_elastic_materials(asm: &Assembly<'_>, warnings: &mut Vec<String>) {
    let mut seen = BTreeSet::new();
    for body in &asm.bodies {
        let m = body.material;
        if m.yield_pa.is_some() && m.hardening_modulus_pa.is_none() && seen.insert(m.name.as_str()) {
            warnings.push(format!(
                "Material '{}' has a yield stress but no hardening modulus, so it stays elastic in this nonlinear study; give it a hardening modulus (0 for perfectly plastic) to model yielding",
                m.name
            ));
        }
    }
}

/// FieldCraft's plasticity of `m`: bilinear with isotropic hardening when the study is nonlinear
/// (a nonlinear static study or an explicit drop test) and the material has both a yield stress
/// and a hardening modulus (validated beforehand).
pub fn fieldcraft_plastic(analysis: &WireAnalysisType, m: &WireMaterial) -> Option<Plastic> {
    if !(analysis.is_nonlinear() || analysis.is_drop_test()) {
        return None;
    }
    match (m.yield_pa, m.hardening_modulus_pa) {
        (Some(yield_stress), Some(hardening_modulus)) => Some(Plastic::Bilinear { yield_stress, hardening_modulus, hardening: Hardening::Isotropic }),
        _ => None,
    }
}

/// The FieldCraft procedure of a nonlinear static study.
pub fn procedure(nonlinear_geometry: bool, initial_increment: f64, max_increments: u32, line_search: bool) -> Procedure {
    Procedure::NonlinearStatic(NonlinearStatic {
        nonlinear_geometry,
        initial_increment,
        min_increment: MIN_INCREMENT,
        max_increment: initial_increment.max(MAX_INCREMENT),
        max_increments,
        max_iterations: MAX_ITERATIONS,
        line_search,
        ..NonlinearStatic::default()
    })
}

/// Largest load factor an arc-length step may stop at.
pub const MAX_ARC_LOAD_FACTOR: f64 = 1e3;

/// The step fraction at which the preload is complete and the service loads start (Phase 5B).
pub const PRELOAD_FRACTION: f64 = 0.5;

/// Load path of a preload: up to full value over the first half of the step, then held.
pub const PRELOAD_PATH: [[f64; 2]; 3] = [[0.0, 0.0], [PRELOAD_FRACTION, 1.0], [1.0, 1.0]];

/// Load path of a service load in a preloaded step: zero over the first half, then up to full.
pub const SERVICE_PATH: [[f64; 2]; 3] = [[0.0, 0.0], [PRELOAD_FRACTION, 0.0], [1.0, 1.0]];

/// The checks of a nonlinear study's load control (Phase 5B): an arc-length cap that is a positive
/// number up to [`MAX_ARC_LOAD_FACTOR`], no arc length together with preloads or contact pairs
/// (FieldCraft's arc-length steps find their own load factor and take neither), and preload names
/// that name active mechanical loads of the study.
pub fn validate_control(job: &WireJob, arc: Option<&WireArcLength>, preload_loads: &[String]) -> Result<(), WorkerError> {
    if let Some(arc) = arc {
        if !(arc.max_load_factor.is_finite() && arc.max_load_factor > 0.0 && arc.max_load_factor <= MAX_ARC_LOAD_FACTOR) {
            return Err(WorkerError::invalid_hint(
                Some("analysis"),
                format!("the arc-length maximum load factor must be a positive number up to {MAX_ARC_LOAD_FACTOR}, got {}", arc.max_load_factor),
                "Use 1 to stop at the full load.",
            ));
        }
        if !preload_loads.is_empty() {
            return Err(WorkerError::invalid_hint(
                Some("analysis"),
                "arc-length control finds its own load factor, so it cannot also apply preloads",
                "Use load control (no arc length) for a preloaded study, or remove the preloads.",
            ));
        }
        if let Some(first) = job.contacts.first() {
            return Err(WorkerError::invalid_hint(
                Some(&first.name),
                "arc-length control does not support contact pairs yet",
                "Use load control for a study with contact pairs, or bond the faces with a tie.",
            ));
        }
        if job.loads.iter().all(|l| l.is_thermal()) {
            return Err(WorkerError::invalid_hint(
                Some("analysis"),
                "arc-length control scales the loads, but the study has no mechanical load",
                "Add a force, pressure or other mechanical load to follow its equilibrium path.",
            ));
        }
    }
    // A pressure that turns with the deforming face cannot be given a load path of its own.
    let large_deformation = matches!(job.analysis, WireAnalysisType::NonlinearStatic { nonlinear_geometry: true, .. });
    if large_deformation
        && !preload_loads.is_empty()
        && let Some(pressure) = crate::active_loads(job).into_iter().find(|l| matches!(l, WireLoad::Pressure { .. }))
    {
        return Err(WorkerError::invalid_hint(
            Some(pressure.name()),
            format!("the pressure '{}' cannot be used in a study with preloads while large deformation is on", pressure.name()),
            "Turn large deformation off if the part hardly moves, or apply the pressure as a force on the face.",
        ));
    }
    let mut seen = BTreeSet::new();
    for name in preload_loads {
        if !seen.insert(name.as_str()) {
            return Err(WorkerError::invalid(Some(name), format!("load '{name}' is listed twice as a preload")));
        }
        let matches: Vec<&WireLoad> = job.loads.iter().filter(|l| l.name() == name).collect();
        match matches.as_slice() {
            [] => {
                return Err(WorkerError::invalid_hint(
                    Some(name),
                    format!("the preload '{name}' is not a load of the study"),
                    "List the names of the study's loads that act as preloads.",
                ));
            }
            [only] if only.is_thermal() => {
                return Err(WorkerError::invalid(Some(name), format!("the heat load '{name}' cannot be a preload of a nonlinear static study")));
            }
            [_only] => {}
            many => {
                return Err(WorkerError::invalid_hint(
                    Some(name),
                    format!("the preload name '{name}' is ambiguous: {} loads in the study are named '{name}'", many.len()),
                    "Give each load a unique name before selecting it as a preload.",
                ));
            }
        }
    }
    Ok(())
}

/// Sets the arc-length control or the preload load paths of a validated nonlinear `procedure`;
/// `named` holds every active load's FieldCraft name and user name.
pub fn apply_control(procedure: &mut Procedure, arc: Option<&WireArcLength>, preload_loads: &[String], named: &[(String, &str)]) {
    let Procedure::NonlinearStatic(nl) = procedure else {
        return;
    };
    if let Some(arc) = arc {
        nl.arc_length = Some(ArcLength {
            constraint: if arc.spherical { ArcConstraint::Spherical } else { ArcConstraint::Cylindrical },
            max_load_factor: arc.max_load_factor,
            displacement_limit: None,
        });
    }
    if !preload_loads.is_empty() {
        for (fc_name, user) in named {
            let path = if preload_loads.iter().any(|p| p == user) { PRELOAD_PATH } else { SERVICE_PATH };
            nl.load_paths.insert(fc_name.clone(), path.to_vec());
        }
    }
}

/// The checks of the contact pairs (any study): only in a nonlinear static study, unique
/// non-empty names, faces on both sides that exist and differ, friction in `0..=2` and a penalty
/// scale in `1e-4..=1e4`.
pub fn validate_contacts(job: &WireJob, asm: &Assembly<'_>) -> Result<(), WorkerError> {
    let Some(first) = job.contacts.first() else {
        return Ok(());
    };
    if !job.analysis.is_nonlinear() {
        return Err(WorkerError::invalid_hint(
            Some(&first.name),
            CONTACT_NEEDS_NONLINEAR,
            "Change the study to Nonlinear Static, or bond the touching faces with a tie.",
        ));
    }
    let mut names = BTreeSet::new();
    for contact in &job.contacts {
        let name = contact.name.as_str();
        if name.trim().is_empty() {
            return Err(WorkerError::invalid_hint(Some("contacts"), "every contact pair needs a name", "Name each contact pair."));
        }
        if !names.insert(name) {
            return Err(WorkerError::invalid_hint(
                Some(name),
                format!("two contact pairs are called '{name}'"),
                "Give each contact pair its own name.",
            ));
        }
        if contact.main.is_empty() || contact.secondary.is_empty() {
            return Err(WorkerError::invalid_hint(
                Some(name),
                "a contact pair needs faces on both its main and its secondary side",
                "Pick the faces of one body as the main side and the faces of the other body that may touch them as the secondary side.",
            ));
        }
        let main: BTreeSet<u32> = asm.resolve(name, &contact.main)?.into_iter().collect();
        let secondary: BTreeSet<u32> = asm.resolve(name, &contact.secondary)?.into_iter().collect();
        if let Some(&both) = main.intersection(&secondary).next() {
            return Err(WorkerError::invalid_hint(
                Some(name),
                format!("face '{}' is on both sides of the contact pair", asm.face_label(both)),
                "Put each face on one side of the contact pair only.",
            ));
        }
        if !(contact.friction.is_finite() && (0.0..=MAX_FRICTION).contains(&contact.friction)) {
            return Err(WorkerError::invalid(
                Some(name),
                format!("the friction coefficient must lie between 0 and {MAX_FRICTION}, got {}", contact.friction),
            ));
        }
        let (lo, hi) = PENALTY_SCALE_LIMITS;
        if let Some(scale) = contact.penalty_scale
            && !(scale.is_finite() && (lo..=hi).contains(&scale))
        {
            return Err(WorkerError::invalid(Some(name), format!("the penalty scale must lie between {lo:e} and {hi:e}, got {scale}")));
        }
    }
    Ok(())
}

/// FieldCraft's contact for a validated pair between the face sets `main` and `secondary`. A
/// penalty scale above FieldCraft's largest (1) is lowered to it, with a warning.
pub fn fieldcraft_contact(contact: &WireContact, main: String, secondary: String, warnings: &mut Vec<String>) -> Contact {
    let (lo, hi) = PENALTY_SCALE_RANGE;
    let asked = contact.penalty_scale.unwrap_or(1.0);
    let penalty_scale = asked.clamp(lo, hi);
    if penalty_scale != asked {
        warnings.push(format!("Contact '{}': penalty scale {asked} is above the solver's largest, {hi}, so {hi} is used", contact.name));
    }
    let friction = if contact.friction == 0.0 { Friction::NONE } else { Friction::coulomb(contact.friction) };
    Contact { surfaces: ContactSurfaces::Pair { main, secondary }, friction, penalty_scale, initial_penetration: InitialPenetration::Adjust }
}

/// Adds weak grounded springs to every group of tied bodies its own supports leave free (held
/// only through contact; see the module docs) and returns them.
pub fn add_stabilization(
    job: &WireJob,
    asm: &Assembly<'_>,
    model: &mut Model,
    node_ranges: &[Range<usize>],
    warnings: &mut Vec<String>,
) -> Result<Vec<Stabilized>, WorkerError> {
    let held = held_motions(job, asm)?;
    let mut out = Vec::new();
    for (gi, (group, _)) in unheld_groups(asm, &held, &asm.tie_links(&job.ties)).into_iter().enumerate() {
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        let mut young = f64::INFINITY;
        let mut nodes = Vec::new();
        for &b in &group {
            for p in asm.geometry.positions_m.get(asm.body_vertices(b)).unwrap_or_default() {
                for k in 0..3 {
                    lo[k] = lo[k].min(p[k]);
                    hi[k] = hi[k].max(p[k]);
                }
            }
            if let Some(body) = asm.bodies.get(b) {
                young = young.min(body.material.young_pa);
            }
            for n in node_ranges.get(b).cloned().unwrap_or(0..0) {
                nodes.push(u32::try_from(n + 1).map_err(|_| WorkerError::Internal(format!("node {n} has no u32 label")))?);
            }
        }
        let diag = vec3_norm([hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]]);
        let total = STABILIZATION_FRACTION * young * diag;
        if nodes.is_empty() || !(total.is_finite() && total > 0.0) {
            return Err(WorkerError::Internal(format!("cannot size the stabilization of {}", asm.bodies_label(&group))));
        }
        let stiffness_per_node = total / nodes.len() as f64;
        let set = format!("STAB_SET_{gi}");
        model.add_set(&set, Set { nodes: nodes.clone(), ..Set::default() })?;
        let springs: Vec<String> = (1..=3u8).map(|dof| format!("STAB_{gi}_{dof}")).collect();
        for (dof, name) in (1u8..).zip(&springs) {
            model.add_spring(
                name,
                Spring::Spring { first: Target::Set(set.clone()), second: None, direction: Direction::Dof(dof), stiffness: stiffness_per_node },
            )?;
        }
        let label = asm.bodies_label(&group);
        warnings.push(format!(
            "{label} {} held only through contact: weak stabilizing springs ({total:.3e} N/m in all, grounded) steady it while the contact closes and are then released",
            if group.len() == 1 { "is" } else { "are" }
        ));
        out.push(Stabilized { label, nodes, set, springs, stiffness_per_node });
    }
    Ok(out)
}

// ---------------------------------------------------------------- solve and results

/// Maps FieldCraft's non-convergence to [`WorkerError::NotConverged`]: an increment that could not
/// be cut back any further, and the step's caps on increments (`step `…`: … increments reached
/// the step's cap`) and on Newton iterations, which FieldCraft reports as limits.
fn solver_error(e: fieldcraft_solver::Error) -> WorkerError {
    use fieldcraft_solver::Error;
    match e {
        Error::NotConverged(message) => WorkerError::NotConverged { message },
        Error::Limit(message) if message.starts_with("step `") || message.contains("Newton iterations") => WorkerError::NotConverged { message },
        other => WorkerError::Solver(other),
    }
}

/// How a load-controlled solve's progress snapshot reads: `Load factor 0.420 of 1 reached`.
fn load_factor_label(st: &fieldcraft_model::progress::State) -> String {
    match st.total {
        Some(total) if st.stage == "Load factor" => format!("Load factor {:.3} of {} reached", st.done, crate::progress::count_text(total)),
        _ => st.line(),
    }
}

/// Piecewise-linear evaluation of a nonlinear load path at load factor `t` (clamped at endpoints).
fn eval_load_path(path: &[[f64; 2]], t: f64) -> f64 {
    let Some(first) = path.first() else {
        return t;
    };
    if t <= first[0] {
        return first[1];
    }
    for win in path.windows(2) {
        let (a, b) = (win[0], win[1]);
        if t <= b[0] {
            let dt = b[0] - a[0];
            if dt > 0.0 && dt.is_finite() {
                return a[1] + (b[1] - a[1]) * ((t - a[0]) / dt);
            }
            return b[1];
        }
    }
    path.last().map_or(t, |p| p[1])
}

/// Solve a prepared nonlinear static study and recover its frames, history and contact results.
pub fn solve_nonlinear_job(job: &WireJob, prepared: Prepared, progress: ProgressSink<'_>) -> Result<SolveOutput, WorkerError> {
    let Prepared {
        qmesh,
        mut model,
        mut warnings,
        mesh_elapsed_ms,
        cad_volume_error_rel,
        layout,
        tie_names,
        tie_mortar_weights,
        dual_ties,
        contacts,
        ..
    } = prepared;
    let WireAnalysisType::NonlinearStatic { nonlinear_geometry, ref arc_length, ref preload_loads, .. } = job.analysis else {
        return Err(WorkerError::Internal("a nonlinear solve of a study that is not nonlinear".into()));
    };
    // Load control: FieldCraft checks the load paths against the step's active loads, so they
    // are set once the loads exist.
    if arc_length.is_some() || !preload_loads.is_empty() {
        let named: Vec<(String, &str)> =
            active_loads(job).into_iter().enumerate().map(|(idx, l)| (crate::fc_load_name(idx, l.name()), l.name())).collect();
        let mut step =
            model.step(NONLINEAR_STEP).cloned().ok_or_else(|| WorkerError::Internal("the nonlinear study has no nonlinear step".into()))?;
        apply_control(&mut step.procedure, arc_length.as_ref(), preload_loads, &named);
        model.replace_step(step)?;
    }
    // Riks reports no load factor while it runs (its end is not known), so the bar shows the
    // elapsed-time heartbeat instead.
    let label = if arc_length.is_some() { "Solving Riks arc-length increments" } else { "Solving load increments" };
    progress(WireStage::Solving, label, 0.55);
    let solve_start = Instant::now();
    let (limits, threads) = solver_limits(job);
    let springs = &contacts.stabilization;
    let span = crate::progress::Span::default();
    let seated = crate::progress::Relay::new(WireStage::Solving, label, 0.55, 0.84)
        .label(&load_factor_label)
        .within(&span)
        .run(progress, || crate::progress::with_threads(threads, || seating::solve(&model, &limits, &contacts, &span)))?
        .map_err(solver_error)?;
    warnings.extend(seating::warnings(springs, &seated));
    let held = seating::holds(&seated);
    let springs = seating::final_springs(springs, seated.stiffness);
    let res = seated.result;
    let solve_elapsed_ms = solve_start.elapsed().as_millis() as u64;
    let history = res.nonlinear.as_ref().ok_or_else(|| WorkerError::Internal("the nonlinear solve returned no history".into()))?;

    progress(WireStage::RecoveringStress, "Recovering stresses", 0.85);
    let solver_idx = label_index(&res.nodes);

    // Per mesh node: equivalent plastic strain and contact pressure.
    let plastic = layout.materials.iter().any(|m| fieldcraft_plastic(&job.analysis, m).is_some());
    let peeq = nodal_plastic_strain(&qmesh.elements, qmesh.points.len(), &res.elements)?;
    // The integration points lie inside the elements, so their largest value misses a peak at the
    // surface; the nodal average can miss a peak inside. The larger of the two covers both.
    let max_plastic_strain = res.elements.iter().flat_map(|e| &e.plastic_strain).chain(&peeq).copied().fold(0.0, f64::max);
    let has_contacts = !contacts.names.is_empty();
    let final_pressure = has_contacts.then(|| nodal_contact_pressure(&res.contacts, qmesh.points.len()));

    let timing = Timing { mesh_elapsed_ms, solve_elapsed_ms, cad_volume_error_rel };
    let mut results = static_results(job, &qmesh, &layout, &res, warnings, &tie_names, timing);
    let summary = &mut results.summary;
    let surface_field = &mut results.surface_field;
    count_yielding(summary, &layout, &res.elements, &peeq, held);
    // Stresses of a body that artificial springs hold say nothing about its margins.
    let withheld = (!held).then(|| WireJob { fatigue: None, ..job.clone() });
    let job = withheld.as_ref().unwrap_or(job);
    if !held {
        summary.min_safety_factor = None;
        summary.body_summaries.iter_mut().for_each(|b| b.min_safety_factor = None);
    }

    // History: one point per converged increment (frame k + 1 is converged increment k).
    let converged: Vec<_> = history.increments.iter().filter(|i| i.converged).collect();
    let final_load_factor = converged.last().map_or(0.0, |i| i.load_factor);
    let load_paths: BTreeMap<String, Vec<[f64; 2]>> = match model.step(NONLINEAR_STEP).map(|s| &s.procedure) {
        Some(Procedure::NonlinearStatic(nl)) => nl.load_paths.clone(),
        _ => BTreeMap::new(),
    };
    let load_scale = |name: &str| -> f64 { load_paths.get(name).map_or(final_load_factor, |path| eval_load_path(path, final_load_factor)) };
    // A study that unloads ends near zero force and stress: round-off is judged by what the part
    // carried on the way (a hundredth of the force, so a softening study is still judged by its end).
    let carried = history.frames.iter().map(|f| increment_point(f, 0));
    let (force, stress) = carried.fold((0.0, 0.0), |(f, s): (f64, f64), p| (f.max(p.reaction_force_mag_n), s.max(p.max_von_mises_pa)));
    if summary.max_von_mises_pa < 1e-6 * stress {
        summary.stress_jump = None;
        summary.warnings.retain(|w| !w.starts_with(crate::diagnostics::STRESS_JUMP_WARNING));
    }
    crate::apply_equilibrium_diagnostics_full(
        summary,
        &model,
        NONLINEAR_STEP,
        &qmesh,
        &layout,
        &res,
        0.01 * force,
        nonlinear_geometry,
        &load_scale,
        &springs,
    );
    let dual = joint_check::DualTies { ties: &dual_ties, names: &tie_names, weights: &tie_mortar_weights };
    if !held {
        summary.warnings.extend(joint_check::unchecked(&dual, "only artificial springs hold a body at the end of the study"));
    } else if summary.max_von_mises_pa >= 1e-6 * stress {
        // Below that it is stress left by rounding, no joint's error.
        let mut solved = joint_check::Solved::step(&model, NONLINEAR_STEP, &qmesh, &res);
        solved.displaced = nonlinear_geometry;
        let part = joint_check::Part::of(&res, &load_scale);
        summary
            .warnings
            .extend(crate::progress::with_threads(threads, || joint_check::warnings(&dual, &solved, &part, &limits)).map_err(WorkerError::Solver)?);
    }
    let mut points = Vec::with_capacity(converged.len());
    for (k, inc) in converged.iter().enumerate() {
        let iterations = inc.iterations.len();
        if let Some(frame) = history.frames.get(k + 1) {
            points.push(increment_point(frame, iterations));
        } else if k + 1 == converged.len() {
            points.push(WireIncrementPoint {
                load_factor: inc.load_factor,
                max_displacement_m: summary.max_displacement_m,
                max_von_mises_pa: summary.max_von_mises_pa,
                reaction_force_mag_n: vec3_norm(res.reaction_total),
                iterations,
            });
        }
    }
    let contact_summaries = res
        .contacts
        .iter()
        .map(|c| {
            let name = contacts.names.iter().find(|(fc, _)| *fc == c.name).map_or_else(|| c.name.clone(), |(_, user)| user.clone());
            let closed = c.closed();
            WireContactSummary {
                name,
                closed_nodes: closed,
                open_nodes: c.nodes.len().saturating_sub(closed),
                max_pressure_pa: c.pressure.iter().copied().filter(|p| p.is_finite()).fold(0.0, f64::max),
                normal_force_n: c.normal_force,
                max_penetration_m: c.penetration,
            }
        })
        .collect();
    summary.nonlinear = Some(WireNonlinearSummary {
        nonlinear_geometry,
        converged_increments: converged.len(),
        total_iterations: history.iterations,
        cutbacks: history.increments.iter().filter(|i| !i.converged).count(),
        final_load_factor,
        max_plastic_strain,
        history: points,
        contacts: contact_summaries,
    });
    let peak_lambda = converged.iter().map(|i| i.load_factor).filter(|v| v.is_finite()).fold(final_load_factor, f64::max);
    if let Some(warning) = load_factor_warning(arc_length.as_ref(), final_load_factor, peak_lambda) {
        summary.warnings.push(warning);
    }
    if let Some(points) = res.nonlinear.as_ref().map(|h| &h.critical_points)
        && !points.is_empty()
    {
        let list: Vec<String> = points.iter().map(|p| format!("{:?} at λ = {:.4}", p.kind, p.load_factor)).collect();
        summary.warnings.push(format!("The equilibrium path passed critical points: {}", list.join(", ")));
    }

    // Frames: the thinned converged increments, then the final state with every field.
    let surface = SurfaceMesh::new(&qmesh);
    let mut frames: Vec<SurfaceFrame> = Vec::new();
    let mut earlier: Vec<&Frame> = history.frames.iter().skip(1).collect();
    if earlier.last().is_some_and(|f| f.load_factor == final_load_factor) {
        earlier.pop();
    }
    // Frame `idx` of `earlier` is history point `idx` (and the final state the last point) when
    // every converged increment kept its frame, as FieldCraft does.
    let aligned = history.frames.len() > converged.len();
    let picks = thin_indices(earlier.len(), MAX_NONLINEAR_FRAMES - 1);
    let factors: Vec<f64> = picks.iter().filter_map(|&idx| earlier.get(idx).map(|f| f.load_factor)).chain([final_load_factor]).collect();
    let decimals = label_decimals(&factors, LOAD_LABEL_DECIMALS);
    for idx in picks {
        if let Some(frame) = earlier.get(idx) {
            let mut f = increment_frame(&surface, &solver_idx, frame, has_contacts, decimals);
            f.sample_index = u32::try_from(idx).ok().filter(|_| aligned);
            frames.push(f);
        }
    }
    let mut last = surface_field.frames.pop().ok_or_else(|| WorkerError::Internal("the static results have no frame".into()))?;
    last.label = load_label(final_load_factor, decimals);
    last.value = Some(final_load_factor).filter(|v| v.is_finite());
    last.sample_index =
        summary.nonlinear.as_ref().and_then(|nl| nl.history.len().checked_sub(1)).and_then(|k| u32::try_from(k).ok()).filter(|_| aligned);
    if plastic {
        let values = surface.mesh_node.iter().map(|&n| peeq.get(n as usize).copied().unwrap_or(0.0) as f32).collect();
        last.fields.push(scalar_field(FIELD_PLASTIC_STRAIN, "", FieldLocation::Node, values));
    }
    if let Some(p) = &final_pressure {
        let values = surface.mesh_node.iter().map(|&n| p.get(n as usize).copied().unwrap_or(0.0) as f32).collect();
        last.fields.push(scalar_field(FIELD_CONTACT_PRESSURE, "Pa", FieldLocation::Node, values));
    }
    frames.push(last);
    surface_field.frames = frames;

    let volume_vtu = if job.export_volume_vtu {
        Some(vtu::nonlinear_volume_vtu(&qmesh, &res, &layout.cell_body_ids(), &peeq, final_pressure.as_deref())?)
    } else {
        None
    };
    let plastic_field: Vec<(&str, &[f64])> = if plastic { vec![(FIELD_PLASTIC_STRAIN, &peeq)] } else { Vec::new() };
    results.finish(job, &qmesh, &res, volume_vtu, &plastic_field)
}

/// Warning when the final converged load factor falls short of or overshoots the target load factor.
fn load_factor_warning(arc_length: Option<&WireArcLength>, final_load_factor: f64, peak_lambda: f64) -> Option<String> {
    let target = arc_length.map_or(1.0, |a| a.max_load_factor);
    let scale = target.abs().max(1.0);
    let tol = 1e-4 * scale;
    let over_tol = 1e-3 * scale;
    let pct = if target.abs() > 0.0 { 100.0 * final_load_factor / target } else { 0.0 };

    if final_load_factor < target - tol {
        let unload = if peak_lambda > final_load_factor + tol {
            format!(" (peak λ = {peak_lambda:.4} before unloading/snap-through)")
        } else {
            String::new()
        };
        let msg = if arc_length.is_some() {
            format!(
                "The arc-length solve ended at load factor λ = {final_load_factor:.4} ({pct:.1}% of target λ = {target:.4}){unload}; the displayed results are at λ = {final_load_factor:.4}"
            )
        } else {
            format!(
                "The nonlinear solve reached load factor λ = {final_load_factor:.4} of target λ = {target:.4} ({pct:.1}% of the load){unload}; the displayed results are at that load"
            )
        };
        return Some(msg);
    }

    if final_load_factor > target + over_tol {
        let kind = if arc_length.is_some() { "arc-length" } else { "nonlinear" };
        return Some(format!(
            "The {kind} solve overshot the target load factor λ = {target:.4} and finished at λ = {final_load_factor:.4} ({pct:.1}% of target); the displayed results are at the overshot load — use a smaller initial load step to land closer to the target"
        ));
    }

    None
}

/// `λ = 0.25`: the label of a frame at load factor `lf`.
pub fn load_label(lf: f64, decimals: usize) -> String {
    format!("λ = {lf:.decimals$}")
}

/// Most decimals a series' frame labels are printed with.
pub const MAX_LABEL_DECIMALS: usize = 12;

/// The fewest decimals, at least `min` (and at most [`MAX_LABEL_DECIMALS`] unless `min` is
/// more), that print any two different values of `values` differently, so no two frames of a
/// series share a label: a sweep at 100.01–100.04 Hz needs 2 where 1 prints every point as
/// `100.0 Hz`. Equal values always share their text.
pub fn label_decimals(values: &[f64], min: usize) -> usize {
    let cap = MAX_LABEL_DECIMALS.max(min);
    let distinct = |decimals: usize| {
        let mut seen: BTreeMap<String, u64> = BTreeMap::new();
        values.iter().all(|v| *seen.entry(format!("{v:.decimals$}")).or_insert(v.to_bits()) == v.to_bits())
    };
    (min..=cap).find(|&d| distinct(d)).unwrap_or(cap)
}

/// At most `max` indices of `0..n`, evenly spread and always including the last.
pub fn thin_indices(n: usize, max: usize) -> Vec<usize> {
    if n <= max {
        return (0..n).collect();
    }
    if max <= 1 {
        return vec![n - 1];
    }
    (0..max).map(|k| (k * (n - 1) + (max - 1) / 2) / (max - 1)).collect()
}

/// The history point of a converged increment's frame.
fn increment_point(frame: &Frame, iterations: usize) -> WireIncrementPoint {
    let max_displacement_m = frame.displacement.iter().map(|u| vec3_norm(*u)).fold(0.0, f64::max);
    let max_von_mises_pa = frame.stress.iter().map(fieldcraft_fem::von_mises).filter(|v| v.is_finite()).fold(0.0, f64::max);
    let mut reaction = [0.0; 3];
    for (_, f) in &frame.reaction {
        for (acc, fk) in reaction.iter_mut().zip(f) {
            *acc += fk;
        }
    }
    WireIncrementPoint { load_factor: frame.load_factor, max_displacement_m, max_von_mises_pa, reaction_force_mag_n: vec3_norm(reaction), iterations }
}

/// The surface frame of a converged increment: displacements, `von_mises_avg` (when the frame
/// kept its stress), `disp_*` and, with contact pairs, `contact_pressure`.
fn increment_frame(surface: &SurfaceMesh, solver_idx: &BTreeMap<u32, usize>, frame: &Frame, has_contacts: bool, decimals: usize) -> SurfaceFrame {
    let nv = surface.mesh_node.len();
    let mut displacements_m = Vec::with_capacity(nv);
    let mut vm = Vec::with_capacity(nv);
    for &n in &surface.mesh_node {
        let ri = solver_idx.get(&(n + 1)).copied();
        let u = ri.and_then(|ri| frame.displacement.get(ri)).copied().unwrap_or_default();
        displacements_m.push([u[0] as f32, u[1] as f32, u[2] as f32]);
        vm.push(ri.and_then(|ri| frame.stress.get(ri)).map_or(0.0, |s| fieldcraft_fem::von_mises(s) as f32));
    }
    let disp_mag: Vec<f32> = displacements_m.iter().map(|u| (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt()).collect();
    let max_displacement_m = disp_mag.iter().copied().filter(|v| v.is_finite()).fold(0.0, f32::max);
    let comp = |c: usize| displacements_m.iter().map(|u| u[c]).collect::<Vec<f32>>();
    let mut fields = Vec::with_capacity(6);
    if frame.has_stress() {
        fields.push(scalar_field("von_mises_avg", "Pa", FieldLocation::Node, vm));
    }
    fields.push(scalar_field("disp_mag", "m", FieldLocation::Node, disp_mag));
    fields.push(scalar_field("disp_x", "m", FieldLocation::Node, comp(0)));
    fields.push(scalar_field("disp_y", "m", FieldLocation::Node, comp(1)));
    fields.push(scalar_field("disp_z", "m", FieldLocation::Node, comp(2)));
    if has_contacts && frame.has_contacts() {
        let max_node = surface.mesh_node.iter().copied().max().map_or(0, |n| n as usize + 1);
        let p = nodal_contact_pressure(&frame.contacts, max_node);
        let values = surface.mesh_node.iter().map(|&n| p.get(n as usize).copied().unwrap_or(0.0) as f32).collect();
        fields.push(scalar_field(FIELD_CONTACT_PRESSURE, "Pa", FieldLocation::Node, values));
    }
    SurfaceFrame {
        label: load_label(frame.load_factor, decimals),
        displacements_m,
        max_displacement_m,
        fields,
        value: Some(frame.load_factor).filter(|v| v.is_finite()),
        sample_index: None,
    }
}

/// Per mesh node (0-based, `n` nodes): the largest contact pressure any contact puts on it (zero
/// off the secondary surfaces).
fn nodal_contact_pressure(contacts: &[fieldcraft_solver::contact::ContactResult], n: usize) -> Vec<f64> {
    let mut out = vec![0.0_f64; n];
    for c in contacts {
        for (&label, &p) in c.nodes.iter().zip(&c.pressure) {
            if let Some(slot) = (label as usize).checked_sub(1).and_then(|i| out.get_mut(i))
                && p.is_finite()
            {
                *slot = slot.max(p);
            }
        }
    }
    out
}

/// Makes the safety factors count the yielding on the way, which the final stress does not show
/// after unloading: with isotropic hardening a body with plastic strain `εp` has reached the
/// stress `σy + H εp`, so its factor is at most `σy / (σy + H εp)`. Yielded bodies are reported; the factors are
/// withheld later when the contact does not hold every body (`held`).
fn count_yielding(summary: &mut WireResultSummary, layout: &BodyLayout, stresses: &[ElementStress], peeq: &[f64], held: bool) {
    for (b, material) in layout.materials.iter().enumerate() {
        let (Some(yield_pa), Some(hardening)) = (material.yield_pa, material.hardening_modulus_pa) else { continue };
        let of_body = |label: u32| layout.elem_ranges.get(b).is_some_and(|r| (label as usize).checked_sub(1).is_some_and(|e| r.contains(&e)));
        let nodal = layout.node_ranges.get(b).and_then(|r| peeq.get(r.clone())).unwrap_or_default();
        let strain = stresses.iter().filter(|e| of_body(e.label)).flat_map(|e| &e.plastic_strain).chain(nodal).copied().fold(0.0, f64::max);
        if strain <= 0.0 {
            continue;
        }
        let reached = yield_pa / (yield_pa + hardening * strain);
        let lower = |factor: Option<f64>| Some(factor.map_or(reached, |f| f.min(reached)));
        if let Some(body) = summary.body_summaries.get_mut(b) {
            // The factor of the whole study is withheld when another body has none.
            body.min_safety_factor = lower(body.min_safety_factor);
            summary.min_safety_factor = summary.min_safety_factor.map(|f| f.min(reached));
        } else {
            summary.min_safety_factor = lower(summary.min_safety_factor);
        }
        let name = if layout.is_multi() { format!("Body '{}'", layout.ids.get(b).map_or("", String::as_str)) } else { "The part".to_owned() };
        summary.warnings.push(format!(
            "{name} has yielded: its largest plastic strain is {:.3}%{}",
            100.0 * strain,
            if held { ", and its safety factor counts the highest stress it has reached, not only the final one" } else { "" }
        ));
    }
}

/// Per mesh node (0-based, `n` nodes): the equivalent plastic strain, recovered as the solver
/// recovers nodal stress. Each element's integration-point values are extrapolated linearly to its
/// own nodes, then averaged over the elements around a node. Bodies never share nodes, so the
/// average stays within one body.
///
/// Plastic strain cannot be negative, so an extrapolated value below zero counts as zero. In an
/// element cut by the elastic-plastic boundary this cannot overshoot at a corner: replacing the
/// negative part of a linear field by zero at the far points only lowers the corner value.
fn nodal_plastic_strain(elements: &[Vec<u32>], n: usize, stresses: &[ElementStress]) -> Result<Vec<f64>, WorkerError> {
    let mut maps: Vec<(ElementKind, Extrapolation)> = Vec::new();
    let mut sum = vec![0.0; n];
    let mut count = vec![0usize; n];
    for (e, conn) in elements.iter().enumerate() {
        let Some(es) = u32::try_from(e + 1)
            .ok()
            .and_then(|label| stresses.binary_search_by_key(&label, |s| s.label).ok())
            .and_then(|at| stresses.get(at))
            .filter(|es| !es.plastic_strain.is_empty())
        else {
            continue;
        };
        if !maps.iter().any(|(kind, _)| *kind == es.kind) {
            let ty = element_type(es.kind).map_err(|e| WorkerError::Internal(e.to_string()))?;
            maps.push((es.kind, extrapolation(ty, ty.full).map_err(|e| WorkerError::Internal(e.to_string()))?));
        }
        let Some((_, map)) = maps.iter().find(|(kind, _)| *kind == es.kind) else { continue };
        if es.plastic_strain.len() != map.points || es.plastic_strain.iter().any(|v| !v.is_finite()) {
            return Err(WorkerError::Internal(format!("element {} has no usable plastic strain at its {} integration points", es.label, map.points)));
        }
        for (&node, weights) in conn.iter().zip(map.weights.chunks_exact(map.points)) {
            if let (Some(s), Some(c)) = (sum.get_mut(node as usize), count.get_mut(node as usize)) {
                *s += weights.iter().zip(&es.plastic_strain).map(|(w, v)| w * v).sum::<f64>().max(0.0);
                *c += 1;
            }
        }
    }
    Ok(sum.iter().zip(&count).map(|(s, &c)| if c > 0 { s / c as f64 } else { 0.0 }).collect())
}

// ---------------------------------------------------------------- oracles

/// Young's modulus, yield stress and hardening modulus of the elastoplastic bar (Pa).
const BAR_E: f64 = 200e9;
const BAR_YIELD: f64 = 200e6;
const BAR_HARDENING: f64 = 20e9;
/// Axial force on the `10 × 10 mm` bar (N): `σ = 250 MPa`.
const BAR_FORCE: f64 = 25_000.0;
/// Bar length (m).
const BAR_LENGTH: f64 = 0.1;

fn solve(job: &WireJob) -> OracleResult<SolveOutput> {
    Ok(crate::SimBackend::solve(&crate::FieldCraftBackend, job, &mut crate::no_progress())?)
}

fn nonlinear_of(out: &SolveOutput) -> OracleResult<&WireNonlinearSummary> {
    out.summary.nonlinear.as_ref().ok_or_else(|| "a nonlinear solve returned no nonlinear summary".into())
}

/// Values of node field `name` in the last frame of `field`.
fn final_node_field(field: &WireSurfaceField, name: &str) -> OracleResult<Vec<f64>> {
    let last = field.frames.len().checked_sub(1).ok_or("the surface field has no frames")?;
    let f = field.field(last, name).ok_or_else(|| format!("the final frame has no '{name}'"))?;
    Ok(f.values.iter().map(|v| f64::from(*v)).collect())
}

/// Mean final-frame value of node field `name` over CAD face `face`.
fn final_face_mean(field: &WireSurfaceField, name: &str, face: &str) -> OracleResult<f64> {
    let values = final_node_field(field, name)?;
    Ok(mean(face_vertices(field, face)?.into_iter().filter_map(|v| values.get(v).copied())))
}

/// Steel with `ν = 0`, `σy = 200 MPa` and `H = 20 GPa` (bilinear, isotropic hardening).
pub fn plastic_steel() -> WireMaterial {
    WireMaterial {
        name: "Steel-Plastic".into(),
        young_pa: BAR_E,
        yield_pa: Some(BAR_YIELD),
        hardening_modulus_pa: Some(BAR_HARDENING),
        ..steel_no_poisson()
    }
}

/// A `100 × 10 × 10 mm` bar on rollers (`x` at `X_MIN`, `y` at `Y_MIN`, `z` at `Z_MIN`), pulled
/// `25 kN` at `X_MAX`, small strain.
pub fn plastic_bar_job() -> WireJob {
    let mut job = oracles::job(
        "oracle-nonlinear-plastic-bar",
        build_box_geometry_mm(100.0, 10.0, 10.0),
        oracles::mesh(0.005),
        vec![
            oracles::roller("Hold x", &["X_MIN"], [Some(0.0), None, None]),
            oracles::roller("Hold y", &["Y_MIN"], [None, Some(0.0), None]),
            oracles::roller("Hold z", &["Z_MIN"], [None, None, Some(0.0)]),
        ],
        vec![WireLoad::ForceOnFaces { name: "Pull".into(), face_refs: Vec::new(), face_names: vec!["X_MAX".into()], force_n: [BAR_FORCE, 0.0, 0.0] }],
    );
    job.material = plastic_steel();
    job.analysis = WireAnalysisType::NonlinearStatic {
        nonlinear_geometry: false,
        initial_increment: default_initial_increment(),
        max_increments: 40,
        line_search: false,
        arc_length: None,
        preload_loads: Vec::new(),
    };
    job
}

/// `εp = (σ − σy) / H` of the bar.
pub fn plastic_bar_strain() -> f64 {
    (BAR_FORCE / 1e-4 - BAR_YIELD) / BAR_HARDENING
}

/// `δ = (σ / E + εp) L` of the bar (m).
pub fn plastic_bar_elongation() -> f64 {
    (BAR_FORCE / 1e-4 / BAR_E + plastic_bar_strain()) * BAR_LENGTH
}

/// Gate 10 (1): the elastoplastic bar's plastic strain and elongation.
pub fn plastic_bar_oracle() -> OracleResult<Vec<Check>> {
    let out = solve(&plastic_bar_job())?;
    let nl = nonlinear_of(&out)?;
    let delta = final_face_mean(&out.surface_field, "disp_x", "X_MAX")?;
    let surface_peeq = final_face_mean(&out.surface_field, FIELD_PLASTIC_STRAIN, "Y_MAX")?;
    Ok(vec![
        Check::new("bar equivalent plastic strain (max)", nl.max_plastic_strain, plastic_bar_strain(), 0.01),
        Check::new("bar plastic strain on the surface (mean)", surface_peeq, plastic_bar_strain(), 0.01),
        Check::new("bar elongation δ (m)", delta, plastic_bar_elongation(), 0.01),
        Check::new("bar final load factor", nl.final_load_factor, 1.0, 1e-12),
        Check::new("bar history has ≥ 2 increments", f64::from(u8::from(nl.history.len() >= 2)), 1.0, 0.0),
    ])
}

/// Cantilever length, width and thickness (m) of the large-deflection oracle.
const BEAM: (f64, f64, f64) = (0.2, 0.01, 0.004);

/// Tip force of the large-deflection cantilever: `P L² / (E I) = 1`.
pub fn beam_tip_force() -> f64 {
    let (l, b, h) = BEAM;
    let ei = steel_no_poisson().young_pa * b * h * h * h / 12.0;
    ei / (l * l)
}

/// A `200 × 10 × 4 mm` steel cantilever clamped at `X_MIN`, tip force in `z` (`P L² / EI = 1`).
pub fn large_deflection_job(nonlinear: bool) -> WireJob {
    let mut job = oracles::job(
        "oracle-nonlinear-cantilever",
        build_box_geometry_mm(200.0, 10.0, 4.0),
        oracles::mesh(0.004),
        vec![oracles::fixed("Clamp", &["X_MIN"])],
        vec![WireLoad::ForceOnFaces {
            name: "Tip".into(),
            face_refs: Vec::new(),
            face_names: vec!["X_MAX".into()],
            force_n: [0.0, 0.0, beam_tip_force()],
        }],
    );
    job.material = steel_no_poisson();
    if nonlinear {
        job.analysis = WireAnalysisType::NonlinearStatic {
            nonlinear_geometry: true,
            initial_increment: 0.1,
            max_increments: 40,
            line_search: false,
            arc_length: None,
            preload_loads: Vec::new(),
        };
    }
    job
}

/// Vertical tip deflection of a cantilever under a fixed-direction tip load `P L² / EI = 1`, over
/// `L` (the elastica; Bisshopp & Drucker, Q. Appl. Math. 3:272, 1945).
pub const ELASTICA_TIP_RATIO: f64 = 0.30172;

/// Gate 10 (2): the large-deflection cantilever deflects less than linear theory says.
pub fn large_deflection_oracle() -> OracleResult<Vec<Check>> {
    let linear = solve(&large_deflection_job(false))?;
    let out = solve(&large_deflection_job(true))?;
    let nl = nonlinear_of(&out)?;
    let linear_tip = mean(
        face_vertices(&linear.surface_field, "X_MAX")?
            .into_iter()
            .filter_map(|v| oracles::node_field(&linear.surface_field, "disp_z").ok()?.get(v).copied()),
    );
    let nonlinear_tip = final_face_mean(&out.surface_field, "disp_z", "X_MAX")?;
    Ok(vec![
        Check::at_most("nonlinear over linear tip deflection (< 1)", nonlinear_tip / linear_tip, 0.999),
        Check::new("nonlinear tip deflection over L (elastica 0.3017)", nonlinear_tip / BEAM.0, ELASTICA_TIP_RATIO, 0.03),
        Check::new("cantilever final load factor", nl.final_load_factor, 1.0, 1e-12),
        Check::new("cantilever surface frames ≥ 3", f64::from(u8::from(out.surface_field.frames.len() >= 3)), 1.0, 0.0),
    ])
}

/// Size of the contact blocks (mm).
const BLOCK_MM: f64 = 20.0;
/// Compression force on block B (N).
const PRESS_N: f64 = 1000.0;

fn refs(body: u32, face: &str) -> Vec<WireFaceRef> {
    vec![tied::face(body, face)]
}

fn roller_refs(name: &str, refs: Vec<WireFaceRef>, values_m: [Option<f64>; 3]) -> WireConstraint {
    WireConstraint::Displacement { name: name.into(), face_refs: refs, face_names: Vec::new(), values_m }
}

/// Frictionless contact from A's `+x` face (main) to B's `−x` face (secondary).
pub fn block_contact() -> WireContact {
    WireContact { name: "Blocks".into(), main: refs(0, "X_MAX"), secondary: refs(1, "X_MIN"), friction: 0.0, penalty_scale: None }
}

/// Two `20 mm` steel (`ν = 0`) blocks touching at `x = 20 mm`: A clamped at `x = 0`, B on
/// rollers on its `−y` and `−z` faces, frictionless contact between them. `push_n` presses B's
/// `+x` face towards A; `pull_m` instead moves it away by that much.
pub fn contact_blocks_job(id: &str, push_n: Option<f64>, pull_m: Option<f64>) -> WireJob {
    let mut constraints = vec![
        WireConstraint::Fixed { name: "Clamp A".into(), face_refs: refs(0, "X_MIN"), face_names: Vec::new() },
        roller_refs("B on y", refs(1, "Y_MIN"), [None, Some(0.0), None]),
        roller_refs("B on z", refs(1, "Z_MIN"), [None, None, Some(0.0)]),
    ];
    if let Some(d) = pull_m {
        constraints.push(roller_refs("Pull B", refs(1, "X_MAX"), [Some(d), None, None]));
    }
    let loads = push_n
        .map(|f| WireLoad::ForceOnFaces { name: "Press".into(), face_refs: refs(1, "X_MAX"), face_names: Vec::new(), force_n: [-f, 0.0, 0.0] })
        .into_iter()
        .collect();
    let mut job = tied::assembly_job(
        id,
        vec![
            tied::box_body("A", [BLOCK_MM; 3], [0.0; 3], steel_no_poisson(), Some(0.005)),
            tied::box_body("B", [BLOCK_MM; 3], [BLOCK_MM, 0.0, 0.0], steel_no_poisson(), Some(0.005)),
        ],
        Vec::new(),
        0.005,
        constraints,
        loads,
    );
    job.material = steel_no_poisson();
    job.contacts = vec![block_contact()];
    job.analysis = WireAnalysisType::nonlinear_default();
    job
}

/// `p = F / A` of the pressed blocks (Pa).
pub fn block_pressure() -> f64 {
    PRESS_N / (BLOCK_MM * BLOCK_MM * 1e-6)
}

fn contact_of(nl: &WireNonlinearSummary) -> OracleResult<&WireContactSummary> {
    nl.contacts.first().ok_or_else(|| "no contact summary".into())
}

/// Gate 10 (3a): pressed blocks close the contact and carry the force at `F / A`.
pub fn contact_press_oracle() -> OracleResult<Vec<Check>> {
    let out = solve(&contact_blocks_job("oracle-nonlinear-contact-press", Some(PRESS_N), None))?;
    let nl = nonlinear_of(&out)?;
    let c = contact_of(nl)?;
    let pressure = final_face_mean(&out.surface_field, FIELD_CONTACT_PRESSURE, "B::X_MIN")?;
    Ok(vec![
        Check::new("pressed blocks: closed contact nodes > 0", f64::from(u8::from(c.closed_nodes > 0)), 1.0, 0.0),
        Check::new("pressed blocks: contact normal force (N)", c.normal_force_n, PRESS_N, 0.02),
        Check::at_most("pressed blocks: largest penetration (m)", c.max_penetration_m, 1e-5),
        Check::new("pressed blocks: mean contact pressure (Pa)", pressure, block_pressure(), 0.02),
        Check::new("pressed blocks: final load factor", nl.final_load_factor, 1.0, 1e-12),
    ])
}

/// Gate 10 (3b): blocks pulled apart open the contact and carry nothing.
pub fn contact_separate_oracle() -> OracleResult<Vec<Check>> {
    let out = solve(&contact_blocks_job("oracle-nonlinear-contact-separate", None, Some(0.001)))?;
    let nl = nonlinear_of(&out)?;
    let c = contact_of(nl)?;
    Ok(vec![
        Check::new("separated blocks: closed contact nodes = 0", f64::from(u8::from(c.closed_nodes == 0)), 1.0, 0.0),
        Check::at_most("separated blocks: contact normal force (N)", c.normal_force_n.abs(), 1e-3),
        Check::new("separated blocks: final load factor", nl.final_load_factor, 1.0, 1e-12),
    ])
}

/// Gate 10 (4): contact in a linear static study is refused before meshing.
pub fn contact_linear_refused_oracle() -> OracleResult<Vec<Check>> {
    let mut job = contact_blocks_job("oracle-nonlinear-contact-linear", Some(PRESS_N), None);
    job.analysis = WireAnalysisType::Static;
    let wire = match solve(&job) {
        Ok(_) => return Err("a linear static study with contact pairs solved".into()),
        Err(e) => e.downcast::<WorkerError>().map_err(|e| format!("not a worker error: {e}"))?.to_wire(),
    };
    Ok(vec![
        Check::new("contact in a linear study refused as invalid input", f64::from(u8::from(wire.code == WireErrorCode::InvalidInput)), 1.0, 0.0),
        Check::new("the refusal says contact needs a nonlinear study", f64::from(u8::from(wire.message.contains(CONTACT_NEEDS_NONLINEAR))), 1.0, 0.0),
    ])
}

/// Service force pulling block B away from A after the preload (N).
const SERVICE_N: f64 = 100.0;

/// The pressed contact blocks with the `1000 N` press as the preload `"Preload"` and a `100 N`
/// service load `"Service"` pulling B's `+x` face away from A: the preload ramps in over the first
/// half of the step and holds, the service load ramps in over the second half.
pub fn preload_blocks_job() -> WireJob {
    let mut job = contact_blocks_job("oracle-preload-blocks", Some(PRESS_N), None);
    let preload = job.loads.first_mut();
    if let Some(WireLoad::ForceOnFaces { name, .. }) = preload {
        *name = "Preload".into();
    }
    job.loads.push(WireLoad::ForceOnFaces {
        name: "Service".into(),
        face_refs: refs(1, "X_MAX"),
        face_names: Vec::new(),
        force_n: [SERVICE_N, 0.0, 0.0],
    });
    if let WireAnalysisType::NonlinearStatic { preload_loads, .. } = &mut job.analysis {
        *preload_loads = vec!["Preload".into()];
    }
    job
}

/// Mean value of node field `name` over CAD face `face` in the frame at load factor `lf` (found
/// by its exact value, not its rounded label).
fn frame_face_mean(field: &WireSurfaceField, lf: f64, name: &str, face: &str) -> OracleResult<f64> {
    let k = field.frames.iter().position(|f| f.value.is_some_and(|v| (v - lf).abs() < 1e-9)).ok_or_else(|| format!("no frame at λ = {lf}"))?;
    let f = field.field(k, name).ok_or_else(|| format!("frame at λ = {lf} has no '{name}'"))?;
    Ok(mean(face_vertices(field, face)?.into_iter().filter_map(|v| f.values.get(v).map(|x| f64::from(*x)))))
}

/// Gate 14 (3): bolt-style preload sequencing. At `t = 0.5` the preload alone has closed the
/// contact (reaction `F_p`, pressure `F_p / A`); at `t = 1` the service load acts on top of it
/// (reaction `F_p − F_s`, the contact still closed).
pub fn preload_oracle() -> OracleResult<Vec<Check>> {
    let out = solve(&preload_blocks_job())?;
    let nl = nonlinear_of(&out)?;
    let at = |lf: f64| nl.history.iter().find(|p| (p.load_factor - lf).abs() < 1e-9).map(|p| p.reaction_force_mag_n);
    let half = at(PRELOAD_FRACTION).ok_or("no increment ends at t = 0.5")?;
    let full = at(1.0).ok_or("no increment ends at t = 1")?;
    let c = contact_of(nl)?;
    let half_pressure = frame_face_mean(&out.surface_field, PRELOAD_FRACTION, FIELD_CONTACT_PRESSURE, "B::X_MIN")?;
    let full_pressure = final_face_mean(&out.surface_field, FIELD_CONTACT_PRESSURE, "B::X_MIN")?;
    let area = BLOCK_MM * BLOCK_MM * 1e-6;
    Ok(vec![
        Check::new("preload: reaction at t = 0.5 (preload only, N)", half, PRESS_N, 0.02),
        Check::new("preload: contact pressure at t = 0.5 (F_p / A, Pa)", half_pressure, PRESS_N / area, 0.02),
        Check::new("preload: reaction at t = 1 (preload − service, N)", full, PRESS_N - SERVICE_N, 0.02),
        Check::new("preload: contact pressure at t = 1 ((F_p − F_s) / A, Pa)", full_pressure, (PRESS_N - SERVICE_N) / area, 0.02),
        Check::new("preload: contact closed at t = 1", f64::from(u8::from(c.closed_nodes > 0)), 1.0, 0.0),
        Check::new("preload: final load factor", nl.final_load_factor, 1.0, 1e-12),
    ])
}

/// The large-deflection cantilever under Riks–Crisfield cylindrical arc-length control up to the
/// full tip load.
pub fn riks_cantilever_job() -> WireJob {
    let mut job = large_deflection_job(true);
    job.job_id = "oracle-riks-cantilever".into();
    if let WireAnalysisType::NonlinearStatic { arc_length, .. } = &mut job.analysis {
        *arc_length = Some(WireArcLength { spherical: false, max_load_factor: 1.0 });
    }
    job
}

/// Largest load factor the arc-length step may overshoot its cap by in the oracle.
const RIKS_OVERSHOOT: f64 = 1.25;

/// Gate 14 (4): Riks arc-length control follows the cantilever's equilibrium path to its cap: it
/// converges, reaches `λ ≥ 1`, stays in equilibrium, and its tip deflection matches a
/// load-controlled solve at the same final load factor within 1%.
pub fn riks_oracle() -> OracleResult<Vec<Check>> {
    let out = solve(&riks_cantilever_job())?;
    let nl = nonlinear_of(&out)?;
    let lambda = nl.final_load_factor;
    let tip = final_face_mean(&out.surface_field, "disp_z", "X_MAX")?;
    let mut reference = large_deflection_job(true);
    for load in &mut reference.loads {
        if let WireLoad::ForceOnFaces { force_n, .. } = load {
            *force_n = force_n.map(|f| f * lambda);
        }
    }
    let load_controlled = solve(&reference)?;
    let reference_tip = final_face_mean(&load_controlled.surface_field, "disp_z", "X_MAX")?;
    Ok(vec![
        Check::at_least("Riks: final load factor ≥ 1", lambda, 1.0 - 1e-9),
        Check::at_most("Riks: final load factor ≤ 1.25 (overshoot)", lambda, RIKS_OVERSHOOT),
        Check::at_least("Riks: converged increments ≥ 2", nl.converged_increments as f64, 2.0),
        Check::new("Riks: tip deflection vs load control at the same λ", tip, reference_tip, 0.01),
        Check::at_most("Riks: equilibrium error (relative)", out.summary.equilibrium_error_rel, 1e-4),
    ])
}

/// The nonlinear oracles `fea-worker self-test` runs (Gate 10).
pub fn all_nonlinear_oracles() -> Vec<(&'static str, oracles::Oracle)> {
    vec![
        ("Elastoplastic bar, bilinear hardening (εp = (σ − σy)/H)", plastic_bar_oracle),
        ("Large-deflection cantilever (elastica, below linear)", large_deflection_oracle),
        ("Two blocks pressed together (frictionless contact, p = F/A)", contact_press_oracle),
        ("Two blocks pulled apart (contact opens)", contact_separate_oracle),
        ("Contact refused in a linear static study", contact_linear_refused_oracle),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use fx_sim_wire::WireError;

    fn assert_checks(checks: &[Check]) {
        for c in checks {
            println!("{}", c.line());
        }
        for c in checks {
            assert!(c.passes(), "{}", c.line());
        }
    }

    /// A change to a valid job, for the refusal tables.
    type Edit = Box<dyn Fn(&mut WireJob)>;

    fn wire_error(job: &WireJob) -> WireError {
        match solve(job) {
            Ok(_) => panic!("{} solved although it is invalid", job.job_id),
            Err(e) => e.downcast::<WorkerError>().expect("a worker error").to_wire(),
        }
    }

    #[test]
    fn elastoplastic_bar_matches_bilinear_hardening() {
        let out = solve(&plastic_bar_job()).expect("solve");
        let nl = out.summary.nonlinear.as_ref().expect("nonlinear summary");
        assert!(nl.history.len() >= 2, "{} history points", nl.history.len());
        let last = out.surface_field.frames.last().expect("frames");
        assert!(last.fields.iter().any(|f| f.name == FIELD_PLASTIC_STRAIN), "no plastic strain in the final frame");
        assert!(last.label.starts_with("λ = 1.00"), "{}", last.label);
        // Every frame carries its exact load factor and its history point; labels never repeat.
        assert_eq!((last.value, last.sample_index), (Some(1.0), Some(nl.history.len() as u32 - 1)));
        for f in &out.surface_field.frames {
            let point = &nl.history[f.sample_index.expect("sample index") as usize];
            assert_eq!(f.value, Some(point.load_factor), "{}", f.label);
        }
        let labels: BTreeSet<&str> = out.surface_field.frames.iter().map(|f| f.label.as_str()).collect();
        assert_eq!(labels.len(), out.surface_field.frames.len(), "{labels:?}");
        // The FXSF round trip keeps every frame and its identity.
        let bytes = out.surface_field.to_bytes().expect("encode");
        let back = WireSurfaceField::from_bytes(&bytes).expect("decode");
        assert_eq!(back, out.surface_field);
        assert_checks(&plastic_bar_oracle().expect("oracle"));
        // A uniform bar has the same plastic strain at every node, and the summary agrees with it.
        for v in final_node_field(&out.surface_field, FIELD_PLASTIC_STRAIN).expect("plastic strain") {
            assert!((v / plastic_bar_strain() - 1.0).abs() < 1e-6, "{v}");
        }
        assert!((nl.max_plastic_strain / plastic_bar_strain() - 1.0).abs() < 1e-9, "{}", nl.max_plastic_strain);
    }

    /// Two Tet10 elements sharing a face: their nodes (corners, then mid-sides) and connectivity.
    fn tet_pair() -> (Vec<[f64; 3]>, Vec<Vec<u32>>) {
        let mut nodes = vec![[0.0, 0.0, 0.0], [1.2, 0.1, 0.0], [0.2, 0.9, 0.1], [0.1, 0.2, 1.1], [1.1, 1.0, 0.9]];
        let mut mids: BTreeMap<(u32, u32), u32> = BTreeMap::new();
        let elements = [[0u32, 1, 2, 3], [1, 4, 2, 3]]
            .into_iter()
            .map(|corners| {
                let mut conn = corners.to_vec();
                conn.resize(10, 0);
                for edge in ElementKind::Tet10.edges() {
                    let [a, b, m] = **edge else { panic!("a Tet10 edge has three nodes") };
                    let (na, nb) = (corners[a], corners[b]);
                    conn[m] = *mids.entry((na.min(nb), na.max(nb))).or_insert_with(|| {
                        let (p, q) = (nodes[na as usize], nodes[nb as usize]);
                        nodes.push(std::array::from_fn(|k| 0.5 * (p[k] + q[k])));
                        nodes.len() as u32 - 1
                    });
                }
                conn
            })
            .collect();
        (nodes, elements)
    }

    /// The elements' plastic strain when `field` gives it at each integration point.
    fn sampled(nodes: &[[f64; 3]], elements: &[Vec<u32>], field: &dyn Fn([f64; 3]) -> f64) -> Vec<ElementStress> {
        let points = element_type(ElementKind::Tet10).expect("Tet10").full.points();
        elements
            .iter()
            .zip(1..)
            .map(|(conn, label)| ElementStress {
                label,
                kind: ElementKind::Tet10,
                points: Vec::new(),
                nodal: Vec::new(),
                plastic_strain: points
                    .iter()
                    .map(|p| {
                        let [x, y, z] = p.xi;
                        let shares = [1.0 - x - y - z, x, y, z];
                        field(std::array::from_fn(|k| conn.iter().zip(shares).map(|(&n, w)| w * nodes[n as usize][k]).sum()))
                    })
                    .collect(),
            })
            .collect()
    }

    #[test]
    fn an_unloaded_part_still_counts_as_yielded() {
        // Pulled past yield, then released to zero stress.
        let mut job = plastic_bar_job();
        job.loads.push(WireLoad::ForceOnFaces {
            name: "Release".into(),
            face_refs: Vec::new(),
            face_names: vec!["X_MAX".into()],
            force_n: [-BAR_FORCE, 0.0, 0.0],
        });
        if let WireAnalysisType::NonlinearStatic { preload_loads, .. } = &mut job.analysis {
            *preload_loads = vec!["Pull".into()];
        }
        let s = solve(&job).expect("solve").summary;
        assert!(s.max_von_mises_pa < 1.0, "{}", s.max_von_mises_pa);
        // The bar had reached BAR_FORCE / A.
        let expected = BAR_YIELD / (BAR_FORCE / 1e-4);
        let factor = s.min_safety_factor.expect("safety factor");
        assert!((factor / expected - 1.0).abs() < 1e-6, "{factor} against {expected}");
        assert!(s.warnings.iter().any(|w| w.contains("has yielded")), "{:?}", s.warnings);
        for round_off in ["equilibrium", "stress jump"] {
            assert!(!s.warnings.iter().any(|w| w.contains(round_off)), "{:?}", s.warnings);
        }
    }

    #[test]
    fn a_linear_plastic_strain_is_recovered_exactly_at_the_nodes() {
        let (nodes, elements) = tet_pair();
        let linear = |p: [f64; 3]| 1e-3 + 2e-3 * p[0] - 5e-4 * p[1] + 3e-3 * p[2];
        let stresses = sampled(&nodes, &elements, &linear);
        let recovered = nodal_plastic_strain(&elements, nodes.len(), &stresses).expect("recovery");
        for (p, v) in nodes.iter().zip(&recovered) {
            assert!((v - linear(*p)).abs() < 1e-15, "{v} at {p:?}, not {}", linear(*p));
        }
        // The peak is at a node, above every integration point.
        let peak = |values: &mut dyn Iterator<Item = f64>| values.fold(0.0, f64::max);
        assert!(peak(&mut recovered.iter().copied()) > peak(&mut stresses.iter().flat_map(|s| s.plastic_strain.iter().copied())));
        let uniform = sampled(&nodes, &elements, &|_| 2.5e-3);
        for v in nodal_plastic_strain(&elements, nodes.len(), &uniform).expect("recovery") {
            assert!((v - 2.5e-3).abs() < 1e-15, "{v}");
        }
    }

    #[test]
    fn recovered_plastic_strain_stays_zero_where_nothing_yielded() {
        let (nodes, elements) = tet_pair();
        let elastic = sampled(&nodes, &elements, &|_| 0.0);
        assert!(nodal_plastic_strain(&elements, nodes.len(), &elastic).expect("recovery").iter().all(|v| *v == 0.0));
        // Only the first element yields: nodes of the second alone stay at zero.
        let mut mixed = sampled(&nodes, &elements, &|_| 1e-3);
        mixed[1].plastic_strain.fill(0.0);
        let recovered = nodal_plastic_strain(&elements, nodes.len(), &mixed).expect("recovery");
        for n in elements[1].iter().filter(|n| !elements[0].contains(n)) {
            assert_eq!(recovered[*n as usize], 0.0);
        }
        // An elastic material has no plastic strain at all.
        mixed.iter_mut().for_each(|s| s.plastic_strain.clear());
        assert!(nodal_plastic_strain(&elements, nodes.len(), &mixed).expect("recovery").iter().all(|v| *v == 0.0));
        // Values that do not fit the element's integration points are refused.
        mixed[0].plastic_strain = vec![1e-3; 3];
        assert!(nodal_plastic_strain(&elements, nodes.len(), &mixed).is_err());
    }

    #[test]
    fn an_element_cut_by_the_elastic_boundary_does_not_overshoot() {
        let (nodes, elements) = tet_pair();
        // max(0, linear), its zero moved through the elements.
        for step in 0..=24 {
            let start = f64::from(step) * 0.05;
            let kinked = |p: [f64; 3]| (4e-3 * (p[2] - start)).max(0.0);
            let recovered = nodal_plastic_strain(&elements, nodes.len(), &sampled(&nodes, &elements, &kinked)).expect("recovery");
            for (p, v) in nodes.iter().zip(&recovered).take(5) {
                assert!((0.0..=kinked(*p) + 1e-15).contains(v), "{v} at {p:?}, not up to {} (zero at {start})", kinked(*p));
            }
        }
    }

    #[test]
    fn large_deflection_cantilever_stiffens() {
        assert_checks(&large_deflection_oracle().expect("oracle"));
    }

    #[test]
    fn pressed_blocks_carry_the_force_through_contact() {
        let mut job = contact_blocks_job("press", Some(PRESS_N), None);
        job.export_volume_vtu = true;
        let out = solve(&job).expect("solve");
        assert!(out.surface_field.frames.iter().all(|f| f.fields.iter().any(|x| x.name == FIELD_CONTACT_PRESSURE)));
        let doc = out.volume_vtu.as_deref().and_then(|d| std::str::from_utf8(d).ok()).expect("an ASCII volume export");
        assert!(doc.contains("Name=\"ContactPressure_Pa\"") && doc.contains("Name=\"PlasticStrain_PEEQ\""));
        assert!(doc.contains("Name=\"body_id\""));
        assert!(out.summary.warnings.iter().any(|w| w.contains("stabilizing springs")), "{:?}", out.summary.warnings);
        assert_checks(&contact_press_oracle().expect("oracle"));
    }

    #[test]
    fn separated_blocks_open_the_contact() {
        assert_checks(&contact_separate_oracle().expect("oracle"));
    }

    #[test]
    fn contact_in_a_linear_study_is_refused() {
        assert_checks(&contact_linear_refused_oracle().expect("oracle"));
        for analysis in [WireAnalysisType::Modal { modes: 3, min_hz: None, max_hz: None }, WireAnalysisType::Buckle { modes: 2, shift: None }] {
            let mut job = contact_blocks_job("contact-other", Some(PRESS_N), None);
            job.analysis = analysis;
            let wire = wire_error(&job);
            assert_eq!(wire.code, WireErrorCode::InvalidInput);
            assert!(wire.message.contains(CONTACT_NEEDS_NONLINEAR), "{}", wire.message);
        }
    }

    #[test]
    fn a_free_body_is_still_refused_without_contact() {
        let mut job = contact_blocks_job("no-contact", Some(PRESS_N), None);
        job.contacts.clear();
        let wire = wire_error(&job);
        assert_eq!(wire.code, WireErrorCode::UnderConstrained);
        assert!(wire.hint.as_deref().is_some_and(|h| h.contains("ties and contact pairs")), "{:?}", wire.hint);
    }

    #[test]
    fn bad_contacts_are_refused() {
        let base = contact_blocks_job("bad-contact", Some(PRESS_N), None);
        let cases: Vec<(&str, Edit)> = vec![
            ("needs a name", Box::new(|j| j.contacts[0].name = " ".into())),
            ("two contact pairs are called", Box::new(|j| j.contacts.push(block_contact()))),
            ("faces on both", Box::new(|j| j.contacts[0].secondary.clear())),
            ("on both sides", Box::new(|j| j.contacts[0].secondary = refs(0, "X_MAX"))),
            ("friction coefficient", Box::new(|j| j.contacts[0].friction = 2.5)),
            ("friction coefficient", Box::new(|j| j.contacts[0].friction = -0.1)),
            ("friction coefficient", Box::new(|j| j.contacts[0].friction = f64::NAN)),
            ("penalty scale", Box::new(|j| j.contacts[0].penalty_scale = Some(1e5))),
            ("penalty scale", Box::new(|j| j.contacts[0].penalty_scale = Some(1e-5))),
            ("penalty scale", Box::new(|j| j.contacts[0].penalty_scale = Some(f64::INFINITY))),
        ];
        for (want, edit) in cases {
            let mut job = base.clone();
            edit(&mut job);
            let wire = wire_error(&job);
            assert_eq!(wire.code, WireErrorCode::InvalidInput, "{want}: {}", wire.message);
            assert!(wire.message.contains(want), "{want}: {}", wire.message);
        }
        let mut job = base.clone();
        job.contacts[0].main = vec![tied::face(0, "NOPE")];
        assert_eq!(wire_error(&job).code, WireErrorCode::UnknownFace);
    }

    fn set_control(j: &mut WireJob, arc: Option<WireArcLength>, preloads: &[&str]) {
        if let WireAnalysisType::NonlinearStatic { arc_length, preload_loads, .. } = &mut j.analysis {
            *arc_length = arc;
            *preload_loads = preloads.iter().map(|p| (*p).to_string()).collect();
        }
    }

    #[test]
    fn bad_arc_length_and_preloads_are_refused() {
        let arc = |max_load_factor: f64| Some(WireArcLength { spherical: false, max_load_factor });
        let cases: Vec<(&str, WireJob, Edit)> = vec![
            ("maximum load factor", large_deflection_job(true), Box::new(move |j| set_control(j, arc(0.0), &[]))),
            ("maximum load factor", large_deflection_job(true), Box::new(move |j| set_control(j, arc(f64::NAN), &[]))),
            ("maximum load factor", large_deflection_job(true), Box::new(move |j| set_control(j, arc(1e4), &[]))),
            ("cannot also apply preloads", large_deflection_job(true), Box::new(move |j| set_control(j, arc(1.0), &["Tip"]))),
            ("does not support contact pairs", preload_blocks_job(), Box::new(move |j| set_control(j, arc(1.0), &[]))),
            ("is not a load of the study", preload_blocks_job(), Box::new(|j| set_control(j, None, &["Bolt"]))),
            ("listed twice", preload_blocks_job(), Box::new(|j| set_control(j, None, &["Preload", "Preload"]))),
        ];
        for (want, base, edit) in cases {
            let mut job = base;
            edit(&mut job);
            let wire = wire_error(&job);
            assert_eq!(wire.code, WireErrorCode::InvalidInput, "{want}: {}", wire.message);
            assert!(wire.message.contains(want), "{want}: {}", wire.message);
        }
    }

    /// With large deformation on, a pressure next to a preload is refused before meshing, by name
    /// and with a way out; with it off the same study solves.
    #[test]
    fn a_pressure_in_a_preloaded_study_needs_small_deformation() {
        let mut job = preload_blocks_job();
        job.loads.push(WireLoad::Pressure { name: "Air".into(), face_refs: Vec::new(), face_names: vec!["A:X_MIN".into()], pressure_pa: 0.0 });
        let mut set = |on: bool| {
            if let WireAnalysisType::NonlinearStatic { nonlinear_geometry, preload_loads, .. } = &mut job.analysis {
                *nonlinear_geometry = on;
                let preloads = preload_loads.clone();
                return validate_control(&job, None, &preloads).map_err(|e| e.to_wire());
            }
            unreachable!("a nonlinear study")
        };
        let refused = set(true).unwrap_err();
        assert_eq!(refused.owner.as_deref(), Some("Air"));
        assert!(refused.message.contains("large deformation") && refused.hint.is_some(), "{refused:?}");
        assert!(set(false).is_ok());
    }

    #[test]
    fn ambiguous_preload_names_are_refused_regardless_of_order() {
        let make = |loads: Vec<WireLoad>, preloads: &[&str]| {
            let mut job = oracles::job(
                "preload-ambiguous",
                build_box_geometry_mm(100.0, 10.0, 10.0),
                oracles::mesh(0.01),
                vec![oracles::fixed("Clamp", &["X_MIN"])],
                loads,
            );
            job.analysis = WireAnalysisType::NonlinearStatic {
                nonlinear_geometry: false,
                initial_increment: 0.5,
                max_increments: 20,
                line_search: false,
                arc_length: None,
                preload_loads: preloads.iter().map(|s| (*s).to_string()).collect(),
            };
            job
        };
        let axial = |name: &str| WireLoad::ForceOnFaces {
            name: name.into(),
            face_names: vec!["X_MAX".into()],
            face_refs: Vec::new(),
            force_n: [100.0, 0.0, 0.0],
        };
        let shear = |name: &str| WireLoad::ForceOnFaces {
            name: name.into(),
            face_names: vec!["X_MAX".into()],
            face_refs: Vec::new(),
            force_n: [0.0, 0.0, 50.0],
        };
        let heat = |name: &str| WireLoad::HeatFlux { name: name.into(), face_names: vec!["X_MAX".into()], face_refs: Vec::new(), flux_w_m2: 1000.0 };

        // 1. Duplicate mechanical "Bolt" loads -> refused as ambiguous.
        let dup_mech = wire_error(&make(vec![axial("Bolt"), shear("Bolt")], &["Bolt"]));
        assert_eq!(dup_mech.code, WireErrorCode::InvalidInput);
        assert!(dup_mech.message.contains("ambiguous") && dup_mech.message.contains("2 loads"), "{}", dup_mech.message);

        // 2. Mechanical then thermal "Bolt" -> refused as ambiguous.
        let mech_then_heat = wire_error(&make(vec![axial("Bolt"), shear("Service"), heat("Bolt")], &["Bolt"]));
        assert_eq!(mech_then_heat.code, WireErrorCode::InvalidInput);
        assert!(mech_then_heat.message.contains("ambiguous") && mech_then_heat.message.contains("2 loads"), "{}", mech_then_heat.message);

        // 3. Thermal then mechanical "Bolt" -> refused identically regardless of load order.
        let heat_then_mech = wire_error(&make(vec![heat("Bolt"), axial("Bolt"), shear("Service")], &["Bolt"]));
        assert_eq!(heat_then_mech.code, WireErrorCode::InvalidInput);
        assert_eq!(heat_then_mech.message, mech_then_heat.message);

        // 4. Single thermal "Bolt" -> refused as non-mechanical heat load.
        let thermal_only = wire_error(&make(vec![heat("Bolt"), shear("Service")], &["Bolt"]));
        assert_eq!(thermal_only.code, WireErrorCode::InvalidInput);
        assert!(thermal_only.message.contains("heat load"), "{}", thermal_only.message);

        // 5. Distinct valid control: "Bolt" (preload) then "Service" (second half).
        let out = solve(&make(vec![axial("Bolt"), shear("Service")], &["Bolt"])).expect("distinct preload solves");
        let nl = out.summary.nonlinear.as_ref().expect("nonlinear summary");
        let half = nl.history.iter().find(|p| (p.load_factor - PRELOAD_FRACTION).abs() < 1e-9).expect("halfway increment");
        let full = nl.history.last().expect("final increment");
        assert!((half.reaction_force_mag_n - 100.0).abs() < 1.0, "halfway reaction should be Bolt only (100 N): {half:?}");
        assert!((full.reaction_force_mag_n - (100.0_f64.hypot(50.0))).abs() < 1.0, "final reaction should be Bolt + Service: {full:?}");
    }

    #[test]
    fn preload_paths_hold_the_preload_and_ramp_the_rest() {
        let mut p = procedure(true, 0.1, 30, false);
        let named = vec![("LD_0_Preload".to_string(), "Preload"), ("LD_1_Service".to_string(), "Service")];
        apply_control(&mut p, None, &["Preload".into()], &named);
        let Procedure::NonlinearStatic(nl) = &p else { panic!("not nonlinear") };
        assert!(nl.arc_length.is_none());
        assert_eq!(nl.load_paths.get("LD_0_Preload"), Some(&PRELOAD_PATH.to_vec()));
        assert_eq!(nl.load_paths.get("LD_1_Service"), Some(&SERVICE_PATH.to_vec()));
        let mut p = procedure(true, 0.1, 30, false);
        apply_control(&mut p, Some(&WireArcLength { spherical: true, max_load_factor: 2.0 }), &[], &named);
        let Procedure::NonlinearStatic(nl) = &p else { panic!("not nonlinear") };
        let arc = nl.arc_length.as_ref().expect("arc length");
        assert!(matches!(arc.constraint, ArcConstraint::Spherical) && arc.max_load_factor == 2.0);
        assert!(nl.load_paths.is_empty());
    }

    #[test]
    fn bad_hardening_and_increments_are_refused() {
        let base = plastic_bar_job();
        let cases: Vec<(&str, Edit)> = vec![
            ("needs a positive yield stress", Box::new(|j| j.material.yield_pa = None)),
            ("must be below Young's modulus", Box::new(|j| j.material.hardening_modulus_pa = Some(BAR_E))),
            ("finite value >= 0", Box::new(|j| j.material.hardening_modulus_pa = Some(-1.0))),
            ("finite value >= 0", Box::new(|j| j.material.hardening_modulus_pa = Some(f64::NAN))),
            ("initial increment", Box::new(|j| j.analysis = nonlinear(0.0, 40))),
            ("initial increment", Box::new(|j| j.analysis = nonlinear(1.5, 40))),
            ("initial increment", Box::new(|j| j.analysis = nonlinear(f64::NAN, 40))),
            ("maximum number of increments", Box::new(|j| j.analysis = nonlinear(0.25, 0))),
        ];
        for (want, edit) in cases {
            let mut job = base.clone();
            edit(&mut job);
            let wire = wire_error(&job);
            assert_eq!(wire.code, WireErrorCode::InvalidInput, "{want}: {}", wire.message);
            assert!(wire.message.contains(want), "{want}: {}", wire.message);
        }
    }

    #[test]
    fn running_out_of_increments_is_a_limit_with_the_hint() {
        let mut job = plastic_bar_job();
        // The 0.25 increments need four to reach the full load.
        job.analysis = nonlinear(0.25, 2);
        let wire = wire_error(&job);
        assert_eq!(wire.code, WireErrorCode::LimitExceeded, "{}", wire.message);
        assert_eq!(wire.hint.as_deref(), Some(crate::errors::NOT_CONVERGED_HINT));
        assert!(wire.message.contains("did not converge"), "{}", wire.message);
    }

    fn nonlinear(initial_increment: f64, max_increments: u32) -> WireAnalysisType {
        WireAnalysisType::NonlinearStatic {
            nonlinear_geometry: true,
            initial_increment,
            max_increments,
            line_search: false,
            arc_length: None,
            preload_loads: Vec::new(),
        }
    }

    #[test]
    fn plasticity_only_in_nonlinear_studies() {
        let m = plastic_steel();
        assert!(fieldcraft_plastic(&WireAnalysisType::Static, &m).is_none());
        assert_eq!(
            fieldcraft_plastic(&WireAnalysisType::nonlinear_default(), &m),
            Some(Plastic::Bilinear { yield_stress: BAR_YIELD, hardening_modulus: BAR_HARDENING, hardening: Hardening::Isotropic })
        );
        let elastic = WireMaterial { hardening_modulus_pa: None, ..plastic_steel() };
        assert!(fieldcraft_plastic(&WireAnalysisType::nonlinear_default(), &elastic).is_none());
    }

    #[test]
    fn a_penalty_scale_above_one_is_lowered_with_a_warning() {
        let mut warnings = Vec::new();
        let c = WireContact { penalty_scale: Some(50.0), friction: 0.3, ..block_contact() };
        let fc = fieldcraft_contact(&c, "M".into(), "S".into(), &mut warnings);
        assert_eq!(fc.penalty_scale, 1.0);
        assert_eq!(fc.friction, Friction::coulomb(0.3));
        assert_eq!(fc.initial_penetration, InitialPenetration::Adjust);
        assert_eq!(warnings.len(), 1);
        let fc = fieldcraft_contact(&block_contact(), "M".into(), "S".into(), &mut warnings);
        assert_eq!((fc.penalty_scale, fc.friction), (1.0, Friction::NONE));
        assert_eq!(warnings.len(), 1);
    }

    #[test]
    fn procedure_follows_the_study() {
        let Procedure::NonlinearStatic(p) = procedure(false, 0.1, 30, true) else { panic!("not nonlinear") };
        assert!(!p.nonlinear_geometry && p.line_search);
        assert_eq!((p.initial_increment, p.min_increment, p.max_increment), (0.1, MIN_INCREMENT, 0.25));
        assert_eq!((p.max_increments, p.max_iterations), (30, MAX_ITERATIONS));
        let Procedure::NonlinearStatic(p) = procedure(true, 0.5, 40, false) else { panic!("not nonlinear") };
        assert_eq!(p.max_increment, 0.5);
    }

    #[test]
    fn frames_thin_evenly_and_keep_the_last() {
        assert_eq!(thin_indices(5, 31), vec![0, 1, 2, 3, 4]);
        assert!(thin_indices(0, 31).is_empty());
        for n in [32usize, 33, 40, 100, 1000] {
            let picks = thin_indices(n, 31);
            assert_eq!(picks.len(), 31, "n = {n}");
            assert_eq!(picks.first(), Some(&0));
            assert_eq!(picks.last(), Some(&(n - 1)));
            assert!(picks.windows(2).all(|w| w[0] < w[1]), "n = {n}: {picks:?}");
        }
        assert_eq!(thin_indices(10, 1), vec![9]);
        assert_eq!(load_label(0.25, LOAD_LABEL_DECIMALS), "λ = 0.25");
    }

    #[test]
    fn series_labels_get_the_decimals_that_keep_them_apart() {
        // Already distinct at the minimum: unchanged.
        assert_eq!(label_decimals(&[170.0, 172.0, 250.0], 1), 1);
        assert_eq!(label_decimals(&[], 2), 2);
        // A close sweep: 100.01–100.04 Hz all print as 100.0 at one decimal.
        assert_eq!(label_decimals(&[100.01, 100.02, 100.03, 100.04], 1), 2);
        // Short transient times: 0, 0.0005 and 0.001 s all print as 0.00 at two decimals.
        assert_eq!(label_decimals(&[0.0, 0.0005, 0.001], 2), 4);
        // Repeated values share their text without forcing more decimals.
        assert_eq!(label_decimals(&[0.5, 0.5, 0.75], 2), 2);
        // Values closer than the cap can show stop at the cap.
        assert_eq!(label_decimals(&[1.0, 1.0 + 1e-15], 2), MAX_LABEL_DECIMALS);
        assert_eq!(label_decimals(&[1.0, 2.0], MAX_LABEL_DECIMALS + 3), MAX_LABEL_DECIMALS + 3);
    }

    #[test]
    fn load_factor_warning_handles_shortfall_exact_hit_and_overshoot() {
        let arc_one = WireArcLength { spherical: false, max_load_factor: 1.0 };
        let arc_two = WireArcLength { spherical: true, max_load_factor: 2.0 };

        // Exact hit within 1e-9 (e.g. float rounding 0.9999999999999999) emits NO warning.
        assert_eq!(load_factor_warning(None, 1.0 - 1e-9, 1.0 - 1e-9), None);
        assert_eq!(load_factor_warning(None, 0.999_999_999_999_999_9, 0.999_999_999_999_999_9), None);
        assert_eq!(load_factor_warning(Some(&arc_one), 1.0 + 5e-4, 1.0 + 5e-4), None);

        // Load-controlled shortfall names final λ and target λ.
        let lc_short = load_factor_warning(None, 0.65, 0.65).expect("load-controlled shortfall warns");
        assert!(
            lc_short.contains("nonlinear solve") && lc_short.contains("0.6500") && lc_short.contains("1.0000") && lc_short.contains("65.0%"),
            "{lc_short}"
        );
        assert!(!lc_short.contains("unloading"), "{lc_short}");

        // Arc-length shortfall after unloading/snap-through reports final λ, target λ, and peak λ.
        let arc_short = load_factor_warning(Some(&arc_two), 1.2, 1.85).expect("arc-length shortfall warns");
        assert!(
            arc_short.contains("arc-length")
                && arc_short.contains("1.2000")
                && arc_short.contains("2.0000")
                && arc_short.contains("60.0%")
                && arc_short.contains("1.8500")
                && arc_short.contains("unloading/snap-through"),
            "{arc_short}"
        );

        // Riks overshoot reports target, actual final λ, percentage of target, overshot results, and smaller initial step.
        let over = load_factor_warning(Some(&arc_one), 1.12, 1.12).expect("riks overshoot warns");
        assert!(
            over.contains("arc-length")
                && over.contains("1.0000")
                && over.contains("1.1200")
                && over.contains("112.0%")
                && over.contains("overshot load")
                && over.contains("smaller initial"),
            "{over}"
        );
    }

    #[test]
    fn riks_cantilever_warns_when_overshooting_target_load_factor() {
        let out = solve(&riks_cantilever_job()).expect("riks cantilever solves");
        let nl = out.summary.nonlinear.as_ref().expect("nonlinear summary");
        if nl.final_load_factor > 1.001 {
            let warn =
                out.summary.warnings.iter().find(|w| w.contains("overshot the target load factor")).unwrap_or_else(|| {
                    panic!("Riks finished at λ = {}, expected overshoot warning in {:?}", nl.final_load_factor, out.summary.warnings)
                });
            assert!(warn.contains("smaller initial"), "{warn}");
        } else {
            assert!(
                !out.summary.warnings.iter().any(|w| w.contains("overshot") || w.contains("reached load factor")),
                "exact target hit should not warn: {:?}",
                out.summary.warnings
            );
        }
    }

    #[test]
    fn load_increments_report_the_load_factor_inside_their_band() {
        let (_, events) = crate::progress::capture::solve(&plastic_bar_job());
        crate::progress::capture::band(&events, "Load factor ", 0.55, 0.84, 2);
        assert!(events.iter().any(|e| e.1.starts_with("Load factor ") && e.1.ends_with(" of 1 reached")), "{events:?}");
    }

    #[test]
    fn a_load_solved_in_stages_reports_how_much_of_it_is_reached() {
        // Every increment of this one is a solve of its own, which counts from 0 to 1.
        let mut job = contact_blocks_job("progress-stages", Some(PRESS_N), None);
        if let WireAnalysisType::NonlinearStatic { nonlinear_geometry, initial_increment, .. } = &mut job.analysis {
            (*nonlinear_geometry, *initial_increment) = (true, 0.25);
        }
        let (_, events) = crate::progress::capture::solve(&job);
        for part in ["0.250", "0.500", "0.750", "1.000"] {
            assert!(events.iter().any(|e| e.1.starts_with(&format!("Load factor {part} of 1 reached"))), "{part}: {events:?}");
        }
    }

    #[test]
    fn riks_progress_stays_inside_its_band() {
        let (_, events) = crate::progress::capture::solve(&riks_cantilever_job());
        // Riks reports no load factor while it runs: its checkpoint, then elapsed-time heartbeats.
        crate::progress::capture::band(&events, "Solving Riks arc-length increments", 0.55, 0.84, 1);
    }

    /// Balance note: opposing equal nonlinear pressures (`04g_nonlinear_opposing_pressures`) must
    /// normalize force equilibrium against the individual pressure loads (`2000 N`), populate
    /// moment equilibrium, and omit FieldCraft's spurious zero-net balance warning. Also checks
    /// pure-moment and large-deflection nonlinear force & moment equilibrium (`04f`, `08i`, `08j`).
    #[test]
    fn opposing_nonlinear_pressures_and_large_deflection_equilibrium_are_well_scaled() {
        assert_eq!(eval_load_path(&PRELOAD_PATH, 0.25), 0.5);
        assert_eq!(eval_load_path(&PRELOAD_PATH, 0.5), 1.0);
        assert_eq!(eval_load_path(&PRELOAD_PATH, 1.0), 1.0);
        assert_eq!(eval_load_path(&SERVICE_PATH, 0.25), 0.0);
        assert_eq!(eval_load_path(&SERVICE_PATH, 0.75), 0.5);
        assert_eq!(eval_load_path(&SERVICE_PATH, 1.0), 1.0);

        // 04g_nonlinear_opposing_pressures: 100x10x10 mm box, 1 MPa pressure on +Z and -Z (1000 N each).
        let mut opp = oracles::job(
            "04g-nonlinear-opposing-pressures",
            build_box_geometry_mm(100.0, 10.0, 10.0),
            oracles::mesh(0.005),
            vec![oracles::frictionless("SX", &["X_MIN"]), oracles::frictionless("SY", &["Y_MIN"]), oracles::frictionless("SZ", &["Z_MIN"])],
            vec![
                WireLoad::Pressure { name: "Ptop".into(), face_refs: Vec::new(), face_names: vec!["Z_MAX".into()], pressure_pa: 1e6 },
                WireLoad::Pressure { name: "Pbot".into(), face_refs: Vec::new(), face_names: vec!["Z_MIN".into()], pressure_pa: 1e6 },
            ],
        );
        opp.analysis = WireAnalysisType::NonlinearStatic {
            nonlinear_geometry: false,
            initial_increment: 0.5,
            max_increments: 10,
            line_search: false,
            arc_length: None,
            preload_loads: Vec::new(),
        };
        let out = solve(&opp).expect("04g opposing pressures solve");
        let s = &out.summary;
        assert!(s.equilibrium_force_scale_n.is_some_and(|v| (v - 2000.0).abs() < 1.0), "force scale {:?}", s.equilibrium_force_scale_n);
        assert!(s.equilibrium_error_rel < 1e-9, "force eq err {} (was 0.24!)", s.equilibrium_error_rel);
        assert!(s.moment_equilibrium_error_rel.is_some_and(|v| v < 1e-9), "moment eq {:?}", s.moment_equilibrium_error_rel);
        assert!(
            !s.warnings.iter().any(|w| w.starts_with("loads and reactions differ by ")),
            "spurious balance warning should not appear: {:?}",
            s.warnings
        );

        // Nonlinear pure moment (small strain `04f` and large deformation `08j`).
        for (tag, nl_geom) in [("04f-nl-pure-moment", false), ("08j-nl-geom-pure-moment", true)] {
            let mut mom = oracles::job(
                tag,
                build_box_geometry_mm(100.0, 10.0, 10.0),
                oracles::mesh(0.005),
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
            mom.material = steel_no_poisson();
            mom.analysis = WireAnalysisType::NonlinearStatic {
                nonlinear_geometry: nl_geom,
                initial_increment: 0.5,
                max_increments: 20,
                line_search: false,
                arc_length: None,
                preload_loads: Vec::new(),
            };
            let out = solve(&mom).unwrap_or_else(|e| panic!("{tag} failed: {e}"));
            assert!(out.summary.equilibrium_error_rel < 1e-6, "{tag} eq={}", out.summary.equilibrium_error_rel);
            assert!(out.summary.moment_equilibrium_error_rel.is_some_and(|v| v < 1e-6), "{tag} meq={:?}", out.summary.moment_equilibrium_error_rel);
        }

        // Large-deflection cantilever (`08i`): deformed lever-arm moment equilibrium holds.
        let out = solve(&large_deflection_job(true)).expect("large deflection cantilever solves");
        assert!(out.summary.equilibrium_error_rel < 1e-6, "08i eq={}", out.summary.equilibrium_error_rel);
        assert!(
            out.summary.moment_equilibrium_error_rel.is_some_and(|v| v < 1e-5),
            "08i meq={:?} mres={:?}",
            out.summary.moment_equilibrium_error_rel,
            out.summary.moment_equilibrium_residual_n_m
        );
    }
}
