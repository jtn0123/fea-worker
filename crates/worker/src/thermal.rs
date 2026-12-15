//! Phase 3D steady thermal and thermo-mechanical (thermal stress) analysis.
//!
//! A steady thermal study shares the static pipeline's validation, meshing, face grouping and
//! ties ([`crate::prepare_model`]) and solves one FieldCraft `HeatTransfer` step (`"thermal"`)
//! with [`fieldcraft_solver::solve_heat`]: prescribed temperatures (`Temperature` supports) on
//! node sets, heat flux and convection on element-face sets, and heat generation on the bodies'
//! elements. Ties bond the temperature across bodies as they bond displacements.
//!
//! A thermal stress study solves the same heat step and then a `CoupledTemperatureDisplacement`
//! step (`"thermal_stress"`) with [`fieldcraft_solver::solve_static`]: the steady temperatures
//! strain each material by `α (T − T_ref)` and the mechanical supports and loads act as in a
//! static study.
//!
//! The wire speaks degrees Celsius; FieldCraft speaks kelvin ([`kelvin`]).
//!
//! Results:
//! - `surface_field.bin` (`FXSF` v2) frame 0: zero displacements and `temperature`,
//!   `heat_flux_mag`, `heat_flux_x/y/z` (thermal); the eight static fields followed by those five
//!   (thermal stress).
//! - [`WireThermalSummary`]: temperature range, peak heat flux, heat in and out and the steady
//!   heat balance.
//! - `mesh.vtu`, when asked for: `Temperature_C` and `HeatFlux_W_m2` (plus the stresses of a
//!   thermal stress study).
//!
//! Analytical oracles (F. P. Incropera, D. P. DeWitt, *Fundamentals of Heat and Mass Transfer*,
//! 6th ed., 2007, §3.1 plane wall, §3.5 generation; S. P. Timoshenko, J. N. Goodier, *Theory of
//! Elasticity*, 3rd ed., 1970, §150 thermal stress):
//! - plane wall `q″ = k ΔT / L`;
//! - flux in at `x = 0`, convection out at `x = L`: `T(L) = T∞ + q″ / h`, `T(0) = T(L) + q″ L / k`;
//! - uniform generation with both ends held: `T_max = T_end + q‴ L² / (8 k)`;
//! - free expansion `δ = α ΔT L` with no stress; a bar held at both ends `σ = E α ΔT`;
//! - two walls in series: `T_i = T₀ − q″ L₁ / k₁` with `q″ = ΔT / (L₁/k₁ + L₂/k₂)`.

use std::time::Instant;

use fieldcraft_model::{Directional, Thermal};
use fieldcraft_solver::{HeatResult, solve_heat, solve_static};
use fx_sim_wire::{
    FIELD_HEAT_FLUX_MAG, FIELD_HEAT_FLUX_X, FIELD_HEAT_FLUX_Y, FIELD_HEAT_FLUX_Z, FIELD_TEMPERATURE, FieldLocation,
    NamedScalarField, PROTOCOL_VERSION, SurfaceFrame, WireAnalysisType, WireBodySummary, WireConstraint, WireErrorCode,
    WireJob, WireLoad, WireMaterial, WireResultSummary, WireStage, WireSurfaceField, WireThermalSummary,
    default_reference_temp_c,
};

use crate::assembly::{Assembly, BodyLayout};
use crate::errors::WorkerError;
use crate::oracles::{self, Check, OracleResult, face_vertices, mean, node_field};
use crate::{
    Prepared, ProgressSink, SolveOutput, SurfaceMesh, THERMAL_STEP, THERMAL_STRESS_STEP, Timing, build_box_geometry_mm,
    check_rigid_body_restraint, count_body_summaries, diagnostics, label_index, rigid, scalar_field, solver_limits,
    static_results, steel, surface_tie_warnings, tied, validate_common, vec3_norm, vtu,
    worker_info,
};

/// 0 °C in kelvin.
pub const CELSIUS_ZERO_K: f64 = 273.15;

/// Absolute zero in degrees Celsius.
pub const ABSOLUTE_ZERO_C: f64 = -CELSIUS_ZERO_K;

/// The advice when nothing fixes the temperature level of a connected part.
pub const THERMAL_LEVEL_HINT: &str =
    "Add a Temperature or Convection boundary condition so the steady temperature level is determined";

/// Smallest heat-flow scale (W) the heat balance is measured against.
const MIN_HEAT_SCALE_W: f64 = 1e-12;

/// Smallest force scale (N) the equilibrium of a thermal stress solve is measured against: the
/// thermal loads cancel over a free part, so both applied and reaction totals can be zero.
const MIN_FORCE_SCALE_N: f64 = 1.0;

/// `celsius` in kelvin.
pub fn kelvin(celsius: f64) -> f64 {
    celsius + CELSIUS_ZERO_K
}

/// `kelvin` in degrees Celsius.
pub fn celsius(kelvin: f64) -> f64 {
    kelvin - CELSIUS_ZERO_K
}

/// `Err` unless `value` (°C, `what` of `owner`) is finite and not below absolute zero.
pub fn check_celsius(owner: &str, what: &str, value: f64) -> Result<(), WorkerError> {
    if !value.is_finite() {
        return Err(WorkerError::invalid(Some(owner), format!("{what} must be a finite temperature")));
    }
    if value < ABSOLUTE_ZERO_C {
        return Err(WorkerError::invalid_hint(
            Some(owner),
            format!("{what} ({value} °C) is below absolute zero ({ABSOLUTE_ZERO_C} °C)"),
            "Temperatures are in degrees Celsius; enter a value of -273.15 °C or more.",
        ));
    }
    Ok(())
}

/// The value checks of a heat load (on top of finiteness, checked with every other load).
pub fn validate_heat_load(load: &WireLoad, asm: &Assembly<'_>) -> Result<(), WorkerError> {
    let name = load.name();
    match load {
        WireLoad::HeatFlux { flux_w_m2, .. } if *flux_w_m2 == 0.0 => Err(WorkerError::invalid_hint(
            Some(name),
            "the heat flux must not be zero",
            "Enter the heat flux into the faces (W/m²), or remove the load.",
        )),
        WireLoad::Convection { film_w_m2_k, ambient_temp_c, .. } => {
            if *film_w_m2_k <= 0.0 {
                return Err(WorkerError::invalid_hint(
                    Some(name),
                    "the convection film coefficient must be positive",
                    "Enter a film coefficient above zero (W/m²·K): about 5–25 for still air, 50–10 000 for flowing water.",
                ));
            }
            check_celsius(name, "the ambient temperature", *ambient_temp_c)
        }
        WireLoad::HeatGeneration { power_w_m3, body, .. } => {
            if *power_w_m3 == 0.0 {
                return Err(WorkerError::invalid_hint(
                    Some(name),
                    "the heat generation must not be zero",
                    "Enter the heat generated per volume (W/m³), or remove the load.",
                ));
            }
            match body {
                Some(b) if *b as usize >= asm.bodies.len() => Err(WorkerError::invalid_hint(
                    Some(name),
                    format!("the heat generation names body {b}, but the study has {} bodies", asm.bodies.len()),
                    "Pick a body of the study, or apply the heat generation to every body.",
                )),
                _ => Ok(()),
            }
        }
        _ => Ok(()),
    }
}

/// FieldCraft's thermal properties of `m` in a study of kind `analysis` (`None` unless the study
/// conducts heat). The expansion is given only to a thermal stress study, so a steady thermal
/// study never strains anything; the stress-free temperature is the material's own or else the
/// study's.
pub fn fieldcraft_thermal(analysis: &WireAnalysisType, m: &WireMaterial) -> Option<Thermal> {
    let study_reference_c = match analysis {
        WireAnalysisType::Thermal => default_reference_temp_c(),
        WireAnalysisType::ThermalStress { reference_temp_c } => *reference_temp_c,
        WireAnalysisType::Static
        | WireAnalysisType::Modal { .. }
        | WireAnalysisType::Buckle { .. }
        | WireAnalysisType::NonlinearStatic { .. } => return None,
    };
    let expansion = if analysis.is_thermal_stress() { m.thermal_expansion_1_k.map(Directional::Isotropic) } else { None };
    Some(Thermal {
        conductivity: m.conductivity_w_m_k.map(Directional::Isotropic),
        specific_heat: None,
        expansion,
        reference_temperature: kelvin(m.reference_temp_c.unwrap_or(study_reference_c)),
    })
}

/// Every body's material conducts heat (a positive, finite conductivity).
fn require_conductivity(asm: &Assembly<'_>) -> Result<(), WorkerError> {
    for body in &asm.bodies {
        let m = body.material;
        if !m.conductivity_w_m_k.is_some_and(|k| k.is_finite() && k > 0.0) {
            return Err(WorkerError::invalid_hint(
                Some(&m.name),
                format!("material '{}' has no thermal conductivity", m.name),
                format!("Give material '{}' a positive thermal conductivity (W/m·K) for a thermal study.", m.name),
            ));
        }
    }
    Ok(())
}

/// Fails with [`WorkerError::ThermallyUnderConstrained`] when a group of tied bodies has neither a
/// prescribed temperature nor a convection on any of its faces: its steady temperature is then
/// fixed only up to a constant. Runs before meshing.
fn check_thermal_level(job: &WireJob, asm: &Assembly<'_>) -> Result<(), WorkerError> {
    let mut held = vec![false; asm.bodies.len()];
    let mut hold = |owner: &str, refs: &[fx_sim_wire::WireFaceRef]| -> Result<(), WorkerError> {
        for f in asm.resolve(owner, refs)? {
            if let Some(slot) = held.get_mut(asm.body_of_face(f)) {
                *slot = true;
            }
        }
        Ok(())
    };
    for c in job.constraints.iter().filter(|c| matches!(c, WireConstraint::Temperature { .. })) {
        hold(c.name(), &c.resolved_face_refs())?;
    }
    for l in job.loads.iter().filter(|l| matches!(l, WireLoad::Convection { .. })) {
        hold(l.name(), &l.resolved_face_refs())?;
    }
    let free: Vec<Vec<usize>> = rigid::clusters(asm.bodies.len(), &asm.tie_links(&job.ties))
        .into_iter()
        .filter(|group| !group.iter().any(|&b| held.get(b).copied().unwrap_or(false)))
        .collect();
    if free.is_empty() {
        return Ok(());
    }
    let message = if asm.is_multi() {
        let names: Vec<String> = free.iter().map(|g| asm.bodies_label(g)).collect();
        format!(
            "the steady temperature of {} is not determined: no prescribed temperature or convection acts on it",
            names.join("; ")
        )
    } else {
        "the steady temperature is not determined: no prescribed temperature or convection acts on the part".to_string()
    };
    Err(WorkerError::ThermallyUnderConstrained { message, hint: THERMAL_LEVEL_HINT.to_string() })
}

/// Checks of a steady thermal job: the shared checks (elastic constants are not needed), a
/// conductivity on every body and a fixed temperature level in every group of tied bodies. The
/// six-motion support check does not apply: heat conduction has no rigid-body motion.
pub fn validate_thermal_job(job: &WireJob, asm: &Assembly<'_>) -> Result<(), WorkerError> {
    validate_common(job, asm)?;
    require_conductivity(asm)?;
    check_thermal_level(job, asm)
}

/// Checks of a thermal stress job: the shared checks (with the elastic constants), the
/// conductivity, expansion coefficient and stress-free temperature of every body, a fixed
/// temperature level and all six rigid-body motions held in every group of tied bodies.
pub fn validate_thermal_stress_job(job: &WireJob, asm: &Assembly<'_>, reference_temp_c: f64) -> Result<(), WorkerError> {
    validate_common(job, asm)?;
    check_celsius("analysis", "the reference temperature", reference_temp_c)?;
    require_conductivity(asm)?;
    for body in &asm.bodies {
        let m = body.material;
        if !m.thermal_expansion_1_k.is_some_and(f64::is_finite) {
            return Err(WorkerError::invalid_hint(
                Some(&m.name),
                format!("material '{}' has no thermal expansion coefficient", m.name),
                format!("Give material '{}' a thermal expansion coefficient (1/K) for a thermal stress study.", m.name),
            ));
        }
        if let Some(t) = m.reference_temp_c {
            check_celsius(&m.name, "the material's reference temperature", t)?;
        }
    }
    check_thermal_level(job, asm)?;
    check_rigid_body_restraint(job, asm)
}

// ---------------------------------------------------------------- solving

/// A heat solution per mesh node (mesh node `i` is solver label `i + 1`): °C and W/m² (`NaN` and
/// zero where conduction did not reach, which a valid model never leaves).
struct NodalHeat {
    temperature_c: Vec<f64>,
    flux: Vec<[f64; 3]>,
}

impl NodalHeat {
    fn new(nodes: usize, heat: &HeatResult) -> Self {
        let index = label_index(&heat.nodes);
        let t = heat.temperature();
        let at = |i: usize| u32::try_from(i + 1).ok().and_then(|label| index.get(&label)).copied();
        let temperature_c = (0..nodes).map(|i| at(i).and_then(|k| t.get(k)).map_or(f64::NAN, |&tk| celsius(tk))).collect();
        let flux = (0..nodes).map(|i| at(i).and_then(|k| heat.flux.get(k)).copied().unwrap_or_default()).collect();
        NodalHeat { temperature_c, flux }
    }

    /// `(min, max)` temperature (°C) over `nodes`, or `None` when none has one.
    fn range(&self, nodes: impl Iterator<Item = usize>) -> Option<(f64, f64)> {
        nodes
            .filter_map(|i| self.temperature_c.get(i).copied())
            .filter(|t| t.is_finite())
            .fold(None, |acc, t| Some(acc.map_or((t, t), |(lo, hi): (f64, f64)| (lo.min(t), hi.max(t)))))
    }
}

/// The steady heat balance and temperature range of a heat solve.
///
/// Heat in and out add the positive and negative parts of every heat load's flow and of every
/// prescribed node's reaction (the heat a held temperature supplies or removes). The balance
/// error is `|applied + reaction|` over the larger of the gross load and reaction flows.
fn thermal_summary(heat: &HeatResult, nodal: &NodalHeat, reference_temp_c: Option<f64>) -> WireThermalSummary {
    let (min_temperature_c, max_temperature_c) = nodal.range(0..nodal.temperature_c.len()).unwrap_or((0.0, 0.0));
    let max_heat_flux_w_m2 = nodal.flux.iter().map(|q| vec3_norm(*q)).filter(|q| q.is_finite()).fold(0.0, f64::max);
    let flows = || heat.loads.iter().map(|l| l.heat).chain(heat.reaction.iter().copied()).filter(|q| q.is_finite());
    let total_heat_in_w: f64 = flows().filter(|q| *q > 0.0).sum();
    let total_heat_out_w: f64 = -flows().filter(|q| *q < 0.0).sum::<f64>();
    let gross_applied: f64 = heat.loads.iter().map(|l| l.heat.abs()).sum();
    let gross_reaction: f64 = heat.reaction.iter().map(|r| r.abs()).sum();
    let scale = gross_applied.max(gross_reaction).max(MIN_HEAT_SCALE_W);
    WireThermalSummary {
        min_temperature_c,
        max_temperature_c,
        max_heat_flux_w_m2,
        total_heat_in_w,
        total_heat_out_w,
        heat_balance_error_rel: (heat.applied_total + heat.reaction_total).abs() / scale,
        reference_temp_c,
    }
}

/// The five thermal node fields of the surface vertices, in wire order.
fn thermal_fields(surface: &SurfaceMesh, nodal: &NodalHeat) -> Vec<NamedScalarField> {
    let temperature: Vec<f32> =
        surface.mesh_node.iter().map(|&n| nodal.temperature_c.get(n as usize).copied().unwrap_or(f64::NAN) as f32).collect();
    let flux: Vec<[f64; 3]> = surface.mesh_node.iter().map(|&n| nodal.flux.get(n as usize).copied().unwrap_or_default()).collect();
    let comp = |c: usize| flux.iter().map(|q| q[c] as f32).collect::<Vec<f32>>();
    vec![
        scalar_field(FIELD_TEMPERATURE, "C", FieldLocation::Node, temperature),
        scalar_field(FIELD_HEAT_FLUX_MAG, "W/m^2", FieldLocation::Node, flux.iter().map(|q| vec3_norm(*q) as f32).collect()),
        scalar_field(FIELD_HEAT_FLUX_X, "W/m^2", FieldLocation::Node, comp(0)),
        scalar_field(FIELD_HEAT_FLUX_Y, "W/m^2", FieldLocation::Node, comp(1)),
        scalar_field(FIELD_HEAT_FLUX_Z, "W/m^2", FieldLocation::Node, comp(2)),
    ]
}

/// Fills each body summary's temperature range from that body's own nodes.
fn add_body_temperatures(summaries: &mut [WireBodySummary], layout: &BodyLayout, nodal: &NodalHeat) {
    for (b, summary) in summaries.iter_mut().enumerate() {
        if let Some((lo, hi)) = layout.node_ranges.get(b).and_then(|r| nodal.range(r.clone())) {
            summary.min_temperature_c = Some(lo);
            summary.max_temperature_c = Some(hi);
        }
    }
}

/// Solve the heat step of a prepared model.
fn heat_solve(job: &WireJob, model: &fieldcraft_model::Model) -> Result<HeatResult, WorkerError> {
    let (limits, threads) = solver_limits(job);
    Ok(fieldcraft_parallel::with_threads(threads, || solve_heat(model, Some(THERMAL_STEP), &limits))?)
}

/// Solve a prepared steady thermal study.
pub fn solve_thermal_job(job: &WireJob, prepared: Prepared, progress: ProgressSink<'_>) -> Result<SolveOutput, WorkerError> {
    let Prepared { qmesh, model, mut warnings, mesh_elapsed_ms, cad_volume_error_rel, layout, tie_names, .. } = prepared;
    progress(WireStage::Solving, "Solving heat conduction", 0.55);
    let solve_start = Instant::now();
    let heat = heat_solve(job, &model)?;
    let solve_elapsed_ms = solve_start.elapsed().as_millis() as u64;
    warnings.extend(heat.warnings.iter().cloned());
    surface_tie_warnings(&mut warnings, &tie_names);

    progress(WireStage::RecoveringStress, "Recovering heat flux", 0.85);
    let nodal = NodalHeat::new(qmesh.points.len(), &heat);
    let thermal = thermal_summary(&heat, &nodal, None);
    let surface = SurfaceMesh::new(&qmesh);
    let frame = SurfaceFrame {
        label: "Thermal".into(),
        displacements_m: vec![[0.0; 3]; surface.mesh_node.len()],
        max_displacement_m: 0.0,
        fields: thermal_fields(&surface, &nodal),
    };
    let surface_field = surface.into_field(&layout.faces, vec![frame]);
    let volume_vtu = if job.export_volume_vtu {
        Some(vtu::thermal_volume_vtu(&qmesh, &nodal.temperature_c, &nodal.flux, None, &layout.cell_body_ids())?)
    } else {
        None
    };
    let mut body_summaries = count_body_summaries(&layout);
    add_body_temperatures(&mut body_summaries, &layout, &nodal);

    let summary = WireResultSummary {
        protocol_version: PROTOCOL_VERSION,
        job_id: job.job_id.clone(),
        study_id: job.study_id.clone(),
        node_count: qmesh.points.len(),
        element_count: qmesh.elements.len(),
        dof_count: heat.stats.dofs,
        equation_count: heat.stats.equations,
        factor_entries: heat.stats.factor_entries,
        mesh_volume_m3: qmesh.report.volume,
        cad_volume_error_rel,
        min_scaled_jacobian: qmesh.report.output.min_scaled_jacobian,
        straightened_edges: qmesh.report.straightened,
        unsnapped_vertices: qmesh.report.unsnapped,
        max_displacement_m: 0.0,
        max_von_mises_pa: 0.0,
        min_safety_factor: None,
        applied_force_n: [0.0; 3],
        reaction_force_n: [0.0; 3],
        equilibrium_error_rel: 0.0,
        strain_energy_j: 0.0,
        mesh_elapsed_ms,
        solve_elapsed_ms,
        warnings,
        surface_field_file: Some("surface_field.bin".into()),
        surface_max_von_mises_pa: 0.0,
        stress_is_nodal_averaged: false,
        worker_fingerprint: worker_info().cache_fingerprint(),
        mesh_quality: Some(diagnostics::mesh_quality(&qmesh)),
        stress_jump: None,
        // Set once `results/mesh.vtu` is on disk (`run_job_folder`).
        volume_vtu_file: None,
        modal: None,
        buckling: None,
        body_summaries,
        thermal: Some(thermal),
        nonlinear: None,
    };
    Ok(SolveOutput { summary, surface_field, volume_vtu })
}

/// Solve a prepared thermal stress study: the steady heat step, then the coupled stress step.
pub fn solve_thermal_stress_job(
    job: &WireJob,
    prepared: Prepared,
    reference_temp_c: f64,
    progress: ProgressSink<'_>,
) -> Result<SolveOutput, WorkerError> {
    let Prepared { qmesh, model, mut warnings, mesh_elapsed_ms, cad_volume_error_rel, layout, tie_names, .. } = prepared;
    progress(WireStage::Solving, "Solving heat conduction", 0.45);
    let solve_start = Instant::now();
    let heat = heat_solve(job, &model)?;
    warnings.extend(heat.warnings.iter().cloned());
    progress(WireStage::Solving, "Solving thermal stresses", 0.65);
    let (limits, threads) = solver_limits(job);
    let res = fieldcraft_parallel::with_threads(threads, || solve_static(&model, Some(THERMAL_STRESS_STEP), &limits))?;
    let solve_elapsed_ms = solve_start.elapsed().as_millis() as u64;

    progress(WireStage::RecoveringStress, "Recovering stresses and heat flux", 0.85);
    let nodal = NodalHeat::new(qmesh.points.len(), &heat);
    let timing = Timing { mesh_elapsed_ms, solve_elapsed_ms, cad_volume_error_rel };
    let (mut summary, mut surface_field) = static_results(job, &qmesh, &layout, &res, warnings, &tie_names, timing);

    // The thermal loads cancel over the part, so measure the imbalance against the larger of the
    // applied and reaction totals (at least 1 N), never against a near-zero net load.
    let imbalance = vec3_norm([
        res.applied_total[0] + res.reaction_total[0],
        res.applied_total[1] + res.reaction_total[1],
        res.applied_total[2] + res.reaction_total[2],
    ]);
    let scale = vec3_norm(res.applied_total).max(vec3_norm(res.reaction_total)).max(MIN_FORCE_SCALE_N);
    summary.equilibrium_error_rel = imbalance / scale;
    summary.dof_count = summary.dof_count.max(heat.stats.dofs);
    summary.thermal = Some(thermal_summary(&heat, &nodal, Some(reference_temp_c)));
    add_body_temperatures(&mut summary.body_summaries, &layout, &nodal);

    // Frame 0 keeps the eight static fields and gains the five thermal ones.
    let surface = SurfaceMesh::new(&qmesh);
    if let Some(frame) = surface_field.frames.first_mut() {
        frame.label = "Thermal Stress".into();
        frame.fields.extend(thermal_fields(&surface, &nodal));
    }
    let volume_vtu = if job.export_volume_vtu {
        Some(vtu::thermal_volume_vtu(&qmesh, &nodal.temperature_c, &nodal.flux, Some(&res), &layout.cell_body_ids())?)
    } else {
        None
    };
    Ok(SolveOutput { summary, surface_field, volume_vtu })
}

// ---------------------------------------------------------------- oracles (self-test Gate 9)

/// Slab length (m) along X; every thermal oracle bar is `100 × 10 × 10 mm`.
pub const SLAB_L_M: f64 = 0.1;
/// Slab cross-section (m²).
pub const SLAB_A_M2: f64 = 1e-4;
/// Steel conductivity (W/m·K) of the oracles.
pub const STEEL_K: f64 = 50.0;
/// Copper conductivity (W/m·K) of the tied oracle.
pub const COPPER_K: f64 = 385.0;
/// Steel expansion coefficient (1/K) of the oracles.
pub const STEEL_ALPHA: f64 = 12e-6;
/// Mesh size (m) of the thermal oracles.
const THERMAL_MESH_M: f64 = 0.005;

/// Steel (`E = 200 GPa`, `ν = 0.3`) that conducts (`k = 50`) and expands (`α = 12e-6`).
pub fn thermal_steel() -> WireMaterial {
    WireMaterial {
        name: "Steel".into(),
        conductivity_w_m_k: Some(STEEL_K),
        thermal_expansion_1_k: Some(STEEL_ALPHA),
        ..steel()
    }
}

/// Copper (`k = 385`).
pub fn thermal_copper() -> WireMaterial {
    WireMaterial {
        name: "Copper".into(),
        young_pa: 117e9,
        poisson: 0.34,
        density_kg_m3: Some(8960.0),
        yield_pa: Some(70e6),
        conductivity_w_m_k: Some(COPPER_K),
        thermal_expansion_1_k: Some(17e-6),
        reference_temp_c: None,
        hardening_modulus_pa: None,
    }
}

/// A prescribed temperature (°C) on the named faces.
pub fn temperature(name: &str, faces: &[&str], temperature_c: f64) -> WireConstraint {
    WireConstraint::Temperature {
        name: name.into(),
        face_names: faces.iter().map(|f| (*f).to_string()).collect(),
        face_refs: Vec::new(),
        temperature_c,
    }
}

pub fn heat_flux(name: &str, faces: &[&str], flux_w_m2: f64) -> WireLoad {
    WireLoad::HeatFlux {
        name: name.into(),
        face_names: faces.iter().map(|f| (*f).to_string()).collect(),
        face_refs: Vec::new(),
        flux_w_m2,
    }
}

pub fn convection(name: &str, faces: &[&str], film_w_m2_k: f64, ambient_temp_c: f64) -> WireLoad {
    WireLoad::Convection {
        name: name.into(),
        face_names: faces.iter().map(|f| (*f).to_string()).collect(),
        face_refs: Vec::new(),
        film_w_m2_k,
        ambient_temp_c,
    }
}

pub fn heat_generation(name: &str, power_w_m3: f64) -> WireLoad {
    WireLoad::HeatGeneration { name: name.into(), body: None, power_w_m3 }
}

/// The `100 × 10 × 10 mm` thermal steel slab as a study of kind `analysis`.
pub fn slab_job(id: &str, analysis: WireAnalysisType, constraints: Vec<WireConstraint>, loads: Vec<WireLoad>) -> WireJob {
    let mut job = oracles::job(
        id,
        build_box_geometry_mm(SLAB_L_M * 1e3, 10.0, 10.0),
        oracles::mesh(THERMAL_MESH_M),
        constraints,
        loads,
    );
    job.material = thermal_steel();
    job.analysis = analysis;
    job
}

fn solve(job: &WireJob) -> OracleResult<SolveOutput> {
    Ok(crate::SimBackend::solve(&crate::FieldCraftBackend, job, &mut crate::no_progress())?)
}

fn thermal_of(out: &SolveOutput) -> OracleResult<&WireThermalSummary> {
    out.summary.thermal.as_ref().ok_or_else(|| "a thermal solve returned no thermal summary".into())
}

/// Mean frame-0 value of node field `field` over the surface vertices of CAD face `face`.
fn face_mean(surface: &WireSurfaceField, field: &str, face: &str) -> OracleResult<f64> {
    let values = node_field(surface, field)?;
    Ok(mean(face_vertices(surface, face)?.into_iter().filter_map(|v| values.get(v).copied())))
}

/// Plane wall, `T(0) = 100 °C`, `T(L) = 20 °C`.
pub fn slab_job_100_20() -> WireJob {
    slab_job(
        "oracle-thermal-slab",
        WireAnalysisType::Thermal,
        vec![temperature("Hot", &["X_MIN"], 100.0), temperature("Cold", &["X_MAX"], 20.0)],
        Vec::new(),
    )
}

/// Plane wall: the temperature range, the uniform flux `k ΔT / L = 40 000 W/m²`, the heat
/// `q″ A = 4 W` and a steady balance.
pub fn slab_oracle() -> OracleResult<Vec<Check>> {
    let out = solve(&slab_job_100_20())?;
    let t = thermal_of(&out)?;
    let q = STEEL_K * 80.0 / SLAB_L_M;
    Ok(vec![
        Check::new("slab min temperature (°C)", t.min_temperature_c, 20.0, 1e-6),
        Check::new("slab max temperature (°C)", t.max_temperature_c, 100.0, 1e-6),
        Check::new("slab heat flux (W/m²) vs k ΔT / L", t.max_heat_flux_w_m2, q, 1e-3),
        Check::new("slab heat in (W) vs q″ A", t.total_heat_in_w, q * SLAB_A_M2, 1e-3),
        Check::new("slab heat out (W) vs q″ A", t.total_heat_out_w, q * SLAB_A_M2, 1e-3),
        Check::at_most("slab heat balance error", t.heat_balance_error_rel, 1e-10),
        Check::new("slab mean heat flux x on Y_MIN (W/m²)", face_mean(&out.surface_field, FIELD_HEAT_FLUX_X, "Y_MIN")?, q, 1e-3),
    ])
}

/// `1000 W/m²` into `X_MIN`, convection `h = 50`, `T∞ = 20 °C` on `X_MAX`.
pub fn convection_job() -> WireJob {
    slab_job(
        "oracle-thermal-convection",
        WireAnalysisType::Thermal,
        Vec::new(),
        vec![heat_flux("Heater", &["X_MIN"], 1000.0), convection("Air", &["X_MAX"], 50.0, 20.0)],
    )
}

/// Flux in, convection out: `T(L) = T∞ + q″ / h = 40 °C`, `T(0) = T(L) + q″ L / k = 42 °C`.
pub fn convection_oracle() -> OracleResult<Vec<Check>> {
    let out = solve(&convection_job())?;
    let t = thermal_of(&out)?;
    let (q, h, k) = (1000.0, 50.0, STEEL_K);
    let t_l = 20.0 + q / h;
    let t_0 = t_l + q * SLAB_L_M / k;
    Ok(vec![
        Check::new("convection T(L) (°C) vs T∞ + q″/h", face_mean(&out.surface_field, FIELD_TEMPERATURE, "X_MAX")?, t_l, 1e-3),
        Check::new("convection T(0) (°C) vs T(L) + q″L/k", face_mean(&out.surface_field, FIELD_TEMPERATURE, "X_MIN")?, t_0, 1e-3),
        Check::new("convection min temperature (°C)", t.min_temperature_c, t_l, 1e-3),
        Check::new("convection max temperature (°C)", t.max_temperature_c, t_0, 1e-3),
        Check::new("convection heat in (W) vs q″ A", t.total_heat_in_w, q * SLAB_A_M2, 1e-3),
        Check::new("convection heat out (W) vs q″ A", t.total_heat_out_w, q * SLAB_A_M2, 1e-3),
        Check::at_most("convection heat balance error", t.heat_balance_error_rel, 1e-10),
    ])
}

/// Uniform generation `1e6 W/m³`, both ends held at `20 °C`.
pub fn generation_job() -> WireJob {
    slab_job(
        "oracle-thermal-generation",
        WireAnalysisType::Thermal,
        vec![temperature("Ends", &["X_MIN", "X_MAX"], 20.0)],
        vec![heat_generation("Joule heating", 1e6)],
    )
}

/// Generation: `T_max = 20 + q‴ L² / (8 k) = 45 °C` and the generated `q‴ V = 10 W` leaving.
pub fn generation_oracle() -> OracleResult<Vec<Check>> {
    let out = solve(&generation_job())?;
    let t = thermal_of(&out)?;
    let g = 1e6;
    let peak = 20.0 + g * SLAB_L_M * SLAB_L_M / (8.0 * STEEL_K);
    Ok(vec![
        Check::new("generation peak temperature (°C) vs q‴L²/(8k)", t.max_temperature_c, peak, 2e-3),
        Check::new("generation min temperature (°C)", t.min_temperature_c, 20.0, 1e-6),
        Check::new("generation heat in (W) vs q‴ V", t.total_heat_in_w, g * SLAB_A_M2 * SLAB_L_M, 1e-3),
        Check::new("generation heat out (W) vs q‴ V", t.total_heat_out_w, g * SLAB_A_M2 * SLAB_L_M, 1e-3),
        Check::at_most("generation heat balance error", t.heat_balance_error_rel, 1e-10),
    ])
}

/// Uniform `120 °C` (held on `X_MIN`, nothing else conducts heat in or out), stress-free at
/// `20 °C`, on frictionless supports on `X_MIN`, `Y_MIN`, `Z_MIN`.
pub fn free_expansion_job() -> WireJob {
    slab_job(
        "oracle-thermal-free-expansion",
        WireAnalysisType::ThermalStress { reference_temp_c: 20.0 },
        vec![
            temperature("Hot", &["X_MIN"], 120.0),
            oracles::frictionless("Slide X", &["X_MIN"]),
            oracles::frictionless("Slide Y", &["Y_MIN"]),
            oracles::frictionless("Slide Z", &["Z_MIN"]),
        ],
        Vec::new(),
    )
}

/// Free expansion: `δx = α ΔT L = 1.2e-4 m`, no stress.
pub fn free_expansion_oracle() -> OracleResult<Vec<Check>> {
    let out = solve(&free_expansion_job())?;
    let t = thermal_of(&out)?;
    let delta = STEEL_ALPHA * 100.0 * SLAB_L_M;
    Ok(vec![
        Check::new("free expansion δx (m) vs α ΔT L", face_mean(&out.surface_field, "disp_x", "X_MAX")?, delta, 1e-3),
        Check::new("free expansion uniform temperature (°C)", t.max_temperature_c, 120.0, 1e-9),
        Check::at_most("free expansion max von Mises (Pa)", out.summary.max_von_mises_pa, 10.0),
        Check::at_most("free expansion equilibrium error", out.summary.equilibrium_error_rel, 1e-6),
        Check::new("free expansion reference temperature (°C)", t.reference_temp_c.unwrap_or(f64::NAN), 20.0, 0.0),
    ])
}

/// The heated bar held axially at both ends (frictionless `X_MIN`, `X_MAX`), free to grow
/// sideways (frictionless `Y_MIN`, `Z_MIN` only).
pub fn constrained_bar_job() -> WireJob {
    slab_job(
        "oracle-thermal-constrained-bar",
        WireAnalysisType::ThermalStress { reference_temp_c: 20.0 },
        vec![
            temperature("Hot", &["X_MIN"], 120.0),
            oracles::frictionless("End A", &["X_MIN"]),
            oracles::frictionless("End B", &["X_MAX"]),
            oracles::frictionless("Slide Y", &["Y_MIN"]),
            oracles::frictionless("Slide Z", &["Z_MIN"]),
        ],
        Vec::new(),
    )
}

/// Axially held bar: uniaxial `σx = −E α ΔT`, von Mises `E α ΔT = 240 MPa`.
pub fn constrained_bar_oracle() -> OracleResult<Vec<Check>> {
    let job = constrained_bar_job();
    let out = solve(&job)?;
    let sigma = job.material.young_pa * STEEL_ALPHA * 100.0;
    Ok(vec![
        Check::new("constrained bar max von Mises (Pa) vs E α ΔT", out.summary.max_von_mises_pa, sigma, 1e-3),
        Check::new("constrained bar principal min (Pa) vs −E α ΔT", face_mean(&out.surface_field, "principal_min", "Y_MAX")?, -sigma, 1e-3),
        Check::at_most("constrained bar equilibrium error", out.summary.equilibrium_error_rel, 1e-6),
    ])
}

/// Steel `[0, 50] mm` (`k = 50`, 4 mm mesh) tied at `x = 50 mm` to copper `[50, 100] mm`
/// (`k = 385`, 5 mm mesh), `100 °C` at the steel end and `20 °C` at the copper end.
pub fn tied_conduction_job() -> WireJob {
    let mut job = tied::assembly_job(
        "oracle-thermal-tied",
        vec![
            tied::box_body("Steel", [50.0, 10.0, 10.0], [0.0; 3], thermal_steel(), Some(0.004)),
            tied::box_body("Copper", [50.0, 10.0, 10.0], [50.0, 0.0, 0.0], thermal_copper(), Some(0.005)),
        ],
        // The finer steel mesh is the secondary side.
        vec![tied::tie("Interface", tied::face(1, "X_MIN"), tied::face(0, "X_MAX"))],
        0.005,
        vec![
            WireConstraint::Temperature {
                name: "Hot".into(),
                face_names: Vec::new(),
                face_refs: vec![tied::face(0, "X_MIN")],
                temperature_c: 100.0,
            },
            WireConstraint::Temperature {
                name: "Cold".into(),
                face_names: Vec::new(),
                face_refs: vec![tied::face(1, "X_MAX")],
                temperature_c: 20.0,
            },
        ],
        Vec::new(),
    );
    job.material = thermal_steel();
    job.analysis = WireAnalysisType::Thermal;
    job
}

/// Interface temperature of two walls in series: `T₀ − q″ L₁ / k₁`, `q″ = ΔT / (L₁/k₁ + L₂/k₂)`.
pub fn tied_interface_c() -> f64 {
    let (l1, l2) = (0.05, 0.05);
    let q = 80.0 / (l1 / STEEL_K + l2 / COPPER_K);
    100.0 - q * l1 / STEEL_K
}

/// Two tied walls in series: the interface temperature on both sides and each body's range.
pub fn tied_conduction_oracle() -> OracleResult<Vec<Check>> {
    let out = solve(&tied_conduction_job())?;
    let ti = tied_interface_c();
    let bodies = &out.summary.body_summaries;
    let body = |id: &str| bodies.iter().find(|b| b.id == id).ok_or_else(|| format!("no body summary for {id}"));
    let (steel, copper) = (body("Steel")?, body("Copper")?);
    let t = thermal_of(&out)?;
    Ok(vec![
        Check::new("tied steel-side interface temperature (°C)", face_mean(&out.surface_field, FIELD_TEMPERATURE, "Steel::X_MAX")?, ti, 5e-3),
        Check::new("tied copper-side interface temperature (°C)", face_mean(&out.surface_field, FIELD_TEMPERATURE, "Copper::X_MIN")?, ti, 5e-3),
        Check::new("tied steel body max temperature (°C)", steel.max_temperature_c.unwrap_or(f64::NAN), 100.0, 1e-6),
        Check::new("tied steel body min temperature (°C)", steel.min_temperature_c.unwrap_or(f64::NAN), ti, 5e-3),
        Check::new("tied copper body max temperature (°C)", copper.max_temperature_c.unwrap_or(f64::NAN), ti, 5e-3),
        Check::new("tied copper body min temperature (°C)", copper.min_temperature_c.unwrap_or(f64::NAN), 20.0, 1e-6),
        Check::at_most("tied heat balance error", t.heat_balance_error_rel, 1e-8),
    ])
}

/// Heat flux into the slab and nothing to take it away or fix the temperature level.
pub fn flux_only_job() -> WireJob {
    slab_job("oracle-thermal-flux-only", WireAnalysisType::Thermal, Vec::new(), vec![heat_flux("Heater", &["X_MIN"], 1000.0)])
}

/// A flux-only steady study is refused before meshing as under-constrained, with the hint.
pub fn flux_only_refused_oracle() -> OracleResult<Vec<Check>> {
    let t0 = Instant::now();
    let err = match solve(&flux_only_job()) {
        Ok(_) => return Err("a flux-only steady thermal study solved".into()),
        Err(e) => e.downcast::<WorkerError>().map_err(|e| format!("not a worker error: {e}"))?,
    };
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
    let wire = err.to_wire();
    let hinted = wire.hint.as_deref() == Some(THERMAL_LEVEL_HINT);
    Ok(vec![
        Check::new("flux-only study refused as under-constrained", f64::from(u8::from(wire.code == WireErrorCode::UnderConstrained)), 1.0, 0.0),
        Check::new("flux-only refusal carries the temperature-level hint", f64::from(u8::from(hinted)), 1.0, 0.0),
        // Refused before meshing: far quicker than a mesh of the slab.
        Check::at_most("flux-only refusal time (ms, before meshing)", elapsed_ms, 50.0),
    ])
}

/// The thermal oracles `fea-worker self-test` runs (Gate 9).
pub fn all_thermal_oracles() -> Vec<(&'static str, oracles::Oracle)> {
    vec![
        ("Plane wall 100 → 20 °C (q″ = k ΔT / L)", slab_oracle),
        ("Flux in, convection out (T(L) = T∞ + q″/h)", convection_oracle),
        ("Uniform generation, both ends held (q‴L²/8k)", generation_oracle),
        ("Free thermal expansion (δ = α ΔT L, σ = 0)", free_expansion_oracle),
        ("Axially held heated bar (σ = E α ΔT)", constrained_bar_oracle),
        ("Steel tied to copper, non-matching meshes (series walls)", tied_conduction_oracle),
        ("Flux-only steady study refused before meshing", flux_only_refused_oracle),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use fx_sim_wire::{WireError, WireFaceRef};

    fn assert_checks(checks: &[Check]) {
        for c in checks {
            println!("{}", c.line());
        }
        for c in checks {
            assert!(c.passes(), "{}", c.line());
        }
    }

    fn wire_error(job: &WireJob) -> WireError {
        match solve(job) {
            Ok(_) => panic!("{} solved although it is invalid", job.job_id),
            Err(e) => e.downcast::<WorkerError>().expect("a worker error").to_wire(),
        }
    }

    #[test]
    fn celsius_and_kelvin_round_trip() {
        assert_eq!(kelvin(0.0), 273.15);
        assert_eq!(kelvin(-273.15), 0.0);
        assert!((celsius(kelvin(36.6)) - 36.6).abs() < 1e-12);
        assert!(check_celsius("x", "t", -273.15).is_ok());
        assert!(check_celsius("x", "t", -273.16).is_err());
        assert!(check_celsius("x", "t", f64::NAN).is_err());
    }

    #[test]
    fn fieldcraft_thermal_properties_follow_the_study() {
        let m = WireMaterial { reference_temp_c: None, ..thermal_steel() };
        assert!(fieldcraft_thermal(&WireAnalysisType::Static, &m).is_none());
        let th = fieldcraft_thermal(&WireAnalysisType::Thermal, &m).expect("thermal");
        assert_eq!(th.conductivity, Some(Directional::Isotropic(STEEL_K)));
        // A steady thermal study never strains anything.
        assert_eq!(th.expansion, None);
        let ts = fieldcraft_thermal(&WireAnalysisType::ThermalStress { reference_temp_c: 35.0 }, &m).expect("thermal stress");
        assert_eq!(ts.expansion, Some(Directional::Isotropic(STEEL_ALPHA)));
        assert!((ts.reference_temperature - kelvin(35.0)).abs() < 1e-12);
        // The material's own stress-free temperature wins over the study's.
        let own = WireMaterial { reference_temp_c: Some(-10.0), ..thermal_steel() };
        let ts = fieldcraft_thermal(&WireAnalysisType::ThermalStress { reference_temp_c: 35.0 }, &own).expect("thermal stress");
        assert!((ts.reference_temperature - kelvin(-10.0)).abs() < 1e-12);
    }

    #[test]
    fn plane_wall_matches_fourier() {
        assert_checks(&slab_oracle().expect("slab"));
    }

    #[test]
    fn flux_and_convection_match_the_wall_solution() {
        assert_checks(&convection_oracle().expect("convection"));
    }

    #[test]
    fn generation_peak_matches_the_parabola() {
        assert_checks(&generation_oracle().expect("generation"));
    }

    #[test]
    fn free_expansion_grows_without_stress() {
        assert_checks(&free_expansion_oracle().expect("free expansion"));
    }

    #[test]
    fn held_bar_carries_e_alpha_delta_t() {
        assert_checks(&constrained_bar_oracle().expect("constrained bar"));
    }

    #[test]
    fn tied_steel_and_copper_conduct_in_series() {
        assert!((tied_interface_c() - 29.1954).abs() < 1e-3, "{}", tied_interface_c());
        assert_checks(&tied_conduction_oracle().expect("tied"));
    }

    #[test]
    fn flux_only_is_refused_before_meshing() {
        assert_checks(&flux_only_refused_oracle().expect("refused"));
        let err = wire_error(&flux_only_job());
        assert_eq!(err.owner.as_deref(), Some("constraints"));
        assert!(err.free_motions.is_empty());
    }

    #[test]
    fn untied_second_body_without_a_temperature_is_named() {
        // Untied, each body is still held by its own prescribed temperature.
        let mut job = tied_conduction_job();
        job.ties.clear();
        assert!(solve(&job).is_ok());
        // Drop the copper's temperature: nothing fixes its level any more.
        let mut job = tied_conduction_job();
        job.ties.clear();
        job.constraints.truncate(1);
        let err = wire_error(&job);
        assert_eq!(err.code, WireErrorCode::UnderConstrained);
        assert!(err.message.contains("Copper"), "{}", err.message);
        assert_eq!(err.hint.as_deref(), Some(THERMAL_LEVEL_HINT));
    }

    #[test]
    fn thermal_frames_carry_temperature_and_flux() {
        let out = solve(&slab_job_100_20()).expect("solves");
        let frame = out.surface_field.frame0().expect("frame 0");
        assert_eq!(frame.label, "Thermal");
        assert!(frame.displacements_m.iter().all(|u| *u == [0.0; 3]));
        let names: Vec<&str> = frame.fields.iter().map(|f| f.name.as_str()).collect();
        assert_eq!(names, [FIELD_TEMPERATURE, FIELD_HEAT_FLUX_MAG, FIELD_HEAT_FLUX_X, FIELD_HEAT_FLUX_Y, FIELD_HEAT_FLUX_Z]);
        assert_eq!(frame.fields[0].unit, "C");
        assert!(frame.fields[1..].iter().all(|f| f.unit == "W/m^2"));
        assert!((f64::from(frame.fields[0].min_val) - 20.0).abs() < 1e-3);
        assert!((f64::from(frame.fields[0].max_val) - 100.0).abs() < 1e-3);
        let s = &out.summary;
        assert_eq!(s.max_von_mises_pa, 0.0);
        assert!(s.body_summaries.is_empty());
        assert!(s.thermal.as_ref().is_some_and(|t| t.reference_temp_c.is_none()));
        // The encoded field round-trips.
        let bytes = out.surface_field.to_bytes().expect("encode");
        assert_eq!(WireSurfaceField::from_bytes(&bytes).expect("FXSF"), out.surface_field);
    }

    #[test]
    fn thermal_stress_frames_carry_static_and_thermal_fields() {
        let out = solve(&free_expansion_job()).expect("solves");
        let frame = out.surface_field.frame0().expect("frame 0");
        assert_eq!(frame.label, "Thermal Stress");
        let names: Vec<&str> = frame.fields.iter().map(|f| f.name.as_str()).collect();
        let mut expected: Vec<&str> = crate::STATIC_FIELD_NAMES.to_vec();
        expected.extend([FIELD_TEMPERATURE, FIELD_HEAT_FLUX_MAG, FIELD_HEAT_FLUX_X, FIELD_HEAT_FLUX_Y, FIELD_HEAT_FLUX_Z]);
        assert_eq!(names, expected);
        assert!(out.summary.max_displacement_m > 1e-4);
        assert!(out.summary.strain_energy_j.abs() < 1e-6, "{}", out.summary.strain_energy_j);
    }

    #[test]
    fn thermal_inputs_are_checked() {
        // No conductivity.
        let mut job = slab_job_100_20();
        job.material.conductivity_w_m_k = None;
        let err = wire_error(&job);
        assert_eq!(err.code, WireErrorCode::InvalidInput);
        assert!(err.hint.unwrap_or_default().contains("thermal conductivity"));
        // Below absolute zero.
        let mut job = slab_job_100_20();
        job.constraints[0] = temperature("Hot", &["X_MIN"], -300.0);
        assert_eq!(wire_error(&job).code, WireErrorCode::InvalidInput);
        // Film coefficient not positive, ambient below absolute zero.
        for (film, ambient) in [(0.0, 20.0), (-5.0, 20.0), (10.0, -400.0)] {
            let job = slab_job("bad-film", WireAnalysisType::Thermal, Vec::new(), vec![convection("Air", &["X_MAX"], film, ambient)]);
            assert_eq!(wire_error(&job).code, WireErrorCode::InvalidInput, "{film} {ambient}");
        }
        // Zero or non-finite flux and generation.
        for load in [
            heat_flux("Heater", &["X_MIN"], 0.0),
            heat_flux("Heater", &["X_MIN"], f64::NAN),
            heat_generation("Gen", 0.0),
            heat_generation("Gen", f64::INFINITY),
        ] {
            let mut job = slab_job_100_20();
            job.loads = vec![load];
            assert_eq!(wire_error(&job).code, WireErrorCode::InvalidInput, "{:?}", job.loads);
        }
        // Heat generation in a body the study does not have.
        let mut job = slab_job_100_20();
        job.loads = vec![WireLoad::HeatGeneration { name: "Gen".into(), body: Some(3), power_w_m3: 1e5 }];
        let err = wire_error(&job);
        assert_eq!(err.code, WireErrorCode::InvalidInput);
        assert_eq!(err.owner.as_deref(), Some("Gen"));
        // A temperature on a face that does not exist.
        let mut job = slab_job_100_20();
        job.constraints[1] = temperature("Cold", &["X_MAXX"], 20.0);
        assert_eq!(wire_error(&job).code, WireErrorCode::UnknownFace);
        // A thermal stress study needs an expansion coefficient and a sane reference.
        let mut job = free_expansion_job();
        job.material.thermal_expansion_1_k = None;
        let err = wire_error(&job);
        assert_eq!(err.code, WireErrorCode::InvalidInput);
        assert!(err.hint.unwrap_or_default().contains("expansion"));
        let mut job = free_expansion_job();
        job.analysis = WireAnalysisType::ThermalStress { reference_temp_c: -500.0 };
        assert_eq!(wire_error(&job).code, WireErrorCode::InvalidInput);
        let mut job = free_expansion_job();
        job.material.reference_temp_c = Some(f64::NAN);
        assert_eq!(wire_error(&job).code, WireErrorCode::InvalidInput);
    }

    #[test]
    fn thermal_stress_needs_both_supports_and_a_temperature_level() {
        // Mechanically free (no supports holding motion).
        let mut job = free_expansion_job();
        job.constraints.truncate(1);
        let err = wire_error(&job);
        assert_eq!(err.code, WireErrorCode::UnderConstrained);
        assert!(!err.free_motions.is_empty());
        // Mechanically held, thermally free.
        let mut job = free_expansion_job();
        job.constraints.remove(0);
        let err = wire_error(&job);
        assert_eq!(err.code, WireErrorCode::UnderConstrained);
        assert_eq!(err.hint.as_deref(), Some(THERMAL_LEVEL_HINT));
    }

    #[test]
    fn a_steady_thermal_study_needs_no_mechanical_supports_or_elastic_constants() {
        let mut job = slab_job_100_20();
        job.material.young_pa = 0.0;
        job.material.poisson = f64::NAN;
        let out = solve(&job).expect("a thermal study ignores the elastic constants");
        let t = out.summary.thermal.expect("thermal summary");
        assert!((t.max_temperature_c - 100.0).abs() < 1e-6);
    }

    #[test]
    fn items_of_the_other_physics_are_ignored_with_a_warning() {
        // Mechanical supports and loads in a steady thermal study.
        let mut job = slab_job_100_20();
        job.constraints.push(oracles::fixed("Clamp", &["X_MIN"]));
        job.loads.push(WireLoad::Pressure { name: "Push".into(), face_refs: Vec::new(), face_names: vec!["X_MAX".into()], pressure_pa: 1e6 });
        let out = solve(&job).expect("solves");
        let w = &out.summary.warnings;
        assert!(w.iter().any(|w| w == "Support 'Clamp' does not act in a steady thermal study and is ignored"), "{w:?}");
        assert!(w.iter().any(|w| w == "Load 'Push' does not act in a steady thermal study and is ignored"), "{w:?}");
        // Heat items in a static study.
        let mut job = oracles::cantilever_job();
        let plain = oracles::solve(&job).expect("static").0;
        job.constraints.push(temperature("Hot", &["X_MAX"], 80.0));
        job.loads.push(heat_flux("Heater", &["X_MAX"], 100.0));
        let (summary, _) = oracles::solve(&job).expect("static with heat items");
        assert!(summary.warnings.iter().any(|w| w == "Support 'Hot' does not act in a static study and is ignored"));
        assert!(summary.warnings.iter().any(|w| w == "Load 'Heater' does not act in a static study and is ignored"));
        assert_eq!(summary.max_displacement_m, plain.max_displacement_m);
        assert!(summary.thermal.is_none());
    }

    #[test]
    fn generation_can_heat_one_body_only() {
        let mut job = tied_conduction_job();
        job.constraints = vec![WireConstraint::Temperature {
            name: "Ends".into(),
            face_names: Vec::new(),
            face_refs: vec![WireFaceRef { body: 0, face: "X_MIN".into() }, WireFaceRef { body: 1, face: "X_MAX".into() }],
            temperature_c: 20.0,
        }];
        job.loads = vec![WireLoad::HeatGeneration { name: "Copper heat".into(), body: Some(1), power_w_m3: 1e6 }];
        let out = solve(&job).expect("solves");
        let t = out.summary.thermal.expect("thermal");
        // Only the copper half generates: q‴ V = 1e6 × 5e-6 m³ = 5 W.
        assert!((t.total_heat_out_w - 5.0).abs() < 5e-3, "{}", t.total_heat_out_w);
    }

    fn vtu_array(doc: &str, name: &str) -> Vec<f64> {
        let open = format!("Name=\"{name}\"");
        let start = doc.find(&open).unwrap_or_else(|| panic!("no array {name}"));
        let body = &doc[start..];
        let body = &body[body.find('>').expect("tag end") + 1..];
        let body = &body[..body.find("</DataArray>").expect("array end")];
        body.split_whitespace().map(|v| v.parse().expect("number")).collect()
    }

    fn run_folder(job: &WireJob, tag: &str) -> (WireResultSummary, String) {
        let dir = std::env::temp_dir().join(format!("fea-worker-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("job dir");
        std::fs::write(dir.join("request.json"), serde_json::to_vec(job).expect("job")).expect("request");
        crate::run_job_folder(&dir, Some(2)).expect("run");
        let summary: WireResultSummary =
            serde_json::from_slice(&std::fs::read(dir.join("results/summary.json")).expect("summary")).expect("summary json");
        let doc = std::fs::read_to_string(dir.join("results/mesh.vtu")).expect("mesh.vtu");
        let _ = std::fs::remove_dir_all(&dir);
        (summary, doc)
    }

    #[test]
    fn run_folder_writes_thermal_results_and_vtu() {
        let mut job = tied_conduction_job();
        job.export_volume_vtu = true;
        let (summary, doc) = run_folder(&job, "thermal");
        assert!(summary.thermal.is_some());
        assert_eq!(summary.body_summaries.len(), 2);
        assert!(summary.body_summaries.iter().all(|b| b.min_temperature_c.is_some() && b.max_temperature_c.is_some()));
        assert!(doc.contains("<PointData Vectors=\"HeatFlux_W_m2\" Scalars=\"Temperature_C\">"));
        let points = vtu_array(&doc, "Points").len() / 3;
        let t = vtu_array(&doc, "Temperature_C");
        assert_eq!(t.len(), points);
        assert_eq!(vtu_array(&doc, "HeatFlux_W_m2").len(), 3 * points);
        assert!(t.iter().all(|t| (19.999..=100.001).contains(t)));
        assert!(doc.contains("Name=\"body_id\""));
        assert!(!doc.contains("von_mises"));
    }

    #[test]
    fn run_folder_writes_thermal_stress_vtu() {
        let mut job = constrained_bar_job();
        job.export_volume_vtu = true;
        let (summary, doc) = run_folder(&job, "thermal-stress");
        assert!(summary.thermal.as_ref().is_some_and(|t| t.reference_temp_c == Some(20.0)));
        for name in ["Displacement", "von_mises_avg_pa", "Temperature_C", "HeatFlux_W_m2", "von_mises_elem_max_pa"] {
            assert!(doc.contains(&format!("Name=\"{name}\"")), "{name}");
        }
        let vm = vtu_array(&doc, "von_mises_avg_pa");
        let peak = vm.iter().copied().fold(0.0, f64::max);
        assert!((peak - 240e6).abs() < 240e3, "{peak}");
        assert!(!doc.contains("body_id"));
    }

    #[test]
    fn thermal_jobs_round_trip_through_json() {
        let mut job = tied_conduction_job();
        job.loads = vec![heat_flux("Heater", &["X_MIN"], 5.0), convection("Air", &["X_MAX"], 10.0, 25.0), heat_generation("Gen", 1.0)];
        job.analysis = WireAnalysisType::ThermalStress { reference_temp_c: 22.0 };
        let text = serde_json::to_string(&job).expect("json");
        let back: WireJob = serde_json::from_str(&text).expect("parse");
        assert_eq!(back, job);
    }
}
