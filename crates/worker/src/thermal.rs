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
//!
//! # Transient thermal (Phase 4C)
//!
//! A transient thermal study solves one FieldCraft transient `HeatTransfer` step
//! (`"transient_thermal"`): the generalized trapezoidal (θ) method with fixed increments from a
//! uniform initial temperature (T. J. R. Hughes, *The Finite Element Method*, Dover 2000, §8.2),
//! so every body needs a conductivity, a density and a specific heat. Heat storage determines the
//! temperature level, so unlike a steady study no prescribed temperature or convection is needed:
//! an insulated part with heat generation warms up steadily.
//!
//! Results: a [`WireTransientThermalSummary`] with the temperature range at every solved time,
//! the steady-style [`WireThermalSummary`] of the final time (its heat balance accounts for the
//! heat being stored), and up to [`MAX_TRANSIENT_FRAMES`] surface frames labelled `t = … s`
//! (evenly thinned, always keeping `t = 0` and the end) with `temperature`; the last frame also
//! carries the heat flux. `mesh.vtu` holds the final temperature and heat flux.
//!
//! Oracle (Incropera & DeWitt, 6th ed., §5.2, lumped capacitance, `Bi = h (V/A) / k ≪ 0.1`): a
//! body cooling by convection follows `T(t) = T∞ + (T₀ − T∞) e^{−t/τ}`, `τ = ρ c V / (h A)`.

use std::time::Instant;

use fieldcraft_fem::heat::{Conduction, face_film, face_weights};
use fieldcraft_model::{Directional, Load, Procedure, Thermal, Transient};
use fieldcraft_solver::{HeatResult, solve_heat, solve_static};
use fx_sim_wire::{
    FIELD_HEAT_FLUX_MAG, FIELD_HEAT_FLUX_X, FIELD_HEAT_FLUX_Y, FIELD_HEAT_FLUX_Z, FIELD_TEMPERATURE, FieldLocation, NamedScalarField,
    PROTOCOL_VERSION, SurfaceFrame, WireAnalysisType, WireBodySummary, WireBoundaryHeatFlow, WireConstraint, WireErrorCode, WireJob, WireLoad,
    WireMaterial, WireResultSummary, WireStage, WireSurfaceField, WireThermalSummary, WireTimeTempPoint, WireTransientThermalSummary,
    default_reference_temp_c,
};

use crate::assembly::{Assembly, BodyLayout};
use crate::errors::WorkerError;
use crate::joint_check;
use crate::oracles::{self, Check, OracleResult, face_vertices, mean, node_field};
use crate::{
    Prepared, ProgressSink, SolveOutput, SurfaceMesh, THERMAL_STEP, THERMAL_STRESS_STEP, TRANSIENT_THERMAL_STEP, Timing, build_box_geometry_mm,
    check_rigid_body_restraint, count_body_summaries, diagnostics, label_index, rigid, scalar_field, solver_limits, static_results, steel,
    surface_tie_warnings, tied, validate_common, vec3_norm, volume_field, vtu, worker_info,
};

/// 0 °C in kelvin.
pub const CELSIUS_ZERO_K: f64 = 273.15;

/// Absolute zero in degrees Celsius.
pub const ABSOLUTE_ZERO_C: f64 = -CELSIUS_ZERO_K;

/// The advice when nothing fixes the temperature level of a connected part.
pub const THERMAL_LEVEL_HINT: &str = "Add a Temperature or Convection boundary condition so the steady temperature level is determined";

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
        WireAnalysisType::Thermal | WireAnalysisType::TransientThermal { .. } => default_reference_temp_c(),
        WireAnalysisType::ThermalStress { reference_temp_c } => *reference_temp_c,
        WireAnalysisType::Static
        | WireAnalysisType::Modal { .. }
        | WireAnalysisType::Buckle { .. }
        | WireAnalysisType::NonlinearStatic { .. }
        | WireAnalysisType::Harmonic { .. }
        | WireAnalysisType::TopologyOpt { .. }
        | WireAnalysisType::DropTest { .. }
        | WireAnalysisType::RandomVibration { .. }
        | WireAnalysisType::CfdFlow { .. } => return None,
    };
    // Only a transient study stores heat.
    let specific_heat = if analysis.is_transient_thermal() { m.specific_heat_j_kg_k } else { None };
    let expansion = if analysis.is_thermal_stress() { m.thermal_expansion_1_k.map(Directional::Isotropic) } else { None };
    Some(Thermal {
        conductivity: m.conductivity_w_m_k.map(Directional::Isotropic),
        specific_heat,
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
        format!("the steady temperature of {} is not determined: no prescribed temperature or convection acts on it", names.join("; "))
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

/// Most time increments one transient thermal study may take.
pub const MAX_TRANSIENT_STEPS: f64 = 1000.0;

/// Most surface frames a transient thermal result carries.
pub const MAX_TRANSIENT_FRAMES: usize = 32;

/// The time integration settings of a transient thermal study.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TransientSettings {
    pub end_time_s: f64,
    pub dt_s: f64,
    pub initial_temp_c: f64,
    pub theta: f64,
}

impl TransientSettings {
    /// FieldCraft's transient heat transfer step (temperatures in kelvin).
    pub fn transient(&self) -> Transient {
        Transient { end_time: self.end_time_s, increment: self.dt_s, theta: self.theta, initial_temperature: kelvin(self.initial_temp_c) }
    }

    pub fn procedure(&self) -> Procedure {
        Procedure::HeatTransfer { transient: Some(self.transient()) }
    }

    /// The number of increments FieldCraft takes (the last one may be shorter).
    pub fn increments(&self) -> usize {
        self.transient().increments()
    }

    /// The value checks of the settings.
    pub fn validate(&self) -> Result<(), WorkerError> {
        let owner = Some("analysis");
        if !(self.end_time_s.is_finite() && self.end_time_s > 0.0) {
            return Err(WorkerError::invalid_hint(
                owner,
                format!("the end time must be a positive number of seconds, got {}", self.end_time_s),
                "Enter how long the transient study runs, in seconds (above 0).",
            ));
        }
        if !(self.dt_s.is_finite() && self.dt_s > 0.0) {
            return Err(WorkerError::invalid_hint(
                owner,
                format!("the time step must be a positive number of seconds, got {}", self.dt_s),
                "Enter a time step in seconds (above 0).",
            ));
        }
        if self.dt_s > self.end_time_s {
            return Err(WorkerError::invalid_hint(
                owner,
                format!("the time step ({} s) is longer than the end time ({} s)", self.dt_s, self.end_time_s),
                "Use a time step no longer than the end time.",
            ));
        }
        let steps = self.end_time_s / self.dt_s;
        if steps > MAX_TRANSIENT_STEPS {
            return Err(WorkerError::invalid_hint(
                owner,
                format!("the study takes {steps:.0} time steps; at most {MAX_TRANSIENT_STEPS:.0} are allowed"),
                format!("Use a time step of at least {} s, or a shorter end time.", self.end_time_s / MAX_TRANSIENT_STEPS),
            ));
        }
        check_celsius("analysis", "the initial temperature", self.initial_temp_c)?;
        if !(self.theta.is_finite() && (0.5..=1.0).contains(&self.theta)) {
            return Err(WorkerError::invalid_hint(
                owner,
                format!("theta must lie between 0.5 and 1.0, got {}", self.theta),
                "Use 1.0 (backward Euler, the most robust) or 0.5 (Crank–Nicolson, the most accurate); values below 0.5 are not stable.",
            ));
        }
        Ok(())
    }
}

/// Every body's material stores heat: a positive, finite density and specific heat.
fn require_heat_capacity(asm: &Assembly<'_>) -> Result<(), WorkerError> {
    for body in &asm.bodies {
        let m = body.material;
        if !m.density_kg_m3.is_some_and(|d| d.is_finite() && d > 0.0) {
            return Err(WorkerError::invalid_hint(
                Some(&m.name),
                format!("a transient thermal study needs the material's density, but material '{}' has none", m.name),
                format!("Give material '{}' a positive density (kg/m³) for a transient thermal study.", m.name),
            ));
        }
        if !m.specific_heat_j_kg_k.is_some_and(|c| c.is_finite() && c > 0.0) {
            return Err(WorkerError::invalid_hint(
                Some(&m.name),
                format!("a transient thermal study needs the material's specific heat, but material '{}' has none", m.name),
                format!("Give material '{}' a positive specific heat (J/kg·K) for a transient thermal study.", m.name),
            ));
        }
    }
    Ok(())
}

/// Checks of a transient thermal job: the shared checks (elastic constants are not needed), the
/// time settings and a conductivity, density and specific heat on every body. Heat storage fixes
/// the temperature level, so no prescribed temperature or convection is needed, and there is no
/// rigid-body motion to hold.
pub fn validate_transient_thermal_job(job: &WireJob, asm: &Assembly<'_>, settings: &TransientSettings) -> Result<(), WorkerError> {
    validate_common(job, asm)?;
    settings.validate()?;
    require_conductivity(asm)?;
    require_heat_capacity(asm)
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

/// Physical numerical noise floor (W) below which net heat flow is indistinguishable from zero:
/// `k_max * L_char * max(|T_K|, 1.0) * 1e-11`, floored at [`MIN_HEAT_SCALE_W`].
///
/// FieldCraft solves heat conduction in kelvin, so floating-point cancellation in `K T - f` scales
/// with `k * L * T_K`. This keeps a uniform-temperature part from dividing noise by noise while
/// keeping genuine small heat loads (e.g. `1e-4 W`) well above the floor.
fn thermal_zero_flow_tol(qmesh: &fieldcraft_mesh::tet::QualityMesh, layout: &BodyLayout, min_temp_c: f64, max_temp_c: f64) -> f64 {
    let k_max = layout.materials.iter().filter_map(|m| m.conductivity_w_m_k).filter(|k| k.is_finite() && *k > 0.0).fold(0.0_f64, f64::max);
    let l_char = crate::mesh_bbox_diag(qmesh);
    let t_scale = kelvin(min_temp_c).abs().max(kelvin(max_temp_c).abs()).max(1.0);
    let scale = k_max * l_char * t_scale * 1e-11;
    if scale.is_finite() { scale.max(MIN_HEAT_SCALE_W) } else { MIN_HEAT_SCALE_W }
}

/// Append FieldCraft's heat solver warnings, suppressing its relative heat-balance warning when
/// the net heat flow is indistinguishable from zero (`heat_flow_negligible == true`).
fn push_heat_warnings(warnings: &mut Vec<String>, heat_warnings: &[String], negligible: bool) {
    warnings.extend(heat_warnings.iter().filter(|w| !(negligible && w.starts_with("heat supplied and removed differ by "))).cloned());
}

/// Discrete θ-weighted heat balance components over the final increment of a transient solve:
/// `C Ṫ + K T_θ = f + R_θ` with `T_θ = θ T_{n+1} + (1 − θ) T_n`.
struct ThetaBalance {
    /// θ-weighted nodal reactions (W) per 1-based prescribed node label.
    reactions: std::collections::BTreeMap<u32, f64>,
    /// θ-weighted load heat flows (W, positive into the body) keyed by FieldCraft load name.
    load_flows: std::collections::BTreeMap<String, f64>,
    /// Consistent stored heat rate `1ᵀ C Ṫ` (W).
    stored_w: f64,
}

/// The steady (or final transient) heat balance, per-boundary heat flows and temperature range of
/// a heat solve.
///
/// Nodal reactions are summed within each physical prescribed-temperature boundary (assigning any
/// node shared by intersecting boundaries deterministically and exactly once) before taking
/// positive and negative totals, so canceling nodal reactions within a boundary never inflate
/// `total_heat_in_w` or `total_heat_out_w`. When the net flow and absolute imbalance both sit
/// below the physical zero-flow noise floor, `heat_flow_negligible` is `true` and
/// `heat_balance_error_rel` is `0.0`.
#[allow(clippy::too_many_arguments)]
fn thermal_summary(
    job: &WireJob,
    model: &fieldcraft_model::Model,
    qmesh: &fieldcraft_mesh::tet::QualityMesh,
    layout: &BodyLayout,
    heat: &HeatResult,
    nodal: &NodalHeat,
    reference_temp_c: Option<f64>,
    stored_heat_w: Option<f64>,
    theta_override: Option<&ThetaBalance>,
) -> WireThermalSummary {
    let (min_temperature_c, max_temperature_c) = nodal.range(0..nodal.temperature_c.len()).unwrap_or((0.0, 0.0));
    let max_heat_flux_w_m2 = nodal.flux.iter().map(|q| vec3_norm(*q)).filter(|q| q.is_finite()).fold(0.0, f64::max);

    // Map solver node label -> index in `heat.reaction`.
    let label_to_idx = label_index(&heat.nodes);
    // Map FieldCraft load name (`LD_{idx}_...`) -> user-facing load name.
    let mut load_user_names: std::collections::BTreeMap<String, String> = std::collections::BTreeMap::new();
    for (idx, load) in crate::active_loads(job).into_iter().enumerate() {
        load_user_names.insert(crate::fc_load_name(idx, load.name()), load.name().to_string());
    }

    // Report physical rates at the final temperature. The conservation diagnostic
    // instead compares the integrator's weighted rates to storage over the last step.
    let flows_at = |theta_override: Option<&ThetaBalance>| {
        let mut boundary_heat_flows = Vec::new();
        let mut assigned_nodes: std::collections::BTreeSet<u32> = std::collections::BTreeSet::new();

        // 1. Prescribed-temperature boundaries in deterministic study order; intersection nodes are
        //    claimed once by the first boundary so reactions are never double-counted.
        for (idx, c) in crate::active_constraints(job).into_iter().enumerate() {
            if !matches!(c, WireConstraint::Temperature { .. }) {
                continue;
            }
            let set_name = format!("BC_SET_{idx}");
            let mut net_heat_w = 0.0;
            if let Some(set) = model.set(&set_name) {
                for &node_label in &set.nodes {
                    if assigned_nodes.insert(node_label) {
                        let r = match theta_override {
                            Some(tb) => tb.reactions.get(&node_label).copied().unwrap_or(0.0),
                            None => label_to_idx.get(&node_label).and_then(|&k| heat.reaction.get(k)).copied().unwrap_or(0.0),
                        };
                        if r.is_finite() {
                            net_heat_w += r;
                        }
                    }
                }
            }
            boundary_heat_flows.push(WireBoundaryHeatFlow { name: c.name().to_string(), net_heat_w });
        }

        // Conservation guard: account for any finite non-zero reaction on a node not claimed above.
        let mut unassigned_reaction = 0.0;
        let mut has_unassigned = false;
        match theta_override {
            Some(tb) => {
                for (&label, &r) in &tb.reactions {
                    if r.is_finite() && r != 0.0 && !assigned_nodes.contains(&label) {
                        unassigned_reaction += r;
                        has_unassigned = true;
                    }
                }
            }
            None => {
                for (&label, &r) in heat.nodes.iter().zip(&heat.reaction) {
                    if r.is_finite() && r != 0.0 && !assigned_nodes.contains(&label) {
                        unassigned_reaction += r;
                        has_unassigned = true;
                    }
                }
            }
        }
        if has_unassigned {
            boundary_heat_flows.push(WireBoundaryHeatFlow { name: "Other prescribed temperatures".into(), net_heat_w: unassigned_reaction });
        }

        // 2. Physical thermal loads (flux faces, convection faces, volumetric heat sources).
        for load in &heat.loads {
            let raw = theta_override.and_then(|tb| tb.load_flows.get(&load.name).copied()).unwrap_or(load.heat);
            let net_heat_w = if raw.is_finite() { raw } else { 0.0 };
            let name = load_user_names.get(&load.name).cloned().unwrap_or_else(|| load.name.clone());
            boundary_heat_flows.push(WireBoundaryHeatFlow { name, net_heat_w });
        }

        boundary_heat_flows
    };
    let totals = |flows: &[WireBoundaryHeatFlow]| {
        let incoming: f64 = flows.iter().map(|b| b.net_heat_w.max(0.0)).sum();
        let outgoing: f64 = flows.iter().map(|b| (-b.net_heat_w).max(0.0)).sum();
        (incoming, outgoing)
    };
    let boundary_heat_flows = flows_at(None);
    let (total_heat_in_w, total_heat_out_w) = totals(&boundary_heat_flows);
    let (step_in, step_out) = theta_override.map_or((total_heat_in_w, total_heat_out_w), |tb| totals(&flows_at(Some(tb))));
    let zero_flow_tol = thermal_zero_flow_tol(qmesh, layout, min_temperature_c, max_temperature_c);
    let stored = stored_heat_w.unwrap_or(0.0);
    let abs_err = (step_in - step_out - stored).abs();
    let ref_flow = step_in.max(step_out).max(stored.abs());
    let heat_flow_negligible = ref_flow <= zero_flow_tol && abs_err <= zero_flow_tol;
    let heat_balance_error_rel = if heat_flow_negligible { 0.0 } else { abs_err / ref_flow.max(MIN_HEAT_SCALE_W) };

    WireThermalSummary {
        min_temperature_c,
        max_temperature_c,
        max_heat_flux_w_m2,
        total_heat_in_w,
        total_heat_out_w,
        heat_balance_error_rel,
        reference_temp_c,
        body_reference_temps_c: Vec::new(),
        heat_balance_abs_w: Some(abs_err),
        heat_flow_negligible,
        boundary_heat_flows,
    }
}

/// The stress-free temperature each body of a thermal stress study uses (°C), in body order: its
/// material's own reference when set, otherwise the study's `reference_temp_c` (as
/// [`fieldcraft_thermal`] gives FieldCraft), with a warning for each material that overrides a
/// different study value.
fn body_reference_temps(materials: &[WireMaterial], reference_temp_c: f64, warnings: &mut Vec<String>) -> Vec<f64> {
    let mut warned = std::collections::BTreeSet::new();
    materials
        .iter()
        .map(|m| match m.reference_temp_c {
            Some(own) => {
                if own != reference_temp_c && warned.insert(m.name.clone()) {
                    warnings.push(format!(
                        "Material '{}' sets its own stress-free temperature of {own} °C, which replaces the study's {reference_temp_c} °C for the parts made of it",
                        m.name
                    ));
                }
                own
            }
            None => reference_temp_c,
        })
        .collect()
}

/// The five thermal node fields of the surface vertices, in wire order.
fn thermal_fields(surface: &SurfaceMesh, nodal: &NodalHeat) -> Vec<NamedScalarField> {
    let temperature: Vec<f32> = surface.mesh_node.iter().map(|&n| nodal.temperature_c.get(n as usize).copied().unwrap_or(f64::NAN) as f32).collect();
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

/// The heat-flux magnitude per mesh node (W/m²).
fn flux_magnitude(nodal: &NodalHeat) -> Vec<f64> {
    nodal.flux.iter().map(|q| vec3_norm(*q)).collect()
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
    fieldcraft_parallel::with_threads(threads, || solve_heat(model, Some(THERMAL_STEP), &limits)).map_err(WorkerError::ThermalSolver)
}

/// Solve a prepared steady thermal study.
pub fn solve_thermal_job(job: &WireJob, prepared: Prepared, progress: ProgressSink<'_>) -> Result<SolveOutput, WorkerError> {
    let Prepared { qmesh, model, mut warnings, mesh_elapsed_ms, cad_volume_error_rel, layout, tie_names, .. } = prepared;
    progress(WireStage::Solving, "Solving heat conduction", 0.55);
    let solve_start = Instant::now();
    let heat = heat_solve(job, &model)?;
    let solve_elapsed_ms = solve_start.elapsed().as_millis() as u64;

    progress(WireStage::RecoveringStress, "Recovering heat flux", 0.85);
    let nodal = NodalHeat::new(qmesh.points.len(), &heat);
    let thermal = thermal_summary(job, &model, &qmesh, &layout, &heat, &nodal, None, None, None);
    push_heat_warnings(&mut warnings, &heat.warnings, thermal.heat_flow_negligible);
    surface_tie_warnings(&mut warnings, &tie_names);
    let surface = SurfaceMesh::new(&qmesh);
    let frame = SurfaceFrame {
        label: "Thermal".into(),
        displacements_m: vec![[0.0; 3]; surface.mesh_node.len()],
        max_displacement_m: 0.0,
        fields: thermal_fields(&surface, &nodal),
        value: None,
        sample_index: None,
    };
    let surface_field = surface.into_field(&layout.faces, vec![frame]);
    let volume_vtu = if job.export_volume_vtu {
        Some(vtu::thermal_volume_vtu(&qmesh, &nodal.temperature_c, &nodal.flux, None, &layout.cell_body_ids())?)
    } else {
        None
    };
    let mut body_summaries = count_body_summaries(&layout);
    add_body_temperatures(&mut body_summaries, &layout, &nodal);

    let mut summary = WireResultSummary {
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
        notes: Vec::new(),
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
    let volume_field = volume_field::or_warn(
        volume_field::build(&qmesh, &[], &[(FIELD_TEMPERATURE, &nodal.temperature_c), (FIELD_HEAT_FLUX_MAG, &flux_magnitude(&nodal))]),
        &mut summary.warnings,
    );
    Ok(SolveOutput { summary, surface_field, volume_vtu: volume_vtu.map(String::into_bytes), volume_field })
}

/// Solve a prepared thermal stress study: the steady heat step, then the coupled stress step.
pub fn solve_thermal_stress_job(
    job: &WireJob,
    prepared: Prepared,
    reference_temp_c: f64,
    progress: ProgressSink<'_>,
) -> Result<SolveOutput, WorkerError> {
    let Prepared { qmesh, model, mut warnings, mesh_elapsed_ms, cad_volume_error_rel, layout, tie_names, tie_mortar_weights, dual_ties, .. } =
        prepared;
    progress(WireStage::Solving, "Solving heat conduction", 0.45);
    let solve_start = Instant::now();
    let heat = heat_solve(job, &model)?;
    progress(WireStage::Solving, "Solving thermal stresses", 0.65);
    let (limits, threads) = solver_limits(job);
    let res = fieldcraft_parallel::with_threads(threads, || solve_static(&model, Some(THERMAL_STRESS_STEP), &limits))?;
    let solve_elapsed_ms = solve_start.elapsed().as_millis() as u64;

    progress(WireStage::RecoveringStress, "Recovering stresses and heat flux", 0.85);
    let nodal = NodalHeat::new(qmesh.points.len(), &heat);
    let mut thermal = thermal_summary(job, &model, &qmesh, &layout, &heat, &nodal, Some(reference_temp_c), None, None);
    push_heat_warnings(&mut warnings, &heat.warnings, thermal.heat_flow_negligible);
    let timing = Timing { mesh_elapsed_ms, solve_elapsed_ms, cad_volume_error_rel };
    let mut results = static_results(job, &qmesh, &layout, &res, warnings, &tie_names, timing);
    let summary = &mut results.summary;
    let surface_field = &mut results.surface_field;

    // Thermal loads are self-equilibrating, so use the gross-scale force and moment equilibrium
    // diagnostics with at least `MIN_FORCE_SCALE_N` for free-expansion noise.
    crate::apply_equilibrium_diagnostics(summary, &model, THERMAL_STRESS_STEP, &qmesh, &layout, &res, MIN_FORCE_SCALE_N);
    let dual = joint_check::DualTies { ties: &dual_ties, names: &tie_names, weights: &tie_mortar_weights };
    let (solved, part) = (joint_check::Solved::step(&model, THERMAL_STRESS_STEP, &qmesh, &res), joint_check::Part::of(&res, &|_| 1.0));
    summary.warnings.extend(fieldcraft_parallel::with_threads(threads, || joint_check::warnings(&dual, &solved, &part, &limits))?);
    summary.dof_count = summary.dof_count.max(heat.stats.dofs);
    thermal.body_reference_temps_c = body_reference_temps(&layout.materials, reference_temp_c, &mut summary.warnings);
    summary.thermal = Some(thermal);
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
    results.finish(job, &qmesh, &res, volume_vtu, &[(FIELD_TEMPERATURE, &nodal.temperature_c), (FIELD_HEAT_FLUX_MAG, &flux_magnitude(&nodal))])
}

// ---------------------------------------------------------------- transient thermal (Phase 4C)

/// The temperatures (°C) of frame `frame` per mesh node (`NaN` where conduction did not reach).
fn frame_celsius(nodes: usize, heat: &HeatResult, index: &std::collections::BTreeMap<u32, usize>, frame: usize) -> Vec<f64> {
    let t = heat.frames.get(frame).map(Vec::as_slice).unwrap_or_default();
    (0..nodes)
        .map(|i| u32::try_from(i + 1).ok().and_then(|label| index.get(&label)).and_then(|&k| t.get(k)).map_or(f64::NAN, |&tk| celsius(tk)))
        .collect()
}

/// `(min, max)` of the finite values, or `None`.
fn finite_min_max(values: &[f64]) -> Option<(f64, f64)> {
    values.iter().copied().filter(|t| t.is_finite()).fold(None, |acc, t| Some(acc.map_or((t, t), |(lo, hi): (f64, f64)| (lo.min(t), hi.max(t)))))
}

/// The rate of heat being stored at the end of a transient solve, `Σ ρ c ∫ Ṫ dV` (W), assembled
/// with the consistent element capacity matrix (exact for both linear and curved quadratic tets)
/// with `Ṫ` the change over the last frame interval (`None` when it cannot be measured).
fn stored_heat_rate(qmesh: &fieldcraft_mesh::tet::QualityMesh, layout: &BodyLayout, previous: &[f64], last: &[f64], dt: f64) -> Option<f64> {
    if !(dt.is_finite() && dt > 0.0) {
        return None;
    }
    let mut total = 0.0;
    for (e, conn) in qmesh.elements.iter().enumerate() {
        let m = layout.material_of_element(e)?;
        let rho_c = m.density_kg_m3? * m.specific_heat_j_kg_k?;
        let xyz: Vec<[f64; 3]> = conn.iter().map(|&n| qmesh.points.get(n as usize).copied()).collect::<Option<_>>()?;
        let rates: Vec<f64> = conn
            .iter()
            .map(|&n| {
                let (t1, t0) = (last.get(n as usize)?, previous.get(n as usize)?);
                let r = (t1 - t0) / dt;
                r.is_finite().then_some(r)
            })
            .collect::<Option<_>>()?;
        let cap = Conduction::new(qmesh.kind, &xyz).ok()?.capacity(rho_c).ok()?;
        let cr = cap.mul_vec(&rates);
        total += cr.iter().sum::<f64>();
    }
    total.is_finite().then_some(total)
}

/// Compute the exact discrete θ-weighted energy balance over the final increment `[t_{n}, t_{n+1}]`
/// of a generalized-trapezoidal transient solve (`θ < 1`, e.g. Crank–Nicolson `θ = 0.5`):
/// `C Ṫ + K T_θ = f + R_θ` with `T_θ = θ T_{n+1} + (1 − θ) T_n`.
///
/// FieldCraft's `HeatResult::reaction` evaluates `K T_{n+1} + C Ṫ − f` at the end temperature
/// `T_{n+1}`, which differs from the solved θ-step balance by `(1 − θ) K (T_{n+1} − T_n)`.
/// Evaluating both prescribed-temperature reactions and convection heat flows at `T_θ` (and
/// transferring eliminated secondary tie-node residuals to their main nodes via the exact mortar
/// weights) restores exact discrete energy conservation over the final increment.
#[allow(clippy::too_many_arguments)]
fn transient_theta_balance(
    job: &WireJob,
    model: &fieldcraft_model::Model,
    qmesh: &fieldcraft_mesh::tet::QualityMesh,
    layout: &BodyLayout,
    tie_mortar_weights: &std::collections::BTreeMap<u32, Vec<(u32, f64)>>,
    previous_c: &[f64],
    last_c: &[f64],
    dt: f64,
    theta: f64,
) -> Option<ThetaBalance> {
    if !(dt.is_finite() && dt > 0.0 && theta.is_finite() && (0.5..=1.0).contains(&theta)) {
        return None;
    }
    let n = qmesh.points.len();
    if previous_c.len() != n || last_c.len() != n {
        return None;
    }
    let mut t_theta = Vec::with_capacity(n);
    let mut rate = Vec::with_capacity(n);
    for (&t0_c, &t1_c) in previous_c.iter().zip(last_c) {
        let (t0_k, t1_k) = (kelvin(t0_c), kelvin(t1_c));
        let tt = theta * t1_k + (1.0 - theta) * t0_k;
        let dr = (t1_k - t0_k) / dt;
        if !(tt.is_finite() && dr.is_finite()) {
            return None;
        }
        t_theta.push(tt);
        rate.push(dr);
    }

    let mut residual = vec![0.0_f64; n];
    let mut stored_w = 0.0_f64;
    for (e, conn) in qmesh.elements.iter().enumerate() {
        let m = layout.material_of_element(e)?;
        let k = m.conductivity_w_m_k.filter(|v| v.is_finite() && *v > 0.0)?;
        let rho_c = m.density_kg_m3? * m.specific_heat_j_kg_k?;
        let xyz: Vec<[f64; 3]> = conn.iter().map(|&ni| qmesh.points.get(ni as usize).copied()).collect::<Option<_>>()?;
        let t_el: Vec<f64> = conn.iter().map(|&ni| t_theta.get(ni as usize).copied()).collect::<Option<_>>()?;
        let r_el: Vec<f64> = conn.iter().map(|&ni| rate.get(ni as usize).copied()).collect::<Option<_>>()?;
        let cond = Conduction::new(qmesh.kind, &xyz).ok()?;
        let kt = cond.conductivity([k, k, k]).ok()?.mul_vec(&t_el);
        let cr = cond.capacity(rho_c).ok()?.mul_vec(&r_el);
        for (&ni, (&kti, &cri)) in conn.iter().zip(kt.iter().zip(&cr)) {
            if let Some(slot) = residual.get_mut(ni as usize) {
                *slot += kti + cri;
            }
            stored_w += cri;
        }
    }

    let resolved = model.resolve().ok()?;
    let step = model.step(TRANSIENT_THERMAL_STEP)?;
    let mut load_flows = std::collections::BTreeMap::new();
    for load_name in &step.loads {
        let Some(load) = model.load(load_name) else {
            continue;
        };
        match load {
            Load::SurfaceFlux { set, flux } => {
                let mut q_load = 0.0;
                for fc in resolved.sets.get(set).map(|s| s.faces.as_slice()).unwrap_or_default() {
                    let labels = model.face_nodes(*fc)?;
                    let xyz: Vec<[f64; 3]> =
                        labels.iter().map(|&lbl| (lbl as usize).checked_sub(1).and_then(|i| qmesh.points.get(i)).copied()).collect::<Option<_>>()?;
                    let w = face_weights(&xyz).ok()?;
                    for (&lbl, &wi) in labels.iter().zip(&w) {
                        let f_i = wi * flux;
                        if let Some(slot) = (lbl as usize).checked_sub(1).and_then(|i| residual.get_mut(i)) {
                            *slot -= f_i;
                        }
                        q_load += f_i;
                    }
                }
                load_flows.insert(load_name.clone(), q_load);
            }
            Load::Convection { set, film, sink } => {
                let mut q_load = 0.0;
                for fc in resolved.sets.get(set).map(|s| s.faces.as_slice()).unwrap_or_default() {
                    let labels = model.face_nodes(*fc)?;
                    let xyz: Vec<[f64; 3]> =
                        labels.iter().map(|&lbl| (lbl as usize).checked_sub(1).and_then(|i| qmesh.points.get(i)).copied()).collect::<Option<_>>()?;
                    let t_face: Vec<f64> =
                        labels.iter().map(|&lbl| (lbl as usize).checked_sub(1).and_then(|i| t_theta.get(i)).copied()).collect::<Option<_>>()?;
                    let w = face_weights(&xyz).ok()?;
                    let fm = face_film(&xyz, *film).ok()?.mul_vec(&t_face);
                    for ((&lbl, &wi), &fmi) in labels.iter().zip(&w).zip(&fm) {
                        let f_i = wi * film * sink;
                        if let Some(slot) = (lbl as usize).checked_sub(1).and_then(|i| residual.get_mut(i)) {
                            *slot += fmi - f_i;
                        }
                        let ti = (lbl as usize).checked_sub(1).and_then(|i| t_theta.get(i)).copied().unwrap_or(*sink);
                        q_load += film * wi * (sink - ti);
                    }
                }
                load_flows.insert(load_name.clone(), q_load);
            }
            Load::HeatSource { set, power } => {
                let mut q_load = 0.0;
                for &el_label in resolved.sets.get(set).map(|s| s.elements.as_slice()).unwrap_or_default() {
                    let conn = qmesh.elements.get((el_label as usize).checked_sub(1)?)?;
                    let xyz: Vec<[f64; 3]> = conn.iter().map(|&ni| qmesh.points.get(ni as usize).copied()).collect::<Option<_>>()?;
                    let src = Conduction::new(qmesh.kind, &xyz).ok()?.source(*power).ok()?;
                    for (&ni, &si) in conn.iter().zip(&src) {
                        if let Some(slot) = residual.get_mut(ni as usize) {
                            *slot -= si;
                        }
                        q_load += si;
                    }
                }
                load_flows.insert(load_name.clone(), q_load);
            }
            _ => {}
        }
    }

    let mut prescribed_nodes = std::collections::BTreeSet::new();
    for (idx, c) in crate::active_constraints(job).into_iter().enumerate() {
        if !matches!(c, WireConstraint::Temperature { .. }) {
            continue;
        }
        if let Some(set) = model.set(&format!("BC_SET_{idx}")) {
            prescribed_nodes.extend(set.nodes.iter().copied());
        }
    }

    // Apply `T_pᵀ` across bonded ties: transfer eliminated free secondary nodes' residuals to
    // their main nodes using the exact mortar weights.
    for (&s_label, terms) in tie_mortar_weights {
        if prescribed_nodes.contains(&s_label) {
            continue;
        }
        let Some(si) = (s_label as usize).checked_sub(1) else {
            continue;
        };
        let rs = residual.get(si).copied().unwrap_or(0.0);
        if let Some(slot) = residual.get_mut(si) {
            *slot = 0.0;
        }
        for &(m_label, w) in terms {
            if let Some(slot) = (m_label as usize).checked_sub(1).and_then(|mi| residual.get_mut(mi)) {
                *slot += w * rs;
            }
        }
    }

    let mut reactions = std::collections::BTreeMap::new();
    for &label in &prescribed_nodes {
        let r = (label as usize).checked_sub(1).and_then(|i| residual.get(i)).copied().unwrap_or(0.0);
        if !r.is_finite() {
            return None;
        }
        reactions.insert(label, r);
    }
    stored_w.is_finite().then_some(ThetaBalance { reactions, load_flows, stored_w })
}

/// The surface frame of saved time `sample` (at `time_s`, labelled with `decimals` decimals): zero
/// displacements and `temperature`, plus the heat flux when `flux` is given (the last frame).
fn transient_frame(
    surface: &SurfaceMesh,
    sample: usize,
    time_s: f64,
    decimals: usize,
    temperature_c: &[f64],
    flux: Option<&[[f64; 3]]>,
) -> SurfaceFrame {
    let temperature: Vec<f32> = surface.mesh_node.iter().map(|&n| temperature_c.get(n as usize).copied().unwrap_or(f64::NAN) as f32).collect();
    let mut fields = vec![scalar_field(FIELD_TEMPERATURE, "C", FieldLocation::Node, temperature)];
    if let Some(flux) = flux {
        let q: Vec<[f64; 3]> = surface.mesh_node.iter().map(|&n| flux.get(n as usize).copied().unwrap_or_default()).collect();
        let comp = |c: usize| q.iter().map(|v| v[c] as f32).collect::<Vec<f32>>();
        fields.push(scalar_field(FIELD_HEAT_FLUX_MAG, "W/m^2", FieldLocation::Node, q.iter().map(|v| vec3_norm(*v) as f32).collect()));
        fields.push(scalar_field(FIELD_HEAT_FLUX_X, "W/m^2", FieldLocation::Node, comp(0)));
        fields.push(scalar_field(FIELD_HEAT_FLUX_Y, "W/m^2", FieldLocation::Node, comp(1)));
        fields.push(scalar_field(FIELD_HEAT_FLUX_Z, "W/m^2", FieldLocation::Node, comp(2)));
    }
    SurfaceFrame {
        label: transient_label(time_s, decimals),
        displacements_m: vec![[0.0; 3]; surface.mesh_node.len()],
        max_displacement_m: 0.0,
        fields,
        value: Some(time_s).filter(|t| t.is_finite()),
        sample_index: u32::try_from(sample).ok(),
    }
}

/// Fewest decimals of a transient time label ([`label_decimals`] raises it as a series needs).
pub const TIME_LABEL_DECIMALS: usize = 2;

/// `t = 12.00 s`: the label of a frame at `time_s`, printed with `decimals` decimals.
pub fn transient_label(time_s: f64, decimals: usize) -> String {
    format!("t = {time_s:.decimals$} s")
}

/// Solve a prepared transient thermal study.
pub fn solve_transient_thermal_job(
    job: &WireJob,
    prepared: Prepared,
    settings: &TransientSettings,
    progress: ProgressSink<'_>,
) -> Result<SolveOutput, WorkerError> {
    let Prepared { qmesh, model, mut warnings, mesh_elapsed_ms, cad_volume_error_rel, layout, tie_names, tie_mortar_weights, .. } = prepared;
    progress(WireStage::Solving, "Solving transient heat conduction", 0.55);
    let solve_start = Instant::now();
    let (limits, threads) = solver_limits(job);
    let heat = crate::progress::Relay::new(WireStage::Solving, "Solving transient heat conduction", 0.55, 0.84)
        .run(progress, || crate::progress::with_threads(threads, || solve_heat(&model, Some(TRANSIENT_THERMAL_STEP), &limits)))?
        .map_err(WorkerError::ThermalSolver)?;
    let solve_elapsed_ms = solve_start.elapsed().as_millis() as u64;
    if heat.frames.is_empty() || heat.frames.len() != heat.times.len() {
        return Err(WorkerError::Internal(format!("the transient heat solve returned {} frames for {} times", heat.frames.len(), heat.times.len())));
    }

    progress(WireStage::RecoveringStress, "Recovering temperatures and heat flux", 0.85);
    let n = qmesh.points.len();
    let index = label_index(&heat.nodes);
    let frames_c: Vec<Vec<f64>> = (0..heat.frames.len()).map(|k| frame_celsius(n, &heat, &index, k)).collect();
    let history: Vec<WireTimeTempPoint> = heat
        .times
        .iter()
        .zip(&frames_c)
        .map(|(&time_s, t)| {
            let (lo, hi) = finite_min_max(t).unwrap_or((f64::NAN, f64::NAN));
            WireTimeTempPoint { time_s, min_temperature_c: lo, max_temperature_c: hi }
        })
        .collect();

    // FieldCraft divides the end time into equal increments, so the step taken may be shorter
    // than the one asked for.
    let step_count = settings.increments();
    let actual_dt_s = settings.end_time_s / step_count.max(1) as f64;

    // The final time: temperature, flux and the heat balance with the heat being stored.
    // For θ < 1 (e.g. Crank–Nicolson θ = 0.5), account for the discrete θ-weighted step balance
    // `C Ṫ + K T_θ = f + R_θ` when the last two saved frames span one solver increment.
    let nodal = NodalHeat::new(n, &heat);
    let last = frames_c.len().saturating_sub(1);
    let (theta_balance, stored) =
        match (frames_c.get(last.saturating_sub(1)), frames_c.get(last), heat.times.get(last.saturating_sub(1)), heat.times.get(last)) {
            (Some(prev), Some(end), Some(&t0), Some(&t1)) if last > 0 => {
                let dt = t1 - t0;
                let tb = if settings.theta < 1.0 - 1e-12 && (dt - actual_dt_s).abs() <= 1e-6 * actual_dt_s.max(1e-12) {
                    transient_theta_balance(job, &model, &qmesh, &layout, &tie_mortar_weights, prev, end, dt, settings.theta)
                } else {
                    None
                };
                let stored = tb.as_ref().map(|b| b.stored_w).or_else(|| stored_heat_rate(&qmesh, &layout, prev, end, dt));
                (tb, stored)
            }
            _ => (None, None),
        };
    let thermal = thermal_summary(job, &model, &qmesh, &layout, &heat, &nodal, None, stored, theta_balance.as_ref());
    push_heat_warnings(&mut warnings, &heat.warnings, thermal.heat_flow_negligible);
    surface_tie_warnings(&mut warnings, &tie_names);
    let (min_c, max_c) = (thermal.min_temperature_c, thermal.max_temperature_c);
    // The all-time range over every saved time (the initial state included), kept apart from the
    // final range above: a part cooling from 100 °C peaks at 100 °C, not at its final maximum.
    let overall_min_temperature_c = history.iter().map(|p| p.min_temperature_c).filter(|t| t.is_finite()).reduce(f64::min);
    let overall_max_temperature_c = history.iter().map(|p| p.max_temperature_c).filter(|t| t.is_finite()).reduce(f64::max);
    if (actual_dt_s - settings.dt_s).abs() > 1e-9 * settings.dt_s {
        warnings.push(format!(
            "The time step was evened to {actual_dt_s} s ({step_count} equal steps to the end time of {} s); the study asked for {} s",
            settings.end_time_s, settings.dt_s
        ));
    }

    let surface = SurfaceMesh::new(&qmesh);
    let picks = crate::nonlinear::thin_indices(frames_c.len(), MAX_TRANSIENT_FRAMES);
    let times: Vec<f64> = picks.iter().filter_map(|&k| heat.times.get(k).copied()).collect();
    let decimals = crate::nonlinear::label_decimals(&times, TIME_LABEL_DECIMALS);
    let mut frames = Vec::with_capacity(picks.len());
    for k in picks {
        let (Some(t), Some(&time_s)) = (frames_c.get(k), heat.times.get(k)) else { continue };
        let flux = (k == last).then_some(nodal.flux.as_slice());
        // Saved time `k` is history point `k`.
        frames.push(transient_frame(&surface, k, time_s, decimals, t, flux));
    }
    let surface_field = surface.into_field(&layout.faces, frames);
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
        node_count: n,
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
        notes: Vec::new(),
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
        transient_thermal: Some(WireTransientThermalSummary {
            end_time_s: settings.end_time_s,
            dt_s: settings.dt_s,
            initial_temp_c: settings.initial_temp_c,
            step_count,
            min_temperature_c: min_c,
            max_temperature_c: max_c,
            history,
            actual_dt_s: Some(actual_dt_s),
            overall_min_temperature_c,
            overall_max_temperature_c,
        }),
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
    Ok(SolveOutput { summary, surface_field, volume_vtu: volume_vtu.map(String::into_bytes), volume_field: None })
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
    WireMaterial { name: "Steel".into(), conductivity_w_m_k: Some(STEEL_K), thermal_expansion_1_k: Some(STEEL_ALPHA), ..steel() }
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
        specific_heat_j_kg_k: None,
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
    WireLoad::HeatFlux { name: name.into(), face_names: faces.iter().map(|f| (*f).to_string()).collect(), face_refs: Vec::new(), flux_w_m2 }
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
    let mut job = oracles::job(id, build_box_geometry_mm(SLAB_L_M * 1e3, 10.0, 10.0), oracles::mesh(THERMAL_MESH_M), constraints, loads);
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
            WireConstraint::Temperature { name: "Hot".into(), face_names: Vec::new(), face_refs: vec![tied::face(0, "X_MIN")], temperature_c: 100.0 },
            WireConstraint::Temperature { name: "Cold".into(), face_names: Vec::new(), face_refs: vec![tied::face(1, "X_MAX")], temperature_c: 20.0 },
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

// ---------------------------------------------------------------- transient oracles (Gate 11)

/// Copper's specific heat (J/kg·K) of the transient oracles.
pub const COPPER_CP: f64 = 385.0;
/// Copper's density (kg/m³) of the transient oracles.
pub const COPPER_RHO: f64 = 8960.0;
/// Edge (m) of the transient oracle cube (`10 × 10 × 10 mm`).
pub const CUBE_L_M: f64 = 0.01;
/// Film coefficient (W/m²·K) and ambient (°C) of the cooling cube.
pub const CUBE_FILM: f64 = 50.0;
pub const CUBE_AMBIENT_C: f64 = 20.0;
/// Initial temperature (°C) of the cooling cube.
pub const CUBE_T0_C: f64 = 100.0;
/// End time and time step (s) of the cooling cube (Crank–Nicolson).
pub const CUBE_END_S: f64 = 120.0;
pub const CUBE_DT_S: f64 = 2.0;
/// Mesh size (m) of the cube.
const CUBE_MESH_M: f64 = 0.0025;

/// Copper that stores heat (`c_p = 385 J/kg·K`).
pub fn transient_copper() -> WireMaterial {
    WireMaterial { specific_heat_j_kg_k: Some(COPPER_CP), ..thermal_copper() }
}

/// The `10 mm` copper cube as a transient thermal study.
pub fn cube_job(id: &str, settings: TransientSettings, loads: Vec<WireLoad>) -> WireJob {
    let l = CUBE_L_M * 1e3;
    let mut job = oracles::job(id, build_box_geometry_mm(l, l, l), oracles::mesh(CUBE_MESH_M), Vec::new(), loads);
    job.material = transient_copper();
    job.analysis = WireAnalysisType::TransientThermal {
        end_time_s: settings.end_time_s,
        dt_s: settings.dt_s,
        initial_temp_c: settings.initial_temp_c,
        theta: settings.theta,
    };
    job
}

/// The cube at `100 °C` cooling by convection (`h = 50`, `20 °C`) on all six faces for `120 s`,
/// Crank–Nicolson with `Δt = 2 s`.
pub fn cooling_cube_job() -> WireJob {
    cube_job(
        "oracle-transient-cooling-cube",
        TransientSettings { end_time_s: CUBE_END_S, dt_s: CUBE_DT_S, initial_temp_c: CUBE_T0_C, theta: 0.5 },
        vec![convection("Air", &["X_MIN", "X_MAX", "Y_MIN", "Y_MAX", "Z_MIN", "Z_MAX"], CUBE_FILM, CUBE_AMBIENT_C)],
    )
}

/// Lumped time constant `τ = ρ c V / (h A)` (s) of the cooling cube.
pub fn cube_time_constant_s() -> f64 {
    let volume = CUBE_L_M.powi(3);
    let area = 6.0 * CUBE_L_M * CUBE_L_M;
    COPPER_RHO * COPPER_CP * volume / (CUBE_FILM * area)
}

/// Lumped-capacitance temperature `T∞ + (T₀ − T∞) e^{−t/τ}` (°C) of the cooling cube at `t`.
pub fn cube_lumped_c(t: f64) -> f64 {
    CUBE_AMBIENT_C + (CUBE_T0_C - CUBE_AMBIENT_C) * (-t / cube_time_constant_s()).exp()
}

fn transient_of(out: &SolveOutput) -> OracleResult<&WireTransientThermalSummary> {
    out.summary.transient_thermal.as_ref().ok_or_else(|| "a transient solve returned no transient summary".into())
}

/// Frame `k`'s `temperature` range of a surface field.
fn frame_temperature(surface: &WireSurfaceField, k: usize) -> OracleResult<(f64, f64)> {
    let f = surface.field(k, FIELD_TEMPERATURE).ok_or_else(|| format!("frame {k} has no temperature"))?;
    Ok((f64::from(f.min_val), f64::from(f.max_val)))
}

/// Lumped-capacitance cooling (`Bi = h L / (6 k) ≈ 2e-4`): the end temperature against
/// `T∞ + (T₀ − T∞) e^{−t/τ}`, `τ = 114.99 s`, the history at mid-time, and the first and last
/// surface frames.
pub fn cooling_cube_oracle() -> OracleResult<Vec<Check>> {
    let out = solve(&cooling_cube_job())?;
    let tr = transient_of(&out)?;
    let t_end = cube_lumped_c(CUBE_END_S);
    let mid = tr.history.iter().find(|p| (p.time_s - 60.0).abs() < 1e-9).ok_or("no history point at t = 60 s")?;
    let frames = &out.surface_field.frames;
    let last = frames.len().saturating_sub(1);
    let (first_lo, first_hi) = frame_temperature(&out.surface_field, 0)?;
    let (last_lo, last_hi) = frame_temperature(&out.surface_field, last)?;
    let steps = (CUBE_END_S / CUBE_DT_S) as u32;
    let labels_ok =
        frames.first().is_some_and(|f| f.label == transient_label(0.0, TIME_LABEL_DECIMALS) && f.value == Some(0.0) && f.sample_index == Some(0))
            && frames.last().is_some_and(|f| {
                f.label == transient_label(CUBE_END_S, TIME_LABEL_DECIMALS) && f.value == Some(CUBE_END_S) && f.sample_index == Some(steps)
            });
    let heat = thermal_of(&out)?;
    // At the end the cube loses h A (T − T∞) and stores the same.
    let loss = CUBE_FILM * 6.0 * CUBE_L_M * CUBE_L_M * (t_end - CUBE_AMBIENT_C);
    Ok(vec![
        Check::new("cooling cube T(120 s) max (°C) vs lumped", tr.max_temperature_c, t_end, 5e-3),
        Check::new("cooling cube T(120 s) min (°C) vs lumped", tr.min_temperature_c, t_end, 5e-3),
        Check::new("cooling cube T(60 s) (°C) vs lumped", mid.max_temperature_c, cube_lumped_c(60.0), 5e-3),
        Check::new("cooling cube time steps", tr.step_count as f64, CUBE_END_S / CUBE_DT_S, 0.0),
        Check::new("cooling cube history points (t = 0 and every step)", tr.history.len() as f64, CUBE_END_S / CUBE_DT_S + 1.0, 0.0),
        Check::new("cooling cube heat out at 120 s (W) vs h A (T − T∞)", heat.total_heat_out_w, loss, 5e-3),
        Check::at_most("cooling cube heat balance error (with storage)", heat.heat_balance_error_rel, 0.02),
        Check::new("FXSF frames (61 times thinned to 32)", frames.len() as f64, MAX_TRANSIENT_FRAMES as f64, 0.0),
        Check::new("FXSF frame 0 min temperature (°C)", first_lo, CUBE_T0_C, 1e-6),
        Check::new("FXSF frame 0 max temperature (°C)", first_hi, CUBE_T0_C, 1e-6),
        Check::new("FXSF last frame min temperature (°C) vs lumped", last_lo, t_end, 5e-3),
        Check::new("FXSF last frame max temperature (°C) vs lumped", last_hi, t_end, 5e-3),
        Check::new("FXSF first/last labels, times and samples t = 0.00 s / t = 120.00 s", f64::from(u8::from(labels_ok)), 1.0, 0.0),
        // Cooling only: the hottest moment is the start and the coldest the end.
        Check::new("cooling cube all-time max (°C) = T₀", tr.overall_max_temperature_c.unwrap_or(f64::NAN), CUBE_T0_C, 1e-9),
        Check::new("cooling cube all-time min (°C) = final min", tr.overall_min_temperature_c.unwrap_or(f64::NAN), tr.min_temperature_c, 1e-12),
        Check::new("cooling cube actual time step (s)", tr.actual_dt_s.unwrap_or(f64::NAN), CUBE_DT_S, 1e-12),
    ])
}

/// Heat generation in the insulated cube (no convection, no prescribed temperature).
pub fn insulated_generation_job() -> WireJob {
    cube_job(
        "oracle-transient-insulated-generation",
        TransientSettings { end_time_s: 60.0, dt_s: 5.0, initial_temp_c: 20.0, theta: 1.0 },
        vec![heat_generation("Joule heating", 1e6)],
    )
}

/// Insulated generation heats uniformly: `T(t) = T₀ + q‴ t / (ρ c)` (no sink is needed).
pub fn insulated_generation_oracle() -> OracleResult<Vec<Check>> {
    let out = solve(&insulated_generation_job())?;
    let tr = transient_of(&out)?;
    let expected = 20.0 + 1e6 * 60.0 / (COPPER_RHO * COPPER_CP);
    let heat = thermal_of(&out)?;
    Ok(vec![
        Check::new("insulated generation T(60 s) max (°C) vs T₀ + q‴t/(ρc)", tr.max_temperature_c, expected, 1e-3),
        Check::new("insulated generation T(60 s) min (°C) vs T₀ + q‴t/(ρc)", tr.min_temperature_c, expected, 1e-3),
        Check::at_most("insulated generation heat balance error (with storage)", heat.heat_balance_error_rel, 1e-3),
    ])
}

/// A transient study whose material has no specific heat (or density) is refused.
pub fn transient_refusal_oracle() -> OracleResult<Vec<Check>> {
    let code = |job: &WireJob| -> OracleResult<WireErrorCode> {
        match solve(job) {
            Ok(_) => Err(format!("{} solved although it is invalid", job.job_id).into()),
            Err(e) => Ok(e.downcast::<WorkerError>().map_err(|e| format!("not a worker error: {e}"))?.to_wire().code),
        }
    };
    let mut job = cooling_cube_job();
    job.material.specific_heat_j_kg_k = None;
    let no_cp = code(&job)? == WireErrorCode::InvalidInput;
    let mut job = cooling_cube_job();
    job.material.density_kg_m3 = None;
    let no_rho = code(&job)? == WireErrorCode::InvalidInput;
    Ok(vec![
        Check::new("transient study without specific heat refused (invalid input)", f64::from(u8::from(no_cp)), 1.0, 0.0),
        Check::new("transient study without density refused (invalid input)", f64::from(u8::from(no_rho)), 1.0, 0.0),
    ])
}

/// The transient thermal oracles `fea-worker self-test` runs (Gate 11).
pub fn all_transient_oracles() -> Vec<(&'static str, oracles::Oracle)> {
    vec![
        ("Lumped-capacitance cooling cube, Crank–Nicolson (τ = ρcV/hA)", cooling_cube_oracle),
        ("Insulated cube with generation heats uniformly (no sink needed)", insulated_generation_oracle),
        ("Transient study without specific heat or density refused", transient_refusal_oracle),
    ]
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
        assert!(doc.contains("<PointData Vectors=\"HeatFlux_Vector_W_m2\" Scalars=\"Temperature_C\">"));
        let points = vtu_array(&doc, "Points").len() / 3;
        let t = vtu_array(&doc, "Temperature_C");
        assert_eq!(t.len(), points);
        assert_eq!(vtu_array(&doc, "HeatFlux_W_m2").len(), points);
        assert_eq!(vtu_array(&doc, "HeatFlux_Vector_W_m2").len(), 3 * points);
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
        for name in ["Displacement", "von_mises_avg_pa", "Temperature_C", "HeatFlux_W_m2", "HeatFlux_Vector_W_m2", "von_mises_elem_max_pa"] {
            assert!(doc.contains(&format!("Name=\"{name}\"")), "{name}");
        }
        let vm = vtu_array(&doc, "von_mises_avg_pa");
        let peak = vm.iter().copied().fold(0.0, f64::max);
        assert!((peak - 240e6).abs() < 240e3, "{peak}");
        assert!(!doc.contains("body_id"));
    }

    #[test]
    fn cooling_cube_follows_the_lumped_exponential() {
        assert!((cube_time_constant_s() - 114.986_666).abs() < 1e-3, "{}", cube_time_constant_s());
        assert!((cube_lumped_c(120.0) - 48.174_78).abs() < 1e-4, "{}", cube_lumped_c(120.0));
        assert_checks(&cooling_cube_oracle().expect("cooling cube"));
    }

    #[test]
    fn insulated_generation_heats_without_a_sink() {
        assert_checks(&insulated_generation_oracle().expect("insulated generation"));
    }

    #[test]
    fn transient_frames_thin_and_carry_flux_last() {
        let out = solve(&cooling_cube_job()).expect("solves");
        let frames = &out.surface_field.frames;
        assert_eq!(frames.len(), MAX_TRANSIENT_FRAMES);
        let last = frames.len() - 1;
        for (k, frame) in frames.iter().enumerate() {
            assert!(frame.displacements_m.iter().all(|u| *u == [0.0; 3]));
            assert_eq!(frame.max_displacement_m, 0.0);
            let names: Vec<&str> = frame.fields.iter().map(|f| f.name.as_str()).collect();
            if k == last {
                assert_eq!(names, [FIELD_TEMPERATURE, FIELD_HEAT_FLUX_MAG, FIELD_HEAT_FLUX_X, FIELD_HEAT_FLUX_Y, FIELD_HEAT_FLUX_Z]);
            } else {
                assert_eq!(names, [FIELD_TEMPERATURE]);
            }
        }
        // The frame times increase from 0 to the end and cooling never reverses.
        let maxima: Vec<f32> = frames.iter().map(|f| f.fields[0].max_val).collect();
        assert!(maxima.windows(2).all(|w| w[1] < w[0]), "{maxima:?}");
        let s = &out.summary;
        let tr = s.transient_thermal.as_ref().expect("transient summary");
        assert!(tr.history.len() >= 60);
        assert_eq!(tr.history.first().map(|p| p.time_s), Some(0.0));
        assert_eq!(tr.history.last().map(|p| p.time_s), Some(CUBE_END_S));
        assert!(tr.history.windows(2).all(|w| w[1].time_s > w[0].time_s));
        assert_eq!((tr.end_time_s, tr.dt_s, tr.initial_temp_c), (CUBE_END_S, CUBE_DT_S, CUBE_T0_C));
        let thermal = s.thermal.as_ref().expect("final thermal summary");
        assert_eq!(thermal.max_temperature_c, tr.max_temperature_c);
        assert!(thermal.max_heat_flux_w_m2 > 0.0);
        assert!(s.body_summaries.is_empty());
        assert!(s.harmonic.is_none() && s.nonlinear.is_none());
        let bytes = out.surface_field.to_bytes().expect("encode");
        assert_eq!(WireSurfaceField::from_bytes(&bytes).expect("FXSF"), out.surface_field);
    }

    /// Audit F1: the replay's cooling bar asked for 35 s steps over 120 s; FieldCraft takes four
    /// equal 30 s steps. The final range (end time) stays apart from the all-time range: the
    /// part cools from a uniform 100 °C, so its all-time maximum is 100 °C, above the final one,
    /// and its all-time minimum is the final minimum.
    #[test]
    fn transient_reports_all_time_extrema_and_the_step_taken() {
        let settings = TransientSettings { end_time_s: 120.0, dt_s: 35.0, initial_temp_c: 100.0, theta: 1.0 };
        let job = cube_job("transient-cool-35", settings, vec![convection("Air", &["X_MIN", "X_MAX"], 100.0, 20.0)]);
        let out = solve(&job).expect("solves");
        let tr = out.summary.transient_thermal.as_ref().expect("transient summary");
        assert_eq!((tr.dt_s, tr.step_count, tr.actual_dt_s), (35.0, 4, Some(30.0)));
        let times: Vec<f64> = tr.history.iter().map(|p| p.time_s).collect();
        assert_eq!(times, [0.0, 30.0, 60.0, 90.0, 120.0]);
        assert!(out.summary.warnings.iter().any(|w| w.contains("evened to 30 s") && w.contains("asked for 35 s")), "{:?}", out.summary.warnings);
        let overall_max = tr.overall_max_temperature_c.expect("all-time max");
        assert!((overall_max - 100.0).abs() < 1e-9, "{overall_max}");
        assert!(tr.max_temperature_c < overall_max - 1.0, "final {} vs all-time {overall_max}", tr.max_temperature_c);
        assert_eq!(tr.overall_min_temperature_c, Some(tr.min_temperature_c));
        let last = tr.history.last().expect("end point");
        assert_eq!((tr.min_temperature_c, tr.max_temperature_c), (last.min_temperature_c, last.max_temperature_c));
        // The frames carry those times and their history points.
        let frames = &out.surface_field.frames;
        let ids: Vec<(Option<f64>, Option<u32>)> = frames.iter().map(|f| (f.value, f.sample_index)).collect();
        assert_eq!(ids, [(Some(0.0), Some(0)), (Some(30.0), Some(1)), (Some(60.0), Some(2)), (Some(90.0), Some(3)), (Some(120.0), Some(4))]);
        // A step that divides the end time evenly is not reported.
        let even = TransientSettings { end_time_s: 120.0, dt_s: 30.0, ..settings };
        let out = solve(&cube_job("transient-cool-30", even, vec![convection("Air", &["X_MIN"], 100.0, 20.0)])).expect("solves");
        assert!(!out.summary.warnings.iter().any(|w| w.contains("evened")), "{:?}", out.summary.warnings);
        assert_eq!(out.summary.transient_thermal.as_ref().and_then(|t| t.actual_dt_s), Some(30.0));
    }

    /// Audit D1: frames at 0, 0.0005 and 0.001 s all printed `t = 0.00 s`; the labels now carry
    /// the decimals that keep them apart and each frame its exact time and history index.
    #[test]
    fn short_transient_frames_keep_their_times() {
        let settings = TransientSettings { end_time_s: 0.001, dt_s: 0.0005, initial_temp_c: 100.0, theta: 1.0 };
        let out = solve(&cube_job("transient-fast", settings, vec![heat_generation("Joule heating", 1e6)])).expect("solves");
        let frames = &out.surface_field.frames;
        let labels: Vec<&str> = frames.iter().map(|f| f.label.as_str()).collect();
        assert_eq!(labels, ["t = 0.0000 s", "t = 0.0005 s", "t = 0.0010 s"]);
        let tr = out.summary.transient_thermal.as_ref().expect("transient summary");
        for (k, (f, p)) in frames.iter().zip(&tr.history).enumerate() {
            assert_eq!((f.value, f.sample_index), (Some(p.time_s), Some(k as u32)));
        }
        // Heating from 100 °C: the all-time minimum is the start, the maximum the end.
        assert!((tr.overall_min_temperature_c.expect("all-time min") - 100.0).abs() < 1e-9);
        assert_eq!(tr.overall_max_temperature_c, Some(tr.max_temperature_c));
        let back = WireSurfaceField::from_bytes(&out.surface_field.to_bytes().expect("encode")).expect("decode");
        assert_eq!(back, out.surface_field);
    }

    /// Audit H1: a material's own stress-free temperature replaces the study's for its body, and
    /// the summary says which value each body used. The held bar at a uniform 120 °C with the
    /// material at 20 °C and the study at 35 °C carries `E α (120 − 20) = 240 MPa`, not the
    /// `E α (120 − 35) = 204 MPa` the study value alone would give.
    #[test]
    fn the_effective_stress_free_temperature_is_reported_per_body() {
        let mut job = constrained_bar_job();
        job.analysis = WireAnalysisType::ThermalStress { reference_temp_c: 35.0 };
        job.material.reference_temp_c = Some(20.0);
        let out = solve(&job).expect("solves");
        let t = out.summary.thermal.as_ref().expect("thermal");
        assert_eq!((t.reference_temp_c, t.body_reference_temps_c.as_slice()), (Some(35.0), [20.0].as_slice()));
        let sigma = job.material.young_pa * STEEL_ALPHA * 100.0;
        assert!((out.summary.max_von_mises_pa / sigma - 1.0).abs() < 1e-3, "{} vs {sigma}", out.summary.max_von_mises_pa);
        assert!(
            out.summary.warnings.iter().any(|w| w.contains("Material 'Steel'") && w.contains("20 °C") && w.contains("35 °C")),
            "{:?}",
            out.summary.warnings
        );
        // Matching references: the study value for the body and no warning.
        let out = solve(&constrained_bar_job()).expect("solves");
        let t = out.summary.thermal.as_ref().expect("thermal");
        assert_eq!((t.reference_temp_c, t.body_reference_temps_c.as_slice()), (Some(20.0), [20.0].as_slice()));
        assert!(!out.summary.warnings.iter().any(|w| w.contains("stress-free")), "{:?}", out.summary.warnings);
        // Per body, in body order; one warning per overriding material.
        let own = WireMaterial { reference_temp_c: Some(-10.0), ..thermal_steel() };
        let same = WireMaterial { reference_temp_c: Some(35.0), ..thermal_copper() };
        let mut warnings = Vec::new();
        let temps = body_reference_temps(&[own.clone(), thermal_copper(), own, same], 35.0, &mut warnings);
        assert_eq!(temps, [-10.0, 35.0, -10.0, 35.0]);
        assert_eq!(warnings.len(), 1, "{warnings:?}");
        // Steady and transient thermal studies carry no stress-free temperature.
        let steady = solve(&slab_job_100_20()).expect("solves");
        assert!(steady.summary.thermal.as_ref().is_some_and(|t| t.body_reference_temps_c.is_empty()));
    }

    #[test]
    fn transient_inputs_are_checked() {
        assert_checks(&transient_refusal_oracle().expect("refusals"));
        for (material_edit, what) in [
            (Box::new(|m: &mut WireMaterial| m.specific_heat_j_kg_k = None) as Box<dyn Fn(&mut WireMaterial)>, "specific heat"),
            (Box::new(|m: &mut WireMaterial| m.specific_heat_j_kg_k = Some(-1.0)), "specific heat"),
            (Box::new(|m: &mut WireMaterial| m.density_kg_m3 = None), "density"),
            (Box::new(|m: &mut WireMaterial| m.conductivity_w_m_k = None), "thermal conductivity"),
        ] {
            let mut job = cooling_cube_job();
            material_edit(&mut job.material);
            let err = wire_error(&job);
            assert_eq!(err.code, WireErrorCode::InvalidInput, "{what}");
            assert!(err.hint.unwrap_or_default().contains(what), "{what}");
        }
        for (end, dt, t0, theta) in [
            (0.0, 1.0, 20.0, 1.0),
            (-10.0, 1.0, 20.0, 1.0),
            (f64::NAN, 1.0, 20.0, 1.0),
            (10.0, 0.0, 20.0, 1.0),
            (10.0, 20.0, 20.0, 1.0),
            (1001.0, 1.0, 20.0, 1.0),
            (10.0, 1.0, -300.0, 1.0),
            (10.0, 1.0, 20.0, 0.4),
            (10.0, 1.0, 20.0, 1.1),
            (10.0, 1.0, 20.0, f64::NAN),
        ] {
            let mut job = cooling_cube_job();
            job.analysis = WireAnalysisType::TransientThermal { end_time_s: end, dt_s: dt, initial_temp_c: t0, theta };
            let err = wire_error(&job);
            assert_eq!(err.code, WireErrorCode::InvalidInput, "{end} {dt} {t0} {theta}");
            assert_eq!(err.owner.as_deref(), Some("analysis"));
        }
        // Exactly 1000 steps is allowed.
        let s = TransientSettings { end_time_s: 1000.0, dt_s: 1.0, initial_temp_c: 20.0, theta: 1.0 };
        assert!(s.validate().is_ok());
        assert_eq!(s.increments(), 1000);
    }

    #[test]
    fn fieldcraft_thermal_carries_the_specific_heat_only_when_transient() {
        let m = transient_copper();
        let steady = fieldcraft_thermal(&WireAnalysisType::Thermal, &m).expect("steady");
        assert_eq!(steady.specific_heat, None);
        let tr = WireAnalysisType::TransientThermal { end_time_s: 1.0, dt_s: 0.1, initial_temp_c: 20.0, theta: 1.0 };
        let transient = fieldcraft_thermal(&tr, &m).expect("transient");
        assert_eq!(transient.specific_heat, Some(COPPER_CP));
        assert_eq!(transient.expansion, None);
        let settings = TransientSettings { end_time_s: 120.0, dt_s: 2.0, initial_temp_c: 100.0, theta: 0.5 };
        let t = settings.transient();
        assert_eq!((t.end_time, t.increment, t.theta), (120.0, 2.0, 0.5));
        assert!((t.initial_temperature - 373.15).abs() < 1e-12);
    }

    #[test]
    fn tied_transient_assembly_reports_each_body_and_the_vtu() {
        let mut job = tied_conduction_job();
        for body in &mut job.bodies {
            body.material.specific_heat_j_kg_k = Some(450.0);
            if body.material.density_kg_m3.is_none() {
                body.material.density_kg_m3 = Some(7850.0);
            }
        }
        job.analysis = WireAnalysisType::TransientThermal { end_time_s: 20.0, dt_s: 1.0, initial_temp_c: 20.0, theta: 1.0 };
        job.export_volume_vtu = true;
        let (summary, doc) = run_folder(&job, "transient");
        let tr = summary.transient_thermal.as_ref().expect("transient");
        assert_eq!(tr.step_count, 20);
        assert!(summary.thermal.is_some());
        assert_eq!(summary.body_summaries.len(), 2);
        let steel = summary.body_summaries.iter().find(|b| b.id == "Steel").expect("steel");
        // The steel end is held at 100 °C; heat has not yet crossed to the copper's held 20 °C end.
        assert!((steel.max_temperature_c.unwrap_or(f64::NAN) - 100.0).abs() < 1e-6);
        assert!(doc.contains("<PointData Vectors=\"HeatFlux_Vector_W_m2\" Scalars=\"Temperature_C\">"));
        let t = vtu_array(&doc, "Temperature_C");
        assert!(t.iter().all(|t| (19.999..=100.001).contains(t)), "{:?}", t.iter().copied().fold(f64::NAN, f64::max));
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

    /// Two side-by-side 50×10×10 mm steel blocks tied along y = 10 mm with customizable mesh sizes.
    fn side_by_side_tied_thermal_job(id: &str, mesh0_m: f64, mesh1_m: f64, constraints: Vec<WireConstraint>, loads: Vec<WireLoad>) -> WireJob {
        let mut job = tied::assembly_job(
            id,
            vec![
                tied::box_body("Steel0", [50.0, 10.0, 10.0], [0.0, 0.0, 0.0], thermal_steel(), Some(mesh0_m)),
                tied::box_body("Steel1", [50.0, 10.0, 10.0], [0.0, 10.0, 0.0], thermal_steel(), Some(mesh1_m)),
            ],
            vec![tied::tie("Bond", tied::face(1, "Y_MIN"), tied::face(0, "Y_MAX"))],
            0.005,
            constraints,
            loads,
        );
        job.material = thermal_steel();
        job.analysis = WireAnalysisType::Thermal;
        job
    }

    /// B10: exact reproduction of `physics/05-thermal-nodal-reaction-heat-inflation`: two 100 mm²
    /// ends remove 10,000 W/m² each (2.000 W total). Canceling positive/negative nodal reactions
    /// inside `Hot` must cancel within the boundary so both heat in and heat out report 2.000 W,
    /// not the inflated 2.3085 W raw nodal sum.
    #[test]
    fn b10_two_end_cooling_reports_exact_2w_not_inflated_nodal_reactions() {
        let job = side_by_side_tied_thermal_job(
            "b10-two-end-cooling",
            0.004,
            0.005,
            vec![WireConstraint::Temperature {
                name: "Hot".into(),
                face_names: Vec::new(),
                face_refs: vec![tied::face(0, "X_MIN")],
                temperature_c: 100.0,
            }],
            vec![WireLoad::HeatFlux {
                name: "Cool".into(),
                face_names: Vec::new(),
                face_refs: vec![tied::face(0, "X_MAX"), tied::face(1, "X_MAX")],
                flux_w_m2: -10_000.0,
            }],
        );
        let out = solve(&job).expect("b10 solves");
        let t = out.summary.thermal.as_ref().expect("thermal summary");
        assert!((t.total_heat_in_w - 2.0).abs() < 1e-4, "total_heat_in_w = {} (expected 2.0 W)", t.total_heat_in_w);
        assert!((t.total_heat_out_w - 2.0).abs() < 1e-4, "total_heat_out_w = {} (expected 2.0 W)", t.total_heat_out_w);
        assert!(!t.heat_flow_negligible);
        assert!(t.heat_balance_error_rel < 1e-9, "balance error {}", t.heat_balance_error_rel);
        assert!(t.heat_balance_abs_w.is_some_and(|w| w < 1e-9), "{:?}", t.heat_balance_abs_w);
        let hot = t.boundary_heat_flows.iter().find(|b| b.name == "Hot").expect("Hot boundary flow");
        let cool = t.boundary_heat_flows.iter().find(|b| b.name == "Cool").expect("Cool boundary flow");
        assert!((hot.net_heat_w - 2.0).abs() < 1e-4, "Hot = {}", hot.net_heat_w);
        assert!((cool.net_heat_w + 2.0).abs() < 1e-4, "Cool = {}", cool.net_heat_w);
    }

    /// B10: intersecting prescribed-temperature boundaries (sharing an edge at the same
    /// temperature) assign every shared node deterministically and count it exactly once, so
    /// total heat in and out balance with zero double counting.
    #[test]
    fn b10_intersecting_temperature_boundaries_are_counted_once() {
        let job = slab_job(
            "b10-intersecting-bcs",
            WireAnalysisType::Thermal,
            vec![temperature("HotEnd", &["X_MIN"], 100.0), temperature("HotSide", &["Y_MIN"], 100.0)],
            vec![heat_flux("CoolEnd", &["X_MAX"], -10_000.0)],
        );
        let out = solve(&job).expect("solves");
        let t = out.summary.thermal.as_ref().expect("thermal");
        // CoolEnd removes 10,000 W/m² × 1e-4 m² = 1.000 W; HotEnd + HotSide must supply exactly 1.000 W.
        assert!((t.total_heat_in_w - 1.0).abs() < 1e-4, "in={} (expected 1.0 W)", t.total_heat_in_w);
        assert!((t.total_heat_out_w - 1.0).abs() < 1e-4, "out={} (expected 1.0 W)", t.total_heat_out_w);
        assert!(t.heat_balance_error_rel < 1e-9, "balance {}", t.heat_balance_error_rel);
        assert_eq!(t.boundary_heat_flows.len(), 3);
        let net_sum: f64 = t.boundary_heat_flows.iter().map(|b| b.net_heat_w).sum();
        assert!(net_sum.abs() < 1e-8, "net sum across all boundaries must cancel: {net_sum}");
    }

    /// B13: uniform 35 °C bar (`baseline/heat-check/uniform`) must mark heat flow negligible,
    /// report `heat_balance_error_rel == 0.0`, keep the small absolute residual, and emit no
    /// spurious heat-balance warning; 1 W gradient control and genuine small heat loads stay
    /// non-negligible.
    #[test]
    fn b13_uniform_zero_flow_vs_gradient_and_small_heat_loads() {
        let uniform = slab_job(
            "b13-uniform-35c",
            WireAnalysisType::Thermal,
            vec![temperature("End-", &["X_MIN"], 35.0), temperature("End+", &["X_MAX"], 35.0)],
            Vec::new(),
        );
        let out = solve(&uniform).expect("uniform solves");
        let t = out.summary.thermal.as_ref().expect("thermal");
        assert!(t.heat_flow_negligible, "uniform bar must have negligible heat flow: {t:?}");
        assert_eq!(t.heat_balance_error_rel, 0.0);
        assert!(t.heat_balance_abs_w.is_some_and(|w| w.is_finite() && w < 1e-9), "{:?}", t.heat_balance_abs_w);
        assert!(
            !out.summary.warnings.iter().any(|w| w.contains("heat supplied and removed")),
            "uniform bar must not emit heat-balance warning: {:?}",
            out.summary.warnings
        );

        // 1 W gradient control: 35 °C to 15 °C across 100×10×10 mm steel bar => Q = 50 * 1e-4 * 20 / 0.1 = 1.0 W.
        let gradient = slab_job(
            "b13-gradient-1w",
            WireAnalysisType::Thermal,
            vec![temperature("End-", &["X_MIN"], 35.0), temperature("End+", &["X_MAX"], 15.0)],
            Vec::new(),
        );
        let out = solve(&gradient).expect("gradient solves");
        let t = out.summary.thermal.as_ref().expect("thermal");
        assert!(!t.heat_flow_negligible);
        assert!((t.total_heat_in_w - 1.0).abs() < 1e-4, "in={}", t.total_heat_in_w);
        assert!((t.total_heat_out_w - 1.0).abs() < 1e-4, "out={}", t.total_heat_out_w);
        assert!(t.heat_balance_error_rel < 1e-9, "err={}", t.heat_balance_error_rel);

        // Genuine small heat loads (1e-3 W and 1e-4 W) must remain non-negligible.
        for (flux_w_m2, expected_w) in [(10.0, 1e-3), (1.0, 1e-4)] {
            let small = slab_job(
                "b13-small-load",
                WireAnalysisType::Thermal,
                vec![temperature("Base", &["X_MIN"], 20.0)],
                vec![heat_flux("SmallHeater", &["X_MAX"], flux_w_m2)],
            );
            let out = solve(&small).expect("small load solves");
            let t = out.summary.thermal.as_ref().expect("thermal");
            assert!(!t.heat_flow_negligible, "small load {expected_w} W must not be masked as negligible");
            assert!((t.total_heat_in_w - expected_w).abs() / expected_w < 1e-4, "in={} vs {expected_w}", t.total_heat_in_w);
            assert!((t.total_heat_out_w - expected_w).abs() / expected_w < 1e-4, "out={} vs {expected_w}", t.total_heat_out_w);
            assert!(t.heat_balance_error_rel < 1e-6, "err={}", t.heat_balance_error_rel);
        }
    }

    /// B12: two side-by-side tied steel blocks with compatible 100 °C and 20 °C end temperatures
    /// solve cleanly on both matching (5 mm / 5 mm) and non-matching (4 mm / 5 mm, exact repro of
    /// `physics/04-tied-thermal-kelvin-bc-refusal`) meshes with exact 16 W conduction, while
    /// genuinely conflicting tied temperatures are rejected with a thermal-specific message.
    #[test]
    fn b12_compatible_tied_thermal_bcs_solve_to_16w_and_conflicts_fail_thermally() {
        let end_bcs = || {
            vec![
                WireConstraint::Temperature {
                    name: "Hot".into(),
                    face_names: Vec::new(),
                    face_refs: vec![tied::face(0, "X_MIN"), tied::face(1, "X_MIN")],
                    temperature_c: 100.0,
                },
                WireConstraint::Temperature {
                    name: "Cold".into(),
                    face_names: Vec::new(),
                    face_refs: vec![tied::face(0, "X_MAX"), tied::face(1, "X_MAX")],
                    temperature_c: 20.0,
                },
            ]
        };

        for (tag, h0, h1) in [("matching", 0.005, 0.005), ("non-matching", 0.004, 0.005)] {
            let job = side_by_side_tied_thermal_job(&format!("b12-{tag}"), h0, h1, end_bcs(), Vec::new());
            let out = solve(&job).unwrap_or_else(|e| panic!("{tag} tied thermal job failed: {e}"));
            let t = out.summary.thermal.as_ref().expect("thermal");
            assert!((t.min_temperature_c - 20.0).abs() < 0.05, "{tag}: min={}", t.min_temperature_c);
            assert!((t.max_temperature_c - 100.0).abs() < 0.05, "{tag}: max={}", t.max_temperature_c);
            // Exact conduction: k * A_total * ΔT / L = 50 * (2 * 1e-4) * 80 / 0.05 = 16.0 W.
            assert!((t.total_heat_in_w - 16.0).abs() < 5e-3, "{tag}: in={}", t.total_heat_in_w);
            assert!((t.total_heat_out_w - 16.0).abs() < 5e-3, "{tag}: out={}", t.total_heat_out_w);
            assert!(t.heat_balance_error_rel < 1e-9, "{tag}: err={}", t.heat_balance_error_rel);
            assert!(!t.heat_flow_negligible);
        }

        // Also verify ThermalStress with non-matching tied blocks and compatible end temperatures.
        let mut ts_constraints = end_bcs();
        ts_constraints.push(tied::fixed_refs("Clamp", vec![tied::face(0, "X_MIN"), tied::face(1, "X_MIN")]));
        let mut ts_job = side_by_side_tied_thermal_job("b12-thermal-stress", 0.004, 0.005, ts_constraints, Vec::new());
        ts_job.analysis = WireAnalysisType::ThermalStress { reference_temp_c: 20.0 };
        let ts_out = solve(&ts_job).expect("b12 thermal stress solves");
        let ts_t = ts_out.summary.thermal.as_ref().expect("thermal stress thermal summary");
        assert!((ts_t.total_heat_in_w - 16.0).abs() < 5e-3, "ts in={}", ts_t.total_heat_in_w);
        assert!(ts_out.summary.equilibrium_error_rel < 1e-6, "ts eq={}", ts_out.summary.equilibrium_error_rel);
        assert!(ts_out.summary.moment_equilibrium_error_rel.is_some_and(|e| e < 1e-6), "{:?}", ts_out.summary.moment_equilibrium_error_rel);

        // Genuinely conflicting temperatures across the bonded interface: 100 °C on Body 0 X_MIN
        // directly tied to 20 °C on Body 1 X_MIN.
        let conflict = side_by_side_tied_thermal_job(
            "b12-conflict",
            0.004,
            0.005,
            vec![
                WireConstraint::Temperature {
                    name: "Hot0".into(),
                    face_names: Vec::new(),
                    face_refs: vec![tied::face(0, "X_MIN")],
                    temperature_c: 100.0,
                },
                WireConstraint::Temperature {
                    name: "Cold1".into(),
                    face_names: Vec::new(),
                    face_refs: vec![tied::face(1, "X_MIN")],
                    temperature_c: 20.0,
                },
                WireConstraint::Temperature {
                    name: "ColdEnd".into(),
                    face_names: Vec::new(),
                    face_refs: vec![tied::face(0, "X_MAX"), tied::face(1, "X_MAX")],
                    temperature_c: 20.0,
                },
            ],
            Vec::new(),
        );
        let err = wire_error(&conflict);
        assert_eq!(err.code, WireErrorCode::InvalidInput, "{err:?}");
        let combined = format!("{} {}", err.message, err.hint.as_deref().unwrap_or_default()).to_ascii_lowercase();
        assert!(combined.contains("temperature") && combined.contains("tie"), "expected thermal tie error: {err:?}");
        for forbidden in ["displacement", "force", "remote load"] {
            assert!(!combined.contains(forbidden), "thermal error must not mention `{forbidden}`: {err:?}");
        }
    }

    /// B3: conflicting prescribed temperatures on a shared node or tied face (`06c`, `06d`, `06e`)
    /// must be refused before any tie deduplication in both tie directions and constraint orders,
    /// while matching duplicate temperatures continue to solve cleanly.
    #[test]
    fn b3_conflicting_temperatures_rejected_before_dedup_in_all_orders() {
        let make = |reverse_tie: bool, constraints: Vec<WireConstraint>| {
            let bond = if reverse_tie {
                tied::tie("Bond", tied::face(0, "Y_MAX"), tied::face(1, "Y_MIN"))
            } else {
                tied::tie("Bond", tied::face(1, "Y_MIN"), tied::face(0, "Y_MAX"))
            };
            let mut job = tied::assembly_job(
                "b3-conflict",
                vec![
                    tied::box_body("Body1", [50.0, 10.0, 10.0], [0.0, 0.0, 0.0], thermal_steel(), Some(0.004)),
                    tied::box_body("Body2", [50.0, 10.0, 10.0], [0.0, 10.0, 0.0], thermal_steel(), Some(0.005)),
                ],
                vec![bond],
                0.005,
                constraints,
                Vec::new(),
            );
            job.material = thermal_steel();
            job.analysis = WireAnalysisType::Thermal;
            job
        };

        let hot_both = WireConstraint::Temperature {
            name: "Hot".into(),
            face_names: Vec::new(),
            face_refs: vec![tied::face(0, "Y_MAX"), tied::face(1, "Y_MIN")],
            temperature_c: 100.0,
        };
        let conflict20 = WireConstraint::Temperature {
            name: "Conflict20".into(),
            face_names: Vec::new(),
            face_refs: vec![tied::face(0, "Y_MAX")],
            temperature_c: 20.0,
        };
        let sink0 =
            WireConstraint::Temperature { name: "Sink".into(), face_names: Vec::new(), face_refs: vec![tied::face(1, "Y_MAX")], temperature_c: 0.0 };

        // 06d (forward tie), 06e (reversed tie), and reversed constraint order: all refused.
        for (rev, order) in [
            (false, vec![hot_both.clone(), conflict20.clone(), sink0.clone()]),
            (true, vec![hot_both.clone(), conflict20.clone(), sink0.clone()]),
            (false, vec![conflict20.clone(), hot_both.clone(), sink0.clone()]),
            (true, vec![conflict20.clone(), hot_both.clone(), sink0.clone()]),
        ] {
            let err = wire_error(&make(rev, order));
            assert_eq!(err.code, WireErrorCode::InvalidInput, "rev={rev}: {err:?}");
            assert!(err.message.contains("conflicting prescribed temperatures"), "rev={rev}: {err:?}");
        }

        // 06c: conflicting BC on an adjacent face (`Z_MAX`) sharing an edge with the secondary
        // tied face (`Y_MAX`) must NOT be silently erased by tie deduplication.
        let edge_conflict = WireConstraint::Temperature {
            name: "ColdEdgeConflict".into(),
            face_names: Vec::new(),
            face_refs: vec![tied::face(0, "Z_MAX")],
            temperature_c: 20.0,
        };
        for rev in [false, true] {
            let err = wire_error(&make(rev, vec![hot_both.clone(), edge_conflict.clone()]));
            assert_eq!(err.code, WireErrorCode::InvalidInput, "06c rev={rev}: {err:?}");
            assert!(err.message.contains("conflicting prescribed temperatures"), "06c rev={rev}: {err:?}");
        }

        // Matching-temperature duplicate control solves cleanly to exact 250 W (50 * 5e-4 * 100 / 0.01).
        let matching = WireConstraint::Temperature {
            name: "HotDup".into(),
            face_names: Vec::new(),
            face_refs: vec![tied::face(0, "Y_MAX")],
            temperature_c: 100.0,
        };
        let out = solve(&make(false, vec![hot_both, matching, sink0])).expect("matching duplicate temp solves");
        let t = out.summary.thermal.as_ref().expect("thermal");
        assert!((t.total_heat_in_w - 250.0).abs() < 1e-2, "in={}", t.total_heat_in_w);
        assert!(t.heat_balance_error_rel < 1e-9, "err={}", t.heat_balance_error_rel);
    }

    /// B6: overhanging thermal ties (`07a`, `07b`, `07c`, `08a`) prefer the orientation that
    /// preserves linear conduction (`19.20 W`, no temperature overshoot) regardless of user tie
    /// order and element order (`tet4` or `tet10`), while mutual partial overhangs are refused.
    #[test]
    fn b6_overhang_thermal_tie_preserves_linear_conduction_and_refuses_mutual() {
        let make_overhang = |reverse_tie: bool, h0: f64, h1: f64, quadratic: bool| {
            let mut b0 = tied::box_body("Body1", [50.0, 10.0, 14.0], [0.0, 0.0, 0.0], thermal_steel(), Some(h0));
            let mut b1 = tied::box_body("Body2", [50.0, 10.0, 10.0], [0.0, 10.0, 0.0], thermal_steel(), Some(h1));
            if let Some(m) = b0.mesh.as_mut() {
                m.quadratic = quadratic;
            }
            if let Some(m) = b1.mesh.as_mut() {
                m.quadratic = quadratic;
            }
            let bond = if reverse_tie {
                tied::tie("Bond", tied::face(0, "Y_MAX"), tied::face(1, "Y_MIN"))
            } else {
                tied::tie("Bond", tied::face(1, "Y_MIN"), tied::face(0, "Y_MAX"))
            };
            let mut job = tied::assembly_job(
                "b6-overhang",
                vec![b0, b1],
                vec![bond],
                h1,
                vec![
                    WireConstraint::Temperature {
                        name: "Hot".into(),
                        face_names: Vec::new(),
                        face_refs: vec![tied::face(0, "X_MIN"), tied::face(1, "X_MIN")],
                        temperature_c: 100.0,
                    },
                    WireConstraint::Temperature {
                        name: "Cold".into(),
                        face_names: Vec::new(),
                        face_refs: vec![tied::face(0, "X_MAX"), tied::face(1, "X_MAX")],
                        temperature_c: 20.0,
                    },
                ],
                Vec::new(),
            );
            job.material = thermal_steel();
            job.mesh.quadratic = quadratic;
            job.analysis = WireAnalysisType::Thermal;
            job
        };

        // 1. Exact analytic linear-conduction test on the coarse 4 mm / 5 mm Tet4 overhang mesh
        // (`08a`: natural flux + convection BCs, no Dirichlet crosspoints at the tied edge).
        // Exact solution: Q = 80_000 * 2.4e-4 = 19.20 W, T(50 mm) = 20 + 80_000 / 10_000 = 28 °C,
        // T(0 mm) = 28 + 80_000 * 0.05 / 50 = 108 °C. Both tie orientations reorient to the
        // wholly-covered secondary side and reproduce linear conduction to machine precision.
        for (tag, rev) in [("08a-sec-tet4-natural", false), ("08a-main-tet4-natural", true)] {
            let mut job = make_overhang(rev, 0.004, 0.005, false);
            job.constraints.clear();
            job.loads = vec![
                WireLoad::HeatFlux {
                    name: "In".into(),
                    face_names: Vec::new(),
                    face_refs: vec![tied::face(0, "X_MIN"), tied::face(1, "X_MIN")],
                    flux_w_m2: 80_000.0,
                },
                WireLoad::Convection {
                    name: "Out".into(),
                    face_names: Vec::new(),
                    face_refs: vec![tied::face(0, "X_MAX"), tied::face(1, "X_MAX")],
                    film_w_m2_k: 10_000.0,
                    ambient_temp_c: 20.0,
                },
            ];
            let out = solve(&job).unwrap_or_else(|e| panic!("{tag} failed: {e}"));
            let t = out.summary.thermal.as_ref().expect("thermal");
            assert!((t.total_heat_in_w - 19.20).abs() < 1e-6, "{tag}: in={} (expected 19.20 W)", t.total_heat_in_w);
            assert!((t.total_heat_out_w - 19.20).abs() < 1e-6, "{tag}: out={} (expected 19.20 W)", t.total_heat_out_w);
            assert!(
                (t.min_temperature_c - 28.0).abs() < 1e-6 && (t.max_temperature_c - 108.0).abs() < 1e-6,
                "{tag}: T=[{}, {}] (expected [28, 108])",
                t.min_temperature_c,
                t.max_temperature_c,
            );
            assert!(t.heat_balance_error_rel < 1e-9, "{tag}: err={}", t.heat_balance_error_rel);
        }

        // 2. Exact 1D linear conduction with Dirichlet end temperatures across combined
        // cross-section 240 mm²: Q = 50 * 2.4e-4 * 80 / 0.05 = 19.20 W.
        // Note: on Dirichlet-tied crosspoints, secondary Dirichlet BCs are deduplicated so dual
        // mortar elimination does not over-constrain main interior nodes; the resulting localized
        // O(h) boundary-layer perturbation on linear Tet4 elements converges from +0.091 °C at
        // 4/5 mm to +0.005 °C at the same 4:5 non-matching ratio refined to 2/2.5 mm.
        for (tag, rev, h0, h1, quad) in [
            ("07a-sec-8mm-tet10", false, 0.008, 0.008, true),
            ("07b-main-8mm-tet10", true, 0.008, 0.008, true),
            ("07c-sec-tet4", false, 0.002, 0.0025, false),
            ("07c-main-tet4", true, 0.002, 0.0025, false),
        ] {
            let out = solve(&make_overhang(rev, h0, h1, quad)).unwrap_or_else(|e| panic!("{tag} failed: {e}"));
            let t = out.summary.thermal.as_ref().expect("thermal");
            assert!((t.total_heat_in_w - 19.20).abs() < 0.05, "{tag}: in={} (expected 19.20 W)", t.total_heat_in_w);
            assert!((t.total_heat_out_w - 19.20).abs() < 0.05, "{tag}: out={} (expected 19.20 W)", t.total_heat_out_w);
            assert!(t.min_temperature_c >= 19.95 && t.max_temperature_c <= 100.05, "{tag}: T=[{}, {}]", t.min_temperature_c, t.max_temperature_c);
            assert!(t.heat_balance_error_rel < 1e-9, "{tag}: err={}", t.heat_balance_error_rel);
            if !quad {
                // Keep the original coarse prescribed-temperature case in the regression.
                // Its total transfer must be accurate even before refining the tied edges.
                let coarse = solve(&make_overhang(rev, 0.004, 0.005, false)).expect("coarse overhang");
                let tc = coarse.summary.thermal.as_ref().expect("coarse heat flow");
                assert!((tc.total_heat_in_w - 19.20).abs() < 0.05 && (tc.total_heat_out_w - 19.20).abs() < 0.05);
                assert!(tc.heat_balance_error_rel < 1e-9);
                let end_error = |s: &WireThermalSummary| (s.max_temperature_c - 100.0).abs().max((s.min_temperature_c - 20.0).abs());
                assert!(end_error(t) <= end_error(tc) + 1e-9, "{tag}: end-temperature error grew under refinement");
            }
        }

        // Mutual partial overhang (Body1 overhangs in z, Body2 overhangs in x): refused.
        let mut mutual = tied::assembly_job(
            "b6-mutual-overhang",
            vec![
                tied::box_body("Body1", [40.0, 10.0, 14.0], [0.0, 0.0, 0.0], thermal_steel(), Some(0.006)),
                tied::box_body("Body2", [40.0, 10.0, 10.0], [10.0, 10.0, 0.0], thermal_steel(), Some(0.006)),
            ],
            vec![tied::tie("Bond", tied::face(1, "Y_MIN"), tied::face(0, "Y_MAX"))],
            0.006,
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
        mutual.material = thermal_steel();
        mutual.analysis = WireAnalysisType::Thermal;
        let err = wire_error(&mutual);
        assert_eq!(err.code, WireErrorCode::InvalidInput, "{err:?}");
        assert!(err.message.contains("overlap"), "{err:?}");
    }

    /// B10: compatible prescribed temperatures on either side of a planar (`01e`/`01f`, `09g`) or
    /// curved (`09a`/`09b`, `10a`/`10b`) bond solve cleanly in either tie direction, while genuine
    /// cross-tie conflicts (`03b`/`03c`) are refused in both directions.
    #[test]
    fn b10_compatible_planar_and_curved_tied_temperatures_solve_in_either_order() {
        // 1. Planar tied-face-only BC (`01e` vs `01f`, 4 mm / 5 mm): exact 200.0 W in both orders.
        for (tag, reverse_tie) in [("01e-sec-only", false), ("01f-main-only", true)] {
            let bond = if reverse_tie {
                tied::tie("Bond", tied::face(0, "Y_MAX"), tied::face(1, "Y_MIN"))
            } else {
                tied::tie("Bond", tied::face(1, "Y_MIN"), tied::face(0, "Y_MAX"))
            };
            let mut job = tied::assembly_job(
                tag,
                vec![
                    tied::box_body("Body1", [50.0, 10.0, 10.0], [0.0, 0.0, 0.0], thermal_steel(), Some(0.004)),
                    tied::box_body("Body2", [50.0, 10.0, 10.0], [0.0, 10.0, 0.0], thermal_steel(), Some(0.005)),
                ],
                vec![bond],
                0.005,
                vec![
                    WireConstraint::Temperature {
                        name: "Hot".into(),
                        face_names: Vec::new(),
                        face_refs: vec![tied::face(0, "Y_MAX")],
                        temperature_c: 100.0,
                    },
                    WireConstraint::Temperature {
                        name: "Cold".into(),
                        face_names: Vec::new(),
                        face_refs: vec![tied::face(1, "Y_MAX")],
                        temperature_c: 20.0,
                    },
                ],
                Vec::new(),
            );
            job.material = thermal_steel();
            job.analysis = WireAnalysisType::Thermal;
            let out = solve(&job).unwrap_or_else(|e| panic!("{tag} failed: {e}"));
            let t = out.summary.thermal.as_ref().expect("thermal");
            assert!((t.total_heat_in_w - 200.0).abs() < 0.05, "{tag}: in={}", t.total_heat_in_w);
            assert!(t.heat_balance_error_rel < 1e-9, "{tag}: err={}", t.heat_balance_error_rel);
        }

        // 2. Thermal stress with BC on secondary tied face only (`09g`).
        let mut ts_sec = tied::assembly_job(
            "09g-ts-sec-only",
            vec![
                tied::box_body("Body1", [50.0, 10.0, 10.0], [0.0, 0.0, 0.0], thermal_steel(), Some(0.004)),
                tied::box_body("Body2", [50.0, 10.0, 10.0], [0.0, 10.0, 0.0], thermal_steel(), Some(0.005)),
            ],
            vec![tied::tie("Bond", tied::face(1, "Y_MIN"), tied::face(0, "Y_MAX"))],
            0.005,
            vec![
                WireConstraint::Temperature {
                    name: "Hot".into(),
                    face_names: Vec::new(),
                    face_refs: vec![tied::face(0, "Y_MAX")],
                    temperature_c: 100.0,
                },
                WireConstraint::Temperature {
                    name: "Cold".into(),
                    face_names: Vec::new(),
                    face_refs: vec![tied::face(1, "Y_MAX")],
                    temperature_c: 20.0,
                },
                tied::fixed_refs("Clamp", vec![tied::face(1, "Y_MAX")]),
            ],
            Vec::new(),
        );
        ts_sec.material = thermal_steel();
        ts_sec.analysis = WireAnalysisType::ThermalStress { reference_temp_c: 20.0 };
        let ts_out = solve(&ts_sec).expect("09g thermal stress solves");
        assert!((ts_out.summary.thermal.as_ref().expect("thermal").total_heat_in_w - 200.0).abs() < 0.05);
        assert!(ts_out.summary.equilibrium_error_rel < 1e-6);

        // 3. Curved concentric quarter-cylinders (`r in [4, 10]` and `r in [10, 16]`, `h = 40 mm`)
        //    in BOTH tie orientations on 4/5 mm and coarse 8 mm meshes (`09a`/`09b`/`10a`/`10b`).
        //    Exact 1D axial conduction: k * (pi/4 * (0.016^2 - 0.004^2)) * 80 / 0.04 = 18.8496 W.
        let exact_curved_w = STEEL_K * 0.25 * std::f64::consts::PI * (0.016_f64.powi(2) - 0.004_f64.powi(2)) * 80.0 / 0.04;
        for (tag, reverse_tie, h0, h1, thermal_stress) in [
            ("09a-curved-sec-inner", false, 0.004, 0.005, false),
            ("09b-curved-sec-outer", true, 0.004, 0.005, false),
            ("10b-curved-coarse-8mm", true, 0.008, 0.008, false),
            ("10a-curved-thermal-stress", true, 0.005, 0.006, true),
        ] {
            let inner = crate::build_quarter_cylinder_mm(4.0, 10.0, 40.0, 8);
            let outer = crate::build_quarter_cylinder_mm(10.0, 16.0, 40.0, 8);
            let bond = if reverse_tie {
                tied::tie("Fit", tied::face(0, "OUTER_CYL"), tied::face(1, "INNER_CYL"))
            } else {
                tied::tie("Fit", tied::face(1, "INNER_CYL"), tied::face(0, "OUTER_CYL"))
            };
            let mut constraints = vec![
                WireConstraint::Temperature {
                    name: "Bot".into(),
                    face_names: Vec::new(),
                    face_refs: vec![tied::face(0, "Z_MIN"), tied::face(1, "Z_MIN")],
                    temperature_c: 100.0,
                },
                WireConstraint::Temperature {
                    name: "Top".into(),
                    face_names: Vec::new(),
                    face_refs: vec![tied::face(0, "Z_MAX"), tied::face(1, "Z_MAX")],
                    temperature_c: 20.0,
                },
            ];
            if thermal_stress {
                constraints.push(tied::fixed_refs("Clamp", vec![tied::face(0, "Z_MIN"), tied::face(1, "Z_MIN")]));
            }
            let mut job = tied::assembly_job(
                tag,
                vec![
                    fx_sim_wire::WireBody {
                        id: "Inner".into(),
                        geometry: inner,
                        material: thermal_steel(),
                        mesh: Some(oracles::mesh(h0)),
                        shell: None,
                    },
                    fx_sim_wire::WireBody {
                        id: "Outer".into(),
                        geometry: outer,
                        material: thermal_steel(),
                        mesh: Some(oracles::mesh(h1)),
                        shell: None,
                    },
                ],
                vec![bond],
                h1,
                constraints,
                Vec::new(),
            );
            job.material = thermal_steel();
            job.analysis = if thermal_stress { WireAnalysisType::ThermalStress { reference_temp_c: 20.0 } } else { WireAnalysisType::Thermal };
            let out = solve(&job).unwrap_or_else(|e| panic!("{tag} failed: {e}"));
            let t = out.summary.thermal.as_ref().expect("thermal");
            assert!((t.total_heat_in_w - exact_curved_w).abs() / exact_curved_w < 0.02, "{tag}: in={} vs exact {exact_curved_w}", t.total_heat_in_w);
            assert!(t.heat_balance_error_rel < 1e-9, "{tag}: err={}", t.heat_balance_error_rel);
        }
    }

    /// Balance note: Crank–Nicolson (`theta = 0.5`) one-step (`07g`), multi-step (`06i`), tied
    /// assembly (`06h`), and backward Euler (`07f`, `theta = 1.0`) transient thermal studies all
    /// conserve discrete step heat balance to machine precision.
    #[test]
    fn transient_theta_heat_balance_matches_discrete_step_for_cn_and_be() {
        let mut mat = thermal_steel();
        mat.density_kg_m3 = Some(7850.0);
        mat.specific_heat_j_kg_k = Some(500.0);

        for (tag, end_time_s, dt_s, theta) in [("07g-cn-1step", 0.5, 0.5, 0.5), ("06i-cn-10step", 5.0, 0.5, 0.5), ("07f-be-10step", 5.0, 0.5, 1.0)] {
            let mut job = oracles::job(
                tag,
                build_box_geometry_mm(50.0, 10.0, 10.0),
                oracles::mesh(0.005),
                vec![temperature("Hot", &["X_MIN"], 100.0)],
                vec![convection("Air", &["X_MAX"], 50.0, 20.0)],
            );
            job.material = mat.clone();
            job.analysis = WireAnalysisType::TransientThermal { end_time_s, dt_s, initial_temp_c: 20.0, theta };
            let out = solve(&job).unwrap_or_else(|e| panic!("{tag} failed: {e}"));
            let t = out.summary.thermal.as_ref().expect("thermal summary");
            assert!(t.heat_balance_error_rel < 1e-9, "{tag}: heat_balance_error_rel = {} (was 0.3834 on 07g!)", t.heat_balance_error_rel);
        }

        // Tied two-body Crank–Nicolson transient (`06h_transient_tied_compatible_cn`).
        let mut tied_cn = tied::assembly_job(
            "06h-tied-cn",
            vec![
                tied::box_body("Body1", [50.0, 10.0, 10.0], [0.0, 0.0, 0.0], mat.clone(), Some(0.004)),
                tied::box_body("Body2", [50.0, 10.0, 10.0], [0.0, 10.0, 0.0], mat.clone(), Some(0.005)),
            ],
            vec![tied::tie("Bond", tied::face(1, "Y_MIN"), tied::face(0, "Y_MAX"))],
            0.005,
            vec![
                WireConstraint::Temperature {
                    name: "Hot".into(),
                    face_names: Vec::new(),
                    face_refs: vec![tied::face(0, "X_MIN"), tied::face(1, "X_MIN")],
                    temperature_c: 100.0,
                },
                WireConstraint::Temperature {
                    name: "Cold".into(),
                    face_names: Vec::new(),
                    face_refs: vec![tied::face(0, "X_MAX"), tied::face(1, "X_MAX")],
                    temperature_c: 20.0,
                },
            ],
            Vec::new(),
        );
        tied_cn.material = mat;
        tied_cn.analysis = WireAnalysisType::TransientThermal { end_time_s: 10.0, dt_s: 1.0, initial_temp_c: 20.0, theta: 0.5 };
        let out = solve(&tied_cn).expect("06h tied CN solves");
        let t = out.summary.thermal.as_ref().expect("thermal summary");
        assert!(t.heat_balance_error_rel < 1e-9, "06h tied CN heat_balance_error_rel = {}", t.heat_balance_error_rel);
    }
}
