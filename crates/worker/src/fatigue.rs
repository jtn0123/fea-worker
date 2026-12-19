//! Phase 5C stress-life (S–N) fatigue post-processing.
//!
//! A static, thermal-stress or nonlinear static solve gives the peak stress `σ_max` of one load
//! cycle at every node (its nodal von Mises stress). With the load ratio `R = σ_min / σ_max` the
//! cycle has the amplitude `σ_a = (1 − R) / 2 · σ_max` and the mean `σ_m = (1 + R) / 2 · σ_max`.
//! A tensile mean shortens life; it is folded into an equivalent fully reversed amplitude with
//! one of the classical mean-stress corrections (J. E. Shigley, C. R. Mischke, *Mechanical
//! Engineering Design*, §6–12; N. E. Dowling, *Mechanical Behavior of Materials*, 4th ed., §9.7),
//! using only the tensile part `σ_m⁺ = max(σ_m, 0)` (a compressive mean is taken as harmless):
//!
//! - none: `σ_eq = σ_a`
//! - Goodman: `σ_eq = σ_a / (1 − σ_m⁺ / S_ut)`
//! - Gerber: `σ_eq = σ_a / (1 − (σ_m⁺ / S_ut)²)`
//! - Soderberg: `σ_eq = σ_a / (1 − σ_m⁺ / S_y)` (using each body's own `S_y`; withheld cleanly
//!   when a stressed body lacks a positive yield strength)
//!
//! (each denominator held at `1e-6` or above). The life follows a Basquin line on log–log axes
//! through `(10³, 0.9 S_ut)` and `(N_e, S_e)`: `N = 10³ (σ_eq / 0.9 S_ut)^(1/b)` with
//! `b = ln(S_e / 0.9 S_ut) / ln(N_e / 10³)`; at or below the endurance limit the life is infinite,
//! at or above `0.9 S_ut` it is one cycle. Miner's damage of the design life is `N_design / N`
//! (zero for an infinite life, however long the design life).
//!
//! The design-life fatigue safety factor (`min_fatigue_sf` and [`FIELD_FATIGUE_SF`]) is evaluated
//! at the requested `design_cycles` under **proportional load-cycle scaling** (scaling both `σ_a`
//! and `σ_m⁺` together by `SF` onto the failure locus for the allowable alternating stress
//! `S_allow(N_design)`): `SF >= 1.0` if and only if the design life is met (`N >= N_design`,
//! `damage <= 1.0`). A separate `endurance_safety_factor` reports the infinite-life margin
//! evaluated against `S_e`. In multi-body assemblies, each body is evaluated using its own
//! elements/nodes and its own material strengths (`WireFatigueSummary::body_results`) before
//! aggregating the assembly summary.
//!
//! An infinite life is shown as [`INFINITE_LIFE`] cycles (`log10 N = 9`) in the summary and the
//! life field only: that cap is for display and never enters the damage, so a finite life is never
//! mistaken for an infinite one, nor an infinite one for a failure.
//!
//! Three node fields join the final static frame of `surface_field.bin` (frame 0 of a static or
//! thermal-stress study, the final load increment of a nonlinear one), `volume_field.bin`, and
//! `mesh.vtu` when exported: [`FIELD_FATIGUE_LOG_LIFE`], [`FIELD_FATIGUE_DAMAGE`],
//! [`FIELD_FATIGUE_SF`].

#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unimplemented, clippy::todo, clippy::unreachable)]
#![forbid(unsafe_code)]

use std::fmt::Write as _;

use fx_sim_wire::{
    FIELD_FATIGUE_DAMAGE, FIELD_FATIGUE_LOG_LIFE, FIELD_FATIGUE_SF, FieldLocation, WireAnalysisType, WireFatigueBodySummary, WireFatigueConfig,
    WireFatigueSummary, WireJob, WireMeanStressCorrection, WireSurfaceField, WireVolumeField, WireVolumeScalar,
};

use crate::errors::WorkerError;
use crate::{SolveOutput, scalar_field};

/// Cycles of the low-cycle anchor of the S–N line.
pub const LOW_CYCLE_N: f64 = 1e3;
/// Fraction of `S_ut` the S–N line passes through at [`LOW_CYCLE_N`] cycles.
pub const LOW_CYCLE_FRACTION: f64 = 0.9;
/// The life shown for a stress at or below the endurance limit (infinite life): a display cap of
/// the summary's life and the log-life field, never used in the damage.
pub const INFINITE_LIFE: f64 = 1e9;
/// Largest reported Miner damage.
pub const MAX_DAMAGE: f64 = 1e6;
/// Largest reported fatigue safety factor.
pub const MAX_FATIGUE_SF: f64 = 15.0;
/// Smallest mean-stress correction denominator.
const MIN_DENOMINATOR: f64 = 1e-6;
/// Relative tolerance for static-yield and S–N strength consistency comparisons so nominal
/// equality (e.g. a uniform bar loaded right at `S_y`) does not false-trigger on round-off.
const STRENGTH_TOL: f64 = 1e-4;

const OWNER: &str = "fatigue";

/// The studies whose final static state the fatigue evaluation reads.
pub fn applies(analysis: &WireAnalysisType) -> bool {
    matches!(analysis, WireAnalysisType::Static | WireAnalysisType::ThermalStress { .. } | WireAnalysisType::NonlinearStatic { .. })
}

/// Checks the fatigue settings: `R` in `[-2, 0.99]`, `0 < S_e <= S_ut`, `N_e > 10³`,
/// `N_design > 0`, every number finite.
pub fn validate(cfg: &WireFatigueConfig) -> Result<(), WorkerError> {
    let bad = |message: String, hint: &str| Err(WorkerError::invalid_hint(Some(OWNER), message, hint));
    if !(cfg.load_ratio.is_finite() && (-2.0..=0.99).contains(&cfg.load_ratio)) {
        return bad(
            format!("the load ratio R = σmin/σmax must be between -2 and 0.99, got {}", cfg.load_ratio),
            "Use R = -1 for a fully reversed load or R = 0 for a load that goes from zero to its peak.",
        );
    }
    if !(cfg.ultimate_pa.is_finite() && cfg.ultimate_pa > 0.0) {
        return bad(
            format!("the ultimate strength must be a positive number of pascals, got {}", cfg.ultimate_pa),
            "Give the material's ultimate tensile strength.",
        );
    }
    if !(cfg.endurance_pa.is_finite() && cfg.endurance_pa > 0.0 && cfg.endurance_pa <= cfg.ultimate_pa) {
        return bad(
            format!(
                "the endurance limit must be a positive number of pascals no larger than the ultimate strength ({} Pa), got {}",
                cfg.ultimate_pa, cfg.endurance_pa
            ),
            "The endurance limit is usually about half the ultimate strength for steels.",
        );
    }
    if !(cfg.endurance_cycles.is_finite() && cfg.endurance_cycles > LOW_CYCLE_N) {
        return bad(
            format!("the cycles at the endurance limit must be more than 1000, got {}", cfg.endurance_cycles),
            "Steels usually reach their endurance limit at 10⁶ to 10⁷ cycles.",
        );
    }
    if !(cfg.design_cycles.is_finite() && cfg.design_cycles > 0.0) {
        return bad(
            format!("the design life must be a positive number of cycles, got {}", cfg.design_cycles),
            "Give the number of load cycles the part must survive.",
        );
    }
    Ok(())
}

/// The fatigue result of one stress.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Point {
    pub sigma_eq: f64,
    /// Cycles to failure: `f64::INFINITY` at or below the endurance limit.
    pub life: f64,
    /// At or below the endurance limit (an infinite life).
    pub infinite: bool,
    pub log_life: f64,
    pub damage: f64,
    /// Design-life fatigue safety factor evaluated at `design_cycles` under proportional
    /// load-cycle scaling (`>= 1.0` iff `life >= design_cycles`).
    pub sf: f64,
    /// Separate infinite-life endurance safety factor evaluated at `endurance_pa` under
    /// proportional load-cycle scaling (`>= 1.0` iff `infinite`).
    pub endurance_sf: f64,
}

impl Point {
    /// Zero-stress point: infinite life, zero damage, maximum safety factors.
    fn unloaded() -> Self {
        Point { sigma_eq: 0.0, life: f64::INFINITY, infinite: true, log_life: 9.0, damage: 0.0, sf: MAX_FATIGUE_SF, endurance_sf: MAX_FATIGUE_SF }
    }
}

/// Positive finite value, or `None`.
fn positive_finite(v: Option<f64>) -> Option<f64> {
    v.filter(|y| y.is_finite() && *y > 0.0)
}

/// A validated S–N curve with its mean-stress correction.
#[derive(Debug, Clone, Copy)]
pub struct Curve {
    pub cfg_load_ratio: f64,
    pub mean_stress: WireMeanStressCorrection,
    pub ultimate_pa: f64,
    pub endurance_pa: f64,
    pub endurance_cycles: f64,
    pub design_cycles: f64,
    /// Positive finite yield strength of this body's material, when available.
    pub yield_pa: Option<f64>,
}

impl Curve {
    pub fn new(cfg: &WireFatigueConfig, yield_pa: Option<f64>) -> Self {
        Curve {
            cfg_load_ratio: cfg.load_ratio,
            mean_stress: cfg.mean_stress,
            ultimate_pa: cfg.ultimate_pa,
            endurance_pa: cfg.endurance_pa,
            endurance_cycles: cfg.endurance_cycles,
            design_cycles: cfg.design_cycles,
            yield_pa: positive_finite(yield_pa),
        }
    }

    /// Reference strength for Soderberg's mean-stress term: the material's own yield strength, or
    /// `ultimate_pa` defensively when evaluated standalone without one (job-level Soderberg checks
    /// withhold stressed bodies missing `yield_pa` before evaluation).
    fn soderberg_ref_pa(&self) -> f64 {
        self.yield_pa.unwrap_or(self.ultimate_pa)
    }

    /// The equivalent fully reversed amplitude of a cycle peaking at `sigma_max`.
    pub fn sigma_eq(&self, sigma_max: f64) -> f64 {
        let r = self.cfg_load_ratio;
        let sigma_a = 0.5 * (1.0 - r) * sigma_max;
        let sigma_m = (0.5 * (1.0 + r) * sigma_max).max(0.0);
        let denominator = match self.mean_stress {
            WireMeanStressCorrection::None => 1.0,
            WireMeanStressCorrection::Goodman => 1.0 - sigma_m / self.ultimate_pa,
            WireMeanStressCorrection::Gerber => 1.0 - (sigma_m / self.ultimate_pa).powi(2),
            WireMeanStressCorrection::Soderberg => 1.0 - sigma_m / self.soderberg_ref_pa(),
        };
        sigma_a / denominator.max(MIN_DENOMINATOR)
    }

    /// Basquin exponent `b` (negative) of the S–N line.
    pub fn basquin_b(&self) -> f64 {
        (self.endurance_pa / (LOW_CYCLE_FRACTION * self.ultimate_pa)).ln() / (self.endurance_cycles / LOW_CYCLE_N).ln()
    }

    /// Allowable fully-reversed alternating stress amplitude at `cycles` on this S–N curve:
    /// equals `endurance_pa` for `cycles >= endurance_cycles` (or a flat curve with
    /// `endurance_pa >= 0.9 S_ut`), follows the Basquin line `0.9 S_ut (cycles / 10³)^b` for
    /// `10³ < cycles < endurance_cycles`, and caps cleanly at the low-cycle anchor `0.9 S_ut`
    /// (`<= S_ut`) for `cycles <= 10³`.
    pub fn allowable_stress_at_cycles(&self, cycles: f64) -> f64 {
        let s_low = LOW_CYCLE_FRACTION * self.ultimate_pa;
        if !cycles.is_finite() || cycles >= self.endurance_cycles || self.endurance_pa >= s_low {
            return self.endurance_pa;
        }
        if cycles <= LOW_CYCLE_N {
            return s_low;
        }
        let s = s_low * (cycles / LOW_CYCLE_N).powf(self.basquin_b());
        if s.is_finite() { s.clamp(self.endurance_pa, s_low) } else { self.endurance_pa }
    }

    /// Fatigue safety factor under **proportional load-cycle scaling** (scaling both `σ_a` and
    /// `σ_m⁺` together by `SF`) against allowable alternating stress `s_allow`:
    /// - `None` (or `σ_m⁺ <= 0`): `SF = s_allow / σ_a`
    /// - `Goodman` (`σ_m⁺ > 0`): `SF = 1 / (σ_a / s_allow + σ_m⁺ / S_ut)`
    /// - `Soderberg` (`σ_m⁺ > 0`): `SF = 1 / (σ_a / s_allow + σ_m⁺ / S_y)`
    /// - `Gerber` (`σ_m⁺ > 0`): exact positive root of `(SF · σ_a / s_allow) + (SF · σ_m⁺ / S_ut)² = 1`
    pub fn proportional_sf(&self, sigma_max: f64, s_allow: f64) -> f64 {
        let sigma_max = if sigma_max.is_finite() { sigma_max.max(0.0) } else { 0.0 };
        if sigma_max == 0.0 {
            return MAX_FATIGUE_SF;
        }
        if !(s_allow.is_finite() && s_allow > 0.0) {
            return 0.0;
        }
        let r = self.cfg_load_ratio;
        let sigma_a = (0.5 * (1.0 - r) * sigma_max).max(0.0);
        let sigma_m = (0.5 * (1.0 + r) * sigma_max).max(0.0);
        let sf = if sigma_m <= 0.0 || self.mean_stress == WireMeanStressCorrection::None {
            if sigma_a > 0.0 { s_allow / sigma_a } else { MAX_FATIGUE_SF }
        } else {
            match self.mean_stress {
                WireMeanStressCorrection::None => {
                    if sigma_a > 0.0 {
                        s_allow / sigma_a
                    } else {
                        MAX_FATIGUE_SF
                    }
                }
                WireMeanStressCorrection::Goodman => {
                    let denom = sigma_a / s_allow + sigma_m / self.ultimate_pa;
                    if denom > 0.0 { 1.0 / denom } else { MAX_FATIGUE_SF }
                }
                WireMeanStressCorrection::Soderberg => {
                    let denom = sigma_a / s_allow + sigma_m / self.soderberg_ref_pa();
                    if denom > 0.0 { 1.0 / denom } else { MAX_FATIGUE_SF }
                }
                WireMeanStressCorrection::Gerber => {
                    let a = (sigma_m / self.ultimate_pa).powi(2);
                    let b = sigma_a / s_allow;
                    let denom = b + (b * b + 4.0 * a).sqrt();
                    if denom > 0.0 { 2.0 / denom } else { MAX_FATIGUE_SF }
                }
            }
        };
        if sf.is_finite() { sf.clamp(0.0, MAX_FATIGUE_SF) } else { 0.0 }
    }

    /// Cycles to failure at the equivalent amplitude `sigma_eq`: `f64::INFINITY` at or below the
    /// endurance limit, otherwise a finite life between one cycle and `N_e`.
    pub fn life(&self, sigma_eq: f64) -> f64 {
        let s_low = LOW_CYCLE_FRACTION * self.ultimate_pa;
        if !sigma_eq.is_finite() {
            return 1.0;
        }
        if sigma_eq <= self.endurance_pa {
            return f64::INFINITY;
        }
        if sigma_eq >= s_low {
            return 1.0;
        }
        // Above S_e the line gives less than N_e cycles; the clamp only guards rounding.
        let life = LOW_CYCLE_N * (sigma_eq / s_low).powf(1.0 / self.basquin_b());
        if life.is_finite() { life.clamp(1.0, self.endurance_cycles) } else { self.endurance_cycles }
    }

    /// Life, damage, design-life safety factor and endurance safety factor of a cycle peaking at
    /// `sigma_max` (a non-finite stress counts as zero).
    pub fn evaluate(&self, sigma_max: f64) -> Point {
        let sigma_max = if sigma_max.is_finite() { sigma_max.max(0.0) } else { 0.0 };
        if sigma_max == 0.0 {
            return Point::unloaded();
        }
        let sigma_eq = self.sigma_eq(sigma_max);
        let life = self.life(sigma_eq);
        let infinite = life == f64::INFINITY;
        let s_allow = self.allowable_stress_at_cycles(self.design_cycles);
        Point {
            sigma_eq,
            life,
            infinite,
            // The display cap: an infinite life shows as 10⁹ cycles.
            log_life: life.min(INFINITE_LIFE).log10().clamp(0.0, 9.0),
            damage: if infinite { 0.0 } else { (self.design_cycles / life).clamp(0.0, MAX_DAMAGE) },
            sf: self.proportional_sf(sigma_max, s_allow),
            endurance_sf: self.proportional_sf(sigma_max, self.endurance_pa),
        }
    }
}

/// Per-volume-node fatigue arrays ready for volumetric VTU export (`mesh.vtu`).
#[derive(Debug, Clone, PartialEq)]
pub struct VolumeFatigueArrays {
    /// `log10(life_cycles)` per mesh node (display-capped at `9.0` for infinite life).
    pub log_life: Vec<f64>,
    /// Miner's damage `design_cycles / life` per mesh node (`0.0` for infinite life).
    pub damage: Vec<f64>,
    /// Design-life fatigue safety factor per mesh node (proportional load-cycle scaling).
    pub safety_factor: Vec<f64>,
}

impl VolumeFatigueArrays {
    /// Canonical VTU point-data `(name, values)` triples matching surface VTU exports
    /// (`fatigue_log_life_log10_n_`, `fatigue_damage`, `fatigue_sf`).
    pub fn vtu_arrays(&self) -> [(&'static str, &[f64]); 3] {
        [
            (crate::vtu::VTU_FATIGUE_LOG_LIFE, &self.log_life),
            (crate::vtu::VTU_FATIGUE_DAMAGE, &self.damage),
            (crate::vtu::VTU_FATIGUE_SF, &self.safety_factor),
        ]
    }
}

/// Evaluates per-mesh-node fatigue arrays (`fatigue_log_life_log10_n_`, `fatigue_damage`,
/// `fatigue_sf`) using each body's own material properties.
///
/// For a single-body job, `body_node_counts` may be empty or `&[von_mises_pa.len()]`.
/// For a multi-body job (`job.bodies.len() > 1`), `body_node_counts` gives each body's
/// contiguous mesh node count in `job.bodies` order (`sum == von_mises_pa.len()`).
///
/// Returns `Ok(None)` when Soderberg fatigue is withheld because a stressed body lacks a positive
/// yield strength.
pub fn volume_fatigue_arrays(
    job: &WireJob,
    cfg: &WireFatigueConfig,
    von_mises_pa: &[f64],
    body_node_counts: &[usize],
) -> Result<Option<VolumeFatigueArrays>, WorkerError> {
    let n = von_mises_pa.len();
    let is_multi = job.bodies.len() > 1;
    let counts: Vec<usize> = if is_multi {
        if body_node_counts.len() != job.bodies.len() {
            return Err(WorkerError::Internal(format!(
                "expected {} body node counts for multi-body fatigue, got {}",
                job.bodies.len(),
                body_node_counts.len()
            )));
        }
        body_node_counts.to_vec()
    } else if body_node_counts.is_empty() {
        vec![n]
    } else {
        body_node_counts.to_vec()
    };
    let total: usize = counts.iter().sum();
    if total != n {
        return Err(WorkerError::Internal(format!("body node counts sum to {total}, expected {n} von Mises values")));
    }
    let yields: Vec<Option<f64>> = if job.bodies.is_empty() {
        vec![positive_finite(job.material.yield_pa)]
    } else {
        job.bodies.iter().map(|b| positive_finite(b.material.yield_pa)).collect()
    };
    if yields.len() != counts.len() {
        return Err(WorkerError::Internal(format!("{} body materials for {} body node counts", yields.len(), counts.len())));
    }
    let mut offset = 0usize;
    if cfg.mean_stress == WireMeanStressCorrection::Soderberg {
        for (&count, &yield_pa) in counts.iter().zip(&yields) {
            let slice = von_mises_pa.get(offset..offset + count).unwrap_or_default();
            let peak = slice.iter().copied().filter(|v| v.is_finite()).fold(0.0_f64, f64::max);
            if peak > 0.0 && yield_pa.is_none() {
                return Ok(None);
            }
            offset += count;
        }
    }
    let mut log_life = Vec::with_capacity(n);
    let mut damage = Vec::with_capacity(n);
    let mut safety_factor = Vec::with_capacity(n);
    offset = 0;
    for (&count, &yield_pa) in counts.iter().zip(&yields) {
        let curve = Curve::new(cfg, yield_pa);
        let slice = von_mises_pa.get(offset..offset + count).unwrap_or_default();
        for &vm in slice {
            let p = curve.evaluate(vm);
            log_life.push(p.log_life);
            damage.push(p.damage);
            safety_factor.push(p.sf);
        }
        offset += count;
    }
    Ok(Some(VolumeFatigueArrays { log_life, damage, safety_factor }))
}

/// Formats one ASCII `Float64` VTU scalar `<DataArray>` matching `vtu.rs`.
fn write_vtu_scalar_array(out: &mut String, name: &str, values: &[f64]) -> std::fmt::Result {
    writeln!(out, "        <DataArray type=\"Float64\" Name=\"{name}\" format=\"ascii\">")?;
    for &v in values {
        if v.is_finite() {
            writeln!(out, "          {v:e}")?;
        } else {
            out.push_str("          0\n");
        }
    }
    out.push_str("        </DataArray>\n");
    Ok(())
}

/// Appends per-node fatigue point-data arrays (`fatigue_log_life_log10_n_`, `fatigue_damage`,
/// `fatigue_sf`) to an ASCII volumetric VTU document before `</PointData>`.
///
/// Idempotent: if `Name="fatigue_log_life_log10_n_"` is already present in `<PointData>`, returns
/// the document unchanged.
pub fn append_fatigue_to_vtu(vtu_xml: &str, arrays: &VolumeFatigueArrays) -> Result<String, WorkerError> {
    let n = arrays.log_life.len();
    if arrays.damage.len() != n || arrays.safety_factor.len() != n {
        return Err(WorkerError::Internal(format!(
            "fatigue VTU array length mismatch: log_life={n}, damage={}, sf={}",
            arrays.damage.len(),
            arrays.safety_factor.len()
        )));
    }
    let pd_start = vtu_xml.find("<PointData").ok_or_else(|| WorkerError::Internal("mesh.vtu has no <PointData> section".into()))?;
    let pd_rest = vtu_xml.get(pd_start..).ok_or_else(|| WorkerError::Internal("mesh.vtu <PointData> slice out of bounds".into()))?;
    let pd_end_rel = pd_rest.find("</PointData>").ok_or_else(|| WorkerError::Internal("mesh.vtu has no </PointData> tag".into()))?;
    let point_data = pd_rest.get(..pd_end_rel).ok_or_else(|| WorkerError::Internal("mesh.vtu <PointData> slice out of bounds".into()))?;
    let log_life_attr = format!("Name=\"{}\"", crate::vtu::VTU_FATIGUE_LOG_LIFE);
    if point_data.contains(&log_life_attr) {
        return Ok(vtu_xml.to_owned());
    }
    let close_tag = pd_start + pd_end_rel;
    let insert_at = vtu_xml
        .get(..close_tag)
        .and_then(|before| before.rfind('\n').map(|nl| nl + 1))
        .filter(|&line_start| vtu_xml.get(line_start..close_tag).is_some_and(|indent| indent.chars().all(|c| c == ' ' || c == '\t')))
        .unwrap_or(close_tag);
    let mut block = String::new();
    for (name, values) in arrays.vtu_arrays() {
        write_vtu_scalar_array(&mut block, name, values)
            .map_err(|e| WorkerError::Internal(format!("could not format fatigue array '{name}' for mesh.vtu: {e}")))?;
    }
    let head = vtu_xml.get(..insert_at).ok_or_else(|| WorkerError::Internal("mesh.vtu insert slice out of bounds".into()))?;
    let tail = vtu_xml.get(insert_at..).ok_or_else(|| WorkerError::Internal("mesh.vtu tail slice out of bounds".into()))?;
    let mut out = String::with_capacity(vtu_xml.len() + block.len());
    out.push_str(head);
    out.push_str(&block);
    out.push_str(tail);
    Ok(out)
}

/// Unit of each fatigue field.
fn unit(name: &str) -> &'static str {
    if name == FIELD_FATIGUE_LOG_LIFE { "log10(N)" } else { "" }
}

/// Per-body material and layout metadata for fatigue evaluation.
struct BodySpec {
    name: String,
    material_name: String,
    young_pa: f64,
    yield_pa: Option<f64>,
    max_vm: f64,
    elem_count: usize,
    face_count: usize,
}

/// Builds per-body specs for a single-body or multi-body solve.
fn body_specs(job: &WireJob, out: &SolveOutput) -> Result<Vec<BodySpec>, WorkerError> {
    if job.bodies.len() > 1 {
        if out.summary.body_summaries.len() != job.bodies.len() {
            return Err(WorkerError::Internal(format!(
                "fatigue evaluation found {} body summaries for {} bodies",
                out.summary.body_summaries.len(),
                job.bodies.len()
            )));
        }
        Ok(job
            .bodies
            .iter()
            .zip(&out.summary.body_summaries)
            .map(|(body, bs)| BodySpec {
                name: body.id.clone(),
                material_name: body.material.name.clone(),
                young_pa: body.material.young_pa,
                yield_pa: positive_finite(body.material.yield_pa),
                max_vm: bs.max_von_mises_pa,
                elem_count: bs.element_count,
                face_count: body.geometry.faces.len(),
            })
            .collect())
    } else if let Some(only) = job.bodies.first() {
        Ok(vec![BodySpec {
            name: only.id.clone(),
            material_name: only.material.name.clone(),
            young_pa: only.material.young_pa,
            yield_pa: positive_finite(only.material.yield_pa),
            max_vm: out.summary.max_von_mises_pa,
            elem_count: out.summary.element_count,
            face_count: only.geometry.faces.len(),
        }])
    } else {
        Ok(vec![BodySpec {
            name: crate::assembly::SINGLE_BODY_ID.to_string(),
            material_name: job.material.name.clone(),
            young_pa: job.material.young_pa,
            yield_pa: positive_finite(job.material.yield_pa),
            max_vm: out.summary.max_von_mises_pa,
            elem_count: out.summary.element_count,
            face_count: job.geometry.faces.len(),
        }])
    }
}

/// Explicit model-limit and material-compatibility warnings for a stress–life (S–N) evaluation:
///
/// - low-cycle design life (`design_cycles < 10³`), where allowable stress caps at `0.9 S_ut`;
/// - stresses reaching or exceeding the `0.9 S_ut` low-cycle cutoff (1-cycle model limit);
/// - stressed bodies whose peak von Mises stress exceeds static yield (elastic S–N invalid);
/// - study-level S–N curve strengths inconsistent with a stressed body's yield strength
///   (`S_e > S_y` or `S_ut < S_y`);
/// - a single shared study-level S–N curve applied across multiple stressed bodies with different
///   materials.
fn qualification_warnings(cfg: &WireFatigueConfig, specs: &[BodySpec], evaluated: &[Point], is_multi: bool) -> Vec<String> {
    let mut warnings = Vec::new();
    let s_low = LOW_CYCLE_FRACTION * cfg.ultimate_pa;
    if cfg.design_cycles < LOW_CYCLE_N {
        warnings.push(format!(
            "Fatigue: design life ({:.3e} cycles) is below the 1e3-cycle low-cycle limit of the high-cycle Basquin S–N model; allowable alternating \
stress is capped at 0.9 S_ut ({:.1} MPa), and low-cycle life (< 1e3 cycles) requires a strain-life analysis",
            cfg.design_cycles,
            s_low * 1e-6,
        ));
    }
    for (spec, pt) in specs.iter().zip(evaluated) {
        let max_vm = if spec.max_vm.is_finite() { spec.max_vm.max(0.0) } else { 0.0 };
        if max_vm <= 0.0 {
            continue;
        }
        let target =
            if is_multi { format!("body '{}' (material '{}')", spec.name, spec.material_name) } else { format!("material '{}'", spec.material_name) };
        if !pt.infinite && pt.sigma_eq >= s_low {
            warnings.push(format!(
                "Fatigue: equivalent alternating stress in {target} ({:.1} MPa) reached or exceeded the 0.9 S_ut low-cycle cutoff ({:.1} MPa) of \
the high-cycle Basquin S–N model; predicted life is clamped at the 1-cycle model limit rather than resolving low-cycle life (< 1e3 cycles)",
                pt.sigma_eq * 1e-6,
                s_low * 1e-6,
            ));
        }
        if let Some(yield_pa) = spec.yield_pa {
            if max_vm > yield_pa * (1.0 + STRENGTH_TOL) {
                warnings.push(format!(
                    "Fatigue: peak von Mises stress in {target} ({:.1} MPa) exceeds its static yield strength ({:.1} MPa); high-cycle elastic \
stress–life (S–N) fatigue is not qualified after static yielding — check static yielding and low-cycle plasticity before relying on the \
fatigue life, damage or safety factor",
                    max_vm * 1e-6,
                    yield_pa * 1e-6,
                ));
            }
            if cfg.endurance_pa > yield_pa * (1.0 + STRENGTH_TOL) {
                warnings.push(format!(
                    "Fatigue: the study's endurance limit ({:.1} MPa) exceeds {target}'s yield strength ({:.1} MPa); this shared S–N curve is \
incompatible with {target}'s material strength and can overstate its fatigue life and safety factor",
                    cfg.endurance_pa * 1e-6,
                    yield_pa * 1e-6,
                ));
            } else if cfg.ultimate_pa < yield_pa * (1.0 - STRENGTH_TOL) {
                warnings.push(format!(
                    "Fatigue: the study's ultimate strength ({:.1} MPa) is below {target}'s yield strength ({:.1} MPa); check that the S–N curve \
matches {target}'s material",
                    cfg.ultimate_pa * 1e-6,
                    yield_pa * 1e-6,
                ));
            }
        }
    }
    if is_multi {
        let stressed: Vec<&BodySpec> = specs.iter().filter(|b| b.max_vm.is_finite() && b.max_vm > 0.0).collect();
        if stressed.len() > 1 {
            let differs = stressed.first().is_some_and(|first| {
                stressed.iter().skip(1).any(|other| {
                    other.material_name != first.material_name
                        || other.yield_pa != first.yield_pa
                        || (other.young_pa - first.young_pa).abs() > STRENGTH_TOL * first.young_pa.abs().max(1.0)
                })
            });
            if differs {
                let mut mats: Vec<&str> = Vec::new();
                for b in &stressed {
                    if !mats.contains(&b.material_name.as_str()) {
                        mats.push(b.material_name.as_str());
                    }
                }
                warnings.push(format!(
                    "Fatigue: one shared S–N curve (S_ut = {:.1} MPa, S_e = {:.1} MPa at {:.3e} cycles) is applied to all {} stressed bodies \
across different materials ({}); only Soderberg mean-stress correction uses each body's own yield strength — verify fatigue separately for \
each material",
                    cfg.ultimate_pa * 1e-6,
                    cfg.endurance_pa * 1e-6,
                    cfg.endurance_cycles,
                    stressed.len(),
                    mats.join(", "),
                ));
            }
        }
    }
    warnings
}

/// Prefix sums of `counts` (`[0, c0, c0 + c1, ...]`).
fn prefix_offsets(counts: impl IntoIterator<Item = usize>) -> Vec<usize> {
    let mut offsets = vec![0usize];
    let mut acc = 0usize;
    for c in counts {
        acc = acc.saturating_add(c);
        offsets.push(acc);
    }
    offsets
}

/// Maps each exterior surface vertex of a multi-body [`WireSurfaceField`] to its owning 0-based
/// body index via global CAD face ranges (`assembly::Assembly` numbers body `b`'s faces in
/// `face_offsets[b]..face_offsets[b + 1]`, and bodies never share mesh nodes).
fn surface_node_bodies(surface: &WireSurfaceField, face_counts: &[usize]) -> Vec<Option<usize>> {
    let offsets = prefix_offsets(face_counts.iter().copied());
    let nb = face_counts.len();
    let mut owner = vec![None; surface.positions_m.len()];
    for (tri, &fid) in surface.tri_indices.iter().zip(&surface.tri_face) {
        let body = offsets.partition_point(|&o| o <= fid as usize).saturating_sub(1);
        if body < nb {
            for &v in tri {
                if let Some(slot) = owner.get_mut(v as usize) {
                    *slot = Some(body);
                }
            }
        }
    }
    owner
}

/// Maps each corner vertex of a multi-body [`WireVolumeField`] to its owning 0-based body index
/// via element ranges (`merge_meshes` concatenates body `b`'s elements in
/// `elem_offsets[b]..elem_offsets[b + 1]`, and bodies never share mesh nodes).
fn volume_field_node_bodies(volume: &WireVolumeField, elem_counts: &[usize]) -> Vec<Option<usize>> {
    let offsets = prefix_offsets(elem_counts.iter().copied());
    let nb = elem_counts.len();
    let mut owner = vec![None; volume.positions_m.len()];
    for (elem, tet) in volume.tet_corners.iter().enumerate() {
        let body = offsets.partition_point(|&o| o <= elem).saturating_sub(1);
        if body < nb {
            for &v in tet {
                if let Some(slot) = owner.get_mut(v as usize) {
                    *slot = Some(body);
                }
            }
        }
    }
    owner
}

/// Evaluates the three nodal fatigue fields over `von_mises`, using each node's owning body curve
/// when `node_bodies` is provided (multi-body) or `curves[0]` for a single body.
fn fields_per_node(von_mises: &[f32], node_bodies: Option<&[Option<usize>]>, curves: &[Curve]) -> [(&'static str, Vec<f32>); 3] {
    let mut log_life = Vec::with_capacity(von_mises.len());
    let mut damage = Vec::with_capacity(von_mises.len());
    let mut sf = Vec::with_capacity(von_mises.len());
    for (i, &vm) in von_mises.iter().enumerate() {
        let curve = match node_bodies {
            Some(owners) => owners.get(i).copied().flatten().and_then(|b| curves.get(b)),
            None => curves.first(),
        };
        let p = curve.map_or_else(Point::unloaded, |c| c.evaluate(f64::from(vm)));
        log_life.push(p.log_life as f32);
        damage.push(p.damage as f32);
        sf.push(p.sf as f32);
    }
    [(FIELD_FATIGUE_LOG_LIFE, log_life), (FIELD_FATIGUE_DAMAGE, damage), (FIELD_FATIGUE_SF, sf)]
}

/// Adds the fatigue fields to the final static frame of the surface field, to the volume
/// section-cut field, and to the volumetric VTU export (when present), and populates
/// [`WireFatigueSummary`] (evaluating each body with its own material before aggregating).
pub fn apply(job: &WireJob, cfg: &WireFatigueConfig, out: &mut SolveOutput) -> Result<(), WorkerError> {
    let specs = body_specs(job, out)?;
    let is_multi = specs.len() > 1;
    if cfg.mean_stress == WireMeanStressCorrection::Soderberg {
        let missing: Vec<(&str, &str)> = specs
            .iter()
            .filter(|b| b.max_vm.is_finite() && b.max_vm > 0.0 && b.yield_pa.is_none())
            .map(|b| (b.name.as_str(), b.material_name.as_str()))
            .collect();
        if !missing.is_empty() {
            for (body_name, mat_name) in missing {
                let target = if is_multi { format!("stressed body '{body_name}' (material '{mat_name}')") } else { format!("material '{mat_name}'") };
                out.summary.warnings.push(format!(
                    "Fatigue results withheld: Soderberg mean-stress correction requires a positive yield strength on {target}; assign a yield \
strength or use Goodman, Gerber or None"
                ));
            }
            return Ok(());
        }
    }

    let curves: Vec<Curve> = specs.iter().map(|b| Curve::new(cfg, b.yield_pa)).collect();
    let surface_owners = is_multi.then(|| {
        let face_counts: Vec<usize> = specs.iter().map(|b| b.face_count).collect();
        surface_node_bodies(&out.surface_field, &face_counts)
    });
    // A nonlinear study's final state is its last frame; every other study has one static frame.
    let frame = if job.analysis.is_nonlinear() { out.surface_field.frames.last_mut() } else { out.surface_field.frames.first_mut() };
    let frame = frame.ok_or_else(|| WorkerError::Internal("the solve produced no result frame for the fatigue evaluation".into()))?;
    let von_mises = frame
        .fields
        .iter()
        .find(|f| f.name == crate::volume_field::VON_MISES && f.location == FieldLocation::Node)
        .map(|f| f.values.clone())
        .ok_or_else(|| WorkerError::Internal("the result frame has no nodal von Mises stress for the fatigue evaluation".into()))?;
    for (name, values) in fields_per_node(&von_mises, surface_owners.as_deref(), &curves) {
        frame.fields.push(scalar_field(name, unit(name), FieldLocation::Node, values));
    }

    if let Some(volume) = out.volume_field.as_mut() {
        let vm = volume.field(crate::volume_field::VON_MISES).map(|f| f.values.clone());
        if let Some(vm) = vm {
            let vol_owners = is_multi.then(|| {
                let elem_counts: Vec<usize> = specs.iter().map(|b| b.elem_count).collect();
                volume_field_node_bodies(volume, &elem_counts)
            });
            for (name, values) in fields_per_node(&vm, vol_owners.as_deref(), &curves) {
                volume.fields.push(WireVolumeScalar { name: name.to_string(), values });
            }
        }
    }

    let mut evaluated = Vec::with_capacity(specs.len());
    let mut body_results = Vec::with_capacity(if is_multi { specs.len() } else { 0 });
    for (spec, curve) in specs.iter().zip(&curves) {
        let max_vm = if spec.max_vm.is_finite() { spec.max_vm.max(0.0) } else { 0.0 };
        let pt = curve.evaluate(max_vm);
        evaluated.push(pt);
        if is_multi {
            body_results.push(WireFatigueBodySummary {
                body_name: spec.name.clone(),
                max_von_mises_pa: max_vm,
                max_stress_amplitude_pa: (0.5 * (1.0 - cfg.load_ratio) * max_vm).max(0.0),
                min_cycles: if pt.infinite { INFINITE_LIFE } else { pt.life },
                max_damage: pt.damage,
                min_safety_factor: pt.sf,
                endurance_safety_factor: Some(pt.endurance_sf),
                yield_pa: spec.yield_pa,
                uts_pa: Some(cfg.ultimate_pa),
            });
        }
    }

    let infinite_life = evaluated.iter().all(|p| p.infinite);
    let min_life_cycles =
        if infinite_life { INFINITE_LIFE } else { evaluated.iter().filter(|p| !p.infinite).map(|p| p.life).fold(f64::INFINITY, f64::min) };
    let max_damage = evaluated.iter().map(|p| p.damage).fold(0.0_f64, f64::max);
    let min_fatigue_sf = evaluated.iter().map(|p| p.sf).fold(MAX_FATIGUE_SF, f64::min);
    let min_endurance_sf = evaluated.iter().map(|p| p.endurance_sf).fold(MAX_FATIGUE_SF, f64::min);
    out.summary.fatigue = Some(WireFatigueSummary {
        load_ratio: cfg.load_ratio,
        mean_stress: cfg.mean_stress,
        // An infinite life is shown as the display cap; a finite one as it is.
        min_life_cycles,
        max_damage,
        min_fatigue_sf,
        design_cycles: cfg.design_cycles,
        infinite_life,
        endurance_safety_factor: Some(min_endurance_sf),
        body_results,
    });
    if max_damage > 1.0 {
        out.summary.warnings.push(format!(
            "Fatigue: the part fails before its design life ({:.3e} cycles): the shortest life is {:.3e} cycles (damage {:.3})",
            cfg.design_cycles, min_life_cycles, max_damage
        ));
    }
    out.summary.warnings.extend(qualification_warnings(cfg, &specs, &evaluated, is_multi));
    Ok(())
}

// ---------------------------------------------------------------- analytical oracles

/// Oracle bar material strengths: `S_ut = 500 MPa`, `S_e = 200 MPa` at `N_e = 10⁶` cycles.
pub const ORACLE_SUT_PA: f64 = 500e6;
pub const ORACLE_SE_PA: f64 = 200e6;

/// Closed-form Basquin life at the equivalent amplitude `sigma_eq` (independent of [`Curve`]).
pub fn basquin_life_exact(sigma_eq: f64, sut: f64, se: f64, ne: f64) -> f64 {
    let b = (se / (0.9 * sut)).ln() / (ne / 1e3).ln();
    1e3 * (sigma_eq / (0.9 * sut)).powf(1.0 / b)
}

/// The oracle fatigue settings with load ratio `r` and mean-stress correction `mean_stress`.
pub fn oracle_config(r: f64, mean_stress: WireMeanStressCorrection) -> WireFatigueConfig {
    WireFatigueConfig {
        load_ratio: r,
        ultimate_pa: ORACLE_SUT_PA,
        endurance_pa: ORACLE_SE_PA,
        endurance_cycles: 1e6,
        design_cycles: 1e6,
        mean_stress,
    }
}

/// The `100 × 10 × 10 mm` axial bar pulled to the uniform stress `sigma_pa`, with fatigue.
pub fn oracle_bar_job(id: &str, sigma_pa: f64, cfg: WireFatigueConfig) -> WireJob {
    let mut job = crate::axial_bar_job();
    job.job_id = id.into();
    job.study_id = id.into();
    // Area 10 × 10 mm = 1e-4 m².
    job.loads = vec![fx_sim_wire::WireLoad::ForceOnFaces {
        name: "Pull".into(),
        face_refs: Vec::new(),
        face_names: vec!["X_MAX".into()],
        force_n: [sigma_pa * 1e-4, 0.0, 0.0],
    }];
    job.fatigue = Some(cfg);
    job
}

/// Gate 12 fatigue oracle: the uniaxial bar's life against the closed-form Basquin line, fully
/// reversed (300 MPa), pulsating with Goodman (300 MPa peak: `σ_eq = 150 / (1 − 150/500)`), and
/// below the endurance limit (100 MPa).
pub fn fatigue_oracle() -> crate::oracles::OracleResult<Vec<crate::oracles::Check>> {
    use crate::oracles::Check;
    let solve = |job: &WireJob| crate::SimBackend::solve(&crate::FieldCraftBackend, job, &mut crate::no_progress());
    let summary_of = |out: &SolveOutput| out.summary.fatigue.clone().ok_or("the solve wrote no fatigue summary");

    // R = -1, σ = 300 MPa: σ_eq = 300 MPa.
    let reversed = solve(&oracle_bar_job("oracle-fatigue-reversed", 300e6, oracle_config(-1.0, WireMeanStressCorrection::Goodman)))?;
    let fr = summary_of(&reversed)?;
    let n_reversed = basquin_life_exact(300e6, ORACLE_SUT_PA, ORACLE_SE_PA, 1e6);
    let frame = reversed.surface_field.frame0().ok_or("no frame 0")?;
    let has_fields = [FIELD_FATIGUE_LOG_LIFE, FIELD_FATIGUE_DAMAGE, FIELD_FATIGUE_SF].iter().all(|n| frame.fields.iter().any(|f| f.name == *n));
    let volume_has_life = reversed.volume_field.as_ref().is_some_and(|v| v.field(FIELD_FATIGUE_LOG_LIFE).is_some());
    let log_life_max = frame.fields.iter().find(|f| f.name == FIELD_FATIGUE_LOG_LIFE).map_or(f64::NAN, |f| f64::from(f.max_val));

    // R = 0, σ_max = 300 MPa: σ_a = σ_m = 150 MPa, Goodman σ_eq = 214.286 MPa.
    let pulsating = solve(&oracle_bar_job("oracle-fatigue-goodman", 300e6, oracle_config(0.0, WireMeanStressCorrection::Goodman)))?;
    let fp = summary_of(&pulsating)?;
    let goodman_eq = 150e6 / (1.0 - 150e6 / ORACLE_SUT_PA);
    let n_goodman = basquin_life_exact(goodman_eq, ORACLE_SUT_PA, ORACLE_SE_PA, 1e6);
    let goodman_sf = 1.0 / (150e6 / ORACLE_SE_PA + 150e6 / ORACLE_SUT_PA);

    // R = -1, σ = 100 MPa: below S_e, infinite life, SF = 200 / 100.
    let endurance = solve(&oracle_bar_job("oracle-fatigue-endurance", 100e6, oracle_config(-1.0, WireMeanStressCorrection::Goodman)))?;
    let fe = summary_of(&endurance)?;

    let flag = |b: bool| if b { 1.0 } else { 0.0 };
    Ok(vec![
        Check::new("R=-1 σ=300 MPa life (cycles) vs Basquin", fr.min_life_cycles, n_reversed, 1e-3),
        Check::new("R=-1 σ=300 MPa damage vs N_design/N", fr.max_damage, 1e6 / n_reversed, 1e-3),
        Check::new("R=-1 σ=300 MPa finite life (1 = finite)", flag(!fr.infinite_life && fr.max_damage > 1.0), 1.0, 0.0),
        Check::new("R=-1 σ=300 MPa fatigue SF vs S_e/σ", fr.min_fatigue_sf, 200.0 / 300.0, 1e-3),
        Check::new("FXSF + FXVF carry the fatigue fields (1 = yes)", flag(has_fields && volume_has_life), 1.0, 0.0),
        Check::new("surface max log10(N) vs log10(Basquin life)", log_life_max, n_reversed.log10(), 1e-3),
        Check::new("R=0 Goodman σ_eq=214.286 MPa life (cycles)", fp.min_life_cycles, n_goodman, 1e-3),
        Check::new("R=0 Goodman proportional fatigue SF", fp.min_fatigue_sf, goodman_sf, 1e-3),
        Check::new("R=-1 σ=100 MPa infinite life (cycles)", fe.min_life_cycles, INFINITE_LIFE, 0.0),
        Check::new("R=-1 σ=100 MPa infinite (1 = yes)", flag(fe.infinite_life), 1.0, 0.0),
        Check::new("R=-1 σ=100 MPa fatigue SF vs 200/100", fe.min_fatigue_sf, 2.0, 1e-3),
    ])
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    fn curve(r: f64, m: WireMeanStressCorrection, yield_pa: Option<f64>) -> Curve {
        Curve::new(&oracle_config(r, m), yield_pa)
    }

    #[test]
    fn basquin_line_passes_through_its_anchors() {
        let c = curve(-1.0, WireMeanStressCorrection::None, None);
        // Just above S_e the life approaches N_e; just below 0.9 S_ut it approaches 10³.
        assert!((c.life(ORACLE_SE_PA * (1.0 + 1e-9)) / 1e6 - 1.0).abs() < 1e-6);
        assert!((c.life(450e6 * (1.0 - 1e-9)) / 1e3 - 1.0).abs() < 1e-6);
        assert_eq!(c.life(ORACLE_SE_PA), f64::INFINITY);
        assert_eq!(c.life(450e6), 1.0);
        assert_eq!(c.life(f64::NAN), 1.0);
        let n = c.life(300e6);
        assert!((n / basquin_life_exact(300e6, ORACLE_SUT_PA, ORACLE_SE_PA, 1e6) - 1.0).abs() < 1e-12);
        assert!((n - 31_623.0).abs() / 31_623.0 < 1e-3, "life at 300 MPa {n}");
    }

    #[test]
    fn mean_stress_corrections_match_their_formulas() {
        // R = 0, σ_max = 300 MPa: σ_a = σ_m = 150 MPa.
        let at = |m, y| curve(0.0, m, y).sigma_eq(300e6);
        assert!((at(WireMeanStressCorrection::None, None) - 150e6).abs() < 1e-3);
        assert!((at(WireMeanStressCorrection::Goodman, None) - 150e6 / 0.7).abs() < 1e-3);
        assert!((at(WireMeanStressCorrection::Gerber, None) - 150e6 / (1.0 - 0.09)).abs() < 1e-3);
        assert!((at(WireMeanStressCorrection::Soderberg, Some(250e6)) - 150e6 / (1.0 - 0.6)).abs() < 1e-3);
        // Soderberg without a yield stress falls back to S_ut (= Goodman).
        assert!((at(WireMeanStressCorrection::Soderberg, None) - 150e6 / 0.7).abs() < 1e-3);
        // A compressive mean (R = -2: σ_m = -σ_max/2) is not credited.
        let c = curve(-2.0, WireMeanStressCorrection::Goodman, None);
        assert!((c.sigma_eq(100e6) - 150e6).abs() < 1e-3);
        // A mean at S_ut holds the denominator at 1e-6 instead of dividing by zero.
        let c = curve(0.99, WireMeanStressCorrection::Goodman, None);
        assert!(c.sigma_eq(1e12).is_finite());
    }

    #[test]
    fn evaluate_clamps_every_output() {
        let c = curve(-1.0, WireMeanStressCorrection::Goodman, None);
        for s in [0.0, -5.0, 1.0, 1e3, 199e6, 200e6, 300e6, 449e6, 450e6, 1e12, f64::INFINITY, f64::NAN] {
            let p = c.evaluate(s);
            assert!((0.0..=9.0).contains(&p.log_life), "{s}: {p:?}");
            assert!((0.0..=MAX_DAMAGE).contains(&p.damage), "{s}: {p:?}");
            assert!((0.0..=MAX_FATIGUE_SF).contains(&p.sf), "{s}: {p:?}");
            assert!(p.life >= 1.0, "{s}: {p:?}");
            assert_eq!(p.infinite, p.life == f64::INFINITY, "{s}: {p:?}");
        }
        // Zero stress: infinite life (shown as log10 N = 9), no damage, SF capped at 15.
        let p = c.evaluate(0.0);
        assert_eq!((p.life, p.infinite, p.log_life, p.sf, p.damage), (f64::INFINITY, true, 9.0, MAX_FATIGUE_SF, 0.0));
    }

    #[test]
    fn hostile_settings_are_refused() {
        let ok = oracle_config(-1.0, WireMeanStressCorrection::Goodman);
        assert!(validate(&ok).is_ok());
        // An endurance limit above 0.9 S_ut is valid: every stress above it is a one-cycle life.
        let flat = WireFatigueConfig { endurance_pa: 480e6, ..ok.clone() };
        assert!(validate(&flat).is_ok());
        let c = Curve::new(&flat, None);
        assert_eq!((c.life(470e6), c.life(490e6)), (f64::INFINITY, 1.0));
        let cases: Vec<(&str, WireFatigueConfig)> = vec![
            ("R NaN", WireFatigueConfig { load_ratio: f64::NAN, ..ok.clone() }),
            ("R 1", WireFatigueConfig { load_ratio: 1.0, ..ok.clone() }),
            ("R -3", WireFatigueConfig { load_ratio: -3.0, ..ok.clone() }),
            ("Sut 0", WireFatigueConfig { ultimate_pa: 0.0, ..ok.clone() }),
            ("Sut inf", WireFatigueConfig { ultimate_pa: f64::INFINITY, ..ok.clone() }),
            ("Se 0", WireFatigueConfig { endurance_pa: 0.0, ..ok.clone() }),
            ("Se > Sut", WireFatigueConfig { endurance_pa: 600e6, ..ok.clone() }),
            ("Ne 1000", WireFatigueConfig { endurance_cycles: 1e3, ..ok.clone() }),
            ("Ne NaN", WireFatigueConfig { endurance_cycles: f64::NAN, ..ok.clone() }),
            ("design 0", WireFatigueConfig { design_cycles: 0.0, ..ok.clone() }),
            ("design inf", WireFatigueConfig { design_cycles: f64::INFINITY, ..ok.clone() }),
        ];
        for (what, cfg) in cases {
            let err = validate(&cfg).expect_err(what);
            assert!(matches!(err, WorkerError::InvalidInput { .. }), "{what}: {err}");
        }
    }

    #[test]
    fn gate_12_fatigue_oracle_passes() {
        let checks = fatigue_oracle().expect("fatigue oracle runs");
        for c in &checks {
            println!("{}", c.line());
        }
        assert!(checks.iter().all(crate::oracles::Check::passes));
    }

    #[test]
    fn fatigue_on_a_modal_study_is_ignored_with_a_warning() {
        let mut job = crate::modal::cantilever_modal_job();
        job.fatigue = Some(oracle_config(-1.0, WireMeanStressCorrection::Goodman));
        let out = crate::SimBackend::solve(&crate::FieldCraftBackend, &job, &mut crate::no_progress()).expect("modal solves");
        assert!(out.summary.fatigue.is_none());
        assert!(out.summary.warnings.iter().any(|w| w.contains("Fatigue settings do not act")));
    }

    #[test]
    fn invalid_fatigue_settings_fail_before_meshing() {
        let mut job = oracle_bar_job("bad-fatigue", 100e6, oracle_config(-1.0, WireMeanStressCorrection::Goodman));
        if let Some(cfg) = job.fatigue.as_mut() {
            cfg.endurance_pa = -1.0;
        }
        let mut stages = Vec::new();
        let err = crate::SimBackend::solve(&crate::FieldCraftBackend, &job, &mut |s, _, _| stages.push(s)).err().expect("refused");
        assert!(matches!(err, WorkerError::InvalidInput { .. }));
        assert!(stages.is_empty(), "no stage ran: {stages:?}");
    }

    /// Below the endurance limit the life is infinite whatever the design life: a design life
    /// beyond the 10⁹-cycle display cap once divided by that cap, giving damage 2 and a failure
    /// warning next to `infinite_life`.
    #[test]
    fn an_infinite_life_has_no_damage_even_past_the_display_cap() {
        let cfg = WireFatigueConfig { design_cycles: 2e9, ..oracle_config(-1.0, WireMeanStressCorrection::Goodman) };
        // 100 MPa < S_e = 200 MPa.
        let out =
            crate::SimBackend::solve(&crate::FieldCraftBackend, &oracle_bar_job("inf-2e9", 100e6, cfg), &mut crate::no_progress()).expect("solves");
        let f = out.summary.fatigue.expect("fatigue summary");
        assert!(f.infinite_life, "{f:?}");
        assert_eq!(f.max_damage, 0.0, "{f:?}");
        assert_eq!(f.min_life_cycles, INFINITE_LIFE, "shown at the display cap: {f:?}");
        assert!(!out.summary.warnings.iter().any(|w| w.contains("Fatigue")), "{:?}", out.summary.warnings);
        let frame = out.surface_field.frame0().expect("frame 0");
        let damage = frame.fields.iter().find(|x| x.name == FIELD_FATIGUE_DAMAGE).expect("damage field");
        assert!(damage.values.iter().all(|&d| d == 0.0), "every node is below S_e");
        let log_life = frame.fields.iter().find(|x| x.name == FIELD_FATIGUE_LOG_LIFE).expect("log-life field");
        assert!(log_life.values.iter().all(|&v| v == 9.0));
    }

    /// Just above the endurance limit the life is long but finite: it is reported as computed and
    /// counts as damage. With the knee at `N_e = 5·10⁹` cycles (beyond the display cap) the life
    /// at `S_e (1 + 10⁻⁶)` is `N_e (1 + 10⁻⁶)^(1/b)`, a little under `N_e`, so a `2·10⁹`-cycle
    /// design life is safe (`D = 2·10⁹ / N ≈ 0.4`) and not infinite.
    #[test]
    fn a_long_finite_life_just_above_the_limit_is_not_infinite() {
        let cfg = WireFatigueConfig { endurance_cycles: 5e9, design_cycles: 2e9, ..oracle_config(-1.0, WireMeanStressCorrection::None) };
        let c = Curve::new(&cfg, None);
        let sigma = ORACLE_SE_PA * (1.0 + 1e-6);
        let p = c.evaluate(sigma);
        let expected = 5e9 * (1.0f64 + 1e-6).powf(1.0 / c.basquin_b());
        assert!(!p.infinite, "{p:?}");
        assert!((p.life / expected - 1.0).abs() < 1e-9, "{p:?} vs {expected}");
        assert!(p.life > INFINITE_LIFE && p.life < 5e9, "{p:?}");
        assert!((p.damage - 2e9 / expected).abs() < 1e-9, "{p:?}");

        // The same through a solve, with the oracle's knee (N_e = 10⁶): the life is just under
        // 10⁶ cycles, so a 2·10⁹-cycle design life fails (D ≈ 2000) and says so.
        let cfg = WireFatigueConfig { design_cycles: 2e9, ..oracle_config(-1.0, WireMeanStressCorrection::None) };
        let out = crate::SimBackend::solve(&crate::FieldCraftBackend, &oracle_bar_job("finite-2e9", 201e6, cfg), &mut crate::no_progress())
            .expect("solves");
        let f = out.summary.fatigue.expect("fatigue summary");
        assert!(!f.infinite_life, "{f:?}");
        assert!(f.min_life_cycles < 1e6 && f.max_damage > 1e3, "{f:?}");
        assert!(out.summary.warnings.iter().any(|w| w.contains("fails before its design life")), "{:?}", out.summary.warnings);
    }

    #[test]
    fn nonlinear_fatigue_goes_on_the_final_frame() {
        let mut job = crate::nonlinear::plastic_bar_job();
        job.fatigue = Some(oracle_config(-1.0, WireMeanStressCorrection::None));
        let out = crate::SimBackend::solve(&crate::FieldCraftBackend, &job, &mut crate::no_progress()).expect("nonlinear solves");
        let last = out.surface_field.frames.last().expect("frames");
        assert!(last.fields.iter().any(|f| f.name == FIELD_FATIGUE_LOG_LIFE));
        if out.surface_field.frames.len() > 1 {
            let first = out.surface_field.frames.first().expect("frames");
            assert!(!first.fields.iter().any(|f| f.name == FIELD_FATIGUE_LOG_LIFE));
        }
        assert!(out.summary.fatigue.is_some());
    }

    #[test]
    fn design_life_1e4_safety_factor_matches_passing_life_and_separates_endurance_margin() {
        let cfg = WireFatigueConfig { design_cycles: 1e4, ..oracle_config(-1.0, WireMeanStressCorrection::Goodman) };
        let mut job = oracle_bar_job("fat-design-1e4", 250e6, cfg);
        job.export_volume_vtu = true;
        let out = crate::SimBackend::solve(&crate::FieldCraftBackend, &job, &mut crate::no_progress()).expect("solves");
        let f = out.summary.fatigue.as_ref().expect("fatigue summary");
        let expected_life = basquin_life_exact(250e6, ORACLE_SUT_PA, ORACLE_SE_PA, 1e6);
        let expected_damage = 1e4 / expected_life;
        let c = Curve::new(&WireFatigueConfig { design_cycles: 1e4, ..oracle_config(-1.0, WireMeanStressCorrection::Goodman) }, Some(250e6));
        let expected_sf = c.allowable_stress_at_cycles(1e4) / 250e6;

        assert!(!f.infinite_life, "{f:?}");
        assert!((f.min_life_cycles - expected_life).abs() / expected_life < 1e-3, "life: {f:?}");
        assert!(f.min_life_cycles > 1e4, "{f:?}");
        assert!((f.max_damage - expected_damage).abs() < 1e-3, "damage: {f:?}");
        assert!(f.max_damage < 1.0, "{f:?}");
        assert!(f.min_fatigue_sf > 1.0, "design-life SF must pass (> 1.0) when life > design_cycles: {f:?}");
        assert!((f.min_fatigue_sf - expected_sf).abs() < 1e-3, "expected {expected_sf}, got {}", f.min_fatigue_sf);
        let end_sf = f.endurance_safety_factor.expect("endurance SF");
        assert!((end_sf - 0.8).abs() < 1e-3, "expected endurance SF ≈ 0.80, got {end_sf}");
        assert!(!out.summary.warnings.iter().any(|w| w.contains("fails before its design life")), "{:?}", out.summary.warnings);

        // Volume VTU also carries all three fatigue point arrays aligned with surface fields (once each).
        let vtu_xml = out.volume_vtu.as_deref().and_then(|b| std::str::from_utf8(b).ok()).expect("ASCII volume VTU");
        let log_attr = format!("Name=\"{}\"", crate::vtu::VTU_FATIGUE_LOG_LIFE);
        let dmg_attr = format!("Name=\"{}\"", crate::vtu::VTU_FATIGUE_DAMAGE);
        let sf_attr = format!("Name=\"{}\"", crate::vtu::VTU_FATIGUE_SF);
        assert_eq!(vtu_xml.matches(&log_attr).count(), 1, "expected 1 {log_attr}");
        assert_eq!(vtu_xml.matches(&dmg_attr).count(), 1, "expected 1 {dmg_attr}");
        assert_eq!(vtu_xml.matches(&sf_attr).count(), 1, "expected 1 {sf_attr}");
    }

    #[test]
    fn proportional_load_scaling_matches_goodman_soderberg_and_gerber_at_r08() {
        // σ_max = 200 MPa, R = 0.8 => σ_a = 20 MPa, σ_m = 180 MPa; S_e = 200 MPa, S_ut = 500 MPa, S_y = 250 MPa.
        let goodman_expected = 1.0 / (20e6 / 200e6 + 180e6 / 500e6); // 2.173913...
        let soderberg_expected = 1.0 / (20e6 / 200e6 + 180e6 / 250e6); // 1.219512...
        // Gerber quadratic: (SF * 20/200) + (SF * 180/500)^2 = 1.
        let gerber_a = (180e6_f64 / 500e6).powi(2);
        let gerber_b = 20e6_f64 / 200e6;
        let gerber_expected = (-gerber_b + (gerber_b * gerber_b + 4.0 * gerber_a).sqrt()) / (2.0 * gerber_a);

        // Unit curve checks.
        let cg = Curve::new(&oracle_config(0.8, WireMeanStressCorrection::Goodman), Some(250e6));
        let cs = Curve::new(&oracle_config(0.8, WireMeanStressCorrection::Soderberg), Some(250e6));
        let cgb = Curve::new(&oracle_config(0.8, WireMeanStressCorrection::Gerber), Some(250e6));
        assert!((cg.evaluate(200e6).sf - goodman_expected).abs() < 1e-9);
        assert!((cs.evaluate(200e6).sf - soderberg_expected).abs() < 1e-9);
        assert!((cgb.evaluate(200e6).sf - gerber_expected).abs() < 1e-9);
        let gerber_sf = cgb.evaluate(200e6).sf;
        assert!(((gerber_sf * gerber_b) + (gerber_sf * 180e6 / 500e6).powi(2) - 1.0).abs() < 1e-12);

        // Full FEA solves for Goodman & Soderberg at R = 0.8.
        let out_g = crate::SimBackend::solve(
            &crate::FieldCraftBackend,
            &oracle_bar_job("goodman-r08", 200e6, oracle_config(0.8, WireMeanStressCorrection::Goodman)),
            &mut crate::no_progress(),
        )
        .expect("Goodman solves");
        let fg = out_g.summary.fatigue.as_ref().expect("Goodman fatigue");
        assert!(fg.infinite_life && fg.max_damage == 0.0);
        assert!((fg.min_fatigue_sf - goodman_expected).abs() < 1e-3, "Goodman R=0.8 expected {goodman_expected}, got {}", fg.min_fatigue_sf);

        let out_s = crate::SimBackend::solve(
            &crate::FieldCraftBackend,
            &oracle_bar_job("soderberg-r08", 200e6, oracle_config(0.8, WireMeanStressCorrection::Soderberg)),
            &mut crate::no_progress(),
        )
        .expect("Soderberg solves");
        let fs = out_s.summary.fatigue.as_ref().expect("Soderberg fatigue");
        assert!(fs.infinite_life && fs.max_damage == 0.0);
        assert!((fs.min_fatigue_sf - soderberg_expected).abs() < 1e-3, "Soderberg R=0.8 expected {soderberg_expected}, got {}", fs.min_fatigue_sf);
    }

    fn steel_and_spacer_job(steel_first: bool, spacer_yield_pa: Option<f64>, spacer_load_n: Option<f64>) -> WireJob {
        let steel_mat = crate::steel_no_poisson(); // E = 200 GPa, ν = 0, Sy = 250 MPa
        let soft_mat = fx_sim_wire::WireMaterial {
            name: "SoftPolymer".into(),
            young_pa: 2e9,
            poisson: 0.3,
            density_kg_m3: Some(1200.0),
            yield_pa: spacer_yield_pa,
            conductivity_w_m_k: None,
            thermal_expansion_1_k: None,
            reference_temp_c: None,
            hardening_modulus_pa: None,
            specific_heat_j_kg_k: None,
        };
        let steel_body = crate::tied::box_body("SteelBar", [100.0, 10.0, 10.0], [0.0, 0.0, 0.0], steel_mat, None);
        let spacer_body = crate::tied::box_body("SoftSpacer", [20.0, 10.0, 10.0], [0.0, 30.0, 0.0], soft_mat, None);
        let (bodies, steel_idx, spacer_idx) =
            if steel_first { (vec![steel_body, spacer_body], 0u32, 1u32) } else { (vec![spacer_body, steel_body], 1u32, 0u32) };
        let constraints = vec![
            fx_sim_wire::WireConstraint::Fixed {
                name: "FixSteel".into(),
                face_names: Vec::new(),
                face_refs: vec![crate::tied::face(steel_idx, "X_MIN")],
            },
            fx_sim_wire::WireConstraint::Fixed {
                name: "FixSoft".into(),
                face_names: Vec::new(),
                face_refs: vec![crate::tied::face(spacer_idx, "X_MIN")],
            },
        ];
        // 15 kN over 10 x 10 mm = 150 MPa uniform axial stress on SteelBar.
        let mut loads = vec![fx_sim_wire::WireLoad::ForceOnFaces {
            name: "PullSteel".into(),
            face_names: Vec::new(),
            face_refs: vec![crate::tied::face(steel_idx, "X_MAX")],
            force_n: [15_000.0, 0.0, 0.0],
        }];
        if let Some(f_n) = spacer_load_n {
            loads.push(fx_sim_wire::WireLoad::ForceOnFaces {
                name: "PullSoft".into(),
                face_names: Vec::new(),
                face_refs: vec![crate::tied::face(spacer_idx, "X_MAX")],
                force_n: [f_n, 0.0, 0.0],
            });
        }
        let mut job = crate::tied::assembly_job("mb-soderberg", bodies, Vec::new(), 0.01, constraints, loads);
        job.fatigue = Some(oracle_config(0.0, WireMeanStressCorrection::Soderberg));
        job.export_volume_vtu = true;
        job
    }

    #[test]
    fn multibody_soderberg_uses_each_bodys_own_yield_in_either_body_order() {
        // Steel (Sy = 250 MPa) at 150 MPa, R = 0 => σ_a = σ_m = 75 MPa.
        // Soderberg equivalent stress = 75 / (1 - 75/250) = 107.142857 MPa < S_e = 200 MPa -> infinite life!
        // Proportional SF = 1 / (75/200 + 75/250) = 1 / 0.675 = 1.481481...
        let expected_eq: f64 = 75e6 / (1.0 - 75e6 / 250e6);
        assert!((expected_eq - 107.142_857e6).abs() < 1e3);
        let expected_sf = 1.0 / (75e6 / 200e6 + 75e6 / 250e6);

        let steel_curve = Curve::new(&oracle_config(0.0, WireMeanStressCorrection::Soderberg), Some(250e6));
        assert!((steel_curve.sigma_eq(150e6) - expected_eq).abs() < 1e-3);

        for steel_first in [true, false] {
            let job = steel_and_spacer_job(steel_first, Some(30e6), None);
            let out = crate::SimBackend::solve(&crate::FieldCraftBackend, &job, &mut crate::no_progress()).expect("multi-body solves");
            let f = out.summary.fatigue.as_ref().expect("fatigue summary");
            assert!(f.infinite_life, "steel_first={steel_first}: unloaded 30 MPa spacer must not cause failure: {f:?}");
            assert_eq!(f.max_damage, 0.0, "steel_first={steel_first}: {f:?}");
            assert_eq!(f.min_life_cycles, INFINITE_LIFE, "steel_first={steel_first}: {f:?}");
            assert!((f.min_fatigue_sf - expected_sf).abs() < 1e-3, "steel_first={steel_first}: expected {expected_sf}, got {}", f.min_fatigue_sf);
            assert!(
                (f.endurance_safety_factor.expect("endurance SF") - expected_sf).abs() < 1e-3,
                "steel_first={steel_first}: {:?}",
                f.endurance_safety_factor
            );
            assert!(!out.summary.warnings.iter().any(|w| w.contains("Fatigue")), "{:?}", out.summary.warnings);

            // Both bodies reported in body_results with their own materials and margins.
            assert_eq!(f.body_results.len(), 2, "steel_first={steel_first}: {:?}", f.body_results);
            let steel = f.body_results.iter().find(|b| b.body_name == "SteelBar").expect("SteelBar");
            let spacer = f.body_results.iter().find(|b| b.body_name == "SoftSpacer").expect("SoftSpacer");
            assert_eq!(steel.yield_pa, Some(250e6));
            assert_eq!(steel.uts_pa, Some(ORACLE_SUT_PA));
            assert!((steel.max_von_mises_pa - 150e6).abs() / 150e6 < 1e-3, "{steel:?}");
            assert!((steel.max_stress_amplitude_pa - 75e6).abs() / 75e6 < 1e-3, "{steel:?}");
            assert_eq!(steel.min_cycles, INFINITE_LIFE);
            assert_eq!(steel.max_damage, 0.0);
            assert!((steel.min_safety_factor - expected_sf).abs() < 1e-3, "{steel:?}");
            assert_eq!(spacer.yield_pa, Some(30e6));
            assert_eq!(spacer.uts_pa, Some(ORACLE_SUT_PA));
            assert_eq!(spacer.max_von_mises_pa, 0.0);
            assert_eq!(spacer.min_cycles, INFINITE_LIFE);
            assert_eq!(spacer.max_damage, 0.0);
            assert_eq!(spacer.min_safety_factor, MAX_FATIGUE_SF);

            // Surface, FXVF and volume VTU all carry per-body fatigue fields with no false failure.
            let frame0 = out.surface_field.frame0().expect("frame 0");
            let surf_dmg = frame0.fields.iter().find(|x| x.name == FIELD_FATIGUE_DAMAGE).expect("surface damage");
            assert!(surf_dmg.values.iter().all(|&d| d == 0.0), "steel_first={steel_first}: surface damage non-zero");
            let surf_sf = frame0.fields.iter().find(|x| x.name == FIELD_FATIGUE_SF).expect("surface sf");
            assert!((f64::from(surf_sf.min_val) - expected_sf).abs() < 1e-2, "steel_first={steel_first}: surf min sf {}", surf_sf.min_val);
            let vol_dmg = out.volume_field.as_ref().and_then(|v| v.field(FIELD_FATIGUE_DAMAGE)).expect("FXVF damage");
            assert!(vol_dmg.values.iter().all(|&d| d == 0.0), "steel_first={steel_first}: FXVF damage non-zero");
            let vtu_xml = out.volume_vtu.as_deref().and_then(|b| std::str::from_utf8(b).ok()).expect("ASCII volume VTU");
            assert_eq!(vtu_xml.matches(&format!("Name=\"{}\"", crate::vtu::VTU_FATIGUE_LOG_LIFE)).count(), 1);
            assert_eq!(vtu_xml.matches(&format!("Name=\"{}\"", crate::vtu::VTU_FATIGUE_DAMAGE)).count(), 1);
            assert_eq!(vtu_xml.matches(&format!("Name=\"{}\"", crate::vtu::VTU_FATIGUE_SF)).count(), 1);
        }
    }

    #[test]
    fn soderberg_withholds_when_stressed_body_lacks_yield_but_allows_unloaded_missing_yield() {
        // Unloaded spacer without yield_pa does not prevent SteelBar Soderberg fatigue.
        let unloaded = steel_and_spacer_job(true, None, None);
        let out_ok = crate::SimBackend::solve(&crate::FieldCraftBackend, &unloaded, &mut crate::no_progress()).expect("solves");
        let f_ok = out_ok.summary.fatigue.as_ref().expect("fatigue present when missing-yield body is unloaded");
        assert!(f_ok.infinite_life && f_ok.max_damage == 0.0);
        let spacer = f_ok.body_results.iter().find(|b| b.body_name == "SoftSpacer").expect("SoftSpacer");
        assert_eq!(spacer.yield_pa, None);

        // Stressed spacer without yield_pa withholds Soderberg fatigue cleanly with a warning.
        let stressed = steel_and_spacer_job(true, None, Some(5_000.0));
        let out_wh = crate::SimBackend::solve(&crate::FieldCraftBackend, &stressed, &mut crate::no_progress()).expect("solves");
        assert!(out_wh.summary.fatigue.is_none(), "must withhold fatigue when stressed body lacks yield for Soderberg");
        assert!(
            out_wh.summary.warnings.iter().any(|w| w.contains("SoftSpacer") && w.contains("yield strength")),
            "expected warning naming SoftSpacer: {:?}",
            out_wh.summary.warnings
        );
        let wh_vtu = out_wh.volume_vtu.as_deref().and_then(|b| std::str::from_utf8(b).ok()).expect("ASCII volume VTU");
        assert!(!wh_vtu.contains(crate::vtu::VTU_FATIGUE_LOG_LIFE), "withheld fatigue must not write volume VTU fatigue arrays");
    }

    #[test]
    fn volume_fatigue_arrays_and_vtu_append_helper_respect_per_body_materials() {
        let cfg = oracle_config(0.0, WireMeanStressCorrection::Soderberg);
        let job = steel_and_spacer_job(true, Some(30e6), None);
        let vm = [150e6, 150e6, 0.0, 0.0];
        let arrays = volume_fatigue_arrays(&job, &cfg, &vm, &[2, 2]).expect("ok").expect("present");
        let expected_sf = 1.0 / (75e6 / 200e6 + 75e6 / 250e6);
        assert!((arrays.safety_factor[0] - expected_sf).abs() < 1e-9);
        assert_eq!(arrays.safety_factor[2], MAX_FATIGUE_SF);
        assert_eq!(arrays.damage, vec![0.0; 4]);

        let sample_vtu = "<VTKFile><UnstructuredGrid><Piece NumberOfPoints=\"4\" NumberOfCells=\"1\">\n      <PointData>\n      </PointData>\n    </Piece></UnstructuredGrid></VTKFile>\n";
        let with_fat = append_fatigue_to_vtu(sample_vtu, &arrays).expect("append");
        assert!(with_fat.contains(&format!("Name=\"{}\"", crate::vtu::VTU_FATIGUE_LOG_LIFE)));
        assert!(with_fat.contains(&format!("Name=\"{}\"", crate::vtu::VTU_FATIGUE_DAMAGE)));
        assert!(with_fat.contains(&format!("Name=\"{}\"", crate::vtu::VTU_FATIGUE_SF)));
        // Idempotent on second call.
        assert_eq!(append_fatigue_to_vtu(&with_fat, &arrays).expect("idempotent"), with_fat);

        // Withholds (returns Ok(None)) if a stressed body lacks yield under Soderberg.
        let no_yield = steel_and_spacer_job(true, None, None);
        assert_eq!(volume_fatigue_arrays(&no_yield, &cfg, &[150e6, 150e6, 20e6, 0.0], &[2, 2]).expect("ok"), None);
    }

    #[test]
    fn low_cycle_design_life_and_cutoff_emit_explicit_model_limit_warnings() {
        let cfg = WireFatigueConfig { design_cycles: 500.0, ..oracle_config(-1.0, WireMeanStressCorrection::Goodman) };
        let mut below = oracle_bar_job("fat-lowcycle-449", 449e6, cfg.clone());
        below.material.yield_pa = Some(500e6);
        let out_449 = crate::SimBackend::solve(&crate::FieldCraftBackend, &below, &mut crate::no_progress()).expect("449 MPa solves");
        let f_449 = out_449.summary.fatigue.as_ref().expect("449 MPa fatigue");
        assert!(f_449.min_life_cycles > 1_000.0 && f_449.min_life_cycles < 1_050.0, "{f_449:?}");
        assert!(f_449.max_damage < 1.0 && f_449.min_fatigue_sf > 1.0, "{f_449:?}");
        assert!(
            out_449.summary.warnings.iter().any(|w| w.contains("low-cycle limit") && w.contains("strain-life")),
            "expected low-cycle design-life warning: {:?}",
            out_449.summary.warnings
        );
        assert!(
            !out_449.summary.warnings.iter().any(|w| w.contains("low-cycle cutoff")),
            "449 MPa < 450 MPa must not warn about 0.9 Sut cutoff: {:?}",
            out_449.summary.warnings
        );

        let mut at_cutoff = oracle_bar_job("fat-lowcycle-450", 450e6, cfg);
        at_cutoff.material.yield_pa = Some(500e6);
        let out_450 = crate::SimBackend::solve(&crate::FieldCraftBackend, &at_cutoff, &mut crate::no_progress()).expect("450 MPa solves");
        let f_450 = out_450.summary.fatigue.as_ref().expect("450 MPa fatigue");
        assert_eq!(f_450.min_life_cycles, 1.0, "1-cycle model cutoff preserved: {f_450:?}");
        assert!(
            out_450.summary.warnings.iter().any(|w| w.contains("low-cycle limit") && w.contains("strain-life")),
            "expected low-cycle design-life warning: {:?}",
            out_450.summary.warnings
        );
        assert!(
            out_450.summary.warnings.iter().any(|w| w.contains("0.9 S_ut low-cycle cutoff") && w.contains("1-cycle model limit")),
            "expected low-cycle cutoff warning: {:?}",
            out_450.summary.warnings
        );
        assert!(
            !out_450.summary.warnings.iter().any(|w| w.contains("static yield strength")),
            "450 MPa < 500 MPa yield must not warn about static yielding: {:?}",
            out_450.summary.warnings
        );
    }

    #[test]
    fn yielded_body_and_incompatible_shared_curve_emit_explicit_warnings() {
        // Reproduces mb_fat_yielded_polymer: SteelBar (Sy=250 MPa) at 150 MPa + SoftSpacer (Sy=30 MPa)
        // at 40 MPa (yielded!) evaluated with a shared steel S-N curve (Sut=500 MPa, Se=200 MPa).
        let job = steel_and_spacer_job(true, Some(30e6), Some(4_000.0));
        let out = crate::SimBackend::solve(&crate::FieldCraftBackend, &job, &mut crate::no_progress()).expect("mb yielded polymer solves");
        let f = out.summary.fatigue.as_ref().expect("fatigue summary preserved");
        assert_eq!(f.body_results.len(), 2);
        let w = &out.summary.warnings;
        assert!(
            w.iter().any(|m| m.contains("SoftSpacer") && m.contains("exceeds its static yield strength")),
            "expected static yielding qualification warning for SoftSpacer: {w:?}"
        );
        assert!(
            w.iter().any(|m| m.contains("endurance limit") && m.contains("SoftSpacer") && m.contains("incompatible")),
            "expected incompatible endurance-limit warning for SoftSpacer: {w:?}"
        );
        assert!(
            w.iter().any(|m| m.contains("one shared S–N curve") && m.contains("Steel") && m.contains("SoftPolymer")),
            "expected multi-body shared S–N curve warning: {w:?}"
        );

        // Single-body yielded steel with a compatible steel S-N curve: warns about static yielding
        // only, without false incompatible-curve or multi-body shared-curve warnings.
        let cfg = WireFatigueConfig { design_cycles: 1e4, ..oracle_config(-1.0, WireMeanStressCorrection::Goodman) };
        let yielded_single = oracle_bar_job("fat-yielded-single", 280e6, cfg);
        let out_s = crate::SimBackend::solve(&crate::FieldCraftBackend, &yielded_single, &mut crate::no_progress()).expect("yielded single solves");
        let fs = out_s.summary.fatigue.as_ref().expect("fatigue summary");
        let expected_life = basquin_life_exact(280e6, ORACLE_SUT_PA, ORACLE_SE_PA, 1e6);
        assert!((fs.min_life_cycles - expected_life).abs() / expected_life < 1e-3, "legitimate Basquin life preserved: {fs:?}");
        let ws = &out_s.summary.warnings;
        assert!(
            ws.iter().any(|m| m.contains("exceeds its static yield strength")),
            "expected static yield warning on 280 MPa > 250 MPa steel: {ws:?}"
        );
        assert!(!ws.iter().any(|m| m.contains("incompatible") || m.contains("one shared S–N curve")), "unexpected shared-curve warning: {ws:?}");
    }
}
