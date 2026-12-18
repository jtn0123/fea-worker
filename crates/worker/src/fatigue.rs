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
//! - Soderberg: `σ_eq = σ_a / (1 − σ_m⁺ / S_y)` (`S_ut` when the material has no yield stress)
//!
//! (each denominator held at `1e-6` or above). The life follows a Basquin line on log–log axes
//! through `(10³, 0.9 S_ut)` and `(N_e, S_e)`: `N = 10³ (σ_eq / 0.9 S_ut)^(1/b)` with
//! `b = ln(S_e / 0.9 S_ut) / ln(N_e / 10³)`; at or below the endurance limit the life is infinite,
//! at or above `0.9 S_ut` it is one cycle. Miner's damage of the design life is `N_design / N`
//! (zero for an infinite life, however long the design life) and the fatigue safety factor
//! `S_e / σ_eq`. An infinite life is shown as [`INFINITE_LIFE`] cycles (`log10 N = 9`) in the
//! summary and the life field only: that cap is for display and never enters the damage, so a
//! finite life is never mistaken for an infinite one, nor an infinite one for a failure.
//!
//! Three node fields join the final static frame of `surface_field.bin` (frame 0 of a static or
//! thermal-stress study, the final load increment of a nonlinear one) and `volume_field.bin`:
//! [`FIELD_FATIGUE_LOG_LIFE`], [`FIELD_FATIGUE_DAMAGE`], [`FIELD_FATIGUE_SF`].

#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unimplemented, clippy::todo, clippy::unreachable)]
#![forbid(unsafe_code)]

use fx_sim_wire::{
    FIELD_FATIGUE_DAMAGE, FIELD_FATIGUE_LOG_LIFE, FIELD_FATIGUE_SF, FieldLocation, WireAnalysisType, WireFatigueConfig, WireFatigueSummary, WireJob,
    WireMeanStressCorrection, WireVolumeScalar,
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
    pub sf: f64,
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
    /// Soderberg's reference strength: the yield stress, or `S_ut` without one.
    pub soderberg_ref_pa: f64,
}

impl Curve {
    pub fn new(cfg: &WireFatigueConfig, yield_pa: Option<f64>) -> Self {
        let soderberg_ref_pa = yield_pa.filter(|y| y.is_finite() && *y > 0.0).unwrap_or(cfg.ultimate_pa);
        Curve {
            cfg_load_ratio: cfg.load_ratio,
            mean_stress: cfg.mean_stress,
            ultimate_pa: cfg.ultimate_pa,
            endurance_pa: cfg.endurance_pa,
            endurance_cycles: cfg.endurance_cycles,
            design_cycles: cfg.design_cycles,
            soderberg_ref_pa,
        }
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
            WireMeanStressCorrection::Soderberg => 1.0 - sigma_m / self.soderberg_ref_pa,
        };
        sigma_a / denominator.max(MIN_DENOMINATOR)
    }

    /// Basquin exponent `b` (negative) of the S–N line.
    pub fn basquin_b(&self) -> f64 {
        (self.endurance_pa / (LOW_CYCLE_FRACTION * self.ultimate_pa)).ln() / (self.endurance_cycles / LOW_CYCLE_N).ln()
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

    /// Life, damage and safety factor of a cycle peaking at `sigma_max` (a non-finite stress
    /// counts as zero).
    pub fn evaluate(&self, sigma_max: f64) -> Point {
        let sigma_max = if sigma_max.is_finite() { sigma_max.max(0.0) } else { 0.0 };
        let sigma_eq = self.sigma_eq(sigma_max);
        let life = self.life(sigma_eq);
        let infinite = life == f64::INFINITY;
        Point {
            sigma_eq,
            life,
            infinite,
            // The display cap: an infinite life shows as 10⁹ cycles.
            log_life: life.min(INFINITE_LIFE).log10().clamp(0.0, 9.0),
            damage: if infinite { 0.0 } else { (self.design_cycles / life).clamp(0.0, MAX_DAMAGE) },
            sf: (self.endurance_pa / sigma_eq.max(1.0)).clamp(0.0, MAX_FATIGUE_SF),
        }
    }

    /// The three fatigue node fields of a list of nodal von Mises stresses.
    fn fields(&self, von_mises: &[f32]) -> [(&'static str, Vec<f32>); 3] {
        let points: Vec<Point> = von_mises.iter().map(|&v| self.evaluate(f64::from(v))).collect();
        [
            (FIELD_FATIGUE_LOG_LIFE, points.iter().map(|p| p.log_life as f32).collect()),
            (FIELD_FATIGUE_DAMAGE, points.iter().map(|p| p.damage as f32).collect()),
            (FIELD_FATIGUE_SF, points.iter().map(|p| p.sf as f32).collect()),
        ]
    }
}

/// Unit of each fatigue field.
fn unit(name: &str) -> &'static str {
    if name == FIELD_FATIGUE_LOG_LIFE { "log10(N)" } else { "" }
}

/// The yield stress Soderberg's correction uses: the job's material, or the lowest of the bodies'
/// (conservative) in an assembly.
fn yield_pa(job: &WireJob) -> Option<f64> {
    if job.bodies.is_empty() {
        job.material.yield_pa
    } else {
        job.bodies.iter().filter_map(|b| b.material.yield_pa).filter(|y| y.is_finite() && *y > 0.0).reduce(f64::min)
    }
}

/// Adds the fatigue fields to the final static frame of the surface field and to the volume
/// field, and the fatigue summary (worst case over every node: the life falls as the peak stress
/// rises, so it is the life at the largest nodal von Mises stress).
pub fn apply(job: &WireJob, cfg: &WireFatigueConfig, out: &mut SolveOutput) -> Result<(), WorkerError> {
    let curve = Curve::new(cfg, yield_pa(job));
    // A nonlinear study's final state is its last frame; every other study has one static frame.
    let frame = if job.analysis.is_nonlinear() { out.surface_field.frames.last_mut() } else { out.surface_field.frames.first_mut() };
    let frame = frame.ok_or_else(|| WorkerError::Internal("the solve produced no result frame for the fatigue evaluation".into()))?;
    let von_mises = frame
        .fields
        .iter()
        .find(|f| f.name == crate::volume_field::VON_MISES && f.location == FieldLocation::Node)
        .map(|f| f.values.clone())
        .ok_or_else(|| WorkerError::Internal("the result frame has no nodal von Mises stress for the fatigue evaluation".into()))?;
    for (name, values) in curve.fields(&von_mises) {
        frame.fields.push(scalar_field(name, unit(name), FieldLocation::Node, values));
    }
    if let Some(volume) = out.volume_field.as_mut() {
        let vm = volume.field(crate::volume_field::VON_MISES).map(|f| f.values.clone());
        if let Some(vm) = vm {
            for (name, values) in curve.fields(&vm) {
                volume.fields.push(WireVolumeScalar { name: name.to_string(), values });
            }
        }
    }
    let worst = curve.evaluate(out.summary.max_von_mises_pa);
    out.summary.fatigue = Some(WireFatigueSummary {
        load_ratio: cfg.load_ratio,
        mean_stress: cfg.mean_stress,
        // An infinite life is shown as the display cap; a finite one as it is.
        min_life_cycles: if worst.infinite { INFINITE_LIFE } else { worst.life },
        max_damage: worst.damage,
        min_fatigue_sf: worst.sf,
        design_cycles: cfg.design_cycles,
        infinite_life: worst.infinite,
    });
    if worst.damage > 1.0 {
        out.summary.warnings.push(format!(
            "Fatigue: the part fails before its design life ({:.3e} cycles): the shortest life is {:.3e} cycles (damage {:.3})",
            cfg.design_cycles, worst.life, worst.damage
        ));
    }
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
        Check::new("R=0 Goodman fatigue SF vs S_e/σ_eq", fp.min_fatigue_sf, ORACLE_SE_PA / goodman_eq, 1e-3),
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
}
