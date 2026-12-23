//! Phase 5C stress-life (S–N) fatigue post-processing.
//!
//! A static, thermal-stress or nonlinear static solve gives the stress tensor `S` at every node at
//! the solved load. With the load ratio `R` the load cycles between the solved load and `R` times
//! it, and the stress with it. The amplitude tensor is `(1 − R)/2 S` and the mean tensor
//! `(1 + R)/2 S` ([`Cycle`]):
//!
//! - the amplitude `σ_a` is the von Mises stress of the amplitude tensor;
//! - the mean `σ_m⁺` is the larger of the mean tensor's trace and its largest principal stress, or
//!   zero when both are compressive.
//!
//! The von Mises amplitude with a linear effect of the trace is G. Sines' criterion (NACA TN 3495,
//! 1955, pp. 15–17). Two choices here are more cautious than it: a compressive mean earns no
//! credit, and a static shear counts through its principal tension, although smooth specimens
//! showed no effect of static torsion (p. 13). For a uniaxial cycle both reduce to the textbook
//! amplitude and mean.
//!
//! A tensile mean shortens life; it is folded into an equivalent fully reversed amplitude with
//! one of the classical mean-stress corrections (J. E. Shigley, C. R. Mischke, *Mechanical
//! Engineering Design*, §6–12; N. E. Dowling, *Mechanical Behavior of Materials*, 4th ed., §9.7):
//!
//! - none: `σ_eq = σ_a`
//! - Goodman: `σ_eq = σ_a / (1 − σ_m⁺ / S_ut)`
//! - Gerber: `σ_eq = σ_a / (1 − (σ_m⁺ / S_ut)²)`
//! - Soderberg: `σ_eq = σ_a / (1 − σ_m⁺ / S_y)` (using each body's own `S_y`; withheld cleanly
//!   when a stressed body lacks a positive yield strength)
//! - Smith–Watson–Topper: `σ_eq = √(σ_a (σ_a + σ_m⁺))`
//!
//! (each denominator held at `1e-6` or above). Without measured points the life follows an assumed
//! Basquin line on log–log axes through `(10³, 0.9 S_ut)` and `(N_e, S_e)`:
//! `N = 10³ (σ_eq / 0.9 S_ut)^(1/b)` with `b = ln(S_e / 0.9 S_ut) / ln(N_e / 10³)`. With a measured
//! curve ([`WireFatigueConfig::sn_curve`]) it follows the points instead. At or below the endurance
//! limit the life is infinite, and at or above the curve's low-cycle end ([`Curve::cutoff_pa`]) it
//! is one cycle. Miner's damage of the design life is `N_design / N` (zero for an infinite life,
//! however long the design life).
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
//! A curve through the middle of test results is a median: half of all parts fail before it. With
//! [`WireFatigueConfig::scatter`] every life, damage and safety factor comes from a design curve
//! instead ([`Reduction`]), and the summary gives the median life beside it. With
//! [`WireFatigueConfig::notch_material`] the summary also estimates the life with Neuber's allowance
//! for small notches ([`crate::notch`]).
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
    FIELD_FATIGUE_DAMAGE, FIELD_FATIGUE_LOG_LIFE, FIELD_FATIGUE_SF, FieldLocation, SurfaceFrame, WireAnalysisType, WireFatigueBodySummary,
    WireFatigueConfig, WireFatigueGoverning, WireFatigueNotchEstimate, WireFatigueScatter, WireFatigueSummary, WireJob, WireMeanStressCorrection,
    WireNotchMaterial, WireResultSummary, WireSnPoint,
};

use crate::errors::WorkerError;
use crate::notch;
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
/// Most points of a measured curve: every node's life searches them. The app has the same limit.
const MAX_SN_POINTS: usize = 1000;
/// Relative tolerance for static-yield and S–N strength consistency comparisons so nominal
/// equality (e.g. a uniform bar loaded right at `S_y`) does not false-trigger on round-off.
const STRENGTH_TOL: f64 = 1e-4;

const OWNER: &str = "fatigue";

/// The studies whose final static state the fatigue evaluation reads.
pub fn applies(analysis: &WireAnalysisType) -> bool {
    matches!(analysis, WireAnalysisType::Static | WireAnalysisType::ThermalStress { .. } | WireAnalysisType::NonlinearStatic { .. })
}

/// Checks the fatigue settings: `R` in `[-2, 0.99]`, `0 < S_e <= S_ut`, `N_e > 10³`,
/// `N_design > 0`, every number finite, and a measured curve that falls from point to point and
/// ends at or above `S_e`.
pub fn validate(cfg: &WireFatigueConfig) -> Result<(), WorkerError> {
    let bad = |message: String, hint: &str| Err(WorkerError::invalid_hint(Some(OWNER), message, hint));
    if !(cfg.load_ratio.is_finite() && (-2.0..=0.99).contains(&cfg.load_ratio)) {
        return bad(
            format!("the load ratio R = σmin/σmax must be between -2 and 0.99, got {}", cfg.load_ratio),
            "The cycle runs between the solved load and R times it: use R = -1 for a fully reversed load or R = 0 for a load that goes from zero \
to its peak. For a ratio outside the range, solve the end of the cycle with the larger load and give 1/R.",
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
    if let [_] = cfg.sn_curve.as_slice() {
        return bad("a measured S–N curve needs at least two points, got one".into(), "Add a second point, or leave the curve out.");
    }
    if cfg.sn_curve.len() > MAX_SN_POINTS {
        return bad(
            format!("a measured S–N curve can have at most {MAX_SN_POINTS} points, got {}", cfg.sn_curve.len()),
            "Give the fitted curve at a few lives, not every test result.",
        );
    }
    for p in &cfg.sn_curve {
        if !(p.cycles.is_finite() && p.cycles >= 1.0 && p.amplitude_pa.is_finite() && p.amplitude_pa > 0.0) {
            return bad(
                format!(
                    "each measured S–N point needs at least one cycle and a positive amplitude, got {} cycles at {} Pa",
                    p.cycles, p.amplitude_pa
                ),
                "Give fully reversed (R = -1) stress amplitudes and the cycles to failure.",
            );
        }
    }
    let falls = |w: &[WireSnPoint]| matches!(w, [a, b] if b.cycles > a.cycles && b.amplitude_pa < a.amplitude_pa);
    if !cfg.sn_curve.windows(2).all(falls) {
        return bad(
            "the measured S–N points must go up in cycles and down in amplitude".into(),
            "Sort the points by cycles and give one amplitude per life; fit a falling line through scattered test results first.",
        );
    }
    if let (Some(first), Some(last)) = (cfg.sn_curve.first(), cfg.sn_curve.last())
        && (first.amplitude_pa > cfg.ultimate_pa || last.amplitude_pa < cfg.endurance_pa)
    {
        return bad(
            format!(
                "the measured S–N amplitudes must lie between the endurance limit ({} Pa) and the ultimate strength ({} Pa)",
                cfg.endurance_pa, cfg.ultimate_pa
            ),
            "Lower the endurance limit to a stress below the curve at which the material never fails.",
        );
    }
    if let Some(s) = &cfg.scatter {
        if !(s.log_life_sd.is_finite() && s.log_life_sd > 0.0 && s.log_life_sd <= 2.0) {
            return bad(
                format!("the standard deviation of log10(life) must be above 0 and at most 2, got {}", s.log_life_sd),
                "Take the base-10 logarithm of each measured life over the curve's life, and give the standard deviation of those numbers. The \
three sheet alloys of NACA TN 2324 give 0.04 to 0.36.",
            );
        }
        if !(50.0..=99.99).contains(&s.survival_percent) {
            return bad(
                format!("the share of surviving parts must be between 50% and 99.99%, got {}%", s.survival_percent),
                "A common choice is 97.7%, which is two standard deviations below the median.",
            );
        }
        if s.tests.is_some_and(|n| n < MIN_SCATTER_TESTS) {
            return bad(
                format!("a scatter needs at least {MIN_SCATTER_TESTS} failed specimens, got {}", s.tests.unwrap_or_default()),
                "Test more specimens, or leave the number out and choose a larger standard deviation.",
            );
        }
        if cfg.sn_curve.is_empty() && cfg.endurance_pa >= LOW_CYCLE_FRACTION * cfg.ultimate_pa {
            return bad(
                "a scatter needs a falling S–N curve, but the endurance limit is not below 0.9 of the ultimate strength".into(),
                "Lower the endurance limit or enter a measured curve.",
            );
        }
    }
    Ok(())
}

/// The standard normal quantile of `p` in `[0.5, 1)`: M. Abramowitz, I. A. Stegun, *Handbook of
/// Mathematical Functions* (NBS, 1964), 26.2.23, within 4.5e-4.
fn normal_quantile(p: f64) -> f64 {
    let t = (-2.0 * (1.0 - p).ln()).sqrt();
    let below = 2.515517 + t * (0.802853 + t * 0.010328);
    let above = 1.0 + t * (1.432788 + t * (0.189269 + t * 0.001308));
    (t - below / above).max(0.0)
}

/// The one-sided tolerance factor `k` of `mean − k s` by M. G. Natrella's formula (NIST/SEMATECH
/// e-Handbook of Statistical Methods, §7.2.6.3), for the normal quantiles of the survival
/// probability and the confidence. The formula is approximate: worked out against the exact factor, the
/// 95% confidence it is used for is really 94.3% to 95.5% for 5 tests or more ([`life_reduction`]).
fn tolerance_factor(survival: f64, confidence: f64, tests: f64, degrees_of_freedom: f64) -> f64 {
    let a = 1.0 - confidence * confidence / (2.0 * degrees_of_freedom);
    let b = survival * survival - confidence * confidence / tests;
    (survival + (survival * survival - a * b).max(0.0).sqrt()) / a
}

/// How many times shorter than the median life the design life is: `10^(k s)` for the standard
/// deviation `s` of `log10` of the life. `k` is the normal quantile of the survival probability.
/// With a number of tests it is the tolerance factor for 95% confidence, with two degrees of
/// freedom taken by the fitted line. The factor holds up to the ends of the tested stresses: for `n`
/// tests at evenly spaced stresses the mean of the line there has the variance
/// `1/n + 3(n − 1)/(n(n + 1))` of one test, as for the mean of only `n(n + 1)/(4n − 2)` tests.
pub fn life_reduction(scatter: &WireFatigueScatter) -> f64 {
    const CONFIDENCE: f64 = 1.6449;
    let z = normal_quantile(0.01 * scatter.survival_percent);
    let k = match scatter.tests {
        Some(n) if n >= MIN_SCATTER_TESTS => {
            let n = f64::from(n);
            tolerance_factor(z, CONFIDENCE, n * (n + 1.0) / (4.0 * n - 2.0), n - 2.0)
        }
        _ => z,
    };
    10f64.powf(k * scatter.log_life_sd)
}

/// Standard deviation of the endurance limit over its mean: the value S. H. Loewenthal (*Design of
/// Power-Transmitting Shafts*, NASA RP-1123, 1984, p. 11 and Table III) recommends without test data. Tests of
/// SAE 4340 and 4350 steel gave 5% to 8%. For other metals it is an assumption.
const ENDURANCE_SD: f64 = 0.08;

/// How a design curve lies below the median one.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Reduction {
    /// Median life over design life ([`life_reduction`]).
    life: f64,
    /// Design strength over median strength at the same life: the reduction in life along the slope of the
    /// whole curve, or the usual scatter of an endurance limit if that takes off more. On a straight steep line both say the same. Where a curve flattens out, a scatter in life
    /// takes next to nothing off the strength, and this one counts.
    strength: f64,
}

/// `√ρ′` in √m for a material group of tensile strength `ultimate_pa`, or `None` outside the
/// strengths it was published for. Read from NASA TM X-54535 (P. Kuhn, 1964): Fig. 2(a) for steel,
/// which repeats Fig. 3 of NACA TN 2805 (the lower of the two readings is used), and Fig. 2(b) for
/// wrought aluminium. The figures give `√ρ′` in √in over the strength in ksi.
pub fn neuber_length_root(material: WireNotchMaterial, ultimate_pa: f64) -> Option<f64> {
    const STEEL: [(f64, f64); 16] = [
        (50.0, 0.128),
        (60.0, 0.108),
        (70.0, 0.092),
        (80.0, 0.080),
        (90.0, 0.071),
        (100.0, 0.0625),
        (110.0, 0.055),
        (120.0, 0.049),
        (130.0, 0.0435),
        (140.0, 0.0385),
        (150.0, 0.034),
        (170.0, 0.0265),
        (190.0, 0.0195),
        (210.0, 0.0135),
        (230.0, 0.009),
        (250.0, 0.005),
    ];
    const HEAT_TREATED: [(f64, f64); 14] = [
        (14.0, 0.498),
        (16.0, 0.445),
        (18.0, 0.404),
        (20.0, 0.373),
        (25.0, 0.314),
        (30.0, 0.272),
        (35.0, 0.240),
        (40.0, 0.2155),
        (45.0, 0.197),
        (50.0, 0.181),
        (60.0, 0.1585),
        (70.0, 0.143),
        (80.0, 0.129),
        (90.0, 0.1195),
    ];
    const STRAIN_HARDENED: [(f64, f64); 9] =
        [(12.0, 0.451), (14.0, 0.376), (16.0, 0.325), (18.0, 0.285), (20.0, 0.255), (25.0, 0.204), (30.0, 0.168), (35.0, 0.142), (45.0, 0.107)];
    const KSI: f64 = 6.894_757_293_168e6;
    let table: &[(f64, f64)] = match material {
        WireNotchMaterial::Steel => &STEEL,
        WireNotchMaterial::AluminiumHeatTreated => &HEAT_TREATED,
        WireNotchMaterial::AluminiumStrainHardened => &STRAIN_HARDENED,
    };
    let strength = ultimate_pa / KSI;
    let pair = table.windows(2).find(|w| w.first().is_some_and(|a| a.0 <= strength) && w.last().is_some_and(|b| strength <= b.0))?;
    let ((s0, r0), (s1, r1)) = (*pair.first()?, *pair.last()?);
    Some((r0 + (r1 - r0) * (strength - s0) / (s1 - s0)) * 0.0254f64.sqrt())
}

/// One load cycle at a point, reduced from the stress tensor `S` at the solved load. The other end
/// of a proportional cycle is `R S`, so the amplitude tensor is `(1 − R)/2 S` and the mean tensor
/// `(1 + R)/2 S`. Swapping the ends (`S → R S`, `R → 1/R`) gives the same cycle.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Cycle {
    /// Von Mises stress of the amplitude tensor.
    pub amplitude: f64,
    /// Tensile mean stress for the correction: the larger of the mean tensor's trace and its largest
    /// principal stress, zero when both are compressive.
    pub mean: f64,
    /// Trace of the mean tensor (negative = compressive on balance).
    pub mean_trace: f64,
    /// Von Mises stress of the mean tensor.
    pub mean_von_mises: f64,
    /// Largest von Mises stress of the cycle, at whichever end is larger.
    pub peak: f64,
    /// Largest principal stress of the amplitude tensor by magnitude.
    pub principal_amplitude: f64,
}

impl Cycle {
    /// The cycle of load ratio `r` at the solved stress `s` (`[xx, yy, zz, xy, xz, yz]`).
    pub fn new(r: f64, s: &[f64; 6]) -> Self {
        let vm = fieldcraft_fem::von_mises(s);
        let [s1, _, s3] = fieldcraft_fem::principal(s);
        let half_mean = 0.5 * (1.0 + r);
        let mean_trace = half_mean * (s[0] + s[1] + s[2]);
        Cycle {
            amplitude: 0.5 * (1.0 - r).abs() * vm,
            mean: mean_trace.max(half_mean * s1).max(half_mean * s3).max(0.0),
            mean_trace,
            mean_von_mises: half_mean.abs() * vm,
            peak: r.abs().max(1.0) * vm,
            principal_amplitude: 0.5 * (1.0 - r).abs() * s1.abs().max(s3.abs()),
        }
    }

    /// Every stress of the cycle multiplied by `factor > 0`.
    fn scaled(self, factor: f64) -> Self {
        Cycle {
            amplitude: self.amplitude * factor,
            mean: self.mean * factor,
            mean_trace: self.mean_trace * factor,
            mean_von_mises: self.mean_von_mises * factor,
            peak: self.peak * factor,
            principal_amplitude: self.principal_amplitude * factor,
        }
    }

    /// The cycle after local yielding, or `None` when its elastic peak stays within `yield_pa`. In
    /// an elastic, perfectly plastic material held by the elastic part around it, the first loading
    /// stops at yield while the stress range stays elastic, so the mean falls to
    /// `max(S_y − σ_a, 0)`. J. H. Crews and H. F. Hardrath (NASA TM X-56068) measured this drop at
    /// a notch root, and found that smooth-specimen lives at the settled local stresses matched the
    /// notched ones except at low nominal stress.
    fn after_yielding(self, yield_pa: f64) -> Option<Self> {
        if self.peak <= yield_pa * (1.0 + STRENGTH_TOL) || self.mean_von_mises <= 0.0 {
            return None;
        }
        let left = (yield_pa - self.amplitude).max(0.0) / self.mean_von_mises;
        Some(Cycle { mean: self.mean * left.min(1.0), ..self })
    }
}

/// The fatigue result of one stress cycle.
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

/// A life for the summary: an infinite one as the display cap.
fn shown(life: f64) -> f64 {
    if life == f64::INFINITY { INFINITE_LIFE } else { life }
}

/// A validated S–N curve with its mean-stress correction.
#[derive(Debug, Clone)]
pub struct Curve {
    pub mean_stress: WireMeanStressCorrection,
    pub ultimate_pa: f64,
    pub endurance_pa: f64,
    pub endurance_cycles: f64,
    pub design_cycles: f64,
    /// Positive finite yield strength of this body's material, when available.
    pub yield_pa: Option<f64>,
    /// Measured points; empty for the assumed line. A design curve keeps the median ones.
    points: Vec<WireSnPoint>,
    /// What the design curve takes off; `None` for a median curve.
    reduction: Option<Reduction>,
}

/// The straight line on log–log axes through two S–N points: `(ln N − ln N₀) = (ln S − ln S₀) / b`.
#[derive(Debug, Clone, Copy)]
struct Segment {
    from: WireSnPoint,
    b: f64,
}

impl Segment {
    fn between(from: WireSnPoint, to: WireSnPoint) -> Self {
        Segment { from, b: (to.amplitude_pa / from.amplitude_pa).ln() / (to.cycles / from.cycles).ln() }
    }
    fn cycles_at(self, amplitude: f64) -> f64 {
        self.from.cycles * (amplitude / self.from.amplitude_pa).powf(1.0 / self.b)
    }
    fn amplitude_at(self, cycles: f64) -> f64 {
        self.from.amplitude_pa * (cycles / self.from.cycles).powf(self.b)
    }
}

impl Curve {
    /// The curve the results are read from: the design curve when the settings ask for one.
    pub fn new(cfg: &WireFatigueConfig, yield_pa: Option<f64>) -> Self {
        let median = Self::median(cfg, yield_pa);
        match &cfg.scatter {
            Some(scatter) => median.reduced(scatter),
            None => median,
        }
    }

    /// The curve as entered, through the middle of the test results.
    pub fn median(cfg: &WireFatigueConfig, yield_pa: Option<f64>) -> Self {
        Curve {
            mean_stress: cfg.mean_stress,
            ultimate_pa: cfg.ultimate_pa,
            endurance_pa: cfg.endurance_pa,
            endurance_cycles: cfg.endurance_cycles,
            design_cycles: cfg.design_cycles,
            yield_pa: positive_finite(yield_pa),
            points: cfg.sn_curve.clone(),
            reduction: None,
        }
    }

    /// The design curve below this median one. At every life the strength drops at least by the usual
    /// scatter of an endurance limit ([`ENDURANCE_SD`]).
    fn reduced(mut self, scatter: &WireFatigueScatter) -> Self {
        if self.points.is_empty() {
            let point = |cycles, amplitude_pa| WireSnPoint { cycles, amplitude_pa };
            self.points = vec![point(LOW_CYCLE_N, LOW_CYCLE_FRACTION * self.ultimate_pa), point(self.endurance_cycles, self.endurance_pa)];
        }
        let life = life_reduction(scatter);
        let slope = self.points.first().zip(self.points.last()).map_or(0.0, |(a, b)| Segment::between(*a, *b).b);
        // A curve that is flat throughout says nothing about strength through its lives either.
        let usual = 1.0 - ENDURANCE_SD * normal_quantile(0.01 * scatter.survival_percent);
        let strength = life.powf(slope).min(usual);
        self.endurance_pa *= strength;
        self.reduction = Some(Reduction { life, strength });
        self
    }

    /// Reference strength for Soderberg's mean-stress term: the material's own yield strength, or
    /// `ultimate_pa` defensively when evaluated standalone without one (job-level Soderberg checks
    /// withhold stressed bodies missing `yield_pa` before evaluation).
    fn soderberg_ref_pa(&self) -> f64 {
        self.yield_pa.unwrap_or(self.ultimate_pa)
    }

    /// The equivalent fully reversed amplitude of a cycle.
    pub fn sigma_eq(&self, cycle: &Cycle) -> f64 {
        let (sigma_a, sigma_m) = (cycle.amplitude, cycle.mean);
        let denominator = match self.mean_stress {
            WireMeanStressCorrection::None => 1.0,
            WireMeanStressCorrection::Goodman => 1.0 - sigma_m / self.ultimate_pa,
            WireMeanStressCorrection::Gerber => 1.0 - (sigma_m / self.ultimate_pa).powi(2),
            WireMeanStressCorrection::Soderberg => 1.0 - sigma_m / self.soderberg_ref_pa(),
            WireMeanStressCorrection::SmithWatsonTopper => return (sigma_a * (sigma_a + sigma_m)).sqrt(),
        };
        sigma_a / denominator.max(MIN_DENOMINATOR)
    }

    /// Basquin exponent `b` (negative) of the assumed S–N line.
    pub fn basquin_b(&self) -> f64 {
        (self.endurance_pa / (LOW_CYCLE_FRACTION * self.ultimate_pa)).ln() / (self.endurance_cycles / LOW_CYCLE_N).ln()
    }

    /// The segment of the measured curve that serves the points `inside` accepts as its far end,
    /// else the last one: the end segments continue past the curve. `None` for the assumed line.
    fn segment(&self, inside: impl Fn(&WireSnPoint) -> bool) -> Option<Segment> {
        let pair = self.points.windows(2).find(|w| w.last().is_some_and(&inside)).or_else(|| self.points.windows(2).last())?;
        Some(Segment::between(*pair.first()?, *pair.last()?))
    }

    /// Fewest cycles the median curve resolves: `10³`, or the first measured point when that is lower.
    fn low_cycles(&self) -> f64 {
        self.points.first().map_or(LOW_CYCLE_N, |p| p.cycles.min(LOW_CYCLE_N))
    }

    /// The amplitude at which the curve ends and the life drops to one cycle: `0.9 S_ut`, or a
    /// measured curve's amplitude at [`Self::low_cycles`], at most `S_ut`. A design curve ends at the
    /// same amplitude, with a shorter life.
    pub fn cutoff_pa(&self) -> f64 {
        let low = self.low_cycles();
        self.segment(|to| low <= to.cycles).map_or(LOW_CYCLE_FRACTION * self.ultimate_pa, |s| s.amplitude_at(low).min(self.ultimate_pa))
    }

    /// Allowable fully-reversed alternating stress amplitude at `cycles` on this S–N curve:
    /// equals `endurance_pa` for `cycles >= endurance_cycles` (or a flat curve with
    /// `endurance_pa >= 0.9 S_ut`), follows the Basquin line `0.9 S_ut (cycles / 10³)^b` for
    /// `10³ < cycles < endurance_cycles`, and caps cleanly at the low-cycle anchor `0.9 S_ut`
    /// (`<= S_ut`) for `cycles <= 10³`. A measured curve follows its own segments instead, never
    /// below `endurance_pa`, and a design curve the lower of its two bounds ([`Reduction`]).
    pub fn allowable_stress_at_cycles(&self, cycles: f64) -> f64 {
        let s_low = self.cutoff_pa();
        if !cycles.is_finite() || self.endurance_pa >= s_low {
            return self.endurance_pa;
        }
        let reduction = self.reduction.unwrap_or(Reduction { life: 1.0, strength: 1.0 });
        let median = |cycles: f64| self.segment(|to| cycles <= to.cycles).map(|s| s.amplitude_at(cycles));
        let s = match median(cycles * reduction.life).zip(median(cycles)) {
            Some((shorter, weaker)) => shorter.min(weaker * reduction.strength),
            None if cycles >= self.endurance_cycles => self.endurance_pa,
            None => s_low * (cycles / LOW_CYCLE_N).powf(self.basquin_b()),
        };
        if s.is_finite() { s.clamp(self.endurance_pa, s_low) } else { self.endurance_pa }
    }

    /// Fatigue safety factor under **proportional load-cycle scaling** (scaling both `σ_a` and
    /// `σ_m⁺` together by `SF`) against allowable alternating stress `s_allow`:
    /// - `None` (or `σ_m⁺ = 0`): `SF = s_allow / σ_a`
    /// - `Goodman`: `SF = 1 / (σ_a / s_allow + σ_m⁺ / S_ut)`
    /// - `Soderberg`: `SF = 1 / (σ_a / s_allow + σ_m⁺ / S_y)`
    /// - `Gerber`: exact positive root of `(SF · σ_a / s_allow) + (SF · σ_m⁺ / S_ut)² = 1`
    /// - `SmithWatsonTopper`: `SF = s_allow / √(σ_a (σ_a + σ_m⁺))`
    pub fn proportional_sf(&self, cycle: &Cycle, s_allow: f64) -> f64 {
        let (sigma_a, sigma_m) = (cycle.amplitude, cycle.mean);
        if !(s_allow.is_finite() && s_allow > 0.0) {
            return 0.0;
        }
        let used = sigma_a / s_allow;
        let used = match self.mean_stress {
            WireMeanStressCorrection::None => used,
            WireMeanStressCorrection::Goodman => used + sigma_m / self.ultimate_pa,
            WireMeanStressCorrection::Soderberg => used + sigma_m / self.soderberg_ref_pa(),
            WireMeanStressCorrection::Gerber => 0.5 * (used + (used * used + 4.0 * (sigma_m / self.ultimate_pa).powi(2)).sqrt()),
            WireMeanStressCorrection::SmithWatsonTopper => (sigma_a * (sigma_a + sigma_m)).sqrt() / s_allow,
        };
        let sf = 1.0 / used;
        if sf.is_nan() { 0.0 } else { sf.clamp(0.0, MAX_FATIGUE_SF) }
    }

    /// Cycles to failure at the equivalent amplitude `sigma_eq`: `f64::INFINITY` at or below the
    /// endurance limit, one cycle at or above [`Self::cutoff_pa`], a finite life between.
    pub fn life(&self, sigma_eq: f64) -> f64 {
        let s_low = self.cutoff_pa();
        if !sigma_eq.is_finite() {
            return 1.0;
        }
        if sigma_eq <= self.endurance_pa {
            return f64::INFINITY;
        }
        if sigma_eq >= s_low {
            return 1.0;
        }
        let reduction = self.reduction.unwrap_or(Reduction { life: 1.0, strength: 1.0 });
        let median = |sigma: f64| self.segment(|to| to.amplitude_pa <= sigma).map(|s| s.cycles_at(sigma));
        match median(sigma_eq).zip(median(sigma_eq / reduction.strength)) {
            // A shallow last segment can run past the largest number long before `S_e`.
            Some((life, weaker)) => (life / reduction.life).min(weaker).clamp(1.0, f64::MAX),
            // Above S_e the line gives less than N_e cycles; the clamp only guards rounding.
            None => {
                let life = LOW_CYCLE_N * (sigma_eq / s_low).powf(1.0 / self.basquin_b());
                if life.is_finite() { life.clamp(1.0, self.endurance_cycles) } else { self.endurance_cycles }
            }
        }
    }

    /// Life, damage, design-life safety factor and endurance safety factor of a cycle.
    pub fn evaluate(&self, cycle: &Cycle) -> Point {
        if cycle.amplitude <= 0.0 && cycle.mean <= 0.0 {
            return Point::unloaded();
        }
        let sigma_eq = self.sigma_eq(cycle);
        let life = self.life(sigma_eq);
        let infinite = life == f64::INFINITY;
        Point {
            sigma_eq,
            life,
            infinite,
            // The display cap: an infinite life shows as 10⁹ cycles.
            log_life: life.min(INFINITE_LIFE).log10().clamp(0.0, 9.0),
            damage: if infinite { 0.0 } else { (self.design_cycles / life).clamp(0.0, MAX_DAMAGE) },
            sf: self.proportional_sf(cycle, self.allowable_stress_at_cycles(self.design_cycles)),
            endurance_sf: self.proportional_sf(cycle, self.endurance_pa),
        }
    }
}

/// The stress states of every mesh node: one averaged tensor for a solid, and both skins of every
/// element around a node for a shell.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct NodalStates {
    ends: Vec<usize>,
    stress: Vec<[f64; 6]>,
}

impl NodalStates {
    pub fn push(&mut self, states: impl IntoIterator<Item = [f64; 6]>) {
        self.stress.extend(states);
        self.ends.push(self.stress.len());
    }

    /// One state per node.
    pub fn averaged(stress: &[[f64; 6]]) -> Self {
        NodalStates { ends: (1..=stress.len()).collect(), stress: stress.to_vec() }
    }

    fn node(&self, i: usize) -> &[[f64; 6]] {
        let start = i.checked_sub(1).and_then(|p| self.ends.get(p)).copied().unwrap_or(0);
        self.ends.get(i).and_then(|&end| self.stress.get(start..end)).unwrap_or_default()
    }

    fn finite(&self) -> bool {
        self.stress.iter().flatten().all(|v| v.is_finite())
    }
}

/// What the evaluation reads from a solved study.
pub struct StressField<'a> {
    pub states: NodalStates,
    /// Mesh node positions (m).
    pub points: &'a [[f64; 3]],
    /// Solid elements' nodes, element `e` having solver label `e + 1`; empty for a shell.
    pub elements: &'a [Vec<u32>],
    /// The solver's element stresses, by ascending label; empty for a shell.
    pub element_stress: &'a [fieldcraft_solver::ElementStress],
}

impl StressField<'_> {
    /// The unaveraged nodal stresses of the solid elements whose mesh nodes lie in `body`.
    fn unaveraged(&self, body: std::ops::Range<usize>) -> impl Iterator<Item = &[f64; 6]> {
        let mut stresses = self.element_stress.iter().peekable();
        let own = move |(e, conn): (usize, &Vec<u32>)| {
            let label = u32::try_from(e + 1).ok()?;
            while stresses.next_if(|s| s.label < label).is_some() {}
            let nodal = &stresses.next_if(|s| s.label == label)?.nodal;
            conn.first().is_some_and(|&n| body.contains(&(n as usize))).then_some(nodal)
        };
        self.elements.iter().enumerate().filter_map(own).flatten()
    }
}

/// Fatigue evaluated once in mesh-node order, before any display rounding.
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
    pub fn fields(&self) -> [(&'static str, &[f64]); 3] {
        [(FIELD_FATIGUE_LOG_LIFE, &self.log_life), (FIELD_FATIGUE_DAMAGE, &self.damage), (FIELD_FATIGUE_SF, &self.safety_factor)]
    }

    /// Solids supply the exterior-to-mesh index map. Shells already use mesh order.
    pub fn add_to_frame(&self, frame: &mut SurfaceFrame, nodes: impl Iterator<Item = usize> + Clone) -> Result<(), WorkerError> {
        for (name, values) in self.fields() {
            let field = nodes
                .clone()
                .map(|i| values.get(i).map(|&v| v as f32))
                .collect::<Option<Vec<_>>>()
                .ok_or_else(|| WorkerError::Internal("surface node outside the fatigue mesh".into()))?;
            frame.fields.push(scalar_field(name, unit(name), FieldLocation::Node, field));
        }
        Ok(())
    }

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

/// The worst of one body's nodes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BodyPeak {
    /// Mesh node with the shortest life (the highest equivalent amplitude).
    node: usize,
    /// The body's first mesh node and the one after its last.
    range: (usize, usize),
    cycle: Cycle,
    point: Point,
    max_amplitude: f64,
    /// Largest von Mises stress of the cycle anywhere in the body.
    max_peak: f64,
    min_sf: f64,
    min_endurance_sf: f64,
    /// Shortest life in the body once every overstressed node has yielded locally
    /// ([`Cycle::after_yielding`]); `None` when no node with a mean stress passes yield.
    yielded_life: Option<f64>,
}

/// Evaluates per-mesh-node fatigue arrays (`fatigue_log_life_log10_n_`, `fatigue_damage`,
/// `fatigue_sf`) using each body's own material properties, and the worst node of each body.
///
/// For a single-body job, `body_node_counts` may be empty or the node count alone. For a multi-body
/// job (`job.bodies.len() > 1`), `body_node_counts` gives each body's contiguous mesh node count in
/// `job.bodies` order.
///
/// Returns `Ok(None)` when Soderberg fatigue is withheld because a stressed body lacks a positive
/// yield strength.
pub fn evaluate_nodes(
    job: &WireJob,
    cfg: &WireFatigueConfig,
    states: &NodalStates,
    body_node_counts: &[usize],
) -> Result<Option<(VolumeFatigueArrays, Vec<BodyPeak>)>, WorkerError> {
    let n = states.ends.len();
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
        return Err(WorkerError::Internal(format!("body node counts sum to {total}, expected {n} nodal stresses")));
    }
    let yields: Vec<Option<f64>> = if job.bodies.is_empty() {
        vec![positive_finite(job.material.yield_pa)]
    } else {
        job.bodies.iter().map(|b| positive_finite(b.material.yield_pa)).collect()
    };
    if yields.len() != counts.len() {
        return Err(WorkerError::Internal(format!("{} body materials for {} body node counts", yields.len(), counts.len())));
    }
    let mut arrays = VolumeFatigueArrays { log_life: Vec::with_capacity(n), damage: Vec::with_capacity(n), safety_factor: Vec::with_capacity(n) };
    let mut peaks = Vec::with_capacity(counts.len());
    let mut offset = 0usize;
    for (&count, &yield_pa) in counts.iter().zip(&yields) {
        let curve = Curve::new(cfg, yield_pa);
        let mut peak = BodyPeak {
            node: offset,
            range: (offset, offset + count),
            cycle: Cycle::default(),
            point: Point::unloaded(),
            max_amplitude: 0.0,
            max_peak: 0.0,
            min_sf: MAX_FATIGUE_SF,
            min_endurance_sf: MAX_FATIGUE_SF,
            yielded_life: None,
        };
        let (mut yielded, mut yielded_eq) = (false, 0.0_f64);
        for node in offset..offset + count {
            let mut worst = Point::unloaded();
            for stress in states.node(node) {
                let cycle = Cycle::new(cfg.load_ratio, stress);
                let point = curve.evaluate(&cycle);
                worst.sf = worst.sf.min(point.sf);
                worst.endurance_sf = worst.endurance_sf.min(point.endurance_sf);
                if point.sigma_eq > worst.sigma_eq {
                    worst = Point { sf: worst.sf, endurance_sf: worst.endurance_sf, ..point };
                }
                if point.sigma_eq > peak.point.sigma_eq {
                    (peak.node, peak.cycle, peak.point) = (node, cycle, point);
                }
                let settled = yield_pa.and_then(|y| cycle.after_yielding(y));
                yielded |= settled.is_some();
                yielded_eq = yielded_eq.max(settled.map_or(point.sigma_eq, |c| curve.sigma_eq(&c)));
                peak.max_amplitude = peak.max_amplitude.max(cycle.amplitude);
                peak.max_peak = peak.max_peak.max(cycle.peak);
            }
            peak.min_sf = peak.min_sf.min(worst.sf);
            peak.min_endurance_sf = peak.min_endurance_sf.min(worst.endurance_sf);
            arrays.log_life.push(worst.log_life);
            arrays.damage.push(worst.damage);
            arrays.safety_factor.push(worst.sf);
        }
        peak.yielded_life = yielded.then(|| curve.life(yielded_eq));
        if cfg.mean_stress == WireMeanStressCorrection::Soderberg && peak.max_peak > 0.0 && yield_pa.is_none() {
            return Ok(None);
        }
        peaks.push(peak);
        offset += count;
    }
    Ok(Some((arrays, peaks)))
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

/// Per-body material and peak stress metadata for fatigue evaluation.
struct BodySpec {
    name: String,
    material_name: String,
    young_pa: f64,
    yield_pa: Option<f64>,
    max_vm: f64,
}

/// Builds per-body specs for a single-body or multi-body solve.
fn body_specs(job: &WireJob, summary: &WireResultSummary) -> Result<Vec<BodySpec>, WorkerError> {
    if job.bodies.len() > 1 {
        if summary.body_summaries.len() != job.bodies.len() {
            return Err(WorkerError::Internal(format!(
                "fatigue evaluation found {} body summaries for {} bodies",
                summary.body_summaries.len(),
                job.bodies.len()
            )));
        }
        Ok(job
            .bodies
            .iter()
            .zip(&summary.body_summaries)
            .map(|(body, bs)| BodySpec {
                name: body.id.clone(),
                material_name: body.material.name.clone(),
                young_pa: body.material.young_pa,
                yield_pa: positive_finite(body.material.yield_pa),
                max_vm: bs.max_von_mises_pa,
            })
            .collect())
    } else if let Some(only) = job.bodies.first() {
        Ok(vec![BodySpec {
            name: only.id.clone(),
            material_name: only.material.name.clone(),
            young_pa: only.material.young_pa,
            yield_pa: positive_finite(only.material.yield_pa),
            max_vm: summary.max_von_mises_pa,
        }])
    } else {
        Ok(vec![BodySpec {
            name: crate::assembly::SINGLE_BODY_ID.to_string(),
            material_name: job.material.name.clone(),
            young_pa: job.material.young_pa,
            yield_pa: positive_finite(job.material.yield_pa),
            max_vm: summary.max_von_mises_pa,
        }])
    }
}

/// How much shorter than the chosen correction's life the Goodman life must be before a warning.
const LESS_CAUTIOUS: f64 = 2.0;
/// How much shorter the life from the unaveraged stresses must be before a mesh warning.
const MESH_LIFE_RATIO: f64 = 2.0;
/// The largest principal stress can pass von Mises by at most `2/√3 = 1.155` on a free surface.
/// Above this the most damaged point lies in triaxial tension inside the part.
const PRINCIPAL_ABOVE_VON_MISES: f64 = 1.16;

/// A life for a warning.
fn life_text(life: f64) -> String {
    if life == f64::INFINITY { "infinite life".into() } else { format!("{life:.2e} cycles") }
}

/// Fewest failed specimens a scatter is taken from.
const MIN_SCATTER_TESTS: u32 = 5;
/// Relative error of the solved peak stress above which the mesh is reported as too coarse.
const PEAK_STRESS_ERROR: f64 = 0.10;
/// Most surface nodes an allowance for small notches is worked out for. The search stops there and
/// takes the next node's stress as it is.
const MAX_NOTCH_NODES: usize = 20_000;

/// The shortest life with Neuber's allowance for small notches, or why there is none. The nodes are
/// taken from the most damaged down. The allowance only lowers a stress, so the search ends once
/// the remaining nodes are below the worst one found. It is made for nodes on the surface. A peak
/// inside the part counts in full, and the other nodes inside only follow a nearby peak. The second
/// value is the life itself, which can be infinite.
fn notch_estimate(
    cfg: &WireFatigueConfig,
    material: WireNotchMaterial,
    field: &StressField<'_>,
    mesh: Option<&notch::Mesh<'_>>,
    curves: &[Curve],
    peaks: &[BodyPeak],
) -> Result<(WireFatigueNotchEstimate, f64), String> {
    let length_root = neuber_length_root(material, cfg.ultimate_pa).ok_or_else(|| {
        format!("no notch length is published for an ultimate strength of {:.0} MPa in this material group", cfg.ultimate_pa * 1e-6)
    })?;
    let mesh = mesh.ok_or("it needs a solid mesh of quadratic elements")?;
    let mut nodes: Vec<(f64, usize, &Curve, Cycle)> = Vec::new();
    let mut stresses = vec![0.0f64; field.points.len()];
    for (curve, peak) in curves.iter().zip(peaks) {
        for node in peak.range.0..peak.range.1 {
            let Some(stress) = field.states.node(node).first() else { continue };
            let cycle = Cycle::new(cfg.load_ratio, stress);
            let equivalent = curve.sigma_eq(&cycle);
            if let Some(s) = stresses.get_mut(node) {
                *s = equivalent;
            }
            nodes.push((equivalent, node, curve, cycle));
        }
    }
    nodes.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    let &(_, first, ..) = nodes.first().ok_or("there is no stress")?;
    let probe = |node: usize| mesh.on_surface(node).then(|| mesh.probe(node)).flatten();
    let profile = probe(first);
    if let Some(p) = profile.filter(|p| p.notched() && p.trust() <= 0.0) {
        return Err(if p.fold > 0.1 {
            format!(
                "the surface turns by {:.0}° at the most damaged point or within one element of it. That is a sharp corner, or a curved face in too \
few flat pieces. Model the real radius and mesh it finer",
                p.fold.to_degrees()
            )
        } else if p.turn > 0.1 {
            "the stress at the most damaged point does not run along a free surface, as beside a load, a support or a sharp corner".into()
        } else if p.surface_load > 0.1 {
            "the most damaged point carries a load on its surface, or the mesh there is too coarse to leave the surface free of one".into()
        } else {
            format!(
                "the stress there falls like at a {:.3} mm radius, too fast for elements of {:.3} mm. Refine the mesh. At a sharp inside corner that \
never helps: model the real radius",
                p.radius * 1e3,
                p.element_size * 1e3
            )
        });
    }
    let mut worst: Option<(f64, usize, Point)> = None;
    let counts =
        |n: &&(f64, usize, &Curve, Cycle)| mesh.on_surface(n.1) || mesh.neighbours(n.1).all(|other| stresses.get(other).is_none_or(|s| *s <= n.0));
    for (tried, (equivalent, node, curve, cycle)) in nodes.iter().filter(counts).enumerate() {
        if worst.as_ref().is_some_and(|w| *equivalent <= w.0) {
            break;
        }
        let factor = if tried < MAX_NOTCH_NODES { probe(*node).map_or(1.0, |p| p.stress_factor(length_root)) } else { 1.0 };
        let point = curve.evaluate(&cycle.scaled(factor));
        if worst.as_ref().is_none_or(|w| point.sigma_eq > w.0) {
            worst = Some((point.sigma_eq, *node, point));
        }
    }
    let (_, node, point) = worst.ok_or("there is no stress")?;
    let estimate = WireFatigueNotchEstimate {
        life_cycles: shown(point.life),
        safety_factor: point.sf,
        position_m: field.points.get(node).copied().unwrap_or_default(),
        stress_factor: profile.map_or(1.0, |p| p.stress_factor(length_root)),
        notch_radius_m: profile.filter(notch::Profile::notched).map(|p| p.radius),
    };
    Ok((estimate, point.life))
}

/// Model limits at the most damaged point of the whole part.
fn governing_warnings(
    cfg: &WireFatigueConfig,
    curve: &Curve,
    peak: &BodyPeak,
    profile: Option<notch::Profile>,
    unaveraged_life: Option<f64>,
    higher_life: f64,
) -> Vec<String> {
    let mut warnings = Vec::new();
    let (cycle, point) = (&peak.cycle, &peak.point);
    if cycle.amplitude <= 0.0 {
        return warnings;
    }
    if let Some(scatter) = &cfg.scatter {
        if cfg.sn_curve.is_empty() {
            warnings.push(
                "Fatigue: the design curve lowers an assumed S–N curve, not a measured one. The chosen share of surviving parts does not hold, because the assumed curve itself can be wrong by more than the scatter. Enter a measured curve and its number of tests"
                    .into(),
            );
        } else if scatter.tests.is_none() {
            warnings.push(
                "Fatigue: the design curve was given no number of tests, so it treats the curve and its scatter as exactly known. This is its least safe setting: with a curve from nine tests, 12% of smooth aluminium specimens failed before such a design life. Give the number of failed specimens behind the curve"
                    .into(),
            );
        }
        if point.infinite && !cfg.sn_curve.is_empty() {
            warnings.push(
                "Fatigue: the infinite design life rests on the usual scatter of the endurance limit of steels (8% standard deviation), or on that of the finite lives if it is larger, not on tests at this stress. Many aluminium alloys have no endurance limit"
                    .into(),
            );
        }
    }
    if !point.infinite {
        if let (Some(first), Some(last)) = (cfg.sn_curve.first(), cfg.sn_curve.last()) {
            warnings.push(if cfg.scatter.is_none() {
                format!(
                    "Fatigue: the shortest life is a typical one, not a safe one. About half of all parts fail before a curve drawn through the \
middle of test results, and in published tests some smooth aluminium specimens with a tensile mean stress failed at a tenth to a twentieth of the \
life predicted this way. Leave a margin on stress, or enter the scatter of the tests. A 10% higher stress would cut the shortest life from {} to {}",
                    life_text(point.life),
                    life_text(higher_life)
                )
            } else {
                format!(
                    "Fatigue: the design life allows for the scatter between specimens only, not for errors in the load, the solved stress or the \
mean-stress correction. A 10% higher stress would cut it from {} to {}",
                    life_text(point.life),
                    life_text(higher_life)
                )
            });
            if point.sigma_eq > first.amplitude_pa || point.sigma_eq < last.amplitude_pa {
                let risk = if point.sigma_eq > first.amplitude_pa {
                    ". Real curves flatten towards the ultimate strength, so this life can be far too long: measure at this stress"
                } else {
                    ""
                };
                let scatter = if cfg.scatter.is_some() { ". The share of surviving parts and its confidence do not hold out there" } else { "" };
                warnings.push(format!(
                    "Fatigue: the shortest life is read outside the measured S–N curve: the equivalent amplitude is {:.1} MPa and the points span \
{:.1} to {:.1} MPa. The curve's end segment was continued past them{risk}{scatter}",
                    point.sigma_eq * 1e-6,
                    last.amplitude_pa * 1e-6,
                    first.amplitude_pa * 1e-6,
                ));
            }
        } else {
            warnings.push(format!(
                "Fatigue: the S–N curve is assumed from the ultimate strength and the endurance limit, not measured. Such a curve gave up to 4.7 \
times the measured life of smooth steel sheet. Enter a measured curve before relying on a finite life. A 10% higher stress would cut the shortest \
life from {} to {}",
                life_text(point.life),
                life_text(higher_life)
            ));
        }
    }
    if point.infinite && higher_life != f64::INFINITY {
        warnings.push(format!(
            "Fatigue: the infinite life has less than a 10% margin on stress: a 10% higher stress would give {}",
            life_text(higher_life)
        ));
    }
    if matches!(cfg.mean_stress, WireMeanStressCorrection::None | WireMeanStressCorrection::Gerber) {
        let goodman = Curve { mean_stress: WireMeanStressCorrection::Goodman, ..curve.clone() }.evaluate(cycle);
        if goodman.life * LESS_CAUTIOUS < point.life {
            let name = if cfg.mean_stress == WireMeanStressCorrection::None { "No mean-stress correction" } else { "The Gerber correction" };
            warnings.push(format!(
                "Fatigue: {name} may overstate life at the most damaged point, where the mean stress is tensile: it gives {}, Goodman gives {}. Use \
Goodman or Smith–Watson–Topper unless tests of this material support your choice",
                life_text(point.life),
                life_text(goodman.life),
            ));
        }
    }
    if let Some(life) = unaveraged_life
        && life * MESH_LIFE_RATIO < point.life
    {
        warnings.push(format!(
            "Fatigue: the mesh is too coarse for the shortest life. Neighbouring elements disagree on the stress: averaged, it gives {}, and the \
highest single element gives {}. Refine the mesh there until the life settles. At a sharp inside corner it never settles: model the real radius",
            life_text(point.life),
            life_text(life),
        ));
    } else if let Some(profile) = profile.filter(|p| p.stress_error() > PEAK_STRESS_ERROR) {
        warnings.push(format!(
            "Fatigue: the mesh is too coarse for the shortest life. The stress there falls like at a notch of {:.3} mm radius, and elements of {:.3} \
mm can miss its peak by more than 10%. Refine the mesh there to elements of {:.3} mm or less. At a sharp inside corner the life never settles: \
model the real radius",
            profile.radius * 1e3,
            profile.element_size * 1e3,
            profile.element_size * (PEAK_STRESS_ERROR / profile.stress_error()).sqrt() * 1e3,
        ));
    } else if let Some(profile) = profile.filter(|p| p.corner_error() > PEAK_STRESS_ERROR) {
        warnings.push(format!(
            "Fatigue: the mesh is too coarse for the shortest life. The meshed surface has an inside corner of {:.0}° within one element of it, \
which can raise the stress by {:.0}%. If the face is curved, refine the mesh on it. If the model has a sharp corner, the life never settles: \
model the real radius",
            profile.fold.to_degrees(),
            profile.corner_error() * 100.0,
        ));
    }
    if cycle.principal_amplitude > PRINCIPAL_ABOVE_VON_MISES * cycle.amplitude {
        let principal = Cycle { amplitude: cycle.principal_amplitude, ..*cycle };
        warnings.push(format!(
            "Fatigue: at the most damaged point the largest principal stress amplitude ({:.1} MPa) is above the von Mises one ({:.1} MPa) used for the \
life. That suits ductile metals. For cast iron and other brittle materials the principal stress governs and gives {}",
            cycle.principal_amplitude * 1e-6,
            cycle.amplitude * 1e-6,
            life_text(curve.evaluate(&principal).life),
        ));
    }
    warnings
}

/// A nonlinear study's stress does not scale with its load.
fn nonlinear_warnings(cfg: &WireFatigueConfig, summary: &WireResultSummary) -> Vec<String> {
    let Some(nonlinear) = &summary.nonlinear else { return Vec::new() };
    let mut warnings = Vec::new();
    if nonlinear.max_plastic_strain > 0.0 {
        warnings.push(
            "Fatigue: this study yields, which lowers its peak stress but not the stress range of the following cycles, so the life here can be far \
too long. Use a linear static study for fatigue"
                .into(),
        );
    }
    if cfg.load_ratio != 0.0 {
        warnings.push(format!(
            "Fatigue: the other end of the load cycle is taken as {} times the solved stress, but in a nonlinear study the stress does not follow the \
load in proportion (contact opens, shapes change). Check that end of the cycle with its own study",
            cfg.load_ratio
        ));
    }
    warnings
}

/// Explicit model-limit and material-compatibility warnings for a stress–life (S–N) evaluation:
///
/// - low-cycle design life (`design_cycles < 10³`), where allowable stress caps at the curve's end;
/// - stresses reaching or exceeding the curve's low-cycle cutoff (1-cycle model limit);
/// - stressed bodies whose peak von Mises stress reaches the ultimate strength, where the part can
///   break on the first load whatever the S–N curve says;
/// - stressed bodies whose peak von Mises stress exceeds static yield (elastic S–N invalid);
/// - study-level S–N curve strengths inconsistent with a stressed body's yield strength
///   (`S_e > S_y` or `S_ut < S_y`);
/// - a single shared study-level S–N curve applied across multiple stressed bodies with different
///   materials.
fn qualification_warnings(cfg: &WireFatigueConfig, specs: &[BodySpec], curves: &[Curve], peaks: &[BodyPeak], is_multi: bool) -> Vec<String> {
    let mut warnings = Vec::new();
    let s_low = curves.first().map_or(LOW_CYCLE_FRACTION * cfg.ultimate_pa, Curve::cutoff_pa);
    let cutoff = if cfg.sn_curve.is_empty() { "0.9 S_ut low-cycle cutoff" } else { "low-cycle cutoff" };
    if cfg.design_cycles < LOW_CYCLE_N {
        let allowable = curves.first().map_or(s_low, |c| c.allowable_stress_at_cycles(cfg.design_cycles));
        warnings.push(format!(
            "Fatigue: design life ({:.3e} cycles) is below the 1e3-cycle low-cycle limit of the high-cycle Basquin S–N model; allowable alternating \
stress is taken as {:.1} MPa, and low-cycle life (< 1e3 cycles) requires a strain-life analysis",
            cfg.design_cycles,
            allowable * 1e-6,
        ));
    }
    for (spec, peak) in specs.iter().zip(peaks) {
        if peak.max_peak <= 0.0 {
            continue;
        }
        let target =
            if is_multi { format!("body '{}' (material '{}')", spec.name, spec.material_name) } else { format!("material '{}'", spec.material_name) };
        if !peak.point.infinite && peak.point.sigma_eq >= s_low {
            warnings.push(format!(
                "Fatigue: equivalent alternating stress in {target} ({:.1} MPa) reached or exceeded the {cutoff} ({:.1} MPa) of \
the high-cycle Basquin S–N model; predicted life is clamped at the 1-cycle model limit rather than resolving low-cycle life (< 1e3 cycles)",
                peak.point.sigma_eq * 1e-6,
                s_low * 1e-6,
            ));
        }
        if peak.max_peak >= cfg.ultimate_pa * (1.0 - STRENGTH_TOL) {
            warnings.push(format!(
                "Fatigue: peak von Mises stress in {target} ({:.1} MPa at the higher end of the cycle) reaches the ultimate strength ({:.1} MPa). \
Where that covers more than a small notch zone the part breaks on the first load, so do not rely on its fatigue life or safety factor, even an \
infinite life. Check static strength first",
                peak.max_peak * 1e-6,
                cfg.ultimate_pa * 1e-6,
            ));
        }
        if let Some(yield_pa) = spec.yield_pa {
            if peak.max_peak > yield_pa * (1.0 + STRENGTH_TOL) {
                let mut text = format!(
                    "Fatigue: peak von Mises stress in {target} ({:.1} MPa at the higher end of the cycle) exceeds its static yield strength ({:.1} \
MPa); high-cycle elastic stress–life (S–N) fatigue is not qualified after static yielding — check static yielding and low-cycle plasticity before \
relying on the fatigue life, damage or safety factor",
                    peak.max_peak * 1e-6,
                    yield_pa * 1e-6,
                );
                if let Some(life) = peak.yielded_life {
                    let _ = write!(
                        text,
                        ". The reported life keeps the full elastic mean stress. If only a small zone yields, its mean stress drops and the estimate \
becomes {}",
                        life_text(life)
                    );
                }
                warnings.push(text);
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

/// Use the same full-precision stresses for the summary and every export. Evaluating
/// a rounded display field can switch a finite life to infinite life at the knee.
pub fn evaluate_mesh(job: &WireJob, summary: &mut WireResultSummary, field: &StressField<'_>) -> Result<Option<VolumeFatigueArrays>, WorkerError> {
    let Some(cfg) = &job.fatigue else {
        return Ok(None);
    };
    if !field.states.finite() {
        summary.warnings.push("Fatigue results withheld: the solve left a stress that is not a number".into());
        return Ok(None);
    }
    let specs = body_specs(job, summary)?;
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
                summary.warnings.push(format!(
                    "Fatigue results withheld: Soderberg mean-stress correction requires a positive yield strength on {target}; assign a yield \
strength or use Goodman, Gerber or None"
                ));
            }
            return Ok(None);
        }
    }

    let curves: Vec<Curve> = specs.iter().map(|b| Curve::new(cfg, b.yield_pa)).collect();
    // Body summaries use the contiguous node ranges of the merged mesh. No
    // face-name or coordinate matching is needed, even across coincident ties.
    let counts: Vec<_> = summary.body_summaries.iter().map(|body| body.node_count).collect();
    let (arrays, peaks) = evaluate_nodes(job, cfg, &field.states, &counts)?
        .ok_or_else(|| WorkerError::Internal("nodal fatigue and summary disagree on missing yield strength".into()))?;

    let body_results = if is_multi {
        let row = |(spec, peak): (&BodySpec, &BodyPeak)| WireFatigueBodySummary {
            body_name: spec.name.clone(),
            max_von_mises_pa: spec.max_vm,
            max_stress_amplitude_pa: peak.max_amplitude,
            min_cycles: shown(peak.point.life),
            max_damage: peak.point.damage,
            min_safety_factor: peak.min_sf,
            endurance_safety_factor: Some(peak.min_endurance_sf),
            yield_pa: spec.yield_pa,
            uts_pa: Some(cfg.ultimate_pa),
        };
        specs.iter().zip(&peaks).map(row).collect()
    } else {
        Vec::new()
    };

    let infinite_life = peaks.iter().all(|p| p.point.infinite);
    let min_life_cycles = shown(peaks.iter().map(|p| p.point.life).fold(f64::INFINITY, f64::min));
    let max_damage = peaks.iter().map(|p| p.point.damage).fold(0.0_f64, f64::max);
    let min_fatigue_sf = peaks.iter().map(|p| p.min_sf).fold(MAX_FATIGUE_SF, f64::min);
    let min_endurance_sf = peaks.iter().map(|p| p.min_endurance_sf).fold(MAX_FATIGUE_SF, f64::min);

    // The most damaged point of the whole part, and how far its life can be trusted.
    let worst = peaks.iter().zip(&curves).max_by(|(a, _), (b, _)| a.point.sigma_eq.total_cmp(&b.point.sigma_eq));
    let quadratic = field.elements.iter().all(|nodes| nodes.len() == 10);
    let mesh = quadratic.then(|| notch::Mesh::new(field.points, field.elements, &field.states.stress)).flatten();
    let (mut governing, mut median_life_cycles, mut notch_result) = (None, None, None);
    let mut cautions = Vec::new();
    if let Some((peak, curve)) = worst.filter(|(p, _)| p.point.sigma_eq > 0.0) {
        let amplitudes = field.unaveraged(peak.range.0..peak.range.1).map(|s| curve.sigma_eq(&Cycle::new(cfg.load_ratio, s)));
        let unaveraged = amplitudes.reduce(f64::max).map(|s| curve.life(s));
        let higher = curve.evaluate(&peak.cycle.scaled(1.1)).life;
        let profile = mesh.as_ref().and_then(|m| m.probe(peak.node));
        cautions = governing_warnings(cfg, curve, peak, profile, unaveraged, higher);
        median_life_cycles = cfg.scatter.map(|_| shown(Curve::median(cfg, curve.yield_pa).evaluate(&peak.cycle).life));
        if let Some(material) = cfg.notch_material {
            match notch_estimate(cfg, material, field, mesh.as_ref(), &curves, &peaks) {
                Ok((estimate, _)) if estimate.stress_factor >= 1.0 => {
                    cautions.push(
                        "Fatigue: the stress at the most damaged point does not fall like at a notch, so Neuber's allowance for small notches \
changes nothing there"
                            .into(),
                    );
                    notch_result = Some(estimate);
                }
                Ok((estimate, life)) => {
                    cautions.push(format!(
                        "Fatigue: with Neuber's allowance for small notches the shortest life is {}, against {} without it. This is an \
estimate, not a safe life: of 157 notched specimens in published tests, one in seven failed before a third of the life with the allowance. The \
verdict, damage and safety factor do not use it",
                        life_text(life),
                        life_text(peak.point.life)
                    ));
                    notch_result = Some(estimate);
                }
                Err(reason) => cautions.push(format!("Fatigue: no allowance for small notches was made: {reason}")),
            }
        }
        if field.elements.first().is_some_and(|nodes| nodes.len() == 4) {
            cautions.push(
                "Fatigue: this mesh uses linear elements, which understate the stress at notches and corners, so the life there can be many times \
too long. Use quadratic elements"
                    .into(),
            );
        }
        governing = Some(WireFatigueGoverning {
            position_m: field.points.get(peak.node).copied().unwrap_or_default(),
            amplitude_pa: peak.cycle.amplitude,
            mean_pa: peak.cycle.mean,
            mean_trace_pa: peak.cycle.mean_trace,
            equivalent_pa: peak.point.sigma_eq,
            life_at_110_percent_cycles: shown(higher),
            unaveraged_life_cycles: unaveraged.map(shown),
            yield_relaxed_life_cycles: peak.yielded_life.map(shown),
        });
    }
    summary.fatigue = Some(WireFatigueSummary {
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
        governing,
        median_life_cycles,
        notch_estimate: notch_result,
    });
    if max_damage > 1.0 {
        summary.warnings.push(format!(
            "Fatigue: the part fails before its design life ({:.3e} cycles): the shortest life is {:.3e} cycles (damage {:.3})",
            cfg.design_cycles, min_life_cycles, max_damage
        ));
    }
    summary.warnings.extend(qualification_warnings(cfg, &specs, &curves, &peaks, is_multi));
    summary.warnings.extend(cautions);
    summary.warnings.extend(nonlinear_warnings(cfg, summary));
    Ok(Some(arrays))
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
        sn_curve: Vec::new(),
        scatter: None,
        notch_material: None,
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

    fn curve(m: WireMeanStressCorrection, yield_pa: Option<f64>) -> Curve {
        Curve::new(&oracle_config(-1.0, m), yield_pa)
    }

    /// The cycle of load ratio `r` at the uniaxial stress `sigma` (negative = compression).
    fn axial(r: f64, sigma: f64) -> Cycle {
        Cycle::new(r, &[sigma, 0.0, 0.0, 0.0, 0.0, 0.0])
    }

    /// One uniaxial stress per node.
    fn uniaxial(sigma: &[f64]) -> NodalStates {
        NodalStates::averaged(&sigma.iter().map(|&s| [s, 0.0, 0.0, 0.0, 0.0, 0.0]).collect::<Vec<_>>())
    }

    fn measured(points: &[(f64, f64)]) -> Vec<WireSnPoint> {
        points.iter().map(|&(cycles, amplitude_pa)| WireSnPoint { cycles, amplitude_pa }).collect()
    }

    fn scattered(log_life_sd: f64, survival_percent: f64, tests: Option<u32>) -> WireFatigueConfig {
        let scatter = Some(WireFatigueScatter { log_life_sd, survival_percent, tests });
        WireFatigueConfig { scatter, ..oracle_config(-1.0, WireMeanStressCorrection::Goodman) }
    }

    fn close(got: f64, want: f64) -> bool {
        (got - want).abs() <= 1e-9 * want.abs().max(1.0)
    }

    fn solve(job: &WireJob) -> SolveOutput {
        crate::SimBackend::solve(&crate::FieldCraftBackend, job, &mut crate::no_progress()).expect("solves")
    }

    const CORRECTIONS: [WireMeanStressCorrection; 5] = [
        WireMeanStressCorrection::None,
        WireMeanStressCorrection::Goodman,
        WireMeanStressCorrection::Gerber,
        WireMeanStressCorrection::Soderberg,
        WireMeanStressCorrection::SmithWatsonTopper,
    ];

    /// Closed-form amplitude `|1 − R|/2 σ_vM` and tensile mean `max(tr, σ₁, 0)` of the mean tensor.
    #[test]
    fn cycles_of_known_stress_states_match_their_closed_forms() {
        let (s3, root) = (3.0f64.sqrt(), 100e6);
        // (what, R, stress, [amplitude, tensile mean, trace of the mean, peak von Mises])
        let cases: [(&str, f64, [f64; 6], [f64; 4]); 11] = [
            ("pull, R = 0", 0.0, [2.0, 0.0, 0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 2.0]),
            ("push, R = 0", 0.0, [-2.0, 0.0, 0.0, 0.0, 0.0, 0.0], [1.0, 0.0, -1.0, 2.0]),
            ("push, R = -1", -1.0, [-2.0, 0.0, 0.0, 0.0, 0.0, 0.0], [2.0, 0.0, 0.0, 2.0]),
            // The other end is +4: the mean is tensile although the solved load compresses.
            ("push, R = -2", -2.0, [-2.0, 0.0, 0.0, 0.0, 0.0, 0.0], [3.0, 1.0, 1.0, 4.0]),
            ("pull, R = 0.5", 0.5, [0.0, 0.0, 4.0, 0.0, 0.0, 0.0], [1.0, 3.0, 3.0, 4.0]),
            // Pure shear: √3 τ, whichever way it turns. Its mean counts as the principal tension τ_m.
            ("shear, R = -1", -1.0, [0.0, 0.0, 0.0, 2.0, 0.0, 0.0], [2.0 * s3, 0.0, 0.0, 2.0 * s3]),
            ("shear, R = 0", 0.0, [0.0, 0.0, 0.0, 0.0, -2.0, 0.0], [s3, 1.0, 0.0, 2.0 * s3]),
            // Outside of a closed thin cylinder: hoop 2, axial 1. σ_vM = √3, trace 3.
            ("cylinder under pressure", 0.0, [2.0, 1.0, 0.0, 0.0, 0.0, 0.0], [0.5 * s3, 1.5, 1.5, s3]),
            ("cylinder under outside pressure", 0.0, [-2.0, -1.0, 0.0, 0.0, 0.0, 0.0], [0.5 * s3, 0.0, -1.5, s3]),
            // A shaft twisted under a steady squeeze still has a principal tension: here 3.
            ("shear with compression", 0.0, [-4.0, -4.0, 0.0, 10.0, 0.0, 0.0], [0.5 * 316.0f64.sqrt(), 3.0, -4.0, 316.0f64.sqrt()]),
            ("equal on all sides", 0.0, [2.0, 2.0, 2.0, 0.0, 0.0, 0.0], [0.0, 3.0, 3.0, 0.0]),
        ];
        for (what, r, s, [amplitude, mean, trace, peak]) in cases {
            let c = Cycle::new(r, &s.map(|v| v * root));
            assert!(close(c.amplitude, amplitude * root) && close(c.mean, mean * root), "{what}: {c:?}");
            assert!(close(c.mean_trace, trace * root) && close(c.peak, peak * root), "{what}: {c:?}");
        }
    }

    /// `S` with ratio `R` and `R S` with ratio `1/R` are one cycle solved at its two ends, so a
    /// ratio above 1 is covered by solving the end with the larger load.
    #[test]
    fn solving_the_other_end_of_the_cycle_gives_the_same_life() {
        let states = [[3.0, -1.0, 0.5, 2.0, -0.7, 0.3], [-3.0, 0.0, 0.0, 0.0, 0.0, 0.0], [1.0, 1.0, -4.0, 0.0, 0.0, 2.5]];
        for s in states.map(|s| s.map(|v| v * 40e6)) {
            for r in [-10.0, -2.0, -1.5, -1.0, -0.4, 0.1, 0.5, 0.9, 2.0, 5.0] {
                let (a, b) = (Cycle::new(r, &s), Cycle::new(1.0 / r, &s.map(|v| v * r)));
                for (x, y) in [(a.amplitude, b.amplitude), (a.mean, b.mean), (a.mean_trace, b.mean_trace), (a.peak, b.peak)] {
                    assert!((x - y).abs() < 1e-6, "R = {r}: {a:?} vs {b:?}");
                }
            }
        }
    }

    /// Over a sweep of ratios and stresses of both signs, for the assumed and a measured curve: the
    /// design-life factor passes exactly when the design life is met, the endurance factor exactly
    /// when the life is infinite, and a pull never outlives the same push (for `R > −1`).
    #[test]
    fn safety_factors_and_lives_agree_over_a_sweep() {
        for mean_stress in CORRECTIONS {
            for sn_curve in [Vec::new(), measured(&[(2e3, 420e6), (4e4, 300e6), (3e6, 210e6)])] {
                let cfg = WireFatigueConfig { design_cycles: 5e4, sn_curve, ..oracle_config(-1.0, mean_stress) };
                validate(&cfg).expect("valid");
                let c = Curve::new(&cfg, Some(350e6));
                for i in -20..=19 {
                    let r = f64::from(i) * 0.1;
                    if i == 10 {
                        continue;
                    }
                    let mut last = f64::INFINITY;
                    for k in 1..120 {
                        let sigma = f64::from(k) * 5.13e6;
                        let (pull, push) = (c.evaluate(&axial(r, sigma)), c.evaluate(&axial(r, -sigma)));
                        for p in [pull, push] {
                            assert_eq!(p.sf >= 1.0, p.life >= 5e4, "{mean_stress:?} R {r} σ {sigma}: {p:?}");
                            assert_eq!(p.endurance_sf >= 1.0, p.infinite, "{mean_stress:?} R {r} σ {sigma}: {p:?}");
                        }
                        if r > -1.0 {
                            assert!(pull.life <= push.life, "{mean_stress:?} R {r} σ {sigma}: {pull:?} vs {push:?}");
                        }
                        assert!(pull.life <= last, "{mean_stress:?} R {r} σ {sigma}: life rose with stress");
                        last = pull.life;
                    }
                }
            }
        }
    }

    /// A measured curve is read along straight log–log lines through its points, continued past
    /// both ends, with an infinite life only at or below the endurance limit.
    #[test]
    fn a_measured_curve_is_followed_through_its_points() {
        let cfg = WireFatigueConfig {
            sn_curve: measured(&[(1e4, 400e6), (1e5, 300e6), (1e7, 240e6)]),
            ..oracle_config(-1.0, WireMeanStressCorrection::Goodman)
        };
        validate(&cfg).expect("valid");
        let c = Curve::new(&cfg, None);
        for (n, s) in [(1e4, 400e6), (1e5, 300e6), (1e7, 240e6)] {
            assert!((c.life(s) / n - 1.0).abs() < 1e-9, "{s}: {}", c.life(s));
            assert!((c.allowable_stress_at_cycles(n) / s - 1.0).abs() < 1e-12);
        }
        // Half way along the first segment on log axes.
        assert!((c.life((400e6f64 * 300e6).sqrt()).log10() - 4.5).abs() < 1e-9);
        // The last segment falls by 0.8 in a factor 100: one more step from 1e7 leads to 192 MPa,
        // below the limit of 200 MPa, so the finite life ends on the way.
        let n = 1e7 * (201e6f64 / 240e6).powf(2.0 / 0.8f64.log10());
        assert!((c.life(201e6) / n - 1.0).abs() < 1e-9);
        assert_eq!(c.life(200e6), f64::INFINITY);
        // The first segment meets 10³ cycles at 400 · 4/3 = 533 MPa, above S_ut = 500 MPa.
        assert_eq!(c.cutoff_pa(), 500e6);
        assert!(c.life(499e6) > 1e3 && c.life(500e6) == 1.0);
        // The assumed line of the same material is not used.
        assert!(c.life(300e6) > 3.0 * basquin_life_exact(300e6, ORACLE_SUT_PA, ORACLE_SE_PA, 1e6));
    }

    /// The elastic, perfectly plastic drop of the mean at a yielded spot: `S_y − σ_a`, never below
    /// zero, and no change while the peak stays elastic.
    #[test]
    fn local_yield_lowers_the_mean_to_what_yield_leaves() {
        // R = 0 at 400 MPa, S_y = 250 MPa: σ_a = 200, mean 200 → 50 MPa.
        let c = axial(0.0, 400e6).after_yielding(250e6).expect("yields");
        assert!(close(c.mean, 50e6) && close(c.amplitude, 200e6), "{c:?}");
        // R = 0 at 600 MPa: σ_a = 300 alone passes yield.
        assert_eq!(axial(0.0, 600e6).after_yielding(250e6).expect("yields").mean, 0.0);
        assert_eq!(axial(0.0, 250e6).after_yielding(250e6), None);
        assert_eq!(axial(-1.0, 400e6).after_yielding(250e6), None, "no mean stress to lose");
    }

    /// The same bar pulled and pushed. Under 0 to −300 MPa the mean is compressive: no Goodman
    /// penalty, SF = 200/150. Solved at −100 MPa with R = −2, the other end pulls at 200 MPa:
    /// σ_a = 150, σ_m = 50, SF = 1 / (150/200 + 50/500).
    #[test]
    fn a_pushed_bar_is_not_read_as_a_pulled_one() {
        let goodman = |r| oracle_config(r, WireMeanStressCorrection::Goodman);
        for (what, sigma, r, sf, mean, trace) in [
            ("pulled", 240e6, 0.0, 1.0 / (120.0 / 200.0 + 120.0 / 500.0), 120e6, 120e6),
            ("pushed", -240e6, 0.0, 200.0 / 120.0, 0.0, -120e6),
            ("pushed, R = -2", -100e6, -2.0, 1.0 / (150.0 / 200.0 + 50.0 / 500.0), 50e6, 50e6),
            ("pulled, R = -2", 100e6, -2.0, 200.0 / 150.0, 0.0, -50e6),
        ] {
            let out = solve(&oracle_bar_job("signed-bar", sigma, goodman(r)));
            let f = out.summary.fatigue.expect("fatigue summary");
            assert!((f.min_fatigue_sf - sf).abs() < 1e-3 * sf, "{what}: {f:?}");
            let g = f.governing.expect("governing point");
            assert!((g.mean_pa - mean).abs() < 1e5 && (g.mean_trace_pa - trace).abs() < 1e5, "{what}: {g:?}");
        }
    }

    /// The end of the cycle that was not solved can be the one that yields: at R = −2 the bar at
    /// 150 MPa swings to −300 MPa, past S_y = 250 MPa.
    #[test]
    fn yielding_at_the_unsolved_end_of_the_cycle_is_reported() {
        let out = solve(&oracle_bar_job("other-end", 150e6, oracle_config(-2.0, WireMeanStressCorrection::Goodman)));
        assert!(
            out.summary.warnings.iter().any(|w| w.contains("300.0 MPa at the higher end of the cycle") && w.contains("static yield strength")),
            "{:?}",
            out.summary.warnings
        );
    }

    /// Mean safety factor of the surface nodes `at` picks.
    fn mean_sf(out: &SolveOutput, at: impl Fn([f64; 3]) -> bool) -> f64 {
        let sf = &out.surface_field.field(0, FIELD_FATIGUE_SF).expect("SF field").values;
        let picked: Vec<f64> =
            out.surface_field.positions_m.iter().zip(sf).filter(|(p, _)| at(p.map(f64::from))).map(|(_, &v)| f64::from(v)).collect();
        assert!(picked.len() > 10, "{} nodes", picked.len());
        picked.iter().sum::<f64>() / picked.len() as f64
    }

    /// A round shaft twisted from zero to τ = T r / J at its surface: σ_a = √3 τ/2 and a mean that
    /// counts as the principal tension τ/2, whichever way it is twisted.
    #[test]
    fn a_twisted_shaft_matches_its_closed_form() {
        let (r, torque) = (0.01f64, 200.0);
        let tau = torque * r / (std::f64::consts::PI * r.powi(4) / 2.0);
        let exact = 1.0 / (3.0f64.sqrt() * tau / 2.0 / ORACLE_SE_PA + tau / 2.0 / ORACLE_SUT_PA);
        for turn in [torque, -torque] {
            let mut job = crate::oracles::torsion_job();
            for load in &mut job.loads {
                if let fx_sim_wire::WireLoad::RemoteLoad { moment_n_m, .. } = load {
                    *moment_n_m = [0.0, 0.0, turn];
                }
            }
            job.fatigue = Some(oracle_config(0.0, WireMeanStressCorrection::Goodman));
            let got = mean_sf(&solve(&job), |p| p[0].hypot(p[1]) > 0.9999 * r && (0.025..0.075).contains(&p[2]));
            assert!((got - exact).abs() < 0.02 * exact, "{got} vs {exact}");
        }
    }

    /// A closed thick cylinder (r_o = 2 r_i) under pressure from zero to `p` (Lamé). Inside
    /// pressure gives 5/3, −1 and 1/3 p at the bore: σ_vM = 4/√3 p, trace p, so the principal mean
    /// 5/6 p governs. Outside pressure gives −8/3, 0 and −4/3 p: the same σ_vM, all compressive.
    #[test]
    fn a_closed_cylinder_under_pressure_matches_its_closed_form() {
        let p = 100e6;
        let amplitude = 2.0 / 3.0f64.sqrt() * p;
        // (face, radius that carries the end force, tensile mean at the bore)
        for (face, radius, mean) in [("INNER_CYL", 0.02f64, 5.0 / 6.0 * p), ("OUTER_CYL", -0.04, 0.0)] {
            let pressure =
                fx_sim_wire::WireLoad::Pressure { name: "Pressure".into(), face_names: vec![face.into()], face_refs: Vec::new(), pressure_pa: p };
            let end = fx_sim_wire::WireLoad::ForceOnFaces {
                name: "End cap".into(),
                face_names: vec!["Z_MAX".into()],
                face_refs: Vec::new(),
                force_n: [0.0, 0.0, radius.signum() * p * std::f64::consts::PI * radius * radius / 4.0],
            };
            let mut job = crate::quarter_cylinder_job("closed-cylinder", vec![pressure, end]);
            job.constraints.pop();
            job.fatigue = Some(oracle_config(0.0, WireMeanStressCorrection::Goodman));
            let exact = 1.0 / (amplitude / ORACLE_SE_PA + mean / ORACLE_SUT_PA);
            let got = mean_sf(&solve(&job), |q| q[0].hypot(q[1]) < 0.0201);
            assert!((got - exact).abs() < 0.03 * exact, "{face}: {got} vs {exact}");
        }
    }

    /// Maier's closed and open cylinders under pressure from zero (NACA TN 3495, pp. 17–18): an
    /// axial stress of half the hoop stress did not change the hoop fatigue strength. The strengths
    /// here differ by 7%, on the safe side; the von Mises peak alone puts them 15% apart the other way.
    #[test]
    fn an_axial_stress_of_half_the_hoop_stress_hardly_changes_the_strength() {
        let c = curve(WireMeanStressCorrection::Goodman, None);
        let c = Curve { endurance_pa: 0.5 * c.ultimate_pa, ..c };
        let strength = |axial_part: f64| c.evaluate(&Cycle::new(0.0, &[100e6, axial_part * 100e6, 0.0, 0.0, 0.0, 0.0])).endurance_sf;
        let ratio = strength(0.5) / strength(0.0);
        assert!((ratio - 1.5 / (0.75f64.sqrt() + 0.75)).abs() < 1e-9 && ratio > 0.92 && ratio < 1.0, "{ratio}");
    }

    /// A cantilever bent by a tip force cycling from zero: σ = ±6 F (L − x) / (b h²) on its two
    /// faces. Half way along, F = 2000/3 N gives ±200 MPa, so σ_a = 100 on both faces and σ_m =
    /// 100 on the pulled one only: SF = 1 / (100/200 + 100/500) there and 2 on the pushed one.
    #[test]
    fn a_bent_bar_lasts_longer_on_its_pushed_face() {
        let mut job = oracle_bar_job("bent-bar", 0.0, oracle_config(0.0, WireMeanStressCorrection::Goodman));
        job.mesh.target_size_m = Some(0.004);
        job.loads = vec![fx_sim_wire::WireLoad::ForceOnFaces {
            name: "Tip".into(),
            face_refs: Vec::new(),
            face_names: vec!["X_MAX".into()],
            force_n: [0.0, 0.0, -2000.0 / 3.0],
        }];
        let out = solve(&job);
        // SF grows as 1 / (L − x), so nodes either side of mid-length average to its value there.
        let face = |z: f64| mean_sf(&out, |p| (p[2] - z).abs() < 1e-6 && (0.045..0.055).contains(&p[0]));
        let (pulled, pushed) = (face(0.01), face(0.0));
        assert!((pulled - 1.0 / 0.7).abs() < 0.02 * pulled, "pulled face {pulled}");
        assert!((pushed - 2.0).abs() < 0.02 * pushed, "pushed face {pushed}");
    }

    /// The outside of a pressurised closed cylinder and a pushed node next to a weaker pulled one:
    /// the summary names the node with the shortest life, not the one with the highest stress.
    #[test]
    fn the_governing_node_has_the_shortest_life_not_the_highest_stress() {
        let cfg = oracle_config(0.0, WireMeanStressCorrection::Goodman);
        let job = oracle_bar_job("pick", 0.0, cfg.clone());
        let (_, peaks) = evaluate_nodes(&job, &cfg, &uniaxial(&[-420e6, 400e6]), &[]).expect("evaluate").expect("fields");
        // Pushed: σ_eq = 210. Pulled: 200 / (1 − 0.4) = 333 MPa.
        assert_eq!(peaks[0].node, 1);
        assert!(close(peaks[0].point.sigma_eq, 200e6 / 0.6) && close(peaks[0].max_peak, 420e6), "{peaks:?}");
        // After yielding (S_y = 250) the pulled node keeps a mean of 50, σ_eq = 222; the pushed one 210.
        let settled = basquin_life_exact(200e6 / 0.9, ORACLE_SUT_PA, ORACLE_SE_PA, 1e6);
        assert!((peaks[0].yielded_life.expect("yields") / settled - 1.0).abs() < 1e-9, "{peaks:?}");
        // A shell node carries both skins, and the worse one counts whatever their order.
        for skins in [[-300e6, 290e6], [290e6, -300e6]] {
            let mut states = NodalStates::default();
            states.push(skins.map(|s| [s, 0.0, 0.0, 0.0, 0.0, 0.0]));
            let (arrays, peaks) = evaluate_nodes(&job, &cfg, &states, &[]).expect("evaluate").expect("fields");
            assert!(close(peaks[0].point.sigma_eq, 145e6 / (1.0 - 0.29)), "{peaks:?}");
            assert!((arrays.safety_factor[0] - 1.0 / (145.0 / 200.0 + 145.0 / 500.0)).abs() < 1e-9);
        }
    }

    /// Two elements meet at a node with 200 and 400 MPa: the averaged 300 MPa hides a much shorter
    /// life, and the study says so.
    #[test]
    fn a_life_the_mesh_does_not_resolve_is_reported() {
        let element = |label, s: f64| fieldcraft_solver::ElementStress {
            label,
            kind: fieldcraft_model::ElementKind::Tet4,
            points: Vec::new(),
            nodal: vec![[s, 0.0, 0.0, 0.0, 0.0, 0.0]; 4],
            plastic_strain: Vec::new(),
        };
        let run = |a: f64, b: f64| {
            let job = oracle_bar_job("jump", 0.0, WireFatigueConfig { design_cycles: 1e4, ..oracle_config(-1.0, WireMeanStressCorrection::Goodman) });
            let mut summary = solve(&oracle_bar_job("jump", 1e6, oracle_config(-1.0, WireMeanStressCorrection::Goodman))).summary;
            summary.warnings.clear();
            summary.body_summaries.clear();
            let field = StressField {
                states: uniaxial(&[0.5 * (a + b); 8]),
                points: &[[0.0; 3]; 8],
                elements: &[vec![0, 1, 2, 3], vec![0, 5, 6, 7]],
                element_stress: &[element(1, a), element(2, b)],
            };
            evaluate_mesh(&job, &mut summary, &field).expect("evaluates").expect("fields");
            (summary.fatigue.and_then(|f| f.governing).expect("governing"), summary.warnings)
        };
        let (g, warnings) = run(200e6, 400e6);
        let exact = |s| basquin_life_exact(s, ORACLE_SUT_PA, ORACLE_SE_PA, 1e6);
        assert!((g.unaveraged_life_cycles.expect("elements") / exact(400e6) - 1.0).abs() < 1e-9, "{g:?}");
        assert!((g.life_at_110_percent_cycles / exact(330e6) - 1.0).abs() < 1e-9, "{g:?}");
        assert!(warnings.iter().any(|w| w.contains("the mesh is too coarse for the shortest life")), "{warnings:?}");
        assert!(warnings.iter().any(|w| w.contains("linear elements")), "{warnings:?}");
        let (_, warnings) = run(299e6, 301e6);
        assert!(!warnings.iter().any(|w| w.contains("too coarse")), "{warnings:?}");
    }

    /// Every place the model is known to be weak speaks up at the governing point.
    #[test]
    fn weak_lives_carry_a_warning() {
        let run = |sigma: f64, cfg: WireFatigueConfig| solve(&oracle_bar_job("weak", sigma, cfg)).summary.warnings;
        let has = |warnings: &[String], text: &str| warnings.iter().any(|w| w.contains(text));
        // 100 + 100 MPa: Goodman and Smith–Watson–Topper near 125 to 141 MPa, all infinite.
        let quiet = run(200e6, oracle_config(0.0, WireMeanStressCorrection::Goodman));
        assert!(!has(&quiet, "Fatigue"), "{quiet:?}");
        // 245 MPa at R = 0.5: σ_a 61, σ_m 184.
        for (m, name) in [(WireMeanStressCorrection::None, "No mean-stress"), (WireMeanStressCorrection::Gerber, "The Gerber correction")] {
            let cfg = WireFatigueConfig { endurance_pa: 80e6, ..oracle_config(0.5, m) };
            let w = run(245e6, cfg);
            assert!(has(&w, name) && has(&w, "may overstate life"), "{m:?}: {w:?}");
        }
        // Just under the endurance limit: infinite, with a 5% margin.
        assert!(has(&run(190e6, oracle_config(-1.0, WireMeanStressCorrection::Goodman)), "less than a 10% margin"));
        // Finite on the assumed curve, then on measured points, then past their ends.
        let finite = run(240e6, oracle_config(-1.0, WireMeanStressCorrection::Goodman));
        assert!(has(&finite, "the S–N curve is assumed") && has(&finite, "A 10% higher stress"), "{finite:?}");
        let with = |points: &[(f64, f64)]| WireFatigueConfig { sn_curve: measured(points), ..oracle_config(-1.0, WireMeanStressCorrection::Goodman) };
        let inside = run(240e6, with(&[(1e4, 400e6), (1e6, 220e6)]));
        assert!(!has(&inside, "is assumed") && !has(&inside, "outside the measured"), "{inside:?}");
        assert!(has(&inside, "a typical one, not a safe one") && has(&inside, "A 10% higher stress"), "{inside:?}");
        let past = run(210e6, with(&[(1e4, 400e6), (1e6, 220e6)]));
        assert!(has(&past, "outside the measured S–N curve") && !has(&past, "flatten"), "{past:?}");
        let above = run(450e6, with(&[(1e4, 400e6), (1e6, 220e6)]));
        assert!(has(&above, "outside the measured S–N curve") && has(&above, "flatten towards the ultimate"), "{above:?}");
    }

    /// A small amplitude on a mean near or above the ultimate strength: Smith–Watson–Topper alone
    /// calls 750 MPa at R = 0.9 an infinite life (√(37.5 · 750) = 168 MPa) in a 500 MPa material.
    #[test]
    fn a_peak_at_the_ultimate_strength_is_reported_with_every_correction() {
        let warned = |sigma: f64, m: WireMeanStressCorrection| {
            let mut job = oracle_bar_job("static", sigma, oracle_config(0.9, m));
            if m != WireMeanStressCorrection::Soderberg {
                job.material.yield_pa = Option::None;
            }
            let out = solve(&job);
            let told = out.summary.warnings.iter().any(|w| w.contains("reaches the ultimate strength"));
            (told, out.summary.fatigue.expect("fatigue summary").infinite_life)
        };
        use WireMeanStressCorrection::*;
        for m in [None, Goodman, Gerber, Soderberg, SmithWatsonTopper] {
            assert!(warned(750e6, m).0 && warned(500e6, m).0 && !warned(490e6, m).0, "{m:?}");
        }
        assert!(warned(750e6, SmithWatsonTopper).1, "the case no other warning covers");
    }

    /// Triaxial tension 3:3:1 has σ_vM = 2 and σ₁ = 3, which breaks a brittle material first. A free
    /// surface stays within σ₁ = 1.155 σ_vM (at 2:1), which is ordinary at a notch.
    #[test]
    fn a_principal_stress_above_von_mises_is_reported() {
        let cfg = WireFatigueConfig { endurance_pa: 100e6, ..oracle_config(-1.0, WireMeanStressCorrection::Goodman) };
        let c = Curve::new(&cfg, None);
        let warn = |s: [f64; 6]| {
            let cycle = Cycle::new(-1.0, &s.map(|v| v * 60e6));
            let point = c.evaluate(&cycle);
            let peak = BodyPeak {
                node: 0,
                range: (0, 1),
                cycle,
                point,
                max_amplitude: cycle.amplitude,
                max_peak: cycle.peak,
                min_sf: point.sf,
                min_endurance_sf: point.endurance_sf,
                yielded_life: None,
            };
            governing_warnings(&cfg, &c, &peak, None, None, point.life).iter().any(|w| w.contains("cast iron"))
        };
        assert!(warn([3.0, 3.0, 1.0, 0.0, 0.0, 0.0]));
        assert!(!warn([3.0, 0.0, 0.0, 0.0, 0.0, 0.0]) && !warn([2.0, 1.0, 0.0, 0.0, 0.0, 0.0]));
    }

    /// A stress that is not a number once counted as no stress at all, an infinite life.
    #[test]
    fn a_stress_that_is_not_a_number_withholds_fatigue() {
        let job = oracle_bar_job("nan", 100e6, oracle_config(-1.0, WireMeanStressCorrection::Goodman));
        let mut summary = solve(&job).summary;
        summary.fatigue = None;
        let field = StressField { states: uniaxial(&[1e6, f64::NAN]), points: &[], elements: &[], element_stress: &[] };
        assert_eq!(evaluate_mesh(&job, &mut summary, &field).expect("no error"), None);
        assert!(summary.fatigue.is_none());
        assert!(summary.warnings.iter().any(|w| w.contains("Fatigue results withheld")), "{:?}", summary.warnings);
    }

    /// The handbook's worked example (§7.2.6.3): 43 tests, 90% of the population, 99% confidence and
    /// one degree of freedom for the mean give k = 1.8752.
    #[test]
    fn the_tolerance_factor_matches_the_nist_example() {
        assert!((tolerance_factor(1.28155, 2.32635, 43.0, 42.0) - 1.8752).abs() < 1e-4);
        for (p, z) in [(0.5, 0.0), (0.9, 1.281552), (0.97725, 2.0), (0.99, 2.326348), (0.9999, 3.719016)] {
            assert!((normal_quantile(p) - z).abs() < 4.5e-4, "{p}: {}", normal_quantile(p));
        }
        // More tests bring the factor down towards the plain quantile.
        let factor = |tests| life_reduction(&WireFatigueScatter { log_life_sd: 0.359, survival_percent: 97.7, tests });
        assert!((factor(None) - 5.2).abs() < 0.05, "{}", factor(None));
        assert!((factor(Some(9)) - 28.17).abs() < 0.05, "{}", factor(Some(9)));
        assert!(factor(Some(100_000)) < 1.02 * factor(None) && factor(Some(50)) < factor(Some(9)));
        assert!((life_reduction(&WireFatigueScatter { log_life_sd: 2.0, survival_percent: 50.0, tests: None }) - 1.0).abs() < 2e-3);
    }

    /// The chance that `mean − k s` of a line through evenly spaced tests lies below the stress that a
    /// share `Φ(z)` of parts survives, at an end of the tested stresses: `s²` follows `χ²/ν` with
    /// `ν = n − 2`, and the mean of the line there has the variance `1/n + 3(n − 1)/(n(n + 1))`.
    fn confidence_at_the_ends(k: f64, z: f64, tests: f64) -> f64 {
        let (dof, spread) = (tests - 2.0, 1.0 / tests + 3.0 * (tests - 1.0) / (tests * (tests + 1.0)));
        // The normal distribution function, by Simpson's rule.
        let normal = |x: f64| {
            let h = x.clamp(-8.0, 8.0) / 200.0;
            let f = |i: usize| (-0.5 * (h * i as f64).powi(2)).exp() * [1.0, 4.0, 2.0][if i.is_multiple_of(200) { 0 } else { 2 - i % 2 }];
            0.5 + (0..=200).map(f).sum::<f64>() * h / 3.0 / std::f64::consts::TAU.sqrt()
        };
        let (mut total, mut norm) = (0.0, 0.0);
        let steps = 1000;
        let h = (1.0 + 12.0 / (2.0 * dof).sqrt()) / f64::from(steps);
        for i in 1..=steps {
            let s = h * f64::from(i);
            let weight = ((dof - 1.0) * s.ln() - 0.5 * dof * (s * s - 1.0)).exp();
            norm += weight;
            total += weight * normal((k * s - z) / spread.sqrt());
        }
        total / norm
    }

    /// The 95% confidence of the design curve holds at the ends of the tested stresses, where the line
    /// through the tests is least certain, and not only in the middle.
    #[test]
    fn a_design_curve_keeps_its_confidence_at_the_ends_of_the_tests() {
        // For 10 tests at one stress the exact factor for 95% survival is 2.911. At the ends of a line, which
        // also takes a degree of freedom, it has to be more.
        let k = |survival_percent, tests| life_reduction(&WireFatigueScatter { log_life_sd: 1.0, survival_percent, tests: Some(tests) }).log10();
        assert!(k(95.0, 10) > 2.911, "{}", k(95.0, 10));
        for tests in [5, 6, 7, 9, 12, 20, 50, 200] {
            for (percent, z) in [(50.0, 0.0), (90.0, 1.281552), (97.725, 2.0), (99.0, 2.326348), (99.99, 3.719016)] {
                let confidence = confidence_at_the_ends(k(percent, tests), z, f64::from(tests));
                assert!((0.94..0.96).contains(&confidence), "{tests} tests, {percent}%: {confidence}");
            }
        }
    }

    /// A curve that flattens out: a scatter in life alone would leave 98% of the median endurance limit
    /// as an infinite design life for 97.7% of parts. Loewenthal (NASA RP-1123, Table III) recommends
    /// `1 − 0.08 z` of the limit, and between the points the strength drops as along the whole line.
    #[test]
    fn a_design_curve_with_a_flat_end_loses_strength_there_too() {
        let cfg = WireFatigueConfig {
            ultimate_pa: 560e6,
            endurance_pa: 205e6,
            endurance_cycles: 1e8,
            sn_curve: measured(&[(1e4, 300e6), (1e6, 210e6), (1e8, 205e6)]),
            ..scattered(0.359, 97.725, Some(9))
        };
        let (design, median) = (Curve::new(&cfg, None), Curve::median(&cfg, None));
        assert!(design.endurance_pa <= 0.8401 * 205e6 && design.endurance_pa > 0.6 * 205e6, "{}", design.endurance_pa);
        let factor = life_reduction(cfg.scatter.as_ref().expect("scatter"));
        let strength = factor.powf((205.0f64 / 300.0).ln() / 1e4f64.ln());
        for cycles in [1e4, 1e5, 1e6, 1e7, 1e8] {
            let ratio = design.allowable_stress_at_cycles(cycles) / median.allowable_stress_at_cycles(cycles);
            assert!(ratio <= strength * (1.0 + 1e-9), "{cycles}: {ratio} of the median strength, at most {strength}");
        }
        assert!(design.life(201e6) < 1e7, "{}", design.life(201e6));
        // The allowed stress and the life stay inverse to each other, and the life falls with stress.
        for cycles in [2e3, 1e4, 3e5, 1e6, 2e7] {
            let s = design.allowable_stress_at_cycles(cycles);
            assert!((design.life(s) / cycles - 1.0).abs() < 1e-6 || s == design.endurance_pa, "{cycles}: {}", design.life(s));
        }
        let lives: Vec<f64> = (0..200).map(|i| design.life(170e6 + 1e6 * f64::from(i))).collect();
        assert!(lives.windows(2).all(|w| w[1] <= w[0]), "{lives:?}");
        // A curve that starts flat, near the ultimate strength, stays inverse up to its cutoff.
        let round = Curve::new(&WireFatigueConfig { sn_curve: measured(&[(1e3, 400e6), (1e4, 390e6), (1e6, 220e6)]), ..cfg.clone() }, None);
        for cycles in [1.0, 5.0, 20.0, 45.0, 60.0, 300.0, 5e3] {
            let s = round.allowable_stress_at_cycles(cycles) * (1.0 - 1e-9);
            assert!(round.life(s) > cycles * (1.0 - 1e-6), "{cycles}: {} MPa lasts {}", s * 1e-6, round.life(s));
        }
        // On a steep curve the usual scatter of the limit is the larger reduction.
        let steep = WireFatigueConfig { sn_curve: measured(&[(1e3, 250e6), (1e8, 205e6)]), ..cfg };
        assert!((Curve::new(&steep, None).endurance_pa / 205e6 - 0.84).abs() < 1e-3);
    }

    /// Curves that are flat throughout lose strength at every life too, not only at the endurance limit.
    #[test]
    fn a_design_curve_on_flat_points_loses_strength_at_every_life() {
        for points in [&[(1e6, 210e6), (1e8, 205e6)][..], &[(1e5, 215e6), (1e6, 210e6), (1e8, 205e6)]] {
            let cfg = WireFatigueConfig {
                ultimate_pa: 560e6,
                endurance_pa: 205e6,
                endurance_cycles: 1e8,
                sn_curve: measured(points),
                ..scattered(0.359, 97.725, Some(9))
            };
            let (design, median) = (Curve::new(&cfg, None), Curve::median(&cfg, None));
            for cycles in [1e5, 1e6, 1e7, 9e7, 1e9] {
                let ratio = design.allowable_stress_at_cycles(cycles) / median.allowable_stress_at_cycles(cycles);
                assert!(ratio <= 0.8401, "{points:?}, {cycles}: {ratio}");
            }
            assert!(design.life(201e6) < 1e6, "{points:?}: {}", design.life(201e6));
        }
    }

    /// The line through nine tests of 75S-T6 sheet starts at 13,000 cycles and 47.6 ksi. Above that, a
    /// design life is the median one over the factor, and not one cycle.
    #[test]
    fn a_design_life_above_the_first_point_is_the_median_over_the_factor() {
        let ksi = 6.894757293168e6;
        let cfg = WireFatigueConfig {
            ultimate_pa: 82.5 * ksi,
            endurance_pa: 24.0 * ksi,
            endurance_cycles: 1e8,
            sn_curve: measured(&[(13_000.0, 47.619 * ksi), (5_886_800.0, 24.0 * ksi)]),
            ..scattered(0.359, 97.7, Some(9))
        };
        let (design, median) = (Curve::new(&cfg, None), Curve::median(&cfg, None));
        let factor = life_reduction(cfg.scatter.as_ref().expect("scatter"));
        for s in [40.0, 47.0, 48.0, 55.0, 62.0] {
            let (got, want) = (design.life(s * ksi), median.life(s * ksi) / factor);
            assert!(want > 1.0 && (got / want - 1.0).abs() < 1e-9, "{s} ksi: {got}, median over factor {want}");
        }
        assert_eq!((design.life(64.0 * ksi), median.life(64.0 * ksi)), (1.0, 1.0));
    }

    /// The share of surviving parts needs a measured curve and a number of tests: the summary says so
    /// when either is missing, and what an infinite design life rests on.
    #[test]
    fn a_design_curve_without_its_evidence_carries_a_warning() {
        let points = measured(&[(1e4, 380e6), (1e6, 210e6)]);
        let run = |stress: f64, points: &[WireSnPoint], tests| {
            let cfg = WireFatigueConfig { sn_curve: points.to_vec(), ..scattered(0.2, 97.7, tests) };
            solve(&oracle_bar_job("evidence", stress, cfg)).summary.warnings
        };
        let has = |warnings: &[String], text: &str| warnings.iter().any(|w| w.contains(text));
        let (untested, assumed, infinite) = ("no number of tests", "lowers an assumed S–N curve", "usual scatter of the endurance limit");
        let out = run(240e6, &points, None);
        assert!(has(&out, untested) && !has(&out, assumed) && !has(&out, infinite), "{out:?}");
        let out = run(240e6, &points, Some(12));
        assert!(!has(&out, untested) && !has(&out, assumed), "{out:?}");
        for tests in [None, Some(12)] {
            let out = run(240e6, &[], tests);
            assert!(has(&out, assumed) && !has(&out, "% confidence"), "{out:?}");
        }
        let out = run(50e6, &points, Some(12));
        assert!(has(&out, infinite), "{out:?}");
        let out = run(400e6, &points, Some(12));
        assert!(has(&out, "do not hold out there"), "{out:?}");
    }

    /// The design curve is the median curve with every life divided by one factor on a steep straight line, and
    /// with less on a flat one or where the curve flattens out. A stress just under the median endurance limit is no
    /// longer cleared, and the summary shows both lives.
    #[test]
    fn a_design_curve_shortens_every_life_and_lowers_the_limit() {
        for (steep, points) in
            [(false, Vec::new()), (true, measured(&[(1e4, 380e6), (2e5, 210e6)])), (false, measured(&[(1e4, 380e6), (1e5, 280e6), (2e6, 210e6)]))]
        {
            let cfg = WireFatigueConfig { sn_curve: points, ..scattered(0.2, 97.7, Some(20)) };
            let (design, median) = (Curve::new(&cfg, None), Curve::median(&cfg, None));
            let factor = life_reduction(cfg.scatter.as_ref().expect("scatter"));
            for s in [215e6, 260e6, 330e6, 370e6] {
                let shorter = median.life(s) / design.life(s) / factor;
                assert!(shorter > 1.0 - 1e-9 && (!steep || shorter < 1.0 + 1e-9), "{s}: {} {}", median.life(s), design.life(s));
            }
            assert!(design.endurance_pa < median.endurance_pa);
            assert_eq!(median.life(199e6), f64::INFINITY);
            let near = design.life(199e6);
            assert!(near.is_finite() && near > design.life(201e6), "{near}");
            assert_eq!(design.life(0.999 * design.endurance_pa), f64::INFINITY);
            // The safety factor for the design life and the damage read the design curve.
            let point = design.evaluate(&axial(-1.0, 240e6));
            let at_limit = design.evaluate(&axial(-1.0, 240e6 * point.sf));
            assert!((at_limit.life / cfg.design_cycles - 1.0).abs() < 1e-6 || at_limit.life == f64::INFINITY, "{at_limit:?}");
        }
        let run = |cfg: WireFatigueConfig| solve(&oracle_bar_job("design", 240e6, cfg)).summary;
        let median = run(oracle_config(-1.0, WireMeanStressCorrection::Goodman)).fatigue.expect("fatigue");
        let summary = run(scattered(0.2, 97.7, None));
        let f = summary.fatigue.expect("fatigue");
        assert!((f.median_life_cycles.expect("median") / median.min_life_cycles - 1.0).abs() < 1e-6 && median.median_life_cycles.is_none());
        let factor = life_reduction(&WireFatigueScatter { log_life_sd: 0.2, survival_percent: 97.7, tests: None });
        let shorter = median.min_life_cycles / f.min_life_cycles;
        assert!(shorter >= factor * (1.0 - 1e-6), "{f:?}");
        assert!((f.max_damage / median.max_damage / shorter - 1.0).abs() < 1e-6, "{f:?}");
    }

    /// Published lengths, read off the figures at round strengths; none outside the published range.
    #[test]
    fn notch_lengths_follow_the_published_curves() {
        let ksi = 6.894757293168e6;
        let root = |m, s: f64| neuber_length_root(m, s * ksi).map(|v| v / 0.0254f64.sqrt());
        let close = |a: Option<f64>, b: f64| a.is_some_and(|a| (a - b).abs() < 1e-9);
        assert!(close(root(WireNotchMaterial::Steel, 100.0), 0.0625) && close(root(WireNotchMaterial::Steel, 105.0), 0.05875));
        assert!(close(root(WireNotchMaterial::AluminiumHeatTreated, 80.0), 0.129));
        assert!(close(root(WireNotchMaterial::AluminiumStrainHardened, 20.0), 0.255));
        for (m, low, high) in [
            (WireNotchMaterial::Steel, 49.0, 251.0),
            (WireNotchMaterial::AluminiumHeatTreated, 13.9, 91.0),
            (WireNotchMaterial::AluminiumStrainHardened, 11.0, 46.0),
        ] {
            assert!(root(m, low).is_none() && root(m, high).is_none(), "{m:?}");
            let steps: Vec<f64> = (0..=100).filter_map(|i| root(m, low + 1.1 + (high - low - 2.2) * f64::from(i) / 100.0)).collect();
            assert!(steps.len() == 101 && steps.windows(2).all(|w| w[1] < w[0]), "{m:?}: stronger means shorter");
        }
    }

    /// The allowance for small notches never touches the verdict. It changes nothing on a uniform bar
    /// or a bent one, and is refused where the surface carries the load or no length is published.
    #[test]
    fn a_part_without_a_notch_gets_no_notch_allowance() {
        let with = |cfg: WireFatigueConfig, m| WireFatigueConfig { notch_material: Some(m), ..cfg };
        let base = oracle_config(-1.0, WireMeanStressCorrection::Goodman);
        let plain = solve(&oracle_bar_job("pull", 240e6, base.clone())).summary.fatigue.expect("fatigue");
        let out = solve(&oracle_bar_job("pull", 240e6, with(base.clone(), WireNotchMaterial::Steel))).summary;
        let f = out.fatigue.expect("fatigue");
        let n = f.notch_estimate.as_ref().expect("estimate");
        assert!((n.stress_factor - 1.0).abs() < 2e-3 && (n.life_cycles / f.min_life_cycles - 1.0).abs() < 0.03, "{n:?} {f:?}");
        assert_eq!((f.min_life_cycles, f.max_damage, f.min_fatigue_sf), (plain.min_life_cycles, plain.max_damage, plain.min_fatigue_sf));
        assert!(plain.notch_estimate.is_none());

        let mut bent = oracle_bar_job("bent", 0.0, with(base.clone(), WireNotchMaterial::Steel));
        bent.mesh.target_size_m = Some(0.004);
        bent.loads = vec![fx_sim_wire::WireLoad::RemoteLoad {
            name: "Turn".into(),
            face_names: vec!["X_MAX".into()],
            face_refs: Vec::new(),
            point_m: Some([0.1, 0.005, 0.005]),
            force_n: [0.0; 3],
            moment_n_m: [0.0, 40.0, 0.0],
        }];
        let stress_factor = |job: &WireJob| solve(job).summary.fatigue.and_then(|f| f.notch_estimate).map(|n| n.stress_factor);
        assert!(stress_factor(&bent).is_none_or(|f| f > 0.98), "{:?}", stress_factor(&bent));

        let pressure = |face: &str, pressure_pa: f64, base: &WireFatigueConfig| {
            let load = fx_sim_wire::WireLoad::Pressure { name: "Pressure".into(), face_names: vec![face.into()], face_refs: Vec::new(), pressure_pa };
            let mut job = crate::quarter_cylinder_job("pressed", vec![load]);
            job.fatigue = Some(with(base.clone(), WireNotchMaterial::Steel));
            solve(&job).summary
        };
        let inside = pressure("INNER_CYL", 60e6, &base);
        assert!(inside.fatigue.expect("fatigue").notch_estimate.is_none());
        assert!(inside.warnings.iter().any(|w| w.contains("carries a load on its surface")), "{:?}", inside.warnings);
        // Pressed from outside the bore is free, and its stress falls inwards like at a mild notch.
        let n = pressure("OUTER_CYL", 60e6, &base).fatigue.and_then(|f| f.notch_estimate).expect("estimate");
        assert!((0.9..0.999).contains(&n.stress_factor) && n.position_m[0].hypot(n.position_m[1]) < 0.0201, "{n:?}");

        // A long life is not an infinite one: the warning gives its number.
        let long = WireFatigueConfig { endurance_pa: 1e6, endurance_cycles: 1e14, ..base.clone() };
        let out = pressure("OUTER_CYL", 1e6, &long);
        let n = out.fatigue.and_then(|f| f.notch_estimate).expect("estimate");
        let told = out.warnings.iter().find(|w| w.contains("Neuber's allowance")).expect("a warning");
        assert!(n.life_cycles > INFINITE_LIFE && !told.contains("infinite"), "{n:?} {told}");

        let weak = WireFatigueConfig { ultimate_pa: 300e6, endurance_pa: 100e6, ..base };
        let out = solve(&oracle_bar_job("weak", 150e6, with(weak, WireNotchMaterial::Steel))).summary;
        assert!(out.fatigue.expect("fatigue").notch_estimate.is_none());
        assert!(out.warnings.iter().any(|w| w.contains("no notch length is published")), "{:?}", out.warnings);
    }

    #[test]
    fn basquin_line_passes_through_its_anchors() {
        let c = curve(WireMeanStressCorrection::None, None);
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
        let at = |m, y| curve(m, y).sigma_eq(&axial(0.0, 300e6));
        assert!((at(WireMeanStressCorrection::None, None) - 150e6).abs() < 1e-3);
        assert!((at(WireMeanStressCorrection::Goodman, None) - 150e6 / 0.7).abs() < 1e-3);
        assert!((at(WireMeanStressCorrection::Gerber, None) - 150e6 / (1.0 - 0.09)).abs() < 1e-3);
        assert!((at(WireMeanStressCorrection::Soderberg, Some(250e6)) - 150e6 / (1.0 - 0.6)).abs() < 1e-3);
        // Soderberg without a yield stress falls back to S_ut (= Goodman).
        assert!((at(WireMeanStressCorrection::Soderberg, None) - 150e6 / 0.7).abs() < 1e-3);
        // A compressive mean (R = -2: σ_m = -σ_max/2) is not credited.
        let c = curve(WireMeanStressCorrection::Goodman, None);
        assert!((c.sigma_eq(&axial(-2.0, 100e6)) - 150e6).abs() < 1e-3);
        // A mean at S_ut holds the denominator at 1e-6 instead of dividing by zero.
        assert!(c.sigma_eq(&axial(0.99, 1e12)).is_finite());
        // Smith–Watson–Topper at R = 0: √(150 · 300) MPa.
        assert!((at(WireMeanStressCorrection::SmithWatsonTopper, None) - (150e6f64 * 300e6).sqrt()).abs() < 1e-3);
    }

    #[test]
    fn evaluate_clamps_every_output() {
        let c = curve(WireMeanStressCorrection::Goodman, None);
        for s in [0.0, -5.0, 1.0, 1e3, 199e6, 200e6, 300e6, 449e6, 450e6, 1e12, f64::INFINITY, f64::NAN] {
            let p = c.evaluate(&axial(-1.0, s));
            assert!((0.0..=9.0).contains(&p.log_life), "{s}: {p:?}");
            assert!((0.0..=MAX_DAMAGE).contains(&p.damage), "{s}: {p:?}");
            assert!((0.0..=MAX_FATIGUE_SF).contains(&p.sf), "{s}: {p:?}");
            assert!(p.life >= 1.0, "{s}: {p:?}");
            assert_eq!(p.infinite, p.life == f64::INFINITY, "{s}: {p:?}");
        }
        // Zero stress: infinite life (shown as log10 N = 9), no damage, SF capped at 15.
        let p = c.evaluate(&axial(-1.0, 0.0));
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
            ("one point", WireFatigueConfig { sn_curve: measured(&[(1e4, 400e6)]), ..ok.clone() }),
            ("too many points", {
                let points: Vec<_> = (0..=MAX_SN_POINTS).map(|i| (1e4 + i as f64, 400e6 - i as f64)).collect();
                WireFatigueConfig { sn_curve: measured(&points), ..ok.clone() }
            }),
            ("rising points", WireFatigueConfig { sn_curve: measured(&[(1e4, 300e6), (1e5, 400e6)]), ..ok.clone() }),
            ("flat points", WireFatigueConfig { sn_curve: measured(&[(1e4, 300e6), (1e5, 300e6)]), ..ok.clone() }),
            ("unsorted points", WireFatigueConfig { sn_curve: measured(&[(1e5, 300e6), (1e4, 250e6)]), ..ok.clone() }),
            ("point NaN", WireFatigueConfig { sn_curve: measured(&[(1e4, f64::NAN), (1e5, 250e6)]), ..ok.clone() }),
            ("point below one cycle", WireFatigueConfig { sn_curve: measured(&[(0.5, 400e6), (1e5, 250e6)]), ..ok.clone() }),
            ("point above Sut", WireFatigueConfig { sn_curve: measured(&[(1e3, 501e6), (1e5, 250e6)]), ..ok.clone() }),
            ("point below Se", WireFatigueConfig { sn_curve: measured(&[(1e4, 400e6), (1e7, 199e6)]), ..ok.clone() }),
            ("sd NaN", scattered(f64::NAN, 97.7, None)),
            ("sd 0", scattered(0.0, 97.7, None)),
            ("sd 3", scattered(3.0, 97.7, None)),
            ("survival below half", scattered(0.2, 49.0, None)),
            ("survival 100", scattered(0.2, 100.0, None)),
            ("survival NaN", scattered(0.2, f64::NAN, None)),
            ("4 tests", scattered(0.2, 97.7, Some(4))),
            ("scatter on a flat curve", WireFatigueConfig { endurance_pa: 480e6, ..scattered(0.2, 97.7, None) }),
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
        let p = c.evaluate(&axial(-1.0, sigma));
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
        // Yielding caps the peak stress but not the range of the cycles after it, and the stress no
        // longer follows the load.
        let warned = |text: &str| out.summary.warnings.iter().any(|w| w.contains(text));
        assert!(warned("this study yields") && warned("does not follow the load in proportion"), "{:?}", out.summary.warnings);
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
        assert!((cg.evaluate(&axial(0.8, 200e6)).sf - goodman_expected).abs() < 1e-9);
        assert!((cs.evaluate(&axial(0.8, 200e6)).sf - soderberg_expected).abs() < 1e-9);
        assert!((cgb.evaluate(&axial(0.8, 200e6)).sf - gerber_expected).abs() < 1e-9);
        let gerber_sf = cgb.evaluate(&axial(0.8, 200e6)).sf;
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
        assert!((steel_curve.sigma_eq(&axial(0.0, 150e6)) - expected_eq).abs() < 1e-3);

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
    fn fatigue_classifies_each_node_before_rounding_and_surface_remapping() {
        let cfg = oracle_config(-1.0, WireMeanStressCorrection::Goodman);
        let job = oracle_bar_job("knee", ORACLE_SE_PA, cfg.clone());
        // Two distinct stresses become the same displayed f32 stress at the knee.
        let vm = [ORACLE_SE_PA - 1.0, ORACLE_SE_PA + 1.0];
        assert_eq!(vm[0] as f32, vm[1] as f32);
        let (arrays, _) = evaluate_nodes(&job, &cfg, &uniaxial(&vm), &[]).expect("evaluate").expect("fields");
        assert_eq!(arrays.damage[0], 0.0);
        assert!(arrays.damage[1] > 1.0);
        let mut frame = SurfaceFrame {
            label: "Static".into(),
            displacements_m: vec![[0.0; 3]; 2],
            max_displacement_m: 0.0,
            fields: vec![],
            value: None,
            sample_index: None,
        };
        arrays.add_to_frame(&mut frame, [1, 0].into_iter()).expect("surface");
        let values = |name: &str| &frame.fields.iter().find(|f| f.name == name).expect("field").values;
        assert_eq!(values(FIELD_FATIGUE_DAMAGE), &[1.0_f32, 0.0]);
        assert_eq!(values(FIELD_FATIGUE_LOG_LIFE), &[6.0_f32, 9.0]);
    }

    #[test]
    fn volume_fatigue_arrays_and_vtu_append_helper_respect_per_body_materials() {
        let cfg = oracle_config(0.0, WireMeanStressCorrection::Soderberg);
        let job = steel_and_spacer_job(true, Some(30e6), None);
        let vm = [150e6, 150e6, 0.0, 0.0];
        let (arrays, _) = evaluate_nodes(&job, &cfg, &uniaxial(&vm), &[2, 2]).expect("ok").expect("present");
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
        assert_eq!(evaluate_nodes(&no_yield, &cfg, &uniaxial(&[150e6, 150e6, 20e6, 0.0]), &[2, 2]).expect("ok"), None);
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
