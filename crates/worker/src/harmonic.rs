//! Phase 4C harmonic (steady-state frequency response) analysis.
//!
//! A harmonic study shares the static pipeline's validation, meshing, face grouping, supports
//! and ties ([`crate::prepare_model`]) and solves one FieldCraft `Harmonic` step (`"harmonic"`)
//! with [`fieldcraft_solver::solve_harmonic`]: every mechanical load acts as `F cos(ωt)` at each
//! frequency of the sweep, and the complex amplitude `U = X + iY` of the damped response
//! `(K (1 + iη) − ω² M) U = F` is solved directly per frequency. The study's damping ratio `ζ`
//! is applied as the structural loss factor `η = 2 ζ`, which damps every mode by `ζ` at its own
//! resonance (Craig & Kurdila, *Fundamentals of Structural Dynamics*, 2nd ed., 2006, §3.4).
//!
//! Like a modal study, a harmonic study needs a density on every body; a free or partly
//! supported body is valid (inertia holds it at every frequency above zero), so the static
//! six-motion check is skipped. Supports hold their degrees of freedom at zero: a prescribed
//! (base) motion is refused.
//!
//! Results:
//! - [`WireHarmonicSummary`]: per frequency the largest nodal amplitude `|U|` over the mesh and
//!   the phase of the dominant component at that node; the peak of the sweep.
//! - `surface_field.bin` (`FXSF` v2): up to [`MAX_HARMONIC_FRAMES`] frequencies (evenly thinned,
//!   always keeping the first, the peak and the last), labelled `"204.0 Hz"`. Each frame's
//!   displacements are the real response at the phase of its peak node,
//!   `Re(U e^{−iφ}) = X cos φ + Y sin φ`, so the deformed shape shows the largest deflection
//!   rather than a zero crossing; `disp_mag` is `|U|` and `disp_x/y/z` the component amplitudes
//!   `|U_x|, |U_y|, |U_z|` (metres).
//! - `mesh.vtu`, when asked for: the peak frequency's response shape and amplitudes.
//!
//! Oracle (single-degree-of-freedom resonance, Craig & Kurdila §3.4): with hysteretic damping the
//! amplitude peaks at the undamped natural frequency, where it is `Q = 1/η = 1/(2ζ)` times the
//! static deflection of that mode.

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::PI;
use std::time::Instant;

use fieldcraft_model::{Damping, Harmonic, Procedure, Spacing};
use fieldcraft_solver::{HarmonicFrame, HarmonicOptions, solve_harmonic};
use fx_sim_wire::{
    FieldLocation, PROTOCOL_VERSION, SurfaceFrame, WireConstraint, WireHarmonicPoint, WireHarmonicSummary, WireJob, WireLoad, WireResultSummary,
    WireStage,
};

use crate::assembly::Assembly;
use crate::errors::WorkerError;
use crate::nonlinear::{label_decimals, thin_indices};
use crate::oracles::{self, Check, OracleResult};
use crate::{
    HARMONIC_STEP, Prepared, ProgressSink, SolveOutput, SurfaceMesh, active_loads, count_body_summaries, diagnostics, label_index, scalar_field,
    solver_limits, surface_tie_warnings, validate_common, vec3_norm, vtu, worker_info,
};

/// Most frequencies one harmonic sweep may take.
pub const MAX_HARMONIC_POINTS: u32 = 200;

/// Most surface frames a harmonic result carries.
pub const MAX_HARMONIC_FRAMES: usize = 32;

/// Advice when a harmonic study has nothing to excite it.
pub const NO_LOAD_HINT: &str = "Add a force, pressure, remote load, bearing load or gravity: a harmonic study sweeps how the part responds to them.";

/// The frequency sweep of a harmonic study.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HarmonicSettings {
    pub start_hz: f64,
    pub stop_hz: f64,
    pub points: u32,
    pub damping_ratio: f64,
    pub log_spacing: bool,
}

impl HarmonicSettings {
    /// FieldCraft's harmonic step: every load at phase 0, the damping ratio as the structural
    /// loss factor `η = 2 ζ`.
    pub fn procedure(&self) -> Procedure {
        Procedure::Harmonic(Harmonic {
            start_hz: self.start_hz,
            stop_hz: self.stop_hz,
            points: self.points,
            spacing: if self.log_spacing { Spacing::Log } else { Spacing::Linear },
            damping: Damping { alpha: 0.0, beta: 0.0, structural: 2.0 * self.damping_ratio },
            phases: Vec::new(),
        })
    }

    /// The value checks of the sweep.
    pub fn validate(&self) -> Result<(), WorkerError> {
        let owner = Some("analysis");
        let (start, stop, points) = (self.start_hz, self.stop_hz, self.points);
        if !(start.is_finite() && start > 0.0) {
            return Err(WorkerError::invalid_hint(
                owner,
                format!("the start frequency must be a positive number of Hz, got {start}"),
                "Enter a start frequency above 0 Hz.",
            ));
        }
        if !(stop.is_finite() && stop >= start) {
            return Err(WorkerError::invalid_hint(
                owner,
                format!("the stop frequency ({stop} Hz) must be a finite number no lower than the start frequency ({start} Hz)"),
                "Make the stop frequency at least the start frequency.",
            ));
        }
        if !(1..=MAX_HARMONIC_POINTS).contains(&points) {
            return Err(WorkerError::invalid_hint(
                owner,
                format!("a harmonic sweep takes 1 to {MAX_HARMONIC_POINTS} frequencies, but {points} were asked for"),
                format!("Ask for between 1 and {MAX_HARMONIC_POINTS} frequencies."),
            ));
        }
        if start == stop && points != 1 {
            return Err(WorkerError::invalid_hint(
                owner,
                format!("the sweep {start}..{stop} Hz is one frequency, but {points} points were asked for"),
                "Use 1 point for a single frequency, or widen the sweep.",
            ));
        }
        if start < stop && points < 2 {
            return Err(WorkerError::invalid_hint(
                owner,
                format!("the sweep {start}..{stop} Hz needs at least 2 points"),
                "Ask for at least 2 frequencies, or make the start and stop frequencies equal.",
            ));
        }
        if !(self.damping_ratio.is_finite() && (0.0..=1.0).contains(&self.damping_ratio)) {
            return Err(WorkerError::invalid_hint(
                owner,
                format!("the damping ratio must lie between 0 and 1, got {}", self.damping_ratio),
                "Enter a damping ratio between 0 and 1: about 0.01–0.05 for metal parts.",
            ));
        }
        Ok(())
    }
}

/// `true` for the mechanical loads that act harmonically (a spin speed does not).
pub fn is_harmonic_load(load: &WireLoad) -> bool {
    matches!(
        load,
        WireLoad::ForceOnFaces { .. }
            | WireLoad::Pressure { .. }
            | WireLoad::Gravity { .. }
            | WireLoad::RemoteLoad { .. }
            | WireLoad::BearingLoad { .. }
    )
}

/// Checks of a harmonic job: the shared checks (with the elastic constants), the sweep, a
/// density on every body, at least one harmonic load and no prescribed motion.
pub fn validate_harmonic_job(job: &WireJob, asm: &Assembly<'_>, settings: &HarmonicSettings) -> Result<(), WorkerError> {
    validate_common(job, asm)?;
    settings.validate()?;
    for body in &asm.bodies {
        let m = body.material;
        if !m.density_kg_m3.is_some_and(|d| d.is_finite() && d > 0.0) {
            return Err(WorkerError::invalid_hint(
                Some(&m.name),
                format!("a harmonic analysis needs the material's mass, but material '{}' has no positive density", m.name),
                format!("Harmonic analysis requires a positive material density (kg/m³); give material '{}' a density.", m.name),
            ));
        }
    }
    if active_loads(job).is_empty() {
        return Err(WorkerError::invalid_hint(Some("loads"), "a harmonic study has no mechanical load to excite the part", NO_LOAD_HINT));
    }
    for c in &job.constraints {
        let moves = match c {
            WireConstraint::Displacement { values_m, .. } => values_m.iter().flatten().any(|v| *v != 0.0),
            WireConstraint::Cylindrical { radial_m, axial_m, tangential_m, .. } => {
                [radial_m, axial_m, tangential_m].into_iter().flatten().any(|v| *v != 0.0)
            }
            _ => false,
        };
        if moves {
            return Err(WorkerError::invalid_hint(
                Some(c.name()),
                "a harmonic study holds its supports at zero: a prescribed (base) motion is not supported",
                "Set the support's prescribed displacements to 0, or use a static study for a prescribed motion.",
            ));
        }
    }
    Ok(())
}

/// The response of one frequency per mesh node (mesh node `i` is solver label `i + 1`): the real
/// and imaginary displacement (zero where the solver has none).
struct NodalResponse {
    re: Vec<[f64; 3]>,
    im: Vec<[f64; 3]>,
}

impl NodalResponse {
    fn new(nodes: usize, index: &BTreeMap<u32, usize>, frame: &HarmonicFrame) -> Self {
        let at = |i: usize, v: &[[f64; 3]]| -> [f64; 3] {
            u32::try_from(i + 1).ok().and_then(|label| index.get(&label)).and_then(|&k| v.get(k)).copied().unwrap_or_default()
        };
        NodalResponse {
            re: (0..nodes).map(|i| at(i, &frame.displacement)).collect(),
            im: (0..nodes).map(|i| at(i, &frame.displacement_imag)).collect(),
        }
    }

    /// `|U_x|, |U_y|, |U_z|` at node `i`.
    fn component_amplitudes(&self, i: usize) -> [f64; 3] {
        let (re, im) = (self.re.get(i).copied().unwrap_or_default(), self.im.get(i).copied().unwrap_or_default());
        [0, 1, 2].map(|c| re[c].hypot(im[c]))
    }

    /// `|U| = √Σ (re² + im²)` at node `i`.
    fn amplitude(&self, i: usize) -> f64 {
        vec3_norm(self.component_amplitudes(i))
    }

    /// The largest amplitude of the nodes `range`, its node and the phase (radians) of that
    /// node's dominant component; `(0, None, 0)` when nothing moves.
    fn peak(&self, range: std::ops::Range<usize>) -> (f64, Option<usize>, f64) {
        let mut best: (f64, Option<usize>) = (0.0, None);
        for i in range {
            let a = self.amplitude(i);
            if a.is_finite() && (best.1.is_none() || a > best.0) {
                best = (a, Some(i));
            }
        }
        let phase = best.1.map_or(0.0, |i| self.dominant_phase(i));
        (best.0, best.1, phase)
    }

    /// The phase `atan2(Y, X)` (radians, `(−π, π]`) of node `i`'s largest component.
    fn dominant_phase(&self, i: usize) -> f64 {
        let c = self.dominant_component(i);
        let (re, im) = (self.re.get(i).map_or(0.0, |v| v[c]), self.im.get(i).map_or(0.0, |v| v[c]));
        im.atan2(re)
    }

    /// The index (0..3) of node `i`'s largest component.
    fn dominant_component(&self, i: usize) -> usize {
        let amps = self.component_amplitudes(i);
        (0..3).fold(0, |best, c| if amps[c] > amps[best] { c } else { best })
    }

    /// The amplitude and phase (degrees) of component `c` of node `i`.
    fn component(&self, i: usize, c: usize) -> (f64, f64) {
        let (re, im) =
            (self.re.get(i).map_or(0.0, |v| v.get(c).copied().unwrap_or(0.0)), self.im.get(i).map_or(0.0, |v| v.get(c).copied().unwrap_or(0.0)));
        (re.hypot(im), degrees(im.atan2(re)))
    }

    /// The real response at phase `phi`: `Re(U e^{−iφ}) = X cos φ + Y sin φ` at node `i`.
    fn at_phase(&self, i: usize, phi: f64) -> [f64; 3] {
        let (re, im) = (self.re.get(i).copied().unwrap_or_default(), self.im.get(i).copied().unwrap_or_default());
        let (s, c) = phi.sin_cos();
        [0, 1, 2].map(|k| re[k] * c + im[k] * s)
    }
}

/// Degrees in `[−180, 180]` of `radians` in `(−π, π]`.
fn degrees(radians: f64) -> f64 {
    (radians * 180.0 / PI).clamp(-180.0, 180.0)
}

/// Shortest signed angular difference `b − a` in degrees, wrapped to `(−180, 180]`.
fn wrapped_phase_diff_deg(a: f64, b: f64) -> f64 {
    let mut d = (b - a) % 360.0;
    if d > 180.0 {
        d -= 360.0;
    } else if d <= -180.0 {
        d += 360.0;
    }
    d
}

/// One sweep frequency as the coarse-sweep check reads it: the largest amplitude over the part,
/// and the amplitude and phase of one fixed reference degree of freedom (the dominant component of
/// the node that peaks at the sweep's largest response), so a change of the peak node never reads
/// as a phase jump.
#[derive(Debug, Clone, Copy)]
struct SweepSample {
    frequency_hz: f64,
    max_amplitude_m: f64,
    ref_amplitude_m: f64,
    ref_phase_deg: f64,
}

/// Most frequencies or ranges one coarse-sweep warning lists before "and N more".
const MAX_LISTED_RANGES: usize = 5;

/// `a, b, c and 2 more`: at most [`MAX_LISTED_RANGES`] items of `items`.
fn listed(items: &[String]) -> String {
    let shown: Vec<&str> = items.iter().take(MAX_LISTED_RANGES).map(String::as_str).collect();
    let more = items.len().saturating_sub(MAX_LISTED_RANGES);
    if more > 0 { format!("{} and {more} more", shown.join(", ")) } else { shown.join(", ") }
}

/// Whether `values[k]` is an interior dip: finite and strictly below both neighbours.
fn is_dip(values: &[f64], k: usize) -> bool {
    match (k.checked_sub(1).and_then(|j| values.get(j)), values.get(k), values.get(k + 1)) {
        (Some(&prev), Some(&v), Some(&next)) => v.is_finite() && v < prev && v < next,
        _ => false,
    }
}

/// Warnings when the harmonic frequency sweep is too coarse relative to the half-power bandwidth
/// `2 ζ f`: at interior amplitude peaks (never the sweep's first or last point, where a rising or
/// falling response merely ends), and across phase jumps of the fixed reference degree of freedom
/// that are not anti-resonances (a dip of its amplitude). Each kind gives at most one warning,
/// listing the frequencies or ranges it found.
fn coarse_sweep_warnings(sweep: &[SweepSample], damping_ratio: f64) -> Vec<String> {
    if sweep.len() < 2 || !(damping_ratio.is_finite() && damping_ratio > 0.0) {
        return Vec::new();
    }
    let amplitude = |k: usize| sweep.get(k).map_or(f64::NAN, |p| p.max_amplitude_m);
    // Interior local maxima of the largest amplitude: a peak at least 1.25× both neighbours, or
    // the sweep's largest response when it lies inside the sweep.
    let global = (0..sweep.len()).fold(0, |best, k| if amplitude(k) > amplitude(best) { k } else { best });
    let mut peaks = Vec::new();
    for k in 1..sweep.len().saturating_sub(1) {
        let (a_prev, a_curr, a_next) = (amplitude(k - 1), amplitude(k), amplitude(k + 1));
        if !(a_prev.is_finite() && a_curr.is_finite() && a_next.is_finite() && a_curr > 0.0) {
            continue;
        }
        let local_max = a_curr >= a_prev && a_curr >= a_next;
        if local_max && (k == global || (a_curr >= 1.25 * a_prev && a_curr >= 1.25 * a_next)) {
            peaks.push(k);
        }
    }

    let mut coarse_peaks = Vec::new();
    for &k in &peaks {
        let (Some(prev), Some(curr), Some(next)) = (sweep.get(k - 1), sweep.get(k), sweep.get(k + 1)) else { continue };
        let f_k = curr.frequency_hz;
        let df_local = (f_k - prev.frequency_hz).abs().min((next.frequency_hz - f_k).abs());
        let bw = 2.0 * damping_ratio * f_k;
        if f_k.is_finite() && f_k > 0.0 && df_local.is_finite() && bw.is_finite() && df_local > bw {
            coarse_peaks.push((k, f_k, df_local, bw));
        }
    }

    let mut warnings = Vec::new();
    match coarse_peaks.as_slice() {
        [] => {}
        [(_, f_k, df_local, bw)] => warnings.push(format!(
            "Coarse frequency sweep near {f_k:.1} Hz: local spacing {df_local:.2} Hz exceeds the half-power bandwidth {bw:.2} Hz (damping ratio {damping_ratio:.4}); the resonance peak may be clipped or missed — use more sweep points or narrow the frequency range around the peak"
        )),
        many => {
            let items: Vec<String> = many.iter().map(|(_, f, df, bw)| format!("{f:.1} Hz (spacing {df:.2} Hz, bandwidth {bw:.2} Hz)")).collect();
            warnings.push(format!(
                "Coarse frequency sweep at {} resonance peaks: near {}, the local spacing exceeds the half-power bandwidth (damping ratio {damping_ratio:.4}); the resonance peaks may be clipped or missed — use more sweep points or narrow the frequency range around the peaks",
                many.len(),
                listed(&items)
            ));
        }
    }

    // Phase jumps of the reference degree of freedom across steps wider than the bandwidth,
    // except next to a peak already warned about or an anti-resonance of the reference.
    let warned: BTreeSet<usize> = coarse_peaks.iter().map(|p| p.0).collect();
    let ref_amplitudes: Vec<f64> = sweep.iter().map(|p| p.ref_amplitude_m).collect();
    let mut jumps = Vec::new();
    for k in 0..sweep.len().saturating_sub(1) {
        if warned.contains(&k) || warned.contains(&(k + 1)) || is_dip(&ref_amplitudes, k) || is_dip(&ref_amplitudes, k + 1) {
            continue;
        }
        let (Some(p0), Some(p1)) = (sweep.get(k), sweep.get(k + 1)) else { continue };
        // A reference that does not move has no phase to follow.
        if !(p0.ref_amplitude_m > 0.0 && p1.ref_amplitude_m > 0.0) {
            continue;
        }
        let (f0, f1) = (p0.frequency_hz, p1.frequency_hz);
        let df = f1 - f0;
        let bw_mid = 2.0 * damping_ratio * 0.5 * (f0 + f1);
        let dphi = wrapped_phase_diff_deg(p0.ref_phase_deg, p1.ref_phase_deg).abs();
        if df.is_finite() && bw_mid.is_finite() && dphi.is_finite() && dphi > 90.0 && df > bw_mid {
            jumps.push((f0, f1, df, dphi, bw_mid));
        }
    }
    match jumps.as_slice() {
        [] => {}
        [(f0, f1, df, dphi, bw_mid)] => warnings.push(format!(
            "Coarse frequency sweep between {f0:.1} Hz and {f1:.1} Hz: phase jumped by {dphi:.0}° across a {df:.2} Hz step (wider than the half-power bandwidth {bw_mid:.2} Hz for damping ratio {damping_ratio:.4}); a sharp resonance likely lies between {f0:.1} Hz and {f1:.1} Hz — use more sweep points or narrow the frequency range"
        )),
        many => {
            let ranges: Vec<String> = many.iter().map(|(f0, f1, ..)| format!("{f0:.1}–{f1:.1} Hz")).collect();
            warnings.push(format!(
                "Coarse frequency sweep: the phase jumped by more than 90° across {} steps wider than the half-power bandwidth (damping ratio {damping_ratio:.4}); sharp resonances likely lie in {} — use more sweep points or narrow the frequency range",
                many.len(),
                listed(&ranges)
            ));
        }
    }
    warnings
}

/// Fewest decimals of a frequency label ([`label_decimals`] raises it as a sweep needs).
pub const FREQUENCY_LABEL_DECIMALS: usize = 1;

/// `204.0 Hz`: the label of a frame at `frequency_hz`, printed with `decimals` decimals.
pub fn frequency_label(frequency_hz: f64, decimals: usize) -> String {
    format!("{frequency_hz:.decimals$} Hz")
}

/// At most `max` indices of `0..n`, evenly spread, always keeping the first, the last and `keep`.
pub fn frame_picks(n: usize, keep: usize, max: usize) -> Vec<usize> {
    let mut picks = thin_indices(n, max.max(2));
    if keep < n && !picks.contains(&keep) {
        // Replace the interior pick nearest to `keep` (never the first or the last).
        let last = picks.len().saturating_sub(1);
        if let Some(slot) = (1..last).min_by_key(|&s| picks.get(s).map_or(usize::MAX, |&p| p.abs_diff(keep))) {
            if let Some(p) = picks.get_mut(slot) {
                *p = keep;
            }
        } else {
            picks.push(keep);
        }
        picks.sort_unstable();
        picks.dedup();
    }
    picks
}

/// The surface frame of one frequency: the response at the peak node's phase, `|U|` and the
/// component amplitudes.
fn harmonic_frame(surface: &SurfaceMesh, frequency_hz: f64, response: &NodalResponse, phi: f64, decimals: usize) -> SurfaceFrame {
    let nodes: Vec<usize> = surface.mesh_node.iter().map(|&n| n as usize).collect();
    let displacements_m: Vec<[f32; 3]> = nodes.iter().map(|&i| response.at_phase(i, phi).map(|c| c as f32)).collect();
    let amps: Vec<[f64; 3]> = nodes.iter().map(|&i| response.component_amplitudes(i)).collect();
    let magnitude: Vec<f32> = amps.iter().map(|a| vec3_norm(*a) as f32).collect();
    let max_displacement_m = magnitude.iter().copied().filter(|v| v.is_finite()).fold(0.0, f32::max);
    let comp = |c: usize| amps.iter().map(|a| a[c] as f32).collect::<Vec<f32>>();
    SurfaceFrame {
        label: frequency_label(frequency_hz, decimals),
        displacements_m,
        max_displacement_m,
        fields: vec![
            scalar_field("disp_mag", "m", FieldLocation::Node, magnitude),
            scalar_field("disp_x", "m", FieldLocation::Node, comp(0)),
            scalar_field("disp_y", "m", FieldLocation::Node, comp(1)),
            scalar_field("disp_z", "m", FieldLocation::Node, comp(2)),
        ],
        value: Some(frequency_hz).filter(|f| f.is_finite()),
        sample_index: None,
    }
}

/// How a sweep's progress snapshot reads: `Frequency point 12 of 50`.
fn sweep_progress_label(st: &fieldcraft_model::progress::State) -> String {
    match st.total {
        Some(total) if st.stage == "Frequency" => {
            format!("Frequency point {} of {}", crate::progress::count_text(st.done), crate::progress::count_text(total))
        }
        _ => st.line(),
    }
}

/// Solve a prepared harmonic study: the sweep, its peak and the peak-phase response frames.
pub fn solve_harmonic_job(
    job: &WireJob,
    prepared: Prepared,
    settings: &HarmonicSettings,
    progress: ProgressSink<'_>,
) -> Result<SolveOutput, WorkerError> {
    let Prepared { qmesh, model, mut warnings, mesh_elapsed_ms, cad_volume_error_rel, layout, tie_names, .. } = prepared;
    progress(WireStage::Solving, "Sweeping the frequency response", 0.55);
    let solve_start = Instant::now();
    let (limits, threads) = solver_limits(job);
    let res = crate::progress::Relay::new(WireStage::Solving, "Sweeping the frequency response", 0.55, 0.84)
        .label(&sweep_progress_label)
        .run(progress, || {
            crate::progress::with_threads(threads, || solve_harmonic(&model, Some(HARMONIC_STEP), &HarmonicOptions::default(), &limits))
        })??;
    let solve_elapsed_ms = solve_start.elapsed().as_millis() as u64;
    warnings.extend(res.warnings.iter().cloned());
    surface_tie_warnings(&mut warnings, &tie_names);
    if res.frames.is_empty() {
        return Err(WorkerError::Internal("the harmonic solve returned no frequencies".into()));
    }

    progress(WireStage::RecoveringStress, "Finding the peak response", 0.85);
    let n = qmesh.points.len();
    let index = label_index(&res.nodes);
    let responses: Vec<NodalResponse> = res.frames.iter().map(|f| NodalResponse::new(n, &index, f)).collect();
    let mut sweep = Vec::with_capacity(responses.len());
    let mut phases = Vec::with_capacity(responses.len());
    let mut peak_nodes = Vec::with_capacity(responses.len());
    for (frame, response) in res.frames.iter().zip(&responses) {
        let (amplitude, node, phi) = response.peak(0..n);
        phases.push(phi);
        peak_nodes.push(node);
        sweep.push(WireHarmonicPoint { frequency_hz: frame.frequency, max_amplitude_m: amplitude, phase_deg: degrees(phi) });
    }
    let peak = sweep
        .iter()
        .enumerate()
        .fold(0, |best, (k, p)| if sweep.get(best).is_some_and(|b| p.max_amplitude_m > b.max_amplitude_m) { k } else { best });
    let (peak_frequency_hz, peak_amplitude_m) = sweep.get(peak).map_or((settings.start_hz, 0.0), |p| (p.frequency_hz, p.max_amplitude_m));
    // The coarse-sweep check follows one fixed degree of freedom: the dominant component of the
    // node that peaks at the largest response.
    let reference = peak_nodes.get(peak).copied().flatten().zip(responses.get(peak)).map(|(node, r)| (node, r.dominant_component(node)));
    let samples: Vec<SweepSample> = sweep
        .iter()
        .zip(&responses)
        .map(|(p, r)| {
            let (ref_amplitude_m, ref_phase_deg) = reference.map_or((0.0, 0.0), |(node, c)| r.component(node, c));
            SweepSample { frequency_hz: p.frequency_hz, max_amplitude_m: p.max_amplitude_m, ref_amplitude_m, ref_phase_deg }
        })
        .collect();
    warnings.extend(coarse_sweep_warnings(&samples, settings.damping_ratio));

    let surface = SurfaceMesh::new(&qmesh);
    let mut frames = Vec::new();
    let picks = frame_picks(responses.len(), peak, MAX_HARMONIC_FRAMES);
    let frequencies: Vec<f64> = picks.iter().filter_map(|&k| res.frames.get(k).map(|f| f.frequency)).collect();
    let decimals = label_decimals(&frequencies, FREQUENCY_LABEL_DECIMALS);
    for k in picks {
        if let (Some(response), Some(frame), Some(&phi)) = (responses.get(k), res.frames.get(k), phases.get(k)) {
            let mut f = harmonic_frame(&surface, frame.frequency, response, phi, decimals);
            // Frame `k` of the solve is sweep point `k`.
            f.sample_index = u32::try_from(k).ok();
            frames.push(f);
        }
    }
    let surface_field = surface.into_field(&layout.faces, frames);

    // Per body: its largest amplitude at the peak frequency.
    let mut body_summaries = count_body_summaries(&layout);
    if let Some(response) = responses.get(peak) {
        for (b, summary) in body_summaries.iter_mut().enumerate() {
            if let Some(range) = layout.node_ranges.get(b) {
                summary.max_displacement_m = response.peak(range.clone()).0;
            }
        }
    }
    let volume_vtu = match (job.export_volume_vtu, responses.get(peak), phases.get(peak)) {
        (true, Some(response), Some(&phi)) => {
            let shape: Vec<[f64; 3]> = (0..n).map(|i| response.at_phase(i, phi)).collect();
            let amps: Vec<[f64; 3]> = (0..n).map(|i| response.component_amplitudes(i)).collect();
            Some(vtu::harmonic_volume_vtu(&qmesh, &shape, &amps, &layout.cell_body_ids())?)
        }
        _ => None,
    };

    let summary = WireResultSummary {
        protocol_version: PROTOCOL_VERSION,
        job_id: job.job_id.clone(),
        study_id: job.study_id.clone(),
        node_count: n,
        element_count: qmesh.elements.len(),
        dof_count: res.stats.dofs,
        equation_count: res.stats.equations,
        factor_entries: res.stats.factor_entries,
        mesh_volume_m3: qmesh.report.volume,
        cad_volume_error_rel,
        min_scaled_jacobian: qmesh.report.output.min_scaled_jacobian,
        straightened_edges: qmesh.report.straightened,
        unsnapped_vertices: qmesh.report.unsnapped,
        max_displacement_m: peak_amplitude_m,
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
        thermal: None,
        nonlinear: None,
        transient_thermal: None,
        harmonic: Some(WireHarmonicSummary {
            start_hz: settings.start_hz,
            stop_hz: settings.stop_hz,
            damping_ratio: settings.damping_ratio,
            peak_frequency_hz,
            peak_amplitude_m,
            sweep,
        }),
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

// ---------------------------------------------------------------- oracles (self-test Gate 11)

/// Tip force (N, along −Y) of the harmonic cantilever.
pub const HARMONIC_TIP_FORCE_N: f64 = 1.0;
/// Damping ratio of the harmonic cantilever (`η = 0.1`, `Q = 10`).
pub const HARMONIC_ZETA: f64 = 0.05;
/// Element size (m) of the harmonic cantilever (the modal oracle's).
const HARMONIC_MESH_M: f64 = 0.004;

/// The `200 × 10 × 10 mm` steel bar clamped at `X_MIN` with `1 N` along −Y on `X_MAX`, as a
/// study of kind `analysis`.
fn cantilever_bar_job(id: &str, analysis: fx_sim_wire::WireAnalysisType) -> WireJob {
    let mut job = oracles::job(
        id,
        crate::build_box_geometry_mm(crate::modal::BAR_L_M * 1e3, crate::modal::BAR_B_M * 1e3, crate::modal::BAR_H_M * 1e3),
        oracles::mesh(HARMONIC_MESH_M),
        vec![oracles::fixed("Clamp", &["X_MIN"])],
        vec![WireLoad::ForceOnFaces {
            name: "Tip".into(),
            face_names: vec!["X_MAX".into()],
            face_refs: Vec::new(),
            force_n: [0.0, -HARMONIC_TIP_FORCE_N, 0.0],
        }],
    );
    job.analysis = analysis;
    job
}

/// The cantilever swept across its first bending frequency: `170..250 Hz`, 41 points, `ζ = 0.05`.
pub fn harmonic_cantilever_job() -> WireJob {
    cantilever_bar_job(
        "oracle-harmonic-cantilever",
        fx_sim_wire::WireAnalysisType::Harmonic { start_hz: 170.0, stop_hz: 250.0, points: 41, damping_ratio: HARMONIC_ZETA, log_spacing: false },
    )
}

fn solve(job: &WireJob) -> OracleResult<SolveOutput> {
    Ok(crate::SimBackend::solve(&crate::FieldCraftBackend, job, &mut crate::no_progress())?)
}

fn harmonic_of(out: &SolveOutput) -> OracleResult<&WireHarmonicSummary> {
    out.summary.harmonic.as_ref().ok_or_else(|| "a harmonic solve returned no harmonic summary".into())
}

/// Resonance of the damped cantilever: the peak at the first bending frequency of the same mesh
/// (modal solve) and the dynamic amplification `Q = 1/(2ζ) = 10` over the static tip deflection.
pub fn harmonic_cantilever_oracle() -> OracleResult<Vec<Check>> {
    let out = solve(&harmonic_cantilever_job())?;
    let h = harmonic_of(&out)?;
    let modal = solve(&crate::modal::cantilever_modal_job())?;
    let f1 = modal.summary.modal.as_ref().and_then(|m| m.modes.first()).map(|m| m.frequency_hz).ok_or("no first mode")?;
    let static_out = solve(&cantilever_bar_job("oracle-harmonic-static", fx_sim_wire::WireAnalysisType::Static))?;
    let static_tip = static_out.summary.max_displacement_m;
    let amplification = h.peak_amplitude_m / static_tip;
    let q = 1.0 / (2.0 * HARMONIC_ZETA);
    let frames = &out.surface_field.frames;
    // Frames are found by their exact frequency, never by their rounded label.
    let at = |hz: f64| frames.iter().find(|f| f.value == Some(hz));
    let has_peak = at(h.peak_frequency_hz).is_some();
    let first_last = frames.first().is_some_and(|f| f.value == Some(170.0) && f.label == frequency_label(170.0, FREQUENCY_LABEL_DECIMALS))
        && frames.last().is_some_and(|f| f.value == Some(250.0) && f.label == frequency_label(250.0, FREQUENCY_LABEL_DECIMALS));
    let peak_frame_max = at(h.peak_frequency_hz).map_or(f64::NAN, |f| f64::from(f.max_displacement_m));
    Ok(vec![
        Check::new("harmonic peak frequency (Hz) vs modal mode 1", h.peak_frequency_hz, f1, 0.02),
        Check::new("harmonic amplification |U|max / δ_static vs Q = 1/(2ζ)", amplification, q, 0.2),
        Check::new("harmonic sweep points", h.sweep.len() as f64, 41.0, 0.0),
        Check::new("FXSF frames (41 frequencies thinned to 32)", frames.len() as f64, MAX_HARMONIC_FRAMES as f64, 0.0),
        Check::new("FXSF keeps the peak frame", f64::from(u8::from(has_peak)), 1.0, 0.0),
        Check::new("FXSF keeps the first and last frequencies", f64::from(u8::from(first_last)), 1.0, 0.0),
        Check::new("peak frame |U| (m) vs summary peak amplitude", peak_frame_max, h.peak_amplitude_m, 1e-5),
        Check::new("summary max displacement (m) = peak amplitude", out.summary.max_displacement_m, h.peak_amplitude_m, 0.0),
    ])
}

/// A harmonic study without a mechanical load is refused before meshing.
pub fn harmonic_refusal_oracle() -> OracleResult<Vec<Check>> {
    let mut job = harmonic_cantilever_job();
    job.loads.clear();
    let code = |job: &WireJob| -> OracleResult<fx_sim_wire::WireErrorCode> {
        match solve(job) {
            Ok(_) => Err(format!("{} solved although it is invalid", job.job_id).into()),
            Err(e) => Ok(e.downcast::<WorkerError>().map_err(|e| format!("not a worker error: {e}"))?.to_wire().code),
        }
    };
    let no_load = code(&job)? == fx_sim_wire::WireErrorCode::InvalidInput;
    let mut job = harmonic_cantilever_job();
    job.material.density_kg_m3 = None;
    let no_density = code(&job)? == fx_sim_wire::WireErrorCode::InvalidInput;
    Ok(vec![
        Check::new("harmonic study without loads refused (invalid input)", f64::from(u8::from(no_load)), 1.0, 0.0),
        Check::new("harmonic study without density refused (invalid input)", f64::from(u8::from(no_density)), 1.0, 0.0),
    ])
}

/// The harmonic oracles `fea-worker self-test` runs (Gate 11).
pub fn all_harmonic_oracles() -> Vec<(&'static str, oracles::Oracle)> {
    vec![
        ("Cantilever resonance: peak at f₁, amplification Q = 1/(2ζ) = 10", harmonic_cantilever_oracle),
        ("Harmonic study without loads or density refused", harmonic_refusal_oracle),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use fx_sim_wire::{WireAnalysisType, WireErrorCode, WireSurfaceField};

    fn assert_checks(checks: &[Check]) {
        for c in checks {
            println!("{}", c.line());
        }
        for c in checks {
            assert!(c.passes(), "{}", c.line());
        }
    }

    fn wire_error(job: &WireJob) -> fx_sim_wire::WireError {
        match solve(job) {
            Ok(_) => panic!("{} solved although it is invalid", job.job_id),
            Err(e) => e.downcast::<WorkerError>().expect("a worker error").to_wire(),
        }
    }

    fn with_sweep(start_hz: f64, stop_hz: f64, points: u32, damping_ratio: f64) -> WireJob {
        let mut job = harmonic_cantilever_job();
        job.analysis = WireAnalysisType::Harmonic { start_hz, stop_hz, points, damping_ratio, log_spacing: false };
        job
    }

    #[test]
    fn cantilever_resonance_amplifies_by_q() {
        assert_checks(&harmonic_cantilever_oracle().expect("harmonic cantilever"));
    }

    #[test]
    fn frame_picks_keep_first_peak_and_last() {
        assert_eq!(frame_picks(5, 2, 32), vec![0, 1, 2, 3, 4]);
        for n in [33, 41, 100, 200] {
            for keep in [0, 1, 7, n / 2, n - 2, n - 1] {
                let picks = frame_picks(n, keep, 32);
                assert!(picks.len() <= 32, "{n} {keep}: {}", picks.len());
                assert!(picks.contains(&0) && picks.contains(&(n - 1)) && picks.contains(&keep), "{n} {keep}: {picks:?}");
                assert!(picks.windows(2).all(|w| w[0] < w[1]), "{picks:?}");
            }
        }
        assert_eq!(frame_picks(1, 0, 32), vec![0]);
    }

    #[test]
    fn the_peak_phase_rotation_shows_the_full_amplitude() {
        // U = (3 + 4i, 0, 0): |U| = 5 at φ = atan2(4, 3); the rotated shape is (5, 0, 0).
        let r = NodalResponse { re: vec![[3.0, 0.0, 0.0]], im: vec![[4.0, 0.0, 0.0]] };
        let (a, node, phi) = r.peak(0..1);
        assert_eq!((a, node), (5.0, Some(0)));
        let shape = r.at_phase(0, phi);
        assert!((shape[0] - 5.0).abs() < 1e-12 && shape[1].abs() < 1e-12, "{shape:?}");
        assert!((degrees(phi) - 53.130_102_354_155_98).abs() < 1e-9);
        // A purely imaginary response would show nothing at phase 0.
        let r = NodalResponse { re: vec![[0.0, 0.0, 0.0]], im: vec![[0.0, -2.0, 0.0]] };
        let (_, _, phi) = r.peak(0..1);
        assert!((degrees(phi) + 90.0).abs() < 1e-12);
        assert!((r.at_phase(0, phi)[1] - 2.0).abs() < 1e-12);
    }

    #[test]
    fn harmonic_frames_carry_amplitudes_in_metres() {
        let out = solve(&with_sweep(150.0, 260.0, 12, 0.05)).expect("solves");
        let h = out.summary.harmonic.as_ref().expect("harmonic");
        assert_eq!(h.sweep.len(), 12);
        assert_eq!(out.surface_field.frames.len(), 12);
        for (k, (frame, point)) in out.surface_field.frames.iter().zip(&h.sweep).enumerate() {
            assert_eq!(frame.label, frequency_label(point.frequency_hz, FREQUENCY_LABEL_DECIMALS));
            assert_eq!((frame.value, frame.sample_index), (Some(point.frequency_hz), Some(k as u32)));
            let names: Vec<&str> = frame.fields.iter().map(|f| f.name.as_str()).collect();
            assert_eq!(names, ["disp_mag", "disp_x", "disp_y", "disp_z"]);
            assert!(frame.fields.iter().all(|f| f.unit == "m" && f.location == FieldLocation::Node));
            assert!((-180.0..=180.0).contains(&point.phase_deg));
            // The peak-phase shape never exceeds the amplitude, and reaches it at the peak node.
            let shape_max = frame.displacements_m.iter().map(|u| (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt()).fold(0.0, f32::max);
            assert!(shape_max <= frame.max_displacement_m * (1.0 + 1e-5), "{shape_max} > {}", frame.max_displacement_m);
            assert!(shape_max >= 0.9 * frame.max_displacement_m, "{shape_max} vs {}", frame.max_displacement_m);
        }
        // The tip moves along Y: |U_y| dominates.
        let peak = out.surface_field.frames.iter().find(|f| f.value == Some(h.peak_frequency_hz)).expect("peak frame");
        assert!(peak.fields[2].max_val > 10.0 * peak.fields[3].max_val.max(peak.fields[1].max_val));
        let bytes = out.surface_field.to_bytes().expect("encode");
        assert_eq!(WireSurfaceField::from_bytes(&bytes).expect("FXSF"), out.surface_field);
    }

    /// Audit D1: a sweep 100.01–100.04 Hz used to label every frame `100.0 Hz`, so a lookup by
    /// label found frame 0. Below the first bending resonance (about 200 Hz) the amplitude
    /// `1 / √((1 − r²)² + (2ζr)²)` rises with `r = f / f₁`, so the peak is the last point; its
    /// frame is found by value and the labels are now distinct.
    #[test]
    fn a_close_sweep_keeps_each_frame_identity() {
        let out = solve(&with_sweep(100.01, 100.04, 4, 0.01)).expect("solves");
        let h = out.summary.harmonic.as_ref().expect("harmonic");
        let frames = &out.surface_field.frames;
        let labels: Vec<&str> = frames.iter().map(|f| f.label.as_str()).collect();
        assert_eq!(labels, ["100.01 Hz", "100.02 Hz", "100.03 Hz", "100.04 Hz"]);
        for (k, (f, p)) in frames.iter().zip(&h.sweep).enumerate() {
            assert_eq!((f.value, f.sample_index), (Some(p.frequency_hz), Some(k as u32)));
        }
        let peak_index = h.sweep.iter().enumerate().max_by(|a, b| a.1.max_amplitude_m.total_cmp(&b.1.max_amplitude_m)).map(|(k, _)| k);
        assert_eq!(peak_index, Some(3));
        assert_eq!(h.peak_frequency_hz, h.sweep[3].frequency_hz);
        let peak = frames.iter().position(|f| f.value == Some(h.peak_frequency_hz)).expect("peak frame");
        assert_eq!(peak, 3);
        assert!((f64::from(frames[peak].max_displacement_m) / h.peak_amplitude_m - 1.0).abs() < 1e-5);
        // FXSF v3 keeps the identity through the file.
        let back = WireSurfaceField::from_bytes(&out.surface_field.to_bytes().expect("encode")).expect("decode");
        assert_eq!(back, out.surface_field);
    }

    #[test]
    fn harmonic_inputs_are_checked() {
        for (start, stop, points, zeta) in [
            (0.0, 100.0, 10, 0.02),
            (-5.0, 100.0, 10, 0.02),
            (100.0, 50.0, 10, 0.02),
            (100.0, f64::INFINITY, 10, 0.02),
            (100.0, 200.0, 0, 0.02),
            (100.0, 200.0, 201, 0.02),
            (100.0, 200.0, 1, 0.02),
            (100.0, 100.0, 5, 0.02),
            (100.0, 200.0, 10, -0.1),
            (100.0, 200.0, 10, 1.5),
            (100.0, 200.0, 10, f64::NAN),
        ] {
            let err = wire_error(&with_sweep(start, stop, points, zeta));
            assert_eq!(err.code, WireErrorCode::InvalidInput, "{start} {stop} {points} {zeta}");
            assert_eq!(err.owner.as_deref(), Some("analysis"));
        }
        // No load at all, or only a spin speed (which does not act harmonically).
        let mut job = harmonic_cantilever_job();
        job.loads.clear();
        let err = wire_error(&job);
        assert_eq!(err.code, WireErrorCode::InvalidInput);
        assert_eq!(err.hint.as_deref(), Some(NO_LOAD_HINT));
        job.loads.push(WireLoad::Centrifugal { name: "Spin".into(), angular_velocity_rad_s: 10.0, point_m: [0.0; 3], axis: [1.0, 0.0, 0.0] });
        assert_eq!(wire_error(&job).code, WireErrorCode::InvalidInput);
        // No density.
        let mut job = harmonic_cantilever_job();
        job.material.density_kg_m3 = None;
        let err = wire_error(&job);
        assert_eq!(err.code, WireErrorCode::InvalidInput);
        assert!(err.hint.unwrap_or_default().contains("density"));
        // A prescribed motion.
        let mut job = harmonic_cantilever_job();
        job.constraints.push(oracles::roller("Shake", &["X_MIN"], [None, Some(1e-3), None]));
        let err = wire_error(&job);
        assert_eq!(err.code, WireErrorCode::InvalidInput);
        assert_eq!(err.owner.as_deref(), Some("Shake"));
        assert_checks(&harmonic_refusal_oracle().expect("refusals"));
    }

    #[test]
    fn a_single_frequency_and_log_spacing_solve() {
        let out = solve(&with_sweep(50.0, 50.0, 1, 0.02)).expect("one frequency");
        let h = out.summary.harmonic.expect("harmonic");
        assert_eq!(h.sweep.len(), 1);
        assert_eq!(h.peak_frequency_hz, 50.0);
        // Well below resonance the response is quasi-static: about the static tip deflection.
        let static_tip = solve(&cantilever_bar_job("static", WireAnalysisType::Static)).expect("static").summary.max_displacement_m;
        let ratio = h.peak_amplitude_m / static_tip;
        assert!((1.0..1.2).contains(&ratio), "{ratio}");
        let mut job = with_sweep(10.0, 1000.0, 7, 0.02);
        job.analysis = WireAnalysisType::Harmonic { start_hz: 10.0, stop_hz: 1000.0, points: 3, damping_ratio: 0.02, log_spacing: true };
        let out = solve(&job).expect("log sweep");
        let f: Vec<f64> = out.summary.harmonic.expect("harmonic").sweep.iter().map(|p| p.frequency_hz).collect();
        assert_eq!(f.len(), 3);
        assert!((f[1] - 100.0).abs() < 1e-6, "{f:?}");
    }

    #[test]
    fn run_folder_writes_the_peak_response_vtu() {
        let mut job = with_sweep(180.0, 230.0, 6, 0.05);
        job.export_volume_vtu = true;
        let dir = std::env::temp_dir().join(format!("fea-worker-harmonic-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("job dir");
        std::fs::write(dir.join("request.json"), serde_json::to_vec(&job).expect("job")).expect("request");
        crate::run_job_folder(&dir, Some(2)).expect("run");
        let summary: WireResultSummary =
            serde_json::from_slice(&std::fs::read(dir.join("results/summary.json")).expect("summary")).expect("summary json");
        let doc = std::fs::read_to_string(dir.join("results/mesh.vtu")).expect("mesh.vtu");
        let _ = std::fs::remove_dir_all(&dir);
        assert!(summary.harmonic.is_some());
        assert_eq!(summary.volume_vtu_file.as_deref(), Some("mesh.vtu"));
        for name in ["Displacement", "Amplitude_m", "ComponentAmplitude_m"] {
            assert!(doc.contains(&format!("Name=\"{name}\"")), "{name}");
        }
        assert!(doc.contains("<PointData Vectors=\"Displacement\" Scalars=\"Amplitude_m\">"));
    }

    #[test]
    fn coarse_sweep_across_cantilever_resonance_warns_while_fine_sweep_does_not() {
        // Fine sweep: 170..250 Hz with 11 points (df = 8 Hz) and ζ = 0.05 (bw ≈ 20.4 Hz at f₁ ≈ 204 Hz).
        let mut fine_job = with_sweep(170.0, 250.0, 11, 0.05);
        fine_job.mesh = oracles::mesh(0.006);
        let fine = solve(&fine_job).expect("fine sweep solves");
        assert!(
            !fine.summary.warnings.iter().any(|w| w.contains("Coarse frequency sweep")),
            "fine sweep should not emit coarse-sweep warning: {:?}",
            fine.summary.warnings
        );

        // Coarse sweep: 100..400 Hz with 6 points (df = 60 Hz) and ζ = 0.01 (bw ≈ 4 Hz at f₁ ≈ 204 Hz).
        let mut coarse_job = with_sweep(100.0, 400.0, 6, 0.01);
        coarse_job.mesh = oracles::mesh(0.006);
        let coarse = solve(&coarse_job).expect("coarse sweep solves");
        let warn = coarse
            .summary
            .warnings
            .iter()
            .find(|w| w.contains("Coarse frequency sweep"))
            .unwrap_or_else(|| panic!("expected coarse-sweep warning, got {:?}", coarse.summary.warnings));
        assert!(warn.contains("half-power bandwidth") && warn.contains("0.0100") && warn.contains("more sweep points"), "{warn}");
    }

    /// Sweep samples `(frequency, amplitude, phase)` whose reference degree of freedom is the peak.
    fn samples(points: &[(f64, f64, f64)]) -> Vec<SweepSample> {
        points
            .iter()
            .map(|&(frequency_hz, a, phase)| SweepSample { frequency_hz, max_amplitude_m: a, ref_amplitude_m: a, ref_phase_deg: phase })
            .collect()
    }

    #[test]
    fn coarse_sweep_detector_catches_interior_peaks_and_phase_jumps() {
        // Interior local maximum >= 1.25x neighbors, while global peak has fine spacing.
        let sweep = samples(&[
            (100.0, 1.0, 0.0),
            (101.0, 10.0, -90.0),
            (102.0, 1.0, -175.0),
            (200.0, 1.0, -175.0),
            (250.0, 5.0, -175.0),
            (300.0, 1.0, -175.0),
        ]);
        // ζ = 0.02: at peak 101 Hz bw = 4.04 Hz > df = 1 Hz (ok); at interior max 250 Hz bw = 10 Hz < df = 50 Hz (warns).
        let warnings = coarse_sweep_warnings(&sweep, 0.02);
        assert_eq!(warnings.len(), 1, "{warnings:?}");
        assert!(warnings[0].contains("250.0 Hz") && warnings[0].contains("50.00 Hz") && warnings[0].contains("10.00 Hz"), "{}", warnings[0]);

        // Phase jump > 90° across a wide step straddling a missed sharp resonance, with no local max there.
        let straddled = samples(&[(100.0, 10.0, -5.0), (101.0, 5.0, -10.0), (200.0, 1.0, -15.0), (260.0, 1.0, -170.0)]);
        let warnings = coarse_sweep_warnings(&straddled, 0.01);
        assert_eq!(warnings.len(), 1, "{warnings:?}");
        assert!(warnings[0].contains("200.0 Hz") && warnings[0].contains("260.0 Hz") && warnings[0].contains("sharp resonance"), "{}", warnings[0]);

        // Small wrap across ±180° (170° to -170° is 20°) must NOT trigger a phase-jump warning.
        let wrap = samples(&[(100.0, 10.0, 170.0), (101.0, 5.0, 170.0), (200.0, 1.0, 170.0), (260.0, 1.0, -170.0)]);
        assert!(coarse_sweep_warnings(&wrap, 0.01).is_empty());

        // Zero damping ratio produces no coarse-sweep warnings.
        assert!(coarse_sweep_warnings(&straddled, 0.0).is_empty());
    }

    /// A sweep that only rises toward a mode above it (10–100 Hz, 10 points, ζ = 0.02, mode at
    /// 500 Hz) peaks at its last point: that is the end of the sweep, not a resonance.
    #[test]
    fn a_response_rising_to_the_end_of_the_sweep_is_not_a_clipped_peak() {
        let (zeta, fn_hz) = (0.02, 500.0);
        let points: Vec<(f64, f64, f64)> = (0..10)
            .map(|k| {
                let f = 10.0 + 10.0 * f64::from(k);
                let r = f / fn_hz;
                let (re, im) = (1.0 - r * r, 2.0 * zeta * r);
                (f, 1.0 / re.hypot(im), -im.atan2(re).to_degrees())
            })
            .collect();
        assert!(points.windows(2).all(|w| w[1].1 > w[0].1), "the response rises monotonically");
        assert!(coarse_sweep_warnings(&samples(&points), zeta).is_empty());
        // Falling to the end (the first point largest) is no peak either.
        let falling: Vec<(f64, f64, f64)> = points.iter().zip(points.iter().rev()).map(|(p, q)| (p.0, q.1, 0.0)).collect();
        assert!(coarse_sweep_warnings(&samples(&falling), zeta).is_empty());
    }

    /// An anti-resonance of the reference degree of freedom (its amplitude dips while its phase
    /// flips by 180°) is not a missed resonance, and neither is a change of the node with the
    /// largest amplitude (the reference stays fixed, so its phase stays smooth).
    #[test]
    fn anti_resonances_and_peak_node_changes_are_not_phase_jumps() {
        let anti = vec![
            SweepSample { frequency_hz: 100.0, max_amplitude_m: 1.0, ref_amplitude_m: 1.0, ref_phase_deg: -2.0 },
            SweepSample { frequency_hz: 150.0, max_amplitude_m: 2.0, ref_amplitude_m: 0.6, ref_phase_deg: -3.0 },
            SweepSample { frequency_hz: 200.0, max_amplitude_m: 3.0, ref_amplitude_m: 0.01, ref_phase_deg: -4.0 },
            SweepSample { frequency_hz: 250.0, max_amplitude_m: 4.0, ref_amplitude_m: 0.7, ref_phase_deg: 176.0 },
            SweepSample { frequency_hz: 300.0, max_amplitude_m: 5.0, ref_amplitude_m: 1.2, ref_phase_deg: 175.0 },
        ];
        assert!(coarse_sweep_warnings(&anti, 0.01).is_empty(), "{:?}", coarse_sweep_warnings(&anti, 0.01));

        // The same flip without the dip is a straddled resonance and still warns.
        let flipped: Vec<SweepSample> = anti.iter().map(|p| SweepSample { ref_amplitude_m: 1.0, ..*p }).collect();
        let warnings = coarse_sweep_warnings(&flipped, 0.01);
        assert_eq!(warnings.len(), 1, "{warnings:?}");
        assert!(warnings[0].contains("200.0 Hz and 250.0 Hz"), "{}", warnings[0]);
    }

    #[test]
    fn many_phase_jumps_merge_into_one_capped_warning() {
        // Seven straddled flips across 50 Hz steps (ζ = 0.01): one warning, five ranges listed.
        let points: Vec<(f64, f64, f64)> = (0..8).map(|k| (100.0 + 50.0 * f64::from(k), 1.0, if k % 2 == 0 { 0.0 } else { 180.0 })).collect();
        let warnings = coarse_sweep_warnings(&samples(&points), 0.01);
        assert_eq!(warnings.len(), 1, "{warnings:?}");
        assert!(
            warnings[0].contains("across 7 steps") && warnings[0].contains("100.0–150.0 Hz") && warnings[0].contains("and 2 more"),
            "{}",
            warnings[0]
        );
        assert!(!warnings[0].contains("400.0–450.0 Hz"), "only the first five ranges are listed: {}", warnings[0]);
    }

    /// The real cantilever (first mode ≈ 204 Hz) swept well below its mode warns of nothing.
    #[test]
    fn a_sweep_below_the_first_mode_gives_no_coarse_sweep_warning() {
        let out = solve(&with_sweep(10.0, 100.0, 10, 0.02)).expect("sub-resonant sweep solves");
        assert!(!out.summary.warnings.iter().any(|w| w.contains("Coarse frequency sweep")), "{:?}", out.summary.warnings);
    }

    #[test]
    fn the_sweep_reports_each_frequency_point_inside_its_band() {
        let (_, events) = crate::progress::capture::solve(&harmonic_cantilever_job());
        crate::progress::capture::band(&events, "Frequency point ", 0.55, 0.84, 3);
        assert!(events.iter().any(|e| e.1.starts_with("Frequency point ") && e.1.contains(" of ")), "{events:?}");
    }
}
