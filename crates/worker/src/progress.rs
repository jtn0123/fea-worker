//! Bridge from FieldCraft's thread-local [`fieldcraft_model::progress::Progress`] into the
//! worker's [`ProgressSink`].
//!
//! Long-running FieldCraft solves run on a scoped 8 MiB worker thread with a fresh
//! [`fieldcraft_model::progress::Progress`] installed while the calling thread stays on the
//! `ProgressSink`, waking on a [`Condvar`] either immediately when the solve finishes (zero
//! sleep overhead on fast solves) or every `throttle` interval to relay snapshots and
//! 1-second heartbeats.
#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unimplemented, clippy::todo, clippy::unreachable)]
#![forbid(unsafe_code)]

use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

use fieldcraft_model::progress::State;
use fx_sim_wire::WireStage;

use crate::ProgressSink;
use crate::errors::WorkerError;

/// Stack size (8 MiB) for scoped solver threads, matching `fieldcraft_parallel`'s pool workers
/// so deep solver calls never overflow macOS's 512 KiB default spawned-thread stack.
const SOLVER_STACK_BYTES: usize = 8 << 20;

/// Minimum interval between heartbeat updates while a solver reports nothing new.
const HEARTBEAT_INTERVAL: Duration = Duration::from_secs(1);

/// Marks the worker finished and wakes the polling thread even if `work` panics.
struct DoneGuard<'a> {
    done: &'a Mutex<bool>,
    cvar: &'a Condvar,
}

impl Drop for DoneGuard<'_> {
    fn drop(&mut self) {
        let mut guard = match self.done.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        *guard = true;
        drop(guard);
        self.cvar.notify_one();
    }
}

enum WorkerHandle<'scope, R> {
    Custom(std::thread::ScopedJoinHandle<'scope, Option<R>>),
    Fallback(std::thread::ScopedJoinHandle<'scope, R>),
}

/// Minimum interval between relayed progress messages, so the protocol is never flooded. Unit
/// tests relay far more often, so even a small model's run shows its intermediate steps.
pub const RELAY_THROTTLE: Duration = if cfg!(test) { Duration::from_millis(2) } else { Duration::from_millis(200) };

/// Linearly maps `t` (clamped to `0.0..=1.0`) into `frac_lo..=frac_hi`.
fn map_fraction(frac_lo: f32, frac_hi: f32, t: f64) -> f32 {
    let clamped = if t.is_finite() { t.clamp(0.0, 1.0) as f32 } else { 0.0 };
    let lo = frac_lo.min(frac_hi);
    let hi = frac_lo.max(frac_hi);
    (frac_lo + (frac_hi - frac_lo) * clamped).clamp(lo, hi)
}

/// The part of a reported run done, 0 to 1: the stage's own fraction, and with a step
/// (`progress::step(name, index, count)`) that step's share of all `count` steps.
fn overall_fraction(st: &State) -> Option<f64> {
    let inner = st.fraction();
    match &st.step {
        Some(s) if s.count > 0 && (1..=s.count).contains(&s.index) => Some(((s.index - 1) as f64 + inner.unwrap_or(0.0)) / s.count as f64),
        _ => inner,
    }
}

/// FieldCraft's own one-line description of a snapshot (`Load factor 0.5 of 1`).
pub fn default_label(st: &State) -> String {
    st.line()
}

/// A stage's count as text: whole numbers without a fraction, others to 3 significant digits.
pub fn count_text(x: f64) -> String {
    if x.fract() == 0.0 && x.abs() < 1e15 { format!("{}", x as i64) } else { format!("{x:.3}") }
}

/// Run `f` inside [`fieldcraft_parallel::with_threads`] while forwarding the calling thread's
/// [`fieldcraft_model::progress::current`] handle onto the rayon worker thread.
///
/// `fieldcraft_parallel::with_threads` delegates to `rayon::ThreadPool::install`, which executes
/// `f` on a pool thread rather than the caller; forwarding the thread-local reporter ensures
/// inner `stage`/`count` reports remain visible to [`Relay::run`].
pub fn with_threads<R: Send>(threads: usize, f: impl FnOnce() -> R + Send) -> R {
    let fc = fieldcraft_model::progress::current();
    fieldcraft_parallel::with_threads(threads, move || fieldcraft_model::progress::scoped(fc, f))
}

/// The part of a run that its present solve covers, for a run made of several: FieldCraft counts
/// each of them from 0 to its end.
pub struct Span(Mutex<(f64, f64)>);

impl Default for Span {
    fn default() -> Self {
        Span(Mutex::new((0.0, 1.0)))
    }
}

impl Span {
    /// The next solve goes from `from` to `to` of the whole.
    pub fn set(&self, from: f64, to: f64) {
        *self.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = (from, to);
    }

    /// `st` with what it has done counted in the whole run.
    fn within(&self, mut st: State) -> State {
        let (from, to) = *self.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let (Some(fraction), Some(total)) = (st.fraction(), st.total) {
            st.done = total * (from + (to - from) * fraction);
        }
        st
    }
}

/// How one long solve's FieldCraft progress reaches the worker's [`ProgressSink`]: the wire stage,
/// the fraction band it fills, how often it may speak and how a snapshot reads.
pub struct Relay<'a> {
    stage: WireStage,
    fallback_label: &'a str,
    frac_lo: f32,
    frac_hi: f32,
    throttle: Duration,
    label: &'a dyn Fn(&State) -> String,
    span: Option<&'a Span>,
}

impl<'a> Relay<'a> {
    /// A relay filling `frac_lo..=frac_hi` of `stage`, with `fallback_label` for heartbeats before
    /// the solve reports anything, [`RELAY_THROTTLE`] and FieldCraft's own wording.
    pub fn new(stage: WireStage, fallback_label: &'a str, frac_lo: f32, frac_hi: f32) -> Self {
        Relay { stage, fallback_label, frac_lo, frac_hi, throttle: RELAY_THROTTLE, label: &default_label, span: None }
    }

    /// How a snapshot reads on the wire (`Flow step 1200 of 10000`).
    pub fn label(mut self, label: &'a dyn Fn(&State) -> String) -> Self {
        self.label = label;
        self
    }

    /// The run is made of several solves, the present one covering `span` of it.
    pub fn within(mut self, span: &'a Span) -> Self {
        self.span = Some(span);
        self
    }

    /// Run `work` on a scoped worker thread with a [`fieldcraft_model::progress::Progress`]
    /// reporter installed, relaying its snapshots to `progress` until `work` finishes.
    ///
    /// Fractions never go backwards (a later stage restarting its count holds the bar), the last
    /// snapshot is relayed once `work` finishes, and while nothing new is reported a heartbeat
    /// with the elapsed time is sent every second.
    ///
    /// A panic inside `work` resumes on the calling thread; a worker thread that ends without
    /// running `work` is an internal error.
    pub fn run<R: Send>(&self, progress: ProgressSink<'_>, work: impl FnOnce() -> R + Send) -> Result<R, WorkerError> {
        let fc = fieldcraft_model::progress::Progress::new();
        let done = Mutex::new(false);
        let cvar = Condvar::new();
        let wait_step = self.throttle.max(Duration::from_millis(1));
        let mut relay = Emitter::new(self, progress);

        std::thread::scope(|s| {
            let (work_tx, work_rx) = std::sync::mpsc::sync_channel(1);
            let fc_scoped = fc.clone();
            let done_ref = &done;
            let cvar_ref = &cvar;

            let handle = match std::thread::Builder::new().name("fea-solve".into()).stack_size(SOLVER_STACK_BYTES).spawn_scoped(s, move || {
                let _guard = DoneGuard { done: done_ref, cvar: cvar_ref };
                match work_rx.recv() {
                    Ok(job) => Some(fieldcraft_model::progress::scoped(Some(fc_scoped), job)),
                    Err(_) => None,
                }
            }) {
                Ok(handle) => match work_tx.send(work) {
                    Ok(()) => {
                        drop(work_tx);
                        WorkerHandle::Custom(handle)
                    }
                    Err(send_err) => {
                        drop(work_tx);
                        let _ = handle.join();
                        let job = send_err.0;
                        let mut g = match done.lock() {
                            Ok(g) => g,
                            Err(poisoned) => poisoned.into_inner(),
                        };
                        *g = false;
                        drop(g);
                        let fc_fb = fc.clone();
                        WorkerHandle::Fallback(s.spawn(move || {
                            let _guard = DoneGuard { done: done_ref, cvar: cvar_ref };
                            fieldcraft_model::progress::scoped(Some(fc_fb), job)
                        }))
                    }
                },
                Err(_) => {
                    drop(work_tx);
                    let fc_fb = fc.clone();
                    WorkerHandle::Fallback(s.spawn(move || {
                        let _guard = DoneGuard { done: done_ref, cvar: cvar_ref };
                        fieldcraft_model::progress::scoped(Some(fc_fb), work)
                    }))
                }
            };

            loop {
                let is_done = {
                    let guard = match done.lock() {
                        Ok(g) => g,
                        Err(poisoned) => poisoned.into_inner(),
                    };
                    if *guard {
                        true
                    } else {
                        let (guard, _) = match cvar.wait_timeout(guard, wait_step) {
                            Ok(pair) => pair,
                            Err(poisoned) => poisoned.into_inner(),
                        };
                        *guard
                    }
                };
                if is_done {
                    // The last snapshot, so the bar ends where the solve did.
                    relay.observe(&fc);
                    break;
                }
                if !relay.observe(&fc) {
                    relay.heartbeat();
                }
            }

            match handle {
                WorkerHandle::Custom(h) => joined(h.join()),
                WorkerHandle::Fallback(h) => match h.join() {
                    Ok(res) => Ok(res),
                    Err(payload) => std::panic::resume_unwind(payload),
                },
            }
        })
    }
}

/// The result of a solver thread that receives its work over a channel: its value, the work's own
/// panic resumed here, or an internal error when the thread ended without running the work.
fn joined<R>(outcome: std::thread::Result<Option<R>>) -> Result<R, WorkerError> {
    match outcome {
        Ok(Some(res)) => Ok(res),
        Ok(None) => Err(WorkerError::Internal("the solver thread ended before it ran the solve".into())),
        Err(payload) => std::panic::resume_unwind(payload),
    }
}

/// The polling side of a [`Relay`]: what it last saw and sent.
struct Emitter<'r, 'p> {
    relay: &'r Relay<'r>,
    progress: ProgressSink<'p>,
    started: Instant,
    last_obs: u64,
    /// When the reporter last changed (the start, before any report).
    last_change: Instant,
    last_heartbeat: Option<Instant>,
    /// The last message and fraction sent.
    last_emitted: Option<(String, u32)>,
    /// The last snapshot's message, which a heartbeat repeats with the elapsed time.
    last_label: Option<String>,
    /// The highest fraction sent so far (the band's start before any).
    last_frac: f32,
}

impl<'r, 'p> Emitter<'r, 'p> {
    fn new(relay: &'r Relay<'r>, progress: ProgressSink<'p>) -> Self {
        let now = Instant::now();
        Emitter {
            relay,
            progress,
            started: now,
            last_obs: 0,
            last_change: now,
            last_heartbeat: None,
            last_emitted: None,
            last_label: None,
            last_frac: relay.frac_lo.min(relay.frac_hi),
        }
    }

    fn emit(&mut self, msg: String, frac: f32) {
        let frac = frac.max(self.last_frac);
        let key = (msg, frac.to_bits());
        if self.last_emitted.as_ref() != Some(&key) {
            (self.progress)(self.relay.stage, &key.0, frac);
            self.last_frac = frac;
            self.last_emitted = Some(key);
        }
    }

    /// Relays the reporter's snapshot when it changed; `false` when nothing new was reported.
    fn observe(&mut self, fc: &fieldcraft_model::progress::Progress) -> bool {
        let obs = fc.observations();
        if obs == self.last_obs {
            return false;
        }
        self.last_obs = obs;
        self.last_change = Instant::now();
        let st = self.relay.span.map_or_else(|| fc.snapshot(), |span| span.within(fc.snapshot()));
        let fraction = overall_fraction(&st);
        if !st.stage.is_empty() && (fraction.is_some() || st.done > 0.0) {
            let frac = map_fraction(self.relay.frac_lo, self.relay.frac_hi, fraction.unwrap_or(0.0));
            let msg = (self.relay.label)(&st);
            self.last_label = Some(msg.clone());
            self.emit(msg, frac);
        }
        true
    }

    /// Every second without a new report: the last message (or the fallback label) with the
    /// time elapsed, at the fraction already reached.
    fn heartbeat(&mut self) {
        let now = Instant::now();
        let quiet = now.saturating_duration_since(self.last_change);
        if quiet < HEARTBEAT_INTERVAL || self.last_heartbeat.is_some_and(|prev| now.saturating_duration_since(prev) < HEARTBEAT_INTERVAL) {
            return;
        }
        let secs = now.saturating_duration_since(self.started).as_secs_f64();
        let base = self.last_label.as_deref().unwrap_or(self.relay.fallback_label);
        let msg = format!("{base} ({secs:.0}s elapsed)");
        self.emit(msg, self.last_frac);
        self.last_heartbeat = Some(now);
    }
}

/// Test support for solvers' live progress: capture every event of a run, then check that a
/// relayed phase filled its band.
#[cfg(test)]
#[allow(clippy::panic)]
pub mod capture {
    use fx_sim_wire::WireStage;

    /// Every progress event of a run, in order.
    pub type Events = Vec<(WireStage, String, f32)>;

    /// Solve `job` through the real backend, keeping every progress event.
    pub fn solve(job: &fx_sim_wire::WireJob) -> (crate::SolveOutput, Events) {
        let mut events = Events::new();
        let out = crate::SimBackend::solve(&crate::FieldCraftBackend, job, &mut |st: WireStage, msg: &str, frac: f32| {
            events.push((st, msg.to_string(), frac));
        });
        match out {
            Ok(out) => (out, events),
            Err(e) => panic!("{} failed to solve: {e}", job.job_id),
        }
    }

    /// The fractions of the events whose message starts with `prefix`, after checking that there
    /// are at least `min_distinct` different ones, each inside `lo..=hi` and never decreasing, and
    /// that the whole run's bar never went backwards.
    pub fn band(events: &Events, prefix: &str, lo: f32, hi: f32, min_distinct: usize) -> Vec<f32> {
        for pair in events.windows(2) {
            if pair[1].2 < pair[0].2 {
                panic!("the bar went backwards: {:?} -> {:?}", pair[0], pair[1]);
            }
        }
        let fractions: Vec<f32> = events.iter().filter(|(_, msg, _)| msg.starts_with(prefix)).map(|e| e.2).collect();
        if let Some(f) = fractions.iter().find(|f| !(lo..=hi).contains(*f)) {
            panic!("`{prefix}` fraction {f} outside {lo}..={hi}: {events:?}");
        }
        let mut distinct = fractions.clone();
        distinct.dedup();
        if distinct.len() < min_distinct {
            panic!("expected at least {min_distinct} increasing `{prefix}` fractions, got {fractions:?} in {events:?}");
        }
        fractions
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    /// One relayed run with an explicit throttle.
    fn run_with_progress<R: Send>(
        stage: WireStage,
        fallback_label: &str,
        frac_lo: f32,
        frac_hi: f32,
        throttle: Duration,
        progress: ProgressSink<'_>,
        work: impl FnOnce() -> R + Send,
    ) -> R {
        Relay { throttle, ..Relay::new(stage, fallback_label, frac_lo, frac_hi) }.run(progress, work).expect("the relay runs the work")
    }

    #[test]
    fn relays_throttled_progress_monotonically_into_range() {
        let mut events: Vec<(WireStage, String, f32)> = Vec::new();
        let mut sink = |st: WireStage, msg: &str, frac: f32| {
            events.push((st, msg.to_string(), frac));
        };

        let result = run_with_progress(WireStage::Solving, "Solving", 0.55, 0.84, Duration::from_millis(20), &mut sink, || {
            fieldcraft_model::progress::stage("Time increment", Some(10.0), "");
            for step in 1..=10 {
                fieldcraft_model::progress::count(step as f64);
                std::thread::sleep(Duration::from_millis(12));
            }
            "ok"
        });

        assert_eq!(result, "ok");
        assert!(events.len() >= 2, "expected multiple throttled updates, got {events:?}");
        for (st, msg, frac) in &events {
            assert_eq!(*st, WireStage::Solving);
            assert!(msg.contains("Time increment"), "unexpected message: {msg}");
            assert!((0.55..=0.84).contains(frac), "fraction {frac} outside 0.55..=0.84");
        }
        for pair in events.windows(2) {
            assert!(pair[0].2 <= pair[1].2, "fractions must be monotonically non-decreasing: {:?} -> {:?}", pair[0], pair[1]);
            assert_ne!(
                (pair[0].1.as_str(), pair[0].2.to_bits()),
                (pair[1].1.as_str(), pair[1].2.to_bits()),
                "duplicate consecutive event emitted: {:?}",
                pair[0]
            );
        }
        let max_frac = events.iter().map(|e| e.2).fold(0.0_f32, f32::max);
        assert!(max_frac > 0.55, "expected progress to advance past frac_lo: {events:?}");
    }

    #[test]
    fn fast_work_exits_immediately_despite_long_throttle() {
        let mut events = Vec::new();
        let mut sink = |st: WireStage, msg: &str, frac: f32| {
            events.push((st, msg.to_string(), frac));
        };

        let start = Instant::now();
        let value = run_with_progress(WireStage::Solving, "Fast solve", 0.2, 0.8, Duration::from_secs(2), &mut sink, || 42_u64);
        let elapsed = start.elapsed();

        assert_eq!(value, 42);
        assert!(elapsed < Duration::from_millis(50), "fast solve took {elapsed:?} with 2s throttle");
    }

    #[test]
    fn emits_heartbeat_when_no_inner_progress_observations() {
        let mut events: Vec<(WireStage, String, f32)> = Vec::new();
        let mut sink = |st: WireStage, msg: &str, frac: f32| {
            events.push((st, msg.to_string(), frac));
        };

        let value = run_with_progress(WireStage::Solving, "Solving Riks arc-length", 0.40, 0.80, Duration::from_millis(50), &mut sink, || {
            std::thread::sleep(Duration::from_millis(1250));
            7_i32
        });

        assert_eq!(value, 7);
        assert!(!events.is_empty(), "expected at least one heartbeat when observations == 0");
        for (st, msg, frac) in &events {
            assert_eq!(*st, WireStage::Solving);
            assert_eq!(*frac, 0.40);
            assert!(msg.starts_with("Solving Riks arc-length (") && msg.ends_with("s elapsed)"), "unexpected heartbeat format: {msg}");
        }
    }

    #[test]
    fn with_threads_forwards_progress_across_rayon_pool() {
        let mut events: Vec<(WireStage, String, f32)> = Vec::new();
        let mut sink = |st: WireStage, msg: &str, frac: f32| {
            events.push((st, msg.to_string(), frac));
        };

        let out = run_with_progress(WireStage::Solving, "Threaded solve", 0.55, 0.84, Duration::from_millis(15), &mut sink, || {
            with_threads(2, || {
                fieldcraft_model::progress::stage("Time increment", Some(5.0), "");
                for i in 1..=5 {
                    fieldcraft_model::progress::count(i as f64);
                    std::thread::sleep(Duration::from_millis(18));
                }
                99_usize
            })
        });

        assert_eq!(out, 99);
        assert!(!events.is_empty(), "expected progress events relayed through with_threads");
        assert!(events.iter().all(|(_, msg, frac)| msg.contains("Time increment") && (0.55..=0.84).contains(frac)), "got {events:?}");
    }

    #[test]
    fn panic_inside_work_propagates_without_deadlocking() {
        let mut sink = |_: WireStage, _: &str, _: f32| {};
        let start = Instant::now();
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            run_with_progress(WireStage::Solving, "Panicking solve", 0.1, 0.9, Duration::from_secs(5), &mut sink, || -> i32 {
                panic!("simulated solver panic");
            })
        }));
        let elapsed = start.elapsed();

        assert!(outcome.is_err(), "panic should propagate to caller");
        assert!(elapsed < Duration::from_millis(100), "panic wakeup took {elapsed:?} with 5s throttle");
    }

    #[test]
    fn deduplicates_identical_snapshots_and_handles_unbounded_stage() {
        let mut events: Vec<(WireStage, String, f32)> = Vec::new();
        let mut sink = |st: WireStage, msg: &str, frac: f32| {
            events.push((st, msg.to_string(), frac));
        };

        run_with_progress(WireStage::Solving, "Unbounded", 0.30, 0.70, Duration::from_millis(15), &mut sink, || {
            // Unbounded stage with done == 0.0 should not emit yet.
            fieldcraft_model::progress::stage("Iterations", None, "iters");
            std::thread::sleep(Duration::from_millis(40));
            // Repeated identical counts should emit only once.
            for _ in 0..4 {
                fieldcraft_model::progress::count(3.0);
                std::thread::sleep(Duration::from_millis(20));
            }
            fieldcraft_model::progress::count(4.0);
            std::thread::sleep(Duration::from_millis(30));
        });

        assert_eq!(events.len(), 2, "expected exactly two distinct unbounded events, got {events:?}");
        assert_eq!(events[0], (WireStage::Solving, "Iterations 3 iters".to_string(), 0.30));
        assert_eq!(events[1], (WireStage::Solving, "Iterations 4 iters".to_string(), 0.30));
    }

    #[test]
    fn a_restarted_stage_never_moves_the_bar_back_and_the_last_snapshot_is_relayed() {
        let mut events: Vec<(WireStage, String, f32)> = Vec::new();
        let mut sink = |st: WireStage, msg: &str, frac: f32| events.push((st, msg.to_string(), frac));
        run_with_progress(WireStage::Solving, "Two stages", 0.2, 0.6, Duration::from_millis(5), &mut sink, || {
            fieldcraft_model::progress::stage("First", Some(4.0), "");
            for k in 1..=4 {
                fieldcraft_model::progress::count(f64::from(k));
                std::thread::sleep(Duration::from_millis(15));
            }
            // A second stage restarting its count at 0 must hold the bar where it is.
            fieldcraft_model::progress::stage("Second", Some(4.0), "");
            fieldcraft_model::progress::count(1.0);
            std::thread::sleep(Duration::from_millis(15));
            // Reported just before returning: the relay still sends it once the work is done.
            fieldcraft_model::progress::count(3.0);
        });
        assert!(events.windows(2).all(|w| w[0].2 <= w[1].2), "fractions went backwards: {events:?}");
        assert!(events.iter().all(|e| (0.2..=0.6).contains(&e.2)), "{events:?}");
        assert!(events.iter().any(|e| e.1 == "First 4 of 4" && (e.2 - 0.6).abs() < 1e-6), "{events:?}");
        assert_eq!(events.last().map(|e| e.1.as_str()), Some("Second 3 of 4"), "the last snapshot is relayed: {events:?}");
    }

    #[test]
    fn steps_split_the_band_and_a_custom_label_names_them() {
        let mut events: Vec<(WireStage, String, f32)> = Vec::new();
        let mut sink = |st: WireStage, msg: &str, frac: f32| events.push((st, msg.to_string(), frac));
        let label = |st: &State| format!("{} at {}", st.stage, count_text(st.done));
        Relay { throttle: Duration::from_millis(5), ..Relay::new(WireStage::Solving, "Two steps", 0.0, 1.0) }
            .label(&label)
            .run(&mut sink, || {
                fieldcraft_model::progress::step("Heat", 1, 2);
                fieldcraft_model::progress::stage("A", Some(2.0), "");
                fieldcraft_model::progress::count(2.0);
                std::thread::sleep(Duration::from_millis(20));
                fieldcraft_model::progress::step("Heat", 2, 2);
                fieldcraft_model::progress::stage("B", Some(2.0), "");
                fieldcraft_model::progress::count(1.0);
                std::thread::sleep(Duration::from_millis(20));
            })
            .expect("the relay runs the work");
        assert_eq!(
            events,
            vec![(WireStage::Solving, "A at 2".to_string(), 0.5), (WireStage::Solving, "B at 1".to_string(), 0.75)],
            "step k of n fills the k-th share of the band"
        );
    }

    #[test]
    fn a_stalled_stage_repeats_its_last_message_with_the_elapsed_time() {
        let mut events: Vec<(WireStage, String, f32)> = Vec::new();
        let mut sink = |st: WireStage, msg: &str, frac: f32| events.push((st, msg.to_string(), frac));
        run_with_progress(WireStage::Solving, "Load", 0.5, 0.9, Duration::from_millis(10), &mut sink, || {
            fieldcraft_model::progress::stage("Load factor", Some(1.0), "");
            fieldcraft_model::progress::count(0.5);
            std::thread::sleep(Duration::from_millis(1300));
        });
        let first = events.first().cloned().expect("an event");
        assert_eq!((first.0, first.1.as_str()), (WireStage::Solving, "Load factor 0.500 of 1"));
        assert!((first.2 - 0.7).abs() < 1e-6, "{first:?}");
        let beat = events.get(1).expect("a heartbeat after a quiet second");
        assert!(beat.1.starts_with("Load factor 0.500 of 1 (") && beat.1.ends_with("s elapsed)"), "{beat:?}");
        assert_eq!(beat.2, first.2);
    }

    #[test]
    fn a_solver_thread_that_never_ran_the_work_is_an_internal_error_not_a_panic() {
        match joined::<u32>(Ok(None)) {
            Err(WorkerError::Internal(msg)) => assert!(msg.contains("before it ran the solve"), "{msg}"),
            other => panic!("expected an internal error, got {other:?}"),
        }
        assert_eq!(joined(Ok(Some(5_u32))).expect("value"), 5);
    }
}
