//! Load stepping of studies with bodies held only through contact.
//!
//! Such a body needs the grounded springs of [`crate::nonlinear::add_stabilization`] until its
//! contact has closed, but springs left in place take a share of the load that belongs to the
//! contact: `K u`, however far the body moves. On a stiff body pressed into a soft one that was
//! 44 % of the load. The springs are therefore only a way to get started:
//!
//! 1. **Seat.** The springs at full stiffness and a small part of the load: the first of
//!    [`SEAT_FACTORS`] that closes the contact of every loaded body.
//! 2. **Load.** The springs at [`RELEASED`] of their stiffness while the load rises to its full
//!    value. The force the stiffer springs held fades linearly with the load factor (FieldCraft
//!    fades whatever a continued step releases), so there is no jump.
//! 3. **Check.** The springs weakened again at constant load. A body that contact holds hardly
//!    moves then. One that moves in proportion to the weakening carries a load that nothing but
//!    the springs holds, and is reported however small that load is. The weaker state is dropped
//!    then, and also when round-off alone lets a body drift along a direction that nothing holds.
//!
//! A pair with friction sticks while it is seated ([`SEAT_FRICTION`]). If that does not converge
//! it is seated without friction, at a small part of the load and, if the load does not follow
//! from there, at the largest of [`SEAT_FACTORS`] (a belt around a drum needs that). The body may
//! slide meanwhile, which is reported when it shows. Any stage that does not converge is tried
//! again with the line search switched the other way.
//!
//! If the load does not converge that way the study is solved with the full springs to the full
//! load and released there. If the springs carry much of the load and cannot be released (a body
//! pulled away, or pushed sideways without friction) the result with the full springs is kept.
//! Results in which contact does not hold every body carry a warning and no safety factors.
//!
//! Every stage continues from the converged state of the one before: displacements, plastic
//! strain, contact pressure and friction.

use std::collections::{BTreeMap, BTreeSet};

use fieldcraft_model::contact::ContactSurfaces;
use fieldcraft_model::{BoundaryCondition, Contact, Direction, Friction, Model, NonlinearStatic, Procedure, Spring, Step, Target};
use fieldcraft_solver::nonlinear::{Frame, Increment};
use fieldcraft_solver::{Error, Limits, StaticResult};

use crate::nonlinear::{NONLINEAR_STEP, PRELOAD_FRACTION, Stabilized};
use crate::vec3_norm;

/// Shares of the load applied while the springs have their full stiffness, tried in turn until
/// the contact closes. Touching faces close at the first; the others are for initial gaps.
pub const SEAT_FACTORS: [f64; 3] = [1e-3, 1e-2, 1e-1];
/// Smallest increment of the seating stage, as a fraction of it.
const SEAT_MIN_INCREMENT: f64 = 0.05;
/// Least friction coefficient of a pair with friction while its contact is seated. Newton often
/// fails to start on a contact that is only just touching and may slip; one that sticks starts.
/// The load that follows is solved with the pair's own coefficient.
pub const SEAT_FRICTION: f64 = 1.0;
/// The coefficient of a seating stage without friction: not zero, so that the pair keeps the
/// friction state the next stage continues from.
const SEAT_SLIP: f64 = 1e-9;
/// Stiffness of the springs, over the full one, once the contact is seated.
pub const RELEASED: f64 = 1e-3;
/// Further weakening of the springs at the full load.
const FURTHER: f64 = 1e-2;
/// The weakening tried when [`FURTHER`] does not converge: enough to tell what holds a body.
const GENTLER: f64 = 0.5;
/// Weakest springs, over the full stiffness: weaker ones are lost to round-off.
const WEAKEST: f64 = 1e-7;
/// The springs are weakened until they carry at most this share of a body's load.
pub const TARGET_SHARE: f64 = 1e-3;
/// A larger share means that something other than the contact holds the body.
pub const ACCEPTED_SHARE: f64 = 1e-2;
/// A body that contact holds moves, when its springs are weakened, by its spring share of its
/// displacement; up to this many times that is taken for a path that gives way.
const GIVES_WAY: f64 = 10.0;
/// A body's movement along directions that nothing holds, over the largest displacement, above
/// which it is mentioned.
const DRIFT_SHARE: f64 = 1e-2;
/// Smallest increment of a check at constant load: a body that contact holds needs one or two.
const CHECK_MIN_INCREMENT: f64 = 0.05;
/// Forces below this share of the model's load are the solver's own residual (its force
/// tolerance is 1e-6).
const NOISE_SHARE: f64 = 2e-6;
/// Share of the springs up to which the check may be made with sticking friction: more than this
/// beyond what friction can hold would show in the springs already.
const STICKING_CHECK_SHARE: f64 = 1e-5;
/// First increment of a stage that releases stiff springs at constant load.
const RELEASE_INCREMENT: f64 = 0.25;
/// Increments a stage at constant load may take even when the load used up the study's own.
const SETTLING_INCREMENTS: u32 = 20;
/// Largest share of the load the springs may carry at an earlier load step without a warning.
const HISTORY_SHARE: f64 = 0.05;

/// One link of the chain of steps.
struct Stage {
    /// The loads it applies; those of the stage before stay as they are.
    loads: BTreeSet<String>,
    /// The load factor it ends at (below 1 only for the first stage).
    factor: f64,
    /// Stiffness of the springs over the full one.
    stiffness: f64,
    initial_increment: f64,
    max_increment: f64,
    /// The study's step fraction at its start and end (equal: the load does not change).
    span: (f64, f64),
    /// The prescribed motions at its end over the study's own.
    motion: f64,
    /// Whether a pair with friction may not slip in it.
    sticks: bool,
    /// Whether it only seats the contact: its points, where the springs carry much of the small
    /// load, are left out of the study's history.
    seats: bool,
    /// The smallest increment, when not the study's own.
    min_increment: Option<f64>,
}

/// What holds a group of bodies at the end.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Hold {
    Contact,
    /// Part of its load stays in the springs however weak they are.
    Springs,
    /// The solve with weaker springs, which would tell, did not converge.
    Unknown,
}

/// How a group of bodies is held at the end.
#[derive(Debug, Clone, Copy)]
pub struct Support {
    pub hold: Hold,
    /// The force its springs carry over its load.
    pub share: f64,
    /// The same without the force that comes from a support carrying the group along: that
    /// support takes it, so it says nothing of what holds the group.
    pub unheld_share: f64,
}

/// The solved study.
pub struct Seated {
    pub result: StaticResult,
    /// The final stiffness of the springs over their full one.
    pub stiffness: f64,
    pub groups: Vec<Support>,
    /// The largest share of the load the springs carry at an earlier point of the history.
    pub history_share: f64,
    /// Per group: how far it drifted along directions that nothing holds, when that shows (m).
    pub drift: Vec<f64>,
    /// How far a contact slid while it was seated without the friction it has, when that shows (m).
    pub seat_slip: f64,
}

/// A solve under way: the model with the steps solved so far, the last state and the history of
/// all of them.
struct Chain<'a> {
    model: Model,
    /// The study's contact pairs, and whether any has friction.
    contacts: BTreeMap<String, Contact>,
    friction: bool,
    /// The study's supports that move.
    motions: BTreeMap<String, BoundaryCondition>,
    settings: NonlinearStatic,
    limits: &'a Limits,
    springs: &'a [Stabilized],
    /// Per group: the contact pairs that touch it.
    pairs: Vec<BTreeSet<String>>,
    /// Per group with a moving support: the translation it prescribes at the full motion.
    carried: Vec<Option<[f64; 3]>>,
    /// The prescribed motions of the last state over the study's own.
    motion: f64,
    stiffness: f64,
    stages: usize,
    /// Whether the last stage only seated the contact ([`Stage::seats`]).
    seating: bool,
    /// The last state; its own increments and frames are moved to the fields below.
    last: Option<StaticResult>,
    increments: Vec<Increment>,
    frames: Vec<Frame>,
    iterations: usize,
    hold: Vec<Hold>,
    history_share: f64,
    drift: Vec<f64>,
    seat_slip: f64,
}

impl<'a> Chain<'a> {
    fn new(model: &Model, settings: &NonlinearStatic, limits: &'a Limits, springs: &'a [Stabilized]) -> Chain<'a> {
        let contacts = model.contacts().clone();
        let friction = contacts.values().any(|c| !c.friction.is_frictionless());
        let motions = moving_supports(model);
        Chain {
            model: model.clone(),
            pairs: springs.iter().map(|g| touching(model, &contacts, g)).collect(),
            carried: springs.iter().map(|g| carried(model, &motions, g)).collect(),
            motion: 0.0,
            contacts,
            friction,
            motions,
            settings: settings.clone(),
            limits,
            springs,
            stiffness: 1.0,
            stages: 0,
            seating: false,
            last: None,
            increments: Vec::new(),
            frames: Vec::new(),
            iterations: 0,
            hold: vec![Hold::Contact; springs.len()],
            history_share: 0.0,
            drift: vec![0.0; springs.len()],
            seat_slip: 0.0,
        }
    }

    /// Solves `stage` from the state reached so far, without moving on to it. Only the springs
    /// and the internal forces that go with them change ([`Self::set_stiffness`] undoes that).
    fn attempt(&mut self, stage: &Stage) -> Result<StaticResult, Error> {
        let mut step = self.model.step(NONLINEAR_STEP).cloned().ok_or_else(|| Error::Internal("the study has no nonlinear step".into()))?;
        // The first point of the load takes the place of the seating ones.
        let used = if self.seating { 0 } else { u32::try_from(self.increments.len()).unwrap_or(u32::MAX) };
        let left = self.settings.max_increments.saturating_sub(used);
        // The cap is for the load steps; a stage at constant load must not fail for want of one.
        let max_increments = if stage.span.0 == stage.span.1 { left.max(SETTLING_INCREMENTS) } else { left };
        if max_increments == 0 {
            return Err(Error::Limit(format!(
                "step `{NONLINEAR_STEP}`: {used} increments reached the step's cap before the full load (raise max_increments)"
            )));
        }
        step.name = stage_name(self.stages);
        step.loads.clone_from(&stage.loads);
        step.procedure = Procedure::NonlinearStatic(NonlinearStatic {
            initial_increment: stage.initial_increment,
            max_increment: stage.max_increment.max(stage.initial_increment),
            min_increment: stage.min_increment.unwrap_or(self.settings.min_increment).min(stage.initial_increment),
            max_increments,
            load_path: (stage.factor < 1.0).then(|| vec![[0.0, 0.0], [1.0, stage.factor]]),
            load_paths: BTreeMap::new(),
            continues_from: self.stages.checked_sub(1).map(stage_name),
            ..self.settings.clone()
        });
        self.set_stiffness(stage.stiffness)?;
        self.set_friction(stage)?;
        for (name, support) in &self.motions {
            self.model.replace_boundary_condition(name, scaled(support, stage.motion))?;
        }
        self.model.add_step(step.clone(), None)?;
        let solved = with_either_search(self.settings.line_search || self.friction, |line_search| {
            if let Procedure::NonlinearStatic(settings) = &mut step.procedure {
                settings.line_search = line_search;
            }
            self.model.replace_step(step.clone())?;
            fieldcraft_solver::solve_nonlinear_from(&self.model, Some(&step.name), self.limits, self.last.as_ref())
        });
        if solved.is_err() {
            self.model.remove_step(&step.name)?;
        }
        solved
    }

    /// Moves on to the state `solved` reached at the end of `stage`.
    fn accept(&mut self, mut solved: StaticResult, stage: &Stage) -> Result<(), Error> {
        self.stages += 1;
        self.append(&mut solved, stage)?;
        if let Some(before) = self.last.take() {
            for w in before.warnings {
                if !solved.warnings.contains(&w) {
                    solved.warnings.push(w);
                }
            }
            solved.stats.factor_entries = solved.stats.factor_entries.max(before.stats.factor_entries);
        }
        self.seating = stage.seats;
        self.motion = stage.motion * stage.factor;
        self.last = Some(solved);
        Ok(())
    }

    fn run(&mut self, stage: &Stage) -> Result<(), Error> {
        let solved = self.attempt(stage)?;
        self.accept(solved, stage)
    }

    /// Moves the history of `solved` behind the one so far, with the study's own load factors.
    /// After a stage that only seated the contact, the first new point takes the place of its
    /// points; a stage at constant load has no load factors of its own, so its end takes the
    /// place of the point it started from. Either way the iterations add up and the attempts cut
    /// back stay.
    fn append(&mut self, solved: &mut StaticResult, stage: &Stage) -> Result<(), Error> {
        let history = solved.nonlinear.as_mut().ok_or_else(|| Error::Internal("a stage without a history".into()))?;
        let mut increments = std::mem::take(&mut history.increments);
        let mut frames = std::mem::take(&mut history.frames);
        self.iterations += history.iterations;
        let (from, to) = stage.span;
        // Exact at both ends, so the full load reads 1 and not 0.9999….
        let map = |factor: f64| if factor >= stage.factor { to } else { from + (to - from) * factor / stage.factor };
        frames.iter_mut().for_each(|f| f.load_factor = map(f.load_factor));
        for i in &mut increments {
            i.load_factor = map(i.load_factor);
            i.size *= to - from;
        }

        // Frames stop once a step holds too many: later ones would no longer match their points.
        let complete = self.frames.len() == self.increments.iter().filter(|i| i.converged).count() + 1;
        if self.frames.is_empty() {
            self.frames = frames;
        } else if from == to {
            if complete && frames.len() > 1 {
                self.frames.pop();
                self.frames.extend(frames.pop());
            }
        } else if self.seating || complete {
            if self.seating {
                self.frames.truncate(1);
            }
            self.frames.extend(frames.into_iter().skip(1));
        }

        // The points another one takes the place of, and that one with those after it.
        let (replaced, points) = if from == to {
            let end = increments.iter().rposition(|i| i.converged).unwrap_or(0);
            let start = self.increments.iter().rposition(|i| i.converged).unwrap_or(0);
            let points = increments.split_off(end);
            (self.increments.split_off(start).into_iter().chain(increments).collect(), points)
        } else if self.seating {
            let points = increments.split_off(increments.iter().position(|i| i.converged).unwrap_or(0));
            (self.increments.drain(..).chain(increments).collect(), points)
        } else {
            (Vec::new(), increments)
        };
        self.increments.append(&mut absorb(replaced, points));
        for (n, i) in self.increments.iter_mut().enumerate() {
            i.number = n + 1;
        }
        Ok(())
    }

    /// Gives the pairs with friction the coefficient `stage` needs: their own, except where they
    /// stick or are seated without friction.
    fn set_friction(&mut self, stage: &Stage) -> Result<(), Error> {
        for (name, contact) in &self.contacts {
            if contact.friction.is_frictionless() {
                continue;
            }
            let mut contact = contact.clone();
            if stage.sticks {
                contact.friction = Friction::coulomb(contact.friction.static_coefficient.max(SEAT_FRICTION));
            } else if stage.seats {
                contact.friction = Friction::coulomb(SEAT_SLIP);
            }
            self.model.replace_contact(name, contact)?;
        }
        Ok(())
    }

    /// Gives the springs `stiffness` times their full stiffness. The last state was in balance
    /// with the old springs; the internal forces it hands on are restated with the new ones, so
    /// the difference is what the next stage releases as its load factor rises.
    fn set_stiffness(&mut self, stiffness: f64) -> Result<(), Error> {
        if stiffness == self.stiffness {
            return Ok(());
        }
        for group in self.springs {
            for (dof, name) in (1u8..).zip(&group.springs) {
                let spring = Spring::Spring {
                    first: Target::Set(group.set.clone()),
                    second: None,
                    direction: Direction::Dof(dof),
                    stiffness: stiffness * group.stiffness_per_node,
                };
                self.model.replace_spring(name, spring)?;
            }
        }
        let change = stiffness - self.stiffness;
        self.stiffness = stiffness;
        let Some(last) = self.last.as_mut() else {
            return Ok(());
        };
        let state = &mut last.nonlinear.as_mut().ok_or_else(|| Error::Internal("a stage without a history".into()))?.end_state;
        // The studies are of solid elements only: three translations per node, in node order.
        let ordered = state.u.len() == 3 * last.displacement.len()
            && state.internal.len() == state.u.len()
            && state.u.iter().zip(last.displacement.iter().flatten()).all(|(a, b)| a == b);
        if !ordered {
            return Err(Error::Internal("the end state is not three translations per node".into()));
        }
        for group in self.springs {
            for label in &group.nodes {
                let Ok(i) = last.nodes.binary_search(label) else { continue };
                for dof in 3 * i..3 * i + 3 {
                    if let (Some(f), Some(u)) = (state.internal.get_mut(dof), state.u.get(dof)) {
                        *f += change * group.stiffness_per_node * u;
                    }
                }
            }
        }
        Ok(())
    }

    /// The largest share of a group's load its springs carry in the last state.
    fn share(&self) -> f64 {
        self.largest_share(|_| [0.0; 3])
    }

    /// The same without what a support that carries the group along puts in them.
    fn unheld_share(&self) -> f64 {
        self.largest_share(|g| self.carried_now(g))
    }

    /// Whether the springs carry so little that the check may be made with sticking friction. A
    /// support that turns or stretches a group also stretches its springs, which says nothing of
    /// what holds it, so more is allowed there.
    fn may_stick(&self) -> bool {
        let small = |g: usize, group: &Stabilized, pairs: &BTreeSet<String>, res: &StaticResult| {
            let moved = self.carried.get(g).is_some_and(Option::is_some);
            spring_share(group, pairs, self.stiffness, self.carried_now(g), res) <= if moved { TARGET_SHARE } else { STICKING_CHECK_SHARE }
        };
        self.last.as_ref().is_some_and(|res| self.springs.iter().zip(&self.pairs).enumerate().all(|(i, (g, pairs))| small(i, g, pairs, res)))
    }

    fn largest_share(&self, carried: impl Fn(usize) -> [f64; 3]) -> f64 {
        let groups = self.springs.iter().zip(&self.pairs).enumerate();
        self.last
            .as_ref()
            .map_or(0.0, |res| groups.map(|(i, (g, pairs))| spring_share(g, pairs, self.stiffness, carried(i), res)).fold(0.0, f64::max))
    }

    /// The translation the supports of group `g` prescribe in the last state.
    fn carried_now(&self, g: usize) -> [f64; 3] {
        self.carried.get(g).copied().flatten().unwrap_or_default().map(|u| self.motion * u)
    }

    /// How far a closed contact slid in `seat`, the stage just solved. The solver gives the slip of
    /// the last increment; the others are taken to slide as much for their size.
    fn slid(&self, seat: &Stage) -> f64 {
        let part = self.increments.iter().rfind(|i| i.converged).map_or(1.0, |i| i.size / (seat.span.1 - seat.span.0));
        let slips = self.last.iter().flat_map(|res| &res.contacts).flat_map(|c| &c.slip);
        slips.map(|s| vec3_norm(*s)).fold(0.0, f64::max) / part
    }

    /// Per group: whether it is loaded and no contact holds it.
    fn open(&self) -> Vec<bool> {
        let open = |g: &Stabilized, pairs: &BTreeSet<String>, res: &StaticResult| {
            !res.contacts.iter().any(|c| pairs.contains(&c.name) && c.closed() > 0) && spring_share(g, pairs, self.stiffness, [0.0; 3], res) > 0.0
        };
        self.springs.iter().zip(&self.pairs).map(|(g, pairs)| self.last.as_ref().is_none_or(|res| open(g, pairs, res))).collect()
    }

    /// Whether the contact of every loaded group has closed.
    fn closed(&self) -> bool {
        !self.open().contains(&true)
    }

    /// Releases stiff springs to [`RELEASED`] at constant load, checks that contact holds every
    /// group, and weakens the springs further while they carry more than [`TARGET_SHARE`].
    fn release(&mut self, loads: &BTreeSet<String>) -> Result<(), Error> {
        let mut by = FURTHER;
        let mut confirmed = false;
        let (mut sticks, mut stuck) = (false, false);
        while !self.springs.is_empty() && self.stiffness > WEAKEST {
            let old = self.stiffness;
            let checks = old <= RELEASED;
            let stage = Stage {
                loads: loads.clone(),
                factor: 1.0,
                stiffness: if checks { (old * by).max(WEAKEST) } else { RELEASED },
                initial_increment: if checks { 1.0 } else { RELEASE_INCREMENT },
                max_increment: 1.0,
                span: (1.0, 1.0),
                motion: 1.0,
                sticks,
                seats: false,
                min_increment: checks.then_some(CHECK_MIN_INCREMENT),
            };
            let solved = match self.attempt(&stage) {
                Ok(solved) => solved,
                Err(e) if may_retry(&e) => {
                    self.set_stiffness(old)?;
                    // Where part of a contact slips, Newton may not converge however small the
                    // change is. With springs that carry next to nothing friction holds what it
                    // has to, and a contact that sticks tells whether anything else is missing.
                    if checks && !confirmed && !stuck && by < GENTLER && self.friction && self.may_stick() {
                        (sticks, stuck) = (true, true);
                        continue;
                    }
                    if checks && !confirmed && by < GENTLER {
                        (sticks, by) = (false, GENTLER);
                        continue;
                    }
                    if !confirmed {
                        self.hold.fill(Hold::Unknown);
                    }
                    return Ok(());
                }
                Err(e) => return Err(e),
            };
            if checks {
                let (held, steady) = self.judge(&solved, old, stage.stiffness);
                confirmed = true;
                if !held || sticks || (!steady && self.share() <= TARGET_SHARE) {
                    self.model.remove_step(&stage_name(self.stages))?;
                    return self.set_stiffness(old);
                }
            }
            self.accept(solved, &stage)?;
            if checks {
                // The drift is a force that round-off leaves over the stiffness of the springs.
                self.drift.iter_mut().for_each(|d| *d *= old / stage.stiffness);
            }
            if checks && self.share() <= TARGET_SHARE {
                break;
            }
        }
        Ok(())
    }

    /// Whether contact holds every group: compares the last state, with the springs at `old` times
    /// their full stiffness, with `solved`, with weaker ones at `new`. Notes what does not hold a
    /// group, and how far it had drifted in the last state. The second value tells whether no
    /// group drifts noticeably with the weaker springs either.
    fn judge(&mut self, solved: &StaticResult, old: f64, new: f64) -> (bool, bool) {
        let Some(last) = &self.last else {
            return (false, false);
        };
        let mut steady = true;
        let weaker = new / old;
        let largest_move = largest_move(last);
        for (g, group) in self.springs.iter().enumerate() {
            let Some(pairs) = self.pairs.get(g) else { continue };
            let (load, all) = group_load(group, pairs, last);
            let share = spring_share(group, pairs, old, self.carried_now(g), last);
            // A force `t` that only the springs hold moves the body by `t / (new K) - t / (old K)`.
            let moved: f64 =
                displacements(group, last).zip(displacements(group, solved)).map(|(a, b)| vec3_norm(std::array::from_fn(|i| b[i] - a[i]))).sum();
            let unheld = new * group.stiffness_per_node * moved / (1.0 - weaker);
            let holds = if share < 1.0 {
                unheld <= weaker * share * (GIVES_WAY * share).min(1.5) * load + NOISE_SHARE * load.max(all)
            } else {
                spring_share(group, pairs, new, self.carried_now(g), solved) <= ACCEPTED_SHARE
            };
            if !holds && let Some(hold) = self.hold.get_mut(g) {
                *hold = Hold::Springs;
            }
            let drift = unheld / (old * group.stiffness_per_node * group.nodes.len().max(1) as f64);
            steady &= drift <= weaker * DRIFT_SHARE * largest_move;
            if let Some(d) = self.drift.get_mut(g) {
                *d = drift;
            }
        }
        (!self.hold.contains(&Hold::Springs), steady)
    }

    /// Makes the study's own step, solved in one go with the full springs, the first stage.
    fn adopt(&mut self, step: &Step, solved: StaticResult) -> Result<(), Error> {
        let name = stage_name(0);
        self.model.add_step(Step { name: name.clone(), ..step.clone() }, None)?;
        let stage = Stage {
            loads: step.loads.clone(),
            factor: 1.0,
            stiffness: 1.0,
            initial_increment: 1.0,
            max_increment: 1.0,
            span: (0.0, 1.0),
            motion: 1.0,
            sticks: false,
            seats: false,
            min_increment: None,
        };
        self.accept(StaticResult { step: name, ..solved }, &stage)?;
        self.history_share = self.last.as_ref().map_or(0.0, |res| self.earlier_share(res));
        Ok(())
    }

    /// The largest share of a group's load at a point of the history before the last that its full
    /// springs carry there; its load is taken to rise with the load factor.
    fn earlier_share(&self, res: &StaticResult) -> f64 {
        let points = self.frames.split_last().map(|(_, earlier)| earlier).unwrap_or_default();
        let mut largest: f64 = 0.0;
        for (group, pairs) in self.springs.iter().zip(&self.pairs) {
            let (load, _) = group_load(group, pairs, res);
            for frame in points.iter().filter(|f| f.load_factor > 0.0 && load > 0.0) {
                let at = group.nodes.iter().filter_map(|label| res.nodes.binary_search(label).ok()).filter_map(|i| frame.displacement.get(i));
                let force: f64 = at.map(|u| group.stiffness_per_node * vec3_norm(*u)).sum();
                largest = largest.max((force / (load * frame.load_factor)).min(1.0));
            }
        }
        largest
    }

    fn into_seated(mut self) -> Result<Seated, Error> {
        let mut result = self.last.take().ok_or_else(|| Error::Internal("no stage was solved".into()))?;
        let groups = self
            .springs
            .iter()
            .zip(&self.pairs)
            .zip(&self.hold)
            .enumerate()
            .map(|(i, ((g, pairs), hold))| {
                let share = |carried| spring_share(g, pairs, self.stiffness, carried, &result);
                let unheld_share = share(self.carried_now(i));
                Support { hold: if unheld_share > ACCEPTED_SHARE { Hold::Springs } else { *hold }, share: share([0.0; 3]), unheld_share }
            })
            .collect();
        let largest_move = largest_move(&result);
        let drift = self.drift.iter().map(|&d| if d > DRIFT_SHARE * largest_move { d } else { 0.0 }).collect();
        result.step = NONLINEAR_STEP.into();
        let history = result.nonlinear.as_mut().ok_or_else(|| Error::Internal("a stage without a history".into()))?;
        history.increments = self.increments;
        history.frames = self.frames;
        history.iterations = self.iterations;
        Ok(Seated { result, stiffness: self.stiffness, groups, history_share: self.history_share, drift, seat_slip: self.seat_slip })
    }
}

fn stage_name(index: usize) -> String {
    format!("{NONLINEAR_STEP}_stage_{index}")
}

/// The contact pairs with a face on one of the group's bodies.
fn touching(model: &Model, contacts: &BTreeMap<String, Contact>, group: &Stabilized) -> BTreeSet<String> {
    let nodes: BTreeSet<u32> = group.nodes.iter().copied().collect();
    let on_group = |set: &str| {
        model.set(set).is_some_and(|s| s.faces.iter().any(|f| model.face_nodes(*f).is_some_and(|labels| labels.iter().any(|n| nodes.contains(n)))))
    };
    contacts
        .iter()
        .filter(|(_, c)| match &c.surfaces {
            ContactSurfaces::Pair { main, secondary } => on_group(main) || on_group(secondary),
            ContactSurfaces::General { .. } => true,
        })
        .map(|(name, _)| name.clone())
        .collect()
}

/// `points` with the iterations of the converged `replaced` counted in the first of them, after
/// the attempts among `replaced` that were cut back.
fn absorb(replaced: Vec<Increment>, mut points: Vec<Increment>) -> Vec<Increment> {
    let (converged, mut out): (Vec<_>, Vec<_>) = replaced.into_iter().partition(|i| i.converged);
    if let Some(first) = points.first_mut() {
        first.augmentations += converged.iter().map(|i| i.augmentations).sum::<usize>();
        let earlier: Vec<_> = converged.into_iter().flat_map(|i| i.iterations).collect();
        first.iterations.splice(0..0, earlier);
    }
    out.append(&mut points);
    out
}

fn largest_move(res: &StaticResult) -> f64 {
    res.displacement.iter().map(|u| vec3_norm(*u)).fold(0.0, f64::max)
}

/// The displacements of the group's nodes.
fn displacements<'a>(group: &'a Stabilized, res: &'a StaticResult) -> impl Iterator<Item = [f64; 3]> + 'a {
    group.nodes.iter().filter_map(|label| res.nodes.binary_search(label).ok()).filter_map(|i| res.displacement.get(i)).copied()
}

/// The force a group's springs carry at `stiffness` times their full stiffness, for displacements
/// counted from the translation `carried`: the vector sum, and the sum of the magnitudes (which also sees springs that only resist a rotation).
fn spring_force(group: &Stabilized, stiffness: f64, carried: [f64; 3], res: &StaticResult) -> ([f64; 3], f64) {
    let k = stiffness * group.stiffness_per_node;
    let (mut sum, mut magnitudes) = ([0.0; 3], 0.0);
    for u in displacements(group, res) {
        let f = std::array::from_fn(|i| k * (u[i] - carried[i]));
        magnitudes += vec3_norm(f);
        for (acc, c) in sum.iter_mut().zip(f) {
            *acc += c;
        }
    }
    (sum, magnitudes)
}

/// A group's own load, and the model's. A group's load is the largest of the applied forces and
/// the reactions on its own nodes and the force of any contact pair that touches it (`pairs`), so
/// a lightly loaded body beside a heavily loaded one is judged by its own.
fn group_load(group: &Stabilized, pairs: &BTreeSet<String>, res: &StaticResult) -> (f64, f64) {
    let contact = |c: &fieldcraft_solver::contact::ContactResult| c.normal_force.abs().max(vec3_norm(c.force));
    let external = res.nonlinear.as_ref().map(|h| h.end_state.external.as_slice()).unwrap_or_default();
    let (mut applied, mut reaction) = (0.0, 0.0);
    for i in group.nodes.iter().filter_map(|label| res.nodes.binary_search(label).ok()) {
        if let Some(&f) = external.get(3 * i..3 * i + 3).and_then(|f| f.first_chunk::<3>()) {
            applied += vec3_norm(f);
        }
        reaction += res.reaction.get(i).map_or(0.0, |r| vec3_norm(*r));
    }
    let load = res.contacts.iter().filter(|c| pairs.contains(&c.name)).map(contact).fold(applied.max(reaction), f64::max);
    let all = res.contacts.iter().map(contact).fold(vec3_norm(res.applied_total).max(vec3_norm(res.reaction_total)), f64::max);
    (load, all)
}

/// The share of a group's load its springs carry (0 for a force within the solver's residual),
/// for displacements counted from the translation `carried`.
fn spring_share(group: &Stabilized, pairs: &BTreeSet<String>, stiffness: f64, carried: [f64; 3], res: &StaticResult) -> f64 {
    let (_, force) = spring_force(group, stiffness, carried, res);
    let (load, all) = group_load(group, pairs, res);
    if force <= NOISE_SHARE * all.max(load) {
        0.0
    } else if load > 0.0 {
        force / load
    } else {
        f64::INFINITY
    }
}

/// Solves with the line search `first` says, and if that does not converge the other way round.
/// Full Newton steps are usually the faster; contact with friction often needs the search.
fn with_either_search(first: bool, mut solve: impl FnMut(bool) -> Result<StaticResult, Error>) -> Result<StaticResult, Error> {
    solve(first).or_else(|e| if may_retry(&e) { solve(!first).map_err(|second| if may_retry(&second) { e } else { second }) } else { Err(e) })
}

/// Whether another way of stepping may get past the error: the load did not converge, or the
/// step ran out of increments. Limits of memory and size stay as they are.
fn may_retry(e: &Error) -> bool {
    match e {
        Error::NotConverged(_) => true,
        Error::Limit(message) => message.starts_with("step `"),
        _ => false,
    }
}

/// The supports that move (are prescribed a displacement other than zero).
fn moving_supports(model: &Model) -> BTreeMap<String, BoundaryCondition> {
    let moves = |v: &Option<f64>| v.is_some_and(|v| v != 0.0);
    model
        .boundary_conditions()
        .iter()
        .filter(|(_, bc)| match bc {
            BoundaryCondition::Displacement { values, .. } => values.iter().any(moves),
            BoundaryCondition::Cylindrical { radial, axial, tangential, .. } => [radial, axial, tangential].into_iter().any(moves),
            _ => false,
        })
        .map(|(name, bc)| (name.clone(), bc.clone()))
        .collect()
}

/// The translation the moving supports on the group's nodes prescribe: per direction their common
/// value, or 0 where they differ (they stretch or turn the body then). `None` without any.
fn carried(model: &Model, motions: &BTreeMap<String, BoundaryCondition>, group: &Stabilized) -> Option<[f64; 3]> {
    let nodes: BTreeSet<u32> = group.nodes.iter().copied().collect();
    let mut found = [None; 3];
    let mut any = false;
    for support in motions.values() {
        let (target, values) = match support {
            BoundaryCondition::Displacement { target, values } => (target, values.as_slice()),
            BoundaryCondition::Cylindrical { target, .. } => (target, [].as_slice()),
            _ => continue,
        };
        if !target.set().and_then(|set| model.set(set)).is_some_and(|s| s.nodes.iter().any(|n| nodes.contains(n))) {
            continue;
        }
        any = true;
        for (seen, value) in found.iter_mut().zip(values) {
            if let Some(v) = *value {
                *seen = Some(if seen.is_none_or(|s| s == v) { v } else { 0.0 });
            }
        }
    }
    any.then(|| found.map(Option::unwrap_or_default))
}

/// The support with `factor` times its motion.
fn scaled(support: &BoundaryCondition, factor: f64) -> BoundaryCondition {
    let mut out = support.clone();
    match &mut out {
        BoundaryCondition::Displacement { values, .. } => values.iter_mut().flatten().for_each(|v| *v *= factor),
        BoundaryCondition::Cylindrical { radial, axial, tangential, .. } => {
            [radial, axial, tangential].into_iter().flatten().for_each(|v| *v *= factor);
        }
        _ => {}
    }
    out
}

/// The stage that seats the contact at `factor` of the load, and the loading stages of the
/// study: one, or two with a preload (a support that moves does so over both).
fn stages(step: &Step, settings: &NonlinearStatic, factor: f64, seat_sticks: bool) -> (Stage, Vec<Stage>) {
    let released = |loads: &BTreeSet<String>, span: (f64, f64)| {
        let part = span.1 - span.0;
        Stage {
            loads: loads.clone(),
            factor: 1.0,
            stiffness: RELEASED,
            initial_increment: (settings.initial_increment / part).min(1.0),
            max_increment: (settings.max_increment / part).min(1.0),
            span,
            motion: span.1,
            sticks: false,
            seats: false,
            min_increment: None,
        }
    };
    let seat = |loads: &BTreeSet<String>, end: f64| Stage {
        loads: loads.clone(),
        factor,
        stiffness: 1.0,
        initial_increment: 1.0,
        max_increment: 1.0,
        span: (0.0, end * factor),
        motion: end,
        sticks: seat_sticks,
        seats: true,
        // A seating load is as hard to converge at any size: cutting it back gains little.
        min_increment: Some(SEAT_MIN_INCREMENT),
    };
    if settings.load_paths.is_empty() {
        return (seat(&step.loads, 1.0), vec![released(&step.loads, (factor, 1.0))]);
    }
    // A preload is a load already at its full value at the end of the preload.
    let preload: BTreeSet<String> = settings
        .load_paths
        .iter()
        .filter(|(_, path)| path.iter().any(|p| p[0] == PRELOAD_FRACTION && p[1] == 1.0))
        .map(|(name, _)| name.clone())
        .collect();
    (
        seat(&preload, PRELOAD_FRACTION),
        vec![released(&preload, (PRELOAD_FRACTION * factor, PRELOAD_FRACTION)), released(&step.loads, (PRELOAD_FRACTION, 1.0))],
    )
}

/// How the solve in stages ended.
enum Staged {
    Done(Box<Seated>),
    /// The springs hold much of a body's load, so they cannot be released; per group, what
    /// holds it.
    HeldBySprings(Vec<Hold>),
    /// The contact did not close at a small load, or the load did not converge.
    Failed,
}

/// Seats the contact, loads it with released springs and checks that contact holds the bodies.
fn in_stages(model: &Model, step: &Step, settings: &NonlinearStatic, limits: &Limits, springs: &[Stabilized]) -> Result<Staged, Error> {
    let mut factors = SEAT_FACTORS.into_iter();
    let mut next = factors.next();
    let mut seat_sticks = true;
    while let Some(factor) = next {
        let (seat, loading) = stages(step, settings, factor, seat_sticks);
        let mut chain = Chain::new(model, settings, limits, springs);
        // Only a seat that fails is tried without friction: a load that does not converge from a
        // seated contact is usually one that friction cannot hold.
        let seated = chain.run(&seat);
        if let Err(e) = seated {
            if !may_retry(&e) {
                return Err(e);
            }
            if chain.friction && seat_sticks {
                seat_sticks = false;
                continue;
            }
            return Ok(Staged::Failed);
        }
        let slip = if chain.friction && !seat_sticks { chain.slid(&seat) } else { 0.0 };
        let mut load = || -> Result<bool, Error> {
            if !chain.closed() {
                return Ok(false);
            }
            let seated = chain.unheld_share();
            for stage in &loading {
                chain.run(stage)?;
            }
            // What the full springs held fades over the loading; it weighs most at the first point.
            if let (Some(stage), Some(first)) = (loading.first(), chain.increments.iter().find(|i| i.converged)) {
                let (from, to) = stage.span;
                let done = (first.load_factor - from) / (to - from);
                chain.history_share = seated * factor * (1.0 - done) / (factor + (1.0 - factor) * done);
            }
            chain.release(&step.loads)?;
            if slip > DRIFT_SHARE * chain.last.as_ref().map_or(0.0, largest_move) {
                chain.seat_slip = slip;
            }
            Ok(true)
        };
        match load() {
            Ok(false) => next = factors.next(),
            Ok(true) if chain.unheld_share() > ACCEPTED_SHARE => {
                let hold = chain.into_seated()?.groups.into_iter().map(|g| g.hold).collect::<Vec<_>>();
                return Ok(if hold.contains(&Hold::Unknown) { Staged::Failed } else { Staged::HeldBySprings(hold) });
            }
            Ok(true) => return chain.into_seated().map(|s| Staged::Done(Box::new(s))),
            // Friction set on a firmer contact starts more easily: the largest seat is next.
            Err(e) if may_retry(&e) && !seat_sticks => next = factors.next_back(),
            Err(e) if may_retry(&e) => return Ok(Staged::Failed),
            Err(e) => return Err(e),
        }
    }
    Ok(Staged::Failed)
}

/// Solves the study's nonlinear step, whose springs `springs` steady the bodies held only
/// through contact (see the module docs). Without such bodies the step is solved as it stands,
/// and in stages only if that does not converge.
pub fn solve(model: &Model, limits: &Limits, springs: &[Stabilized]) -> Result<Seated, Error> {
    let step = model.step(NONLINEAR_STEP).ok_or_else(|| Error::Internal("the study has no nonlinear step".into()))?;
    let Procedure::NonlinearStatic(settings) = &step.procedure else {
        return Err(Error::Internal("the study's step is not nonlinear".into()));
    };
    let whole = || fieldcraft_solver::solve_nonlinear(model, Some(NONLINEAR_STEP), limits);
    if springs.is_empty() {
        return match whole() {
            Ok(result) => Ok(Seated { result, stiffness: 1.0, groups: Vec::new(), history_share: 0.0, drift: Vec::new(), seat_slip: 0.0 }),
            Err(e) if may_retry(&e) && settings.arc_length.is_none() && !model.contacts().is_empty() => {
                match in_stages(model, step, settings, limits, springs)? {
                    Staged::Done(seated) => Ok(*seated),
                    Staged::HeldBySprings(_) | Staged::Failed => Err(e),
                }
            }
            Err(e) => Err(e),
        };
    }
    let staged = in_stages(model, step, settings, limits, springs)?;
    if let Staged::Done(seated) = staged {
        return Ok(*seated);
    }
    // The full springs to the full load, released there if the contact may hold the bodies.
    let full = whole().map_err(|e| match (e, &staged) {
        (Error::NotConverged(why), Staged::HeldBySprings(hold)) => {
            let loose: Vec<&str> = springs.iter().zip(hold).filter(|(_, h)| **h != Hold::Contact).map(|(g, _)| g.label.as_str()).collect();
            if loose.is_empty() {
                return Error::NotConverged(why);
            }
            Error::NotConverged(format!("{why}; contact alone does not hold {}, which needs a support or friction that holds it", loose.join(", ")))
        }
        (e, _) => e,
    })?;
    let mut chain = Chain::new(model, settings, limits, springs);
    chain.adopt(step, full)?;
    match staged {
        Staged::HeldBySprings(hold) => chain.hold = hold,
        // Without contact nothing else holds a loaded body.
        _ if !chain.closed() => chain.hold = chain.open().into_iter().map(|open| if open { Hold::Springs } else { Hold::Contact }).collect(),
        _ => chain.release(&step.loads)?,
    }
    chain.into_seated()
}

/// Whether contact holds every body, rather than the springs.
pub fn holds(seated: &Seated) -> bool {
    seated.groups.iter().all(|g| g.hold == Hold::Contact)
}

/// What the springs carry at the end, and a plain warning when contact does not hold a body.
pub fn warnings(springs: &[Stabilized], seated: &Seated) -> Vec<String> {
    let mut out = Vec::new();
    for (group, Support { hold, share, unheld_share }) in springs.iter().zip(&seated.groups) {
        let (force, magnitudes) = spring_force(group, seated.stiffness, [0.0; 3], &seated.result);
        let percent = if share.is_finite() { format!(" ({:.3}% of its load)", 100.0 * share) } else { String::new() };
        out.push(format!("The stabilizing springs of {} carry {:.4e} N at the end{percent}", group.label, vec3_norm(force)));
        let withheld = "its displacements, stresses and contact pressures are not reliable, and safety factors and fatigue life are withheld";
        match hold {
            Hold::Contact if *share > ACCEPTED_SHARE && *unheld_share <= ACCEPTED_SHARE => out.push(format!(
                "A support that moves {} also pulls against its stabilizing springs, so that support's reaction is wrong by up to {:.3e} N{percent}",
                group.label, magnitudes
            )),
            Hold::Contact => {}
            Hold::Springs => {
                let drift = magnitudes / (seated.stiffness * group.stiffness_per_node * group.nodes.len().max(1) as f64);
                out.push(format!(
                    "Contact alone does not hold {}: artificial springs hold part of its load{percent} and let it move {:.3e} m on average, so {withheld}. Add a support or friction that holds it, or check that the loads press it into contact",
                    group.label, drift
                ));
            }
            Hold::Unknown => out.push(format!(
                "Could not confirm that contact alone holds {}: the solve did not converge without the springs that steady it, so {withheld}. Add a support that holds it, or use smaller load increments",
                group.label
            )),
        }
    }
    for (group, drift) in
        springs.iter().zip(&seated.drift).zip(&seated.groups).filter(|((_, d), g)| **d > 0.0 && g.hold == Hold::Contact).map(|(g, _)| g)
    {
        out.push(format!(
            "Nothing holds {} along at least one direction. No significant force acts along it, so stresses are not affected, but its position there is not determined: about {drift:.1e} m of its displacement is numerical drift. Add a support in that direction",
            group.label
        ));
    }
    if seated.seat_slip > 0.0 {
        out.push(format!(
            "The contact could only be closed without its friction, at a small part of the load. It slid by up to {:.1e} m meanwhile, and up to that much sliding remains in the displacements",
            seated.seat_slip
        ));
    }
    if seated.history_share > HISTORY_SHARE {
        out.push(format!(
            "The load steps before the last include up to {:.0}% of the load carried by the stabilizing springs, so their contact forces and stresses are low; only the last step is free of it. If the parts start with a gap between them, closing it avoids this",
            100.0 * seated.history_share
        ));
    }
    out
}

/// The groups with the stiffness their springs ended at.
pub fn final_springs(springs: &[Stabilized], stiffness: f64) -> Vec<Stabilized> {
    springs.iter().map(|g| Stabilized { stiffness_per_node: stiffness * g.stiffness_per_node, ..g.clone() }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SimBackend;
    use crate::nonlinear::{contact_blocks_job, preload_blocks_job};
    use crate::tied::face;
    use fx_sim_wire::{WireAnalysisType, WireJob, WireLoad, WireNonlinearSummary, WireResultSummary};

    const PRESS: f64 = 1000.0;

    fn solve(job: &WireJob) -> WireResultSummary {
        crate::FieldCraftBackend.solve(job, &mut crate::no_progress()).expect("solve").summary
    }

    fn nonlinear(s: &WireResultSummary) -> &WireNonlinearSummary {
        s.nonlinear.as_ref().expect("nonlinear summary")
    }

    /// The pressed blocks with A made of a soft polymer, so the steel block B moves far and its
    /// springs, left in place, would take a visible share of the force.
    fn soft_job(id: &str) -> WireJob {
        let mut job = contact_blocks_job(id, Some(PRESS), None);
        let a = job.bodies.first_mut().expect("block A");
        a.material.young_pa = 50e6;
        if let WireAnalysisType::NonlinearStatic { nonlinear_geometry, .. } = &mut job.analysis {
            *nonlinear_geometry = false;
        }
        job
    }

    fn unreliable(s: &WireResultSummary) -> bool {
        s.warnings.iter().any(|w| w.contains("Contact alone does not hold") || w.contains("Could not confirm that contact"))
    }

    fn sideways(job: &mut WireJob, force: f64) {
        job.constraints.retain(|c| c.name() != "B on y");
        job.loads.push(WireLoad::ForceOnFaces {
            name: "Sideways".into(),
            face_refs: vec![face(1, "Y_MAX")],
            face_names: Vec::new(),
            force_n: [0.0, force, 0.0],
        });
    }

    #[test]
    fn a_stiff_body_on_a_soft_one_gives_the_contact_its_whole_load() {
        let s = solve(&soft_job("seat-soft"));
        let nl = nonlinear(&s);
        // Springs of 1e-4 E L = 6.9e5 N/m against E A / L = 1e6 N/m would have kept 41 %.
        assert!((nl.contacts[0].normal_force_n / PRESS - 1.0).abs() < 1e-3, "{}", nl.contacts[0].normal_force_n);
        assert!((s.reaction_force_n[0].abs() / PRESS - 1.0).abs() < 1e-3, "{:?}", s.reaction_force_n);
        // δ = F L / (E A) of block A.
        let delta = PRESS * 0.02 / (50e6 * 4e-4);
        assert!((s.max_displacement_m / delta - 1.0).abs() < 5e-3, "{} against {delta}", s.max_displacement_m);
        assert!(!unreliable(&s), "{:?}", s.warnings);
        assert!(s.min_safety_factor.is_some());
        // The points on the way also carry their own load: the seating force fades out.
        let mut last = 0.0;
        for p in &nl.history {
            assert!(p.load_factor > last && p.load_factor > SEAT_FACTORS[0], "{}", p.load_factor);
            last = p.load_factor;
            assert!((p.reaction_force_mag_n / (PRESS * p.load_factor) - 1.0).abs() < 0.02, "{p:?}");
        }
        assert_eq!(last, 1.0);
        assert!(s.equilibrium_error_rel < 1e-6, "{}", s.equilibrium_error_rel);
    }

    #[test]
    fn a_preload_is_held_while_the_service_load_rises() {
        let mut job = preload_blocks_job();
        job.bodies[0].material.young_pa = 50e6;
        let s = solve(&job);
        let nl = nonlinear(&s);
        let at = |lf: f64| nl.history.iter().find(|p| p.load_factor == lf).unwrap_or_else(|| panic!("no point at {lf}")).reaction_force_mag_n;
        assert!((at(PRELOAD_FRACTION) / PRESS - 1.0).abs() < 2e-3, "{}", at(PRELOAD_FRACTION));
        assert!((at(1.0) / 900.0 - 1.0).abs() < 2e-3, "{}", at(1.0));
        assert!(!unreliable(&s), "{:?}", s.warnings);
    }

    #[test]
    fn a_body_contact_does_not_hold_is_reported() {
        // Pulled off, and pushed sideways without friction.
        let mut off = soft_job("seat-off");
        if let Some(WireLoad::ForceOnFaces { force_n, .. }) = off.loads.first_mut() {
            force_n[0] = PRESS;
        }
        let s = solve(&off);
        assert_eq!(nonlinear(&s).contacts[0].closed_nodes, 0);
        assert!(unreliable(&s), "{:?}", s.warnings);
        assert!(s.min_safety_factor.is_none() && s.body_summaries.iter().all(|b| b.min_safety_factor.is_none()));
        let mut slide = contact_blocks_job("seat-slide", Some(PRESS), None);
        sideways(&mut slide, 100.0);
        let s = solve(&slide);
        assert!(unreliable(&s), "{:?}", s.warnings);
    }

    #[test]
    fn the_restated_spring_force_fades_from_the_first_point_on() {
        // One increment to a quarter of the load: any error in the force the released springs
        // hand on shows in full there.
        let s = solve(&soft_job("seat-restated"));
        let first = &nonlinear(&s).history[0];
        assert!(first.load_factor < 0.5, "{}", first.load_factor);
        // The full springs held 41 % of the seating load; that fades with 1 - λ.
        let kept = 0.41 * SEAT_FACTORS[0] * (1.0 - first.load_factor) / (1.0 - SEAT_FACTORS[0]);
        let expected = PRESS * (first.load_factor - kept);
        assert!((first.reaction_force_mag_n / expected - 1.0).abs() < 1e-3, "{} against {expected}", first.reaction_force_mag_n);
    }

    #[test]
    fn a_small_load_that_contact_does_not_hold_is_reported() {
        // From 5 % down to 0.001 % of the press, along the frictionless faces.
        for (soft, force) in [(true, 0.01), (true, 0.5), (true, 5.0), (false, 0.01), (false, 0.05), (false, 0.5), (false, 5.0), (false, 50.0)] {
            let mut job = if soft { soft_job("seat-small") } else { contact_blocks_job("seat-small", Some(PRESS), None) };
            sideways(&mut job, force);
            let s = solve(&job);
            assert!(unreliable(&s), "{force} N: {:?}", s.warnings);
            assert!(s.min_safety_factor.is_none() && s.body_summaries.iter().all(|b| b.min_safety_factor.is_none()), "{force} N");
            // The springs are not weakened further: the drift stays that of K = 1e-3 K0.
            assert!(s.max_displacement_m < 2e-2, "{force} N: {}", s.max_displacement_m);
        }
    }

    #[test]
    fn a_direction_nothing_holds_and_nothing_loads_is_no_failure() {
        for soft in [true, false] {
            let mut job = if soft { soft_job("seat-neutral") } else { contact_blocks_job("seat-neutral", Some(PRESS), None) };
            job.constraints.retain(|c| c.name() != "B on y");
            let s = solve(&job);
            assert!(!unreliable(&s) && s.min_safety_factor.is_some(), "{:?}", s.warnings);
            let c = &nonlinear(&s).contacts[0];
            assert!((c.normal_force_n / PRESS - 1.0).abs() < 2e-3, "{}", c.normal_force_n);
        }
    }

    #[test]
    fn an_initial_gap_is_closed_before_the_springs_are_released() {
        for gap in [0.002, 0.05] {
            let mut job = soft_job("seat-gap");
            let steel = job.bodies[1].material.clone();
            job.bodies[1] = crate::tied::box_body("B", [20.0; 3], [20.0 + gap, 0.0, 0.0], steel, Some(0.005));
            let s = solve(&job);
            let nl = nonlinear(&s);
            assert!((nl.contacts[0].normal_force_n / PRESS - 1.0).abs() < 1e-3, "{gap} mm: {}", nl.contacts[0].normal_force_n);
            assert!(!unreliable(&s) && s.min_safety_factor.is_some(), "{gap} mm: {:?}", s.warnings);
            let low = nl.history.iter().any(|p| p.reaction_force_mag_n < (1.0 - HISTORY_SHARE) * PRESS * p.load_factor);
            let told = s.warnings.iter().any(|w| w.contains("load steps before the last"));
            assert!(!low || told, "{gap} mm: {:?} {:?}", nl.history, s.warnings);
        }
    }

    /// Block C behind B, pressed against it.
    fn stacked(side: Option<f64>) -> WireJob {
        use fx_sim_wire::{WireConstraint, WireContact};
        let mut job = soft_job("seat-stacked");
        let steel = job.bodies[1].material.clone();
        job.bodies.push(crate::tied::box_body("C", [20.0; 3], [40.0, 0.0, 0.0], steel, Some(0.005)));
        job.contacts.push(WireContact {
            name: "BC".into(),
            main: vec![face(1, "X_MAX")],
            secondary: vec![face(2, "X_MIN")],
            friction: 0.0,
            penalty_scale: None,
        });
        let force = |name: &str, on: &str, force_n: [f64; 3]| WireLoad::ForceOnFaces {
            name: name.into(),
            face_refs: vec![face(2, on)],
            face_names: Vec::new(),
            force_n,
        };
        let roller = |name: &str, on: &str, values_m: [Option<f64>; 3]| WireConstraint::Displacement {
            name: name.into(),
            face_refs: vec![face(2, on)],
            face_names: Vec::new(),
            values_m,
        };
        job.loads = vec![force("Press", "X_MAX", [-PRESS, 0.0, 0.0])];
        job.constraints.push(roller("C on z", "Z_MIN", [None, None, Some(0.0)]));
        match side {
            None => job.constraints.push(roller("C on y", "Y_MIN", [None, Some(0.0), None])),
            Some(f) => job.loads.push(force("Side", "Y_MAX", [0.0, f, 0.0])),
        }
        job
    }

    #[test]
    fn each_body_of_a_stack_is_judged_on_its_own() {
        let s = solve(&stacked(None));
        assert!(!unreliable(&s), "{:?}", s.warnings);
        for c in &nonlinear(&s).contacts {
            assert!((c.normal_force_n / PRESS - 1.0).abs() < 1e-3, "{} {}", c.name, c.normal_force_n);
        }
        let s = solve(&stacked(Some(5.0)));
        let flagged: Vec<_> = s.warnings.iter().filter(|w| w.contains("Contact alone does not hold")).collect();
        assert!(flagged.len() == 1 && flagged[0].contains('C'), "{flagged:?}");
    }

    #[test]
    fn a_preload_holds_a_body_while_a_support_drags_it() {
        // Pressed with 1000 N at μ = 0.3 and dragged along the contact: it slips, everywhere at
        // once or (with the face free to bulge) first in part.
        // A longer drag also stretches the springs further; the support takes that, not the contact.
        for (poisson, drag) in [(0.0, 1e-3), (0.3, 1e-3), (0.3, 2e-3), (0.0, 5e-2)] {
            let mut job = contact_blocks_job("seat-drag", Some(PRESS), None);
            job.contacts[0].friction = 0.3;
            job.bodies.iter_mut().for_each(|b| b.material.poisson = poisson);
            for c in &mut job.constraints {
                if let fx_sim_wire::WireConstraint::Displacement { name, values_m, .. } = c
                    && name == "B on y"
                {
                    values_m[1] = Some(drag);
                }
            }
            if let WireAnalysisType::NonlinearStatic { preload_loads, nonlinear_geometry, .. } = &mut job.analysis {
                *preload_loads = vec!["Press".into()];
                *nonlinear_geometry = false;
            }
            let s = solve(&job);
            assert!(!unreliable(&s) && s.min_safety_factor.is_some(), "{poisson} {drag}: {:?}", s.warnings);
            let r = nonlinear(&s).contacts[0].normal_force_n;
            assert!((r / PRESS - 1.0).abs() < 5e-3, "{r}");
            assert!((s.max_displacement_m / drag - 1.0).abs() < 0.05, "{}", s.max_displacement_m);
        }
    }

    #[test]
    fn a_long_drag_does_not_hide_a_load_that_nothing_holds() {
        // Dragged along y on frictionless faces, with and without a small force along z.
        for force in [0.0, 0.1] {
            let mut job = contact_blocks_job("seat-drag-side", Some(PRESS), None);
            job.constraints.retain(|c| c.name() != "B on z");
            for c in &mut job.constraints {
                if let fx_sim_wire::WireConstraint::Displacement { name, values_m, .. } = c
                    && name == "B on y"
                {
                    values_m[1] = Some(5e-2);
                }
            }
            if let WireAnalysisType::NonlinearStatic { nonlinear_geometry, .. } = &mut job.analysis {
                *nonlinear_geometry = false;
            }
            if force > 0.0 {
                job.loads.push(WireLoad::ForceOnFaces {
                    name: "Side".into(),
                    face_refs: vec![face(1, "Z_MAX")],
                    face_names: Vec::new(),
                    force_n: [0.0, 0.0, force],
                });
            }
            let s = solve(&job);
            assert_eq!(unreliable(&s), force > 0.0, "{force} N: {:?}", s.warnings);
        }
    }

    #[test]
    fn a_study_that_uses_every_increment_is_still_checked() {
        let mut job = soft_job("seat-cap");
        let steps = u32::try_from(nonlinear(&solve(&job)).history.len()).expect("count");
        if let WireAnalysisType::NonlinearStatic { max_increments, .. } = &mut job.analysis {
            *max_increments = steps;
        }
        let s = solve(&job);
        assert!(!unreliable(&s) && s.min_safety_factor.is_some(), "{steps}: {:?}", s.warnings);
        assert!((nonlinear(&s).contacts[0].normal_force_n / PRESS - 1.0).abs() < 1e-3);
        // Solved in stages: the points on the way are free of the springs too.
        assert!(!s.warnings.iter().any(|w| w.contains("load steps before the last")), "{:?}", s.warnings);
    }

    #[test]
    fn friction_holds_a_body_up_to_its_limit() {
        for (force, holds) in [(200.0, true), (400.0, false)] {
            let mut job = contact_blocks_job("seat-friction", Some(PRESS), None);
            job.contacts[0].friction = 0.3;
            sideways(&mut job, force);
            match crate::FieldCraftBackend.solve(&job, &mut crate::no_progress()) {
                Ok(out) => {
                    assert_eq!(unreliable(&out.summary), !holds, "{force} N: {:?}", out.summary.warnings);
                    if holds {
                        let r = out.summary.reaction_force_n;
                        assert!((r[1].abs() / force - 1.0).abs() < 1e-2, "{r:?}");
                    }
                }
                Err(e) => assert!(!holds, "{force} N: {e}"),
            }
        }
    }

    #[test]
    fn replaced_points_leave_their_iterations_and_cutbacks() {
        let point = |load_factor: f64, converged: bool| Increment {
            number: 0,
            load_factor,
            size: 0.1,
            iterations: Vec::new(),
            converged,
            cutback: None,
            negative_pivots: 0,
            augmentations: 1,
        };
        let out = absorb(vec![point(0.1, false), point(0.1, true)], vec![point(0.5, true), point(1.0, true)]);
        let seen: Vec<_> = out.iter().map(|i| (i.load_factor, i.converged, i.augmentations)).collect();
        assert_eq!(seen, [(0.1, false, 1), (0.5, true, 2), (1.0, true, 1)]);
    }
}
