//! The averaging window of a drop test's stress and floor force, and the peaks and frames read
//! through it.
//!
//! An impact on a rigid floor starts with a jump: a wave front that in the continuum has no
//! thickness, and in a mesh is a few elements thick, with ringing behind it. The highest stress of
//! any single time step therefore belongs to the mesh. So does the force of a single step: the
//! floor stops the lowest layer of nodes within one step whatever its mass. What converges is the
//! mean over a time that belongs to the part. The window here is
//!
//! `W = 3 V / (A c_L)`,
//!
//! `V` and `A` the volume and surface area of the body and `c_L` its dilatational wave speed: half
//! the time a wave takes to cross a cube or a sphere, and a quarter of the time either stays on the
//! floor. The peak stress is the largest von Mises stress of the stress tensor averaged over any
//! window of that length, and the peak floor force the largest mean force.

use std::collections::VecDeque;
use std::ops::Range;

use fieldcraft_explicit::Energies;

use crate::drop_elements::Elements;

/// Blocks of steps a window is made of: the resolution with which it slides.
const BLOCKS: f64 = 8.0;

/// One explicit frame per mesh node.
pub struct NodalFrame {
    pub time: f64,
    pub displacement: Vec<[f64; 3]>,
    pub von_mises: Vec<f64>,
    pub plastic_strain: Option<Vec<f64>>,
}

/// One frame with its energies and floor force.
pub struct DropFrame {
    pub nodal: NodalFrame,
    pub energies: Energies,
    pub contact_force_n: f64,
}

/// What the run has at the end of a time step.
#[derive(Clone, Copy)]
pub struct Instant<'a> {
    pub time: f64,
    pub u: &'a [f64],
    pub energies: Energies,
}

/// The motion kept at one instant.
#[derive(Clone)]
struct Kept {
    time: f64,
    displacement: Vec<[f64; 3]>,
    plastic_strain: Option<Vec<f64>>,
    energies: Energies,
}

impl Kept {
    fn new(at: Instant<'_>, elements: &Elements, plastic: bool) -> Self {
        Self {
            time: at.time,
            displacement: at.u.as_chunks::<3>().0.to_vec(),
            plastic_strain: plastic.then(|| elements.plastic_strain()),
            energies: at.energies,
        }
    }

    fn frame(self, elements: &Elements, time: f64, von_mises: Vec<f64>, force: f64) -> DropFrame {
        let plastic_strain = self.plastic_strain.map(|p| elements.nodal_scalar(&p));
        DropFrame {
            nodal: NodalFrame { time, displacement: self.displacement, von_mises, plastic_strain },
            energies: self.energies,
            contact_force_n: force,
        }
    }
}

/// A few consecutive time steps.
struct Block {
    span: f64,
    impulse: f64,
    /// Time integral of every stress sample.
    stress: Vec<[f32; 6]>,
    /// The highest von Mises stress of the block's mean stress in every element.
    highest: Vec<f32>,
    end: Kept,
}

/// The highest stress of a run and where the elements stand there.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct StressPeak {
    pub von_mises: f64,
    /// Mesh node it is at.
    pub node: usize,
    /// How far the elements around the node disagree about it, as a share of it.
    pub spread: f64,
    /// The end of its averaging window (s).
    pub at: f64,
}

/// Averages the stresses and floor force of a run over a sliding window.
pub struct Observer {
    window: f64,
    plastic: bool,
    bodies: Vec<Range<usize>>,
    blocks: VecDeque<Block>,
    open: Vec<[f64; 6]>,
    open_span: f64,
    open_impulse: f64,
    blow: (f64, f64),
    pending: VecDeque<Kept>,
    pub frames: Vec<DropFrame>,
    pub peak_frame: Option<DropFrame>,
    /// Highest windowed stress per body.
    pub peaks: Vec<StressPeak>,
    /// Highest stress of any single block per body (Pa): what the window averages out.
    pub momentary: Vec<f64>,
}

/// The highest recovered von Mises stress above `floor` in the nodes of `range`, and its node. Nodes
/// whose bound from the elements' own `bounds` is no higher are left out: after the first blow that is
/// nearly all of them, and the recovery is most of the work here.
fn highest(elements: &Elements, samples: &[[f64; 6]], bounds: &[f32], yielded: &[bool], range: &Range<usize>, floor: f64) -> Option<(usize, f64)> {
    let nodes: Vec<usize> = range.clone().filter(|&i| elements.may_exceed(i, bounds, floor)).collect();
    let values = elements.von_mises_at(&nodes, samples, yielded);
    let mut best: Option<(usize, f64)> = None;
    for (&i, v) in nodes.iter().zip(values) {
        if v.is_nan() {
            return Some((i, v));
        }
        if v > best.map_or(floor, |(_, b)| b) {
            best = Some((i, v));
        }
    }
    best
}

/// The memory (bytes) an element with `samples` stress samples takes in an [`Observer`].
pub fn element_bytes(samples: usize) -> usize {
    samples * (size_of::<[f64; 6]>() * 2 + size_of::<[f32; 6]>() * (BLOCKS as usize + 2)) + size_of::<f32>() * (BLOCKS as usize + 3)
}

/// The memory (bytes) a node takes in an [`Observer`] that keeps `frames` frames.
pub fn node_bytes(frames: usize) -> usize {
    (size_of::<[f64; 3]>() + 2 * size_of::<f64>()) * (frames + BLOCKS as usize + 2)
}

impl Observer {
    /// An observer of a run that starts as the floor has given an impulse over a span of time, in
    /// `blow` (span, impulse): a part that starts on it.
    pub fn new(elements: &Elements, bodies: Vec<Range<usize>>, window: f64, blow: (f64, f64)) -> Self {
        let samples = elements.element_count() * elements.samples_per_element();
        Self {
            window,
            plastic: elements.is_plastic(),
            peaks: vec![StressPeak::default(); bodies.len()],
            momentary: vec![0.0; bodies.len()],
            bodies,
            blocks: VecDeque::new(),
            open: vec![[0.0; 6]; samples],
            open_span: 0.0,
            open_impulse: 0.0,
            blow,
            pending: VecDeque::new(),
            frames: Vec::new(),
            peak_frame: None,
        }
    }

    /// Asks for a frame at this instant; its stress and force are the means over the window
    /// centred on it, known half a window later.
    pub fn request_frame(&mut self, at: Instant<'_>, elements: &Elements) {
        let kept = Kept::new(at, elements, self.plastic);
        if self.blocks.is_empty() && self.open_span == 0.0 {
            let (time, stress) = (kept.time, vec![0.0; elements.mass.len()]);
            self.frames.push(kept.frame(elements, time, stress, 0.0));
        } else {
            self.pending.push_back(kept);
        }
    }

    /// Takes in a time step that stood for `span` of time, with floor force `force`. Steps before
    /// the body carries any stress need not be taken in.
    pub fn observe(&mut self, at: Instant<'_>, span: f64, force: f64, elements: &Elements, last: bool) {
        if self.blocks.is_empty() && self.open_span == 0.0 {
            // At rest until now, for as long as any window looks back.
            let end = Kept { time: at.time - span, ..Kept::new(at, elements, self.plastic) };
            self.blocks.push_back(Block {
                span: 2.0 * self.window,
                impulse: 0.0,
                stress: vec![[0.0; 6]; self.open.len()],
                highest: vec![0.0; elements.element_count()],
                end,
            });
            (self.open_span, self.open_impulse) = self.blow;
        }
        elements.add_stress(span, &mut self.open);
        self.open_span += span;
        self.open_impulse += span * force;
        if self.open_span * BLOCKS >= self.window * (1.0 - 1e-9) || last {
            self.close(at, elements, last);
        }
    }

    fn close(&mut self, at: Instant<'_>, elements: &Elements, last: bool) {
        let yielded = elements.yielded();
        let mut block_highest = vec![0.0; elements.element_count()];
        if self.open_span > 0.0 {
            let mean: Vec<[f64; 6]> = self.open.iter().map(|s| s.map(|x| x / self.open_span)).collect();
            block_highest = elements.element_von_mises(&mean);
            // One no higher than the windowed peak is of no interest.
            for ((range, spike), peak) in self.bodies.iter().zip(&mut self.momentary).zip(&self.peaks) {
                if let Some((_, value)) = highest(elements, &mean, &block_highest, &yielded, range, spike.max(peak.von_mises)) {
                    *spike = value;
                }
            }
        }
        let mut stress = Vec::with_capacity(self.open.len());
        for s in &mut self.open {
            stress.push(s.map(|x| x as f32));
            *s = [0.0; 6];
        }
        let end = Kept::new(at, elements, self.plastic);
        self.blocks.push_back(Block { span: self.open_span, impulse: self.open_impulse, stress, highest: block_highest, end });
        (self.open_span, self.open_impulse) = (0.0, 0.0);

        // The newest blocks that make up the window, the oldest of them in part.
        let mut left = self.window;
        let mut shares = Vec::with_capacity(self.blocks.len());
        for b in self.blocks.iter().rev() {
            let share = if b.span > 0.0 { (left / b.span).min(1.0) } else { 0.0 };
            shares.push(share);
            left -= share * b.span;
            if left <= 1e-9 * self.window {
                break;
            }
        }
        while self.blocks.len() > shares.len() {
            self.blocks.pop_front();
        }
        shares.reverse();
        let (blocks, window) = (&self.blocks, self.window);
        let force = blocks.iter().zip(&shares).map(|(b, share)| share * b.impulse).sum::<f64>() / window;
        let centre = at.time - 0.5 * window;
        let frames = self.pending.front().is_some_and(|k| last || k.time <= centre);

        // A bound on the mean stress in every element, from the blocks'; only if it lets a peak rise
        // or a frame is due is the mean itself needed.
        let mut bounds = vec![0.0f32; elements.element_count()];
        for (b, share) in blocks.iter().zip(&shares) {
            let weight = (share * b.span / window * (1.0 + 1e-6)) as f32;
            for (to, h) in bounds.iter_mut().zip(&b.highest) {
                *to += weight * h;
            }
        }
        let may_rise = self.bodies.iter().zip(&self.peaks).any(|(r, peak)| r.clone().any(|i| elements.may_exceed(i, &bounds, peak.von_mises)));
        if !(frames || may_rise) {
            return;
        }
        let mut mean = vec![[0.0f64; 6]; self.open.len()];
        const PART: usize = 1024;
        fieldcraft_parallel::chunks_mut(&mut mean, PART, |p, part| {
            for (b, share) in blocks.iter().zip(&shares) {
                let weight = share / window;
                for (to, s) in part.iter_mut().zip(b.stress.get(p * PART..).unwrap_or_default()) {
                    for (to, s) in to.iter_mut().zip(s) {
                        *to += weight * f64::from(*s);
                    }
                }
            }
        });

        let before = self.peaks.iter().map(|p| p.von_mises).fold(0.0, f64::max);
        let mut risen = false;
        for (range, peak) in self.bodies.iter().zip(&mut self.peaks) {
            if let Some((node, value)) = highest(elements, &mean, &bounds, &yielded, range, peak.von_mises) {
                *peak = StressPeak { von_mises: value, node, spread: elements.stress_at(node, &mean, &yielded).1 / value, at: at.time };
                risen |= value > before;
            }
        }
        if !(risen || frames) {
            return;
        }
        let von_mises = von_mises(&elements.nodal_stress(&mean, &yielded));
        if risen {
            // The motion at the block's end nearest the middle of the window.
            let middle = self.blocks.iter().min_by(|a, b| (a.end.time - centre).abs().total_cmp(&(b.end.time - centre).abs()));
            self.peak_frame = middle.map(|b| b.end.clone()).map(|kept| {
                let time = kept.time.max(0.0);
                kept.frame(elements, time, von_mises.clone(), force)
            });
        }
        while self.pending.front().is_some_and(|k| last || k.time <= centre) {
            if let Some(kept) = self.pending.pop_front() {
                let time = kept.time;
                self.frames.push(kept.frame(elements, time, von_mises.clone(), force));
            }
        }
    }
}

fn von_mises(stress: &[[f64; 6]]) -> Vec<f64> {
    stress.iter().map(fieldcraft_fem::von_mises).collect()
}
