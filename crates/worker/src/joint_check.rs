//! How far FieldCraft's dual mortar ties are off at a joint, and the warning that says so.
//!
//! A dual tie passes a uniform traction on exactly but spreads a varying one wrongly over the main
//! side's nodes unless the meshes are nested ([`crate::consistent`]). The error is in the forces
//! the two sides exchange, which keep their sum and, on flat faces, their moment, so by
//! Saint-Venant's principle it dies out within an element or two of the joint. It can therefore
//! be measured on those elements alone: [`change`] takes the solved displacement and stress, finds
//! the forces the secondary side passes on, and solves for the correction that satisfies the
//! standard condition instead, with the rest of the model held where it is. This is the local
//! problem of residual error estimators (M. Ainsworth, J. T. Oden, *A posteriori error estimation
//! in finite element analysis*, Comput. Methods Appl. Mech. Eng. 142:1–88, 1997), for the tie's
//! part of the error only: the mesh's own is what the element-to-element stress jump shows.
//!
//! The correction is elastic. Where a joint yields, it overstates the change.

use std::collections::{BTreeMap, BTreeSet};

use fieldcraft_fem::{DofKind, von_mises};
use fieldcraft_mesh::tet::QualityMesh;
use fieldcraft_model::{Model, Step};
use fieldcraft_solver::cholesky::{Factor, UpperColumns};
use fieldcraft_solver::constraints::{Budget, Reduction, Row, Source, support_rows, symmetry_rows};
use fieldcraft_solver::contact::ContactResult;
use fieldcraft_solver::ordering::fill_reducing_order;
use fieldcraft_solver::sparse::NodeGraph;
use fieldcraft_solver::system::{self, Kernel, Mesh};
use fieldcraft_solver::{ElementStress, Error, Limits, Result, StaticResult};

use crate::assembly::build_mortar_faces;
use crate::consistent::{Joint, Left, Motion, Tied, factor_error, stiffness, stresses};

/// Layers of elements around the joint that the correction moves.
const LAYERS: usize = 2;
/// Relative energy-norm error of the correction.
const TOLERANCE: f64 = 1e-4;
/// Added to the stiffness's diagonal, relative to it, for a body that only contact or springs hold.
const HOLD: f64 = 1e-7;
/// A joint is reported when its von Mises stress is off by more than this part of the highest
/// one there. The aim is 5%; the measure reads up to a tenth low.
pub(crate) const WARN_REL: f64 = 0.045;
/// Stress below this part of the stiffness times the strain is rounding.
const ROUNDING: f64 = 1e-7;
/// Modes that stress the joints less than this part of the strongest one are left out.
const WEAK_MODE: f64 = 0.1;
/// A secondary side whose elements are at most this part of the main side's size is fine enough
/// that only a finer mesh on both sides helps.
const FINER: f64 = 0.6;

const MAIN_AT_SUPPORT: &str =
    "If a support touches only one side of the joint, make that side the main one; otherwise refine the mesh of both sides there";

/// The forces on the nodes besides the elements' own.
pub(crate) enum Forces<'a> {
    /// The step's loads, each times the factor given for its name.
    Loads(&'a (dyn Fn(&str) -> f64 + Sync)),
    /// The inertia of a natural mode with this eigenvalue (rad²/s²).
    Inertia(f64),
}

/// A solved step.
pub(crate) struct Solved<'a> {
    pub model: &'a Model,
    pub step: &'a str,
    pub qmesh: &'a QualityMesh,
    pub contacts: &'a [ContactResult],
    /// Whether the stress acts on the displaced shape (a study with large displacements).
    pub displaced: bool,
}

/// One response of the step, in the order of the solver's nodes and elements.
pub(crate) struct Part<'a> {
    pub displacement: &'a [[f64; 3]],
    pub elements: &'a [ElementStress],
    pub stress: &'a [[f64; 6]],
    pub forces: Forces<'a>,
}

impl<'a> Solved<'a> {
    pub(crate) fn step(model: &'a Model, step: &'a str, qmesh: &'a QualityMesh, res: &'a StaticResult) -> Solved<'a> {
        Solved { model, step, qmesh, contacts: &res.contacts, displaced: false }
    }
}

impl<'a> Part<'a> {
    pub(crate) fn of(res: &'a StaticResult, factors: &'a (dyn Fn(&str) -> f64 + Sync)) -> Part<'a> {
        Part { displacement: &res.displacement, elements: &res.elements, stress: &res.stress, forces: Forces::Loads(factors) }
    }
}

/// The ties of a model held by FieldCraft's dual condition.
pub(crate) struct DualTies<'a> {
    /// By FieldCraft name, why.
    pub ties: &'a Left,
    /// Every tie's FieldCraft name and the user's.
    pub names: &'a [(String, String)],
    /// By secondary node label of any tie: the main nodes it follows and their weights.
    pub weights: &'a BTreeMap<u32, Vec<(u32, f64)>>,
}

/// The stress at a joint's nodes in one response.
#[derive(Debug, Clone, Default)]
pub(crate) struct Change {
    /// By node of the joint, in one order for every response: as solved, and as the standard
    /// condition would make it. Empty where the joint carries no stress but rounding.
    pub nodes: Vec<[[f64; 6]; 2]>,
    /// Whether a support holds nodes of the secondary side.
    pub supported: bool,
}

/// The von Mises stress of two stresses together: the square of one with itself.
fn von_mises_product(a: &[f64; 6], b: &[f64; 6]) -> f64 {
    let normal = (a[0] - a[1]) * (b[0] - b[1]) + (a[1] - a[2]) * (b[1] - b[2]) + (a[2] - a[0]) * (b[2] - b[0]);
    0.5 * normal + 3.0 * (a[3] * b[3] + a[4] * b[4] + a[5] * b[5])
}

/// The RMS von Mises stress of a random response from its modes' RMS stresses, each with the mode's
/// row in their correlation `together` ([`Shaking::together`]; D. J. Segalman et al., *An efficient
/// method for calculating RMS von Mises stress in a random vibration environment*, J. Sound Vib.
/// 230:393–410, 2000). One stress gives its own von Mises stress.
pub(crate) fn rms_von_mises(stresses: &[(usize, [f64; 6])], together: &[Vec<f64>]) -> f64 {
    let correlation = |i: usize, j: usize| if i == j { 1.0 } else { together.get(i).and_then(|row| row.get(j)).copied().unwrap_or(0.0) };
    let row = |(i, a): &(usize, [f64; 6])| stresses.iter().map(|(j, b)| correlation(*i, *j) * von_mises_product(a, b)).sum::<f64>();
    stresses.iter().map(row).sum::<f64>().max(0.0).sqrt()
}

/// The largest change of the von Mises stress at a joint, over the largest stress there. Several
/// `responses` are the modes of a random response, combined as [`rms_von_mises`] does.
pub(crate) fn share(responses: &[Change], together: &[Vec<f64>]) -> f64 {
    let nodes = responses.iter().map(|r| r.nodes.len()).max().unwrap_or(0);
    let (mut change, mut largest) = (0.0_f64, 0.0_f64);
    for n in 0..nodes {
        let of = |k: usize| responses.iter().enumerate().filter_map(|(i, r)| Some((i, r.nodes.get(n)?[k]))).collect::<Vec<_>>();
        let at = |k: usize| rms_von_mises(&of(k), together);
        let (now, then) = (at(0), at(1));
        (change, largest) = (change.max((then - now).abs()), largest.max(now));
    }
    change / largest
}

/// The random motion of the base a response is to.
pub(crate) struct Shaking<'a> {
    /// The base acceleration's one-sided density by frequency in Hz, in any unit.
    pub table: &'a [[f64; 2]],
    /// Whether the density runs straight between the table's points on logarithmic scales.
    pub log_log: bool,
    /// The modes' damping ratio.
    pub damping: f64,
}

/// Points and weights of Gauss's rule with four points on −1 to 1.
const GAUSS: [[f64; 2]; 4] = [
    [-0.861_136_311_594_052_6, 0.347_854_845_137_453_85],
    [-0.339_981_043_584_856_26, 0.652_145_154_862_546_2],
    [0.339_981_043_584_856_26, 0.652_145_154_862_546_2],
    [0.861_136_311_594_052_6, 0.347_854_845_137_453_85],
];
/// The widest interval of the integral over the frequency, as a ratio.
const WIDEST: f64 = 1.25;

impl Shaking<'_> {
    fn density(&self, f: f64) -> f64 {
        let i = self.table.partition_point(|p| p[0] <= f);
        let (Some(&[f0, s0]), Some(&[f1, s1])) = (i.checked_sub(1).and_then(|i| self.table.get(i)), self.table.get(i)) else { return 0.0 };
        if self.log_log && f0 > 0.0 && s0 > 0.0 && s1 > 0.0 {
            s0 * (s1 / s0).powf((f / f0).ln() / (f1 / f0).ln())
        } else {
            s0 + (s1 - s0) * (f - f0) / (f1 - f0)
        }
    }

    /// The frequencies between which the modes' response is smooth.
    fn grid(&self, modes: &[f64]) -> Vec<f64> {
        let (Some(&[from, _]), Some(&[to, _])) = (self.table.first(), self.table.last()) else { return Vec::new() };
        let mut at: Vec<f64> = self.table.iter().map(|p| p[0]).collect();
        for f in modes {
            at.push(*f);
            // Outwards from the resonance, in steps that double from half of its half-width.
            let mut off = 0.5 * self.damping;
            while off < 1.0 {
                at.extend([f * (1.0 - off), f * (1.0 + off)]);
                off *= 2.0;
            }
        }
        at.retain(|f| (from..=to).contains(f));
        at.sort_by(f64::total_cmp);
        at.dedup();
        let mut out: Vec<f64> = at.first().copied().into_iter().collect();
        for w in at.windows(2) {
            let mut f = w[0];
            while f > 0.0 && f * WIDEST < w[1] {
                f *= WIDEST;
                out.push(f);
            }
            out.push(w[1]);
        }
        out
    }

    /// By pair of the modes with these frequencies in Hz: the mean product of their motions over
    /// their RMS values, for amplitudes with the sign of the mode's participation. 1 is modes that
    /// move in step, as do all of those above the shaking; 0 is modes that move independently.
    pub(crate) fn together(&self, modes: &[f64]) -> Result<Vec<Vec<f64>>> {
        let mut sums = vec![vec![0.0; modes.len()]; modes.len()];
        for w in self.grid(modes).windows(2) {
            fieldcraft_model::progress::check()?;
            for [x, weight] in GAUSS {
                let f = 0.5 * (w[0] + w[1] + x * (w[1] - w[0]));
                let weight = weight * (w[1] - w[0]) * self.density(f);
                // The mode's motion for a unit acceleration, less a factor: its real and imaginary parts.
                let motion = |own: &f64| {
                    let r = f / own;
                    let (re, im) = (1.0 - r * r, 2.0 * self.damping * r);
                    let size = re * re + im * im;
                    [re / size, im / size]
                };
                let motions: Vec<[f64; 2]> = modes.iter().map(motion).collect();
                for (row, a) in sums.iter_mut().zip(&motions) {
                    row.iter_mut().zip(&motions).for_each(|(sum, b)| *sum += weight * (a[0] * b[0] + a[1] * b[1]));
                }
            }
        }
        let own: Vec<f64> = sums.iter().enumerate().map(|(i, row)| row.get(i).copied().unwrap_or(0.0)).collect();
        for (row, a) in sums.iter_mut().zip(&own) {
            row.iter_mut().zip(&own).for_each(|(sum, b)| *sum = if a * b > 0.0 { *sum / (a * b).sqrt() } else { 0.0 });
        }
        Ok(sums)
    }
}

fn internal(what: &str) -> Error {
    Error::Internal(what.into())
}

impl DualTies<'_> {
    fn name<'a>(&'a self, tie: &'a str) -> &'a str {
        self.names.iter().find(|(fc, _)| fc == tie).map_or(tie, |(_, user)| user)
    }

    /// The warning about `tie` when its stress may be off by more than [`WARN_REL`], or when that
    /// cannot be told. Several `parts` are the modes of a random response, and `together` their
    /// correlation, as in [`share`].
    fn warning(
        &self,
        tie: &str,
        why: &str,
        solved: &Solved<'_>,
        parts: &[&Part<'_>],
        together: &[Vec<f64>],
        limits: &Limits,
    ) -> Result<Option<String>> {
        let name = self.name(tie);
        let because = format!("The most accurate stress transfer was not used because {why}.");
        let changes = match changes(solved, parts, tie, self.weights, limits) {
            Ok(changes) => changes,
            Err(e @ Error::Model(fieldcraft_model::Error::Cancelled)) => return Err(e),
            Err(_) => None,
        };
        let Some(changes) = changes else {
            return Ok(Some(format!(
                "Bonded joint '{name}': the accuracy of the stresses there could not be checked, so neither they nor a safety factor or fatigue life they set should be relied on alone. {because} Give both sides matching meshes, or compare the result with a finer mesh"
            )));
        };
        let relative = share(&changes, together);
        if relative.is_nan() || relative <= WARN_REL {
            return Ok(None);
        }
        let advice = if changes.iter().any(|c| c.supported) { MAIN_AT_SUPPORT } else { advice(solved, tie) };
        Ok(Some(format!(
            "Bonded joint '{name}': the meshes of its two sides do not match, so the stresses there, and a safety factor or fatigue life they set, may be off by about {:.0}% of the joint's highest stress. {because} {advice}",
            100.0 * relative
        )))
    }
}

/// A warning for every joint of `dual` whose stress may be off by more than [`WARN_REL`], or for
/// which that cannot be told.
pub(crate) fn warnings(dual: &DualTies<'_>, solved: &Solved<'_>, part: &Part<'_>, limits: &Limits) -> Result<Vec<String>> {
    dual.ties.iter().filter_map(|(tie, why)| dual.warning(tie, why, solved, &[part], &[], limits).transpose()).collect()
}

/// A warning for every joint of `dual` whose stress a study leaves unchecked, for the reason given.
pub(crate) fn unchecked(dual: &DualTies<'_>, reason: &str) -> Vec<String> {
    let warning =
        |tie| format!("Bonded joint '{}': the accuracy of the stresses there was not checked because {reason}. Do not rely on them", dual.name(tie));
    dual.ties.keys().map(|tie| warning(tie)).collect()
}

/// A natural mode's part of a random response: its RMS amplitude, with the sign of its
/// participation in the shaking, its eigenvalue and its shape.
pub(crate) struct ModePart<'a> {
    pub amplitude: f64,
    pub eigenvalue: f64,
    pub shape: &'a [[f64; 3]],
}

/// [`warnings`] for a random response, each joint's from the modes that stress it most.
pub(crate) fn mode_warnings(
    dual: &DualTies<'_>,
    model: &Model,
    step: &str,
    qmesh: &QualityMesh,
    modes: &[ModePart<'_>],
    shaking: &Shaking<'_>,
    limits: &Limits,
) -> Result<Vec<String>> {
    if dual.ties.is_empty() {
        return Ok(Vec::new());
    }
    let resolved = model.resolve()?;
    let mesh = Mesh::new(model, &resolved, limits.max_dofs)?;
    let nodes = |tie: &String| -> BTreeSet<usize> {
        let sets = model.ties().get(tie).into_iter().flat_map(|t| [&t.main, &t.secondary]).filter_map(|s| model.sets().get(s));
        sets.flat_map(|s| &s.faces).filter_map(|f| model.face_nodes(*f)).flatten().filter_map(|l| mesh.node(l)).collect()
    };
    let joints: Vec<BTreeSet<usize>> = dual.ties.keys().map(nodes).collect();
    // The check needs the stress in the elements around the joints only.
    let (_, inside) = around(&mesh, &joints.iter().flatten().copied().collect());
    let needed: BTreeSet<u32> = mesh.elements.iter().zip(inside).filter(|(_, inside)| *inside).map(|(e, _)| e.label).collect();
    // By mode: the largest stress at each joint, and the response.
    let mut solved: Vec<(Vec<f64>, _)> = Vec::with_capacity(modes.len());
    let mut most = vec![0.0_f64; joints.len()];
    let counts = |here: &f64, most: &f64| *here > 0.0 && *here >= WEAK_MODE * most;
    for mode in modes {
        let displacement: Vec<[f64; 3]> = mode.shape.iter().map(|u| u.map(|x| mode.amplitude * x)).collect();
        let (mut elements, stress) = stresses(&mesh, &displacement)?;
        elements.retain(|e| needed.contains(&e.label));
        elements.shrink_to_fit();
        let largest = |at: &BTreeSet<usize>| at.iter().filter_map(|&n| stress.get(n)).map(von_mises).fold(0.0, f64::max);
        let here: Vec<f64> = joints.iter().map(largest).collect();
        most.iter_mut().zip(&here).for_each(|(most, here)| *most = most.max(*here));
        solved.push((here, (mode.eigenvalue, displacement, elements, stress)));
        // Those too weak to count at any joint go at once.
        solved.retain(|(here, _)| here.iter().zip(&most).any(|(here, most)| counts(here, most)));
    }
    let parts: Vec<Part<'_>> = solved
        .iter()
        .map(|(_, (eigenvalue, displacement, elements, stress))| Part { displacement, elements, stress, forces: Forces::Inertia(*eigenvalue) })
        .collect();
    let hertz: Vec<f64> = solved.iter().map(|(_, (eigenvalue, ..))| eigenvalue.max(0.0).sqrt() / std::f64::consts::TAU).collect();
    let together = shaking.together(&hertz)?;
    let step = Solved { model, step, qmesh, contacts: &[], displaced: false };
    let mut out = Vec::new();
    for (joint, ((tie, why), most)) in dual.ties.iter().zip(&most).enumerate() {
        let own: Vec<bool> = solved.iter().map(|(here, _)| here.get(joint).is_some_and(|here| counts(here, most))).collect();
        let parts: Vec<&Part<'_>> = parts.iter().zip(&own).filter(|(_, own)| **own).map(|(part, _)| part).collect();
        let kept = |row: &Vec<f64>| row.iter().zip(&own).filter(|(_, own)| **own).map(|(x, _)| *x).collect::<Vec<f64>>();
        let together: Vec<Vec<f64>> = together.iter().zip(&own).filter(|(_, own)| **own).map(|(row, _)| kept(row)).collect();
        out.extend(dual.warning(tie, why, &step, &parts, &together, limits)?);
    }
    Ok(out)
}

/// What makes the joint more accurate: a dual tie is the closer to nested the finer its secondary side.
fn advice(solved: &Solved<'_>, tie: &str) -> &'static str {
    let size = |set: &str| {
        let faces = solved.model.sets().get(set).map(|s| build_mortar_faces(solved.qmesh, &s.faces, None)).unwrap_or_default();
        faces.iter().map(|f| f.max_edge).sum::<f64>() / faces.len() as f64
    };
    let finer = solved.model.ties().get(tie).is_some_and(|t| size(&t.secondary) <= FINER * size(&t.main));
    if finer { "Refine the mesh of both sides at the joint" } else { "Give its secondary side elements about half the size of the main side's" }
}

/// By node and by element: whether [`LAYERS`] of elements around the nodes `joint` hold it.
fn around(mesh: &Mesh, joint: &BTreeSet<usize>) -> (Vec<bool>, Vec<bool>) {
    let mut near: Vec<bool> = (0..mesh.labels.len()).map(|n| joint.contains(&n)).collect();
    let mut inside = vec![false; mesh.elements.len()];
    for _ in 0..LAYERS {
        for (inside, e) in inside.iter_mut().zip(&mesh.elements) {
            *inside = e.nodes.iter().any(|&n| is(&near, n));
        }
        for (_, e) in inside.iter().zip(&mesh.elements).filter(|(inside, _)| **inside) {
            for &n in &e.nodes {
                if let Some(x) = near.get_mut(n) {
                    *x = true;
                }
            }
        }
    }
    (near, inside)
}

const KINDS: [DofKind; 3] = [DofKind::Ux, DofKind::Uy, DofKind::Uz];

fn is(set: &[bool], n: usize) -> bool {
    set.get(n).copied().unwrap_or(false)
}

fn dof(mesh: &Mesh, label: u32, kind: DofKind) -> Result<usize> {
    mesh.node(label).ok_or_else(|| internal("a tied node the mesh does not have")).and_then(|n| mesh.dof(n, kind))
}

/// What the standard condition would change at the nodes of `tie`'s joint in each of `parts`;
/// `None` where it cannot be told.
pub(crate) fn changes(
    solved: &Solved<'_>,
    parts: &[&Part<'_>],
    tie: &str,
    weights: &BTreeMap<u32, Vec<(u32, f64)>>,
    limits: &Limits,
) -> Result<Option<Vec<Change>>> {
    let model = solved.model;
    let definition = model.ties().get(tie).ok_or_else(|| internal("a tie the model does not have"))?;
    let faces = |set: &str| model.sets().get(set).map(|s| s.faces.as_slice()).unwrap_or_default();
    let resolved = model.resolve()?;
    let step = model.select_step(Some(solved.step), |_| true, "solved")?;
    let mut mesh = Mesh::new(model, &resolved, limits.max_dofs)?;
    // The condition is one of the bodies' points, which do not change as they move.
    let (main, secondary) = (faces(&definition.main), faces(&definition.secondary));
    let Some(joint) = Joint::best(solved.qmesh, main, secondary, definition.position_tolerance) else {
        return Ok(None);
    };
    let mut ignored = Vec::new();
    let every = vec![true; mesh.dofs()];
    let mut applied = Vec::with_capacity(parts.len());
    for part in parts {
        let mut free = vec![0.0; mesh.dofs()];
        if let Forces::Loads(factor) = part.forces {
            for name in &step.loads {
                let one = Step { loads: BTreeSet::from([name.clone()]), ..step.clone() };
                let factor = factor(name);
                free.iter_mut().zip(system::loads(model, &resolved, &mesh, &one, &every)?).for_each(|(x, f)| *x += factor * f);
            }
        }
        applied.push(free);
    }
    let mut held: Vec<bool> = system::prescribed(model, &resolved, &mesh, step, true, &every, &mut ignored)?.iter().map(Option::is_some).collect();
    let mut rows = symmetry_rows(model, &resolved, &mesh, step, |_| true)?;
    rows.extend(support_rows(model, &resolved, &mesh, step, true, &mut ignored)?);
    for (d, _) in rows.iter().flat_map(|r| &r.terms) {
        if let Some(x) = held.get_mut(*d) {
            *x = true;
        }
    }

    // The forces the joint exchanges are read off its secondary nodes. Those a support holds do
    // not tell the tie's force from the support's: then the main nodes must. Where another tie or
    // a contact acts on the same nodes, theirs are not told apart either.
    let mut supported = false;
    for label in &joint.secondary {
        for kind in KINDS {
            supported |= is(&held, dof(&mesh, *label, kind)?);
        }
    }
    let ties = model.ties().iter().filter(|(name, _)| *name != tie).flat_map(|(_, t)| [t.main.as_str(), t.secondary.as_str()]);
    let touching = solved.contacts.iter().filter(|c| c.closed() > 0).filter_map(|c| model.contacts().get(&c.name)).flat_map(|c| c.surfaces.sets());
    let mut others = ties.chain(touching).flat_map(faces).filter_map(|f| model.face_nodes(*f)).flatten();
    if others.any(|n| joint.secondary.binary_search(&n).is_ok() || (supported && joint.main.binary_search(&n).is_ok())) {
        return Ok(None);
    }

    // The elements near the joint; nodes they share with others keep their place.
    let on_joint: BTreeSet<usize> = joint.main.iter().chain(&joint.secondary).filter_map(|l| mesh.node(*l)).collect();
    let (mut moves, inside) = around(&mesh, &on_joint);
    for (_, e) in inside.iter().zip(&mesh.elements).filter(|(inside, _)| !**inside) {
        for &n in &e.nodes {
            if let Some(x) = moves.get_mut(n) {
                *x = false;
            }
        }
    }
    let mut keep = inside.iter();
    mesh.elements.retain(|_| keep.next().copied().unwrap_or(false));
    let displacement = parts.first().map_or(&[][..], |part| part.displacement);
    if solved.displaced {
        for e in &mut mesh.elements {
            for (p, n) in e.xyz.iter_mut().zip(&e.nodes) {
                p.iter_mut().zip(displacement.get(*n).copied().unwrap_or_default()).for_each(|(x, u)| *x += u);
            }
        }
    }
    let mut still = vec![true; mesh.dofs()];
    for n in 0..mesh.labels.len() {
        for kind in KINDS {
            let d = mesh.dof(n, kind)?;
            if let Some(still) = still.get_mut(d) {
                *still = !is(&moves, n) || is(&held, d);
            }
        }
    }

    // The dual rows, as the preconditioner's and for other ties near the joint.
    let mut rows = Vec::new();
    for (label, terms) in weights {
        for kind in KINDS {
            let pivot = dof(&mesh, *label, kind)?;
            if is(&still, pivot) {
                continue;
            }
            let mut row = vec![(pivot, 1.0)];
            for (main, w) in terms {
                row.push((dof(&mesh, *main, kind)?, -w));
            }
            rows.push(Row { terms: row, pivot, value: 0.0, coupling: tie, source: Source::Tie });
        }
    }
    let graph = NodeGraph::new(mesh.block_count(), mesh.blocks());
    let order = fill_reducing_order(&mesh.xyz, &graph.adjacency);
    let budget = Budget { max_bytes: limits.max_factor_entries.saturating_mul(8), pattern_entries: graph.entries(&mesh.layout), matrices: 1 };
    let fixed: Vec<Option<f64>> = still.iter().map(|s| s.then_some(0.0)).collect();
    let reduction = Reduction::new(&mesh.layout, mesh.extra_dofs(), &order, &rows, |_| Ok(fixed), budget)?;
    if reduction.neq() == 0 {
        return Ok(None);
    }
    let mut k = stiffness(&mesh, &graph)?;
    for r in 0..k.n {
        let (from, to) = (k.ptr.get(r).copied().unwrap_or(0), k.ptr.get(r + 1).copied().unwrap_or(0));
        for (c, v) in k.idx.iter().zip(&mut k.val).skip(from).take(to - from) {
            if *c == r {
                *v *= 1.0 + HOLD;
            }
        }
    }
    let [reduced] = reduction.reduce([&k])?;
    let factor = Factor::new(&UpperColumns::from_symmetric(&reduced), limits.max_factor_entries).map_err(|e| factor_error(&e))?;
    let Ok(tied) = Tied::new(&joint, &mesh, &still, limits)? else { return Ok(None) };
    let motion = Motion { reduction: &reduction, stiffness: &k, joints: vec![tied] };
    let local = Local { mesh: &mesh, joint: &joint, weights, still: &still, supported, motion: &motion, factor: &factor };
    parts.iter().zip(applied).map(|(part, applied)| local.change(part, applied)).collect()
}

/// The elements around a joint, held at their outside, and the joint's two conditions on them.
struct Local<'a> {
    mesh: &'a Mesh,
    joint: &'a Joint,
    /// Of the dual condition, as in [`DualTies`].
    weights: &'a BTreeMap<u32, Vec<(u32, f64)>>,
    /// By degree of freedom: held, by a support or as the outside.
    still: &'a [bool],
    supported: bool,
    /// Under the standard condition, and the stiffness's factor under the dual one.
    motion: &'a Motion<'a>,
    factor: &'a Factor,
}

impl Local<'_> {
    /// What the standard condition would change in one response with the nodal loads `free`.
    fn change(&self, part: &Part<'_>, mut free: Vec<f64>) -> Result<Option<Change>> {
        let Local { mesh, joint, weights, still, supported, motion, factor } = *self;
        // The forces the joint's secondary nodes pass on: the loads less what the stress takes.
        let (mut energy, mut rounding) = (0.0, 0.0_f64);
        for e in &mesh.elements {
            let Kernel::Solid(solid) = e.kernel()? else { return Err(internal("a bonded element that is not solid")) };
            let stress = part.elements.binary_search_by_key(&e.label, |s| s.label).ok().and_then(|i| part.elements.get(i));
            let stress = stress.ok_or_else(|| internal("an element without stress"))?;
            let work: f64 = stress.points.iter().map(|p| p.stress.iter().zip(p.strain).map(|(s, e)| s * e).sum::<f64>()).sum();
            energy += work.abs() / stress.points.len() as f64 * solid.volume().map_err(|err| Error::element(e.label, err))?;
            let strain = stress.points.iter().flat_map(|p| p.strain).fold(0.0_f64, |m, x| m.max(x.abs()));
            rounding = rounding.max(ROUNDING * e.d[0][0] * strain);
            let mut forces = solid.initial_stress_load(&e.d, &stress.nodal).map_err(|err| Error::element(e.label, err))?;
            if let (Forces::Inertia(eigenvalue), Some(density)) = (&part.forces, e.density) {
                let mass = solid.mass(density).map_err(|err| Error::element(e.label, err))?;
                for (i, f) in forces.iter_mut().enumerate() {
                    for (j, n) in e.nodes.iter().enumerate() {
                        let u = part.displacement.get(*n).copied().unwrap_or_default();
                        f.iter_mut().zip(u).for_each(|(f, u)| *f += eigenvalue * mass.get(i, j) * u);
                    }
                }
            }
            for (&n, f) in e.nodes.iter().zip(forces) {
                for (kind, f) in KINDS.into_iter().zip(f) {
                    if let Some(x) = mesh.dof(n, kind).ok().and_then(|d| free.get_mut(d)) {
                        *x += f;
                    }
                }
            }
        }
        let mut out_of_balance = vec![0.0; mesh.dofs()];
        for label in &joint.secondary {
            for kind in KINDS {
                let own = dof(mesh, *label, kind)?;
                let force = free.get(own).copied().unwrap_or(0.0);
                if is(still, own) {
                    continue;
                }
                if let Some(x) = out_of_balance.get_mut(own) {
                    *x += force;
                }
                for (main, w) in weights.get(label).into_iter().flatten().filter(|_| !supported) {
                    if let Some(x) = out_of_balance.get_mut(dof(mesh, *main, kind)?) {
                        *x -= w * force;
                    }
                }
            }
        }

        for label in joint.main.iter().filter(|_| supported) {
            for kind in KINDS {
                let own = dof(mesh, *label, kind)?;
                if let Some(x) = out_of_balance.get_mut(own).filter(|_| !is(still, own)) {
                    *x = free.get(own).copied().unwrap_or(0.0);
                }
            }
        }

        let mut u = vec![0.0; mesh.dofs()];
        for (n, x) in part.displacement.iter().enumerate() {
            for (kind, x) in KINDS.into_iter().zip(x) {
                u.iter_mut().skip(mesh.dof(n, kind)?).take(1).for_each(|u| *u = *x);
            }
        }
        // The secondary nodes' own step to where the standard condition has them, and what follows.
        let step_to: Vec<f64> = motion.follow(u.clone())?.iter().zip(&u).map(|(to, from)| to - from).collect();
        let change = motion.solve(&out_of_balance, &step_to, factor, TOLERANCE, energy)?;
        let per_node = |n: usize| KINDS.map(|kind| mesh.dof(n, kind).ok().and_then(|d| change.get(d)).copied().unwrap_or(0.0));
        let (_, change) = stresses(mesh, &(0..mesh.labels.len()).map(per_node).collect::<Vec<_>>())?;
        let mut nodes = Vec::with_capacity(joint.main.len() + joint.secondary.len());
        for n in joint.main.iter().chain(&joint.secondary).filter_map(|l| mesh.node(*l)) {
            let (Some(s), Some(ds)) = (part.stress.get(n), change.get(n)) else { continue };
            nodes.push([*s, std::array::from_fn(|i| s[i] + ds[i])]);
        }
        if nodes.iter().all(|[now, _]| von_mises(now) <= rounding) {
            return Ok(Some(Change::default()));
        }
        Ok(nodes.iter().flatten().flatten().all(|s| s.is_finite()).then_some(Change { nodes, supported }))
    }
}

#[cfg(test)]
mod tests {
    use super::{Change, Shaking, share};

    /// A response with these stresses along x at the joint's nodes, now and changed.
    fn pulled(nodes: &[[f64; 2]]) -> Change {
        Change { nodes: nodes.iter().map(|n| n.map(|s| [s, 0.0, 0.0, 0.0, 0.0, 0.0])).collect(), supported: false }
    }

    #[test]
    fn a_share_of_independent_responses_is_judged_node_by_node() {
        // One response: the largest change over the largest stress, wherever each is.
        assert!((share(&[pulled(&[[10.0, 10.0], [4.0, 5.0]])], &[]) - 0.1).abs() < 1e-12);
        // Two modes that peak at different nodes: the stress there is each mode's own, not the
        // root of the sum of both peaks' squares, which would read 1/√2 of this.
        let bending = pulled(&[[10.0, 10.6], [0.0, 0.0]]);
        let twisting = pulled(&[[0.0, 0.0], [10.0, 10.0]]);
        assert!((share(&[bending.clone(), twisting], &[]) - 0.06).abs() < 1e-12);
        // A response without stress at the joint adds nothing.
        assert!((share(&[bending, Change::default()], &[]) - 0.06).abs() < 1e-12);
    }

    /// Two modes in step whose stresses nearly cancel leave a small stress that a change of
    /// either is a large part of; taken as independent they would read 0.025 and no warning.
    #[test]
    fn a_share_of_modes_in_step_adds_their_stresses_with_their_signs() {
        let modes = [pulled(&[[10.0, 10.4]]), pulled(&[[-8.0, -8.0]])];
        let in_step = vec![vec![1.0; 2]; 2];
        assert!((share(&modes, &in_step) - 0.2).abs() < 1e-12);
        assert!(share(&modes, &[]) < super::WARN_REL);
        // The same stress component by component: a pull along x and a shear never cancel.
        let shear = Change { nodes: vec![[[0.0, 0.0, 0.0, 8.0, 0.0, 0.0]; 2]], supported: false };
        let both = [modes[0].clone(), shear];
        assert!((share(&both, &in_step) - share(&both, &[])).abs() < 1e-12);
    }

    /// Against A. Der Kiureghian's correlation of two modes with one damping ratio under white
    /// noise (*A response spectrum method for random vibration analysis of MDF systems*,
    /// Earthquake Eng. Struct. Dyn. 9:419–435, 1981), and modes above the shaking move in step.
    #[test]
    fn modes_move_together_as_random_vibration_theory_has_it() {
        let z = 0.02;
        let white = Shaking { table: &[[0.0, 1.0], [1.0e6, 1.0]], log_log: false, damping: z };
        for r in [1.0_f64, 0.99, 0.96, 0.9, 0.7] {
            let told = white.together(&[r * 1000.0, 1000.0]).unwrap();
            let exact = 8.0 * z * z * (1.0 + r) * r.powf(1.5) / ((1.0 - r * r).powi(2) + 4.0 * z * z * r * (1.0 + r) * (1.0 + r));
            assert!((told[0][1] - exact).abs() < 1e-3, "{r}: {} against {exact}", told[0][1]);
            assert!((told[0][0] - 1.0).abs() < 1e-12 && (told[1][0] - told[0][1]).abs() < 1e-12);
        }
        let low = Shaking { table: &[[20.0, 1.0], [100.0, 2.0]], log_log: true, damping: z };
        let told = low.together(&[2000.0, 9000.0]).unwrap();
        assert!(told[0][1] > 0.9999, "{}", told[0][1]);
    }
}
