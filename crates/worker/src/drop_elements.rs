//! The explicit elements of a drop test: their internal forces and stable time increment, and the
//! nodal stresses recovered from them.
//!
//! **Quadratic tetrahedron** (Tet10, `quadratic: true`). Displacement-based, with the four-point
//! rule of degree 2 and a positive lumped mass ([`CORNER_MASS`]). The rate form of the material law
//! is integrated on the midpoint configuration (T. J. R. Hughes, J. Winget, Int. J. Numer. Methods
//! Eng. 15 (1980) 1862–1867): with the gradients `∂N/∂X` of the undeformed element and `F` at the
//! half step, `ΔL = (∂Δu/∂X) F⁻¹`; its symmetric part strains the material point and its skew part
//! turns the stress. The nodal forces are `∫ P ∂N/∂X dV₀` with `P = J σ F⁻ᵀ`. The element holds a
//! stress that varies linearly through a wall, so one layer of it carries bending, where
//! constant-strain tetrahedra need many.
//!
//! **Linear tetrahedron** (Tet4, `quadratic: false`): FieldCraft's average-nodal-pressure element
//! ([`fieldcraft_explicit`]). It costs less per element, but its strain is constant.
//!
//! The stable increment is `2/ω` for the highest frequency `ω` of any element on its own, which
//! bounds the mesh's (Belytschko, Liu, Moran, Elkhodary, *Nonlinear Finite Elements for Continua
//! and Structures*, 2nd ed., 2014, §6.3), less what the bulk viscosity and the element's
//! deformation take off it.

use std::ops::Range;

use fieldcraft_explicit::elements::{Motion, State, Workspace, bulk_pressure, critical_increment, internal_forces};
use fieldcraft_explicit::system::{NODE_DOFS, System};
use fieldcraft_fem::basis::Basis;
use fieldcraft_fem::dense::inverse3;
use fieldcraft_fem::plasticity::{J2, PointState};
use fieldcraft_fem::quadrature::Rule;
use fieldcraft_fem::rotation::{self, IDENTITY, Mat3};
use fieldcraft_mesh::tet::QualityMesh;
use fieldcraft_model::{ElementKind, Material};

use crate::errors::WorkerError;

/// Nodes and integration points of the quadratic tetrahedron.
const N: usize = 10;
const G: usize = 4;
/// Share of a quadratic tetrahedron's mass lumped at each corner; each mid-edge node has a sixth
/// of the rest. Row sums would make the corners negative (−1/20). Of the positive choices this one
/// gives the longest stable increment (measured on random tetrahedra: 0.41 of a linear
/// tetrahedron's of the same size, against 0.40 for the 1/36 of a scaled consistent diagonal).
const CORNER_MASS: f64 = 0.05;
/// Elements and nodes handled as one parallel task.
const BLOCK: usize = 256;
/// Power iterations for an element's highest frequency, and the margin on their result (they
/// converge from below).
const POWER_ITERATIONS: usize = 60;
const POWER_MARGIN: f64 = 1.02;

/// Extrapolation from the four integration points to the corners: the linear function through the
/// point values, at corner `i`, is `EXTRAPOLATE[0]` times the value of the point beside it plus
/// `EXTRAPOLATE[1]` times each of the others. With `a = (5 + 3√5)/20`, `b = (5 − √5)/20` the
/// barycentric coordinates of the points, `(1 − b)/(a − b)` and `−b/(a − b)`.
const EXTRAPOLATE: [f64; 2] = [1.927_050_983_124_842_3, -0.309_016_994_374_947_45];

/// The nodal forces of one evaluation, per degree of freedom.
#[derive(Debug, Clone, Default)]
pub struct Forces {
    /// Of the material's stress.
    pub stress: Vec<f64>,
    /// Of the bulk viscosity.
    pub viscous: Vec<f64>,
}

impl Forces {
    pub fn zeros(dofs: usize) -> Self {
        Self { stress: vec![0.0; dofs], viscous: vec![0.0; dofs] }
    }
}

/// One quadratic tetrahedron: its geometry at rest and its state.
#[derive(Debug, Clone)]
struct Quadratic {
    nodes: [u32; N],
    /// `∂N/∂X` at each integration point.
    gradient: [[[f64; 3]; N]; G],
    /// Undeformed volume of each integration point.
    volume: [f64; G],
    material: u32,
    /// The square of its highest frequency at rest.
    omega2: f64,
    points: [PointState; G],
    /// Nodal forces of the latest evaluation: stress, then bulk viscosity.
    stress_force: [[f64; 3]; N],
    viscous_force: [[f64; 3]; N],
    increment: f64,
    inverted: bool,
}

#[derive(Debug, Clone)]
struct ElementMaterial {
    j2: J2,
    density: f64,
    wave_speed: f64,
}

/// Which elements touch each node, and at which of their nodes.
#[derive(Debug, Clone, Default)]
struct Adjacency {
    offsets: Vec<usize>,
    /// (element, local node).
    entries: Vec<(u32, u8)>,
}

impl Adjacency {
    fn new(nodes: usize, elements: &[Vec<u32>]) -> Self {
        let mut offsets = vec![0usize; nodes + 1];
        for &v in elements.iter().flatten() {
            if let Some(o) = offsets.get_mut(v as usize + 1) {
                *o += 1;
            }
        }
        let mut sum = 0;
        for o in &mut offsets {
            sum += *o;
            *o = sum;
        }
        let mut next = offsets.clone();
        let mut entries = vec![(0, 0); sum];
        for (e, conn) in elements.iter().enumerate() {
            for (k, &v) in conn.iter().enumerate() {
                if let Some(at) = next.get_mut(v as usize) {
                    if let Some(slot) = entries.get_mut(*at) {
                        *slot = (e as u32, k as u8);
                    }
                    *at += 1;
                }
            }
        }
        Self { offsets, entries }
    }

    fn of(&self, node: usize) -> &[(u32, u8)] {
        match (self.offsets.get(node), self.offsets.get(node + 1)) {
            (Some(&a), Some(&b)) => self.entries.get(a..b).unwrap_or_default(),
            _ => &[],
        }
    }
}

enum Kernel {
    Linear { system: Box<System>, state: State, workspace: Box<Workspace> },
    Quadratic { elements: Vec<Quadratic>, materials: Vec<ElementMaterial>, nonlinear: bool },
}

/// The elements of a drop test's mesh.
pub struct Elements {
    kernel: Kernel,
    adjacency: Adjacency,
    recovery: Recovery,
    /// Lumped mass per node.
    pub mass: Vec<f64>,
    /// The increment at rest, before the study's scale.
    pub rest_increment: f64,
    /// What the smallest elements were made heavier by.
    pub added_mass: Option<AddedMass>,
}

/// `s · F⁻ᵀ · factor` for a symmetric `s` (tensor components).
fn first_piola(s: &[f64; 6], inverse: &Mat3, factor: f64) -> Mat3 {
    let t = rotation::tensor(s);
    let mut p = [[0.0; 3]; 3];
    for (row, t) in p.iter_mut().zip(&t) {
        for (c, i) in row.iter_mut().zip(inverse) {
            *c = factor * (t[0] * i[0] + t[1] * i[1] + t[2] * i[2]);
        }
    }
    p
}

fn field_gradient(values: &[[f64; 3]; N], gradient: &[[f64; 3]; N]) -> Mat3 {
    let mut h = [[0.0; 3]; 3];
    for (v, d) in values.iter().zip(gradient) {
        for (row, v) in h.iter_mut().zip(v) {
            for (c, d) in row.iter_mut().zip(d) {
                *c += v * d;
            }
        }
    }
    h
}

fn add_forces(f: &mut [[f64; 3]; N], p: &Mat3, gradient: &[[f64; 3]; N]) {
    for (f, d) in f.iter_mut().zip(gradient) {
        for (c, row) in f.iter_mut().zip(p) {
            *c += row[0] * d[0] + row[1] * d[1] + row[2] * d[2];
        }
    }
}

fn gather(x: &[f64], nodes: &[u32; N]) -> [[f64; 3]; N] {
    let mut out = [[0.0; 3]; N];
    for (o, &n) in out.iter_mut().zip(nodes) {
        let at = NODE_DOFS * n as usize;
        if let Some(v) = x.get(at..at + 3) {
            o.copy_from_slice(v);
        }
    }
    out
}

/// The largest row sum of `A Aᵀ`: a bound of the square of `A`'s largest singular value.
fn stretch_bound(a: &Mat3) -> f64 {
    let mut worst: f64 = 0.0;
    for r in a {
        worst = worst.max(a.iter().map(|s| (r[0] * s[0] + r[1] * s[1] + r[2] * s[2]).abs()).sum());
    }
    worst
}

impl Quadratic {
    /// Updates the element's stresses over `motion` and evaluates its nodal forces and stable
    /// increment.
    fn step(&mut self, material: &ElementMaterial, nonlinear: bool, motion: &Motion<'_>) {
        let (u, du) = (gather(motion.u, &self.nodes), gather(motion.du, &self.nodes));
        self.stress_force = [[0.0; 3]; N];
        self.viscous_force = [[0.0; 3]; N];
        let length = 2.0 * material.wave_speed / self.omega2.sqrt();
        let (mut rate_low, mut stiffer) = (0.0f64, 1.0f64);
        for ((gradient, &volume), point) in self.gradient.iter().zip(&self.volume).zip(&mut self.points) {
            let step = field_gradient(&du, gradient);
            let (g, inverse, jacobian) = if nonlinear {
                let mut now = field_gradient(&u, gradient);
                for (k, row) in now.iter_mut().enumerate() {
                    row[k] += 1.0;
                }
                let mut mid = now;
                for (row, d) in mid.iter_mut().zip(&step) {
                    for (c, d) in row.iter_mut().zip(d) {
                        *c -= 0.5 * d;
                    }
                }
                match (inverse3(&mid), inverse3(&now)) {
                    (Some((mid, a)), Some((inverse, b))) if a > 0.0 && b > 0.0 => (rotation::mul(&step, &mid), inverse, b),
                    _ => {
                        self.inverted = true;
                        return;
                    }
                }
            } else {
                (step, IDENTITY, 1.0)
            };
            let (d, spin) = rotation::split(&g);
            if nonlinear {
                let Some(q) = rotation::cayley(&spin) else {
                    self.inverted = true;
                    return;
                };
                point.stress = rotation::rotate(&q, &point.stress);
                if point.back != [0.0; 6] {
                    point.back = rotation::rotate(&q, &point.back);
                }
            }
            let volumetric = d[0] + d[1] + d[2];
            let density = material.density / jacobian;
            material.j2.update(point, &d, volumetric, motion.dt, density);
            add_forces(&mut self.stress_force, &first_piola(&point.stress, &inverse, jacobian * volume), gradient);
            let rate = if motion.dt > 0.0 { volumetric / motion.dt } else { 0.0 };
            let q = bulk_pressure(rate, density, length, material.wave_speed, motion.bulk);
            if q > 0.0 {
                add_forces(&mut self.viscous_force, &first_piola(&[-q, -q, -q, 0.0, 0.0, 0.0], &inverse, jacobian * volume), gradient);
            }
            rate_low = rate_low.min(rate);
            if nonlinear {
                stiffer = stiffer.max(jacobian * stretch_bound(&inverse));
            }
        }
        self.increment = critical_increment(rate_low, length / stiffer.sqrt(), material.wave_speed, motion.bulk);
    }

    /// The square of the highest frequency of an element of these gradients, volumes and nodal
    /// masses, by `iterations` power iterations on `M^-½ K M^-½`; never above it.
    fn frequency(gradient: &[[[f64; 3]; N]; G], volume: &[f64; G], j2: &J2, mass: &[f64; N], iterations: usize) -> f64 {
        let scale = mass.map(|m| 1.0 / m.sqrt());
        // A start with a part along every mode: no symmetry of the element cancels it.
        let mut v: [[f64; 3]; N] = std::array::from_fn(|i| std::array::from_fn(|k| ((7 * (3 * i + k) + 3) % 31) as f64 - 14.5));
        let mut value = 0.0;
        for _ in 0..iterations {
            let mut size: f64 = v.iter().flatten().map(|x| x * x).sum::<f64>().sqrt();
            if !(size > 0.0 && size.is_finite()) {
                return f64::NAN;
            }
            size = 1.0 / size;
            let x: [[f64; 3]; N] = std::array::from_fn(|i| v[i].map(|c| c * size * scale[i]));
            let mut f = [[0.0; 3]; N];
            for (gradient, w) in gradient.iter().zip(volume) {
                let (d, _) = rotation::split(&field_gradient(&x, gradient));
                let p = (j2.bulk - 2.0 / 3.0 * j2.shear) * (d[0] + d[1] + d[2]);
                let g2 = 2.0 * j2.shear;
                let s = [p + g2 * d[0], p + g2 * d[1], p + g2 * d[2], j2.shear * d[3], j2.shear * d[4], j2.shear * d[5]];
                add_forces(&mut f, &first_piola(&s, &IDENTITY, *w), gradient);
            }
            v = std::array::from_fn(|i| f[i].map(|c| c * scale[i]));
            value = v.iter().flatten().map(|x| x * x).sum::<f64>().sqrt();
        }
        value
    }
}

/// Mass added to the smallest elements so that the whole mesh can take a longer time increment.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AddedMass {
    /// The elements made heavier.
    pub elements: usize,
    /// The added mass over the mass of the mesh without it.
    pub share: f64,
}

/// The longest stable increment, at most `wanted`, that elements of the stable increments and masses
/// in `elements` reach with `share` of their whole mass added: raising an element to the increment
/// `T` from its own `t` takes `(T/t)² − 1` times its mass.
pub fn increment_for_added_mass(mut elements: Vec<(f64, f64)>, wanted: f64, share: f64) -> f64 {
    elements.sort_by(|a, b| a.0.total_cmp(&b.0));
    let budget = share * elements.iter().map(|e| e.1).sum::<f64>();
    // The elements below `T` need `T² Σ m/t² − Σ m`.
    let (mut inertia, mut mass) = (0.0, 0.0);
    let mut above = elements.iter().skip(1).map(|e| e.0);
    for (t, m) in &elements {
        inertia += m / (t * t);
        mass += m;
        let reached = ((budget + mass) / inertia).sqrt();
        if above.next().is_none_or(|next| reached <= next) {
            return reached.min(wanted);
        }
    }
    0.0
}

/// The memory (bytes) of one element with `samples` stress samples: its geometry and state.
pub fn element_bytes(samples: usize) -> usize {
    size_of::<Quadratic>() * samples / G
}

impl Elements {
    /// FieldCraft's linear elements. The system's nodes and elements are the mesh's, in its order.
    pub fn linear(system: System, mesh: &QualityMesh) -> Result<Self, WorkerError> {
        let same = |labels: &[u32], count: usize| labels.len() == count && labels.iter().zip(1u32..).all(|(a, b)| *a == b);
        if !same(&system.labels, mesh.points.len()) || !same(&system.elements, mesh.elements.len()) {
            return Err(WorkerError::Internal("the drop test mesh has nodes outside its elements".into()));
        }
        let rest_increment = system
            .tets
            .iter()
            .filter_map(|t| system.materials.get(t.material).map(|m| t.length * t.mass_factor.sqrt() / m.wave_speed))
            .fold(f64::INFINITY, f64::min);
        let adjacency = Adjacency::new(mesh.points.len(), &mesh.elements);
        let recovery = Recovery::linear(mesh, &adjacency);
        let mass = system.mass.clone();
        let added = system.mass_scaling.as_ref().filter(|m| m.elements > 0);
        let added_mass = added.map(|m| AddedMass { elements: m.elements, share: m.fraction / (1.0 - m.fraction) });
        let (state, workspace) = (State::new(&system), Box::new(Workspace::new(&system)));
        Ok(Self { kernel: Kernel::Linear { system: Box::new(system), state, workspace }, adjacency, recovery, mass, rest_increment, added_mass })
    }

    /// Quadratic elements with one material per body: `bodies` gives each body's mesh elements.
    pub fn quadratic(mesh: &QualityMesh, bodies: &[(Range<usize>, &Material)], nonlinear: bool) -> Result<Self, WorkerError> {
        let internal = |m: String| WorkerError::Internal(m);
        let mut materials = Vec::with_capacity(bodies.len());
        for (_, m) in bodies {
            let elastic = m.elastic.as_ref().ok_or_else(|| internal("a drop test material has no elastic constants".into()))?;
            let j2 = J2::from_model(elastic, m.plastic.as_ref(), None)
                .map_err(|e| WorkerError::Solver(fieldcraft_solver::Error::Invalid(e.to_string())))?;
            let density = m.density.filter(|d| *d > 0.0 && d.is_finite()).ok_or_else(|| internal("a drop test material has no density".into()))?;
            let wave_speed = ((j2.bulk + 4.0 / 3.0 * j2.shear) / density).sqrt();
            materials.push(ElementMaterial { j2, density, wave_speed });
        }
        let rule: Vec<_> = Rule::Tet4.points().into_iter().map(|p| (Basis::Tet10.eval(p.xi), p.weight)).collect();
        let mut mass = vec![0.0; mesh.points.len()];
        let mut elements = Vec::with_capacity(mesh.elements.len());
        let mut rest_increment = f64::INFINITY;
        for (b, (range, _)) in bodies.iter().enumerate() {
            let material = materials.get(b).ok_or_else(|| internal("a body without a material".into()))?;
            for e in range.clone() {
                if e.is_multiple_of(BLOCK) {
                    fieldcraft_model::progress::check().map_err(|e| WorkerError::Solver(fieldcraft_solver::Error::Model(e)))?;
                }
                let label = e + 1;
                let nodes: [u32; N] = mesh
                    .elements
                    .get(e)
                    .and_then(|c| <[u32; N]>::try_from(c.as_slice()).ok())
                    .ok_or_else(|| internal(format!("element {label} is not a quadratic tetrahedron")))?;
                let xyz: Vec<[f64; 3]> = nodes.iter().filter_map(|&n| mesh.points.get(n as usize).copied()).collect();
                let mut gradient = [[[0.0; 3]; N]; G];
                let mut volume = [0.0; G];
                for (((shape, weight), g), v) in rule.iter().zip(&mut gradient).zip(&mut volume) {
                    let map = Basis::Tet10.gradients(shape, &xyz).map_err(|e| WorkerError::MeshQuality(format!("element {label}: {e}")))?;
                    for (g, d) in g.iter_mut().zip(map.gradients()) {
                        *g = *d;
                    }
                    *v = weight * map.det;
                }
                let total = material.density * volume.iter().sum::<f64>();
                let nodal: [f64; N] = std::array::from_fn(|i| total * if i < 4 { CORNER_MASS } else { (1.0 - 4.0 * CORNER_MASS) / 6.0 });
                for (&n, m) in nodes.iter().zip(&nodal) {
                    if let Some(slot) = mass.get_mut(n as usize) {
                        *slot += m;
                    }
                }
                let omega2 = POWER_MARGIN * Quadratic::frequency(&gradient, &volume, &material.j2, &nodal, POWER_ITERATIONS);
                if !(omega2 > 0.0 && omega2.is_finite()) {
                    return Err(WorkerError::MeshQuality(format!("element {label} has no finite frequency")));
                }
                rest_increment = rest_increment.min(2.0 / omega2.sqrt());
                elements.push(Quadratic {
                    nodes,
                    gradient,
                    volume,
                    material: b as u32,
                    omega2,
                    points: [PointState::new(0.0); G],
                    stress_force: [[0.0; 3]; N],
                    viscous_force: [[0.0; 3]; N],
                    increment: 0.0,
                    inverted: false,
                });
            }
        }
        if elements.len() != mesh.elements.len() || !mass.iter().all(|m| *m > 0.0) {
            return Err(internal("the drop test mesh has nodes or elements outside its bodies".into()));
        }
        let adjacency = Adjacency::new(mesh.points.len(), &mesh.elements);
        Ok(Self {
            kernel: Kernel::Quadratic { elements, materials, nonlinear },
            adjacency,
            recovery: Recovery::Extrapolated,
            mass,
            rest_increment,
            added_mass: None,
        })
    }

    /// The stable increment at rest and the mass of every element, without mass scaling.
    fn rest(&self) -> Vec<(f64, f64)> {
        match &self.kernel {
            Kernel::Linear { system, .. } => {
                system.tets.iter().filter_map(|t| system.materials.get(t.material).map(|m| (t.length / m.wave_speed, t.mass.iter().sum()))).collect()
            }
            Kernel::Quadratic { elements, materials, .. } => elements
                .iter()
                .filter_map(|e| materials.get(e.material as usize).map(|m| (2.0 / e.omega2.sqrt(), m.density * e.volume.iter().sum::<f64>())))
                .collect(),
        }
    }

    /// The stable increment that the elements reach with `share` of their mass added, at most `wanted`.
    pub fn increment_within(&self, wanted: f64, share: f64) -> f64 {
        increment_for_added_mass(self.rest(), wanted, share)
    }

    /// Makes the quadratic elements whose stable increment is below `increment` heavier, up to it.
    /// (Linear elements are FieldCraft's, which has a setting for the same.)
    pub fn add_mass(&mut self, increment: f64) {
        let Kernel::Quadratic { elements, materials, .. } = &mut self.kernel else { return };
        let before: f64 = self.mass.iter().sum();
        let (mut count, mut added) = (0, 0.0);
        for e in elements {
            let factor = 0.25 * increment * increment * e.omega2;
            let Some(material) = materials.get(e.material as usize).filter(|_| factor > 1.0) else { continue };
            let extra = (factor - 1.0) * material.density * e.volume.iter().sum::<f64>();
            for (i, &n) in e.nodes.iter().enumerate() {
                if let Some(slot) = self.mass.get_mut(n as usize) {
                    *slot += extra * if i < 4 { CORNER_MASS } else { (1.0 - 4.0 * CORNER_MASS) / 6.0 };
                }
            }
            // Its frequency falls with the root of its mass; the stress it carries does not change.
            e.omega2 /= factor;
            count += 1;
            added += extra;
        }
        self.rest_increment = self.rest_increment.max(increment);
        self.added_mass = (count > 0).then_some(AddedMass { elements: count, share: added / before });
    }

    /// Stress samples of one element.
    pub fn samples_per_element(&self) -> usize {
        match self.kernel {
            Kernel::Linear { .. } => 1,
            Kernel::Quadratic { .. } => G,
        }
    }

    pub fn element_count(&self) -> usize {
        match &self.kernel {
            Kernel::Linear { state, .. } => state.elements.len(),
            Kernel::Quadratic { elements, .. } => elements.len(),
        }
    }

    /// Whether any material can yield.
    pub fn is_plastic(&self) -> bool {
        match &self.kernel {
            Kernel::Linear { system, .. } => system.materials.iter().any(|m| m.j2.as_ref().is_some_and(|j| j.flow.is_some())),
            Kernel::Quadratic { materials, .. } => materials.iter().any(|m| m.j2.flow.is_some()),
        }
    }

    /// Advances the stresses over `motion` and evaluates the nodal forces into `out`; returns the
    /// critical time increment.
    pub fn forces(&mut self, motion: &Motion<'_>, out: &mut Forces) -> Result<f64, fieldcraft_explicit::Error> {
        match &mut self.kernel {
            Kernel::Linear { system, state, workspace } => {
                let critical = internal_forces(system, motion, state, workspace)?;
                std::mem::swap(&mut workspace.stress_force, &mut out.stress);
                std::mem::swap(&mut workspace.viscous_force, &mut out.viscous);
                Ok(critical)
            }
            Kernel::Quadratic { elements, materials, nonlinear } => {
                fieldcraft_parallel::chunks_mut(elements, BLOCK, |_, block| {
                    for e in block {
                        if let Some(m) = materials.get(e.material as usize) {
                            e.step(m, *nonlinear, motion);
                        }
                    }
                });
                let mut critical = f64::INFINITY;
                for (i, e) in elements.iter().enumerate() {
                    if e.inverted {
                        return Err(fieldcraft_explicit::Error::Unstable(format!(
                            "element {} turned inside out at time {:.6e} (its volume is no longer positive)",
                            i + 1,
                            motion.time
                        )));
                    }
                    critical = critical.min(e.increment);
                }
                let adjacency = &self.adjacency;
                let mut parts: Vec<_> = out.stress.chunks_mut(NODE_DOFS * BLOCK).zip(out.viscous.chunks_mut(NODE_DOFS * BLOCK)).collect();
                fieldcraft_parallel::for_each_mut(&mut parts, |b, (stress, viscous)| {
                    let nodes = stress.as_chunks_mut::<NODE_DOFS>().0.iter_mut().zip(viscous.as_chunks_mut::<NODE_DOFS>().0);
                    for (i, (stress, viscous)) in nodes.enumerate() {
                        let (mut s, mut q) = ([0.0; 3], [0.0; 3]);
                        for &(e, k) in adjacency.of(b * BLOCK + i) {
                            let Some(e) = elements.get(e as usize) else { continue };
                            if let (Some(fs), Some(fq)) = (e.stress_force.get(usize::from(k)), e.viscous_force.get(usize::from(k))) {
                                for c in 0..3 {
                                    s[c] += fs[c];
                                    q[c] += fq[c];
                                }
                            }
                        }
                        (*stress, *viscous) = (s, q);
                    }
                });
                Ok(critical)
            }
        }
    }

    /// Adds `span` times the present stress of every sample to `integral`.
    pub fn add_stress(&self, span: f64, integral: &mut [[f64; 6]]) {
        let add = |to: &mut [f64; 6], s: &[f64; 6]| {
            for (to, s) in to.iter_mut().zip(s) {
                *to += span * s;
            }
        };
        match &self.kernel {
            Kernel::Linear { state, .. } => {
                for (to, e) in integral.iter_mut().zip(&state.elements) {
                    add(to, &e.point.stress);
                }
            }
            Kernel::Quadratic { elements, .. } => {
                fieldcraft_parallel::chunks_mut(integral, G * BLOCK, |b, part| {
                    let block = elements.get(b * BLOCK..).unwrap_or_default();
                    for (to, p) in part.iter_mut().zip(block.iter().flat_map(|e| &e.points)) {
                        add(to, &p.stress);
                    }
                });
            }
        }
    }

    /// The equivalent plastic strain of every sample.
    pub fn plastic_strain(&self) -> Vec<f64> {
        match &self.kernel {
            Kernel::Linear { state, .. } => state.elements.iter().map(|e| e.point.plastic_strain).collect(),
            Kernel::Quadratic { elements, .. } => elements.iter().flat_map(|e| e.points.iter().map(|p| p.plastic_strain)).collect(),
        }
    }

    /// Whether each element has yielded anywhere: its stress is then not extrapolated, which could
    /// take it above the flow stress.
    pub fn yielded(&self) -> Vec<bool> {
        match &self.kernel {
            Kernel::Linear { state, .. } => state.elements.iter().map(|e| e.point.plastic_strain > 0.0).collect(),
            Kernel::Quadratic { elements, .. } => elements.iter().map(|e| e.points.iter().any(|p| p.plastic_strain > 0.0)).collect(),
        }
    }

    /// The nodal mean of a sample value.
    pub fn nodal_scalar(&self, samples: &[f64]) -> Vec<f64> {
        let nodes = self.mass.len();
        fieldcraft_parallel::map_grained(nodes, BLOCK, |i| {
            let touching = self.adjacency.of(i);
            let sum: f64 = touching
                .iter()
                .map(|&(e, k)| match self.recovery {
                    Recovery::Extrapolated => {
                        let w = nearest(k);
                        let at = G * e as usize;
                        samples.get(at..at + G).map_or(0.0, |s| s.iter().zip(w).map(|(s, w)| s * w).sum())
                    }
                    Recovery::Fitted { .. } => samples.get(e as usize).copied().unwrap_or(0.0),
                })
                .sum();
            sum / touching.len().max(1) as f64
        })
    }

    /// The nodal stress tensors recovered from the sample stresses `samples`.
    pub fn nodal_stress(&self, samples: &[[f64; 6]], yielded: &[bool]) -> Vec<[f64; 6]> {
        fieldcraft_parallel::map_grained(self.mass.len(), BLOCK, |i| self.stress_at(i, samples, yielded).0)
    }

    /// The recovered von Mises stress of some `nodes`.
    pub fn von_mises_at(&self, nodes: &[usize], samples: &[[f64; 6]], yielded: &[bool]) -> Vec<f64> {
        let of = |k: usize| nodes.get(k).map_or(0.0, |&i| fieldcraft_fem::von_mises(&self.stress_at(i, samples, yielded).0));
        fieldcraft_parallel::map_grained(nodes.len(), BLOCK, of)
    }

    /// The highest von Mises stress of the samples of every element.
    pub fn element_von_mises(&self, samples: &[[f64; 6]]) -> Vec<f32> {
        let per = self.samples_per_element();
        // Rounded up, so that a bound made of them stays one.
        let highest = |e: usize| samples.get(per * e..per * (e + 1)).unwrap_or_default().iter().map(fieldcraft_fem::von_mises).fold(0.0, larger);
        fieldcraft_parallel::map_grained(self.element_count(), BLOCK, |e| (highest(e) * (1.0 + 1e-6)) as f32)
    }

    /// Whether the recovered von Mises stress of node `i` may exceed `floor`, from bounds `highest` on
    /// that of the samples of every element: a recovered stress is a weighted sum of samples, and the
    /// von Mises stress of a sum is at most the sum of those of its parts.
    pub fn may_exceed(&self, node: usize, highest: &[f32], floor: f64) -> bool {
        let touching = self.adjacency.of(node);
        let of = |e: u32| highest.get(e as usize).copied().map_or(0.0, f64::from);
        let mean = touching.iter().map(|&(e, k)| of(e) * self.weights(k)).sum::<f64>() / touching.len().max(1) as f64;
        let fitted = match &self.recovery {
            Recovery::Fitted { fits } => fits.get(node).map_or(0.0, |fit| fit.iter().map(|(e, w)| w.abs() * of(*e)).sum::<f64>()),
            Recovery::Extrapolated => 0.0,
        };
        let bound = mean.max(fitted) * (1.0 + 1e-6);
        bound.is_nan() || bound > floor
    }

    /// The sum of the absolute weights that take an element's samples to its local node `k`.
    fn weights(&self, k: u8) -> f64 {
        match self.recovery {
            Recovery::Fitted { .. } => 1.0,
            Recovery::Extrapolated => extrapolate(k).iter().map(|w| w.abs()).sum(),
        }
    }

    /// The recovered stress of node `i`, and how far the elements around it disagree with it: the
    /// largest von Mises stress of an element's own value less the node's.
    pub fn stress_at(&self, node: usize, samples: &[[f64; 6]], yielded: &[bool]) -> ([f64; 6], f64) {
        let touching = self.adjacency.of(node);
        let mut own = Vec::with_capacity(touching.len());
        let mut mean = [0.0; 6];
        for &(e, k) in touching {
            let value = self.element_value(e as usize, k, samples, yielded);
            for (m, v) in mean.iter_mut().zip(&value) {
                *m += v / touching.len() as f64;
            }
            own.push(value);
        }
        if let Recovery::Fitted { fits } = &self.recovery
            && let Some(fit) = fits.get(node)
            && !fit.is_empty()
            && !fit.iter().any(|(e, _)| yielded.get(*e as usize).copied().unwrap_or(false))
        {
            mean = [0.0; 6];
            for (e, w) in fit {
                if let Some(s) = samples.get(*e as usize) {
                    for (m, s) in mean.iter_mut().zip(s) {
                        *m += w * s;
                    }
                }
            }
        }
        let spread = own.iter().map(|v| fieldcraft_fem::von_mises(&std::array::from_fn(|k| v[k] - mean[k]))).fold(0.0, f64::max);
        (mean, spread)
    }

    /// Element `e`'s own stress at its node `k`.
    fn element_value(&self, e: usize, k: u8, samples: &[[f64; 6]], yielded: &[bool]) -> [f64; 6] {
        match self.recovery {
            Recovery::Fitted { .. } => samples.get(e).copied().unwrap_or_default(),
            Recovery::Extrapolated => {
                let w = if yielded.get(e).copied().unwrap_or(false) { nearest(k) } else { extrapolate(k) };
                let mut out = [0.0; 6];
                for (s, w) in samples.get(G * e..G * (e + 1)).unwrap_or_default().iter().zip(w) {
                    for (o, s) in out.iter_mut().zip(s) {
                        *o += w * s;
                    }
                }
                out
            }
        }
    }
}

/// The larger of two values, or not a number if either is.
fn larger(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() { f64::NAN } else { a.max(b) }
}

/// The corners a node of the quadratic tetrahedron lies between (a corner lies on itself).
fn corners(k: u8) -> [usize; 2] {
    let k = usize::from(k);
    if k < 4 { [k, k] } else { ElementKind::Tet10.edges().get(k - 4).map_or([0, 0], |e| [e[0], e[1]]) }
}

/// Integration-point weights of the linear extrapolation to local node `k`.
fn extrapolate(k: u8) -> [f64; G] {
    let [a, b] = corners(k);
    std::array::from_fn(|g| 0.5 * [a, b].map(|c| if c == g { EXTRAPOLATE[0] } else { EXTRAPOLATE[1] }).iter().sum::<f64>())
}

/// Integration-point weights of the nearest points to local node `k` (two for a mid-edge node).
fn nearest(k: u8) -> [f64; G] {
    let [a, b] = corners(k);
    std::array::from_fn(|g| 0.5 * (f64::from(u8::from(a == g)) + f64::from(u8::from(b == g))))
}

/// How nodal stresses come from the elements' samples.
#[derive(Debug, Clone)]
enum Recovery {
    /// Quadratic elements: the mean of the elements' linear extrapolations.
    Extrapolated,
    /// Linear elements, whose stress is one value at the centroid: per node, element weights of the
    /// linear function fitted by least squares to the elements around it, evaluated at the node
    /// (empty: the plain mean). A plain mean reads the stress half an element inside the surface,
    /// which on a bent wall two elements thick loses half of it.
    Fitted { fits: Vec<Vec<(u32, f64)>> },
}

/// Fewest elements a linear fit is made from (it has four unknowns).
const FIT_ELEMENTS: usize = 8;
/// Largest sum of absolute weights of a fit: a plain mean has 1, and a fit that would amplify the
/// element noise by more than this is not used.
const FIT_WEIGHTS: f64 = 3.0;

impl Recovery {
    fn linear(mesh: &QualityMesh, adjacency: &Adjacency) -> Self {
        let centroid = |e: u32| -> Option<[f64; 3]> {
            let conn = mesh.elements.get(e as usize)?;
            let mut c = [0.0; 3];
            for p in conn.iter().filter_map(|&n| mesh.points.get(n as usize)) {
                for (c, p) in c.iter_mut().zip(p) {
                    *c += p / conn.len() as f64;
                }
            }
            Some(c)
        };
        let fits = fieldcraft_parallel::map_grained(mesh.points.len(), BLOCK, |i| {
            let Some(&at) = mesh.points.get(i) else { return Vec::new() };
            let mut patch: Vec<u32> = adjacency.of(i).iter().map(|e| e.0).collect();
            for _ in 0..2 {
                let offsets: Vec<(u32, [f64; 3])> =
                    patch.iter().filter_map(|&e| centroid(e).map(|c| (e, std::array::from_fn(|k| c[k] - at[k])))).collect();
                if let Some(fit) = fit_at_origin(&offsets) {
                    return fit;
                }
                patch = patch
                    .iter()
                    .filter_map(|&e| mesh.elements.get(e as usize))
                    .flatten()
                    .flat_map(|&v| adjacency.of(v as usize).iter().map(|e| e.0))
                    .collect();
                patch.sort_unstable();
                patch.dedup();
            }
            Vec::new()
        });
        Recovery::Fitted { fits }
    }
}

/// The weights that evaluate, at the origin, the linear function fitted by least squares to values
/// at `offsets`. `None` when there are too few of them or they do not determine it.
fn fit_at_origin(offsets: &[(u32, [f64; 3])]) -> Option<Vec<(u32, f64)>> {
    let n = offsets.len() as f64;
    if offsets.len() < FIT_ELEMENTS {
        return None;
    }
    // About the mean point, the fit's value at the origin is Σ (1/n − x̄ᵀ C⁻¹ (xₑ − x̄)/n) sₑ with C
    // the covariance of the points.
    let mut mean = [0.0; 3];
    for (_, x) in offsets {
        for (m, x) in mean.iter_mut().zip(x) {
            *m += x / n;
        }
    }
    let mut covariance = [[0.0; 3]; 3];
    for (_, x) in offsets {
        let d: [f64; 3] = std::array::from_fn(|k| x[k] - mean[k]);
        for (row, a) in covariance.iter_mut().zip(d) {
            for (c, b) in row.iter_mut().zip(d) {
                *c += a * b / n;
            }
        }
    }
    let (inverse, _) = inverse3(&covariance)?;
    let slope = rotation::apply(&inverse, &mean);
    let weights: Vec<(u32, f64)> = offsets.iter().map(|(e, x)| (*e, (1.0 - (0..3).map(|k| slope[k] * (x[k] - mean[k])).sum::<f64>()) / n)).collect();
    let size: f64 = weights.iter().map(|w| w.1.abs()).sum();
    (size.is_finite() && size <= FIT_WEIGHTS).then_some(weights)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use fieldcraft_model::{BulkViscosity, Elastic};

    use super::*;

    const YOUNG: f64 = 200e9;

    /// One quadratic tetrahedron of 10 mm edges (mid-edge nodes on 0–1, 1–2, 0–2, 0–3, 1–3, 2–3)
    /// with no Poisson contraction.
    fn one_element() -> (Vec<[f64; 3]>, Elements) {
        one_element_with(true)
    }

    fn one_element_with(nonlinear: bool) -> (Vec<[f64; 3]>, Elements) {
        let mut points = vec![[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.0, 0.01, 0.0], [0.002, 0.003, 0.01]];
        for (a, b) in [(0, 1), (1, 2), (0, 2), (0, 3), (1, 3), (2, 3)] {
            let (p, q): ([f64; 3], [f64; 3]) = (points[a], points[b]);
            points.push(std::array::from_fn(|k| 0.5 * (p[k] + q[k])));
        }
        let mesh = QualityMesh {
            points: points.clone(),
            elements: vec![(0..10).collect()],
            kind: ElementKind::Tet10,
            boundary: Vec::new(),
            report: fieldcraft_mesh::tet::QualityReport::default(),
        };
        let material = Material { elastic: Some(Elastic::Isotropic { young: YOUNG, poisson: 0.0 }), density: Some(7850.0), ..Material::default() };
        let elements = Elements::quadratic(&mesh, &[(0..1, &material)], nonlinear).unwrap();
        (points, elements)
    }

    /// Elements of increments 1, 2 and 4 with equal masses: reaching 2 takes three times the first
    /// one's mass, and no share of mass takes the mesh past the increment asked for.
    #[test]
    fn added_mass_buys_the_increment_it_pays_for() {
        let elements = vec![(4.0, 1.0), (1.0, 1.0), (2.0, 1.0)];
        let reached = |wanted: f64, share: f64| increment_for_added_mass(elements.clone(), wanted, share);
        assert!((reached(100.0, 1.0) - 2.0).abs() < 1e-12);
        // T² (1 + 1/4) − 2 = 5.8125 at T = 2.5.
        assert!((reached(100.0, 5.8125 / 3.0) - 2.5).abs() < 1e-12);
        assert!((reached(1.5, 1.0) - 1.5).abs() < 1e-12);
        assert!((reached(100.0, 0.0) - 1.0).abs() < 1e-12);
    }

    /// The added mass goes to the nodes, and the critical increment the element reports rises with it.
    #[test]
    fn a_heavier_element_takes_the_longer_increment() {
        let (_, mut elements) = one_element();
        let before = (elements.rest_increment, elements.mass.iter().sum::<f64>());
        let critical = |elements: &mut Elements| {
            let (still, bulk) = (vec![0.0; 30], BulkViscosity { linear: 0.0, quadratic: 0.0 });
            let motion = Motion { u: &still, du: &still, v: &still, dt: 1e-9, time: 0.0, bulk: &bulk };
            elements.forces(&motion, &mut Forces::zeros(30)).unwrap()
        };
        assert!((critical(&mut elements) / before.0 - 1.0).abs() < 1e-9);
        elements.add_mass(2.0 * before.0);
        let added = elements.added_mass.unwrap();
        assert_eq!(added.elements, 1);
        assert!((added.share - 3.0).abs() < 1e-9, "{added:?}");
        assert!((elements.mass.iter().sum::<f64>() / before.1 - 4.0).abs() < 1e-9);
        assert!((critical(&mut elements) / before.0 - 2.0).abs() < 1e-9);
    }

    /// Moves the element to `u` from `before` and returns its nodal forces.
    fn move_to(elements: &mut Elements, before: &[f64], u: &[f64]) -> Forces {
        let du: Vec<f64> = u.iter().zip(before).map(|(a, b)| a - b).collect();
        let (still, bulk) = (vec![0.0; u.len()], BulkViscosity { linear: 0.0, quadratic: 0.0 });
        let mut out = Forces::zeros(u.len());
        elements.forces(&Motion { u, du: &du, v: &still, dt: 1e-6, time: 0.0, bulk: &bulk }, &mut out).unwrap();
        out
    }

    fn stresses(elements: &Elements) -> Vec<[f64; 6]> {
        let mut samples = vec![[0.0; 6]; G * elements.element_count()];
        elements.add_stress(1.0, &mut samples);
        elements.nodal_stress(&samples, &elements.yielded())
    }

    /// Pure bending `u = κ x z`, `w = −κ x²/2` gives `σ_xx = E κ z` at every node of one element:
    /// constant-strain tetrahedra lose this gradient.
    #[test]
    fn one_quadratic_element_carries_bending_exactly() {
        let (points, mut elements) = one_element_with(false);
        let curvature = 1e-3;
        let u: Vec<f64> = points.iter().flat_map(|p| [curvature * p[0] * p[2], 0.0, -0.5 * curvature * p[0] * p[0]]).collect();
        move_to(&mut elements, &vec![0.0; u.len()], &u);
        let scale = YOUNG * curvature * 0.01;
        for (p, s) in points.iter().zip(stresses(&elements)) {
            let expected = [YOUNG * curvature * p[2], 0.0, 0.0, 0.0, 0.0, 0.0];
            assert!(s.iter().zip(expected).all(|(a, b)| (a - b).abs() < 1e-9 * scale), "{p:?}: {s:?} against {expected:?}");
        }
    }

    /// A stretched element turned by 90° in steps keeps its stress, turned with it, and its forces
    /// stay in balance.
    #[test]
    fn a_turning_element_carries_its_stress_with_it() {
        let (points, mut elements) = one_element();
        let stretch = 1e-3;
        let turned = |angle: f64| -> Vec<f64> {
            let (s, c) = angle.sin_cos();
            points
                .iter()
                .flat_map(|p| {
                    let x = (1.0 + stretch) * p[0];
                    [c * x - s * p[1] - p[0], s * x + c * p[1] - p[1], 0.0]
                })
                .collect()
        };
        let mut before = turned(0.0);
        move_to(&mut elements, &vec![0.0; before.len()], &before);
        let start = stresses(&elements)[0];
        assert!((start[0] / (YOUNG * stretch) - 1.0).abs() < 1e-2, "{start:?}");
        for step in 1..=90 {
            let u = turned(f64::from(step).to_radians());
            let forces = move_to(&mut elements, &before, &u);
            for k in 0..3 {
                let total: f64 = forces.stress.iter().skip(k).step_by(3).sum();
                assert!(total.abs() < 1e-6 * YOUNG * stretch * 1e-4, "component {k}: {total}");
            }
            before = u;
        }
        let end = stresses(&elements)[0];
        assert!((end[1] / start[0] - 1.0).abs() < 1e-3 && end[0].abs() < 1e-3 * start[0], "{start:?} became {end:?}");
    }

    /// The increment of the mesh rests on the highest frequency of each element. With its margin the
    /// short iteration stays above the converged value, for well-shaped tetrahedra and slivers.
    #[test]
    fn the_highest_frequency_is_not_underestimated() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut random = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut lowest = f64::INFINITY;
        for case in 0..3000 {
            // Every third is flattened toward a sliver, every third has bent edges.
            let flat = if case % 3 == 1 { 0.02 + 0.2 * random() } else { 1.0 };
            let mut points: Vec<[f64; 3]> = (0..4).map(|_| [random(), random(), flat * random()]).collect();
            for (a, b) in [(0, 1), (1, 2), (0, 2), (0, 3), (1, 3), (2, 3)] {
                let (p, q) = (points[a], points[b]);
                let bend = if case % 3 == 2 { 0.05 } else { 0.0 };
                points.push(std::array::from_fn(|k| 0.5 * (p[k] + q[k]) + bend * (random() - 0.5) * vec3_distance(p, q)));
            }
            let poisson = [0.0, 0.3, 0.45][case / 3 % 3];
            let elastic = Elastic::Isotropic { young: 1.0, poisson };
            let j2 = J2::from_model(&elastic, None, None).unwrap();
            let (mut gradient, mut volume) = ([[[0.0; 3]; N]; G], [0.0; G]);
            for ((p, g), v) in Rule::Tet4.points().into_iter().zip(&mut gradient).zip(&mut volume) {
                let Ok(map) = Basis::Tet10.gradients(&Basis::Tet10.eval(p.xi), &points) else { break };
                g.iter_mut().zip(map.gradients()).for_each(|(g, d)| *g = *d);
                *v = p.weight * map.det;
            }
            let total: f64 = volume.iter().sum();
            // Inside out, or nothing left of it.
            if volume.iter().any(|v| *v <= 0.0) || total < 1e-5 {
                continue;
            }
            let mass: [f64; N] = std::array::from_fn(|i| total * if i < 4 { CORNER_MASS } else { (1.0 - 4.0 * CORNER_MASS) / 6.0 });
            let short = POWER_MARGIN * Quadratic::frequency(&gradient, &volume, &j2, &mass, POWER_ITERATIONS);
            let converged = Quadratic::frequency(&gradient, &volume, &j2, &mass, 4000);
            lowest = lowest.min(short / converged);
        }
        println!("lowest margin {lowest}");
        assert!(lowest >= 1.0, "{lowest}");
    }

    fn vec3_distance(p: [f64; 3], q: [f64; 3]) -> f64 {
        crate::vec3_norm(std::array::from_fn(|k| p[k] - q[k]))
    }
}
