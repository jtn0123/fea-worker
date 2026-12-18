//! Phase 5C thin-wall shell idealization (FieldCraft `Tri3` MITC3 shells).
//!
//! A sheet-metal part or a thin-walled housing meshed with solid tetrahedra needs several
//! elements through its wall to bend correctly. A shell study instead takes the CAD faces the
//! user picked ([`WireShellSection::face_names`]: one skin, or the mid-surface, of each wall) as
//! the shell's reference surface. An empty face list, or picked faces that close around a volume
//! (every face of the solid), is refused: both skins and the edges would each become a shell of
//! the full wall thickness, a closed box section several times too stiff in bending. Two picked
//! faces that face each other about one thickness apart (both skins of one wall) get a warning.
//!
//! 1. The faces' CAD triangles are welded (coincident vertices within the geometry's weld
//!    distance become one node) and refined by conforming longest-edge bisection until no edge
//!    is longer than the study's element size, so a planar CAD face of two triangles becomes a
//!    proper shell mesh (M.-C. Rivara, *Algorithms for refining triangular grids suitable for
//!    adaptive and multigrid techniques*, IJNME 20(4):745–756, 1984).
//! 2. Each triangle is a FieldCraft `Tri3` element (the MITC3 shell, six unknowns per node) with
//!    a `Shell { thickness, offset, points: 5 }` section; its normal follows the CAD face's
//!    outward winding.
//! 3. Supports and loads keep naming CAD faces. A face's shell nodes are the shell nodes nearest
//!    to it: the nodes on it (distance zero, e.g. the clamped edge of a sheet where its thin side
//!    face `X_MIN` is fixed) or, for a face across the wall from the shell surface (distance up to
//!    the thickness), the nodes facing it. A fixed support clamps the rotations too. A pressure
//!    acts on each shell triangle along that triangle's own area vector (turned round for the
//!    skin across the wall), so on a curved wall it pushes where each facet faces.
//! 4. A static study recovers the shell's surface stresses at the bottom and top of the section
//!    (`res.shells`); each node takes the larger von Mises stress of the two skins over the
//!    elements around it, so the peak bending stress on either side is what the contour shows.
//!
//! The surface field (`FXSF` v2) is the shell mesh itself, with the static frame's eight fields
//! (or one frame per mode of a modal study).

#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unimplemented, clippy::todo, clippy::unreachable)]
#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

use fieldcraft_model::{
    BoundaryCondition, Distribution, Elastic, ElementKind, Formulation, Load, Material, Model, Procedure, Section, SectionKind, Set, Step, Target,
};
use fieldcraft_solver::{FrequencyOptions, solve_frequency, solve_static};
use fx_sim_wire::{
    FieldLocation, PROTOCOL_VERSION, SurfaceFrame, WireAnalysisType, WireConstraint, WireGeometry, WireJob, WireLoad, WireResultSummary,
    WireShellSection, WireStage, WireSurfaceField,
};

use crate::assembly::Assembly;
use crate::errors::WorkerError;
use crate::supports::{cross, dot, sub};
use crate::{
    MODAL_STEP, ProgressSink, STATIC_STEP, SolveOutput, analysis_name, label_index, modal, sanitize_fc_name, scalar_field, solver_limits,
    validate_common, vec3_norm, worker_info,
};

/// Integration points through the shell's thickness.
pub const SHELL_POINTS: u32 = 5;
/// Thickest shell accepted (m).
pub const MAX_THICKNESS_M: f64 = 10.0;
/// Rounds of longest-edge bisection at most.
const MAX_REFINE_ROUNDS: usize = 64;
/// The element size of a study that gives none: this fraction of the shell's bounding diagonal.
const DEFAULT_SIZE_FRACTION: f64 = 1.0 / 25.0;
/// A face this much further from the shell than its thickness has no shell nodes.
const FACE_REACH: f64 = 1.01;
/// A skin across the wall holds the shell nodes up to this many times its nearest node's
/// distance: a curved wall's faceted skins are not one distance apart everywhere.
const FACING_SPREAD: f64 = 1.1;

const OWNER: &str = "shell";

/// Refusal of a shell study with no faces.
pub const NO_SHELL_FACES: &str = "the thin-wall shell has no faces picked; every face of the solid would become a shell, so both skins and \
the edges would each get the full wall thickness and the part would come out several times too stiff";
/// Refusal of a shell whose faces close around a volume.
pub const CLOSED_SHELL_FACES: &str = "the thin-wall shell's faces close around a volume (they are the whole skin of the solid), so both skins \
and the edges would each get the full wall thickness and the part would come out several times too stiff";
/// What to do instead of an empty or closed face list.
const PICK_ONE_SKIN_HINT: &str =
    "Pick the faces of one skin of each wall (or its mid-surface) as the shell's faces; with a skin, an offset of 0.5 puts the wall behind it.";
/// Two picked faces closer than this many thicknesses that face each other are both skins of one wall.
const OPPOSED_SKIN_REACH: f64 = 1.5;

/// True when a job asks for the shell idealization (on the job or on a body).
pub fn is_shell_job(job: &WireJob) -> bool {
    job.shell.is_some() || job.bodies.iter().any(|b| b.shell.is_some())
}

/// The checks only a shell study has: one body, a static or modal study, a thickness and offset
/// in range, and no ties or contacts.
fn validate_shell(job: &WireJob) -> Result<&WireShellSection, WorkerError> {
    if !job.bodies.is_empty() {
        return Err(WorkerError::invalid_hint(
            Some(OWNER),
            "the shell idealization works on a single-body study, not on an assembly",
            "Solve the thin-walled body on its own as a shell study, or mesh the assembly as solids.",
        ));
    }
    let sh = job.shell.as_ref().ok_or_else(|| WorkerError::invalid(Some(OWNER), "the study has no shell section"))?;
    if !matches!(job.analysis, WireAnalysisType::Static | WireAnalysisType::Modal { .. }) {
        return Err(WorkerError::invalid_hint(
            Some(OWNER),
            format!("a {} study cannot use the shell idealization yet", analysis_name(&job.analysis)),
            "Use a static or modal study for a shell, or mesh the part as a solid.",
        ));
    }
    if !(sh.thickness_m.is_finite() && sh.thickness_m > 0.0 && sh.thickness_m <= MAX_THICKNESS_M) {
        return Err(WorkerError::invalid_hint(
            Some(OWNER),
            format!("the shell thickness must be a positive length up to {MAX_THICKNESS_M} m, got {}", sh.thickness_m),
            "Give the wall thickness in metres.",
        ));
    }
    if !(sh.offset.is_finite() && (-0.5..=0.5).contains(&sh.offset)) {
        return Err(WorkerError::invalid_hint(
            Some(OWNER),
            format!("the shell offset is a fraction of the thickness in -0.5..=0.5, got {}", sh.offset),
            "Use 0 for faces on the mid-surface, 0.5 or -0.5 for faces on one skin.",
        ));
    }
    if sh.face_names.is_empty() {
        return Err(WorkerError::invalid_hint(Some(OWNER), NO_SHELL_FACES, PICK_ONE_SKIN_HINT));
    }
    if !job.ties.is_empty() || !job.contacts.is_empty() {
        return Err(WorkerError::invalid(Some(OWNER), "a shell study has a single body, so it has no ties or contacts"));
    }
    if let Some(size) = job.mesh.target_size_m
        && !(size.is_finite() && size > 0.0)
    {
        return Err(WorkerError::invalid(Some("mesh"), "the element size must be a positive length"));
    }
    if job.mesh.max_tets == 0 {
        return Err(WorkerError::invalid(Some("mesh"), "the element limit must be at least 1"));
    }
    Ok(sh)
}

// ---------------------------------------------------------------- geometry helpers

fn add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn scale(a: [f64; 3], k: f64) -> [f64; 3] {
    [a[0] * k, a[1] * k, a[2] * k]
}

fn dist(a: [f64; 3], b: [f64; 3]) -> f64 {
    vec3_norm(sub(a, b))
}

/// Distance from `p` to the triangle `abc` (closest point by Voronoi regions; C. Ericson,
/// *Real-Time Collision Detection*, 2005, §5.1.5).
pub fn point_triangle_distance(p: [f64; 3], a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
    let ab = sub(b, a);
    let ac = sub(c, a);
    let ap = sub(p, a);
    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return dist(p, a);
    }
    let bp = sub(p, b);
    let d3 = dot(ab, bp);
    let d4 = dot(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return dist(p, b);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return dist(p, add(a, scale(ab, v)));
    }
    let cp = sub(p, c);
    let d5 = dot(ab, cp);
    let d6 = dot(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return dist(p, c);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return dist(p, add(a, scale(ac, w)));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return dist(p, add(b, scale(sub(c, b), w)));
    }
    let denom = va + vb + vc;
    if denom.abs() > 0.0 {
        let v = vb / denom;
        let w = vc / denom;
        dist(p, add(a, add(scale(ab, v), scale(ac, w))))
    } else {
        // A degenerate (flat) triangle: the nearest of its edges.
        [segment_distance(p, a, b), segment_distance(p, b, c), segment_distance(p, c, a)].into_iter().fold(f64::INFINITY, f64::min)
    }
}

/// Distance from `p` to the segment `ab`.
fn segment_distance(p: [f64; 3], a: [f64; 3], b: [f64; 3]) -> f64 {
    let ab = sub(b, a);
    let len2 = dot(ab, ab);
    let t = if len2 > 0.0 { (dot(sub(p, a), ab) / len2).clamp(0.0, 1.0) } else { 0.0 };
    dist(p, add(a, scale(ab, t)))
}

/// Area vector `(b − a) × (c − a) / 2` of a triangle.
fn area_vector(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> [f64; 3] {
    scale(cross(sub(b, a), sub(c, a)), 0.5)
}

/// Shape quality `4 √3 A / (l₁² + l₂² + l₃²)` of a triangle: 1 equilateral, 0 degenerate.
fn triangle_quality(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
    let l2 = [sub(b, a), sub(c, b), sub(a, c)].iter().map(|e| dot(*e, *e)).sum::<f64>();
    if l2 > 0.0 { 4.0 * 3f64.sqrt() * vec3_norm(area_vector(a, b, c)) / l2 } else { 0.0 }
}

// ---------------------------------------------------------------- the shell mesh

/// A welded, refined triangle mesh of the shell's reference surface.
#[derive(Debug, Clone)]
pub struct ShellMesh {
    pub points: Vec<[f64; 3]>,
    /// Triangles in the CAD faces' outward winding.
    pub tris: Vec<[u32; 3]>,
    /// The CAD face of each triangle.
    pub tri_face: Vec<u32>,
}

/// The ordered key of an edge.
fn edge_key(a: u32, b: u32) -> (u32, u32) {
    (a.min(b), a.max(b))
}

impl ShellMesh {
    /// The welded triangles of the CAD faces `fids`, refined until no edge exceeds `size`.
    pub fn build(g: &WireGeometry, fids: &BTreeSet<u32>, size: f64, weld: f64, max_tris: usize) -> Result<ShellMesh, WorkerError> {
        let mut mesh = ShellMesh::welded(g, fids, weld)?;
        mesh.refine(size, max_tris)?;
        Ok(mesh)
    }

    /// The CAD triangles of `fids`, with vertices closer than `weld` merged (the lowest index
    /// wins) and degenerate triangles dropped.
    fn welded(g: &WireGeometry, fids: &BTreeSet<u32>, weld: f64) -> Result<ShellMesh, WorkerError> {
        let mut points: Vec<[f64; 3]> = Vec::new();
        let mut of_vertex: BTreeMap<u32, u32> = BTreeMap::new();
        let mut grid: BTreeMap<[i64; 3], Vec<u32>> = BTreeMap::new();
        let cell = |p: [f64; 3]| p.map(|c| (c / weld).floor() as i64);
        let mut tris = Vec::new();
        let mut tri_face = Vec::new();
        for (t, &f) in g.triangles.iter().zip(&g.tri_face) {
            if !fids.contains(&f) {
                continue;
            }
            let mut corners = [0u32; 3];
            for (slot, &v) in corners.iter_mut().zip(t) {
                if let Some(&s) = of_vertex.get(&v) {
                    *slot = s;
                    continue;
                }
                let p =
                    g.positions_m.get(v as usize).copied().ok_or_else(|| WorkerError::invalid(Some(OWNER), "a triangle indexes a missing vertex"))?;
                let c = cell(p);
                let mut found: Option<u32> = None;
                for dx in -1..=1 {
                    for dy in -1..=1 {
                        for dz in -1..=1 {
                            let key = [c[0].saturating_add(dx), c[1].saturating_add(dy), c[2].saturating_add(dz)];
                            for &s in grid.get(&key).map(Vec::as_slice).unwrap_or_default() {
                                let near = points.get(s as usize).is_some_and(|q| dist(*q, p) <= weld);
                                if near && found.is_none_or(|f| s < f) {
                                    found = Some(s);
                                }
                            }
                        }
                    }
                }
                let s = match found {
                    Some(s) => s,
                    None => {
                        let s = u32::try_from(points.len()).map_err(|_| WorkerError::invalid(Some(OWNER), "the shell has too many vertices"))?;
                        points.push(p);
                        grid.entry(c).or_default().push(s);
                        s
                    }
                };
                of_vertex.insert(v, s);
                *slot = s;
            }
            let [a, b, c] = corners;
            if a == b || b == c || c == a {
                continue;
            }
            let at = |i: u32| points.get(i as usize).copied().unwrap_or_default();
            let area = vec3_norm(area_vector(at(a), at(b), at(c)));
            if area.is_nan() || area <= 0.0 {
                continue;
            }
            tris.push(corners);
            tri_face.push(f);
        }
        if tris.is_empty() {
            return Err(WorkerError::invalid_hint(
                Some(OWNER),
                "the shell's faces have no triangles",
                "Pick the faces that form the thin wall's surface.",
            ));
        }
        Ok(ShellMesh { points, tris, tri_face })
    }

    fn point(&self, i: u32) -> [f64; 3] {
        self.points.get(i as usize).copied().unwrap_or_default()
    }

    fn edge_len(&self, a: u32, b: u32) -> f64 {
        let (lo, hi) = edge_key(a, b);
        dist(self.point(lo), self.point(hi))
    }

    /// The index (0..3) of a triangle's longest edge `(t[k], t[k + 1])`, ties broken by the
    /// edge's node labels so both neighbours of an edge agree.
    fn longest_edge(&self, t: [u32; 3]) -> usize {
        let edge = |k: usize| (t[k], t[(k + 1) % 3]);
        let mut best = 0;
        for k in 1..3 {
            let (a, b) = edge(k);
            let (c, d) = edge(best);
            let (lk, lb) = (self.edge_len(a, b), self.edge_len(c, d));
            if lk > lb || (lk == lb && edge_key(a, b) < edge_key(c, d)) {
                best = k;
            }
        }
        best
    }

    /// Conforming longest-edge bisection: each round splits every edge longer than `size` (plus
    /// the longest edge of every triangle with a split edge, which keeps the mesh conforming),
    /// until no edge is longer than `size`.
    fn refine(&mut self, size: f64, max_tris: usize) -> Result<(), WorkerError> {
        for _ in 0..MAX_REFINE_ROUNDS {
            let mut split: BTreeSet<(u32, u32)> = BTreeSet::new();
            for t in &self.tris {
                for k in 0..3 {
                    let (a, b) = (t[k], t[(k + 1) % 3]);
                    if self.edge_len(a, b) > size {
                        split.insert(edge_key(a, b));
                    }
                }
            }
            if split.is_empty() {
                return Ok(());
            }
            // Closure: a triangle with any split edge splits its longest edge too.
            loop {
                let mut more = Vec::new();
                for &t in &self.tris {
                    let any = (0..3).any(|k| split.contains(&edge_key(t[k], t[(k + 1) % 3])));
                    let l = self.longest_edge(t);
                    let longest = edge_key(t[l], t[(l + 1) % 3]);
                    if any && !split.contains(&longest) {
                        more.push(longest);
                    }
                }
                if more.is_empty() {
                    break;
                }
                split.extend(more);
            }
            let mut mid: BTreeMap<(u32, u32), u32> = BTreeMap::new();
            for &(a, b) in &split {
                let m = u32::try_from(self.points.len()).map_err(|_| WorkerError::invalid(Some(OWNER), "the shell has too many vertices"))?;
                self.points.push(scale(add(self.point(a), self.point(b)), 0.5));
                mid.insert((a, b), m);
            }
            let mut tris = Vec::with_capacity(self.tris.len() * 2);
            let mut tri_face = Vec::with_capacity(self.tris.len() * 2);
            for (&t, &f) in self.tris.iter().zip(&self.tri_face) {
                let l = self.longest_edge(t);
                // Rotated so the longest edge is (v0, v1): the winding is kept.
                let (v0, v1, v2) = (t[l], t[(l + 1) % 3], t[(l + 2) % 3]);
                let Some(&m) = mid.get(&edge_key(v0, v1)) else {
                    tris.push(t);
                    tri_face.push(f);
                    continue;
                };
                let q = mid.get(&edge_key(v2, v0)).copied();
                let p = mid.get(&edge_key(v1, v2)).copied();
                let mut push = |tri: [u32; 3]| {
                    tris.push(tri);
                    tri_face.push(f);
                };
                match q {
                    Some(q) => {
                        push([v0, m, q]);
                        push([m, v2, q]);
                    }
                    None => push([v0, m, v2]),
                }
                match p {
                    Some(p) => {
                        push([m, v1, p]);
                        push([m, p, v2]);
                    }
                    None => push([m, v1, v2]),
                }
            }
            if tris.len() > max_tris {
                return Err(WorkerError::invalid_hint(
                    Some("mesh"),
                    format!("the shell mesh needs more than {max_tris} elements at this element size"),
                    "Use a larger element size, or raise the element limit (max_tets).",
                ));
            }
            self.tris = tris;
            self.tri_face = tri_face;
        }
        Err(WorkerError::MeshQuality(format!("the shell mesh did not reach the element size {size} m")))
    }

    /// Unique element edges `[a, b]` (`a < b`).
    pub fn edges(&self) -> Vec<[u32; 2]> {
        let set: BTreeSet<(u32, u32)> = self.tris.iter().flat_map(|t| (0..3).map(move |k| edge_key(t[k], t[(k + 1) % 3]))).collect();
        set.into_iter().map(|(a, b)| [a, b]).collect()
    }

    fn corners(&self, t: [u32; 3]) -> [[f64; 3]; 3] {
        t.map(|i| self.point(i))
    }

    pub fn total_area(&self) -> f64 {
        self.tris
            .iter()
            .map(|&t| {
                let [a, b, c] = self.corners(t);
                vec3_norm(area_vector(a, b, c))
            })
            .sum()
    }

    /// Whether the mesh closes around a volume: it has triangles and every edge is shared by
    /// two or more of them (no free boundary).
    pub fn is_closed(&self) -> bool {
        let mut count: BTreeMap<(u32, u32), u32> = BTreeMap::new();
        for t in &self.tris {
            for k in 0..3 {
                *count.entry(edge_key(t[k], t[(k + 1) % 3])).or_default() += 1;
            }
        }
        !count.is_empty() && count.values().all(|&c| c >= 2)
    }

    pub fn min_quality(&self) -> f64 {
        self.tris
            .iter()
            .map(|&t| {
                let [a, b, c] = self.corners(t);
                triangle_quality(a, b, c)
            })
            .fold(1.0, f64::min)
    }
}

/// The diagonal of the bounding box of some points.
fn bbox_diagonal(points: impl Iterator<Item = [f64; 3]>) -> f64 {
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for p in points {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    let d = vec3_norm(sub(hi, lo));
    if d.is_finite() { d } else { 0.0 }
}

// ---------------------------------------------------------------- supports and loads on the shell

/// How a CAD face meets the shell: its nodes and, among them, the shell triangles or edges it
/// covers.
#[derive(Debug, Clone, Default)]
pub struct FaceNodes {
    /// 0-based shell nodes, ascending.
    pub nodes: Vec<u32>,
    /// Shell triangles whose three corners are on the face (a face of the shell surface, or the
    /// skin across the wall from it).
    pub tris: Vec<usize>,
    /// Shell edges with both ends on the face (a thin side face meeting the shell along a line).
    pub edges: Vec<(u32, u32)>,
    /// Area-weighted outward normal of the CAD face (unit, or zero).
    pub normal: [f64; 3],
    /// Per node of `nodes`: the summed area vectors of the CAD face's triangles nearest to it
    /// (the face's local outward direction there; not normalised, zero if none).
    pub node_normals: BTreeMap<u32, [f64; 3]>,
}

impl FaceNodes {
    /// The face's local outward direction at shell node `i` (not normalised), or its mean normal.
    fn local_normal(&self, i: u32) -> [f64; 3] {
        self.node_normals.get(&i).copied().unwrap_or(self.normal)
    }
}

/// Finds the shell nodes of CAD faces by proximity.
struct FaceLocator<'a> {
    g: &'a WireGeometry,
    mesh: &'a ShellMesh,
    thickness: f64,
    /// Distance below which two points coincide.
    eps: f64,
}

impl FaceLocator<'_> {
    fn locate(&self, owner: &str, fid: u32, label: &str) -> Result<FaceNodes, WorkerError> {
        let tris: Vec<[[f64; 3]; 3]> = crate::supports::face_triangles(self.g, &[fid]);
        if tris.is_empty() {
            return Err(WorkerError::EmptyBoundaryFace { owner: owner.to_string(), face: label.to_string() });
        }
        let tri_av: Vec<[f64; 3]> = tris.iter().map(|[a, b, c]| area_vector(*a, *b, *c)).collect();
        let normal = tri_av.iter().fold([0.0; 3], |acc, v| add(acc, *v));
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for [a, b, c] in &tris {
            for p in [a, b, c] {
                for k in 0..3 {
                    lo[k] = lo[k].min(p[k]);
                    hi[k] = hi[k].max(p[k]);
                }
            }
        }
        let reach = FACE_REACH * self.thickness + self.eps;
        // Candidates up to the spread a curved skin across the wall needs (see below).
        let far = FACING_SPREAD * reach;
        let near_box = |p: [f64; 3]| (0..3).all(|k| p[k] >= lo[k] - far && p[k] <= hi[k] + far);
        // Per candidate node: its distance to the face and the face's local outward direction
        // there (the area vectors of the face triangles at that distance).
        let mut near: Vec<(u32, f64, [f64; 3])> = Vec::new();
        let mut ds: Vec<f64> = Vec::with_capacity(tris.len());
        for (i, &p) in self.mesh.points.iter().enumerate() {
            if !near_box(p) {
                continue;
            }
            ds.clear();
            ds.extend(tris.iter().map(|[a, b, c]| point_triangle_distance(p, *a, *b, *c)));
            let d = ds.iter().copied().fold(f64::INFINITY, f64::min);
            if d <= far
                && let Ok(i) = u32::try_from(i)
            {
                let local = ds.iter().zip(&tri_av).filter(|(di, _)| **di <= d + self.eps).fold([0.0; 3], |acc, (_, v)| add(acc, *v));
                near.push((i, d, local));
            }
        }
        let d_min = near.iter().map(|(_, d, _)| *d).fold(f64::INFINITY, f64::min);
        if !d_min.is_finite() || d_min > reach {
            return Err(WorkerError::invalid_hint(
                Some(owner),
                format!("face '{label}' does not touch the shell (no shell node within the wall thickness of it)"),
                "Pick a face on the shell surface, an edge face of the wall, or the skin across the wall from it.",
            ));
        }
        // A face on the shell, or a thin side face meeting it along a line, holds the nodes on it.
        // A skin across the wall holds every node facing it: on a curved wall the shell's nodes sit
        // between about `t cos(π/n)` and `t` from the faceted skin, not all at one distance.
        let keep = |d: f64| if d_min <= self.eps { d <= d_min + self.eps } else { d <= FACING_SPREAD * d_min + self.eps };
        let kept: Vec<&(u32, f64, [f64; 3])> = near.iter().filter(|(_, d, _)| keep(*d)).collect();
        let nodes: BTreeSet<u32> = kept.iter().map(|(i, _, _)| *i).collect();
        let node_normals: BTreeMap<u32, [f64; 3]> = kept.iter().map(|(i, _, v)| (*i, *v)).collect();
        let on = |i: u32| nodes.contains(&i);
        let face_tris: Vec<usize> = self.mesh.tris.iter().enumerate().filter(|(_, t)| t.iter().all(|&i| on(i))).map(|(k, _)| k).collect();
        let edges: Vec<(u32, u32)> = if face_tris.is_empty() {
            self.mesh.edges().into_iter().filter(|e| on(e[0]) && on(e[1])).map(|e| (e[0], e[1])).collect()
        } else {
            Vec::new()
        };
        let n = vec3_norm(normal);
        Ok(FaceNodes {
            nodes: nodes.into_iter().collect(),
            tris: face_tris,
            edges,
            normal: if n > 0.0 { scale(normal, 1.0 / n) } else { [0.0; 3] },
            node_normals,
        })
    }
}

/// Consistent nodal forces of a uniform pressure `pressure_pa` on CAD face `on` (positive pushes
/// into the part, against the face's outward normal), added to `forces`. Each shell triangle on
/// the face carries `−p · s · A⃗` for its own area vector `A⃗` (a third to each corner), with
/// `s = ±1` from the face's local outward direction at its corners, so a skin across the wall
/// pushes the other way and a closed tube's pressure sums to zero. A thin side face meeting the
/// shell along a line carries `−p · t · L · n` per shell edge, `n` the side face's local outward
/// normal. Returns `false` (and adds nothing) when the face meets the shell at single nodes only.
fn pressure_forces(mesh: &ShellMesh, on: &FaceNodes, pressure_pa: f64, thickness: f64, forces: &mut BTreeMap<u32, [f64; 3]>) -> bool {
    let mut push = |i: u32, f: [f64; 3]| {
        let slot = forces.entry(i).or_insert([0.0; 3]);
        *slot = add(*slot, f);
    };
    if !on.tris.is_empty() {
        for &k in &on.tris {
            let Some(&t) = mesh.tris.get(k) else { continue };
            let [a, b, c] = mesh.corners(t);
            let av = area_vector(a, b, c);
            let local = t.iter().fold([0.0; 3], |acc, &i| add(acc, on.local_normal(i)));
            let side = if dot(av, local) < 0.0 { -1.0 } else { 1.0 };
            let f = scale(av, -pressure_pa * side / 3.0);
            for i in t {
                push(i, f);
            }
        }
    } else if !on.edges.is_empty() {
        for &(a, b) in &on.edges {
            let len = mesh.edge_len(a, b);
            let local = add(on.local_normal(a), on.local_normal(b));
            let n = vec3_norm(local);
            let dir = if n > 0.0 { scale(local, 1.0 / n) } else { on.normal };
            let f = scale(dir, -pressure_pa * thickness * len / 2.0);
            push(a, f);
            push(b, f);
        }
    } else {
        return false;
    }
    true
}

/// Per-node shares (summing to 1) of a total force spread uniformly over a face's shell area
/// (triangles), its shell line (edges) or, failing both, its nodes alike.
fn shares(mesh: &ShellMesh, on: &FaceNodes) -> BTreeMap<u32, f64> {
    let mut w: BTreeMap<u32, f64> = BTreeMap::new();
    let mut total = 0.0;
    if !on.tris.is_empty() {
        for &k in &on.tris {
            let Some(&t) = mesh.tris.get(k) else { continue };
            let [a, b, c] = mesh.corners(t);
            let area = vec3_norm(area_vector(a, b, c));
            total += area;
            for i in t {
                *w.entry(i).or_default() += area / 3.0;
            }
        }
    } else if !on.edges.is_empty() {
        for &(a, b) in &on.edges {
            let len = mesh.edge_len(a, b);
            total += len;
            *w.entry(a).or_default() += len / 2.0;
            *w.entry(b).or_default() += len / 2.0;
        }
    }
    if total > 0.0 && total.is_finite() {
        w.into_iter().map(|(i, x)| (i, x / total)).collect()
    } else {
        let n = on.nodes.len().max(1) as f64;
        on.nodes.iter().map(|&i| (i, 1.0 / n)).collect()
    }
}

// ---------------------------------------------------------------- the study

/// Name of the shell element set, material and section.
const SHELL_SET: &str = "SHELL_ELEMS";
const SHELL_SECTION: &str = "SHELL_SEC";

/// The area vector, scalar area and area centroid of CAD face `f`'s triangles.
fn face_plane(g: &WireGeometry, f: u32) -> ([f64; 3], f64, [f64; 3]) {
    let (mut av, mut area, mut moment) = ([0.0; 3], 0.0, [0.0; 3]);
    for (t, _) in g.triangles.iter().zip(&g.tri_face).filter(|(_, tf)| **tf == f) {
        let [Some(a), Some(b), Some(c)] = t.map(|v| g.positions_m.get(v as usize).copied()) else {
            continue;
        };
        let v = area_vector(a, b, c);
        let s = vec3_norm(v);
        av = add(av, v);
        area += s;
        moment = add(moment, scale(add(add(a, b), c), s / 3.0));
    }
    let centroid = if area > 0.0 { scale(moment, 1.0 / area) } else { [0.0; 3] };
    (av, area, centroid)
}

/// A warning when two picked planar faces face each other at most [`OPPOSED_SKIN_REACH`]
/// thicknesses apart and overlap sideways: most likely both skins of one wall, which would make
/// two shells of the full thickness where there is one wall.
fn opposed_skins_warning(g: &WireGeometry, fids: &BTreeSet<u32>, thickness: f64, label: impl Fn(u32) -> String) -> Option<String> {
    /// Faces compared pairwise at most (the check is quadratic).
    const MAX_FACES: usize = 400;
    let planes: Vec<(u32, [f64; 3], f64, [f64; 3])> = fids
        .iter()
        .take(MAX_FACES)
        .filter_map(|&f| {
            let (av, area, c) = face_plane(g, f);
            let len = vec3_norm(av);
            // Planar: the area vector's length is (nearly) the area.
            (area > 0.0 && len >= 0.999 * area).then(|| (f, scale(av, 1.0 / len), area, c))
        })
        .collect();
    for (i, &(fa, na, sa, ca)) in planes.iter().enumerate() {
        for &(fb, nb, sb, cb) in planes.iter().skip(i + 1) {
            if dot(na, nb) > -0.99 {
                continue;
            }
            let d = sub(cb, ca);
            let gap = dot(d, na).abs();
            let lateral = vec3_norm(sub(d, scale(na, dot(d, na))));
            if gap > 0.0 && gap <= OPPOSED_SKIN_REACH * thickness && lateral <= 0.5 * (sa.sqrt() + sb.sqrt()) {
                return Some(format!(
                    "Shell faces {} and {} face each other {:.3} mm apart, about one wall thickness: if they are the two skins of one wall, \
keep only one of them, or the wall counts twice and comes out too stiff",
                    label(fa),
                    label(fb),
                    gap * 1e3
                ));
            }
        }
    }
    None
}

/// A shell model ready to solve, with what the results need.
struct ShellModel {
    mesh: ShellMesh,
    model: Model,
    warnings: Vec<String>,
    mesh_elapsed_ms: u64,
}

fn build_model(job: &WireJob, sh: &WireShellSection, progress: ProgressSink<'_>) -> Result<ShellModel, WorkerError> {
    let asm = Assembly::new(job);
    let mut warnings = Vec::new();
    let step: (&str, Procedure) = match job.analysis {
        WireAnalysisType::Modal { modes, min_hz, max_hz } => {
            modal::validate_modal_job(job, &asm, modes, min_hz, max_hz)?;
            if !job.loads.is_empty() {
                warnings.push(modal::LOADS_IGNORED_WARNING.to_string());
            }
            (MODAL_STEP, Procedure::Frequency { modes, min_hz, max_hz })
        }
        _ => {
            validate_common(job, &asm)?;
            (STATIC_STEP, Procedure::Static {})
        }
    };
    let is_modal = matches!(job.analysis, WireAnalysisType::Modal { .. });
    for c in &job.constraints {
        if !matches!(c, WireConstraint::Fixed { .. } | WireConstraint::Displacement { .. } | WireConstraint::Symmetry { .. }) {
            return Err(WorkerError::invalid_hint(
                Some(c.name()),
                "a shell study holds faces with fixed, prescribed-displacement or symmetry supports only",
                "Use a fixed or displacement support, or mesh the part as a solid.",
            ));
        }
    }
    if !is_modal {
        for l in &job.loads {
            if !matches!(l, WireLoad::ForceOnFaces { .. } | WireLoad::Pressure { .. } | WireLoad::Gravity { .. }) {
                return Err(WorkerError::invalid_hint(
                    Some(l.name()),
                    "a shell study takes forces, pressures and gravity only",
                    "Apply the load as a force or pressure on faces, or mesh the part as a solid.",
                ));
            }
        }
    }
    if !job.mesh.local_sizes.is_empty() {
        warnings.push("Local mesh sizes do not act in a shell study and are ignored".into());
    }
    if job.export_volume_vtu {
        warnings.push("A shell study has no volume mesh, so no volume VTK file is written".into());
    }
    let g = &job.geometry;

    // The shell faces (never empty: `validate_shell` refuses that).
    let refs: Vec<fx_sim_wire::WireFaceRef> = sh.face_names.iter().map(|n| fx_sim_wire::WireFaceRef { body: 0, face: n.clone() }).collect();
    let fids: BTreeSet<u32> = asm.resolve(OWNER, &refs)?.into_iter().collect();
    if !g.faces.is_empty() && fids.len() >= g.faces.len() {
        return Err(WorkerError::invalid_hint(Some(OWNER), CLOSED_SHELL_FACES, PICK_ONE_SKIN_HINT));
    }
    warnings.extend(opposed_skins_warning(g, &fids, sh.thickness_m, |f| asm.face_label(f)));

    progress(WireStage::Meshing, "Building the shell mesh", 0.15);
    let mesh_start = Instant::now();
    let selected = g.triangles.iter().zip(&g.tri_face).filter(|(_, f)| fids.contains(f)).flat_map(|(t, _)| t.iter());
    let diag = bbox_diagonal(selected.filter_map(|&v| g.positions_m.get(v as usize).copied()));
    let eps = (1e-6 * diag).max(1e-12);
    let weld = if g.weld_distance_m.is_finite() && g.weld_distance_m > 0.0 { g.weld_distance_m.max(eps) } else { eps };
    let size = job.mesh.target_size_m.unwrap_or(DEFAULT_SIZE_FRACTION * diag).max(4.0 * weld);
    let mesh = ShellMesh::build(g, &fids, size, weld, job.mesh.max_tets)?;
    if mesh.is_closed() {
        return Err(WorkerError::invalid_hint(Some(OWNER), CLOSED_SHELL_FACES, PICK_ONE_SKIN_HINT));
    }
    let mesh_elapsed_ms = mesh_start.elapsed().as_millis() as u64;

    progress(WireStage::Assembling, "Building the shell model", 0.45);
    let mut model = Model::default();
    for (i, &p) in mesh.points.iter().enumerate() {
        model.set_node(label(i)?, p)?;
    }
    for (k, t) in mesh.tris.iter().enumerate() {
        model.set_element(label(k)?, ElementKind::Tri3, t.iter().map(|&i| i + 1).collect())?;
    }
    let m = &job.material;
    let mat_name = sanitize_fc_name("MAT", &m.name);
    model.add_material(
        &mat_name,
        Material { elastic: Some(Elastic::Isotropic { young: m.young_pa, poisson: m.poisson }), density: m.density_kg_m3, ..Material::default() },
    )?;
    let elements: Vec<u32> = (0..mesh.tris.len()).map(label).collect::<Result<_, _>>()?;
    model.add_set(SHELL_SET, Set { elements, ..Set::default() })?;
    model.add_section(
        SHELL_SECTION,
        Section {
            set: SHELL_SET.into(),
            material: mat_name,
            kind: SectionKind::Shell { thickness: sh.thickness_m, offset: sh.offset, points: SHELL_POINTS },
            formulation: Formulation::default(),
            reference_point: None,
        },
    )?;
    model.add_step(Step::new(step.0, step.1), None)?;

    let locator = FaceLocator { g, mesh: &mesh, thickness: sh.thickness_m, eps: eps.max(weld) };
    let mut located: BTreeMap<u32, FaceNodes> = BTreeMap::new();
    let mut nodes_of = |owner: &str, refs: &[fx_sim_wire::WireFaceRef]| -> Result<Vec<(u32, FaceNodes)>, WorkerError> {
        let mut out = Vec::new();
        for fid in asm.resolve(owner, refs)? {
            let on = match located.get(&fid) {
                Some(on) => on.clone(),
                None => {
                    let on = locator.locate(owner, fid, &asm.face_label(fid))?;
                    located.insert(fid, on.clone());
                    on
                }
            };
            out.push((fid, on));
        }
        Ok(out)
    };

    // Supports.
    for (idx, c) in job.constraints.iter().enumerate() {
        let name = c.name();
        let faces = nodes_of(name, &c.resolved_face_refs())?;
        let nodes: BTreeSet<u32> = faces.iter().flat_map(|(_, on)| on.nodes.iter().map(|&i| i + 1)).collect();
        let set_name = format!("BC_SET_{idx}");
        let bc_name = format!("BC_{idx}_{}", sanitize_fc_name("C", name));
        let bc_name = &bc_name[..bc_name.len().min(64)];
        let target = Target::Set(set_name.clone());
        let bc = match c {
            // A fixed face clamps the shell: translations and rotations.
            WireConstraint::Fixed { .. } => BoundaryCondition::Displacement { target, values: [Some(0.0); 6] },
            WireConstraint::Displacement { values_m, .. } => {
                BoundaryCondition::Displacement { target, values: [values_m[0], values_m[1], values_m[2], None, None, None] }
            }
            WireConstraint::Symmetry { normal, .. } => {
                let fids: Vec<u32> = faces.iter().map(|(f, _)| *f).collect();
                let n = crate::supports::symmetry_normal(g, name, &fids, *normal)?;
                let plane = fieldcraft_model::Symmetry::from_normal(n)
                    .ok_or_else(|| WorkerError::invalid(Some(name), "the symmetry plane normal must be finite and not zero"))?;
                BoundaryCondition::Symmetry { target, plane }
            }
            _ => return Err(WorkerError::invalid(Some(name), "this support does not act on a shell")),
        };
        model.add_set(&set_name, Set { nodes: nodes.into_iter().collect(), ..Set::default() })?;
        model.add_boundary_condition(bc_name, bc)?;
        model.set_boundary_condition_active(step.0, bc_name, true)?;
    }

    // Loads, as consistent nodal forces (a modal study has none).
    let mut nodal_forces: BTreeMap<u32, [f64; 3]> = BTreeMap::new();
    if !is_modal {
        for (idx, l) in job.loads.iter().enumerate() {
            let name = l.name();
            match l {
                WireLoad::Gravity { acceleration_m_s2, .. } => {
                    let load_name = format!("LD_{idx}_{}", sanitize_fc_name("L", name));
                    let load_name = &load_name[..load_name.len().min(64)];
                    model.add_load(load_name, Load::Gravity { acceleration: *acceleration_m_s2, set: None })?;
                    model.set_load_active(step.0, load_name, true)?;
                }
                WireLoad::ForceOnFaces { force_n, .. } => {
                    let faces = nodes_of(name, &l.resolved_face_refs())?;
                    // One face group: the force spreads over all of its faces' shell measure.
                    let mut all = FaceNodes::default();
                    let mut seen: BTreeSet<u32> = BTreeSet::new();
                    let mut tri_seen: BTreeSet<usize> = BTreeSet::new();
                    let mut edge_seen: BTreeSet<(u32, u32)> = BTreeSet::new();
                    for (_, on) in &faces {
                        seen.extend(on.nodes.iter().copied());
                        tri_seen.extend(on.tris.iter().copied());
                        edge_seen.extend(on.edges.iter().copied());
                    }
                    all.nodes = seen.into_iter().collect();
                    all.tris = tri_seen.into_iter().collect();
                    if all.tris.is_empty() {
                        all.edges = edge_seen.into_iter().collect();
                    }
                    let w = shares(&mesh, &all);
                    for (i, s) in w {
                        let f = nodal_forces.entry(i).or_insert([0.0; 3]);
                        *f = add(*f, scale(*force_n, s));
                    }
                }
                WireLoad::Pressure { pressure_pa, .. } => {
                    for (_, on) in nodes_of(name, &l.resolved_face_refs())? {
                        if !pressure_forces(&mesh, &on, *pressure_pa, sh.thickness_m, &mut nodal_forces) {
                            return Err(WorkerError::invalid_hint(
                                Some(name),
                                "the pressure's face meets the shell at single nodes only, so it has no area to act on",
                                "Apply the pressure on a face of the shell surface or on an edge face of the wall.",
                            ));
                        }
                    }
                }
                _ => return Err(WorkerError::invalid(Some(name), "this load does not act on a shell")),
            }
        }
        for (&i, f) in &nodal_forces {
            if f.iter().all(|c| *c == 0.0) {
                continue;
            }
            let set_name = format!("SHELL_LOAD_SET_{i}");
            let load_name = format!("SHELL_LOAD_{i}");
            model.add_set(&set_name, Set { nodes: vec![label(i as usize)?], ..Set::default() })?;
            model.add_load(&load_name, Load::Force { target: Target::Set(set_name), vector: *f, distribution: Distribution::Total })?;
            model.set_load_active(step.0, &load_name, true)?;
        }
    }
    Ok(ShellModel { mesh, model, warnings, mesh_elapsed_ms })
}

/// The 1-based FieldCraft label of 0-based index `i`.
fn label(i: usize) -> Result<u32, WorkerError> {
    u32::try_from(i + 1).map_err(|_| WorkerError::invalid(Some(OWNER), "the shell has too many nodes or elements"))
}

/// Solve a shell study (static or modal).
pub fn solve_shell_job(job: &WireJob, progress: ProgressSink<'_>) -> Result<SolveOutput, WorkerError> {
    progress(WireStage::Validating, "Checking the shell study", 0.05);
    let sh = validate_shell(job)?;
    let built = build_model(job, sh, progress)?;
    match job.analysis {
        WireAnalysisType::Modal { .. } => solve_modal(job, built, progress),
        _ => solve_static_shell(job, sh, built, progress),
    }
}

/// The summary fields every shell study shares.
fn base_summary(
    job: &WireJob,
    sh: &WireShellSection,
    mesh: &ShellMesh,
    stats: &fieldcraft_solver::Stats,
    warnings: Vec<String>,
    mesh_elapsed_ms: u64,
    solve_elapsed_ms: u64,
) -> WireResultSummary {
    WireResultSummary {
        protocol_version: PROTOCOL_VERSION,
        job_id: job.job_id.clone(),
        study_id: job.study_id.clone(),
        node_count: mesh.points.len(),
        element_count: mesh.tris.len(),
        dof_count: stats.dofs,
        equation_count: stats.equations,
        factor_entries: stats.factor_entries,
        mesh_volume_m3: mesh.total_area() * sh.thickness_m,
        cad_volume_error_rel: None,
        min_scaled_jacobian: mesh.min_quality(),
        straightened_edges: 0,
        unsnapped_vertices: 0,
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
        surface_field_file: Some("surface_field.bin".into()),
        surface_max_von_mises_pa: 0.0,
        stress_is_nodal_averaged: false,
        worker_fingerprint: worker_info().cache_fingerprint(),
        mesh_quality: None,
        stress_jump: None,
        volume_vtu_file: None,
        modal: None,
        buckling: None,
        body_summaries: Vec::new(),
        thermal: None,
        nonlinear: None,
        transient_thermal: None,
        harmonic: None,
        fatigue: None,
        volume_field_file: None,
        topology: None,
        drop_test: None,
        psd: None,
        cfd: None,
    }
}

/// The shell mesh as a surface field with `frames`.
fn surface_field(job: &WireJob, mesh: &ShellMesh, frames: Vec<SurfaceFrame>) -> WireSurfaceField {
    WireSurfaceField {
        positions_m: mesh.points.iter().map(|p| p.map(|c| c as f32)).collect(),
        tri_indices: mesh.tris.clone(),
        tri_face: mesh.tri_face.clone(),
        face_names: job.geometry.faces.iter().map(|f| f.persistent_name.clone()).collect(),
        element_edges: mesh.edges(),
        frames,
    }
}

/// Per shell node and per element corner: the larger von Mises stress of the bottom and top
/// skins, and the extreme principal stresses of both skins.
struct SkinStress {
    /// Per node: the largest skin von Mises stress over the elements around it.
    node_vm: Vec<f64>,
    node_p_max: Vec<f64>,
    node_p_min: Vec<f64>,
    /// Per element corner (3 per triangle): that element's own skin envelope.
    corner_vm: Vec<f64>,
}

fn skin_stress(mesh: &ShellMesh, res: &fieldcraft_solver::StaticResult) -> SkinStress {
    let n = mesh.points.len();
    let mut node_vm = vec![0.0f64; n];
    let mut node_p_max = vec![f64::NEG_INFINITY; n];
    let mut node_p_min = vec![f64::INFINITY; n];
    let mut corner_vm = vec![0.0f64; mesh.tris.len() * 3];
    for shell in &res.shells {
        let Some(e) = (shell.label as usize).checked_sub(1) else { continue };
        let Some(t) = mesh.tris.get(e) else { continue };
        for (k, &node) in t.iter().enumerate() {
            let (Some(top), Some(bottom)) = (shell.stress.top.get(k), shell.stress.bottom.get(k)) else { continue };
            let vm = fieldcraft_fem::von_mises(top).max(fieldcraft_fem::von_mises(bottom));
            let [t1, _, t3] = fieldcraft_fem::principal(top);
            let [b1, _, b3] = fieldcraft_fem::principal(bottom);
            if let Some(slot) = corner_vm.get_mut(e * 3 + k) {
                *slot = vm;
            }
            let i = node as usize;
            if let Some(v) = node_vm.get_mut(i) {
                *v = v.max(vm);
            }
            if let Some(v) = node_p_max.get_mut(i) {
                *v = v.max(t1.max(b1));
            }
            if let Some(v) = node_p_min.get_mut(i) {
                *v = v.min(t3.min(b3));
            }
        }
    }
    let finite_or_zero = |v: Vec<f64>| v.into_iter().map(|x| if x.is_finite() { x } else { 0.0 }).collect();
    SkinStress { node_vm, node_p_max: finite_or_zero(node_p_max), node_p_min: finite_or_zero(node_p_min), corner_vm }
}

/// The shell's strain energy `U = ½ Σₑ uₑᵀ Kₑ uₑ` (J) from each element's stiffness and its
/// nodes' displacements `u` and rotations `rot` (0-based shell nodes). Summed element by element
/// it counts every load alike, gravity and other body loads included, not only the nodal forces
/// the worker applied.
fn strain_energy(mesh: &ShellMesh, job: &WireJob, sh: &WireShellSection, u: &[[f64; 3]], rot: &[[f64; 3]]) -> Result<f64, WorkerError> {
    let elastic = Elastic::Isotropic { young: job.material.young_pa, poisson: job.material.poisson };
    let section = fieldcraft_fem::shell::ShellSection::new(sh.thickness_m, sh.offset, &elastic)
        .map_err(|e| WorkerError::Internal(format!("the shell section for the strain energy: {e}")))?;
    let mut energy = 0.0;
    for (k, &t) in mesh.tris.iter().enumerate() {
        let element = |e| fieldcraft_solver::Error::element(u32::try_from(k + 1).unwrap_or(u32::MAX), e);
        let kmat = fieldcraft_fem::shell::Shell::new(ElementKind::Tri3, &mesh.corners(t), section).and_then(|s| s.stiffness()).map_err(element)?;
        let ue: Vec<f64> = t
            .iter()
            .flat_map(|&i| {
                let d = u.get(i as usize).copied().unwrap_or_default();
                let r = rot.get(i as usize).copied().unwrap_or_default();
                [d[0], d[1], d[2], r[0], r[1], r[2]]
            })
            .collect();
        energy += 0.5 * kmat.mul_vec(&ue).iter().zip(&ue).map(|(f, x)| f * x).sum::<f64>();
    }
    Ok(if energy.is_finite() { energy } else { 0.0 })
}

fn solve_static_shell(job: &WireJob, sh: &WireShellSection, built: ShellModel, progress: ProgressSink<'_>) -> Result<SolveOutput, WorkerError> {
    let ShellModel { mesh, model, mut warnings, mesh_elapsed_ms } = built;
    progress(WireStage::Solving, "Solving the shell", 0.55);
    let solve_start = Instant::now();
    let (limits, threads) = solver_limits(job);
    let res = fieldcraft_parallel::with_threads(threads, || solve_static(&model, Some(STATIC_STEP), &limits))?;
    let solve_elapsed_ms = solve_start.elapsed().as_millis() as u64;
    warnings.extend(res.warnings.iter().cloned());

    progress(WireStage::RecoveringStress, "Recovering skin stresses", 0.85);
    let index = label_index(&res.nodes);
    let n = mesh.points.len();
    let at = |i: usize| u32::try_from(i + 1).ok().and_then(|l| index.get(&l)).copied();
    let u: Vec<[f64; 3]> = (0..n).map(|i| at(i).and_then(|k| res.displacement.get(k)).copied().unwrap_or_default()).collect();
    let skins = skin_stress(&mesh, &res);

    let max_displacement_m = u.iter().map(|d| vec3_norm(*d)).filter(|v| v.is_finite()).fold(0.0, f64::max);
    let max_von_mises_pa = skins.node_vm.iter().copied().filter(|v| v.is_finite()).fold(0.0, f64::max);
    let applied = res.applied_total;
    let reaction = res.reaction_total;
    let imbalance = vec3_norm(add(applied, reaction));
    let applied_norm = vec3_norm(applied);
    let equilibrium_error_rel = if applied_norm > 1e-12 { imbalance / applied_norm } else { imbalance };
    let rot: Vec<[f64; 3]> = (0..n).map(|i| at(i).and_then(|k| res.rotation.get(k)).copied().unwrap_or_default()).collect();
    let strain_energy_j = strain_energy(&mesh, job, sh, &u, &rot)?;

    let as_f32 = |v: &[f64]| v.iter().map(|x| *x as f32).collect::<Vec<f32>>();
    let displacements_m: Vec<[f32; 3]> = u.iter().map(|d| d.map(|c| c as f32)).collect();
    let comp = |c: usize| u.iter().map(|d| d[c] as f32).collect::<Vec<f32>>();
    let disp_mag: Vec<f32> = u.iter().map(|d| vec3_norm(*d) as f32).collect();
    let frame = SurfaceFrame {
        label: "Static".into(),
        displacements_m,
        max_displacement_m: max_displacement_m as f32,
        fields: vec![
            scalar_field("von_mises_avg", "Pa", FieldLocation::Node, as_f32(&skins.node_vm)),
            scalar_field("von_mises_unavg", "Pa", FieldLocation::TriangleCorner, as_f32(&skins.corner_vm)),
            scalar_field("principal_max", "Pa", FieldLocation::Node, as_f32(&skins.node_p_max)),
            scalar_field("principal_min", "Pa", FieldLocation::Node, as_f32(&skins.node_p_min)),
            scalar_field("disp_mag", "m", FieldLocation::Node, disp_mag),
            scalar_field("disp_x", "m", FieldLocation::Node, comp(0)),
            scalar_field("disp_y", "m", FieldLocation::Node, comp(1)),
            scalar_field("disp_z", "m", FieldLocation::Node, comp(2)),
        ],
        value: None,
        sample_index: None,
    };
    let mut summary = base_summary(job, sh, &mesh, &res.stats, warnings, mesh_elapsed_ms, solve_elapsed_ms);
    summary.max_displacement_m = max_displacement_m;
    summary.max_von_mises_pa = max_von_mises_pa;
    summary.surface_max_von_mises_pa = max_von_mises_pa;
    summary.min_safety_factor = crate::body_safety_factor(job.material.yield_pa, max_von_mises_pa);
    summary.applied_force_n = applied;
    summary.reaction_force_n = reaction;
    summary.equilibrium_error_rel = equilibrium_error_rel;
    summary.strain_energy_j = strain_energy_j;
    let surface_field = surface_field(job, &mesh, vec![frame]);
    Ok(SolveOutput { summary, surface_field, volume_vtu: None, volume_field: None })
}

fn solve_modal(job: &WireJob, built: ShellModel, progress: ProgressSink<'_>) -> Result<SolveOutput, WorkerError> {
    let sh = validate_shell(job)?;
    let ShellModel { mesh, model, mut warnings, mesh_elapsed_ms, .. } = built;
    progress(WireStage::Solving, "Extracting the shell's natural frequencies", 0.55);
    let solve_start = Instant::now();
    let (limits, threads) = solver_limits(job);
    let freq = fieldcraft_parallel::with_threads(threads, || solve_frequency(&model, Some(MODAL_STEP), &FrequencyOptions::default(), &limits))?;
    let solve_elapsed_ms = solve_start.elapsed().as_millis() as u64;
    warnings.extend(freq.warnings.iter().cloned());
    if freq.modes.is_empty() {
        warnings.push("No natural frequencies were found in the requested range".into());
    }

    progress(WireStage::RecoveringStress, "Normalizing mode shapes", 0.85);
    let index = label_index(&freq.nodes);
    let n = mesh.points.len();
    let mut frames = Vec::with_capacity(freq.modes.len());
    for (k, mode) in freq.modes.iter().enumerate() {
        let shape: Vec<[f64; 3]> = (0..n)
            .map(|i| u32::try_from(i + 1).ok().and_then(|l| index.get(&l)).and_then(|&j| mode.shape.get(j)).copied().unwrap_or_default())
            .collect();
        let peak = shape.iter().map(|d| vec3_norm(*d)).filter(|v| v.is_finite()).fold(0.0, f64::max);
        let scale = if peak > 0.0 { 1.0 / peak } else { 1.0 };
        let mut frame = modal::mode_frame(modal::mode_label(k, mode), &shape, scale, peak > 0.0);
        frame.value = Some(mode.frequency).filter(|v| v.is_finite());
        frame.sample_index = u32::try_from(k).ok();
        frames.push(frame);
    }
    let mut summary = base_summary(job, sh, &mesh, &freq.stats, warnings, mesh_elapsed_ms, solve_elapsed_ms);
    summary.max_displacement_m = if frames.iter().any(|f| f.max_displacement_m > 0.0) { 1.0 } else { 0.0 };
    summary.modal = Some(modal::modal_summary(&freq));
    let surface_field = surface_field(job, &mesh, frames);
    Ok(SolveOutput { summary, surface_field, volume_vtu: None, volume_field: None })
}

// ---------------------------------------------------------------- analytical oracle

/// Plate length, width and thickness (m) of the shell cantilever oracle: `100 × 20 × 1 mm`.
pub const PLATE: (f64, f64, f64) = (0.1, 0.02, 0.001);
/// Tip force (N) of the shell cantilever oracle.
pub const TIP_FORCE_N: f64 = 1.0;
/// Element size (m) of the shell cantilever oracle.
const PLATE_MESH_M: f64 = 0.0025;

/// The `100 × 20 × 1 mm` steel plate (`E = 200 GPa`, `ν = 0`) as a shell of its top face
/// `Z_MAX`, clamped along its thin end face `X_MIN` and loaded by `1 N` in `+z` on its other end
/// face `X_MAX`.
pub fn cantilever_shell_job() -> WireJob {
    let (l, b, t) = PLATE;
    let mut job = crate::oracles::job(
        "oracle-shell-cantilever",
        crate::build_box_geometry_mm(l * 1e3, b * 1e3, t * 1e3),
        crate::oracles::mesh(PLATE_MESH_M),
        vec![crate::oracles::fixed("Clamp", &["X_MIN"])],
        vec![WireLoad::ForceOnFaces {
            name: "Tip".into(),
            face_refs: Vec::new(),
            face_names: vec!["X_MAX".into()],
            force_n: [0.0, 0.0, TIP_FORCE_N],
        }],
    );
    job.material = crate::steel_no_poisson();
    job.shell = Some(WireShellSection { face_names: vec!["Z_MAX".into()], thickness_m: t, offset: 0.0 });
    job
}

/// Euler–Bernoulli tip deflection `F L³ / (3 E I)` with `I = b t³ / 12` (m).
pub fn cantilever_tip_deflection() -> f64 {
    let (l, b, t) = PLATE;
    TIP_FORCE_N * l.powi(3) / (3.0 * 200e9 * b * t.powi(3) / 12.0)
}

/// Root bending stress `6 F L / (b t²)` (Pa).
pub fn cantilever_root_stress() -> f64 {
    let (l, b, t) = PLATE;
    6.0 * TIP_FORCE_N * l / (b * t * t)
}

/// Gate 12 shell oracle: the plate's tip deflection (3 %) and peak skin stress (5 %).
pub fn shell_cantilever_oracle() -> crate::oracles::OracleResult<Vec<crate::oracles::Check>> {
    use crate::oracles::Check;
    let job = cantilever_shell_job();
    let out = crate::SimBackend::solve(&crate::FieldCraftBackend, &job, &mut crate::no_progress())?;
    let tip = tip_mean(&out.surface_field, "disp_z")?;
    Ok(vec![
        Check::new("shell tip deflection δ = FL³/3EI (m)", tip, cantilever_tip_deflection(), 0.03),
        Check::new("shell peak skin stress σ = 6FL/bt² (Pa)", out.summary.max_von_mises_pa, cantilever_root_stress(), 0.05),
        Check::new("shell applied force (N)", out.summary.applied_force_n[2], TIP_FORCE_N, 1e-9),
        Check::at_most("shell equilibrium error", out.summary.equilibrium_error_rel, 1e-6),
    ])
}

/// Side (m), thickness (m), Poisson's ratio and pressure (Pa) of the clamped square plate oracle:
/// a `100 × 100 × 1 mm` steel plate under `1 kPa`.
pub const CLAMPED_PLATE: (f64, f64, f64, f64) = (0.1, 0.001, 0.3, 1000.0);
/// Element size (m) of the clamped plate oracle.
const CLAMPED_PLATE_MESH_M: f64 = 0.005;
/// Centre deflection coefficient `α` of a clamped square Kirchhoff plate under a uniform
/// pressure, `w = α q a⁴ / D` (S. Timoshenko, S. Woinowsky-Krieger, *Theory of Plates and
/// Shells*, 2nd ed., 1959, §44 and Table 35: 0.00126; B. G. Galerkin's and T. H. Evans's series
/// give 0.001265).
pub const CLAMPED_SQUARE_PLATE_ALPHA: f64 = 0.001_265;

/// The `100 × 100 × 1 mm` steel plate (`E = 200 GPa`, `ν = 0.3`) as a shell of its top face
/// `Z_MAX`, clamped on its four thin side faces and pressed by `1 kPa` on `Z_MAX`: a plate in
/// two-way bending, so Poisson coupling and the plate rigidity `D = E t³ / 12 (1 − ν²)` both act.
pub fn clamped_plate_job() -> WireJob {
    let (a, t, nu, q) = CLAMPED_PLATE;
    let mut job = crate::oracles::job(
        "oracle-shell-clamped-plate",
        crate::build_box_geometry_mm(a * 1e3, a * 1e3, t * 1e3),
        crate::oracles::mesh(CLAMPED_PLATE_MESH_M),
        vec![crate::oracles::fixed("Clamp", &["X_MIN", "X_MAX", "Y_MIN", "Y_MAX"])],
        vec![WireLoad::Pressure { name: "Pressure".into(), face_refs: Vec::new(), face_names: vec!["Z_MAX".into()], pressure_pa: q }],
    );
    job.material = crate::steel_no_poisson();
    job.material.poisson = nu;
    job.shell = Some(WireShellSection { face_names: vec!["Z_MAX".into()], thickness_m: t, offset: 0.0 });
    job
}

/// Kirchhoff centre deflection `α q a⁴ / D` of the clamped plate oracle (m). With `a / t = 100`
/// the Mindlin shear correction is of order `(t / a)² ≈ 1e-4`, far below the tolerance.
pub fn clamped_plate_centre_deflection() -> f64 {
    let (a, t, nu, q) = CLAMPED_PLATE;
    let d = 200e9 * t.powi(3) / (12.0 * (1.0 - nu * nu));
    CLAMPED_SQUARE_PLATE_ALPHA * q * a.powi(4) / d
}

/// Gate 12 shell plate oracle: the clamped square plate's centre deflection against Kirchhoff
/// plate theory (3 %), and the load it carries.
pub fn shell_clamped_plate_oracle() -> crate::oracles::OracleResult<Vec<crate::oracles::Check>> {
    use crate::oracles::Check;
    let out = crate::SimBackend::solve(&crate::FieldCraftBackend, &clamped_plate_job(), &mut crate::no_progress())?;
    let (a, _, _, q) = CLAMPED_PLATE;
    let centre = -nearest_value(&out.surface_field, "disp_z", [0.5 * a, 0.5 * a])?;
    Ok(vec![
        Check::new("plate centre deflection w = α q a⁴ / D (m)", centre, clamped_plate_centre_deflection(), 0.03),
        Check::new("plate applied force q a² (N)", -out.summary.applied_force_n[2], q * a * a, 1e-9),
        Check::at_most("plate equilibrium error", out.summary.equilibrium_error_rel, 1e-6),
    ])
}

/// Node field `name` at the shell node nearest `(x, y)`.
fn nearest_value(field: &WireSurfaceField, name: &str, at: [f64; 2]) -> crate::oracles::OracleResult<f64> {
    let f = field.field(0, name).ok_or_else(|| format!("no {name} field"))?;
    let d2 = |p: &[f32; 3]| (f64::from(p[0]) - at[0]).powi(2) + (f64::from(p[1]) - at[1]).powi(2);
    let k = (0..field.positions_m.len().min(f.values.len()))
        .min_by(|&i, &j| d2(&field.positions_m[i]).total_cmp(&d2(&field.positions_m[j])))
        .ok_or("the shell has no nodes")?;
    Ok(f64::from(f.values[k]))
}

/// Mean of node field `name` over the shell nodes at `x = L` (the loaded tip).
fn tip_mean(field: &WireSurfaceField, name: &str) -> crate::oracles::OracleResult<f64> {
    let f = field.field(0, name).ok_or_else(|| format!("no {name} field"))?;
    let (l, _, _) = PLATE;
    let at_tip: Vec<f64> =
        field.positions_m.iter().zip(&f.values).filter(|(p, _)| (f64::from(p[0]) - l).abs() < 1e-7).map(|(_, v)| f64::from(*v)).collect();
    if at_tip.is_empty() {
        return Err("no shell node at the tip".into());
    }
    Ok(at_tip.iter().sum::<f64>() / at_tip.len() as f64)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;
    use crate::{FieldCraftBackend, SimBackend, no_progress};

    fn solve(job: &WireJob) -> Result<SolveOutput, WorkerError> {
        FieldCraftBackend.solve(job, &mut no_progress())
    }

    #[test]
    fn point_triangle_distance_regions() {
        let (a, b, c) = ([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]);
        let d = |p: [f64; 3]| point_triangle_distance(p, a, b, c);
        assert!((d([0.2, 0.2, 0.5]) - 0.5).abs() < 1e-12, "face");
        assert!((d([-1.0, -1.0, 0.0]) - 2f64.sqrt()).abs() < 1e-12, "vertex a");
        assert!((d([2.0, 0.0, 0.0]) - 1.0).abs() < 1e-12, "vertex b");
        assert!((d([0.0, 2.0, 0.0]) - 1.0).abs() < 1e-12, "vertex c");
        assert!((d([0.5, -1.0, 0.0]) - 1.0).abs() < 1e-12, "edge ab");
        assert!((d([-1.0, 0.5, 0.0]) - 1.0).abs() < 1e-12, "edge ca");
        assert!((d([1.0, 1.0, 0.0]) - 0.5f64.sqrt()).abs() < 1e-12, "edge bc");
        // Degenerate: a line.
        assert!((point_triangle_distance([0.5, 1.0, 0.0], a, b, b) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn refinement_is_conforming_and_reaches_the_size() {
        let job = cantilever_shell_job();
        let fids: BTreeSet<u32> = [5].into_iter().collect();
        let mesh = ShellMesh::build(&job.geometry, &fids, 0.0025, 1e-9, 1_000_000).expect("mesh");
        // Every edge at most the size; area preserved; winding kept (+z normals).
        for t in &mesh.tris {
            for k in 0..3 {
                assert!(mesh.edge_len(t[k], t[(k + 1) % 3]) <= 0.0025 * (1.0 + 1e-12));
            }
            let [a, b, c] = mesh.corners(*t);
            assert!(area_vector(a, b, c)[2] > 0.0, "winding flipped");
        }
        assert!((mesh.total_area() - 0.1 * 0.02).abs() < 1e-12);
        // Conforming: every interior edge has exactly two triangles, boundary edges one, and the
        // boundary is exactly the rectangle's perimeter.
        let mut count: BTreeMap<(u32, u32), usize> = BTreeMap::new();
        for t in &mesh.tris {
            for k in 0..3 {
                *count.entry(edge_key(t[k], t[(k + 1) % 3])).or_default() += 1;
            }
        }
        assert!(count.values().all(|&c| c == 1 || c == 2));
        let perimeter: f64 = count.iter().filter(|(_, c)| **c == 1).map(|((a, b), _)| mesh.edge_len(*a, *b)).sum();
        assert!((perimeter - 0.24).abs() < 1e-12, "perimeter {perimeter}");
        assert!(mesh.min_quality() > 0.2, "quality {}", mesh.min_quality());
    }

    #[test]
    fn welding_merges_coincident_vertices() {
        let mut g = crate::build_box_geometry_mm(10.0, 10.0, 1.0);
        // Duplicate every vertex of Z_MAX's second triangle with a tiny jitter.
        let base = g.positions_m.len() as u32;
        let t = g.triangles[11];
        for &v in &t {
            let p = g.positions_m[v as usize];
            g.positions_m.push([p[0] + 1e-12, p[1], p[2]]);
        }
        g.triangles[11] = [base, base + 1, base + 2];
        let fids: BTreeSet<u32> = [5].into_iter().collect();
        let mesh = ShellMesh::welded(&g, &fids, 1e-9).expect("welded");
        assert_eq!(mesh.points.len(), 4);
        assert_eq!(mesh.tris.len(), 2);
    }

    /// Gate 12 shell oracle.
    #[test]
    fn gate_12_shell_cantilever_oracle_passes() {
        let checks = shell_cantilever_oracle().expect("shell oracle runs");
        for c in &checks {
            println!("{}", c.line());
        }
        assert!(checks.iter().all(crate::oracles::Check::passes));
    }

    #[test]
    fn side_face_clamp_holds_only_the_edge_nodes() {
        let job = cantilever_shell_job();
        let sh = validate_shell(&job).expect("valid");
        let built = build_model(&job, sh, &mut no_progress()).expect("model");
        let fid = 0; // X_MIN
        let locator = FaceLocator { g: &job.geometry, mesh: &built.mesh, thickness: 0.001, eps: 1e-9 };
        let on = locator.locate("Clamp", fid, "X_MIN").expect("located");
        assert!(on.nodes.len() >= 2);
        assert!(on.tris.is_empty() && !on.edges.is_empty());
        for &i in &on.nodes {
            assert!(built.mesh.points[i as usize][0].abs() < 1e-12);
        }
        // The skin across the wall (Z_MIN) faces every shell node.
        let on = locator.locate("Under", 4, "Z_MIN").expect("located");
        assert_eq!(on.nodes.len(), built.mesh.points.len());
        assert_eq!(on.tris.len(), built.mesh.tris.len());
    }

    #[test]
    fn pressure_on_the_shell_surface_balances() {
        let mut job = cantilever_shell_job();
        job.loads = vec![WireLoad::Pressure { name: "Push".into(), face_refs: Vec::new(), face_names: vec!["Z_MAX".into()], pressure_pa: 1000.0 }];
        let out = solve(&job).expect("solves");
        // 1 kPa on 100 × 20 mm pushes 2 N into the plate (−z on the +z face).
        assert!((out.summary.applied_force_n[2] + 2.0).abs() < 1e-9, "{:?}", out.summary.applied_force_n);
        assert!(out.summary.equilibrium_error_rel < 1e-6);
        // Uniform load q = p b: tip deflection q L⁴ / (8 E I).
        let (l, b, t) = PLATE;
        let expected = 1000.0 * b * l.powi(4) / (8.0 * 200e9 * b * t.powi(3) / 12.0);
        let tip = tip_mean(&out.surface_field, "disp_z").expect("tip");
        assert!((tip + expected).abs() / expected < 0.03, "tip {tip} vs {expected}");
    }

    /// Pressure from the skin across the wall (`Z_MIN`, outward `−z`) pushes the shell on `Z_MAX`
    /// up: `+p a b`.
    #[test]
    fn pressure_on_the_skin_across_a_flat_wall_pushes_up() {
        let mut job = cantilever_shell_job();
        job.loads = vec![WireLoad::Pressure { name: "Under".into(), face_refs: Vec::new(), face_names: vec!["Z_MIN".into()], pressure_pa: 1000.0 }];
        let out = solve(&job).expect("solves");
        assert!((out.summary.applied_force_n[2] - 2.0).abs() < 1e-9, "{:?}", out.summary.applied_force_n);
        assert!(out.summary.equilibrium_error_rel < 1e-6);
    }

    // ------------------------------------------------------------ curved walls

    /// Radius, height (m) and facets of the test cylinders.
    const TUBE_R: f64 = 0.010;
    const TUBE_H: f64 = 0.030;
    const TUBE_FACETS: usize = 48;
    const TUBE_T: f64 = 0.001;

    /// A cylinder sector about `z` (angles `0..span`, `span = 2π` closes it) of outer radius `r`,
    /// an optional bore of radius `r_in` and height `h`, faceted into `n` segments. Faces: `OUTER`
    /// (radially out), `INNER` (towards the axis, with a bore), `BOTTOM` (`−z`), `TOP` (`+z`)
    /// and, for an open sector, the flat cuts `CUT0` (at angle 0) and `CUT1` (at `span`).
    /// Every triangle is wound to its face's outward side.
    fn sector_geometry(r: f64, r_in: Option<f64>, h: f64, span: f64, n: usize) -> WireGeometry {
        let full = (span - std::f64::consts::TAU).abs() < 1e-12;
        let ring = |rad: f64, z: f64, k: usize| {
            let a = span * k as f64 / n as f64;
            [rad * a.cos(), rad * a.sin(), z]
        };
        let mut g = WireGeometry {
            positions_m: Vec::new(),
            triangles: Vec::new(),
            tri_face: Vec::new(),
            faces: Vec::new(),
            cad_volume_m3: None,
            weld_distance_m: 1e-9,
        };
        // Adds triangle pqr to face f, wound so its normal agrees with `out`.
        let tri = |g: &mut WireGeometry, f: u32, p: [f64; 3], q: [f64; 3], s: [f64; 3], out: [f64; 3]| {
            let (q, s) = if dot(area_vector(p, q, s), out) >= 0.0 { (q, s) } else { (s, q) };
            let base = g.positions_m.len() as u32;
            g.positions_m.extend([p, q, s]);
            g.triangles.push([base, base + 1, base + 2]);
            g.tri_face.push(f);
        };
        let mut names = vec!["OUTER", "BOTTOM", "TOP"];
        if r_in.is_some() {
            names.push("INNER");
        }
        if !full {
            names.extend(["CUT0", "CUT1"]);
        }
        let id = |name: &str| names.iter().position(|x| *x == name).unwrap() as u32;
        let inner = r_in.unwrap_or(0.0);
        for k in 0..n {
            let mid = span * (k as f64 + 0.5) / n as f64;
            let radial = [mid.cos(), mid.sin(), 0.0];
            let (a0, a1, b0, b1) = (ring(r, 0.0, k), ring(r, 0.0, k + 1), ring(r, h, k), ring(r, h, k + 1));
            tri(&mut g, id("OUTER"), a0, a1, b1, radial);
            tri(&mut g, id("OUTER"), a0, b1, b0, radial);
            let (c0, c1, d0, d1) = (ring(inner, 0.0, k), ring(inner, 0.0, k + 1), ring(inner, h, k), ring(inner, h, k + 1));
            if r_in.is_some() {
                let towards = radial.map(|c| -c);
                tri(&mut g, id("INNER"), c0, c1, d1, towards);
                tri(&mut g, id("INNER"), c0, d1, d0, towards);
                tri(&mut g, id("BOTTOM"), a0, a1, c1, [0.0, 0.0, -1.0]);
                tri(&mut g, id("BOTTOM"), a0, c1, c0, [0.0, 0.0, -1.0]);
                tri(&mut g, id("TOP"), b0, b1, d1, [0.0, 0.0, 1.0]);
                tri(&mut g, id("TOP"), b0, d1, d0, [0.0, 0.0, 1.0]);
            } else {
                tri(&mut g, id("BOTTOM"), [0.0; 3], a0, a1, [0.0, 0.0, -1.0]);
                tri(&mut g, id("TOP"), [0.0, 0.0, h], b0, b1, [0.0, 0.0, 1.0]);
            }
        }
        if !full {
            for (name, k, sign) in [("CUT0", 0, -1.0), ("CUT1", n, 1.0)] {
                let a = span * k as f64 / n as f64;
                let out = [-a.sin() * sign, a.cos() * sign, 0.0];
                let (p0, p1, q0, q1) = (ring(inner, 0.0, k), ring(r, 0.0, k), ring(inner, h, k), ring(r, h, k));
                tri(&mut g, id(name), p0, p1, q1, out);
                tri(&mut g, id(name), p0, q1, q0, out);
            }
        }
        g.faces = names
            .iter()
            .map(|n| fx_sim_wire::WireFace { persistent_name: (*n).into(), inferred: false, cad_area_m2: None, analytic: None })
            .collect();
        g
    }

    /// A shell of `OUTER` (1 mm steel), clamped along its top edge and pressed by `p` on `faces`.
    fn tube_shell_job(g: WireGeometry, faces: &[&str], p: f64) -> WireJob {
        let mut job = crate::oracles::job(
            "tube-shell",
            g,
            crate::oracles::mesh(0.0025),
            vec![crate::oracles::fixed("Clamp", &["TOP"])],
            vec![WireLoad::Pressure {
                name: "P".into(),
                face_refs: Vec::new(),
                face_names: faces.iter().map(|f| (*f).into()).collect(),
                pressure_pa: p,
            }],
        );
        job.material = crate::steel_no_poisson();
        job.material.poisson = 0.3;
        job.shell = Some(WireShellSection { face_names: vec!["OUTER".into()], thickness_m: TUBE_T, offset: 0.0 });
        job
    }

    /// Radial displacement and von Mises stress at the shell node nearest mid-height on the `+x`
    /// side.
    fn mid_wall(out: &SolveOutput) -> (f64, f64) {
        let sf = &out.surface_field;
        let target = [TUBE_R, 0.0, 0.5 * TUBE_H];
        let d2 = |p: &[f32; 3]| (0..3).map(|k| (f64::from(p[k]) - target[k]).powi(2)).sum::<f64>();
        let k = (0..sf.positions_m.len()).min_by(|&i, &j| d2(&sf.positions_m[i]).total_cmp(&d2(&sf.positions_m[j]))).unwrap();
        let frame = sf.frame0().unwrap();
        let p = sf.positions_m[k].map(f64::from);
        let u = frame.displacements_m[k].map(f64::from);
        let radial = (u[0] * p[0] + u[1] * p[1]) / (p[0] * p[0] + p[1] * p[1]).sqrt();
        (radial, f64::from(sf.field(0, "von_mises_avg").unwrap().values[k]))
    }

    /// Uniform pressure around a closed tube has no resultant: each facet pushes along its own
    /// area vector and those sum to zero round the tube. (One summed face normal, normalised and
    /// scaled by the whole area, once gave this tube a 1.875 N side push.) Locally it still acts:
    /// far from the clamp the wall carries the hoop stress `p R / t` (von Mises `p R / t` with no
    /// axial stress, the ends being open), up to the facets' own bending.
    #[test]
    fn uniform_pressure_round_a_closed_tube_has_no_resultant() {
        let p = 1000.0;
        let out = solve(&tube_shell_job(sector_geometry(TUBE_R, None, TUBE_H, std::f64::consts::TAU, TUBE_FACETS), &["OUTER"], p)).expect("solves");
        let gross = p * std::f64::consts::TAU * TUBE_R * TUBE_H;
        assert!(vec3_norm(out.summary.applied_force_n) < 1e-12 * gross, "{:?}", out.summary.applied_force_n);
        assert!(vec3_norm(out.summary.reaction_force_n) < 1e-9 * gross, "{:?}", out.summary.reaction_force_n);
        let (radial, vm) = mid_wall(&out);
        let hoop = p * TUBE_R / TUBE_T;
        assert!((vm - hoop).abs() < 0.15 * hoop, "mid-wall von Mises {vm} vs p R / t = {hoop}");
        // Outside pressure squeezes the tube in: u_r = −p R² / (E t).
        let expected = -p * TUBE_R * TUBE_R / (200e9 * TUBE_T);
        assert!((radial - expected).abs() < 0.1 * expected.abs(), "u_r {radial} vs {expected}");
    }

    /// Uniform pressure on half a tube pushes with `p` times its projected area `2 R H`, towards
    /// the axis (`−y`): the facets' area vectors sum exactly to the chord's.
    #[test]
    fn pressure_on_a_half_tube_pushes_its_projected_area() {
        let p = 1000.0;
        let out = solve(&tube_shell_job(sector_geometry(TUBE_R, None, TUBE_H, std::f64::consts::PI, TUBE_FACETS), &["OUTER"], p)).expect("solves");
        let expected = [0.0, -p * 2.0 * TUBE_R * TUBE_H, 0.0];
        let f = out.summary.applied_force_n;
        assert!(vec3_norm(sub(f, expected)) < 1e-9 * expected[1].abs(), "{f:?} vs {expected:?}");
        assert!(out.summary.equilibrium_error_rel < 1e-6, "{}", out.summary.equilibrium_error_rel);
    }

    /// The bore of a tube is the skin across the wall from the `OUTER` shell: each shell facet
    /// takes the bore's pressure the other way round, so a full tube still has no resultant but
    /// swells (`u_r = +p R² / E t` on the shell's radius), and a half tube is pushed out with
    /// `+p 2 R H` (the shell's projected area). Both skins pressed at once cancel.
    #[test]
    fn pressure_in_the_bore_pushes_each_facet_outwards() {
        let p = 1000.0;
        let bore = Some(TUBE_R - TUBE_T);
        let tube = sector_geometry(TUBE_R, bore, TUBE_H, std::f64::consts::TAU, TUBE_FACETS);
        let out = solve(&tube_shell_job(tube.clone(), &["INNER"], p)).expect("solves");
        assert!(vec3_norm(out.summary.applied_force_n) < 1e-12 * p * TUBE_R * TUBE_H, "{:?}", out.summary.applied_force_n);
        let (radial, vm) = mid_wall(&out);
        let expected = p * TUBE_R * TUBE_R / (200e9 * TUBE_T);
        assert!((radial - expected).abs() < 0.1 * expected, "u_r {radial} vs {expected}");
        assert!(vm > 0.5 * p * TUBE_R / TUBE_T, "{vm}");

        let half = sector_geometry(TUBE_R, bore, TUBE_H, std::f64::consts::PI, TUBE_FACETS);
        let out = solve(&tube_shell_job(half.clone(), &["INNER"], p)).expect("solves");
        let expected = [0.0, p * 2.0 * TUBE_R * TUBE_H, 0.0];
        let f = out.summary.applied_force_n;
        assert!(vec3_norm(sub(f, expected)) < 1e-9 * expected[1], "{f:?} vs {expected:?}");

        let out = solve(&tube_shell_job(half, &["INNER", "OUTER"], p)).expect("solves");
        assert!(vec3_norm(out.summary.applied_force_n) < 1e-12 * p * TUBE_R * TUBE_H, "{:?}", out.summary.applied_force_n);
        assert!(out.summary.max_displacement_m < 1e-15, "{}", out.summary.max_displacement_m);
    }

    // ------------------------------------------------------------ repeated faces and energy

    /// A face named twice in one load (by name or by body reference) is refused: it once doubled
    /// a shell pressure. Two loads on the same face still add.
    #[test]
    fn a_face_repeated_in_one_shell_load_is_refused() {
        let base = clamped_plate_job();
        let press = |face_names: Vec<String>, face_refs: Vec<fx_sim_wire::WireFaceRef>| WireLoad::Pressure {
            name: "Twice".into(),
            face_refs,
            face_names,
            pressure_pa: 1000.0,
        };
        let r = |f: &str| fx_sim_wire::WireFaceRef { body: 0, face: f.into() };
        for load in [press(vec!["Z_MAX".into(), "Z_MAX".into()], Vec::new()), press(Vec::new(), vec![r("Z_MAX"), r("Z_MAX")])] {
            let mut job = base.clone();
            job.loads = vec![load];
            let err = solve(&job).err().expect("a repeated face is refused").to_wire();
            assert_eq!(err.code, fx_sim_wire::WireErrorCode::InvalidInput, "{err:?}");
            assert!(err.message.contains("'Z_MAX' is listed more than once"), "{}", err.message);
            assert!(err.hint.as_deref().is_some_and(|h| h.contains("List each face once")), "{err:?}");
        }
        // Two separate 1 kPa loads on Z_MAX push 2 q a².
        let mut job = base.clone();
        let one = press(vec!["Z_MAX".into()], Vec::new());
        job.loads = vec![
            one.clone(),
            WireLoad::Pressure { name: "Again".into(), face_refs: Vec::new(), face_names: vec!["Z_MAX".into()], pressure_pa: 1000.0 },
        ];
        let out = solve(&job).expect("two loads solve");
        let (a, _, _, q) = CLAMPED_PLATE;
        assert!((out.summary.applied_force_n[2] + 2.0 * q * a * a).abs() < 1e-9, "{:?}", out.summary.applied_force_n);
    }

    /// Independent work `½ Σ f·u` of a cantilever plate's self-weight (each triangle's
    /// `ρ t A g` a third to each corner: the consistent load of a flat three-node element with
    /// no offset) and of a `+z` force `F` spread along its tip edge by length.
    fn plate_work(out: &SolveOutput, g: f64, tip_force: f64) -> f64 {
        let sf = &out.surface_field;
        let (l, b, t) = PLATE;
        let u: Vec<[f64; 3]> = sf.frame0().unwrap().displacements_m.iter().map(|d| d.map(f64::from)).collect();
        let at = |i: u32| sf.positions_m[i as usize].map(f64::from);
        let mut work = 0.0;
        for tri in &sf.tri_indices {
            let [p, q, s] = tri.map(at);
            let weight = 7850.0 * t * vec3_norm(area_vector(p, q, s)) * g / 3.0;
            work += tri.iter().map(|&i| -weight * u[i as usize][2]).sum::<f64>();
        }
        for e in &sf.element_edges {
            let (p, q) = (at(e[0]), at(e[1]));
            if (p[0] - l).abs() < 1e-7 && (q[0] - l).abs() < 1e-7 {
                work += tip_force * vec3_norm(sub(p, q)) / b * 0.5 * (u[e[0] as usize][2] + u[e[1] as usize][2]);
            }
        }
        0.5 * work
    }

    /// The plate under its own weight stores energy (it once reported exactly 0 J, gravity not
    /// being a nodal force the worker applied): `U = ½ Σ f·u` over the consistent gravity loads,
    /// and close to the beam's `q² L⁵ / 40 E I` with `q = ρ g b t`. With a tip force on top, `U`
    /// counts both loads' work.
    #[test]
    fn shell_strain_energy_counts_gravity() {
        let g = 9.81;
        let mut job = cantilever_shell_job();
        job.loads = vec![WireLoad::Gravity { name: "Weight".into(), acceleration_m_s2: [0.0, 0.0, -g] }];
        let out = solve(&job).expect("gravity solves");
        let u = out.summary.strain_energy_j;
        let work = plate_work(&out, g, 0.0);
        assert!(u > 0.0 && (u - work).abs() < 1e-5 * work, "U {u} vs ½ f·u {work}");
        let (l, b, t) = PLATE;
        let q = 7850.0 * g * b * t;
        let beam = q * q * l.powi(5) / (40.0 * 200e9 * b * t.powi(3) / 12.0);
        assert!((u - beam).abs() < 0.03 * beam, "U {u} vs beam {beam}");

        let mut job = cantilever_shell_job();
        job.loads.push(WireLoad::Gravity { name: "Weight".into(), acceleration_m_s2: [0.0, 0.0, -g] });
        let out = solve(&job).expect("gravity and tip force solve");
        let u = out.summary.strain_energy_j;
        let work = plate_work(&out, g, TIP_FORCE_N);
        assert!((u - work).abs() < 1e-5 * work, "U {u} vs ½ f·u {work}");
        // The tip force alone: U = F² L³ / 6 E I for the beam.
        let out = solve(&cantilever_shell_job()).expect("tip force solves");
        let alone = out.summary.strain_energy_j;
        assert!((alone - plate_work(&out, 0.0, TIP_FORCE_N)).abs() < 1e-5 * alone);
        let beam = TIP_FORCE_N * TIP_FORCE_N * l.powi(3) / (6.0 * 200e9 * b * t.powi(3) / 12.0);
        assert!((alone - beam).abs() < 0.03 * beam, "U {alone} vs beam {beam}");
    }

    #[test]
    fn shell_modal_matches_the_cantilever_frequency() {
        let mut job = cantilever_shell_job();
        job.analysis = WireAnalysisType::Modal { modes: 1, min_hz: None, max_hz: None };
        let out = solve(&job).expect("modal solves");
        let modal = out.summary.modal.expect("modal summary");
        let (l, b, t) = PLATE;
        let ei = 200e9 * b * t.powi(3) / 12.0;
        let rho_a = 7850.0 * b * t;
        let f1 = 1.875_104_07f64.powi(2) / (2.0 * std::f64::consts::PI * l * l) * (ei / rho_a).sqrt();
        let got = modal.modes.first().expect("a mode").frequency_hz;
        assert!((got - f1).abs() / f1 < 0.03, "f1 {got} vs {f1}");
        assert_eq!(out.surface_field.frames.len(), 1);
        // The frame carries its exact frequency and mode index, not only the rounded label.
        let frame = out.surface_field.frames.first().expect("a frame");
        assert_eq!(frame.value, Some(got));
        assert_eq!(frame.sample_index, Some(0));
    }

    #[test]
    fn fatigue_applies_to_a_static_shell() {
        let mut job = cantilever_shell_job();
        job.fatigue = Some(crate::fatigue::oracle_config(-1.0, fx_sim_wire::WireMeanStressCorrection::Goodman));
        let out = solve(&job).expect("solves");
        let f = out.summary.fatigue.expect("fatigue summary");
        // 30 MPa ≪ S_e = 200 MPa.
        assert!(f.infinite_life);
        assert!(out.surface_field.field(0, fx_sim_wire::FIELD_FATIGUE_SF).is_some());
    }

    /// Gate 12 plate oracle: two-way bending with Poisson coupling against Kirchhoff.
    #[test]
    fn gate_12_clamped_plate_oracle_passes() {
        let checks = shell_clamped_plate_oracle().expect("plate oracle runs");
        for c in &checks {
            println!("{}", c.line());
        }
        assert!(checks.iter().all(crate::oracles::Check::passes));
    }

    /// An empty face list once meant every face: both skins and the edges of the plate became a
    /// closed box of full-thickness shells, about 8 times too stiff in bending
    /// (`2 t³/12 + 2 t (t/2)² = 2 t³/3` against `t³/12`). It is refused, and so is naming every face.
    #[test]
    fn an_empty_or_closed_shell_face_list_is_refused() {
        let mut job = clamped_plate_job();
        job.shell = Some(WireShellSection { face_names: Vec::new(), thickness_m: 0.001, offset: 0.0 });
        let err = solve(&job).err().expect("an empty face list is refused").to_wire();
        assert_eq!(err.code, fx_sim_wire::WireErrorCode::InvalidInput, "{err:?}");
        assert!(err.message.contains("no faces picked"), "{}", err.message);
        assert!(err.hint.as_deref().is_some_and(|h| h.contains("one skin")), "{err:?}");

        let every: Vec<String> = job.geometry.faces.iter().map(|f| f.persistent_name.clone()).collect();
        job.shell = Some(WireShellSection { face_names: every, thickness_m: 0.001, offset: 0.0 });
        let err = solve(&job).err().expect("every face is refused").to_wire();
        assert_eq!(err.code, fx_sim_wire::WireErrorCode::InvalidInput, "{err:?}");
        assert!(err.message.contains("close around a volume"), "{}", err.message);

        // The welded mesh of every face is closed; one skin is open.
        let all: BTreeSet<u32> = (0..6).collect();
        assert!(ShellMesh::build(&job.geometry, &all, 0.01, 1e-9, 1_000_000).expect("mesh").is_closed());
        let skin: BTreeSet<u32> = [5].into_iter().collect();
        assert!(!ShellMesh::build(&job.geometry, &skin, 0.01, 1e-9, 1_000_000).expect("mesh").is_closed());
    }

    #[test]
    fn both_skins_of_one_wall_warn() {
        let job = clamped_plate_job();
        let g = &job.geometry;
        let name = |f: u32| g.faces[f as usize].persistent_name.clone();
        let skins: BTreeSet<u32> = [4, 5].into_iter().collect(); // Z_MIN, Z_MAX: 1 mm apart.
        let w = opposed_skins_warning(g, &skins, 0.001, name).expect("both skins warn");
        assert!(w.contains("Z_MIN") && w.contains("Z_MAX") && w.contains("1.000 mm"), "{w}");
        // A skin and a side face, or two sides 100 mm apart, do not.
        assert_eq!(opposed_skins_warning(g, &[0, 5].into_iter().collect(), 0.001, name), None);
        assert_eq!(opposed_skins_warning(g, &[0, 1].into_iter().collect(), 0.001, name), None);
    }

    #[test]
    fn hostile_shell_studies_are_refused() {
        let base = cantilever_shell_job();
        let with = |f: &dyn Fn(&mut WireJob)| {
            let mut j = base.clone();
            f(&mut j);
            j
        };
        let cases: Vec<(&str, WireJob)> = vec![
            ("zero thickness", with(&|j| j.shell = Some(WireShellSection { face_names: vec![], thickness_m: 0.0, offset: 0.0 }))),
            ("NaN thickness", with(&|j| j.shell = Some(WireShellSection { face_names: vec![], thickness_m: f64::NAN, offset: 0.0 }))),
            ("huge thickness", with(&|j| j.shell = Some(WireShellSection { face_names: vec![], thickness_m: 11.0, offset: 0.0 }))),
            ("offset 0.6", with(&|j| j.shell = Some(WireShellSection { face_names: vec![], thickness_m: 0.001, offset: 0.6 }))),
            ("offset NaN", with(&|j| j.shell = Some(WireShellSection { face_names: vec![], thickness_m: 0.001, offset: f64::NAN }))),
            ("unknown face", with(&|j| j.shell = Some(WireShellSection { face_names: vec!["NOPE".into()], thickness_m: 0.001, offset: 0.0 }))),
            ("buckling", with(&|j| j.analysis = WireAnalysisType::Buckle { modes: 1, shift: None })),
            ("thermal", with(&|j| j.analysis = WireAnalysisType::Thermal)),
            ("frictionless", with(&|j| j.constraints = vec![crate::oracles::frictionless("F", &["X_MIN"])])),
            ("zero size", with(&|j| j.mesh.target_size_m = Some(0.0))),
            ("element cap", with(&|j| j.mesh.max_tets = 10)),
            (
                "remote load",
                with(&|j| {
                    j.loads = vec![WireLoad::RemoteLoad {
                        name: "R".into(),
                        face_refs: Vec::new(),
                        face_names: vec!["X_MAX".into()],
                        point_m: None,
                        force_n: [0.0, 0.0, 1.0],
                        moment_n_m: [0.0; 3],
                    }]
                }),
            ),
        ];
        for (what, job) in cases {
            let err = solve(&job).err().unwrap_or_else(|| panic!("{what} must be refused"));
            assert!(matches!(err, WorkerError::InvalidInput { .. } | WorkerError::UnknownFace { .. }), "{what}: {err:?}");
        }
        // A shell on an assembly body is refused, not ignored.
        let mut job = crate::tied::composite_bar_job();
        if let Some(b) = job.bodies.first_mut() {
            b.shell = Some(WireShellSection { face_names: vec![], thickness_m: 0.001, offset: 0.0 });
        }
        assert!(matches!(solve(&job), Err(WorkerError::InvalidInput { .. })));
    }
}
