//! Phase 3C multi-body assemblies.
//!
//! A job is a list of bodies: the one `geometry` / `material` of a single-body job, or every
//! [`fx_sim_wire::WireBody`] of `WireJob::bodies`. Each body is meshed on its own (its own
//! boundary surface, tetrahedralization and quality mesh): nodes are never welded across bodies,
//! so two bodies touch only where a [`fx_sim_wire::WireTie`] bonds them (FieldCraft's dual mortar
//! tie), and the nodal stress average never mixes two bodies' elements.
//!
//! [`Assembly`] numbers every body's CAD faces in one global list (body 0's faces first), so the
//! supports, loads, ties and the surface field all speak global face indices; in a multi-body job
//! the global face names are `"<body id>::<face name>"`. [`merge_meshes`] concatenates the
//! per-body meshes into one [`QualityMesh`] with disjoint node and element ranges
//! ([`BodyLayout`]).

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

use fieldcraft_fem::contact::{Aabb, Grid, bounds};
use fieldcraft_fem::mortar::{FACE_NODES, alpha, face_area_vector, integrate_faces, reversed};
use fieldcraft_mesh::tet::{QualityMesh, QualityReport, TaggedFace, TetQuality};
use fieldcraft_model::ElementFace;
use fx_sim_wire::{WireContact, WireFace, WireFaceRef, WireGeometry, WireJob, WireLocalMeshSize, WireMaterial, WireMeshSettings, WireTie};

use crate::errors::WorkerError;

/// The id of the one body of a single-body job.
pub const SINGLE_BODY_ID: &str = "Body0";

/// One body of a job, borrowed from it.
#[derive(Debug, Clone, Copy)]
pub struct BodyRef<'a> {
    pub id: &'a str,
    pub geometry: &'a WireGeometry,
    pub material: &'a WireMaterial,
    pub mesh: &'a WireMeshSettings,
}

/// Every body of a job, with its CAD faces numbered in one global list.
pub struct Assembly<'a> {
    pub bodies: Vec<BodyRef<'a>>,
    /// Every body's CAD triangulation in one geometry: vertices, triangles and faces of body 0,
    /// then body 1, …; faces carry their global names. The job's own geometry for one body.
    pub geometry: Cow<'a, WireGeometry>,
    /// Global index of each body's first face, then the face count (`bodies.len() + 1` entries).
    face_offset: Vec<u32>,
    /// Global index of each body's first CAD vertex, then the vertex count.
    vertex_offset: Vec<u32>,
    /// Per body: face name -> local face index.
    names: Vec<BTreeMap<&'a str, u32>>,
}

/// `<body id>::<face name>`, the global name of a face of a multi-body job.
pub fn qualified_name(body_id: &str, face: &str) -> String {
    format!("{body_id}::{face}")
}

impl<'a> Assembly<'a> {
    pub fn new(job: &'a WireJob) -> Self {
        let bodies: Vec<BodyRef<'a>> = if job.bodies.is_empty() {
            vec![BodyRef { id: SINGLE_BODY_ID, geometry: &job.geometry, material: &job.material, mesh: &job.mesh }]
        } else {
            job.bodies
                .iter()
                .map(|b| BodyRef { id: &b.id, geometry: &b.geometry, material: &b.material, mesh: b.mesh.as_ref().unwrap_or(&job.mesh) })
                .collect()
        };
        let names =
            bodies.iter().map(|b| b.geometry.faces.iter().enumerate().map(|(i, f)| (f.persistent_name.as_str(), i as u32)).collect()).collect();
        let offsets = |count: fn(&WireGeometry) -> usize| {
            let mut out = vec![0u32];
            let mut at = 0u32;
            for b in &bodies {
                at = at.saturating_add(u32::try_from(count(b.geometry)).unwrap_or(u32::MAX));
                out.push(at);
            }
            out
        };
        let face_offset = offsets(|g| g.faces.len());
        let vertex_offset = offsets(|g| g.positions_m.len());
        let geometry = match bodies.as_slice() {
            [only] => Cow::Borrowed(only.geometry),
            _ => Cow::Owned(combine(&bodies, &face_offset, &vertex_offset)),
        };
        Assembly { bodies, geometry, face_offset, vertex_offset, names }
    }

    /// True for an assembly of more than one body.
    pub fn is_multi(&self) -> bool {
        self.bodies.len() > 1
    }

    /// The global index of the first face of body `b`.
    pub fn face_offset(&self, b: usize) -> u32 {
        self.face_offset.get(b).copied().unwrap_or(0)
    }

    /// The body a global face index belongs to.
    pub fn body_of_face(&self, fid: u32) -> usize {
        self.face_offset.partition_point(|&o| o <= fid).saturating_sub(1)
    }

    /// The body a global CAD vertex index belongs to.
    pub fn body_of_vertex(&self, v: u32) -> usize {
        self.vertex_offset.partition_point(|&o| o <= v).saturating_sub(1)
    }

    /// The global CAD vertex indices of body `b`.
    pub fn body_vertices(&self, b: usize) -> Range<usize> {
        let at = |k: usize| self.vertex_offset.get(k).copied().unwrap_or(0) as usize;
        at(b)..at(b + 1)
    }

    /// The display name of a face reference (qualified by the body id in a multi-body job).
    pub fn ref_label(&self, r: &WireFaceRef) -> String {
        if !self.is_multi() && r.body == 0 {
            return r.face.clone();
        }
        match self.bodies.get(r.body as usize) {
            Some(b) => qualified_name(b.id, &r.face),
            None => format!("body {}::{}", r.body, r.face),
        }
    }

    /// The global name of global face `fid`.
    pub fn face_label(&self, fid: u32) -> String {
        self.geometry.faces.get(fid as usize).map_or_else(|| format!("#{fid}"), |f| f.persistent_name.clone())
    }

    /// The global index of a face reference, if the body and face exist.
    pub fn face_id(&self, r: &WireFaceRef) -> Option<u32> {
        let local = self.names.get(r.body as usize)?.get(r.face.as_str())?;
        Some(self.face_offset(r.body as usize) + local)
    }

    /// The global indices of `refs`, or [`WorkerError::UnknownFace`] naming `owner`.
    pub fn resolve(&self, owner: &str, refs: &[WireFaceRef]) -> Result<Vec<u32>, WorkerError> {
        refs.iter().map(|r| self.face_id(r).ok_or_else(|| WorkerError::UnknownFace { owner: owner.to_string(), face: self.ref_label(r) })).collect()
    }

    /// `(body of a main face, body of a secondary face)` for every face pair of every tie (bad
    /// references are left out; validation reports them).
    pub fn tie_links(&self, ties: &[WireTie]) -> Vec<(usize, usize)> {
        let mut links = BTreeSet::new();
        for tie in ties {
            for m in &tie.main {
                for s in &tie.secondary {
                    links.insert((m.body as usize, s.body as usize));
                }
            }
        }
        links.into_iter().filter(|&(a, b)| a < self.bodies.len() && b < self.bodies.len()).collect()
    }

    /// The pairs of bodies the contact pairs `contacts` put against each other (any face of the
    /// main side with any face of the secondary side), as [`Assembly::tie_links`].
    pub fn contact_links(&self, contacts: &[WireContact]) -> Vec<(usize, usize)> {
        let mut links = BTreeSet::new();
        for contact in contacts {
            for m in &contact.main {
                for s in &contact.secondary {
                    links.insert((m.body as usize, s.body as usize));
                }
            }
        }
        links.into_iter().filter(|&(a, b)| a < self.bodies.len() && b < self.bodies.len()).collect()
    }

    /// `'A'` or `'A', 'B'`: the bodies `group` names.
    pub fn bodies_label(&self, group: &[usize]) -> String {
        let names: Vec<String> = group.iter().map(|&b| format!("'{}'", self.bodies.get(b).map_or("?", |body| body.id))).collect();
        if names.len() == 1 { format!("body {}", names.join(", ")) } else { format!("bodies {}", names.join(", ")) }
    }

    /// Every local mesh size of the job with the faces it refers to: the job-level sizes
    /// (`face_names` on body 0, or `face_refs`), and those of each body with mesh settings of its
    /// own (`face_names` on that body, or `face_refs`).
    pub fn local_sizes<'j>(&self, job: &'j WireJob) -> Vec<(&'j WireLocalMeshSize, Vec<WireFaceRef>)> {
        let mut out: Vec<(&WireLocalMeshSize, Vec<WireFaceRef>)> = job.mesh.local_sizes.iter().map(|l| (l, l.resolved_face_refs())).collect();
        for (b, body) in job.bodies.iter().enumerate() {
            let Some(mesh) = &body.mesh else { continue };
            for l in &mesh.local_sizes {
                let refs = if l.face_refs.is_empty() {
                    l.face_names.iter().map(|n| WireFaceRef { body: b as u32, face: n.clone() }).collect()
                } else {
                    l.face_refs.clone()
                };
                out.push((l, refs));
            }
        }
        out
    }
}

/// One geometry holding every body's triangulation, with global face indices and names.
fn combine(bodies: &[BodyRef<'_>], face_offset: &[u32], vertex_offset: &[u32]) -> WireGeometry {
    let mut out = WireGeometry {
        positions_m: Vec::new(),
        triangles: Vec::new(),
        tri_face: Vec::new(),
        faces: Vec::new(),
        cad_volume_m3: Some(0.0),
        weld_distance_m: bodies.iter().map(|b| b.geometry.weld_distance_m).fold(f64::INFINITY, f64::min),
    };
    for (b, body) in bodies.iter().enumerate() {
        let g = body.geometry;
        let (vo, fo) = (vertex_offset.get(b).copied().unwrap_or(0), face_offset.get(b).copied().unwrap_or(0));
        out.positions_m.extend_from_slice(&g.positions_m);
        out.triangles.extend(g.triangles.iter().map(|t| t.map(|v| v.saturating_add(vo))));
        out.tri_face.extend(g.tri_face.iter().map(|f| f.saturating_add(fo)));
        out.faces.extend(g.faces.iter().map(|f| WireFace { persistent_name: qualified_name(body.id, &f.persistent_name), ..f.clone() }));
        out.cad_volume_m3 = match (out.cad_volume_m3, g.cad_volume_m3) {
            (Some(total), Some(v)) => Some(total + v),
            _ => None,
        };
    }
    if !out.weld_distance_m.is_finite() {
        out.weld_distance_m = 0.0;
    }
    out
}

/// Where each body lives in the merged mesh, with what the results need of it.
#[derive(Debug, Clone)]
pub struct BodyLayout {
    pub ids: Vec<String>,
    pub materials: Vec<WireMaterial>,
    /// 0-based mesh node indices of each body.
    pub node_ranges: Vec<Range<usize>>,
    /// 0-based mesh element indices of each body.
    pub elem_ranges: Vec<Range<usize>>,
    /// The global CAD faces (names qualified by body id in a multi-body job).
    pub faces: Vec<WireFace>,
}

impl BodyLayout {
    pub fn is_multi(&self) -> bool {
        self.ids.len() > 1
    }

    /// The body of mesh element `e` (0-based).
    pub fn body_of_element(&self, e: usize) -> usize {
        self.elem_ranges.partition_point(|r| r.end <= e)
    }

    /// The material of mesh element `e` (0-based).
    pub fn material_of_element(&self, e: usize) -> Option<&WireMaterial> {
        self.materials.get(self.body_of_element(e))
    }

    /// The 0-based body of every cell for `mesh.vtu`, or nothing for a single body.
    pub fn cell_body_ids(&self) -> Vec<i32> {
        if !self.is_multi() {
            return Vec::new();
        }
        let mut out = Vec::new();
        for (b, r) in self.elem_ranges.iter().enumerate() {
            out.extend(std::iter::repeat_n(i32::try_from(b).unwrap_or(i32::MAX), r.len()));
        }
        out
    }
}

/// One input/output slot of [`map_bodies_parallel`]: the item still to map, then its result.
type BodySlot<T, U, E> = (Option<T>, Option<Result<U, E>>);

/// Maps `f` over `items` in parallel (using up to `threads` worker threads) while preserving
/// exact input order, propagating the caller's [`fieldcraft_model::progress::current`] handle, and
/// returning the lowest-index error deterministically.
///
/// Runs directly on the calling thread when `items.len() <= 1 || threads <= 1`.
pub(crate) fn map_bodies_parallel<T, U, E, F>(items: Vec<T>, threads: usize, f: F) -> Result<Vec<U>, E>
where
    T: Send,
    U: Send,
    E: Send,
    F: Fn(T) -> Result<U, E> + Sync,
{
    if items.len() <= 1 || threads <= 1 {
        return items.into_iter().map(f).collect();
    }
    let fc_progress = fieldcraft_model::progress::current();
    let mut slots: Vec<BodySlot<T, U, E>> = items.into_iter().map(|item| (Some(item), None)).collect();
    let f_ref = &f;
    fieldcraft_parallel::with_threads(threads, || {
        fieldcraft_parallel::for_each_mut(&mut slots, |_, (input, output)| {
            if let Some(item) = input.take() {
                *output = Some(fieldcraft_model::progress::scoped(fc_progress.clone(), || f_ref(item)));
            }
        });
    });
    let mut results = Vec::with_capacity(slots.len());
    for (_, output) in slots {
        if let Some(res) = output {
            results.push(res?);
        }
    }
    Ok(results)
}

/// Concatenates the per-body meshes (in body order) into one: body `b`'s nodes, elements and
/// boundary faces follow body `b - 1`'s, and its boundary faces carry global face indices
/// (`face_offsets[b]` + local index). Returns the merged mesh and each body's node and element
/// ranges. One mesh is returned unchanged.
pub fn merge_meshes(meshes: Vec<QualityMesh>, face_offsets: &[u32]) -> Result<Merged, WorkerError> {
    let count = meshes.len();
    let mut iter = meshes.into_iter();
    let Some(mut merged) = iter.next() else {
        return Err(WorkerError::Internal("an assembly with no bodies".into()));
    };
    let mut node_ranges = Vec::with_capacity(count);
    let mut elem_ranges = Vec::with_capacity(count);
    node_ranges.push(0..merged.points.len());
    elem_ranges.push(0..merged.elements.len());
    for (k, mesh) in iter.enumerate() {
        if mesh.kind != merged.kind {
            return Err(WorkerError::invalid_hint(
                Some("mesh"),
                "the bodies of an assembly were meshed with different element orders",
                "Use quadratic (or linear) elements on every body.",
            ));
        }
        let b = k + 1;
        let node_off = u32::try_from(merged.points.len()).map_err(|_| WorkerError::Internal("too many nodes".into()))?;
        let elem_off = u32::try_from(merged.elements.len()).map_err(|_| WorkerError::Internal("too many elements".into()))?;
        let face_off = face_offsets.get(b).copied().unwrap_or(0);
        node_ranges.push(merged.points.len()..merged.points.len() + mesh.points.len());
        elem_ranges.push(merged.elements.len()..merged.elements.len() + mesh.elements.len());
        merged.points.extend_from_slice(&mesh.points);
        merged.elements.extend(mesh.elements.iter().map(|conn| conn.iter().map(|&n| n + node_off).collect::<Vec<u32>>()));
        merged.boundary.extend(mesh.boundary.iter().map(|t| TaggedFace { tet: t.tet + elem_off, opposite: t.opposite, face: t.face + face_off }));
        merged.report = merge_reports(&merged.report, &mesh.report);
    }
    Ok(Merged { mesh: merged, node_ranges, elem_ranges })
}

/// The per-body meshes of an assembly concatenated ([`merge_meshes`]).
pub struct Merged {
    pub mesh: QualityMesh,
    /// Mesh node indices of each body.
    pub node_ranges: Vec<Range<usize>>,
    /// Mesh element indices of each body.
    pub elem_ranges: Vec<Range<usize>>,
}

/// The quality of two meshes taken together (minima, maxima, sums and tet-weighted means).
fn merge_quality(a: &TetQuality, b: &TetQuality) -> TetQuality {
    let tets = a.tets + b.tets;
    let mean = |x: f64, y: f64| if tets > 0 { (x * a.tets as f64 + y * b.tets as f64) / tets as f64 } else { 0.0 };
    TetQuality {
        tets,
        min_dihedral: a.min_dihedral.min(b.min_dihedral),
        max_dihedral: a.max_dihedral.max(b.max_dihedral),
        min_radius_ratio: a.min_radius_ratio.min(b.min_radius_ratio),
        mean_radius_ratio: mean(a.mean_radius_ratio, b.mean_radius_ratio),
        min_scaled_jacobian: a.min_scaled_jacobian.min(b.min_scaled_jacobian),
        mean_scaled_jacobian: mean(a.mean_scaled_jacobian, b.mean_scaled_jacobian),
        slivers: a.slivers + b.slivers,
        inadmissible: a.inadmissible + b.inadmissible,
    }
}

fn merge_reports(a: &QualityReport, b: &QualityReport) -> QualityReport {
    QualityReport {
        input: merge_quality(&a.input, &b.input),
        output: merge_quality(&a.output, &b.output),
        refine: a.refine.iter().chain(&b.refine).cloned().collect(),
        odt_moves: a.odt_moves + b.odt_moves,
        collapsed: a.collapsed + b.collapsed,
        unsnapped: a.unsnapped + b.unsnapped,
        snap_gap: a.snap_gap.max(b.snap_gap),
        improve: a.improve.clone(),
        size: a.size.min(b.size),
        volume: a.volume + b.volume,
        boundary_volume: a.boundary_volume + b.boundary_volume,
        straightened: a.straightened + b.straightened,
        stopped: a.stopped.iter().chain(&b.stopped).cloned().collect(),
        seeds: a.seeds.iter().chain(&b.seeds).cloned().collect(),
    }
}

// ---------------------------------------------------------------- mortar tie analysis (B6 / B8 / B10)

/// Minimum secondary coverage ratio required to consider a tie orientation wholly contained.
const LINEAR_MIN_COVERAGE: f64 = 0.98;
/// Maximum in-plane coordinate reproduction error (relative to local secondary edge length)
/// accepted as preserving linear fields on flat and curved interfaces.
const LINEAR_MAX_TANGENTIAL_ERR_REL: f64 = 0.05;
/// Negligible relative mortar weight threshold (matches FieldCraft's tie assembly).
pub(crate) const MORTAR_NEGLIGIBLE: f64 = 1e-12;

/// One element face prepared for mortar overlap integration.
pub(crate) struct MortarFace {
    /// 1-based node labels in the element face's node order (`tri3` or `tri6`).
    pub nodes: Vec<u32>,
    /// Nodal coordinates in meters.
    pub xyz: Vec<[f64; 3]>,
    /// Outward face area vector.
    pub area_vec: [f64; 3],
    /// Maximum corner-to-corner edge length (m).
    pub max_edge: f64,
    /// Position reach (m): explicit tolerance or half the adjacent element thickness.
    pub reach: f64,
}

/// Summary of one candidate orientation (`main -> secondary`) of a bonded mortar tie, computed
/// with the exact dual-mortar quadrature used by FieldCraft (`fieldcraft_fem::mortar`).
#[derive(Debug, Clone)]
pub(crate) struct MortarTieAnalysis {
    pub held_nodes: usize,
    pub free_nodes: usize,
    pub overlap_area: f64,
    pub coverage_ratio: f64,
    pub mean_gap: f64,
    pub min_pair_gap: f64,
    pub max_tangential_err_rel: f64,
    pub iface_diag: f64,
    pub is_planar: bool,
    /// Every secondary Tri6 lies in one main triangle, and the smaller triangles tile
    /// the same planar patch. The main quadratic trace then restricts exactly to each.
    pub secondary_refines_main: bool,
    /// For every held 1-based secondary node: its eliminated mortar weights `[(main_label, w)]`
    /// purely in terms of main-side 1-based node labels (quadratic mid-side nodes have their
    /// corner terms substituted).
    pub expanded_weights: BTreeMap<u32, Vec<(u32, f64)>>,
}

impl MortarTieAnalysis {
    /// Whether this tie orientation bonds every secondary node on a wholly covered overlap while
    /// preserving linear fields (linear heat conduction and moment-conserving rigid rotations).
    pub(crate) fn preserves_linear(&self) -> bool {
        self.held_nodes > 0
            && self.free_nodes == 0
            && self.coverage_ratio.is_finite()
            && self.coverage_ratio >= LINEAR_MIN_COVERAGE
            && self.max_tangential_err_rel.is_finite()
            && self.max_tangential_err_rel <= LINEAR_MAX_TANGENTIAL_ERR_REL
    }

    /// Whether this tie bridges a genuine physical gap that violates moment equilibrium in a
    /// structural study (where mortar ties equate displacements without a rigid-arm moment
    /// offset). Curved touching meshes have tiny discretization sagitta and return `false`.
    pub(crate) fn has_structural_gap(&self) -> bool {
        if self.held_nodes == 0 || !(self.overlap_area > 0.0 && self.mean_gap.is_finite()) {
            return false;
        }
        if self.is_planar {
            self.mean_gap > (1e-4 * self.iface_diag).max(1e-5)
        } else {
            let uniform_offset = self.min_pair_gap.is_finite() && self.min_pair_gap > 0.5 * self.mean_gap;
            uniform_offset && self.mean_gap > (5e-3 * self.iface_diag).max(2e-4)
        }
    }
}

fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

/// Solve small symmetric positive-definite system `M x = b` (`n <= FACE_NODES`) by Gauss-Jordan
/// elimination with partial pivoting.
fn solve_small_spd(m: &[[f64; FACE_NODES]; FACE_NODES], n: usize, b: [f64; FACE_NODES]) -> Option<[f64; FACE_NODES]> {
    if n == 0 || n > FACE_NODES {
        return None;
    }
    let mut a = *m;
    let mut x = b;
    for c in 0..n {
        let p = (c..n).max_by(|&i, &j| a[i][c].abs().total_cmp(&a[j][c].abs()))?;
        if !a[p][c].is_finite() || a[p][c] == 0.0 {
            return None;
        }
        a.swap(c, p);
        x.swap(c, p);
        for r in 0..n {
            if r != c {
                let factor = a[r][c] / a[c][c];
                let pivot = a[c];
                for (value, coeff) in a[r][c..n].iter_mut().zip(&pivot[c..n]) {
                    *value -= factor * coeff;
                }
                x[r] -= factor * x[c];
            }
        }
    }
    for c in 0..n {
        x[c] /= a[c][c];
    }
    x.iter().take(n).all(|v| v.is_finite()).then_some(x)
}

/// Dual mortar coefficients `A = D M⁻¹` and integrated sub-facet area of a secondary face.
fn dual_coefficients(xs: &[[f64; 3]]) -> Option<([[f64; FACE_NODES]; FACE_NODES], f64)> {
    let n = xs.len();
    if !matches!(n, 3 | 4 | 6 | 8) {
        return None;
    }
    let mirror = reversed(xs);
    let mut mass = [[0.0; FACE_NODES]; FACE_NODES];
    let mut diag = [0.0; FACE_NODES];
    integrate_faces(xs, &mirror, |p| {
        for a in 0..n {
            diag[a] += p.weight * p.multiplier[a];
            for (entry, &shape) in mass[a][..n].iter_mut().zip(&p.multiplier) {
                *entry += p.weight * p.multiplier[a] * shape;
            }
        }
    })?;
    let mut out = [[0.0; FACE_NODES]; FACE_NODES];
    let mut own_area = 0.0;
    for a in 0..n {
        if !(diag[a] > 0.0 && diag[a].is_finite()) {
            return None;
        }
        own_area += diag[a];
        let mut rhs = [0.0; FACE_NODES];
        rhs[a] = diag[a];
        out[a] = solve_small_spd(&mass, n, rhs)?;
    }
    Some((out, own_area))
}

/// Build [`MortarFace`] descriptors for a set of element faces on `qmesh`.
pub(crate) fn build_mortar_faces(qmesh: &QualityMesh, faces: &[ElementFace], position_tolerance_m: Option<f64>) -> Vec<MortarFace> {
    let kind_faces = qmesh.kind.faces();
    let mut out = Vec::with_capacity(faces.len());
    for ef in faces {
        let Some(conn) = (ef.element as usize).checked_sub(1).and_then(|e| qmesh.elements.get(e)) else {
            continue;
        };
        let Some(slots) = (ef.face as usize).checked_sub(1).and_then(|f| kind_faces.get(f)) else {
            continue;
        };
        let mut nodes = Vec::with_capacity(slots.len());
        let mut xyz = Vec::with_capacity(slots.len());
        let mut valid = true;
        for &slot in *slots {
            let Some(&n0) = conn.get(slot) else {
                valid = false;
                break;
            };
            let Some(&p) = qmesh.points.get(n0 as usize) else {
                valid = false;
                break;
            };
            nodes.push(n0 + 1);
            xyz.push(p);
        }
        if !valid || xyz.len() < 3 || conn.len() < 4 {
            continue;
        }
        let Some(area_vec) = face_area_vector(&xyz) else {
            continue;
        };
        let area = norm3(area_vec);
        let max_edge = norm3(sub3(xyz[1], xyz[0])).max(norm3(sub3(xyz[2], xyz[0]))).max(norm3(sub3(xyz[2], xyz[1])));
        let tet_vol = match (
            qmesh.points.get(conn[0] as usize),
            qmesh.points.get(conn[1] as usize),
            qmesh.points.get(conn[2] as usize),
            qmesh.points.get(conn[3] as usize),
        ) {
            (Some(&a), Some(&b), Some(&c), Some(&d)) => {
                let (u, v, w) = (sub3(b, a), sub3(c, a), sub3(d, a));
                let det = u[0] * (v[1] * w[2] - v[2] * w[1]) - u[1] * (v[0] * w[2] - v[2] * w[0]) + u[2] * (v[0] * w[1] - v[1] * w[0]);
                det.abs() / 6.0
            }
            _ => 0.0,
        };
        let thickness = if tet_vol > 0.0 && area > 0.0 { tet_vol / area } else { max_edge };
        let reach = position_tolerance_m.unwrap_or(0.5 * thickness);
        out.push(MortarFace { nodes, xyz, area_vec, max_edge, reach });
    }
    out
}

/// True when all faces in `faces` share one unit normal (within `1e-3` rad) and returns that
/// unit normal.
fn planar_normal(faces: &[MortarFace]) -> Option<[f64; 3]> {
    let mut first: Option<[f64; 3]> = None;
    for f in faces {
        let n = norm3(f.area_vec);
        if !(n > 0.0 && n.is_finite()) {
            return None;
        }
        let u = [f.area_vec[0] / n, f.area_vec[1] / n, f.area_vec[2] / n];
        match first {
            None => first = Some(u),
            Some(n0) if dot3(u, n0) > 0.999_99 => {}
            Some(_) => return None,
        }
    }
    first
}

// Strictly relative to a face's length or area. The regular tie tolerances admit small
// overhangs and curved midsides, neither of which proves inclusion of the trace spaces.
pub(crate) const REFINEMENT_TOL: f64 = 1e-10;

pub(crate) fn straight_triangles_in_one_plane(main: &[MortarFace], secondary: &[MortarFace]) -> bool {
    if secondary.is_empty() {
        return false;
    }
    let Some(origin) = main.first().and_then(|f| f.xyz.first()).copied() else { return false };
    let Some(normal) = planar_normal(main) else { return false };
    [(main, 1.0), (secondary, -1.0)].into_iter().all(|(faces, sign)| {
        let mut seen = BTreeSet::new();
        faces.iter().all(|f| {
            let [a, b, c, ab, bc, ca] = f.xyz.as_slice() else { return false };
            let [i, j, k, ..] = f.nodes.as_slice() else { return false };
            let mut corners = [*i, *j, *k];
            corners.sort_unstable();
            let tol = REFINEMENT_TOL * f.max_edge;
            seen.insert(corners)
                && tol.is_finite()
                && sign * dot3(f.area_vec, normal) > tol * f.max_edge
                && f.xyz.iter().all(|&p| dot3(sub3(p, origin), normal).abs() <= tol)
                && [(a, b, ab), (b, c, bc), (c, a, ca)].into_iter().all(|(p, q, mid)| norm3(sub3(sub3(*mid, *p), sub3(*q, *mid))) <= tol)
        })
    })
}

// Area alone can miss a corner crossing a coarse edge by a thin sliver. Check
// all three signed barycentric coordinates for each fine vertex as well.
fn contains_corners(parent: &MortarFace, child: &MortarFace) -> bool {
    let [a, b, c, ..] = parent.xyz.as_slice() else { return false };
    let area = parent.area_vec;
    child.xyz.iter().take(3).all(|&p| {
        [(*a, *b), (*b, *c), (*c, *a)]
            .into_iter()
            .all(|(v, w)| fieldcraft_fem::mortar::area_vector(&[v, w, p]).is_some_and(|x| dot3(x, area) >= -REFINEMENT_TOL * dot3(area, area)))
    })
}

/// Analyze one candidate orientation (`main_faces -> secondary_faces`) of a mortar tie.
pub(crate) fn analyze_mortar_tie(
    qmesh: &QualityMesh,
    main_faces: &[ElementFace],
    secondary_faces: &[ElementFace],
    secondary_nodes: &BTreeSet<u32>,
    position_tolerance_m: Option<f64>,
) -> MortarTieAnalysis {
    let main = build_mortar_faces(qmesh, main_faces, position_tolerance_m);
    let secondary = build_mortar_faces(qmesh, secondary_faces, position_tolerance_m);

    let is_planar = match (planar_normal(&main), planar_normal(&secondary)) {
        (Some(nm), Some(ns)) => dot3(nm, ns).abs() > 0.999_99,
        _ => false,
    };
    let mut nested = is_planar
        && qmesh.kind == fieldcraft_model::ElementKind::Tet10
        && secondary.len() > main.len()
        && main.len() == main_faces.len()
        && secondary.len() == secondary_faces.len()
        && straight_triangles_in_one_plane(&main, &secondary);
    let mut covered = if nested { vec![0.0; main.len()] } else { Vec::new() };

    let boxes: Vec<Aabb> = main.iter().map(|f| bounds(&f.xyz, f.reach)).collect();
    let grid = Grid::new(&boxes, 4 * boxes.len() + 64);
    let mut candidates = Vec::new();

    let mut held: BTreeMap<u32, BTreeMap<u32, f64>> = BTreeMap::new();
    let mut mid_sides: BTreeMap<u32, (u32, u32, usize)> = BTreeMap::new();
    let mut node_normals: BTreeMap<u32, [f64; 3]> = BTreeMap::new();
    let mut node_max_edge: BTreeMap<u32, f64> = BTreeMap::new();

    let mut secondary_area = 0.0_f64;
    let mut overlap_area = 0.0_f64;
    let mut weighted_gap_sum = 0.0_f64;
    let mut min_pair_gap = f64::INFINITY;

    for sf in &secondary {
        let Some((coefficients, own_area)) = dual_coefficients(&sf.xyz) else {
            nested = false;
            continue;
        };
        secondary_area += own_area;
        for &n in &sf.nodes {
            let acc = node_normals.entry(n).or_insert([0.0; 3]);
            for (component, area) in acc.iter_mut().zip(sf.area_vec) {
                *component += area;
            }
            let edge = node_max_edge.entry(n).or_insert(0.0);
            *edge = edge.max(sf.max_edge);
        }
        if sf.nodes.len() > 4 {
            let c = sf.nodes.len() / 2;
            for k in 0..c {
                if let (Some(&m), Some(&a), Some(&b)) = (sf.nodes.get(c + k), sf.nodes.get(k), sf.nodes.get((k + 1) % c)) {
                    mid_sides.entry(m).or_insert((a.min(b), a.max(b), sf.nodes.len()));
                }
            }
        }
        grid.candidates_in(&bounds(&sf.xyz, 0.0), &mut candidates);
        let mut has_parent = false;
        for &cand in &candidates {
            let Some(mf) = main.get(cand as usize) else {
                continue;
            };
            if mf.nodes.iter().any(|n| sf.nodes.contains(n)) {
                continue;
            }
            let (ns, nm) = (sf.nodes.len().min(FACE_NODES), mf.nodes.len().min(FACE_NODES));
            let mut local = [[0.0; FACE_NODES]; FACE_NODES];
            let (mut area, mut gap) = (0.0, 0.0);
            integrate_faces(&sf.xyz, &mf.xyz, |p| {
                area += p.weight;
                gap += p.weight * p.gap().abs();
                for a in 0..ns {
                    let psi: f64 = (0..ns).map(|b| coefficients[a][b] * p.multiplier[b]).sum();
                    for (entry, &shape) in local[a][..nm].iter_mut().zip(&p.main) {
                        *entry += p.weight * psi * shape;
                    }
                }
            });
            if !area.is_finite() || area <= 0.0 || !gap.is_finite() || gap / area > mf.reach {
                continue;
            }
            let pair_gap = gap / area;
            // Reuse the mortar overlaps. Splitting one secondary triangle across two
            // main triangles fails even if the total coverage of the patch is 100%.
            if nested && area > REFINEMENT_TOL * own_area {
                nested = !has_parent && (area / own_area - 1.0).abs() <= REFINEMENT_TOL && contains_corners(mf, sf);
                has_parent = true;
                if let Some(total) = covered.get_mut(cand as usize) {
                    *total += area;
                } else {
                    nested = false;
                }
            }
            overlap_area += area;
            weighted_gap_sum += gap;
            min_pair_gap = min_pair_gap.min(pair_gap);
            for (a, &s_label) in sf.nodes.iter().enumerate() {
                let row = held.entry(s_label).or_default();
                for (j, &m_label) in mf.nodes.iter().enumerate() {
                    *row.entry(m_label).or_insert(0.0) += local[a][j];
                }
            }
        }
        nested &= has_parent;
    }

    // Normalize raw main-side mortar weights per held secondary node.
    let mut raw_main_weights: BTreeMap<u32, Vec<(u32, f64)>> = BTreeMap::new();
    for (&s_label, row) in &held {
        let total: f64 = row.values().sum();
        if !(total.abs() > 0.0 && total.is_finite()) {
            continue;
        }
        let terms: Vec<(u32, f64)> = row.iter().map(|(&m, &w)| (m, w / total)).filter(|(_, w)| w.abs() > MORTAR_NEGLIGIBLE).collect();
        if !terms.is_empty() {
            raw_main_weights.insert(s_label, terms);
        }
    }

    // Expand quadratic mid-side rows so every held secondary node is expressed directly in terms
    // of main-side node labels (substituting corner nodes' weights).
    let mut expanded_weights: BTreeMap<u32, Vec<(u32, f64)>> = BTreeMap::new();
    for (&s_label, raw) in &raw_main_weights {
        if let Some(&(c1, c2, count)) = mid_sides.get(&s_label) {
            let a = alpha(count);
            let scale = 1.0 - 2.0 * a;
            let mut merged: BTreeMap<u32, f64> = BTreeMap::new();
            for &(m, w) in raw {
                *merged.entry(m).or_insert(0.0) += scale * w;
            }
            for corner in [c1, c2] {
                if let Some(corner_terms) = raw_main_weights.get(&corner) {
                    for &(m, w) in corner_terms {
                        *merged.entry(m).or_insert(0.0) += a * w;
                    }
                } else {
                    *merged.entry(corner).or_insert(0.0) += a;
                }
            }
            let terms: Vec<(u32, f64)> = merged.into_iter().filter(|(_, w)| w.abs() > MORTAR_NEGLIGIBLE).collect();
            expanded_weights.insert(s_label, terms);
        } else {
            expanded_weights.insert(s_label, raw.clone());
        }
    }

    // Measure bounding box diagonal of held secondary nodes and linear coordinate reproduction
    // error `x_s - Σ W_sJ x_J` projected into the interface tangent plane.
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    let mut max_tangential_err_rel = 0.0_f64;
    for (&s_label, terms) in &expanded_weights {
        let Some(&p_s) = (s_label as usize).checked_sub(1).and_then(|i| qmesh.points.get(i)) else {
            nested = false;
            continue;
        };
        for k in 0..3 {
            lo[k] = lo[k].min(p_s[k]);
            hi[k] = hi[k].max(p_s[k]);
        }
        let mut p_interp = [0.0_f64; 3];
        for &(m_label, w) in terms {
            if let Some(&p_m) = (m_label as usize).checked_sub(1).and_then(|i| qmesh.points.get(i)) {
                for (acc, &pm) in p_interp.iter_mut().zip(&p_m) {
                    *acc += w * pm;
                }
            }
        }
        let err = sub3(p_s, p_interp);
        let tan_err = if let Some(&n_vec) = node_normals.get(&s_label) {
            let n_len = norm3(n_vec);
            if n_len > 0.0 && n_len.is_finite() {
                let n_hat = [n_vec[0] / n_len, n_vec[1] / n_len, n_vec[2] / n_len];
                let e_perp = dot3(err, n_hat);
                norm3([err[0] - e_perp * n_hat[0], err[1] - e_perp * n_hat[1], err[2] - e_perp * n_hat[2]])
            } else {
                norm3(err)
            }
        } else {
            norm3(err)
        };
        let h_s = node_max_edge.get(&s_label).copied().unwrap_or(1.0).max(1e-9);
        // Require accurate coordinate transfer for every row, including the normal
        // component. Test individually because max silently discards NaN.
        nested &= norm3(err) <= 1e-9 * h_s;
        max_tangential_err_rel = max_tangential_err_rel.max(tan_err / h_s);
    }

    let secondary_nodes_total = secondary_nodes.len();
    let held_nodes = secondary_nodes.iter().filter(|n| expanded_weights.contains_key(n)).count();
    let free_nodes = secondary_nodes_total.saturating_sub(held_nodes);
    let coverage_ratio = if secondary_area > 0.0 { overlap_area / secondary_area } else { 0.0 };
    let mean_gap = if overlap_area > 0.0 { weighted_gap_sum / overlap_area } else { 0.0 };
    let iface_diag = if lo[0].is_finite() && hi[0].is_finite() { norm3(sub3(hi, lo)).max(1e-9) } else { 1e-9 };

    MortarTieAnalysis {
        held_nodes,
        free_nodes,
        overlap_area,
        coverage_ratio,
        mean_gap,
        min_pair_gap,
        max_tangential_err_rel,
        iface_diag,
        is_planar,
        secondary_refines_main: nested
            && free_nodes == 0
            && covered.len() == main.len()
            && expanded_weights.len() == secondary_nodes.len()
            && (coverage_ratio - 1.0).abs() <= REFINEMENT_TOL
            && covered.iter().zip(&main).all(|(a, f)| (a / norm3(f.area_vec) - 1.0).abs() <= REFINEMENT_TOL),
        expanded_weights,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fx_sim_wire::WireBody;

    fn two_box_job() -> WireJob {
        let mut job = crate::axial_bar_job();
        let a = crate::build_box_geometry_mm(10.0, 10.0, 10.0);
        let b = crate::translate_geometry(crate::build_box_geometry_mm(10.0, 10.0, 10.0), [0.01, 0.0, 0.0]);
        job.bodies = vec![
            WireBody { id: "A".into(), geometry: a, material: crate::steel(), mesh: None, shell: None },
            WireBody { id: "B".into(), geometry: b, material: crate::steel(), mesh: None, shell: None },
        ];
        job
    }

    #[test]
    fn faces_are_numbered_globally_and_named_by_body() {
        let job = two_box_job();
        let asm = Assembly::new(&job);
        assert!(asm.is_multi());
        assert_eq!(asm.geometry.faces.len(), 12);
        assert_eq!(asm.geometry.faces[0].persistent_name, "A::X_MIN");
        assert_eq!(asm.geometry.faces[7].persistent_name, "B::X_MAX");
        assert_eq!(asm.face_id(&WireFaceRef { body: 1, face: "X_MAX".into() }), Some(7));
        assert_eq!(asm.body_of_face(5), 0);
        assert_eq!(asm.body_of_face(6), 1);
        assert_eq!(asm.body_of_vertex(7), 0);
        assert_eq!(asm.body_of_vertex(8), 1);
        assert_eq!(asm.body_vertices(1), 8..16);
        assert!(asm.geometry.triangles.iter().skip(12).flatten().all(|&v| v >= 8));
        assert!(asm.geometry.tri_face.iter().skip(12).all(|&f| f >= 6));
        let bad = asm.resolve("Glue", &[WireFaceRef { body: 2, face: "X_MIN".into() }]).err().map(|e| e.to_wire());
        assert_eq!(bad.map(|w| (w.code, w.owner)), Some((fx_sim_wire::WireErrorCode::UnknownFace, Some("Glue".into()))));
        let cad = asm.geometry.cad_volume_m3.unwrap_or(0.0);
        assert!((cad - 2e-6).abs() < 1e-15, "{cad}");
    }

    #[test]
    fn a_single_body_job_borrows_its_geometry_with_bare_names() {
        let job = crate::axial_bar_job();
        let asm = Assembly::new(&job);
        assert!(!asm.is_multi());
        assert!(matches!(asm.geometry, Cow::Borrowed(_)));
        assert_eq!(asm.bodies[0].id, SINGLE_BODY_ID);
        assert_eq!(asm.ref_label(&WireFaceRef { body: 0, face: "X_MIN".into() }), "X_MIN");
    }

    #[test]
    fn merged_meshes_keep_disjoint_ranges() {
        let job = two_box_job();
        let meshes: Vec<QualityMesh> = job
            .bodies
            .iter()
            .map(|b| {
                let mut one = job.clone();
                one.bodies.clear();
                one.geometry = b.geometry.clone();
                crate::tests::mesh_only(&one)
            })
            .collect();
        let (n0, e0) = (meshes[0].points.len(), meshes[0].elements.len());
        let total_e = e0 + meshes[1].elements.len();
        let Merged { mesh: merged, node_ranges: nodes, elem_ranges: elems } = merge_meshes(meshes, &[0, 6, 12]).expect("merges");
        assert_eq!(nodes[0], 0..n0);
        assert_eq!(nodes[1].start, n0);
        assert_eq!(elems[1], e0..total_e);
        assert_eq!(merged.elements.len(), total_e);
        assert_eq!(merged.report.output.tets, total_e);
        // No element of body 1 uses a node of body 0, and body 1's faces are numbered 6..12.
        assert!(merged.elements[e0..].iter().flatten().all(|&n| n as usize >= n0));
        assert!(merged.boundary.iter().filter(|t| t.tet as usize >= e0).all(|t| (6..12).contains(&t.face)));
        assert!((merged.report.volume - 2e-6).abs() < 1e-12);
    }

    #[test]
    fn map_bodies_parallel_preserves_order_and_is_bit_identical() {
        let empty: Vec<usize> = Vec::new();
        assert_eq!(map_bodies_parallel(empty, 4, Ok::<usize, usize>).expect("empty"), Vec::<usize>::new());
        assert_eq!(map_bodies_parallel(vec![42usize], 4, |x| Ok::<usize, usize>(x * 2)).expect("single"), vec![84]);

        let work = |i: usize| -> Result<f64, usize> {
            // Earlier items intentionally do more work so parallel completion order differs from input order.
            let reps = (12usize.saturating_sub(i)) * 500;
            let mut acc = (i as f64 + 1.0) * 0.314_159_265_358_979;
            for k in 0..reps {
                acc = (acc * 1.000_000_1 + (k as f64) * 1e-9).sin();
            }
            Ok(acc)
        };
        let seq = map_bodies_parallel((0..12).collect(), 1, work).expect("1 thread");
        let par = map_bodies_parallel((0..12).collect(), 4, work).expect("4 threads");
        assert_eq!(seq.len(), par.len());
        for (idx, (a, b)) in seq.iter().zip(&par).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "mismatch at body {idx}");
        }

        // Also verify bit-identical multi-body meshing across 1 vs 4 threads.
        let job = two_box_job();
        let make_inputs = || {
            job.bodies
                .iter()
                .map(|b| {
                    let mut one = job.clone();
                    one.bodies.clear();
                    one.geometry = b.geometry.clone();
                    one
                })
                .collect::<Vec<_>>()
        };
        let meshes_1 = map_bodies_parallel(make_inputs(), 1, |one| Ok::<QualityMesh, WorkerError>(crate::tests::mesh_only(&one))).expect("1t");
        let meshes_4 = map_bodies_parallel(make_inputs(), 4, |one| Ok::<QualityMesh, WorkerError>(crate::tests::mesh_only(&one))).expect("4t");
        assert_eq!(meshes_1.len(), meshes_4.len());
        for (b, (m1, m4)) in meshes_1.iter().zip(&meshes_4).enumerate() {
            assert_eq!(m1.points, m4.points, "body {b} points");
            assert_eq!(m1.elements, m4.elements, "body {b} elements");
            assert_eq!(m1.report.volume.to_bits(), m4.report.volume.to_bits(), "body {b} volume");
        }
    }

    #[test]
    fn map_bodies_parallel_returns_lowest_index_error_deterministically() {
        let failing = |i: usize| -> Result<usize, usize> {
            // Make index 2 finish slower than indices 5 and 7 so thread scheduling would race.
            if i == 2 {
                let mut acc = 0.0_f64;
                for k in 0..50_000 {
                    acc += (k as f64).sin();
                }
                std::hint::black_box(acc);
                return Err(2);
            }
            if i == 5 || i == 7 {
                return Err(i);
            }
            Ok(i * 10)
        };
        for _ in 0..8 {
            assert_eq!(map_bodies_parallel((0..10).collect(), 1, failing), Err(2));
            assert_eq!(map_bodies_parallel((0..10).collect(), 4, failing), Err(2));
        }
    }

    #[test]
    fn map_bodies_parallel_propagates_progress_handle() {
        let progress = fieldcraft_model::progress::Progress::new();
        progress.cancel();
        let res = fieldcraft_model::progress::scoped(Some(progress), || {
            map_bodies_parallel((0..6).collect(), 4, |i| {
                fieldcraft_model::progress::check().map_err(|_| i)?;
                Ok(i)
            })
        });
        assert_eq!(res, Err(0));
    }

    fn face_group(qmesh: &QualityMesh, fid: u32) -> (Vec<ElementFace>, BTreeSet<u32>) {
        let kind_faces = qmesh.kind.faces();
        let mut faces = Vec::new();
        let mut nodes = BTreeSet::new();
        for b in &qmesh.boundary {
            if b.face != fid {
                continue;
            }
            let Some(ef_num) = b.element_face() else { continue };
            faces.push(ElementFace { element: b.tet + 1, face: ef_num });
            if let (Some(conn), Some(slots)) = (qmesh.elements.get(b.tet as usize), kind_faces.get((ef_num as usize).wrapping_sub(1))) {
                for &s in *slots {
                    if let Some(&n0) = conn.get(s) {
                        nodes.insert(n0 + 1);
                    }
                }
            }
        }
        (faces, nodes)
    }

    fn merged_pair(size0_mm: [f64; 3], off0_m: [f64; 3], h0: f64, size1_mm: [f64; 3], off1_m: [f64; 3], h1: f64) -> (QualityMesh, u32, u32) {
        let g0 = crate::translate_geometry(crate::build_box_geometry_mm(size0_mm[0], size0_mm[1], size0_mm[2]), off0_m);
        let g1 = crate::translate_geometry(crate::build_box_geometry_mm(size1_mm[0], size1_mm[1], size1_mm[2]), off1_m);
        let mut j0 = crate::axial_bar_job();
        j0.bodies.clear();
        j0.geometry = g0;
        j0.mesh = crate::oracles::mesh(h0);
        let mut j1 = crate::axial_bar_job();
        j1.bodies.clear();
        j1.geometry = g1;
        j1.mesh = crate::oracles::mesh(h1);
        let m0 = crate::tests::mesh_only(&j0);
        let m1 = crate::tests::mesh_only(&j1);
        let mut job = crate::axial_bar_job();
        job.bodies = vec![
            WireBody { id: "A".into(), geometry: j0.geometry, material: crate::steel(), mesh: None, shell: None },
            WireBody { id: "B".into(), geometry: j1.geometry, material: crate::steel(), mesh: None, shell: None },
        ];
        let asm = Assembly::new(&job);
        let merged = merge_meshes(vec![m0, m1], &[asm.face_offset(0), asm.face_offset(1), asm.face_offset(2)]).expect("merge");
        let f0 = asm.face_id(&WireFaceRef { body: 0, face: "Y_MAX".into() }).expect("A::Y_MAX");
        let f1 = asm.face_id(&WireFaceRef { body: 1, face: "Y_MIN".into() }).expect("B::Y_MIN");
        (merged.mesh, f0, f1)
    }

    // Match the 40 mm flexible support and 160 mm beam in the CAD bending check.
    // For a matching control reflect the support, retaining distinct node labels.
    fn flexure_patch(sizes: [f64; 2], matching: bool) -> QualityMesh {
        let mesh = |length_mm, offset, h| {
            let mut job = crate::axial_bar_job();
            job.geometry = crate::translate_geometry(crate::build_box_geometry_mm(length_mm, 10.0, 6.0), [offset, 0.0, 0.0]);
            job.mesh = crate::oracles::mesh(h);
            crate::tests::mesh_only(&job)
        };
        let support = mesh(40.0, 0.0, sizes[0]);
        let beam = if matching {
            let mut copy = support.clone();
            for p in &mut copy.points {
                p[0] = 0.080 - p[0];
            }
            // Restore positive orientation by exchanging corners 0 and 1 and their incident midsides.
            for tet in &mut copy.elements {
                tet.swap(0, 1);
                tet.swap(5, 6);
                tet.swap(7, 8);
            }
            for b in &mut copy.boundary {
                b.opposite = [1, 0, 2, 3][usize::from(b.opposite)];
                if b.face < 2 {
                    b.face = 1 - b.face; // X_MIN and X_MAX
                }
            }
            copy
        } else {
            mesh(160.0, 0.040, sizes[1])
        };
        merge_meshes(vec![support, beam], &[0, 6, 12]).unwrap().mesh
    }

    // Integrate N_i t on each straight Tri6 analytically using barycentric monomials.
    // Uniform t gives 1 N. Linear t = M (z - h/2) / I gives zero force and M = 10 N × 160 mm.
    fn patch_forces(mesh: &QualityMesh, faces: &[ElementFace], bending: bool) -> BTreeMap<u32, f64> {
        let mut forces = BTreeMap::new();
        for face in faces {
            let tet = &mesh.elements[face.element as usize - 1];
            let slots = mesh.kind.faces()[usize::from(face.face) - 1];
            assert_eq!(slots.len(), 6);
            let nodes = std::array::from_fn::<_, 6, _>(|i| tet[slots[i]]);
            let p = nodes.map(|n| mesh.points[n as usize]);
            let area = 0.5 * ((p[1][1] - p[0][1]) * (p[2][2] - p[0][2]) - (p[2][1] - p[0][1]) * (p[1][2] - p[0][2])).abs();
            let t = [0, 1, 2].map(|i| if bending { 1.6 * (p[i][2] - 0.003) / 1.8e-10 } else { 1.0 / 6e-5 });
            for i in 0..3 {
                let (j, k) = ((i + 1) % 3, (i + 2) % 3);
                for (mid, (a, b)) in p[i + 3].into_iter().zip(p[i].into_iter().zip(p[j])) {
                    assert!((mid - 0.5 * (a + b)).abs() < 1e-12);
                }
                *forces.entry(nodes[i] + 1).or_default() += area * (2.0 * t[i] - t[j] - t[k]) / 60.0;
                *forces.entry(nodes[i + 3] + 1).or_default() += area * (2.0 * t[i] + 2.0 * t[j] + t[k]) / 15.0;
            }
        }
        forces
    }

    #[test]
    fn refinement_requires_straight_opposing_faces_on_one_plane() {
        let mesh = flexure_patch([0.004, 0.004], true);
        let mut main = build_mortar_faces(&mesh, &face_group(&mesh, 1).0, None);
        let faces = face_group(&mesh, 6).0;
        let mut secondary = build_mortar_faces(&mesh, &faces, None);
        assert!(straight_triangles_in_one_plane(&main, &secondary));
        assert!(!straight_triangles_in_one_plane(&main, &[]));
        let repeated = build_mortar_faces(&mesh, &[faces[0], faces[0]], None);
        assert!(!straight_triangles_in_one_plane(&main, &repeated));
        assert!(!straight_triangles_in_one_plane(&main, &main));
        main[0].xyz[3][1] += 1e-7;
        assert!(!straight_triangles_in_one_plane(&main, &secondary));
        main[0].xyz[3][1] -= 1e-7;
        secondary[0].xyz[3][1] += 1e-7; // displaced midside, still planar
        assert!(!straight_triangles_in_one_plane(&main, &secondary));
        secondary[0].xyz[3][1] -= 1e-7;
        for face in &mut secondary {
            for p in &mut face.xyz {
                p[0] += 1e-8; // much less than the structural gap tolerance
            }
        }
        assert!(!straight_triangles_in_one_plane(&main, &secondary));
    }

    #[test]
    fn an_almost_contained_child_can_cross_a_coarse_edge() {
        let mesh = flexure_patch([0.004, 0.004], true);
        let main = build_mortar_faces(&mesh, &face_group(&mesh, 1).0, None);
        let (parent, mut child) = (&main[0], build_mortar_faces(&mesh, &face_group(&mesh, 6).0, None).remove(0));
        child.xyz[..3].copy_from_slice(&parent.xyz[3..6]);
        assert!(contains_corners(parent, &child));
        // Move one vertex just across its edge. The fraction outside scales as the square of this shift.
        let [mid, opposite] = [parent.xyz[3], parent.xyz[2]];
        child.xyz[0] = std::array::from_fn(|i| mid[i] + 1e-7 * (mid[i] - opposite[i]));
        assert!(!contains_corners(parent, &child));
    }

    #[test]
    fn mortar_tie_transfers_uniform_and_bending_tractions() {
        // Algebraic checks on the worker's mortar analysis, before solving or recovering stresses.
        // Allow for roundoff and the 1e-12 coefficient cutoff when accumulating many rows.
        const TOL: f64 = 1e-9;
        for (sizes, matching) in [([0.004, 0.004], true), ([0.004, 0.005], false), ([0.0025, 0.0035], false)] {
            let mesh = flexure_patch(sizes, matching);
            let sides = [face_group(&mesh, 1), face_group(&mesh, 6)]; // support X_MAX, beam X_MIN
            // Compare coordinates grouped by triangle, ignoring body labels and winding.
            // Equal counts alone miss distinct diagonals. Round to a picometre for reflection.
            let triangles = sides.each_ref().map(|(faces, _)| {
                let mut patch = Vec::new();
                for face in faces {
                    let tet = &mesh.elements[face.element as usize - 1];
                    let slots = mesh.kind.faces()[usize::from(face.face) - 1];
                    let mut xyz = std::array::from_fn::<_, 6, _>(|i| mesh.points[tet[slots[i]] as usize].map(|x| (x * 1e12).round() as i64));
                    xyz.sort_unstable();
                    patch.push(xyz);
                }
                patch.sort_unstable();
                patch
            });
            eprintln!("mortar sizes={sizes:?}, nodes={:?}", sides.each_ref().map(|s| s.1.len()));
            assert_eq!(triangles[0] == triangles[1], matching, "sizes={sizes:?}");
            for main in 0..2 {
                let (mf, mn) = &sides[main];
                let (sf, sn) = &sides[1 - main];
                let tie = analyze_mortar_tie(&mesh, mf, sf, sn, None);
                assert!(!tie.secondary_refines_main, "matching or crossing triangulations are not a strict refinement");
                assert!(tie.preserves_linear() && !tie.has_structural_gap());
                assert!(tie.max_tangential_err_rel < TOL && (tie.coverage_ratio - 1.0).abs() < TOL);
                let point = |label: u32| mesh.points[label as usize - 1];
                for bending in [false, true] {
                    let direct = patch_forces(&mesh, mf, bending);
                    let secondary = patch_forces(&mesh, sf, bending);
                    // u_s = W u_m implies f_m = Wᵀ f_s by virtual work.
                    let mut transferred: BTreeMap<u32, f64> = mn.iter().map(|&n| (n, 0.0)).collect();
                    for (&s, &f) in &secondary {
                        let row = &tie.expanded_weights[&s];
                        assert!((row.iter().map(|&(_, w)| w).sum::<f64>() - 1.0).abs() < TOL);
                        for &(m, w) in row {
                            *transferred.get_mut(&m).unwrap() += w * f;
                        }
                    }
                    let residual = |n: u32| transferred[&n] - direct[&n];
                    let scale = direct.values().map(|f| f.abs()).sum::<f64>();
                    let l1 = mn.iter().map(|&n| residual(n).abs()).sum::<f64>() / scale;
                    let df = mn.iter().map(|&n| residual(n)).sum::<f64>();
                    let dm = mn.iter().map(|&n| (point(n)[2] - 0.003) * residual(n)).sum::<f64>();
                    let case = format!("matching={matching}, sizes={sizes:?}, main={main}, bending={bending}");
                    eprintln!("mortar {case}: ΔFx={df:e} N, ΔMy={dm:e} Nm, relative nodal L1={l1:e}");
                    let (force, moment) = if bending { (0.0, 1.6) } else { (1.0, 0.0) };
                    for forces in [&direct, &secondary, &transferred] {
                        let fx = forces.values().sum::<f64>();
                        let my = forces.iter().map(|(&n, f)| (point(n)[2] - 0.003) * f).sum::<f64>();
                        let mz = forces.iter().map(|(&n, f)| (0.005 - point(n)[1]) * f).sum::<f64>();
                        assert!((fx - force).abs() < TOL * scale, "{case}: Fx={fx}");
                        assert!((my - moment).abs() < TOL * scale * 0.003 && mz.abs() < TOL * scale * 0.005, "{case}: My={my}, Mz={mz}");
                    }
                    // Reproducing rotations guarantees the moment, not every nodal force under a
                    // traction gradient on different meshes. Report that residual independently.
                    assert!(l1.is_finite());
                    if matching || !bending {
                        assert!(l1 < TOL, "{case}: relative nodal L1={l1}");
                    }
                }
            }
        }
    }

    #[test]
    fn mortar_tie_analysis_distinguishes_clean_overhang_mutual_and_gap() {
        // 1. Coincident non-matching faces (4 mm / 5 mm): both directions preserve linear fields.
        let (qmesh, f0, f1) = merged_pair([50.0, 10.0, 10.0], [0.0; 3], 0.004, [50.0, 10.0, 10.0], [0.0, 0.01, 0.0], 0.005);
        let (faces0, nodes0) = face_group(&qmesh, f0);
        let (faces1, nodes1) = face_group(&qmesh, f1);
        let fwd = analyze_mortar_tie(&qmesh, &faces1, &faces0, &nodes0, None);
        let rev = analyze_mortar_tie(&qmesh, &faces0, &faces1, &nodes1, None);
        assert!(fwd.preserves_linear() && !fwd.has_structural_gap(), "{fwd:?}");
        assert!(rev.preserves_linear() && !rev.has_structural_gap(), "{rev:?}");
        assert!(fwd.max_tangential_err_rel < 1e-9 && rev.max_tangential_err_rel < 1e-9);

        // 2. One-sided overhang (50x10x14 vs 50x10x10): only smaller-as-secondary preserves linear.
        let (qmesh, f0, f1) = merged_pair([50.0, 10.0, 14.0], [0.0; 3], 0.008, [50.0, 10.0, 10.0], [0.0, 0.01, 0.0], 0.008);
        let (faces0, nodes0) = face_group(&qmesh, f0);
        let (faces1, nodes1) = face_group(&qmesh, f1);
        let larger_sec = analyze_mortar_tie(&qmesh, &faces1, &faces0, &nodes0, None);
        let smaller_sec = analyze_mortar_tie(&qmesh, &faces0, &faces1, &nodes1, None);
        assert!(!larger_sec.preserves_linear(), "overhanging secondary must not pass: {larger_sec:?}");
        assert!(smaller_sec.preserves_linear(), "wholly-covered secondary must pass: {smaller_sec:?}");
        assert!(!larger_sec.secondary_refines_main && !smaller_sec.secondary_refines_main);

        // 3. Mutual partial overhang (Body A overhangs in z, Body B overhangs in x): neither passes.
        let (qmesh, f0, f1) = merged_pair([40.0, 10.0, 14.0], [0.0; 3], 0.006, [40.0, 10.0, 10.0], [0.01, 0.01, 0.0], 0.006);
        let (faces0, nodes0) = face_group(&qmesh, f0);
        let (faces1, nodes1) = face_group(&qmesh, f1);
        let a_sec = analyze_mortar_tie(&qmesh, &faces1, &faces0, &nodes0, None);
        let b_sec = analyze_mortar_tie(&qmesh, &faces0, &faces1, &nodes1, None);
        assert!(a_sec.held_nodes > 0 && !a_sec.preserves_linear(), "{a_sec:?}");
        assert!(b_sec.held_nodes > 0 && !b_sec.preserves_linear(), "{b_sec:?}");

        // 4. Planar 1 mm gap bridged by 2 mm position tolerance: flagged as structural gap.
        let (qmesh, f0, f1) = merged_pair([50.0, 10.0, 10.0], [0.0; 3], 0.005, [50.0, 10.0, 10.0], [0.0, 0.011, 0.0], 0.005);
        let (faces0, nodes0) = face_group(&qmesh, f0);
        let (faces1, _) = face_group(&qmesh, f1);
        let gap = analyze_mortar_tie(&qmesh, &faces1, &faces0, &nodes0, Some(0.002));
        assert!(gap.is_planar && gap.has_structural_gap(), "{gap:?}");
        assert!((gap.mean_gap - 0.001).abs() < 1e-6, "mean_gap={}", gap.mean_gap);
    }
}
