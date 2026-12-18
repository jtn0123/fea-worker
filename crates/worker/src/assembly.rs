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

use fieldcraft_mesh::tet::{QualityMesh, QualityReport, TaggedFace, TetQuality};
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
}
