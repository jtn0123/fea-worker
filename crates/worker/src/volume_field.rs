//! Phase 5C volumetric section-cut field (`results/volume_field.bin`, `FXVF` v1).
//!
//! SolidCraft cuts the part with a plane and contours the cut, so it needs the whole volume, not
//! only the exterior surface. The worker writes the linear corner tetrahedra of the solid mesh:
//! the four corner nodes of every Tet10 (or Tet4) element, renumbered compactly `0..n` in sorted
//! mesh node (solver label) order, with the nodal displacements and nodal scalar fields of the
//! solve. Mid-side nodes are left out; a planar cut through linear tetrahedra is exact to draw and
//! keeps the blob small.
//!
//! The field is skipped (with a warning) when the corner nodes or elements exceed
//! [`MAX_VOLUME_NODES`] / [`MAX_VOLUME_TETS`].

#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unimplemented, clippy::todo, clippy::unreachable)]
#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use fieldcraft_mesh::tet::QualityMesh;
use fx_sim_wire::{MAX_VOLUME_NODES, MAX_VOLUME_TETS, WireVolumeField, WireVolumeScalar};

use crate::{label_index, vec3_norm};

/// File name of the volumetric section-cut field inside `results/`.
pub const VOLUME_FIELD_FILE: &str = "volume_field.bin";

/// Nodal von Mises stress field name (Pa), shared with the surface field.
pub const VON_MISES: &str = "von_mises_avg";
/// Nodal displacement magnitude field name (m), shared with the surface field.
pub const DISP_MAG: &str = "disp_mag";

/// The compact corner-node layout of a solid mesh: which mesh nodes are tetrahedron corners
/// (sorted) and each element's four corners as indices into that list.
struct CornerLayout {
    /// 0-based mesh node of each volume field node, ascending.
    mesh_node: Vec<u32>,
    tet_corners: Vec<[u32; 4]>,
}

impl CornerLayout {
    /// `None` when an element has fewer than four nodes or a limit is exceeded.
    fn new(qmesh: &QualityMesh) -> Result<Self, String> {
        if qmesh.elements.len() > MAX_VOLUME_TETS {
            return Err(format!("{} elements (limit {MAX_VOLUME_TETS})", qmesh.elements.len()));
        }
        let mut index: BTreeMap<u32, u32> = BTreeMap::new();
        for conn in &qmesh.elements {
            for &n in conn.get(..4).ok_or("an element has fewer than four nodes")? {
                index.entry(n).or_insert(0);
            }
        }
        if index.len() > MAX_VOLUME_NODES {
            return Err(format!("{} corner nodes (limit {MAX_VOLUME_NODES})", index.len()));
        }
        // Sorted (BTreeMap) order: compact index k for the k-th smallest mesh node.
        let mut mesh_node = Vec::with_capacity(index.len());
        for (k, (node, slot)) in index.iter_mut().enumerate() {
            *slot = u32::try_from(k).map_err(|_| "corner node count does not fit in u32")?;
            mesh_node.push(*node);
        }
        let mut tet_corners = Vec::with_capacity(qmesh.elements.len());
        for conn in &qmesh.elements {
            let mut t = [0u32; 4];
            for (slot, n) in t.iter_mut().zip(conn.iter()) {
                *slot = index.get(n).copied().ok_or("an element corner is missing from the corner index")?;
            }
            tet_corners.push(t);
        }
        Ok(CornerLayout { mesh_node, tet_corners })
    }
}

/// Builds the volume field of a solid mesh from per-mesh-node displacements (empty = zero, as in
/// a pure thermal study) and per-mesh-node scalar fields. Returns `Err(reason)` when the mesh is
/// too large for `FXVF`, so the caller can warn and go on without it.
pub fn build(qmesh: &QualityMesh, displacements: &[[f64; 3]], fields: &[(&str, &[f64])]) -> Result<WireVolumeField, String> {
    let layout = CornerLayout::new(qmesh)?;
    let at = |n: u32| n as usize;
    let positions_m = layout.mesh_node.iter().map(|&n| qmesh.points.get(at(n)).copied().unwrap_or_default().map(|c| c as f32)).collect();
    let displacements_m = layout.mesh_node.iter().map(|&n| displacements.get(at(n)).copied().unwrap_or_default().map(|c| c as f32)).collect();
    let fields = fields
        .iter()
        .map(|(name, values)| WireVolumeScalar {
            name: (*name).to_string(),
            values: layout.mesh_node.iter().map(|&n| values.get(at(n)).copied().unwrap_or(0.0) as f32).collect(),
        })
        .collect();
    Ok(WireVolumeField { positions_m, displacements_m, tet_corners: layout.tet_corners, fields })
}

/// Displacements and stresses of a static result per mesh node (mesh node `i` is solver
/// label `i + 1`; nodes the solve does not report get zero).
pub struct NodalStatic {
    pub displacement: Vec<[f64; 3]>,
    pub von_mises: Vec<f64>,
    /// Averaged stress tensor `[xx, yy, zz, xy, xz, yz]` (Pa).
    pub stress: Vec<[f64; 6]>,
    pub disp_mag: Vec<f64>,
}

impl NodalStatic {
    pub fn new(nodes: usize, res: &fieldcraft_solver::StaticResult) -> Self {
        let index = label_index(&res.nodes);
        let at = |i: usize| u32::try_from(i + 1).ok().and_then(|label| index.get(&label)).copied();
        let displacement: Vec<[f64; 3]> = (0..nodes).map(|i| at(i).and_then(|k| res.displacement.get(k)).copied().unwrap_or_default()).collect();
        let von_mises = (0..nodes).map(|i| at(i).and_then(|k| res.von_mises.get(k)).copied().unwrap_or(0.0)).collect();
        let stress = (0..nodes).map(|i| at(i).and_then(|k| res.stress.get(k)).copied().unwrap_or_default()).collect();
        let disp_mag = displacement.iter().map(|u| vec3_norm(*u)).collect();
        NodalStatic { displacement, von_mises, stress, disp_mag }
    }
}

/// [`build`] for a structural result with extra nodal fields after `von_mises_avg` and
/// `disp_mag`; on a too-large mesh, pushes a warning and returns `None`.
pub fn from_static(
    qmesh: &QualityMesh,
    res: &fieldcraft_solver::StaticResult,
    extra: &[(&str, &[f64])],
    warnings: &mut Vec<String>,
) -> Option<WireVolumeField> {
    from_nodal(qmesh, &NodalStatic::new(qmesh.points.len(), res), extra, warnings)
}

pub fn from_nodal(qmesh: &QualityMesh, nodal: &NodalStatic, extra: &[(&str, &[f64])], warnings: &mut Vec<String>) -> Option<WireVolumeField> {
    let mut fields: Vec<(&str, &[f64])> = vec![(VON_MISES, &nodal.von_mises), (DISP_MAG, &nodal.disp_mag)];
    fields.extend_from_slice(extra);
    or_warn(build(qmesh, &nodal.displacement, &fields), warnings)
}

/// The field, or a warning saying why the section-cut field was not written.
pub fn or_warn(built: Result<WireVolumeField, String>, warnings: &mut Vec<String>) -> Option<WireVolumeField> {
    match built {
        Ok(field) => Some(field),
        Err(why) => {
            warnings.push(format!("The section-cut volume field was not written: the mesh has {why}"));
            None
        }
    }
}

/// Gate 12 section-cut oracle: the axial bar (`σ = F/A = 10 MPa`, tip `u = FL/EA = 5 µm`) writes
/// a volume field that round-trips through `FXVF` v1, holds one tetrahedron per element with every
/// corner in range, and carries the exact uniform stress at its interior vertices.
pub fn volume_field_oracle() -> crate::oracles::OracleResult<Vec<crate::oracles::Check>> {
    use crate::oracles::Check;
    let out = crate::SimBackend::solve(&crate::FieldCraftBackend, &crate::axial_bar_job(), &mut crate::no_progress())?;
    let field = out.volume_field.ok_or("the static solve wrote no volume field")?;
    let bytes = field.to_bytes()?;
    let decoded = WireVolumeField::from_bytes(&bytes)?;
    let n = decoded.positions_m.len();
    let bad_corners = decoded.tet_corners.iter().flatten().filter(|&&i| i as usize >= n).count();
    let vm = decoded.field(VON_MISES).ok_or("no von Mises field")?;
    let inside = |p: &[f32; 3]| p.iter().zip([0.1f32, 0.01, 0.01]).all(|(&c, hi)| c > 1e-4 && c < hi - 1e-4);
    let interior: Vec<f64> = decoded.positions_m.iter().zip(&vm.values).filter(|(p, _)| inside(p)).map(|(_, v)| f64::from(*v)).collect();
    if interior.is_empty() {
        return Err("the bar mesh has no interior vertices".into());
    }
    let worst = interior.iter().map(|v| (v - 10e6).abs()).fold(0.0, f64::max);
    let tip: Vec<f64> =
        decoded.positions_m.iter().zip(&decoded.displacements_m).filter(|(p, _)| (p[0] - 0.1).abs() < 1e-6).map(|(_, u)| f64::from(u[0])).collect();
    let tip_mean = if tip.is_empty() { 0.0 } else { tip.iter().sum::<f64>() / tip.len() as f64 };
    Ok(vec![
        Check::new("FXVF round-trips (decoded == written)", f64::from(u8::from(decoded == field)), 1.0, 0.0),
        Check::new("FXVF tetrahedra = solid elements", decoded.tet_corners.len() as f64, out.summary.element_count as f64, 0.0),
        Check::at_most("FXVF corner indices out of range", bad_corners as f64, 0.0),
        Check::new("FXVF interior vertices (count > 0)", f64::from(u8::from(!interior.is_empty())), 1.0, 0.0),
        Check::at_most("FXVF interior |σ_vm − 10 MPa| (Pa)", worst, 10e6 * 1e-4),
        Check::new("FXVF tip u_x = FL/EA (m)", tip_mean, 5e-6, 1e-3),
    ])
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;
    use crate::{FieldCraftBackend, SimBackend, axial_bar_job, no_progress};
    use fx_sim_wire::WireAnalysisType;

    /// Gate 12 FXVF oracle: the axial bar's section-cut field decodes, has one tetrahedron per
    /// element with in-range corners, and carries the exact bar stress (10 MPa) inside the part.
    #[test]
    fn static_bar_volume_field_carries_exact_stress() {
        let out = FieldCraftBackend.solve(&axial_bar_job(), &mut no_progress()).expect("bar solves");
        let field = out.volume_field.expect("a static solve writes the volume field");
        let bytes = field.to_bytes().expect("encode");
        let decoded = WireVolumeField::from_bytes(&bytes).expect("decode");
        assert_eq!(decoded, field);
        assert_eq!(decoded.tet_corners.len(), out.summary.element_count);
        let n = decoded.positions_m.len();
        assert!(n > 0 && n < out.summary.node_count, "corner nodes only: {n} of {}", out.summary.node_count);
        assert!(decoded.tet_corners.iter().flatten().all(|&i| (i as usize) < n));
        let vm = decoded.field(VON_MISES).expect("von Mises field");
        // Interior vertices: strictly inside the 100 × 10 × 10 mm bar.
        let inside = |p: &[f32; 3]| p.iter().zip([0.1f32, 0.01, 0.01]).all(|(&c, hi)| c > 1e-4 && c < hi - 1e-4);
        let interior: Vec<f32> = decoded.positions_m.iter().zip(&vm.values).filter(|(p, _)| inside(p)).map(|(_, v)| *v).collect();
        assert!(!interior.is_empty(), "the bar mesh has interior vertices");
        for v in &interior {
            assert!(((*v as f64) - 10e6).abs() / 10e6 < 1e-4, "interior von Mises {v}");
        }
        // The tip displacement 5 µm is carried at x = L.
        let tip = decoded.positions_m.iter().zip(&decoded.displacements_m).filter(|(p, _)| (p[0] - 0.1).abs() < 1e-6);
        for (_, u) in tip {
            assert!(((u[0] as f64) - 5e-6).abs() / 5e-6 < 1e-3, "tip ux {}", u[0]);
        }
    }

    #[test]
    fn steady_thermal_volume_field_has_zero_displacement_and_temperature() {
        let job = crate::thermal::slab_job_100_20();
        assert!(matches!(job.analysis, WireAnalysisType::Thermal));
        let out = FieldCraftBackend.solve(&job, &mut no_progress()).expect("thermal solves");
        let field = out.volume_field.expect("a thermal solve writes the volume field");
        assert!(field.displacements_m.iter().all(|u| *u == [0.0; 3]));
        assert!(field.field(fx_sim_wire::FIELD_TEMPERATURE).is_some());
        assert!(field.field(fx_sim_wire::FIELD_HEAT_FLUX_MAG).is_some());
        assert!(field.field(VON_MISES).is_none());
    }

    #[test]
    fn thermal_stress_volume_field_has_stress_and_temperature() {
        let job = crate::thermal::constrained_bar_job();
        assert!(matches!(job.analysis, WireAnalysisType::ThermalStress { .. }));
        let out = FieldCraftBackend.solve(&job, &mut no_progress()).expect("thermal stress solves");
        let field = out.volume_field.expect("a thermal stress solve writes the volume field");
        let names: Vec<&str> = field.fields.iter().map(|f| f.name.as_str()).collect();
        assert_eq!(names, [VON_MISES, DISP_MAG, fx_sim_wire::FIELD_TEMPERATURE, fx_sim_wire::FIELD_HEAT_FLUX_MAG]);
    }

    #[test]
    fn modal_solve_writes_no_volume_field() {
        let out = FieldCraftBackend.solve(&crate::modal::cantilever_modal_job(), &mut no_progress()).expect("modal solves");
        assert!(out.volume_field.is_none());
    }
}
