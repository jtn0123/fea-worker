//! Volumetric result export: a VTK XML UnstructuredGrid (`.vtu`, ASCII) of the whole solved
//! mesh, for ParaView and other VTK readers. A static study exports its displacement and
//! stresses ([`volume_vtu`]); a modal study exports every peak-normalized mode shape
//! ([`modal_volume_vtu`]); a thermal study exports its temperature and heat flux, plus the
//! stresses of a thermal stress study ([`thermal_volume_vtu`]); a nonlinear static study adds
//! its plastic strain and contact pressure ([`nonlinear_volume_vtu`]); a transient thermal study
//! exports its final temperature and heat flux ([`thermal_volume_vtu`]); a harmonic study exports
//! its peak frequency's response ([`harmonic_volume_vtu`]).
//!
//! # Node order
//! FieldCraft's Tet10 node order is the four corners, then the mid-side nodes of edges
//! `0-1, 1-2, 2-0, 0-3, 1-3, 2-3` (`ElementKind::Tet10.edges()` and
//! `fieldcraft_mesh::quality::jacobian::TET_EDGES`). VTK's `VTK_QUADRATIC_TETRA` (cell type 24)
//! uses the same order, so [`FC_TO_VTK_TET10`] is the identity; it is kept explicit and checked
//! by a test. Both number corners so `det(p1 - p0, p2 - p0, p3 - p0) > 0`.

use std::fmt::Write;

use fieldcraft_mesh::tet::QualityMesh;
use fieldcraft_model::ElementKind;
use fieldcraft_solver::StaticResult;

use crate::errors::WorkerError;

/// `VTK_TETRA`.
pub const VTK_TETRA: u8 = 10;
/// `VTK_QUADRATIC_TETRA`.
pub const VTK_QUADRATIC_TETRA: u8 = 24;

/// VTK slot `k` of a quadratic tetrahedron takes FieldCraft node `FC_TO_VTK_TET10[k]`.
pub const FC_TO_VTK_TET10: [usize; 10] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
/// VTK slot `k` of a linear tetrahedron takes FieldCraft node `FC_TO_VTK_TET4[k]`.
pub const FC_TO_VTK_TET4: [usize; 4] = [0, 1, 2, 3];

/// Write `v` in shortest round-trip scientific form, or `0` if it is not finite.
fn num(out: &mut String, v: f64) -> std::fmt::Result {
    if v.is_finite() { write!(out, "{v:e}") } else { out.write_char('0') }
}

fn open_array(out: &mut String, ty: &str, name: Option<&str>, components: usize) -> std::fmt::Result {
    write!(out, "        <DataArray type=\"{ty}\"")?;
    if let Some(name) = name {
        write!(out, " Name=\"{name}\"")?;
    }
    if components > 1 {
        write!(out, " NumberOfComponents=\"{components}\"")?;
    }
    out.write_str(" format=\"ascii\">\n")
}

fn close_array(out: &mut String) -> std::fmt::Result {
    out.write_str("        </DataArray>\n")
}

/// One `Float64` array with one tuple per line.
fn float_array<const N: usize>(out: &mut String, name: Option<&str>, values: &[[f64; N]]) -> std::fmt::Result {
    open_array(out, "Float64", name, N)?;
    for tuple in values {
        out.write_str("          ")?;
        for (k, &v) in tuple.iter().enumerate() {
            if k > 0 {
                out.write_char(' ')?;
            }
            num(out, v)?;
        }
        out.write_char('\n')?;
    }
    close_array(out)
}

/// The `Int32` cell array `body_id` (the 0-based body of each cell) of a multi-body mesh.
fn body_id_array(out: &mut String, body_ids: &[i32]) -> std::fmt::Result {
    open_array(out, "Int32", Some("body_id"), 1)?;
    for id in body_ids {
        writeln!(out, "          {id}")?;
    }
    close_array(out)
}

/// `Err` unless `body_ids` is empty (one body) or names the body of every cell.
fn check_body_ids(qmesh: &QualityMesh, body_ids: &[i32]) -> Result<(), WorkerError> {
    if body_ids.is_empty() || body_ids.len() == qmesh.elements.len() {
        Ok(())
    } else {
        Err(WorkerError::Internal(format!(
            "{} body ids for {} cells in mesh.vtu",
            body_ids.len(),
            qmesh.elements.len()
        )))
    }
}

/// The per-node and per-cell values of a solved mesh, in mesh order.
struct VolumeFields {
    displacement: Vec<[f64; 3]>,
    von_mises_avg: Vec<[f64; 1]>,
    principal_max: Vec<[f64; 1]>,
    principal_min: Vec<[f64; 1]>,
    elem_max_von_mises: Vec<[f64; 1]>,
}

fn volume_fields(qmesh: &QualityMesh, res: &StaticResult) -> VolumeFields {
    let n = qmesh.points.len();
    // Mesh node `i` is solver node label `i + 1`.
    let mut solver_idx: Vec<Option<usize>> = vec![None; n];
    for (k, &label) in res.nodes.iter().enumerate() {
        if let Some(slot) = (label as usize).checked_sub(1).and_then(|i| solver_idx.get_mut(i)) {
            *slot = Some(k);
        }
    }
    let mut f = VolumeFields {
        displacement: Vec::with_capacity(n),
        von_mises_avg: Vec::with_capacity(n),
        principal_max: Vec::with_capacity(n),
        principal_min: Vec::with_capacity(n),
        elem_max_von_mises: Vec::with_capacity(qmesh.elements.len()),
    };
    for idx in &solver_idx {
        let u = idx.and_then(|k| res.displacement.get(k)).copied().unwrap_or_default();
        let s = idx.and_then(|k| res.stress.get(k)).copied().unwrap_or_default();
        let vm = idx.and_then(|k| res.von_mises.get(k)).copied().unwrap_or(0.0);
        let [s1, _, s3] = fieldcraft_fem::principal(&s);
        f.displacement.push(u);
        f.von_mises_avg.push([vm]);
        f.principal_max.push([s1]);
        f.principal_min.push([s3]);
    }
    // Element label = mesh element index + 1; `res.elements` is sorted by label.
    for i in 0..qmesh.elements.len() {
        let es = u32::try_from(i + 1)
            .ok()
            .and_then(|label| res.elements.binary_search_by_key(&label, |e| e.label).ok())
            .and_then(|at| res.elements.get(at));
        let peak = es.map_or(0.0, |es| {
            es.nodal.iter().map(fieldcraft_fem::von_mises).filter(|v| v.is_finite()).fold(0.0, f64::max)
        });
        f.elem_max_von_mises.push([peak]);
    }
    f
}

/// The VTK cell type and node map for a FieldCraft tetrahedron kind.
fn cell_layout(kind: ElementKind) -> Result<(u8, &'static [usize]), WorkerError> {
    match kind {
        ElementKind::Tet10 => Ok((VTK_QUADRATIC_TETRA, &FC_TO_VTK_TET10)),
        ElementKind::Tet4 => Ok((VTK_TETRA, &FC_TO_VTK_TET4)),
        other => Err(WorkerError::Internal(format!("volume export does not support {} elements", other.name()))),
    }
}

/// The solved volume mesh as a VTK XML UnstructuredGrid document (SI units: m, Pa).
///
/// Point data: `Displacement` (vector), `von_mises_avg_pa`, `principal_max_pa`,
/// `principal_min_pa` (nodal averages). Cell data: `von_mises_elem_max_pa`, the largest von Mises
/// stress at any node of the element's own (unaveraged) stress, and for a multi-body assembly
/// (`body_ids` not empty) `body_id`, the 0-based body of each cell.
pub fn volume_vtu(qmesh: &QualityMesh, res: &StaticResult, body_ids: &[i32]) -> Result<String, WorkerError> {
    static_document(qmesh, res, body_ids, &[], &[])
}

/// The final design of a topology optimization (Phase 5D): everything [`volume_vtu`] writes,
/// then the point data `Density` (the node-averaged SIMP density, `density[i]` at mesh node `i`)
/// and the cell data `Density_elem` (each element's own density, `element_density[e]`).
pub fn topology_volume_vtu(
    qmesh: &QualityMesh,
    res: &StaticResult,
    body_ids: &[i32],
    density: &[f64],
    element_density: &[f64],
) -> Result<String, WorkerError> {
    let (n, ne) = (qmesh.points.len(), qmesh.elements.len());
    if density.len() != n || element_density.len() != ne {
        return Err(WorkerError::Internal(format!(
            "{} nodal and {} element densities for {n} nodes and {ne} elements in mesh.vtu",
            density.len(),
            element_density.len()
        )));
    }
    let column = |values: &[f64]| values.iter().map(|&v| [v]).collect::<Vec<[f64; 1]>>();
    static_document(qmesh, res, body_ids, &[("Density", column(density))], &[("Density_elem", column(element_density))])
}

/// The solved volume mesh of a nonlinear static study: everything [`volume_vtu`] writes, then the
/// point data `PlasticStrain_PEEQ` (equivalent plastic strain averaged at the nodes,
/// dimensionless; `peeq[i]` at mesh node `i`) and, with contact pairs, `ContactPressure_Pa`
/// (`contact_pressure[i]`, zero off the contacts' secondary faces).
pub fn nonlinear_volume_vtu(
    qmesh: &QualityMesh,
    res: &StaticResult,
    body_ids: &[i32],
    peeq: &[f64],
    contact_pressure: Option<&[f64]>,
) -> Result<String, WorkerError> {
    let n = qmesh.points.len();
    let column = |what: &str, values: &[f64]| -> Result<Vec<[f64; 1]>, WorkerError> {
        if values.len() != n {
            return Err(WorkerError::Internal(format!("{} {what} values for {n} nodes in mesh.vtu", values.len())));
        }
        Ok(values.iter().map(|&v| [v]).collect())
    };
    let mut extra = vec![("PlasticStrain_PEEQ", column("plastic strain", peeq)?)];
    if let Some(p) = contact_pressure {
        extra.push(("ContactPressure_Pa", column("contact pressure", p)?));
    }
    static_document(qmesh, res, body_ids, &extra, &[])
}

/// [`volume_vtu`]'s document with `extra` scalar point arrays after the stresses and
/// `extra_cells` scalar cell arrays after the element stresses.
fn static_document(
    qmesh: &QualityMesh,
    res: &StaticResult,
    body_ids: &[i32],
    extra: &[(&str, Vec<[f64; 1]>)],
    extra_cells: &[(&str, Vec<[f64; 1]>)],
) -> Result<String, WorkerError> {
    check_body_ids(qmesh, body_ids)?;
    let f = volume_fields(qmesh, res);
    document(qmesh, |out| {
        out.write_str("      <PointData Vectors=\"Displacement\" Scalars=\"von_mises_avg_pa\">\n")?;
        float_array(out, Some("Displacement"), &f.displacement)?;
        float_array(out, Some("von_mises_avg_pa"), &f.von_mises_avg)?;
        float_array(out, Some("principal_max_pa"), &f.principal_max)?;
        float_array(out, Some("principal_min_pa"), &f.principal_min)?;
        for (name, values) in extra {
            float_array(out, Some(name), values)?;
        }
        out.write_str("      </PointData>\n")?;

        out.write_str("      <CellData Scalars=\"von_mises_elem_max_pa\">\n")?;
        float_array(out, Some("von_mises_elem_max_pa"), &f.elem_max_von_mises)?;
        for (name, values) in extra_cells {
            float_array(out, Some(name), values)?;
        }
        if !body_ids.is_empty() {
            body_id_array(out, body_ids)?;
        }
        out.write_str("      </CellData>\n")
    })
}

/// The modal volume mesh as a VTK XML UnstructuredGrid document (SI metres).
///
/// `shapes[k][i]` is mode `k + 1`'s peak-normalized (dimensionless) shape at mesh node `i`.
/// Point data, per mode: `Mode_<k>_Shape` (vector) and `Mode_<k>_Mag` (its magnitude); the first
/// mode is the default vector and scalar. A multi-body assembly (`body_ids` not empty) also has
/// the cell data `body_id`, the 0-based body of each cell.
pub fn modal_volume_vtu(qmesh: &QualityMesh, shapes: &[Vec<[f64; 3]>], body_ids: &[i32]) -> Result<String, WorkerError> {
    check_body_ids(qmesh, body_ids)?;
    let n = qmesh.points.len();
    if let Some(k) = shapes.iter().position(|s| s.len() != n) {
        return Err(WorkerError::Internal(format!("mode {} shape has the wrong node count for mesh.vtu", k + 1)));
    }
    document(qmesh, |out| {
        if shapes.is_empty() {
            out.write_str("      <PointData>\n")?;
        } else {
            out.write_str("      <PointData Vectors=\"Mode_1_Shape\" Scalars=\"Mode_1_Mag\">\n")?;
        }
        for (k, shape) in shapes.iter().enumerate() {
            let mode = k + 1;
            float_array(out, Some(&format!("Mode_{mode}_Shape")), shape)?;
            let mag: Vec<[f64; 1]> = shape.iter().map(|u| [(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt()]).collect();
            float_array(out, Some(&format!("Mode_{mode}_Mag")), &mag)?;
        }
        out.write_str("      </PointData>\n")?;
        if !body_ids.is_empty() {
            out.write_str("      <CellData Scalars=\"body_id\">\n")?;
            body_id_array(out, body_ids)?;
            out.write_str("      </CellData>\n")?;
        }
        Ok(())
    })
}

/// The thermal volume mesh as a VTK XML UnstructuredGrid document (SI units, temperatures in °C).
///
/// `temperature_c[i]` and `heat_flux_w_m2[i]` are the temperature and the (nodal-averaged) heat
/// flux vector at mesh node `i`. Point data: `Temperature_C` and `HeatFlux_W_m2` (vector); a
/// thermal stress study (`stress` set) adds `Displacement`, `von_mises_avg_pa`,
/// `principal_max_pa`, `principal_min_pa` and the cell data `von_mises_elem_max_pa`. A
/// multi-body assembly (`body_ids` not empty) also has the cell data `body_id`.
pub fn thermal_volume_vtu(
    qmesh: &QualityMesh,
    temperature_c: &[f64],
    heat_flux_w_m2: &[[f64; 3]],
    stress: Option<&StaticResult>,
    body_ids: &[i32],
) -> Result<String, WorkerError> {
    check_body_ids(qmesh, body_ids)?;
    let n = qmesh.points.len();
    if temperature_c.len() != n || heat_flux_w_m2.len() != n {
        return Err(WorkerError::Internal(format!(
            "{} temperatures and {} heat fluxes for {n} nodes in mesh.vtu",
            temperature_c.len(),
            heat_flux_w_m2.len()
        )));
    }
    let temperature: Vec<[f64; 1]> = temperature_c.iter().map(|&t| [t]).collect();
    let f = stress.map(|res| volume_fields(qmesh, res));
    document(qmesh, |out| {
        if f.is_some() {
            out.write_str("      <PointData Vectors=\"Displacement\" Scalars=\"Temperature_C\">\n")?;
        } else {
            out.write_str("      <PointData Vectors=\"HeatFlux_W_m2\" Scalars=\"Temperature_C\">\n")?;
        }
        float_array(out, Some("Temperature_C"), &temperature)?;
        float_array(out, Some("HeatFlux_W_m2"), heat_flux_w_m2)?;
        if let Some(f) = &f {
            float_array(out, Some("Displacement"), &f.displacement)?;
            float_array(out, Some("von_mises_avg_pa"), &f.von_mises_avg)?;
            float_array(out, Some("principal_max_pa"), &f.principal_max)?;
            float_array(out, Some("principal_min_pa"), &f.principal_min)?;
        }
        out.write_str("      </PointData>\n")?;
        match &f {
            Some(f) => {
                out.write_str("      <CellData Scalars=\"von_mises_elem_max_pa\">\n")?;
                float_array(out, Some("von_mises_elem_max_pa"), &f.elem_max_von_mises)?;
                if !body_ids.is_empty() {
                    body_id_array(out, body_ids)?;
                }
                out.write_str("      </CellData>\n")?;
            }
            None if !body_ids.is_empty() => {
                out.write_str("      <CellData Scalars=\"body_id\">\n")?;
                body_id_array(out, body_ids)?;
                out.write_str("      </CellData>\n")?;
            }
            None => {}
        }
        Ok(())
    })
}

/// The harmonic volume mesh as a VTK XML UnstructuredGrid document (SI metres).
///
/// `shape[i]` is the peak frequency's real response at the phase of its peak node and
/// `amplitude[i]` the component amplitudes `|U_x|, |U_y|, |U_z|` at mesh node `i`. Point data:
/// `Displacement` (vector, the default), `Amplitude_m` (`|U|`, the default scalar) and
/// `ComponentAmplitude_m` (vector). A multi-body assembly (`body_ids` not empty) also has the
/// cell data `body_id`.
pub fn harmonic_volume_vtu(
    qmesh: &QualityMesh,
    shape: &[[f64; 3]],
    amplitude: &[[f64; 3]],
    body_ids: &[i32],
) -> Result<String, WorkerError> {
    check_body_ids(qmesh, body_ids)?;
    let n = qmesh.points.len();
    if shape.len() != n || amplitude.len() != n {
        return Err(WorkerError::Internal(format!(
            "{} response vectors and {} amplitudes for {n} nodes in mesh.vtu",
            shape.len(),
            amplitude.len()
        )));
    }
    let magnitude: Vec<[f64; 1]> = amplitude.iter().map(|a| [(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()]).collect();
    document(qmesh, |out| {
        out.write_str("      <PointData Vectors=\"Displacement\" Scalars=\"Amplitude_m\">\n")?;
        float_array(out, Some("Displacement"), shape)?;
        float_array(out, Some("Amplitude_m"), &magnitude)?;
        float_array(out, Some("ComponentAmplitude_m"), amplitude)?;
        out.write_str("      </PointData>\n")?;
        if !body_ids.is_empty() {
            out.write_str("      <CellData Scalars=\"body_id\">\n")?;
            body_id_array(out, body_ids)?;
            out.write_str("      </CellData>\n")?;
        }
        Ok(())
    })
}

/// A volume mesh with one displacement vector and named nodal scalars as a VTK XML
/// UnstructuredGrid document (SI units; Phase 5B random vibration and drop test).
///
/// Point data: `Displacement` (vector, the default) and each of `scalars` by name (the first is
/// the default scalar). A multi-body assembly (`body_ids` not empty) also has the cell data
/// `body_id`.
pub fn fields_volume_vtu(
    qmesh: &QualityMesh,
    displacement: &[[f64; 3]],
    scalars: &[(&str, &[f64])],
    body_ids: &[i32],
) -> Result<String, WorkerError> {
    check_body_ids(qmesh, body_ids)?;
    let n = qmesh.points.len();
    if displacement.len() != n {
        return Err(WorkerError::Internal(format!("{} displacements for {n} nodes in mesh.vtu", displacement.len())));
    }
    if let Some((name, values)) = scalars.iter().find(|(_, v)| v.len() != n) {
        return Err(WorkerError::Internal(format!("{} values of '{name}' for {n} nodes in mesh.vtu", values.len())));
    }
    document(qmesh, |out| {
        match scalars.first() {
            Some((first, _)) => writeln!(out, "      <PointData Vectors=\"Displacement\" Scalars=\"{first}\">")?,
            None => out.write_str("      <PointData Vectors=\"Displacement\">\n")?,
        }
        float_array(out, Some("Displacement"), displacement)?;
        for (name, values) in scalars {
            let column: Vec<[f64; 1]> = values.iter().map(|&v| [v]).collect();
            float_array(out, Some(name), &column)?;
        }
        out.write_str("      </PointData>\n")?;
        if !body_ids.is_empty() {
            out.write_str("      <CellData Scalars=\"body_id\">\n")?;
            body_id_array(out, body_ids)?;
            out.write_str("      </CellData>\n")?;
        }
        Ok(())
    })
}

/// A whole `.vtu` document of `qmesh`; `data` writes its `<PointData>` / `<CellData>` sections.
fn document(qmesh: &QualityMesh, data: impl FnOnce(&mut String) -> std::fmt::Result) -> Result<String, WorkerError> {
    let (cell_type, map) = cell_layout(qmesh.kind)?;
    let mut connectivity = Vec::with_capacity(qmesh.elements.len() * map.len());
    for (e, conn) in qmesh.elements.iter().enumerate() {
        for &slot in map {
            let node = conn.get(slot).copied().filter(|&n| (n as usize) < qmesh.points.len()).ok_or_else(|| {
                WorkerError::Internal(format!("element {} has no valid node in slot {slot}", e + 1))
            })?;
            connectivity.push(node);
        }
    }
    let mut out = String::new();
    write_document(&mut out, qmesh, cell_type, map.len(), &connectivity, data)
        .map_err(|e| WorkerError::Internal(format!("could not format mesh.vtu: {e}")))?;
    Ok(out)
}

fn write_document(
    out: &mut String,
    qmesh: &QualityMesh,
    cell_type: u8,
    nodes_per_cell: usize,
    connectivity: &[u32],
    data: impl FnOnce(&mut String) -> std::fmt::Result,
) -> std::fmt::Result {
    let cells = qmesh.elements.len();
    out.write_str("<?xml version=\"1.0\"?>\n")?;
    out.write_str("<VTKFile type=\"UnstructuredGrid\" version=\"0.1\" byte_order=\"LittleEndian\">\n")?;
    out.write_str("  <UnstructuredGrid>\n")?;
    writeln!(out, "    <Piece NumberOfPoints=\"{}\" NumberOfCells=\"{cells}\">", qmesh.points.len())?;

    data(out)?;

    out.write_str("      <Points>\n")?;
    float_array(out, Some("Points"), &qmesh.points)?;
    out.write_str("      </Points>\n")?;

    out.write_str("      <Cells>\n")?;
    open_array(out, "Int64", Some("connectivity"), 1)?;
    for cell in connectivity.chunks(nodes_per_cell.max(1)) {
        out.write_str("          ")?;
        for (k, n) in cell.iter().enumerate() {
            if k > 0 {
                out.write_char(' ')?;
            }
            write!(out, "{n}")?;
        }
        out.write_char('\n')?;
    }
    close_array(out)?;
    open_array(out, "Int64", Some("offsets"), 1)?;
    for c in 1..=cells {
        writeln!(out, "          {}", c * nodes_per_cell)?;
    }
    close_array(out)?;
    open_array(out, "UInt8", Some("types"), 1)?;
    for _ in 0..cells {
        writeln!(out, "          {cell_type}")?;
    }
    close_array(out)?;
    out.write_str("      </Cells>\n")?;

    out.write_str("    </Piece>\n")?;
    out.write_str("  </UnstructuredGrid>\n")?;
    out.write_str("</VTKFile>\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The mid-side node of each edge of a `VTK_QUADRATIC_TETRA`, as `[corner, corner, mid-side]`
    /// (VTK's `vtkQuadraticTetra`: points 4..9 on edges 0-1, 1-2, 2-0, 0-3, 1-3, 2-3).
    const VTK_QUADRATIC_TETRA_EDGES: [[usize; 3]; 6] = [[0, 1, 4], [1, 2, 5], [2, 0, 6], [0, 3, 7], [1, 3, 8], [2, 3, 9]];

    /// FieldCraft's Tet10 mid-side nodes sit on the same edges, in the same slots, as VTK's
    /// quadratic tetrahedron, so the identity map renders curved elements correctly.
    #[test]
    fn fieldcraft_tet10_edges_map_onto_vtk_quadratic_tetra() {
        let fc_edges = ElementKind::Tet10.edges();
        assert_eq!(fc_edges.len(), VTK_QUADRATIC_TETRA_EDGES.len());
        for (fc, vtk) in fc_edges.iter().zip(VTK_QUADRATIC_TETRA_EDGES) {
            let mapped: Vec<usize> = vtk.iter().map(|&k| FC_TO_VTK_TET10[k]).collect();
            assert_eq!(*fc, mapped.as_slice(), "FieldCraft edge {fc:?} vs VTK edge {vtk:?}");
        }
        assert_eq!(ElementKind::Tet10.node_count(), FC_TO_VTK_TET10.len());
        assert_eq!(ElementKind::Tet4.node_count(), FC_TO_VTK_TET4.len());
    }

    #[test]
    fn numbers_are_written_in_round_trip_form() {
        let mut s = String::new();
        for v in [0.0, 1e-5, 2.5e6, -3.25, f64::NAN, f64::INFINITY] {
            num(&mut s, v).expect("format");
            s.push(' ');
        }
        assert_eq!(s, "0e0 1e-5 2.5e6 -3.25e0 0 0 ");
        assert_eq!("2.5e6".parse::<f64>().ok(), Some(2.5e6));
    }
}
