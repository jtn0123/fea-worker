//! Volumetric result export: a VTK XML UnstructuredGrid (`.vtu`, ASCII) of the whole solved
//! mesh, for ParaView and other VTK readers. A static study exports its displacement and
//! stresses ([`volume_vtu`]); a modal study exports every peak-normalized mode shape
//! ([`modal_volume_vtu`]); a thermal study exports its temperature and heat flux, plus the
//! stresses of a thermal stress study ([`thermal_volume_vtu`]); a nonlinear static study adds
//! its plastic strain and contact pressure ([`nonlinear_volume_vtu`]); a transient thermal study
//! exports its final temperature and heat flux ([`thermal_volume_vtu`]); a harmonic study exports
//! its peak frequency's response ([`harmonic_volume_vtu`]); a CFD study exports its flow lattice,
//! one voxel per cell, with the velocity, speed, pressure and temperature, in VTK XML's appended
//! raw binary form ([`lattice_volume_vtu`]).
//!
//! # Array names (audit E3)
//! Every array SolidCraft's surface export writes for a static, thermal, thermal stress,
//! fatigue, nonlinear static, drop test, random vibration or topology study is in that study's
//! volume export too, in the same section, under the same name (which carries the unit) and with
//! the same component count: the scalar names come from one list, [`CANONICAL_VTU_ARRAYS`], and
//! the writers here share [`displacement_arrays`], [`heat_flux_arrays`],
//! [`structural_point_arrays`] and [`structural_cell_arrays`]. The surface-only arrays are
//! `cad_face_id` (cell data: the CAD face of each exterior triangle; a tetrahedron is not on one
//! face) and the field data `frame_index` and `frame_count` (the frame of a surface series that
//! was written; a volume export is one state). A thermal study's surface export also writes
//! `Displacement` as all zeros, as it writes it for every study; a volume export writes it only
//! when the study solves a displacement. A random vibration volume export is its 3σ state (the
//! surface export's default frame) and records that in the field data `sigma_level` (`3`,
//! [`VTU_SIGMA_LEVEL`]); its 1σ arrays keep their explicit `1sigma` names. A topology study's
//! density is the point array `density`, as on the surface.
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
/// `VTK_VOXEL`: an axis-aligned brick.
pub const VTK_VOXEL: u8 = 11;

/// Point-data vector name of the nodal displacement (m, 3 components).
pub const VTU_DISPLACEMENT: &str = "Displacement";
/// Point-data name of the nodal-averaged von Mises stress (Pa).
pub const VTU_VON_MISES_AVG: &str = "von_mises_avg_pa";
/// Point-data name of the largest principal stress (Pa).
pub const VTU_PRINCIPAL_MAX: &str = "principal_max_pa";
/// Point-data name of the smallest principal stress (Pa).
pub const VTU_PRINCIPAL_MIN: &str = "principal_min_pa";
/// Point-data name of the displacement magnitude (m).
pub const VTU_DISP_MAG: &str = "disp_mag_m";
/// Point-data names of the displacement components `x`, `y`, `z` (m).
pub const VTU_DISP_COMPONENTS: [&str; 3] = ["disp_x_m", "disp_y_m", "disp_z_m"];
/// Point-data name of the temperature field (°C), matching surface VTU exports.
pub const VTU_TEMPERATURE: &str = "Temperature_C";
/// Point-data name of the scalar heat-flux magnitude (W/m²), matching surface VTU exports.
pub const VTU_HEAT_FLUX: &str = "HeatFlux_W_m2";
/// Point-data names of the heat-flux components `x`, `y`, `z` (W/m²).
pub const VTU_HEAT_FLUX_COMPONENTS: [&str; 3] = ["heat_flux_x_w_m_2", "heat_flux_y_w_m_2", "heat_flux_z_w_m_2"];
/// Point-data name of the 3-component heat-flux vector (W/m²), matching surface VTU exports.
pub const VTU_HEAT_FLUX_VECTOR: &str = "HeatFlux_Vector_W_m2";
/// Point-data name of the equivalent plastic strain (dimensionless).
pub const VTU_PLASTIC_STRAIN: &str = "PlasticStrain_PEEQ";
/// Point-data name of the contact pressure (Pa).
pub const VTU_CONTACT_PRESSURE: &str = "ContactPressure_Pa";
/// Point-data name of log10 fatigue life, matching surface VTU exports (`export_vtu.rs`).
pub const VTU_FATIGUE_LOG_LIFE: &str = "fatigue_log_life_log10_n_";
/// Point-data name of Miner fatigue damage, matching surface VTU exports (`export_vtu.rs`).
pub const VTU_FATIGUE_DAMAGE: &str = "fatigue_damage";
/// Point-data name of fatigue safety factor, matching surface VTU exports (`export_vtu.rs`).
pub const VTU_FATIGUE_SF: &str = "fatigue_sf";
/// Cell-data name of each cell's peak unaveraged von Mises stress (Pa): the largest von Mises
/// stress at any node of the element's own stress (a surface triangle's three corners, a
/// tetrahedron's nodes).
pub const VTU_VON_MISES_UNAVG_CELL: &str = "von_mises_unavg_cell_pa";
/// Cell-data name of [`VTU_VON_MISES_UNAVG_CELL`]'s values under the volume export's original
/// name, kept for readers of older `mesh.vtu` files.
pub const VTU_VON_MISES_ELEM_MAX: &str = "von_mises_elem_max_pa";
/// Point-data name of the SIMP topology density (dimensionless, 1 component), matching surface
/// VTU exports.
pub const VTU_DENSITY: &str = "density";
/// Field-data name of the sigma level of a random vibration volume export (`3`: its stresses and
/// displacements are the 3σ peak). The surface export says which frame is which by label instead.
pub const VTU_SIGMA_LEVEL: &str = "sigma_level";

/// One canonical `.vtu` point array (audit E3): the surface field key ([`fx_sim_wire`]'s
/// `NamedScalarField::name`) and the `DataArray` name and unit it is written under, one component,
/// in every `.vtu` export, surface or volume.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CanonicalVtuArray {
    /// The surface field key (`"disp_mag"`, `fx_sim_wire::FIELD_TEMPERATURE`, ...).
    pub wire_field: &'static str,
    /// The `DataArray` `Name` (it carries the unit).
    pub name: &'static str,
    /// The unit of the values (the surface field's `unit`; `""` when dimensionless).
    pub unit: &'static str,
}

/// The one shared list of scalar point-array names (E3). SolidCraft's surface export
/// (`export_vtu.rs`, `CANONICAL_VTU_FIELDS`) writes each surface field under this name; the volume
/// exports here write the same quantities under the same names. Besides these scalars, both write
/// the vectors [`VTU_DISPLACEMENT`] and (from the three heat-flux components)
/// [`VTU_HEAT_FLUX_VECTOR`], and the cell array [`VTU_VON_MISES_UNAVG_CELL`].
pub const CANONICAL_VTU_ARRAYS: &[CanonicalVtuArray] = &[
    CanonicalVtuArray { wire_field: "von_mises_avg", name: VTU_VON_MISES_AVG, unit: "Pa" },
    CanonicalVtuArray { wire_field: "principal_max", name: VTU_PRINCIPAL_MAX, unit: "Pa" },
    CanonicalVtuArray { wire_field: "principal_min", name: VTU_PRINCIPAL_MIN, unit: "Pa" },
    CanonicalVtuArray { wire_field: "disp_mag", name: VTU_DISP_MAG, unit: "m" },
    CanonicalVtuArray { wire_field: "disp_x", name: VTU_DISP_COMPONENTS[0], unit: "m" },
    CanonicalVtuArray { wire_field: "disp_y", name: VTU_DISP_COMPONENTS[1], unit: "m" },
    CanonicalVtuArray { wire_field: "disp_z", name: VTU_DISP_COMPONENTS[2], unit: "m" },
    CanonicalVtuArray { wire_field: fx_sim_wire::FIELD_TEMPERATURE, name: VTU_TEMPERATURE, unit: "C" },
    CanonicalVtuArray { wire_field: fx_sim_wire::FIELD_HEAT_FLUX_MAG, name: VTU_HEAT_FLUX, unit: "W/m^2" },
    CanonicalVtuArray { wire_field: fx_sim_wire::FIELD_HEAT_FLUX_X, name: VTU_HEAT_FLUX_COMPONENTS[0], unit: "W/m^2" },
    CanonicalVtuArray { wire_field: fx_sim_wire::FIELD_HEAT_FLUX_Y, name: VTU_HEAT_FLUX_COMPONENTS[1], unit: "W/m^2" },
    CanonicalVtuArray { wire_field: fx_sim_wire::FIELD_HEAT_FLUX_Z, name: VTU_HEAT_FLUX_COMPONENTS[2], unit: "W/m^2" },
    CanonicalVtuArray { wire_field: fx_sim_wire::FIELD_PLASTIC_STRAIN, name: VTU_PLASTIC_STRAIN, unit: "" },
    CanonicalVtuArray { wire_field: fx_sim_wire::FIELD_CONTACT_PRESSURE, name: VTU_CONTACT_PRESSURE, unit: "Pa" },
    CanonicalVtuArray { wire_field: fx_sim_wire::FIELD_FATIGUE_LOG_LIFE, name: VTU_FATIGUE_LOG_LIFE, unit: "log10(N)" },
    CanonicalVtuArray { wire_field: fx_sim_wire::FIELD_FATIGUE_DAMAGE, name: VTU_FATIGUE_DAMAGE, unit: "" },
    CanonicalVtuArray { wire_field: fx_sim_wire::FIELD_FATIGUE_SF, name: VTU_FATIGUE_SF, unit: "" },
    CanonicalVtuArray { wire_field: fx_sim_wire::FIELD_DENSITY, name: VTU_DENSITY, unit: "" },
];

/// The canonical point array of surface field `wire_field`, if it has one.
pub fn canonical_vtu_array(wire_field: &str) -> Option<CanonicalVtuArray> {
    CANONICAL_VTU_ARRAYS.iter().copied().find(|a| a.wire_field == wire_field)
}

/// The `DataArray` name of `name`: its canonical array's name when `name` is a surface field key
/// with one, else `name` itself.
fn vtu_name(name: &str) -> &str {
    canonical_vtu_array(name).map_or(name, |a| a.name)
}
/// The corner offsets `(i, j, k)` of a `VTK_VOXEL`'s eight points, in VTK's order: `x` fastest,
/// then `y`, then `z` (not `VTK_HEXAHEDRON`'s order, which runs round each face).
pub const VTK_VOXEL_CORNERS: [[usize; 3]; 8] = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1]];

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

/// One `Float64` scalar array of `values`, one per line.
fn scalar_array(out: &mut String, name: &str, values: impl Iterator<Item = f64>) -> std::fmt::Result {
    open_array(out, "Float64", Some(name), 1)?;
    for v in values {
        out.write_str("          ")?;
        num(out, v)?;
        out.write_char('\n')?;
    }
    close_array(out)
}

fn norm3(v: &[f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

/// The displacement point arrays of the surface export's static frame: [`VTU_DISPLACEMENT`]
/// (vector), [`VTU_DISP_MAG`] and the three [`VTU_DISP_COMPONENTS`] (m).
fn displacement_arrays(out: &mut String, displacement: &[[f64; 3]]) -> std::fmt::Result {
    float_array(out, Some(VTU_DISPLACEMENT), displacement)?;
    scalar_array(out, VTU_DISP_MAG, displacement.iter().map(norm3))?;
    for (c, name) in VTU_DISP_COMPONENTS.into_iter().enumerate() {
        scalar_array(out, name, displacement.iter().map(|u| u[c]))?;
    }
    Ok(())
}

/// The heat-flux point arrays of the surface export's thermal frame: [`VTU_HEAT_FLUX`] (the
/// magnitude), the three [`VTU_HEAT_FLUX_COMPONENTS`] and [`VTU_HEAT_FLUX_VECTOR`] (W/m²).
fn heat_flux_arrays(out: &mut String, heat_flux_w_m2: &[[f64; 3]]) -> std::fmt::Result {
    scalar_array(out, VTU_HEAT_FLUX, heat_flux_w_m2.iter().map(norm3))?;
    for (c, name) in VTU_HEAT_FLUX_COMPONENTS.into_iter().enumerate() {
        scalar_array(out, name, heat_flux_w_m2.iter().map(|q| q[c]))?;
    }
    float_array(out, Some(VTU_HEAT_FLUX_VECTOR), heat_flux_w_m2)
}

/// A static solve's point arrays, as the surface export's static frame has them: the
/// [`displacement_arrays`], then [`VTU_VON_MISES_AVG`], [`VTU_PRINCIPAL_MAX`] and
/// [`VTU_PRINCIPAL_MIN`].
fn structural_point_arrays(out: &mut String, f: &VolumeFields) -> std::fmt::Result {
    displacement_arrays(out, &f.displacement)?;
    float_array(out, Some(VTU_VON_MISES_AVG), &f.von_mises_avg)?;
    float_array(out, Some(VTU_PRINCIPAL_MAX), &f.principal_max)?;
    float_array(out, Some(VTU_PRINCIPAL_MIN), &f.principal_min)
}

/// A static solve's cell arrays: [`VTU_VON_MISES_UNAVG_CELL`] (the surface export's name) and the
/// same values as [`VTU_VON_MISES_ELEM_MAX`].
fn structural_cell_arrays(out: &mut String, f: &VolumeFields) -> std::fmt::Result {
    float_array(out, Some(VTU_VON_MISES_UNAVG_CELL), &f.elem_max_von_mises)?;
    float_array(out, Some(VTU_VON_MISES_ELEM_MAX), &f.elem_max_von_mises)
}

/// `Err` unless `body_ids` is empty (one body) or names the body of every cell.
fn check_body_ids(qmesh: &QualityMesh, body_ids: &[i32]) -> Result<(), WorkerError> {
    if body_ids.is_empty() || body_ids.len() == qmesh.elements.len() {
        Ok(())
    } else {
        Err(WorkerError::Internal(format!("{} body ids for {} cells in mesh.vtu", body_ids.len(), qmesh.elements.len())))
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
        let peak = es.map_or(0.0, |es| es.nodal.iter().map(fieldcraft_fem::von_mises).filter(|v| v.is_finite()).fold(0.0, f64::max));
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
/// Point data, the arrays (names, units, components) of the surface export's static frame:
/// `Displacement` (vector), `disp_mag_m`, `disp_x_m`, `disp_y_m`, `disp_z_m`, then the nodal
/// averages `von_mises_avg_pa`, `principal_max_pa`, `principal_min_pa`. Cell data:
/// `von_mises_unavg_cell_pa`, the largest von Mises stress at any node of the element's own
/// (unaveraged) stress, the same values again as `von_mises_elem_max_pa` (the name older files
/// used), and for a multi-body assembly (`body_ids` not empty) `body_id`, the 0-based body of
/// each cell.
pub fn volume_vtu(qmesh: &QualityMesh, res: &StaticResult, body_ids: &[i32]) -> Result<String, WorkerError> {
    static_document(qmesh, res, body_ids, &[], &[])
}

/// The final design of a topology optimization (Phase 5D): everything [`volume_vtu`] writes,
/// then the point data [`VTU_DENSITY`] (the node-averaged SIMP density, `density[i]` at mesh node
/// `i`, as the surface export names it) and the cell data `Density_elem` (each element's own
/// density, `element_density[e]`).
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
    static_document(qmesh, res, body_ids, &[(VTU_DENSITY, column(density))], &[("Density_elem", column(element_density))])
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
    let mut extra = vec![(VTU_PLASTIC_STRAIN, column("plastic strain", peeq)?)];
    if let Some(p) = contact_pressure {
        extra.push((VTU_CONTACT_PRESSURE, column("contact pressure", p)?));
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
        writeln!(out, "      <PointData Vectors=\"{VTU_DISPLACEMENT}\" Scalars=\"{VTU_VON_MISES_AVG}\">")?;
        structural_point_arrays(out, &f)?;
        for (name, values) in extra {
            float_array(out, Some(name), values)?;
        }
        out.write_str("      </PointData>\n")?;

        writeln!(out, "      <CellData Scalars=\"{VTU_VON_MISES_ELEM_MAX}\">")?;
        structural_cell_arrays(out, &f)?;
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
/// flux vector at mesh node `i`. Point data, the arrays (names, units, components) of the surface
/// export's thermal frame: `Temperature_C`, `HeatFlux_W_m2` (the magnitude), `heat_flux_x_w_m_2`,
/// `heat_flux_y_w_m_2`, `heat_flux_z_w_m_2` and `HeatFlux_Vector_W_m2` (vector); a thermal stress
/// study (`stress` set) adds [`volume_vtu`]'s point arrays (`Displacement`, its magnitude and
/// components, the stresses) and its cell data `von_mises_unavg_cell_pa` and
/// `von_mises_elem_max_pa`. A multi-body assembly (`body_ids` not empty) also has the cell data
/// `body_id`.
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
    let f = stress.map(|res| volume_fields(qmesh, res));
    document(qmesh, |out| {
        let vectors = if f.is_some() { VTU_DISPLACEMENT } else { VTU_HEAT_FLUX_VECTOR };
        writeln!(out, "      <PointData Vectors=\"{vectors}\" Scalars=\"{VTU_TEMPERATURE}\">")?;
        scalar_array(out, VTU_TEMPERATURE, temperature_c.iter().copied())?;
        heat_flux_arrays(out, heat_flux_w_m2)?;
        if let Some(f) = &f {
            structural_point_arrays(out, f)?;
        }
        out.write_str("      </PointData>\n")?;
        match &f {
            Some(f) => {
                writeln!(out, "      <CellData Scalars=\"{VTU_VON_MISES_ELEM_MAX}\">")?;
                structural_cell_arrays(out, f)?;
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
pub fn harmonic_volume_vtu(qmesh: &QualityMesh, shape: &[[f64; 3]], amplitude: &[[f64; 3]], body_ids: &[i32]) -> Result<String, WorkerError> {
    check_body_ids(qmesh, body_ids)?;
    let n = qmesh.points.len();
    if shape.len() != n || amplitude.len() != n {
        return Err(WorkerError::Internal(format!("{} response vectors and {} amplitudes for {n} nodes in mesh.vtu", shape.len(), amplitude.len())));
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
/// Point data: `Displacement` (vector, the default); with `displacement_scalars` (a solved
/// displacement, not a statistical one) its magnitude and components as the surface export's
/// static frame has them ([`VTU_DISP_MAG`], [`VTU_DISP_COMPONENTS`]); then each of `scalars` (the
/// first is the default scalar). A scalar named by a surface field key with a canonical array
/// ([`canonical_vtu_array`], e.g. `von_mises_avg`) is written under that array's name, so the
/// volume export names it as the surface export does; any other name is written as given. A
/// multi-body assembly (`body_ids` not empty) also has the cell data `body_id`.
pub fn fields_volume_vtu(
    qmesh: &QualityMesh,
    displacement: &[[f64; 3]],
    displacement_scalars: bool,
    scalars: &[(&str, &[f64])],
    body_ids: &[i32],
) -> Result<String, WorkerError> {
    fields_document(qmesh, displacement, displacement_scalars, scalars, body_ids, &[])
}

/// A random vibration study's volume mesh (Phase 5B) at its 3σ state, as the surface export's
/// 3σ frame names it: `displacement` is the 3σ displacement (point data `Displacement`, not a
/// solved one, so no magnitude or components are derived from it), and `scalars` are written as
/// [`fields_volume_vtu`] writes them, so the caller passes the canonical wire keys (`von_mises_avg`
/// first, the default scalar; `disp_mag`, `disp_x`, `disp_y`, `disp_z`). The field data
/// [`VTU_SIGMA_LEVEL`] is `3`, so the file says which sigma level its canonical arrays hold.
pub fn psd_volume_vtu(qmesh: &QualityMesh, displacement: &[[f64; 3]], scalars: &[(&str, &[f64])], body_ids: &[i32]) -> Result<String, WorkerError> {
    fields_document(qmesh, displacement, false, scalars, body_ids, &[(VTU_SIGMA_LEVEL, 3)])
}

/// [`fields_volume_vtu`] and [`psd_volume_vtu`]: the point data, cell data and `field_data`.
fn fields_document(
    qmesh: &QualityMesh,
    displacement: &[[f64; 3]],
    displacement_scalars: bool,
    scalars: &[(&str, &[f64])],
    body_ids: &[i32],
    field_data: &[(&str, i32)],
) -> Result<String, WorkerError> {
    check_body_ids(qmesh, body_ids)?;
    let n = qmesh.points.len();
    if displacement.len() != n {
        return Err(WorkerError::Internal(format!("{} displacements for {n} nodes in mesh.vtu", displacement.len())));
    }
    if let Some((name, values)) = scalars.iter().find(|(_, v)| v.len() != n) {
        return Err(WorkerError::Internal(format!("{} values of '{name}' for {n} nodes in mesh.vtu", values.len())));
    }
    document_with_field_data(qmesh, field_data, |out| {
        match scalars.first() {
            Some((first, _)) => writeln!(out, "      <PointData Vectors=\"{VTU_DISPLACEMENT}\" Scalars=\"{}\">", vtu_name(first))?,
            None => writeln!(out, "      <PointData Vectors=\"{VTU_DISPLACEMENT}\">")?,
        }
        if displacement_scalars {
            displacement_arrays(out, displacement)?;
        } else {
            float_array(out, Some(VTU_DISPLACEMENT), displacement)?;
        }
        for (name, values) in scalars {
            scalar_array(out, vtu_name(name), values.iter().copied())?;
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

/// A CFD flow lattice and its values, one per cell; cell `(i, j, k)` (`i < cells[0]` and so on)
/// is index `i + cells[0] (j + cells[1] k)` and spans `origin + (i, j, k) spacing` to
/// `origin + (i + 1, j + 1, k + 1) spacing`.
pub struct LatticeCells<'a> {
    pub origin: [f64; 3],
    pub spacing: f64,
    pub cells: [usize; 3],
    /// Velocity in m/s (written as zero in solid cells).
    pub velocity_m_s: &'a [[f32; 3]],
    /// Gauge pressure in Pa.
    pub pressure_pa: &'a [f32],
    /// Temperature in °C, for a study with heat.
    pub temperature_c: Option<&'a [f64]>,
    /// Whether the flow may not enter the cell (a body, or outside an internal flow's passage).
    pub solid: &'a [bool],
    /// The 0-based body whose volume holds the cell, `-1` for none.
    pub body_id: &'a [i32],
}

/// Largest `|coordinate| / spacing` of a lattice whose corner points are written in single
/// precision. A coordinate `x` rounds to `f32` within `|x| 2⁻²⁴`, so within `2¹²` cells of the
/// origin a corner moves by at most `2⁻¹²` of a cell: each voxel edge stays within `2⁻¹¹` (0.05%)
/// of the spacing and its volume within about 0.15% of `h³`. A lattice is planned round the
/// parts, so it reaches tens of cells from the origin (the CFD demo: under 50, a few millionths of
/// a cell); one farther out (a fine lattice round a part placed far from the origin) writes
/// `Float64` points instead.
const F32_POINTS_REACH: f64 = 4096.0;

/// Where a lattice array goes in the document.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Section {
    CellData,
    Points,
    Cells,
}

/// One array of the appended block: its XML attributes, its byte length and how to write its
/// little-endian bytes.
struct Appended<'a> {
    section: Section,
    ty: &'static str,
    name: &'static str,
    components: usize,
    bytes: usize,
    fill: Fill<'a>,
}

/// Appends an array's little-endian bytes.
type Fill<'a> = Box<dyn Fn(&mut Vec<u8>) + 'a>;

/// A CFD flow lattice as a VTK XML UnstructuredGrid document (SI units, temperatures in °C): one
/// `VTK_VOXEL` per lattice cell, fluid and solid, on points at the cell corners (shared between
/// neighbouring cells, `x` fastest, then `y`, then `z`).
///
/// Cell data: `Velocity_m_s` (vector, the default; zero in solid cells), `Speed_m_s` (its
/// magnitude, the default scalar), `Pressure_Pa`, with heat `Temperature_C` (all `Float32`, as the
/// lattice holds them), then `solid` (`Int8`: `1` where the flow may not enter, `0` in the fluid)
/// and `body_id` (`Int32`, as in the other volume exports, so an assembly of any size fits: the
/// 0-based body whose volume holds the cell, `-1` for none).
///
/// Unlike the other volume exports (ASCII), the lattice is written in VTK XML's appended raw
/// binary form, as it has several times more cells than a solid mesh: the XML part (version
/// `1.0`, `header_type="UInt64"`) names every array with `format="appended"` and its `offset`,
/// then `<AppendedData encoding="raw">_` is followed by each array in turn, a `UInt64` byte count
/// and its little-endian values. The `_` right after that tag is the only marker; the XML before
/// it is ordinary text. The points are `Float32` (exact to a small share of a cell, see
/// [`F32_POINTS_REACH`]) or else `Float64`; `connectivity` and `offsets` are `Int32`, `types`
/// `UInt8`. About 80 bytes a cell.
pub fn lattice_volume_vtu(l: &LatticeCells<'_>) -> Result<Vec<u8>, WorkerError> {
    let [nx, ny, nz] = l.cells;
    let too_large = || WorkerError::Internal("the lattice is too large for mesh.vtu".into());
    let cells = nx.checked_mul(ny).and_then(|c| c.checked_mul(nz)).ok_or_else(too_large)?;
    let points = (nx + 1).checked_mul(ny + 1).and_then(|c| c.checked_mul(nz + 1)).ok_or_else(too_large)?;
    if !(l.spacing.is_finite() && l.spacing > 0.0 && l.origin.iter().all(|v| v.is_finite())) {
        return Err(WorkerError::Internal(format!("a lattice spacing of {} m at {:?} in mesh.vtu", l.spacing, l.origin)));
    }
    // `Int32` connectivity and offsets: every point index and the last offset `8 · cells` fit.
    let int32 = |n: usize| i32::try_from(n).ok();
    let (Some(_), Some(_)) = (int32(points), cells.checked_mul(8).and_then(int32)) else {
        return Err(WorkerError::Internal(format!("{cells} cells and {points} points are past the Int32 indices of mesh.vtu")));
    };
    let lengths = [l.velocity_m_s.len(), l.pressure_pa.len(), l.solid.len(), l.body_id.len(), l.temperature_c.map_or(cells, <[f64]>::len)];
    if lengths.iter().any(|&n| n != cells) {
        return Err(WorkerError::Internal(format!("{lengths:?} lattice values for {cells} cells in mesh.vtu")));
    }

    let coordinate = move |a: usize, i: usize| l.origin[a] + i as f64 * l.spacing;
    let reach = (0..3).map(|a| coordinate(a, 0).abs().max(coordinate(a, l.cells[a]).abs())).fold(0.0, f64::max);
    let f32_points = reach / l.spacing <= F32_POINTS_REACH;
    let corners = move |out: &mut Vec<u8>, write: &dyn Fn(&mut Vec<u8>, f64)| {
        for k in 0..=nz {
            for j in 0..=ny {
                for i in 0..=nx {
                    write(out, coordinate(0, i));
                    write(out, coordinate(1, j));
                    write(out, coordinate(2, k));
                }
            }
        }
    };
    let velocity =
        move |c: usize| if l.solid.get(c).copied().unwrap_or(true) { [0.0; 3] } else { l.velocity_m_s.get(c).copied().unwrap_or_default() };
    let f32s = |out: &mut Vec<u8>, v: f32| out.extend_from_slice(&v.to_le_bytes());
    let i32s = |out: &mut Vec<u8>, v: usize| out.extend_from_slice(&i32::try_from(v).unwrap_or(i32::MAX).to_le_bytes());

    let mut arrays: Vec<Appended<'_>> = vec![
        Appended {
            section: Section::CellData,
            ty: "Float32",
            name: "Velocity_m_s",
            components: 3,
            bytes: 12 * cells,
            fill: Box::new(move |out| (0..cells).flat_map(velocity).for_each(|v| f32s(out, v))),
        },
        Appended {
            section: Section::CellData,
            ty: "Float32",
            name: "Speed_m_s",
            components: 1,
            bytes: 4 * cells,
            fill: Box::new(move |out| {
                for c in 0..cells {
                    let v = velocity(c).map(f64::from);
                    f32s(out, (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt() as f32);
                }
            }),
        },
        Appended {
            section: Section::CellData,
            ty: "Float32",
            name: "Pressure_Pa",
            components: 1,
            bytes: 4 * cells,
            fill: Box::new(move |out| l.pressure_pa.iter().for_each(|&v| f32s(out, v))),
        },
    ];
    if let Some(t) = l.temperature_c {
        arrays.push(Appended {
            section: Section::CellData,
            ty: "Float32",
            name: "Temperature_C",
            components: 1,
            bytes: 4 * cells,
            fill: Box::new(move |out| t.iter().for_each(|&v| f32s(out, v as f32))),
        });
    }
    arrays.extend([
        Appended {
            section: Section::CellData,
            ty: "Int8",
            name: "solid",
            components: 1,
            bytes: cells,
            fill: Box::new(move |out| out.extend(l.solid.iter().map(|&s| u8::from(s)))),
        },
        Appended {
            section: Section::CellData,
            ty: "Int32",
            name: "body_id",
            components: 1,
            bytes: 4 * cells,
            fill: Box::new(move |out| l.body_id.iter().for_each(|&b| out.extend_from_slice(&b.to_le_bytes()))),
        },
        if f32_points {
            Appended {
                section: Section::Points,
                ty: "Float32",
                name: "Points",
                components: 3,
                bytes: 12 * points,
                fill: Box::new(move |out| corners(out, &|out, x| f32s(out, x as f32))),
            }
        } else {
            Appended {
                section: Section::Points,
                ty: "Float64",
                name: "Points",
                components: 3,
                bytes: 24 * points,
                fill: Box::new(move |out| corners(out, &|out, x| out.extend_from_slice(&x.to_le_bytes()))),
            }
        },
        Appended {
            section: Section::Cells,
            ty: "Int32",
            name: "connectivity",
            components: 1,
            bytes: 32 * cells,
            fill: Box::new(move |out| {
                let point = |i: usize, j: usize, k: usize| i + (nx + 1) * (j + (ny + 1) * k);
                for k in 0..nz {
                    for j in 0..ny {
                        for i in 0..nx {
                            for [di, dj, dk] in VTK_VOXEL_CORNERS {
                                i32s(out, point(i + di, j + dj, k + dk));
                            }
                        }
                    }
                }
            }),
        },
        Appended {
            section: Section::Cells,
            ty: "Int32",
            name: "offsets",
            components: 1,
            bytes: 4 * cells,
            fill: Box::new(move |out| (1..=cells).for_each(|c| i32s(out, 8 * c))),
        },
        Appended {
            section: Section::Cells,
            ty: "UInt8",
            name: "types",
            components: 1,
            bytes: cells,
            fill: Box::new(move |out| out.resize(out.len() + cells, VTK_VOXEL)),
        },
    ]);

    let mut xml = String::new();
    lattice_xml(&mut xml, &arrays, points, cells).map_err(|e| WorkerError::Internal(format!("could not format mesh.vtu: {e}")))?;
    let block: usize = arrays.iter().map(|a| 8 + a.bytes).sum();
    let mut out = Vec::with_capacity(xml.len() + block + 32);
    out.extend_from_slice(xml.as_bytes());
    for a in &arrays {
        out.extend_from_slice(&(a.bytes as u64).to_le_bytes());
        let start = out.len();
        (a.fill)(&mut out);
        if out.len() - start != a.bytes {
            return Err(WorkerError::Internal(format!("mesh.vtu array {} wrote {} bytes, not {}", a.name, out.len() - start, a.bytes)));
        }
    }
    out.extend_from_slice(b"\n  </AppendedData>\n</VTKFile>\n");
    Ok(out)
}

/// The XML part of [`lattice_volume_vtu`]'s document, up to and including the `_` that starts
/// the appended block; each array's `offset` counts the bytes of the arrays before it, each with
/// its 8-byte count.
fn lattice_xml(out: &mut String, arrays: &[Appended<'_>], points: usize, cells: usize) -> std::fmt::Result {
    out.write_str("<?xml version=\"1.0\"?>\n")?;
    out.write_str("<VTKFile type=\"UnstructuredGrid\" version=\"1.0\" byte_order=\"LittleEndian\" header_type=\"UInt64\">\n")?;
    out.write_str("  <UnstructuredGrid>\n")?;
    writeln!(out, "    <Piece NumberOfPoints=\"{points}\" NumberOfCells=\"{cells}\">")?;
    let mut offset = 0usize;
    for (section, open, close) in [
        (Section::CellData, "      <CellData Vectors=\"Velocity_m_s\" Scalars=\"Speed_m_s\">\n", "      </CellData>\n"),
        (Section::Points, "      <Points>\n", "      </Points>\n"),
        (Section::Cells, "      <Cells>\n", "      </Cells>\n"),
    ] {
        out.write_str(open)?;
        for a in arrays {
            // The arrays are listed section by section, so the XML order is the block order.
            if a.section == section {
                write!(out, "        <DataArray type=\"{}\" Name=\"{}\"", a.ty, a.name)?;
                if a.components > 1 {
                    write!(out, " NumberOfComponents=\"{}\"", a.components)?;
                }
                writeln!(out, " format=\"appended\" offset=\"{offset}\"/>")?;
                offset += 8 + a.bytes;
            }
        }
        out.write_str(close)?;
    }
    out.write_str("    </Piece>\n")?;
    out.write_str("  </UnstructuredGrid>\n")?;
    out.write_str("  <AppendedData encoding=\"raw\">_")
}

/// A whole `.vtu` document of `qmesh`; `data` writes its `<PointData>` / `<CellData>` sections.
fn document(qmesh: &QualityMesh, data: impl FnOnce(&mut String) -> std::fmt::Result) -> Result<String, WorkerError> {
    document_with_field_data(qmesh, &[], data)
}

/// [`document`] with the `Int32` field-data scalars `field_data` (`(name, value)`) before the piece.
fn document_with_field_data(
    qmesh: &QualityMesh,
    field_data: &[(&str, i32)],
    data: impl FnOnce(&mut String) -> std::fmt::Result,
) -> Result<String, WorkerError> {
    let (cell_type, map) = cell_layout(qmesh.kind)?;
    let mut connectivity = Vec::with_capacity(qmesh.elements.len() * map.len());
    for (e, conn) in qmesh.elements.iter().enumerate() {
        for &slot in map {
            let node = conn
                .get(slot)
                .copied()
                .filter(|&n| (n as usize) < qmesh.points.len())
                .ok_or_else(|| WorkerError::Internal(format!("element {} has no valid node in slot {slot}", e + 1)))?;
            connectivity.push(node);
        }
    }
    let mut out = String::new();
    write_document(&mut out, qmesh, cell_type, map.len(), &connectivity, field_data, data)
        .map_err(|e| WorkerError::Internal(format!("could not format mesh.vtu: {e}")))?;
    Ok(out)
}

fn write_document(
    out: &mut String,
    qmesh: &QualityMesh,
    cell_type: u8,
    nodes_per_cell: usize,
    connectivity: &[u32],
    field_data: &[(&str, i32)],
    data: impl FnOnce(&mut String) -> std::fmt::Result,
) -> std::fmt::Result {
    let cells = qmesh.elements.len();
    out.write_str("<?xml version=\"1.0\"?>\n")?;
    out.write_str("<VTKFile type=\"UnstructuredGrid\" version=\"0.1\" byte_order=\"LittleEndian\">\n")?;
    out.write_str("  <UnstructuredGrid>\n")?;
    if !field_data.is_empty() {
        out.write_str("    <FieldData>\n")?;
        for (name, value) in field_data {
            writeln!(out, "      <DataArray type=\"Int32\" Name=\"{name}\" NumberOfTuples=\"1\" format=\"ascii\">")?;
            writeln!(out, "        {value}")?;
            out.write_str("      </DataArray>\n")?;
        }
        out.write_str("    </FieldData>\n")?;
    }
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

/// Slice the body between `<tag...>` and `</tag>` in an ASCII VTU document.
#[cfg(test)]
fn xml_section<'a>(doc: &'a str, tag: &str) -> Option<&'a str> {
    let open = format!("<{tag}");
    let close = format!("</{tag}>");
    let start = doc.find(&open)?;
    let rest = doc.get(start..)?;
    let body_start = rest.find('>')? + 1;
    let body = rest.get(body_start..)?;
    let body_end = body.find(&close)?;
    body.get(..body_end)
}

/// Parse an ASCII `<DataArray ... Name="{name}" ...>` inside `section` as `f64` values.
#[cfg(test)]
fn parse_section_array_f64(section: &str, name: &str) -> Option<Vec<f64>> {
    let needle = format!("Name=\"{name}\"");
    let at = section.find(&needle)?;
    let rest = section.get(at..)?;
    let body_start = rest.find('>')? + 1;
    let body = rest.get(body_start..)?;
    let body_end = body.find("</DataArray>")?;
    let text = body.get(..body_end)?;
    text.split_whitespace().map(|tok| tok.parse::<f64>().ok()).collect()
}

/// Extract a named scalar `<DataArray>` from the `<PointData>` section of an ASCII VTU document.
#[cfg(test)]
pub fn extract_point_scalar(doc: &str, name: &str) -> Option<Vec<f64>> {
    let section = xml_section(doc, "PointData")?;
    parse_section_array_f64(section, name)
}

/// A test-only reader of [`lattice_volume_vtu`]'s appended raw binary documents.
#[cfg(test)]
pub(crate) mod appended {
    use std::collections::BTreeMap;

    /// One decoded array: its VTK type, its components and its values.
    pub struct Array {
        pub ty: String,
        pub components: usize,
        pub values: Vec<f64>,
    }

    /// A decoded document: the XML part, the `Piece`'s counts and every array by name.
    pub struct Document {
        pub xml: String,
        pub points: usize,
        pub cells: usize,
        pub arrays: BTreeMap<String, Array>,
    }

    impl Document {
        pub fn get(&self, name: &str) -> &Array {
            self.arrays.get(name).unwrap_or_else(|| panic!("no array {name}"))
        }
    }

    fn attribute<'a>(tag: &'a str, key: &str) -> Option<&'a str> {
        let at = tag.find(&format!(" {key}=\""))? + key.len() + 3;
        tag.get(at..).and_then(|rest| rest.split('"').next())
    }

    /// Decode `doc`, walking the arrays in XML order and checking that each `offset` is where the
    /// block's previous array (its 8-byte count and its bytes) ends, and that the last one ends at
    /// `</AppendedData>`.
    pub fn read(doc: &[u8]) -> Document {
        const MARKER: &[u8] = b"<AppendedData encoding=\"raw\">_";
        const TAIL: &[u8] = b"\n  </AppendedData>\n</VTKFile>\n";
        let at = doc.windows(MARKER.len()).position(|w| w == MARKER).expect("an appended block");
        let xml = std::str::from_utf8(&doc[..at]).expect("the XML part is text").to_owned();
        assert!(xml.contains("<VTKFile type=\"UnstructuredGrid\" version=\"1.0\" byte_order=\"LittleEndian\" header_type=\"UInt64\">"), "{xml}");
        assert!(doc.ends_with(TAIL));
        let (base, end) = (at + MARKER.len(), doc.len() - TAIL.len());
        let piece = xml.split("<Piece").nth(1).expect("a piece");
        let count = |key: &str| attribute(piece, key).and_then(|v| v.parse().ok()).expect("a piece count");
        let (points, cells) = (count("NumberOfPoints"), count("NumberOfCells"));
        let mut arrays = BTreeMap::new();
        let mut next = 0usize;
        for tag in xml.split("<DataArray").skip(1) {
            let tag = &tag[..tag.find("/>").expect("an empty DataArray element")];
            let (name, ty) = (attribute(tag, "Name").expect("a name"), attribute(tag, "type").expect("a type"));
            assert_eq!(attribute(tag, "format"), Some("appended"), "{name}");
            let offset: usize = attribute(tag, "offset").and_then(|v| v.parse().ok()).expect("an offset");
            assert_eq!(offset, next, "{name}: its offset is where the previous array ends");
            let start = base + offset;
            let bytes = u64::from_le_bytes(doc[start..start + 8].try_into().expect("8 bytes")) as usize;
            let data = &doc[start + 8..start + 8 + bytes];
            let width = match ty {
                "Float64" => 8,
                "Float32" | "Int32" => 4,
                "Int8" | "UInt8" => 1,
                other => panic!("type {other}"),
            };
            let components = attribute(tag, "NumberOfComponents").map_or(1, |v| v.parse().expect("components"));
            assert_eq!(bytes % (width * components), 0, "{name}");
            let values = data
                .chunks_exact(width)
                .map(|b| match ty {
                    "Float64" => f64::from_le_bytes(b.try_into().expect("8")),
                    "Float32" => f64::from(f32::from_le_bytes(b.try_into().expect("4"))),
                    "Int32" => f64::from(i32::from_le_bytes(b.try_into().expect("4"))),
                    "Int8" => f64::from(b[0] as i8),
                    _ => f64::from(b[0]),
                })
                .collect();
            arrays.insert(name.to_owned(), Array { ty: ty.to_owned(), components, values });
            next = offset + 8 + bytes;
        }
        assert_eq!(base + next, end, "the last array ends at </AppendedData>");
        Document { xml, points, cells, arrays }
    }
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

    /// A two-cell lattice along x: twelve shared corner points, x fastest, and each voxel's
    /// corners in VTK's order; the solid cell's velocity is written as zero whatever it held. The
    /// appended block holds every array at the offset its XML names, in the declared types.
    #[test]
    fn a_lattice_writes_shared_voxel_corners_in_vtk_order() {
        let lattice = |origin: [f64; 3]| LatticeCells {
            origin,
            spacing: 0.5,
            cells: [2, 1, 1],
            velocity_m_s: &[[3.0, 4.0, 0.0], [9.0, 9.0, 9.0]],
            pressure_pa: &[12.5, 0.0],
            temperature_c: Some(&[20.0, 85.25]),
            solid: &[false, true],
            body_id: &[-1, 0],
        };
        let doc = appended::read(&lattice_volume_vtu(&lattice([1.0, 2.0, 3.0])).expect("lattice document"));
        assert_eq!((doc.points, doc.cells), (12, 2));
        assert!(doc.xml.contains("<CellData Vectors=\"Velocity_m_s\" Scalars=\"Speed_m_s\">"));
        let values = |name: &str| doc.get(name).values.clone();
        let types: Vec<(&str, &str, usize)> = doc.arrays.iter().map(|(n, a)| (n.as_str(), a.ty.as_str(), a.components)).collect();
        assert_eq!(
            types,
            [
                ("Points", "Float32", 3),
                ("Pressure_Pa", "Float32", 1),
                ("Speed_m_s", "Float32", 1),
                ("Temperature_C", "Float32", 1),
                ("Velocity_m_s", "Float32", 3),
                ("body_id", "Int32", 1),
                ("connectivity", "Int32", 1),
                ("offsets", "Int32", 1),
                ("solid", "Int8", 1),
                ("types", "UInt8", 1),
            ]
        );
        assert_eq!(values("connectivity"), [0, 1, 3, 4, 6, 7, 9, 10, 1, 2, 4, 5, 7, 8, 10, 11].map(f64::from));
        assert_eq!(values("offsets"), [8.0, 16.0]);
        assert_eq!(values("types"), [11.0, 11.0]);
        let corner = |x: f64, y: f64, z: f64| [x, y, z];
        let expected: Vec<f64> = (0..2)
            .flat_map(|k| (0..2).flat_map(move |j| (0..3).map(move |i| corner(1.0 + 0.5 * i as f64, 2.0 + 0.5 * j as f64, 3.0 + 0.5 * k as f64))))
            .flatten()
            .collect();
        assert_eq!(values("Points"), expected);
        assert_eq!(values("Velocity_m_s"), [3.0, 4.0, 0.0, 0.0, 0.0, 0.0]);
        assert_eq!(values("Speed_m_s"), [5.0, 0.0]);
        assert_eq!(values("Pressure_Pa"), [12.5, 0.0]);
        assert_eq!(values("Temperature_C"), [20.0, 85.25]);
        assert_eq!(values("solid"), [0.0, 1.0]);
        assert_eq!(values("body_id"), [-1.0, 0.0]);
        for (k, [i, j, l]) in VTK_VOXEL_CORNERS.iter().enumerate() {
            assert_eq!(i + 2 * j + 4 * l, k, "x fastest, then y, then z");
        }
        // Far from the origin (10⁴ cells out) single precision is too coarse: double points.
        let far = appended::read(&lattice_volume_vtu(&lattice([5000.0, 2.0, 3.0])).expect("far lattice"));
        assert_eq!(far.get("Points").ty, "Float64");
        assert_eq!(far.get("Points").values.first(), Some(&5000.0));
        let short = LatticeCells {
            origin: [0.0; 3],
            spacing: 1.0,
            cells: [2, 1, 1],
            velocity_m_s: &[],
            pressure_pa: &[],
            temperature_c: None,
            solid: &[],
            body_id: &[],
        };
        assert!(lattice_volume_vtu(&short).is_err(), "missing values are an error");
    }

    /// A lattice whose point indices or offsets would pass `Int32` is refused, not wrapped.
    #[test]
    fn a_lattice_past_int32_indices_is_refused() {
        let huge = LatticeCells {
            origin: [0.0; 3],
            spacing: 1.0,
            cells: [1 << 11, 1 << 11, 1 << 10],
            velocity_m_s: &[],
            pressure_pa: &[],
            temperature_c: None,
            solid: &[],
            body_id: &[],
        };
        // 2³² cells: the last offset 2³⁵ (and the point count) is past `Int32`; refused before the
        // (empty) values are looked at.
        let err = lattice_volume_vtu(&huge).expect_err("refused");
        assert!(err.to_string().contains("past the Int32 indices"), "{err}");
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

    fn single_tet4_mesh() -> QualityMesh {
        use fieldcraft_mesh::tet::{QualityMesh, QualityReport};
        QualityMesh {
            kind: ElementKind::Tet4,
            points: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            elements: vec![vec![0, 1, 2, 3]],
            boundary: Vec::new(),
            report: QualityReport::default(),
        }
    }

    #[test]
    fn thermal_volume_vtu_separates_scalar_and_vector_heat_flux() {
        let qmesh = single_tet4_mesh();
        let temps = [20.0, 40.0, 60.0, 80.0];
        let flux = [[3.0, 4.0, 0.0], [0.0, 5.0, 12.0], [0.0, 0.0, 0.0], [-6.0, 0.0, 8.0]];
        let doc = thermal_volume_vtu(&qmesh, &temps, &flux, None, &[]).expect("thermal vtu");
        assert!(doc.contains("<PointData Vectors=\"HeatFlux_Vector_W_m2\" Scalars=\"Temperature_C\">"), "{doc}");
        assert!(doc.contains("Name=\"HeatFlux_W_m2\" format=\"ascii\""), "HeatFlux_W_m2 must be 1-component scalar: {doc}");
        assert!(
            doc.contains("Name=\"HeatFlux_Vector_W_m2\" NumberOfComponents=\"3\" format=\"ascii\""),
            "HeatFlux_Vector_W_m2 must be 3-component vector: {doc}"
        );
        let mag = extract_point_scalar(&doc, VTU_HEAT_FLUX).expect("scalar magnitude");
        assert_eq!(mag, vec![5.0, 13.0, 0.0, 10.0]);
        let vec_vals = extract_point_scalar(&doc, VTU_HEAT_FLUX_VECTOR).expect("vector components");
        assert_eq!(vec_vals, vec![3.0, 4.0, 0.0, 0.0, 5.0, 12.0, 0.0, 0.0, 0.0, -6.0, 0.0, 8.0]);
    }

    #[test]
    fn extract_point_scalar_reads_named_point_data_only() {
        let qmesh = single_tet4_mesh();
        let doc = fields_volume_vtu(&qmesh, &[[0.0; 3]; 4], false, &[("von_mises_avg_pa", &[1e7, 2e7, 3e7, 4e7])], &[1]).expect("fields vtu");
        assert_eq!(extract_point_scalar(&doc, "von_mises_avg_pa"), Some(vec![1e7, 2e7, 3e7, 4e7]));
        assert_eq!(extract_point_scalar(&doc, "body_id"), None, "cell arrays are not point scalars");
        assert_eq!(extract_point_scalar(&doc, "missing"), None);
    }

    // ------------------------------------------------------------ E3: surface ⊆ volume arrays

    use std::collections::BTreeMap;

    use fx_sim_wire::{FieldLocation, WireJob, WireSurfaceField};

    use crate::{FieldCraftBackend, SimBackend, no_progress};

    /// Surface `.vtu` arrays with no volume counterpart, as `(section, name, why)`.
    const SURFACE_ONLY: &[(&str, &str, &str)] = &[
        ("CellData", "cad_face_id", "the CAD face of each exterior triangle: a tetrahedron is not on one face"),
        ("FieldData", "frame_index", "which frame of the surface series was written: a volume export is one state"),
        ("FieldData", "frame_count", "how many frames the surface series has: a volume export is one state"),
    ];

    /// `(section, name) → NumberOfComponents` of the arrays SolidCraft's surface export
    /// (`export_vtu.rs`, `write_surface_vtu_frame_to`) writes for `field`, over all its frames:
    /// `Displacement` (only for a study that solves one: a thermal study's surface export writes
    /// it as all zeros, its volume export leaves it out), each node field under its canonical name,
    /// `HeatFlux_Vector_W_m2` from the three heat-flux components, `von_mises_unavg_cell_pa` from
    /// the corner von Mises field, and the [`SURFACE_ONLY`] arrays. Every node field must have a
    /// canonical array whose unit is the field's own.
    fn surface_arrays(field: &WireSurfaceField) -> BTreeMap<(&'static str, String), usize> {
        let nv = field.positions_m.len();
        let mut out = BTreeMap::new();
        for (section, name, _) in SURFACE_ONLY {
            out.insert((*section, (*name).to_string()), 1);
        }
        for frame in &field.frames {
            let node = || frame.fields.iter().filter(|f| f.location == FieldLocation::Node && f.values.len() == nv);
            for f in node() {
                let c = canonical_vtu_array(&f.name).unwrap_or_else(|| panic!("surface field `{}` has no canonical VTU array", f.name));
                assert_eq!(f.unit, c.unit, "surface field `{}` is in {} but its VTU array `{}` is in {}", f.name, f.unit, c.name, c.unit);
                out.insert(("PointData", c.name.to_string()), 1);
            }
            if node().any(|f| f.name == "disp_mag") {
                out.insert(("PointData", VTU_DISPLACEMENT.to_string()), 3);
            }
            let flux = [fx_sim_wire::FIELD_HEAT_FLUX_X, fx_sim_wire::FIELD_HEAT_FLUX_Y, fx_sim_wire::FIELD_HEAT_FLUX_Z];
            if flux.iter().all(|q| node().any(|f| f.name == *q)) {
                out.insert(("PointData", VTU_HEAT_FLUX_VECTOR.to_string()), 3);
            }
            if frame.fields.iter().any(|f| f.name == "von_mises_unavg" && f.location == FieldLocation::TriangleCorner) {
                out.insert(("CellData", VTU_VON_MISES_UNAVG_CELL.to_string()), 1);
            }
        }
        out
    }

    /// `(section, name) → NumberOfComponents` of the `<PointData>` and `<CellData>` arrays of an
    /// ASCII volume `.vtu`.
    fn volume_arrays(doc: &str) -> BTreeMap<(&'static str, String), usize> {
        let mut out = BTreeMap::new();
        for section in ["PointData", "CellData"] {
            let Some(body) = xml_section(doc, section) else { continue };
            for tag in body.split("<DataArray").skip(1) {
                let tag = &tag[..tag.find('>').expect("a closed DataArray tag")];
                let attr = |key: &str| tag.split(&format!(" {key}=\"")).nth(1).and_then(|r| r.split('"').next()).map(str::to_string);
                let name = attr("Name").expect("a named DataArray");
                let components = attr("NumberOfComponents").map_or(1, |c| c.parse().expect("a component count"));
                assert!(out.insert((section, name.clone()), components).is_none(), "{section} array `{name}` written twice");
            }
        }
        out
    }

    fn solve_with_volume(mut job: WireJob) -> (WireSurfaceField, String) {
        job.export_volume_vtu = true;
        let out = FieldCraftBackend.solve(&job, &mut no_progress()).unwrap_or_else(|e| panic!("{} solves: {e:?}", job.study_id));
        let doc = String::from_utf8(out.volume_vtu.expect("a volume VTU")).expect("an ASCII volume VTU");
        (out.surface_field, doc)
    }

    /// E3: for every analysis with both exports, each array of the surface `.vtu` (but the
    /// [`SURFACE_ONLY`] ones) is in the volume `.vtu` too, in the same section, under the same
    /// name (which carries the unit, checked against the surface field's own) and with the same
    /// component count. The new volume arrays hold the values their names say.
    #[test]
    fn e3_surface_vtu_arrays_are_a_subset_of_the_volume_vtu_arrays() {
        let mut drop_plastic = crate::drop_test::drop_block_job();
        drop_plastic.mesh = fx_sim_wire::WireMeshSettings { quadratic: false, ..crate::oracles::mesh(0.008) };
        let mut drop_elastic = drop_plastic.clone();
        drop_elastic.study_id = "drop-elastic".into();
        drop_plastic.material.hardening_modulus_pa = Some(2e9);
        let cases: Vec<(&str, WireJob)> = vec![
            ("static", crate::oracles::cantilever_job()),
            (
                "static + fatigue",
                crate::fatigue::oracle_bar_job(
                    "e3-fatigue",
                    300e6,
                    crate::fatigue::oracle_config(-1.0, fx_sim_wire::WireMeanStressCorrection::Goodman),
                ),
            ),
            ("thermal", crate::thermal::tied_conduction_job()),
            ("thermal stress", crate::thermal::constrained_bar_job()),
            ("transient thermal", crate::thermal::cooling_cube_job()),
            ("nonlinear static", crate::nonlinear::plastic_bar_job()),
            ("drop test", drop_elastic),
            ("plastic drop test", drop_plastic),
            ("random vibration", crate::psd::psd_cantilever_job()),
            ("topology", crate::oracles::topology_cantilever_job(false)),
        ];
        for (kind, job) in cases {
            let (surface, doc) = solve_with_volume(job);
            let want = surface_arrays(&surface);
            let have = volume_arrays(&doc);
            for ((section, name), components) in &want {
                if SURFACE_ONLY.iter().any(|(s, n, _)| s == section && n == name) {
                    continue;
                }
                assert_eq!(
                    have.get(&(*section, name.clone())),
                    Some(components),
                    "{kind}: surface {section} `{name}` ({components} components) not in the volume VTU: {have:?}"
                );
            }
            // The arrays E3 added hold what their names say.
            let point = |name: &str| extract_point_scalar(&doc, name).unwrap_or_else(|| panic!("{kind}: no `{name}`"));
            if want.contains_key(&("PointData", VTU_DISP_MAG.to_string())) {
                let u = point(VTU_DISPLACEMENT);
                let mag = point(VTU_DISP_MAG);
                assert_eq!(u.len(), 3 * mag.len());
                for (c, name) in VTU_DISP_COMPONENTS.into_iter().enumerate() {
                    let comp = point(name);
                    assert!(comp.iter().enumerate().all(|(i, v)| *v == u[3 * i + c]), "{kind}: `{name}` is not Displacement[{c}]");
                }
                assert!(
                    mag.iter().enumerate().all(|(i, m)| (m - norm3(&[u[3 * i], u[3 * i + 1], u[3 * i + 2]])).abs() <= 1e-12 * m.abs().max(1e-30))
                );
                let peak = mag.iter().copied().fold(0.0, f64::max);
                assert!(peak > 0.0, "{kind}: the displacement magnitude is all zero");
            }
            if want.contains_key(&("PointData", VTU_HEAT_FLUX_COMPONENTS[0].to_string())) {
                let q = point(VTU_HEAT_FLUX_VECTOR);
                let mag = point(VTU_HEAT_FLUX);
                for (c, name) in VTU_HEAT_FLUX_COMPONENTS.into_iter().enumerate() {
                    let comp = point(name);
                    assert!(comp.iter().enumerate().all(|(i, v)| *v == q[3 * i + c]), "{kind}: `{name}` is not HeatFlux_Vector_W_m2[{c}]");
                }
                assert!(mag.iter().copied().fold(0.0, f64::max) > 0.0, "{kind}: no heat flows");
            }
            if want.contains_key(&("CellData", VTU_VON_MISES_UNAVG_CELL.to_string())) {
                let cells = |name: &str| {
                    let body = xml_section(&doc, "CellData").expect("cell data");
                    parse_section_array_f64(body, name).unwrap_or_else(|| panic!("{kind}: no cell `{name}`"))
                };
                assert_eq!(cells(VTU_VON_MISES_UNAVG_CELL), cells(VTU_VON_MISES_ELEM_MAX), "{kind}: the two cell von Mises arrays differ");
            }
            if want.contains_key(&("PointData", VTU_DENSITY.to_string())) {
                let rho = point(VTU_DENSITY);
                assert!(rho.iter().all(|v| (0.0..=1.0).contains(v)), "{kind}: a density outside [0, 1]");
            }
            if kind == "random vibration" {
                // The canonical arrays hold the 3σ state: each is three times its 1σ array, node by node.
                for (three, one) in [(VTU_VON_MISES_AVG, "von_mises_1sigma_pa"), (VTU_DISP_MAG, "disp_mag_1sigma_m")] {
                    let (a, b) = (point(three), point(one));
                    assert_eq!(a.len(), b.len(), "{kind}: `{three}` and `{one}` differ in length");
                    assert!(a.iter().copied().fold(0.0, f64::max) > 0.0, "{kind}: `{three}` is all zero");
                    assert!(
                        a.iter().zip(&b).all(|(a, b)| (a - 3.0 * b).abs() <= 1e-6 * a.abs().max(1e-30)),
                        "{kind}: `{three}` is not three times `{one}`"
                    );
                }
                let sigma = xml_section(&doc, "FieldData").and_then(|s| parse_section_array_f64(s, VTU_SIGMA_LEVEL));
                assert_eq!(sigma, Some(vec![3.0]), "{kind}: the field data `{VTU_SIGMA_LEVEL}` is not 3");
            }
        }
    }
}
