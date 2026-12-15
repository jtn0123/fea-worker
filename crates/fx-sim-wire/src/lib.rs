//! Kernel-free wire protocol shared between SolidCraft (`fx-*`) and `fea-worker`.
//!
//! # Canonical Units
//! All coordinates and geometry entering `WireGeometry` are in **metres** (SI),
//! stresses/moduli in **pascals (Pa)**, forces in **newtons (N)**, density in
//! **kg/m³**, and acceleration in **m/s²**. SolidCraft's millimetre coordinates
//! (`mm`, `mm²`, `mm³`) are converted exactly once at the SolidCraft → wire boundary
//! using [`mm_to_m`], [`mm2_to_m2`], and [`mm3_to_m3`].

use serde::{Deserialize, Serialize};

/// Wire protocol version. v2 adds worker identity, typed errors, stage progress and honest
/// stress metrics; v1 requests are refused with [`WireErrorCode::ProtocolMismatch`].
pub const PROTOCOL_VERSION: u32 = 2;

/// Pinned FieldCraft numerical-crate revision the worker is built against.
pub const FIELDCRAFT_REV: &str = "cd61ee70";

pub const MM_TO_M: f64 = 1e-3;
pub const MM2_TO_M2: f64 = 1e-6;
pub const MM3_TO_M3: f64 = 1e-9;

#[inline]
pub fn mm_to_m(v: [f64; 3]) -> [f64; 3] {
    [v[0] * MM_TO_M, v[1] * MM_TO_M, v[2] * MM_TO_M]
}

#[inline]
pub fn mm2_to_m2(area_mm2: f64) -> f64 {
    area_mm2 * MM2_TO_M2
}

#[inline]
pub fn mm3_to_m3(vol_mm3: f64) -> f64 {
    vol_mm3 * MM3_TO_M3
}

/// Top-level immutable analysis job written to `request.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WireJob {
    pub protocol_version: u32,
    pub job_id: String,
    pub study_id: String,
    pub geometry: WireGeometry,
    pub material: WireMaterial,
    pub mesh: WireMeshSettings,
    pub constraints: Vec<WireConstraint>,
    pub loads: Vec<WireLoad>,
    #[serde(default)]
    pub limits: WireLimits,
}

/// Face-tagged closed boundary triangulation in SI metres, plus exact analytic surfaces.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WireGeometry {
    /// Vertex positions in metres.
    pub positions_m: Vec<[f64; 3]>,
    /// Outward-oriented triangles indexing into `positions_m`.
    pub triangles: Vec<[u32; 3]>,
    /// Per-triangle face index into `faces`.
    pub tri_face: Vec<u32>,
    /// Per-face metadata, persistent SolidCraft name, and optional analytic surface.
    pub faces: Vec<WireFace>,
    /// CAD reference volume in m³ (for post-mesh parity checks).
    pub cad_volume_m3: Option<f64>,
    /// Absolute weld tolerance in metres.
    #[serde(default)]
    pub weld_distance_m: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WireFace {
    pub persistent_name: String,
    /// True when SolidCraft history naming fell back to geometric inference.
    #[serde(default)]
    pub inferred: bool,
    /// CAD reference face area in m² (for post-mesh parity checks).
    pub cad_area_m2: Option<f64>,
    pub analytic: Option<WireAnalyticSurface>,
}

/// Analytic surface primitives in SI metres (matching `fieldcraft_mesh::tet::geometry::AnalyticSurface`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum WireAnalyticSurface {
    Plane {
        point_m: [f64; 3],
        normal: [f64; 3],
    },
    Cylinder {
        origin_m: [f64; 3],
        axis: [f64; 3],
        radius_m: f64,
    },
    Cone {
        apex_m: [f64; 3],
        axis: [f64; 3],
        half_angle_rad: f64,
    },
    Sphere {
        center_m: [f64; 3],
        radius_m: f64,
    },
    Torus {
        center_m: [f64; 3],
        axis: [f64; 3],
        major_m: f64,
        minor_m: f64,
    },
}

/// Isotropic engineering material in SI units.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WireMaterial {
    pub name: String,
    pub young_pa: f64,
    pub poisson: f64,
    pub density_kg_m3: Option<f64>,
    pub yield_pa: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WireMeshSettings {
    /// Target element edge length in metres (`None` = automatic).
    pub target_size_m: Option<f64>,
    /// Quadratic Tet10 (recommended) vs linear Tet4.
    #[serde(default = "default_true")]
    pub quadratic: bool,
    #[serde(default = "default_max_tets")]
    pub max_tets: usize,
}

fn default_true() -> bool {
    true
}

fn default_max_tets() -> usize {
    500_000
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum WireConstraint {
    Fixed {
        name: String,
        face_names: Vec<String>,
    },
    Displacement {
        name: String,
        face_names: Vec<String>,
        /// Prescribed displacement in metres (`None` = free).
        values_m: [Option<f64>; 3],
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum WireLoad {
    /// Total force distributed over faces in newtons (converted to uniform face traction = F / A).
    ForceOnFaces {
        name: String,
        face_names: Vec<String>,
        force_n: [f64; 3],
    },
    /// Uniform pressure in pascals (positive pushing inward against outward normal).
    Pressure {
        name: String,
        face_names: Vec<String>,
        pressure_pa: f64,
    },
    /// Body gravity acceleration in m/s².
    Gravity {
        name: String,
        acceleration_m_s2: [f64; 3],
    },
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WireLimits {
    #[serde(default)]
    pub max_threads: Option<usize>,
    #[serde(default)]
    pub max_dofs: Option<usize>,
    /// Cap on sparse Cholesky factor entries (8 bytes each); `None` = solver default.
    #[serde(default)]
    pub max_factor_entries: Option<usize>,
}

/// Identity of a worker build (`fea-worker version --json`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WireWorkerInfo {
    pub protocol_version: u32,
    pub worker_version: String,
    pub worker_git_rev: String,
    pub fieldcraft_rev: String,
}

impl WireWorkerInfo {
    /// Stable key for result caches: any change of protocol, worker or solver invalidates them.
    pub fn cache_fingerprint(&self) -> String {
        format!(
            "p{}:{}:{}:{}",
            self.protocol_version, self.worker_version, self.worker_git_rev, self.fieldcraft_rev
        )
    }
}

/// Machine-readable failure class of a [`WireError`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WireErrorCode {
    ProtocolMismatch,
    UnknownFace,
    EmptyBoundaryFace,
    UnderConstrained,
    SingularMatrix,
    MeshQuality,
    LimitExceeded,
    InvalidInput,
    Cancelled,
    Internal,
}

/// Structured failure written to `results/error.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WireError {
    pub protocol_version: u32,
    pub code: WireErrorCode,
    pub message: String,
    /// What the failure belongs to (a constraint, load, face, node or element), when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub owner: Option<String>,
    /// What the user can do about it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hint: Option<String>,
    /// Rigid-body motions the supports leave free (only for `under_constrained`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub free_motions: Vec<String>,
}

/// Pipeline stage reported on stdout by `fea-worker run` (one JSON object per line).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WireStage {
    Validating,
    Meshing,
    Assembling,
    Solving,
    RecoveringStress,
    WritingResults,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WireProgress {
    pub stage: WireStage,
    pub message: String,
    /// Overall progress in `0.0..=1.0`, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fraction: Option<f32>,
}

/// Compact summary written to `results/summary.json` (and returned to CLI/MCP).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WireResultSummary {
    pub protocol_version: u32,
    pub job_id: String,
    pub study_id: String,
    pub node_count: usize,
    pub element_count: usize,
    pub dof_count: usize,
    pub equation_count: usize,
    pub factor_entries: usize,
    pub mesh_volume_m3: f64,
    pub cad_volume_error_rel: Option<f64>,
    pub min_scaled_jacobian: f64,
    pub straightened_edges: usize,
    pub unsnapped_vertices: usize,
    pub max_displacement_m: f64,
    pub max_von_mises_pa: f64,
    pub min_safety_factor: Option<f64>,
    pub applied_force_n: [f64; 3],
    pub reaction_force_n: [f64; 3],
    pub equilibrium_error_rel: f64,
    pub strain_energy_j: f64,
    pub mesh_elapsed_ms: u64,
    pub solve_elapsed_ms: u64,
    pub warnings: Vec<String>,
    /// Optional relative path to the binary exterior surface result field (`surface_field.bin`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub surface_field_file: Option<String>,
    /// Peak nodal von Mises stress over exterior surface nodes (what the contour plot shows).
    #[serde(default)]
    pub surface_max_von_mises_pa: f64,
    /// True when `max_von_mises_pa` comes from nodal-averaged (smoothed) stress recovery.
    #[serde(default)]
    pub stress_is_nodal_averaged: bool,
    /// [`WireWorkerInfo::cache_fingerprint`] of the worker that produced this result.
    #[serde(default)]
    pub worker_fingerprint: String,
}

pub const SURFACE_FIELD_MAGIC: [u8; 4] = *b"FXSF";
pub const SURFACE_FIELD_VERSION: u32 = 1;
pub const MAX_SURFACE_VERTICES: usize = 10_000_000;
pub const MAX_SURFACE_TRIANGLES: usize = 20_000_000;

/// Compact exterior boundary surface mesh + nodal FEA results in SI units (`surface_field.bin`).
#[derive(Debug, Clone, PartialEq)]
pub struct WireSurfaceField {
    /// Undeformed exterior vertex positions in SI metres (`[x, y, z]`).
    pub positions_m: Vec<[f32; 3]>,
    /// Nodal displacement vectors in SI metres (`[ux, uy, uz]`).
    pub displacements_m: Vec<[f32; 3]>,
    /// Nodal von Mises stress in SI Pascals (`Pa`).
    pub von_mises_pa: Vec<f32>,
    /// Outward-oriented linear display triangles (Tet10 boundary faces subdivided 1 -> 4).
    pub tri_indices: Vec<[u32; 3]>,
    /// Per-triangle CAD face index (into `WireGeometry.faces`).
    pub tri_face: Vec<u32>,
    pub min_von_mises_pa: f32,
    pub max_von_mises_pa: f32,
    pub max_displacement_m: f32,
}

impl WireSurfaceField {
    /// Serialize to a deterministic little-endian binary blob (`FXSF` v1).
    pub fn to_bytes(&self) -> Result<Vec<u8>, String> {
        let nv = self.positions_m.len();
        let nt = self.tri_indices.len();
        if self.displacements_m.len() != nv || self.von_mises_pa.len() != nv {
            return Err("WireSurfaceField vertex array length mismatch".into());
        }
        if self.tri_face.len() != nt {
            return Err("WireSurfaceField triangle face tag length mismatch".into());
        }
        if nv > MAX_SURFACE_VERTICES || nt > MAX_SURFACE_TRIANGLES {
            return Err("WireSurfaceField exceeds size limits".into());
        }
        let byte_len = 28 + nv * 28 + nt * 16;
        let mut out = Vec::with_capacity(byte_len);
        out.extend_from_slice(&SURFACE_FIELD_MAGIC);
        out.extend_from_slice(&SURFACE_FIELD_VERSION.to_le_bytes());
        out.extend_from_slice(&(nv as u32).to_le_bytes());
        out.extend_from_slice(&(nt as u32).to_le_bytes());
        out.extend_from_slice(&self.min_von_mises_pa.to_le_bytes());
        out.extend_from_slice(&self.max_von_mises_pa.to_le_bytes());
        out.extend_from_slice(&self.max_displacement_m.to_le_bytes());
        for p in &self.positions_m {
            for c in p {
                out.extend_from_slice(&c.to_le_bytes());
            }
        }
        for u in &self.displacements_m {
            for c in u {
                out.extend_from_slice(&c.to_le_bytes());
            }
        }
        for &vm in &self.von_mises_pa {
            out.extend_from_slice(&vm.to_le_bytes());
        }
        for t in &self.tri_indices {
            for idx in t {
                out.extend_from_slice(&idx.to_le_bytes());
            }
        }
        for &face in &self.tri_face {
            out.extend_from_slice(&face.to_le_bytes());
        }
        Ok(out)
    }

    /// Deserialize and validate a little-endian `FXSF` v1 binary blob.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 28 {
            return Err("surface field too short".into());
        }
        if bytes.get(0..4) != Some(SURFACE_FIELD_MAGIC.as_slice()) {
            return Err("invalid surface field magic".into());
        }
        let read_u32 = |off: usize| -> Result<u32, String> {
            let slice = bytes.get(off..off + 4).ok_or("unexpected EOF reading u32")?;
            let arr: [u8; 4] = slice.try_into().map_err(|_| "u32 slice error")?;
            Ok(u32::from_le_bytes(arr))
        };
        let read_f32 = |off: usize| -> Result<f32, String> {
            let slice = bytes.get(off..off + 4).ok_or("unexpected EOF reading f32")?;
            let arr: [u8; 4] = slice.try_into().map_err(|_| "f32 slice error")?;
            Ok(f32::from_le_bytes(arr))
        };
        let version = read_u32(4)?;
        if version != SURFACE_FIELD_VERSION {
            return Err(format!("unsupported surface field version {version}"));
        }
        let nv = read_u32(8)? as usize;
        let nt = read_u32(12)? as usize;
        if nv > MAX_SURFACE_VERTICES || nt > MAX_SURFACE_TRIANGLES {
            return Err("surface field exceeds size limits".into());
        }
        let expected_len = 28usize
            .checked_add(nv.saturating_mul(28))
            .and_then(|n| n.checked_add(nt.saturating_mul(16)))
            .ok_or("surface field size overflow")?;
        if bytes.len() != expected_len {
            return Err(format!(
                "surface field byte length mismatch: got {}, expected {expected_len}",
                bytes.len()
            ));
        }
        let min_von_mises_pa = read_f32(16)?;
        let max_von_mises_pa = read_f32(20)?;
        let max_displacement_m = read_f32(24)?;
        let mut off = 28usize;

        let mut positions_m = Vec::with_capacity(nv);
        for _ in 0..nv {
            let p = [read_f32(off)?, read_f32(off + 4)?, read_f32(off + 8)?];
            off += 12;
            positions_m.push(p);
        }
        let mut displacements_m = Vec::with_capacity(nv);
        for _ in 0..nv {
            let u = [read_f32(off)?, read_f32(off + 4)?, read_f32(off + 8)?];
            off += 12;
            displacements_m.push(u);
        }
        let mut von_mises_pa = Vec::with_capacity(nv);
        for _ in 0..nv {
            von_mises_pa.push(read_f32(off)?);
            off += 4;
        }
        let mut tri_indices = Vec::with_capacity(nt);
        for _ in 0..nt {
            let t = [read_u32(off)?, read_u32(off + 4)?, read_u32(off + 8)?];
            off += 12;
            if t.iter().any(|&i| (i as usize) >= nv) {
                return Err("surface field triangle index out of bounds".into());
            }
            tri_indices.push(t);
        }
        let mut tri_face = Vec::with_capacity(nt);
        for _ in 0..nt {
            tri_face.push(read_u32(off)?);
            off += 4;
        }
        Ok(Self {
            positions_m,
            displacements_m,
            von_mises_pa,
            tri_indices,
            tri_face,
            min_von_mises_pa,
            max_von_mises_pa,
            max_displacement_m,
        })
    }
}
