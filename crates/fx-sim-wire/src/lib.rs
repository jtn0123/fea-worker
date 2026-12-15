//! Kernel-free wire protocol shared between SolidCraft (`fx-*`) and `fea-worker`.
//!
//! # Canonical Units
//! All coordinates and geometry entering `WireGeometry` are in **metres** (SI),
//! stresses/moduli in **pascals (Pa)**, forces in **newtons (N)**, density in
//! **kg/m³**, and acceleration in **m/s²**. SolidCraft's millimetre coordinates
//! (`mm`, `mm²`, `mm³`) are converted exactly once at the SolidCraft → wire boundary
//! using [`mm_to_m`], [`mm2_to_m2`], and [`mm3_to_m3`].

use serde::{Deserialize, Serialize};

pub const PROTOCOL_VERSION: u32 = 1;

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
#[derive(Debug, Clone, Serialize, Deserialize)]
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
#[derive(Debug, Clone, Serialize, Deserialize)]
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

#[derive(Debug, Clone, Serialize, Deserialize)]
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
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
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
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WireMaterial {
    pub name: String,
    pub young_pa: f64,
    pub poisson: f64,
    pub density_kg_m3: Option<f64>,
    pub yield_pa: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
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

#[derive(Debug, Clone, Serialize, Deserialize)]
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

#[derive(Debug, Clone, Serialize, Deserialize)]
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

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct WireLimits {
    pub max_threads: Option<usize>,
    pub max_dofs: Option<usize>,
}

/// Compact summary written to `results/summary.json` (and returned to CLI/MCP).
#[derive(Debug, Clone, Serialize, Deserialize)]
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
}
