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
/// stress metrics. v3 covers everything added since (assemblies, ties, contacts, fatigue, shells
/// and the thermal, nonlinear, transient, harmonic, topology, drop-test, random-vibration and CFD
/// analyses) and makes the worker refuse a job field it does not know (`deny_unknown_fields` on
/// every job-side type) instead of dropping it. v4 adds capability advertisement on
/// [`WireWorkerInfo`], explicit drop-test velocity mode and observed floor-contact speed,
/// design-life and per-body fatigue reporting, net per-boundary thermal heat flows with
/// negligible-flow balance indicators, and gross-scale / moment equilibrium diagnostics. Bump this
/// on every wire change; a request in any other version is refused with
/// [`WireErrorCode::ProtocolMismatch`].
pub const PROTOCOL_VERSION: u32 = 4;

/// Capability: CFD internal flow supports body-qualified inlet/outlet face references.
pub const CAP_CFD_BODY_PORTS: &str = "cfd_body_ports";
/// Capability: drop test honours explicit [`WireDropVelocityMode`] and reports observed floor contact.
pub const CAP_DROP_VELOCITY_MODE: &str = "drop_velocity_mode";
/// Capability: fatigue `min_fatigue_sf` is evaluated at `design_cycles` with proportional load scaling.
pub const CAP_FATIGUE_DESIGN_LIFE_SF: &str = "fatigue_design_life_sf";
/// Capability: fatigue evaluates per-body material limits and populates `body_results`.
pub const CAP_FATIGUE_PER_BODY: &str = "fatigue_per_body";
/// Capability: fatigue takes amplitude and mean from the stress tensor, so compression is not read
/// as tension, and reports the most damaged point ([`WireFatigueSummary::governing`]).
pub const CAP_FATIGUE_SIGNED_STRESS: &str = "fatigue_signed_stress";
/// Capability: fatigue accepts a measured S–N curve ([`WireFatigueConfig::sn_curve`]) and the
/// Smith–Watson–Topper correction.
pub const CAP_FATIGUE_MEASURED_CURVE: &str = "fatigue_measured_curve";
/// Capability: fatigue estimates the life with Neuber's allowance for small notches
/// ([`WireFatigueConfig::notch_material`]) beside the reported one.
pub const CAP_FATIGUE_NOTCH_SUPPORT: &str = "fatigue_notch_support";
/// Capability: fatigue reads lives from a design curve below the median one
/// ([`WireFatigueConfig::scatter`]).
pub const CAP_FATIGUE_SCATTER: &str = "fatigue_scatter";
/// Capability: offset shell end loads preserve the physical line of action via balancing moments.
pub const CAP_SHELL_OFFSET_END_LOAD: &str = "shell_offset_end_load";
/// Capability: thermal summary reports net per-boundary heat transfers and negligible-flow balance.
pub const CAP_THERMAL_BOUNDARY_HEAT: &str = "thermal_boundary_heat";
/// Capability: volume VTU / FXVF exports align field names, units and component counts with surface exports.
pub const CAP_VOLUME_ALIGNED_FIELDS: &str = "volume_aligned_fields";

/// Capabilities advertised by the current protocol v4 worker/app pair.
pub const WORKER_CAPABILITIES: &[&str] = &[
    CAP_CFD_BODY_PORTS,
    CAP_DROP_VELOCITY_MODE,
    CAP_FATIGUE_DESIGN_LIFE_SF,
    CAP_FATIGUE_MEASURED_CURVE,
    CAP_FATIGUE_NOTCH_SUPPORT,
    CAP_FATIGUE_PER_BODY,
    CAP_FATIGUE_SCATTER,
    CAP_FATIGUE_SIGNED_STRESS,
    CAP_SHELL_OFFSET_END_LOAD,
    CAP_THERMAL_BOUNDARY_HEAT,
    CAP_VOLUME_ALIGNED_FIELDS,
];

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
#[serde(deny_unknown_fields)]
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
    /// When true, also write a full 3D volumetric VTK XML UnstructuredGrid (`results/mesh.vtu`).
    #[serde(default, skip_serializing_if = "is_false")]
    pub export_volume_vtu: bool,
    /// Which analysis to run; static jobs leave it out so older requests stay byte-identical.
    #[serde(default, skip_serializing_if = "WireAnalysisType::is_static")]
    pub analysis: WireAnalysisType,
    /// Phase 3C multi-body assembly: when not empty, these bodies replace `geometry` and
    /// `material` (each meshed separately; `mesh` is the default of a body without its own), and
    /// face references go through [`WireFaceRef`]. Single-body jobs leave it out.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub bodies: Vec<WireBody>,
    /// Bonded (mortar) ties between faces of different bodies.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ties: Vec<WireTie>,
    /// Unilateral (frictional penalty) contact pairs between faces of different bodies
    /// (Phase 4A, nonlinear static only).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub contacts: Vec<WireContact>,
    /// S–N fatigue post-processing of a static, thermal-stress or nonlinear static solve
    /// (Phase 5C); absent for every other study.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fatigue: Option<WireFatigueConfig>,
    /// Thin-wall shell idealization of a single-body static or modal study (Phase 5C): the
    /// part's faces become `Tri3` shell elements of this thickness instead of a solid mesh.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shell: Option<WireShellSection>,
}

/// The kind of analysis a [`WireJob`] asks for.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum WireAnalysisType {
    #[default]
    Static,
    Modal {
        /// Number of lowest natural frequencies to extract (`1..=64`, default `6`).
        #[serde(default = "default_modal_modes")]
        modes: u32,
        /// Optional lower frequency bound in Hz.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        min_hz: Option<f64>,
        /// Optional upper frequency bound in Hz.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        max_hz: Option<f64>,
    },
    Buckle {
        /// Number of lowest positive buckling modes to extract (`1..=64`, default `4`).
        #[serde(default = "default_buckle_modes")]
        modes: u32,
        /// Optional spectral shift `sigma` (extracts load factors nearest above `shift`).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        shift: Option<f64>,
    },
    /// Steady-state heat conduction: temperatures and heat flux (Phase 3D).
    Thermal,
    /// Steady thermal solve followed by a linear static solve loaded by the thermal strain
    /// `alpha * (T - reference_temp_c)` (Phase 3D).
    ThermalStress {
        /// Stress-free reference temperature in degrees Celsius (a material's own
        /// [`WireMaterial::reference_temp_c`] takes precedence for that body).
        #[serde(default = "default_reference_temp_c")]
        reference_temp_c: f64,
    },
    /// Incremental-iterative (Newton–Raphson) static solve with optional large deformation,
    /// elastic–plastic materials and unilateral contact (Phase 4A).
    NonlinearStatic {
        /// Large-deformation (total Lagrangian) kinematics.
        #[serde(default = "default_true")]
        nonlinear_geometry: bool,
        /// First load increment as a fraction of the full load (0..=1).
        #[serde(default = "default_initial_increment")]
        initial_increment: f64,
        /// Maximum number of load increments, cut-backs included.
        #[serde(default = "default_max_increments")]
        max_increments: u32,
        /// Backtracking line search on each Newton step.
        #[serde(default)]
        line_search: bool,
        /// Riks–Crisfield arc-length control instead of load control (Phase 5B).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        arc_length: Option<WireArcLength>,
        /// Names of loads applied first as a preload over the first half of the step and then
        /// held, while every other load waits and rises over the second half (Phase 5B).
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        preload_loads: Vec<String>,
    },
    /// Transient heat conduction from a uniform initial temperature, integrated by the
    /// generalized trapezoidal (θ) method with fixed time increments (Phase 4C).
    TransientThermal {
        /// End time of the study in seconds.
        end_time_s: f64,
        /// Time increment in seconds.
        dt_s: f64,
        /// Uniform initial temperature in degrees Celsius.
        #[serde(default = "default_reference_temp_c")]
        initial_temp_c: f64,
        /// θ of the integration: `1.0` backward Euler, `0.5` Crank–Nicolson (`0.5..=1.0`).
        #[serde(default = "default_theta")]
        theta: f64,
    },
    /// Steady-state harmonic (frequency response) sweep of the mechanical loads (Phase 4C).
    Harmonic {
        /// First frequency of the sweep in Hz.
        start_hz: f64,
        /// Last frequency of the sweep in Hz.
        stop_hz: f64,
        /// Number of frequencies in the sweep.
        #[serde(default = "default_harmonic_points")]
        points: u32,
        /// Modal damping ratio ζ (applied as the structural loss factor `η = 2 ζ`).
        #[serde(default = "default_damping_ratio")]
        damping_ratio: f64,
        /// Space the frequencies evenly in their logarithm instead of linearly.
        #[serde(default)]
        log_spacing: bool,
    },
    /// SIMP topology optimization (Phase 5D): maximizes stiffness at a target volume fraction.
    TopologyOpt {
        /// Target kept volume fraction in `(0.05, 0.95]` (default `0.40`).
        #[serde(default = "default_topo_volume_fraction")]
        volume_fraction: f64,
        /// SIMP penalization exponent `p` in `[1.0, 5.0]` (default `3.0`).
        #[serde(default = "default_topo_penalty")]
        penalty: f64,
        /// Sensitivity filter radius in metres (`<= 0.0` auto-picks `1.8 * mean element size V_e^(1/3)`; default `0.0`).
        #[serde(default)]
        filter_radius_m: f64,
        /// Maximum optimality-criteria iterations in `1..=100` (default `25`).
        #[serde(default = "default_topo_max_iterations")]
        max_iterations: u32,
        /// Freeze elements touching supported or loaded faces at `ρ = 1.0` so bolt pads/lugs never erode (default `true`).
        #[serde(default = "default_true", skip_serializing_if = "is_true")]
        preserve_bc_regions: bool,
        /// Optional mirror symmetry plane across the bounding-box midplane (`None` = unconstrained).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        symmetry_plane: Option<WireSymmetryAxis>,
        /// Crisp solid/void edges: a density filter and a smoothed Heaviside projection with
        /// β-continuation drive stiffness and volume (default `true`, also for requests that
        /// predate the field; `false` runs the earlier sensitivity-filtered SIMP).
        #[serde(default = "default_true", skip_serializing_if = "is_true")]
        crisp_edges: bool,
        /// Minimum member thickness in metres (`0.0` = none): the filter radius becomes at least
        /// [`TOPOLOGY_THICKNESS_TO_RADIUS`] times this length (default `0.0`).
        #[serde(default, skip_serializing_if = "is_zero_f64")]
        min_member_thickness_m: f64,
    },
    /// Explicit dynamics drop test / impact onto a rigid floor plane (Phase 5B).
    DropTest {
        /// Free-fall height above the floor in metres (implies downward fall speed `sqrt(2 g h)`
        /// along `-floor_normal` when the resolved velocity mode is `AddToDropHeight`; ignored
        /// when it is `ReplaceDropHeight`; default `1.0`).
        #[serde(default = "default_drop_height_m")]
        drop_height_m: f64,
        /// Explicit initial velocity vector `[vx, vy, vz]` in m/s (added to the drop-height fall
        /// velocity when the resolved velocity mode is `AddToDropHeight`; replaces
        /// `drop_height_m` directly when it is `ReplaceDropHeight`).
        #[serde(default)]
        initial_velocity_m_s: [f64; 3],
        /// How `initial_velocity_m_s` combines with `drop_height_m`: `AddToDropHeight` adds it to
        /// the drop-height fall velocity; `ReplaceDropHeight` replaces `drop_height_m` with it.
        /// Absent (studies and jobs from before the field existed): the older rule of
        /// [`WireDropVelocityMode::resolve`], so a non-zero initial velocity replaces the drop
        /// height. Left out of the wire when absent.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        velocity_mode: Option<WireDropVelocityMode>,
        /// Outward unit normal of the rigid floor pointing toward the dropped body (default `[0.0, 0.0, 1.0]`).
        #[serde(default = "default_floor_normal")]
        floor_normal: [f64; 3],
        /// Clearance in metres between the lowest node and the floor at `t = 0` (default `0.0005`).
        #[serde(default = "default_floor_offset_m")]
        floor_offset_m: f64,
        /// Coulomb friction coefficient against the rigid floor in `[0.0, 2.0]` (default `0.2`).
        #[serde(default = "default_floor_friction")]
        floor_friction: f64,
        /// Total simulated duration in seconds (default `0.002`).
        #[serde(default = "default_drop_duration_s")]
        duration_s: f64,
        /// Output frames written to `FXSF` in `2..=60` (default `20`).
        #[serde(default = "default_drop_frames")]
        frames: u32,
        /// Fraction of stable CFL time step in `(0.1, 1.0]` (default `0.85`).
        #[serde(default = "default_drop_dt_scale")]
        dt_scale: f64,
        /// Large-deformation updated Lagrangian formulation (default `true`).
        #[serde(default = "default_true")]
        nonlinear_geometry: bool,
    },
    /// Base-excited random vibration (PSD) modal superposition (Phase 5B).
    RandomVibration {
        /// Base-excitation direction vector (normalized internally; default `[0.0, 0.0, 1.0]`).
        #[serde(default = "default_floor_normal")]
        direction: [f64; 3],
        /// Uniform critical modal damping ratio `ζ ∈ (0, 1)` (default `0.02`).
        #[serde(default = "default_psd_damping")]
        damping_ratio: f64,
        /// One-sided base acceleration PSD breakpoints `[frequency_hz, psd_g2_per_hz]`, ascending in Hz.
        #[serde(default)]
        psd_table: Vec<[f64; 2]>,
        /// `true` = power-law log-log interpolation (default), `false` = linear.
        #[serde(default = "default_true")]
        log_log: bool,
        /// Number of elastic modes to extract and superpose in `1..=60` (default `15`).
        #[serde(default = "default_psd_max_modes")]
        max_modes: u32,
    },
    /// Lattice Boltzmann airflow around (external) or through (internal) the part, optionally
    /// with conjugate heat transfer between the fluid and the solid (Phase 5A).
    CfdFlow {
        /// Wind tunnel around the part, or flow through a duct (default external).
        #[serde(default)]
        mode: WireFlowMode,
        /// Direction the flow enters and travels along (default `+X`).
        #[serde(default)]
        flow_axis: WireFlowAxis,
        /// Uniform inlet speed in m/s (`(0, 200]`, default `1.0`).
        #[serde(default = "default_cfd_inlet_velocity")]
        inlet_velocity_m_s: f64,
        /// Gauge pressure held on the outlet face in Pa (default `0.0`).
        #[serde(default)]
        outlet_pressure_pa: f64,
        /// Fluid density in kg/m³ (default air at 20 °C, `1.204`).
        #[serde(default = "default_cfd_density")]
        fluid_density_kg_m3: f64,
        /// Fluid dynamic viscosity in Pa·s (default air at 20 °C, `1.825e-5`).
        #[serde(default = "default_cfd_viscosity")]
        fluid_viscosity_pa_s: f64,
        /// Fluid thermal conductivity in W/(m·K) (default air, `0.0257`; heat transfer only).
        #[serde(default = "default_cfd_conductivity")]
        fluid_conductivity_w_m_k: f64,
        /// Fluid specific heat in J/(kg·K) (default air, `1007.0`; heat transfer only).
        #[serde(default = "default_cfd_specific_heat")]
        fluid_specific_heat_j_kg_k: f64,
        /// Lattice cell size in metres (`<= 0.0` picks one automatically; default `0.0`).
        /// Results and heat use this grid; a wind tunnel solves its air at the bodies on finer cells.
        #[serde(default)]
        cell_size_m: f64,
        /// Most lattice time steps in `50..=50_000`; a steady flow stops sooner (default `10_000`).
        #[serde(default = "default_cfd_max_steps")]
        max_steps: u32,
        /// Solve the fluid's temperature and conduction through the part (conjugate heat
        /// transfer; default `false`).
        #[serde(default)]
        thermal_coupling: bool,
        /// Temperature of the incoming fluid in °C (default `20.0`).
        #[serde(default = "default_cfd_inlet_temp_c")]
        inlet_temp_c: f64,
        /// Heat the part generates in W, spread over its volume (default `0.0`).
        #[serde(default)]
        solid_heat_power_w: f64,
        /// Add a subgrid (large-eddy) turbulence model (default `false`).
        #[serde(default)]
        turbulence: bool,
        /// Optional CAD face names designating the fluid inlet in `internal` mode (empty = infer from `flow_axis`,
        /// the whole box face). Named faces must all look out of one side of the bodies' box; the flow
        /// enters only over their outline there, and other openings on that side are closed.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        inlet_faces: Vec<String>,
        /// Optional CAD face names designating the fluid outlet in `internal` mode (empty = infer from `flow_axis`,
        /// the whole box face). Named faces must all look out of one side of the bodies' box; the flow
        /// leaves only over their outline there, and other openings on that side are closed.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        outlet_faces: Vec<String>,
        /// Body-qualified inlet faces in `internal` mode; when not empty they replace
        /// `inlet_faces` (whose plain names resolve on body 0, or as `"<body id>::<face>"`).
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        inlet_face_refs: Vec<WireFaceRef>,
        /// Body-qualified outlet faces in `internal` mode; when not empty they replace
        /// `outlet_faces` (whose plain names resolve on body 0, or as `"<body id>::<face>"`).
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        outlet_face_refs: Vec<WireFaceRef>,
    },
}

/// How `initial_velocity_m_s` combines with `drop_height_m` in [`WireAnalysisType::DropTest`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WireDropVelocityMode {
    /// Add `initial_velocity_m_s` to the drop-height fall velocity `-sqrt(2 g h) * floor_normal`.
    #[default]
    AddToDropHeight,
    /// Replace `drop_height_m` with `initial_velocity_m_s` directly (`drop_height_m` is ignored).
    ReplaceDropHeight,
}

impl WireDropVelocityMode {
    /// The mode a drop test runs with: `mode` when given. Without one (a study or job from before
    /// `velocity_mode` existed) the older rule applies: a non-zero `initial_velocity_m_s`
    /// replaces the drop height ([`Self::ReplaceDropHeight`]), and a zero one leaves the fall
    /// from `drop_height_m` as it is ([`Self::AddToDropHeight`]).
    #[must_use]
    pub fn resolve(mode: Option<Self>, initial_velocity_m_s: [f64; 3]) -> Self {
        match mode {
            Some(mode) => mode,
            None if initial_velocity_m_s.iter().any(|&v| v != 0.0) => Self::ReplaceDropHeight,
            None => Self::AddToDropHeight,
        }
    }
}

/// Mirror symmetry plane axis through the part bounding-box center (Phase 6 polish).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WireSymmetryAxis {
    X,
    Y,
    Z,
}

impl WireSymmetryAxis {
    /// The axis index (`0` x, `1` y, `2` z) normal to the symmetry plane.
    pub fn axis(self) -> usize {
        match self {
            Self::X => 0,
            Self::Y => 1,
            Self::Z => 2,
        }
    }
}

/// Whether a CFD study blows air around the part or through it (Phase 5A).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WireFlowMode {
    /// A wind tunnel around the part: the part is an obstacle in the stream.
    #[default]
    External,
    /// Flow through a duct: the part is the fluid volume itself, or a hollow part whose bore
    /// carries the flow.
    Internal,
}

/// The direction a CFD study's flow enters and travels along (Phase 5A).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WireFlowAxis {
    #[default]
    PlusX,
    MinusX,
    PlusY,
    MinusY,
    PlusZ,
    MinusZ,
}

impl WireFlowAxis {
    /// The axis index (`0` x, `1` y, `2` z) the flow travels along.
    pub fn axis(self) -> usize {
        match self {
            Self::PlusX | Self::MinusX => 0,
            Self::PlusY | Self::MinusY => 1,
            Self::PlusZ | Self::MinusZ => 2,
        }
    }

    /// `+1.0` when the flow travels towards increasing coordinates, `-1.0` otherwise.
    pub fn sign(self) -> f64 {
        match self {
            Self::PlusX | Self::PlusY | Self::PlusZ => 1.0,
            Self::MinusX | Self::MinusY | Self::MinusZ => -1.0,
        }
    }

    /// The unit vector of the flow direction.
    pub fn unit(self) -> [f64; 3] {
        let mut u = [0.0; 3];
        if let Some(c) = u.get_mut(self.axis()) {
            *c = self.sign();
        }
        u
    }
}

/// Default inlet speed of a CFD study in m/s (Phase 5A).
pub fn default_cfd_inlet_velocity() -> f64 {
    1.0
}

/// Default fluid density of a CFD study: air at 20 °C, in kg/m³ (Phase 5A).
pub fn default_cfd_density() -> f64 {
    1.204
}

/// Default fluid dynamic viscosity of a CFD study: air at 20 °C, in Pa·s (Phase 5A).
pub fn default_cfd_viscosity() -> f64 {
    1.825e-5
}

/// Default fluid thermal conductivity of a CFD study: air at 20 °C, in W/(m·K) (Phase 5A).
pub fn default_cfd_conductivity() -> f64 {
    0.0257
}

/// Default fluid specific heat of a CFD study: air at 20 °C, in J/(kg·K) (Phase 5A).
pub fn default_cfd_specific_heat() -> f64 {
    1007.0
}

/// Default most lattice time steps of a CFD study (Phase 5A).
pub fn default_cfd_max_steps() -> u32 {
    10_000
}

/// Default inlet temperature of a CFD study in °C (Phase 5A).
pub fn default_cfd_inlet_temp_c() -> f64 {
    20.0
}

/// Riks–Crisfield arc-length control for snap-through / limit points (Phase 5B).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WireArcLength {
    /// `false` = Crisfield cylindrical arc (default), `true` = spherical arc.
    #[serde(default)]
    pub spherical: bool,
    /// Stop once load factor reaches this positive cap (default `1.0`).
    #[serde(default = "default_arc_max_load_factor")]
    pub max_load_factor: f64,
}

/// Default load-factor cap of an arc-length step (Phase 5B).
pub fn default_arc_max_load_factor() -> f64 {
    1.0
}

/// Default drop height of a drop test in metres (Phase 5B).
pub fn default_drop_height_m() -> f64 {
    1.0
}

/// Default floor normal of a drop test, and base-excitation direction of a random vibration
/// study (`+Z`, Phase 5B).
pub fn default_floor_normal() -> [f64; 3] {
    [0.0, 0.0, 1.0]
}

/// Default clearance between the lowest node and the floor at `t = 0` in metres (Phase 5B).
pub fn default_floor_offset_m() -> f64 {
    0.0005
}

/// Default Coulomb friction coefficient against the rigid floor (Phase 5B).
pub fn default_floor_friction() -> f64 {
    0.2
}

/// Default simulated duration of a drop test in seconds (Phase 5B).
pub fn default_drop_duration_s() -> f64 {
    0.002
}

/// Default number of output frames of a drop test (Phase 5B).
pub fn default_drop_frames() -> u32 {
    20
}

/// Default fraction of the stable time step of a drop test (Phase 5B).
pub fn default_drop_dt_scale() -> f64 {
    0.85
}

/// Default uniform modal damping ratio of a random vibration study (Phase 5B).
pub fn default_psd_damping() -> f64 {
    0.02
}

/// Default number of modes a random vibration study superposes (Phase 5B).
pub fn default_psd_max_modes() -> u32 {
    15
}

/// Default target kept volume fraction of a topology optimization (Phase 5D).
pub fn default_topo_volume_fraction() -> f64 {
    0.40
}

/// Default SIMP penalization exponent of a topology optimization (Phase 5D).
pub fn default_topo_penalty() -> f64 {
    3.0
}

/// Default maximum optimality-criteria iterations of a topology optimization (Phase 5D).
pub fn default_topo_max_iterations() -> u32 {
    25
}

/// Default θ of a transient thermal study (backward Euler).
pub fn default_theta() -> f64 {
    1.0
}

/// Default number of frequencies of a harmonic sweep.
pub fn default_harmonic_points() -> u32 {
    25
}

/// Default damping ratio ζ of a harmonic study.
pub fn default_damping_ratio() -> f64 {
    0.02
}

/// Default first load increment of a nonlinear static study (fraction of the full load).
pub fn default_initial_increment() -> f64 {
    0.25
}

/// Default maximum number of load increments of a nonlinear static study.
pub fn default_max_increments() -> u32 {
    40
}

/// Default stress-free reference temperature of a thermal-stress study (degrees Celsius).
pub fn default_reference_temp_c() -> f64 {
    20.0
}

fn default_modal_modes() -> u32 {
    6
}

fn default_buckle_modes() -> u32 {
    4
}

impl WireAnalysisType {
    pub fn is_static(&self) -> bool {
        matches!(self, Self::Static)
    }

    /// `true` for [`WireAnalysisType::Thermal`] (pure heat conduction).
    pub fn is_thermal(&self) -> bool {
        matches!(self, Self::Thermal)
    }

    /// `true` for [`WireAnalysisType::ThermalStress`].
    pub fn is_thermal_stress(&self) -> bool {
        matches!(self, Self::ThermalStress { .. })
    }

    /// `true` for [`WireAnalysisType::TransientThermal`] (Phase 4C).
    pub fn is_transient_thermal(&self) -> bool {
        matches!(self, Self::TransientThermal { .. })
    }

    /// `true` for [`WireAnalysisType::Harmonic`] (Phase 4C).
    pub fn is_harmonic(&self) -> bool {
        matches!(self, Self::Harmonic { .. })
    }

    /// `true` when the study solves a temperature field (thermal, thermal stress or transient
    /// thermal).
    pub fn uses_thermal(&self) -> bool {
        self.is_thermal() || self.is_thermal_stress() || self.is_transient_thermal()
    }

    /// `true` for [`WireAnalysisType::TopologyOpt`] (Phase 5D).
    pub fn is_topology(&self) -> bool {
        matches!(self, Self::TopologyOpt { .. })
    }

    /// A topology optimization with the default settings (Phase 5D).
    pub fn topology_default() -> Self {
        Self::TopologyOpt {
            volume_fraction: default_topo_volume_fraction(),
            penalty: default_topo_penalty(),
            filter_radius_m: 0.0,
            max_iterations: default_topo_max_iterations(),
            preserve_bc_regions: default_true(),
            symmetry_plane: None,
            crisp_edges: default_true(),
            min_member_thickness_m: 0.0,
        }
    }

    /// `true` for [`WireAnalysisType::NonlinearStatic`] (Phase 4A).
    pub fn is_nonlinear(&self) -> bool {
        matches!(self, Self::NonlinearStatic { .. })
    }

    /// A nonlinear static study with the default increment settings.
    pub fn nonlinear_default() -> Self {
        Self::NonlinearStatic {
            nonlinear_geometry: default_true(),
            initial_increment: default_initial_increment(),
            max_increments: default_max_increments(),
            line_search: false,
            arc_length: None,
            preload_loads: Vec::new(),
        }
    }

    /// `true` for [`WireAnalysisType::DropTest`] (Phase 5B).
    pub fn is_drop_test(&self) -> bool {
        matches!(self, Self::DropTest { .. })
    }

    /// The velocity mode a drop test runs with ([`WireDropVelocityMode::resolve`]); `None` for
    /// other analyses.
    pub fn drop_velocity_mode(&self) -> Option<WireDropVelocityMode> {
        match self {
            Self::DropTest { velocity_mode, initial_velocity_m_s, .. } => Some(WireDropVelocityMode::resolve(*velocity_mode, *initial_velocity_m_s)),
            _ => None,
        }
    }

    /// The warning for a drop test that gives no `velocity_mode` but a non-zero initial velocity,
    /// which therefore replaces the drop height as older versions did (`None` otherwise).
    /// `study` names the study in the message.
    pub fn legacy_drop_velocity_warning(&self, study: &str) -> Option<String> {
        match self {
            Self::DropTest { velocity_mode: None, initial_velocity_m_s, .. }
                if WireDropVelocityMode::resolve(None, *initial_velocity_m_s) == WireDropVelocityMode::ReplaceDropHeight =>
            {
                Some(format!(
                    "Drop study `{study}` has no velocity_mode: its initial velocity replaces the drop height, as older versions did. Set velocity_mode to add_to_drop_height to add it to the fall instead."
                ))
            }
            _ => None,
        }
    }

    /// `true` for [`WireAnalysisType::RandomVibration`] (Phase 5B).
    pub fn is_random_vibration(&self) -> bool {
        matches!(self, Self::RandomVibration { .. })
    }

    /// `true` for [`WireAnalysisType::CfdFlow`] (Phase 5A).
    pub fn is_cfd(&self) -> bool {
        matches!(self, Self::CfdFlow { .. })
    }

    /// `true` when the study solves displacements (every kind but steady and transient thermal
    /// and CFD).
    pub fn uses_structural(&self) -> bool {
        !(self.is_thermal() || self.is_transient_thermal() || self.is_cfd())
    }
}

/// `skip_serializing_if` helper: leave a `false` flag out so older requests stay byte-identical.
fn is_false(b: &bool) -> bool {
    !*b
}

/// `skip_serializing_if` helper: leave a `0.0` length out so older requests stay byte-identical.
fn is_zero_f64(v: &f64) -> bool {
    *v == 0.0
}

/// Face-tagged closed boundary triangulation in SI metres, plus exact analytic surfaces.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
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
#[serde(deny_unknown_fields)]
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
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum WireAnalyticSurface {
    Plane { point_m: [f64; 3], normal: [f64; 3] },
    Cylinder { origin_m: [f64; 3], axis: [f64; 3], radius_m: f64 },
    Cone { apex_m: [f64; 3], axis: [f64; 3], half_angle_rad: f64 },
    Sphere { center_m: [f64; 3], radius_m: f64 },
    Torus { center_m: [f64; 3], axis: [f64; 3], major_m: f64, minor_m: f64 },
}

/// Isotropic engineering material in SI units.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WireMaterial {
    pub name: String,
    pub young_pa: f64,
    pub poisson: f64,
    pub density_kg_m3: Option<f64>,
    pub yield_pa: Option<f64>,
    /// Thermal conductivity in W/(m·K) (Phase 3D).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conductivity_w_m_k: Option<f64>,
    /// Linear coefficient of thermal expansion in 1/K (Phase 3D).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thermal_expansion_1_k: Option<f64>,
    /// Material reference (stress-free) temperature in degrees Celsius (Phase 3D).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_temp_c: Option<f64>,
    /// Linear isotropic hardening modulus `H` in pascals for von Mises plasticity (Phase 4A;
    /// `0.0` = perfectly plastic). Only nonlinear static studies use it; needs `yield_pa`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hardening_modulus_pa: Option<f64>,
    /// Specific heat capacity in J/(kg·K) (Phase 4C; transient thermal studies need it).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub specific_heat_j_kg_k: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WireMeshSettings {
    /// Target element edge length in metres (`None` = automatic).
    pub target_size_m: Option<f64>,
    /// Quadratic Tet10 (recommended) vs linear Tet4.
    #[serde(default = "default_true")]
    pub quadratic: bool,
    #[serde(default = "default_max_tets")]
    pub max_tets: usize,
    /// Target element layers through thin walls (maps to `QualityOptions.proximity`; `None` -> worker default `2.0`, `Some(0.0)` disables).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layers_through_thickness: Option<f64>,
    /// Per-face local mesh size overrides (`QualityOptions.locals`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub local_sizes: Vec<WireLocalMeshSize>,
}

/// A finer element size on some faces (a mesh size control).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WireLocalMeshSize {
    pub name: String,
    #[serde(default)]
    pub face_names: Vec<String>,
    /// Body-qualified faces (multi-body jobs); when not empty these replace `face_names`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub face_refs: Vec<WireFaceRef>,
    /// Target element edge length on these faces in SI metres.
    pub target_size_m: f64,
}

fn default_true() -> bool {
    true
}

/// `skip_serializing_if` helper: leave a `true` default out so older requests stay byte-identical.
fn is_true(b: &bool) -> bool {
    *b
}

fn default_max_tets() -> usize {
    500_000
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum WireConstraint {
    Fixed {
        name: String,
        #[serde(default)]
        face_names: Vec<String>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        face_refs: Vec<WireFaceRef>,
    },
    Displacement {
        name: String,
        #[serde(default)]
        face_names: Vec<String>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        face_refs: Vec<WireFaceRef>,
        /// Prescribed displacement in metres (`None` = free).
        values_m: [Option<f64>; 3],
    },
    /// Frictionless sliding support (normal displacement = 0, tangent & rotations free).
    Frictionless {
        name: String,
        #[serde(default)]
        face_names: Vec<String>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        face_refs: Vec<WireFaceRef>,
    },
    /// Mirror symmetry plane (normal displacement = 0). If `normal` is `None`, inferred from planar face analytic/mesh.
    Symmetry {
        name: String,
        #[serde(default)]
        face_names: Vec<String>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        face_refs: Vec<WireFaceRef>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        normal: Option<[f64; 3]>,
    },
    /// Cylindrical / pin support about an axis. If `origin_m`/`axis` are `None`, inferred from cylindrical face analytic.
    Cylindrical {
        name: String,
        #[serde(default)]
        face_names: Vec<String>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        face_refs: Vec<WireFaceRef>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        origin_m: Option<[f64; 3]>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        axis: Option<[f64; 3]>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        radial_m: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        axial_m: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        tangential_m: Option<f64>,
    },
    /// Prescribed temperature in degrees Celsius on the faces (thermal studies, Phase 3D).
    Temperature {
        name: String,
        #[serde(default)]
        face_names: Vec<String>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        face_refs: Vec<WireFaceRef>,
        temperature_c: f64,
    },
}

impl WireConstraint {
    /// The constraint's display name.
    pub fn name(&self) -> &str {
        match self {
            WireConstraint::Fixed { name, .. }
            | WireConstraint::Displacement { name, .. }
            | WireConstraint::Frictionless { name, .. }
            | WireConstraint::Symmetry { name, .. }
            | WireConstraint::Cylindrical { name, .. }
            | WireConstraint::Temperature { name, .. } => name,
        }
    }

    /// The persistent names of the faces the constraint is bound to.
    pub fn face_names(&self) -> &[String] {
        match self {
            WireConstraint::Fixed { face_names, .. }
            | WireConstraint::Displacement { face_names, .. }
            | WireConstraint::Frictionless { face_names, .. }
            | WireConstraint::Symmetry { face_names, .. }
            | WireConstraint::Cylindrical { face_names, .. }
            | WireConstraint::Temperature { face_names, .. } => face_names,
        }
    }

    /// The body-qualified face references the constraint is bound to, as given (may be empty).
    pub fn face_refs(&self) -> &[WireFaceRef] {
        match self {
            WireConstraint::Fixed { face_refs, .. }
            | WireConstraint::Displacement { face_refs, .. }
            | WireConstraint::Frictionless { face_refs, .. }
            | WireConstraint::Symmetry { face_refs, .. }
            | WireConstraint::Cylindrical { face_refs, .. }
            | WireConstraint::Temperature { face_refs, .. } => face_refs,
        }
    }

    /// The faces the constraint is bound to: `face_refs` when given, otherwise `face_names` on
    /// body 0.
    pub fn resolved_face_refs(&self) -> Vec<WireFaceRef> {
        resolve_face_refs(self.face_refs(), self.face_names())
    }

    /// `true` for thermal boundary conditions (prescribed temperature).
    pub fn is_thermal(&self) -> bool {
        matches!(self, WireConstraint::Temperature { .. })
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum WireLoad {
    /// Total force distributed over faces in newtons (converted to uniform face traction = F / A).
    ForceOnFaces {
        name: String,
        #[serde(default)]
        face_names: Vec<String>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        face_refs: Vec<WireFaceRef>,
        force_n: [f64; 3],
    },
    /// Uniform pressure in pascals (positive pushing inward against outward normal).
    Pressure {
        name: String,
        #[serde(default)]
        face_names: Vec<String>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        face_refs: Vec<WireFaceRef>,
        pressure_pa: f64,
    },
    /// Body gravity acceleration in m/s².
    Gravity { name: String, acceleration_m_s2: [f64; 3] },
    /// Remote force & moment (torque) distributed onto face(s). If `point_m` is `None`, uses area-weighted face centroid.
    RemoteLoad {
        name: String,
        #[serde(default)]
        face_names: Vec<String>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        face_refs: Vec<WireFaceRef>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        point_m: Option<[f64; 3]>,
        #[serde(default)]
        force_n: [f64; 3],
        #[serde(default)]
        moment_n_m: [f64; 3],
    },
    /// Bearing load distributed across the loaded half of a cylindrical face. If `origin_m`/`axis` are `None`, inferred from cylinder analytic.
    BearingLoad {
        name: String,
        #[serde(default)]
        face_names: Vec<String>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        face_refs: Vec<WireFaceRef>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        origin_m: Option<[f64; 3]>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        axis: Option<[f64; 3]>,
        force_n: [f64; 3],
    },
    /// Centrifugal body load (requires material density).
    Centrifugal { name: String, angular_velocity_rad_s: f64, point_m: [f64; 3], axis: [f64; 3] },
    /// Uniform heat flux into the faces in W/m² (positive heats the part; Phase 3D).
    HeatFlux {
        name: String,
        #[serde(default)]
        face_names: Vec<String>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        face_refs: Vec<WireFaceRef>,
        flux_w_m2: f64,
    },
    /// Convection to an ambient fluid: film coefficient in W/(m²·K), ambient in °C (Phase 3D).
    Convection {
        name: String,
        #[serde(default)]
        face_names: Vec<String>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        face_refs: Vec<WireFaceRef>,
        film_w_m2_k: f64,
        ambient_temp_c: f64,
    },
    /// Volumetric heat generation in W/m³ (`body` = every body when `None`; Phase 3D).
    HeatGeneration {
        name: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        body: Option<u32>,
        power_w_m3: f64,
    },
}

impl WireLoad {
    /// The load's display name.
    pub fn name(&self) -> &str {
        match self {
            WireLoad::ForceOnFaces { name, .. }
            | WireLoad::Pressure { name, .. }
            | WireLoad::Gravity { name, .. }
            | WireLoad::RemoteLoad { name, .. }
            | WireLoad::BearingLoad { name, .. }
            | WireLoad::Centrifugal { name, .. }
            | WireLoad::HeatFlux { name, .. }
            | WireLoad::Convection { name, .. }
            | WireLoad::HeatGeneration { name, .. } => name,
        }
    }

    /// The persistent names of the faces the load acts on (empty for body loads).
    pub fn face_names(&self) -> &[String] {
        match self {
            WireLoad::ForceOnFaces { face_names, .. }
            | WireLoad::Pressure { face_names, .. }
            | WireLoad::RemoteLoad { face_names, .. }
            | WireLoad::BearingLoad { face_names, .. }
            | WireLoad::HeatFlux { face_names, .. }
            | WireLoad::Convection { face_names, .. } => face_names,
            WireLoad::Gravity { .. } | WireLoad::Centrifugal { .. } | WireLoad::HeatGeneration { .. } => &[],
        }
    }

    /// The body-qualified face references the load acts on, as given (empty for body loads).
    pub fn face_refs(&self) -> &[WireFaceRef] {
        match self {
            WireLoad::ForceOnFaces { face_refs, .. }
            | WireLoad::Pressure { face_refs, .. }
            | WireLoad::RemoteLoad { face_refs, .. }
            | WireLoad::BearingLoad { face_refs, .. }
            | WireLoad::HeatFlux { face_refs, .. }
            | WireLoad::Convection { face_refs, .. } => face_refs,
            WireLoad::Gravity { .. } | WireLoad::Centrifugal { .. } | WireLoad::HeatGeneration { .. } => &[],
        }
    }

    /// The faces the load acts on: `face_refs` when given, otherwise `face_names` on body 0
    /// (empty for body loads).
    pub fn resolved_face_refs(&self) -> Vec<WireFaceRef> {
        resolve_face_refs(self.face_refs(), self.face_names())
    }

    /// `true` for thermal loads (heat flux, convection, heat generation).
    pub fn is_thermal(&self) -> bool {
        matches!(self, WireLoad::HeatFlux { .. } | WireLoad::Convection { .. } | WireLoad::HeatGeneration { .. })
    }
}

impl WireLocalMeshSize {
    /// The faces the size applies to: `face_refs` when given, otherwise `face_names` on body 0.
    pub fn resolved_face_refs(&self) -> Vec<WireFaceRef> {
        resolve_face_refs(&self.face_refs, &self.face_names)
    }
}

/// `refs` when not empty, otherwise every name in `names` on body 0.
fn resolve_face_refs(refs: &[WireFaceRef], names: &[String]) -> Vec<WireFaceRef> {
    if refs.is_empty() { names.iter().map(|n| WireFaceRef { body: 0, face: n.clone() }).collect() } else { refs.to_vec() }
}

/// One solid body in a multi-body assembly job (SI units).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WireBody {
    /// World/display identifier for diagnostics, face tags, and per-body summaries.
    pub id: String,
    pub geometry: WireGeometry,
    pub material: WireMaterial,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mesh: Option<WireMeshSettings>,
    /// Thin-wall shell idealization of this body (Phase 5C).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shell: Option<WireShellSection>,
}

/// Body-qualified face reference in a multi-body `WireJob`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WireFaceRef {
    /// 0-based index into `WireJob.bodies`.
    pub body: u32,
    pub face: String,
}

/// Bonded mortar tie between two non-matching body surfaces (`fieldcraft_model::Tie`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WireTie {
    pub name: String,
    pub main: Vec<WireFaceRef>,
    pub secondary: Vec<WireFaceRef>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub position_tolerance_m: Option<f64>,
}

/// Unilateral (no-tension) penalty contact between two body surfaces (Phase 4A).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WireContact {
    pub name: String,
    pub main: Vec<WireFaceRef>,
    pub secondary: Vec<WireFaceRef>,
    /// Coulomb friction coefficient (`0.0` = frictionless).
    #[serde(default)]
    pub friction: f64,
    /// Multiplier on the automatic penalty stiffness (`None` = 1).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub penalty_scale: Option<f64>,
}

/// Per-body result summary for multi-body assemblies (zero cross-body stress averaging).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WireBodySummary {
    pub id: String,
    pub node_count: usize,
    pub element_count: usize,
    pub max_displacement_m: f64,
    pub max_von_mises_pa: f64,
    pub min_safety_factor: Option<f64>,
    /// Lowest temperature on this body in °C (thermal studies, Phase 3D).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_temperature_c: Option<f64>,
    /// Highest temperature on this body in °C (thermal studies, Phase 3D).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_temperature_c: Option<f64>,
}

fn default_suggest_tolerance_m() -> f64 {
    1e-4
}

/// `<dir>/suggest_request.json` of `fea-worker suggest-ties <dir>`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WireSuggestTiesRequest {
    pub protocol_version: u32,
    pub bodies: Vec<WireBody>,
    #[serde(default = "default_suggest_tolerance_m")]
    pub tolerance_m: f64,
}

/// One face pair of two bodies that touch (a candidate [`WireTie`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WireTieSuggestion {
    pub main: WireFaceRef,
    pub secondary: WireFaceRef,
    pub main_body_id: String,
    pub secondary_body_id: String,
    pub gap_m: f64,
    pub overlap_area_m2: f64,
    pub exact: bool,
}

/// `<dir>/suggestions.json` written by `fea-worker suggest-ties <dir>`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WireSuggestTiesResponse {
    pub protocol_version: u32,
    pub suggestions: Vec<WireTieSuggestion>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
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
    /// Named solver/wire capabilities advertised by this worker build (protocol v4+; empty for
    /// older worker declarations).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub capabilities: Vec<String>,
}

impl WireWorkerInfo {
    /// Stable key for result caches: any change of protocol, worker or solver invalidates them.
    pub fn cache_fingerprint(&self) -> String {
        format!("p{}:{}:{}:{}", self.protocol_version, self.worker_version, self.worker_git_rev, self.fieldcraft_rev)
    }

    /// Whether this worker advertises the named capability.
    pub fn has_capability(&self, capability: &str) -> bool {
        self.capabilities.iter().any(|c| c == capability)
    }

    /// Capabilities from `required` that this worker does not advertise.
    pub fn missing_capabilities<'a>(&self, required: &[&'a str]) -> Vec<&'a str> {
        required.iter().copied().filter(|cap| !self.has_capability(cap)).collect()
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
    /// Relative force equilibrium error normalized by gross load scale
    /// ([`Self::equilibrium_force_scale_n`]), or `0.0` when the load scale is zero.
    pub equilibrium_error_rel: f64,
    pub strain_energy_j: f64,
    pub mesh_elapsed_ms: u64,
    pub solve_elapsed_ms: u64,
    pub warnings: Vec<String>,
    /// Remarks that do not question a result.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<String>,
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
    /// Output mesh quality: the corner shape metrics and a scaled-Jacobian histogram.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mesh_quality: Option<WireMeshQuality>,
    /// Element-to-element stress jumps on the surface (a discretization error indicator).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stress_jump: Option<WireStressJumpStats>,
    /// Optional relative path to the volumetric VTK XML UnstructuredGrid (`mesh.vtu`), written
    /// only when [`WireJob::export_volume_vtu`] asks for it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub volume_vtu_file: Option<String>,
    /// Natural frequencies, participation and effective mass of a modal analysis.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub modal: Option<WireModalSummary>,
    /// Buckling load factors of a linear buckling analysis.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub buckling: Option<WireBucklingSummary>,
    /// Per-body results of a multi-body assembly (left out for a single body).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub body_summaries: Vec<WireBodySummary>,
    /// Steady thermal results (Phase 3D); absent for non-thermal solves.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thermal: Option<WireThermalSummary>,
    /// Nonlinear static results (Phase 4A); absent for every other analysis.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nonlinear: Option<WireNonlinearSummary>,
    /// Transient thermal results (Phase 4C); absent for every other analysis.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transient_thermal: Option<WireTransientThermalSummary>,
    /// Harmonic frequency response results (Phase 4C); absent for every other analysis.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub harmonic: Option<WireHarmonicSummary>,
    /// S–N fatigue results (Phase 5C); absent unless [`WireJob::fatigue`] asked for them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fatigue: Option<WireFatigueSummary>,
    /// Optional relative path to the volumetric section-cut field (`volume_field.bin`, `FXVF`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub volume_field_file: Option<String>,
    /// SIMP topology optimization summary (Phase 5D).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub topology: Option<WireTopologySummary>,
    /// Explicit dynamics drop test summary (Phase 5B).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drop_test: Option<WireDropSummary>,
    /// Random vibration (PSD) summary (Phase 5B).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub psd: Option<WirePsdSummary>,
    /// CFD airflow and conjugate heat transfer summary (Phase 5A).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cfd: Option<WireCfdSummary>,
    /// Absolute resultant force residual `|F_applied + F_reaction|` in N (protocol v4+).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub equilibrium_force_residual_n: Option<f64>,
    /// Gross force scale used to normalize [`Self::equilibrium_error_rel`] in N (protocol v4+).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub equilibrium_force_scale_n: Option<f64>,
    /// Relative moment equilibrium error `|M_applied + M_reaction| / M_scale` (protocol v4+).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub moment_equilibrium_error_rel: Option<f64>,
    /// Absolute resultant moment residual `|M_applied + M_reaction|` in N·m (protocol v4+).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub moment_equilibrium_residual_n_m: Option<f64>,
}

/// One streamline of a CFD study, traced through the final velocity field (Phase 5A).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WireStreamline {
    /// Points along the line in metres, upstream first.
    pub points_m: Vec<[f64; 3]>,
    /// Flow speed at each point in m/s.
    pub speed_m_s: Vec<f64>,
}

/// Results of a CFD airflow study (Phase 5A).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WireCfdSummary {
    pub mode: WireFlowMode,
    /// Lattice cells along x, y and z.
    pub grid_dims: [usize; 3],
    /// Lattice cell size in metres.
    pub cell_size_m: f64,
    /// Cells the fluid fills.
    pub fluid_cells: usize,
    /// Lattice time steps run.
    pub steps_run: u64,
    /// `true` when the flow stopped changing before the step cap.
    pub steady_converged: bool,
    /// Largest flow speed in the fluid in m/s.
    pub max_velocity_m_s: f64,
    /// Mean gauge pressure over the inlet face in Pa.
    pub mean_inlet_pressure_pa: f64,
    /// Mean gauge pressure over the outlet face in Pa.
    pub mean_outlet_pressure_pa: f64,
    /// `mean_inlet_pressure_pa - mean_outlet_pressure_pa` in Pa.
    pub pressure_drop_pa: f64,
    /// Force the fluid exerts on the part (or the duct walls) along the flow, in N.
    pub drag_force_n: f64,
    /// Magnitude of the force across the flow, in N.
    pub lift_force_n: f64,
    /// Total force the fluid exerts on the part (or the duct walls), in N.
    pub total_force_n: [f64; 3],
    /// `ρ U L / μ` with the inlet speed and the characteristic length: a duct's hydraulic diameter,
    /// or the widest extent across the flow of the largest body or group of bodies close together.
    pub reynolds_number: f64,
    /// Lowest fluid or solid temperature in °C (heat transfer only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_temperature_c: Option<f64>,
    /// Highest fluid or solid temperature in °C (heat transfer only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_temperature_c: Option<f64>,
    /// Highest temperature in the part in °C (heat transfer through a conducting part only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_solid_temperature_c: Option<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub streamlines: Vec<WireStreamline>,
    /// How the run to a steady state went: why it stopped and each monitored quantity's final
    /// residual. Absent from older workers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub convergence: Option<WireCfdConvergence>,
    /// Legacy, kept only so older cached results still read: how many times an older worker's
    /// CHT raised the fluid's conductivity to keep a coarse grid free of over- and undershoot
    /// (a raise overstated the heat the air takes from the part, so those part temperatures were
    /// indicative only). The current coupled CHT solver always uses the real fluid conductivity
    /// (plus a subgrid eddy term with LES) and never raises it, so new solves leave this absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fluid_conductivity_factor: Option<f64>,
}

/// Why a CFD run stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WireCfdStopReason {
    /// Every monitored quantity settled below the tolerance: the flow is steady.
    Steady,
    /// The step limit came first: the result is a snapshot of a flow still changing.
    StepLimit,
}

/// One monitored quantity's final residual: its relative change over the last window (the
/// spread of its values over the window over its largest magnitude so far).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WireCfdResidual {
    /// `velocity`, `temperature` (with heat), `drag` (external flow) or `wall force` (internal).
    pub quantity: String,
    pub value: f64,
}

/// The convergence record of a CFD run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WireCfdConvergence {
    pub stop_reason: WireCfdStopReason,
    /// The relative change every residual must stay below, two windows running, for the flow
    /// to count as steady.
    pub tolerance: f64,
    /// Lattice time steps per residual window.
    pub window_steps: u64,
    /// `true` when the residuals are those of running means (a turbulent flow that never stops
    /// fluctuating is steady once its means settle).
    #[serde(default, skip_serializing_if = "is_false")]
    pub averaged: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub residuals: Vec<WireCfdResidual>,
}

impl WireCfdConvergence {
    /// The residual furthest from settling (the largest; a non-finite one first).
    pub fn largest_residual(&self) -> Option<&WireCfdResidual> {
        self.residuals.iter().fold(None, |best: Option<&WireCfdResidual>, r| match best {
            Some(b) if !(r.value > b.value || (r.value.is_nan() && !b.value.is_nan())) => Some(b),
            _ => Some(r),
        })
    }
}

/// One sample of a drop test's time history (Phase 5B).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WireDropHistoryPoint {
    pub time_s: f64,
    pub max_displacement_m: f64,
    pub max_von_mises_pa: f64,
    pub kinetic_energy_j: f64,
    pub internal_energy_j: f64,
    pub contact_force_n: f64,
}

/// Results of an explicit dynamics drop test (Phase 5B).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WireDropSummary {
    /// Launch or impact speed magnitude in m/s (kept for backward compatibility; see
    /// [`Self::launch_speed_m_s`], [`Self::observed_impact_speed_m_s`] and
    /// [`Self::floor_contact_detected`] for unambiguous release vs contact speeds).
    pub impact_velocity_m_s: f64,
    pub duration_s: f64,
    pub increments: u64,
    pub min_dt_s: f64,
    pub peak_von_mises_pa: f64,
    pub peak_displacement_m: f64,
    pub peak_contact_force_n: f64,
    pub peak_deceleration_g: f64,
    pub energy_balance_rel: f64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub history: Vec<WireDropHistoryPoint>,
    /// Initial velocity magnitude at release / impact-start in m/s (protocol v4+).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub launch_speed_m_s: Option<f64>,
    /// Observed speed magnitude at first actual floor contact in m/s (`Some(v)` only when floor
    /// contact occurred; `None` when no contact occurred during the simulated interval).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observed_impact_speed_m_s: Option<f64>,
    /// `true` when actual floor contact occurred during the simulated interval.
    #[serde(default)]
    pub floor_contact_detected: bool,
}

/// Results of a base-excited random vibration (PSD) study (Phase 5B).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WirePsdSummary {
    pub direction: [f64; 3],
    pub modes_used: usize,
    pub input_rms_g: f64,
    pub max_disp_1sigma_m: f64,
    pub max_disp_3sigma_m: f64,
    pub max_von_mises_1sigma_pa: f64,
    pub max_von_mises_3sigma_pa: f64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub modal_frequencies_hz: Vec<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub modal_rms: Vec<f64>,
}

/// Results of a SIMP topology optimization (Phase 5D).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WireTopologySummary {
    /// Requested kept volume fraction.
    pub volume_fraction_target: f64,
    /// Kept volume fraction of the final design (`Σ ρ_e V_e / Σ V_e`).
    pub volume_fraction_achieved: f64,
    /// SIMP penalization exponent used.
    pub penalty: f64,
    /// Sensitivity filter radius used, in metres (the auto-picked one when the study gave `0`).
    pub filter_radius_m: f64,
    /// Compliance `fᵀu` of the uniform starting design, in joules.
    pub compliance_initial_j: f64,
    /// Compliance `fᵀu` of the final design, in joules.
    pub compliance_final_j: f64,
    /// Optimality-criteria iterations run.
    pub iterations: u32,
    /// `true` when the largest density change fell below the tolerance, or a crisp-edged
    /// design's compliance stopped changing at full sharpness, before the iteration cap.
    pub converged: bool,
    /// Compliance of every iteration's design, in joules (iteration 0 first), up to the delivered
    /// design: when a run that did not settle delivers an earlier, stiffer iterate (with a
    /// warning), the history ends at that iterate, so it is shorter than `iterations + 1` and its
    /// last value is `compliance_final_j`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub compliance_history_j: Vec<f64>,
    /// Grey measure `M_n = 4 Σ V_e ρ_e (1 − ρ_e) / Σ V_e` of the final design over the optimized
    /// (not preserved) elements: `0` all solid or void, `1` all at `ρ = 0.5`. Absent from results
    /// of workers that predate it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grey_measure: Option<f64>,
    /// Final Heaviside projection sharpness `β` (threshold [`TOPOLOGY_PROJECTION_ETA`]) when the
    /// study used crisp edges; absent otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub projection_beta: Option<f64>,
}

/// Mean-stress correction of an S–N fatigue evaluation (Phase 5C).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WireMeanStressCorrection {
    None,
    #[default]
    Goodman,
    Gerber,
    Soderberg,
    /// Smith–Watson–Topper: `σ_eq = √(σ_a (σ_a + σ_m))`. Needs no strength value.
    SmithWatsonTopper,
}

/// One point of a measured S–N curve: the fully reversed (`R = −1`) stress amplitude that breaks
/// a smooth specimen after `cycles` cycles.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WireSnPoint {
    pub cycles: f64,
    pub amplitude_pa: f64,
}

/// Scatter of the tests behind an S–N curve and the share of parts that must outlive the result.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WireFatigueScatter {
    /// Standard deviation of `log10` of the life about the curve.
    pub log_life_sd: f64,
    /// Share of parts that must reach the design life, in percent (50 to 99.99).
    pub survival_percent: f64,
    /// Number of failures behind the curve and its standard deviation. When given, the design curve
    /// also allows for so few tests, with 95% confidence.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tests: Option<u32>,
}

/// Material group whose published Neuber lengths a notch allowance uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WireNotchMaterial {
    /// Carbon and low-alloy steel.
    Steel,
    /// Wrought aluminium alloy, heat treated (T tempers).
    AluminiumHeatTreated,
    /// Wrought aluminium alloy, annealed or strain hardened (O and H tempers).
    AluminiumStrainHardened,
}

/// Default load ratio `R = σ_min / σ_max` of a fatigue evaluation (fully reversed).
pub fn default_load_ratio() -> f64 {
    -1.0
}

/// Default knee of the S–N curve: cycles at the endurance limit.
pub fn default_endurance_cycles() -> f64 {
    1e6
}

/// Default number of design load cycles.
pub fn default_design_cycles() -> f64 {
    1e6
}

/// S–N (Basquin) fatigue post-processing settings (Phase 5C, SI units).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WireFatigueConfig {
    /// Load ratio `R`: the cycle runs between the solved load and `R` times it (`-1` fully
    /// reversed, `0` pulsating).
    #[serde(default = "default_load_ratio")]
    pub load_ratio: f64,
    /// Ultimate tensile strength `S_ut` in pascals.
    pub ultimate_pa: f64,
    /// Endurance limit `S_e` in pascals (fully reversed amplitude at `endurance_cycles`).
    pub endurance_pa: f64,
    /// Cycles at the endurance limit `N_e` (the knee of the S–N curve).
    #[serde(default = "default_endurance_cycles")]
    pub endurance_cycles: f64,
    /// Number of load cycles the part must survive (damage = design cycles / life).
    #[serde(default = "default_design_cycles")]
    pub design_cycles: f64,
    /// Mean-stress correction.
    #[serde(default)]
    pub mean_stress: WireMeanStressCorrection,
    /// A measured fully reversed S–N curve, cycles ascending and amplitude descending. When not
    /// empty it replaces the assumed line through `(10³, 0.9 S_ut)` and `(N_e, S_e)`: lives are
    /// read between the points on log–log axes, the end segments continue past them, and only an
    /// amplitude at or below `endurance_pa` lives for ever (`endurance_cycles` is not used).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sn_curve: Vec<WireSnPoint>,
    /// Lowers the curve, a median one, to a design curve that a chosen share of parts outlives.
    /// Every result then comes from the design curve, with the median life beside it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scatter: Option<WireFatigueScatter>,
    /// Also estimate the life with Neuber's allowance for small notches in this material group.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notch_material: Option<WireNotchMaterial>,
}

/// Per-body fatigue (S–N) result summary for multi-body assemblies (evaluated using each body's
/// own material properties before aggregating assembly minimums).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WireFatigueBodySummary {
    pub body_name: String,
    pub max_von_mises_pa: f64,
    pub max_stress_amplitude_pa: f64,
    pub min_cycles: f64,
    pub max_damage: f64,
    /// Fatigue safety factor for this body evaluated at `design_cycles` under proportional
    /// load-cycle scaling.
    pub min_safety_factor: f64,
    /// Separate infinite-life endurance safety factor for this body, when computed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endurance_safety_factor: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub yield_pa: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uts_pa: Option<f64>,
}

/// The most damaged point of a fatigue evaluation. Lives use the display cap `1e9` for an infinite
/// life, like [`WireFatigueSummary::min_life_cycles`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WireFatigueGoverning {
    /// Where it is, in metres.
    pub position_m: [f64; 3],
    /// Von Mises stress of the cycle's amplitude tensor.
    pub amplitude_pa: f64,
    /// Tensile mean stress the correction used: the larger of the mean tensor's trace and its
    /// largest principal stress, `0` when both are compressive.
    pub mean_pa: f64,
    /// Trace of the mean stress tensor (negative = compressive on balance, which earns no credit).
    pub mean_trace_pa: f64,
    /// Equivalent fully reversed amplitude read on the S–N curve.
    pub equivalent_pa: f64,
    /// Life if every stress were 10% higher.
    pub life_at_110_percent_cycles: f64,
    /// Shortest life from the unaveraged stresses of any element of this body (solids).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unaveraged_life_cycles: Option<f64>,
    /// Life with the mean stress lowered by local yielding, when the cycle's elastic peak exceeds
    /// the yield strength. An estimate beside the elastic life, never used for the verdict.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub yield_relaxed_life_cycles: Option<f64>,
}

/// The shortest life when small notches count for less than their elastic peak stress (Neuber's
/// length with the constants of NASA TM X-54535). An estimate beside [`WireFatigueSummary::min_life_cycles`],
/// never used for the verdict.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WireFatigueNotchEstimate {
    /// Shortest life over the surface (`1e9` = infinite).
    pub life_cycles: f64,
    /// Design-life safety factor at that point.
    pub safety_factor: f64,
    /// Where it is, in metres.
    pub position_m: [f64; 3],
    /// Stress used over elastic stress at the most damaged point of the plain evaluation.
    pub stress_factor: f64,
    /// Notch radius read from the stress gradient there; absent without a notch.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notch_radius_m: Option<f64>,
}

/// Fatigue results block of [`WireResultSummary`] (Phase 5C).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WireFatigueSummary {
    pub load_ratio: f64,
    pub mean_stress: WireMeanStressCorrection,
    /// Shortest life over the part in cycles (`1e9` = infinite life: a display cap, set when
    /// `infinite_life`; a finite life is reported as computed and can exceed it only when the
    /// endurance knee `N_e` does).
    pub min_life_cycles: f64,
    /// Largest Miner damage `design_cycles / life` (`0` for an infinite life, whatever the
    /// design life).
    pub max_damage: f64,
    /// Smallest fatigue safety factor evaluated at `design_cycles` under proportional load-cycle
    /// scaling (`min_fatigue_sf >= 1.0` iff `min_life_cycles >= design_cycles` and
    /// `max_damage <= 1.0`; kept separate from [`Self::endurance_safety_factor`]).
    pub min_fatigue_sf: f64,
    pub design_cycles: f64,
    /// True when every node is below the endurance limit.
    pub infinite_life: bool,
    /// Separate infinite-life endurance margin (protocol v4+; kept distinct from design-life
    /// [`Self::min_fatigue_sf`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endurance_safety_factor: Option<f64>,
    /// Per-body fatigue results evaluated with each body's own material properties (protocol v4+).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub body_results: Vec<WireFatigueBodySummary>,
    /// The most damaged point; absent from workers without [`CAP_FATIGUE_SIGNED_STRESS`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub governing: Option<WireFatigueGoverning>,
    /// Shortest life on the median curve, when [`WireFatigueConfig::scatter`] made
    /// `min_life_cycles` a design life (`1e9` = infinite).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub median_life_cycles: Option<f64>,
    /// Life with the allowance for small notches, when [`WireFatigueConfig::notch_material`] asked
    /// for it and the solved stress allows it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notch_estimate: Option<WireFatigueNotchEstimate>,
}

/// Thin-wall shell idealization (Phase 5C): the named faces (one skin or the mid-surface of each
/// wall; an empty or closed list is refused) become `Tri3` shell elements of `thickness_m`, with the reference surface `offset` (a fraction of
/// the thickness in `-0.5..=0.5`) from the mid-surface.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WireShellSection {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub face_names: Vec<String>,
    pub thickness_m: f64,
    #[serde(default)]
    pub offset: f64,
}

/// The temperature range at one solved time of a transient thermal study (Phase 4C).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WireTimeTempPoint {
    pub time_s: f64,
    pub min_temperature_c: f64,
    pub max_temperature_c: f64,
}

/// Transient thermal results block of [`WireResultSummary`] (Phase 4C).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WireTransientThermalSummary {
    pub end_time_s: f64,
    /// The time increment the study asked for in seconds (`TransientThermal::dt_s`). The solver
    /// divides the end time into `step_count` equal increments, so the increment it actually
    /// took is [`Self::actual_dt_s`].
    pub dt_s: f64,
    pub initial_temp_c: f64,
    /// Number of time increments solved.
    pub step_count: usize,
    /// Lowest temperature in °C at the end time (the final state only, not over the history).
    pub min_temperature_c: f64,
    /// Highest temperature in °C at the end time (the final state only, not over the history).
    pub max_temperature_c: f64,
    /// One point per saved time, from `t = 0` to the end time: every solved increment when
    /// `history.len() == step_count + 1`, otherwise the solver kept every few increments of a
    /// large model (always the first and the last).
    pub history: Vec<WireTimeTempPoint>,
    /// The time increment the solver actually took in seconds: `end_time_s / step_count`, equal
    /// steps (absent from older workers, which also stepped this way).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub actual_dt_s: Option<f64>,
    /// Lowest temperature in °C at any saved time from `t = 0` to the end time (the minimum of
    /// `history[..].min_temperature_c`, the initial state included). Absent from older workers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub overall_min_temperature_c: Option<f64>,
    /// Highest temperature in °C at any saved time from `t = 0` to the end time (the maximum of
    /// `history[..].max_temperature_c`, the initial state included). Absent from older workers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub overall_max_temperature_c: Option<f64>,
}

/// The peak response at one frequency of a harmonic sweep (Phase 4C).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WireHarmonicPoint {
    pub frequency_hz: f64,
    /// Largest nodal complex displacement amplitude `|U|` in metres.
    pub max_amplitude_m: f64,
    /// Phase of the dominant component at the peak node, degrees in `[-180, 180]`.
    pub phase_deg: f64,
}

/// Harmonic frequency response results block of [`WireResultSummary`] (Phase 4C).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WireHarmonicSummary {
    pub start_hz: f64,
    pub stop_hz: f64,
    pub damping_ratio: f64,
    /// Frequency of the largest amplitude of the sweep.
    pub peak_frequency_hz: f64,
    pub peak_amplitude_m: f64,
    /// One point per frequency of the sweep, in sweep order.
    pub sweep: Vec<WireHarmonicPoint>,
}

/// One converged load increment of a nonlinear static solve (Phase 4A).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WireIncrementPoint {
    /// Fraction of the full applied load reached (0..=1).
    pub load_factor: f64,
    pub max_displacement_m: f64,
    pub max_von_mises_pa: f64,
    pub reaction_force_mag_n: f64,
    /// Newton iterations this increment took to converge.
    pub iterations: usize,
}

/// Per-pair result of a unilateral contact (Phase 4A).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WireContactSummary {
    pub name: String,
    /// Secondary nodes in contact at the final increment.
    pub closed_nodes: usize,
    /// Secondary nodes that stayed open (a gap) at the final increment.
    pub open_nodes: usize,
    pub max_pressure_pa: f64,
    /// Total normal contact force in newtons.
    pub normal_force_n: f64,
    /// Largest remaining penalty penetration in metres.
    pub max_penetration_m: f64,
}

/// Nonlinear static results block of [`WireResultSummary`] (Phase 4A).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WireNonlinearSummary {
    pub nonlinear_geometry: bool,
    pub converged_increments: usize,
    /// Newton iterations of every solve the study took and that came to its end, also those that
    /// only gave a starting guess or whose state was dropped. The solver gives no count for a solve
    /// that failed, so those are left out.
    pub total_iterations: usize,
    pub cutbacks: usize,
    /// Load factor of the last converged increment (`1.0` when the full load was reached).
    pub final_load_factor: f64,
    /// Largest equivalent plastic strain (PEEQ, dimensionless).
    pub max_plastic_strain: f64,
    /// One point per converged increment. The surface frames are these increments (thinned
    /// evenly to at most [`MAX_SURFACE_FRAMES`], each labelled `λ = …`); the last frame is the
    /// final state and carries every field.
    pub history: Vec<WireIncrementPoint>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub contacts: Vec<WireContactSummary>,
}

/// Net steady-state heat transfer across one named physical thermal boundary or source.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WireBoundaryHeatFlow {
    pub name: String,
    /// Net heat transfer in watts (positive = heat into the solid, negative = heat out of the
    /// solid).
    pub net_heat_w: f64,
}

/// Steady thermal results block of [`WireResultSummary`] (Phase 3D).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WireThermalSummary {
    pub min_temperature_c: f64,
    pub max_temperature_c: f64,
    /// Largest nodal heat-flux magnitude in W/m².
    pub max_heat_flux_w_m2: f64,
    /// Net heat entering the solid across physical boundaries and volumetric sources in W (sum of
    /// positive net per-boundary heat transfers, not raw canceling nodal reaction sums).
    pub total_heat_in_w: f64,
    /// Net heat leaving the solid across physical boundaries and volumetric sinks in W (sum of
    /// magnitudes of negative net per-boundary heat transfers, not raw canceling nodal sums).
    pub total_heat_out_w: f64,
    /// Relative steady heat imbalance `|in - out| / max(in, out)` (`0.0` when
    /// [`Self::heat_flow_negligible`] is `true`).
    pub heat_balance_error_rel: f64,
    /// The study's stress-free reference temperature of a thermal-stress solve (°C): the
    /// fallback for a body whose material sets no `reference_temp_c` of its own. The value each
    /// body actually used is in [`Self::body_reference_temps_c`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_temp_c: Option<f64>,
    /// The effective stress-free temperature of each body of a thermal-stress solve (°C), in
    /// body order (`WireJob::bodies`, or one entry for a single-body job): the body material's
    /// own `reference_temp_c` when set, otherwise the study's [`Self::reference_temp_c`]. Empty
    /// for every other study and from older workers.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub body_reference_temps_c: Vec<f64>,
    /// Absolute steady heat balance residual `|total_heat_in_w - total_heat_out_w|` in W
    /// (protocol v4+).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub heat_balance_abs_w: Option<f64>,
    /// `true` when net heat flow is indistinguishable from zero (e.g. uniform-temperature body
    /// with no sources), so relative heat imbalance should not be treated as a mesh warning.
    #[serde(default)]
    pub heat_flow_negligible: bool,
    /// Net heat transfer per named physical thermal boundary / source (protocol v4+).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub boundary_heat_flows: Vec<WireBoundaryHeatFlow>,
}

/// One extracted natural mode of a modal analysis.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WireModeInfo {
    /// 1-based mode index.
    pub mode_number: usize,
    /// Natural frequency in Hz (`0.0` or near-zero for rigid-body modes).
    pub frequency_hz: f64,
    /// Eigenvalue `lambda = omega^2` in `(rad/s)^2`.
    pub eigenvalue: f64,
    /// True when `frequency_hz < 1e-2` (rigid-body mode on a free or partially constrained body).
    #[serde(default)]
    pub is_rigid_body: bool,
    /// Translational participation factors `[Gamma_x, Gamma_y, Gamma_z]`.
    pub participation: [f64; 3],
    /// Translational effective mass `[M_eff_x, M_eff_y, M_eff_z]` in kg.
    pub effective_mass_kg: [f64; 3],
    /// Fraction of total translational mass `[0..1]` along `[X, Y, Z]`.
    pub effective_mass_ratio: [f64; 3],
    /// Rotational participation factors `[Gamma_rx, Gamma_ry, Gamma_rz]`.
    #[serde(default)]
    pub rotation_participation: [f64; 3],
    /// Rotational effective mass `[I_eff_x, I_eff_y, I_eff_z]`.
    #[serde(default)]
    pub rotation_effective_mass: [f64; 3],
}

/// Modal analysis results carried in [`WireResultSummary::modal`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WireModalSummary {
    /// Total assembled model mass in kg.
    pub total_mass_kg: f64,
    /// Total translational mass along `[X, Y, Z]` in kg.
    pub total_mass_axis_kg: [f64; 3],
    /// Center of mass in SI metres.
    pub center_of_mass_m: [f64; 3],
    /// Extracted modes sorted by ascending frequency.
    pub modes: Vec<WireModeInfo>,
    /// Cumulative effective mass ratio summed over all extracted modes `[X, Y, Z]`.
    pub cumulative_mass_ratio: [f64; 3],
    /// Number of detected near-zero rigid-body modes.
    pub rigid_body_mode_count: usize,
}

/// One extracted buckling mode of a linear buckling analysis.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WireBuckleModeInfo {
    /// 1-based mode index.
    pub mode_number: usize,
    /// Buckling Load Factor (BLF, dimensionless `lambda`): applied loads multiplied by `load_factor`
    /// reach the linear bifurcation point `(K + lambda * K_sigma) phi = 0`.
    pub load_factor: f64,
}

/// Linear buckling results carried in [`WireResultSummary::buckling`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WireBucklingSummary {
    /// Lowest positive buckling load factors and mode indices, sorted ascending.
    pub modes: Vec<WireBuckleModeInfo>,
    /// Converged negative load factors (if applied loads were reversed, buckling occurs at `|lambda|`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub negative_load_factors: Vec<f64>,
    /// Optional shift used during extraction.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shift: Option<f64>,
    /// Number of load factors strictly between `0` and `shift` (Sylvester inertia count), when shifted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub below_shift: Option<usize>,
    /// Conservative engineering warning: linear eigenvalue buckling is an upper bound.
    pub conservative_warning: String,
}

/// Shape quality of the output volume mesh (metrics of each tetrahedron's four corners).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WireMeshQuality {
    pub min_scaled_jacobian: f64,
    pub mean_scaled_jacobian: f64,
    pub min_dihedral_deg: f64,
    pub max_dihedral_deg: f64,
    pub min_radius_ratio: f64,
    pub sliver_count: usize,
    pub inadmissible_count: usize,
    /// 5-bin scaled-Jacobian histogram counts: `[0..0.1, 0.1..0.2, 0.2..0.4, 0.4..0.6, 0.6..1.0+]`.
    pub jacobian_bins: [usize; 5],
}

/// Element-to-element stress jumps at exterior surface nodes: where the unaveraged stresses of
/// the elements sharing a node disagree, the mesh is too coarse (or the stress is singular).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WireStressJumpStats {
    /// Largest nodal jump `(max_elem_vm - min_elem_vm)` across exterior surface nodes shared by >= 2 elements (Pa).
    pub max_jump_pa: f64,
    /// Relative stress-jump indicator `max_jump_pa / max(surface_max_von_mises_pa, 1e-12)`.
    pub max_jump_rel: f64,
    /// RMS nodal stress jump divided by RMS surface von Mises (global discretization error proxy).
    pub rms_jump_rel: f64,
    /// 3D coordinates (SI metres) of the surface node with the largest stress jump.
    pub max_jump_pos_m: [f64; 3],
    /// Persistent CAD face name(s) touching the worst stress-jump node, if any.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub max_jump_faces: Vec<String>,
    /// Unaveraged peak von Mises at any element node (Pa): each element's own extrapolated
    /// stress, before nodal averaging.
    pub max_unaveraged_von_mises_pa: f64,
}

pub const SURFACE_FIELD_MAGIC: [u8; 4] = *b"FXSF";
/// The newest `FXSF` version, v3: v2 plus each frame's numeric [`SurfaceFrame::value`] and
/// [`SurfaceFrame::sample_index`] (a flags byte, an `f64` and a `u32` after the frame label).
/// [`WireSurfaceField::to_bytes`] writes v3 only when some frame carries either, and otherwise
/// writes [`SURFACE_FIELD_VERSION_V2`] byte for byte as before. Both versions are read; v1 blobs
/// are refused (SolidCraft caches are keyed on the worker fingerprint and re-solve).
pub const SURFACE_FIELD_VERSION: u32 = 3;
/// `FXSF` v2: named per-frame scalar fields, CAD face names and element perimeter edges, each
/// frame identified by its text label only.
pub const SURFACE_FIELD_VERSION_V2: u32 = 2;
pub const MAX_SURFACE_VERTICES: usize = 10_000_000;
pub const MAX_SURFACE_TRIANGLES: usize = 20_000_000;
pub const MAX_SURFACE_EDGES: usize = 30_000_000;
pub const MAX_SURFACE_FACES: usize = 1_000_000;
pub const MAX_SURFACE_FIELDS: usize = 64;
pub const MAX_SURFACE_FRAMES: usize = 256;
pub const MAX_SURFACE_STRING_BYTES: usize = 4096;

/// Phase 3D thermal surface fields: nodal temperature in °C (`"C"`).
pub const FIELD_TEMPERATURE: &str = "temperature";
/// Nodal heat-flux magnitude `|−k ∇T|` in W/m² (`"W/m^2"`).
pub const FIELD_HEAT_FLUX_MAG: &str = "heat_flux_mag";
/// Nodal heat-flux components in W/m² (`"W/m^2"`).
pub const FIELD_HEAT_FLUX_X: &str = "heat_flux_x";
pub const FIELD_HEAT_FLUX_Y: &str = "heat_flux_y";
pub const FIELD_HEAT_FLUX_Z: &str = "heat_flux_z";
/// Phase 4A nonlinear surface fields: equivalent plastic strain (PEEQ, dimensionless, `""`)
/// and contact pressure (`"Pa"`), both [`FieldLocation::Node`].
pub const FIELD_PLASTIC_STRAIN: &str = "plastic_strain";
pub const FIELD_CONTACT_PRESSURE: &str = "contact_pressure";
/// Phase 5C fatigue fields ([`FieldLocation::Node`]): `log10` of the life in cycles
/// (`"log10(N)"`, `9` = infinite life), Miner damage (`""`) and fatigue safety factor (`""`).
pub const FIELD_FATIGUE_LOG_LIFE: &str = "fatigue_log_life";
pub const FIELD_FATIGUE_DAMAGE: &str = "fatigue_damage";
pub const FIELD_FATIGUE_SF: &str = "fatigue_sf";
/// Node-averaged SIMP pseudo-density (`0.0` void .. `1.0` solid), Phase 5D topology optimization.
pub const FIELD_DENSITY: &str = "density";
/// Filtered design density `ρ̃` at the nodes of a crisp-edged topology result (`FXVF` only): the
/// final design is `ρ̄ = H(ρ̃)`, the smoothed Heaviside projection with threshold
/// [`TOPOLOGY_PROJECTION_ETA`] and sharpness [`TOPOLOGY_PROJECTION_BETA_MAX`], so `ρ̄ ≥ t` is
/// `ρ̃ ≥ H⁻¹(t)` with `ρ̃` interpolated smoothly.
pub const FIELD_DENSITY_FILTERED: &str = "density_filtered";
/// Threshold `η` of a crisp-edged topology optimization's Heaviside projection.
pub const TOPOLOGY_PROJECTION_ETA: f64 = 0.5;
/// Final sharpness `β` of a crisp-edged topology optimization's Heaviside projection (its
/// continuation doubles `β` from `1` up to this; runs under ten iterations end below it).
pub const TOPOLOGY_PROJECTION_BETA_MAX: f64 = 64.0;
/// A crisp-edged topology optimization's filter radius is at least this multiple of the minimum
/// member thickness.
pub const TOPOLOGY_THICKNESS_TO_RADIUS: f64 = 1.0;
/// Fluid speed magnitude in m/s (Phase 5A CFD).
pub const FIELD_VELOCITY_MAG: &str = "velocity_mag";
/// Fluid velocity components in m/s (`"m/s"`, CFD `FXVF` only; zero inside solids).
pub const FIELD_VELOCITY_X: &str = "velocity_x";
pub const FIELD_VELOCITY_Y: &str = "velocity_y";
pub const FIELD_VELOCITY_Z: &str = "velocity_z";
/// Fluid gauge pressure in Pa (Phase 5A CFD).
pub const FIELD_PRESSURE: &str = "pressure";

/// Byte length of the fixed `FXSF` header.
const SURFACE_HEADER_BYTES: usize = 28;

/// Where the values of a [`NamedScalarField`] live on the surface mesh.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum FieldLocation {
    /// One value per exterior surface vertex (`values.len() == positions_m.len()`).
    Node = 0,
    /// Three values per display triangle (`values.len() == tri_indices.len() * 3`).
    TriangleCorner = 1,
}

impl FieldLocation {
    /// Decodes the wire byte; any byte other than `0` or `1` is refused.
    pub fn from_u8(byte: u8) -> Option<Self> {
        match byte {
            0 => Some(Self::Node),
            1 => Some(Self::TriangleCorner),
            _ => None,
        }
    }

    /// Number of values a field at this location carries on a surface with `nv` vertices and
    /// `nt` display triangles.
    pub fn value_count(self, nv: usize, nt: usize) -> Option<usize> {
        match self {
            Self::Node => Some(nv),
            Self::TriangleCorner => nt.checked_mul(3),
        }
    }
}

/// One named scalar result field (SI units given by `unit`).
#[derive(Debug, Clone, PartialEq)]
pub struct NamedScalarField {
    pub name: String,
    pub unit: String,
    pub location: FieldLocation,
    pub min_val: f32,
    pub max_val: f32,
    pub values: Vec<f32>,
}

/// One result frame over the shared surface mesh.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SurfaceFrame {
    /// Display text of the frame (`"204.0 Hz"`, `"t = 12.00 s"`, …): distinct within a series
    /// but rounded, so identify a frame by [`Self::value`] or [`Self::sample_index`] when present.
    pub label: String,
    /// Nodal displacement vectors in SI metres (`[ux, uy, uz]`, len == `positions_m.len()`).
    pub displacements_m: Vec<[f32; 3]>,
    pub max_displacement_m: f32,
    pub fields: Vec<NamedScalarField>,
    /// The frame's exact position in its series, in SI units (finite; `FXSF` v3): the frequency
    /// in Hz of a harmonic sweep frame or the natural frequency in Hz of a modal mode; the time
    /// in s of a transient thermal or drop-test frame; the load factor λ of a nonlinear
    /// increment or the buckling load factor of a buckling mode (dimensionless); the iteration
    /// number of a topology snapshot. `None` for a single-state frame (static, steady thermal,
    /// thermal stress, CFD, the random-vibration σ levels, the final topology result) and in
    /// every `FXSF` v2 blob.
    pub value: Option<f64>,
    /// 0-based index of the sample this frame shows in the study's full series, which differs
    /// from the frame index once frames are thinned (`FXSF` v3): into
    /// `WireHarmonicSummary::sweep`, `WireTransientThermalSummary::history`,
    /// `WireNonlinearSummary::history`, `WireModalSummary::modes`, `WireBucklingSummary::modes`
    /// or the drop test's saved samples. `None` when the frame has no such sample and in every
    /// `FXSF` v2 blob.
    pub sample_index: Option<u32>,
}

/// `FXSF` v3 frame flag bit: [`SurfaceFrame::value`] is present.
const FRAME_HAS_VALUE: u8 = 1;
/// `FXSF` v3 frame flag bit: [`SurfaceFrame::sample_index`] is present.
const FRAME_HAS_SAMPLE_INDEX: u8 = 2;

/// Compact exterior boundary surface mesh + FEA result frames in SI units (`surface_field.bin`).
#[derive(Debug, Clone, PartialEq)]
pub struct WireSurfaceField {
    /// Undeformed exterior vertex positions in SI metres (`[x, y, z]`).
    pub positions_m: Vec<[f32; 3]>,
    /// Outward-oriented linear display triangles (Tet10 boundary faces subdivided 1 -> 4).
    pub tri_indices: Vec<[u32; 3]>,
    /// Per-triangle CAD face index (into `face_names`).
    pub tri_face: Vec<u32>,
    /// Persistent SolidCraft CAD face names indexed by `tri_face`.
    pub face_names: Vec<String>,
    /// Unique element boundary perimeter edges `[v0, v1]` (excluding internal 1->4 subdivision edges).
    pub element_edges: Vec<[u32; 2]>,
    /// Result frames (frame 0 = static solve; one frame per eigenmode for a modal analysis).
    pub frames: Vec<SurfaceFrame>,
}

fn put_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn put_f32(out: &mut Vec<u8>, v: f32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn put_f64(out: &mut Vec<u8>, v: f64) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn count_u32(what: &str, n: usize, max: usize) -> Result<u32, String> {
    if n > max {
        return Err(format!("surface field {what} count {n} exceeds limit {max}"));
    }
    u32::try_from(n).map_err(|_| format!("surface field {what} count {n} does not fit in u32"))
}

fn put_str(out: &mut Vec<u8>, what: &str, s: &str) -> Result<(), String> {
    let len = count_u32(&format!("{what} byte"), s.len(), MAX_SURFACE_STRING_BYTES)?;
    put_u32(out, len);
    out.extend_from_slice(s.as_bytes());
    Ok(())
}

/// Bounds-checked little-endian cursor over an untrusted blob.
struct Reader<'a> {
    bytes: &'a [u8],
    off: usize,
    /// What the blob is, for messages (`"surface field"`, `"volume field"`).
    kind: &'static str,
}

impl<'a> Reader<'a> {
    fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.off)
    }

    fn take(&mut self, n: usize, what: &str) -> Result<&'a [u8], String> {
        let end = self.off.checked_add(n).ok_or_else(|| format!("{} offset overflow reading {what}", self.kind))?;
        let slice = self.bytes.get(self.off..end).ok_or_else(|| format!("{} truncated reading {what} at byte {}", self.kind, self.off))?;
        self.off = end;
        Ok(slice)
    }

    fn u8(&mut self, what: &str) -> Result<u8, String> {
        Ok(self.take(1, what)?.first().copied().unwrap_or(0))
    }

    fn word(&mut self, what: &str) -> Result<[u8; 4], String> {
        let s = self.take(4, what)?;
        let mut w = [0u8; 4];
        w.copy_from_slice(s);
        Ok(w)
    }

    fn u32(&mut self, what: &str) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.word(what)?))
    }

    fn f32(&mut self, what: &str) -> Result<f32, String> {
        Ok(f32::from_le_bytes(self.word(what)?))
    }

    fn f64(&mut self, what: &str) -> Result<f64, String> {
        let s = self.take(8, what)?;
        let mut w = [0u8; 8];
        w.copy_from_slice(s);
        Ok(f64::from_le_bytes(w))
    }

    fn count(&mut self, what: &str, max: usize) -> Result<usize, String> {
        let n = self.u32(what)? as usize;
        if n > max {
            return Err(format!("{} {what} {n} exceeds limit {max}", self.kind));
        }
        Ok(n)
    }

    /// Refuses a declared array of `n` items of `item_bytes` each when fewer bytes remain, so a
    /// hostile header cannot make the reader allocate gigabytes before hitting EOF.
    fn ensure(&self, n: usize, item_bytes: usize, what: &str) -> Result<(), String> {
        let need = n.checked_mul(item_bytes).ok_or_else(|| format!("{} {what} size overflow", self.kind))?;
        if need > self.remaining() {
            return Err(format!("{} truncated: {what} needs {need} bytes, {} remain", self.kind, self.remaining()));
        }
        Ok(())
    }

    fn vec3s(&mut self, n: usize, what: &str) -> Result<Vec<[f32; 3]>, String> {
        self.ensure(n, 12, what)?;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push([self.f32(what)?, self.f32(what)?, self.f32(what)?]);
        }
        Ok(out)
    }

    fn f32s(&mut self, n: usize, what: &str) -> Result<Vec<f32>, String> {
        self.ensure(n, 4, what)?;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(self.f32(what)?);
        }
        Ok(out)
    }

    fn string(&mut self, what: &str) -> Result<String, String> {
        let len = self.count(&format!("{what} byte length"), MAX_SURFACE_STRING_BYTES)?;
        let raw = self.take(len, what)?;
        std::str::from_utf8(raw).map(str::to_owned).map_err(|_| format!("{} {what} is not valid UTF-8", self.kind))
    }
}

impl WireSurfaceField {
    /// Frame 0 (the static solve), when present.
    pub fn frame0(&self) -> Option<&SurfaceFrame> {
        self.frames.first()
    }

    /// Frame `idx` (a modal analysis has one frame per mode), when present.
    pub fn frame(&self, idx: usize) -> Option<&SurfaceFrame> {
        self.frames.get(idx)
    }

    /// The field called `name` in frame `frame_idx`.
    pub fn field(&self, frame_idx: usize, name: &str) -> Option<&NamedScalarField> {
        self.frames.get(frame_idx)?.fields.iter().find(|f| f.name == name)
    }

    /// Peak nodal-averaged von Mises stress over the surface (frame 0 `von_mises_avg`), else `0.0`.
    pub fn max_von_mises_pa(&self) -> f32 {
        self.field(0, "von_mises_avg").map_or(0.0, |f| f.max_val)
    }

    /// Lowest nodal-averaged von Mises stress over the surface (frame 0 `von_mises_avg`), else `0.0`.
    pub fn min_von_mises_pa(&self) -> f32 {
        self.field(0, "von_mises_avg").map_or(0.0, |f| f.min_val)
    }

    /// Peak displacement magnitude in frame 0, else `0.0`.
    pub fn max_displacement_m(&self) -> f32 {
        self.frame0().map_or(0.0, |f| f.max_displacement_m)
    }

    /// Frame 0 nodal displacements, else empty.
    pub fn displacements_m(&self) -> &[[f32; 3]] {
        self.frame0().map_or(&[], |f| f.displacements_m.as_slice())
    }

    /// `true` when some frame carries a [`SurfaceFrame::value`] or a
    /// [`SurfaceFrame::sample_index`], so [`Self::to_bytes`] writes `FXSF` v3.
    pub fn has_frame_values(&self) -> bool {
        self.frames.iter().any(|f| f.value.is_some() || f.sample_index.is_some())
    }

    /// Serialize to a deterministic little-endian binary blob: `FXSF` v3 when some frame carries
    /// a value or a sample index ([`Self::has_frame_values`]), otherwise `FXSF` v2 (unchanged).
    pub fn to_bytes(&self) -> Result<Vec<u8>, String> {
        let nv = self.positions_m.len();
        let nt = self.tri_indices.len();
        let nv32 = count_u32("vertex", nv, MAX_SURFACE_VERTICES)?;
        let nt32 = count_u32("triangle", nt, MAX_SURFACE_TRIANGLES)?;
        let ne32 = count_u32("edge", self.element_edges.len(), MAX_SURFACE_EDGES)?;
        let nf32 = count_u32("face name", self.face_names.len(), MAX_SURFACE_FACES)?;
        let nframes32 = count_u32("frame", self.frames.len(), MAX_SURFACE_FRAMES)?;
        if self.tri_face.len() != nt {
            return Err(format!("surface field has {} triangle face tags for {nt} triangles", self.tri_face.len()));
        }
        if self.tri_indices.iter().flatten().any(|&i| i >= nv32) {
            return Err("surface field triangle index out of bounds".into());
        }
        if nf32 > 0 && self.tri_face.iter().any(|&f| f >= nf32) {
            return Err("surface field triangle face index out of bounds".into());
        }
        if self.element_edges.iter().flatten().any(|&i| i >= nv32) {
            return Err("surface field edge index out of bounds".into());
        }

        let mut out = Vec::with_capacity(SURFACE_HEADER_BYTES + nv * 12 + nt * 16 + self.element_edges.len() * 8);
        let v3 = self.has_frame_values();
        out.extend_from_slice(&SURFACE_FIELD_MAGIC);
        put_u32(&mut out, if v3 { SURFACE_FIELD_VERSION } else { SURFACE_FIELD_VERSION_V2 });
        for n in [nv32, nt32, ne32, nf32, nframes32] {
            put_u32(&mut out, n);
        }
        for p in &self.positions_m {
            p.iter().for_each(|&c| put_f32(&mut out, c));
        }
        for t in &self.tri_indices {
            t.iter().for_each(|&i| put_u32(&mut out, i));
        }
        for &f in &self.tri_face {
            put_u32(&mut out, f);
        }
        for e in &self.element_edges {
            e.iter().for_each(|&i| put_u32(&mut out, i));
        }
        for name in &self.face_names {
            put_str(&mut out, "face name", name)?;
        }
        for frame in &self.frames {
            put_str(&mut out, "frame label", &frame.label)?;
            if v3 {
                // The flags, then the value (0.0 when absent) and the sample index (0 when absent).
                let mut flags = 0u8;
                if let Some(v) = frame.value {
                    if !v.is_finite() {
                        return Err(format!("surface frame '{}' has a non-finite value {v}", frame.label));
                    }
                    flags |= FRAME_HAS_VALUE;
                }
                if frame.sample_index.is_some() {
                    flags |= FRAME_HAS_SAMPLE_INDEX;
                }
                out.push(flags);
                put_f64(&mut out, frame.value.unwrap_or(0.0));
                put_u32(&mut out, frame.sample_index.unwrap_or(0));
            }
            put_f32(&mut out, frame.max_displacement_m);
            if frame.displacements_m.len() != nv {
                return Err(format!("surface frame '{}' has {} displacements for {nv} vertices", frame.label, frame.displacements_m.len()));
            }
            for u in &frame.displacements_m {
                u.iter().for_each(|&c| put_f32(&mut out, c));
            }
            put_u32(&mut out, count_u32("field", frame.fields.len(), MAX_SURFACE_FIELDS)?);
            for field in &frame.fields {
                put_str(&mut out, "field name", &field.name)?;
                put_str(&mut out, "field unit", &field.unit)?;
                out.push(field.location as u8);
                put_f32(&mut out, field.min_val);
                put_f32(&mut out, field.max_val);
                let expected = field.location.value_count(nv, nt).ok_or("surface field value count overflow")?;
                if field.values.len() != expected {
                    return Err(format!(
                        "surface field '{}' has {} values, expected {expected} for {:?}",
                        field.name,
                        field.values.len(),
                        field.location
                    ));
                }
                put_u32(&mut out, count_u32("field value", expected, usize::MAX)?);
                field.values.iter().for_each(|&v| put_f32(&mut out, v));
            }
        }
        Ok(out)
    }

    /// Deserialize and validate a little-endian `FXSF` v2 or v3 binary blob. A v3 frame's flags
    /// byte may set only the value and sample-index bits, a present value must be finite, and an
    /// absent value or index must be stored as zero, so a v3 blob with at least one value or index
    /// re-encodes to the same bytes.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < SURFACE_HEADER_BYTES {
            return Err("surface field too short".into());
        }
        let mut r = Reader { bytes, off: 0, kind: "surface field" };
        if r.take(4, "magic")? != SURFACE_FIELD_MAGIC.as_slice() {
            return Err("invalid surface field magic".into());
        }
        let version = r.u32("version")?;
        if version != SURFACE_FIELD_VERSION && version != SURFACE_FIELD_VERSION_V2 {
            return Err(format!(
                "unsupported surface field version {version} (expected {SURFACE_FIELD_VERSION}, or {SURFACE_FIELD_VERSION_V2} without frame values)"
            ));
        }
        let v3 = version == SURFACE_FIELD_VERSION;
        let nv = r.count("vertex count", MAX_SURFACE_VERTICES)?;
        let nt = r.count("triangle count", MAX_SURFACE_TRIANGLES)?;
        let ne = r.count("edge count", MAX_SURFACE_EDGES)?;
        let nf = r.count("face name count", MAX_SURFACE_FACES)?;
        let nframes = r.count("frame count", MAX_SURFACE_FRAMES)?;

        let positions_m = r.vec3s(nv, "positions")?;

        r.ensure(nt, 12, "triangles")?;
        let mut tri_indices = Vec::with_capacity(nt);
        for _ in 0..nt {
            let t = [r.u32("triangle")?, r.u32("triangle")?, r.u32("triangle")?];
            if t.iter().any(|&i| i as usize >= nv) {
                return Err("surface field triangle index out of bounds".into());
            }
            tri_indices.push(t);
        }

        r.ensure(nt, 4, "triangle faces")?;
        let mut tri_face = Vec::with_capacity(nt);
        for _ in 0..nt {
            let f = r.u32("triangle face")?;
            if nf > 0 && f as usize >= nf {
                return Err("surface field triangle face index out of bounds".into());
            }
            tri_face.push(f);
        }

        r.ensure(ne, 8, "edges")?;
        let mut element_edges = Vec::with_capacity(ne);
        for _ in 0..ne {
            let e = [r.u32("edge")?, r.u32("edge")?];
            if e.iter().any(|&i| i as usize >= nv) {
                return Err("surface field edge index out of bounds".into());
            }
            element_edges.push(e);
        }

        // Each name costs at least its 4-byte length prefix.
        r.ensure(nf, 4, "face names")?;
        let mut face_names = Vec::with_capacity(nf);
        for _ in 0..nf {
            face_names.push(r.string("face name")?);
        }

        r.ensure(nframes, 12, "frames")?;
        let mut frames = Vec::with_capacity(nframes);
        for _ in 0..nframes {
            let label = r.string("frame label")?;
            let (value, sample_index) = if v3 { frame_values(&mut r, &label)? } else { (None, None) };
            let max_displacement_m = r.f32("frame max displacement")?;
            let displacements_m = r.vec3s(nv, "frame displacements")?;
            let nfields = r.count("field count", MAX_SURFACE_FIELDS)?;
            let mut fields = Vec::with_capacity(nfields);
            for _ in 0..nfields {
                let name = r.string("field name")?;
                let unit = r.string("field unit")?;
                let loc_byte = r.u8("field location")?;
                let location =
                    FieldLocation::from_u8(loc_byte).ok_or_else(|| format!("surface field '{name}' has invalid location byte {loc_byte}"))?;
                let min_val = r.f32("field min")?;
                let max_val = r.f32("field max")?;
                let nvals = r.u32("field value count")? as usize;
                let expected = location.value_count(nv, nt).ok_or("surface field value count overflow")?;
                if nvals != expected {
                    return Err(format!("surface field '{name}' has {nvals} values, expected {expected} for {location:?}"));
                }
                let values = r.f32s(nvals, "field values")?;
                fields.push(NamedScalarField { name, unit, location, min_val, max_val, values });
            }
            frames.push(SurfaceFrame { label, displacements_m, max_displacement_m, fields, value, sample_index });
        }

        if r.remaining() != 0 {
            return Err(format!("surface field has {} unread trailing bytes", r.remaining()));
        }
        Ok(Self { positions_m, tri_indices, tri_face, face_names, element_edges, frames })
    }
}

/// Reads an `FXSF` v3 frame's flags byte, value and sample index (see
/// [`WireSurfaceField::from_bytes`] for what is refused).
fn frame_values(r: &mut Reader<'_>, label: &str) -> Result<(Option<f64>, Option<u32>), String> {
    let flags = r.u8("frame flags")?;
    if flags & !(FRAME_HAS_VALUE | FRAME_HAS_SAMPLE_INDEX) != 0 {
        return Err(format!("surface frame '{label}' has unknown flags {flags:#04x}"));
    }
    let value = r.f64("frame value")?;
    let index = r.u32("frame sample index")?;
    let value = if flags & FRAME_HAS_VALUE != 0 {
        if !value.is_finite() {
            return Err(format!("surface frame '{label}' has a non-finite value"));
        }
        Some(value)
    } else if value.to_bits() != 0 {
        return Err(format!("surface frame '{label}' stores a value its flags mark absent"));
    } else {
        None
    };
    let index = if flags & FRAME_HAS_SAMPLE_INDEX != 0 {
        Some(index)
    } else if index != 0 {
        return Err(format!("surface frame '{label}' stores a sample index its flags mark absent"));
    } else {
        None
    };
    Ok((value, index))
}

pub const VOLUME_FIELD_MAGIC: [u8; 4] = *b"FXVF";
/// `FXVF` v1: corner-node tetrahedra with nodal displacements and named nodal scalar fields.
pub const VOLUME_FIELD_VERSION: u32 = 1;
pub const MAX_VOLUME_NODES: usize = 500_000;
pub const MAX_VOLUME_TETS: usize = 2_000_000;
/// Most named scalar fields one `FXVF` blob carries.
pub const MAX_VOLUME_FIELDS: usize = MAX_SURFACE_FIELDS;

/// Byte length of the fixed `FXVF` header.
const VOLUME_HEADER_BYTES: usize = 20;

/// One named nodal scalar field of a [`WireVolumeField`] (SI units).
#[derive(Debug, Clone, PartialEq)]
pub struct WireVolumeScalar {
    pub name: String,
    /// One value per node (`values.len() == positions_m.len()`).
    pub values: Vec<f32>,
}

/// Volumetric section-cut field (`volume_field.bin`, Phase 5C): the linear (corner-node)
/// tetrahedra of the volume mesh with nodal results, for cutting planes through the part.
#[derive(Debug, Clone, PartialEq)]
pub struct WireVolumeField {
    /// Undeformed node positions in SI metres.
    pub positions_m: Vec<[f32; 3]>,
    /// Nodal displacements in SI metres (zero for a pure thermal study).
    pub displacements_m: Vec<[f32; 3]>,
    /// Four corner node indices per tetrahedron.
    pub tet_corners: Vec<[u32; 4]>,
    pub fields: Vec<WireVolumeScalar>,
}

fn volume_count_u32(what: &str, n: usize, max: usize) -> Result<u32, String> {
    if n > max {
        return Err(format!("volume field {what} count {n} exceeds limit {max}"));
    }
    u32::try_from(n).map_err(|_| format!("volume field {what} count {n} does not fit in u32"))
}

impl WireVolumeField {
    /// The field called `name`, when present.
    pub fn field(&self, name: &str) -> Option<&WireVolumeScalar> {
        self.fields.iter().find(|f| f.name == name)
    }

    /// Serialize to a deterministic little-endian binary blob (`FXVF` v1).
    pub fn to_bytes(&self) -> Result<Vec<u8>, String> {
        let n = self.positions_m.len();
        let n32 = volume_count_u32("node", n, MAX_VOLUME_NODES)?;
        let nt32 = volume_count_u32("tetrahedron", self.tet_corners.len(), MAX_VOLUME_TETS)?;
        let nf32 = volume_count_u32("field", self.fields.len(), MAX_VOLUME_FIELDS)?;
        if self.displacements_m.len() != n {
            return Err(format!("volume field has {} displacements for {n} nodes", self.displacements_m.len()));
        }
        if self.tet_corners.iter().flatten().any(|&i| i >= n32) {
            return Err("volume field tetrahedron corner index out of bounds".into());
        }
        let mut out = Vec::with_capacity(VOLUME_HEADER_BYTES + n * 24 + self.tet_corners.len() * 16 + self.fields.len() * (n * 4 + 8));
        out.extend_from_slice(&VOLUME_FIELD_MAGIC);
        for v in [VOLUME_FIELD_VERSION, n32, nt32, nf32] {
            put_u32(&mut out, v);
        }
        for p in &self.positions_m {
            p.iter().for_each(|&c| put_f32(&mut out, c));
        }
        for u in &self.displacements_m {
            u.iter().for_each(|&c| put_f32(&mut out, c));
        }
        for t in &self.tet_corners {
            t.iter().for_each(|&i| put_u32(&mut out, i));
        }
        for field in &self.fields {
            if field.values.len() != n {
                return Err(format!("volume field '{}' has {} values for {n} nodes", field.name, field.values.len()));
            }
            let len = volume_count_u32("field name byte", field.name.len(), MAX_SURFACE_STRING_BYTES)?;
            put_u32(&mut out, len);
            out.extend_from_slice(field.name.as_bytes());
            field.values.iter().for_each(|&v| put_f32(&mut out, v));
        }
        Ok(out)
    }

    /// Deserialize and validate a little-endian `FXVF` v1 binary blob (hostile input safe).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < VOLUME_HEADER_BYTES {
            return Err("volume field too short".into());
        }
        let mut r = Reader { bytes, off: 0, kind: "volume field" };
        if r.take(4, "magic")? != VOLUME_FIELD_MAGIC.as_slice() {
            return Err("invalid volume field magic".into());
        }
        let version = r.u32("version")?;
        if version != VOLUME_FIELD_VERSION {
            return Err(format!("unsupported volume field version {version} (expected {VOLUME_FIELD_VERSION})"));
        }
        let n = r.count("node count", MAX_VOLUME_NODES)?;
        let nt = r.count("tetrahedron count", MAX_VOLUME_TETS)?;
        let nf = r.count("field count", MAX_VOLUME_FIELDS)?;

        let positions_m = r.vec3s(n, "positions")?;
        let displacements_m = r.vec3s(n, "displacements")?;
        r.ensure(nt, 16, "tetrahedra")?;
        let mut tet_corners = Vec::with_capacity(nt);
        for _ in 0..nt {
            let t = [r.u32("tetrahedron")?, r.u32("tetrahedron")?, r.u32("tetrahedron")?, r.u32("tetrahedron")?];
            if t.iter().any(|&i| i as usize >= n) {
                return Err("volume field tetrahedron corner index out of bounds".into());
            }
            tet_corners.push(t);
        }
        // Each field costs at least its 4-byte name length prefix.
        r.ensure(nf, 4, "fields")?;
        let mut fields = Vec::with_capacity(nf);
        for _ in 0..nf {
            let name = r.string("field name")?;
            let values = r.f32s(n, "field values")?;
            fields.push(WireVolumeScalar { name, values });
        }
        if r.remaining() != 0 {
            return Err(format!("volume field has {} unread trailing bytes", r.remaining()));
        }
        Ok(Self { positions_m, displacements_m, tet_corners, fields })
    }
}
