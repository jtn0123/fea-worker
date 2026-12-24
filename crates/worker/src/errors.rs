//! Worker failures and their structured wire form (`results/error.json`).

use fx_sim_wire::{PROTOCOL_VERSION, WireError, WireErrorCode};

#[derive(Debug, thiserror::Error)]
pub enum WorkerError {
    #[error("protocol mismatch: expected {PROTOCOL_VERSION}, got {0}")]
    ProtocolMismatch(u32),
    #[error("missing or unknown face referenced by {owner}: {face}")]
    UnknownFace { owner: String, face: String },
    #[error("boundary face {face} used by {owner} has zero mesh faces after volume meshing")]
    EmptyBoundaryFace { owner: String, face: String },
    #[error("the supports leave the part free to move: {}", free_motions.join("; "))]
    UnderConstrained { free_motions: Vec<String>, hint: String },
    /// A steady thermal study whose temperature level is not fixed somewhere in a connected part.
    #[error("{message}")]
    ThermallyUnderConstrained { message: String, hint: String },
    #[error("mesh quality check failed: {0}")]
    MeshQuality(String),
    #[error("invalid input: {message}")]
    InvalidInput { owner: Option<String>, message: String, hint: Option<String> },
    #[error("cancelled")]
    Cancelled,
    /// A nonlinear static step that ran out of increments or could not cut back any further.
    #[error("the nonlinear solve did not converge: {message}")]
    NotConverged { message: String },
    #[error("internal error: {0}")]
    Internal(String),
    #[error("mesh error: {0}")]
    Mesh(#[from] fieldcraft_mesh::Error),
    #[error("model error: {0}")]
    Model(#[from] fieldcraft_model::Error),
    #[error("solver error: {0}")]
    Solver(#[from] fieldcraft_solver::Error),
    /// A solver error originating from a heat transfer step (so hints refer to temperatures and
    /// thermal ties rather than mechanical supports or forces).
    #[error("solver error: {0}")]
    ThermalSolver(fieldcraft_solver::Error),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("request.json is not a valid job: {0}")]
    Json(#[from] serde_json::Error),
    /// A job (in this worker's protocol version) with a field or kind this build does not know:
    /// it was written by a newer SolidCraft. Refused, since ignoring the setting would solve a
    /// different study and report success.
    #[error("request.json has a setting this fea-worker does not understand ({0}); it was written by a newer SolidCraft")]
    NewerJob(String),
}

impl WorkerError {
    pub fn invalid(owner: Option<&str>, message: impl Into<String>) -> Self {
        WorkerError::InvalidInput { owner: owner.map(str::to_string), message: message.into(), hint: None }
    }

    /// An invalid input with advice on what to change.
    pub fn invalid_hint(owner: Option<&str>, message: impl Into<String>, hint: impl Into<String>) -> Self {
        WorkerError::InvalidInput { owner: owner.map(str::to_string), message: message.into(), hint: Some(hint.into()) }
    }

    /// A request that does not decode: a field or kind this build does not know is a
    /// [`WorkerError::NewerJob`] (update the worker), anything else plain invalid JSON.
    pub fn from_job_json(err: serde_json::Error) -> Self {
        let text = err.to_string();
        if text.starts_with("unknown field") || text.starts_with("unknown variant") { WorkerError::NewerJob(text) } else { WorkerError::Json(err) }
    }

    /// The structured form written to `results/error.json`.
    pub fn to_wire(&self) -> WireError {
        let (code, owner, hint, free_motions): (WireErrorCode, Option<String>, Option<&str>, Vec<String>) = match self {
            WorkerError::ProtocolMismatch(_) => (
                WireErrorCode::ProtocolMismatch,
                None,
                Some("SolidCraft and fea-worker speak different protocol versions; update fea-worker (or SolidCraft) so their releases match."),
                Vec::new(),
            ),
            WorkerError::UnknownFace { owner, .. } => (
                WireErrorCode::UnknownFace,
                Some(owner.clone()),
                Some("The face no longer exists in the model (a CAD edit may have removed or renamed it); reselect it."),
                Vec::new(),
            ),
            WorkerError::EmptyBoundaryFace { owner, .. } => (
                WireErrorCode::EmptyBoundaryFace,
                Some(owner.clone()),
                Some("The face is too small for the element size; use a smaller element size or reselect the face."),
                Vec::new(),
            ),
            WorkerError::UnderConstrained { free_motions, hint } => {
                return WireError {
                    protocol_version: PROTOCOL_VERSION,
                    code: WireErrorCode::UnderConstrained,
                    message: self.to_string(),
                    owner: Some("constraints".into()),
                    hint: Some(hint.clone()),
                    free_motions: free_motions.clone(),
                };
            }
            WorkerError::ThermallyUnderConstrained { hint, .. } => {
                return WireError {
                    protocol_version: PROTOCOL_VERSION,
                    code: WireErrorCode::UnderConstrained,
                    message: self.to_string(),
                    owner: Some("constraints".into()),
                    hint: Some(hint.clone()),
                    free_motions: Vec::new(),
                };
            }
            WorkerError::MeshQuality(_) => (WireErrorCode::MeshQuality, None, Some(MESH_HINT), Vec::new()),
            WorkerError::InvalidInput { owner, hint, .. } => {
                return WireError {
                    protocol_version: PROTOCOL_VERSION,
                    code: WireErrorCode::InvalidInput,
                    message: self.to_string(),
                    owner: owner.clone(),
                    hint: hint.clone(),
                    free_motions: Vec::new(),
                };
            }
            WorkerError::Cancelled => (WireErrorCode::Cancelled, None, None, Vec::new()),
            // The step ran out of increments, or its increments became too small: a limit.
            WorkerError::NotConverged { .. } => (WireErrorCode::LimitExceeded, Some("analysis".into()), Some(NOT_CONVERGED_HINT), Vec::new()),
            WorkerError::Internal(_) | WorkerError::Io(_) => (WireErrorCode::Internal, None, None, Vec::new()),
            WorkerError::Json(_) => (WireErrorCode::InvalidInput, Some("request.json".into()), None, Vec::new()),
            WorkerError::NewerJob(_) => (WireErrorCode::ProtocolMismatch, Some("request.json".into()), Some(NEWER_JOB_HINT), Vec::new()),
            WorkerError::Mesh(e) => {
                let (code, hint) = mesh_code(e);
                (code, None, hint, Vec::new())
            }
            WorkerError::Model(e) => {
                let (code, hint) = model_code(e);
                (code, None, hint, Vec::new())
            }
            WorkerError::Solver(e) => {
                let (code, owner, hint) = solver_code(e);
                (code, owner, hint, Vec::new())
            }
            WorkerError::ThermalSolver(e) => {
                let (code, owner, hint) = thermal_solver_code(e);
                (code, owner, hint, Vec::new())
            }
        };
        WireError { protocol_version: PROTOCOL_VERSION, code, message: self.to_string(), owner, hint: hint.map(str::to_string), free_motions }
    }
}

const NEWER_JOB_HINT: &str =
    "This fea-worker is older than the SolidCraft that wrote the study: update fea-worker to the matching release (or rebuild it from source).";
const MESH_HINT: &str = "The mesher could not build valid elements; simplify tiny features or slivers, or try a different element size.";
const LIMIT_HINT: &str = "The model is too large for the solver's size limit; use a larger element size or switch to linear elements.";
/// What to try when a drop test would take too long or too much memory.
const DROP_LIMIT_HINT: &str = "Shorten the simulated duration to the impact itself, or use a larger element size.";
const FACTOR_HINT: &str = "The solver needs more memory than allowed. In a thin-walled part the wall thickness sets the mesh, so lower Through-thickness layers first, then a larger element size; linear elements need far less memory but read bending stress low.";
/// What to try when a nonlinear static step does not converge.
pub const NOT_CONVERGED_HINT: &str =
    "Try a smaller initial load step, enable Line Search, increase Max Steps, or check contact and support constraints.";
const SINGULAR_HINT: &str = "Part of the model can move without straining: add supports, or join bodies that are not connected. A tie holds only where its faces overlap within its position tolerance.";

fn mesh_code(e: &fieldcraft_mesh::Error) -> (WireErrorCode, Option<&'static str>) {
    use fieldcraft_mesh::{Error, Kind};
    match e {
        Error::Invalid(_) => (WireErrorCode::InvalidInput, None),
        Error::Limit(_) => (WireErrorCode::LimitExceeded, Some(LIMIT_HINT)),
        Error::Failed(_) | Error::Unsupported(_) | Error::Surface(_) => (WireErrorCode::MeshQuality, Some(MESH_HINT)),
        Error::Measured(kind, _) => match kind {
            Kind::Invalid => (WireErrorCode::InvalidInput, None),
            Kind::Limit => (WireErrorCode::LimitExceeded, Some(LIMIT_HINT)),
            Kind::Failed | Kind::Unsupported | Kind::Surface => (WireErrorCode::MeshQuality, Some(MESH_HINT)),
        },
        Error::Model(m) => model_code(m),
    }
}

fn model_code(e: &fieldcraft_model::Error) -> (WireErrorCode, Option<&'static str>) {
    use fieldcraft_model::Error;
    match e {
        Error::Invalid(_) | Error::NotFound(_) | Error::InUse(_) => (WireErrorCode::InvalidInput, None),
        Error::Limit(_) => (WireErrorCode::LimitExceeded, Some(LIMIT_HINT)),
        Error::Cancelled => (WireErrorCode::Cancelled, None),
    }
}

/// `node 123` (or `reference point …`) from a solver message that names where a pivot failed.
fn node_owner(message: &str) -> Option<String> {
    let start = message.find("node ")?;
    let digits: String = message[start + 5..].chars().take_while(char::is_ascii_digit).collect();
    (!digits.is_empty()).then(|| format!("node {digits}"))
}

/// A tie's secondary face meets a support that moves it by a nonzero amount.
const TIE_PRESCRIBED_HINT: &str = "A support with a nonzero displacement touches the secondary faces of a tie. Apply the motion as a force or remote load instead, or move the support off the tied edge.";

/// A tie's secondary face meets a conflicting prescribed temperature boundary.
pub const THERMAL_TIE_PRESCRIBED_HINT: &str = "A fixed-temperature boundary conflicts with a tied thermal interface. Use matching temperatures across the bonded interface, or move the temperature boundary off the tied edge.";

const THERMAL_SINGULAR_HINT: &str =
    "Part of the model has no fixed temperature level: add a Temperature or Convection boundary condition, or tie disconnected bodies.";

fn solver_code(e: &fieldcraft_solver::Error) -> (WireErrorCode, Option<String>, Option<&'static str>) {
    solver_code_for(e, TIE_PRESCRIBED_HINT, SINGULAR_HINT)
}

fn thermal_solver_code(e: &fieldcraft_solver::Error) -> (WireErrorCode, Option<String>, Option<&'static str>) {
    solver_code_for(e, THERMAL_TIE_PRESCRIBED_HINT, THERMAL_SINGULAR_HINT)
}

fn solver_code_for(
    e: &fieldcraft_solver::Error,
    tie_hint: &'static str,
    singular_hint: &'static str,
) -> (WireErrorCode, Option<String>, Option<&'static str>) {
    use fieldcraft_solver::Error;
    match e {
        Error::Model(m) => {
            let (code, hint) = model_code(m);
            (code, None, hint)
        }
        Error::Invalid(msg) if msg.starts_with("tie `") && msg.contains("contradicts the prescribed values") => {
            (WireErrorCode::InvalidInput, None, Some(tie_hint))
        }
        Error::Invalid(_) | Error::NotSupported(_) => (WireErrorCode::InvalidInput, None, None),
        Error::Element { label, .. } => (
            WireErrorCode::MeshQuality,
            Some(format!("element {label}")),
            Some("An element is inverted or degenerate; use a smaller element size near curved or thin features."),
        ),
        Error::Singular(msg) => (WireErrorCode::SingularMatrix, node_owner(msg), Some(singular_hint)),
        Error::Limit(msg) => {
            let hint = if msg.starts_with("the drop test") {
                DROP_LIMIT_HINT
            } else if msg.contains("factor") {
                FACTOR_HINT
            } else {
                LIMIT_HINT
            };
            (WireErrorCode::LimitExceeded, None, Some(hint))
        }
        Error::NotConverged(_) | Error::Internal(_) => (WireErrorCode::Internal, None, None),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nonlinear_non_convergence_carries_the_hint() {
        let e = WorkerError::NotConverged { message: "step `nonlinear`: increment 7 at load factor 0.62 diverged".into() };
        let wire = e.to_wire();
        assert_eq!(wire.code, WireErrorCode::LimitExceeded);
        assert_eq!(wire.hint.as_deref(), Some(NOT_CONVERGED_HINT));
        assert!(wire.message.contains("did not converge") && wire.message.contains("load factor 0.62"), "{}", wire.message);
    }

    #[test]
    fn singular_pivot_names_its_node() {
        let e = WorkerError::Solver(fieldcraft_solver::Error::Singular("the stiffness is singular at node 42 in X: the model can move".into()));
        let w = e.to_wire();
        assert_eq!(w.code, WireErrorCode::SingularMatrix);
        assert_eq!(w.owner.as_deref(), Some("node 42"));
        assert!(w.hint.is_some());
    }

    #[test]
    fn tie_against_a_prescribed_motion_has_advice() {
        let e = WorkerError::Solver(fieldcraft_solver::Error::Invalid(
            "tie `TIE_0_Bond` contradicts the prescribed values (boundary conditions or couplings hold its nodes in a way it cannot follow)".into(),
        ));
        let w = e.to_wire();
        assert_eq!(w.code, WireErrorCode::InvalidInput);
        assert!(w.hint.unwrap_or_default().contains("secondary faces of a tie"));
    }

    #[test]
    fn thermal_tie_contradiction_uses_thermal_hint_never_mechanical() {
        let e = WorkerError::ThermalSolver(fieldcraft_solver::Error::Invalid(
            "tie `TIE_0_Bond` contradicts the prescribed values (boundary conditions or couplings hold its nodes in a way it cannot follow)".into(),
        ));
        let w = e.to_wire();
        assert_eq!(w.code, WireErrorCode::InvalidInput);
        let hint = w.hint.as_deref().unwrap_or_default();
        assert_eq!(hint, THERMAL_TIE_PRESCRIBED_HINT);
        assert!(hint.contains("fixed-temperature") && hint.contains("tied thermal interface"), "{hint}");
        let lower = hint.to_ascii_lowercase();
        for forbidden in ["displacement", "force", "remote load", "support"] {
            assert!(!lower.contains(forbidden), "thermal hint must not mention `{forbidden}`: {hint}");
        }
    }

    #[test]
    fn thermal_singular_pivot_uses_thermal_hint() {
        let e = WorkerError::ThermalSolver(fieldcraft_solver::Error::Singular(
            "the temperature is undetermined at node 7: no temperature boundary condition".into(),
        ));
        let w = e.to_wire();
        assert_eq!(w.code, WireErrorCode::SingularMatrix);
        assert_eq!(w.owner.as_deref(), Some("node 7"));
        let hint = w.hint.as_deref().unwrap_or_default();
        assert!(hint.contains("Temperature") && hint.contains("Convection"), "{hint}");
        assert!(!hint.to_ascii_lowercase().contains("move without straining"), "{hint}");
    }

    #[test]
    fn factor_limit_suggests_coarser_or_linear_mesh() {
        let e = WorkerError::Solver(fieldcraft_solver::Error::Limit(
            "the factorization needs 10 entries; the limit is 5 entries (raise max_factor_entries)".into(),
        ));
        let w = e.to_wire();
        assert_eq!(w.code, WireErrorCode::LimitExceeded);
        let hint = w.hint.as_deref().unwrap_or_default();
        assert_eq!(hint, FACTOR_HINT);
        assert!(hint.contains("larger element size") && hint.contains("linear elements"), "{hint}");
        assert!(!hint.contains("max_factor_entries"), "{hint}");
    }

    #[test]
    fn hints_use_panel_terms_instead_of_unexposed_api_keys() {
        for hint in [LIMIT_HINT, FACTOR_HINT, NOT_CONVERGED_HINT] {
            for forbidden in ["raise the limit", "max_factor_entries", "initial_increment", "line_search"] {
                assert!(!hint.contains(forbidden), "hint `{hint}` should not mention `{forbidden}`");
            }
        }
        assert!(LIMIT_HINT.contains("larger element size") && LIMIT_HINT.contains("linear elements"));
        assert!(
            NOT_CONVERGED_HINT.contains("smaller initial load step")
                && NOT_CONVERGED_HINT.contains("Line Search")
                && NOT_CONVERGED_HINT.contains("Max Steps")
        );
    }
}
