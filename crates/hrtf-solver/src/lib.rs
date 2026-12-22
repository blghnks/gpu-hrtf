pub mod gmres;
pub mod rhs;
pub mod solver;
pub mod surface_cache;

pub use solver::{
    evaluate_from_surface, run_simulation, FrequencyTelemetry, SimulationOutput, SimulationProblem,
    SolverError, SolverMethod, SolverOptions,
};
pub use surface_cache::{hash_mesh, hash_problem_bcs, SurfaceCache, SurfaceDtype};
