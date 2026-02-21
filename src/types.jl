# ── Input types ──────────────────────────────────────────────────────────────

struct Anchor
    id::String
    timestamp::Int64
    location::String
    embedding::Vector{Float64}
end

# ── Physics configuration ───────────────────────────────────────────────────

struct PhysicsConstants
    G::Float64
    softening::Float64
    dt::Float64
    damping::Float64
    momentum::Float64
    max_force::Float64
    max_iterations::Int
    convergence_threshold::Float64
end

const DEFAULT_PHYSICS = PhysicsConstants(
    0.000085,   # G — weak gravity to prevent mega-clustering
    0.05,       # softening — singularity prevention
    0.05,       # dt — integration time step
    0.94,       # damping — energy dissipation
    0.88,       # momentum — velocity inertia
    1.0,        # max_force — cap to prevent numerical instability
    250,        # max_iterations — fixed simulation length
    1.0e-3,     # convergence_threshold — for diagnostics only (no early exit)
)

struct DimensionWeightConfig
    temporal::Float64   # dims 1:12
    spatial::Float64    # dims 13:28
    weather::Float64    # dims 29:44
    lighting::Float64   # dims 45:60
    activity::Float64   # dims 61:80
    rhythm::Float64     # dims 81:96
    learned::Float64    # dims 97:128 (base value, increases 0.01 per iteration)
end

const DEFAULT_WEIGHTS = DimensionWeightConfig(1.5, 0.2, 0.5, 0.8, 6.0, 1.0, 0.3)

const N_DIMS = 128

# ── Simulation state (mutable — updated in-place during iteration) ──────────

mutable struct SimulationState
    positions::Matrix{Float64}    # (N_DIMS, n_anchors)
    velocities::Matrix{Float64}   # (N_DIMS, n_anchors)
    forces::Matrix{Float64}       # (N_DIMS, n_anchors)
end

function SimulationState(positions::Matrix{Float64})
    n = size(positions, 2)
    SimulationState(copy(positions), zeros(Float64, N_DIMS, n), zeros(Float64, N_DIMS, n))
end

# ── Result types (immutable) ────────────────────────────────────────────────

struct ChainAssignment
    chain_id::Int
    anchor_ids::Vector{String}
end

struct DiffusionResult
    anchors::Int
    chains::Int
    iterations::Int
    convergence::Float64
    chain_assignments::Vector{ChainAssignment}
end

struct JobResult
    job_id::String
    success::Bool
    error::Union{String, Nothing}
    result::Union{DiffusionResult, Nothing}
    worker_id::String
    timestamp::String
end

# ── Application config ──────────────────────────────────────────────────────

struct Config
    broker_url::String
    job_id::String
    worker_id::String
    mqtt_username::Union{String, Nothing}
    mqtt_password::Union{String, Nothing}
    use_gpu::Bool
end
