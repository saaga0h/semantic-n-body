module SemanticNBody

using AMDGPU
using Dates
using JSON3
using KernelAbstractions
using Logging
using Mosquitto
using StructTypes
using UUIDs

# Types first (order matters)
include("types.jl")
include("config.jl")

# Core logic
include("physics.jl")
include("kernels.jl")
include("chains.jl")

# I/O
include("serialization.jl")
include("mqtt.jl")

# Entry point
include("app.jl")

export Anchor, Config, PhysicsConstants, DimensionWeightConfig,
       SimulationState, ChainAssignment, DiffusionResult, JobResult,
       DEFAULT_PHYSICS, DEFAULT_WEIGHTS, N_DIMS,
       load_config, build_weight_vector, normalize_columns!,
       compute_forces!, update_velocities!, update_positions!, diffuse!,
       compute_pairwise_distances, compute_threshold, extract_chains,
       build_chain_assignments, parse_job, serialize_result,
       select_backend, julia_main

end
