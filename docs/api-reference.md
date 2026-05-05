# API Reference

<!-- @tier: 1 -->
<!-- @source: src/SemanticNBody.jl, src/config.jl, src/physics.jl, src/kernels.jl, src/chains.jl, src/serialization.jl, src/mqtt.jl, src/app.jl, src/types.jl -->

## Overview

`SemanticNBody` is a Julia library that runs an n-body gravitational simulation over 128-dimensional semantic embeddings to surface relatedness clusters ("chains"). All exported symbols are callable independently for testing or embedding in larger pipelines. The typical production entry point is `julia_main`, which reads environment variables, connects to MQTT, blocks until a job payload arrives, runs the full simulation, and publishes the result. Every other exported function can be called in isolation without MQTT infrastructure.

---

## Configuration

### `load_config`

```julia
load_config()::Config
```

Reads runtime configuration from environment variables and returns a `Config` value.

**Arguments:** none

**Returns:** `Config`

**Side effects:** Calls `error()` (throws) if `JOB_ID` is not set. Logs the resulting config via `@info`.

**Environment variables read:**

| Variable | Default | Description |
|---|---|---|
| `JOB_ID` | — (required) | Identifies the job this worker processes |
| `MQTT_BROKER` | `tcp://localhost:1883` | Broker URL, `tcp://host:port` format |
| `WORKER_ID` | `worker-<uuid4>` | Self-identifier published with every result |
| `MQTT_USER` | `nothing` | MQTT username; omitted from connection if unset |
| `MQTT_PASSWORD` | `nothing` | MQTT password; omitted from connection if unset |
| `USE_GPU` | `false` | Set to `true` or `1` to attempt AMD GPU backend |

**Source:** `src/config.jl`

---

### `Config`

```julia
struct Config
    broker_url::String
    job_id::String
    worker_id::String
    mqtt_username::Union{String, Nothing}
    mqtt_password::Union{String, Nothing}
    use_gpu::Bool
end
```

Immutable value produced by `load_config`. Passed through `julia_main` → `subscribe_and_process!` → `process_job`. All fields map directly to the environment variables documented in `load_config`.

**Source:** `src/types.jl`

---

## Physics Primitives

### `build_weight_vector`

```julia
build_weight_vector(cfg::DimensionWeightConfig, iteration::Int)::Vector{Float64}
```

Constructs a 128-element weight vector for the current simulation iteration. Dimension bands are assigned fixed weights from `cfg`, except the `learned` band (dims 97–128), which increases by `0.01` per iteration relative to `cfg.learned`.

**Arguments:**

| Name | Type | Meaning |
|---|---|---|
| `cfg` | `DimensionWeightConfig` | Per-band base weights |
| `iteration` | `Int` | Current 1-based iteration index; controls learned-band growth |

**Returns:** `Vector{Float64}` of length `N_DIMS` (128)

**Side effects:** Allocates a new vector on every call. In the inner diffusion loop this is called once per iteration.

**Source:** `src/physics.jl:3`

---

### `normalize_columns!`

```julia
normalize_columns!(positions::Matrix{Float64})
```

Normalizes each column of `positions` to unit L2 norm in-place, projecting all anchor positions onto the 128-dimensional unit hypersphere. Columns whose norm is below `1e-10` are left unchanged to avoid division by zero.

**Arguments:**

| Name | Type | Meaning |
|---|---|---|
| `positions` | `Matrix{Float64}` | `(N_DIMS, n_anchors)` position matrix — **mutated** |

**Returns:** `nothing`

**Side effects:** Mutates `positions` in-place.

**Source:** `src/physics.jl:18`

---

### `compute_forces!`

```julia
compute_forces!(forces::Matrix{Float64}, positions::Matrix{Float64},
                weights::Vector{Float64}, phys::PhysicsConstants)
```

Computes gravitational attraction between all anchor pairs (O(n² × 128)) and accumulates the result into `forces`. Uses `Threads.@threads` for outer-loop parallelism and `@simd` for inner dimension loops. Force magnitudes are capped at `phys.max_force` before weighting.

**Arguments:**

| Name | Type | Meaning |
|---|---|---|
| `forces` | `Matrix{Float64}` | `(N_DIMS, n_anchors)` output buffer — **zeroed then mutated** |
| `positions` | `Matrix{Float64}` | `(N_DIMS, n_anchors)` current anchor positions (read-only) |
| `weights` | `Vector{Float64}` | Per-dimension weights from `build_weight_vector` |
| `phys` | `PhysicsConstants` | Gravitational constant, softening, force cap, etc. |

**Returns:** `nothing`

**Side effects:** Zeroes `forces` with `fill!` before accumulating. Parallelises over anchors using Julia's thread pool.

**Source:** `src/physics.jl:36`

---

### `update_velocities!`

```julia
update_velocities!(velocities::Matrix{Float64}, forces::Matrix{Float64},
                   phys::PhysicsConstants)
```

Applies one leapfrog-style velocity update: `v ← (momentum * v + dt * f) * damping`.

**Arguments:**

| Name | Type | Meaning |
|---|---|---|
| `velocities` | `Matrix{Float64}` | `(N_DIMS, n_anchors)` — **mutated** |
| `forces` | `Matrix{Float64}` | `(N_DIMS, n_anchors)` from `compute_forces!` (read-only) |
| `phys` | `PhysicsConstants` | `momentum`, `dt`, and `damping` fields are used |

**Returns:** `nothing`

**Side effects:** Mutates `velocities` in-place element-wise.

**Source:** `src/physics.jl:66`

---

### `update_positions!`

```julia
update_positions!(positions::Matrix{Float64}, velocities::Matrix{Float64},
                  phys::PhysicsConstants)
```

Advances positions by `dt * velocities` and then calls `normalize_columns!` to project back onto the unit hypersphere.

**Arguments:**

| Name | Type | Meaning |
|---|---|---|
| `positions` | `Matrix{Float64}` | `(N_DIMS, n_anchors)` — **mutated** |
| `velocities` | `Matrix{Float64}` | `(N_DIMS, n_anchors)` (read-only) |
| `phys` | `PhysicsConstants` | `dt` field is used |

**Returns:** `nothing`

**Side effects:** Mutates `positions` in-place. Calls `normalize_columns!` as a final step on every call.

**Source:** `src/physics.jl:74`

---

### `diffuse!`

```julia
diffuse!(state::SimulationState, weight_cfg::DimensionWeightConfig,
         phys::PhysicsConstants)
```

Runs the full n-body simulation on the CPU for exactly `phys.max_iterations` iterations. **There is no early exit**: the loop always completes the full iteration count regardless of the `convergence_threshold` field in `phys` (that field is recorded for diagnostics only). Logs a `@warn` if per-anchor positional change exceeds `1.0` (divergence indicator), and logs progress via `@info` every 50 iterations.

**Arguments:**

| Name | Type | Meaning |
|---|---|---|
| `state` | `SimulationState` | Mutable simulation state — `positions`, `velocities`, and `forces` are all **mutated** |
| `weight_cfg` | `DimensionWeightConfig` | Dimension-band weight configuration |
| `phys` | `PhysicsConstants` | All physical parameters including `max_iterations` |

**Returns:** `(iterations::Int, convergence::Float64)` — the iteration count (always `phys.max_iterations`) and the final maximum per-anchor positional displacement.

**Side effects:** Mutates `state` in-place. Allocates one `old_positions` scratch matrix (`similar(state.positions)`) at the start. Emits `@info` and `@warn` log events during the loop.

**Source:** `src/physics.jl:84`

---

### `PhysicsConstants`

```julia
struct PhysicsConstants
    G::Float64                  # Gravitational constant
    softening::Float64          # Softening length (singularity prevention)
    dt::Float64                 # Integration time step
    damping::Float64            # Per-step energy dissipation factor
    momentum::Float64           # Velocity inertia factor
    max_force::Float64          # Force magnitude cap
    max_iterations::Int         # Fixed simulation length (no early exit)
    convergence_threshold::Float64  # Diagnostic only — does not trigger early exit
end
```

All fields are immutable. Construct directly or use `DEFAULT_PHYSICS`.

**Source:** `src/types.jl:11`

---

### `DimensionWeightConfig`

```julia
struct DimensionWeightConfig
    temporal::Float64   # dims 1:12
    spatial::Float64    # dims 13:28
    weather::Float64    # dims 29:44
    lighting::Float64   # dims 45:60
    activity::Float64   # dims 61:80
    rhythm::Float64     # dims 81:96
    learned::Float64    # dims 97:128 (base; grows +0.01 per iteration)
end
```

Controls per-band gravitational pull. The `learned` band weight is not fixed: `build_weight_vector` adds `(iteration - 1) * 0.01` to `cfg.learned` each iteration.

**Source:** `src/types.jl:34`

---

### `DEFAULT_PHYSICS`

```julia
const DEFAULT_PHYSICS::PhysicsConstants
```

Default physics parameters used by `process_job`:

| Field | Value |
|---|---|
| `G` | `0.000085` |
| `softening` | `0.05` |
| `dt` | `0.05` |
| `damping` | `0.94` |
| `momentum` | `0.88` |
| `max_force` | `1.0` |
| `max_iterations` | `250` |
| `convergence_threshold` | `1.0e-3` (diagnostic only) |

**Source:** `src/types.jl:23`

---

### `DEFAULT_WEIGHTS`

```julia
const DEFAULT_WEIGHTS::DimensionWeightConfig
```

Default dimension-band weights used by `process_job`:

| Band | Dims | Weight |
|---|---|---|
| `temporal` | 1–12 | `1.5` |
| `spatial` | 13–28 | `0.2` |
| `weather` | 29–44 | `0.5` |
| `lighting` | 45–60 | `0.8` |
| `activity` | 61–80 | `6.0` |
| `rhythm` | 81–96 | `1.0` |
| `learned` | 97–128 | `0.3` (base) |

**Source:** `src/types.jl:44`

---

### `N_DIMS`

```julia
const N_DIMS::Int = 128
```

Expected embedding dimensionality. Used as the fixed row count of position, velocity, and force matrices.

**Source:** `src/types.jl:46`

---

## Chain Extraction

### `compute_pairwise_distances`

```julia
compute_pairwise_distances(positions::Matrix{Float64})::Matrix{Float64}
```

Computes the symmetric Euclidean distance matrix for all anchor pairs. The diagonal is zero by construction (not explicitly written); only off-diagonal entries are set.

**Arguments:**

| Name | Type | Meaning |
|---|---|---|
| `positions` | `Matrix{Float64}` | `(N_DIMS, n_anchors)` post-diffusion positions |

**Returns:** `Matrix{Float64}` of shape `(n, n)` where entry `[i, j]` is the Euclidean distance between anchors `i` and `j`.

**Side effects:** Allocates an `n × n` matrix. For large `n` this is O(n²) memory.

**Source:** `src/chains.jl:3`

---

### `compute_threshold`

```julia
compute_threshold(distances::Matrix{Float64})::Float64
```

Derives a connectivity threshold from the pairwise distance distribution using a data-size-adaptive percentile. The percentile decreases as `n` grows (35% for `n < 100`, down to 15% for `n ≥ 2000`), and the raw percentile value is then clamped by safety bounds derived from the observed min/max distance range. This is the primary tuning point for chain granularity.

The logic is intentionally non-trivial — see [CONCEPTS.md §8](../CONCEPTS.md#8-chain-extraction-adaptive-threshold--bfs) and [docs/subsystems/chains/README.md](subsystems/chains/README.md) for a full explanation of the adaptive strategy.

**Arguments:**

| Name | Type | Meaning |
|---|---|---|
| `distances` | `Matrix{Float64}` | Symmetric distance matrix from `compute_pairwise_distances` |

**Returns:** `Float64` — the connectivity threshold to pass to `extract_chains`.

**Side effects:** Allocates a scratch `Vector{Float64}` of length `n*(n-1)/2` and partially sorts it via `partialsort!`. Emits one `@info` log with the computed threshold and distance range.

**Source:** `src/chains.jl:25`

---

### `extract_chains`

```julia
extract_chains(distances::Matrix{Float64}, threshold::Float64)::Vector{Vector{Int}}
```

Partitions anchors into connected components using BFS: two anchors belong to the same chain if their distance is ≤ `threshold`. Returns chains as index vectors (not anchor ID strings).

**Arguments:**

| Name | Type | Meaning |
|---|---|---|
| `distances` | `Matrix{Float64}` | Symmetric distance matrix |
| `threshold` | `Float64` | Connectivity radius from `compute_threshold` |

**Returns:** `Vector{Vector{Int}}` — each inner vector is an ordered list of 1-based column indices forming one chain. Every anchor index appears in exactly one chain.

**Side effects:** Allocates a `BitVector` of length `n` for the visited set and a reusable BFS queue.

**Source:** `src/chains.jl:73`

---

### `build_chain_assignments`

```julia
build_chain_assignments(chains::Vector{Vector{Int}},
                        anchor_ids::Vector{String})::Vector{ChainAssignment}
```

Translates index-based chains from `extract_chains` into named `ChainAssignment` values. Chain IDs are assigned sequentially starting from 1.

**Arguments:**

| Name | Type | Meaning |
|---|---|---|
| `chains` | `Vector{Vector{Int}}` | Output of `extract_chains` |
| `anchor_ids` | `Vector{String}` | Anchor ID strings, positionally aligned to matrix columns |

**Returns:** `Vector{ChainAssignment}` with one entry per chain.

**Side effects:** None beyond allocation of the result.

**Source:** `src/chains.jl:108`

---

## Serialization

### `parse_job`

```julia
parse_job(payload::AbstractVector{UInt8})::JobParams
parse_job(payload::AbstractString)::JobParams
```

Deserializes a JSON job payload into a `JobParams` value. Two methods are provided: one accepting a raw byte vector (as delivered by the MQTT client) and one accepting a string (for testing).

`JobParams` is an internal struct not exported from the module:

```julia
struct JobParams
    job_id::String
    anchors::Vector{Anchor}
end
```

**Arguments:**

| Name | Type | Meaning |
|---|---|---|
| `payload` | `AbstractVector{UInt8}` or `AbstractString` | UTF-8 JSON blob |

**Returns:** `JobParams`

**Side effects:** Allocates the parsed struct tree. Throws a JSON3 parse error if the payload is malformed or missing required fields.

**Source:** `src/serialization.jl:20`

---

### `serialize_result`

```julia
serialize_result(result::JobResult)::Vector{UInt8}
```

Serializes a `JobResult` to a UTF-8 JSON byte vector ready for MQTT publication. Fields `error` and `result` on `JobResult` are omitted from the output when `nothing` (matching `skip_serializing_if` semantics from the Rust reference implementation).

**Arguments:**

| Name | Type | Meaning |
|---|---|---|
| `result` | `JobResult` | Completed job result, successful or error |

**Returns:** `Vector{UInt8}` — JSON-encoded bytes.

**Side effects:** Allocates the output byte vector.

**Source:** `src/serialization.jl:30`

---

## Backend Selection

### `select_backend`

```julia
select_backend(use_gpu::Bool)
```

Returns a KernelAbstractions backend value. When `use_gpu` is `true`, calls `AMDGPU.functional()` to probe the AMD GPU stack at runtime. **If the probe fails for any reason, the function silently falls back to `CPU()` with a `@warn` log — no error is raised.** Callers cannot distinguish a requested-GPU-but-fell-back run from a CPU run except by inspecting the returned value or log output.

**Arguments:**

| Name | Type | Meaning |
|---|---|---|
| `use_gpu` | `Bool` | Whether to attempt the AMD ROC backend |

**Returns:** `AMDGPU.ROCBackend()` if a functional AMD GPU is found, otherwise `CPU()` (from KernelAbstractions).

**Side effects:** Emits `@info` on GPU selection (including device name) or `@warn` on fallback. May invoke AMD GPU driver probes when `use_gpu` is `true`.

**Source:** `src/kernels.jl:3`

---

## Entry Point

### `julia_main`

```julia
julia_main()::Cint
```

Top-level entry point compiled into the system image. Loads configuration from the environment, selects a compute backend, then calls `subscribe_and_process!`, which blocks until a job arrives on the MQTT topic `compute/jobs/<job_id>/params`, runs the simulation, and publishes the result to `compute/jobs/<job_id>/result`.

**Arguments:** none

**Returns:** `Cint` — `0` on clean exit, `1` if an unhandled exception propagates to the top level.

**Side effects:** Reads environment variables (via `load_config`). Opens and holds an MQTT connection for the lifetime of the job. Emits structured `@info` and `@error` log events. Calls `exit` semantics via the `Cint` return for PackageCompiler integration.

**Source:** `src/app.jl:67`

---

### `process_job` *(not exported)*

```julia
process_job(payload::AbstractVector{UInt8}, config::Config, backend, log_fn)::JobResult
```

Orchestrates the full computation pipeline for a single job: parse → build position matrix → `diffuse!` (or `diffuse_gpu!`) → `compute_pairwise_distances` → `compute_threshold` → `extract_chains` → `build_chain_assignments`. Wraps both the parse step and the computation step in independent `try/catch` blocks, returning an error `JobResult` on failure rather than re-throwing.

Not part of the public export. Documented here because it is the primary testable unit when working outside the MQTT layer.

**Arguments:**

| Name | Type | Meaning |
|---|---|---|
| `payload` | `AbstractVector{UInt8}` | Raw JSON bytes for the job |
| `config` | `Config` | Runtime configuration (worker ID, job ID used in result) |
| `backend` | CPU or ROCBackend | Compute backend from `select_backend` |
| `log_fn` | `Function` | `(level::String, message::String) -> Nothing` callback for structured log events published over MQTT |

**Returns:** `JobResult` — always returns a value; errors are captured into the `error` field.

**Side effects:** Allocates the full `(N_DIMS, n)` position, velocity, and force matrices. Calls `diffuse!` (250 iterations by default). Emits `@info` and `@error` log events. Invokes `log_fn` at multiple pipeline stages.

**Source:** `src/app.jl:3`

---

## Types

### `Anchor`

```julia
struct Anchor
    id::String
    timestamp::Int64
    location::String
    embedding::Vector{Float64}
end
```

Input unit. Each anchor represents one semantic observation. The `embedding` field must have length `N_DIMS` (128); this is not validated at construction but will produce incorrect results if mismatched. Deserialized from the job JSON payload by `parse_job`.

**Source:** `src/types.jl:3`

---

### `ChainAssignment`

```julia
struct ChainAssignment
    chain_id::Int
    anchor_ids::Vector{String}
end
```

Maps a sequential chain index (1-based) to the list of anchor IDs belonging to it. Produced by `build_chain_assignments`. Serialized as a nested object inside `DiffusionResult`.

**Source:** `src/types.jl:63`

---

### `DiffusionResult`

```julia
struct DiffusionResult
    anchors::Int
    chains::Int
    iterations::Int
    convergence::Float64
    chain_assignments::Vector{ChainAssignment}
end
```

Summarizes the outcome of one simulation run. `convergence` is the maximum per-anchor positional displacement in the final iteration (not a guarantee of convergence — see note on `diffuse!`). Nested inside `JobResult.result`.

**Source:** `src/types.jl:68`

---

### `JobResult`

```julia
struct JobResult
    job_id::String
    success::Bool
    error::Union{String, Nothing}
    result::Union{DiffusionResult, Nothing}
    worker_id::String
    timestamp::String
end
```

Top-level response envelope published to `compute/jobs/<job_id>/result`. On success, `error` is `nothing` and `result` is a `DiffusionResult`. On failure, `result` is `nothing` and `error` contains a descriptive message. Both `nothing` fields are omitted from the serialized JSON. `timestamp` is an ISO-8601 UTC string.

**Source:** `src/types.jl:76`

---

### `SimulationState`

```julia
mutable struct SimulationState
    positions::Matrix{Float64}    # (N_DIMS, n_anchors)
    velocities::Matrix{Float64}   # (N_DIMS, n_anchors)
    forces::Matrix{Float64}       # (N_DIMS, n_anchors)
end
```

Mutable container holding all per-anchor state updated during simulation. Constructed from a position matrix via the convenience constructor:

```julia
SimulationState(positions::Matrix{Float64})
```

which copies `positions` and initialises `velocities` and `forces` to zero. All three fields are mutated in-place by `diffuse!`.

**Source:** `src/types.jl:50`

---

## Related Documents

- [ARCHITECTURE.md](../ARCHITECTURE.md) — system-level overview
- [docs/subsystems/chains/README.md](subsystems/chains/README.md) — chain extraction algorithm detail and threshold tuning
- [CONCEPTS.md](../CONCEPTS.md) — conceptual background on semantic diffusion and adaptive thresholding
