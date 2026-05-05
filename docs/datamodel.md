# Data Model

<!-- @tier: 1 -->
<!-- @see-also: docs/subsystems/ -->
<!-- @source: src/types.jl, src/serialization.jl, src/config.jl, src/physics.jl -->

## Overview

A job arrives as a JSON payload over MQTT containing a `job_id` and a list of
`Anchor` records, each carrying a 128-dimensional float embedding. The worker
deserializes this into a `JobParams` value (via `parse_job`), extracts initial
positions from the embeddings, and wraps them in a mutable `SimulationState`.
`diffuse!` then runs the N-body simulation for exactly `PhysicsConstants.max_iterations`
steps, updating positions, velocities, and forces in place. Dimension weights are
controlled by `DimensionWeightConfig` and re-computed per iteration. On completion the
worker constructs an immutable `DiffusionResult` (chains, convergence metric, per-chain
anchor assignments), wraps it in a `JobResult`, serializes it with `serialize_result`,
and publishes the JSON bytes back over MQTT. Fields `error` and `result` are omitted
from the output when null.

---

## Input Types

### `Anchor`

```julia
struct Anchor
    id::String
    timestamp::Int64
    location::String
    embedding::Vector{Float64}
end
```

| Field | Type | Meaning | Constraints |
|---|---|---|---|
| `id` | `String` | Stable identifier for this anchor | Unique within a job |
| `timestamp` | `Int64` | Unix epoch seconds of the observation | Non-negative |
| `location` | `String` | Semantic location label (e.g. `"bedroom"`) | Free text; used downstream for chain labeling |
| `embedding` | `Vector{Float64}` | 128-dimensional semantic embedding | Must have exactly `N_DIMS` (128) elements; used as initial position in `SimulationState` |

Example (from `test_data/test_job.json`):

```json
{
  "id": "weekday_morning-day00-00-00",
  "timestamp": 1762142400,
  "location": "bedroom",
  "embedding": [0.264457, 0.0, 0.0, 0.264457, 0.0, 0.264457, "...128 values total..."]
}
```

### `JobParams`

Defined in `src/serialization.jl`. The top-level wrapper parsed from the raw MQTT
payload; not exposed outside the serialization layer.

```julia
struct JobParams
    job_id::String
    anchors::Vector{Anchor}
end
```

| Field | Type | Meaning |
|---|---|---|
| `job_id` | `String` | Echoed verbatim into `JobResult.job_id` |
| `anchors` | `Vector{Anchor}` | Ordered list of all anchors for this simulation run |

---

## Physics Configuration

### `PhysicsConstants`

```julia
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
```

| Field | Default | Meaning | Constraints |
|---|---|---|---|
| `G` | `0.000085` | Gravitational constant; kept weak to prevent mega-clustering | Positive |
| `softening` | `0.05` | Added to pairwise distance squared before force division; prevents singularity at zero separation | Positive |
| `dt` | `0.05` | Integration time step for Euler update | Positive |
| `damping` | `0.94` | Velocity scale factor applied each step; dissipates energy | `(0, 1]` |
| `momentum` | `0.88` | Weight on carry-over velocity from previous step | `(0, 1]` |
| `max_force` | `1.0` | Per-pair force magnitude cap; prevents numerical instability | Positive |
| `max_iterations` | `250` | **Total simulation steps. The loop always runs to completion.** | Positive integer |
| `convergence_threshold` | `1.0e-3` | **Diagnostic only — no early exit.** The `diffuse!` loop unconditionally iterates `max_iterations` times regardless of this value. The measured convergence (max positional change across all anchors in the final step) is recorded in `DiffusionResult.convergence` for observability. | Informational |

The module-level constant `DEFAULT_PHYSICS` holds the values shown above and is used
unless callers pass an explicit `PhysicsConstants`.

> **Important:** `convergence_threshold` has no effect on simulation length. Inspecting
> `src/physics.jl:diffuse!` confirms the `for iter in 1:phys.max_iterations` loop
> contains no conditional break; `convergence_threshold` is never read at runtime.

### `DimensionWeightConfig`

```julia
struct DimensionWeightConfig
    temporal::Float64   # dims 1:12
    spatial::Float64    # dims 13:28
    weather::Float64    # dims 29:44
    lighting::Float64   # dims 45:60
    activity::Float64   # dims 61:80
    rhythm::Float64     # dims 81:96
    learned::Float64    # dims 97:128 (base value, increases 0.01 per iteration)
end
```

| Field | Default | Dim range | Meaning |
|---|---|---|---|
| `temporal` | `1.5` | 1–12 | Weight applied to temporal embedding slots |
| `spatial` | `0.2` | 13–28 | Weight applied to spatial embedding slots |
| `weather` | `0.5` | 29–44 | Weight applied to weather embedding slots |
| `lighting` | `0.8` | 45–60 | Weight applied to lighting embedding slots |
| `activity` | `6.0` | 61–80 | Weight applied to activity embedding slots; highest default weight |
| `rhythm` | `1.0` | 81–96 | Weight applied to rhythmic/periodic embedding slots |
| `learned` | `0.3` | 97–128 | **Base value only.** `build_weight_vector` computes the effective weight as `learned + (iteration - 1) * 0.01`, so by iteration 250 the learned dimensions carry weight `0.3 + 249 * 0.01 = 2.79`. |

`DEFAULT_WEIGHTS` holds the values above. See [CONCEPTS.md §4](../CONCEPTS.md#4-dimension-groups-and-their-weights) for the
semantic meaning of each dimension group.

Each call to `build_weight_vector(cfg, iteration)` produces a fresh `Vector{Float64}` of
length 128; it is not stored on any struct.

### `N_DIMS`

```julia
const N_DIMS = 128
```

The embedding dimension is hardcoded. All position/velocity/force matrices are sized
`(128, n_anchors)`. Changing `N_DIMS` requires recompiling the module.

---

## Simulation State

### `SimulationState`

```julia
mutable struct SimulationState
    positions::Matrix{Float64}    # (N_DIMS, n_anchors)
    velocities::Matrix{Float64}   # (N_DIMS, n_anchors)
    forces::Matrix{Float64}       # (N_DIMS, n_anchors)
end
```

| Field | Shape | Meaning | Initialized from |
|---|---|---|---|
| `positions` | `(128, n_anchors)` | Current position of each anchor on the 128-dimensional unit hypersphere | Copy of anchor embeddings at job start |
| `velocities` | `(128, n_anchors)` | Current velocity of each anchor | Zeros |
| `forces` | `(128, n_anchors)` | Accumulated force on each anchor for the current step | Zeros; overwritten each iteration by `compute_forces!` |

Layout is column-major (Julia default): each column `[:, i]` is the full 128-dim state
vector for anchor `i`.

**Invariant:** After every call to `update_positions!`, `normalize_columns!` rescales
each column to unit Euclidean length. Positions therefore always lie on the surface of
the 128-dimensional unit hypersphere (`src/physics.jl:update_positions!`, line 79).
Columns with norm below `1e-10` are left unchanged.

The convenience constructor `SimulationState(positions)` copies the provided matrix and
zero-initializes velocities and forces:

```julia
function SimulationState(positions::Matrix{Float64})
    n = size(positions, 2)
    SimulationState(copy(positions), zeros(Float64, N_DIMS, n), zeros(Float64, N_DIMS, n))
end
```

`SimulationState` is not serialized; it exists only for the lifetime of a single
`diffuse!` call.

---

## Result Types

### `ChainAssignment`

```julia
struct ChainAssignment
    chain_id::Int
    anchor_ids::Vector{String}
end
```

| Field | Type | Meaning |
|---|---|---|
| `chain_id` | `Int` | 1-based sequential chain identifier within this job's result |
| `anchor_ids` | `Vector{String}` | Ordered list of `Anchor.id` values assigned to this chain |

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

| Field | Type | Meaning |
|---|---|---|
| `anchors` | `Int` | Total number of anchors processed |
| `chains` | `Int` | Number of distinct chains found; equals `length(chain_assignments)` |
| `iterations` | `Int` | Number of simulation iterations completed; always equals `PhysicsConstants.max_iterations` (250 by default) |
| `convergence` | `Float64` | Max positional change (L2 norm) across all anchors in the **final** iteration; purely diagnostic |
| `chain_assignments` | `Vector{ChainAssignment}` | One entry per discovered chain |

Example values from `test_data/result_cpu_pure.json`:

```
anchors: 100, chains: 21, iterations: 250, convergence: 0.000391806...
```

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

| Field | Type | Meaning | Serialization note |
|---|---|---|---|
| `job_id` | `String` | Echo of `JobParams.job_id` | Always present |
| `success` | `Bool` | `true` if simulation completed without error | Always present |
| `error` | `Union{String, Nothing}` | Error message string if `success == false`; otherwise `nothing` | **Omitted from JSON when `nothing`** |
| `result` | `Union{DiffusionResult, Nothing}` | Full simulation result if `success == true`; otherwise `nothing` | **Omitted from JSON when `nothing`** |
| `worker_id` | `String` | Identifier of the worker process that ran the job | Always present |
| `timestamp` | `String` | ISO 8601 UTC timestamp of result serialization | Always present |

Both `error` and `result` use `StructTypes.omitempties` so null fields do not appear in
the published JSON (see `src/serialization.jl`).

---

## Application Config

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

Populated by `load_config()` in `src/config.jl` from environment variables:

| Field | Env var | Default | Required | Meaning |
|---|---|---|---|---|
| `broker_url` | `MQTT_BROKER` | `"tcp://localhost:1883"` | No | MQTT broker connection string |
| `job_id` | `JOB_ID` | — | **Yes** | Job to subscribe to; `load_config` raises an error if absent |
| `worker_id` | `WORKER_ID` | `"worker-<UUID v4>"` | No | Identifies this worker in result payloads |
| `mqtt_username` | `MQTT_USER` | `nothing` | No | MQTT credentials (username); omitted when not set |
| `mqtt_password` | `MQTT_PASSWORD` | `nothing` | No | MQTT credentials (password); omitted when not set |
| `use_gpu` | `USE_GPU` | `false` | No | Enables GPU kernel path when `"true"` or `"1"` (case-insensitive) |

`Config` is not serialized to JSON. It is constructed once at startup and passed through
to the MQTT and simulation layers.

---

## JSON Wire Format

All communication is JSON, serialized/deserialized via JSON3 with `StructTypes`
mappings defined in `src/serialization.jl`.

### Job Input

Schema:

```json
{
  "job_id": "<string>",
  "anchors": [
    {
      "id": "<string>",
      "timestamp": <int64>,
      "location": "<string>",
      "embedding": [<128 float64 values>]
    }
  ]
}
```

Truncated real example from `test_data/test_job.json`:

```json
{
  "job_id": "test-e2e-001",
  "anchors": [
    {
      "id": "weekday_morning-day00-00-00",
      "timestamp": 1762142400,
      "location": "bedroom",
      "embedding": [
        0.264457, 0.0, 0.0, 0.264457, 0.0, 0.264457, 0.0, 0.0, 0.0, 0.0,
        0.066114, 0.0, 0.238011, 0.026446, 0.0, 0.026446, 0.211566, 0.0,
        "...110 more values..."
      ]
    },
    {
      "id": "weekday_morning-day00-00-01",
      "timestamp": 1762142700,
      "location": "bedroom",
      "embedding": ["...128 values..."]
    }
  ]
}
```

### Job Output

Schema:

```json
{
  "job_id": "<string>",
  "success": <bool>,
  "error": "<string>",
  "result": {
    "anchors": <int>,
    "chains": <int>,
    "iterations": <int>,
    "convergence": <float64>,
    "chain_assignments": [
      {
        "chain_id": <int>,
        "anchor_ids": ["<string>", ...]
      }
    ]
  },
  "worker_id": "<string>",
  "timestamp": "<ISO 8601 string>"
}
```

`error` and `result` are absent (not null) when not applicable.

Real example from `test_data/result_cpu_pure.json` (truncated to first two chain
assignments):

```json
{
  "job_id": "cpu-pure-test",
  "success": true,
  "result": {
    "anchors": 100,
    "chains": 21,
    "iterations": 250,
    "convergence": 0.00039180617438321633,
    "chain_assignments": [
      {
        "chain_id": 1,
        "anchor_ids": [
          "weekday_morning-day00-00-00",
          "weekday_morning-day00-00-01",
          "weekday_morning-day01-00-00",
          "weekday_morning-day01-00-01"
        ]
      },
      {
        "chain_id": 2,
        "anchor_ids": [
          "weekday_morning-day00-01-00",
          "weekday_morning-day00-01-01",
          "weekday_morning-day00-01-02",
          "weekday_morning-day01-01-00",
          "weekday_morning-day01-01-01",
          "weekday_morning-day01-01-02"
        ]
      }
    ]
  },
  "worker_id": "worker-e5990fc9-2a39-4d07-a98b-bd55230c3407",
  "timestamp": "2025-11-21T16:14:06.068584+00:00"
}
```

---

## Mutability and Lifetime

| Type | Mutable | Lifetime |
|---|---|---|
| `Anchor` | No | Created during `parse_job`; read-only for simulation lifetime |
| `JobParams` | No | Transient; discarded after positions are extracted |
| `PhysicsConstants` | No | Typically module-level constant (`DEFAULT_PHYSICS`); shared across jobs |
| `DimensionWeightConfig` | No | Typically module-level constant (`DEFAULT_WEIGHTS`); shared across jobs |
| `SimulationState` | **Yes** | Allocated once per job; all three matrices updated in place each iteration |
| `ChainAssignment` | No | Allocated once at end of `diffuse!`; lives through serialization |
| `DiffusionResult` | No | Allocated once at end of `diffuse!`; lives through serialization |
| `JobResult` | No | Allocated once; serialized immediately and then discarded |
| `Config` | No | Allocated at process startup; lives for worker lifetime |

Key invariants to keep in mind when modifying the simulation loop:

- `SimulationState.positions` columns are **always unit-length** after the first
  `normalize_columns!` call at the start of `diffuse!`, and remain so after every
  `update_positions!` call.
- The weight vector returned by `build_weight_vector` is local to each iteration and is
  not stored; the `learned` dimension weight grows monotonically across iterations.
- `convergence_threshold` is a dead field at runtime — do not use it to gate loop exit.

---

## Related Documents

- [api-reference.md](api-reference.md) — functions that operate on these types
  (`diffuse!`, `compute_forces!`, `normalize_columns!`, `build_weight_vector`,
  `parse_job`, `serialize_result`)
- [CONCEPTS.md](../CONCEPTS.md) — semantic meaning of each dimension group (temporal,
  spatial, weather, lighting, activity, rhythm, learned)
