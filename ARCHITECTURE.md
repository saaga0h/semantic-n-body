# Architecture

<!-- @tier: 1 -->
<!-- @see-also: docs/subsystems/ -->

## Table of Contents

1. [System Overview](#1-system-overview)
2. [Component Inventory](#2-component-inventory)
3. [Data Flow](#3-data-flow)
4. [Compute Path Selection](#4-compute-path-selection)
5. [Invariants](#5-invariants)
6. [Known Constraints](#6-known-constraints)
7. [Deployment Topology](#7-deployment-topology)
8. [Related Documents](#8-related-documents)

---

## 1. System Overview

```mermaid
graph TD
    Forge["Forge dispatcher"]
    Nomad["Nomad cluster<br/>(parameterized batch)"]
    Vault["Vault<br/>secret/data/nomad/forge"]
    NFS["NFS artifact server<br/>/nfs/images/semantic-n-body/"]
    Singularity["Singularity worker<br/>(worker.sif)"]
    Broker["MQTT broker"]

    Forge -->|"nomad job dispatch<br/>meta job_id"| Nomad
    Vault -->|"MQTT_BROKER<br/>MQTT_USER<br/>MQTT_PASSWORD"| Nomad
    Nomad -->|"singularity run<br/>--bind /opt/rocm"| Singularity
    NFS -->|"worker.sif + sysimage.so<br/>(direct NFS read)"| Singularity

    Singularity -->|"subscribe<br/>compute/jobs/JOB_ID/params"| Broker
    Broker -->|"retained params message"| Singularity
    Singularity -->|"publish<br/>compute/jobs/JOB_ID/result<br/>compute/jobs/JOB_ID/status<br/>compute/jobs/JOB_ID/logs"| Broker
```

The worker is a one-shot process: it subscribes to a single retained MQTT message,
runs exactly one job, publishes the result, and exits.

---

## 2. Component Inventory

| File | Module / Struct | Responsibility |
|---|---|---|
| `src/SemanticNBody.jl` | `SemanticNBody` | Root module; controls include order and exports |
| `src/types.jl` | `Anchor`, `SimulationState`, `PhysicsConstants`, `DimensionWeightConfig`, `ChainAssignment`, `DiffusionResult`, `JobResult`, `Config` | All shared data types and compile-time constants (`N_DIMS`, `DEFAULT_PHYSICS`, `DEFAULT_WEIGHTS`) |
| `src/config.jl` | `load_config`, `log_config` | Reads env vars; errors fatally if `JOB_ID` is absent; returns `Config` |
| `src/physics.jl` | `build_weight_vector`, `normalize_columns!`, `compute_forces!`, `update_velocities!`, `update_positions!`, `diffuse!` | CPU diffusion loop: dimension-weighted O(n²) force computation, symplectic-ish integration, unit-hypersphere normalization |
| `src/kernels.jl` | `select_backend`, `nbody_forces_kernel!`, `update_velocities_kernel!`, `update_positions_kernel!`, `diffuse_gpu!` | Backend selection (CPU vs `AMDGPU.ROCBackend`) and KernelAbstractions GPU kernels; GPU diffusion loop with periodic host-side convergence checks |
| `src/chains.jl` | `compute_pairwise_distances`, `compute_threshold`, `extract_chains`, `build_chain_assignments` | Post-diffusion analysis: pairwise Euclidean distances, adaptive percentile thresholding, BFS connected-component extraction |
| `src/serialization.jl` | `parse_job`, `serialize_result`, `JobParams` | JSON3 struct mappings; deserializes inbound MQTT payload to `JobParams`; serializes `JobResult` to JSON bytes |
| `src/mqtt.jl` | `subscribe_and_process!`, `publish_status!`, `publish_log!` | Mosquitto client lifecycle: connect, subscribe, blocking message receive, status/log publishing |
| `src/app.jl` | `process_job`, `julia_main` | Top-level orchestration: parse → diffuse → chain-extract → publish; `julia_main` is the binary entry point |
| `deploy/nomad/semantic-n-body.hcl` | — | Nomad parameterized batch job definition; raw_exec driver, Vault template, GPU node constraints |
| `singularity.def` | — | Singularity container build recipe; installs system libs, instantiates Julia deps, runs tests, defines runscript with sysimage fallback logic |

---

## 3. Data Flow

### 3.1 Job Lifecycle

```mermaid
sequenceDiagram
    participant Forge
    participant Nomad
    participant Vault
    participant Worker as Singularity worker
    participant Broker as MQTT broker

    Forge->>Nomad: job dispatch with meta job_id
    Nomad->>Vault: fetch secret/data/nomad/forge
    Vault-->>Nomad: MQTT_BROKER, MQTT_USER, MQTT_PASSWORD
    Nomad->>Worker: singularity run worker.sif<br/>JOB_ID, WORKER_ID, USE_GPU injected as env

    Worker->>Broker: connect + subscribe<br/>compute/jobs/JOB_ID/params (QoS 1)
    Broker-->>Worker: retained JobParams message<br/>job_id, anchors with id, timestamp, location, embedding

    Worker->>Broker: publish status=processing<br/>compute/jobs/JOB_ID/status (QoS 0)

    Note over Worker: Build position matrix (N_DIMS × n_anchors)<br/>diffuse! or diffuse_gpu! — 250 iterations<br/>normalize to unit hypersphere each iteration

    Worker->>Broker: publish logs (QoS 0)<br/>compute/jobs/JOB_ID/logs

    Note over Worker: compute_pairwise_distances<br/>compute_threshold (adaptive percentile)<br/>extract_chains (BFS)<br/>build_chain_assignments

    Worker->>Broker: publish JobResult JSON<br/>compute/jobs/JOB_ID/result (QoS 1)
    Worker->>Broker: publish status=completed or error<br/>compute/jobs/JOB_ID/status (QoS 0)

    Worker->>Broker: disconnect
    Note over Worker: process exits (return 0)
```

### 3.2 Internal Compute Pipeline

```mermaid
sequenceDiagram
    participant App as app.jl: process_job
    participant Phys as physics.jl / kernels.jl
    participant Chains as chains.jl
    participant Ser as serialization.jl

    App->>Ser: parse_job(payload) → JobParams
    App->>Phys: SimulationState(positions)
    loop 250 iterations
        Phys->>Phys: build_weight_vector (learned dims grow +0.01/iter)
        Phys->>Phys: compute_forces! (O(n²))
        Phys->>Phys: update_velocities!
        Phys->>Phys: update_positions! → normalize_columns!
    end
    App->>Chains: compute_pairwise_distances(state.positions)
    App->>Chains: compute_threshold(distances)
    App->>Chains: extract_chains(distances, threshold) → BFS components
    App->>Chains: build_chain_assignments → []ChainAssignment
    App->>Ser: serialize_result(JobResult) → []UInt8
```

---

## 4. Compute Path Selection

`select_backend` in `src/kernels.jl` determines the compute path at startup:

```
USE_GPU=false  ──────────────────────────────────────► CPU()
                                                        (physics.jl: multithreaded,
                                                         JULIA_NUM_THREADS threads)

USE_GPU=true ──► AMDGPU.functional() == true ────────► AMDGPU.ROCBackend()
                                                        (kernels.jl: KernelAbstractions
                                                         GPU kernels, work-group 256)

USE_GPU=true ──► AMDGPU.functional() == false ───────► CPU()  ← silent fallback
                 (logs: WARN "no functional AMD GPU found, falling back to CPU")
```

The fallback is silent from the job result's perspective — the caller cannot
distinguish a CPU-only run from a GPU run via the result payload alone; the
distinction is only visible in worker logs.

**GPU convergence check cadence**: the GPU path (`diffuse_gpu!`) copies arrays
back to host every 10 iterations (and on the final iteration) to compute the
convergence metric. Each such copy stalls the GPU pipeline. With 250 iterations
this means 25 host stalls. This is acceptable for the current anchor volumes but
should be considered if workload sizes increase significantly. See
`docs/subsystems/gpu-backend/README.md` for further detail.

---

## 5. Invariants

| # | Invariant | Source |
|---|---|---|
| 1 | Positions are normalized to the unit hypersphere after every position update | `update_positions!` calls `normalize_columns!` unconditionally; `update_positions_kernel!` performs the same normalization inline on GPU |
| 2 | `JOB_ID` env var is required at startup; absence is fatal | `load_config` in `config.jl`: `error("JOB_ID environment variable is required")` — no default, no fallback |
| 3 | Worker exits after exactly one job | `julia_main` calls `subscribe_and_process!` once and returns; Nomad `restart.attempts = 0` prevents re-runs |
| 4 | The simulation always runs exactly 250 iterations — no early exit on convergence | `diffuse!` and `diffuse_gpu!` both loop `for iter in 1:phys.max_iterations`; `convergence_threshold` is only used for diagnostic logging (comment in `types.jl`: "for diagnostics only (no early exit)") |
| 5 | Embedding dimension is 128 | `N_DIMS = 128` is a module-level constant in `types.jl`; all matrix allocations and weight-vector slices are hard-coded against it |
| 6 | Nomad restart and reschedule are both disabled | `restart.attempts = 0`, `reschedule.attempts = 0` in `semantic-n-body.hcl`; a failed dispatch is terminal — Forge is expected to handle retry logic |

---

## 6. Known Constraints

**Sysimage cannot be precompiled inside the build container.**
PackageCompiler uses Julia's bundled LLVM. Loading `SemanticNBody` transitively
loads `AMDGPU.jl`, which injects AMD GCN bitcode into that LLVM pipeline.
Julia's generic LLVM cannot process GCN intrinsics and aborts with
`LLVM ERROR: Broken module found`. The workaround is to build the sysimage
on the GPU node (where ROCm's LLVM is present) and store the result on NFS for
the container to pick up at runtime via `SYSIMAGE_PATH`. See `TODO.md` for the
exact procedure and planned automation. Without a sysimage, cold-start JIT
compilation adds approximately 30 seconds to each dispatch.

**O(n²) force computation.**
`compute_forces!` iterates all pairs; there is no Barnes-Hut tree or other
spatial acceleration. At 976 anchors (the reference dataset) this runs in
approximately 1.2 seconds on a 12-thread CPU invocation
(`JULIA_NUM_THREADS=12`). The GPU kernel parallelises across anchors (work-group
size 256) and scales better, but the algorithm complexity is unchanged.

**GPU path requires specific Nomad node metadata.**
The job constraints in `semantic-n-body.hcl` gate dispatch to nodes where
`${meta.gpu} == "true"` and `${meta.rocm} == "true"`. A node missing either
attribute will not receive dispatches regardless of physical GPU presence.

**`JULIA_NUM_THREADS` is set to `1` in the Nomad job.**
The current deployment sets `JULIA_NUM_THREADS = "1"` because `USE_GPU = "true"`
is the intended production path. If the GPU path falls back to CPU silently (see
Section 4), the CPU diffusion loop will run single-threaded. This is a latent
performance trap if GPU availability degrades.

**Dimension weights are globally fixed.**
`DEFAULT_WEIGHTS` and `DEFAULT_PHYSICS` are module-level constants. There is no
mechanism to override them per-job via the MQTT params payload; changing weights
requires a container rebuild. See `CONCEPTS.md` for the rationale behind the
weight assignments.

---

## 7. Deployment Topology

| Artifact | Location | Access |
|---|---|---|
| Container image | `/nfs/images/semantic-n-body/worker.sif` | NFS mount on GPU node; Singularity reads directly — no HTTP download |
| Sysimage (optional) | `/nfs/images/semantic-n-body/sysimage.so` | Set `SYSIMAGE_PATH` in Nomad env to activate; runscript falls back gracefully if absent |
| Nomad job spec | `deploy/nomad/semantic-n-body.hcl` | Registered to the Nomad cluster; deployed via Gitea workflow |
| MQTT credentials | `secret/data/nomad/forge` (Vault) | Injected by Nomad Vault template as `secrets/env`; never written to disk beyond the alloc sandbox |

The Nomad task uses the `raw_exec` driver. Singularity is invoked directly as
`/usr/local/bin/singularity run --bind /opt/rocm:/opt/rocm <image>`. The ROCm
bind-mount makes the host's AMD GPU runtime available inside the container
without requiring ROCm to be installed in the image itself.

MQTT secrets (`MQTT_BROKER`, `MQTT_USER`, `MQTT_PASSWORD`) are rendered from
Vault path `secret/data/nomad/forge` using the `forge` Vault policy. The Nomad
template destination is `secrets/env` with `env = true`, meaning they are
exported directly into the task environment and are never written to a readable
file path outside the allocation.

See `docs/subsystems/deployment/README.md` for operational detail on image
publishing, sysimage rebuild, and Nomad job lifecycle management.

---

## 8. Related Documents

- `CONCEPTS.md` — physics rationale, dimension-weight design, and the semantic
  embedding model this simulation operates on
- `docs/development.md` — local setup, running tests, building the Singularity
  image
- `docs/subsystems/gpu-backend/README.md` — GPU kernel internals, ROCm version
  constraints, convergence check stall analysis
- `docs/subsystems/deployment/README.md` — Nomad job ops, image publishing
  pipeline, sysimage build automation
- `TODO.md` — sysimage precompilation workaround (current state and planned
  solution)
