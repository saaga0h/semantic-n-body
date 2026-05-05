# Development Guide

<!-- @tier: 1 -->
<!-- @see-also: docs/subsystems/ -->

## Overview

Semantic N-Body is a Julia package (`SemanticNBody`) that runs gravitational N-body diffusion in 128-dimensional semantic space to cluster behavioral anchors into activity chains. The package targets Julia 1.10+ (pinned to 1.12.5 in the production container), uses KernelAbstractions.jl for vendor-neutral GPU compute, and communicates via MQTT using Mosquitto.jl. In production it is packaged as a Singularity SIF image and dispatched as a parameterized Nomad batch job — one dispatch per compute request. This document is the deep developer reference; for a high-level intro see [README.md](../README.md).

## Prerequisites

- Julia 1.10 or later (production container uses 1.12.5)
- `libmosquitto-dev` — required by Mosquitto.jl at compile time (Debian/Ubuntu: `apt install libmosquitto-dev`; not needed to run unit tests that don't exercise MQTT)
- Singularity — only needed to build or run the container image locally
- **Optional for GPU work**: ROCm installed at `ROCM_PATH` (default `/opt/rocm`). The container image installs `libdrm2`, `libdrm-amdgpu1`, and `libnuma1` as the minimal ROCm runtime shims; the full ROCm stack is bind-mounted from the host at runtime. See [AMD ROCm documentation](https://rocm.docs.amd.com/) for installation; do not pin to a specific version without checking `singularity.def` for which library packages are pulled at build time.

## Setup

```bash
# Clone the repo then install Julia dependencies
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

`Pkg.instantiate()` resolves from `Manifest.toml` and precompiles the package. If `Manifest.toml` is absent or stale, `Pkg.update()` will regenerate it within the version constraints in `Project.toml`.

Key version constraints from `Project.toml`:

| Dependency | Constraint |
|---|---|
| `AMDGPU` | `2` |
| `KernelAbstractions` | `0.9.40` |
| `Mosquitto` | `0.10.2` |
| `JSON3` | `1.14.3` |
| `StructTypes` | `1.11.0` |
| `julia` | `1.10` |

## Running Tests

```bash
julia --project=. test/runtests.jl
```

The test suite has 75 tests across four files included by `test/runtests.jl`:

| File | Covers |
|---|---|
| `test/test_physics.jl` | Weight vector construction, column normalization, force computation (inverse-square law, force capping), velocity/position updates, full `diffuse!` loop |
| `test/test_chains.jl` | Pairwise distance computation, adaptive threshold, BFS chain extraction (`extract_chains`), `build_chain_assignments` |
| `test/test_kernels.jl` | `nbody_forces_kernel!` result matches scalar `compute_forces!` on CPU backend; `select_backend` defaults to `CPU()` when GPU is absent |
| `test/test_serialization.jl` | `parse_job` round-trip, `serialize_result` JSON output shape |

GPU tests in `test/test_kernels.jl` use `KernelAbstractions.CPU()` as the backend and do not require AMDGPU hardware — they pass on any machine. There is no explicit `AMDGPU.functional()` skip guard in the kernel tests because the tests target the KernelAbstractions CPU backend directly; hardware AMDGPU paths are exercised at runtime when `USE_GPU=true`.

## Local Integration Test (no MQTT)

```bash
julia --project=. test_local.jl
```

Or with a custom job file:

```bash
julia --project=. test_local.jl path/to/job.json
```

`test_local.jl` bypasses MQTT entirely. It reads `test_data/test_job.json` (100-anchor reference case), runs the full pipeline — `parse_job` → `SimulationState` → `diffuse!` → `compute_pairwise_distances` → `extract_chains` → `build_chain_assignments` — and writes the result to `result_julia_local.json` in the project root. If `test_data/result_cpu_pure.json` exists it also prints a comparison against the Fortran CPU reference (chain count and convergence value). Use this as a smoke test before pushing to confirm end-to-end correctness without a running broker.

## Configuration Reference

All application-level variables are read in `src/config.jl`. Container-level variables are set in the `%environment` block of `singularity.def`. Runtime variables are injected by the Nomad job template.

| Variable | Required | Default | Description | Where set |
|---|---|---|---|---|
| `JOB_ID` | yes | — | Job identifier; worker subscribes to `compute/jobs/{JOB_ID}/*` | Nomad dispatch metadata (`NOMAD_META_job_id`) |
| `MQTT_BROKER` | no | `tcp://localhost:1883` | MQTT broker URL | Vault (`secret/data/nomad/forge`) |
| `MQTT_USER` | no | — | MQTT authentication username | Vault (`secret/data/nomad/forge`) |
| `MQTT_PASSWORD` | no | — | MQTT authentication password | Vault (`secret/data/nomad/forge`) |
| `WORKER_ID` | no | `worker-{uuid4}` (Julia) / `singularity-{hostname}` (container) | Worker identifier published in result messages | Nomad: `nomad-${NOMAD_ALLOC_ID}` |
| `USE_GPU` | no | `false` | Set to `true` or `1` to enable AMDGPU backend | Nomad job env (`"true"`) |
| `WORK_DIR` | no | `/tmp` | Temporary working directory | Container runscript default |
| `SYSIMAGE_PATH` | no | `/app/sysimage.so` | Path to a precompiled PackageCompiler sysimage; if the file does not exist the container falls back to JIT | Nomad job env (optional override) |
| `JULIA_PROJECT` | no | `/app` | Julia project directory inside the container | `singularity.def` `%environment` |
| `JULIA_DEPOT_PATH` | no | `/opt/julia-depot` | Julia package depot inside the container | `singularity.def` `%environment` |
| `ROCM_PATH` | no | `/opt/rocm` | Path to ROCm installation; used by AMDGPU.jl | `singularity.def` `%environment`; Nomad job env |
| `JULIA_NUM_THREADS` | no | `1` (Nomad) | Thread count passed to the Julia runtime | Nomad job env |

> `MQTT_USER` is named `MQTT_USERNAME` in the `singularity.def` help text but `MQTT_USER` in the runscript validation loop, `config.jl`, and the Nomad Vault template. Use `MQTT_USER` everywhere.

## Build Targets

### Local Singularity build (fakeroot)

Requires Singularity installed locally with fakeroot support:

```bash
singularity build --fakeroot worker.sif singularity.def
```

Build scratch is written to the system temp directory by default. To redirect (e.g. to avoid filling a small root partition):

```bash
SINGULARITY_TMPDIR=/path/to/scratch singularity build --fakeroot worker.sif singularity.def
```

The `%post` section installs system packages, runs `Pkg.instantiate()` and `Pkg.precompile()`, then runs `test/runtests.jl` as a build-time validation gate.

### Manual deploy script

`deploy/build.sh` builds the image and publishes it directly to the NFS share used by the GPU node. It requires:

- Singularity on `PATH` and either `sudo` access or fakeroot enabled
- The NFS image share mounted at `<nfs-mount>/images/semantic-n-body/`
- The NFS cache share mounted at `<nfs-mount>/cache/` (used as build scratch)

```bash
bash deploy/build.sh
```

An optional `GIT_COMMIT` environment variable overrides the auto-detected commit hash written to `manifest.json` alongside the image.

### CI/CD (Gitea)

`.gitea/workflows/build.yml` runs on every push to `main`:

1. Checks out the repo on the `packer` self-hosted runner
2. Builds `worker.sif` with `singularity build --fakeroot` (scratch goes to `/var/tmp` to avoid NFS xattr issues)
3. Publishes `worker.sif` and `manifest.json` to `<nfs-mount>/images/semantic-n-body/`
4. Registers the Nomad job via `nomad job run deploy/nomad/semantic-n-body.hcl`

The workflow requires the Gitea repo variable `NOMAD_ADDR` to be set.

### Dockerfile (local Julia dev, no Singularity)

`Dockerfile` provides a Docker-based alternative for local development without Singularity. Notable differences from the production container:

- Pins Julia to `1.11` (the `julia:1.11` base image), whereas `singularity.def` uses `julia:1.12.5` — keep this in mind if testing version-sensitive behavior
- Does not bind-mount ROCm; `USE_GPU=false` is the only viable setting in Docker
- Does not build a sysimage

### Sysimage

`precompile_app.jl` builds a PackageCompiler sysimage that reduces cold startup from ~30s to ~1s. It is **not run during the container build** due to an LLVM crash triggered by AMDGPU's GCN bitcode when using Julia's bundled LLVM. The sysimage must be built on a GPU node with ROCm present and stored externally. See [docs/subsystems/sysimage/README.md](subsystems/sysimage/README.md) and [TODO.md](../TODO.md) for the full workaround procedure.

## GPU Development

GPU compute is enabled at runtime with `USE_GPU=true` (or `USE_GPU=1`). The `select_backend` function in `src/kernels.jl` returns an `AMDGPU.ROCBackend()` when `use_gpu=true`, and falls back silently to `KernelAbstractions.CPU()` if `AMDGPU.functional()` returns `false`. The fallback is silent at the Julia level — the only observable effect is CPU-speed computation.

To develop against GPU code locally:

1. Install ROCm at `ROCM_PATH` (default `/opt/rocm`). The `LD_LIBRARY_PATH` set in `singularity.def` includes `/opt/rocm/lib` and `/opt/rocm/lib64`.
2. Verify GPU is visible:
   ```julia
   julia --project=.
   julia> using AMDGPU; AMDGPU.functional()
   ```
3. Run with GPU enabled:
   ```bash
   USE_GPU=true JOB_ID=test-1 julia --project=. test_local.jl
   ```

For kernel internals and the CPU/GPU dispatch architecture, see [docs/subsystems/gpu-backend/README.md](subsystems/gpu-backend/README.md).

## Profiling and Performance

Baseline CPU performance (12-thread Apple M-series, after JIT warmup, from README):

| Workload | Time |
|---|---|
| 100 anchors | ~29 ms |
| 976 anchors | ~1.2 s |
| Daily workload (~150 anchors) | trivially fast |

To use all available threads:

```bash
julia -t auto --project=. test_local.jl
```

The Nomad job sets `JULIA_NUM_THREADS=1` by default; adjust the Nomad job definition for multi-threaded deployments.

Ad-hoc profiling:

```julia
# Timing
@time diffuse!(state, DEFAULT_WEIGHTS, DEFAULT_PHYSICS)

# Sampling profiler
using Profile
@profile diffuse!(state, DEFAULT_WEIGHTS, DEFAULT_PHYSICS)
Profile.print()
```

No dedicated profiling tooling (e.g. Tracy, PProf) is configured in this project. The standard library `Profile` module and `@time` macro are sufficient for identifying hotspots in the diffusion loop.

## Secrets & Deployment

Three secrets are required at runtime:

| Variable | Description |
|---|---|
| `MQTT_BROKER` | MQTT broker URL |
| `MQTT_USER` | MQTT authentication username |
| `MQTT_PASSWORD` | MQTT authentication password |

In production these are injected by Nomad from Vault path `secret/data/nomad/forge` using the `forge` policy, via a Nomad `template` block that writes them to `secrets/env` and sets `env = true`.

For local development, set them in your shell or use a `.env` loader before starting Julia:

```bash
export MQTT_BROKER=tcp://<broker-url>:1883
export MQTT_USER=...
export MQTT_PASSWORD=...
export JOB_ID=test-1
julia --project=. -e 'using SemanticNBody; SemanticNBody.julia_main()'
```

Do not hardcode secrets in any file tracked by git.

## When Things Look Wrong

| Symptom | Check | Fix |
|---|---|---|
| `"JOB_ID environment variable is required"` at startup | `echo $JOB_ID` | `export JOB_ID=test-1` (any non-empty string works locally) |
| MQTT connect timeout on startup | Is `MQTT_BROKER` reachable from your machine? | Check the `MQTT_BROKER` URL and network path to the broker |
| `AMDGPU is not functional` warning, computation runs at CPU speed | `julia --project=. -e 'using AMDGPU; AMDGPU.functional()'` | Set `USE_GPU=false` to silence the warning and use the CPU path explicitly, or install ROCm |
| LLVM crash (`LLVM ERROR: Broken module found`) during sysimage build | See `TODO.md` — this is a known build-host limitation | Build the sysimage on the GPU node with ROCm bound in; see [docs/subsystems/sysimage/README.md](subsystems/sysimage/README.md) |
| Tests fail with `Mosquitto`-related errors | Is `libmosquitto-dev` installed? | `apt install libmosquitto-dev` (Debian/Ubuntu); `brew install mosquitto` (macOS) |
| Cold start takes ~30s | Is a sysimage present at `SYSIMAGE_PATH`? | Build the sysimage on a GPU node and set `SYSIMAGE_PATH` to its NFS location; see `TODO.md` |
| Singularity build fails with xattr errors on NFS | Build scratch is on NFS | Set `SINGULARITY_TMPDIR` to a local path (e.g. `/var/tmp/singularity-build`) |
| Container exits immediately with `ERROR: $VAR environment variable is required` | Missing required var in runscript validation (`MQTT_BROKER`, `MQTT_USER`, `MQTT_PASSWORD`, `JOB_ID`) | Set all four vars before invoking `singularity run` |
| `Pkg.instantiate()` fails with package resolution errors | `Manifest.toml` out of sync with `Project.toml` | Run `julia --project=. -e 'using Pkg; Pkg.update()'` to regenerate |

## Related Documents

- [README.md](../README.md) — high-level overview, MQTT protocol, performance numbers
- [TODO.md](../TODO.md) — sysimage build workaround detail
- [docs/subsystems/gpu-backend/README.md](subsystems/gpu-backend/README.md) — GPU kernel internals and CPU/GPU dispatch
- [docs/subsystems/sysimage/README.md](subsystems/sysimage/README.md) — sysimage build procedure on GPU node
