# GPU Backend

<!-- @tier: 2 -->
<!-- @parent: ARCHITECTURE.md -->
<!-- @source: src/kernels.jl -->

## Overview

The GPU backend implements the N-body diffusion simulation using
KernelAbstractions.jl for vendor-neutral kernel authorship, with AMDGPU.jl as
the AMD-specific backend. All three `@kernel` functions in `src/kernels.jl` are
written once against the KernelAbstractions API and dispatch transparently to
either `AMDGPU.ROCBackend()` or `CPU()` depending on the result of
`select_backend`. If `USE_GPU=true` is set but no functional AMD GPU is
detected at runtime, `select_backend` silently returns the CPU backend and
logs a warning — computation continues at CPU speed with no fatal error. This
graceful degradation is intentional for production robustness but can mask
configuration problems; always verify the backend selection in worker logs.

---

## Stack

| Component | Version | Role |
|---|---|---|
| KernelAbstractions.jl | `0.9.40` (Project.toml constraint) | Vendor-neutral `@kernel` DSL; dispatches to any registered backend |
| AMDGPU.jl | `2` (Project.toml major-version constraint) | AMD GPU backend; provides `AMDGPU.ROCBackend()`, `ROCArray`, and `AMDGPU.functional()` |
| ROCm runtime | Bind-mounted from host at `/opt/rocm` | AMD GPU driver stack; required for `AMDGPU.functional()` to return `true` |

`ROCM_PATH=/opt/rocm` is set in the container's `%environment` block
(`singularity.def`). `LD_LIBRARY_PATH` is extended to include
`/opt/rocm/lib:/opt/rocm/lib64`. The container image itself does not install
ROCm; the host ROCm installation is bind-mounted at container runtime
(`--bind /opt/rocm:/opt/rocm` in the Nomad task config).

The container includes these minimal ROCm userspace shims installed via
`apt-get` at image build time: `libdrm2`, `libdrm-amdgpu1`, `libelf1`,
`libxml2`, `libnuma1`. These satisfy link-time dependencies without bundling
the full ROCm stack.

---

## Files

| File | Role |
|---|---|
| `src/kernels.jl` | All `@kernel` functions, `select_backend`, and `diffuse_gpu!` — the entire GPU execution path |
| `src/physics.jl` | CPU equivalents (`compute_forces!`, `update_velocities!`, `update_positions!`, `diffuse!`) — cross-reference for algorithm parity |
| `test/test_kernels.jl` | Verifies `nbody_forces_kernel!` output matches `compute_forces!` on a CPU backend; tests `select_backend` default |
| `deploy/nomad/semantic-n-body.hcl` | Nomad job spec; node constraints `meta.gpu == "true"` and `meta.rocm == "true"` gate dispatch to GPU-capable nodes |
| `singularity.def` | Container build recipe; `%environment` sets `ROCM_PATH`, `LD_LIBRARY_PATH`; `%post` installs ROCm shim packages |

---

## Kernels

All kernels are defined in `src/kernels.jl` with the `@kernel` macro from
KernelAbstractions.jl. They are instantiated once before the iteration loop in
`diffuse_gpu!` with workgroup size 256:

```julia
kernel_forces! = nbody_forces_kernel!(backend, 256)
kernel_vel!    = update_velocities_kernel!(backend, 256)
kernel_pos!    = update_positions_kernel!(backend, 256)
```

### `nbody_forces_kernel!`

| Field | Value |
|---|---|
| Output (mutated) | `forces` — `(N_DIMS, n)` matrix |
| Inputs | `positions` `(N_DIMS, n)`, `weights` `(N_DIMS,)`, `G::Float64`, `softening::Float64`, `max_force::Float64` |
| Iteration domain | `ndrange=n` — one work item per anchor `i` |
| Description | Computes the dimension-weighted gravitational force on anchor `i` from all other anchors `j ≠ i`; softens by `softening²`; caps magnitude at `max_force` |

Each work item iterates over all `n` anchors serially (the inner loop over `j`
is not parallelised). This is equivalent to one row of the O(n²) matrix
computed by `compute_forces!` in `physics.jl`. The outer parallelism is across
anchors `i`; for small `n` this exposes little parallelism and GPU overhead
dominates.

### `update_velocities_kernel!`

| Field | Value |
|---|---|
| Output (mutated) | `velocities` — flat iteration over `ndims * n` elements |
| Inputs | `forces` `(N_DIMS, n)`, `momentum::Float64`, `dt::Float64`, `damping::Float64` |
| Iteration domain | `ndrange=ndims * n` — one work item per scalar element |
| Description | Applies momentum integration (`v = momentum * v + dt * f`) then energy dissipation (`v *= damping`) element-wise |

The kernel indexes into a 2D matrix using a flat 1-D global index, which is
valid because Julia matrices are column-major and `@index(Global)` maps
directly to linear memory order.

### `update_positions_kernel!`

| Field | Value |
|---|---|
| Output (mutated) | `positions` — `(N_DIMS, n)` matrix |
| Inputs | `velocities` `(N_DIMS, n)`, `dt::Float64` |
| Iteration domain | `ndrange=n` — one work item per anchor `i` |
| Description | Advances anchor `i` by `dt * velocities[:, i]` then normalizes the resulting vector to the unit hypersphere in-place |

The normalization step (`positions[d, i] *= 1/norm`) is performed inline
within this kernel, making it the GPU-side equivalent of the
`normalize_columns!` call that `update_positions!` in `physics.jl` delegates
to separately. If `norm <= 1e-10` the anchor is left at the zero vector (guard
against division by zero).

---

## Backend Selection

`select_backend(use_gpu::Bool)` in `src/kernels.jl` returns either
`AMDGPU.ROCBackend()` or `KernelAbstractions.CPU()`:

```
use_gpu == false  ──────────────────────────────────► CPU()

use_gpu == true ──► AMDGPU.functional() == true  ──► AMDGPU.ROCBackend()
                    (logs @info with device identity)

use_gpu == true ──► AMDGPU.functional() == false ──► CPU()
                    (logs @warn "no functional AMD GPU found, falling back to CPU")
```

`app.jl::julia_main` calls `select_backend(config.use_gpu)` once at startup
and passes the result into `subscribe_and_process!`, which passes it to
`process_job`. `process_job` branches on `backend isa CPU` to call either
`diffuse!` (physics.jl) or `diffuse_gpu!` (kernels.jl).

**Silent fallback.** If `USE_GPU=true` but AMDGPU is not functional, the
worker proceeds on the CPU backend without any fatal error or result-level
indicator. The job result payload does not record which backend was used. The
only signal is the `@warn` log line at startup. In the Nomad deployment
`JULIA_NUM_THREADS = "1"`, so a silent fallback to CPU also means
single-threaded execution — see ARCHITECTURE.md §6 (Known Constraints) for the
performance implications.

**GPU path is taken exclusively for AMD.** There is no CUDA branch. Adding
CUDA support requires adding `CUDA.jl` and extending `select_backend` —
see [How do I add a different GPU vendor?](#a-different-gpu-vendor-cuda)
below.

---

## Memory Model

Device arrays are allocated in `diffuse_gpu!` using a backend-conditional
pattern:

```julia
alloc = (T, dims...) -> backend isa AMDGPU.ROCBackend ?
    AMDGPU.ROCArray{T}(undef, dims...) :
    KernelAbstractions.allocate(backend, T, dims...)
```

For the AMD backend this produces `ROCArray` instances (device memory). For
the CPU backend this produces regular `Array` instances.

The five device arrays allocated per job:

| Array | Shape | Allocation |
|---|---|---|
| `d_positions` | `(N_DIMS, n)` | `alloc(Float64, ndims, n)` |
| `d_velocities` | `(N_DIMS, n)` | `alloc(Float64, ndims, n)`, filled with `0.0` |
| `d_forces` | `(N_DIMS, n)` | `alloc(Float64, ndims, n)` |
| `d_old_positions` | `(N_DIMS, n)` | `alloc(Float64, ndims, n)` |
| `d_weights` | `(N_DIMS,)` | `alloc(Float64, ndims)` |

**Host → device transfer.** `copyto!(d_positions, state.positions)` is called
once before the loop. The weight vector is transferred every iteration via
`copyto!(d_weights, build_weight_vector(weight_cfg, iter))` because learned
dimension weights grow by `0.01` per iteration.

**Device → host transfer (convergence).** After every kernel dispatch,
`KernelAbstractions.synchronize(backend)` is called. The convergence metric
(max positional change) is computed on the host: every 10 iterations (and on
the final iteration), `Array(d_positions)` and `Array(d_old_positions)` are
copied to host memory and the change magnitude is computed in Julia. With
`max_iterations = 250` this produces **25 host stalls** per job. Each stall
requires waiting for the GPU pipeline to drain before the host copy proceeds.
For current anchor volumes this is acceptable, but it will become a bottleneck
if anchor counts grow significantly.

**Final copy.** `copyto!(state.positions, Array(d_positions))` transfers the
final positions back to host for chain extraction. Device arrays (`d_*`) are
not explicitly freed; they are garbage-collected when `diffuse_gpu!` returns.

---

## How do I add X?

### A new GPU kernel

1. Define a `@kernel function mykern!(out, @Const(in), params...) ... end` in
   `src/kernels.jl`.
2. Instantiate with `kernel! = mykern!(backend, 256)` before the iteration
   loop in `diffuse_gpu!`.
3. Call with `kernel!(out, in, params...; ndrange=<domain>)`.
4. If a CPU equivalent exists or should exist, mirror the logic in
   `src/physics.jl` following the pattern of `compute_forces!` /
   `nbody_forces_kernel!`.
5. Add a `@testset` in `test/test_kernels.jl` that runs the new kernel on
   `CPU()` backend and compares output to the CPU reference function.

### A different GPU vendor (CUDA)

KernelAbstractions kernels require no changes — they are backend-agnostic.
Only `select_backend` needs updating:

1. Add `CUDA = "..."` to `[deps]` in `Project.toml` with an appropriate
   `[compat]` bound.
2. In `src/kernels.jl`, add a CUDA branch before the AMDGPU check:
   ```julia
   if use_gpu
       if CUDA.functional()
           return CUDA.CUDABackend()
       elseif AMDGPU.functional()
           return AMDGPU.ROCBackend()
       else
           @warn "USE_GPU=true but no functional GPU found, falling back to CPU"
       end
   end
   ```
3. Update the `alloc` closure in `diffuse_gpu!` to handle `CUDA.CuArray`
   allocation analogously to the `ROCArray` branch.
4. Verify the sysimage constraint (ARCHITECTURE.md §6) applies equally to
   CUDA.jl — PackageCompiler may have the same LLVM intrinsic conflict.

### Tune workgroup size

Kernels are instantiated with workgroup size `256` (`nbody_forces_kernel!`,
`update_velocities_kernel!`, `update_positions_kernel!`). To change this,
modify the integer argument at instantiation time. There is no per-kernel
tuning infrastructure; a single value is used for all three kernels.

On AMD GCN/RDNA architectures, a workgroup size that is a multiple of the
wavefront size (typically 64) is required for full occupancy. Size 256 (4
wavefronts) is a reasonable default. Increase if the kernel has low register
pressure; decrease if the kernel spills registers to scratch memory. Use
`rocprof` to measure occupancy.

---

## How do I diagnose problems?

**1. Check whether AMDGPU sees the GPU.**

```julia
using AMDGPU
AMDGPU.functional()   # must return true for GPU path
AMDGPU.device()       # shows which device would be used
```

If `false`, the GPU path is not available regardless of `USE_GPU`.

**2. Verify `ROCM_PATH` is set and points to a valid ROCm installation.**

```bash
echo $ROCM_PATH
ls $ROCM_PATH/bin/rocminfo   # should exist
```

Inside the Singularity container, `ROCM_PATH=/opt/rocm` is set by `%environment`.
If the host ROCm install was not bind-mounted (`--bind /opt/rocm:/opt/rocm`),
`/opt/rocm` inside the container will be empty.

**3. Read the startup log.**

`select_backend` logs at `@info` level when GPU is selected
(`"AMD GPU backend selected"` with device name) and at `@warn` when falling
back to CPU. If `USE_GPU=true` appears in the Nomad env but worker logs show
CPU execution, AMDGPU is not functional in that allocation.

**4. Check ROCm on the host (outside Julia/Singularity).**

```bash
rocminfo          # lists HSA agents; GPU should appear
rocm-smi          # GPU utilisation, VRAM, temperature
```

If `rocminfo` shows no GPU agents, the driver is not loaded or the GPU is not
present on that node.

**5. Confirm Nomad node metadata.**

The job requires `meta.gpu = "true"` and `meta.rocm = "true"` on the target
node. A missing or incorrect attribute causes Nomad to reject the placement
silently from the job's point of view — the allocation will show as
`pending` indefinitely. Verify with the Nomad node inventory.

---

## What is the failure behavior?

| Scenario | Behavior | Observable signal |
|---|---|---|
| `AMDGPU.functional()` returns `false` at startup | `select_backend` returns `CPU()`; worker proceeds normally | `@warn` log at startup; no GPU device in logs |
| GPU out-of-memory during `diffuse_gpu!` | AMDGPU throws an exception; caught by the `try/catch` in `process_job`; error `JobResult` published; worker exits 0 | `@error "Computation failed"` in worker logs; `JobResult.success == false` in MQTT result |
| Kernel error / GPU crash mid-iteration | AMDGPU exception propagates out of `diffuse_gpu!`; same catch path as OOM above | Same as OOM |
| NaN/Inf in positions (divergence) | No NaN guard in any kernel; `update_positions_kernel!` computes `sqrt(NaN) = NaN` and the normalization guard `norm > 1e-10` fails silently, leaving NaN positions | Result is published with NaN `convergence`; chain extraction runs on NaN positions and typically produces no chains or a single degenerate chain; `@warn "Divergence detected"` is emitted in the CPU path but **not** in the GPU path |
| Sysimage absent at startup | Singularity runscript falls back to JIT compilation; startup time increases by ~30 seconds; computation is unaffected | `WARNING: No sysimage at ...` in container stdout |

**NaN propagation note.** The GPU diffusion loop has no NaN check. The CPU
path (`diffuse!` in `physics.jl`) logs `@warn "Divergence detected"` when
`max_change > 1.0`, but the GPU path does not have an equivalent guard.
Divergence produces a silent quality failure: `JobResult.success == true` but
chain assignments will be empty or nonsensical.

---

## Performance Notes

- **GPU crossover point.** Force computation is O(n²) with a parallelism
  degree of `n` (one work item per anchor). GPU overhead dominates for small
  `n`. GPU speedup is expected to become meaningful around n ≥ ~500 anchors.
  For n < 100, the CPU path (particularly with multiple threads) is likely
  faster.

- **Reference measurement.** The development guide (`docs/development.md`)
  cites ~29 ms for a 100-anchor run on CPU. The GPU break-even point has not
  been benchmarked and is marked <!-- TODO: benchmark GPU vs CPU crossover for
  representative anchor counts -->.

- **Convergence stall cost.** The GPU path calls `Array(d_positions)` and
  `Array(d_old_positions)` every 10 iterations to compute the convergence
  metric on the host. At 250 iterations this is 25 device-to-host copies. Each
  copy stalls `KernelAbstractions.synchronize(backend)` until the device
  pipeline drains. Moving convergence tracking on-device (e.g. an additional
  reduction kernel) would eliminate these stalls at the cost of an additional
  kernel and more complex code.

- **Weight vector transfer.** `build_weight_vector` is called on the CPU every
  iteration and the result transferred to device via `copyto!(d_weights, ...)`.
  The weight vector is `N_DIMS = 128` Float64 values (1 KB per iteration,
  250 KB total) — negligible transfer cost, but it is a CPU-side allocation
  each iteration.

- **Single-threaded CPU fallback.** The Nomad job sets `JULIA_NUM_THREADS = 1`.
  If the GPU path falls back to CPU, `compute_forces!` runs on one thread
  instead of the available core count. This is the dominant latency contributor
  in the CPU path. See ARCHITECTURE.md §6.

- **Workgroup size.** All three kernels use workgroup size 256. This has not
  been tuned against a specific AMD GPU model. <!-- TODO: profile with rocprof
  on the production GPU node to verify occupancy and identify register spill -->

---

## Related Documents

- `ARCHITECTURE.md` — system overview, compute path selection diagram (§4),
  sysimage constraint detail (§6)
- `docs/development.md` — local setup, running tests, building the container
- `docs/subsystems/physics/README.md` — CPU diffusion loop; the algorithm
  these kernels implement
- `CONCEPTS.md` — physics rationale and dimension-weight design (file not yet
  present in repository) <!-- TODO: create CONCEPTS.md -->
- `TODO.md` — sysimage precompilation workaround status
