# Physics Simulation Core

<!-- @tier: 2 -->
<!-- @parent: ARCHITECTURE.md -->
<!-- @source: src/physics.jl, src/types.jl -->

## Overview

This subsystem implements the CPU path of the n-body gravitational diffusion loop
that repositions semantic anchor embeddings in 128-dimensional space. Starting
from raw embedding vectors as initial positions, `diffuse!` runs a fixed 250-step
simulation in which each anchor is attracted to all others by a dimension-weighted
inverse-square force, with velocities damped to dissipate energy and positions
renormalized to the unit hypersphere after every step. The CPU-only path lives
entirely in `src/physics.jl`; the GPU-equivalent kernels and loop are in
`src/kernels.jl` — see `docs/subsystems/gpu-backend/README.md` for that path.

---

## Algorithm

`diffuse!` (`src/physics.jl:84`) runs the following sequence:

1. **Initialize** — `normalize_columns!` projects all anchor positions onto the
   unit hypersphere before the first iteration.

2. **For each of `max_iterations` (default 250) iterations:**

   a. **Build dimension-weight vector** — `build_weight_vector(cfg, iter)` returns
      a 128-element weight vector. Each dimension group has a fixed base weight
      (see [Constants and Defaults](#constants-and-defaults)); the `learned` group
      (dims 97–128) grows by `+0.01` per iteration, so by iteration 250 its weight
      has risen from 0.3 to 2.79. This progressive emphasis is the mechanism by
      which learned embedding dimensions gain influence as the simulation matures.

   b. **Save old positions** — a copy of the current position matrix is taken for
      the convergence diagnostic at the end of the step.

   c. **Compute forces** — `compute_forces!` performs the O(n² × N_DIMS) pairwise
      force computation. For each ordered pair (i, j), it computes the squared
      Euclidean distance across all 128 dimensions, adds `softening²` to avoid
      the singularity, derives a force magnitude capped at `max_force`, then
      accumulates a dimension-weighted directional force onto particle i.
      Outer loop over i is parallelised with `Threads.@threads`; inner j loop uses
      `@simd`.

   d. **Update velocities** — `update_velocities!` applies:
      `v ← (momentum · v + dt · f) · damping`
      applied element-wise across all N_DIMS × n entries simultaneously with
      `@inbounds @simd`.

   e. **Update positions** — `update_positions!` applies `p ← p + dt · v`, then
      immediately calls `normalize_columns!` to project back to the unit
      hypersphere. This renormalization is unconditional and happens every step.

   f. **Convergence diagnostic** — the maximum Euclidean displacement across all
      anchors is computed from the saved old positions. This value is stored as
      `convergence` and returned at the end of the loop, but it does **not**
      trigger early exit under any condition.

   g. **Divergence warning** — if `max_change > 1.0`, `@warn "Divergence detected"
      iteration=iter max_change=max_change` is emitted. The simulation continues
      regardless.

   h. **Progress logging** — `@info "Diffusion progress" iteration=iter
      max_change=max_change` is logged every 50 iterations.

3. **Return** — `(phys.max_iterations, convergence)` where `convergence` is the
   `max_change` value from the final iteration.

The loop always runs the full `max_iterations`. `convergence_threshold` stored in
`PhysicsConstants` is a diagnostic label only — there is no code path that reads
it during the loop. Cost is therefore fixed at O(iter × n² × N_DIMS), independent
of the data.

For the *why* behind dimension weighting and the semantic meaning of each group,
see `CONCEPTS.md`.

---

## Files

| File | Role |
|---|---|
| `src/physics.jl` | All CPU simulation functions: `build_weight_vector`, `normalize_columns!`, `compute_forces!`, `update_velocities!`, `update_positions!`, `diffuse!` |
| `src/types.jl` | `PhysicsConstants`, `DimensionWeightConfig`, `SimulationState`, `DEFAULT_PHYSICS`, `DEFAULT_WEIGHTS`, `N_DIMS` |
| `src/kernels.jl` | GPU equivalents — `nbody_forces_kernel!`, `update_velocities_kernel!`, `update_positions_kernel!`, `diffuse_gpu!`; cross-reference only |
| `test/test_physics.jl` | Unit tests for all public functions in this subsystem |

---

## Public Functions

| Function | Mutates | Cost |
|---|---|---|
| `build_weight_vector(cfg, iter)` | none, allocates a new `Vector{Float64}(undef, 128)` | O(N_DIMS) = O(128) |
| `normalize_columns!(positions)` | `positions` in-place | O(n × N_DIMS) |
| `compute_forces!(forces, positions, weights, phys)` | `forces` in-place (zeroed at entry) | O(n² × N_DIMS), outer loop threaded |
| `update_velocities!(velocities, forces, phys)` | `velocities` in-place | O(n × N_DIMS) |
| `update_positions!(positions, velocities, phys)` | `positions` in-place; calls `normalize_columns!` internally | O(n × N_DIMS) |
| `diffuse!(state, weight_cfg, phys)` | `state.positions`, `state.velocities`, `state.forces` all mutated | O(iter × n² × N_DIMS) |

`diffuse!` takes ownership of all three matrices in `SimulationState`. Callers
must not alias any of them across a concurrent call. See `docs/api-reference.md`
for full signatures.

---

## Constants and Defaults

`N_DIMS = 128` — the embedding dimensionality. Hard-coded at module level in
`src/types.jl:46`. All matrix allocations and weight-vector slices are
hard-wired against this value.

### DEFAULT_PHYSICS (`src/types.jl:23`)

| Field | Value | Notes |
|---|---|---|
| `G` | `0.000085` | Gravitational constant. Very weak by design — prevents runaway clustering while still producing measurable attraction over 250 iterations. |
| `softening` | `0.05` | Added in quadrature to pairwise distance before the inverse-square. Prevents force explosion when two anchors are nearly coincident. |
| `dt` | `0.05` | Integration time step. Scales both the force-to-velocity and velocity-to-position updates. Larger values increase displacement per step and risk divergence. |
| `damping` | `0.94` | Multiplicative energy dissipation applied after every velocity update. Keeps the system from oscillating indefinitely. |
| `momentum` | `0.88` | Fraction of previous velocity carried forward each step (the inertia term in `v ← momentum·v + dt·f`). |
| `max_force` | `1.0` | Per-pair force magnitude cap (`min(G/dist², max_force)`). Guards against numerical instability when softening is insufficient. |
| `max_iterations` | `250` | Fixed simulation length. The loop never exits early. |
| `convergence_threshold` | `1.0e-3` | Diagnostic label only. Not read by any loop logic. |

### DEFAULT_WEIGHTS (`src/types.jl:44`)

`DimensionWeightConfig(1.5, 0.2, 0.5, 0.8, 6.0, 1.0, 0.3)`

| Field | Dims | Base weight | Notes |
|---|---|---|---|
| `temporal` | 1–12 | 1.5 | Moderate attraction across time-correlated anchors. |
| `spatial` | 13–28 | 0.2 | Deliberately weak — location alone should not strongly cluster anchors. |
| `weather` | 29–44 | 0.5 | Mid-strength environmental context. |
| `lighting` | 45–60 | 0.8 | Stronger than weather; lighting conditions are a reliable grouping signal. |
| `activity` | 61–80 | 6.0 | Dominant weight. Activity type is the primary clustering criterion. |
| `rhythm` | 81–96 | 1.0 | Temporal rhythm patterns; moderate influence. |
| `learned` | 97–128 | 0.3 + 0.01×(iter−1) | Grows from 0.3 to 2.79 over 250 iterations. See CONCEPTS.md for the rationale behind the progressive schedule. |

---

## How Do I Add X?

### A new dimension group

1. Add a new `Float64` field to `DimensionWeightConfig` in `src/types.jl`.
2. Update `DEFAULT_WEIGHTS` with a calibrated base value.
3. Assign the new dimension slice in `build_weight_vector` (`src/physics.jl:3`).
   Ensure the slice range is contiguous and does not overlap an existing group.
   The total across all slices must equal `N_DIMS` (128).
4. The GPU path (`diffuse_gpu!` in `src/kernels.jl:78`) calls
   `build_weight_vector(weight_cfg, iter)` directly (line 106) and copies the
   result to the device. No GPU-specific weight function exists, so no separate
   GPU change is needed.
5. Update `CONCEPTS.md` to explain the semantic meaning of the new group and
   justify its initial weight.

### A new physics constant

1. Add a field to `PhysicsConstants` in `src/types.jl` and update
   `DEFAULT_PHYSICS`.
2. Thread the field through whichever functions need it. The `phys` argument is
   already passed to `compute_forces!`, `update_velocities!`, and
   `update_positions!`.
3. Mirror the field in the GPU kernels in `src/kernels.jl` — the kernel
   functions receive individual `Float64` scalar arguments extracted from `phys`
   at the call site in `diffuse_gpu!` (e.g., `phys.G`, `phys.softening`). Add the
   new scalar to each affected kernel signature and to the call site.

### A custom integration scheme

Replace `update_velocities!` and/or `update_positions!` with an alternative
integrator. The only invariant that must be preserved is that
`normalize_columns!(positions)` is called at the end of every position update —
`diffuse!` assumes all positions remain on the unit hypersphere throughout the
loop. If the new integrator manages normalization differently, verify that the
GPU path in `update_positions_kernel!` is updated in parallel.

---

## How Do I Diagnose Problems?

1. **Run the unit tests** — from the project root:
   ```
   julia --project=. test/test_physics.jl
   ```
   This covers force computation (including inverse-square law verification and
   force capping), normalization (including the near-zero guard), weight vector
   construction (including the per-iteration learned growth), velocity and
   position updates, and the full `diffuse!` loop.

2. **Check for divergence warnings** — `@warn "Divergence detected"` is emitted
   at `src/physics.jl:112` whenever any anchor moves more than 1.0 in a single
   step. If this appears consistently in the early iterations and persists,
   `G` is likely too high or `dt` too large relative to the anchor density.
   Reduce `G` or `dt` in `DEFAULT_PHYSICS`.

3. **Track the max_change trajectory** — `@info "Diffusion progress"` logs
   `max_change` every 50 iterations. In a healthy run this value decreases toward
   0 as the system loses kinetic energy via `damping`. If it plateaus or climbs,
   the energy dissipation from `damping` is insufficient; consider increasing it
   toward 1.0 (note: 1.0 = no velocity retained between steps).

4. **Single-threaded performance** — if the CPU path is unexpectedly slow, check
   whether `JULIA_NUM_THREADS` is set. In the Nomad deployment it is currently
   set to `1` because the GPU path is the intended production route. Running
   locally without this variable set will use all available threads.

---

## What Is the Failure Behavior?

**NaN positions** — `normalize_columns!` checks `norm > 1e-10` before dividing
(`src/physics.jl:25`). If the norm is at or below this threshold the column is
skipped — it is left as-is and not normalized. This means a NaN column will
remain NaN rather than produce an error or be silently zeroed. No exception is
raised. NaN values will propagate through subsequent force computations.

**Divergence** — when `max_change > 1.0` a warning is logged but the simulation
continues unconditionally. There is no abort path in the loop. If divergence is
sustained for many iterations the final positions may not be meaningful, but
`diffuse!` will still return `(250, convergence)` normally.

**Fixed cost** — the loop never exits early. A run with 1 anchor and a run with
1000 anchors both execute exactly `max_iterations` iterations. Budget for the
worst-case O(iter × n² × N_DIMS) cost at all times.

---

## Tests

`test/test_physics.jl` covers:

| Test set | What is verified |
|---|---|
| `build_weight_vector` | Output length is 128; each dimension group carries its correct base weight; the learned group (dims 97–128) increments by `0.01` per iteration (verified at iter 1, 10, and 250). |
| `normalize_columns!` | Single-column normalization to unit norm; multi-column normalization (5 columns of random 128-D vectors); near-zero input (`1e-15` norm) does not produce NaN. |
| `compute_forces! inverse-square law` | Two particles at ±1 on dim 1 produce equal-and-opposite forces; force magnitude matches the analytic `G / (dist² + softening²)` value with uniform weights. |
| `compute_forces! force capping` | With `G=1000` and nearly coincident particles, no force component exceeds `max_force`. |
| `update_velocities!` | Starting from zero velocity with unit force, result matches `dt * damping` analytically. |
| `update_positions!` | After updating with a small velocity, all columns remain on the unit hypersphere (norm ≈ 1 to 1e-10). |
| `diffuse! full loop` | 4-anchor simulation completes 250 iterations; `convergence >= 0`; `convergence < 1.0` (no divergence); final positions are normalized. |

---

## Related Documents

- `CONCEPTS.md` — rationale for dimension-weight choices, the semantic embedding
  model, and the physics analogy
- `ARCHITECTURE.md` — system-level data flow and the CPU vs GPU path selection
- `docs/subsystems/gpu-backend/README.md` — GPU kernel internals, convergence
  check stall cadence, ROCm constraints
- `docs/api-reference.md` — full function signatures
