# Chain Extraction

<!-- @tier: 2 -->
<!-- @parent: ARCHITECTURE.md -->
<!-- @source: src/chains.jl -->

## Overview

After the n-body diffusion simulation settles anchor positions into clusters in 128-dimensional space, the chain extraction subsystem converts those positions into named activity chains. It does this in three steps: computing an `n × n` pairwise Euclidean distance matrix, selecting an adaptive distance threshold calibrated to the size of the dataset, and running BFS connected-components over the distance graph to identify each cluster. The result is a `Vector{ChainAssignment}` mapping integer chain IDs to the string anchor IDs they contain, which is the form consumed by the serialization layer.

## Pipeline

| Step | Function | Input | Output |
|------|----------|-------|--------|
| 1 | `compute_pairwise_distances(positions)` | `Matrix{Float64}` of shape `(N_DIMS, n)` | `n × n` symmetric distance matrix |
| 2 | `compute_threshold(distances)` | `n × n` distance matrix | `Float64` scalar threshold |
| 3 | `extract_chains(distances, threshold)` | `n × n` matrix + threshold | `Vector{Vector{Int}}` — anchor indices per chain |
| 4 | `build_chain_assignments(chains, anchor_ids)` | index chains + `Vector{String}` IDs | `Vector{ChainAssignment}` for serialization |

**Step 1 — `compute_pairwise_distances`**: iterates the upper triangle of the `n × n` index grid (cost: O(n² × N_DIMS)), computes Euclidean distance for each pair, and mirrors each result symmetrically. The diagonal is implicitly zero (matrix is initialized with `zeros`). Inner loops are annotated `@inbounds` and `@simd` for LLVM vectorization across the 128 dimensions.

**Step 2 — `compute_threshold`**: selects a threshold from the upper-triangle distance distribution using an adaptive percentile. See [Adaptive Threshold](#adaptive-threshold) for the full heuristic.

**Step 3 — `extract_chains`**: standard BFS connected-components. Each component is one chain. See [BFS Extraction](#bfs-extraction).

**Step 4 — `build_chain_assignments`**: a thin mapping layer. Iterates `chains` with `enumerate`; for each `(idx, chain)` pair, constructs a `ChainAssignment(idx, [anchor_ids[i] for i in chain])`. The chain numbering is 1-based and matches insertion order from `extract_chains`.

## Adaptive Threshold

This is the most non-obvious part of the subsystem. A fixed percentile threshold would either over-merge small datasets (few points, large inter-cluster gaps relative to distribution width) or over-split large datasets (many points, distribution shifts toward smaller values). The heuristic compensates by tightening the percentile as `n` grows:

| Dataset size (`n`) | Percentile used |
|--------------------|----------------|
| n < 100            | 35%            |
| n < 500            | 25%            |
| n < 2000           | 20%            |
| n ≥ 2000           | 15%            |

The threshold value is `partialsort!(dists, idx)[idx]` where `idx = floor(Int, count * percentile)` and `count` is the number of upper-triangle pairs. `partialsort!` is used instead of a full sort for efficiency — only position `idx` is guaranteed correct.

**Safety bounds** (applied after percentile selection, calibrated for 128D — the code comment reads "matching Fortran", referencing the original implementation):

- If `threshold < min_dist × 1.2`: the raw percentile landed below or near the minimum observed distance, which would isolate nearly every anchor into its own chain. Corrected to `min_dist × 1.5`.
- If `threshold > max_dist × 0.4`: the raw percentile exceeded 40% of the maximum distance, which would pull most anchors into a single chain. Corrected to `max_dist × 0.3`.

Both corrections are silent at the call site — the only record is the `@info` log line emitted just before the function returns:

```
@info "Chain extraction" threshold=threshold min_dist=min_dist max_dist=max_dist
```

Whether a safety bound fired can be inferred by comparing the logged `threshold` against `min_dist × 1.5` or `max_dist × 0.3`.

## BFS Extraction

`extract_chains(distances, threshold)` implements standard BFS connected-components on the implicit graph where nodes are anchor indices and an edge exists between `i` and `j` iff `distances[i, j] <= threshold`.

- Anchors are visited in insertion order (1 to n). The first unvisited anchor starts a new chain.
- BFS proceeds using `popfirst!` on a reused `queue` vector — FIFO order, so members within a chain are in BFS breadth order, not index order.
- Connectivity is transitive: if anchor 1 is within threshold of anchor 2, and anchor 2 is within threshold of anchor 3, all three land in the same chain regardless of the distance between 1 and 3. The transitive connectivity test in `test_chains.jl` verifies this explicitly.
- Cost: O(n²) — every BFS step scans all `n` neighbors to find candidates.
- Return type: `Vector{Vector{Int}}` of anchor indices (1-based). Chain order matches the order in which the seeding anchor was first encountered (i.e., the anchor with the lowest index in each cluster seeds its chain).

`build_chain_assignments` converts the integer index chains to named `ChainAssignment` structs. The `ChainAssignment` type (defined in `src/types.jl`) carries two fields: `chain_id::Int` and `anchor_ids::Vector{String}`.

## How do I add X?

**A different clustering algorithm (DBSCAN, hierarchical)**: replace `extract_chains`. The required signature is:

```julia
extract_chains(distances::Matrix{Float64}, threshold::Float64)::Vector{Vector{Int}}
```

The input is always the full symmetric distance matrix produced by `compute_pairwise_distances`. The output must be a `Vector{Vector{Int}}` where each inner vector contains 1-based anchor indices. `build_chain_assignments` downstream depends only on this contract.

**A different threshold heuristic**: replace `compute_threshold`. The required signature is:

```julia
compute_threshold(distances::Matrix{Float64})::Float64
```

Test the replacement against the fixture in `test/test_chains.jl` and against realistic input from `test_data/test_job.json` to verify that chain count is in a reasonable range for known inputs. The safety bounds in the existing implementation exist precisely because a naive percentile frequently violates them on real data — any replacement should consider equivalent guards.

**New percentile bins**: edit the `if/elseif` ladder in `compute_threshold` starting at line 45 of `src/chains.jl`. Add a corresponding test case to `test/test_chains.jl` covering the new size boundary to confirm the bin is reachable and produces an in-bounds threshold.

## How do I diagnose problems?

1. **Check the `@info` log line first.** `compute_threshold` always logs `threshold`, `min_dist`, and `max_dist` before returning. This is the primary diagnostic signal — it is emitted even when a safety bound fires.

2. **Chain count is 1 (everything merged)**: the threshold is too loose. Check whether `threshold ≈ max_dist × 0.3` — if so, the upper safety bound fired, meaning the raw percentile exceeded `max_dist × 0.4`. The dataset may be highly uniform (small spread of distances), or `n` is large and the percentile bin is appropriate but the distribution is atypical.

3. **Chain count equals `n` (every anchor isolated)**: the threshold is too tight. Check whether `threshold ≈ min_dist × 1.5` — if so, the lower safety bound fired, meaning the raw percentile fell below `min_dist × 1.2`. Possible causes: very sparse data or anchors whose embeddings are far apart in all 128 dimensions.

4. **Run the test suite** to confirm the code itself is correct before investigating data:

   ```
   julia --project=. test/test_chains.jl
   ```

## What is the failure behavior?

**All anchors merge into one chain**: threshold is too loose. The upper safety bound (`max_dist × 0.4` → `max_dist × 0.3`) may have fired. Inspect the `@info` log line.

**Every anchor is its own chain**: threshold is too tight. The lower safety bound (`min_dist × 1.2` → `min_dist × 1.5`) may have fired. Inspect the `@info` log line.

**NaN positions from divergent diffusion**: if the physics simulation diverges, some anchor positions become `NaN`. `compute_pairwise_distances` propagates NaN through the Euclidean distance computation; the resulting distance matrix contains NaN values. In `extract_chains`, the comparison `distances[j, k] <= threshold` evaluates to `false` for any NaN distance, so no neighbor is ever added to a BFS queue. The result is that every anchor becomes its own singleton chain. This is a **silent failure** — no exception is raised, no warning is emitted. The worker reports a `DiffusionResult` with `chains == n_anchors` and a non-zero `convergence` value, indistinguishable at the result level from a legitimately sparse dataset.

**Empty input (zero anchors)**: `compute_pairwise_distances` receives a matrix with zero columns and returns a `0 × 0` matrix. `compute_threshold` computes `count = 0`, produces an empty `dists` vector, and the `partialsort!` call on an empty vector returns an empty vector; `idx = max(1, 0)` resolves to 1, which is out-of-bounds — this path will throw a `BoundsError`. `extract_chains` on a `0 × 0` matrix returns an empty `Vector{Vector{Int}}` without error. The crash occurs in `compute_threshold`, not `extract_chains`.

<!-- TODO: verify empty-input behavior of compute_threshold under zero-anchor conditions — the bounds analysis above is based on code reading, not a live test -->

## Tests

`test/test_chains.jl` covers:

| Test set | What it verifies |
|----------|-----------------|
| `compute_pairwise_distances` | Output is `(3, 3)` for a 3-point 4D input; diagonal is 0; matrix is symmetric; off-diagonal distances are positive |
| `extract_chains - all connected` | 5 points with all pairwise distances 0.01, threshold 0.1 → 1 chain containing all 5 anchors |
| `extract_chains - all disconnected` | 5 points with all pairwise distances 10.0, threshold 0.1 → 5 singleton chains |
| `extract_chains - known clusters` | 6 points in 3 pre-arranged pairs (intra-pair distance 0.05, inter-pair distance 10.0) → 3 chains of 2 |
| `extract_chains - transitive connectivity` | Chain 1-2-3 where d(1,2)=0.05 and d(2,3)=0.05 but d(1,3)=10.0 → 1 chain containing all three (BFS transitivity) |
| `compute_threshold` | 10-point matrix with known distance distribution → threshold is positive and strictly less than the maximum distance |
| `build_chain_assignments` | Two chains `[[1,3],[2,4,5]]` with IDs `["a","b","c","d","e"]` → `ChainAssignment` structs with correct `chain_id` and `anchor_ids` fields |

## Related Documents

- [docs/subsystems/physics/README.md](../physics/README.md) — produces the `SimulationState.positions` matrix that is the direct input to `compute_pairwise_distances`
- [docs/datamodel.md](../../datamodel.md) — defines `ChainAssignment` and `DiffusionResult`, the output types this subsystem populates
- [CONCEPTS.md §8](../../../CONCEPTS.md#8-chain-extraction-adaptive-threshold--bfs) — explains why BFS connected-components (rather than k-means or spectral clustering) was chosen as the clustering approach
