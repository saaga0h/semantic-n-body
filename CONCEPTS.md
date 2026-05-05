# Concepts

Why this project works the way it does. Rationale for the algorithm, the physics constants, the dimension-weighting scheme, and the chain-extraction heuristic.

For *what* the code does, see [ARCHITECTURE.md](ARCHITECTURE.md). For *how to run it*, see [README.md](README.md). This document is about *why*.

## Table of Contents

1. [Problem Statement](#1-problem-statement)
2. [The Embedding Space](#2-the-embedding-space)
3. [Gravity in 128 Dimensions](#3-gravity-in-128-dimensions)
4. [Dimension Groups and Their Weights](#4-dimension-groups-and-their-weights)
5. [The Learned Dimension Schedule](#5-the-learned-dimension-schedule)
6. [Numerical Choices: Damping, Momentum, Force Cap, Softening](#6-numerical-choices-damping-momentum-force-cap-softening)
7. [Why 250 Iterations, No Early Exit](#7-why-250-iterations-no-early-exit)
8. [Chain Extraction: Adaptive Threshold + BFS](#8-chain-extraction-adaptive-threshold--bfs)
9. [Design Decisions and Roads Not Taken](#9-design-decisions-and-roads-not-taken)
10. [Relationships Between Concepts](#10-relationships-between-concepts)

---

## 1. Problem Statement

The input is a set of *behavioral anchors* — points produced by activity-recognition pipelines, each represented as a 128-dimensional embedding plus metadata (timestamp, location, id). The output is a clustering: groups of anchors that belong to the same activity chain.

Naive distance-based clustering (k-means, DBSCAN on raw embeddings) treats all 128 dimensions as equally meaningful. They are not. The embeddings are produced by a model that mixes temporal, spatial, weather, lighting, activity, rhythm, and learned-residual signals, and the *relative importance* of these signals depends on the kind of chain you are trying to extract. Activity similarity, for instance, should pull anchors together much more strongly than weather similarity — two anchors with similar weather but different activities should not co-cluster.

Static weighting (multiply each dimension by a fixed scalar before clustering) handles this, but is brittle: it produces a single "view" of the data and discards the geometric structure that emerges when anchors are allowed to *interact*.

The approach used here is to treat each anchor as a body in a 128-dimensional gravitational field, with a per-dimension-group force coupling, and to let the system relax. Anchors that share many high-weight dimensions feel a strong mutual attraction, fall toward each other, and end up in the same cluster. Anchors that only agree on low-weight dimensions feel weak attraction and stay apart. Clustering then reduces to "find the connected components after the system settles," which is much easier than clustering the original embedding directly.

The simulation is the feature engineering. The clustering at the end is trivial.

## 2. The Embedding Space

All anchors live on the surface of the unit hypersphere in $\mathbb{R}^{128}$. Three reasons:

1. **Cosine similarity, not Euclidean similarity.** The upstream embedding model is trained with a contrastive objective in which only direction matters. Anchors at $0.4 \cdot \mathbf{v}$ and $1.7 \cdot \mathbf{v}$ should be considered identical. Constraining everything to the unit sphere eliminates magnitude as a confounder.

2. **Bounded dynamics.** Without normalization, the gravitational system would either collapse (everything falls into a singularity) or fly apart (positions drift to infinity). Forcing positions back onto the sphere after every integration step bounds the state space and prevents both pathologies. The cost is that the dynamics is no longer Hamiltonian — energy is not conserved — but we do not care, because we are not simulating a physical system, we are using physics-shaped relaxation as a clustering primitive.

3. **Geometric meaning of distance.** On the unit sphere, Euclidean distance is monotonic with arc-length, and both are monotonic with cosine distance. The chain-extraction step uses Euclidean distance because it is faster to compute, but it inherits the directional semantics of cosine.

Normalization happens in two places: at the start of `diffuse!` (to handle inputs that are nearly-but-not-quite unit-length) and at the end of every position update inside `update_positions!`. See [src/physics.jl:18](src/physics.jl#L18) for the implementation and [docs/subsystems/physics/README.md](docs/subsystems/physics/README.md) for the per-iteration mechanics.

## 3. Gravity in 128 Dimensions

The force law is the standard Newtonian inverse-square form, generalized to 128 dimensions and weighted per-dimension:

$$
F_i = \sum_{j \neq i} \min\!\left(\frac{G}{r_{ij}^2 + \epsilon^2},\ F_{\max}\right) \cdot \mathbf{w} \odot \frac{\mathbf{r}_{ji}}{r_{ij}}
$$

where $r_{ij}$ is the Euclidean distance between anchors $i$ and $j$, $\epsilon$ is the softening length, $\mathbf{w}$ is the per-dimension weight vector, and $\odot$ is component-wise multiplication.

Three things to notice.

**The force scales as $1/r^2$, not $1/r^{127}$.** A *physical* gravity-like field in $d$ dimensions (Gauss's law) decays as $1/r^{d-1}$, which in 128D would be astronomically steep — the force would be effectively zero at any non-zero separation, and infinite at zero. We are not modeling a physical gravitational field. We are using the Newtonian formula because its qualitative shape (strong pull when close, weak pull when far, no hard cutoff) is exactly what a clustering primitive needs. The choice of $1/r^2$ specifically is borrowed from the Fortran reference implementation and has been preserved for output equivalence; another exponent would work, but would require re-tuning every other constant.

**The weighting is per-dimension, not per-anchor.** $\mathbf{w}$ is a 128-vector and multiplies the displacement *component-wise*. This means anchor $i$ feels strong attraction toward $j$ along the dimensions where $\mathbf{w}$ is large, and weak attraction along dimensions where $\mathbf{w}$ is small. The result is *anisotropic* clustering: anchors converge along high-weight dimensions but stay spread along low-weight ones. Two anchors with similar activity vectors but dissimilar weather vectors will be pulled together along the activity axis and barely interact along the weather axis — exactly the desired behavior for activity-chain clustering.

**The force is capped.** Without `max_force`, two anchors that drift very close (small $r$) experience a force that the integrator cannot resolve. The cap prevents one bad timestep from launching anchors across the sphere. It is purely a numerical safeguard.

## 4. Dimension Groups and Their Weights

The 128 embedding dimensions are partitioned into seven semantic groups, defined in `DimensionWeightConfig` and `build_weight_vector`. The partition and the default weights are:

| Group | Dimensions | Default Weight | Rationale |
|---|---|---|---|
| temporal | 1–12 | 1.5 | Time-of-day and day-of-week cycles. Moderate weight: same-time-of-day is a strong signal for chains, but should not override activity. |
| spatial | 13–28 | 0.2 | Encoded location. Weak weight: chains often move between locations (commute, errands), so location similarity is a *negative* indicator of chain membership over the day, but a positive indicator within a session. The conservative weight reflects the ambiguity. |
| weather | 29–44 | 0.5 | Weather conditions. Mid-low weight: useful as a tiebreaker but rarely decisive. |
| lighting | 45–60 | 0.8 | Ambient lighting, mostly correlated with time-of-day but adds indoor/outdoor signal. |
| activity | 61–80 | 6.0 | Activity-recognition output. **Dominant weight.** Activity similarity is the primary driver of chain membership. |
| rhythm | 81–96 | 1.0 | Movement and pace patterns. Baseline weight. |
| learned | 97–128 | 0.3 (initial) | Learned residual dimensions — whatever the embedding model captured that does not fit the named groups. Starts low so the early simulation is dominated by the named groups, then grows over time (see §5). |

The activity weight (6.0) is much larger than any other named weight by design: when there is a clear activity signal, it should dominate, period. The other weights are tuning parameters that determine how strongly secondary signals can pull a borderline anchor into a chain.

These weights are *not* learned. They are hand-tuned to match the chain-count distributions produced by the original Fortran implementation on a reference dataset. Changing them requires re-validating against the reference, or accepting that chain assignments will diverge.

For the field-by-field type definition see [src/types.jl](src/types.jl) and [docs/datamodel.md](docs/datamodel.md).

## 5. The Learned Dimension Schedule

The `learned` band's weight is not constant across iterations. It starts at `cfg.learned` (default 0.3) and increases by 0.01 per iteration, reaching `0.3 + 249 × 0.01 = 2.79` at iteration 250. See `build_weight_vector` in [src/physics.jl:3](src/physics.jl#L3).

The intent is a two-phase relaxation:

1. **Early iterations** (low learned weight): the named groups dominate. Anchors organize around interpretable signals — activity, time of day, location. Coarse clusters form.
2. **Late iterations** (high learned weight): the learned residuals begin to assert themselves. Within each coarse cluster, the residual dimensions can split anchors that the named groups consider equivalent but the embedding model considers different.

This is annealing-shaped, but applied to the *force law* rather than to a temperature parameter: the system's interaction structure becomes richer as it relaxes. It is the dimension-weighting analogue of switching from k-means to a more expressive clustering as the data settles.

The schedule is linear and unconditional. There is no feedback loop — the weight grows whether convergence is improving or stagnating. This is by design; we do not have a principled energy function, so any feedback rule would be ad-hoc.

## 6. Numerical Choices: Damping, Momentum, Force Cap, Softening

The defaults in `DEFAULT_PHYSICS` ([src/types.jl:23](src/types.jl#L23)) are not arbitrary. Each constant has a job.

**`G = 0.000085` (gravitational constant).** Weak. The unit hypersphere has a small diameter (≤ 2.0 by definition); with stronger gravity, every anchor falls into a global mega-cluster within a few iterations and chain structure is destroyed. Weak gravity gives anchors enough force to find their *local* attractors but not their global one.

**`softening = 0.05`.** Prevents the $1/r^2$ singularity. Two anchors at $r = 0$ would otherwise produce infinite force; softening replaces $r^2$ with $r^2 + \epsilon^2$, which behaves like Newton at large $r$ and like a linear spring at small $r$. The value 0.05 is small enough to be irrelevant for typical separations on the unit sphere (~0.5–1.5) but large enough to dominate when anchors get within a few percent of each other.

**`dt = 0.05` (integration timestep).** A standard semi-implicit Euler integrator with this timestep is stable for the force scales we use (`G`, `max_force`). Smaller `dt` would mean more iterations to reach the same relaxation; larger would risk stepping over force gradients.

**`damping = 0.94`.** Without damping, the system has no energy sink: anchors that fall toward each other overshoot, swing back, and oscillate forever. Damping ($v \leftarrow 0.94 \cdot v$ each step) bleeds 6% of kinetic energy per timestep, ensuring the system settles. It is the discrete analogue of viscous drag.

**`momentum = 0.88`.** The velocity update is $v_{i+1} = (\text{momentum} \cdot v_i + dt \cdot F) \cdot \text{damping}$. The momentum coefficient determines how much velocity persists between steps; combined with damping, the effective "memory" of past forces decays as $(0.88 \cdot 0.94)^k = 0.827^k$. After 10 steps, only ~15% of an old velocity contribution remains. This gives the system enough inertia to glide through small force fluctuations without enough inertia to oscillate.

**`max_force = 1.0`.** Caps the per-pair force magnitude. Bounds the worst-case integration error when two anchors come close. Combined with softening, this means the system cannot produce a numerical blowup even on degenerate inputs.

The constants are mutually tuned. Changing any one of them in isolation will likely break convergence behavior. If you need to retune, vary them together against the test-fixture chain counts.

## 7. Why 250 Iterations, No Early Exit

The diffusion loop runs exactly `max_iterations = 250` times. There is no early exit, even though `convergence_threshold` is a field on `PhysicsConstants`. The field is documented as "for diagnostics only" and is never read inside `diffuse!` or `diffuse_gpu!`.

Three reasons:

**1. Determinism.** A fixed iteration count means the same input always produces the same output, regardless of host architecture, thread count, or floating-point reduction order. With early exit, two runs of the same input could legitimately return at different iterations because of FP non-associativity in the convergence calculation, and tiny differences in the final positions could push borderline anchors into different chains. We need bit-stable chain assignments for reproducibility.

**2. The cost is fixed and known.** 250 iterations of $O(n^2)$ force computation is a known quantity: ~30ms for 100 anchors on CPU, ~1.2s for 976 anchors. Operations teams can size capacity. With early exit, a worst-case input that never converges (or that always converges at iteration 249) makes the worst case look like the best case in a benchmark, which masks the real cost.

**3. The "convergence" we measure is not the convergence we care about.** The convergence diagnostic is the maximum positional change in one timestep; it goes to zero when the system stops moving. But "no movement" can mean either "settled into a stable cluster configuration" or "stuck in a flat region of the potential, about to drop into a much better configuration in the next 50 iterations." Early-exiting on small movement risks the second case. Running to fixed termination side-steps the question entirely.

The cost of running 250 iterations when 100 would have sufficed is on the order of 100ms for small inputs and ~1s for larger ones. We pay it.

## 8. Chain Extraction: Adaptive Threshold + BFS

After diffusion, anchors form spatial clusters on the unit hypersphere. Extracting chains requires deciding which pairs of anchors are "close enough" to belong to the same cluster, then taking connected components.

The threshold is *not* a hyperparameter. It is computed adaptively from the post-diffusion pairwise-distance distribution. See [src/chains.jl:25](src/chains.jl#L25).

The choice is the $p$-th percentile of the upper-triangular distance distribution, where $p$ depends on the number of anchors:

| $n$ range | Percentile | Rationale |
|---|---|---|
| $n < 100$ | 35% | Small datasets need a permissive threshold. With few anchors, even a "real" chain may have few members and lots of inter-cluster space — strict thresholds isolate everything. |
| $100 \le n < 500$ | 25% | Medium datasets. The $p$-th smallest distance is a reasonable proxy for "intra-cluster" distance. |
| $500 \le n < 2000$ | 20% | Large datasets have more between-cluster pairs, so the same intra-cluster regime sits at a smaller percentile. |
| $n \ge 2000$ | 15% | Very large datasets need stricter thresholds to avoid mega-clusters. |

The intuition: in a well-clustered dataset, the bottom $p$% of pairwise distances are almost entirely *intra-cluster* pairs, regardless of total $n$. The percentile shrinks as $n$ grows because the share of intra-cluster pairs in the total decreases (most pairs are between clusters when there are many clusters).

**Safety bounds.** The percentile alone is not enough. Two failure modes are:

- *All-collapsed input.* If diffusion produces a single super-cluster, the bottom 25% of distances are all near-zero, and the percentile threshold approaches the minimum pairwise distance. Setting threshold $\approx \min$ would split anchors that are only marginally separated. Bound: if the chosen threshold $< 1.2 \cdot d_{\min}$, raise it to $1.5 \cdot d_{\min}$.
- *All-spread input.* If diffusion fails (NaN, divergence) or the input is genuinely uniform, all distances are similar, and the percentile threshold approaches the median. With a near-median threshold, BFS finds one giant component. Bound: if threshold $> 0.4 \cdot d_{\max}$, lower it to $0.3 \cdot d_{\max}$.

Both bounds are calibrated for 128D distance distributions and inherited from the Fortran reference. They are not theoretically derived; they are empirical guards against pathological inputs.

The `@info` log in `compute_threshold` reports the chosen threshold and the bounds — when chains are wildly off, this is the first thing to check. See [docs/subsystems/chains/README.md](docs/subsystems/chains/README.md) for diagnostic procedures.

**BFS connected components** is the simplest possible clustering after the threshold is set. We do not use DBSCAN or hierarchical clustering because the diffusion has already done the hard work; what remains is a graph traversal. BFS visits each unvisited anchor, floods to all neighbors within `threshold`, and returns each flood as a chain. The total cost is $O(n^2)$ — dominated by the pairwise-distance computation, not the BFS itself.

## 9. Design Decisions and Roads Not Taken

**No Barnes-Hut tree.** The force computation is brute-force $O(n^2)$. Barnes-Hut would reduce it to $O(n \log n)$ per iteration, which is meaningful at $n > 10^4$. We do not need it: typical workloads are 100–2000 anchors, and even the largest fits in seconds on CPU. The dimensionality (128D) also makes spatial-tree decompositions expensive — most BH implementations are tuned for 3D. A 128D BH would have substantial constant-factor overhead that erases the asymptotic win at our scale.

**No learned weights.** The dimension weights are hand-set, not gradient-trained. This is a deliberate choice: the upstream embedding model already does the learning. Re-learning the per-group weights downstream would amount to giving the model a second chance to overfit, with no held-out signal to validate against. The hand-set weights match the Fortran reference and have produced sensible chains across multiple datasets without retraining.

**No DBSCAN, GMM, hierarchical clustering.** These are all valid post-diffusion clustering methods. We chose connected-components-with-adaptive-threshold because:
1. Diffusion produces clusters that are already well-separated on the unit sphere; sophisticated clustering buys little.
2. Connected components is parameter-free given a threshold — no `min_samples`, no number-of-components.
3. The output is deterministic and order-independent (well, BFS visit order is deterministic given the input ordering).

**No early stopping.** See §7.

**Linear learned-weight schedule.** Cosine, exponential, or step schedules are all defensible. Linear is the simplest schedule that produces the desired two-phase behavior, and we have no calibration target that prefers anything more complex.

**$1/r^2$ force law.** See §3. Inherited from Fortran reference for output equivalence.

**Single-precision GPU.** The GPU path uses `Float64` throughout, matching the CPU path. Single-precision would roughly double GPU throughput and use half the memory, but the reference outputs are in double-precision and we cross-check. If GPU throughput becomes a bottleneck, switching to `Float32` is a straightforward change — but it will produce different chain assignments at the bit level, which downstream consumers may not tolerate.

**Vendor-neutral via KernelAbstractions.** We could have written CUDA-only kernels. Choosing KernelAbstractions means any backend (AMD, NVIDIA, Intel, CPU) runs the same source. The cost is a thin abstraction layer and one external dependency; the benefit is portability and the ability to fall back to CPU silently. See [docs/subsystems/gpu-backend/README.md](docs/subsystems/gpu-backend/README.md).

## 10. Relationships Between Concepts

```mermaid
graph TD
    A[128D Embedding Space] --> B[Unit Hypersphere Constraint]
    A --> C[Dimension Groups]
    C --> D[Per-Dimension Weight Vector]
    D --> E[Anisotropic Force Law]
    B --> E
    E --> F[Diffusion Loop]
    G[Damping + Momentum + Softening + Force Cap] --> F
    H[Learned-Weight Schedule] --> D
    F --> I[Settled Anchor Configuration]
    I --> J[Pairwise Distance Matrix]
    J --> K[Adaptive Threshold]
    K --> L[BFS Connected Components]
    L --> M[Activity Chains]
    N[Fixed 250 Iterations] --> F
```

Reading the dependencies:

- **The hypersphere constraint** bounds the dynamics, which lets us tune small constants ($G$, `softening`, `dt`) once and reuse them across all inputs.
- **Dimension groups** define which features matter; the **weight vector** translates that into force-shaping.
- **Numerical constants** keep the integrator stable; without any one of them, the simulation diverges.
- **The learned-weight schedule** provides a coarse-to-fine relaxation that other annealing approaches achieve via temperature.
- **Fixed iterations** make the cost deterministic and the output bit-stable.
- **Adaptive threshold** removes the last hyperparameter from the clustering step; **BFS** turns the threshold into a chain assignment.

Each concept compensates for a weakness in another. Removing any one of them — making the integrator unconstrained, dropping dimension weighting, allowing early exit, fixing the threshold — degrades the output quality detectably on the reference fixtures. The system is less a pile of choices than a small calibrated assembly.
