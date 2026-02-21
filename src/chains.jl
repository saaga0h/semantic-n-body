# ── Pairwise distances ───────────────────────────────────────────────────────

function compute_pairwise_distances(positions::Matrix{Float64})::Matrix{Float64}
    n = size(positions, 2)
    distances = zeros(Float64, n, n)

    @inbounds for i in 1:n
        for j in (i + 1):n
            dist_sq = 0.0
            @simd for d in axes(positions, 1)
                diff = positions[d, i] - positions[d, j]
                dist_sq += diff * diff
            end
            dist = sqrt(dist_sq)
            distances[i, j] = dist
            distances[j, i] = dist
        end
    end

    return distances
end

# ── Adaptive threshold ───────────────────────────────────────────────────────

function compute_threshold(distances::Matrix{Float64})::Float64
    n = size(distances, 1)
    count = (n * (n - 1)) ÷ 2

    # Collect upper triangle
    dists = Vector{Float64}(undef, count)
    k = 0
    min_dist = Inf
    max_dist = 0.0
    @inbounds for i in 1:n
        for j in (i + 1):n
            k += 1
            d = distances[i, j]
            dists[k] = d
            min_dist = min(min_dist, d)
            max_dist = max(max_dist, d)
        end
    end

    # Adaptive percentile based on dataset size (matching Fortran)
    percentile = if n < 100
        0.35
    elseif n < 500
        0.25
    elseif n < 2000
        0.20
    else
        0.15
    end

    idx = max(1, floor(Int, count * percentile))
    partialsort!(dists, idx)
    threshold = dists[idx]

    # Safety bounds (128D-adjusted, matching Fortran)
    if threshold < min_dist * 1.2
        threshold = min_dist * 1.5
    end
    if threshold > max_dist * 0.4
        threshold = max_dist * 0.3
    end

    @info "Chain extraction" threshold=threshold min_dist=min_dist max_dist=max_dist
    return threshold
end

# ── BFS connected components ────────────────────────────────────────────────

function extract_chains(distances::Matrix{Float64}, threshold::Float64)::Vector{Vector{Int}}
    n = size(distances, 1)
    visited = falses(n)
    chains = Vector{Vector{Int}}()
    queue = Vector{Int}()

    for i in 1:n
        visited[i] && continue

        # Start new chain with BFS
        chain = Int[]
        empty!(queue)
        push!(queue, i)
        visited[i] = true

        while !isempty(queue)
            j = popfirst!(queue)
            push!(chain, j)

            @inbounds for k in 1:n
                if !visited[k] && distances[j, k] <= threshold
                    visited[k] = true
                    push!(queue, k)
                end
            end
        end

        push!(chains, chain)
    end

    return chains
end

# ── Map index-based chains to named assignments ─────────────────────────────

function build_chain_assignments(chains::Vector{Vector{Int}},
                                 anchor_ids::Vector{String})::Vector{ChainAssignment}
    map(enumerate(chains)) do (idx, chain)
        ChainAssignment(idx, [anchor_ids[i] for i in chain])
    end
end
