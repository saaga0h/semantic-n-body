# ── Dimension weight vector ──────────────────────────────────────────────────

function build_weight_vector(cfg::DimensionWeightConfig, iteration::Int)::Vector{Float64}
    w = Vector{Float64}(undef, N_DIMS)
    learned = cfg.learned + (iteration - 1) * 0.01
    w[1:12]    .= cfg.temporal
    w[13:28]   .= cfg.spatial
    w[29:44]   .= cfg.weather
    w[45:60]   .= cfg.lighting
    w[61:80]   .= cfg.activity
    w[81:96]   .= cfg.rhythm
    w[97:128]  .= learned
    return w
end

# ── Normalization ────────────────────────────────────────────────────────────

function normalize_columns!(positions::Matrix{Float64})
    @inbounds for i in axes(positions, 2)
        norm_sq = 0.0
        for d in axes(positions, 1)
            norm_sq += positions[d, i]^2
        end
        norm = sqrt(norm_sq)
        if norm > 1e-10
            inv_norm = 1.0 / norm
            for d in axes(positions, 1)
                positions[d, i] *= inv_norm
            end
        end
    end
end

# ── Force computation (CPU, O(n^2 x 128)) ───────────────────────────────────

function compute_forces!(forces::Matrix{Float64}, positions::Matrix{Float64},
                         weights::Vector{Float64}, phys::PhysicsConstants)
    n = size(positions, 2)
    ndims = size(positions, 1)
    fill!(forces, 0.0)

    Threads.@threads for i in 1:n
        @inbounds for j in 1:n
            i == j && continue

            dist_sq = 0.0
            @simd for d in 1:ndims
                diff = positions[d, j] - positions[d, i]
                dist_sq += diff * diff
            end

            dist_sq += phys.softening^2
            dist = sqrt(dist_sq)
            force_mag = min(phys.G / dist_sq, phys.max_force)

            @simd for d in 1:ndims
                diff = positions[d, j] - positions[d, i]
                forces[d, i] += weights[d] * force_mag * (diff / dist)
            end
        end
    end
end

# ── Velocity and position updates ────────────────────────────────────────────

function update_velocities!(velocities::Matrix{Float64}, forces::Matrix{Float64},
                            phys::PhysicsConstants)
    @inbounds @simd for idx in eachindex(velocities)
        velocities[idx] = phys.momentum * velocities[idx] + phys.dt * forces[idx]
        velocities[idx] *= phys.damping
    end
end

function update_positions!(positions::Matrix{Float64}, velocities::Matrix{Float64},
                           phys::PhysicsConstants)
    @inbounds @simd for idx in eachindex(positions)
        positions[idx] += phys.dt * velocities[idx]
    end
    normalize_columns!(positions)
end

# ── Main diffusion loop ─────────────────────────────────────────────────────

function diffuse!(state::SimulationState, weight_cfg::DimensionWeightConfig,
                  phys::PhysicsConstants)
    normalize_columns!(state.positions)
    n = size(state.positions, 2)
    old_positions = similar(state.positions)
    convergence = 0.0

    for iter in 1:phys.max_iterations
        weights = build_weight_vector(weight_cfg, iter)
        copy!(old_positions, state.positions)

        compute_forces!(state.forces, state.positions, weights, phys)
        update_velocities!(state.velocities, state.forces, phys)
        update_positions!(state.positions, state.velocities, phys)

        # Track convergence (max positional change)
        max_change = 0.0
        @inbounds for i in 1:n
            change_sq = 0.0
            for d in axes(state.positions, 1)
                delta = state.positions[d, i] - old_positions[d, i]
                change_sq += delta * delta
            end
            max_change = max(max_change, sqrt(change_sq))
        end
        convergence = max_change

        if max_change > 1.0
            @warn "Divergence detected" iteration=iter max_change=max_change
        end

        if iter % 50 == 0
            @info "Diffusion progress" iteration=iter max_change=max_change
        end
    end

    return (phys.max_iterations, convergence)
end
