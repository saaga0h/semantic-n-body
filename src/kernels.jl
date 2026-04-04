# ── Backend selection ─────────────────────────────────────────────────────────

function select_backend(use_gpu::Bool)
    if use_gpu
        if AMDGPU.functional()
            @info "AMD GPU backend selected" device=AMDGPU.device()
            return AMDGPU.ROCBackend()
        else
            @warn "USE_GPU=true but no functional AMD GPU found, falling back to CPU"
        end
    end
    return CPU()
end

# ── GPU kernels (KernelAbstractions.jl) ──────────────────────────────────────

@kernel function nbody_forces_kernel!(forces, @Const(positions), @Const(weights),
                                      G::Float64, softening::Float64, max_force::Float64)
    i = @index(Global)
    n = size(positions, 2)
    ndims = size(positions, 1)

    @inbounds for j in 1:n
        i == j && continue

        dist_sq = 0.0
        for d in 1:ndims
            delta = positions[d, j] - positions[d, i]
            dist_sq += delta * delta
        end

        dist_sq += softening * softening
        dist = sqrt(dist_sq)
        mag = min(G / dist_sq, max_force)

        for d in 1:ndims
            delta = positions[d, j] - positions[d, i]
            forces[d, i] += weights[d] * mag * (delta / dist)
        end
    end
end

@kernel function update_velocities_kernel!(velocities, @Const(forces),
                                           momentum::Float64, dt::Float64, damping::Float64)
    idx = @index(Global)
    @inbounds begin
        velocities[idx] = momentum * velocities[idx] + dt * forces[idx]
        velocities[idx] *= damping
    end
end

@kernel function update_positions_kernel!(positions, @Const(velocities), dt::Float64)
    i = @index(Global)
    ndims = size(positions, 1)

    @inbounds begin
        for d in 1:ndims
            positions[d, i] += dt * velocities[d, i]
        end

        # Normalize to unit hypersphere
        norm_sq = 0.0
        for d in 1:ndims
            norm_sq += positions[d, i]^2
        end
        norm = sqrt(norm_sq)
        if norm > 1e-10
            inv_norm = 1.0 / norm
            for d in 1:ndims
                positions[d, i] *= inv_norm
            end
        end
    end
end

# ── GPU-aware diffusion loop ─────────────────────────────────────────────────

function diffuse_gpu!(state::SimulationState, weight_cfg::DimensionWeightConfig,
                      phys::PhysicsConstants, backend)
    normalize_columns!(state.positions)
    n = size(state.positions, 2)
    ndims = size(state.positions, 1)

    # Move arrays to device — use ROCArray directly for AMD backend
    alloc = (T, dims...) -> backend isa AMDGPU.ROCBackend ?
        AMDGPU.ROCArray{T}(undef, dims...) :
        KernelAbstractions.allocate(backend, T, dims...)

    d_positions     = alloc(Float64, ndims, n)
    d_velocities    = alloc(Float64, ndims, n)
    d_forces        = alloc(Float64, ndims, n)
    d_old_positions = alloc(Float64, ndims, n)
    d_weights       = alloc(Float64, ndims)

    copyto!(d_positions, state.positions)
    fill!(d_velocities, 0.0)

    # Pre-instantiate kernels once outside the loop
    kernel_forces! = nbody_forces_kernel!(backend, 256)
    kernel_vel!    = update_velocities_kernel!(backend, 256)
    kernel_pos!    = update_positions_kernel!(backend, 256)

    convergence = 0.0

    for iter in 1:phys.max_iterations
        copyto!(d_weights, build_weight_vector(weight_cfg, iter))
        copyto!(d_old_positions, d_positions)
        fill!(d_forces, 0.0)

        kernel_forces!(d_forces, d_positions, d_weights,
                       phys.G, phys.softening, phys.max_force; ndrange=n)
        kernel_vel!(d_velocities, d_forces,
                    phys.momentum, phys.dt, phys.damping; ndrange=ndims * n)
        kernel_pos!(d_positions, d_velocities, phys.dt; ndrange=n)

        KernelAbstractions.synchronize(backend)

        # Convergence check every 10 iterations (host stall, but workload is small)
        if iter % 10 == 0 || iter == phys.max_iterations
            h_pos     = Array(d_positions)
            h_old_pos = Array(d_old_positions)
            max_change = 0.0
            for i in 1:n
                change_sq = 0.0
                @inbounds for d in 1:ndims
                    delta = h_pos[d, i] - h_old_pos[d, i]
                    change_sq += delta * delta
                end
                max_change = max(max_change, sqrt(change_sq))
            end
            convergence = max_change

            if iter % 50 == 0
                @info "GPU diffusion progress" iteration=iter max_change=max_change
            end
        end
    end

    # Copy final positions back
    copyto!(state.positions, Array(d_positions))

    return (phys.max_iterations, convergence)
end
