using SemanticNBody: build_weight_vector, normalize_columns!, compute_forces!,
                    update_velocities!, update_positions!, diffuse!,
                    SimulationState, DEFAULT_PHYSICS, DEFAULT_WEIGHTS,
                    PhysicsConstants, DimensionWeightConfig, N_DIMS

@testset "build_weight_vector" begin
    w = build_weight_vector(DEFAULT_WEIGHTS, 1)
    @test length(w) == 128

    # Verify dimension group weights
    @test all(w[1:12]   .== 1.5)   # temporal
    @test all(w[13:28]  .== 0.2)   # spatial
    @test all(w[29:44]  .== 0.5)   # weather
    @test all(w[45:60]  .== 0.8)   # lighting
    @test all(w[61:80]  .== 6.0)   # activity
    @test all(w[81:96]  .== 1.0)   # rhythm
    @test all(w[97:128] .== 0.3)   # learned (iteration 1 → base)

    # Learned weight increases per iteration
    w10 = build_weight_vector(DEFAULT_WEIGHTS, 10)
    @test w10[97] ≈ 0.3 + 9 * 0.01   # 0.39
    @test w10[128] ≈ 0.39

    w250 = build_weight_vector(DEFAULT_WEIGHTS, 250)
    @test w250[97] ≈ 0.3 + 249 * 0.01  # 2.79
end

@testset "normalize_columns!" begin
    # Single column normalization
    pos = reshape([3.0, 4.0, 0.0], 3, 1)
    normalize_columns!(pos)
    @test sum(pos[:, 1] .^ 2) ≈ 1.0 atol=1e-12

    # Multiple columns
    pos = randn(128, 5)
    normalize_columns!(pos)
    for i in 1:5
        @test sum(pos[:, i] .^ 2) ≈ 1.0 atol=1e-12
    end

    # Near-zero vector should not produce NaN
    pos = zeros(128, 1)
    pos[1, 1] = 1e-15
    normalize_columns!(pos)
    @test !any(isnan, pos)
end

@testset "compute_forces! inverse-square law" begin
    phys = DEFAULT_PHYSICS

    # Two particles at known positions — forces should be equal and opposite
    pos = zeros(N_DIMS, 2)
    pos[1, 1] = 1.0   # particle 1 at (1,0,0,...)
    pos[1, 2] = -1.0  # particle 2 at (-1,0,0,...)
    # Normalize them
    normalize_columns!(pos)

    forces = zeros(N_DIMS, 2)
    weights = ones(N_DIMS)  # uniform weights for simplicity

    compute_forces!(forces, pos, weights, phys)

    # Forces should be opposite in sign
    # Particle 1 at (+1,...) attracted toward particle 2 at (-1,...) → negative force
    @test forces[1, 1] < 0   # particle 1 pulled toward particle 2 (negative direction)
    @test forces[1, 2] > 0   # particle 2 pulled toward particle 1 (positive direction)
    @test forces[1, 1] ≈ -forces[1, 2] atol=1e-12

    # Verify inverse-square: F = G / (r^2 + softening^2)
    dist_sq = sum((pos[:, 1] .- pos[:, 2]) .^ 2)
    dist = sqrt(dist_sq + phys.softening^2)
    expected_mag = phys.G / (dist_sq + phys.softening^2)
    # Force component along dim 1 = weight * force_mag * (diff / dist)
    diff1 = pos[1, 2] - pos[1, 1]
    expected_force = weights[1] * expected_mag * (diff1 / dist)
    @test forces[1, 1] ≈ expected_force atol=1e-12
end

@testset "compute_forces! force capping" begin
    phys = PhysicsConstants(1000.0, 0.001, 0.05, 0.94, 0.88, 1.0, 250, 1e-3)

    # Two very close particles with very large G → should hit MAX_FORCE cap
    pos = zeros(N_DIMS, 2)
    pos[1, 1] = 0.5
    pos[1, 2] = 0.500001
    normalize_columns!(pos)

    forces = zeros(N_DIMS, 2)
    weights = ones(N_DIMS)
    compute_forces!(forces, pos, weights, phys)

    # No force component should exceed MAX_FORCE * weight * 1.0 (direction factor)
    @test all(abs.(forces) .< phys.max_force + 1e-6)
end

@testset "update_velocities!" begin
    phys = DEFAULT_PHYSICS
    vel = zeros(N_DIMS, 2)
    forces = ones(N_DIMS, 2)

    update_velocities!(vel, forces, phys)

    # vel = momentum * 0 + dt * 1.0, then * damping
    expected = phys.dt * 1.0 * phys.damping
    @test vel[1, 1] ≈ expected atol=1e-12
end

@testset "update_positions!" begin
    phys = DEFAULT_PHYSICS
    pos = randn(N_DIMS, 3)
    normalize_columns!(pos)
    vel = randn(N_DIMS, 3) * 0.01

    update_positions!(pos, vel, phys)

    # After update, positions should still be normalized
    for i in 1:3
        @test sum(pos[:, i] .^ 2) ≈ 1.0 atol=1e-10
    end
end

@testset "diffuse! full loop" begin
    # Small test: 4 anchors, verify it runs 250 iterations and converges
    pos = randn(N_DIMS, 4)
    state = SimulationState(pos)

    iterations, convergence = diffuse!(state, DEFAULT_WEIGHTS, DEFAULT_PHYSICS)

    @test iterations == 250
    @test convergence >= 0.0
    @test convergence < 1.0  # should not diverge

    # Positions should be normalized
    for i in 1:4
        @test sum(state.positions[:, i] .^ 2) ≈ 1.0 atol=1e-10
    end
end
