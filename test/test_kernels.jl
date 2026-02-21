using SemanticNBody: compute_forces!, nbody_forces_kernel!, select_backend,
                    SimulationState, DEFAULT_PHYSICS, DEFAULT_WEIGHTS, N_DIMS,
                    build_weight_vector, normalize_columns!
using KernelAbstractions

@testset "nbody_forces_kernel! matches CPU" begin
    n = 8
    pos = randn(N_DIMS, n)
    normalize_columns!(pos)
    weights = build_weight_vector(DEFAULT_WEIGHTS, 1)
    phys = DEFAULT_PHYSICS

    # CPU reference
    forces_cpu = zeros(N_DIMS, n)
    compute_forces!(forces_cpu, pos, weights, phys)

    # GPU kernel on CPU backend
    backend = CPU()
    forces_gpu = zeros(N_DIMS, n)
    kernel! = nbody_forces_kernel!(backend, 4)  # small workgroup for test
    kernel!(forces_gpu, pos, weights, phys.G, phys.softening, phys.max_force; ndrange=n)
    KernelAbstractions.synchronize(backend)

    @test forces_gpu ≈ forces_cpu atol=1e-10
end

@testset "select_backend defaults to CPU" begin
    backend = select_backend(false)
    @test backend isa CPU
end
