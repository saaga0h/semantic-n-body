using Test
using SemanticNBody

@testset "SemanticNBody" begin
    @testset "Physics" begin
        include("test_physics.jl")
    end
    @testset "Chains" begin
        include("test_chains.jl")
    end
    @testset "Kernels" begin
        include("test_kernels.jl")
    end
    @testset "Serialization" begin
        include("test_serialization.jl")
    end
end
