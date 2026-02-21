using SemanticNBody: compute_pairwise_distances, compute_threshold, extract_chains,
                    build_chain_assignments, ChainAssignment

@testset "compute_pairwise_distances" begin
    # 3 points in 4D
    pos = [1.0 0.0 0.0;
           0.0 1.0 0.0;
           0.0 0.0 1.0;
           0.0 0.0 0.0]

    dists = compute_pairwise_distances(pos)

    @test size(dists) == (3, 3)
    @test dists[1, 1] == 0.0
    @test dists[2, 2] == 0.0
    @test dists[1, 2] ≈ dists[2, 1]  # symmetric
    @test dists[1, 2] > 0.0
end

@testset "extract_chains - all connected" begin
    # All points very close → one chain
    n = 5
    distances = fill(0.01, n, n)
    for i in 1:n
        distances[i, i] = 0.0
    end

    chains = extract_chains(distances, 0.1)
    @test length(chains) == 1
    @test sort(chains[1]) == 1:n
end

@testset "extract_chains - all disconnected" begin
    # All points far apart → n chains
    n = 5
    distances = fill(10.0, n, n)
    for i in 1:n
        distances[i, i] = 0.0
    end

    chains = extract_chains(distances, 0.1)
    @test length(chains) == n
end

@testset "extract_chains - known clusters" begin
    # 6 points in 3 clusters of 2
    distances = fill(10.0, 6, 6)
    for i in 1:6
        distances[i, i] = 0.0
    end
    # Cluster 1: points 1,2
    distances[1, 2] = 0.05; distances[2, 1] = 0.05
    # Cluster 2: points 3,4
    distances[3, 4] = 0.05; distances[4, 3] = 0.05
    # Cluster 3: points 5,6
    distances[5, 6] = 0.05; distances[6, 5] = 0.05

    chains = extract_chains(distances, 0.1)
    @test length(chains) == 3
    @test all(length(c) == 2 for c in chains)
end

@testset "extract_chains - transitive connectivity" begin
    # Chain: 1-2-3 (1 close to 2, 2 close to 3, but 1 far from 3)
    distances = fill(10.0, 3, 3)
    for i in 1:3
        distances[i, i] = 0.0
    end
    distances[1, 2] = 0.05; distances[2, 1] = 0.05
    distances[2, 3] = 0.05; distances[3, 2] = 0.05
    # 1 to 3 stays at 10.0 (far)

    chains = extract_chains(distances, 0.1)
    @test length(chains) == 1  # BFS connects all three transitively
    @test sort(chains[1]) == [1, 2, 3]
end

@testset "compute_threshold" begin
    # Create a distance matrix with known distribution
    n = 10
    distances = zeros(n, n)
    for i in 1:n, j in (i+1):n
        distances[i, j] = Float64(abs(i - j))  # distances 1..9
        distances[j, i] = distances[i, j]
    end

    threshold = compute_threshold(distances)
    @test threshold > 0.0
    @test threshold < maximum(distances)
end

@testset "build_chain_assignments" begin
    chains = [[1, 3], [2, 4, 5]]
    ids = ["a", "b", "c", "d", "e"]

    assignments = build_chain_assignments(chains, ids)
    @test length(assignments) == 2
    @test assignments[1].chain_id == 1
    @test assignments[1].anchor_ids == ["a", "c"]
    @test assignments[2].chain_id == 2
    @test assignments[2].anchor_ids == ["b", "d", "e"]
end
