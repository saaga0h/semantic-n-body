using SemanticNBody: parse_job, serialize_result, JobResult, DiffusionResult,
                    ChainAssignment, Anchor
using JSON3

@testset "parse_job" begin
    json = """
    {
        "job_id": "test-001",
        "anchors": [
            {
                "id": "anchor-1",
                "timestamp": 1700000000,
                "location": "bedroom",
                "embedding": [0.1, 0.2, 0.3]
            },
            {
                "id": "anchor-2",
                "timestamp": 1700000060,
                "location": "kitchen",
                "embedding": [0.4, 0.5, 0.6]
            }
        ]
    }
    """

    params = parse_job(json)
    @test params.job_id == "test-001"
    @test length(params.anchors) == 2
    @test params.anchors[1].id == "anchor-1"
    @test params.anchors[1].timestamp == 1700000000
    @test params.anchors[1].location == "bedroom"
    @test params.anchors[1].embedding == [0.1, 0.2, 0.3]
    @test params.anchors[2].id == "anchor-2"
end

@testset "parse_job from bytes" begin
    json_bytes = Vector{UInt8}("""{"job_id":"test","anchors":[{"id":"a","timestamp":0,"location":"x","embedding":[1.0]}]}""")
    params = parse_job(json_bytes)
    @test params.job_id == "test"
    @test length(params.anchors) == 1
end

@testset "serialize_result success" begin
    result = JobResult(
        "job-001", true, nothing,
        DiffusionResult(10, 3, 250, 0.001, [
            ChainAssignment(1, ["a", "b"]),
            ChainAssignment(2, ["c"]),
            ChainAssignment(3, ["d", "e", "f"]),
        ]),
        "worker-1", "2025-01-01T00:00:00.000Z"
    )

    bytes = serialize_result(result)
    json_str = String(bytes)
    parsed = JSON3.read(json_str)

    @test parsed.job_id == "job-001"
    @test parsed.success == true
    @test !haskey(parsed, :error)  # omitempties should skip null error
    @test parsed.result.anchors == 10
    @test parsed.result.chains == 3
    @test length(parsed.result.chain_assignments) == 3
    @test parsed.result.chain_assignments[1].chain_id == 1
    @test parsed.result.chain_assignments[1].anchor_ids == ["a", "b"]
end

@testset "serialize_result error" begin
    result = JobResult(
        "job-002", false, "something broke", nothing,
        "worker-1", "2025-01-01T00:00:00.000Z"
    )

    bytes = serialize_result(result)
    json_str = String(bytes)
    parsed = JSON3.read(json_str)

    @test parsed.success == false
    @test parsed.error == "something broke"
    @test !haskey(parsed, :result)  # omitempties should skip null result
end
