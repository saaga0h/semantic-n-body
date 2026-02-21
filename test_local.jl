#!/usr/bin/env julia
# Local integration test — no MQTT needed.
# Feeds a JSON job file directly through the compute pipeline and prints results.
#
# Usage:
#   julia --project=. test_local.jl [path/to/job.json]
#
# Defaults to test_data/test_job.json (100-anchor reference case).

using SemanticNBody
using JSON3
using Dates

job_file = length(ARGS) > 0 ? ARGS[1] :
    joinpath(@__DIR__, "test_data/test_job.json")

println("=== Semantic N-Body Local Test ===")
println("Input: $job_file")
println()

# Parse job
payload = read(job_file)
params = parse_job(payload)
n = length(params.anchors)
ndims = length(params.anchors[1].embedding)
println("Anchors: $n  Dimensions: $ndims")
println()

# Build simulation state
positions = Matrix{Float64}(undef, ndims, n)
anchor_ids = Vector{String}(undef, n)
for (i, anchor) in enumerate(params.anchors)
    positions[:, i] = anchor.embedding
    anchor_ids[i] = anchor.id
end

state = SimulationState(positions)

# Run diffusion
println("Running diffusion ($(DEFAULT_PHYSICS.max_iterations) iterations)...")
t = @elapsed begin
    iterations, convergence = diffuse!(state, DEFAULT_WEIGHTS, DEFAULT_PHYSICS)
end
println("  Done in $(round(t; digits=2))s — iterations=$iterations  convergence=$(round(convergence; sigdigits=4))")
println()

# Extract chains
println("Extracting chains...")
distances = compute_pairwise_distances(state.positions)
threshold = compute_threshold(distances)
chains = extract_chains(distances, threshold)
assignments = build_chain_assignments(chains, anchor_ids)
println("  Chains found: $(length(chains))")
println()

# Print chain summary
println("Chain summary:")
for a in assignments
    members = join(a.anchor_ids, ", ")
    println("  Chain $(a.chain_id) ($(length(a.anchor_ids)) anchors): $members")
end
println()

# Compare against reference if available
ref_file = joinpath(@__DIR__, "test_data/result_cpu_pure.json")
if isfile(ref_file)
    ref = JSON3.read(read(ref_file))
    ref_chains = ref.result.chains
    ref_convergence = ref.result.convergence
    println("=== Comparison with Fortran CPU reference ===")
    println("  Reference chains:     $ref_chains")
    println("  Julia chains:         $(length(chains))")
    println("  Match: $(length(chains) == ref_chains ? "✓ YES" : "✗ NO")")
    println()
    println("  Reference convergence: $(round(ref_convergence; sigdigits=4))")
    println("  Julia convergence:     $(round(convergence; sigdigits=4))")
end

# Write result JSON to file
result = DiffusionResult(n, length(chains), iterations, convergence, assignments)
job_result = JobResult(
    isempty(params.job_id) ? "local-test" : params.job_id,
    true, nothing, result,
    "local-test-worker", string(Dates.now(Dates.UTC))
)
out_file = joinpath(@__DIR__, "result_julia_local.json")
write(out_file, String(serialize_result(job_result)))
println("Result written to: $out_file")
