# ── Job processing ───────────────────────────────────────────────────────────

function process_job(payload::AbstractVector{UInt8}, config::Config, backend)::JobResult
    timestamp = Dates.format(Dates.now(Dates.UTC), dateformat"yyyy-mm-ddTHH:MM:SS.sssZ")

    params = try
        parse_job(payload)
    catch e
        @error "Failed to parse job parameters" exception=(e, catch_backtrace())
        return JobResult(config.job_id, false, "Parse error: $(e)", nothing,
                         config.worker_id, timestamp)
    end

    n = length(params.anchors)
    ndims = length(params.anchors[1].embedding)
    @info "Processing job" job_id=params.job_id anchors=n dimensions=ndims

    try
        # Build position matrix (N_DIMS, n) from anchor embeddings
        positions = Matrix{Float64}(undef, ndims, n)
        anchor_ids = Vector{String}(undef, n)
        for (i, anchor) in enumerate(params.anchors)
            positions[:, i] = anchor.embedding
            anchor_ids[i] = anchor.id
        end

        state = SimulationState(positions)

        # Run diffusion
        iterations, convergence = if backend isa CPU
            diffuse!(state, DEFAULT_WEIGHTS, DEFAULT_PHYSICS)
        else
            diffuse_gpu!(state, DEFAULT_WEIGHTS, DEFAULT_PHYSICS, backend)
        end

        @info "Diffusion complete" iterations=iterations convergence=convergence

        # Extract chains
        distances = compute_pairwise_distances(state.positions)
        threshold = compute_threshold(distances)
        chains = extract_chains(distances, threshold)
        assignments = build_chain_assignments(chains, anchor_ids)

        @info "Chain extraction complete" chains=length(chains)

        result = DiffusionResult(n, length(chains), iterations, convergence, assignments)
        return JobResult(config.job_id, true, nothing, result, config.worker_id, timestamp)

    catch e
        @error "Computation failed" exception=(e, catch_backtrace())
        return JobResult(config.job_id, false, "Computation error: $(e)", nothing,
                         config.worker_id, timestamp)
    end
end

# ── Entry point ──────────────────────────────────────────────────────────────

function julia_main()::Cint
    try
        @info "========================================"
        @info "  Semantic N-Body Worker (Julia)"
        @info "========================================"

        config = load_config()
        log_config(config)

        backend = select_backend(config.use_gpu)
        @info "Compute backend" backend=backend

        subscribe_and_process!(config, backend)

        @info "Worker shutdown complete"
        return 0
    catch e
        @error "Fatal error" exception=(e, catch_backtrace())
        return 1
    end
end
