# ── JSON3 struct type mappings ────────────────────────────────────────────────

StructTypes.StructType(::Type{Anchor}) = StructTypes.Struct()
StructTypes.StructType(::Type{ChainAssignment}) = StructTypes.Struct()
StructTypes.StructType(::Type{DiffusionResult}) = StructTypes.Struct()
StructTypes.StructType(::Type{JobResult}) = StructTypes.Struct()

# Skip null fields in output (matches Rust's skip_serializing_if)
StructTypes.omitempties(::Type{JobResult}) = (:error, :result)

# ── Input parsing ────────────────────────────────────────────────────────────

struct JobParams
    job_id::String
    anchors::Vector{Anchor}
end

StructTypes.StructType(::Type{JobParams}) = StructTypes.Struct()

function parse_job(payload::AbstractVector{UInt8})::JobParams
    JSON3.read(String(payload), JobParams)
end

function parse_job(payload::AbstractString)::JobParams
    JSON3.read(payload, JobParams)
end

# ── Output serialization ────────────────────────────────────────────────────

function serialize_result(result::JobResult)::Vector{UInt8}
    Vector{UInt8}(JSON3.write(result))
end
