# Worker

<!-- @tier: 2 -->
<!-- @parent: ARCHITECTURE.md -->
<!-- @source: src/app.jl, src/mqtt.jl, src/config.jl, src/serialization.jl -->

## Overview

The worker is a one-shot MQTT client: it starts, connects to the broker, receives
exactly one job message, runs the full simulation pipeline, publishes one result,
and exits. There is no persistent state between jobs. This matches the Nomad
parameterized-batch pattern — Nomad dispatches a new allocation per job, the
container runs to completion, and Nomad considers the job done when the process
exits regardless of exit code (see [Error Handling](#error-handling)).

---

## Lifecycle

```mermaid
sequenceDiagram
    participant R as Runscript (singularity.def)
    participant M as julia_main (app.jl)
    participant C as load_config (config.jl)
    participant B as MQTT Broker
    participant P as process_job (app.jl)

    R->>M: exec julia -e 'SemanticNBody.julia_main()'
    M->>C: load_config()
    Note over C: Reads JOB_ID, MQTT_BROKER,<br/>MQTT_USER, MQTT_PASSWORD,<br/>WORKER_ID, USE_GPU.<br/>Raises if JOB_ID missing.
    C-->>M: Config struct
    M->>M: select_backend(config.use_gpu)
    M->>B: Mosquitto.connect (host, port, username, password, keepalive 30)
    M->>B: subscribe("compute/jobs/{JOB_ID}/params", QoS 1)
    Note over M,B: Polls Mosquitto.loop() until<br/>retained message arrives on params topic
    B-->>M: retained job message (payload bytes)
    M->>B: publish_status! → "compute/jobs/{JOB_ID}/status": "processing" (QoS 0)
    M->>P: process_job(payload, config, backend, log_fn)
    Note over P: parse_job(payload) → JobParams
    Note over P: Build positions matrix from anchor embeddings
    P->>P: diffuse! or diffuse_gpu! (250 iterations)
    P->>P: compute_pairwise_distances → compute_threshold → extract_chains → build_chain_assignments
    Note over P: Build DiffusionResult, then JobResult(success=true)
    P-->>M: JobResult
    M->>B: Mosquitto.publish("compute/jobs/{JOB_ID}/result", payload, QoS 1)
    M->>B: publish_status! → "compute/jobs/{JOB_ID}/status": "completed" (QoS 0)
    M->>B: Mosquitto.disconnect()
    M-->>R: exit 0
```

Structured log events are emitted to `compute/jobs/{JOB_ID}/logs` (QoS 0)
throughout `process_job` via a `log_fn` closure that wraps `publish_log!`.

---

## Files

| File | Role |
|---|---|
| `src/app.jl` | `julia_main` entry point and `process_job` pipeline |
| `src/mqtt.jl` | `subscribe_and_process!`, `publish_status!`, `publish_log!`; all Mosquitto.jl interaction |
| `src/config.jl` | `load_config` — reads env vars into `Config` struct |
| `src/serialization.jl` | `parse_job` (bytes → `JobParams`) and `serialize_result` (`JobResult` → bytes) |
| `singularity.def` | Container build and `%runscript` that invokes `julia_main` |
| `deploy/nomad/semantic-n-body.hcl` | Nomad parameterized-batch job definition; env injection at runtime |

---

## Configuration

All configuration is read at startup by `load_config` (`src/config.jl`). There is
no config file; every setting comes from an environment variable. The Nomad job
injects `JOB_ID`, `WORKER_ID`, and `USE_GPU` directly in the `env` block; MQTT
credentials are rendered from Vault via a `template` block. See
`docs/development.md` for the full env var table.

| Variable | Required | Default | Description |
|---|---|---|---|
| `JOB_ID` | yes | — | Identifies which MQTT topic to subscribe to. Fatal if missing. Set to `${NOMAD_META_job_id}` in the Nomad job. |
| `MQTT_BROKER` | no | `tcp://localhost:1883` | Broker URL in `tcp://host:port` form. Parsed by `parse_broker_url` in `mqtt.jl`. |
| `MQTT_USER` | no | `nothing` | Broker username. Passed as empty string to Mosquitto.connect if unset. |
| `MQTT_PASSWORD` | no | `nothing` | Broker password. Same behavior as `MQTT_USER`. |
| `WORKER_ID` | no | `worker-{uuid4}` | Client ID sent to the broker and embedded in status/log payloads. In Nomad set to `nomad-{NOMAD_ALLOC_ID}`. |
| `USE_GPU` | no | `false` | Set to `true` or `1` to route the simulation through `diffuse_gpu!`. Nomad sets this to `"true"` unconditionally on GPU allocations. |

The runscript in `singularity.def` additionally accepts `WORKER_ID`,
`WORK_DIR`, and `SYSIMAGE_PATH`. `SYSIMAGE_PATH` controls whether a precompiled
sysimage is loaded to reduce JIT startup time; if the file is absent the worker
starts with a warning and falls back to JIT compilation.

---

## Error Handling

`process_job` wraps its entire body in a try/catch. There are two distinct catch
points:

1. **Parse failure** — `parse_job` is called inside its own try/catch at the top
   of `process_job`. If the payload is not valid JSON or does not match the
   `JobParams` schema, the inner catch returns a `JobResult` with `success=false`
   and `error="Parse error: ..."` immediately, before any simulation begins.

2. **Computation failure** — the rest of the pipeline (position matrix
   construction, `diffuse!`/`diffuse_gpu!`, chain extraction) runs inside an
   outer try/catch. Any exception — GPU OOM, NaN propagation, `extract_chains`
   failure — produces a `JobResult` with `success=false` and
   `error="Computation error: ..."`.

In both error cases the worker still publishes to the result topic (QoS 1) and
publishes `"error"` status to the status topic before disconnecting. The process
then exits 0. Nomad treats exit 0 as success, so the allocation is marked
complete rather than failed; it is the caller's (Forge's) responsibility to
inspect `success` in the result payload.

The outer try/catch in `julia_main` catches fatal errors that escape
`subscribe_and_process!` (e.g., broker connection failure before any publish).
These produce exit code 1.

Log levels used throughout the worker:

| Level | When used |
|---|---|
| `@info` | Normal lifecycle events: startup, job received, diffusion complete, chain extraction complete |
| `@warn` | Non-fatal issues: divergence detected during simulation, missing sysimage |
| `@error` | Caught exceptions with full backtrace |

In addition to Julia's standard logger, `process_job` receives a `log_fn`
closure (built in `subscribe_and_process!` in `mqtt.jl`) that publishes
structured JSON to `compute/jobs/{JOB_ID}/logs` at QoS 0. `log_fn` is called at
key lifecycle points inside `process_job` with a level string and a message.
The underlying function is `publish_log!` in `mqtt.jl`.

<!-- TODO: Confirm whether Julia's standard logger is also wired to publish via
publish_log! (i.e., a custom AbstractLogger backend), or whether publish_log! is
called manually at discrete points only. Reading mqtt.jl shows only explicit
call-site invocation; no custom logger backend is visible in the source files
provided. -->

---

## How Do I Add X?

### A new MQTT topic to publish on

Add a `publish_*!` helper to `mqtt.jl` following the pattern of the three
existing helpers:

- `publish_status!(client, topic, config, status)` — publishes a JSON object
  with `job_id`, `worker_id`, `status`, `timestamp` at QoS 0.
- `publish_log!(client, topic, job_id, level, message)` — publishes a JSON
  object with `job_id`, `level`, `message`, `timestamp` at QoS 0.
- The result is published inline in `subscribe_and_process!` via
  `Mosquitto.publish(client, result_topic, payload; qos=1)`.

Define the new topic string inside `subscribe_and_process!` (alongside
`params_topic`, `result_topic`, `status_topic`, `log_topic`) and call your new
helper from there, or pass the topic down to `process_job` if it needs to
publish mid-pipeline.

### A multi-job worker (process N jobs before exiting)

Change `julia_main` in `app.jl` to loop over N calls to
`subscribe_and_process!`. Important caveats:

- `SimulationState` allocates `positions`, `velocities`, and `forces` matrices
  sized `(N_DIMS, n)` where `n` varies with the number of anchors. These are not
  pooled or reused between jobs, so each job iteration allocates fresh matrices.
  Ensure Julia's GC has opportunity to reclaim memory between iterations.
- Changing to a long-running loop changes the Nomad job type from
  `type = "batch"` (parameterized) to `type = "service"`. The dispatch/metadata
  mechanism for passing `JOB_ID` would need to change accordingly.

### A different broker (NATS, Kafka, etc.)

Replace `mqtt.jl` with a new client module that exposes the same call surface
used by `subscribe_and_process!`:

- Connect/disconnect lifecycle
- Subscribe and block until one message arrives
- `publish_status!`, `publish_log!`, and a result-publish call

`app.jl` (`process_job` and `julia_main`) does not import any MQTT types
directly — it receives a `log_fn` closure and returns a `JobResult`. The only
change required in `app.jl` would be updating the call site in `julia_main` if
`subscribe_and_process!` is renamed.

---

## How Do I Diagnose Problems?

1. **Worker exits immediately at startup** — `JOB_ID` is not set. `load_config`
   in `config.jl` calls `error("JOB_ID environment variable is required")`, which
   is caught by the outer try/catch in `julia_main` and causes exit 1. Check
   that the Nomad dispatch metadata includes `job_id` and that the `env` block
   correctly maps it to `JOB_ID`.

2. **Worker hangs after "Waiting for job on .../params..."** — no retained message
   exists on the params topic. `subscribe_and_process!` polls
   `Mosquitto.loop` indefinitely until a message arrives. Verify that Forge
   published the job params with the retain flag set, and that the broker has
   retained-message support enabled. You can inspect broker state with any MQTT
   client by subscribing to `compute/jobs/{JOB_ID}/params` — if no message
   arrives immediately, the retain is missing.

3. **Worker exits 0 but result has `success: false`** — check the `error` field
   in the result JSON published to `compute/jobs/{JOB_ID}/result`. Also check
   `compute/jobs/{JOB_ID}/logs` for the sequence of `log_fn` messages leading up
   to the failure. The error will be either `"Parse error: ..."` (malformed
   input) or `"Computation error: ..."` (exception in the simulation pipeline).

4. **Worker exits 0 but no result message was published** — broker connection
   failed after `julia_main` started but before `subscribe_and_process!` could
   publish anything. The outer try/catch in `julia_main` would log `@error "Fatal
   error"` and return 1 in this case, so check the allocation logs in Nomad for
   exit code and stderr. If exit was 0, check whether the result topic simply has
   no subscriber retaining the message.

5. **Slow startup (30+ seconds)** — no sysimage was found. The runscript logs
   `WARNING: No sysimage at $SYSIMAGE — JIT compilation (slow startup)`. The
   worker will still function but Julia will JIT-compile all packages on first
   use. Ensure `SYSIMAGE_PATH` points to a valid `.so` on the GPU node's NFS
   mount, or rebuild the container with a sysimage baked in.

---

## What Is the Failure Behavior?

| Failure | Behavior |
|---|---|
| **`JOB_ID` not set** | `load_config` raises synchronously. `julia_main` catches it and exits 1. No MQTT connection is attempted. No result is published. |
| **Broker unreachable** | `Mosquitto.connect` is called without explicit retry logic in the worker. <!-- TODO: Confirm whether Mosquitto.jl raises immediately or after a timeout if the broker is unreachable. The source does not show explicit retry handling in subscribe_and_process!. Likely raises after the default Mosquitto connection timeout. --> The exception propagates to `julia_main`, which exits 1. No result is published. |
| **Malformed job JSON** | `parse_job` raises; caught by the inner try/catch in `process_job`. A `JobResult` with `success=false` and `error="Parse error: ..."` is published to the result topic. Worker exits 0. |
| **Diffusion crash (GPU OOM, NaN, etc.)** | Exception caught by the outer try/catch in `process_job`. `JobResult` with `success=false` and `error="Computation error: ..."` is published. Worker exits 0. |
| **Worker killed mid-job (SIGTERM, OOM kill)** | No result is published. Forge receives nothing on the result topic. The Nomad job definition sets `kill_timeout = "30s"` and `kill_signal = "SIGTERM"`, but the worker has no signal handler and no finalizer. Forge must apply its own timeout when waiting for a result. |
| **Divergence during simulation** | `@warn "Divergence detected"` is emitted but the simulation continues unconditionally for the full 250 iterations (see `docs/subsystems/physics/README.md`). A result is still published with `success=true`; the chain assignments may not be meaningful. |

---

## Related Documents

- `docs/messaging.md` — topic names, QoS levels, payload schemas, retain semantics
- `docs/datamodel.md` — `JobParams`, `JobResult`, `DiffusionResult`, `ChainAssignment` types
- `docs/development.md` — full env var table, local dev setup, Make targets
- `docs/subsystems/physics/README.md` — `diffuse!` algorithm, divergence behavior, convergence diagnostics
- `docs/subsystems/gpu-backend/README.md` — `diffuse_gpu!`, ROCm constraints, `select_backend`
- `docs/subsystems/chains/README.md` — `compute_pairwise_distances`, `extract_chains`, `build_chain_assignments`
- `ARCHITECTURE.md` — system-level topology and CPU vs GPU path selection
