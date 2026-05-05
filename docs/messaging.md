# Messaging Protocol

<!-- @tier: 1 -->
<!-- @see-also: docs/development.md, docs/datamodel.md -->

## Overview

The semantic-n-body worker is a one-shot [Mosquitto.jl](https://github.com/denglerchr/Mosquitto.jl) MQTT client. On startup it connects to the configured broker, subscribes to a single job-specific params topic, and blocks until a message arrives. Once the params message is received the worker publishes a `processing` status update, runs the N-body diffusion computation, then publishes the result and a final `completed` or `error` status before disconnecting and exiting. Each worker instance handles exactly one job.

## Topic Schema

All topics are scoped to a single job via `{JOB_ID}`, which is supplied through the `JOB_ID` environment variable.

| Topic | Direction | QoS | Payload | When sent |
|---|---|---|---|---|
| `compute/jobs/{JOB_ID}/params` | Subscribe | 1 | Job JSON (`JobParams`) | Dispatch — published by Forge before worker starts |
| `compute/jobs/{JOB_ID}/result` | Publish | 1 | Result JSON (`JobResult`) | After diffusion and chain extraction complete |
| `compute/jobs/{JOB_ID}/status` | Publish | 0 | Status JSON (`{job_id, worker_id, status, timestamp}`) | On transition to `processing`, `completed`, or `error` |
| `compute/jobs/{JOB_ID}/logs` | Publish | 0 | Log JSON (`{job_id, level, message, timestamp}`) | Structured log events emitted during processing |

Topic strings and QoS levels are defined in `src/mqtt.jl` (`subscribe_and_process!`).

## Quality of Service

**QoS 1 — params and result**

The params topic is subscribed at QoS 1 so the broker retransmits the message if the initial delivery is not acknowledged (e.g. the worker connects but the ACK is lost in transit). Without at-least-once delivery the worker could miss the single message it was spawned to process.

The result topic is published at QoS 1 for the same durability reason: the computed result must reach the broker even if the first publish attempt is not acknowledged. Because the worker exits immediately after publishing, there is no opportunity to retry a lost QoS 0 message.

**QoS 0 — status and logs**

Status transitions and log events are best-effort observability signals. A missed status update or log line does not affect correctness. Using QoS 0 avoids the overhead of acknowledgement round-trips for high-frequency log messages during computation.

## Message Flow

```mermaid
sequenceDiagram
    participant F as Forge
    participant B as MQTT Broker
    participant W as Worker

    F->>B: PUBLISH compute/jobs/{JOB_ID}/params (retained, QoS 1)
    Note over F,B: Forge publishes before worker starts
    F->>W: Nomad dispatches worker job

    W->>B: CONNECT (username/password or anonymous)
    W->>B: SUBSCRIBE compute/jobs/{JOB_ID}/params (QoS 1)
    B-->>W: DELIVER retained params message
    W->>B: PUBLISH .../status "processing" (QoS 0)

    Note over W: diffuse! / diffuse_gpu!<br/>extract_chains
    Note over W: build_chain_assignments

    W->>B: PUBLISH .../result (QoS 1)
    W->>B: PUBLISH .../status "completed" or "error" (QoS 0)
    W->>B: DISCONNECT
    Note over W: Worker exits (return 0 or 1)
```

Log messages (`PUBLISH .../logs`) are emitted throughout the processing phase and are omitted from the diagram for clarity.

## Wire Formats

All payloads are UTF-8 encoded JSON. See `docs/datamodel.md` for full type definitions.

### params — inbound (`JobParams`)

```json
{
  "job_id": "job-abc123",
  "anchors": [
    {
      "id": "anchor-1",
      "timestamp": 1714000000,
      "location": "helsinki-downtown",
      "embedding": [0.12, -0.34, 0.56, "... (128 floats total)"]
    },
    {
      "id": "anchor-2",
      "timestamp": 1714000120,
      "location": "helsinki-downtown",
      "embedding": [0.09, 0.41, -0.22, "..."]
    }
  ]
}
```

`embedding` is a 128-element `Float64` array. Field order is not significant.

### result — outbound (`JobResult`, success)

```json
{
  "job_id": "job-abc123",
  "success": true,
  "result": {
    "anchors": 2,
    "chains": 1,
    "iterations": 250,
    "convergence": 0.000421,
    "chain_assignments": [
      {
        "chain_id": 0,
        "anchor_ids": ["anchor-1", "anchor-2"]
      }
    ]
  },
  "worker_id": "worker-550e8400-e29b-41d4-a716-446655440000",
  "timestamp": "2026-05-05T12:00:00.000Z"
}
```

On success the `error` field is omitted entirely (`StructTypes.omitempties` in `src/serialization.jl`).

### result — outbound (`JobResult`, failure)

```json
{
  "job_id": "job-abc123",
  "success": false,
  "error": "Parse error: ...",
  "worker_id": "worker-550e8400-e29b-41d4-a716-446655440000",
  "timestamp": "2026-05-05T12:00:00.000Z"
}
```

On failure the `result` field is omitted.

### status — outbound

```json
{
  "job_id": "job-abc123",
  "worker_id": "worker-550e8400-e29b-41d4-a716-446655440000",
  "status": "processing",
  "timestamp": "2026-05-05T12:00:00.000Z"
}
```

`status` is one of `"processing"`, `"completed"`, or `"error"`. Timestamp is UTC ISO-8601 with milliseconds.

### logs — outbound

```json
{
  "job_id": "job-abc123",
  "level": "info",
  "message": "Diffusion completed: 250 iterations, convergence=0.000421",
  "timestamp": "2026-05-05T12:00:01.234Z"
}
```

`level` values observed in practice: `"info"`, `"error"`. Emitted via the `log_fn` closure passed from `subscribe_and_process!` into `process_job`.

## Retained Messages

The params message is expected to be published by Forge as a retained message before the worker is dispatched. This is the mechanism that allows the worker to subscribe after the message was sent and still receive it immediately — the broker holds the last retained message for the topic and delivers it on subscription.

The worker-side code (`src/mqtt.jl`) does not verify or enforce retention; it simply subscribes and waits. If Forge publishes without the retained flag, the worker will only receive the message if it happens to be subscribed at the exact moment Forge publishes — which is a race condition given the Nomad dispatch latency. See [Failure Modes](#failure-modes) for what happens if no message arrives.

<!-- TODO: confirm with Forge implementation that RETAIN=true is set on params publish -->

## Authentication

Authentication is configured via environment variables read in `src/config.jl`:

| Variable | Required | Description |
|---|---|---|
| `MQTT_BROKER` | No — defaults to `tcp://localhost:1883` | Broker URL. Only `tcp://` scheme is parsed by `parse_broker_url`; no TLS handling is implemented in the current code. |
| `MQTT_USER` | No | MQTT username. If absent, an empty string is passed to `Mosquitto.connect`. |
| `MQTT_PASSWORD` | No | MQTT password. If absent, an empty string is passed to `Mosquitto.connect`. |
| `JOB_ID` | Yes | Scopes all topic paths. Worker exits with a runtime error if absent. |
| `WORKER_ID` | No — defaults to `worker-<uuid4>` | Identifies the worker in status and result payloads. Also used as the Mosquitto client ID. |

When both `MQTT_USER` and `MQTT_PASSWORD` are absent the broker receives empty-string credentials, which most brokers treat as an anonymous connection. See `docs/development.md` for environment variable setup.

<!-- TODO: confirm TLS broker URL support — parse_broker_url only strips tcp:// and does not handle tls:// or ssl:// schemes -->

## Failure Modes

**Broker unreachable at startup**

`Mosquitto.connect` is called once with no retry logic in `subscribe_and_process!`. If the broker is unreachable the call raises an exception. This propagates to `julia_main`'s outer `catch` block, which logs the error and returns exit code 1. Nomad's job restart policy governs whether the worker is retried.

**Malformed job JSON**

`parse_job` is wrapped in a `try/catch` inside `process_job` (`src/app.jl`). A JSON parse failure returns a `JobResult` with `success=false` and an error string of the form `"Parse error: ..."`. This result is published to the result topic at QoS 1 and a final `"error"` status is published before the worker exits cleanly (exit code 0 from `julia_main`).

**Computation error**

Any exception thrown during diffusion or chain extraction is caught by the second `try/catch` in `process_job`. The behavior is the same as malformed JSON: an error `JobResult` is published and the worker exits cleanly.

**No params message arrives**

The worker spins in `while message === nothing` calling `Mosquitto.loop` with a 500 ms timeout, indefinitely. There is no timeout or deadline. If the params message was not published as retained and no new message is published, the worker hangs until the Nomad job is killed by its deadline or stopped manually.

**Worker exits before result is published**

Because the result is published at QoS 1, the broker acknowledges receipt before the worker proceeds to publish the final status and disconnect. If the worker process is killed after publishing the result but before disconnecting, the result message is already durably held by the broker (assuming a persistent session or broker-side persistence). If the worker is killed before the QoS 1 handshake completes, the result is lost. This is a known limitation of the one-shot design.

## Related Documents

- `docs/datamodel.md` — full Julia struct definitions for `Anchor`, `JobResult`, `DiffusionResult`, `ChainAssignment`, and `JobParams`
- `docs/development.md` — environment variable setup and local broker configuration
