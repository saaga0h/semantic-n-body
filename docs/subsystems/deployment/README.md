# Deployment Infrastructure

<!-- @tier: 2 -->
<!-- @parent: ARCHITECTURE.md -->
<!-- @source: singularity.def, deploy/build.sh, deploy/nomad/semantic-n-body.hcl, .gitea/workflows/build.yml -->
<!-- @see-also: docs/subsystems/sysimage/, docs/subsystems/worker/, docs/messaging.md -->

## Overview

Every push to `main` triggers a Gitea CI pipeline that builds a Singularity image
(`worker.sif`) from `singularity.def` and publishes it to a shared NFS path. The
pipeline then re-registers the parameterized Nomad batch job. At runtime, Forge
dispatches the Nomad job with a `job_id` parameter for each compute request; Nomad
schedules a single allocation on a GPU+ROCm node, which runs `singularity run`
directly against the `.sif` on NFS. The worker reads `JOB_ID` and MQTT credentials
from its environment, connects to the broker, performs the simulation, publishes
results, and exits. The job is one-shot: no retries, no rescheduling.

---

## Key Files & Entry Points

| File | Role |
|---|---|
| `singularity.def` | Production container definition — base image, system packages, Julia deps, tests, runscript |
| `Dockerfile` | Local-dev image (Docker); not used in production |
| `deploy/build.sh` | Manual build-and-publish script; mirrors what the CI pipeline does |
| `deploy/nomad/semantic-n-body.hcl` | Nomad parameterized batch job definition |
| `.gitea/workflows/build.yml` | Gitea Actions pipeline: build → publish → register |

---

## Container (Singularity)

### Base image

`singularity.def` bootstraps from Docker with `From: julia:1.12.5`. The resulting
`.sif` therefore ships Julia 1.12.5 and the Debian layer underneath it.

### `%post` build steps

1. `apt-get install` — system runtime dependencies: `gcc`, `g++`, `libc-dev`,
   `libmosquitto-dev`, `libxml2`, `libelf1`, `libdrm2`, `libdrm-amdgpu1`,
   `libnuma1`. These cover both the MQTT C library and the minimal AMD GPU userland
   needed at runtime.

2. `Pkg.instantiate(); Pkg.precompile()` — resolves `Manifest.toml` and
   precompiles all Julia dependencies into `JULIA_DEPOT_PATH=/opt/julia-depot`.

3. Test execution — `julia --project=. test/runtests.jl` runs as part of the build.
   A build failure here aborts the `.sif` creation.

4. Verification — `using SemanticNBody; println("Package load OK")` confirms the
   package is loadable before the image is finalized.

5. Sysimage build — **intentionally skipped**. PackageCompiler cannot build a
   sysimage in this environment because AMDGPU.jl injects GCN bitcode that Julia's
   bundled LLVM cannot process. The worker JIT-compiles on each cold start (~30 s).
   See `TODO.md` and `docs/subsystems/sysimage/` for the workaround path (build on
   GPU node, store on NFS).

### `%environment`

The following variables are set in every container invocation:

| Variable | Value |
|---|---|
| `JULIA_PROJECT` | `/app` |
| `JULIA_DEPOT_PATH` | `/opt/julia-depot` |
| `ROCM_PATH` | `/opt/rocm` |
| `LD_LIBRARY_PATH` | `/opt/rocm/lib:/opt/rocm/lib64:$LD_LIBRARY_PATH` |

`/opt/rocm` is bind-mounted from the host at runtime (`--bind /opt/rocm:/opt/rocm`
in the Nomad job config). The container provides the mount point; the ROCm
installation lives on the host node.

### `%runscript`

The runscript validates that `MQTT_BROKER`, `MQTT_USER`, `MQTT_PASSWORD`, and
`JOB_ID` are all set, then constructs the Julia invocation:

```
exec julia --project=/app [--sysimage=<path>] \
    -e 'using SemanticNBody; exit(SemanticNBody.julia_main())'
```

Sysimage fallback logic: if `SYSIMAGE_PATH` is set and the file exists at that
path the `--sysimage=` flag is passed to Julia, enabling pre-compiled startup. If
the path is unset or the file is absent, a warning is printed and Julia starts
without a sysimage (full JIT). The container-internal default path is
`/app/sysimage.so`, which is not built into the container (see above). The
production Nomad job can set `SYSIMAGE_PATH=/nfs/images/semantic-n-body/sysimage.so`
once a sysimage has been manually built and stored on NFS.

### Manual build invocation

```bash
singularity build --fakeroot worker.sif singularity.def
```

The CI pipeline uses `--fakeroot` (no root required on the Gitea runner). Build
scratch must be on local disk — NFS `xattr` support breaks fakeroot unpacking.
The pipeline sets `SINGULARITY_TMPDIR` to `/var/tmp/singularity-build-$$` for
this reason.

---

## Job (Nomad)

`deploy/nomad/semantic-n-body.hcl` defines a parameterized batch job.

### Type and dispatch

```
type = "batch"

parameterized {
  meta_required = ["job_id"]
}
```

Forge dispatches the job via the Nomad API, passing `job_id` as dispatch metadata.
Inside the container the value is available as the environment variable
`NOMAD_META_job_id`, which the Nomad task block maps to `JOB_ID`.

### Scheduling constraints

The job only schedules on nodes that carry both of these client metadata values:

| Attribute | Required value |
|---|---|
| `meta.gpu` | `true` |
| `meta.rocm` | `true` |

If no such node is available the dispatch stays in `pending` indefinitely. See
[Failure Behavior](#what-is-the-failure-behavior) below.

### Driver

`raw_exec` — Nomad runs Singularity directly on the host, without a container
runtime sandbox around it:

```hcl
config {
  command = "/usr/local/bin/singularity"
  args    = [
    "run",
    "--bind", "/opt/rocm:/opt/rocm",
    "/nfs/images/semantic-n-body/worker.sif",
  ]
}
```

The `.sif` is read from the NFS mount on the GPU node. There is no HTTP artifact
download step.

### Environment variables

Non-secret variables set in the `env {}` block:

| Variable | Source / Value |
|---|---|
| `JOB_ID` | `${NOMAD_META_job_id}` — the dispatch parameter |
| `WORKER_ID` | `nomad-${NOMAD_ALLOC_ID}` |
| `USE_GPU` | `true` |
| `JULIA_NUM_THREADS` | `1` |
| `ROCM_PATH` | `/opt/rocm` |

MQTT credentials (`MQTT_BROKER`, `MQTT_USER`, `MQTT_PASSWORD`) are injected via
the Vault template (see [Secrets](#secrets-vault) below).

### Resources

```hcl
resources {
  cpu    = 4000   # MHz
  memory = 4096   # MiB

  device "amd/gpu" {
    count = 1
  }
}
```

Requesting `amd/gpu` count 1 requires the Nomad client device plugin for AMD GPUs
to be configured on the target node.

### Restart and reschedule

```hcl
restart {
  attempts = 0
  mode     = "fail"
}

reschedule {
  attempts  = 0
  unlimited = false
}
```

One-shot semantics: no retries, no rescheduling. If the allocation fails, the
dispatch is done. Forge is responsible for detecting failure via the result MQTT
topic or a dispatch timeout.

### `kill_timeout`

`kill_timeout = "30s"` with `kill_signal = "SIGTERM"`. When Nomad stops an
allocation it sends `SIGTERM` and waits 30 seconds before escalating to `SIGKILL`.
In-flight jobs that receive `SIGTERM` have 30 seconds to publish a result and
exit cleanly. The Julia process does not currently install a SIGTERM handler, so
30 s may not be sufficient for a gracefully terminated long-running simulation to
publish a partial result.

### Log retention

```hcl
logs {
  max_files     = 3
  max_file_size = 10  # MiB
}
```

---

## Secrets (Vault)

The task block references the `forge` Vault policy:

```hcl
vault {
  policies = ["forge"]
}
```

Nomad renders a `template` block that reads from `secret/data/nomad/forge` and
writes the values into the task environment:

```
{{ with secret "secret/data/nomad/forge" }}
MQTT_BROKER={{ .Data.data.MQTT_BROKER }}
MQTT_USER={{ .Data.data.MQTT_USER }}
MQTT_PASSWORD={{ .Data.data.MQTT_PASSWORD }}
{{ end }}
```

`destination = "secrets/env"` with `env = true` means Nomad injects these as
environment variables directly into the task process.

**Rotation**: rotating the Vault secret does not automatically re-render the
template for already-running allocations. A rotation takes effect on the next
dispatch (new allocation = fresh template render). If the Vault server is
unreachable or the `forge` policy has been revoked, template rendering fails and
the allocation fails before the worker starts.

<!-- TODO: confirm whether the forge policy uses a static KV secret or a dynamic
secret with a TTL; if dynamic, rotation semantics differ. -->

---

## CI/CD (Gitea)

The pipeline is defined in `.gitea/workflows/build.yml`.

**Trigger**: push to the `main` branch.

**Runner**: self-hosted runner with the label `packer`. This runner must have
Singularity on `PATH`, `sudo` available or `--fakeroot` working, and both
`/nfs/images` and `/nfs/cache` mounted.

**Steps**:

1. **Checkout** — `actions/checkout@v3` fetches the repository at the pushed
   commit.

2. **Build Singularity image** — runs `singularity build --fakeroot worker.sif
   singularity.def` with `SINGULARITY_TMPDIR` pointed at local disk to avoid NFS
   `xattr` issues. Build scratch is cleaned up after the build.

3. **Publish artifact** — moves `worker.sif` to `/nfs/images/semantic-n-body/` and
   writes a `manifest.json` alongside it containing `git_commit` and `built_at`.

4. **Register Nomad job** — runs `nomad job run deploy/nomad/semantic-n-body.hcl`
   with `NOMAD_ADDR` injected from Gitea repository variables. This updates the
   job definition in the Nomad cluster; it does not dispatch a new allocation.

**Authentication**: `NOMAD_ADDR` is a repository-level Gitea variable. A
`NOMAD_TOKEN` must also be available to the runner (via runner environment or a
Gitea secret) for the `nomad job run` call to succeed against a secured Nomad
cluster.

---

## Artifact Storage (NFS)

| Path | Contents |
|---|---|
| `/nfs/images/semantic-n-body/worker.sif` | Production Singularity image; overwritten on each CI run |
| `/nfs/images/semantic-n-body/manifest.json` | Build metadata: `git_commit`, `built_at`, (from `deploy/build.sh`) `size_mb` |
| `/nfs/images/semantic-n-body/sysimage.so` | Optional; not built by CI; built manually on the GPU node (see `TODO.md`) |

NFS is used instead of a container registry or HTTP artifact server because
Singularity images are large and the `raw_exec` driver runs the `.sif` directly
from the filesystem path specified in the Nomad job config. Mounting NFS on the
GPU node allows Nomad to start the job without a per-dispatch download.

`/nfs/cache` is a build-time scratch area used during CI and by `deploy/build.sh`.
It is not read at runtime.

---

## How Do I Add X?

### A new environment variable to the job

For a non-secret variable, add it to the `env {}` block in
`deploy/nomad/semantic-n-body.hcl` and re-register:

```bash
nomad job run deploy/nomad/semantic-n-body.hcl
```

For a secret variable, add a new field to the `secret/data/nomad/forge` KV entry
in Vault, then extend the `template { data = ... }` block with a new
`KEY={{ .Data.data.KEY }}` line. Re-register the job so the template picks up
the new field on the next dispatch.

### A new node constraint

Add a `constraint {}` block to `deploy/nomad/semantic-n-body.hcl`. Before
re-registering, verify that at least one node carries the required metadata:

```bash
nomad node status -verbose <node-id>
```

Re-register after confirming:

```bash
nomad job run deploy/nomad/semantic-n-body.hcl
```

### A new build step in the CI pipeline

Edit `.gitea/workflows/build.yml`. Step ordering is significant: the build step
must complete before the publish step (the `.sif` must exist at
`/nfs/images/semantic-n-body/worker.sif`), and the Nomad registration step must
run after publish (Nomad pulls the `.sif` from NFS at dispatch time, not at
registration time, so this is a soft ordering requirement — but publish before
register is the correct sequence for atomic updates).

### A new container dependency

Add the package to the `apt-get install` list in the `%post` block of
`singularity.def`, or add a Julia package to `Project.toml`/`Manifest.toml`.
The change takes effect on the next push to `main` (CI rebuild). For an
out-of-band test, use `deploy/build.sh` on a machine with Singularity and NFS
access.

---

## How Do I Diagnose Problems?

1. **Job not registered**: `nomad job status semantic-n-body` — if the job is
   absent, the CI pipeline's `nomad job run` step failed. Check the Gitea workflow
   run logs.

2. **Dispatched but no allocations appear**: run
   `nomad job dispatch -meta job_id=<uuid> semantic-n-body` and inspect the
   output for constraint failure messages. The most common cause is no node with
   both `meta.gpu=true` and `meta.rocm=true` being available or having enough
   free `amd/gpu` devices.

3. **Allocation starts then the worker exits non-zero**: retrieve the task logs:
   ```bash
   nomad alloc logs <alloc-id>
   ```
   Look for the required-variable validation block at the top of the runscript —
   if `MQTT_BROKER`, `MQTT_USER`, `MQTT_PASSWORD`, or `JOB_ID` is empty the
   runscript exits before Julia starts. If variables are present, check for Julia
   package load errors or broker connection failures.

4. **Vault template render fails**: `nomad alloc status <alloc-id>` shows template
   errors in the allocation events. Verify the `forge` policy still grants read
   access to `secret/data/nomad/forge` on the Vault server, and that the Vault
   server is reachable from the Nomad client.

5. **`worker.sif` not found at runtime**: the Singularity invocation will fail
   immediately with a file-not-found error visible in `nomad alloc logs`. Either
   the CI publish step failed (check `manifest.json` was updated), or the NFS
   share is not mounted on the GPU node. Check NFS health on the node and re-run
   the Gitea workflow to republish.

6. **Slow startup (~30 s before first MQTT message)**: this is expected JIT
   compilation time when no sysimage is present. See `TODO.md` and
   `docs/subsystems/sysimage/` for how to build and install a sysimage.

---

## What Is the Failure Behavior?

**Constraint mismatch — no eligible node**: the dispatched allocation remains in
`pending` indefinitely. Nomad will not error or time out on its own. Forge must
implement a dispatch timeout on its side and treat a non-started job as a failure.

**Worker crash mid-job**: the Julia process publishes an error result to the MQTT
result topic and exits 0 (by convention — see `docs/subsystems/worker/`). Nomad
records the allocation as successful. Forge must subscribe to the result topic and
interpret an error payload as a failure rather than relying on the Nomad job
status.

**Worker OOM (no memory hard limit under `raw_exec`)**: the `raw_exec` driver does
not enforce the `memory = 4096` reservation as a hard cgroup limit by default. If
the process exceeds available system memory the kernel OOM-killer terminates the
Julia process. No result is published. Forge times out waiting for a result.

**NFS unavailable at allocation start**: Singularity cannot read `worker.sif`.
The allocation fails immediately; `nomad alloc logs` shows the Singularity error.
Re-mounting NFS on the GPU node and re-dispatching is required.

**Vault unreachable or policy revoked**: the template render fails before the
worker process starts. The allocation status shows template errors. The Vault
server must be reachable and the `forge` policy intact for any dispatch to
succeed.

**`kill_timeout` exceeded during stop**: if Nomad stops an allocation (e.g.
operator drain) and the Julia process does not exit within 30 seconds of receiving
`SIGTERM`, Nomad sends `SIGKILL`. A killed worker will not publish a result. Forge
times out.

---

## Related Documents

- `TODO.md` — sysimage build workaround (AMDGPU + Julia LLVM incompatibility,
  manual GPU-node build steps)
- [docs/subsystems/sysimage/README.md](../sysimage/README.md) — sysimage subsystem detail
- `docs/subsystems/worker/` — what runs inside the container: MQTT protocol
  handling, simulation dispatch, result publishing
- `docs/messaging.md` — MQTT topic layout, message schemas, delivery guarantees
- `ARCHITECTURE.md` — system-level overview and component relationships
