# Sysimage Build

<!-- @tier: 2 -->
<!-- @parent: ARCHITECTURE.md -->
<!-- @source: precompile_app.jl, singularity.def, deploy/nomad/semantic-n-body.hcl -->
<!-- @see-also: docs/subsystems/deployment/, docs/subsystems/gpu-backend/ -->

## Overview

PackageCompiler's `create_sysimage` can compile the application into a `.so`
that Julia loads instead of JIT-compiling the package graph at startup,
cutting cold start from ~30 s to ~1 s. However, the build crashes inside the
container because AMDGPU.jl injects AMD GCN bitcode that Julia's bundled LLVM
cannot process. The sysimage build step is currently skipped entirely in
`singularity.def`; every worker allocation starts with JIT compilation. The
runtime runscript already handles the absent file gracefully and will use a
sysimage as soon as one is placed at `SYSIMAGE_PATH`.

---

## Status

| Item | State |
|---|---|
| Sysimage built into container image | No — skipped in `singularity.def %post` |
| Sysimage available at runtime | No — no file at `SYSIMAGE_PATH` by default |
| Execution mode | JIT compilation on every cold start |
| Cold-start duration | ~30 s |
| Cold-start with sysimage | ~1 s |
| `SYSIMAGE_PATH` configured in Nomad job | No — env var absent from current `semantic-n-body.hcl` |

The application runs correctly without a sysimage. Startup latency is the only
cost. For the current batch-job usage pattern (dispatched once per compute
request, runs to completion) the overhead is acceptable.

---

## Why It Crashes

PackageCompiler drives compilation using Julia's own bundled LLVM, not the
system LLVM or the ROCm LLVM. When `create_sysimage` processes the package
graph, `using SemanticNBody` loads AMDGPU.jl transitively (via
KernelAbstractions.jl). AMDGPU.jl injects `amdgcn` intrinsics — AMD GCN
bitcode — into the LLVM pipeline. Julia's generic LLVM does not include the
AMDGPU/GCN backend and aborts:

```
LLVM ERROR: Broken module found
```

Key non-obvious points:

- **Excluding AMDGPU from the package list does not help.** `create_sysimage`
  calls `using SemanticNBody` internally to trace precompile workloads. This
  loads AMDGPU transitively regardless of what is passed to `create_sysimage`.
- **Installing ROCm on the build host does not help.** The crash is inside
  Julia's own LLVM, which is a separate binary embedded in the Julia
  installation. It does not use the system or ROCm LLVM.
- The build therefore fails in any standard container build environment,
  including the `%post` section of `singularity.def`.

See `TODO.md` for the full diagnosis.

---

## Current Workaround

`precompile_app.jl` calls `create_sysimage` with `AMDGPU` and
`KernelAbstractions` excluded from the package list:

```julia
create_sysimage(
    [:SemanticNBody, :JSON3, :Mosquitto, :StructTypes];
    sysimage_path="sysimage.so",
    precompile_execution_file="test/runtests.jl",
    cpu_target="generic",
)
```

The comment in the script correctly notes that this still fails at build time
because `using SemanticNBody` loads AMDGPU transitively. As a result, the
sysimage build step is omitted from the `%post` section of `singularity.def`
entirely — there is no `julia ... precompile_app.jl` call in the container
build. The container ships without a sysimage.

At runtime, the `%runscript` checks `SYSIMAGE_PATH` (defaulting to
`/app/sysimage.so`) and falls back silently to JIT if the file is absent. See
[Runtime Fallback](#runtime-fallback) below.

---

## Proper Fix

Build the sysimage outside the container image build pipeline, on a GPU node
where `/opt/rocm` is available. With ROCm bind-mounted into the container,
Julia's internal LLVM gains access to the GCN backend and `create_sysimage`
completes successfully.

**Steps:**

1. Build the `.sif` normally (no sysimage step). This is the current CI
   process; no changes needed here.

2. On a GPU node that has ROCm installed, run `precompile_app.jl` inside the
   already-built container with ROCm bound in:

   ```bash
   singularity exec --bind /opt/rocm:/opt/rocm \
     <nfs-path>/worker.sif \
     julia --project=/app /app/precompile_app.jl
   ```

   This uses the same container image the workers run, ensuring version
   consistency. `precompile_app.jl` is already present at `/app/` inside the
   image (copied in the `%files` section of `singularity.def`).

3. Copy the resulting `sysimage.so` to NFS:

   ```bash
   cp sysimage.so <nfs-path>/sysimage.so
   ```

4. Set `SYSIMAGE_PATH` in the Nomad job (`deploy/nomad/semantic-n-body.hcl`):

   ```hcl
   SYSIMAGE_PATH = "<nfs-path>/sysimage.so"
   ```

   No container rebuild is needed; the runscript will pick up the file on the
   next dispatch.

5. **Automation (future).** Add a post-publish step to
   `.gitea/workflows/build.yml` that dispatches a one-off Nomad job. That job's
   sole task is to run `precompile_app.jl` on a GPU node (using the same
   `meta.gpu = "true"` and `meta.rocm = "true"` constraints as the worker job)
   and write the resulting `sysimage.so` to NFS. The step runs after the `.sif`
   is published and before the deployment step so that workers start with a
   fresh sysimage matching the new container.

   See `TODO.md` for the planned implementation.

**ROCm version consistency.** The sysimage is compiled against the ROCm version
present on the build node. If the worker nodes have a different ROCm version,
the sysimage may crash at startup (see [Failure Behavior](#what-is-the-failure-behavior)).
All GPU nodes should run the same ROCm version.

---

## Runtime Fallback

The `%runscript` in `singularity.def` handles a missing sysimage as follows:

```bash
SYSIMAGE="${SYSIMAGE_PATH:-/app/sysimage.so}"
SYSIMAGE_FLAG=""
if [ -f "$SYSIMAGE" ]; then
    SYSIMAGE_FLAG="--sysimage=$SYSIMAGE"
else
    echo "WARNING: No sysimage at $SYSIMAGE — JIT compilation (slow startup)"
fi

exec julia --project=/app $SYSIMAGE_FLAG \
    -e 'using SemanticNBody; exit(SemanticNBody.julia_main())'
```

- If `SYSIMAGE_PATH` is not set, it defaults to `/app/sysimage.so` (which does
  not exist in the current container build).
- If the file exists, `--sysimage=<path>` is appended to the Julia invocation.
- If the file is absent, the `WARNING` line is printed to stdout and Julia
  starts without the flag, triggering JIT compilation.
- The runscript always prints the resolved `SYSIMAGE` path in the startup
  summary block (`echo "  SYSIMAGE: $SYSIMAGE"`), so the Nomad allocation logs
  show which mode was chosen.

---

## How Do I Add X?

### A new package to precompile

Add the package symbol to the list passed to `create_sysimage` in
`precompile_app.jl`:

```julia
create_sysimage(
    [:SemanticNBody, :JSON3, :Mosquitto, :StructTypes, :MyNewPackage];
    ...
)
```

Do not add packages that have GPU codegen issues (AMDGPU, KernelAbstractions)
unless the GPU-node build path is confirmed working and the package is
explicitly tested. Re-run the GPU-node build (Proper Fix, step 2) to
regenerate the sysimage.

### A new precompile workload

`create_sysimage` is configured with
`precompile_execution_file="test/runtests.jl"`. PackageCompiler executes this
file during the build and records every method called, using the trace to drive
ahead-of-time compilation. To expand coverage, add callsites to
`test/runtests.jl` that exercise the new code paths. Alternatively, create a
dedicated precompile script and update the `precompile_execution_file` argument
in `precompile_app.jl`.

### Automated sysimage rebuild after each container publish

Add a post-publish job to `.gitea/workflows/build.yml` that dispatches a
one-off Nomad parameterized job. That job should:

1. Run on a node with `meta.gpu = "true"` and `meta.rocm = "true"`.
2. Execute `singularity exec --bind /opt/rocm:/opt/rocm <nfs-path>/worker.sif julia --project=/app /app/precompile_app.jl`.
3. Write the output `sysimage.so` to NFS.
4. Fail the CI step if the build job exits non-zero.

This ensures the sysimage is always fresh and version-matched to the container
after each publish.

---

## How Do I Diagnose Problems?

**1. Cold start is still ~30 s after setting `SYSIMAGE_PATH`.**

The sysimage file is missing or not readable by the worker process. Read the
Nomad allocation stdout. The runscript emits `WARNING: No sysimage at <path>`
when it falls back to JIT. Verify the path in the env var matches the actual
file location on NFS and that the GPU node has the NFS share mounted.

**2. PackageCompiler crash: `LLVM ERROR: Broken module found` with `amdgcn` in the stack.**

This is the documented incompatibility. The build must be run on a GPU node
with ROCm bind-mounted, following the Proper Fix steps above. Running the build
inside a standard container or on a host without ROCm will always fail.

**3. Sysimage was built successfully on the GPU node but crashes workers on a
different runtime node: `ERROR: Julia version mismatch` or similar fatal at
startup.**

The sysimage was compiled against a different Julia version or ROCm version
than what is present on the runtime node. Rebuild the sysimage on a node
running the same ROCm version as the worker nodes, using the same `.sif`.

**4. After a container image rebuild, workers start slowly again despite a
sysimage on NFS.**

A new container image contains a new Julia version or new package versions.
The existing sysimage is stale. Re-run the GPU-node sysimage build against the
new `.sif` and overwrite `<nfs-path>/sysimage.so`.

---

## What Is the Failure Behavior?

| Scenario | Behavior | Observable signal |
|---|---|---|
| Sysimage file absent at `SYSIMAGE_PATH` | Runscript falls back to JIT; cold start ~30 s; application runs correctly | `WARNING: No sysimage at ...` in container stdout; no error exit |
| Sysimage present but corrupt or version-mismatched | Julia raises a fatal error at startup; worker process exits non-zero | Nomad alloc marked failed; Julia error message in allocation stderr |
| Sysimage build crashes (`precompile_app.jl` exits non-zero) | No sysimage is written; whatever invoked the build sees the non-zero exit | Build step fails; runtime continues with JIT on next dispatch |
| ROCm version drift between build node and runtime node | Julia may crash on sysimage load (version mismatch) or produce incorrect results silently | Same as corrupt sysimage if crash occurs; otherwise silent |

The most important property is that a missing sysimage is **silent and
non-fatal**: the worker proceeds, the job completes, and the only signal is a
single `WARNING` line in stdout. If startup latency unexpectedly increases,
check that line first.

---

## Key Files & Entry Points

| File | Role |
|---|---|
| `precompile_app.jl` | `create_sysimage` invocation; defines which packages and precompile workloads are included |
| `singularity.def` — `%post` | Container build; sysimage build is **not** invoked here |
| `singularity.def` — `%runscript` | Checks `SYSIMAGE_PATH`; appends `--sysimage` flag or warns and falls back to JIT |
| `deploy/nomad/semantic-n-body.hcl` | Nomad job spec; `SYSIMAGE_PATH` env var would be set here when a sysimage is available |
| `TODO.md` | Canonical narrative for the LLVM incompatibility and planned fix |

---

## Related Documents

- `TODO.md` — full diagnosis of the LLVM incompatibility and planned automation
- `ARCHITECTURE.md` — system overview; §6 (Known Constraints) covers the
  sysimage limitation and its performance implications
- `docs/subsystems/gpu-backend/README.md` — AMDGPU.jl and KernelAbstractions
  details; explains why AMDGPU loads transitively
- `docs/subsystems/deployment/README.md` — how the container image and NFS
  assets are published <!-- TODO: create deployment subsystem doc -->
- `docs/development.md` — local setup and container build instructions
