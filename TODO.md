# TODO

## Sysimage build with AMDGPU

**Current state**: sysimage build is skipped in `singularity.def`. The worker
JIT-compiles on every cold start (~30s). Acceptable for now since this is a
batch job and startup time is not critical.

**Why it's skipped**: PackageCompiler uses Julia's bundled LLVM to compile the
sysimage. AMDGPU.jl injects AMD GCN bitcode (`amdgcn` intrinsics) into that
pipeline. Julia's generic LLVM can't handle GCN intrinsics and aborts with
`LLVM ERROR: Broken module found`. This happens even when AMDGPU is not in the
package list passed to `create_sysimage` — `using SemanticNBody` loads it
transitively. Installing ROCm on the build host does not help because the crash
is inside Julia's own LLVM, not the ROCm runtime.

**Proper solution**: build the sysimage on the GPU node where ROCm's LLVM is
present, then store it on NFS for the container to pick up at runtime.

Steps:
1. On the GPU node, with `/opt/rocm` available:
   ```bash
   singularity exec --bind /opt/rocm:/opt/rocm \
     /nfs/images/semantic-n-body/worker.sif \
     julia --project=/app /app/precompile_app.jl
   ```
   This runs PackageCompiler inside the already-built container but with ROCm
   bound in, so Julia's LLVM has access to the GCN backend.

2. Copy the resulting `sysimage.so` to NFS:
   ```bash
   cp sysimage.so /nfs/images/semantic-n-body/sysimage.so
   ```

3. The container runscript already checks `SYSIMAGE_PATH` and falls back
   gracefully if no sysimage is found — no container rebuild needed.
   Set in the Nomad job:
   ```hcl
   SYSIMAGE_PATH = "/nfs/images/semantic-n-body/sysimage.so"
   ```

4. Automate: add a post-deploy step to the Gitea workflow that dispatches a
   one-off Nomad job to rebuild the sysimage on the GPU node after each image
   publish. The sysimage job can write directly to `/nfs/images/semantic-n-body/`.

**Reference**: `precompile_app.jl` already has the correct `create_sysimage`
call with AMDGPU and KernelAbstractions excluded from the package list —
revisit whether they should be included once the GPU-node build is in place.
