#!/bin/bash
# Semantic N-Body Worker — Build Script
#
# Builds the Singularity image and optionally a standalone sysimage.
# Designed to run on a Packer build VM or any machine with Singularity installed.
#
# Required environment variables:
#   VERSION       - Version tag (e.g., v0.1.0)
#   NFS_BASE      - NFS mount point (e.g., /nfs/gpu-compute)
#
# Optional environment variables:
#   BUILD_SYSIMAGE - Build sysimage separately for NFS (default: true)
#   GIT_COMMIT     - Git commit hash (auto-detected if in a git repo)

set -euo pipefail

WORKER_NAME="semantic-n-body"

echo "================================================"
echo "Semantic N-Body Worker Build"
echo "================================================"
echo "Version: $VERSION"
echo "NFS base: $NFS_BASE"
echo ""

# Validate NFS is mounted
if [ ! -d "$NFS_BASE" ]; then
    echo "ERROR: NFS not mounted at $NFS_BASE"
    exit 1
fi

# Validate we can find singularity.def
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

if [ ! -f "$REPO_DIR/singularity.def" ]; then
    echo "ERROR: singularity.def not found at $REPO_DIR/singularity.def"
    exit 1
fi

cd "$REPO_DIR"

# Record git commit
GIT_COMMIT="${GIT_COMMIT:-$(git rev-parse HEAD 2>/dev/null || echo 'unknown')}"
echo "Git commit: $GIT_COMMIT"
echo ""

# Setup artifact directory
ARTIFACT_DIR="$NFS_BASE/workers/$WORKER_NAME/$VERSION"
mkdir -p "$ARTIFACT_DIR"

# Build Singularity image
echo "=== Building Singularity image ==="

# Use disk-based temp to avoid tmpfs space issues
export SINGULARITY_TMPDIR="/var/tmp/singularity-$$"
mkdir -p "$SINGULARITY_TMPDIR"

SIF_PATH="$ARTIFACT_DIR/worker.sif"

if command -v sudo >/dev/null 2>&1; then
    sudo -E SINGULARITY_TMPDIR="$SINGULARITY_TMPDIR" singularity build "$SIF_PATH" singularity.def
else
    singularity build "$SIF_PATH" singularity.def
fi

rm -rf "$SINGULARITY_TMPDIR"

if [ ! -f "$SIF_PATH" ]; then
    echo "ERROR: Singularity build failed"
    exit 1
fi

SIZE=$(du -h "$SIF_PATH" | cut -f1)
echo "Singularity image: $SIZE"
echo ""

# Optionally build sysimage separately (for NFS sharing across nodes)
if [ "${BUILD_SYSIMAGE:-true}" = "true" ]; then
    echo "=== Building standalone sysimage for NFS ==="

    SYSIMAGE_PATH="$ARTIFACT_DIR/sysimage.so"

    # Run precompile inside the container, output to artifact dir
    if command -v sudo >/dev/null 2>&1; then
        sudo singularity exec --bind "$ARTIFACT_DIR:/output" "$SIF_PATH" \
            julia --project=/app -e '
                using Pkg; Pkg.add("PackageCompiler")
                using PackageCompiler
                create_sysimage(:SemanticNBody;
                    sysimage_path="/output/sysimage.so",
                    precompile_execution_file="/app/test/runtests.jl",
                    cpu_target="generic")
                println("Sysimage built at /output/sysimage.so")
            '
    else
        singularity exec --bind "$ARTIFACT_DIR:/output" "$SIF_PATH" \
            julia --project=/app -e '
                using Pkg; Pkg.add("PackageCompiler")
                using PackageCompiler
                create_sysimage(:SemanticNBody;
                    sysimage_path="/output/sysimage.so",
                    precompile_execution_file="/app/test/runtests.jl",
                    cpu_target="generic")
                println("Sysimage built at /output/sysimage.so")
            '
    fi

    if [ -f "$SYSIMAGE_PATH" ]; then
        SYSIMAGE_SIZE=$(du -h "$SYSIMAGE_PATH" | cut -f1)
        echo "Sysimage: $SYSIMAGE_SIZE"
    else
        echo "WARNING: Sysimage build failed (container still works with built-in sysimage)"
    fi
    echo ""
fi

# Create manifest
cat > "$ARTIFACT_DIR/manifest.json" <<EOF
{
  "worker": "$WORKER_NAME",
  "version": "$VERSION",
  "built_at": "$(date -u +%Y-%m-%dT%H:%M:%SZ)",
  "git_commit": "$GIT_COMMIT",
  "artifacts": {
    "singularity": $([ -f "$ARTIFACT_DIR/worker.sif" ] && echo true || echo false),
    "sysimage": $([ -f "$ARTIFACT_DIR/sysimage.so" ] && echo true || echo false)
  },
  "sizes": {
    "singularity_mb": $([ -f "$ARTIFACT_DIR/worker.sif" ] && du -m "$ARTIFACT_DIR/worker.sif" | cut -f1 || echo 0),
    "sysimage_mb": $([ -f "$ARTIFACT_DIR/sysimage.so" ] && du -m "$ARTIFACT_DIR/sysimage.so" | cut -f1 || echo 0)
  }
}
EOF

# Update latest symlink
ln -sfn "$VERSION" "$NFS_BASE/workers/$WORKER_NAME/latest"

echo "=== Build complete ==="
ls -lh "$ARTIFACT_DIR"
cat "$ARTIFACT_DIR/manifest.json"
