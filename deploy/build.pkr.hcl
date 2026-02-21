# Semantic N-Body Worker — Packer Build Template
#
# Builds the Singularity image and sysimage, stores on NFS.
#
# Usage:
#   packer build \
#     -var="version=v0.1.0" \
#     -var="mqtt_broker=tcp://mqtt:1883" \
#     deploy/build.pkr.hcl

packer {
  required_version = ">= 1.8.0"
}

variable "version" {
  type        = string
  description = "Version tag (e.g., v0.1.0)"
}

variable "git_repo" {
  type        = string
  default     = "https://git.home.federation.fi/lavernea/semantic-n-body.git"
  description = "Git repository URL"
}

variable "git_branch" {
  type        = string
  default     = "main"
  description = "Git branch to build from"
}

variable "nfs_base" {
  type        = string
  default     = "/nfs/gpu-compute"
  description = "NFS mount point for artifacts"
}

variable "build_sysimage" {
  type        = bool
  default     = true
  description = "Build standalone sysimage for NFS (separate from container)"
}

# Local builder — runs on the Packer VM itself
source "null" "local" {
  communicator = "none"
}

build {
  sources = ["source.null.local"]

  # Validate environment
  provisioner "shell-local" {
    inline = [
      "echo '=== Building semantic-n-body version ${var.version} ==='",
      "echo 'Git repo: ${var.git_repo}'",
      "echo 'NFS base: ${var.nfs_base}'",
      "",
      "# Validate NFS is mounted",
      "if [ ! -d ${var.nfs_base} ]; then",
      "  echo 'ERROR: NFS not mounted at ${var.nfs_base}'",
      "  exit 1",
      "fi",
      "",
      "# Check required tools",
      "command -v git >/dev/null 2>&1 || { echo 'ERROR: git not installed'; exit 1; }",
      "command -v singularity >/dev/null 2>&1 || command -v apptainer >/dev/null 2>&1 || { echo 'ERROR: singularity/apptainer not installed'; exit 1; }",
      "",
      "echo 'Validation passed'"
    ]
  }

  # Clone and build
  provisioner "shell-local" {
    environment_vars = [
      "VERSION=${var.version}",
      "GIT_REPO=${var.git_repo}",
      "GIT_BRANCH=${var.git_branch}",
      "NFS_BASE=${var.nfs_base}",
      "BUILD_SYSIMAGE=${var.build_sysimage ? "true" : "false"}"
    ]
    inline = [
      "BUILD_DIR=/tmp/semantic-n-body-build-$$",
      "mkdir -p $BUILD_DIR",
      "",
      "echo '=== Cloning repository ==='",
      "git clone --depth 1 --branch $GIT_BRANCH $GIT_REPO $BUILD_DIR/repo",
      "cd $BUILD_DIR/repo",
      "",
      "export GIT_COMMIT=$(git rev-parse HEAD)",
      "echo \"Git commit: $GIT_COMMIT\"",
      "",
      "# Run the build script",
      "deploy/build.sh",
      "",
      "# Cleanup",
      "rm -rf $BUILD_DIR",
      "echo '=== Packer build complete ==='"
    ]
  }
}
