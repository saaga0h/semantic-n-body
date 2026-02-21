# Semantic N-Body Worker — Nomad Job Definition
#
# Deploys the Julia compute worker using Singularity container.
# Sysimage is loaded from NFS for fast startup.
#
# Usage:
#   nomad job run \
#     -var="version=v0.1.0" \
#     -var="mqtt_broker=tcp://mqtt-broker:1883" \
#     deploy/nomad.hcl

variable "version" {
  type        = string
  default     = "latest"
  description = "Version to deploy (default: latest symlink)"
}

variable "mqtt_broker" {
  type        = string
  description = "MQTT broker URL (e.g., tcp://mqtt-broker:1883)"
}

variable "mqtt_username" {
  type        = string
  default     = ""
  description = "MQTT username"
}

variable "mqtt_password" {
  type        = string
  default     = ""
  description = "MQTT password"
}

variable "nfs_base" {
  type        = string
  default     = "/nfs/gpu-compute"
  description = "NFS mount point for worker artifacts"
}

variable "worker_count" {
  type        = number
  default     = 1
  description = "Number of worker instances"
}

variable "gpu_required" {
  type        = bool
  default     = false
  description = "Whether this deployment needs GPU access"
}

variable "sysimage_from_nfs" {
  type        = bool
  default     = true
  description = "Load sysimage from NFS instead of container-internal sysimage"
}

job "semantic-n-body" {
  datacenters = ["dc1"]
  type        = "service"

  # Schedule on GPU nodes if GPU is required
  dynamic "constraint" {
    for_each = var.gpu_required ? [1] : []
    content {
      attribute = "${node.unique.name}"
      operator  = "regexp"
      value     = "gpu-.*"
    }
  }

  group "workers" {
    count = var.worker_count

    restart {
      attempts = 3
      delay    = "30s"
      interval = "5m"
      mode     = "fail"
    }

    # GPU device request (only if needed)
    dynamic "device" {
      for_each = var.gpu_required ? [1] : []
      content {
        name  = "amd/gpu"
        count = 1
      }
    }

    network {
      mode = "host"
    }

    task "worker" {
      driver = "singularity"

      config {
        image   = "${var.nfs_base}/workers/semantic-n-body/${var.version}/worker.sif"
        verbose = true
        contain = ["workdir", "scratch"]

        # Bind NFS sysimage directory so container can load external sysimage
        bind {
          host      = "${var.nfs_base}/workers/semantic-n-body/${var.version}"
          container = "/nfs/worker"
        }

        # Temp work directory
        bind {
          host      = "/tmp/nomad-snbody-${NOMAD_ALLOC_ID}"
          container = "/tmp/work"
        }
      }

      env {
        MQTT_BROKER  = var.mqtt_broker
        MQTT_USERNAME = var.mqtt_username
        MQTT_PASSWORD = var.mqtt_password
        JOB_ID       = "${NOMAD_JOB_NAME}-${NOMAD_ALLOC_INDEX}"
        WORKER_ID    = "nomad-${NOMAD_ALLOC_ID}"
        USE_GPU      = var.gpu_required ? "true" : "false"
        WORK_DIR     = "/tmp/work"

        # If NFS sysimage is available, use it instead of container-internal
        SYSIMAGE_PATH = var.sysimage_from_nfs ? "/nfs/worker/sysimage.so" : "/app/sysimage.so"

        # Julia threading — use all available cores
        JULIA_NUM_THREADS = "auto"
      }

      resources {
        cpu    = 4000   # 4 CPU cores
        memory = 4096   # 4GB RAM (Julia is leaner than Fortran+Rust)
      }

      logs {
        max_files     = 5
        max_file_size = 10
      }

      kill_timeout = "30s"
      kill_signal  = "SIGTERM"
    }

    # Create temp work directory before worker starts
    task "setup" {
      driver = "raw_exec"

      lifecycle {
        hook    = "prestart"
        sidecar = false
      }

      config {
        command = "/bin/mkdir"
        args    = ["-p", "/tmp/nomad-snbody-${NOMAD_ALLOC_ID}"]
      }

      resources {
        cpu    = 100
        memory = 64
      }
    }
  }
}
