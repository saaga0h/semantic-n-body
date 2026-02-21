function load_config()::Config
    job_id = get(ENV, "JOB_ID") do
        error("JOB_ID environment variable is required")
    end

    broker = get(ENV, "MQTT_BROKER", "tcp://localhost:1883")
    worker_id = get(ENV, "WORKER_ID", "worker-$(UUIDs.uuid4())")

    username = get(ENV, "MQTT_USERNAME", nothing)
    password = get(ENV, "MQTT_PASSWORD", nothing)

    use_gpu = lowercase(get(ENV, "USE_GPU", "false")) in ("true", "1")

    Config(broker, job_id, worker_id, username, password, use_gpu)
end

function log_config(config::Config)
    @info "Configuration" broker=config.broker_url job_id=config.job_id worker_id=config.worker_id use_gpu=config.use_gpu
end
