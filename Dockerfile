FROM julia:1.12

WORKDIR /app

# Copy project files first (for dependency caching)
COPY Project.toml Manifest.toml ./

# Install dependencies
RUN julia --project=. -e 'using Pkg; Pkg.instantiate(); Pkg.precompile()'

# Copy source and tests
COPY src/ src/
COPY test/ test/

# Verify the package loads
RUN julia --project=. -e 'using SemanticNBody'

# Run tests as build validation
RUN julia --project=. test/runtests.jl

ENV JOB_ID=""
ENV MQTT_BROKER="tcp://localhost:1883"
ENV USE_GPU="false"

CMD ["julia", "--project=.", "-e", "using SemanticNBody; exit(SemanticNBody.julia_main())"]
