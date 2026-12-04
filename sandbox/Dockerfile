# Sandbox image for qwen --tools. Network is only used while BUILDING this image;
# containers started by qwen run with --network none.
FROM debian:bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc g++ make libc6-dev python3 python3-pip python3-venv coreutils file \
    && rm -rf /var/lib/apt/lists/*
RUN useradd -m -u 1000 agent
USER agent
ENV HOME=/tmp
WORKDIR /work
