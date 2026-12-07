# Newest CUDA 12 on purpose, not 13.x:
# - CTranslate2 4.9's wheel loads libcublas.so.12 (CUDA 13 images ship .so.13 only);
# - CUDA 13 dropped Pascal GPUs such as the Quadro P4000 (sm_61).
# Needs an NVIDIA driver that supports CUDA 12.9 or newer (e.g. 580.x). ubuntu24.04 ships Python 3.12.
FROM nvidia/cuda:12.9.2-cudnn-runtime-ubuntu24.04

LABEL org.opencontainers.image.title="trawsgrifio" \
      org.opencontainers.image.description="Welsh and Spanish speech transcription with Whisper" \
      org.opencontainers.image.source="https://github.com/kevinch3/trawsgrifio" \
      org.opencontainers.image.licenses="MIT"

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg python3 python3-venv ca-certificates \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.12 /uv /usr/local/bin/uv

WORKDIR /app
COPY pyproject.toml README.md LICENSE NOTICE.md ./
COPY src ./src
RUN uv venv /opt/venv --python /usr/bin/python3 \
    && VIRTUAL_ENV=/opt/venv uv pip install --no-cache . \
    && rm /usr/local/bin/uv

# Models download here once; mount a host folder so they survive every run and rebuild.
ENV PATH=/opt/venv/bin:$PATH HF_HOME=/models HOME=/tmp HF_HUB_DISABLE_TELEMETRY=1
VOLUME /models
WORKDIR /work
ENTRYPOINT ["trawsgrifio"]
