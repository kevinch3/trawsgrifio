# CTranslate2 4.x wheels need CUDA 12 + cuDNN 9; ubuntu24.04 ships Python 3.12.
FROM nvidia/cuda:12.6.3-cudnn-runtime-ubuntu24.04

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg python3 python3-venv ca-certificates \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.12 /uv /usr/local/bin/uv

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN uv venv /opt/venv --python /usr/bin/python3 \
    && VIRTUAL_ENV=/opt/venv uv pip install --no-cache . \
    && rm /usr/local/bin/uv

# Models download here once; mount a host folder so they survive every run and rebuild.
ENV PATH=/opt/venv/bin:$PATH HF_HOME=/models HOME=/tmp
VOLUME /models
WORKDIR /work
ENTRYPOINT ["trawsgrifio"]
