# syntax=docker/dockerfile:1
# The server images: the API (target `api`, what deploy/docker-compose.prod.yml runs) and the remote training worker
# (target `worker`). Build from the REPOSITORY ROOT, because the images need schema/constants.json:
#
#     docker build -f server/Dockerfile --target api    -t omnitrain-api .
#     docker build -f server/Dockerfile --target worker -t omnitrain-worker .
#
# PyTorch comes as CUDA wheels with the CUDA libraries inside them, so a plain Python base runs on a GPU when the
# container is given one (`--gpus all`, with the NVIDIA container toolkit). BASE_IMAGE can be an NVIDIA CUDA image
# instead (e.g. nvidia/cuda:13.1.2-runtime-ubuntu24.04); Python 3.12 is installed there if it is missing.
#
# A remote worker, on any machine with an NVIDIA GPU, reaching the server's API and the same S3 buckets, on the same
# commit as the server. The token comes from Admin -> Workers; the volume keeps downloaded pretrained weights:
#
#     docker run --rm --gpus all \
#       -e OMNITRAIN_API_URL=https://omnitrain.example \
#       -e OMNITRAIN_WORKER_TOKEN=thwk_... \
#       -e S3_ENDPOINT=https://s3.example -e S3_ACCESS_KEY=... -e S3_SECRET_KEY=... \
#       -v omnitrain-worker-cache:/data omnitrain-worker

ARG BASE_IMAGE=python:3.12-slim-bookworm
ARG UV_VERSION=0.11.21

FROM ghcr.io/astral-sh/uv:${UV_VERSION} AS uv

FROM ${BASE_IMAGE} AS base
ENV DEBIAN_FRONTEND=noninteractive
# ffmpeg and libsndfile1 for audio, libgl1 and libglib2.0-0 for OpenCV (video and YOLO).
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg libsndfile1 libgl1 libglib2.0-0 ca-certificates \
    && (command -v python3.12 >/dev/null || apt-get install -y --no-install-recommends python3.12 python3.12-venv) \
    && rm -rf /var/lib/apt/lists/*
COPY --from=uv /uv /uvx /usr/local/bin/
ENV UV_PROJECT_ENVIRONMENT=/app/.venv \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON=python3.12 \
    UV_PYTHON_DOWNLOADS=never \
    PATH=/app/.venv/bin:$PATH
# Neither image runs as root.
RUN useradd --system --uid 10001 --create-home app
WORKDIR /app/server

# Dependencies first, so a code change does not reinstall torch.
FROM base AS deps
COPY server/pyproject.toml server/uv.lock server/.python-version ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-install-project --no-dev
# Everything that is written at run time (temp files, downloaded weights) goes under /data, which a volume can keep.
RUN mkdir -p /data/tmp /data/huggingface /data/torch /data/ultralytics /data/apps && chown -R app /data
ENV SCHEMA_DIR=/app/schema \
    PYTHONUTF8=1 \
    TEMP_DIR=/data/tmp \
    HF_HOME=/data/huggingface \
    TORCH_HOME=/data/torch \
    YOLO_CONFIG_DIR=/data/ultralytics \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

FROM deps AS worker
COPY server/omnitrain ./omnitrain
COPY schema/constants.json /app/schema/constants.json
ENV OMNITRAIN_ROLE=worker
USER app
ENTRYPOINT ["python", "-m", "omnitrain.worker"]

# Last, so a plain `docker build` makes the API image.
FROM deps AS api
COPY server/main.py server/alembic.ini ./
COPY server/migrations ./migrations
COPY server/omnitrain ./omnitrain
COPY schema/constants.json /app/schema/constants.json
USER app
EXPOSE 8000
# main.py applies the database migrations before serving, which can take a while on a large database.
HEALTHCHECK --interval=15s --timeout=10s --start-period=120s --retries=4 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/ready', timeout=8)"]
CMD ["python", "main.py"]
