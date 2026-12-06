# BioTrace -- CPU-only research image.
#
# Build:  docker build -t biotrace:latest .
# Run:    docker run --rm biotrace:latest --help
#         docker run --rm -v biotrace-data:/app/data biotrace:latest state --root /app
#
# Design notes:
#  * python:3.12-slim base, no CUDA; torch comes from the official CPU index so
#    no multi-gigabyte nvidia wheels are pulled in.
#  * Runs as an unprivileged user (uid/gid 10001).
#  * Datasets are never baked into the image; mount them at run time.
FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    BIOTRACE_HOME=/app

WORKDIR /app

# --- OS level dependencies (kept minimal) --------------------------------
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# --- Python dependencies ------------------------------------------------
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN python -m pip install --upgrade pip \
    && python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.4" \
    && python -m pip install --no-build-isolation .

# Configs and the state checker are needed at run time.
COPY configs ./configs
COPY scripts ./scripts

# --- Unprivileged runtime ----------------------------------------------
RUN groupadd --gid 10001 biotrace \
    && useradd --uid 10001 --gid biotrace --create-home --shell /usr/sbin/nologin biotrace \
    && chown -R biotrace:biotrace /app

USER biotrace

ENTRYPOINT ["biotrace"]
CMD ["--help"]
