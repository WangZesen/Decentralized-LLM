# syntax=docker/dockerfile:1
# linux/amd64 manifests: Python 3.14.7 and uv 0.12.15.
FROM ghcr.io/astral-sh/uv:0.12.15@sha256:68224c7eb575bc13e4723f8831331db68555125fac3939fdde78cdb6000667ad AS uv
FROM python:3.14.7-slim-bookworm@sha256:998acd06f485adfd6890e3e15a4b542543e0cf22ff904310095da328a5e3e561 AS base

# CUDA libraries and ptxas come from the locked torch/Triton wheels. Inductor
# still needs a host compiler. Preinstall SSH tools for Vast's SSH launch mode.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
       ca-certificates curl gcc g++ libc6-dev openssh-server procps rsync tmux \
    && rm -rf /var/lib/apt/lists/* /etc/ssh/ssh_host_* \
    && mkdir -p /run/sshd /workspace/tuning

ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy \
    PATH=/opt/venv/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    CC=/usr/bin/gcc \
    CXX=/usr/bin/g++ \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

FROM base AS dependencies
WORKDIR /opt/app
COPY pyproject.toml uv.lock .python-version ./
RUN --mount=from=uv,source=/uv,target=/usr/local/bin/uv \
    --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-install-project

FROM base AS runtime
WORKDIR /opt/app
COPY --from=dependencies /opt/venv /opt/venv
COPY pyproject.toml uv.lock .python-version README.md ./
COPY src/ ./src/
COPY configs/ ./configs/
# Editable installation keeps the source and uv.lock in the layout expected by
# the existing experiment-provenance code. Nothing is installed at startup.
RUN --mount=from=uv,source=/uv,target=/usr/local/bin/uv \
    --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev \
    && ln -s /opt/venv/bin/start-tuning /usr/local/bin/start-tuning \
    && ln -s /opt/venv/bin/decentralized-llm /usr/local/bin/decentralized-llm \
    && ln -s /opt/venv/bin/tuning-r2 /usr/local/bin/tuning-r2

# Vast's SSH launch mode bypasses CMD/ENTRYPOINT and starts sshd itself. Generate
# host keys at that boundary; never publish shared private host keys in the image.
# A diversion keeps the wrapper in place if Vast reinstalls/upgrades OpenSSH.
RUN dpkg-divert --local --rename --add \
    --divert /usr/sbin/sshd.distrib /usr/sbin/sshd
COPY --chmod=0755 docker/sshd-with-hostkeys /usr/sbin/sshd
COPY docker/tuning-profile.sh /etc/profile.d/tuning.sh
RUN mkdir -p /etc/decentralized-llm \
    && touch /etc/decentralized-llm/container \
    && cat /etc/profile.d/tuning.sh /root/.bashrc > /tmp/tuning-bashrc \
    && mv /tmp/tuning-bashrc /root/.bashrc

WORKDIR /workspace/tuning
CMD ["start-tuning"]
