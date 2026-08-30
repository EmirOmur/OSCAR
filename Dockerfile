# syntax=docker/dockerfile:1
#
# OSCAR / SIRST-V2 training image.
#
# Pins mirror the original Colab `deepir` micromamba environment exactly
# (see legacy/environment_manifest.json): Python 3.7.12, PyTorch 1.12.1+cu113,
# torchvision 0.13.1, MMCV 1.7.0, MMDetection 2.25.2, MMSegmentation 0.29.1,
# Open-DeepInfrared pinned to a fixed commit (not `master`).
#
# CUDA 11.3 devel base (not runtime-only) so any package that needs `nvcc`
# at install time succeeds during the build.
#
# Python 3.7 is compiled FROM SOURCE (python.org tarball) rather than
# installed from the `deadsnakes` Ubuntu PPA. Ubuntu 20.04 ships Python 3.8
# by default and has no 3.7 package; the PPA route depends on reaching
# launchpad.net (ppa.launchpadcontent.net), which is blocked on some
# corporate/CI networks and was unreachable in this project's own build
# sandbox. Building from python.org's own release tarball has no
# third-party infrastructure dependency beyond python.org itself.
FROM nvidia/cuda:11.3.1-cudnn8-devel-ubuntu20.04

ARG APP_UID=1000
ARG APP_GID=1000
ARG PYTHON_VERSION=3.7.17
# Pin Open-DeepInfrared to the exact commit used to produce the original
# results (see legacy/environment_manifest.json) rather than a moving `master`.
ARG DEEPINFRARED_COMMIT=3398042a1273005492a343596b064ebd4fe511b4
ARG DOCKER_IMAGE_TAG=oscar-sirstv2:local

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_TIMEOUT=180 \
    PIP_RETRIES=10 \
    MPLBACKEND=Agg \
    OPEN_DEEPINFRARED_DIR=/opt/open-deepinfrared \
    DOCKER_IMAGE_TAG=${DOCKER_IMAGE_TAG} \
    PROJECT_ROOT=/workspace \
    DATA_ROOT=/workspace/data \
    SIRST_ROOT=/workspace/data/SIRST-V2 \
    OUTPUT_ROOT=/workspace/outputs \
    CHECKPOINT_DIR=/workspace/outputs/checkpoints \
    EXPERIMENT_DIR=/workspace/outputs/experiments \
    LOG_DIR=/workspace/outputs/logs \
    REPORT_DIR=/workspace/outputs/reports \
    CONFIGS_DIR=/workspace/configs \
    RUNS_DIR=/workspace/outputs/runs

# --- system packages (no PPA; everything from Ubuntu's own main/universe repos) ---
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential curl git ca-certificates pkg-config \
        zlib1g-dev libssl-dev libncurses5-dev libbz2-dev libreadline-dev \
        libsqlite3-dev libffi-dev liblzma-dev tk-dev libgdbm-dev uuid-dev \
        libgl1 libglib2.0-0 libsm6 libxext6 libxrender1 \
    && rm -rf /var/lib/apt/lists/*

# --- Python 3.7, compiled from the official python.org source tarball ---
# Deliberately NOT using --enable-optimizations: PGO requires running
# CPython's entire regression test suite as a profiling workload during the
# build (tens of minutes), which is a poor trade for a Docker build where
# the actual training workload is GPU/tensor-op bound, not
# interpreter-loop bound. A plain optimized build (-O via CFLAGS, no PGO)
# builds in a couple of minutes instead.
RUN curl -fsSL --retry 5 --retry-delay 5 \
        "https://www.python.org/ftp/python/${PYTHON_VERSION}/Python-${PYTHON_VERSION}.tgz" \
        -o /tmp/python.tgz \
    && tar -xzf /tmp/python.tgz -C /tmp \
    && cd /tmp/Python-${PYTHON_VERSION} \
    && ./configure --with-ensurepip=install --prefix=/usr/local \
    && make -j"$(nproc)" \
    && make altinstall \
    && cd / && rm -rf /tmp/python.tgz /tmp/Python-${PYTHON_VERSION} \
    && ln -sf /usr/local/bin/python3.7 /usr/local/bin/python \
    && ln -sf /usr/local/bin/python3.7 /usr/local/bin/python3 \
    && ln -sf /usr/local/bin/pip3.7 /usr/local/bin/pip \
    && python -m pip install --no-cache-dir --upgrade "pip==23.3.2"

# --- everything under one root: code baked in here, data/outputs bind-mounted
#     as subdirectories of the same /workspace tree at runtime (see
#     docker-compose.yml) so every relative path (Makefile, scripts' own
#     defaults) resolves identically whether it's baked-in code or a mount ---
WORKDIR /workspace

# --- pinned Python dependencies (see requirements.txt for full pin list) ---
COPY requirements.txt .
RUN python -m pip install --no-cache-dir "setuptools==67.8.0" "wheel==0.41.3" \
    && python -m pip install --no-cache-dir \
        torch==1.12.1+cu113 torchvision==0.13.1+cu113 torchaudio==0.12.1+cu113 \
        --extra-index-url https://download.pytorch.org/whl/cu113 \
    && python -m pip install --no-cache-dir \
        mmcv-full==1.7.0 \
        -f https://download.openmmlab.com/mmcv/dist/cu113/torch1.12.0/index.html \
    && grep -v -E '^(torch|torchvision|torchaudio|mmdet|mmsegmentation)==' requirements.txt \
        > requirements.nontorch.txt \
    && python -m pip install --no-cache-dir -r requirements.nontorch.txt \
    && python -m pip install --no-cache-dir "mmdet==2.25.2" "mmsegmentation==0.29.1"

# --- Open-DeepInfrared, pinned commit (not master) ---
RUN git clone https://github.com/YimianDai/open-deepinfrared.git ${OPEN_DEEPINFRARED_DIR} \
    && git -C ${OPEN_DEEPINFRARED_DIR} checkout ${DEEPINFRARED_COMMIT} \
    && python -m pip install --no-cache-dir -v -e ${OPEN_DEEPINFRARED_DIR}

# --- this project's own pipeline package + CLI scripts + default configs ---
COPY pyproject.toml /workspace/pyproject.toml
COPY src /workspace/src
RUN python -m pip install --no-cache-dir -e /workspace

COPY scripts /workspace/scripts
COPY configs /workspace/configs
COPY docker /workspace/docker
COPY tests /workspace/tests

# mmdet/open-deepinfrared's own installs can transitively upgrade yapf past
# the requirements.txt pin (see requirements.txt for why 0.33.0 is required —
# mmcv.Config.dump()'s FormatCode(..., verify=True) call breaks on newer
# yapf); force it back to the pinned version defensively before the
# build-check below actually exercises Config.dump().
RUN python -m pip install --no-cache-dir --force-reinstall "yapf==0.33.0"
# --- build-time environment validation (CPU-only; no GPU attached at build time) ---
RUN python /workspace/scripts/validate_environment.py --build-check

# --- non-root runtime user, matching the host UID/GID passed at build time ---
RUN (getent group ${APP_GID} || groupadd -g ${APP_GID} oscar) \
    && (id -u oscar 2>/dev/null || useradd -m -u ${APP_UID} -g ${APP_GID} -s /bin/bash oscar) \
    && mkdir -p /workspace/data /workspace/outputs/checkpoints /workspace/outputs/experiments \
        /workspace/outputs/logs /workspace/outputs/reports /workspace/outputs/predictions \
        /workspace/outputs/visualizations /workspace/outputs/runs \
    && chown -R ${APP_UID}:${APP_GID} /workspace ${OPEN_DEEPINFRARED_DIR}

USER ${APP_UID}:${APP_GID}

HEALTHCHECK --interval=60s --timeout=20s --start-period=30s --retries=3 \
    CMD python /workspace/docker/healthcheck.py || exit 1

CMD ["bash"]
