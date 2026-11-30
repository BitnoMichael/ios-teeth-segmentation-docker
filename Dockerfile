# syntax=docker/dockerfile:1.7
#
# CrossTooth_CVPR2025 — inference-only image for Hugging Face Jobs.
#
#   stage 1 (builder): compiles the `pointops` CUDA extension (it is NOT part of
#                      the model repository) and fetches the pinned sources.
#   stage 2 (runtime): python3.8 + torch 1.13.1+cu117 + pointops + model code.
#
# Build:  docker build -t <name>:<tag> .
# Run:    docker run --gpus all <name>:<tag> --case /data/scan.ply --save_path /data/mask.ply

ARG CUDA_VERSION=11.7.1
ARG UBUNTU_VERSION=20.04

###############################################################################
# Stage 1 — builder
###############################################################################
FROM nvidia/cuda:${CUDA_VERSION}-devel-ubuntu${UBUNTU_VERSION} AS builder

ARG TORCH_VERSION=1.13.1+cu117
ARG TORCH_CUDA_ARCH_LIST="7.5;8.0;8.6"
ARG POINTTRANSFORMER_REPO=https://github.com/POSTECH-CVLab/point-transformer.git
ARG POINTTRANSFORMER_REF=10d43ab5210fc93ffa15886f2a4c6460cc308780
ARG CROSSTOOTH_REPO=https://github.com/XiShuFan/CrossTooth_CVPR2025.git
ARG CROSSTOOTH_REF=a637a9d37567d5364cad5eea6f7db91d7189a9ee

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    CUDA_HOME=/usr/local/cuda \
    TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST}" \
    MAX_JOBS=4

# ninja-build — ускоряет сборку CUDA-расширений (torch.cuda.is_available()
# подсказывает переключиться на ninja backend в cpp_extension).
RUN apt-get update && apt-get install -y --no-install-recommends \
        git ca-certificates build-essential ninja-build \
        python3.8 python3.8-dev python3.8-venv python3-pip \
    && rm -rf /var/lib/apt/lists/*

RUN python3.8 -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH \
    VIRTUAL_ENV=/opt/venv

RUN pip install --upgrade "pip==23.3.2" "setuptools==68.2.2" "wheel==0.41.3"

# torch is required to build the pointops extension (headers + cpp_extension).
# typing-extensions is pinned first: >= 4.16 breaks pip's metadata name check.
RUN pip install "typing-extensions==4.12.2" \
    && pip install --extra-index-url https://download.pytorch.org/whl/cu117 \
        "torch==${TORCH_VERSION}"

WORKDIR /src

# --- point-transformer (pointops CUDA sources) --------------------------------
RUN git init point-transformer \
    && cd point-transformer \
    && git remote add origin "${POINTTRANSFORMER_REPO}" \
    && git fetch --depth 1 origin "${POINTTRANSFORMER_REF}" \
    && git checkout --detach FETCH_HEAD \
    && test -f lib/pointops/setup.py \
    && test -f lib/pointops/src/pointops_api.cpp

# --- Patch pointops for PyTorch >= 1.11 ---------------------------------------
# PyTorch 1.11 dropped the legacy THC (Torch CUDA) headers, but the pinned
# pointops still references them.  We rewrite the sources in place:
#   * remove the `#include <THC/THC.h>` line
#   * remove the `extern THCState *state;` declaration (state is no longer needed
#     because we use the ATen stream API instead)
#   * rename `THCudaCheck`  -> `AT_CUDA_CHECK`
#   * replace `THCState_getCurrentStream(state)` -> `at::cuda::getCurrentCUDAStream()`
# After patching we print any remaining THC mentions for diagnostics.
RUN cd /src/point-transformer/lib/pointops \
    && find . -type f \( -name "*.cpp" -o -name "*.cu" -o -name "*.h" -o -name "*.cuh" \) -print0 \
       | xargs -0 sed -i \
            -e '/#include <THC\/THC\.h>/d' \
            -e '/extern THCState \*state;/d' \
            -e 's@THCudaCheck@AT_CUDA_CHECK@g' \
            -e 's@THCState_getCurrentStream(state)@at::cuda::getCurrentCUDAStream()@g' \
    && echo ">>> Remaining THC references (should be empty):" \
    && ( grep -rIn "THC/THC\.h\|THCState \*\|THCudaCheck\|THCState_getCurrentStream" . || true ) \
    && echo ">>> Patch complete."

# Build the CUDA extension into a wheel (no build isolation: reuse the torch above).
RUN cd /src/point-transformer/lib/pointops \
    && pip wheel . --no-deps --no-build-isolation --wheel-dir /wheels \
    && ls -l /wheels

# --- CrossTooth model repo (code + pretrained checkpoint) ----------------------
RUN git init /src/crosstooth \
    && cd /src/crosstooth \
    && git remote add origin "${CROSSTOOTH_REPO}" \
    && git fetch --depth 1 origin "${CROSSTOOTH_REF}" \
    && git checkout --detach FETCH_HEAD \
    && rm -rf .git \
    && test -f predict.py \
    && test -f models/PTv1/point_best_model.pth

# One upstream line hardcodes CUDA (torch.cuda.IntTensor) — make it device aware
COPY scripts/patch_model.py /tmp/patch_model.py
RUN python3 /tmp/patch_model.py /src/crosstooth && rm -f /tmp/patch_model.py

###############################################################################
# Stage 2 — runtime
###############################################################################
FROM nvidia/cuda:${CUDA_VERSION}-runtime-ubuntu${UBUNTU_VERSION} AS runtime

ARG TORCH_VERSION=1.13.1+cu117
ARG TORCHVISION_VERSION=0.14.1+cu117

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH=/opt/venv/bin:$PATH \
    VIRTUAL_ENV=/opt/venv \
    PYTHONPATH=/app \
    POINT_OPS_BACKEND=cuda \
    APP_DIR=/app

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl \
        python3.8 python3.8-dev python3.8-venv python3-pip \
        libgl1 libglib2.0-0 libgomp1 libsm6 libice6 libxext6 libxrender1 \
    && rm -rf /var/lib/apt/lists/*

RUN python3.8 -m venv /opt/venv \
    && pip install --upgrade "pip==23.3.2" "setuptools==68.2.2" "wheel==0.41.3"

# --- python dependencies -------------------------------------------------------
COPY requirements-inference.txt /tmp/requirements-inference.txt
RUN pip install "typing-extensions==4.12.2" \
    && pip install --extra-index-url https://download.pytorch.org/whl/cu117 \
        "torch==${TORCH_VERSION}" \
        "torchvision==${TORCHVISION_VERSION}" \
    && pip install -r /tmp/requirements-inference.txt \
    && rm -f /tmp/requirements-inference.txt

# --- compiled pointops extension ----------------------------------------------
COPY --from=builder /wheels /wheels
RUN pip install --no-deps /wheels/*.whl && rm -rf /wheels

# --- model code + our device-aware pointops python wrapper --------------------
COPY --from=builder /src/crosstooth /app
COPY vendor/pointops /app/models/PointTransformer/libs/pointops
COPY cpu_backend /app/cpu_backend
COPY scripts /opt/crosstooth/scripts
COPY docker/entrypoint.sh /usr/local/bin/entrypoint.sh
COPY docker/selftest.sh /usr/local/bin/selftest.sh
RUN chmod +x /usr/local/bin/entrypoint.sh /usr/local/bin/selftest.sh /opt/crosstooth/scripts/*.sh \
    && find /app -name "__pycache__" -type d -prune -exec rm -rf {} + \
    && rm -rf /root/.cache

WORKDIR /app
VOLUME ["/data"]
ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
CMD ["--help"]