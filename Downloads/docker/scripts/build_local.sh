#!/usr/bin/env bash
# Build the image locally with the pinned versions from configs/versions.env.
#
#   ./scripts/build_local.sh [tag]
set -euo pipefail

cd "$(dirname "$0")/.."
# shellcheck disable=SC1091
source configs/versions.env

TAG="${1:-$IMAGE_TAG}"
NAMESPACE="${DOCKERHUB_USERNAME:-local}"
IMAGE="${NAMESPACE}/${IMAGE_NAME}"

echo ">> building ${IMAGE}:${TAG}"
docker build \
    --build-arg "CUDA_VERSION=${CUDA_VERSION}" \
    --build-arg "UBUNTU_VERSION=${UBUNTU_VERSION}" \
    --build-arg "TORCH_VERSION=${TORCH_VERSION}" \
    --build-arg "TORCHVISION_VERSION=${TORCHVISION_VERSION}" \
    --build-arg "TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST}" \
    --build-arg "CROSSTOOTH_REPO=${CROSSTOOTH_REPO}" \
    --build-arg "CROSSTOOTH_REF=${CROSSTOOTH_REF}" \
    --build-arg "POINTTRANSFORMER_REPO=${POINTTRANSFORMER_REPO}" \
    --build-arg "POINTTRANSFORMER_REF=${POINTTRANSFORMER_REF}" \
    -t "${IMAGE}:${TAG}" \
    -t "${IMAGE}:latest" \
    .

echo ">> done: ${IMAGE}:${TAG}"
echo ">> run it:  docker run --gpus all ${IMAGE}:${TAG} --help"
