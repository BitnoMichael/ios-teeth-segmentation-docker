#!/usr/bin/env bash
# Start a Hugging Face Job that runs the published Docker image.
#
#   ./scripts/hf_job_run.sh                                  # t4-small, bundled sample
#   ./scripts/hf_job_run.sh t4-small /data/scan.ply
#   FLAVOR=a10g-small ./scripts/hf_job_run.sh
#
# Requires:  pip install -U huggingface_hub  &&  hf auth login
set -euo pipefail

cd "$(dirname "$0")/.."
# shellcheck disable=SC1091
source configs/versions.env

# Git Bash on Windows rewrites arguments that look like POSIX paths
# (/data/scan.ply -> C:/Program Files/Git/data/scan.ply), which corrupts the
# container command. The variable is ignored on Linux/macOS.
export MSYS2_ARG_CONV_EXCL="${MSYS2_ARG_CONV_EXCL:-*}"

FLAVOR="${FLAVOR:-t4-small}"
TIMEOUT="${TIMEOUT:-30m}"
NAMESPACE="${DOCKERHUB_USERNAME:?set DOCKERHUB_USERNAME (Docker Hub namespace)}"
IMAGE="${NAMESPACE}/${IMAGE_NAME}:${IMAGE_TAG}"

CASE_FILE="${1:-}"
SAVE_FILE="${2:-/data/pred_mask.ply}"

# HF Jobs runs the given command as the container exec and ignores the image
# ENTRYPOINT, so the entrypoint has to be named explicitly.
CMD=(/usr/local/bin/entrypoint.sh --case "${CASE_FILE}" --save_path "${SAVE_FILE}")

echo ">> image  : ${IMAGE}"
echo ">> flavor : ${FLAVOR}"
echo ">> command: ${CMD[*]}"

hf jobs run \
    --name "crosstooth-$(date +%s)" \
    --flavor "${FLAVOR}" \
    --timeout "${TIMEOUT}" \
    --secrets HF_TOKEN \
    "${IMAGE}" -- "${CMD[@]}"
