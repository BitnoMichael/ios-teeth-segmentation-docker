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

FLAVOR="${FLAVOR:-t4-small}"
TIMEOUT="${TIMEOUT:-30m}"
NAMESPACE="${DOCKERHUB_USERNAME:?set DOCKERHUB_USERNAME (Docker Hub namespace)}"
IMAGE="${NAMESPACE}/${IMAGE_NAME}:${IMAGE_TAG}"

CASE_FILE="${1:-}"
SAVE_FILE="${2:-/data/pred_mask.ply}"

CMD=(--case "${CASE_FILE}" --save_path "${SAVE_FILE}")

echo ">> image  : ${IMAGE}"
echo ">> flavor : ${FLAVOR}"
echo ">> command: ${CMD[*]}"

hf jobs run \
    --name "crosstooth-$(date +%s)" \
    --flavor "${FLAVOR}" \
    --timeout "${TIMEOUT}" \
    --secrets HF_TOKEN \
    "${IMAGE}" -- "${CMD[@]}"
