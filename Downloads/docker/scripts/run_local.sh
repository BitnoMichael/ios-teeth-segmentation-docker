#!/usr/bin/env bash
# Run the image locally.
#
#   ./scripts/run_local.sh                                  # bundled sample scan
#   ./scripts/run_local.sh /path/to/scan.ply /path/to/out.ply
#   BACKEND=cpu ./scripts/run_local.sh                      # CPU fallback
set -euo pipefail

cd "$(dirname "$0")/.."
# shellcheck disable=SC1091
source configs/versions.env

NAMESPACE="${DOCKERHUB_USERNAME:-local}"
IMAGE="${NAMESPACE}/${IMAGE_NAME}:${IMAGE_TAG}"

CASE_FILE="${1:-}"
SAVE_FILE="${2:-}"
BACKEND="${BACKEND:-cuda}"

ARGS=()
[[ -n "$CASE_FILE" ]] && ARGS+=(--case "$CASE_FILE")
[[ -n "$SAVE_FILE" ]] && ARGS+=(--save_path "$SAVE_FILE")
[[ "$BACKEND" == "cpu" ]] && ARGS+=(--backend cpu)

mkdir -p "$(dirname "${SAVE_FILE:-/tmp/pred_mask.ply}")"

docker run --rm -it \
    --gpus all \
    -e "POINT_OPS_BACKEND=${BACKEND}" \
    -v "$(pwd)/data:/data" \
    "${IMAGE}" "${ARGS[@]+"${ARGS[@]}"}"
