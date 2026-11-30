#!/usr/bin/env bash
# Fetch the pinned upstream sources into ./build (for local inspection / tests).
# The Docker build does the same thing inside the image.
set -euo pipefail

cd "$(dirname "$0")/.."
# shellcheck disable=SC1091
source configs/versions.env

DEST="${1:-build}"

mkdir -p "$DEST"

clone_at() {
    local url="$1" ref="$2" dir="$3"
    if [[ -d "$dir/.git" ]]; then
        git -C "$dir" fetch --depth 1 origin "$ref"
        git -C "$dir" checkout --detach FETCH_HEAD
        return
    fi
    rm -rf "$dir"
    git init -q "$dir"
    git -C "$dir" remote add origin "$url"
    git -C "$dir" fetch -q --depth 1 origin "$ref"
    git -C "$dir" checkout -q --detach FETCH_HEAD
}

echo ">> CrossTooth_CVPR2025 @ ${CROSSTOOTH_REF}"
clone_at "$CROSSTOOTH_REPO" "$CROSSTOOTH_REF" "$DEST/crosstooth"

echo ">> point-transformer @ ${POINTTRANSFORMER_REF}"
clone_at "$POINTTRANSFORMER_REPO" "$POINTTRANSFORMER_REF" "$DEST/point-transformer"

# The model repo expects the pointops python package at
#   models/PointTransformer/libs/pointops/functions/pointops.py
# which does not exist upstream -> put our device-aware wrapper there.
echo ">> wiring vendor/pointops into the model tree"
mkdir -p "$DEST/crosstooth/models/PointTransformer/libs"
rm -rf "$DEST/crosstooth/models/PointTransformer/libs/pointops"
cp -r vendor/pointops "$DEST/crosstooth/models/PointTransformer/libs/pointops"

echo ">> applying the device-aware offset patch"
python3 scripts/patch_model.py "$DEST/crosstooth"

echo ">> sources are in $DEST"
