#!/usr/bin/env bash
# Local end-to-end smoke test — no Docker needed.
#
# It fetches the pinned sources, wires in the vendored pointops wrapper and the
# pure-PyTorch CPU backend, and runs the real predict.py on the sample scan
# that ships with the model repository.
#
#   PYTHON=/path/to/python ./tests/smoke_test.sh
set -euo pipefail

cd "$(dirname "$0")/.."
ROOT="$(pwd)"
PYTHON="${PYTHON:-python3}"
NUM_POINTS="${NUM_POINTS:-16000}"
WORK="${WORK:-$ROOT/build}"

echo ">> fetching pinned sources"
./scripts/fetch_sources.sh "$WORK"

MODEL_DIR="$WORK/crosstooth"
OUT_DIR="$WORK/out"
mkdir -p "$OUT_DIR"

echo ">> running predict.py (cpu backend, ${NUM_POINTS} points)"
cd "$MODEL_DIR"
PYTHONPATH="$MODEL_DIR:$ROOT/cpu_backend${PYTHONPATH:+:$PYTHONPATH}" \
    "$PYTHON" predict.py \
        --case "$MODEL_DIR/YBSESUN6_upper.ply" \
        --save_path "$OUT_DIR/YBSESUN6_upper_mask.ply" \
        --pretrain_model_path "$MODEL_DIR/models/PTv1/point_best_model.pth" \
        --num_points "$NUM_POINTS" \
        --sample_points "$NUM_POINTS"

OUT="$OUT_DIR/YBSESUN6_upper_mask.ply"
if [[ ! -s "$OUT" ]]; then
    echo "!! output mask was not created" >&2
    exit 1
fi

"$PYTHON" - "$OUT" <<'PY'
import sys
path = sys.argv[1]
with open(path) as fh:
    head = [next(fh).strip() for _ in range(15)]
header = "\n".join(head)
print(header)
assert "element vertex" in header and "element face" in header, "broken PLY header"
verts = int([l for l in head if l.startswith("element vertex")][0].split()[-1])
faces = int([l for l in head if l.startswith("element face")][0].split()[-1])
print(f"[smoke] vertices={verts} faces={faces}")
assert verts > 0 and faces > 0, "empty mask"
print("[smoke] OK")
PY

echo ">> mask written to $OUT"
