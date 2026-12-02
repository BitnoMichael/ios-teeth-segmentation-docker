#!/usr/bin/env bash
# Entrypoint of the CrossTooth_CVPR2025 inference image.
#
#   docker run --gpus all <image> --case /data/scan.ply --save_path /data/mask.ply
#   hf jobs run --flavor t4-small <image> -- --case /app/Dataset_900 --save_path /app/checkpoints/masks
#
# The checkpoint is taken from the first existing location:
#   1. --pretrain_model_path / $CKPT_PATH
#   2. $CKPT_DIR (default /app/checkpoints) — e.g. an HF bucket mounted with
#      --volume hf://buckets/<user>/<bucket>:/app/checkpoints
#   3. the copy bundled in the image (/app/models/PTv1/point_best_model.pth)
#
# Everything can also be passed through environment variables:
#   CASE, SAVE_PATH, OUTPUT_DIR, CKPT_PATH, CKPT_DIR, DATASET_DIR,
#   POINT_OPS_BACKEND, HF_UPLOAD_REPO
set -euo pipefail

APP_DIR="${APP_DIR:-/app}"
CKPT_DIR="${CKPT_DIR:-/app/checkpoints}"
DATASET_DIR="${DATASET_DIR:-/app/Dataset_900}"
DEFAULT_CASE="${APP_DIR}/YBSESUN6_upper.ply"
BUNDLED_CKPT="${APP_DIR}/models/PTv1/point_best_model.pth"

CASE_FILE="${CASE:-$DEFAULT_CASE}"
SAVE_FILE="${SAVE_PATH:-${OUTPUT_DIR:-/data}/pred_mask.ply}"
CKPT="${CKPT_PATH:-}"
BACKEND="${POINT_OPS_BACKEND:-cuda}"
# predict.py builds one point per face and only uses the first --num_points of
# them, so a dense scan (100k+ faces) is seen in one corner and comes back as
# pure background.  Every scan is therefore decimated (quadric edge collapse)
# down to 16k faces — the hard ceiling of the network — before inference.
DECIMATE="${DECIMATE_FACES:-16000}"
# The mask is predicted on the decimated mesh; project it back onto the dense
# scan so its vertices are the scan's vertices (what viewers expect).
REPROJECT="${MASK_REPROJECT:-1}"
EXTRA_ARGS=()
BATCH=0

usage() {
    cat <<'EOF'
CrossTooth_CVPR2025 — dental model segmentation (inference)

Usage:
  entrypoint.sh [--case FILE.ply|DIR] [--save_path FILE.ply|DIR] [--backend cuda|cpu]
  entrypoint.sh <any command> [args...]      # run something else in the image
  entrypoint.sh selftest                      # check the image

Options:
  --case FILE        intra-oral scan in PLY or STL format; a directory is
                     processed in batch mode (every *.ply / *.stl inside is
                     segmented; STL is converted to PLY on the fly)
  --save_path FILE   where the coloured segmentation mask is written
                     (a directory in batch mode)
  --backend cuda|cpu pointops backend (default: cuda)
  --decimate N       decimate every scan to at most N faces (quadric edge
                     collapse) before inference; 16000 = predict.py --num_points,
                     the most the network consumes (default: 16000, 0 = off)
  --no-reproject     write the mask on the decimated mesh instead of projecting
                     it back onto the original scan (debugging)

Environment:
  CASE, SAVE_PATH, OUTPUT_DIR, CKPT_PATH, CKPT_DIR, DATASET_DIR,
  POINT_OPS_BACKEND, DECIMATE_FACES, MASK_REPROJECT, HF_UPLOAD_REPO, HF_TOKEN
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --case)
            CASE_FILE="$2"; shift 2 ;;
        --save_path|--out|--output)
            SAVE_FILE="$2"; shift 2 ;;
        --backend)
            BACKEND="$2"; shift 2 ;;
        --decimate|--max-faces)
            DECIMATE="$2"; shift 2 ;;
        --no-reproject|--no_reproject)
            REPROJECT=0; shift ;;
        --pretrain_model_path|--ckpt|--checkpoint)
            CKPT="$2"; shift 2 ;;
        selftest)
            exec /usr/local/bin/selftest.sh ;;
        bash|sh|python|python3)
            exec "$@" ;;
        --help|-h)
            usage; exit 0 ;;
        *)
            EXTRA_ARGS+=("$1"); shift ;;
    esac
done

if ! [[ "$DECIMATE" =~ ^[0-9]+$ ]]; then
    echo "[entrypoint] ERROR: --decimate expects a face count, got: $DECIMATE" >&2
    exit 2
fi

if [[ "$BACKEND" == "cpu" ]]; then
    # pure-PyTorch fallback, shadows the compiled CUDA extension
    export PYTHONPATH="${APP_DIR}/cpu_backend:${PYTHONPATH:-}"
fi

# --- resolve paths to absolute (the script runs with cwd=$APP_DIR) -------------
# `realpath -m` normalizes the path even if the target does not exist yet.
to_abs() { realpath -m -- "$1"; }

CASE_FILE="$(to_abs "$CASE_FILE")"
SAVE_FILE="$(to_abs "$SAVE_FILE")"
[[ -n "$CKPT" ]] && CKPT="$(to_abs "$CKPT")"

# --- resolve the checkpoint ----------------------------------------------------
resolve_checkpoint() {
    if [[ -n "$CKPT" && -f "$CKPT" ]]; then
        echo "$CKPT"; return 0
    fi
    if [[ -n "$CKPT" ]]; then
        echo "[entrypoint] ERROR: checkpoint not found: $CKPT" >&2
        return 1
    fi
    # an HF bucket / dataset mount with the weights
    if [[ -d "$CKPT_DIR" ]]; then
        local found
        found="$(find "$CKPT_DIR" -maxdepth 3 -type f \( -name '*.pth' -o -name '*.pt' -o -name '*.ckpt' \) 2>/dev/null | sort | head -1)"
        if [[ -n "$found" ]]; then
            echo "$found"; return 0
        fi
    fi
    if [[ -f "$BUNDLED_CKPT" ]]; then
        echo "$BUNDLED_CKPT"; return 0
    fi
    echo "[entrypoint] ERROR: no checkpoint found (looked at \$CKPT_PATH, $CKPT_DIR, $BUNDLED_CKPT)" >&2
    return 1
}

CKPT_RESOLVED="$(resolve_checkpoint)"
export CKPT_PATH="$CKPT_RESOLVED"
export DATASET_DIR OUTPUT_DIR="${OUTPUT_DIR:-}"

# --- input ---------------------------------------------------------------------
if [[ -d "$CASE_FILE" ]]; then
    BATCH=1
    SAVE_FILE="${SAVE_FILE%/}"
    [[ "$SAVE_FILE" == *.ply ]] && SAVE_FILE="$(dirname "$SAVE_FILE")"
    mkdir -p "$SAVE_FILE"
    mapfile -t CASES < <(find "$CASE_FILE" -type f \( -iname '*.ply' -o -iname '*.stl' \) | sort)
    if [[ ${#CASES[@]} -eq 0 ]]; then
        echo "[entrypoint] ERROR: no .ply or .stl files found in $CASE_FILE" >&2
        exit 1
    fi
    echo "[entrypoint] batch mode: ${#CASES[@]} scan(s) in $CASE_FILE -> $SAVE_FILE"
else
    CASES=("$CASE_FILE")
    mkdir -p "$(dirname "$SAVE_FILE")"
fi

echo "[entrypoint] python  : $(python -V 2>&1)"
echo "[entrypoint] torch   : $(python -c 'import torch; print(torch.__version__)')"
echo "[entrypoint] cuda    : $(python -c 'import torch; print(torch.cuda.is_available())')"
if [[ "$BACKEND" != "cpu" ]]; then
    echo "[entrypoint] gpu     : $(python -c 'import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "n/a")')"
fi
echo "[entrypoint] backend : $BACKEND"
echo "[entrypoint] decimate: ${DECIMATE} faces max (0 = off, quadric)"
echo "[entrypoint] mask    : reproject=${REPROJECT} (1 = onto the original scan)"
echo "[entrypoint] ckpt    : $CKPT_RESOLVED"
echo "[entrypoint] dataset : $DATASET_DIR"

cd "$APP_DIR"

predict_one() {
    local case_file="$1" save_file="$2"
    python "${APP_DIR}/predict.py" \
        --case "$case_file" \
        --save_path "$save_file" \
        --pretrain_model_path "$CKPT_RESOLVED" \
        ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
}

# STL inputs are converted to a temp PLY first (see scripts/stl_to_ply.py).
# The mask itself is always written as PLY because the segmentation is stored
# as vertex/face colours, which STL cannot represent.
#
# With --decimate the flow is: scan -> decimated PLY -> predict.py -> raw mask on
# the decimated mesh -> scripts/reproject_mask.py -> mask on the original scan
# (same vertices as the input, per-face colours).
tmp_files=()
cleanup() {
    # Capture the script's exit status first, before anything can overwrite it.
    local exit_code=$?
    # Disarm the trap so cleanup can never run twice / mask the real status.
    trap - EXIT
    if [[ ${#tmp_files[@]} -gt 0 ]]; then
        rm -f -- "${tmp_files[@]}" || true
    fi
    exit "$exit_code"
}
trap cleanup EXIT

# NB: the result is returned via the PLY_FILE global, NOT via stdout — calling
# this as $(to_ply ...) ran it in a subshell and the tmp_files+=() update was
# lost, so the EXIT trap returned 1 and the whole job reported exit code 1.
PLY_FILE=""
ORIG_FILE=""
to_ply() {
    local in_file="$1"
    local ext="${in_file##*.}"
    PLY_FILE="$in_file"
    ORIG_FILE="$in_file"
    # STL always needs converting to PLY; with --decimate any scan type goes
    # through the helper so the network sees the whole arch at 16k faces
    # (predict.py only reads the first --num_points faces of whatever it gets).
    if [[ "$ext" =~ ^([Ss][Tt][Ll])$ || "$DECIMATE" -gt 0 ]]; then
        local tmp
        tmp="$(mktemp --suffix=.ply /tmp/crosstooth_XXXXXX)"
        python /opt/crosstooth/scripts/stl_to_ply.py --decimate "$DECIMATE" \
            "$in_file" "$tmp" >&2
        tmp_files+=("$tmp")
        PLY_FILE="$tmp"
    fi
}

# Segment one scan and write its mask to $2.  Returns non-zero on failure.
segment_one() {
    local case_file="$1" out_file="$2"
    to_ply "$case_file"
    if [[ "$REPROJECT" == "1" && "$DECIMATE" -gt 0 ]]; then
        local raw
        raw="$(mktemp --suffix=.ply /tmp/crosstooth_mask_XXXXXX)"
        tmp_files+=("$raw")
        predict_one "$PLY_FILE" "$raw" || return 1
        python /opt/crosstooth/scripts/reproject_mask.py \
            --scan "$ORIG_FILE" --mask "$raw" --out "$out_file" || return 1
    else
        predict_one "$PLY_FILE" "$out_file" || return 1
    fi
    return 0
}

FAILED_SCANS=0
if [[ "$BATCH" -eq 1 ]]; then
    for case_file in "${CASES[@]}"; do
        base="$(basename "$case_file")"; base="${base%.*}"
        out="${SAVE_FILE}/${base}_mask.ply"
        if [[ -s "$out" ]]; then
            echo "[entrypoint] skip (exists): $out"
            continue
        fi
        echo "[entrypoint] -> $(basename "$case_file")"
        # A failed scan is counted instead of being silently swallowed: the job
        # still processes the remaining scans, but it no longer reports success.
        if segment_one "$case_file" "$out"; then
            :
        else
            echo "[entrypoint] FAILED on $case_file" >&2
            FAILED_SCANS=$((FAILED_SCANS + 1))
        fi
    done
else
    # single-file mode: transparent STL conversion; the mask is always PLY
    if [[ "${CASE_FILE##*.}" =~ ^([Ss][Tt][Ll])$ && "$SAVE_FILE" == *.stl ]]; then
        echo "[entrypoint] note: STL cannot store vertex colours, mask saved as .ply" >&2
        SAVE_FILE="${SAVE_FILE%.stl}.ply"
    fi
    mkdir -p "$(dirname "$SAVE_FILE")"
    segment_one "$CASE_FILE" "$SAVE_FILE"
fi

# Optional: push the result to a Hugging Face dataset repo
if [[ -n "${HF_UPLOAD_REPO:-}" && -n "${HF_TOKEN:-}" ]]; then
    echo "[entrypoint] uploading -> $HF_UPLOAD_REPO"
    # If we are in batch mode, SAVE_FILE is a directory. We upload the whole directory.
    python /opt/crosstooth/scripts/upload_result.py \
        --file "$SAVE_FILE" --repo_id "$HF_UPLOAD_REPO" \
        --path_in_repo "${HF_UPLOAD_PATH:-$(basename "$SAVE_FILE")}" || true
else
    echo "[entrypoint] results written to $SAVE_FILE"
fi

# The exit status is the single source of truth for HF Jobs: 0 only if every
# requested scan either produced a mask or already had one.
if [[ "$FAILED_SCANS" -gt 0 ]]; then
    echo "[entrypoint] ERROR: $FAILED_SCANS scan(s) failed, see the log above" >&2
    exit 1
fi
echo "[entrypoint] done (exit 0)"
exit 0