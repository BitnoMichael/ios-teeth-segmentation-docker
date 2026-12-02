#!/usr/bin/env bash
# End-to-end Hugging Face Job: upload scans -> run the image on GPU -> fetch masks.
#
#   ./scripts/hf_job_submit.sh scan_upper.stl scan_lower.stl
#   FLAVOR=a10g-small ./scripts/hf_job_submit.sh scans/*.ply
#   DECIMATE_FACES=16000 TIMEOUT=2h ./scripts/hf_job_submit.sh scan.stl
#
# Everything the job needs (inputs and outputs) lives in one HF Storage Bucket,
# mounted into the container at /data:
#
#   hf://buckets/<namespace>/<bucket>/in/<scan>   ->  /data/in/<scan>
#   hf://buckets/<namespace>/<bucket>/out/<mask>  <-  /data/out/<mask>
#
# Requires:
#   pip install -U huggingface_hub
#   hf auth login
#
# Environment:
#   HF_BUCKET       bucket name (default: crosstooth)
#   HF_NAMESPACE    user/org that owns the bucket (default: the logged-in user)
#   IMAGE           docker image (default: ghcr.io/<owner>/crosstooth-cvpr2025:latest)
#   FLAVOR          job hardware (default: t4-small)
#   TIMEOUT         max job duration (default: 2h)
#   DECIMATE_FACES  faces after quadric decimation (default: 16000 = model budget)
#   MASK_REPROJECT  1 = project the mask back onto the original scan (default: 1)
#   OUT_DIR         local directory for the downloaded masks (default: ./masks)
#   WAIT            1 = wait for the job and download the masks (default: 1)
set -euo pipefail

cd "$(dirname "$0")/.."
# shellcheck disable=SC1091
source configs/versions.env

# Git Bash on Windows rewrites arguments that look like POSIX paths
# (/data/in -> C:/Program Files/Git/data/in), which corrupts the container
# command. The variable is ignored on Linux/macOS.
export MSYS2_ARG_CONV_EXCL="${MSYS2_ARG_CONV_EXCL:-*}"

if [[ $# -eq 0 ]]; then
    echo "usage: $0 scan1.stl [scan2.stl ...]" >&2
    exit 2
fi

command -v hf >/dev/null || {
    echo "[hf-job] ERROR: the 'hf' CLI is missing (pip install -U huggingface_hub)" >&2
    exit 1
}

PYTHON="${PYTHON:-python3}"
HF_NAMESPACE="${HF_NAMESPACE:-$("$PYTHON" -c "from huggingface_hub import HfApi; print(HfApi().whoami()['name'])")}"
HF_BUCKET="${HF_BUCKET:-crosstooth}"
IMAGE="${IMAGE:-ghcr.io/bitnomichael/${IMAGE_NAME}:${IMAGE_TAG}}"
FLAVOR="${FLAVOR:-t4-small}"
TIMEOUT="${TIMEOUT:-2h}"
DECIMATE_FACES="${DECIMATE_FACES:-16000}"
MASK_REPROJECT="${MASK_REPROJECT:-1}"
OUT_DIR="${OUT_DIR:-./masks}"
WAIT="${WAIT:-1}"

BUCKET_URI="hf://buckets/${HF_NAMESPACE}/${HF_BUCKET}"

echo ">> bucket : ${BUCKET_URI}"
echo ">> image  : ${IMAGE}"
echo ">> flavor : ${FLAVOR}"
echo ">> faces  : ${DECIMATE_FACES} (quadric decimation)"

# 1. Bucket for inputs and outputs (idempotent).
hf buckets create "${HF_NAMESPACE}/${HF_BUCKET}" --exist-ok >/dev/null 2>&1 || true

# 2. Upload the scans. The container sees them as /data/in/*.
for scan in "$@"; do
    if [[ ! -f "$scan" ]]; then
        echo "[hf-job] ERROR: no such file: $scan" >&2
        exit 1
    fi
    name="$(basename "$scan")"
    echo ">> upload ${scan} -> ${BUCKET_URI}/in/${name}"
    hf buckets cp "$scan" "${BUCKET_URI}/in/${name}"
done

# 3. Submit. --case /data/in (a directory) puts the image in batch mode, so a
#    single scan and a whole folder behave the same way.
#
#    The entrypoint is named explicitly: HF Jobs runs the given command as the
#    container's exec (it does not prepend the image ENTRYPOINT), so leading
#    with `--case` fails with `exec: "--case": executable file not found`.
ENTRYPOINT=/usr/local/bin/entrypoint.sh
JOB_ARGS=(
    jobs run --detach
    --name "crosstooth-$(date +%s)"
    --flavor "$FLAVOR"
    --timeout "$TIMEOUT"
    --secrets HF_TOKEN
    -v "${BUCKET_URI}:/data"
    -e "DECIMATE_FACES=${DECIMATE_FACES}"
    -e "MASK_REPROJECT=${MASK_REPROJECT}"
    "$IMAGE" -- "$ENTRYPOINT" --case /data/in --save_path /data/out
)

echo ">> submitting job"
RAW_OUTPUT="$(hf "${JOB_ARGS[@]}")"
echo "$RAW_OUTPUT"
JOB_ID="$(printf '%s' "$RAW_OUTPUT" | grep -oE '[0-9a-f]{24}' | tail -1 || true)"
if [[ -z "$JOB_ID" ]]; then
    echo "[hf-job] ERROR: could not parse the job id from the output above" >&2
    exit 1
fi
echo ">> job id : ${JOB_ID}"
echo ">> logs   : hf jobs logs ${JOB_ID} -f"

if [[ "$WAIT" != "1" ]]; then
    echo ">> not waiting (WAIT=0). Masks will land in ${BUCKET_URI}/out"
    exit 0
fi

# 4. Wait, show the tail of the log, fetch the masks.
if ! hf jobs wait "$JOB_ID"; then
    echo "[hf-job] ERROR: job ${JOB_ID} did not finish successfully" >&2
    hf jobs logs "$JOB_ID" -n 100 || true
    exit 1
fi

mkdir -p "$OUT_DIR"
echo ">> sync ${BUCKET_URI}/out -> ${OUT_DIR}"
hf buckets sync "${BUCKET_URI}/out" "$OUT_DIR"
echo ">> done: $(ls -1 "$OUT_DIR" 2>/dev/null | wc -l) file(s) in ${OUT_DIR}"
