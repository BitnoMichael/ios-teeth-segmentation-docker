#!/usr/bin/env bash
# Self-test of the CrossTooth image: checks the python stack, the pointops
# extension and runs a tiny forward pass of the segmentation network.
#
#   docker run --gpus all <image> selftest
set -euo pipefail

APP_DIR="${APP_DIR:-/app}"
BACKEND="${POINT_OPS_BACKEND:-cuda}"

if [[ "$BACKEND" == "cpu" ]]; then
    export PYTHONPATH="${APP_DIR}/cpu_backend:${PYTHONPATH:-}"
fi

cd "$APP_DIR"

python - <<'PY'
import torch
print("[selftest] torch      :", torch.__version__)
print("[selftest] cuda avail:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("[selftest] gpu       :", torch.cuda.get_device_name(0))

import pointops_cuda
print("[selftest] pointops_cuda:", pointops_cuda.__file__)

from models.PTv1.point_transformer_seg import PointTransformerSeg38
from models.PointTransformer.libs.pointops.functions import pointops
print("[selftest] model import: ok")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
n = 1024
xyz = torch.rand(n, 3, device=device)
offset = torch.tensor([n], device=device)

idx, dist = pointops.knnquery(8, xyz, xyz, offset, offset)
assert idx.shape == (n, 8), idx.shape
assert (idx >= 0).all() and (idx < n).all()
print("[selftest] knnquery     : ok", tuple(idx.shape))

feat = torch.rand(n, 5, device=device)
grouped = pointops.queryandgroup(8, xyz, xyz, feat, None, offset, offset, use_xyz=True)
assert grouped.shape == (n, 8, 8), grouped.shape
print("[selftest] queryandgroup: ok", tuple(grouped.shape))

interp = pointops.interpolation(xyz, xyz, feat, offset, offset)
assert interp.shape == (n, 5), interp.shape
print("[selftest] interpolation: ok", tuple(interp.shape))

model = PointTransformerSeg38(in_channels=6, num_classes=17 + 2, pretrain=False,
                               add_cbl=False, enable_pic_feat=False).to(device)
model.eval()
with torch.no_grad():
    data = torch.rand(1, 6, n, device=device)
    seg, edge = model(data)
print("[selftest] forward      : ok", tuple(seg.shape), tuple(edge.shape))

print("[selftest] ALL CHECKS PASSED")
PY
