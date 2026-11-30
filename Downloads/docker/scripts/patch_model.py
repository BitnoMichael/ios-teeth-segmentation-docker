#!/usr/bin/env python3
"""Apply the (few) upstream fixes that the inference path needs.

1. `models/PTv1/point_transformer_seg.py` hardcodes CUDA when it builds the
   offset tensor of the downsampling layers:

       n_o = torch.cuda.IntTensor(n_o)

   That makes the network unusable on a CPU device.  We replace it with a
   device-aware allocation, which is behaviourally identical on a GPU
   (`torch.cuda.IntTensor` allocates on the current CUDA device) and allows the
   optional CPU backend of this image to work.

2. `predict.py` loads the checkpoint with `torch.load(path)` without a
   `map_location`.  The released weights were saved from a CUDA session, so
   loading them on a CPU-only machine raises
   "Attempting to deserialize object on a CUDA device".  Adding
   `map_location=device` is a no-op on a GPU and fixes the CPU path.

Usage:  python scripts/patch_model.py <path-to-model-repo>
"""
import os
import sys

PATCHES = [
    (
        os.path.join("models", "PTv1", "point_transformer_seg.py"),
        "            n_o = torch.cuda.IntTensor(n_o)\n",
        "            n_o = torch.tensor(n_o, dtype=torch.int32, device=o.device)\n",
    ),
    (
        "predict.py",
        "    pretrained_dict = torch.load(args.pretrain_model_path)\n",
        "    pretrained_dict = torch.load(args.pretrain_model_path, map_location=device)\n",
    ),
]


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    root = sys.argv[1]

    failed = False
    for rel, old, new in PATCHES:
        path = os.path.join(root, rel)
        if not os.path.isfile(path):
            print(f"[patch] ERROR: file not found: {path}")
            failed = True
            continue

        with open(path, "r", encoding="utf-8") as fh:
            text = fh.read()

        if new in text:
            print(f"[patch] already patched: {rel}")
            continue
        if old not in text:
            print(f"[patch] ERROR: expected line not found in {rel} — upstream changed, review manually")
            failed = True
            continue

        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text.replace(old, new))
        print(f"[patch] applied: {rel}")

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
