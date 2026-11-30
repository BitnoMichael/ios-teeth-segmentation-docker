#!/usr/bin/env python3
"""Compare two coloured PLY masks (face colours) written by predict.py.

Used to check that a locally produced mask is comparable with the reference
mask that ships with the model repository (that file is the output of
`predict.py` for the bundled sample scan).

    python tests/compare_masks.py ours.ply reference.ply
"""
import sys
from collections import Counter


def read_face_colors(path):
    """Parse a PLY written by utils.output_pred_ply (ascii) and return face colours."""
    with open(path) as fh:
        lines = fh.read().splitlines()

    header, body = [], []
    in_body = False
    for line in lines:
        if in_body:
            body.append(line)
        elif line.strip() == "end_header":
            in_body = True
        else:
            header.append(line)

    n_vert = n_face = 0
    for line in header:
        parts = line.split()
        if len(parts) >= 3 and parts[0] == "element":
            if parts[1] == "vertex":
                n_vert = int(parts[2])
            elif parts[1] == "face":
                n_face = int(parts[2])

    colors = []
    for line in body[n_vert:n_vert + n_face]:
        parts = line.split()
        if len(parts) >= 7 and parts[0] == "3":
            colors.append(tuple(int(p) for p in parts[4:7]))
    return colors


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__)
        return 2

    a_path, b_path = sys.argv[1], sys.argv[2]
    a = read_face_colors(a_path)
    b = read_face_colors(b_path)
    if not a or not b:
        print("one of the masks has no faces")
        return 1

    ca, cb = Counter(a), Counter(b)
    keys = set(ca) | set(cb)
    tvd = 0.5 * sum(abs(ca[k] / len(a) - cb[k] / len(b)) for k in keys)
    overlap = sum((ca & cb).values()) / max(len(a), len(b))

    print(f"[compare] {a_path}: {len(a)} faces, {len(ca)} distinct colours")
    print(f"[compare] {b_path}: {len(b)} faces, {len(cb)} distinct colours")
    print(f"[compare] colour overlap: {overlap:.3f}   total variation: {tvd:.3f}")
    print("[compare] top colours (ours | reference):")
    for colour, cnt in ca.most_common(6):
        print(f"    {colour}: {cnt:6d} | {cb.get(colour, 0):6d}")
    print(f"[compare] distinct colours only in ours: {len(set(ca) - set(cb))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
