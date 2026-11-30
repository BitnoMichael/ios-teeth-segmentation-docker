#!/usr/bin/env python
"""Convert an STL dental scan to PLY for the CrossTooth segmentation model.

STL stores every triangle with its own (duplicated) vertices, while the model
segments the vertex set — so the mesh is welded (duplicate vertices merged)
before export.  Faces are kept so the coloured mask can be written back.

`--max-faces N` keeps only N randomly chosen (but uniformly spread) faces.
This is required for real scans: predict.py samples exactly `--num_points`
faces starting from the first rows of the mesh, so a 200k-face scan would only
be seen in the corner that happens to come first in the file and the whole
output comes back as class 0 (background).  Decimating first gives the network
the whole arch at the density it was trained on.

Usage: stl_to_ply.py [--max-faces N] input.stl|input.ply output.ply
"""
import argparse
import sys

import numpy as np
import trimesh


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("input", help="input scan (STL ascii/binary or PLY)")
    ap.add_argument("output", help="output PLY file")
    ap.add_argument("--max-faces", type=int, default=0,
                    help="keep at most N faces, spread uniformly over the mesh (0 = keep all)")
    args = ap.parse_args()

    loaded = trimesh.load(args.input, process=True)  # weld duplicate vertices
    if isinstance(loaded, trimesh.Scene):
        meshes = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh)]
        if not meshes:
            print(f"[stl_to_ply] ERROR: no meshes in {args.input}", file=sys.stderr)
            return 1
        mesh = trimesh.util.concatenate(meshes) if len(meshes) > 1 else meshes[0]
    else:
        mesh = loaded

    n_in = len(mesh.vertices)
    mesh.merge_vertices()  # safety: exact-duplicate welding
    mesh.remove_unreferenced_vertices()
    print(f"[stl_to_ply] {args.input}: {n_in} -> {len(mesh.vertices)} vertices "
          f"({len(mesh.faces)} faces)")

    n_faces_in = len(mesh.faces)
    if args.max_faces and n_faces_in > args.max_faces:
        # Uniform random subset of faces: keeps the whole arch in view instead of
        # the first `num_points` rows of the mesh, which is all predict.py uses.
        keep = np.random.default_rng(0).choice(n_faces_in, size=args.max_faces, replace=False)
        mesh = mesh.submesh([keep], append=True)
        print(f"[stl_to_ply] decimated {n_faces_in} -> {len(mesh.faces)} faces "
              f"({len(mesh.vertices)} vertices kept)")

    mesh.export(args.output, file_type="ply")
    print(f"[stl_to_ply] wrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
