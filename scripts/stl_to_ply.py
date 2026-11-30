#!/usr/bin/env python
"""Convert an STL dental scan to PLY for the CrossTooth segmentation model.

STL stores every triangle with its own (duplicated) vertices, while the model
segments the vertex set — so the mesh is welded (duplicate vertices merged)
before export.  Faces are kept so the coloured mask can be written back.

Usage: stl_to_ply.py input.stl output.ply
"""
import argparse
import sys

import trimesh


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("input", help="input STL file (ascii or binary)")
    ap.add_argument("output", help="output PLY file")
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

    mesh.export(args.output, file_type="ply")
    print(f"[stl_to_ply] wrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
