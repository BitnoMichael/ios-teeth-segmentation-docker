#!/usr/bin/env python
"""Project a mask predicted on a decimated mesh back onto the original scan.

predict.py answers for the mesh it was given.  Since the scan is decimated to
16 000 faces before inference (see scripts/stl_to_ply.py), the raw output mask
describes the *simplified* mesh: its vertices are not the vertices of the
original scan, so a viewer that expects "mask vertices == scan vertices" (and
matches them by position) cannot use it.

This script transfers the predicted per-face colours to the original scan:

1. every face of the predicted mask is reduced to its centroid + colour;
2. a KD-tree over those 16 000 centroids answers "nearest labelled point" for
   every face of the original scan (200-400k faces);
3. the scan is written out with per-face colours in the same ASCII PLY layout
   predict.py uses — original vertex positions, original triangles.

Because the decimated faces tile the whole surface, the result is a smooth,
contiguous labelling with boundaries at the decimated resolution instead of the
speckle a face-subsampled mask produces.

Usage:
    reproject_mask.py --scan scan.stl --mask mask.ply --out scan_mask.ply
"""
import argparse
import sys

import numpy as np
import trimesh
from scipy.spatial import cKDTree
from trimesh.exchange.ply import load_ply


def face_centroids(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    return vertices[faces].mean(axis=1)


def load_mask(path: str):
    """Read mask PLY -> (vertices, faces, per-face RGB).

    The colours are taken from the FACE element first.  predict.py also writes
    grey vertex colours (125,125,125), and trimesh.Trimesh prefers them, which
    would collapse the whole mask to one colour — so the raw PLY elements are
    used instead of mesh.visual.
    """
    with open(path, "rb") as f:
        data = load_ply(f)

    vertices = np.asarray(data["vertices"], dtype=np.float64)
    faces = np.asarray(data["faces"], dtype=np.int64).reshape(-1, 3)

    colors = data.get("face_colors")
    if colors is not None:
        colors = np.asarray(colors)
    else:  # masks with vertex colours only
        vertex_colors = data.get("vertex_colors")
        if vertex_colors is None:
            raise SystemExit("[reproject] ERROR: the mask has no face/vertex colours")
        colors = np.asarray(vertex_colors)[faces].mean(axis=1).astype(np.uint8)

    if colors.ndim != 2 or colors.shape[1] < 3:
        raise SystemExit(f"[reproject] ERROR: unexpected colour array shape {colors.shape}")
    return vertices, faces, colors[:, :3].astype(np.uint8)


def load_scan(path: str) -> trimesh.Trimesh:
    loaded = trimesh.load(path, process=True)
    if isinstance(loaded, trimesh.Scene):
        meshes = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh)]
        if not meshes:
            raise SystemExit(f"[reproject] ERROR: no meshes in {path}")
        mesh = trimesh.util.concatenate(meshes) if len(meshes) > 1 else meshes[0]
    else:
        mesh = loaded
    mesh.merge_vertices()
    mesh.remove_unreferenced_vertices()
    return mesh


def write_face_colored_ply(path: str, vertices: np.ndarray, faces: np.ndarray,
                           colors: np.ndarray) -> None:
    """Same layout as utils.output_pred_ply(): vertex element + face element with RGB."""
    n_vertices = len(vertices)
    n_faces = len(faces)
    header = (
        "ply\n"
        "format ascii 1.0\n"
        "comment VCGLIB generated\n"
        f"element vertex {n_vertices}\n"
        "property double x\n"
        "property double y\n"
        "property double z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "property uchar alpha\n"
        f"element face {n_faces}\n"
        "property list uchar int vertex_indices\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "property uchar alpha\n"
        "end_header\n"
    )

    with open(path, "w", encoding="ascii", newline="\n") as f:
        f.write(header)
        # vertex colours are irrelevant for the mask (classes live on faces) but
        # keep them grey, exactly like predict.py does
        f.writelines(
            f"{x:.6f} {y:.6f} {z:.6f} 125 125 125 255\n"
            for x, y, z in vertices
        )
        f.writelines(
            f"3 {int(a)} {int(b)} {int(c)} {int(r)} {int(g)} {int(bb)} 255\n"
            for (a, b, c), (r, g, bb) in zip(faces, colors)
        )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scan", required=True, help="original (dense) scan, STL or PLY")
    ap.add_argument("--mask", required=True, help="mask predicted on the decimated mesh")
    ap.add_argument("--out", required=True, help="output mask on the original scan")
    args = ap.parse_args()

    scan = load_scan(args.scan)
    mask_vertices, mask_faces, mask_colors = load_mask(args.mask)
    if len(mask_faces) == 0:
        raise SystemExit("[reproject] ERROR: the mask has no faces")

    mask_centroids = face_centroids(mask_vertices, mask_faces)

    scan_centroids = face_centroids(np.asarray(scan.vertices), np.asarray(scan.faces))
    tree = cKDTree(mask_centroids)
    distance, index = tree.query(scan_centroids, k=1)

    colors = mask_colors[index]
    write_face_colored_ply(args.out, np.asarray(scan.vertices),
                           np.asarray(scan.faces), colors)

    print(f"[reproject] mask faces: {len(mask_centroids)} "
          f"({len(np.unique(mask_colors, axis=0))} colours)")
    print(f"[reproject] scan faces: {len(scan_centroids)} "
          f"(distance to the nearest labelled mask face: mean {distance.mean():.3f} mm, "
          f"max {distance.max():.3f} mm)")
    print(f"[reproject] wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
