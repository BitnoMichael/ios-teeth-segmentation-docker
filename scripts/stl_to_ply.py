#!/usr/bin/env python
"""Convert a dental scan (STL or PLY) to PLY and decimate it for CrossTooth.

STL stores every triangle with its own (duplicated) vertices, while the model
segments the *faces* of the mesh — so the mesh is welded (duplicate vertices
merged) before anything else.

Why decimate at all
-------------------
predict.py builds one point per FACE and then keeps only the first
``--num_points`` rows of the mesh (``ToothData.__getitem__`` permutes
``np.arange(num_points)``, i.e. a random order of the first 16 000 faces).  A
real intra-oral scan has 200-400k faces, so feeding it raw means the network
sees a fraction of the arch and everything that did not fit comes back as
class 0 (grey background).  The scan therefore has to be brought down to the
number of faces the network actually consumes (16 000 by default = the
``--num_points`` default of predict.py).  That is the hard ceiling: with more
faces the extra ones are silently ignored, with fewer the loader pads the
missing faces with zeros.

Why quadric decimation instead of a random subset
-------------------------------------------------
An earlier version kept 16 000 *randomly chosen* faces.  Those faces do not
form a surface: the network sees holes and isolated triangles, predicts
per-face labels for them, and the resulting mask is speckled — neighbouring
triangles of the same tooth get different classes and the boundaries are
ragged.  Quadric edge-collapse decimation (Garland & Heckbert, as implemented
by ``fast_simplification``) instead builds a real 16k-face mesh that follows
the original surface: uniform triangle size, connected topology, and geometric
error minimised by the quadric metric.  The network then sees a clean arch and
labels contiguous regions.

Usage:
    stl_to_ply.py input.stl output.ply
    stl_to_ply.py --decimate 16000 input.stl output.ply
    stl_to_ply.py --decimate 0 input.ply output.ply      # keep the mesh as is
    stl_to_ply.py --method random ...                    # old behaviour (debug)
"""
import argparse
import sys
import time

import numpy as np
import trimesh

# predict.py's --num_points default: the number of faces the network consumes.
NETWORK_FACE_BUDGET = 16000


def load_mesh(path: str) -> trimesh.Trimesh:
    """Load STL/PLY and weld duplicate vertices; concatenate multi-part files."""
    loaded = trimesh.load(path, process=True)
    if isinstance(loaded, trimesh.Scene):
        meshes = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh)]
        if not meshes:
            raise SystemExit(f"[stl_to_ply] ERROR: no meshes in {path}")
        mesh = trimesh.util.concatenate(meshes) if len(meshes) > 1 else meshes[0]
    else:
        mesh = loaded

    mesh.merge_vertices()  # safety: exact-duplicate welding
    mesh.remove_unreferenced_vertices()
    mesh.update_faces(mesh.unique_faces())
    mesh.update_faces(mesh.nondegenerate_faces())
    return mesh


def _fast_simplify(vertices: np.ndarray, faces: np.ndarray, target_faces: int):
    """Call fast_simplification, tolerating both its target_count/target_reduction APIs.

    The Cython entry point does not expose a Python signature, so the API is
    probed by calling it instead of inspecting it.
    """
    import fast_simplification

    points = np.asarray(vertices, dtype=np.float64)
    triangles = np.asarray(faces, dtype=np.int32)
    try:
        new_points, new_triangles = fast_simplification.simplify(
            points, triangles, target_count=int(target_faces))
    except TypeError:  # older releases only know the reduction ratio
        reduction = max(0.0, 1.0 - target_faces / float(len(triangles)))
        new_points, new_triangles = fast_simplification.simplify(
            points, triangles, target_reduction=reduction)
    return np.asarray(new_points), np.asarray(new_triangles, dtype=np.int64)


def quadric_decimate(mesh: trimesh.Trimesh, target_faces: int, log=print) -> trimesh.Trimesh:
    """Edge-collapse (quadric) decimation down to at most `target_faces` faces.

    The simplifier is run repeatedly while it overshoots, so the result really
    fits into the network budget.  The returned mesh keeps the original vertex
    positions where they survived the collapse, so the predicted mask stays on
    the same surface even though its vertices are not the scan's — the viewer
    projects the contours back onto the dense scan.
    """
    try:
        import fast_simplification  # noqa: F401
    except ImportError:
        # trimesh's own wrapper needs fast_simplification (or open3d) as well,
        # and we deliberately do NOT fall back to a random subset: that is the
        # exact behaviour that produced unusable masks.
        raise SystemExit(
            "[stl_to_ply] ERROR: quadric decimation needs the 'fast_simplification' "
            "package (pip install fast_simplification==0.1.7). Use --method random "
            "only for debugging."
        )

    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    result = mesh

    for attempt in range(6):
        points, triangles = _fast_simplify(vertices, faces, target_faces)
        if len(triangles) <= target_faces:
            log(f"[stl_to_ply] decimate pass {attempt + 1}: "
                f"{len(faces)} -> {len(triangles)} faces")
            result = trimesh.Trimesh(vertices=points, faces=triangles, process=True)
            break
        log(f"[stl_to_ply] decimate pass {attempt + 1}: {len(faces)} -> "
            f"{len(triangles)} faces (still above {target_faces}), retrying")
        vertices, faces = points, triangles
    else:
        raise SystemExit(
            f"[stl_to_ply] ERROR: could not decimate to {target_faces} faces "
            f"(stuck at {len(faces)})"
        )

    result.merge_vertices()
    result.remove_unreferenced_vertices()
    result.update_faces(result.unique_faces())
    result.update_faces(result.nondegenerate_faces())
    return result


def random_subset(mesh: trimesh.Trimesh, target_faces: int) -> trimesh.Trimesh:
    """Old behaviour: keep N random faces (kept only for A/B debugging)."""
    keep = np.random.default_rng(0).choice(len(mesh.faces), size=target_faces, replace=False)
    return mesh.submesh([keep], append=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("input", help="input scan (STL ascii/binary or PLY)")
    ap.add_argument("output", help="output PLY file")
    ap.add_argument("--decimate", "--max-faces", dest="decimate", type=int, default=0,
                    help=f"decimate to at most N faces (default 0 = keep all; "
                         f"the network consumes at most {NETWORK_FACE_BUDGET})")
    ap.add_argument("--method", choices=["quadric", "random"], default="quadric",
                    help="decimation method: quadric edge collapse (default) or the "
                         "old uniform random face subset (debug only)")
    args = ap.parse_args()

    started = time.time()
    mesh = load_mesh(args.input)
    print(f"[stl_to_ply] {args.input}: {len(mesh.vertices)} vertices, "
          f"{len(mesh.faces)} faces")

    if args.decimate and len(mesh.faces) > args.decimate:
        if args.method == "random":
            mesh = random_subset(mesh, args.decimate)
            print(f"[stl_to_ply] random subset -> {len(mesh.faces)} faces")
        else:
            mesh = quadric_decimate(mesh, args.decimate)
            print(f"[stl_to_ply] decimated -> {len(mesh.vertices)} vertices, "
                  f"{len(mesh.faces)} faces")
    elif args.decimate:
        print(f"[stl_to_ply] {len(mesh.faces)} faces <= {args.decimate}, nothing to do")

    if args.decimate and len(mesh.faces) > args.decimate:
        print(f"[stl_to_ply] ERROR: {len(mesh.faces)} faces exceed the budget "
              f"{args.decimate}", file=sys.stderr)
        return 1

    mesh.export(args.output, file_type="ply")
    print(f"[stl_to_ply] wrote {args.output} in {time.time() - started:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
