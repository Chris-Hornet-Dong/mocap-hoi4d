#!/usr/bin/env python3
"""
scale_mesh.py – Scale an input object mesh by a given factor.

Supports common mesh formats: .ply, .obj, .stl, .glb, .gltf, etc.
Scaling is performed around the mesh center (bounding-box midpoint) by default,
or around the origin if --center-origin is specified.

Examples:
    # Scale a mesh by 0.5 (half size), keep center at original position
    python mocap_hoi4d/tools/scale_mesh.py \
        --input  assets/chair.ply \
        --output assets/chair_scaled.ply \
        --scale 0.5

    # Scale non-uniformly (x, y, z)
    python mocap_hoi4d/tools/scale_mesh.py \
        --input  assets/chair.ply \
        --output assets/chair_scaled.ply \
        --scale 0.5 1.0 0.8

    # Scale around the world origin instead of mesh center
    python mocap_hoi4d/tools/scale_mesh.py \
        --input  assets/chair.ply \
        --output assets/chair_scaled.ply \
        --scale 2.0 \
        --center-origin
"""
import argparse
from pathlib import Path

import numpy as np
import trimesh


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Scale an input object mesh by a given factor."
    )
    parser.add_argument(
        "--input", required=True,
        help="Path to the input mesh file (.ply, .obj, .stl, .glb, etc.).",
    )
    parser.add_argument(
        "--output", default="",
        help="Output mesh path. Default: <input_stem>_scaled.<ext>",
    )
    parser.add_argument(
        "--scale", type=float, nargs="+", required=True,
        help="Scale factor(s). A single value for uniform scale, "
             "or three values (sx sy sz) for non-uniform scale.",
    )
    parser.add_argument(
        "--center-origin", action="store_true",
        help="Scale around the world origin (0,0,0) instead of the mesh center.",
    )
    parser.add_argument(
        "--output-format", default="",
        help="Force output file format (e.g. 'ply', 'obj'). "
             "Default: inferred from --output extension.",
    )
    return parser.parse_args()


def scale_mesh(
    mesh: trimesh.Trimesh,
    scale: np.ndarray,
    center_origin: bool = False,
) -> trimesh.Trimesh:
    """Return a scaled copy of *mesh*.

    Parameters
    ----------
    mesh : trimesh.Trimesh
        The mesh to scale.
    scale : np.ndarray
        Shape ``(3,)`` scale factors for (x, y, z).
    center_origin : bool
        If True, scale around the world origin.
        If False (default), scale around the bounding-box center.
    """
    out = mesh.copy()
    verts = np.asarray(out.vertices, dtype=np.float64)

    if center_origin:
        verts = verts * scale[None, :]
    else:
        center = (verts.min(axis=0) + verts.max(axis=0)) / 2.0
        verts = (verts - center[None, :]) * scale[None, :] + center[None, :]

    out.vertices = verts.astype(np.float32)
    return out


def main() -> None:
    args = parse_args()

    # ---- Parse scale --------------------------------------------------------
    if len(args.scale) == 1:
        scale = np.full(3, args.scale[0], dtype=np.float64)
    elif len(args.scale) == 3:
        scale = np.array(args.scale, dtype=np.float64)
    else:
        raise ValueError(
            f"--scale expects 1 or 3 values, got {len(args.scale)}: {args.scale}"
        )

    # ---- Paths ---------------------------------------------------------------
    input_path = Path(args.input).expanduser().resolve()
    if not input_path.exists():
        raise FileNotFoundError(f"Input mesh not found: {input_path}")

    if args.output:
        output_path = Path(args.output).expanduser().resolve()
    else:
        suffix = input_path.suffix
        output_path = input_path.with_name(f"{input_path.stem}_scaled{suffix}")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    # ---- Load ----------------------------------------------------------------
    mesh = trimesh.load(str(input_path), force="mesh", process=False)
    if not isinstance(mesh, trimesh.Trimesh):
        raise TypeError(f"Expected Trimesh from {input_path}, got {type(mesh)}")

    verts = np.asarray(mesh.vertices)
    print(f"Input : {input_path}")
    print(f"  vertices : {verts.shape[0]}")
    print(f"  faces    : {len(mesh.faces)}")
    print(f"  bbox min : {verts.min(axis=0).tolist()}")
    print(f"  bbox max : {verts.max(axis=0).tolist()}")
    print(f"  bbox size: {(verts.max(axis=0) - verts.min(axis=0)).tolist()}")

    # ---- Scale ---------------------------------------------------------------
    scaled = scale_mesh(mesh, scale, center_origin=args.center_origin)

    sv = np.asarray(scaled.vertices)
    print(f"\nScale  : {scale.tolist()}")
    print(f"Center : {'origin' if args.center_origin else 'bbox midpoint'}")
    print(f"\nOutput : {output_path}")
    print(f"  vertices : {sv.shape[0]}")
    print(f"  faces    : {len(scaled.faces)}")
    print(f"  bbox min : {sv.min(axis=0).tolist()}")
    print(f"  bbox max : {sv.max(axis=0).tolist()}")
    print(f"  bbox size: {(sv.max(axis=0) - sv.min(axis=0)).tolist()}")

    # ---- Export --------------------------------------------------------------
    if args.output_format:
        file_type = args.output_format.lower().lstrip(".")
    else:
        file_type = output_path.suffix.lstrip(".")

    scaled.export(str(output_path), file_type=file_type)
    print(f"\nDone. Saved scaled mesh -> {output_path}")


if __name__ == "__main__":
    main()
