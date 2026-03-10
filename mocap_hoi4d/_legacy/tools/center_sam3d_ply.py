#!/usr/bin/env python3
import argparse
from pathlib import Path

import numpy as np
import trimesh


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Load SAM3D Objects .ply, move mesh center to origin, and save as object.ply."
    )
    parser.add_argument("--input-ply", required=True, help="Path to input .ply from SAM3D Objects.")
    parser.add_argument(
        "--output-ply",
        default="object.ply",
        help="Output .ply path (default: object.ply).",
    )
    parser.add_argument(
        "--output-offset-npy",
        default="",
        help="Output .npy path for removed center offset. Default: <output-ply stem>_center_offset.npy",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    input_ply = Path(args.input_ply).expanduser().resolve()
    output_ply = Path(args.output_ply).expanduser().resolve()
    output_offset_npy = (
        Path(args.output_offset_npy).expanduser().resolve()
        if args.output_offset_npy
        else output_ply.with_name(f"{output_ply.stem}_center_offset.npy")
    )

    if not input_ply.exists():
        raise FileNotFoundError(f"Input .ply not found: {input_ply}")

    mesh = trimesh.load(str(input_ply), force="mesh", process=False)
    if not isinstance(mesh, trimesh.Trimesh):
        raise TypeError(f"Expected Trimesh from {input_ply}, got {type(mesh)}")

    verts = np.asarray(mesh.vertices, dtype=np.float64)
    if verts.size == 0:
        raise ValueError(f"Mesh has no vertices: {input_ply}")

    center = (verts.min(axis=0) + verts.max(axis=0)) / 2.0
    verts_centered = verts - center[None, :]
    mesh.vertices = verts_centered.astype(np.float32)

    output_ply.parent.mkdir(parents=True, exist_ok=True)
    output_offset_npy.parent.mkdir(parents=True, exist_ok=True)

    mesh.export(str(output_ply), file_type="ply")
    np.save(str(output_offset_npy), center.astype(np.float32))

    print(f"Input: {input_ply}")
    print(f"Center moved to origin: {center.tolist()}")
    print(f"Saved mesh: {output_ply}")
    print(f"Saved center offset npy: {output_offset_npy}")


if __name__ == "__main__":
    main()
