#!/usr/bin/env python3
import argparse
from pathlib import Path
from typing import List

import numpy as np
import trimesh


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export per-frame posed object meshes as .ply from FoundationPose pose txt files."
    )
    parser.add_argument("--mesh-file", required=True, help="Canonical object mesh file used by FoundationPose.")
    parser.add_argument("--pose-dir", required=True, help="Directory containing per-frame 4x4 pose txt files.")
    parser.add_argument("--output-dir", required=True, help="Directory to write posed mesh .ply files.")
    parser.add_argument(
        "--suffix",
        type=str,
        default="",
        help="Optional suffix appended to output basename, e.g. '_smoothed'.",
    )
    parser.add_argument(
        "--flip-yz",
        action="store_true",
        help="Invert Y and Z values of exported posed meshes.",
    )
    return parser.parse_args()


def _list_pose_files(pose_dir: Path) -> List[Path]:
    pose_files = sorted(pose_dir.glob("*.txt"), key=lambda p: p.stem)
    if not pose_files:
        raise FileNotFoundError(f"No pose txt files found in {pose_dir}")
    return pose_files


def main() -> None:
    args = parse_args()

    mesh_path = Path(args.mesh_file).resolve()
    pose_dir = Path(args.pose_dir).resolve()
    output_dir = Path(args.output_dir).resolve()

    if not mesh_path.exists():
        raise FileNotFoundError(f"Mesh file not found: {mesh_path}")
    if not pose_dir.exists():
        raise FileNotFoundError(f"Pose dir not found: {pose_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)

    base_mesh = trimesh.load(str(mesh_path), force="mesh", process=False)
    if not isinstance(base_mesh, trimesh.Trimesh):
        raise TypeError(f"Expected Trimesh after loading {mesh_path}, got {type(base_mesh)}")

    pose_files = _list_pose_files(pose_dir)
    written = 0
    for pose_file in pose_files:
        pose = np.loadtxt(str(pose_file)).reshape(4, 4).astype(np.float64)
        posed_mesh = base_mesh.copy()
        posed_mesh.apply_transform(pose)
        if args.flip_yz:
            verts = np.asarray(posed_mesh.vertices, dtype=np.float64).copy()
            verts[:, 1] *= -1.0
            verts[:, 2] *= -1.0
            posed_mesh.vertices = verts

        stem = pose_file.stem
        if args.suffix:
            stem = f"{stem}{args.suffix}"
        out_path = output_dir / f"{stem}.ply"
        posed_mesh.export(str(out_path), file_type="ply")
        written += 1

    mode = " (Y/Z flipped)" if args.flip_yz else ""
    print(f"Exported {written} posed meshes to {output_dir}{mode}")


if __name__ == "__main__":
    main()
