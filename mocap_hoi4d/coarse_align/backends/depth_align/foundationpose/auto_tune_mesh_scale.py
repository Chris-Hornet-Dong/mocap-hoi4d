#!/usr/bin/env python3
import argparse
import json
import sys
import logging
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import trimesh
import nvdiffrast.torch as dr

# coarse_align/backends/depth_align/foundationpose/ → depth_align → backends → coarse_align → mocap_hoi4d → project_root
foundationpose_dir = Path(__file__).resolve().parents[5] / "external" / "FoundationPose"
if str(foundationpose_dir) not in sys.path:
    sys.path.insert(0, str(foundationpose_dir))

from estimater import FoundationPose
from datareader import YcbineoatReader
from learning.training.predict_score import ScorePredictor
from learning.training.predict_pose_refine import PoseRefinePredictor
from Utils import set_seed, set_logging_format


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Auto-tune mesh scale on first frame using FoundationPose registration + FoundationPose scorer."
    )
    parser.add_argument("--mesh-file", required=True, help="Input object mesh path.")
    parser.add_argument("--scene-dir", required=True, help="Prepared FoundationPose scene directory.")
    parser.add_argument("--output-mesh", required=True, help="Output path for best scaled mesh.")
    parser.add_argument("--output-json", required=True, help="Output json with selected scale and candidate scores.")
    parser.add_argument("--est-refine-iter", type=int, default=5, help="Registration refine iterations for each scale.")
    parser.add_argument("--scale-min", type=float, default=0.90, help="Minimum scale in search range.")
    parser.add_argument("--scale-max", type=float, default=1.10, help="Maximum scale in search range.")
    parser.add_argument("--scale-steps", type=int, default=20, help="Number of scale candidates in [min, max].")
    return parser.parse_args()


def _scale_mesh(mesh: trimesh.Trimesh, scale: float) -> trimesh.Trimesh:
    out = mesh.copy()
    center = out.vertices.mean(axis=0)
    out.vertices = (out.vertices - center.reshape(1, 3)) * float(scale) + center.reshape(1, 3)
    return out


def main() -> None:
    args = parse_args()

    set_logging_format()
    set_seed(0)

    mesh_path = Path(args.mesh_file).resolve()
    scene_dir = Path(args.scene_dir).resolve()
    output_mesh = Path(args.output_mesh).resolve()
    output_json = Path(args.output_json).resolve()

    if not mesh_path.exists():
        raise FileNotFoundError(f"Mesh file not found: {mesh_path}")
    if not scene_dir.exists():
        raise FileNotFoundError(f"Scene dir not found: {scene_dir}")

    output_mesh.parent.mkdir(parents=True, exist_ok=True)
    output_json.parent.mkdir(parents=True, exist_ok=True)

    if args.scale_steps < 2:
        raise ValueError(f"scale-steps must be >= 2, got {args.scale_steps}")
    if args.scale_min <= 0 or args.scale_max <= 0:
        raise ValueError("scale-min and scale-max must be positive")

    base_mesh = trimesh.load(str(mesh_path), force="mesh", process=False)
    if not isinstance(base_mesh, trimesh.Trimesh):
        raise TypeError(f"Expected Trimesh from {mesh_path}, got {type(base_mesh)}")

    reader = YcbineoatReader(video_dir=str(scene_dir), shorter_side=None, zfar=np.inf)
    if len(reader.color_files) == 0:
        raise RuntimeError(f"No RGB frames under {scene_dir}/rgb")

    # TODO: As an argument.
    iframe = 0

    color = reader.get_color(iframe)
    depth = reader.get_depth(iframe).astype(np.float32)
    mask = reader.get_mask(iframe).astype(np.uint8)
    K = reader.K

    scales = np.linspace(float(args.scale_min), float(args.scale_max), int(args.scale_steps)).astype(np.float64)
    results: List[Dict[str, float]] = []

    glctx = dr.RasterizeCudaContext()

    scorer = ScorePredictor()
    refiner = PoseRefinePredictor()

    for s in scales:
        logging.info(f"Try scale {s}")
        init_mesh = _scale_mesh(base_mesh, float(s))
        est = FoundationPose(
            model_pts=init_mesh.vertices,
            model_normals=init_mesh.vertex_normals,
            mesh=init_mesh,
            scorer=scorer,
            refiner=refiner,
            debug_dir=str(output_mesh.parent / "try_scales" / f"{s:06f}"),
            debug=2,
            glctx=glctx,
        )
        pose = est.register(
            K=K,
            rgb=color,
            depth=depth,
            ob_mask=mask,
            iteration=int(args.est_refine_iter),
        )

        logging.info(str(est.scores.shape))
        score = float(est.scores[0].item())

        result = {
            "scale": float(s),
            "score": score,
        }
        results.append(result)
        logging.info(f"[auto_scale] scale={result['scale']:.6f}, score={result['score']:.6f}")

    if not results:
        raise RuntimeError("No valid scale candidate evaluated")

    best = max(results, key=lambda x: x["score"])
    best_scale = float(best["scale"])
    best_mesh = _scale_mesh(base_mesh, best_scale)
    best_mesh.export(str(output_mesh), file_type="ply")

    summary = {
        "input_mesh": str(mesh_path),
        "scene_dir": str(scene_dir),
        "output_mesh": str(output_mesh),
        "best_scale": best_scale,
        "best_metrics": {
            "score": float(best["score"]),
        },
        "candidates": results,
    }
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"[auto_scale] Selected scale={best_scale:.6f}")
    print(f"[auto_scale] Scaled mesh -> {output_mesh}")
    print(f"[auto_scale] Report -> {output_json}")


if __name__ == "__main__":
    main()
