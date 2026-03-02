#!/usr/bin/env python3
import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import trimesh
import nvdiffrast.torch as dr


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Auto-tune mesh scale on first frame using FoundationPose registration + depth/mask consistency."
    )
    parser.add_argument("--mesh-file", required=True, help="Input object mesh path.")
    parser.add_argument("--scene-dir", required=True, help="Prepared FoundationPose scene directory.")
    parser.add_argument("--output-mesh", required=True, help="Output path for best scaled mesh.")
    parser.add_argument("--output-json", required=True, help="Output json with selected scale and candidate scores.")
    parser.add_argument("--est-refine-iter", type=int, default=5, help="Registration refine iterations for each scale.")
    parser.add_argument("--scale-min", type=float, default=0.90, help="Minimum scale in search range.")
    parser.add_argument("--scale-max", type=float, default=1.10, help="Maximum scale in search range.")
    parser.add_argument("--scale-steps", type=int, default=9, help="Number of scale candidates in [min, max].")
    parser.add_argument("--depth-norm", type=float, default=0.02, help="Depth normalization (meters) in combined loss.")
    return parser.parse_args()


def _scale_mesh(mesh: trimesh.Trimesh, scale: float) -> trimesh.Trimesh:
    out = mesh.copy()
    center = out.vertices.mean(axis=0)
    out.vertices = (out.vertices - center.reshape(1, 3)) * float(scale) + center.reshape(1, 3)
    return out


def _evaluate_pose(
    est,
    pose: np.ndarray,
    K: np.ndarray,
    depth_obs: np.ndarray,
    mask_obs: np.ndarray,
    depth_norm: float,
    glctx,
    render_fn,
) -> Dict[str, float]:
    h, w = depth_obs.shape[:2]
    ob_in_cam = torch.as_tensor(pose.reshape(1, 4, 4), dtype=torch.float, device="cuda")
    _, depth_pred_t, _ = render_fn(
        K=K,
        H=h,
        W=w,
        ob_in_cams=ob_in_cam,
        glctx=glctx,
        mesh_tensors=est.mesh_tensors,
    )
    depth_pred = depth_pred_t[0].detach().cpu().numpy().astype(np.float32)

    mask_pred = depth_pred > 1e-6
    mask_obs_b = mask_obs.astype(bool)
    union = np.logical_or(mask_obs_b, mask_pred)
    inter = np.logical_and(mask_obs_b, mask_pred)
    iou = float(inter.sum() / max(union.sum(), 1))

    valid_depth = mask_obs_b & mask_pred & (depth_obs > 1e-4)
    if valid_depth.sum() > 64:
        depth_mae = float(np.abs(depth_pred[valid_depth] - depth_obs[valid_depth]).mean())
    else:
        depth_mae = 1.0

    depth_norm = max(float(depth_norm), 1e-6)
    loss = (1.0 - iou) + (depth_mae / depth_norm)
    return {
        "iou": iou,
        "depth_mae": depth_mae,
        "loss": float(loss),
    }


def main() -> None:
    args = parse_args()

    foundationpose_dir = Path(__file__).resolve().parents[3] / "FoundationPose"
    if str(foundationpose_dir) not in sys.path:
        sys.path.insert(0, str(foundationpose_dir))

    from estimater import FoundationPose
    from datareader import YcbineoatReader
    from learning.training.predict_score import ScorePredictor
    from learning.training.predict_pose_refine import PoseRefinePredictor
    from Utils import nvdiffrast_render, set_seed, set_logging_format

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

    color = reader.get_color(0)
    depth = reader.get_depth(0).astype(np.float32)
    mask = reader.get_mask(0).astype(np.uint8)
    K = reader.K

    scorer = ScorePredictor()
    refiner = PoseRefinePredictor()
    glctx = dr.RasterizeCudaContext()

    init_mesh = _scale_mesh(base_mesh, 1.0)
    est = FoundationPose(
        model_pts=init_mesh.vertices,
        model_normals=init_mesh.vertex_normals,
        mesh=init_mesh,
        scorer=scorer,
        refiner=refiner,
        debug_dir=str(output_mesh.parent),
        debug=0,
        glctx=glctx,
    )

    scales = np.linspace(float(args.scale_min), float(args.scale_max), int(args.scale_steps)).astype(np.float64)
    results: List[Dict[str, float]] = []

    for s in scales:
        mesh_s = _scale_mesh(base_mesh, float(s))
        est.reset_object(
            model_pts=mesh_s.vertices.copy(),
            model_normals=mesh_s.vertex_normals.copy(),
            mesh=mesh_s,
        )
        pose = est.register(
            K=K,
            rgb=color,
            depth=depth,
            ob_mask=mask,
            iteration=int(args.est_refine_iter),
        )

        metrics = _evaluate_pose(
            est=est,
            pose=pose,
            K=K,
            depth_obs=depth,
            mask_obs=mask,
            depth_norm=float(args.depth_norm),
            glctx=glctx,
            render_fn=nvdiffrast_render,
        )
        result = {
            "scale": float(s),
            "iou": float(metrics["iou"]),
            "depth_mae": float(metrics["depth_mae"]),
            "loss": float(metrics["loss"]),
        }
        results.append(result)
        print(
            f"[auto_scale] scale={result['scale']:.6f}, "
            f"iou={result['iou']:.6f}, depth_mae={result['depth_mae']:.6f}, loss={result['loss']:.6f}"
        )

    if not results:
        raise RuntimeError("No valid scale candidate evaluated")

    best = min(results, key=lambda x: x["loss"])
    best_scale = float(best["scale"])
    best_mesh = _scale_mesh(base_mesh, best_scale)
    best_mesh.export(str(output_mesh), file_type="ply")

    summary = {
        "input_mesh": str(mesh_path),
        "scene_dir": str(scene_dir),
        "output_mesh": str(output_mesh),
        "best_scale": best_scale,
        "best_metrics": {
            "iou": float(best["iou"]),
            "depth_mae": float(best["depth_mae"]),
            "loss": float(best["loss"]),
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
