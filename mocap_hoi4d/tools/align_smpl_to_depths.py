import argparse
import glob
import importlib
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import smplx
import torch
import trimesh
from tqdm import tqdm


_FRAME_RE = re.compile(r"frame_(\d+)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Align per-frame SMPL/SMPL-X meshes to depth maps using human masks, "
            "then write aligned parameters and optional visualizations."
        )
    )
    parser.add_argument("--smpl-params-file", required=True, help="Input SMPL parameter .npz (from mhr_to_smpl.py)")
    parser.add_argument("--smpl-model-path", required=True, help="SMPL model root path used by smplx.create")
    parser.add_argument("--smpl-model-type", type=str, default="smplx", choices=["smpl", "smplx"])
    parser.add_argument("--gender", type=str, default="neutral", choices=["neutral", "male", "female"])
    parser.add_argument("--model-ext", type=str, default="npz", choices=["npz", "pkl"])
    parser.add_argument("--num-betas", type=int, default=10)
    parser.add_argument("--use-pca", action="store_true", help="Enable PCA hand pose for SMPL-X")
    parser.add_argument("--flat-hand-mean", action="store_true")

    parser.add_argument("--depth-dir", required=True, help="Directory with frame_*.npz from get_video_depths.py")
    parser.add_argument("--human-mask-dir", required=True, help="Directory with per-frame human masks")
    parser.add_argument("--frames-dir", default="", help="Optional RGB frames dir for preview overlays")
    parser.add_argument("--output-dir", required=True)

    parser.add_argument("--max-frames", type=int, default=0, help="0 means all available frames")
    parser.add_argument("--target-max-points", type=int, default=50000)
    parser.add_argument("--source-max-points", type=int, default=12000)
    parser.add_argument("--icp-iters", type=int, default=20)
    parser.add_argument("--max-correspondence-distance", type=float, default=0.12)
    parser.add_argument("--min-inliers", type=int, default=30)
    parser.add_argument("--disable-mesh-yz-flip", action="store_true")
    parser.add_argument("--temporal-init", action="store_true", help="Use previous-frame translation as initialization for translation smoothing/optimization")
    parser.add_argument("--temporal-smooth-weight", type=float, default=0.2, help="Temporal smoothing weight for translation only: pull current translation toward previous frame [0,1]")
    parser.add_argument("--max-translation-step", type=float, default=0.08, help="Max translation change per frame (scene units), <=0 to disable")
    parser.add_argument("--icp-step-cap", type=float, default=0.05, help="Max translation update per ICP iteration (scene units), <=0 to disable")
    parser.add_argument("--smooth-global-orient", action="store_true", help="Temporal smooth global_orient (axis-angle) across frames")
    parser.add_argument("--smooth-pose", action="store_true", help="Temporal smooth SMPL pose params (e.g., body_pose/hands/jaw/eyes)")
    parser.add_argument("--global-orient-smooth-alpha", type=float, default=0.8, help="EMA alpha for global_orient smoothing in [0,1]")
    parser.add_argument("--pose-smooth-alpha", type=float, default=0.8, help="EMA alpha for pose smoothing in [0,1]")

    parser.add_argument("--edge-sample", type=int, default=10000)
    parser.add_argument(
        "--preview-renderer",
        type=str,
        default="auto",
        choices=["auto", "sam3d", "wireframe"],
        help="Preview renderer: sam3d (better quality), wireframe (fast), auto (sam3d fallback to wireframe).",
    )
    parser.add_argument("--preview-fps", type=int, default=30)
    parser.add_argument("--no-preview-mp4", action="store_true")
    parser.add_argument("--no-posed-meshes", action="store_true")
    parser.add_argument(
        "--sam-3d-body-dir",
        default=os.path.expanduser("~/work/sam/sam-3d-body"),
        help="Path to local sam-3d-body repository.",
    )

    parser.add_argument("--device", type=str, default=("cuda" if torch.cuda.is_available() else "cpu"))
    return parser.parse_args()


def _parse_frame_idx_from_name(name: str) -> int | None:
    m = _FRAME_RE.search(name)
    if m is None:
        return None
    return int(m.group(1))


def _list_depth_paths(depth_dir: Path) -> list[Path]:
    paths = sorted(depth_dir.glob("frame_*.npz"))
    if not paths:
        raise FileNotFoundError(f"No frame_*.npz found in {depth_dir}")
    return paths


def _load_depth_npz(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    data = np.load(path, allow_pickle=False)
    if "points" not in data:
        raise KeyError(f"Missing 'points' in {path}")
    points = data["points"]
    if points.ndim != 3 or points.shape[-1] != 3:
        raise ValueError(f"points must be (H,W,3), got {points.shape} in {path}")

    if "intrinsics_denormalized" in data:
        intrinsics = data["intrinsics_denormalized"]
    elif "intrinsics" in data:
        intrinsics = data["intrinsics"]
        raise NotImplementedError("TODO: denormalize intrinsics")
    else:
        raise KeyError(f"Missing intrinsics in {path}")

    if intrinsics.shape != (3, 3):
        raise ValueError(f"intrinsics must be (3,3), got {intrinsics.shape} in {path}")

    mask_cleaned = data["mask_cleaned"] if "mask_cleaned" in data else None
    if mask_cleaned is not None:
        if mask_cleaned.ndim == 3 and mask_cleaned.shape[-1] == 1:
            mask_cleaned = mask_cleaned[..., 0]
        if mask_cleaned.shape != points.shape[:2]:
            mask_cleaned = cv2.resize(
                mask_cleaned.astype(np.float32),
                (points.shape[1], points.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )
        mask_cleaned = mask_cleaned > 0

    return points.astype(np.float64), intrinsics.astype(np.float64), mask_cleaned


def _load_human_mask(mask_dir: Path, frame_idx: int, shape_hw: tuple[int, int]) -> np.ndarray | None:
    candidates = [
        mask_dir / f"frame_{frame_idx:05d}_obj_0001.png",
        mask_dir / f"frame_{frame_idx:06d}_obj_0001.png",
        mask_dir / f"frame_{frame_idx:05d}.png",
        mask_dir / f"frame_{frame_idx:06d}.png",
    ]

    selected: Path | None = None
    for p in candidates:
        if p.exists():
            selected = p
            break

    if selected is None:
        wildcard_patterns = [
            f"frame_{frame_idx:05d}_obj_*.png",
            f"frame_{frame_idx:06d}_obj_*.png",
        ]
        wildcard_hits: list[str] = []
        for pattern in wildcard_patterns:
            wildcard_hits.extend(glob.glob(str(mask_dir / pattern)))
        wildcard_hits = sorted(wildcard_hits)
        if wildcard_hits:
            selected = Path(wildcard_hits[0])

    if selected is None:
        return None

    mask = cv2.imread(str(selected), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return None
    if mask.shape != shape_hw:
        mask = cv2.resize(mask, (shape_hw[1], shape_hw[0]), interpolation=cv2.INTER_NEAREST)
    mask = (mask > 0)
    if not mask.any():
        return None
    return mask


def _convert_depth_to_mesh_coords(points: np.ndarray, disable_flip: bool) -> np.ndarray:
    if disable_flip:
        return points
    converted = points.copy()
    converted[..., 1] *= -1.0
    converted[..., 2] *= -1.0
    return converted


def _convert_mesh_to_depth_coords(points: np.ndarray, disable_flip: bool) -> np.ndarray:
    if disable_flip:
        return points
    converted = points.copy()
    converted[..., 1] *= -1.0
    converted[..., 2] *= -1.0
    return converted


def _sample_points(points: np.ndarray, max_points: int, rng: np.random.Generator) -> np.ndarray:
    if points.shape[0] <= max_points:
        return points
    idx = rng.choice(points.shape[0], size=max_points, replace=False)
    return points[idx]


def _best_fit_transform(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    source_centroid = source.mean(axis=0)
    target_centroid = target.mean(axis=0)

    source_centered = source - source_centroid
    target_centered = target - target_centroid

    h = source_centered.T @ target_centered
    u, _, vt = np.linalg.svd(h)
    r = vt.T @ u.T

    if np.linalg.det(r) < 0:
        vt[-1, :] *= -1
        r = vt.T @ u.T

    t = target_centroid - r @ source_centroid
    return r, t


def _icp_rigid(
    source_points: np.ndarray,
    target_points: np.ndarray,
    init_r: np.ndarray,
    init_t: np.ndarray,
    max_iters: int,
    max_corr_dist: float,
) -> tuple[np.ndarray, np.ndarray, float, int]:
    if source_points.shape[0] == 0 or target_points.shape[0] == 0:
        return init_r, init_t, np.inf, 0

    scipy_spatial = importlib.import_module("scipy.spatial")
    tree = scipy_spatial.cKDTree(target_points)

    r = init_r.copy()
    t = init_t.copy()
    prev_rmse = np.inf
    inlier_count = 0

    for _ in range(max_iters):
        transformed = (source_points @ r.T) + t[None, :]
        distances, nn_idx = tree.query(transformed, k=1)

        inliers = np.isfinite(distances) & (distances < max_corr_dist)
        if int(inliers.sum()) < 20:
            break

        src_in = transformed[inliers]
        tgt_in = target_points[nn_idx[inliers]]

        delta_r, delta_t = _best_fit_transform(src_in, tgt_in)
        r = delta_r @ r
        t = delta_r @ t + delta_t

        rmse = float(np.sqrt(np.mean(distances[inliers] ** 2)))
        inlier_count = int(inliers.sum())
        if abs(prev_rmse - rmse) < 1e-6:
            prev_rmse = rmse
            break
        prev_rmse = rmse

    return r, t, prev_rmse, inlier_count


def _sample_mesh_surface_points(
    vertices: np.ndarray,
    faces: np.ndarray,
    num_points: int,
) -> np.ndarray:
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    sampled = mesh.sample(int(num_points))
    if isinstance(sampled, tuple):
        sampled = sampled[0]
    return np.asarray(sampled, dtype=np.float64)


def _icp_translation_to_mesh_surface(
    mesh_points_body: np.ndarray,
    target_points: np.ndarray,
    init_translation: np.ndarray,
    max_iters: int,
    max_corr_dist: float,
    min_inliers: int,
    icp_step_cap: float,
) -> tuple[np.ndarray, float, int]:
    if mesh_points_body.shape[0] == 0 or target_points.shape[0] == 0:
        return np.asarray(init_translation, dtype=np.float64), np.inf, 0

    scipy_spatial = importlib.import_module("scipy.spatial")
    t = np.asarray(init_translation, dtype=np.float64).reshape(3).copy()

    best_t = t.copy()
    best_rmse = np.inf
    best_inliers = 0

    for _ in range(max_iters):
        mesh_points = mesh_points_body + t[None, :]
        tree = scipy_spatial.cKDTree(mesh_points)
        dists, nn_idx = tree.query(target_points, k=1)

        inliers = np.isfinite(dists) & (dists < max_corr_dist)
        inlier_count = int(inliers.sum())
        if inlier_count < max(20, int(min_inliers)):
            break

        residual = target_points[inliers] - mesh_points[nn_idx[inliers]]
        dt = residual.mean(axis=0)

        if icp_step_cap > 0:
            dt_norm = float(np.linalg.norm(dt))
            if dt_norm > icp_step_cap and dt_norm > 1e-12:
                dt = dt * (icp_step_cap / dt_norm)

        t = t + dt

        rmse = float(np.sqrt(np.mean(dists[inliers] ** 2)))
        if rmse < best_rmse:
            best_rmse = rmse
            best_t = t.copy()
            best_inliers = inlier_count

        if float(np.linalg.norm(dt)) < 1e-5:
            break

    return best_t, best_rmse, best_inliers


def _apply_temporal_smoothing(
    current_translation: np.ndarray,
    prev_translation: np.ndarray,
    smooth_weight: float,
    max_step: float,
) -> np.ndarray:
    w = float(np.clip(smooth_weight, 0.0, 1.0))
    t = (1.0 - w) * np.asarray(current_translation, dtype=np.float64) + w * np.asarray(prev_translation, dtype=np.float64)

    if max_step > 0:
        delta = t - np.asarray(prev_translation, dtype=np.float64)
        delta_norm = float(np.linalg.norm(delta))
        if delta_norm > max_step and delta_norm > 1e-12:
            t = np.asarray(prev_translation, dtype=np.float64) + delta * (max_step / delta_norm)

    return t.astype(np.float64)


def _project_points(points: np.ndarray, intrinsics: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = points[:, 0]
    y = points[:, 1]
    z = points[:, 2]

    valid = np.isfinite(z) & (z > 1e-6)
    z_safe = np.where(valid, z, 1.0)

    fx, fy = intrinsics[0, 0], intrinsics[1, 1]
    cx, cy = intrinsics[0, 2], intrinsics[1, 2]

    u = fx * (x / z_safe) + cx
    v = fy * (y / z_safe) + cy
    uv = np.stack([u, v], axis=1)
    return uv, valid


def _build_edges(faces: np.ndarray, edge_sample: int) -> np.ndarray:
    edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    edges = np.sort(edges, axis=1)
    edges = np.unique(edges, axis=0)
    if edges.shape[0] <= edge_sample:
        return edges
    idx = np.linspace(0, edges.shape[0] - 1, edge_sample).astype(np.int32)
    return edges[idx]


def _draw_mesh_overlay(
    frame_bgr: np.ndarray,
    vertices_depth_coords: np.ndarray,
    edges: np.ndarray,
    intrinsics: np.ndarray,
) -> np.ndarray:
    overlay = frame_bgr.copy()
    uv, valid = _project_points(vertices_depth_coords, intrinsics)
    uv_int = np.round(uv).astype(np.int32)
    h, w = overlay.shape[:2]

    for i0, i1 in edges:
        if not (valid[i0] and valid[i1]):
            continue
        p0 = uv_int[i0]
        p1 = uv_int[i1]
        if ((p0[0] < -w or p0[0] > 2 * w or p0[1] < -h or p0[1] > 2 * h) and
                (p1[0] < -w or p1[0] > 2 * w or p1[1] < -h or p1[1] > 2 * h)):
            continue
        cv2.line(overlay, tuple(p0), tuple(p1), (0, 255, 0), 1, lineType=cv2.LINE_AA)

    return overlay


def _render_sam3d_overlay(
    frame_bgr: np.ndarray,
    vertices_depth_coords: np.ndarray,
    faces: np.ndarray,
    intrinsics: np.ndarray,
) -> np.ndarray:
    from sam_3d_body.visualization.renderer import Renderer

    light_blue = (0.65098039, 0.74117647, 0.85882353)
    fx = float(intrinsics[0, 0])
    fy = float(intrinsics[1, 1])
    focal = 0.5 * (fx + fy)

    renderer = Renderer(focal_length=float(focal), faces=faces.astype(np.int32))
    rendered = renderer(
        vertices_depth_coords.astype(np.float32),
        np.zeros(3, dtype=np.float32),
        frame_bgr.copy(),
        mesh_base_color=light_blue,
        scene_bg_color=(1, 1, 1),
    )
    return np.clip(rendered * 255.0, 0, 255).astype(np.uint8)


def _render_preview(
    frame_bgr: np.ndarray,
    vertices_depth_coords: np.ndarray,
    faces: np.ndarray,
    edges: np.ndarray,
    intrinsics: np.ndarray,
    render_mode: str,
) -> np.ndarray:
    if render_mode == "wireframe":
        overlay_only = _draw_mesh_overlay(frame_bgr, vertices_depth_coords, edges, intrinsics)
    else:
        try:
            overlay_only = _render_sam3d_overlay(
                frame_bgr=frame_bgr,
                vertices_depth_coords=vertices_depth_coords,
                faces=faces,
                intrinsics=intrinsics,
            )
        except Exception:
            if render_mode == "sam3d":
                raise
            overlay_only = _draw_mesh_overlay(frame_bgr, vertices_depth_coords, edges, intrinsics)

    return np.concatenate([frame_bgr, overlay_only], axis=1)


def _export_preview_video(preview_dir: Path, output_mp4: Path, fps: int) -> None:
    cmd = [
        "ffmpeg",
        "-y",
        "-framerate",
        str(fps),
        "-i",
        str(preview_dir / "frame_%06d.png"),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(output_mp4),
    ]
    subprocess.run(cmd, check=True)


def _find_frame_image(frames_dir: Path, frame_idx: int) -> Path | None:
    candidates = [
        frames_dir / f"{frame_idx:05d}.jpg",
        frames_dir / f"{frame_idx:05d}.png",
        frames_dir / f"frame_{frame_idx:05d}.jpg",
        frames_dir / f"frame_{frame_idx:05d}.png",
        frames_dir / f"{frame_idx:06d}.jpg",
        frames_dir / f"{frame_idx:06d}.png",
        frames_dir / f"frame_{frame_idx:06d}.jpg",
        frames_dir / f"frame_{frame_idx:06d}.png",
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def _to_torch_frame_param(arr: np.ndarray, frame_idx: int, device: str) -> torch.Tensor:
    idx = min(frame_idx, arr.shape[0] - 1)
    return torch.as_tensor(arr[idx:idx + 1], device=device, dtype=torch.float32)


def _build_smpl_kwargs(
    params: dict[str, np.ndarray],
    frame_idx: int,
    smpl_model_type: str,
    smpl_model: Any,
    device: str,
) -> dict[str, torch.Tensor]:
    kwargs: dict[str, torch.Tensor] = {}

    required_common = ["betas", "body_pose", "global_orient", "transl"]
    for key in required_common:
        if key not in params:
            raise KeyError(f"Missing required SMPL parameter '{key}' in input npz")
        kwargs[key] = _to_torch_frame_param(params[key], frame_idx, device)

    if smpl_model_type == "smplx":
        batch_size = 1
        hand_pose_dim = 6 if bool(getattr(smpl_model, "use_pca", False)) else 45
        expr_dim = int(getattr(smpl_model, "num_expression_coeffs", 10))

        kwargs["left_hand_pose"] = (
            _to_torch_frame_param(params["left_hand_pose"], frame_idx, device)
            if "left_hand_pose" in params
            else torch.zeros((batch_size, hand_pose_dim), device=device, dtype=torch.float32)
        )
        kwargs["right_hand_pose"] = (
            _to_torch_frame_param(params["right_hand_pose"], frame_idx, device)
            if "right_hand_pose" in params
            else torch.zeros((batch_size, hand_pose_dim), device=device, dtype=torch.float32)
        )
        kwargs["jaw_pose"] = (
            _to_torch_frame_param(params["jaw_pose"], frame_idx, device)
            if "jaw_pose" in params
            else torch.zeros((batch_size, 1, 3), device=device, dtype=torch.float32)
        )
        kwargs["leye_pose"] = (
            _to_torch_frame_param(params["leye_pose"], frame_idx, device)
            if "leye_pose" in params
            else torch.zeros((batch_size, 1, 3), device=device, dtype=torch.float32)
        )
        kwargs["reye_pose"] = (
            _to_torch_frame_param(params["reye_pose"], frame_idx, device)
            if "reye_pose" in params
            else torch.zeros((batch_size, 1, 3), device=device, dtype=torch.float32)
        )
        kwargs["expression"] = (
            _to_torch_frame_param(params["expression"], frame_idx, device)
            if "expression" in params
            else torch.zeros((batch_size, expr_dim), device=device, dtype=torch.float32)
        )

    return kwargs


def _load_smpl_params(npz_path: Path) -> tuple[dict[str, np.ndarray], np.ndarray]:
    with np.load(npz_path, allow_pickle=True) as data:
        loaded: dict[str, np.ndarray] = {k: data[k] for k in data.files}

    num_frames: int | None = None
    for key, arr in loaded.items():
        if key in ("frame_names", "frame_indices"):
            continue
        if np.asarray(arr).ndim >= 1:
            num_frames = int(np.asarray(arr).shape[0])
            break
    if num_frames is None:
        raise ValueError(f"Cannot infer number of frames from {npz_path}")

    if "frame_indices" in loaded:
        frame_indices = np.asarray(loaded["frame_indices"], dtype=np.int32).reshape(-1)
        if frame_indices.shape[0] != num_frames:
            raise ValueError("frame_indices length does not match parameter frame count")
    elif "frame_names" in loaded:
        names = loaded["frame_names"]
        frame_indices_list: list[int] = []
        for n in names.tolist():
            idx = _parse_frame_idx_from_name(str(n))
            frame_indices_list.append(len(frame_indices_list) if idx is None else idx)
        frame_indices = np.asarray(frame_indices_list, dtype=np.int32)
    else:
        frame_indices = np.arange(num_frames, dtype=np.int32)

    params: dict[str, np.ndarray] = {}
    for key, arr in loaded.items():
        if key in ("frame_names", "frame_indices"):
            continue
        arr_np = np.asarray(arr)
        if arr_np.dtype.kind in ("f", "i", "u"):
            params[key] = arr_np.astype(np.float32)
        else:
            params[key] = arr_np

    return params, frame_indices


def _axis_angle_to_matrix(axis_angle: np.ndarray) -> np.ndarray:
    vec = np.asarray(axis_angle, dtype=np.float64).reshape(3)
    rmat, _ = cv2.Rodrigues(vec)
    return rmat


def _matrix_to_axis_angle(rmat: np.ndarray) -> np.ndarray:
    vec, _ = cv2.Rodrigues(np.asarray(rmat, dtype=np.float64))
    return vec.reshape(3)


def _compose_global_transform(
    old_global_orient: np.ndarray,
    old_transl: np.ndarray,
    delta_r: np.ndarray,
    delta_t: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    r_old = _axis_angle_to_matrix(old_global_orient)
    r_new = delta_r @ r_old
    t_new = delta_r @ np.asarray(old_transl, dtype=np.float64).reshape(3) + np.asarray(delta_t, dtype=np.float64).reshape(3)
    aa_new = _matrix_to_axis_angle(r_new).astype(np.float32)
    return aa_new, t_new.astype(np.float32)


def _smooth_axis_angle_vector(curr_vec: np.ndarray, prev_vec: np.ndarray, alpha: float) -> np.ndarray:
    a = float(np.clip(alpha, 0.0, 1.0))
    r_prev = _axis_angle_to_matrix(prev_vec)
    r_curr = _axis_angle_to_matrix(curr_vec)
    r_delta = r_prev.T @ r_curr
    delta_vec = _matrix_to_axis_angle(r_delta)
    r_step = _axis_angle_to_matrix((1.0 - a) * delta_vec)
    r_new = r_prev @ r_step
    return _matrix_to_axis_angle(r_new).astype(np.float32)


def _smooth_axis_angle_frame(curr: np.ndarray, prev: np.ndarray, alpha: float) -> np.ndarray:
    curr_np = np.asarray(curr, dtype=np.float32)
    prev_np = np.asarray(prev, dtype=np.float32)
    orig_shape = curr_np.shape

    curr_flat = curr_np.reshape(-1, 3)
    prev_flat = prev_np.reshape(-1, 3)
    if curr_flat.shape != prev_flat.shape:
        return curr_np

    out = np.zeros_like(curr_flat, dtype=np.float32)
    for i in range(curr_flat.shape[0]):
        out[i] = _smooth_axis_angle_vector(curr_flat[i], prev_flat[i], alpha)
    return out.reshape(orig_shape).astype(np.float32)


def _apply_pose_smoothing_inplace(
    params: dict[str, np.ndarray],
    frame_idx: int,
    prev_pose_cache: dict[str, np.ndarray],
    smooth_global_orient: bool,
    smooth_pose: bool,
    global_orient_alpha: float,
    pose_alpha: float,
) -> None:
    if smooth_global_orient and "global_orient" in params and frame_idx > 0:
        curr_go = np.asarray(params["global_orient"][frame_idx], dtype=np.float32)
        prev_go = prev_pose_cache.get("global_orient")
        if prev_go is not None:
            params["global_orient"][frame_idx] = _smooth_axis_angle_frame(curr_go, prev_go, global_orient_alpha)

    if smooth_pose and frame_idx > 0:
        pose_keys = ["body_pose", "left_hand_pose", "right_hand_pose", "jaw_pose", "leye_pose", "reye_pose"]
        for key in pose_keys:
            if key not in params:
                continue
            curr_pose = np.asarray(params[key][frame_idx], dtype=np.float32)
            prev_pose = prev_pose_cache.get(key)
            if prev_pose is None:
                continue
            if curr_pose.size % 3 != 0 or prev_pose.size % 3 != 0:
                continue
            params[key][frame_idx] = _smooth_axis_angle_frame(curr_pose, prev_pose, pose_alpha)

    if "global_orient" in params:
        prev_pose_cache["global_orient"] = np.asarray(params["global_orient"][frame_idx], dtype=np.float32).copy()
    for key in ["body_pose", "left_hand_pose", "right_hand_pose", "jaw_pose", "leye_pose", "reye_pose"]:
        if key in params:
            prev_pose_cache[key] = np.asarray(params[key][frame_idx], dtype=np.float32).copy()


def main() -> None:
    args = parse_args()

    sam_3d_body_dir = os.path.expanduser(args.sam_3d_body_dir)
    if sam_3d_body_dir not in sys.path:
        sys.path.insert(0, sam_3d_body_dir)

    smpl_params_path = Path(args.smpl_params_file).expanduser().resolve()
    smpl_model_path = Path(args.smpl_model_path).expanduser().resolve()
    depth_dir = Path(args.depth_dir).expanduser().resolve()
    mask_dir = Path(args.human_mask_dir).expanduser().resolve()
    frames_dir = Path(args.frames_dir).expanduser().resolve() if args.frames_dir else None
    output_dir = Path(args.output_dir).expanduser().resolve()

    if not smpl_params_path.exists():
        raise FileNotFoundError(f"--smpl-params-file does not exist: {smpl_params_path}")
    if not smpl_model_path.exists():
        raise FileNotFoundError(f"--smpl-model-path does not exist: {smpl_model_path}")
    if not depth_dir.exists():
        raise FileNotFoundError(f"--depth-dir does not exist: {depth_dir}")
    if not mask_dir.exists():
        raise FileNotFoundError(f"--human-mask-dir does not exist: {mask_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    preview_dir = output_dir / "preview_frames"
    preview_dir.mkdir(parents=True, exist_ok=True)
    for stale in preview_dir.glob("frame_*.png"):
        stale.unlink()
    posed_meshes_dir = output_dir / "posed_meshes"
    posed_meshes_dir.mkdir(parents=True, exist_ok=True)

    params, param_frame_indices = _load_smpl_params(smpl_params_path)
    num_param_frames = len(param_frame_indices)

    smpl_model = smplx.create(
        model_path=str(smpl_model_path),
        model_type=args.smpl_model_type,
        gender=args.gender,
        ext=args.model_ext,
        num_betas=int(args.num_betas),
        use_pca=bool(args.use_pca),
        flat_hand_mean=bool(args.flat_hand_mean),
    ).to(args.device)

    depth_paths = _list_depth_paths(depth_dir)
    frame_to_depth = {int(_parse_frame_idx_from_name(p.name)): p for p in depth_paths}

    if args.max_frames > 0:
        selected_param_ids = list(range(min(num_param_frames, args.max_frames)))
    else:
        selected_param_ids = list(range(num_param_frames))

    aligned_params: dict[str, np.ndarray] = {k: v.copy() for k, v in params.items()}

    rng = np.random.default_rng(0)
    smpl_faces = np.asarray(smpl_model.faces, dtype=np.int32)
    smpl_edges = _build_edges(smpl_faces, args.edge_sample)

    processed_frame_indices: list[int] = []
    valid_flags: list[bool] = []
    rmses: list[float] = []
    inlier_counts: list[int] = []

    prev_translation: np.ndarray | None = None
    prev_pose_cache: dict[str, np.ndarray] = {}

    for seq_idx, param_i in enumerate(tqdm(selected_param_ids, desc="align smpl transl")):
        frame_idx = int(param_frame_indices[param_i])
        depth_path = frame_to_depth.get(frame_idx)

        processed_frame_indices.append(frame_idx)

        if depth_path is None:
            valid_flags.append(False)
            rmses.append(np.inf)
            inlier_counts.append(0)
            continue

        smpl_kwargs = _build_smpl_kwargs(
            params=aligned_params,
            frame_idx=param_i,
            smpl_model_type=args.smpl_model_type,
            smpl_model=smpl_model,
            device=args.device,
        )

        with torch.no_grad():
            verts = smpl_model(**smpl_kwargs).vertices[0].detach().cpu().numpy().astype(np.float64)

        points, intrinsics, mask_cleaned = _load_depth_npz(depth_path)
        shape_hw = (int(points.shape[0]), int(points.shape[1]))
        human_mask = _load_human_mask(mask_dir, frame_idx, shape_hw)

        valid_depth = np.isfinite(points[..., 2])
        if mask_cleaned is not None:
            valid_depth = valid_depth & mask_cleaned
        if human_mask is not None:
            valid_depth = valid_depth & human_mask
        else:
            valid_depth = np.zeros_like(valid_depth, dtype=bool)

        target_points = _convert_depth_to_mesh_coords(points, args.disable_mesh_yz_flip)[valid_depth]
        if target_points.shape[0] > 0:
            target_points = _sample_points(target_points, args.target_max_points, rng)

        old_translation = np.asarray(aligned_params["transl"][param_i], dtype=np.float64).reshape(3)
        mesh_surface_points = _sample_mesh_surface_points(
            vertices=verts,
            faces=smpl_faces,
            num_points=max(256, int(args.source_max_points)),
        )
        mesh_points_body = mesh_surface_points - old_translation[None, :]

        ok = target_points.shape[0] >= max(args.min_inliers, 20)
        rmse = np.inf
        inliers = 0

        init_translation = old_translation.copy()
        if args.temporal_init and prev_translation is not None:
            init_translation = prev_translation.copy()

        optimized_translation = init_translation.copy()
        if ok:
            optimized_translation, rmse, inliers = _icp_translation_to_mesh_surface(
                mesh_points_body=mesh_points_body,
                target_points=target_points,
                init_translation=init_translation,
                max_iters=int(args.icp_iters),
                max_corr_dist=float(args.max_correspondence_distance),
                min_inliers=int(args.min_inliers),
                icp_step_cap=float(args.icp_step_cap),
            )
            ok = bool(np.isfinite(rmse) and inliers >= args.min_inliers)

        if ok:
            if prev_translation is not None:
                optimized_translation = _apply_temporal_smoothing(
                    current_translation=optimized_translation,
                    prev_translation=prev_translation,
                    smooth_weight=float(args.temporal_smooth_weight),
                    max_step=float(args.max_translation_step),
                )
            aligned_params["transl"][param_i] = optimized_translation.astype(np.float32)
            prev_translation = optimized_translation.copy()
        else:
            if prev_translation is None:
                prev_translation = old_translation.copy()

        valid_flags.append(bool(ok))
        rmses.append(float(rmse))
        inlier_counts.append(int(inliers))

        _apply_pose_smoothing_inplace(
            params=aligned_params,
            frame_idx=param_i,
            prev_pose_cache=prev_pose_cache,
            smooth_global_orient=bool(args.smooth_global_orient),
            smooth_pose=bool(args.smooth_pose),
            global_orient_alpha=float(args.global_orient_smooth_alpha),
            pose_alpha=float(args.pose_smooth_alpha),
        )

        smpl_kwargs_after = _build_smpl_kwargs(
            params=aligned_params,
            frame_idx=param_i,
            smpl_model_type=args.smpl_model_type,
            smpl_model=smpl_model,
            device=args.device,
        )
        with torch.no_grad():
            verts_aligned = smpl_model(**smpl_kwargs_after).vertices[0].detach().cpu().numpy().astype(np.float64)

        if not args.no_posed_meshes:
            mesh_out = trimesh.Trimesh(vertices=verts_aligned, faces=smpl_faces, process=False)
            mesh_out.export(str(posed_meshes_dir / f"frame_{frame_idx:06d}.ply"))

        if frames_dir is not None and frames_dir.exists():
            frame_path = _find_frame_image(frames_dir, frame_idx)
            if frame_path is not None:
                frame_bgr = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
                if frame_bgr is not None:
                    verts_depth = _convert_mesh_to_depth_coords(verts_aligned, args.disable_mesh_yz_flip)
                    overlay = _render_preview(
                        frame_bgr=frame_bgr,
                        vertices_depth_coords=verts_depth,
                        faces=smpl_faces,
                        edges=smpl_edges,
                        intrinsics=intrinsics,
                        render_mode=args.preview_renderer,
                    )
                    text = f"frame={frame_idx:06d} inliers={inliers} rmse={rmse:.4f}" if np.isfinite(rmse) else f"frame={frame_idx:06d} invalid"
                    cv2.putText(
                        overlay,
                        text,
                        (10, 28),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 0),
                        2,
                        lineType=cv2.LINE_AA,
                    )
                    cv2.imwrite(str(preview_dir / f"frame_{seq_idx:06d}.png"), overlay)

    out_npz = output_dir / "smpl_params_aligned.npz"
    save_dict: dict[str, Any] = {
        "frame_indices": np.asarray(param_frame_indices, dtype=np.int32),
        "aligned_frame_indices": np.asarray(processed_frame_indices, dtype=np.int32),
        "aligned_valid": np.asarray(valid_flags, dtype=bool),
        "aligned_rmse": np.asarray(rmses, dtype=np.float32),
        "aligned_inlier_count": np.asarray(inlier_counts, dtype=np.int32),
        **aligned_params,
    }
    np.savez_compressed(out_npz, **save_dict)

    print(f"Saved aligned parameters: {out_npz}")
    if not args.no_posed_meshes:
        print(f"Saved posed meshes: {posed_meshes_dir}")

    if frames_dir is not None and frames_dir.exists() and not args.no_preview_mp4:
        preview_mp4 = output_dir / "smpl_overlay.mp4"
        _export_preview_video(preview_dir, preview_mp4, args.preview_fps)
        print(f"Saved preview video: {preview_mp4}")


if __name__ == "__main__":
    main()
