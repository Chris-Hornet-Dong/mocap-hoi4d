import argparse
import glob
import os
import re
from typing import Any

import cv2
import numpy as np
from tqdm import tqdm
from plyfile import PlyData, PlyElement


_FRAME_RE = re.compile(r"frame_(\d+)")


def _parse_frame_index(path: str) -> int:
    match = _FRAME_RE.search(os.path.basename(path))
    if not match:
        raise ValueError(f"Cannot parse frame index from {path}")
    return int(match.group(1))


def _load_depth_npz(path: str) -> dict[str, Any]:
    data = np.load(path, allow_pickle=False)
    return {key: data[key] for key in data.files}


def _load_union_mask(
    mask_dirs: list[str],
    frame_idx: int,
    target_shape: tuple[int, int],
    erode_ksize: int = 0,
) -> np.ndarray:
    union_mask = np.zeros(target_shape, dtype=np.uint8)

    for mask_dir in mask_dirs:
        pattern = os.path.join(mask_dir, f"frame_{frame_idx:05d}_obj_*.png")
        paths = sorted(glob.glob(pattern))
        for path in paths:
            mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if mask is None:
                continue
            if mask.shape != target_shape:
                mask = cv2.resize(mask, (target_shape[1], target_shape[0]), interpolation=cv2.INTER_NEAREST)
            union_mask = np.maximum(union_mask, (mask > 0).astype(np.uint8))

    if erode_ksize > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_ksize, erode_ksize))
        union_mask = cv2.erode(union_mask, kernel, iterations=1)

    return union_mask


def _smooth_depth_with_delta(
    prev_stat: float | None,
    curr_points: np.ndarray,
    mask: np.ndarray,
    alpha_mask: float,
) -> tuple[np.ndarray, float | None, float | None]:
    if mask.ndim != 2:
        raise ValueError(f"Mask must be 2D, got {mask.shape}")

    mask_bool = mask.astype(bool)
    if not mask_bool.any():
        return curr_points, prev_stat, None

    curr_depth = curr_points[..., 2]
    curr_stat = float(np.median(curr_depth[mask_bool]))

    if prev_stat is None:
        return curr_points, curr_stat, None

    smoothed_stat = alpha_mask * prev_stat + (1.0 - alpha_mask) * curr_stat
    delta = smoothed_stat - curr_stat

    smoothed_points = curr_points.copy()
    smoothed_points[..., 2] = curr_depth
    smoothed_points[..., 2][mask_bool] = curr_depth[mask_bool] + delta

    return smoothed_points, smoothed_stat, float(delta)


def _merge_with_mask_cleaned(mask: np.ndarray, mask_cleaned: np.ndarray) -> np.ndarray:
    if mask_cleaned.ndim == 3 and mask_cleaned.shape[-1] == 1:
        mask_cleaned = mask_cleaned[..., 0]
    if mask_cleaned.ndim != 2:
        raise ValueError(f"mask_cleaned must be 2D, got {mask_cleaned.shape}")

    if mask_cleaned.shape != mask.shape:
        mask_cleaned = cv2.resize(
            mask_cleaned.astype(np.float32),
            (mask.shape[1], mask.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )

    cleaned = (mask_cleaned > 0).astype(np.uint8)
    return (mask > 0).astype(np.uint8) * cleaned


def _convert_depth_to_mesh_coords(points: np.ndarray, disable_flip: bool = False) -> np.ndarray:
    if disable_flip:
        return points
    converted = points.copy()
    converted[..., 1] *= -1.0
    converted[..., 2] *= -1.0
    return converted


def smooth_video_depths(
    input_dir: str,
    mask_dirs: list[str],
    output_dir: str,
    alpha_mask: float,
    erode_ksize: int,
) -> None:
    depth_paths = sorted(glob.glob(os.path.join(input_dir, "frame_*.npz")))
    if not depth_paths:
        raise FileNotFoundError(f"No depth frames found in {input_dir}")

    os.makedirs(output_dir, exist_ok=True)

    prev_stat = None
    pbar = tqdm(depth_paths, desc="smoothing depths")
    for depth_path in pbar:
        frame_idx = _parse_frame_index(depth_path)
        data = _load_depth_npz(depth_path)
        if "points" not in data:
            raise KeyError(f"Missing 'points' in {depth_path}")

        points = data["points"]
        if points.ndim != 3 or points.shape[-1] != 3:
            raise ValueError(f"points must be (H, W, 3) in {depth_path}, got {points.shape}")

        # Smooth points.
        # mask = _load_union_mask(mask_dirs, frame_idx, points.shape[:2], erode_ksize)
        # mask = _merge_with_mask_cleaned(mask, data["mask_cleaned"])
        # smoothed_points, prev_stat, delta = _smooth_depth_with_delta(prev_stat, points, mask, alpha_mask)
        smoothed_points, prev_stat, delta = points, None, None
        smoothed_points = _convert_depth_to_mesh_coords(smoothed_points)

        # Save masked smooth points into ply.
        mask = _load_union_mask(mask_dirs, frame_idx, points.shape[:2])  # Don't erode for visualization
        mask = _merge_with_mask_cleaned(mask, data["mask_cleaned"])
        save_points_as_ply(
            ply_path=os.path.join(output_dir, f"frame_{frame_idx:06d}_masked.ply"),
            points=smoothed_points,
            colors=data["input_image"],
            mask=mask.astype(bool),
        )

        # data["points"] = smoothed_points
        # out_path = os.path.join(output_dir, os.path.basename(depth_path))
        # np.savez_compressed(out_path, **data)

        if delta is None:
            pbar.set_description(f"frame {frame_idx:06d} delta=nan")
        else:
            pbar.set_description(f"frame {frame_idx:06d} delta={delta:+.6f}")
 

def save_points_as_ply(ply_path: str, points: np.ndarray, colors: np.ndarray | None, mask: np.ndarray | None):
    points_np = points

    if colors is None:
        colors_np = None
    else:
        if colors.dtype == np.float32:
            colors_np = (colors * 255.0).clip(0, 255).astype(np.uint8)
        elif colors.dtype == np.uint8:
            colors_np = colors
        else:
            raise TypeError(f"Unknown dtype of colors: {colors.dtype}")

    if mask is None:
        valid_points = points_np.reshape(-1, 3)
        valid_colors = colors_np.reshape(-1, 3) if colors_np is not None else None
    else:
        mask_np = mask.astype(bool)
        valid_points = points_np[mask_np]
        valid_colors = colors_np[mask_np] if colors_np is not None else None

    vertex_dtype = np.dtype(
        [("x", "f4"), ("y", "f4"), ("z", "f4")] +
        ([("red", "u1"), ("green", "u1"), ("blue", "u1")] if valid_colors is not None else [])
    )
    vertices = np.empty(valid_points.shape[0], dtype=vertex_dtype)
    vertices["x"] = valid_points[:, 0]
    vertices["y"] = valid_points[:, 1]
    vertices["z"] = valid_points[:, 2]
    if valid_colors is not None:
        vertices["red"] = valid_colors[:, 0]
        vertices["green"] = valid_colors[:, 1]
        vertices["blue"] = valid_colors[:, 2]

    vertex_element = PlyElement.describe(vertices, "vertex")
    PlyData([vertex_element], text=False).write(ply_path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", type=str, required=True, help="Directory with depth frame_*.npz")
    ap.add_argument(
        "--mask-dir",
        type=str,
        action="append",
        required=True,
        help="Mask directory with frame_XXXXX_obj_YYYY.png (repeatable)",
    )
    ap.add_argument("--output-dir", type=str, required=True, help="Output directory for smoothed npz")
    ap.add_argument("--alpha-mask", type=float, default=0.85, help="EMA factor for mask depth")
    ap.add_argument("--erode-ksize", type=int, default=3, help="Erode kernel size for merged mask")
    args = ap.parse_args()

    smooth_video_depths(
        input_dir=args.input_dir,
        mask_dirs=args.mask_dir,
        output_dir=args.output_dir,
        alpha_mask=args.alpha_mask,
        erode_ksize=args.erode_ksize,
    )


if __name__ == "__main__":
    main()
