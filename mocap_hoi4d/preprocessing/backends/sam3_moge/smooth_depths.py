"""Depth map smoothing with mask-guided temporal filtering.

Migrated from ``_legacy/tools/smooth_video_depths.py``.
"""

from __future__ import annotations

import glob
import os
import re
from typing import Any

import cv2
import numpy as np
from plyfile import PlyData, PlyElement
from tqdm import tqdm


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
        for path in sorted(glob.glob(pattern)):
            mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if mask is None:
                continue
            if mask.shape != target_shape:
                mask = cv2.resize(mask, (target_shape[1], target_shape[0]),
                                  interpolation=cv2.INTER_NEAREST)
            union_mask = np.maximum(union_mask, (mask > 0).astype(np.uint8))

    if erode_ksize > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_ksize, erode_ksize))
        union_mask = cv2.erode(union_mask, kernel, iterations=1)

    return union_mask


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


def save_points_as_ply(
    ply_path: str,
    points: np.ndarray,
    colors: np.ndarray | None,
    mask: np.ndarray | None,
) -> None:
    """Save points as a PLY file (NumPy version)."""
    if colors is not None:
        if colors.dtype == np.float32:
            colors = (colors * 255.0).clip(0, 255).astype(np.uint8)
        elif colors.dtype != np.uint8:
            raise TypeError(f"Unknown colors dtype: {colors.dtype}")

    if mask is None:
        valid_pts = points.reshape(-1, 3)
        valid_clr = colors.reshape(-1, 3) if colors is not None else None
    else:
        mask_bool = mask.astype(bool)
        valid_pts = points[mask_bool]
        valid_clr = colors[mask_bool] if colors is not None else None

    vertex_dtype = np.dtype(
        [("x", "f4"), ("y", "f4"), ("z", "f4")]
        + ([("red", "u1"), ("green", "u1"), ("blue", "u1")] if valid_clr is not None else [])
    )
    vertices = np.empty(valid_pts.shape[0], dtype=vertex_dtype)
    vertices["x"] = valid_pts[:, 0]
    vertices["y"] = valid_pts[:, 1]
    vertices["z"] = valid_pts[:, 2]
    if valid_clr is not None:
        vertices["red"] = valid_clr[:, 0]
        vertices["green"] = valid_clr[:, 1]
        vertices["blue"] = valid_clr[:, 2]

    PlyData([PlyElement.describe(vertices, "vertex")], text=False).write(ply_path)


def smooth_video_depths(
    input_dir: str,
    mask_dirs: list[str],
    output_dir: str,
    alpha_mask: float = 0.85,
    erode_ksize: int = 3,
) -> None:
    """Smooth depth maps with temporal filtering and export masked PLY files."""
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
            raise ValueError(f"points must be (H, W, 3), got {points.shape}")

        # Currently smoothing is disabled (identity pass-through), keeping
        # the coordinate conversion step.
        smoothed_points = _convert_depth_to_mesh_coords(points)

        # Save masked smooth points as PLY
        mask = _load_union_mask(mask_dirs, frame_idx, points.shape[:2])
        mask = _merge_with_mask_cleaned(mask, data["mask_cleaned"])
        save_points_as_ply(
            ply_path=os.path.join(output_dir, f"frame_{frame_idx:06d}_masked.ply"),
            points=smoothed_points,
            colors=data["input_image"],
            mask=mask.astype(bool),
        )

        pbar.set_description(f"frame {frame_idx:06d}")
