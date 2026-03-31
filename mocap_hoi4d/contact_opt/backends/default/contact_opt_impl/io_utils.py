"""File I/O and data loading utilities for contact optimisation."""

from __future__ import annotations

import re
from pathlib import Path

import cv2
import numpy as np

_FRAME_RE = re.compile(r"(frame_)?(\d+)")
_FRAME_OBJ_RE = re.compile(r"frame_(\d+)_obj_(\d+)")


def _parse_frame_idx(name: str) -> int | None:
    m = _FRAME_RE.search(name)
    if m:
        return int(m.group(2))
    return None


def _parse_frame_and_obj(name: str) -> tuple[int | None, int | None]:
    """Parse ``frame_{idx}_obj_{obj_id}`` naming convention.

    Returns ``(frame_idx, obj_id)``.  Falls back to the simpler regex
    when the full pattern does not match (``obj_id`` will be ``None``).
    """
    m = _FRAME_OBJ_RE.search(name)
    if m:
        return int(m.group(1)), int(m.group(2))
    # Fallback: legacy naming without obj_id
    m2 = _FRAME_RE.search(name)
    if m2:
        return int(m2.group(2)), None
    return None, None


def _denormalize_intrinsics(norm_K: np.ndarray, h: int, w: int):
    k = norm_K.reshape(3, 3).astype(np.float64)
    k[0, 0] *= w
    k[0, 2] *= w
    k[1, 1] *= h
    k[1, 2] *= h
    return np.array([[k[0, 0], 0.0, k[0, 2]],
                     [0.0, k[1, 1], k[1, 2]],
                     [0.0, 0.0, 1.0]], dtype=np.float64)


def load_depth_and_intrinsics(path: Path) -> tuple[np.ndarray, np.ndarray]:
    data = np.load(path)
    depth = data["depth"]
    if "intrinsics_denormalized" in data:
        K = data["intrinsics_denormalized"]
    elif "intrinsics" in data:
        h, w = depth.shape[:2]
        K = _denormalize_intrinsics(data["intrinsics"], h, w)
    else:
        raise ValueError(f"No intrinsics in {path}")
    return depth, K


def depth_mask_to_points(depth, mask, K):
    """Convert masked depth to 3D points in OpenGL convention (y-up, z-backward)."""
    d = depth.copy()
    if mask.shape[:2] != d.shape[:2]:
        mask = cv2.resize(
            mask.astype(np.uint8),
            (d.shape[1], d.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )
    valid = (mask > 0) & (d > 1e-6)
    vs, us = np.where(valid)
    z = d[vs, us].astype(np.float64).reshape(-1)
    x = (us.astype(np.float64) - K[0, 2]) * z / K[0, 0]
    y = (vs.astype(np.float64) - K[1, 2]) * z / K[1, 1]
    pts = np.stack([x, y, z], axis=-1)
    # Camera convention (y-down, z-forward) -> OpenGL (y-up, z-backward)
    pts[:, 1] *= -1
    pts[:, 2] *= -1
    return pts


def scan_dir(
    directory,
    pattern,
    suffixes: tuple[str, ...],
    obj_id: int | None = None,
) -> dict[int, Path]:
    """Scan *directory* and return ``{frame_idx: path}`` for matching files.

    Parameters
    ----------
    obj_id : If given, only files whose name contains ``_obj_{obj_id:04d}``
        are included.  When the mask directory holds multiple objects this
        lets us select exactly the right one.  ``None`` means "accept all"
        (backwards-compatible behaviour, and also used for depth maps).
    """
    out: dict[int, Path] = {}
    for p in Path(directory).glob(pattern):
        if p.suffix.lower() not in suffixes:
            continue
        frame_idx, file_obj_id = _parse_frame_and_obj(p.stem)
        if frame_idx is None:
            continue
        # Filter by obj_id when requested
        if obj_id is not None and file_obj_id is not None and file_obj_id != obj_id:
            continue
        out[frame_idx] = p
    return out


def load_smpl_params(npz_path) -> tuple[dict[str, np.ndarray], np.ndarray]:
    loaded = np.load(npz_path, allow_pickle=True)
    params = {k: loaded[k] for k in loaded}

    # Determine num_frames
    num_frames = None
    for k in ("frame_names", "frame_indices"):
        if k in params:
            num_frames = len(params[k])
            break
    if num_frames is None:
        for k, v in params.items():
            if hasattr(v, "shape") and len(v.shape) >= 1 and v.dtype.kind in ("f", "i", "u"):
                num_frames = v.shape[0]
                break
    if num_frames is None:
        raise ValueError(f"Cannot infer frame count from {npz_path}")

    if "frame_indices" in params:
        frame_indices = params["frame_indices"].astype(np.int32)
    else:
        frame_indices = np.arange(num_frames, dtype=np.int32)

    return params, frame_indices


def load_object_poses(pose_dir) -> tuple[list[np.ndarray], list[int]]:
    pose_dir = Path(pose_dir)
    files = sorted(pose_dir.glob("*"), key=lambda p: p.name)
    poses = []
    frame_ids = []
    for p in files:
        idx = _parse_frame_idx(p.stem)
        if idx is None:
            continue
        pose = np.loadtxt(p).reshape(4, 4)
        poses.append(pose)
        frame_ids.append(idx)
    return poses, frame_ids


def _find_frame_image(frames_dir: Path | None, frame_idx: int) -> Path | None:
    if frames_dir is None:
        return None
    for fmt in (
        "{:05d}.jpg", "{:05d}.png",
        "frame_{:05d}.jpg", "frame_{:05d}.png",
        "{:06d}.jpg", "{:06d}.png",
        "frame_{:06d}.jpg", "frame_{:06d}.png",
    ):
        p = frames_dir / fmt.format(frame_idx)
        if p.exists():
            return p
    return None
