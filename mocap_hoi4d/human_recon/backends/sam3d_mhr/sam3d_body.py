"""SAM3D-Body per-frame human mesh reconstruction.

Migrated from ``_legacy/tools/run_sam_3d_body.py``.
"""

from __future__ import annotations

import glob
import os
import re
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import tqdm


def _extract_frame_index(path: Path) -> int | None:
    stem = path.stem
    match = re.search(r"frame_(\d+)", stem)
    if match:
        return int(match.group(1))
    match = re.search(r"(\d+)$", stem)
    if match:
        return int(match.group(1))
    return None


def _list_frame_files(frames_dir: Path) -> list[Path]:
    candidates = sorted(frames_dir.glob("*.jpg")) + sorted(frames_dir.glob("*.png"))
    if not candidates:
        raise FileNotFoundError(f"No frame files in {frames_dir}")
    return sorted(candidates)


def _find_moge_npz(moge_dir: Path, frame_idx: int) -> Path | None:
    for fmt in [f"frame_{frame_idx:06d}.npz", f"frame_{frame_idx:05d}.npz",
                f"{frame_idx:06d}.npz", f"{frame_idx:05d}.npz"]:
        p = moge_dir / fmt
        if p.exists():
            return p
    return None


def _find_single_mask_path(masks_dir: Path, frame_idx: int) -> Path | None:
    for fmt in [f"frame_{frame_idx:06d}.png", f"frame_{frame_idx:05d}.png",
                f"{frame_idx:06d}.png", f"{frame_idx:05d}.png"]:
        p = masks_dir / fmt
        if p.exists():
            return p
    return None


def _merge_object_masks(masks_dir: Path, frame_idx: int, shape_hw: tuple[int, int]) -> np.ndarray | None:
    patterns = [
        masks_dir / f"frame_{frame_idx:06d}_obj_*.png",
        masks_dir / f"frame_{frame_idx:05d}_obj_*.png",
    ]
    mask_paths: list[Path] = []
    for pattern in patterns:
        mask_paths.extend(Path(p) for p in glob.glob(str(pattern)))

    if not mask_paths:
        return None

    merged = np.zeros(shape_hw, dtype=np.uint8)
    for mp in sorted(mask_paths):
        mask = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            continue
        if mask.shape != shape_hw:
            mask = cv2.resize(mask, (shape_hw[1], shape_hw[0]), interpolation=cv2.INTER_NEAREST)
        merged = np.maximum(merged, (mask > 127).astype(np.uint8) * 255)

    return merged if merged.any() else None


def _load_mask_for_frame(masks_dir: Path, frame_idx: int, shape_hw: tuple[int, int]) -> np.ndarray | None:
    single = _find_single_mask_path(masks_dir, frame_idx)
    if single is not None:
        mask = cv2.imread(str(single), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            return None
        if mask.shape != shape_hw:
            mask = cv2.resize(mask, (shape_hw[1], shape_hw[0]), interpolation=cv2.INTER_NEAREST)
        mask_bin = (mask > 127).astype(np.uint8) * 255
        return mask_bin if mask_bin.any() else None
    return _merge_object_masks(masks_dir, frame_idx, shape_hw)


def _build_cam_intrinsics(moge_npz_path: Path) -> torch.Tensor:
    data = np.load(moge_npz_path)
    if "intrinsics_denormalized" not in data:
        raise KeyError(f"Missing 'intrinsics_denormalized' in {moge_npz_path}")
    intrinsics = data["intrinsics_denormalized"]
    if intrinsics.shape != (3, 3):
        raise ValueError(f"Expected (3,3) intrinsics, got {intrinsics.shape}")
    return torch.from_numpy(intrinsics[None]).float()


def _export_preview_mp4(preview_frames: list[Path], out_path: Path, fps: float) -> None:
    if not preview_frames:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    concat_list = out_path.parent / "preview_frames.txt"
    with open(concat_list, "w") as f:
        for fp in preview_frames:
            f.write(f"file '{fp.resolve()}'\n")
    cmd = [
        "ffmpeg", "-y", "-f", "concat", "-safe", "0",
        "-r", str(fps), "-i", str(concat_list),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out_path),
    ]
    subprocess.run(cmd, check=True)


def run_sam3d_body(
    frames_dir: str,
    masks_dir: str,
    depth_dir: str,
    output_dir: str,
    model_path: str,
    sam_3d_body_dir: str,
    max_frames: int = 0,
    save_preview: bool = True,
    preview_fps: float = 30.0,
) -> None:
    """Run SAM3D-Body reconstruction on all frames.

    Parameters
    ----------
    frames_dir : str
        Directory with RGB frame images.
    masks_dir : str
        Directory with human mask PNGs.
    depth_dir : str
        Directory with MoGe depth ``.npz`` files.
    output_dir : str
        Output directory for meshes and previews.
    model_path : str
        SAM-3D-Body model path or HuggingFace repo ID.  **Required.**
    sam_3d_body_dir : str
        Path to the local sam-3d-body repository (for imports).  **Required.**
    """

    # Ensure sam-3d-body package is importable (needed by utils_sam_3d_body)
    sam_3d_body_resolved = str(Path(sam_3d_body_dir).expanduser().resolve())
    if not Path(sam_3d_body_resolved).is_dir():
        raise FileNotFoundError(
            f"sam_3d_body_dir not found: {sam_3d_body_dir} "
            f"(resolved to {sam_3d_body_resolved})"
        )
    if sam_3d_body_resolved not in sys.path:
        sys.path.insert(0, sam_3d_body_resolved)

    from .utils_sam_3d_body import setup_sam_3d_body, visualize_3d_mesh, save_mesh_results

    frames_p = Path(frames_dir).expanduser().resolve()
    masks_p = Path(masks_dir).expanduser().resolve()
    depth_p = Path(depth_dir).expanduser().resolve()
    output_p = Path(output_dir).expanduser().resolve()
    output_p.mkdir(parents=True, exist_ok=True)

    for d, name in [(frames_p, "frames"), (masks_p, "masks"), (depth_p, "depths")]:
        if not d.exists():
            raise FileNotFoundError(f"{name} directory not found: {d}")

    frame_files = _list_frame_files(frames_p)
    if max_frames > 0:
        frame_files = frame_files[:max_frames]

    print(f"Loading SAM 3D Body model from: {model_path}")
    estimator = setup_sam_3d_body(model_path)

    processed = 0
    skipped = 0
    preview_paths: list[Path] = []

    for frame_path in tqdm(frame_files, desc="[sam-3d-body] processing frames"):
        frame_idx = _extract_frame_index(frame_path)
        if frame_idx is None:
            skipped += 1
            continue

        image = cv2.imread(str(frame_path))
        if image is None:
            skipped += 1
            continue

        shape_hw = image.shape[:2]
        mask_bin = _load_mask_for_frame(masks_p, frame_idx, shape_hw)
        if mask_bin is None:
            skipped += 1
            continue

        moge_npz = _find_moge_npz(depth_p, frame_idx)
        if moge_npz is None:
            skipped += 1
            continue

        cam_int = _build_cam_intrinsics(moge_npz)

        coords = cv2.findNonZero(mask_bin)
        if coords is None:
            skipped += 1
            continue
        x, y, w, h = cv2.boundingRect(coords)
        bbox = np.array([[x, y, x + w, y + h]], dtype=np.float32)
        outputs = estimator.process_one_image(str(frame_path), bboxes=bbox, masks=mask_bin, cam_int=cam_int)
        if not outputs:
            skipped += 1
            continue

        frame_name = f"frame_{frame_idx:06d}"
        save_mesh_results(
            image, outputs, estimator.faces,
            str(output_p / "frames" / frame_name), frame_name,
        )

        if save_preview:
            previews = visualize_3d_mesh(image, outputs, estimator.faces)
            preview_dir = output_p / "preview"
            preview_dir.mkdir(parents=True, exist_ok=True)
            if previews:
                pp = preview_dir / f"{frame_name}.png"
                cv2.imwrite(str(pp), previews[0])
                preview_paths.append(pp)

        processed += 1

    if save_preview and preview_paths:
        _export_preview_mp4(preview_paths, output_p / "preview.mp4", fps=preview_fps)

    print(f"Done. Processed={processed}, Skipped={skipped}, Total={len(frame_files)}")
