#!/usr/bin/env python3
import argparse
import re
from pathlib import Path
from typing import Optional


FRAME_PATTERN = re.compile(r"frame_(\d+)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare FoundationPose YCB-style scene (rgb/depth/masks/cam_K.txt) from video depth/masks outputs."
    )
    parser.add_argument("--mesh-file", required=True, help="Path to object mesh (for logging only).")
    parser.add_argument("--depth-dir", required=True, help="Directory with frame_*.npz files.")
    parser.add_argument("--mask-dir", required=True, help="Directory with frame masks.")
    parser.add_argument("--output-dir", required=True, help="Output directory root.")
    parser.add_argument("--scene-name", default="scene_from_video", help="Scene folder name under output dir.")
    parser.add_argument("--object-id", type=int, default=1, help="Object id used in mask filenames.")
    parser.add_argument("--frames-dir", default="", help="Directory with RGB frames.")
    parser.add_argument("--video-path", default="", help="Path to source video if frames-dir is not provided.")
    return parser.parse_args()


def parse_frame_idx(path: Path) -> int:
    match = FRAME_PATTERN.search(path.name)
    if match is None:
        raise ValueError(f"Could not parse frame index from {path}")
    return int(match.group(1))


def find_frame_image(frames_dir: Path, frame_idx: int) -> Optional[Path]:
    # Try the exact index first, then index+1 (handles 0-indexed depth
    # vs 1-indexed ffmpeg frames).
    for idx in (frame_idx, frame_idx + 1):
        candidates = [
            frames_dir / f"{idx:05d}.jpg",
            frames_dir / f"{idx:05d}.png",
            frames_dir / f"frame_{idx:05d}.jpg",
            frames_dir / f"frame_{idx:05d}.png",
            frames_dir / f"{idx:06d}.jpg",
            frames_dir / f"{idx:06d}.png",
            frames_dir / f"frame_{idx:06d}.jpg",
            frames_dir / f"frame_{idx:06d}.png",
        ]
        for candidate in candidates:
            if candidate.exists():
                return candidate
    return None


def find_mask(mask_dir: Path, frame_idx: int, object_id: int) -> Optional[Path]:
    candidates = [
        mask_dir / f"frame_{frame_idx:05d}_obj_{object_id:04d}.png",
        mask_dir / f"frame_{frame_idx:06d}_obj_{object_id:04d}.png",
        mask_dir / f"frame_{frame_idx:05d}.png",
        mask_dir / f"frame_{frame_idx:06d}.png",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def main() -> None:
    args = parse_args()
    import cv2
    import numpy as np

    mesh_file = Path(args.mesh_file)
    depth_dir = Path(args.depth_dir)
    mask_dir = Path(args.mask_dir)
    output_dir = Path(args.output_dir)
    frames_dir = Path(args.frames_dir) if args.frames_dir else None
    video_path = Path(args.video_path) if args.video_path else None

    scene_dir = output_dir / args.scene_name
    rgb_dir = scene_dir / "rgb"
    depth_png_dir = scene_dir / "depth"
    mask_png_dir = scene_dir / "masks"
    rgb_dir.mkdir(parents=True, exist_ok=True)
    depth_png_dir.mkdir(parents=True, exist_ok=True)
    mask_png_dir.mkdir(parents=True, exist_ok=True)

    depth_paths = sorted(depth_dir.glob("frame_*.npz"))
    if not depth_paths:
        raise FileNotFoundError(f"No frame_*.npz found in {depth_dir}")

    first_npz = np.load(depth_paths[0], allow_pickle=False)
    if "intrinsics_denormalized" in first_npz:
        intrinsics = np.asarray(first_npz["intrinsics_denormalized"], dtype=np.float64)
    elif "intrinsics" in first_npz:
        intrinsics = np.asarray(first_npz["intrinsics"], dtype=np.float64)
    else:
        raise KeyError(f"Missing intrinsics in {depth_paths[0]}")
    if intrinsics.shape != (3, 3):
        raise ValueError(f"Expected 3x3 intrinsics, got {intrinsics.shape} in {depth_paths[0]}")
    np.savetxt(scene_dir / "cam_K.txt", intrinsics.reshape(3, 3), fmt="%.9f")

    capture = None
    if frames_dir is None:
        if video_path is None:
            raise RuntimeError("Either --frames-dir or --video-path must be provided.")
        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            raise RuntimeError(f"Failed to open video: {video_path}")

    written = 0
    for depth_path in depth_paths:
        frame_idx = parse_frame_idx(depth_path)
        frame_name = f"{frame_idx:06d}"

        frame_data = np.load(depth_path, allow_pickle=False)
        if "points" not in frame_data:
            raise KeyError(f"Missing points in {depth_path}")
        points = np.asarray(frame_data["points"])
        if points.ndim != 3 or points.shape[-1] != 3:
            raise ValueError(f"Expected points shape (H,W,3), got {points.shape} in {depth_path}")

        depth_m = points[..., 2].astype(np.float32)
        depth_m[~np.isfinite(depth_m)] = 0.0
        depth_m[depth_m < 0.0] = 0.0
        depth_mm = np.clip(np.round(depth_m * 1000.0), 0, 65535).astype(np.uint16)
        cv2.imwrite(str(depth_png_dir / f"{frame_name}.png"), depth_mm)

        mask_path = find_mask(mask_dir, frame_idx, args.object_id)
        if mask_path is None:
            raise FileNotFoundError(
                f"No mask found for frame {frame_idx} and object_id {args.object_id} in {mask_dir}"
            )
        mask_img = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask_img is None:
            raise RuntimeError(f"Failed to read mask: {mask_path}")
        mask_bin = (mask_img > 0).astype(np.uint8) * 255
        cv2.imwrite(str(mask_png_dir / f"{frame_name}.png"), mask_bin)

        if frames_dir is not None:
            frame_path = find_frame_image(frames_dir, frame_idx)
            if frame_path is None:
                raise FileNotFoundError(
                    f"No RGB frame found for frame index {frame_idx} in {frames_dir}"
                )
            rgb = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
            if rgb is None:
                raise RuntimeError(f"Failed to read frame: {frame_path}")
        else:
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, rgb = capture.read()
            if not ok or rgb is None:
                raise RuntimeError(f"Failed to decode frame {frame_idx} from {video_path}")

        cv2.imwrite(str(rgb_dir / f"{frame_name}.png"), rgb)
        written += 1

    if capture is not None:
        capture.release()

    print(f"Prepared scene at {scene_dir} with {written} frames")
    print(f"Mesh: {mesh_file}")


if __name__ == "__main__":
    main()
