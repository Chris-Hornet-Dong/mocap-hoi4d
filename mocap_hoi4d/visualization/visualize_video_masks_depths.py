"""Visualize input video, masks, and depth maps side by side.

Usage:
    python -m mocap_hoi4d.visualization.visualize_video_masks_depths \
        --video-path /path/to/video.mp4 \
        --mask-dir /path/to/masks \
        --depth-dir /path/to/depths \
        --output-path /path/to/output.mp4

The output video contains three panels arranged left-to-right:
  1. Original RGB frame
  2. RGB frame with mask overlay (human masks in blue, object masks in red)
  3. Depth map (colorized with turbo colormap)
"""

import argparse
import glob
import json
import os
import re
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np
from matplotlib import colormaps
from PIL import Image

from mocap_hoi4d.visualization.utils import export_gif, export_video


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize video, masks, and depth maps side by side.")
    parser.add_argument("--video-path", required=True, help="Path to source video (mp4) or directory of jpg frames.")
    parser.add_argument("--mask-dir", required=True, help="Directory of masks output by get_video_masks.py.")
    parser.add_argument("--depth-dir", required=True, help="Directory of depth npz files output by get_video_depths.py.")
    parser.add_argument("--output-path", required=True, help="Output video path (.mp4).")
    parser.add_argument("--fps", type=float, default=0, help="Output fps. 0 = auto-detect from video.")
    parser.add_argument("--max-height", type=int, default=720, help="Max height for each panel. 0 = no resize.")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Video probing (fps / frame count) via ffprobe
# ---------------------------------------------------------------------------

def _ffprobe_video_stream(video_path: str) -> dict:
    """Return the first video stream info dict via ffprobe."""
    cmd = [
        "ffprobe", "-v", "quiet",
        "-select_streams", "v:0",
        "-print_format", "json",
        "-show_streams",
        video_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    info = json.loads(result.stdout)
    return info["streams"][0]


def probe_video_fps(video_path: str) -> float:
    try:
        stream = _ffprobe_video_stream(video_path)
        r = stream.get("r_frame_rate", "30/1")
        num, den = r.split("/")
        return float(num) / float(den)
    except Exception:
        return 30.0


# ---------------------------------------------------------------------------
# Frame reading via ffmpeg
# ---------------------------------------------------------------------------

def read_frames_from_video(video_path: str):
    """Decode all frames from an mp4 file. Returns list of RGB uint8 arrays and fps."""
    fps = probe_video_fps(video_path)
    stream = _ffprobe_video_stream(video_path)
    width = int(stream["width"])
    height = int(stream["height"])

    cmd = [
        "ffmpeg", "-v", "quiet",
        "-i", video_path,
        "-f", "rawvideo",
        "-pix_fmt", "rgb24",
        "pipe:",
    ]
    result = subprocess.run(cmd, capture_output=True, check=True)
    raw = np.frombuffer(result.stdout, np.uint8).reshape(-1, height, width, 3)
    frames = [raw[i] for i in range(raw.shape[0])]
    return frames, fps


def read_frames_from_dir(frames_dir: str):
    """Read jpg frames from a directory. Returns list of RGB uint8 arrays."""
    paths = sorted(glob.glob(os.path.join(frames_dir, "*.jpg")))
    frames = []
    for p in paths:
        img = Image.open(p).convert("RGB")
        frames.append(np.array(img))
    return frames, 30.0


# ---------------------------------------------------------------------------
# Mask loading
# ---------------------------------------------------------------------------

_MASK_RE = re.compile(r"frame_(\d+)_obj_(\d+)\.png")


def load_masks(mask_dir: str) -> dict[int, list[tuple[int, np.ndarray]]]:
    """Return {frame_idx: [(obj_id, mask_uint8_grayscale), ...]}."""
    result: dict[int, list[tuple[int, np.ndarray]]] = defaultdict(list)

    # Search recursively for mask files (they may be in subdirectories like human/ object/)
    for root, _dirs, files in os.walk(mask_dir):
        for fname in sorted(files):
            m = _MASK_RE.match(fname)
            if m is None:
                continue
            fidx, oid = int(m.group(1)), int(m.group(2))
            mask = np.array(Image.open(os.path.join(root, fname)).convert("L"))
            result[fidx].append((oid, mask))

    return dict(result)


def merge_masks_bw(frame_shape: tuple[int, int], masks: list[tuple[int, np.ndarray]]) -> np.ndarray:
    """Merge all masks into a black-and-white RGB image (white = mask, black = background)."""
    h, w = frame_shape
    merged = np.zeros((h, w), dtype=np.uint8)
    for _oid, mask in masks:
        if mask.shape[:2] != (h, w):
            mask = np.array(Image.fromarray(mask).resize((w, h), Image.NEAREST))
        merged = np.maximum(merged, (mask > 127).astype(np.uint8) * 255)
    return np.stack([merged, merged, merged], axis=-1)


# ---------------------------------------------------------------------------
# Depth loading & colorization
# ---------------------------------------------------------------------------

_TURBO_CMAP = colormaps["turbo"]


def load_depth(npz_path: str) -> np.ndarray | None:
    """Load depth from npz and return as float32 2D array."""
    if not os.path.exists(npz_path):
        return None
    data = np.load(npz_path)
    if "depth" in data:
        depth = data["depth"]
    else:
        depth = data[list(data.keys())[0]]
    depth = np.squeeze(depth)
    return depth.astype(np.float32)


def colorize_depth(depth: np.ndarray) -> np.ndarray:
    """Normalize depth to 0-1 and apply turbo colormap. Returns RGB uint8."""
    valid = depth[depth > 0] if np.any(depth > 0) else depth.ravel()
    lo, hi = float(np.percentile(valid, 2)), float(np.percentile(valid, 98))
    if hi - lo < 1e-6:
        hi = lo + 1.0
    normed = np.clip((depth - lo) / (hi - lo), 0.0, 1.0)
    colored = (_TURBO_CMAP(normed)[:, :, :3] * 255).astype(np.uint8)
    return colored


# ---------------------------------------------------------------------------
# Resize helper
# ---------------------------------------------------------------------------

def resize_to_height(img: np.ndarray, target_h: int) -> np.ndarray:
    h, w = img.shape[:2]
    if h == target_h:
        return img
    scale = target_h / h
    new_w = int(round(w * scale))
    resample = Image.LANCZOS if scale < 1 else Image.BILINEAR
    return np.array(Image.fromarray(img).resize((new_w, target_h), resample))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    video_path = Path(args.video_path).expanduser().resolve()
    mask_dir = Path(args.mask_dir).expanduser().resolve()
    depth_dir = Path(args.depth_dir).expanduser().resolve()
    output_path = Path(args.output_path).expanduser().resolve()

    # Read frames (RGB)
    if video_path.is_dir():
        frames, fps = read_frames_from_dir(str(video_path))
    else:
        frames, fps = read_frames_from_video(str(video_path))
    if args.fps > 0:
        fps = args.fps
    if fps <= 0:
        fps = 30.0

    num_frames = len(frames)
    if num_frames == 0:
        raise RuntimeError("No frames read from video.")
    print(f"Read {num_frames} frames @ {fps:.1f} fps")

    # Load masks
    masks_dict = load_masks(str(mask_dir))

    # Determine panel height
    orig_h, orig_w = frames[0].shape[:2]
    panel_h = args.max_height if args.max_height > 0 else orig_h

    # Build all combined frames first to know the output size
    combined_frames: list[np.ndarray] = []

    for fidx in range(num_frames):
        frame_rgb = frames[fidx]

        # --- Panel 1: original ---
        p1 = resize_to_height(frame_rgb, panel_h)

        # --- Panel 2: mask (black & white) ---
        frame_masks = masks_dict.get(fidx, [])
        if frame_masks:
            p2 = merge_masks_bw(frame_rgb.shape[:2], frame_masks)
        else:
            p2 = np.zeros_like(frame_rgb)
        p2 = resize_to_height(p2, panel_h)

        # --- Panel 3: depth ---
        depth_path = depth_dir / f"frame_{fidx:06d}.npz"
        depth = load_depth(str(depth_path))
        if depth is not None:
            p3 = colorize_depth(depth)
        else:
            p3 = np.zeros_like(frame_rgb)
        p3 = resize_to_height(p3, panel_h)

        # Make all panels same width (use p1 width as reference)
        target_w = p1.shape[1]
        if p2.shape[1] != target_w:
            p2 = np.array(Image.fromarray(p2).resize((target_w, panel_h), Image.BILINEAR))
        if p3.shape[1] != target_w:
            p3 = np.array(Image.fromarray(p3).resize((target_w, panel_h), Image.BILINEAR))

        combined = np.concatenate([p1, p2, p3], axis=1)
        combined_frames.append(combined)

    # Ensure output dimensions are even (required by yuv420p)
    h_out, w_out = combined_frames[0].shape[:2]
    w_out = w_out if w_out % 2 == 0 else w_out + 1
    h_out = h_out if h_out % 2 == 0 else h_out + 1
    if (w_out, h_out) != (combined_frames[0].shape[1], combined_frames[0].shape[0]):
        combined_frames = [
            np.array(Image.fromarray(f).resize((w_out, h_out), Image.BILINEAR))
            for f in combined_frames
        ]

    export_video(combined_frames, output_path, fps=fps)
    export_gif(combined_frames, output_path.with_suffix(".gif"), fps=fps)


if __name__ == "__main__":
    main()
