"""Visualization utilities: video and GIF export from RGB frame arrays."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
from PIL import Image


def export_video(
    frames: list[np.ndarray],
    output_path: str | Path,
    fps: float = 30.0,
    crf: int = 18,
) -> Path:
    """Write a list of RGB uint8 frames to an mp4 video (libx264, yuv420p).

    Args:
        frames: List of (H, W, 3) uint8 RGB numpy arrays (all same shape).
        output_path: Destination .mp4 path.
        fps: Frame rate.
        crf: Constant rate factor (lower = higher quality).

    Returns:
        The resolved output path.
    """
    if not frames:
        raise ValueError("No frames to export.")

    output_path = Path(output_path).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    h, w = frames[0].shape[:2]
    # yuv420p requires even dimensions
    w_out = w if w % 2 == 0 else w + 1
    h_out = h if h % 2 == 0 else h + 1
    need_resize = (w_out != w) or (h_out != h)

    cmd = [
        "ffmpeg", "-y", "-v", "quiet",
        "-f", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{w_out}x{h_out}",
        "-r", str(fps),
        "-i", "pipe:",
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-crf", str(crf),
        str(output_path),
    ]
    process = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    for frame in frames:
        if need_resize:
            frame = np.array(Image.fromarray(frame).resize((w_out, h_out), Image.BILINEAR))
        process.stdin.write(frame.tobytes())

    process.stdin.close()
    process.wait()
    print(f"Saved video to {output_path}")
    return output_path


def export_gif(
    frames: list[np.ndarray],
    output_path: str | Path,
    fps: float = 30.0,
    gif_height: int | None = None,
    gif_fps: int = 10,
    num_rows: int = 1,
    row_height: int = 320,
) -> Path:
    """Export a list of RGB uint8 frames as a high-quality GIF.

    Pipeline:
    1. Write frames to a **lossless** temp video (FFV1) to avoid compression artifacts.
    2. ffmpeg two-pass palettegen/paletteuse for optimal colour quantization.
    3. ImageMagick ``convert -layers optimize`` for frame-level size reduction.

    Args:
        frames: List of (H, W, 3) uint8 RGB numpy arrays.
        output_path: Destination .gif path.
        fps: Source frame rate.
        gif_height: Target GIF height in pixels. If None, computed as
            ``num_rows * row_height``.
        gif_fps: Target GIF frame rate.
        num_rows: Number of panel rows in the video layout (default 1).
        row_height: Per-row height in the output GIF (default 320).

    Returns:
        The resolved output path.
    """
    if gif_height is None:
        gif_height = num_rows * row_height
    if not frames:
        raise ValueError("No frames to export.")

    output_path = Path(output_path).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    h, w = frames[0].shape[:2]
    # Ensure even dimensions for the lossless intermediate
    w_enc = w if w % 2 == 0 else w + 1
    h_enc = h if h % 2 == 0 else h + 1
    need_resize = (w_enc != w) or (h_enc != h)

    # --- Step 1: write lossless temp video (FFV1 in MKV) ---
    tmp_mkv = output_path.with_suffix(".tmp.mkv")
    mkv_cmd = [
        "ffmpeg", "-y", "-v", "quiet",
        "-f", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{w_enc}x{h_enc}",
        "-r", str(fps),
        "-i", "pipe:",
        "-c:v", "ffv1",
        "-pix_fmt", "rgb24",
        str(tmp_mkv),
    ]
    proc = subprocess.Popen(mkv_cmd, stdin=subprocess.PIPE)
    for frame in frames:
        if need_resize:
            frame = np.array(Image.fromarray(frame).resize((w_enc, h_enc), Image.BILINEAR))
        proc.stdin.write(frame.tobytes())
    proc.stdin.close()
    proc.wait()

    # Common filter: fps + lanczos scale
    vf_scale = f"fps={gif_fps},scale=-1:{gif_height}"

    # --- Step 2: generate optimal palette ---
    tmp_palette = output_path.with_suffix(".tmp_palette.png")
    palette_cmd = [
        "ffmpeg", "-y", "-v", "quiet",
        "-i", str(tmp_mkv),
        "-vf", f"{vf_scale},palettegen=max_colors=256:stats_mode=diff",
        str(tmp_palette),
    ]
    subprocess.run(palette_cmd, check=True)

    # --- Step 3: apply palette -> PAM pipe -> ImageMagick convert ---
    delay = max(1, round(100 / gif_fps))  # centiseconds per frame

    ffmpeg_cmd = [
        "ffmpeg", "-y", "-v", "quiet",
        "-i", str(tmp_mkv),
        "-i", str(tmp_palette),
        "-lavfi", f"{vf_scale} [x]; [x][1:v] paletteuse=dither=sierra2_4a",
        "-c:v", "pam",
        "-f", "image2pipe",
        "-",
    ]
    convert_cmd = [
        "convert",
        "-delay", str(delay),
        "-",
        "-loop", "0",
        "-layers", "optimize",
        str(output_path),
    ]

    ffmpeg_proc = subprocess.Popen(ffmpeg_cmd, stdout=subprocess.PIPE)
    convert_proc = subprocess.Popen(convert_cmd, stdin=ffmpeg_proc.stdout)
    ffmpeg_proc.stdout.close()
    convert_proc.wait()
    ffmpeg_proc.wait()

    # Clean up temp files
    tmp_mkv.unlink(missing_ok=True)
    tmp_palette.unlink(missing_ok=True)

    print(f"Saved GIF to {output_path}")
    return output_path
