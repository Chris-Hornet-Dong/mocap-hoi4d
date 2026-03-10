import argparse
import glob
import os
import subprocess
import tempfile

import cv2
import numpy as np


_COLORMAPS = {
	"turbo": cv2.COLORMAP_TURBO,
	"inferno": cv2.COLORMAP_INFERNO,
	"viridis": cv2.COLORMAP_VIRIDIS,
	"magma": cv2.COLORMAP_MAGMA,
	"plasma": cv2.COLORMAP_PLASMA,
}


def _load_depth(path: str) -> np.ndarray:
	data = np.load(path)
	points = data["points"]
	if points.ndim != 3 or points.shape[-1] != 3:
		raise ValueError(f"points must be (H, W, 3) in {path}, got {points.shape}")
	return points[..., 2]


def _compute_min_max(paths: list[str]) -> tuple[float, float]:
	min_val = None
	max_val = None
	for path in paths:
		depth = _load_depth(path)
		finite = np.isfinite(depth)
		if not finite.any():
			continue
		cur_min = float(depth[finite].min())
		cur_max = float(depth[finite].max())
		if min_val is None or cur_min < min_val:
			min_val = cur_min
		if max_val is None or cur_max > max_val:
			max_val = cur_max
	if min_val is None or max_val is None:
		raise RuntimeError("No finite depth values found across frames")
	if max_val <= min_val:
		raise RuntimeError(f"Invalid depth range: min={min_val}, max={max_val}")
	return min_val, max_val


def _normalize_depth(depth: np.ndarray, min_val: float, max_val: float) -> np.ndarray:
	norm = (depth - min_val) / (max_val - min_val)
	norm = np.clip(norm, 0.0, 1.0)
	norm[~np.isfinite(norm)] = 0.0
	return (norm * 255.0).astype(np.uint8)


def _render_frame(depth: np.ndarray, min_val: float, max_val: float, cmap: int) -> np.ndarray:
	gray = _normalize_depth(depth, min_val, max_val)
	colored = cv2.applyColorMap(gray, cmap)
	return colored


def _run_ffmpeg(frames_dir: str, output_mp4: str, fps: int) -> None:
	cmd = [
		"ffmpeg",
		"-y",
		"-framerate",
		str(fps),
		"-i",
		os.path.join(frames_dir, "frame_%06d.png"),
		"-c:v",
		"libx264",
		"-pix_fmt",
		"yuv420p",
		output_mp4,
	]
	subprocess.run(cmd, check=True)


def visualize_depths(
	input_dir: str,
	output_mp4: str,
	fps: int,
	colormap: str,
	clip_min: float | None,
	clip_max: float | None,
) -> None:
	paths = sorted(glob.glob(os.path.join(input_dir, "frame_*.npz")))
	if not paths:
		raise FileNotFoundError(f"No frames found in {input_dir}")

	if colormap not in _COLORMAPS:
		raise ValueError(f"Unknown colormap '{colormap}', choose from {sorted(_COLORMAPS)}")

	min_val, max_val = _compute_min_max(paths)
	if clip_min is not None:
		min_val = float(clip_min)
	if clip_max is not None:
		max_val = float(clip_max)
	if max_val <= min_val:
		raise RuntimeError(f"Invalid depth range: min={min_val}, max={max_val}")
	cmap = _COLORMAPS[colormap]

	os.makedirs(os.path.dirname(output_mp4) or ".", exist_ok=True)

	with tempfile.TemporaryDirectory() as tmpdir:
		for idx, path in enumerate(paths):
			depth = _load_depth(path)
			colored = _render_frame(depth, min_val, max_val, cmap)
			out_path = os.path.join(tmpdir, f"frame_{idx:06d}.png")
			cv2.imwrite(out_path, colored)

		_run_ffmpeg(tmpdir, output_mp4, fps)


def main() -> None:
	ap = argparse.ArgumentParser()
	ap.add_argument("--input-dir", type=str, required=True, help="Directory with frame_*.npz")
	ap.add_argument("--output-mp4", type=str, required=True, help="Output mp4 path")
	ap.add_argument("--fps", type=int, default=30)
	ap.add_argument("--colormap", type=str, default="turbo", choices=sorted(_COLORMAPS))
	ap.add_argument("--clip-min", type=float, default=None, help="Override global min depth")
	ap.add_argument("--clip-max", type=float, default=None, help="Override global max depth")
	args = ap.parse_args()

	visualize_depths(
		input_dir=args.input_dir,
		output_mp4=args.output_mp4,
		fps=args.fps,
		colormap=args.colormap,
		clip_min=args.clip_min,
		clip_max=args.clip_max,
	)


if __name__ == "__main__":
	main()
