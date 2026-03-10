#!/usr/bin/env python3
"""Convert per-frame 4×4 object poses from OpenCV to OpenGL convention.

OpenCV: X-right, Y-down, Z-forward
OpenGL: X-right, Y-up,   Z-backward

Conversion: pose_gl = C @ pose_cv @ C   where C = diag(1, -1, -1).
(C is its own inverse, so the same formula converts back.)
"""
import argparse
from pathlib import Path

import numpy as np

# C = diag(1, -1, -1)  — flips Y and Z axes.
_C4 = np.eye(4, dtype=np.float64)
_C4[1, 1] = -1.0
_C4[2, 2] = -1.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert per-frame 4x4 pose txt files from OpenCV to OpenGL convention."
    )
    parser.add_argument("--input-dir", required=True, help="Directory containing pose .txt files (OpenCV).")
    parser.add_argument("--output-dir", required=True, help="Directory to write converted pose .txt files (OpenGL).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_dir = Path(args.input_dir).resolve()
    output_dir = Path(args.output_dir).resolve()

    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)

    pose_files = sorted(input_dir.glob("*.txt"), key=lambda p: p.stem)
    if not pose_files:
        raise FileNotFoundError(f"No .txt pose files found in {input_dir}")

    for pf in pose_files:
        pose_cv = np.loadtxt(str(pf)).reshape(4, 4).astype(np.float64)
        pose_gl = _C4 @ pose_cv# @ _C4
        np.savetxt(str(output_dir / pf.name), pose_gl, fmt="%.10f")

    print(f"Converted {len(pose_files)} poses OpenCV→OpenGL: {input_dir} -> {output_dir}")


if __name__ == "__main__":
    main()
