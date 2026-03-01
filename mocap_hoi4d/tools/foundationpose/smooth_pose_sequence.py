#!/usr/bin/env python3
import argparse
from pathlib import Path
from typing import List

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Smooth per-frame 4x4 pose matrices using EMA or centered (zero-lag) windowed filtering."
    )
    parser.add_argument("--input-dir", required=True, help="Directory containing frame pose txt files.")
    parser.add_argument("--output-dir", required=True, help="Directory to write smoothed pose txt files.")
    parser.add_argument(
        "--method",
        type=str,
        default="centered",
        choices=["ema", "centered"],
        help="Smoothing method: ema (causal) or centered (zero-lag windowed). Default: centered.",
    )
    parser.add_argument(
        "--alpha-trans",
        type=float,
        default=0.8,
        help="EMA alpha for translation in [0,1]. Higher = smoother (used in method=ema).",
    )
    parser.add_argument(
        "--alpha-rot",
        type=float,
        default=0.85,
        help="EMA alpha for rotation in [0,1]. Higher = smoother (used in method=ema).",
    )
    parser.add_argument(
        "--window-size",
        type=int,
        default=7,
        help="Odd window size for method=centered (default: 7).",
    )
    return parser.parse_args()


def _load_pose_paths(input_dir: Path) -> List[Path]:
    paths = sorted(input_dir.glob("*.txt"), key=lambda p: p.stem)
    if not paths:
        raise FileNotFoundError(f"No .txt pose files found in {input_dir}")
    return paths


def _matrix_to_quat_wxyz(rot: np.ndarray) -> np.ndarray:
    r = rot.astype(np.float64)
    trace = r[0, 0] + r[1, 1] + r[2, 2]
    if trace > 0.0:
        s = np.sqrt(trace + 1.0) * 2.0
        qw = 0.25 * s
        qx = (r[2, 1] - r[1, 2]) / s
        qy = (r[0, 2] - r[2, 0]) / s
        qz = (r[1, 0] - r[0, 1]) / s
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = np.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2.0
        qw = (r[2, 1] - r[1, 2]) / s
        qx = 0.25 * s
        qy = (r[0, 1] + r[1, 0]) / s
        qz = (r[0, 2] + r[2, 0]) / s
    elif r[1, 1] > r[2, 2]:
        s = np.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2.0
        qw = (r[0, 2] - r[2, 0]) / s
        qx = (r[0, 1] + r[1, 0]) / s
        qy = 0.25 * s
        qz = (r[1, 2] + r[2, 1]) / s
    else:
        s = np.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2.0
        qw = (r[1, 0] - r[0, 1]) / s
        qx = (r[0, 2] + r[2, 0]) / s
        qy = (r[1, 2] + r[2, 1]) / s
        qz = 0.25 * s
    q = np.array([qw, qx, qy, qz], dtype=np.float64)
    norm = np.linalg.norm(q)
    if norm < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return q / norm


def _quat_wxyz_to_matrix(q: np.ndarray) -> np.ndarray:
    q = q.astype(np.float64)
    norm = np.linalg.norm(q)
    if norm < 1e-12:
        return np.eye(3, dtype=np.float64)
    qw, qx, qy, qz = q / norm
    return np.array(
        [
            [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
            [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
            [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
        ],
        dtype=np.float64,
    )


def _slerp(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    q0 = q0 / max(np.linalg.norm(q0), 1e-12)
    q1 = q1 / max(np.linalg.norm(q1), 1e-12)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    dot = np.clip(dot, -1.0, 1.0)

    if dot > 0.9995:
        q = q0 + t * (q1 - q0)
        return q / max(np.linalg.norm(q), 1e-12)

    theta_0 = np.arccos(dot)
    sin_theta_0 = np.sin(theta_0)
    theta = theta_0 * t
    sin_theta = np.sin(theta)
    s0 = np.sin(theta_0 - theta) / sin_theta_0
    s1 = sin_theta / sin_theta_0
    q = s0 * q0 + s1 * q1
    return q / max(np.linalg.norm(q), 1e-12)


def _validate_alpha(name: str, value: float) -> float:
    if value < 0.0 or value > 1.0:
        raise ValueError(f"{name} must be in [0,1], got {value}")
    return float(value)


def _quat_average_markley(quats_wxyz: np.ndarray) -> np.ndarray:
    if len(quats_wxyz) == 1:
        q = quats_wxyz[0]
        return q / max(np.linalg.norm(q), 1e-12)

    ref = quats_wxyz[0]
    acc = np.zeros((4, 4), dtype=np.float64)
    for q in quats_wxyz:
        qn = q / max(np.linalg.norm(q), 1e-12)
        if np.dot(qn, ref) < 0.0:
            qn = -qn
        acc += np.outer(qn, qn)
    eigvals, eigvecs = np.linalg.eigh(acc)
    q_avg = eigvecs[:, int(np.argmax(eigvals))]
    if np.dot(q_avg, ref) < 0.0:
        q_avg = -q_avg
    return q_avg / max(np.linalg.norm(q_avg), 1e-12)


def _smooth_centered(
    poses: List[np.ndarray],
    window_size: int,
) -> List[np.ndarray]:
    if window_size <= 0 or window_size % 2 == 0:
        raise ValueError(f"window-size must be a positive odd integer, got {window_size}")

    n = len(poses)
    radius = window_size // 2
    trans_all = np.stack([p[:3, 3] for p in poses], axis=0)
    quat_all = np.stack([_matrix_to_quat_wxyz(p[:3, :3]) for p in poses], axis=0)

    smoothed: List[np.ndarray] = []
    for i in range(n):
        lo = max(0, i - radius)
        hi = min(n, i + radius + 1)
        trans_avg = trans_all[lo:hi].mean(axis=0)
        quat_avg = _quat_average_markley(quat_all[lo:hi])

        pose = np.eye(4, dtype=np.float64)
        pose[:3, :3] = _quat_wxyz_to_matrix(quat_avg)
        pose[:3, 3] = trans_avg
        smoothed.append(pose)
    return smoothed


def _smooth_ema(
    poses: List[np.ndarray],
    alpha_trans: float,
    alpha_rot: float,
) -> List[np.ndarray]:
    prev_t = None
    prev_q = None
    smoothed: List[np.ndarray] = []
    for pose in poses:
        rot = pose[:3, :3]
        trans = pose[:3, 3]
        q = _matrix_to_quat_wxyz(rot)

        if prev_t is None:
            smooth_t = trans
            smooth_q = q
        else:
            smooth_t = alpha_trans * prev_t + (1.0 - alpha_trans) * trans
            smooth_q = _slerp(prev_q, q, t=(1.0 - alpha_rot))

        out_pose = np.eye(4, dtype=np.float64)
        out_pose[:3, :3] = _quat_wxyz_to_matrix(smooth_q)
        out_pose[:3, 3] = smooth_t
        smoothed.append(out_pose)
        prev_t = smooth_t
        prev_q = smooth_q
    return smoothed


def main() -> None:
    args = parse_args()

    input_dir = Path(args.input_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    pose_paths = _load_pose_paths(input_dir)
    poses = [np.loadtxt(p).reshape(4, 4).astype(np.float64) for p in pose_paths]

    if args.method == "ema":
        alpha_trans = _validate_alpha("alpha-trans", args.alpha_trans)
        alpha_rot = _validate_alpha("alpha-rot", args.alpha_rot)
        smoothed = _smooth_ema(poses, alpha_trans=alpha_trans, alpha_rot=alpha_rot)
        method_info = f"method=ema, alpha_trans={alpha_trans}, alpha_rot={alpha_rot}"
    else:
        smoothed = _smooth_centered(poses, window_size=int(args.window_size))
        method_info = f"method=centered, window_size={int(args.window_size)}"

    for pose_path, smoothed_pose in zip(pose_paths, smoothed):
        out_path = output_dir / pose_path.name
        np.savetxt(out_path, smoothed_pose, fmt="%.10f")

    print(f"Smoothed {len(smoothed)} poses from {input_dir} -> {output_dir} ({method_info})")


if __name__ == "__main__":
    main()
