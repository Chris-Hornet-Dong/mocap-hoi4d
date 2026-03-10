#!/usr/bin/env python3
"""Render posed-object mesh overlay on RGB frames using pyrender.

Poses are assumed to be in **OpenGL** convention (Y-up, Z-toward-viewer).
The camera is placed at the origin with identity extrinsic so that
`ob_in_cam` can be applied directly to the mesh vertices before rendering.

Outputs per-frame overlay PNGs and optionally an MP4 video.
"""
import argparse
import os
from pathlib import Path
from typing import List

import cv2
import numpy as np
import trimesh


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render posed object mesh overlays using pyrender."
    )
    parser.add_argument("--mesh-file", required=True, help="Path to object mesh.")
    parser.add_argument("--scene-dir", required=True, help="Scene directory containing rgb/ and cam_K.txt.")
    parser.add_argument("--pose-dir", required=True, help="Directory with per-frame pose .txt files (OpenGL convention).")
    parser.add_argument("--output-dir", required=True, help="Directory to save overlay images.")
    parser.add_argument("--overlay-alpha", type=float, default=0.6, help="Blend alpha for mesh overlay [0,1].")
    parser.add_argument(
        "--mesh-color",
        type=str,
        default="0.65,0.8,0.95,1.0",
        help="Mesh RGBA color as comma-separated floats in [0,1].",
    )
    parser.add_argument("--mp4-path", type=str, default="", help="Optional output mp4 path.")
    parser.add_argument("--fps", type=float, default=30.0, help="FPS for mp4 export.")
    return parser.parse_args()


def parse_color(color_text: str) -> tuple:
    tokens = [float(t.strip()) for t in color_text.split(",")]
    if len(tokens) == 3:
        tokens.append(1.0)
    if len(tokens) != 4:
        raise ValueError(f"Invalid --mesh-color '{color_text}'. Expected R,G,B or R,G,B,A.")
    return tuple(tokens)


def render_overlay_pyrender(
    background_rgb: np.ndarray,
    mesh: trimesh.Trimesh,
    ob_in_cam: np.ndarray,
    K: np.ndarray,
    mesh_color: tuple = (0.65, 0.8, 0.95, 1.0),
    overlay_alpha: float = 0.6,
) -> np.ndarray:
    """Render a mesh at the given pose onto a background image using pyrender.

    Parameters
    ----------
    background_rgb : (H, W, 3) uint8 RGB image.
    mesh : trimesh mesh in canonical (object) frame.
    ob_in_cam : (4, 4) object-in-camera pose (OpenGL convention).
    K : (3, 3) camera intrinsics matrix.
    mesh_color : RGBA color for the mesh material.
    overlay_alpha : blend weight for the rendered mesh on top of background.

    Returns
    -------
    (H, W, 3) uint8 composited RGB image.
    """
    import pyrender

    h, w = background_rgb.shape[:2]
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]

    # Transform mesh vertices by ob_in_cam
    posed_mesh = mesh.copy()
    posed_mesh.apply_transform(ob_in_cam)

    # Build pyrender scene
    scene = pyrender.Scene(bg_color=[0, 0, 0, 0], ambient_light=[0.3, 0.3, 0.3])

    material = pyrender.MetallicRoughnessMaterial(
        baseColorFactor=mesh_color,
        metallicFactor=0.1,
        roughnessFactor=0.8,
    )
    py_mesh = pyrender.Mesh.from_trimesh(posed_mesh, material=material)
    scene.add(py_mesh)

    # Camera at origin (identity extrinsic) — OpenGL convention
    py_cam = pyrender.IntrinsicsCamera(
        fx=fx, fy=fy, cx=cx, cy=cy,
        znear=0.01, zfar=100.0,
    )
    scene.add(py_cam, pose=np.eye(4))

    # Lighting
    light = pyrender.DirectionalLight(color=[1.0, 1.0, 1.0], intensity=3.0)
    scene.add(light, pose=np.eye(4))

    # Render
    renderer = pyrender.OffscreenRenderer(w, h)
    color_rgba, depth = renderer.render(scene, flags=pyrender.RenderFlags.RGBA)
    renderer.delete()

    # Composite
    result = background_rgb.copy().astype(np.float32)
    mask = depth > 0
    rendered_rgb = color_rgba[:, :, :3].astype(np.float32)
    result[mask] = overlay_alpha * rendered_rgb[mask] + (1.0 - overlay_alpha) * result[mask]
    return np.clip(result, 0, 255).astype(np.uint8)


def write_mp4(frame_paths: List[Path], out_path: Path, fps: float) -> None:
    """Write overlay frames to mp4 using cv2.VideoWriter."""
    if not frame_paths:
        return
    first = cv2.imread(str(frame_paths[0]), cv2.IMREAD_COLOR)
    if first is None:
        raise RuntimeError(f"Failed to read first frame for mp4: {frame_paths[0]}")
    h, w = first.shape[:2]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open video writer for {out_path}")
    try:
        for frame_path in frame_paths:
            frame = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
            if frame is None:
                continue
            if frame.shape[0] != h or frame.shape[1] != w:
                frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_LINEAR)
            writer.write(frame)
    finally:
        writer.release()


def main() -> None:
    # Set EGL as the pyrender backend (headless GPU rendering)
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

    args = parse_args()

    mesh_file = Path(args.mesh_file).resolve()
    scene_dir = Path(args.scene_dir).resolve()
    pose_dir = Path(args.pose_dir).resolve()
    output_dir = Path(args.output_dir).resolve()

    if not mesh_file.exists():
        raise FileNotFoundError(f"Mesh file not found: {mesh_file}")
    if not scene_dir.exists():
        raise FileNotFoundError(f"Scene dir not found: {scene_dir}")
    if not pose_dir.exists():
        raise FileNotFoundError(f"Pose dir not found: {pose_dir}")

    rgb_dir = scene_dir / "rgb"
    if not rgb_dir.exists():
        raise FileNotFoundError(f"RGB directory not found: {rgb_dir}")

    K_path = scene_dir / "cam_K.txt"
    if not K_path.exists():
        raise FileNotFoundError(f"Missing intrinsics file: {K_path}")
    K = np.loadtxt(K_path).reshape(3, 3)

    mesh = trimesh.load(str(mesh_file), force="mesh")
    mesh_color = parse_color(args.mesh_color)
    overlay_alpha = float(args.overlay_alpha)

    output_dir.mkdir(parents=True, exist_ok=True)

    rgb_paths = sorted(rgb_dir.glob("*.png"))
    if not rgb_paths:
        rgb_paths = sorted(rgb_dir.glob("*.jpg"))
    if not rgb_paths:
        raise FileNotFoundError(f"No RGB frames found in {rgb_dir}")

    written = 0
    output_frames: List[Path] = []
    for rgb_path in rgb_paths:
        frame_id = rgb_path.stem
        pose_path = pose_dir / f"{frame_id}.txt"
        if not pose_path.exists():
            continue

        image_bgr = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
        if image_bgr is None:
            continue
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

        ob_in_cam = np.loadtxt(pose_path).reshape(4, 4)

        overlay_rgb = render_overlay_pyrender(
            background_rgb=image_rgb,
            mesh=mesh,
            ob_in_cam=ob_in_cam,
            K=K,
            mesh_color=mesh_color,
            overlay_alpha=overlay_alpha,
        )

        # Save as BGR for cv2 compatibility
        overlay_bgr = cv2.cvtColor(overlay_rgb, cv2.COLOR_RGB2BGR)
        out_path = output_dir / f"{frame_id}.png"
        cv2.imwrite(str(out_path), overlay_bgr)
        output_frames.append(out_path)
        written += 1

    print(f"Saved {written} pyrender overlay frames to {output_dir}")

    if args.mp4_path:
        mp4_path = Path(args.mp4_path).resolve()
        write_mp4(output_frames, mp4_path, fps=float(args.fps))
        print(f"Saved overlay video to {mp4_path}")


if __name__ == "__main__":
    main()
