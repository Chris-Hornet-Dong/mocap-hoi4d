#!/usr/bin/env python3
import argparse
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import trimesh


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render posed object mesh overlays from FoundationPose outputs and optionally export MP4."
    )
    parser.add_argument("--mesh-file", required=True, help="Path to object mesh used for pose estimation.")
    parser.add_argument("--scene-dir", required=True, help="Prepared scene directory containing rgb/ and cam_K.txt.")
    parser.add_argument("--pose-dir", required=True, help="Directory containing per-frame pose txt files.")
    parser.add_argument("--output-dir", required=True, help="Directory to save overlay images.")
    parser.add_argument(
        "--vis-mode",
        type=str,
        default="bbox",
        choices=["bbox", "rendered"],
        help="Visualization mode: bbox (fast) or rendered (slower triangle rasterization).",
    )
    parser.add_argument("--overlay-alpha", type=float, default=0.55, help="Blend alpha for rendered mesh overlay.")
    parser.add_argument(
        "--mesh-color-bgr",
        type=str,
        default="40,180,250",
        help="Fallback mesh color in B,G,R format (0-255), used if mesh has no vertex colors.",
    )
    parser.add_argument("--mp4-path", type=str, default="", help="Optional output mp4 path.")
    parser.add_argument("--fps", type=float, default=30.0, help="FPS for mp4 export.")
    return parser.parse_args()


def project_points(points_obj: np.ndarray, ob_in_cam: np.ndarray, K: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    pts_cam = (ob_in_cam[:3, :3] @ points_obj.T + ob_in_cam[:3, 3:4]).T
    z = pts_cam[:, 2]
    valid = z > 1e-6
    uv = np.zeros((len(points_obj), 2), dtype=np.float32)
    if np.any(valid):
        uv_valid = (K @ pts_cam[valid].T).T
        uv_valid = uv_valid[:, :2] / uv_valid[:, 2:3]
        uv[valid] = uv_valid.astype(np.float32)
    return uv, z.astype(np.float32), valid


def parse_bgr(color_text: str) -> np.ndarray:
    tokens = [token.strip() for token in color_text.split(",")]
    if len(tokens) != 3:
        raise ValueError(f"Invalid --mesh-color-bgr '{color_text}'. Expected format B,G,R.")
    vals = [int(token) for token in tokens]
    for v in vals:
        if v < 0 or v > 255:
            raise ValueError(f"Invalid --mesh-color-bgr '{color_text}'. Values must be in [0,255].")
    return np.array(vals, dtype=np.uint8)


def _bbox_corners_from_extents(extents_xyz: np.ndarray) -> np.ndarray:
    half = 0.5 * extents_xyz.astype(np.float32)
    bmin = -half
    bmax = half
    return np.array(
        [
            [bmin[0], bmin[1], bmin[2]],
            [bmax[0], bmin[1], bmin[2]],
            [bmax[0], bmax[1], bmin[2]],
            [bmin[0], bmax[1], bmin[2]],
            [bmin[0], bmin[1], bmax[2]],
            [bmax[0], bmin[1], bmax[2]],
            [bmax[0], bmax[1], bmax[2]],
            [bmin[0], bmax[1], bmax[2]],
        ],
        dtype=np.float32,
    )


def draw_bbox_overlay(
    image_bgr: np.ndarray,
    K: np.ndarray,
    ob_in_cam: np.ndarray,
    bbox_corners_obj: np.ndarray,
    line_width: int = 2,
    color_bgr: Tuple[int, int, int] = (0, 255, 0),
) -> np.ndarray:
    edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]
    vis = image_bgr.copy()
    uv, _, valid = project_points(bbox_corners_obj, ob_in_cam, K)
    for i0, i1 in edges:
        if not (valid[i0] and valid[i1]):
            continue
        p0 = tuple(np.round(uv[i0]).astype(np.int32))
        p1 = tuple(np.round(uv[i1]).astype(np.int32))
        cv2.line(vis, p0, p1, color_bgr, line_width, lineType=cv2.LINE_AA)
    return vis


def make_face_colors(mesh: trimesh.Trimesh, fallback_bgr: np.ndarray) -> np.ndarray:
    if mesh.visual is not None and getattr(mesh.visual, "vertex_colors", None) is not None:
        vc = np.asarray(mesh.visual.vertex_colors)
        if vc.ndim == 2 and vc.shape[0] == len(mesh.vertices) and vc.shape[1] >= 3:
            colors_rgb = vc[:, :3].astype(np.float32)
            colors_bgr = colors_rgb[:, ::-1]
            face_colors = colors_bgr[mesh.faces].mean(axis=1)
            return np.clip(face_colors, 0, 255).astype(np.uint8)
    return np.repeat(fallback_bgr.reshape(1, 3), len(mesh.faces), axis=0)


def rasterize_mesh_overlay(
    image_bgr: np.ndarray,
    K: np.ndarray,
    ob_in_cam: np.ndarray,
    vertices_obj: np.ndarray,
    faces: np.ndarray,
    face_colors_bgr: np.ndarray,
    alpha: float,
) -> np.ndarray:
    h, w = image_bgr.shape[:2]
    uv, z, valid = project_points(vertices_obj, ob_in_cam, K)
    frame = image_bgr.copy()
    zbuffer = np.full((h, w), np.inf, dtype=np.float32)
    color_buffer = np.zeros((h, w, 3), dtype=np.uint8)

    for face_id, face in enumerate(faces):
        i0, i1, i2 = int(face[0]), int(face[1]), int(face[2])
        if not (valid[i0] and valid[i1] and valid[i2]):
            continue

        p0 = uv[i0]
        p1 = uv[i1]
        p2 = uv[i2]
        z0, z1, z2 = float(z[i0]), float(z[i1]), float(z[i2])
        if z0 <= 0 or z1 <= 0 or z2 <= 0:
            continue

        min_x = max(int(np.floor(min(p0[0], p1[0], p2[0]))), 0)
        max_x = min(int(np.ceil(max(p0[0], p1[0], p2[0]))), w - 1)
        min_y = max(int(np.floor(min(p0[1], p1[1], p2[1]))), 0)
        max_y = min(int(np.ceil(max(p0[1], p1[1], p2[1]))), h - 1)
        if min_x > max_x or min_y > max_y:
            continue

        tri_local = np.array(
            [[p0[0] - min_x, p0[1] - min_y], [p1[0] - min_x, p1[1] - min_y], [p2[0] - min_x, p2[1] - min_y]],
            dtype=np.float32,
        )
        patch_w = max_x - min_x + 1
        patch_h = max_y - min_y + 1
        tri_mask = np.zeros((patch_h, patch_w), dtype=np.uint8)
        cv2.fillConvexPoly(tri_mask, np.round(tri_local).astype(np.int32), 1)
        if tri_mask.sum() == 0:
            continue

        ys, xs = np.nonzero(tri_mask)
        px = xs.astype(np.float32) + min_x
        py = ys.astype(np.float32) + min_y

        denom = (p1[1] - p2[1]) * (p0[0] - p2[0]) + (p2[0] - p1[0]) * (p0[1] - p2[1])
        if abs(denom) < 1e-8:
            continue

        w0 = ((p1[1] - p2[1]) * (px - p2[0]) + (p2[0] - p1[0]) * (py - p2[1])) / denom
        w1 = ((p2[1] - p0[1]) * (px - p2[0]) + (p0[0] - p2[0]) * (py - p2[1])) / denom
        w2 = 1.0 - w0 - w1

        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if not np.any(inside):
            continue

        px_i = px[inside].astype(np.int32)
        py_i = py[inside].astype(np.int32)
        depth = (w0[inside] * z0 + w1[inside] * z1 + w2[inside] * z2).astype(np.float32)

        current = zbuffer[py_i, px_i]
        update = depth < current
        if not np.any(update):
            continue

        ux = px_i[update]
        uy = py_i[update]
        zbuffer[uy, ux] = depth[update]
        color_buffer[uy, ux] = face_colors_bgr[face_id]

    rendered_mask = np.isfinite(zbuffer)
    if np.any(rendered_mask):
        src = frame[rendered_mask].astype(np.float32)
        obj = color_buffer[rendered_mask].astype(np.float32)
        frame[rendered_mask] = np.clip((1.0 - alpha) * src + alpha * obj, 0, 255).astype(np.uint8)
    return frame


def write_mp4(frame_paths: List[Path], out_path: Path, fps: float) -> None:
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
    vertices_obj = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces, dtype=np.int32)
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError(f"Expected triangular faces, got shape {faces.shape}")
    to_origin, extents = trimesh.bounds.oriented_bounds(mesh)
    center_tf = np.linalg.inv(to_origin)
    bbox_corners_obj = _bbox_corners_from_extents(np.asarray(extents, dtype=np.float32))

    fallback_color = parse_bgr(args.mesh_color_bgr)
    face_colors_bgr = make_face_colors(mesh, fallback_color)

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

        ob_in_cam = np.loadtxt(pose_path).reshape(4, 4)
        if args.vis_mode == "bbox":
            center_pose = ob_in_cam @ center_tf
            vis = draw_bbox_overlay(
                image_bgr=image_bgr,
                K=K,
                ob_in_cam=center_pose,
                bbox_corners_obj=bbox_corners_obj,
                line_width=2,
                color_bgr=(0, 255, 0),
            )
        else:
            vis = rasterize_mesh_overlay(
                image_bgr=image_bgr,
                K=K,
                ob_in_cam=ob_in_cam,
                vertices_obj=vertices_obj,
                faces=faces,
                face_colors_bgr=face_colors_bgr,
                alpha=float(args.overlay_alpha),
            )

        out_path = output_dir / f"{frame_id}.png"
        cv2.imwrite(str(out_path), vis)
        output_frames.append(out_path)
        written += 1

    print(f"Saved {written} overlay frames to {output_dir} using vis_mode={args.vis_mode}")
    if args.mp4_path:
        mp4_path = Path(args.mp4_path).resolve()
        write_mp4(output_frames, mp4_path, fps=float(args.fps))
        print(f"Saved overlay video to {mp4_path}")


if __name__ == "__main__":
    main()
