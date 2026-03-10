"""Visualize object tracking results with depth error analysis.

Output video has 1 row with 3 panels:
  Original RGB | Object mesh overlay | Depth error map (object region)

Supports two input modes:
  1. Canonical mesh + per-frame pose:
       --object-mesh ... --object-poses-dir ...
  2. Per-frame posed meshes:
       --posed-meshes-dir ...
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import trimesh
from PIL import Image
from tqdm import tqdm

from mocap_hoi4d.visualization.utils import export_gif, export_video


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visualize object tracking with depth error."
    )
    parser.add_argument("--object-mesh", default=None,
                        help="Path to canonical object mesh (.ply/.obj). "
                             "Required if --posed-meshes-dir is not given.")
    parser.add_argument("--object-poses-dir", default=None,
                        help="Dir with per-frame 4x4 pose .txt files (e.g. 000000.txt). "
                             "Required if --posed-meshes-dir is not given.")
    parser.add_argument("--posed-meshes-dir", default=None,
                        help="Dir with per-frame posed mesh files (.ply/.obj). "
                             "Alternative to --object-mesh + --object-poses-dir.")
    parser.add_argument("--flip-yz", action="store_true",
                        help="Swap Y and Z axes on posed meshes (negate Y & Z). "
                             "Only used with --posed-meshes-dir.")
    parser.add_argument("--depth-dir", required=True,
                        help="Depth npz directory (contains depth + intrinsics)")
    parser.add_argument("--object-mask-dir", required=True,
                        help="Object mask directory (binary mask PNGs)")
    parser.add_argument("--frames-dir", required=True,
                        help="RGB frames directory (jpg/png)")
    parser.add_argument("--output-path", required=True,
                        help="Output video path (.mp4)")

    parser.add_argument("--max-height", type=int, default=720,
                        help="Max panel height. 0 = original resolution.")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--max-frames", type=int, default=0, help="0 = all frames")
    parser.add_argument("--mesh-color", type=str, default="0.8,0.55,0.35",
                        help="Object mesh base color as r,g,b in [0,1]")

    parser.add_argument("--erode-size", type=int, default=0,
                        help="Erode kernel size for object mask. 0=no erosion, "
                             "-1=auto (~2%% of shorter side), >0=explicit size.")
    parser.add_argument("--error-percentile", type=float, default=99.0,
                        help="Percentile for colormap max to exclude outliers (default 99)")
    parser.add_argument("--print-depth-errors", action="store_true",
                        help="Print per-frame depth error range")

    parser.add_argument("--sam-3d-body-dir",
                        default=os.path.expanduser("~/work/sam/sam-3d-body"),
                        help="Path to sam-3d-body repo (for its Renderer)")
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_FRAME_RE = re.compile(r"(frame_)?(\d+)")


def _parse_frame_idx(name: str) -> int | None:
    m = _FRAME_RE.search(name)
    return int(m.group(2)) if m else None


def _find_frame_image(frames_dir: Path, frame_idx: int) -> Path | None:
    for fmt in ("{:05d}", "frame_{:05d}", "{:06d}", "frame_{:06d}"):
        for ext in (".jpg", ".png"):
            p = frames_dir / (fmt.format(frame_idx) + ext)
            if p.exists():
                return p
    return None


def _list_depth_paths(depth_dir: Path) -> dict[int, Path]:
    out = {}
    for p in sorted(depth_dir.glob("frame_*.npz")):
        idx = _parse_frame_idx(p.name)
        if idx is not None and idx not in out:
            out[idx] = p
    return out


def _list_mask_paths(mask_dir: Path) -> dict[int, Path]:
    out = {}
    for p in sorted(mask_dir.iterdir()):
        if not p.is_file() or p.suffix.lower() not in (".png", ".jpg", ".jpeg"):
            continue
        idx = _parse_frame_idx(p.stem)
        if idx is not None and idx not in out:
            out[idx] = p
    return out


def _list_pose_paths(poses_dir: Path) -> dict[int, Path]:
    out = {}
    for p in sorted(poses_dir.glob("*.txt")):
        idx = _parse_frame_idx(p.stem)
        if idx is not None and idx not in out:
            out[idx] = p
    return out


def _list_posed_mesh_paths(meshes_dir: Path) -> dict[int, Path]:
    out = {}
    for p in sorted(meshes_dir.iterdir()):
        if not p.is_file() or p.suffix.lower() not in (".ply", ".obj", ".stl", ".off"):
            continue
        idx = _parse_frame_idx(p.stem)
        if idx is not None and idx not in out:
            out[idx] = p
    return out


def _load_pose_matrix(path: Path) -> np.ndarray:
    mat = np.loadtxt(str(path), dtype=np.float64)
    if mat.shape != (4, 4):
        raise ValueError(f"Expected 4x4 pose matrix, got {mat.shape} in {path}")
    return mat


def _apply_pose(vertices: np.ndarray, pose: np.ndarray) -> np.ndarray:
    """Apply 4x4 pose to vertices: V_cam = V_obj @ R^T + t."""
    R = pose[:3, :3]
    t = pose[:3, 3]
    return (vertices @ R.T) + t


def _load_depth_and_mask(
    depth_path: Path,
    mask_path: Path | None,
    erode_size: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load GT depth and object mask. Returns (depth, mask_bin, K).

    Args:
        erode_size: Erode kernel size for the mask. 0 = no erosion.
            A positive value uses that as the kernel diameter.
            A negative value (e.g. -1) computes ~2% of the shorter image side.
    """
    data = np.load(str(depth_path), allow_pickle=False)
    depth = np.asarray(data["depth"], dtype=np.float32)
    if "intrinsics_denormalized" in data:
        K = np.asarray(data["intrinsics_denormalized"], dtype=np.float64).reshape(3, 3)
    elif "intrinsics" in data:
        K = np.asarray(data["intrinsics"], dtype=np.float64).reshape(3, 3)
    else:
        raise KeyError(f"Missing intrinsics in {depth_path}")

    if mask_path is not None and mask_path.exists():
        mask_img = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
        if mask_img is not None:
            if mask_img.ndim == 3:
                mask_img = mask_img[..., 0]
            mask_bin = (mask_img > 0).astype(np.uint8)
        else:
            mask_bin = np.ones(depth.shape[:2], dtype=np.uint8)
    else:
        mask_bin = np.ones(depth.shape[:2], dtype=np.uint8)

    if erode_size != 0:
        if erode_size < 0:
            erode_ksize = max(3, int(min(depth.shape[:2]) * 0.02) | 1)
        else:
            erode_ksize = erode_size if erode_size % 2 == 1 else erode_size + 1
        erode_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_ksize, erode_ksize))
        mask_bin = cv2.erode(mask_bin, erode_kernel, iterations=1)

    return depth, mask_bin, K


def _parse_color(text: str) -> tuple[float, float, float]:
    vals = tuple(float(x.strip()) for x in text.split(","))
    assert len(vals) == 3 and all(0 <= v <= 1 for v in vals)
    return vals


def resize_to_height(img: np.ndarray, target_h: int) -> np.ndarray:
    h, w = img.shape[:2]
    if h == target_h:
        return img
    scale = target_h / h
    new_w = int(round(w * scale))
    resample = Image.LANCZOS if scale < 1 else Image.BILINEAR
    return np.array(Image.fromarray(img).resize((new_w, target_h), resample))


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def _get_renderer_class(sam_3d_body_dir: str):
    sam_dir = os.path.expanduser(sam_3d_body_dir)
    if sam_dir not in sys.path:
        sys.path.insert(0, sam_dir)
    try:
        from sam_3d_body.visualization.renderer import Renderer
        return Renderer
    except ImportError:
        from mocap_hoi4d.tools.renderer import Renderer
        return Renderer


def render_overlay(
    frame_rgb: np.ndarray,
    vertices: np.ndarray,
    faces: np.ndarray,
    focal_length: float,
    RendererClass,
    mesh_color: tuple[float, float, float],
) -> np.ndarray:
    """Render object mesh overlaid on an RGB frame. Returns RGB uint8."""
    frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    renderer = RendererClass(focal_length=float(focal_length), faces=faces.astype(np.int32))
    rendered = renderer(
        vertices.astype(np.float32),
        np.zeros(3, dtype=np.float32),
        frame_bgr.copy(),
        mesh_base_color=mesh_color,
        scene_bg_color=(1, 1, 1),
    )
    out_bgr = np.clip(rendered * 255.0, 0, 255).astype(np.uint8)
    return cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB)


def render_object_depth(
    vertices: np.ndarray,
    faces: np.ndarray,
    focal_length: float,
    h: int,
    w: int,
) -> np.ndarray:
    """Render object mesh depth map using pyrender. Returns (H, W) float32 depth."""
    import pyrender
    import trimesh as tm

    mesh = tm.Trimesh(vertices.copy(), faces.copy())
    rot = tm.transformations.rotation_matrix(np.radians(180), [1, 0, 0])
    mesh.apply_transform(rot)
    mesh = pyrender.Mesh.from_trimesh(mesh)

    scene = pyrender.Scene(bg_color=[0, 0, 0, 0], ambient_light=(0.3, 0.3, 0.3))
    scene.add(mesh, "mesh")

    camera_pose = np.eye(4, dtype=np.float64)
    camera = pyrender.IntrinsicsCamera(
        fx=focal_length, fy=focal_length,
        cx=w / 2.0, cy=h / 2.0,
        zfar=1e12,
    )
    scene.add(camera, pose=camera_pose)

    renderer = pyrender.OffscreenRenderer(viewport_width=w, viewport_height=h)
    _, depth = renderer.render(scene)
    renderer.delete()
    return depth.astype(np.float32)


# ---------------------------------------------------------------------------
# Colorbar
# ---------------------------------------------------------------------------

def _make_colorbar_image(
    vmin: float,
    vmax: float,
    height: int = 512,
    width: int = 160,
) -> np.ndarray:
    """Vertical colorbar (no text). Top=vmax(red), bottom=vmin(blue), JET."""
    grad = np.linspace(1, 0, height, dtype=np.float32)
    grad_u8 = (grad * 255).astype(np.uint8)
    strip = np.tile(grad_u8[:, None], (1, width))
    colored = cv2.applyColorMap(strip, cv2.COLORMAP_JET)
    colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
    return colored


def _save_colorbar(
    vmin: float,
    vmax: float,
    output_path: Path,
    height: int = 512,
) -> Path:
    bar_path = output_path.with_name(output_path.stem + "_colorbar.png")
    img = _make_colorbar_image(vmin, vmax, height=height)
    Image.fromarray(img).save(str(bar_path))
    print(f"Saved colorbar to {bar_path}")
    return bar_path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    frames_dir = Path(args.frames_dir).expanduser().resolve()
    depth_dir = Path(args.depth_dir).expanduser().resolve()
    mask_dir = Path(args.object_mask_dir).expanduser().resolve()
    output_path = Path(args.output_path).expanduser().resolve()
    mesh_color = _parse_color(args.mesh_color)

    # Determine input mode: posed meshes vs canonical mesh + poses
    use_posed_meshes = args.posed_meshes_dir is not None
    if use_posed_meshes:
        posed_meshes_dir = Path(args.posed_meshes_dir).expanduser().resolve()
        posed_mesh_map = _list_posed_mesh_paths(posed_meshes_dir)
        if not posed_mesh_map:
            raise RuntimeError(f"No mesh files found in {posed_meshes_dir}")
        common_frames = sorted(posed_mesh_map.keys())
        obj_verts_canonical = None
        obj_faces = None
        pose_map = None
    else:
        if args.object_mesh is None or args.object_poses_dir is None:
            raise RuntimeError(
                "Either --posed-meshes-dir or both --object-mesh and --object-poses-dir are required."
            )
        poses_dir = Path(args.object_poses_dir).expanduser().resolve()
        obj_mesh = trimesh.load(
            str(Path(args.object_mesh).expanduser().resolve()),
            force="mesh", process=False,
        )
        obj_verts_canonical = np.asarray(obj_mesh.vertices, dtype=np.float64)
        obj_faces = np.asarray(obj_mesh.faces, dtype=np.int32)
        pose_map = _list_pose_paths(poses_dir)
        posed_mesh_map = None
        common_frames = sorted(pose_map.keys())
        if not common_frames:
            raise RuntimeError("No pose files found.")

    if args.max_frames > 0:
        common_frames = common_frames[:args.max_frames]

    # Index maps for depth and mask (shared by both modes)
    depth_map = _list_depth_paths(depth_dir)
    mask_map = _list_mask_paths(mask_dir)

    # Get renderer
    RendererClass = _get_renderer_class(args.sam_3d_body_dir)

    panel_h = args.max_height if args.max_height > 0 else 0

    # -------------------------------------------------------------------
    # Pass 1: compute per-frame data and collect global error range
    # -------------------------------------------------------------------
    frame_cache: list[dict] = []
    global_error_max: float = 0.0
    _all_errors: list[np.ndarray] = []

    for frame_idx in tqdm(common_frames, desc="pass 1: compute depths & errors"):
        frame_path = _find_frame_image(frames_dir, frame_idx)
        if frame_path is None:
            continue
        frame_rgb = np.array(Image.open(str(frame_path)).convert("RGB"))
        h, w = frame_rgb.shape[:2]

        depth_path = depth_map.get(frame_idx)
        mask_path = mask_map.get(frame_idx)
        gt_depth = None
        mask_bin = None
        focal = float(max(h, w))

        if depth_path is not None:
            gt_depth, mask_bin, K = _load_depth_and_mask(depth_path, mask_path, erode_size=args.erode_size)
            focal = float(0.5 * (K[0, 0] + K[1, 1]))

        # Get object vertices & faces for this frame
        if use_posed_meshes:
            pm = trimesh.load(str(posed_mesh_map[frame_idx]), force="mesh", process=False)
            verts_posed = np.asarray(pm.vertices, dtype=np.float64)
            if args.flip_yz:
                verts_posed[:, 1] = -verts_posed[:, 1]
                verts_posed[:, 2] = -verts_posed[:, 2]
            faces = np.asarray(pm.faces, dtype=np.int32)
        else:
            pose_4x4 = _load_pose_matrix(pose_map[frame_idx])
            verts_posed = _apply_pose(obj_verts_canonical, pose_4x4)
            faces = obj_faces

        # Overlay
        p2 = render_overlay(frame_rgb, verts_posed, faces, focal, RendererClass, mesh_color)

        # Error computation
        error_arr = None
        valid_mask = None

        if gt_depth is not None and mask_bin is not None:
            if gt_depth.shape[:2] != (h, w):
                gt_depth = cv2.resize(gt_depth, (w, h), interpolation=cv2.INTER_LINEAR)
                mask_bin = cv2.resize(mask_bin, (w, h), interpolation=cv2.INTER_NEAREST)

            obj_depth = render_object_depth(verts_posed, faces, focal, h, w)

            valid_gt = (mask_bin > 0) & np.isfinite(gt_depth) & (gt_depth > 1e-6)
            valid_obj = (obj_depth > 1e-6) & np.isfinite(obj_depth)
            valid = valid_gt & valid_obj

            err = np.zeros_like(gt_depth)
            err[valid] = np.abs(gt_depth[valid] - obj_depth[valid])

            if np.any(valid):
                _all_errors.append(err[valid].copy())

                if args.print_depth_errors:
                    e_max = float(np.max(err[valid]))
                    e_min = float(np.min(err[valid]))
                    print(f"  frame {frame_idx:05d}  error=[{e_min:.4f}, {e_max:.4f}]")

            error_arr = err
            valid_mask = valid

        frame_cache.append({
            "frame_rgb": frame_rgb,
            "h": h, "w": w,
            "p2": p2,
            "error": error_arr,
            "valid_mask": valid_mask,
        })

    if not frame_cache:
        raise RuntimeError("No frames rendered. Check frame index alignment.")

    # Use 99th percentile as colormap ceiling to exclude outliers
    if _all_errors:
        all_err = np.concatenate(_all_errors)
        global_error_max = float(np.percentile(all_err, args.error_percentile))
    global_error_max = max(global_error_max, 1e-4)
    pctl = args.error_percentile
    print(f"Global depth error range ({pctl}th pctl): [0, {global_error_max:.4f}] m")

    def _error_stats_line(name: str, chunks: list[np.ndarray]) -> str:
        if chunks:
            arr = np.concatenate(chunks)
            return (f"  {name}: mean={np.mean(arr):.4f}, std={np.std(arr):.4f}, "
                    f"min={np.min(arr):.4f}, max={np.max(arr):.4f}, "
                    f"median={np.median(arr):.4f} m  ({len(arr)} pixels)")
        return f"  {name}: no valid pixels"

    stats_lines = [
        f"Global depth error range ({pctl}th pctl): [0, {global_error_max:.4f}] m",
        _error_stats_line("depth_error (col 3)", _all_errors),
    ]
    for line in stats_lines:
        print(line)

    stats_path = output_path.with_name(output_path.stem + "_error_stats.txt")
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.write_text("\n".join(stats_lines) + "\n")
    print(f"Saved error stats to {stats_path}")

    # -------------------------------------------------------------------
    # Pass 2: apply unified colormap and compose frames
    # -------------------------------------------------------------------
    combined_frames: list[np.ndarray] = []

    for fd in tqdm(frame_cache, desc="pass 2: colormap & compose"):
        frame_rgb = fd["frame_rgb"]
        h, w = fd["h"], fd["w"]
        p1 = frame_rgb
        p2 = fd["p2"]

        if fd["error"] is not None and fd["valid_mask"] is not None:
            valid = fd["valid_mask"]
            err = fd["error"]

            # Exclude outlier pixels exceeding the percentile threshold
            valid = valid & (err <= global_error_max)

            normed = np.clip(err / global_error_max, 0, 1)
            normed_u8 = (normed * 255).astype(np.uint8)
            p3 = cv2.applyColorMap(normed_u8, cv2.COLORMAP_JET)
            p3 = cv2.cvtColor(p3, cv2.COLOR_BGR2RGB)
            p3[~valid] = 0
        else:
            p3 = np.zeros((h, w, 3), dtype=np.uint8)

        # Resize panels
        if panel_h > 0:
            p1 = resize_to_height(p1, panel_h)
            p2 = resize_to_height(p2, panel_h)
            p3 = resize_to_height(p3, panel_h)

        target_w = p1.shape[1]
        ph = p1.shape[0]

        def _ensure_size(img):
            if img.shape[1] != target_w or img.shape[0] != ph:
                return np.array(Image.fromarray(img).resize((target_w, ph), Image.BILINEAR))
            return img

        p2 = _ensure_size(p2)
        p3 = _ensure_size(p3)

        row = np.concatenate([p1, p2, p3], axis=1)
        combined_frames.append(row)

    print(f"Rendered {len(combined_frames)} frames")

    export_video(combined_frames, output_path, fps=args.fps)
    export_gif(combined_frames, output_path.with_suffix(".gif"), fps=args.fps, num_rows=1)

    # Export colorbar
    bar_height = combined_frames[0].shape[0] if combined_frames else 512
    _save_colorbar(0.0, global_error_max, output_path, height=bar_height)


if __name__ == "__main__":
    main()
