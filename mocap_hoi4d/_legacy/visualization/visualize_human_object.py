"""Visualize human body and object meshes together.

Output modes (--output-mode):
  overlay           – mesh overlay only
  rgb-overlay       – Original RGB | overlay
  rgb-overlay-error – Original RGB | overlay | depth error heatmap  (default)

Each mode can be combined with --side-view to append a side-view panel
(white background) to the right.

Human body input modes:
  1. SMPL parameters:  --smpl-params ... --smpl-model-path ...
  2. Per-frame posed meshes:  --human-meshes-dir ...

Object input modes:
  1. Canonical mesh + per-frame pose:  --object-mesh ... --object-poses-dir ...
  2. Per-frame posed meshes:  --object-meshes-dir ...
"""

from __future__ import annotations

import argparse
import os
import re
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
        description="Visualize human body and object meshes together with depth error."
    )

    # --- Human body ---
    human = parser.add_argument_group("human body")
    human.add_argument("--smpl-params", default=None,
                       help="SMPL/SMPL-X params .npz file.")
    human.add_argument("--smpl-model-path", default=None,
                       help="SMPL model root path for smplx.create.")
    human.add_argument("--smpl-model-type", default="smplx",
                       choices=["smpl", "smplx"])
    human.add_argument("--gender", default="neutral",
                       choices=["neutral", "male", "female"])
    human.add_argument("--num-betas", type=int, default=10)
    human.add_argument("--flat-hand-mean", action="store_true")
    human.add_argument("--human-meshes-dir", default=None,
                       help="Dir with per-frame human posed mesh files (.ply/.obj). "
                            "Alternative to --smpl-params.")
    human.add_argument("--human-flip-yz", action="store_true",
                       help="Negate Y & Z on human posed meshes.")
    human.add_argument("--human-mesh-color", type=str,
                       default="0.65098039,0.74117647,0.85882353",
                       help="Human mesh color r,g,b in [0,1]")

    # --- Object ---
    obj = parser.add_argument_group("object")
    obj.add_argument("--object-mesh", default=None,
                     help="Path to canonical object mesh (.ply/.obj).")
    obj.add_argument("--object-poses-dir", default=None,
                     help="Dir with per-frame 4x4 pose .txt files.")
    obj.add_argument("--object-meshes-dir", default=None,
                     help="Dir with per-frame posed object mesh files (.ply/.obj).")
    obj.add_argument("--object-flip-yz", action="store_true",
                     help="Negate Y & Z on object posed meshes.")
    obj.add_argument("--object-mesh-color", type=str,
                     default="0.8,0.55,0.35",
                     help="Object mesh color r,g,b in [0,1]")

    # --- Shared ---
    parser.add_argument("--output-mode", default="rgb-overlay-error",
                        choices=["overlay", "rgb-overlay", "rgb-overlay-error"],
                        help="Panel layout: overlay | rgb-overlay | rgb-overlay-error (default)")
    parser.add_argument("--depth-dir", default=None,
                        help="Depth npz directory (contains depth + intrinsics). "
                             "Required for rgb-overlay-error mode.")
    parser.add_argument("--human-mask-dir", default=None,
                        help="Human mask directory (for depth error computation)")
    parser.add_argument("--object-mask-dir", default=None,
                        help="Object mask directory (for depth error computation)")
    parser.add_argument("--frames-dir", required=True,
                        help="RGB frames directory (jpg/png)")
    parser.add_argument("--output-path", required=True,
                        help="Output video path (.mp4)")

    parser.add_argument("--max-height", type=int, default=720,
                        help="Max panel height. 0 = original resolution.")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--max-frames", type=int, default=0, help="0 = all frames")

    parser.add_argument("--erode-size", type=int, default=0,
                        help="Erode kernel size for masks. 0=no erosion, "
                             "-1=auto (~2%% of shorter side), >0=explicit size.")
    parser.add_argument("--error-percentile", type=float, default=99.0,
                        help="Percentile for colormap max to exclude outliers")
    parser.add_argument("--print-depth-errors", action="store_true",
                        help="Print per-frame depth error range")

    parser.add_argument("--side-view", action="store_true",
                        help="Append a side-view panel (white background) to the right.")
    parser.add_argument("--side-view-yaw", type=float, default=90.0,
                        help="Yaw angle in degrees for side view (default: 90)")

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


def _list_mesh_paths(meshes_dir: Path) -> dict[int, Path]:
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
    R = pose[:3, :3]
    t = pose[:3, 3]
    return (vertices @ R.T) + t


def _load_depth_and_mask(
    depth_path: Path,
    mask_path: Path | None,
    erode_size: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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
        erode_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (erode_ksize, erode_ksize)
        )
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
# SMPL loading
# ---------------------------------------------------------------------------

def _load_smpl_params(npz_path: Path) -> tuple[dict[str, np.ndarray], np.ndarray]:
    with np.load(npz_path, allow_pickle=True) as data:
        loaded = {k: data[k] for k in data.files}

    num_frames = None
    for key, arr in loaded.items():
        if key in ("frame_names", "frame_indices"):
            continue
        arr_np = np.asarray(arr)
        if arr_np.ndim >= 1:
            num_frames = int(arr_np.shape[0])
            break
    if num_frames is None:
        raise ValueError(f"Cannot infer frame count from {npz_path}")

    if "frame_indices" in loaded:
        frame_indices = np.asarray(loaded["frame_indices"], dtype=np.int32).reshape(-1)
    elif "frame_names" in loaded:
        names = loaded["frame_names"]
        idxs = []
        for n in names.tolist():
            idx = _parse_frame_idx(str(n))
            idxs.append(len(idxs) if idx is None else idx)
        frame_indices = np.array(idxs, dtype=np.int32)
    else:
        frame_indices = np.arange(num_frames, dtype=np.int32)

    params = {}
    for key, arr in loaded.items():
        if key in ("frame_names", "frame_indices"):
            continue
        arr_np = np.asarray(arr)
        if arr_np.dtype.kind in ("f", "i", "u"):
            params[key] = arr_np.astype(np.float32)
        else:
            params[key] = arr_np
    return params, frame_indices


def _to_torch(arr: np.ndarray, idx: int, device: str):
    import torch
    i = min(idx, arr.shape[0] - 1)
    return torch.as_tensor(arr[i:i+1], device=device, dtype=torch.float32)


def _build_smpl_kwargs(
    params: dict[str, np.ndarray],
    seq_idx: int,
    model_type: str,
    model: Any,
    device: str,
) -> dict:
    import torch
    kw = {}
    for key in ("betas", "body_pose", "global_orient", "transl"):
        kw[key] = _to_torch(params[key], seq_idx, device)

    if model_type == "smplx":
        hd = 6 if getattr(model, "use_pca", False) else 45
        ed = int(getattr(model, "num_expression_coeffs", 10))
        for key, dim, shape_override in [
            ("left_hand_pose", hd, None),
            ("right_hand_pose", hd, None),
            ("jaw_pose", 3, (1, 1, 3)),
            ("leye_pose", 3, (1, 1, 3)),
            ("reye_pose", 3, (1, 1, 3)),
            ("expression", ed, None),
        ]:
            if key in params:
                kw[key] = _to_torch(params[key], seq_idx, device)
            else:
                s = shape_override if shape_override else (1, dim)
                kw[key] = torch.zeros(s, device=device, dtype=torch.float32)
    return kw


def _smpl_vertices(model, params, seq_idx, model_type, device) -> tuple[np.ndarray, np.ndarray]:
    """Run SMPL forward. Returns (vertices, faces) in render coords (y-down, z-forward)."""
    import torch
    kw = _build_smpl_kwargs(params, seq_idx, model_type, model, device)
    with torch.no_grad():
        verts = model(**kw).vertices[0].cpu().numpy().astype(np.float64)
    verts[:, 1] *= -1.0
    verts[:, 2] *= -1.0
    faces = np.asarray(model.faces, dtype=np.int32)
    return verts, faces


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def render_overlay(
    frame_rgb: np.ndarray,
    meshes: list[tuple[np.ndarray, np.ndarray, tuple[float, float, float]]],
    focal_length: float,
) -> np.ndarray:
    """Render all meshes in a single pyrender scene for correct occlusion.

    Args:
        meshes: list of (vertices, faces, color_rgb) tuples.

    Returns:
        RGB uint8 image with meshes composited onto the input.
    """
    import pyrender
    import trimesh as tm

    h, w = frame_rgb.shape[:2]
    rot = tm.transformations.rotation_matrix(np.radians(180), [1, 0, 0])

    scene = pyrender.Scene(bg_color=[0, 0, 0, 0], ambient_light=(0.3, 0.3, 0.3))

    for verts, faces, color_rgb in meshes:
        material = pyrender.MetallicRoughnessMaterial(
            metallicFactor=0.0,
            alphaMode="OPAQUE",
            baseColorFactor=(*color_rgb, 1.0),
        )
        mesh = tm.Trimesh(verts.copy(), faces.copy())
        mesh.apply_transform(rot)
        scene.add(pyrender.Mesh.from_trimesh(mesh, material=material))

    camera_pose = np.eye(4, dtype=np.float64)
    camera = pyrender.IntrinsicsCamera(
        fx=focal_length, fy=focal_length,
        cx=w / 2.0, cy=h / 2.0,
        zfar=1e12,
    )
    scene.add(camera, pose=camera_pose)

    # Lighting (raymond lights)
    try:
        from mocap_hoi4d.tools.renderer import create_raymond_lights
    except ImportError:
        create_raymond_lights = None
    if create_raymond_lights is not None:
        for node in create_raymond_lights():
            scene.add_node(node)

    renderer = pyrender.OffscreenRenderer(viewport_width=w, viewport_height=h)
    color, _ = renderer.render(scene, flags=pyrender.RenderFlags.RGBA)
    renderer.delete()

    color_f = color.astype(np.float32) / 255.0
    alpha = color_f[:, :, 3:4]
    bg = frame_rgb.astype(np.float32) / 255.0
    composited = color_f[:, :, :3] * alpha + bg * (1.0 - alpha)
    return np.clip(composited * 255.0, 0, 255).astype(np.uint8)


def render_sideview(
    meshes: list[tuple[np.ndarray, np.ndarray, tuple[float, float, float]]],
    focal_length: float,
    h: int,
    w: int,
    yaw_deg: float = 90.0,
) -> np.ndarray:
    """Render meshes from a rotated viewpoint on a white background.

    The camera is orbited around the mesh centroid by *yaw_deg* degrees
    (default 90 = side view from the right).

    Returns:
        RGB uint8 image (h, w, 3).
    """
    import pyrender
    import trimesh as tm

    rot_flip = tm.transformations.rotation_matrix(np.radians(180), [1, 0, 0])

    # Compute combined centroid (after flip) to orbit around
    all_verts = []
    scene = pyrender.Scene(bg_color=[255, 255, 255, 255], ambient_light=(0.3, 0.3, 0.3))
    for verts, faces, color_rgb in meshes:
        material = pyrender.MetallicRoughnessMaterial(
            metallicFactor=0.0,
            alphaMode="OPAQUE",
            baseColorFactor=(*color_rgb, 1.0),
        )
        mesh = tm.Trimesh(verts.copy(), faces.copy())
        mesh.apply_transform(rot_flip)
        all_verts.append(np.asarray(mesh.vertices))
        scene.add(pyrender.Mesh.from_trimesh(mesh, material=material))

    centroid = np.mean(np.concatenate(all_verts, axis=0), axis=0)

    # Camera: translate to centroid, rotate yaw, translate back
    yaw_rad = np.radians(yaw_deg)
    cam_pose = np.eye(4, dtype=np.float64)
    # Orbit: rotate camera around centroid
    T_to_origin = np.eye(4); T_to_origin[:3, 3] = -centroid
    T_back = np.eye(4); T_back[:3, 3] = centroid
    R_yaw = np.eye(4)
    R_yaw[0, 0] = np.cos(yaw_rad); R_yaw[0, 2] = np.sin(yaw_rad)
    R_yaw[2, 0] = -np.sin(yaw_rad); R_yaw[2, 2] = np.cos(yaw_rad)
    cam_pose = T_back @ R_yaw @ T_to_origin

    camera = pyrender.IntrinsicsCamera(
        fx=focal_length, fy=focal_length,
        cx=w / 2.0, cy=h / 2.0,
        zfar=1e12,
    )
    scene.add(camera, pose=cam_pose)

    try:
        from mocap_hoi4d.tools.renderer import create_raymond_lights
    except ImportError:
        create_raymond_lights = None
    if create_raymond_lights is not None:
        for node in create_raymond_lights():
            scene.add_node(node)

    renderer = pyrender.OffscreenRenderer(viewport_width=w, viewport_height=h)
    color, _ = renderer.render(scene, flags=pyrender.RenderFlags.RGBA)
    renderer.delete()
    return color[:, :, :3].copy()


def render_mesh_depth(
    vertices: np.ndarray,
    faces: np.ndarray,
    focal_length: float,
    h: int,
    w: int,
) -> np.ndarray:
    """Render mesh depth map using pyrender. Returns (H, W) float32 depth."""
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


def render_multi_mesh_depth(
    meshes: list[tuple[np.ndarray, np.ndarray]],
    focal_length: float,
    h: int,
    w: int,
) -> np.ndarray:
    """Render multiple meshes into a single depth map. Returns (H, W) float32."""
    import pyrender
    import trimesh as tm

    scene = pyrender.Scene(bg_color=[0, 0, 0, 0], ambient_light=(0.3, 0.3, 0.3))
    rot = tm.transformations.rotation_matrix(np.radians(180), [1, 0, 0])

    for verts, faces in meshes:
        mesh = tm.Trimesh(verts.copy(), faces.copy())
        mesh.apply_transform(rot)
        scene.add(pyrender.Mesh.from_trimesh(mesh))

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
    output_path = Path(args.output_path).expanduser().resolve()
    human_color = _parse_color(args.human_mesh_color)
    object_color = _parse_color(args.object_mesh_color)

    need_error = args.output_mode == "rgb-overlay-error"

    # ---------------------------------------------------------------
    # Resolve human input mode
    # ---------------------------------------------------------------
    use_smpl = args.smpl_params is not None
    use_human_meshes = args.human_meshes_dir is not None
    if not use_smpl and not use_human_meshes:
        raise RuntimeError(
            "Human body input required: provide --smpl-params or --human-meshes-dir."
        )
    if use_smpl and use_human_meshes:
        raise RuntimeError(
            "Provide only one of --smpl-params or --human-meshes-dir, not both."
        )

    smpl_model = None
    smpl_params = None
    smpl_frame_map: dict[int, int] | None = None
    human_mesh_map: dict[int, Path] | None = None

    if use_smpl:
        if args.smpl_model_path is None:
            raise RuntimeError("--smpl-model-path is required when using --smpl-params.")
        import smplx
        import torch
        smpl_params, smpl_indices = _load_smpl_params(
            Path(args.smpl_params).expanduser().resolve()
        )
        smpl_frame_map = {int(fi): si for si, fi in enumerate(smpl_indices)}
        smpl_model = smplx.create(
            model_path=str(Path(args.smpl_model_path).expanduser().resolve()),
            model_type=args.smpl_model_type,
            gender=args.gender,
            ext="npz",
            num_betas=args.num_betas,
            use_pca=False,
            flat_hand_mean=args.flat_hand_mean,
        ).to(args.device)
        human_frame_set = set(smpl_frame_map.keys())
    else:
        human_meshes_dir = Path(args.human_meshes_dir).expanduser().resolve()
        human_mesh_map = _list_mesh_paths(human_meshes_dir)
        if not human_mesh_map:
            raise RuntimeError(f"No mesh files found in {human_meshes_dir}")
        human_frame_set = set(human_mesh_map.keys())

    # ---------------------------------------------------------------
    # Resolve object input mode
    # ---------------------------------------------------------------
    use_obj_posed = args.object_meshes_dir is not None
    use_obj_canonical = args.object_mesh is not None or args.object_poses_dir is not None
    if not use_obj_posed and not use_obj_canonical:
        raise RuntimeError(
            "Object input required: provide --object-meshes-dir "
            "or both --object-mesh and --object-poses-dir."
        )
    if use_obj_posed and use_obj_canonical:
        raise RuntimeError(
            "Provide only one object input mode: --object-meshes-dir "
            "or --object-mesh + --object-poses-dir."
        )

    obj_verts_canonical = None
    obj_faces_canonical = None
    obj_pose_map: dict[int, Path] | None = None
    obj_mesh_map: dict[int, Path] | None = None

    if use_obj_posed:
        obj_meshes_dir = Path(args.object_meshes_dir).expanduser().resolve()
        obj_mesh_map = _list_mesh_paths(obj_meshes_dir)
        if not obj_mesh_map:
            raise RuntimeError(f"No mesh files found in {obj_meshes_dir}")
        obj_frame_set = set(obj_mesh_map.keys())
    else:
        if args.object_mesh is None or args.object_poses_dir is None:
            raise RuntimeError(
                "--object-mesh and --object-poses-dir are both required "
                "when not using --object-meshes-dir."
            )
        obj_tm = trimesh.load(
            str(Path(args.object_mesh).expanduser().resolve()),
            force="mesh", process=False,
        )
        obj_verts_canonical = np.asarray(obj_tm.vertices, dtype=np.float64)
        obj_faces_canonical = np.asarray(obj_tm.faces, dtype=np.int32)
        poses_dir = Path(args.object_poses_dir).expanduser().resolve()
        obj_pose_map = _list_pose_paths(poses_dir)
        if not obj_pose_map:
            raise RuntimeError("No pose files found.")
        obj_frame_set = set(obj_pose_map.keys())

    # Common frames
    common_frames = sorted(human_frame_set & obj_frame_set)
    if not common_frames:
        raise RuntimeError("No common frame indices between human and object inputs.")
    if args.max_frames > 0:
        common_frames = common_frames[:args.max_frames]

    # Depth and mask maps
    if args.depth_dir is not None:
        depth_dir = Path(args.depth_dir).expanduser().resolve()
        depth_map = _list_depth_paths(depth_dir)
    else:
        if need_error:
            raise RuntimeError("--depth-dir is required for rgb-overlay-error mode.")
        depth_map = {}

    if need_error:
        human_mask_map = _list_mask_paths(
            Path(args.human_mask_dir).expanduser().resolve()
        ) if args.human_mask_dir else {}
        obj_mask_map = _list_mask_paths(
            Path(args.object_mask_dir).expanduser().resolve()
        ) if args.object_mask_dir else {}
    else:
        human_mask_map = {}
        obj_mask_map = {}

    panel_h = args.max_height if args.max_height > 0 else 0

    # -------------------------------------------------------------------
    # Pass 1: compute per-frame data and collect global error range
    # -------------------------------------------------------------------
    frame_cache: list[dict] = []
    _all_errors: list[np.ndarray] = []

    for frame_idx in tqdm(common_frames, desc="pass 1: load meshes" + (" & errors" if need_error else "")):
        frame_path = _find_frame_image(frames_dir, frame_idx)
        if frame_path is None:
            continue
        frame_rgb = np.array(Image.open(str(frame_path)).convert("RGB"))
        h, w = frame_rgb.shape[:2]

        # Focal length: try to read from depth file, else use max(h, w)
        focal = float(max(h, w))
        gt_depth = None
        depth_path = depth_map.get(frame_idx)

        if depth_path is not None:
            data = np.load(str(depth_path), allow_pickle=False)
            K = None
            if "intrinsics_denormalized" in data:
                K = np.asarray(data["intrinsics_denormalized"], dtype=np.float64).reshape(3, 3)
            elif "intrinsics" in data:
                K = np.asarray(data["intrinsics"], dtype=np.float64).reshape(3, 3)
            if K is not None:
                focal = float(0.5 * (K[0, 0] + K[1, 1]))
            if need_error:
                gt_depth = np.asarray(data["depth"], dtype=np.float32)

        # --- Human vertices ---
        if use_smpl:
            seq_idx = smpl_frame_map[frame_idx]
            human_verts, human_faces = _smpl_vertices(
                smpl_model, smpl_params, seq_idx,
                args.smpl_model_type, args.device,
            )
        else:
            pm = trimesh.load(
                str(human_mesh_map[frame_idx]), force="mesh", process=False,
            )
            human_verts = np.asarray(pm.vertices, dtype=np.float64)
            if args.human_flip_yz:
                human_verts[:, 1] = -human_verts[:, 1]
                human_verts[:, 2] = -human_verts[:, 2]
            human_faces = np.asarray(pm.faces, dtype=np.int32)

        # --- Object vertices ---
        if use_obj_posed:
            pm = trimesh.load(
                str(obj_mesh_map[frame_idx]), force="mesh", process=False,
            )
            obj_verts = np.asarray(pm.vertices, dtype=np.float64)
            if args.object_flip_yz:
                obj_verts[:, 1] = -obj_verts[:, 1]
                obj_verts[:, 2] = -obj_verts[:, 2]
            obj_faces = np.asarray(pm.faces, dtype=np.int32)
        else:
            pose_4x4 = _load_pose_matrix(obj_pose_map[frame_idx])
            obj_verts = _apply_pose(obj_verts_canonical, pose_4x4)
            obj_faces = obj_faces_canonical

        # --- Overlay (human + object) ---
        mesh_list = [
            (obj_verts, obj_faces, object_color),
            (human_verts, human_faces, human_color),
        ]
        p2 = render_overlay(frame_rgb, mesh_list, focal)

        # --- Side view (optional) ---
        p_side = None
        if args.side_view:
            p_side = render_sideview(
                mesh_list, focal, h, w, yaw_deg=args.side_view_yaw,
            )

        # --- Depth error (only in error mode) ---
        error_arr = None
        valid_mask = None

        if need_error and gt_depth is not None:
            # Build combined mask
            h_mask_path = human_mask_map.get(frame_idx)
            o_mask_path = obj_mask_map.get(frame_idx)

            combined_mask = np.zeros(gt_depth.shape[:2], dtype=np.uint8)
            for mp in (h_mask_path, o_mask_path):
                if mp is not None and mp.exists():
                    m_img = cv2.imread(str(mp), cv2.IMREAD_UNCHANGED)
                    if m_img is not None:
                        if m_img.ndim == 3:
                            m_img = m_img[..., 0]
                        combined_mask = np.maximum(combined_mask, (m_img > 0).astype(np.uint8))

            # If no mask dirs provided, use full image
            if not human_mask_map and not obj_mask_map:
                combined_mask = np.ones(gt_depth.shape[:2], dtype=np.uint8)

            # Optional erosion
            if args.erode_size != 0:
                if args.erode_size < 0:
                    erode_ksize = max(3, int(min(gt_depth.shape[:2]) * 0.02) | 1)
                else:
                    erode_ksize = (
                        args.erode_size if args.erode_size % 2 == 1
                        else args.erode_size + 1
                    )
                erode_kernel = cv2.getStructuringElement(
                    cv2.MORPH_ELLIPSE, (erode_ksize, erode_ksize)
                )
                combined_mask = cv2.erode(combined_mask, erode_kernel, iterations=1)

            if gt_depth.shape[:2] != (h, w):
                gt_depth = cv2.resize(gt_depth, (w, h), interpolation=cv2.INTER_LINEAR)
                combined_mask = cv2.resize(
                    combined_mask, (w, h), interpolation=cv2.INTER_NEAREST
                )

            # Render combined depth
            rendered_depth = render_multi_mesh_depth(
                [(human_verts, human_faces), (obj_verts, obj_faces)],
                focal, h, w,
            )

            valid_gt = (
                (combined_mask > 0)
                & np.isfinite(gt_depth)
                & (gt_depth > 1e-6)
            )
            valid_rd = (rendered_depth > 1e-6) & np.isfinite(rendered_depth)
            valid = valid_gt & valid_rd

            err = np.zeros_like(gt_depth)
            err[valid] = np.abs(gt_depth[valid] - rendered_depth[valid])

            if np.any(valid):
                _all_errors.append(err[valid].copy())
                if args.print_depth_errors:
                    print(
                        f"  frame {frame_idx:05d}  "
                        f"error=[{float(np.min(err[valid])):.4f}, "
                        f"{float(np.max(err[valid])):.4f}]"
                    )

            error_arr = err
            valid_mask = valid

        frame_cache.append({
            "frame_rgb": frame_rgb,
            "h": h, "w": w,
            "p2": p2,
            "p_side": p_side,
            "error": error_arr,
            "valid_mask": valid_mask,
        })

    if not frame_cache:
        raise RuntimeError("No frames rendered. Check frame index alignment.")

    # Global error range (only for error mode)
    global_error_max: float = 0.0
    if need_error:
        if _all_errors:
            all_err = np.concatenate(_all_errors)
            global_error_max = float(np.percentile(all_err, args.error_percentile))
        global_error_max = max(global_error_max, 1e-4)
        pctl = args.error_percentile
        print(f"Global depth error range ({pctl}th pctl): [0, {global_error_max:.4f}] m")

        def _error_stats_line(name: str, chunks: list[np.ndarray]) -> str:
            if chunks:
                arr = np.concatenate(chunks)
                return (
                    f"  {name}: mean={np.mean(arr):.4f}, std={np.std(arr):.4f}, "
                    f"min={np.min(arr):.4f}, max={np.max(arr):.4f}, "
                    f"median={np.median(arr):.4f} m  ({len(arr)} pixels)"
                )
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
    mode = args.output_mode

    for fd in tqdm(frame_cache, desc="pass 2: compose"):
        frame_rgb = fd["frame_rgb"]
        h, w = fd["h"], fd["w"]
        p2 = fd["p2"]

        panels = []

        if mode in ("rgb-overlay", "rgb-overlay-error"):
            p1 = frame_rgb
            if panel_h > 0:
                p1 = resize_to_height(p1, panel_h)
            panels.append(p1)

        if panel_h > 0:
            p2 = resize_to_height(p2, panel_h)
        panels.append(p2)

        if mode == "rgb-overlay-error":
            if fd["error"] is not None and fd["valid_mask"] is not None:
                valid = fd["valid_mask"]
                err = fd["error"]
                valid = valid & (err <= global_error_max)
                normed = np.clip(err / global_error_max, 0, 1)
                normed_u8 = (normed * 255).astype(np.uint8)
                p3 = cv2.applyColorMap(normed_u8, cv2.COLORMAP_JET)
                p3 = cv2.cvtColor(p3, cv2.COLOR_BGR2RGB)
                p3[~valid] = 0
            else:
                p3 = np.zeros((h, w, 3), dtype=np.uint8)
            if panel_h > 0:
                p3 = resize_to_height(p3, panel_h)
            panels.append(p3)

        # Side view panel (optional)
        if fd["p_side"] is not None:
            p_sv = fd["p_side"]
            if panel_h > 0:
                p_sv = resize_to_height(p_sv, panel_h)
            panels.append(p_sv)

        # Ensure all panels have the same height and width
        target_h = panels[0].shape[0]
        target_w = panels[0].shape[1]

        def _ensure_size(img):
            if img.shape[0] != target_h or img.shape[1] != target_w:
                return np.array(
                    Image.fromarray(img).resize((target_w, target_h), Image.BILINEAR)
                )
            return img

        panels = [panels[0]] + [_ensure_size(p) for p in panels[1:]]
        row = np.concatenate(panels, axis=1)
        combined_frames.append(row)

    print(f"Rendered {len(combined_frames)} frames")

    export_video(combined_frames, output_path, fps=args.fps)
    export_gif(combined_frames, output_path.with_suffix(".gif"), fps=args.fps, num_rows=1)

    if need_error:
        bar_height = combined_frames[0].shape[0] if combined_frames else 512
        _save_colorbar(0.0, global_error_max, output_path, height=bar_height)


if __name__ == "__main__":
    main()
