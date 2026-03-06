#!/usr/bin/env python3
import argparse
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import smplx
import torch
import trimesh
from tqdm import tqdm

_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _DIR)
from renderer import Renderer


_FRAME_RE = re.compile(r"(frame_)?(\d+)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Render final preview with body + object meshes in 4 columns: "
            "original frame, overlay render, side-view render (blank background), "
            "top-view render (blank background)."
        )
    )
    parser.add_argument("--smpl-params-file", required=True, help="Aligned SMPL params .npz from align_smpl_to_depths.py")
    parser.add_argument("--smpl-model-path", required=True, help="SMPL model root path used by smplx.create")
    parser.add_argument("--object-mesh", required=True, help="Path to single object mesh file (e.g. object.ply/.obj)")
    parser.add_argument("--object-poses-dir", required=True, help="Directory containing per-frame 4x4 pose .txt files (e.g. 000000.txt)")
    parser.add_argument("--depth-dir", required=True, help="Directory with frame_*.npz containing intrinsics")
    parser.add_argument("--frames-dir", required=True, help="Directory with RGB frames")
    parser.add_argument("--output-dir", required=True, help="Output directory")

    parser.add_argument("--smpl-model-type", type=str, default="smplx", choices=["smpl", "smplx"])
    parser.add_argument("--gender", type=str, default="neutral", choices=["neutral", "male", "female"])
    parser.add_argument("--model-ext", type=str, default="npz", choices=["npz", "pkl"])
    parser.add_argument("--num-betas", type=int, default=10)
    parser.add_argument("--use-pca", action="store_true")
    parser.add_argument("--flat-hand-mean", action="store_true")

    parser.add_argument("--max-frames", type=int, default=0, help="0 means all frames")
    parser.add_argument("--preview-fps", type=int, default=30)
    parser.add_argument("--disable-human-mesh-yz-flip", action="store_true", help="Disable Y/Z flip from SMPL mesh coords to depth coords")
    parser.add_argument("--object-yz-flip", action="store_true", help="Apply Y/Z flip to object mesh vertices before rendering")
    parser.add_argument(
        "--reverse-object-faces",
        action="store_true",
        help="Reverse object triangle winding order to flip face orientation.",
    )
    parser.add_argument(
        "--object-coord-mode",
        type=str,
        default="auto",
        choices=["auto", "none", "flip"],
        help="Object coordinate conversion mode. auto chooses better of none/flip per frame.",
    )
    parser.add_argument("--mesh-base-color", type=str, default="0.65098039,0.74117647,0.85882353", help="Mesh base color as r,g,b in [0,1]")
    parser.add_argument("--bg-color", type=str, default="1,1,1", help="Background color as r,g,b in [0,1]")

    parser.add_argument(
        "--sam-3d-body-dir",
        default=os.path.expanduser("~/work/sam/sam-3d-body"),
        help="Path to local sam-3d-body repository.",
    )
    parser.add_argument("--device", type=str, default=("cuda" if torch.cuda.is_available() else "cpu"))
    return parser.parse_args()


def _parse_frame_idx_from_name(name: str) -> int | None:
    m = _FRAME_RE.search(name)
    if m is None:
        return None
    return int(m.group(2))


def _parse_color_01(text: str) -> tuple[float, float, float]:
    tokens = [x.strip() for x in str(text).split(",")]
    if len(tokens) != 3:
        raise ValueError(f"Invalid color '{text}'. Expected format: r,g,b")
    vals = tuple(float(x) for x in tokens)
    for v in vals:
        if v < 0.0 or v > 1.0:
            raise ValueError(f"Color values must be in [0,1], got {vals}")
    return vals


def _find_frame_image(frames_dir: Path, frame_idx: int) -> Path | None:
    candidates = [
        frames_dir / f"{frame_idx:05d}.jpg",
        frames_dir / f"{frame_idx:05d}.png",
        frames_dir / f"frame_{frame_idx:05d}.jpg",
        frames_dir / f"frame_{frame_idx:05d}.png",
        frames_dir / f"{frame_idx:06d}.jpg",
        frames_dir / f"{frame_idx:06d}.png",
        frames_dir / f"frame_{frame_idx:06d}.jpg",
        frames_dir / f"frame_{frame_idx:06d}.png",
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def _load_depth_intrinsics(path: Path) -> np.ndarray:
    data = np.load(path, allow_pickle=False)
    if "intrinsics_denormalized" in data:
        intrinsics = np.asarray(data["intrinsics_denormalized"], dtype=np.float64)
    elif "intrinsics" in data:
        intrinsics = np.asarray(data["intrinsics"], dtype=np.float64)
    else:
        raise KeyError(f"Missing intrinsics in {path}")
    if intrinsics.shape != (3, 3):
        raise ValueError(f"intrinsics must be (3,3), got {intrinsics.shape} in {path}")
    return intrinsics


def _load_smpl_params(npz_path: Path) -> tuple[dict[str, np.ndarray], np.ndarray]:
    with np.load(npz_path, allow_pickle=True) as data:
        loaded: dict[str, np.ndarray] = {k: data[k] for k in data.files}

    num_frames: int | None = None
    for key, arr in loaded.items():
        if key in ("frame_names", "frame_indices"):
            continue
        arr_np = np.asarray(arr)
        if arr_np.ndim >= 1:
            num_frames = int(arr_np.shape[0])
            break
    if num_frames is None:
        raise ValueError(f"Cannot infer number of frames from {npz_path}")

    if "frame_indices" in loaded:
        frame_indices = np.asarray(loaded["frame_indices"], dtype=np.int32).reshape(-1)
        if frame_indices.shape[0] != num_frames:
            raise ValueError("frame_indices length does not match parameter frame count")
    elif "frame_names" in loaded:
        names = loaded["frame_names"]
        frame_indices_list: list[int] = []
        for n in names.tolist():
            idx = _parse_frame_idx_from_name(str(n))
            frame_indices_list.append(len(frame_indices_list) if idx is None else idx)
        frame_indices = np.asarray(frame_indices_list, dtype=np.int32)
    else:
        frame_indices = np.arange(num_frames, dtype=np.int32)

    params: dict[str, np.ndarray] = {}
    for key, arr in loaded.items():
        if key in ("frame_names", "frame_indices"):
            continue
        arr_np = np.asarray(arr)
        if arr_np.dtype.kind in ("f", "i", "u"):
            params[key] = arr_np.astype(np.float32)
        else:
            params[key] = arr_np
    return params, frame_indices


def _to_torch_frame_param(arr: np.ndarray, frame_idx: int, device: str) -> torch.Tensor:
    idx = min(frame_idx, arr.shape[0] - 1)
    return torch.as_tensor(arr[idx : idx + 1], device=device, dtype=torch.float32)


def _build_smpl_kwargs(
    params: dict[str, np.ndarray],
    frame_idx: int,
    smpl_model_type: str,
    smpl_model: Any,
    device: str,
) -> dict[str, torch.Tensor]:
    kwargs: dict[str, torch.Tensor] = {}

    required_common = ["betas", "body_pose", "global_orient", "transl"]
    for key in required_common:
        if key not in params:
            raise KeyError(f"Missing required SMPL parameter '{key}' in input npz")
        kwargs[key] = _to_torch_frame_param(params[key], frame_idx, device)

    if smpl_model_type == "smplx":
        batch_size = 1
        hand_pose_dim = 6 if bool(getattr(smpl_model, "use_pca", False)) else 45
        expr_dim = int(getattr(smpl_model, "num_expression_coeffs", 10))

        kwargs["left_hand_pose"] = (
            _to_torch_frame_param(params["left_hand_pose"], frame_idx, device)
            if "left_hand_pose" in params
            else torch.zeros((batch_size, hand_pose_dim), device=device, dtype=torch.float32)
        )
        kwargs["right_hand_pose"] = (
            _to_torch_frame_param(params["right_hand_pose"], frame_idx, device)
            if "right_hand_pose" in params
            else torch.zeros((batch_size, hand_pose_dim), device=device, dtype=torch.float32)
        )
        kwargs["jaw_pose"] = (
            _to_torch_frame_param(params["jaw_pose"], frame_idx, device)
            if "jaw_pose" in params
            else torch.zeros((batch_size, 1, 3), device=device, dtype=torch.float32)
        )
        kwargs["leye_pose"] = (
            _to_torch_frame_param(params["leye_pose"], frame_idx, device)
            if "leye_pose" in params
            else torch.zeros((batch_size, 1, 3), device=device, dtype=torch.float32)
        )
        kwargs["reye_pose"] = (
            _to_torch_frame_param(params["reye_pose"], frame_idx, device)
            if "reye_pose" in params
            else torch.zeros((batch_size, 1, 3), device=device, dtype=torch.float32)
        )
        kwargs["expression"] = (
            _to_torch_frame_param(params["expression"], frame_idx, device)
            if "expression" in params
            else torch.zeros((batch_size, expr_dim), device=device, dtype=torch.float32)
        )

    return kwargs


def _convert_mesh_to_depth_coords(points: np.ndarray, disable_flip: bool) -> np.ndarray:
    if disable_flip:
        return points
    converted = points.copy()
    converted[..., 1] *= -1.0
    converted[..., 2] *= -1.0
    return converted


def _maybe_flip_yz(points: np.ndarray, do_flip: bool) -> np.ndarray:
    if not do_flip:
        return points
    out = points.copy()
    out[:, 1] *= -1.0
    out[:, 2] *= -1.0
    return out


def _list_frame_poses(poses_dir: Path) -> dict[int, Path]:
    out: dict[int, Path] = {}
    for p in sorted(poses_dir.glob("*.txt")):
        idx = _parse_frame_idx_from_name(p.stem)
        if idx is None:
            continue
        if idx not in out:
            out[idx] = p
    return out


def _load_pose_matrix(path: Path) -> np.ndarray:
    mat = np.loadtxt(str(path), dtype=np.float64)
    if mat.shape != (4, 4):
        raise ValueError(f"Expected 4x4 pose matrix, got {mat.shape} in {path}")
    return mat


def _apply_pose_to_vertices(vertices: np.ndarray, pose: np.ndarray) -> np.ndarray:
    R = pose[:3, :3]
    t = pose[:3, 3]
    return (vertices @ R.T) + t


def _list_depth_paths(depth_dir: Path) -> dict[int, Path]:
    out: dict[int, Path] = {}
    for p in sorted(depth_dir.glob("frame_*.npz")):
        idx = _parse_frame_idx_from_name(p.name)
        if idx is None:
            continue
        if idx not in out:
            out[idx] = p
    return out


def _projection_score(vertices: np.ndarray, intrinsics: np.ndarray, h: int, w: int) -> int:
    if vertices.size == 0:
        return 0
    z = vertices[:, 2]
    valid = np.isfinite(z) & (z > 1e-6)
    if not np.any(valid):
        return 0
    z_safe = np.where(valid, z, 1.0)
    u = intrinsics[0, 0] * (vertices[:, 0] / z_safe) + intrinsics[0, 2]
    v = intrinsics[1, 1] * (vertices[:, 1] / z_safe) + intrinsics[1, 2]
    in_img = valid & (u >= 0.0) & (u < float(w)) & (v >= 0.0) & (v < float(h))
    return int(np.count_nonzero(in_img))


def _object_vertices_for_render(
    object_vertices: np.ndarray,
    intrinsics: np.ndarray,
    shape_hw: tuple[int, int],
    coord_mode: str,
) -> np.ndarray:
    mode = str(coord_mode)
    if mode == "none":
        return object_vertices
    if mode == "flip":
        return _maybe_flip_yz(object_vertices, True)

    h, w = int(shape_hw[0]), int(shape_hw[1])
    verts_none = object_vertices
    verts_flip = _maybe_flip_yz(object_vertices, True)
    score_none = _projection_score(verts_none, intrinsics, h, w)
    score_flip = _projection_score(verts_flip, intrinsics, h, w)
    return verts_flip if score_flip > score_none else verts_none


def _best_grid_shape(n_items: int, tile_w: int, tile_h: int) -> tuple[int, int]:
    best_rows, best_cols = n_items, 1
    best_score = float("inf")
    for cols in range(1, n_items + 1):
        rows = int(np.ceil(n_items / cols))
        grid_w = cols * tile_w
        grid_h = rows * tile_h
        score = abs(np.log((grid_w + 1e-6) / (grid_h + 1e-6)))
        if score < best_score:
            best_score = score
            best_rows, best_cols = rows, cols
    return best_rows, best_cols


def _compose_labeled_grid(images: list[np.ndarray], captions: list[str]) -> np.ndarray:
    if len(images) == 0:
        raise ValueError("images must be non-empty")
    if len(images) != len(captions):
        raise ValueError("images and captions length mismatch")

    tile_h, tile_w = images[0].shape[:2]
    for img in images:
        if img.shape[:2] != (tile_h, tile_w):
            raise ValueError("All images must share same height/width")

    n = len(images)
    cell_pad = 12
    caption_h = 36
    rows, cols = _best_grid_shape(n, tile_w, tile_h + caption_h)

    cell_w = tile_w + 2 * cell_pad
    cell_h = caption_h + tile_h + 2 * cell_pad
    canvas = np.ones((rows * cell_h, cols * cell_w, 3), dtype=np.uint8) * 255

    for i, (img, caption) in enumerate(zip(images, captions)):
        r = i // cols
        c = i % cols
        x0 = c * cell_w
        y0 = r * cell_h

        text = str(caption)
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        tx = x0 + max((cell_w - tw) // 2, 0)
        ty = y0 + cell_pad + max((caption_h + th) // 2, th)
        cv2.putText(
            canvas,
            text,
            (tx, ty),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (20, 20, 20),
            2,
            lineType=cv2.LINE_AA,
        )

        iy0 = y0 + caption_h + cell_pad
        ix0 = x0 + cell_pad
        canvas[iy0 : iy0 + tile_h, ix0 : ix0 + tile_w] = img

    return canvas


def _export_preview_video(preview_dir: Path, output_mp4: Path, fps: int) -> None:
    cmd = [
        "ffmpeg",
        "-y",
        "-framerate",
        str(fps),
        "-i",
        str(preview_dir / "frame_%06d.png"),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(output_mp4),
    ]
    subprocess.run(cmd, check=True)


def main() -> None:
    args = parse_args()

    smpl_params_path = Path(args.smpl_params_file).expanduser().resolve()
    smpl_model_path = Path(args.smpl_model_path).expanduser().resolve()
    object_mesh_path = Path(args.object_mesh).expanduser().resolve()
    object_poses_dir = Path(args.object_poses_dir).expanduser().resolve()
    depth_dir = Path(args.depth_dir).expanduser().resolve()
    frames_dir = Path(args.frames_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()

    if not smpl_params_path.exists():
        raise FileNotFoundError(f"--smpl-params-file does not exist: {smpl_params_path}")
    if not smpl_model_path.exists():
        raise FileNotFoundError(f"--smpl-model-path does not exist: {smpl_model_path}")
    if not object_mesh_path.exists():
        raise FileNotFoundError(f"--object-mesh does not exist: {object_mesh_path}")
    if not object_poses_dir.exists():
        raise FileNotFoundError(f"--object-poses-dir does not exist: {object_poses_dir}")
    if not depth_dir.exists():
        raise FileNotFoundError(f"--depth-dir does not exist: {depth_dir}")
    if not frames_dir.exists():
        raise FileNotFoundError(f"--frames-dir does not exist: {frames_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    preview_dir = output_dir / "preview_frames"
    preview_dir.mkdir(parents=True, exist_ok=True)
    for stale in preview_dir.glob("frame_*.png"):
        stale.unlink()

    mesh_base_color = _parse_color_01(args.mesh_base_color)
    bg_color = _parse_color_01(args.bg_color)

    smpl_params, frame_indices = _load_smpl_params(smpl_params_path)
    object_pose_map = _list_frame_poses(object_poses_dir)
    depth_map = _list_depth_paths(depth_dir)

    # Load the single object mesh once
    base_object_mesh = trimesh.load(str(object_mesh_path), force="mesh", process=False)
    if not isinstance(base_object_mesh, trimesh.Trimesh):
        raise ValueError(f"Failed to load object mesh as Trimesh from {object_mesh_path}")
    base_object_vertices = np.asarray(base_object_mesh.vertices, dtype=np.float64)
    base_object_faces = np.asarray(base_object_mesh.faces, dtype=np.int32)
    if base_object_faces.ndim != 2 or base_object_faces.shape[1] != 3:
        raise ValueError(f"Object mesh faces must be (N,3), got {base_object_faces.shape}")

    if not object_pose_map:
        raise FileNotFoundError(f"No pose .txt files found in {object_poses_dir}")
    if not depth_map:
        raise FileNotFoundError(f"No frame_*.npz found in {depth_dir}")

    smpl_model = smplx.create(
        model_path=str(smpl_model_path),
        model_type=args.smpl_model_type,
        gender=args.gender,
        ext=args.model_ext,
        num_betas=int(args.num_betas),
        use_pca=bool(args.use_pca),
        flat_hand_mean=bool(args.flat_hand_mean),
    ).to(args.device)
    human_faces = np.asarray(smpl_model.faces, dtype=np.int32)

    all_seq_ids = list(range(len(frame_indices)))
    if args.max_frames > 0:
        all_seq_ids = all_seq_ids[: int(args.max_frames)]

    object_coord_mode = "flip" if bool(args.object_yz_flip) else str(args.object_coord_mode)

    rendered = 0
    skipped_missing = 0
    skipped_bad = 0
    fixed_side_camera_pose: np.ndarray | None = None
    fixed_top_camera_pose: np.ndarray | None = None

    for seq_i in tqdm(all_seq_ids, desc="render final preview"):
        frame_idx = int(frame_indices[seq_i])

        frame_path = _find_frame_image(frames_dir, frame_idx)
        pose_path = object_pose_map.get(frame_idx)
        depth_path = depth_map.get(frame_idx)
        if frame_path is None or pose_path is None or depth_path is None:
            skipped_missing += 1
            continue

        frame_bgr = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
        if frame_bgr is None:
            skipped_bad += 1
            continue

        intrinsics = _load_depth_intrinsics(depth_path)

        smpl_kwargs = _build_smpl_kwargs(
            params=smpl_params,
            frame_idx=seq_i,
            smpl_model_type=args.smpl_model_type,
            smpl_model=smpl_model,
            device=args.device,
        )
        with torch.no_grad():
            human_vertices = smpl_model(**smpl_kwargs).vertices[0].detach().cpu().numpy().astype(np.float64)
        human_vertices = _convert_mesh_to_depth_coords(
            human_vertices,
            disable_flip=bool(args.disable_human_mesh_yz_flip),
        )

        pose_matrix = _load_pose_matrix(pose_path)
        object_vertices = _apply_pose_to_vertices(base_object_vertices, pose_matrix)
        object_vertices = _object_vertices_for_render(
            object_vertices=object_vertices,
            intrinsics=intrinsics,
            shape_hw=frame_bgr.shape[:2],
            coord_mode=object_coord_mode,
        )
        object_faces = base_object_faces.copy()
        if bool(args.reverse_object_faces):
            object_faces = object_faces[:, [0, 2, 1]]

        v_h = human_vertices.astype(np.float32)
        v_o = object_vertices.astype(np.float32)
        f_h = human_faces.astype(np.int32)
        f_o = object_faces.astype(np.int32) + v_h.shape[0]
        vertices = np.concatenate([v_h, v_o], axis=0)
        faces = np.concatenate([f_h, f_o], axis=0)

        focal = float(0.5 * (intrinsics[0, 0] + intrinsics[1, 1]))
        renderer = Renderer(focal_length=focal, faces=faces)

        overlay = renderer(
            vertices,
            np.zeros(3, dtype=np.float32),
            frame_bgr.copy(),
            mesh_base_color=mesh_base_color,
            scene_bg_color=bg_color,
        )

        blank_bg = np.ones_like(frame_bgr, dtype=np.uint8) * 255
        if fixed_side_camera_pose is None:
            fixed_side_camera_pose = renderer.estimate_view_camera_pose(
                vertices=vertices,
                cam_t=np.zeros(3, dtype=np.float32),
                image_shape=frame_bgr.shape,
                side_view=True,
                rot_angle=90.0,
            )
        side = renderer(
            vertices,
            np.zeros(3, dtype=np.float32),
            blank_bg,
            mesh_base_color=mesh_base_color,
            scene_bg_color=bg_color,
            side_view=True,
            view_camera_pose=fixed_side_camera_pose,
        )

        if fixed_top_camera_pose is None:
            fixed_top_camera_pose = renderer.estimate_view_camera_pose(
                vertices=vertices,
                cam_t=np.zeros(3, dtype=np.float32),
                image_shape=frame_bgr.shape,
                top_view=True,
                rot_angle=90.0,
            )
        top = renderer(
            vertices,
            np.zeros(3, dtype=np.float32),
            blank_bg,
            mesh_base_color=mesh_base_color,
            scene_bg_color=bg_color,
            top_view=True,
            view_camera_pose=fixed_top_camera_pose,
        )

        overlay_u8 = np.clip(overlay * 255.0, 0, 255).astype(np.uint8)
        side_u8 = np.clip(side * 255.0, 0, 255).astype(np.uint8)
        top_u8 = np.clip(top * 255.0, 0, 255).astype(np.uint8)
        combined = _compose_labeled_grid(
            images=[frame_bgr, overlay_u8, side_u8, top_u8],
            captions=["input", "overlay", "side view", "top view"],
        )

        cv2.imwrite(str(preview_dir / f"frame_{rendered:06d}.png"), combined)
        rendered += 1

    if rendered == 0:
        raise RuntimeError(
            "No preview frames rendered. "
            "Please check frame/index alignment among --smpl-params-file, --object-mesh, --object-poses-dir, --depth-dir, and --frames-dir."
        )

    preview_mp4 = output_dir / "human_object_overlay.mp4"
    _export_preview_video(preview_dir, preview_mp4, args.preview_fps)

    print(f"Saved preview frames: {preview_dir}")
    print(f"Saved preview video: {preview_mp4}")
    print(f"Rendered={rendered}, missing={skipped_missing}, bad={skipped_bad}")


if __name__ == "__main__":
    main()
