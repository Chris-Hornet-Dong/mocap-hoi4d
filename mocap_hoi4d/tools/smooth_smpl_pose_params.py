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
from tqdm import tqdm


DEFAULT_POSE_KEYS = (
    "global_orient",
    "body_pose",
    "left_hand_pose",
    "right_hand_pose",
    "jaw_pose",
    "leye_pose",
    "reye_pose",
)
_FRAME_RE = re.compile(r"frame_(\d+)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Smooth SMPL/SMPL-X pose parameters in an input npz and save a new npz."
    )
    parser.add_argument("--input-params", required=True, help="Input SMPL/SMPL-X .npz file")
    parser.add_argument("--output-params", required=True, help="Output smoothed .npz file")
    parser.add_argument(
        "--pose-keys",
        type=str,
        default=",".join(DEFAULT_POSE_KEYS),
        help="Comma-separated pose keys to smooth. Missing keys are skipped.",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.8,
        help="EMA factor in [0,1], larger means smoother and more lag.",
    )
    parser.add_argument(
        "--treat-pca-hand-as-linear",
        action="store_true",
        help="If hand pose dim <= 6, smooth linearly instead of SO(3) rotvec smoothing.",
    )
    parser.add_argument(
        "--copy-if-short",
        type=int,
        default=2,
        help="If frame count <= this value, copy input without smoothing for that key.",
    )

    parser.add_argument("--render-preview", action="store_true", help="Render preview of smoothed params.")
    parser.add_argument("--frames-dir", default="", help="RGB frames directory for preview rendering.")
    parser.add_argument("--preview-dir", default="", help="Output dir for preview frame pngs.")
    parser.add_argument("--preview-fps", type=int, default=30)
    parser.add_argument("--max-preview-frames", type=int, default=0, help="0 means all frames")
    parser.add_argument("--focal-length", type=float, default=0.0, help="Override focal length in pixels, <=0 uses max(H,W).")
    parser.add_argument(
        "--preview-renderer",
        type=str,
        default="sam3d",
        choices=["auto", "sam3d", "wireframe"],
        help="Preview renderer: sam3d / wireframe / auto(sam3d fallback).",
    )
    parser.add_argument(
        "--sam-3d-body-dir",
        default=os.path.expanduser("~/work/sam/sam-3d-body"),
        help="Path to local sam-3d-body repository.",
    )

    parser.add_argument("--smpl-model-path", default="", help="SMPL model root path for preview rendering.")
    parser.add_argument("--smpl-model-type", type=str, default="smplx", choices=["smpl", "smplx"])
    parser.add_argument("--gender", type=str, default="neutral", choices=["neutral", "male", "female"])
    parser.add_argument("--model-ext", type=str, default="npz", choices=["npz", "pkl"])
    parser.add_argument("--num-betas", type=int, default=10)
    parser.add_argument("--use-pca", action="store_true", help="Enable PCA hand pose for SMPL-X")
    parser.add_argument("--flat-hand-mean", action="store_true")
    parser.add_argument("--device", type=str, default=("cuda" if torch.cuda.is_available() else "cpu"))
    return parser.parse_args()


def _ema_linear(arr: np.ndarray, alpha: float) -> np.ndarray:
    out = arr.astype(np.float64).copy()
    for i in range(1, out.shape[0]):
        out[i] = alpha * out[i - 1] + (1.0 - alpha) * out[i]
    return out


def _smooth_rotvec_sequence_ema(rotvecs: np.ndarray, alpha: float) -> np.ndarray:
    """SO(3) EMA smoothing for sequence of axis-angle vectors, shape (T, 3)."""
    t = int(rotvecs.shape[0])
    out = np.zeros((t, 3), dtype=np.float64)
    out[0] = rotvecs[0]

    r_prev, _ = cv2.Rodrigues(out[0].reshape(3, 1))
    for i in range(1, t):
        r_curr, _ = cv2.Rodrigues(rotvecs[i].reshape(3, 1))
        r_delta = r_prev.T @ r_curr
        delta_vec, _ = cv2.Rodrigues(r_delta)
        scaled_delta = (1.0 - alpha) * delta_vec.reshape(3)
        r_step, _ = cv2.Rodrigues(scaled_delta.reshape(3, 1))
        r_prev = r_prev @ r_step
        out_vec, _ = cv2.Rodrigues(r_prev)
        out[i] = out_vec.reshape(3)

    return out


def _smooth_pose_array(arr: np.ndarray, alpha: float, linear_mode: bool) -> np.ndarray:
    if arr.ndim < 2:
        return arr

    t = int(arr.shape[0])
    if t <= 1:
        return arr

    orig_shape = arr.shape
    flat = arr.reshape(t, -1).astype(np.float64)

    if linear_mode:
        smoothed = _ema_linear(flat, alpha)
        return smoothed.reshape(orig_shape).astype(arr.dtype)

    if flat.shape[1] % 3 != 0:
        smoothed = _ema_linear(flat, alpha)
        return smoothed.reshape(orig_shape).astype(arr.dtype)

    nj = flat.shape[1] // 3
    rot = flat.reshape(t, nj, 3)
    out = np.zeros_like(rot, dtype=np.float64)
    for j in range(nj):
        out[:, j, :] = _smooth_rotvec_sequence_ema(rot[:, j, :], alpha)

    return out.reshape(orig_shape).astype(arr.dtype)


def _load_npz(path: Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=True) as data:
        return {k: data[k] for k in data.files}


def _is_numeric_pose_array(arr: np.ndarray) -> bool:
    return arr.dtype.kind in ("f", "i", "u") and arr.ndim >= 2


def _parse_frame_idx_from_name(name: str) -> int | None:
    m = _FRAME_RE.search(name)
    if m is None:
        return None
    return int(m.group(1))


def _infer_frame_indices(params: dict[str, Any]) -> np.ndarray:
    if "frame_indices" in params:
        return np.asarray(params["frame_indices"], dtype=np.int32).reshape(-1)
    if "frame_names" in params:
        frame_indices_list: list[int] = []
        for i, n in enumerate(np.asarray(params["frame_names"]).tolist()):
            idx = _parse_frame_idx_from_name(str(n))
            frame_indices_list.append(i if idx is None else idx)
        return np.asarray(frame_indices_list, dtype=np.int32)

    num_frames = None
    for key, arr in params.items():
        arr_np = np.asarray(arr)
        if arr_np.ndim >= 1 and arr_np.dtype.kind in ("f", "i", "u"):
            num_frames = int(arr_np.shape[0])
            break
    if num_frames is None:
        raise ValueError("Cannot infer frame count from params npz")
    return np.arange(num_frames, dtype=np.int32)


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


def _project_points(points: np.ndarray, intrinsics: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = points[:, 0]
    y = points[:, 1]
    z = points[:, 2]

    valid = np.isfinite(z) & (np.abs(z) > 1e-6)
    z_safe = np.where(valid, z, 1.0)

    fx, fy = intrinsics[0, 0], intrinsics[1, 1]
    cx, cy = intrinsics[0, 2], intrinsics[1, 2]

    u = fx * (x / z_safe) + cx
    v = fy * (y / z_safe) + cy
    uv = np.stack([u, v], axis=1)
    return uv, valid


def _build_edges(faces: np.ndarray, edge_sample: int = 10000) -> np.ndarray:
    edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    edges = np.sort(edges, axis=1)
    edges = np.unique(edges, axis=0)
    if edges.shape[0] <= edge_sample:
        return edges
    idx = np.linspace(0, edges.shape[0] - 1, edge_sample).astype(np.int32)
    return edges[idx]


def _draw_mesh_overlay(
    frame_bgr: np.ndarray,
    vertices: np.ndarray,
    edges: np.ndarray,
    intrinsics: np.ndarray,
) -> np.ndarray:
    overlay = frame_bgr.copy()
    uv, valid = _project_points(vertices, intrinsics)
    uv_int = np.round(uv).astype(np.int32)
    h, w = overlay.shape[:2]

    for i0, i1 in edges:
        if not (valid[i0] and valid[i1]):
            continue
        p0 = uv_int[i0]
        p1 = uv_int[i1]
        if (
            (p0[0] < -w or p0[0] > 2 * w or p0[1] < -h or p0[1] > 2 * h)
            and (p1[0] < -w or p1[0] > 2 * w or p1[1] < -h or p1[1] > 2 * h)
        ):
            continue
        cv2.line(overlay, tuple(p0), tuple(p1), (0, 255, 0), 1, lineType=cv2.LINE_AA)

    return overlay


def _render_sam3d_overlay(
    frame_bgr: np.ndarray,
    vertices: np.ndarray,
    faces: np.ndarray,
    focal_length: float,
) -> np.ndarray:
    from sam_3d_body.visualization.renderer import Renderer

    light_blue = (0.65098039, 0.74117647, 0.85882353)
    renderer = Renderer(focal_length=float(focal_length), faces=faces.astype(np.int32))
    rendered = renderer(
        vertices.astype(np.float32),
        np.zeros(3, dtype=np.float32),
        frame_bgr.copy(),
        mesh_base_color=light_blue,
        scene_bg_color=(1, 1, 1),
    )
    return np.clip(rendered * 255.0, 0, 255).astype(np.uint8)


def _render_preview(
    frame_bgr: np.ndarray,
    vertices: np.ndarray,
    faces: np.ndarray,
    edges: np.ndarray,
    intrinsics: np.ndarray,
    focal_length: float,
    render_mode: str,
) -> np.ndarray:
    if render_mode == "wireframe":
        overlay_only = _draw_mesh_overlay(frame_bgr, vertices, edges, intrinsics)
    else:
        try:
            overlay_only = _render_sam3d_overlay(
                frame_bgr=frame_bgr,
                vertices=vertices,
                faces=faces,
                focal_length=focal_length,
            )
        except Exception:
            if render_mode == "sam3d":
                raise
            overlay_only = _draw_mesh_overlay(frame_bgr, vertices, edges, intrinsics)

    return np.concatenate([frame_bgr, overlay_only], axis=1)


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


def _render_smoothed_preview(args: argparse.Namespace, params: dict[str, Any]) -> None:
    if not args.frames_dir:
        raise ValueError("--frames-dir is required when --render-preview is enabled")
    if not args.smpl_model_path:
        raise ValueError("--smpl-model-path is required when --render-preview is enabled")

    sam_3d_body_dir = os.path.expanduser(args.sam_3d_body_dir)
    if sam_3d_body_dir not in sys.path:
        sys.path.insert(0, sam_3d_body_dir)

    frames_dir = Path(args.frames_dir).expanduser().resolve()
    if not frames_dir.exists():
        raise FileNotFoundError(f"--frames-dir does not exist: {frames_dir}")

    preview_dir = (
        Path(args.preview_dir).expanduser().resolve()
        if args.preview_dir
        else Path(args.output_params).expanduser().resolve().parent / "preview_frames_smoothed"
    )
    preview_dir.mkdir(parents=True, exist_ok=True)
    for stale in preview_dir.glob("frame_*.png"):
        stale.unlink()

    smpl_model = smplx.create(
        model_path=str(Path(args.smpl_model_path).expanduser().resolve()),
        model_type=args.smpl_model_type,
        gender=args.gender,
        ext=args.model_ext,
        num_betas=int(args.num_betas),
        use_pca=bool(args.use_pca),
        flat_hand_mean=bool(args.flat_hand_mean),
    ).to(args.device)

    frame_indices = _infer_frame_indices(params)
    num_frames = len(frame_indices)
    use_count = num_frames if args.max_preview_frames <= 0 else min(num_frames, int(args.max_preview_frames))

    smpl_params = {k: np.asarray(v) for k, v in params.items() if isinstance(v, np.ndarray)}
    faces = np.asarray(smpl_model.faces, dtype=np.int32)
    edges = _build_edges(faces, edge_sample=10000)

    rendered_count = 0
    for seq_idx in tqdm(range(use_count), desc="render smoothed preview"):
        frame_idx = int(frame_indices[seq_idx])
        frame_path = _find_frame_image(frames_dir, frame_idx)
        if frame_path is None:
            continue

        frame_bgr = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
        if frame_bgr is None:
            continue

        h, w = frame_bgr.shape[:2]
        focal = float(args.focal_length) if args.focal_length > 0 else float(max(h, w))
        intrinsics = np.array([[focal, 0.0, w * 0.5], [0.0, focal, h * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)

        smpl_kwargs = _build_smpl_kwargs(
            params=smpl_params,
            frame_idx=seq_idx,
            smpl_model_type=args.smpl_model_type,
            smpl_model=smpl_model,
            device=args.device,
        )
        with torch.no_grad():
            verts = smpl_model(**smpl_kwargs).vertices[0].detach().cpu().numpy().astype(np.float64)

        preview = _render_preview(
            frame_bgr=frame_bgr,
            vertices=verts,
            faces=faces,
            edges=edges,
            intrinsics=intrinsics,
            focal_length=focal,
            render_mode=args.preview_renderer,
        )
        cv2.imwrite(str(preview_dir / f"frame_{seq_idx:06d}.png"), preview)
        rendered_count += 1

    if rendered_count == 0:
        print("No preview frames rendered. Check frame names/index mapping and --frames-dir.")
        return

    preview_mp4 = preview_dir.parent / "smpl_overlay_smoothed.mp4"
    _export_preview_video(preview_dir, preview_mp4, args.preview_fps)
    print(f"Saved preview frames: {preview_dir}")
    print(f"Saved preview video: {preview_mp4}")


def main() -> None:
    args = parse_args()
    alpha = float(np.clip(args.alpha, 0.0, 1.0))

    input_path = Path(args.input_params).expanduser().resolve()
    output_path = Path(args.output_params).expanduser().resolve()

    if not input_path.exists():
        raise FileNotFoundError(f"Input file does not exist: {input_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    data = _load_npz(input_path)
    pose_keys = [k.strip() for k in str(args.pose_keys).split(",") if k.strip()]

    smoothed: dict[str, Any] = {}
    for key, value in data.items():
        smoothed[key] = value.copy() if isinstance(value, np.ndarray) else value

    applied_keys: list[str] = []
    skipped_keys: list[str] = []

    for key in pose_keys:
        if key not in smoothed:
            skipped_keys.append(f"{key}(missing)")
            continue

        arr = np.asarray(smoothed[key])
        if not _is_numeric_pose_array(arr):
            skipped_keys.append(f"{key}(non-numeric)")
            continue

        if int(arr.shape[0]) <= int(args.copy_if_short):
            skipped_keys.append(f"{key}(too-short)")
            continue

        linear_mode = False
        if args.treat_pca_hand_as_linear and key in ("left_hand_pose", "right_hand_pose"):
            flat_dim = int(arr.reshape(arr.shape[0], -1).shape[1])
            if flat_dim <= 6:
                linear_mode = True

        smoothed[key] = _smooth_pose_array(arr, alpha=alpha, linear_mode=linear_mode)
        applied_keys.append(key)

    np.savez_compressed(output_path, **smoothed)

    print(f"Saved smoothed params: {output_path}")
    print(f"Smoothed keys: {applied_keys if applied_keys else '[]'}")
    if skipped_keys:
        print(f"Skipped keys: {skipped_keys}")

    if args.render_preview:
        _render_smoothed_preview(args, smoothed)


if __name__ == "__main__":
    main()
