"""Align SMPL meshes to monocular depth point clouds and temporally smooth all parameters.

Pipeline position:
    get_video_depths -> get_video_masks -> mhr_to_smpl -> **align_smpl_to_depths** -> render

Inputs:
    - SMPL params npz from mhr_to_smpl.py  (betas, body_pose, global_orient, transl, …)
    - Per-frame depth npz from get_video_depths.py  (depth, intrinsics_denormalized)
    - Per-frame human masks from get_video_masks.py  (binary PNGs)
    - RGB frames directory

Outputs (written to --output-dir):
    - smpl_params_aligned.npz
    - preview_frames/ + smpl_overlay.mp4  (optional)
"""

from __future__ import annotations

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


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

_FRAME_RE = re.compile(r"(frame_)?(\d+)")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Align SMPL to depth and smooth params.")

    # -- I/O --
    ap.add_argument("--smpl-params-file", required=True, help="Input SMPL .npz from mhr_to_smpl.py")
    ap.add_argument("--smpl-model-path", required=True, help="SMPL model root used by smplx.create")
    ap.add_argument("--depth-dir", required=True, help="Dir of frame_XXXXXX.npz from get_video_depths.py")
    ap.add_argument("--human-mask-dir", required=True, help="Dir of human mask PNGs from get_video_masks.py")
    ap.add_argument("--frames-dir", required=True, help="RGB frames directory")
    ap.add_argument("--output-dir", required=True, help="Output directory")

    # -- SMPL model config --
    ap.add_argument("--smpl-model-type", default="smplx", choices=["smpl", "smplx"])
    ap.add_argument("--gender", default="neutral", choices=["neutral", "male", "female"])
    ap.add_argument("--model-ext", default="npz", choices=["npz", "pkl"])
    ap.add_argument("--num-betas", type=int, default=10)
    ap.add_argument("--use-pca", action="store_true")
    ap.add_argument("--flat-hand-mean", action="store_true")

    # -- Alignment optimisation --
    ap.add_argument("--align-iters", type=int, default=200, help="Gradient steps per frame for translation alignment")
    ap.add_argument("--align-lr", type=float, default=0.005, help="Learning rate for translation optimisation")
    ap.add_argument("--temporal-init", action="store_true", help="Use previous-frame translation as init for next")

    # -- Temporal smoothing --
    ap.add_argument("--temporal-smooth-weight", type=float, default=0.0,
                    help="Temporal smoothing loss weight during optimisation (>0 enables)")
    ap.add_argument("--smooth-global-orient", action="store_true")
    ap.add_argument("--global-orient-smooth-alpha", type=float, default=0.8)
    ap.add_argument("--smooth-pose", action="store_true")
    ap.add_argument("--pose-smooth-alpha", type=float, default=0.8)
    ap.add_argument("--smooth-transl", action="store_true")
    ap.add_argument("--transl-smooth-alpha", type=float, default=0.5)

    # -- Preview --
    ap.add_argument("--render-preview", action="store_true", default=True)
    ap.add_argument("--no-render-preview", dest="render_preview", action="store_false")
    ap.add_argument("--preview-fps", type=int, default=30)
    ap.add_argument("--preview-renderer", default="sam3d", choices=["sam3d", "wireframe"])
    ap.add_argument("--sam-3d-body-dir", default=os.path.expanduser("~/work/sam/sam-3d-body"))

    ap.add_argument("--using-gvhmr", action="store_true",
                    help="Input SMPL params come from GVHMR; rotate 180° around Y to align coordinates")

    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return ap.parse_args()


# ---------------------------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------------------------

def _denormalize_intrinsics(norm_K: np.ndarray, height: int, width: int) -> np.ndarray:
    k = np.asarray(norm_K, dtype=np.float64).reshape(3, 3)
    fx = float(k[0, 0]) * float(width)
    fy = float(k[1, 1]) * float(height)
    cx = float(k[0, 2]) * float(width)
    cy = float(k[1, 2]) * float(height)
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)


def _load_depth_and_intrinsics(path: Path) -> tuple[np.ndarray, np.ndarray]:
    data = np.load(str(path))
    depth = np.asarray(data["depth"], dtype=np.float32)
    if "intrinsics_denormalized" in data:
        K = np.asarray(data["intrinsics_denormalized"], dtype=np.float64).reshape(3, 3)
    elif "intrinsics" in data:
        K = _denormalize_intrinsics(data["intrinsics"], depth.shape[0], depth.shape[1])
    else:
        raise KeyError(f"No intrinsics found in {path}")
    return depth, K


def _depth_mask_to_points(depth: np.ndarray, mask: np.ndarray, K: np.ndarray) -> np.ndarray:
    d = depth.astype(np.float32)
    valid = (mask > 0) & np.isfinite(d) & (d > 1e-6)
    vs, us = np.where(valid)
    if len(vs) == 0:
        return np.zeros((0, 3), dtype=np.float32)
    z = d[vs, us]
    x = (us.astype(np.float32) - float(K[0, 2])) * z / float(K[0, 0])
    y = (vs.astype(np.float32) - float(K[1, 2])) * z / float(K[1, 1])
    # Convert from OpenCV coords (y-down, z-forward) to OpenGL-like (y-up, z-backward)
    # This matches the convention used throughout the pipeline.
    pts = np.stack([x, -y, -z], axis=-1).astype(np.float32)
    return pts


def _parse_frame_idx(name: str) -> int | None:
    m = _FRAME_RE.search(name)
    return int(m.group(2)) if m else None


def _scan_depth_dir(depth_dir: Path) -> dict[int, Path]:
    out: dict[int, Path] = {}
    for p in sorted(depth_dir.glob("frame_*.npz")):
        idx = _parse_frame_idx(p.stem)
        if idx is not None:
            out[idx] = p
    return out


def _scan_mask_dir(mask_dir: Path) -> dict[int, Path]:
    out: dict[int, Path] = {}
    for p in sorted(mask_dir.iterdir()):
        if not p.is_file() or p.suffix.lower() not in (".png", ".jpg", ".jpeg"):
            continue
        idx = _parse_frame_idx(p.stem)
        if idx is not None:
            out.setdefault(idx, p)
    return out


def _load_smpl_params(npz_path: Path) -> tuple[dict[str, np.ndarray], np.ndarray]:
    with np.load(npz_path, allow_pickle=True) as data:
        loaded = {k: data[k] for k in data.files}

    num_frames: int | None = None
    for key, arr in loaded.items():
        if key in ("frame_names", "frame_indices"):
            continue
        arr_np = np.asarray(arr)
        if arr_np.ndim >= 1 and arr_np.dtype.kind in ("f", "i", "u"):
            num_frames = int(arr_np.shape[0])
            break
    if num_frames is None:
        raise ValueError(f"Cannot infer frame count from {npz_path}")

    if "frame_indices" in loaded:
        frame_indices = np.asarray(loaded["frame_indices"], dtype=np.int32).reshape(-1)
    elif "frame_names" in loaded:
        fns = loaded["frame_names"]
        idxs = []
        for i, n in enumerate(fns.tolist()):
            idx = _parse_frame_idx(str(n))
            idxs.append(i if idx is None else idx)
        frame_indices = np.asarray(idxs, dtype=np.int32)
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


# ---------------------------------------------------------------------------
# SMPL forward pass helpers
# ---------------------------------------------------------------------------

def _rotate_smpl_params_y180(params: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Rotate SMPL params 180° around the Y axis to convert from GVHMR coordinates."""
    # R_y180: 180-degree rotation around Y axis
    R_y180 = np.array([[-1.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0],
                        [0.0, 0.0, -1.0]], dtype=np.float64)

    out = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in params.items()}

    # Rotate global_orient: R_new = R_y180 @ R_old  (axis-angle via Rodrigues)
    if "global_orient" in out:
        go = np.asarray(out["global_orient"], dtype=np.float64)
        T = go.shape[0]
        orig_shape = go.shape
        go_flat = go.reshape(T, -1, 3)
        nj = go_flat.shape[1]
        new_go = np.zeros_like(go_flat)
        for t in range(T):
            for j in range(nj):
                R_old, _ = cv2.Rodrigues(go_flat[t, j].reshape(3, 1))
                R_new = R_y180 @ R_old
                rv, _ = cv2.Rodrigues(R_new)
                new_go[t, j] = rv.reshape(3)
        out["global_orient"] = new_go.reshape(orig_shape).astype(np.float32)

    # Rotate translation: t_new = R_y180 @ t_old
    if "transl" in out:
        tr = np.asarray(out["transl"], dtype=np.float64)
        out["transl"] = (tr @ R_y180.T).astype(np.float32)

    return out


def _to_torch_frame(arr: np.ndarray, idx: int, device: str) -> torch.Tensor:
    i = min(idx, arr.shape[0] - 1)
    return torch.as_tensor(arr[i: i + 1], device=device, dtype=torch.float32)


def _build_smpl_kwargs(
    params: dict[str, np.ndarray],
    seq_idx: int,
    model_type: str,
    model: Any,
    device: str,
) -> dict[str, torch.Tensor]:
    kw: dict[str, torch.Tensor] = {}
    for key in ("betas", "body_pose", "global_orient", "transl"):
        kw[key] = _to_torch_frame(params[key], seq_idx, device)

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
                kw[key] = _to_torch_frame(params[key], seq_idx, device)
            else:
                s = shape_override if shape_override else (1, dim)
                kw[key] = torch.zeros(s, device=device, dtype=torch.float32)
    return kw


def _smpl_vertices(model, params, seq_idx, model_type, device) -> torch.Tensor:
    kw = _build_smpl_kwargs(params, seq_idx, model_type, model, device)
    return model(**kw).vertices[0]  # (V, 3)


# ---------------------------------------------------------------------------
# Per-frame preview callback (used during Step 1)
# ---------------------------------------------------------------------------

class _PreviewCallback:
    """Renders an overlay preview after each frame is aligned in Step 1."""

    def __init__(
        self,
        args: argparse.Namespace,
        smpl_model,
        depth_map: dict[int, Path],
        frames_dir: Path,
        output_dir: Path,
    ):
        self.args = args
        self.smpl_model = smpl_model
        self.depth_map = depth_map
        self.frames_dir = frames_dir

        self.preview_dir = output_dir / "step1_preview_frames"
        self.preview_dir.mkdir(parents=True, exist_ok=True)
        for stale in self.preview_dir.glob("frame_*.png"):
            stale.unlink()

        self.faces = np.asarray(smpl_model.faces, dtype=np.int32)
        self.edges = _build_edges(self.faces)

        sam_3d_body_dir = os.path.expanduser(args.sam_3d_body_dir)
        if sam_3d_body_dir not in sys.path:
            sys.path.insert(0, sam_3d_body_dir)

    def __call__(
        self,
        seq_i: int,
        frame_idx: int,
        verts: torch.Tensor,
    ) -> None:
        """Save a preview frame for this alignment result.

        Args:
            seq_i: sequence index (0-based)
            frame_idx: original frame index (for file lookup)
            verts: SMPL vertices in model space (V, 3), already on device
        """
        frame_path = _find_frame_image(self.frames_dir, frame_idx)
        if frame_path is None:
            return

        frame_bgr = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
        if frame_bgr is None:
            return

        h, w = frame_bgr.shape[:2]
        depth_path = self.depth_map.get(frame_idx)
        if depth_path is not None:
            _, K = _load_depth_and_intrinsics(depth_path)
            focal = float(K[1, 1])
        else:
            focal = float(max(h, w))
            K = np.array(
                [[focal, 0.0, w * 0.5], [0.0, focal, h * 0.5], [0.0, 0.0, 1.0]],
                dtype=np.float64,
            )

        verts_np = verts.detach().cpu().numpy().astype(np.float64)
        # Convert from SMPL coords (y-up, z-backward) to render coords (y-down, z-forward).
        verts_render = verts_np.copy()
        verts_render[:, 1] *= -1.0
        verts_render[:, 2] *= -1.0

        overlay = _render_frame_preview(
            frame_bgr, verts_render, self.faces, self.edges, K, focal,
            self.args.preview_renderer,
        )
        out_img = np.concatenate([frame_bgr, overlay], axis=1)
        cv2.imwrite(str(self.preview_dir / f"frame_{seq_i:06d}.png"), out_img)


# ---------------------------------------------------------------------------
# Translation alignment via depth point cloud
# ---------------------------------------------------------------------------

def _align_translation_to_depth(
    smpl_model,
    params: dict[str, np.ndarray],
    frame_indices: np.ndarray,
    depth_map: dict[int, Path],
    mask_map: dict[int, Path],
    model_type: str,
    device: str,
    iters: int = 200,
    lr: float = 0.005,
    temporal_init: bool = False,
    temporal_smooth_weight: float = 0.0,
    preview_callback: "None | _PreviewCallback" = None,
) -> np.ndarray:
    """Optimise per-frame SMPL translation to align with masked depth point cloud.

    Returns updated transl array of shape (T, 3).
    """
    num_frames = len(frame_indices)
    new_transl = params["transl"].copy()

    prev_transl: torch.Tensor | None = None

    for seq_i in tqdm(range(num_frames), desc="align transl to depth"):
        frame_idx = int(frame_indices[seq_i])

        if frame_idx not in depth_map or frame_idx not in mask_map:
            if prev_transl is not None:
                new_transl[seq_i] = prev_transl.detach().cpu().numpy()
            continue

        depth, K = _load_depth_and_intrinsics(depth_map[frame_idx])

        mask_img = cv2.imread(str(mask_map[frame_idx]), cv2.IMREAD_UNCHANGED)
        if mask_img is None:
            if prev_transl is not None:
                new_transl[seq_i] = prev_transl.detach().cpu().numpy()
            continue
        if mask_img.ndim == 3:
            mask_img = mask_img[..., 0]
        mask_bin = (mask_img > 0).astype(np.uint8)

        target_pts = _depth_mask_to_points(depth, mask_bin, K)
        if target_pts.shape[0] < 10:
            if prev_transl is not None:
                new_transl[seq_i] = prev_transl.detach().cpu().numpy()
            continue

        target_pts_t = torch.from_numpy(target_pts).to(device)

        # Build frozen SMPL kwargs but with optimisable translation.
        init_transl = new_transl[seq_i].copy()
        if temporal_init and prev_transl is not None:
            init_transl = prev_transl.detach().cpu().numpy()

        delta = torch.zeros(3, device=device, requires_grad=True)
        base_transl = torch.as_tensor(init_transl, device=device, dtype=torch.float32)

        # Cache the body vertices *without* translation so we only need to add delta each iter.
        with torch.no_grad():
            kw = _build_smpl_kwargs(params, seq_i, model_type, smpl_model, device)
            kw["transl"] = torch.zeros_like(kw["transl"])
            body_verts_no_transl = smpl_model(**kw).vertices[0]  # (V, 3)

        optimizer = torch.optim.Adam([delta], lr=lr)

        for _ in range(iters):
            verts = body_verts_no_transl + base_transl + delta  # (V, 3)

            # Chamfer-like loss: for each SMPL vertex find closest depth point.
            dists_s2d = torch.cdist(verts.unsqueeze(0), target_pts_t.unsqueeze(0)).squeeze(0)  # (V, P)
            loss_s2d = dists_s2d.min(dim=1).values.mean()

            # For each depth point find closest SMPL vertex.
            loss_d2s = dists_s2d.min(dim=0).values.mean()

            loss = loss_s2d + loss_d2s

            # Temporal smoothness on translation during optimisation.
            if temporal_smooth_weight > 0 and prev_transl is not None:
                loss_smooth = torch.sum((base_transl + delta - prev_transl) ** 2)
                loss = loss + temporal_smooth_weight * loss_smooth

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        optimised_transl = (base_transl + delta).detach()
        new_transl[seq_i] = optimised_transl.cpu().numpy()
        prev_transl = optimised_transl.clone()

        # Render per-frame preview for Step 1 if callback is provided.
        if preview_callback is not None:
            with torch.no_grad():
                final_verts = body_verts_no_transl + optimised_transl  # (V, 3)
            preview_callback(seq_i, frame_idx, final_verts)

    return new_transl


# ---------------------------------------------------------------------------
# Temporal smoothing (post-hoc EMA)
# ---------------------------------------------------------------------------

def _ema_linear(arr: np.ndarray, alpha: float) -> np.ndarray:
    out = arr.astype(np.float64).copy()
    for i in range(1, out.shape[0]):
        out[i] = alpha * out[i - 1] + (1.0 - alpha) * out[i]
    return out.astype(arr.dtype)


def _smooth_rotvec_ema(rotvecs: np.ndarray, alpha: float) -> np.ndarray:
    """SO(3) EMA smoothing for axis-angle vectors, shape (T, 3)."""
    t = rotvecs.shape[0]
    out = np.zeros((t, 3), dtype=np.float64)
    out[0] = rotvecs[0]
    r_prev, _ = cv2.Rodrigues(out[0].reshape(3, 1))
    for i in range(1, t):
        r_curr, _ = cv2.Rodrigues(rotvecs[i].astype(np.float64).reshape(3, 1))
        r_delta = r_prev.T @ r_curr
        delta_vec, _ = cv2.Rodrigues(r_delta)
        scaled = (1.0 - alpha) * delta_vec.reshape(3)
        r_step, _ = cv2.Rodrigues(scaled.reshape(3, 1))
        r_prev = r_prev @ r_step
        out_vec, _ = cv2.Rodrigues(r_prev)
        out[i] = out_vec.reshape(3)
    return out.astype(rotvecs.dtype)


def _smooth_pose_array(arr: np.ndarray, alpha: float) -> np.ndarray:
    if arr.ndim < 2 or arr.shape[0] <= 1:
        return arr
    t = arr.shape[0]
    orig_shape = arr.shape
    flat = arr.reshape(t, -1)

    if flat.shape[1] % 3 != 0:
        return _ema_linear(flat, alpha).reshape(orig_shape)

    nj = flat.shape[1] // 3
    rot = flat.reshape(t, nj, 3)
    out = np.zeros_like(rot, dtype=rot.dtype)
    for j in range(nj):
        out[:, j, :] = _smooth_rotvec_ema(rot[:, j, :], alpha)
    return out.reshape(orig_shape)


def _apply_temporal_smoothing(
    params: dict[str, np.ndarray],
    smooth_global_orient: bool,
    global_orient_alpha: float,
    smooth_pose: bool,
    pose_alpha: float,
    smooth_transl: bool,
    transl_alpha: float,
) -> dict[str, np.ndarray]:
    out = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in params.items()}

    if smooth_global_orient and "global_orient" in out:
        arr = np.asarray(out["global_orient"], dtype=np.float32)
        if arr.ndim >= 2 and arr.shape[0] > 1:
            out["global_orient"] = _smooth_pose_array(arr, global_orient_alpha)

    pose_keys = ["body_pose", "left_hand_pose", "right_hand_pose"]
    if smooth_pose:
        for key in pose_keys:
            if key not in out:
                continue
            arr = np.asarray(out[key], dtype=np.float32)
            if arr.ndim >= 2 and arr.shape[0] > 1:
                out[key] = _smooth_pose_array(arr, pose_alpha)

    if smooth_transl and "transl" in out:
        arr = np.asarray(out["transl"], dtype=np.float32)
        if arr.ndim >= 2 and arr.shape[0] > 1:
            out["transl"] = _ema_linear(arr, transl_alpha)

    return out


# ---------------------------------------------------------------------------
# Preview rendering
# ---------------------------------------------------------------------------

def _find_frame_image(frames_dir: Path, frame_idx: int) -> Path | None:
    for fmt in (
        "{:05d}.jpg", "{:05d}.png",
        "frame_{:05d}.jpg", "frame_{:05d}.png",
        "{:06d}.jpg", "{:06d}.png",
        "frame_{:06d}.jpg", "frame_{:06d}.png",
    ):
        p = frames_dir / fmt.format(frame_idx)
        if p.exists():
            return p
    return None


def _build_edges(faces: np.ndarray, edge_sample: int = 10000) -> np.ndarray:
    edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    edges = np.sort(edges, axis=1)
    edges = np.unique(edges, axis=0)
    if edges.shape[0] <= edge_sample:
        return edges
    idx = np.linspace(0, edges.shape[0] - 1, edge_sample).astype(np.int32)
    return edges[idx]


def _project_points(points: np.ndarray, K: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    z = points[:, 2]
    valid = np.isfinite(z) & (np.abs(z) > 1e-6)
    z_safe = np.where(valid, z, 1.0)
    u = K[0, 0] * (points[:, 0] / z_safe) + K[0, 2]
    v = K[1, 1] * (points[:, 1] / z_safe) + K[1, 2]
    return np.stack([u, v], axis=1), valid


def _draw_wireframe_overlay(frame_bgr, vertices, edges, K):
    overlay = frame_bgr.copy()
    uv, valid = _project_points(vertices, K)
    uv_int = np.round(uv).astype(np.int32)
    h, w = overlay.shape[:2]
    for i0, i1 in edges:
        if not (valid[i0] and valid[i1]):
            continue
        p0, p1 = uv_int[i0], uv_int[i1]
        if abs(p0[0]) > 2 * w and abs(p1[0]) > 2 * w:
            continue
        cv2.line(overlay, tuple(p0), tuple(p1), (0, 255, 0), 1, lineType=cv2.LINE_AA)
    return overlay


def _render_sam3d_overlay(frame_bgr, vertices, faces, focal_length):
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


def _render_frame_preview(frame_bgr, vertices, faces, edges, K, focal, mode):
    if mode == "wireframe":
        return _draw_wireframe_overlay(frame_bgr, vertices, edges, K)
    try:
        return _render_sam3d_overlay(frame_bgr, vertices, faces, focal)
    except Exception:
        return _draw_wireframe_overlay(frame_bgr, vertices, edges, K)


def _render_preview(
    args: argparse.Namespace,
    smpl_model,
    params: dict[str, np.ndarray],
    frame_indices: np.ndarray,
    depth_map: dict[int, Path],
) -> None:
    sam_3d_body_dir = os.path.expanduser(args.sam_3d_body_dir)
    if sam_3d_body_dir not in sys.path:
        sys.path.insert(0, sam_3d_body_dir)

    frames_dir = Path(args.frames_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    preview_dir = output_dir / "preview_frames"
    preview_dir.mkdir(parents=True, exist_ok=True)
    for stale in preview_dir.glob("frame_*.png"):
        stale.unlink()

    faces = np.asarray(smpl_model.faces, dtype=np.int32)
    edges = _build_edges(faces)

    rendered = 0
    for seq_i in tqdm(range(len(frame_indices)), desc="render preview"):
        frame_idx = int(frame_indices[seq_i])
        frame_path = _find_frame_image(frames_dir, frame_idx)
        if frame_path is None:
            continue

        frame_bgr = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
        if frame_bgr is None:
            continue

        h, w = frame_bgr.shape[:2]

        depth_path = depth_map.get(frame_idx)
        if depth_path is not None:
            _, K = _load_depth_and_intrinsics(depth_path)
            focal = float(K[1, 1])
        else:
            focal = float(max(h, w))
            K = np.array([[focal, 0.0, w * 0.5], [0.0, focal, h * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)

        with torch.no_grad():
            verts = _smpl_vertices(smpl_model, params, seq_i, args.smpl_model_type, args.device)
            verts_np = verts.cpu().numpy().astype(np.float64)

        # Convert from SMPL coords (y-up, z-backward) to depth/render coords (y-down, z-forward).
        verts_render = verts_np.copy()
        verts_render[:, 1] *= -1.0
        verts_render[:, 2] *= -1.0

        overlay = _render_frame_preview(
            frame_bgr, verts_render, faces, edges, K, focal, args.preview_renderer,
        )
        out_img = np.concatenate([frame_bgr, overlay], axis=1)
        cv2.imwrite(str(preview_dir / f"frame_{seq_i:06d}.png"), out_img)
        rendered += 1

    if rendered > 0:
        mp4 = output_dir / "smpl_overlay.mp4"
        cmd = [
            "ffmpeg", "-y", "-framerate", str(args.preview_fps),
            "-i", str(preview_dir / "frame_%06d.png"),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(mp4),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        print(f"Preview video: {mp4}")
    else:
        print("No preview frames rendered.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    smpl_params_path = Path(args.smpl_params_file).expanduser().resolve()
    smpl_model_path = Path(args.smpl_model_path).expanduser().resolve()
    depth_dir = Path(args.depth_dir).expanduser().resolve()
    mask_dir = Path(args.human_mask_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    device = args.device

    # Load SMPL params.
    params, frame_indices = _load_smpl_params(smpl_params_path)
    print(f"Loaded {len(frame_indices)} frames from {smpl_params_path}")

    # Apply GVHMR coordinate conversion if requested.
    if args.using_gvhmr:
        print("Applying GVHMR coordinate conversion (180° Y-axis rotation)...")
        params = _rotate_smpl_params_y180(params)

    # Scan depth and mask directories.
    depth_map = _scan_depth_dir(depth_dir)
    mask_map = _scan_mask_dir(mask_dir)
    print(f"Found {len(depth_map)} depth frames, {len(mask_map)} mask frames")

    # Create SMPL model.
    smpl_model = smplx.create(
        model_path=str(smpl_model_path),
        model_type=args.smpl_model_type,
        gender=args.gender,
        ext=args.model_ext,
        num_betas=int(args.num_betas),
        use_pca=bool(args.use_pca),
        flat_hand_mean=bool(args.flat_hand_mean),
    ).to(device)

    # ---- Step 1: Align translation to depth point clouds ----
    print("Step 1: Aligning SMPL translation to depth point clouds...")
    step1_callback: _PreviewCallback | None = None
    if args.render_preview:
        step1_callback = _PreviewCallback(
            args=args,
            smpl_model=smpl_model,
            depth_map=depth_map,
            frames_dir=Path(args.frames_dir).expanduser().resolve(),
            output_dir=output_dir,
        )
    new_transl = _align_translation_to_depth(
        smpl_model=smpl_model,
        params=params,
        frame_indices=frame_indices,
        depth_map=depth_map,
        mask_map=mask_map,
        model_type=args.smpl_model_type,
        device=device,
        iters=args.align_iters,
        lr=args.align_lr,
        temporal_init=args.temporal_init,
        temporal_smooth_weight=args.temporal_smooth_weight,
        preview_callback=step1_callback,
    )
    params["transl"] = new_transl

    # Stitch Step 1 preview into a video.
    if step1_callback is not None:
        s1_dir = step1_callback.preview_dir
        s1_frames = sorted(s1_dir.glob("frame_*.png"))
        if s1_frames:
            mp4 = output_dir / "step1_overlay.mp4"
            cmd = [
                "ffmpeg", "-y", "-framerate", str(args.preview_fps),
                "-i", str(s1_dir / "frame_%06d.png"),
                "-c:v", "libx264", "-pix_fmt", "yuv420p", str(mp4),
            ]
            subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            print(f"Step 1 preview video: {mp4}")

    # ---- Step 2: Temporal smoothing ----
    needs_smoothing = args.smooth_global_orient or args.smooth_pose or args.smooth_transl
    if needs_smoothing:
        print("Step 2: Applying temporal smoothing...")
        params = _apply_temporal_smoothing(
            params,
            smooth_global_orient=args.smooth_global_orient,
            global_orient_alpha=args.global_orient_smooth_alpha,
            smooth_pose=args.smooth_pose,
            pose_alpha=args.pose_smooth_alpha,
            smooth_transl=args.smooth_transl,
            transl_alpha=args.transl_smooth_alpha,
        )
    else:
        print("Step 2: Skipped (no smoothing flags set).")

    # ---- Save ----
    out_npz = output_dir / "smpl_params_aligned.npz"
    save_dict = dict(params)
    save_dict["frame_indices"] = frame_indices
    np.savez_compressed(str(out_npz), **save_dict)
    print(f"Saved aligned params: {out_npz}")

    # ---- Preview ----
    if args.render_preview:
        print("Rendering preview...")
        _render_preview(args, smpl_model, params, frame_indices, depth_map)


if __name__ == "__main__":
    main()
