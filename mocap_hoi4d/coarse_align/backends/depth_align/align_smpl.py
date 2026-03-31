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
from tqdm import tqdm, trange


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
    ap.add_argument("--smooth-transl-init", action="store_true", help="Use previous-frame translation as init for next")
    ap.add_argument("--optimize-all-params", action="store_true",
                    help="Optimise all SMPL params (global_orient, body_pose, transl) in stage 1, not only translation")
    ap.add_argument("--pose-lr-factor", type=float, default=0.1,
                    help="LR multiplier for pose params relative to --align-lr (used with --optimize-all-params)")
    ap.add_argument("--pose-reg-weight", type=float, default=0.01,
                    help="L2 regularisation weight to penalise deviation from initial pose params")
    ap.add_argument("--reproj-weight", type=float, default=0.0,
                    help="Weight for 2D reprojection silhouette loss (>0 enables)")
    ap.add_argument("--reproj-sigma", type=float, default=3.0,
                    help="Gaussian splat radius (in pixels) for differentiable 2D projection")
    ap.add_argument("--joint2d-weight", type=float, default=0.0,
                    help="Weight for 2D joint position loss (>0 enables). "
                         "GT is the 2D projection of initial SMPL joints.")

    # -- Temporal smoothing --
    ap.add_argument("--smooth-transl-weight", type=float, default=0.0,
                    help="Temporal smoothing loss weight for translation during optimisation (>0 enables)")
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
        target_pts: np.ndarray | None = None,
    ) -> None:
        """Save a preview frame for this alignment result.

        Args:
            seq_i: sequence index (0-based)
            frame_idx: original frame index (for file lookup)
            verts: SMPL vertices in model space (V, 3), already on device
            target_pts: depth point cloud in model space (P, 3), used as reference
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

        # Draw reference depth points projected to 2D on the overlay.
        refer_points = frame_bgr.copy()
        if target_pts is not None and target_pts.shape[0] > 0:
            ref_cam = target_pts.copy().astype(np.float64)
            ref_cam[:, 1] *= -1.0
            ref_cam[:, 2] *= -1.0
            uv, valid = _project_points(ref_cam, K)
            uv_valid = np.round(uv[valid]).astype(np.int32)
            # Subsample for clarity.
            max_draw = 3000
            if uv_valid.shape[0] > max_draw:
                idx = np.linspace(0, uv_valid.shape[0] - 1, max_draw).astype(np.int32)
                uv_valid = uv_valid[idx]
            for u, v in uv_valid:
                if 0 <= u < w and 0 <= v < h:
                    cv2.circle(refer_points, (u, v), 1, (0, 0, 255), -1, lineType=cv2.LINE_AA)

        side_view = _render_side_view(
            verts_render, self.faces, self.edges, h, w,
            mode=self.args.preview_renderer,
        )

        out_img = np.concatenate([frame_bgr, overlay, refer_points, side_view], axis=1)
        cv2.imwrite(str(self.preview_dir / f"frame_{seq_i:06d}.png"), out_img)


# ---------------------------------------------------------------------------
# Differentiable 2D reprojection silhouette loss
# ---------------------------------------------------------------------------

def _project_verts_torch(
    verts: torch.Tensor, K: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project 3D vertices (in camera/render coords: y-down, z-forward) to 2D.

    Args:
        verts: (V, 3) vertices in camera coords.
        K: (3, 3) intrinsics tensor.

    Returns:
        uv: (V, 2) pixel coordinates.
        valid: (V,) bool mask where z > 0.
    """
    z = verts[:, 2]
    valid = z > 1e-4
    z_safe = torch.where(valid, z, torch.ones_like(z))
    u = K[0, 0] * (verts[:, 0] / z_safe) + K[0, 2]
    v = K[1, 1] * (verts[:, 1] / z_safe) + K[1, 2]
    return torch.stack([u, v], dim=-1), valid


def _soft_silhouette(
    uv: torch.Tensor,
    valid: torch.Tensor,
    height: int,
    width: int,
    sigma: float = 3.0,
) -> torch.Tensor:
    """Render a differentiable soft silhouette mask by Gaussian-splatting vertices.

    Args:
        uv: (V, 2) projected pixel coords.
        valid: (V,) bool mask.
        height, width: image dimensions.
        sigma: Gaussian standard deviation in pixels.

    Returns:
        mask: (H, W) soft occupancy in [0, 1].
    """
    uv_valid = uv[valid]  # (N, 2)
    if uv_valid.shape[0] == 0:
        return torch.zeros(height, width, device=uv.device, dtype=uv.dtype)

    # Build pixel grid (we downsample by 4x for speed).
    ds = 4
    h_ds, w_ds = height // ds, width // ds
    sigma_ds = sigma / ds
    ys = torch.arange(h_ds, device=uv.device, dtype=uv.dtype) * ds + ds * 0.5
    xs = torch.arange(w_ds, device=uv.device, dtype=uv.dtype) * ds + ds * 0.5

    # Subsample vertices if too many (keep it tractable).
    max_pts = 1000
    if uv_valid.shape[0] > max_pts:
        idx = torch.randperm(uv_valid.shape[0], device=uv.device)[:max_pts]
        uv_valid = uv_valid[idx]

    # (N, 1) vs (W,) -> (N, W)
    dx = uv_valid[:, 0:1] - xs.unsqueeze(0)  # (N, W)
    dy = uv_valid[:, 1:2] - ys.unsqueeze(0)  # (N, H)

    gx = torch.exp(-0.5 * (dx / sigma_ds) ** 2)  # (N, W)
    gy = torch.exp(-0.5 * (dy / sigma_ds) ** 2)  # (N, H)

    # Outer product per point, then max-pool across points.
    # splat: (N, H, W)
    splat = gy.unsqueeze(2) * gx.unsqueeze(1)  # (N, H, W)
    soft_mask_ds, _ = splat.max(dim=0)  # (H_ds, W_ds)

    # Upsample back to original resolution.
    soft_mask = torch.nn.functional.interpolate(
        soft_mask_ds.unsqueeze(0).unsqueeze(0),
        size=(height, width),
        mode="bilinear",
        align_corners=False,
    ).squeeze(0).squeeze(0)

    return soft_mask.clamp(0.0, 1.0)


def _reprojection_silhouette_loss(
    verts: torch.Tensor,
    K_np: np.ndarray,
    mask_bin: np.ndarray,
    device: str,
    sigma: float = 3.0,
) -> torch.Tensor:
    """Compute BCE loss between projected SMPL silhouette and GT human mask.

    Args:
        verts: (V, 3) SMPL vertices in model coords (y-up, z-backward).
        K_np: (3, 3) camera intrinsics (numpy).
        mask_bin: (H, W) binary mask (uint8, 0/1 or 0/255).
        device: torch device string.
        sigma: Gaussian splat sigma.

    Returns:
        Scalar BCE loss.
    """
    h, w = mask_bin.shape[:2]
    K_t = torch.as_tensor(K_np, device=device, dtype=torch.float32)

    # Convert from model coords (y-up, z-backward) to camera coords (y-down, z-forward).
    verts_cam = verts.clone()
    verts_cam[:, 1] = -verts_cam[:, 1]
    verts_cam[:, 2] = -verts_cam[:, 2]

    uv, valid = _project_verts_torch(verts_cam, K_t)
    pred_mask = _soft_silhouette(uv, valid, h, w, sigma=sigma)

    gt_mask = torch.as_tensor(
        (mask_bin > 0).astype(np.float32), device=device, dtype=torch.float32
    )

    # Binary cross-entropy between predicted and GT silhouettes.
    pred_clamped = pred_mask.clamp(1e-5, 1.0 - 1e-5)
    loss = torch.nn.functional.binary_cross_entropy(pred_clamped, gt_mask)
    return loss


# ---------------------------------------------------------------------------
# 2D joint position loss
# ---------------------------------------------------------------------------

def _joint2d_projection_loss(
    joints: torch.Tensor,
    gt_uv: torch.Tensor,
    K_t: torch.Tensor,
) -> torch.Tensor:
    """L2 loss between projected current joints and GT 2D joint positions.

    Args:
        joints: (J, 3) current joints in model coords (y-up, z-backward).
        gt_uv: (J, 2) ground-truth 2D pixel positions.
        K_t: (3, 3) intrinsics tensor.

    Returns:
        Scalar mean L2 loss in pixel space.
    """
    # Convert from model coords to camera coords (y-down, z-forward).
    joints_cam = joints.clone()
    joints_cam[:, 1] = -joints_cam[:, 1]
    joints_cam[:, 2] = -joints_cam[:, 2]

    uv, valid = _project_verts_torch(joints_cam, K_t)
    # Only supervise joints that project in front of the camera.
    if valid.sum() == 0:
        return torch.tensor(0.0, device=joints.device, dtype=joints.dtype)
    diff = uv[valid] - gt_uv[valid]
    return (diff ** 2).sum(dim=-1).mean()


def _save_obj(path: Path, verts: np.ndarray, faces: np.ndarray) -> None:
    """Write a simple OBJ file (vertices + triangular faces)."""
    with open(path, "w") as f:
        for v in verts:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for face in faces:
            f.write(f"f {face[0]+1} {face[1]+1} {face[2]+1}\n")


# ---------------------------------------------------------------------------
# Stage 1 alignment via depth point cloud
# ---------------------------------------------------------------------------

def _align_to_depth(
    smpl_model,
    params: dict[str, np.ndarray],
    frame_indices: np.ndarray,
    depth_map: dict[int, Path],
    mask_map: dict[int, Path],
    model_type: str,
    device: str,
    iters: int = 200,
    lr: float = 0.005,
    smooth_transl_init: bool = False,
    smooth_transl_weight: float = 0.0,
    reproj_weight: float = 0.0,
    reproj_sigma: float = 3.0,
    optimize_all_params: bool = False,
    pose_lr_factor: float = 0.1,
    pose_reg_weight: float = 0.01,
    joint2d_weight: float = 0.0,
    preview_callback: "None | _PreviewCallback" = None,
    mesh_output_dir: "Path | None" = None,
) -> dict[str, np.ndarray]:
    """Optimise per-frame SMPL params to align with masked depth point cloud.

    When *optimize_all_params* is False (default), only translation is optimised
    (fast, translation-only delta).  When True, global_orient, body_pose and
    translation are all optimised with the SMPL forward pass run each iteration.

    Returns a dict of updated param arrays (same keys as *params*).
    """
    num_frames = len(frame_indices)
    # Prepare mutable copies of all param arrays we might update.
    out_params: dict[str, np.ndarray] = {
        k: v.copy() if isinstance(v, np.ndarray) else v for k, v in params.items()
    }

    prev_transl: torch.Tensor | None = None

    # Keys whose values are optimised when optimize_all_params is True.
    _POSE_KEYS = ["global_orient", "body_pose"]

    # Prepare mesh export directory.
    smpl_faces: np.ndarray | None = None
    if mesh_output_dir is not None:
        mesh_output_dir.mkdir(parents=True, exist_ok=True)
        smpl_faces = np.asarray(smpl_model.faces, dtype=np.int32)

    for seq_i in tqdm(range(num_frames), desc="align to depth"):
        frame_idx = int(frame_indices[seq_i])

        if frame_idx not in depth_map or frame_idx not in mask_map:
            if prev_transl is not None:
                out_params["transl"][seq_i] = prev_transl.detach().cpu().numpy()
            continue

        depth, K = _load_depth_and_intrinsics(depth_map[frame_idx])

        mask_img = cv2.imread(str(mask_map[frame_idx]), cv2.IMREAD_UNCHANGED)
        if mask_img is None:
            if prev_transl is not None:
                out_params["transl"][seq_i] = prev_transl.detach().cpu().numpy()
            continue
        if mask_img.ndim == 3:
            mask_img = mask_img[..., 0]
        mask_bin = (mask_img > 0).astype(np.uint8)

        target_pts = _depth_mask_to_points(depth, mask_bin, K)
        if target_pts.shape[0] < 10:
            if prev_transl is not None:
                out_params["transl"][seq_i] = prev_transl.detach().cpu().numpy()
            continue

        target_pts_t = torch.from_numpy(target_pts).to(device)

        # Compute GT 2D joint positions from initial SMPL params.
        gt_joints_uv: torch.Tensor | None = None
        if joint2d_weight > 0:
            K_t = torch.as_tensor(K, device=device, dtype=torch.float32)
            with torch.no_grad():
                kw_init = _build_smpl_kwargs(params, seq_i, model_type, smpl_model, device)
                init_joints = smpl_model(**kw_init).joints[0]  # (J, 3)
                # Model coords -> camera coords.
                init_joints_cam = init_joints.clone()
                init_joints_cam[:, 1] = -init_joints_cam[:, 1]
                init_joints_cam[:, 2] = -init_joints_cam[:, 2]
                gt_joints_uv, _ = _project_verts_torch(init_joints_cam, K_t)  # (J, 2)

        if optimize_all_params:
            # ----- Full-param optimisation path -----
            kw_frozen = _build_smpl_kwargs(out_params, seq_i, model_type, smpl_model, device)

            # Create optimisable clones for pose params.
            opt_vars: dict[str, torch.Tensor] = {}
            init_vals: dict[str, torch.Tensor] = {}
            param_groups: list[dict] = []

            for key in _POSE_KEYS:
                if key in kw_frozen:
                    v = kw_frozen[key].clone().detach().requires_grad_(True)
                    opt_vars[key] = v
                    init_vals[key] = kw_frozen[key].clone().detach()
                    param_groups.append({"params": [v], "lr": lr * pose_lr_factor})

            # Optimise betas on the first frame only.
            is_first_frame = (seq_i == 0)
            if is_first_frame and "betas" in kw_frozen:
                betas_var = kw_frozen["betas"].clone().detach().requires_grad_(True)
                opt_vars["betas"] = betas_var
                init_vals["betas"] = kw_frozen["betas"].clone().detach()
                param_groups.append({"params": [betas_var], "lr": lr * pose_lr_factor})

            # Translation: use smooth_transl_init if requested.
            init_transl = out_params["transl"][seq_i].copy()
            if smooth_transl_init and prev_transl is not None:
                init_transl = prev_transl.detach().cpu().numpy()
            transl_var = torch.as_tensor(
                init_transl, device=device, dtype=torch.float32
            ).unsqueeze(0).clone().detach().requires_grad_(True)
            opt_vars["transl"] = transl_var
            init_vals["transl"] = torch.as_tensor(
                init_transl, device=device, dtype=torch.float32
            ).unsqueeze(0).clone().detach()
            param_groups.append({"params": [transl_var], "lr": lr})

            optimizer = torch.optim.Adam(param_groups)

            iter_pbar = trange(iters, leave=False)
            for _ in iter_pbar:
                kw = dict(kw_frozen)
                kw.update(opt_vars)
                smpl_out = smpl_model(**kw)
                verts = smpl_out.vertices[0]  # (V, 3)

                # Chamfer loss.
                dists_s2d = torch.cdist(verts.unsqueeze(0), target_pts_t.unsqueeze(0)).squeeze(0)
                loss_s2d = dists_s2d.min(dim=1).values.mean()
                loss_d2s = dists_s2d.min(dim=0).values.mean()
                loss = loss_s2d + loss_d2s
                loss_logs = {"s2d": loss_s2d.item(), "d2s": loss_d2s.item()}

                # 2D joint position loss.
                if joint2d_weight > 0 and gt_joints_uv is not None:
                    curr_joints = smpl_out.joints[0]  # (J, 3)
                    loss_j2d = _joint2d_projection_loss(curr_joints, gt_joints_uv, K_t)
                    loss = loss + joint2d_weight * loss_j2d
                    loss_logs.update({"j2d": loss_j2d.item()})

                # 2D reprojection silhouette loss.
                if reproj_weight > 0:
                    loss_reproj = _reprojection_silhouette_loss(
                        verts, K, mask_bin, device, sigma=reproj_sigma,
                    )
                    loss = loss + reproj_weight * loss_reproj
                    loss_logs.update({"reproj": loss_reproj.item()})

                # Pose regularisation: penalise deviation from initial values.
                if pose_reg_weight > 0:
                    for key in _POSE_KEYS:
                        if key in opt_vars:
                            loss_reg = torch.sum((opt_vars[key] - init_vals[key]) ** 2)
                            loss = loss + pose_reg_weight * loss_reg
                            loss_logs.update({f"{key}_reg": loss_reg.item()})
                    if "betas" in opt_vars:
                        loss_reg = torch.sum((opt_vars["betas"] - init_vals["betas"]) ** 2)
                        loss = loss + pose_reg_weight * loss_reg
                        loss_logs.update({"betas_reg": loss_reg.item()})

                # Temporal smoothness on translation.
                if smooth_transl_weight > 0 and prev_transl is not None:
                    loss_smooth = torch.sum((transl_var.squeeze(0) - prev_transl) ** 2)
                    loss = loss + smooth_transl_weight * loss_smooth
                    loss_logs.update({"smooth": loss_smooth.item()})

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                iter_pbar.set_postfix(loss_logs)

            # Write back optimised values.
            with torch.no_grad():
                for key in _POSE_KEYS:
                    if key in opt_vars:
                        out_params[key][seq_i] = opt_vars[key].squeeze(0).cpu().numpy()
                opt_transl = transl_var.squeeze(0).detach()
                out_params["transl"][seq_i] = opt_transl.cpu().numpy()
                prev_transl = opt_transl.clone()

                # Write back optimised betas from first frame to ALL frames.
                if "betas" in opt_vars:
                    opt_betas = opt_vars["betas"].squeeze(0).cpu().numpy()
                    for fi in range(out_params["betas"].shape[0]):
                        out_params["betas"][fi] = opt_betas

                # Compute final verts for preview / mesh export.
                if preview_callback is not None or mesh_output_dir is not None:
                    kw = dict(kw_frozen)
                    kw.update({k: v.detach() for k, v in opt_vars.items()})
                    final_verts = smpl_model(**kw).vertices[0]
                    if preview_callback is not None:
                        preview_callback(seq_i, frame_idx, final_verts, target_pts)
                    if mesh_output_dir is not None and smpl_faces is not None:
                        _save_obj(
                            mesh_output_dir / f"frame_{seq_i:06d}.obj",
                            final_verts.cpu().numpy(), smpl_faces,
                        )

        else:
            # ----- Translation-only optimisation path (original) -----
            init_transl = out_params["transl"][seq_i].copy()
            if smooth_transl_init and prev_transl is not None:
                init_transl = prev_transl.detach().cpu().numpy()

            delta = torch.zeros(3, device=device, requires_grad=True)
            base_transl = torch.as_tensor(init_transl, device=device, dtype=torch.float32)

            with torch.no_grad():
                kw = _build_smpl_kwargs(out_params, seq_i, model_type, smpl_model, device)
                kw["transl"] = torch.zeros_like(kw["transl"])
                smpl_out_notransl = smpl_model(**kw)
                body_verts_no_transl = smpl_out_notransl.vertices[0]  # (V, 3)
                if joint2d_weight > 0:
                    body_joints_no_transl = smpl_out_notransl.joints[0]  # (J, 3)

            optimizer = torch.optim.Adam([delta], lr=lr)

            for _ in range(iters):
                verts = body_verts_no_transl + base_transl + delta  # (V, 3)

                dists_s2d = torch.cdist(verts.unsqueeze(0), target_pts_t.unsqueeze(0)).squeeze(0)
                loss_s2d = dists_s2d.min(dim=1).values.mean()
                loss_d2s = dists_s2d.min(dim=0).values.mean()
                loss = loss_s2d + loss_d2s

                # 2D joint position loss.
                if joint2d_weight > 0 and gt_joints_uv is not None:
                    curr_joints = body_joints_no_transl + base_transl + delta
                    loss_j2d = _joint2d_projection_loss(curr_joints, gt_joints_uv, K_t)
                    loss = loss + joint2d_weight * loss_j2d

                if reproj_weight > 0:
                    loss_reproj = _reprojection_silhouette_loss(
                        verts, K, mask_bin, device, sigma=reproj_sigma,
                    )
                    loss = loss + reproj_weight * loss_reproj

                if smooth_transl_weight > 0 and prev_transl is not None:
                    loss_smooth = torch.sum((base_transl + delta - prev_transl) ** 2)
                    loss = loss + smooth_transl_weight * loss_smooth

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            optimised_transl = (base_transl + delta).detach()
            out_params["transl"][seq_i] = optimised_transl.cpu().numpy()
            prev_transl = optimised_transl.clone()

            if preview_callback is not None or mesh_output_dir is not None:
                with torch.no_grad():
                    final_verts = body_verts_no_transl + optimised_transl
                if preview_callback is not None:
                    preview_callback(seq_i, frame_idx, final_verts, target_pts)
                if mesh_output_dir is not None and smpl_faces is not None:
                    _save_obj(
                        mesh_output_dir / f"frame_{seq_i:06d}.obj",
                        final_verts.detach().cpu().numpy(), smpl_faces,
                    )

    return out_params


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


def _render_side_view(
    vertices: np.ndarray,
    faces: np.ndarray,
    edges: np.ndarray,
    height: int,
    width: int,
    mode: str = "sam3d",
) -> np.ndarray:
    """Render a side-view (90° rotation around Y axis) of the mesh.

    The vertices are expected in camera/render coords (y-down, z-forward).
    We rotate them 90° around the Y axis so we look from the side, then
    re-centre and scale into a virtual camera frustum that fits the
    given ``(height, width)`` canvas.

    Returns a BGR image of shape ``(height, width, 3)``.
    """
    # Rotate 90° around Y: (x, y, z) -> (z, y, -x)
    rv = vertices.copy()
    x_old = rv[:, 0].copy()
    rv[:, 0] = rv[:, 2]
    rv[:, 2] = -x_old

    # Centre the mesh in xy and push it to a comfortable depth.
    bbox_min = rv.min(axis=0)
    bbox_max = rv.max(axis=0)
    centre = (bbox_min + bbox_max) / 2.0
    span = (bbox_max - bbox_min).max()

    # We want the mesh centred on the image and fitting nicely.
    focal = float(max(height, width)) * 1.2
    rv[:, 0] -= centre[0]
    rv[:, 1] -= centre[1]
    # Set depth so the mesh fills ~80% of the canvas.
    desired_depth = span * focal / (0.8 * min(height, width))
    rv[:, 2] = rv[:, 2] - centre[2] + desired_depth

    K_side = np.array(
        [[focal, 0.0, width * 0.5],
         [0.0, focal, height * 0.5],
         [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )

    canvas = np.full((height, width, 3), 255, dtype=np.uint8)  # white background
    return _render_frame_preview(canvas, rv, faces, edges, K_side, focal, mode)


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
        side_view = _render_side_view(
            verts_render, faces, edges, h, w,
            mode=args.preview_renderer,
        )
        out_img = np.concatenate([frame_bgr, overlay, side_view], axis=1)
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

    # ---- Step 1: Align SMPL to depth point clouds ----
    mode_str = "all params" if args.optimize_all_params else "translation only"
    print(f"Step 1: Aligning SMPL to depth point clouds ({mode_str})...")
    step1_callback: _PreviewCallback | None = None
    if args.render_preview:
        step1_callback = _PreviewCallback(
            args=args,
            smpl_model=smpl_model,
            depth_map=depth_map,
            frames_dir=Path(args.frames_dir).expanduser().resolve(),
            output_dir=output_dir,
        )
    params = _align_to_depth(
        smpl_model=smpl_model,
        params=params,
        frame_indices=frame_indices,
        depth_map=depth_map,
        mask_map=mask_map,
        model_type=args.smpl_model_type,
        device=device,
        iters=args.align_iters,
        lr=args.align_lr,
        smooth_transl_init=args.smooth_transl_init,
        smooth_transl_weight=args.smooth_transl_weight,
        reproj_weight=args.reproj_weight,
        reproj_sigma=args.reproj_sigma,
        optimize_all_params=args.optimize_all_params,
        pose_lr_factor=args.pose_lr_factor,
        pose_reg_weight=args.pose_reg_weight,
        joint2d_weight=args.joint2d_weight,
        preview_callback=step1_callback,
        mesh_output_dir=output_dir / "step1_meshes",
    )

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
