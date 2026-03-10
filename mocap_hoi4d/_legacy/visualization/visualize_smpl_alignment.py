"""Visualize SMPL body reconstruction before and after depth alignment.

Output video has two rows:
  Row 1 (3 panels): Original RGB | SAM3D-Body overlay (to_smpl.npz) | Depth-aligned overlay
  Row 2 (3 panels): GT depth (human masked) | Depth error before | Depth error after

Usage:
    python -m mocap_hoi4d.visualization.visualize_smpl_alignment \
        --smpl-params-before outputs/lift-chair/sam3d_body/to_smpl.npz \
        --smpl-params-after  outputs/lift-chair/sam3d_body/smpl_aligned/smpl_params_aligned.npz \
        --smpl-model-path    ~/work/assets/smpl-models \
        --depth-dir          outputs/lift-chair/depths \
        --human-mask-dir     outputs/lift-chair/masks/human \
        --frames-dir         outputs/lift-chair/masks/frames \
        --output-path        outputs/lift-chair/visualize/01-smpl-alignment.mp4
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
import smplx
import torch
from PIL import Image
from tqdm import tqdm

from mocap_hoi4d.visualization.utils import export_gif, export_video


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visualize SMPL reconstruction before/after depth alignment."
    )
    parser.add_argument("--smpl-params-before", required=True,
                        help="SMPL params .npz BEFORE alignment (e.g. to_smpl.npz)")
    parser.add_argument("--smpl-params-after", required=True,
                        help="SMPL params .npz AFTER alignment (e.g. smpl_params_aligned.npz)")
    parser.add_argument("--smpl-model-path", required=True,
                        help="SMPL model root path for smplx.create")
    parser.add_argument("--depth-dir", required=True,
                        help="Depth npz directory (for camera intrinsics)")
    parser.add_argument("--human-mask-dir", required=True,
                        help="Human mask PNG directory (binary masks)")
    parser.add_argument("--frames-dir", required=True,
                        help="RGB frames directory (jpg/png)")
    parser.add_argument("--output-path", required=True,
                        help="Output video path (.mp4)")

    parser.add_argument("--smpl-model-type", default="smplx", choices=["smpl", "smplx"])
    parser.add_argument("--gender", default="neutral", choices=["neutral", "male", "female"])
    parser.add_argument("--num-betas", type=int, default=10)
    parser.add_argument("--flat-hand-mean", action="store_true")

    parser.add_argument("--max-height", type=int, default=720,
                        help="Max panel height. 0 = original resolution.")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--max-frames", type=int, default=0, help="0 = all frames")
    parser.add_argument("--mesh-color", type=str, default="0.65098039,0.74117647,0.85882353",
                        help="Mesh base color as r,g,b in [0,1]")

    parser.add_argument("--erode-size", type=int, default=-1,
                        help="Erode kernel size for masks. 0=no erosion, "
                             "-1=auto (~2%% of shorter side), >0=explicit size.")
    parser.add_argument("--error-percentile", type=float, default=99.0,
                        help="Percentile for colormap max to exclude outliers (default 99)")
    parser.add_argument("--print-depth-errors", action="store_true",
                        help="Print per-frame depth error range")

    parser.add_argument("--sam-3d-body-dir", default=os.path.expanduser("~/work/sam/sam-3d-body"),
                        help="Path to sam-3d-body repo (for its Renderer)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# SMPL parameter loading
# ---------------------------------------------------------------------------

_FRAME_RE = re.compile(r"(frame_)?(\d+)")


def _parse_frame_idx(name: str) -> int | None:
    m = _FRAME_RE.search(name)
    return int(m.group(2)) if m else None


def load_smpl_params(npz_path: Path) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Load SMPL params and return (params_dict, frame_indices)."""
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


# ---------------------------------------------------------------------------
# SMPL forward pass
# ---------------------------------------------------------------------------

def _to_torch(arr: np.ndarray, idx: int, device: str) -> torch.Tensor:
    i = min(idx, arr.shape[0] - 1)
    return torch.as_tensor(arr[i:i+1], device=device, dtype=torch.float32)


def build_smpl_kwargs(
    params: dict[str, np.ndarray],
    seq_idx: int,
    model_type: str,
    model: Any,
    device: str,
) -> dict[str, torch.Tensor]:
    kw: dict[str, torch.Tensor] = {}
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


def smpl_vertices(model, params, seq_idx, model_type, device) -> np.ndarray:
    """Run SMPL forward and return vertices in render coords (y-down, z-forward)."""
    kw = build_smpl_kwargs(params, seq_idx, model_type, model, device)
    with torch.no_grad():
        verts = model(**kw).vertices[0].cpu().numpy().astype(np.float64)
    # SMPL coords (y-up, z-backward) -> render/depth coords (y-down, z-forward)
    verts[:, 1] *= -1.0
    verts[:, 2] *= -1.0
    return verts


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def _get_renderer_class(sam_3d_body_dir: str):
    """Import Renderer from sam-3d-body or fall back to local renderer."""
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
    """Render SMPL mesh overlaid on an RGB frame. Returns RGB uint8."""
    # Renderer expects BGR input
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


def render_smpl_depth(
    vertices: np.ndarray,
    faces: np.ndarray,
    focal_length: float,
    h: int,
    w: int,
) -> np.ndarray:
    """Render SMPL mesh depth map using pyrender. Returns (H, W) float32 depth."""
    import pyrender
    import trimesh

    mesh = trimesh.Trimesh(vertices.copy(), faces.copy())
    rot = trimesh.transformations.rotation_matrix(np.radians(180), [1, 0, 0])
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


def _load_depth_and_mask(
    depth_path: Path,
    mask_path: Path | None,
    erode_size: int = -1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load GT depth and human mask. Returns (depth, mask_bin, K).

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


def depth_to_colormap(
    depth: np.ndarray,
    mask: np.ndarray,
    vmin: float | None = None,
    vmax: float | None = None,
) -> np.ndarray:
    """Convert masked depth to a colormapped RGB image (H, W, 3) uint8.

    Invalid / unmasked pixels are black.
    """
    valid = (mask > 0) & np.isfinite(depth) & (depth > 1e-6)
    if not np.any(valid):
        return np.zeros((*depth.shape[:2], 3), dtype=np.uint8)

    if vmin is None:
        vmin = float(np.percentile(depth[valid], 1))
    if vmax is None:
        vmax = float(np.percentile(depth[valid], 99))
    vmax = max(vmax, vmin + 1e-6)

    normed = np.clip((depth - vmin) / (vmax - vmin), 0, 1)
    normed_u8 = (normed * 255).astype(np.uint8)
    colored = cv2.applyColorMap(normed_u8, cv2.COLORMAP_INFERNO)
    colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
    colored[~valid] = 0
    return colored


def compute_depth_error_image(
    gt_depth: np.ndarray,
    smpl_depth: np.ndarray,
    mask: np.ndarray,
    max_error_m: float = 0.3,
) -> np.ndarray:
    """Compute per-pixel depth error heatmap. Only shows where GT depth mask is valid.

    Args:
        gt_depth: (H, W) GT depth (metric, from monocular estimation).
        smpl_depth: (H, W) rendered SMPL depth.
        mask: (H, W) binary human mask.
        max_error_m: error clamp in meters (for colormap range).

    Returns:
        (H, W, 3) uint8 RGB error heatmap. Invalid pixels are black.
    """
    valid_gt = (mask > 0) & np.isfinite(gt_depth) & (gt_depth > 1e-6)
    valid_smpl = (smpl_depth > 1e-6) & np.isfinite(smpl_depth)
    valid = valid_gt & valid_smpl

    if not np.any(valid):
        return np.zeros((*gt_depth.shape[:2], 3), dtype=np.uint8)

    error = np.zeros_like(gt_depth)
    error[valid] = np.abs(gt_depth[valid] - smpl_depth[valid])
    normed = np.clip(error / max(max_error_m, 1e-6), 0, 1)
    normed_u8 = (normed * 255).astype(np.uint8)
    colored = cv2.applyColorMap(normed_u8, cv2.COLORMAP_JET)
    colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
    colored[~valid] = 0
    return colored


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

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


def resize_to_height(img: np.ndarray, target_h: int) -> np.ndarray:
    h, w = img.shape[:2]
    if h == target_h:
        return img
    scale = target_h / h
    new_w = int(round(w * scale))
    resample = Image.LANCZOS if scale < 1 else Image.BILINEAR
    return np.array(Image.fromarray(img).resize((new_w, target_h), resample))


def _parse_color(text: str) -> tuple[float, float, float]:
    vals = tuple(float(x.strip()) for x in text.split(","))
    assert len(vals) == 3 and all(0 <= v <= 1 for v in vals)
    return vals


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _make_colorbar_image(
    vmin: float,
    vmax: float,
    height: int = 512,
    width: int = 160,
) -> np.ndarray:
    """Create a vertical colorbar image (no text). Returns RGB uint8 (H, W, 3).

    Top = vmax (red), bottom = vmin (blue), using JET colormap.
    """
    grad = np.linspace(1, 0, height, dtype=np.float32)  # top=1 (max), bottom=0 (min)
    grad_u8 = (grad * 255).astype(np.uint8)
    strip = np.tile(grad_u8[:, None], (1, width))  # (H, W)
    colored = cv2.applyColorMap(strip, cv2.COLORMAP_JET)
    colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
    return colored


def _save_colorbar(
    vmin: float,
    vmax: float,
    output_path: Path,
    height: int = 512,
) -> Path:
    """Save a vertical colorbar PNG next to the video."""
    bar_path = output_path.with_name(output_path.stem + "_colorbar.png")
    img = _make_colorbar_image(vmin, vmax, height=height)
    Image.fromarray(img).save(str(bar_path))
    print(f"Saved colorbar to {bar_path}")
    return bar_path


def main():
    args = parse_args()

    frames_dir = Path(args.frames_dir).expanduser().resolve()
    depth_dir = Path(args.depth_dir).expanduser().resolve()
    mask_dir = Path(args.human_mask_dir).expanduser().resolve()
    output_path = Path(args.output_path).expanduser().resolve()
    mesh_color = _parse_color(args.mesh_color)

    # Load two sets of SMPL params
    params_before, indices_before = load_smpl_params(
        Path(args.smpl_params_before).expanduser().resolve()
    )
    params_after, indices_after = load_smpl_params(
        Path(args.smpl_params_after).expanduser().resolve()
    )

    # Build frame index -> seq_idx mapping for each set
    before_map = {int(fi): si for si, fi in enumerate(indices_before)}
    after_map = {int(fi): si for si, fi in enumerate(indices_after)}

    # Use the intersection of frame indices
    common_frames = sorted(set(before_map.keys()) & set(after_map.keys()))
    if not common_frames:
        raise RuntimeError("No common frame indices between before/after params.")

    if args.max_frames > 0:
        common_frames = common_frames[:args.max_frames]

    # Load depth intrinsics map and mask map
    depth_map = _list_depth_paths(depth_dir)
    mask_map = _list_mask_paths(mask_dir)

    # Create SMPL model
    smpl_model = smplx.create(
        model_path=str(Path(args.smpl_model_path).expanduser().resolve()),
        model_type=args.smpl_model_type,
        gender=args.gender,
        ext="npz",
        num_betas=args.num_betas,
        use_pca=False,
        flat_hand_mean=args.flat_hand_mean,
    ).to(args.device)
    faces = np.asarray(smpl_model.faces, dtype=np.int32)

    # Get renderer
    RendererClass = _get_renderer_class(args.sam_3d_body_dir)

    # Determine panel height
    panel_h = args.max_height if args.max_height > 0 else 0

    # -----------------------------------------------------------------------
    # Pass 1: compute per-frame data and collect global error range
    # -----------------------------------------------------------------------
    # Cache per-frame intermediate results to avoid redundant computation
    FrameData = dict  # type alias for readability
    frame_cache: list[FrameData] = []
    global_error_max: float = 0.0
    # Collect all valid error values for full statistics
    _all_errors_before: list[np.ndarray] = []
    _all_errors_after: list[np.ndarray] = []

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

        # Row 1 panels
        seq_before = before_map[frame_idx]
        verts_before = smpl_vertices(
            smpl_model, params_before, seq_before, args.smpl_model_type, args.device
        )
        p2 = render_overlay(frame_rgb, verts_before, faces, focal, RendererClass, mesh_color)

        seq_after = after_map[frame_idx]
        verts_after = smpl_vertices(
            smpl_model, params_after, seq_after, args.smpl_model_type, args.device
        )
        p3 = render_overlay(frame_rgb, verts_after, faces, focal, RendererClass, mesh_color)

        # Row 2: compute raw errors
        error_before = None
        error_after = None
        valid_mask = None
        q1 = None

        if gt_depth is not None and mask_bin is not None:
            if gt_depth.shape[:2] != (h, w):
                gt_depth = cv2.resize(gt_depth, (w, h), interpolation=cv2.INTER_LINEAR)
                mask_bin = cv2.resize(mask_bin, (w, h), interpolation=cv2.INTER_NEAREST)

            smpl_depth_before = render_smpl_depth(verts_before, faces, focal, h, w)
            smpl_depth_after = render_smpl_depth(verts_after, faces, focal, h, w)

            valid_gt = (mask_bin > 0) & np.isfinite(gt_depth) & (gt_depth > 1e-6)
            valid_smpl_b = (smpl_depth_before > 1e-6) & np.isfinite(smpl_depth_before)
            valid_smpl_a = (smpl_depth_after > 1e-6) & np.isfinite(smpl_depth_after)

            valid_b = valid_gt & valid_smpl_b
            valid_a = valid_gt & valid_smpl_a

            eb = np.zeros_like(gt_depth)
            eb[valid_b] = np.abs(gt_depth[valid_b] - smpl_depth_before[valid_b])

            ea = np.zeros_like(gt_depth)
            ea[valid_a] = np.abs(gt_depth[valid_a] - smpl_depth_after[valid_a])

            # Track global max for unified colormap & collect valid errors
            if np.any(valid_b):
                eb_max = float(np.max(eb[valid_b]))
                _all_errors_before.append(eb[valid_b].copy())
            else:
                eb_max = 0.0
            if np.any(valid_a):
                ea_max = float(np.max(ea[valid_a]))
                _all_errors_after.append(ea[valid_a].copy())
            else:
                ea_max = 0.0
            if args.print_depth_errors:
                eb_min = float(np.min(eb[valid_b])) if np.any(valid_b) else 0.0
                ea_min = float(np.min(ea[valid_a])) if np.any(valid_a) else 0.0
                print(f"  frame {frame_idx:05d}  "
                      f"error_before=[{eb_min:.4f}, {eb_max:.4f}]  "
                      f"error_after=[{ea_min:.4f}, {ea_max:.4f}]")

            error_before = eb
            error_after = ea
            valid_mask = (valid_b, valid_a)
            q1 = depth_to_colormap(gt_depth, mask_bin)

        frame_cache.append({
            "frame_rgb": frame_rgb,
            "h": h, "w": w,
            "p2": p2, "p3": p3,
            "q1": q1,
            "error_before": error_before,
            "error_after": error_after,
            "valid_mask": valid_mask,
        })

    if not frame_cache:
        raise RuntimeError("No frames rendered. Check frame index alignment.")

    # Use 99th percentile as colormap ceiling to exclude outliers
    all_chunks = _all_errors_before + _all_errors_after
    if all_chunks:
        all_err = np.concatenate(all_chunks)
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
        _error_stats_line("error_before (col 2)", _all_errors_before),
        _error_stats_line("error_after  (col 3)", _all_errors_after),
    ]
    for line in stats_lines:
        print(line)

    stats_path = output_path.with_name(output_path.stem + "_error_stats.txt")
    stats_path.write_text("\n".join(stats_lines) + "\n")
    print(f"Saved error stats to {stats_path}")

    # -----------------------------------------------------------------------
    # Pass 2: apply unified colormap and compose frames
    # -----------------------------------------------------------------------
    combined_frames: list[np.ndarray] = []

    for fd in tqdm(frame_cache, desc="pass 2: colormap & compose"):
        frame_rgb = fd["frame_rgb"]
        h, w = fd["h"], fd["w"]
        p1 = frame_rgb
        p2 = fd["p2"]
        p3 = fd["p3"]

        if fd["error_before"] is not None:
            q1 = fd["q1"]

            valid_b, valid_a = fd["valid_mask"]
            eb = fd["error_before"]
            ea = fd["error_after"]

            # Exclude outlier pixels exceeding the percentile threshold
            valid_b = valid_b & (eb <= global_error_max)
            valid_a = valid_a & (ea <= global_error_max)

            # Unified colormap: [0, global_error_max] -> JET
            normed_b = np.clip(eb / global_error_max, 0, 1)
            normed_b_u8 = (normed_b * 255).astype(np.uint8)
            q2 = cv2.applyColorMap(normed_b_u8, cv2.COLORMAP_JET)
            q2 = cv2.cvtColor(q2, cv2.COLOR_BGR2RGB)
            q2[~valid_b] = 0

            normed_a = np.clip(ea / global_error_max, 0, 1)
            normed_a_u8 = (normed_a * 255).astype(np.uint8)
            q3 = cv2.applyColorMap(normed_a_u8, cv2.COLORMAP_JET)
            q3 = cv2.cvtColor(q3, cv2.COLOR_BGR2RGB)
            q3[~valid_a] = 0
        else:
            q1 = np.zeros((h, w, 3), dtype=np.uint8)
            q2 = np.zeros((h, w, 3), dtype=np.uint8)
            q3 = np.zeros((h, w, 3), dtype=np.uint8)

        # Resize panels
        if panel_h > 0:
            p1 = resize_to_height(p1, panel_h)
            p2 = resize_to_height(p2, panel_h)
            p3 = resize_to_height(p3, panel_h)
            q1 = resize_to_height(q1, panel_h)
            q2 = resize_to_height(q2, panel_h)
            q3 = resize_to_height(q3, panel_h)

        # Ensure same dimensions across all panels
        target_w = p1.shape[1]
        ph = p1.shape[0]

        def _ensure_size(img):
            if img.shape[1] != target_w or img.shape[0] != ph:
                return np.array(Image.fromarray(img).resize((target_w, ph), Image.BILINEAR))
            return img

        p2 = _ensure_size(p2)
        p3 = _ensure_size(p3)
        q1 = _ensure_size(q1)
        q2 = _ensure_size(q2)
        q3 = _ensure_size(q3)

        row1 = np.concatenate([p1, p2, p3], axis=1)
        row2 = np.concatenate([q1, q2, q3], axis=1)
        combined = np.concatenate([row1, row2], axis=0)
        combined_frames.append(combined)

    print(f"Rendered {len(combined_frames)} frames")

    export_video(combined_frames, output_path, fps=args.fps)
    export_gif(combined_frames, output_path.with_suffix(".gif"), fps=args.fps, num_rows=2)

    # Export colorbar image next to the video
    bar_height = combined_frames[0].shape[0] if combined_frames else 512
    _save_colorbar(0.0, global_error_max, output_path, height=bar_height)


if __name__ == "__main__":
    main()
