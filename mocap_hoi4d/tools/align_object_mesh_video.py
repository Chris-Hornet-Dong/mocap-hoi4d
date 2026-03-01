import argparse
import glob
import importlib
import os
import re
import subprocess
from pathlib import Path

import cv2
import numpy as np
import torch
import trimesh
from trimesh.transformations import quaternion_from_matrix
from tqdm import tqdm


_FRAME_RE = re.compile(r"frame_(\d+)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Align an object mesh to per-frame depth points (masked) and save per-frame poses. "
            "Inputs come from run_sam_3d_objects.py (mesh), get_video_depths.py (npz), "
            "and get_video_masks.py (masks/frames)."
        )
    )
    parser.add_argument("--mesh-path", required=True, help="Path to reconstructed object mesh (.ply).")
    parser.add_argument("--depth-dir", required=True, help="Directory with frame_*.npz from get_video_depths.py")
    parser.add_argument("--mask-dir", required=True, help="Directory with frame_XXXXX_obj_YYYY.png masks")
    parser.add_argument("--frames-dir", required=True, help="Directory with RGB frames (e.g. masks/frames)")
    parser.add_argument("--output-dir", required=True, help="Output directory")
    parser.add_argument("--object-id", type=int, default=1, help="Object id in mask filename (default: 1)")
    parser.add_argument("--max-frames", type=int, default=0, help="Optional max frames to process (0=all)")
    parser.add_argument("--mesh-sample-points", type=int, default=10000, help="Number of mesh points for ICP")
    parser.add_argument("--target-max-points", type=int, default=40000, help="Max masked depth points per frame")
    parser.add_argument("--icp-iters", type=int, default=20, help="ICP iterations per frame")
    parser.add_argument(
        "--max-correspondence-distance",
        type=float,
        default=0.15,
        help="Max NN distance (in scene units) for ICP correspondences",
    )
    parser.add_argument(
        "--disable-mesh-yz-flip",
        action="store_true",
        help=(
            "Disable conversion from exported mesh coordinates to depth coordinates. "
            "By default, mesh Y/Z are flipped to match get_video_depths.py pointmap convention."
        ),
    )
    parser.add_argument(
        "--edge-sample",
        type=int,
        default=12000,
        help="Maximum number of mesh edges to draw for preview",
    )
    parser.add_argument("--preview-fps", type=int, default=30, help="FPS of overlay preview mp4")
    parser.add_argument("--no-preview-mp4", action="store_true", help="Skip ffmpeg mp4 export")
    parser.add_argument(
        "--dr-iters",
        type=int,
        default=40,
        help="Differentiable refinement iterations per frame (0 to disable).",
    )
    parser.add_argument("--dr-lr", type=float, default=0.02, help="Learning rate for differentiable refinement.")
    parser.add_argument("--dr-icp-weight", type=float, default=1.0, help="Weight for ICP loss term.")
    parser.add_argument("--dr-mask-weight", type=float, default=2.0, help="Weight for silhouette image loss term.")
    parser.add_argument(
        "--dr-scale-prior-weight",
        type=float,
        default=5.0,
        help="Weight for first-frame scale prior during differentiable refinement.",
    )
    parser.add_argument(
        "--dr-scale-range-ratio",
        type=float,
        default=0.2,
        help="Allowed relative scale deviation around first-frame geometric estimate during DR (e.g. 0.2 => +/-20%).",
    )
    parser.add_argument(
        "--dr-max-target-points",
        type=int,
        default=4000,
        help="Max target points used in differentiable ICP loss.",
    )
    parser.add_argument(
        "--dr-max-source-points",
        type=int,
        default=3000,
        help="Max source mesh points used in differentiable ICP loss.",
    )
    parser.add_argument(
        "--optimize-scale-first-frame",
        action="store_true",
        help="Optimize a global mesh scale on the first valid frame and reuse it for all frames.",
    )
    parser.add_argument(
        "--initial-scale",
        type=float,
        default=1.0,
        help="Initial depth-to-mesh scale used before first-frame optimization.",
    )
    parser.add_argument(
        "--min-scale",
        type=float,
        default=0.3,
        help="Minimum allowed global scale during first-frame optimization.",
    )
    parser.add_argument(
        "--max-scale",
        type=float,
        default=3.0,
        help="Maximum allowed global scale during first-frame optimization.",
    )
    parser.add_argument(
        "--no-posed-meshes",
        action="store_true",
        help="Skip exporting posed object meshes (.ply) per frame.",
    )
    return parser.parse_args()


def _parse_frame_idx(path: Path) -> int:
    m = _FRAME_RE.search(path.name)
    if m is None:
        raise ValueError(f"Could not parse frame index from {path}")
    return int(m.group(1))


def _list_depth_paths(depth_dir: Path) -> list[Path]:
    paths = sorted(depth_dir.glob("frame_*.npz"))
    if not paths:
        raise FileNotFoundError(f"No frame_*.npz found in {depth_dir}")
    return paths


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
    for path in candidates:
        if path.exists():
            return path
    return None


def _load_mask(mask_dir: Path, frame_idx: int, object_id: int, shape_hw: tuple[int, int]) -> np.ndarray | None:
    mask_paths = [
        mask_dir / f"frame_{frame_idx:05d}_obj_{object_id:04d}.png",
        mask_dir / f"frame_{frame_idx:06d}_obj_{object_id:04d}.png",
        mask_dir / f"frame_{frame_idx:05d}.png",
        mask_dir / f"frame_{frame_idx:06d}.png",
    ]

    selected_path = None
    for path in mask_paths:
        if path.exists():
            selected_path = path
            break

    if selected_path is None:
        return None

    mask = cv2.imread(str(selected_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return None
    mask = np.asarray(mask)

    if mask.shape != shape_hw:
        mask = cv2.resize(mask, (shape_hw[1], shape_hw[0]), interpolation=cv2.INTER_NEAREST)

    mask = mask.astype(np.uint8) > 0
    if not mask.any():
        return None
    return mask


def _load_frame_depth(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    data = np.load(path, allow_pickle=False)
    if "points" not in data:
        raise KeyError(f"Missing 'points' in {path}")
    points = data["points"]
    if points.ndim != 3 or points.shape[-1] != 3:
        raise ValueError(f"points must be (H,W,3) in {path}, got {points.shape}")

    if "intrinsics_denormalized" in data:
        intrinsics = data["intrinsics_denormalized"]
    elif "intrinsics" in data:
        intrinsics = data["intrinsics"]
    else:
        raise KeyError(f"Missing intrinsics in {path}")

    if intrinsics.shape != (3, 3):
        raise ValueError(f"intrinsics must be (3,3) in {path}, got {intrinsics.shape}")

    mask_cleaned = data["mask_cleaned"] if "mask_cleaned" in data else None
    if mask_cleaned is not None:
        if mask_cleaned.ndim == 3 and mask_cleaned.shape[-1] == 1:
            mask_cleaned = mask_cleaned[..., 0]
        if mask_cleaned.shape != points.shape[:2]:
            mask_cleaned = cv2.resize(
                mask_cleaned.astype(np.float32),
                (points.shape[1], points.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )
        mask_cleaned = mask_cleaned > 0

    return points.astype(np.float64), intrinsics.astype(np.float64), mask_cleaned


def _sample_points(points: np.ndarray, max_points: int, rng: np.random.Generator) -> np.ndarray:
    if points.shape[0] <= max_points:
        return points
    idx = rng.choice(points.shape[0], size=max_points, replace=False)
    return points[idx]


def _best_fit_transform(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    source_centroid = source.mean(axis=0)
    target_centroid = target.mean(axis=0)

    source_centered = source - source_centroid
    target_centered = target - target_centroid

    h = source_centered.T @ target_centered
    u, _, vt = np.linalg.svd(h)
    r = vt.T @ u.T

    if np.linalg.det(r) < 0:
        vt[-1, :] *= -1
        r = vt.T @ u.T

    t = target_centroid - r @ source_centroid
    return r, t


def _icp_rigid(
    source_points: np.ndarray,
    target_points: np.ndarray,
    init_r: np.ndarray,
    init_t: np.ndarray,
    max_iters: int,
    max_corr_dist: float,
) -> tuple[np.ndarray, np.ndarray, float, int]:
    if source_points.shape[0] == 0 or target_points.shape[0] == 0:
        return init_r, init_t, np.inf, 0

    scipy_spatial = importlib.import_module("scipy.spatial")
    tree = scipy_spatial.cKDTree(target_points)
    r = init_r.copy()
    t = init_t.copy()

    prev_rmse = np.inf
    inlier_count = 0

    for _ in range(max_iters):
        transformed = (source_points @ r.T) + t[None, :]
        distances, nn_idx = tree.query(transformed, k=1)

        inliers = np.isfinite(distances) & (distances < max_corr_dist)
        if inliers.sum() < 20:
            break

        src_in = transformed[inliers]
        tgt_in = target_points[nn_idx[inliers]]

        delta_r, delta_t = _best_fit_transform(src_in, tgt_in)
        r = delta_r @ r
        t = delta_r @ t + delta_t

        rmse = float(np.sqrt(np.mean(distances[inliers] ** 2)))
        inlier_count = int(inliers.sum())

        if abs(prev_rmse - rmse) < 1e-6:
            prev_rmse = rmse
            break
        prev_rmse = rmse

    return r, t, prev_rmse, inlier_count


def _rotation_to_quat_wxyz(r: np.ndarray) -> np.ndarray:
    m = np.eye(4, dtype=np.float64)
    m[:3, :3] = r
    quat = quaternion_from_matrix(m)
    return np.asarray(quat, dtype=np.float64)


def _build_edges(faces: np.ndarray, edge_sample: int) -> np.ndarray:
    edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    edges = np.sort(edges, axis=1)
    edges = np.unique(edges, axis=0)
    if edges.shape[0] <= edge_sample:
        return edges
    idx = np.linspace(0, edges.shape[0] - 1, edge_sample).astype(np.int32)
    return edges[idx]


def _project_points(points: np.ndarray, intrinsics: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = points[:, 0]
    y = points[:, 1]
    z = points[:, 2]

    valid = np.isfinite(z) & (z > 1e-6)
    z_safe = np.where(valid, z, 1.0)

    fx, fy = intrinsics[0, 0], intrinsics[1, 1]
    cx, cy = intrinsics[0, 2], intrinsics[1, 2]

    u = fx * (x / z_safe) + cx
    v = fy * (y / z_safe) + cy
    uv = np.stack([u, v], axis=1)
    return uv, valid


def _draw_mesh_overlay(
    frame_bgr: np.ndarray,
    mesh_vertices: np.ndarray,
    mesh_edges: np.ndarray,
    r: np.ndarray,
    t: np.ndarray,
    intrinsics: np.ndarray,
) -> np.ndarray:
    overlay = frame_bgr.copy()

    transformed = (mesh_vertices @ r.T) + t[None, :]
    uv, valid = _project_points(transformed, intrinsics)
    uv_int = np.round(uv).astype(np.int32)

    h, w = overlay.shape[:2]

    for i0, i1 in mesh_edges:
        if not (valid[i0] and valid[i1]):
            continue

        p0 = uv_int[i0]
        p1 = uv_int[i1]

        if ((p0[0] < -w or p0[0] > 2 * w or p0[1] < -h or p0[1] > 2 * h) and
                (p1[0] < -w or p1[0] > 2 * w or p1[1] < -h or p1[1] > 2 * h)):
            continue

        cv2.line(overlay, tuple(p0), tuple(p1), (0, 255, 0), 1, lineType=cv2.LINE_AA)

    return overlay


def _export_posed_mesh(mesh_template: trimesh.Trimesh, posed_vertices: np.ndarray, output_path: Path) -> None:
    posed_mesh = mesh_template.copy()
    posed_mesh.vertices = posed_vertices.astype(np.float32)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    posed_mesh.export(str(output_path))


def _convert_depth_to_mesh_coords(points: np.ndarray, disable_flip: bool) -> np.ndarray:
    if disable_flip:
        return points
    converted = points.copy()
    converted[..., 1] *= -1.0
    converted[..., 2] *= -1.0
    return converted


def _convert_mesh_to_depth_coords(points: np.ndarray, disable_flip: bool) -> np.ndarray:
    if disable_flip:
        return points
    converted = points.copy()
    converted[..., 1] *= -1.0
    converted[..., 2] *= -1.0
    return converted


def _sample_tensor_points(points: torch.Tensor, max_points: int) -> torch.Tensor:
    if points.shape[0] <= max_points:
        return points
    idx = torch.randperm(points.shape[0], device=points.device)[:max_points]
    return points[idx]


def _refine_pose_with_diff_render(
    mesh_vertices_np: np.ndarray,
    mesh_faces_np: np.ndarray,
    source_points_np: np.ndarray,
    target_points_np: np.ndarray,
    intrinsics_np: np.ndarray,
    target_mask_np: np.ndarray | None,
    init_r_np: np.ndarray,
    init_t_np: np.ndarray,
    init_scale: float,
    optimize_scale: bool,
    min_scale: float,
    max_scale: float,
    disable_mesh_yz_flip: bool,
    iters: int,
    lr: float,
    icp_weight: float,
    mask_weight: float,
    dr_scale_prior_weight: float,
    dr_scale_range_ratio: float,
    dr_max_target_points: int,
    dr_max_source_points: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    if iters <= 0:
        return init_r_np, init_t_np, init_scale

    try:
        from pytorch3d.ops import knn_points
        from pytorch3d.renderer import (
            BlendParams,
            MeshRasterizer,
            MeshRenderer,
            PerspectiveCameras,
            RasterizationSettings,
            SoftSilhouetteShader,
        )
        from pytorch3d.structures import Meshes
        from pytorch3d.transforms import axis_angle_to_matrix
    except Exception as exc:
        raise RuntimeError(
            "Differentiable rendering requested but PyTorch3D is unavailable. "
            "Install PyTorch3D or set --dr-iters 0."
        ) from exc

    if target_points_np.shape[0] < 20:
        return init_r_np, init_t_np, init_scale

    if target_mask_np is None or not target_mask_np.any():
        return init_r_np, init_t_np, init_scale

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float32

    mesh_vertices = torch.tensor(mesh_vertices_np, device=device, dtype=dtype)
    mesh_faces = torch.tensor(mesh_faces_np.astype(np.int64), device=device)
    source_points = torch.tensor(source_points_np, device=device, dtype=dtype)
    target_points = torch.tensor(target_points_np, device=device, dtype=dtype)

    target_points = _sample_tensor_points(target_points, dr_max_target_points)
    source_points = _sample_tensor_points(source_points, dr_max_source_points)

    init_r = torch.tensor(init_r_np, device=device, dtype=dtype)
    init_t = torch.tensor(init_t_np, device=device, dtype=dtype)
    init_scale_float = max(float(init_scale), 1e-6)
    init_log_scale = float(np.log(init_scale_float))

    delta_axis = torch.zeros(1, 3, device=device, dtype=dtype, requires_grad=True)
    delta_t = torch.zeros(1, 3, device=device, dtype=dtype, requires_grad=True)
    log_scale = torch.tensor(
        [np.log(max(float(init_scale), 1e-6))],
        device=device,
        dtype=dtype,
        requires_grad=optimize_scale,
    )
    optim_params = [delta_axis, delta_t]
    if optimize_scale:
        optim_params.append(log_scale)
    optimizer = torch.optim.Adam(optim_params, lr=lr)

    if optimize_scale:
        local_min_scale = max(min_scale, init_scale_float * (1.0 - dr_scale_range_ratio))
        local_max_scale = min(max_scale, init_scale_float * (1.0 + dr_scale_range_ratio))
    else:
        local_min_scale = min_scale
        local_max_scale = max_scale

    h, w = target_mask_np.shape
    fx, fy = float(intrinsics_np[0, 0]), float(intrinsics_np[1, 1])
    cx, cy = float(intrinsics_np[0, 2]), float(intrinsics_np[1, 2])

    cameras = PerspectiveCameras(
        focal_length=torch.tensor([[fx, fy]], device=device, dtype=dtype),
        principal_point=torch.tensor([[cx, cy]], device=device, dtype=dtype),
        in_ndc=False,
        image_size=torch.tensor([[h, w]], device=device),
        R=torch.eye(3, device=device, dtype=dtype).unsqueeze(0),
        T=torch.zeros(1, 3, device=device, dtype=dtype),
        device=device,
    )
    raster_settings = RasterizationSettings(
        image_size=(h, w),
        blur_radius=1e-5,
        faces_per_pixel=30,
        bin_size=0,
    )
    renderer = MeshRenderer(
        rasterizer=MeshRasterizer(cameras=cameras, raster_settings=raster_settings),
        shader=SoftSilhouetteShader(blend_params=BlendParams(sigma=1e-4, gamma=1e-4)),
    )

    target_mask = torch.tensor(target_mask_np.astype(np.float32), device=device, dtype=dtype)

    for _ in range(iters):
        optimizer.zero_grad()

        d_r = axis_angle_to_matrix(delta_axis)[0]
        r_cur = d_r @ init_r
        t_cur = init_t + delta_t[0]
        scale_cur = torch.exp(log_scale)[0]
        if optimize_scale:
            scale_cur = torch.clamp(scale_cur, min=local_min_scale, max=local_max_scale)

        transformed_source = (source_points * scale_cur) @ r_cur.T + t_cur[None, :]
        dists = knn_points(
            transformed_source.unsqueeze(0),
            target_points.unsqueeze(0),
            K=1,
        ).dists
        icp_loss = torch.sqrt(dists + 1e-12).mean()

        posed_vertices = (mesh_vertices * scale_cur) @ r_cur.T + t_cur[None, :]
        if not disable_mesh_yz_flip:
            posed_vertices = posed_vertices.clone()
            posed_vertices[:, 1] = -posed_vertices[:, 1]
            posed_vertices[:, 2] = -posed_vertices[:, 2]

        mesh_batch = Meshes(verts=[posed_vertices], faces=[mesh_faces])
        silhouette = renderer(mesh_batch)[0, ..., 3]
        mask_loss = torch.nn.functional.l1_loss(silhouette, target_mask)

        total_loss = icp_weight * icp_loss + mask_weight * mask_loss
        if optimize_scale and dr_scale_prior_weight > 0:
            scale_prior_loss = (log_scale[0] - init_log_scale) ** 2
            total_loss = total_loss + dr_scale_prior_weight * scale_prior_loss
        total_loss.backward()
        optimizer.step()

    with torch.no_grad():
        d_r = axis_angle_to_matrix(delta_axis)[0]
        r_final = d_r @ init_r
        t_final = init_t + delta_t[0]
        scale_final = torch.exp(log_scale)[0]
        if optimize_scale:
            scale_final = torch.clamp(scale_final, min=local_min_scale, max=local_max_scale)

    return (
        r_final.detach().cpu().numpy().astype(np.float64),
        t_final.detach().cpu().numpy().astype(np.float64),
        float(scale_final.detach().cpu().item()),
    )


def _estimate_first_frame_scale(source_points: np.ndarray, target_points: np.ndarray, init_scale: float) -> float:
    if source_points.shape[0] < 20 or target_points.shape[0] < 20:
        return float(init_scale)

    src_centered = source_points - source_points.mean(axis=0, keepdims=True)
    tgt_centered = target_points - target_points.mean(axis=0, keepdims=True)
    src_norm = np.linalg.norm(src_centered, axis=1)
    tgt_norm = np.linalg.norm(tgt_centered, axis=1)

    src_med = float(np.median(src_norm))
    tgt_med = float(np.median(tgt_norm))
    if src_med <= 1e-8:
        return float(init_scale)
    return tgt_med / src_med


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

    mesh_path = Path(args.mesh_path).expanduser().resolve()
    depth_dir = Path(args.depth_dir).expanduser().resolve()
    mask_dir = Path(args.mask_dir).expanduser().resolve()
    frames_dir = Path(args.frames_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()

    if not mesh_path.exists():
        raise FileNotFoundError(f"--mesh-path does not exist: {mesh_path}")
    if not depth_dir.exists():
        raise FileNotFoundError(f"--depth-dir does not exist: {depth_dir}")
    if not mask_dir.exists():
        raise FileNotFoundError(f"--mask-dir does not exist: {mask_dir}")
    if not frames_dir.exists():
        raise FileNotFoundError(f"--frames-dir does not exist: {frames_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    preview_dir = output_dir / "preview_frames"
    preview_dir.mkdir(parents=True, exist_ok=True)
    for stale_frame in preview_dir.glob("frame_*.png"):
        stale_frame.unlink()

    depth_paths = _list_depth_paths(depth_dir)
    if args.max_frames > 0:
        depth_paths = depth_paths[: args.max_frames]

    mesh = trimesh.load_mesh(str(mesh_path), process=False)
    if not isinstance(mesh, trimesh.Trimesh):
        raise TypeError(f"Expected a single mesh in {mesh_path}, got {type(mesh)}")

    rng = np.random.default_rng(0)
    sampled_points = mesh.sample(args.mesh_sample_points)
    if isinstance(sampled_points, tuple):
        sampled_points = sampled_points[0]
    source_points = np.asarray(sampled_points, dtype=np.float64)
    mesh_vertices = np.asarray(mesh.vertices, dtype=np.float64)
    mesh_faces = np.asarray(mesh.faces, dtype=np.int32)
    mesh_edges = _build_edges(np.asarray(mesh.faces, dtype=np.int32), args.edge_sample)
    posed_meshes_dir = output_dir / "posed_meshes"

    frame_indices: list[int] = []
    translations: list[np.ndarray] = []
    quaternions: list[np.ndarray] = []
    valids: list[bool] = []
    rmses: list[float] = []
    inliers_list: list[int] = []

    r_prev = np.eye(3, dtype=np.float64)
    t_prev = np.zeros(3, dtype=np.float64)
    have_pose = False
    depth_to_mesh_scale = float(args.initial_scale)

    for seq_idx, depth_path in enumerate(tqdm(depth_paths, desc="aligning mesh")):
        frame_idx = _parse_frame_idx(depth_path)
        points, intrinsics, mask_cleaned = _load_frame_depth(depth_path)

        shape_hw = (int(points.shape[0]), int(points.shape[1]))
        mask = _load_mask(mask_dir, frame_idx, args.object_id, shape_hw)
        frame_path = _find_frame_image(frames_dir, frame_idx)

        valid_depth = np.isfinite(points[..., 2])
        if mask_cleaned is not None:
            valid_depth = valid_depth & mask_cleaned
        if mask is not None:
            valid_depth = valid_depth & mask

        points_mesh_coords = _convert_depth_to_mesh_coords(points, args.disable_mesh_yz_flip)
        target_points = points_mesh_coords[valid_depth]
        if target_points.size > 0:
            target_points = _sample_points(target_points, args.target_max_points, rng)

        if args.optimize_scale_first_frame and not have_pose and target_points.shape[0] >= 50:
            estimated_scale = _estimate_first_frame_scale(source_points, target_points, depth_to_mesh_scale)
            depth_to_mesh_scale = float(np.clip(estimated_scale, args.min_scale, args.max_scale))

        source_points_scaled = source_points * depth_to_mesh_scale

        r_cur = r_prev.copy() if have_pose else np.eye(3, dtype=np.float64)
        t_cur = t_prev.copy() if have_pose else np.zeros(3, dtype=np.float64)
        rmse = np.inf
        inlier_count = 0

        ok = target_points.shape[0] >= 50
        if ok:
            init_r = r_prev if have_pose else np.eye(3, dtype=np.float64)
            if have_pose:
                init_t = t_prev
            else:
                init_t = target_points.mean(axis=0) - (source_points_scaled @ init_r.T).mean(axis=0)
            r_cur, t_cur, rmse, inlier_count = _icp_rigid(
                source_points_scaled,
                target_points,
                init_r,
                init_t,
                max_iters=args.icp_iters,
                max_corr_dist=args.max_correspondence_distance,
            )
            if inlier_count < 20 or not np.isfinite(rmse):
                ok = False
            else:
                if mask is not None and args.dr_iters > 0:
                    r_cur, t_cur, depth_to_mesh_scale = _refine_pose_with_diff_render(
                        mesh_vertices_np=mesh_vertices,
                        mesh_faces_np=mesh_faces,
                        source_points_np=source_points,
                        target_points_np=target_points,
                        intrinsics_np=intrinsics,
                        target_mask_np=mask,
                        init_r_np=r_cur,
                        init_t_np=t_cur,
                        init_scale=depth_to_mesh_scale,
                        optimize_scale=(args.optimize_scale_first_frame and not have_pose),
                        min_scale=args.min_scale,
                        max_scale=args.max_scale,
                        disable_mesh_yz_flip=args.disable_mesh_yz_flip,
                        iters=args.dr_iters,
                        lr=args.dr_lr,
                        icp_weight=args.dr_icp_weight,
                        mask_weight=args.dr_mask_weight,
                        dr_scale_prior_weight=args.dr_scale_prior_weight,
                        dr_scale_range_ratio=args.dr_scale_range_ratio,
                        dr_max_target_points=args.dr_max_target_points,
                        dr_max_source_points=args.dr_max_source_points,
                    )

                r_prev = r_cur
                t_prev = t_cur
                have_pose = True

        if not ok:
            if not have_pose:
                r_cur = np.eye(3, dtype=np.float64)
                t_cur = np.zeros(3, dtype=np.float64)
            else:
                r_cur = r_prev.copy()
                t_cur = t_prev.copy()
            rmse = np.inf
            inlier_count = 0

        quat_wxyz = _rotation_to_quat_wxyz(r_cur)

        frame_indices.append(frame_idx)
        translations.append(t_cur.astype(np.float32))
        quaternions.append(quat_wxyz.astype(np.float32))
        valids.append(bool(ok))
        rmses.append(float(rmse))
        inliers_list.append(int(inlier_count))

        if frame_path is not None:
            frame_bgr = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
            if frame_bgr is not None:
                posed_vertices_mesh = ((mesh_vertices * depth_to_mesh_scale) @ r_cur.T) + t_cur[None, :]
                posed_vertices_depth = _convert_mesh_to_depth_coords(posed_vertices_mesh, args.disable_mesh_yz_flip)
                overlay = _draw_mesh_overlay(
                    frame_bgr,
                    posed_vertices_depth,
                    mesh_edges,
                    np.eye(3, dtype=np.float64),
                    np.zeros(3, dtype=np.float64),
                    intrinsics,
                )
                cv2.putText(
                    overlay,
                    (
                        f"frame={frame_idx:06d} inliers={inlier_count} rmse={rmse:.4f} scale={depth_to_mesh_scale:.4f}"
                        if np.isfinite(rmse)
                        else f"frame={frame_idx:06d} invalid scale={depth_to_mesh_scale:.4f}"
                    ),
                    (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                    lineType=cv2.LINE_AA,
                )
                cv2.imwrite(str(preview_dir / f"frame_{seq_idx:06d}.png"), overlay)

        if not args.no_posed_meshes:
            posed_vertices = ((mesh_vertices * depth_to_mesh_scale) @ r_cur.T) + t_cur[None, :]
            _export_posed_mesh(
                mesh,
                posed_vertices,
                posed_meshes_dir / f"frame_{frame_idx:06d}.ply",
            )

    pose_npz_path = output_dir / "object_poses.npz"
    mesh_to_depth_scale = float(depth_to_mesh_scale)
    depth_to_mesh_scale = float(1.0 / max(mesh_to_depth_scale, 1e-8))
    np.savez_compressed(
        pose_npz_path,
        frame_indices=np.asarray(frame_indices, dtype=np.int32),
        translation=np.asarray(translations, dtype=np.float32),
        quaternion_wxyz=np.asarray(quaternions, dtype=np.float32),
        valid=np.asarray(valids, dtype=bool),
        rmse=np.asarray(rmses, dtype=np.float32),
        inlier_count=np.asarray(inliers_list, dtype=np.int32),
        depth_to_mesh_scale=np.asarray(depth_to_mesh_scale, dtype=np.float32),
        mesh_to_depth_scale=np.asarray(mesh_to_depth_scale, dtype=np.float32),
        scale_per_frame=np.full(len(frame_indices), depth_to_mesh_scale, dtype=np.float32),
        scale_per_frame_mesh_to_depth=np.full(len(frame_indices), mesh_to_depth_scale, dtype=np.float32),
    )

    print(f"Saved poses to: {pose_npz_path}")
    print(f"Saved preview frames to: {preview_dir}")
    if not args.no_posed_meshes:
        print(f"Saved posed meshes to: {posed_meshes_dir}")

    if not args.no_preview_mp4:
        preview_mp4 = output_dir / "mesh_overlay.mp4"
        _export_preview_video(preview_dir, preview_mp4, fps=args.preview_fps)
        print(f"Saved preview video to: {preview_mp4}")


if __name__ == "__main__":
    main()
