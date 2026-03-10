from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import torch
import trimesh
from tqdm import tqdm

try:
    from .diff_renderer import DifferentiableMeshRenderer
except ImportError:
    from align_object.diff_renderer import DifferentiableMeshRenderer


IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
DEPTH_EXTS = IMAGE_EXTS + (".npz",)


@dataclass
class FrameData:
    frame_id: str
    rgb: np.ndarray
    mask: np.ndarray
    depth: np.ndarray
    points_cam: np.ndarray
    K: np.ndarray


@dataclass
class CameraSpec:
    K: np.ndarray


_REGEX_FRAME_ID = re.compile(r"(frame_)?(\d+)(_obj_\d+)?$")


def _scan_image_files(directory: Path) -> dict[str, Path]:
    files = {}
    for p in sorted(directory.iterdir()):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            match = _REGEX_FRAME_ID.match(p.stem)
            assert match is not None, f"{p.stem} 不符合 frame_id 命名规范"
            files[int(match.group(2))] = p
    return files


def _scan_depth_files(directory: Path) -> dict[str, Path]:
    files = {}
    for p in sorted(directory.iterdir()):
        if p.is_file() and p.suffix.lower() in DEPTH_EXTS:
            match = _REGEX_FRAME_ID.match(p.stem)
            assert match is not None, f"{p.stem} 不符合 frame_id 命名规范"
            files[int(match.group(2))] = p
    return files


def collect_aligned_frames(rgb_dir: Path, mask_dir: Path, depth_dir: Path) -> list[tuple[str, Path, Path, Path]]:
    rgb = _scan_image_files(rgb_dir)
    mask = _scan_image_files(mask_dir)
    depth = _scan_depth_files(depth_dir)
    common = sorted(set(rgb.keys()) & set(mask.keys()) & set(depth.keys()))
    if not common:
        raise FileNotFoundError("没有找到三者都存在的帧（rgb/mask/depth stem 交集为空）")
    return [(k, rgb[k], mask[k], depth[k]) for k in common]


def _denormalize_intrinsics(norm_K: np.ndarray, height: int, width: int) -> np.ndarray:
    k = np.asarray(norm_K, dtype=np.float64).reshape(3, 3)
    fx = float(k[0, 0]) * float(width)
    fy = float(k[1, 1]) * float(height)
    cx = float(k[0, 2]) * float(width)
    cy = float(k[1, 2]) * float(height)
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)


def _load_depth_and_intrinsics(depth_path: Path) -> tuple[np.ndarray, np.ndarray | None, float]:
    suffix = depth_path.suffix.lower()
    if suffix == ".npz":
        data = np.load(str(depth_path))
        if "depth" not in data:
            raise KeyError(f"{depth_path} 中没有 `depth` 键")
        depth = np.asarray(data["depth"], dtype=np.float32)

        K = None
        if "intrinsics_denormalized" in data:
            K = np.asarray(data["intrinsics_denormalized"], dtype=np.float64).reshape(3, 3)
        elif "intrinsics" in data:
            K = _denormalize_intrinsics(np.asarray(data["intrinsics"], dtype=np.float64), depth.shape[0], depth.shape[1])

        return depth, K, 1.0

    depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
    if depth is None:
        raise FileNotFoundError(f"无法读取depth: {depth_path}")
    return depth.astype(np.float32), None, -1.0


def depth_mask_to_points(depth: np.ndarray, mask: np.ndarray, K: np.ndarray, depth_scale: float) -> np.ndarray:
    d = depth.astype(np.float32) * float(depth_scale)
    valid = (mask > 0) & np.isfinite(d) & (d > 1e-6)
    vs, us = np.where(valid)
    if len(vs) == 0:
        return np.zeros((0, 3), dtype=np.float32)
    z = d[vs, us]
    x = (us.astype(np.float32) - float(K[0, 2])) * z / float(K[0, 0])
    y = (vs.astype(np.float32) - float(K[1, 2])) * z / float(K[1, 1])
    return np.stack([x, y, z], axis=-1).astype(np.float32)


def load_frames(
    rgb_dir: Path,
    mask_dir: Path,
    depth_dir: Path,
    K_default: np.ndarray | None,
    depth_scale: float,
    max_frames: int | None,
) -> list[FrameData]:
    aligned = collect_aligned_frames(rgb_dir, mask_dir, depth_dir)
    if max_frames is not None and max_frames > 0:
        aligned = aligned[: int(max_frames)]

    frames: list[FrameData] = []
    for frame_id, rgb_p, mask_p, depth_p in aligned:
        rgb = cv2.imread(str(rgb_p), cv2.IMREAD_COLOR)
        if rgb is None:
            raise FileNotFoundError(f"无法读取RGB: {rgb_p}")
        rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)

        mask = cv2.imread(str(mask_p), cv2.IMREAD_UNCHANGED)
        if mask is None:
            raise FileNotFoundError(f"无法读取mask: {mask_p}")
        if mask.ndim == 3:
            mask = mask[..., 0]
        mask = (mask > 0).astype(np.uint8)

        depth, K_npz, depth_scale_npz = _load_depth_and_intrinsics(depth_p)

        if rgb.shape[:2] != mask.shape[:2] or rgb.shape[:2] != depth.shape[:2]:
            raise ValueError(f"尺寸不一致: {frame_id}, rgb={rgb.shape}, mask={mask.shape}, depth={depth.shape}")

        K_frame = K_npz if K_npz is not None else K_default
        if K_frame is None:
            raise ValueError(
                "未检测到 depth npz 内参，且未提供外部内参。"
                "若使用 get_video_depths 导出的 npz，请确认其中包含 intrinsics_denormalized 或 intrinsics。"
            )

        this_depth_scale = 1.0 if depth_scale_npz > 0 else float(depth_scale)
        pts = depth_mask_to_points(depth, mask, K_frame, depth_scale=this_depth_scale)
        pts[..., 1] *= -1
        pts[..., 2] *= -1
        frames.append(
            FrameData(
                frame_id=frame_id,
                rgb=rgb,
                mask=mask,
                depth=depth,
                points_cam=pts,
                K=np.asarray(K_frame, dtype=np.float64).reshape(3, 3),
            )
        )
    return frames


def load_mesh(mesh_path: Path) -> trimesh.Trimesh:
    mesh = trimesh.load(str(mesh_path), force="mesh", process=False)
    if not isinstance(mesh, trimesh.Trimesh):
        raise TypeError(f"mesh 不是 Trimesh: {type(mesh)}")
    if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        raise ValueError(f"mesh 为空: {mesh_path}")
    return mesh


def parse_camera(
    intrinsics_json: Path | None,
    fx: float | None,
    fy: float | None,
    cx: float | None,
    cy: float | None,
) -> CameraSpec:
    if intrinsics_json is not None:
        data = json.loads(intrinsics_json.read_text(encoding="utf-8"))
        if "K" in data:
            K = np.asarray(data["K"], dtype=np.float64).reshape(3, 3)
        elif all(k in data for k in ("fx", "fy", "cx", "cy")):
            K = np.array(
                [[data["fx"], 0.0, data["cx"]], [0.0, data["fy"], data["cy"]], [0.0, 0.0, 1.0]],
                dtype=np.float64,
            )
        else:
            raise ValueError("intrinsics json 需包含 K 或 fx/fy/cx/cy")
        return CameraSpec(K=K)

    if None in (fx, fy, cx, cy):
        raise ValueError("未提供 intrinsics_json 时，必须给出 fx/fy/cx/cy")

    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    return CameraSpec(K=K)


def save_overlay(path: Path, rgb_u8: np.ndarray, render_rgb01: np.ndarray, render_alpha01: np.ndarray) -> None:
    alpha = np.clip(render_alpha01[..., None], 0.0, 1.0)
    base = rgb_u8.astype(np.float32) / 255.0
    overlay = 0.65 * base + 0.35 * render_rgb01
    out = overlay * alpha + base * (1.0 - alpha)
    out_u8 = (np.clip(out, 0.0, 1.0) * 255.0).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(out_u8, cv2.COLOR_RGB2BGR))


def save_pose_json(path: Path, scale: float, poses: Iterable[dict]) -> None:
    payload = {"scale": float(scale), "poses": list(poses)}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def images_to_video(
    output_video_path: Path,
    fps: float,
    image_dir: Path,
    image_name_pattern: str = "*.png",
    codec: str = "libx264",
) -> Path:
    image_dir = image_dir.expanduser().resolve()
    output_video_path = output_video_path.expanduser().resolve()

    if not image_dir.exists() or not image_dir.is_dir():
        raise FileNotFoundError(f"图片目录不存在: {image_dir}")

    image_paths = [p for p in image_dir.glob(image_name_pattern) if p.is_file()]
    if not image_paths:
        raise FileNotFoundError(f"未匹配到图片: dir={image_dir}, pattern={image_name_pattern}")

    output_video_path.parent.mkdir(parents=True, exist_ok=True)
    input_pattern = str((image_dir / image_name_pattern).resolve())

    cmd = [
        "ffmpeg",
        "-y",
        "-framerate",
        str(float(fps)),
        "-pattern_type",
        "glob",
        "-i",
        input_pattern,
        "-c:v",
        codec,
        "-pix_fmt",
        "yuv420p",
        str(output_video_path),
    ]

    try:
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    except FileNotFoundError as e:
        raise RuntimeError("未找到 ffmpeg，请先安装 ffmpeg 并确保在 PATH 中可用") from e
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"ffmpeg 生成视频失败: {e.stderr}") from e

    return output_video_path


def render_points_debug(
    frames: list[FrameData],
    output_dir: Path,
    max_points_per_frame: int = 60000,
    device: str = "cuda",
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    ply_dir = output_dir / "ply"
    ply_dir.mkdir(parents=True, exist_ok=True)

    if not frames:
        return {
            "mode": "debug_points",
            "num_frames": 0,
            "written": 0,
            "compare_dir": str(output_dir.resolve()),
        }

    dev = torch.device("cuda" if device == "cuda" and torch.cuda.is_available() else "cpu")
    renderer_cache: dict[tuple[int, int], DifferentiableMeshRenderer] = {}

    written = 0
    ply_written = 0
    for frame in tqdm(frames, desc="Rendering points"):
        h, w = frame.rgb.shape[:2]
        key = (h, w)
        if key not in renderer_cache:
            renderer_cache[key] = DifferentiableMeshRenderer(image_h=h, image_w=w, device=dev)
        renderer = renderer_cache[key]

        points = frame.points_cam

        if points.shape[0] > 0:
            try:
                frame_stem = f"{int(frame.frame_id):06d}"
            except (ValueError, TypeError):
                frame_stem = str(frame.frame_id)
            trimesh.PointCloud(vertices=points.astype(np.float32)).export(str(ply_dir / f"{frame_stem}.ply"))
            ply_written += 1

        if points.shape[0] > max_points_per_frame:
            sel = np.random.choice(points.shape[0], size=max_points_per_frame, replace=False)
            points = points[sel]

        canvas = np.zeros((h, w, 3), dtype=np.uint8)
        if points.shape[0] > 0:
            points_t = torch.from_numpy(points.astype(np.float32)).to(dev)

            z = points_t[:, 2]
            z_min = torch.quantile(z, 0.05)
            z_max = torch.quantile(z, 0.95)
            z_den = torch.clamp(z_max - z_min, min=1e-6)
            t = torch.clamp((z - z_min) / z_den, 0.0, 1.0)
            point_colors = torch.stack(
                [
                    t,
                    1.0 - torch.abs(2.0 * t - 1.0),
                    1.0 - t,
                ],
                dim=-1,
            )

            K_t = torch.from_numpy(frame.K.astype(np.float32)).to(dev)
            with torch.no_grad():
                render = renderer.render_points(points_cam=points_t, K=K_t, point_features_rgb=point_colors)
            canvas = (render.rgb.clamp(0.0, 1.0).cpu().numpy() * 255.0).astype(np.uint8)

        compare = np.concatenate([frame.rgb, canvas], axis=1)
        cv2.imwrite(str(output_dir / f"{frame.frame_id:06d}.png"), cv2.cvtColor(compare, cv2.COLOR_RGB2BGR))
        written += 1

    video_path = images_to_video(
        output_video_path=output_dir.with_suffix(".mp4"),
        fps=30,
        image_dir=output_dir,
    )

    summary = {
        "mode": "debug_points",
        "device": str(dev),
        "num_frames": len(frames),
        "written": written,
        "compare_dir": str(output_dir.resolve()),
        "compare_video": str(video_path.resolve()),
        "points_ply_dir": str(ply_dir.resolve()),
        "points_ply_written": ply_written,
    }
    return summary
