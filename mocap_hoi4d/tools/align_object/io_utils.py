from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import trimesh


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


def render_points_debug(
    frames: list[FrameData],
    output_dir: Path,
    max_points_per_frame: int = 60000,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)

    written = 0
    for frame in frames:
        h, w = frame.rgb.shape[:2]
        points = frame.points_cam
        if points.shape[0] == 0:
            canvas = np.zeros((h, w, 3), dtype=np.uint8)
            compare = np.concatenate([frame.rgb, canvas], axis=1)
            cv2.imwrite(str(output_dir / f"{frame.frame_id}.png"), cv2.cvtColor(compare, cv2.COLOR_RGB2BGR))
            written += 1
            continue

        if points.shape[0] > max_points_per_frame:
            sel = np.random.choice(points.shape[0], size=max_points_per_frame, replace=False)
            points = points[sel]

        z = points[:, 2]
        valid_z = z > 1e-6
        points = points[valid_z]
        if points.shape[0] == 0:
            canvas = np.zeros((h, w, 3), dtype=np.uint8)
            compare = np.concatenate([frame.rgb, canvas], axis=1)
            cv2.imwrite(str(output_dir / f"{frame.frame_id}.png"), cv2.cvtColor(compare, cv2.COLOR_RGB2BGR))
            written += 1
            continue

        proj = (frame.K @ points.T).T
        us = np.round(proj[:, 0] / proj[:, 2]).astype(np.int32)
        vs = np.round(proj[:, 1] / proj[:, 2]).astype(np.int32)

        in_img = (us >= 0) & (us < w) & (vs >= 0) & (vs < h)
        us = us[in_img]
        vs = vs[in_img]
        zs = points[in_img, 2]

        canvas = np.zeros((h, w, 3), dtype=np.uint8)
        if zs.shape[0] > 0:
            z_min = float(np.percentile(zs, 5))
            z_max = float(np.percentile(zs, 95))
            z_den = max(z_max - z_min, 1e-6)
            t = np.clip((zs - z_min) / z_den, 0.0, 1.0)
            r = (255.0 * t).astype(np.uint8)
            g = (255.0 * (1.0 - np.abs(2.0 * t - 1.0))).astype(np.uint8)
            b = (255.0 * (1.0 - t)).astype(np.uint8)
            canvas[vs, us] = np.stack([r, g, b], axis=-1)

        compare = np.concatenate([frame.rgb, canvas], axis=1)
        cv2.imwrite(str(output_dir / f"{frame.frame_id}.png"), cv2.cvtColor(compare, cv2.COLOR_RGB2BGR))
        written += 1

    summary = {
        "mode": "debug_points",
        "num_frames": len(frames),
        "written": written,
        "compare_dir": str(output_dir.resolve()),
    }
    return summary
