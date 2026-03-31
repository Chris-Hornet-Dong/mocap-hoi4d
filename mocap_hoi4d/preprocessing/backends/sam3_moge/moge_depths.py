"""MoGe-2 monocular depth estimation.

Migrated from ``_legacy/tools/get_video_depths.py`` (``moge2_infer.py``).
"""

from __future__ import annotations

import os
from typing import Any

import cv2
import numpy as np
import torch
import utils3d
from plyfile import PlyData, PlyElement
from tqdm import tqdm


class MoGe2Inference:
    """Wrapper around the MoGe-2 depth model for per-frame inference."""

    def __init__(
        self,
        path: str = "Ruicheng/moge-2-vitl-normal",
        device: str = "cuda",
        threshold: float = 0.04,
    ):
        if os.path.isdir(path):
            ckpt_path = os.path.join(path, "model.pt")
            assert os.path.exists(ckpt_path), f"Failed to find 'model.pt' in '{path}'"

        self.device = device
        self.model = self._load_model(device=device, path=path)
        self.model.eval()
        self.threshold = threshold

    @staticmethod
    def _load_model(path: str, device: Any):
        try:
            from moge.model.v2 import MoGeModel
        except ModuleNotFoundError:
            from moge.model.v1 import MoGeModel
        return MoGeModel.from_pretrained(path).to(device)

    def process_image(self, img: torch.Tensor, fov_x: float | None = None) -> dict:
        assert img.ndim == 3 and img.shape[-1] == 3
        H, W, _ = img.shape
        if img.dtype == torch.uint8:
            img = img.to(dtype=torch.float32) / 255.0
        else:
            assert img.dtype == torch.float32
        img = img.permute(2, 0, 1).to(self.device)

        data = self.model.infer(img, fov_x=fov_x)

        # Clean depth map
        depth, mask = data["depth"].cpu().numpy(), data["mask"].cpu().numpy()
        mask_cleaned = mask & ~utils3d.np.depth_map_edge(depth, rtol=self.threshold)
        data["mask_cleaned"] = torch.from_numpy(mask_cleaned).to(torch.bool)

        _fov_x, _fov_y = utils3d.np.intrinsics_to_fov(data["intrinsics"].cpu().numpy())
        data["fov_x"] = torch.tensor(np.rad2deg(_fov_x), dtype=torch.float32)
        data["fov_y"] = torch.tensor(np.rad2deg(_fov_y), dtype=torch.float32)

        intrinsics = _denormalize_intrinsics(data["intrinsics"].cpu().numpy(), H, W)
        v_focal = intrinsics[1, 1]
        intrinsics[0, 0] = v_focal
        data["intrinsics_denormalized"] = intrinsics

        data["input_image"] = img.permute(1, 2, 0)
        return data

    def get_video_depths(
        self,
        video_path: str,
        output_dir: str,
        progress: bool = True,
        consistent_fov: bool = True,
    ) -> None:
        """Process an entire video and save per-frame depth ``.npz`` files."""
        os.makedirs(output_dir, exist_ok=True)

        reader = cv2.VideoCapture(video_path)
        iframe = 0
        frame_count = int(reader.get(cv2.CAP_PROP_FRAME_COUNT))
        pbar = tqdm(total=frame_count, desc="[moge2] processing video") if progress else None
        fov_x = None

        while True:
            ret, frame = reader.read()
            if not ret:
                break
            img = torch.tensor(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            data = self.process_image(img, fov_x=fov_x)

            if consistent_fov and fov_x is None:
                fov_x = data["fov_x"].item()

            out_npz = os.path.join(output_dir, f"frame_{iframe:06d}.npz")
            arrays = {k: v.cpu().numpy() for k, v in data.items()}
            np.savez_compressed(out_npz, **arrays)

            # Save per-frame intrinsics as a separate txt (3×3 matrix)
            K = arrays["intrinsics_denormalized"].reshape(3, 3)
            out_txt = os.path.join(output_dir, f"frame_{iframe:06d}_K.txt")
            np.savetxt(out_txt, K, fmt="%.10f")

            iframe += 1
            if pbar is not None:
                pbar.set_description(f"fov_x: {data['fov_x'].item()}")
                pbar.update(1)

        if pbar is not None:
            pbar.close()


def _denormalize_intrinsics(norm_K, height: int, width: int):
    fx_abs = norm_K[0][0] * width
    fy_abs = norm_K[1][1] * height
    cx_abs = norm_K[0][2] * width
    cy_abs = norm_K[1][2] * height

    abs_K = torch.tensor(
        [[fx_abs, 0, cx_abs], [0.0, fy_abs, cy_abs], [0.0, 0.0, 1.0]]
    )
    return abs_K


def save_points_as_ply(
    ply_path: str,
    points: torch.Tensor,
    colors: torch.Tensor | None,
    mask: torch.Tensor | None,
) -> None:
    """Save point cloud as PLY file."""
    points_np = points.detach().cpu().numpy()

    if colors is None:
        colors_np = None
    elif colors.dtype == torch.float32:
        colors_np = (colors.detach().cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
    elif colors.dtype == torch.uint8:
        colors_np = colors.detach().cpu().numpy()
    else:
        raise TypeError(f"Unknown colors dtype: {colors.dtype}")

    if mask is None:
        valid_points = points_np.reshape(-1, 3)
        valid_colors = colors_np.reshape(-1, 3) if colors_np is not None else None
    else:
        mask_np = mask.detach().cpu().numpy().astype(bool)
        valid_points = points_np[mask_np]
        valid_colors = colors_np[mask_np] if colors_np is not None else None

    vertex_dtype = np.dtype(
        [("x", "f4"), ("y", "f4"), ("z", "f4")]
        + ([("red", "u1"), ("green", "u1"), ("blue", "u1")] if valid_colors is not None else [])
    )
    vertices = np.empty(valid_points.shape[0], dtype=vertex_dtype)
    vertices["x"] = valid_points[:, 0]
    vertices["y"] = valid_points[:, 1]
    vertices["z"] = valid_points[:, 2]
    if valid_colors is not None:
        vertices["red"] = valid_colors[:, 0]
        vertices["green"] = valid_colors[:, 1]
        vertices["blue"] = valid_colors[:, 2]

    vertex_element = PlyElement.describe(vertices, "vertex")
    PlyData([vertex_element], text=False).write(ply_path)
