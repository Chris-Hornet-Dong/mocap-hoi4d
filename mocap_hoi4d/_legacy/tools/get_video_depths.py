import os
from typing import Any

import cv2
import torch
import numpy as np
import utils3d
from plyfile import PlyData, PlyElement
from tqdm import tqdm


class MoGe2Inference:

    def __init__(self, path: str = "Ruicheng/moge-2-vitl-normal", device="cuda", threshold=0.04):
        if os.path.isdir(path):
            ckpt_path = os.path.join(path, "model.pt")
            assert os.path.exists(ckpt_path), f"Failed to find 'model.pt' in '{path}'"

        self.device = device
        self.model = _load_moge(device=device, path=path)
        self.model.eval()  # Make sure in eval mode.
        self.threshold = threshold

    def process_image(self, img: torch.Tensor, fov_x: float | None = None):
        # We expect the image to be RGB already
        assert img.ndim == 3 and img.shape[-1] == 3, f"Input img must be (H, W, 3), but {img.shape} is found."
        H, W, _ = img.shape
        if img.dtype == torch.uint8:
            img = img.to(dtype=torch.float32) / 255.0
        else:
            assert img.dtype == torch.float32, f"Input img dtype is unknown: {img.dtype}"
        img = img.permute(2, 0, 1)  # (H, W, 3) -> (3, H, W)
        img = img.to(self.device)

        # Infer w/ MoGe2
        data = self.model.infer(img, fov_x=fov_x)

        # clean depth map.
        depth, mask = data['depth'].cpu().numpy(), data['mask'].cpu().numpy()
        mask_cleaned = mask & ~utils3d.np.depth_map_edge(depth, rtol=self.threshold)
        data["mask_cleaned"] = torch.from_numpy(mask_cleaned).to(torch.bool)

        # Get fov_x, fov_y in degerees.
        _fov_x, _fov_y = utils3d.np.intrinsics_to_fov(data["intrinsics"].cpu().numpy())
        _fov_x, _fov_y = np.rad2deg(_fov_x), np.rad2deg(_fov_y)
        data["fov_x"] = torch.tensor(_fov_x, dtype=torch.float32)
        data["fov_y"] = torch.tensor(_fov_y, dtype=torch.float32)

        # De-normalize intrinsics
        intrinsics = denormalize_f(data["intrinsics"].cpu().numpy(), H, W)
        # override hfov with v_focal
        v_focal = intrinsics[1, 1]
        intrinsics[0, 0] = v_focal
        data["intrinsics_denormalized"] = intrinsics

        data["input_image"] = img.permute(1, 2, 0)  # (3, H, W) -> (H, W, 3)
        return data

    def save_points_as_ply(self, data: dict, ply_path: str):
        save_points_as_ply(
            ply_path=ply_path,
            points=data["points"],
            colors=data["input_image"],
            mask=data["mask_cleaned"],
        )

    def get_video_depths(self, video_path: str, output_dir: str, progress: bool = True, consistent_fov: bool = True):
        os.makedirs(output_dir, exist_ok=True)

        # Create a video reader.
        reader = cv2.VideoCapture(video_path)

        # Initialize frame index and progress bar.
        iframe = 0
        frame_count = int(reader.get(cv2.CAP_PROP_FRAME_COUNT))
        pbar = tqdm(total=frame_count, desc="[moge2] processing video") if progress else None
        fov_x = None

        # Process each frame in the video.
        while True:
            ret, frame = reader.read()
            if not ret:
                break
            img = torch.tensor(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

            # Process the image.
            data = self.process_image(img, fov_x=fov_x)

            # When using consistent_fov, we use the fov_x from the first frame for all subsequent frames.
            # This is based on the assumption that the camera intrinsics do not change throughout the video.
            # If fov_x is None (i.e., this is the first frame), we set it to the fov_x obtained from the intrinsics.
            if consistent_fov and fov_x is None:
                fov_x = data["fov_x"].item()

            # Save the results.
            out_npz = os.path.join(output_dir, f"frame_{iframe:06d}.npz")
            np.savez_compressed(out_npz, **{k: v.cpu().numpy() for k, v in data.items()})

            # Next frame.
            iframe += 1
            if pbar is not None:
                pbar.set_description(f"fov_x: {data['fov_x'].item()}")
                pbar.update(1)

        if pbar is not None:
            pbar.close()


def _load_moge(path: str, device: Any):
    from moge.model.v2 import MoGeModel

    moge_model = MoGeModel.from_pretrained(path).to(device)
    return moge_model


def run_moge(model, input_image, device):
    # We expect the image to be RGB already
    H, W, _ = input_image.shape
    input_image = torch.tensor(
        input_image / 255, dtype=torch.float32, device=device
    ).permute(2, 0, 1)

    # Infer w/ MoGe2
    moge_data = model.infer(input_image)

    # get intrinsics
    intrinsics = denormalize_f(moge_data["intrinsics"].cpu().numpy(), H, W)
    v_focal = intrinsics[1, 1]

    # override hfov with v_focal
    intrinsics[0, 0] = v_focal
    # add batch dim
    cam_intrinsics = intrinsics[None]

    return cam_intrinsics


def denormalize_f(norm_K, height, width):
    # Extract cx and cy from the normalized K matrix
    cx_norm = norm_K[0][2]  # c_x is at K[0][2]
    cy_norm = norm_K[1][2]  # c_y is at K[1][2]

    fx_norm = norm_K[0][0]  # Normalized fx
    fy_norm = norm_K[1][1]  # Normalized fy
    # s_norm = norm_K[0][1]   # Skew (usually 0)

    # Scale to absolute values
    fx_abs = fx_norm * width
    fy_abs = fy_norm * height
    cx_abs = cx_norm * width
    cy_abs = cy_norm * height
    # s_abs = s_norm * width
    s_abs = 0

    # Construct absolute K matrix
    abs_K = torch.tensor(
        [[fx_abs, s_abs, cx_abs], [0.0, fy_abs, cy_abs], [0.0, 0.0, 1.0]]
    )
    return abs_K


def save_points_as_ply(ply_path: str, points: torch.Tensor, colors: torch.Tensor | None, mask: torch.Tensor | None):
    points_np = points.detach().cpu().numpy()

    if colors is None:
        colors_np = None
    else:
        if colors.dtype == torch.float32:
            colors_np = (colors.detach().cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
        elif colors.dtype == torch.uint8:
            colors_np = colors.detach().cpu().numpy()
        else:
            raise TypeError(f"Unknown dtype of colors: {colors.dtype}")

    if mask is None:
        valid_points = points_np.reshape(-1, 3)
        valid_colors = colors_np.reshape(-1, 3) if colors_np is not None else None
    else:
        mask_np = mask.detach().cpu().numpy().astype(bool)
        valid_points = points_np[mask_np]
        valid_colors = colors_np[mask_np] if colors_np is not None else None

    vertex_dtype = np.dtype(
        [("x", "f4"), ("y", "f4"), ("z", "f4")] +
        ([("red", "u1"), ("green", "u1"), ("blue", "u1")] if valid_colors is not None else [])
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


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--video-path", type=str, required=True)
    ap.add_argument("--output-dir", type=str, required=True)
    ap.add_argument("--checkpoint-path", type=str, default="Ruicheng/moge-2-vitl-normal", help="Repo ID or local path")
    args = ap.parse_args()

    model = MoGe2Inference(path=args.checkpoint_path)
    model.get_video_depths(video_path=args.video_path, output_dir=args.output_dir)
