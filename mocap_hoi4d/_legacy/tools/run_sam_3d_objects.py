import argparse
import os
from pathlib import Path

import cv2
import numpy as np
import torch

from inference_sam_3d_objects import Inference, load_mask
from pytorch3d.transforms import matrix_to_quaternion, quaternion_to_matrix
from sam3d_objects.pipeline.layout_post_optimization_utils import export_transformed_mesh_glb


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run SAM 3D Objects on a specified frame of a video using masks from "
            "get_video_masks.py and MoGe npz from get_video_depths.py."
        )
    )
    parser.add_argument("--video-path", required=True, help="Input video path.")
    parser.add_argument(
        "--masks-dir",
        required=True,
        help="Mask directory from get_video_masks.py (typically output_dir/object).",
    )
    parser.add_argument(
        "--moge-dir",
        required=True,
        help="MoGe npz directory from get_video_depths.py.",
    )
    parser.add_argument("--output-dir", required=True, help="Output directory.")
    parser.add_argument(
        "--config-path",
        default=os.path.expanduser("~/work/hf-assets/sam-3d-objects/checkpoints/pipeline.yaml"),
        help="SAM 3D Objects pipeline config path.",
    )
    parser.add_argument(
        "--object-id",
        type=int,
        default=1,
        help="Object ID to select in frame_XXXXX_obj_XXXX.png (default: 1).",
    )
    parser.add_argument(
        "--frame-index",
        type=int,
        default=0,
        help="Video frame index to process (default: 0).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for inference.")
    return parser.parse_args()


def read_video_frame(video_path: Path, frame_index: int) -> np.ndarray:
    if frame_index < 0:
        raise ValueError(f"--frame-index must be >= 0, got {frame_index}")

    cap = cv2.VideoCapture(str(video_path))
    if frame_index > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok, frame_bgr = cap.read()
    cap.release()
    if not ok or frame_bgr is None:
        raise RuntimeError(f"Failed to read frame {frame_index} from video: {video_path}")
    return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)


def resolve_mask_path(masks_dir: Path, object_id: int, frame_index: int) -> Path:
    candidates = [
        masks_dir / f"frame_{frame_index:05d}_obj_{object_id:04d}.png",
        masks_dir / f"frame_{frame_index:06d}_obj_{object_id:04d}.png",
        masks_dir / f"frame_{frame_index:05d}.png",
        masks_dir / f"frame_{frame_index:06d}.png",
    ]
    for path in candidates:
        if path.exists():
            return path

    auto_candidates = sorted(masks_dir.glob(f"frame_{frame_index:05d}_obj_*.png")) + sorted(
        masks_dir.glob(f"frame_{frame_index:06d}_obj_*.png")
    )
    if auto_candidates:
        return auto_candidates[0]

    raise FileNotFoundError(
        f"Could not find a mask for frame index {frame_index} in {masks_dir}. "
        "Expected frame_XXXXX_obj_XXXX.png or frame_XXXXX.png."
    )


def resolve_moge_path(moge_dir: Path, frame_index: int) -> Path:
    candidates = [
        moge_dir / f"frame_{frame_index:06d}.npz",
        moge_dir / f"frame_{frame_index:05d}.npz",
        moge_dir / f"{frame_index:06d}.npz",
        moge_dir / f"{frame_index:05d}.npz",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        f"Could not find MoGe npz for frame index {frame_index} in {moge_dir}. "
        "Expected frame_XXXXXX.npz or frame_XXXXX.npz."
    )


def load_intrinsics(moge_data) -> np.ndarray:
    if "intrinsics" in moge_data:
        intrinsics = moge_data["intrinsics"]
    elif "intrinsics_denormalized" in moge_data:
        intrinsics = moge_data["intrinsics_denormalized"]
    else:
        raise KeyError("MoGe npz missing intrinsics. Expected key: intrinsics or intrinsics_denormalized")

    if intrinsics.shape != (3, 3):
        raise ValueError(f"Expected intrinsics shape (3,3), got {intrinsics.shape}")
    return intrinsics


def save_transformed_mesh(output: dict, output_prefix: Path) -> None:
    glb = output["glb"]
    verts = torch.tensor(glb.vertices, dtype=torch.float32)

    p3d_to_gltf = torch.tensor(
        [[1, 0, 0], [0, 0, 1], [0, 1, 0]],
        device=verts.device,
        dtype=verts.dtype,
    ).T
    verts = (p3d_to_gltf @ verts.T).T
    center = (verts.max(0).values + verts.min(0).values) / 2

    quat = output["rotation"].squeeze().to(device=verts.device)
    rotation_matrix = quaternion_to_matrix(quat.unsqueeze(0)).squeeze(0)
    rotation_matrix_p3d_to_gltf = p3d_to_gltf @ rotation_matrix @ p3d_to_gltf.T
    quat = matrix_to_quaternion(rotation_matrix_p3d_to_gltf.unsqueeze(0)).squeeze(0)

    translation = output["translation"].squeeze().to(device=verts.device)
    translation_fix = torch.tensor(
        [[-1, 0, 0], [0, 1, 0], [0, 0, -1]],
        device=verts.device,
        dtype=verts.dtype,
    ).T
    translation = translation_fix @ translation
    scale = output["scale"].squeeze().to(device=verts.device)
    glb.vertices = verts.cpu().numpy()
    glb.faces = glb.faces[:, [0, 2, 1]]  # Revert face orientation.

    export_transformed_mesh_glb(
        verts.clone(),
        glb.copy(),
        center,
        quat,
        translation,
        scale,
        str(output_prefix.with_suffix(".glb")),
    )
    export_transformed_mesh_glb(
        verts.clone(),
        glb.copy(),
        center,
        quat,
        translation,
        scale,
        str(output_prefix.with_suffix(".ply")),
    )


def main() -> None:
    args = parse_args()

    video_path = Path(args.video_path).expanduser().resolve()
    masks_dir = Path(args.masks_dir).expanduser().resolve()
    moge_dir = Path(args.moge_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    config_path = os.path.expanduser(args.config_path)

    if not video_path.exists():
        raise FileNotFoundError(f"--video-path does not exist: {video_path}")
    if not masks_dir.exists():
        raise FileNotFoundError(f"--masks-dir does not exist: {masks_dir}")
    if not moge_dir.exists():
        raise FileNotFoundError(f"--moge-dir does not exist: {moge_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)

    image = read_video_frame(video_path, args.frame_index)
    mask_path = resolve_mask_path(masks_dir, args.object_id, args.frame_index)
    mask = load_mask(str(mask_path))
    if mask.shape[:2] != image.shape[:2]:
        raise ValueError(
            f"Mask shape {mask.shape[:2]} does not match frame {args.frame_index} shape {image.shape[:2]}."
        )

    moge_path = resolve_moge_path(moge_dir, args.frame_index)
    moge_data = np.load(moge_path)
    if "points" not in moge_data:
        raise KeyError(f"Missing 'points' key in {moge_path}")
    intrinsics = load_intrinsics(moge_data)

    print(f"Using frame index: {args.frame_index}")
    print(f"Using mask: {mask_path}")
    print(f"Using MoGe npz: {moge_path}")
    print(f"Loading SAM 3D Objects pipeline from: {config_path}")
    inference = Inference(config_path, compile=False)

    output = inference(
        image,
        mask,
        seed=args.seed,
        pointmap_cv=torch.tensor(moge_data["points"]),
        intrinsics=torch.tensor(intrinsics),
    )

    output_prefix = output_dir / f"frame_{args.frame_index:06d}_obj_{args.object_id:04d}"
    save_transformed_mesh(output, output_prefix)
    print(f"Saved mesh outputs: {output_prefix.with_suffix('.glb')} and {output_prefix.with_suffix('.ply')}")


if __name__ == "__main__":
    main()
