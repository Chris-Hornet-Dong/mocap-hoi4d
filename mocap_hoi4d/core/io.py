"""I/O utilities for pipeline data types.

Standard file formats
---------------------
* SmplParams → ``.npz``
* ObjectPoseSequence → directory of per-frame ``%06d.txt`` (4×4) + metadata
* DepthMaps → directory of per-frame ``.npy``
* Masks → directory of per-frame ``.png``
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

import numpy as np

from .types import (
    CameraIntrinsics,
    CoordSys,
    DepthMaps,
    FrameSequence,
    MaskSet,
    ObjectPoseSequence,
    SmplParams,
)


# ---------------------------------------------------------------------------
# SmplParams
# ---------------------------------------------------------------------------

def save_smpl_params(params: SmplParams, path: str) -> None:
    """Save SmplParams to a ``.npz`` file."""
    data = {
        "transl": params.transl,
        "global_orient": params.global_orient,
        "body_pose": params.body_pose,
        "betas": params.betas,
        "coord_sys": params.coord_sys.value,
        "model_type": params.model_type,
        "gender": params.gender,
    }
    if params.left_hand_pose is not None:
        data["left_hand_pose"] = params.left_hand_pose
    if params.right_hand_pose is not None:
        data["right_hand_pose"] = params.right_hand_pose

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    np.savez(path, **data)


def load_smpl_params(path: str) -> SmplParams:
    """Load SmplParams from a ``.npz`` file."""
    data = np.load(path, allow_pickle=True)

    coord_sys_str = str(data.get("coord_sys", "opencv"))
    # Handle numpy string arrays
    if hasattr(coord_sys_str, "item"):
        coord_sys_str = coord_sys_str.item()
    coord_sys = CoordSys(coord_sys_str)

    model_type = str(data.get("model_type", "smplx"))
    if hasattr(model_type, "item"):
        model_type = model_type.item()

    gender = str(data.get("gender", "neutral"))
    if hasattr(gender, "item"):
        gender = gender.item()

    return SmplParams(
        transl=data["transl"],
        global_orient=data["global_orient"],
        body_pose=data["body_pose"],
        betas=data["betas"],
        left_hand_pose=data.get("left_hand_pose", None),
        right_hand_pose=data.get("right_hand_pose", None),
        coord_sys=coord_sys,
        model_type=model_type,
        gender=gender,
    )


# ---------------------------------------------------------------------------
# ObjectPoseSequence
# ---------------------------------------------------------------------------

def save_object_poses(seq: ObjectPoseSequence, output_dir: str) -> None:
    """Save object poses to a directory of per-frame .txt files + metadata."""
    os.makedirs(output_dir, exist_ok=True)

    for t in range(seq.num_frames):
        np.savetxt(
            os.path.join(output_dir, f"{t:06d}.txt"),
            seq.poses_4x4[t],
            fmt="%.8f",
        )

    meta = {
        "canonical_mesh_path": seq.canonical_mesh_path,
        "coord_sys": seq.coord_sys.value,
        "num_frames": seq.num_frames,
    }
    with open(os.path.join(output_dir, "metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)


def load_object_poses(pose_dir: str) -> ObjectPoseSequence:
    """Load object poses from a directory."""
    meta_path = os.path.join(pose_dir, "metadata.json")
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
        coord_sys = CoordSys(meta.get("coord_sys", "opencv"))
        canonical_mesh_path = meta.get("canonical_mesh_path", "")
    else:
        coord_sys = CoordSys.OPENCV
        canonical_mesh_path = ""

    # Discover frame files
    txt_files = sorted(
        f for f in os.listdir(pose_dir)
        if f.endswith(".txt") and f[:-4].isdigit()
    )

    poses = []
    for fname in txt_files:
        pose = np.loadtxt(os.path.join(pose_dir, fname))
        assert pose.shape == (4, 4), f"Expected 4x4 matrix, got {pose.shape} in {fname}"
        poses.append(pose)

    poses_4x4 = np.stack(poses, axis=0) if poses else np.zeros((0, 4, 4))

    return ObjectPoseSequence(
        poses_4x4=poses_4x4,
        canonical_mesh_path=canonical_mesh_path,
        coord_sys=coord_sys,
    )


# ---------------------------------------------------------------------------
# FrameSequence helpers
# ---------------------------------------------------------------------------

def discover_frame_sequence(
    frames_dir: str,
    fps: float = 30.0,
) -> FrameSequence:
    """Discover frames in a directory and build a FrameSequence."""
    from PIL import Image

    frames_dir = str(frames_dir)
    frame_files = sorted(
        f for f in os.listdir(frames_dir)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    )
    if not frame_files:
        raise FileNotFoundError(f"No image frames found in {frames_dir}")

    # Read first frame for dimensions
    first = Image.open(os.path.join(frames_dir, frame_files[0]))
    w, h = first.size

    return FrameSequence(
        frames_dir=frames_dir,
        num_frames=len(frame_files),
        fps=fps,
        width=w,
        height=h,
    )


# ---------------------------------------------------------------------------
# Camera intrinsics
# ---------------------------------------------------------------------------

def save_camera_intrinsics(cam: CameraIntrinsics, path: str) -> None:
    """Save camera intrinsics to JSON."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    data = {
        "fx": cam.fx, "fy": cam.fy,
        "cx": cam.cx, "cy": cam.cy,
        "width": cam.width, "height": cam.height,
    }
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def load_camera_intrinsics(path: str) -> CameraIntrinsics:
    """Load camera intrinsics from JSON."""
    with open(path) as f:
        data = json.load(f)
    return CameraIntrinsics(**data)
