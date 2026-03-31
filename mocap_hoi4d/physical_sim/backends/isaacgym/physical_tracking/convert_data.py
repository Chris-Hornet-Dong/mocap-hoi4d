#!/usr/bin/env python3
"""Convert contact_opt output (SMPLX npz + object poses) to ref_motion JSON.

The JSON format is what ``ref_motion.py`` expects, with per-joint quaternions
in the humanoid skeleton's joint order, and per-frame object pose + contact info.

Usage:
    conda run --prefix ~/work/envs/isaacgym python -m \
        mocap_hoi4d.physical_tracking.convert_data \
        --smpl-model-path ~/work/assets/smpl-models \
        --smpl-params-file outputs/lift-chair/contact_opt-with_hamer-2/smpl_params_optimized.npz \
        --object-mesh outputs/lift-chair/sam3d_objects/object.ply \
        --object-poses outputs/lift-chair/contact_opt-with_hamer-2/object_poses \
        --humanoid-xml <path-to-generated-humanoid.xml> \
        --object-urdf <path-to-generated-object.urdf> \
        --output motion.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from scipy.spatial.transform import Rotation as Rot

# ---------------------------------------------------------------------------
# SMPLX body_pose index → MJCF joint name mapping
# ---------------------------------------------------------------------------
# SMPLX body_pose: 21 joints × 3 axis-angle (matching the SMPLH_BONE_ORDER)
# The order of joints in SMPLX body_pose is:
#   0: L_Hip, 1: R_Hip, 2: Torso, 3: L_Knee, 4: R_Knee, 5: Spine,
#   6: L_Ankle, 7: R_Ankle, 8: Chest, 9: L_Toe, 10: R_Toe, 11: Neck,
#   12: L_Thorax, 13: R_Thorax, 14: Head, 15: L_Shoulder, 16: R_Shoulder,
#   17: L_Elbow, 18: R_Elbow, 19: L_Wrist, 20: R_Wrist

SMPLX_BODY_JOINT_NAMES = [
    "L_Hip", "R_Hip", "Torso", "L_Knee", "R_Knee", "Spine",
    "L_Ankle", "R_Ankle", "Chest", "L_Toe", "R_Toe", "Neck",
    "L_Thorax", "R_Thorax", "Head", "L_Shoulder", "R_Shoulder",
    "L_Elbow", "R_Elbow", "L_Wrist", "R_Wrist",
]

SMPLX_LHAND_JOINT_NAMES = [
    "L_Index1", "L_Index2", "L_Index3",
    "L_Middle1", "L_Middle2", "L_Middle3",
    "L_Pinky1", "L_Pinky2", "L_Pinky3",
    "L_Ring1", "L_Ring2", "L_Ring3",
    "L_Thumb1", "L_Thumb2", "L_Thumb3",
]

SMPLX_RHAND_JOINT_NAMES = [
    "R_Index1", "R_Index2", "R_Index3",
    "R_Middle1", "R_Middle2", "R_Middle3",
    "R_Pinky1", "R_Pinky2", "R_Pinky3",
    "R_Ring1", "R_Ring2", "R_Ring3",
    "R_Thumb1", "R_Thumb2", "R_Thumb3",
]


def aa_to_quat_xyzw(aa: np.ndarray) -> List[float]:
    """Axis-angle (3,) → quaternion [x, y, z, w]."""
    r = Rot.from_rotvec(aa.astype(np.float64))
    q = r.as_quat()  # scipy returns (x, y, z, w)
    return q.tolist()


def rotmat_to_quat_xyzw(R: np.ndarray) -> List[float]:
    return Rot.from_matrix(R.astype(np.float64)).as_quat().tolist()


def cam_pose_to_opengl(pose_4x4: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """4x4 camera-convention pose → OpenGL Y-up (position, rotation_matrix)."""
    R_cam = pose_4x4[:3, :3].astype(np.float64)
    t_cam = pose_4x4[:3, 3].astype(np.float64)
    C = np.diag([1.0, -1.0, -1.0])
    return C @ t_cam, C @ R_cam


def load_smpl_params(npz_path: str) -> Dict[str, np.ndarray]:
    loaded = np.load(npz_path, allow_pickle=True)
    return {k: loaded[k] for k in loaded}


def load_object_poses(pose_dir: str) -> List[np.ndarray]:
    pose_dir = Path(pose_dir)
    files = sorted(pose_dir.glob("*"), key=lambda p: p.name)
    poses = []
    for p in files:
        m = re.search(r"(\d+)", p.stem)
        if m is not None:
            poses.append(np.loadtxt(p).reshape(4, 4))
    return poses


def pose_4x4_to_t_R(pose_4x4: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Extract (translation, rotation_matrix) from a 4x4 pose (already in target space)."""
    return pose_4x4[:3, 3].astype(np.float64), pose_4x4[:3, :3].astype(np.float64)


def detect_contact_frames(
    smpl_params: Dict[str, np.ndarray],
    obj_poses: List[np.ndarray],
    smpl_model_path: str,
    distance_threshold: float = 0.08,
    obj_already_opengl: bool = False,
) -> List[int]:
    """Detect frames where hand vertices are close to the object."""
    try:
        import smplx as smplx_lib
        import trimesh
    except ImportError:
        print("[warn] Cannot detect contact, returning all frames as contact")
        return list(range(len(obj_poses)))

    model = smplx_lib.create(
        smpl_model_path, model_type="smplx", gender="neutral",
        use_pca=False, flat_hand_mean=True, batch_size=1,
    )

    n_frames = len(obj_poses)
    contact_frames = []

    for fi in range(n_frames):
        kwargs = {
            "transl": torch.tensor(smpl_params["transl"][fi:fi+1], dtype=torch.float32),
            "global_orient": torch.tensor(smpl_params["global_orient"][fi:fi+1], dtype=torch.float32),
            "body_pose": torch.tensor(smpl_params["body_pose"][fi:fi+1], dtype=torch.float32),
        }
        if "betas" in smpl_params:
            kwargs["betas"] = torch.tensor(smpl_params["betas"][:1], dtype=torch.float32)
        if "left_hand_pose" in smpl_params:
            kwargs["left_hand_pose"] = torch.tensor(smpl_params["left_hand_pose"][fi:fi+1], dtype=torch.float32)
        if "right_hand_pose" in smpl_params:
            kwargs["right_hand_pose"] = torch.tensor(smpl_params["right_hand_pose"][fi:fi+1], dtype=torch.float32)

        with torch.no_grad():
            out = model(**kwargs)

        verts = out.vertices[0].numpy()
        # Hand vertex indices (approximate: vertices near wrist joints)
        # Use the SMPLX hand vertex range
        # Left hand: roughly vertices 5443-5672, Right hand: 8843-9072
        # But a simpler approach: check wrist joint positions
        joints = out.joints[0].numpy()
        # SMPLX joints: 20=L_Wrist, 21=R_Wrist (body joints)
        lwrist = joints[20]
        rwrist = joints[21]

        # Get object in OpenGL space
        if obj_already_opengl:
            t_gl, R_gl = pose_4x4_to_t_R(obj_poses[fi])
        else:
            t_gl, R_gl = cam_pose_to_opengl(obj_poses[fi])
        # Check distance from wrists to object center
        dist_l = np.linalg.norm(lwrist - t_gl)
        dist_r = np.linalg.norm(rwrist - t_gl)

        if dist_l < 0.5 or dist_r < 0.5:
            contact_frames.append(fi)

    return contact_frames


def convert(
    smpl_params: Dict[str, np.ndarray],
    obj_poses: List[np.ndarray],
    skeleton_nodes: List[str],
    object_name: str = "object",
    fps: int = 30,
    smpl_model_path: str | None = None,
    l_leg_freeze_until_frame: int = 0,
    r_leg_freeze_until_frame: int = 0,
    obj_already_opengl: bool = False,
) -> dict:
    """Convert SMPLX params + object poses to ref_motion JSON format."""
    n_frames = min(len(smpl_params["transl"]), len(obj_poses))

    # Detect contact frames
    if smpl_model_path:
        contact_frames = detect_contact_frames(
            smpl_params, obj_poses[:n_frames], smpl_model_path,
            obj_already_opengl=obj_already_opengl,
        )
    else:
        contact_frames = list(range(n_frames))
    contact_set = set(contact_frames)
    print(f"  Contact frames: {len(contact_frames)}/{n_frames}")

    frames = []
    for fi in range(n_frames):
        frame = {}

        # --- Pelvis (root): translation + global orient quaternion ---
        transl = smpl_params["transl"][fi].astype(np.float64)
        go_aa = smpl_params["global_orient"][fi].astype(np.float64)
        go_quat = aa_to_quat_xyzw(go_aa)
        frame["Pelvis"] = [transl.tolist(), go_quat]

        # --- Body joints ---
        body_pose = smpl_params["body_pose"][fi].reshape(21, 3)
        # HACK: freeze entire left leg to frame-N pose for frames 0..N-1.
        # Left leg joints: L_Hip(0), L_Knee(3), L_Ankle(6), L_Toe(9)
        _L_LEG_INDICES = [0, 3, 6, 9]
        if l_leg_freeze_until_frame > 0 and fi < l_leg_freeze_until_frame:
            src_frame = min(l_leg_freeze_until_frame, n_frames - 1)
            src_pose = smpl_params["body_pose"][src_frame].reshape(21, 3)
            for _li in _L_LEG_INDICES:
                body_pose[_li] = src_pose[_li]
        # HACK: freeze entire right leg to frame-N pose for frames 0..N-1.
        # Right leg joints: R_Hip(1), R_Knee(4), R_Ankle(7), R_Toe(10)
        _R_LEG_INDICES = [1, 4, 7, 10]
        if r_leg_freeze_until_frame > 0 and fi < r_leg_freeze_until_frame:
            src_frame = min(r_leg_freeze_until_frame, n_frames - 1)
            src_pose = smpl_params["body_pose"][src_frame].reshape(21, 3)
            for _ri in _R_LEG_INDICES:
                body_pose[_ri] = src_pose[_ri]
        for jidx, jname in enumerate(SMPLX_BODY_JOINT_NAMES):
            if jname in skeleton_nodes:
                frame[jname] = aa_to_quat_xyzw(body_pose[jidx])

        # --- Hand joints ---
        if "left_hand_pose" in smpl_params:
            lhp = smpl_params["left_hand_pose"][fi].reshape(15, 3)
            for jidx, jname in enumerate(SMPLX_LHAND_JOINT_NAMES):
                if jname in skeleton_nodes:
                    frame[jname] = aa_to_quat_xyzw(lhp[jidx])

        if "right_hand_pose" in smpl_params:
            rhp = smpl_params["right_hand_pose"][fi].reshape(15, 3)
            for jidx, jname in enumerate(SMPLX_RHAND_JOINT_NAMES):
                if jname in skeleton_nodes:
                    frame[jname] = aa_to_quat_xyzw(rhp[jidx])

        # --- Object pose ---
        if obj_already_opengl:
            t_gl, R_gl = pose_4x4_to_t_R(obj_poses[fi])
        else:
            t_gl, R_gl = cam_pose_to_opengl(obj_poses[fi])
        q_gl = rotmat_to_quat_xyzw(R_gl)
        frame[object_name] = [t_gl.tolist(), q_gl]

        # --- Contact ---
        if fi in contact_set:
            frame["contact"] = object_name

        frames.append(frame)

    result = {
        "fps": fps,
        "frames": frames,
    }
    return result


def main():
    parser = argparse.ArgumentParser(description="Convert SMPLX + object data to ref_motion JSON")
    parser.add_argument("--smpl-model-path", required=True)
    parser.add_argument("--smpl-params-file", required=True)
    parser.add_argument("--object-poses", required=True)
    parser.add_argument("--humanoid-xml", required=True, help="Generated humanoid.xml to read joint names")
    parser.add_argument("--object-name", default="object")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--output", default="motion.json")
    args = parser.parse_args()

    # Parse skeleton nodes from humanoid XML
    import xml.etree.ElementTree as ET
    tree = ET.parse(args.humanoid_xml)
    skeleton_nodes = set()
    for body in tree.iter("body"):
        name = body.get("name")
        if name:
            skeleton_nodes.add(name)
    print(f"Skeleton nodes from XML: {sorted(skeleton_nodes)}")

    # Load data
    smpl_params = load_smpl_params(args.smpl_params_file)
    obj_poses = load_object_poses(args.object_poses)
    print(f"Loaded {len(obj_poses)} object poses, {len(smpl_params['transl'])} SMPLX frames")

    # Convert
    result = convert(
        smpl_params, obj_poses, skeleton_nodes,
        object_name=args.object_name,
        fps=args.fps,
        smpl_model_path=os.path.expanduser(args.smpl_model_path),
    )

    # Save
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(result, f)
    print(f"Saved {len(result['frames'])} frames to {args.output}")


if __name__ == "__main__":
    main()
