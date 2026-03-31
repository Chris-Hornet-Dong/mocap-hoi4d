"""Geometry utilities: coordinate transforms, forward kinematics, projections."""

from __future__ import annotations

import numpy as np
import torch


def _to_torch_frame(arr, device, dtype=torch.float32):
    t = torch.as_tensor(arr[0], device=device, dtype=dtype)
    if t.dim() == 1:
        t = t.unsqueeze(0)
    return t


def build_smpl_kwargs(params, seq_i, smpl_model_type, smpl_model, device):
    kw = {}
    for k in ("betas", "body_pose", "global_orient", "transl"):
        if k in params:
            kw[k] = _to_torch_frame({0: params[k][seq_i]}, device)

    if smpl_model_type == "smplx":
        if "body_pose" in kw and kw["body_pose"].shape[-1] == 45:
            pass  # smplx handles different sizes
        for hand_key in ("left_hand_pose", "right_hand_pose"):
            if hand_key in params:
                kw[hand_key] = _to_torch_frame({0: params[hand_key][seq_i]}, device)
        for extra_key, ndim, shape in [
            ("jaw_pose", 3, (1, 1, 3)),
            ("leye_pose", 3, (1, 1, 3)),
            ("reye_pose", 3, (1, 1, 3)),
        ]:
            if extra_key not in kw:
                kw[extra_key] = torch.zeros(shape, device=device, dtype=torch.float32)

    return kw


def rotmat_to_axis_angle(R):
    """Convert 3x3 rotation matrix to axis-angle (numpy)."""
    from cv2 import Rodrigues
    aa, _ = Rodrigues(R[:3, :3].astype(np.float64))
    return aa.reshape(3)


def axis_angle_to_rotmat_torch(aa):
    """Convert axis-angle (3,) to 3x3 rotation matrix (torch, differentiable)."""
    angle = aa.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    axis = aa / angle.clamp(min=1e-8)

    K = torch.zeros(3, 3, device=aa.device, dtype=aa.dtype)
    K[0, 1] = -axis[2]
    K[0, 2] = axis[1]
    K[1, 0] = axis[2]
    K[1, 2] = -axis[0]
    K[2, 0] = -axis[1]
    K[2, 1] = axis[0]

    I = torch.eye(3, device=aa.device, dtype=aa.dtype)
    angle_s = angle.squeeze()
    R = I + torch.sin(angle_s) * K + (1.0 - torch.cos(angle_s)) * (K @ K)
    return R


def compute_wrist_global_rotation(
    global_orient: torch.Tensor,
    body_pose: torch.Tensor,
    parents: torch.Tensor,
    side: str = "left",
) -> torch.Tensor:
    """Compute the global rotation of the wrist joint via forward kinematics.

    SMPL-X body_pose contains *local* rotations relative to each joint's parent.
    MANO ``global_orient`` is the *absolute* wrist rotation in camera space.
    To compare them we must chain all rotations from root to wrist.

    Args:
        global_orient: (3,) axis-angle for joint 0 (pelvis / root).
        body_pose: (63,) axis-angle body_pose (21 joints × 3).
        parents: (J,) SMPL-X kinematic tree parent indices.
        side: ``"left"`` (joint 20) or ``"right"`` (joint 21).

    Returns:
        (3, 3) global rotation matrix of the wrist joint (differentiable).
    """
    R_root = axis_angle_to_rotmat_torch(global_orient)

    joint_rotmats = {}
    joint_rotmats[0] = R_root
    for j in range(1, 22):
        aa_j = body_pose[(j - 1) * 3 : j * 3]
        joint_rotmats[j] = axis_angle_to_rotmat_torch(aa_j)

    wrist_joint = 20 if side == "left" else 21
    chain = []
    j = wrist_joint
    while j >= 0:
        chain.append(j)
        j = int(parents[j].item()) if j > 0 else -1
    chain.reverse()

    R_global = joint_rotmats[chain[0]]
    for j in chain[1:]:
        R_global = R_global @ joint_rotmats[j]
    return R_global


def cam_to_opengl(pts):
    """Convert points from camera convention (y-down, z-forward) to OpenGL (y-up, z-backward)."""
    out = pts.clone()
    out[..., 1] *= -1.0
    out[..., 2] *= -1.0
    return out


def rotmat_cam_to_opengl(R: torch.Tensor) -> torch.Tensor:
    """Convert a rotation matrix from camera convention to OpenGL convention."""
    C = torch.diag(torch.tensor([1.0, -1.0, -1.0], device=R.device, dtype=R.dtype))
    return C @ R @ C


def aa_cam_to_opengl(aa: torch.Tensor) -> torch.Tensor:
    """Convert axis-angle rotation from camera convention to OpenGL convention."""
    R_cam = axis_angle_to_rotmat_torch(aa)
    R_gl = rotmat_cam_to_opengl(R_cam)
    from cv2 import Rodrigues as cv2Rodrigues
    aa_np, _ = cv2Rodrigues(R_gl.detach().cpu().numpy().astype(np.float64))
    return torch.as_tensor(aa_np.reshape(3), device=aa.device, dtype=aa.dtype)


def opengl_to_cam(pts):
    """Convert points from OpenGL convention to camera convention."""
    out = pts.clone()
    out[..., 1] *= -1.0
    out[..., 2] *= -1.0
    return out


def project_joints_to_2d(joints_opengl: torch.Tensor, K: np.ndarray) -> torch.Tensor:
    """Project 3D joints (in OpenGL convention) to 2D pixel coordinates."""
    joints_cam = opengl_to_cam(joints_opengl)
    fx = K[0, 0]
    fy = K[1, 1]
    cx = K[0, 2]
    cy = K[1, 2]
    z = joints_cam[:, 2].clamp(min=1e-6)
    u = fx * joints_cam[:, 0] / z + cx
    v = fy * joints_cam[:, 1] / z + cy
    return torch.stack([u, v], dim=-1)


def hand_keypoint_loss(
    smplx_joints: torch.Tensor,
    K: np.ndarray,
    kp_2d: torch.Tensor,
    smplx_joint_indices: np.ndarray,
) -> torch.Tensor:
    """Compute 2D reprojection loss between projected SMPL-X joints and
    detected 2D hand keypoints."""
    idx = torch.as_tensor(smplx_joint_indices, device=smplx_joints.device, dtype=torch.long)
    selected_joints = smplx_joints[idx]
    proj_2d = project_joints_to_2d(selected_joints, K)
    img_diag = np.sqrt(K[0, 2] ** 2 + K[1, 2] ** 2) * 2.0
    diff = (proj_2d - kp_2d) / max(img_diag, 1.0)
    return diff.pow(2).sum(dim=-1).mean()


def transform_object_verts(canonical_verts, pose_4x4, device):
    """Transform canonical object vertices by a 4x4 pose, returning OpenGL coords.

    NOTE: pose_4x4 is already in OpenGL convention, so the result is
    directly in OpenGL space without additional conversion.
    """
    R = pose_4x4[:3, :3]
    t = pose_4x4[:3, 3]

    verts_t = torch.as_tensor(canonical_verts, device=device, dtype=torch.float32)
    R_t = torch.as_tensor(R, device=device, dtype=torch.float32)
    t_t = torch.as_tensor(t, device=device, dtype=torch.float32)

    transformed = verts_t @ R_t.T + t_t
    return transformed
