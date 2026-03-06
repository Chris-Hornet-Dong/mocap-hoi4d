#!/usr/bin/env python3
"""IsaacGym viewer: Y-up sim, SMPLX humanoid + object mesh, loop playback.

Usage:
    conda run --prefix ~/work/envs/isaacgym python -m \
        mocap_hoi4d.isaacgym_test.view_human_object \
        --smpl-model-path  ~/work/assets/smpl-models \
        --smpl-params-file outputs/lift-chair/contact_opt-with_hamer-2/smpl_params_optimized.npz \
        --object-mesh      outputs/lift-chair/sam3d_objects/object.ply \
        --object-poses     outputs/lift-chair/contact_opt-with_hamer-2/object_poses \
        --cam-intrinsics   outputs/lift-chair/foundationpose_pose/scene_from_video/cam_K.txt \
        --output-dir       outputs/lift-chair/isaacgym_test_human

SMPLX params are in OpenGL Y-up convention.
Object poses are in camera convention (X-right, Y-down, Z-forward).
The humanoid.xml MJCF skeleton is also in Y-up convention (auto-generated from
SMPLX betas to match the input body shape).
IsaacGym sim is configured as Y-up → no coordinate conversion needed for SMPLX.
Object poses need cam→OpenGL conversion only.
"""

from __future__ import annotations

import isaacgym  # noqa: F401 — must import before torch

import argparse
import math
import os
import shutil
import subprocess
import sys
import types
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import trimesh

from isaacgym import gymapi, gymtorch
from scipy.spatial.transform import Rotation as Rot


# ---------------------------------------------------------------------------
# Coordinate helpers
# ---------------------------------------------------------------------------

def cam_pose_to_opengl(pose_4x4: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """4x4 camera-convention pose → OpenGL Y-up (position, rotation_matrix)."""
    R_cam = pose_4x4[:3, :3].astype(np.float64)
    t_cam = pose_4x4[:3, 3].astype(np.float64)
    C = np.diag([1.0, -1.0, -1.0])
    return C @ t_cam, C @ R_cam


def rotmat_to_quat_xyzw(R: np.ndarray) -> np.ndarray:
    """3x3 rotation matrix → quaternion (x,y,z,w)."""
    return Rot.from_matrix(R).as_quat().astype(np.float32)


def aa_to_quat_xyzw(aa: np.ndarray) -> np.ndarray:
    """Axis-angle (3,) → quaternion (x,y,z,w)."""
    return Rot.from_rotvec(aa.astype(np.float64)).as_quat().astype(np.float32)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def make_fix_rotation(degrees_around_x: float) -> np.ndarray:
    """Return a 3x3 rotation matrix for a rotation of *degrees* around the X axis."""
    rad = np.deg2rad(degrees_around_x)
    c, s = np.cos(rad), np.sin(rad)
    return np.array([
        [1.0,  0.0, 0.0],
        [0.0,    c,  -s],
        [0.0,    s,   c],
    ], dtype=np.float64)


def apply_fix_rotation_to_smpl(
    smpl_params: Dict[str, np.ndarray],
    R_fix: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Left-multiply *R_fix* into SMPLX transl & global_orient (all frames)."""
    params = dict(smpl_params)
    N = len(params["transl"])

    # transl: (N, 3) — rotate each position vector
    params["transl"] = (R_fix @ params["transl"].T).T.astype(params["transl"].dtype)

    # global_orient: (N, 3) axis-angle — left-multiply rotation
    new_go = np.empty_like(params["global_orient"])
    for i in range(N):
        R_go = Rot.from_rotvec(params["global_orient"][i].astype(np.float64)).as_matrix()
        R_new = R_fix @ R_go
        new_go[i] = Rot.from_matrix(R_new).as_rotvec().astype(params["global_orient"].dtype)
    params["global_orient"] = new_go
    return params


def apply_fix_rotation_to_obj_poses(
    obj_poses: List[np.ndarray],
    R_fix: np.ndarray,
) -> List[np.ndarray]:
    """Left-multiply *R_fix* into 4x4 camera-convention object poses.

    The fix rotation operates in OpenGL Y-up space.  Each object pose is first
    converted to OpenGL, rotated, then converted back to camera convention so
    that downstream ``cam_pose_to_opengl`` still works correctly.
    """
    C = np.diag([1.0, -1.0, -1.0])
    new_poses = []
    for pose in obj_poses:
        R_cam = pose[:3, :3].astype(np.float64)
        t_cam = pose[:3, 3].astype(np.float64)
        # cam → GL
        R_gl = C @ R_cam
        t_gl = C @ t_cam
        # apply fix
        R_gl = R_fix @ R_gl
        t_gl = R_fix @ t_gl
        # GL → cam
        R_cam_new = C @ R_gl
        t_cam_new = C @ t_gl
        p = np.eye(4, dtype=pose.dtype)
        p[:3, :3] = R_cam_new.astype(pose.dtype)
        p[:3, 3] = t_cam_new.astype(pose.dtype)
        new_poses.append(p)
    return new_poses


def load_smpl_params(npz_path: str) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    loaded = np.load(npz_path, allow_pickle=True)
    params = {k: loaded[k] for k in loaded}
    if "frame_indices" in params:
        fi = params["frame_indices"].astype(np.int32)
    else:
        for v in params.values():
            if hasattr(v, "shape") and len(v.shape) >= 1:
                fi = np.arange(v.shape[0], dtype=np.int32)
                break
    return params, fi


def load_object_poses(pose_dir: str) -> Tuple[List[np.ndarray], List[int]]:
    import re
    pose_dir = Path(pose_dir)
    files = sorted(pose_dir.glob("*"), key=lambda p: p.name)
    poses, fids = [], []
    for p in files:
        m = re.search(r"(\d+)", p.stem)
        if m is None:
            continue
        poses.append(np.loadtxt(p).reshape(4, 4))
        fids.append(int(m.group(1)))
    return poses, fids


def load_cam_K(path: str) -> np.ndarray:
    return np.loadtxt(path).reshape(3, 3)


# ---------------------------------------------------------------------------
# URDF generation for object mesh
# ---------------------------------------------------------------------------

def mesh_to_urdf(mesh_path: str, output_dir: str, name: str = "object") -> str:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    mesh = trimesh.load(mesh_path, force="mesh", process=False)
    obj_path = out / f"{name}.obj"
    mesh.export(str(obj_path), file_type="obj")
    urdf = f"""<?xml version="1.0"?>
<robot name="{name}">
  <link name="{name}">
    <visual>
      <geometry><mesh filename="{name}.obj"/></geometry>
    </visual>
    <collision>
      <geometry><mesh filename="{name}.obj"/></geometry>
    </collision>
    <inertial>
      <mass value="1.0"/>
      <inertia ixx="0.001" iyy="0.001" izz="0.001" ixy="0" ixz="0" iyz="0"/>
    </inertial>
  </link>
</robot>
"""
    urdf_path = out / f"{name}.urdf"
    urdf_path.write_text(urdf)
    return str(urdf_path)


# ---------------------------------------------------------------------------
# Compute ground plane height
# ---------------------------------------------------------------------------

def compute_ground_height(
    mesh_path: str,
    obj_poses: List[np.ndarray],
    smpl_params: Dict[str, np.ndarray],
    smpl_model_path: str | None = None,
) -> float:
    """Ground Y = min Y of the first frame (object mesh + SMPLX vertices).

    Using only the first frame ensures the ground plane sits right at the
    lowest point of the initial pose so that the humanoid and object appear
    to stand on the ground.
    """
    min_y = float("inf")

    # --- Object contribution (first frame only) ---
    mesh = trimesh.load(mesh_path, force="mesh", process=False)
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    t_gl, R_gl = cam_pose_to_opengl(obj_poses[0])
    transformed = verts @ R_gl.T + t_gl
    min_y = min(min_y, transformed[:, 1].min())

    # --- Human contribution (first frame only) ---
    # Try to run SMPLX forward kinematics for accurate vertex positions.
    human_min_y = _compute_smplx_min_y_frame0(smpl_params, smpl_model_path)
    if human_min_y is not None:
        print(f"  SMPLX vertex min Y (frame 0): {human_min_y:.4f}")
        min_y = min(min_y, human_min_y)
    else:
        raise RuntimeError(
            "SMPLX forward pass failed and no fallback is allowed. "
            "Make sure smpl_model_path is set correctly and the smplx "
            "package is installed."
        )

    print(f"  Object mesh min Y (frame 0): {transformed[:, 1].min():.4f}")
    return float(min_y)


def _compute_smplx_min_y_frame0(
    smpl_params: Dict[str, np.ndarray],
    smpl_model_path: str | None,
) -> float | None:
    """Run SMPLX forward pass on frame 0 to get the lowest vertex Y."""
    if smpl_model_path is None:
        return None
    try:
        import smplx as smplx_lib

        # smplx.create expects the directory *containing* the model files
        # (e.g. SMPLX_NEUTRAL.npz).  If smpl_model_path has a 'smplx' subdir,
        # the actual model files live there.
        model_dir = smpl_model_path
        if os.path.isdir(os.path.join(smpl_model_path, "smplx")):
            model_dir = smpl_model_path  # smplx.create auto-appends /smplx/

        model = smplx_lib.create(
            model_dir,
            model_type="smplx",
            gender="neutral",
            use_pca=False,
            flat_hand_mean=True,
            batch_size=1,
        )

        def _t(arr):
            return torch.tensor(arr[:1].astype(np.float32))

        kwargs = {
            "transl": _t(smpl_params["transl"]),
            "global_orient": _t(smpl_params["global_orient"]),
            "body_pose": _t(smpl_params["body_pose"]),
            "betas": _t(smpl_params["betas"]) if "betas" in smpl_params else None,
        }
        if "left_hand_pose" in smpl_params:
            kwargs["left_hand_pose"] = _t(smpl_params["left_hand_pose"])
        if "right_hand_pose" in smpl_params:
            kwargs["right_hand_pose"] = _t(smpl_params["right_hand_pose"])
        kwargs = {k: v for k, v in kwargs.items() if v is not None}

        with torch.no_grad():
            output = model(**kwargs)
        verts = output.vertices[0].numpy()  # (V, 3)
        return float(verts[:, 1].min())
    except Exception as e:
        print(f"  [warn] SMPLX forward pass failed, using fallback: {e}")
        return None


# ---------------------------------------------------------------------------
# SMPLX body_pose → MJCF DOF mapping
# ---------------------------------------------------------------------------
# SMPLX body_pose: 21 joints × 3 axis-angle (indices 0-20 in body_pose)
# MJCF DOF layout (from SMPL_Robot-generated humanoid.xml, 153 DOFs):
#   0-11:  L_Hip(3), L_Knee(3), L_Ankle(3), L_Toe(3)  ← SMPLX 0, 3, 6, 9
#  12-23:  R_Hip(3), R_Knee(3), R_Ankle(3), R_Toe(3)   ← SMPLX 1, 4, 7, 10
#  24-32:  Torso(3), Spine(3), Chest(3)                 ← SMPLX 2, 5, 8
#  33-38:  Neck(3), Head(3)                             ← SMPLX 11, 14
#  39-50:  L_Thorax(3), L_Shoulder(3), L_Elbow(3), L_Wrist(3)  ← SMPLX 12, 15, 17, 19
#  51-95:  Left hand fingers (15 joints × 3)            ← left_hand_pose
#  96-107: R_Thorax(3), R_Shoulder(3), R_Elbow(3), R_Wrist(3)  ← SMPLX 13, 16, 18, 20
# 108-152: Right hand fingers (15 joints × 3)           ← right_hand_pose

# SMPLX body_pose index → MJCF DOF start index
_SMPLX_BODY_TO_DOF = {
    0:   0,   # L_Hip
    1:  12,   # R_Hip
    2:  24,   # Spine1 → Torso
    3:   3,   # L_Knee
    4:  15,   # R_Knee
    5:  27,   # Spine2 → Spine
    6:   6,   # L_Ankle
    7:  18,   # R_Ankle
    8:  30,   # Spine3 → Chest
    9:   9,   # L_Foot → L_Toe
    10: 21,   # R_Foot → R_Toe
    11: 33,   # Neck
    12: 39,   # L_Collar → L_Thorax
    13: 96,   # R_Collar → R_Thorax
    14: 36,   # Head
    15: 42,   # L_Shoulder
    16: 99,   # R_Shoulder
    17: 45,   # L_Elbow
    18: 102,  # R_Elbow
    19: 48,   # L_Wrist
    20: 105,  # R_Wrist
}

# SMPLX left_hand_pose: 15 joints × 3
# MJCF left hand DOFs start at 51
# Order: Index1-3, Middle1-3, Pinky1-3, Ring1-3, Thumb1-3
_SMPLX_LHAND_TO_DOF = {
    0: 51,   # L_Index1
    1: 54,   # L_Index2
    2: 57,   # L_Index3
    3: 60,   # L_Middle1
    4: 63,   # L_Middle2
    5: 66,   # L_Middle3
    6: 69,   # L_Pinky1
    7: 72,   # L_Pinky2
    8: 75,   # L_Pinky3
    9: 78,   # L_Ring1
    10: 81,  # L_Ring2
    11: 84,  # L_Ring3
    12: 87,  # L_Thumb1
    13: 90,  # L_Thumb2
    14: 93,  # L_Thumb3
}

# SMPLX right_hand_pose: 15 joints × 3
# MJCF right hand DOFs start at 108
_SMPLX_RHAND_TO_DOF = {
    0: 108,   # R_Index1
    1: 111,   # R_Index2
    2: 114,   # R_Index3
    3: 117,   # R_Middle1
    4: 120,   # R_Middle2
    5: 123,   # R_Middle3
    6: 126,   # R_Pinky1
    7: 129,   # R_Pinky2
    8: 132,   # R_Pinky3
    9: 135,   # R_Ring1
    10: 138,  # R_Ring2
    11: 141,  # R_Ring3
    12: 144,  # R_Thumb1
    13: 147,  # R_Thumb2
    14: 150,  # R_Thumb3
}


def generate_humanoid_xml(
    smpl_model_path: str,
    betas: np.ndarray,
    output_path: str,
) -> Tuple[str, np.ndarray]:
    """Generate a humanoid.xml MJCF file from SMPLX betas using SMPL_Robot.

    The generated skeleton has joint offsets that match the given body shape,
    eliminating mismatches between the SMPLX parameters and the physics model.

    Returns:
        xml_path: Absolute path to the generated XML file.
        pelvis_offset: (3,) offset from SMPLX model origin to pelvis joint.
            In SMPLX, ``transl`` positions the model origin; the pelvis joint
            is at ``transl + pelvis_offset``.  IsaacGym's root state positions
            the Pelvis body directly, so the correct root position is
            ``transl + pelvis_offset``.
    """
    # Lazy import: bypass the heavy smpl_sim top-level __init__ which pulls in
    # gymnasium, imageio, etc. that may not be installed.
    _stub_name = "smpl_sim"
    if _stub_name not in sys.modules or not hasattr(sys.modules[_stub_name], "__path__"):
        import importlib.util
        _smplsim_dir = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "..", "..", "..", "..", "SMPLSim",
        )
        _smplsim_dir = os.path.normpath(_smplsim_dir)
        if not os.path.isdir(_smplsim_dir):
            # Fallback: try common location
            _smplsim_dir = os.path.expanduser("~/work/Projects/SMPLSim")
        stub = types.ModuleType(_stub_name)
        stub.__path__ = [os.path.join(_smplsim_dir, "smpl_sim")]
        stub.__package__ = _stub_name
        stub.__file__ = os.path.join(_smplsim_dir, "smpl_sim", "__init__.py")
        sys.modules[_stub_name] = stub
        sys.modules[f"{_stub_name}.envs"] = types.ModuleType(f"{_stub_name}.envs")
        if _smplsim_dir not in sys.path:
            sys.path.insert(0, _smplsim_dir)

    from smpl_sim.smpllib.smpl_local_robot import SMPL_Robot  # noqa: E402

    # Resolve the SMPLX model directory.
    # smpl_model_path may be the root (containing smplx/ subdir) or the subdir itself.
    smplx_dir = smpl_model_path
    if os.path.isdir(os.path.join(smpl_model_path, "smplx")):
        smplx_dir = os.path.join(smpl_model_path, "smplx")

    robot_cfg = {
        "mesh": False,
        "rel_joint_lm": False,
        "upright_start": False,
        "remove_toe": False,
        "real_weight": True,
        "real_weight_porpotion_capsules": True,
        "real_weight_porpotion_boxes": True,
        "replace_feet": True,
        "big_ankle": True,
        "freeze_hand": False,
        "box_body": True,
        "body_params": {},
        "joint_params": {},
        "geom_params": {},
        "actuator_params": {},
        "model": "smplx",
        "ball_joint": False,
        "create_vel_sensors": False,
        "sim": "isaacgym",
    }
    smpl_robot = SMPL_Robot(robot_cfg, data_dir=smplx_dir)

    betas_t = torch.tensor(betas[:1], dtype=torch.float32)
    smpl_robot.load_from_skeleton(betas=betas_t, gender=[0])
    print(f"  Generated humanoid height: {smpl_robot.height:.4f} m")

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    smpl_robot.write_xml(output_path)
    print(f"  Wrote humanoid XML: {output_path}")

    # Parse pelvis offset from the generated XML.
    # The Pelvis <body pos="x y z"> encodes the shape-dependent offset from
    # the SMPLX model origin to the pelvis joint.
    import xml.etree.ElementTree as ET
    tree = ET.parse(output_path)
    pelvis_body = tree.find(".//body[@name='Pelvis']")
    pelvis_pos = np.array([float(v) for v in pelvis_body.get("pos").split()])
    print(f"  Pelvis offset from origin: {pelvis_pos}")

    return os.path.abspath(output_path), pelvis_pos


def smplx_to_dof_targets(
    body_pose: np.ndarray,
    left_hand_pose: np.ndarray | None = None,
    right_hand_pose: np.ndarray | None = None,
) -> np.ndarray:
    """Convert SMPLX params to 153 DOF target array."""
    dof = np.zeros(153, dtype=np.float32)
    bp = body_pose.reshape(21, 3)

    for smplx_idx, dof_start in _SMPLX_BODY_TO_DOF.items():
        dof[dof_start: dof_start + 3] = bp[smplx_idx]

    if left_hand_pose is not None:
        lhp = left_hand_pose.reshape(15, 3)
        for smplx_idx, dof_start in _SMPLX_LHAND_TO_DOF.items():
            dof[dof_start: dof_start + 3] = lhp[smplx_idx]

    if right_hand_pose is not None:
        rhp = right_hand_pose.reshape(15, 3)
        for smplx_idx, dof_start in _SMPLX_RHAND_TO_DOF.items():
            dof[dof_start: dof_start + 3] = rhp[smplx_idx]

    return dof


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def build_sim(args):
    gym = gymapi.acquire_gym()

    # --- Sim params (Y-up) ---
    sim_params = gymapi.SimParams()
    sim_params.up_axis = gymapi.UP_AXIS_Y
    sim_params.gravity = gymapi.Vec3(0.0, -9.81, 0.0)
    sim_params.dt = 1.0 / 60.0
    sim_params.substeps = 2
    sim_params.physx.num_threads = 4
    sim_params.physx.solver_type = 1
    sim_params.physx.use_gpu = True
    sim_params.use_gpu_pipeline = True

    compute_device = args.compute_device
    graphics_device = args.graphics_device if args.graphics_device >= 0 else compute_device

    sim = gym.create_sim(compute_device, graphics_device, gymapi.SIM_PHYSX, sim_params)
    if sim is None:
        print("ERROR: failed to create sim")
        sys.exit(1)

    # --- Load data ---
    print("Loading SMPLX params...")
    smpl_params, frame_indices = load_smpl_params(args.smpl_params_file)
    num_frames = len(frame_indices)
    print(f"  {num_frames} frames, keys: {list(smpl_params.keys())}")

    # --- Generate humanoid XML from SMPLX betas ---
    # The generated skeleton has joint offsets matching the input body shape.
    # pelvis_offset is the vector from SMPLX model origin to the pelvis joint;
    # IsaacGym root state positions the Pelvis body directly, so we need:
    #   root_pos = transl + pelvis_offset
    humanoid_xml_path = os.path.join(args.output_dir, "humanoid_generated.xml")
    pelvis_offset = np.zeros(3, dtype=np.float32)
    if args.humanoid_asset:
        humanoid_xml_path = os.path.expanduser(args.humanoid_asset)
        print(f"Using provided humanoid asset: {humanoid_xml_path}")
        # Try to parse pelvis offset from the provided XML
        import xml.etree.ElementTree as ET
        try:
            _tree = ET.parse(humanoid_xml_path)
            _pb = _tree.find(".//body[@name='Pelvis']")
            if _pb is not None and _pb.get("pos"):
                pelvis_offset = np.array([float(v) for v in _pb.get("pos").split()],
                                         dtype=np.float32)
                print(f"  Pelvis offset from XML: {pelvis_offset}")
        except Exception:
            pass
    else:
        print("Generating humanoid XML from SMPLX betas...")
        humanoid_xml_path, pelvis_offset = generate_humanoid_xml(
            os.path.expanduser(args.smpl_model_path),
            smpl_params["betas"],
            humanoid_xml_path,
        )
        pelvis_offset = pelvis_offset.astype(np.float32)

    print("Loading object poses...")
    obj_poses, obj_fids = load_object_poses(args.object_poses)
    print(f"  {len(obj_poses)} object poses")

    # --- Optional manual rotation fix (around X axis) ---
    if args.manually_fix_around_x_degrees != 0.0:
        deg = args.manually_fix_around_x_degrees
        print(f"Applying manual fix rotation: {deg}° around X axis")
        R_fix = make_fix_rotation(deg)
        smpl_params = apply_fix_rotation_to_smpl(smpl_params, R_fix)
        obj_poses = apply_fix_rotation_to_obj_poses(obj_poses, R_fix)

    print("Loading camera intrinsics...")
    K = load_cam_K(args.cam_intrinsics)
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    print(f"  fx={fx:.2f} fy={fy:.2f} cx={cx:.2f} cy={cy:.2f}")

    # --- Ground plane (based on first frame lowest point) ---
    print("Computing ground height from first frame...")
    ground_y = compute_ground_height(args.object_mesh, obj_poses, smpl_params,
                                     smpl_model_path=os.path.expanduser(args.smpl_model_path))
    print(f"  Ground Y = {ground_y:.4f}")

    plane_params = gymapi.PlaneParams()
    plane_params.normal = gymapi.Vec3(0.0, 1.0, 0.0)
    plane_params.distance = -ground_y
    plane_params.static_friction = 1.0
    plane_params.dynamic_friction = 1.0
    gym.add_ground(sim, plane_params)

    # --- Load humanoid asset ---
    humanoid_dir = os.path.dirname(os.path.abspath(humanoid_xml_path))
    humanoid_file = os.path.basename(humanoid_xml_path)

    humanoid_opts = gymapi.AssetOptions()
    humanoid_opts.fix_base_link = False
    humanoid_opts.default_dof_drive_mode = int(gymapi.DOF_MODE_POS)
    humanoid_opts.angular_damping = 0.01
    humanoid_opts.linear_damping = 0.01
    humanoid_asset = gym.load_asset(sim, humanoid_dir, humanoid_file, humanoid_opts)
    n_dofs = gym.get_asset_dof_count(humanoid_asset)
    n_bodies = gym.get_asset_rigid_body_count(humanoid_asset)
    print(f"  Humanoid: {n_bodies} bodies, {n_dofs} DOFs")

    # --- Load object asset ---
    print("Generating object URDF...")
    urdf_dir = os.path.join(args.output_dir, "object_urdf")
    urdf_path = mesh_to_urdf(args.object_mesh, urdf_dir)

    obj_opts = gymapi.AssetOptions()
    obj_opts.fix_base_link = True
    obj_opts.disable_gravity = True
    obj_opts.use_mesh_materials = True
    obj_opts.vhacd_enabled = True
    obj_opts.vhacd_params.max_convex_hulls = 32
    obj_opts.vhacd_params.max_num_vertices_per_ch = 64
    obj_opts.vhacd_params.resolution = 300000
    asset_dir = os.path.dirname(os.path.abspath(urdf_path))
    asset_file = os.path.basename(urdf_path)
    object_asset = gym.load_asset(sim, asset_dir, asset_file, obj_opts)

    # --- Create environment ---
    env_spacing = 5.0
    env = gym.create_env(
        sim,
        gymapi.Vec3(-env_spacing, -env_spacing, -env_spacing),
        gymapi.Vec3(env_spacing, env_spacing, env_spacing),
        1,
    )

    # Create humanoid actor (actor 0)
    # IsaacGym root state positions the Pelvis body directly (freejoint).
    # SMPLX transl is the model origin, not pelvis.  Pelvis world position =
    # transl + pelvis_offset.
    pelvis0 = smpl_params["transl"][0].astype(np.float32) + pelvis_offset
    go0 = smpl_params["global_orient"][0]
    q0 = aa_to_quat_xyzw(go0)

    human_pose = gymapi.Transform()
    human_pose.p = gymapi.Vec3(float(pelvis0[0]), float(pelvis0[1]), float(pelvis0[2]))
    human_pose.r = gymapi.Quat(float(q0[0]), float(q0[1]), float(q0[2]), float(q0[3]))
    human_actor = gym.create_actor(env, humanoid_asset, human_pose, "humanoid", 0, -1, 0)

    # Set DOF properties: position drive mode with high stiffness
    dof_props = gym.get_actor_dof_properties(env, human_actor)
    for i in range(n_dofs):
        dof_props["driveMode"][i] = gymapi.DOF_MODE_POS
        dof_props["stiffness"][i] = 1000.0
        dof_props["damping"][i] = 100.0
    gym.set_actor_dof_properties(env, human_actor, dof_props)

    # Create object actor (actor 1)
    t_obj0, R_obj0 = cam_pose_to_opengl(obj_poses[0])
    q_obj0 = rotmat_to_quat_xyzw(R_obj0)
    obj_pose = gymapi.Transform()
    obj_pose.p = gymapi.Vec3(float(t_obj0[0]), float(t_obj0[1]), float(t_obj0[2]))
    obj_pose.r = gymapi.Quat(float(q_obj0[0]), float(q_obj0[1]), float(q_obj0[2]), float(q_obj0[3]))
    obj_actor = gym.create_actor(env, object_asset, obj_pose, "object", 0, -1, 1)

    # --- Prepare sim ---
    gym.prepare_sim(sim)

    # Tensors
    root_tensor = gym.acquire_actor_root_state_tensor(sim)
    root_state = gymtorch.wrap_tensor(root_tensor)  # (n_actors, 13)

    dof_state_tensor = gym.acquire_dof_state_tensor(sim)
    dof_state = gymtorch.wrap_tensor(dof_state_tensor)  # (n_dofs, 2) = [pos, vel]

    # --- Camera ---
    img_w = int(round(cx * 2))
    img_h = int(round(cy * 2))
    hfov_rad = 2.0 * math.atan(img_w / (2.0 * fx))
    hfov_deg = math.degrees(hfov_rad)

    cam_props = gymapi.CameraProperties()
    cam_props.width = img_w
    cam_props.height = img_h
    cam_props.horizontal_fov = hfov_deg
    cam_props.enable_tensors = False
    cam_handle = gym.create_camera_sensor(env, cam_props)
    print(f"  Camera: {img_w}x{img_h}, hfov={hfov_deg:.2f}°")

    cam_pos = gymapi.Vec3(0.0, 0.0, 0.0)
    cam_target = gymapi.Vec3(float(pelvis0[0]), float(pelvis0[1]), float(pelvis0[2]))
    gym.set_camera_location(cam_handle, env, cam_pos, cam_target)

    # --- Recording setup ---
    os.makedirs(args.output_dir, exist_ok=True)
    record_dir = os.path.join(args.output_dir, "frames")
    if os.path.exists(record_dir):
        shutil.rmtree(record_dir)
    os.makedirs(record_dir)

    # --- Pre-convert all data ---
    print("Pre-converting data...")
    device = torch.device(f"cuda:{compute_device}")

    # Human: SMPLX is already in OpenGL Y-up → use directly.
    # IsaacGym root state = Pelvis world position = transl + pelvis_offset.
    human_positions = []
    human_quats = []
    human_dof_targets = []
    for i in range(num_frames):
        t = smpl_params["transl"][i].astype(np.float32) + pelvis_offset
        go = smpl_params["global_orient"][i]
        q = aa_to_quat_xyzw(go)

        bp = smpl_params["body_pose"][i]
        lhp = smpl_params.get("left_hand_pose", np.zeros((num_frames, 45)))[i]
        rhp = smpl_params.get("right_hand_pose", np.zeros((num_frames, 45)))[i]
        dof = smplx_to_dof_targets(bp, lhp, rhp)

        human_positions.append(t)
        human_quats.append(q)
        human_dof_targets.append(dof)

    # Object: cam → OpenGL
    obj_gl_positions = []
    obj_gl_quats = []
    for pose in obj_poses:
        t, R_mat = cam_pose_to_opengl(pose)
        q = rotmat_to_quat_xyzw(R_mat)
        obj_gl_positions.append(t.astype(np.float32))
        obj_gl_quats.append(q)

    # --- Simulation loop ---
    fps = args.fps
    num_loops = args.num_loops
    total_frames = num_frames * num_loops
    print(f"\nPlayback: {num_frames} frames × {num_loops} loops = {total_frames} total @ {fps} fps")

    frame_counter = 0
    for loop_i in range(num_loops):
        for fi in range(num_frames):
            # --- Set humanoid root state ---
            h_pos = human_positions[fi]
            h_quat = human_quats[fi]
            root_state[0, 0:3] = torch.tensor(h_pos, device=device, dtype=torch.float32)
            root_state[0, 3:7] = torch.tensor(h_quat, device=device, dtype=torch.float32)
            root_state[0, 7:13] = 0.0

            # --- Set object root state ---
            o_pos = obj_gl_positions[fi]
            o_quat = obj_gl_quats[fi]
            root_state[1, 0:3] = torch.tensor(o_pos, device=device, dtype=torch.float32)
            root_state[1, 3:7] = torch.tensor(o_quat, device=device, dtype=torch.float32)
            root_state[1, 7:13] = 0.0

            gym.set_actor_root_state_tensor(sim, gymtorch.unwrap_tensor(root_state))

            # --- Set DOF targets for humanoid ---
            dof_targets = torch.tensor(
                human_dof_targets[fi], device=device, dtype=torch.float32,
            )
            # Write directly to position targets
            dof_state[:n_dofs, 0] = dof_targets
            dof_state[:n_dofs, 1] = 0.0  # zero velocity
            gym.set_dof_state_tensor(sim, gymtorch.unwrap_tensor(dof_state))
            gym.set_dof_position_target_tensor(
                sim, gymtorch.unwrap_tensor(dof_targets),
            )

            gym.simulate(sim)
            gym.fetch_results(sim, True)
            gym.step_graphics(sim)
            gym.render_all_camera_sensors(sim)

            # Save frame
            fname = os.path.join(record_dir, f"frame_{frame_counter:06d}.png")
            gym.write_camera_image_to_file(
                sim, env, cam_handle, gymapi.IMAGE_COLOR, fname,
            )

            frame_counter += 1
            if frame_counter % 30 == 0 or frame_counter == total_frames:
                print(f"  Frame {frame_counter}/{total_frames}")

    print(f"Captured {frame_counter} frames to {record_dir}")

    # --- Encode video ---
    video_path = args.output_video or os.path.join(args.output_dir, "human_object.mp4")
    if shutil.which("ffmpeg"):
        pattern = os.path.join(record_dir, "frame_%06d.png")
        cmd = [
            "ffmpeg", "-y",
            "-framerate", str(fps),
            "-i", pattern,
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
            video_path,
        ]
        print(f"Encoding video: {video_path}")
        subprocess.run(cmd, check=True, capture_output=True)
        print(f"Video saved: {video_path}")
    else:
        print("ffmpeg not found, frames saved as PNGs")

    gym.destroy_sim(sim)
    print("Done.")


def main():
    ap = argparse.ArgumentParser(description="View SMPLX humanoid + object in IsaacGym (Y-up)")
    ap.add_argument("--smpl-model-path", required=True)
    ap.add_argument("--smpl-params-file", required=True)
    ap.add_argument("--object-mesh", required=True)
    ap.add_argument("--object-poses", required=True)
    ap.add_argument("--humanoid-asset", default=None,
                    help="Path to humanoid.xml. If not given, auto-generated from SMPLX betas.")
    ap.add_argument("--cam-intrinsics", required=True)
    ap.add_argument("--output-dir", default="outputs/isaacgym_test_human")
    ap.add_argument("--output-video", default=None)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--num-loops", type=int, default=3)
    ap.add_argument("--compute-device", type=int, default=0)
    ap.add_argument("--graphics-device", type=int, default=-1)
    ap.add_argument("--manually-fix-around-x-degrees", type=float, default=0.0,
                    help="Manual rotation fix (degrees) around the X axis, "
                         "left-multiplied to all global coordinates. "
                         "Useful for correcting tilt from video reconstruction.")
    args = ap.parse_args()
    build_sim(args)


if __name__ == "__main__":
    main()
