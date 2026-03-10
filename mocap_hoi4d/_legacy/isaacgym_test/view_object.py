#!/usr/bin/env python3
"""Minimal IsaacGym viewer: Y-up sim, loop object motion, camera from intrinsics.

Usage:
    conda run --prefix ~/work/envs/isaacgym python -m \
        mocap_hoi4d.isaacgym_test.view_object \
        --object-mesh   outputs/lift-chair/sam3d_objects/object.ply \
        --object-poses  outputs/lift-chair/contact_opt-with_hamer-2/object_poses \
        --cam-intrinsics outputs/lift-chair/foundationpose_pose/scene_from_video/cam_K.txt \
        --output-video  outputs/lift-chair/isaacgym_test/object_motion.mp4

Object poses are 4x4 matrices in **camera convention** (X-right, Y-down, Z-forward).
IsaacGym uses Y-up by default (OpenGL convention).
Conversion: cam → OpenGL: (x,y,z) → (x, -y, -z).
"""

from __future__ import annotations

# IsaacGym must be imported before torch
import isaacgym  # noqa: F401

import argparse
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
import trimesh

from isaacgym import gymapi, gymtorch

# ---------------------------------------------------------------------------
# Coordinate helpers
# ---------------------------------------------------------------------------

def cam_pose_to_opengl(pose_4x4: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Convert a 4x4 camera-convention pose to OpenGL (Y-up) position + rotation.

    Camera convention: X-right, Y-down, Z-forward
    OpenGL convention: X-right, Y-up,   Z-backward

    Conversion matrix (left-multiply both rotation and position):
        [[1,  0,  0],
         [0, -1,  0],
         [0,  0, -1]]
    """
    R_cam = pose_4x4[:3, :3].astype(np.float64)
    t_cam = pose_4x4[:3, 3].astype(np.float64)

    C = np.array([[1, 0, 0],
                  [0, -1, 0],
                  [0, 0, -1]], dtype=np.float64)

    R_gl = C @ R_cam
    t_gl = C @ t_cam
    return t_gl, R_gl


def rotmat_to_quat_xyzw(R: np.ndarray) -> np.ndarray:
    """3x3 rotation matrix → quaternion (x, y, z, w)."""
    from scipy.spatial.transform import Rotation
    return Rotation.from_matrix(R).as_quat().astype(np.float32)  # (x,y,z,w)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_object_poses(pose_dir: str) -> Tuple[List[np.ndarray], List[int]]:
    """Load per-frame 4x4 object poses from text files."""
    import re
    pose_dir = Path(pose_dir)
    files = sorted(pose_dir.glob("*"), key=lambda p: p.name)
    poses, fids = [], []
    for p in files:
        m = re.search(r"(\d+)", p.stem)
        if m is None:
            continue
        pose = np.loadtxt(p).reshape(4, 4)
        poses.append(pose)
        fids.append(int(m.group(1)))
    return poses, fids


def load_cam_K(path: str) -> np.ndarray:
    """Load 3x3 camera intrinsics matrix from text file."""
    return np.loadtxt(path).reshape(3, 3)


# ---------------------------------------------------------------------------
# URDF generation (reuse existing helper)
# ---------------------------------------------------------------------------

def mesh_to_urdf(mesh_path: str, output_dir: str, name: str = "object") -> str:
    """Export mesh as OBJ + minimal URDF for IsaacGym."""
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
# Compute ground plane height from object trajectory
# ---------------------------------------------------------------------------

def compute_ground_height(
    mesh_path: str,
    poses: List[np.ndarray],
) -> float:
    """Find the lowest Y coordinate of the object mesh across all frames.

    We transform the canonical mesh by each pose (converted to OpenGL Y-up)
    and take the global minimum Y as the ground plane height.
    """
    mesh = trimesh.load(mesh_path, force="mesh", process=False)
    verts = np.asarray(mesh.vertices, dtype=np.float64)  # (V, 3) canonical

    min_y = float("inf")
    for pose in poses:
        t_gl, R_gl = cam_pose_to_opengl(pose)
        transformed = verts @ R_gl.T + t_gl  # (V, 3) in OpenGL Y-up
        frame_min = transformed[:, 1].min()
        if frame_min < min_y:
            min_y = frame_min

    return float(min_y)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def build_sim(args):
    gym = gymapi.acquire_gym()

    # --- Sim params (Y-up, default) ---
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
    print("Loading object poses...")
    poses, fids = load_object_poses(args.object_poses)
    num_frames = len(poses)
    print(f"  {num_frames} frames loaded")

    print("Loading camera intrinsics...")
    K = load_cam_K(args.cam_intrinsics)
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    print(f"  fx={fx:.2f} fy={fy:.2f} cx={cx:.2f} cy={cy:.2f}")

    # --- Ground plane from mesh trajectory ---
    print("Computing ground height from mesh trajectory...")
    ground_y = compute_ground_height(args.object_mesh, poses)
    print(f"  Ground Y = {ground_y:.4f}")

    plane_params = gymapi.PlaneParams()
    plane_params.normal = gymapi.Vec3(0.0, 1.0, 0.0)  # Y-up
    plane_params.distance = -ground_y  # offset so plane is at y=ground_y
    plane_params.static_friction = 1.0
    plane_params.dynamic_friction = 1.0
    gym.add_ground(sim, plane_params)

    # --- Generate URDF ---
    print("Generating object URDF...")
    urdf_dir = os.path.join(args.output_dir, "object_urdf")
    urdf_path = mesh_to_urdf(args.object_mesh, urdf_dir)

    # --- Load object asset ---
    asset_opts = gymapi.AssetOptions()
    asset_opts.fix_base_link = True
    asset_opts.disable_gravity = True
    asset_opts.use_mesh_materials = True
    asset_opts.vhacd_enabled = True
    asset_opts.vhacd_params.max_convex_hulls = 32
    asset_opts.vhacd_params.max_num_vertices_per_ch = 64
    asset_opts.vhacd_params.resolution = 300000

    asset_dir = os.path.dirname(os.path.abspath(urdf_path))
    asset_file = os.path.basename(urdf_path)
    object_asset = gym.load_asset(sim, asset_dir, asset_file, asset_opts)
    print(f"  Asset: {gym.get_asset_rigid_body_count(object_asset)} bodies")

    # --- Create environment ---
    env_spacing = 5.0
    env = gym.create_env(
        sim,
        gymapi.Vec3(-env_spacing, -env_spacing, -env_spacing),
        gymapi.Vec3(env_spacing, env_spacing, env_spacing),
        1,
    )

    # Initial object pose (first frame, converted)
    t0, R0 = cam_pose_to_opengl(poses[0])
    q0 = rotmat_to_quat_xyzw(R0)

    obj_pose = gymapi.Transform()
    obj_pose.p = gymapi.Vec3(float(t0[0]), float(t0[1]), float(t0[2]))
    obj_pose.r = gymapi.Quat(float(q0[0]), float(q0[1]), float(q0[2]), float(q0[3]))

    obj_actor = gym.create_actor(env, object_asset, obj_pose, "object", 0, -1, 0)

    # --- Prepare sim ---
    gym.prepare_sim(sim)

    # Root state tensor
    root_tensor = gym.acquire_actor_root_state_tensor(sim)
    root_state = gymtorch.wrap_tensor(root_tensor)  # (n_actors, 13)

    # --- Camera sensor (from intrinsics) ---
    # IsaacGym camera: set horizontal_fov from fx, image size from cx/cy
    # Assume cx,cy are roughly at image center → image size = 2*cx, 2*cy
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

    # Camera position: at origin looking down +Z (camera convention).
    # In OpenGL Y-up: camera at origin looking down -Z.
    # IsaacGym camera uses OpenGL convention internally.
    # The camera is at the world origin (where the real camera was),
    # looking at the object.
    cam_pos = gymapi.Vec3(0.0, 0.0, 0.0)
    # Look at the first frame's object center
    cam_target = gymapi.Vec3(float(t0[0]), float(t0[1]), float(t0[2]))
    gym.set_camera_location(cam_handle, env, cam_pos, cam_target)

    # --- Recording setup ---
    os.makedirs(args.output_dir, exist_ok=True)
    record_dir = os.path.join(args.output_dir, "frames")
    os.makedirs(record_dir, exist_ok=True)

    # --- Pre-convert all poses ---
    print("Pre-converting poses to OpenGL Y-up...")
    gl_positions = []
    gl_quats = []
    for pose in poses:
        t, R_mat = cam_pose_to_opengl(pose)
        q = rotmat_to_quat_xyzw(R_mat)
        gl_positions.append(t.astype(np.float32))
        gl_quats.append(q)

    # --- Simulation loop (loop playback, record one pass) ---
    fps = args.fps
    num_loops = args.num_loops
    total_frames = num_frames * num_loops
    print(f"\nPlayback: {num_frames} frames × {num_loops} loops = {total_frames} total @ {fps} fps")

    import torch
    device = torch.device(f"cuda:{compute_device}")

    frame_counter = 0
    for loop_i in range(num_loops):
        for fi in range(num_frames):
            pos = gl_positions[fi]
            quat = gl_quats[fi]

            # Set object root state: [pos(3), quat_xyzw(4), linvel(3), angvel(3)]
            root_state[0, 0:3] = torch.tensor(pos, device=device, dtype=torch.float32)
            root_state[0, 3:7] = torch.tensor(quat, device=device, dtype=torch.float32)
            root_state[0, 7:13] = 0.0

            gym.set_actor_root_state_tensor(sim, gymtorch.unwrap_tensor(root_state))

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
            if (frame_counter) % 50 == 0 or frame_counter == total_frames:
                print(f"  Frame {frame_counter}/{total_frames}")

    print(f"Captured {frame_counter} frames to {record_dir}")

    # --- Encode video ---
    if args.output_video and shutil.which("ffmpeg"):
        pattern = os.path.join(record_dir, "frame_%06d.png")
        cmd = [
            "ffmpeg", "-y",
            "-framerate", str(fps),
            "-i", pattern,
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
            args.output_video,
        ]
        print(f"Encoding video: {args.output_video}")
        subprocess.run(cmd, check=True, capture_output=True)
        print(f"Video saved: {args.output_video}")
    elif args.output_video:
        print("ffmpeg not found, frames saved as PNGs")

    gym.destroy_sim(sim)
    print("Done.")


def main():
    ap = argparse.ArgumentParser(description="View object motion in IsaacGym (Y-up)")
    ap.add_argument("--object-mesh", required=True, help="Canonical mesh (.ply/.obj)")
    ap.add_argument("--object-poses", required=True, help="Directory of 4x4 .txt poses (camera convention)")
    ap.add_argument("--cam-intrinsics", required=True, help="3x3 camera intrinsics .txt (cam_K.txt)")
    ap.add_argument("--output-dir", default="outputs/isaacgym_test", help="Output directory")
    ap.add_argument("--output-video", default=None, help="Output mp4 path (default: output-dir/object_motion.mp4)")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--num-loops", type=int, default=3, help="Number of playback loops")
    ap.add_argument("--compute-device", type=int, default=0)
    ap.add_argument("--graphics-device", type=int, default=-1)
    args = ap.parse_args()

    if args.output_video is None:
        args.output_video = os.path.join(args.output_dir, "object_motion.mp4")

    build_sim(args)


if __name__ == "__main__":
    main()
