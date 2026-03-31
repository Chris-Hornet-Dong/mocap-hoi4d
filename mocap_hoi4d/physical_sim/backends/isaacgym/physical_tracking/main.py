#!/usr/bin/env python3
"""Physical tracking: PPO-based motion imitation in IsaacGym.

Usage:
    # Step 1: Prepare data (generates humanoid XML, object URDF, motion JSON)
    conda run --prefix ~/work/envs/isaacgym python -m \
        mocap_hoi4d.physical_tracking.main prepare \
        --smpl-model-path ~/work/assets/smpl-models \
        --smpl-params-file outputs/lift-chair/contact_opt-with_hamer-2/smpl_params_optimized.npz \
        --object-mesh outputs/lift-chair/sam3d_objects/object.ply \
        --object-poses outputs/lift-chair/contact_opt-with_hamer-2/object_poses \
        --output-dir outputs/lift-chair/physical_tracking

    # Step 2: Train
    conda run --prefix ~/work/envs/isaacgym python -m \
        mocap_hoi4d.physical_tracking.main train \
        --output-dir outputs/lift-chair/physical_tracking

    # Step 3: Test (visual)
    conda run --prefix ~/work/envs/isaacgym python -m \
        mocap_hoi4d.physical_tracking.main test \
        --output-dir outputs/lift-chair/physical_tracking \
        --ckpt outputs/lift-chair/physical_tracking/ckpt

    # Step 4: Export results back to SMPLX format
    conda run --prefix ~/work/envs/isaacgym python -m \
        mocap_hoi4d.physical_tracking.main export \
        --output-dir outputs/lift-chair/physical_tracking \
        --ckpt outputs/lift-chair/physical_tracking/ckpt
"""
from __future__ import annotations

import isaacgym  # noqa: F401 — must import before torch

import argparse
import os
import pickle
import shutil
import sys
import time

import numpy as np
import random
import torch
from torch.utils.tensorboard import SummaryWriter


def cmd_prepare(args):
    """Prepare assets and motion data for training."""
    from mocap_hoi4d.physical_sim.backends.isaacgym.physical_tracking.smplx_to_xml import smplx_to_humanoid_xml
    from mocap_hoi4d.physical_sim.backends.isaacgym.physical_tracking.convert_data import (
        load_smpl_params, load_object_poses, convert,
    )
    from mocap_hoi4d.physical_sim.backends.isaacgym.physical_tracking.view_human_object import (
        make_fix_rotation, apply_fix_rotation_to_smpl,
    )
    import trimesh

    os.makedirs(args.output_dir, exist_ok=True)
    assets_dir = os.path.join(args.output_dir, "assets")
    os.makedirs(assets_dir, exist_ok=True)

    # 1. Generate humanoid XML
    smpl_params = load_smpl_params(args.smpl_params_file)
    humanoid_xml = os.path.join(assets_dir, "humanoid.xml")
    print("=" * 60)
    print("Generating humanoid XML...")
    xml_path, pelvis_offset, height = smplx_to_humanoid_xml(
        os.path.expanduser(args.smpl_model_path),
        smpl_params["betas"],
        humanoid_xml,
    )
    print(f"  Humanoid XML: {xml_path}")
    print(f"  Height: {height:.4f} m, Pelvis offset: {pelvis_offset}")

    # 2. Generate object URDF
    print("=" * 60)
    print("Generating object URDF...")
    mesh = trimesh.load(args.object_mesh, force="mesh", process=False)
    obj_path = os.path.join(assets_dir, "object.obj")
    mesh.export(obj_path, file_type="obj")
    # Compute mass from volume (approximate density 500 kg/m³)
    try:
        if mesh.is_watertight:
            mass = mesh.volume * 500
        else:
            mass = 1.0
    except Exception:
        mass = 1.0
    mass = max(0.3, min(mass, 20.0))
    print(f"  Object mass: {mass:.2f} kg")

    urdf_content = f"""<?xml version="1.0"?>
<robot name="object">
  <link name="object">
    <visual>
      <geometry><mesh filename="object.obj"/></geometry>
    </visual>
    <collision>
      <geometry><mesh filename="object.obj"/></geometry>
    </collision>
    <inertial>
      <mass value="{mass:.4f}"/>
      <inertia ixx="0.01" iyy="0.01" izz="0.01" ixy="0" ixz="0" iyz="0"/>
    </inertial>
  </link>
</robot>
"""
    urdf_path = os.path.join(assets_dir, "object.urdf")
    with open(urdf_path, "w") as f:
        f.write(urdf_content)
    print(f"  Object URDF: {urdf_path}")

    # Also create a minimal XML for skeleton parsing by ref_motion
    object_xml = f"""<?xml version="1.0"?>
<mujoco model="object">
  <worldbody>
    <body name="object" pos="0 0 0">
      <freejoint name="object"/>
      <geom type="box" size="0.15 0.15 0.15"/>
    </body>
  </worldbody>
</mujoco>
"""
    object_xml_path = os.path.join(assets_dir, "object.xml")
    with open(object_xml_path, "w") as f:
        f.write(object_xml)

    # 3. Convert motion data
    print("=" * 60)
    print("Converting motion data...")
    import xml.etree.ElementTree as ET
    tree = ET.parse(humanoid_xml)
    skeleton_nodes = set()
    for body in tree.iter("body"):
        name = body.get("name")
        if name:
            skeleton_nodes.add(name)
    # Add the object node
    skeleton_nodes.add("object")

    obj_poses = load_object_poses(args.object_poses)

    # Optional manual rotation fix (around X axis)
    fix_deg = getattr(args, "manually_fix_around_x_degrees", 0.0)
    if fix_deg != 0.0:
        print(f"Applying manual fix rotation: {fix_deg}° around X axis")
        R_fix = make_fix_rotation(fix_deg)
        smpl_params = apply_fix_rotation_to_smpl(smpl_params, R_fix)
        # Object poses are already in OPENGL space; apply fix rotation directly.
        new_poses = []
        for pose in obj_poses:
            R_gl = pose[:3, :3].astype(np.float64)
            t_gl = pose[:3, 3].astype(np.float64)
            R_gl = R_fix @ R_gl
            t_gl = R_fix @ t_gl
            p = np.eye(4, dtype=pose.dtype)
            p[:3, :3] = R_gl.astype(pose.dtype)
            p[:3, 3] = t_gl.astype(pose.dtype)
            new_poses.append(p)
        obj_poses = new_poses

    motion_data = convert(
        smpl_params, obj_poses, skeleton_nodes,
        object_name="object", fps=30,
        smpl_model_path=os.path.expanduser(args.smpl_model_path),
        l_leg_freeze_until_frame=getattr(args, "l_leg_freeze_until_frame", 0),
        r_leg_freeze_until_frame=getattr(args, "r_leg_freeze_until_frame", 0),
        obj_already_opengl=True,
    )
    motion_json = os.path.join(args.output_dir, "motion.json")
    import json
    with open(motion_json, "w") as f:
        json.dump(motion_data, f)
    print(f"  Motion JSON: {motion_json} ({len(motion_data['frames'])} frames)")

    # 4. Save metadata
    metadata = dict(
        humanoid_xml=os.path.abspath(humanoid_xml),
        object_urdf=os.path.abspath(urdf_path),
        object_xml=os.path.abspath(object_xml_path),
        motion_json=os.path.abspath(motion_json),
        pelvis_offset=pelvis_offset.tolist(),
        smpl_params_file=os.path.abspath(args.smpl_params_file),
        object_mesh=os.path.abspath(args.object_mesh),
        object_poses_dir=os.path.abspath(args.object_poses),
        manually_fix_around_x_degrees=fix_deg,
    )
    meta_path = os.path.join(args.output_dir, "metadata.json")
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"\nMetadata saved to {meta_path}")
    print("Preparation complete! Next step: train")


def load_metadata(output_dir):
    import json
    meta_path = os.path.join(output_dir, "metadata.json")
    with open(meta_path, "r") as f:
        return json.load(f)


def create_env(args, n_envs, metadata):
    from mocap_hoi4d.physical_sim.backends.isaacgym.physical_tracking.env import TrackingHumanoid
    from mocap_hoi4d.physical_sim.backends.isaacgym.physical_tracking import config
    from mocap_hoi4d.physical_sim.backends.isaacgym.physical_tracking.view_human_object import (
        compute_ground_height,
        load_object_poses as load_obj_poses_raw,
        load_smpl_params as load_smpl_raw,
        make_fix_rotation,
        apply_fix_rotation_to_smpl,
        apply_fix_rotation_to_obj_poses,
    )

    env_params = dict(config.env_params)
    env_params["character_model"] = [
        metadata["humanoid_xml"],
        metadata["object_urdf"],
    ]
    env_params["motion_file"] = metadata["motion_json"]

    # Compute ground height — shift ref motion UP so ground stays at y=0
    obj_poses_raw, _ = load_obj_poses_raw(metadata["object_poses_dir"])
    smpl_raw, _ = load_smpl_raw(metadata["smpl_params_file"])
    fix_deg = metadata.get("manually_fix_around_x_degrees", 0.0)
    if fix_deg != 0.0:
        R_fix = make_fix_rotation(fix_deg)
        smpl_raw = apply_fix_rotation_to_smpl(smpl_raw, R_fix)
        obj_poses_raw = apply_fix_rotation_to_obj_poses(obj_poses_raw, R_fix)
    ground_y = compute_ground_height(
        metadata["object_mesh"], obj_poses_raw, smpl_raw,
        smpl_model_path=os.path.expanduser(
            getattr(args, "smpl_model_path", "~/work/assets/smpl-models")
        ),
    )
    print(f"Ground Y = {ground_y:.4f}")
    print(f"Shifting ref motion by Y += {-ground_y:.4f} (ground stays at 0)")
    env_params["ground_y"] = 0.0  # ground at y=0

    # Add object to contactable links
    env_params["contactable_links"]["object"] = -1000
    # Add hand links to contactable
    for s in ["L_", "R_"]:
        env_params["contactable_links"][s + "Wrist"] = 0.1
        for finger in ["Index", "Middle", "Ring", "Pinky", "Thumb"]:
            for i in range(1, 4):
                env_params["contactable_links"][s + finger + str(i)] = 0.1

    # CLI overrides for config defaults
    if getattr(args, "no_random_init", False):
        env_params["random_init"] = False
    if getattr(args, "episode_length", None) is not None:
        env_params["episode_length"] = args.episode_length

    # Scale hand-related reward weights via CLI
    _hand_prefixes = ("L_Index", "L_Middle", "L_Pinky", "L_Ring", "L_Thumb",
                      "R_Index", "R_Middle", "R_Pinky", "R_Ring", "R_Thumb",
                      "L_Wrist", "R_Wrist")
    hand_orient_scale = getattr(args, "hand_orient_weight_scale", 1.0)
    hand_pos_rel_scale = getattr(args, "hand_pos_related_weight_scale", 1.0)
    if hand_orient_scale != 1.0:
        for k in list(env_params["key_link_weights_orient"]):
            if any(k.startswith(p) for p in _hand_prefixes):
                env_params["key_link_weights_orient"][k] *= hand_orient_scale
        print(f"[Config] Scaled hand orient weights by {hand_orient_scale}")
    if hand_pos_rel_scale != 1.0:
        for k in list(env_params["key_link_weights_pos_related"]):
            if any(k.startswith(p) for p in _hand_prefixes):
                env_params["key_link_weights_pos_related"][k] *= hand_pos_rel_scale
        print(f"[Config] Scaled hand pos_related weights by {hand_pos_rel_scale}")

    env = TrackingHumanoid(
        n_envs,
        compute_device=args.device,
        debug=getattr(args, "debug", False),
        dynamic_object=getattr(args, "dynamic_object", False),
        obj_ref_kp=getattr(args, "obj_ref_kp", 0.0),
        obj_ref_kd=getattr(args, "obj_ref_kd", 0.0),
        obj_ref_kp_orient=getattr(args, "obj_ref_kp_orient", None),
        obj_ref_kd_orient=getattr(args, "obj_ref_kd_orient", None),
        obj_term_threshold=getattr(args, "obj_term_threshold", 0.0),
        obj_reward_term_threshold=getattr(args, "obj_reward_term_threshold", 0.0),
        obj_reward_term_steps=getattr(args, "obj_reward_term_steps", 5),
        contact_reward_weight=getattr(args, "contact_reward_weight", 0.0),
        contact_warmup_steps=getattr(args, "contact_warmup_steps", 3),
        max_depenetration_velocity=getattr(args, "max_depenetration_velocity", 10.0),
        num_position_iterations=getattr(args, "num_position_iterations", 4),
        init_settle_steps=getattr(args, "init_settle_steps", 0),
        settle_attract_steps=getattr(args, "settle_attract_steps", 0),
        settle_attract_force=getattr(args, "settle_attract_force", 5.0),
        settle_attract_radius=getattr(args, "settle_attract_radius", 0.08),
        init_settle_dump_dir=getattr(args, "init_settle_dump_dir", None),
        settle_adhesion_kp=getattr(args, "settle_adhesion_kp", 0.0),
        action_scale_factor=getattr(args, "action_scale_factor", 1.0),
        vel_reward_weight=getattr(args, "vel_reward_weight", 0.0),
        **env_params,
    )
    env.build_motion_lib()

    # FK computes root pos = SMPLX transl (without pelvis_offset), but IsaacGym
    # root state expects the Pelvis body position = transl + pelvis_offset.
    # Patch the reference motion data so that all downstream consumers (init_state,
    # observe, reward) get the correct root position automatically.
    pelvis_offset = np.array(metadata["pelvis_offset"], dtype=np.float32)
    if fix_deg != 0.0:
        pelvis_offset = (R_fix @ pelvis_offset.astype(np.float64)).astype(np.float32)
    pelvis_offset_t = torch.tensor(pelvis_offset, dtype=torch.float32, device=env.device)
    # root_links[0] is the humanoid Pelvis link index
    humanoid_root = env.root_links[0]
    env.ref_motion.motion_link_pos_tensor[:, humanoid_root] += pelvis_offset_t
    print(f"Applied pelvis_offset {pelvis_offset} to ref_motion root link {humanoid_root}")

    # Shift ALL ref motion link positions UP by -ground_y so ground stays at y=0
    y_shift_t = torch.tensor([0.0, -ground_y, 0.0], dtype=torch.float32, device=env.device)
    env.ref_motion.motion_link_pos_tensor += y_shift_t
    print(f"Applied y_shift {y_shift_t.tolist()} to all ref_motion link positions")

    return env


def cmd_train(args):
    """Train the physical tracking policy."""
    from mocap_hoi4d.physical_sim.backends.isaacgym.physical_tracking.models import ACModel
    from mocap_hoi4d.physical_sim.backends.isaacgym.physical_tracking import config
    from isaacgym import gymapi

    metadata = load_metadata(args.output_dir)
    device = torch.device(args.device)

    # Training params
    TRAINING_PARAMS = dict(
        horizon=8,
        num_envs=512,
        batch_size=256,
        opt_epochs=5,
        actor_lr=5e-6,
        critic_lr=1e-4,
        gamma=0.95,
        lambda_=0.95,
        max_epochs=1000000,
        save_interval=500,
        log_interval=50,
        terminate_reward=-1,
        video_interval=500,
    )
    if hasattr(config, "training_params"):
        TRAINING_PARAMS.update(config.training_params)

    # CLI overrides for training schedule
    if getattr(args, "max_epochs", None) is not None:
        TRAINING_PARAMS["max_epochs"] = args.max_epochs
    if getattr(args, "save_interval", None) is not None:
        TRAINING_PARAMS["save_interval"] = args.save_interval

    # Seed
    seed = args.seed
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Create env
    num_envs = args.num_envs if args.num_envs is not None else TRAINING_PARAMS["num_envs"]
    env = create_env(args, num_envs, metadata)

    # Create model
    state_dim = env.ob_dim
    act_dim = env.act_dim
    value_dim = 1  # single reward
    model = ACModel(state_dim, act_dim, value_dim).to(device)
    print(f"Model: state_dim={state_dim}, act_dim={act_dim}")

    # Checkpoint dir
    ckpt_dir = os.path.join(args.output_dir, "ckpt")
    os.makedirs(ckpt_dir, exist_ok=True)
    logger = SummaryWriter(ckpt_dir)

    optimizer = torch.optim.Adam([
        {"params": model.actor.parameters(), "lr": TRAINING_PARAMS["actor_lr"]},
        {"params": model.critic.parameters(), "lr": TRAINING_PARAMS["critic_lr"]},
    ])
    ac_parameters = list(model.actor.parameters()) + list(model.critic.parameters())

    # Resume
    epoch = 0
    ckpt_file = os.path.join(ckpt_dir, "ckpt")
    if args.resume and os.path.exists(ckpt_file):
        print(f"Resuming from {ckpt_file}")
        state_dict = torch.load(ckpt_file, map_location=device)
        model.load_state_dict(state_dict["model"])
        optimizer.load_state_dict(state_dict["optimizer"])
        epoch = state_dict.get("epoch", 0)

    HORIZON = TRAINING_PARAMS["horizon"]
    BATCH_SIZE = TRAINING_PARAMS["batch_size"]
    GAMMA = TRAINING_PARAMS["gamma"]
    GAMMA_LAMBDA = GAMMA * TRAINING_PARAMS["lambda_"]
    OPT_EPOCHS = TRAINING_PARAMS["opt_epochs"]
    LOG_INTERVAL = TRAINING_PARAMS["log_interval"]
    TERMINATE_REWARD = TRAINING_PARAMS["terminate_reward"]

    buffer = dict(s=[], a=[], v=[], lp=[], v_=[], not_done=[], terminate=[], r=[])

    # Object reference force curriculum decay
    obj_ref_kp_init = getattr(args, "obj_ref_kp", 0.0)
    obj_ref_kd_init = getattr(args, "obj_ref_kd", 0.0)
    obj_ref_kp_orient_init = getattr(args, "obj_ref_kp_orient", None)
    obj_ref_kd_orient_init = getattr(args, "obj_ref_kd_orient", None)
    obj_ref_decay_start = getattr(args, "obj_ref_decay_start", 0)
    obj_ref_decay_end = getattr(args, "obj_ref_decay_end", 0)

    def _update_obj_ref_kp(cur_epoch):
        if obj_ref_kp_init <= 0:
            return
        if obj_ref_decay_end <= obj_ref_decay_start:
            # No decay: constant Kp
            frac = 0.0
        elif cur_epoch < obj_ref_decay_start:
            frac = 0.0
        elif cur_epoch >= obj_ref_decay_end:
            frac = 1.0
        else:
            frac = (cur_epoch - obj_ref_decay_start) / (obj_ref_decay_end - obj_ref_decay_start)
        scale = 1.0 - frac
        env.obj_ref_kp = obj_ref_kp_init * scale
        env.obj_ref_kd = obj_ref_kd_init * scale
        if obj_ref_kp_orient_init is not None:
            env.obj_ref_kp_orient = obj_ref_kp_orient_init * scale
        if obj_ref_kd_orient_init is not None:
            env.obj_ref_kd_orient = obj_ref_kd_orient_init * scale

    _update_obj_ref_kp(epoch)

    model.eval()
    env.train()
    env.reset()
    if getattr(args, "no_headless", False):
        env.render()

    # --- Camera sensor for frame capture ---
    capture_frames = getattr(args, "capture_frames", 0)
    capture_dir = getattr(args, "capture_dir", None)
    cam_handles = []  # list of (name, handle, follow_viewer: bool)
    if capture_frames > 0 and capture_dir:
        os.makedirs(capture_dir, exist_ok=True)
        cam_props = gymapi.CameraProperties()
        cam_props.width = 1280
        cam_props.height = 720
        cam_props.enable_tensors = False

        # Get humanoid root position for camera placement
        root_pos = env.root_tensor[0, 0, :3].cpu().numpy()
        cam_target = gymapi.Vec3(float(root_pos[0]), float(root_pos[1]), float(root_pos[2]))

        # Diagonal view
        h1 = env.gym.create_camera_sensor(env.envs[0], cam_props)
        env.gym.set_camera_location(h1, env.envs[0],
            gymapi.Vec3(float(root_pos[0]) + 1.5, float(root_pos[1]) + 1.0, float(root_pos[2]) + 1.5),
            cam_target)
        cam_handles.append(("diag", h1, False))

        # Side view
        h2 = env.gym.create_camera_sensor(env.envs[0], cam_props)
        env.gym.set_camera_location(h2, env.envs[0],
            gymapi.Vec3(float(root_pos[0]) + 2.0, float(root_pos[1]) + 0.3, float(root_pos[2]) + 0.0),
            cam_target)
        cam_handles.append(("side", h2, False))

        # Front view
        h3 = env.gym.create_camera_sensor(env.envs[0], cam_props)
        env.gym.set_camera_location(h3, env.envs[0],
            gymapi.Vec3(float(root_pos[0]) + 0.0, float(root_pos[1]) + 0.3, float(root_pos[2]) + 2.0),
            cam_target)
        cam_handles.append(("front", h3, False))

        # Viewport-following camera sensor: mirrors the viewer camera each frame
        if env.viewer is not None:
            h_vp = env.gym.create_camera_sensor(env.envs[0], cam_props)
            cam_handles.append(("viewport", h_vp, True))
            print(f"[Capture] Created viewport-following camera sensor")

        print(f"[Capture] Created {len(cam_handles)} camera sensors, will save {capture_frames} frames to {capture_dir}")
    captured_count = 0

    # Record initial rollout video before training starts
    VIDEO_INTERVAL = getattr(args, "video_interval", 0) or TRAINING_PARAMS.get("video_interval", 0)
    if VIDEO_INTERVAL > 0:
        video_dir = os.path.join(args.output_dir, "videos")
        _record_rollout_video(env, model, 0, video_dir, max_steps=300)

    tic = time.time()

    while not env.request_quit:
        with torch.no_grad():
            obs, info = env.reset_done()
            # Sanitize observations: replace NaN/Inf from simulation glitches
            if obs.isnan().any() or obs.isinf().any():
                obs = torch.nan_to_num(obs, nan=0.0, posinf=1e6, neginf=-1e6)
            actions, values, log_probs = model.act(obs, stochastic=True)
            obs_, rews, dones, info = env.step(actions)
            if obs_.isnan().any() or obs_.isinf().any():
                obs_ = torch.nan_to_num(obs_, nan=0.0, posinf=1e6, neginf=-1e6)

            # --- Capture camera frames ---
            if cam_handles and captured_count < capture_frames:
                # Sync viewport-following camera to viewer's current transform
                for view_name, cam_h, follow_viewer in cam_handles:
                    if follow_viewer and env.viewer is not None:
                        # get_viewer_camera_transform with env handle returns env-local coords
                        vt = env.gym.get_viewer_camera_transform(env.viewer, env.envs[0])
                        local_pos = vt.p
                        # cam_target is maintained by _update_camera in env-local coords
                        local_target = env.cam_target
                        env.gym.set_camera_location(cam_h, env.envs[0], local_pos, local_target)

                env.gym.step_graphics(env.sim)
                env.gym.render_all_camera_sensors(env.sim)
                from PIL import Image
                for view_name, cam_h, _follow in cam_handles:
                    img_buf = env.gym.get_camera_image(
                        env.sim, env.envs[0], cam_h, gymapi.IMAGE_COLOR)
                    img = np.frombuffer(img_buf, dtype=np.uint8).reshape(720, 1280, 4)
                    img_rgb = img[:, :, :3]
                    fname = os.path.join(capture_dir, f"step_{captured_count:04d}_{view_name}.png")
                    Image.fromarray(img_rgb).save(fname)
                captured_count += 1
                if captured_count >= capture_frames:
                    print(f"[Capture] Done! Saved {captured_count} frames × {len(cam_handles)} views to {capture_dir}")

            log_probs = log_probs.sum(-1, keepdim=True)
            not_done = (~dones).unsqueeze_(-1)
            terminate = info["terminate"]
            values_ = model.evaluate(obs_)

        buffer["s"].append(obs)
        buffer["a"].append(actions)
        buffer["v"].append(values)
        buffer["lp"].append(log_probs)
        buffer["v_"].append(values_)
        buffer["not_done"].append(not_done)
        buffer["terminate"].append(terminate)
        buffer["r"].append(rews)

        if len(buffer["s"]) == HORIZON:
            model.eval()
            with torch.no_grad():
                terminate_all = torch.cat(buffer["terminate"])
                rewards = torch.cat(buffer["r"])
                rewards[terminate_all] = TERMINATE_REWARD

                values = torch.cat(buffer["v"])
                values_ = torch.cat(buffer["v_"])
                values_[terminate_all] = 0

                rewards = rewards.view(HORIZON, -1, rewards.size(-1))
                values = values.view(HORIZON, -1, values.size(-1))
                values_ = values_.view(HORIZON, -1, values_.size(-1))

                not_done = buffer["not_done"]
                advantages = (rewards - values).add_(values_, alpha=GAMMA)
                for t_ in reversed(range(HORIZON - 1)):
                    advantages[t_].add_(advantages[t_ + 1] * not_done[t_], alpha=GAMMA_LAMBDA)

                advantages = advantages.view(-1, advantages.size(-1))
                returns = advantages + values.view(-1, advantages.size(-1))

                log_probs = torch.cat(buffer["lp"])
                actions = torch.cat(buffer["a"])
                states = torch.cat(buffer["s"])

                sigma, mu = torch.std_mean(advantages, dim=0, unbiased=True)
                advantages = (advantages - mu) / (sigma + 1e-8)

                states_raw = model.observe(states, norm=False)
                model.ob_normalizer.update(states_raw.view(-1, model.state_dim))

            n_samples = advantages.size(0)
            actual_batch_size = min(BATCH_SIZE, n_samples)
            epoch += 1
            _update_obj_ref_kp(epoch)
            model.train()
            policy_loss_list, value_loss_list = [], []
            _nan_diagnosed = False
            for _ in range(OPT_EPOCHS):
                idx = torch.randperm(n_samples)
                for batch in range(max(1, n_samples // actual_batch_size)):
                    sample = idx[actual_batch_size * batch: actual_batch_size * (batch + 1)]
                    s = states[sample]
                    a = actions[sample]
                    lp = log_probs[sample]
                    adv = advantages[sample]
                    v_t = returns[sample]

                    pi, v = model(s)
                    lp_ = pi.log_prob(a).sum(-1, keepdim=True)

                    ratio = torch.exp(lp_ - lp)
                    clipped_ratio = torch.clamp(ratio, 1.0 - 0.2, 1.0 + 0.2)
                    pg_loss = -torch.min(adv * ratio, adv * clipped_ratio).sum(-1).mean()
                    vf_loss = (v - v_t).square().mean()
                    loss = pg_loss + 0.5 * vf_loss

                    if not _nan_diagnosed and (torch.isnan(loss) or torch.isinf(loss)):
                        _nan_diagnosed = True
                        print(f"[NaN DIAG] epoch={epoch} batch={batch}")
                        print(f"  states  NaN={s.isnan().any().item()} Inf={s.isinf().any().item()} min={s.min().item():.4f} max={s.max().item():.4f}")
                        print(f"  actions NaN={a.isnan().any().item()} min={a.min().item():.4f} max={a.max().item():.4f}")
                        print(f"  lp      NaN={lp.isnan().any().item()} min={lp.min().item():.4f} max={lp.max().item():.4f}")
                        print(f"  adv     NaN={adv.isnan().any().item()} min={adv.min().item():.4f} max={adv.max().item():.4f}")
                        print(f"  v_t     NaN={v_t.isnan().any().item()} min={v_t.min().item():.4f} max={v_t.max().item():.4f}")
                        print(f"  pi.mu   NaN={pi.loc.isnan().any().item()} min={pi.loc.min().item():.6f} max={pi.loc.max().item():.6f}")
                        print(f"  pi.sig  NaN={pi.scale.isnan().any().item()} min={pi.scale.min().item():.6f} max={pi.scale.max().item():.6f}")
                        print(f"  lp_     NaN={lp_.isnan().any().item()} min={lp_.min().item():.4f} max={lp_.max().item():.4f}")
                        print(f"  v       NaN={v.isnan().any().item()} min={v.min().item():.6f} max={v.max().item():.6f}")
                        print(f"  ratio   NaN={ratio.isnan().any().item()} min={ratio.min().item():.4f} max={ratio.max().item():.4f}")
                        print(f"  pg_loss={pg_loss.item():.6f} vf_loss={vf_loss.item():.6f}")

                    # Skip NaN/Inf batches to prevent corrupting network weights
                    if torch.isnan(loss) or torch.isinf(loss):
                        optimizer.zero_grad()
                        continue

                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(ac_parameters, 1.0)
                    optimizer.step()
                    optimizer.zero_grad()
                    policy_loss_list.append(pg_loss.item())
                    value_loss_list.append(vf_loss.item())
            model.eval()
            for v in buffer.values():
                v.clear()

            if epoch % LOG_INTERVAL == 1:
                lifetime = env.lifetime.to(torch.float32).mean().item()
                pl = np.mean(policy_loss_list)
                vl = np.mean(value_loss_list)
                r = rewards.view(-1).mean().item()
                term = terminate_all.sum().item()
                _extra = ""
                if env.dynamic_object and obj_ref_kp_init > 0:
                    _extra = f" kp={env.obj_ref_kp:.1f}"
                print(f"Epoch {epoch}: loss={pl:.4f}/{vl:.4f} rew={r:.4f} life={lifetime:.1f} term={term}{_extra} -- {time.time()-tic:.2f}s")
                if logger:
                    logger.add_scalar("train/lifetime", lifetime, epoch)
                    logger.add_scalar("train/reward", r, epoch)
                    logger.add_scalar("train/loss_policy", pl, epoch)
                    logger.add_scalar("train/loss_value", vl, epoch)
                    if env.dynamic_object and obj_ref_kp_init > 0:
                        logger.add_scalar("train/obj_ref_kp", env.obj_ref_kp, epoch)

            if epoch % TRAINING_PARAMS["save_interval"] == 0:
                state = dict(
                    model=model.state_dict(),
                    optimizer=optimizer.state_dict(),
                    epoch=epoch,
                )
                torch.save(state, ckpt_file + f"-{epoch}")

            VIDEO_INTERVAL = getattr(args, "video_interval", 0) or TRAINING_PARAMS.get("video_interval", 0)
            if VIDEO_INTERVAL > 0 and epoch % VIDEO_INTERVAL == 0:
                video_dir = os.path.join(args.output_dir, "videos")
                _record_rollout_video(env, model, epoch, video_dir, max_steps=300,
                                      layout=getattr(args, "video_layout", "grid"))

            if epoch >= TRAINING_PARAMS["max_epochs"]:
                break
            tic = time.time()


def _record_rollout_video(env, model, epoch, video_dir, max_steps=300,
                          cam_width=480, cam_height=480, fps=30,
                          layout="grid", collect_poses=False):
    """Record a short rollout video using camera sensors (works in headless).

    Creates camera sensors on env 0, runs the current policy for up to
    ``max_steps`` steps (or until termination), writes an mp4 video.

    Args:
        layout: "grid" for 2x2 grid (front/left/right/top), "front" for
                front-view only.
        collect_poses: If True, also collect env.pose() each step and return
                       the list of pose dicts.

    Returns:
        List of pose dicts if collect_poses=True, else None.
    """
    from isaacgym import gymapi
    import ffmpeg

    os.makedirs(video_dir, exist_ok=True)

    # Create camera sensors (fresh each call to keep it simple)
    cam_props = gymapi.CameraProperties()
    cam_props.width = cam_width
    cam_props.height = cam_height
    cam_props.enable_tensors = False

    root_pos = env.root_tensor[0, 0, :3].cpu().numpy()
    rx, ry, rz = float(root_pos[0]), float(root_pos[1]), float(root_pos[2])
    cam_target = gymapi.Vec3(rx, ry + 0.5, rz)

    # Camera distance — closer than before for single-env zoom-in
    D = 1.8  # distance from target

    # Height offset for front / side cameras (lower than target center
    # for a slightly upward-looking angle that shows the full body better)
    FRONT_SIDE_Y_OFFSET = 0.2

    # Front view (+Z direction)
    cam_front = env.gym.create_camera_sensor(env.envs[0], cam_props)
    env.gym.set_camera_location(
        cam_front, env.envs[0],
        gymapi.Vec3(rx, ry + FRONT_SIDE_Y_OFFSET, rz + D), cam_target)

    cams = [cam_front]

    if layout == "grid":
        # Left view (+X direction)
        cam_left = env.gym.create_camera_sensor(env.envs[0], cam_props)
        env.gym.set_camera_location(
            cam_left, env.envs[0],
            gymapi.Vec3(rx + D, ry + FRONT_SIDE_Y_OFFSET, rz), cam_target)

        # Right view (-X direction)
        cam_right = env.gym.create_camera_sensor(env.envs[0], cam_props)
        env.gym.set_camera_location(
            cam_right, env.envs[0],
            gymapi.Vec3(rx - D, ry + FRONT_SIDE_Y_OFFSET, rz), cam_target)

        # Top view (looking down)
        cam_top = env.gym.create_camera_sensor(env.envs[0], cam_props)
        env.gym.set_camera_location(
            cam_top, env.envs[0],
            gymapi.Vec3(rx, ry + D + 0.5, rz + 0.01), cam_target)

        cams = [cam_front, cam_left, cam_right, cam_top]

    # Save env state to restore later
    was_training = env.training
    old_episode_length = env.episode_length

    env.eval()
    env.episode_length = max_steps
    model.eval()

    # Reset env 0 to start of motion
    env.done.fill_(True)
    env.reset_done()

    n_cams = len(cams)
    frames_grid = [[] for _ in range(n_cams)]
    collected_poses = [] if collect_poses else None

    with torch.no_grad():
        for step in range(max_steps):
            obs, info = env.reset_done()
            actions = model.act(obs, stochastic=False)
            obs_, rews, dones, info = env.step(actions)

            if collect_poses:
                collected_poses.append(env.pose())

            # Update cameras to follow humanoid
            cur_pos = env.root_tensor[0, 0, :3].cpu().numpy()
            cx, cy, cz = float(cur_pos[0]), float(cur_pos[1]), float(cur_pos[2])
            ct = gymapi.Vec3(cx, cy + 0.5, cz)

            env.gym.set_camera_location(
                cam_front, env.envs[0],
                gymapi.Vec3(cx, cy + FRONT_SIDE_Y_OFFSET, cz + D), ct)
            if layout == "grid":
                env.gym.set_camera_location(
                    cam_left, env.envs[0],
                    gymapi.Vec3(cx + D, cy + FRONT_SIDE_Y_OFFSET, cz), ct)
                env.gym.set_camera_location(
                    cam_right, env.envs[0],
                    gymapi.Vec3(cx - D, cy + FRONT_SIDE_Y_OFFSET, cz), ct)
                env.gym.set_camera_location(
                    cam_top, env.envs[0],
                    gymapi.Vec3(cx, cy + D + 0.5, cz + 0.01), ct)

            env.gym.step_graphics(env.sim)
            env.gym.render_all_camera_sensors(env.sim)

            for i, cam_h in enumerate(cams):
                img_buf = env.gym.get_camera_image(env.sim, env.envs[0], cam_h, gymapi.IMAGE_COLOR)
                img = np.frombuffer(img_buf, dtype=np.uint8).reshape(cam_height, cam_width, 4)[:, :, :3]
                frames_grid[i].append(img)

            if dones[0]:
                break

    # Stitch frames and write video via ffmpeg
    video_path = os.path.join(video_dir, f"epoch_{epoch:06d}.mp4")
    h, w = frames_grid[0][0].shape[:2]

    if layout == "grid":
        grid_w, grid_h = w * 2, h * 2
    else:
        grid_w, grid_h = w, h

    process = (
        ffmpeg
        .input("pipe:", format="rawvideo", pix_fmt="rgb24",
               s=f"{grid_w}x{grid_h}", r=fps)
        .output(video_path, vcodec="libx264", pix_fmt="yuv420p",
                crf=23, preset="fast")
        .overwrite_output()
        .run_async(pipe_stdin=True, quiet=True)
    )
    n_frames = len(frames_grid[0])
    for fi in range(n_frames):
        if layout == "grid":
            top_row = np.concatenate([frames_grid[0][fi], frames_grid[1][fi]], axis=1)
            bot_row = np.concatenate([frames_grid[2][fi], frames_grid[3][fi]], axis=1)
            combined = np.concatenate([top_row, bot_row], axis=0)
        else:
            combined = frames_grid[0][fi]
        process.stdin.write(combined.tobytes())
    process.stdin.close()
    process.wait()
    layout_desc = "2x2 grid" if layout == "grid" else "front-only"
    print(f"[Video] Saved epoch {epoch} rollout ({n_frames} frames, {layout_desc}) -> {video_path}")

    # Restore env state
    env.episode_length = old_episode_length
    if was_training:
        env.train()
    env.done.fill_(True)
    env.reset_done()

    return collected_poses


def cmd_test(args):
    """Visual test of trained policy."""
    from mocap_hoi4d.physical_sim.backends.isaacgym.physical_tracking.models import ACModel

    metadata = load_metadata(args.output_dir)
    device = torch.device(args.device)

    env = create_env(args, 1, metadata)
    state_dim = env.ob_dim
    act_dim = env.act_dim
    model = ACModel(state_dim, act_dim, 1).to(device)

    if args.ckpt and os.path.exists(args.ckpt):
        ckpt_file = args.ckpt
        if os.path.isdir(ckpt_file):
            ckpt_file = os.path.join(ckpt_file, "ckpt")
        print(f"Loading {ckpt_file}")
        state_dict = torch.load(ckpt_file, map_location=device)
        model.load_state_dict(state_dict["model"])

    model.eval()
    env.eval()

    # Record rollout video if requested (headless-friendly, same as training videos)
    export_smplx = getattr(args, "export_smplx", False)
    if getattr(args, "save_video", None):
        video_dir = os.path.dirname(args.save_video) or args.output_dir
        os.makedirs(video_dir, exist_ok=True)
        collected_poses = _record_rollout_video(
            env, model, 0, video_dir,
            max_steps=getattr(args, "episode_length", None) or 300,
            layout=getattr(args, "video_layout", "grid"),
            collect_poses=export_smplx)
        # Rename the generated file to the user-specified path
        default_path = os.path.join(video_dir, "epoch_000000.mp4")
        if os.path.exists(default_path) and os.path.abspath(default_path) != os.path.abspath(args.save_video):
            os.rename(default_path, args.save_video)
            print(f"[Test] Video saved to {args.save_video}")
        # Export SMPLX from the same rollout that produced the video
        if export_smplx and collected_poses:
            _export_frames_to_smplx(
                collected_poses, metadata, args.output_dir,
                smpl_model_path=getattr(args, "smpl_model_path", "~/work/assets/smpl-models"),
            )

    env.episode_length = 500000
    env.reset()
    env.render()

    blender_frames = []
    dones = np.array(False)
    while not env.request_quit:
        obs, info = env.reset_done()
        if args.export_poses:
            if dones.item():
                if len(blender_frames) > 10:
                    with open(args.export_poses, "wb") as f:
                        pickle.dump(blender_frames, f)
                    print(f"Exported {len(blender_frames)} frames to {args.export_poses}")
                    break
                blender_frames.clear()
            blender_frames.append(env.pose())
        actions = model.act(obs)
        _, _, dones, _ = env.step(actions)


def _export_frames_to_smplx(frames, metadata, output_dir, smpl_model_path):
    """Convert collected pose frames to SMPLX npz + object poses and save."""
    from scipy.spatial.transform import Rotation as Rot
    from mocap_hoi4d.physical_sim.backends.isaacgym.physical_tracking.convert_data import (
        SMPLX_BODY_JOINT_NAMES, SMPLX_LHAND_JOINT_NAMES, SMPLX_RHAND_JOINT_NAMES,
    )

    orig_params = np.load(metadata["smpl_params_file"], allow_pickle=True)
    pelvis_offset_orig = np.array(metadata["pelvis_offset"], dtype=np.float32)
    fix_deg = metadata.get("manually_fix_around_x_degrees", 0.0)
    R_fix = None
    R_fix_inv = None
    if fix_deg != 0.0:
        from mocap_hoi4d.physical_sim.backends.isaacgym.physical_tracking.view_human_object import make_fix_rotation
        R_fix = make_fix_rotation(fix_deg)
        R_fix_inv = R_fix.T  # orthogonal → inverse == transpose
        # pelvis_offset in the rotated (sim) coordinate system
        pelvis_offset_sim = (R_fix @ pelvis_offset_orig.astype(np.float64)).astype(np.float32)
    else:
        pelvis_offset_sim = pelvis_offset_orig.copy()

    from mocap_hoi4d.physical_sim.backends.isaacgym.physical_tracking.view_human_object import (
        compute_ground_height as _cgh,
        load_object_poses as _lop,
        load_smpl_params as _lsp,
        apply_fix_rotation_to_smpl as _frs,
        apply_fix_rotation_to_obj_poses as _fro,
    )
    _op, _ = _lop(metadata["object_poses_dir"])
    _sp, _ = _lsp(metadata["smpl_params_file"])
    if fix_deg != 0.0:
        _sp = _frs(_sp, R_fix)
        _op = _fro(_op, R_fix)
    export_ground_y = _cgh(
        metadata["object_mesh"], _op, _sp,
        smpl_model_path=os.path.expanduser(smpl_model_path),
    )
    y_shift_back = np.array([0.0, export_ground_y, 0.0], dtype=np.float32)
    print(f"Export: reversing y_shift by {y_shift_back} (ground_y={export_ground_y:.4f})")
    if fix_deg != 0.0:
        print(f"Export: will reverse fix rotation of {fix_deg}° around X axis")

    n_frames = len(frames)
    transl = np.zeros((n_frames, 3), dtype=np.float32)
    global_orient = np.zeros((n_frames, 3), dtype=np.float32)
    body_pose = np.zeros((n_frames, 63), dtype=np.float32)
    left_hand_pose = np.zeros((n_frames, 45), dtype=np.float32)
    right_hand_pose = np.zeros((n_frames, 45), dtype=np.float32)
    obj_poses_out = []

    for fi, frame_data in enumerate(frames):
        pose = frame_data["pose"]
        obj = frame_data["obj"]

        base = pose["base"]
        # 1) Undo y_shift, get position in fix-rotated GL space
        root_pos = np.array(base[:3], dtype=np.float64) + y_shift_back.astype(np.float64)
        root_quat = np.array(base[3:7], dtype=np.float64)
        # 2) Subtract pelvis_offset (in fix-rotated space) to get SMPL transl
        smpl_transl_fix = root_pos - pelvis_offset_sim.astype(np.float64)
        # 3) Get global_orient in fix-rotated GL space
        R_go_fix = Rot.from_quat(root_quat).as_matrix()

        if R_fix_inv is not None:
            # 4) Reverse the fix rotation to recover original GL coordinates
            smpl_transl_orig = (R_fix_inv @ smpl_transl_fix).astype(np.float32)
            R_go_orig = R_fix_inv @ R_go_fix
        else:
            smpl_transl_orig = smpl_transl_fix.astype(np.float32)
            R_go_orig = R_go_fix

        transl[fi] = smpl_transl_orig
        global_orient[fi] = Rot.from_matrix(R_go_orig).as_rotvec().astype(np.float32)

        for jidx, jname in enumerate(SMPLX_BODY_JOINT_NAMES):
            if jname in pose:
                q = pose[jname]
                aa = Rot.from_quat(q).as_rotvec()
                body_pose[fi, jidx * 3:(jidx + 1) * 3] = aa.astype(np.float32)

        for jidx, jname in enumerate(SMPLX_LHAND_JOINT_NAMES):
            if jname in pose:
                q = pose[jname]
                aa = Rot.from_quat(q).as_rotvec()
                left_hand_pose[fi, jidx * 3:(jidx + 1) * 3] = aa.astype(np.float32)

        for jidx, jname in enumerate(SMPLX_RHAND_JOINT_NAMES):
            if jname in pose:
                q = pose[jname]
                aa = Rot.from_quat(q).as_rotvec()
                right_hand_pose[fi, jidx * 3:(jidx + 1) * 3] = aa.astype(np.float32)

        if "object" in obj:
            obj_state = obj["object"]
            # Undo y_shift in fix-rotated GL space
            t_gl_fix = np.array(obj_state[:3], dtype=np.float64) + y_shift_back.astype(np.float64)
            R_gl_fix = Rot.from_quat(np.array(obj_state[3:7], dtype=np.float64)).as_matrix()

            if R_fix_inv is not None:
                # Reverse fix rotation to get original GL coordinates
                t_gl = R_fix_inv @ t_gl_fix
                R_gl = R_fix_inv @ R_gl_fix
            else:
                t_gl = t_gl_fix
                R_gl = R_gl_fix

            # GL → camera coordinate system
            C = np.diag([1.0, -1.0, -1.0])
            t_cam = C @ t_gl
            R_cam = C @ R_gl
            pose_4x4 = np.eye(4, dtype=np.float64)
            pose_4x4[:3, :3] = R_cam
            pose_4x4[:3, 3] = t_cam
            obj_poses_out.append(pose_4x4)

    export_dir = os.path.join(output_dir, "export")
    os.makedirs(export_dir, exist_ok=True)

    np.savez(
        os.path.join(export_dir, "smpl_params_optimized.npz"),
        transl=transl,
        global_orient=global_orient,
        body_pose=body_pose,
        betas=orig_params["betas"],
        left_hand_pose=left_hand_pose,
        right_hand_pose=right_hand_pose,
        frame_indices=orig_params.get("frame_indices", np.arange(n_frames, dtype=np.int32)),
    )
    print(f"Saved SMPLX params ({n_frames} frames) to {export_dir}/smpl_params_optimized.npz")

    obj_pose_dir = os.path.join(export_dir, "object_poses")
    os.makedirs(obj_pose_dir, exist_ok=True)
    for fi, pose_mat in enumerate(obj_poses_out):
        np.savetxt(os.path.join(obj_pose_dir, f"{fi:06d}.txt"), pose_mat)
    print(f"Saved {len(obj_poses_out)} object poses to {obj_pose_dir}")


def cmd_export(args):
    """Export trained tracking result back to SMPLX npz + object poses."""
    from mocap_hoi4d.physical_sim.backends.isaacgym.physical_tracking.models import ACModel

    metadata = load_metadata(args.output_dir)
    device = torch.device(args.device)

    env = create_env(args, 1, metadata)
    state_dim = env.ob_dim
    act_dim = env.act_dim
    model = ACModel(state_dim, act_dim, 1).to(device)

    ckpt_file = args.ckpt
    if os.path.isdir(ckpt_file):
        ckpt_file = os.path.join(ckpt_file, "ckpt")
    print(f"Loading {ckpt_file}")
    state_dict = torch.load(ckpt_file, map_location=device)
    model.load_state_dict(state_dict["model"])

    model.eval()
    env.eval()
    env.episode_length = 500000
    env.reset()

    orig_params = np.load(metadata["smpl_params_file"], allow_pickle=True)

    frames = []
    obs, info = env.reset_done()
    done = False
    while not done:
        actions = model.act(obs)
        obs, _, dones, _ = env.step(actions)
        frames.append(env.pose())
        done = dones.item()
        if len(frames) >= len(orig_params["transl"]):
            break

    print(f"Collected {len(frames)} frames")
    _export_frames_to_smplx(
        frames, metadata, args.output_dir,
        smpl_model_path=getattr(args, "smpl_model_path", "~/work/assets/smpl-models"),
    )


def _create_preview_sim(metadata, compute_device, ground_y):
    """Create IsaacGym sim + env + actors for preview (shared by raw and prepared)."""
    from isaacgym import gymapi, gymtorch

    gym = gymapi.acquire_gym()
    sim_params = gymapi.SimParams()
    sim_params.up_axis = gymapi.UP_AXIS_Y
    sim_params.gravity = gymapi.Vec3(0.0, -9.81, 0.0)
    sim_params.dt = 1.0 / 60.0
    sim_params.substeps = 2
    sim_params.physx.num_threads = 4
    sim_params.physx.solver_type = 1
    sim_params.physx.use_gpu = True
    sim_params.use_gpu_pipeline = True

    sim = gym.create_sim(compute_device, compute_device, gymapi.SIM_PHYSX, sim_params)
    assert sim is not None, "Failed to create sim"

    plane_params = gymapi.PlaneParams()
    plane_params.normal = gymapi.Vec3(0.0, 1.0, 0.0)
    plane_params.distance = -ground_y
    plane_params.static_friction = 1.0
    plane_params.dynamic_friction = 1.0
    gym.add_ground(sim, plane_params)

    # Load humanoid asset
    humanoid_xml = metadata["humanoid_xml"]
    humanoid_dir = os.path.dirname(os.path.abspath(humanoid_xml))
    humanoid_file = os.path.basename(humanoid_xml)
    humanoid_opts = gymapi.AssetOptions()
    humanoid_opts.fix_base_link = False
    humanoid_opts.default_dof_drive_mode = int(gymapi.DOF_MODE_POS)
    humanoid_opts.angular_damping = 0.01
    humanoid_opts.linear_damping = 0.01
    humanoid_asset = gym.load_asset(sim, humanoid_dir, humanoid_file, humanoid_opts)
    n_dofs = gym.get_asset_dof_count(humanoid_asset)
    n_bodies = gym.get_asset_rigid_body_count(humanoid_asset)
    print(f"  Humanoid: {n_bodies} bodies, {n_dofs} DOFs")

    # Load object asset
    object_urdf = metadata["object_urdf"]
    obj_opts = gymapi.AssetOptions()
    obj_opts.fix_base_link = True
    obj_opts.disable_gravity = True
    obj_opts.use_mesh_materials = True
    obj_opts.vhacd_enabled = True
    obj_opts.vhacd_params.max_convex_hulls = 32
    obj_opts.vhacd_params.max_num_vertices_per_ch = 64
    obj_opts.vhacd_params.resolution = 300000
    obj_asset_dir = os.path.dirname(os.path.abspath(object_urdf))
    obj_asset_file = os.path.basename(object_urdf)
    object_asset = gym.load_asset(sim, obj_asset_dir, obj_asset_file, obj_opts)

    # Create environment
    env_spacing = 5.0
    env = gym.create_env(
        sim,
        gymapi.Vec3(-env_spacing, -env_spacing, -env_spacing),
        gymapi.Vec3(env_spacing, env_spacing, env_spacing),
        1,
    )

    return gym, sim, env, humanoid_asset, object_asset, n_dofs, n_bodies


def _preview_loop(gym, sim, env, root_state, dof_state, n_dofs, device,
                  num_frames, get_frame_data, initial_cam_target):
    """Shared viewer loop for preview modes."""
    from isaacgym import gymapi, gymtorch

    viewer = gym.create_viewer(sim, gymapi.CameraProperties())
    assert viewer is not None, "Failed to create viewer"

    cam_pos = gymapi.Vec3(0.0, 0.0, 0.0)
    cam_target = gymapi.Vec3(*[float(v) for v in initial_cam_target])
    gym.viewer_camera_look_at(viewer, env, cam_pos, cam_target)

    gym.subscribe_viewer_keyboard_event(viewer, gymapi.KEY_ESCAPE, "QUIT")
    gym.subscribe_viewer_keyboard_event(viewer, gymapi.KEY_P, "TOGGLE_PAUSE")

    print(f"\nPreview: {num_frames} frames, looping.")
    print("Controls: P = pause/resume, mouse drag = rotate, Esc = quit")

    frame = 0
    paused = False
    while not gym.query_viewer_has_closed(viewer):
        gym.poll_viewer_events(viewer)
        for event in gym.query_viewer_action_events(viewer):
            if event.action == "QUIT" and event.value > 0:
                gym.destroy_viewer(viewer)
                gym.destroy_sim(sim)
                print("Preview done.")
                return
            if event.action == "TOGGLE_PAUSE" and event.value > 0:
                paused = not paused
                print("PAUSED" if paused else "RESUMED")

        if not paused:
            fi = frame % num_frames
            if fi == 0 and frame > 0:
                print("--- loop ---")

            h_pos, h_quat, o_pos, o_quat, dof_targets = get_frame_data(fi)

            root_state[0, 0:3] = torch.tensor(h_pos, device=device, dtype=torch.float32)
            root_state[0, 3:7] = torch.tensor(h_quat, device=device, dtype=torch.float32)
            root_state[0, 7:13] = 0.0
            root_state[1, 0:3] = torch.tensor(o_pos, device=device, dtype=torch.float32)
            root_state[1, 3:7] = torch.tensor(o_quat, device=device, dtype=torch.float32)
            root_state[1, 7:13] = 0.0
            gym.set_actor_root_state_tensor(sim, gymtorch.unwrap_tensor(root_state))

            dof_t = torch.tensor(dof_targets, device=device, dtype=torch.float32)
            dof_state[:n_dofs, 0] = dof_t
            dof_state[:n_dofs, 1] = 0.0
            gym.set_dof_state_tensor(sim, gymtorch.unwrap_tensor(dof_state))
            gym.set_dof_position_target_tensor(sim, gymtorch.unwrap_tensor(dof_t))

            frame += 1

        gym.simulate(sim)
        gym.fetch_results(sim, True)
        gym.step_graphics(sim)
        gym.draw_viewer(viewer, sim, True)
        gym.sync_frame_time(sim)

    gym.destroy_viewer(viewer)
    gym.destroy_sim(sim)
    print("Preview done.")


def cmd_preview(args):
    """Preview reference motion using low-level IsaacGym API.

    --source raw (default): reads original SMPLX npz + object pose files.
    --source prepared: reads motion.json produced by 'prepare' command,
      using the same ReferenceMotion parsing that training uses, so you can
      verify the converted data is correct.
    """
    import math
    from isaacgym import gymapi, gymtorch

    metadata = load_metadata(args.output_dir)
    compute_device = args.device
    pelvis_offset = np.array(metadata["pelvis_offset"], dtype=np.float32)

    # When a fix rotation was applied, the SMPLX transl in the data has been
    # rotated (R_fix @ transl) but pelvis_offset is a constant in canonical
    # space.  The correct root position is R_fix @ (transl + offset), which
    # equals (R_fix @ transl) + (R_fix @ offset).  So we must rotate the
    # offset as well.
    fix_deg = metadata.get("manually_fix_around_x_degrees", 0.0)
    if fix_deg != 0.0:
        from mocap_hoi4d.physical_sim.backends.isaacgym.physical_tracking.view_human_object import make_fix_rotation
        R_fix = make_fix_rotation(fix_deg)
        pelvis_offset = (R_fix @ pelvis_offset.astype(np.float64)).astype(np.float32)
        print(f"Rotated pelvis_offset by {fix_deg}°: {pelvis_offset}")

    source = getattr(args, "source", "raw")

    if source == "prepared":
        _cmd_preview_prepared(args, metadata, compute_device, pelvis_offset)
    else:
        _cmd_preview_raw(args, metadata, compute_device, pelvis_offset)


def _cmd_preview_raw(args, metadata, compute_device, pelvis_offset):
    """Preview from original SMPLX params + object poses (same as view_human_object.py)."""
    import math
    from isaacgym import gymapi, gymtorch
    from mocap_hoi4d.physical_sim.backends.isaacgym.physical_tracking.view_human_object import (
        load_smpl_params, load_object_poses, cam_pose_to_opengl,
        rotmat_to_quat_xyzw, aa_to_quat_xyzw, smplx_to_dof_targets,
        compute_ground_height, load_cam_K,
        make_fix_rotation, apply_fix_rotation_to_smpl,
        apply_fix_rotation_to_obj_poses,
    )

    print("=" * 60)
    print("Preview source: RAW (original SMPLX + object poses)")
    print("=" * 60)

    # Load data
    smpl_params, frame_indices = load_smpl_params(metadata["smpl_params_file"])
    num_frames = len(frame_indices)
    print(f"  {num_frames} frames")

    obj_poses, _ = load_object_poses(metadata["object_poses_dir"])
    print(f"  {len(obj_poses)} object poses")

    # Apply fix rotation if stored in metadata
    fix_deg = metadata.get("manually_fix_around_x_degrees", 0.0)
    if fix_deg != 0.0:
        print(f"Applying manual fix rotation from metadata: {fix_deg}° around X axis")
        R_fix = make_fix_rotation(fix_deg)
        smpl_params = apply_fix_rotation_to_smpl(smpl_params, R_fix)
        obj_poses = apply_fix_rotation_to_obj_poses(obj_poses, R_fix)

    # Ground height — compute and then shift everything UP so ground stays at y=0
    ground_y = compute_ground_height(
        metadata["object_mesh"], obj_poses, smpl_params,
        smpl_model_path=os.path.expanduser(args.smpl_model_path),
    )
    print(f"  Ground Y = {ground_y:.4f}")
    y_shift = np.array([0.0, -ground_y, 0.0], dtype=np.float32)
    print(f"  Shifting all positions by Y += {-ground_y:.4f} (ground stays at 0)")

    # Create sim with ground at y=0
    gym, sim, env, humanoid_asset, object_asset, n_dofs, n_bodies = \
        _create_preview_sim(metadata, compute_device, 0.0)

    # Create actors (shifted)
    pelvis0 = smpl_params["transl"][0].astype(np.float32) + pelvis_offset + y_shift
    q0 = aa_to_quat_xyzw(smpl_params["global_orient"][0])
    human_pose = gymapi.Transform()
    human_pose.p = gymapi.Vec3(*[float(v) for v in pelvis0])
    human_pose.r = gymapi.Quat(*[float(v) for v in q0])
    human_actor = gym.create_actor(env, humanoid_asset, human_pose, "humanoid", 0, -1, 0)
    dof_props = gym.get_actor_dof_properties(env, human_actor)
    for i in range(n_dofs):
        dof_props["driveMode"][i] = gymapi.DOF_MODE_POS
        dof_props["stiffness"][i] = 1000.0
        dof_props["damping"][i] = 100.0
    gym.set_actor_dof_properties(env, human_actor, dof_props)

    t_obj0, R_obj0 = cam_pose_to_opengl(obj_poses[0])
    q_obj0 = rotmat_to_quat_xyzw(R_obj0)
    obj_pose = gymapi.Transform()
    obj_pose.p = gymapi.Vec3(*[float(v) for v in (t_obj0.astype(np.float32) + y_shift)])
    obj_pose.r = gymapi.Quat(*[float(v) for v in q_obj0])
    gym.create_actor(env, object_asset, obj_pose, "object", 0, -1, 1)

    gym.prepare_sim(sim)
    root_state = gymtorch.wrap_tensor(gym.acquire_actor_root_state_tensor(sim))
    dof_state = gymtorch.wrap_tensor(gym.acquire_dof_state_tensor(sim))
    device = torch.device(f"cuda:{compute_device}")

    # Pre-convert (with y_shift applied)
    print("Pre-converting data...")
    human_positions, human_quats, human_dof_targets = [], [], []
    for i in range(num_frames):
        t = smpl_params["transl"][i].astype(np.float32) + pelvis_offset + y_shift
        q = aa_to_quat_xyzw(smpl_params["global_orient"][i])
        bp = smpl_params["body_pose"][i]
        lhp = smpl_params.get("left_hand_pose", np.zeros((num_frames, 45)))[i]
        rhp = smpl_params.get("right_hand_pose", np.zeros((num_frames, 45)))[i]
        dof = smplx_to_dof_targets(bp, lhp, rhp)
        human_positions.append(t)
        human_quats.append(q)
        human_dof_targets.append(dof)

    obj_gl_positions, obj_gl_quats = [], []
    for pose in obj_poses:
        t_gl, R_mat = cam_pose_to_opengl(pose)
        obj_gl_positions.append(t_gl.astype(np.float32) + y_shift)
        obj_gl_quats.append(rotmat_to_quat_xyzw(R_mat))

    def get_frame_data(fi):
        return (human_positions[fi], human_quats[fi],
                obj_gl_positions[fi], obj_gl_quats[fi],
                human_dof_targets[fi])

    _preview_loop(gym, sim, env, root_state, dof_state, n_dofs, device,
                  num_frames, get_frame_data, pelvis0)


def _cmd_preview_prepared(args, metadata, compute_device, pelvis_offset):
    """Preview from motion.json (the prepared training data).

    Uses ReferenceMotion to load and parse the motion data exactly as
    the training env does, so you can verify the conversion is correct.
    """
    import math
    from isaacgym import gymapi, gymtorch
    from mocap_hoi4d.physical_sim.backends.isaacgym.physical_tracking.ref_motion import ReferenceMotion

    print("=" * 60)
    print("Preview source: PREPARED (motion.json via ReferenceMotion)")
    print("=" * 60)

    motion_json = metadata["motion_json"]
    character_models = [metadata["humanoid_xml"]]
    if "object_xml" in metadata:
        character_models.append(metadata["object_xml"])

    # Load ReferenceMotion on CPU first to extract data
    ref = ReferenceMotion(
        motion_file=motion_json,
        character_model=character_models,
        device=torch.device("cpu"),
    )

    fps = ref.motion[0][7]  # dt
    dt = fps  # it's actually dt
    n_frames_minus1 = ref.motion_n_frames_tensor[0].item()
    n_frames = n_frames_minus1 + 1
    motion_length = ref.motion_length[0]
    print(f"  {n_frames} frames, dt={dt:.4f}s, length={motion_length:.3f}s")

    # Find skeleton indices for root and object
    skeleton = ref.skeleton
    node_names = skeleton.nodes
    print(f"  Skeleton nodes: {node_names}")

    # Identify humanoid root and object node
    root_idx = 0  # Pelvis is always first
    obj_idx = node_names.index("object") if "object" in node_names else -1
    print(f"  Root idx: {root_idx} ({node_names[root_idx]}), Object idx: {obj_idx}")

    # Pre-query all frames from ReferenceMotion
    print("Pre-querying all frames from ReferenceMotion...")
    motion_id = np.array([0])
    all_link_data = []
    all_joint_data = []
    for fi in range(n_frames):
        t = np.array([fi * dt])
        link_tensor, joint_tensor = ref.state(motion_id, t, with_joint_tensor=True)
        all_link_data.append(link_tensor[0].numpy())   # (n_links, 13)
        all_joint_data.append(joint_tensor[0].numpy())  # (n_dofs, 2)

    # Extract initial positions for ground height estimation
    # link_tensor layout: pos(3) + orient(4) + lin_vel(3) + ang_vel(3)
    root_pos0 = all_link_data[0][root_idx, :3]
    root_orient0 = all_link_data[0][root_idx, 3:7]

    if obj_idx >= 0:
        obj_pos0 = all_link_data[0][obj_idx, :3]
        obj_orient0 = all_link_data[0][obj_idx, 3:7]
    else:
        obj_pos0 = np.zeros(3, dtype=np.float32)
        obj_orient0 = np.array([0, 0, 0, 1], dtype=np.float32)

    # Compute ground height: use object mesh for accuracy
    try:
        from mocap_hoi4d.physical_sim.backends.isaacgym.physical_tracking.view_human_object import (
            load_object_poses as load_obj_poses_raw,
            compute_ground_height,
            load_smpl_params as load_smpl_raw,
            make_fix_rotation as _make_fix,
            apply_fix_rotation_to_smpl as _fix_smpl,
            apply_fix_rotation_to_obj_poses as _fix_obj,
        )
        obj_poses_raw, _ = load_obj_poses_raw(metadata["object_poses_dir"])
        smpl_raw, _ = load_smpl_raw(metadata["smpl_params_file"])
        fix_deg = metadata.get("manually_fix_around_x_degrees", 0.0)
        if fix_deg != 0.0:
            R_fix = _make_fix(fix_deg)
            smpl_raw = _fix_smpl(smpl_raw, R_fix)
            obj_poses_raw = _fix_obj(obj_poses_raw, R_fix)
        ground_y = compute_ground_height(
            metadata["object_mesh"], obj_poses_raw, smpl_raw,
            smpl_model_path=os.path.expanduser(args.smpl_model_path),
        )
    except Exception:
        min_y = float("inf")
        for link_data in all_link_data:
            for nid in range(link_data.shape[0]):
                min_y = min(min_y, link_data[nid, 1])
        ground_y = min_y
    print(f"  Ground Y = {ground_y:.4f}")

    # Shift everything UP by -ground_y so ground stays at y=0
    y_shift = np.array([0.0, -ground_y, 0.0], dtype=np.float32)
    print(f"  Shifting all positions by Y += {-ground_y:.4f} (ground stays at 0)")

    # Apply y_shift to all pre-queried link positions
    for link_data in all_link_data:
        link_data[:, 1] += -ground_y  # shift Y of all link positions

    # Re-extract initial positions after shift
    root_pos0 = all_link_data[0][root_idx, :3]
    root_orient0 = all_link_data[0][root_idx, 3:7]
    if obj_idx >= 0:
        obj_pos0 = all_link_data[0][obj_idx, :3]
        obj_orient0 = all_link_data[0][obj_idx, 3:7]

    # Create sim with ground at y=0
    gym, sim, env, humanoid_asset, object_asset, n_dofs, n_bodies = \
        _create_preview_sim(metadata, compute_device, 0.0)

    # Create actors with initial pose (shifted)
    init_pelvis = root_pos0.astype(np.float32) + pelvis_offset
    human_pose = gymapi.Transform()
    human_pose.p = gymapi.Vec3(*[float(v) for v in init_pelvis])
    human_pose.r = gymapi.Quat(*[float(v) for v in root_orient0])
    human_actor = gym.create_actor(env, humanoid_asset, human_pose, "humanoid", 0, -1, 0)
    dof_props = gym.get_actor_dof_properties(env, human_actor)
    for i in range(n_dofs):
        dof_props["driveMode"][i] = gymapi.DOF_MODE_POS
        dof_props["stiffness"][i] = 1000.0
        dof_props["damping"][i] = 100.0
    gym.set_actor_dof_properties(env, human_actor, dof_props)

    obj_pose = gymapi.Transform()
    obj_pose.p = gymapi.Vec3(*[float(v) for v in obj_pos0])
    obj_pose.r = gymapi.Quat(*[float(v) for v in obj_orient0])
    gym.create_actor(env, object_asset, obj_pose, "object", 0, -1, 1)

    gym.prepare_sim(sim)
    root_state = gymtorch.wrap_tensor(gym.acquire_actor_root_state_tensor(sim))
    dof_state_t = gymtorch.wrap_tensor(gym.acquire_dof_state_tensor(sim))
    device = torch.device(f"cuda:{compute_device}")

    def get_frame_data(fi):
        link_data = all_link_data[fi]
        joint_data = all_joint_data[fi]

        # Humanoid root: FK pos + pelvis_offset (link_data already y-shifted)
        h_pos = link_data[root_idx, :3].astype(np.float32) + pelvis_offset
        h_quat = link_data[root_idx, 3:7].astype(np.float32)

        # Object (link_data already y-shifted)
        if obj_idx >= 0:
            o_pos = link_data[obj_idx, :3].astype(np.float32)
            o_quat = link_data[obj_idx, 3:7].astype(np.float32)
        else:
            o_pos = np.zeros(3, dtype=np.float32)
            o_quat = np.array([0, 0, 0, 1], dtype=np.float32)

        # DOF targets: joint_tensor[:, 0] = positions
        dof_targets = joint_data[:, 0].astype(np.float32)

        return h_pos, h_quat, o_pos, o_quat, dof_targets

    _preview_loop(gym, sim, env, root_state, dof_state_t, n_dofs, device,
                  n_frames, get_frame_data, init_pelvis)


def main():
    parser = argparse.ArgumentParser(description="Physical tracking for HOI")
    sub = parser.add_subparsers(dest="command")

    # prepare
    p_prepare = sub.add_parser("prepare", help="Prepare assets and motion data")
    p_prepare.add_argument("--smpl-model-path", required=True)
    p_prepare.add_argument("--smpl-params-file", required=True)
    p_prepare.add_argument("--object-mesh", required=True)
    p_prepare.add_argument("--object-poses", required=True)
    p_prepare.add_argument("--output-dir", required=True)
    p_prepare.add_argument("--manually-fix-around-x-degrees", type=float, default=0.0,
                           help="Manual rotation fix (degrees) around X axis, "
                                "applied to SMPLX + object data before conversion.")
    p_prepare.add_argument("--l-leg-freeze-until-frame", type=int, default=0,
                           help="HACK: for frames 0..N-1, replace entire left leg pose "
                                "(L_Hip, L_Knee, L_Ankle, L_Toe) with the pose from frame N. "
                                "0 = disabled.")
    p_prepare.add_argument("--r-leg-freeze-until-frame", type=int, default=0,
                           help="HACK: for frames 0..N-1, replace entire right leg pose "
                                "(R_Hip, R_Knee, R_Ankle, R_Toe) with the pose from frame N. "
                                "0 = disabled.")

    # preview
    p_preview = sub.add_parser("preview", help="Preview reference motion (no physics/RL)")
    p_preview.add_argument("--output-dir", required=True)
    p_preview.add_argument("--device", type=int, default=0)
    p_preview.add_argument("--smpl-model-path", default=os.path.expanduser("~/work/assets/smpl-models"))
    p_preview.add_argument("--cam-intrinsics", default=None,
                           help="Camera intrinsics file (cam_K.txt) for correct viewer FOV")
    p_preview.add_argument("--source", choices=["raw", "prepared"], default="raw",
                           help="Data source: 'raw' = original SMPLX+obj, 'prepared' = motion.json")

    # train
    p_train = sub.add_parser("train", help="Train tracking policy")
    p_train.add_argument("--output-dir", required=True)
    p_train.add_argument("--device", type=int, default=0)
    p_train.add_argument("--seed", type=int, default=42)
    p_train.add_argument("--resume", action="store_true")
    p_train.add_argument("--no-headless", action="store_true", help="Show IsaacGym viewer UI")
    p_train.add_argument("--num-envs", type=int, default=None, help="Override number of environments")
    p_train.add_argument("--smpl-model-path", default=os.path.expanduser("~/work/assets/smpl-models"))
    p_train.add_argument("--capture-frames", type=int, default=0,
                         help="Number of training steps to capture camera images (0=disabled)")
    p_train.add_argument("--capture-dir", default=None,
                         help="Directory to save captured camera frames")
    p_train.add_argument("--debug", action="store_true", help="Enable verbose debug logging")
    p_train.add_argument("--video-interval", type=int, default=500,
                         help="Record a rollout video every N epochs (0=disabled)")
    p_train.add_argument("--video-layout", choices=["grid", "front"], default="grid",
                         help="Video layout: 'grid' = 2x2 (front/left/right/top), 'front' = front-view only")
    p_train.add_argument("--max-epochs", type=int, default=None,
                         help="Maximum number of training epochs (default: from config, 1000000)")
    p_train.add_argument("--save-interval", type=int, default=None,
                         help="Save a numbered checkpoint every N epochs (default: from config, 50000)")
    p_train.add_argument("--dynamic-object", action="store_true",
                         help="Make object dynamic (driven by contact forces, not kinematic)")
    p_train.add_argument("--obj-ref-kp", type=float, default=0.0,
                         help="Object reference PD force Kp (0=disabled). Used with --dynamic-object")
    p_train.add_argument("--obj-ref-kd", type=float, default=0.0,
                         help="Object reference PD force Kd (damping). Used with --dynamic-object")
    p_train.add_argument("--obj-ref-kp-orient", type=float, default=None,
                         help="Object orientation PD torque Kp (default: 10%% of --obj-ref-kp)")
    p_train.add_argument("--obj-ref-kd-orient", type=float, default=None,
                         help="Object orientation PD torque Kd (default: 10%% of --obj-ref-kd)")
    p_train.add_argument("--obj-ref-decay-start", type=int, default=0,
                         help="Epoch to start decaying obj-ref-kp (before this, full Kp)")
    p_train.add_argument("--obj-ref-decay-end", type=int, default=0,
                         help="Epoch when obj-ref-kp reaches 0 (linear decay from start to end)")
    p_train.add_argument("--obj-term-threshold", type=float, default=0.0,
                         help="Object early-termination distance threshold in metres (0=disabled). "
                              "Reset episode when object drifts beyond this distance from reference.")
    p_train.add_argument("--obj-reward-term-threshold", type=float, default=0.0,
                         help="Object reward early-termination threshold (0=disabled). "
                              "Terminate episode when r_obj stays below this value for N consecutive steps.")
    p_train.add_argument("--obj-reward-term-steps", type=int, default=5,
                         help="Number of consecutive steps r_obj must be below threshold to trigger termination (default 5)")
    p_train.add_argument("--contact-reward-weight", type=float, default=0.0,
                         help="Weight for contact-maintenance reward (0=disabled). "
                              "Encourages keeping init-frame hand-object contacts.")
    p_train.add_argument("--contact-warmup-steps", type=int, default=3,
                         help="Number of simulation steps before recording init contacts")
    p_train.add_argument("--no-random-init", action="store_true",
                         help="Force starting from frame 0 (override config random_init=True)")
    p_train.add_argument("--episode-length", type=int, default=None,
                         help="Override episode length from config (e.g. 30 for short debug runs)")
    p_train.add_argument("--max-depenetration-velocity", type=float, default=10.0,
                         help="PhysX max depenetration velocity (default 10, was 1000)")
    p_train.add_argument("--num-position-iterations", type=int, default=4,
                         help="PhysX solver position iterations (default 4)")
    p_train.add_argument("--init-settle-steps", type=int, default=0,
                         help="Physics-only settle steps after reset to resolve interpenetration (0=disabled)")
    p_train.add_argument("--settle-attract-steps", type=int, default=0,
                         help="Extra attract steps after settle repulsion to increase hand-object contact (0=disabled)")
    p_train.add_argument("--settle-attract-force", type=float, default=5.0,
                         help="Force magnitude (N) pulling non-contacting finger links toward object during attract phase")
    p_train.add_argument("--settle-attract-radius", type=float, default=0.08,
                         help="Max distance (m) from object COM for attract force to apply")
    p_train.add_argument("--init-settle-dump-dir", default=None,
                         help="Directory to dump hand-object contact detail images after init settle")
    p_train.add_argument("--settle-adhesion-kp", type=float, default=0.0,
                         help="Spring stiffness (N/m) for adhesion forces on settle-detected contacts (0=disabled). "
                              "After settle, hand links in contact with the object are anchored; "
                              "during simulation, spring forces pull them toward the anchor points.")
    p_train.add_argument("--action-scale-factor", type=float, default=1.0,
                         help="Scale factor for action residual range (1.0=full joint range, "
                              "0.1=10%% of joint range). Smaller values limit how far policy "
                              "can deviate from reference pose per step.")
    p_train.add_argument("--vel-reward-weight", type=float, default=0.0,
                         help="Weight for velocity tracking reward (0=disabled). "
                              "Penalises link velocity deviation from reference motion.")
    p_train.add_argument("--hand-orient-weight-scale", type=float, default=1.0,
                         help="Scale factor for hand link orientation tracking weights "
                              "(applied to key_link_weights_orient). <1 = looser hand tracking.")
    p_train.add_argument("--hand-pos-related-weight-scale", type=float, default=1.0,
                         help="Scale factor for hand-object relative position weights "
                              "(applied to key_link_weights_pos_related). <1 = looser hand-object tracking.")

    # test
    p_test = sub.add_parser("test", help="Visual test")
    p_test.add_argument("--output-dir", required=True)
    p_test.add_argument("--ckpt", default=None)
    p_test.add_argument("--device", type=int, default=0)
    p_test.add_argument("--export-poses", default=None, help="Export pose pickle file")
    p_test.add_argument("--save-video", default=None,
                         help="Record a rollout video and save to this path")
    p_test.add_argument("--video-layout", choices=["grid", "front"], default="grid",
                         help="Video layout: 'grid' = 2x2 (front/left/right/top), 'front' = front-view only")
    p_test.add_argument("--export-smplx", action="store_true",
                         help="Export SMPLX params from the same rollout as --save-video (requires --save-video)")
    p_test.add_argument("--smpl-model-path", default=os.path.expanduser("~/work/assets/smpl-models"))
    p_test.add_argument("--debug", action="store_true", help="Enable verbose debug logging")
    p_test.add_argument("--dynamic-object", action="store_true",
                         help="Make object dynamic (driven by contact forces)")
    p_test.add_argument("--obj-ref-kp", type=float, default=0.0,
                         help="Object reference PD force Kp (0=disabled)")
    p_test.add_argument("--obj-ref-kd", type=float, default=0.0,
                         help="Object reference PD force Kd")
    p_test.add_argument("--obj-ref-kp-orient", type=float, default=None,
                         help="Object orientation PD torque Kp (default: 10%% of --obj-ref-kp)")
    p_test.add_argument("--obj-ref-kd-orient", type=float, default=None,
                         help="Object orientation PD torque Kd (default: 10%% of --obj-ref-kd)")
    p_test.add_argument("--obj-term-threshold", type=float, default=0.0,
                         help="Object early-termination distance threshold in metres (0=disabled)")
    p_test.add_argument("--obj-reward-term-threshold", type=float, default=0.0,
                         help="Object reward early-termination threshold (0=disabled)")
    p_test.add_argument("--obj-reward-term-steps", type=int, default=5,
                         help="Number of consecutive steps r_obj must be below threshold to trigger termination")
    p_test.add_argument("--contact-reward-weight", type=float, default=0.0,
                         help="Weight for contact-maintenance reward (0=disabled)")
    p_test.add_argument("--contact-warmup-steps", type=int, default=3,
                         help="Number of simulation steps before recording init contacts")
    p_test.add_argument("--no-random-init", action="store_true",
                         help="Force starting from frame 0 (override config random_init=True)")
    p_test.add_argument("--episode-length", type=int, default=None,
                         help="Override episode length from config")
    p_test.add_argument("--max-depenetration-velocity", type=float, default=10.0,
                         help="PhysX max depenetration velocity (default 10)")
    p_test.add_argument("--num-position-iterations", type=int, default=4,
                         help="PhysX solver position iterations (default 4)")
    p_test.add_argument("--init-settle-steps", type=int, default=0,
                         help="Physics-only settle steps after reset to resolve interpenetration (0=disabled)")
    p_test.add_argument("--settle-attract-steps", type=int, default=0,
                         help="Extra attract steps after settle repulsion to increase hand-object contact (0=disabled)")
    p_test.add_argument("--settle-attract-force", type=float, default=5.0,
                         help="Force magnitude (N) pulling non-contacting finger links toward object during attract phase")
    p_test.add_argument("--settle-attract-radius", type=float, default=0.08,
                         help="Max distance (m) from object COM for attract force to apply")
    p_test.add_argument("--init-settle-dump-dir", default=None,
                         help="Directory to dump hand-object contact detail images after init settle")
    p_test.add_argument("--settle-adhesion-kp", type=float, default=0.0,
                         help="Spring stiffness (N/m) for adhesion forces on settle-detected contacts (0=disabled)")
    p_test.add_argument("--hand-orient-weight-scale", type=float, default=1.0,
                         help="Scale factor for hand link orientation tracking weights")
    p_test.add_argument("--hand-pos-related-weight-scale", type=float, default=1.0,
                         help="Scale factor for hand-object relative position weights")
    p_test.add_argument("--action-scale-factor", type=float, default=1.0,
                         help="Scale factor for action magnitude (must match training)")

    # export
    p_export = sub.add_parser("export", help="Export results to SMPLX format")
    p_export.add_argument("--output-dir", required=True)
    p_export.add_argument("--ckpt", required=True)
    p_export.add_argument("--device", type=int, default=0)
    p_export.add_argument("--smpl-model-path", default=os.path.expanduser("~/work/assets/smpl-models"))
    p_export.add_argument("--debug", action="store_true", help="Enable verbose debug logging")
    p_export.add_argument("--dynamic-object", action="store_true",
                         help="Make object dynamic (driven by contact forces)")
    p_export.add_argument("--obj-ref-kp", type=float, default=0.0,
                         help="Object reference PD force Kp (0=disabled)")
    p_export.add_argument("--obj-ref-kd", type=float, default=0.0,
                         help="Object reference PD force Kd")
    p_export.add_argument("--obj-ref-kp-orient", type=float, default=None,
                         help="Object orientation PD torque Kp (default: 10%% of --obj-ref-kp)")
    p_export.add_argument("--obj-ref-kd-orient", type=float, default=None,
                         help="Object orientation PD torque Kd (default: 10%% of --obj-ref-kd)")
    p_export.add_argument("--obj-term-threshold", type=float, default=0.0,
                         help="Object early-termination distance threshold in metres (0=disabled)")
    p_export.add_argument("--obj-reward-term-threshold", type=float, default=0.0,
                         help="Object reward early-termination threshold (0=disabled)")
    p_export.add_argument("--obj-reward-term-steps", type=int, default=5,
                         help="Number of consecutive steps r_obj must be below threshold to trigger termination")
    p_export.add_argument("--contact-reward-weight", type=float, default=0.0,
                         help="Weight for contact-maintenance reward (0=disabled)")
    p_export.add_argument("--contact-warmup-steps", type=int, default=3,
                         help="Number of simulation steps before recording init contacts")
    p_export.add_argument("--no-random-init", action="store_true",
                         help="Force starting from frame 0 (override config random_init=True)")
    p_export.add_argument("--episode-length", type=int, default=None,
                         help="Override episode length from config")
    p_export.add_argument("--max-depenetration-velocity", type=float, default=10.0,
                         help="PhysX max depenetration velocity (default 10)")
    p_export.add_argument("--num-position-iterations", type=int, default=4,
                         help="PhysX solver position iterations (default 4)")
    p_export.add_argument("--init-settle-steps", type=int, default=0,
                         help="Physics-only settle steps after reset to resolve interpenetration (0=disabled)")
    p_export.add_argument("--settle-attract-steps", type=int, default=0,
                         help="Extra attract steps after settle repulsion to increase hand-object contact (0=disabled)")
    p_export.add_argument("--settle-attract-force", type=float, default=5.0,
                         help="Force magnitude (N) pulling non-contacting finger links toward object during attract phase")
    p_export.add_argument("--settle-attract-radius", type=float, default=0.08,
                         help="Max distance (m) from object COM for attract force to apply")
    p_export.add_argument("--init-settle-dump-dir", default=None,
                         help="Directory to dump hand-object contact detail images after init settle")
    p_export.add_argument("--settle-adhesion-kp", type=float, default=0.0,
                         help="Spring stiffness (N/m) for adhesion forces on settle-detected contacts (0=disabled)")
    p_export.add_argument("--hand-orient-weight-scale", type=float, default=1.0,
                         help="Scale factor for hand link orientation tracking weights")
    p_export.add_argument("--hand-pos-related-weight-scale", type=float, default=1.0,
                         help="Scale factor for hand-object relative position weights")
    p_export.add_argument("--action-scale-factor", type=float, default=1.0,
                         help="Scale factor for action magnitude (must match training)")

    args = parser.parse_args()
    if args.command == "prepare":
        cmd_prepare(args)
    elif args.command == "preview":
        cmd_preview(args)
    elif args.command == "train":
        cmd_train(args)
    elif args.command == "test":
        cmd_test(args)
    elif args.command == "export":
        cmd_export(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
