"""IsaacGym RL environment for physics-based motion tracking.

Y-up coordinate system (matching SMPLX / OpenGL convention).

Architecture:
    Env (base) → ICCGANHumanoid (observation / discriminator infra) → TrackingHumanoid
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Union

import os
import numpy as np
import torch
from isaacgym import gymapi, gymtorch

from .utils import (
    heading_yup, axang2quat, rotatepoint, quatconj, quatmultiply,
    quatdiff_normalized, quat2axang, expmap2quat, quat2expmap,
)

UP_AXIS = 1  # Y-up


def parse_kwarg(kwargs: dict, key: str, default):
    return kwargs[key] if key in kwargs else default


# ============================================================================
# Base environment
# ============================================================================

class Env:
    CAMERA_POS = (3, 2.0, 3)
    CAMERA_FOLLOWING = True

    def __init__(
        self,
        n_envs: int,
        fps: int = 30,
        frameskip: int = 2,
        episode_length: Optional[Union[Callable, int]] = 300,
        control_mode: str = "position",
        substeps: int = 2,
        compute_device: int = 0,
        graphics_device: Optional[int] = None,
        character_model: Optional[list] = None,
        ground_y: float = 0.0,
        **kwargs,
    ):
        self.viewer = None
        assert control_mode in ("position", "torque", "free")
        self.frameskip = frameskip
        self.fps = fps
        self.step_time = 1.0 / self.fps
        self.substeps = substeps
        self.control_mode = control_mode
        self.episode_length = episode_length
        self.device = torch.device(compute_device)
        self.camera_pos = self.CAMERA_POS
        self.camera_following = self.CAMERA_FOLLOWING
        self.debug = kwargs.pop("debug", False)
        self.dynamic_object = kwargs.pop("dynamic_object", False)
        self.obj_ref_kp = kwargs.pop("obj_ref_kp", 0.0)
        self.obj_ref_kd = kwargs.pop("obj_ref_kd", 0.0)
        self.obj_ref_kp_orient = kwargs.pop("obj_ref_kp_orient", None)  # None → auto
        self.obj_ref_kd_orient = kwargs.pop("obj_ref_kd_orient", None)  # None → auto
        self.obj_term_threshold = kwargs.pop("obj_term_threshold", 0.0)
        self.obj_reward_term_threshold = kwargs.pop("obj_reward_term_threshold", 0.0)
        self.obj_reward_term_steps = kwargs.pop("obj_reward_term_steps", 5)
        self.contact_reward_weight = kwargs.pop("contact_reward_weight", 0.0)
        self.contact_warmup_steps = kwargs.pop("contact_warmup_steps", 3)
        self.max_depenetration_velocity = kwargs.pop("max_depenetration_velocity", 10.0)
        self.num_position_iterations = kwargs.pop("num_position_iterations", 4)
        self.init_settle_steps = kwargs.pop("init_settle_steps", 0)
        self.settle_attract_steps = kwargs.pop("settle_attract_steps", 0)
        self.settle_attract_force = kwargs.pop("settle_attract_force", 5.0)
        self.settle_attract_radius = kwargs.pop("settle_attract_radius", 0.08)
        self.init_settle_dump_dir = kwargs.pop("init_settle_dump_dir", None)
        self.settle_adhesion_kp = kwargs.pop("settle_adhesion_kp", 0.0)
        self.action_scale_factor = kwargs.pop("action_scale_factor", 1.0)
        self.vel_reward_weight = kwargs.pop("vel_reward_weight", 0.0)
        self.ground_y = ground_y
        if graphics_device is None:
            graphics_device = compute_device
        self.character_model = character_model or []
        if isinstance(self.character_model, str):
            self.character_model = [self.character_model]

        sim_params = self._setup_sim_params()
        self.gym = gymapi.acquire_gym()
        self.sim = self.gym.create_sim(compute_device, graphics_device, gymapi.SIM_PHYSX, sim_params)
        self._add_ground()
        self.envs, self.actors, self.actuated_dofs = self._create_envs(n_envs)
        n_actors_per_env = self.gym.get_actor_count(self.envs[0])
        self.actor_ids = torch.arange(
            n_actors_per_env * len(self.envs), dtype=torch.int32, device=self.device
        ).view(len(self.envs), -1)

        controllable_actors = []
        for i in range(n_actors_per_env):
            if self.gym.get_actor_dof_count(self.envs[0], i) > 0:
                controllable_actors.append(i)
        self.actor_ids_having_dofs = (
            n_actors_per_env * torch.arange(len(self.envs), dtype=torch.int32, device=self.device).unsqueeze(-1)
            + torch.tensor(controllable_actors, dtype=torch.int32, device=self.device).unsqueeze(-2)
        )
        self._setup_action_normalizer()
        self._create_tensors()

        self.gym.prepare_sim(self.sim)
        self.root_tensor.fill_(0)
        self.gym.set_actor_root_state_tensor(self.sim, gymtorch.unwrap_tensor(self.root_tensor))
        self.joint_tensor.fill_(0)
        self.gym.set_dof_state_tensor(self.sim, gymtorch.unwrap_tensor(self.joint_tensor))
        self.root_updated_actors, self.dof_updated_actors = [], []
        self._refresh_tensors()
        self.train()
        self.viewer_pause = False
        self.viewer_advance = False

        self.simulation_step = 0
        self.lifetime = torch.zeros(len(self.envs), dtype=torch.int64, device=self.device)
        self.done = torch.ones(len(self.envs), dtype=torch.bool, device=self.device)
        self.info = dict(lifetime=self.lifetime)

        self.act_dim = self.action_scale.size(-1)
        self.ob_dim = self.observe().size(-1)
        self.rew_dim = self.reward().size(-1)

        for i in range(n_actors_per_env):
            rb = self.gym.get_actor_rigid_body_dict(self.envs[0], i)
            if self.debug:
                print("Links", sorted(rb.items(), key=lambda x: x[1]), len(rb))
            dof = self.gym.get_actor_dof_dict(self.envs[0], i)
            if self.debug:
                print("Joints", sorted(dof.items(), key=lambda x: x[1]), len(dof))

    def __del__(self):
        if hasattr(self, "viewer") and self.viewer is not None:
            self.gym.destroy_viewer(self.viewer)
        if hasattr(self, "sim"):
            self.gym.destroy_sim(self.sim)

    def eval(self):
        self.training = False

    def train(self):
        self.training = True

    # -----------------------------------------------------------------------
    # Sim setup
    # -----------------------------------------------------------------------

    def _setup_sim_params(self, physx_params=None):
        p = gymapi.SimParams()
        p.dt = self.step_time / self.frameskip
        p.substeps = self.substeps
        p.up_axis = gymapi.UP_AXIS_Y
        p.gravity = gymapi.Vec3(0.0, -9.81, 0.0)
        p.num_client_threads = 0
        p.physx.num_threads = 4
        p.physx.solver_type = 1
        p.physx.num_subscenes = 4
        p.physx.num_position_iterations = self.num_position_iterations
        p.physx.num_velocity_iterations = 0
        p.physx.contact_offset = 0.01
        p.physx.rest_offset = 0.0
        p.physx.bounce_threshold_velocity = 0.2
        p.physx.max_depenetration_velocity = self.max_depenetration_velocity
        p.physx.default_buffer_size_multiplier = 5.0
        p.physx.max_gpu_contact_pairs = 8 * 1024 * 1024
        p.physx.contact_collection = gymapi.ContactCollection(gymapi.ContactCollection.CC_LAST_SUBSTEP)
        if physx_params:
            for k, v in physx_params.items():
                setattr(p.physx, k, v)
        p.use_gpu_pipeline = True
        p.physx.use_gpu = True
        return p

    def _add_ground(self):
        plane = gymapi.PlaneParams()
        plane.normal = gymapi.Vec3(0.0, 1.0, 0.0)
        plane.distance = -self.ground_y
        plane.static_friction = 1.0
        plane.dynamic_friction = 1.0
        plane.restitution = 0
        self.gym.add_ground(self.sim, plane)

    def _create_envs(self, n: int, start_height: float = 0.89):
        if self.control_mode == "position":
            control_mode = gymapi.DOF_MODE_POS
        elif self.control_mode == "torque":
            control_mode = gymapi.DOF_MODE_EFFORT
        else:
            control_mode = gymapi.DOF_MODE_NONE

        envs, actors = [], []
        env_spacing = 3
        actor_assets, controllable_dofs = [], []
        for character_model in self.character_model:
            asset_opt = gymapi.AssetOptions()
            asset_opt.angular_damping = 0.01
            asset_opt.max_angular_velocity = 100.0
            asset_opt.default_dof_drive_mode = int(gymapi.DOF_MODE_NONE)
            asset_opt.vhacd_enabled = True
            asset_opt.vhacd_params.max_convex_hulls = 32
            asset_opt.vhacd_params.max_num_vertices_per_ch = 64
            asset_opt.vhacd_params.resolution = 300000
            # Objects (URDF): kinematic or dynamic depending on setting.
            if character_model.endswith(".urdf"):
                asset_opt.angular_damping = 2
                if not self.dynamic_object:
                    # Kinematic: position is set via root_tensor each step
                    asset_opt.fix_base_link = True
                    asset_opt.disable_gravity = True
                else:
                    # Dynamic: object is driven by physics (contact forces)
                    asset_opt.fix_base_link = False
                    asset_opt.disable_gravity = False
            asset = self.gym.load_asset(
                self.sim,
                os.path.abspath(os.path.dirname(character_model)),
                os.path.basename(character_model),
                asset_opt,
            )
            actor_assets.append(asset)
            controllable_dofs.append(list(range(self.gym.get_asset_dof_count(asset))))

        spacing_lower = gymapi.Vec3(-env_spacing, -env_spacing, -env_spacing)
        spacing_upper = gymapi.Vec3(env_spacing, env_spacing, env_spacing)
        n_per_row = int(n ** 0.5)
        start_pose = gymapi.Transform()
        start_pose.p = gymapi.Vec3(0.0, start_height, 0.0)
        start_pose.r = gymapi.Quat(0.0, 0.0, 0.0, 1.0)

        total_rigids = sum(self.gym.get_asset_rigid_body_count(a) for a in actor_assets)
        total_shapes = sum(self.gym.get_asset_rigid_shape_count(a) for a in actor_assets)

        actuated_dofs = []
        for env_id in range(n):
            env = self.gym.create_env(self.sim, spacing_lower, spacing_upper, n_per_row)
            self.gym.begin_aggregate(env, total_rigids, total_shapes, True)
            for aid, (asset, dofs) in enumerate(zip(actor_assets, controllable_dofs)):
                actor = self.gym.create_actor(
                    env, asset, start_pose, f"actor{env_id}_{aid}", env_id, -1, 0
                )
                dof_prop = self.gym.get_asset_dof_properties(asset)
                for k in range(len(dof_prop)):
                    if k in dofs:
                        dof_prop[k]["driveMode"] = control_mode
                    else:
                        dof_prop[k]["driveMode"] = gymapi.DOF_MODE_NONE
                        dof_prop[k]["stiffness"] = 0
                        dof_prop[k]["damping"] = 0
                self.gym.set_actor_dof_properties(env, actor, dof_prop)
                if env_id == n - 1:
                    actors.append(actor)
                    actuated_dofs.append(dofs)
            self.gym.end_aggregate(env)
            envs.append(env)
        return envs, actors, actuated_dofs

    def _setup_action_normalizer(self):
        actuated_dof = []
        dof_cnts = 0
        action_lower, action_upper, action_scale = [], [], []
        for i, dofs in zip(range(self.gym.get_actor_count(self.envs[0])), self.actuated_dofs):
            actor = self.gym.get_actor_handle(self.envs[0], i)
            dof_prop = self.gym.get_actor_dof_properties(self.envs[0], actor)
            if len(dof_prop) < 1:
                continue
            action_lower.extend([min(dof_prop["lower"][j], dof_prop["upper"][j]) for j in dofs])
            action_upper.extend([max(dof_prop["lower"][j], dof_prop["upper"][j]) for j in dofs])
            action_scale.extend([2] * len(dofs))
            for j in dofs:
                actuated_dof.append(dof_cnts + j)
            dof_cnts += len(dof_prop)
        action_offset = 0.5 * np.add(action_upper, action_lower)
        action_scale *= 0.5 * np.subtract(action_upper, action_lower)
        # Apply user-controlled scale factor to limit max residual
        action_scale *= self.action_scale_factor
        self.action_offset = torch.tensor(action_offset, dtype=torch.float32, device=self.device)
        self.action_scale = torch.tensor(action_scale, dtype=torch.float32, device=self.device)
        self.actuated_dofs = torch.tensor(actuated_dof, dtype=torch.int64, device=self.device)

    def _create_tensors(self):
        root_tensor = self.gym.acquire_actor_root_state_tensor(self.sim)
        root_tensor = gymtorch.wrap_tensor(root_tensor)
        self.root_tensor = root_tensor.view(len(self.envs), -1, 13)

        num_links = self.gym.get_env_rigid_body_count(self.envs[0])
        link_tensor = self.gym.acquire_rigid_body_state_tensor(self.sim)
        link_tensor = gymtorch.wrap_tensor(link_tensor)
        self.link_tensor = link_tensor.view(len(self.envs), num_links, -1)

        num_dof = self.gym.get_env_dof_count(self.envs[0])
        joint_tensor = self.gym.acquire_dof_state_tensor(self.sim)
        joint_tensor = gymtorch.wrap_tensor(joint_tensor)
        self.joint_tensor = joint_tensor.view(len(self.envs), num_dof, -1)

        contact_force_tensor = self.gym.acquire_net_contact_force_tensor(self.sim)
        contact_force_tensor = gymtorch.wrap_tensor(contact_force_tensor)
        self.contact_force_tensor = contact_force_tensor.view(len(self.envs), -1, 3)

        # Force/torque tensors for applying external forces to rigid bodies
        # Shape: (n_envs * num_links, 3) — flattened across envs
        n_total_bodies = len(self.envs) * num_links
        self.rb_force_tensor = torch.zeros((n_total_bodies, 3), dtype=torch.float32, device=self.device)
        self.rb_torque_tensor = torch.zeros((n_total_bodies, 3), dtype=torch.float32, device=self.device)
        self.n_links_per_env = num_links

        if self.actuated_dofs.size(-1) == self.joint_tensor.size(1):
            self.action_tensor = None
        else:
            self.action_tensor = torch.zeros_like(self.joint_tensor[..., 0])

    def _refresh_tensors(self):
        self.gym.refresh_dof_state_tensor(self.sim)
        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_rigid_body_state_tensor(self.sim)
        self.gym.refresh_net_contact_force_tensor(self.sim)

    # -----------------------------------------------------------------------
    # Environment interface
    # -----------------------------------------------------------------------

    def process_actions(self, actions):
        a = actions * self.action_scale + self.action_offset
        if self.action_tensor is None:
            return a
        self.action_tensor[:, self.actuated_dofs] = a
        return self.action_tensor

    def reset(self):
        self.lifetime.zero_()
        self.done.fill_(True)
        self.info = dict(lifetime=self.lifetime)
        self.request_quit = False
        self.obs = None

    def reset_done(self):
        if not self.viewer_pause:
            env_ids = torch.nonzero(self.done).view(-1)
            if len(env_ids):
                self.reset_envs(env_ids)
                if len(env_ids) == len(self.envs) or self.obs is None:
                    self.obs = self.observe()
                else:
                    self.obs[env_ids] = self.observe(env_ids)
        return self.obs, self.info

    def reset_envs(self, env_ids):
        ref_root, ref_link, ref_joint = self.init_state(env_ids)
        self.root_tensor[env_ids] = ref_root
        self.link_tensor[env_ids] = ref_link
        if self.action_tensor is None:
            self.joint_tensor[env_ids] = ref_joint
        else:
            self.joint_tensor[env_ids.unsqueeze(-1), self.actuated_dofs] = ref_joint
        self.root_updated_actors.append(self.actor_ids[env_ids].flatten())
        self.dof_updated_actors.append(self.actor_ids_having_dofs[env_ids].flatten())
        self.lifetime[env_ids] = 0
        self.init_contact_mask[env_ids] = False
        self.adhesion_mask[env_ids] = False
        self._obj_low_count[env_ids] = 0

        # === DEBUG LOG ===
        if self.debug and 0 in env_ids:
            _i = (env_ids == 0).nonzero(as_tuple=True)[0][0].item()
            _rr = ref_root[_i, 0]  # humanoid root
            _jpos = ref_joint[_i, :, 0] if ref_joint.dim() == 3 else ref_joint[_i]
            print(f"[DBG reset_envs] env0: root_pos={_rr[:3].tolist()}, root_orient={_rr[3:7].tolist()}, "
                  f"root_linvel={_rr[7:10].tolist()}, root_angvel={_rr[10:13].tolist()}")
            print(f"[DBG reset_envs] env0: joint_pos stats: min={_jpos.min().item():.4f}, max={_jpos.max().item():.4f}, "
                  f"mean={_jpos.mean().item():.4f}, std={_jpos.std().item():.4f}, first5={_jpos[:5].tolist()}")
            if ref_root.size(1) > 1:
                _or = ref_root[_i, 1]  # object root
                print(f"[DBG reset_envs] env0: obj_root_pos={_or[:3].tolist()}, obj_root_orient={_or[3:7].tolist()}")
        # === END DEBUG ===

        # Init settle: run physics-only steps to resolve interpenetration
        if self.init_settle_steps > 0 and self.has_objects:
            self._run_init_settle(env_ids, ref_root, ref_link, ref_joint)

    def _run_init_settle(self, env_ids, ref_root, ref_link, ref_joint):
        """Resolve interpenetration while preserving hand-object contact.

        Strategy: "physics settle with clamped deviation"
        - Let PhysX naturally resolve penetration via collision response.
        - After each sim step, clamp hand DOFs so they can't deviate from the
          reference by more than a gradually increasing budget.
        - Non-hand DOFs and root/object states are reset to reference each step.
        - This keeps fingers close to the reference grasp while allowing just
          enough movement to escape penetration.

        The max_deviation budget starts at 0 and grows linearly each step,
        so the first few steps only allow tiny corrections and later steps
        permit larger ones if penetration is deep.

        Results are cached per (motion_id, motion_time) so settle only runs once
        per unique initial frame.
        """
        n_settle = self.init_settle_steps
        if n_settle <= 0:
            return

        # Reference joint positions (K, n_dofs)
        if ref_joint.dim() == 3:
            ref_joint_pos = ref_joint[:, :, 0].clone()
        else:
            ref_joint_pos = ref_joint.clone()

        # Build hand DOF indices set for clamping
        hand_dof_set = self._get_hand_dof_indices()

        # --- Cache lookup ---
        # Try to apply cached settle results for each env.
        # Cache key: (motion_id, motion_time_rounded)
        if not hasattr(self, '_settle_cache'):
            self._settle_cache = {}

        env_ids_np = env_ids.cpu().numpy()
        uncached_mask = []  # indices into env_ids that need computation
        for i, eid in enumerate(env_ids_np):
            mid = int(self.tracking_motion_ids[eid])
            mt = round(float(self.tracking_motion_times[eid]), 6)
            cache_key = (mid, mt)
            if cache_key in self._settle_cache:
                # Apply cached hand DOF deltas and adhesion data
                cache_entry = self._settle_cache[cache_key]
                # Support both old (dict of deltas) and new (dict with 'deltas' key) cache formats
                if isinstance(cache_entry, dict) and 'deltas' in cache_entry:
                    cached_deltas = cache_entry['deltas']
                    self.adhesion_mask[eid] = cache_entry['adhesion_mask'].to(self.device)
                    self.adhesion_anchor_local[eid] = cache_entry['adhesion_anchor_local'].to(self.device)
                else:
                    cached_deltas = cache_entry
                for di, delta in cached_deltas.items():
                    self.joint_tensor[eid, di, 0] += delta
                self.dof_updated_actors.append(self.actor_ids_having_dofs[eid:eid+1].flatten())
                # Update PD targets
                if hasattr(self, 'target_joint_pos'):
                    if self.action_tensor is None:
                        self.target_joint_pos[eid] = self.joint_tensor[eid, :, 0]
                    else:
                        self.target_joint_pos[eid] = self.joint_tensor[eid, self.actuated_dofs, 0]
            else:
                uncached_mask.append(i)

        if not uncached_mask:
            if self.debug:
                print(f"[DBG init_settle] All {len(env_ids)} envs served from cache")
            return

        # Only run settle for uncached envs
        settle_local_ids = torch.tensor(uncached_mask, dtype=torch.long, device=self.device)
        settle_env_ids = env_ids[settle_local_ids]
        settle_ref_root = ref_root[settle_local_ids]
        settle_ref_joint_pos = ref_joint_pos[settle_local_ids]

        if self.debug:
            print(f"[DBG init_settle] Cache hit: {len(env_ids) - len(uncached_mask)}, "
                  f"computing: {len(uncached_mask)}")

        # Per-step deviation budget (radians) — grows linearly
        # e.g. 10 steps: step0=0.02, step9=0.20
        dev_per_step = 0.02  # how much extra deviation each step allows

        # Set PD targets to reference pose (hold pose during settle)
        if hasattr(self, 'target_joint_pos'):
            for ei, eid in enumerate(settle_env_ids):
                self.target_joint_pos[eid] = settle_ref_joint_pos[ei]
            self.gym.set_dof_position_target_tensor(
                self.sim, gymtorch.unwrap_tensor(self.target_joint_pos.contiguous())
            )

        # Prepare per-step image dumping if dump_dir is set
        _dump_steps = self.init_settle_dump_dir and 0 in env_ids
        if _dump_steps:
            _step_dump_dir = os.path.join(self.init_settle_dump_dir, "steps")
            os.makedirs(_step_dump_dir, exist_ok=True)
            # Dump the initial state (step -1, before any settle)
            self._dump_settle_step_image(0, _step_dump_dir, "settle", -1)

        for s in range(n_settle):
            # Reset root states (humanoid + object) to reference each step
            # This prevents the body from drifting; only DOFs evolve.
            for ei, eid in enumerate(settle_env_ids):
                self.root_tensor[eid] = settle_ref_root[ei]
                self.root_tensor[eid, :, 7:13] = 0.0  # zero velocities
                # Reset non-hand DOFs to reference (keep body pose stable)
                if self.action_tensor is None:
                    self.joint_tensor[eid, :, 0] = settle_ref_joint_pos[ei]
                else:
                    self.joint_tensor[eid, self.actuated_dofs, 0] = settle_ref_joint_pos[ei]
                self.joint_tensor[eid, :, 1] = 0.0  # zero velocities
            self.root_updated_actors.append(self.actor_ids[settle_env_ids].flatten())
            self.dof_updated_actors.append(self.actor_ids_having_dofs[settle_env_ids].flatten())

            # Commit state
            if self.root_updated_actors:
                actor_ids = torch.unique(torch.cat(self.root_updated_actors))
                self.gym.set_actor_root_state_tensor_indexed(
                    self.sim, gymtorch.unwrap_tensor(self.root_tensor),
                    gymtorch.unwrap_tensor(actor_ids), actor_ids.numel(),
                )
                self.root_updated_actors.clear()
            if self.dof_updated_actors:
                actor_ids = torch.unique(torch.cat(self.dof_updated_actors))
                self.gym.set_dof_state_tensor_indexed(
                    self.sim, gymtorch.unwrap_tensor(self.joint_tensor),
                    gymtorch.unwrap_tensor(actor_ids), actor_ids.numel(),
                )
                self.dof_updated_actors.clear()

            # Simulate one step — PhysX resolves collisions
            self.gym.simulate(self.sim)
            self.gym.fetch_results(self.sim, True)
            self._refresh_tensors()

            # Clamp hand DOFs: limit deviation from reference
            max_dev = dev_per_step * (s + 1)
            for ei, eid in enumerate(settle_env_ids):
                for di in hand_dof_set:
                    ref_val = settle_ref_joint_pos[ei, di]
                    cur_val = self.joint_tensor[eid, di, 0]
                    clamped = torch.clamp(cur_val, ref_val - max_dev, ref_val + max_dev)
                    self.joint_tensor[eid, di, 0] = clamped

            if self.debug and s % 3 == 0:
                hand_idx = self.hand_link_indices
                hand_forces = self.contact_force_tensor[settle_env_ids][:, hand_idx, :]
                force_mag = hand_forces.norm(dim=-1)
                print(f"[DBG init_settle] step {s}: max_dev={max_dev:.3f}rad "
                      f"max_hand_force={force_mag.max().item():.1f}N")

            # Per-step image dump
            if _dump_steps:
                self._dump_settle_step_image(0, _step_dump_dir, "settle", s)

        # --- Attract phase: CCD IK to pull non-contacting fingertips toward object ---
        # After settle, we have a decent hand pose. Now use inverse kinematics
        # to adjust only the fingers that are NOT in contact, pulling their tips
        # toward the nearest object surface point. Already-contacting fingers
        # are frozen, preserving the grasp achieved during settle.
        attract_radius = self.settle_attract_radius
        n_ik_iters = self.settle_attract_steps  # reuse param as IK iteration count
        if n_ik_iters > 0 and self.has_objects:
            # Load object mesh for closest-point queries
            import trimesh as _trimesh
            obj_trimesh = None
            for cm in self.character_model:
                if cm.endswith(".urdf"):
                    obj_dir = os.path.dirname(os.path.abspath(cm))
                    for candidate in ["object.obj", "object.ply", "object.stl"]:
                        mesh_path = os.path.join(obj_dir, candidate)
                        if os.path.isfile(mesh_path):
                            obj_trimesh = _trimesh.load(mesh_path, force="mesh", process=False)
                            break
                    break

            if obj_trimesh is None:
                print("[WARN settle_attract] Could not load object mesh — skipping IK attract")
            else:
                if self.debug:
                    print(f"[DBG settle_attract_ik] Loaded object mesh "
                          f"({len(obj_trimesh.vertices)} verts)")

                # Build finger chain info from skeleton
                finger_chains = self._build_finger_chains()
                max_dev_ik = dev_per_step * (n_settle + n_ik_iters)

                skeleton_nodes = self.ref_motion.skeleton.nodes

                # --- Iterative IK-simulate loop ---
                # Each round: IK pulls fingers toward object surface, then
                # simulate lets PhysX resolve penetration. Repeating converges
                # to a state where fingers are in contact but not interpenetrating.
                n_attract_rounds = 5  # number of IK-simulate rounds
                ik_iters_schedule = [n_ik_iters] + [max(n_ik_iters // 2, 5)] * (n_attract_rounds - 1)

                for attract_round in range(n_attract_rounds):
                    cur_ik_iters = ik_iters_schedule[min(attract_round, len(ik_iters_schedule) - 1)]

                    for ei, eid in enumerate(settle_env_ids):
                        eid_int = eid.item() if hasattr(eid, 'item') else int(eid)

                        # Determine which fingertip links are already in contact
                        contacting_tips = set()
                        for chain in finger_chains:
                            tip_link = chain["link_indices"][-1]
                            cf = self.contact_force_tensor[eid_int, tip_link, :].abs().max().item()
                            if cf > 0.5:
                                contacting_tips.add(tip_link)

                        # Get object transform for closest-point queries
                        obj_link = self.link_tensor[eid_int, self.n_char_links]
                        obj_pos_np = obj_link[:3].cpu().numpy().astype(np.float64)
                        obj_quat_np = obj_link[3:7].cpu().numpy().astype(np.float64)
                        qx, qy, qz, qw = obj_quat_np
                        R_obj = np.array([
                            [1-2*(qy*qy+qz*qz), 2*(qx*qy-qz*qw),   2*(qx*qz+qy*qw)],
                            [2*(qx*qy+qz*qw),   1-2*(qx*qx+qz*qz), 2*(qy*qz-qx*qw)],
                            [2*(qx*qz-qy*qw),   2*(qy*qz+qx*qw),   1-2*(qx*qx+qy*qy)],
                        ], dtype=np.float64)

                        n_ik_applied = 0
                        for chain in finger_chains:
                            tip_link = chain["link_indices"][-1]
                            tip_name = skeleton_nodes[tip_link] if tip_link < len(skeleton_nodes) else f"link{tip_link}"
                            # Skip fingers already in contact
                            if tip_link in contacting_tips:
                                if eid_int == 0 and attract_round == 0:
                                    print(f"[DBG attract r{attract_round}] {tip_name}: SKIP (already in contact)")
                                continue

                            # Current tip position (world) — from link_tensor (reflects physics)
                            tip_pos_w = self.link_tensor[eid_int, tip_link, :3].cpu().numpy().astype(np.float64)
                            # Closest point on object surface
                            tip_local = (tip_pos_w - obj_pos_np) @ R_obj
                            cp_local, dist, _ = obj_trimesh.nearest.on_surface(tip_local.reshape(1, 3))

                            if eid_int == 0:
                                print(f"[DBG attract r{attract_round}] {tip_name}: "
                                      f"dist_to_surface={dist[0]:.4f}m, radius={attract_radius:.3f}")

                            if dist[0] > attract_radius or dist[0] < 0.001:
                                if eid_int == 0:
                                    reason = "too far" if dist[0] > attract_radius else "already touching"
                                    print(f"[DBG attract r{attract_round}] {tip_name}: SKIP ({reason})")
                                continue
                            target_world = (cp_local[0] @ R_obj.T + obj_pos_np).astype(np.float64)

                            # Run CCD IK for this finger chain
                            self._ccd_ik_finger(
                                eid_int, chain, target_world,
                                settle_ref_joint_pos[ei], max_dev_ik,
                                n_iters=cur_ik_iters,
                            )
                            n_ik_applied += 1

                            if eid_int == 0:
                                # FK verification after IK
                                wrist_link = chain["link_indices"][0]
                                wp = self.link_tensor[eid_int, wrist_link, :3].cpu().numpy().astype(np.float64)
                                wo = self.link_tensor[eid_int, wrist_link, 3:7].cpu().numpy().astype(np.float64)
                                jvals_after = self.joint_tensor[eid_int, :, 0].cpu().numpy().astype(np.float64)
                                fk_pos_after, _ = self._finger_fk(chain, jvals_after, wp, wo)
                                fk_tip_after = fk_pos_after[3]
                                dist_after = np.linalg.norm(fk_tip_after - target_world)
                                print(f"[DBG attract r{attract_round}] {tip_name}: IK done, "
                                      f"dist_to_target: {dist[0]:.4f}m -> {dist_after:.4f}m")

                        if eid_int == 0 or self.debug:
                            print(f"[DBG attract r{attract_round}] env={eid_int} "
                                  f"contacting={len(contacting_tips)}/{len(finger_chains)} "
                                  f"ik_applied={n_ik_applied}")

                    # Commit IK results and simulate one physics step
                    for ei, eid in enumerate(settle_env_ids):
                        self.root_tensor[eid] = settle_ref_root[ei]
                        self.root_tensor[eid, :, 7:13] = 0.0
                        self.joint_tensor[eid, :, 1] = 0.0  # zero velocities
                    self.root_updated_actors.append(self.actor_ids[settle_env_ids].flatten())
                    self.dof_updated_actors.append(self.actor_ids_having_dofs[settle_env_ids].flatten())

                    if self.root_updated_actors:
                        actor_ids_t = torch.unique(torch.cat(self.root_updated_actors))
                        self.gym.set_actor_root_state_tensor_indexed(
                            self.sim, gymtorch.unwrap_tensor(self.root_tensor),
                            gymtorch.unwrap_tensor(actor_ids_t), actor_ids_t.numel(),
                        )
                        self.root_updated_actors.clear()
                    if self.dof_updated_actors:
                        actor_ids_t = torch.unique(torch.cat(self.dof_updated_actors))
                        self.gym.set_dof_state_tensor_indexed(
                            self.sim, gymtorch.unwrap_tensor(self.joint_tensor),
                            gymtorch.unwrap_tensor(actor_ids_t), actor_ids_t.numel(),
                        )
                        self.dof_updated_actors.clear()

                    # Set PD target to IK-adjusted values so PD holds the pose
                    if hasattr(self, 'target_joint_pos'):
                        for ei, eid in enumerate(settle_env_ids):
                            self.target_joint_pos[eid] = self.joint_tensor[eid, :, 0] if self.action_tensor is None else self.joint_tensor[eid, self.actuated_dofs, 0]
                        self.gym.set_dof_position_target_tensor(
                            self.sim, gymtorch.unwrap_tensor(self.target_joint_pos.contiguous())
                        )

                    # Simulate — PhysX resolves any penetration from IK
                    self.gym.simulate(self.sim)
                    self.gym.fetch_results(self.sim, True)
                    self._refresh_tensors()

                    # Clamp hand DOFs to stay within allowed deviation
                    for ei, eid in enumerate(settle_env_ids):
                        for di in hand_dof_set:
                            ref_val = settle_ref_joint_pos[ei, di]
                            cur_val = self.joint_tensor[eid, di, 0]
                            self.joint_tensor[eid, di, 0] = torch.clamp(
                                cur_val, ref_val - max_dev_ik, ref_val + max_dev_ik)

                    if _dump_steps:
                        self._dump_settle_step_image(0, _step_dump_dir, "attract", attract_round)

        # --- Post-settle penetration diagnostics (before collecting deltas) ---
        # At this point link_tensor reflects the last simulate() result
        self._log_post_settle_penetration(settle_env_ids)

        # --- Record adhesion anchors (方案B) ---
        # Detect hand-object contacts and record anchor points in object local frame.
        # During simulation, spring forces will pull these hand links toward their anchors.
        if self.settle_adhesion_kp > 0 and self.has_objects:
            self._record_adhesion_anchors(settle_env_ids)

        # After settling: collect hand DOF deltas and cache them
        settled_hand_deltas = {}  # ei → {di: delta}
        for ei, eid in enumerate(settle_env_ids):
            deltas = {}
            for di in hand_dof_set:
                delta = self.joint_tensor[eid, di, 0].item() - settle_ref_joint_pos[ei, di].item()
                if abs(delta) > 1e-7:
                    deltas[di] = delta
            settled_hand_deltas[ei] = deltas

        # Write to cache (including adhesion data if available)
        for ei, eid in enumerate(settle_env_ids):
            eid_np = eid.item() if hasattr(eid, 'item') else int(eid)
            mid = int(self.tracking_motion_ids[eid_np])
            mt = round(float(self.tracking_motion_times[eid_np]), 6)
            cache_key = (mid, mt)
            cache_entry = {
                'deltas': settled_hand_deltas[ei],
                'adhesion_mask': self.adhesion_mask[eid_np].cpu().clone(),
                'adhesion_anchor_local': self.adhesion_anchor_local[eid_np].cpu().clone(),
            }
            self._settle_cache[cache_key] = cache_entry

        # Reset full state to reference, then apply settled hand DOF values
        for ei, eid in enumerate(settle_env_ids):
            self.root_tensor[eid] = settle_ref_root[ei]
            self.root_tensor[eid, :, 7:13] = 0.0
            if self.action_tensor is None:
                self.joint_tensor[eid, :, 0] = settle_ref_joint_pos[ei]
            else:
                self.joint_tensor[eid, self.actuated_dofs, 0] = settle_ref_joint_pos[ei]
            self.joint_tensor[eid, :, 1] = 0.0
            # Write back settled hand DOF deltas
            for di, delta in settled_hand_deltas[ei].items():
                self.joint_tensor[eid, di, 0] += delta
        self.root_updated_actors.append(self.actor_ids[settle_env_ids].flatten())
        self.dof_updated_actors.append(self.actor_ids_having_dofs[settle_env_ids].flatten())

        # Update PD targets to match settled pose
        if hasattr(self, 'target_joint_pos'):
            for ei, eid in enumerate(settle_env_ids):
                if self.action_tensor is None:
                    self.target_joint_pos[eid] = self.joint_tensor[eid, :, 0]
                else:
                    self.target_joint_pos[eid] = self.joint_tensor[eid, self.actuated_dofs, 0]

        if self.debug:
            delta_vals = []
            for ei in range(len(settle_env_ids)):
                delta_vals.extend(abs(d) for d in settled_hand_deltas[ei].values())
            max_d = max(delta_vals) if delta_vals else 0
            mean_d = sum(delta_vals) / len(delta_vals) if delta_vals else 0
            print(f"[DBG init_settle] Settled {len(settle_env_ids)} envs in {n_settle} steps. "
                  f"Hand DOFs adjusted: {len(delta_vals)}, max={max_d:.4f}rad, mean={mean_d:.4f}rad")

        # Dump hand-object contact detail images
        if self.init_settle_dump_dir and 0 in env_ids:
            self._dump_init_settle_images(0)

    def _log_post_settle_penetration(self, settle_env_ids):
        """Log penetration info after settle: which hand links are inside the object mesh.

        Uses trimesh to check whether each hand link's world position is inside
        the object mesh.  Also reports PhysX contact force for each hand link.
        Only logs for env 0 (or first env in settle_env_ids).
        """
        if not self.has_objects:
            return

        # Load object mesh
        import trimesh as _trimesh
        obj_trimesh = None
        for cm in self.character_model:
            if cm.endswith(".urdf"):
                obj_dir = os.path.dirname(os.path.abspath(cm))
                for candidate in ["object.obj", "object.ply", "object.stl"]:
                    mesh_path = os.path.join(obj_dir, candidate)
                    if os.path.isfile(mesh_path):
                        obj_trimesh = _trimesh.load(mesh_path, force="mesh", process=False)
                        break
                break
        if obj_trimesh is None:
            print("[WARN _log_post_settle_penetration] Could not load object mesh")
            return

        skeleton_nodes = self.ref_motion.skeleton.nodes
        hand_idx = self.hand_link_indices  # list of link indices

        # Only log env 0 (or first settle env)
        eid_int = settle_env_ids[0].item() if hasattr(settle_env_ids[0], 'item') else int(settle_env_ids[0])

        # Object transform
        obj_link = self.link_tensor[eid_int, self.n_char_links]
        obj_pos = obj_link[:3].cpu().numpy().astype(np.float64)
        obj_quat = obj_link[3:7].cpu().numpy().astype(np.float64)
        qx, qy, qz, qw = obj_quat
        R_obj = np.array([
            [1 - 2*(qy*qy + qz*qz), 2*(qx*qy - qz*qw),   2*(qx*qz + qy*qw)],
            [2*(qx*qy + qz*qw),     1 - 2*(qx*qx + qz*qz), 2*(qy*qz - qx*qw)],
            [2*(qx*qz - qy*qw),     2*(qy*qz + qx*qw),     1 - 2*(qx*qx + qy*qy)],
        ], dtype=np.float64)

        # Gather hand link world positions
        hand_positions = self.link_tensor[eid_int, hand_idx, :3].cpu().numpy().astype(np.float64)  # (n_hand, 3)

        # Transform to object local space
        hand_local = (hand_positions - obj_pos) @ R_obj  # (n_hand, 3)

        # Check inside/outside using trimesh
        # nearest.on_surface gives distance; contains checks inside/outside
        try:
            inside_mask = obj_trimesh.contains(hand_local)  # (n_hand,) bool
        except Exception:
            # Fallback: use signed distance via nearest + ray
            inside_mask = np.zeros(len(hand_idx), dtype=bool)
            cp_local, dists, _ = obj_trimesh.nearest.on_surface(hand_local)
            # Simple heuristic: if link is very close to surface, may be penetrating
            # This is less reliable but works as fallback
            for i in range(len(hand_idx)):
                if dists[i] < 0.005:
                    inside_mask[i] = True

        # Also get surface distances for all links
        _, surf_dists, _ = obj_trimesh.nearest.on_surface(hand_local)

        # Contact forces
        hand_forces = self.contact_force_tensor[eid_int, hand_idx, :].cpu().numpy()  # (n_hand, 3)
        force_mags = np.linalg.norm(hand_forces, axis=-1)  # (n_hand,)

        # Build link name lookup
        link_names = []
        for li in hand_idx:
            if li < len(skeleton_nodes):
                link_names.append(skeleton_nodes[li])
            else:
                link_names.append(f"link{li}")

        # Log results
        n_penetrating = int(inside_mask.sum())
        n_contact_force = int((force_mags > 0.5).sum())
        print(f"\n{'='*70}")
        print(f"[POST-SETTLE PENETRATION] env={eid_int}")
        print(f"  Total hand links: {len(hand_idx)}")
        print(f"  Penetrating (inside mesh): {n_penetrating}")
        print(f"  Has contact force (>0.5N): {n_contact_force}")
        print(f"  {'Link Name':<25s} {'Penetrate':>9s} {'SurfDist':>9s} {'Force(N)':>9s}")
        print(f"  {'-'*25} {'-'*9} {'-'*9} {'-'*9}")

        for i, li in enumerate(hand_idx):
            pen_str = "YES" if inside_mask[i] else "no"
            force_str = f"{force_mags[i]:.2f}" if force_mags[i] > 0.1 else "-"
            print(f"  {link_names[i]:<25s} {pen_str:>9s} {surf_dists[i]:>9.4f} {force_str:>9s}")

        if n_penetrating > 0:
            pen_names = [link_names[i] for i in range(len(hand_idx)) if inside_mask[i]]
            pen_dists = [surf_dists[i] for i in range(len(hand_idx)) if inside_mask[i]]
            print(f"\n  ** Penetrating links: {pen_names}")
            print(f"  ** Penetration depths (dist to surface): "
                  f"max={max(pen_dists):.4f}m, mean={sum(pen_dists)/len(pen_dists):.4f}m")
        else:
            print(f"\n  ** No penetration detected!")
        print(f"{'='*70}\n")

    def _record_adhesion_anchors(self, settle_env_ids):
        """Record hand-object contact anchors after settle for adhesion forces.

        For each hand link that is in contact with the object (has PhysX contact
        force AND is close to object), record its position in the object's local
        coordinate frame as an "anchor". During simulation, a spring force will
        pull the hand link toward this anchor point on the object.
        """
        hand_idx = self.hand_link_indices  # list of link indices
        hand_idx_t = torch.tensor(hand_idx, dtype=torch.long, device=self.device)

        for eid in settle_env_ids:
            eid_int = eid.item() if hasattr(eid, 'item') else int(eid)

            # Object pose
            obj_pos = self.link_tensor[eid_int, self.n_char_links, :3]   # (3,)
            obj_quat = self.link_tensor[eid_int, self.n_char_links, 3:7] # (4,) xyzw

            # Hand link positions
            hand_pos = self.link_tensor[eid_int, hand_idx_t, :3]  # (n_hand, 3)

            # Contact force check — sufficient to determine contact.
            # (Proximity check removed: dist-to-center is unreliable for large objects.)
            hand_forces = self.contact_force_tensor[eid_int, hand_idx_t, :]  # (n_hand, 3)
            contact = hand_forces.abs().max(dim=-1).values > 0.5  # (n_hand,)

            # Transform hand positions to object local frame
            # Inverse rotation: R_obj^T * (hand_pos - obj_pos)
            qx, qy, qz, qw = obj_quat
            # Rotation matrix from quaternion (xyzw convention)
            R_obj = torch.stack([
                torch.stack([1-2*(qy*qy+qz*qz), 2*(qx*qy-qz*qw),   2*(qx*qz+qy*qw)]),
                torch.stack([2*(qx*qy+qz*qw),   1-2*(qx*qx+qz*qz), 2*(qy*qz-qx*qw)]),
                torch.stack([2*(qx*qz-qy*qw),   2*(qy*qz+qx*qw),   1-2*(qx*qx+qy*qy)]),
            ])  # (3, 3)
            # Object local coords: R_obj^T @ (hand_pos - obj_pos)
            hand_local = (hand_pos - obj_pos.unsqueeze(0)) @ R_obj  # (n_hand, 3)

            self.adhesion_mask[eid_int] = contact
            self.adhesion_anchor_local[eid_int] = hand_local

            # Print adhesion summary (env 0 only — settle result is shared)
            if eid_int == 0:
                n_anchored = contact.sum().item()
                skeleton_nodes = self.ref_motion.skeleton.nodes
                anchor_names = []
                for i, li in enumerate(hand_idx):
                    if contact[i]:
                        name = skeleton_nodes[li] if li < len(skeleton_nodes) else f"link{li}"
                        f_mag = hand_forces[i].norm().item()
                        anchor_names.append((name, f_mag))
                print(f"[ADHESION] anchored {n_anchored}/{len(hand_idx)} hand links")
                if anchor_names:
                    print(f"[ADHESION]   anchored body parts:")
                    for name, f_mag in anchor_names:
                        print(f"[ADHESION]     {name:<25s}  force={f_mag:.2f}N")

    def _apply_adhesion_force(self):
        """Apply spring forces pulling anchored hand links toward their object-local anchors.

        For each env and each anchored hand link:
            F = Kp * (anchor_world_pos - hand_link_pos)

        The anchor world position is computed by transforming the stored local anchor
        through the current object transform. This means the force "sticks" the hand
        to the object even as it moves.

        Forces are applied via gym.apply_rigid_body_force_tensors (additive with
        any object reference forces already written to rb_force_tensor).
        """
        kp = self.settle_adhesion_kp
        if kp <= 0:
            return

        hand_idx = self.hand_link_indices
        hand_idx_t = torch.tensor(hand_idx, dtype=torch.long, device=self.device)
        n_envs = len(self.envs)

        # Check if any env has adhesion active
        if not self.adhesion_mask.any():
            return

        # Object poses: (N, 3) position, (N, 4) quaternion
        obj_pos = self.link_tensor[:, self.n_char_links, :3]    # (N, 3)
        obj_quat = self.link_tensor[:, self.n_char_links, 3:7]  # (N, 4) xyzw

        # Build rotation matrices for all envs
        qx = obj_quat[:, 0]
        qy = obj_quat[:, 1]
        qz = obj_quat[:, 2]
        qw = obj_quat[:, 3]
        # R_obj: (N, 3, 3)
        R_obj = torch.stack([
            torch.stack([1-2*(qy*qy+qz*qz), 2*(qx*qy-qz*qw),   2*(qx*qz+qy*qw)], dim=-1),
            torch.stack([2*(qx*qy+qz*qw),   1-2*(qx*qx+qz*qz), 2*(qy*qz-qx*qw)], dim=-1),
            torch.stack([2*(qx*qz-qy*qw),   2*(qy*qz+qx*qw),   1-2*(qx*qx+qy*qy)], dim=-1),
        ], dim=1)  # (N, 3, 3)

        # Anchor world positions: R_obj @ anchor_local + obj_pos
        # adhesion_anchor_local: (N, n_hand, 3)
        # R_obj: (N, 3, 3), we need (N, n_hand, 3) @ (N, 3, 3)^T = anchor_local @ R_obj^T
        anchor_world = torch.bmm(
            self.adhesion_anchor_local, R_obj.transpose(1, 2)
        ) + obj_pos.unsqueeze(1)  # (N, n_hand, 3)

        # Current hand link positions
        hand_pos = self.link_tensor[:, hand_idx_t, :3]  # (N, n_hand, 3)

        # Spring force: F = kp * (anchor - current)
        force = kp * (anchor_world - hand_pos)  # (N, n_hand, 3)

        # Zero out forces for non-anchored links
        force = force * self.adhesion_mask.unsqueeze(-1).float()  # (N, n_hand, 3)

        # Write forces into rb_force_tensor
        # rb_force_tensor is flattened: (N * n_links_per_env, 3)
        # For hand link i in env e: body_index = e * n_links_per_env + hand_idx[i]
        env_indices = torch.arange(n_envs, device=self.device).unsqueeze(1)  # (N, 1)
        body_indices = env_indices * self.n_links_per_env + hand_idx_t.unsqueeze(0)  # (N, n_hand)

        # Add to existing force tensor (don't zero — may have obj_ref forces)
        self.rb_force_tensor[body_indices.flatten()] += force.reshape(-1, 3)

        # Debug log
        if self.debug:
            _lt = self.lifetime[0].item()
            if _lt < 10 or _lt % 50 == 0:
                n_active = self.adhesion_mask[0].sum().item()
                if n_active > 0:
                    f_norm = force[0][self.adhesion_mask[0]].norm(dim=-1)
                    print(f"[DBG adhesion] life={_lt} kp={kp:.1f} "
                          f"n_anchored={n_active} "
                          f"force: max={f_norm.max().item():.2f}N "
                          f"mean={f_norm.mean().item():.2f}N")

    def _get_hand_dof_indices(self):
        """Get the set of DOF indices (in joint_tensor) that belong to hand links."""
        if not hasattr(self, 'ref_motion') or self.ref_motion is None:
            return set()
        skeleton = self.ref_motion.skeleton
        dofs = skeleton.dofs  # list of (name, link_id, dof_global_idx, lo, hi)
        selected_dofs = self.ref_motion.dofs  # list of global_dof_idx actually used
        hand_set = set(self.hand_link_indices)

        result = set()
        for pos_in_tensor, gdof_idx in enumerate(selected_dofs):
            for dof_entry in dofs:
                if dof_entry[2] == gdof_idx:
                    if dof_entry[1] in hand_set:
                        result.add(pos_in_tensor)
                    break
        return result

    def _build_finger_chains(self):
        """Build per-finger kinematic chains from the skeleton.

        Each chain: wrist -> joint1 -> joint2 -> joint3 (tip).
        Returns a list of dicts, one per finger, containing:
          - "link_indices": [wrist_link_id, j1, j2, j3] (skeleton node indices)
          - "dof_indices": list of (pos_in_joint_tensor,) for each joint in chain
                           (3 DOFs per joint, only for j1/j2/j3, not wrist)
          - "skel_trans": rest-pose translation offsets for each node in chain
          - "skel_rot": rest-pose pre-rotations for each node in chain
        """
        if hasattr(self, '_finger_chains_cache'):
            return self._finger_chains_cache

        skeleton = self.ref_motion.skeleton
        nodes = skeleton.nodes
        parents = skeleton.parents

        # Finger tip names (3rd joint of each finger)
        finger_tips = []
        for side in ("L_", "R_"):
            for finger in ("Index3", "Middle3", "Ring3", "Pinky3", "Thumb3"):
                name = side + finger
                if name in nodes:
                    finger_tips.append(name)

        # Build DOF lookup: link_id -> list of (pos_in_joint_tensor, global_dof_idx)
        dof_entries = skeleton.dofs
        selected_dofs = self.ref_motion.dofs
        gdof_to_pos = {}
        for pos_in_tensor, gdof_idx in enumerate(selected_dofs):
            gdof_to_pos[gdof_idx] = pos_in_tensor
        link_to_dof_positions = {}
        for dof_entry in dof_entries:
            name, link_id, gdof_idx, lo, hi = dof_entry
            if gdof_idx in gdof_to_pos:
                link_to_dof_positions.setdefault(link_id, []).append(gdof_to_pos[gdof_idx])

        chains = []
        for tip_name in finger_tips:
            tip_idx = nodes.index(tip_name)
            # Walk up to wrist (3 joints: tip, mid, base, then wrist as anchor)
            chain_links = [tip_idx]
            cur = tip_idx
            while len(chain_links) < 4:
                cur = parents[cur]
                if cur < 0:
                    break
                chain_links.append(cur)
            chain_links.reverse()  # [wrist, base, mid, tip]

            if len(chain_links) != 4:
                continue

            # Collect DOF positions for each joint (skip wrist — index 0)
            dof_indices = []
            for li in chain_links[1:]:  # base, mid, tip joints
                dofs_for_link = sorted(link_to_dof_positions.get(li, []))
                dof_indices.append(dofs_for_link)

            # Skeleton rest-pose transforms
            skel_trans = [skeleton.trans[li].cpu().numpy().astype(np.float64)
                          for li in chain_links]
            skel_rot = [skeleton.rot[li].cpu().numpy().astype(np.float64)
                        for li in chain_links]

            chains.append({
                "link_indices": chain_links,
                "dof_indices": dof_indices,
                "skel_trans": skel_trans,
                "skel_rot": skel_rot,
            })

        self._finger_chains_cache = chains
        if self.debug:
            print(f"[DBG _build_finger_chains] Built {len(chains)} finger chains")
        return chains

    def _finger_fk(self, chain, joint_dofs, parent_pos, parent_orient):
        """Forward kinematics for a single finger chain.

        Args:
            chain: dict from _build_finger_chains
            joint_dofs: current DOF values, numpy array shape (n_dofs_total,)
            parent_pos: wrist world position, numpy (3,)
            parent_orient: wrist world orientation quaternion (xyzw), numpy (4,)

        Returns:
            positions: list of 4 world positions [wrist, j1, j2, j3(tip)]
            orients: list of 4 world orientation quaternions
        """
        def _qmul(q0, q1):
            """Quaternion multiply (xyzw convention)."""
            x0, y0, z0, w0 = q0
            x1, y1, z1, w1 = q1
            w = w0*w1 - x0*x1 - y0*y1 - z0*z1
            x = w0*x1 + x0*w1 + y0*z1 - z0*y1
            y = w0*y1 - x0*z1 + y0*w1 + z0*x1
            z = w0*z1 + x0*y1 - y0*x1 + z0*w1
            q = np.array([x, y, z, w], dtype=np.float64)
            q /= np.linalg.norm(q)
            if q[3] < 0:
                q = -q
            return q

        def _rotpoint(q, v):
            """Rotate vector v by quaternion q (xyzw)."""
            qr = q[3]
            qv = q[:3]
            t = 2.0 * np.cross(qv, v)
            return v + qr * t + np.cross(qv, t)

        def _expmap2quat(ev):
            """Expmap (3,) -> quaternion (xyzw)."""
            angle = np.linalg.norm(ev)
            if angle < 1e-8:
                return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
            axis = ev / angle
            ha = angle / 2.0
            xyz = axis * np.sin(ha)
            w = np.cos(ha)
            q = np.array([xyz[0], xyz[1], xyz[2], w], dtype=np.float64)
            q /= np.linalg.norm(q)
            if q[3] < 0:
                q = -q
            return q

        positions = [parent_pos.copy()]
        orients = [parent_orient.copy()]

        # chain: [wrist, base, mid, tip]
        # dof_indices: [[base_dofs], [mid_dofs], [tip_dofs]]
        for ji in range(3):  # base, mid, tip
            skel_rot_q = chain["skel_rot"][ji + 1]
            skel_trans_v = chain["skel_trans"][ji + 1]
            dof_pos_list = chain["dof_indices"][ji]

            # Build local rotation from DOFs (expmap)
            if len(dof_pos_list) == 3:
                ev = np.array([joint_dofs[d] for d in dof_pos_list], dtype=np.float64)
                local_q = _expmap2quat(ev)
            else:
                local_q = np.array([0., 0., 0., 1.], dtype=np.float64)

            # FK: orient = parent_orient * skel_rot * local_q
            q_pre = _qmul(orients[-1], skel_rot_q)
            orient_new = _qmul(q_pre, local_q)
            # pos = parent_pos + parent_orient * (local_p + skel_trans)
            # local_p is 0 for fingers (no translation joint)
            pos_new = positions[-1] + _rotpoint(orients[-1], skel_trans_v)

            positions.append(pos_new)
            orients.append(orient_new)

        return positions, orients

    def _ccd_ik_finger(self, eid, chain, target_world, ref_joint_pos, max_dev, n_iters=10):
        """CCD IK: adjust finger DOFs to bring tip toward target_world.

        Modifies self.joint_tensor[eid] in place for the finger's DOFs.
        Respects max_dev clamp relative to ref_joint_pos.

        Args:
            eid: environment index
            chain: finger chain dict from _build_finger_chains
            target_world: (3,) numpy target position in world coords
            ref_joint_pos: (n_dofs,) tensor, reference DOF values for clamping
            max_dev: max angular deviation (rad) from ref for each DOF
            n_iters: number of CCD iterations
        """
        target = np.array(target_world, dtype=np.float64)

        # Wrist (anchor) transform from link_tensor
        wrist_link = chain["link_indices"][0]
        wrist_pos = self.link_tensor[eid, wrist_link, :3].cpu().numpy().astype(np.float64)
        wrist_orient = self.link_tensor[eid, wrist_link, 3:7].cpu().numpy().astype(np.float64)

        # Current DOF values (copy to numpy for manipulation)
        all_dof_positions = []
        for ji in range(3):
            for d in chain["dof_indices"][ji]:
                all_dof_positions.append(d)

        joint_vals = self.joint_tensor[eid, :, 0].cpu().numpy().astype(np.float64).copy()
        ref_vals = ref_joint_pos.cpu().numpy().astype(np.float64)

        for iteration in range(n_iters):
            # Process joints from tip to base (CCD order)
            for ji in reversed(range(3)):  # tip(2), mid(1), base(0)
                dof_list = chain["dof_indices"][ji]
                if len(dof_list) != 3:
                    continue

                # FK with current DOFs to get tip position and joint position
                positions, orients = self._finger_fk(
                    chain, joint_vals, wrist_pos, wrist_orient)
                tip_pos = positions[3]  # tip world position
                joint_pos_w = positions[ji + 1]  # this joint's world position

                # Vector from joint to tip and joint to target
                v_tip = tip_pos - joint_pos_w
                v_target = target - joint_pos_w

                v_tip_norm = np.linalg.norm(v_tip)
                v_target_norm = np.linalg.norm(v_target)
                if v_tip_norm < 1e-8 or v_target_norm < 1e-8:
                    continue

                v_tip = v_tip / v_tip_norm
                v_target = v_target / v_target_norm

                # Rotation axis and angle to align v_tip with v_target
                axis = np.cross(v_tip, v_target)
                axis_norm = np.linalg.norm(axis)
                dot = np.clip(np.dot(v_tip, v_target), -1.0, 1.0)
                angle = np.arctan2(axis_norm, dot)

                if axis_norm < 1e-8 or abs(angle) < 1e-6:
                    continue
                axis = axis / axis_norm

                # Convert world-space rotation to local joint space.
                # FK: orient[ji+1] = q_pre * local_q
                #   where q_pre = orients[ji] * skel_rot[ji+1]
                # We want: q_pre * local_q_new = dq_world * q_pre * local_q
                # => local_q_new = (q_pre^-1 * dq_world * q_pre) * local_q

                def _rotpoint_np(q, v):
                    qr = q[3]; qv = q[:3]
                    t = 2.0 * np.cross(qv, v)
                    return v + qr * t + np.cross(qv, t)

                def _qmul_np(q0, q1):
                    x0, y0, z0, w0 = q0
                    x1, y1, z1, w1 = q1
                    w = w0*w1 - x0*x1 - y0*y1 - z0*z1
                    x = w0*x1 + x0*w1 + y0*z1 - z0*y1
                    y = w0*y1 - x0*z1 + y0*w1 + z0*x1
                    z = w0*z1 + x0*y1 - y0*x1 + z0*w1
                    q = np.array([x, y, z, w], dtype=np.float64)
                    n = np.linalg.norm(q)
                    if n > 1e-12:
                        q /= n
                    if q[3] < 0:
                        q = -q
                    return q

                def _qinv_np(q):
                    return np.array([-q[0], -q[1], -q[2], q[3]], dtype=np.float64)

                def _expmap2quat_np(ev):
                    a = np.linalg.norm(ev)
                    if a < 1e-8:
                        return np.array([0., 0., 0., 1.], dtype=np.float64)
                    ax = ev / a
                    ha = a / 2.0
                    q = np.array([ax[0]*np.sin(ha), ax[1]*np.sin(ha),
                                  ax[2]*np.sin(ha), np.cos(ha)], dtype=np.float64)
                    if q[3] < 0:
                        q = -q
                    return q / np.linalg.norm(q)

                def _quat2expmap_np(q):
                    q = q.copy()
                    if q[3] < 0:
                        q = -q
                    w = np.clip(q[3], -1.0, 1.0)
                    sin_ha = np.sqrt(q[0]**2 + q[1]**2 + q[2]**2)
                    if sin_ha < 1e-8:
                        return np.zeros(3, dtype=np.float64)
                    angle = 2.0 * np.arctan2(sin_ha, w)
                    # Wrap to [-pi, pi]
                    angle = np.arctan2(np.sin(angle), np.cos(angle))
                    ax = q[:3] / sin_ha
                    return ax * angle

                # Damped angle (0.5 factor for CCD stability)
                damped_angle = angle * 0.5

                # Build dq_world from (axis, damped_angle) in world space
                ha = damped_angle / 2.0
                dq_world = np.array([axis[0]*np.sin(ha), axis[1]*np.sin(ha),
                                     axis[2]*np.sin(ha), np.cos(ha)], dtype=np.float64)

                # q_pre = parent_orient * skel_rot  (orientation before local_q)
                skel_rot_q = chain["skel_rot"][ji + 1]
                q_pre = _qmul_np(orients[ji], skel_rot_q)  # orients[ji] = parent orient

                # dq_local = q_pre^-1 * dq_world * q_pre
                q_pre_inv = _qinv_np(q_pre)
                dq_local = _qmul_np(_qmul_np(q_pre_inv, dq_world), q_pre)

                # Current local_q from DOFs
                ev = np.array([joint_vals[d] for d in dof_list], dtype=np.float64)
                local_q_old = _expmap2quat_np(ev)

                # new local_q = dq_local * local_q_old
                local_q_new = _qmul_np(dq_local, local_q_old)

                # Convert back to expmap
                new_ev = _quat2expmap_np(local_q_new)

                # Clamp to max_dev from reference
                for k, d in enumerate(dof_list):
                    lo = ref_vals[d] - max_dev
                    hi = ref_vals[d] + max_dev
                    new_ev[k] = np.clip(new_ev[k], lo, hi)

                # Also clamp to joint limits (±π)
                new_ev = np.clip(new_ev, -np.pi, np.pi)

                # Write back
                for k, d in enumerate(dof_list):
                    joint_vals[d] = new_ev[k]

        # Write final DOF values back to joint_tensor
        for ji in range(3):
            for d in chain["dof_indices"][ji]:
                self.joint_tensor[eid, d, 0] = float(joint_vals[d])

    def _dump_settle_step_image(self, env_id, dump_dir, phase, step):
        """Export per-step images during settle/attract for debugging.

        Args:
            env_id: environment index to render.
            dump_dir: directory to save images.
            phase: "settle" or "attract".
            step: step index (-1 for initial state).
        """
        import os
        from PIL import Image

        cam_props = gymapi.CameraProperties()
        cam_props.width = 960
        cam_props.height = 720
        cam_props.enable_tensors = False

        link_pos = self.link_tensor[env_id].cpu()

        lw_pos = link_pos[self.left_wrist_links[0], :3].numpy() if self.left_wrist_links else link_pos[0, :3].numpy()
        rw_pos = link_pos[self.right_wrist_links[0], :3].numpy() if self.right_wrist_links else link_pos[0, :3].numpy()
        obj_pos = link_pos[self.n_char_links, :3].numpy() if self.has_objects else link_pos[0, :3].numpy()

        # Zoom in: center closer to wrist (70% wrist, 30% object), smaller camera offset
        lh_center = 0.7 * lw_pos + 0.3 * obj_pos
        rh_center = 0.7 * rw_pos + 0.3 * obj_pos
        views = [
            ("left_front",  lh_center, [0.0, 0.15, 0.35]),
            ("left_side",   lh_center, [0.35, 0.15, 0.0]),
            ("left_top",    lh_center, [0.0, 0.35, 0.10]),
            ("right_front", rh_center, [0.0, 0.15, 0.35]),
            ("right_side",  rh_center, [-0.35, 0.15, 0.0]),
            ("right_top",   rh_center, [0.0, 0.35, 0.10]),
        ]

        self.gym.step_graphics(self.sim)

        step_label = f"{step:03d}" if step >= 0 else "init"
        for name, center, offset in views:
            cam = self.gym.create_camera_sensor(self.envs[env_id], cam_props)
            target = gymapi.Vec3(float(center[0]), float(center[1]), float(center[2]))
            cam_pos = gymapi.Vec3(
                float(center[0] + offset[0]),
                float(center[1] + offset[1]),
                float(center[2] + offset[2]),
            )
            self.gym.set_camera_location(cam, self.envs[env_id], cam_pos, target)
            self.gym.render_all_camera_sensors(self.sim)

            img_buf = self.gym.get_camera_image(
                self.sim, self.envs[env_id], cam, gymapi.IMAGE_COLOR
            )
            img = np.frombuffer(img_buf, dtype=np.uint8).reshape(
                cam_props.height, cam_props.width, 4
            )[:, :, :3]

            fpath = os.path.join(dump_dir, f"{phase}_{step_label}_{name}.png")
            Image.fromarray(img).save(fpath)

    def _dump_init_settle_images(self, env_id):
        """Export close-up images of left/right hand vs object after init settle."""
        import os

        dump_dir = self.init_settle_dump_dir
        os.makedirs(dump_dir, exist_ok=True)

        cam_props = gymapi.CameraProperties()
        cam_props.width = 1280
        cam_props.height = 960
        cam_props.enable_tensors = False

        link_pos = self.link_tensor[env_id].cpu()

        # Left wrist center
        if self.left_wrist_links:
            lw_pos = link_pos[self.left_wrist_links[0], :3].numpy()
        else:
            lw_pos = link_pos[0, :3].numpy()
        # Right wrist center
        if self.right_wrist_links:
            rw_pos = link_pos[self.right_wrist_links[0], :3].numpy()
        else:
            rw_pos = link_pos[0, :3].numpy()
        # Object center
        if self.has_objects:
            obj_pos = link_pos[self.n_char_links, :3].numpy()
        else:
            obj_pos = link_pos[0, :3].numpy()

        views = []
        # Left hand close-up: camera from multiple angles around left wrist
        lh_center = 0.5 * (lw_pos + obj_pos)
        views.append(("left_hand_front", lh_center, [0.0, 0.3, 0.8]))
        views.append(("left_hand_side", lh_center, [0.8, 0.3, 0.0]))
        views.append(("left_hand_top", lh_center, [0.0, 0.8, 0.3]))

        # Right hand close-up
        rh_center = 0.5 * (rw_pos + obj_pos)
        views.append(("right_hand_front", rh_center, [0.0, 0.3, 0.8]))
        views.append(("right_hand_side", rh_center, [-0.8, 0.3, 0.0]))
        views.append(("right_hand_top", rh_center, [0.0, 0.8, 0.3]))

        self.gym.step_graphics(self.sim)

        for name, center, offset in views:
            cam = self.gym.create_camera_sensor(self.envs[env_id], cam_props)
            target = gymapi.Vec3(float(center[0]), float(center[1]), float(center[2]))
            cam_pos = gymapi.Vec3(
                float(center[0] + offset[0]),
                float(center[1] + offset[1]),
                float(center[2] + offset[2]),
            )
            self.gym.set_camera_location(cam, self.envs[env_id], cam_pos, target)
            self.gym.render_all_camera_sensors(self.sim)

            img_buf = self.gym.get_camera_image(
                self.sim, self.envs[env_id], cam, gymapi.IMAGE_COLOR
            )
            img = np.frombuffer(img_buf, dtype=np.uint8).reshape(
                cam_props.height, cam_props.width, 4
            )[:, :, :3]

            from PIL import Image
            fpath = os.path.join(dump_dir, f"settle_{name}.png")
            Image.fromarray(img).save(fpath)
            print(f"[init_settle] Saved {fpath}")

    def do_simulation(self):
        if self.root_updated_actors:
            actor_ids = torch.unique(torch.cat(self.root_updated_actors))
            if actor_ids.numel() == self.actor_ids.numel():
                self.gym.set_actor_root_state_tensor(self.sim, gymtorch.unwrap_tensor(self.root_tensor))
            else:
                self.gym.set_actor_root_state_tensor_indexed(
                    self.sim, gymtorch.unwrap_tensor(self.root_tensor),
                    gymtorch.unwrap_tensor(actor_ids), actor_ids.numel(),
                )
            self.root_updated_actors.clear()
        if self.dof_updated_actors:
            actor_ids = torch.unique(torch.cat(self.dof_updated_actors))
            if actor_ids.numel() == self.actor_ids_having_dofs.numel():
                self.gym.set_dof_state_tensor(self.sim, gymtorch.unwrap_tensor(self.joint_tensor))
            else:
                self.gym.set_dof_state_tensor_indexed(
                    self.sim, gymtorch.unwrap_tensor(self.joint_tensor),
                    gymtorch.unwrap_tensor(actor_ids), actor_ids.numel(),
                )
            self.dof_updated_actors.clear()
        # Apply external forces (object reference PD + adhesion)
        _need_forces = False
        # Always zero force tensors before accumulating
        self.rb_force_tensor.zero_()
        self.rb_torque_tensor.zero_()
        if self.dynamic_object and self.obj_ref_kp > 0 and self.has_objects and hasattr(self, 'target_link_tensor'):
            self._apply_object_ref_force()
            _need_forces = True
        if self.settle_adhesion_kp > 0 and self.has_objects:
            self._apply_adhesion_force()
            _need_forces = True
        if _need_forces:
            self.gym.apply_rigid_body_force_tensors(
                self.sim,
                gymtorch.unwrap_tensor(self.rb_force_tensor),
                gymtorch.unwrap_tensor(self.rb_torque_tensor),
                gymapi.ENV_SPACE,
            )
        for _ in range(self.frameskip):
            self.gym.simulate(self.sim)
        self.simulation_step += 1

    def step(self, actions):
        # === DEBUG: before simulation ===
        _dbg_step = self.simulation_step
        _dbg_lt = self.lifetime[0].item()
        if self.debug and (_dbg_lt < 10 or _dbg_lt % 50 == 0):
            _pre_root = self.root_tensor[0, 0].clone()
            print(f"[DBG step PRE] sim={_dbg_step} life={_dbg_lt} | "
                  f"root_pos={_pre_root[:3].tolist()}, root_linvel={_pre_root[7:10].tolist()}")
        # === END DEBUG ===

        if not self.viewer_pause or self.viewer_advance:
            self.apply_actions(actions)
            self.do_simulation()
            self.gym.fetch_results(self.sim, True)
            self._refresh_tensors()
            self.lifetime += 1
            # Snapshot hand-object contacts after warmup settles
            if self.contact_reward_weight > 0 and self.has_objects:
                self._detect_init_contacts()
            if self.viewer is not None:
                self.viewer_advance = False

        if self.viewer is not None:
            self._update_viewer()
            self.gym.draw_viewer(self.viewer, self.sim, True)
            self.gym.sync_frame_time(self.sim)

        rewards = self.reward()
        terminate = self.termination_check()
        overtime = self.overtime_check() if not self.viewer_pause else None
        if torch.is_tensor(overtime):
            self.done = torch.logical_or(overtime, terminate)
        else:
            self.done = terminate
        self.info["terminate"] = terminate
        self.obs = self.observe()
        self.request_quit = False if self.viewer is None else self.gym.query_viewer_has_closed(self.viewer)

        # === DEBUG: after simulation ===
        if self.debug and (_dbg_lt < 10 or _dbg_lt % 50 == 0):
            _post_root = self.root_tensor[0, 0]
            print(f"[DBG step POST] sim={_dbg_step} life={self.lifetime[0].item()} | "
                  f"root_pos={_post_root[:3].tolist()}, root_linvel={_post_root[7:10].tolist()}")
            print(f"[DBG step POST] rew={rewards[0].item():.4f} term={terminate[0].item()} "
                  f"done={self.done[0].item()} overtime={overtime[0].item() if torch.is_tensor(overtime) else overtime}")
        # === END DEBUG ===

        return self.obs, rewards, self.done, self.info

    def apply_actions(self, actions):
        actions = self.process_actions(actions)
        actions = gymtorch.unwrap_tensor(actions)
        self.gym.set_dof_position_target_tensor(self.sim, actions)

    def render(self):
        self.viewer = self.gym.create_viewer(self.sim, gymapi.CameraProperties())
        tar_env = len(self.envs) // 4 + int(len(self.envs) ** 0.5) // 2
        base_pos = self.root_tensor[tar_env, 0, :3].cpu().detach()
        cam_pos = gymapi.Vec3(
            base_pos[0] + self.camera_pos[0],
            base_pos[1] + self.camera_pos[1],
            base_pos[2] + self.camera_pos[2],
        )
        cam_target = gymapi.Vec3(float(base_pos[0]), float(base_pos[1]) + 1.0, float(base_pos[2]))
        self.cam_target = cam_target
        # Store the camera-to-target offset; used by _update_camera to follow without drift
        self.cam_offset = list(self.camera_pos)  # [dx, dy, dz] from target to cam
        self.gym.viewer_camera_look_at(self.viewer, self.envs[tar_env], cam_pos, cam_target)
        self.gym.subscribe_viewer_keyboard_event(self.viewer, gymapi.KEY_ESCAPE, "QUIT")
        self.gym.subscribe_viewer_keyboard_event(self.viewer, gymapi.KEY_P, "TOGGLE_PAUSE")

    def _update_viewer(self):
        self.gym.poll_viewer_events(self.viewer)
        for event in self.gym.query_viewer_action_events(self.viewer):
            if event.action == "QUIT" and event.value > 0:
                exit()
            if event.action == "TOGGLE_PAUSE" and event.value > 0:
                self.viewer_pause = not self.viewer_pause
        if self.camera_following:
            self._update_camera()
        self.gym.step_graphics(self.sim)

    def _update_camera(self):
        tar_env = len(self.envs) // 4 + int(len(self.envs) ** 0.5) // 2
        # Detect user interaction: compare current camera position with expected position
        # If the user dragged the camera, update the offset accordingly
        cam_trans = self.gym.get_viewer_camera_transform(self.viewer, self.envs[tar_env])
        expected_x = self.cam_target.x + self.cam_offset[0]
        expected_y = self.cam_target.y + self.cam_offset[1]
        expected_z = self.cam_target.z + self.cam_offset[2]
        DRIFT_THRESHOLD = 0.05  # ignore small numerical drift from look_at rebuild
        actual_dx = cam_trans.p.x - expected_x
        actual_dy = cam_trans.p.y - expected_y
        actual_dz = cam_trans.p.z - expected_z
        if abs(actual_dx) > DRIFT_THRESHOLD or abs(actual_dy) > DRIFT_THRESHOLD or abs(actual_dz) > DRIFT_THRESHOLD:
            # User manually moved the camera — adopt the new offset
            self.cam_offset[0] = cam_trans.p.x - self.cam_target.x
            self.cam_offset[1] = cam_trans.p.y - self.cam_target.y
            self.cam_offset[2] = cam_trans.p.z - self.cam_target.z

        base_pos = self.root_tensor[tar_env, 0, :3].cpu().detach()
        self.cam_target = gymapi.Vec3(float(base_pos[0]), float(base_pos[1]) + 1.0, float(base_pos[2]))
        cam_pos = gymapi.Vec3(
            self.cam_target.x + self.cam_offset[0],
            self.cam_target.y + self.cam_offset[1],
            self.cam_target.z + self.cam_offset[2],
        )
        self.gym.viewer_camera_look_at(self.viewer, self.envs[tar_env], cam_pos, self.cam_target)

    # Overridable methods
    def init_state(self, env_ids):
        pass

    def observe(self, env_ids=None):
        pass

    def overtime_check(self):
        if self.episode_length is not None:
            if callable(self.episode_length):
                return self.lifetime >= self.episode_length(self.simulation_step)
            return self.lifetime >= self.episode_length
        return None

    def termination_check(self):
        return torch.zeros(len(self.envs), dtype=torch.bool, device=self.device)

    def reward(self):
        return torch.ones((len(self.envs), 0), dtype=torch.float32, device=self.device)


# ============================================================================
# Tracking Humanoid environment
# ============================================================================

class TrackingHumanoid(Env):
    CAMERA_POS = (3, 2.0, 3)

    def __init__(self, *args, **kwargs):
        self.random_init = parse_kwarg(kwargs, "random_init", False)
        self.loop_motion = parse_kwarg(kwargs, "loop_motion", False)
        self.motion_file = kwargs.pop("motion_file")

        self.key_link_weights_orient = kwargs.pop("key_link_weights_orient")
        self.key_link_weights_pos = kwargs.pop("key_link_weights_pos")
        self.key_link_weights_pos_related = kwargs.pop("key_link_weights_pos_related")
        self.key_link_weights_acc_penalty = kwargs.pop("key_link_weights_acc_penalty")
        self.contactable_links_cfg = kwargs.pop("contactable_links", {})

        super().__init__(*args, **kwargs)

    def _setup_sim_params(self, physx_params=None):
        return super()._setup_sim_params(dict(contact_offset=0.0001))

    def _create_tensors(self):
        super()._create_tensors()
        n_links = self.link_tensor.size(1)
        n_envs = len(self.envs)

        # State history (2 frames for acceleration penalty)
        self.state_hist = torch.zeros(
            (2, n_envs, n_links, 13),
            dtype=self.root_tensor.dtype, device=self.device,
        )

        self.tracking_motion_ids = np.zeros(n_envs, dtype=int)
        self.tracking_motion_times = np.zeros(n_envs, dtype=float)
        self.tracking_motion_nframes = torch.zeros(n_envs, dtype=torch.long, device=self.device)

        # First actor = humanoid
        self.n_char_links = self.gym.get_actor_rigid_body_count(self.envs[0], 0)
        n_actors = self.gym.get_actor_count(self.envs[0])
        self.has_objects = n_actors > 1

        # Build link name → index mapping
        links, n_link_count = {}, 0
        for i in range(n_actors):
            rb = self.gym.get_actor_rigid_body_dict(self.envs[0], i)
            for n, idx in rb.items():
                handle = idx + n_link_count
                links.setdefault(n, []).append(handle)
            n_link_count += len(rb)

        # Convert weight dicts to tensors
        def convert_weights(weights_dict):
            ww = np.zeros(n_links)
            nw = 0
            for n, w in weights_dict.items():
                if n == "object":
                    nw = w
                elif n in links:
                    for lid in links[n]:
                        ww[lid] = w
            if self.has_objects:
                ww[self.n_char_links] = nw
                s = np.sum(ww)
                if s > 0:
                    ww /= s
            else:
                s = np.sum(ww)
                if s > 0:
                    ww /= s
            return torch.tensor(np.nan_to_num(ww), dtype=torch.float, device=self.device)

        self.key_link_weights_orient = convert_weights(self.key_link_weights_orient)
        self.key_link_weights_pos = convert_weights(self.key_link_weights_pos)
        self.key_link_weights_pos_related = convert_weights(self.key_link_weights_pos_related)[:self.n_char_links]
        self.activated_obj_mask = torch.ones((n_envs, n_links), dtype=torch.bool, device=self.device)

        # Acceleration penalty links
        key_acc_links = sum([links.get(k, []) for k in self.key_link_weights_acc_penalty], [])
        key_acc_weights = sum(
            [[v] * len(links.get(k, [])) for k, v in self.key_link_weights_acc_penalty.items()], []
        )
        if key_acc_links:
            sorted_pairs = sorted(zip(key_acc_links, key_acc_weights))
            self.key_acc_links = [p[0] for p in sorted_pairs]
            w = np.array([p[1] for p in sorted_pairs], dtype=float)
            w /= np.sum(w)
            self.key_link_weights_acc_penalty_t = torch.tensor(w, dtype=torch.float, device=self.device)
        else:
            self.key_acc_links = []
            self.key_link_weights_acc_penalty_t = torch.zeros(0, device=self.device)

        # Finger / wrist link indices for hand reward
        self.left_finger_links = sorted(
            sum([v for n, v in links.items()
                 if "L_" in n and any(f in n for f in ("Thumb", "Index", "Middle", "Ring", "Pinky"))], [])
        )
        self.left_wrist_links = sorted(sum([v for n, v in links.items() if "L_Wrist" in n], []))
        self.right_finger_links = sorted(
            sum([v for n, v in links.items()
                 if "R_" in n and any(f in n for f in ("Thumb", "Index", "Middle", "Ring", "Pinky"))], [])
        )
        self.right_wrist_links = sorted(sum([v for n, v in links.items() if "R_Wrist" in n], []))
        self.n_envs_range = np.arange(n_envs)

        # All hand link indices (fingers + wrists) — used for contact detection
        self.hand_link_indices = sorted(set(
            self.left_finger_links + self.left_wrist_links +
            self.right_finger_links + self.right_wrist_links
        ))
        # Per-env mask: which hand links had contact with object at init (after warmup)
        # Shape: (n_envs, n_hand_links) — True if link was in contact at init
        n_hand = len(self.hand_link_indices)
        self.init_contact_mask = torch.zeros(
            (n_envs, n_hand), dtype=torch.bool, device=self.device
        )

        # Settle adhesion (方案B): after settle, anchor contacting hand links
        # to the object surface and apply spring forces during simulation.
        # adhesion_mask: (n_envs, n_hand) — True if link is anchored
        # adhesion_anchor_local: (n_envs, n_hand, 3) — anchor point in object local frame
        self.adhesion_mask = torch.zeros(
            (n_envs, n_hand), dtype=torch.bool, device=self.device
        )
        self.adhesion_anchor_local = torch.zeros(
            (n_envs, n_hand, 3), dtype=torch.float32, device=self.device
        )

        # Contactable links for termination
        if self.contactable_links_cfg:
            contact = np.full((n_envs, n_links), 0.2)
            for link_name, h in self.contactable_links_cfg.items():
                for actor in self.actors:
                    lid = self.gym.find_actor_rigid_body_handle(self.envs[0], actor, link_name)
                    if lid >= 0:
                        contact[:, lid] = h
            self.contactable_links = torch.tensor(contact, dtype=torch.float32, device=self.device)
        else:
            self.contactable_links = None

        # Sampling phases (simplified: 2 phases — pre-contact and contact)
        n_objects = n_actors - 1
        if n_objects > 0:
            p = 1.0 / (1 + n_objects * 4)
            importance = [p] + [4 * p] * n_objects
        else:
            importance = [1.0]
        t = sum(importance)
        dist = [int(np.round(n_envs * pp / t)) for pp in importance]
        dist[0] += n_envs - sum(dist)
        dist = np.cumsum(dist)
        self.sampling_phase = np.full(n_envs, n_objects, dtype=int)
        for i, nn in enumerate(reversed(dist[:-1]), 1):
            self.sampling_phase[:nn] = n_objects - i

        # Dummy ref_motion for __init__ observe/reward calls
        class DummyRefMotion:
            def __init__(self, n_links, n_joints, device):
                self.n_links = n_links
                self.n_joints = n_joints
                self.device = device
                self.motion_length = np.array([10.0])
            def state(self, _, __, with_joint_tensor=False):
                link_state = torch.empty((_.shape[0], self.n_links, 13), device=self.device)
                if with_joint_tensor:
                    return link_state, torch.empty((_.shape[0], self.n_joints, 2), device=self.device)
                return link_state, torch.full((_.shape[0],), -1, dtype=torch.int, device=self.device)
            def sample(self, phase_id):
                n = len(phase_id)
                return np.zeros(n, dtype=int), np.zeros(n, dtype=float)

        self.ref_motion = DummyRefMotion(n_links, self.joint_tensor.size(1), self.device)
        self.target_link_tensor = torch.zeros(
            (n_envs, n_links, 13), dtype=torch.float32, device=self.device
        )
        self.target_joint_pos = torch.zeros(
            (n_envs, self.joint_tensor.size(1)), dtype=torch.float32, device=self.device
        )
        # Placeholders for reward/termination state
        self.e_hand = torch.zeros(n_envs, device=self.device)
        self.close_to_obj = torch.zeros(n_envs, dtype=torch.bool, device=self.device)
        self.r_eo = torch.ones(n_envs, device=self.device)
        self.r_ep = torch.ones(n_envs, device=self.device)
        self.r_obj = torch.ones(n_envs, device=self.device)
        # Counter for consecutive steps where r_obj < threshold (for early termination)
        self._obj_low_count = torch.zeros(n_envs, dtype=torch.long, device=self.device)

        # Root links
        self.root_links = [i for i, p in enumerate(
            [0] + [-1] * (n_links - 1)  # first is root
        ) if i == 0 or (self.has_objects and i >= self.n_char_links)]
        # Actually, find all root links from ref_motion skeleton
        # We'll set this properly in build_motion_lib
        self._root_links_placeholder = True

    def build_motion_lib(self):
        """Build the actual reference motion library (called after __init__)."""
        from .ref_motion import ReferenceMotion
        self.ref_motion = ReferenceMotion(
            motion_file=self.motion_file,
            character_model=self.character_model,
            device=self.device,
        )
        self.root_links = [i for i, p in enumerate(self.ref_motion.skeleton.parents) if p == -1]
        print(f"Root links: {self.root_links}")

        # Indices into root_tensor for object actors (non-humanoid roots)
        # root_links[0] = humanoid Pelvis, root_links[1:] = objects
        self.object_root_indices = self.root_links[1:]

    # -----------------------------------------------------------------------
    # Object state tracking — keep objects on reference trajectory
    # -----------------------------------------------------------------------

    def apply_actions(self, actions):
        """Apply humanoid actions AND update object root states to reference.

        PD target = target_joint_pos + residual_from_policy.
        This way, action=0 keeps the reference pose (not the zero pose).
        """
        # Residual-based PD targets: ref_joint_pos + scaled action
        residual = actions * self.action_scale  # no offset; scale controls max deviation
        if self.action_tensor is None:
            targets = self.target_joint_pos + residual
        else:
            self.action_tensor[:, self.actuated_dofs] = (
                self.target_joint_pos[:, self.actuated_dofs] + residual
            )
            targets = self.action_tensor

        # === DEBUG LOG ===
        _lt = self.lifetime[0].item()
        if self.debug and (_lt < 10 or _lt % 50 == 0):
            _a0 = actions[0]
            _r0 = residual[0]
            _t0 = targets[0]
            _ref0 = self.target_joint_pos[0]
            print(f"[DBG apply_actions] life={_lt} | action stats: min={_a0.min().item():.4f}, max={_a0.max().item():.4f}, "
                  f"absmax={_a0.abs().max().item():.4f}")
            print(f"[DBG apply_actions] residual stats: min={_r0.min().item():.4f}, max={_r0.max().item():.4f}, "
                  f"absmax={_r0.abs().max().item():.4f}")
            print(f"[DBG apply_actions] ref_joint_pos stats: min={_ref0.min().item():.4f}, max={_ref0.max().item():.4f}")
            print(f"[DBG apply_actions] PD target stats: min={_t0.min().item():.4f}, max={_t0.max().item():.4f}")
            # Current DOF state vs PD target
            _cur_jpos = self.joint_tensor[0, :, 0]
            _diff = _t0 - _cur_jpos
            print(f"[DBG apply_actions] cur_joint_pos stats: min={_cur_jpos.min().item():.4f}, max={_cur_jpos.max().item():.4f}")
            print(f"[DBG apply_actions] PD_target - cur_joint: min={_diff.min().item():.4f}, max={_diff.max().item():.4f}, "
                  f"absmax={_diff.abs().max().item():.4f}, mean_abs={_diff.abs().mean().item():.4f}")
        # === END DEBUG ===

        self.gym.set_dof_position_target_tensor(
            self.sim, gymtorch.unwrap_tensor(targets)
        )

        # Update object root states to follow reference trajectory (kinematic only)
        if self.has_objects and hasattr(self, 'target_link_tensor') and not self.dynamic_object:
            for obj_link_idx in self.object_root_indices:
                obj_actor_idx = self.root_links.index(obj_link_idx)
                self.root_tensor[:, obj_actor_idx, :7] = self.target_link_tensor[:, obj_link_idx, :7]
                self.root_tensor[:, obj_actor_idx, 7:13] = 0.0
            self.root_updated_actors.append(
                self.actor_ids[:, 1:].flatten()
            )

    def _detect_init_contacts(self):
        """Snapshot hand-object contacts at warmup step for contact-maintenance reward.

        Called every step but only records for envs where lifetime == contact_warmup_steps.
        Uses net contact force on hand links combined with proximity to object as a proxy
        for hand-object contact (IsaacGym net_contact_force is per-body, not per-pair).
        """
        warmup_envs = (self.lifetime == self.contact_warmup_steps).nonzero(as_tuple=True)[0]
        if warmup_envs.numel() == 0:
            return

        hand_idx = self.hand_link_indices  # list of link indices
        obj_pos = self.link_tensor[warmup_envs, self.n_char_links:self.n_char_links + 1, :3]  # (K,1,3)
        hand_pos = self.link_tensor[warmup_envs][:, hand_idx, :3]  # (K, n_hand, 3)

        # Proximity check: hand link within 0.15m of object center-of-mass
        dist_to_obj = (hand_pos - obj_pos).norm(dim=-1)  # (K, n_hand)
        close_mask = dist_to_obj < 0.15

        # Contact force check: any axis > 0.5 N
        hand_forces = self.contact_force_tensor[warmup_envs][:, hand_idx, :]  # (K, n_hand, 3)
        has_force = hand_forces.abs().max(dim=-1).values > 0.5  # (K, n_hand)

        # Contact = close to object AND has contact force
        contact = close_mask & has_force  # (K, n_hand)
        self.init_contact_mask[warmup_envs] = contact

        if self.debug:
            for i, eid in enumerate(warmup_envs[:2].tolist()):
                n_contacts = contact[i].sum().item()
                if n_contacts > 0:
                    cidx = contact[i].nonzero(as_tuple=True)[0].tolist()
                    link_names = [hand_idx[c] for c in cidx]
                    print(f"[DBG init_contact] env={eid} life={self.contact_warmup_steps} "
                          f"n_contacts={n_contacts} link_ids={link_names[:10]}")
                else:
                    print(f"[DBG init_contact] env={eid} life={self.contact_warmup_steps} NO contacts detected")

    def _compute_contact_reward(self):
        """Compute reward for maintaining init-frame hand-object contacts.

        For each env:
        - If no init contacts were recorded → reward = 1.0 (no penalty)
        - Otherwise: reward = fraction of init-contact links that currently
          have contact force AND are still close to the object.
        Returns: (n_envs,) tensor in [0, 1].
        """
        n_envs = len(self.envs)
        hand_idx = self.hand_link_indices

        # Current hand contact force
        hand_forces = self.contact_force_tensor[:, hand_idx, :]  # (N, n_hand, 3)
        has_force = hand_forces.abs().max(dim=-1).values > 0.5  # (N, n_hand)

        # Current proximity to object
        obj_pos = self.link_tensor[:, self.n_char_links:self.n_char_links + 1, :3]  # (N, 1, 3)
        hand_pos = self.link_tensor[:, hand_idx, :3]  # (N, n_hand, 3)
        dist = (hand_pos - obj_pos).norm(dim=-1)  # (N, n_hand)
        close = dist < 0.20  # slightly more lenient than init detection

        # Current contact with object = force AND close
        cur_contact = has_force & close  # (N, n_hand)

        # Fraction of init contacts maintained
        init_contacts = self.init_contact_mask  # (N, n_hand)
        n_init = init_contacts.float().sum(-1).clamp(min=1)  # avoid div by 0
        n_maintained = (cur_contact & init_contacts).float().sum(-1)
        r_contact = n_maintained / n_init

        # Envs with no init contacts get reward = 1 (don't penalize)
        no_init = ~init_contacts.any(-1)
        r_contact[no_init] = 1.0

        return r_contact

    def _apply_object_ref_force(self):
        """Apply PD reference-tracking force/torque to dynamic object bodies.

        F = Kp * (ref_pos - cur_pos) + Kd * (ref_vel - cur_vel)
        T = Kp_orient * orient_error_expmap + Kd_orient * (ref_angvel - cur_angvel)

        Position and orientation gains are separate because orientation torques
        need much smaller gains to avoid violent oscillation.

        Forces are applied in world frame via gym.apply_rigid_body_force_tensors.
        """
        kp = self.obj_ref_kp
        kd = self.obj_ref_kd
        # Orientation gains: default to 10% of position gains if not set
        kp_o = self.obj_ref_kp_orient if self.obj_ref_kp_orient is not None else kp * 0.1
        kd_o = self.obj_ref_kd_orient if self.obj_ref_kd_orient is not None else kd * 0.1

        for obj_link_idx in self.object_root_indices:
            # Current object state from link_tensor
            cur_pos = self.link_tensor[:, obj_link_idx, :3]       # (N, 3)
            cur_orient = self.link_tensor[:, obj_link_idx, 3:7]   # (N, 4)
            cur_linvel = self.link_tensor[:, obj_link_idx, 7:10]  # (N, 3)
            cur_angvel = self.link_tensor[:, obj_link_idx, 10:13] # (N, 3)

            # Reference state from target_link_tensor
            ref_pos = self.target_link_tensor[:, obj_link_idx, :3]
            ref_orient = self.target_link_tensor[:, obj_link_idx, 3:7]
            ref_linvel = self.target_link_tensor[:, obj_link_idx, 7:10]
            ref_angvel = self.target_link_tensor[:, obj_link_idx, 10:13]

            # Position PD force
            force = kp * (ref_pos - cur_pos) + kd * (ref_linvel - cur_linvel)

            # Orientation PD torque (with separate, smaller gains)
            orient_err = quat2expmap(quatmultiply(ref_orient, quatconj(cur_orient)))
            torque = kp_o * orient_err + kd_o * (ref_angvel - cur_angvel)

            # Write into flattened force tensors at the correct body indices
            # rb index = env_idx * n_links_per_env + obj_link_idx
            n = len(self.envs)
            body_indices = torch.arange(n, device=self.device) * self.n_links_per_env + obj_link_idx
            self.rb_force_tensor[body_indices] = force
            self.rb_torque_tensor[body_indices] = torque

        # Debug log
        if self.debug:
            _lt = self.lifetime[0].item()
            if _lt < 10 or _lt % 50 == 0:
                print(f"[DBG obj_ref_force] life={_lt} kp={kp:.1f} kd={kd:.1f} kp_o={kp_o:.1f} kd_o={kd_o:.1f} "
                      f"force_norm={force[0].norm().item():.3f} torque_norm={torque[0].norm().item():.3f}")

    # -----------------------------------------------------------------------
    # State init
    # -----------------------------------------------------------------------

    def init_state(self, env_ids):
        env_ids_np = env_ids.cpu().numpy()
        motion_ids, motion_times = self.ref_motion.sample(self.sampling_phase[env_ids_np])
        if not self.training or not self.random_init:
            motion_times[:] = 0
        ref_link_tensor, ref_joint_tensor = self.ref_motion.state(motion_ids, motion_times)

        self.tracking_motion_times[env_ids_np] = motion_times
        self.tracking_motion_ids[env_ids_np] = motion_ids
        tracking_nframes = torch.tensor(
            (self.ref_motion.motion_length[motion_ids] - motion_times) // self.step_time,
            dtype=torch.long, device=self.device,
        )
        if self.training and self.random_init and self.episode_length is not None:
            tracking_nframes.clip_(max=self.episode_length)
        self.tracking_motion_nframes[env_ids] = tracking_nframes
        return ref_link_tensor[:, self.root_links], ref_link_tensor, ref_joint_tensor

    # -----------------------------------------------------------------------
    # Observation
    # -----------------------------------------------------------------------

    def observe(self, env_ids=None):
        if env_ids is None:
            link_tensor = self.link_tensor
            n_envs = link_tensor.size(0)
            motion_ids = self.tracking_motion_ids
            motion_times = self.tracking_motion_times
            target_link_tensor, target_joint_tensor = self.ref_motion.state(motion_ids, motion_times, with_joint_tensor=True)
            self.tracking_motion_times += self.step_time
            self.target_link_tensor = target_link_tensor
            self.target_joint_pos = target_joint_tensor[:, :, 0]  # DOF positions

            # Update state history
            self.state_hist[0] = self.state_hist[1].clone()
            self.state_hist[1] = self.link_tensor
        else:
            link_tensor = self.link_tensor[env_ids]
            n_envs = link_tensor.size(0)
            env_ids_np = env_ids.cpu().numpy()
            motion_ids = self.tracking_motion_ids[env_ids_np]
            motion_times = self.tracking_motion_times[env_ids_np]
            target_link_tensor, target_joint_tensor = self.ref_motion.state(motion_ids, motion_times, with_joint_tensor=True)
            self.tracking_motion_times[env_ids_np] += self.step_time
            self.target_link_tensor[env_ids] = target_link_tensor
            self.target_joint_pos[env_ids] = target_joint_tensor[:, :, 0]

            self.state_hist[0, env_ids] = self.state_hist[1, env_ids].clone()
            self.state_hist[1, env_ids] = self.link_tensor[env_ids]

        # Local coordinate: root-relative, heading-aligned (Y-up)
        orient = link_tensor[..., :1, 3:7]
        origin = link_tensor[:, :1, :3].clone()
        origin[..., UP_AXIS] = 0  # project to ground
        heading = heading_yup(orient)
        up_dir = torch.zeros_like(origin)
        up_dir[..., UP_AXIS] = 1
        orient_inv = axang2quat(up_dir, -heading)

        p = rotatepoint(orient_inv, link_tensor[..., :3] - origin)
        q = quatmultiply(orient_inv, link_tensor[..., 3:7])
        v1 = rotatepoint(orient_inv, link_tensor[..., 7:10])
        v2 = rotatepoint(orient_inv, link_tensor[..., 10:13])
        p_ = rotatepoint(orient_inv, target_link_tensor[..., :3] - origin)
        q_ = quatmultiply(orient_inv, target_link_tensor[..., 3:7])
        v1_ = rotatepoint(orient_inv, target_link_tensor[..., 7:10])
        v2_ = rotatepoint(orient_inv, target_link_tensor[..., 10:13])

        return torch.cat((
            p.reshape(n_envs, -1), q.reshape(n_envs, -1),
            v1.reshape(n_envs, -1), v2.reshape(n_envs, -1),
            p_.reshape(n_envs, -1), q_.reshape(n_envs, -1),
            v1_.reshape(n_envs, -1), v2_.reshape(n_envs, -1),
        ), -1)

    # -----------------------------------------------------------------------
    # Reward
    # -----------------------------------------------------------------------

    def reward(self):
        target_orient = self.target_link_tensor[:, :, 3:7]
        target_pos = self.target_link_tensor[:, :, :3]
        link_orient = self.link_tensor[:, :, 3:7]
        link_pos = self.link_tensor[:, :, :3]

        _, e_a = quat2axang(quatmultiply(link_orient, quatconj(target_orient)))
        e_p = (link_pos - target_pos).square_().sum(-1)

        eo = (e_a.square_() * self.key_link_weights_orient * self.activated_obj_mask).sum(-1)
        ep = (e_p * self.key_link_weights_pos * self.activated_obj_mask).sum(-1)

        # Hand reward: finger-relative-to-wrist error
        dp = link_pos[:, self.left_finger_links] - link_pos[:, self.left_wrist_links]
        dp = rotatepoint(quatconj(link_orient[:, self.left_wrist_links]), dp)
        dp_ = target_pos[:, self.left_finger_links] - target_pos[:, self.left_wrist_links]
        dp_ = rotatepoint(quatconj(target_orient[:, self.left_wrist_links]), dp_)
        ewl = (dp - dp_).square_().sum(-1).mean(-1)

        dp = link_pos[:, self.right_finger_links] - link_pos[:, self.right_wrist_links]
        dp = rotatepoint(quatconj(link_orient[:, self.right_wrist_links]), dp)
        dp_ = target_pos[:, self.right_finger_links] - target_pos[:, self.right_wrist_links]
        dp_ = rotatepoint(quatconj(target_orient[:, self.right_wrist_links]), dp_)
        ewr = (dp - dp_).square_().sum(-1).mean(-1)
        e_hand = ewl.add_(ewr).mul_(0.5)

        if self.has_objects:
            obj_idx = (self.n_envs_range, np.full(len(self.envs), self.n_char_links))
            dp_body = link_pos[:, :self.n_char_links] - link_pos[:, self.n_char_links:self.n_char_links + 1]
            dp_body = rotatepoint(quatconj(link_orient[:, self.n_char_links:self.n_char_links + 1]), dp_body)
            dp_body_ = target_pos[:, :self.n_char_links] - target_pos[:, self.n_char_links:self.n_char_links + 1]
            dp_body_ = rotatepoint(quatconj(target_orient[:, self.n_char_links:self.n_char_links + 1]), dp_body_)
            eop = ((dp_body - dp_body_).square_().sum(-1) * self.key_link_weights_pos_related).sum(-1)

            dist_threshold_close, dist_threshold_far = 0.5, 1.0
            dist2obj = (dp_body_.square_().sum(-1) * self.key_link_weights_pos_related).sum(-1)
            self.close_to_obj = dist2obj < dist_threshold_close
            frac = ((dist2obj - dist_threshold_close) / (dist_threshold_far - dist_threshold_close)).clip_(min=0, max=1)
            e_hand.mul_(frac).add_(eop.mul_(1 - frac))

        e_hand.sqrt_()

        r_eo = torch.exp(-15 * eo)
        r_ep = torch.exp(-15 * ep)
        r_eh = torch.exp(-5 * e_hand)

        # Dynamic object: separate object tracking reward
        if self.has_objects and self.dynamic_object:
            obj_slice = slice(self.n_char_links, self.n_char_links + 1)
            e_obj_p = e_p[:, obj_slice].sum(-1)  # object position error
            e_obj_a = e_a[:, obj_slice].square_().sum(-1)  # object orient error
            r_obj = torch.exp(-10 * e_obj_p) * 0.5 + torch.exp(-10 * e_obj_a) * 0.5
            self.r_obj = r_obj
            # Update consecutive low-r_obj counter for early termination
            if self.obj_reward_term_threshold > 0:
                low = r_obj < self.obj_reward_term_threshold
                self._obj_low_count[low] += 1
                self._obj_low_count[~low] = 0
            # Reweight: body 25% orient + 25% pos + 15% hand + 25% object (+ 10% acc below)
            rew = 0.25 * r_eo + 0.25 * r_ep + 0.15 * r_eh + 0.25 * r_obj
        else:
            rew = 0.4 * r_eo + 0.4 * r_ep + 0.2 * r_eh

        self.e_hand = e_hand
        self.r_eo = r_eo
        self.r_ep = r_ep

        # Acceleration penalty
        if self.simulation_step and self.key_acc_links:
            v1 = link_pos[:, self.key_acc_links] - self.state_hist[1, :, self.key_acc_links, :3]
            v2 = self.state_hist[1, :, self.key_acc_links, :3] - self.state_hist[0, :, self.key_acc_links, :3]
            a = (v1 - v2).square_().sum(-1).mul_(self.key_link_weights_acc_penalty_t).sum(-1)
            r_acc = torch.exp(a.mul_(-self.fps * self.fps).mul_(self.lifetime > 2))
            rew += 0.10 * r_acc

        # Velocity tracking reward: penalise deviation from reference link velocities
        if self.vel_reward_weight > 0:
            cur_linvel = self.link_tensor[:, :, 7:10]
            ref_linvel = self.target_link_tensor[:, :, 7:10]
            e_vel = (cur_linvel - ref_linvel).square_().sum(-1)  # (n_envs, n_links)
            # Weight by position-tracking weights so we focus on important links
            e_vel_weighted = (e_vel * self.key_link_weights_pos).sum(-1)
            r_vel = torch.exp(-5 * e_vel_weighted)
            rew += self.vel_reward_weight * r_vel

        # Contact-maintenance reward: encourage keeping init-frame contacts
        if self.contact_reward_weight > 0 and self.has_objects:
            r_contact = self._compute_contact_reward()
            # Only activate after warmup (contacts not yet recorded before that)
            r_contact.mul_(self.lifetime > self.contact_warmup_steps)
            rew += self.contact_reward_weight * r_contact

        # === DEBUG LOG ===
        _lt = self.lifetime[0].item()
        if self.debug and (_lt < 10 or _lt % 50 == 0):
            _root_pos_err = (link_pos[0, 0] - target_pos[0, 0]).norm().item()
            _char_ep = e_p[0, :self.n_char_links].mean().sqrt().item()
            if self.has_objects:
                _obj_ep = e_p[0, self.n_char_links].sqrt().item()
            else:
                _obj_ep = 0.0
            _dbg = (f"[DBG reward] life={_lt} | rew={rew[0].item():.4f} r_eo={r_eo[0].item():.4f} "
                    f"r_ep={r_ep[0].item():.4f} r_eh={r_eh[0].item():.4f}")
            if self.has_objects and self.dynamic_object:
                _dbg += f" r_obj={r_obj[0].item():.4f}"
            if self.contact_reward_weight > 0 and self.has_objects:
                _dbg += f" r_contact={r_contact[0].item():.4f}(n_init={self.init_contact_mask[0].sum().item()})"
            print(_dbg)
            print(f"[DBG reward] root_pos_err={_root_pos_err:.4f} char_mean_ep={_char_ep:.4f} obj_ep={_obj_ep:.4f}")
            print(f"[DBG reward] sim_pos_root={link_pos[0, 0].tolist()} target_pos_root={target_pos[0, 0].tolist()}")
        # === END DEBUG ===

        if not self.training:
            _msg = f"t={self.lifetime[0].item()} rew={rew[0].item():.4f} r_eo={r_eo[0].item():.4f} r_ep={r_ep[0].item():.4f} r_eh={r_eh[0].item():.4f}"
            if self.has_objects and self.dynamic_object:
                _msg += f" r_obj={r_obj[0].item():.4f}"
            if self.contact_reward_weight > 0 and self.has_objects:
                _msg += f" r_contact={r_contact[0].item():.4f}"
            print(_msg)

        return rew.unsqueeze_(-1)

    # -----------------------------------------------------------------------
    # Termination
    # -----------------------------------------------------------------------

    def overtime_check(self):
        if self.loop_motion:
            return super().overtime_check()
        return self.lifetime > self.tracking_motion_nframes

    def termination_check(self):
        term = torch.zeros_like(self.done)

        # Contact-based termination
        if self.contactable_links is not None:
            contacted = torch.any(self.contact_force_tensor.abs() > 1.0, dim=-1)
            too_low = self.link_tensor[..., UP_AXIS] < self.contactable_links
            term = torch.any(torch.logical_and(contacted, too_low), -1)
            term *= (self.lifetime > 1)

        # Object tracking termination
        if self.has_objects:
            ep_obj = (
                self.link_tensor[:, self.n_char_links:, :3]
                - self.target_link_tensor[:, self.n_char_links:, :3]
            ).square_().sum(-1)

            if self.dynamic_object and self.obj_term_threshold > 0:
                # Dynamic object: terminate when object drifts beyond threshold (metres).
                # ep_obj is squared distance, so compare with threshold^2.
                obj_dist_sq_thresh = self.obj_term_threshold ** 2
                term_obj = torch.any(ep_obj > obj_dist_sq_thresh, -1)
                # Also terminate on very bad body tracking (policy totally diverged)
                term_obj.logical_or_(self.r_eo < 0.001)
                term_obj.logical_or_(self.r_ep < 0.05)
            else:
                term_obj = (
                    torch.any(ep_obj > 0.5, -1)
                    .logical_or_((self.e_hand > 0.5).logical_and_(self.close_to_obj))
                    .logical_or_(self.r_eo < 0.001)
                    .logical_or_(self.r_ep < 0.1)
                )

            # Object reward-based early termination: if r_obj stays below
            # threshold for N consecutive steps, the object is stuck.
            if self.dynamic_object and self.obj_reward_term_threshold > 0:
                term_obj.logical_or_(
                    self._obj_low_count >= self.obj_reward_term_steps
                )

            # Only terminate after a few steps (avoid terminating on init jitter)
            term_obj.logical_and_(self.lifetime > 2)
            term = term.logical_or_(term_obj)

        # === DEBUG LOG ===
        _lt = self.lifetime[0].item()
        if self.debug and (_lt < 10 or _lt % 50 == 0) and term[0].item():
            _reasons = []
            if self.contactable_links is not None:
                _c = torch.any(self.contact_force_tensor[0].abs() > 1.0, dim=-1)
                _l = self.link_tensor[0, :, UP_AXIS] < self.contactable_links[0]
                _contact_term = torch.any(torch.logical_and(_c, _l)).item()
                if _contact_term and self.lifetime[0] > 1:
                    _bad = torch.logical_and(_c, _l).nonzero(as_tuple=True)[0].tolist()
                    _reasons.append(f"contact_term(links={_bad[:5]})")
            if self.has_objects:
                _ep_obj0 = ep_obj[0]
                _obj_dist = _ep_obj0.max().sqrt().item()
                if self.dynamic_object and self.obj_term_threshold > 0:
                    if _obj_dist > self.obj_term_threshold:
                        _reasons.append(f"obj_drift({_obj_dist:.4f}>{self.obj_term_threshold:.2f}m)")
                else:
                    if torch.any(_ep_obj0 > 0.5).item():
                        _reasons.append(f"obj_pos_err({_obj_dist:.4f})")
                if self.dynamic_object and self.obj_reward_term_threshold > 0:
                    if self._obj_low_count[0] >= self.obj_reward_term_steps:
                        _reasons.append(f"obj_reward_low(r_obj={self.r_obj[0].item():.4f},count={self._obj_low_count[0].item()})")
                if (self.e_hand[0] > 0.5 and self.close_to_obj[0]).item():
                    _reasons.append(f"hand_err({self.e_hand[0].item():.4f})")
                if (self.r_eo[0] < 0.001).item():
                    _reasons.append(f"orient_too_bad(r_eo={self.r_eo[0].item():.6f})")
                if (self.r_ep[0] < 0.05 if self.dynamic_object else self.r_ep[0] < 0.1).item():
                    _reasons.append(f"pos_too_bad(r_ep={self.r_ep[0].item():.4f})")
            print(f"[DBG term] life={_lt} TERMINATED! reasons: {', '.join(_reasons)}")
            print(f"[DBG term] root_y={self.root_tensor[0, 0, UP_AXIS].item():.4f}")
        # === END DEBUG ===

        return term

    # -----------------------------------------------------------------------
    # Pose export
    # -----------------------------------------------------------------------

    def pose(self, env_id=0):
        """Export current simulation pose (for converting back to SMPLX)."""
        pose = {"base": self.root_tensor[env_id, 0].cpu().tolist()[:7]}
        env = self.envs[env_id]
        dof = self.gym.get_actor_dof_dict(env, 0)
        joint_pos = self.joint_tensor[env_id, :, 0]
        obj = {}
        n_links = self.gym.get_actor_rigid_body_count(env, 0)
        for i in range(1, self.gym.get_actor_count(env)):
            for n, idx in self.gym.get_actor_rigid_body_dict(env, i).items():
                obj[n] = idx + n_links
            n_links += self.gym.get_actor_rigid_body_count(env, i)
        for n in dof.keys():
            if "_x" not in n:
                continue
            name = n[:-2]
            idx = min(dof[name + "_x"], dof[name + "_y"], dof[name + "_z"])
            q = expmap2quat(joint_pos[idx:idx + 3])
            pose[name] = q.cpu().tolist()
        return dict(
            pose=pose,
            obj={n: self.link_tensor[env_id, i].cpu().tolist()[:7] for n, i in obj.items()},
        )
