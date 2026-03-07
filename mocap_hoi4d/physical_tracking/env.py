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
        self.contact_reward_weight = kwargs.pop("contact_reward_weight", 0.0)
        self.contact_warmup_steps = kwargs.pop("contact_warmup_steps", 3)
        self.max_depenetration_velocity = kwargs.pop("max_depenetration_velocity", 10.0)
        self.num_position_iterations = kwargs.pop("num_position_iterations", 4)
        self.init_settle_steps = kwargs.pop("init_settle_steps", 0)
        self.init_settle_dump_dir = kwargs.pop("init_settle_dump_dir", None)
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
                # Apply cached hand DOF deltas
                cached_deltas = self._settle_cache[cache_key]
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

        # After settling: collect hand DOF deltas and cache them
        settled_hand_deltas = {}  # ei → {di: delta}
        for ei, eid in enumerate(settle_env_ids):
            deltas = {}
            for di in hand_dof_set:
                delta = self.joint_tensor[eid, di, 0].item() - settle_ref_joint_pos[ei, di].item()
                if abs(delta) > 1e-7:
                    deltas[di] = delta
            settled_hand_deltas[ei] = deltas

        # Write to cache
        for ei, eid in enumerate(settle_env_ids):
            eid_np = eid.item() if hasattr(eid, 'item') else int(eid)
            mid = int(self.tracking_motion_ids[eid_np])
            mt = round(float(self.tracking_motion_times[eid_np]), 6)
            cache_key = (mid, mt)
            self._settle_cache[cache_key] = settled_hand_deltas[ei]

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
        # Apply object reference PD force (dynamic object with curriculum)
        if self.dynamic_object and self.obj_ref_kp > 0 and self.has_objects and hasattr(self, 'target_link_tensor'):
            self._apply_object_ref_force()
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
        self.rb_force_tensor.zero_()
        self.rb_torque_tensor.zero_()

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

        self.gym.apply_rigid_body_force_tensors(
            self.sim,
            gymtorch.unwrap_tensor(self.rb_force_tensor),
            gymtorch.unwrap_tensor(self.rb_torque_tensor),
            gymapi.ENV_SPACE,
        )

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
