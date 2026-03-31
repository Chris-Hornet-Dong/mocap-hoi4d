"""IsaacGym PPO-based physical simulation backend.

Wraps the ``physical_tracking`` sub-package (co-located in this directory)
which runs in a separate IsaacGym conda environment.

Pipeline steps (modes)
----------------------
1. ``prepare`` – Convert SMPL + object data to IsaacGym format
2. ``preview`` – Preview prepared reference motion (no physics/RL)
3. ``train`` – PPO training to track reference motion
4. ``test`` – Rollout and generate video
5. ``export`` – Export physically-plausible SMPL-X params
"""

from __future__ import annotations

import os
import subprocess
import warnings

from mocap_hoi4d.core.registry import register
from mocap_hoi4d.core.stage_state import has_file, clear_outputs, publish_dir
from mocap_hoi4d.core.types import CoordSys
from mocap_hoi4d.core.io import load_smpl_params
from mocap_hoi4d.physical_sim.api import (
    PhysicalSimConfig, PhysicalSimOutput, IsaacGymParams,
    EXPORTED_SMPL_FILE, EXPORTED_OBJECT_POSES_DIR,
)


@register("physical_sim", "isaacgym")
class IsaacGymBackend:
    """Physical simulation using IsaacGym + PPO."""

    def run(self, config: PhysicalSimConfig) -> PhysicalSimOutput:
        # Backend-specific params
        params = config.isaacgym

        conda_env = os.path.expanduser(params.conda_env)
        os.makedirs(config.output_dir, exist_ok=True)

        exported_file = os.path.join(config.output_dir, EXPORTED_SMPL_FILE)
        exported_obj_pose_dir = os.path.join(config.output_dir, EXPORTED_OBJECT_POSES_DIR)
        video_path = os.path.join(config.output_dir, "test_rollout.mp4")
        ckpt_dir = os.path.join(config.output_dir, "ckpt")

        # ── Overwrite / skip logic ────────────────────────────────────
        if has_file(exported_file) and not config.overwrite:
            warnings.warn(
                f"[physical_sim/isaacgym] output already exists: '{exported_file}', skipping. "
                "Set overwrite=true to re-run."
            )
            smpl_params = load_smpl_params(exported_file)
            smpl_params.coord_sys = CoordSys.OPENGL
            return PhysicalSimOutput(
                smpl_params=smpl_params,
                smpl_params_file=exported_file,
                object_pose_dir=exported_obj_pose_dir if os.path.isdir(exported_obj_pose_dir) else None,
                video_path=video_path if os.path.exists(video_path) else None,
                checkpoint_dir=ckpt_dir if os.path.exists(ckpt_dir) else None,
            )

        if config.overwrite:
            clear_outputs(exported_file, video_path, ckpt_dir)

        modes = self._resolve_modes(params.mode, params)

        for mode in modes:
            self._run_mode(mode, config, params, conda_env)

        # Locate outputs — re-read after running
        # Load exported SMPL params if available
        # The inner main.py exports to {output_dir}/export/; publish to standard paths.
        inner_export_dir = os.path.join(config.output_dir, "export")
        inner_smpl = os.path.join(inner_export_dir, "smpl_params_optimized.npz")
        inner_obj_poses = os.path.join(inner_export_dir, "object_poses")

        # Publish SMPL params from export/ to standard path
        if os.path.exists(inner_smpl) and not os.path.exists(exported_file):
            import shutil
            shutil.copy2(inner_smpl, exported_file)

        # Publish object poses from export/ to standard path
        if os.path.isdir(inner_obj_poses):
            publish_dir(inner_obj_poses, exported_obj_pose_dir)

        if os.path.exists(exported_file):
            smpl_params = load_smpl_params(exported_file)
        else:
            # Fallback: load input params
            smpl_params = load_smpl_params(config.smpl_params_file)

        # Physical simulation operates in OPENGL internally and exports OpenGL
        smpl_params.coord_sys = CoordSys.OPENGL

        return PhysicalSimOutput(
            smpl_params=smpl_params,
            smpl_params_file=exported_file if os.path.exists(exported_file) else config.smpl_params_file,
            object_pose_dir=exported_obj_pose_dir if os.path.isdir(exported_obj_pose_dir) else None,
            video_path=video_path if os.path.exists(video_path) else None,
            checkpoint_dir=ckpt_dir if os.path.exists(ckpt_dir) else None,
        )

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_modes(mode: str, params: IsaacGymParams) -> list[str]:
        """Resolve the run mode(s)."""
        if mode == "all":
            return ["prepare", "train", "test"]
        return [mode]

    def _run_mode(self, mode: str, config: PhysicalSimConfig, params: IsaacGymParams, conda_env: str) -> None:
        """Run a single mode (prepare/train/test/export)."""
        cmd = [
            "conda", "run", "--prefix", conda_env, "--no-capture-output",
            "python", "-m", "mocap_hoi4d.physical_sim.backends.isaacgym.physical_tracking.main",
            mode,
            "--smpl-model-path", os.path.expanduser(config.smpl_model_path),
            "--output-dir", config.output_dir,
        ]

        # --device is only accepted by train/test/export/preview, not prepare
        if mode != "prepare":
            cmd += ["--device", str(config.device)]

        if mode == "prepare":
            cmd += [
                "--smpl-params-file", config.smpl_params_file,
                "--object-mesh", config.object_mesh,
                "--object-poses", config.object_poses_dir,
            ]
            if params.manually_fix_around_x_degrees is not None:
                cmd += ["--manually-fix-around-x-degrees", str(params.manually_fix_around_x_degrees)]
            if params.l_leg_freeze_until_frame > 0:
                cmd += ["--l-leg-freeze-until-frame", str(params.l_leg_freeze_until_frame)]
            if params.r_leg_freeze_until_frame > 0:
                cmd += ["--r-leg-freeze-until-frame", str(params.r_leg_freeze_until_frame)]

        elif mode == "preview":
            cmd += ["--source", "prepared"]

        elif mode == "train":
            cmd += self._training_args(params)
            # Default init-settle-dump-dir based on output_dir
            init_settle_dump_dir = os.path.join(config.output_dir, "init_settle_dump")
            cmd += ["--init-settle-dump-dir", init_settle_dump_dir]

        elif mode in ("test", "export"):
            ckpt = params.checkpoint or os.path.join(config.output_dir, "ckpt")
            cmd += ["--ckpt", ckpt]
            cmd += self._training_args(params)
            # Default init-settle-dump-dir based on output_dir
            init_settle_dump_dir = os.path.join(config.output_dir, "init_settle_dump")
            cmd += ["--init-settle-dump-dir", init_settle_dump_dir]
            if mode == "test":
                video_path = os.path.join(config.output_dir, "test_rollout.mp4")
                cmd += [
                    "--save-video", video_path,
                    "--export-smplx",
                    "--video-layout", params.video_layout,
                ]

        subprocess.run(cmd, check=True)

    @staticmethod
    def _training_args(params: IsaacGymParams) -> list[str]:
        """Build common training/test arguments."""
        args = [
            "--num-envs", str(params.num_envs),
            "--episode-length", str(params.episode_length),
            "--action-scale-factor", str(params.action_scale_factor),
            "--vel-reward-weight", str(params.vel_reward_weight),
            "--hand-orient-weight-scale", str(params.hand_orient_weight_scale),
            "--hand-pos-related-weight-scale", str(params.hand_pos_related_weight_scale),
            "--obj-reward-term-threshold", str(params.obj_reward_term_threshold),
            "--obj-reward-term-steps", str(params.obj_reward_term_steps),
            "--contact-reward-weight", str(params.contact_reward_weight),
            "--contact-warmup-steps", str(params.contact_warmup_steps),
            "--max-depenetration-velocity", str(params.max_depenetration_velocity),
            "--num-position-iterations", str(params.num_position_iterations),
            "--init-settle-steps", str(params.init_settle_steps),
            "--obj-ref-kp", str(params.obj_ref_kp),
            "--obj-ref-kd", str(params.obj_ref_kd),
            "--obj-ref-kp-orient", str(params.obj_ref_kp_orient),
            "--obj-ref-kd-orient", str(params.obj_ref_kd_orient),
            "--obj-ref-decay-start", str(params.obj_ref_decay_start),
            "--obj-ref-decay-end", str(params.obj_ref_decay_end),
            "--settle-attract-steps", str(params.settle_attract_steps),
            "--settle-attract-radius", str(params.settle_attract_radius),
            "--settle-adhesion-kp", str(params.settle_adhesion_kp),
            "--video-interval", str(params.video_interval),
            "--max-epochs", str(params.max_epochs),
            "--save-interval", str(params.save_interval),
            "--no-headless"
        ]
        if params.dynamic_object:
            args.append("--dynamic-object")
        args.append("--no-random-init")
        return args
