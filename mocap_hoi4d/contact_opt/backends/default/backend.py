"""Default contact optimization backend.

Uses the ``contact_opt_impl`` sub-package (migrated from ``_legacy.contact_opt``)
which provides:
- ``ContactOptConfig`` (the full detailed config dataclass)
- ``ContactOptimizer`` (the optimization engine)

This backend acts as an adapter between the new stage API and the
optimizer implementation.
"""

from __future__ import annotations

import os

from mocap_hoi4d.core.registry import register
from mocap_hoi4d.core.types import CoordSys
from mocap_hoi4d.core.io import load_smpl_params, load_object_poses
from mocap_hoi4d.contact_opt.api import (
    ContactOptConfig, ContactOptOutput,
    SMPL_OPTIMIZED_FILE, OBJECT_POSES_DIR,
)


@register("contact_opt", "default")
class DefaultContactOptBackend:
    """Contact optimization using the optimizer."""

    def run(self, config: ContactOptConfig) -> ContactOptOutput:
        # Backend-specific params
        params = config.default

        # Import the optimizer from the co-located implementation package
        from .contact_opt_impl.optimizer import (
            ContactOptConfig as ImplConfig,
            ContactOptimizer,
        )

        # Build impl config from our stage config + backend params.
        # Path fields come from the top-level ContactOptConfig; all tuneable
        # hyper-parameters come from ``params`` (DefaultContactOptParams).
        impl_cfg = ImplConfig(
            # ── Paths (from stage config) ──────────────────────────────
            smpl_params_file=os.path.expanduser(config.smpl_params_file),
            smpl_model_path=os.path.expanduser(config.smpl_model_path),
            object_pose_dir=os.path.expanduser(config.object_pose_dir),
            object_mesh_file=os.path.expanduser(config.object_mesh_file),
            human_contact_mesh=os.path.expanduser(config.human_contact_mesh),
            object_contact_mesh=os.path.expanduser(config.object_contact_mesh),
            depth_dir=os.path.expanduser(config.depth_dir),
            human_mask_dir=os.path.expanduser(config.human_mask_dir),
            object_mask_dir=os.path.expanduser(config.object_mask_dir),
            human_obj_id=config.human_obj_id,
            object_obj_id=config.object_obj_id,
            frames_dir=os.path.expanduser(config.frames_dir),
            output_dir=os.path.expanduser(config.output_dir),
            hand_keypoints_file=os.path.expanduser(config.hamer_hand_file) if config.hamer_hand_file else "",
            device=config.device,
            # ── SMPL model (from stage + params) ───────────────────────
            smpl_model_type=config.smpl_model_type,
            gender=config.gender,
            model_ext=params.model_ext,
            num_betas=params.num_betas,
            use_pca=params.use_pca,
            flat_hand_mean=params.flat_hand_mean,
            # ── Iteration counts ───────────────────────────────────────
            num_iters=params.num_iters,
            hand_refine_iters=params.hand_refine_iters,
            # ── Optimiser toggles ──────────────────────────────────────
            optimize_hand_pose=params.optimize_hand_pose,
            freeze_global_and_lower=params.freeze_global_and_lower,
            # ── Learning rates ─────────────────────────────────────────
            lr_smpl_transl=params.lr_smpl_transl,
            lr_smpl_orient=params.lr_smpl_orient,
            lr_smpl_pose=params.lr_smpl_pose,
            lr_hand_pose=params.lr_hand_pose,
            lr_obj_transl=params.lr_obj_transl,
            lr_obj_rot=params.lr_obj_rot,
            # ── Main-stage loss weights ────────────────────────────────
            w_depth_human=params.w_depth_human,
            w_depth_object=params.w_depth_object,
            w_contact=params.w_contact,
            w_penetration=params.w_penetration,
            w_hand_penetration=params.w_hand_penetration,
            w_smpl_pose_reg=params.w_smpl_pose_reg,
            w_smpl_head_reg=params.w_smpl_head_reg,
            w_smpl_global_reg=params.w_smpl_global_reg,
            w_smpl_transl_reg=params.w_smpl_transl_reg,
            w_hand_pose_reg=params.w_hand_pose_reg,
            w_hand_pca_prior=params.w_hand_pca_prior,
            hand_pca_comps=params.hand_pca_comps,
            w_obj_pose_reg=params.w_obj_pose_reg,
            w_obj_pose_reg_frame0=params.w_obj_pose_reg_frame0,
            w_temporal_smpl=params.w_temporal_smpl,
            w_temporal_smpl_orient=params.w_temporal_smpl_orient,
            w_temporal_smpl_pose=params.w_temporal_smpl_pose,
            w_temporal_head=params.w_temporal_head,
            w_temporal_hand=params.w_temporal_hand,
            w_temporal_obj=params.w_temporal_obj,
            w_temporal_obj_rot=params.w_temporal_obj_rot,
            # ── MANO damping ───────────────────────────────────────────
            mano_nonframe0_scale=params.mano_nonframe0_scale,
            mano_jitter_threshold=params.mano_jitter_threshold,
            mano_jitter_scale=params.mano_jitter_scale,
            # ── Hand pose frame-0 prior ────────────────────────────────
            w_hand_frame0_prior=params.w_hand_frame0_prior,
            # ── Lock contact from frame-0 ──────────────────────────────
            lock_contact_from_frame0=params.lock_contact_from_frame0,
            lock_contact_threshold=params.lock_contact_threshold,
            w_lock_contact=params.w_lock_contact,
            # ── Contact temporal consistency ────────────────────────────
            w_temporal_contact=params.w_temporal_contact,
            # ── Geometry / sampling ────────────────────────────────────
            contact_threshold=params.contact_threshold,
            penetration_samples=params.penetration_samples,
            max_depth_points=params.max_depth_points,
            max_obj_vertices=params.max_obj_vertices,
            # ── SDF-based penetration ──────────────────────────────────
            sdf_resolution=params.sdf_resolution,
            sdf_padding=params.sdf_padding,
            # ── Hand refinement stage ──────────────────────────────────
            lr_hand_refine=params.lr_hand_refine,
            lr_wrist_refine=params.lr_wrist_refine,
            w_refine_contact=params.w_refine_contact,
            w_refine_coverage=params.w_refine_coverage,
            w_refine_penetration=params.w_refine_penetration,
            w_refine_pca=params.w_refine_pca,
            w_refine_wrist_reg=params.w_refine_wrist_reg,
            w_refine_non_contact_repulsion=params.w_refine_non_contact_repulsion,
            refine_non_contact_threshold=params.refine_non_contact_threshold,
            refine_contact_threshold=params.refine_contact_threshold,
            refine_pca_comps=params.refine_pca_comps,
            # ── Hand keypoint loss ─────────────────────────────────────
            w_hand_keypoints=params.w_hand_keypoints,
            w_refine_hand_keypoints=params.w_refine_hand_keypoints,
            # ── MANO hand pose / wrist priors ──────────────────────────
            w_mano_hand_prior=params.w_mano_hand_prior,
            w_refine_mano_hand_prior=params.w_refine_mano_hand_prior,
            mano_init_hand_pose=params.mano_init_hand_pose,
            w_mano_wrist_prior=params.w_mano_wrist_prior,
            w_refine_mano_wrist_prior=params.w_refine_mano_wrist_prior,
            # ── Preview / debug ────────────────────────────────────────
            render_preview=params.render_preview,
            preview_fps=params.preview_fps,
            debug_first_frame=params.debug_first_frame,
            debug_num_frames=params.debug_num_frames,
            debug_iter_interval=params.debug_iter_interval,
        )

        # Standard (backend-agnostic) output paths
        output_params_file = os.path.join(config.output_dir, SMPL_OPTIMIZED_FILE)
        output_pose_dir = os.path.join(config.output_dir, OBJECT_POSES_DIR)

        # Run optimization
        optimizer = ContactOptimizer(impl_cfg)
        out_params, obj_poses = optimizer.optimize()
        optimizer.save_results(out_params, obj_poses)

        if params.render_preview:
            optimizer.render_preview_video()

        # Load output
        smpl_params = load_smpl_params(output_params_file)
        smpl_params.coord_sys = CoordSys.OPENGL

        return ContactOptOutput(
            smpl_params=smpl_params,
            smpl_params_file=output_params_file,
            object_pose_dir=output_pose_dir,
        )
