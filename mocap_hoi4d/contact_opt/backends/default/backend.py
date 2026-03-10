"""Default contact optimization backend.

Wraps the legacy ``_legacy.contact_opt`` module which provides:
- ``ContactOptConfig`` (the full detailed config dataclass)
- ``ContactOptimizer`` (the optimization engine)

This backend acts as an adapter between the new stage API and the legacy
optimizer implementation.
"""

from __future__ import annotations

import os
import sys

from mocap_hoi4d.core.registry import register
from mocap_hoi4d.core.types import CoordSys
from mocap_hoi4d.core.io import load_smpl_params, load_object_poses
from mocap_hoi4d.contact_opt.api import ContactOptConfig, ContactOptOutput


@register("contact_opt", "default")
class DefaultContactOptBackend:
    """Contact optimization using the legacy optimizer."""

    def run(self, config: ContactOptConfig) -> ContactOptOutput:
        # Backend-specific params
        params = config.default

        # Import the legacy optimizer
        legacy_path = os.path.normpath(
            os.path.join(os.path.dirname(__file__), "..", "..", "..", "_legacy")
        )
        if legacy_path not in sys.path:
            sys.path.insert(0, os.path.dirname(legacy_path))

        from mocap_hoi4d._legacy.contact_opt.optimizer import (
            ContactOptConfig as LegacyConfig,
            ContactOptimizer,
        )

        # Build legacy config from our stage config + backend params
        legacy_cfg = LegacyConfig(
            smpl_params_file=os.path.expanduser(config.smpl_params_file),
            smpl_model_path=os.path.expanduser(config.smpl_model_path),
            smpl_model_type=config.smpl_model_type,
            gender=config.gender,
            object_pose_dir=os.path.expanduser(config.object_pose_dir),
            object_mesh_file=os.path.expanduser(config.object_mesh_file),
            human_contact_mesh=os.path.expanduser(config.human_contact_mesh),
            object_contact_mesh=os.path.expanduser(config.object_contact_mesh),
            depth_dir=os.path.expanduser(config.depth_dir),
            human_mask_dir=os.path.expanduser(config.human_mask_dir),
            object_mask_dir=os.path.expanduser(config.object_mask_dir),
            frames_dir=os.path.expanduser(config.frames_dir),
            output_dir=os.path.expanduser(config.output_dir),
            num_iters=params.num_iters,
            hand_refine_iters=params.hand_refine_iters,
            optimize_hand_pose=params.optimize_hand_pose,
            freeze_global_and_lower=params.freeze_global_and_lower,
            max_obj_vertices=params.max_obj_vertices,
            w_contact=params.w_contact,
            w_penetration=params.w_penetration,
            w_depth_human=params.w_depth_human,
            w_depth_object=params.w_depth_object,
            w_temporal_smpl=params.w_temporal_smpl,
            w_temporal_obj=params.w_temporal_obj,
            hand_keypoints_file=os.path.expanduser(config.hand_keypoints_file) if config.hand_keypoints_file else "",
            render_preview=params.render_preview,
            device=config.device,
        )

        # Run optimization
        optimizer = ContactOptimizer(legacy_cfg)
        out_params, obj_poses = optimizer.optimize()
        optimizer.save_results(out_params, obj_poses)

        if params.render_preview:
            optimizer.render_preview_video()

        # Load output
        output_params_file = os.path.join(config.output_dir, "smpl_params_optimized.npz")
        output_pose_dir = os.path.join(config.output_dir, "object_poses")

        smpl_params = load_smpl_params(output_params_file)
        smpl_params.coord_sys = CoordSys.OPENCV

        return ContactOptOutput(
            smpl_params=smpl_params,
            smpl_params_file=output_params_file,
            object_pose_dir=output_pose_dir,
        )
