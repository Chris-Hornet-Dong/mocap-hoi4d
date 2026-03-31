"""Depth alignment + FoundationPose backend for coarse alignment.

Sub-steps
---------
1. Align SMPL translation to monocular depth maps + temporal smoothing  (human)
2. Track 6-DoF object pose via FoundationPose  (object)

The SMPL alignment script (``align_smpl.py``) is called directly as a
subprocess since it's a standalone script. FoundationPose is dispatched via
``foundationpose/run_video_pose.sh`` and can run either inside Docker or via
an explicitly provided Python interpreter from a dedicated environment.
"""

from __future__ import annotations

import os
import subprocess
import sys
import warnings

import numpy as np

from mocap_hoi4d.core.registry import register
from mocap_hoi4d.core.stage_state import has_file, has_nonempty_dir, clear_outputs, publish_file, publish_dir
from mocap_hoi4d.core.types import CoordSys, ObjectPoseSequence
from mocap_hoi4d.core.io import load_smpl_params
from mocap_hoi4d.coarse_align.api import (
    CoarseAlignConfig, CoarseAlignOutput,
    SMPL_ALIGNED_FILE, OBJECT_POSES_DIR,
)


@register("coarse_align", "depth_align")
class DepthAlignBackend:
    """SMPL-to-depth alignment + FoundationPose object tracking."""

    def run(self, config: CoarseAlignConfig) -> CoarseAlignOutput:
        # Backend-specific params
        params = config.depth_align

        os.makedirs(config.output_dir, exist_ok=True)

        aligned_file = os.path.join(config.output_dir, SMPL_ALIGNED_FILE)
        std_pose_dir = os.path.join(config.output_dir, OBJECT_POSES_DIR)
        fp_dir = os.path.join(config.output_dir, "foundationpose_pose")
        fp_poses_dir_smooth = os.path.join(fp_dir, "debug", "ob_in_cam_gl_smoothed")
        fp_poses_dir_raw = os.path.join(fp_dir, "debug", "ob_in_cam_gl")

        # ── Overwrite / skip logic ────────────────────────────────────
        human_done = has_file(aligned_file)
        object_done = (
            not config.canonical_mesh_path
            or has_nonempty_dir(fp_poses_dir_smooth, suffixes=[".txt"])
            or has_nonempty_dir(fp_poses_dir_raw, suffixes=[".txt"])
        )
        all_done = human_done and object_done

        if all_done and not config.overwrite:
            warnings.warn(
                f"[coarse_align/depth_align] outputs already exist under '{config.output_dir}', skipping. "
                "Set overwrite=true to re-run."
            )
            return self._load_output(config, aligned_file, fp_dir)

        if config.overwrite:
            clear_outputs(aligned_file, fp_dir)

        # ── Step 1: Object pose tracking (FoundationPose) ─────────────
        object_poses = None
        object_pose_dir = None
        canonical_mesh = config.canonical_mesh_path or None

        if config.canonical_mesh_path and config.object_masks_dir:
            self._run_foundationpose(
                mesh_file=config.canonical_mesh_path,
                depth_dir=config.depth_dir,
                mask_dir=config.object_masks_dir,
                frames_dir=config.frames_dir,
                output_dir=fp_dir,
                object_id=params.object_id,
                est_refine_iter=params.est_refine_iter,
                track_refine_iter=params.track_refine_iter,
                smooth_poses=params.smooth_object_poses,
                auto_scale_search=params.auto_scale_search,
                foundationpose_python=params.foundationpose_python,
                host_python=sys.executable,
            )

            # Load tracked poses (already converted to OpenGL by run_video_pose.sh)
            object_pose_dir = os.path.join(fp_dir, "debug", "ob_in_cam_gl_smoothed")
            if not os.path.isdir(object_pose_dir):
                object_pose_dir = os.path.join(fp_dir, "debug", "ob_in_cam_gl")

            # Publish to standard (backend-agnostic) path
            publish_dir(object_pose_dir, std_pose_dir)
            object_pose_dir = std_pose_dir

            object_poses = self._load_fp_poses(object_pose_dir, config.canonical_mesh_path)

        # ── Step 2: Human SMPL alignment ──────────────────────────────
        if not has_file(aligned_file) or config.overwrite:
            self._run_human_alignment(config, params)
        else:
            warnings.warn(f"SMPL alignment file already exists: '{aligned_file}'. Skip")

        smpl_params = load_smpl_params(aligned_file)
        smpl_params.coord_sys = CoordSys.OPENGL

        return CoarseAlignOutput(
            smpl_params=smpl_params,
            smpl_params_file=aligned_file,
            object_poses=object_poses,
            object_pose_dir=object_pose_dir,
            canonical_mesh_path=canonical_mesh,
        )

    # ------------------------------------------------------------------
    # Output loading helper
    # ------------------------------------------------------------------

    def _load_output(self, config: CoarseAlignConfig, aligned_file: str, fp_dir: str) -> CoarseAlignOutput:
        """Build output from existing on-disk results (skip path)."""
        smpl_params = load_smpl_params(aligned_file)
        smpl_params.coord_sys = CoordSys.OPENGL

        object_poses = None
        object_pose_dir = None
        canonical_mesh = config.canonical_mesh_path or None

        std_pose_dir = os.path.join(config.output_dir, OBJECT_POSES_DIR)

        if config.canonical_mesh_path:
            # Try standard path first, then fallback to FoundationPose internal paths
            if has_nonempty_dir(std_pose_dir, suffixes=[".txt"]):
                object_pose_dir = std_pose_dir
            else:
                fp_pose_dir = os.path.join(fp_dir, "debug", "ob_in_cam_gl_smoothed")
                if not os.path.isdir(fp_pose_dir):
                    fp_pose_dir = os.path.join(fp_dir, "debug", "ob_in_cam_gl")
                if os.path.isdir(fp_pose_dir):
                    publish_dir(fp_pose_dir, std_pose_dir)
                    object_pose_dir = std_pose_dir

            if object_pose_dir:
                object_poses = self._load_fp_poses(object_pose_dir, config.canonical_mesh_path)

        return CoarseAlignOutput(
            smpl_params=smpl_params,
            smpl_params_file=aligned_file,
            object_poses=object_poses,
            object_pose_dir=object_pose_dir,
            canonical_mesh_path=canonical_mesh,
        )

    # ------------------------------------------------------------------
    # Human alignment
    # ------------------------------------------------------------------

    @staticmethod
    def _run_human_alignment(config: CoarseAlignConfig, params) -> None:
        """Run the SMPL-to-depth alignment script (co-located in this directory)."""
        script = os.path.join(os.path.dirname(__file__), "align_smpl.py")
        script = os.path.normpath(script)

        if not os.path.exists(script):
            raise FileNotFoundError(f"Alignment script not found: {script}")

        cmd = [
            sys.executable, script,
            "--smpl-params-file", config.smpl_params_file,
            "--smpl-model-path", config.smpl_model_path,
            "--smpl-model-type", config.smpl_model_type,
            "--gender", config.gender,
            "--depth-dir", config.depth_dir,
            "--human-mask-dir", config.human_mask_dir,
            "--frames-dir", config.frames_dir,
            "--output-dir", config.output_dir,
            "--device", config.device,
            "--preview-renderer", params.preview_renderer,
            "--align-iters", str(params.align_iters),
            "--align-lr", str(params.align_lr),
            "--smooth-transl-weight", str(params.smooth_transl_weight),
            "--reproj-weight", str(params.reproj_weight),
            "--reproj-sigma", str(params.reproj_sigma),
            "--pose-lr-factor", str(params.pose_lr_factor),
            "--pose-reg-weight", str(params.pose_reg_weight),
            "--joint2d-weight", str(params.joint2d_weight),
            "--global-orient-smooth-alpha", str(params.global_orient_smooth_alpha),
            "--pose-smooth-alpha", str(params.pose_smooth_alpha),
        ]

        if params.smooth_transl_init:
            cmd.append("--smooth-transl-init")
        if params.optimize_all_params:
            cmd.append("--optimize-all-params")
        if params.smooth_global_orient:
            cmd.append("--smooth-global-orient")
        if params.smooth_pose:
            cmd.append("--smooth-pose")

        subprocess.run(cmd, check=True)

    # ------------------------------------------------------------------
    # Object pose tracking (FoundationPose)
    # ------------------------------------------------------------------

    @staticmethod
    def _run_foundationpose(
        mesh_file: str,
        depth_dir: str,
        mask_dir: str,
        frames_dir: str,
        output_dir: str,
        object_id: int = 0,
        est_refine_iter: int = 10,
        track_refine_iter: int = 10,
        smooth_poses: bool = True,
        auto_scale_search: bool = False,
        foundationpose_python: str = "",
        host_python: str = "python",
    ) -> None:
        """Run FoundationPose via the helper script co-located in this directory."""
        script = os.path.join(
            os.path.dirname(__file__), "foundationpose", "run_video_pose.sh"
        )
        script = os.path.normpath(script)

        cmd = [
            "bash", script,
            "--mesh-file", mesh_file,
            "--depth-dir", depth_dir,
            "--mask-dir", mask_dir,
            "--frames-dir", frames_dir,
            "--output-dir", output_dir,
            "--object-id", str(object_id),
            "--est-refine-iter", str(est_refine_iter),
            "--track-refine-iter", str(track_refine_iter),
        ]
        if foundationpose_python:
            cmd.extend(["--foundationpose-python", foundationpose_python])
        if host_python:
            cmd.extend(["--host-python", host_python])
        if smooth_poses:
            cmd.append("--smooth-poses")
        if not auto_scale_search:
            cmd.append("--no-auto-scale-search")
        subprocess.run(cmd, check=True)

    @staticmethod
    def _load_fp_poses(pose_dir: str, canonical_mesh_path: str) -> ObjectPoseSequence:
        """Load FoundationPose output poses."""
        txt_files = sorted(
            f for f in os.listdir(pose_dir) if f.endswith(".txt")
        )
        poses = []
        for fname in txt_files:
            pose = np.loadtxt(os.path.join(pose_dir, fname))
            if pose.shape == (4, 4):
                poses.append(pose)
            else:
                poses.append(pose.reshape(4, 4))

        poses_4x4 = np.stack(poses, axis=0) if poses else np.zeros((0, 4, 4))

        return ObjectPoseSequence(
            poses_4x4=poses_4x4,
            canonical_mesh_path=canonical_mesh_path,
            coord_sys=CoordSys.OPENGL,  # The pose matrix is already converted to OPENGL.
        )
