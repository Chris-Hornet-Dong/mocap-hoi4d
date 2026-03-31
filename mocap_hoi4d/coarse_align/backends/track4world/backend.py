"""Track4World coarse alignment backend.

Sub-steps
---------
1. Prepare combined dynamic masks from preprocessing human + object masks
2. Run Track4World 4D reconstruction via subprocess (track4world conda env)
3. Align human SMPL to Track4World depth (reuses align_smpl.py from depth_align)
4. Align object via ICP + Chamfer optimization per frame
"""

from __future__ import annotations

import json
import os
import subprocess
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


@register("coarse_align", "track4world")
class Track4WorldBackend:
    """Track4World 4D pointmaps + ICP/Chamfer object alignment."""

    def run(self, config: CoarseAlignConfig) -> CoarseAlignOutput:
        params = config.track4world

        os.makedirs(config.output_dir, exist_ok=True)

        aligned_file = os.path.join(config.output_dir, SMPL_ALIGNED_FILE)
        std_pose_dir = os.path.join(config.output_dir, OBJECT_POSES_DIR)
        t4w_dir = os.path.join(config.output_dir, "track4world")
        pointmaps_path = os.path.join(t4w_dir, "all_pointmaps.npy")
        meta_path = os.path.join(t4w_dir, "meta.json")

        # ── Overwrite / skip logic ────────────────────────────────────
        human_done = has_file(aligned_file)
        object_done = (
            not config.canonical_mesh_path
            or has_nonempty_dir(std_pose_dir, suffixes=[".txt"])
        )
        all_done = human_done and object_done

        if all_done and not config.overwrite:
            warnings.warn(
                f"[coarse_align/track4world] outputs already exist under "
                f"'{config.output_dir}', skipping. Set overwrite=true to re-run."
            )
            return self._load_output(config, aligned_file, std_pose_dir)

        if config.overwrite:
            clear_outputs(aligned_file, std_pose_dir, t4w_dir)

        # ── Step 1: Prepare combined dynamic masks ────────────────────
        dynamic_mask_dir = os.path.join(config.output_dir, "masks_dynamic")
        self._prepare_dynamic_masks(
            config.human_mask_dir, config.object_masks_dir, dynamic_mask_dir
        )

        # ── Step 2: Run Track4World via subprocess ────────────────────
        if not has_file(pointmaps_path) or config.overwrite:
            self._run_track4world(
                video_path=config.video_path,
                data_dir=config.output_dir,
                mask_dir=dynamic_mask_dir,
                params=params,
            )

        # Load pointmaps and metadata
        pointmaps = np.load(pointmaps_path)  # (T, H, W, 3)
        meta = {}
        if os.path.exists(meta_path):
            with open(meta_path) as f:
                meta = json.load(f)

        # ── Step 3: Human SMPL alignment ──────────────────────────────
        # Reuse align_smpl.py from depth_align backend.
        # We generate depth maps from Track4World z-channel and scale
        # camera intrinsics to the inference resolution.
        if not has_file(aligned_file) or config.overwrite:
            t4w_depth_dir = os.path.join(config.output_dir, "track4world_depths")
            self._extract_depths_from_pointmaps(pointmaps, t4w_depth_dir, meta)

            self._run_human_alignment(config, params, t4w_depth_dir)

        # ── Step 4: Object alignment (ICP + Chamfer) ──────────────────
        object_poses = None
        canonical_mesh = config.canonical_mesh_path or None

        if config.canonical_mesh_path and config.object_masks_dir:
            from .align_object import align_object_sequence

            object_poses, scaled_mesh_path = align_object_sequence(
                canonical_mesh_path=config.canonical_mesh_path,
                pointmaps=pointmaps,
                object_masks_dir=config.object_masks_dir,
                output_dir=config.output_dir,
                meta=meta,
                n_obj_sample=params.n_obj_sample,
                icp_threshold=params.icp_threshold,
                chamfer_max_iter=params.chamfer_max_iter,
            )

            # Publish poses to standard path
            internal_pose_dir = os.path.join(config.output_dir, "track4world_poses")
            if os.path.isdir(internal_pose_dir):
                publish_dir(internal_pose_dir, std_pose_dir)

            if scaled_mesh_path:
                canonical_mesh = scaled_mesh_path

        # ── Build output ──────────────────────────────────────────────
        smpl_params = load_smpl_params(aligned_file)
        smpl_params.coord_sys = CoordSys.OPENGL

        return CoarseAlignOutput(
            smpl_params=smpl_params,
            smpl_params_file=aligned_file,
            object_poses=object_poses,
            object_pose_dir=std_pose_dir if object_poses else None,
            canonical_mesh_path=canonical_mesh,
        )

    # ------------------------------------------------------------------
    # Output loading helper (skip path)
    # ------------------------------------------------------------------

    def _load_output(
        self, config: CoarseAlignConfig, aligned_file: str, std_pose_dir: str,
    ) -> CoarseAlignOutput:
        smpl_params = load_smpl_params(aligned_file)
        smpl_params.coord_sys = CoordSys.OPENGL

        object_poses = None
        object_pose_dir = None
        canonical_mesh = config.canonical_mesh_path or None

        if config.canonical_mesh_path and has_nonempty_dir(std_pose_dir, suffixes=[".txt"]):
            object_pose_dir = std_pose_dir
            object_poses = self._load_poses(std_pose_dir, config.canonical_mesh_path)

        return CoarseAlignOutput(
            smpl_params=smpl_params,
            smpl_params_file=aligned_file,
            object_poses=object_poses,
            object_pose_dir=object_pose_dir,
            canonical_mesh_path=canonical_mesh,
        )

    # ------------------------------------------------------------------
    # Step 1: Prepare combined dynamic masks
    # ------------------------------------------------------------------

    @staticmethod
    def _prepare_dynamic_masks(
        human_mask_dir: str,
        object_mask_dir: str,
        output_dir: str,
    ) -> None:
        """Merge human + object masks into combined dynamic masks for Track4World."""
        import cv2

        os.makedirs(output_dir, exist_ok=True)

        h_files = sorted(f for f in os.listdir(human_mask_dir) if f.endswith(".png")) if os.path.isdir(human_mask_dir) else []
        o_files = sorted(f for f in os.listdir(object_mask_dir) if f.endswith(".png")) if os.path.isdir(object_mask_dir) else []

        # Build a dict of all frame stems
        all_stems: dict[str, tuple[str | None, str | None]] = {}
        for f in h_files:
            stem = os.path.splitext(f)[0]
            all_stems[stem] = (os.path.join(human_mask_dir, f), None)
        for f in o_files:
            stem = os.path.splitext(f)[0]
            h_path = all_stems.get(stem, (None, None))[0]
            all_stems[stem] = (h_path, os.path.join(object_mask_dir, f))

        for stem in sorted(all_stems.keys()):
            h_path, o_path = all_stems[stem]

            if h_path:
                h_mask = cv2.imread(h_path, cv2.IMREAD_GRAYSCALE)
            else:
                # Get size from object mask
                o_tmp = cv2.imread(o_path, cv2.IMREAD_GRAYSCALE)
                h_mask = np.zeros_like(o_tmp)

            if o_path:
                o_mask = cv2.imread(o_path, cv2.IMREAD_GRAYSCALE)
            else:
                o_mask = np.zeros_like(h_mask)

            combined = np.zeros((*h_mask.shape, 3), dtype=np.uint8)
            combined[h_mask > 0] = [255, 255, 255]
            combined[o_mask > 0] = [255, 255, 255]

            cv2.imwrite(os.path.join(output_dir, f"{stem}.png"), combined)

        print(f"[track4world] Prepared {len(all_stems)} combined dynamic masks")

    # ------------------------------------------------------------------
    # Step 2: Run Track4World subprocess
    # ------------------------------------------------------------------

    @staticmethod
    def _run_track4world(
        video_path: str,
        data_dir: str,
        mask_dir: str,
        params,
    ) -> None:
        """Run Track4World inference in the track4world conda env."""
        script = os.path.join(os.path.dirname(__file__), "run_track4world.py")
        script = os.path.normpath(script)

        cmd = [
            "conda", "run", "-n", params.conda_env, "--no-banner",
            "python", script,
            "--video", video_path,
            "--data-dir", data_dir,
            "--mask-dir", mask_dir,
            "--track4world-dir", os.path.expanduser(params.track4world_dir),
            "--mode", params.mode,
            "--image-size", str(params.image_size),
            "--max-frames", str(params.max_frames),
        ]
        if params.ckpt_path:
            cmd += ["--ckpt", params.ckpt_path]

        print(f"[track4world] Running Track4World inference in '{params.conda_env}' env...")
        subprocess.run(cmd, check=True)

    # ------------------------------------------------------------------
    # Step 3: Extract depths from pointmaps + human alignment
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_depths_from_pointmaps(
        pointmaps: np.ndarray,
        output_dir: str,
        meta: dict,
    ) -> None:
        """Extract z-channel from Track4World pointmaps as depth maps."""
        os.makedirs(output_dir, exist_ok=True)
        T = pointmaps.shape[0]

        for t in range(T):
            depth = pointmaps[t, :, :, 2].copy()
            depth[~np.isfinite(depth) | (depth <= 0.1)] = 0.0
            np.save(os.path.join(output_dir, f"frame_{t:06d}.npy"), depth)

        # Save camera intrinsics scaled to inference resolution
        if "H_inf" in meta and "W_inf" in meta:
            intrinsics = {
                "width": meta["W_inf"],
                "height": meta["H_inf"],
                "note": "Track4World inference resolution",
            }
            with open(os.path.join(output_dir, "meta.json"), "w") as f:
                json.dump(intrinsics, f, indent=2)

    @staticmethod
    def _run_human_alignment(config: CoarseAlignConfig, params, depth_dir: str) -> None:
        """Run SMPL-to-depth alignment reusing align_smpl.py from depth_align."""
        # Find the align_smpl.py script in the depth_align backend directory
        depth_align_dir = os.path.join(
            os.path.dirname(os.path.dirname(__file__)), "depth_align"
        )
        script = os.path.join(depth_align_dir, "align_smpl.py")
        script = os.path.normpath(script)

        if not os.path.exists(script):
            raise FileNotFoundError(
                f"align_smpl.py not found at {script}. "
                "The depth_align backend must be installed."
            )

        cmd = [
            "python", script,
            "--smpl-params-file", config.smpl_params_file,
            "--smpl-model-path", config.smpl_model_path,
            "--smpl-model-type", config.smpl_model_type,
            "--gender", config.gender,
            "--depth-dir", depth_dir,
            "--human-mask-dir", config.human_mask_dir,
            "--frames-dir", config.frames_dir,
            "--output-dir", config.output_dir,
            "--device", config.device,
            "--align-iters", str(params.align_iters),
            "--align-lr", str(params.align_lr),
        ]
        subprocess.run(cmd, check=True)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _load_poses(pose_dir: str, canonical_mesh_path: str) -> ObjectPoseSequence:
        """Load per-frame 4x4 pose matrices from text files."""
        txt_files = sorted(f for f in os.listdir(pose_dir) if f.endswith(".txt"))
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
            coord_sys=CoordSys.OPENGL,
        )
