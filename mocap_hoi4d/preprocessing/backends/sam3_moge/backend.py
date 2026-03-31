"""SAM3 + MoGe backend for the preprocessing stage.

Pipeline steps
--------------
1. Extract video frames to ``{output_dir}/frames/``
2. Run SAM3 segmentation → ``{output_dir}/masks/human/``, ``{output_dir}/masks/object/``
3. Run MoGe monocular depth and camera intrinsics → ``{output_dir}/depths/``
"""

from __future__ import annotations

import os
import subprocess
import warnings
from pathlib import Path

import numpy as np
from PIL import Image

from mocap_hoi4d.core.registry import register
from mocap_hoi4d.core.stage_state import has_nonempty_dir, clear_outputs
from mocap_hoi4d.core.types import CameraIntrinsics, CoordSys, DepthMaps, FrameSequence, MaskSet
from mocap_hoi4d.core.io import discover_frame_sequence
from mocap_hoi4d.preprocessing.api import PreprocessingConfig, PreprocessingOutput


@register("preprocessing", "sam3_moge")
class Sam3MogeBackend:
    """Preprocessing using SAM3 segmentation + MoGe-2 depth estimation."""

    def run(self, config: PreprocessingConfig) -> PreprocessingOutput:
        # Backend-specific params
        params = config.sam3_moge

        frames_dir = os.path.join(config.output_dir, "frames")
        masks_dir = os.path.join(config.output_dir, "masks")
        human_mask_dir = os.path.join(config.output_dir, "masks", "human")
        object_mask_dir = os.path.join(config.output_dir, "masks", "object")
        depth_dir = os.path.join(config.output_dir, "depths")

        # ── Overwrite / skip logic ────────────────────────────────────
        key_outputs = [frames_dir, human_mask_dir, object_mask_dir, depth_dir]
        all_exist = all(has_nonempty_dir(d, suffixes=[".png", ".npy", ".npz"]) for d in key_outputs)

        if all_exist and not config.overwrite:
            warnings.warn(
                f"[preprocessing] outputs already exist under '{config.output_dir}', skipping. "
                "Set overwrite=true to re-run."
            )
            return self._build_output(config, frames_dir, human_mask_dir, object_mask_dir, depth_dir)

        if config.overwrite and all_exist:
            clear_outputs(*key_outputs)

        # Step 1: Extract frames
        if params.preextracted_frames_dir:
            # Symlink or copy pre-extracted frames
            os.makedirs(frames_dir, exist_ok=True)
            if not os.listdir(frames_dir):
                for f in sorted(os.listdir(params.preextracted_frames_dir)):
                    src = os.path.join(params.preextracted_frames_dir, f)
                    dst = os.path.join(frames_dir, f)
                    os.symlink(src, dst)
        else:
            self._extract_frames(config.video_path, frames_dir, config.fps)

        # Step 2: Run SAM3 segmentation
        from .sam3_masks import run_sam3_masks

        sam3_checkpoint = (
            os.path.expanduser(params.sam3_checkpoint)
            if params.sam3_checkpoint else None
        )
        run_sam3_masks(
            checkpoint=sam3_checkpoint,
            video_path=config.video_path,
            output_dir=masks_dir,
            human_prompt=params.human_prompt,
            object_prompt=params.object_prompt,
        )

        # Step 3: Run MoGe depth estimation
        from .moge_depths import MoGe2Inference

        moge_checkpoint = (
            os.path.expanduser(params.moge_checkpoint)
            if params.moge_checkpoint else "Ruicheng/moge-2-vitl-normal"
        )
        moge = MoGe2Inference(path=moge_checkpoint)
        moge.get_video_depths(
            video_path=config.video_path,
            output_dir=depth_dir,
        )

        # Build output
        return self._build_output(config, frames_dir, human_mask_dir, object_mask_dir, depth_dir)

    def _build_output(
        self,
        config: PreprocessingConfig,
        frames_dir: str,
        human_mask_dir: str,
        object_mask_dir: str,
        depth_dir: str,
    ) -> PreprocessingOutput:
        """Construct ``PreprocessingOutput`` from existing on-disk results."""
        frames = discover_frame_sequence(frames_dir, fps=config.fps or 30.0)

        # Read camera intrinsics from MoGe output or estimate from frame size
        camera = self._get_camera_intrinsics(
            depth_dir=depth_dir, width=frames.width, height=frames.height
        )

        params = config.sam3_moge

        return PreprocessingOutput(
            frames=frames,
            human_masks=MaskSet(
                masks_dir=human_mask_dir,
                entity_name="human",
                num_frames=frames.num_frames,
                obj_id=params.human_obj_id,
            ),
            object_masks=MaskSet(
                masks_dir=object_mask_dir,
                entity_name="object",
                num_frames=frames.num_frames,
                obj_id=params.object_obj_id,
            ),
            depth_maps=DepthMaps(
                depth_dir=depth_dir,
                camera=camera,
                coord_sys=CoordSys.OPENCV,
            ),
            camera=camera,
        )

    # ------------------------------------------------------------------
    # Internal steps
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_frames(video_path: str, output_dir: str, fps: float = 0) -> None:
        """Extract frames from video using ffmpeg.

        Output files are numbered from 0 (``frame_000000.png``) so that
        the indices align with mask and depth outputs.
        """
        os.makedirs(output_dir, exist_ok=True)
        cmd = ["ffmpeg", "-i", video_path, "-q:v", "1"]
        if fps > 0:
            cmd += ["-vf", f"fps={fps}"]
        cmd += ["-start_number", "0", os.path.join(output_dir, "frame_%06d.png")]
        subprocess.run(cmd, check=True, capture_output=True)

    @staticmethod
    def _get_camera_intrinsics(
        depth_dir: str, width: int, height: int
    ) -> CameraIntrinsics:
        """Read camera intrinsics from MoGe output or estimate from frame size."""
        intrinsics_path = os.path.join(depth_dir, "intrinsics.json")
        if os.path.exists(intrinsics_path):
            from ...core.io import load_camera_intrinsics
            return load_camera_intrinsics(intrinsics_path)

        # MoGe outputs intrinsics in .npz files
        npy_files = sorted(f for f in os.listdir(depth_dir) if f.endswith(".npz"))
        if npy_files:
            data = np.load(os.path.join(depth_dir, npy_files[0]))
            if "K" in data:
                K = data["K"]
                return CameraIntrinsics.from_matrix(K, width, height)

        # Fallback: assume reasonable intrinsics
        focal = max(width, height)
        return CameraIntrinsics(
            fx=focal, fy=focal,
            cx=width / 2.0, cy=height / 2.0,
            width=width, height=height,
        )
