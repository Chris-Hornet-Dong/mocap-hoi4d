"""SAM3 + MoGe backend for the preprocessing stage.

Pipeline steps
--------------
1. Extract video frames to ``{output_dir}/frames/``
2. Run SAM3 segmentation → ``{output_dir}/masks/human/``, ``{output_dir}/masks/object/``
3. Run MoGe monocular depth → ``{output_dir}/depths/``
4. (Optional) Smooth depth maps

This backend wraps the legacy tools:
- ``_legacy.tools.get_video_masks``
- ``_legacy.tools.get_video_depths``
- ``_legacy.tools.smooth_video_depths``
"""

from __future__ import annotations

import os
import subprocess
import shutil
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

from mocap_hoi4d.core.registry import register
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
        human_mask_dir = os.path.join(config.output_dir, "masks", "human")
        object_mask_dir = os.path.join(config.output_dir, "masks", "object")
        depth_dir = os.path.join(config.output_dir, "depths")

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
        self._run_sam3_masks(
            checkpoint=params.sam3_checkpoint,
            video_path=config.video_path,
            output_dir=os.path.join(config.output_dir, "masks"),
            human_prompt=params.human_prompt,
            object_prompt=params.object_prompt,
        )

        # Step 3: Run MoGe depth estimation
        self._run_moge_depths(
            checkpoint=params.moge_checkpoint,
            video_path=config.video_path,
            output_dir=depth_dir,
        )

        # Step 4: Smooth depths (optional)
        smoothed_depth_dir = depth_dir
        if params.smooth_depths:
            smoothed_depth_dir = os.path.join(depth_dir, "smoothed")
            self._smooth_depths(
                input_dir=depth_dir,
                mask_dirs=[human_mask_dir, object_mask_dir],
                output_dir=smoothed_depth_dir,
            )

        # Build output
        frames = discover_frame_sequence(frames_dir, fps=config.fps or 30.0)

        # Read camera intrinsics from MoGe output or estimate from frame size
        camera = self._get_camera_intrinsics(
            depth_dir=depth_dir, width=frames.width, height=frames.height
        )

        return PreprocessingOutput(
            frames=frames,
            human_masks=MaskSet(
                masks_dir=human_mask_dir,
                entity_name="human",
                num_frames=frames.num_frames,
            ),
            object_masks=MaskSet(
                masks_dir=object_mask_dir,
                entity_name="object",
                num_frames=frames.num_frames,
            ),
            depth_maps=DepthMaps(
                depth_dir=smoothed_depth_dir,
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
        """Extract frames from video using ffmpeg."""
        os.makedirs(output_dir, exist_ok=True)
        cmd = ["ffmpeg", "-i", video_path, "-q:v", "1"]
        if fps > 0:
            cmd += ["-vf", f"fps={fps}"]
        cmd += [os.path.join(output_dir, "frame_%06d.png")]
        subprocess.run(cmd, check=True, capture_output=True)

    @staticmethod
    def _run_sam3_masks(
        checkpoint: str,
        video_path: str,
        output_dir: str,
        human_prompt: str,
        object_prompt: str,
    ) -> None:
        """Run SAM3 segmentation.

        Delegates to the legacy ``get_video_masks.py`` tool.
        """
        script = os.path.join(
            os.path.dirname(__file__), "..", "..", "..", "_legacy", "tools", "get_video_masks.py"
        )
        script = os.path.normpath(script)

        if not os.path.exists(script):
            raise FileNotFoundError(
                f"Legacy tool not found: {script}. "
                "Ensure mocap_hoi4d/_legacy/tools/ is present."
            )

        cmd = [
            "python", script,
            "--checkpoint-path", checkpoint,
            "--video-path", video_path,
            "--output_dir", output_dir,
            "--human-prompt", human_prompt,
            "--object-prompt", object_prompt,
        ]
        subprocess.run(cmd, check=True)

    @staticmethod
    def _run_moge_depths(
        checkpoint: str,
        video_path: str,
        output_dir: str,
    ) -> None:
        """Run MoGe-2 monocular depth estimation.

        Delegates to the legacy ``get_video_depths.py`` tool.
        """
        script = os.path.join(
            os.path.dirname(__file__), "..", "..", "..", "_legacy", "tools", "get_video_depths.py"
        )
        script = os.path.normpath(script)

        if not os.path.exists(script):
            raise FileNotFoundError(
                f"Legacy tool not found: {script}. "
                "Ensure mocap_hoi4d/_legacy/tools/ is present."
            )

        cmd = [
            "python", script,
            "--checkpoint-path", checkpoint,
            "--video-path", video_path,
            "--output-dir", output_dir,
        ]
        subprocess.run(cmd, check=True)

    @staticmethod
    def _smooth_depths(
        input_dir: str,
        mask_dirs: list[str],
        output_dir: str,
    ) -> None:
        """Smooth depth maps using mask-guided temporal filtering."""
        script = os.path.join(
            os.path.dirname(__file__), "..", "..", "..", "_legacy", "tools", "smooth_video_depths.py"
        )
        script = os.path.normpath(script)

        if not os.path.exists(script):
            raise FileNotFoundError(f"Legacy tool not found: {script}")

        cmd = [
            "python", script,
            "--input-dir", input_dir,
            "--output-dir", output_dir,
        ]
        for md in mask_dirs:
            cmd += ["--mask-dir", md]
        subprocess.run(cmd, check=True)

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
