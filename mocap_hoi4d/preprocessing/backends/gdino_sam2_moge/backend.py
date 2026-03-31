"""GroundingDINO + SAM2 + MoGe backend for the preprocessing stage.

Pipeline steps
--------------
1. Extract video frames to ``{output_dir}/frames/``
2. Run GroundingDINO + SAM2 mask generation via subprocess (track4world conda env)
   → ``{output_dir}/masks/human/``, ``{output_dir}/masks/object/``
3. Run MoGe monocular depth and camera intrinsics → ``{output_dir}/depths/``
"""

from __future__ import annotations

import os
import subprocess
import warnings
from pathlib import Path

import numpy as np

from mocap_hoi4d.core.registry import register
from mocap_hoi4d.core.stage_state import has_nonempty_dir, clear_outputs
from mocap_hoi4d.core.types import CameraIntrinsics, CoordSys, DepthMaps, FrameSequence, MaskSet
from mocap_hoi4d.core.io import discover_frame_sequence
from mocap_hoi4d.preprocessing.api import PreprocessingConfig, PreprocessingOutput


@register("preprocessing", "gdino_sam2_moge")
class GdinoSam2MogeBackend:
    """Preprocessing using GroundingDINO + SAM2 segmentation + MoGe-2 depth."""

    def run(self, config: PreprocessingConfig) -> PreprocessingOutput:
        params = config.gdino_sam2_moge

        frames_dir = os.path.join(config.output_dir, "frames")
        human_mask_dir = os.path.join(config.output_dir, "masks", "human")
        object_mask_dir = os.path.join(config.output_dir, "masks", "object")
        depth_dir = os.path.join(config.output_dir, "depths")

        # ── Overwrite / skip logic ────────────────────────────────────
        key_outputs = [frames_dir, human_mask_dir, object_mask_dir, depth_dir]
        all_exist = all(
            has_nonempty_dir(d, suffixes=[".png", ".npy", ".npz"])
            for d in key_outputs
        )

        if all_exist and not config.overwrite:
            warnings.warn(
                f"[preprocessing/gdino_sam2_moge] outputs already exist under "
                f"'{config.output_dir}', skipping. Set overwrite=true to re-run."
            )
            return self._build_output(config, frames_dir, human_mask_dir, object_mask_dir, depth_dir)

        if config.overwrite and all_exist:
            clear_outputs(*key_outputs)

        # Step 1: Extract frames (reuse pattern from sam3_moge)
        if params.preextracted_frames_dir:
            os.makedirs(frames_dir, exist_ok=True)
            if not os.listdir(frames_dir):
                for f in sorted(os.listdir(params.preextracted_frames_dir)):
                    src = os.path.join(params.preextracted_frames_dir, f)
                    dst = os.path.join(frames_dir, f)
                    os.symlink(src, dst)
        else:
            self._extract_frames(config.video_path, frames_dir, config.fps)

        # Step 2: Generate masks via subprocess (track4world conda env)
        self._run_mask_generation(
            frames_dir=frames_dir,
            output_dir=config.output_dir,
            params=params,
        )

        # Step 3: Run MoGe depth estimation (in-process, reuse from sam3_moge)
        from ..sam3_moge.moge_depths import MoGe2Inference

        moge = MoGe2Inference(path=os.path.expanduser(params.moge_checkpoint))
        moge.get_video_depths(
            video_path=config.video_path,
            output_dir=depth_dir,
        )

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

        camera = self._get_camera_intrinsics(
            depth_dir=depth_dir, width=frames.width, height=frames.height
        )

        return PreprocessingOutput(
            frames=frames,
            human_masks=MaskSet(
                masks_dir=human_mask_dir,
                entity_name="human",
                num_frames=frames.num_frames,
                obj_id=None,
            ),
            object_masks=MaskSet(
                masks_dir=object_mask_dir,
                entity_name="object",
                num_frames=frames.num_frames,
                obj_id=None,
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
        """Extract frames from video using ffmpeg."""
        os.makedirs(output_dir, exist_ok=True)
        cmd = ["ffmpeg", "-i", video_path, "-q:v", "1"]
        if fps > 0:
            cmd += ["-vf", f"fps={fps}"]
        cmd += ["-start_number", "0", os.path.join(output_dir, "frame_%06d.png")]
        subprocess.run(cmd, check=True, capture_output=True)

    @staticmethod
    def _run_mask_generation(
        frames_dir: str,
        output_dir: str,
        params,
    ) -> None:
        """Run GroundingDINO + SAM2 mask generation in the track4world conda env."""
        script = os.path.join(os.path.dirname(__file__), "generate_masks.py")
        script = os.path.normpath(script)

        cmd = [
            "conda", "run", "-n", params.conda_env, "--no-banner",
            "python", script,
            "--frames-dir", frames_dir,
            "--output-dir", output_dir,
            "--human-prompt", params.human_prompt,
            "--object-prompt", params.object_prompt,
            "--box-threshold", str(params.box_threshold),
            "--text-threshold", str(params.text_threshold),
            "--sam2-config", params.sam2_config,
        ]
        if params.sam2_checkpoint:
            cmd += ["--sam2-checkpoint", params.sam2_checkpoint]
        if params.grounding_model_name:
            cmd += ["--grounding-model-name", params.grounding_model_name]

        print(f"[gdino_sam2_moge] Running mask generation in '{params.conda_env}' env...")
        subprocess.run(cmd, check=True)

    @staticmethod
    def _get_camera_intrinsics(
        depth_dir: str, width: int, height: int
    ) -> CameraIntrinsics:
        """Read camera intrinsics from MoGe output or estimate from frame size."""
        intrinsics_path = os.path.join(depth_dir, "intrinsics.json")
        if os.path.exists(intrinsics_path):
            from ....core.io import load_camera_intrinsics
            return load_camera_intrinsics(intrinsics_path)

        npy_files = sorted(f for f in os.listdir(depth_dir) if f.endswith(".npz"))
        if npy_files:
            data = np.load(os.path.join(depth_dir, npy_files[0]))
            if "K" in data:
                K = data["K"]
                return CameraIntrinsics.from_matrix(K, width, height)

        focal = max(width, height)
        return CameraIntrinsics(
            fx=focal, fy=focal,
            cx=width / 2.0, cy=height / 2.0,
            width=width, height=height,
        )
