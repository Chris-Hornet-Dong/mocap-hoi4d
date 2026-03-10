"""SAM3D-Body + MHR → SMPL + HaMeR hand pose backend.

Pipeline steps
--------------
1. SAM3D-Body: reconstruct per-frame human meshes from frames + masks + depth
2. MHR → SMPL: convert mesh topology to SMPL-X parameters
3. HaMeR: estimate hand pose parameters and merge into SMPL-X

This backend wraps the legacy tools:
- ``_legacy.tools.run_sam_3d_body``
- ``_legacy.mhr_smpl.mhr_to_smpl``
- ``_legacy.tools.extract_hand_keypoints_hamer``
"""

from __future__ import annotations

import os
import subprocess

import numpy as np

from mocap_hoi4d.core.registry import register
from mocap_hoi4d.core.types import CoordSys, SmplParams
from mocap_hoi4d.core.io import load_smpl_params, save_smpl_params
from mocap_hoi4d.human_recon.api import HumanReconConfig, HumanReconOutput


@register("human_recon", "sam3d_mhr")
class Sam3dMhrBackend:
    """Human reconstruction using SAM3D-Body + MHR + HaMeR."""

    def run(self, config: HumanReconConfig) -> HumanReconOutput:
        # Backend-specific params
        params = config.sam3d_mhr

        sam3d_dir = os.path.join(config.output_dir, "sam3d_body")
        mhr_params_file = os.path.join(sam3d_dir, "to_smpl.npz")
        mhr_meshes_dir = os.path.join(sam3d_dir, "to_smpl_meshes")
        hand_kp_file = os.path.join(config.output_dir, "hand_keypoints_hamer.npz")

        # Step 1: SAM3D-Body reconstruction
        self._run_sam3d_body(
            frames_dir=config.frames_dir,
            masks_dir=config.human_masks_dir,
            depth_dir=config.depth_dir,
            output_dir=sam3d_dir,
            save_preview=params.save_preview,
        )

        # Step 2: MHR → SMPL conversion
        self._run_mhr_to_smpl(
            input_meshes_dir=os.path.join(sam3d_dir, "frames"),
            output_params_file=mhr_params_file,
            output_meshes_dir=mhr_meshes_dir,
            smpl_model_path=config.smpl_model_path,
            smpl_model_type=config.smpl_model_type,
            gender=config.gender,
            batch_size=params.batch_size,
            device=config.device,
        )

        # Step 3: HaMeR hand pose estimation (if configured)
        if params.hamer_dir and config.video_path:
            self._run_hamer(
                video_path=config.video_path,
                output_file=hand_kp_file,
                hamer_dir=params.hamer_dir,
                smpl_params_file=mhr_params_file,
                smpl_model_path=config.smpl_model_path,
                depth_dir=config.depth_dir,
            )
        else:
            hand_kp_file = None

        # Load SMPL params and tag with coordinate system
        smpl_params = load_smpl_params(mhr_params_file)
        # SAM3D-Body + MHR outputs are in OPENCV convention
        smpl_params.coord_sys = CoordSys.OPENCV

        return HumanReconOutput(
            smpl_params=smpl_params,
            smpl_params_file=mhr_params_file,
            meshes_dir=mhr_meshes_dir,
            hand_keypoints_file=hand_kp_file,
        )

    # ------------------------------------------------------------------
    # Internal steps
    # ------------------------------------------------------------------

    @staticmethod
    def _run_sam3d_body(
        frames_dir: str,
        masks_dir: str,
        depth_dir: str,
        output_dir: str,
        save_preview: bool = True,
    ) -> None:
        """Run SAM3D-Body human mesh reconstruction."""
        script = os.path.join(
            os.path.dirname(__file__), "..", "..", "..", "_legacy", "tools",
            "run_sam_3d_body.py"
        )
        script = os.path.normpath(script)

        if not os.path.exists(script):
            raise FileNotFoundError(f"Legacy tool not found: {script}")

        cmd = [
            "python", script,
            "--frames-dir", frames_dir,
            "--masks-dir", masks_dir,
            "--moge-dir", depth_dir,
            "--output-dir", output_dir,
        ]
        if save_preview:
            cmd.append("--save-preview")
        subprocess.run(cmd, check=True)

    @staticmethod
    def _run_mhr_to_smpl(
        input_meshes_dir: str,
        output_params_file: str,
        output_meshes_dir: str,
        smpl_model_path: str,
        smpl_model_type: str = "smplx",
        gender: str = "neutral",
        batch_size: int = 256,
        device: str = "cuda",
    ) -> None:
        """Convert MHR mesh topology to SMPL-X parameters."""
        script = os.path.join(
            os.path.dirname(__file__), "..", "..", "..", "_legacy", "mhr_smpl",
            "mhr_to_smpl.py"
        )
        script = os.path.normpath(script)

        if not os.path.exists(script):
            raise FileNotFoundError(f"Legacy tool not found: {script}")

        cmd = [
            "python", script,
            "--input-meshes-dir", input_meshes_dir,
            "--output-params-file", output_params_file,
            "--output-meshes-dir", output_meshes_dir,
            "--smpl-model-path", smpl_model_path,
            "--smpl-model-type", smpl_model_type,
            "--gender", gender,
            "--batch-size", str(batch_size),
            "--device", device,
            "--tracking",
        ]
        subprocess.run(cmd, check=True)

    @staticmethod
    def _run_hamer(
        video_path: str,
        output_file: str,
        hamer_dir: str,
        smpl_params_file: str,
        smpl_model_path: str,
        depth_dir: str,
    ) -> None:
        """Run HaMeR hand pose estimation."""
        cmd = [
            "python", "-m",
            "mocap_hoi4d._legacy.tools.extract_hand_keypoints_hamer",
            "--video", video_path,
            "--output", output_file,
            "--hamer-dir", hamer_dir,
            "--smpl-params-file", smpl_params_file,
            "--smpl-model-path", smpl_model_path,
            "--depth-dir", depth_dir,
        ]
        subprocess.run(cmd, check=True)
