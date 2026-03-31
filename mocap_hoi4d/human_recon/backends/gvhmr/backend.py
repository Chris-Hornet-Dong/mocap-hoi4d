"""GVHMR backend for human reconstruction.

Alternative to sam3d_mhr that uses GVHMR for direct video-to-SMPL estimation.

Note: GVHMR requires a separate conda environment. This backend runs
``run_gvhmr.py`` (co-located in this directory) via ``conda run``.
"""

from __future__ import annotations

import os
import subprocess
import warnings

from mocap_hoi4d.core.registry import register
from mocap_hoi4d.core.stage_state import has_file, clear_outputs
from mocap_hoi4d.core.types import CoordSys
from mocap_hoi4d.core.io import load_smpl_params
from mocap_hoi4d.human_recon.api import HumanReconConfig, HumanReconOutput


@register("human_recon", "gvhmr")
class GvhmrBackend:
    """Human reconstruction using GVHMR (Global-View Human Motion Recovery).

    Note: GVHMR requires a separate conda environment. This backend wraps
    ``run_gvhmr.py`` located in the same package directory.
    """

    def run(self, config: HumanReconConfig) -> HumanReconOutput:
        # Backend-specific params
        params = config.gvhmr

        gvhmr_dir = os.path.join(config.output_dir, "gvhmr")
        params_file = os.path.join(gvhmr_dir, "smpl_params_global.npz")
        std_smpl_file = os.path.join(config.output_dir, SMPL_PARAMS_FILE)

        # ── Overwrite / skip logic ────────────────────────────────────
        if has_file(params_file) and not config.overwrite:
            warnings.warn(
                f"[human_recon/gvhmr] output already exists: '{params_file}', skipping. "
                "Set overwrite=true to re-run."
            )
            publish_file(params_file, std_smpl_file)

            smpl_params = load_smpl_params(params_file)
            smpl_params.coord_sys = CoordSys.OPENCV
            return HumanReconOutput(
                smpl_params=smpl_params,
                smpl_params_file=std_smpl_file,
            )

        if config.overwrite:
            clear_outputs(gvhmr_dir)

        self._run_gvhmr(
            video_path=config.video_path,
            output_dir=gvhmr_dir,
            conda_env=params.conda_env,
        )

        smpl_params = load_smpl_params(params_file)
        smpl_params.coord_sys = CoordSys.OPENCV

        # Publish to standard (backend-agnostic) path
        publish_file(params_file, std_smpl_file)

        return HumanReconOutput(
            smpl_params=smpl_params,
            smpl_params_file=std_smpl_file,
        )

    @staticmethod
    def _run_gvhmr(video_path: str, output_dir: str, conda_env: str = "~/work/envs/gvhmr") -> None:
        """Run GVHMR in its own conda environment."""
        script = os.path.join(os.path.dirname(__file__), "run_gvhmr.py")
        script = os.path.normpath(script)

        cmd = [
            "conda", "run", "--prefix", os.path.expanduser(conda_env),
            "python", script,
            "--video", video_path,
            "--output-dir", output_dir,
            "-s",
        ]
        subprocess.run(cmd, check=True)
