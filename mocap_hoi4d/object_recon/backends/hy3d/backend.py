"""Hunyuan3D (external mesh) backend for object reconstruction.

Uses an externally-provided mesh (e.g. from Hunyuan3D) as the canonical
object mesh, optionally scaling it.

This backend ONLY produces a canonical mesh.
Object pose tracking (FoundationPose) is handled by the coarse_align stage.
"""

from __future__ import annotations

import os
import subprocess

from mocap_hoi4d.core.registry import register
from mocap_hoi4d.object_recon.api import ObjectReconConfig, ObjectReconOutput


@register("object_recon", "hy3d")
class Hy3dBackend:
    """Object reconstruction using an external Hunyuan3D-generated mesh.

    Requires ``config.canonical_mesh_path`` to be set.
    """

    def run(self, config: ObjectReconConfig) -> ObjectReconOutput:
        if not config.canonical_mesh_path:
            raise ValueError(
                "hy3d backend requires config.canonical_mesh_path "
                "to point to a Hunyuan3D-generated mesh."
            )

        os.makedirs(config.output_dir, exist_ok=True)

        canon_mesh = config.canonical_mesh_path

        # Scale if needed
        if config.mesh_scale is not None:
            scaled_mesh = os.path.join(config.output_dir, "scaled_mesh.ply")
            self._scale_mesh(canon_mesh, scaled_mesh, config.mesh_scale)
            canon_mesh = scaled_mesh

        return ObjectReconOutput(canonical_mesh_path=canon_mesh)

    @staticmethod
    def _scale_mesh(input_path: str, output_path: str, scale: float) -> None:
        """Scale a mesh uniformly."""
        script = os.path.join(
            os.path.dirname(__file__), "..", "..", "..", "_legacy", "tools",
            "scale_mesh.py"
        )
        script = os.path.normpath(script)

        cmd = [
            "python", script,
            "--input", input_path,
            "--output", output_path,
            "--scale", str(scale),
        ]
        subprocess.run(cmd, check=True)
