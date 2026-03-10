"""SAM3D-Objects backend for object reconstruction.

Pipeline steps
--------------
1. (Optional) Reconstruct canonical object mesh via SAM3D-Objects
2. (Optional) Center the reconstructed mesh at bounding-box center
3. (Optional) Scale an external mesh

This backend ONLY produces a canonical mesh.
Object pose tracking (FoundationPose) is handled by the coarse_align stage.

Wraps legacy tools:
- ``_legacy.tools.run_sam_3d_objects``
- ``_legacy.tools.center_sam3d_ply``
- ``_legacy.tools.scale_mesh``
"""

from __future__ import annotations

import os
import subprocess

from mocap_hoi4d.core.registry import register
from mocap_hoi4d.object_recon.api import ObjectReconConfig, ObjectReconOutput


@register("object_recon", "sam3d")
class Sam3dBackend:
    """Object reconstruction using SAM3D-Objects (mesh only, no pose tracking)."""

    def run(self, config: ObjectReconConfig) -> ObjectReconOutput:
        # Backend-specific params
        params = config.sam3d

        sam3d_dir = os.path.join(config.output_dir, "sam3d_objects")

        # Get canonical mesh
        if config.canonical_mesh_path:
            canon_mesh = config.canonical_mesh_path
            # Scale if needed
            if config.mesh_scale is not None:
                scaled_mesh = os.path.join(config.output_dir, "scaled_mesh.ply")
                self._scale_mesh(canon_mesh, scaled_mesh, config.mesh_scale)
                canon_mesh = scaled_mesh
        else:
            # Reconstruct via SAM3D-Objects
            self._run_sam3d_objects(
                video_path=config.video_path,
                masks_dir=config.object_masks_dir,
                depth_dir=config.depth_dir,
                output_dir=sam3d_dir,
                frame_index=params.frame_index,
                object_id=params.object_id,
            )
            # Center the reconstructed mesh
            raw_ply = os.path.join(
                sam3d_dir,
                f"frame_{params.frame_index:06d}_obj_{params.object_id:04d}.ply"
            )
            canon_mesh = os.path.join(sam3d_dir, "object.ply")
            self._center_mesh(raw_ply, canon_mesh, sam3d_dir)

        return ObjectReconOutput(canonical_mesh_path=canon_mesh)

    # ------------------------------------------------------------------
    # Internal steps
    # ------------------------------------------------------------------

    @staticmethod
    def _run_sam3d_objects(
        video_path: str,
        masks_dir: str,
        depth_dir: str,
        output_dir: str,
        frame_index: int = 0,
        object_id: int = 0,
    ) -> None:
        """Reconstruct object mesh via SAM3D-Objects."""
        script = os.path.join(
            os.path.dirname(__file__), "..", "..", "..", "_legacy", "tools",
            "run_sam_3d_objects.py"
        )
        script = os.path.normpath(script)

        cmd = [
            "python", script,
            "--video-path", video_path,
            "--masks-dir", masks_dir,
            "--moge-dir", depth_dir,
            "--output-dir", output_dir,
            "--frame-index", str(frame_index),
            "--object-id", str(object_id),
        ]
        subprocess.run(cmd, check=True)

    @staticmethod
    def _center_mesh(input_ply: str, output_ply: str, output_dir: str) -> None:
        """Center a SAM3D mesh at its bounding box center."""
        script = os.path.join(
            os.path.dirname(__file__), "..", "..", "..", "_legacy", "tools",
            "center_sam3d_ply.py"
        )
        script = os.path.normpath(script)

        basename = os.path.splitext(os.path.basename(input_ply))[0]
        offset_npy = os.path.join(output_dir, f"object-offset-{basename}.npy")

        cmd = [
            "python", script,
            "--input-ply", input_ply,
            "--output-ply", output_ply,
            "--output-offset-npy", offset_npy,
        ]
        subprocess.run(cmd, check=True)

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
