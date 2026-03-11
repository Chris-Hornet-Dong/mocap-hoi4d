"""Hunyuan3D (external mesh) backend for object reconstruction.

Uses an externally-provided mesh (e.g. from Hunyuan3D) as the canonical
object mesh, optionally scaling it.

This backend ONLY produces a canonical mesh.
Object pose tracking (FoundationPose) is handled by the coarse_align stage.
"""

from __future__ import annotations

import os
import warnings

from mocap_hoi4d.core.registry import register
from mocap_hoi4d.core.stage_state import has_file, clear_outputs
from mocap_hoi4d.core.mesh_utils import scale_mesh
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

        # Standard (backend-agnostic) output path
        std_mesh = os.path.join(config.output_dir, CANONICAL_MESH_FILE)

        canon_mesh = config.canonical_mesh_path
        scaled_mesh = os.path.join(config.output_dir, "scaled_mesh.ply")

        # ── Overwrite / skip logic ────────────────────────────────────
        if config.mesh_scale is not None and has_file(scaled_mesh) and not config.overwrite:
            warnings.warn(
                f"[object_recon/hy3d] output already exists: '{scaled_mesh}', skipping. "
                "Set overwrite=true to re-run."
            )
            publish_file(scaled_mesh, std_mesh)
            return ObjectReconOutput(canonical_mesh_path=std_mesh)

        if config.overwrite:
            clear_outputs(scaled_mesh)

        # Scale if needed
        if config.mesh_scale is not None:
            scale_mesh(canon_mesh, scaled_mesh, config.mesh_scale)
            canon_mesh = scaled_mesh

        # Publish to standard (backend-agnostic) path
        publish_file(canon_mesh, std_mesh)
        return ObjectReconOutput(canonical_mesh_path=std_mesh)
