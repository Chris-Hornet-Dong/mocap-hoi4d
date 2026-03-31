"""Object reconstruction stage public API.

Responsibilities
----------------
1. Reconstruct canonical object mesh (SAM3D-Objects) **or**
2. Prepare an external mesh (scale / center)

This stage produces only a **canonical mesh**.  6-DoF object pose tracking
(e.g. FoundationPose) is handled by the *coarse_align* stage.

Protocol: any backend must implement ``run(config) -> ObjectReconOutput``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Protocol, runtime_checkable

from ..core.registry import get_impl


# ---------------------------------------------------------------------------
# Standard output file names (backend-agnostic)
# ---------------------------------------------------------------------------
# Every backend MUST copy / symlink its key results to these paths under
# ``config.output_dir`` so that downstream stages can locate them without
# knowing which backend was used.

CANONICAL_MESH_FILE = "canonical_mesh.ply"     # Canonical object mesh


# ---------------------------------------------------------------------------
# Backend-specific parameter groups
# ---------------------------------------------------------------------------

@dataclass
class Sam3dObjParams:
    """Parameters specific to the ``sam3d`` object reconstruction backend."""

    sam3d_objects_dir: str = "~/work/sam/sam-3d-objects"
    config_path: str = "~/work/hf-assets/sam-3d-objects/checkpoints/pipeline.yaml"
    frame_index: int = 0
    object_id: int = 0


@dataclass
class Hy3dParams:
    """Parameters specific to the ``hy3d`` backend.

    When ``canonical_mesh_path`` is set on the parent config, the mesh is used
    directly.  Otherwise the full Gemini inpaint + Hunyuan3D-2.1 pipeline runs.
    """

    gemini_api_key: str = ""          # Falls back to $GEMINI_API_KEY env var
    gemini_model: str = "gemini-3-pro-image-preview"
    hunyuan3d_model: str = "tencent/Hunyuan3D-2.1"
    rembg_session: str = "bria-rmbg"
    frame_index: int = 0
    inpaint_prompt: str = (
        "Inpaint the occluded/missing parts of the object and reconstruct "
        "a complete version of the same object.\n\n"
        "Hard constraints (must preserve):\n"
        "Preserve the exact visible shape / silhouette / contour of the object in the crop.\n"
        "Keep the object in the exact same location, same scale, and same orientation.\n"
        "Keep the same framing/crop (do not recenter, rotate, or zoom).\n"
        "Preserve the object's material, texture, color, and lighting direction.\n"
        "Do not modify areas outside the inpaint region.\n\n"
        "What to do:\n"
        "Reconstruct the hidden/occluded portions so the object looks complete and natural.\n"
        "Fill missing geometry and texture with realistic continuation.\n"
        "Maintain clean edges and object boundaries.\n\n"
        "Output requirements:\n"
        "Return the result as an isolated object on a black background.\n"
        "PNG output with transparency.\n"
        "Generate a higher-resolution render (ultra sharp details, clean edges, "
        "no artifacts, no blur, no halo/fringing).\n\n"
        "Do not change object position, scale, angle, or crop. "
        "No extra objects, no duplicated parts, no background, no shadows, "
        "no color shift, no style change, no blur, no watermark, no text."
    )


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class ObjectReconConfig:
    """Configuration for the object reconstruction stage."""

    # ── Inputs (filled by pipeline) ────────────────────────────────────
    frames_dir: str = ""
    object_masks_dir: str = ""
    depth_dir: str = ""
    output_dir: str = ""
    video_path: str = ""
    device: str = "cuda"
    overwrite: bool = False

    # ── Shared object settings ─────────────────────────────────────────
    canonical_mesh_path: Optional[str] = None
    mesh_scale: Optional[float] = None

    # ── Backend selection ──────────────────────────────────────────────
    backend: str = "sam3d"

    # ── Backend-specific params ────────────────────────────────────────
    sam3d: Sam3dObjParams = field(default_factory=Sam3dObjParams)
    hy3d: Hy3dParams = field(default_factory=Hy3dParams)


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

@dataclass
class ObjectReconOutput:
    """Output of the object reconstruction stage."""

    canonical_mesh_path: str  # Path to the canonical object mesh (.ply / .obj)


# ---------------------------------------------------------------------------
# Protocol
# ---------------------------------------------------------------------------

@runtime_checkable
class ObjectReconBackend(Protocol):
    """Protocol that all object_recon backends must satisfy."""

    def run(self, config: ObjectReconConfig) -> ObjectReconOutput: ...


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def run(config: ObjectReconConfig, backend: Optional[str] = None) -> ObjectReconOutput:
    """Run the object reconstruction stage.

    Parameters
    ----------
    config : Object reconstruction configuration.
    backend : Name of the backend to use.
              Falls back to ``config.backend`` if not given.

    Returns
    -------
    ObjectReconOutput with the canonical mesh path.
    """
    backend = backend or config.backend
    impl = get_impl("object_recon", backend)
    return impl().run(config)
