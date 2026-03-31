"""Preprocessing stage public API.

Responsibilities
----------------
1. Extract RGB frames from input video
2. Segment human and object masks (SAM3)
3. Estimate monocular depth maps (MoGe)

Protocol: any backend must implement ``run(config) -> PreprocessingOutput``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Protocol, runtime_checkable

from ..core.types import CameraIntrinsics, CoordSys, DepthMaps, FrameSequence, MaskSet
from ..core.registry import get_impl


# ---------------------------------------------------------------------------
# Backend-specific parameter groups
# ---------------------------------------------------------------------------

@dataclass
class Sam3MogeParams:
    """Parameters specific to the ``sam3_moge`` backend."""

    sam3_checkpoint: str = ""
    moge_checkpoint: str = ""
    human_prompt: str = "person"
    object_prompt: str = "object"
    human_obj_id: int = 0               # SAM3 may produce multiple objects; pick this one for human
    object_obj_id: int = 0              # SAM3 may produce multiple objects; pick this one for object
    preextracted_frames_dir: Optional[str] = None


@dataclass
class GdinoSam2MogeParams:
    """Parameters specific to the ``gdino_sam2_moge`` backend.

    Uses GroundingDINO + SAM2 for mask generation (via subprocess in the
    ``track4world`` conda env) and MoGe for depth estimation (in-process).
    """

    conda_env: str = "track4world"
    human_prompt: str = "person."
    object_prompt: str = "chair."
    box_threshold: float = 0.25
    text_threshold: float = 0.25
    sam2_checkpoint: str = ""
    sam2_config: str = "configs/sam2.1/sam2.1_hiera_l.yaml"
    grounding_model_name: str = "IDEA-Research/grounding-dino-base"
    moge_checkpoint: str = ""
    preextracted_frames_dir: Optional[str] = None


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class PreprocessingConfig:
    """Configuration for the preprocessing stage."""

    # ── Inputs (filled by pipeline) ────────────────────────────────────
    video_path: str = ""
    output_dir: str = ""
    fps: float = 0.0
    device: str = "cuda"
    overwrite: bool = False

    # ── Backend selection ──────────────────────────────────────────────
    backend: str = "sam3_moge"

    # ── Backend-specific params ────────────────────────────────────────
    sam3_moge: Sam3MogeParams = field(default_factory=Sam3MogeParams)
    gdino_sam2_moge: GdinoSam2MogeParams = field(default_factory=GdinoSam2MogeParams)


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

@dataclass
class PreprocessingOutput:
    """Output of the preprocessing stage."""

    frames: FrameSequence
    human_masks: MaskSet
    object_masks: MaskSet
    depth_maps: DepthMaps
    camera: CameraIntrinsics


# ---------------------------------------------------------------------------
# Protocol
# ---------------------------------------------------------------------------

@runtime_checkable
class PreprocessingBackend(Protocol):
    """Protocol that all preprocessing backends must satisfy."""

    def run(self, config: PreprocessingConfig) -> PreprocessingOutput: ...


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def run(config: PreprocessingConfig, backend: Optional[str] = None) -> PreprocessingOutput:
    """Run the preprocessing stage.

    Parameters
    ----------
    config : Preprocessing configuration.
    backend : Name of the backend implementation to use.
              Falls back to ``config.backend`` if not given.

    Returns
    -------
    PreprocessingOutput with frames, masks, and depth maps.
    """
    backend = backend or config.backend
    impl = get_impl("preprocessing", backend)
    return impl().run(config)
