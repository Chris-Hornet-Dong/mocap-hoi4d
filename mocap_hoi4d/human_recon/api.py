"""Human reconstruction stage public API.

Responsibilities
----------------
1. Reconstruct per-frame human meshes (SAM3D-Body)
2. Convert mesh topology to SMPL parameters (MHR → SMPL)
3. Estimate hand pose parameters (HaMeR)

Protocol: any backend must implement ``run(config) -> HumanReconOutput``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Protocol, runtime_checkable

from ..core.types import CameraIntrinsics, CoordSys, SmplParams
from ..core.registry import get_impl


# ---------------------------------------------------------------------------
# Standard output file names (backend-agnostic)
# ---------------------------------------------------------------------------
# Every backend MUST copy / symlink its key results to these paths under
# ``config.output_dir`` so that downstream stages can locate them without
# knowing which backend was used.

SMPL_PARAMS_FILE = "smpl_params.npz"          # SMPL(-X) body parameters
HAMER_HAND_FILE  = "hamer_hand.npz"           # HaMeR hand parameters (optional)


# ---------------------------------------------------------------------------
# Backend-specific parameter groups
# ---------------------------------------------------------------------------

@dataclass
class Sam3dMhrParams:
    """Parameters specific to the ``sam3d_mhr`` backend."""

    model_path: str = "~/work/hf-assets/sam-3d-body-dinov3"
    sam_3d_body_dir: str = "~/work/sam/sam-3d-body"
    hamer_dir: str = "external/hamer"
    num_betas: int = 10
    batch_size: int = 256
    save_preview: bool = True


@dataclass
class GvhmrParams:
    """Parameters specific to the ``gvhmr`` backend."""

    conda_env: str = "~/work/envs/gvhmr"


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class HumanReconConfig:
    """Configuration for the human reconstruction stage."""

    # ── Inputs (filled by pipeline) ────────────────────────────────────
    frames_dir: str = ""
    human_masks_dir: str = ""
    depth_dir: str = ""
    output_dir: str = ""
    video_path: str = ""

    # ── Shared SMPL settings ───────────────────────────────────────────
    smpl_model_path: str = ""
    smpl_model_type: str = "smplx"
    gender: str = "neutral"
    device: str = "cuda"
    overwrite: bool = False

    # ── Backend selection ──────────────────────────────────────────────
    backend: str = "sam3d_mhr"

    # ── Backend-specific params ────────────────────────────────────────
    sam3d_mhr: Sam3dMhrParams = field(default_factory=Sam3dMhrParams)
    gvhmr: GvhmrParams = field(default_factory=GvhmrParams)


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

@dataclass
class HumanReconOutput:
    """Output of the human reconstruction stage."""

    smpl_params: SmplParams
    smpl_params_file: str  # Path to saved .npz file

    # Optional: per-frame reconstructed meshes directory
    meshes_dir: Optional[str] = None

    # HaMeR hand parameters file (MANO params, if HaMeR was run)
    hamer_hand_file: Optional[str] = None


# ---------------------------------------------------------------------------
# Protocol
# ---------------------------------------------------------------------------

@runtime_checkable
class HumanReconBackend(Protocol):
    """Protocol that all human_recon backends must satisfy."""

    def run(self, config: HumanReconConfig) -> HumanReconOutput: ...


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def run(config: HumanReconConfig, backend: Optional[str] = None) -> HumanReconOutput:
    """Run the human reconstruction stage.

    Parameters
    ----------
    config : Human reconstruction configuration.
    backend : Name of the backend implementation to use.
              Falls back to ``config.backend`` if not given.

    Returns
    -------
    HumanReconOutput with SMPL parameters and optional meshes.
    """
    backend = backend or config.backend
    impl = get_impl("human_recon", backend)
    return impl().run(config)
