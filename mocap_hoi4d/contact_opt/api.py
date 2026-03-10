"""Contact optimization stage public API.

Responsibilities
----------------
1. Joint optimization of SMPL human params and object poses
2. Contact-aware constraints (attract + anti-penetration)
3. Hand pose refinement using HaMeR priors
4. Temporal smoothness enforcement

Protocol: any backend must implement ``run(config) -> ContactOptOutput``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Protocol, runtime_checkable

from ..core.types import CoordSys, SmplParams, ObjectPoseSequence, ContactAnnotation
from ..core.registry import get_impl


# ---------------------------------------------------------------------------
# Backend-specific parameter groups
# ---------------------------------------------------------------------------

@dataclass
class DefaultContactOptParams:
    """Parameters specific to the ``default`` contact optimization backend."""

    num_iters: int = 300
    hand_refine_iters: int = 200
    optimize_hand_pose: bool = True
    freeze_global_and_lower: bool = False
    max_obj_vertices: int = 5000

    # Loss weights
    w_contact: float = 50.0
    w_penetration: float = 10.0
    w_depth_human: float = 1.0
    w_depth_object: float = 1.0
    w_temporal_smpl: float = 0.5
    w_temporal_obj: float = 0.5

    # Preview
    render_preview: bool = True


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class ContactOptConfig:
    """Configuration for the contact optimization stage."""

    # ── Inputs (filled by pipeline) ────────────────────────────────────
    smpl_params_file: str = ""
    smpl_model_path: str = ""
    smpl_model_type: str = "smplx"
    gender: str = "neutral"

    object_pose_dir: str = ""
    object_mesh_file: str = ""

    # Contact annotation
    human_contact_mesh: str = ""
    object_contact_mesh: str = ""

    # Scene context (from preprocessing)
    depth_dir: str = ""
    human_mask_dir: str = ""
    object_mask_dir: str = ""
    frames_dir: str = ""

    # HaMeR hand parameters (from human_recon HaMeR)
    hamer_hand_file: str = ""

    output_dir: str = ""
    device: str = "cuda"
    overwrite: bool = False

    # ── Backend selection ──────────────────────────────────────────────
    backend: str = "default"

    # ── Backend-specific params ────────────────────────────────────────
    default: DefaultContactOptParams = field(default_factory=DefaultContactOptParams)


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

@dataclass
class ContactOptOutput:
    """Output of the contact optimization stage."""

    smpl_params: SmplParams
    smpl_params_file: str  # Path to optimized .npz
    object_pose_dir: str   # Directory with optimized per-frame poses


# ---------------------------------------------------------------------------
# Protocol
# ---------------------------------------------------------------------------

@runtime_checkable
class ContactOptBackend(Protocol):
    """Protocol that all contact_opt backends must satisfy."""

    def run(self, config: ContactOptConfig) -> ContactOptOutput: ...


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def run(config: ContactOptConfig, backend: Optional[str] = None) -> ContactOptOutput:
    """Run the contact optimization stage.

    Parameters
    ----------
    config : Contact optimization configuration.
    backend : Name of the backend to use.
              Falls back to ``config.backend`` if not given.

    Returns
    -------
    ContactOptOutput with optimized SMPL params and object poses.
    """
    backend = backend or config.backend
    impl = get_impl("contact_opt", backend)
    return impl().run(config)
