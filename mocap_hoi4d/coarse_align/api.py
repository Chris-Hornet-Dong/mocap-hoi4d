"""Coarse alignment stage public API.

Responsibilities
----------------
1. Align SMPL translation to monocular depth maps
2. Apply temporal smoothing to global orientation and body pose
3. Track 6-DoF object pose per frame (e.g. FoundationPose)
4. Optionally optimize all SMPL params jointly

This stage takes the raw SMPL params (from human_recon) and the canonical
object mesh (from object_recon) and produces **aligned** SMPL params plus
**tracked object poses**.

Protocol: any backend must implement ``run(config) -> CoarseAlignOutput``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Protocol, runtime_checkable

from ..core.types import CoordSys, SmplParams, ObjectPoseSequence
from ..core.registry import get_impl


# ---------------------------------------------------------------------------
# Standard output file names (backend-agnostic)
# ---------------------------------------------------------------------------
# Every backend MUST copy / symlink its key results to these paths under
# ``config.output_dir`` so that downstream stages can locate them without
# knowing which backend was used.

SMPL_ALIGNED_FILE  = "smpl_params_aligned.npz"   # Aligned SMPL parameters
OBJECT_POSES_DIR   = "object_poses"               # Dir with per-frame 4x4 .txt


# ---------------------------------------------------------------------------
# Backend-specific parameter groups
# ---------------------------------------------------------------------------

@dataclass
class DepthAlignParams:
    """Parameters specific to the ``depth_align`` backend.

    The defaults match the original ``align_smpl_to_depths.py`` script:
    translation-only alignment with temporal init/smoothing.
    Set ``optimize_all_params=True`` and tune the extra weights
    carefully before enabling full-param optimisation.
    """

    # Human alignment options
    align_iters: int = 500
    align_lr: float = 0.01
    smooth_transl_init: bool = True
    smooth_transl_weight: float = 0.1
    reproj_weight: float = 2.0
    reproj_sigma: float = 3.0
    optimize_all_params: bool = False
    pose_lr_factor: float = 0.5
    pose_reg_weight: float = 0.05
    joint2d_weight: float = 0.02

    # Smoothing
    smooth_global_orient: bool = True
    global_orient_smooth_alpha: float = 0.8
    smooth_pose: bool = True
    pose_smooth_alpha: float = 0.8

    # Preview
    preview_renderer: str = "sam3d"

    # Object tracking (FoundationPose)
    object_id: int = 0
    est_refine_iter: int = 10
    track_refine_iter: int = 10
    smooth_object_poses: bool = True
    auto_scale_search: bool = False
    foundationpose_python: str = ""


@dataclass
class Track4WorldParams:
    """Parameters specific to the ``track4world`` coarse alignment backend.

    Uses Track4World 4D reconstruction (via subprocess in ``track4world``
    conda env) + ICP/Chamfer object alignment.  Human alignment reuses
    the depth-based approach from the ``depth_align`` backend.
    """

    conda_env: str = "track4world"
    track4world_dir: str = "~/work/Track4World"
    ckpt_path: str = ""
    mode: str = "3d_efep"
    image_size: int = 640
    max_frames: int = 1000

    # Object alignment
    n_obj_sample: int = 5000
    icp_threshold: float = 0.05
    chamfer_max_iter: int = 500

    # Human alignment (reuses align_smpl.py from depth_align)
    align_iters: int = 200
    align_lr: float = 0.005


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class CoarseAlignConfig:
    """Configuration for the coarse alignment stage."""

    # ── Inputs (filled by pipeline) ────────────────────────────────────
    smpl_params_file: str = ""
    smpl_model_path: str = ""
    smpl_model_type: str = "smplx"
    gender: str = "neutral"

    depth_dir: str = ""
    human_mask_dir: str = ""
    frames_dir: str = ""

    canonical_mesh_path: str = ""          # From object_recon
    object_masks_dir: str = ""             # From preprocessing
    video_path: str = ""
    output_dir: str = ""
    device: str = "cuda"
    overwrite: bool = False

    # ── Backend selection ──────────────────────────────────────────────
    backend: str = "depth_align"

    # ── Backend-specific params ────────────────────────────────────────
    depth_align: DepthAlignParams = field(default_factory=DepthAlignParams)
    track4world: Track4WorldParams = field(default_factory=Track4WorldParams)


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

@dataclass
class CoarseAlignOutput:
    """Output of the coarse alignment stage."""

    # Human
    smpl_params: SmplParams
    smpl_params_file: str  # Path to saved aligned .npz

    # Object
    object_poses: Optional[ObjectPoseSequence] = None
    object_pose_dir: Optional[str] = None   # Directory with per-frame pose .txt files
    canonical_mesh_path: Optional[str] = None


# ---------------------------------------------------------------------------
# Protocol
# ---------------------------------------------------------------------------

@runtime_checkable
class CoarseAlignBackend(Protocol):
    """Protocol that all coarse_align backends must satisfy."""

    def run(self, config: CoarseAlignConfig) -> CoarseAlignOutput: ...


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def run(config: CoarseAlignConfig, backend: Optional[str] = None) -> CoarseAlignOutput:
    """Run the coarse alignment stage.

    Parameters
    ----------
    config : Coarse alignment configuration.
    backend : Name of the backend to use.
              Falls back to ``config.backend`` if not given.

    Returns
    -------
    CoarseAlignOutput with aligned SMPL parameters and tracked object poses.
    """
    backend = backend or config.backend
    impl = get_impl("coarse_align", backend)
    return impl().run(config)
