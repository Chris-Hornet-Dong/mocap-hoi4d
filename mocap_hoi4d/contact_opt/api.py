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
# Standard output file names (backend-agnostic)
# ---------------------------------------------------------------------------
# Every backend MUST copy / symlink its key results to these paths under
# ``config.output_dir`` so that downstream stages can locate them without
# knowing which backend was used.

SMPL_OPTIMIZED_FILE = "smpl_params_optimized.npz"   # Contact-optimized SMPL params
OBJECT_POSES_DIR    = "object_poses"                  # Dir with optimized per-frame 4x4 .txt


# ---------------------------------------------------------------------------
# Backend-specific parameter groups
# ---------------------------------------------------------------------------

@dataclass
class DefaultContactOptParams:
    """Parameters specific to the ``default`` contact optimization backend.

    All tuneable hyper-parameters of the contact optimiser are exposed here
    so that they can be set from the YAML config under ``contact_opt.default:``.
    """

    # ── SMPL model options ─────────────────────────────────────────────
    model_ext: str = "npz"
    num_betas: int = 10
    use_pca: bool = False
    flat_hand_mean: bool = True

    # ── Iteration counts ───────────────────────────────────────────────
    num_iters: int = 300
    hand_refine_iters: int = 200

    # ── Optimiser toggles ──────────────────────────────────────────────
    optimize_hand_pose: bool = True
    freeze_global_and_lower: bool = False

    # ── Learning rates ─────────────────────────────────────────────────
    lr_smpl_transl: float = 3e-3
    lr_smpl_orient: float = 1e-3
    lr_smpl_pose: float = 5e-4
    lr_hand_pose: float = 1e-2
    lr_obj_transl: float = 3e-3
    lr_obj_rot: float = 1e-3

    # ── Main-stage loss weights ────────────────────────────────────────
    w_depth_human: float = 1.0
    w_depth_object: float = 1.0
    w_contact: float = 50.0
    w_penetration: float = 10.0
    w_hand_penetration: float = 20.0
    w_smpl_pose_reg: float = 0.01
    w_smpl_head_reg: float = 0.0
    w_smpl_global_reg: float = 1.0
    w_smpl_transl_reg: float = 1.0
    w_hand_pose_reg: float = 0.001
    w_hand_pca_prior: float = 3.0
    hand_pca_comps: int = 12
    w_obj_pose_reg: float = 0.01
    w_obj_pose_reg_frame0: float = 5.0
    w_temporal_smpl: float = 3.0
    w_temporal_smpl_orient: float = 3.0
    w_temporal_smpl_pose: float = 3.0
    w_temporal_head: float = 10.0
    w_temporal_hand: float = 1.0
    w_temporal_obj: float = 1.5
    w_temporal_obj_rot: float = 1.5

    # ── MANO damping ───────────────────────────────────────────────────
    mano_nonframe0_scale: float = 0.3
    mano_jitter_threshold: float = 3.0
    mano_jitter_scale: float = 0.05

    # ── Hand pose frame-0 prior ────────────────────────────────────────
    w_hand_frame0_prior: float = 1.0

    # ── Lock contact from frame-0 ─────────────────────────────────────
    lock_contact_from_frame0: bool = False
    lock_contact_threshold: float = 0.02
    w_lock_contact: float = 100.0

    # ── Contact temporal consistency ───────────────────────────────────
    w_temporal_contact: float = 5.0

    # ── Geometry / sampling ────────────────────────────────────────────
    contact_threshold: float = 0.005
    penetration_samples: int = 5000
    max_depth_points: int = 3000
    max_obj_vertices: int = 5000

    # ── SDF-based penetration ──────────────────────────────────────────
    sdf_resolution: int = 128
    sdf_padding: float = 0.1

    # ── Hand refinement stage ──────────────────────────────────────────
    lr_hand_refine: float = 1e-2
    lr_wrist_refine: float = 5e-3
    w_refine_contact: float = 50.0
    w_refine_coverage: float = 30.0
    w_refine_penetration: float = 30.0
    w_refine_pca: float = 0.3
    w_refine_wrist_reg: float = 1.0
    w_refine_non_contact_repulsion: float = 40.0
    refine_non_contact_threshold: float = 0.025
    refine_contact_threshold: float = 0.005
    refine_pca_comps: int = 45

    # ── Hand keypoint loss (2D reprojection) ───────────────────────────
    w_hand_keypoints: float = 5.0
    w_refine_hand_keypoints: float = 10.0

    # ── MANO hand pose / wrist priors from HaMeR ──────────────────────
    w_mano_hand_prior: float = 3.0
    w_refine_mano_hand_prior: float = 8.0
    mano_init_hand_pose: bool = True
    w_mano_wrist_prior: float = 1.5
    w_refine_mano_wrist_prior: float = 5.0

    # ── Preview / debug ────────────────────────────────────────────────
    render_preview: bool = True
    preview_fps: int = 30
    debug_first_frame: bool = False
    debug_num_frames: int = 1
    debug_iter_interval: int = 5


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
    human_obj_id: Optional[int] = None   # which obj_id to use in human mask dir (None = all)
    object_obj_id: Optional[int] = None  # which obj_id to use in object mask dir (None = all)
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
