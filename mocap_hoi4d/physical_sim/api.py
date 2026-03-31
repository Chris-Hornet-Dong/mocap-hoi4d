"""Physical simulation stage public API.

Responsibilities
----------------
1. Convert optimized motion to IsaacGym format (prepare)
2. Train PPO policy to track reference motion (train)
3. Test/export physically-plausible motion (test/export)

Protocol: any backend must implement ``run(config) -> PhysicalSimOutput``.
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

EXPORTED_SMPL_FILE = "exported_smplx.npz"   # Physically-plausible SMPL params
EXPORTED_OBJECT_POSES_DIR = "object_poses"  # Per-frame 4x4 object poses from sim


# ---------------------------------------------------------------------------
# Backend-specific parameter groups
# ---------------------------------------------------------------------------

@dataclass
class IsaacGymParams:
    """Parameters specific to the ``isaacgym`` backend."""

    conda_env: str = "~/work/envs/isaacgym"

    # Run mode: "prepare", "preview", "train", "test", "export", or "all"
    mode: str = "all"
    checkpoint: Optional[str] = None

    # Training
    num_envs: int = 512
    episode_length: int = 150
    dynamic_object: bool = True

    # Object reference forces
    obj_ref_kp: float = 0.0
    obj_ref_kd: float = 0.0
    obj_ref_kp_orient: float = 0.0
    obj_ref_kd_orient: float = 0.0
    obj_ref_decay_start: int = 0
    obj_ref_decay_end: int = 0

    # Contact reward
    contact_reward_weight: float = 0.2
    contact_warmup_steps: int = 3

    # Physics settings
    max_depenetration_velocity: float = 5.0
    num_position_iterations: int = 8
    init_settle_steps: int = 30
    settle_attract_steps: int = 0
    settle_attract_radius: float = 0.08
    settle_adhesion_kp: float = 0.0

    # Action scale
    action_scale_factor: float = 0.5
    vel_reward_weight: float = 0.10
    hand_orient_weight_scale: float = 0.3
    hand_pos_related_weight_scale: float = 0.5

    # Object termination
    obj_reward_term_threshold: float = 0.1
    obj_reward_term_steps: int = 5

    # Prepare step options
    manually_fix_around_x_degrees: Optional[float] = None
    l_leg_freeze_until_frame: int = 0
    r_leg_freeze_until_frame: int = 0

    # Training schedule
    max_epochs: int = 1000000
    save_interval: int = 500

    # Video
    video_interval: int = 500
    video_layout: str = "front"


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class PhysicalSimConfig:
    """Configuration for the physical simulation stage."""

    # ── Inputs (filled by pipeline) ────────────────────────────────────
    smpl_params_file: str = ""
    smpl_model_path: str = ""
    object_mesh: str = ""
    object_poses_dir: str = ""
    output_dir: str = ""
    device: int = 0
    overwrite: bool = False

    # ── Backend selection ──────────────────────────────────────────────
    backend: str = "isaacgym"

    # ── Backend-specific params ────────────────────────────────────────
    isaacgym: IsaacGymParams = field(default_factory=IsaacGymParams)


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

@dataclass
class PhysicalSimOutput:
    """Output of the physical simulation stage."""

    smpl_params: SmplParams
    smpl_params_file: str      # Exported physically-plausible .npz
    object_pose_dir: Optional[str] = None  # Exported per-frame object poses dir
    video_path: Optional[str] = None  # Test rollout video
    checkpoint_dir: Optional[str] = None


# ---------------------------------------------------------------------------
# Protocol
# ---------------------------------------------------------------------------

@runtime_checkable
class PhysicalSimBackend(Protocol):
    """Protocol that all physical_sim backends must satisfy."""

    def run(self, config: PhysicalSimConfig) -> PhysicalSimOutput: ...


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def run(config: PhysicalSimConfig, backend: Optional[str] = None) -> PhysicalSimOutput:
    """Run the physical simulation stage.

    Parameters
    ----------
    config : Physical simulation configuration.
    backend : Name of the backend to use.
              Falls back to ``config.backend`` if not given.

    Returns
    -------
    PhysicalSimOutput with physically-plausible motion.
    """
    backend = backend or config.backend
    impl = get_impl("physical_sim", backend)
    return impl().run(config)
