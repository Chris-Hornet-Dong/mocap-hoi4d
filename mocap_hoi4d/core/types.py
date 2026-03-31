"""Core data types for the mocap-hoi4d pipeline.

Design rules
------------
* Every 3D data structure MUST carry a ``coord_sys`` field.
* Pipeline main channel uses **OPENCV** (X-right, Y-down, Z-forward).
* Rendering / IsaacGym uses **OPENGL** (X-right, Y-up, Z-backward).
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np


# ---------------------------------------------------------------------------
# Coordinate system enum
# ---------------------------------------------------------------------------

class CoordSys(enum.Enum):
    """Coordinate system convention.

    * OPENCV – X-right, Y-down, Z-forward  (pipeline default)
    * OPENGL – X-right, Y-up, Z-backward   (pyrender / IsaacGym)
    """

    OPENCV = "opencv"
    OPENGL = "opengl"


# ---------------------------------------------------------------------------
# Camera
# ---------------------------------------------------------------------------

@dataclass
class CameraIntrinsics:
    """Pinhole camera intrinsics for a single frame / fixed camera."""

    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int

    def to_matrix(self) -> np.ndarray:
        """Return 3×3 intrinsic matrix K."""
        return np.array(
            [[self.fx, 0.0, self.cx],
             [0.0, self.fy, self.cy],
             [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

    @classmethod
    def from_matrix(cls, K: np.ndarray, width: int, height: int) -> CameraIntrinsics:
        """Construct from a 3×3 intrinsic matrix."""
        return cls(
            fx=float(K[0, 0]),
            fy=float(K[1, 1]),
            cx=float(K[0, 2]),
            cy=float(K[1, 2]),
            width=width,
            height=height,
        )


# ---------------------------------------------------------------------------
# SMPL(-X) parameters
# ---------------------------------------------------------------------------

@dataclass
class SmplParams:
    """Temporal sequence of SMPL/SMPL-X body + hand parameters.

    All arrays have shape ``(T, ...)``, where T is the number of frames.

    Attributes
    ----------
    transl : (T, 3)
    global_orient : (T, 3) axis-angle
    body_pose : (T, J*3) axis-angle, J = 21 for SMPL-X body joints
    betas : (B,) shared across frames
    left_hand_pose : (T, 45) or None
    right_hand_pose : (T, 45) or None
    coord_sys : coordinate system of ``transl`` and ``global_orient``
    model_type : ``"smpl"`` or ``"smplx"``
    gender : ``"neutral"`` | ``"male"`` | ``"female"``
    """

    transl: np.ndarray                         # (T, 3)
    global_orient: np.ndarray                  # (T, 3)
    body_pose: np.ndarray                      # (T, J*3)
    betas: np.ndarray                          # (B,)
    left_hand_pose: Optional[np.ndarray] = None   # (T, 45) or None
    right_hand_pose: Optional[np.ndarray] = None  # (T, 45) or None
    coord_sys: CoordSys = CoordSys.OPENCV
    model_type: str = "smplx"
    gender: str = "neutral"

    @property
    def num_frames(self) -> int:
        return self.transl.shape[0]


# ---------------------------------------------------------------------------
# Object pose sequence
# ---------------------------------------------------------------------------

@dataclass
class ObjectPoseSequence:
    """Temporal sequence of rigid-body poses for a single object.

    Attributes
    ----------
    poses_4x4 : (T, 4, 4) – per-frame SE(3) transform of the canonical mesh.
    canonical_mesh_path : path to the canonical mesh file (.ply / .obj).
    coord_sys : coordinate system the poses are expressed in.
    """

    poses_4x4: np.ndarray            # (T, 4, 4)
    canonical_mesh_path: str
    coord_sys: CoordSys = CoordSys.OPENCV

    @property
    def num_frames(self) -> int:
        return self.poses_4x4.shape[0]


# ---------------------------------------------------------------------------
# Contact annotation
# ---------------------------------------------------------------------------

@dataclass
class ContactAnnotation:
    """Per-vertex contact region annotation.

    The mesh files are colored meshes where RED vertices indicate contactable
    regions.

    Attributes
    ----------
    human_contact_mesh_path : colored human mesh (subset of SMPL vertices)
    object_contact_mesh_path : colored object mesh
    """

    human_contact_mesh_path: str
    object_contact_mesh_path: str


# ---------------------------------------------------------------------------
# Video / image sequence data
# ---------------------------------------------------------------------------

@dataclass
class FrameSequence:
    """Ordered sequence of RGB frames extracted from a video.

    Attributes
    ----------
    frames_dir : directory containing frame images (``frame_%06d.png``)
    num_frames : total number of frames
    fps : frames per second of the source video
    width : frame width in pixels
    height : frame height in pixels
    """

    frames_dir: str
    num_frames: int
    fps: float
    width: int
    height: int


@dataclass
class DepthMaps:
    """Per-frame monocular depth maps.

    Attributes
    ----------
    depth_dir : directory containing ``.npy`` depth files.
    camera : camera intrinsics used to produce the depth maps.
    coord_sys : coordinate system for the depth values (always OPENCV for
        MoGe-style metric depth).
    """

    depth_dir: str
    camera: CameraIntrinsics
    coord_sys: CoordSys = CoordSys.OPENCV


@dataclass
class MaskSet:
    """Per-frame segmentation masks for a named entity (human / object).

    Attributes
    ----------
    masks_dir : directory containing binary mask images.
        Mask files follow the naming convention
        ``frame_{idx:05d}_obj_{obj_id:04d}.png``.
    entity_name : semantic label (e.g. ``"human"``, ``"chair"``).
    num_frames : number of mask frames.
    obj_id : which object instance to use when the mask directory contains
        multiple objects.  ``None`` means "use all / merge".
    """

    masks_dir: str
    entity_name: str
    num_frames: int
    obj_id: int | None = None
