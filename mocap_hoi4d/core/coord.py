"""Coordinate system conversion utilities.

Pipeline convention
-------------------
* **OPENCV** (X-right, Y-down, Z-forward) – pipeline main channel.
* **OPENGL** (X-right, Y-up, Z-backward) – pyrender / IsaacGym rendering.

Conversion matrix C = diag(1, -1, -1).
All modules MUST use these functions; ad-hoc flipping is prohibited.
"""

from __future__ import annotations

import numpy as np

from .types import CoordSys

# The diagonal conversion matrix: flips Y and Z axes.
_C = np.diag([1.0, -1.0, -1.0]).astype(np.float64)


# ---------------------------------------------------------------------------
# Point / direction conversion  (N, 3) arrays
# ---------------------------------------------------------------------------

def opencv_to_opengl(points: np.ndarray) -> np.ndarray:
    """Convert (N, 3) points from OPENCV to OPENGL convention."""
    return points @ _C.T  # equivalent to points * [1, -1, -1]


def opengl_to_opencv(points: np.ndarray) -> np.ndarray:
    """Convert (N, 3) points from OPENGL to OPENCV convention (C is its own inverse)."""
    return points @ _C.T


# ---------------------------------------------------------------------------
# SE(3) transform conversion  (4, 4) or (T, 4, 4)
# ---------------------------------------------------------------------------

def convert_pose_opencv_opengl(pose: np.ndarray) -> np.ndarray:
    """Convert a 4×4 (or T×4×4) rigid-body pose between OPENCV ↔ OPENGL.

    Works bidirectionally because C⁻¹ = C.

    ``pose_opengl = C @ pose_opencv @ C``
    """
    C4 = np.eye(4, dtype=np.float64)
    C4[:3, :3] = _C

    if pose.ndim == 2:
        return C4 @ pose @ C4
    elif pose.ndim == 3:
        # Batch: (T, 4, 4)
        return C4 @ pose @ C4
    else:
        raise ValueError(f"Expected pose with 2 or 3 dims, got {pose.ndim}")


# ---------------------------------------------------------------------------
# Axis-angle conversion  (3,) or (T, 3) or (T, J*3)
# ---------------------------------------------------------------------------

def convert_axis_angle_opencv_opengl(aa: np.ndarray) -> np.ndarray:
    """Flip Y and Z components of axis-angle vectors.

    Works for shapes (3,), (T, 3), or (T, J*3) (treated as groups of 3).
    """
    out = aa.copy()
    if out.ndim == 1:
        out[1] *= -1
        out[2] *= -1
    elif out.ndim == 2:
        # Could be (T, 3) or (T, J*3)
        out = out.reshape(out.shape[0], -1, 3).copy()
        out[..., 1] *= -1
        out[..., 2] *= -1
        out = out.reshape(aa.shape)
    else:
        raise ValueError(f"Expected 1 or 2 dims, got {aa.ndim}")
    return out


# ---------------------------------------------------------------------------
# High-level helper
# ---------------------------------------------------------------------------

def ensure_coord_sys(
    data: np.ndarray,
    current: CoordSys,
    target: CoordSys,
    kind: str = "points",
) -> np.ndarray:
    """Convert ``data`` from ``current`` to ``target`` coordinate system.

    Parameters
    ----------
    data : array to convert.
    current : current coordinate system.
    target : desired coordinate system.
    kind : ``"points"`` (N,3), ``"pose"`` (4,4 / T,4,4),
           ``"axis_angle"`` (3 / T,3 / T,J*3).

    Returns
    -------
    Converted array (new copy). If ``current == target``, returns a copy.
    """
    if current == target:
        return data.copy()

    if kind == "points":
        return opencv_to_opengl(data)  # C is its own inverse
    elif kind == "pose":
        return convert_pose_opencv_opengl(data)
    elif kind == "axis_angle":
        return convert_axis_angle_opencv_opengl(data)
    else:
        raise ValueError(f"Unknown kind: {kind!r}")
