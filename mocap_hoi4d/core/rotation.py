"""Rotation representation conversions.

Supports axis-angle, rotation matrix, and quaternion representations.
All functions operate on numpy arrays and work in a batched manner.
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# Axis-angle ↔ Rotation matrix
# ---------------------------------------------------------------------------

def axis_angle_to_matrix(aa: np.ndarray) -> np.ndarray:
    """Convert axis-angle to rotation matrix (Rodrigues).

    Parameters
    ----------
    aa : (..., 3) axis-angle vectors.

    Returns
    -------
    R : (..., 3, 3) rotation matrices.
    """
    shape = aa.shape[:-1]
    aa_flat = aa.reshape(-1, 3)
    n = aa_flat.shape[0]

    angles = np.linalg.norm(aa_flat, axis=1, keepdims=True)  # (n, 1)
    # Avoid division by zero
    safe_angles = np.where(angles > 1e-8, angles, np.ones_like(angles))
    axes = aa_flat / safe_angles  # (n, 3)

    cos_a = np.cos(angles).reshape(n, 1, 1)  # (n, 1, 1)
    sin_a = np.sin(angles).reshape(n, 1, 1)

    # Skew-symmetric matrices
    K = np.zeros((n, 3, 3), dtype=aa.dtype)
    K[:, 0, 1] = -axes[:, 2]
    K[:, 0, 2] = axes[:, 1]
    K[:, 1, 0] = axes[:, 2]
    K[:, 1, 2] = -axes[:, 0]
    K[:, 2, 0] = -axes[:, 1]
    K[:, 2, 1] = axes[:, 0]

    I = np.eye(3, dtype=aa.dtype)[None]  # (1, 3, 3)
    R = I + sin_a * K + (1 - cos_a) * (K @ K)

    # For near-zero angles, return identity
    mask = (angles.reshape(n) < 1e-8)
    if mask.any():
        R[mask] = np.eye(3, dtype=aa.dtype)

    return R.reshape(*shape, 3, 3)


def matrix_to_axis_angle(R: np.ndarray) -> np.ndarray:
    """Convert rotation matrix to axis-angle.

    Parameters
    ----------
    R : (..., 3, 3) rotation matrices.

    Returns
    -------
    aa : (..., 3) axis-angle vectors.
    """
    shape = R.shape[:-2]
    R_flat = R.reshape(-1, 3, 3)
    n = R_flat.shape[0]

    # Angle from trace: cos(θ) = (trace(R) - 1) / 2
    trace = np.trace(R_flat, axis1=1, axis2=2)  # (n,)
    cos_angle = np.clip((trace - 1.0) / 2.0, -1.0, 1.0)
    angles = np.arccos(cos_angle)  # (n,)

    # Axis from skew-symmetric part
    axes = np.stack([
        R_flat[:, 2, 1] - R_flat[:, 1, 2],
        R_flat[:, 0, 2] - R_flat[:, 2, 0],
        R_flat[:, 1, 0] - R_flat[:, 0, 1],
    ], axis=1)  # (n, 3)

    norms = np.linalg.norm(axes, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-8, norms, np.ones_like(norms))
    axes = axes / safe_norms

    aa = axes * angles[:, None]

    # For near-zero angles, return zeros
    mask = (angles < 1e-8)
    if mask.any():
        aa[mask] = 0.0

    return aa.reshape(*shape, 3)


# ---------------------------------------------------------------------------
# Quaternion ↔ Rotation matrix  (scalar-first: [w, x, y, z])
# ---------------------------------------------------------------------------

def quaternion_to_matrix(q: np.ndarray) -> np.ndarray:
    """Convert quaternion (w, x, y, z) to rotation matrix.

    Parameters
    ----------
    q : (..., 4) quaternions (scalar-first).

    Returns
    -------
    R : (..., 3, 3) rotation matrices.
    """
    shape = q.shape[:-1]
    q_flat = q.reshape(-1, 4).astype(np.float64)
    # Normalise
    q_flat = q_flat / np.linalg.norm(q_flat, axis=1, keepdims=True)

    w, x, y, z = q_flat[:, 0], q_flat[:, 1], q_flat[:, 2], q_flat[:, 3]

    R = np.zeros((q_flat.shape[0], 3, 3), dtype=np.float64)
    R[:, 0, 0] = 1 - 2 * (y * y + z * z)
    R[:, 0, 1] = 2 * (x * y - w * z)
    R[:, 0, 2] = 2 * (x * z + w * y)
    R[:, 1, 0] = 2 * (x * y + w * z)
    R[:, 1, 1] = 1 - 2 * (x * x + z * z)
    R[:, 1, 2] = 2 * (y * z - w * x)
    R[:, 2, 0] = 2 * (x * z - w * y)
    R[:, 2, 1] = 2 * (y * z + w * x)
    R[:, 2, 2] = 1 - 2 * (x * x + y * y)

    return R.reshape(*shape, 3, 3)


def matrix_to_quaternion(R: np.ndarray) -> np.ndarray:
    """Convert rotation matrix to quaternion (w, x, y, z).

    Uses Shepperd's method for numerical stability.

    Parameters
    ----------
    R : (..., 3, 3) rotation matrices.

    Returns
    -------
    q : (..., 4) quaternions (scalar-first, unit).
    """
    shape = R.shape[:-2]
    R_flat = R.reshape(-1, 3, 3).astype(np.float64)
    n = R_flat.shape[0]

    q = np.zeros((n, 4), dtype=np.float64)

    trace = np.trace(R_flat, axis1=1, axis2=2)

    for i in range(n):
        t = trace[i]
        r = R_flat[i]
        if t > 0:
            s = 0.5 / np.sqrt(t + 1.0)
            q[i] = [0.25 / s, (r[2, 1] - r[1, 2]) * s,
                     (r[0, 2] - r[2, 0]) * s, (r[1, 0] - r[0, 1]) * s]
        elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
            s = 2.0 * np.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2])
            q[i] = [(r[2, 1] - r[1, 2]) / s, 0.25 * s,
                     (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s]
        elif r[1, 1] > r[2, 2]:
            s = 2.0 * np.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2])
            q[i] = [(r[0, 2] - r[2, 0]) / s, (r[0, 1] + r[1, 0]) / s,
                     0.25 * s, (r[1, 2] + r[2, 1]) / s]
        else:
            s = 2.0 * np.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1])
            q[i] = [(r[1, 0] - r[0, 1]) / s, (r[0, 2] + r[2, 0]) / s,
                     (r[1, 2] + r[2, 1]) / s, 0.25 * s]

    # Normalise and ensure w > 0
    norms = np.linalg.norm(q, axis=1, keepdims=True)
    q = q / norms
    q[q[:, 0] < 0] *= -1

    return q.reshape(*shape, 4)


# ---------------------------------------------------------------------------
# Axis-angle ↔ Quaternion
# ---------------------------------------------------------------------------

def axis_angle_to_quaternion(aa: np.ndarray) -> np.ndarray:
    """Convert axis-angle to quaternion (w, x, y, z)."""
    R = axis_angle_to_matrix(aa)
    return matrix_to_quaternion(R)


def quaternion_to_axis_angle(q: np.ndarray) -> np.ndarray:
    """Convert quaternion (w, x, y, z) to axis-angle."""
    R = quaternion_to_matrix(q)
    return matrix_to_axis_angle(R)
