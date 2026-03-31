"""Shared mesh utility functions.

Migrated from ``_legacy/tools/center_sam3d_ply.py`` and ``_legacy/tools/scale_mesh.py``.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import trimesh


def center_mesh(
    input_ply: str,
    output_ply: str,
    output_offset_npy: str = "",
) -> np.ndarray:
    """Center a mesh at its bounding-box midpoint and save.

    Parameters
    ----------
    input_ply : str
        Path to the input mesh file.
    output_ply : str
        Path to write the centered mesh.
    output_offset_npy : str, optional
        Path to save the removed center offset as ``.npy``.
        If empty, derived from *output_ply* stem.

    Returns
    -------
    center : np.ndarray
        Shape ``(3,)`` float32 – the removed center offset.
    """
    input_path = Path(input_ply).expanduser().resolve()
    output_path = Path(output_ply).expanduser().resolve()

    if not input_path.exists():
        raise FileNotFoundError(f"Input mesh not found: {input_path}")

    mesh = trimesh.load(str(input_path), force="mesh", process=False)
    if not isinstance(mesh, trimesh.Trimesh):
        raise TypeError(f"Expected Trimesh from {input_path}, got {type(mesh)}")

    verts = np.asarray(mesh.vertices, dtype=np.float64)
    if verts.size == 0:
        raise ValueError(f"Mesh has no vertices: {input_path}")

    center = (verts.min(axis=0) + verts.max(axis=0)) / 2.0
    verts_centered = verts - center[None, :]
    mesh.vertices = verts_centered.astype(np.float32)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(str(output_path), file_type="ply")

    # Save offset
    if not output_offset_npy:
        offset_path = output_path.with_name(f"{output_path.stem}_center_offset.npy")
    else:
        offset_path = Path(output_offset_npy).expanduser().resolve()
    offset_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(offset_path), center.astype(np.float32))

    return center.astype(np.float32)


def scale_mesh(
    input_path: str,
    output_path: str,
    scale: float | list[float] | np.ndarray,
    center_origin: bool = False,
) -> None:
    """Scale a mesh uniformly (or non-uniformly) and save.

    Parameters
    ----------
    input_path : str
        Path to the input mesh file.
    output_path : str
        Path to write the scaled mesh.
    scale : float or array-like of shape (3,)
        Uniform or per-axis scale factors.
    center_origin : bool
        If True, scale around the world origin.
        If False (default), scale around the bounding-box center.
    """
    in_path = Path(input_path).expanduser().resolve()
    out_path = Path(output_path).expanduser().resolve()

    if not in_path.exists():
        raise FileNotFoundError(f"Input mesh not found: {in_path}")

    mesh = trimesh.load(str(in_path), force="mesh", process=False)
    if not isinstance(mesh, trimesh.Trimesh):
        raise TypeError(f"Expected Trimesh from {in_path}, got {type(mesh)}")

    # Normalise scale to (3,) array
    if isinstance(scale, (int, float)):
        scale_arr = np.full(3, float(scale), dtype=np.float64)
    else:
        scale_arr = np.asarray(scale, dtype=np.float64)
        if scale_arr.shape == (1,):
            scale_arr = np.full(3, scale_arr[0], dtype=np.float64)
        elif scale_arr.shape != (3,):
            raise ValueError(f"scale must be scalar or shape (3,), got {scale_arr.shape}")

    verts = np.asarray(mesh.vertices, dtype=np.float64)
    if center_origin:
        verts = verts * scale_arr[None, :]
    else:
        center = (verts.min(axis=0) + verts.max(axis=0)) / 2.0
        verts = (verts - center[None, :]) * scale_arr[None, :] + center[None, :]

    mesh.vertices = verts.astype(np.float32)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    file_type = out_path.suffix.lstrip(".")
    mesh.export(str(out_path), file_type=file_type)
