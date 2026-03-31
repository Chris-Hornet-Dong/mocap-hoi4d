"""Visualisation helpers using pyrender (OPENGL coordinate system).

All input data should be in **OPENCV** convention; these functions handle
the conversion to OPENGL internally before rendering.
"""

from __future__ import annotations

import os
from typing import Optional, Sequence

import numpy as np
import trimesh

from .coord import ensure_coord_sys
from .types import CameraIntrinsics, CoordSys


def render_mesh_overlay(
    mesh: trimesh.Trimesh,
    background: np.ndarray,
    camera: CameraIntrinsics,
    mesh_coord_sys: CoordSys = CoordSys.OPENCV,
    mesh_color: tuple = (0.5, 0.7, 1.0, 0.8),
) -> np.ndarray:
    """Render a single mesh overlaid on a background image.

    Parameters
    ----------
    mesh : trimesh mesh to render.
    background : (H, W, 3) uint8 RGB image.
    camera : camera intrinsics.
    mesh_coord_sys : coordinate system of the mesh vertices.
    mesh_color : RGBA color for the mesh.

    Returns
    -------
    (H, W, 3) uint8 composited image.
    """
    import pyrender

    # Convert vertices to OPENGL if needed
    if mesh_coord_sys != CoordSys.OPENGL:
        verts_gl = ensure_coord_sys(
            mesh.vertices, mesh_coord_sys, CoordSys.OPENGL, kind="points"
        )
        mesh_gl = trimesh.Trimesh(
            vertices=verts_gl, faces=mesh.faces, process=False
        )
    else:
        mesh_gl = mesh

    # Create pyrender scene
    scene = pyrender.Scene(bg_color=[0, 0, 0, 0], ambient_light=[0.3, 0.3, 0.3])

    # Add mesh
    material = pyrender.MetallicRoughnessMaterial(
        baseColorFactor=mesh_color,
        metallicFactor=0.1,
        roughnessFactor=0.8,
    )
    py_mesh = pyrender.Mesh.from_trimesh(mesh_gl, material=material)
    scene.add(py_mesh)

    # Add camera (identity extrinsic – camera at origin looking down -Z in OPENGL)
    py_cam = pyrender.IntrinsicsCamera(
        fx=camera.fx, fy=camera.fy,
        cx=camera.cx, cy=camera.cy,
        znear=0.01, zfar=100.0,
    )
    scene.add(py_cam, pose=np.eye(4))

    # Add light
    light = pyrender.DirectionalLight(color=[1.0, 1.0, 1.0], intensity=3.0)
    scene.add(light, pose=np.eye(4))

    # Render
    renderer = pyrender.OffscreenRenderer(camera.width, camera.height)
    color, depth = renderer.render(scene)
    renderer.delete()

    # Composite
    mask = depth > 0
    result = background.copy()
    alpha = mesh_color[3] if len(mesh_color) == 4 else 0.8
    result[mask] = (
        alpha * color[mask].astype(float)
        + (1 - alpha) * result[mask].astype(float)
    ).astype(np.uint8)

    return result


def render_human_object_overlay(
    human_mesh: trimesh.Trimesh,
    object_mesh: trimesh.Trimesh,
    background: np.ndarray,
    camera: CameraIntrinsics,
    meshes_coord_sys: CoordSys = CoordSys.OPENCV,
    human_color: tuple = (0.5, 0.7, 1.0, 0.7),
    object_color: tuple = (1.0, 0.6, 0.3, 0.8),
) -> np.ndarray:
    """Render human + object meshes overlaid on a background image.

    Parameters
    ----------
    human_mesh : SMPL mesh.
    object_mesh : object mesh (already posed).
    background : (H, W, 3) uint8 RGB image.
    camera : camera intrinsics.
    meshes_coord_sys : coordinate system of both meshes.
    human_color : RGBA for human.
    object_color : RGBA for object.

    Returns
    -------
    (H, W, 3) uint8 composited image.
    """
    import pyrender

    def _to_gl(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
        if meshes_coord_sys == CoordSys.OPENGL:
            return mesh
        verts = ensure_coord_sys(
            mesh.vertices, meshes_coord_sys, CoordSys.OPENGL, kind="points"
        )
        return trimesh.Trimesh(vertices=verts, faces=mesh.faces, process=False)

    scene = pyrender.Scene(bg_color=[0, 0, 0, 0], ambient_light=[0.3, 0.3, 0.3])

    # Human
    h_mat = pyrender.MetallicRoughnessMaterial(
        baseColorFactor=human_color, metallicFactor=0.1, roughnessFactor=0.8,
    )
    scene.add(pyrender.Mesh.from_trimesh(_to_gl(human_mesh), material=h_mat))

    # Object
    o_mat = pyrender.MetallicRoughnessMaterial(
        baseColorFactor=object_color, metallicFactor=0.2, roughnessFactor=0.6,
    )
    scene.add(pyrender.Mesh.from_trimesh(_to_gl(object_mesh), material=o_mat))

    # Camera
    py_cam = pyrender.IntrinsicsCamera(
        fx=camera.fx, fy=camera.fy,
        cx=camera.cx, cy=camera.cy,
        znear=0.01, zfar=100.0,
    )
    scene.add(py_cam, pose=np.eye(4))

    # Light
    light = pyrender.DirectionalLight(color=[1.0, 1.0, 1.0], intensity=3.0)
    scene.add(light, pose=np.eye(4))

    renderer = pyrender.OffscreenRenderer(camera.width, camera.height)
    color, depth = renderer.render(scene)
    renderer.delete()

    # Composite
    mask = depth > 0
    result = background.copy()
    result[mask] = (
        0.8 * color[mask].astype(float)
        + 0.2 * result[mask].astype(float)
    ).astype(np.uint8)

    return result


def save_video_from_frames(
    frame_paths: Sequence[str],
    output_path: str,
    fps: float = 30.0,
) -> None:
    """Write a list of image files to an MP4 video using imageio."""
    import imageio.v3 as iio
    from PIL import Image

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    frames = []
    for p in frame_paths:
        img = np.array(Image.open(p))
        frames.append(img)

    iio.imwrite(output_path, np.stack(frames), fps=fps, codec="libx264")
