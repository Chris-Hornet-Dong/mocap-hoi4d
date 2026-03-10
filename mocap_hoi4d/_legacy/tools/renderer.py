# Copyright (c) Meta Platforms, Inc. and affiliates.

import os

if "PYOPENGL_PLATFORM" not in os.environ:
    os.environ["PYOPENGL_PLATFORM"] = "egl"
from typing import List, Optional

import cv2
import numpy as np
import pyrender
import torch
import trimesh


def get_light_poses(n_lights=5, elevation=np.pi / 3, dist=12):
    # get lights in a circle around origin at elevation
    thetas = elevation * np.ones(n_lights)
    phis = 2 * np.pi * np.arange(n_lights) / n_lights
    poses = []
    trans = make_translation(torch.tensor([0, 0, dist]))
    for phi, theta in zip(phis, thetas):
        rot = make_rotation(rx=-theta, ry=phi, order="xyz")
        poses.append((rot @ trans).numpy())
    return poses


def make_translation(t):
    return make_4x4_pose(torch.eye(3), t)


def make_rotation(rx=0, ry=0, rz=0, order="xyz"):
    Rx = rotx(rx)
    Ry = roty(ry)
    Rz = rotz(rz)
    if order == "xyz":
        R = Rz @ Ry @ Rx
    elif order == "xzy":
        R = Ry @ Rz @ Rx
    elif order == "yxz":
        R = Rz @ Rx @ Ry
    elif order == "yzx":
        R = Rx @ Rz @ Ry
    elif order == "zyx":
        R = Rx @ Ry @ Rz
    elif order == "zxy":
        R = Ry @ Rx @ Rz
    return make_4x4_pose(R, torch.zeros(3))


def make_4x4_pose(R, t):
    """
    :param R (*, 3, 3)
    :param t (*, 3)
    return (*, 4, 4)
    """
    dims = R.shape[:-2]
    pose_3x4 = torch.cat([R, t.view(*dims, 3, 1)], dim=-1)
    bottom = (
        torch.tensor([0, 0, 0, 1], device=R.device)
        .reshape(*(1,) * len(dims), 1, 4)
        .expand(*dims, 1, 4)
    )
    return torch.cat([pose_3x4, bottom], dim=-2)


def rotx(theta):
    return torch.tensor(
        [
            [1, 0, 0],
            [0, np.cos(theta), -np.sin(theta)],
            [0, np.sin(theta), np.cos(theta)],
        ],
        dtype=torch.float32,
    )


def roty(theta):
    return torch.tensor(
        [
            [np.cos(theta), 0, np.sin(theta)],
            [0, 1, 0],
            [-np.sin(theta), 0, np.cos(theta)],
        ],
        dtype=torch.float32,
    )


def rotz(theta):
    return torch.tensor(
        [
            [np.cos(theta), -np.sin(theta), 0],
            [np.sin(theta), np.cos(theta), 0],
            [0, 0, 1],
        ],
        dtype=torch.float32,
    )


def _rotation_from_light_z(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64).reshape(3)
    zn = np.linalg.norm(z)
    if zn < 1e-9:
        z = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        zn = 1.0
    z = z / zn

    x = np.array([-z[1], z[0], 0.0], dtype=np.float64)
    if np.linalg.norm(x) < 1e-9:
        x = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    x = x / max(np.linalg.norm(x), 1e-9)

    y = np.cross(z, x)
    y = y / max(np.linalg.norm(y), 1e-9)

    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = np.c_[x, y, z]
    return matrix


def create_raymond_lights() -> List[pyrender.Node]:
    """
    Return raymond light nodes for the scene.
    """
    thetas = np.pi * np.array([1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0])
    phis = np.pi * np.array([0.0, 2.0 / 3.0, 4.0 / 3.0])

    nodes = []

    for phi, theta in zip(phis, thetas):
        xp = np.sin(theta) * np.cos(phi)
        yp = np.sin(theta) * np.sin(phi)
        zp = np.cos(theta)
        matrix = _rotation_from_light_z(np.array([xp, yp, zp], dtype=np.float64))
        nodes.append(
            pyrender.Node(
                light=pyrender.DirectionalLight(color=np.ones(3), intensity=1.0),
                matrix=matrix,
            )
        )

    return nodes


def create_view_aligned_lights(camera_pose: np.ndarray) -> List[pyrender.Node]:
    cam_rot = np.asarray(camera_pose, dtype=np.float64)[:3, :3]
    forward = -cam_rot[:, 2]
    right = cam_rot[:, 0]
    up = cam_rot[:, 1]

    dirs = [
        forward,
        -forward,
        forward + 0.40 * right + 0.25 * up,
        forward - 0.40 * right + 0.25 * up,
    ]
    intensities = [4.2, 2.8, 3.2, 3.2]

    nodes: List[pyrender.Node] = []
    for d, intensity in zip(dirs, intensities):
        matrix = _rotation_from_light_z(d)
        nodes.append(
            pyrender.Node(
                light=pyrender.DirectionalLight(color=np.ones(3), intensity=float(intensity)),
                matrix=matrix,
            )
        )
    return nodes


def _build_look_at_camera_pose(
    eye: np.ndarray,
    target: np.ndarray,
    up: np.ndarray,
) -> np.ndarray:
    eye = np.asarray(eye, dtype=np.float64).reshape(3)
    target = np.asarray(target, dtype=np.float64).reshape(3)
    up = np.asarray(up, dtype=np.float64).reshape(3)

    forward = target - eye
    fn = np.linalg.norm(forward)
    if fn < 1e-9:
        forward = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        fn = 1.0
    forward = forward / fn

    z_axis = -forward
    x_axis = np.cross(up, z_axis)
    xn = np.linalg.norm(x_axis)
    if xn < 1e-9:
        alt_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        x_axis = np.cross(alt_up, z_axis)
        xn = np.linalg.norm(x_axis)
    if xn < 1e-9:
        x_axis = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        xn = 1.0
    x_axis = x_axis / xn

    y_axis = np.cross(z_axis, x_axis)
    yn = np.linalg.norm(y_axis)
    if yn < 1e-9:
        y_axis = up / max(np.linalg.norm(up), 1e-9)
    else:
        y_axis = y_axis / yn

    pose = np.eye(4, dtype=np.float64)
    pose[:3, 0] = x_axis
    pose[:3, 1] = y_axis
    pose[:3, 2] = z_axis
    pose[:3, 3] = eye
    return pose


def _estimate_view_camera_pose(
    mesh_vertices_world: np.ndarray,
    camera_translation: np.ndarray,
    h: int,
    w: int,
    focal_length: float,
    side_view: bool,
    top_view: bool,
    rot_angle: float,
    fill_ratio: float = 0.85,
) -> np.ndarray:
    valid = np.all(np.isfinite(mesh_vertices_world), axis=1)
    if np.any(valid):
        vv = mesh_vertices_world[valid]
        target_local = np.median(vv, axis=0)
        radius = float(np.max(np.linalg.norm(vv - target_local[None, :], axis=1)))
    else:
        target_local = np.zeros(3, dtype=np.float64)
        radius = 1.0
    radius = max(radius, 1e-3)

    camera_translation = np.asarray(camera_translation, dtype=np.float64)
    target = target_local + camera_translation

    angle = np.radians(float(rot_angle))
    if side_view:
        front_eye = camera_translation
        front_dist_xz = float(np.linalg.norm((front_eye - target)[[0, 2]]))
        dist_xz = max(front_dist_xz, 1e-6)

        eye = np.array(
            [
                target[0] + np.sin(angle) * dist_xz,
                front_eye[1],
                target[2] + np.cos(angle) * dist_xz,
            ],
            dtype=np.float64,
        )
        yaw_target = np.array([target[0], eye[1], target[2]], dtype=np.float64)
        return _build_look_at_camera_pose(
            eye=eye,
            target=yaw_target,
            up=np.array([0.0, 1.0, 0.0], dtype=np.float64),
        )

    if not top_view:
        raise ValueError("Either side_view or top_view must be True")

    front_eye = camera_translation
    front_dist_yz = float(np.linalg.norm((front_eye - target)[[1, 2]]))
    dist_yz = max(front_dist_yz, 1e-6)

    eye = np.array(
        [
            front_eye[0],
            target[1] + np.sin(angle) * dist_yz,
            target[2] + np.cos(angle) * dist_yz,
        ],
        dtype=np.float64,
    )
    pitch_target = np.array([eye[0], target[1], target[2]], dtype=np.float64)
    return _build_look_at_camera_pose(
        eye=eye,
        target=pitch_target,
        up=np.array([0.0, 0.0, 1.0], dtype=np.float64),
    )


class Renderer:

    def __init__(self, focal_length, faces=None):
        """
        Wrapper around the pyrender renderer to render meshes.
        Args:
            cfg (CfgNode): Model config file.
            faces (np.array): Array of shape (F, 3) containing the mesh faces.
        """

        self.focal_length = focal_length
        self.faces = faces

    def __call__(
        self,
        vertices: np.array,
        cam_t: np.array,
        image: np.ndarray,
        full_frame: bool = False,
        imgname: Optional[str] = None,
        side_view=False,
        top_view=False,
        rot_angle=90,
        mesh_base_color=(1.0, 1.0, 0.9),
        scene_bg_color=(0, 0, 0),
        tri_color_lights=False,
        return_rgba=False,
        camera_center=None,
        view_camera_pose: Optional[np.ndarray] = None,
    ) -> np.array:
        """
        Render meshes on input image
        Args:
            vertices (np.array): Array of shape (V, 3) containing the mesh vertices.
            cam_t (np.array): Array of shape (3,) with the camera translation.
            image (np.array): Array of (H, W, 3) containing the cropped image (unnormalized values).
            full_frame (bool): If True, then render on the full image.
            imgname (Optional[str]): Contains the original image filenamee. Used only if full_frame == True.
        """

        if full_frame:
            image = cv2.imread(imgname).astype(np.float32)
        image = image / 255.0
        h, w = image.shape[:2]

        renderer = pyrender.OffscreenRenderer(
            viewport_height=h,
            viewport_width=w,
        )

        camera_translation = cam_t.copy()
        camera_translation[0] *= -1.0

        material = pyrender.MetallicRoughnessMaterial(
            metallicFactor=0.0,
            alphaMode="OPAQUE",
            baseColorFactor=(
                mesh_base_color[2],
                mesh_base_color[1],
                mesh_base_color[0],
                1.0,
            ),  # Swap RGB to BGR for pyrender
        )
        mesh = trimesh.Trimesh(vertices.copy(), self.faces.copy())

        rot = trimesh.transformations.rotation_matrix(np.radians(180), [1, 0, 0])
        mesh.apply_transform(rot)

        mesh_vertices_world = np.asarray(mesh.vertices, dtype=np.float64)
        mesh = pyrender.Mesh.from_trimesh(mesh, material=material)

        ambient = (0.40, 0.40, 0.40) if (side_view or top_view) else (0.3, 0.3, 0.3)
        scene = pyrender.Scene(
            bg_color=[*scene_bg_color, 0.0], ambient_light=ambient
        )
        scene.add(mesh, "mesh")

        camera_pose = np.eye(4, dtype=np.float64)
        if side_view or top_view:
            if view_camera_pose is not None:
                camera_pose = np.asarray(view_camera_pose, dtype=np.float64)
            else:
                camera_pose = _estimate_view_camera_pose(
                    mesh_vertices_world=mesh_vertices_world,
                    camera_translation=camera_translation,
                    h=h,
                    w=w,
                    focal_length=float(self.focal_length),
                    side_view=bool(side_view),
                    top_view=bool(top_view),
                    rot_angle=float(rot_angle),
                )
        else:
            camera_pose[:3, 3] = camera_translation

        if camera_center is None:
            camera_center = [image.shape[1] / 2.0, image.shape[0] / 2.0]
        camera = pyrender.IntrinsicsCamera(
            fx=self.focal_length,
            fy=self.focal_length,
            cx=camera_center[0],
            cy=camera_center[1],
            zfar=1e12,
        )
        scene.add(camera, pose=camera_pose)

        light_nodes = (
            create_view_aligned_lights(camera_pose)
            if (side_view or top_view)
            else create_raymond_lights()
        )
        if tri_color_lights:
            colors = [
                np.array([1, 0.2, 0.3]),
                np.array([0.2, 1, 0.2]),
                np.array([0.2, 0.2, 1]),
            ]
            for ln, color in zip(light_nodes, colors):
                ln.light.color = color
                ln.light.intensity = max(float(getattr(ln.light, "intensity", 1.0)), 2.0)

        for node in light_nodes:
            scene.add_node(node)

        color, _rend_depth = renderer.render(scene, flags=pyrender.RenderFlags.RGBA)

        color = color.astype(np.float32) / 255.0
        renderer.delete()

        if return_rgba:
            return color

        valid_mask = (color[:, :, -1])[:, :, np.newaxis]
        output_img = color[:, :, :3] * valid_mask + (1 - valid_mask) * image

        output_img = output_img.astype(np.float32)
        return output_img

    def estimate_view_camera_pose(
        self,
        vertices: np.ndarray,
        cam_t: np.ndarray,
        image_shape: tuple[int, int] | tuple[int, int, int],
        side_view: bool = False,
        top_view: bool = False,
        rot_angle: float = 90.0,
    ) -> np.ndarray:
        if not side_view and not top_view:
            raise ValueError("Either side_view or top_view must be True")

        mesh = trimesh.Trimesh(vertices.copy(), self.faces.copy())
        rot = trimesh.transformations.rotation_matrix(np.radians(180), [1, 0, 0])
        mesh.apply_transform(rot)
        mesh_vertices_world = np.asarray(mesh.vertices, dtype=np.float64)

        camera_translation = np.asarray(cam_t, dtype=np.float64).copy()
        camera_translation[0] *= -1.0

        h, w = int(image_shape[0]), int(image_shape[1])
        return _estimate_view_camera_pose(
            mesh_vertices_world=mesh_vertices_world,
            camera_translation=camera_translation,
            h=h,
            w=w,
            focal_length=float(self.focal_length),
            side_view=bool(side_view),
            top_view=bool(top_view),
            rot_angle=float(rot_angle),
        )

    def vertices_to_trimesh(
        self,
        vertices,
        camera_translation,
        mesh_base_color=(1.0, 1.0, 0.9),
        rot_axis=[1, 0, 0],
        rot_angle=0,
    ):
        # material = pyrender.MetallicRoughnessMaterial(
        #     metallicFactor=0.0,
        #     alphaMode='OPAQUE',
        #     baseColorFactor=(*mesh_base_color, 1.0))
        vertex_colors = np.array([(*mesh_base_color, 1.0)] * vertices.shape[0])
        mesh = trimesh.Trimesh(
            vertices.copy() + camera_translation,
            self.faces.copy(),
            vertex_colors=vertex_colors,
        )

        # mesh = trimesh.Trimesh(vertices.copy(), self.faces.copy())

        rot = trimesh.transformations.rotation_matrix(np.radians(rot_angle), rot_axis)
        mesh.apply_transform(rot)

        rot = trimesh.transformations.rotation_matrix(np.radians(180), [1, 0, 0])
        mesh.apply_transform(rot)
        return mesh

    def render_rgba(
        self,
        vertices: np.array,
        cam_t=None,
        rot=None,
        rot_axis=[1, 0, 0],
        rot_angle=0,
        camera_z=3,
        # camera_translation: np.array,
        mesh_base_color=(1.0, 1.0, 0.9),
        scene_bg_color=(0, 0, 0),
        render_res=[256, 256],
    ):

        renderer = pyrender.OffscreenRenderer(
            viewport_width=render_res[0], viewport_height=render_res[1], point_size=1.0
        )
        # material = pyrender.MetallicRoughnessMaterial(
        #     metallicFactor=0.0,
        #     alphaMode='OPAQUE',
        #     baseColorFactor=(*mesh_base_color, 1.0))

        if cam_t is not None:
            camera_translation = cam_t.copy()
            # camera_translation[0] *= -1.
        else:
            camera_translation = np.array(
                [0, 0, camera_z * self.focal_length / render_res[1]]
            )

        mesh = self.vertices_to_trimesh(
            vertices, camera_translation, mesh_base_color, rot_axis, rot_angle
        )
        mesh = pyrender.Mesh.from_trimesh(mesh)
        # mesh = pyrender.Mesh.from_trimesh(mesh, material=material)

        scene = pyrender.Scene(
            bg_color=[*scene_bg_color, 0.0], ambient_light=(0.3, 0.3, 0.3)
        )
        scene.add(mesh, "mesh")

        camera_pose = np.eye(4)
        # camera_pose[:3, 3] = camera_translation
        camera_center = [render_res[0] / 2.0, render_res[1] / 2.0]
        camera = pyrender.IntrinsicsCamera(
            fx=self.focal_length,
            fy=self.focal_length,
            cx=camera_center[0],
            cy=camera_center[1],
            zfar=1e12,
        )

        # Create camera node and add it to pyRender scene
        camera_node = pyrender.Node(camera=camera, matrix=camera_pose)
        scene.add_node(camera_node)
        self.add_point_lighting(scene, camera_node)
        self.add_lighting(scene, camera_node)

        light_nodes = create_raymond_lights()
        for node in light_nodes:
            scene.add_node(node)

        color, rend_depth = renderer.render(scene, flags=pyrender.RenderFlags.RGBA)
        color = color.astype(np.float32) / 255.0
        renderer.delete()

        return color

    def render_rgba_multiple(
        self,
        vertices: List[np.array],
        cam_t: List[np.array],
        rot_axis=[1, 0, 0],
        rot_angle=0,
        mesh_base_color=(1.0, 1.0, 0.9),
        scene_bg_color=(0, 0, 0),
        render_res=[256, 256],
        focal_length=None,
    ):

        renderer = pyrender.OffscreenRenderer(
            viewport_width=render_res[0], viewport_height=render_res[1], point_size=1.0
        )
        MESH_COLORS = [
            [0.000, 0.447, 0.741],
            [0.850, 0.325, 0.098],
            [0.929, 0.694, 0.125],
            [0.494, 0.184, 0.556],
            [0.466, 0.674, 0.188],
            [0.301, 0.745, 0.933],
        ]
        mesh_list = [
            pyrender.Mesh.from_trimesh(
                self.vertices_to_trimesh(
                    vvv,
                    ttt.copy(),
                    MESH_COLORS[n % len(MESH_COLORS)],
                    rot_axis,
                    rot_angle,
                )
            )
            for n, (vvv, ttt) in enumerate(zip(vertices, cam_t))
        ]

        scene = pyrender.Scene(
            bg_color=[*scene_bg_color, 0.0], ambient_light=(0.3, 0.3, 0.3)
        )
        for i, mesh in enumerate(mesh_list):
            scene.add(mesh, f"mesh_{i}")

        camera_pose = np.eye(4)
        # camera_pose[:3, 3] = camera_translation
        camera_center = [render_res[0] / 2.0, render_res[1] / 2.0]
        focal_length = focal_length if focal_length is not None else self.focal_length
        camera = pyrender.IntrinsicsCamera(
            fx=focal_length,
            fy=focal_length,
            cx=camera_center[0],
            cy=camera_center[1],
            zfar=1e12,
        )

        # Create camera node and add it to pyRender scene
        camera_node = pyrender.Node(camera=camera, matrix=camera_pose)
        scene.add_node(camera_node)
        self.add_point_lighting(scene, camera_node)
        self.add_lighting(scene, camera_node)

        light_nodes = create_raymond_lights()
        for node in light_nodes:
            scene.add_node(node)

        color, rend_depth = renderer.render(scene, flags=pyrender.RenderFlags.RGBA)
        color = color.astype(np.float32) / 255.0
        renderer.delete()

        return color

    def add_lighting(self, scene, cam_node, color=np.ones(3), intensity=1.0):
        # from phalp.visualize.py_renderer import get_light_poses
        light_poses = get_light_poses()
        light_poses.append(np.eye(4))
        cam_pose = scene.get_pose(cam_node)
        for i, pose in enumerate(light_poses):
            matrix = cam_pose @ pose
            node = pyrender.Node(
                name=f"light-{i:02d}",
                light=pyrender.DirectionalLight(color=color, intensity=intensity),
                matrix=matrix,
            )
            if scene.has_node(node):
                continue
            scene.add_node(node)

    def add_point_lighting(self, scene, cam_node, color=np.ones(3), intensity=1.0):
        # from phalp.visualize.py_renderer import get_light_poses
        light_poses = get_light_poses(dist=0.5)
        light_poses.append(np.eye(4))
        cam_pose = scene.get_pose(cam_node)
        for i, pose in enumerate(light_poses):
            matrix = cam_pose @ pose
            # node = pyrender.Node(
            #     name=f"light-{i:02d}",
            #     light=pyrender.DirectionalLight(color=color, intensity=intensity),
            #     matrix=matrix,
            # )
            node = pyrender.Node(
                name=f"plight-{i:02d}",
                light=pyrender.PointLight(color=color, intensity=intensity),
                matrix=matrix,
            )
            if scene.has_node(node):
                continue
            scene.add_node(node)
