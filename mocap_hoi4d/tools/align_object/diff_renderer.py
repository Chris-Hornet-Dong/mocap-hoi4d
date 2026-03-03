from __future__ import annotations

from dataclasses import dataclass

import torch
from pytorch3d.renderer import (
    AlphaCompositor,
    AmbientLights,
    BlendParams,
    MeshRasterizer,
    MeshRenderer,
    PerspectiveCameras,
    PointsRasterizationSettings,
    PointsRasterizer,
    PointsRenderer,
    RasterizationSettings,
    SoftPhongShader,
    SoftSilhouetteShader,
    TexturesVertex,
)
from pytorch3d.structures import Meshes, Pointclouds


@dataclass
class RenderOutput:
    rgb: torch.Tensor  # (H, W, 3)
    alpha: torch.Tensor  # (H, W)


class DifferentiableMeshRenderer:
    def __init__(
        self,
        image_h: int,
        image_w: int,
        device: torch.device,
        bg_color: tuple[float, float, float] = (0.0, 0.0, 0.0),
        point_radius_ndc: float = 0.005,
        points_per_pixel: int = 8,
    ) -> None:
        self.image_h = int(image_h)
        self.image_w = int(image_w)
        self.device = device

        rast_color = RasterizationSettings(
            image_size=(self.image_h, self.image_w),
            blur_radius=0.0,
            faces_per_pixel=1,
            perspective_correct=True,
            bin_size=64,
            max_faces_per_bin=500000,
        )
        rast_sil = RasterizationSettings(
            image_size=(self.image_h, self.image_w),
            blur_radius=1e-5,
            faces_per_pixel=30,
            perspective_correct=True,
            bin_size=64,
            max_faces_per_bin=500000,
        )

        self.rasterizer_color = MeshRasterizer(raster_settings=rast_color)
        self.rasterizer_sil = MeshRasterizer(raster_settings=rast_sil)

        self.color_renderer = MeshRenderer(
            rasterizer=self.rasterizer_color,
            shader=SoftPhongShader(
                blend_params=BlendParams(background_color=bg_color),
                lights=AmbientLights(device=device),
                device=device,
            ),
        )
        self.sil_renderer = MeshRenderer(
            rasterizer=self.rasterizer_sil,
            shader=SoftSilhouetteShader(blend_params=BlendParams(sigma=1e-4, gamma=1e-4)),
        )

        points_rast = PointsRasterizationSettings(
            image_size=(self.image_h, self.image_w),
            radius=float(point_radius_ndc),
            points_per_pixel=int(points_per_pixel),
            bin_size=64,
            max_points_per_bin=500000,
        )
        self.points_renderer = PointsRenderer(
            rasterizer=PointsRasterizer(raster_settings=points_rast),
            compositor=AlphaCompositor(background_color=bg_color),
        )

    def _make_cameras(self, R: torch.Tensor, t: torch.Tensor, K: torch.Tensor) -> object:
        K = K.to(self.device, dtype=torch.float32)

        # 输入按 OpenGL convention：+X 右, +Y 上, 相机朝 -Z（前方点 z<0）
        # PyTorch3D view convention：+X 左, +Y 上, 前方点 z>0。
        # 从 OpenGL 到 PyTorch3D 需翻转 X 和 Z。
        flip_xz = torch.diag(torch.tensor([-1.0, 1.0, -1.0], dtype=torch.float32, device=self.device))
        R_p3d = flip_xz @ R.to(self.device, dtype=torch.float32)
        t_p3d = flip_xz @ t.to(self.device, dtype=torch.float32)

        fx = K[0, 0]
        fy = K[1, 1]
        cx = K[0, 2]
        cy = K[1, 2]

        return PerspectiveCameras(
            focal_length=torch.stack([fx, fy], dim=0)[None, :],
            principal_point=torch.stack([cx, cy], dim=0)[None, :],
            R=R_p3d[None, ...],
            T=t_p3d[None, ...],
            in_ndc=False,
            image_size=torch.tensor([[self.image_h, self.image_w]], dtype=torch.float32, device=self.device),
            device=self.device,
        )

    def render(
        self,
        verts_obj: torch.Tensor,
        faces: torch.Tensor,
        R: torch.Tensor,
        t: torch.Tensor,
        K: torch.Tensor,
        vertex_color_rgb: torch.Tensor,
    ) -> RenderOutput:
        cameras = self._make_cameras(R=R, t=t, K=K)

        textures = TexturesVertex(verts_features=vertex_color_rgb[None, ...])
        mesh = Meshes(
            verts=[verts_obj],
            faces=[faces],
            textures=textures,
        )

        rgb_rgba = self.color_renderer(meshes_world=mesh, cameras=cameras)[0]
        sil_rgba = self.sil_renderer(meshes_world=mesh, cameras=cameras)[0]

        return RenderOutput(rgb=rgb_rgba[..., :3], alpha=sil_rgba[..., 3].clamp(0.0, 1.0))

    def render_points(
        self,
        points_cam: torch.Tensor,
        K: torch.Tensor,
        point_features_rgb: torch.Tensor | None = None,
    ) -> RenderOutput:
        if points_cam.ndim != 2 or points_cam.shape[1] != 3:
            raise ValueError(f"points_cam 需为 (N,3)，实际: {tuple(points_cam.shape)}")

        points_cam = points_cam.to(self.device, dtype=torch.float32)
        K = K.to(self.device, dtype=torch.float32)

        if point_features_rgb is None:
            point_features_rgb = torch.ones((points_cam.shape[0], 3), dtype=torch.float32, device=self.device)
        else:
            point_features_rgb = point_features_rgb.to(self.device, dtype=torch.float32)

        I = torch.eye(3, dtype=torch.float32, device=self.device)
        z = torch.zeros((3,), dtype=torch.float32, device=self.device)
        cameras = self._make_cameras(R=I, t=z, K=K)

        pcd = Pointclouds(points=[points_cam], features=[point_features_rgb])
        rgb = self.points_renderer(point_clouds=pcd, cameras=cameras)[0][..., :3].clamp(0.0, 1.0)
        alpha = (rgb.sum(dim=-1) > 1e-6).to(dtype=torch.float32)
        return RenderOutput(rgb=rgb, alpha=alpha)
