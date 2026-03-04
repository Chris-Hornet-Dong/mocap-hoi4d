from __future__ import annotations

from dataclasses import dataclass

import torch
from pytorch3d.ops import interpolate_face_attributes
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
            blur_radius=1e-4,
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
        R = R.to(self.device, dtype=torch.float32)
        t = t.to(self.device, dtype=torch.float32)
        K = K.to(self.device, dtype=torch.float32)

        if R.ndim == 2:
            R = R[None, ...]
        if t.ndim == 1:
            t = t[None, ...]
        if K.ndim == 2:
            K = K[None, ...]

        # 输入按 OpenGL convention：+X 右, +Y 上, 相机朝 -Z（前方点 z<0）
        # PyTorch3D view convention：+X 左, +Y 上, 前方点 z>0。
        # 从 OpenGL 到 PyTorch3D 需翻转 X 和 Z。
        flip_xz = torch.diag(torch.tensor([-1.0, 1.0, -1.0], dtype=torch.float32, device=self.device))[None, ...]
        R_p3d = torch.matmul(flip_xz, R)
        t_p3d = torch.matmul(flip_xz, t[..., None]).squeeze(-1)

        fx = K[:, 0, 0]
        fy = K[:, 1, 1]
        cx = K[:, 0, 2]
        cy = K[:, 1, 2]
        bsz = R.shape[0]

        return PerspectiveCameras(
            focal_length=torch.stack([fx, fy], dim=-1),
            principal_point=torch.stack([cx, cy], dim=-1),
            R=R_p3d,
            T=t_p3d,
            in_ndc=False,
            image_size=torch.tensor([[self.image_h, self.image_w]], dtype=torch.float32, device=self.device).repeat(bsz, 1),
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
        single = R.ndim == 2
        cameras = self._make_cameras(R=R, t=t, K=K)

        if single:
            verts = verts_obj.to(self.device, dtype=torch.float32)[None, ...]
            faces_b = faces.to(self.device, dtype=torch.int64)[None, ...]
            vcolor = vertex_color_rgb.to(self.device, dtype=torch.float32)[None, ...]
        else:
            bsz = R.shape[0]
            if verts_obj.ndim == 2:
                verts = verts_obj.to(self.device, dtype=torch.float32)[None, ...].expand(bsz, -1, -1)
            else:
                verts = verts_obj.to(self.device, dtype=torch.float32)
            if faces.ndim == 2:
                faces_b = faces.to(self.device, dtype=torch.int64)[None, ...].expand(bsz, -1, -1)
            else:
                faces_b = faces.to(self.device, dtype=torch.int64)
            if vertex_color_rgb.ndim == 2:
                vcolor = vertex_color_rgb.to(self.device, dtype=torch.float32)[None, ...].expand(bsz, -1, -1)
            else:
                vcolor = vertex_color_rgb.to(self.device, dtype=torch.float32)

        textures = TexturesVertex(verts_features=vcolor)
        mesh = Meshes(verts=verts, faces=faces_b, textures=textures)

        rgb_rgba = self.color_renderer(meshes_world=mesh, cameras=cameras)
        sil_rgba = self.sil_renderer(meshes_world=mesh, cameras=cameras)

        if single:
            rgb = rgb_rgba[0, ..., :3]
            alpha = sil_rgba[0, ..., 3].clamp(0.0, 1.0)
        else:
            rgb = rgb_rgba[..., :3]
            alpha = sil_rgba[..., 3].clamp(0.0, 1.0)

        return RenderOutput(rgb=rgb, alpha=alpha)

    def render_visible_surface_points(
        self,
        verts_obj: torch.Tensor,
        faces: torch.Tensor,
        R: torch.Tensor,
        t: torch.Tensor,
        K: torch.Tensor,
        max_points_per_frame: int = 5000,
    ) -> torch.Tensor | list[torch.Tensor]:
        single = R.ndim == 2
        cameras = self._make_cameras(R=R, t=t, K=K)

        if single:
            verts = verts_obj.to(self.device, dtype=torch.float32)[None, ...]
            faces_b = faces.to(self.device, dtype=torch.int64)[None, ...]
            R_b = R.to(self.device, dtype=torch.float32)[None, ...]
            t_b = t.to(self.device, dtype=torch.float32)[None, ...]
        else:
            bsz = R.shape[0]
            R_b = R.to(self.device, dtype=torch.float32)
            t_b = t.to(self.device, dtype=torch.float32)
            if verts_obj.ndim == 2:
                verts = verts_obj.to(self.device, dtype=torch.float32)[None, ...].expand(bsz, -1, -1)
            else:
                verts = verts_obj.to(self.device, dtype=torch.float32)
            if faces.ndim == 2:
                faces_b = faces.to(self.device, dtype=torch.int64)[None, ...].expand(bsz, -1, -1)
            else:
                faces_b = faces.to(self.device, dtype=torch.int64)

        mesh = Meshes(verts=verts, faces=faces_b)
        fragments = self.rasterizer_color(meshes_world=mesh, cameras=cameras)

        verts_cam = torch.matmul(verts, R_b.transpose(1, 2)) + t_b[:, None, :]
        verts_cam_packed = torch.cat([verts_cam[i] for i in range(verts_cam.shape[0])], dim=0)
        faces_packed = mesh.faces_packed()
        face_attrs = verts_cam_packed[faces_packed]

        pix_cam = interpolate_face_attributes(
            fragments.pix_to_face,
            fragments.bary_coords,
            face_attrs,
        )[..., 0, :]
        valid = fragments.pix_to_face[..., 0] >= 0

        out_list: list[torch.Tensor] = []
        for b in range(valid.shape[0]):
            pts = pix_cam[b][valid[b]]
            if max_points_per_frame > 0 and pts.shape[0] > max_points_per_frame:
                idx = torch.linspace(0, pts.shape[0] - 1, steps=int(max_points_per_frame), device=pts.device)
                idx = torch.round(idx).to(dtype=torch.long)
                pts = pts[idx]
            out_list.append(pts)

        if single:
            return out_list[0]
        return out_list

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
