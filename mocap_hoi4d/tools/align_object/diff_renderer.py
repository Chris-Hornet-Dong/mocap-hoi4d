from __future__ import annotations

from dataclasses import dataclass

import torch
from pytorch3d.renderer import (
    AmbientLights,
    BlendParams,
    MeshRasterizer,
    MeshRenderer,
    RasterizationSettings,
    SoftPhongShader,
    SoftSilhouetteShader,
    TexturesVertex,
)
from pytorch3d.structures import Meshes
from pytorch3d.utils import cameras_from_opencv_projection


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
    ) -> None:
        self.image_h = int(image_h)
        self.image_w = int(image_w)
        self.device = device

        rast_color = RasterizationSettings(
            image_size=(self.image_h, self.image_w),
            blur_radius=0.0,
            faces_per_pixel=1,
            perspective_correct=True,
        )
        rast_sil = RasterizationSettings(
            image_size=(self.image_h, self.image_w),
            blur_radius=1e-5,
            faces_per_pixel=30,
            perspective_correct=True,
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

    def _make_cameras(self, R: torch.Tensor, t: torch.Tensor, K: torch.Tensor) -> object:
        image_size = torch.tensor([[self.image_h, self.image_w]], dtype=torch.float32, device=self.device)
        return cameras_from_opencv_projection(
            R=R[None, ...],
            tvec=t[None, ...],
            camera_matrix=K[None, ...],
            image_size=image_size,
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
