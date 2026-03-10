from __future__ import annotations

import torch
import torch.nn.functional as F


class LossWeights:
    def __init__(
        self,
        w_icp: float,
        w_icp_visible_to_obs: float,
        w_rgb: float,
        w_sil: float,
        w_smooth_trans: float,
        w_smooth_rot: float,
    ) -> None:
        self.w_icp = float(w_icp)
        self.w_icp_visible_to_obs = float(w_icp_visible_to_obs)
        self.w_rgb = float(w_rgb)
        self.w_sil = float(w_sil)
        self.w_smooth_trans = float(w_smooth_trans)
        self.w_smooth_rot = float(w_smooth_rot)


def icp_point_to_surface_loss(
    observed_points: torch.Tensor,
    transformed_mesh_samples: torch.Tensor,
    max_points: int = 2500,
) -> torch.Tensor:
    if observed_points.numel() == 0 or transformed_mesh_samples.numel() == 0:
        return torch.zeros((), device=transformed_mesh_samples.device if transformed_mesh_samples.numel() else observed_points.device)

    if observed_points.shape[0] > max_points:
        perm = torch.randperm(observed_points.shape[0], device=observed_points.device)[:max_points]
        observed_points = observed_points[perm]

    dists = torch.cdist(observed_points[None, ...], transformed_mesh_samples[None, ...], p=2).squeeze(0)
    min_d = dists.min(dim=1).values
    return (min_d * min_d).mean()


def render_photo_and_silhouette_loss(
    rendered_rgb: torch.Tensor,
    rendered_alpha: torch.Tensor,
    gt_rgb: torch.Tensor,
    gt_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    gt_mask = gt_mask.float().clamp(0.0, 1.0)
    photo = (torch.abs(rendered_rgb - gt_rgb) * gt_mask[..., None]).mean()
    alpha = rendered_alpha.clamp(1e-4, 1.0 - 1e-4)
    sil = F.binary_cross_entropy(alpha, gt_mask)
    return photo, sil


def temporal_smoothness_loss(
    trans: torch.Tensor,
    quat_wxyz: torch.Tensor,
    prev_trans: torch.Tensor,
    prev_quat_wxyz: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    t_loss = ((trans - prev_trans) ** 2).mean()
    q_dot = torch.sum(quat_wxyz * prev_quat_wxyz)
    r_loss = 1.0 - q_dot * q_dot
    return t_loss, r_loss
