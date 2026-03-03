from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import trimesh
from tqdm import tqdm

from .diff_renderer import DifferentiableMeshRenderer
from .io_utils import FrameData, save_overlay, save_pose_json
from .losses import (
    LossWeights,
    icp_point_to_surface_loss,
    render_photo_and_silhouette_loss,
    temporal_smoothness_loss,
)
from .math_utils import normalize_quaternion_wxyz, pose_matrix_from_rt_np, quat_wxyz_to_rotmat_torch, rotmat_to_quat_wxyz_np


@dataclass
class AlignObjectConfig:
    output_dir: Path
    device: str = "cuda"
    seed: int = 42

    stage1_num_frames: int = 12
    stage1_iters: int = 180
    stage1_lr: float = 1e-2

    stage2_iters: int = 80
    stage2_lr: float = 8e-3

    mesh_surface_samples: int = 3500
    icp_max_obs_points: int = 2500

    w_icp: float = 1.0
    w_rgb: float = 0.25
    w_sil: float = 0.8
    w_smooth_trans: float = 4.0
    w_smooth_rot: float = 2.0


class AlignObjectOptimizer:
    def __init__(
        self,
        cfg: AlignObjectConfig,
        mesh: trimesh.Trimesh,
        frames: list[FrameData],
    ) -> None:
        self.cfg = cfg
        self.mesh = mesh
        self.frames = frames

        random.seed(cfg.seed)
        np.random.seed(cfg.seed)
        torch.manual_seed(cfg.seed)

        self.device = torch.device(cfg.device if (cfg.device == "cpu" or torch.cuda.is_available()) else "cpu")

        self.verts_obj = torch.as_tensor(np.asarray(mesh.vertices, dtype=np.float32), dtype=torch.float32, device=self.device)
        self.faces = torch.as_tensor(np.asarray(mesh.faces, dtype=np.int64), dtype=torch.int64, device=self.device)

        if mesh.visual is not None and hasattr(mesh.visual, "vertex_colors") and mesh.visual.vertex_colors is not None:
            vc = np.asarray(mesh.visual.vertex_colors[:, :3], dtype=np.float32) / 255.0
        else:
            vc = np.tile(np.array([[0.72, 0.76, 0.82]], dtype=np.float32), (self.verts_obj.shape[0], 1))
        self.vertex_color = torch.as_tensor(vc, dtype=torch.float32, device=self.device)

        sampled, _ = trimesh.sample.sample_surface(mesh, int(cfg.mesh_surface_samples))
        self.mesh_samples_obj = torch.as_tensor(sampled.astype(np.float32), dtype=torch.float32, device=self.device)

        h, w = frames[0].rgb.shape[:2]
        self.renderer = DifferentiableMeshRenderer(image_h=h, image_w=w, device=self.device)

        self.loss_w = LossWeights(
            w_icp=cfg.w_icp,
            w_rgb=cfg.w_rgb,
            w_sil=cfg.w_sil,
            w_smooth_trans=cfg.w_smooth_trans,
            w_smooth_rot=cfg.w_smooth_rot,
        )

        self.out_pose_mesh = cfg.output_dir / "posed_mesh"
        self.out_overlay = cfg.output_dir / "overlay"
        self.out_pose_mesh.mkdir(parents=True, exist_ok=True)
        self.out_overlay.mkdir(parents=True, exist_ok=True)

    def _init_translation_from_points(self, points_cam: np.ndarray) -> np.ndarray:
        if points_cam.shape[0] == 0:
            return np.array([0.0, 0.0, 0.8], dtype=np.float32)
        return np.median(points_cam, axis=0).astype(np.float32)

    def _guess_initial_scale(self) -> float:
        all_obs = np.concatenate([f.points_cam for f in self.frames if f.points_cam.shape[0] > 0], axis=0)
        if all_obs.shape[0] < 16:
            return 1.0
        obs_center = np.median(all_obs, axis=0)
        obs_radius = np.median(np.linalg.norm(all_obs - obs_center[None, :], axis=1))
        ms = self.mesh_samples_obj.detach().cpu().numpy()
        mesh_center = np.median(ms, axis=0)
        mesh_radius = np.median(np.linalg.norm(ms - mesh_center[None, :], axis=1))
        if mesh_radius < 1e-8:
            return 1.0
        return float(np.clip(obs_radius / mesh_radius, 0.02, 50.0))

    def _frame_tensors(self, frame: FrameData) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        rgb = torch.as_tensor(frame.rgb.astype(np.float32) / 255.0, dtype=torch.float32, device=self.device)
        mask = torch.as_tensor(frame.mask.astype(np.float32), dtype=torch.float32, device=self.device)
        pts = torch.as_tensor(frame.points_cam.astype(np.float32), dtype=torch.float32, device=self.device)
        K = torch.as_tensor(frame.K.astype(np.float32), dtype=torch.float32, device=self.device)
        return rgb, mask, pts, K

    def _transform_mesh_samples(self, scale: torch.Tensor, R: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        s = scale.reshape(1, 1)
        samples = self.mesh_samples_obj * s
        return samples @ R.transpose(0, 1) + t.reshape(1, 3)

    def _single_frame_loss(
        self,
        frame: FrameData,
        scale: torch.Tensor,
        quat_wxyz: torch.Tensor,
        trans: torch.Tensor,
        prev_trans: torch.Tensor | None,
        prev_quat_wxyz: torch.Tensor | None,
    ) -> torch.Tensor:
        rgb_gt, mask_gt, pts_obs, K = self._frame_tensors(frame)
        R = quat_wxyz_to_rotmat_torch(quat_wxyz[None, :])[0]

        transformed_samples = self._transform_mesh_samples(scale=scale, R=R, t=trans)
        icp = icp_point_to_surface_loss(pts_obs, transformed_samples, max_points=self.cfg.icp_max_obs_points)

        verts_scaled = self.verts_obj * scale.reshape(1, 1)
        ro = self.renderer.render(
            verts_obj=verts_scaled,
            faces=self.faces,
            R=R,
            t=trans,
            K=K,
            vertex_color_rgb=self.vertex_color,
        )
        photo, sil = render_photo_and_silhouette_loss(ro.rgb, ro.alpha, rgb_gt, mask_gt)

        loss = self.loss_w.w_icp * icp + self.loss_w.w_rgb * photo + self.loss_w.w_sil * sil

        if prev_trans is not None and prev_quat_wxyz is not None:
            l_t, l_r = temporal_smoothness_loss(
                trans=trans,
                quat_wxyz=normalize_quaternion_wxyz(quat_wxyz),
                prev_trans=prev_trans,
                prev_quat_wxyz=normalize_quaternion_wxyz(prev_quat_wxyz),
            )
            loss = loss + self.loss_w.w_smooth_trans * l_t + self.loss_w.w_smooth_rot * l_r

        return loss

    def optimize(self) -> tuple[float, list[dict]]:
        scale = self._optimize_global_scale()
        poses = self._optimize_sequential_poses(scale)

        save_pose_json(self.cfg.output_dir / "poses_wxyz.json", scale=scale, poses=poses)
        return scale, poses

    def _optimize_global_scale(self) -> float:
        n = len(self.frames)
        k = min(int(self.cfg.stage1_num_frames), n)
        indices = sorted(random.sample(range(n), k))

        init_scale = self._guess_initial_scale()
        log_scale = torch.nn.Parameter(torch.tensor(np.log(init_scale), dtype=torch.float32, device=self.device))

        quats = []
        trans = []
        for idx in indices:
            q = torch.nn.Parameter(torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=self.device))
            t0 = self._init_translation_from_points(self.frames[idx].points_cam)
            t = torch.nn.Parameter(torch.as_tensor(t0, dtype=torch.float32, device=self.device))
            quats.append(q)
            trans.append(t)

        params: list[torch.nn.Parameter] = [log_scale] + quats + trans
        optim = torch.optim.Adam(params, lr=float(self.cfg.stage1_lr))

        pbar = tqdm(range(int(self.cfg.stage1_iters)), desc="[Stage1] scale", leave=False)
        for _ in pbar:
            optim.zero_grad(set_to_none=True)
            s = torch.exp(log_scale).clamp(1e-4, 1e4)
            loss = torch.zeros((), dtype=torch.float32, device=self.device)
            for i, frame_idx in enumerate(indices):
                qn = normalize_quaternion_wxyz(quats[i])
                loss = loss + self._single_frame_loss(
                    frame=self.frames[frame_idx],
                    scale=s,
                    quat_wxyz=qn,
                    trans=trans[i],
                    prev_trans=None,
                    prev_quat_wxyz=None,
                )
            loss = loss / max(1, len(indices))
            loss.backward()
            optim.step()

        return float(torch.exp(log_scale).detach().cpu().item())

    def _optimize_sequential_poses(self, scale: float) -> list[dict]:
        scale_t = torch.tensor(scale, dtype=torch.float32, device=self.device)
        results: list[dict] = []

        prev_t = None
        prev_q = None

        for i, frame in enumerate(tqdm(self.frames, desc="[Stage2] poses", leave=False)):
            if i == 0 or prev_t is None or prev_q is None:
                q = torch.nn.Parameter(torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=self.device))
                t_init = self._init_translation_from_points(frame.points_cam)
                t = torch.nn.Parameter(torch.as_tensor(t_init, dtype=torch.float32, device=self.device))
                smooth_prev_t = None
                smooth_prev_q = None
            else:
                q = torch.nn.Parameter(prev_q.detach().clone())
                t = torch.nn.Parameter(prev_t.detach().clone())
                smooth_prev_t = prev_t.detach().clone()
                smooth_prev_q = prev_q.detach().clone()

            optim = torch.optim.Adam([q, t], lr=float(self.cfg.stage2_lr))
            for _ in range(int(self.cfg.stage2_iters)):
                optim.zero_grad(set_to_none=True)
                qn = normalize_quaternion_wxyz(q)
                loss = self._single_frame_loss(
                    frame=frame,
                    scale=scale_t,
                    quat_wxyz=qn,
                    trans=t,
                    prev_trans=smooth_prev_t,
                    prev_quat_wxyz=smooth_prev_q,
                )
                loss.backward()
                optim.step()

            qn = normalize_quaternion_wxyz(q).detach()
            t_det = t.detach()
            R_det = quat_wxyz_to_rotmat_torch(qn[None, :])[0].detach()

            self._export_frame_debug(frame, scale, R_det, t_det)

            rot_np = R_det.cpu().numpy()
            t_np = t_det.cpu().numpy()
            quat_np = rotmat_to_quat_wxyz_np(rot_np)
            pose44 = pose_matrix_from_rt_np(rot_np, t_np)

            results.append(
                {
                    "frame_id": frame.frame_id,
                    "translation": [float(x) for x in t_np.tolist()],
                    "quaternion_wxyz": [float(x) for x in quat_np.tolist()],
                    "pose_4x4": [[float(v) for v in row] for row in pose44.tolist()],
                }
            )

            prev_q = qn
            prev_t = t_det

        return results

    def _export_frame_debug(self, frame: FrameData, scale: float, R: torch.Tensor, t: torch.Tensor) -> None:
        with torch.no_grad():
            verts_scaled = self.verts_obj * float(scale)
            K = torch.as_tensor(frame.K.astype(np.float32), dtype=torch.float32, device=self.device)
            ro = self.renderer.render(
                verts_obj=verts_scaled,
                faces=self.faces,
                R=R,
                t=t,
                K=K,
                vertex_color_rgb=self.vertex_color,
            )

            rgb = ro.rgb.detach().cpu().numpy()
            alpha = ro.alpha.detach().cpu().numpy()
            save_overlay(self.out_overlay / f"{frame.frame_id}.png", frame.rgb, rgb, alpha)

            rot = R.detach().cpu().numpy()
            trans = t.detach().cpu().numpy()
            pose = np.eye(4, dtype=np.float64)
            pose[:3, :3] = rot
            pose[:3, 3] = trans

            mesh_out = self.mesh.copy()
            mesh_out.vertices = (np.asarray(mesh_out.vertices, dtype=np.float64) * float(scale)).astype(np.float64)
            mesh_out.apply_transform(pose)
            mesh_out.export(str(self.out_pose_mesh / f"{frame.frame_id}.ply"), file_type="ply")
