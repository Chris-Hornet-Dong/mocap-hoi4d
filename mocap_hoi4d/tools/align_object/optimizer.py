from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import trimesh
from tqdm import tqdm

from .diff_renderer import DifferentiableMeshRenderer
from .io_utils import FrameData, save_overlay, save_pose_json
from .losses import LossWeights, temporal_smoothness_loss
from .math_utils import normalize_quaternion_wxyz, pose_matrix_from_rt_np, quat_wxyz_to_rotmat_torch, rotmat_to_quat_wxyz_np
from .utils import draw_text_on_image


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

    run_stage2: bool = True
    debug: bool = False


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
        self.out_stage1_debug = cfg.output_dir / "stage1_debug"
        self.out_pose_mesh.mkdir(parents=True, exist_ok=True)
        self.out_overlay.mkdir(parents=True, exist_ok=True)
        if cfg.debug:
            self.out_stage1_debug.mkdir(parents=True, exist_ok=True)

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
        return_debug: bool = False,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor] | None]:
        rgb_gt, mask_gt, pts_obs, K = self._frame_tensors(frame)
        R = quat_wxyz_to_rotmat_torch(quat_wxyz[None, :])[0]

        transformed_samples = self._transform_mesh_samples(scale=scale, R=R, t=trans)

        if pts_obs.numel() == 0 or transformed_samples.numel() == 0:
            pts_obs_sel = pts_obs
            min_d2 = torch.zeros((0,), dtype=torch.float32, device=self.device)
            icp = torch.zeros((), dtype=torch.float32, device=self.device)
        else:
            max_obs = int(self.cfg.icp_max_obs_points)
            if pts_obs.shape[0] > max_obs:
                perm = torch.randperm(pts_obs.shape[0], device=pts_obs.device)[:max_obs]
                pts_obs_sel = pts_obs[perm]
            else:
                pts_obs_sel = pts_obs
            d = torch.cdist(pts_obs_sel[None, ...], transformed_samples[None, ...], p=2).squeeze(0)
            min_d2 = d.min(dim=1).values.square()
            icp = min_d2.mean()

        verts_scaled = self.verts_obj * scale.reshape(1, 1)
        ro = self.renderer.render(
            verts_obj=verts_scaled,
            faces=self.faces,
            R=R,
            t=trans,
            K=K,
            vertex_color_rgb=self.vertex_color,
        )

        mask_gt01 = mask_gt.float().clamp(0.0, 1.0)
        photo_map = torch.abs(ro.rgb - rgb_gt).mean(dim=-1) * mask_gt01
        photo = photo_map.mean()

        alpha = ro.alpha.clamp(1e-4, 1.0 - 1e-4)
        sil_map = -(mask_gt01 * torch.log(alpha) + (1.0 - mask_gt01) * torch.log(1.0 - alpha))
        sil = sil_map.mean()

        dr_loss_map = self.loss_w.w_rgb * photo_map + self.loss_w.w_sil * sil_map
        loss = self.loss_w.w_icp * icp + self.loss_w.w_rgb * photo + self.loss_w.w_sil * sil

        if prev_trans is not None and prev_quat_wxyz is not None:
            l_t, l_r = temporal_smoothness_loss(
                trans=trans,
                quat_wxyz=normalize_quaternion_wxyz(quat_wxyz),
                prev_trans=prev_trans,
                prev_quat_wxyz=normalize_quaternion_wxyz(prev_quat_wxyz),
            )
            loss = loss + self.loss_w.w_smooth_trans * l_t + self.loss_w.w_smooth_rot * l_r

        if not return_debug:
            return loss, None

        debug_info = {
            "render_rgb": ro.rgb.detach(),
            "render_alpha": ro.alpha.detach(),
            "icp_points_cam": pts_obs_sel.detach(),
            "icp_min_d2": min_d2.detach(),
            "photo_map": photo_map.detach(),
            "sil_map": sil_map.detach(),
            "dr_loss_map": dr_loss_map.detach(),
            "gt_mask": mask_gt01.detach(),
            "frame_icp_loss": icp.detach(),
            "frame_photo_loss": photo.detach(),
            "frame_sil_loss": sil.detach(),
        }
        return loss, debug_info

    def optimize(self) -> tuple[float, list[dict]]:
        scale = self._optimize_global_scale()
        poses: list[dict] = []
        if self.cfg.run_stage2:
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

        best_loss = float("inf")
        best_scale = init_scale

        pbar = tqdm(range(int(self.cfg.stage1_iters)), desc="[Stage1] scale", leave=False)
        for it in pbar:
            optim.zero_grad(set_to_none=True)
            s = torch.exp(log_scale).clamp(1e-4, 1e4)
            loss = torch.zeros((), dtype=torch.float32, device=self.device)
            stage1_dbg_rows: list[tuple[int, FrameData, dict[str, torch.Tensor]]] = []
            for i, frame_idx in enumerate(indices):
                qn = normalize_quaternion_wxyz(quats[i])
                need_debug = bool(self.cfg.debug)
                frame_loss, dbg_info = self._single_frame_loss(
                    frame=self.frames[frame_idx],
                    scale=s,
                    quat_wxyz=qn,
                    trans=trans[i],
                    prev_trans=None,
                    prev_quat_wxyz=None,
                    return_debug=need_debug,
                )
                loss = loss + frame_loss
                if need_debug and dbg_info is not None:
                    stage1_dbg_rows.append((int(frame_idx), self.frames[frame_idx], dbg_info))
            loss = loss / max(1, len(indices))

            loss_value = float(loss.detach().cpu().item())
            if loss_value < best_loss:
                best_loss = loss_value
                best_scale = float(torch.exp(log_scale).detach().cpu().item())

            pbar.set_postfix(best_scale=f"{best_scale:.6f}", best_loss=f"{best_loss:.6f}")

            loss.backward()
            optim.step()

            if self.cfg.debug and len(stage1_dbg_rows) > 0:
                self._export_stage1_iter_debug(
                    iter_idx=int(it),
                    debug_rows=stage1_dbg_rows,
                )

        return best_scale

    def _render_points_for_debug(self, frame: FrameData, max_points: int = 60000) -> np.ndarray:
        pts = frame.points_cam
        h, w = frame.rgb.shape[:2]
        if pts.shape[0] == 0:
            return np.zeros((h, w, 3), dtype=np.float32)

        if pts.shape[0] > max_points:
            sel = np.random.choice(pts.shape[0], size=max_points, replace=False)
            pts = pts[sel]

        pts_t = torch.as_tensor(pts.astype(np.float32), dtype=torch.float32, device=self.device)
        if pts_t.shape[0] == 0:
            return np.zeros((h, w, 3), dtype=np.float32)

        z = pts_t[:, 2]
        z_min = torch.quantile(z, 0.05)
        z_max = torch.quantile(z, 0.95)
        z_den = torch.clamp(z_max - z_min, min=1e-6)
        t = torch.clamp((z - z_min) / z_den, 0.0, 1.0)
        point_colors = torch.stack([t, 1.0 - torch.abs(2.0 * t - 1.0), 1.0 - t], dim=-1)

        K = torch.as_tensor(frame.K.astype(np.float32), dtype=torch.float32, device=self.device)
        with torch.no_grad():
            ro_pts = self.renderer.render_points(points_cam=pts_t, K=K, point_features_rgb=point_colors)
        return ro_pts.rgb.detach().cpu().numpy().astype(np.float32)

    def _export_stage1_iter_debug(
        self,
        iter_idx: int,
        debug_rows: list[tuple[int, FrameData, dict[str, torch.Tensor]]],
    ) -> None:
        with torch.no_grad():
            row_panels: list[np.ndarray] = []

            for frame_idx, frame, debug_info in debug_rows:
                K = torch.as_tensor(frame.K.astype(np.float32), dtype=torch.float32, device=self.device)

                input_rgb = frame.rgb.astype(np.uint8)
                input_rgb01 = input_rgb.astype(np.float32) / 255.0
                obj_rgb = debug_info["render_rgb"].detach().cpu().numpy().astype(np.float32)
                obj_alpha = debug_info["render_alpha"].detach().cpu().numpy().astype(np.float32)

                alpha3 = np.clip(obj_alpha[..., None], 0.0, 1.0)
                overlay_rgb01 = (0.65 * input_rgb01 + 0.35 * np.clip(obj_rgb, 0.0, 1.0)) * alpha3 + input_rgb01 * (1.0 - alpha3)
                overlay_u8 = (np.clip(overlay_rgb01, 0.0, 1.0) * 255.0).astype(np.uint8)

                err = np.abs(np.clip(obj_rgb, 0.0, 1.0) - input_rgb01).mean(axis=-1)
                obj_mask = obj_alpha > 0.05
                err_heat_rgb = np.zeros_like(input_rgb, dtype=np.uint8)
                if np.any(obj_mask):
                    err_obj = err[obj_mask]
                    e_min = float(np.percentile(err_obj, 5))
                    e_max = float(np.percentile(err_obj, 95))
                    e_den = max(e_max - e_min, 1e-6)
                    err_norm = np.clip((err - e_min) / e_den, 0.0, 1.0)
                    err_u8 = (err_norm * 255.0).astype(np.uint8)
                    err_bgr = cv2.applyColorMap(err_u8, cv2.COLORMAP_JET)
                    err_rgb = cv2.cvtColor(err_bgr, cv2.COLOR_BGR2RGB)
                    err_heat_rgb[obj_mask] = err_rgb[obj_mask]

                icp_vis_u8 = np.zeros_like(input_rgb, dtype=np.uint8)
                pts_obs_sel = debug_info["icp_points_cam"]
                min_d2 = debug_info["icp_min_d2"]
                if pts_obs_sel.shape[0] > 0:
                    d95 = torch.quantile(min_d2, 0.95)
                    d_norm = torch.clamp(min_d2 / torch.clamp(d95, min=1e-8), 0.0, 1.0)
                    icp_colors = torch.stack([d_norm, 1.0 - torch.abs(2.0 * d_norm - 1.0), 1.0 - d_norm], dim=-1)
                    ro_icp = self.renderer.render_points(points_cam=pts_obs_sel, K=K, point_features_rgb=icp_colors)
                    icp_vis_u8 = (ro_icp.rgb.detach().cpu().numpy().clip(0.0, 1.0) * 255.0).astype(np.uint8)

                dr_loss_map = debug_info["dr_loss_map"].detach().cpu().numpy().astype(np.float32)
                gt_mask = debug_info["gt_mask"].detach().cpu().numpy().astype(np.float32)
                dr_vis_u8 = np.zeros_like(input_rgb, dtype=np.uint8)
                dr_mask = (gt_mask > 0.5) | (obj_alpha > 0.05)
                if np.any(dr_mask):
                    dr_vals = dr_loss_map[dr_mask]
                    dr_min = float(np.percentile(dr_vals, 5))
                    dr_max = float(np.percentile(dr_vals, 95))
                    dr_den = max(dr_max - dr_min, 1e-6)
                    dr_norm = np.clip((dr_loss_map - dr_min) / dr_den, 0.0, 1.0)
                    dr_u8 = (dr_norm * 255.0).astype(np.uint8)
                    dr_bgr = cv2.applyColorMap(dr_u8, cv2.COLORMAP_JET)
                    dr_rgb = cv2.cvtColor(dr_bgr, cv2.COLOR_BGR2RGB)
                    dr_vis_u8[dr_mask] = dr_rgb[dr_mask]

                overlay_u8 = draw_text_on_image(overlay_u8, [f"Frame index: {frame_idx}", "Object Overlay"])
                icp_vis_u8 = draw_text_on_image(icp_vis_u8, f"ICP Loss (w={self.loss_w.w_icp:.3f})")
                err_heat_rgb = draw_text_on_image(err_heat_rgb, "Render Error Heatmap")
                dr_vis_u8 = draw_text_on_image(dr_vis_u8, f"DiffRender Loss (w_rgb={self.loss_w.w_rgb:.3f}, w_sil={self.loss_w.w_sil:.3f})")

                row_panel = np.concatenate([overlay_u8, icp_vis_u8, err_heat_rgb, dr_vis_u8], axis=1)
                row_panels.append(row_panel)

            if len(row_panels) == 0:
                return

            panel = np.concatenate(row_panels, axis=0)
            out_path = self.out_stage1_debug / f"iter_{iter_idx:05d}.png"
            cv2.imwrite(str(out_path), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))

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
                loss, _ = self._single_frame_loss(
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
