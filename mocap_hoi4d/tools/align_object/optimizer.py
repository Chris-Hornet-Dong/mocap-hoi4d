from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch
import trimesh
from tqdm import tqdm, trange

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
    stage2_icp_only: bool = False
    icp_resample_interval: int = 20

    mesh_surface_samples: int = 3500
    icp_max_obs_points: int = 2500
    render_mesh_max_vertices: int = 3000

    w_icp: float = 1.0
    w_icp_visible_to_obs: float = 1.0
    w_rgb: float = 0.25
    w_sil: float = 0.8
    w_smooth_trans: float = 4.0
    w_smooth_rot: float = 2.0

    stage3_num_frames: int = 5
    stage3_iters: int = 120
    stage3_lr: float = 7e-3

    stage1_frame_index: int = -1
    initial_translation_offset_obj: np.ndarray | None = None
    run_stages: tuple[str, ...] = field(default_factory=lambda: ("1", "2", "3", "4"))
    debug: bool = False
    overwrite: bool = False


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

        self.initial_translation_offset_obj: np.ndarray | None = None
        if cfg.initial_translation_offset_obj is not None:
            off = np.asarray(cfg.initial_translation_offset_obj, dtype=np.float32).reshape(-1)
            if off.shape[0] != 3:
                raise ValueError(f"initial_translation_offset_obj 形状非法: {off.shape}")
            self.initial_translation_offset_obj = off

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

        self.render_mesh = self._simplify_mesh_for_render(mesh=mesh, max_vertices=int(cfg.render_mesh_max_vertices))
        self.render_verts_obj = torch.as_tensor(np.asarray(self.render_mesh.vertices, dtype=np.float32), dtype=torch.float32, device=self.device)
        self.render_faces = torch.as_tensor(np.asarray(self.render_mesh.faces, dtype=np.int64), dtype=torch.int64, device=self.device)
        if self.render_mesh.visual is not None and hasattr(self.render_mesh.visual, "vertex_colors") and self.render_mesh.visual.vertex_colors is not None:
            vc_render = np.asarray(self.render_mesh.visual.vertex_colors[:, :3], dtype=np.float32) / 255.0
        else:
            vc_render = np.tile(np.array([[0.72, 0.76, 0.82]], dtype=np.float32), (self.render_verts_obj.shape[0], 1))
        self.render_vertex_color = torch.as_tensor(vc_render, dtype=torch.float32, device=self.device)

        sampled, _ = trimesh.sample.sample_surface(mesh, int(cfg.mesh_surface_samples))
        self.mesh_samples_obj = torch.as_tensor(sampled.astype(np.float32), dtype=torch.float32, device=self.device)

        h, w = frames[0].rgb.shape[:2]
        self.renderer = DifferentiableMeshRenderer(image_h=h, image_w=w, device=self.device)

        self.loss_w = LossWeights(
            w_icp=cfg.w_icp,
            w_icp_visible_to_obs=cfg.w_icp_visible_to_obs,
            w_rgb=cfg.w_rgb,
            w_sil=cfg.w_sil,
            w_smooth_trans=cfg.w_smooth_trans,
            w_smooth_rot=cfg.w_smooth_rot,
        )

        self.out_pose_mesh = cfg.output_dir / "posed_mesh"
        self.out_overlay = cfg.output_dir / "overlay"
        self.out_debug_dir = cfg.output_dir / "debug"
        self.out_cache_dir = cfg.output_dir / "cache"
        self.out_pose_mesh.mkdir(parents=True, exist_ok=True)
        self.out_overlay.mkdir(parents=True, exist_ok=True)
        self.out_cache_dir.mkdir(parents=True, exist_ok=True)
        if cfg.debug:
            self.out_debug_dir.mkdir(parents=True, exist_ok=True)

        self._frame_id_to_index: dict[str, int] = {str(f.frame_id): i for i, f in enumerate(self.frames)}
        self._frame_tensor_cache: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        for frame in self.frames:
            rgb = torch.as_tensor(frame.rgb.astype(np.float32) / 255.0, dtype=torch.float32, device=self.device)
            mask = torch.as_tensor(frame.mask.astype(np.float32), dtype=torch.float32, device=self.device)
            pts = torch.as_tensor(frame.points_cam.astype(np.float32), dtype=torch.float32, device=self.device)
            K = torch.as_tensor(frame.K.astype(np.float32), dtype=torch.float32, device=self.device)
            self._frame_tensor_cache.append((rgb, mask, pts, K))

    def _init_translation_from_points(self, points_cam: np.ndarray, scale: float = 1.0) -> np.ndarray:
        if self.initial_translation_offset_obj is not None:
            return self.initial_translation_offset_obj

        if points_cam.shape[0] == 0:
            base = np.array([0.0, 0.0, 0.8], dtype=np.float32)
        else:
            base = np.median(points_cam, axis=0).astype(np.float32)

        return (base).astype(np.float32)

    def _guess_initial_scale(self) -> float:
        return 1.0

    def _frame_tensors(self, frame: FrameData) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        idx = self._frame_id_to_index.get(str(frame.frame_id), None)
        if idx is not None:
            return self._frame_tensor_cache[idx]
        rgb = torch.as_tensor(frame.rgb.astype(np.float32) / 255.0, dtype=torch.float32, device=self.device)
        mask = torch.as_tensor(frame.mask.astype(np.float32), dtype=torch.float32, device=self.device)
        pts = torch.as_tensor(frame.points_cam.astype(np.float32), dtype=torch.float32, device=self.device)
        K = torch.as_tensor(frame.K.astype(np.float32), dtype=torch.float32, device=self.device)
        return rgb, mask, pts, K

    def _simplify_mesh_for_render(self, mesh: trimesh.Trimesh, max_vertices: int) -> trimesh.Trimesh:
        if int(max_vertices) <= 0 or len(mesh.vertices) <= int(max_vertices):
            return mesh.copy()

        print("Simplifying mesh for render.")

        simplified: trimesh.Trimesh | None = None
        target_v = int(max_vertices)
        try:
            simplified = mesh.simplify_quadric_decimation(target_v)
        except TypeError:
            try:
                simplified = mesh.simplify_quadric_decimation(face_count=max(4, target_v * 2))
            except Exception:
                simplified = None
        except Exception:
            simplified = None

        if not isinstance(simplified, trimesh.Trimesh):
            return mesh.copy()
        if len(simplified.vertices) == 0 or len(simplified.faces) == 0:
            return mesh.copy()
        return simplified

    def _transform_mesh_samples(self, scale: torch.Tensor, R: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        s = scale.reshape(1, 1)
        samples = self.mesh_samples_obj * s
        return samples @ R.transpose(0, 1) + t.reshape(1, 3)

    def _visible_surface_points(
        self,
        scale: torch.Tensor,
        R: torch.Tensor,
        t: torch.Tensor,
        K: torch.Tensor,
        max_points: int,
    ) -> torch.Tensor:
        verts_scaled = self.verts_obj * scale.reshape(1, 1)
        visible = self.renderer.render_visible_surface_points(
            verts_obj=verts_scaled,
            faces=self.faces,
            R=R,
            t=t,
            K=K,
            max_points_per_frame=int(max_points),
        )
        if isinstance(visible, list):
            return visible[0] if len(visible) > 0 else torch.zeros((0, 3), dtype=torch.float32, device=self.device)
        return visible

    @staticmethod
    def _subsample_points(points: torch.Tensor, max_points: int) -> torch.Tensor:
        if points.ndim != 2 or points.shape[0] <= max_points or max_points <= 0:
            return points
        idx = torch.linspace(0, points.shape[0] - 1, steps=max_points, device=points.device)
        idx = torch.round(idx).to(dtype=torch.long)
        return points[idx]

    def _refresh_icp_sample_cache(
        self,
        frame: FrameData,
        scale: torch.Tensor,
        quat_wxyz: torch.Tensor,
        trans: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _, _, pts_obs_full, K_frame = self._frame_tensors(frame)
        max_obs = int(self.cfg.icp_max_obs_points)
        if pts_obs_full.shape[0] > max_obs:
            perm = torch.randperm(pts_obs_full.shape[0], device=pts_obs_full.device)[:max_obs]
            pts_obs_sel = pts_obs_full[perm]
        else:
            pts_obs_sel = pts_obs_full

        with torch.no_grad():
            q_refresh = normalize_quaternion_wxyz(quat_wxyz.detach())
            R_refresh = quat_wxyz_to_rotmat_torch(q_refresh[None, :])[0]
            t_refresh = trans.detach()
            visible_refresh = self._visible_surface_points(
                scale=scale,
                R=R_refresh,
                t=t_refresh,
                K=K_frame,
                max_points=max(int(self.cfg.mesh_surface_samples), 2048),
            )
            if visible_refresh.numel() == 0:
                visible_surface_obj = torch.zeros((0, 3), dtype=torch.float32, device=self.device)
            else:
                visible_surface_obj = torch.matmul(
                    visible_refresh - t_refresh.reshape(1, 3),
                    R_refresh,
                ) / scale.reshape(1, 1)
        return pts_obs_sel, visible_surface_obj

    def _single_frame_loss(
        self,
        frame: FrameData,
        scale: torch.Tensor,
        quat_wxyz: torch.Tensor,
        trans: torch.Tensor,
        prev_trans: torch.Tensor | None,
        prev_quat_wxyz: torch.Tensor | None,
        return_debug: bool = False,
        enable_render_loss: bool = True,
        cached_pts_obs_sel: torch.Tensor | None = None,
        cached_visible_surface_obj: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor] | None]:
        # disable render loss if no weight is set
        enable_render_loss &= self.loss_w.w_rgb > 0.0 or self.loss_w.w_sil > 0.0

        rgb_gt, mask_gt, pts_obs, K = self._frame_tensors(frame)
        R = quat_wxyz_to_rotmat_torch(quat_wxyz[None, :])[0]

        if cached_visible_surface_obj is None:
            visible_surface = self._visible_surface_points(
                scale=scale,
                R=R,
                t=trans,
                K=K,
                max_points=max(int(self.cfg.mesh_surface_samples), 2048),
            )
        else:
            visible_surface = torch.matmul(
                cached_visible_surface_obj.to(device=self.device, dtype=torch.float32) * scale.reshape(1, 1),
                R.transpose(0, 1),
            ) + trans.reshape(1, 3)

        if pts_obs.numel() == 0 or visible_surface.numel() == 0:
            pts_obs_sel = pts_obs
            min_d2 = torch.zeros((0,), dtype=torch.float32, device=self.device)
            min_d2_visible_to_obs = torch.zeros((0,), dtype=torch.float32, device=self.device)
            icp = torch.zeros((), dtype=torch.float32, device=self.device)
            icp_visible_to_obs = torch.zeros((), dtype=torch.float32, device=self.device)
        else:
            max_obs = int(self.cfg.icp_max_obs_points)
            if cached_pts_obs_sel is None:
                pts_obs_sel = self._subsample_points(pts_obs, max_obs)
            else:
                pts_obs_sel = cached_pts_obs_sel.to(device=self.device, dtype=torch.float32)
            d = torch.cdist(pts_obs_sel[None, ...], visible_surface[None, ...], p=2).squeeze(0)
            min_d2 = d.min(dim=1).values.square()
            icp = min_d2.mean()

            d_rev = torch.cdist(visible_surface[None, ...], pts_obs_sel[None, ...], p=2).squeeze(0)
            min_d2_visible_to_obs = d_rev.min(dim=1).values.square()
            icp_visible_to_obs = min_d2_visible_to_obs.mean()

        mask_gt01 = mask_gt.float().clamp(0.0, 1.0)
        photo = torch.zeros((), dtype=torch.float32, device=self.device)
        sil = torch.zeros((), dtype=torch.float32, device=self.device)
        photo_map = torch.zeros_like(mask_gt01)
        sil_map = torch.zeros_like(mask_gt01)
        dr_loss_map = torch.zeros_like(mask_gt01)
        render_rgb = torch.zeros_like(rgb_gt)
        render_alpha = torch.zeros_like(mask_gt01)

        if enable_render_loss or return_debug:
            verts_scaled = self.render_verts_obj * scale.reshape(1, 1)
            ro = self.renderer.render(
                verts_obj=verts_scaled,
                faces=self.render_faces,
                R=R,
                t=trans,
                K=K,
                vertex_color_rgb=self.render_vertex_color,
            )
            render_rgb = ro.rgb
            render_alpha = ro.alpha

            photo_map = torch.abs(render_rgb - rgb_gt).mean(dim=-1) * mask_gt01
            photo = photo_map.mean()

            alpha = render_alpha.clamp(1e-4, 1.0 - 1e-4)
            sil_map = -(mask_gt01 * torch.log(alpha) + (1.0 - mask_gt01) * torch.log(1.0 - alpha))
            sil = sil_map.mean()
            dr_loss_map = self.loss_w.w_rgb * photo_map + self.loss_w.w_sil * sil_map

        loss = self.loss_w.w_icp * icp + self.loss_w.w_icp_visible_to_obs * icp_visible_to_obs
        if enable_render_loss:
            loss = loss + self.loss_w.w_rgb * photo + self.loss_w.w_sil * sil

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
            "render_rgb": render_rgb.detach(),
            "render_alpha": render_alpha.detach(),
            "icp_points_cam": pts_obs_sel.detach(),
            "icp_visible_points_cam": visible_surface.detach(),
            "icp_min_d2": min_d2.detach(),
            "icp_min_d2_visible_to_obs": min_d2_visible_to_obs.detach(),
            "photo_map": photo_map.detach(),
            "sil_map": sil_map.detach(),
            "dr_loss_map": dr_loss_map.detach(),
            "gt_mask": mask_gt01.detach(),
            "frame_icp_loss": icp.detach(),
            "frame_icp_visible_to_obs_loss": icp_visible_to_obs.detach(),
            "frame_photo_loss": photo.detach(),
            "frame_sil_loss": sil.detach(),
        }
        return loss, debug_info

    def _stage_cache_file(self, stage_tag: str) -> Path:
        return self.out_cache_dir / f"{stage_tag}.npz"

    def _stage_frame_cache_file(self, stage_tag: str, frame_id: str) -> Path:
        return self.out_cache_dir / stage_tag / f"{frame_id}.npz"

    def _save_stage1_cache(self, scale: float, pivot_idx: int, pivot_q: torch.Tensor, pivot_t: torch.Tensor) -> None:
        out = self._stage_cache_file("stage1")
        np.savez(
            str(out),
            scale=np.array([float(scale)], dtype=np.float32),
            pivot_idx=np.array([int(pivot_idx)], dtype=np.int64),
            q=pivot_q.detach().cpu().numpy().astype(np.float32),
            t=pivot_t.detach().cpu().numpy().astype(np.float32),
        )

    def _load_stage1_cache(self) -> tuple[float, int, torch.Tensor, torch.Tensor] | None:
        path = self._stage_cache_file("stage1")
        if self.cfg.overwrite or (not path.exists()):
            return None
        data = np.load(str(path), allow_pickle=False)
        scale = float(np.asarray(data["scale"]).reshape(-1)[0])
        pivot_idx = int(np.asarray(data["pivot_idx"]).reshape(-1)[0])
        q = torch.as_tensor(np.asarray(data["q"], dtype=np.float32), dtype=torch.float32, device=self.device)
        t = torch.as_tensor(np.asarray(data["t"], dtype=np.float32), dtype=torch.float32, device=self.device)
        return scale, pivot_idx, normalize_quaternion_wxyz(q), t

    def _save_stage3_cache(self, scale: float) -> None:
        out = self._stage_cache_file("stage3")
        np.savez(str(out), scale=np.array([float(scale)], dtype=np.float32))

    def _load_stage3_cache(self) -> float | None:
        path = self._stage_cache_file("stage3")
        if self.cfg.overwrite or (not path.exists()):
            return None
        data = np.load(str(path), allow_pickle=False)
        return float(np.asarray(data["scale"]).reshape(-1)[0])

    def optimize(self) -> tuple[float, list[dict]]:
        pivot_idx = self._resolve_stage1_frame_index()
        current_scale = self._guess_initial_scale()

        pivot_q = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=self.device)
        pivot_t = torch.as_tensor(
            self._init_translation_from_points(self.frames[pivot_idx].points_cam, scale=current_scale),
            dtype=torch.float32,
            device=self.device,
        )

        quats_state: list[torch.Tensor] | None = None
        trans_state: list[torch.Tensor] | None = None
        print("Begin to optimize.")

        stages = list(self.cfg.run_stages)
        if "1" in stages:
            print("Run stage 1.")
            stage1_cached = self._load_stage1_cache()
            if stage1_cached is not None:
                current_scale, cached_pivot_idx, pivot_q, pivot_t = stage1_cached
                if 0 <= cached_pivot_idx < len(self.frames):
                    pivot_idx = cached_pivot_idx
            else:
                current_scale, pivot_q, pivot_t = self._optimize_single_frame_scale(frame_idx=pivot_idx)
                self._save_stage1_cache(scale=current_scale, pivot_idx=pivot_idx, pivot_q=pivot_q, pivot_t=pivot_t)
            print(f"Stage1 got best scale: {current_scale:.6f}")

        if "2" in stages:
            print("Run stage 2.")
            quats_state, trans_state = self._optimize_bidirectional_poses(
                scale=current_scale,
                pivot_idx=pivot_idx,
                pivot_q=pivot_q,
                pivot_t=pivot_t,
                init_quats=quats_state,
                init_trans=trans_state,
                desc="[Stage2] poses",
                stage_tag="stage2",
            )

        if "3" in stages:
            stage3_cached = self._load_stage3_cache()
            if stage3_cached is not None:
                current_scale = stage3_cached
            else:
                current_scale = self._refine_scale_from_random_frames(
                    init_scale=current_scale,
                    quats_state=quats_state,
                    trans_state=trans_state,
                )
                self._save_stage3_cache(scale=current_scale)

        if "4" in stages:
            quats_state, trans_state = self._optimize_bidirectional_poses(
                scale=current_scale,
                pivot_idx=pivot_idx,
                pivot_q=pivot_q,
                pivot_t=pivot_t,
                init_quats=quats_state,
                init_trans=trans_state,
                desc="[Stage4] poses",
                stage_tag="stage4",
            )

        print("Done.")

        poses: list[dict] = []
        if quats_state is not None and trans_state is not None:
            poses = self._build_pose_results(quats_state=quats_state, trans_state=trans_state)
            self._export_all_frame_debug(scale=current_scale, quats_state=quats_state, trans_state=trans_state)

        save_pose_json(self.cfg.output_dir / "poses_wxyz.json", scale=current_scale, poses=poses)
        return current_scale, poses

    def _resolve_stage1_frame_index(self) -> int:
        n = len(self.frames)
        if n <= 0:
            raise ValueError("空序列，无法优化")
        if int(self.cfg.stage1_frame_index) < 0:
            return n // 2
        return int(np.clip(int(self.cfg.stage1_frame_index), 0, n - 1))

    def _optimize_single_frame_scale(self, frame_idx: int) -> tuple[float, torch.Tensor, torch.Tensor]:
        init_scale = self._guess_initial_scale()
        frame = self.frames[frame_idx]

        log_scale = torch.nn.Parameter(torch.tensor(np.log(init_scale), dtype=torch.float32, device=self.device))
        q = torch.nn.Parameter(torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=self.device))
        t_init = self._init_translation_from_points(frame.points_cam, scale=init_scale)
        t = torch.nn.Parameter(torch.as_tensor(t_init, dtype=torch.float32, device=self.device))

        optim = torch.optim.Adam([log_scale, q, t], lr=float(self.cfg.stage1_lr))

        best_loss = float("inf")
        best_log_scale = log_scale.detach().clone()
        best_q = normalize_quaternion_wxyz(q.detach())
        best_t = t.detach().clone()

        resample_interval = max(1, int(self.cfg.icp_resample_interval))
        cached_pts_obs_sel: torch.Tensor | None = None
        cached_visible_surface_obj: torch.Tensor | None = None

        pbar = tqdm(range(int(self.cfg.stage1_iters)), desc="[Stage1] single-frame scale", leave=False)
        for it in pbar:
            optim.zero_grad(set_to_none=True)
            s = torch.exp(log_scale).clamp(1e-4, 1e4)
            qn = normalize_quaternion_wxyz(q)

            if (it % resample_interval) == 0 or cached_pts_obs_sel is None or cached_visible_surface_obj is None:
                cached_pts_obs_sel, cached_visible_surface_obj = self._refresh_icp_sample_cache(
                    frame=frame,
                    scale=s.detach(),
                    quat_wxyz=qn.detach(),
                    trans=t.detach(),
                )

            loss, dbg_info = self._single_frame_loss(
                frame=frame,
                scale=s,
                quat_wxyz=qn,
                trans=t,
                prev_trans=None,
                prev_quat_wxyz=None,
                return_debug=bool(self.cfg.debug),
                cached_pts_obs_sel=cached_pts_obs_sel,
                cached_visible_surface_obj=cached_visible_surface_obj,
            )

            loss_value = float(loss.detach().cpu().item())
            if loss_value < best_loss:
                best_loss = loss_value
                best_log_scale = log_scale.detach().clone()
                best_q = qn.detach().clone()
                best_t = t.detach().clone()

            best_scale = float(torch.exp(best_log_scale).detach().cpu().item())
            pbar.set_postfix(best_scale=f"{best_scale:.6f}", best_loss=f"{best_loss:.6f}")

            loss.backward()
            optim.step()

            if self.cfg.debug and dbg_info is not None:
                self._export_debug_image(
                    index=int(it),
                    debug_rows=[(int(frame_idx), frame, dbg_info)],
                    stage_tag="stage1",
                )

        final_scale = float(torch.exp(best_log_scale).detach().cpu().item())
        return final_scale, best_q.detach(), best_t.detach()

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

    def _export_debug_image(
        self,
        index: int,
        debug_rows: list[tuple[int, FrameData, dict[str, torch.Tensor]]],
        stage_tag: str,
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

                icp_obs_to_vis_u8 = np.zeros_like(input_rgb, dtype=np.uint8)
                icp_vis_to_obs_u8 = np.zeros_like(input_rgb, dtype=np.uint8)
                pts_obs_sel = debug_info["icp_points_cam"]
                pts_visible = debug_info["icp_visible_points_cam"]
                min_d2 = debug_info["icp_min_d2"]
                min_d2_visible_to_obs = debug_info["icp_min_d2_visible_to_obs"]

                icp_obs_to_vis_text = [f"ICP obs->vis (w={self.loss_w.w_icp:.3f})"]
                icp_vis_to_obs_text = [f"ICP vis->obs (w={self.loss_w.w_icp_visible_to_obs:.3f})"]

                if pts_obs_sel.shape[0] > 0:
                    d95 = torch.quantile(min_d2, 0.95)
                    d_norm = torch.clamp(min_d2 / torch.clamp(d95, min=1e-8), 0.0, 1.0)
                    icp_colors = torch.stack([d_norm, 1.0 - torch.abs(2.0 * d_norm - 1.0), 1.0 - d_norm], dim=-1)
                    ro_icp = self.renderer.render_points(points_cam=pts_obs_sel, K=K, point_features_rgb=icp_colors)
                    icp_obs_to_vis_u8 = (ro_icp.rgb.detach().cpu().numpy().clip(0.0, 1.0) * 255.0).astype(np.uint8)

                    d_cm = torch.sqrt(torch.clamp(min_d2, min=0.0)) * 100.0
                    mean_cm = float(d_cm.mean().detach().cpu().item())
                    p95_cm = float(torch.quantile(d_cm, 0.95).detach().cpu().item())
                    max_cm = float(d_cm.max().detach().cpu().item())
                    frame_icp_loss = float(debug_info["frame_icp_loss"].detach().cpu().item())
                    icp_obs_to_vis_text.extend(
                        [
                            f"n={int(pts_obs_sel.shape[0])}, loss={frame_icp_loss:.6f} m^2",
                            f"dist(cm): mean={mean_cm:.2f}, p95={p95_cm:.2f}, max={max_cm:.2f}",
                        ]
                    )
                else:
                    icp_obs_to_vis_text.append("n=0, loss=0")

                if pts_visible.shape[0] > 0:
                    d95_rev = torch.quantile(min_d2_visible_to_obs, 0.95)
                    d_norm_rev = torch.clamp(min_d2_visible_to_obs / torch.clamp(d95_rev, min=1e-8), 0.0, 1.0)
                    icp_colors_rev = torch.stack([d_norm_rev, 1.0 - torch.abs(2.0 * d_norm_rev - 1.0), 1.0 - d_norm_rev], dim=-1)
                    ro_icp_rev = self.renderer.render_points(points_cam=pts_visible, K=K, point_features_rgb=icp_colors_rev)
                    icp_vis_to_obs_u8 = (ro_icp_rev.rgb.detach().cpu().numpy().clip(0.0, 1.0) * 255.0).astype(np.uint8)

                    d_cm_rev = torch.sqrt(torch.clamp(min_d2_visible_to_obs, min=0.0)) * 100.0
                    mean_cm_rev = float(d_cm_rev.mean().detach().cpu().item())
                    p95_cm_rev = float(torch.quantile(d_cm_rev, 0.95).detach().cpu().item())
                    max_cm_rev = float(d_cm_rev.max().detach().cpu().item())
                    frame_icp_visible_to_obs_loss = float(debug_info["frame_icp_visible_to_obs_loss"].detach().cpu().item())
                    icp_vis_to_obs_text.extend(
                        [
                            f"n={int(pts_visible.shape[0])}, loss={frame_icp_visible_to_obs_loss:.6f} m^2",
                            f"dist(cm): mean={mean_cm_rev:.2f}, p95={p95_cm_rev:.2f}, max={max_cm_rev:.2f}",
                        ]
                    )
                else:
                    icp_vis_to_obs_text.append("n=0, loss=0")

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

                frame_photo_loss = float(debug_info["frame_photo_loss"].detach().cpu().item())
                frame_sil_loss = float(debug_info["frame_sil_loss"].detach().cpu().item())
                frame_dr_loss = self.loss_w.w_rgb * frame_photo_loss + self.loss_w.w_sil * frame_sil_loss

                overlay_u8 = draw_text_on_image(overlay_u8, [f"Frame index: {frame_idx}", "Object Overlay"])
                icp_obs_to_vis_u8 = draw_text_on_image(icp_obs_to_vis_u8, icp_obs_to_vis_text)
                icp_vis_to_obs_u8 = draw_text_on_image(icp_vis_to_obs_u8, icp_vis_to_obs_text)
                err_heat_rgb = draw_text_on_image(err_heat_rgb, "Render Error Heatmap")
                dr_vis_u8 = draw_text_on_image(
                    dr_vis_u8,
                    [
                        f"DiffRender Loss (w_rgb={self.loss_w.w_rgb:.3f}, w_sil={self.loss_w.w_sil:.3f})",
                        f"photo={frame_photo_loss:.6f}, sil={frame_sil_loss:.6f}",
                        f"weighted={frame_dr_loss:.6f}",
                    ],
                )

                row_panel = np.concatenate([overlay_u8, icp_obs_to_vis_u8, icp_vis_to_obs_u8, err_heat_rgb, dr_vis_u8], axis=1)
                row_panels.append(row_panel)

            if len(row_panels) == 0:
                return

            panel = np.concatenate(row_panels, axis=0)
            out_path = self.out_debug_dir / f"{stage_tag}" / f"{index:05d}.png"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_path), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))

    def _export_debug_stage_mesh(
        self,
        frame_id: str,
        stage_tag: str,
        scale: float,
        quat_wxyz: torch.Tensor,
        trans: torch.Tensor,
    ) -> None:
        qn = normalize_quaternion_wxyz(quat_wxyz.detach())
        R = quat_wxyz_to_rotmat_torch(qn[None, :])[0].detach().cpu().numpy()
        t = trans.detach().cpu().numpy()

        pose = np.eye(4, dtype=np.float64)
        pose[:3, :3] = R
        pose[:3, 3] = t

        mesh_out = self.mesh.copy()
        mesh_out.vertices = (np.asarray(mesh_out.vertices, dtype=np.float64) * float(scale)).astype(np.float64)
        mesh_out.apply_transform(pose)

        out_path = self.out_debug_dir / stage_tag / "posed_mesh" / f"{frame_id}.ply"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        mesh_out.export(str(out_path), file_type="ply")

    def _build_bidirectional_waves(self, n: int, pivot_idx: int) -> list[int]:
        order: list[int] = []
        if 0 <= pivot_idx < n:
            order.append(pivot_idx)

        max_dist = max(pivot_idx, n - 1 - pivot_idx)
        for d in range(1, max_dist + 1):
            left = pivot_idx - d
            right = pivot_idx + d
            if left >= 0:
                order.append(left)
            if right < n:
                order.append(right)
        return order

    def _optimize_bidirectional_poses(
        self,
        scale: float,
        pivot_idx: int,
        pivot_q: torch.Tensor,
        pivot_t: torch.Tensor,
        init_quats: list[torch.Tensor] | None,
        init_trans: list[torch.Tensor] | None,
        desc: str,
        stage_tag: str,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        n = len(self.frames)
        scale_f = float(scale)
        scale_t = torch.tensor(scale_f, dtype=torch.float32, device=self.device)
        stage_enable_render_loss = not (stage_tag == "stage2" and self.cfg.stage2_icp_only)
        stage_cache_dir = self.out_cache_dir / stage_tag
        stage_cache_dir.mkdir(parents=True, exist_ok=True)

        if init_quats is None or len(init_quats) != n:
            quats_state = [torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=self.device) for _ in range(n)]
        else:
            quats_state = [normalize_quaternion_wxyz(q.detach().clone()) for q in init_quats]

        if init_trans is None or len(init_trans) != n:
            trans_state = [
                torch.as_tensor(self._init_translation_from_points(frame.points_cam, scale=scale_f), dtype=torch.float32, device=self.device)
                for frame in self.frames
            ]
        else:
            trans_state = [t.detach().clone() for t in init_trans]

        quats_state[pivot_idx] = normalize_quaternion_wxyz(pivot_q.detach().clone())
        trans_state[pivot_idx] = pivot_t.detach().clone()

        frame_order = self._build_bidirectional_waves(n=n, pivot_idx=pivot_idx)
        for frame_idx in tqdm(frame_order, desc=desc, leave=False):
            frame = self.frames[frame_idx]
            cache_path = self._stage_frame_cache_file(stage_tag=stage_tag, frame_id=frame.frame_id)

            if frame_idx == pivot_idx:
                prev_q = None
                prev_t = None
            elif frame_idx < pivot_idx:
                prev_q = quats_state[frame_idx + 1]
                prev_t = trans_state[frame_idx + 1]
            else:
                prev_q = quats_state[frame_idx - 1]
                prev_t = trans_state[frame_idx - 1]
            prev_q_det = None if prev_q is None else prev_q.detach()
            prev_t_det = None if prev_t is None else prev_t.detach()

            loaded_from_cache = False
            if (not self.cfg.overwrite) and cache_path.exists():
                data = np.load(str(cache_path), allow_pickle=False)
                cached_scale = float(np.asarray(data["scale"]).reshape(-1)[0]) if "scale" in data.files else scale_f
                if abs(cached_scale - scale_f) <= 1e-8:
                    q_final = torch.as_tensor(np.asarray(data["q"], dtype=np.float32), dtype=torch.float32, device=self.device)
                    t_final = torch.as_tensor(np.asarray(data["t"], dtype=np.float32), dtype=torch.float32, device=self.device)
                    quats_state[frame_idx] = normalize_quaternion_wxyz(q_final)
                    trans_state[frame_idx] = t_final
                    loaded_from_cache = True

            if loaded_from_cache:
                if self.cfg.debug:
                    self._export_debug_stage_mesh(
                        frame_id=str(frame.frame_id),
                        stage_tag=stage_tag,
                        scale=scale_f,
                        quat_wxyz=quats_state[frame_idx],
                        trans=trans_state[frame_idx],
                    )
                continue

            q_param = torch.nn.Parameter(quats_state[frame_idx].detach().clone())
            t_param = torch.nn.Parameter(trans_state[frame_idx].detach().clone())
            optim = torch.optim.Adam([q_param, t_param], lr=float(self.cfg.stage2_lr))

            best_loss = float("inf")
            best_q = normalize_quaternion_wxyz(q_param.detach())
            best_t = t_param.detach().clone()

            resample_interval = max(1, int(self.cfg.icp_resample_interval))
            cached_pts_obs_sel: torch.Tensor | None = None
            cached_visible_surface_obj: torch.Tensor | None = None

            iter_pbar = trange(int(self.cfg.stage2_iters))
            for iter_idx in iter_pbar:
                if (iter_idx % resample_interval) == 0 or cached_pts_obs_sel is None or cached_visible_surface_obj is None:
                    cached_pts_obs_sel, cached_visible_surface_obj = self._refresh_icp_sample_cache(
                        frame=frame,
                        scale=scale_t,
                        quat_wxyz=q_param,
                        trans=t_param,
                    )

                optim.zero_grad(set_to_none=True)
                qn = normalize_quaternion_wxyz(q_param)
                loss, _ = self._single_frame_loss(
                    frame=frame,
                    scale=scale_t,
                    quat_wxyz=qn,
                    trans=t_param,
                    prev_trans=prev_t_det,
                    prev_quat_wxyz=prev_q_det,
                    return_debug=False,
                    enable_render_loss=stage_enable_render_loss,
                    cached_pts_obs_sel=cached_pts_obs_sel,
                    cached_visible_surface_obj=cached_visible_surface_obj,
                )

                loss_value = float(loss.detach().cpu().item())
                iter_pbar.set_postfix({"loss": f"{loss_value:.4f}"})

                if loss_value < best_loss:
                    best_loss = loss_value
                    best_q = qn.detach().clone()
                    best_t = t_param.detach().clone()

                loss.backward()
                optim.step()

            best_qn = normalize_quaternion_wxyz(best_q)
            quats_state[frame_idx] = best_qn
            trans_state[frame_idx] = best_t

            if self.cfg.debug:
                self._export_debug_stage_mesh(
                    frame_id=str(frame.frame_id),
                    stage_tag=stage_tag,
                    scale=scale_f,
                    quat_wxyz=best_qn,
                    trans=best_t,
                )
                _, best_dbg_info = self._single_frame_loss(
                    frame=frame,
                    scale=scale_t,
                    quat_wxyz=best_qn,
                    trans=best_t,
                    prev_trans=prev_t_det,
                    prev_quat_wxyz=prev_q_det,
                    return_debug=True,
                    enable_render_loss=stage_enable_render_loss,
                )
                if best_dbg_info is not None:
                    self._export_debug_image(
                        index=int(frame_idx),
                        debug_rows=[(int(frame_idx), frame, best_dbg_info)],
                        stage_tag=stage_tag,
                    )

        return quats_state, trans_state

    def _refine_scale_from_random_frames(
        self,
        init_scale: float,
        quats_state: list[torch.Tensor] | None,
        trans_state: list[torch.Tensor] | None,
    ) -> float:
        n = len(self.frames)
        k = min(int(self.cfg.stage3_num_frames), n)
        indices = sorted(random.sample(range(n), k))

        log_scale = torch.nn.Parameter(torch.tensor(np.log(max(float(init_scale), 1e-8)), dtype=torch.float32, device=self.device))
        quats: list[torch.nn.Parameter] = []
        trans: list[torch.nn.Parameter] = []
        for idx in indices:
            if quats_state is not None and len(quats_state) == n:
                q_init = normalize_quaternion_wxyz(quats_state[idx].detach())
            else:
                q_init = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=self.device)
            if trans_state is not None and len(trans_state) == n:
                t_init = trans_state[idx].detach().clone()
            else:
                t_init = torch.as_tensor(self._init_translation_from_points(self.frames[idx].points_cam, scale=float(init_scale)), dtype=torch.float32, device=self.device)

            quats.append(torch.nn.Parameter(q_init.clone()))
            trans.append(torch.nn.Parameter(t_init.clone()))

        optim = torch.optim.Adam([log_scale] + quats + trans, lr=float(self.cfg.stage3_lr))

        best_loss = float("inf")
        best_log_scale = log_scale.detach().clone()

        resample_interval = max(1, int(self.cfg.icp_resample_interval))
        cached_pts_obs_by_idx: dict[int, torch.Tensor] = {}
        cached_visible_obj_by_idx: dict[int, torch.Tensor] = {}

        pbar = tqdm(range(int(self.cfg.stage3_iters)), desc="[Stage3] refine scale", leave=False)
        for it in pbar:
            optim.zero_grad(set_to_none=True)
            s = torch.exp(log_scale).clamp(1e-4, 1e4)
            loss = torch.zeros((), dtype=torch.float32, device=self.device)
            debug_rows: list[tuple[int, FrameData, dict[str, torch.Tensor]]] = []

            for i, frame_idx in enumerate(indices):
                qn = normalize_quaternion_wxyz(quats[i])
                if (it % resample_interval) == 0 or frame_idx not in cached_pts_obs_by_idx or frame_idx not in cached_visible_obj_by_idx:
                    obs_sel, vis_obj = self._refresh_icp_sample_cache(
                        frame=self.frames[frame_idx],
                        scale=s.detach(),
                        quat_wxyz=qn.detach(),
                        trans=trans[i].detach(),
                    )
                    cached_pts_obs_by_idx[frame_idx] = obs_sel
                    cached_visible_obj_by_idx[frame_idx] = vis_obj

                frame_loss, dbg_info = self._single_frame_loss(
                    frame=self.frames[frame_idx],
                    scale=s,
                    quat_wxyz=qn,
                    trans=trans[i],
                    prev_trans=None,
                    prev_quat_wxyz=None,
                    return_debug=bool(self.cfg.debug),
                    cached_pts_obs_sel=cached_pts_obs_by_idx[frame_idx],
                    cached_visible_surface_obj=cached_visible_obj_by_idx[frame_idx],
                )
                loss = loss + frame_loss
                if self.cfg.debug and dbg_info is not None:
                    debug_rows.append((int(frame_idx), self.frames[frame_idx], dbg_info))

            loss = loss / max(1, len(indices))
            loss_value = float(loss.detach().cpu().item())
            if loss_value < best_loss:
                best_loss = loss_value
                best_log_scale = log_scale.detach().clone()

            best_scale = float(torch.exp(best_log_scale).detach().cpu().item())
            pbar.set_postfix(best_scale=f"{best_scale:.6f}", best_loss=f"{best_loss:.6f}")

            loss.backward()
            optim.step()

            if self.cfg.debug and len(debug_rows) > 0:
                self._export_debug_image(index=int(it), debug_rows=debug_rows, stage_tag="stage3")

        return float(torch.exp(best_log_scale).detach().cpu().item())

    def _build_pose_results(self, quats_state: list[torch.Tensor], trans_state: list[torch.Tensor]) -> list[dict]:
        results: list[dict] = []
        for frame, q, t in zip(self.frames, quats_state, trans_state):
            qn = normalize_quaternion_wxyz(q.detach())
            R = quat_wxyz_to_rotmat_torch(qn[None, :])[0].detach()
            rot_np = R.cpu().numpy()
            t_np = t.detach().cpu().numpy()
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
        return results

    def _export_all_frame_debug(self, scale: float, quats_state: list[torch.Tensor], trans_state: list[torch.Tensor]) -> None:
        for frame, q, t in zip(self.frames, quats_state, trans_state):
            qn = normalize_quaternion_wxyz(q.detach())
            R = quat_wxyz_to_rotmat_torch(qn[None, :])[0].detach()
            self._export_frame_debug(frame, scale, R, t.detach())

    def _export_frame_debug(self, frame: FrameData, scale: float, R: torch.Tensor, t: torch.Tensor) -> None:
        with torch.no_grad():
            verts_scaled = self.render_verts_obj * float(scale)
            K = torch.as_tensor(frame.K.astype(np.float32), dtype=torch.float32, device=self.device)
            ro = self.renderer.render(
                verts_obj=verts_scaled,
                faces=self.render_faces,
                R=R,
                t=t,
                K=K,
                vertex_color_rgb=self.render_vertex_color,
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
