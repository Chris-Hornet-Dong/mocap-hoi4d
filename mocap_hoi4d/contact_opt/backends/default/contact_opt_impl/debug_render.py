"""Debug and preview rendering mixin for ContactOptimizer.

All visualisation / debug-rendering methods are collected here so that
the main optimizer module stays focused on the optimisation logic.
"""

from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np
import torch

from .contact_utils import compute_vertex_normals, query_sdf
from .geometry import (
    axis_angle_to_rotmat_torch,
    build_smpl_kwargs,
)
from .io_utils import _find_frame_image, load_depth_and_intrinsics


class DebugRenderMixin:
    """Mixin providing all debug / preview rendering methods.

    Must be mixed into a class that has the same instance attributes as
    ``ContactOptimizer`` (smpl_model, obj_canonical_mesh, cfg, etc.).
    """

    # ------------------------------------------------------------------
    # Loss curve plotting
    # ------------------------------------------------------------------

    @staticmethod
    def _plot_loss_curves(
        loss_history: list[dict[str, float]],
        save_path: Path,
        title: str = "Loss Curves",
    ) -> None:
        """Plot per-iteration loss curves and save to *save_path*."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        if not loss_history:
            return

        seen = {}
        for d in loss_history:
            for k in d:
                if k not in seen:
                    seen[k] = True
        keys = list(seen.keys())
        if "tot" in keys:
            keys.remove("tot")
            keys.append("tot")

        n = len(keys)
        if n == 0:
            return

        cols = min(4, n)
        rows = (n + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 3 * rows),
                                  squeeze=False)
        fig.suptitle(title, fontsize=14)

        iters = list(range(len(loss_history)))
        for idx, key in enumerate(keys):
            r, c = divmod(idx, cols)
            ax = axes[r][c]
            vals = [d.get(key, float("nan")) for d in loss_history]
            ax.plot(iters, vals, linewidth=0.8)
            ax.set_title(key, fontsize=10)
            ax.set_xlabel("iter", fontsize=8)
            ax.set_ylabel("loss", fontsize=8)
            ax.tick_params(labelsize=7)
            ax.grid(True, alpha=0.3)

        for idx in range(n, rows * cols):
            r, c = divmod(idx, cols)
            axes[r][c].set_visible(False)

        fig.tight_layout(rect=[0, 0, 1, 0.96])
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(save_path), dpi=150)
        plt.close(fig)
        print(f"[debug] Saved loss curves: {save_path}")

    # ------------------------------------------------------------------
    # Debug / preview rendering
    # ------------------------------------------------------------------

    def _render_debug_iteration(
        self,
        frame_bgr: np.ndarray,
        K: np.ndarray,
        human_verts: torch.Tensor,
        obj_verts: torch.Tensor | None,
        human_pts_t: torch.Tensor | None,
        obj_pts_t: torch.Tensor | None,
        loss_log: dict[str, float],
        iteration: int,
        debug_dir: Path,
        smpl_orient: torch.Tensor | None = None,
        smpl_pose: torch.Tensor | None = None,
        smpl_transl: torch.Tensor | None = None,
        left_hand_pose: torch.Tensor | None = None,
        right_hand_pose: torch.Tensor | None = None,
        out_params: dict | None = None,
        seq_i: int = 0,
        frame_idx: int = -1,
        obj_trans: torch.Tensor | None = None,
        R_obj: torch.Tensor | None = None,
    ) -> None:
        """Render a detailed debug image for a single optimization iteration."""
        h, w = frame_bgr.shape[:2]
        canvas = frame_bgr.copy()

        hv_np = human_verts.detach().cpu().numpy()
        hv_2d = self._project_points_to_image(hv_np, K)

        human_faces_np = np.asarray(self.smpl_model.faces, dtype=np.int32)
        edges = np.vstack([
            human_faces_np[:, [0, 1]],
            human_faces_np[:, [1, 2]],
            human_faces_np[:, [0, 2]],
        ])
        edges = np.unique(np.sort(edges, axis=1), axis=0)
        idx = np.linspace(0, len(edges) - 1, 3000).astype(int)
        for i0, i1 in edges[idx]:
            p0 = hv_2d[i0]
            p1 = hv_2d[i1]
            if p0[0] < -100 or p1[0] < -100:
                continue
            cv2.line(canvas, tuple(p0), tuple(p1), (200, 150, 100), 1, cv2.LINE_AA)

        if obj_verts is not None:
            ov_np = obj_verts.detach().cpu().numpy()
            ov_2d = self._project_points_to_image(ov_np, K)
            obj_faces_np = np.asarray(self.obj_canonical_mesh.faces, dtype=np.int32)
            o_edges = np.vstack([
                obj_faces_np[:, [0, 1]],
                obj_faces_np[:, [1, 2]],
                obj_faces_np[:, [0, 2]],
            ])
            o_edges = np.unique(np.sort(o_edges, axis=1), axis=0)
            idx = np.linspace(0, len(o_edges) - 1, 3000).astype(int)
            for i0, i1 in o_edges[idx]:
                p0 = ov_2d[i0]
                p1 = ov_2d[i1]
                if p0[0] < -100 or p1[0] < -100:
                    continue
                cv2.line(canvas, tuple(p0), tuple(p1), (0, 180, 0), 1, cv2.LINE_AA)

        if human_pts_t is not None:
            hp_np = human_pts_t.detach().cpu().numpy()
            hp_2d = self._project_points_to_image(hp_np, K)
            for pt in hp_2d:
                if pt[0] < -100:
                    continue
                cv2.circle(canvas, tuple(pt), 1, (255, 255, 0), -1)

        if obj_pts_t is not None:
            op_np = obj_pts_t.detach().cpu().numpy()
            op_2d = self._project_points_to_image(op_np, K)
            for pt in op_2d:
                if pt[0] < -100:
                    continue
                cv2.circle(canvas, tuple(pt), 1, (0, 255, 255), -1)

        h_right_idx = self.human_contact_ci.right
        h_left_idx = self.human_contact_ci.left

        if len(h_right_idx) > 0:
            h_right_2d = hv_2d[h_right_idx]
            for pt in h_right_2d:
                if pt[0] >= 0:
                    cv2.circle(canvas, tuple(pt), 3, (0, 0, 255), -1)

        if len(h_left_idx) > 0:
            h_left_2d = hv_2d[h_left_idx]
            for pt in h_left_2d:
                if pt[0] >= 0:
                    cv2.circle(canvas, tuple(pt), 3, (0, 255, 0), -1)

        if obj_verts is not None:
            o_right_idx = self.object_contact_ci.right
            o_left_idx = self.object_contact_ci.left

            if len(o_right_idx) > 0:
                o_right_2d = ov_2d[o_right_idx]
                for pt in o_right_2d:
                    if pt[0] >= 0:
                        cv2.circle(canvas, tuple(pt), 3, (0, 0, 180), -1)

            if len(o_left_idx) > 0:
                o_left_2d = ov_2d[o_left_idx]
                for pt in o_left_2d:
                    if pt[0] >= 0:
                        cv2.circle(canvas, tuple(pt), 3, (0, 180, 0), -1)

            from scipy.spatial.distance import cdist as cdist

            def _draw_contact_lines(h_idx, o_idx, line_color_ok, line_color_far):
                if len(h_idx) == 0 or len(o_idx) == 0:
                    return
                h_pts = hv_np[h_idx]
                o_pts = ov_np[o_idx]
                h_proj = hv_2d[h_idx]
                o_proj = ov_2d[o_idx]
                dists = cdist(h_pts, o_pts)
                nearest_o = dists.argmin(axis=1)
                for i in range(min(len(h_idx), 10)):
                    j = nearest_o[i]
                    pa = h_proj[i]
                    pb = o_proj[j]
                    if pa[0] < -100 or pb[0] < -100:
                        continue
                    d = dists[i, j]
                    color = line_color_ok if d < 0.3 else line_color_far
                    cv2.line(canvas, tuple(pa), tuple(pb), color, 1, cv2.LINE_AA)

            _draw_contact_lines(
                h_right_idx, o_right_idx,
                line_color_ok=(128, 128, 255),
                line_color_far=(255, 255, 255),
            )
            _draw_contact_lines(
                h_left_idx, o_left_idx,
                line_color_ok=(128, 255, 128),
                line_color_far=(255, 255, 255),
            )

        y_off = 20
        cv2.putText(canvas, f"Iter {iteration}", (10, y_off),
                     cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

        y_off += 25
        for k, v in loss_log.items():
            cv2.putText(canvas, f"{k}: {v:.4f}", (10, y_off),
                         cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
            y_off += 18

        lx = 10
        ly = 220
        legend = (
            ("Human mesh", (200, 150, 100)),
            ("Object mesh", (0, 180, 0)),
            ("Human R-hand", (0, 0, 255)),
            ("Human L-hand", (0, 255, 0)),
            ("Object R-contact", (0, 0, 180)),
            ("Object L-contact", (0, 180, 0)),
            ("Depth (human)", (255, 255, 0)),
            ("Depth (object)", (0, 255, 255)),
        )
        for label, color in legend:
            cv2.circle(canvas, (lx, ly), 5, color, -1)
            cv2.putText(canvas, label, (lx + 12, ly + 5),
                         cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1, cv2.LINE_AA)
            ly += 18

        mesh_col = self._render_mesh_column(h, w, K, hv_np, obj_verts)

        mano_col = self._render_mano_replaced_column(
            h, w, K,
            smpl_orient, smpl_pose, smpl_transl,
            left_hand_pose, right_hand_pose,
            out_params, seq_i, frame_idx,
        )

        sdf_col = self._render_sdf_slice_column(
            h, w, K, human_verts, obj_verts,
            obj_trans=obj_trans, R_obj=R_obj,
        )

        sdf_highlight_col = self._render_sdf_highlight_column(
            h, w, K, human_verts, obj_verts,
            obj_trans=obj_trans, R_obj=R_obj,
        )

        combined = np.concatenate(
            [canvas, mesh_col, mano_col, sdf_col, sdf_highlight_col],
            axis=1,
        )

        debug_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(debug_dir / f"iter_{iteration:04d}.png"), combined)

    def _render_mesh_column(
        self,
        h: int,
        w: int,
        K: np.ndarray,
        human_verts_opengl: np.ndarray,
        obj_verts_opengl: torch.Tensor | None,
    ) -> np.ndarray:
        """Render human and object meshes on a dark background using pyrender."""
        try:
            import pyrender
            import trimesh as _trimesh

            focal = 0.5 * (K[0, 0] + K[1, 1])
            cx, cy = K[0, 2], K[1, 2]

            human_faces_np = np.asarray(self.smpl_model.faces, dtype=np.int32)
            human_tm = _trimesh.Trimesh(
                human_verts_opengl.copy(), human_faces_np.copy(), process=False,
            )
            human_mat = pyrender.MetallicRoughnessMaterial(
                metallicFactor=0.0, alphaMode="OPAQUE",
                baseColorFactor=(0.85882353, 0.74117647, 0.65098039, 1.0),
            )
            human_mesh = pyrender.Mesh.from_trimesh(human_tm, material=human_mat)

            scene = pyrender.Scene(
                bg_color=[0.12, 0.12, 0.12, 1.0],
                ambient_light=(0.3, 0.3, 0.3),
            )
            scene.add(human_mesh, "human")

            if obj_verts_opengl is not None:
                ov_np = obj_verts_opengl.detach().cpu().numpy() if isinstance(
                    obj_verts_opengl, torch.Tensor) else obj_verts_opengl
                obj_faces_np = np.asarray(
                    self.obj_canonical_mesh.faces, dtype=np.int32,
                )
                obj_tm = _trimesh.Trimesh(
                    ov_np.copy(), obj_faces_np.copy(), process=False,
                )
                obj_mat = pyrender.MetallicRoughnessMaterial(
                    metallicFactor=0.0, alphaMode="OPAQUE",
                    baseColorFactor=(0.9, 0.75, 0.5, 1.0),
                )
                obj_mesh = pyrender.Mesh.from_trimesh(obj_tm, material=obj_mat)
                scene.add(obj_mesh, "object")

            camera = pyrender.IntrinsicsCamera(
                fx=focal, fy=focal, cx=cx, cy=cy, zfar=1e12,
            )
            scene.add(camera, pose=np.eye(4))

            try:
                import importlib.util as _ilu
                _rpath = (Path(__file__).resolve().parent.parent
                          / "tools" / "renderer.py")
                _spec = _ilu.spec_from_file_location("_renderer_mod", str(_rpath))
                _mod = _ilu.module_from_spec(_spec)
                _spec.loader.exec_module(_mod)
                for node in _mod.create_raymond_lights():
                    scene.add_node(node)
            except Exception:
                light = pyrender.DirectionalLight(color=np.ones(3), intensity=2.0)
                scene.add(light, pose=np.eye(4))

            renderer = pyrender.OffscreenRenderer(
                viewport_width=w, viewport_height=h,
            )
            color, _ = renderer.render(scene, flags=pyrender.RenderFlags.RGBA)
            renderer.delete()

            color_bgr = cv2.cvtColor(color[:, :, :3], cv2.COLOR_RGB2BGR)
            return color_bgr
        except Exception as e:
            fallback = np.full((h, w, 3), 30, dtype=np.uint8)
            cv2.putText(fallback, f"pyrender error: {e}", (10, h // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            return fallback

    def _render_input_contactable(
        self,
        human_verts_opengl: np.ndarray,
        obj_verts_opengl: np.ndarray,
        K: np.ndarray,
        h: int,
        w: int,
        debug_dir: Path,
    ) -> None:
        """Render input contactable regions before optimisation starts."""
        try:
            import pyrender
            import trimesh as _trimesh

            focal = 0.5 * (K[0, 0] + K[1, 1])
            cx, cy = K[0, 2], K[1, 2]

            human_faces_np = np.asarray(self.smpl_model.faces, dtype=np.int32)
            obj_faces_np = np.asarray(
                self.obj_canonical_mesh.faces, dtype=np.int32,
            )

            human_base = np.array([0.75, 0.68, 0.62])
            obj_base = np.array([0.82, 0.72, 0.55])
            left_color = np.array([0.15, 0.35, 1.0])
            right_color = np.array([1.0, 0.2, 0.15])

            def _make_vertex_colors_merged(
                n_verts, base_rgb, left_idx, right_idx,
                left_rgb, right_rgb,
            ):
                colors = np.tile(
                    np.append(base_rgb, 1.0), (n_verts, 1),
                ).astype(np.float64)
                left_set = set(left_idx.tolist()) if left_idx is not None and len(left_idx) > 0 else set()
                right_set = set(right_idx.tolist()) if right_idx is not None and len(right_idx) > 0 else set()
                overlap = left_set & right_set
                left_only = left_set - overlap
                right_only = right_set - overlap
                if left_only:
                    colors[list(left_only), :3] = left_rgb
                if right_only:
                    colors[list(right_only), :3] = right_rgb
                if overlap:
                    colors[list(overlap), :3] = 0.5 * (np.array(left_rgb) + np.array(right_rgb))
                return colors

            def _render_panel(verts, faces, vertex_colors):
                tm = _trimesh.Trimesh(
                    verts.copy(), faces.copy(), process=False,
                    vertex_colors=(vertex_colors * 255).astype(np.uint8),
                )
                mesh = pyrender.Mesh.from_trimesh(tm)
                scene = pyrender.Scene(
                    bg_color=[0.12, 0.12, 0.12, 1.0],
                    ambient_light=(0.3, 0.3, 0.3),
                )
                scene.add(mesh)
                camera = pyrender.IntrinsicsCamera(
                    fx=focal, fy=focal, cx=cx, cy=cy, zfar=1e12,
                )
                scene.add(camera, pose=np.eye(4))
                try:
                    import importlib.util as _ilu
                    _rpath = (Path(__file__).resolve().parent.parent
                              / "tools" / "renderer.py")
                    _spec = _ilu.spec_from_file_location(
                        "_renderer_mod", str(_rpath))
                    _mod = _ilu.module_from_spec(_spec)
                    _spec.loader.exec_module(_mod)
                    for node in _mod.create_raymond_lights():
                        scene.add_node(node)
                except Exception:
                    light = pyrender.DirectionalLight(
                        color=np.ones(3), intensity=2.0)
                    scene.add(light, pose=np.eye(4))
                renderer = pyrender.OffscreenRenderer(
                    viewport_width=w, viewport_height=h,
                )
                color, _ = renderer.render(
                    scene, flags=pyrender.RenderFlags.RGBA)
                renderer.delete()
                return cv2.cvtColor(color[:, :, :3], cv2.COLOR_RGB2BGR)

            n_hv = human_verts_opengl.shape[0]
            n_ov = obj_verts_opengl.shape[0]

            panel_human = _render_panel(
                human_verts_opengl, human_faces_np,
                _make_vertex_colors_merged(
                    n_hv, human_base,
                    self.human_contact_ci.left,
                    self.human_contact_ci.right,
                    left_color, right_color,
                ),
            )
            panel_obj = _render_panel(
                obj_verts_opengl, obj_faces_np,
                _make_vertex_colors_merged(
                    n_ov, obj_base,
                    self.object_contact_ci.left,
                    self.object_contact_ci.right,
                    left_color, right_color,
                ),
            )

            cv2.putText(panel_human, "Human contactable: Left(blue) Right(red)",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(panel_obj, "Object contactable: Left(blue) Right(red)",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (255, 255, 255), 2, cv2.LINE_AA)

            combined = np.concatenate([panel_human, panel_obj], axis=0)

            debug_dir.mkdir(parents=True, exist_ok=True)
            out_path = debug_dir / "frame0_input_contactable.png"
            cv2.imwrite(str(out_path), combined)
            print(f"[debug] Saved input contactable visualisation: {out_path}")

        except Exception as e:
            print(f"[debug] Failed to render input contactable visualisation: {e}")

    def _render_locked_contact_debug(
        self,
        human_verts_opengl: np.ndarray,
        obj_verts_opengl: np.ndarray,
        frame0_lock_left: dict | None,
        frame0_lock_right: dict | None,
        K: np.ndarray,
        h: int,
        w: int,
        debug_dir: Path,
    ) -> None:
        """Render locked contact area visualisation after frame-0 optimisation."""
        try:
            import pyrender
            import trimesh as _trimesh

            focal = 0.5 * (K[0, 0] + K[1, 1])
            cx, cy = K[0, 2], K[1, 2]

            human_faces_np = np.asarray(self.smpl_model.faces, dtype=np.int32)
            obj_faces_np = np.asarray(
                self.obj_canonical_mesh.faces, dtype=np.int32,
            )

            human_base = np.array([0.75, 0.68, 0.62])
            obj_base = np.array([0.82, 0.72, 0.55])
            left_color = np.array([0.15, 0.35, 1.0])
            right_color = np.array([1.0, 0.2, 0.15])

            def _make_vertex_colors_merged(
                n_verts, base_rgb, left_idx, right_idx,
                left_rgb, right_rgb,
            ):
                """Assign left=blue, right=red; overlap gets average."""
                colors = np.tile(
                    np.append(base_rgb, 1.0), (n_verts, 1),
                ).astype(np.float64)
                left_set = set(left_idx.tolist()) if left_idx is not None and len(left_idx) > 0 else set()
                right_set = set(right_idx.tolist()) if right_idx is not None and len(right_idx) > 0 else set()
                overlap = left_set & right_set
                left_only = left_set - overlap
                right_only = right_set - overlap
                if left_only:
                    colors[list(left_only), :3] = left_rgb
                if right_only:
                    colors[list(right_only), :3] = right_rgb
                if overlap:
                    colors[list(overlap), :3] = 0.5 * (np.array(left_rgb) + np.array(right_rgb))
                return colors

            def _render_panel(verts, faces, vertex_colors):
                tm = _trimesh.Trimesh(
                    verts.copy(), faces.copy(), process=False,
                    vertex_colors=(vertex_colors * 255).astype(np.uint8),
                )
                mesh = pyrender.Mesh.from_trimesh(tm)
                scene = pyrender.Scene(
                    bg_color=[0.12, 0.12, 0.12, 1.0],
                    ambient_light=(0.3, 0.3, 0.3),
                )
                scene.add(mesh)
                camera = pyrender.IntrinsicsCamera(
                    fx=focal, fy=focal, cx=cx, cy=cy, zfar=1e12,
                )
                scene.add(camera, pose=np.eye(4))
                try:
                    import importlib.util as _ilu
                    _rpath = (Path(__file__).resolve().parent.parent
                              / "tools" / "renderer.py")
                    _spec = _ilu.spec_from_file_location(
                        "_renderer_mod", str(_rpath))
                    _mod = _ilu.module_from_spec(_spec)
                    _spec.loader.exec_module(_mod)
                    for node in _mod.create_raymond_lights():
                        scene.add_node(node)
                except Exception:
                    light = pyrender.DirectionalLight(
                        color=np.ones(3), intensity=2.0)
                    scene.add(light, pose=np.eye(4))
                renderer = pyrender.OffscreenRenderer(
                    viewport_width=w, viewport_height=h,
                )
                color, _ = renderer.render(
                    scene, flags=pyrender.RenderFlags.RGBA)
                renderer.delete()
                return cv2.cvtColor(color[:, :, :3], cv2.COLOR_RGB2BGR)

            n_hv = human_verts_opengl.shape[0]
            n_ov = obj_verts_opengl.shape[0]

            h_left_idx = (frame0_lock_left["human_idx"].cpu().numpy()
                          if frame0_lock_left is not None else None)
            h_right_idx = (frame0_lock_right["human_idx"].cpu().numpy()
                           if frame0_lock_right is not None else None)
            o_left_idx = (frame0_lock_left["obj_idx"].cpu().numpy()
                          if frame0_lock_left is not None else None)
            o_right_idx = (frame0_lock_right["obj_idx"].cpu().numpy()
                           if frame0_lock_right is not None else None)

            panel_human = _render_panel(
                human_verts_opengl, human_faces_np,
                _make_vertex_colors_merged(
                    n_hv, human_base, h_left_idx, h_right_idx,
                    left_color, right_color,
                ),
            )
            panel_obj = _render_panel(
                obj_verts_opengl, obj_faces_np,
                _make_vertex_colors_merged(
                    n_ov, obj_base, o_left_idx, o_right_idx,
                    left_color, right_color,
                ),
            )

            def _put_label(img, text):
                cv2.putText(img, text, (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                            (255, 255, 255), 2, cv2.LINE_AA)
                return img

            _put_label(panel_human, "Human contact: Left(blue) Right(red)")
            _put_label(panel_obj, "Object contact: Left(blue) Right(red)")

            combined = np.concatenate([panel_human, panel_obj], axis=1)

            debug_dir.mkdir(parents=True, exist_ok=True)
            out_path = debug_dir / "frame0_locked_contact.png"
            cv2.imwrite(str(out_path), combined)
            print(f"[debug] Saved locked contact visualisation: {out_path}")

        except Exception as e:
            print(f"[debug] Failed to render locked contact visualisation: {e}")

    def _render_mano_replaced_column(
        self,
        h: int,
        w: int,
        K: np.ndarray,
        smpl_orient: torch.Tensor | None,
        smpl_pose: torch.Tensor | None,
        smpl_transl: torch.Tensor | None,
        left_hand_pose: torch.Tensor | None,
        right_hand_pose: torch.Tensor | None,
        out_params: dict | None,
        seq_i: int,
        frame_idx: int,
    ) -> np.ndarray:
        """Render human mesh with MANO hand/wrist params replacing SMPLX."""
        cfg = self.cfg
        if (smpl_orient is None or smpl_pose is None or smpl_transl is None
                or out_params is None
                or not hasattr(self, '_mano_hand_pose_left')
                or self._mano_hand_pose_left is None):
            fallback = np.full((h, w, 3), 30, dtype=np.uint8)
            cv2.putText(fallback, "No MANO data", (10, h // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            return fallback

        try:
            body_pose_m = smpl_pose.detach().clone()

            left_wrist_start = 19 * 3
            right_wrist_start = 20 * 3

            lhp = left_hand_pose.detach().clone() if left_hand_pose is not None else None
            rhp = right_hand_pose.detach().clone() if right_hand_pose is not None else None

            if frame_idx in self._mano_hand_pose_left:
                lhp = self._mano_hand_pose_left[frame_idx].unsqueeze(0)
            if (self._mano_hand_pose_right is not None
                    and frame_idx in self._mano_hand_pose_right):
                rhp = self._mano_hand_pose_right[frame_idx].unsqueeze(0)

            smpl_parents = self.smpl_model.parents
            Rx180 = torch.tensor(
                [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]],
                device=self.device, dtype=torch.float32,
            )

            if (self._mano_global_orient_left is not None
                    and frame_idx in self._mano_global_orient_left):
                R_mano_l = axis_angle_to_rotmat_torch(
                    self._mano_global_orient_left[frame_idx])
                R_mano_l = Rx180 @ R_mano_l
                R_elbow_l = self._compute_parent_global_rotation(
                    smpl_orient[0], body_pose_m[0], smpl_parents, side="left")
                R_local_l = R_elbow_l.T @ R_mano_l
                aa_l = self._rotmat_to_aa_torch(R_local_l)
                body_pose_m[0, left_wrist_start:left_wrist_start + 3] = aa_l

            if (self._mano_global_orient_right is not None
                    and frame_idx in self._mano_global_orient_right):
                R_mano_r = axis_angle_to_rotmat_torch(
                    self._mano_global_orient_right[frame_idx])
                R_mano_r = Rx180 @ R_mano_r
                R_elbow_r = self._compute_parent_global_rotation(
                    smpl_orient[0], body_pose_m[0], smpl_parents, side="right")
                R_local_r = R_elbow_r.T @ R_mano_r
                aa_r = self._rotmat_to_aa_torch(R_local_r)
                body_pose_m[0, right_wrist_start:right_wrist_start + 3] = aa_r

            kw = build_smpl_kwargs(
                out_params, seq_i, cfg.smpl_model_type,
                self.smpl_model, cfg.device,
            )
            kw["transl"] = smpl_transl.detach()
            kw["global_orient"] = smpl_orient.detach()
            kw["body_pose"] = body_pose_m
            if lhp is not None:
                kw["left_hand_pose"] = lhp
            if rhp is not None:
                kw["right_hand_pose"] = rhp

            smpl_out_m = self.smpl_model(**kw)
            mano_verts = smpl_out_m.vertices[0].detach().cpu().numpy()

            return self._render_mesh_column(h, w, K, mano_verts, None)

        except Exception as e:
            fallback = np.full((h, w, 3), 30, dtype=np.uint8)
            cv2.putText(fallback, f"MANO err: {e}", (10, h // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
            return fallback

    def _render_normals_column(
        self,
        h: int,
        w: int,
        K: np.ndarray,
        human_verts: torch.Tensor,
        obj_verts: torch.Tensor | None,
        which: str = "human",
    ) -> np.ndarray:
        """Render a mesh with vertex-normal arrows for contact / hand regions."""
        canvas = np.full((h, w, 3), 30, dtype=np.uint8)

        hv_np = human_verts.detach().cpu().numpy()
        human_faces_t = torch.as_tensor(
            np.asarray(self.smpl_model.faces, dtype=np.int64),
            device=human_verts.device, dtype=torch.long,
        )

        if which == "human":
            hv_2d = self._project_points_to_image(hv_np, K)
            human_faces_np = np.asarray(self.smpl_model.faces, dtype=np.int32)
            edges = np.vstack([
                human_faces_np[:, [0, 1]],
                human_faces_np[:, [1, 2]],
                human_faces_np[:, [0, 2]],
            ])
            edges = np.unique(np.sort(edges, axis=1), axis=0)
            idx = np.linspace(0, len(edges) - 1, min(3000, len(edges))).astype(int)
            for i0, i1 in edges[idx]:
                p0, p1 = hv_2d[i0], hv_2d[i1]
                if p0[0] < -100 or p1[0] < -100:
                    continue
                cv2.line(canvas, tuple(p0), tuple(p1), (120, 100, 80), 1, cv2.LINE_AA)

            vnormals = compute_vertex_normals(human_verts, human_faces_t)
            vnormals_np = vnormals.detach().cpu().numpy()

            normal_scale = 0.03
            groups = []
            if len(self.human_contact_ci.right) > 0:
                groups.append((self.human_contact_ci.right, (0, 0, 255), "R-contact"))
            if len(self.human_contact_ci.left) > 0:
                groups.append((self.human_contact_ci.left, (0, 255, 0), "L-contact"))
            if self._left_hand_vert_idx is not None:
                lh = self._left_hand_vert_idx.cpu().numpy()
                groups.append((lh, (255, 200, 0), "L-hand"))
            if self._right_hand_vert_idx is not None:
                rh = self._right_hand_vert_idx.cpu().numpy()
                groups.append((rh, (0, 200, 255), "R-hand"))

            for vert_idx, color, _label in groups:
                pts = hv_np[vert_idx]
                nrm = vnormals_np[vert_idx]
                tips = pts + nrm * normal_scale
                pts_2d = self._project_points_to_image(pts, K)
                tips_2d = self._project_points_to_image(tips, K)
                n_draw = min(len(vert_idx), 200)
                step = max(1, len(vert_idx) // n_draw)
                for i in range(0, len(vert_idx), step):
                    p, t = pts_2d[i], tips_2d[i]
                    if p[0] < -100 or t[0] < -100:
                        continue
                    cv2.arrowedLine(canvas, tuple(p), tuple(t), color, 1,
                                    cv2.LINE_AA, tipLength=0.3)

            ly = 15
            for _, color, label in groups:
                cv2.putText(canvas, label, (5, ly),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1, cv2.LINE_AA)
                ly += 16
            cv2.putText(canvas, "Human normals", (5, ly),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1, cv2.LINE_AA)

        elif which == "object" and obj_verts is not None:
            ov_np = obj_verts.detach().cpu().numpy()
            ov_2d = self._project_points_to_image(ov_np, K)
            obj_faces_np = np.asarray(self.obj_canonical_mesh.faces, dtype=np.int32)
            o_edges = np.vstack([
                obj_faces_np[:, [0, 1]],
                obj_faces_np[:, [1, 2]],
                obj_faces_np[:, [0, 2]],
            ])
            o_edges = np.unique(np.sort(o_edges, axis=1), axis=0)
            idx = np.linspace(0, len(o_edges) - 1, min(3000, len(o_edges))).astype(int)
            for i0, i1 in o_edges[idx]:
                p0, p1 = ov_2d[i0], ov_2d[i1]
                if p0[0] < -100 or p1[0] < -100:
                    continue
                cv2.line(canvas, tuple(p0), tuple(p1), (0, 120, 0), 1, cv2.LINE_AA)

            vnormals = compute_vertex_normals(obj_verts, self.obj_faces)
            vnormals_np = vnormals.detach().cpu().numpy()

            normal_scale = 0.02
            groups = []
            if len(self.object_contact_ci.right) > 0:
                groups.append((self.object_contact_ci.right, (0, 0, 255), "R-contact"))
            if len(self.object_contact_ci.left) > 0:
                groups.append((self.object_contact_ci.left, (0, 255, 0), "L-contact"))
            all_idx = np.arange(len(ov_np))
            groups.append((all_idx, (180, 180, 180), "surface"))

            for vert_idx, color, _label in groups:
                pts = ov_np[vert_idx]
                nrm = vnormals_np[vert_idx]
                tips = pts + nrm * normal_scale
                pts_2d = self._project_points_to_image(pts, K)
                tips_2d = self._project_points_to_image(tips, K)
                n_draw = min(len(vert_idx), 300)
                step = max(1, len(vert_idx) // n_draw)
                for i in range(0, len(vert_idx), step):
                    p, t = pts_2d[i], tips_2d[i]
                    if p[0] < -100 or t[0] < -100:
                        continue
                    cv2.arrowedLine(canvas, tuple(p), tuple(t), color, 1,
                                    cv2.LINE_AA, tipLength=0.3)

            ly = 15
            for _, color, label in groups:
                cv2.putText(canvas, label, (5, ly),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1, cv2.LINE_AA)
                ly += 16
            cv2.putText(canvas, "Object normals", (5, ly),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1, cv2.LINE_AA)

        return canvas

    def _render_sdf_slice_column(
        self,
        h: int,
        w: int,
        K: np.ndarray,
        human_verts: torch.Tensor,
        obj_verts: torch.Tensor | None,
        obj_trans: torch.Tensor | None = None,
        R_obj: torch.Tensor | None = None,
    ) -> np.ndarray:
        """Render the SDF field as a colour-coded cross-section."""
        from .contact_utils import query_sdf

        canvas = np.full((h, w, 3), 30, dtype=np.uint8)

        if obj_verts is None or obj_trans is None or R_obj is None:
            cv2.putText(canvas, "No SDF data", (10, h // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            return canvas

        try:
            device = human_verts.device
            sdf_grid = self._sdf_grid
            origin = self._sdf_origin
            scale = self._sdf_scale

            can_verts = torch.as_tensor(
                self.obj_canonical_verts, device=device, dtype=torch.float32,
            )
            centroid = can_verts.mean(dim=0)

            res = 128
            xs = torch.linspace(origin[0].item(), (origin[0] + scale[0]).item(), res, device=device)
            ys = torch.linspace(origin[1].item(), (origin[1] + scale[1]).item(), res, device=device)
            gx, gy = torch.meshgrid(xs, ys, indexing="ij")
            gz = torch.full_like(gx, centroid[2].item())
            slice_pts = torch.stack([gx, gy, gz], dim=-1).reshape(-1, 3)

            sdf_vals = query_sdf(slice_pts, sdf_grid, origin, scale)
            sdf_2d = sdf_vals.reshape(res, res).cpu().numpy()

            max_abs = max(np.abs(sdf_2d).max(), 1e-6)
            normed = np.clip(sdf_2d / max_abs, -1, 1)

            sdf_img_bgr = np.zeros((res, res, 3), dtype=np.uint8)
            neg_mask = normed < 0
            pos_mask = normed > 0
            intensity_neg = np.abs(normed[neg_mask])
            sdf_img_bgr[neg_mask, 2] = 255
            sdf_img_bgr[neg_mask, 1] = (255 * (1 - intensity_neg)).astype(np.uint8)
            sdf_img_bgr[neg_mask, 0] = (255 * (1 - intensity_neg)).astype(np.uint8)
            intensity_pos = normed[pos_mask]
            sdf_img_bgr[pos_mask, 0] = 255
            sdf_img_bgr[pos_mask, 1] = (255 * (1 - intensity_pos)).astype(np.uint8)
            sdf_img_bgr[pos_mask, 2] = (255 * (1 - intensity_pos)).astype(np.uint8)
            zero_mask = normed == 0
            sdf_img_bgr[zero_mask] = 255

            sdf_img_bgr = sdf_img_bgr.transpose(1, 0, 2)
            sdf_img_bgr = sdf_img_bgr[::-1].copy()

            display_size = min(h, w) - 40
            sdf_display = cv2.resize(sdf_img_bgr, (display_size, display_size),
                                     interpolation=cv2.INTER_NEAREST)

            y0 = (h - display_size) // 2
            x0 = (w - display_size) // 2
            canvas[y0:y0+display_size, x0:x0+display_size] = sdf_display

            cv2.putText(canvas, "SDF slice (XY at centroid Z)", (5, 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(canvas, f"range: [{sdf_2d.min():.4f}, {sdf_2d.max():.4f}]",
                        (5, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.3, (200, 200, 200), 1, cv2.LINE_AA)
            cv2.putText(canvas, "RED=inside  BLUE=outside", (5, h - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.3, (200, 200, 200), 1, cv2.LINE_AA)

        except Exception as e:
            cv2.putText(canvas, f"SDF err: {e}", (10, h // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)

        return canvas

    def _render_sdf_highlight_column(
        self,
        h: int,
        w: int,
        K: np.ndarray,
        human_verts: torch.Tensor,
        obj_verts: torch.Tensor | None,
        obj_trans: torch.Tensor | None = None,
        R_obj: torch.Tensor | None = None,
    ) -> np.ndarray:
        """Render human mesh with SDF-responsive vertices highlighted."""
        canvas = np.full((h, w, 3), 30, dtype=np.uint8)

        if obj_trans is None or R_obj is None:
            cv2.putText(canvas, "No SDF data", (10, h // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            return canvas

        try:
            device = human_verts.device
            hv_np = human_verts.detach().cpu().numpy()
            hv_2d = self._project_points_to_image(hv_np, K)

            human_faces_np = np.asarray(self.smpl_model.faces, dtype=np.int32)
            edges = np.vstack([
                human_faces_np[:, [0, 1]],
                human_faces_np[:, [1, 2]],
                human_faces_np[:, [0, 2]],
            ])
            edges = np.unique(np.sort(edges, axis=1), axis=0)
            idx = np.linspace(0, len(edges) - 1, min(3000, len(edges))).astype(int)
            for i0, i1 in edges[idx]:
                p0, p1 = hv_2d[i0], hv_2d[i1]
                if p0[0] < -100 or p1[0] < -100:
                    continue
                cv2.line(canvas, tuple(p0), tuple(p1), (80, 80, 80), 1, cv2.LINE_AA)

            if obj_verts is not None:
                ov_np = obj_verts.detach().cpu().numpy()
                ov_2d = self._project_points_to_image(ov_np, K)
                obj_faces_np = np.asarray(self.obj_canonical_mesh.faces, dtype=np.int32)
                o_edges = np.vstack([
                    obj_faces_np[:, [0, 1]],
                    obj_faces_np[:, [1, 2]],
                    obj_faces_np[:, [0, 2]],
                ])
                o_edges = np.unique(np.sort(o_edges, axis=1), axis=0)
                oidx = np.linspace(0, len(o_edges) - 1, min(3000, len(o_edges))).astype(int)
                for i0, i1 in o_edges[oidx]:
                    p0, p1 = ov_2d[i0], ov_2d[i1]
                    if p0[0] < -100 or p1[0] < -100:
                        continue
                    cv2.line(canvas, tuple(p0), tuple(p1), (0, 120, 0), 1, cv2.LINE_AA)

            # human_verts and obj_trans are both in OpenGL space
            human_in_obj = (human_verts - obj_trans) @ R_obj
            sdf_vals = query_sdf(
                human_in_obj, self._sdf_grid,
                self._sdf_origin, self._sdf_scale,
            )

            margin = 0.005
            inside_mask = (sdf_vals < 0).cpu().numpy()
            margin_mask = ((sdf_vals >= 0) & (sdf_vals < margin)).cpu().numpy()
            sdf_np = sdf_vals.cpu().numpy()

            n_inside = inside_mask.sum()
            n_margin = margin_mask.sum()

            margin_indices = np.where(margin_mask)[0]
            for vi in margin_indices:
                pt = hv_2d[vi]
                if pt[0] < -100:
                    continue
                cv2.circle(canvas, tuple(pt), 2, (0, 200, 255), -1)

            inside_indices = np.where(inside_mask)[0]
            for vi in inside_indices:
                pt = hv_2d[vi]
                if pt[0] < -100:
                    continue
                depth = -sdf_np[vi]
                intensity = min(1.0, depth / 0.05)
                r_val = int(128 + 127 * intensity)
                cv2.circle(canvas, tuple(pt), 3, (0, 0, r_val), -1)

            ly = 15
            cv2.circle(canvas, (8, ly - 3), 4, (0, 0, 255), -1)
            cv2.putText(canvas, f"Inside (SDF<0): {n_inside}", (18, ly),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 255), 1, cv2.LINE_AA)
            ly += 16
            cv2.circle(canvas, (8, ly - 3), 3, (0, 200, 255), -1)
            cv2.putText(canvas, f"Margin (0<SDF<{margin}): {n_margin}", (18, ly),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 200, 255), 1, cv2.LINE_AA)
            ly += 16

            if self._left_hand_vert_idx is not None:
                lh = self._left_hand_vert_idx.cpu().numpy()
                rh = self._right_hand_vert_idx.cpu().numpy()
                lh_inside = inside_mask[lh].sum()
                rh_inside = inside_mask[rh].sum()
                cv2.putText(canvas, f"L-hand inside: {lh_inside}/{len(lh)}", (5, ly),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 255, 0), 1, cv2.LINE_AA)
                ly += 14
                cv2.putText(canvas, f"R-hand inside: {rh_inside}/{len(rh)}", (5, ly),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 200, 255), 1, cv2.LINE_AA)
                ly += 14

            cv2.putText(canvas, "SDF highlight", (5, ly),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1, cv2.LINE_AA)

        except Exception as e:
            cv2.putText(canvas, f"SDF hl err: {e}", (10, h // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)

        return canvas

    @staticmethod
    def _compute_parent_global_rotation(
        global_orient: torch.Tensor,
        body_pose: torch.Tensor,
        parents: torch.Tensor,
        side: str = "left",
    ) -> torch.Tensor:
        """Compute the *parent's* global rotation for the wrist joint."""
        R_root = axis_angle_to_rotmat_torch(global_orient)
        joint_rotmats = {0: R_root}
        for j in range(1, 22):
            aa_j = body_pose[(j - 1) * 3 : j * 3]
            joint_rotmats[j] = axis_angle_to_rotmat_torch(aa_j)

        wrist_joint = 20 if side == "left" else 21
        chain = []
        j = wrist_joint
        while j >= 0:
            chain.append(j)
            j = int(parents[j].item()) if j > 0 else -1
        chain.reverse()

        R_global = joint_rotmats[chain[0]]
        for j in chain[1:-1]:
            R_global = R_global @ joint_rotmats[j]
        return R_global

    @staticmethod
    def _rotmat_to_aa_torch(R: torch.Tensor) -> torch.Tensor:
        """Convert a 3x3 rotation matrix to axis-angle (3,) tensor."""
        cos_angle = (R.trace() - 1.0) / 2.0
        cos_angle = cos_angle.clamp(-1.0, 1.0)
        angle = torch.acos(cos_angle)
        if angle.abs() < 1e-6:
            return torch.zeros(3, device=R.device, dtype=R.dtype)
        axis = torch.stack([
            R[2, 1] - R[1, 2],
            R[0, 2] - R[2, 0],
            R[1, 0] - R[0, 1],
        ]) / (2.0 * torch.sin(angle))
        return axis * angle

    def _render_frame_preview(
        self,
        out_params: dict[str, np.ndarray],
        seq_i: int,
        frame_idx: int,
        obj_poses: list[np.ndarray],
        preview_dir: Path,
    ) -> None:
        """Render a single frame preview with both SMPL and object meshes."""
        try:
            import pyrender
            import trimesh as _trimesh

            frame_path = _find_frame_image(self._frames_dir, frame_idx)
            if frame_path is None:
                return
            frame_bgr = cv2.imread(str(frame_path))
            if frame_bgr is None:
                return

            h, w = frame_bgr.shape[:2]
            image = frame_bgr.astype(np.float32) / 255.0

            _, K = load_depth_and_intrinsics(self.depth_map[frame_idx])
            focal = 0.5 * (K[0, 0] + K[1, 1])
            cx, cy = K[0, 2], K[1, 2]

            with torch.no_grad():
                kw = build_smpl_kwargs(
                    out_params, seq_i, self.cfg.smpl_model_type,
                    self.smpl_model, self.cfg.device,
                )
                human_verts = self.smpl_model(**kw).vertices[0].cpu().numpy()

            human_faces = np.asarray(self.smpl_model.faces, dtype=np.int32)

            human_tm = _trimesh.Trimesh(human_verts.copy(), human_faces.copy(), process=False)

            human_mat = pyrender.MetallicRoughnessMaterial(
                metallicFactor=0.0, alphaMode="OPAQUE",
                baseColorFactor=(0.85882353, 0.74117647, 0.65098039, 1.0),
            )
            human_mesh = pyrender.Mesh.from_trimesh(human_tm, material=human_mat)

            scene = pyrender.Scene(
                bg_color=[0, 0, 0, 0.0],
                ambient_light=(0.3, 0.3, 0.3),
            )
            scene.add(human_mesh, "human")

            obj_map_idx = self.obj_frame_id_to_idx.get(frame_idx)
            if obj_map_idx is not None:
                obj_tm = self.obj_canonical_mesh.copy()
                obj_tm.apply_transform(obj_poses[obj_map_idx])
                # obj_pose is already OpenGL — vertices are in OpenGL space directly

                obj_mat = pyrender.MetallicRoughnessMaterial(
                    metallicFactor=0.0, alphaMode="OPAQUE",
                    baseColorFactor=(0.9, 0.75, 0.5, 1.0),
                )
                obj_mesh = pyrender.Mesh.from_trimesh(obj_tm, material=obj_mat)
                scene.add(obj_mesh, "object")

            camera = pyrender.IntrinsicsCamera(
                fx=focal, fy=focal, cx=cx, cy=cy, zfar=1e12,
            )
            scene.add(camera, pose=np.eye(4))

            try:
                import importlib.util as _ilu
                _rpath = Path(__file__).resolve().parent.parent / "tools" / "renderer.py"
                _spec = _ilu.spec_from_file_location("_renderer_mod", str(_rpath))
                _mod = _ilu.module_from_spec(_spec)
                _spec.loader.exec_module(_mod)
                for node in _mod.create_raymond_lights():
                    scene.add_node(node)
            except Exception:
                light = pyrender.DirectionalLight(color=np.ones(3), intensity=2.0)
                scene.add(light, pose=np.eye(4))

            renderer = pyrender.OffscreenRenderer(
                viewport_width=w, viewport_height=h,
            )
            color, _ = renderer.render(scene, flags=pyrender.RenderFlags.RGBA)
            renderer.delete()

            color = color.astype(np.float32) / 255.0
            valid_mask = color[:, :, 3:4]
            output_img = color[:, :, :3] * valid_mask + (1 - valid_mask) * image
            blended = np.clip(output_img * 255.0, 0, 255).astype(np.uint8)

            preview_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(
                str(preview_dir / f"frame_{frame_idx:06d}.png"), blended,
            )
        except Exception as e:
            print(f"  [preview] pyrender failed for frame {frame_idx}: {e}")

    # ------------------------------------------------------------------
    # Report video (frame-0 only): records the entire optimisation process
    # ------------------------------------------------------------------

    # Human-readable loss name mapping
    _LOSS_READABLE_NAMES: dict[str, str] = {
        # Main stage
        "dH": "Human Depth (Chamfer)",
        "dO": "Object Depth (Chamfer)",
        "con": "Contact Attraction",
        "pen": "Body Penetration",
        "hPen": "Hand SDF Penetration",
        "oReg": "Object Pose Regularization",
        "oTmp": "Object Translation Smoothness",
        "oRTmp": "Object Rotation Smoothness",
        "sR_": "Body Pose Regularization",
        "goR": "Global Orientation Regularization",
        "trR": "Translation Regularization",
        "hR_": "Hand Pose Regularization",
        "hPCA": "Hand PCA Subspace Prior",
        "hKP": "Hand 2D Keypoint Reprojection",
        "hMANO": "MANO Hand Pose Prior",
        "hWrst": "MANO Wrist Orientation Prior",
        "sTmp": "SMPL Translation Smoothness",
        "soTmp": "SMPL Orientation Smoothness",
        "spTmp": "SMPL Pose Smoothness",
        "hdTmp": "Head/Neck/Spine Smoothness",
        "lhTmp": "Left Hand Smoothness",
        "rhTmp": "Right Hand Smoothness",
        "lhF0": "Left Hand Frame-0 Prior",
        "rhF0": "Right Hand Frame-0 Prior",
        "lcL": "Locked Contact (Left)",
        "lcR": "Locked Contact (Right)",
        "cTmpL": "Contact Temporal (Left)",
        "cTmpR": "Contact Temporal (Right)",
        "tot": "Total Loss",
        # Refinement stage
        "rCon": "Refinement: SDF Contact",
        "rCov": "Refinement: Contact Coverage",
        "rPen": "Refinement: Hand Penetration",
        "rPCA": "Refinement: PCA Prior",
        "rWst": "Refinement: Wrist Regularization",
        "rNC": "Refinement: Non-Contact Repulsion",
        "rKP": "Refinement: Hand 2D Keypoint",
        "rMANO": "Refinement: MANO Hand Prior",
        "rWrst": "Refinement: MANO Wrist Prior",
        "rTot": "Refinement: Total Loss",
    }

    def _render_report_video_frame(
        self,
        h: int,
        w: int,
        K: np.ndarray,
        human_verts: torch.Tensor,
        obj_verts: torch.Tensor | None,
        loss_log: dict[str, float],
        iteration: int,
        stage: str,
        obj_trans: torch.Tensor | None = None,
        R_obj: torch.Tensor | None = None,
    ) -> np.ndarray:
        """Render one frame for the report video: mesh column + SDF highlight column.

        Returns a BGR image of shape (h, w*2, 3).
        """
        hv_np = human_verts.detach().cpu().numpy()

        mesh_col = self._render_mesh_column(h, w, K, hv_np, obj_verts)
        sdf_col = self._render_sdf_highlight_column(
            h, w, K, human_verts, obj_verts,
            obj_trans=obj_trans, R_obj=R_obj,
        )

        combined = np.concatenate([mesh_col, sdf_col], axis=1)

        # Overlay iteration label only
        cv2.putText(
            combined, f"Iter {iteration}", (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA,
        )

        return combined

    @staticmethod
    def _encode_report_video(
        frames: list[np.ndarray],
        output_path: Path,
        fps: int = 10,
    ) -> None:
        """Encode a list of BGR frames into an mp4 video via ffmpeg (libx264, yuv420p)."""
        import subprocess
        import tempfile

        if not frames:
            return
        h, w = frames[0].shape[:2]
        # Ensure even dimensions for yuv420p
        h_even, w_even = h & ~1, w & ~1
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        cmd = [
            "ffmpeg", "-y",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-pix_fmt", "bgr24",
            "-s", f"{w_even}x{h_even}",
            "-r", str(fps),
            "-i", "pipe:0",
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-crf", "18",
            "-preset", "fast",
            str(output_path),
        ]
        raw = b"".join(f[:h_even, :w_even].tobytes() for f in frames)
        proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
        )
        _, stderr = proc.communicate(input=raw)
        if proc.returncode != 0:
            print(f"[report] ffmpeg failed (rc={proc.returncode}): {stderr.decode(errors='replace')}")
        else:
            print(f"[report] Saved frame-0 report video ({len(frames)} frames): {output_path}")
