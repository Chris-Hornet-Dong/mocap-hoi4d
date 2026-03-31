"""Joint optimizer for SMPL human parameters and object poses with contact
and penetration constraints.

Given pre-aligned SMPL parameters and pre-aligned object poses (4x4 txt from
FoundationPose), jointly refine them so that:
  1. Both still match the observed depths and masks.
  2. The contactable regions of human and object stay close (contact loss).
  3. The two meshes do not interpenetrate (penetration loss).
  4. Temporal smoothness is maintained.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import smplx
import torch
from tqdm import trange

from .config import ContactOptConfig
from .contact_utils import (
    ContactIndices,
    build_object_sdf_grid,
    build_vertex_face_adjacency,
    compute_vertex_normals,
    contact_coverage_loss,
    contact_loss,
    extract_contact_vertex_indices,
    hand_penetration_loss,
    non_contact_repulsion_loss,
    penetration_loss,
    query_sdf,
    sdf_contact_loss,
    sdf_penetration_loss,
    simplify_object_mesh,
)
from .debug_render import DebugRenderMixin
from .geometry import (
    axis_angle_to_rotmat_torch,
    build_smpl_kwargs,
    hand_keypoint_loss,
    rotmat_to_axis_angle,
)
from .io_utils import (
    _find_frame_image,
    depth_mask_to_points,
    load_depth_and_intrinsics,
    load_object_poses,
    load_smpl_params,
    scan_dir,
)


# ---------------------------------------------------------------------------
# Main optimizer class
# ---------------------------------------------------------------------------

class ContactOptimizer(DebugRenderMixin):

    def __init__(self, cfg: ContactOptConfig) -> None:
        self.cfg = cfg
        self.device = cfg.device

        # Build SMPL model
        self.smpl_model = smplx.create(
            model_path=cfg.smpl_model_path,
            model_type=cfg.smpl_model_type,
            gender=cfg.gender,
            ext=cfg.model_ext,
            num_betas=cfg.num_betas,
            use_pca=cfg.use_pca,
            flat_hand_mean=cfg.flat_hand_mean,
        ).to(self.device)

        self.smpl_faces = torch.as_tensor(
            np.asarray(self.smpl_model.faces, dtype=np.int64),
            device=self.device, dtype=torch.long,
        )

        # Load SMPL params
        self.smpl_params, self.frame_indices = load_smpl_params(
            Path(cfg.smpl_params_file)
        )
        self.num_frames = len(self.frame_indices)

        # Load object mesh
        import trimesh
        self.obj_canonical_mesh = trimesh.load(
            cfg.object_mesh_file, force="mesh", process=False,
        )

        # Load object poses
        self.obj_poses, self.obj_frame_ids = load_object_poses(cfg.object_pose_dir)
        self.obj_frame_id_to_idx = {fid: i for i, fid in enumerate(self.obj_frame_ids)}

        # Contact meshes — per-hand indices
        human_contact_mesh = trimesh.load(
            cfg.human_contact_mesh, force="mesh", process=False,
        )
        object_contact_mesh = trimesh.load(
            cfg.object_contact_mesh, force="mesh", process=False,
        )

        # Simplify object mesh if too many vertices, migrating contact colours
        if cfg.max_obj_vertices > 0 and len(self.obj_canonical_mesh.vertices) > cfg.max_obj_vertices:
            self.obj_canonical_mesh, object_contact_mesh = simplify_object_mesh(
                self.obj_canonical_mesh, object_contact_mesh,
                max_vertices=cfg.max_obj_vertices,
            )

        self.obj_canonical_verts = np.asarray(
            self.obj_canonical_mesh.vertices, dtype=np.float32,
        )
        self.obj_faces = torch.as_tensor(
            np.asarray(self.obj_canonical_mesh.faces, dtype=np.int64),
            device=self.device, dtype=torch.long,
        )
        # Pre-compute vertex→face adjacency for object mesh (used by penetration loss)
        self._obj_adj_faces = build_vertex_face_adjacency(
            self.obj_faces,
            num_verts=len(self.obj_canonical_mesh.vertices),
        )

        # Pre-compute SDF grid for canonical object mesh
        self._sdf_grid, self._sdf_origin, self._sdf_scale = build_object_sdf_grid(
            self.obj_canonical_mesh,
            resolution=cfg.sdf_resolution,
            padding=cfg.sdf_padding,
        )
        self._sdf_grid = self._sdf_grid.to(self.device)
        self._sdf_origin = self._sdf_origin.to(self.device)
        self._sdf_scale = self._sdf_scale.to(self.device)

        self.human_contact_ci = extract_contact_vertex_indices(human_contact_mesh)
        print(
            f"Human contact vertices: right={len(self.human_contact_ci.right)}"
            f", left={len(self.human_contact_ci.left)}"
            f", total={len(self.human_contact_ci.all)}"
        )

        self.object_contact_ci = extract_contact_vertex_indices(object_contact_mesh)
        print(
            f"Object contact vertices: right={len(self.object_contact_ci.right)}"
            f", left={len(self.object_contact_ci.left)}"
            f", total={len(self.object_contact_ci.all)}"
        )

        # Torch index tensors for per-hand contact
        self.human_contact_idx_right = torch.as_tensor(
            self.human_contact_ci.right, device=self.device, dtype=torch.long,
        )
        self.human_contact_idx_left = torch.as_tensor(
            self.human_contact_ci.left, device=self.device, dtype=torch.long,
        )
        self.human_contact_idx_all = torch.as_tensor(
            self.human_contact_ci.all, device=self.device, dtype=torch.long,
        )
        self.object_contact_idx_right = torch.as_tensor(
            self.object_contact_ci.right, device=self.device, dtype=torch.long,
        )
        self.object_contact_idx_left = torch.as_tensor(
            self.object_contact_ci.left, device=self.device, dtype=torch.long,
        )
        self.object_contact_idx_all = torch.as_tensor(
            self.object_contact_ci.all, device=self.device, dtype=torch.long,
        )

        # Load depth maps and masks
        # Pass obj_id to scan_dir so that only the correct object's mask files
        # are loaded (e.g. frame_00000_obj_0000.png vs frame_00000_obj_0001.png).
        self.depth_map = scan_dir(cfg.depth_dir, "frame_*.npz", (".npz",))
        self.human_mask_map = scan_dir(
            cfg.human_mask_dir, "*", (".png", ".jpg", ".jpeg"),
            obj_id=cfg.human_obj_id,
        )
        self.object_mask_map = scan_dir(
            cfg.object_mask_dir, "*", (".png", ".jpg", ".jpeg"),
            obj_id=cfg.object_obj_id,
        )

        self._renderer = None

        # Frames directory for preview / debug
        self._frames_dir = Path(cfg.frames_dir) if cfg.frames_dir else None

        # Load hand PCA basis for hand pose prior regularization
        self._hand_pca_left = None
        self._hand_pca_right = None
        self._hand_mean_left = None
        self._hand_mean_right = None
        if cfg.w_hand_pca_prior > 0 and cfg.smpl_model_type == "smplx":
            smpl_npz = self._find_smplx_npz(cfg.smpl_model_path, cfg.gender, cfg.model_ext)
            if smpl_npz is not None:
                data = np.load(smpl_npz, allow_pickle=True)
                n = cfg.hand_pca_comps
                # Full PCA basis is [45, 45]; take first n components -> [n, 45]
                self._hand_pca_left = torch.as_tensor(
                    data["hands_componentsl"][:n].copy(),
                    device=self.device, dtype=torch.float32,
                )
                self._hand_pca_right = torch.as_tensor(
                    data["hands_componentsr"][:n].copy(),
                    device=self.device, dtype=torch.float32,
                )
                self._hand_mean_left = torch.as_tensor(
                    data["hands_meanl"].copy(),
                    device=self.device, dtype=torch.float32,
                )
                self._hand_mean_right = torch.as_tensor(
                    data["hands_meanr"].copy(),
                    device=self.device, dtype=torch.float32,
                )
                print(f"Loaded hand PCA prior: {n} components per hand")
            else:
                print("WARNING: Could not find SMPLX model npz for hand PCA prior")

        # Load a separate (potentially larger) PCA basis for hand refinement
        self._refine_pca_left = None
        self._refine_pca_right = None
        self._refine_mean_left = None
        self._refine_mean_right = None
        if cfg.hand_refine_iters > 0 and cfg.smpl_model_type == "smplx":
            smpl_npz = self._find_smplx_npz(cfg.smpl_model_path, cfg.gender, cfg.model_ext)
            if smpl_npz is not None:
                data = np.load(smpl_npz, allow_pickle=True)
                rn = cfg.refine_pca_comps
                self._refine_pca_left = torch.as_tensor(
                    data["hands_componentsl"][:rn].copy(),
                    device=self.device, dtype=torch.float32,
                )
                self._refine_pca_right = torch.as_tensor(
                    data["hands_componentsr"][:rn].copy(),
                    device=self.device, dtype=torch.float32,
                )
                self._refine_mean_left = torch.as_tensor(
                    data["hands_meanl"].copy(),
                    device=self.device, dtype=torch.float32,
                )
                self._refine_mean_right = torch.as_tensor(
                    data["hands_meanr"].copy(),
                    device=self.device, dtype=torch.float32,
                )
                print(f"Loaded refine PCA prior: {rn} components per hand")

        # Compute hand vertex indices from LBS weights for hand penetration
        # and hand refinement
        self._left_hand_vert_idx = None
        self._right_hand_vert_idx = None
        if cfg.smpl_model_type == "smplx":
            lbs_w = self.smpl_model.lbs_weights  # (V, J)
            max_joint = lbs_w.argmax(dim=1).cpu().numpy()
            left_joints = [20] + list(range(25, 40))   # wrist + fingers
            right_joints = [21] + list(range(40, 55))
            self._left_hand_vert_idx = torch.as_tensor(
                np.where(np.isin(max_joint, left_joints))[0],
                device=self.device, dtype=torch.long,
            )
            self._right_hand_vert_idx = torch.as_tensor(
                np.where(np.isin(max_joint, right_joints))[0],
                device=self.device, dtype=torch.long,
            )
            print(f"Hand vertex indices: left={len(self._left_hand_vert_idx)}, "
                  f"right={len(self._right_hand_vert_idx)}")

            # Non-contact hand vertex indices = hand verts minus contact verts
            left_hand_set = set(self._left_hand_vert_idx.cpu().numpy().tolist())
            left_contact_set = set(self.human_contact_ci.left.tolist())
            left_nc = sorted(left_hand_set - left_contact_set)
            self._left_hand_nc_idx = torch.as_tensor(
                left_nc, device=self.device, dtype=torch.long,
            )

            right_hand_set = set(self._right_hand_vert_idx.cpu().numpy().tolist())
            right_contact_set = set(self.human_contact_ci.right.tolist())
            right_nc = sorted(right_hand_set - right_contact_set)
            self._right_hand_nc_idx = torch.as_tensor(
                right_nc, device=self.device, dtype=torch.long,
            )
            print(f"Non-contact hand verts: left={len(self._left_hand_nc_idx)}, "
                  f"right={len(self._right_hand_nc_idx)}")

        # Load hand 2D keypoints (from MediaPipe) for image-based hand pose prior
        self._hand_kp_left = None   # dict: frame_idx -> (21, 2) pixel coords
        self._hand_kp_right = None
        self._mp_to_smplx_left = None   # (21,) SMPL-X joint indices
        self._mp_to_smplx_right = None

        # MANO hand pose priors from HaMeR (axis-angle, 45-dim per hand)
        self._mano_hand_pose_left = None   # dict: frame_idx -> (45,) tensor
        self._mano_hand_pose_right = None
        # MANO global_orient (wrist orientation, axis-angle 3-dim per hand)
        self._mano_global_orient_left = None   # dict: frame_idx -> (3,) tensor
        self._mano_global_orient_right = None

        if cfg.hand_keypoints_file and Path(cfg.hand_keypoints_file).exists():
            kp_data = np.load(cfg.hand_keypoints_file)
            kp_frame_indices = kp_data["frame_indices"]
            left_det = kp_data["left_detected"]
            right_det = kp_data["right_detected"]

            # 2D keypoints are optional — only present when produced by
            # MediaPipe-based extraction; HaMeR-only files won't have them.
            has_2d_kp = "left_keypoints" in kp_data
            if has_2d_kp:
                left_kps = kp_data["left_keypoints"]    # (N, 21, 3) - x, y, conf
                right_kps = kp_data["right_keypoints"]
                self._mp_to_smplx_left = kp_data["mp_to_smplx_left"]   # (21,)
                self._mp_to_smplx_right = kp_data["mp_to_smplx_right"]
                self._hand_kp_left = {}
                self._hand_kp_right = {}

            # Check if MANO parameters are available (HaMeR output)
            has_mano = "left_mano_hand_pose" in kp_data

            if has_mano:
                self._mano_hand_pose_left = {}
                self._mano_hand_pose_right = {}
                self._mano_global_orient_left = {}
                self._mano_global_orient_right = {}
            for i, fidx in enumerate(kp_frame_indices):
                fidx = int(fidx)
                if has_2d_kp and left_det[i]:
                    self._hand_kp_left[fidx] = torch.as_tensor(
                        left_kps[i, :, :2], device=self.device, dtype=torch.float32,
                    )  # (21, 2)
                if left_det[i]:
                    if has_mano:
                        self._mano_hand_pose_left[fidx] = torch.as_tensor(
                            kp_data["left_mano_hand_pose"][i],
                            device=self.device, dtype=torch.float32,
                        )  # (45,)
                        # Store MANO global_orient as-is (already mirrored for
                        # left hand by the extract script).  The Rx180 correction
                        # is applied downstream when computing wrist local pose.
                        self._mano_global_orient_left[fidx] = torch.as_tensor(
                            kp_data["left_mano_global_orient"][i],
                            device=self.device, dtype=torch.float32,
                        )  # (3,) axis-angle
                if has_2d_kp and right_det[i]:
                    self._hand_kp_right[fidx] = torch.as_tensor(
                        right_kps[i, :, :2], device=self.device, dtype=torch.float32,
                    )  # (21, 2)
                if right_det[i]:
                    if has_mano:
                        self._mano_hand_pose_right[fidx] = torch.as_tensor(
                            kp_data["right_mano_hand_pose"][i],
                            device=self.device, dtype=torch.float32,
                        )  # (45,)
                        self._mano_global_orient_right[fidx] = torch.as_tensor(
                            kp_data["right_mano_global_orient"][i],
                            device=self.device, dtype=torch.float32,
                        )  # (3,) axis-angle
            if has_2d_kp:
                print(f"Loaded hand keypoints: left={len(self._hand_kp_left)} frames, "
                      f"right={len(self._hand_kp_right)} frames")
            else:
                print("Hand 2D keypoints not found in npz, skipping 2D keypoint loss.")
            if has_mano:
                print(f"Loaded MANO hand pose priors: "
                      f"left={len(self._mano_hand_pose_left)} frames, "
                      f"right={len(self._mano_hand_pose_right)} frames")
                print(f"Loaded MANO global orient priors: "
                      f"left={len(self._mano_global_orient_left)} frames, "
                      f"right={len(self._mano_global_orient_right)} frames")

    @staticmethod
    def _find_smplx_npz(model_path: str, gender: str, ext: str) -> str | None:
        """Locate the SMPLX model file for loading PCA basis."""
        gender_map = {"neutral": "NEUTRAL", "male": "MALE", "female": "FEMALE"}
        g = gender_map.get(gender, gender.upper())
        candidates = [
            Path(model_path) / "smplx" / f"SMPLX_{g}.{ext}",
            Path(model_path) / f"SMPLX_{g}.{ext}",
        ]
        for c in candidates:
            if c.exists():
                return str(c)
        return None

    # ------------------------------------------------------------------
    # Depth helpers
    # ------------------------------------------------------------------

    def _load_frame_depth_points(
        self, frame_idx: int, mask_map: dict[int, Path],
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Load depth point cloud for a frame given a mask directory."""
        if frame_idx not in self.depth_map or frame_idx not in mask_map:
            return None, None

        depth, K = load_depth_and_intrinsics(self.depth_map[frame_idx])
        mask = cv2.imread(str(mask_map[frame_idx]), cv2.IMREAD_UNCHANGED)
        if mask is None:
            return None, None
        if mask.ndim == 3:
            mask = mask[..., 0]

        pts = depth_mask_to_points(depth, mask, K)
        return pts, K

    def _subsample_points(
        self, pts: torch.Tensor, max_pts: int,
    ) -> torch.Tensor:
        if pts.shape[0] > max_pts:
            idx = torch.randperm(pts.shape[0], device=pts.device)[:max_pts]
            return pts[idx]
        return pts

    # ------------------------------------------------------------------
    # Renderer helpers
    # ------------------------------------------------------------------

    def _get_renderer(self, focal: float, faces: np.ndarray):
        if self._renderer is None:
            import importlib.util
            renderer_path = Path(__file__).resolve().parent.parent / "tools" / "renderer.py"
            spec = importlib.util.spec_from_file_location("_renderer_mod", str(renderer_path))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            self._renderer = mod.Renderer(focal_length=focal, faces=faces)
        return self._renderer

    def _project_points_to_image(
        self, pts_opengl: np.ndarray, K: np.ndarray,
    ) -> np.ndarray:
        """Project 3D points (OpenGL convention) to 2D pixel coords.

        OpenGL: y-up, z-backward -> camera: y-down, z-forward (flip y, z).
        """
        pts = pts_opengl.copy()
        pts[:, 1] *= -1.0
        pts[:, 2] *= -1.0

        z = pts[:, 2].clip(min=1e-06)
        u = pts[:, 0] * K[0, 0] / z + K[0, 2]
        v = pts[:, 1] * K[1, 1] / z + K[1, 2]
        coords = np.stack([u, v], axis=-1).astype(np.int32)
        # Mark behind-camera points
        coords[pts_opengl[:, 2] > 1.0] = -9999
        return coords

    # ------------------------------------------------------------------
    # Per-frame mesh & pose export (called during optimization)
    # ------------------------------------------------------------------

    def _export_frame_results(
        self,
        out_params: dict[str, np.ndarray],
        seq_i: int,
        frame_idx: int,
        obj_poses: list[np.ndarray],
        output_dir: Path,
    ) -> None:
        """Export per-frame SMPL mesh, object pose, and posed object mesh
        incrementally during optimization (like preview images)."""
        import trimesh as _trimesh

        # --- SMPL mesh ---
        smpl_mesh_dir = output_dir / "smpl_meshes"
        smpl_mesh_dir.mkdir(parents=True, exist_ok=True)

        with torch.no_grad():
            kw = build_smpl_kwargs(
                out_params, seq_i, self.cfg.smpl_model_type,
                self.smpl_model, self.cfg.device,
            )
            smpl_out = self.smpl_model(**kw)
            verts = smpl_out.vertices[0].cpu().numpy()

        faces = np.asarray(self.smpl_model.faces, dtype=np.int32)
        mesh = _trimesh.Trimesh(vertices=verts, faces=faces, process=False)
        mesh.export(str(smpl_mesh_dir / f"{frame_idx:06d}.ply"), file_type="ply")

        # --- Object pose (4x4 txt) ---
        obj_map_idx = self.obj_frame_id_to_idx.get(frame_idx)
        if obj_map_idx is not None:
            pose_dir = output_dir / "object_poses"
            pose_dir.mkdir(parents=True, exist_ok=True)
            np.savetxt(
                str(pose_dir / f"{frame_idx:06d}.txt"),
                obj_poses[obj_map_idx], fmt="%.10f",
            )

            # --- Posed object mesh (obj_pose is already OpenGL) ---
            obj_mesh_dir = output_dir / "posed_object_meshes"
            obj_mesh_dir.mkdir(parents=True, exist_ok=True)
            mesh_copy = self.obj_canonical_mesh.copy()
            mesh_copy.apply_transform(obj_poses[obj_map_idx])
            mesh_copy.export(
                str(obj_mesh_dir / f"{frame_idx:06d}.ply"), file_type="ply",
            )

    # ------------------------------------------------------------------
    # Main optimization loop
    # ------------------------------------------------------------------

    def optimize(self) -> tuple[dict[str, np.ndarray], list[np.ndarray]]:
        """Run joint optimization for all frames.

        Returns:
            Updated SMPL params dict and list of optimized 4x4 object poses.
        """
        cfg = self.cfg
        output_dir = Path(cfg.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        preview_dir = output_dir / "preview_frames"

        # Remove stale preview frames
        stale = sorted(preview_dir.glob("frame_*.png")) if preview_dir.exists() else []
        for p in stale:
            p.unlink()

        # Copy params so we can mutate
        out_params = {k: v.copy() if isinstance(v, np.ndarray) else v
                      for k, v in self.smpl_params.items()}

        # Ensure hand pose arrays exist (initialise to zeros if missing)
        if cfg.optimize_hand_pose and cfg.smpl_model_type == "smplx":
            hand_pose_dim = 45  # 15 joints × 3 axis-angle (non-PCA)
            for hk in ("left_hand_pose", "right_hand_pose"):
                if hk not in out_params:
                    out_params[hk] = np.zeros(
                        (self.num_frames, hand_pose_dim), dtype=np.float32,
                    )

            # Initialize hand pose from HaMeR MANO predictions when available
            # and the existing value is all zeros (i.e. not yet estimated).
            # Also initialize wrist local rotation using Mano2SmplX logic.
            if cfg.mano_init_hand_pose and self._mano_hand_pose_left is not None:
                from scipy.spatial.transform import Rotation as _Rot
                Rx180_np = _Rot.from_rotvec([np.pi, 0, 0]).as_matrix()

                for seq_i_init in range(self.num_frames):
                    fidx_init = int(self.frame_indices[seq_i_init])

                    # Build full body pose for FK
                    go_init = out_params["global_orient"][seq_i_init]
                    bp_init = out_params["body_pose"][seq_i_init]
                    full_pose = np.concatenate([
                        go_init.reshape(1, 3), bp_init.reshape(21, 3),
                    ], axis=0)  # (22, 3)

                    if (fidx_init in self._mano_hand_pose_left
                            and np.allclose(out_params["left_hand_pose"][seq_i_init], 0)):
                        out_params["left_hand_pose"][seq_i_init] = (
                            self._mano_hand_pose_left[fidx_init].cpu().numpy()
                        )
                    # Initialize left wrist from MANO global_orient
                    if (self._mano_global_orient_left is not None
                            and fidx_init in self._mano_global_orient_left):
                        mano_go_l = self._mano_global_orient_left[fidx_init].cpu().numpy()
                        R_mano_l = _Rot.from_rotvec(mano_go_l).as_matrix()
                        R_mano_l = Rx180_np @ R_mano_l
                        # Elbow global rotation (joint 18)
                        R_elbow_l = np.eye(3)
                        chain_l = []
                        j = 18
                        while j != -1:
                            chain_l.append(j)
                            j = int(self.smpl_model.parents[j].item()) if j > 0 else -1
                        chain_l.reverse()
                        for jj in chain_l:
                            R_elbow_l = R_elbow_l @ _Rot.from_rotvec(full_pose[jj]).as_matrix()
                        R_local_l = np.linalg.inv(R_elbow_l) @ R_mano_l
                        out_params["body_pose"][seq_i_init, 57:60] = (
                            _Rot.from_matrix(R_local_l).as_rotvec()
                        )

                    if (self._mano_hand_pose_right is not None
                            and fidx_init in self._mano_hand_pose_right
                            and np.allclose(out_params["right_hand_pose"][seq_i_init], 0)):
                        out_params["right_hand_pose"][seq_i_init] = (
                            self._mano_hand_pose_right[fidx_init].cpu().numpy()
                        )
                    # Initialize right wrist from MANO global_orient
                    if (self._mano_global_orient_right is not None
                            and fidx_init in self._mano_global_orient_right):
                        mano_go_r = self._mano_global_orient_right[fidx_init].cpu().numpy()
                        R_mano_r = _Rot.from_rotvec(mano_go_r).as_matrix()
                        R_mano_r = Rx180_np @ R_mano_r
                        R_elbow_r = np.eye(3)
                        chain_r = []
                        j = 19
                        while j != -1:
                            chain_r.append(j)
                            j = int(self.smpl_model.parents[j].item()) if j > 0 else -1
                        chain_r.reverse()
                        for jj in chain_r:
                            R_elbow_r = R_elbow_r @ _Rot.from_rotvec(full_pose[jj]).as_matrix()
                        R_local_r = np.linalg.inv(R_elbow_r) @ R_mano_r
                        out_params["body_pose"][seq_i_init, 60:63] = (
                            _Rot.from_matrix(R_local_r).as_rotvec()
                        )
                n_init_l = sum(1 for si in range(self.num_frames)
                               if int(self.frame_indices[si]) in self._mano_hand_pose_left)
                n_init_r = sum(1 for si in range(self.num_frames)
                               if self._mano_hand_pose_right is not None
                               and int(self.frame_indices[si]) in self._mano_hand_pose_right)
                print(f"Initialized hand pose from HaMeR MANO: "
                      f"left={n_init_l}, right={n_init_r} frames")

        obj_aa_list = []
        obj_trans_list = []

        for pose in self.obj_poses:
            R = pose[:3, :3]
            t = pose[:3, 3]
            aa = rotmat_to_axis_angle(R)
            obj_aa_list.append(aa)
            obj_trans_list.append(t.copy())

        prev_smpl_transl = None
        prev_smpl_orient = None
        prev_smpl_pose = None
        prev_left_hand = None
        prev_right_hand = None
        prev_obj_trans = None
        prev_obj_aa = None
        prev_contact_left_can = None   # (N, 3) contact verts in object canonical space
        prev_contact_right_can = None
        frame0_left_hand = None   # first-frame hand pose for frame-0 prior
        frame0_right_hand = None
        # Locked-contact data from frame 0: paired vertex indices + relative
        # displacement vectors in OpenGL (global) space.
        # Each is a dict with keys: human_idx (LongTensor), obj_idx (LongTensor),
        #                           rel_disp (FloatTensor, N×3)
        frame0_lock_left = None
        frame0_lock_right = None

        for seq_i in range(self.num_frames):
            frame_idx = int(self.frame_indices[seq_i])

            # SMPL parameters for this frame — always initialise from input.
            _freeze = cfg.freeze_global_and_lower
            smpl_transl = torch.tensor(
                out_params["transl"][seq_i:seq_i+1], device=cfg.device,
                dtype=torch.float32, requires_grad=(not _freeze),
            )
            smpl_orient = torch.tensor(
                out_params["global_orient"][seq_i:seq_i+1], device=cfg.device,
                dtype=torch.float32, requires_grad=(not _freeze),
            )
            smpl_pose = torch.tensor(
                out_params["body_pose"][seq_i:seq_i+1], device=cfg.device,
                dtype=torch.float32, requires_grad=True,
            )
            # For non-first frames, initialize wrist rotations from previous
            # frame's optimised result to avoid sudden jumps caused by
            # inconsistent per-frame HaMeR MANO predictions.
            # Also propagate head/neck/spine joints for temporal stability.
            if seq_i > 0 and prev_smpl_pose is not None:
                with torch.no_grad():
                    # left wrist: body_pose indices 57:60, right wrist: 60:63
                    smpl_pose[0, 57:60] = prev_smpl_pose[0, 57:60]
                    smpl_pose[0, 60:63] = prev_smpl_pose[0, 60:63]
                    # Head/neck/spine joints (0-indexed in body_pose 21 joints):
                    #   2=Spine1, 5=Spine2, 8=Spine3, 11=Neck, 14=Head
                    #   12=L_Collar, 13=R_Collar (shoulders also benefit)
                    for _j in [2, 5, 8, 11, 12, 13, 14]:
                        smpl_pose[0, _j*3:(_j+1)*3] = prev_smpl_pose[0, _j*3:(_j+1)*3]

            # Lower-body joint indices in body_pose (each joint = 3 values).
            # body_pose joints 1..21: 0=L_Hip,1=R_Hip,3=L_Knee,4=R_Knee,
            #   6=L_Ankle,7=R_Ankle,9=L_Foot,10=R_Foot  (0-indexed in body_pose)
            _lower_body_joints = [0, 1, 3, 4, 6, 7, 9, 10]
            _lower_body_mask = torch.ones(63, device=cfg.device, dtype=torch.float32)
            if _freeze:
                for j in _lower_body_joints:
                    _lower_body_mask[j*3:(j+1)*3] = 0.0

            # Hand pose parameters (SMPL-X only) — use previous frame's
            # optimised result when available, otherwise use input.
            left_hand_pose = None
            right_hand_pose = None
            if cfg.optimize_hand_pose and cfg.smpl_model_type == "smplx":
                if seq_i > 0 and prev_left_hand is not None:
                    left_hand_pose = prev_left_hand.clone().detach().requires_grad_(True)
                else:
                    left_hand_pose = torch.tensor(
                        out_params["left_hand_pose"][seq_i:seq_i+1],
                        device=cfg.device, dtype=torch.float32,
                        requires_grad=True,
                    )
                if seq_i > 0 and prev_right_hand is not None:
                    right_hand_pose = prev_right_hand.clone().detach().requires_grad_(True)
                else:
                    right_hand_pose = torch.tensor(
                        out_params["right_hand_pose"][seq_i:seq_i+1],
                        device=cfg.device, dtype=torch.float32,
                        requires_grad=True,
                    )

            # Object parameters — first frame from input, subsequent frames
            # from previous frame's optimised result.  The input pose is kept
            # as a reference target for the regularisation loss (obj_pose_reg).
            obj_map_idx = self.obj_frame_id_to_idx.get(frame_idx)
            if obj_map_idx is not None:
                if seq_i > 0 and prev_obj_trans is not None:
                    obj_trans = prev_obj_trans.clone().detach().requires_grad_(True)
                    obj_aa = prev_obj_aa.clone().detach().requires_grad_(True)
                else:
                    obj_trans = torch.tensor(
                        obj_trans_list[obj_map_idx], device=cfg.device,
                        dtype=torch.float32, requires_grad=True,
                    )
                    obj_aa = torch.tensor(
                        obj_aa_list[obj_map_idx], device=cfg.device,
                        dtype=torch.float32, requires_grad=True,
                    )
                # Input pose as reference for regularisation (always from input).
                obj_trans_input_ref = torch.tensor(
                    obj_trans_list[obj_map_idx], device=cfg.device,
                    dtype=torch.float32,
                )
                obj_aa_input_ref = torch.tensor(
                    obj_aa_list[obj_map_idx], device=cfg.device,
                    dtype=torch.float32,
                )
            else:
                obj_trans = None
                obj_aa = None
                obj_trans_input_ref = None
                obj_aa_input_ref = None

            # Optimizer
            opt_params = [{"params": smpl_pose, "lr": cfg.lr_smpl_pose}]
            if not _freeze:
                opt_params.append({"params": smpl_transl, "lr": cfg.lr_smpl_transl})
                opt_params.append({"params": smpl_orient, "lr": cfg.lr_smpl_orient})
            if left_hand_pose is not None:
                opt_params.append({"params": left_hand_pose, "lr": cfg.lr_hand_pose})
            if right_hand_pose is not None:
                opt_params.append({"params": right_hand_pose, "lr": cfg.lr_hand_pose})
            if obj_trans is not None:
                opt_params.append({"params": obj_trans, "lr": cfg.lr_obj_transl})
                opt_params.append({"params": obj_aa, "lr": cfg.lr_obj_rot})

            optimizer = torch.optim.Adam(opt_params)

            # Load depth points for this frame
            human_depth_pts, K = self._load_frame_depth_points(
                frame_idx, self.human_mask_map,
            )
            obj_depth_pts, _ = self._load_frame_depth_points(
                frame_idx, self.object_mask_map,
            )

            # Load frame image for debug
            frame_bgr = None
            _do_debug = cfg.debug_first_frame and seq_i < cfg.debug_num_frames
            if _do_debug and self._frames_dir is not None:
                frame_path = _find_frame_image(self._frames_dir, frame_idx)
                if frame_path is not None:
                    frame_bgr = cv2.imread(str(frame_path))

            desc = f"Frame {seq_i}/{self.num_frames}"

            # Debug dir — per-frame subdirectories when debugging multiple frames
            debug_dir = None
            if _do_debug:
                debug_dir = output_dir / f"debug_iterations_frame{seq_i}"
                # Remove old debug images
                for p in sorted(debug_dir.glob("iter_*.png")) if debug_dir.exists() else []:
                    p.unlink()
                refine_debug_dir = output_dir / f"debug_refine_iterations_frame{seq_i}"
                for p in sorted(refine_debug_dir.glob("iter_*.png")) if refine_debug_dir.exists() else []:
                    p.unlink()

            # Initial SMPL pose for regularization
            smpl_orient_init = smpl_orient.detach().clone()
            smpl_pose_init = smpl_pose.detach().clone()
            smpl_transl_init = smpl_transl.detach().clone()
            left_hand_init = left_hand_pose.detach().clone() if left_hand_pose is not None else None
            right_hand_init = right_hand_pose.detach().clone() if right_hand_pose is not None else None

            # Reference object params for regularization — always use the
            # *input* pose so that the optimised result is pulled toward it,
            # even when the optimisation is initialised from the previous frame.
            if obj_trans_input_ref is not None:
                obj_trans_init = obj_trans_input_ref.detach().clone()
                obj_aa_init = obj_aa_input_ref.detach().clone()

            # Construct human faces for penetration
            human_faces = self.smpl_faces

            # Collect loss history for curve plotting (only when debugging)
            _main_loss_history: list[dict[str, float]] = [] if _do_debug else []

            # Collect video frames for frame-0 report
            _report_video_frames: list[np.ndarray] = []

            # Visualise input contactable regions for frame 0
            if seq_i == 0 and K is not None:
                with torch.no_grad():
                    _kw_init = build_smpl_kwargs(
                        out_params, seq_i, cfg.smpl_model_type,
                        self.smpl_model, cfg.device,
                    )
                    _kw_init["transl"] = smpl_transl
                    _kw_init["global_orient"] = smpl_orient
                    _kw_init["body_pose"] = smpl_pose
                    if left_hand_pose is not None:
                        _kw_init["left_hand_pose"] = left_hand_pose
                    if right_hand_pose is not None:
                        _kw_init["right_hand_pose"] = right_hand_pose
                    _hv_init_gl = self.smpl_model(**_kw_init).vertices[0]
                    if obj_trans is not None:
                        _R_init = axis_angle_to_rotmat_torch(obj_aa)
                        _ov_can = torch.as_tensor(
                            np.asarray(self.obj_canonical_mesh.vertices),
                            device=cfg.device, dtype=torch.float32,
                        )
                        # obj_pose is already OpenGL — no cam_to_opengl needed
                        _ov_init_gl = _ov_can @ _R_init.T + obj_trans
                    else:
                        _ov_init_gl = None
                    self._render_input_contactable(
                        _hv_init_gl.cpu().numpy(),
                        _ov_init_gl.cpu().numpy() if _ov_init_gl is not None else np.zeros((0, 3)),
                        K,
                        frame_bgr.shape[0] if frame_bgr is not None else 720,
                        frame_bgr.shape[1] if frame_bgr is not None else 1280,
                        output_dir,
                    )

            for it in trange(cfg.num_iters, desc=desc, leave=False):
                optimizer.zero_grad()

                # Forward SMPL
                kw = build_smpl_kwargs(
                    out_params, seq_i, cfg.smpl_model_type,
                    self.smpl_model, cfg.device,
                )
                kw["transl"] = smpl_transl
                kw["global_orient"] = smpl_orient
                kw["body_pose"] = smpl_pose
                if left_hand_pose is not None:
                    kw["left_hand_pose"] = left_hand_pose
                if right_hand_pose is not None:
                    kw["right_hand_pose"] = right_hand_pose
                smpl_out = self.smpl_model(**kw)
                human_verts = smpl_out.vertices[0]
                human_joints = smpl_out.joints[0]  # (J, 3) in OpenGL convention

                # Forward object
                # NOTE: obj_pose (R_obj, obj_trans) is already in OpenGL space,
                # so canonical_verts @ R.T + t produces OpenGL-space verts directly.
                obj_verts = None
                if obj_trans is not None:
                    R_obj = axis_angle_to_rotmat_torch(obj_aa)
                    obj_verts_can = torch.as_tensor(
                        self.obj_canonical_verts, device=cfg.device,
                        dtype=torch.float32,
                    )
                    obj_verts = obj_verts_can @ R_obj.T + obj_trans

                # ---- Losses ----
                loss = torch.tensor(0.0, device=cfg.device)
                loss_log = {}

                # 1. Depth losses (bidirectional Chamfer for better silhouette alignment)
                if human_depth_pts is not None and cfg.w_depth_human > 0:
                    hpts = torch.as_tensor(
                        human_depth_pts, device=cfg.device, dtype=torch.float32,
                    )
                    hpts = self._subsample_points(hpts, cfg.max_depth_points)
                    dist_mat_h = torch.cdist(
                        human_verts.unsqueeze(0), hpts.unsqueeze(0),
                    ).squeeze(0)
                    # mesh → cloud (each mesh vert finds nearest depth pt)
                    d_h_m2c = dist_mat_h.min(dim=1).values.mean()
                    # cloud → mesh (each depth pt finds nearest mesh vert)
                    d_h_c2m = dist_mat_h.min(dim=0).values.mean()
                    d_human = d_h_m2c + d_h_c2m
                    loss = loss + cfg.w_depth_human * d_human
                    loss_log["dH"] = d_human.item()

                if obj_verts is not None and obj_depth_pts is not None and cfg.w_depth_object > 0:
                    opts = torch.as_tensor(
                        obj_depth_pts, device=cfg.device, dtype=torch.float32,
                    )
                    opts = self._subsample_points(opts, cfg.max_depth_points)
                    dist_mat_o = torch.cdist(
                        obj_verts.unsqueeze(0), opts.unsqueeze(0),
                    ).squeeze(0)
                    d_o_m2c = dist_mat_o.min(dim=1).values.mean()
                    d_o_c2m = dist_mat_o.min(dim=0).values.mean()
                    d_obj = d_o_m2c + d_o_c2m
                    loss = loss + cfg.w_depth_object * d_obj
                    loss_log["dO"] = d_obj.item()

                # 2. Contact loss (per-hand)
                # Skipped for non-first frames when lock_contact_from_frame0 is on.
                _skip_contact = (cfg.lock_contact_from_frame0 and seq_i > 0)
                if obj_verts is not None and cfg.w_contact > 0 and not _skip_contact:
                    h_all = human_verts[self.human_contact_idx_all]
                    o_all = obj_verts[self.object_contact_idx_all]
                    h_right = human_verts[self.human_contact_idx_right]
                    h_left = human_verts[self.human_contact_idx_left]
                    o_right = obj_verts[self.object_contact_idx_right]
                    o_left = obj_verts[self.object_contact_idx_left]

                    l_contact = contact_loss(
                        h_all, o_all,
                        threshold=cfg.contact_threshold,
                        human_right_pts=h_right,
                        human_left_pts=h_left,
                        object_right_pts=o_right,
                        object_left_pts=o_left,
                    )
                    loss = loss + cfg.w_contact * l_contact
                    loss_log["con"] = l_contact.item()

                # 3. Penetration loss (body — use old vertex-based method)
                if obj_verts is not None and cfg.w_penetration > 0:
                    l_pen = penetration_loss(
                        human_verts, obj_verts,
                        human_faces, self.obj_faces,
                        sample_count=cfg.penetration_samples,
                    )
                    loss = loss + cfg.w_penetration * l_pen
                    loss_log["pen"] = l_pen.item()

                # 3b. Hand-specific penetration loss (SDF-based, main stage)
                if (obj_verts is not None and cfg.w_hand_penetration > 0
                        and self._left_hand_vert_idx is not None):
                    # human_verts and obj_trans are both in OpenGL space;
                    # transform human verts to canonical object space directly.
                    hand_in_obj = (human_verts - obj_trans) @ R_obj
                    l_hpen_main = torch.tensor(0.0, device=cfg.device)
                    l_hpen_main = l_hpen_main + sdf_penetration_loss(
                        hand_in_obj[self._left_hand_vert_idx], self._sdf_grid,
                        self._sdf_origin, self._sdf_scale,
                    )
                    l_hpen_main = l_hpen_main + sdf_penetration_loss(
                        hand_in_obj[self._right_hand_vert_idx], self._sdf_grid,
                        self._sdf_origin, self._sdf_scale,
                    )
                    loss = loss + cfg.w_hand_penetration * l_hpen_main
                    loss_log["hPen"] = l_hpen_main.item()

                # 4. Object pose regularization (stronger on first frame)
                if obj_trans is not None and cfg.w_obj_pose_reg > 0:
                    _w_oreg = cfg.w_obj_pose_reg_frame0 if seq_i == 0 else cfg.w_obj_pose_reg
                    l_obj_reg = (
                        (obj_trans - obj_trans_init).pow(2).sum()
                        + (obj_aa - obj_aa_init).pow(2).sum()
                    )
                    loss = loss + _w_oreg * l_obj_reg
                    loss_log["oReg"] = l_obj_reg.item()

                # 5. Object temporal smoothness (translation + rotation)
                if obj_trans is not None and prev_obj_trans is not None and cfg.w_temporal_obj > 0:
                    l_obj_tmp = (obj_trans - prev_obj_trans).pow(2).sum()
                    loss = loss + cfg.w_temporal_obj * l_obj_tmp
                    loss_log["oTmp"] = l_obj_tmp.item()
                if obj_aa is not None and prev_obj_aa is not None and cfg.w_temporal_obj_rot > 0:
                    l_obj_rot_tmp = (obj_aa - prev_obj_aa).pow(2).sum()
                    loss = loss + cfg.w_temporal_obj_rot * l_obj_rot_tmp
                    loss_log["oRTmp"] = l_obj_rot_tmp.item()

                # 6. SMPL body pose regularization (body_pose only, excludes global_orient)
                if cfg.w_smpl_pose_reg > 0:
                    l_smpl_reg = (smpl_pose - smpl_pose_init).pow(2).sum()
                    loss = loss + cfg.w_smpl_pose_reg * l_smpl_reg
                    loss_log["sR_"] = l_smpl_reg.item()

                # 6-head. Extra head/neck joint regularization toward init
                #         (joints 11=Neck, 14=Head in body_pose, 0-indexed)
                if cfg.w_smpl_head_reg > 0:
                    _head_reg_joints = [11, 14]
                    l_head_reg = torch.tensor(0.0, device=cfg.device)
                    for _j in _head_reg_joints:
                        l_head_reg = l_head_reg + (
                            smpl_pose[0, _j*3:(_j+1)*3]
                            - smpl_pose_init[0, _j*3:(_j+1)*3]
                        ).pow(2).sum()
                    loss = loss + cfg.w_smpl_head_reg * l_head_reg
                    loss_log["hdR"] = l_head_reg.item()

                # 6a. Global orient regularization — keep global orientation close to init
                if cfg.w_smpl_global_reg > 0:
                    l_go_reg = (smpl_orient - smpl_orient_init).pow(2).sum()
                    loss = loss + cfg.w_smpl_global_reg * l_go_reg
                    loss_log["goR"] = l_go_reg.item()

                # 6a2. Translation regularization — keep translation close to init
                if cfg.w_smpl_transl_reg > 0:
                    l_tr_reg = (smpl_transl - smpl_transl_init).pow(2).sum()
                    loss = loss + cfg.w_smpl_transl_reg * l_tr_reg
                    loss_log["trR"] = l_tr_reg.item()

                # 6b. Hand pose regularization
                if cfg.w_hand_pose_reg > 0:
                    l_hand_reg = torch.tensor(0.0, device=cfg.device)
                    if left_hand_pose is not None and left_hand_init is not None:
                        l_hand_reg = l_hand_reg + (left_hand_pose - left_hand_init).pow(2).sum()
                    if right_hand_pose is not None and right_hand_init is not None:
                        l_hand_reg = l_hand_reg + (right_hand_pose - right_hand_init).pow(2).sum()
                    loss = loss + cfg.w_hand_pose_reg * l_hand_reg
                    loss_log["hR_"] = l_hand_reg.item()

                # 6c. Hand PCA prior — penalize deviation from PCA subspace
                if cfg.w_hand_pca_prior > 0 and self._hand_pca_left is not None:
                    l_pca = torch.tensor(0.0, device=cfg.device)
                    if left_hand_pose is not None:
                        lhp = left_hand_pose.reshape(-1) - self._hand_mean_left
                        proj_l = lhp @ self._hand_pca_left.T @ self._hand_pca_left
                        l_pca = l_pca + (lhp - proj_l).pow(2).sum()
                    if right_hand_pose is not None:
                        rhp = right_hand_pose.reshape(-1) - self._hand_mean_right
                        proj_r = rhp @ self._hand_pca_right.T @ self._hand_pca_right
                        l_pca = l_pca + (rhp - proj_r).pow(2).sum()
                    loss = loss + cfg.w_hand_pca_prior * l_pca
                    loss_log["hPCA"] = l_pca.item()

                # 6d. Hand 2D keypoint reprojection loss
                # Only applied on first frame; non-first frames skip (too noisy).
                _use_kp_main = (
                    cfg.w_hand_keypoints > 0
                    and self._hand_kp_left is not None
                    and K is not None
                    and seq_i == 0
                )
                if _use_kp_main:
                    l_kp = torch.tensor(0.0, device=cfg.device)
                    if frame_idx in self._hand_kp_left:
                        l_kp = l_kp + hand_keypoint_loss(
                            human_joints, K,
                            self._hand_kp_left[frame_idx],
                            self._mp_to_smplx_left,
                        )
                    if frame_idx in self._hand_kp_right:
                        l_kp = l_kp + hand_keypoint_loss(
                            human_joints, K,
                            self._hand_kp_right[frame_idx],
                            self._mp_to_smplx_right,
                        )
                    if l_kp.item() > 0:
                        loss = loss + cfg.w_hand_keypoints * l_kp
                        loss_log["hKP"] = l_kp.item()

                # 6e. MANO hand pose prior from HaMeR — pull towards predicted 3D pose
                # For non-first frames, skip MANO prior entirely (too noisy).
                if cfg.w_mano_hand_prior > 0 and self._mano_hand_pose_left is not None and seq_i == 0:
                    l_mano = torch.tensor(0.0, device=cfg.device)

                    if left_hand_pose is not None and frame_idx in self._mano_hand_pose_left:
                        mano_target_l = self._mano_hand_pose_left[frame_idx]
                        l_mano = l_mano + (left_hand_pose.reshape(-1) - mano_target_l).pow(2).sum()
                    if (right_hand_pose is not None
                            and self._mano_hand_pose_right is not None
                            and frame_idx in self._mano_hand_pose_right):
                        mano_target_r = self._mano_hand_pose_right[frame_idx]
                        l_mano = l_mano + (right_hand_pose.reshape(-1) - mano_target_r).pow(2).sum()
                    if l_mano.item() > 0:
                        loss = loss + cfg.w_mano_hand_prior * l_mano
                        loss_log["hMANO"] = l_mano.item()

                # 6f. MANO wrist orientation prior from HaMeR — compare
                # wrist local rotation with MANO-derived wrist local rotation.
                # Following Mano2SmplX: apply Rx180 to MANO global_orient,
                # then wrist_local_target = inv(elbow_global) @ Rx180 @ mano_go.
                # Compare with actual wrist local rotation from body_pose.
                # Only applied on first frame (non-first frames skip MANO entirely).
                if cfg.w_mano_wrist_prior > 0 and self._mano_global_orient_left is not None and seq_i == 0:
                    l_mwrist = torch.tensor(0.0, device=cfg.device)

                    smpl_parents = self.smpl_model.parents
                    Rx180 = torch.tensor(
                        [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]],
                        device=cfg.device, dtype=torch.float32,
                    )
                    if frame_idx in self._mano_global_orient_left:
                        R_mano_l = axis_angle_to_rotmat_torch(
                            self._mano_global_orient_left[frame_idx])
                        R_mano_l = Rx180 @ R_mano_l
                        R_elbow_l = self._compute_parent_global_rotation(
                            smpl_orient[0], smpl_pose[0], smpl_parents, side="left")
                        R_target_local_l = R_elbow_l.T @ R_mano_l
                        R_wrist_local_l = axis_angle_to_rotmat_torch(
                            smpl_pose[0, 57:60])
                        l_mwrist = l_mwrist + (R_wrist_local_l - R_target_local_l).pow(2).sum()
                    if (self._mano_global_orient_right is not None
                            and frame_idx in self._mano_global_orient_right):
                        R_mano_r = axis_angle_to_rotmat_torch(
                            self._mano_global_orient_right[frame_idx])
                        R_mano_r = Rx180 @ R_mano_r
                        R_elbow_r = self._compute_parent_global_rotation(
                            smpl_orient[0], smpl_pose[0], smpl_parents, side="right")
                        R_target_local_r = R_elbow_r.T @ R_mano_r
                        R_wrist_local_r = axis_angle_to_rotmat_torch(
                            smpl_pose[0, 60:63])
                        l_mwrist = l_mwrist + (R_wrist_local_r - R_target_local_r).pow(2).sum()
                    if l_mwrist.item() > 0:
                        loss = loss + cfg.w_mano_wrist_prior * l_mwrist
                        loss_log["hWrst"] = l_mwrist.item()
                # 7. Temporal smoothness — translation
                if prev_smpl_transl is not None and cfg.w_temporal_smpl > 0:
                    l_smpl_tmp = (smpl_transl - prev_smpl_transl).pow(2).sum()
                    loss = loss + cfg.w_temporal_smpl * l_smpl_tmp
                    loss_log["sTmp"] = l_smpl_tmp.item()

                # 7a. Temporal smoothness — global orient
                if prev_smpl_orient is not None and cfg.w_temporal_smpl_orient > 0:
                    l_orient_tmp = (smpl_orient - prev_smpl_orient).pow(2).sum()
                    loss = loss + cfg.w_temporal_smpl_orient * l_orient_tmp
                    loss_log["soTmp"] = l_orient_tmp.item()

                # 7b. Temporal smoothness — body pose
                if prev_smpl_pose is not None and cfg.w_temporal_smpl_pose > 0:
                    l_pose_tmp = (smpl_pose - prev_smpl_pose).pow(2).sum()
                    loss = loss + cfg.w_temporal_smpl_pose * l_pose_tmp
                    loss_log["spTmp"] = l_pose_tmp.item()

                # 7b-2. Extra temporal smoothness for head/neck/spine joints
                #       (joints 2,5,8,11,12,13,14 in body_pose, 0-indexed)
                if prev_smpl_pose is not None and cfg.w_temporal_head > 0:
                    _head_joints = [2, 5, 8, 11, 12, 13, 14]
                    l_head_tmp = torch.tensor(0.0, device=cfg.device)
                    for _j in _head_joints:
                        l_head_tmp = l_head_tmp + (
                            smpl_pose[0, _j*3:(_j+1)*3]
                            - prev_smpl_pose[0, _j*3:(_j+1)*3]
                        ).pow(2).sum()
                    loss = loss + cfg.w_temporal_head * l_head_tmp
                    loss_log["hdTmp"] = l_head_tmp.item()

                # 7c. Temporal smoothness — hand pose
                if cfg.w_temporal_hand > 0:
                    if left_hand_pose is not None and prev_left_hand is not None:
                        l_lh_tmp = (left_hand_pose - prev_left_hand).pow(2).sum()
                        loss = loss + cfg.w_temporal_hand * l_lh_tmp
                        loss_log["lhTmp"] = l_lh_tmp.item()
                    if right_hand_pose is not None and prev_right_hand is not None:
                        l_rh_tmp = (right_hand_pose - prev_right_hand).pow(2).sum()
                        loss = loss + cfg.w_temporal_hand * l_rh_tmp
                        loss_log["rhTmp"] = l_rh_tmp.item()

                # 7c-2. Hand pose frame-0 prior (non-first frames only)
                if cfg.w_hand_frame0_prior > 0 and seq_i > 0:
                    if left_hand_pose is not None and frame0_left_hand is not None:
                        l_lh_f0 = (left_hand_pose - frame0_left_hand).pow(2).sum()
                        loss = loss + cfg.w_hand_frame0_prior * l_lh_f0
                        loss_log["lhF0"] = l_lh_f0.item()
                    if right_hand_pose is not None and frame0_right_hand is not None:
                        l_rh_f0 = (right_hand_pose - frame0_right_hand).pow(2).sum()
                        loss = loss + cfg.w_hand_frame0_prior * l_rh_f0
                        loss_log["rhF0"] = l_rh_f0.item()

                # 7d-0. Locked contact from frame-0: maintain paired
                #       human–object vertex relative displacement in global
                #       (OpenGL) space as recorded after frame-0 optimisation.
                if (cfg.lock_contact_from_frame0 and cfg.w_lock_contact > 0
                        and seq_i > 0 and obj_verts is not None):
                    if frame0_lock_left is not None:
                        h_lc = human_verts[frame0_lock_left["human_idx"]]
                        o_lc = obj_verts[frame0_lock_left["obj_idx"]]
                        cur_disp = h_lc - o_lc
                        # l_lc_l = (cur_disp - frame0_lock_left["rel_disp"]).pow(2).sum(dim=-1).mean()
                        l_lc_l = (cur_disp - frame0_lock_left["rel_disp"]).abs().sum(dim=-1).mean()
                        loss = loss + cfg.w_lock_contact * l_lc_l
                        loss_log["lcL"] = l_lc_l.item()
                    if frame0_lock_right is not None:
                        h_rc = human_verts[frame0_lock_right["human_idx"]]
                        o_rc = obj_verts[frame0_lock_right["obj_idx"]]
                        cur_disp = h_rc - o_rc
                        # l_lc_r = (cur_disp - frame0_lock_right["rel_disp"]).pow(2).sum(dim=-1).mean()
                        l_lc_r = (cur_disp - frame0_lock_right["rel_disp"]).abs().sum(dim=-1).mean()
                        loss = loss + cfg.w_lock_contact * l_lc_r
                        loss_log["lcR"] = l_lc_r.item()

                # 7d. Contact temporal consistency — keep contact verts at the
                #     same *relative* position on the object surface across frames.
                #     Compare in object canonical space so global motion is factored out.
                #     Skipped for non-first frames when lock_contact_from_frame0 is on.
                if (cfg.w_temporal_contact > 0 and obj_trans is not None
                        and not _skip_contact):
                    # human_verts and obj_trans are both in OpenGL space
                    if (prev_contact_left_can is not None
                            and self.human_contact_idx_left.shape[0] > 0):
                        left_con_gl = human_verts[self.human_contact_idx_left]
                        left_con_can = (left_con_gl - obj_trans) @ R_obj  # to canonical
                        l_con_tmp_l = (left_con_can - prev_contact_left_can).pow(2).sum(dim=-1).mean()
                        loss = loss + cfg.w_temporal_contact * l_con_tmp_l
                        loss_log["cTmpL"] = l_con_tmp_l.item()
                    if (prev_contact_right_can is not None
                            and self.human_contact_idx_right.shape[0] > 0):
                        right_con_gl = human_verts[self.human_contact_idx_right]
                        right_con_can = (right_con_gl - obj_trans) @ R_obj
                        l_con_tmp_r = (right_con_can - prev_contact_right_can).pow(2).sum(dim=-1).mean()
                        loss = loss + cfg.w_temporal_contact * l_con_tmp_r
                        loss_log["cTmpR"] = l_con_tmp_r.item()

                loss_log["tot"] = loss.item()

                # Record for loss curve plotting
                if _do_debug or seq_i == 0:
                    _main_loss_history.append(dict(loss_log))

                loss.backward()
                # Zero out gradients for frozen lower-body joints
                if _freeze and smpl_pose.grad is not None:
                    smpl_pose.grad[0] *= _lower_body_mask
                optimizer.step()

                # Debug image
                if (debug_dir is not None
                        and frame_bgr is not None
                        and it % cfg.debug_iter_interval == 0):
                    with torch.no_grad():
                        self._render_debug_iteration(
                            frame_bgr, K, human_verts, obj_verts,
                            torch.as_tensor(human_depth_pts, device=cfg.device,
                                            dtype=torch.float32) if human_depth_pts is not None else None,
                            torch.as_tensor(obj_depth_pts, device=cfg.device,
                                            dtype=torch.float32) if obj_depth_pts is not None else None,
                            loss_log, it, debug_dir,
                            smpl_orient=smpl_orient,
                            smpl_pose=smpl_pose,
                            smpl_transl=smpl_transl,
                            left_hand_pose=left_hand_pose,
                            right_hand_pose=right_hand_pose,
                            out_params=out_params,
                            seq_i=seq_i,
                            frame_idx=frame_idx,
                            obj_trans=obj_trans,
                            R_obj=R_obj,
                        )

                # Report video frame for frame 0 (every debug interval)
                if (seq_i == 0 and K is not None
                        and frame_bgr is not None
                        and it % cfg.debug_iter_interval == 0):
                    with torch.no_grad():
                        _vf = self._render_report_video_frame(
                            frame_bgr.shape[0], frame_bgr.shape[1], K,
                            human_verts, obj_verts,
                            loss_log, it, "Main Stage",
                            obj_trans=obj_trans, R_obj=R_obj,
                        )
                        _report_video_frames.append(_vf)

            # Print final loss breakdown for this frame
            if loss_log:
                parts = " ".join(f"{k}={v:.4f}" for k, v in sorted(loss_log.items()))
                print(f"[frame {seq_i}] final loss: {parts}")

            # Plot loss curves for main stage
            if _do_debug and _main_loss_history:
                self._plot_loss_curves(
                    _main_loss_history,
                    output_dir / f"loss_curves_main_frame{seq_i}.png",
                    title=f"Main Stage Loss — Frame {seq_i}",
                )

            # Refinement loss history (initialised here so it's available for report)
            _refine_loss_history: list[dict[str, float]] = []

            # ============================================================
            # Hand refinement stage: maximise contact area, prevent penetration
            # Optimises hand_pose + wrist joints (body_pose indices 20,21)
            # with object fixed.
            # ============================================================
            if (cfg.hand_refine_iters > 0
                    and obj_trans is not None
                    and left_hand_pose is not None
                    and self._left_hand_vert_idx is not None):

                # Detach everything except hand poses and wrist
                smpl_transl_fix = smpl_transl.detach()
                smpl_orient_fix = smpl_orient.detach()
                obj_trans_fix = obj_trans.detach()
                obj_aa_fix = obj_aa.detach()

                # Extract wrist joints from body_pose for separate optimization.
                # SMPL-X body_pose: 21 joints × 3 = 63 dims.
                # Joint 20 (left wrist) -> indices 60:63 in the 63-dim vector
                # Joint 21 (right wrist) -> but wait, body_pose only has 21
                # joints (0-20), so joint indices in body_pose are 0-based:
                # Actually SMPL-X body_pose has joints 1-21 (pelvis excluded).
                # Joint 20 = left wrist (index 19 in body_pose, 0-based)
                # Joint 21 = right wrist (index 20 in body_pose, 0-based)
                # Each joint has 3 axis-angle values.
                body_pose_np = smpl_pose.detach().cpu().numpy().reshape(-1)
                body_dim = body_pose_np.shape[0]  # should be 63

                # Left wrist = joint 20 in SMPL-X = index 19 in body_pose
                # Right wrist = joint 21 in SMPL-X = index 20 in body_pose
                left_wrist_start = 19 * 3   # 57
                right_wrist_start = 20 * 3  # 60

                # Create body_pose with wrist slots zeroed — we'll add them back
                body_pose_fixed = smpl_pose.detach().clone()

                left_wrist_refine = smpl_pose.detach().clone()[0, left_wrist_start:left_wrist_start+3].clone().requires_grad_(True)
                right_wrist_refine = smpl_pose.detach().clone()[0, right_wrist_start:right_wrist_start+3].clone().requires_grad_(True)

                # Re-create hand pose tensors with fresh grad
                left_hand_refine = left_hand_pose.detach().clone().requires_grad_(True)
                right_hand_refine = right_hand_pose.detach().clone().requires_grad_(True)

                # Store initial wrist for regularization
                left_wrist_init = left_wrist_refine.detach().clone()
                right_wrist_init = right_wrist_refine.detach().clone()

                refine_opt = torch.optim.Adam([
                    {"params": left_hand_refine, "lr": cfg.lr_hand_refine},
                    {"params": right_hand_refine, "lr": cfg.lr_hand_refine},
                    {"params": left_wrist_refine, "lr": cfg.lr_wrist_refine},
                    {"params": right_wrist_refine, "lr": cfg.lr_wrist_refine},
                ])

                # Precompute fixed object verts
                with torch.no_grad():
                    R_obj_fix = axis_angle_to_rotmat_torch(obj_aa_fix)
                    obj_verts_can = torch.as_tensor(
                        self.obj_canonical_verts, device=cfg.device,
                        dtype=torch.float32,
                    )
                    # obj_pose is already OpenGL — no cam_to_opengl needed
                    obj_verts_fix = obj_verts_can @ R_obj_fix.T + obj_trans_fix
                    # obj_trans_fix is already in OpenGL space
                    obj_trans_fix_gl = obj_trans_fix

                for r_it in trange(cfg.hand_refine_iters,
                                   desc=f"  Refine {seq_i}/{self.num_frames}",
                                   leave=False):
                    refine_opt.zero_grad()

                    # Compose body_pose with optimizable wrist joints
                    body_pose_r = body_pose_fixed.clone()
                    body_pose_r[0, left_wrist_start:left_wrist_start+3] = left_wrist_refine
                    body_pose_r[0, right_wrist_start:right_wrist_start+3] = right_wrist_refine

                    # Forward SMPL with fixed body (except wrists), variable hands
                    kw_r = build_smpl_kwargs(
                        out_params, seq_i, cfg.smpl_model_type,
                        self.smpl_model, cfg.device,
                    )
                    kw_r["transl"] = smpl_transl_fix
                    kw_r["global_orient"] = smpl_orient_fix
                    kw_r["body_pose"] = body_pose_r
                    kw_r["left_hand_pose"] = left_hand_refine
                    kw_r["right_hand_pose"] = right_hand_refine
                    smpl_out_r = self.smpl_model(**kw_r)
                    human_verts_r = smpl_out_r.vertices[0]
                    human_joints_r = smpl_out_r.joints[0]

                    r_loss = torch.tensor(0.0, device=cfg.device)
                    r_log = {}

                    # R1. SDF-based surface contact — attract contact verts
                    # to SDF=0 (object surface) instead of Chamfer pull-through.
                    h_right = human_verts_r[self.human_contact_idx_right]
                    h_left = human_verts_r[self.human_contact_idx_left]
                    o_right = obj_verts_fix[self.object_contact_idx_right]
                    o_left = obj_verts_fix[self.object_contact_idx_left]

                    hand_verts_gl_con = human_verts_r
                    l_con = torch.tensor(0.0, device=cfg.device)

                    if cfg.lock_contact_from_frame0 and seq_i > 0:
                        # Use locked contact positions from frame 0
                        if (frame0_contact_left_can is not None
                                and self.human_contact_idx_left.shape[0] > 0):
                            lc_can = (hand_verts_gl_con[self.human_contact_idx_left] - obj_trans_fix_gl) @ R_obj_fix
                            l_con = l_con + (lc_can - frame0_contact_left_can).pow(2).sum(dim=-1).mean()
                        if (frame0_contact_right_can is not None
                                and self.human_contact_idx_right.shape[0] > 0):
                            rc_can = (hand_verts_gl_con[self.human_contact_idx_right] - obj_trans_fix_gl) @ R_obj_fix
                            l_con = l_con + (rc_can - frame0_contact_right_can).pow(2).sum(dim=-1).mean()
                    else:
                        # Left-hand contact verts → canonical object space → SDF
                        if self.human_contact_idx_left.shape[0] > 0:
                            left_con_can = (hand_verts_gl_con[self.human_contact_idx_left] - obj_trans_fix_gl) @ R_obj_fix
                            l_con = l_con + sdf_contact_loss(
                                left_con_can, self._sdf_grid,
                                self._sdf_origin, self._sdf_scale,
                            )
                        # Right-hand contact verts → canonical object space → SDF
                        if self.human_contact_idx_right.shape[0] > 0:
                            right_con_can = (hand_verts_gl_con[self.human_contact_idx_right] - obj_trans_fix_gl) @ R_obj_fix
                            l_con = l_con + sdf_contact_loss(
                                right_con_can, self._sdf_grid,
                                self._sdf_origin, self._sdf_scale,
                            )
                    r_loss = r_loss + cfg.w_refine_contact * l_con
                    r_log["rCon"] = l_con.item()

                    # R2. Contact coverage — maximise contact area
                    # Skipped for non-first frames when lock_contact_from_frame0 is on.
                    l_cov = torch.tensor(0.0, device=cfg.device)
                    if not (cfg.lock_contact_from_frame0 and seq_i > 0):
                        if h_right.shape[0] > 0 and o_right.shape[0] > 0:
                            l_cov = l_cov + contact_coverage_loss(
                                h_right, o_right,
                                threshold=cfg.refine_contact_threshold,
                            )
                        if h_left.shape[0] > 0 and o_left.shape[0] > 0:
                            l_cov = l_cov + contact_coverage_loss(
                                h_left, o_left,
                                threshold=cfg.refine_contact_threshold,
                            )
                    r_loss = r_loss + cfg.w_refine_coverage * l_cov
                    r_log["rCov"] = l_cov.item()

                    # R3. Hand penetration loss (SDF-based) — prevent hands going inside object
                    l_hpen = torch.tensor(0.0, device=cfg.device)
                    # human_verts_r and obj_trans_fix are both in OpenGL space
                    left_hand_can = (human_verts_r[self._left_hand_vert_idx] - obj_trans_fix_gl) @ R_obj_fix
                    right_hand_can = (human_verts_r[self._right_hand_vert_idx] - obj_trans_fix_gl) @ R_obj_fix
                    l_hpen = l_hpen + sdf_penetration_loss(
                        left_hand_can, self._sdf_grid,
                        self._sdf_origin, self._sdf_scale,
                    )
                    l_hpen = l_hpen + sdf_penetration_loss(
                        right_hand_can, self._sdf_grid,
                        self._sdf_origin, self._sdf_scale,
                    )
                    r_loss = r_loss + cfg.w_refine_penetration * l_hpen
                    r_log["rPen"] = l_hpen.item()

                    # R4. PCA prior (relaxed — using more components)
                    if cfg.w_refine_pca > 0 and self._refine_pca_left is not None:
                        l_rpca = torch.tensor(0.0, device=cfg.device)
                        lhp = left_hand_refine.reshape(-1) - self._refine_mean_left
                        proj_l = lhp @ self._refine_pca_left.T @ self._refine_pca_left
                        l_rpca = l_rpca + (lhp - proj_l).pow(2).sum()
                        rhp = right_hand_refine.reshape(-1) - self._refine_mean_right
                        proj_r = rhp @ self._refine_pca_right.T @ self._refine_pca_right
                        l_rpca = l_rpca + (rhp - proj_r).pow(2).sum()
                        r_loss = r_loss + cfg.w_refine_pca * l_rpca
                        r_log["rPCA"] = l_rpca.item()

                    # R5. Wrist regularization — don't deviate too far from main stage
                    if cfg.w_refine_wrist_reg > 0:
                        l_wrist = (
                            (left_wrist_refine - left_wrist_init).pow(2).sum()
                            + (right_wrist_refine - right_wrist_init).pow(2).sum()
                        )
                        r_loss = r_loss + cfg.w_refine_wrist_reg * l_wrist
                        r_log["rWst"] = l_wrist.item()

                    # R6. Non-contact repulsion — push non-contactable hand verts away from object
                    if cfg.w_refine_non_contact_repulsion > 0:
                        l_nc = torch.tensor(0.0, device=cfg.device)
                        if self._left_hand_nc_idx.shape[0] > 0:
                            l_nc = l_nc + non_contact_repulsion_loss(
                                human_verts_r[self._left_hand_nc_idx],
                                obj_verts_fix,
                                threshold=cfg.refine_non_contact_threshold,
                            )
                        if self._right_hand_nc_idx.shape[0] > 0:
                            l_nc = l_nc + non_contact_repulsion_loss(
                                human_verts_r[self._right_hand_nc_idx],
                                obj_verts_fix,
                                threshold=cfg.refine_non_contact_threshold,
                            )
                        r_loss = r_loss + cfg.w_refine_non_contact_repulsion * l_nc
                        r_log["rNC"] = l_nc.item()

                    # R7. Hand 2D keypoint reprojection loss
                    # Only applied on first frame; non-first frames skip (too noisy).
                    _use_kp_refine = (
                        cfg.w_refine_hand_keypoints > 0
                        and self._hand_kp_left is not None
                        and K is not None
                        and seq_i == 0
                    )
                    if _use_kp_refine:
                        l_rkp = torch.tensor(0.0, device=cfg.device)
                        if frame_idx in self._hand_kp_left:
                            l_rkp = l_rkp + hand_keypoint_loss(
                                human_joints_r, K,
                                self._hand_kp_left[frame_idx],
                                self._mp_to_smplx_left,
                            )
                        if frame_idx in self._hand_kp_right:
                            l_rkp = l_rkp + hand_keypoint_loss(
                                human_joints_r, K,
                                self._hand_kp_right[frame_idx],
                                self._mp_to_smplx_right,
                            )
                        if l_rkp.item() > 0:
                            r_loss = r_loss + cfg.w_refine_hand_keypoints * l_rkp
                            r_log["rKP"] = l_rkp.item()

                    # R8. MANO hand pose prior from HaMeR — regularize towards predicted 3D pose
                    # Only applied on first frame; non-first frames skip MANO entirely.
                    if cfg.w_refine_mano_hand_prior > 0 and self._mano_hand_pose_left is not None and seq_i == 0:
                        l_rmano = torch.tensor(0.0, device=cfg.device)
                        if frame_idx in self._mano_hand_pose_left:
                            mano_target_l = self._mano_hand_pose_left[frame_idx]
                            l_rmano = l_rmano + (left_hand_refine.reshape(-1) - mano_target_l).pow(2).sum()
                        if (self._mano_hand_pose_right is not None
                                and frame_idx in self._mano_hand_pose_right):
                            mano_target_r = self._mano_hand_pose_right[frame_idx]
                            l_rmano = l_rmano + (right_hand_refine.reshape(-1) - mano_target_r).pow(2).sum()
                        if l_rmano.item() > 0:
                            r_loss = r_loss + cfg.w_refine_mano_hand_prior * l_rmano
                            r_log["rMANO"] = l_rmano.item()

                    # R9. MANO wrist orientation prior from HaMeR — compare
                    # wrist local rotation with MANO-derived target.
                    # Only applied on first frame; non-first frames skip MANO entirely.
                    if cfg.w_refine_mano_wrist_prior > 0 and self._mano_global_orient_left is not None and seq_i == 0:
                        l_rwrist = torch.tensor(0.0, device=cfg.device)
                        smpl_parents = self.smpl_model.parents
                        Rx180 = torch.tensor(
                            [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]],
                            device=cfg.device, dtype=torch.float32,
                        )
                        if frame_idx in self._mano_global_orient_left:
                            R_mano_l = axis_angle_to_rotmat_torch(
                                self._mano_global_orient_left[frame_idx])
                            R_mano_l = Rx180 @ R_mano_l
                            R_elbow_l = self._compute_parent_global_rotation(
                                smpl_orient_fix[0], body_pose_r[0], smpl_parents, side="left")
                            R_target_local_l = R_elbow_l.T @ R_mano_l
                            R_wrist_local_l = axis_angle_to_rotmat_torch(
                                body_pose_r[0, left_wrist_start:left_wrist_start+3])
                            l_rwrist = l_rwrist + (R_wrist_local_l - R_target_local_l).pow(2).sum()
                        if (self._mano_global_orient_right is not None
                                and frame_idx in self._mano_global_orient_right):
                            R_mano_r = axis_angle_to_rotmat_torch(
                                self._mano_global_orient_right[frame_idx])
                            R_mano_r = Rx180 @ R_mano_r
                            R_elbow_r = self._compute_parent_global_rotation(
                                smpl_orient_fix[0], body_pose_r[0], smpl_parents, side="right")
                            R_target_local_r = R_elbow_r.T @ R_mano_r
                            R_wrist_local_r = axis_angle_to_rotmat_torch(
                                body_pose_r[0, right_wrist_start:right_wrist_start+3])
                            l_rwrist = l_rwrist + (R_wrist_local_r - R_target_local_r).pow(2).sum()
                        if l_rwrist.item() > 0:
                            r_loss = r_loss + cfg.w_refine_mano_wrist_prior * l_rwrist
                            r_log["rWrst"] = l_rwrist.item()

                    r_log["rTot"] = r_loss.item()

                    # Record for loss curve plotting
                    if _do_debug or seq_i == 0:
                        _refine_loss_history.append(dict(r_log))

                    r_loss.backward()
                    refine_opt.step()

                    # Debug image for refinement stage
                    if (debug_dir is not None
                            and frame_bgr is not None
                            and r_it % cfg.debug_iter_interval == 0):
                        with torch.no_grad():
                            refine_debug_dir = debug_dir.parent / f"debug_refine_iterations_frame{seq_i}"
                            self._render_debug_iteration(
                                frame_bgr, K, human_verts_r, obj_verts_fix,
                                None, None,
                                r_log, r_it, refine_debug_dir,
                                smpl_orient=smpl_orient_fix,
                                smpl_pose=body_pose_r,
                                smpl_transl=smpl_transl_fix,
                                left_hand_pose=left_hand_refine,
                                right_hand_pose=right_hand_refine,
                                out_params=out_params,
                                seq_i=seq_i,
                                frame_idx=frame_idx,
                                obj_trans=obj_trans_fix,
                                R_obj=R_obj_fix,
                            )

                    # Report video frame for frame 0 (refinement stage)
                    if (seq_i == 0 and K is not None
                            and frame_bgr is not None
                            and r_it % cfg.debug_iter_interval == 0):
                        with torch.no_grad():
                            _vf = self._render_report_video_frame(
                                frame_bgr.shape[0], frame_bgr.shape[1], K,
                                human_verts_r, obj_verts_fix,
                                r_log, r_it, "Hand Refinement",
                                obj_trans=obj_trans_fix, R_obj=R_obj_fix,
                            )
                            _report_video_frames.append(_vf)

                # Plot loss curves for refinement stage
                if _do_debug and _refine_loss_history:
                    self._plot_loss_curves(
                        _refine_loss_history,
                        output_dir / f"loss_curves_refine_frame{seq_i}.png",
                        title=f"Refinement Stage Loss — Frame {seq_i}",
                    )

                # Copy refined hand poses back
                left_hand_pose = left_hand_refine
                right_hand_pose = right_hand_refine

                # Copy refined wrist joints back into body_pose
                with torch.no_grad():
                    smpl_pose = body_pose_fixed.clone()
                    smpl_pose[0, left_wrist_start:left_wrist_start+3] = left_wrist_refine
                    smpl_pose[0, right_wrist_start:right_wrist_start+3] = right_wrist_refine

            # Store optimised values back
            out_params["transl"][seq_i] = smpl_transl.detach().cpu().numpy().squeeze()
            out_params["global_orient"][seq_i] = smpl_orient.detach().cpu().numpy().squeeze()
            out_params["body_pose"][seq_i] = smpl_pose.detach().cpu().numpy().squeeze()
            if left_hand_pose is not None:
                out_params["left_hand_pose"][seq_i] = left_hand_pose.detach().cpu().numpy().squeeze()
            if right_hand_pose is not None:
                out_params["right_hand_pose"][seq_i] = right_hand_pose.detach().cpu().numpy().squeeze()

            if obj_map_idx is not None:
                R_opt = axis_angle_to_rotmat_torch(obj_aa).detach().cpu().numpy()
                t_opt = obj_trans.detach().cpu().numpy()
                pose_4x4 = np.eye(4)
                pose_4x4[:3, :3] = R_opt
                pose_4x4[:3, 3] = t_opt
                self.obj_poses[obj_map_idx] = pose_4x4
                obj_trans_list[obj_map_idx] = t_opt.copy()
                obj_aa_list[obj_map_idx] = rotmat_to_axis_angle(R_opt)

            prev_smpl_transl = smpl_transl.detach().clone()
            prev_smpl_orient = smpl_orient.detach().clone()
            prev_smpl_pose = smpl_pose.detach().clone()
            if left_hand_pose is not None:
                prev_left_hand = left_hand_pose.detach().clone()
                if seq_i == 0:
                    frame0_left_hand = left_hand_pose.detach().clone()
            if right_hand_pose is not None:
                prev_right_hand = right_hand_pose.detach().clone()
                if seq_i == 0:
                    frame0_right_hand = right_hand_pose.detach().clone()
            if obj_trans is not None:
                prev_obj_trans = obj_trans.detach().clone()
            if obj_aa is not None:
                prev_obj_aa = obj_aa.detach().clone()

            # Save contact pairing for locked contact and temporal consistency.
            if obj_verts is not None:
                with torch.no_grad():
                    _kw_tmp = build_smpl_kwargs(
                        out_params, seq_i, cfg.smpl_model_type,
                        self.smpl_model, cfg.device,
                    )
                    _kw_tmp["global_orient"] = smpl_orient
                    _kw_tmp["body_pose"] = smpl_pose
                    _kw_tmp["transl"] = smpl_transl
                    if left_hand_pose is not None:
                        _kw_tmp["left_hand_pose"] = left_hand_pose
                    if right_hand_pose is not None:
                        _kw_tmp["right_hand_pose"] = right_hand_pose
                    smpl_out_tmp = self.smpl_model(**_kw_tmp)
                    hv_gl = smpl_out_tmp.vertices[0]  # OpenGL space

                    R_obj_end = axis_angle_to_rotmat_torch(obj_aa)
                    obj_verts_can_tmp = torch.as_tensor(
                        self.obj_canonical_verts, device=cfg.device,
                        dtype=torch.float32,
                    )
                    # obj_pose is already OpenGL — no cam_to_opengl needed
                    obj_verts_gl = obj_verts_can_tmp @ R_obj_end.T + obj_trans
                    # human verts and obj_trans are both in OpenGL space
                    hv_gl_for_can = hv_gl  # already OpenGL

                    # Distance threshold for determining actual contact.
                    _lock_dist_thresh = cfg.lock_contact_threshold

                    # -- Left hand --
                    if (self.human_contact_idx_left.shape[0] > 0
                            and self.object_contact_idx_left.shape[0] > 0):
                        h_pts_gl = hv_gl[self.human_contact_idx_left]
                        o_pts_gl = obj_verts_gl[self.object_contact_idx_left]
                        # Nearest-neighbour pairing
                        pair_dists = torch.cdist(
                            h_pts_gl.unsqueeze(0), o_pts_gl.unsqueeze(0),
                        ).squeeze(0)
                        nn_dists, nn_obj_local = pair_dists.min(dim=1)
                        nn_obj_global = self.object_contact_idx_left[nn_obj_local]
                        rel_disp = (h_pts_gl - obj_verts_gl[nn_obj_global]).detach().clone()

                        # Filter to only actually-contacting pairs
                        in_contact_mask = nn_dists < _lock_dist_thresh

                        if seq_i == 0 and cfg.lock_contact_from_frame0:
                            if in_contact_mask.any():
                                locked_h_idx = self.human_contact_idx_left[in_contact_mask].clone()
                                locked_o_idx = nn_obj_global[in_contact_mask].clone()
                                locked_disp = rel_disp[in_contact_mask]
                                frame0_lock_left = {
                                    "human_idx": locked_h_idx,
                                    "obj_idx": locked_o_idx,
                                    "rel_disp": locked_disp,
                                }
                                print(f"[lock_contact] Saved frame0 LEFT: "
                                      f"{locked_disp.shape[0]} pairs "
                                      f"(of {h_pts_gl.shape[0]} contactable, "
                                      f"thresh={_lock_dist_thresh:.4f}), "
                                      f"mean_disp={locked_disp.mean(0).tolist()}")
                            else:
                                print(f"[lock_contact] frame0 LEFT: "
                                      f"0 of {h_pts_gl.shape[0]} contactable "
                                      f"verts within thresh={_lock_dist_thresh:.4f}")

                        # Canonical-space positions for temporal contact loss.
                        # When lock_contact is on, temporal contact is skipped
                        # for seq_i>0 anyway, so we store filtered positions.
                        # Otherwise, store all contactable verts for compat.
                        if cfg.lock_contact_from_frame0:
                            if in_contact_mask.any():
                                lc_gl = hv_gl_for_can[self.human_contact_idx_left[in_contact_mask]]
                                prev_contact_left_can = (
                                    (lc_gl - obj_trans) @ R_obj_end
                                ).detach().clone()
                        else:
                            lc_gl = hv_gl_for_can[self.human_contact_idx_left]
                            prev_contact_left_can = (
                                (lc_gl - obj_trans) @ R_obj_end
                            ).detach().clone()

                    # -- Right hand --
                    if (self.human_contact_idx_right.shape[0] > 0
                            and self.object_contact_idx_right.shape[0] > 0):
                        h_pts_gl = hv_gl[self.human_contact_idx_right]
                        o_pts_gl = obj_verts_gl[self.object_contact_idx_right]
                        pair_dists = torch.cdist(
                            h_pts_gl.unsqueeze(0), o_pts_gl.unsqueeze(0),
                        ).squeeze(0)
                        nn_dists, nn_obj_local = pair_dists.min(dim=1)
                        nn_obj_global = self.object_contact_idx_right[nn_obj_local]
                        rel_disp = (h_pts_gl - obj_verts_gl[nn_obj_global]).detach().clone()

                        # Filter to only actually-contacting pairs
                        in_contact_mask = nn_dists < _lock_dist_thresh

                        if seq_i == 0 and cfg.lock_contact_from_frame0:
                            if in_contact_mask.any():
                                locked_h_idx = self.human_contact_idx_right[in_contact_mask].clone()
                                locked_o_idx = nn_obj_global[in_contact_mask].clone()
                                locked_disp = rel_disp[in_contact_mask]
                                frame0_lock_right = {
                                    "human_idx": locked_h_idx,
                                    "obj_idx": locked_o_idx,
                                    "rel_disp": locked_disp,
                                }
                                print(f"[lock_contact] Saved frame0 RIGHT: "
                                      f"{locked_disp.shape[0]} pairs "
                                      f"(of {h_pts_gl.shape[0]} contactable, "
                                      f"thresh={_lock_dist_thresh:.4f}), "
                                      f"mean_disp={locked_disp.mean(0).tolist()}")
                            else:
                                print(f"[lock_contact] frame0 RIGHT: "
                                      f"0 of {h_pts_gl.shape[0]} contactable "
                                      f"verts within thresh={_lock_dist_thresh:.4f}")

                        # Canonical-space positions for temporal contact loss
                        if cfg.lock_contact_from_frame0:
                            if in_contact_mask.any():
                                rc_gl = hv_gl_for_can[self.human_contact_idx_right[in_contact_mask]]
                                prev_contact_right_can = (
                                    (rc_gl - obj_trans) @ R_obj_end
                                ).detach().clone()
                        else:
                            rc_gl = hv_gl_for_can[self.human_contact_idx_right]
                            prev_contact_right_can = (
                                (rc_gl - obj_trans) @ R_obj_end
                            ).detach().clone()

                    # Render locked contact debug visualisation for frame 0.
                    if (seq_i == 0 and cfg.lock_contact_from_frame0
                            and K is not None
                            and (frame0_lock_left is not None
                                 or frame0_lock_right is not None)):
                        self._render_locked_contact_debug(
                            hv_gl.detach().cpu().numpy(),
                            obj_verts_gl.detach().cpu().numpy(),
                            frame0_lock_left, frame0_lock_right,
                            K, frame_bgr.shape[0] if frame_bgr is not None else 720,
                            frame_bgr.shape[1] if frame_bgr is not None else 1280,
                            output_dir,
                        )

            # Report video for frame 0 (encodes all collected frames)
            if seq_i == 0 and _report_video_frames:
                self._encode_report_video(
                    _report_video_frames,
                    output_dir / "report_frame0.mp4",
                    fps=10,
                )

            # Preview
            if cfg.render_preview:
                self._render_frame_preview(
                    out_params, seq_i, frame_idx, self.obj_poses, preview_dir,
                )

            # Export per-frame meshes & poses incrementally
            self._export_frame_results(
                out_params, seq_i, frame_idx, self.obj_poses, output_dir,
            )

        return out_params, self.obj_poses

    # ------------------------------------------------------------------
    # Save results
    # ------------------------------------------------------------------

    def save_results(
        self,
        out_params: dict[str, np.ndarray],
        obj_poses: list[np.ndarray],
    ) -> None:
        """Save optimised SMPL params and object poses."""
        output_dir = Path(self.cfg.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # SMPL params
        save_dict = dict(out_params)
        save_dict["frame_indices"] = self.frame_indices
        smpl_out = output_dir / "smpl_params_optimized.npz"
        np.savez_compressed(str(smpl_out), **save_dict)
        print(f"Saved optimized SMPL params: {smpl_out}")

        # Object poses
        pose_out_dir = output_dir / "object_poses"
        pose_out_dir.mkdir(parents=True, exist_ok=True)
        for i, (pose, fid) in enumerate(zip(obj_poses, self.obj_frame_ids)):
            np.savetxt(str(pose_out_dir / f"{fid:06d}.txt"), pose, fmt="%.10f")
        print(f"Saved {len(obj_poses)} object poses to {pose_out_dir}")

        # Export posed meshes (obj_pose is already OpenGL — apply directly)
        import trimesh
        mesh_out_dir = output_dir / "posed_object_meshes"
        mesh_out_dir.mkdir(parents=True, exist_ok=True)
        for i, (pose, fid) in enumerate(zip(obj_poses, self.obj_frame_ids)):
            mesh_copy = self.obj_canonical_mesh.copy()
            mesh_copy.apply_transform(pose)
            mesh_copy.export(str(mesh_out_dir / f"{fid:06d}.ply"), file_type="ply")
        print(f"Exported posed meshes to {mesh_out_dir}")

    # ------------------------------------------------------------------
    # Preview video
    # ------------------------------------------------------------------

    def render_preview_video(self) -> None:
        """Assemble per-frame preview images (already exported during optimize)
        into an mp4 video."""
        import subprocess
        cfg = self.cfg
        output_dir = Path(cfg.output_dir)
        preview_dir = output_dir / "preview_frames"

        if not preview_dir.exists():
            print("No preview_frames directory found, skipping video assembly.")
            return

        frames = sorted(preview_dir.glob("frame_*.png"))
        if len(frames) == 0:
            print("No preview frame images found, skipping video assembly.")
            return

        print(f"Assembling {len(frames)} preview frames into video...")

        list_file = preview_dir / "_ffmpeg_list.txt"
        with open(list_file, "w") as f:
            for p in frames:
                f.write(f"file '{p.name}'\n")
                f.write(f"duration {1.0 / cfg.preview_fps:.6f}\n")

        mp4 = output_dir / "contact_opt_preview.mp4"
        cmd = [
            "ffmpeg", "-y",
            "-f", "concat",
            "-safe", "0",
            "-i", str(list_file),
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-vsync", "vfr",
            str(mp4),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        list_file.unlink(missing_ok=True)
        print(f"Preview video: {mp4}")

