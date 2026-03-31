"""Object alignment via ICP + Chamfer optimization.

Ported from TraceHOI/align_4d.py. Produces per-frame SE(3) 4x4 pose matrices
relative to the canonical object mesh, compatible with mocap-hoi4d's
ObjectPoseSequence format.

Frame 0: 7-DOF similarity alignment (rotation + translation + scale).
         Scale is baked into the canonical mesh, yielding a "scaled canonical mesh".
Frames 1+: 6-DOF rigid alignment (rotation + translation, scale fixed).
"""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import trimesh
from scipy.optimize import minimize
from scipy.spatial import KDTree
from scipy.spatial.transform import Rotation as Rot

from mocap_hoi4d.core.types import CoordSys, ObjectPoseSequence

np.random.seed(42)


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

def apply_rigid(
    points: np.ndarray,
    rotvec: np.ndarray,
    translation: np.ndarray,
    scale: float = 1.0,
) -> np.ndarray:
    """Apply similarity transform: p' = s * R(rotvec) @ p + t."""
    rot = Rot.from_rotvec(rotvec).as_matrix()
    return float(scale) * (rot @ points.T).T + translation


def extract_target_pointcloud(
    pointmap: np.ndarray,
    mask: np.ndarray,
    pct_range: tuple[float, float] = (5, 95),
) -> np.ndarray:
    """Extract and filter target points from a pointmap under a mask."""
    valid = np.isfinite(pointmap).all(axis=-1) & (pointmap[:, :, 2] > 0.1)
    combined = valid & mask
    pts = pointmap[combined]
    if len(pts) == 0:
        return pts
    zlo, zhi = np.percentile(pts[:, 2], pct_range)
    keep = (pts[:, 2] >= zlo) & (pts[:, 2] <= zhi)
    return pts[keep]


def _estimate_initial_scale(src: np.ndarray, tgt: np.ndarray) -> float:
    """Estimate scale from the ratio of point cloud extents."""
    src_extent = np.percentile(src, 95, axis=0) - np.percentile(src, 5, axis=0)
    tgt_extent = np.percentile(tgt, 95, axis=0) - np.percentile(tgt, 5, axis=0)
    ratios = tgt_extent / np.maximum(src_extent, 1e-8)
    return float(np.median(ratios))


def _build_candidate_rotations() -> list[np.ndarray]:
    """Build candidate initial rotations covering major orientations."""
    candidates = [np.eye(3)]
    for axis in [[1, 0, 0], [0, 1, 0], [0, 0, 1]]:
        for angle_deg in [90, 180, 270]:
            candidates.append(Rot.from_rotvec(
                np.array(axis, dtype=float) * np.radians(angle_deg)
            ).as_matrix())
    for angle_deg in [45, 135, 225, 315]:
        candidates.append(Rot.from_rotvec(
            np.array([0, 1, 0], dtype=float) * np.radians(angle_deg)
        ).as_matrix())
    return candidates


def load_mask(path: str | Path) -> np.ndarray:
    from PIL import Image
    return np.array(Image.open(path).convert("L")) > 0


def load_mesh(path: str | Path) -> trimesh.Trimesh:
    loaded = trimesh.load(path, process=False)
    if isinstance(loaded, trimesh.Scene):
        meshes = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh)]
        if not meshes:
            raise ValueError(f"No mesh geometry in {path}")
        return trimesh.util.concatenate(meshes)
    if isinstance(loaded, trimesh.Trimesh):
        return loaded
    return trimesh.Trimesh(vertices=np.asarray(loaded.vertices))


# ---------------------------------------------------------------------------
# Core alignment function
# ---------------------------------------------------------------------------

def optimize_object_rigid(
    obj_verts: np.ndarray,
    target_pts: np.ndarray,
    n_obj_sample: int = 5000,
    icp_threshold: float = 0.05,
    max_iter: int = 500,
    fix_scale: bool = False,
    init_rotvec: np.ndarray | None = None,
    init_translation: np.ndarray | None = None,
    init_scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, float, dict]:
    """Similarity alignment via multi-start ICP + Chamfer refinement.

    For first-frame (fix_scale=False): estimate scale + multi-start ICP + 7-DOF Chamfer.
    For per-frame (fix_scale=True): single ICP from prev frame + 6-DOF Chamfer.
    """
    pts = obj_verts.copy()
    target = target_pts.copy()

    if len(target) < 10:
        print("  WARNING: Too few target points for object alignment")
        return np.zeros(3), np.zeros(3), 1.0, {"error": "Too few targets"}

    # Subsample source for speed
    if len(pts) > n_obj_sample:
        idx = np.random.default_rng(0).choice(len(pts), n_obj_sample, replace=False)
        pts_sub = pts[idx]
    else:
        pts_sub = pts.copy()

    src_center = pts_sub.mean(axis=0)
    tgt_center = target.mean(axis=0)

    tgt_pcd = o3d.geometry.PointCloud()
    tgt_pcd.points = o3d.utility.Vector3dVector(target)

    if init_rotvec is not None and init_translation is not None:
        # Per-frame tracking: single ICP from previous frame
        pts_pre = apply_rigid(pts_sub, init_rotvec, init_translation, init_scale)

        src_pcd = o3d.geometry.PointCloud()
        src_pcd.points = o3d.utility.Vector3dVector(pts_pre)

        icp_result = o3d.pipelines.registration.registration_icp(
            src_pcd, tgt_pcd,
            max_correspondence_distance=icp_threshold,
            init=np.eye(4),
            estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(),
            criteria=o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=200),
        )
        T_icp = icp_result.transformation
        R_init = Rot.from_rotvec(init_rotvec).as_matrix()
        best_R = T_icp[:3, :3] @ R_init
        best_t = T_icp[:3, :3] @ init_translation + T_icp[:3, 3]
        best_s = init_scale
        best_fitness = icp_result.fitness
    else:
        # First-frame: estimate scale + multi-start ICP
        est_scale = _estimate_initial_scale(pts_sub, target)
        print(f"  Initial scale estimate from extents: {est_scale:.6f}")

        pts_centered = pts_sub - src_center
        pts_scaled = pts_centered * est_scale

        candidate_rotations = _build_candidate_rotations()
        icp_candidates = []

        for R_cand in candidate_rotations:
            pts_rotated = (R_cand @ pts_scaled.T).T + tgt_center

            src_pcd = o3d.geometry.PointCloud()
            src_pcd.points = o3d.utility.Vector3dVector(pts_rotated)

            icp_result = o3d.pipelines.registration.registration_icp(
                src_pcd, tgt_pcd,
                max_correspondence_distance=icp_threshold,
                init=np.eye(4),
                estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(),
                criteria=o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=200),
            )

            T_icp = icp_result.transformation
            R_total = T_icp[:3, :3] @ R_cand
            t_total = T_icp[:3, :3] @ (tgt_center - R_cand @ (est_scale * src_center)) + T_icp[:3, 3]

            icp_candidates.append({
                "R": R_total, "t": t_total, "s": est_scale,
                "fitness": float(icp_result.fitness),
                "rmse": float(icp_result.inlier_rmse),
            })

        best_cand = max(icp_candidates, key=lambda c: c["fitness"])
        best_R = best_cand["R"]
        best_t = best_cand["t"]
        best_s = best_cand["s"]
        best_fitness = best_cand["fitness"]

        top3 = sorted(icp_candidates, key=lambda c: -c["fitness"])[:3]
        print("  ICP candidates (top 3 by fitness):")
        for c in top3:
            angle = float(np.linalg.norm(Rot.from_matrix(c["R"]).as_rotvec()) * 180 / np.pi)
            print(f"    fitness={c['fitness']:.4f}, rmse={c['rmse']:.6f}, rot={angle:.0f}")

    best_R = np.array(best_R, dtype=np.float64, copy=True, order="C")
    combined_rotvec = Rot.from_matrix(best_R).as_rotvec()
    combined_t = best_t
    cur_scale = best_s

    # Chamfer refinement
    tree_tgt = KDTree(target)

    def chamfer_bidir(rv, t, s):
        transformed = apply_rigid(pts_sub, rv, t, s)
        d_s2t, _ = tree_tgt.query(transformed)
        tree_s = KDTree(transformed)
        d_t2s, _ = tree_s.query(target)
        return 0.4 * d_s2t.mean() + 0.6 * d_t2s.mean()

    if fix_scale:
        def objective(params):
            rv, t = params[:3], params[3:6]
            return chamfer_bidir(rv, t, cur_scale)
        x0 = np.concatenate([combined_rotvec, combined_t])
    else:
        def objective(params):
            rv, t, s = params[:3], params[3:6], params[6]
            if s < 0.01 or s > 100.0:
                return 1e6
            return chamfer_bidir(rv, t, s)
        x0 = np.concatenate([combined_rotvec, combined_t, [cur_scale]])

    res = minimize(
        objective, x0, method="Nelder-Mead",
        options={"maxiter": max_iter, "xatol": 1e-5, "fatol": 1e-7},
    )

    best_rv = res.x[:3]
    best_t_final = res.x[3:6]
    best_s_final = float(np.clip(res.x[6], 0.01, 100.0)) if not fix_scale else cur_scale

    cd_before = chamfer_bidir(combined_rotvec, combined_t, cur_scale)
    cd_after = chamfer_bidir(best_rv, best_t_final, best_s_final)
    rot_deg = float(np.linalg.norm(best_rv) * 180 / np.pi)

    info = {
        "rotvec": best_rv.tolist(),
        "translation": best_t_final.tolist(),
        "scale": best_s_final,
        "rotation_deg": rot_deg,
        "chamfer_before": float(cd_before),
        "chamfer_after": float(cd_after),
        "icp_fitness": float(best_fitness),
        "optim_success": bool(res.success),
    }
    print(f"  Object align: chamfer {cd_before:.6f} -> {cd_after:.6f}, "
          f"rot={rot_deg:.1f}, scale={best_s_final:.6f}")
    return best_rv, best_t_final, best_s_final, info


# ---------------------------------------------------------------------------
# Sequence alignment entry point
# ---------------------------------------------------------------------------

def align_object_sequence(
    canonical_mesh_path: str,
    pointmaps: np.ndarray,
    object_masks_dir: str,
    output_dir: str,
    meta: dict,
    n_obj_sample: int = 5000,
    icp_threshold: float = 0.05,
    chamfer_max_iter: int = 500,
) -> tuple[ObjectPoseSequence, str | None]:
    """Align canonical object mesh to Track4World pointmaps across all frames.

    Returns
    -------
    object_poses : Per-frame SE(3) poses (in OPENGL coords).
    scaled_mesh_path : Path to the scaled canonical mesh (scale baked in from frame 0).
    """
    T, H_inf, W_inf, _ = pointmaps.shape

    # Load canonical mesh
    mesh = load_mesh(canonical_mesh_path)
    obj_verts = np.asarray(mesh.vertices, dtype=np.float64)

    # Load object masks
    mask_files = sorted(Path(object_masks_dir).glob("*.png"))

    def load_mask_at_inf_res(mask_path: Path) -> np.ndarray:
        m = load_mask(mask_path)
        if m.shape != (H_inf, W_inf):
            m = cv2.resize(
                m.astype(np.uint8) * 255, (W_inf, H_inf),
                interpolation=cv2.INTER_NEAREST,
            ) > 0
        return m

    # Output directories
    pose_dir = os.path.join(output_dir, "track4world_poses")
    os.makedirs(pose_dir, exist_ok=True)

    poses_4x4 = []

    # ── Frame 0: 7-DOF alignment ─────────────────────────────────────
    print("\n--- Frame 0: Object 7-DOF Alignment ---")
    if mask_files:
        obj_mask_0 = load_mask_at_inf_res(mask_files[0])
    else:
        obj_mask_0 = np.ones((H_inf, W_inf), dtype=bool)

    obj_target_0 = extract_target_pointcloud(pointmaps[0], obj_mask_0, pct_range=(10, 90))
    print(f"  Object target points: {len(obj_target_0)}")

    rotvec_0, trans_0, scale_0, info_0 = optimize_object_rigid(
        obj_verts, obj_target_0,
        n_obj_sample=n_obj_sample,
        icp_threshold=icp_threshold,
        max_iter=chamfer_max_iter,
        fix_scale=False,
    )

    # Bake scale into canonical mesh
    scaled_verts = obj_verts * scale_0
    if hasattr(mesh, 'faces') and mesh.faces is not None and len(mesh.faces) > 0:
        scaled_mesh = trimesh.Trimesh(vertices=scaled_verts, faces=mesh.faces, process=False)
    else:
        scaled_mesh = trimesh.Trimesh(vertices=scaled_verts, process=False)

    scaled_mesh_path = os.path.join(output_dir, "canonical_mesh_scaled.ply")
    scaled_mesh.export(scaled_mesh_path)
    print(f"  Saved scaled canonical mesh: {scaled_mesh_path}")

    # Frame 0 pose: p' = s*R@p + t = R@(s*p) + t
    # Since we baked scale into the mesh, the pose is now pure rigid:
    # T[0] = [[R0, t0], [0, 1]]
    R_0 = Rot.from_rotvec(rotvec_0).as_matrix()
    T_0 = np.eye(4)
    T_0[:3, :3] = R_0
    T_0[:3, 3] = trans_0
    poses_4x4.append(T_0)
    np.savetxt(os.path.join(pose_dir, "pose_0000.txt"), T_0)

    # ── Frames 1..T-1: 6-DOF tracking ────────────────────────────────
    prev_rv = rotvec_0.copy()
    prev_t = trans_0.copy()

    for t in range(1, T):
        print(f"\n  Frame {t}/{T-1}:")

        if t < len(mask_files):
            obj_mask_t = load_mask_at_inf_res(mask_files[t])
        else:
            obj_mask_t = np.ones((H_inf, W_inf), dtype=bool)

        obj_target_t = extract_target_pointcloud(
            pointmaps[t], obj_mask_t, pct_range=(10, 90)
        )

        if len(obj_target_t) < 10:
            print(f"    Too few target points ({len(obj_target_t)}), reusing prev pose")
            rv_t, t_t = prev_rv, prev_t
        else:
            # Align the scaled mesh (scale already baked in, so fix_scale=True)
            rv_t, t_t, _, info_t = optimize_object_rigid(
                scaled_verts,
                obj_target_t,
                n_obj_sample=n_obj_sample,
                icp_threshold=icp_threshold,
                max_iter=chamfer_max_iter,
                fix_scale=True,
                init_rotvec=prev_rv,
                init_translation=prev_t,
                init_scale=1.0,
            )
            prev_rv = rv_t.copy()
            prev_t = t_t.copy()

        R_t = Rot.from_rotvec(rv_t).as_matrix()
        T_t = np.eye(4)
        T_t[:3, :3] = R_t
        T_t[:3, 3] = t_t
        poses_4x4.append(T_t)
        np.savetxt(os.path.join(pose_dir, f"pose_{t:04d}.txt"), T_t)

    poses_arr = np.stack(poses_4x4, axis=0)
    print(f"\nObject alignment complete: {len(poses_4x4)} frames")

    obj_pose_seq = ObjectPoseSequence(
        poses_4x4=poses_arr,
        canonical_mesh_path=scaled_mesh_path,
        coord_sys=CoordSys.OPENGL,
    )

    return obj_pose_seq, scaled_mesh_path
