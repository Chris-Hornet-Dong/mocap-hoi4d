"""Extract MANO hand parameters from video frames using HaMeR.

HaMeR (Hand Mesh Recovery) provides state-of-the-art hand mesh reconstruction
from monocular images.  This module uses HaMeR to detect hands and extract
MANO hand parameters (hand_pose, global_orient, betas) that can be directly
consumed by SMPL-X models.

HaMeR internally:
  1. Detects persons with Detectron2 (ViTDet).
  2. Detects body keypoints with ViTPose, from which hand bounding boxes are
     derived.
  3. Reconstructs MANO hand meshes and regresses 3D joints.

When ``smpl_params_file`` is provided, SMPL-X hand joints are projected to
2D to identify which detected hand corresponds to left/right (instead of
heuristic x-position rules), improving accuracy in ambiguous cases.

Output .npz keys:
    frame_indices            : (N,)    int32
    left_detected            : (N,)    bool
    right_detected           : (N,)    bool
    left_mano_hand_pose      : (N, 45) float32  15 joints × 3 axis-angle
    right_mano_hand_pose     : (N, 45) float32
    left_mano_global_orient  : (N, 3)  float32  wrist global orientation
    right_mano_global_orient : (N, 3)  float32
    left_mano_betas          : (N, 10) float32  MANO shape coefficients
    right_mano_betas         : (N, 10) float32
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
from tqdm import tqdm


# ── SMPL-guided hand assignment ──────────────────────────────────────────

def _compute_smpl_hand_positions(
    smpl_params_file: str,
    depth_dir: str,
    smpl_model_path: str,
    smpl_model_type: str = "smplx",
    gender: str = "neutral",
    device: str = "cuda",
) -> tuple[dict, tuple[int, int]]:
    """Project SMPL-X wrist joints to 2D for left/right hand assignment.

    Returns:
        positions: dict mapping frame_index -> {
            "left_wrist_2d":  (2,) pixel coords in depth resolution,
            "right_wrist_2d": (2,) pixel coords in depth resolution,
        }
        depth_resolution: (width, height) of the depth maps used for projection.
    """
    import smplx

    loaded = np.load(smpl_params_file, allow_pickle=True)
    params = {k: loaded[k] for k in loaded}

    if "frame_indices" in params:
        frame_indices = params["frame_indices"].astype(np.int32)
    elif "frame_names" in params:
        frame_re = re.compile(r"(\d+)")
        frame_indices = np.array([
            int(frame_re.search(str(fn)).group(1))
            for fn in params["frame_names"]
        ], dtype=np.int32)
    else:
        n = next(v.shape[0] for v in params.values()
                 if hasattr(v, "shape") and len(v.shape) >= 1)
        frame_indices = np.arange(n, dtype=np.int32)

    depth_files = {}
    for p in sorted(Path(depth_dir).glob("frame_*.npz")):
        m = re.search(r"(\d+)", p.stem)
        if m:
            depth_files[int(m.group(1))] = p

    model = smplx.create(
        model_path=smpl_model_path,
        model_type=smpl_model_type,
        gender=gender,
        ext="npz",
        num_betas=10,
        use_pca=False,
        flat_hand_mean=False,
        batch_size=1,
    ).to(device)

    # SMPL-X wrist joint indices
    LEFT_WRIST = 20
    RIGHT_WRIST = 21

    positions = {}
    depth_res = None
    for i in range(len(frame_indices)):
        fidx = int(frame_indices[i])
        if fidx not in depth_files:
            continue

        depth_data = np.load(str(depth_files[fidx]))
        if "intrinsics_denormalized" in depth_data:
            K = depth_data["intrinsics_denormalized"].reshape(3, 3)
        elif "intrinsics" in depth_data:
            h, w = depth_data["depth"].shape[:2]
            k = depth_data["intrinsics"].reshape(3, 3).astype(np.float64)
            K = np.array([[k[0, 0] * w, 0, k[0, 2] * w],
                          [0, k[1, 1] * h, k[1, 2] * h],
                          [0, 0, 1]], dtype=np.float64)
        else:
            continue

        if depth_res is None:
            dh, dw = depth_data["depth"].shape[:2]
            depth_res = (dw, dh)

        feed = {}
        for key in ("global_orient", "transl", "body_pose", "betas",
                     "left_hand_pose", "right_hand_pose", "expression"):
            if key in params:
                val = params[key][i:i + 1]
                feed[key] = torch.as_tensor(val, device=device,
                                            dtype=torch.float32)

        with torch.no_grad():
            output = model(**feed, return_verts=False)
            joints = output.joints[0].cpu().numpy()  # (J, 3) OpenGL

        def _project(joint_idx):
            pt = joints[joint_idx].copy()
            pt[1] *= -1  # y flip
            pt[2] *= -1  # z flip
            z = max(pt[2], 1e-6)
            u = K[0, 0] * pt[0] / z + K[0, 2]
            v = K[1, 1] * pt[1] / z + K[1, 2]
            return np.array([u, v], dtype=np.float64)

        positions[fidx] = {
            "left_wrist_2d": _project(LEFT_WRIST),
            "right_wrist_2d": _project(RIGHT_WRIST),
        }

    print(f"Computed SMPL wrist positions for {len(positions)} frames")
    if depth_res is None:
        depth_res = (480, 480)  # fallback
    return positions, depth_res


# ── HaMeR setup helpers ──────────────────────────────────────────────────

def _setup_hamer(hamer_dir: str, checkpoint: str, body_detector: str,
                 device: torch.device):
    """Load HaMeR model, Detectron2 detector, and ViTPose keypoint model.

    We add ``hamer_dir`` to sys.path so that HaMeR's own imports work,
    then import its modules.

    HaMeR internally uses relative paths (e.g. ``_DATA/hamer_ckpts/...``,
    ``./third-party/ViTPose/...``) resolved against the current working
    directory, so we temporarily ``chdir`` into *hamer_dir* during setup
    and restore the original cwd afterwards.
    """
    hamer_dir = str(Path(hamer_dir).resolve())
    if hamer_dir not in sys.path:
        sys.path.insert(0, hamer_dir)

    prev_cwd = os.getcwd()
    os.chdir(hamer_dir)
    try:
        from hamer.configs import CACHE_DIR_HAMER
        from hamer.models import HAMER, load_hamer, DEFAULT_CHECKPOINT
        from hamer.utils import recursive_to
        from hamer.datasets.vitdet_dataset import ViTDetDataset
        from hamer.utils.renderer import cam_crop_to_full

        ckpt = checkpoint or DEFAULT_CHECKPOINT
        model, model_cfg = load_hamer(ckpt)
        model = model.to(device)
        model.eval()

        # Detector
        from hamer.utils.utils_detectron2 import DefaultPredictor_Lazy
        if body_detector == "vitdet":
            from detectron2.config import LazyConfig
            import hamer as hamer_pkg
            cfg_path = (Path(hamer_pkg.__file__).parent / "configs" /
                        "cascade_mask_rcnn_vitdet_h_75ep.py")
            det_cfg = LazyConfig.load(str(cfg_path))
            det_cfg.train.init_checkpoint = (
                "https://dl.fbaipublicfiles.com/detectron2/ViTDet/COCO/"
                "cascade_mask_rcnn_vitdet_h/f328730692/model_final_f05665.pkl"
            )
            for i in range(3):
                det_cfg.model.roi_heads.box_predictors[i].test_score_thresh = 0.25
            detector = DefaultPredictor_Lazy(det_cfg)
        else:
            from detectron2 import model_zoo
            from detectron2.config import get_cfg
            det_cfg = model_zoo.get_config(
                "new_baselines/mask_rcnn_regnety_4gf_dds_FPN_400ep_LSJ.py",
                trained=True,
            )
            det_cfg.model.roi_heads.box_predictor.test_score_thresh = 0.5
            det_cfg.model.roi_heads.box_predictor.test_nms_thresh = 0.4
            detector = DefaultPredictor_Lazy(det_cfg)

        # ViTPose
        from vitpose_model import ViTPoseModel
        cpm = ViTPoseModel(device)
    finally:
        os.chdir(prev_cwd)

    return model, model_cfg, detector, cpm


def _run_hamer_on_frame(
    img_cv2: np.ndarray,
    model,
    model_cfg,
    detector,
    cpm,
    device: torch.device,
    rescale_factor: float = 2.0,
    min_det_score: float = 0.5,
    min_hand_kp_count: int = 3,
):
    """Run HaMeR on a single frame.

    Returns list of dicts, each with:
        "wrist_2d":       (2,) pixel coords of wrist keypoint
        "is_right":       bool
        "score":          float (detection confidence proxy)
        "mano_hand_pose": (45,) axis-angle hand pose (15 joints × 3)
        "mano_global_orient": (3,) axis-angle global orient
        "mano_betas":     (10,) shape coefficients
    """
    from hamer.utils import recursive_to
    from hamer.datasets.vitdet_dataset import ViTDetDataset
    from hamer.utils.renderer import cam_crop_to_full

    det_out = detector(img_cv2)
    img_rgb = img_cv2[:, :, ::-1].copy()

    det_instances = det_out["instances"]
    valid_idx = ((det_instances.pred_classes == 0) &
                 (det_instances.scores > min_det_score))
    pred_bboxes = det_instances.pred_boxes.tensor[valid_idx].cpu().numpy()
    pred_scores = det_instances.scores[valid_idx].cpu().numpy()

    if len(pred_bboxes) == 0:
        return []

    # ViTPose body keypoints
    vitposes_out = cpm.predict_pose(
        img_rgb,
        [np.concatenate([pred_bboxes, pred_scores[:, None]], axis=1)],
    )

    bboxes = []
    is_right_list = []

    for vitposes in vitposes_out:
        left_hand_keyp = vitposes["keypoints"][-42:-21]
        right_hand_keyp = vitposes["keypoints"][-21:]

        for keyp, right_flag in [(left_hand_keyp, 0), (right_hand_keyp, 1)]:
            valid = keyp[:, 2] > 0.5
            if valid.sum() > min_hand_kp_count:
                bbox = [keyp[valid, 0].min(), keyp[valid, 1].min(),
                        keyp[valid, 0].max(), keyp[valid, 1].max()]
                bboxes.append(bbox)
                is_right_list.append(right_flag)

    if len(bboxes) == 0:
        return []

    boxes = np.stack(bboxes)
    right_arr = np.array(is_right_list)

    dataset = ViTDetDataset(model_cfg, img_cv2, boxes, right_arr,
                            rescale_factor=rescale_factor)
    dataloader = torch.utils.data.DataLoader(
        dataset, batch_size=8, shuffle=False, num_workers=0,
    )

    results = []
    for batch in dataloader:
        batch = recursive_to(batch, device)
        with torch.no_grad():
            out = model(batch)

        multiplier = 2 * batch["right"] - 1
        pred_cam = out["pred_cam"]
        pred_cam[:, 1] = multiplier * pred_cam[:, 1]
        box_center = batch["box_center"].float()
        box_size = batch["box_size"].float()
        img_size = batch["img_size"].float()
        scaled_focal = (model_cfg.EXTRA.FOCAL_LENGTH /
                        model_cfg.MODEL.IMAGE_SIZE * img_size.max())
        pred_cam_t_full = cam_crop_to_full(
            pred_cam, box_center, box_size, img_size, scaled_focal,
        ).detach().cpu().numpy()

        # HaMeR outputs 21 joints in OpenPose hand order
        pred_kp_3d = out["pred_keypoints_3d"].detach()  # (B, 21, 3)

        # MANO parameters: global_orient (B,1,3,3), hand_pose (B,15,3,3), betas (B,10)
        pred_mano = out["pred_mano_params"]
        pred_global_orient = pred_mano["global_orient"].detach()  # (B, 1, 3, 3)
        pred_hand_pose = pred_mano["hand_pose"].detach()          # (B, 15, 3, 3)
        pred_betas = pred_mano["betas"].detach()                  # (B, 10)

        batch_size = pred_kp_3d.shape[0]
        for n in range(batch_size):
            is_right_n = int(batch["right"][n].item())

            # Get wrist 3D coord and project to 2D for assignment
            kp3d = pred_kp_3d[n].clone()  # (21, 3)
            kp3d[:, 0] = (2 * is_right_n - 1) * kp3d[:, 0]

            cam_t = pred_cam_t_full[n]  # (3,)
            cam_t_tensor = torch.tensor(cam_t, device=kp3d.device,
                                        dtype=kp3d.dtype)

            focal = scaled_focal.item()
            img_w = img_size[n, 0].item()
            img_h = img_size[n, 1].item()
            cx = img_w / 2.0
            cy = img_h / 2.0

            # Project wrist (index 0) to 2D for assignment
            wrist_3d = kp3d[0] + cam_t_tensor
            z_val = wrist_3d[2].clamp(min=1e-6)
            wrist_u = (focal * wrist_3d[0] / z_val + cx).item()
            wrist_v = (focal * wrist_3d[1] / z_val + cy).item()

            det_score = float(pred_scores.min()) if len(pred_scores) > 0 else 0.5

            # Convert MANO rotmat params to axis-angle for SMPL-X compatibility.
            go_rotmat = pred_global_orient[n, 0]  # (3, 3)
            hp_rotmat = pred_hand_pose[n]          # (15, 3, 3)
            betas_n = pred_betas[n].cpu().numpy()  # (10,)

            go_aa = cv2.Rodrigues(go_rotmat.cpu().numpy())[0].flatten()  # (3,)
            hp_aa = np.zeros((15, 3), dtype=np.float32)
            for j in range(15):
                hp_aa[j] = cv2.Rodrigues(hp_rotmat[j].cpu().numpy())[0].flatten()

            # For left hands, mirror the rotation: negate y and z components
            if not is_right_n:
                go_aa[1] = -go_aa[1]
                go_aa[2] = -go_aa[2]
                hp_aa[:, 1] = -hp_aa[:, 1]
                hp_aa[:, 2] = -hp_aa[:, 2]

            results.append({
                "wrist_2d": np.array([wrist_u, wrist_v], dtype=np.float32),
                "is_right": bool(is_right_n),
                "score": det_score,
                "mano_hand_pose": hp_aa.flatten().astype(np.float32),      # (45,)
                "mano_global_orient": go_aa.astype(np.float32),            # (3,)
                "mano_betas": betas_n.astype(np.float32),                  # (10,)
            })

    return results


# ── Load frames ──────────────────────────────────────────────────────────

def _load_frames_from_video(video_path: Path):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    cap.release()
    if not frames:
        raise RuntimeError(f"No frames read from {video_path}")
    return frames


def _load_frames_from_dir(frames_dir: Path):
    frame_files = sorted(
        [p for p in frames_dir.iterdir()
         if p.suffix.lower() in (".jpg", ".jpeg", ".png")],
        key=lambda p: p.name,
    )
    if not frame_files:
        raise FileNotFoundError(f"No image files in {frames_dir}")
    return frame_files


# ── Left / right assignment ──────────────────────────────────────────────

def _assign_hands(
    detections: list[dict],
    frame_idx: int,
    smpl_positions: Optional[dict],
    img_w: int,
    img_h: int = 0,
    depth_res: Optional[tuple[int, int]] = None,
) -> tuple[Optional[dict], Optional[dict]]:
    """Assign detected hands to left/right.

    If SMPL wrist positions are available, assign by minimum distance between
    detected wrist keypoint and projected SMPL wrist.  Otherwise fall back to
    HaMeR's own is_right flag (derived from ViTPose body keypoints).

    Returns (left_det, right_det) — each is a detection dict or None.
    """
    if not detections:
        return None, None

    # Group by is_right flag from ViTPose
    left_dets = [d for d in detections if not d["is_right"]]
    right_dets = [d for d in detections if d["is_right"]]

    # If SMPL positions available, re-assign using wrist distance
    if smpl_positions is not None and frame_idx in smpl_positions:
        pos = smpl_positions[frame_idx]
        l_wrist = pos["left_wrist_2d"].copy()   # (2,) in depth resolution
        r_wrist = pos["right_wrist_2d"].copy()

        # Rescale SMPL wrist coords from depth resolution to source image resolution
        if depth_res is not None and depth_res[0] > 0 and depth_res[1] > 0:
            scale_x = img_w / depth_res[0]
            scale_y = img_h / depth_res[1] if img_h > 0 else scale_x
            l_wrist[0] *= scale_x
            l_wrist[1] *= scale_y
            r_wrist[0] *= scale_x
            r_wrist[1] *= scale_y

        best_left = None
        best_left_dist = float("inf")
        best_right = None
        best_right_dist = float("inf")

        for d in detections:
            wrist_2d = d["wrist_2d"]  # (2,)
            dl = np.linalg.norm(wrist_2d - l_wrist)
            dr = np.linalg.norm(wrist_2d - r_wrist)

            if dl < best_left_dist:
                best_left_dist = dl
                best_left = d
            if dr < best_right_dist:
                best_right_dist = dr
                best_right = d

        # Avoid assigning same detection to both hands
        if best_left is best_right:
            if best_left_dist <= best_right_dist:
                best_right = None
            else:
                best_left = None

        return best_left, best_right

    # Fallback: use ViTPose-based assignment, pick best score per side
    best_left = max(left_dets, key=lambda d: d["score"]) if left_dets else None
    best_right = max(right_dets, key=lambda d: d["score"]) if right_dets else None
    return best_left, best_right


# ── Visualisation helpers ────────────────────────────────────────────────


def _axis_angle_to_rotmat(aa: torch.Tensor) -> torch.Tensor:
    """Convert axis-angle (3,) to 3×3 rotation matrix (torch)."""
    angle = aa.norm().clamp(min=1e-8)
    axis = aa / angle

    K = torch.zeros(3, 3, device=aa.device, dtype=aa.dtype)
    K[0, 1] = -axis[2]
    K[0, 2] = axis[1]
    K[1, 0] = axis[2]
    K[1, 2] = -axis[0]
    K[2, 0] = -axis[1]
    K[2, 1] = axis[0]

    I = torch.eye(3, device=aa.device, dtype=aa.dtype)
    return I + torch.sin(angle) * K + (1.0 - torch.cos(angle)) * (K @ K)


def _rotmat_to_axis_angle(R: torch.Tensor) -> torch.Tensor:
    """Convert 3×3 rotation matrix to axis-angle (3,) tensor (torch)."""
    cos_angle = ((R.trace() - 1.0) / 2.0).clamp(-1.0, 1.0)
    angle = torch.acos(cos_angle)
    if angle.abs() < 1e-6:
        return torch.zeros(3, device=R.device, dtype=R.dtype)
    axis = torch.stack([
        R[2, 1] - R[1, 2],
        R[0, 2] - R[2, 0],
        R[1, 0] - R[0, 1],
    ]) / (2.0 * torch.sin(angle))
    return axis * angle


def _compute_wrist_parent_global_rotation(
    global_orient: torch.Tensor,
    body_pose: torch.Tensor,
    parents: torch.Tensor,
    side: str = "left",
) -> torch.Tensor:
    """Compute the *parent's* global rotation for the wrist joint.

    Walks the kinematic chain from root up to (but not including) the
    wrist joint, accumulating rotation matrices.

    Args:
        global_orient: (3,) axis-angle for joint 0 (pelvis / root).
        body_pose: (63,) axis-angle body_pose (21 joints × 3).
        parents: (J,) SMPL-X kinematic tree parent indices.
        side: ``"left"`` (joint 20) or ``"right"`` (joint 21).

    Returns:
        (3, 3) global rotation matrix of the wrist's parent joint.
    """
    R_root = _axis_angle_to_rotmat(global_orient)
    joint_rotmats: dict[int, torch.Tensor] = {0: R_root}
    for j in range(1, 22):
        aa_j = body_pose[(j - 1) * 3 : j * 3]
        joint_rotmats[j] = _axis_angle_to_rotmat(aa_j)

    wrist_joint = 20 if side == "left" else 21
    chain: list[int] = []
    j = wrist_joint
    while j >= 0:
        chain.append(j)
        j = int(parents[j].item()) if j > 0 else -1
    chain.reverse()  # root → ... → elbow → wrist

    # Accumulate up to (but not including) the wrist itself
    R_global = joint_rotmats[chain[0]]
    for j in chain[1:-1]:
        R_global = R_global @ joint_rotmats[j]
    return R_global

def _visualize_hamer_fullbody(
    img_bgr: np.ndarray,
    smpl_params: dict,
    frame_seq_idx: int,
    left_det: Optional[dict],
    right_det: Optional[dict],
    smpl_model_path: str,
    smpl_model_type: str,
    gender: str,
    depth_K: np.ndarray,
    device: str = "cuda",
) -> np.ndarray:
    """Render full-body SMPL-X mesh with HaMeR hand params overlaid on image.

    Takes SMPL body params from MHR2SMPL, replaces hand_pose (and
    optionally wrist orient) with HaMeR-predicted MANO parameters, runs
    a single SMPL-X forward pass, then renders the full mesh overlay.

    Parameters
    ----------
    img_bgr : (H, W, 3) uint8 BGR frame.
    smpl_params : dict of SMPL-X body parameters (from to_smpl.npz).
    frame_seq_idx : index into the smpl_params arrays.
    left_det : HaMeR detection dict for left hand, or None.
    right_det : HaMeR detection dict for right hand, or None.
    smpl_model_path : path to SMPL model directory.
    smpl_model_type : "smplx" / "smpl".
    gender : "neutral" / "male" / "female".
    depth_K : 3×3 camera intrinsic matrix.
    device : torch device.

    Returns
    -------
    (H, W, 3) uint8 BGR overlay image.
    """
    import smplx
    import trimesh

    from mocap_hoi4d.core.types import CameraIntrinsics, CoordSys
    from mocap_hoi4d.core.viz import render_mesh_overlay

    h, w = img_bgr.shape[:2]

    try:
        model = smplx.create(
            model_path=smpl_model_path,
            model_type=smpl_model_type,
            gender=gender,
            ext="npz",
            num_betas=10,
            use_pca=False,
            flat_hand_mean=True,
            batch_size=1,
        ).to(device)

        # Build SMPL-X feed from body params
        feed: dict[str, torch.Tensor] = {}
        for key in ("global_orient", "transl", "body_pose", "betas",
                     "left_hand_pose", "right_hand_pose"):
            if key in smpl_params:
                val = smpl_params[key]
                idx = min(frame_seq_idx, val.shape[0] - 1)
                feed[key] = torch.as_tensor(
                    val[idx:idx + 1], device=device, dtype=torch.float32,
                )

        # SMPL-X defaults
        if smpl_model_type == "smplx":
            for extra_key, shape in [
                ("jaw_pose", (1, 1, 3)),
                ("leye_pose", (1, 1, 3)),
                ("reye_pose", (1, 1, 3)),
                ("expression", (1, 10)),
            ]:
                if extra_key not in feed:
                    feed[extra_key] = torch.zeros(shape, device=device)
            if "left_hand_pose" not in feed:
                feed["left_hand_pose"] = torch.zeros((1, 45), device=device)
            if "right_hand_pose" not in feed:
                feed["right_hand_pose"] = torch.zeros((1, 45), device=device)

        # Override hand_pose with HaMeR predictions
        if left_det is not None:
            feed["left_hand_pose"] = torch.as_tensor(
                left_det["mano_hand_pose"][np.newaxis],
                device=device, dtype=torch.float32,
            )
        if right_det is not None:
            feed["right_hand_pose"] = torch.as_tensor(
                right_det["mano_hand_pose"][np.newaxis],
                device=device, dtype=torch.float32,
            )

        # ── Override wrist orientation in body_pose ──────────────
        # MANO global_orient is the *absolute* wrist rotation in camera
        # space.  SMPL-X body_pose stores *local* rotations relative to
        # the parent joint.  We convert via:
        #   R_local = R_parent^T @ Rx180 @ R_mano
        # where Rx180 corrects the MANO↔SMPL-X wrist convention
        # (the two differ by a 180° rotation around the X axis).
        #
        # Wrist indices in body_pose (21 joints × 3):
        #   left  wrist = joint 20 → body_pose[19*3 : 20*3]
        #   right wrist = joint 21 → body_pose[20*3 : 21*3]

        if (left_det is not None or right_det is not None) and "body_pose" in feed:
            body_pose_flat = feed["body_pose"].clone()  # (1, 63)

            smpl_parents = model.parents  # kinematic tree
            global_orient_aa = feed["global_orient"][0]  # (3,)
            bp = body_pose_flat[0]  # (63,)

            Rx180 = torch.tensor(
                [[1.0, 0.0, 0.0],
                 [0.0, -1.0, 0.0],
                 [0.0, 0.0, -1.0]],
                device=device, dtype=torch.float32,
            )

            if left_det is not None and "mano_global_orient" in left_det:
                R_mano_l = _axis_angle_to_rotmat(torch.as_tensor(
                    left_det["mano_global_orient"], device=device, dtype=torch.float32))
                R_mano_l = Rx180 @ R_mano_l
                R_parent_l = _compute_wrist_parent_global_rotation(
                    global_orient_aa, bp, smpl_parents, side="left")
                R_local_l = R_parent_l.T @ R_mano_l
                bp[19 * 3 : 20 * 3] = _rotmat_to_axis_angle(R_local_l)

            if right_det is not None and "mano_global_orient" in right_det:
                R_mano_r = _axis_angle_to_rotmat(torch.as_tensor(
                    right_det["mano_global_orient"], device=device, dtype=torch.float32))
                R_mano_r = Rx180 @ R_mano_r
                R_parent_r = _compute_wrist_parent_global_rotation(
                    global_orient_aa, bp, smpl_parents, side="right")
                R_local_r = R_parent_r.T @ R_mano_r
                bp[20 * 3 : 21 * 3] = _rotmat_to_axis_angle(R_local_r)

            feed["body_pose"] = body_pose_flat

        with torch.no_grad():
            verts = model(**feed).vertices[0].cpu().numpy()  # (V, 3)

        faces = np.asarray(model.faces, dtype=np.int32)

        # MHR2SMPL params are in OPENGL; SMPL forward output is also in OPENGL.
        camera = CameraIntrinsics.from_matrix(depth_K, width=w, height=h)
        mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
        frame_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        overlay_rgb = render_mesh_overlay(
            mesh, frame_rgb, camera,
            mesh_coord_sys=CoordSys.OPENGL,
            mesh_color=(0.65, 0.74, 0.86, 0.8),
        )
        overlay_bgr = cv2.cvtColor(overlay_rgb, cv2.COLOR_RGB2BGR)
        return overlay_bgr

    except Exception as e:
        # If rendering fails, return original image with error label
        result = img_bgr.copy()
        cv2.putText(result, f"Render failed: {e}",
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 0, 255), 1, cv2.LINE_AA)
        return result


# ── Main extraction ──────────────────────────────────────────────────────

def extract_hamer_hand_params(
    frames_dir: str = "",
    video_path: str = "",
    output_path: str = "hamer_hand.npz",
    hamer_dir: str = "external/hamer",
    checkpoint: str = "",
    vis_dir: str = "",
    smpl_params_file: str = "",
    smpl_model_path: str = "",
    depth_dir: str = "",
    smpl_model_type: str = "smplx",
    gender: str = "neutral",
    body_detector: str = "vitdet",
    rescale_factor: float = 2.0,
    device: str = "cuda",
) -> None:
    dev = torch.device(device if torch.cuda.is_available() else "cpu")

    # Setup HaMeR
    print("Loading HaMeR model...")
    model, model_cfg, detector, cpm = _setup_hamer(
        hamer_dir, checkpoint, body_detector, dev,
    )

    # Load frames
    use_video = bool(video_path)
    _FRAME_RE = re.compile(r"(\d+)")
    if use_video:
        video_frames = _load_frames_from_video(Path(video_path))
        num_frames = len(video_frames)
        print(f"Loaded {num_frames} frames from video: {video_path} "
              f"(res: {video_frames[0].shape[1]}x{video_frames[0].shape[0]})")
        frame_indices = list(range(num_frames))
    else:
        if not frames_dir:
            raise ValueError("Either --frames-dir or --video must be given")
        frame_files = _load_frames_from_dir(Path(frames_dir))
        num_frames = len(frame_files)
        frame_indices = []
        for p in frame_files:
            m = _FRAME_RE.search(p.stem)
            frame_indices.append(int(m.group(1)) if m else 0)

    # SMPL-guided assignment
    smpl_positions = None
    smpl_depth_res = None
    if smpl_params_file and smpl_model_path and depth_dir:
        print("Computing SMPL wrist positions for hand assignment...")
        smpl_positions, smpl_depth_res = _compute_smpl_hand_positions(
            smpl_params_file=smpl_params_file,
            depth_dir=depth_dir,
            smpl_model_path=smpl_model_path,
            smpl_model_type=smpl_model_type,
            gender=gender,
            device=device,
        )

    # Visualisation
    vis_dir_path = None
    smpl_params_data = None
    depth_files_map: dict[int, Path] = {}
    if vis_dir:
        vis_dir_path = Path(vis_dir)
        vis_dir_path.mkdir(parents=True, exist_ok=True)
        # Load SMPL params for hand joint projection in visualization
        if smpl_params_file:
            loaded = np.load(smpl_params_file, allow_pickle=True)
            smpl_params_data = {k: loaded[k] for k in loaded}
        if depth_dir:
            for p in sorted(Path(depth_dir).glob("frame_*.npz")):
                m_d = re.search(r"(\d+)", p.stem)
                if m_d:
                    depth_files_map[int(m_d.group(1))] = p

    # Output arrays
    left_detected = np.zeros(num_frames, dtype=bool)
    right_detected = np.zeros(num_frames, dtype=bool)

    # MANO parameter arrays (HaMeR predictions, axis-angle format)
    left_mano_hand_pose = np.zeros((num_frames, 45), dtype=np.float32)
    right_mano_hand_pose = np.zeros((num_frames, 45), dtype=np.float32)
    left_mano_global_orient = np.zeros((num_frames, 3), dtype=np.float32)
    right_mano_global_orient = np.zeros((num_frames, 3), dtype=np.float32)
    left_mano_betas = np.zeros((num_frames, 10), dtype=np.float32)
    right_mano_betas = np.zeros((num_frames, 10), dtype=np.float32)

    print("Extracting hand parameters with HaMeR...")
    for i in tqdm(range(num_frames), desc="HaMeR hand params"):
        if use_video:
            img_bgr = video_frames[i]
        else:
            img_bgr = cv2.imread(str(frame_files[i]))
            if img_bgr is None:
                continue

        src_h, src_w = img_bgr.shape[:2]
        fidx = frame_indices[i]

        # Run HaMeR
        detections = _run_hamer_on_frame(
            img_bgr, model, model_cfg, detector, cpm, dev,
            rescale_factor=rescale_factor,
        )

        # Assign left/right
        left_det, right_det = _assign_hands(
            detections, fidx, smpl_positions, src_w,
            img_h=src_h, depth_res=smpl_depth_res,
        )

        # Store left hand
        if left_det is not None:
            left_detected[i] = True
            left_mano_hand_pose[i] = left_det["mano_hand_pose"]
            left_mano_global_orient[i] = left_det["mano_global_orient"]
            left_mano_betas[i] = left_det["mano_betas"]

        # Store right hand
        if right_det is not None:
            right_detected[i] = True
            right_mano_hand_pose[i] = right_det["mano_hand_pose"]
            right_mano_global_orient[i] = right_det["mano_global_orient"]
            right_mano_betas[i] = right_det["mano_betas"]

        # Visualise: render full-body mesh with HaMeR hands overlaid
        if vis_dir_path is not None and smpl_params_data and fidx in depth_files_map:
            depth_data = np.load(str(depth_files_map[fidx]))
            if "intrinsics_denormalized" in depth_data:
                K = depth_data["intrinsics_denormalized"].reshape(3, 3)
            elif "intrinsics" in depth_data:
                dh, dw = depth_data["depth"].shape[:2]
                k = depth_data["intrinsics"].reshape(3, 3).astype(np.float64)
                K = np.array([[k[0, 0] * dw, 0, k[0, 2] * dw],
                              [0, k[1, 1] * dh, k[1, 2] * dh],
                              [0, 0, 1]], dtype=np.float64)
            else:
                K = None
            if K is not None:
                vis_img = _visualize_hamer_fullbody(
                    img_bgr, smpl_params_data, i,
                    left_det=left_det, right_det=right_det,
                    smpl_model_path=smpl_model_path,
                    smpl_model_type=smpl_model_type,
                    gender=gender, depth_K=K, device=device,
                )
            else:
                vis_img = img_bgr.copy()

            parts = []
            parts.append("L:YES" if left_detected[i] else "L:no")
            parts.append("R:YES" if right_detected[i] else "R:no")
            mode = "SMPL" if (smpl_positions and fidx in smpl_positions) else "VIT"
            status = f"Frame {fidx} [HaMeR/{mode}] | " + " | ".join(parts)
            cv2.putText(vis_img, status, (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2,
                        cv2.LINE_AA)
            cv2.putText(vis_img, status, (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 1,
                        cv2.LINE_AA)
            cv2.imwrite(str(vis_dir_path / f"{fidx:06d}.jpg"), vis_img)

    # Save output
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    save_dict = dict(
        frame_indices=np.array(frame_indices, dtype=np.int32),
        left_detected=left_detected,
        right_detected=right_detected,
        # MANO parameters from HaMeR (axis-angle, compatible with SMPL-X hand_pose)
        left_mano_hand_pose=left_mano_hand_pose,       # (N, 45)
        right_mano_hand_pose=right_mano_hand_pose,      # (N, 45)
        left_mano_global_orient=left_mano_global_orient,  # (N, 3)
        right_mano_global_orient=right_mano_global_orient,  # (N, 3)
        left_mano_betas=left_mano_betas,                # (N, 10)
        right_mano_betas=right_mano_betas,              # (N, 10)
    )

    np.savez_compressed(str(out_path), **save_dict)
    n_left = left_detected.sum()
    n_right = right_detected.sum()
    print(f"Saved HaMeR hand parameters to {out_path}")
    print(f"  Left hand detected in {n_left}/{num_frames} frames")
    print(f"  Right hand detected in {n_right}/{num_frames} frames")
    if vis_dir_path:
        print(f"  Visualisations saved to {vis_dir_path}/")


# ── CLI ──────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Extract MANO hand parameters using HaMeR (Hand Mesh Recovery)")

    # Input
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--frames-dir",
                             help="Directory with video frame images")
    input_group.add_argument("--video",
                             help="Path to video file")

    # Output
    parser.add_argument("--output", required=True,
                        help="Output .npz file path")

    # HaMeR config
    parser.add_argument("--hamer-dir", default="hamer",
                        help="Path to the HaMeR repository root (default: hamer)")
    parser.add_argument("--checkpoint", default="",
                        help="HaMeR checkpoint path (default: auto-download)")
    parser.add_argument("--body-detector", default="vitdet",
                        choices=["vitdet", "regnety"],
                        help="Body detector backend (default: vitdet)")
    parser.add_argument("--rescale-factor", type=float, default=2.0,
                        help="Bbox rescale factor for hand crop (default: 2.0)")

    # Visualisation
    parser.add_argument("--vis-dir", default="",
                        help="Directory to save visualisation images")

    # SMPL-guided assignment
    parser.add_argument("--smpl-params-file", default="",
                        help="SMPL-X params .npz for left/right assignment")
    parser.add_argument("--smpl-model-path", default="",
                        help="Path to SMPL model directory")
    parser.add_argument("--depth-dir", default="",
                        help="Depth dir for camera intrinsics")
    parser.add_argument("--smpl-model-type", default="smplx")
    parser.add_argument("--gender", default="neutral")

    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    args = parser.parse_args()

    extract_hamer_hand_params(
        frames_dir=args.frames_dir or "",
        video_path=args.video or "",
        output_path=args.output,
        hamer_dir=os.path.expanduser(args.hamer_dir),
        checkpoint=os.path.expanduser(args.checkpoint) if args.checkpoint else "",
        vis_dir=args.vis_dir,
        smpl_params_file=os.path.expanduser(args.smpl_params_file) if args.smpl_params_file else "",
        smpl_model_path=os.path.expanduser(args.smpl_model_path) if args.smpl_model_path else "",
        depth_dir=os.path.expanduser(args.depth_dir) if args.depth_dir else "",
        smpl_model_type=args.smpl_model_type,
        gender=args.gender,
        body_detector=args.body_detector,
        rescale_factor=args.rescale_factor,
        device=args.device,
    )


if __name__ == "__main__":
    main()
