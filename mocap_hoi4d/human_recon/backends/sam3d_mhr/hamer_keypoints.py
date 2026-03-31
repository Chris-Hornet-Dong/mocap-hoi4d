"""Extract 2D hand keypoints from video frames using HaMeR.

HaMeR (Hand Mesh Recovery) provides state-of-the-art hand mesh reconstruction
from monocular images.  This script uses HaMeR to detect hands and extract
21-point 2D keypoints in OpenPose/MediaPipe hand format, producing the same
.npz output as ``extract_hand_keypoints.py`` (RTMPose version) so it can be
consumed directly by ``contact_opt``.

HaMeR internally:
  1. Detects persons with Detectron2 (ViTDet).
  2. Detects body keypoints with ViTPose, from which hand bounding boxes are
     derived.
  3. Reconstructs MANO hand meshes and regresses 3D joints, then projects them
     to 2D.

When ``--smpl-params-file`` is provided, SMPL-X hand joints are projected to
2D to identify which detected hand corresponds to left/right (instead of
heuristic x-position rules), improving accuracy in ambiguous cases.

Output .npz keys (same as extract_hand_keypoints.py):
    frame_indices    : (N,)       int32
    left_keypoints   : (N, 21, 3) float32  (x, y, confidence)
    right_keypoints  : (N, 21, 3) float32
    left_detected    : (N,)       bool
    right_detected   : (N,)       bool
    mp_to_smplx_left : (21,)      int32
    mp_to_smplx_right: (21,)      int32

Additional MANO parameter keys (from HaMeR, axis-angle format):
    left_mano_hand_pose      : (N, 45)  float32  15 joints × 3 axis-angle
    right_mano_hand_pose     : (N, 45)  float32
    left_mano_global_orient  : (N, 3)   float32  wrist global orientation
    right_mano_global_orient : (N, 3)   float32
    left_mano_betas          : (N, 10)  float32  MANO shape coefficients
    right_mano_betas         : (N, 10)  float32

Hand keypoint ordering (OpenPose / MediaPipe / COCO-WholeBody-Hand, 21 pts):
    0  WRIST
    1  THUMB_CMC,  2 THUMB_MCP,  3 THUMB_IP,   4 THUMB_TIP
    5  INDEX_MCP,  6 INDEX_PIP,  7 INDEX_DIP,  8 INDEX_TIP
    9  MIDDLE_MCP, 10 MIDDLE_PIP, 11 MIDDLE_DIP, 12 MIDDLE_TIP
    13 RING_MCP,   14 RING_PIP,  15 RING_DIP,  16 RING_TIP
    17 PINKY_MCP,  18 PINKY_PIP, 19 PINKY_DIP, 20 PINKY_TIP

Usage:
    python -m mocap_hoi4d.tools.extract_hand_keypoints_hamer \\
        --video         assets/lift-chair-860p.mp4 \\
        --output        outputs/lift-chair/hand_keypoints_hamer.npz \\
        --hamer-dir     hamer \\
        --target-width  480 --target-height 480 \\
        --vis-dir       outputs/lift-chair/hand_keypoints_hamer_vis \\
        --smpl-params-file outputs/lift-chair/sam3d_body/smpl_aligned/smpl_params_aligned.npz \\
        --smpl-model-path  ~/work/assets/smpl-models \\
        --depth-dir        outputs/lift-chair/depths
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

# ── Joint index mappings (same as extract_hand_keypoints.py) ──────────────

# MediaPipe / OpenPose hand landmark -> SMPL-X joint index (left hand)
MP_TO_SMPLX_LEFT = [
    20,  # 0  WRIST
    37,  # 1  THUMB_CMC
    38,  # 2  THUMB_MCP
    39,  # 3  THUMB_IP
    66,  # 4  THUMB_TIP
    25,  # 5  INDEX_MCP
    26,  # 6  INDEX_PIP
    27,  # 7  INDEX_DIP
    67,  # 8  INDEX_TIP
    28,  # 9  MIDDLE_MCP
    29,  # 10 MIDDLE_PIP
    30,  # 11 MIDDLE_DIP
    68,  # 12 MIDDLE_TIP
    34,  # 13 RING_MCP
    35,  # 14 RING_PIP
    36,  # 15 RING_DIP
    69,  # 16 RING_TIP
    31,  # 17 PINKY_MCP
    32,  # 18 PINKY_PIP
    33,  # 19 PINKY_DIP
    70,  # 20 PINKY_TIP
]

MP_TO_SMPLX_RIGHT = [
    21,  # 0  WRIST
    52,  # 1  THUMB_CMC
    53,  # 2  THUMB_MCP
    54,  # 3  THUMB_IP
    71,  # 4  THUMB_TIP
    40,  # 5  INDEX_MCP
    41,  # 6  INDEX_PIP
    42,  # 7  INDEX_DIP
    72,  # 8  INDEX_TIP
    43,  # 9  MIDDLE_MCP
    44,  # 10 MIDDLE_PIP
    45,  # 11 MIDDLE_DIP
    73,  # 12 MIDDLE_TIP
    49,  # 13 RING_MCP
    50,  # 14 RING_PIP
    51,  # 15 RING_DIP
    74,  # 16 RING_TIP
    46,  # 17 PINKY_MCP
    47,  # 18 PINKY_PIP
    48,  # 19 PINKY_DIP
    75,  # 20 PINKY_TIP
]

# MediaPipe hand connections for visualisation
_MP_HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
]

_FINGER_COLORS = {
    "thumb":  (0, 255, 255),
    "index":  (0, 255, 0),
    "middle": (255, 255, 0),
    "ring":   (255, 0, 255),
    "pinky":  (255, 0, 0),
    "palm":   (200, 200, 200),
}


def _connection_color(c0: int, c1: int):
    for idx0, name in [(1, "thumb"), (5, "index"), (9, "middle"),
                        (13, "ring"), (17, "pinky")]:
        if c0 >= idx0 and c0 < idx0 + 4 and c1 >= idx0 and c1 <= idx0 + 4:
            return _FINGER_COLORS[name]
        if (c0 == 0 and c1 == idx0) or (c1 == 0 and c0 == idx0):
            return _FINGER_COLORS[name]
    return _FINGER_COLORS["palm"]


def _draw_hand_keypoints(img: np.ndarray, kps: np.ndarray, color_base: tuple,
                         label: str, score: float) -> np.ndarray:
    kps_int = kps.astype(np.int32)
    for c0, c1 in _MP_HAND_CONNECTIONS:
        cv2.line(img, tuple(kps_int[c0]), tuple(kps_int[c1]),
                 _connection_color(c0, c1), 2, cv2.LINE_AA)
    for j in range(21):
        pt = tuple(kps_int[j])
        r = 5 if j == 0 else 3
        if j in (4, 8, 12, 16, 20):
            cv2.circle(img, pt, r + 2, (0, 0, 255), -1, cv2.LINE_AA)
        cv2.circle(img, pt, r, color_base, -1, cv2.LINE_AA)
    wrist = tuple(kps_int[0])
    cv2.putText(img, f"{label} ({score:.2f})",
                (wrist[0] + 10, wrist[1] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color_base, 1, cv2.LINE_AA)
    return img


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
        "keypoints_2d":   (21, 2) pixel coords in OpenPose hand order
        "is_right":       bool
        "score":          float (detection confidence proxy)
        "cam_t":          (3,) full-image camera translation
        "vertices":       (778, 3) MANO vertices (optional, for mesh export)
        "mano_hand_pose": (45,) axis-angle hand pose (15 joints × 3)
        "mano_global_orient": (3,) axis-angle global orient
        "mano_betas":     (10,) shape coefficients
    """
    sys_path_added = False
    # Lazy imports – these modules should already be on sys.path from setup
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

        # HaMeR outputs 21 joints in OpenPose hand order (== MediaPipe order)
        # pred_keypoints_3d: (B, 21, 3) in MANO local space
        # We need 2D pixel projections on the full image.
        pred_kp_3d = out["pred_keypoints_3d"].detach()  # (B, 21, 3)
        pred_vertices = out["pred_vertices"].detach()    # (B, V, 3)

        # MANO parameters: global_orient (B,1,3,3), hand_pose (B,15,3,3), betas (B,10)
        pred_mano = out["pred_mano_params"]
        pred_global_orient = pred_mano["global_orient"].detach()  # (B, 1, 3, 3)
        pred_hand_pose = pred_mano["hand_pose"].detach()          # (B, 15, 3, 3)
        pred_betas = pred_mano["betas"].detach()                  # (B, 10)

        batch_size = pred_kp_3d.shape[0]
        for n in range(batch_size):
            is_right_n = int(batch["right"][n].item())

            # Get 3D joints and flip x for left hands (HaMeR canonicalises
            # all hands as right; left hands have x flipped).
            kp3d = pred_kp_3d[n].clone()  # (21, 3)
            kp3d[:, 0] = (2 * is_right_n - 1) * kp3d[:, 0]

            cam_t = pred_cam_t_full[n]  # (3,)
            cam_t_tensor = torch.tensor(cam_t, device=kp3d.device,
                                        dtype=kp3d.dtype)

            # Project: HaMeR uses weak-perspective with known focal length.
            # u = fx * (X + tx) / (Z + tz) + cx
            # v = fy * (Y + ty) / (Z + tz) + cy
            # Camera center = image center, focal = scaled_focal
            focal = scaled_focal.item()
            img_w = img_size[n, 0].item()
            img_h = img_size[n, 1].item()
            cx = img_w / 2.0
            cy = img_h / 2.0

            pts = kp3d + cam_t_tensor.unsqueeze(0)  # (21, 3)
            z_vals = pts[:, 2].clamp(min=1e-6)
            u = focal * pts[:, 0] / z_vals + cx
            v = focal * pts[:, 1] / z_vals + cy
            kp2d = torch.stack([u, v], dim=-1).cpu().numpy()  # (21, 2)

            # Confidence: use a proxy based on how well the hand was detected.
            # HaMeR doesn't output per-joint confidence, so we use a uniform
            # score based on the body detection confidence.
            det_score = float(pred_scores.min()) if len(pred_scores) > 0 else 0.5
            confidence = np.full(21, det_score, dtype=np.float32)

            verts = pred_vertices[n].cpu().numpy()
            verts[:, 0] = (2 * is_right_n - 1) * verts[:, 0]

            # Convert MANO rotmat params to axis-angle for SMPL-X compatibility.
            # HaMeR processes everything as right hand; for left hands the x-axis
            # was flipped during input, so the predicted rotations are mirrored.
            # We convert to axis-angle first, then flip for left hands.
            go_rotmat = pred_global_orient[n, 0]  # (3, 3)
            hp_rotmat = pred_hand_pose[n]          # (15, 3, 3)
            betas_n = pred_betas[n].cpu().numpy()  # (10,)

            # Rodrigues: rotmat -> axis-angle via cv2
            go_aa = cv2.Rodrigues(go_rotmat.cpu().numpy())[0].flatten()  # (3,)
            hp_aa = np.zeros((15, 3), dtype=np.float32)
            for j in range(15):
                hp_aa[j] = cv2.Rodrigues(hp_rotmat[j].cpu().numpy())[0].flatten()

            # For left hands, mirror the rotation: negate y and z components
            # of axis-angle (equivalent to reflecting across the YZ plane).
            if not is_right_n:
                go_aa[1] = -go_aa[1]
                go_aa[2] = -go_aa[2]
                hp_aa[:, 1] = -hp_aa[:, 1]
                hp_aa[:, 2] = -hp_aa[:, 2]

            results.append({
                "keypoints_2d": kp2d.astype(np.float32),
                "is_right": bool(is_right_n),
                "score": det_score,
                "cam_t": cam_t,
                "vertices": verts,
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

    SMPL wrist positions are in depth-map resolution while HaMeR keypoints are
    in source-image resolution, so we rescale SMPL coords to match.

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

        # Score every detection against both wrists, pick best assignment
        best_left = None
        best_left_dist = float("inf")
        best_right = None
        best_right_dist = float("inf")

        for d in detections:
            wrist_2d = d["keypoints_2d"][0]  # wrist = index 0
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


# ── Main extraction ──────────────────────────────────────────────────────

def extract_hand_keypoints_hamer(
    frames_dir: str = "",
    video_path: str = "",
    output_path: str = "hand_keypoints_hamer.npz",
    hamer_dir: str = "hamer",
    checkpoint: str = "",
    target_width: int = 0,
    target_height: int = 0,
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

    need_scale = target_width > 0 and target_height > 0
    if need_scale:
        print(f"Will scale coords to target: {target_width}x{target_height}")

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
    if vis_dir:
        vis_dir_path = Path(vis_dir)
        vis_dir_path.mkdir(parents=True, exist_ok=True)

    # Output arrays
    num_kp = 21
    left_keypoints = np.zeros((num_frames, num_kp, 3), dtype=np.float32)
    right_keypoints = np.zeros((num_frames, num_kp, 3), dtype=np.float32)
    left_detected = np.zeros(num_frames, dtype=bool)
    right_detected = np.zeros(num_frames, dtype=bool)

    # MANO parameter arrays (HaMeR predictions, axis-angle format)
    # hand_pose: 15 joints × 3 axis-angle = 45 dims (compatible with SMPL-X)
    # global_orient: 3 axis-angle
    # betas: 10 shape coefficients
    left_mano_hand_pose = np.zeros((num_frames, 45), dtype=np.float32)
    right_mano_hand_pose = np.zeros((num_frames, 45), dtype=np.float32)
    left_mano_global_orient = np.zeros((num_frames, 3), dtype=np.float32)
    right_mano_global_orient = np.zeros((num_frames, 3), dtype=np.float32)
    left_mano_betas = np.zeros((num_frames, 10), dtype=np.float32)
    right_mano_betas = np.zeros((num_frames, 10), dtype=np.float32)

    print("Extracting hand keypoints with HaMeR...")
    for i in tqdm(range(num_frames), desc="HaMeR hand keypoints"):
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

        vis_img = img_bgr.copy() if vis_dir_path is not None else None

        # Store left hand
        if left_det is not None:
            kps = np.zeros((num_kp, 3), dtype=np.float32)
            kps[:, :2] = left_det["keypoints_2d"]
            kps[:, 2] = left_det["score"]

            if vis_img is not None:
                _draw_hand_keypoints(vis_img, kps[:, :2], (0, 200, 0),
                                     "Left", left_det["score"])

            if need_scale:
                kps[:, 0] *= target_width / src_w
                kps[:, 1] *= target_height / src_h

            left_keypoints[i] = kps
            left_detected[i] = True
            left_mano_hand_pose[i] = left_det["mano_hand_pose"]
            left_mano_global_orient[i] = left_det["mano_global_orient"]
            left_mano_betas[i] = left_det["mano_betas"]

        # Store right hand
        if right_det is not None:
            kps = np.zeros((num_kp, 3), dtype=np.float32)
            kps[:, :2] = right_det["keypoints_2d"]
            kps[:, 2] = right_det["score"]

            if vis_img is not None:
                _draw_hand_keypoints(vis_img, kps[:, :2], (200, 0, 0),
                                     "Right", right_det["score"])

            if need_scale:
                kps[:, 0] *= target_width / src_w
                kps[:, 1] *= target_height / src_h

            right_keypoints[i] = kps
            right_detected[i] = True
            right_mano_hand_pose[i] = right_det["mano_hand_pose"]
            right_mano_global_orient[i] = right_det["mano_global_orient"]
            right_mano_betas[i] = right_det["mano_betas"]

        # Save vis
        if vis_img is not None:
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
        left_keypoints=left_keypoints,
        right_keypoints=right_keypoints,
        left_detected=left_detected,
        right_detected=right_detected,
        mp_to_smplx_left=np.array(MP_TO_SMPLX_LEFT, dtype=np.int32),
        mp_to_smplx_right=np.array(MP_TO_SMPLX_RIGHT, dtype=np.int32),
        # MANO parameters from HaMeR (axis-angle, compatible with SMPL-X hand_pose)
        left_mano_hand_pose=left_mano_hand_pose,       # (N, 45)
        right_mano_hand_pose=right_mano_hand_pose,      # (N, 45)
        left_mano_global_orient=left_mano_global_orient,  # (N, 3)
        right_mano_global_orient=right_mano_global_orient,  # (N, 3)
        left_mano_betas=left_mano_betas,                # (N, 10)
        right_mano_betas=right_mano_betas,              # (N, 10)
    )
    if need_scale:
        save_dict["target_resolution"] = np.array(
            [target_width, target_height], dtype=np.int32)
        save_dict["source_resolution"] = np.array(
            [src_w, src_h], dtype=np.int32)

    np.savez_compressed(str(out_path), **save_dict)
    n_left = left_detected.sum()
    n_right = right_detected.sum()
    print(f"Saved hand keypoints to {out_path}")
    print(f"  Left hand detected in {n_left}/{num_frames} frames")
    print(f"  Right hand detected in {n_right}/{num_frames} frames")
    if vis_dir_path:
        print(f"  Visualisations saved to {vis_dir_path}/")


# ── CLI ──────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Extract hand keypoints using HaMeR (Hand Mesh Recovery)")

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

    # Target resolution
    parser.add_argument("--target-width", type=int, default=0,
                        help="Scale keypoint x-coords to this width")
    parser.add_argument("--target-height", type=int, default=0,
                        help="Scale keypoint y-coords to this height")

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

    extract_hand_keypoints_hamer(
        frames_dir=args.frames_dir or "",
        video_path=args.video or "",
        output_path=args.output,
        hamer_dir=os.path.expanduser(args.hamer_dir),
        checkpoint=os.path.expanduser(args.checkpoint) if args.checkpoint else "",
        target_width=args.target_width,
        target_height=args.target_height,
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
