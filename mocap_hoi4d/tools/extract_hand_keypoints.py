"""Extract 2D hand keypoints from video frames using RTMPose (via rtmlib).

Outputs an .npz file with per-frame hand keypoint detections that can be
consumed by the contact optimiser as an image-based hand pose prior.

Uses RTMPose (RTMDet-nano hand detector + RTMPose-m hand keypoint estimator)
from rtmlib, which is significantly more accurate than MediaPipe Hands.
ONNX models are auto-downloaded on first run.

Hand keypoint indices (per hand, 21 total, COCO-WholeBody-Hand format,
identical to MediaPipe):
    0  WRIST
    1  THUMB_CMC,  2 THUMB_MCP,  3 THUMB_IP,   4 THUMB_TIP
    5  INDEX_MCP,  6 INDEX_PIP,  7 INDEX_DIP,  8 INDEX_TIP
    9  MIDDLE_MCP, 10 MIDDLE_PIP, 11 MIDDLE_DIP, 12 MIDDLE_TIP
    13 RING_MCP,   14 RING_PIP,  15 RING_DIP,  16 RING_TIP
    17 PINKY_MCP,  18 PINKY_PIP, 19 PINKY_DIP, 20 PINKY_TIP

SMPL-X joint order for left hand (joints 20, 25-39):
    20: left_wrist
    25: left_index1, 26: left_index2, 27: left_index3
    28: left_middle1, 29: left_middle2, 30: left_middle3
    31: left_pinky1, 32: left_pinky2, 33: left_pinky3
    34: left_ring1, 35: left_ring2, 36: left_ring3
    37: left_thumb1, 38: left_thumb2, 39: left_thumb3

Right hand (joints 21, 40-54):
    21: right_wrist
    40-42: index, 43-45: middle, 46-48: pinky, 49-51: ring, 52-54: thumb

Additionally, SMPL-X has fingertip keypoints at indices 66-75:
    66: left_thumb_tip, 67: left_index_tip, 68: left_middle_tip,
    69: left_ring_tip,  70: left_pinky_tip,
    71: right_thumb_tip, 72: right_index_tip, 73: right_middle_tip,
    74: right_ring_tip,  75: right_pinky_tip

Mapping (hand keypoint index -> SMPL-X joint index):
    KP  0 (WRIST)       -> SMPLX 20 / 21
    KP  1 (THUMB_CMC)   -> SMPLX 37 / 52
    KP  2 (THUMB_MCP)   -> SMPLX 38 / 53
    KP  3 (THUMB_IP)    -> SMPLX 39 / 54
    KP  4 (THUMB_TIP)   -> SMPLX 66 / 71
    KP  5 (INDEX_MCP)   -> SMPLX 25 / 40
    KP  6 (INDEX_PIP)   -> SMPLX 26 / 41
    KP  7 (INDEX_DIP)   -> SMPLX 27 / 42
    KP  8 (INDEX_TIP)   -> SMPLX 67 / 72
    KP  9 (MIDDLE_MCP)  -> SMPLX 28 / 43
    KP 10 (MIDDLE_PIP)  -> SMPLX 29 / 44
    KP 11 (MIDDLE_DIP)  -> SMPLX 30 / 45
    KP 12 (MIDDLE_TIP)  -> SMPLX 68 / 73
    KP 13 (RING_MCP)    -> SMPLX 34 / 49
    KP 14 (RING_PIP)    -> SMPLX 35 / 50
    KP 15 (RING_DIP)    -> SMPLX 36 / 51
    KP 16 (RING_TIP)    -> SMPLX 69 / 74
    KP 17 (PINKY_MCP)   -> SMPLX 31 / 46
    KP 18 (PINKY_PIP)   -> SMPLX 32 / 47
    KP 19 (PINKY_DIP)   -> SMPLX 33 / 48
    KP 20 (PINKY_TIP)   -> SMPLX 70 / 75

SMPL-guided ROI mode:
    When --smpl-params-file is provided, SMPL-X hand joints are projected to 2D
    to obtain hand bounding boxes.  Each hand ROI bbox is passed directly to
    RTMPose for keypoint estimation, greatly improving detection accuracy.
"""

import argparse
import re
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

_FRAME_RE = re.compile(r"(\d+)")

# MediaPipe landmark -> SMPL-X joint index (left hand)
MP_TO_SMPLX_LEFT = [
    20,   # 0  WRIST
    37,   # 1  THUMB_CMC
    38,   # 2  THUMB_MCP
    39,   # 3  THUMB_IP
    66,   # 4  THUMB_TIP
    25,   # 5  INDEX_MCP
    26,   # 6  INDEX_PIP
    27,   # 7  INDEX_DIP
    67,   # 8  INDEX_TIP
    28,   # 9  MIDDLE_MCP
    29,   # 10 MIDDLE_PIP
    30,   # 11 MIDDLE_DIP
    68,   # 12 MIDDLE_TIP
    34,   # 13 RING_MCP
    35,   # 14 RING_PIP
    36,   # 15 RING_DIP
    69,   # 16 RING_TIP
    31,   # 17 PINKY_MCP
    32,   # 18 PINKY_PIP
    33,   # 19 PINKY_DIP
    70,   # 20 PINKY_TIP
]

# MediaPipe landmark -> SMPL-X joint index (right hand)
MP_TO_SMPLX_RIGHT = [
    21,   # 0  WRIST
    52,   # 1  THUMB_CMC
    53,   # 2  THUMB_MCP
    54,   # 3  THUMB_IP
    71,   # 4  THUMB_TIP
    40,   # 5  INDEX_MCP
    41,   # 6  INDEX_PIP
    42,   # 7  INDEX_DIP
    72,   # 8  INDEX_TIP
    43,   # 9  MIDDLE_MCP
    44,   # 10 MIDDLE_PIP
    45,   # 11 MIDDLE_DIP
    73,   # 12 MIDDLE_TIP
    49,   # 13 RING_MCP
    50,   # 14 RING_PIP
    51,   # 15 RING_DIP
    74,   # 16 RING_TIP
    46,   # 17 PINKY_MCP
    47,   # 18 PINKY_PIP
    48,   # 19 PINKY_DIP
    75,   # 20 PINKY_TIP
]

# MediaPipe hand connections for visualisation
_MP_HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),       # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),       # index
    (0, 9), (9, 10), (10, 11), (11, 12),   # middle
    (0, 13), (13, 14), (14, 15), (15, 16), # ring
    (0, 17), (17, 18), (18, 19), (19, 20), # pinky
    (5, 9), (9, 13), (13, 17),             # palm
]

# Finger colours for visualisation (BGR)
_FINGER_COLORS = {
    "thumb":  (0, 255, 255),   # yellow
    "index":  (0, 255, 0),     # green
    "middle": (255, 255, 0),   # cyan
    "ring":   (255, 0, 255),   # magenta
    "pinky":  (255, 0, 0),     # blue
    "palm":   (200, 200, 200), # grey
}

def _connection_color(c0: int, c1: int):
    """Return BGR colour for a connection based on which finger it belongs to."""
    for idx0, name in [(1, "thumb"), (5, "index"), (9, "middle"), (13, "ring"), (17, "pinky")]:
        if c0 >= idx0 and c0 < idx0 + 4 and c1 >= idx0 and c1 <= idx0 + 4:
            return _FINGER_COLORS[name]
        if (c0 == 0 and c1 == idx0) or (c1 == 0 and c0 == idx0):
            return _FINGER_COLORS[name]
    return _FINGER_COLORS["palm"]


def _draw_hand_keypoints(img: np.ndarray, kps: np.ndarray, color_base: tuple,
                         label: str, score: float) -> np.ndarray:
    """Draw hand keypoints and skeleton on image.

    Args:
        img: BGR image (will be modified in-place)
        kps: (21, 2) pixel coordinates
        color_base: base BGR colour for the hand label
        label: "Left" or "Right"
        score: detection confidence
    """
    kps_int = kps.astype(np.int32)

    # Draw connections
    for c0, c1 in _MP_HAND_CONNECTIONS:
        pt0 = tuple(kps_int[c0])
        pt1 = tuple(kps_int[c1])
        col = _connection_color(c0, c1)
        cv2.line(img, pt0, pt1, col, 2, cv2.LINE_AA)

    # Draw keypoints
    for j in range(21):
        pt = tuple(kps_int[j])
        # Wrist is larger
        r = 5 if j == 0 else 3
        # Fingertips are highlighted
        if j in (4, 8, 12, 16, 20):
            cv2.circle(img, pt, r + 2, (0, 0, 255), -1, cv2.LINE_AA)
        cv2.circle(img, pt, r, color_base, -1, cv2.LINE_AA)

    # Label
    wrist = tuple(kps_int[0])
    cv2.putText(img, f"{label} ({score:.2f})",
                (wrist[0] + 10, wrist[1] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color_base, 1, cv2.LINE_AA)
    return img


def _load_frames_from_dir(frames_dir: Path):
    """Load frame file paths from a directory."""
    frame_files = sorted(
        [p for p in frames_dir.iterdir()
         if p.suffix.lower() in (".jpg", ".jpeg", ".png")],
        key=lambda p: p.name,
    )
    if not frame_files:
        raise FileNotFoundError(f"No image files found in {frames_dir}")
    return frame_files


def _load_frames_from_video(video_path: Path):
    """Load all frames from a video file. Returns list of BGR numpy arrays."""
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
        raise RuntimeError(f"No frames read from video: {video_path}")
    return frames


def _compute_smpl_hand_rois(
    smpl_params_file: str,
    depth_dir: str,
    smpl_model_path: str,
    smpl_model_type: str = "smplx",
    gender: str = "neutral",
    roi_scale: float = 2.5,
    device: str = "cuda",
) -> dict:
    """Compute per-frame hand bounding boxes by projecting SMPL-X hand joints.

    Returns dict mapping frame_index -> {
        "left":  (x1, y1, x2, y2) or None,
        "right": (x1, y1, x2, y2) or None,
        "K":     (3, 3) intrinsics,
    }
    Coordinates are in the depth/optimiser resolution (e.g. 480x480).
    """
    import torch
    import smplx

    # Load SMPL params
    loaded = np.load(smpl_params_file, allow_pickle=True)
    params = {k: loaded[k] for k in loaded}

    # Determine frame indices
    if "frame_names" in params:
        frame_names = params["frame_names"]
        frame_re = re.compile(r"(\d+)")
        frame_indices = []
        for fn in frame_names:
            m = frame_re.search(str(fn))
            frame_indices.append(int(m.group(1)) if m else 0)
        frame_indices = np.array(frame_indices, dtype=np.int32)
    elif "frame_indices" in params:
        frame_indices = params["frame_indices"].astype(np.int32)
    else:
        n = next(v.shape[0] for v in params.values()
                 if hasattr(v, "shape") and len(v.shape) >= 1)
        frame_indices = np.arange(n, dtype=np.int32)

    num_frames = len(frame_indices)

    # Load intrinsics from the first depth file to get K
    depth_files = {}
    for p in sorted(Path(depth_dir).glob("frame_*.npz")):
        m = re.search(r"(\d+)", p.stem)
        if m:
            depth_files[int(m.group(1))] = p

    # Build SMPL-X model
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

    # SMPL-X hand joint indices (wrist + finger joints + fingertips)
    left_hand_joints = [20] + list(range(25, 40)) + [66, 67, 68, 69, 70]
    right_hand_joints = [21] + list(range(40, 55)) + [71, 72, 73, 74, 75]

    rois = {}

    for i in range(num_frames):
        fidx = int(frame_indices[i])

        # Get intrinsics for this frame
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

        img_h, img_w = depth_data["depth"].shape[:2]

        # Forward pass SMPL-X for this frame
        feed = {}
        for key in ("global_orient", "transl", "body_pose", "betas",
                     "left_hand_pose", "right_hand_pose", "expression"):
            if key in params:
                val = params[key][i : i + 1]
                feed[key] = torch.as_tensor(val, device=device, dtype=torch.float32)

        with torch.no_grad():
            output = model(**feed, return_verts=False)
            joints = output.joints[0].cpu().numpy()  # (J, 3) OpenGL convention

        # Project hand joints to 2D
        # OpenGL -> cam: y *= -1, z *= -1
        def _project(joint_indices):
            pts = joints[joint_indices].copy()
            pts[:, 1] *= -1
            pts[:, 2] *= -1
            z = np.clip(pts[:, 2], 1e-6, None)
            u = K[0, 0] * pts[:, 0] / z + K[0, 2]
            v = K[1, 1] * pts[:, 1] / z + K[1, 2]
            return np.stack([u, v], axis=-1)  # (N, 2)

        left_2d = _project(left_hand_joints)
        right_2d = _project(right_hand_joints)

        def _bbox(pts_2d):
            x_min, y_min = pts_2d.min(axis=0)
            x_max, y_max = pts_2d.max(axis=0)
            cx = (x_min + x_max) / 2
            cy = (y_min + y_max) / 2
            half = max(x_max - x_min, y_max - y_min) / 2 * roi_scale
            # Square bbox
            x1 = int(max(0, cx - half))
            y1 = int(max(0, cy - half))
            x2 = int(min(img_w, cx + half))
            y2 = int(min(img_h, cy + half))
            if x2 - x1 < 10 or y2 - y1 < 10:
                return None
            return (x1, y1, x2, y2)

        rois[fidx] = {
            "left": _bbox(left_2d),
            "right": _bbox(right_2d),
            "K": K,
            "img_size": (img_w, img_h),
        }

    print(f"Computed SMPL-guided hand ROIs for {len(rois)} frames")
    return rois


def extract_hand_keypoints(
    frames_dir: str = "",
    video_path: str = "",
    output_path: str = "hand_keypoints.npz",
    target_width: int = 0,
    target_height: int = 0,
    vis_dir: str = "",
    smpl_params_file: str = "",
    smpl_model_path: str = "",
    depth_dir: str = "",
    smpl_model_type: str = "smplx",
    gender: str = "neutral",
    roi_scale: float = 2.5,
    min_kp_score: float = 0.1,
    backend: str = "onnxruntime",
    device: str = "cpu",
) -> None:
    from rtmlib import Hand, RTMPose

    # Determine input source
    use_video = bool(video_path)
    if use_video:
        video_frames = _load_frames_from_video(Path(video_path))
        num_frames = len(video_frames)
        print(f"Loaded {num_frames} frames from video: {video_path} "
              f"(resolution: {video_frames[0].shape[1]}x{video_frames[0].shape[0]})")
        frame_indices = list(range(num_frames))
    else:
        if not frames_dir:
            raise ValueError("Either --frames-dir or --video must be specified")
        frames_dir_path = Path(frames_dir)
        frame_files = _load_frames_from_dir(frames_dir_path)
        num_frames = len(frame_files)
        frame_indices = []
        for p in frame_files:
            m = _FRAME_RE.search(p.stem)
            if m:
                frame_indices.append(int(m.group(1)))
            else:
                frame_indices.append(0)

    need_scale = (target_width > 0 and target_height > 0)
    if need_scale:
        print(f"Will scale keypoint coordinates to target resolution: {target_width}x{target_height}")

    # SMPL-guided ROI mode
    use_roi = bool(smpl_params_file and smpl_model_path and depth_dir)
    hand_rois = None
    if use_roi:
        print("Computing SMPL-guided hand ROIs...")
        hand_rois = _compute_smpl_hand_rois(
            smpl_params_file=smpl_params_file,
            depth_dir=depth_dir,
            smpl_model_path=smpl_model_path,
            smpl_model_type=smpl_model_type,
            gender=gender,
            roi_scale=roi_scale,
        )
    elif smpl_params_file:
        print("WARNING: --smpl-params-file given but --smpl-model-path or "
              "--depth-dir missing; falling back to full-frame detection.")

    # Visualisation output
    vis_dir_path = None
    if vis_dir:
        vis_dir_path = Path(vis_dir)
        vis_dir_path.mkdir(parents=True, exist_ok=True)

    num_kp = 21

    left_keypoints = np.zeros((num_frames, num_kp, 3), dtype=np.float32)
    right_keypoints = np.zeros((num_frames, num_kp, 3), dtype=np.float32)
    left_detected = np.zeros(num_frames, dtype=bool)
    right_detected = np.zeros(num_frames, dtype=bool)

    # Initialise RTMPose models
    # For full-frame: use Hand (RTMDet detector + RTMPose estimator)
    # For ROI mode: use RTMPose directly with SMPL-guided bboxes
    hand_model = Hand(mode="lightweight", backend=backend, device=device)
    pose_model = hand_model.pose_model  # reuse for ROI mode

    for i in tqdm(range(num_frames), desc="Extracting hand keypoints"):
        if use_video:
            img_bgr = video_frames[i]
        else:
            img_bgr = cv2.imread(str(frame_files[i]))
            if img_bgr is None:
                continue

        src_h, src_w = img_bgr.shape[:2]

        # For visualisation: work on a copy
        vis_img = img_bgr.copy() if vis_dir_path is not None else None

        fidx = frame_indices[i]

        # --- SMPL-guided ROI detection ---
        if hand_rois is not None and fidx in hand_rois:
            roi_info = hand_rois[fidx]
            roi_img_w, roi_img_h = roi_info["img_size"]
            sx = src_w / roi_img_w
            sy = src_h / roi_img_h

            for side, hand_label in [("left", "Left"), ("right", "Right")]:
                roi = roi_info[side]
                if roi is None:
                    continue
                rx1 = int(roi[0] * sx)
                ry1 = int(roi[1] * sy)
                rx2 = int(roi[2] * sx)
                ry2 = int(roi[3] * sy)

                # RTMPose accepts bbox as [x1, y1, x2, y2]
                kps_arr, scores_arr = pose_model(img_bgr, bboxes=[[rx1, ry1, rx2, ry2]])
                # kps_arr: (1, 21, 2), scores_arr: (1, 21)
                if len(kps_arr) > 0:
                    kps_2d = kps_arr[0]      # (21, 2)
                    kp_scores = scores_arr[0] # (21,)
                    mean_score = float(kp_scores.mean())

                    if mean_score >= min_kp_score:
                        kps = np.zeros((num_kp, 3), dtype=np.float32)
                        kps[:, :2] = kps_2d
                        kps[:, 2] = kp_scores

                        if vis_img is not None:
                            color = (0, 200, 0) if hand_label == "Left" else (200, 0, 0)
                            _draw_hand_keypoints(vis_img, kps[:, :2], color,
                                                 hand_label, mean_score)
                            cv2.rectangle(vis_img, (rx1, ry1), (rx2, ry2),
                                          color, 2, cv2.LINE_AA)

                        if need_scale:
                            kps[:, 0] *= target_width / src_w
                            kps[:, 1] *= target_height / src_h

                        if hand_label == "Left":
                            left_keypoints[i] = kps
                            left_detected[i] = True
                        else:
                            right_keypoints[i] = kps
                            right_detected[i] = True
                    elif vis_img is not None:
                        color = (0, 200, 0) if hand_label == "Left" else (200, 0, 0)
                        cv2.rectangle(vis_img, (rx1, ry1), (rx2, ry2),
                                      color, 1, cv2.LINE_AA)
                elif vis_img is not None:
                    color = (0, 200, 0) if hand_label == "Left" else (200, 0, 0)
                    cv2.rectangle(vis_img, (rx1, ry1), (rx2, ry2),
                                  color, 1, cv2.LINE_AA)

        else:
            # --- Full-frame detection (RTMDet + RTMPose) ---
            kps_arr, scores_arr = hand_model(img_bgr)
            # kps_arr: (N, 21, 2), scores_arr: (N, 21)
            if len(kps_arr) > 0:
                for hi in range(len(kps_arr)):
                    kps_2d = kps_arr[hi]       # (21, 2)
                    kp_scores = scores_arr[hi]  # (21,)
                    mean_score = float(kp_scores.mean())

                    if mean_score < min_kp_score:
                        continue

                    kps = np.zeros((num_kp, 3), dtype=np.float32)
                    kps[:, :2] = kps_2d
                    kps[:, 2] = kp_scores

                    # Determine left/right by x-position of wrist
                    # In non-selfie view: left hand is on right side of image
                    wrist_x = kps_2d[0, 0]
                    if wrist_x > src_w / 2:
                        hand_label = "Left"
                    else:
                        hand_label = "Right"

                    if vis_img is not None:
                        color = (0, 200, 0) if hand_label == "Left" else (200, 0, 0)
                        _draw_hand_keypoints(vis_img, kps[:, :2], color,
                                             hand_label, mean_score)

                    if need_scale:
                        kps[:, 0] *= target_width / src_w
                        kps[:, 1] *= target_height / src_h

                    if hand_label == "Left":
                        if not left_detected[i] or mean_score > left_keypoints[i, :, 2].mean():
                            left_keypoints[i] = kps
                            left_detected[i] = True
                    else:
                        if not right_detected[i] or mean_score > right_keypoints[i, :, 2].mean():
                            right_keypoints[i] = kps
                            right_detected[i] = True

        # Save visualisation
        if vis_img is not None:
            status_parts = []
            if left_detected[i]:
                status_parts.append("L:YES")
            else:
                status_parts.append("L:no")
            if right_detected[i]:
                status_parts.append("R:YES")
            else:
                status_parts.append("R:no")
            mode_tag = "ROI" if (hand_rois is not None and fidx in hand_rois) else "FULL"
            status = f"Frame {fidx} [{mode_tag}] | " + " | ".join(status_parts)
            cv2.putText(vis_img, status, (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(vis_img, status, (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 1, cv2.LINE_AA)
            vis_path = vis_dir_path / f"{fidx:06d}.jpg"
            cv2.imwrite(str(vis_path), vis_img)

    # Save
    output_path_obj = Path(output_path)
    output_path_obj.parent.mkdir(parents=True, exist_ok=True)

    save_dict = dict(
        frame_indices=np.array(frame_indices, dtype=np.int32),
        left_keypoints=left_keypoints,
        right_keypoints=right_keypoints,
        left_detected=left_detected,
        right_detected=right_detected,
        mp_to_smplx_left=np.array(MP_TO_SMPLX_LEFT, dtype=np.int32),
        mp_to_smplx_right=np.array(MP_TO_SMPLX_RIGHT, dtype=np.int32),
    )
    if need_scale:
        save_dict["target_resolution"] = np.array([target_width, target_height], dtype=np.int32)
        save_dict["source_resolution"] = np.array([src_w, src_h], dtype=np.int32)

    np.savez_compressed(str(output_path_obj), **save_dict)
    n_left = left_detected.sum()
    n_right = right_detected.sum()
    print(f"Saved hand keypoints to {output_path_obj}")
    print(f"  Left hand detected in {n_left}/{num_frames} frames")
    print(f"  Right hand detected in {n_right}/{num_frames} frames")
    if vis_dir_path is not None:
        print(f"  Visualisations saved to {vis_dir_path}/")


def main():
    parser = argparse.ArgumentParser(
        description="Extract hand keypoints from video frames using RTMPose (rtmlib)")
    # Input source (one of these is required)
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--frames-dir",
                             help="Directory with video frame images")
    input_group.add_argument("--video",
                             help="Path to video file (higher resolution = better detection)")
    # Output
    parser.add_argument("--output", required=True, help="Output .npz file path")
    # Target resolution for coordinate scaling
    parser.add_argument("--target-width", type=int, default=0,
                        help="Scale keypoint x-coords to this width (e.g. optimiser frame width)")
    parser.add_argument("--target-height", type=int, default=0,
                        help="Scale keypoint y-coords to this height (e.g. optimiser frame height)")
    # RTMPose options
    parser.add_argument("--min-kp-score", type=float, default=0.1,
                        help="Minimum mean keypoint score to accept a detection (default: 0.1)")
    parser.add_argument("--backend", default="onnxruntime",
                        help="rtmlib backend: onnxruntime, opencv, openvino (default: onnxruntime)")
    parser.add_argument("--device", default="cpu",
                        help="rtmlib device: cpu, cuda (default: cpu)")
    # Visualisation
    parser.add_argument("--vis-dir", default="",
                        help="Directory to save visualisation images with drawn keypoints")
    # SMPL-guided ROI
    parser.add_argument("--smpl-params-file", default="",
                        help="SMPL-X params .npz for hand ROI guidance (e.g. to_smpl.npz)")
    parser.add_argument("--smpl-model-path", default="",
                        help="Path to SMPL model directory (e.g. ~/work/assets/smpl-models)")
    parser.add_argument("--depth-dir", default="",
                        help="Depth directory for camera intrinsics (e.g. outputs/*/depths)")
    parser.add_argument("--smpl-model-type", default="smplx",
                        help="SMPL model type (default: smplx)")
    parser.add_argument("--gender", default="neutral",
                        help="SMPL gender (default: neutral)")
    parser.add_argument("--roi-scale", type=float, default=2.5,
                        help="Scale factor for hand ROI bounding box (default: 2.5)")

    args = parser.parse_args()
    extract_hand_keypoints(
        frames_dir=args.frames_dir or "",
        video_path=args.video or "",
        output_path=args.output,
        target_width=args.target_width,
        target_height=args.target_height,
        vis_dir=args.vis_dir,
        smpl_params_file=args.smpl_params_file,
        smpl_model_path=args.smpl_model_path,
        depth_dir=args.depth_dir,
        smpl_model_type=args.smpl_model_type,
        gender=args.gender,
        roi_scale=args.roi_scale,
        min_kp_score=args.min_kp_score,
        backend=args.backend,
        device=args.device,
    )


if __name__ == "__main__":
    main()
