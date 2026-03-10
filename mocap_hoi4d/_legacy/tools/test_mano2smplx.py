"""Test Mano2Smpl-X: fuse HaMeR MANO hand params into SMPLX body params.

Based on Mano2Smpl-X/mano2smplx.py logic:
  - Compute elbow global rotation via FK on SMPLX body kinematic chain
  - Convert HaMeR MANO global_orient to wrist local pose relative to elbow
  - Copy finger poses directly
  - Render comparison: original vs fused

IMPORTANT: flat_hand_mean=True is required for SMPLX as per Mano2Smpl-X README.
"""

import os
os.environ["PYOPENGL_PLATFORM"] = "egl"

import re
from pathlib import Path

import cv2
import numpy as np
import smplx
import torch
from scipy.spatial.transform import Rotation as R

# ── Paths ──────────────────────────────────────────────────────────────
SMPL_MODEL_PATH = "/home/featurize/work/assets/smpl-models"
SMPL_PARAMS_FILE = "outputs/lift-chair/sam3d_body/smpl_aligned/smpl_params_aligned.npz"
HAND_KP_FILE = "outputs/lift-chair/hand_keypoints_hamer.npz"
DEPTH_DIR = "outputs/lift-chair/depths"
VIDEO_FILE = "assets/lift-chair-860p.mp4"
OUTPUT_DIR = Path("outputs/lift-chair/mano2smplx_test")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# SMPLX body kinematic chain parents (22 joints: pelvis + 21 body joints)
SMPLX_PARENTS = [
    -1,  # 0  pelvis
     0,  # 1  left_hip
     0,  # 2  right_hip
     0,  # 3  spine1
     1,  # 4  left_knee
     2,  # 5  right_knee
     3,  # 6  spine2
     4,  # 7  left_ankle
     5,  # 8  right_ankle
     6,  # 9  spine3
     7,  # 10 left_foot
     8,  # 11 right_foot
     9,  # 12 neck
     9,  # 13 left_collar
     9,  # 14 right_collar
    12,  # 15 head
    13,  # 16 left_shoulder
    14,  # 17 right_shoulder
    16,  # 18 left_elbow
    17,  # 19 right_elbow
    18,  # 20 left_wrist
    19,  # 21 right_wrist
]


def compute_global_rotation(pose_axis_angles, joint_idx):
    """Compute a joint's global rotation by traversing the kinematic chain.

    Args:
        pose_axis_angles: (22, 3) array — global_orient (joint 0) + body_pose (joints 1..21)
        joint_idx: target joint index in [0, 21]

    Returns:
        (3, 3) global rotation matrix
    """
    global_rotation = np.eye(3)
    chain = []
    j = joint_idx
    while j != -1:
        chain.append(j)
        j = SMPLX_PARENTS[j]
    chain.reverse()

    global_rotation = np.eye(3)
    for j in chain:
        joint_rotation = R.from_rotvec(pose_axis_angles[j]).as_matrix()
        global_rotation = global_rotation @ joint_rotation
    return global_rotation


def fuse_mano_to_smplx(smpl_params, mano_data, frame_seq_idx, mano_frame_idx):
    """Fuse MANO hand parameters into SMPLX body parameters for a single frame.

    Following Mano2Smpl-X logic:
    1. Build full body pose (global_orient + 21 body joints) as (22, 3) axis-angle
    2. Compute global rotation of left elbow (joint 18) and right elbow (joint 19)
    3. Convert HaMeR's MANO global_orient to wrist local pose:
       - Apply 180-degree rotation around x-axis to MANO global_orient
       - wrist_local = inv(elbow_global) @ corrected_mano_global_orient
    4. For left hand: the extract script already applied the mirror (y,z negation
       of axis-angle = M @ R @ M), so stored values are already mirrored.
    5. Finger local rotations are copied directly.

    Returns:
        (body_pose, left_hand_pose, right_hand_pose)
    """
    go = smpl_params["global_orient"][frame_seq_idx].copy()      # (3,)
    bp = smpl_params["body_pose"][frame_seq_idx].copy()           # (63,) = 21 joints * 3

    # Build full pose (22, 3): joint 0 = global_orient, joints 1..21 = body_pose
    full_body_pose = np.concatenate([go.reshape(1, 3), bp.reshape(21, 3)], axis=0)  # (22, 3)

    # Elbow global rotations
    left_elbow_global_rot = compute_global_rotation(full_body_pose, 18)   # left elbow
    right_elbow_global_rot = compute_global_rotation(full_body_pose, 19)  # right elbow

    # 180-degree rotation around x-axis
    Rx180 = R.from_rotvec([np.pi, 0, 0]).as_matrix()

    result_bp = bp.copy()
    result_lhp = smpl_params["left_hand_pose"][frame_seq_idx].copy()
    result_rhp = smpl_params["right_hand_pose"][frame_seq_idx].copy()

    mi = mano_frame_idx

    # ── Left hand ──
    if mano_data["left_detected"][mi]:
        left_go_aa = mano_data["left_mano_global_orient"][mi]  # (3,) already mirrored
        left_wrist_global_rot = R.from_rotvec(left_go_aa).as_matrix()
        # Rotate 180 degrees around x-axis to fix wrist orientation
        left_wrist_global_rot = Rx180 @ left_wrist_global_rot
        left_wrist_pose = np.linalg.inv(left_elbow_global_rot) @ left_wrist_global_rot
        result_bp[57:60] = R.from_matrix(left_wrist_pose).as_rotvec()

        # Finger poses: direct copy (already correct)
        left_hp_aa = mano_data["left_mano_hand_pose"][mi]  # (45,)
        result_lhp = left_hp_aa.copy()

    # ── Right hand ──
    if mano_data["right_detected"][mi]:
        right_go_aa = mano_data["right_mano_global_orient"][mi]  # (3,)
        right_wrist_global_rot = R.from_rotvec(right_go_aa).as_matrix()
        # Rotate 180 degrees around x-axis to fix wrist orientation
        right_wrist_global_rot = Rx180 @ right_wrist_global_rot
        right_wrist_pose = np.linalg.inv(right_elbow_global_rot) @ right_wrist_global_rot
        result_bp[60:63] = R.from_matrix(right_wrist_pose).as_rotvec()

        # Finger poses: direct copy
        right_hp_aa = mano_data["right_mano_hand_pose"][mi]  # (45,)
        result_rhp = right_hp_aa.copy()

    return result_bp, result_lhp, result_rhp


def load_depth_intrinsics(depth_path):
    """Load camera intrinsics from a depth npz file."""
    dd = np.load(str(depth_path))
    if "intrinsics_denormalized" in dd:
        K = dd["intrinsics_denormalized"].reshape(3, 3)
    elif "intrinsics" in dd:
        dh, dw = dd["depth"].shape[:2]
        k = dd["intrinsics"].reshape(3, 3).astype(np.float64)
        K = np.array([
            [k[0, 0] * dw, 0, k[0, 2] * dw],
            [0, k[1, 1] * dh, k[1, 2] * dh],
            [0, 0, 1],
        ], dtype=np.float64)
    else:
        raise ValueError("No intrinsics found in depth file")
    h, w = dd["depth"].shape[:2]
    return K, h, w


def render_mesh(verts_gl, faces, K, h, w):
    """Render SMPLX mesh in OpenGL convention using pyrender."""
    import pyrender
    import trimesh

    f = 0.5 * (K[0, 0] + K[1, 1])
    tm = trimesh.Trimesh(verts_gl.copy(), faces.copy(), process=False)
    mat = pyrender.MetallicRoughnessMaterial(
        metallicFactor=0.0, alphaMode="OPAQUE",
        baseColorFactor=(0.85, 0.74, 0.65, 1.0),
    )
    scene = pyrender.Scene(
        bg_color=[0.12, 0.12, 0.12, 1.0],
        ambient_light=(0.3, 0.3, 0.3),
    )
    scene.add(pyrender.Mesh.from_trimesh(tm, material=mat))
    scene.add(
        pyrender.IntrinsicsCamera(fx=f, fy=f, cx=K[0, 2], cy=K[1, 2], zfar=1e12),
        pose=np.eye(4),
    )
    scene.add(
        pyrender.DirectionalLight(color=np.ones(3), intensity=2.0),
        pose=np.eye(4),
    )
    r = pyrender.OffscreenRenderer(w, h)
    color, _ = r.render(scene)
    r.delete()
    return cv2.cvtColor(color, cv2.COLOR_RGB2BGR)


def render_overlay(verts_gl, faces, K, h, w, bg_img):
    """Render SMPLX mesh overlaid on background image."""
    import pyrender
    import trimesh

    f = 0.5 * (K[0, 0] + K[1, 1])
    tm = trimesh.Trimesh(verts_gl.copy(), faces.copy(), process=False)
    mat = pyrender.MetallicRoughnessMaterial(
        metallicFactor=0.0, alphaMode="OPAQUE",
        baseColorFactor=(0.85, 0.74, 0.65, 0.8),
    )
    scene = pyrender.Scene(
        bg_color=[0.0, 0.0, 0.0, 0.0],
        ambient_light=(0.3, 0.3, 0.3),
    )
    scene.add(pyrender.Mesh.from_trimesh(tm, material=mat))
    scene.add(
        pyrender.IntrinsicsCamera(fx=f, fy=f, cx=K[0, 2], cy=K[1, 2], zfar=1e12),
        pose=np.eye(4),
    )
    scene.add(
        pyrender.DirectionalLight(color=np.ones(3), intensity=2.0),
        pose=np.eye(4),
    )
    r = pyrender.OffscreenRenderer(w, h)
    color, _ = r.render(scene, flags=pyrender.RenderFlags.RGBA)
    r.delete()

    # Composite
    color_f = color.astype(np.float32) / 255.0
    alpha = color_f[:, :, 3:4]
    rgb = color_f[:, :, :3]

    bg = bg_img.astype(np.float32) / 255.0
    if bg.shape[:2] != (h, w):
        bg = cv2.resize(bg, (w, h))

    # Convert pyrender RGB to BGR for cv2
    rgb_bgr = rgb[:, :, ::-1]
    out = rgb_bgr * alpha + bg * (1 - alpha)
    return np.clip(out * 255, 0, 255).astype(np.uint8)


def load_video_frame(video_path, frame_idx):
    """Load a specific frame from a video file."""
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        return None
    return frame


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load data
    smpl_params = dict(np.load(SMPL_PARAMS_FILE, allow_pickle=True))
    mano_data = dict(np.load(HAND_KP_FILE))

    frame_indices_smpl = smpl_params["frame_indices"]
    frame_indices_mano = mano_data["frame_indices"]

    # Build frame index mapping
    mano_fidx_to_idx = {int(fi): i for i, fi in enumerate(frame_indices_mano)}

    # Create SMPLX model with flat_hand_mean=True (as required by Mano2Smpl-X)
    model = smplx.create(
        model_path=SMPL_MODEL_PATH,
        model_type="smplx",
        gender="neutral",
        ext="npz",
        num_betas=10,
        use_pca=False,
        flat_hand_mean=True,  # IMPORTANT: Mano2Smpl-X requires this!
        batch_size=1,
    ).to(DEVICE)
    faces = np.asarray(model.faces, dtype=np.int32)

    # Also create model with flat_hand_mean=False for original params rendering
    # (original SMPLX params were likely fitted with flat_hand_mean=False)
    model_original = smplx.create(
        model_path=SMPL_MODEL_PATH,
        model_type="smplx",
        gender="neutral",
        ext="npz",
        num_betas=10,
        use_pca=False,
        flat_hand_mean=False,
        batch_size=1,
    ).to(DEVICE)

    # Build depth map
    depth_dir = Path(DEPTH_DIR)
    depth_map = {}
    for p in sorted(depth_dir.glob("frame_*.npz")):
        m = re.search(r"(\d+)", p.stem)
        if m:
            depth_map[int(m.group(1))] = p

    # Process and fuse all frames
    n_frames = len(frame_indices_smpl)
    fused_params = {
        "global_orient": smpl_params["global_orient"].copy(),
        "transl": smpl_params["transl"].copy(),
        "body_pose": smpl_params["body_pose"].copy(),
        "betas": smpl_params["betas"].copy(),
        "left_hand_pose": smpl_params["left_hand_pose"].copy(),
        "right_hand_pose": smpl_params["right_hand_pose"].copy(),
        "expression": smpl_params["expression"].copy(),
        "frame_indices": frame_indices_smpl.copy(),
    }

    fused_count = 0
    for si in range(n_frames):
        fidx = int(frame_indices_smpl[si])
        if fidx not in mano_fidx_to_idx:
            continue

        mi = mano_fidx_to_idx[fidx]
        if not mano_data["left_detected"][mi] and not mano_data["right_detected"][mi]:
            continue

        bp_new, lhp_new, rhp_new = fuse_mano_to_smplx(
            smpl_params, mano_data, si, mi,
        )
        fused_params["body_pose"][si] = bp_new
        fused_params["left_hand_pose"][si] = lhp_new
        fused_params["right_hand_pose"][si] = rhp_new
        fused_count += 1

    print(f"Fused MANO params for {fused_count}/{n_frames} frames")

    # Save fused params
    fused_file = OUTPUT_DIR / "smpl_params_mano_fused.npz"
    np.savez_compressed(str(fused_file), **fused_params)
    print(f"Saved fused params: {fused_file}")

    # ── Render comparison for selected frames ──
    test_frames = [0, n_frames // 4, n_frames // 2, 3 * n_frames // 4, n_frames - 1]
    test_frames = sorted(set(test_frames))

    all_rows = []
    for si in test_frames:
        fidx = int(frame_indices_smpl[si])

        # Get intrinsics
        if fidx in depth_map:
            K, h_img, w_img = load_depth_intrinsics(depth_map[fidx])
        else:
            print(f"  Skipping frame {fidx}: no depth data")
            continue

        # Load video frame for overlay
        video_frame = load_video_frame(VIDEO_FILE, fidx)
        if video_frame is not None:
            video_frame = cv2.resize(video_frame, (w_img, h_img))

        def make_kwargs(params_dict, model_to_use, seq_idx):
            kw = {
                "global_orient": torch.as_tensor(
                    params_dict["global_orient"][seq_idx],
                    device=DEVICE, dtype=torch.float32,
                ).unsqueeze(0),
                "body_pose": torch.as_tensor(
                    params_dict["body_pose"][seq_idx],
                    device=DEVICE, dtype=torch.float32,
                ).unsqueeze(0),
                "transl": torch.as_tensor(
                    params_dict["transl"][seq_idx],
                    device=DEVICE, dtype=torch.float32,
                ).unsqueeze(0),
                "betas": torch.as_tensor(
                    params_dict["betas"][seq_idx],
                    device=DEVICE, dtype=torch.float32,
                ).unsqueeze(0),
                "left_hand_pose": torch.as_tensor(
                    params_dict["left_hand_pose"][seq_idx],
                    device=DEVICE, dtype=torch.float32,
                ).unsqueeze(0),
                "right_hand_pose": torch.as_tensor(
                    params_dict["right_hand_pose"][seq_idx],
                    device=DEVICE, dtype=torch.float32,
                ).unsqueeze(0),
            }
            if "expression" in params_dict:
                kw["expression"] = torch.as_tensor(
                    params_dict["expression"][seq_idx],
                    device=DEVICE, dtype=torch.float32,
                ).unsqueeze(0)
            return kw

        # Render original SMPLX (with flat_hand_mean=False as that's how it was fitted)
        kw_orig = make_kwargs(smpl_params, model_original, si)
        with torch.no_grad():
            verts_orig = model_original(**kw_orig).vertices[0].cpu().numpy()

        # Render fused (with flat_hand_mean=True as required by Mano2Smpl-X)
        kw_fused = make_kwargs(fused_params, model, si)
        with torch.no_grad():
            verts_fused = model(**kw_fused).vertices[0].cpu().numpy()

        col_orig = render_mesh(verts_orig, faces, K, h_img, w_img)
        col_fused = render_mesh(verts_fused, faces, K, h_img, w_img)

        # Add labels
        cv2.putText(col_orig, f"Original SMPLX (frame {fidx})", (10, 25),
                     cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(col_fused, f"Fused MANO->SMPLX (frame {fidx})", (10, 25),
                     cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1, cv2.LINE_AA)

        row = np.concatenate([col_orig, col_fused], axis=1)

        # Add overlay if video frame available
        if video_frame is not None:
            ovl_orig = render_overlay(verts_orig, faces, K, h_img, w_img, video_frame)
            ovl_fused = render_overlay(verts_fused, faces, K, h_img, w_img, video_frame)
            cv2.putText(ovl_orig, "Original overlay", (10, 25),
                         cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(ovl_fused, "Fused overlay", (10, 25),
                         cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1, cv2.LINE_AA)
            overlay_row = np.concatenate([ovl_orig, ovl_fused], axis=1)
            row = np.concatenate([row, overlay_row], axis=0)

        # Crop around hands for detail view
        with torch.no_grad():
            joints_orig = model_original(**kw_orig).joints[0].cpu().numpy()

        hand_crops = []
        for side_name, jidx in [("LEFT hand", 20), ("RIGHT hand", 21)]:
            pt = joints_orig[jidx].copy()
            # Project to 2D (OpenGL -> camera coords)
            pt[1] *= -1
            pt[2] *= -1
            z = max(pt[2], 1e-6)
            cu = int(K[0, 0] * pt[0] / z + K[0, 2])
            cv_c = int(K[1, 1] * pt[1] / z + K[1, 2])
            cs = 100  # crop size in pixels

            y1, y2 = max(0, cv_c - cs), min(h_img, cv_c + cs)
            x1, x2 = max(0, cu - cs), min(w_img, cu + cs)
            if y2 - y1 < 20 or x2 - x1 < 20:
                continue

            crop_orig = col_orig[y1:y2, x1:x2].copy()
            crop_fused = col_fused[y1:y2, x1:x2].copy()

            # Scale up
            scale = 3
            crop_orig = cv2.resize(crop_orig, None, fx=scale, fy=scale,
                                   interpolation=cv2.INTER_LINEAR)
            crop_fused = cv2.resize(crop_fused, None, fx=scale, fy=scale,
                                    interpolation=cv2.INTER_LINEAR)

            cv2.putText(crop_orig, f"{side_name} Original", (10, 30),
                         cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2, cv2.LINE_AA)
            cv2.putText(crop_fused, f"{side_name} Fused", (10, 30),
                         cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2, cv2.LINE_AA)

            hand_crops.append(np.concatenate([crop_orig, crop_fused], axis=1))

        # Combine hand crops
        if hand_crops:
            # Make all crops the same width
            max_w = max(c.shape[1] for c in hand_crops)
            padded = []
            for c in hand_crops:
                if c.shape[1] < max_w:
                    pad = np.full((c.shape[0], max_w - c.shape[1], 3), 30, dtype=np.uint8)
                    c = np.concatenate([c, pad], axis=1)
                padded.append(c)

            crops_combined = np.concatenate(padded, axis=0)

            # Fit crops to same width as row
            if crops_combined.shape[1] < row.shape[1]:
                pad = np.full((crops_combined.shape[0], row.shape[1] - crops_combined.shape[1], 3),
                              30, dtype=np.uint8)
                crops_combined = np.concatenate([crops_combined, pad], axis=1)
            elif crops_combined.shape[1] > row.shape[1]:
                crops_combined = crops_combined[:, :row.shape[1]]

            sep = np.full((4, row.shape[1], 3), 128, dtype=np.uint8)
            row = np.concatenate([row, sep, crops_combined], axis=0)

        # Save individual frame
        cv2.imwrite(str(OUTPUT_DIR / f"comparison_frame_{fidx:06d}.png"), row)
        print(f"  Saved comparison for frame {fidx}")

        all_rows.append(row)

    # Save combined comparison (all test frames stacked)
    if all_rows:
        # Make all rows same width
        max_w = max(r.shape[1] for r in all_rows)
        padded_rows = []
        for r in all_rows:
            if r.shape[1] < max_w:
                pad = np.full((r.shape[0], max_w - r.shape[1], 3), 30, dtype=np.uint8)
                r = np.concatenate([r, pad], axis=1)
            padded_rows.append(r)
            # Add separator
            padded_rows.append(np.full((8, max_w, 3), 200, dtype=np.uint8))

        combined = np.concatenate(padded_rows[:-1], axis=0)  # remove last separator
        cv2.imwrite(str(OUTPUT_DIR / "comparison_all.png"), combined)
        print(f"\nSaved combined comparison: {OUTPUT_DIR / 'comparison_all.png'}")

    # ── Render video comparison ──
    print("\nRendering comparison video...")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    video_out_path = OUTPUT_DIR / "mano2smplx_comparison.mp4"

    # Get dimensions from first frame
    first_fidx = int(frame_indices_smpl[0])
    if first_fidx in depth_map:
        K0, h0, w0 = load_depth_intrinsics(depth_map[first_fidx])
    else:
        print("Cannot determine video dimensions, skipping video")
        return

    writer = cv2.VideoWriter(str(video_out_path), fourcc, 15, (w0 * 2, h0))

    for si in range(n_frames):
        fidx = int(frame_indices_smpl[si])
        if fidx not in depth_map:
            continue

        K, h_img, w_img = load_depth_intrinsics(depth_map[fidx])

        kw_orig = make_kwargs(smpl_params, model_original, si)
        kw_fused = make_kwargs(fused_params, model, si)

        with torch.no_grad():
            verts_orig = model_original(**kw_orig).vertices[0].cpu().numpy()
            verts_fused = model(**kw_fused).vertices[0].cpu().numpy()

        # Use video frame as background if possible
        vf = load_video_frame(VIDEO_FILE, fidx)
        if vf is not None:
            vf = cv2.resize(vf, (w_img, h_img))
            frame_orig = render_overlay(verts_orig, faces, K, h_img, w_img, vf)
            frame_fused = render_overlay(verts_fused, faces, K, h_img, w_img, vf)
        else:
            frame_orig = render_mesh(verts_orig, faces, K, h_img, w_img)
            frame_fused = render_mesh(verts_fused, faces, K, h_img, w_img)

        cv2.putText(frame_orig, "Original", (10, 25),
                     cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(frame_fused, "MANO Fused", (10, 25),
                     cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(frame_orig, f"Frame {fidx}", (10, 50),
                     cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

        combined_frame = np.concatenate([frame_orig, frame_fused], axis=1)
        writer.write(combined_frame)

        if si % 10 == 0:
            print(f"  Video frame {si}/{n_frames}")

    writer.release()
    print(f"Saved comparison video: {video_out_path}")

    # Also encode with ffmpeg for better compatibility
    mp4_path = OUTPUT_DIR / "mano2smplx_comparison_h264.mp4"
    os.system(
        f"ffmpeg -y -i {video_out_path} -c:v libx264 -pix_fmt yuv420p {mp4_path} "
        f"2>/dev/null"
    )
    if mp4_path.exists():
        print(f"Saved H.264 video: {mp4_path}")


if __name__ == "__main__":
    main()
