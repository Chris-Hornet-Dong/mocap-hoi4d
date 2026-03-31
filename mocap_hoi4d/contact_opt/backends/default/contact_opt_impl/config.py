"""Configuration dataclass for contact-aware joint optimisation."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ContactOptConfig:
    smpl_params_file: str = ""
    smpl_model_path: str = ""
    object_pose_dir: str = ""
    object_mesh_file: str = ""
    human_contact_mesh: str = ""
    object_contact_mesh: str = ""
    depth_dir: str = ""
    human_mask_dir: str = ""
    object_mask_dir: str = ""
    human_obj_id: int | None = None      # which obj_id to use in human mask dir (None = all)
    object_obj_id: int | None = None     # which obj_id to use in object mask dir (None = all)
    frames_dir: str = ""
    output_dir: str = ""

    smpl_model_type: str = "smplx"
    gender: str = "neutral"
    model_ext: str = "npz"
    num_betas: int = 10
    use_pca: bool = False
    flat_hand_mean: bool = True

    num_iters: int = 300

    lr_smpl_transl: float = 3e-3
    lr_smpl_orient: float = 1e-3
    lr_smpl_pose: float = 5e-4
    lr_hand_pose: float = 1e-2
    lr_obj_transl: float = 3e-3
    lr_obj_rot: float = 1e-3

    optimize_hand_pose: bool = True
    freeze_global_and_lower: bool = False  # freeze global_orient, transl, and lower-body joints

    w_depth_human: float = 1.0
    w_depth_object: float = 1.0
    w_contact: float = 50.0
    w_penetration: float = 10.0
    w_hand_penetration: float = 20.0
    w_smpl_pose_reg: float = 0.01
    w_smpl_head_reg: float = 0.0        # extra regularization for head/neck joints toward init (0 = disabled)
    w_smpl_global_reg: float = 1.0      # regularize global_orient toward init
    w_smpl_transl_reg: float = 1.0      # regularize transl toward init
    w_hand_pose_reg: float = 0.001
    w_hand_pca_prior: float = 3.0
    hand_pca_comps: int = 12
    w_obj_pose_reg: float = 0.01
    w_obj_pose_reg_frame0: float = 5.0    # stronger reg for first frame to stay close to input
    w_temporal_smpl: float = 3.0
    w_temporal_smpl_orient: float = 3.0   # temporal smoothness for global_orient
    w_temporal_smpl_pose: float = 3.0     # temporal smoothness for body_pose
    w_temporal_head: float = 10.0         # extra temporal smoothness for head/neck/spine
    w_temporal_hand: float = 1.0          # temporal smoothness for hand_pose
    w_temporal_obj: float = 1.5
    w_temporal_obj_rot: float = 1.5

    # MANO damping for non-first frames
    mano_nonframe0_scale: float = 0.3     # scale MANO weights by this for frame > 0
    mano_jitter_threshold: float = 3.0    # L2 change threshold to detect jitter
    mano_jitter_scale: float = 0.05       # further scale when jitter detected

    # Hand pose frame-0 prior: pull non-first-frame hand pose toward frame-0
    w_hand_frame0_prior: float = 1.0

    # Lock contact region from frame-0: record contact positions after first
    # frame and enforce them on all subsequent frames (replaces contact + temporal contact).
    lock_contact_from_frame0: bool = False
    lock_contact_threshold: float = 0.02  # distance (m) to decide "actually in contact"
    w_lock_contact: float = 100.0         # weight for locked contact positions

    # Contact temporal consistency
    w_temporal_contact: float = 5.0       # pull contact verts toward prev-frame positions

    contact_threshold: float = 0.005
    penetration_samples: int = 5000
    max_depth_points: int = 3000
    max_obj_vertices: int = 5000

    # SDF-based penetration loss
    sdf_resolution: int = 128
    sdf_padding: float = 0.1

    # Hand refinement stage
    hand_refine_iters: int = 200
    lr_hand_refine: float = 1e-2
    lr_wrist_refine: float = 5e-3
    w_refine_contact: float = 50.0
    w_refine_coverage: float = 30.0
    w_refine_penetration: float = 30.0
    w_refine_pca: float = 0.3
    w_refine_wrist_reg: float = 1.0
    w_refine_non_contact_repulsion: float = 40.0
    refine_non_contact_threshold: float = 0.025
    refine_contact_threshold: float = 0.005
    refine_pca_comps: int = 45

    # Hand keypoint loss (2D reprojection from MediaPipe)
    hand_keypoints_file: str = ""
    w_hand_keypoints: float = 5.0
    w_refine_hand_keypoints: float = 10.0

    # MANO hand pose prior from HaMeR (3D pose regularization)
    w_mano_hand_prior: float = 3.0
    w_refine_mano_hand_prior: float = 8.0
    mano_init_hand_pose: bool = True
    # MANO wrist orientation prior from HaMeR (global_orient regularization)
    w_mano_wrist_prior: float = 1.5
    w_refine_mano_wrist_prior: float = 5.0

    device: str = "cuda"
    render_preview: bool = True
    preview_fps: int = 30
    debug_first_frame: bool = False
    debug_num_frames: int = 1           # how many frames to export debug iterations for (starting from 0)
    debug_iter_interval: int = 5
