#!/usr/bin/env python3
"""Joint optimisation of SMPL human parameters and object poses with contact
and penetration constraints.

Usage example:
    python -m mocap_hoi4d.contact_opt.run_contact_opt \
        --smpl-params-file  outputs/lift-chair/sam3d_body/smpl_aligned/smpl_params_aligned.npz \
        --smpl-model-path   ~/work/assets/smpl-models \
        --object-pose-dir   outputs/lift-chair/foundationpose_pose/debug/ob_in_cam_smoothed \
        --object-mesh-file  outputs/lift-chair/sam3d_objects/object.ply \
        --human-contact-mesh  assets/lift-char-480p-human_contact_red.obj \
        --object-contact-mesh assets/lift-char-480p-object_contact_red.ply \
        --depth-dir         outputs/lift-chair/depths \
        --human-mask-dir    outputs/lift-chair/masks/human \
        --object-mask-dir   outputs/lift-chair/masks/object \
        --frames-dir        outputs/lift-chair/masks/frames \
        --output-dir        outputs/lift-chair/contact_opt
"""

from __future__ import annotations

import argparse
import os

import torch

from .optimizer import ContactOptConfig, ContactOptimizer


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Joint optimisation of SMPL + object poses with contact constraints.",
    )

    # I/O
    ap.add_argument("--smpl-params-file", required=True)
    ap.add_argument("--smpl-model-path", required=True)
    ap.add_argument("--object-pose-dir", required=True,
                    help="Dir of per-frame 4x4 .txt poses (e.g. from FoundationPose)")
    ap.add_argument("--object-mesh-file", required=True,
                    help="Canonical object mesh (.ply)")
    ap.add_argument("--human-contact-mesh", required=True,
                    help="Colored human mesh with red = contactable vertices")
    ap.add_argument("--object-contact-mesh", required=True,
                    help="Colored object mesh with red = contactable vertices")
    ap.add_argument("--depth-dir", required=True)
    ap.add_argument("--human-mask-dir", required=True)
    ap.add_argument("--object-mask-dir", required=True)
    ap.add_argument("--frames-dir", required=True, help="RGB frames directory")
    ap.add_argument("--output-dir", required=True)

    # SMPL model config
    ap.add_argument("--smpl-model-type", default="smplx", choices=["smpl", "smplx"])
    ap.add_argument("--gender", default="neutral", choices=["neutral", "male", "female"])
    ap.add_argument("--model-ext", default="npz", choices=["npz", "pkl"])
    ap.add_argument("--num-betas", type=int, default=10)
    ap.add_argument("--use-pca", action="store_true")
    ap.add_argument("--flat-hand-mean", action="store_true", default=True)
    ap.add_argument("--no-flat-hand-mean", dest="flat_hand_mean", action="store_false")

    # Optimization
    ap.add_argument("--num-iters", type=int, default=300)
    ap.add_argument("--lr-smpl-transl", type=float, default=3e-3)
    ap.add_argument("--lr-smpl-orient", type=float, default=1e-3)
    ap.add_argument("--lr-smpl-pose", type=float, default=5e-4)
    ap.add_argument("--lr-hand-pose", type=float, default=1e-2)
    ap.add_argument("--lr-obj-transl", type=float, default=3e-3)
    ap.add_argument("--lr-obj-rot", type=float, default=1e-3)

    ap.add_argument("--optimize-hand-pose", action="store_true", default=True,
                    help="Optimize SMPL-X hand pose parameters for grasping")
    ap.add_argument("--no-optimize-hand-pose", dest="optimize_hand_pose",
                    action="store_false")
    ap.add_argument("--freeze-global-and-lower", action="store_true", default=False,
                    help="Freeze global_orient, transl, and lower-body joint poses")

    # Loss weights
    ap.add_argument("--w-depth-human", type=float, default=1.0)
    ap.add_argument("--w-depth-object", type=float, default=1.0)
    ap.add_argument("--w-contact", type=float, default=50.0)
    ap.add_argument("--w-penetration", type=float, default=10.0)
    ap.add_argument("--w-hand-penetration", type=float, default=20.0,
                    help="Weight for hand-specific penetration loss in main stage")
    ap.add_argument("--w-smpl-pose-reg", type=float, default=0.01)
    ap.add_argument("--w-smpl-head-reg", type=float, default=0.0,
                    help="Extra regularization weight for head/neck joints toward init (0 = disabled)")
    ap.add_argument("--w-smpl-global-reg", type=float, default=1.0,
                    help="Regularization weight for global orientation toward init")
    ap.add_argument("--w-smpl-transl-reg", type=float, default=1.0,
                    help="Regularization weight for translation toward init")
    ap.add_argument("--w-hand-pose-reg", type=float, default=0.001,
                    help="Regularization weight for hand pose parameters")
    ap.add_argument("--w-hand-pca-prior", type=float, default=5.0,
                    help="Hand PCA prior weight (penalises out-of-PCA-subspace poses)")
    ap.add_argument("--hand-pca-comps", type=int, default=12,
                    help="Number of PCA components for hand prior (default: 12)")
    ap.add_argument("--w-obj-pose-reg", type=float, default=0.01)
    ap.add_argument("--w-obj-pose-reg-frame0", type=float, default=5.0,
                    help="Stronger object pose regularization for first frame")
    ap.add_argument("--w-temporal-smpl", type=float, default=0.5)
    ap.add_argument("--w-temporal-smpl-orient", type=float, default=0.5,
                    help="Temporal smoothness weight for global orient")
    ap.add_argument("--w-temporal-smpl-pose", type=float, default=0.5,
                    help="Temporal smoothness weight for body pose")
    ap.add_argument("--w-temporal-hand", type=float, default=0.5,
                    help="Temporal smoothness weight for hand pose")
    ap.add_argument("--w-temporal-head", type=float, default=5.0,
                    help="Extra temporal smoothness weight for head/neck/spine joints")
    ap.add_argument("--w-temporal-obj", type=float, default=0.5)
    ap.add_argument("--w-temporal-obj-rot", type=float, default=0.5,
                    help="Temporal smoothness weight for object rotation")
    ap.add_argument("--w-temporal-contact", type=float, default=5.0,
                    help="Temporal consistency weight for contact vertex positions")
    ap.add_argument("--w-hand-frame0-prior", type=float, default=1.0,
                    help="Weight to pull non-first-frame hand pose toward frame-0 pose")
    ap.add_argument("--lock-contact-from-frame0", action="store_true", default=False,
                    help="Record frame-0 contact positions and enforce them on all subsequent frames")
    ap.add_argument("--lock-contact-threshold", type=float, default=0.02,
                    help="Distance threshold (m) for determining actual contact when locking (default: 0.02)")
    ap.add_argument("--w-lock-contact", type=float, default=100.0,
                    help="Weight for locked contact positions (used with --lock-contact-from-frame0)")

    # MANO damping for non-first frames
    ap.add_argument("--mano-nonframe0-scale", type=float, default=0.3,
                    help="Scale MANO prior weights by this factor for frame > 0")
    ap.add_argument("--mano-jitter-threshold", type=float, default=3.0,
                    help="L2 norm threshold to detect MANO jitter between frames")
    ap.add_argument("--mano-jitter-scale", type=float, default=0.05,
                    help="Scale MANO prior weights by this when jitter is detected")

    ap.add_argument("--contact-threshold", type=float, default=0.005,
                    help="Contact distance threshold in meters")
    ap.add_argument("--penetration-samples", type=int, default=5000)
    ap.add_argument("--max-depth-points", type=int, default=3000)
    ap.add_argument("--max-obj-vertices", type=int, default=5000,
                    help="Simplify object mesh if it exceeds this vertex count (0 to disable)")

    # SDF penetration
    ap.add_argument("--sdf-resolution", type=int, default=128,
                    help="Resolution of the SDF grid (N³ voxels)")
    ap.add_argument("--sdf-padding", type=float, default=0.1,
                    help="Padding around object bounding box for SDF grid (metres)")

    # Hand refinement stage
    ap.add_argument("--hand-refine-iters", type=int, default=200,
                    help="Iterations for hand contact refinement stage (0 to disable)")
    ap.add_argument("--lr-hand-refine", type=float, default=1e-2)
    ap.add_argument("--lr-wrist-refine", type=float, default=5e-3,
                    help="Learning rate for wrist joint optimisation in refinement")
    ap.add_argument("--w-refine-contact", type=float, default=50.0)
    ap.add_argument("--w-refine-coverage", type=float, default=30.0,
                    help="Weight for contact coverage maximisation in refinement")
    ap.add_argument("--w-refine-penetration", type=float, default=30.0,
                    help="Weight for hand penetration loss in refinement")
    ap.add_argument("--w-refine-pca", type=float, default=0.5)
    ap.add_argument("--w-refine-wrist-reg", type=float, default=1.0,
                    help="Regularization weight for wrist joints in refinement")
    ap.add_argument("--w-refine-non-contact-repulsion", type=float, default=40.0,
                    help="Weight for non-contact repulsion loss in refinement")
    ap.add_argument("--refine-non-contact-threshold", type=float, default=0.025,
                    help="Distance threshold for non-contact repulsion (metres)")
    ap.add_argument("--refine-contact-threshold", type=float, default=0.005)
    ap.add_argument("--refine-pca-comps", type=int, default=45,
                    help="PCA components for refinement stage (45 = no PCA constraint)")

    # Hand 2D keypoint loss
    ap.add_argument("--hand-keypoints-file", default="",
                    help="Path to .npz with MediaPipe hand keypoints (from extract_hand_keypoints.py)")
    ap.add_argument("--w-hand-keypoints", type=float, default=5.0,
                    help="Weight for 2D hand keypoint reprojection loss (main stage)")
    ap.add_argument("--w-refine-hand-keypoints", type=float, default=10.0,
                    help="Weight for 2D hand keypoint reprojection loss (refinement)")

    # MANO hand pose prior from HaMeR
    ap.add_argument("--w-mano-hand-prior", type=float, default=2.0,
                    help="Weight for MANO 3D hand pose prior from HaMeR (main stage)")
    ap.add_argument("--w-refine-mano-hand-prior", type=float, default=5.0,
                    help="Weight for MANO 3D hand pose prior from HaMeR (refinement)")
    ap.add_argument("--mano-init-hand-pose", action="store_true", default=True,
                    help="Initialize SMPL-X hand pose from HaMeR MANO predictions")
    ap.add_argument("--no-mano-init-hand-pose", dest="mano_init_hand_pose",
                    action="store_false")

    # MANO wrist orientation prior from HaMeR
    ap.add_argument("--w-mano-wrist-prior", type=float, default=1.0,
                    help="Weight for MANO wrist orientation prior from HaMeR (main stage)")
    ap.add_argument("--w-refine-mano-wrist-prior", type=float, default=3.0,
                    help="Weight for MANO wrist orientation prior from HaMeR (refinement)")

    ap.add_argument("--render-preview", action="store_true", default=True)
    ap.add_argument("--no-render-preview", dest="render_preview", action="store_false")
    ap.add_argument("--preview-fps", type=int, default=30)
    ap.add_argument("--debug-first-frame", action="store_true",
                    help="Render per-iteration debug images for the first frame")
    ap.add_argument("--debug-num-frames", type=int, default=1,
                    help="Number of frames (from 0) to export debug iterations for (default: 1)")
    ap.add_argument("--debug-iter-interval", type=int, default=5,
                    help="Render debug image every N iterations (default: 5)")

    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    return ap.parse_args()


def main() -> None:
    args = parse_args()

    cfg = ContactOptConfig(
        smpl_params_file=os.path.expanduser(args.smpl_params_file),
        smpl_model_path=os.path.expanduser(args.smpl_model_path),
        object_pose_dir=os.path.expanduser(args.object_pose_dir),
        object_mesh_file=os.path.expanduser(args.object_mesh_file),
        human_contact_mesh=os.path.expanduser(args.human_contact_mesh),
        object_contact_mesh=os.path.expanduser(args.object_contact_mesh),
        depth_dir=os.path.expanduser(args.depth_dir),
        human_mask_dir=os.path.expanduser(args.human_mask_dir),
        object_mask_dir=os.path.expanduser(args.object_mask_dir),
        frames_dir=os.path.expanduser(args.frames_dir),
        output_dir=os.path.expanduser(args.output_dir),
        smpl_model_type=args.smpl_model_type,
        gender=args.gender,
        model_ext=args.model_ext,
        num_betas=args.num_betas,
        use_pca=args.use_pca,
        flat_hand_mean=args.flat_hand_mean,
        num_iters=args.num_iters,
        lr_smpl_transl=args.lr_smpl_transl,
        lr_smpl_orient=args.lr_smpl_orient,
        lr_smpl_pose=args.lr_smpl_pose,
        lr_hand_pose=args.lr_hand_pose,
        lr_obj_transl=args.lr_obj_transl,
        lr_obj_rot=args.lr_obj_rot,
        optimize_hand_pose=args.optimize_hand_pose,
        freeze_global_and_lower=args.freeze_global_and_lower,
        w_depth_human=args.w_depth_human,
        w_depth_object=args.w_depth_object,
        w_contact=args.w_contact,
        w_penetration=args.w_penetration,
        w_hand_penetration=args.w_hand_penetration,
        w_smpl_pose_reg=args.w_smpl_pose_reg,
        w_smpl_head_reg=args.w_smpl_head_reg,
        w_smpl_global_reg=args.w_smpl_global_reg,
        w_smpl_transl_reg=args.w_smpl_transl_reg,
        w_hand_pose_reg=args.w_hand_pose_reg,
        w_hand_pca_prior=args.w_hand_pca_prior,
        hand_pca_comps=args.hand_pca_comps,
        w_obj_pose_reg=args.w_obj_pose_reg,
        w_obj_pose_reg_frame0=args.w_obj_pose_reg_frame0,
        w_temporal_smpl=args.w_temporal_smpl,
        w_temporal_smpl_orient=args.w_temporal_smpl_orient,
        w_temporal_smpl_pose=args.w_temporal_smpl_pose,
        w_temporal_hand=args.w_temporal_hand,
        w_temporal_head=args.w_temporal_head,
        w_temporal_obj=args.w_temporal_obj,
        w_temporal_obj_rot=args.w_temporal_obj_rot,
        w_temporal_contact=args.w_temporal_contact,
        w_hand_frame0_prior=args.w_hand_frame0_prior,
        lock_contact_from_frame0=args.lock_contact_from_frame0,
        lock_contact_threshold=args.lock_contact_threshold,
        w_lock_contact=args.w_lock_contact,
        mano_nonframe0_scale=args.mano_nonframe0_scale,
        mano_jitter_threshold=args.mano_jitter_threshold,
        mano_jitter_scale=args.mano_jitter_scale,
        contact_threshold=args.contact_threshold,
        penetration_samples=args.penetration_samples,
        max_depth_points=args.max_depth_points,
        max_obj_vertices=args.max_obj_vertices,
        sdf_resolution=args.sdf_resolution,
        sdf_padding=args.sdf_padding,
        hand_refine_iters=args.hand_refine_iters,
        lr_hand_refine=args.lr_hand_refine,
        lr_wrist_refine=args.lr_wrist_refine,
        w_refine_contact=args.w_refine_contact,
        w_refine_coverage=args.w_refine_coverage,
        w_refine_penetration=args.w_refine_penetration,
        w_refine_pca=args.w_refine_pca,
        w_refine_wrist_reg=args.w_refine_wrist_reg,
        w_refine_non_contact_repulsion=args.w_refine_non_contact_repulsion,
        refine_non_contact_threshold=args.refine_non_contact_threshold,
        refine_contact_threshold=args.refine_contact_threshold,
        refine_pca_comps=args.refine_pca_comps,
        hand_keypoints_file=os.path.expanduser(args.hand_keypoints_file) if args.hand_keypoints_file else "",
        w_hand_keypoints=args.w_hand_keypoints,
        w_refine_hand_keypoints=args.w_refine_hand_keypoints,
        w_mano_hand_prior=args.w_mano_hand_prior,
        w_refine_mano_hand_prior=args.w_refine_mano_hand_prior,
        mano_init_hand_pose=args.mano_init_hand_pose,
        w_mano_wrist_prior=args.w_mano_wrist_prior,
        w_refine_mano_wrist_prior=args.w_refine_mano_wrist_prior,
        device=args.device,
        render_preview=args.render_preview,
        preview_fps=args.preview_fps,
        debug_first_frame=args.debug_first_frame,
        debug_num_frames=args.debug_num_frames,
        debug_iter_interval=args.debug_iter_interval,
    )

    print("=" * 60)
    print("Contact-aware joint optimisation of SMPL + object poses")
    print("=" * 60)
    print(f"  SMPL params: {cfg.smpl_params_file}")
    print(f"  Object poses: {cfg.object_pose_dir}")
    print(f"  Object mesh: {cfg.object_mesh_file}")
    print(f"  Human contact mesh: {cfg.human_contact_mesh}")
    print(f"  Object contact mesh: {cfg.object_contact_mesh}")
    print(f"  Output: {cfg.output_dir}")
    print(f"  Device: {cfg.device}")
    print(f"  Iterations: {cfg.num_iters}")
    print(f"  Weights: depth_h={cfg.w_depth_human}, depth_o={cfg.w_depth_object}, "
          f"contact={cfg.w_contact}, penetration={cfg.w_penetration}, "
          f"hand_pen={cfg.w_hand_penetration}")
    print(f"  Hand pose opt: {cfg.optimize_hand_pose}, "
          f"hand_reg={cfg.w_hand_pose_reg}, hand_pca={cfg.w_hand_pca_prior} "
          f"({cfg.hand_pca_comps} comps), contact_thresh={cfg.contact_threshold}")
    print(f"  Hand refine: {cfg.hand_refine_iters} iters, "
          f"contact={cfg.w_refine_contact}, coverage={cfg.w_refine_coverage}, "
          f"pen={cfg.w_refine_penetration}, pca={cfg.w_refine_pca} "
          f"({cfg.refine_pca_comps} comps), wrist_reg={cfg.w_refine_wrist_reg}, "
          f"nc_repul={cfg.w_refine_non_contact_repulsion} "
          f"(thresh={cfg.refine_non_contact_threshold})")
    if cfg.hand_keypoints_file:
        print(f"  Hand keypoints: {cfg.hand_keypoints_file}, "
              f"w_main={cfg.w_hand_keypoints}, w_refine={cfg.w_refine_hand_keypoints}")
        print(f"  MANO prior: w_main={cfg.w_mano_hand_prior}, "
              f"w_refine={cfg.w_refine_mano_hand_prior}, "
              f"init={cfg.mano_init_hand_pose}")
        print(f"  MANO wrist prior: w_main={cfg.w_mano_wrist_prior}, "
              f"w_refine={cfg.w_refine_mano_wrist_prior}")
    print("=" * 60)

    opt = ContactOptimizer(cfg)

    print("\nRunning joint optimisation...")
    out_params, obj_poses = opt.optimize()

    print("\nSaving results...")
    opt.save_results(out_params, obj_poses)

    if cfg.render_preview:
        print("\nAssembling preview video...")
        opt.render_preview_video()

    print("\nDone.")


if __name__ == "__main__":
    main()
