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
    ap.add_argument("--flat-hand-mean", action="store_true")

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

    # Loss weights
    ap.add_argument("--w-depth-human", type=float, default=1.0)
    ap.add_argument("--w-depth-object", type=float, default=1.0)
    ap.add_argument("--w-contact", type=float, default=50.0)
    ap.add_argument("--w-penetration", type=float, default=1.0)
    ap.add_argument("--w-smpl-pose-reg", type=float, default=0.01)
    ap.add_argument("--w-hand-pose-reg", type=float, default=0.001,
                    help="Regularization weight for hand pose parameters")
    ap.add_argument("--w-hand-pca-prior", type=float, default=5.0,
                    help="Hand PCA prior weight (penalises out-of-PCA-subspace poses)")
    ap.add_argument("--hand-pca-comps", type=int, default=12,
                    help="Number of PCA components for hand prior (default: 12)")
    ap.add_argument("--w-obj-pose-reg", type=float, default=0.01)
    ap.add_argument("--w-temporal-smpl", type=float, default=0.5)
    ap.add_argument("--w-temporal-obj", type=float, default=0.5)
    ap.add_argument("--w-temporal-obj-rot", type=float, default=0.5,
                    help="Temporal smoothness weight for object rotation")

    ap.add_argument("--contact-threshold", type=float, default=0.005,
                    help="Contact distance threshold in meters")
    ap.add_argument("--penetration-samples", type=int, default=4000)
    ap.add_argument("--max-depth-points", type=int, default=3000)

    ap.add_argument("--render-preview", action="store_true", default=True)
    ap.add_argument("--no-render-preview", dest="render_preview", action="store_false")
    ap.add_argument("--preview-fps", type=int, default=30)
    ap.add_argument("--debug-first-frame", action="store_true",
                    help="Render per-iteration debug images for the first frame")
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
        w_depth_human=args.w_depth_human,
        w_depth_object=args.w_depth_object,
        w_contact=args.w_contact,
        w_penetration=args.w_penetration,
        w_smpl_pose_reg=args.w_smpl_pose_reg,
        w_hand_pose_reg=args.w_hand_pose_reg,
        w_hand_pca_prior=args.w_hand_pca_prior,
        hand_pca_comps=args.hand_pca_comps,
        w_obj_pose_reg=args.w_obj_pose_reg,
        w_temporal_smpl=args.w_temporal_smpl,
        w_temporal_obj=args.w_temporal_obj,
        w_temporal_obj_rot=args.w_temporal_obj_rot,
        contact_threshold=args.contact_threshold,
        penetration_samples=args.penetration_samples,
        max_depth_points=args.max_depth_points,
        device=args.device,
        render_preview=args.render_preview,
        preview_fps=args.preview_fps,
        debug_first_frame=args.debug_first_frame,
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
          f"contact={cfg.w_contact}, penetration={cfg.w_penetration}")
    print(f"  Hand pose opt: {cfg.optimize_hand_pose}, "
          f"hand_reg={cfg.w_hand_pose_reg}, hand_pca={cfg.w_hand_pca_prior} "
          f"({cfg.hand_pca_comps} comps), contact_thresh={cfg.contact_threshold}")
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
