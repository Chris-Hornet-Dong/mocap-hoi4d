DIR=$(pwd)
INPUT_VIDEO=$DIR/assets/lift-chair.mp4
INPUT_OBJ_MESH=$DIR/assets/lift-chair-hunyuan3d.ply
OUTPUT_ROOT=$DIR/outputs/lift-chair-hy3d

SCALED_OBJ_MESH=$OUTPUT_ROOT/hy3d-scaled.ply

SAM3_CKPT=$HOME/work/hf-assets/sam3/sam3.pt
MOGE_CKPT=$HOME/work/hf-assets/moge-2-vitl-normal/model.pt

HUMAN_CONTACT_MESH=$DIR/assets/lift-char-480p-human_contact.obj
OBJECT_CONTACT_MESH=$DIR/assets/lift-chair-hy3d-contact.ply

# # Get masks from input video.
# echo "Get masks from input video."
# python mocap_hoi4d/tools/get_video_masks.py \
# --checkpoint-path $SAM3_CKPT \
# --video-path $INPUT_VIDEO \
# --output_dir $OUTPUT_ROOT/masks \
# --human-prompt "person" \
# --object-prompt "chair" \
# ;

# # Get video depths from input video.
# echo "Get video depths from input video."
# python mocap_hoi4d/tools/get_video_depths.py \
# --checkpoint-path $MOGE_CKPT \
# --video-path $INPUT_VIDEO \
# --output-dir $OUTPUT_ROOT/depths \
# ;
# python mocap_hoi4d/tools/viz_video_depths.py \
# --input-dir  $OUTPUT_ROOT/depths \
# --output-mp4 $OUTPUT_ROOT/depths/depth-viz.mp4 \
# --fps 30 \
# ;

# python mocap_hoi4d/tools/smooth_video_depths.py \
# --input-dir $OUTPUT_ROOT/depths \
# --mask-dir  $OUTPUT_ROOT/masks/human \
# --mask-dir  $OUTPUT_ROOT/masks/object \
# --output-dir $OUTPUT_ROOT/depths/smoothed \
# ;

# # Reconstruct human meshes via sam3d-body. 
# echo "Reconstruct human meshes via sam3d-body."
# python mocap_hoi4d/tools/run_sam_3d_body.py \
# --frames-dir $OUTPUT_ROOT/masks/frames \
# --masks-dir  $OUTPUT_ROOT/masks/human \
# --moge-dir   $OUTPUT_ROOT/depths \
# --output-dir $OUTPUT_ROOT/sam3d_body \
# --save-preview \
# ;
# # Convert MHR (sam3d-body output meshes topology) to smpl parameters.
# echo "Convert MHR (sam3d-body output meshes topology) to smpl parameters."
# python mocap_hoi4d/mhr_smpl/mhr_to_smpl.py \
#   --input-meshes-dir   $OUTPUT_ROOT/sam3d_body/frames \
#   --output-params-file $OUTPUT_ROOT/sam3d_body/to_smpl.npz \
#   --output-meshes-dir  $OUTPUT_ROOT/sam3d_body/to_smpl_meshes \
#   --smpl-model-path    $HOME/work/assets/smpl-models \
#   --smpl-model-type    smplx \
#   --gender             neutral \
#   --batch-size 256 \
#   --device cuda \
#   --tracking \
# ;
# # Align human to depth points and smooth smpl parameters.
# echo "Align human to depth points and smooth smpl parameters."
# python mocap_hoi4d/tools/align_smpl_to_depths_and_video.py \
#   --smpl-params-file $OUTPUT_ROOT/sam3d_body/to_smpl.npz \
#   --smpl-model-path  $HOME/work/assets/smpl-models \
#   --smpl-model-type  smplx \
#   --gender           neutral \
#   --depth-dir        $OUTPUT_ROOT/depths \
#   --human-mask-dir   $OUTPUT_ROOT/masks/human \
#   --frames-dir       $OUTPUT_ROOT/masks/frames \
#   --output-dir       $OUTPUT_ROOT/sam3d_body/smpl_aligned \
#   --device cuda \
#   --preview-renderer sam3d \
#   --align-iters 500 \
#   --align-lr 0.01 \
#   --temporal-init \
#   --temporal-smooth-weight 0.05 \
#   --reproj-weight 2.0 \
#   --reproj-sigma 3.0 \
#   --optimize-all-params \
#   --pose-lr-factor 0.5 \
#   --pose-reg-weight 0.05 \
#   --joint2d-weight 0.02 \
#   --smooth-global-orient --global-orient-smooth-alpha 0.8 \
#   --smooth-pose --pose-smooth-alpha 0.1 \
# ;


# conda run --prefix ~/work/envs/gvhmr python mocap_hoi4d/tools/run_gvhmr.py \
#   --video      $INPUT_VIDEO \
#   --output-dir $OUTPUT_ROOT/gvhmr \
#   -s \
# ;
# # Align human to depth points and smooth smpl parameters.
# echo "Align human to depth points and smooth smpl parameters."
# python mocap_hoi4d/tools/align_smpl_to_depths.py \
#   --using-gvhmr \
#   --smpl-params-file $OUTPUT_ROOT/gvhmr/smpl_params_global.npz \
#   --smpl-model-path  $HOME/work/assets/smpl-models \
#   --smpl-model-type  smplx \
#   --gender           neutral \
#   --depth-dir        $OUTPUT_ROOT/depths \
#   --human-mask-dir   $OUTPUT_ROOT/masks/human \
#   --frames-dir       $OUTPUT_ROOT/masks/frames \
#   --output-dir       $OUTPUT_ROOT/gvhmr/smpl_aligned \
#   --device cuda \
#   --preview-renderer sam3d \
#   --temporal-init \
#   --temporal-smooth-weight 0.8 \
#   --smooth-global-orient --global-orient-smooth-alpha 0.8 \
#   --smooth-pose --pose-smooth-alpha 0.8 \
# ;

# Reconstruct object via sam3d-objects.
# echo "Reconstruct object via sam3d-objects."
# python mocap_hoi4d/tools/run_sam_3d_objects.py \
# --video-path $INPUT_VIDEO \
# --masks-dir  $OUTPUT_ROOT/masks/object \
# --moge-dir   $OUTPUT_ROOT/depths \
# --output-dir $OUTPUT_ROOT/sam3d_objects \
# --frame-index 0 \
# --object-id 0 \
# ;
# python /home/featurize/work/Projects/mocap-hoi4d/mocap_hoi4d/tools/center_sam3d_ply.py \
#   --input-ply  $OUTPUT_ROOT/sam3d_objects/frame_000000_obj_0000.ply \
#   --output-ply $OUTPUT_ROOT/sam3d_objects/object.ply \
#   --output-offset-npy $OUTPUT_ROOT/sam3d_objects/object-offset-frame_000000_obj_0000.npy \
# ;


# python mocap_hoi4d/tools/scale_mesh.py \
#     --input  $INPUT_OBJ_MESH \
#     --output $SCALED_OBJ_MESH \
#     --scale 0.41

# # Fit object poses to depth points (v2 estimater).
# echo "Fit object poses to depth points (v2)."
# bash mocap_hoi4d/tools/foundationpose/run_video_pose.sh \
# --mesh-file  $SCALED_OBJ_MESH \
# --depth-dir  $OUTPUT_ROOT/depths \
# --mask-dir   $OUTPUT_ROOT/masks/object \
# --frames-dir $OUTPUT_ROOT/masks/frames \
# --output-dir $OUTPUT_ROOT/foundationpose_pose \
# --object-id 0 \
# --est-refine-iter 10 \
# --track-refine-iter 10 \
# --smooth-poses \
# --no-auto-scale-search \
# --debug 2 \
# --vis-mode bbox \
# "$@";

# bash mocap_hoi4d/tools/rgb_track/run_video_pose.sh \
# --mesh-file  $OUTPUT_ROOT/sam3d_objects/object.ply \
# --depth-dir  $OUTPUT_ROOT/depths \
# --mask-dir   $OUTPUT_ROOT/masks/object \
# --frames-dir $OUTPUT_ROOT/masks/frames \
# --output-dir $OUTPUT_ROOT/rgb_track \
# --debug 2 \
# "$@";
# python mocap_hoi4d/tools/align_object/run_align_object.py \
#   --rgb-dir    $OUTPUT_ROOT/masks/frames \
#   --mask-dir   $OUTPUT_ROOT/masks/object \
#   --depth-dir  $OUTPUT_ROOT/depths \
#   --mesh       $OUTPUT_ROOT/sam3d_objects/object.ply \
#   --output-dir $OUTPUT_ROOT/aligned_object \
#   --center-offset-npy $OUTPUT_ROOT/sam3d_objects/object-offset-frame_000000_obj_0001.npy \
#   --w-icp 1 \
#   --w-icp-visible-to-obs 1 \
#   --w-rgb 0 \
#   --w-sil 0 \
#   --w-smooth-trans 0 \
#   --w-smooth-rot 0 \
#   --icp-max-obs-points 2400 \
#   --icp-resample-interval 20 \
#   --run-stages "1,2" \
#   --stage1-frame-index 0 \
#   --stage2-iters 100 \
# "$@";

# # Render the final video.
# echo "Render the final video."
# python /home/featurize/work/Projects/mocap-hoi4d/mocap_hoi4d/tools/render_human_object_overlay.py \
#   --smpl-model-path  $HOME/work/assets/smpl-models \
#   --smpl-params-file $OUTPUT_ROOT/sam3d_body/smpl_aligned/smpl_params_aligned.npz \
#   --object-mesh-dir  $OUTPUT_ROOT/foundationpose_pose/posed_meshes_flipped \
#   --depth-dir        $OUTPUT_ROOT/depths \
#   --frames-dir       $OUTPUT_ROOT/masks/frames \
#   --output-dir       $OUTPUT_ROOT/final_viz \
#   --object-coord-mode flip \
#   --reverse-object-faces \
# ;


# python -m mocap_hoi4d.tools.extract_hand_keypoints \
#   --video          assets/lift-chair-860p.mp4 \
#   --output         $OUTPUT_ROOT/hand_keypoints.npz \
#   --target-width   480 \
#   --target-height  480 \
#   --vis-dir        $OUTPUT_ROOT/hand_keypoints_vis \
#   --smpl-params-file $OUTPUT_ROOT/sam3d_body/smpl_aligned/smpl_params_aligned.npz \
#   --smpl-model-path  $HOME/work/assets/smpl-models \
#   --depth-dir        $OUTPUT_ROOT/depths \
#   --roi-scale 2.5 \
#   --min-kp-score 0.1 \
# ;

# # Extract hand keypoints using HaMeR (replaces RTMPose version above).
# python -m mocap_hoi4d.tools.extract_hand_keypoints_hamer \
#   --video            assets/lift-chair-860p.mp4 \
#   --output           $OUTPUT_ROOT/hand_keypoints_hamer.npz \
#   --hamer-dir        $DIR/hamer \
#   --target-width     480 \
#   --target-height    480 \
#   --vis-dir          $OUTPUT_ROOT/hand_keypoints_hamer_vis \
#   --smpl-params-file $OUTPUT_ROOT/sam3d_body/smpl_aligned/smpl_params_aligned.npz \
#   --smpl-model-path  $HOME/work/assets/smpl-models \
#   --depth-dir        $OUTPUT_ROOT/depths \
# ;

# Run contact optimization.
python -m mocap_hoi4d.contact_opt.run_contact_opt \
  --human-contact-mesh  $HUMAN_CONTACT_MESH \
  --object-contact-mesh $OBJECT_CONTACT_MESH \
  --smpl-model-path     $HOME/work/assets/smpl-models \
  --smpl-params-file    $OUTPUT_ROOT/sam3d_body/smpl_aligned/smpl_params_aligned.npz \
  --object-pose-dir     $OUTPUT_ROOT/foundationpose_pose/debug/ob_in_cam_smoothed \
  --object-mesh-file    $SCALED_OBJ_MESH \
  --depth-dir           $OUTPUT_ROOT/depths \
  --human-mask-dir      $OUTPUT_ROOT/masks/human \
  --object-mask-dir     $OUTPUT_ROOT/masks/object \
  --frames-dir          $OUTPUT_ROOT/masks/frames \
  --hand-keypoints-file $OUTPUT_ROOT/hand_keypoints_hamer.npz \
  --output-dir          $OUTPUT_ROOT/contact_opt \
  --max-obj-vertices    2000 \
  --num-iters 500 \
  --hand-refine-iters 0 \
  --freeze-global-and-lower \
  --w-obj-pose-reg-frame0 0.5 \
  --w-hand-keypoints 8.0 \
  --w-refine-hand-keypoints 15.0 \
  --w-mano-hand-prior 3.0 \
  --w-refine-mano-hand-prior 8.0 \
  --w-mano-wrist-prior 1.5 \
  --w-refine-mano-wrist-prior 5.0 \
  --w-hand-pca-prior 3.0 \
  --w-refine-pca 0.3 \
  --refine-pca-comps 45 \
  --w-depth-human 10.0 \
  --w-depth-object 10.0 \
  --w-contact 50.0 \
  --w-refine-contact 60.0 \
  --w-refine-coverage 40.0 \
  --w-penetration 10.0 \
  --w-hand-penetration 20.0 \
  --w-refine-penetration 30.0 \
  --w-refine-non-contact-repulsion 40.0 \
  --w-temporal-smpl 3.0 \
  --w-temporal-smpl-orient 3.0 \
  --w-temporal-smpl-pose 3.0 \
  --w-temporal-hand 1.0 \
  --w-temporal-head 10.0 \
  --w-temporal-obj 1.5 \
  --w-temporal-obj-rot 1.5 \
  --w-temporal-contact 5.0 \
  --w-hand-frame0-prior 1.0 \
  --lock-contact-from-frame0 \
  --w-lock-contact 100.0 \
  --mano-nonframe0-scale 0.3 \
  --mano-jitter-threshold 3.0 \
  --mano-jitter-scale 0.05 \
  --w-smpl-global-reg 1.0 \
  --w-smpl-transl-reg 0.1 \
  --w-smpl-pose-reg 0.01 \
  --w-smpl-head-reg 5.0 \
  --render-preview \
  --debug-first-frame \
  --debug-num-frames 1 \
  --debug-iter-interval 10 \
;

# echo "Render the final video."
# python /home/featurize/work/Projects/mocap-hoi4d/mocap_hoi4d/tools/render_human_object_overlay.py \
#   --smpl-model-path  $HOME/work/assets/smpl-models \
#   --smpl-params-file $OUTPUT_ROOT/contact_opt/smpl_params_optimized.npz \
#   --object-mesh-dir  $OUTPUT_ROOT/contact_opt/posed_object_meshes \
#   --depth-dir        $OUTPUT_ROOT/depths \
#   --frames-dir       $OUTPUT_ROOT/masks/frames \
#   --output-dir       $OUTPUT_ROOT/contact_opt/final_viz \
#   --object-coord-mode flip \
#   --reverse-object-faces \
# ;
