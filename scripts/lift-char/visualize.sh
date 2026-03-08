INPUT_VIDEO=assets/lift-chair.mp4
OUTPUT_ROOT=outputs/lift-chair
SMPL_MODEL_PATH=$HOME/work/assets/smpl-models

# python -m mocap_hoi4d.visualization.visualize_video_masks_depths \
#   --video-path $INPUT_VIDEO \
#   --mask-dir   $OUTPUT_ROOT/masks \
#   --depth-dir  $OUTPUT_ROOT/depths \
#   --output-path $OUTPUT_ROOT/visualize/00-input.mp4 \
# ;

# python -m mocap_hoi4d.visualization.visualize_smpl_alignment \
#   --smpl-params-before $OUTPUT_ROOT/sam3d_body/to_smpl.npz \
#   --smpl-params-after  $OUTPUT_ROOT/sam3d_body/smpl_aligned/smpl_params_aligned.npz \
#   --smpl-model-path    $SMPL_MODEL_PATH \
#   --depth-dir          $OUTPUT_ROOT/depths \
#   --human-mask-dir     $OUTPUT_ROOT/masks/human \
#   --frames-dir         $OUTPUT_ROOT/masks/frames \
#   --output-path        $OUTPUT_ROOT/visualize/01-smpl-alignment.mp4 \
# ;

# python -m mocap_hoi4d.visualization.visualize_object_tracking \
#   --posed-meshes-dir  $OUTPUT_ROOT/foundationpose_pose/posed_meshes_flipped \
#   --flip-yz \
#   --depth-dir         $OUTPUT_ROOT/depths \
#   --object-mask-dir   $OUTPUT_ROOT/masks/object \
#   --frames-dir        $OUTPUT_ROOT/masks/frames \
#   --output-path       $OUTPUT_ROOT/visualize/02-object-tracking.mp4 \
#   --erode-size 0 \
#   --error-percentile 97 \
# ;
  # --object-mesh       $OUTPUT_ROOT/sam3d_objects/object.ply \
  # --object-poses-dir  $OUTPUT_ROOT/contact_opt-with_hamer-2/object_poses \

# python -m mocap_hoi4d.visualization.visualize_human_object \
#   --smpl-params        $OUTPUT_ROOT/sam3d_body/smpl_aligned/smpl_params_aligned.npz \
#   --smpl-model-path    $SMPL_MODEL_PATH \
#   --object-meshes-dir  $OUTPUT_ROOT/foundationpose_pose/posed_meshes_flipped \
#   --object-flip-yz \
#   --depth-dir          $OUTPUT_ROOT/depths \
#   --human-mask-dir     $OUTPUT_ROOT/masks/human \
#   --object-mask-dir    $OUTPUT_ROOT/masks/object \
#   --frames-dir         $OUTPUT_ROOT/masks/frames \
#   --output-path        $OUTPUT_ROOT/visualize/03-human-object.mp4 \
#   --output-mode        overlay \
#   --erode-size 0 \
# ;

# python -m mocap_hoi4d.visualization.visualize_stages \
#   --frames-dir   $OUTPUT_ROOT/masks/frames \
#   --depth-dir    $OUTPUT_ROOT/depths \
#   --output-path  $OUTPUT_ROOT/visualize/04-contact_opt.mp4 \
#   --stage '{"label":"Aligned + object","smpl_params":"'$OUTPUT_ROOT'/sam3d_body/smpl_aligned/smpl_params_aligned.npz", "smpl_model_path":"'$SMPL_MODEL_PATH'", "object_meshes_dir":"'$OUTPUT_ROOT'/foundationpose_pose/posed_meshes_flipped", "object_flip_yz":true}' \
#   --stage '{"label":"Contact opt","human_meshes_dir":"'$OUTPUT_ROOT'/contact_opt-with_hamer-2/smpl_meshes", "human_flip_yz":true, "object_meshes_dir":"'$OUTPUT_ROOT'/contact_opt-with_hamer-2/posed_object_meshes", "object_flip_yz":true}' \
# ;

# python -m mocap_hoi4d.visualization.visualize_human_object \
#   --human-meshes-dir   $OUTPUT_ROOT/contact_opt-with_hamer-2/smpl_meshes \
#   --human-flip-yz \
#   --object-meshes-dir  $OUTPUT_ROOT/contact_opt-with_hamer-2/posed_object_meshes \
#   --object-flip-yz \
#   --depth-dir          $OUTPUT_ROOT/depths \
#   --frames-dir         $OUTPUT_ROOT/masks/frames \
#   --output-path        $OUTPUT_ROOT/visualize/05-contact_opt-overlay-side.mp4 \
#   --output-mode        rgb-overlay \
#   --side-view \
# ;

python -m mocap_hoi4d.visualization.visualize_stages \
  --frames-dir   $OUTPUT_ROOT/masks/frames \
  --depth-dir    $OUTPUT_ROOT/depths \
  --output-path  $OUTPUT_ROOT/visualize/06-compare-aligned-contact-physical.mp4 \
  --stage '{"label":"Aligned + object","smpl_params":"'$OUTPUT_ROOT'/sam3d_body/smpl_aligned/smpl_params_aligned.npz", "smpl_model_path":"'$SMPL_MODEL_PATH'", "object_meshes_dir":"'$OUTPUT_ROOT'/foundationpose_pose/posed_meshes_flipped", "object_flip_yz":true}' \
  --stage '{"label":"Contact opt","human_meshes_dir":"'$OUTPUT_ROOT'/contact_opt-with_hamer-2/smpl_meshes", "human_flip_yz":true, "object_meshes_dir":"'$OUTPUT_ROOT'/contact_opt-with_hamer-2/posed_object_meshes", "object_flip_yz":true}' \
  --stage '{"label":"Physical tracking","smpl_params":"'$OUTPUT_ROOT'/physical_tracking-dynamic_object-v5/export/smpl_params_optimized.npz", "smpl_model_path":"'$SMPL_MODEL_PATH'", "flat_hand_mean":true, "zero_toe":true, "object_mesh":"'$OUTPUT_ROOT'/sam3d_objects/object.ply", "object_poses_dir":"'$OUTPUT_ROOT'/physical_tracking-dynamic_object-v5/export/object_poses"}' \
;
