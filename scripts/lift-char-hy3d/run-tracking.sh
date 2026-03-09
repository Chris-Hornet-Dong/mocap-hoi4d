#!/bin/bash
set -e
cd /home/featurize/work/Projects/mocap-hoi4d

CONDA_ENV=~/work/envs/isaacgym
SMPL_MODEL=~/work/assets/smpl-models
SMPL_PARAMS=outputs/lift-chair/contact_opt-with_hamer-2/smpl_params_optimized.npz
OBJ_MESH=outputs/lift-chair/sam3d_objects/object.ply
OBJ_POSES=outputs/lift-chair/contact_opt-with_hamer-2/object_poses
OUTPUT_DIR=outputs/lift-chair/physical_tracking-dynamic_object-v5

# # 1. Prepare (skip — already done)
# conda run --prefix $CONDA_ENV --no-capture-output \
#   python -m mocap_hoi4d.physical_tracking.main prepare \
#     --smpl-model-path $SMPL_MODEL \
#     --smpl-params-file $SMPL_PARAMS \
#     --object-mesh $OBJ_MESH \
#     --object-poses $OBJ_POSES \
#     --output-dir $OUTPUT_DIR \
#     --manually-fix-around-x-degrees -10 \
#     --l-leg-freeze-until-frame 10 \
#     --r-leg-freeze-until-frame 10

# # 2. Preview prepared
# conda run --prefix $CONDA_ENV --no-capture-output \
#   python -m mocap_hoi4d.physical_tracking.main preview \
#     --output-dir $OUTPUT_DIR \
#     --device 0 \
#     --smpl-model-path $SMPL_MODEL \
#     --source prepared
# exit

# 3. Train with dynamic object + reference force curriculum
#    Kp=150 for first 500 epochs, then linear decay to 0 by epoch 3000.
# conda run --prefix $CONDA_ENV --no-capture-output \
#   python -m mocap_hoi4d.physical_tracking.main train \
#     --output-dir $OUTPUT_DIR \
#     --device 0 \
#     --num-envs 512 \
#     --smpl-model-path $SMPL_MODEL \
#     --video-interval 500 \
#     --dynamic-object \
#     --obj-ref-kp 0 \
#     --obj-ref-kd 0 \
#     --obj-ref-kp-orient 0 \
#     --obj-ref-kd-orient 0 \
#     --obj-ref-decay-start 0 \
#     --obj-ref-decay-end 0 \
#     --contact-reward-weight 0.2 \
#     --contact-warmup-steps 3 \
#     --max-depenetration-velocity 5 \
#     --num-position-iterations 8 \
#     --init-settle-steps 30 \
#     --settle-attract-steps 0 \
#     --settle-attract-radius 0.1 \
#     --settle-adhesion-kp 200 \
#     --init-settle-dump-dir $OUTPUT_DIR/settle_debug \
#     --no-random-init \
#     --episode-length 150 \
#     --vel-reward-weight 0.10 \
#     --action-scale-factor 0.5 \
#     --hand-orient-weight-scale 0.3 \
#     --hand-pos-related-weight-scale 0.5 \
#     --obj-reward-term-threshold 0.1 \
#     --obj-reward-term-steps 5 \
# "$@";

# 4. Test + Export (export uses the same rollout as the video)
conda run --prefix $CONDA_ENV --no-capture-output \
  python -m mocap_hoi4d.physical_tracking.main test \
    --output-dir $OUTPUT_DIR \
    --ckpt $OUTPUT_DIR/ckpt \
    --save-video $OUTPUT_DIR/test_rollout.mp4 \
    --export-smplx \
    --device 0 \
    --smpl-model-path $SMPL_MODEL \
    --dynamic-object \
    --obj-ref-kp 0 \
    --obj-ref-kd 0 \
    --obj-ref-kp-orient 0 \
    --obj-ref-kd-orient 0 \
    --contact-reward-weight 0.2 \
    --contact-warmup-steps 3 \
    --max-depenetration-velocity 5 \
    --num-position-iterations 8 \
    --init-settle-steps 30 \
    --settle-attract-steps 0 \
    --settle-attract-radius 0.1 \
    --settle-adhesion-kp 200 \
    --no-random-init \
    --episode-length 150 \
    --action-scale-factor 0.5 \
    --hand-orient-weight-scale 0.3 \
    --hand-pos-related-weight-scale 0.5 \
    --obj-reward-term-threshold 0.1 \
    --obj-reward-term-steps 5 \
    --video-layout front

# # 5. Export
# conda run --prefix $CONDA_ENV --no-capture-output \
#   python -m mocap_hoi4d.physical_tracking.main export \
#     --output-dir $OUTPUT_DIR \
#     --ckpt $OUTPUT_DIR/ckpt \
#     --device 0 \
#     --smpl-model-path $SMPL_MODEL \
#     --dynamic-object \
#     --obj-ref-kp 0 \
#     --obj-ref-kd 0 \
#     --obj-ref-kp-orient 0 \
#     --obj-ref-kd-orient 0 \
#     --contact-reward-weight 0.2 \
#     --contact-warmup-steps 3 \
#     --max-depenetration-velocity 5 \
#     --num-position-iterations 8 \
#     --init-settle-steps 30 \
#     --settle-attract-steps 0 \
#     --settle-attract-radius 0.1 \
#     --settle-adhesion-kp 200 \
#     --no-random-init \
#     --episode-length 150 \
#     --action-scale-factor 0.5 \
#     --hand-orient-weight-scale 0.3 \
#     --hand-pos-related-weight-scale 0.5 \
#     --obj-reward-term-threshold 0.1 \
#     --obj-reward-term-steps 5
