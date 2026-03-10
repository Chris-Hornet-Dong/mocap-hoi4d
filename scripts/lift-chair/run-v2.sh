#!/bin/bash
# ============================================================================
# mocap-hoi4d v2 Pipeline Script  (SAM3D 物体重建路线)
# ============================================================================
# 用法:
#   bash scripts/lift-char/run-v2.sh                 # 运行全流程（跳过已完成阶段）
#   bash scripts/lift-char/run-v2.sh --overwrite     # 强制重新运行所有阶段
#
# 配置覆盖:
#   bash scripts/lift-char/run-v2.sh coarse_align.depth_align.align_iters=200
# ============================================================================
set -euo pipefail

# ── 解析参数 ────────────────────────────────────────────────────────
OVERWRITE=false
EXTRA_OVERRIDES=()
for arg in "$@"; do
  if [[ "$arg" == "--overwrite" ]]; then
    OVERWRITE=true
  else
    EXTRA_OVERRIDES+=("$arg")
  fi
done

DIR=$(cd "$(dirname "$0")/../.."; pwd)
cd "$DIR"

CONFIG=scripts/lift-chair/lift-chair-v2.yaml
OUTPUT_ROOT=outputs/lift-chair-v2

# ── 结果检测辅助函数 ──────────────────────────────────────────────
stage_done_file() {
  [[ "$OVERWRITE" == "true" ]] && return 1
  [[ -f "$1" ]]
}
stage_done_dir() {
  [[ "$OVERWRITE" == "true" ]] && return 1
  [[ -d "$1" ]] && [[ -n "$(ls -A "$1" 2>/dev/null)" ]]
}

# ============================================================================
# 分阶段运行（每个阶段自动检测是否已有结果）
# ============================================================================

# ── 阶段 1: Preprocessing ─────────────────────────────────────────
echo "════ Stage 1: Preprocessing ════"
if stage_done_dir "$OUTPUT_ROOT/depths"; then
  echo "  ⏭ Skipped (results exist: $OUTPUT_ROOT/depths/)"
else
  python -m mocap_hoi4d run "$CONFIG" \
    stages=[preprocessing] \
    "${EXTRA_OVERRIDES[@]}"
fi

# ── 阶段 2a: Human Reconstruction ─────────────────────────────────
echo "════ Stage 2a: Human Reconstruction ════"
if stage_done_file "$OUTPUT_ROOT/human_recon/sam3d_body/to_smpl.npz"; then
  echo "  ⏭ Skipped (results exist: human_recon/sam3d_body/to_smpl.npz)"
else
  python -m mocap_hoi4d run "$CONFIG" \
    stages=[human_recon] \
    "${EXTRA_OVERRIDES[@]}"
fi

# ── 阶段 2b: Object Reconstruction（SAM3D 重建 mesh）──────────────
echo "════ Stage 2b: Object Reconstruction ════"
if stage_done_file "$OUTPUT_ROOT/object_recon/sam3d_objects/object.ply"; then
  echo "  ⏭ Skipped (results exist: object_recon/sam3d_objects/object.ply)"
else
  python -m mocap_hoi4d run "$CONFIG" \
    stages=[object_recon] \
    "${EXTRA_OVERRIDES[@]}"
fi

# ── 阶段 3: Coarse Alignment ──────────────────────────────────────
echo "════ Stage 3: Coarse Alignment ════"
if stage_done_file "$OUTPUT_ROOT/coarse_align/smpl_params_aligned.npz" && \
   { stage_done_dir "$OUTPUT_ROOT/coarse_align/foundationpose_pose/debug/ob_in_cam_smoothed" || \
     stage_done_dir "$OUTPUT_ROOT/coarse_align/foundationpose_pose/debug/ob_in_cam"; }; then
  echo "  ⏭ Skipped (results exist: coarse_align/)"
else
  python -m mocap_hoi4d run "$CONFIG" \
    stages=[coarse_align] \
    "${EXTRA_OVERRIDES[@]}"
fi

# ── 阶段 4: Contact Optimization ──────────────────────────────────
echo "════ Stage 4: Contact Optimization ════"
if stage_done_file "$OUTPUT_ROOT/contact_opt/smpl_params_optimized.npz"; then
  echo "  ⏭ Skipped (results exist: contact_opt/smpl_params_optimized.npz)"
else
  python -m mocap_hoi4d run "$CONFIG" \
    stages=[contact_opt] \
    "${EXTRA_OVERRIDES[@]}"
fi

# ── 阶段 5: Physical Simulation ───────────────────────────────────
echo "════ Stage 5: Physical Simulation ════"
if stage_done_file "$OUTPUT_ROOT/physical_sim/exported_smplx.npz"; then
  echo "  ⏭ Skipped (results exist: physical_sim/exported_smplx.npz)"
else
  python -m mocap_hoi4d run "$CONFIG" \
    stages=[physical_sim] \
    "${EXTRA_OVERRIDES[@]}"
fi

echo ""
echo "════════════════════════════════════════════════════════════════"
echo "  ✅ All stages complete!"
echo "  Output: $OUTPUT_ROOT"
if [[ "$OVERWRITE" == "false" ]]; then
  echo "  (Tip: use --overwrite to force re-run all stages)"
fi
echo "════════════════════════════════════════════════════════════════"
