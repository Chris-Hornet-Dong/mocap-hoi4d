#!/bin/bash
# ============================================================================
# mocap-hoi4d Pipeline Script  (SAM3D 物体重建路线)
# ============================================================================
# 用法:
#   bash scripts/lift-chair/run.sh                 # 运行全流程（自动跳过已完成阶段）
#   bash scripts/lift-chair/run.sh --overwrite     # 强制重新运行所有阶段
#
# 配置覆盖:
#   bash scripts/lift-chair/run.sh coarse_align.depth_align.align_iters=200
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

CONFIG=scripts/lift-chair/lift-chair.yaml

# ── 构建 overwrite 覆盖 ──────────────────────────────────────────
OVERWRITE_OVERRIDE=()
if [[ "$OVERWRITE" == "true" ]]; then
  OVERWRITE_OVERRIDE+=("overwrite=true")
fi

# ============================================================================
# 分阶段运行（每个 backend 内部自动检测是否已有结果并决定跳过）
# ============================================================================

# echo "════ Stage 1: Preprocessing ════"
# python -m mocap_hoi4d run "$CONFIG" \
#   stages=[preprocessing] \
#   "${OVERWRITE_OVERRIDE[@]}" \
#   "${EXTRA_OVERRIDES[@]}"

# echo "════ Stage 2a: Human Reconstruction ════"
# python -m mocap_hoi4d run "$CONFIG" \
#   stages=[human_recon] \
#   "${OVERWRITE_OVERRIDE[@]}" \
#   "${EXTRA_OVERRIDES[@]}"

# echo "════ Stage 2b: Object Reconstruction ════"
# python -m mocap_hoi4d run "$CONFIG" \
#   stages=[object_recon] \
#   "${OVERWRITE_OVERRIDE[@]}" \
#   "${EXTRA_OVERRIDES[@]}"

# echo "════ Stage 3: Coarse Alignment ════"
# python -m mocap_hoi4d run "$CONFIG" \
#   stages=[coarse_align] \
#   "${OVERWRITE_OVERRIDE[@]}" \
#   "${EXTRA_OVERRIDES[@]}"

# echo "════ Stage 4: Contact Optimization ════"
# python -m mocap_hoi4d run "$CONFIG" \
#   stages=[contact_opt] \
#   "${OVERWRITE_OVERRIDE[@]}" \
#   "${EXTRA_OVERRIDES[@]}"

echo "════ Stage 5: Physical Simulation ════"
python -m mocap_hoi4d run "$CONFIG" \
  stages=[physical_sim] \
  "${OVERWRITE_OVERRIDE[@]}" \
  "${EXTRA_OVERRIDES[@]}"

echo ""
echo "════════════════════════════════════════════════════════════════"
echo "  ✅ All stages complete!"
echo "  Output: outputs/lift-chair"
if [[ "$OVERWRITE" == "false" ]]; then
  echo "  (Tip: use --overwrite to force re-run all stages)"
fi
echo "════════════════════════════════════════════════════════════════"
