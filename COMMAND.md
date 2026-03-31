# COMMAND / 命令说明

## Purpose

This document records the reproducible commands for rerunning the `lift-chair` pipeline from scratch in the `mocap-hoi4d` conda environment. It includes the historical autogen-YAML rerun, and the current integrated workflow where topology remap can happen automatically inside the pipeline before `contact_opt`, while still stopping at MP4 generation and skipping `physical_sim`.

本文档记录了如何在 `mocap-hoi4d` conda 环境中，从头重跑 `lift-chair` pipeline。内容同时包含历史上使用 autogen YAML 的 rerun 记录，以及当前已经集成到 pipeline 内部的自动拓扑转换流程；整体仍然是跑到最终 MP4 为止，并且跳过 `physical_sim`。

## Pipeline Auto Topology Remap

The pipeline now has built-in object-contact topology checking before `contact_opt`.

现在 pipeline 已经内置了物体接触网格的拓扑检查逻辑，会在 `contact_opt` 之前自动执行。

- If `contact_opt.object_contact_mesh` and the reconstructed canonical object mesh already share the same vertex topology, the pipeline uses the configured mesh directly.
- If topology mismatches, the pipeline automatically runs topology transfer plus color migration, writes a canonical-topology contact mesh under `<output_root>/contact_annotation/`, and then feeds that generated mesh into `contact_opt`.
- The default generated filename rule is `<source_stem>-canonical-autogen.ply`.
- 如果 `contact_opt.object_contact_mesh` 和当前重建出的 canonical object mesh 拓扑一致，pipeline 会直接使用原始配置里的接触网格。
- 如果拓扑不一致，pipeline 会自动执行拓扑转换和颜色迁移，在 `<output_root>/contact_annotation/` 下生成新的 canonical 拓扑接触网格，再把这个生成文件送入 `contact_opt`。
- 默认生成文件名规则是 `<source_stem>-canonical-autogen.ply`。

Default config knobs:

默认可调参数：

```yaml
contact_opt:
  auto_object_contact_mesh:
    enabled: true
    icp_threshold: 0.15
    icp_max_iter: 200
    output_subdir: contact_annotation
    output_suffix: -canonical-autogen
```

Recommended integrated config for future mismatch cases:

今后如果遇到新的拓扑不一致 case，推荐直接使用已经显式打开该逻辑的配置：

- `scripts/lift-chair/lift-chair-local.yaml`

The old manual preprocessing script is still available for one-off asset generation:

旧的手动预处理脚本仍然保留，可用于单次资产生成：

- `scripts/lift-chair/regenerate_contact_annotation_autogen.py`

Recommended one-shot command with the integrated workflow:

当前推荐的一次性完整命令如下，直接使用普通 local YAML 即可：

```bash
cd /data/ydongbd/mocap-hoi4d
source /data/ydongbd/miniconda3/etc/profile.d/conda.sh
conda activate mocap-hoi4d
export CUDA_VISIBLE_DEVICES=0 PYOPENGL_PLATFORM=egl MPLBACKEND=Agg
python -m mocap_hoi4d run scripts/lift-chair/lift-chair-local.yaml \
  output_root=outputs/lift-chair-local-auto-remap-run \
  'stages=[preprocessing,human_recon,object_recon,coarse_align,contact_opt]' \
  overwrite=true
```

## Files Used In This Rerun

Latest rerun config:

本次重新运行使用的核心文件：

- YAML: `scripts/lift-chair/lift-chair-local-contact-autogen-v1.yaml`
- Regenerated contact asset: `outputs/lift-chair-local/contact_annotation/contact-object-canonical-autogen-v1.ply`
- Regeneration script: `scripts/lift-chair/regenerate_contact_annotation_autogen.py`
- New rerun output root: `outputs/lift-chair-local-contact-autogen-rerun-v2`

Important note:

重要说明：

- The YAML itself still has a default `output_root: outputs/lift-chair-local-contact-autogen-v1`.
- In the actual rerun, `output_root=outputs/lift-chair-local-contact-autogen-rerun-v2` was passed on the command line to avoid touching older results.
- YAML 文件内部仍然保留默认的 `output_root: outputs/lift-chair-local-contact-autogen-v1`。
- 但这次实际重跑时，命令行显式传入了 `output_root=outputs/lift-chair-local-contact-autogen-rerun-v2`，这样不会覆盖旧结果。

## Safety Rule

For future reruns, prefer creating a new output directory instead of deleting previous outputs.

后续如果还要重跑，优先新建一个新的输出目录，不要直接删除旧结果；删除已有结果前应先确认。

## Environment Setup

Run everything from the project root:

所有命令都在项目根目录执行：

```bash
cd /data/ydongbd/mocap-hoi4d
source /data/ydongbd/miniconda3/etc/profile.d/conda.sh
conda activate mocap-hoi4d
```

Recommended runtime env:

推荐统一设置以下环境变量：

```bash
export PYOPENGL_PLATFORM=egl
export MPLBACKEND=Agg
```

## Regenerate The Contact Asset

This step rebuilds the object-contact mesh by transferring the old painted contact regions onto the new canonical mesh topology.

这一步会把原先手工/旧资产上的接触染色区域，迁移到新的 canonical mesh 拓扑上。

Inputs:

输入文件：

- Old colored contact mesh: `assets/demo/lift-chair/contact-object-sam3do.ply`
- New canonical mesh: `outputs/lift-chair-local-contact-autogen-v1/object_recon/canonical_mesh.ply`
- Output mesh: `outputs/lift-chair-local/contact_annotation/contact-object-canonical-autogen-v1.ply`

Command used:

实际使用命令：

```bash
cd /data/ydongbd/mocap-hoi4d
source /data/ydongbd/miniconda3/etc/profile.d/conda.sh
conda activate mocap-hoi4d
python scripts/lift-chair/regenerate_contact_annotation_autogen.py \
  --source-contact-mesh assets/demo/lift-chair/contact-object-sam3do.ply \
  --target-canonical-mesh outputs/lift-chair-local-contact-autogen-v1/object_recon/canonical_mesh.ply \
  --output-mesh outputs/lift-chair-local/contact_annotation/contact-object-canonical-autogen-v1.ply
```

Observed regeneration stats:

本次生成时记录到的关键统计：

- ICP fitness: `1.000000`
- ICP RMSE: `0.019716`
- NN mean distance: `0.022157`
- Output contact verts: `red=1375`, `green=5510`

## Stage-By-Stage Rerun Commands

These are the commands used for the new rerun in `outputs/lift-chair-local-contact-autogen-rerun-v2`.

下面这些是本次新 rerun 目录 `outputs/lift-chair-local-contact-autogen-rerun-v2` 实际使用的命令。

### 1. Preprocessing

预处理阶段，负责视频拆帧、分割、基础输入整理。

```bash
cd /data/ydongbd/mocap-hoi4d
source /data/ydongbd/miniconda3/etc/profile.d/conda.sh
conda activate mocap-hoi4d
export CUDA_VISIBLE_DEVICES=0 PYOPENGL_PLATFORM=egl MPLBACKEND=Agg
python -m mocap_hoi4d run scripts/lift-chair/lift-chair-local-contact-autogen-v1.yaml \
  output_root=outputs/lift-chair-local-contact-autogen-rerun-v2 \
  'stages=[preprocessing]' \
  overwrite=true
```

### 2. Human Reconstruction

人体重建阶段，包含 SAM-3D-Body 和手部估计相关结果。

```bash
cd /data/ydongbd/mocap-hoi4d
source /data/ydongbd/miniconda3/etc/profile.d/conda.sh
conda activate mocap-hoi4d
export CUDA_VISIBLE_DEVICES=0 PYOPENGL_PLATFORM=egl MPLBACKEND=Agg
python -m mocap_hoi4d run scripts/lift-chair/lift-chair-local-contact-autogen-v1.yaml \
  output_root=outputs/lift-chair-local-contact-autogen-rerun-v2 \
  'stages=[human_recon]' \
  overwrite=true
```

### 3. Object Reconstruction

物体重建阶段，恢复当前资产对应的 canonical mesh。

```bash
cd /data/ydongbd/mocap-hoi4d
source /data/ydongbd/miniconda3/etc/profile.d/conda.sh
conda activate mocap-hoi4d
export CUDA_VISIBLE_DEVICES=1 PYOPENGL_PLATFORM=egl MPLBACKEND=Agg
python -m mocap_hoi4d run scripts/lift-chair/lift-chair-local-contact-autogen-v1.yaml \
  output_root=outputs/lift-chair-local-contact-autogen-rerun-v2 \
  'stages=[object_recon]' \
  overwrite=true
```

### 4. Coarse Alignment

粗对齐阶段，生成人体和物体的时序初始化。

```bash
cd /data/ydongbd/mocap-hoi4d
source /data/ydongbd/miniconda3/etc/profile.d/conda.sh
conda activate mocap-hoi4d
export CUDA_VISIBLE_DEVICES=1 PYOPENGL_PLATFORM=egl MPLBACKEND=Agg
python -m mocap_hoi4d run scripts/lift-chair/lift-chair-local-contact-autogen-v1.yaml \
  output_root=outputs/lift-chair-local-contact-autogen-rerun-v2 \
  'stages=[coarse_align]' \
  overwrite=true
```

### 5. Contact Optimization

接触优化阶段，使用新的 autogen 接触资产做逐帧优化，并生成最终 MP4。

```bash
cd /data/ydongbd/mocap-hoi4d
source /data/ydongbd/miniconda3/etc/profile.d/conda.sh
conda activate mocap-hoi4d
export CUDA_VISIBLE_DEVICES=0 PYOPENGL_PLATFORM=egl MPLBACKEND=Agg
python -m mocap_hoi4d run scripts/lift-chair/lift-chair-local-contact-autogen-v1.yaml \
  output_root=outputs/lift-chair-local-contact-autogen-rerun-v2 \
  'stages=[contact_opt]' \
  overwrite=true
```

## One-Shot Command

If you want to rerun the full pipeline in a fresh output directory and still skip `physical_sim`, use:

如果你想在一个全新的输出目录中，一次性从头跑到 `contact_opt`，同时继续跳过 `physical_sim`，可以用：

```bash
cd /data/ydongbd/mocap-hoi4d
source /data/ydongbd/miniconda3/etc/profile.d/conda.sh
conda activate mocap-hoi4d
export CUDA_VISIBLE_DEVICES=0 PYOPENGL_PLATFORM=egl MPLBACKEND=Agg
python -m mocap_hoi4d run scripts/lift-chair/lift-chair-local-contact-autogen-v1.yaml \
  output_root=outputs/lift-chair-local-contact-autogen-rerun-v2 \
  'stages=[preprocessing,human_recon,object_recon,coarse_align,contact_opt]' \
  overwrite=true
```

## Important Notes

- `physical_sim` was intentionally not run.
- The rerun used the regenerated mesh `outputs/lift-chair-local/contact_annotation/contact-object-canonical-autogen-v1.ply`.
- `overwrite=true` was used together with a new `output_root`, so the rerun stayed isolated from older outputs.
- The autogen YAML was necessary for that historical rerun because the topology-fix logic had not yet been integrated into the pipeline.
- With the current codebase, the standard `lift-chair-local.yaml` can already trigger automatic topology remap inside `contact_opt` when needed.

- 这次没有运行 `physical_sim`，是按要求刻意跳过的。
- 这次重跑使用的是重新生成后的接触资产 `outputs/lift-chair-local/contact_annotation/contact-object-canonical-autogen-v1.ply`。
- 本次用了 `overwrite=true`，但同时也显式指定了新的 `output_root`，因此不会去覆盖旧目录中的其他结果。
- 对于那次历史 rerun，必须使用 autogen YAML，因为当时拓扑修复逻辑还没有集成进 pipeline。
- 对于当前代码，标准的 `lift-chair-local.yaml` 在需要时已经可以自动完成“重建物体拓扑”和“原始接触标注拓扑”不一致时的转换与颜色迁移。

## Required Stability Patch

`human_recon` originally failed in SAM-3D-Body due to:

`human_recon` 原先在 SAM-3D-Body 这里会报：

- `RuntimeError: "addmm_sparse_cuda" not implemented for 'BFloat16'`

To make the run stable on this machine, the following fp32-forcing patch was kept in:

为了让这台机器稳定跑通，保留了下面这个 fp32 修复：

- File: `mocap_hoi4d/human_recon/backends/sam3d_mhr/utils_sam_3d_body.py`
- `model = model.float()`
- `model.backbone_dtype = torch.float32`
- `model_cfg.TRAIN.USE_FP16 = False`

## Key Outputs For This Rerun

Main rerun directory:

本次 rerun 的主要结果目录：

- `outputs/lift-chair-local-contact-autogen-rerun-v2`

Useful files:

关键结果文件：

- `outputs/lift-chair-local-contact-autogen-rerun-v2/preprocessed/masks/merged_horizontal.mp4`
- `outputs/lift-chair-local-contact-autogen-rerun-v2/human_recon/sam3d_body/preview.mp4`
- `outputs/lift-chair-local-contact-autogen-rerun-v2/human_recon/sam3d_body/to_smpl_preview/to_smpl_preview.mp4`
- `outputs/lift-chair-local-contact-autogen-rerun-v2/coarse_align/foundationpose_pose/posed_vis.mp4`
- `outputs/lift-chair-local-contact-autogen-rerun-v2/coarse_align/step1_overlay.mp4`
- `outputs/lift-chair-local-contact-autogen-rerun-v2/coarse_align/smpl_overlay.mp4`
- `outputs/lift-chair-local-contact-autogen-rerun-v2/contact_opt/contact_opt_preview.mp4`
- `outputs/lift-chair-local-contact-autogen-rerun-v2/contact_opt/report_frame0.mp4`
- `outputs/lift-chair-local-contact-autogen-rerun-v2/contact_opt/smpl_params_optimized.npz`

If you only want to quickly inspect the rerun quality, check these first:

如果你只是想快速看效果，优先检查这几个：

- `outputs/lift-chair-local-contact-autogen-rerun-v2/preprocessed/masks/merged_horizontal.mp4`
- `outputs/lift-chair-local-contact-autogen-rerun-v2/coarse_align/foundationpose_pose/posed_vis.mp4`
- `outputs/lift-chair-local-contact-autogen-rerun-v2/contact_opt/contact_opt_preview.mp4`
