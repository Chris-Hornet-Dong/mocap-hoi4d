# mocap-hoi4d

**Modular Human-Object Interaction Motion Capture Pipeline** — 从单目视频输入，经过六个阶段（预处理 → 人体重建 + 物体重建 → 粗对齐 → 接触优化 → 物理仿真），输出物理合理的 HOI 运动序列。

> 版本: v0.2.0 · 配置: OmegaConf YAML · 坐标系: OPENCV / OPENGL

---

## 目录

- [整体架构](#整体架构)
- [流水线阶段](#流水线阶段)
- [项目结构](#项目结构)
- [核心抽象层 (`core/`)](#核心抽象层-core)
- [后端注册机制](#后端注册机制)
- [Stage API 统一模式](#stage-api-统一模式)
- [配置系统](#配置系统)
- [数据流](#数据流)
- [环境配置](#环境配置)
- [CLI 用法](#cli-用法)
- [Shell 脚本运行方式](#shell-脚本运行方式)
- [各阶段详解](#各阶段详解)
  - [Stage 1: Preprocessing](#stage-1-preprocessing)
  - [Stage 2a: Human Reconstruction](#stage-2a-human-reconstruction)
  - [Stage 2b: Object Reconstruction](#stage-2b-object-reconstruction)
  - [Stage 3: Coarse Alignment](#stage-3-coarse-alignment)
  - [Stage 4: Contact Optimization](#stage-4-contact-optimization)
  - [Stage 5: Physical Simulation](#stage-5-physical-simulation)
- [输出目录结构](#输出目录结构)
- [坐标系约定](#坐标系约定)

---

## 整体架构

```
┌─────────────────────────────────────────────────────────────────────────┐
│                           pipeline.py                                   │
│   load_config() → run_pipeline(cfg) → PipelineResult                   │
│                                                                         │
│   Stage 1        Stage 2a / 2b         Stage 3      Stage 4    Stage 5 │
│ ┌──────────┐  ┌────────────────────┐ ┌───────────┐ ┌────────┐ ┌──────┐ │
│ │preprocess│→ │human  │  object    │→│  coarse   │→│contact │→│phys. │ │
│ │  -ing    │  │_recon │  _recon    │ │  _align   │ │  _opt  │ │ _sim │ │
│ └────┬─────┘  └───┬───┴────┬──────┘ └─────┬─────┘ └───┬────┘ └──┬───┘ │
│      │            │        │              │            │         │      │
│      ▼            ▼        ▼              ▼            ▼         ▼      │
│   api.py       api.py   api.py         api.py       api.py   api.py   │
│   (Config      (Config  (Config        (Config      (Config  (Config   │
│    Output       Output   Output         Output       Output   Output   │
│    Protocol     Protocol Protocol       Protocol     Protocol Protocol) │
│    run())       run())   run())         run())       run())   run())   │
│      │            │        │              │            │         │      │
│      ▼            ▼        ▼              ▼            ▼         ▼      │
│   backends/    backends/ backends/     backends/   backends/  backends/ │
│   sam3_moge/   sam3d_   sam3d/        depth_     default/   isaacgym/  │
│                 mhr/    hy3d/          align/                          │
│                gvhmr/                                                   │
└─────────────────────────────────────────────────────────────────────────┘
                              │
                    ┌─────────┴──────────┐
                    │    core/           │
                    │  types.py          │
                    │  registry.py       │
                    │  io.py             │
                    │  coord.py          │
                    │  rotation.py       │
                    │  smpl_utils.py     │
                    │  mesh_utils.py     │
                    │  viz.py            │
                    └────────────────────┘
```

---

## 流水线阶段

```
         ┌──────────────┐
         │  Input Video  │
         └──────┬───────┘
                ▼
    ┌───────────────────────┐
    │  Stage 1: Preprocessing │  (SAM3 分割 + MoGe 深度)
    │  → frames, masks, depths │
    └───────────┬───────────┘
           ┌────┴────┐
           ▼         ▼
 ┌──────────────┐ ┌──────────────┐
 │ Stage 2a:    │ │ Stage 2b:    │   (可并行)
 │ Human Recon  │ │ Object Recon │
 │ → SMPL params│ │ → canonical  │
 │   + hand kps │ │   mesh       │
 └──────┬───────┘ └──────┬───────┘
        └────────┬───────┘
                 ▼
    ┌───────────────────────────┐
    │ Stage 3: Coarse Alignment  │
    │ → aligned SMPL params      │   (SMPL depth alignment)
    │ → 6-DoF object poses       │   (FoundationPose tracking)
    └───────────┬───────────────┘
                ▼
    ┌───────────────────────────┐
    │ Stage 4: Contact Opt       │
    │ → optimized SMPL + obj     │   (接触吸引 + 抗穿透 + 手部细化)
    │   poses                    │
    └───────────┬───────────────┘
                ▼
    ┌───────────────────────────┐
    │ Stage 5: Physical Sim      │
    │ → physically plausible     │   (IsaacGym PPO tracking)
    │   motion                   │
    └───────────────────────────┘
```

---

## 项目结构

```
mocap-hoi4d/
├── mocap_hoi4d/                      # 主 Python 包
│   ├── __init__.py                   # __version__ = "2.0.0"
│   ├── __main__.py                   # `python -m mocap_hoi4d` 入口
│   ├── cli.py                        # CLI: run / show-config / list-backends
│   ├── pipeline.py                   # 流水线编排 + 配置加载
│   ├── default.yaml                  # 全局默认配置
│   │
│   ├── core/                         # 核心抽象层（所有 stage 共用）
│   │   ├── types.py                  #   数据类型定义 (SmplParams, ObjectPoseSequence, ...)
│   │   ├── registry.py               #   后端注册/查找 (@register, get_impl)
│   │   ├── io.py                     #   序列化/反序列化 (save/load_smpl_params, ...)
│   │   ├── coord.py                  #   坐标系转换 (OPENCV ↔ OPENGL)
│   │   ├── rotation.py               #   旋转表示转换 (axis-angle / matrix / quaternion)
│   │   ├── smpl_utils.py             #   SMPL/SMPL-X 前向传播辅助
│   │   ├── mesh_utils.py             #   Mesh 居中/缩放工具
│   │   ├── stage_state.py            #   阶段输出复用/overwrite 辅助
│   │   └── viz.py                    #   pyrender 渲染可视化
│   │
│   ├── preprocessing/                # Stage 1: 预处理
│   │   ├── api.py                    #   PreprocessingConfig / Output / Protocol
│   │   └── backends/
│   │       └── sam3_moge/            #   SAM3 分割 + MoGe 深度估计
│   │           ├── backend.py        #     主后端类 Sam3MogeBackend
│   │           ├── sam3_masks.py     #     SAM3 分割逻辑
│   │           ├── moge_depths.py    #     MoGe 深度估计
│   │           └── smooth_depths.py  #     时序深度平滑
│   │
│   ├── human_recon/                  # Stage 2a: 人体重建
│   │   ├── api.py                    #   HumanReconConfig / Output / Protocol
│   │   └── backends/
│   │       ├── sam3d_mhr/            #   SAM3D-Body → MHR → SMPL(-X) 转换
│   │       │   ├── backend.py        #     Sam3dMhrBackend
│   │       │   ├── sam3d_body.py     #     SAM3D 人体网格重建
│   │       │   ├── hamer_keypoints.py #    HaMeR 手部关键点估计
│   │       │   ├── utils_sam_3d_body.py
│   │       │   └── mhr_smpl/         #     MHR → SMPL 拓扑转换权重
│   │       └── gvhmr/                #   GVHMR 全局人体运动恢复
│   │           ├── backend.py        #     GvhmrBackend
│   │           └── run_gvhmr.py
│   │
│   ├── object_recon/                 # Stage 2b: 物体重建
│   │   ├── api.py                    #   ObjectReconConfig / Output / Protocol
│   │   └── backends/
│   │       ├── sam3d/                #   SAM3D-Objects 三维重建
│   │       │   ├── backend.py
│   │       │   └── inference_sam_3d_objects.py
│   │       └── hy3d/                 #   Hy3D 重建 (placeholder)
│   │           └── backend.py
│   │
│   ├── coarse_align/                 # Stage 3: 粗对齐
│   │   ├── api.py                    #   CoarseAlignConfig / Output / Protocol
│   │   └── backends/
│   │       └── depth_align/          #   深度对齐 + FoundationPose
│   │           ├── backend.py        #     DepthAlignBackend
│   │           ├── align_smpl.py     #     SMPL translation → depth 优化
│   │           └── foundationpose/   #     FoundationPose 6-DoF 跟踪
│   │               ├── run_video_pose.sh
│   │               ├── prepare_video_pose_scene.py
│   │               ├── smooth_pose_sequence.py
│   │               ├── auto_tune_mesh_scale.py
│   │               ├── export_posed_meshes.py
│   │               └── render_pose_track_vis.py
│   │
│   ├── contact_opt/                  # Stage 4: 接触优化
│   │   ├── api.py                    #   ContactOptConfig / Output / Protocol
│   │   └── backends/
│   │       └── default/
│   │           ├── backend.py        #     DefaultContactOptBackend
│   │           └── contact_opt_impl/ #     优化器实现
│   │               ├── optimizer.py  #       ContactOptimizer 核心优化器
│   │               ├── config.py     #       详细配置 dataclass
│   │               ├── geometry.py   #       几何计算 (接触/穿透)
│   │               ├── contact_utils.py #    接触标注加载
│   │               ├── io_utils.py   #       数据加载辅助
│   │               ├── debug_render.py #     调试可视化
│   │               └── run_contact_opt.py #  独立运行入口
│   │
│   ├── physical_sim/                 # Stage 5: 物理仿真
│   │   ├── api.py                    #   PhysicalSimConfig / Output / Protocol
│   │   └── backends/
│   │       └── isaacgym/
│   │           ├── backend.py        #     IsaacGymBackend
│   │           └── physical_tracking/ #    PPO 训练/推理
│   │               ├── main.py       #      训练/测试入口
│   │               ├── env.py        #      IsaacGym 环境
│   │               ├── models.py     #      PPO 策略网络
│   │               ├── ref_motion.py #      参考运动加载
│   │               ├── convert_data.py #    数据格式转换
│   │               ├── config.py     #      训练配置
│   │               └── utils.py
│   │
│   └── _legacy/                      # 旧版脚本（保留作为参考）
│
├── scripts/                          # 运行脚本
│   ├── lift-chair/
│   │   ├── lift-chair.yaml            #   场景配置文件
│   │   └── run.sh                    #   分阶段执行脚本（带跳过检测）
│   └── list-backends.sh
│
├── external/                         # 外部依赖
│   ├── hamer/                        #   HaMeR 手部估计 (git submodule)
│   └── FoundationPose/               #   FoundationPose 物体位姿跟踪
├── assets/                           # 输入数据 (视频、接触标注 mesh 等)
└── outputs/                          # 输出目录 (每个场景一个子目录)
```

---

## 核心抽象层 (`core/`)

### `core/types.py` — 数据类型

所有 3D 数据结构都携带 `coord_sys` 字段，标明所在坐标系：

| 类型 | 说明 | 关键字段 |
|------|------|---------|
| `CoordSys` | 坐标系枚举 | `OPENCV` / `OPENGL` |
| `CameraIntrinsics` | 针孔相机内参 | `fx, fy, cx, cy, width, height` |
| `SmplParams` | SMPL/SMPL-X 时序参数 | `transl(T,3)`, `global_orient(T,3)`, `body_pose(T,J*3)`, `betas(B,)`, `left/right_hand_pose(T,45)` |
| `ObjectPoseSequence` | 物体 6-DoF 时序位姿 | `poses_4x4(T,4,4)`, `canonical_mesh_path` |
| `ContactAnnotation` | 接触区域标注 | `human_contact_mesh_path`, `object_contact_mesh_path` |
| `FrameSequence` | RGB 帧序列 | `frames_dir`, `num_frames`, `fps`, `width`, `height` |
| `DepthMaps` | 单目深度图序列 | `depth_dir`, `camera` |
| `MaskSet` | 分割 mask 序列 | `masks_dir`, `entity_name`, `num_frames`, `obj_id` |

### `core/registry.py` — 后端注册

```python
@register("stage_name", "backend_name")
class MyBackend:
    def run(self, config: StageConfig) -> StageOutput: ...

# 查找
cls = get_impl("stage_name", "backend_name")
instance = cls()
result = instance.run(config)
```

### `core/io.py` — 序列化

- `save/load_smpl_params` → `.npz` 文件
- `save/load_object_poses` → 目录 (`000000.txt` + `metadata.json`)
- `discover_frame_sequence` → 从目录构建 `FrameSequence`
- `save/load_camera_intrinsics` → JSON

### `core/coord.py` — 坐标系转换

- `opencv_to_opengl` / `opengl_to_opencv` — (N,3) 点转换
- `convert_pose_opencv_opengl` — (4,4) 或 (T,4,4) SE(3) 位姿
- `convert_axis_angle_opencv_opengl` — 轴角表示
- `ensure_coord_sys(data, current, target, kind)` — 通用高层接口

### `core/rotation.py` — 旋转表示

- `axis_angle_to_matrix` / `matrix_to_axis_angle`
- `quaternion_to_matrix` / `matrix_to_quaternion`
- `axis_angle_to_quaternion` / `quaternion_to_axis_angle`

### `core/smpl_utils.py` — SMPL 辅助

- `load_smpl_model(model_path, model_type, gender, ...)` — 加载 smplx 模型
- `forward_smpl(model, params)` → `{"vertices": (T,V,3), "joints": (T,J,3)}`
- `smpl_params_to_meshes(model, params)` → `list[trimesh.Trimesh]`

### `core/mesh_utils.py` — Mesh 工具

- `center_mesh(input, output)` — 居中 mesh 并保存偏移
- `scale_mesh(input, output, scale)` — 缩放 mesh

### `core/viz.py` — 渲染可视化

- `render_mesh_overlay(mesh, background, camera)` — 单 mesh 叠加
- `render_human_object_overlay(human, object, background, camera)` — 人+物叠加
- `save_video_from_frames(paths, output)` — 图片序列 → MP4

---

## 后端注册机制

每个 stage 可以有多个 **backend** 实现。后端通过装饰器自注册：

```python
# 在 backends/xxx/backend.py 中
from mocap_hoi4d.core.registry import register

@register("human_recon", "sam3d_mhr")
class Sam3dMhrBackend:
    def run(self, config: HumanReconConfig) -> HumanReconOutput:
        ...
```

所有后端在 `pipeline.py` 的 `_import_all_backends()` 中被统一导入，触发 `@register` 装饰器：

```python
def _import_all_backends() -> None:
    import mocap_hoi4d.preprocessing.backends.sam3_moge
    import mocap_hoi4d.human_recon.backends.sam3d_mhr
    import mocap_hoi4d.human_recon.backends.gvhmr
    import mocap_hoi4d.object_recon.backends.sam3d
    import mocap_hoi4d.object_recon.backends.hy3d
    import mocap_hoi4d.coarse_align.backends.depth_align
    import mocap_hoi4d.contact_opt.backends.default
    import mocap_hoi4d.physical_sim.backends.isaacgym
```

**当前已注册后端一览：**

| Stage | Backend | 默认 | 说明 |
|-------|---------|------|------|
| `preprocessing` | `sam3_moge` | ✅ | SAM3 分割 + MoGe 深度 |
| `human_recon` | `sam3d_mhr` | ✅ | SAM3D-Body + MHR→SMPL |
| `human_recon` | `gvhmr` | | GVHMR 全局运动恢复 |
| `object_recon` | `sam3d` | ✅ | SAM3D-Objects 3D 重建 |
| `object_recon` | `hy3d` | | Hy3D 重建 (placeholder) |
| `coarse_align` | `depth_align` | ✅ | Depth alignment + FoundationPose |
| `contact_opt` | `default` | ✅ | 接触优化 (吸引+穿透+手部) |
| `physical_sim` | `isaacgym` | ✅ | IsaacGym PPO 物理仿真 |

---

## Stage API 统一模式

每个 stage 的 `api.py` 遵循统一的四件套设计：

```
api.py
├── BackendParams dataclass(es)   # 各后端的专属参数
├── StageConfig dataclass          # 阶段配置 (inputs + backend selection + params)
├── StageOutput dataclass          # 阶段输出
├── StageBackend Protocol          # 后端协议 (run(config) -> output)
└── run(config, backend?) -> output  # 入口函数
```

**模式详解：**

```python
# 1. 后端专属参数
@dataclass
class SomeBackendParams:
    param_a: int = 100
    param_b: float = 0.5

# 2. 阶段配置
@dataclass
class StageConfig:
    # 输入 (由 pipeline 填充)
    input_path: str = ""
    output_dir: str = ""
    device: str = "cuda"
    # 后端选择
    backend: str = "some_backend"
    # 后端参数 (每个后端一个字段)
    some_backend: SomeBackendParams = field(default_factory=SomeBackendParams)

# 3. 阶段输出
@dataclass
class StageOutput:
    result_path: str
    result_data: SomeType

# 4. 后端协议
@runtime_checkable
class StageBackend(Protocol):
    def run(self, config: StageConfig) -> StageOutput: ...

# 5. 入口函数
def run(config: StageConfig, backend: str | None = None) -> StageOutput:
    backend = backend or config.backend
    impl = get_impl("stage_name", backend)
    return impl().run(config)
```

---

## 配置系统

基于 **OmegaConf**，采用三层合并策略：

```
default.yaml  ←  user.yaml  ←  CLI overrides
   (内置)         (场景)         (命令行)
```

### `default.yaml` 结构

```yaml
# 全局参数
video_path: ""
output_root: ""
smpl_model_path: "~/work/assets/smpl-models"
smpl_model_type: smplx
gender: neutral
fps: 30.0
device: cuda
stages: null                    # null = 全部, 或 [preprocessing, human_recon, ...]
overwrite: false                # true = 强制重新运行，忽略已有结果

# 每个 stage 一个 section
preprocessing:
  backend: sam3_moge            # 选择后端
  sam3_moge:                    # 后端专属参数
    sam3_checkpoint: ""
    ...

human_recon:
  backend: sam3d_mhr
  sam3d_mhr: { ... }
  gvhmr: { ... }

object_recon:
  backend: sam3d
  sam3d: { ... }
  hy3d: {}

coarse_align:
  backend: depth_align
  depth_align:
    align_iters: 200
    align_lr: 0.005
    optimize_all_params: false
    ...

contact_opt:
  backend: default
  default:
    num_iters: 300
    w_contact: 50.0
    ...

physical_sim:
  backend: isaacgym
  isaacgym:
    mode: all
    num_envs: 512
    ...
```

### 配置覆盖示例

```bash
# YAML 覆盖
python -m mocap_hoi4d run configs/my_scene.yaml

# dotlist 覆盖
python -m mocap_hoi4d run my.yaml coarse_align.depth_align.align_iters=300

# 只运行指定阶段
python -m mocap_hoi4d run my.yaml stages=[preprocessing,human_recon]
```

---

## 数据流

`pipeline.py` 中 `run_pipeline(cfg)` 按阶段顺序执行，并将前序阶段的 **Output** 对象传递给后续阶段：

```
PreprocessingOutput
  ├─ frames: FrameSequence        ──→ human_recon, object_recon, coarse_align, contact_opt
  ├─ human_masks: MaskSet          ──→ human_recon, coarse_align, contact_opt
  ├─ object_masks: MaskSet         ──→ object_recon, coarse_align, contact_opt
  ├─ depth_maps: DepthMaps         ──→ human_recon, coarse_align, contact_opt
  └─ camera: CameraIntrinsics

HumanReconOutput
  ├─ smpl_params_file: str         ──→ coarse_align
  └─ hand_keypoints_file: str      ──→ contact_opt

ObjectReconOutput
  └─ canonical_mesh_path: str      ──→ coarse_align, contact_opt, physical_sim

CoarseAlignOutput
  ├─ smpl_params_file: str         ──→ contact_opt
  ├─ object_pose_dir: str          ──→ contact_opt
  └─ canonical_mesh_path: str      ──→ contact_opt, physical_sim

ContactOptOutput
  ├─ smpl_params_file: str         ──→ physical_sim
  └─ object_pose_dir: str          ──→ physical_sim

PhysicalSimOutput
  ├─ smpl_params_file: str         (最终输出)
  ├─ object_pose_dir: str          (最终输出)
  └─ video_path: str               (可视化)
```

**磁盘推断机制**：当单独运行某个 stage（`stages=[coarse_align]`）时，pipeline 无法从内存获取前序输出，会通过 `_infer_*()` 辅助函数在 `output_root` 下搜索已知路径。每个 `_infer_*()` 函数**优先查找标准路径**（由 `api.py` 中的常量定义），然后 fallback 到旧的 backend 特定路径：

```python
_infer_smpl_params_file(output_root)     # → human_recon/smpl_params.npz  (标准)
_infer_canonical_mesh(output_root)       # → object_recon/canonical_mesh.ply  (标准)
_infer_aligned_smpl_file(output_root)    # → coarse_align/smpl_params_aligned.npz
_infer_object_pose_dir(output_root)      # → coarse_align/object_poses/  (标准)
_infer_hamer_hand_file(output_root)      # → human_recon/hamer_hand.npz  (标准)
_infer_optimized_smpl_file(output_root)  # → contact_opt/smpl_params_optimized.npz
_infer_optimized_pose_dir(output_root)   # → contact_opt/object_poses/
```

---

## 环境配置

### 1. 克隆本仓库（含子模块）

```bash
git clone --recurse-submodules https://github.com/chaiyujin/mocap-hoi4d.git
cd mocap-hoi4d

# 如果已经克隆过但缺少子模块
git submodule update --init --recursive
```

### 2. 其他外部依赖

| 依赖 | 路径 | 说明 |
|------|------|------|
| **HaMeR** | `external/hamer/` | 手部姿态估计（git submodule） |
| **FoundationPose** | `external/FoundationPose/` | 物体 6-DoF 位姿跟踪（git submodule） |
| **SMPL-X 模型** | 由 `smpl_model_path` 配置 | SMPL/SMPL-X 身体模型，从 [SMPL-X 官网](https://smpl-x.is.tue.mpg.de/) 下载 |

---

## CLI 用法

```bash
# 运行完整流水线
python -m mocap_hoi4d run video_path=assets/video.mp4 output_root=outputs/run1

# 带 YAML 配置
python -m mocap_hoi4d run scripts/lift-chair/lift-chair.yaml

# YAML + CLI 覆盖
python -m mocap_hoi4d run my.yaml coarse_align.depth_align.align_iters=200

# 只运行指定阶段
python -m mocap_hoi4d run my.yaml stages=[preprocessing,human_recon]

# 查看解析后的完整配置
python -m mocap_hoi4d show-config my.yaml device=cpu

# 列出所有已注册后端
python -m mocap_hoi4d list-backends
```

---

## Shell 脚本运行方式

`scripts/lift-chair/run.sh` 提供了分阶段执行的 shell 封装：

```bash
# 默认运行（自动跳过已完成阶段）
bash scripts/lift-chair/run.sh

# 强制重新运行所有阶段
bash scripts/lift-chair/run.sh --overwrite

# 传递额外参数
bash scripts/lift-chair/run.sh coarse_align.depth_align.align_iters=200
```

跳过/覆盖逻辑由各 stage backend 内部实现：每个 backend 在 `run()` 入口检查关键输出文件是否已存在，若已存在且 `overwrite=false`（默认），则跳过计算直接返回已有结果。设置 `overwrite=true` 可强制重新运行：

```bash
# CLI 覆盖
python -m mocap_hoi4d run my.yaml overwrite=true

# 或在 YAML 中设置
overwrite: true
```

---

## 各阶段详解

### Stage 1: Preprocessing

**模块**: `mocap_hoi4d/preprocessing/`

**职责**:
1. 从输入视频提取 RGB 帧 → `{output_root}/frames/`
2. SAM3 实例分割 → `{output_root}/masks/human/` + `{output_root}/masks/object/`
3. MoGe 单目深度估计 → `{output_root}/depths/`
4. (可选) 时序深度图平滑

**后端**: `sam3_moge` (default)

**Config (`PreprocessingConfig`)**:
| 字段 | 类型 | 说明 |
|------|------|------|
| `video_path` | str | 输入视频路径 |
| `output_dir` | str | 输出根目录 |
| `fps` | float | 提帧帧率 |
| `device` | str | 计算设备 |
| `backend` | str | 后端名称 |
| `sam3_moge` | Sam3MogeParams | SAM3+MoGe 参数 |

**Sam3MogeParams**:
| 字段 | 默认值 | 说明 |
|------|--------|------|
| `sam3_checkpoint` | `""` | SAM3 模型权重 |
| `moge_checkpoint` | `""` | MoGe 模型权重 |
| `human_prompt` | `"person"` | 人体分割提示词 |
| `object_prompt` | `"object"` | 物体分割提示词 |
| `human_obj_id` | `0` | SAM3 分割结果中人体使用的 obj_id |
| `object_obj_id` | `0` | SAM3 分割结果中物体使用的 obj_id |
| `preextracted_frames_dir` | `null` | 预提取帧目录 (跳过视频解码) |

**Output (`PreprocessingOutput`)**:
| 字段 | 类型 |
|------|------|
| `frames` | `FrameSequence` |
| `human_masks` | `MaskSet` |
| `object_masks` | `MaskSet` |
| `depth_maps` | `DepthMaps` |
| `camera` | `CameraIntrinsics` |

---

### Stage 2a: Human Reconstruction

**模块**: `mocap_hoi4d/human_recon/`

**职责**:
1. SAM3D-Body 逐帧人体网格重建
2. MHR → SMPL(-X) 拓扑转换（转为标准 SMPL 参数）
3. HaMeR 手部关键点估计

**后端**: `sam3d_mhr` (default), `gvhmr`

**Config (`HumanReconConfig`)**:
| 字段 | 类型 | 说明 |
|------|------|------|
| `frames_dir` | str | RGB 帧目录 |
| `human_masks_dir` | str | 人体 mask 目录 |
| `depth_dir` | str | 深度图目录 |
| `output_dir` | str | 输出目录 |
| `video_path` | str | 原始视频路径 |
| `smpl_model_path` | str | SMPL 模型路径 |
| `smpl_model_type` | str | smpl / smplx |
| `gender` | str | 性别 |
| `backend` | str | 后端 |
| `sam3d_mhr` | Sam3dMhrParams | SAM3D+MHR 参数 |
| `gvhmr` | GvhmrParams | GVHMR 参数 |

**Sam3dMhrParams**:
| 字段 | 默认值 | 说明 |
|------|--------|------|
| `model_path` | `"~/work/hf-assets/sam-3d-body-dinov3"` | SAM3D-Body 模型 |
| `sam_3d_body_dir` | `"~/work/sam/sam-3d-body"` | SAM3D-Body 仓库 |
| `hamer_dir` | `""` | HaMeR 仓库路径 |
| `num_betas` | `10` | SMPL shape 维度 |
| `batch_size` | `256` | MHR 批大小 |
| `save_preview` | `true` | 保存预览图 |

**Output (`HumanReconOutput`)**:
| 字段 | 类型 | 说明 |
|------|------|------|
| `smpl_params` | `SmplParams` | SMPL 参数 |
| `smpl_params_file` | str | `.npz` 文件路径 |
| `meshes_dir` | str? | 逐帧 mesh 目录 |
| `hand_keypoints_file` | str? | HaMeR 关键点 JSON |

---

### Stage 2b: Object Reconstruction

**模块**: `mocap_hoi4d/object_recon/`

**职责**: 重建物体的 **canonical mesh**（标准姿态下的三维网格）。此阶段只产生网格，6-DoF 位姿跟踪在 coarse_align 阶段完成。

**后端**: `sam3d` (default), `hy3d` (placeholder)

**Config (`ObjectReconConfig`)**:
| 字段 | 类型 | 说明 |
|------|------|------|
| `frames_dir` | str | RGB 帧目录 |
| `object_masks_dir` | str | 物体 mask 目录 |
| `depth_dir` | str | 深度图目录 |
| `output_dir` | str | 输出目录 |
| `canonical_mesh_path` | str? | 外部提供的 mesh (跳过重建) |
| `mesh_scale` | float? | 外部 mesh 缩放 |
| `backend` | str | 后端 |
| `sam3d` | Sam3dObjParams | SAM3D 参数 |
| `hy3d` | Hy3dParams | Hy3D 参数 |

**Output (`ObjectReconOutput`)**:
| 字段 | 类型 |
|------|------|
| `canonical_mesh_path` | str |

---

### Stage 3: Coarse Alignment

**模块**: `mocap_hoi4d/coarse_align/`

**职责**:
1. **SMPL 深度对齐** — 优化 SMPL `transl` 使其与单目深度图对齐
2. **时序平滑** — 平滑 `global_orient` 和 `body_pose`
3. **FoundationPose 物体跟踪** — 逐帧 6-DoF 位姿估计
4. *(可选)* 全参数联合优化

**后端**: `depth_align` (default)

**DepthAlignParams** (关键参数):

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `align_iters` | `200` | 优化迭代次数 |
| `align_lr` | `0.005` | 学习率 |
| `smooth_transl_init` | `true` | 时序初始化 (用上一帧 translation 初始化下一帧) |
| `optimize_all_params` | `false` | 是否优化全部参数 (⚠️ 需调参, 默认关闭) |
| `pose_lr_factor` | `0.1` | pose 参数学习率缩放 |
| `pose_reg_weight` | `0.01` | pose 正则化权重 |
| `reproj_weight` | `0.0` | 重投影 loss 权重 (默认关闭) |
| `joint2d_weight` | `0.0` | 2D 关节 loss 权重 (默认关闭) |
| `smooth_transl_weight` | `0.0` | 时序平滑 loss 权重 (translation) |
| `smooth_global_orient` | `true` | 后处理: 平滑 global_orient |
| `global_orient_smooth_alpha` | `0.8` | EMA 平滑系数 |
| `smooth_pose` | `true` | 后处理: 平滑 body_pose |
| `pose_smooth_alpha` | `0.8` | EMA 平滑系数 |
| `preview_renderer` | `"sam3d"` | 预览渲染器 |
| `object_id` | `0` | FoundationPose 物体 ID |
| `est_refine_iter` | `10` | FP 初始估计精化迭代 |
| `track_refine_iter` | `10` | FP 跟踪精化迭代 |
| `smooth_object_poses` | `true` | 平滑物体位姿 |
| `auto_scale_search` | `false` | 自动搜索 mesh 缩放 |

**Output (`CoarseAlignOutput`)**:
| 字段 | 类型 | 说明 |
|------|------|------|
| `smpl_params` | `SmplParams` | 对齐后的 SMPL 参数 |
| `smpl_params_file` | str | `.npz` 路径 |
| `object_poses` | `ObjectPoseSequence?` | 物体位姿序列 |
| `object_pose_dir` | str? | 位姿文件目录 |
| `canonical_mesh_path` | str? | canonical mesh 路径 |

---

### Stage 4: Contact Optimization

**模块**: `mocap_hoi4d/contact_opt/`

**职责**:
1. 人体-物体 **接触吸引** (attract contact regions)
2. **抗穿透** 约束 (anti-penetration)
3. **手部姿态细化** (HaMeR prior)
4. **时序平滑** 强制
5. 深度一致性保持

**后端**: `default`

**DefaultContactOptParams**:
| 参数 | 默认值 | 说明 |
|------|--------|------|
| `num_iters` | `300` | 主优化迭代 |
| `hand_refine_iters` | `200` | 手部细化迭代 |
| `optimize_hand_pose` | `true` | 是否优化手部姿态 |
| `freeze_global_and_lower` | `false` | 冻结全局方向和下肢 |
| `max_obj_vertices` | `5000` | 物体网格最大顶点数 |
| `w_contact` | `50.0` | 接触 loss 权重 |
| `w_penetration` | `10.0` | 穿透 loss 权重 |
| `w_depth_human` | `1.0` | 人体深度 loss |
| `w_depth_object` | `1.0` | 物体深度 loss |
| `w_temporal_smpl` | `0.5` | SMPL 时序平滑 |
| `w_temporal_obj` | `0.5` | 物体时序平滑 |
| `render_preview` | `true` | 渲染预览帧 |

**Output (`ContactOptOutput`)**:
| 字段 | 类型 |
|------|------|
| `smpl_params` | `SmplParams` |
| `smpl_params_file` | str |
| `object_pose_dir` | str |

---

### Stage 5: Physical Simulation

**模块**: `mocap_hoi4d/physical_sim/`

**职责**: 通过 IsaacGym 物理仿真 + PPO 策略训练，将运动序列投影到物理可行空间。

**子模式 (mode)**:
1. `prepare` — 将 SMPL + 物体数据转为 IsaacGym 格式
2. `train` — PPO 训练追踪参考运动
3. `test` — 测试 rollout 并生成视频
4. `export` — 导出物理合理的 SMPL-X 参数
5. `all` — 顺序执行以上全部

**后端**: `isaacgym`

**IsaacGymParams** (关键参数):
| 参数 | 默认值 | 说明 |
|------|--------|------|
| `conda_env` | `"~/work/envs/isaacgym"` | IsaacGym conda 环境 |
| `mode` | `"all"` | 运行模式 |
| `num_envs` | `512` | 并行环境数 |
| `episode_length` | `150` | Episode 长度 |
| `dynamic_object` | `true` | 动态物体 |
| `contact_reward_weight` | `0.2` | 接触奖励权重 |
| `action_scale_factor` | `0.5` | 动作缩放 |
| `video_interval` | `500` | 视频记录间隔 |

**Output (`PhysicalSimOutput`)**:
| 字段 | 类型 | 说明 |
|------|------|------|
| `smpl_params` | `SmplParams` | 物理合理运动 |
| `smpl_params_file` | str | 导出的 `.npz` |
| `object_pose_dir` | str? | 导出的物体位姿目录 |
| `video_path` | str? | 测试视频 |
| `checkpoint_dir` | str? | 训练 checkpoint |

---

## 输出目录结构

每个 stage 的 backend 会将关键输出 **publish** 到标准路径（backend 无关），确保切换 backend 后下游 stage 输入路径一致。

```
outputs/{scene_name}/
├── preprocessed/                    # Stage 1: 预处理
│   ├── frames/                      #   提取的 RGB 帧
│   │   ├── frame_000000.png
│   │   └── ...
│   ├── masks/                       #   分割 masks
│   │   ├── human/
│   │   └── object/
│   └── depths/                      #   单目深度图 (.npz)
│
├── human_recon/                     # Stage 2a: 人体重建
│   ├── smpl_params.npz              #   ★ 标准输出: SMPL(-X) 参数
│   ├── hamer_hand.npz               #   ★ 标准输出: HaMeR 手部参数 (可选)
│   ├── sam3d_body/                   #   [sam3d_mhr backend 内部]
│   │   ├── to_smpl.npz              #     原始 MHR→SMPL 参数
│   │   └── to_smpl_meshes/          #     拟合 mesh
│   ├── gvhmr/                       #   [gvhmr backend 内部]
│   │   └── smpl_params_global.npz   #     GVHMR 原始输出
│   └── hamer_preview/               #   HaMeR 可视化
│
├── object_recon/                    # Stage 2b: 物体重建
│   ├── canonical_mesh.ply           #   ★ 标准输出: canonical mesh
│   ├── sam3d_objects/               #   [sam3d backend 内部]
│   │   └── object.ply
│   └── scaled_mesh.ply              #   缩放后的 mesh (if mesh_scale set)
│
├── coarse_align/                    # Stage 3: 粗对齐
│   ├── smpl_params_aligned.npz      #   ★ 标准输出: 对齐后 SMPL 参数
│   ├── object_poses/                #   ★ 标准输出: per-frame 4x4 .txt
│   │   ├── 000000.txt
│   │   └── ...
│   ├── foundationpose_pose/         #   [depth_align backend 内部]
│   │   └── debug/
│   │       ├── ob_in_cam_gl/        #     FoundationPose 原始位姿
│   │       └── ob_in_cam_gl_smoothed/ #   平滑位姿
│   └── preview/                     #   对齐预览
│
├── contact_opt/                     # Stage 4: 接触优化
│   ├── smpl_params_optimized.npz    #   ★ 标准输出: 优化后 SMPL
│   ├── object_poses/                #   ★ 标准输出: 优化后 per-frame 4x4
│   └── preview/                     #   优化预览
│
└── physical_sim/                    # Stage 5: 物理仿真
    ├── exported_smplx.npz           #   ★ 标准输出: 物理合理 SMPL-X
    ├── object_poses/                #   ★ 标准输出: 仿真导出 per-frame 4x4
    ├── export/                      #   [isaacgym backend 内部] 原始导出
    │   ├── smpl_params_optimized.npz
    │   └── object_poses/
    ├── ckpt/                        #   训练 checkpoint
    └── test_rollout.mp4             #   测试视频
```

> **★ 标准输出** = 由 `api.py` 中的常量定义，所有 backend 在完成后自动将结果 publish (copy) 到此路径。
> 下游 stage 和 `_infer_*()` 辅助函数优先查找标准路径。

### 标准路径常量速查表

| Stage | 常量名 | 文件名/目录名 | 标准路径 | 说明 |
|-------|--------|---------------|----------|------|
| `human_recon` | `SMPL_PARAMS_FILE` | `smpl_params.npz` | `human_recon/smpl_params.npz` | SMPL(-X) 身体参数 |
| `human_recon` | `HAMER_HAND_FILE` | `hamer_hand.npz` | `human_recon/hamer_hand.npz` | HaMeR 手部参数（可选） |
| `object_recon` | `CANONICAL_MESH_FILE` | `canonical_mesh.ply` | `object_recon/canonical_mesh.ply` | 物体 canonical mesh |
| `coarse_align` | `SMPL_ALIGNED_FILE` | `smpl_params_aligned.npz` | `coarse_align/smpl_params_aligned.npz` | 深度对齐后的 SMPL 参数 |
| `coarse_align` | `OBJECT_POSES_DIR` | `object_poses` | `coarse_align/object_poses/` | 每帧 4×4 变换矩阵 (.txt) |
| `contact_opt` | `SMPL_OPTIMIZED_FILE` | `smpl_params_optimized.npz` | `contact_opt/smpl_params_optimized.npz` | 接触优化后的 SMPL 参数 |
| `contact_opt` | `OBJECT_POSES_DIR` | `object_poses` | `contact_opt/object_poses/` | 优化后每帧 4×4 变换矩阵 |
| `physical_sim` | `EXPORTED_SMPL_FILE` | `exported_smplx.npz` | `physical_sim/exported_smplx.npz` | 物理仿真导出的 SMPL-X |
| `physical_sim` | `EXPORTED_OBJECT_POSES_DIR` | `object_poses` | `physical_sim/object_poses/` | 仿真导出每帧 4×4 变换矩阵 |

> **使用方式**: 常量定义在各 stage 的 `api.py` 中，例如 `from mocap_hoi4d.human_recon.api import SMPL_PARAMS_FILE`。
> 标准路径 = `{output_root}/{stage_dir}/{常量值}`，所有路径相对于 `output_root` 目录。

---

## 坐标系约定

| 坐标系 | 轴向 | 使用场景 |
|--------|------|---------|
| **OPENCV** | X-right, Y-down, Z-forward | 深度图 |
| **OPENGL** | X-right, Y-up, Z-backward | pyrender 渲染, IsaacGym 仿真 |

**设计约束**: 所有模块 **必须** 使用 `core/coord.py` 中的函数进行坐标系转换，禁止手动硬编码翻转。
