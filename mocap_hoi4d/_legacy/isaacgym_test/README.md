# isaacgym_test

在 IsaacGym 中可视化 / 仿真 SMPLX 人体与物体交互的工具集。

## 文件说明

| 文件 | 用途 |
|---|---|
| `smplx_to_xml.py` | **SMPLX → MuJoCo MJCF XML 转换**。独立实现，不依赖 SMPLSim。从 SMPLX betas 生成带有正确关节偏移、碰撞几何和 actuator 的 humanoid XML。 |
| `view_human_object.py` | **人体 + 物体联合可视化**。加载 SMPLX 参数和物体位姿，在 IsaacGym 中回放并录制视频。 |
| `view_object.py` | **仅物体可视化**。加载物体 mesh 和位姿序列，在 IsaacGym 中回放。 |
| `_test_gen_humanoid.py` | 早期测试脚本（依赖 SMPLSim），仅供参考。 |

## 关键设计

### 坐标系约定

- **SMPLX 参数**：OpenGL Y-up 约定
- **物体位姿**：相机约定（X-right, Y-down, Z-forward），加载时转换为 OpenGL
- **IsaacGym 仿真**：配置为 Y-up（`UP_AXIS_Z` 未使用），与 SMPLX 一致，无需额外转换

### smplx_to_xml — 独立 XML 生成

核心函数 `smplx_to_humanoid_xml(smpl_model_path, betas, output_path)` 的流程：

1. **SMPLX 前向运动学** — 零姿态下通过 `smplx` 库计算关节位置和蒙皮权重
2. **ConvexHull 几何** — 按蒙皮权重将顶点分配到各关节，计算凸包体积，用于确定碰撞体尺寸
3. **关节限位** — 可选的物理约束（`rel_joint_lm` 参数）
4. **XML 构建** — 以 lxml 生成 MJCF 格式骨骼树，包含 hinge joints、capsule/box/sphere 碰撞体、motor actuators

生成的 XML 与 SMPLSim 的 `SMPL_Robot` 输出 byte-level 一致（已验证），但**无需安装 SMPLSim 及其重量级依赖**（gymnasium、mujoco、imageio 等）。

### Pelvis 偏移量

SMPLX 的 `transl` 定位模型原点，而 Pelvis 关节有一个 shape-dependent 偏移。IsaacGym 的 root state 直接定位 Pelvis body，因此正确的根位置为：

```
root_pos = transl + pelvis_offset
```

`pelvis_offset` 从生成的 XML 中的 `<body name="Pelvis" pos="...">` 解析获得。

## 使用示例

```bash
# 生成 humanoid XML（独立使用）
conda run --prefix ~/work/envs/isaacgym python -m \
    mocap_hoi4d.isaacgym_test.smplx_to_xml \
    --smpl-model-path ~/work/assets/smpl-models \
    --betas-file outputs/lift-chair/contact_opt-with_hamer-2/smpl_params_optimized.npz \
    --output humanoid.xml

# 人体 + 物体联合可视化
conda run --prefix ~/work/envs/isaacgym python -m \
    mocap_hoi4d.isaacgym_test.view_human_object \
    --smpl-model-path  ~/work/assets/smpl-models \
    --smpl-params-file outputs/lift-chair/contact_opt-with_hamer-2/smpl_params_optimized.npz \
    --object-mesh      outputs/lift-chair/sam3d_objects/object.ply \
    --object-poses     outputs/lift-chair/contact_opt-with_hamer-2/object_poses \
    --cam-intrinsics   outputs/lift-chair/foundationpose_pose/scene_from_video/cam_K.txt \
    --output-dir       outputs/lift-chair/isaacgym_test_human
```

## 依赖

- IsaacGym（需通过 `isaacgym` conda 环境）
- PyTorch, NumPy, SciPy
- `smplx` — SMPLX 模型库
- `lxml` — XML 生成（`smplx_to_xml.py`）
- `trimesh` — mesh 加载（`view_human_object.py`）
