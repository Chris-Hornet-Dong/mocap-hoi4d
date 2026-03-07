# Demo Report: Lift Chair（搬椅子）

## 概览

本报告展示了从一段单目 RGB 视频出发，经过完整的 MoCap-HOI 流水线处理，得到物理合理的 3D 人-物交互动画的全过程。

| 项目 | 内容 |
|------|------|
| **输入** | 单目 RGB 视频，480p，90 帧（~3 秒） |
| **场景** | 一个人弯腰搬起一把办公椅 |
| **输出目录** | `outputs/lift-chair/` |

**输入视频首帧：**

![输入视频首帧](../../outputs/lift-chair/masks/frames/00000.jpg)

整个流水线分为三个核心阶段：

1. **感知重建与粗对齐** —— 利用开源模型从视频中提取掩码、深度、3D 人体/物体网格与位姿，进行初步的人-物 3D 场景拼装
2. **接触感知联合优化** —— 通过手部关键点、接触区域标注和多损失项优化，使人手与物体产生合理的接触关系，得到视觉上大致正确的 3D 交互动画
3. **基于强化学习的物理模拟优化** —— 在物理引擎中以上一步结果为 reference 进行 tracking，通过强化学习探索出物理合理的结果

---

## 阶段一：感知重建与粗对齐

> 这一步基本上依赖开源模型和工具。目标是从输入视频中提取所有 3D 要素：人体掩码与物体掩码、单目深度、3D 人体网格（SMPL-X）、3D 物体网格、物体 6DoF 位姿，并通过深度对齐将它们放在同一 3D 空间中。

### 视频掩码分割

使用 SAM 2 对视频进行逐帧分割，分离出人体区域和物体区域。这些掩码是后续所有步骤的基础——人体重建需要人体掩码，物体重建和位姿追踪需要物体掩码。

| 人体掩码 | 物体掩码 |
|---------|---------|
| ![人体掩码](../../outputs/lift-chair/masks/human/frame_00000_obj_0000.png) | ![物体掩码](../../outputs/lift-chair/masks/object/frame_00000_obj_0000.png) |

视频级掩码分割效果（三联对比：原图 / 人体掩码叠加 / 物体掩码叠加）：

> `masks/merged_horizontal.mp4`

### 单目深度估计

使用 MoGe 2 对每帧图像进行单目深度估计，得到像素级的 metric 深度值和对应的 3D 点云。这些深度信息将用于后续的 SMPL 深度对齐。

> 深度可视化视频：`depths/depth-viz.mp4`

### 人体 3D 重建

使用 SAM 3D Body（Multi-HMR）对每帧图像估计人体 3D 网格。模型输出逐帧的人体网格，包含粗略的身体姿态和形状。

![人体3D重建 frame 0](../../outputs/lift-chair/sam3d_body/preview/frame_000000.png)

上图为四联对比：原始图片 / 人体网格叠加 / 正面人体网格 / 侧面人体网格。可以看到，单帧估计的人体网格姿态已经大致正确（弯腰搬椅子的姿态），但存在帧间抖动和深度不准确的问题。

> 人体重建预览视频：`sam3d_body/preview.mp4`

### SMPL 参数拟合与深度对齐

将 Multi-HMR 输出的网格拟合为 SMPL-X 参数化表示，然后利用单目深度估计的点云对 SMPL-X 的全局平移和尺度进行对齐（使人体在深度方向上与场景一致），同时进行时序平滑以减少帧间抖动。

**深度对齐后的 SMPL-X 叠加效果（首帧 / 中间帧 / 末帧）：**

| Frame 0 | Frame 45 | Frame 89 |
|---------|----------|----------|
| ![](../../outputs/lift-chair/sam3d_body/smpl_aligned/preview_frames/frame_000000.png) | ![](../../outputs/lift-chair/sam3d_body/smpl_aligned/preview_frames/frame_000045.png) | ![](../../outputs/lift-chair/sam3d_body/smpl_aligned/preview_frames/frame_000089.png) |

左侧是原始视频，右侧是 SMPL-X 网格叠加到原始画面上。可以看到人体姿态与原视频基本吻合，深度对齐使 SMPL-X 在画面上的大小和位置与真实人体匹配。

> 深度对齐叠加视频：`sam3d_body/smpl_aligned/smpl_overlay.mp4`

### 物体 3D 重建

使用 SAM 3D Objects 对物体进行单帧 3D 重建，生成椅子的三角网格，随后进行网格居中处理（将网格质心移到原点）。

重建输出：`sam3d_objects/frame_000000_obj_0000.glb`

> **TODO**：缺少物体重建网格的渲染截图，需后续补充。

### 物体 6DoF 位姿追踪

使用 FoundationPose 对物体进行逐帧 6DoF 位姿追踪。FoundationPose 在首帧利用深度+掩码初始化物体位姿，后续帧通过模板匹配进行跟踪，输出每帧物体的 4×4 变换矩阵。追踪结果经过平滑处理后输出。

**位姿追踪可视化（3D 包围盒叠加）：**

| Frame 0 | Frame 45 | Frame 89 |
|---------|----------|----------|
| ![](../../outputs/lift-chair/foundationpose_pose/debug/track_vis/000000.png) | ![](../../outputs/lift-chair/foundationpose_pose/debug/track_vis/000045.png) | ![](../../outputs/lift-chair/foundationpose_pose/debug/track_vis/000089.png) |

绿色线框为 FoundationPose 估计的物体 3D 包围盒，RGB 轴表示物体的坐标系朝向。可以看到，追踪器准确地捕捉了椅子从地面被搬起的全过程。

**位姿追踪后的物体网格叠加（将重建的椅子网格按追踪到的位姿放入画面）：**

| Frame 0 | Frame 45 |
|---------|----------|
| ![](../../outputs/lift-chair/foundationpose_pose/posed_meshes_flipped_vis/000000.png) | ![](../../outputs/lift-chair/foundationpose_pose/posed_meshes_flipped_vis/000045.png) |

> 位姿追踪视频：`foundationpose_pose/debug/track_vis.mp4`

### 阶段一小结

至此，我们已从单目视频中提取出：
- 逐帧 SMPL-X 人体参数（姿态、形状、全局平移）
- 物体 3D 网格（居中处理后）
- 逐帧物体 6DoF 位姿（4×4 变换矩阵）

**阶段一产出的人+物叠加预览：**

| Frame 0 | Frame 45 | Frame 89 |
|---------|----------|----------|
| ![](../../outputs/lift-chair/contact_opt-with_hamer-2/preview_frames/frame_000000.png) | ![](../../outputs/lift-chair/contact_opt-with_hamer-2/preview_frames/frame_000045.png) | ![](../../outputs/lift-chair/contact_opt-with_hamer-2/preview_frames/frame_000089.png) |

> 注：上图来自接触优化前的初始状态预览（人体+物体直接按各自估计的位姿放在一起）。

**存在的问题：** 虽然人体和物体各自的姿态估计已经基本正确，但它们之间的相对位置仅靠深度粗对齐，精度有限。典型的问题包括：
- 手部穿模（手穿过物体表面）或悬浮（手在物体附近但没有真正接触）
- 人体与物体的深度方向偏差
- 没有任何接触约束——人看起来在"搬"椅子，但 3D 空间中手和椅子可能并不接触

这些问题需要在阶段二中通过接触优化来解决。

---

## 阶段二：接触感知联合优化

> 这一步是为了解决阶段一中**对齐结果差、没有实质接触**的问题。我们需要让 3D 人体的手真正"握住"物体，而不是穿模或悬浮。通过提取手部关键点、标注接触区域、设计多种接触/穿透/平滑损失函数进行联合优化，最终得到视觉上合理的人-物交互动画。

### 手部关键点提取

使用 HaMeR（Hand Mesh Recovery）从视频中检测双手的 2D/3D 关键点，并结合 SMPL-X 的腕部位置自动分配左/右手标签。这些关键点为优化器提供了手部姿态的 2D 观测约束。

**HaMeR 手部关键点检测结果：**

| Frame 0 | Frame 45 |
|---------|----------|
| ![](../../outputs/lift-chair/hand_keypoints_hamer_vis/000000.jpg) | ![](../../outputs/lift-chair/hand_keypoints_hamer_vis/000045.jpg) |

图中彩色点为检测到的手部关键点（21 个/手），绿色标签 `Left`/`Right` 为自动分配的左右手标签，括号中为置信度。可以看到，两只手在搬椅子的过程中都被稳定检测到，置信度接近 1.0。

### 接触区域标注

在进行接触优化之前，需要知道**哪些物体表面区域会被手触碰**。理想情况下，这一步应该由自动化的接触区域预测模型完成，但目前缺乏泛化效果足够好的第三方工具。因此，当前是通过**人工标注**完成的——在 3D 网格编辑器中，在人体网格和物体网格上分别标记左/右手的接触区域。

**接触区域标注可视化：**

![接触区域标注](../../outputs/lift-chair/contact_opt-with_hamer-2/frame0_locked_contact.png)

上图展示了四个视角：
- **Human — Left contact (blue)**：人体网格上左手接触区域（蓝色）
- **Human — Right contact (red)**：人体网格上右手接触区域（红色）
- **Object — Left contact (blue)**：物体网格上左手接触区域（蓝色）
- **Object — Right contact (red)**：物体网格上右手接触区域（红色）

这些标注告诉优化器：左手应该接触椅子靠背左侧，右手应该接触椅子靠背右侧。

> **注意**：这是当前流水线中**唯一需要人工介入**的步骤。未来的改进方向是引入泛化的接触预测模型来自动化这一过程。

### 联合优化

这是整个流水线中最核心、最复杂的步骤。优化器以阶段一的 SMPL-X 参数和物体位姿为初始值，通过梯度下降联合优化人体和物体的参数，使其满足多个约束：

- **深度对齐**（dH, dO）：人体/物体与深度点云对齐
- **接触约束**（con）：标注的接触区域之间的距离趋近于零
- **穿透惩罚**（pen, hPen）：基于 SDF 防止人体穿入物体
- **姿态正则**（oReg, sR, goR, trR）：物体和人体姿态的平滑正则化
- **手部 PCA 先验**（hPCA）：约束手部姿态在合理范围内
- **手部关键点**（hKP）：与 HaMeR 检测到的 2D 关键点对齐
- **MANO 手部先验**（hMANO）：利用 MANO 模型的手部参数作为先验
- **腕部约束**（hWrst）：控制腕部位置
- **时序平滑**（sTmp, soTmp, spTmp, hdTmp, lhTmp, rhTmp）：帧间平滑约束
- **帧间接触锁定**（lcL, lcR, lhFO, rhFO）：保持接触状态的帧间一致性

优化分两个阶段进行：首帧独立优化（建立接触关系）→ 后续帧序贯优化（维持接触并保持时序一致性）。

**优化过程可视化（首帧，iter 0 → iter 250 → iter 490）：**

| Iter 0（初始状态） |
|---|
| ![](../../outputs/lift-chair/contact_opt-with_hamer-2/debug_iterations_frame0/iter_0000.png) |

| Iter 250（优化中期） |
|---|
| ![](../../outputs/lift-chair/contact_opt-with_hamer-2/debug_iterations_frame0/iter_0250.png) |

| Iter 490（优化完成） |
|---|
| ![](../../outputs/lift-chair/contact_opt-with_hamer-2/debug_iterations_frame0/iter_0490.png) |

每张图从左到右分别是：深度+掩码叠加 / 人+物侧视图 / 人体正视图 / SDF 切面（穿透可视化）/ SDF 接触高亮。可以观察到优化过程中人体逐渐向物体靠近，手部逐步与椅子建立接触关系。

**损失曲线（首帧）：**

![损失曲线 Frame 0](../../outputs/lift-chair/contact_opt-with_hamer-2/loss_curves_main_frame0.png)

可以看到各项损失在 500 次迭代中的变化：接触损失（con）快速下降，穿透惩罚（pen）稳步降低，总损失（tot）收敛。

**损失曲线（第 1 帧，含时序约束）：**

![损失曲线 Frame 1](../../outputs/lift-chair/contact_opt-with_hamer-2/loss_curves_main_frame1.png)

从第 1 帧开始引入完整的时序平滑约束（sTmp, soTmp 等），损失项更多，优化目标更复杂。

### 阶段二结果

经过接触优化后的最终输出（四视图：原始输入 / 叠加渲染 / 侧视图 / 俯视图）：

**Frame 0（弯腰准备搬椅子）：**

![优化结果 Frame 0](../../outputs/lift-chair/contact_opt-with_hamer-2/final_viz/preview_frames/frame_000000.png)

**Frame 45（正在搬起椅子）：**

![优化结果 Frame 45](../../outputs/lift-chair/contact_opt-with_hamer-2/final_viz/preview_frames/frame_000045.png)

**Frame 89（椅子举到高处）：**

![优化结果 Frame 89](../../outputs/lift-chair/contact_opt-with_hamer-2/final_viz/preview_frames/frame_000089.png)

> 优化结果预览视频：`contact_opt-with_hamer-2/contact_opt_preview.mp4`
>
> 叠加渲染视频：`contact_opt-with_hamer-2/final_viz/human_object_overlay.mp4`

### 阶段二小结

经过接触感知联合优化，此时：
- 双手与椅子之间建立了合理的接触关系，手部**真正握住**了椅子
- 叠加到原始画面上时，人体和物体的位置、姿态与原视频基本吻合
- 从侧视图和俯视图来看，整体的人-物交互动画在视觉上**大致合理**

**仍存在的问题：** 由于优化完全在运动学空间中进行，没有物理约束，因此可能仍有以下瑕疵：
- 局部穿模（优化器在多个损失项之间权衡，可能无法完全消除穿透）
- 虚触（手可能在某些帧看起来是接触的，但实际距离仍有微小间隙）
- 物理不合理（如人搬起椅子时没有重心偏移、椅子的运动轨迹不符合刚体动力学）
- 脚部滑步（没有地面接触约束）

这些问题需要在阶段三中通过物理引擎来解决。

---

## 阶段三：基于强化学习的物理模拟优化

> 以阶段二的结果为 reference motion，在物理引擎（IsaacGym）中进行 tracking。核心思路是：训练一个强化学习（PPO）策略，控制一个物理仿真中的人形体去模仿阶段二的运动轨迹，同时该人形体与物体之间受真实的物理约束（刚体碰撞、重力、摩擦力）。通过并行探索，最终得到与输入近似但**物理更加合理**的结果。

### 数据准备

将阶段二的输出转换为 IsaacGym 可用的格式：
- SMPL-X 参数 → MuJoCo XML 人形体描述（关节树、骨骼长度等）
- 物体网格 → URDF 刚体描述
- 逐帧运动数据 → Motion JSON（关节角度 + 物体位姿）

数据准备阶段还包括 settle 过程——在物理引擎中让人形体的手与物体建立稳定的初始接触状态，避免从穿模状态开始训练。

**Settle 调试图（左手/右手 × 正面/侧面/俯视）：**

| 右手正面 | 左手正面 |
|---------|---------|
| ![](../../outputs/lift-chair/physical_tracking-dynamic_object-v5/settle_debug/settle_right_hand_front.png) | ![](../../outputs/lift-chair/physical_tracking-dynamic_object-v5/settle_debug/settle_left_hand_front.png) |

可以看到仿真中的人形体（白色）双手握住椅子的初始状态。人形体使用 MuJoCo 格式的关节骨骼结构，拥有完整的手指自由度。

### PPO 强化学习训练 （进行中）

使用 PPO（Proximal Policy Optimization）算法，在 512 个并行 IsaacGym 环境中同时训练。策略网络接收当前状态（关节角度、物体位姿、reference 运动等），输出关节力矩。奖励函数鼓励：
- 关节角度跟踪 reference motion
- 物体位姿跟踪 reference 轨迹
- 维持手与物体的接触
- 维持平衡（不摔倒）
- 运动平滑

**当前训练状态：** v5 版本，训练进行中，尚未完全收敛。

> 初始 epoch 视频：`physical_tracking-dynamic_object-v5/videos/epoch_000000.mp4`
>
> 最新 epoch 视频：`physical_tracking-dynamic_object-v5/videos/epoch_006000.mp4`

### 阶段三小结

- **目标**：在物理引擎中复现阶段二的人-物交互动画，同时消除穿模、施加真实的接触力与重力，使动作满足刚体动力学约束
- **当前状态**：训练进行中（v5），尚未达到满意效果
- **已知挑战**：搬椅子动作涉及复杂的双手抓取+举起+重心转移，对物理仿真的稳定性和奖励函数设计要求很高

---

## 总结

| 阶段 | 核心目标 | 技术路线 | 当前状态 |
|------|---------|---------|---------|
| **阶段一：感知重建与粗对齐** | 从视频提取 3D 要素 | 开源模型流水线（SAM2 + MoGe + Multi-HMR + FoundationPose） | 已完成 |
| **阶段二：接触感知联合优化** | 建立合理的人-物接触 | 多损失项梯度优化（接触+穿透+平滑+手部先验） | 已完成 |
| **阶段三：物理模拟优化** | 获得物理合理的动画 | PPO + IsaacGym 物理仿真 | 训练中 |

从单目 RGB 视频到物理合理的 3D 人-物交互动画，三个阶段层层递进：先用感知模型构建初始的 3D 场景，再通过接触优化修正人与物的空间关系，最后用物理引擎赋予真实的物理属性。
