# Show Case: Lift Chair（搬椅子）

> **大纲草稿** — 请确认后再填充详细内容

## 0. 输入

- 输入视频：`assets/lift-chair.mp4`（480p，90 帧，~3 秒）
- 场景描述：一个人弯腰搬起一把椅子

---

## 阶段一：感知重建与粗对齐（Step 1 ~ 8）

> 基本依赖开源模型/工具的流水线输出。从视频中提取掩码、深度、3D 人体/物体网格、物体位姿，并进行深度粗对齐，得到初步的人-物 3D 场景。

### 1.1 视频掩码分割（Step 1）
- 人体掩码 + 物体掩码的分割结果
- 引用：三联对比视频 `masks/merged_horizontal.mp4`
- 引用：`masks/human/`、`masks/object/` 中的代表帧

### 1.2 单目深度估计（Step 2）
- MoGe 2 深度估计结果
- 引用：深度可视化视频 `depths/depth-viz.mp4`

### 1.3 人体 3D 重建（Step 3）
- SAM 3D Body 输出的 MHR 网格
- 引用：预览视频 `sam3d_body/preview.mp4`，代表帧 `sam3d_body/preview/frame_*.png`

### 1.4 SMPL 参数拟合（Step 4）
- MHR → SMPL-X 转换结果
- 引用：`sam3d_body/to_smpl_meshes/` 中的代表帧 PLY（TODO: 缺少渲染图/视频，需补充可视化）

### 1.5 深度对齐 + 时序平滑（Step 5）
- SMPL 对齐到深度点云 + 时序平滑后的结果
- 引用：叠加预览视频 `sam3d_body/smpl_aligned/smpl_overlay.mp4` 或 `step1_overlay.mp4`
- 引用：代表帧 `sam3d_body/smpl_aligned/preview_frames/frame_*.png`

### 1.6 物体 3D 重建 + 网格居中（Step 6 ~ 7）
- SAM 3D Objects 单帧重建的椅子网格，并居中处理
- 引用：`sam3d_objects/frame_000000_obj_0000.glb`（TODO: 缺少渲染截图，需补充）

### 1.7 物体 6DoF 位姿追踪（Step 8）
- FoundationPose 追踪结果
- 引用：追踪可视化视频 `foundationpose_pose/debug/track_vis.mp4`
- 引用：代表帧 `foundationpose_pose/debug/track_vis/000000.png` 等
- 引用：位姿叠加可视化 `foundationpose_pose/posed_meshes_flipped_vis/` 中的代表帧

### 阶段一小结
- 此阶段结束后，已有：逐帧 SMPL-X 参数 + 物体网格 + 物体 6DoF 位姿
- **存在的问题**：人体与物体的相对位置仅靠深度粗对齐，精度有限——手可能穿模、悬浮、未真正接触物体；人体姿态也可能有抖动和不自然之处

---

## 阶段二：接触感知联合优化（Step 9 ~ 11）

> 这一步是为了解决阶段一中**对齐结果差、没有实质接触**的问题。通过手部关键点提取、接触区域标注，以及多损失项联合优化，使人手与物体产生合理的接触关系。这一步结束后，从视觉上来看已有大致合理的 3D 人-物交互动画，但仍可能存在穿模、虚触、物理不合理等瑕疵。

### 2.1 手部关键点提取（Step 9）
- HaMeR 手部关键点检测结果
- 引用：可视化帧 `hand_keypoints_hamer_vis/` 中的代表帧 JPG

### 2.2 接触区域标注（Step 10）
- 人工标注的接触区域（当前缺乏泛化的自动预测工具）
- TODO: 缺少接触标注网格的可视化截图（`assets/lift-char-480p-human_contact.obj` 和 `assets/lift-char-480p-object_contact.ply`），需补充

### 2.3 接触感知联合优化（Step 11）
- 接触优化后的人体+物体联合结果（使用 `contact_opt-with_hamer-2` 版本）
- 引用：预览视频 `contact_opt-with_hamer-2/contact_opt_preview.mp4`
- 引用：叠加渲染视频 `contact_opt-with_hamer-2/final_viz/human_object_overlay.mp4`
- 引用：代表帧 `contact_opt-with_hamer-2/final_viz/preview_frames/frame_*.png`
- 引用：帧 0 接触锁定可视化 `contact_opt-with_hamer-2/frame0_locked_contact.png`
- 引用：损失曲线 `contact_opt-with_hamer-2/loss_curves_main_frame0.png`
- 引用：优化迭代过程 `contact_opt-with_hamer-2/debug_iterations_frame0/`

### 阶段二小结
- 此阶段结束后，人手与物体之间有了合理的接触关系，整体动画在视觉上大致正确
- **仍存在的问题**：可能仍有穿模、虚触、物理不合理等瑕疵（如被举起的椅子在物理上应有的惯性/重力效果缺失）

---

## 阶段三：基于强化学习的物理模拟优化（Step 12 ~ 13）

> 以阶段二的结果为 reference motion，在物理引擎（IsaacGym）中进行 tracking。通过强化学习并行探索，模拟出与输入近似但**物理更加合理**的结果——消除穿模，施加正确的接触力与重力，使动作满足刚体动力学约束。

### 3.1 数据准备（Step 12）
- 将 SMPL-X + 物体位姿转换为 IsaacGym 可用的格式（MuJoCo XML / URDF / Motion JSON）
- 引用：settle 调试图 `physical_tracking-dynamic_object-v5/settle_debug/settle_*_front.png`
- 引用：settle steps 过程图 `settle_debug/steps/`

### 3.2 PPO 强化学习训练（Step 13）⚠️ 进行中
- PPO 强化学习训练过程与当前结果
- 引用：初始 epoch 视频 `physical_tracking-dynamic_object-v5/videos/epoch_000000.mp4`
- 引用：最新 epoch 视频 `physical_tracking-dynamic_object-v5/videos/epoch_004500.mp4`
- 说明：当前 v5 仍在训练中，物理跟踪尚未达到满意效果

### 阶段三小结
- 目标：在物理引擎中复现阶段二的动画，同时满足物理约束
- 当前状态：训练进行中，尚未收敛到满意结果
