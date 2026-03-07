# Mocap-HOI4D：从单目视频重建人体-物体交互

## 一、方法总览

本项目从**单目 RGB 视频**出发，重建人体和物体的 3D 形状与运动，最终再现物理合理的人-物交互。整个流水线分为两大阶段：

1. **感知重建阶段** (`run-recons.sh`)：从视频中提取 2D 掩码、单目深度、3D 人体/物体网格、6DoF 位姿、手部关键点，结合接触区域标注，通过接触感知联合优化得到时序一致的 SMPL-X 参数与物体位姿。
2. **物理跟踪阶段** (`run-tracking.sh`)：将重建结果送入 IsaacGym 物理仿真器，通过强化学习（PPO）训练控制策略，让虚拟 humanoid 在物理约束下复现参考运动。（该阶段尚未得到满意结果。）

---

## 二、流水线详细步骤

### 阶段一：感知重建（`run-recons.sh`）

```
输入视频 → ①掩码分割 → ②单目深度 → ③人体3D重建 → ④SMPL参数拟合
         → ⑤深度对齐+时序平滑 → ⑥物体3D重建 → ⑦物体网格居中
         → ⑧物体6DoF位姿追踪 → ⑨手部关键点提取 → ⑩接触区域预测
         → ⑪接触感知联合优化
```

#### Step 1：视频掩码分割

| 项目 | 内容 |
|------|------|
| **脚本** | `mocap_hoi4d/tools/get_video_masks.py` |
| **功能** | 用 SAM 3 (Segment Anything Model 3) 的视频预测器对人体和物体分别做视频级分割，输出逐帧二值掩码 |
| **核心模型** | SAM 3（视频版） |
| **代码量** | ~557 行，15 个函数 |
| **输入** | 视频 + 文本提示（如 "person" / "chair"）或点/框提示 |
| **输出** | 逐帧人体掩码 + 逐帧物体掩码（PNG） |
| **难度** | ★★★☆☆（中等） |
| **难点** | SAM 3 模型在视频长程传播中可能出现掩码漂移；支持三种提示模式（文本/点/框）的统一接口设计；掩码的多目标管理 |

<details>
<summary><b>实现流程展开</b></summary>

1. **帧导出**：将 MP4 视频解码为 JPEG 帧序列 `{output_dir}/frames/00000.jpg`
2. **构建 SAM 3 视频预测器**：加载 checkpoint 至 GPU，调用 `build_sam3_video_predictor()` 创建预测器，通过 `start_session(resource_path)` 建立视频会话
3. **提示归一化**：将像素坐标的点/框提示统一归一化到 `[0, 1]` 范围（`x/width, y/height`）
4. **人体分割**（`run_prompt()`）：
   - 调用 `reset_session` 清空先前状态
   - 在第 0 帧注入提示（文本 `"person"` / 点 / 框），调用 `add_prompt` 请求
   - 调用 `propagate_in_video`：SAM 3 的视频模型从第 0 帧的分割结果出发，**流式传播到所有后续帧**，自动追踪同一实例
   - 逐帧收集掩码输出（`> 0` 二值化，输出 0/255 的 `uint8` PNG）
5. **物体分割**：独立运行第二次 `run_prompt()`（开头自动 `reset_session`，与人体互不干扰），同样流程
6. **后处理**：生成 masked 预览叠加图 + ffmpeg 水平三联对比视频（原始帧|人体|物体）

**关键技术**：SAM 3 的视频分割核心是**一次性提示 + 自动时序传播**，不需要逐帧重新提示。模型内部维护了跨帧的特征记忆，在帧间传播分割掩码。主要复杂度在于多提示模式的统一接口和帧索引管理。

</details>

#### Step 2：单目深度估计

| 项目 | 内容 |
|------|------|
| **脚本** | `mocap_hoi4d/tools/get_video_depths.py` |
| **功能** | 用 MoGe 2（Monocular Geometry）对视频逐帧做单目深度估计，输出深度图、相机内参和 3D 点云 |
| **核心模型** | MoGe 2 (ViT-L) |
| **代码量** | ~211 行，7 个函数 |
| **输入** | 视频帧 |
| **输出** | 逐帧深度图 + 相机内参 + 3D 点云（npz 格式） |
| **难度** | ★★☆☆☆（较低） |
| **难点** | 封装较干净，核心在 MoGe 模型内部；需处理深度边缘噪点清理（`utils3d`）和内参反归一化；帧间 FOV 一致性（`consistent_fov` 模式） |

#### Step 3：人体 3D 网格重建

| 项目 | 内容 |
|------|------|
| **脚本** | `mocap_hoi4d/tools/run_sam_3d_body.py` |
| **功能** | 用 SAM 3D Body 模型对每帧进行人体 3D 网格重建，输出 MHR 拓扑网格 |
| **核心模型** | SAM 3D Body |
| **代码量** | ~310 行，11 个函数 |
| **输入** | 视频帧 + 人体掩码 + MoGe 深度/内参 |
| **输出** | 逐帧 MHR 拓扑人体网格（PLY） |
| **难度** | ★★☆☆☆（较低） |
| **难点** | 核心推理委托给外部 SAM 3D Body 模型；文件路径匹配逻辑较繁琐（兼容多种命名格式）；需将 MoGe 的深度/内参正确传入模型 |

#### Step 4：MHR → SMPL 参数拟合

| 项目 | 内容 |
|------|------|
| **脚本** | `mocap_hoi4d/mhr_smpl/mhr_to_smpl.py` |
| **功能** | 将 SAM 3D Body 输出的 MHR 拓扑网格序列转换为标准 SMPL/SMPL-X 参数 |
| **核心技术** | SMPL-X 模型 + PyTorch 多阶段优化 + 重心坐标插值（MHR↔SMPL 拓扑映射） |
| **代码量** | **~2116 行**（整个感知阶段最大的文件），30+ 函数，6 个主要类 |
| **输入** | MHR 网格序列 |
| **输出** | SMPL-X 参数（global_orient, body_pose, betas, transl, left/right_hand_pose） |
| **难度** | ★★☆☆☆（较低） |
| **难点** | 代码量虽大（~2116 行），但**直接摘抄自 MHR 官方代码仓库**，仅做少量适配修改。算法逻辑（多阶段优化、重心坐标插值、分块追踪等）均为官方实现，无需自行设计 |

#### Step 5：SMPL 深度对齐 + 时序平滑

| 项目 | 内容 |
|------|------|
| **脚本** | `mocap_hoi4d/tools/align_smpl_to_depths_and_video.py` |
| **功能** | 将 SMPL 参数与单目深度点云对齐，并进行时序平滑 |
| **核心技术** | Chamfer 距离损失 + 可微分 2D 轮廓损失 + 2D 关节重投影 + SO(3) EMA 旋转平滑 |
| **代码量** | **~1167 行**，~30 个函数 |
| **输入** | SMPL-X 参数 + 深度点云 + 人体掩码 + 视频帧 |
| **输出** | 对齐并平滑后的 SMPL-X 参数 |
| **难度** | ★★★★☆（高） |
| **难点** | (1) 多种损失项的组合与平衡（Chamfer + 轮廓 BCE + 关节重投影 + 时序平滑 + 姿态正则化）；(2) 两种优化路径（仅平移 vs 全参数）的策略选择；(3) SO(3) 旋转空间的指数映射平滑（Rodrigues 转换）；(4) OpenGL↔OpenCV 坐标系转换；(5) 高斯 splatting 可微分轮廓投影 |

<details>
<summary><b>实现流程展开</b></summary>

整个 Step 5 分为两个阶段：**深度对齐优化**和**时序平滑后处理**。

**阶段 1：深度对齐优化（`_align_to_depth()`）**

对每帧独立运行 Adam 优化（默认 500 iters），有两条路径：

**路径 A：仅平移优化**（默认模式）
1. 计算 SMPL 零平移时的顶点位置 `body_verts_no_transl`
2. 加载该帧的深度点云（由 MoGe 输出的 3D 点 + 人体掩码过滤）
3. 优化变量：平移增量 `delta ∈ R³`
4. 每次迭代：`verts = body_verts_no_transl + base_transl + delta`
5. 计算双向 Chamfer 距离：
   - mesh→cloud: 每个网格顶点找最近深度点，取均值
   - cloud→mesh: 每个深度点找最近网格顶点，取均值
   - `L_depth = L_m2c + L_c2m`
6. 可选损失项叠加：
   - **2D 轮廓重投影**（`reproj_weight`）：将顶点高斯 splatting 投影到图像平面生成可微分轮廓，与人体掩码做 BCE loss
   - **2D 关节重投影**（`joint2d_weight`）：将 SMPL 关节投影到图像，与 2D 检测关键点计算 L2 loss
   - **时序平滑**（`temporal_smooth_weight`）：`||transl_curr - transl_prev||²`
7. 梯度下降更新 `delta`

**路径 B：全参数优化**（`--optimize-all-params`）
1. 优化变量扩展为：`transl, global_orient, body_pose, betas`（首帧还优化 betas），使用差异化学习率（pose 参数使用 `lr × pose_lr_factor`）
2. 每次迭代需完整前向传播 SMPL 模型得到顶点
3. 除 Chamfer 和轮廓/关节损失外，增加**姿态正则化**：`||param - param_init||²`，防止姿态偏离初始值过多
4. 第一帧优化的 betas 回写到所有帧（身份一致性）

**关键细节**：`temporal_init` 选项——用上一帧的优化结果作为当前帧的初始值，形成因果链式初始化，显著提高帧间连贯性。

**阶段 2：时序平滑后处理（`_apply_temporal_smoothing()`）**

对优化后的全局参数做指数移动平均（EMA）：

- **平移**：线性 EMA —— `smooth[t] = α * smooth[t-1] + (1-α) * raw[t]`
- **旋转**（global_orient / body_pose / hand_pose）：**SO(3) EMA** —— 在旋转矩阵空间中进行平滑：
  1. 将轴角转为旋转矩阵 `R_curr = cv2.Rodrigues(rotvec)`
  2. 计算相对旋转 `R_delta = R_prev^T @ R_curr`
  3. 将 `R_delta` 转为轴角 `delta_vec`，缩放为 `(1-α) * delta_vec`
  4. 转回旋转矩阵 `R_step`，累积 `R_prev = R_prev @ R_step`
  5. 转回轴角输出

  这比直接对轴角向量做 EMA 更准确，避免了旋转空间的非线性问题（如万向锁附近的不连续）。

- 对 body_pose 中的每个关节（共 21 个身体关节 + 手部关节）独立做 SO(3) EMA

</details>

#### Step 6：物体 3D 重建

| 项目 | 内容 |
|------|------|
| **脚本** | `mocap_hoi4d/tools/run_sam_3d_objects.py` |
| **功能** | 用 SAM 3D Objects 对单帧进行物体 3D 网格重建 |
| **核心模型** | SAM 3D Objects |
| **代码量** | ~221 行，8 个函数 |
| **输入** | 视频帧（通常第 0 帧）+ 物体掩码 + MoGe 点云/内参 |
| **输出** | 物体 3D 网格（GLB + PLY） |
| **难度** | ★★★☆☆（中等） |
| **难点** | 坐标系变换逻辑较微妙（PyTorch3D↔glTF 的 Y/Z 轴翻转、面朝向修正） |

<details>
<summary><b>实现流程展开</b></summary>

1. **读取指定帧**：从视频 seek 到 `--frame-index`（默认第 0 帧），BGR→RGB
2. **加载对应掩码和 MoGe 数据**：读取 `frame_XXXXX_obj_YYYY.png` 掩码和 `.npz` 中的 `points`(H×W×3 点云) + `intrinsics`(3×3 相机内参)
3. **SAM 3D Objects 推理**：调用 `Inference(config_path).inference(image, mask, seed, pointmap_cv=points, intrinsics=K)` 得到 GLB 网格 + 旋转 R / 平移 t / 缩放 s
4. **坐标系变换**（最核心的部分）：
   - PyTorch3D 使用右手坐标系（Y 向上），glTF 使用不同的轴约定
   - **变换矩阵** `p3d_to_gltf = [[1,0,0],[0,0,1],[0,1,0]]^T`（交换 Y 和 Z 轴）
   - 顶点变换：`verts = p3d_to_gltf @ verts^T`
   - 旋转矩阵变换：`R_gltf = p3d_to_gltf @ R_p3d @ p3d_to_gltf^T`（基变换）
   - 平移修正矩阵：`[[−1,0,0],[0,1,0],[0,0,−1]]^T`（翻转 X/Z，相机→世界坐标系）
   - 面朝向反转：`faces[:, [0,2,1]]` 翻转缠绕顺序
5. **导出**：保存为 `.glb`（带纹理）和 `.ply`（纯几何）两种格式

</details>

#### Step 7：物体网格居中

| 项目 | 内容 |
|------|------|
| **脚本** | `mocap_hoi4d/tools/center_sam3d_ply.py` |
| **功能** | 将物体网格中心平移到原点（为 FoundationPose 位姿估计做准备） |
| **核心技术** | trimesh + NumPy |
| **代码量** | ~67 行，2 个函数 |
| **输入/输出** | PLY → 居中后的 PLY + 偏移量 npy |
| **难度** | ★☆☆☆☆（很低） |
| **难点** | 简单的几何平移操作，无算法难度 |

#### Step 8：物体 6DoF 位姿追踪

| 项目 | 内容 |
|------|------|
| **脚本** | `mocap_hoi4d/tools/foundationpose/run_video_pose.sh`（~311 行 Bash） |
| **功能** | 使用 FoundationPose 在 Docker 容器中进行物体 6DoF 位姿估计与视频追踪 |
| **核心模型** | FoundationPose |
| **辅助脚本** | `prepare_video_pose_scene.py`(162行)、`auto_tune_mesh_scale.py`(154行)、`smooth_pose_sequence.py`(231行)、`export_posed_meshes.py`、`render_pose_track_vis.py` |
| **输入** | 物体网格 + 深度图 + 物体掩码 + 视频帧 |
| **输出** | 逐帧 4×4 位姿矩阵 + 可选平滑后的位姿序列 + 可视化视频 |
| **难度** | ★★★☆☆（中等） |
| **难点** | (1) Docker GPU 容器管理与 volume 挂载；(2) 多步骤编排（场景准备→自动缩放搜索→位姿估计→追踪→平滑→网格导出→可视化渲染）；(3) 自动网格缩放搜索（遍历候选缩放因子，通过 FoundationPose 评分器选择最佳尺度）；(4) 位姿平滑算法（EMA / Markley 四元数平均） |

<details>
<summary><b>实现流程展开</b></summary>

整个 Step 8 由一个 311 行的 Bash 编排脚本驱动，串联多个 Python 工具：

**A. 场景准备**（`prepare_video_pose_scene.py`, 162 行）
- 将 MoGe 输出 + 分割掩码转换为 FoundationPose 期望的 **YCB-style** 目录结构
- 深度图转换：从 MoGe 点云的 Z 通道提取深度（米），转为 `uint16` 毫米深度 PNG
- 提取第一帧相机内参写入 `cam_K.txt`
- 完成后 `touch done` 标记避免重复运行

**B. 自动缩放搜索**（`auto_tune_mesh_scale.py`, 154 行）
- 因为 SAM 3D Objects 重建的物体尺度可能不准确（单目尺度模糊性），需要搜索最佳缩放因子
- 在 `[scale_min, scale_max]` 范围生成等间距候选值（如 0.9~1.1 共 20 个值）
- 对每个候选值：围绕质心缩放网格顶点 `(v - center) * scale + center`，运行 FoundationPose 的位姿注册（`est.register()`），获取内部评分（render-and-compare score）
- 选取得分最高的缩放因子，导出缩放后的 mesh

**C. FoundationPose 位姿估计+追踪**
- 在 Docker GPU 容器中运行 FoundationPose 的 `run_demo.py`
- 首帧：位姿估计 + refine（`est_refine_iter=10`）
- 后续帧：位姿追踪 + refine（`track_refine_iter=10`）
- 输出逐帧 4×4 位姿矩阵（txt 格式）

**D. 位姿平滑**（`smooth_pose_sequence.py`, 231 行）
- **Centered 方法**（默认，无延迟）：
  - 平移：窗口 `[i-r, i+r]` 内取算术均值
  - 旋转：使用 **Markley 四元数平均** —— 构建 4×4 矩阵 `Σ q_i q_i^T`，取最大特征值对应的特征向量作为平均四元数
- **EMA 方法**：
  - 平移：标准 EMA 滤波
  - 旋转：SLERP 球面线性插值（当 `dot > 0.9995` 时退化为线性插值避免数值问题）

**E. 网格导出 + 可视化**
- 将每帧 4×4 位姿应用于居中后的物体网格（含 `--flip-yz` Y/Z 轴翻转），逐帧导出 PLY
- 渲染叠加可视化图 + ffmpeg 拼接为 MP4

</details>

#### Step 9：手部关键点提取

| 项目 | 内容 |
|------|------|
| **脚本** | `mocap_hoi4d/tools/extract_hand_keypoints_hamer.py` |
| **功能** | 使用 HaMeR 模型从视频帧中提取 21 点 2D 手部关键点和 MANO 手部参数 |
| **核心模型** | HaMeR (Hand Mesh Recovery) + Detectron2 ViTDet (人体检测) + ViTPose (身体关键点) + MANO (手部模型) |
| **代码量** | **~914 行**，~16 个函数 |
| **输入** | 视频 + 可选 SMPL-X 参数（辅助左右手分配） |
| **输出** | 逐帧 21 关键点 + MANO hand_pose/global_orient/betas（npz） |
| **难度** | ★★★★☆（高） |
| **难点** | (1) 多模型级联（Detectron2→ViTPose→HaMeR→MANO），模型间的数据流对接；(2) 左右手分配逻辑（HaMeR 将所有手当右手处理，左手需镜像翻转）；(3) 旋转矩阵→轴角转换；(4) SMPL-X 腕部投影辅助左右手匹配；(5) 弱透视相机模型下的 2D 投影 |

<details>
<summary><b>实现流程展开</b></summary>

**四模型级联流程（每帧）：**

1. **Detectron2 ViTDet 人体检测**：检测图像中的人体 bounding box
2. **ViTPose 身体关键点检测**：在人体 bbox 区域内检测全身关键点（包含手部 42 个关键点——左手 21 + 右手 21）
3. **手部区域提取**：从 ViTPose 的手部关键点中提取有效点（confidence > 0.5）计算手部 bounding box，用 `rescale_factor=2.0` 扩大裁剪区域
4. **HaMeR 手部网格恢复**：对每个手部 bbox 独立运行 HaMeR 模型，输出：
   - 21 个 3D 手部关键点 `pred_keypoints_3d` (MANO 局部空间)
   - 手部网格顶点 `pred_vertices`
   - **MANO 参数**：`global_orient` (1×3×3 旋转矩阵), `hand_pose` (15×3×3), `betas` (10)
   - 弱透视相机平移 `pred_cam`

**2D 关键点投影（弱透视→全图像）：**
```
pts = kp3d + cam_t          # 3D 关键点 + 相机平移
u = focal * pts_x / pts_z + cx    # 透视投影
v = focal * pts_y / pts_z + cy
```
其中 `focal = FOCAL_LENGTH / IMAGE_SIZE * img_size_max`（比例缩放焦距）

**左右手分配（`_assign_hands()`）：**
- **优先方案：SMPL-X 腕部投影距离**（当提供了之前步骤的 SMPL-X 参数时）
  1. 用 SMPL-X 模型前向传播得到左/右腕关节 3D 位置
  2. 投影到 2D（使用 MoGe 相机内参），缩放到源图像分辨率
  3. 对每个 HaMeR 检测结果，计算其腕部关键点（index 0）到 SMPL 左/右腕投影的 2D 距离
  4. 贪心匹配：分别找到距左腕/右腕最近的检测，冲突时保留距离更小的配对
- **回退方案**：直接使用 ViTPose 的左右手标注（来自身体关键点的左右区分）

**MANO 参数提取与左手镜像翻转：**
- HaMeR 内部将所有手当**右手**处理（左手输入时 x 轴已翻转）
- 旋转矩阵→轴角：逐关节使用 `cv2.Rodrigues()` 转换
- **左手镜像**：对轴角的 y、z 分量取反（`go_aa[1] = -go_aa[1]; go_aa[2] = -go_aa[2]`），等价于关于 YZ 平面的反射
- 3D 关键点：`kp3d[:, 0] = (2 * is_right - 1) * kp3d[:, 0]`（左手翻转 x）

**最终输出** (npz)：
- 逐帧左/右手 21 个 2D 关键点 + 置信度
- 逐帧 MANO `hand_pose` (45 维轴角), `global_orient` (3 维), `betas` (10 维)
- 这些 MANO 参数将在 Step 11 的接触优化中作为手部姿态先验

</details>

#### Step 10：接触区域预测

| 项目 | 内容 |
|------|------|
| **功能** | 预测人手与物体表面的接触区域（哪些物体顶点会被左手/右手触碰），为后续接触优化提供先验 |
| **理想方案** | 使用泛化的接触区域预测模型（如 ContactGen、ContactOpt 等），输入人体姿态+物体网格，自动预测接触热图/标注 |
| **当前实现** | **人工标注**——由于目前缺乏泛化效果足够好的第三方接触预测工具，当前流程中的接触区域是由人工在物体网格上手动标注的（通过颜色标记左/右手接触顶点） |
| **输入** | 物体网格（PLY/GLB） |
| **输出** | 带颜色标注的接触网格（红色=左手接触区域，蓝色=右手接触区域），供 Step 11 的接触优化器加载 |
| **难度** | ★★☆☆☆（较低，因为当前是人工标注） |
| **难点** | 当前方案本身无算法难度（仅需在 3D 网格编辑器中涂色标注）。**真正的难点在于自动化**：现有的接触预测方法（如基于 GraspField、ContactGen 等）在跨物体类别和抓取姿态上的泛化能力不足，难以开箱即用地替代人工标注。这是当前流水线中唯一需要人工介入的步骤，也是未来自动化的重要改进方向 |

#### Step 11：接触感知联合优化

| 项目 | 内容 |
|------|------|
| **脚本** | `mocap_hoi4d/contact_opt/run_contact_opt.py`（344 行入口）+ `optimizer.py`（**1780 行核心**） |
| **功能** | 对 SMPL-X 人体参数和物体位姿进行接触感知的联合优化，使人-物交互在几何和视觉上均合理 |
| **核心技术** | SDF (Signed Distance Field)、Chamfer 距离、PCA 手部先验、MANO 先验、2D 手部关键点重投影 |
| **辅助模块** | `contact_utils.py`(25KB)、`debug_render.py`(42KB)、`geometry.py`(6KB)、`config.py`(4KB) |
| **代码量** | **整个 contact_opt 模块 ~190KB 代码**（optimizer.py 1780 行 + 辅助文件） |
| **输入** | SMPL-X 参数 + 物体位姿 + 物体网格 + 接触标注网格 + 深度/掩码 + 手部关键点 |
| **输出** | 优化后的 SMPL-X 参数 + 优化后的物体位姿 |
| **难度** | ★★★★★（极高） |
| **难点** | 详见下方单独分析 |

**接触优化难点详解**：
- **损失项极多**：主阶段和手部精修阶段合计超过 **20 种损失项**，包括深度 Chamfer（人体+物体）、接触拉近、SDF 穿透、手部穿透、物体位姿正则化、时序平滑（平移/旋转/body_pose/手部/头部/物体，分项计算）、2D 手部关键点重投影、MANO 手部姿态先验、MANO 腕部先验、PCA 手部子空间约束、接触覆盖率最大化、非接触排斥等
- **两阶段优化**：主阶段联合优化全身+物体（~500 iters），手部精修阶段冻结躯干和物体，仅优化手部姿态（~200 iters）
- **SDF 场构建**：预计算 128³ 体素分辨率的有符号距离场，用于高效查询手部顶点到物体表面的距离
- **帧间接触锁定**：第 0 帧优化后记录人-物接触顶点配对及相对位移，后续帧维持该刚性约束（`lock_contact_from_frame0`）
- **MANO 抖动检测与自适应缩放**：检测手部关键点抖动，自适应调整 MANO 先验权重
- **超过 60 个可配置超参数**，调参空间极大

<details>
<summary><b>实现流程展开</b></summary>

**初始化阶段（`__init__`）：**

1. 加载 SMPL-X 模型 + 物体网格 + 接触标注网格（带颜色区分左右手接触区域）
2. 从接触标注网格提取左/右手接触顶点索引（通过颜色匹配）
3. **构建物体 SDF 网格**：在物体标准空间中创建 128³ 体素网格，预计算每个体素到物体表面的有符号距离。用于高效查询手部顶点是否穿透物体内部
4. 加载 PCA 手部基（从 SMPL-X 模型文件的 `hands_components` 提取），用于约束手部姿态在合理的 PCA 子空间内
5. 加载 HaMeR 预测的 MANO 参数作为手部先验

**主优化阶段（`optimize()` 循环，逐帧处理）：**

对每帧运行约 500 次 Adam 迭代，优化变量为：
- `smpl_orient` (3)：全局朝向
- `smpl_pose` (63)：身体姿态（21 关节 × 3 轴角）
- `smpl_transl` (3)：全局平移
- `left_hand_pose` (45)、`right_hand_pose` (45)：手部姿态
- `obj_trans` (3)、`obj_aa` (3)：物体平移和旋转

**损失项详解**（按编号）：

1. **深度 Chamfer 距离（人体 `dH` + 物体 `dO`）**：
   - 加载该帧的掩码区域深度点云（随机下采样到 `max_depth_points` 个）
   - 双向 Chamfer：mesh→cloud 最近距离均值 + cloud→mesh 最近距离均值
   - 人体和物体分别计算，权重分别为 `w_depth_human` 和 `w_depth_object`

2. **接触损失（`con`）**：
   - 取人体侧的左/右手接触顶点 + 物体侧的左/右接触顶点
   - 计算接触区域顶点对之间的距离，当距离 > `contact_threshold`(5mm) 时产生拉近力
   - 第 0 帧启用，后续帧可通过 `lock_contact_from_frame0` 跳过（改用锁定机制）

3. **穿透损失**：
   - **全身穿透（`pen`）**：基于顶点采样检测人体-物体互穿
   - **手部 SDF 穿透（`hPen`）**：将手部顶点变换到物体标准空间（`(verts_cam - obj_trans) @ R_obj`），查询 SDF 值，SDF < 0 表示在物体内部，产生推出力

4. **物体位姿正则化（`oReg`）**：`||obj_trans - obj_trans_init||² + ||obj_aa - obj_aa_init||²`，第 0 帧权重更大

5. **物体时序平滑（`oTmp`, `oRTmp`）**：`||obj_params_curr - obj_params_prev||²`

6. **SMPL 姿态正则化**：body_pose (`sR_`)、global_orient (`goR`)、transl (`trR`)、hand_pose (`hR_`) 分别正则化

7. **手部 PCA 先验（`hPCA`）**：
   - 计算手部姿态偏离均值：`lhp = left_hand_pose - mean`
   - 投影到 PCA 子空间：`proj = lhp @ PCA^T @ PCA`
   - 惩罚投影残差：`||lhp - proj||²`
   - 效果：约束手部姿态在 SMPL-X 统计学到的合理手势空间内

8. **2D 手部关键点（`hKP`）**：将 SMPL-X 手部关节投影到 2D，与 HaMeR 检测的 2D 关键点计算距离（仅第 0 帧启用）

9. **MANO 手部先验（`hMANO`）**：`||hand_pose - mano_target||²`，拉向 HaMeR 预测的 MANO 姿态（仅第 0 帧）

10. **MANO 腕部先验（`hWrst`）**：将 MANO 的 `global_orient` 乘以 `Rx180`，计算 `target_wrist_local = inv(R_elbow) @ Rx180 @ R_mano_go`，与 body_pose 中的腕部关节比较（仅第 0 帧）

11. **多项时序平滑**：平移 (`sTmp`)、朝向 (`soTmp`)、body_pose (`spTmp`)、头部/颈部/脊柱 (`hdTmp`)、手部 (`lhTmp`/`rhTmp`) 分别约束

12. **帧 0 手部先验（`lhF0`/`rhF0`）**：非首帧手部拉向第 0 帧优化结果

13. **帧 0 接触锁定（`lcL`/`lcR`）**：第 0 帧优化后，记录每对接触顶点（人体-物体）的相对位移 `rel_disp`；后续帧维持该位移不变——`||cur_disp - rel_disp||`，权重极大（`w=100`），形成刚性约束

14. **接触时序一致性（`cTmpL`/`cTmpR`）**：将接触顶点变换到物体标准空间（消除全局运动），要求帧间接触位置一致

**冻结下半身**：`--freeze-global-and-lower` 选项使用掩码将下半身关节的梯度归零，仅优化上半身+手部。

**手部精修阶段（`hand_refine_iters`，约 200 次迭代）：**

冻结全身姿态和物体位姿，仅优化左/右手部姿态 + 腕部关节（body_pose 索引 60:66）：
- **SDF 接触（`rCon`）**：接触顶点 → SDF=0（拉向物体表面）
- **接触覆盖率（`rCov`）**：最大化手-物接触面积
- **SDF 穿透（`rPen`）**：惩罚手部进入物体内部
- **放松 PCA（`rPCA`）**：使用更多 PCA 分量（如 45 vs 主阶段的 12），允许更丰富的手势
- **非接触排斥（`rNC`）**：非接触区域的手部顶点远离物体表面，避免"浮空"干涉

</details>

---

### 阶段二：物理跟踪（`run-tracking.sh`）

```
SMPL-X 参数 + 物体网格/位姿
  → ⑫数据准备（SMPLX→MuJoCo XML + Object→URDF + Motion→JSON）
  → ⑬PPO 强化学习训练（512 并行 IsaacGym 环境）
  → ⑭导出仿真结果
```

#### Step 12：数据准备（`prepare`）

| 项目 | 内容 |
|------|------|
| **脚本** | `mocap_hoi4d/physical_tracking/main.py` 中的 `cmd_prepare()` |
| **功能** | 将感知阶段输出转换为 IsaacGym 仿真所需格式 |
| **核心步骤** | (1) 从 SMPL-X betas 生成 humanoid.xml（MuJoCo 格式）；(2) 将物体 PLY 网格转为 URDF 并估算质量（密度 500 kg/m³）；(3) 将 SMPL-X 关节旋转 + 物体位姿转为 ref_motion JSON；(4) 保存元数据 |
| **代码量** | `main.py` ~1619 行 + `convert_data.py` 269 行 + `ref_motion.py` 380 行 |
| **难度** | ★★★☆☆（中等） |
| **难点** | (1) SMPL-X 关节旋转轴角→四元数转换；(2) 相机坐标系→OpenGL Y-up 坐标系（翻转 Y、Z）；(3) 接触帧检测（基于手腕-物体距离）；(4) 21 个身体关节 + 30 个手部关节的映射 |

<details>
<summary><b>实现流程展开</b></summary>

**`cmd_prepare()` 流程：**

1. **生成 Humanoid XML**：从 SMPL-X 的 betas 参数驱动 body shape，通过外部工具 `Mano2SmplX` 生成带手指关节的 MuJoCo humanoid XML（包含 ~55 个 DOF）
2. **物体网格→URDF**：
   - 加载物体 PLY 网格，计算体积
   - 以密度 500 kg/m³ 估算质量
   - 生成 URDF 文件（单刚体 + 碰撞网格）
3. **运动数据转换**（`convert_data.py`）：
   - **坐标系转换** `cam_to_opengl()`：SMPL-X 的相机坐标系（Z 向前、Y 向下）→ OpenGL Y-up（Y 向上、Z 向后），通过 `C = diag(1, -1, -1)` 实现
   - **关节旋转转换**：轴角→四元数（xyzw 顺序，与 IsaacGym 一致），逐关节处理 21 个身体关节 + 30 个手指关节
   - **物体位姿转换**：4×4 相机坐标系位姿 → OpenGL 坐标系（`R' = C @ R @ C^T, t' = C @ t`）
   - **接触帧检测**：用 SMPL-X 前向传播得到左/右腕关节位置（joints[20], joints[21]），计算到物体中心的距离，< 0.5m 标记为接触帧
4. **输出 JSON**：`{fps, frames: [{joint_name: [tx,ty,tz,qx,qy,qz,qw], ...}, ...]}`

**`ref_motion.py` 前向运动学（FK）计算：**

1. 递归解析 MuJoCo XML 骨骼结构（`<body>` 节点），提取父子关系、局部偏移、默认旋转
2. **FK 正向传播**：
   - 根节点：`orient = skel_rot * local_q`，`pos = rotate(skel_rot, local_p)`
   - 子节点：`orient = parent_orient * skel_rot * local_q`，`pos = parent_pos + rotate(parent_orient, local_offset + skel_trans)`
3. **角速度计算**：相邻帧四元数差 `dq = q[t+1] * conj(q[t])` → exponential map → 乘以 fps → Gaussian 平滑(σ=2)
4. **时间插值查询** `state(motion_id, time)`：
   - 位置：线性插值 `pos = lerp(pos0, pos1, frac)`
   - 朝向：球面线性插值 `orient = slerp(orient0, orient1, frac)`
   - 关节 DOF：SLERP 四元数 → exponential map → 提取对应分量

</details>

#### Step 13：PPO 强化学习训练（`train`）

| 项目 | 内容 |
|------|------|
| **脚本** | `mocap_hoi4d/physical_tracking/main.py` 的 `cmd_train()` + `env.py`（**2342 行**，核心环境） |
| **功能** | 使用 PPO 算法在 512 个并行 IsaacGym 环境中训练运动模仿策略 |
| **核心技术** | NVIDIA IsaacGym（GPU 物理仿真）+ PPO（Actor-Critic）+ 残差策略 |
| **代码量** | `env.py` 2342 行 + `main.py` 训练循环约 340 行 + `models.py` 121 行 + `config.py` 96 行 |
| **网络架构** | Actor: 5 层 MLP (→2048→2048→1024→1024→512→μ/logσ)；Critic: 类似结构 |
| **难度** | ★★★★★（极高） |
| **难点** | 详见下方单独分析 |

**物理跟踪难点详解**：
- **坐标系转换极其复杂**：至少涉及 4 个坐标系（SMPL-X 相机空间、OpenGL Y-up、IsaacGym 仿真空间、根节点局部空间），每个环节需精确转换
- **物理仿真初始化（settle）**：`_run_init_settle()` 约 390 行，是最复杂的单一方法——需在仿真开始时解决人体-物体穿透问题，策略为"物理 settle + 渐进偏差限制"
- **CCD 逆运动学**：`_ccd_ik_finger()` 用循环坐标下降法调整手指 DOF 使指尖贴近物体表面
- **残差动作策略**：PD 目标 = 参考关节位置 + policy 残差 × scale，而非直接输出绝对关节角度
- **多项奖励函数**：朝向跟踪(0.25) + 位置跟踪(0.25) + 手部相对位置(0.15) + 物体跟踪(0.25) + 加速度惩罚(0.10) + 接触维持
- **动态物体控制**：支持动态/运动学双模式，动态模式下通过 PD 参考力+课程衰减（Kp 从高到 0）逐步减少外部辅助力
- **粘附力系统**：弹簧力 F = Kp × (锚点 − 手部位置)，锚点跟随物体变换，帮助维持手-物接触
- **GPU 并行仿真调试困难**：512 个环境在 GPU 上同时运行，NaN/Inf 需诊断和跳过

<details>
<summary><b>实现流程展开</b></summary>

**一、环境创建（`Env.__init__` + `_create_envs()`）**

1. **PhysX 配置**：GPU pipeline、接触偏移 0.01m、弹跳阈值 0.2、最大去穿透速度 5 m/s、位置迭代次数 8
2. **创建 N=512 个并行环境**，每个环境包含：
   - 1 个 SMPL-X Humanoid（~55 DOF，含全身 + 手指关节），使用 PD 位置驱动
   - 1 个物体（动态/运动学模式可选）
3. **GPU 张量包装**：`root_tensor`（根状态）、`link_tensor`（刚体状态）、`joint_tensor`（DOF 状态）、`contact_force_tensor`（接触力）——全部在 GPU 上，支持直接张量操作

**二、物理初始化——穿透解决（`_run_init_settle()`，~390 行）**

由于参考运动可能存在手-物穿透（重建误差），需在仿真开始前消除穿透：

**阶段 A：物理 Settle（N=30 步）**
1. 将 humanoid + 物体设为参考姿态
2. 每步仿真：
   - **重置非手部 DOF**：骨盆/躯干/腿/臂等关节强制重置为参考值（只允许手部自由移动）
   - **PhysX 碰撞求解**：运行一步物理仿真，PhysX 自动解决穿透碰撞
   - **手部 DOF 偏差夹紧**：`max_dev = 0.02 × (step + 1)` 弧度——渐进增长的偏差预算。手指 DOF 被 clamp 在 `[ref - max_dev, ref + max_dev]` 范围内
   - 策略本质：让 PhysX 的碰撞响应推开穿透的手指，但限制偏离幅度，每步只允许多一点偏差
3. 结果缓存：以 `(motion_id, motion_time)` 为 key，缓存手部 DOF 增量，相同初始帧不重复计算

**阶段 B：CCD IK 吸引（5 轮 IK-simulate 循环）**
1. 对每根手指检测是否已与物体接触（contact force > 0.5N）
2. 对**未接触**的手指：
   - 查询指尖到物体表面的最近点（用 trimesh `nearest.on_surface()`）
   - 运行 **CCD 逆运动学**：从指尖向腕部逐关节调整，最小化指尖到目标点的距离，同时 clamp DOF 偏差
3. 提交 IK 结果 → PhysX 再跑一步解决可能的新穿透
4. 重复 5 轮，收敛到手指贴合物体但不穿透的状态

**阶段 C：记录粘附锚点**
- 检测哪些手部链接与物体有接触（接触力 + 距离双条件）
- 将接触点转换到**物体局部坐标系**，记录为锚点
- 仿真期间，弹簧力 `F = Kp × (anchor_world - hand_pos)` 持续拉住手部（`adhesion_kp=200`）

**三、观察空间（`observe()`）**

构建 8 组张量拼接而成：

| 分量 | 说明 |
|------|------|
| `p` | 当前各 link 位置（根节点局部坐标系） |
| `q` | 当前各 link 朝向四元数 |
| `v1` | 当前各 link 线速度 |
| `v2` | 当前各 link 角速度 |
| `p_` | 目标（参考运动）link 位置 |
| `q_` | 目标 link 朝向 |
| `v1_` | 目标 link 线速度 |
| `v2_` | 目标 link 角速度 |

**坐标变换**：所有量先减去根节点位置（投影到地面），再按根节点的 heading 方向旋转对齐 Y 轴，消除全局位置和朝向的影响。

**四、残差动作策略（`apply_actions()`）**

```
PD_target = target_joint_pos + action × action_scale
```

- `target_joint_pos`：当前帧的参考运动关节位置（由 `observe()` 中查询 `ref_motion.state()` 得到）
- `action`：策略网络输出的残差（高斯分布采样）
- `action_scale`：缩放因子（`--action-scale-factor 0.5`），限制残差幅度
- **好处**：action=0 时保持参考姿态，策略只需学习小幅修正，大幅加速收敛

**五、奖励函数（`reward()`）**

| 奖励项 | 权重 | 计算方式 |
|--------|------|----------|
| `r_eo` 朝向跟踪 | 0.25 | `exp(-15 × Σ(angle_error² × orient_weights))` |
| `r_ep` 位置跟踪 | 0.25 | `exp(-15 × Σ(pos_error² × pos_weights))` |
| `r_eh` 手部相对位置 | 0.15 | 手指相对于腕部的位置误差（在腕部局部坐标系中），靠近物体时渐变为手-物相对位置误差 |
| `r_obj` 物体跟踪 | 0.25 | `0.5 × exp(-10 × obj_pos_error) + 0.5 × exp(-10 × obj_orient_error)` |
| 加速度惩罚 | 0.10 | `exp(-fps² × Σ(acc² × acc_weights))`，惩罚关键关节（踝、肩、肘、腕）的加速度 |
| 速度跟踪 | 0.10 | `exp(-5 × Σ(vel_error² × pos_weights))` |
| 接触维持 | 0.20 | 初始化时记录的手-物接触比例的维持率 |

**手部奖励的渐变机制**：当手部距离物体较远（> 0.5m）时使用腕部-指尖相对位置误差；接近物体（< 0.5m）时渐变为手-物相对位置误差（在物体局部坐标系中），鼓励精确的手-物空间关系。

**六、终止条件（`termination_check()`）**

- 非地面链接与地面接触（高度 < 0.2m 且有接触力）
- 物体漂移超过阈值
- 手部误差过大（> 0.5）且手部靠近物体
- 全身朝向/位置奖励过低（`r_eo < 0.001` 或 `r_ep < 0.05`）

**七、PPO 训练循环（`cmd_train()`）**

- **超参数**：Actor LR=5e-6, Critic LR=1e-4, Horizon=8, GAE λ=0.95, γ=0.95, ε_clip=0.2, 梯度裁剪 1.0
- **Mini-batch**：每 horizon 采样后分为 mini-batch(256)，优化 5 个 epoch
- **NaN 诊断**：检测 loss 中的 NaN/Inf，跳过该 mini-batch 并报告
- **物体参考力课程**：Kp 从起始值线性衰减到 0（如 epoch 0→3000），逐步减少对物体的外部辅助力，迫使策略学会通过手-物接触间接控制物体
- **动态物体 PD 力**：`F = Kp × (ref_pos - cur_pos) + Kd × (ref_vel - cur_vel)`，旋转使用 exponential map 误差

**八、结果导出（`cmd_export()`）**

将仿真结果转换回 SMPL-X 格式：
- 从 IsaacGym 导出每帧的根位姿（7 维：位置+四元数）+ 逐关节 DOF 值
- DOF 值（exponential map）→ 四元数 → 轴角
- OpenGL Y-up → 相机坐标系（`C = diag(1, -1, -1)` 翻转回去）
- 保存为 `smpl_params_tracked.npz`

</details>

---

## 三、核心外部模型/工具依赖

| 模型/工具 | 用途 | 来源 |
|-----------|------|------|
| SAM 3 | 视频级语义分割（生成掩码） | Meta |
| MoGe 2 | 单目深度估计 | Tsinghua (Ruicheng) |
| SAM 3D Body | 单帧人体 3D 网格重建 | 内部 |
| SAM 3D Objects | 单帧物体 3D 网格重建 | 内部 |
| SMPL-X | 参数化人体模型 | MPI |
| FoundationPose | 物体 6DoF 位姿估计与追踪 | NVIDIA |
| HaMeR | 手部网格恢复 + MANO 参数 | — |
| Detectron2 ViTDet | 人体检测 | Meta |
| ViTPose | 人体关键点检测 | — |
| MANO | 参数化手部模型 | MPI |
| IsaacGym | GPU 并行物理仿真 | NVIDIA |

---

## 四、难度总结

| 步骤 | 代码量 | 难度 | 类型 | 说明 |
|------|--------|------|------|------|
| ① 掩码分割 | ~557 行 | ★★★☆☆ | 调用现有模型 | 主要是 SAM 3 封装和多目标管理 |
| ② 深度估计 | ~211 行 | ★★☆☆☆ | 调用现有模型 | MoGe 2 的轻量封装 |
| ③ 人体3D重建 | ~310 行 | ★★☆☆☆ | 调用现有模型 | SAM 3D Body 的封装 |
| ④ MHR→SMPL拟合 | ~2116 行 | ★★☆☆☆ | 摘抄官方代码 | 直接摘抄 MHR 官方实现，仅做少量适配 |
| ⑤ 深度对齐+平滑 | ~1167 行 | ★★★★☆ | 自研优化 | 多损失项组合，SO(3) 旋转平滑 |
| ⑥ 物体3D重建 | ~221 行 | ★★★☆☆ | 调用现有模型 | SAM 3D Objects + 坐标系变换 |
| ⑦ 网格居中 | ~67 行 | ★☆☆☆☆ | 简单工具 | 无算法难度 |
| ⑧ 物体位姿追踪 | ~311 行 Bash + ~547 行 Python | ★★★☆☆ | 调用现有模型 + 编排 | FoundationPose Docker 编排 + 自动缩放 + 平滑 |
| ⑨ 手部关键点 | ~914 行 | ★★★★☆ | 多模型级联 | 4 个模型级联 + 左右手分配 + 坐标转换 |
| ⑩ 接触区域预测 | 人工标注 | ★★☆☆☆ | 人工标注（待自动化） | 缺乏泛化的第三方工具，当前人工在网格上涂色标注 |
| ⑪ 接触联合优化 | ~1780 行核心 + ~80KB 辅助 | ★★★★★ | 自研优化 | 20+ 损失项，SDF，两阶段优化，最复杂的步骤 |
| ⑫ 物理跟踪准备 | ~269 + 380 行 | ★★★☆☆ | 数据转换 | 坐标系转换 + 关节映射 |
| ⑬ PPO 物理跟踪 | ~2342 + 1619 + 121 行 | ★★★★★ | 自研 RL + 物理仿真 | 最大代码量，4 种坐标系，物理初始化/奖励设计 |

### 整体难度分布

- **调用现有模型/代码（低-中难度）**：Step 1、2、3、4、6、7、8 —— 主要工作是模型封装、官方代码适配、输入输出格式对接、坐标系转换
- **人工标注（待自动化）**：Step 10 —— 接触区域标注，当前因缺乏泛化的预测工具而需人工介入
- **自研优化/算法（高-极高难度）**：Step 5、9、11、13 —— 涉及多阶段优化、复杂损失函数设计、物理仿真、强化学习
- **全流水线的最大难点**：
  1. **接触感知联合优化**（Step 11）：20+ 损失项的平衡、SDF 穿透防止、手部 PCA 先验、帧间接触锁定
  2. **物理跟踪**（Step 13）：IsaacGym GPU 仿真的复杂性、坐标系转换、物理初始化穿透解决、奖励函数设计
  3. **深度对齐+时序平滑**（Step 5）：多损失项组合、SO(3) 旋转平滑、全参数优化策略

### 当前状态

- **感知重建阶段**：基本可运行，各步骤已串通
- **物理跟踪阶段**：尚未得到满意结果——Isaac Gym 中的物理模仿尚需进一步调试，特别是手-物交互的稳定性、动态物体控制的课程策略、以及初始化穿透解决等问题
