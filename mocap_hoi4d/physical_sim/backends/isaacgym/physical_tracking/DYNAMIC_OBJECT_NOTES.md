# Dynamic Object 方案讨论笔记

## 背景

物体从 kinematic（每帧强制设为参考位姿）改为 dynamic（由物理引擎驱动），让人物通过接触力间接操作物体跟踪参考轨迹。

## 当前问题

### 1. Reset 时的不稳定性

- `random_init=True` 时，reset 从参考轨迹的随机时间点开始
- 人体和物体都被"传送"到该帧的参考位姿（包括速度）
- **但人体和物体之间没有真实接触力**——只是恰好在同一位置
- 物理引擎接管后，物体可能因重力下落或飞出去
- 策略需要在 1 帧内学会接住物体，极其困难

### 2. 首帧浮空问题

- 如果输入数据的第 0 帧物体处于非稳定状态（如椅子浮空），`random_init=False` 时每次从此帧开始，物体立刻下落

## 候选方案

### 方案 A：物体参考力 + 课程衰减 ⭐ 推荐

给物体施加朝向参考位姿的 PD 弹簧力：

```
F = Kp * (ref_pos - cur_pos) + Kd * (ref_vel - cur_vel)
Torque = Kp_rot * orient_error + Kd_rot * (ref_angvel - cur_angvel)
```

**课程策略**：

| 阶段 | Kp | 效果 |
|------|-----|------|
| epoch 0-2000 | 高 (如 500) | 物体几乎锁定在参考轨迹，策略先学人体动作 |
| epoch 2000-8000 | 线性衰减 → 0 | 物体逐渐被释放，策略学习接触控制 |
| epoch 8000+ | 0 | 物体完全由物理驱动 |

**优点**：
- `random_init=True` 可以继续用，中间帧 reset 不怕掉落
- 训练早期等价于 kinematic 模式，策略先学好人体
- 后期自然过渡到真实物理交互
- Isaac Gym 支持 `apply_rigid_body_force_tensors` 可直接实现

**缺点**：
- 需要调 Kp/Kd 参数和衰减曲线

### 方案 B：接触约束 / 粘附力（Adhesion）

检测手和物体的接触点，在接触建立后施加额外的"粘附力"，防止物体滑脱。

**优点**：
- 最接近真实抓取行为
- 不依赖参考轨迹，适用于更通用的操作场景

**缺点**：
- 实现复杂，需要接触检测 + 约束力计算

### 其他备选（暂不优先）

- **关闭 random_init**：简单但牺牲泛化性
- **Warm-up 窗口**：reset 后前 N 帧 kinematic，然后切换 dynamic，但切换瞬间有不连续性

## 实现计划

优先实现方案 A（物体参考力 + 课程衰减），关键改动点：

1. `env.py` — `_apply_object_ref_force()` 新方法，在 `do_simulation` 的 `gym.simulate` 前调用 `gym.apply_rigid_body_force_tensors()` 给物体施加 PD 力/力矩
2. `env.py` — `__init__()` 中新增 `obj_ref_kp`, `obj_ref_kd` 参数
3. `env.py` — `_create_tensors()` 中创建 `rb_force_tensor`, `rb_torque_tensor` 用于施力
4. `main.py` — 新增 `--obj-ref-kp`, `--obj-ref-kd`, `--obj-ref-decay-start`, `--obj-ref-decay-end` CLI 参数
5. `main.py` — 训练循环中 `_update_obj_ref_kp(epoch)` 线性衰减 Kp/Kd
6. 日志和 TensorBoard 中记录当前 Kp 值

**状态：已实现 ✓**

默认训练配置（`tmp-chair-isaac.sh`）：
- `--obj-ref-kp 500 --obj-ref-kd 50`
- `--obj-ref-decay-start 2000 --obj-ref-decay-end 8000`

方案 B 作为后续优化方向。
