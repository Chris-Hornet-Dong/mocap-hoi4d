# 需求描述
* 输入：`mocap_hoi4d/tools/contact_opt` 输出的 SMPLX 参数、物体Mesh、物体位姿。
* 输出：经过物理模拟器（例如 IsaacGym）模拟、跟踪后，优化的 SMPLX 参数、物体位姿。

# 参考资料：
* IsaacGym
    * [IsaacGym 文档](https://docs.robotsfan.com/isaacgym/index.html)
    * [IsaacGym 本地代码](~/work/software/isaacgym/python)
    * [IsaacGymEnvs 本地代码](~/work/software/IsaacGymEnvs)
* 可参考的类似的 physical_tracking 项目：
    * [本地目录](~/work/Projects/hoifhli_release/physics_tracking)

# 可能需要注意的地方
* python 环境使用：~/work/envs/isaacgym
* 将 SMPLX 的人体 Mesh 转成 IsaacGym 中的 Humanoid 对象。在 ~/work/Projects/hoifhli_release/physics_tracking 中可能有可用参考。
* 将物体 Mesh 导入 IsaacGym 中。
* 将 SMPLX 参数、物体位姿准备成 IsaacGym 的输入格式。
* 在 IsaacGym 中进行物理模拟，尽可能地模拟出人体和物体的交互。让人体、物体能大致跟随原始输入的运动轨迹。
* 最终需要把 IsaacGym 仿真的结果再转成与原始输入相同的格式。
