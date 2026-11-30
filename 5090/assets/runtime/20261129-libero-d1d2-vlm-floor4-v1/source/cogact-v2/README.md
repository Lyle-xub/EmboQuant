# CogACT Base Fractal 零样本 LIBERO 闭环，共用 FP8 缓存的最低 W4 对照

沿用已配对核验的 CogACT Base、单份 QG128、exact-v8 库、首选 IF／三档备用 live GPU router、16 个动作槽及 10 步 DDIM。保留 `fractal20220817_data` 输出反归一化。D1 只复用同精度且真正计算过的残差，每个 episode 重新建立控制器。D2 两级复用关闭。两组由同一进程和同一 `GemmRunner` 执行。FP8 形状算法缓存在预热两个任务的 D2 完整查询后冻结。

复用原先 GPU 审计的候选精度表和各路由节点的打分与分支。原始与最低 W4 路线共用实际 `GemmRunner`、它的 FP8 算法缓存，以及 8 个按输入形状和复用计划预热的 CUDA Graph 可执行体。唯一运行时改动是最低 W4 在每个 episode 把 83 个 VLM 动态槽中原来选中 W2 的 23 槽改选 W4。对应 92 个投影 bank 中 78 个随原 GPU 路由分支选 W4，另 14 个 SigLIP 补齐形状 bank 各有真正执行同一份 QG128 权重的 W2 和 W4 兄弟分支。原始路线仍选原 W2。十个去噪槽的宽度保持 `8,6,6,4,4,2,2,4,6,8`。每次查询保存实际 GPU 宽度、Graph 编号和动作槽。先前各自独立调优的结果另行保留。

此项是未改 CogACT Base checkpoint 的跨本体诊断。原始策略的公开 Google Robot 控制器把平移解释成米制位移，将静态 XYZ 欧拉角转换成旋转向量，并定义 1 为打开夹爪。实验把 Google Robot 的基座轴和 Panda 基座轴对齐，结合 MuJoCo 中实际测得的 Panda 基座到世界旋转，把物理位移和旋转向量分别换算为 Panda OSC 的归一化输入。默认笛卡尔限幅分别为 0.05 m 和 0.5 rad，夹爪指令转换为 −1 打开、+1 闭合。本测试每次执行前 8 个动作，使用 LIBERO 的正常 20 Hz 控制频率，未使用 Google Robot 的动作集成与相对夹爪逻辑。映射保留机器人和视觉分布迁移等限制。运行额外保存模型的原始 Fractal 输出、换算后的物理目标和实际施加的控制，以及每一维的限幅计数。

- [CogACT 官方动作解释与 Google Robot 配置](https://github.com/microsoft/CogACT/blob/main/sim_cogact/cogact_policy.py)
- [源控制器的基座对齐增量定义](https://github.com/simpler-env/ManiSkill2_real2sim/blob/main/mani_skill2_real2sim/agents/controllers/pd_ee_pose.py)
- [目标 OSC 参数和 Panda 夹爪定义](https://github.com/ARISE-Initiative/robosuite/blob/v1.4.0/robosuite/controllers/config/osc_pose.json) · [Panda 夹爪](https://github.com/ARISE-Initiative/robosuite/blob/v1.4.0/robosuite/models/grippers/panda_gripper.py)
- [使用不同 checkpoint 的第三方 CogACT-LIBERO 评测定义，仅参考 8 动作重规划间隔](https://huggingface.co/guanweifan/CogACT-LIBERO)

闭环协议固定为 LIBERO-10 的任务 0 和 9、各 5 个官方初始状态、10 步静置、最长 520 步。成功由 `OffScreenRenderEnv.check_success()` 判定。两组共用每对的初始状态、任务指令和按查询索引派生的噪声种子。控制后观测随轨迹演化。每对核验起始状态、静置后状态和起始图像的 SHA-256 一致，且所有共同查询种子的实际噪声哈希一致。两种处理的 episode 先后次序交替。

在 Xubo 使用现有 Python、CUDA、EGL 资源和两把 GPU 锁。范例的尝试名应为一个新的后缀。

```bash
root=/home/xubo/Code/experiments/Results/comparison-xubo-5090/20261129-libero-d1d2-vlm-floor4-v1
bash "$root/source/cogact-v2/run.sh" "$root" libero-fractal-shared-cache-replay
```
