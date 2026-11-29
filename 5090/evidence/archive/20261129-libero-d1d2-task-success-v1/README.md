# Xubo RTX 5090 闭环任务完成率

[报告](report/index.html) · [逐回合数据](report/episodes.csv) · [配对与核验 JSON](report/report.json)

在 Xubo 实体 RTX 5090 上复用上轮的 D1/D2 专用前端、单份 QG128 和既有内核。LIBERO-10 采用任务 0 和 9，各取官方初始状态 0–4。回合内每次推理使用最新模拟观测。每对从同一个已核验的初始和稳定后状态开始，逐查询配对噪声种子。每个回合最多 520 个控制步，成功由 LIBERO `check_success()` 判定。开环延迟轮的冻结帧和动作仅用于锁定旧路径的版本和校准。

- π0.5 两带前端采用固定任务 token，最新图像进入模型，实时本体状态参与 D1 复用门控。每查询消耗 10 个动作。D2 实际计算并记录 GPU 路由，D1 对同一查询编号锁定该路由且保留实时打分。D2 首次成功后继续采集路由，首次成功步仍用于计分。
- GR00T exact-v8 使用 checkpoint 的 LIBERO 状态与动作处理，以及锁定原路线。每查询执行前 8 个动作。两臂均保留实时 GPU 打分和动作分支。
- CogACT Base 使用现成的 Fractal 反归一化与锁定 exact-v8 路由，两臂共享已冻结 FP8 算法缓存。Google Robot 到 LIBERO Panda 的零样本测试应用确定性的物理位置与旋转增量适配，源码、控制器约定、原始输出和裁剪计数一并保留。该结果适用于本次适配。 [CogACT 官方仿真控制](https://github.com/microsoft/CogACT/blob/main/sim_cogact/cogact_policy.py)

所有成功率都基于这一小批固定任务和初始状态。配对差保留逐回合分布，Wilson 95% 区间用于描述观察到的不确定性。

## Xubo 复跑

两个既有 GPU 锁由各模型的启动脚本获取。复跑使用新尝试名。目录下包含完整运行日志、执行动作、每查询噪声与 Graph 记录、实际命中与轨迹。

```bash
run=/home/xubo/Code/experiments/Results/comparison-xubo-5090/20261129-libero-d1d2-task-success-v1
bash "$run/source/pi05/run_pi05_task_success.sh" "$run" closed-loop-reproduce-v1
bash "$run/source/groot/run.sh" "$run" paired-reproduce-v1 0
bash "$run/source/groot/run.sh" "$run" paired-reproduce-v1 9
bash "$run/source/cogact-v2/run.sh" "$run" libero-fractal-zero-shot-reproduce-v1
```

使用含 NumPy 和 Matplotlib 的 Python 环境，由归档下的实际回合生成网页、CSV、JSON、SVG 和 PDF。

```bash
python "$run/source/common/report_success.py" "$run" \
  --pi05-sensitivity arms/pi05/openpi-sensitivity-v1
```

`provenance/protocol.json` 固定配对规则。`provenance/simulator-preflight.json` 保留十个官方状态、稳定后状态和真实双相机渲染核验。首次 preflight 在 LIBERO 尝试重新下载资产时停止。后续版本复用 Xubo 已有资产。

π0.5 补测使用归档 OpenPI 的实际 PIL 图像变换和五动作重规划节奏。主表保留原十动作设置。详细审核和补测命令见 [π0.5 动作接口](source/pi05/OPENPI_ACTION_AUDIT.md)。

CogACT v1 在模型加载前缺少模拟器 `gymnasium` 依赖。v2 从 Xubo 现有模拟器环境加载该依赖，沿用原 CogACT 模型环境。两次尝试的日志都在 `logs/`。
