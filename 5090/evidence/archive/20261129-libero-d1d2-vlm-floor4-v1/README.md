# Xubo RTX 5090 · VLM 最低 W4 闭环对照

[网页报告](report/index.html) · [逐回合配对 CSV](report/comparison-episodes.csv) · [完整 JSON](report/report.json)

本轮与上一批闭环主设置按模型、任务和初始状态配对。两个任务分别取五个官方初始状态，回合执行最多 520 个动作。每模型沿用本轮原配置的摄像头处理、动作执行间隔、种子、动作去噪方案与复用语义。`provenance/source-protocol.sha256` 固定原配置协议和独立模拟器初检。两臂使用同一 VLM 最低 W4 规则。所有回合通过两把原共享锁在 Xubo 实体 RTX 5090 上运行。

- π0.5 保留两带方案、原 10 动作执行间隔和 55 路打分。GPU 在前 45 个视觉和语言槽位提升 W2 到 W4，并用实际 CUDA 分支内的标记核验。D2 用每次新的闭环观测产生该回合的参考分派，D1 锁定其分派并保留打分。动作位宽由原算法决定。 [π0.5 方法](source/pi05/METHOD.md)
- GR00T 在 40 个 VLM 路由槽核验 W4 下限。原路线的 10 个 W2 槽影响 52 个投影配置。动作头的融合与四步去噪维持 exact-v8。首次尝试将原候选绑定 `[2,4]` 预期为升位后的 `[4,4]`，与实际去重目录 `[4]` 不符，在回合开始前停止。正式 v2 核对规范化绑定、实际分派和打包摘要。 [GR00T 方法](source/groot-v2/README.md)
- CogACT Base 继续使用 Fractal→Panda 零样本控制适配。23 个 VLM W2 槽提升到 W4，同时核对 SigLIP 边界投影。独立调优的原配置和最低 W4 运行有 3/17 个 FP8 形状选择不同候选下标，保留两组原始结果。同进程复测共用同一个已冻结算法缓存和实际 Graph 池，由该次原配置与最低 W4 进入主对照。 [CogACT 方法](source/cogact/README.md)

## Xubo 复跑

各入口会获取原有两把 GPU 锁。复跑可使用新的尝试后缀。

```bash
run=/home/xubo/Code/experiments/Results/comparison-xubo-5090/20261129-libero-d1d2-vlm-floor4-v1
bash "$run/source/pi05/run_pi05_task_success.sh" "$run" closed-loop-reproduce-v1
bash "$run/source/groot-v2/run.sh" "$run" floor4-reproduce-v1 0
bash "$run/source/groot-v2/run.sh" "$run" floor4-reproduce-v1 9
bash "$run/source/cogact-v2/run.sh" "$run" libero-fractal-shared-cache-reproduce-v1
```

在含 NumPy 与 Matplotlib 的环境中可重新生成归档报告。

```bash
python "$run/source/common/report_floor.py" "$run" \
  --attempt cogact=arms/cogact/libero-fractal-shared-cache-v2/floor4 \
  --cogact-same-cache-original arms/cogact/libero-fractal-shared-cache-v2/original
```

`arms/` 保存每回合轨迹、动作、噪声、模型日志和每次查询真实 VLM 分派。`report/` 保存按原配置配对的逐回合数据、成功数、差值和两级复用计数。区间描述这一批固定任务与初始状态中的观察结果。
