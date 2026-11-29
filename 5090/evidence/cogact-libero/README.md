# CogACT-LIBERO 在 RTX 5090 上的整查询延迟

[三模型主图](../latency-configs/) · [运行新方案](../../cogact-libero/) · [混合 D1/D2 逐对计时](paired/libero-v2/timing.csv) · [原生与固定精度参考计时](controls/libero-reference-v1/timing.csv)

| CogACT-LIBERO 配置 | P50 (ms) | P90 (ms) | 相对原生 P50 | 前八步六维动作 MAE，相对原生 |
| --- | ---: | ---: | ---: | ---: |
| 原生 eager，BF16 视觉语言模型、FP32 动作头 | 64.753 | 65.078 | 1.000× | — |
| 固定语言 FP8、原生视觉、BF16 动作头，关复用 | 30.571 | 30.656 | 2.118× | 0.00298 |
| 混合 D2，关复用 | 35.207 | 35.331 | 1.839× | 0.01007 |
| 混合 D1，开复用 | 32.235 | 32.678 | 2.009× | 0.17147 |

在同一进程的 100 对查询中，打开残差复用带来 **1.092×** 的 P50 加速。D1/D2 前八步动作的六维 MAE 为 **0.16716**，夹爪分歧为 **130/800**，分母含五次重复。[原始动作](paired/libero-v2/actions.npz) · [同输入参考对照](report/matched-reference.json)

## 计算路径与实际选档

固定 Llama 的 Q/K/V/O 和 Gate/Up/Down 为 FP8，全部 256 个视觉 token 和任务文本经过 32 个语言层。两种提示分别形成 286 和 287 个位置。CUPTI 每查询记录 128 个语言 E4M3 GEMM、51 次视觉块打分和 10 次动作主干打分。三个视觉语言投影沿用原 W8，动作输入、时间与输出边界沿用原去噪步表。MoBiQuant 权重按本次 checkpoint 重新编码，打分器及校准表沿用 exact-v8。[逐层输入核验](paired/libero-v2/prompt-proof.json) · [权重与内核](paired/libero-v2/hybrid-installation.json) · [CUDA 核验](paired/libero-v2/trace-proof.json)

| 查询中的计数 | W2 | W4 | W6 | W8 |
| --- | ---: | ---: | ---: | ---: |
| D1 视觉块 | 2,126 | 225 | 68 | 2,681 |
| D2 视觉块 | 2,130 | 226 | 67 | 2,677 |
| D1 动作主干选档 | 12 | 3 | 3 | 982 |
| D1 动作主干实算 | 12 | 3 | 3 | 495 |
| D2 动作主干选档并实算 | 15 | 1 | 4 | 980 |

D1 相邻去噪步复用 292 次，同序列跨查询复用 195 次，实际命中均在 W8。D2 执行全部 1,000 个主干步，两级命中均为零。两臂有 102/5,100 个视觉槽和 6/1,000 个动作槽的选档不同。视觉选档相同的 52 对查询中，D1/D2 动作 MAE 仍为 0.16234。同输入重复时也观察到 SigLIP 选档波动，原因待查。[每查询选档及残差来源](paired/libero-v2/events.json) · [重复性核验](report/repeatability.json)

## 复核数据

检查点为 `guanweifan/CogACT-LIBERO`，使用包内 `libero_10_no_noops` 动作统计。四条真实 LIBERO-10 序列来自任务 0、9，各取初态 0、1。在控制步 0、8、16、24、32 冻结图像、状态和噪声，每个查询测五次。计时从已解码的 CPU 图像到同步返回的 16×7 CPU 动作；包含预处理、传输、路由、缓存与输出转换。原生和固定精度参考在另一个进程交错测量，使用相同输入。此次冻结回放测量延迟与动作偏差，未测闭环成功率。[checkpoint 校验](provenance/libero-target-verification.json) · [输入与哈希](inputs/frozen-sequences.json)

在本目录用 `sha256sum -c included.sha256` 核验随附的 40 份原始文件。可用以下命令在新目录重画本次 CogACT 独立报告。三模型主图的生成器和数据说明在[主图目录](../latency-configs/)。

```bash
python source/report/build.py --output /tmp/qmq-cogact-libero-report
```

Xubo 原跑批目录为 `/home/xubo/Code/experiments/Results/comparison-xubo-5090/20261129-cogact-llama-fp8-mobiquant-live-v1/`。首次编译失败的日志和通过的 v2 结果分别保存。[首次尝试](logs/libero-v1.log) · [通过的运行日志](logs/libero-v2.log) · [历史 CogACT-Base 内核与数据](../cogact-reuse-opt/)
