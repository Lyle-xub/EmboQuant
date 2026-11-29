# QMQ

QMQ 是面向 VLA 模型的混合精度推理内核。其优化包括激活驱动的内核选派（kernel selection）、基于 CUDA Graph 的调度优化，以及面向投影与后处理的算子融合（kernel fusion）。

## RTX 5090

### 模型优化

| 模型 | 内核选派 | 调度优化 | 算子融合与数据通路 |
| --- | --- | --- | --- |
| π0.5 | 根据实时激活为 55 个投影槽选择 W2／W4／W6／W8。 | 双槽转码与 CUDA Graph 协同执行；D1 启用两级残差复用，D2 保留完整去噪。 | 低比特投影融合 A4 epilogue；QMQ-FC 合并 Gate／Up，避免额外的 BF16 拼接。 |
| GR00T N1.7 | 对 48 个投影槽进行四档选派。 | 双流双槽与 FP8 预取重叠权重准备和计算，并在 CUDA Graph 内完成分支与复用。 | 采用分带 SwiGLU；A16 DiT 的 QKV 共享输入转换，O／Down 融合转换、偏置、残差与归一化。 |
| CogACT-Base | 对 93 个投影槽进行四档选派，并按形状选择 cuBLASLt FP8 算法。 | 结合向量转码、CUDA Graph 和两级残差复用，减少整查询调度开销。 | 采用分带 SwiGLU；34 行 A16 DiT 融合残差与 LayerNorm。 |
| CogACT-LIBERO | 32 层 Llama 的七类投影固定 FP8，仅对 51 个视觉槽和 10 个动作槽进行动态选派。 | DDIM10 在 CUDA Graph 中执行；D1 复用同精度残差，D2 完整执行十步。 | 采用固定 FP8 语言投影与混合精度 DiT 的混合数据通路，缩小动态分派范围。 |

### 两种实现

为简化表述，两种实现分别记为 **QMQ-NV** 和 **QMQ-FC**。

| 缩写 | 实现 | 核心计算路径 |
| --- | --- | --- |
| QMQ-NV | NVFP4 | 将 MoBiQuant QG128 位面映射至 NVFP4、FP8 和 A16 内核。 |
| QMQ-FC | Fragment CUBIN | W2／W4 使用 SM120 Fragment CUBIN，采用 BF16 数据接口和 FP32 累加；W6／W8 保持 FP8。 |

两者均适用于 π0.5、GR00T N1.7 和 CogACT-Base，并共享内核选派、CUDA Graph 与残差复用机制。CogACT-LIBERO 采用[独立混合精度路径](5090/cogact-libero/)。

## 延迟

![QMQ 在 RTX 5090 上的整查询延迟](5090/evidence/latency-configs/latency.png)

在 NVIDIA GeForce RTX 5090 上，以 CPU 观测输入至 CPU 动作返回为计时边界；柱高和刻线分别表示 P50 与 P90。D1／D2 中，π0.5 和 GR00T 对应 QMQ-FC，CogACT-LIBERO 对应独立混合精度路径。[汇总数据](5090/evidence/latency-configs/summary.json)

## 运行

环境：Linux x86-64、RTX 5090、CUDA 12.8、Python 3.11+，以及匹配的模型环境、检查点和 LIBERO 资产。

```bash
# QMQ-NV
python3 5090/original/run.py --campaign latency --router archived \
  --output "$HOME/qmq-runs/nvfp4"

# QMQ-FC
python3 5090/original/run.py --campaign latency --router archived \
  --extension 5090/fragment/stage.py \
  --output "$HOME/qmq-runs/fragment"

# CogACT-LIBERO
bash 5090/cogact-libero/run.sh hybrid \
  "$HOME/qmq-runs/cogact-libero" --repetitions 5
```

源码：[QMQ-NV](5090/original/) · [QMQ-FC](5090/fragment/) · [CogACT-LIBERO](5090/cogact-libero/) · [实验数据](5090/evidence/) · [第三方许可](5090/licenses/)

当前实时路由为实验性实现。延迟结果基于冻结输入的开环回放，不用于推断闭环任务成功率。
