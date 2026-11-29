# QMQ

QMQ 是面向 VLA 模型的混合精度推理内核。其优化包括激活驱动的内核选派（kernel selection）、基于 CUDA Graph 的调度优化，以及面向投影与后处理的算子融合（kernel fusion）。

## Jetson AGX Thor

环境要求为 Jetson AGX Thor（SM110a）、CUDA 13.0 和对应的模型推理环境。共享源码位于 `Thor/core/`，各模型入口通过 `--assets` 读取外部资源路径。

```bash
python3 Thor/pi05-43ms/replay.py --help
python3 Thor/groot-51ms/replay.py --help
python3 Thor/cogact-82ms/replay.py --help
```

## RTX 5090

### 核心优化

| 优化 | 简述 |
| --- | --- |
| 内核选派 | 支持 W2／W4／W6／W8 四档精度，并根据张量形状选择最优内核。 |
| 调度优化 | 通过双槽／双流转码、FP8 预取和 CUDA Graph 重叠数据准备与计算；D1 复用残差，D2 完整计算。 |
| 算子融合 | 融合 Gate／Up、SwiGLU、偏置、残差和归一化，减少内核启动与中间结果读写。 |

### 两种实现

两种实现分别记为 **QMQ-NV** 和 **QMQ-FC**，共享上述优化框架。

| 缩写 | 实现 | 核心计算路径 |
| --- | --- | --- |
| QMQ-NV | NVFP4 | 将 MoBiQuant QG128 位面映射至 NVFP4、FP8 和 A16 内核。 |
| QMQ-FC | Fragment CUBIN | W2／W4 使用 SM120 Fragment CUBIN，采用 BF16 数据接口和 FP32 累加；W6／W8 保持 FP8。 |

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
