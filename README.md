# QMQ

QMQ 是面向 VLA 模型的混合精度推理内核。其优化包括激活驱动的内核选派（kernel selection）、基于 CUDA Graph 的调度优化，以及面向投影与后处理的算子融合（kernel fusion）。

## 5090 · Thor

### 核心优化

| 优化 | 简述 |
| --- | --- |
| 内核选派 | 支持 W2／W4／W6／W8 四档精度，并根据张量形状选择适用的内核。 |
| 调度优化 | 通过双槽、双流转码、FP8 预取和 CUDA Graph 重叠数据准备与计算。D1 复用残差，D2 完整计算。 |
| 算子融合 | 融合 Gate／Up、SwiGLU、偏置、残差和归一化，减少内核启动与中间结果读写。 |

### 两种实现

RTX 5090 上的两种实现分别记为 **QMQ-NV** 和 **QMQ-FC**。

| 缩写 | 实现 | 核心计算路径 |
| --- | --- | --- |
| QMQ-NV | NVFP4 | 将 MoBiQuant QG128 位面映射至 NVFP4、FP8 和 A16 内核。 |
| QMQ-FC | Fragment CUBIN | W2／W4 使用 SM120 Fragment CUBIN，采用 BF16 数据接口和 FP32 累加。W6／W8 使用 FP8。 |

## 运行

```python
import qmq

with qmq.load_model(
    "/path/to/GR00T-N1.7-LIBERO",
    framework="torch",
    config="groot_n17",
    hardware="rtx_sm120",
    num_views=2,
    embodiment_tag="libero_sim",
) as model:
    model.set_prompt(prompt, aux=aux)
    actions = model.infer(state_normalized, aux=aux, initial_noise=initial_noise)
```

```bash
python3 qmq.py list
python3 qmq.py run 5090 groot D1-D2 --assets ./5090-env.sh --output ./runs/5090-groot
python3 qmq.py run thor groot D2 --assets ./groot.json --output ./runs/thor-groot
```

| 参数 | 配置 |
| --- | --- |
| `framework` | `torch` |
| `config` | `pi05`、`groot_n17`、`cogact`、`cogact_libero`（5090） |
| `hardware` | `rtx_sm120`、`thor` |
| `num_views` | π0.5、GR00T 为 2，CogACT 为 1 |
| `assets` / `QMQ_ASSETS` | 5090 用 Bash 配置，Thor 用 JSON |

| 对比配置 | 含义 |
| --- | --- |
| `A` | 原生 Eager |
| `B` | 原生 TorchInductor + CUDA Graph |
| `C` | Thor 上游 16-bit |
| `D1` | QMQ 残差复用 |
| `D2` | QMQ 完整去噪 |
| `D1-D2` / `D1-D2-NV` | 5090 Fragment / NVFP4 配对测量 |
| `D2-W2` | Thor 前缀 W2 对照 |
| `REFERENCE` | CogACT-LIBERO 参考 |

## 延迟

### RTX 5090

![QMQ 在 RTX 5090 上的整查询延迟](5090/figures/latency.png)

CogACT 的 Eager、D1、D2 使用 LIBERO 检查点，Graph 参考使用 Base 检查点。

### Jetson AGX Thor

![QMQ 在 Jetson AGX Thor 上的整查询延迟](Thor/figures/latency.png)
