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

with qmq.load_model(config="groot_n17", hardware="rtx_sm120", mode="D2-FC") as model:
    model.set_prompt(prompt, aux=aux)
    actions = model.infer(state_normalized, aux=aux, initial_noise=initial_noise)
```

```bash
python3 qmq.py list
python3 qmq.py run 5090 groot D1-NV --output ./runs/5090-groot
python3 qmq.py run thor groot D2 --output ./runs/thor-groot
```

| 对比模式 | RTX 5090 | Thor |
| --- | --- | --- |
| 原生模型 | `A` | `A` |
| 原生模型 + CUDA Graph | `B` | `B` |
| 上游 FlashRT 16-bit（π0.5、GR00T） | `C` | `C` |
| QMQ 开启复用 | `D1-FC`、`D1-NV` | `D1` |
| QMQ 关闭复用 | `D2-FC`、`D2-NV` | `D2` |

| 参数 | 配置 |
| --- | --- |
| `config` | `pi05`、`groot_n17`、`cogact` |
| `hardware` | `rtx_sm120`、`thor` |
| 默认 `mode` | 5090 为 `D2-FC`，Thor 为 `D2` |
| `assets` / `--assets` | 默认 `~/.config/qmq/5090.json` 或 `~/.config/qmq/thor.json` |
| 模式表 | Python 和命令行共用 `qmq/presets.json` |
| 资产 JSON | `models` 保存各模型的资产路径，可选 `env` 设置运行环境 |
| 5090 π0.5 D1 | 非冻结输入需提供 55 槽 `route` |

## 延迟

下图为配置整理前的历史实测，柱高表示 P50，刻线表示 P90。

### RTX 5090

![QMQ 在 RTX 5090 上的整查询延迟](5090/figures/latency.png)

CogACT 的 Eager、D1、D2 使用 LIBERO 检查点，CUDA Graph 参考使用 Base 检查点。

### Jetson AGX Thor

![QMQ 在 Jetson AGX Thor 上的整查询延迟](Thor/figures/latency.png)
