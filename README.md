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

## 延迟

### RTX 5090

![QMQ 在 RTX 5090 上的整查询延迟](https://raw.githubusercontent.com/Lyle-xub/QMQ/5ba4859e35469c161e6f2f876f2859e7a1693c65/5090/evidence/latency-configs/latency.png)

原图沿用发布时的测量。以 CPU 观测输入至 CPU 动作返回为计时边界，柱高和刻线分别表示 P50 与 P90。[图表归档](https://github.com/Lyle-xub/QMQ/tree/5ba4859e35469c161e6f2f876f2859e7a1693c65/5090/evidence/latency-configs)

### Jetson AGX Thor

![QMQ 在 Jetson AGX Thor 上的整查询延迟](Thor/figures/latency.png)

每个模型每组测量 24 次，从 CPU 观测输入计时至 CPU 动作返回。柱高为 P50，刻线为 P90。第二组使用原生模型的实际 CUDA Graph 回放，去噪器由 TorchInductor 编译。D2 采用发布版本，D1 采用已测的残差复用配置。柱上倍数为各模型的 Eager 或 CUDA Graph 参考 P50 除以该柱的 P50。

## 运行

**RTX 5090** 使用 Linux x86-64、CUDA 12.8、Python 3.11+ 和匹配的模型环境。从当前克隆的仓库根目录运行。

```bash
python3 5090/replay.py pi05 --backend nvfp4 --env-file /path/to/5090-env.sh \
  --output "$HOME/qmq-runs/pi05"

python3 5090/replay.py groot --backend fragment --env-file /path/to/5090-env.sh \
  --output "$HOME/qmq-runs/groot"

python3 5090/replay.py cogact-libero --env-file /path/to/5090-env.sh \
  --output "$HOME/qmq-runs/cogact-libero"
```

π0.5 和 GR00T 均可选 `--backend nvfp4` 或 `--backend fragment`。`--router live` 额外执行实时选档测量。运行入口用当前源码组装运行目录，并校验本仓库固定版本的回放输入、配置和运行库。浅克隆首次运行会按需取回这些 Git 对象。

`--env-file` 读取本机的 Bash 环境配置，每项使用 `export 变量名=/实际路径`。已有匹配环境的用户可以传入现成的配置文件，新机器按实际位置配置以下外部资产。

| 模型 | 配置项 |
| --- | --- |
| π0.5 | `CUDA_HOME`、`QMQ_PI05_FLASHRT_ROOT`、`QMQ_PI05_MODEL_ROOT`、`PI05_PLANES_ROOT`。可用 `QMQ_PI05_PYTHON` 指定模型 Python。 |
| GR00T | `VLA_SHARED_ROOT`、`VLA_NATIVE_RUNTIME`、`VLA_SLICEAWARE_V2_ROOT`、`VLA_CUDA_HOME` 或 `CUDA_HOME`、`VLA_GROOT_MATCHED_ROOT`、`VLA_GROOT_MOBIQUANT_SOURCE`、`VLA_GROOT_CHECKPOINT`。模型环境路径不同可设置 `VLA_GROOT_MODEL_ROOT` 和 `VLA_GROOT_PYTHON`。 |
| CogACT-LIBERO | `VLA_SHARED_ROOT`、`VLA_NATIVE_RUNTIME`、`VLA_SLICEAWARE_V2_ROOT`、`VLA_CUDA_HOME`、`VLA_FLASHSLICE_ROOT`、`QMQ_COGACT_WEST_ROOT`、`QMQ_COGACT_LIBERO_BUNDLE`。模型环境位置可用 `QMQ_COGACT_MODELS_ROOT` 和 `QMQ_COGACT_PYTHON` 指定。用 `QMQ_CXX` 或 `VLA_TOOLS_ROOT` 指定兼容编译器。 |

Fragment 需要匹配的 FlashRT Fragment 库和 catalog。可用 `QMQ_FRAGMENT_LIBRARY`、`QMQ_FRAGMENT_CATALOG_OVERRIDE` 指定。用 `--stage-only` 可以检查源码、冻结输入和运行计划，无需 GPU 或外部模型资产。

**Jetson AGX Thor** 使用 SM110a、CUDA 13.0 和匹配的模型环境。`--assets` 指向各模型的外部资源 JSON，所需字段见对应入口的 `--help`。

```bash
python3 Thor/pi05-43ms/replay.py --assets "$HOME/pi05-assets.json" \
  --run "$HOME/qmq-runs/thor-pi05"

python3 Thor/groot-51ms/replay.py --assets "$HOME/groot-assets.json" \
  --work-dir "$HOME/qmq-runs/thor-groot"
```

[5090 源码](5090/) · [CogACT-LIBERO](5090/cogact/libero/) · [Thor 源码](Thor/) · [第三方许可](5090/shared/licenses/)

当前实时路由为实验性实现。延迟结果基于冻结输入的开环回放。
