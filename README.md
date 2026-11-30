# QMQ

QMQ 是面向 VLA 模型的混合精度推理内核。其优化包括激活驱动的内核选派（kernel selection）、基于 CUDA Graph 的调度优化，以及面向投影与后处理的算子融合（kernel fusion）。

## Python 推理

在 QMQ 检出目录运行。将 `QMQ_ASSETS` 设为平台资产配置，或直接传入 `assets=`。5090 使用 Bash 环境配置，Thor 使用模型资产 JSON。用配置中的模型环境加载权重和 CUDA Graph，每个会话可执行多次推理。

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

GR00T 的 `aux` 是预处理后的模型输入，`infer` 返回归一化动作。发布的模型资产配置使用 `libero_sim`。Thor 用 `hardware="thor"` 和对应的 JSON 资产配置，提示随校准配置载入，可用 `predict(observation, initial_noise=...)` 输入原始 LIBERO 观测并获取解码后的动作。两个平台的 π0.5 会话接收 `image`、`wrist_image`、`state` 字段。CogACT Base 以 `config="cogact"`、`num_views=1` 加载，5090 的 LIBERO 变体使用 `config="cogact_libero"`。

SDK 使用 QMQ 的 D2 路径。5090 可传 `backend="nvfp4"`，默认使用 Fragment 的模型可用 `backend="fragment"` 显式选择。会话保留配置中声明的提示、形状和精度边界。成对测量 D1/D2 使用下方命令行。模型环境中的原生依赖与运行方式参考了 FlashRT 的加载和推理接口。 [FlashRT-PAI 上游接口](https://github.com/flashrt-project/FlashRT#readme)

## 实现

| 优化 | 简述 |
| --- | --- |
| 内核选派 | 支持 W2／W4／W6／W8 四档精度，并根据张量形状选择适用的内核。 |
| 调度优化 | 通过双槽、双流转码、FP8 预取和 CUDA Graph 重叠数据准备与计算。D1 复用残差，D2 完整计算。 |
| 算子融合 | 融合 Gate／Up、SwiGLU、偏置、残差和归一化，减少内核启动与中间结果读写。 |

| 5090 后端 | 实现 | 核心计算路径 |
| --- | --- | --- |
| QMQ-NV | NVFP4 | 将 MoBiQuant QG128 位面映射至 NVFP4、FP8 和 A16 内核。 |
| QMQ-FC | Fragment CUBIN | W2／W4 使用 SM120 Fragment CUBIN，采用 BF16 数据接口和 FP32 累加。W6／W8 使用 FP8。 |

## 延迟

### RTX 5090

![QMQ 在 RTX 5090 上的整查询延迟](5090/figures/latency.png)

π0.5 和 GR00T 使用 QMQ-FC。图中 CogACT 的 Eager、D1 和 D2 使用 CogACT-LIBERO，Graph 参考使用 CogACT-Base。速度比使用相同检查点的测量。 [5090 原始记录](https://github.com/Lyle-xub/QMQ/tree/5ba4859e35469c161e6f2f876f2859e7a1693c65/5090/evidence/latency-configs)

### Jetson AGX Thor

![QMQ 在 Jetson AGX Thor 上的整查询延迟](Thor/figures/latency.png)

## 配置与运行

`list` 显示每个平台和模型的配置。`runnable` 使用仓库内入口，`external` 使用本机已有的参考运行器，`paired` 通过同一命令运行两个方案。`evidence-only` 有历史记录，`unavailable` 指该模型没有对应实现。

```bash
python3 qmq.py list
python3 qmq.py list --platform thor --model pi05 --json
```

| 配置 | 执行方式 |
| --- | --- |
| `A` | 原生未量化模型 Eager |
| `B` | 原生模型的 TorchInductor 与 CUDA Graph 参考 |
| `C` | Thor 的 FlashRT 上游 16-bit 参考 |
| `D2` | QMQ CUDA Graph 完整去噪 |
| `D1` | QMQ CUDA Graph 启用相邻步及同序列跨查询残差复用 |
| `D2-W2` | 前缀的合格 W2 投影使用专用实现，其他档位沿用既有路径 |

**RTX 5090** 使用 Linux x86-64、CUDA 12.8 和匹配的模型环境。`--assets` 传入本机 Bash 环境配置。`D1-D2` 在同一次运行中测量两臂，`D1-D2-NV` 选择 NVFP4 后端。CogACT-LIBERO 使用独立检查点，其 `REFERENCE` 运行原生 Eager 与固定语言 FP8 参考，`D1-D2` 运行混合实时路由的两臂。

```bash
python3 qmq.py run 5090 pi05 D1-D2 --assets "$HOME/5090-env.sh" \
  --output "$HOME/qmq-runs/pi05-fragment"
python3 qmq.py run 5090 groot D1-D2-NV --assets "$HOME/5090-env.sh" \
  --output "$HOME/qmq-runs/groot-nvfp4"
python3 qmq.py run 5090 cogact-libero D1-D2 --assets "$HOME/5090-env.sh" \
  --output "$HOME/qmq-runs/cogact-libero"
python3 qmq.py run 5090 pi05 B --assets "$HOME/5090-env.sh" \
  --output "$HOME/qmq-runs/pi05-inductor"
```

`--router live` 为 5090 的 π0.5、GR00T 和 CogACT-Base 增加不锁定选档的 D2 测量。`--stage-only` 可核验冻结输入与运行计划。底层入口的 `--help` 列出参数。 [5090 运行入口](5090/replay.py)

**Jetson AGX Thor** 使用 SM110a、CUDA 13.0 和匹配的模型环境。`--assets` 传入模型资源 JSON，包含检查点、冻结请求和外部运行库的路径。发布的 π0.5 D2 使用已验证的前缀 W2 路径和更新的缓存，`D2-W2` 可复现 v4 的原对照。`--stage-only` 核验本仓库的源码和静态配置。

```bash
python3 qmq.py run thor pi05 D2 --assets "$HOME/pi05-assets.json" \
  --output "$HOME/qmq-runs/thor-pi05"
python3 qmq.py run thor groot D2 --assets "$HOME/groot-assets.json" \
  --output "$HOME/qmq-runs/thor-groot"
python3 qmq.py run thor cogact D2 --assets "$HOME/cogact-assets.json" \
  --output "$HOME/qmq-runs/thor-cogact"
```

Thor 原生对照和独立的历史配置从同一资源 JSON 读取各自的参考入口。π0.5 的历史 D1 运行器同时测量该实现的全计算对照，选择 `D1-D2`。 [Thor 参考配置](Thor/reference/README.md)

## 构建

Thor 的 π0.5、GR00T、CogACT 和 5090 的 SM120 投影消费者使用 `Kernal/bindings/` 的 CPython C++ 绑定。模型初始化时链接已有的 CUDA 库，需要 C++17 编译器和对应 Python 的开发头文件。选择外部库和参考环境的方法见相应平台的运行入口。 [公共内核](Kernal/README.md)

5090 发布版 π0.5 和 GR00T 的路由层、融合阶段采用仓库内的固定实现。旧实验配置仍通过原兼容接口运行。

[5090 源码](5090/) · [Thor 源码](Thor/) · [共享内核](Kernal/) · [5090 第三方许可](5090/shared/licenses/) · [Thor 第三方许可](Kernal/licenses/)
