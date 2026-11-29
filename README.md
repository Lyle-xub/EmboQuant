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

![QMQ 在 RTX 5090 上的整查询延迟](https://raw.githubusercontent.com/Lyle-xub/QMQ/5ba4859e35469c161e6f2f876f2859e7a1693c65/5090/evidence/latency-configs/latency.png)

原图沿用发布时的测量。以 CPU 观测输入至 CPU 动作返回为计时边界，柱高和刻线分别表示 P50 与 P90。[图表归档](https://github.com/Lyle-xub/QMQ/tree/5ba4859e35469c161e6f2f876f2859e7a1693c65/5090/evidence/latency-configs)

## 运行

**RTX 5090** 使用 Linux x86-64、CUDA 12.8、Python 3.11+ 和匹配的模型环境。以下命令从仓库根目录执行。归档提供完整的启动器、运行时和冻结输入，模型环境仍由原运行机的 `~/Code/docs/operations/paths.sh` 配置。

```bash
archive="$HOME/qmq-5090-archive"
git worktree add --detach "$archive" 5ba4859e35469c161e6f2f876f2859e7a1693c65

for model in pi05 groot; do
  python3 "$archive/5090/original/run.py" --campaign latency --model "$model" \
    --router archived --output "$HOME/qmq-runs/${model}-nvfp4"

  python3 "$archive/5090/original/run.py" --campaign latency --model "$model" \
    --router archived --extension "$archive/5090/fragment/stage.py" \
    --output "$HOME/qmq-runs/${model}-fragment"
done

bash "$archive/5090/cogact-libero/run.sh" hybrid \
  "$HOME/qmq-runs/cogact-libero" --repetitions 5
```

**Jetson AGX Thor** 使用 SM110a、CUDA 13.0 和匹配的模型环境。`--assets` 指向各模型的外部资源 JSON，所需字段见对应入口的 `--help`。

```bash
python3 Thor/pi05-43ms/replay.py --assets "$HOME/pi05-assets.json" \
  --run "$HOME/qmq-runs/thor-pi05"

python3 Thor/groot-51ms/replay.py --assets "$HOME/groot-assets.json" \
  --work-dir "$HOME/qmq-runs/thor-groot"
```

[5090 源码](5090/) · [CogACT-LIBERO](5090/cogact/libero/) · [Thor 源码](Thor/) · [第三方许可](5090/shared/licenses/)

当前实时路由为实验性实现。延迟结果基于冻结输入的开环回放。
