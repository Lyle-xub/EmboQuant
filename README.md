# QMQ

QMQ 是面向 VLA 模型的混合精度推理库，支持 RTX 5090 和 Jetson AGX Thor。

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
