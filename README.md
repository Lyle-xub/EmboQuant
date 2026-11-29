# QMQ

QMQ 整理了三个 VLA 模型的实时精度调度、CUDA kernel 和 RTX 5090 复现数据。

| 平台 | 入口 |
| --- | --- |
| RTX 5090 · SM120 | [5090](5090/) · [四组延迟对照](5090/evidence/latency-configs/) · [实验数据](5090/evidence/index.html) |
| Jetson AGX Thor · SM110a | [thor](thor/) |

RTX 5090 提供 MoBiQuant → NVFP4 与 Fragment CUBIN 两套路径。实时 GPU router 仅供参考，后续需要替换。
