# QMQ

QMQ 整理了三个 VLA 模型的实时精度调度、CUDA kernel 和 RTX 5090 复现数据。

| 平台 | 入口 |
| --- | --- |
| RTX 5090 · SM120 | [5090](5090/) · [整查询延迟图](5090/evidence/latency-configs/) · [实验数据](5090/evidence/) |
| Jetson AGX Thor · SM110a | [thor](thor/) |

[![RTX 5090 上 π0.5、GR00T 和 CogACT-LIBERO 的整查询延迟](5090/evidence/latency-configs/latency.png)](5090/evidence/latency-configs/)

CogACT-LIBERO 在全部 32 个语言层使用固定 FP8 投影，视觉和动作主干沿用 MoBiQuant 的四档实时路由。100 对冻结查询上，关复用 P50 为 35.207 ms，开复用为 32.235 ms。 [CogACT-LIBERO 运行入口](5090/cogact-libero/) · [动作偏差与逐请求选档](5090/evidence/cogact-libero/)

RTX 5090 也提供原有的 MoBiQuant → NVFP4 和 Fragment CUBIN 路径，包括 CogACT-Base 的内核与复现实验。实时 GPU router 为实验参考实现。 [原始调度](5090/original/) · [Fragment 内核](5090/fragment/)
