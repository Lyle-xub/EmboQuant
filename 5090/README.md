# QMQ · RTX 5090

| 入口 | 用途 |
| --- | --- |
| [MoBiQuant → NVFP4](original/) | 复跑 Xubo 的原调度、冻结输入整查询延迟，以及两组 LIBERO 闭环实验。 |
| [Fragment CUBIN](fragment/) | 将 NVFP4 投影替换为归档 `fragment_mixed-off` 的 SM120 A16 程序。 |
| [数据与核验](evidence/) | 原始 JSON/CSV、闭环报告、冻结输入配对延迟及硬件验证记录。 |
| [四组延迟对照](evidence/latency-configs/) | 三模型的原生 Eager、原生 Graph 参考、QMQ Fragment 关复用和开复用。 |
| [纯 CUDA Graph 复测](evidence/cuda-graph-only/) | 三模型关闭 `torch.compile` 的端到端延迟和 Graph 取证。 |
| [FlashRT GR00T NVFP4](evidence/flashrt-gr00t-nvfp4/) | 同一冻结输入的 CPU 到 CPU 延迟和已准备 aux 的 GPU 延迟。 |
| [CogACT Fragment 复用优化](evidence/cogact-reuse-opt/) | 交错配对测量、CUDA 阶段诊断和已实测的可选缓存。 |
| [工程记录](DECISIONS.md) | 内核选择、Graph 和计时口径。 |

三个模型为 π0.5 LIBERO、GR00T N1.7 LIBERO、CogACT Base。每个实验输出到新目录。模型环境、检查点与仿真资产通过 Xubo 的现有环境提供。

实时 GPU router 仅供参考，部署前需要替换。冻结输入的历史配对数据保留原分派控制。重新测量开启实时分派的请求时，单独报告实际 GPU 位宽和延迟。

随附 FlashRT 与 CUTLASS 的许可文本。 [第三方许可](licenses/)
