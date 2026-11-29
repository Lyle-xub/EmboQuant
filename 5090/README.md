# QMQ · RTX 5090

| 入口 | 用途 |
| --- | --- |
| [MoBiQuant → NVFP4](original/) | 复跑 Xubo 的原调度、冻结输入整查询延迟，以及两组 LIBERO 闭环实验。 |
| [Fragment CUBIN](fragment/) | 将 NVFP4 投影替换为归档 `fragment_mixed-off` 的 SM120 A16 程序。 |
| [CogACT-LIBERO 混合推理](cogact-libero/) | Llama 七类投影固定 FP8，视觉与动作主干使用实时 W2/W4/W6/W8 路由，支持开启和关闭两级残差复用。 |
| [数据与核验](evidence/) | 原始 JSON/CSV、闭环报告、冻结输入配对延迟及硬件验证记录。 |
| [整查询延迟对照图](evidence/latency-configs/) | π0.5、GR00T 的历史四组配置，以及 CogACT-LIBERO 的原生、固定精度和两组混合推理实测。 |
| [CogACT-LIBERO 逐查询数据](evidence/cogact-libero/) | 100 对冻结查询的延迟、动作偏差、61 槽实际选档与 CUDA 轨迹。 |
| [纯 CUDA Graph 复测](evidence/cuda-graph-only/) | 三模型关闭 `torch.compile` 的端到端延迟和 Graph 取证。 |
| [FlashRT GR00T NVFP4](evidence/flashrt-gr00t-nvfp4/) | 同一冻结输入的 CPU 到 CPU 延迟和已准备 aux 的 GPU 延迟。 |
| [CogACT Fragment 复用优化](evidence/cogact-reuse-opt/) | 交错配对测量、CUDA 阶段诊断和已实测的可选缓存。 |
| [工程记录](DECISIONS.md) | 内核选择、Graph 和计时口径。 |

原始调度和 Fragment 路径覆盖 π0.5 LIBERO、GR00T N1.7 LIBERO 和 CogACT-Base。CogACT-LIBERO 方案使用独立入口和自己的 checkpoint。每个实验输出到新目录。模型环境、检查点与仿真资产通过 Xubo 的现有环境提供。

实时 GPU router 仅供参考，部署前需要替换。冻结输入的历史配对数据保留原分派控制。重新测量开启实时分派的请求时，单独报告实际 GPU 位宽和延迟。

随附 FlashRT 与 CUTLASS 的许可文本。 [第三方许可](licenses/)
