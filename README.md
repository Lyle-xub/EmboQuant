# QMQ

QMQ 整理了三个 VLA 模型的实时精度调度、CUDA kernel 和 RTX 5090 复现数据。

| 平台 | 入口 |
| --- | --- |
| RTX 5090 · SM120 | [5090](5090/) · [实验数据](5090/evidence/index.html) |
| Jetson AGX Thor · SM110a | [thor](thor/) |

RTX 5090 提供 MoBiQuant → NVFP4 与历史 Fragment CUBIN 两套路径。实时 GPU router 仅供参考，后续需要替换。

## 早期 CUDA kernel 复现

主实现为 **FlashRT 原 A16**。每个物理投影只存一份 QG128 四平面权重，W2、W4、W6、W8 依次取前 1、2、3、4 个平面。矩阵乘使用 BF16 操作数和 FP32 累加。模型运行时可按层或去噪步选择精度。

| 目录 | 内容 |
| --- | --- |
| [flashrt_a16](flashrt_a16/) | 原 A16 的 CUDA 源码、fragment 与 canonical 路径、编译和独立 GPU 核验。 |
| [humming_sliceaware](humming_sliceaware/REPRODUCE.md) | Humming 的 SM120 共享位平面实验，保留同进程标准 Humming 对照。 |
| [vec_lut](vec_lut/README.md) | 原始 FP32 三值 Vec-LUT、同打包格式 Direct CUDA 基线和 AMV-LUT。 |

原 A16 的 FlashRT 整模调度与三个模型的复现入口见 [整模复现](flashrt_a16/full_policy/README.md)。

## 复现范围

在支持 SM120 的 GPU 上，使用原 A16 目录的说明从源码生成设备程序，再执行四档位宽的 eager 和 CUDA Graph 数值核验。Windows 上推荐 WSL2。核验夹具在本地产生，使用 Python 虚拟环境和已有驱动。每个组件都可从独立检出运行。

历史 RTX 5090 和 Thor 的端到端数字来自独立模型、观测和运行环境。完整 VLA 对照还需要对应 checkpoint、真实输入、运行时和实验采样协议。源码核验中的合成矩阵和单层 Graph 结果只覆盖 kernel 行为。

Xubo 的物理 RTX 5090 已从干净检出复现原 A16。全量 310 个 CUDA ELF 与历史文件逐字节一致。精简和全量目录各通过 12 项 fragment 投影检查，另有 80 项 canonical CUDA 检查。 [Xubo 环境、命令及实测记录](flashrt_a16/evidence/20261128-xubo-rtx5090/README.md)
