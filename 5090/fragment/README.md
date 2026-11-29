# QMQ Fragment · RTX 5090

W2/W4 使用原版 `fragment_mixed-off` 系列的 SM120 Fragment CUDA ELF。运行前从同一份 MoBiQuant QG128 权重存档准备 Fragment 排布，每档使用同一权重库的位面前缀。激活、组参数和输出使用 BF16，GEMM 使用 FP32 累加。运行时通过 CUDA Driver 加载按 SHA-256 核验的 CUBIN。W6/W8 保留原 FP8 路径。

沿用原 QMQ 调度、两级去噪复用和实时 CUDA router。**实验 router 仅供参考，部署前需要替换。** 冻结输入的配对计时使用同一个路由表，CUDA Graph 仍实时打分并执行分支。闭环运行按所选实验协议使用实时观测，π0.5 的 D2 产生该回合的实际路线。

π0.5 的默认 `joined` 使用历史合并 Gate/Up CUBIN，省去分立 CUBIN 的 BF16 拼接。`historical` 使用原两支 CUBIN，可用于分组消融。视觉 patch 使用已归档的 `K=1152,N=1152` CUBIN，逻辑 `K=588` 补零。SigLIP FFN、动作投影和视觉到语言投影走 Fragment，带尾部的张量按物理形状准备。GR00T 与 CogACT 在原 CUDA Graph 分支内部切换底层投影，复用预准备的 BF16 入口与写回缓冲。

## 运行

在实体 RTX 5090 上使用 [原版说明](../original/README.md)的同一套 Xubo 模型环境、原始检查点和模型依赖。在 QMQ 根目录执行，每次选一个新输出目录。

```bash
python3 5090/original/run.py --model all --campaign latency \
  --extension 5090/fragment/stage.py --output /tmp/qmq-fragment-latency

python3 5090/original/run.py --model all --campaign floor4 \
  --extension 5090/fragment/stage.py --output /tmp/qmq-fragment-floor4
```

`--campaign original` 复用原闭环协议。向延迟命令添加 `--router live` 时，另测无强制路线的 D2，并保留每槽实际分派标记。使用 `QMQ_PI05_FRAGMENT_MODE=historical` 选择分立 Gate/Up，或用 `QMQ_FRAGMENT_LIBRARY` 和 `QMQ_FRAGMENT_CATALOG_OVERRIDE` 指定兼容的 CUDA Driver 加载器和原版 CUBIN 目录。从源码重建目录的命令见 [FlashRT A16](../../flashrt_a16/README.md)。这套 x86_64 Linux 调度针对 RTX 5090，Thor 分开追踪。

π0.5 同进程 D2 比较冻结同一份权重、8 个输入、55 槽路线和原初始化 style，测完 3 轮。`QMQ_FRAGMENT_ROUTE=live` 可解除比较脚本中的路线覆盖。`QMQ_PI05_PAI=1` 启用受 Xubo FlashRT-PAI 启发的 BF16 门控残差与 AdaRMS 融合，并在整模捕获前核对融合与分立算子的输出位模式。这个可选消费者改动独立于 CUBIN 来源。

```bash
archive="$HOME/Code/experiments/Results/comparison-xubo-5090"
bash 5090/fragment/bench_pi05.sh "$archive" "$archive/qmq-fragment-pi05-fresh" joined
python3 5090/fragment/verify_pi05.py \
  "$archive/qmq-fragment-pi05-fresh/arms/pi05/qmq-joined-locked" \
  --output "$archive/qmq-fragment-pi05-fresh/verification.json"
```

## RTX 5090 实测

从 CPU 解码观测到 CPU 动作，单位 ms，P50 每臂 24 条。π0.5 为同进程交错配对，GR00T 与 CogACT 为相同冻结输入和路由的独立复跑。

| 模型 | 调度 | MoBiQuant NVFP4/FP8 | Fragment/FP8 |
|---|---|---:|---:|
| π0.5 | D2 | 16.732 | 20.058 |
| GR00T | D1 | 19.897 | 20.146 |
| GR00T | D2 | 23.876 | 23.581 |
| CogACT | D1 | 32.268 | 35.983 |
| CogACT | D2 | 32.041 | 35.926 |

π0.5 同路线的 CUPTI 重放核对 3,268 次 NVFP4 GEMM 逐次替换为原版 Fragment GEMM。候选查询的 NVFP4 内核数为 0，两臂各记录 440 次实时 GPU 打分和 4,387 次 FP8 投影相关启动。配对延迟中位差 +3.448 ms。动作 MAE 0.01737。 [逐条计时](verification/pi05-joined-5090/samples.csv) · [CUDA 核验](verification/pi05-joined-5090/cupti-summary.json)

GR00T D2 的 P50 下降约 1.2%，CogACT 两臂的 P50 增加约 12%。 [GR00T CUDA 核验](verification/native-5090/groot/provenance/groot-fragment-d2-proof.json) · [CogACT CUDA 核验](verification/native-5090/cogact/provenance/cogact-fragment-d2-proof.json)

这些是开环延迟测量。Fragment 闭环复跑需要上述完整 Xubo LIBERO 环境，提交的开环采样没有测量新的任务成功率。
