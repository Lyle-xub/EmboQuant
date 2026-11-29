# CogACT-LIBERO · RTX 5090 复现

此目录复跑真实 `guanweifan/CogACT-LIBERO` 检查点的混合 D1/D2 和两条独立参考。混合方式在 32 层 Llama 的七类线性投影使用固定 E4M3，保留每个提示的完整文本和 256 个视觉 token。51 个视觉槽及 10 个动作槽以 exact-v8 GPU scorer 实时选择 W2/W4/W6/W8。三份未入路由槽的多模态 projector 固定 W8，动作边界沿用归档路径。

D1 两级复用从同序列实际计算的同精度来源取残差。D2 对每个请求计算完整十步。两臂使用同份检查点、校准、冻结观测和 FP32 初始噪声。在明细中保存实际档位、来源、动作和整查询延迟，另以 CUPTI 核验 128 次固定 Llama E4M3 GEMM、实时路由和实际 DiT 计算数量。这里复跑冻结序列的推理，不用于推断闭环任务完成率。

## CPU 复现检查

在仓库根目录运行。

```bash
python3 5090/cogact-libero/smoke.py
bash 5090/cogact-libero/run.sh hybrid "$HOME/qmq-runs/cogact-libero-stage-01" --stage-only
```

CPU 检查校验源码和原有运行库 SHA-256、Python 语法、冻结输入整体及逐帧 SHA-256、图像/状态/噪声形状和四条 H8 有序序列，不初始化模型或 CUDA。

## 在 Xubo 上复跑

沿用 `5090/original` 的 Xubo 环境。需要 `$HOME/Code/docs/operations/paths.sh`、`$VLA_SHARED_ROOT/humming_lab/activate.sh`、`$VLA_SHARED_ROOT/models_native/cogenv`、匹配的 West FlashRT Python 前端、Humming 源、FlashRT 本地策略库及其 Fragment CUBIN catalog，以及 CUDA 12.8、现有兼容 C++ 编译器和物理 5090。`run.sh` 使用仓库内 `original/runtime` 的已校验基础运行库、exact-v8 router 源、校准和 skinny 表，在这次输出目录重新编译混合 router。具体 Xubo 目录见 [原始 5090 环境](../original/README.md#外部模型与环境)。

权重默认在 `$VLA_SHARED_ROOT/models_native/weights/cogact-libero-guanweifan`。设置 `QMQ_COGACT_LIBERO_BUNDLE` 可指定安装目录，并可用 `hf download guanweifan/CogACT-LIBERO --revision a7075237d6fbb8e6c26596e38b7912eaa4276cb3 --local-dir "$QMQ_COGACT_LIBERO_BUNDLE"` 从发布方安装。入口校验发布方 `SHA256SUMS`、权重的 `e8ba4c6d08edc5284727c9650e814e7461265ebdd38fb0a62e1c789fd152c9bd` 及 30,521,308,170 字节大小，再从真实权重生成并逐张量核对 261 组对应的 QG128 canonical 位面。套件动作统计使用 `libero_10_no_noops`。 [发布模型](https://huggingface.co/guanweifan/CogACT-LIBERO/tree/a7075237d6fbb8e6c26596e38b7912eaa4276cb3)

```bash
bash 5090/cogact-libero/run.sh hybrid "$HOME/qmq-runs/cogact-libero-hybrid-01" --repetitions 5
bash 5090/cogact-libero/run.sh reference "$HOME/qmq-runs/cogact-libero-reference-01" --repetitions 5
```

`reference` 在同批输入上配对发布方原生 eager 和此前固定 Llama FP8/BF16 DiT DDIM10 Graph。每条命令使用原两把共享 GPU 锁和新的输出目录，输出 `results/timing.csv`、`actions.npz`、`status.json`。混合模式还保存逐步 `events.json`、`prompt-proof.json`、权重来源和 `graph-trace.json.gz`。`logs/` 保留编译、锁、配置和进程退出状态。首次 CUDA Graph 捕获及预热在计时区间之外。

## 冻结输入和校准来源

[输入](../evidence/cogact-libero/inputs/) 是 Xubo 从 LIBERO-10 任务 0 和 9 的四段已执行 Panda 控制轨迹重放得到的模拟器帧、状态、提示和噪声。每段从官方初态执行 10 步静置，每隔 8 步取一帧，保留 5 个不同观测。原始和旋转 RGB 哈希、实际控制步、初态和噪声来源记录在配套 JSON。该输入来自本地模拟器渲染。 [LIBERO 及许可](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/master/LICENSE)

重放沿用归档 exact-v8 CogACT-Base 的阈值表和 MLP 权重，包括在新 LIBERO 检查点上执行的 51 个视觉槽和 10 个动作槽。它复现的是实际测量版本。路由阈值并未针对新检查点重新校准。 [本次证据](../evidence/cogact-libero/)

## 入口验证

干净的 `git archive HEAD` 加入本复现目录和冻结输入后通过了 CPU smoke。Xubo 另用独立目录和双锁完成 3 轮、60 对入口检查，退出码为 0，实际 CUDA Graph 和 CUPTI 检查也通过。60 对仅用于发布验证，主报告使用独立归档的 100 对。 [精简验证凭据](verification.json)
