# QMQ · RTX 5090 原生 CUDA Graph 复测

关闭 `torch.compile`，用 Xubo 实体 RTX 5090 回放原生模型的 CUDA Graph。沿用原图的 8 条冻结 LIBERO 请求，每条测 3 次。计时从已解码的 CPU 观测到 CPU 动作返回。加载、预热、Graph 捕获及 CUDA 取证在计时窗口外。 [原图与配置表](../latency-configs/)

| 模型与精度 | 原图 Eager P50（ms） | 纯 Graph P50（ms） | 纯 Graph P90（ms） | 原图 `torch.compile` + Graph P50（ms） |
| --- | ---: | ---: | ---: | ---: |
| π0.5，原生 BF16/FP32 混合精度 | 96.693 | 63.646 | 63.721 | 53.785 |
| GR00T N1.7，BF16 | 43.778 | 28.247 | 28.306 | 28.895 |
| CogACT Base，FP32 DiT | 64.137 | 57.227 | 57.346 | — |
| CogACT Base，BF16 DiT | — | 50.575 | 50.779 | 49.592 |

前两模型沿用原生 Eager 的精度。CogACT 的原图两组使用不同的 DiT 精度，因此复测了 FP32 和 BF16 两档。CogACT FP32 的同进程 Eager P50 为 64.240 ms。GR00T 的 28.247 和 28.895 ms 来自独立轮次。

π0.5 捕获 OpenPI 前缀和十步去噪。第一次捕获遇到从主机创建的动作掩码，复测用设备运算生成等值掩码。GR00T 捕获 Qwen 视觉和语言主干，以及四步动作去噪。CogACT 捕获视觉、语言和十步 CFG/DDIM。三模型在匹配原生 Eager 精度的 24 个请求上，返回动作逐位一致。四档纯 Graph 取证均观察到 `cudaGraphLaunch`，计时查询每次回放一张 Graph。 [核验 JSON](verification.json) · [首次 π0.5 捕获日志](raw/pi05/first-capture-failure.log)

[汇总 CSV](summary.csv) · [汇总 JSON](summary.json) · [原始样本与 CUDA 轨迹](raw/)

## 复现

在仓库根目录生成汇总。

```bash
python3 5090/evidence/cuda-graph-only/summarize.py
```

在 Xubo 现有 [模型环境](../../original/README.md) 上复测时，从仓库根目录启动。以下每个目录均为新运行，三个入口共用原测试的两把 GPU 锁。

```bash
base="$HOME/Code/experiments/Results/comparison-xubo-5090"
source_dir="$PWD/5090/evidence/cuda-graph-only/source"
out=$(mktemp -d)
inputs="$base/20261129-libero-three-model-reuse-v1/inputs"

bash "$source_dir/pi05/run_pi05.sh" "$out/pi05" "$base"

mkdir -p "$out/groot/arms/groot" "$out/cogact"
ln -s "$inputs" "$out/groot/inputs"
ln -s "$base/20261128-v1/checkpoints" "$out/groot/checkpoints"
bash "$source_dir/groot/groot_run.sh" "$out/groot" G graph-only

ln -s "$inputs" "$out/cogact/inputs"
cp -a "$source_dir/cogact" "$out/cogact/source"
bash "$out/cogact/source/dispatch.sh" "$out/cogact"
```
