# GR00T N1.7 FlashRT NVFP4 · RTX 5090

Xubo RTX 5090 使用 `libero_10` 原 checkpoint、原图的 8 条冻结双相机 LIBERO 请求和相同初始噪声。每个窗口 24 次，动作头运行完整四步。 [原生 Graph 基线](../cuda-graph-only/)

| 实测窗口 | P50（ms） | P10–P90（ms） |
| --- | ---: | ---: |
| FlashRT NVFP4，已解码 CPU 观测到 CPU 动作 | 18.040 | 17.952–18.248 |
| FlashRT NVFP4，已准备 CUDA aux 到 GPU 动作 | 7.725 | 7.704–7.739 |
| 原生 BF16 CUDA Graph，已解码 CPU 观测到 CPU 动作 | 28.247 | 28.223–28.306 |

CPU 到 CPU 的 FlashRT 窗口包括 NVIDIA 输入处理、为当次图像生成 aux、模型执行和物理动作解码。已准备 aux 的窗口用 CUDA event 包住 `infer`，包含 FP8 backbone Graph 和 NVFP4 action Graph。论文的 RTX 5090 结果 **7.67 ms** 使用 GPU `infer(aux)` 边界。 [FlashRT 论文附录 A.2](https://arxiv.org/html/2610.24349v2#A1.SS2)

前端固定 FlashRT `f0653da8` 的 `GrootN17TorchFrontendRtxFP4`。Xubo CUDA 12.8 使用已验证的 FP8 TN 兼容层和归档构建补丁。动作头选择 W4A4 投影，cross-K/V 使用 NVFP4。CUPTI 记录两个 Graph 回放和 1,032 个带 NVFP4 名称的 kernel 事件。切换图像时生成的动作发生变化。 [核验 JSON](validated.json) · [实际运行配置](arms/groot/upstream-fp4-tn/C/config.json)

[CPU 到 CPU 样本](arms/groot/upstream-fp4-tn/C/samples.csv) · [CUDA event 样本](arms/groot/upstream-fp4-tn/C/gpu-infer-aux-samples.json) · [CUDA 轨迹](arms/groot/upstream-fp4-tn/C/graph-trace.json.gz)

## 在 Xubo 复现

使用原有 FlashRT 构建及 `20261129-router-flashrt-w8` 的 FP8 TN 兼容库。运行器共用两把 GPU 锁。`source/` 保留实际执行的 Python 和启动器；调度脚本在新目录生成同一代码改动。

```bash
recipe="$PWD/5090/evidence/flashrt-gr00t-nvfp4"
out=$(mktemp -d)
cp "$recipe/prepare.py" "$out/"
bash "$recipe/dispatch.sh" "$out"
```
