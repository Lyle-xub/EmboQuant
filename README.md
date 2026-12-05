# EmboQuant

![EmboQuant Architecture](figures/architecture.jpg)

| 机制 | 实现 |
| --- | --- |
| EmboQuant 渐进位片单库 | `p0` 至 `p3` 共享每个 QG128 组的仿射参数，支持离线融合块级 Walsh-Hadamard 正交旋转（$W' = W H_{16}$，零派生库）。W2 palette 每组额外占 3 字节。 |
| 1. Precision Routing 融合路由 | Norm、AdaLN 或门控激活的融合 producer 算子支持寄存器级 `B=16` FWHT 抑制通道离群值（与硬件 `NVFP4` 16 通道缩放块对齐），并根据 RMS 与 Crest Factor 在 GPU 上选择位宽。 |
| 2–3. Shape-Specialized Slice Kernels 形状特化算子 | 在寄存器与共享内存中解码当前位片，支持 `fc1` 一元激活（`gelu`/`gelu_tanh`）epilogue 融合、交错 `gate_up` 零 shuffle 旋转及末层单 token 精确 Tail 切片。 |
| 4. Hierarchical Computation Reuse 多级计算复用 | 共享多模态 prefix KV。在交替去噪步复用门控前子层特征并保留当前步门控。E 配置增加 VLM 深度复用。闭环模式可在姿态变化小于 2° 时复用 action。 |

## 编译与运行

在 Thor 上准备 CUDA 13、CMake、支持 C++17 的编译器，以及模型所需的 Python 环境（需包含 `pybind11` 和 Python 开发头文件）。以下命令在仓库根目录执行。

```bash
python3 emboquant.py build
python3 emboquant.py list --routers
python3 emboquant.py run thor groot E-D1 --checkpoint /path/to/groot --requests /path/to/manifest.json --output runs/groot-e-d1
```

构建产物为 `build/libemboquant_thor.so` 和 `build/_emboquant_thor*.so`。`run` 和 `bench` 接受 `--checkpoint`、`--requests`、`--tokenizer` 和 `--processor`。`--requests` 指向 LIBERO benchmark 的输入 manifest。`run` 将 `summary.json`、`samples.json` 和 `status.json` 写入指定目录。可用 `run --config` 覆盖模型配置，或用 `bench --arm E` 启用 VLM 深度复用。

运行 A、B 或 C 时，在可访问本仓库、参考实现和 checkpoint 的模型环境中执行。

```python
import emboquant

with emboquant.load_model("/path/to/groot", config="groot_n17", hardware="thor", mode="D1") as model:
    model.set_prompt("Put the mug in the microwave.")
    actions = model.infer({"image": front_rgb, "wrist_image": wrist_rgb, "state": state})
    print(actions.shape, model.route_summary())
```

在模型环境中调用 `load_model` 会在当前进程执行。SDK 从 checkpoint 附近查找模型所需的 tokenizer 或 processor，也可用 `tokenizer=` 或 `processor=` 指定路径。用 `set_prompt()` 设置后续观测共用的 prompt。D 和 E 模式的 `calibration=` 接收 manifest 路径或观测序列。省略校准输入时，首次推理根据首条观测完成校准和 CUDA Graph capture。输入布局相同时，后续推理重放已捕获的 CUDA Graph。

`infer` 和 `predict` 返回解码后的 `(H, D)` NumPy action chunk。对于 LIBERO，π0.5 的输出形状为 `(10, 7)`，GR00T 与 CogACT 为 `(16, 7)`，SmolVLA 为 `(50, 7)`。`infer` 还接受归一化的 GR00T 状态、CogACT 单视角 RGB、SmolVLA 双视角相机观测或 `QueryRecord`。切换任务序列时调用 `model.reset_episode()` 重置复用状态。

| `config` | 模型 |
| --- | --- |
| `pi05` | π0.5 |
| `groot_n17` 或 `groot` | GR00T N1.7 |
| `cogact` | CogACT-Base |
| `smolvla` 或 `smovla` | SmolVLA |

| `mode` | 执行方式 |
| --- | --- |
| `D2`（默认） | Fused Residual-Slice Runtime，完整去噪步骤 |
| `D1` | 启用多模态前缀与交替去噪复用 |
| `D1-CL` | D1 加姿态变化小于 2° 的闭环边界动作复用 |
| `E-D2` | D2 加 VLM 深度复用与软跳层 |
| `E-D1` | D1 加 VLM 深度复用与软跳层 |
| `E-D1-CL` | E-D1 加闭环边界动作复用 |
| `A` | 原生 Eager 基线 |
| `B` | 原生 CUDA Graph 基线 |
| `C` | 上游 FlashRT 16-bit 基线（π0.5、GR00T） |

## 自定义与替换 Router

`router=` 和 `model.set_router()` 接受已注册的名称、配置字典、`PrecisionRouter` 实例或 Python callable。固定和按步路由更新 GPU 缓冲区后继续重放已有 CUDA Graph。需要读取实时激活的 callable 使用 eager 执行。

```python
import emboquant

@emboquant.register_router("anchor_floor")
class AnchorFloor(emboquant.PrecisionRouter):
    requires_activation = False

    def select_bits(self, slot, x=None, *, step=None, anchor=False):
        return 6 if anchor else 4


def activation_router(slot, x=None, *, step=None, anchor=False):
    return 8 if anchor or (x is not None and x.float().square().mean().item() > 1) else 4


with emboquant.load_model("/path/to/groot", config="groot", mode="D1", router="anchor_floor") as model:
    model.set_router(emboquant.FixedBitRouter("w4"))
    model.set_router(activation_router)
```

也可以在 `model_config` 的 JSON 中设置 `router`。例如，使用固定 W4，并在动作锚点提高到 W6。

```json
{
  "router": {"type": "fixed", "bits": 4, "anchor_bits": 6}
}
```

`rms_crest` 支持调整 `quantiles`、`crest_weight`、`score_normalization`、`family_quantile_overrides`、`anchor_step_min_bits` 和按槽位规则。`schedule` 支持 `slot_bits` 和 `step_bits`。CLI 可传 `--router w4`、`--router fixed:6` 或 `--router 模块名:类名`。

## Jetson AGX Thor 延迟与加速比

![EmboQuant 在 Jetson AGX Thor 上的整查询延迟与加速比](figures/thor_latency.png)

每组对同一组 8 条 LIBERO 观测各查询 3 次。端到端延迟从 CPU 输入准备计至 CPU action 解码。柱高为 P50，顶端短线为 P90。加速比分别以原生 Eager（A）和原生 CUDA Graph（B，图中「参考」）的 P50 为分子。Cosine 为相对原生 Eager 的逐查询 action chunk 余弦相似度均值。NVML 显存为进程重放峰值，单位为十进制 GB。`—` 表示归档中缺少对应指标。

| 模型 | 配置 | P50 (ms) | P90 (ms) | Cosine | NVML (GB) | 相对 A | 相对 B |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| π0.5 | 原生 Eager | 286.19 | 290.06 | 1.000000 | — | 1.00× | 0.73× |
| π0.5 | 原生 CUDA Graph | 208.05 | 211.06 | 0.999998 | — | 1.38× | 1.00× |
| π0.5 | 关复用 D2 | 52.59 | 52.98 | 0.995918 | 4.984 | 5.44× | 3.96× |
| π0.5 | 开复用 D1 | 38.95 | 39.29 | 0.995673 | 4.984 | 7.35× | 5.34× |
| π0.5 | 深度复用 E+D1 | 36.71 | 37.03 | 0.991394 | 4.988 | 7.80× | 5.67× |
| GR00T N1.7 | 原生 Eager | 139.74 | 146.88 | 1.000000 | — | 1.00× | 0.81× |
| GR00T N1.7 | 原生 CUDA Graph | 112.65 | 114.07 | 0.999994 | — | 1.24× | 1.00× |
| GR00T N1.7 | 关复用 D2 | 43.62 | 46.13 | 0.995056 | 5.074 | 3.20× | 2.58× |
| GR00T N1.7 | 开复用 D1 | 40.49 | 40.82 | 0.991948 | 5.074 | 3.45× | 2.78× |
| GR00T N1.7 | 深度复用 E+D1 | 38.42 | 40.18 | 0.991880 | 5.072 | 3.64× | 2.93× |
| CogACT-Base | 原生 Eager | 346.54 | 349.97 | 1.000000 | — | 1.00× | 0.71× |
| CogACT-Base | 原生 CUDA Graph | 245.72 | 252.10 | 0.999997 | — | 1.41× | 1.00× |
| CogACT-Base | 关复用 D2 | 65.26 | 69.64 | 0.994624 | 8.807 | 5.31× | 3.77× |
| CogACT-Base | 开复用 D1 | 59.43 | 63.46 | 0.993840 | 8.807 | 5.83× | 4.13× |
| CogACT-Base | 深度复用 E+D1 | 56.16 | 60.18 | 0.990738 | 8.807 | 6.17× | 4.38× |
| SmolVLA | 原生 Eager | 302.83 | 308.11 | 1.000000 | 1.511 | 1.00× | 0.62× |
| SmolVLA | 原生 CUDA Graph | 187.51 | 188.73 | 0.999999 | 1.650 | 1.62× | 1.00× |
| SmolVLA | 关复用 D2 | 26.87 | 26.91 | 0.999375 | 0.982 | 11.27× | 6.98× |
| SmolVLA | 开复用 D1 | 19.26 | 19.45 | 0.996797 | 0.982 | 15.72× | 9.74× |
| SmolVLA | 深度复用 E+D1 | 18.61 | 18.77 | 0.996667 | 0.999 | 16.27× | 10.07× |
