# EmboQuant

![EmboQuant Architecture](figures/architecture.jpg)

| 机制 | 实现 |
| --- | --- |
| EmboQuant 渐进位片单库 | `p0` 至 `p3` 共享每个 QG128 组的仿射参数，支持离线融合块级 Walsh-Hadamard 正交旋转（$W' = W H_{16}$，零派生库）。W2 palette 每组额外占 3 字节。 |
| 1. Precision Routing 融合路由 | Norm、AdaLN 或门控激活的融合 producer 算子支持 16B 向量化加载/合并 FP4 写回与寄存器级 `B=16` FWHT 抑制通道离群值（与硬件 `NVFP4` 16 通道缩放块对齐），并根据 RMS 与 Crest Factor 在 GPU 上选择位宽。 |
| 2–3. Shape-Specialized Slice Kernels 形状特化算子 | 在寄存器与共享内存中解码当前位片，支持 `fc1` 一元激活（`gelu`/`gelu_tanh`）epilogue 融合、交错 `gate_up` 零 shuffle 旋转、末层单 token 精确 Tail 切片，以及 π0.5 专用 10-split Thor GQA expert attention（`split_kv_thor`）。 |
| 4. Hierarchical Computation Reuse 多级计算复用 | 共享多模态 prefix KV。在交替去噪步复用门控前子层特征并保留当前步门控。E 配置增加 VLM 深度复用。闭环模式可在姿态变化小于 2° 时复用 action。 |

## 编译与运行

在 Thor 上准备 CUDA 13、CMake、支持 C++17 的编译器，以及模型所需的 Python 环境（需包含 `pybind11` 和 Python 开发头文件）。以下命令在仓库根目录执行。

```bash
python3 emboquant.py build
python3 emboquant.py list --routers
python3 emboquant.py run thor groot E-D1
python3 emboquant.py run thor smolvla         # 默认 D2
python3 emboquant.py run thor smolvla A       # 原生 LeRobot
```

将 [Thor 资产模板](configs/thor.assets.example.json) 复制到 `~/.config/emboquant/thor.json`，填入四个模型已有的 checkpoint、输入 manifest、解释器和同一把 GPU 锁。使用容器时，在对应模型条目添加 `"launcher": ["/path/to/runtime/bin/ngc", "pi05"]`（按模型替换名称）。宿主机命令会选择配置的模型环境，不必传路径参数或复制权重。也可用 `--assets`、`--checkpoint`、`--requests`、`--tokenizer` 和 `--processor` 临时覆盖。

推理使用 `build/libemboquant_thor.so` 的 C ABI v6，不依赖与当前 Python 次版本匹配的 pybind 扩展。`run` 写入 `summary.json`、`samples.json`、`status.json`，成功运行还会保存按样本顺序排列的 `actions.npy`，可用于配对精度评估。可用 `--config` 覆盖模型配置，或用 `bench --arm E` 启用 VLM 深度复用。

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

`router=` 和 `model.set_router()` 接受已注册的名称、配置字典、`PrecisionRouter` 实例或 Python callable。固定、按步和 query 级路由共用已有 CUDA Graph，切换时不重新捕获。

```python
import emboquant

def action_boundary(ctx: emboquant.RouterContext):
    return {"step_bits": {0: "-w6"}} if ctx.prev_action is None else 0

router = emboquant.QueryRouter(on_action=action_boundary)

def activation_router(slot, x, *, out):
    out.copy_((x[0, :32].abs().mean() > 0.8).to(out.dtype) * -4)

with emboquant.load_model(config="groot", mode="D1", router=router) as model:
    model.set_router_context({"task_phase": "grasp"})
    # 此处调用 model.infer(...)，也可用 aux={"router_context": {...}}。
    model.set_router(emboquant.CallableRouter(activation_router, graph_capturable=True))
```

`QueryRouter(fn)` 在 prefix 之前调用函数或小型 `nn.Module`。`on_action` 在 prefix 执行或命中缓存后、去噪重放前调用。上下文包含 state、上次执行动作和 action chunk、最近 8 次动作及 slot 元数据。额外上下文按 session、`aux`、`QueryRecord.source` 的顺序覆盖。闭环直接复用动作时只记录动作历史，不运行路由回调。

`2/4/6/8` 为精确位宽，负数为校准 `rms_crest` 的下限，`0` 交回分数路由。`base_policy` 可覆盖默认校准策略。支持 CUDA 整数标量、逐 slot/entry 张量和 `slot_bits`、`family_bits`、`step_bits` 等映射。逐 slot 值应用到普通与锚点两套槽位。部分映射从基础路由开始，除非指定 `incremental=True`。`use_stream=True` 以 CUDA event 同步独立 stream，无需等待 CPU。

层内路由用 `requires_activation=True` 和 `graph_capturable=True`，通过 `select_bits_tensor(slot, x, out=..., step=..., anchor=...)` 写入或返回设备整数。回调只执行可捕获的固定形状运算，不使用 `.item()` 或 `.cpu()`。`activation_space="rotated"`（默认）观察实际量化输入，`"raw"` 观察旋转前的归一化或门控激活。默认执行精度下限（`enforce_min_bits=True`）。普通 `CallableRouter(fn)` 保留 eager 行为及无下限的默认值。切换层内可捕获策略时重新捕获，`model.route_summary()` 可查看 `graph_replayed` 和 `capture_count`。

CLI 支持 `--router w4`、`--router 模块名:类名` 或 `--router '{"type":"模块名:类名", ...}'`。模型配置文件也可使用同样的 `"router"` 对象。模块限定的工厂在模型解释器中加载。完整示例与基准见 [bench_custom_routers.py](scripts/bench_custom_routers.py)，例如 `scripts/run_thor.sh pi05 scripts/bench_custom_routers.py pi05 --eager </dev/null`。

## Jetson AGX Thor 延迟与加速比

![EmboQuant 在 Jetson AGX Thor 上的整查询延迟与加速比](figures/thor_latency.png)

每组对同一组 8 条 LIBERO 观测各查询 3 次（24 queries）。端到端延迟从 CPU 输入准备计至 CPU action 解码。柱高为 P50，顶端短线为 P90。加速比分别以原生 Eager（A）和原生 CUDA Graph（B，图中「参考」）的 P50 为分子。Cosine 为相对原生 Eager 的逐查询 action chunk 余弦相似度均值。NVML 显存为进程重放峰值，单位为十进制 GB。`—` 表示归档中缺少对应指标。`v0.3.0` 中 π0.5、GR00T N1.7 与 CogACT-Base 为 `MAXN` 默认 governor 下 20-query 预热后的稳态最高频实测（`gpu-gpc-0 = 1,575 MHz`、`bwmgr` 中位数 `4,266 MHz`）；SmolVLA 专用核未改动，表格沿用 `v0.2.0` 归档延迟（`v0.3.0` 下默认 `3,200 MHz` 复测 `28.23 / 20.40 / 19.97 ms`，余弦 `0.999346 / 0.996754 / 0.996772`，`derived_banks = 0`）。

| 模型 | 配置 | P50 (ms) | P90 (ms) | Cosine | NVML (GB) | 相对 A | 相对 B |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| π0.5 | 原生 Eager | 286.19 | 290.06 | 1.000000 | — | 1.00× | 0.73× |
| π0.5 | 原生 CUDA Graph | 208.05 | 211.06 | 0.999998 | — | 1.38× | 1.00× |
| π0.5 | 关复用 D2 | 45.44 | 45.97 | 0.996318 | 4.984 | 6.30× | 4.58× |
| π0.5 | 开复用 D1 | 35.19 | 35.57 | 0.995931 | 4.984 | 8.13× | 5.91× |
| π0.5 | 深度复用 E+D1 | 33.03 | 33.21 | 0.990530 | 4.986 | 8.67× | 6.30× |
| GR00T N1.7 | 原生 Eager | 139.74 | 146.88 | 1.000000 | — | 1.00× | 0.81× |
| GR00T N1.7 | 原生 CUDA Graph | 112.65 | 114.07 | 0.999994 | — | 1.24× | 1.00× |
| GR00T N1.7 | 关复用 D2 | 41.83 | 42.38 | 0.994998 | 5.072 | 3.34× | 2.69× |
| GR00T N1.7 | 开复用 D1 | 37.29 | 39.21 | 0.991538 | 5.072 | 3.75× | 3.02× |
| GR00T N1.7 | 深度复用 E+D1 | 37.17 | 37.59 | 0.991524 | 5.072 | 3.76× | 3.03× |
| CogACT-Base | 原生 Eager | 346.54 | 349.97 | 1.000000 | — | 1.00× | 0.71× |
| CogACT-Base | 原生 CUDA Graph | 245.72 | 252.10 | 0.999997 | — | 1.41× | 1.00× |
| CogACT-Base | 关复用 D2 | 63.91 | 64.32 | 0.994057 | 8.807 | 5.42× | 3.84× |
| CogACT-Base | 开复用 D1 | 58.22 | 58.45 | 0.993471 | 8.807 | 5.95× | 4.22× |
| CogACT-Base | 深度复用 E+D1 | 54.71 | 55.04 | 0.989241 | 8.807 | 6.33× | 4.49× |
| SmolVLA | 原生 Eager | 302.83 | 308.11 | 1.000000 | 1.511 | 1.00× | 0.62× |
| SmolVLA | 原生 CUDA Graph | 187.51 | 188.73 | 0.999999 | 1.650 | 1.62× | 1.00× |
| SmolVLA | 关复用 D2 | 26.87 | 26.91 | 0.999375 | 0.982 | 11.27× | 6.98× |
| SmolVLA | 开复用 D1 | 19.26 | 19.45 | 0.996797 | 0.982 | 15.72× | 9.74× |
| SmolVLA | 深度复用 E+D1 | 18.61 | 18.77 | 0.996667 | 0.999 | 16.27× | 10.07× |
