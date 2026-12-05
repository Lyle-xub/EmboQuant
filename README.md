# EmboQuant

![EmboQuant Architecture](figures/architecture.jpg)

Jetson AGX Thor 上的 VLA 模型量化推理工具，支持 π0.5、GR00T N1.7、CogACT-LIBERO 和 SmolVLA。

## 1. 环境准备

在 Jetson AGX Thor 上准备好：
- CUDA 13、CMake、C++17 编译器
- 对应模型的 Python 环境（需要 `pybind11` 和 Python 开发头文件）

## 2. 配置模型路径

把 [configs/thor.assets.example.json](configs/thor.assets.example.json) 复制到 `~/.config/emboquant/thor.json`，填好本地已有的模型权重路径、输入数据 manifest、Python 解释器和 GPU 锁路径。

如果模型跑在容器里，在对应模型配置里加上启动命令，例如：

```json
"launcher": ["/path/to/runtime/bin/ngc", "pi05"]
```

配好之后，命令行就不用每次手敲路径了；如果想临时覆盖，可以加 `--assets`、`--checkpoint`、`--requests`、`--tokenizer`、`--processor` 或 `--config`。

## 3. 编译与运行

在仓库根目录执行：

```bash
# 编译
python3 emboquant.py build

# 查看可用的精度路由策略
python3 emboquant.py list --routers

# 运行推理 / 测速
python3 emboquant.py run thor groot E-D1
python3 emboquant.py run thor smolvla         # 默认 D2
python3 emboquant.py run thor smolvla A       # 跑原生模型做对比
```

每次运行会输出 `summary.json`、`samples.json`、`status.json`，成功时还会保存 `actions.npy` 方便做精度对比。

> 跑原生基线（`A` / `B` / `C`）时，需要在能访问本仓库、原版代码和模型权重的环境里执行。

### 支持的模型

| 名称（`config`） | 模型 | LIBERO 动作输出形状 |
| --- | --- | --- |
| `pi05` | π0.5 | `(10, 7)` |
| `groot_n17` 或 `groot` | GR00T N1.7 | `(16, 7)` |
| `cogact` | CogACT-LIBERO | `(16, 7)` |
| `smolvla` 或 `smovla` | SmolVLA | `(50, 7)` |

### 运行模式（`mode`）

| 模式 | 说明 |
| --- | --- |
| `D2`（默认） | 量化加速，完整跑完所有去噪步（最稳、精度最高） |
| `D1` | 在 `D2` 基础上复用部分去噪计算（更快，推荐常用） |
| `D1-CL` | 在 `D1` 基础上，姿态变化小于 2° 时直接复用上次动作 |
| `E-D2` | `D2` + 跳过部分 VLM 冗余层 |
| `E-D1` | `D1` + 跳过部分 VLM 冗余层（最快，精度略低一点） |
| `E-D1-CL` | `E-D1` + 闭环动作复用 |
| `A` | 原生 PyTorch 模型（Eager） |
| `B` | 原生 PyTorch 模型（CUDA Graph） |
| `C` | 上游 FlashRT 16-bit（仅 π0.5、GR00T） |

## 4. Python 调用

在对应模型的 Python 环境中使用：

```python
import emboquant

with emboquant.load_model("/path/to/groot", config="groot_n17", hardware="thor", mode="D1") as model:
    model.set_prompt("Put the mug in the microwave.")
    actions = model.infer({"image": front_rgb, "wrist_image": wrist_rgb, "state": state})
    print(actions.shape)
```

说明：
- tokenizer / processor 会自动在权重目录附近查找，也可以手动传 `tokenizer=`、`processor=`。
- 不传 `calibration=` 时，第一次 `infer()` 会自动完成校准和预热，后续推理会明显更快。
- `infer()`（或 `predict()`）返回 `(H, D)` 的 NumPy 动作数组。
- 切换新任务或新回合时，调用 `model.reset_episode()` 清空缓存状态。

## 5. 自定义精度策略（Router，可选）

默认会自动分配每层位宽；如果想手动指定或换自己的策略：

**命令行指定：**

```bash
python3 emboquant.py run thor pi05 D1 --router w4
python3 emboquant.py run thor pi05 D1 --router 模块名:类名
python3 emboquant.py run thor pi05 D1 --router '{"type":"模块名:类名"}'
```

**Python 中指定：**

```python
import emboquant

# 方式一：每次推理前决定位宽（推荐，几乎不拖慢速度）
def my_policy(ctx: emboquant.RouterContext):
    # 2/4/6/8 = 固定位宽；负数或 "-w6" = 最低保底位宽；0 = 用默认自动策略
    return {"step_bits": {0: "-w6"}} if ctx.prev_action is None else 0

router = emboquant.QueryRouter(on_action=my_policy)

with emboquant.load_model(config="groot", mode="D1", router=router) as model:
    model.set_router_context({"task_phase": "grasp"})
    # actions = model.infer(...)

    # 方式二：按每层实时输入动态选位宽（函数内不要调用 .item() 或 .cpu()）
    def layer_policy(slot, x, *, out):
        out.copy_((x[0, :32].abs().mean() > 0.8).to(out.dtype) * -4)

    model.set_router(emboquant.CallableRouter(layer_policy, graph_capturable=True))
```

更多写法和测速脚本见 [scripts/bench_custom_routers.py](scripts/bench_custom_routers.py)（也可以直接通过 `model.route_summary()` 查看实际用到的位宽统计）。

## 6. 实测速度（Jetson AGX Thor）

![EmboQuant 在 Jetson AGX Thor 上的整查询延迟与加速比](figures/thor_latency.png)

在 Thor（`MAXN`）上用 LIBERO 测的端到端延迟（8 条观测各跑 3 次，共 24 次，含前后处理）。`Cosine` 越接近 1 表示输出动作和原生模型越接近；`显存`为推理峰值显存（GB）；SmolVLA 未改动，沿用 `v0.2.0` 归档数据。

| 模型 | 模式 | P50 (ms) | P90 (ms) | Cosine | 显存 (GB) | 相对 A | 相对 B |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| π0.5 | 原生 Eager (A) | 286.19 | 290.06 | 1.000000 | — | 1.00× | 0.73× |
| π0.5 | 原生 Graph (B) | 208.05 | 211.06 | 0.999998 | — | 1.38× | 1.00× |
| π0.5 | D2 | 45.44 | 45.97 | 0.996318 | 4.984 | 6.30× | 4.58× |
| π0.5 | D1 | 35.19 | 35.57 | 0.995931 | 4.984 | 8.13× | 5.91× |
| π0.5 | E-D1 | 33.03 | 33.21 | 0.990530 | 4.986 | 8.67× | 6.30× |
| GR00T N1.7 | 原生 Eager (A) | 139.74 | 146.88 | 1.000000 | — | 1.00× | 0.81× |
| GR00T N1.7 | 原生 Graph (B) | 112.65 | 114.07 | 0.999994 | — | 1.24× | 1.00× |
| GR00T N1.7 | D2 | 41.83 | 42.38 | 0.994998 | 5.072 | 3.34× | 2.69× |
| GR00T N1.7 | D1 | 37.29 | 39.21 | 0.991538 | 5.072 | 3.75× | 3.02× |
| GR00T N1.7 | E-D1 | 37.17 | 37.59 | 0.991524 | 5.072 | 3.76× | 3.03× |
| CogACT-LIBERO | 原生 Eager (A) | 329.02 | 331.35 | 1.000000 | 16.105 | 1.00× | 0.74× |
| CogACT-LIBERO | 原生 Graph (B) | 242.37 | 244.97 | 0.999998 | 19.402 | 1.36× | 1.00× |
| CogACT-LIBERO | D2 | 64.43 | 64.95 | 0.999646 | 8.807 | 5.11× | 3.76× |
| CogACT-LIBERO | D1 | 58.07 | 58.61 | 0.999229 | 8.807 | 5.67× | 4.17× |
| CogACT-LIBERO | E-D1 | 55.42 | 55.64 | 0.997940 | 8.807 | 5.94× | 4.37× |
| SmolVLA | 原生 Eager (A) | 302.83 | 308.11 | 1.000000 | 1.511 | 1.00× | 0.62× |
| SmolVLA | 原生 Graph (B) | 187.51 | 188.73 | 0.999999 | 1.650 | 1.62× | 1.00× |
| SmolVLA | D2 | 26.87 | 26.91 | 0.999375 | 0.982 | 11.27× | 6.98× |
| SmolVLA | D1 | 19.26 | 19.45 | 0.996797 | 0.982 | 15.72× | 9.74× |
| SmolVLA | E-D1 | 18.61 | 18.77 | 0.996667 | 0.999 | 16.27× | 10.07× |
