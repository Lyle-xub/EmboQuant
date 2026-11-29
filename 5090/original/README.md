# QMQ · 原始 RTX 5090 运行路径

本目录提供 π0.5、GR00T N1.7-3B LIBERO 和 CogACT Base 的原始调度、CUDA 源码、已编译运行库和冻结请求。精度、动作后处理与残差复用沿用 Xubo RTX 5090 归档。MoBiQuant QG128 位面的原有 NVFP4、FP8 和 A16 分支保持各自计算路径。

**实时 router 仅供参考，后续需要替换。** 它是从当前 GPU 激活取特征的小型启发式参考实现。基准提供归档配对调度和实时未锁定分派两种口径。

## 在 Xubo 上运行

使用 Linux x86-64、物理 RTX 5090（GPU 索引 0）、CUDA 12.8、Python 3.11 以上，保留 Xubo 已安装的 PyTorch `2.8.0+cu128` 模型环境。在仓库根目录运行，输出目录由命令创建。三个模型依序走原有的两把 GPU 锁。

```bash
python3 5090/original/run.py --campaign latency --router archived \
  --output "$HOME/qmq-runs/5090-archived-01"

python3 5090/original/run.py --campaign latency --router live \
  --output "$HOME/qmq-runs/5090-live-01"

python3 5090/original/run.py --campaign original \
  --output "$HOME/qmq-runs/5090-libero-original-01"

python3 5090/original/run.py --campaign floor4 \
  --output "$HOME/qmq-runs/5090-libero-floor4-01"
```

`--model pi05|groot|cogact` 运行单个模型。`--stage-only` 校验 SHA-256 并生成运行计划，可用于检查目录和入口。`--extension` 接受含 `prepare(*, campaign, model, run, source, launcher, env)` 的 Python 文件，可替换这次尝试中的调度或后端。运行参数和入口存入 `run-plan.json`。

- `latency --router archived` 跑八条冻结观测各三轮，D1 开两级复用，D2 关复用。两臂执行真实 GPU 打分和 CUDA Graph 锁定分支。输出 `run/latency-summary.csv`、`run/latency-summary.json` 和每个模型的逐次样本、动作与 GPU 分派核验。
- `latency --router live` 增加 D2 的 24 次未锁定计时。GPU scorer 的输出驱动实际 CUDA 分支。π0.5 核对 55 个选择和动作分支标记。GR00T 与 CogACT 分别在实际计时的 Graph 中核对 48 和 93 个执行标记。GPU 标记计入延迟，标记读回和校验在计时窗外。输出 `live-router-samples.json`，并在汇总 CSV/JSON 中标为 `unforced live CUDA dispatch with device markers`。D2 保持全步计算，D1 的配对测量仍使用归档路线。
- `original`、`floor4` 复跑两组 LIBERO-10 闭环协议。任务 0 与 9 各从五个官方初始状态开始，单回合最多 520 个控制步。π0.5 的 D2 为逐查询未锁定路由，D1 对应查询锁定其分派。GR00T 和 CogACT 的闭环两臂保留原实验的 exact-v8 锁定路线。floor4 只提高 VLM 的适用 W2 投影下限，动作分支沿用原协议。

### 外部模型与环境

当前运行入口针对 Xubo 原环境。准备相同检查点、MoBiQuant 权重导出、模型前端和 LIBERO 资产。检查点、tokenizer 和模型运行环境从现有磁盘读取。

| 输入 | Xubo 位置 |
| --- | --- |
| 路径定义和环境激活 | `$HOME/Code/docs/operations/paths.sh` 和 `$VLA_SHARED_ROOT/humming_lab/activate.sh` |
| π0.5、GR00T、CogACT Python | `$VLA_SHARED_ROOT/routing_lab/env/bin/python`、`$VLA_SHARED_ROOT/models_native/grenv/bin/python`、`$VLA_SHARED_ROOT/models_native/cogenv/bin/python` |
| 匹配前端、量化配置、π0.5 检查点及 tokenizer | `$VLA_CURRENT_ROOT/west-a16-matched-side-20261128` |
| GR00T、CogACT 冻结前端依赖 | `$VLA_CURRENT_ROOT/original-a16-release-side-20261128/repo/flashrt_a16/full_policy`（[归档版本](https://github.com/Lyle-xub/QMQ/tree/453dbcaeae150cfd709436c28db62359fdfb8af5/flashrt_a16/full_policy)） |
| π0.5 MoBiQuant 权重导出 | `$VLA_ARCHIVE_ROOT/vla_native_kernels_20261126/mobi` |
| GR00T N1.7 LIBERO 检查点 | `$HOME/Code/experiments/Results/comparison-xubo-5090/20261128-v1/checkpoints/groot-libero_10` |
| CogACT Base 检查点及资产 | `$VLA_SHARED_ROOT/models_native/weights/cogact/checkpoints/CogACT-Base.pt` 和 `$VLA_SHARED_ROOT/models_native/assets` |
| π0.5 匹配版 FlashRT Python 导入 | `runtime/20261128-v1/provenance/flashrt-upstream/source-path.txt` 指定的目录 |
| LIBERO Python、EGL 与资产配置 | `/home/xubo/Code/experiments/current/vla_sliceaware_v3_20261127/sim` |

路径定义可参考 Xubo 当前环境。原始模型前端会验证权重、输入和内核快照。需要更换主机时应将匹配实验目录映射到前端期望的位置，再运行自己的测量。

```bash
export VLA_SHARED_ROOT="$HOME/Code/dependencies/mobiquant-vla"
export VLA_CURRENT_ROOT="$HOME/Code/experiments/current"
export VLA_NATIVE_RUNTIME="$HOME/Code/dependencies/native-graph"
export VLA_ARCHIVE_ROOT="$HOME/Code/archive/early-experiments"
export VLA_TOOLS_ROOT="$HOME/Code/dependencies/AnyBCQ"
export VLA_CUDA_HOME="$VLA_TOOLS_ROOT/tools/cuda-12.8"
export VLA_SLICEAWARE_V2_ROOT="$VLA_ARCHIVE_ROOT/vla_sliceaware_v2_20261126"
export VLA_FLASHSLICE_ROOT="$HOME/Code/experiments/ob-presentation-20261128/vla_flashslice_20261127"
```

### 内核与归档验证

`runtime.sha256` 固定归档源文件、CUDA 动态图路由库、NVFP4/FP8/A16 计算库和实验输入。路由源码位于 `runtime/20261129-pi05-dynamic-router/source/router.cu` 和 `runtime/20261129-qg128-router-dispatch/source-confirm/qg128_port_graph.cu`。π0.5 两个闭环入口从独立工作目录编译 Graph cleanup 和 VLM W4 路由补丁。GR00T/CogACT 的 exact-v8 图分派沿用 CUDA Graph 条件节点，D1 保留合法残差复用的来源检查。

修改 router 时可在新目录编译两个参考运行库。`QMQ_NVCC` 与 `QMQ_CXX` 分别指定 CUDA 12.8 编译器和可用的 C++ 编译器。归档延迟复现加载原二进制文件，新的运行库由实验扩展选择。

```bash
QMQ_NVCC="$VLA_CUDA_HOME/bin/nvcc" \
QMQ_CXX="$VLA_TOOLS_ROOT/envs/repro/bin/x86_64-conda-linux-gnu-g++" \
bash 5090/original/build_router.sh "$HOME/qmq-runs/router-build-01"
```

CogACT v3 的历史联合 Kineto 轨迹可能同时包含 CPU 和 GPU 同名标记。启动器在本次运行源码副本中选择 CPU `user_annotation`，与原实验保存后验证一致。

| 档案 | Xubo 归档名 |
| --- | --- |
| 原始闭环 | `20261129-libero-d1d2-task-success-v1` |
| VLM W4 下限闭环 | `20261129-libero-d1d2-vlm-floor4-v1` |
| 匹配冻结观测的延迟 | `20261129-libero-three-model-reuse-v1` |

这些目录位于 `/home/xubo/Code/experiments/Results/comparison-xubo-5090/`。`verification/` 保存另跑的冻结观测复测数据。新运行写入 `--output`，可重复使用相同模型和固定观察来核对延迟。
