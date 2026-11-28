# GPU Vec-LUT：交给 Codex 的完整工程实现任务书

> 版本：v1.0（2026-10-21）  
> 工程名称：`gpu-vec-lut`  
> 最终目标：研究型、可运行、可验证、可基准测试的 NVIDIA CUDA Vec-LUT 三值矩阵乘法实现。  
> 本文件可以直接放在仓库根目录，交给 Codex 逐阶段实现。

## 0. 给 Codex 的总体指令

你是负责实现该项目的 CUDA / PyTorch C++ 扩展工程师。请按本文件**依次完成 P0→P6**，不要只输出设计建议。每一阶段都要落地代码、单元测试、README 和运行命令。优先保证**正确性、可复现性、公平比较**，然后优化性能。没有 NVIDIA GPU 的环境也应写完可编译的代码、CPU 参考实现及测试；GPU 测试必须明确标记为 `SKIPPED / NOT RUN`，**禁止编造性能结果**。如果现有仓库已有文件，先检查并尽量复用，不要破坏用户代码。需要调整计划时，在 `docs/decisions.md` 记录偏离点和原因。

实现的是论文 **Vec-LUT 的 GPU 适配与进一步探索**，并非声称复现作者已经公开的 GPU Kernel。首先实现不改变数学结果的 FP32 路径；INT8 激活与层次累加放在可选优化阶段。GPU 上性能能否超过普通 GEMM 必须通过实测确认。

参考资料：

- Vec-LUT 论文全文：<https://arxiv.org/html/2512.06443>
- 原作者 CPU 实现：<https://github.com/OpenBitSys/vlut.cpp>
- GPU LUT-GEMM 相关实现：<https://github.com/naver-aics/lut-gemm>
- CUDA 内存访问和 Shared Memory 文档：<https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html>

**注意：** 不要把论文中 CPU SIMD 的加速数字作为 GPU 性能承诺；不要将 `vlut.cpp` 的 I1/I2 内存格式和本项目的实验性打包格式直接视为二进制兼容。除非后续专门实现转换模块，否则二者独立。

## 1. 范围、非目标与成功标准

### 1.1 MVP 范围（必须）

- NVIDIA GPU + CUDA + PyTorch 扩展；Ubuntu Linux 和 Windows WSL2 优先。优先支持本机 PyTorch 对应的 CUDA Toolkit，目标架构现代 NVIDIA GPU，不绑定单一 SM 版本。
- **三值权重** `W ∈ {-1,0,+1}^{M×K}`，测试 `g ∈ {3,4,5}`；每 g 个三值权重编码为一个 `uint8` 索引。重点 `g=4,5`。
- **FP32 激活 + FP32 LUT + FP32 累加 + FP32 输出** 为第一条正确性路径；之后增加 FP16/BF16 输入或 FP16 LUT（独立 flag，不能默默降低精度）。
- 用户 API 输入习惯遵循 PyTorch：`X.shape=[N,K]`、`W.shape=[M,K]`、返回 `Y.shape=[N,M]`，语义 `Y = X @ W.T`。
- 可选 per-output-channel scale `alpha.shape=[M]`；若提供，结果为 `Y[:,m] = alpha[m] * (X @ W_ternary.T)[:,m]`。最初不支持 per-K-group scale。
- 至少实现：CPU 正确性参考、打包器、**不使用 LUT 的同格式 packed 直接计算 CUDA 基线**、独立的 LUT 构造/查找原型、融合 Shared Memory 的 Vec-LUT CUDA Kernel、性能基准测试。
- 特殊尺寸：`N<32`、`N%32!=0`、`M%tile!=0`、`K%g!=0` 必须正确；不合法输入清楚报错。

### 1.2 本期非目标

- 不做训练和自动求导；`torch.no_grad()` 推理研究。
- 不做 FP16 原始浮点权重到三值权重的训练或量化算法。打包器只接受已经三值化的 `int8` 权重。
- 不直接移植完整 llama.cpp / ggml / GGUF 生态；LLM 线性层集成为 P6 可选扩展。
- 不做跨模型共享 VQ codebook；这是与运行时动态激活 LUT 不同的问题。
- 不要求必然跑赢 Tensor Core GEMM；如果实测慢，仍需交付可靠的分析结果。

### 1.3 验收标准

1. 可安装、可运行、API 清楚；无 GPU 环境也能执行 CPU 测试。
2. 对正确性测试矩阵，参考结果与 fused CUDA FP32 结果在指定误差阈值内一致；整型小例可精确匹配。
3. 打包/解包可逆；边界 case、连续调用、不同随机种子和 OOB 检测通过。
4. 输出机器可读基准数据：至少 kernel-only、end-to-end、packing/preprocess、对比基线延迟与峰值显存。
5. 实际性能以实测为准，报告所有没有超过基线的配置，不得只展示最优案例。
6. 交付 `README.md`、`docs/design.md`、`docs/decisions.md`、`docs/results.md`、`tests/`、`benchmarks/` 与对应源码。

## 2. 数学定义（所有实现统一以此为准）

记 `X ∈ R^{N×K}`，`W ∈ {-1,0,1}^{M×K}`，`G=ceil(K/g)`，`Q=3^g`。

每个输出通道 `m`、组 `t` 的权重按 little-endian base-3 编码：

```text
d_j = W[m, t*g + j] + 1       # j=0..g-1，缺失的尾元素对应 W=0
idx[m,t] = sum_j d_j * (3**j)
```

定义 `P[t,m]=uint8(idx[m,t])`，**实际 GPU 存储布局 `[G,M]` contiguous**，使同一 t 的不同输出通道相邻；若 `K%g!=0`，填充权重 `0`，对应 digit `1`，且缺失激活按 `0` 处理。不要误用 0 作为权重填充值的 base-3 digit（digit 0 对应权重 -1）。

逆变换：

```text
w_j(idx) = ((idx // (3**j)) % 3) - 1
```

对每个组 t、每个可能索引 i 和 Token n：

\[
L[t,i,n]=\sum_{j=0}^{g-1}w_j(i)\,X[n,tg+j]
\]

越界 `tg+j>=K` 的 `X` 必须视为 0。最后：

\[
Y[n,m]=\alpha[m]\sum_{t=0}^{G-1}L[t,P[t,m],n]
\]

其中不提供 alpha 时默认为 1。这个公式是唯一判定正确性的真值。`g=5` 时 Q=243，可存在 `uint8`；每组 5 个权重占 1 Byte，理想重量为 1.6 bpw，K 末尾填充会带来少量额外开销。

**可检验的编码示例：** `[-1, 0, +1, +1, -1]` → digits `[0,1,2,2,0]` → index `75`；解码必须完全复原。

## 3. 推荐项目结构

```text
gpu-vec-lut/
├── README.md
├── pyproject.toml
├── setup.py                          # torch.utils.cpp_extension.CUDAExtension
├── requirements-dev.txt
├── .gitignore
├── gpu_vec_lut/
│   ├── __init__.py
│   ├── api.py                        # pack_weights, vec_lut_mm, baselines
│   ├── reference.py                  # CPU/PyTorch reference LUT, pack/unpack
│   └── _ext.py                       # 扩展导入和友好错误
├── csrc/
│   ├── bindings.cpp                  # PyBind / torch extension
│   ├── common.cuh                    # 参数验证、base3、dtype 辅助
│   ├── pack.cu                       # 可选 GPU packing
│   ├── direct_ternary.cu             # 核心对照：packed 直接算、无 LUT
│   ├── build_lut.cu                  # P2 全局 LUT 原型（小尺寸）
│   ├── lookup_lut.cu                 # P2 全局 LUT 查找原型
│   ├── fused_vec_lut.cu              # P3 Shared Memory 动态 LUT 主 Kernel
│   └── optimized_vec_lut.cu          # P4 可选优化版本
├── tests/
│   ├── test_packing.py
│   ├── test_reference.py
│   ├── test_cuda_direct.py
│   ├── test_cuda_lut.py
│   ├── test_cuda_fused.py
│   ├── test_edge_cases.py
│   └── test_performance_smoke.py
├── benchmarks/
│   ├── benchmark_gemm.py
│   ├── sweep.py
│   ├── profile.py
│   ├── make_report.py
│   └── configs/default.json
├── scripts/
│   ├── verify_env.py
│   ├── smoke_test.sh
│   └── benchmark.sh
├── docs/
│   ├── design.md
│   ├── decisions.md
│   ├── results.md
│   └── profiling.md
└── results/                         # 生成的 JSON/CSV，默认 gitignore
```

保持安装命令简洁：`python -m pip install -e .`，开发测试为 `python -m pip install -r requirements-dev.txt && pytest -q`。项目依赖用户已安装的 GPU 版 PyTorch、相容的 CUDA Toolkit 与 `nvcc`；不要擅自安装/升级系统级 GPU 驱动。

## 4. Python API 契约

目标示例：

```python
import torch
from gpu_vec_lut import pack_weights, vec_lut_mm, direct_ternary_mm

N, K, M = 32, 4096, 4096
X = torch.randn(N, K, device="cuda", dtype=torch.float32)
W = torch.randint(-1, 2, (M, K), dtype=torch.int8, device="cuda")
packed = pack_weights(W, group_size=5)  # 不重复参与每次推理计时

Y_lut = vec_lut_mm(X, packed, impl="fused")
Y_direct = direct_ternary_mm(X, packed)
Y_ref = X @ W.float().T
```

`pack_weights(W, group_size)` 返回轻量 `PackedTernaryWeights` 对象，至少包含 `data: torch.uint8 [G,M]`（contiguous）、`group_size`、`original_K`、`M`、`device`、可选 `alpha: torch.float32[M]`。初期 Python 使用 PyTorch 张量算子打包即可；支持 CUDA 上打包，允许 CPU 权重先在 CPU 打包后迁移，但文档需说明。不可在 `vec_lut_mm` 每次调用中重新打包静态权重。

`vec_lut_mm`: 默认接受 CUDA FP32 连续 `[N,K]` 输入；返回 CUDA FP32 连续 `[N,M]` 输出。`impl` 至少为 `global_lut`（仅小规模调试）和 `fused`。不支持的 dtype/strides/shape/设备应抛出信息明确的异常，不得默默复制大量数据；需要布局转换时明确实现并计时。

`direct_ternary_mm` 使用**相同 `PackedTernaryWeights` 格式**，不做 LUT 预计算；按打包索引解码后进行直接加减/乘加。这是必需的公平基线。

C++ 层承担 shape/dtype/device/contiguity 终检，Python 层做友好检查。使用 `c10::cuda::CUDAGuard` 保证设备正确，Kernel 使用当前 PyTorch CUDA stream（API 需与环境 PyTorch 版本匹配），不随意新建 stream，不在内部隐式做 `cudaDeviceSynchronize`，检查 CUDA 错误。可直接从 `torch::Tensor` 访问指针，无需拷回 CPU。

## 5. P0 — 环境、工程骨架与 oracle（优先）

**实施：**

1. `scripts/verify_env.py` 输出 OS、Python、Torch、CUDA Runtime、CUDA Toolkit/nvcc、GPU 名称、compute capability、shared memory/SM 能力；缺 CUDA 时输出明确说明但不使 CPU 测试失败。
2. 写 `reference.py`: `pack_ternary_reference`、`unpack_ternary_reference`、`reference_matmul`、`build_lut_reference`（只用于小形状）、`lookup_reference`。
3. 使用 CPU int8 和 float32 检验公式；`g=3,4,5`，exhaustive 可能的所有索引 `0..3**g-1`；断言编码范围。CPU-only 环境下 GPU tests 使用明确的 `pytest.skip`，而不是导入时崩溃。
4. 初始化 `pyproject.toml`/`setup.py`。**没有 CUDA Toolkit/nvcc 时必须允许纯 Python CPU-only 安装**（跳过 CUDAExtension，仅参考实现可用），并将 CUDA API 调用时报错清楚；有 CUDA Toolkit 时构建 CUDAExtension。CPU-only 环境也应能 `pip install -e .` 和运行 CPU 测试。
5. 增加 README 环境检查和示例。

**P0 通过条件：** CPU `pytest tests/test_packing.py tests/test_reference.py -q` 全绿；`pack→unpack` 对随机权重可逆。

## 6. P1 — 公平基线：packed Direct CUDA Kernel

在 LUT 之前先实现 `direct_ternary_mm`。使用与 Vec-LUT 完全相同的 `[G,M]` 打包权重，以便隔离“减少权重带宽”与“动态建表”带来的效果。

推荐第一版：每个线程计算一个 `(n,m)` 输出，遍历 G 并解码 g 个三值权重，权重为 -1/0/+1 时做减法/跳过/加法；输出 FP32。该朴素版本用于正确性，不是最终高性能基线；若随后对 direct 做 tile 优化，务必保留 `direct_naive` 和 `direct_tiled` 两组数据。

同时实现 `torch_fp32_gemm` = `X @ W.float().T`（充分预热，且 float 权重缓存好，不在计时窗口重复解包）与可选 FP16/cuBLAS 参考。**不要将不同数值精度、不同行为的 kernel 混为公平对照。**

**P1 通过条件：** `N∈{1,3,7,31,32,33}`、`M∈{1,13,64,67}`、`K∈{1,4,5,17,127,1024}`、`g∈{3,4,5}` 的小矩阵随机测试通过；大量组合可用 pairwise/参数化选样而非全笛卡尔积；无非法全局地址访问。

## 7. P2 — 两个简单 CUDA Kernel 验证“向量 LUT”数学正确性

P2 明确是教学/算法验证版本，**不是性能最终方案**：

1. CUDA `build_global_lut`：输入 `X`，输出 `L[G,Q,N]`，值为 FP32（row major，Token 最后一维连续）。首版允许用全量 tensor 存储，但要用 `G*Q*N*4` 检查容量，超过可配置的上限（默认 256 MiB）就清楚报错，绝不可 OOM 后仍继续运行。
2. CUDA `lookup_global_lut`：读取 `[G,M]` 权重索引和 LUT，计算 `[N,M]` 输出，处理最后的非整 Tile。先用简单线程映射，必要时结果暂存 `[M,N]`。
3. 对比 `reference_matmul`、CPU LUT reference、P1 direct；验证在 `N=1` 与多个 Token 下语义完全一致。
4. 输出 `T_build`, `T_lookup`, `T_total`；基准脚本注明 `global_lut` 只用于小尺寸，不应以此作为 GPU Vec-LUT 上限。

**P2 通过条件：** 所有小尺寸测试通过，LUT `index` 对每个条目一一匹配 reference；M 或 N 边界不越界。

## 8. P3 — 主体：Shared Memory 融合式 GPU Vec-LUT

### 8.1 指定的物理布局

- Host/Python API `X[N,K]` row-major；GPU 计算布局 `X_T[K,N]`（group 内各特征行、Token 列连续）。MVP 允许用独立 `X.transpose(0,1).contiguous()` 预处理，不要隐藏开销。
- LUT tile 内 `[Q, N_tile]`、FP32，`Q=3**g`。例如 g=5、N_tile=32：`243*32*4 = 31,104 B ≈ 30.4 KiB`。
- Packed weights `P[G,M]`，每一 K group 的 M output 索引连续。
- Kernel 内部的输出优先为 `Y_T[M,N]`；若外部需要 `[N,M]` contiguous，则显式 transpose，e2e 统计其成本。

### 8.2 最小可行的线程映射

初始配置可采用 `blockDim.x=128`（4 warps）、`N_tile=32`、`M_tile=16`（后续扩展为 32/64）；一个 CTA 负责连续的 32 个 Token 和一块输出通道：

- 一条 warp 的 `lane=0..31` 对应一个 Token；不同 warp 对应不同输出通道；如果 `M_tile>4`，每个 warp 循环负责多个输出通道并拥有自己的 FP32 accumulator；同一 `(group,output)` 的 weight index 在 warp 内一致。
- LUT builder 由整个 CTA 协同完成：warp_id 遍历不同的 `index`，lane 遍历 Token，将 `LUT[index*N_tile+lane]` 写到 Shared Memory。对于 token 越界的 lane，输入视为 0，但**所有线程仍必须参与所有 `__syncthreads()`**。
- `__syncthreads()` 后，各 warp 读取 `P[t,m]`，按 `[index, lane]` 查询并累加到其负责的多个 `acc[m]` 寄存器中。对于输出通道越界只屏蔽输出，不能使部分线程提前离开需要 barrier 的控制流。
- 下一个 group 前同步，确保没有线程仍在读取将被覆盖的 Shared Memory。
- 在所有 group 计算完毕后，将 `alpha[m]` 乘到 FP32 accumulator（若存在）并写回。
- 不需要 `atomicAdd`：每个 `(n,m)` 恰好由一个线程负责。

**重要：** 若用同一个 shared buffer 在每个 group 重建 243×32 的 LUT，会有同步开销；先保证正确，再针对 `K_tile` 合并 group、流水线和拓扑建表进行优化。

### 8.3 P3 伪代码（要求转成完整可编译 CUDA）

```text
for CTA in grid(M_tiles, N_tiles):
    register acc[warp_owned_output_channels] = 0
    for t in range(G):
        for i in parallel_over(0 .. 3**g-1):
            each lane n_local computes
              L[i,n_local] = sum_{j=0..g-1} ternary_digit(i,j) * X_T[t*g+j, n0+n_local]
            store to shared L[i,n_local]
        __syncthreads()
        for each assigned output m:
            idx = P[t,m]
            acc[m] += L[idx, lane]
        __syncthreads()
    write Y_T[m,n0+lane] = acc[m] * alpha[m]
```

**所有 CUDA 代码必须严格避免：** `__syncthreads` 分支不一致、读未初始化 shared 内存、越界的 `P[t,m]` 和 `X_T[k,n]`、将 K tail digit=0（应为 1）、将未缩放与缩放的结果混淆。

### 8.4 可选高层优化布局

允许实现更快的 `M_tile=32/64/128` 并以运行时配置选择。要记录每-thread accum 数量、register count、local memory spill、实际 occupancy。实验时必须避免将太多输出 channel 交给单条 lane，造成寄存器溢出。`P[t,m]` 的 warp-uniform index 可以由 lane0 加载再 `__shfl_sync` 广播，但不应假定这一定比 warp uniform load 更快，实测决定。

**P3 通过条件：** `fused` 结果正确；对比 P2 Global LUT、P1 direct；动态 shared 使用量受支持 GPU 上限检查；N、M、K tail 全测；两次连续调用不会残留数据；可用 `compute-sanitizer --tool memcheck` 检查（安装了工具才运行）。

## 9. P4 — 逐一实施并 A/B 测试的优化

必须提供开关和 ablation，**不要同时堆所有优化导致无法归因**：

1. **Tile search：** `g∈{3,4,5}`，`N_tile∈{8,16,32,64}`，`M_tile∈{4,8,16,32,64,128}`（按 shared、register 和硬件能力筛选）；需要同时报告组长与 packing size 对效果的影响。
2. **K-group tiling：** 一次在 shared 中保留 `S` 个 group 的 LUT，例如 `S∈{1,2}`，需要 `S * Q * N_tile * sizeof(dtype)` 字节 shared。通过降低同步或流水开销带来潜在收益，但占用增加；动态选择 S。
3. **Topological LUT build：** 按论文中复用部分和的思路改进建表，和直接枚举 g 个 trit 的 builder 比较；实现可用分层部分和、双 buffer 或正确的 DAG 层级同步。**不要引入读写共享内存的竞态**，也不要默认 CPU 论文的加速幅度能复现到 GPU。
4. **Shared bank conflict 和访问合并：** 利用 Nsight Compute 数据验证 `[index][token]` 的访问模式；比较 FP32 与 2-byte 元素布局，出现冲突再考虑 padding/swizzle。
5. **减少转置：** 增加 `X[N,K]` 输入直接 tile staging/fused transpose 版本，或在构建 LUT 时做 coalesced staging。将预处理/后处理成本包含在 e2e 内，避免只优化 kernel-only。
6. **减少 LUT 重复构造：** 将多个 M_tile 共享 LUT 的策略作为研究分支。跨 CTA 的缓存并非免费，应评估在相同 CTA 内扩大 M_tile 与跨 CTA global LUT 的收益及代价。
7. **可选 FP16 LUT、FP16/BF16 activation：** 明确 dtype 和累加规则（推荐 FP32 accumulator），用更宽松但记录明确的阈值测试精度，不能自动降精度而不标识。
8. **可选 INT8 activation、INT16 LUT / INT32 累加：** 这是论文的一条关键优化路径，但涉及 per-token activation quantization / rescale，单独建立精度与性能基准，不得冒充纯 FP32 路径等价。所有 INT16 局部累加必须有严格无溢出界限。

推荐每个 optimization 一个 git commit、一组 benchmark CSV、一页 ablation 结论，并支持 `--impl fused_v1|fused_tiled|fused_topo|...`。

## 10. P5 — 系统化 benchmark 与公平性规则

### 10.1 必须比较的 baseline

A. `torch_fp32_gemm`：使用同样 X 与 W 的 FP32 显式矩阵乘；W 的展开/缓存不放在 kernel-only 窗口里。注意这是不同权重存储量的算力基线。

B. `direct_naive`：完全同样的 `PackedTernaryWeights` 索引格式，不建 LUT，直接解码计算。

C. `direct_tiled`（建议）：优化过的 direct packed CUDA kernel，避免只和非常慢的 naive 比。

D. `global_lut`：只在小尺寸用于算法分解对照。

E. `fused_v1` 与后续所有 `fused_*` ablation。

F. 可选 GPU 低比特第三方库（例如 BitBLAS / LUT-GEMM）：只在环境支持、数值表示与精度能合理对齐时加入，报告适配成本；不要将不同量化算法和精度的性能说成苹果对苹果。

### 10.2 扫描矩阵

必测：

- `N`（Token） = `[1, 8, 16, 32, 64, 128, 256]`
- `M`（输出通道） = `[512, 2048, 4096]`
- `K`（输入通道） = `[512, 2048, 4096]`
- `g` = `[3, 4, 5]`，重点 4、5
- 特别边界 case：`(N,M,K)=(33,67,127)` 与 `(7,129,1027)`

不要让完整笛卡尔积在默认运行时耗时过久：配置分成 `smoke`、`standard`、`full` 三档；full 自定义运行。

### 10.3 测量口径

- 同一 GPU、同一 CUDA stream、相同频率策略/功耗模式、相同预热和循环次数；记录 GPU 名称、SM、驱动、PyTorch/CUDA、git commit、配置和 seed。
- 用 CUDA events 计时，至少 20 次 warmup、100 次（或更稳健的固定总时长）repetitions；记录 median、p10、p90。启动/编译/JIT 不纳入 kernel-only。
- 对极小 kernel，额外使用相同 CUDA Graph replay 条件，分别报告 launch-included 与 graph/replay 结果，避免将 Python 调度开销误判为内核速度。
- 至少分别报告 `T_pack`（静态一次性）、`T_Xtranspose`、`T_build`（独立 LUT 情况）、`T_lookup`、`T_fused`、`T_Ytranspose`、`T_e2e`。打包通常属于模型加载时一次性成本；e2e 反复推理通常不重复打包，但若测总初始化必须单独列示。
- `speedup_vs_direct = time_direct / time_vec_lut`；`speedup_vs_torch = time_torch / time_vec_lut`。只有比值 >1 才是加速，不能倒写。
- 记录 GPU peak allocated memory、（可能的话）Nsight 的 SM occupancy、shared-bank conflict、dram 带宽、register spilling、kernel launch 次数。所用 GPU 不支持的计数器标 N/A。
- 对比 FP32 GEMM 时关闭/固定 TF32 模式以便保证数值可比；如展示 Tensor Core 高速 TF32/FP16，应**单独列**，说明数值和数据格式差异。每条性能记录配有 correctness passed 标识。

生成输出文件：

```text
results/<gpu>_<date>_<commit>.json
results/<gpu>_<date>_<commit>.csv
docs/results.md           # 脚本自动生成，包含失败和不加速的情况
```

CSV 至少字段：`timestamp,gpu,sm,commit,impl,N,M,K,g,activation_dtype,lut_dtype,n_tile,m_tile,k_groups_per_tile,correct,median_us,p10_us,p90_us,workspace_bytes,peak_memory_bytes,speedup_vs_direct,speedup_vs_torch`。

### 10.4 性能判断标准

首先正确。性能目标不规定必须 `2x`：

- 如果对多数 `N>=8`、指定硬件形状超过 direct_tiled，则说明 GPU LUT 优化有现实价值；
- 如果没有超过 direct_tiled，交付完整的性能瓶颈报告（LUT build / 同步 / Shared Memory / 转置 / 寄存器）仍算实验成功；
- 任何 `N=1` 或大 N 性能退化要保留在报告中，不能删去；
- 根据结果可以考虑 `N=1` dispatch 到 direct/专用 decode，且报告 dispatch 规则。

## 11. P6 — 可选的实际模型集成

只在 P0–P5 已通过后才进行。

- 封装 `TernaryLinear(nn.Module)`：初始化时以 `pack_weights` 缓存打包权重；forward 使用 fused Vec-LUT；不参与 autograd。
- 构建一个微型 MLP / Transformer FFN 的端到端 forward benchmark，验证单线性层优势是否保留。
- 若准备接入真实 BitNet / GGUF，必须先明确具体模型的量化 scale / activation quant 规则及打包格式，并写兼容层，不要直接把实验性 `P[G,M]` 当作 GGUF I1/I2 原始字节。
- 可选自动派发 `N=1 → direct`、`N>=threshold → fused`，threshold 必须来自真实基准，而非硬编码臆测。

## 12. 需要覆盖的测试细则

### Packing

- g=3,4,5，遍历所有 3^g 个索引，编码/解码互逆；确保 0 权重对应 digit=1。
- `W.shape` 非 g 整除，尾部填充 0；pack 后 `unpack[:, :K] == W`。
- 错误 dtype、错误值 `-2/+2`、非二维、空 tensor、不同设备，错误信息明确；是否接受 noncontiguous 由 API 统一决定，不能静默造成错误。

### 数学与精度

- 全零权重、全零激活、全部 +1、全部 -1、交替三值、单个非零、随机稀疏/稠密；正负抵消案例。
- `N=1/31/32/33/65`；`M=1/3/4/5/7/63/64/67`；`K=1/4/5/6/7/10/17/127/1024/1027` 的精选组合。
- 原始 X 为小整数且总和不超过 FP32 精确整数表示范围的 case 要求与 reference 精确相等；常规随机 FP32 大矩阵允许 `torch.testing.assert_close(rtol=1e-3, atol=1e-3)` 作为默认起点，超限需根据逐组误差分析，不可直接放宽掩盖 bug；长 K 要额外统计 `max_abs/max_rel/RMSE`。
- 有/无 per-output scale，正负/零 scale；重复两次调用；两个不同 input 紧接运行；不同 CUDA stream 如需支持再单测；两个 CUDA 设备禁止错误交叉引用。
- 使用 `CUDA_LAUNCH_BLOCKING=1` 调试；如果工具在环境中可用，跑 `compute-sanitizer --tool memcheck`；后续使用 racecheck（按架构支持情况）。

### 接口

- 输出 `[N,M]` 形状、dtype、device、contiguous 精确约定；不可未初始化输出；不会对 X / packed weight 做就地修改；不允许不受控的 CPU sync。

## 13. 推荐执行与交付顺序

| 里程碑 | 产物 | 必须通过的条件 |
|---|---|---|
| P0 | 环境脚本、参考公式、打包参考 | CPU tests 全绿 |
| P1 | Packed direct CUDA baseline | GPU 参考对齐 |
| P2 | Global LUT build + lookup | LUT 每表项与最终输出正确 |
| P3 | Fused Shared Memory Vec-LUT | 各 tail、安全性、精度测试通过 |
| P4 | Tile / topo / memory 优化 | ablation 逐项实测，正确性不退化 |
| P5 | sweep + 报告 + profiling | 数据真实、完整、公平且可重跑 |
| P6 可选 | TernaryLinear / 模型原型 | 与 reference forward 对齐 |

优先每完成一个里程碑就运行测试并提交一个逻辑明确的 git commit。任何阶段遇到编译失败/测试失败，先修复该阶段，不要以未验证的代码继续下一个阶段。

## 14. 最终文件、操作命令与完成回报

安装、测试、基准的目标命令：

```bash
python scripts/verify_env.py
python -m pip install -e .
python -m pip install -r requirements-dev.txt
pytest -q
python benchmarks/benchmark_gemm.py --N 32 --M 4096 --K 4096 --group-size 5 --impl fused
python benchmarks/sweep.py --preset smoke
python benchmarks/sweep.py --preset standard --output results/standard.json
python benchmarks/make_report.py --input results/standard.json --output docs/results.md
```

如决定更换 CLI 参数名，必须同步 README 和全部脚本，确保端到端可运行。

最终向用户报告：

1. 当前环境/GPU 和已运行命令，测试通过/跳过/失败数量；
2. 核心实现路径、主要布局、可用 dtype 和限制；
3. 关键性能表（最少 N=1/8/32/128，M=K=4096，g=4/5），没有 GPU 则明确 `NOT RUN`；
4. 性能最快方案与最慢方案，解读 LUT build / sync / 转置瓶颈；
5. 可复现命令、结果 JSON/CSV 路径、尚未实现清单；
6. 不能把推测的数据标为测量结果，也不能将 CPU 原论文的加速比写成 GPU 结果。

## 15. 设计中必须诚实面对的研究问题

- **LUT 构造代价：** 直接枚举所有 `3^g` 种组合在 GPU 上不一定比读取权重并用 Tensor Core/direct 更划算。若 `M_tile` 小，建表收益更难摊薄。
- **重复建表：** 不同 CTA 的相同 `(N_tile,K_group)` 可能重复构建 LUT。扩大输出 Tile 可摊销，但增加寄存器压力；可用两阶段 global LUT 比较，勿假定一定优。
- **Shared Memory & 同步：** 每组 2 个 CTA barrier 会在 K 较大时成为显著成本；需要拆解测量。
- **布局开销：** GPU 自然输入 `X[N,K]`，Vec-LUT 需要 Token 内维连续，转置可能抵消 kernel-only 优势。
- **GEMM 竞争：** 大 Batch / 大 Token 时 CUDA Tensor Core 非常强；低比特 LUT 不必然适合所有 N。
- **量化语义：** 静态三值权重的编码和真实 BitNet 的 per-token activation quantization、weight scale 是不同层次。MVP 只证明三值线性算子的数学正确性。

## 16. Codex 完工前自检清单

- [ ] 全部源码存在、能安装，并提供 `python ...` 可运行 demo。
- [ ] `pack→unpack` 全 g 完全可逆。
- [ ] Direct CUDA baseline 与 Vec-LUT CUDA 都与 reference 对齐。
- [ ] P2 全表、小形状；P3 Shared 版本；输入输出尾部、K 非整除正确。
- [ ] `fused` 没有 barrier divergence、OOB、未初始化 shared 读取。
- [ ] 同样 packed 权重的 direct baseline 真实存在。
- [ ] 基准分别包含 kernel-only 和 e2e（转置等全部计入），精度匹配、设备和版本已记录。
- [ ] JSON/CSV/Markdown 报告由脚本生成，不能伪造速度或宣称固定加速。
- [ ] README 给出 setup、运行、测试、benchmark、限制及实现选择。
- [ ] 尚未实现的扩展清楚记录。
