# 原版 FlashRT A16 递进 GEMM

这里的主路径是原版 FlashRT CUDA Driver fragment A16。W2/W4/W6/W8 共享一份四面权重，离线从逻辑 `int32[4,ceil(K/16),M]` 转成 fragment 交错布局，运行时按位宽选择前缀。CUDA Driver 加载形状与位宽匹配的 SM120 程序，使用 BF16 激活、QG128 仿射解码、FP32 累加和 BF16 输出。可选偏置在输出时加一次。SigLIP 的逻辑 4304 尾部由原 `PaddedFragmentSliceLinear` 在一个物理权重库上补齐或裁切。

同目录保留原版 canonical A16。它读取同一组逻辑量化码和组参数，按 N/K 尾部和行数选用 MMA/GEMV，与 fragment 的物理布局分别准备。离线原始 fragment 程序来自 Humming SM120 实验，运行过程由 FlashRT 驱动完成。详细公式、API 及归属见 [FlashRT 设计](vendor/flashrt/docs/slice_sm120.md) 和 [源码清单](SOURCE_MANIFEST.json)。

完整的 π0.5、GR00T 和 CogACT 原 A16 整模调度见 [整模复现](full_policy/README.md)。其中提供动态位宽、两级复用、实测观测与 Graph 核验。

## 从干净检出运行

CPU 路径使用 Python 3.12 和 PyTorch。已验证的 CUDA 环境为 Ubuntu 24.04 / WSL2、Python 3.12、PyTorch 2.9.1+cu128、CUDA 12.8.93，以及 RTX 5070 Ti Laptop GPU（SM120）。RTX 5090 同样为 SM120。需要已有兼容的 NVIDIA 驱动、C++17 编译器、Ninja、`nvcc`、`cuobjdump` 和 NVRTC 12.8。可在独立 Python 环境里安装版本一致的 PyTorch 和 Ninja。

```bash
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install ninja
python reproduce.py --verify-sources
python reproduce.py --device cpu
```

以下命令在本目录执行。将 `CUDA_HOME` 指向已安装的 CUDA Toolkit。WSL2 若无法找到 `libcuda.so.1`，将 `/usr/lib/wsl/lib` 加到 `LD_LIBRARY_PATH`。

```bash
export CUDA_HOME=/usr/local/cuda-12.8
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MAX_JOBS=2
bash vendor/flashrt/scripts/build_slice_sm120.sh
bash vendor/flashrt/scripts/build_fragment_sm120.sh
python rebuild_fragments.py
python reproduce.py --device cuda --json a16-fragment-new.json
PYTHONPATH="$PWD/vendor/flashrt" python vendor/flashrt/tests/test_slice_aware_sm120.py a16-canonical-new.json
```

`rebuild_fragments.py` 默认从原 NVRTC 源、包含头与编译参数重建 13 个 SM120 程序，包括 π0.5 的 P5 精确 W4 覆盖和两种 SigLIP 偏置尾部方向。它逐项比较历史 CUDA ELF 可执行段的 SHA-256，并记录整个 ELF 是否逐字节相同。运行目录下的 `build/fragments/catalog.json` 仅指向这些重新构建的实际 CUBIN。命令支持 `--out` 自定义新目录、`--nvrtc` 显式选择库文件和 `--full` 重建原始主目录的全部 278 个程序。

`reproduce.py` 对三种几何的 W2/W4/W6/W8 共 12 项真实 GPU 投影检查相同权重码下的 BF16 稠密参考、canonical 对照、one-hot 标记及偏置。每项 Graph 更换输入重放三次，包含零输入。两种逻辑 4304 方向都要求在实际 fragment 路径执行，以免 canonical fallback 掩盖错误。直接 fragment 同时验证预绑定与原始接口。canonical 原测试另包含 80 项不同大小、非连续输入、尾部、混合精度和真实 Graph 的检查。

## 投影基准与整模范围

```bash
python benchmark.py --width 4 --out build/bench-w4-new
```

基准在合成 P5 几何 50×1024×8192 比较原 fragment、canonical A16 与同码 BF16 稠密投影。设备端 CUDA Graph 预先固定输入布局、输出缓冲和权重，包含对应的内核运行及内部归约。端到端 eager 使用非连续 FP32 输入并同步 GPU，计入 BF16 和布局转换、输出分配、输出 dtype 恢复与 API 开销。两类窗口均排除权重准备、编译和参考核验。每个窗口保留 100 条原始时间、JSON 与 CSV。

独立检出即可运行上述投影级复现。π0.5 和 GR00T 原生前端另有八个几何的四档精度程序。安装同仓库 [Humming 的 SM120 构建依赖](../humming_sliceaware/REPRODUCE.md)后，可用下列命令重建 32 个补充程序并合入全量目录。构建器逐一验证 CUBIN 及 ELF 可执行段的 SHA-256。合并通过路径和文件完成。

```bash
python rebuild_plus.py
python rebuild_fragments.py --full --official-images build/plus-images --out build/fragments-plus
```

已保留原工作区的环境也可用 `results/mobiquant/flashslice_20261127/kernel/fragment-plus/generated` 提供历史 CUBIN，合并时使用相同哈希验证。布局与偏置调度见[历史官方目录](fragment_sources/catalog-plus-historical.json)和[历史偏置尾部目录](fragment_sources/catalog-bias-tail-historical.json)。整模复跑另需原检查点、模型环境、动作夹具和模型级分派表。

## 证据与许可

[本机 WSL / SM120 验证记录](evidence/20261128-wsl-sm120/) 保存 CPU 与 GPU 正确性、[独立检出验收](evidence/20261128-wsl-sm120/clean-checkout.json)、[额外 32 个程序逐字节重建](evidence/20261128-wsl-sm120/rebuild-plus-receipt.json)和合成投影基准。历史整模实验保存在工作区原始档案。FlashRT 原始源码与 CUDA Driver 装载位于 [vendor/flashrt](vendor/flashrt/)，适用 [Apache-2.0 许可](vendor/flashrt/LICENSE) 和 [NOTICE](vendor/flashrt/NOTICE)。`fragment_sources/compiler-inputs.tar.gz` 原样保存三份 Humming 编译头快照及其各自许可证。

全量验证先从源码重建 32 个补充程序，再重建 278 个主目录程序并合并。合并后的 310 个 CUDA ELF 均与历史文件逐字节一致。 [全量校验记录](evidence/20261128-wsl-sm120/full-catalog-rebuild-receipt.json)
