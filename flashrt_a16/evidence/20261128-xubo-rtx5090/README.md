# 原 A16 在 Xubo RTX 5090 的复现

本轮从 `a29260b4ec1e61a4e7e01e2fb508c16a9d423709` 干净检出开始，运行目录为 `/home/xubo/Code/kernels/vla-kernel-repro`。设备为 NVIDIA GeForce RTX 5090（SM120），驱动 615.71.09。Python 3.11.18、PyTorch 2.8.0+cu128 与 CUDA 12.8.93 均取自机器上已有的 AnyBCQ 环境。原 FlashRT 源提交为 `4a7b4f1eda51ccecd01e4c252ca181365fd5cad9`。

| 项目 | 实测结果 |
| --- | --- |
| 源码和快照 | 53 个 SHA-256 与仓库清单一致 |
| CPU 打包和参考 | 12 项通过 |
| 原 A16 基础片段 CUBIN | 13 项从源重建，完整 ELF 与历史文件逐字节一致 |
| 原 A16 CUDA Driver 片段 | 12 项通过，覆盖 W2/W4/W6/W8、P5 与 SigLIP 两个尾部方向，完成 36 次 Graph 更换输入重放，最大相对 L2 0.00349926 |
| 原 canonical CUDA | 80 项通过，最大相对 RMS 0.00232355；CUBIN SHA-256 与历史记录一致 |

[机器环境](environment.txt) · [CPU](cpu.json) · [原 A16 CUDA](fragment.json) · [canonical CUDA](canonical.json) · [CUBIN 重建记录](rebuild-receipt.json)

## 同机复跑

在干净检出的 `flashrt_a16` 目录运行。复跑选用新的输出目录。PyTorch 预绑定扩展的缓存写在独立检出下。现有 GPU 锁保持原位置。

```bash
cd /home/xubo/Code/kernels/vla-kernel-repro/flashrt_a16
export PATH=/home/xubo/Code/dependencies/AnyBCQ/envs/repro/bin:$PATH
export CUDA_HOME=/home/xubo/Code/dependencies/AnyBCQ/tools/cuda-12.8
export CUDAHOSTCXX=/home/xubo/Code/dependencies/AnyBCQ/envs/repro/bin/x86_64-conda-linux-gnu-g++
export CUOBJDUMP=/home/xubo/Code/dependencies/AnyBCQ/envs/repro/lib/python3.11/site-packages/triton/backends/nvidia/bin/cuobjdump
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MAX_JOBS=2 PYTHONDONTWRITEBYTECODE=1
export TORCH_EXTENSIONS_DIR="$PWD/build/torch-extensions-xubo-repeat"
out="$PWD/build/xubo-rtx5090-repeat"
mkdir -p "$TORCH_EXTENSIONS_DIR"
mkdir "$out"
python reproduce.py --verify-sources
python reproduce.py --device cpu --json "$out/cpu.json"
bash vendor/flashrt/scripts/build_slice_sm120.sh
bash vendor/flashrt/scripts/build_fragment_sm120.sh
python rebuild_fragments.py --out "$out/fragments"
flock -x -w 300 /home/xubo/Code/dependencies/native-graph/gpu.lock bash -euc '
python reproduce.py --device cuda --catalog "$1/fragments/catalog.json" --json "$1/fragment.json"
PYTHONPATH="$PWD/vendor/flashrt" python vendor/flashrt/tests/test_slice_aware_sm120.py "$1/canonical.json"
' bash "$out"
```

首次试用机器上已有的 GCC 14 时，系统 glibc 的数学声明与 CUDA 12.8 头文件的异常规范冲突。使用原 AnyBCQ 环境内的 GCC 13.4 和它的 sysroot 编译两个 CUDA 共享库即通过。PyTorch C++ 绑定沿用机器的默认编译器。 [首次构建日志](canonical-build.log) · [GCC 13 构建日志](canonical-build-gcc13.log)

## 补充设备程序

32 个官方物理形状程序可用已有 Humming Python 环境从原调优配置重建。它们的完整 ELF 均与历史归档逐字节一致。 [补充程序核验](rebuild-plus-receipt.json)

```bash
export HUMMING_CACHE_DIR="$out/humming-cache"
export HUMMING_TMP_DIR="$out/humming-tmp"
mkdir -p "$HUMMING_CACHE_DIR" "$HUMMING_TMP_DIR"
humming=/home/xubo/Code/dependencies/mobiquant-vla/humming_lab/env/bin/python
flock -x -w 300 /home/xubo/Code/dependencies/native-graph/gpu.lock \
  env HUMMING_USE_TORCH_STABLE_API=0 "$humming" rebuild_plus.py --out "$out/plus-images"
python rebuild_fragments.py --full --official-images "$out/plus-images" --out "$out/fragments-plus"
```

实际合并了 278 个重新编译的主目录程序和 32 个补充程序。310 个 CUDA ELF 均与历史文件逐字节一致。用合并目录再次运行原 A16 CUDA 检查，12 项通过。 [全量重建记录](full-catalog-rebuild-receipt.json) · [合并目录 CUDA 检查](fragment-full-catalog.json) · [机器可读汇总](verification.json)
