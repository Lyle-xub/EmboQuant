# Humming 的 SM120 MoBiQuant 共享切片

这个目录保存了实验分支 `experiment/mobiquant-slice-aware-sm120` 的源码快照，提交为 `0d5a449013e8f53775954691051a031200c089e7`。它基于 Humming 上游 `0bdbcb0f31c8b25f9c43597f06c6f7c9e2ac1edd`，保留原始 Apache-2.0 许可证、CUDA/C++/Python 源码、测试和两个基准脚本。快照由提交的文件导出，运行时由源码 JIT 编译。 [Humming 上游](https://github.com/vllm-project/humming) · [许可证](LICENSE)

`MoBiQuantLinear` 在 SM120 上使用 BF16 激活和 FP32 累加。W2、W4、W6、W8 从一份常驻的 QG128 权重中选用不同数量的 W2 平面，复用原始 `s0` 和 `z0`。`bind()` 支持预绑定与动态绑定启动路径。`mobiquant_intrinsic_broadcast` 选择 BF16 半通道广播实验。`pdl_weight_prefetch=True` 要求 `use_pdl=True`，且仅适用于 SM120 的 dense BF16 MMA 路径。Tensor Core 消费寄存器中的权重片段。 [共享切片设计与 API](docs/mobiquant.md)

## 环境

- Linux x86_64 或 WSL2，Python 3.12，CUDA 12.8 Toolkit，支持 `sm_120a` 的 NVIDIA 驱动及 SM120 GPU。
- GCC/G++、Python 开发头文件和可链接的 `libcuda.so`。WSL2 使用 Windows NVIDIA 驱动提供的库。PyTorch 2.9.1 的 cu128 构建和其余 Python 包版本见下方命令及 [requirements-sm120.txt](requirements-sm120.txt)。

在 `humming_sliceaware` 内运行。`CUDA_HOME` 应指向已有的 CUDA Toolkit。

```bash
python3.12 -m venv --copies "$HOME/.venvs/humming-sliceaware"
source "$HOME/.venvs/humming-sliceaware/bin/activate"
python -m pip install --index-url https://download.pytorch.org/whl/cu128 'torch==2.9.1+cu128'
python -m pip install -e . -r requirements-sm120.txt

export CUDA_HOME=/usr/local/cuda-12.8
export PATH="$CUDA_HOME/bin:$PATH"
if [ -d /usr/lib/wsl/lib ]; then
  export LIBRARY_PATH="/usr/lib/wsl/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
  export LD_LIBRARY_PATH="/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

cache_dir=$(mktemp -d)
export HUMMING_CACHE_DIR="$cache_dir/humming"
export HUMMING_TMP_DIR="$cache_dir/tmp"
export TORCH_EXTENSIONS_DIR="$cache_dir/torch-extensions"
mkdir -p "$HUMMING_CACHE_DIR" "$HUMMING_TMP_DIR" "$TORCH_EXTENSIONS_DIR"

python -c 'import torch; print(torch.__version__, torch.cuda.get_device_name(), torch.cuda.get_device_capability())'
nvcc --version
python -m pytest -q tests/kernels/test_mobiquant_dispatch.py \
  tests/kernels/test_mobiquant_slices.py tests/kernels/test_bound_weight_maps.py
```

首次运行会编译内核和 launcher。两项 CUDA 测试要求 `torch.cuda.get_device_capability()` 返回 `(12, 0)`。它们使用随机与构造权重，覆盖四种位宽、同进程普通 Humming 基线、形状尾块、CUDA Graph 重播、跨 stream 调用和权重状态重载。调度单元测试覆盖精确行数、区间边界和无界尾区间。

## 验证记录

- 2026-11-28 在 WSL2 Ubuntu 24.04、RTX 5070 Ti Laptop GPU（SM120）、Python 3.12.3、PyTorch 2.9.1+cu128、CUDA Toolkit 12.8.93 上使用空 JIT 缓存运行本页的三组测试，结果为 `4 passed in 71.65s`，其中两项实际执行了 CUDA 运算。
- `python -m pip wheel --no-deps .` 构建成功。检查了 wheel 内的 MoBiQuant API、CUDA 头文件、C++ 绑定源码和 Apache-2.0 许可文件。
- 半通道广播、PDL 预取专项验证和性能基准本次整理为 `NOT RUN`。上述 71.65 秒为测试套件耗时，包含首次编译。
