# FP32 Vec-LUT 与 AMV-LUT

此目录保留原 `gpu_vec_lut` 的公开 API、Python 参考实现、CUDA 源码和 kernel 测试。三值 LUT 与 `direct_ternary_mm` 使用相同的 base-3 打包权重。激活、LUT、累加和输出均用 FP32。AMV-LUT 则使用独立的 MoBiQuant 打包格式。[数学契约](IMPLEMENTATION_PLAN.md) · [设计](docs/design.md) · [源文件 SHA-256](source-manifest.json)

## 安装和复现

从本目录运行。先在独立环境安装 PyTorch。CPU 参考也可用 CPU 版 PyTorch。CUDA NVRTC 复现使用 PyTorch 2.9.1+cu128，在本次验证的 RTX 5070 Ti Laptop 环境无需安装原生扩展。

```bash
python -m venv --copies .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cu128 'torch==2.9.1+cu128'
python -m pip install -e . -r requirements-dev.txt
python -m pytest -q tests/gpu_vec_lut
python -m pytest -q tests/mobiquant
python benchmarks/benchmark_gemm.py --N 33 --M 67 --K 127 --group-size 5 \
  --impl all --warmup 20 --repetitions 100 --graph-batch 1 --output results/edge-smoke.json
```

在 PowerShell 中使用 `.venv/Scripts/Activate.ps1` 激活环境。Python 包支持无 CUDA 安装，GPU 用例在设备不可用时标记跳过。若要编译 Torch 原生扩展，需相容的 C++ 编译器和 CUDA Toolkit，并用 `GPU_VEC_LUT_BUILD_CUDA=1 python -m pip install -e . --no-build-isolation`。Windows 先设置 `$env:GPU_VEC_LUT_BUILD_CUDA='1'`。

基准输出 JSON/CSV，分别记录 kernel-only 和端到端口径，保留打包、布局与转置的计时字段。测量窗口使用相同输入及权重。源码目录包含 kernel 层级测试。FlashVLA 动作缓存集成测试需要单独的 FlashVLA 和 LeRobot 环境，缺少 FlashVLA 时会跳过。完整 π0.5 模型、ABQ 接入和 RTL 仿真使用各自的历史实验环境。

AMV 导出验证所用的两份官方 MoBiQuant 文件及 MIT 许可证随源码和 wheel 分发。导出器执行前校验两份源码的 SHA-256。`MOBIQUANT_SOURCE` 可指向相同提交的外部检出，需保留原始导出校验使用的 CRLF 行尾。 [固定的 MoBiQuant 提交](https://github.com/SimWangArizona/MoBiQuant/tree/e2f54d197b401b13f9c636a6b29e9ef3ac7720d5) · [许可证](gpu_vec_lut/mobiquant/_official_mobiquant/LICENCE)

本次在 RTX 5070 Ti Laptop 用 NVRTC 运行打包、参考、Direct、LUT、fused 和边缘尺寸用例，得到 244 项通过、1 项跳过。跨设备用例需要两张 GPU。单个边缘形状的基准冒烟跑通 JSON/CSV 输出。

在 WSL2 中从 wheel 安装后运行两套测试，屏蔽 CUDA，得到 296 项通过、3522 项跳过。跳过的是依赖 CUDA、原生扩展或 FlashVLA 集成环境的用例。
