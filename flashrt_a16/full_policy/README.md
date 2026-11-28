# 原 A16 的 FlashRT 整模复现

这份目录固定 2026-11-28 在 Xubo RTX 5090 上用的原 A16。视觉和动作投影使用原 `FragmentSliceLinear`、`PaddedFragmentSliceLinear` 及原 canonical A16。FlashRT 捕获并重放模型阶段。模型控制器按投影和去噪步绑定 W2/W4/W6/W8，记录同宽相邻步和同序列上一查询的残差复用。两种复用均启用的整查询对应 `combined / graph`。

| 模型 | 固定原 A16 路径 | 动作去噪位宽顺序 | 固定观测与动作协议 |
| --- | --- | --- | --- |
| π0.5 Base | `flashpaddedmix` | 8, 6, 4, 2, 2, 2, 4, 4, 6, 8 | LIBERO 前视和腕部相机，9 个观测，50 个内部槽，返回 1×10×7 |
| GR00T N1.7-3B DROID | `flashportedmix` | 8, 4, 4, 8 | DROID 左外部和左腕相机，历史帧 −15/0，9 个观测，40 行动作 |
| CogACT Base | `flashpaddedmix` | 8, 6, 6, 4, 4, 2, 2, 4, 6, 8 | Fractal RGB I/O，9 个观测，DDIM 10 步，CFG 1.5，返回 16×7 |

`runtime/` 保存原实验中实际执行的阶段、投影安装、复用、PyTorch 预绑定与 CUDA 运行层，以及原目录及路由表的快照。`reference/` 固定每个观测的标识与文件摘要、模型动作协议、物理投影量化码摘要、分派与实测复用序列。

## 从干净检出复跑

使用 Linux x86_64、RTX 5090、CUDA 12.8、Ninja 及兼容 C++ 编译器。Xubo 使用已安装的三个模型环境，记录的 PyTorch 为 `2.8.0+cu128`。仓库打包调度和 kernel 源码。模型权重、模型专用 Python 环境及原相机夹具通过 `WORKSPACE` 提供。

```bash
cd flashrt_a16/full_policy
workspace="$HOME/Code"
artifacts="$PWD/../build/full-policy-original"
runs="$PWD/../build/full-policy-results"
source "$workspace/docs/operations/paths.sh"
toolchain="$VLA_TOOLS_ROOT/envs/repro"
export PATH="$toolchain/bin:$PATH"
export CUDA_HOME="$VLA_CUDA_HOME"
export CUDAHOSTCXX="$toolchain/bin/x86_64-conda-linux-gnu-g++"
export CUOBJDUMP="$toolchain/lib/python3.11/site-packages/triton/backends/nvidia/bin/cuobjdump"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
bash build.sh "$artifacts"
for model in pi05 groot cogact; do
  python launch.py "$model" --check-only --workspace "$workspace" --artifacts "$artifacts"
  bash run_5090.sh "$workspace" "$artifacts" "$model" "$runs/$model"
done
```

构建输出和各模型结果应各用新目录。构建器生成 278 个主目录 fragment CUBIN，验证完整 ELF，并构建 canonical、Driver 装载及模型阶段 CUDA 库。原目录和偏置尾部目录共用按完整 SHA-256 索引的 CUBIN。启动器核验全部设备程序、原始数据和各模型依赖入口。Xubo 启动脚本共用两把 GPU 锁。

其他机器可以用各模型自己的 Python 3.11 环境直接运行 `launch.py MODEL --workspace WORKSPACE --artifacts ARTIFACTS --out OUT`，配置兼容的 NVCC/C++ 编译器和 CUDA 库路径，按 `reference/<model>/fixtures.json` 提供原观测文件。工作区应提供 `dependencies/mobiquant-vla` 中的原模型及资产组织。π0.5 使用 `routing_lab/jax-base-converted` 转换版 checkpoint，GR00T 使用 `models_native/weights/groot` 与原 DROID 和 Qwen 处理资产，CogACT 使用 `models_native/weights/cogact/checkpoints/CogACT-Base.pt`、原 tokenizer 和 Fractal 文件。原 FlashVLA、GR00T 与 CogACT 源环境及 FlashRT 接入前的适配器入口保留在模型环境内。各模型 `model-sources.json` 核对入口文件身份。针对另一台设备的 CUDA 移植需独立验证。

## 验收记录

每个模型包含关闭复用的基线和开启两级复用的组，并记录 eager 与 Graph。GR00T 和 CogACT 还保留仅替换投影的 `gemm_only` 组。每组含 9 个观测 × 2 次。权重准备、编译、Graph 预热和采样后 profiler 窗口均在计时外。计时从 CPU 观测至 CPU 动作返回。

`reproduction.json` 只有在输入身份、动作协议、位宽表、原 packed 权重、物理 kernel 选择和每条复用路径都与正式记录一致，并实际观察到两种复用和 Graph 重放后才写入。逐样本耗时、动作和 Graph profiler 记录留在各运行的输出目录。

[5090 三模型干净检出验收及原始样本](evidence/20261128-xubo-rtx5090/)
