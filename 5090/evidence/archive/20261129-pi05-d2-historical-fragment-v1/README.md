# Xubo RTX 5090 · π0.5 两带 D2 历史 Fragment 配对

[网页报告](report/index.html) · [配对样本](report/paired-timing.csv) · [实际 CUDA 分派](report/trace-dispatch.csv) · [GPU 阶段](report/gpu-stage-diagnostic.csv)

正式尝试 `historical-v1` 的 CPU P50／P90 从 16.775／17.006 ms 变为 20.315／22.114 ms。24 对均变慢，配对中位增加 3.653 ms（+21.87%），按请求重采样的 95% 区间为 +2.037 至 +5.337 ms。

图中历史参考臂为 `results/mobiquant/flashslice_20261127/native_runtime/results-fragment-padded/fragment_mixed-off`。附件与仓库原图的 SHA-256 一致，精确归档审计与图像指纹保存在 `provenance/`。原图 W4/W2 等多档静态 A16 方案的 CPU Graph P50 为 26.037 ms。此次将该臂的历史 Fragment CUBIN 接入最新两带 D2，沿用新 D2 的实时打分、锁定路线和当前输入。

配对冻结同一 checkpoint、八条双目观测和指令、逐请求噪声、55 槽路线与顺序。两组同进程交错各跑三遍，从 CPU 已解码观测计时到反归一化的 10×7 CPU 动作。两级复用关闭，实际执行十步去噪。GPU 阶段来自独立 CUDA event Graph，CUPTI 另外采集。FP8 的实际启动名称和几何逐请求比对。

候选从同一份 QG128 源权重拷贝并重排到历史 MMA Fragment 布局。权重值和 BF16 affine 参数保持一致。历史 CUBIN 与 executable SHA 逐投影查验，当前 Gemma 前缀仍运行 526 行，历史快照为 525 行。历史 Gate 和 Up 各用一支原始 CUBIN，输出通过 BF16 行拷贝进入原来合并的消费者。统计分别列出被替换的逻辑投影数与实际 Fragment 启动数。

实际替换了 3,172／3,268 次 NVFP4 逻辑投影，并执行 3,891 次逐符号匹配的历史 Fragment 内核。启用 SigLIP FFN 4352 物理尾部和 K32→128 动作输入。剩余的 96 次分别为视觉 patch 八次、视觉到语言投影八次和固定动作输出八十次。历史 patch 为稠密 BF16，历史视觉到语言投影只有 W8。动作输出为保持当前两带共用 A4 出口，沿用原 NVFP4。时序和 AdaRMS 表在计时前沿用原路径。

新增驻留 Fragment 权重、affine 和零偏置合计 1,382,863,872 字节（1.288 GiB）。两组 Gate/Up 拼接与 K32 输入填充的共享缓冲合计 34,638,336 字节（33.03 MiB）。两臂交错时均已完成 Fragment 预热，避免逐条计入重排开销。上一轮 28.144 ms 的通用 A16 候选实际替换了 2,992 次，覆盖集合不同。新版增加 SigLIP FFN 和动作输入，通用版曾覆盖视觉到语言投影。

原始远程目录为 `/home/xubo/Code/experiments/Results/comparison-xubo-5090/20261129-pi05-d2-historical-fragment-v1/`。历史图的原始 audit 已独立复制至本目录，Xubo 另有同名重跑目录。当前使用 Xubo 上经过 SHA 核对的历史 CUBIN 与宿主加载器，宿主加载器构建与图的原宿主文件有不同 SHA。

## 复跑

```bash
run=/home/xubo/Code/experiments/Results/comparison-xubo-5090/20261129-pi05-d2-historical-fragment-v1
bash "$run/source/pi05/run_pair.sh" "$run" historical-fresh historical
```

将新尝试同步至本地后，在 `D:/Code/VLA` 使用已有环境。

```powershell
$run = 'results/mobiquant/comparison_xubo_5090/20261129-pi05-d2-historical-fragment-v1'
.venv/Scripts/python.exe "$run/source/common/report_historical_fragment.py" $run --attempt arms/pi05/historical-fresh
```
