# QMQ RTX 5090 四组延迟对照

[对照图与逐组数据](index.html) · [SVG](latency.svg) · [PDF](latency.pdf) · [PNG](latency.png)

[原生 CUDA Graph 单独复测](../cuda-graph-only/) 单独记录关掉 `torch.compile` 后的端到端延迟。

![RTX 5090 上三模型四组 P50 延迟对照](latency.png)

四组分别是原生 Eager、原生 CUDA Graph 参考、QMQ Fragment 关复用 D2 和开复用 D1。使用 Xubo `qmq-chart-20261129.2` 实体 RTX 5090 复跑数据。三个模型共用一份冻结 LIBERO 输入。每组 8 条请求各跑 3 遍，计时从已解码的 CPU 观测到 CPU 动作返回。 [模型配置表](../archive/20261129-libero-three-model-reuse-v1/provenance/models.md)

`configuration.json` 固定四组的执行配置、样本路径及冻结输入 SHA-256。`raw/` 保存 Xubo 原样返回的样本和设备运行证据，`provenance/` 保存命令、文件 SHA-256、GPU 信息、路径和重试记录。脚本核对每组的 24 个查询身份与冻结输入字节，再直接从逐查询时间计算 P50、P10、P90、P95 和提速倍数。

同轮附带 NVFP4 版的 D1/D2 原始样本。上图选择 Fragment 版。 [NVFP4 补测](raw/nvfp4/) · [逐样本核验](provenance/sample-audit.json)

CogACT Fragment 的开复用和关复用 P50 分别为 36.024 和 35.973 ms。按同一请求配对，开复用减关复用的中位差为 −0.002 ms，两臂各快 12 次。开复用跳过了 240 个去噪步中的 84 次 DiT 块计算，视觉、语言和 DDIM 更新仍执行。 [开复用样本](raw/fragment/cogact/D1/samples.json) · [关复用样本](raw/fragment/cogact/D2/samples.json)

同进程交错复测观测到约 1.9 ms 的配对收益。后续缓存优化及阶段诊断另行归档。 [CogACT 复用优化](../cogact-reuse-opt/)

## 从原始样本重画

在仓库根目录使用 Python 3.11+、NumPy、Matplotlib 和中文衬线字体。Windows 可使用系统宋体，Linux 可使用 Noto Serif CJK SC。

```bash
python3 5090/evidence/latency-configs/make_figure.py
```

可用 `--output` 写入独立目录，用 `--font` 指定 `.ttf` 或 `.otf`。图内倍数为同一模型的原生参考 P50 除以候选 P50。表内 P10–P90 是测量分布的描述性百分位。

## 在 Xubo 重跑 GPU

使用 [5090 模型环境](../../original/README.md)。原生模型入口从 `20261128-v1` 的固定 Xubo 前端加载检查点和资产。复用 `20261129-libero-three-model-reuse-v1/inputs`，按 `provenance` 中的路径、命令和装载补丁将原生 A/B 输出到新目录。QMQ Fragment 两臂从仓库根目录启动，实验使用默认 `joined` π0.5 配置。

```bash
python3 5090/original/run.py --campaign latency --model all --router archived \
  --extension 5090/fragment/stage.py --output /tmp/qmq-fragment-chart-new
```

运行器通过共享锁依序使用 GPU。D1 与 D2 执行真实 GPU 打分，在相同冻结位宽下比较残差复用。`--router live` 的未锁定延迟收录在 [实时路由实验页](../index.html#live-router)。
