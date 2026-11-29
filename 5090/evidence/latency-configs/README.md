# QMQ RTX 5090 延迟对照

[对照图与逐组数据](index.html) · [SVG](latency.svg) · [PDF](latency.pdf) · [PNG](latency.png)

[原生 CUDA Graph 单独复测](../cuda-graph-only/) 单独记录关掉 `torch.compile` 后的端到端延迟。

![RTX 5090 上 π0.5、GR00T 与 CogACT 的四组整查询延迟](latency.png)

图中四组为原生 Eager、参考加速、关复用 D2 和开复用 D1。参考组使用原生 CUDA Graph，CogACT 柱取自 24 条 CogACT-Base 计时。其余三组的 CogACT 柱使用 CogACT-LIBERO；D1/D2 中，π0.5 与 GR00T 走 Fragment，CogACT-LIBERO 走实时混合路由。[CogACT 参考组原始计时](raw/native/cogact/B/samples.json)

π0.5、GR00T 及 CogACT-Base 的参考值沿用 Xubo `qmq-chart-20261129.2` 的实测，每组 8 个冻结请求各测 3 遍。`guanweifan/CogACT-LIBERO` 的三组图示值各取 20 个冻结请求，每个请求测 5 遍。所有延迟都是 CPU 到 CPU，柱高和刻线分别表示 P50 和 P90，单位为毫秒。[历史模型配置表](../archive/20261129-libero-three-model-reuse-v1/provenance/models.md) · [CogACT-LIBERO 证据](../cogact-libero/) · [CogACT-LIBERO 完整实验汇总 CSV](cogact-libero-summary.csv)

CogACT-LIBERO 的原生 Eager 与固定语言 FP8 在一个进程交错计时，混合 D1 和 D2 在另一个进程交错计时。`configuration.json` 固定执行配置、样本路径及冻结输入 SHA-256。`raw/` 与 `provenance/` 保存历史样本、设备证据、命令和重试记录。生成器核对各自的冻结输入与逐查询身份，再重算分位数。

历史 NVFP4 D1/D2 样本也已归档。主图的 π0.5 与 GR00T 使用 Fragment 数据。[NVFP4 补测](raw/nvfp4/) · [逐样本核验](provenance/sample-audit.json)

历史 CogACT-Base 数据保留在原汇总和独立复用优化档案。[历史汇总 CSV](summary.csv) · [历史逐查询 CSV](raw.csv) · [CogACT-Base 复用优化](../cogact-reuse-opt/)

## 从原始样本重画

在仓库根目录使用 Python 3.11+、NumPy、Matplotlib 和中文衬线字体。Windows 可使用系统宋体，Linux 可使用 Noto Serif CJK SC。

```bash
python3 5090/evidence/latency-configs/make_figure.py
```

可用 `--output` 写入独立目录，用 `--font` 指定 `.ttf` 或 `.otf`。倍数以同一模型的 Eager 或参考 P50 除以候选 P50。分位数描述各自的实测查询分布。

## 在 Xubo 重跑历史 Fragment 对照

使用 [5090 模型环境](../../original/README.md)。原生模型入口从 `20261128-v1` 的固定 Xubo 前端加载检查点和资产。复用 `20261129-libero-three-model-reuse-v1/inputs`，按 `provenance` 中的路径、命令和装载补丁将原生 A/B 输出到新目录。QMQ Fragment 两臂从仓库根目录启动，实验使用默认 `joined` π0.5 配置。

```bash
python3 5090/original/run.py --campaign latency --model all --router archived \
  --extension 5090/fragment/stage.py --output /tmp/qmq-fragment-chart-new
```

运行器通过共享锁依序使用 GPU。D1 与 D2 执行真实 GPU 打分，在相同冻结位宽下比较残差复用。`--router live` 的未锁定延迟收录在 [实时路由实验页](../index.html#live-router)。

CogACT-LIBERO 的单独运行入口和冻结请求见 [CogACT-LIBERO 证据](../cogact-libero/)。
