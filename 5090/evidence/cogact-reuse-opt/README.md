# CogACT Fragment 复用优化 · RTX 5090

[实测报告和原始样本](index.html)

所有测量使用同一张 Xubo RTX 5090、CogACT Base 检查点和原图的八条冻结 LIBERO 请求。D1 使用原来的相邻步及跨查询残差规则，D2 完整计算每一步。计时从 CPU 观测到 CPU 动作。以请求交错的 64 对无插桩样本比较整查询延迟，另取八对 CUPTI 轨迹定位阶段开销。 [原图配置](../latency-configs/)

| 配置 | 采样顺序 | D1 P50（ms） | D2 P50（ms） | 配对 D1−D2 中位数（ms） |
| --- | --- | ---: | ---: | ---: |
| 原路径 | 分组，各 24 次 | 36.086 | 35.929 | — |
| 原路径 | 交错，64 对 | 36.320 | 37.984 | −1.908 |
| 512 MiB 预算的 FP8 权重缓存 | 分组，各 24 次 | 35.512 | 35.372 | — |
| 512 MiB 预算的 FP8 权重缓存 | 交错，64 对 | 35.514 | 37.377 | −1.897 |

原路径的交错控制独立复跑为 D1 **36.182 ms**、D2 **37.887 ms**，配对中位数 **−1.867 ms**。同进程改用交错顺序时，主要变化在 D2 的绝对延迟；两个顺序都是实测结果。64 条 D1 查询共保留 64 次相邻命中、160 次跨查询命中。 [交错控制](raw/stock-and-prompt/run/arms/cogact/qmq/interleaved/summary.json)

## 阶段诊断与改动

- CUPTI 的独立窗口里，原路径 D1/D2 前缀中位时间为 **30.343/30.290 ms**，首个 DiT 路由到 GPU 输出为 **4.201/6.008 ms**。前缀每次都执行。跨请求残差复制累计为 **0.00215 ms/查询**。该轨迹支持 DiT 复用确实生效，复用前后的主要工作量依然是前缀。 [阶段样本](raw/stock-and-prompt/cupti-phases-complete.json)
- **FP8 权重缓存。** 捕获前为九个视觉和语言前缀权重包预编码，并与原转换输出逐字节核对。实际额外常驻 **511.266 MiB**。未缓存的布局和位宽按原路径转码。CUPTI 每条少 14 次转码。D1 转码合计 **3.220→2.638 ms**，前缀 **30.343→29.739 ms**。交错 D1 P50 比两次独立原路径实测低 **0.668–0.806 ms**。 [字节核验](raw/packet-512/run/provenance/cogact-fp8-packet-cache.json) · [CUDA 取证](raw/packet-512/cupti-phases-complete.json)
- **提示词 token 缓存。** 重复指令复用已生成的 token ID，摄像头图像仍每次转换。八条请求的 token 和图像张量逐位一致。使用同一批 Graph，64 对开复用查询的候选减原路径中位数为 **−0.139 ms**，P10–P90 为 **−0.286 至 +0.009 ms**。原路径 A/A 自身出现 7 个夹爪离散输出差异，缓存 A/B 出现 9 个，连续动作 MAE 分别为 0.00156 和 0.00160。 [输入核验和 A/A 对照](raw/stock-and-prompt/run/arms/cogact/qmq/candidate-pair/summary.json)
- **残差直写。** 64 对的配对中位差约为 **0 ms**。保留原始计时及动作数据。 [残差直写对照](raw/residual-direct/run/arms/cogact/qmq/candidate-pair/summary.json)

这些延迟来自锁定位宽的冻结开环查询。两项可选改动分别计时。各轮分组结果和逐次样本在 `raw/` 中，并以 Xubo 的 SHA-256 清单核验。

## 运行

在仓库根目录使用原有 Xubo [模型和运行环境](../../original/README.md)，每次选择一个新输出目录。默认 Fragment 启动器可启用已实测的 FP8 权重缓存。

```bash
QMQ_COGACT_FP8_PACKET_CACHE_MIB=512 python3 5090/original/run.py \
  --model cogact --campaign latency --router archived \
  --extension 5090/fragment/stage.py --output /tmp/qmq-cogact-packet-512
```

改用 `QMQ_COGACT_PROMPT_TOKENS=1` 可启用重复提示词 token 缓存。下面的入口执行无插桩的交错复测，随后单独输出 CUDA 轨迹。

```bash
QMQ_FRAGMENT_STAGE="$PWD/5090/fragment/stage.py" QMQ_COGACT_DIAG_CLOCK=0 \
python3 5090/original/run.py --model cogact --campaign latency --router archived \
  --extension 5090/evidence/cogact-reuse-opt/diagnostic/stage.py \
  --output /tmp/qmq-cogact-paired-new
```

用同目录的 `diagnostic/stage_prompt.py` 作为扩展可复现 token 缓存的同进程 A/A 和 A/B 核验。
