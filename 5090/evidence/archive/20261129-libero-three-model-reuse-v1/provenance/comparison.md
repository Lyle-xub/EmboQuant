# RTX 5090 LIBERO 推理对比配置

在 Xubo RTX 5090 和 NVIDIA Thor 上测试 π0.5 LIBERO、GR00T N1.7-3B LIBERO 和 CogACT Base。每个模型的各组均采用 [模型配置表](README.md) 中的 checkpoint、相机与推理参数，并用同一批 LIBERO 观测、指令、初始噪声和观测顺序。

| 组别 | 对比配置 | π0.5 LIBERO | GR00T N1.7-3B LIBERO | CogACT Base |
| --- | --- | --- | --- | --- |
| A | **原生模型 Eager**。使用我们的推理参数和原生模型入口，沿用原生精度，使用未量化权重 | 计划 | 计划 | 计划 |
| B | **原生模型 16-bit ＋ `torch.compile` ＋ CUDA Graph**。使用同一源 checkpoint 和同一推理参数，按模型记录实际 FP16 或 BF16 dtype、编译和 Graph 捕获范围 | 计划 | 计划 | 计划 |
| C | **上游 FlashRT 16-bit**。使用该设备和模型公开的 16-bit 入口，采用其原生调度和默认内核。按实际执行记录 FP16／BF16 精度和 Graph 范围 | 计划，核验 16-bit 路径 | 计划，核验 16-bit 路径 | 待确认公开的 FlashRT 16-bit 入口。上游支持列表未列出 CogACT |
| D1 | **Xubo 5090 的 SBQ＋MoBiQuant 实时 GPU router，开启两级动态复用**。开启同精度相邻去噪步残差复用与同序列跨查询残差复用 | π0.5 两带版，开复用 | GR00T exact-v8，开复用 | CogACT exact-v8，开复用 |
| D2 | **同一 Xubo 5090 方案，关闭两级复用**。每次查询执行完整去噪 | π0.5 两带版，关复用 | GR00T exact-v8，关复用 | CogACT exact-v8，关复用 |

计入 C 的路径须实际使用上游 FlashRT 的未量化 16-bit 推理，按各设备公开入口核验 FP16／BF16 的算子分派。此前的 FP8、NVFP4 以及 FP8 KN／NK 布局记录归为历史诊断。

## SBQ 前端

SBQ 指 West 的专用 FlashRT 整查询前端，覆盖模型专用视觉、前缀和动作去噪，使用预分配设备缓冲区和已验证的算子融合。

### Xubo RTX 5090 的 D1／D2

以下更新只适用于 Xubo 实体 RTX 5090。Thor 沿用此前独立的 SBQ 专用前端、原 A16 MoBiQuant 和 D1／D2 两级复用语义。5090 按「实时 GPU router、单份共享 QG128、冻结输入且通过数值核验」选定逐模型方案。

| 模型 | D1 与 D2 共用的 5090 路径 | 关复用复跑锚点 |
| --- | --- | --- |
| π0.5 LIBERO | West 专用 FlashRT `Pi05Pipeline`，单份 QG128、实时 GPU router、两槽转码，W6/W8 Gate/Up 两带原生 FP8 GEMM、低位 A4 epilogue、整形状 Down，沿用原去噪融合与校准表。`20261129-pi05-qg128-gate-band/source/pi05_qg128_gate_band.sh` 的 `gate-two-bands` | [paired-v2](comparison-xubo-5090/20261129-pi05-qg128-gate-band/arms/pi05/paired-v2/actual-config.json)，16.789 ms，55 个路由槽 |
| GR00T N1.7-3B LIBERO | West 指针 SBQ，单份 QG128、首选 IF／备用三档的 GPU router、双流两槽、分带 SwiGLU、逐包校验通过的向量转码，A16 DiT QKV 共用输入转换及 O／Down 转换、bias、残差和归一化融合。`20261129-router-flashrt-w8/source-fpflags`，库和开关见 [experiments-v8.sh](comparison-xubo-5090/20261129-router-flashrt-w8/experiments-v8.sh) | [exact-v8](comparison-xubo-5090/20261129-router-flashrt-w8/arms/groot/router-exact-v8/QG128-full/config.json)，22.328 ms，48 个路由槽 |
| CogACT Base | West CogACT SBQ，单份 QG128、首选 IF／备用三档的 GPU router、逐包校验通过的向量转码、分带 SwiGLU、逐形状调优 cuBLASLt FP8、34 行 A16 DiT 残差／LayerNorm 融合。`20261129-router-flashrt-w8/source-fpflags`，库和开关见 [experiments-v8.sh](comparison-xubo-5090/20261129-router-flashrt-w8/experiments-v8.sh) | [exact-v8](comparison-xubo-5090/20261129-router-flashrt-w8/arms/cogact/router-exact-v8/QG128-full/actual-config.json)，32.075 ms，93 个路由槽 |

配对使用同 checkpoint、LIBERO 观测、指令、初始噪声、请求顺序、逐投影及去噪步位宽路线、位面、精度组合、kernel、调优选择和其余优化。冻结请求归档 SHA-256 为 `cf339eb3536d32fccc42bea3ac484b0f5c2f3edb571cb13167f053e3a9ef9c5f`。配对计时锁定同一份归档位宽路线。实时 GPU 打分和计算分支实际执行，解锁四档作为补充核验，复用步与计算步分别记录。CogACT 两组共用同一已选 FP8 GEMM 算法缓存或等价的冻结配置，并以 Graph 轨迹核验。

D1 以本请求、同精度和有效残差来源动态判定相邻步及跨查询复用，每条序列开始重置缓存。逐查询记录两级命中数、步号、来源序列／请求／步号、位宽和真实 Graph 回放。D2 两级命中为零并执行全部去噪。表内毫秒值是历史关复用复跑锚点。新 D1/D2 均进入新的 5090 结果目录，核对实际动作槽、输出形状、动作误差和每组实测状态。

主测量从已解码的 CPU 观测到 CPU 动作返回。权重加载、量化准备、编译、Graph 捕获和预热单独记录。只有实际同时执行 `torch.compile` 和 CUDA Graph 的测量才计入 B。

- [FlashRT 公开模型与默认入口](https://github.com/flashrt-project/FlashRT/blob/main/README.md#supported-models)
- [FlashRT 公开 16-bit 入口](https://github.com/flashrt-project/FlashRT/blob/main/USAGE.md#rtx-full-fp16-path-pi05--groot)
