# Xubo RTX 5090 整模验收

三模型从干净 Git 检出运行，使用 PyTorch 2.8.0+cu128 和 CUDA 12.8。278 个 fragment ELF 逐字节匹配原件，canonical CUBIN SHA-256 与原分派记录相同。整模 wrapper 证明 FlashRT 调度与复用控制器均从本包加载。

| 模型 | 固定观测 | Graph 加两级复用样本 | 验证记录 | 原始耗时 |
| --- | ---: | ---: | --- | --- |
| π0.5 Base | 9 | 18 | [JSON](pi05.json) | [CSV](pi05-samples.csv) |
| GR00T N1.7-3B DROID | 9 | 18 | [JSON](groot.json) | [CSV](groot-samples.csv) |
| CogACT Base | 9 | 18 | [JSON](cogact.json) | [CSV](cogact-samples.csv) |

JSON 内的动作差与历史同观测、同重复的 Graph 加两级复用组逐一配对。当前和历史的输出形状一致，数值存在运行间浮点差异。复现验收检查观测身份、动作协议、量化权重摘要、原 A16 路径、复用决策和动作有限值。

[构建和源码身份](build.json) · [278 个 ELF 的校验记录](fragment-rebuild-receipt.json)
