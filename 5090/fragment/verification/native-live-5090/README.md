# GR00T 与 CogACT 未锁定路由复测

实体 RTX 5090，8 个冻结请求各 3 遍。D2 保留完整去噪步。实时 GPU scorer 直接选择条件分支，每次计时重放的设备标记核对实际位宽。GR00T 每条检查 48 槽，CogACT 检查 93 槽。CUDA 标记包含在计时窗口，标记读回在窗口外。

- [GR00T 计时](groot/run/latency-summary.csv) · [24 条分派](groot/run/arms/groot/qmq/live-router-samples.json)
- [CogACT 计时](cogact/run/latency-summary.csv) · [24 条分派](cogact/run/arms/cogact/qmq/live-router-samples.json)

首次尝试在两个独立捕获的 Graph 之间比较实时路线，分别在 GR00T 请求 1 和 CogACT 请求 0 出现差异。随后在实际计时的同一 Graph 内核对选择与执行，两个模型均通过。 [首次日志](../native-live-first-attempt/)
