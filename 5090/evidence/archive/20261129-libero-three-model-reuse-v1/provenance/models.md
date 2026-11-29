# RTX 5090 LIBERO 推理配置

三个模型的测试观测均取自 LIBERO，batch size 均为 1。

| 模型 | 原模型 checkpoint | 相机与输入 | 推理参数 |
| --- | --- | --- | --- |
| π0.5 LIBERO | OpenPI `gs://openpi-assets/checkpoints/pi05_libero` | 前视＋腕部双路 RGB，224×224，使用任务文本指令 | 内部动作形状 `10×32`，10 步去噪，返回 `10×7` |
| GR00T N1.7-3B LIBERO | NVIDIA `nvidia/GR00T-N1.7-LIBERO/libero_10`（拟采用） | 前视＋腕部双路 RGB，机器人状态与任务文本指令，embodiment 为 `libero_sim` | 内部动作形状 `40×132`，4 步去噪，返回 `16×7` |
| CogACT Base | `CogACT/CogACT-Base`，修订 `6550bf0992f162fc5d74f14ffee30771a9433363` | 单路前视 RGB，使用任务文本指令 | 内部 16 个动作槽，DDIM 10 步，CFG 1.5，返回 `16×7`，沿用现有输出反归一化 `fractal20220817_data` |
