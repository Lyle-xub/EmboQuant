# QMQ RTX 5090 工程记录

## CogACT-LIBERO 固定语言 FP8 与四档路由

`guanweifan/CogACT-LIBERO` 单独从发布权重生成 QG128 位面。Llama 的七类投影固定 FP8，51 个视觉块和 10 个动作主干步沿用 exact-v8 的打分器与校准表，每次重放记录实际选档。P50 为关复用 35.207 ms、开复用 32.235 ms。前八个动作上两臂有 130/800 次夹爪分歧。主图按各自的模型、参考配置与冻结样本展示延迟，CogACT-Base 的原始与 Fragment 实验仍可通过原入口复现。 [CogACT-LIBERO 源码](cogact-libero/) · [原始证据](evidence/cogact-libero/) · [原 CogACT-Base Fragment](fragment/)

## 原调度与数据

保留两组 Xubo 闭环源码和原始报告。按原实验的冻结观测、噪声和复用规则重新执行三个模型，计时窗口从 CPU 观测输入到 CPU 动作返回。闭环使用最新观测，单独保留任务成功、运行轨迹和查询计时。开环的冻结输入复跑与未锁定的实时 GPU 分派分别出具采样。

## Fragment 投影与 Graph

固定历史 `fragment_mixed-off` 的 CUBIN 全文件 SHA-256、可执行段 SHA-256 和入口符号。先从同一 QG128 位面离线准备 W2/W4 的 A16 物理布局。运行时保留路由、复用、注意力和 W6/W8 FP8 路径。布局补齐使用归档 CUBIN 几何，补齐区域的仿射和输入为零。偏置在投影或原消费者中按原边界加一次。

π0.5 使用合并的 Gate/Up 输出。GR00T 与 CogACT 在低位宽分支合并 SwiGLU 或 GeLU 与 BF16 输入写回。GR00T 原有 FP8 双槽预取提前生成下一投影，预取计划跳过已离线准备的 Fragment 分支。历史 CUBIN 在 Graph 捕获前加载，各捕获流有独立归约缓冲。补齐临时区由对应捕获分支初始化。 [FlashRT-PAI 的算子融合与启动重叠](https://arxiv.org/html/2610.24349v2#S3)

## 计时与判定

三模型均在 Xubo 实体 RTX 5090 上运行。π0.5 配对比较在同一进程中交换后端。GR00T 与 CogACT 使用同一冻结输入协议，在独立进程中测量。CUPTI 的实际 kernel 事件用于确认执行了历史入口符号以及查询内的 NVFP4 覆盖。A16 激活与 NVFP4 激活的数值差异随附在验证文件中。Fragment 的闭环成功率与 Thor 的 QMQ 数字本轮尚未测量。 [数据和核验](evidence/index.html)

未锁定复测在实际计时的 CUDA Graph 内记录分支标记。选择和执行核验在计时窗口外进行。首次 GR00T 和 CogACT 未锁定实验使用独立 Graph 比较路线，观察到差异，后续试验改用同一 Graph 的设备证据。干净的 GitHub 检出通过三个实验配置的 staging、全部 Bash 语法和随附 SHA-256 校验。工作区 Vec-LUT 与 MoBiQuant 两套测试合计 3,784 通过、100 跳过。跳过项包括共享内存上限、多 GPU 和未构建的原生扩展。

π0.5 集成版的动作输出改用 BF16 后，第一次 W6 预热挂在未消费的 A8 激活上。终端 AdaRMS 改为直接输出 BF16，满足固定 Fragment 动作输出层的输入契约。修复后默认调度和可选 PAI 消费者的四档预热、归档 D1/D2 和未锁定 D2 均通过。可选消费者的四组 BF16 算子测试逐位一致，整查询计时作为独立运行记录。 [未锁定实测](evidence/index.html#live-router)
