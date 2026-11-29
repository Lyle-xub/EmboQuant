# QMQ RTX 5090 实验数据

[查看网页](index.html) · [整查询延迟对照](latency-configs/) · [闭环逐查询计时 CSV](closed-loop-query-timings.csv)

主图展示 π0.5、GR00T 与 CogACT-LIBERO。CogACT-LIBERO 有 20 条真实观测，每条配对测量五次。原 CogACT-Base 的 24 条冻结请求复测及后续 Fragment 缓存实验独立归档。 [CogACT-LIBERO 计时、动作和实际分派](cogact-libero/) · [CogACT-Base Fragment 记录](cogact-reuse-opt/)

`archive/` 保留 Xubo 报告文件、原始开环计时样本和对应核验凭据。每组 `included.sha256` 核验此处随附的文件。两组闭环目录另外提供 `mirror.sha256`，记录本地镜像的完整实验文件指纹，排除 Python 字节码缓存。逐回合动作、轨迹和完整 GPU 取证可按目录名从 Xubo 原始档案查阅。归档报告中指向完整实验的链接按原样保留。

```bash
archive=/home/xubo/Code/experiments/Results/comparison-xubo-5090
python export_closed_loop_timings.py "$archive" closed-loop-query-timings-new.csv
for run in archive/*; do (cd "$run" && sha256sum -c included.sha256); done
```

闭环 CSV 的每行保留模型、臂、初态、查询索引、原始计时字段和原文件路径。π0.5 的 `wall_ms` 包括准备 GPU 输入、请求内位宽写入、CUDA Graph replay 和 CPU 动作读取，Graph 捕获单独记录。GR00T 的 `time_ms` 包括 `session.query` 和尾部 CUDA 同步。CogACT 的 `query_ms` 来自 `engine.query` 边界，并记录新增 Graph 数。π0.5 在首次成功后继续采集的 D2 参考查询保留 `after_first_success=True` 的标识。最低 W4 的 CogACT 取同进程算法缓存的 `original` 和 `floor4`，两份源都位于最低 W4 归档。

开环计时见 [`summary.csv`](archive/20261129-libero-three-model-reuse-v1/report/summary.csv)。它从已解码的 CPU 观测计时至 CPU 动作返回，每臂按同一顺序跑 8 条请求、重复 3 遍。锁定配对位宽的运行仍执行实时 GPU 打分和设备分派。原闭环中 π0.5 D2 从新观测直接选择位宽，D1 复用同编号 D2 参考位宽并执行原打分。GR00T、CogACT 的闭环数值来自锁定 VLM 位宽的实验配置。实时 router 为参考实现，后续需要替换。上线替换时应分别验证 live 与配对 replay 的实际 GPU 位宽和动作步。

历史 Fragment 配对只在 π0.5 的冻结请求中可与该轮 NVFP4 基线直接比较。GR00T 和 CogACT 的旧 Fragment 整模记录使用各自的旧前端、观测和采样协议。
