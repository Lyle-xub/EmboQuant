# GR00T exact-v8 配对复跑

D1 与 D2 在同进程加载一次 LIBERO checkpoint，建立同一份 QG128 位面与 [8, 4, 4, 8] 去噪位宽计划。前缀和每步动作的 GPU 打分都保留。D1 命中时，对应的 CUDA Graph 条件子分支执行缓存残差加法，然后执行原动作解码更新。其余分支执行原 32 个 DiT block。D2 执行四步 DiT，保留 exact-v8 的 K/V 准备和内核调优。

相邻复用以本请求上一物理步实际产生的残差为来源。跨查询复用要求同序列的连续请求和帧、接近的 RGB 与状态、同一步号及相同逐投影位宽签名。序列首清空控制器，缓存只记录实际新算的来源。流程沿用历史控制器的跨查询候选前两步及 RGB／状态阈值 0.10／0.35。

共测八个冻结请求、三次重复。两组按原顺序执行序列内请求，重复之间交替先测组别。计时覆盖 CPU 观测预处理、Graph 回放和解码后 CPU 动作。额外的审计回放收集设备真实条件分支，CUPTI 核验序列首请求和发生跨查询命中的请求。四档解锁以独立校准和审计运行验证。

在 Xubo 新结果目录运行以下命令。启动器使用原有两把共用 GPU 锁。

```bash
bash source/groot/run-pair.sh "$PWD" router-reuse-v1
python3 source/groot/verify-comparisons.py "$PWD"
```

原报告保留 exact-v8 关复用 22.327946 ms。新 D2 CPU 到 CPU 中位数为 23.878001 ms。两期首个冻结请求的 CUPTI 均包含五次 Graph 回放和相同的 5,278 个 kernel（逐符号计数相同），首尾 GPU kernel 窗口为 22.144／22.127 ms。安装清单和真实权重转码逐包核验文件与锚点逐字节相同。相关哈希位于 `provenance/groot-underlying-controls-and-anchor.json`。
