# GR00T LIBERO-10 闭环配对

复用 Xubo 旧跑批 `20261129-libero-three-model-reuse-v1/source/groot` 的 exact-v8 专用指针前端、实时 GPU scorer、原条件子图和双层复用控制器。每个任务单独预热一套固定指令的 Graph，D1／D2 共用同一份 QG128、位宽表 [8, 4, 4, 8] 及内核。启动时逐权重核对打包哈希、West 前端及计划。使用原有两把 Xubo GPU 锁。

以 Isaac-GR00T 公布的 LIBERO 观测和 gripper 变换，将每个 16 × 7 动作块的前 8 个动作送入仿真。每个物理步读取 MuJoCo 的任务成功判据，最早成功或 520 步结束。每个 episode 独立重置两级残差缓存。相邻查询条件由策略收到的连续观测编号判定，物理时间戳另存为 `sim_step`。

GR00T Xubo 跑批命令

```bash
bash source/groot/run.sh "$PWD" paired-v1 0
bash source/groot/run.sh "$PWD" paired-v1 9
/home/xubo/Code/dependencies/mobiquant-vla/models_native/grenv/bin/python \
    source/groot/verify_rollout.py "$PWD" paired-v1
```

每个 episode 保存每查询的噪声种子和 BF16 字节哈希、缓存命中来源、五次 Graph 回放计划和完整动作块。动作归档保存实际物理控制、末端执行器轨迹与终态。另存各任务的 CUPTI 审计，核对两组各 48 个 scorer kernel。在被审计的实际跨查询命中步上，D1／D2 分别启动两次与四次 DiT。共同预检的相机图像以策略输入方向保存哈希。GR00T episode 的相机哈希针对原始渲染，D1／D2 的原始相机哈希逐初态相同。
