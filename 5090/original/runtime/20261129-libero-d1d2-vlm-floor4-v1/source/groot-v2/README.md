# GR00T VLM 最低位宽 W4

以 `20261129-libero-d1d2-task-success-v1/source/groot` 的 exact-v8 闭环配对为基线。本轮将视觉 block 9–14 和语言 block 6–9 的 52 个 W2 投影改为 W4，10 个锁定路由槽随之变化。视觉、语言共 40 个 GPU 路由槽的 W2 条件候选会执行 W4 分支。动作头视觉语言自注意力、四步 DiT 的 [8, 4, 4, 8] 位宽和 D1 两级残差复用均沿用基线。源 checkpoint、QG128 位面、校准阈值和已选内核保持原配置。

闭环协议沿用 LIBERO-10 任务 0 和 9、每个任务初态 0–4、520 步上限、每次查询执行动作块前 8 步。两臂在相同初态、种子和逐查询噪声下分别驱动物理仿真。

```bash
bash source/groot-v2/run.sh "$PWD" floor4-v2 0
bash source/groot-v2/run.sh "$PWD" floor4-v2 9
/home/xubo/Code/dependencies/mobiquant-vla/models_native/grenv/bin/python \
    source/groot-v2/verify_rollout.py "$PWD" floor4-v2
python3 source/groot-v2/verify_projection_floor.py "$PWD" floor4-v2
```

每次计时回放后从 GPU scorer 读取实际锁定 route 选择。每任务另有带条件分支设备回执的审计回放和 CUPTI 原始轨迹。两份凭据检查 52 个投影促升、40 个 VLM 槽 W2 候选重定向、每次实际请求 10 个促升和零 W2 packet。逐回合保留原始动作、实际物理控制和残差来源。
