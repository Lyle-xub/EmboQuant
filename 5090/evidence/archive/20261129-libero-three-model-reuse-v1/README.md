# Xubo RTX 5090 三模型 LIBERO 配对复测

[网页报告](report/index.html) · [汇总 CSV](report/summary.csv) · [逐次样本](report/samples.csv) · [配对差](report/paired-timing.csv)

冻结配置、模型表和观察归档见 `provenance/frozen.sha256`。三条 D1/D2 运行入口均通过已存在的 `mobiquant-vla/gpu-bench.lock` 和 `native-graph/gpu.lock`，使用同一张实体 RTX 5090。每臂八个冻结请求依序回放三遍。权重加载、打包、编译、Graph 捕获、预热和性能取证分别记录。

## 复现

原始 Xubo 目录为 `/home/xubo/Code/experiments/Results/comparison-xubo-5090/20261129-libero-three-model-reuse-v1/`。从其中执行以下命令，复跑时选用新的尝试后缀。

```bash
run=/home/xubo/Code/experiments/Results/comparison-xubo-5090/20261129-libero-three-model-reuse-v1
cd "$run"
sha256sum -c provenance/frozen.sha256
bash source/pi05/v2/run_pi05_reuse.sh "$run" pi05-reproduce-v1
bash source/groot/run-pair.sh "$run" groot-reproduce-v1
bash source/cogact-v4/run_reuse_pair.sh "$run" cogact-reproduce-v1
```

CogACT v4 的入口同时生成按臂分开和按请求交错的计时。v3 为主表的归档版本。v3 的保存后取证脚本修正了联合 Kineto 轨迹的标注选择，采用 CPU `user_annotation` 时间段。原始联合轨迹、计时和动作均由同一进程产生。

```bash
source /home/xubo/Code/docs/operations/paths.sh
py="$VLA_SHARED_ROOT/models_native/grenv/bin/python"
"$py" source/common/audit_controls.py "$run" --snapshot
"$py" source/common/verify_pair.py "$run" --attempt pi05=pi05-reproduce-v1 \
  --attempt groot=groot-reproduce-v1 --attempt cogact=cogact-reproduce-v1
```

重新生成本次归档的网页和矢量图时，使用默认尝试名重新运行 `verify_pair.py`，再在含 NumPy 和 Matplotlib 的 Python 环境运行绘图脚本。

```bash
python source/common/report_comparison.py "$run"
```

## 核验与证据

- `arms/pi05/paired-v2/` 保存两带版的样本、实际输入、分支、动作和 CUDA 轨迹。D2 与锚点动作逐位一致。`paired-v1/` 保存残差 Python 模块缺失的尝试日志。v2 直接绑定已存在的 SBQ 残差库。
- `arms/groot/router-reuse-v1/` 保存 GR00T 的 Graph 分派、权重安装、实时路由、动作和逐查询残差来源。`provenance/groot-underlying-controls-and-anchor.json` 对比实际权重、CPU 计时和锚点 CUDA kernel 轨迹。
- `arms/cogact/reuse-pair-v3/` 保存同进程已冻结 FP8 算法的两臂计时、动作和联合 CUDA Graph 轨迹。v1 动作逐位一致的断言失败，保留当时计时和输出。v2 的第二个 Kineto 会话遇到 CUDA 700，保留其失败轨迹和已完成的 D2 证据。v3 通过一次联合 profiler 回放和保存后取证完成核验。
- `arms/cogact/reuse-pair-v4/` 保存按臂分开的复测和 64 对请求交错的补测。两个实验采用相同的路由、内核和已冻结的 FP8 缓存。回放顺序改变了 D1/D2 延迟差的方向。
- `controls/` 保存核验通过的历史 A/B/C 原始样本及证据副本。`provenance/abc-audit.json` 记录原始路径和文件 SHA-256。CogACT C 的 FP16 和关闭 FP8 两种入口均在公开注册表返回 `Unknown config: cogact`，见 `provenance/cogact-public-16bit-recheck.json`。
- `provenance/d-pair-audit.json` 交叉核对了三模型的冻结输入、动作、逐步实际计算和残差来源。动作误差是在冻结开环请求中观察到的输出差异。
