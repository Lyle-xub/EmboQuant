# Thor 参考配置

在对应模型的资源 JSON 加入需要的对象。路径相对于 JSON，或使用绝对路径。`--stage-only` 核验入口及其输入文件，并打印命令参数。实跑需要能访问这些路径的原历史软件环境。

| 配置 | 资源对象 | 外部入口与资源 |
| --- | --- | --- |
| `A`、`B` | `native_reference` | `script` 指向原三模型 `native.py`。填写 `request_manifest`、`checkpoint` 和 `xubo_root`。可填 `checkpoint_receipt`。GR00T、CogACT 的 B 还需 `graph_source` 指向含 `native-graph-fa2-metadata-runtime/runtime.py` 的目录。π0.5 的 B 还需脚本相邻的 `native_openpi.py` 及其 OpenPI 环境。 |
| `C`、`C-W8` | `flashrt_reference` | `script` 指向原 `run_flashrt_c.py`。填写 `request_manifest`、`checkpoint`、`xubo_root` 和固定版本 FlashRT `upstream`。C 选择 `16-bit`，C-W8 选择 `thor-default`。 |
| `D1-D2`（π0.5）、`D1`（GR00T、CogACT） | `residual_reference` | `script` 指向 `live-slices-three-model-20261129-r1` 下对应模型的历史 `run.sh`。CogACT 选择包含 `actgroup-gelua8-d1` 的源快照，将其模型根目录填入 `campaign_dir`。 |
| `D2-W2` | `width_reference` | `script` 指向 v4 `launch.py`，`campaign_dir` 指向 v4 完整运行目录，`matrix` 指向对应的 `thor_matrix.json`。 |

Python 型入口可配置 `python`、`python_paths`、`launcher`、`gpu_lock` 和字符串键值对象 `env`。`launcher` 使用与最新 Thor 运行器相同的命令数组形式，需将这些目录挂载到相同路径。D1 历史 shell 保留自身的容器及 GPU 锁。历史 shell 和 v4 矩阵使用独立的随机运行名，在 `--output` 下写入 `run-plan.json`，完成后通过 `results` 链接访问原始输出。

例如，合并到现有 GR00T 的资源 JSON：

```json
{
  "native_reference": {
    "script": "/path/to/comparison-thor/20261128-v1/source/native.py",
    "xubo_root": "/path/to/Xubo",
    "checkpoint": "/path/to/groot-libero_10",
    "request_manifest": "/path/to/inputs/manifest.json",
    "graph_source": "/path/to/vla-full-query-20261128",
    "python": "/path/to/groot/.venv/bin/python",
    "launcher": ["/path/to/Xubo/bin/ngc", "groot"],
    "gpu_lock": "/path/to/Xubo/profiling-v3/gpu.lock"
  },
  "residual_reference": {
    "script": "/path/to/live-slices-three-model-20261129-r1/groot/run.sh"
  }
}
```

```bash
python3 qmq.py run thor groot B --assets "$HOME/groot-assets.json" --stage-only
python3 qmq.py run thor groot D1 --assets "$HOME/groot-assets.json" \
  --output "$HOME/qmq-runs/groot-d1"
```

原生对照使用归档定义的精度。CogACT-Base 的 A 为 BF16 VLM 和 FP32 DiT，B 的去噪器使用 BF16。π0.5 的历史 `D1-D2` 对照基于原四路 SWITCH 方案，独立于当前发布的 `D2`。
