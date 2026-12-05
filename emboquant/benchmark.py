"""Reproduce the LIBERO whole-query measurements for a public preset."""

from collections import Counter
import json
import os
from pathlib import Path
import tempfile


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(value, handle, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def measure(preset, profile, manifest, *, checkpoint=None, tokenizer=None, processor=None,
            router=None, model_config=None, work_dir=None, actions_path=None):
    """Measure wall latency before reading CUDA route counters for each query."""
    import numpy as np
    import torch

    from .measurement import NVMLSampler, distribution
    from .model_config import load_model_config
    from .models.libero_io import load_libero_queries, load_reference, paired_accuracy
    from .sdk import load_model

    records = load_libero_queries(manifest, preset.model)
    try:
        native, _ = load_reference(manifest, preset.model, records)
    except FileNotFoundError:
        native = None
    samples, actions = [], []
    route_counts = Counter({f"W{bits}": 0 for bits in (2, 4, 6, 8)})
    with profile.gpu_guard(), NVMLSampler() as sampler:
        torch.cuda.reset_peak_memory_stats()
        with load_model(checkpoint, config=preset.config, hardware=preset.hardware, mode=preset.name,
                        tokenizer=tokenizer, processor=processor, calibration=records[:8], assets=profile.file,
                        router=router, model_config=model_config, work_dir=work_dir, in_process=True) as model:
            for record in records:
                result = model.run_query(record)
                actions.append(result.actions)
                routing = model.route_summary()
                routes = routing["histogram"]
                route_counts.update(routes)
                samples.append({
                    "query": record.id,
                    "repetition": record.repetition,
                    "sequence": record.sequence,
                    "frame": record.frame,
                    "latency_ms": result.elapsed_ms,
                    "vision_language_ms": result.vision_language_ms,
                    "action_ms": result.action_ms,
                    "stage_inputs_ms": result.stage_inputs_ms,
                    "postprocess_ms": result.postprocess_ms,
                    "reused": result.reused,
                    "graph_replayed": routing["graph_replayed"],
                    "routes": routes,
                })
            torch.cuda.synchronize()
            memory = {
                "nvml_peak_bytes": sampler.total_peak,
                "nvml_steady_bytes": sampler.sample(),
                "torch_peak_bytes": torch.cuda.max_memory_allocated(),
                "torch_steady_bytes": torch.cuda.memory_allocated(),
            }
            memory["nvml_peak_bytes"] = sampler.total_peak
            audit = model.audit_slice_banks()
            capture_count = model.capture_count
    ceiling = load_model_config(preset.model_config, preset.model)["vram_ceilings_bytes"][preset.model]
    if not 0 < memory["nvml_steady_bytes"] <= memory["nvml_peak_bytes"]:
        raise RuntimeError("NVML did not report the inference process allocation")
    observed_peak = max(memory.values())
    if observed_peak >= ceiling:
        raise RuntimeError(f"GPU allocation {observed_peak:,} B exceeds the BF16 ceiling of {ceiling:,} B")
    if audit["derived_copies"]:
        raise RuntimeError("The runtime allocated derived copies of slice weights")
    total = sum(route_counts.values())
    paired = np.stack(actions)
    if actions_path is not None:
        actions_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(actions_path, paired, allow_pickle=False)
    summary = {
        "queries": len(samples),
        "wall_ms": distribution([row["latency_ms"] for row in samples]),
        "vision_language_ms": distribution([row["vision_language_ms"] for row in samples]),
        "action_ms": distribution([row["action_ms"] for row in samples]),
        "action_shape": list(actions[0].shape),
        "reuse_hits": sum(row["reused"] for row in samples),
        "routes": dict(route_counts),
        "mean_effective_bits": sum(int(key[1:]) * value for key, value in route_counts.items()) / total if total else None,
        "accuracy": paired_accuracy(paired, native) if native is not None else None,
        "capture_count": capture_count,
        "memory": {**memory, "baseline_bytes": ceiling},
        "slice_audit": audit,
    }
    return summary, samples
