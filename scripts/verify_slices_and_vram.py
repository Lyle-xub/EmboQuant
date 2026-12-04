#!/usr/bin/env python3
"""Audit the full model's packed banks and VRAM while loading and replaying LIBERO queries."""

import argparse
import json
import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

def measure(preset, profile, checkpoint, model_config, *, tokenizer=None, processor=None, requests=None):
    import numpy as np
    import torch

    from emboquant import load_model
    from emboquant.measurement import NVMLSampler
    from emboquant.model_config import load_model_config
    from emboquant.models import load_libero_queries

    records = load_libero_queries(requests, preset.model)
    ceiling = load_model_config(preset.model_config, preset.model)["vram_ceilings_bytes"][preset.model]
    with profile.gpu_guard(), NVMLSampler() as nv, torch.inference_mode():
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats()
        with load_model(
            checkpoint, config=preset.config, mode=preset.name, assets=profile.file,
            tokenizer=tokenizer, processor=processor, calibration=records,
            model_config=model_config, in_process=True,
        ) as model:
            torch.cuda.synchronize()
            nv.sample()
            load_nvml = nv.total_peak
            load_torch = torch.cuda.max_memory_allocated()
            audit = model.audit_slice_banks()

            initial_torch = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            nv.reset()
            for record in records:
                actions = model.predict(record)
                if actions.ndim != 2 or not np.isfinite(actions).all():
                    raise RuntimeError(f"Invalid decoded actions for {record.id}")
            torch.cuda.synchronize()
            steady_nvml = nv.sample()
            steady_torch = torch.cuda.memory_allocated()
            replay_torch = torch.cuda.max_memory_allocated()
            peak_bytes = max(nv.total_peak, load_torch, replay_torch, steady_nvml, steady_torch)
            if not nv.observed_context:
                raise RuntimeError("NVML did not report this process's GPU memory")
            return {
                "model": preset.config,
                "mode": preset.name,
                "queries": len(records),
                "bf16_ceiling_bytes": ceiling,
                "load_and_capture": {"nvml_peak_bytes": load_nvml, "torch_peak_bytes": load_torch},
                "replay": {
                    "nvml_peak_bytes": nv.peak,
                    "torch_peak_bytes": replay_torch,
                    "nvml_steady_bytes": steady_nvml,
                    "torch_steady_bytes": steady_torch,
                    "torch_peak_growth_bytes": replay_torch - initial_torch,
                    "torch_steady_growth_bytes": steady_torch - initial_torch,
                },
                "bank": audit,
                "below_native_bf16": 0 < peak_bytes < ceiling,
            }


def main():
    from emboquant.assets import Assets, resolve_assets_path
    from emboquant.presets import MODELS, resolve

    parser = argparse.ArgumentParser(description=__doc__)
    models = tuple(name for model, spec in MODELS.items() for name in (model, *spec.get("aliases", ())))
    parser.add_argument("--model", required=True, choices=models)
    parser.add_argument("--mode", default="D2", choices=("D2", "D1", "D1-CL", "E-D2", "E-D1", "E-D1-CL"))
    parser.add_argument("--assets", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--processor", type=Path)
    parser.add_argument("--requests", type=Path, help="input manifest")
    parser.add_argument("--config", type=Path, help="override the preset's model config")
    parser.add_argument("--output", "--out", type=Path)
    args = parser.parse_args()
    preset = resolve(args.model, mode=args.mode)
    explicit_assets = args.assets is not None or bool(os.environ.get("EMBOQUANT_ASSETS", "").strip())
    profile_path = resolve_assets_path(args.assets, preset.hardware)
    profile = (Assets.load(profile_path, model=preset.config, require_model=explicit_assets)
               if profile_path else Assets.empty(preset.config))
    requests = args.requests or profile.path("request_manifest", required=False)
    if requests is None:
        parser.error("Pass --requests with an input manifest")
    report = measure(preset, profile, args.checkpoint, args.config, tokenizer=args.tokenizer,
                     processor=args.processor, requests=requests)
    payload = json.dumps(report, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n")
    print(payload)
    if not report["below_native_bf16"] or report["bank"]["derived_copies"]:
        raise SystemExit("The model exceeded its BF16 ceiling or retained derived weight copies.")


if __name__ == "__main__":
    main()
