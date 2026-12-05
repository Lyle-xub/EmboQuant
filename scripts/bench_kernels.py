#!/usr/bin/env python3
"""Measure warm CUDA Graph replay of the fused slice-linear path on Thor."""

import argparse
import json
import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DEFAULT_SHAPES = ((10, 2048, 1024), (40, 1536, 1536), (287, 4096, 4096), (50, 1600, 720))


def matrix_shape(value):
    try:
        m, n, k = map(int, value.lower().split("x"))
        if min(m, n, k) > 0:
            return m, n, k
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("expected a positive MxNxK shape")


def benchmark(shape, warmup, repeats, *, activation="identity", hadamard_block=0):
    import torch

    from emboquant import ComputeConfig, FlatGraphRunner, ResidualSliceLinear, SliceLayerConfig, audit_slice_banks, pack_weight
    from emboquant.measurement import distribution

    m, n, k = shape
    weights = torch.randn(n, k, dtype=torch.bfloat16)
    layer = ResidualSliceLinear(pack_weight(weights, config=SliceLayerConfig(hadamard_block=hadamard_block)))
    del weights
    activations = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    forced = torch.full((1,), 2, device=activations.device, dtype=torch.int32)
    plan = layer.prepare(
        activations,
        compute=ComputeConfig("auto", activation),
        producer_options={"forced_bits": forced},
    )
    plan.run()
    graph = FlatGraphRunner(persistent_l2_bytes=0).capture(plan.run)
    measurements = {}
    for bits in (2, 4, 6, 8):
        forced.fill_(bits)
        for _ in range(warmup):
            graph.replay()
        events = [torch.cuda.Event(enable_timing=True) for _ in range(repeats + 1)]
        for event in events[:-1]:
            event.record()
            graph.replay()
        events[-1].record()
        events[-1].synchronize()
        if plan.producer.route.item() != bits or not torch.isfinite(plan.output).all().item():
            raise RuntimeError(f"Invalid output or precision decision at W{bits}, shape {shape}")
        elapsed_us = [1000 * start.elapsed_time(stop) for start, stop in zip(events, events[1:])]
        measurements[f"W{bits}"] = distribution(elapsed_us)

    return {
        "shape": {"m": m, "n": n, "k": k},
        "activation": activation,
        "hadamard_block": hadamard_block,
        "graph_nodes": graph.node_count,
        "bank": audit_slice_banks(layer),
        "replay_us": measurements,
    }


def main():
    from emboquant.assets import Assets, resolve_assets_path
    from emboquant.presets import resolve

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, help="external Thor asset profile for the GPU lock")
    parser.add_argument("--model", default="pi05", help="model section to use in the asset profile")
    parser.add_argument("--shape", type=matrix_shape, action="append", metavar="MxNxK")
    parser.add_argument("--activation", default="identity", choices=("identity", "gelu", "gelu_tanh", "silu"))
    parser.add_argument("--hadamard-block", type=int, default=0, choices=(0, 16, 32, 128))
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.warmup < 1 or args.repeats < 1:
        parser.error("--warmup and --repeats must be positive")

    preset = resolve(args.model)
    explicit_assets = args.assets is not None or bool(os.environ.get("EMBOQUANT_ASSETS", "").strip())
    profile_path = resolve_assets_path(args.assets, preset.hardware)
    profile = (Assets.load(profile_path, model=preset.config, require_model=explicit_assets)
               if profile_path else Assets.empty(preset.config))
    with profile.gpu_guard():
        import torch

        torch.manual_seed(args.seed)
        with torch.inference_mode():
            report = {
                "device": torch.cuda.get_device_name(),
                "scope": "fused activation producer and slice GEMM, warm CUDA Graph replay",
                "seed": args.seed,
                "warmup": args.warmup,
                "repeats": args.repeats,
                "kernels": [
                    benchmark(
                        shape,
                        args.warmup,
                        args.repeats,
                        activation=args.activation,
                        hadamard_block=args.hadamard_block,
                    )
                    for shape in args.shape or DEFAULT_SHAPES
                ],
            }
    payload = json.dumps(report, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n")
    print(payload)


if __name__ == "__main__":
    main()
