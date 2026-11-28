"""Time the original FlashRT A16 and canonical same-code projection on SM120."""

import argparse
import csv
import json
import os
from pathlib import Path
import random
import statistics
import sys
import time

from rebuild_fragments import ROOT, sha256, verify_sources
from reproduce import VENDOR, WIDTHS, fixture, rrms, verify_fixture


def sample(torch, calls, count, graph_calls=0):
    methods = list(calls)
    times = {method: [] for method in methods}
    rng = random.Random(19748)
    if graph_calls:
        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
    for _ in range(count):
        rng.shuffle(methods)
        for method in methods:
            if graph_calls:
                start.record()
                calls[method]()
                stop.record()
                stop.synchronize()
                elapsed_us = start.elapsed_time(stop) * 1000 / graph_calls
            else:
                start_ns = time.perf_counter_ns()
                output = calls[method]()
                torch.cuda.synchronize()
                elapsed_us = (time.perf_counter_ns() - start_ns) / 1000
                del output
            times[method].append(elapsed_us)
    return times


def benchmark(torch, args):
    os.environ["FLASHRT_FRAGMENT_CATALOG"] = str(args.catalog.resolve())
    sys.path.insert(0, str(VENDOR))
    from flash_rt.core.fragment_slice import FragmentSliceLinear
    from flash_rt.core.slice_aware import SliceAwareLinear

    rows, k, n = 50, 1024, 8192
    codes, packed, scale, zero, rng = fixture(torch, k, n, "cuda")
    weights = verify_fixture(torch, codes, packed, scale, zero, args.width).contiguous()
    fragment = FragmentSliceLinear.from_packed_planes(packed, scale, zero, k, model="pi05", rows=rows)
    if not isinstance(fragment, FragmentSliceLinear):
        raise RuntimeError("Original fragment route unavailable")
    canonical = SliceAwareLinear.from_packed_planes(packed, scale, zero, k)
    banks = {"original_a16_fragment": fragment, "canonical_a16": canonical}
    source = torch.randn((rows, 2 * k), generator=rng, device="cuda")[:, ::2]
    x = source.bfloat16().contiguous()
    dense = x.float() @ weights.float()
    outputs = {name: x.new_empty((rows, n)) for name in (*banks, "dense_bf16")}
    for bank in banks.values():
        bank.prepare((args.width,))
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())

    def launch(bank, out):
        bank.launch_into(x.data_ptr(), out.data_ptr(), rows, args.width, stream.cuda_stream)

    graph_calls = {name: (lambda bank=bank, out=outputs[name]: launch(bank, out))
                   for name, bank in banks.items()}
    graph_calls["dense_bf16"] = lambda: torch.mm(x, weights, out=outputs["dense_bf16"])
    eager_calls = {name: (lambda run=bank.bind(args.width): run(source)) for name, bank in banks.items()}
    eager_calls["dense_bf16"] = lambda: torch.mm(source.bfloat16().contiguous(), weights).float()
    graphs = {}
    with torch.cuda.stream(stream):
        for _ in range(args.warmup):
            for run in graph_calls.values():
                run()
    stream.synchronize()
    errors = {name: rrms(out, dense) for name, out in outputs.items()}
    if any(not torch.isfinite(out).all() for out in outputs.values()) or max(errors.values()) > 0.025:
        raise RuntimeError(f"Same-code reference check failed: {errors}")
    for name, run in graph_calls.items():
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            for _ in range(args.graph_calls):
                run()
        graphs[name] = graph
    torch.cuda.synchronize()
    device = sample(torch, {name: graph.replay for name, graph in graphs.items()}, args.samples, args.graph_calls)
    for _ in range(args.warmup):
        for run in eager_calls.values():
            run()
    torch.cuda.synchronize()
    end_to_end = sample(torch, eager_calls, args.samples)

    return {
        "shape_rows_k_m": [rows, k, n],
        "width": args.width,
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "same_code_relative_l2": errors,
        "catalog_sha256": sha256(args.catalog),
        "cubin_sha256": {
            name: bank.describe(rows, args.width)["cubin_sha256"] for name, bank in banks.items()
        },
        "warmup": args.warmup,
        "samples_per_method": args.samples,
        "graph_calls_per_replay": args.graph_calls,
        "kernel_only_graph_us": device,
        "end_to_end_eager_wall_us": end_to_end,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, choices=WIDTHS, default=4)
    parser.add_argument("--catalog", type=Path, default=ROOT / "build" / "fragments" / "catalog.json")
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--graph-calls", type=int, default=8)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if min(args.warmup, args.samples) < 1 or args.graph_calls < 2:
        parser.error("Use positive sample and warmup counts and at least two calls per graph.")
    if args.out.exists():
        parser.error("Provide a new output directory.")
    manifest = verify_sources()
    import torch

    if sys.platform != "linux" or not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        parser.error("CUDA benchmark NOT RUN. Use Linux or WSL2 with CUDA-enabled PyTorch on NVIDIA SM120.")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    with torch.inference_mode():
        result = benchmark(torch, args)
    result["source_commit"] = manifest["source_commit"]
    scopes = ("kernel_only_graph_us", "end_to_end_eager_wall_us")
    result["median_us"] = {
        scope: {name: statistics.median(values) for name, values in result[scope].items()}
        for scope in scopes
    }
    args.out.mkdir(parents=True)
    (args.out / "benchmark.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    with (args.out / "benchmark.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(("scope", "method", "sample_index", "latency_us"))
        for scope in scopes:
            for name, values in result[scope].items():
                writer.writerows((scope, name, index, value) for index, value in enumerate(values))
    print(f"Wrote {args.samples} samples per method per scope to {args.out}")


if __name__ == "__main__":
    main()
