"""Measure the original CogACT model with explicit CUDA Graph capture only."""

import argparse
from contextlib import ExitStack
import json
import platform
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
import torch

import cogact as original


FIXTURE = "cf339eb3536d32fccc42bea3ac484b0f5c2f3edb571cb13167f053e3a9ef9c5f"


def unexpected_compile(*args, **kwargs):
    raise AssertionError("torch.compile is disabled in this baseline")


def run(core, out, requests, precision):
    from cogact_graph import all_camera_prefill, decode, freeze_solver_constants, source_functions
    from native_graph import Captured, no_flashrt, signature

    net = core.action_model.net
    captures, capture_times, parity = {}, [], []
    predict = original.native_predict(core)

    def eager(request, _):
        meta, image, _, _, noise = request
        value = predict(image, meta["instruction"], unnorm_key=original.UNNORM,
                        cfg_scale=original.CFG, use_ddim=True, num_ddim_steps=original.STEPS,
                        initial_noise=noise)[0]
        return value, {}

    def inputs(request):
        meta, image, _, _, noise = request
        return (*prepare(image, meta["instruction"]), noise.to("cuda"))

    def graph(request, _):
        values = inputs(request)
        return decode(core, captures[signature(values)](values).float()), {"graph_replays": 1}

    with ExitStack() as settings:
        if precision == "bf16":
            net.to(dtype=torch.bfloat16)
            native_forward = net.forward

            def denoise(x, t, z):
                with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                    return native_forward(x, t, z)

            settings.enter_context(patch.object(net, "forward", denoise))
        expected_dtype = torch.float32 if precision == "fp32" else torch.bfloat16
        if next(net.parameters()).dtype != expected_dtype:
            raise ValueError("Unexpected DiT dtype")
        original.write(out / "actual-config.json", original.protocol(core))
        warmup_start = time.perf_counter()
        native_results = [eager(request, -1)[0] for request in requests]
        if precision == "fp32":
            eager_out = out / "same-run-eager"
            eager_out.mkdir()
            _, stats = original.measure(eager_out, requests, 3, eager)
            original.write(eager_out / "status.json", {"status": "PASS", **stats})
        prepare, resident = source_functions(core)
        settings.enter_context(freeze_solver_constants(core))
        settings.enter_context(all_camera_prefill(core))
        for request, native in zip(requests, native_results, strict=True):
            values = inputs(request)
            evidence = {}
            with original.check_initial_noise(core, request[-1], evidence):
                plain = decode(core, resident(*values).float())
            key = signature(values)
            if key not in captures:
                capture_start = time.perf_counter()
                captures[key] = Captured(resident, values)
                capture_times.append(time.perf_counter() - capture_start)
            replay = decode(core, captures[key](values).float())
            if replay.shape != plain.shape or replay.shape != native.shape or replay.shape != (16, 7):
                raise ValueError("Unexpected action output geometry")
            graph_error = float(np.abs(plain - replay).max())
            native_error = float(np.abs(native - replay).max())
            if not np.isfinite(replay).all() or graph_error > 1e-5:
                raise ValueError(f"CUDA Graph replay differs from graph-safe eager: {graph_error}")
            parity.append(dict(index=request[0]["index"], max_abs_graph_vs_graph_safe_eager=graph_error,
                               max_abs_graph_vs_original_eager=native_error,
                               token_ids_shape=list(values[0].shape), **evidence))
        original.write(out / "noise-and-parity.json", parity)
        torch.cuda.synchronize()
        warmup_s = time.perf_counter() - warmup_start
        rows, stats = original.measure(out, requests, 3, graph, graph=True)
        trace = original.trace_replay(out, lambda: graph(requests[0], -2))

    no_flashrt()
    if any("inductor" in kernel.casefold() for kernel in trace["kernel_names"]):
        raise AssertionError("Inductor appeared in the CUDA Graph trace")
    original.write(out / "graph-proof.json", {
        "torch_compile": False, "compiled_graphs": 0,
        "captures": len(captures), "cuda_graph_replays_in_measurement": sum(row["graph_replays"] for row in rows),
        "capture_preparation_times_s": capture_times,
        "graph_scope": "vision, language prefill, CFG, all 10 DDIM steps",
        **trace,
    })
    times = [row["ms"] for row in rows]
    return {**stats, "p10_ms": float(np.percentile(times, 10)),
            "p90_ms": float(np.percentile(times, 90)), "warmup_s": warmup_s,
            "graph_captures": len(captures), "precision": precision, "torch_compile": False,
            "cuda_graph": True, "max_abs_graph_vs_original_eager": max(
                proof["max_abs_graph_vs_original_eager"] for proof in parity)}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("precision", choices=("fp32", "bf16"))
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if original.sha(args.inputs) != FIXTURE:
        raise ValueError("Frozen requests differ from the chart fixture")
    if torch.cuda.get_device_name() != "NVIDIA GeForce RTX 5090":
        raise ValueError(f"Unexpected device {torch.cuda.get_device_name()}")
    args.out.mkdir(parents=True, exist_ok=False)
    sys.path.append(str(original.NATIVE))
    torch.set_num_threads(4)
    torch.manual_seed(8721)
    requests = original.load_requests(args.inputs)
    original.write(args.out / "inputs-read.json", {"file": str(args.inputs), "sha256": FIXTURE,
                  "rows": [request[0] for request in requests]})
    started = time.perf_counter()
    with patch.object(torch, "compile", unexpected_compile):
        core = original.load_policy()
        torch.cuda.synchronize()
        load_s = time.perf_counter() - started
        stats = run(core, args.out, requests, args.precision)
    original.write(args.out / "environment.json", {
        "device": torch.cuda.get_device_name(), "compute_capability": list(torch.cuda.get_device_capability()),
        "python": platform.python_version(), "torch": torch.__version__, "torch_cuda": torch.version.cuda,
        "checkpoint": str(original.CHECKPOINT), "checkpoint_revision": original.REVISION,
        "original_source_sha256": original.sha(Path(original.__file__)),
    })
    original.write(args.out / "status.json", {"status": "PASS", "checkpoint_load_s": load_s, **stats})
    print(json.dumps(stats, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
