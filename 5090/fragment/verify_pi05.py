"""Audit D2 paired π0.5 CUDA replays and compute observed latency summaries."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import re
from statistics import median
import subprocess


BASE = "D2-nvfp4"
FRAGMENT = "D2-historical-fragment"
TRANSCODE = re.compile(r"qg128_transcode_kernel<(\d),\s*(\d)>")


def load(path):
    return json.loads(path.read_bytes())


def verify(root):
    captures = {row["arm"]: row for row in load(root / "route-proof.json")["graphs"]}
    archive = captures[FRAGMENT]["direct_calls"]
    symbols = sorted({row["mangled_name"] for row in archive})
    labels = subprocess.check_output(["c++filt", "-n"], input="\n".join(symbols) + "\n", text=True).splitlines()
    labels = {"".join(label.split()): symbol for label, symbol in zip(labels, symbols, strict=True)}
    with gzip.open(root / "graph-trace.json.gz", "rt", encoding="utf-8") as stream:
        trace = json.load(stream)["traceEvents"]
    order = load(root / "profile-order.json")
    launches = sorted((row for row in trace if row["name"] == "cudaGraphLaunch"), key=lambda row: row["ts"])
    kernels = defaultdict(list)
    for row in trace:
        if row.get("cat") == "kernel":
            kernels[row["args"]["correlation"]].append(row["name"])
    results = {}
    for replay, info in zip(launches, order, strict=True):
        names = kernels[replay["args"]["correlation"]]
        nvfp4 = [name for name in names if any(mark in name.casefold() for mark in
                  ("nvfp4", "e2m1", "mainloopsm120tmawarpspecializedblockscaled"))]
        # Count GEMM separately from input quantization and packed producer kernels.
        low_gemms = [name for name in nvfp4 if "nvfp4_skinny::" in name
                     or "MainloopSm120TmaWarpSpecializedBlockScaled" in name]
        used = Counter()
        for name in names:
            if "humming<" in name:
                key = "".join(name.split())
                if key not in labels:
                    raise ValueError(f"Missing CUDA Fragment symbol in the capture receipt: {name}")
                used[labels[key]] += 1
        scorer = sum("tiny_activation_router" in name for name in names)
        if scorer != 55 or info["compute_steps"] != 10:
            raise ValueError(f"Missing original GPU route or denoise steps at {info['index']}")
        if info["arm"] == FRAGMENT and (nvfp4 or not used):
            raise ValueError(f"Fragment kernel selection did not replace all NVFP4 use: {nvfp4}")
        if info["arm"] == BASE and (not low_gemms or used):
            raise ValueError("NVFP4 control did not execute the expected kernel family")
        fp8 = sum(bool((match := TRANSCODE.search(name)) and int(match[2]) == 2) or any(mark in name for mark in
                  ("xmma_gemm_e4m3", "qg128_gate_band_geglu_a8", "pi05_dec_skinny::(anonymous namespace)::gemm_kernel"))
                  for name in names)
        results[info["arm"], info["index"]] = dict(
            nvfp4_gemms=len(low_gemms), nvfp4_related=len(nvfp4), fragment_gemms=sum(used.values()),
            fragment_symbols=sorted(used), fp8_projection_family_kernels=fp8, scorer=scorer,
            pai_consumer_launches=sum("qmq_pai_bf16_gate_norm_kernel" in name for name in names),
        )
    pairs = []
    for index in range(8):
        control, candidate = results[BASE, index], results[FRAGMENT, index]
        same_frozen_route = (order[2 * index]["gpu_picked_widths"] == order[2 * index + 1]["gpu_picked_widths"])
        if same_frozen_route and (control["fp8_projection_family_kernels"] != candidate["fp8_projection_family_kernels"]
                                  or candidate["fragment_gemms"] < control["nvfp4_gemms"]):
            raise ValueError(f"Candidate dropped known FP8 or NVFP4 projection work at input {index}")
        pairs.append(dict(index=index, same_route=same_frozen_route, control=control, candidate=candidate))
    timing = load(root / "samples.json")
    durations = {arm: [row["wall_ms"] for row in timing if row["arm"] == arm] for arm in (BASE, FRAGMENT)}
    if any(len(rows) != 24 for rows in durations.values()):
        raise ValueError("Expected 24 measured observations per paired arm")
    baseline, fragment = (median(durations[arm]) for arm in (BASE, FRAGMENT))
    return dict(status="PASS", pairs=pairs, samples_per_arm=24,
                control_p50_ms=baseline, fragment_p50_ms=fragment,
                p50_ratio=fragment / baseline,
                paired_delta_median_ms=median(b - a for a, b in zip(durations[BASE], durations[FRAGMENT], strict=True)),
                action_error=load(root / "action-error.json"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = verify(args.run)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
