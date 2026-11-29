"""Summarize CogACT Fragment GPU spans from the existing CUPTI replay traces."""

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path
from statistics import median


def phases(path):
    with gzip.open(path, "rt", encoding="utf-8") as source:
        events = json.load(source)["traceEvents"]
    by_graph = defaultdict(list)
    for event in events:
        if event.get("cat") == "kernel":
            by_graph[event["args"].get("correlation")].append(event)

    rows = []
    launches = [event for event in events if event.get("cat") == "cuda_runtime" and event.get("name") == "cudaGraphLaunch"]
    for launch in sorted(launches, key=lambda event: event["ts"]):
        kernels = by_graph[launch["args"]["correlation"]]
        routers = sorted(event["ts"] for event in kernels if "route_default_or_alternate" in event["name"])
        if len(routers) != 93:
            raise ValueError(f"Expected 83 VLM and 10 DiT router scores at {path}")
        start = min(event["ts"] for event in kernels)
        end = max(event["ts"] + event["dur"] for event in kernels)
        rows.append({
            "prefix_to_first_dit_router_ms": (routers[83] - start) / 1000,
            "first_dit_router_to_gpu_output_ms": (end - routers[83]) / 1000,
            "graph_kernel_span_ms": (end - start) / 1000,
            "gpu_kernel_events": len(kernels),
        })
    if not rows:
        raise ValueError(f"Missing captured CUDA Graph replays at {path}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("d1", type=Path)
    parser.add_argument("d2", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    enabled, disabled = phases(args.d1), phases(args.d2)
    paired = list(zip(enabled, disabled, strict=True))
    columns = enabled[0].keys()
    result = dict(
        window="CUPTI diagnostic, GPU kernels correlated to each actual Graph launch",
        boundary="first DiT router after 83 VLM router calls",
        per_arm={
            arm: {key: median(row[key] for row in rows) for key in columns}
            for arm, rows in (("D1", enabled), ("D2", disabled))
        },
        paired_d1_minus_d2={key: median(a[key] - b[key] for a, b in paired) for key in columns},
        samples_per_arm=len(paired),
        record={"D1": enabled, "D2": disabled},
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
