"""Verify per-query routing and denoise kernel counts from the Kineto trace."""

from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import sys


def verify_trace(arm):
    with gzip.open(arm / "graph-trace.json.gz", "rt") as stream:
        events = json.load(stream)["traceEvents"]
    order = json.loads((arm / "profile-order.json").read_text())
    config = json.loads((arm / "actual-config.json").read_text())
    launches = sorted((event for event in events if event["name"] == "cudaGraphLaunch"), key=lambda event: event["ts"])
    kernels = defaultdict(Counter)
    for event in events:
        if event.get("cat") == "kernel":
            kernels[event["args"]["correlation"]][event["name"]] += 1
    rows = []
    reference_adds = None
    for launch, query in zip(launches, order, strict=True):
        counter = kernels[launch["args"]["correlation"]]
        names = {
            "gpu_router_scores": "tiny_activation_router",
            "action_fused_residual_norms": "w4_residual_ada_pack",
            "saved_stack_residuals": "flashrt_save_bf16_stack_delta",
            "add_kernels": "add_kernel",
        }
        counts = {field: sum(n for name, n in counter.items() if pattern in name) for field, pattern in names.items()}
        if query["arm"] == "D2":
            if counts["saved_stack_residuals"]:
                raise ValueError("D2 saved a residual")
            if reference_adds is not None and reference_adds != counts["add_kernels"]:
                raise ValueError("D2 add kernel count varied by request")
            reference_adds = counts["add_kernels"]
        if (counts["gpu_router_scores"] != config["gpu_router_slots"]
                or counts["action_fused_residual_norms"] != 36 * query["compute_steps"]):
            raise ValueError((query, counts))
        rows.append({key: query[key] for key in ("arm", "index", "compute_steps", "adjacent_hits", "cross_hits")} | counts)
    if not rows or reference_adds is None:
        raise ValueError("Missing D2 action traces")
    for row in rows:
        if row["add_kernels"] - reference_adds != row["adjacent_hits"] + row["cross_hits"]:
            raise ValueError(("Unexpected residual add count", row))
    return dict(status="PASS", real_graph_launches=len(launches), baseline_add_kernels=reference_adds, queries=rows)


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    document = verify_trace(directory)
    (directory / "trace-kernel-verification.json").write_text(json.dumps(document, indent=2) + "\n")
