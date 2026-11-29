"""Audit CogACT GPU phase intervals and residual staging in an untimed CUPTI trace."""

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
from statistics import median


def read_trace(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)["traceEvents"]


def summarize_arm(events, arm):
    marker, = [event for event in events if event.get("cat") == "user_annotation"
               and event.get("name") == f"CogACT timed graph {arm}" and event.get("ph") == "X"]
    minimum, maximum = marker["ts"], marker["ts"] + marker["dur"]
    kernels = defaultdict(list)
    memcopies = []
    launches = []
    for event in events:
        if not minimum <= event.get("ts", 0) <= maximum:
            continue
        category = event.get("cat")
        if category == "kernel":
            kernels[event["args"]["correlation"]].append(event)
        elif category == "gpu_memcpy":
            memcopies.append(event)
        elif category == "cuda_runtime" and "cudagraphlaunch" in event.get("name", "").casefold():
            launches.append(event)
    if len(launches) != 8:
        raise ValueError(f"Expected eight CogACT {arm} Graph launches, found {len(launches)}")
    rows = []
    for launch in launches:
        group = sorted(kernels[launch["args"]["correlation"]], key=lambda event: event["ts"])
        gates = [event for event in group if "route_default_or_alternate" in event.get("name", "")]
        if len(gates) != 93:
            raise ValueError(f"Expected 93 CogACT router slots, found {len(gates)}")
        begin, boundary = group[0]["ts"], gates[83]["ts"]
        end = max(x["ts"]+x["dur"] for x in group)
        rows.append(dict(prefix_ms=(boundary-begin)/1000, dit_ms=(end-boundary)/1000,
                         graph_ms=(end-begin)/1000, kernels=len(group)))
    # A 2×17×768 FP32 activation residual weighs 104448 bytes. The scope starts
    # outside the replay where the controller stages cached GPU residuals.
    residual = [event for event in memcopies if event["args"].get("bytes") == 104448
                and event["name"].startswith("Memcpy DtoD")]
    transcodes = [event for group in kernels.values() for event in group
                  if "qg128_transcode" in event.get("name", "")]
    return dict(gpu_spans_median={key: median(row[key] for row in rows) for key in rows[0]},
                rows=rows, residual_d2d_copies=len(residual),
                residual_d2d_copy_ms_per_query=sum(event["dur"] for event in residual)/8000,
                residual_d2d_bytes_per_query=sum(event["args"]["bytes"] for event in residual)/8,
                qg128_transcodes=len(transcodes),
                qg128_transcode_kernel_ms_per_query=sum(event["dur"] for event in transcodes)/8000)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = read_trace(args.trace)
    result = {arm: summarize_arm(data, arm) for arm in ("D1", "D2")}
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(dict(measurement="separate CUPTI diagnostic, eight replays per arm", **result), stream,
                  indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
