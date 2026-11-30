"""Verify GR00T A/B/C witnesses and the exact-v8 anchor on archived evidence."""

import argparse
import ast
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import struct
import zipfile


GPU_UUID = "GPU-e1d37592-a5c9-2e69-c72f-3af90515d951"
WITNESSES = {
    "A": "20261128-v1/arms/groot/v1-A/A",
    "B": "20261128-v1/arms/groot/v3-B/B",
    "C": "20261128-c16-v3/arms/groot/c16-v2/C",
}
MATCHED_KEYS = (
    "checkpoint_manifest_sha256", "libero_request_archive_sha256", "observation_hashes",
    "denoise_steps", "gpu", "embodiment", "internal_action_shape", "decoded_action_shape",
)
RAW_EVIDENCE = ("config.json", "status.json", "samples.json", "samples.csv", "actions.npz")


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def identities(path):
    keys = ("rep", "index", "sequence", "query", "frame", "seed")
    return [tuple(sample[key] for key in keys) for sample in read(path)]


def trace(path):
    with gzip.open(path, "rt") as stream:
        events = json.load(stream)["traceEvents"]
    kernels = [event for event in events if event.get("cat") == "kernel"]
    launches = sum(event.get("name", "").startswith("cudaGraphLaunch") for event in events)
    return kernels, Counter(event["name"] for event in kernels), launches


def action_shapes(path):
    shapes = {}
    with zipfile.ZipFile(path) as archive:
        for entry in archive.namelist():
            with archive.open(entry) as stream:
                assert stream.read(8) == b"\x93NUMPY\x01\x00"
                size = struct.unpack("<H", stream.read(2))[0]
                header = ast.literal_eval(stream.read(size).decode())
                shapes[entry.removesuffix(".npy")] = header["shape"]
    return shapes


def verify_control(arm, base, d2, expected_ids):
    path = base / WITNESSES[arm]
    config = read(path / "config.json")
    config_d2 = read(d2 / "config.json")
    assert all(config[key] == config_d2[key] for key in MATCHED_KEYS), arm
    assert identities(path / "samples.json") == expected_ids, arm
    assert action_shapes(path / "actions.npz") == {f"r{rep}_q{index}": (16, 7) for rep, index, *_ in expected_ids}
    status = read(path / "status.json")
    assert status["status"] == "PASS" and status["n"] == 24, arm
    log = path.parent / "run.log"
    assert GPU_UUID.encode() in log.read_bytes() and b"both Xubo GPU locks" in log.read_bytes()
    receipt = dict(relative_path=WITNESSES[arm], status=status, matched_keys=MATCHED_KEYS,
                   matched_ordered_samples=len(expected_ids), action_shape=[16, 7], physical_gpu_uuid=GPU_UUID,
                   run_log_sha256=sha(log), raw_sha256={name: sha(path / name) for name in RAW_EVIDENCE})
    if arm == "A":
        assert config["dtype"] == "torch.bfloat16"
        return {**receipt, "precision": "BF16", "scope": "native eager"}
    source = path / "graph-trace.json.gz"
    _, names, launches = trace(source)
    assert launches == config["cuda_graph_launches"]
    receipt.update(cupti_trace_sha256=sha(source), graph_launches=launches)
    if arm == "B":
        assert config["compile_backend"] == "inductor" and config["compile_fullgraph"]
        assert config["compiled_partition_nodes"] and config["inductor_symbols"]
        assert any("triton_" in label for label in names)
        return {**receipt, "precision": "BF16", "compile_scope": config["compile_scope"],
                "compiled_partition_nodes": config["compiled_partition_nodes"], "capture_scope": config["capture_scope"]}
    assert config["upstream_revision"] == "f0653da8ed18505d2bd2177c78f9eac6cb6626ee"
    assert "GrootN17TorchFrontendRtxFP16" in config["implementation"] and launches == 4
    assert all(not any(symbol in label.lower() for symbol in ("e4m3", "e5m2", "nvfp4", "fp8")) for label in names)
    fp16 = sum(count for label, count in names.items() if "fp16" in label.lower())
    assert fp16 > 0
    return {**receipt, "precision": "FP16", "graph_scope": config["graph_scope"], "fp16_named_kernel_count": fp16,
            "fp8_fp4_named_kernel_count": 0, "upstream_revision": config["upstream_revision"],
            "exact_dit_weights": config["exact_dit_weights"]}


def verify_anchor(base, attempt):
    anchor = base / "20261129-router-flashrt-w8/arms/groot/router-exact-v8/QG128-full"
    d2 = attempt / "D2"
    install = sha(d2 / "installation.json")
    assert sha(anchor / "installation.json") == install == sha(attempt / "D1/installation.json")
    packets = sha(attempt / "real-vector-packets.json")
    assert sha(anchor.parent / "real-vector-packets.json") == packets
    traces = (anchor / "graph-trace.json.gz", d2 / "graph-trace-sequence-start.json.gz")
    anchored, actual = (trace(path) for path in traces)
    assert anchored[1:] == actual[1:]
    output = dict(kernel_symbol_counts_match=True, qg128_installation_sha256=install,
                  real_weight_packet_check_sha256=packets, anchor_p50_ms=read(anchor / "status.json")["p50_ms"],
                  new_d2_p50_ms=read(d2 / "status.json")["p50_ms"])
    for key, path, (kernels, _, launches) in zip(("anchor", "D2"), traces, (anchored, actual), strict=True):
        span = max(e["ts"] + e["dur"] for e in kernels) - min(e["ts"] for e in kernels)
        output[key] = dict(trace=path.relative_to(base).as_posix(), kernel_count=len(kernels), graph_launches=launches,
                           trace_sha256=sha(path), first_to_last_kernel_span_ms=span / 1000)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    attempt = args.run / "arms/groot/router-reuse-v1"
    d2 = attempt / "D2"
    keys = identities(d2 / "samples.json")
    controls = {arm: verify_control(arm, args.run.parent, d2, keys) for arm in WITNESSES}
    result = dict(model="groot", controls=controls, exact_v8_anchor=verify_anchor(args.run.parent, attempt))
    with (args.run / "provenance/groot-underlying-controls-and-anchor.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
