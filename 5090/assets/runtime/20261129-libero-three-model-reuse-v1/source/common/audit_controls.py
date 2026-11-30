"""Reverify and snapshot the matching historical Xubo A/B/C controls."""

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np

from verify_actions import array_sha, check_arm, check_frozen


REQUEST_SHA = "cf339eb3536d32fccc42bea3ac484b0f5c2f3edb571cb13167f053e3a9ef9c5f"
CONFIG_SHA = "7314f6d555a9d526bfcc7341ffcf35a59b1ca2622114767c950f83b9f4789e2c"
PUBLIC_REV = "f0653da8ed18505d2bd2177c78f9eac6cb6626ee"
NATIVE_DIR = "20261128-v1"
C16_DIR = "20261128-c16-v3"
MODELS = ("pi05", "groot", "cogact")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, label):
    if not condition:
        raise ValueError(label)


def trace_proof(source):
    paths = sorted(source.glob("graph-trace.json*"))
    if not paths:
        return None
    path, = paths
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        events = json.load(stream)["traceEvents"]
    kernels = [event["name"] for event in events if event.get("cat") == "kernel"]
    launches = Counter(event["name"] for event in events if "GraphLaunch" in event.get("name", ""))
    quantized = sorted({name for name in kernels if any(token in name.lower()
                        for token in ("fp8", "nvfp4", "e4m3", "e2m1"))})
    return dict(file=path.name, graph_launch_apis=dict(launches), gpu_kernels=len(kernels),
                explicit_low_bit_kernel_names=quantized)


def pi05_check(code, source, config, observations, trace):
    require(config["fixture_sha256"] == REQUEST_SHA, "π0.5 control fixture")
    require(config["checkpoint_sha256"] ==
            "6e052995aa547746184779badaed2a3b13c82800847ac935045813c003462298",
            "π0.5 exact converted checkpoint")
    if code in ("A", "B"):
        require(config["observed_cuda_device"] == "NVIDIA GeForce RTX 5090" and
                config["num_steps"] == 10 and config["internal_shape"] == [1, 10, 32] and
                config["output_shape"] == [10, 7], "π0.5 native CUDA/model contract")
        if code == "A":
            require(not config["graph_replays"] and not config["inductor_graphs"], "π0.5 native Eager")
        else:
            require(config["compile_scope"] == "denoise" and config["inductor_graphs"][0]["nodes"] > 0 and
                    config["graph_replays"] == 24 and trace["graph_launch_apis"]["cudaGraphLaunch"] > 0,
                    "π0.5 actual Inductor and CUDA Graph")
        return {"resident_parameter_dtypes": config["resident_parameter_dtypes"]}

    require(config["revision"] == PUBLIC_REV and config["use_fp16"] and not config["use_fp8"] and
            config["steps"] == 10 and config["views"] == 2 and
            set(config["resident_tensor_dtypes"]) == {"torch.float16"}, "π0.5 public C16")
    stages = config["capture_gemm_dispatch"]
    require(len(stages) == 3 and all(set(row) == {"fp16_nn"} and row["fp16_nn"] > 0
                                    for row in stages.values()), "π0.5 C FP16 visual/prefix/denoise")
    proof = read(source / "input-graph-proof.json")
    require(proof["audited_full_graph_replays"] == len(observations) and proof["full_graph_nodes"] > 0
            and proof["internal_action_shape"] == [10, 32] and proof["output_shape"] == [10, 7],
            "π0.5 C actual full Graph")
    for observed, expected in zip(proof["input_buffers"], observations, strict=True):
        require(all(observed[key] == expected[key] for key in ("sequence", "frame", "seed"))
                and all(value == expected["sha256"][key] for key, value in
                        observed["fixture_sha256"].items()), "π0.5 C staged input")
    return {"frontend": config["frontend"], "fp16_gemm_dispatch": stages,
            "audited_full_graph_replays": proof["audited_full_graph_replays"]}


def groot_check(code, source, config, observations, trace):
    require(config["gpu"] == "NVIDIA GeForce RTX 5090" and config["denoise_steps"] == 4 and
            config["libero_request_archive_sha256"] == REQUEST_SHA and
            config["checkpoint_manifest_sha256"] ==
            "6ff7d41b8d7acf23063f2509fbe987cffdb346f18d8b02f1fb9632ce205cb0b1" and
            config["embodiment"] == "libero_sim" and config["internal_action_shape"][-2:] == [40, 132]
            and config["decoded_action_shape"] == [16, 7], "GR00T checkpoint, fixture and shape")
    for observed, expected in zip(config["observation_hashes"], observations, strict=True):
        require(all(int(observed[key]) == expected[key] for key in ("sequence", "frame", "seed")) and
                observed["rgb_sha256"] == {"image": expected["sha256"]["front"],
                                          "wrist_image": expected["sha256"]["wrist"]} and
                all(observed[observed_key] == expected["sha256"][frozen_key]
                    for observed_key, frozen_key in (("noise_fp32_sha256", "noise_groot"),
                                                     ("state_sha256", "state"),
                                                     ("instruction_sha256", "instruction_utf8"))),
                "GR00T per-request source hashes")
    if code == "A":
        require(config["dtype"] == "torch.bfloat16" and trace is None, "GR00T native Eager")
        return {"dtype": config["dtype"]}
    if code == "B":
        require(config["dtype"] == "torch.bfloat16" and config["compile_backend"] == "inductor" and
                config["compiled_partition_nodes"] and trace["graph_launch_apis"]["cudaGraphLaunch"] > 0,
                "GR00T actual Inductor and CUDA Graph")
        return {"dtype": config["dtype"], "compile_scope": config["compile_scope"],
                "graph_scope": config["capture_scope"]}
    public = config["public_options"]
    require(config["upstream_revision"] == PUBLIC_REV and public ==
            dict(use_fp8=False, use_fp16=True, hardware="rtx_sm120", num_views=2), "GR00T public C16")
    require(trace["graph_launch_apis"]["cudaGraphLaunch"] == 4 and not trace["explicit_low_bit_kernel_names"]
            and set(config["backend_gemm_calls_in_setup_and_warmup"]) == {"fp16_nn"} and
            config["timed_graph_replays"] == 96, "GR00T C actual FP16 Graph dispatch")
    weights = read(source / "weights.json")["captured_dit_weights"]
    require(len(weights) == config["exact_dit_weights"] == 228 and all(
        w["dtype"] == "torch.float16" and w["live_fp16_sha256"] == w["source_transposed_fp16_sha256"]
        for w in weights), "GR00T C actual unquantized source weights")
    swap = read(source / "camera-swap-audit.json")
    require(swap["camera_only_output_mae"] > swap["repeat_output_mae"] and
            swap["before"]["live_visual_kv_fp16_sha256"] !=
            swap["altered"]["live_visual_kv_fp16_sha256"], "GR00T C fresh camera K/V actually consumed")
    return {"numerics": config["numerics"], "exact_source_fp16_matrices": len(weights),
            "stock_affected_matrices": config["stock_loader_affected_tensors"],
            "graph_scope": config["graph_scope"]}


def cogact_check(code, source, config, observations, trace, native):
    checkpoint = read(native / "arms/cogact/checkpoint-v1/checkpoint.json")
    require(checkpoint["repo"] == "CogACT/CogACT-Base" and
            checkpoint["revision"] == "6550bf0992f162fc5d74f14ffee30771a9433363", "CogACT checkpoint")
    require(config["internal_action_shape"] == [1, 16, 7] and config["cfg_action_shape"] == [2, 16, 7] and
            config["output_shape"] == [16, 7] and config["denoiser_steps"] == 10 and
            config["cfg_scale"] == 1.5 and config["unnorm_key"] == "fractal20220817_data", "CogACT fixed DDIM")
    inputs = read(source / "inputs-read.json")
    require(inputs["sha256"] == REQUEST_SHA, "CogACT archive SHA")
    for index, (actual, noise, expected) in enumerate(zip(inputs["rows"], read(source / "noise-proof.json"),
                                                          observations, strict=True)):
        require(actual["index"] == noise["index"] == index and actual["front_sha256"] ==
                expected["sha256"]["front"] and actual["instruction_sha256"] ==
                expected["sha256"]["instruction_utf8"] and noise["source_noise_sha256"] ==
                expected["sha256"]["noise_cogact"], "CogACT actual per-request input")
        if code == "A":
            require(noise["noise_dtype"] == "torch.float32" and
                    noise["actual_noise_sha256"] == noise["source_noise_sha256"], "CogACT Eager source noise")
        else:
            require(noise["noise_dtype"] == "torch.bfloat16" and
                    noise["max_abs_graph_vs_native_entry_same_compiled_dit"] == 0, "CogACT B noise and action proof")
    if code == "A":
        require("native eager" in read(source / "status.json")["actual_mode"] and trace is None,
                "CogACT native Eager")
    else:
        proof = read(source / "compiled-and-captured.json")
        require(proof["captures"] == 1 and proof["compiler_graphs"][0]["backend"] == "inductor" and
                trace["graph_launch_apis"]["cudaGraphLaunch"] > 0 and
                config["vlm_parameter_dtype"] == config["denoiser_parameter_dtype"] == "torch.bfloat16",
                "CogACT actual Inductor and CUDA Graph")
    return {"checkpoint_sha256": checkpoint["sha256"], "vlm_dtype": config["vlm_parameter_dtype"],
            "dit_dtype": config["denoiser_parameter_dtype"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--snapshot", action="store_true")
    args = parser.parse_args()
    run = args.run.resolve()
    history = run.parent
    native, c16 = history / NATIVE_DIR, history / C16_DIR
    frozen = check_frozen(run)
    require(frozen["archive_sha256"] == REQUEST_SHA and sha(run / "provenance/comparison.md") == CONFIG_SHA,
            "Current frozen archives")
    require(all(sha(p / "inputs/requests.npz") == REQUEST_SHA for p in (native, c16)), "Historic fixture copies")
    report = {"fixture_sha256": REQUEST_SHA, "comparison_sha256": CONFIG_SHA, "arms": {}}
    source_files = {}
    for entry in read(c16 / "report_manifest.json")["arms"]:
        model, code = entry["model"], entry["arm"]
        if code not in ("A", "B", "C"):
            continue
        key = f"{model}/{code}"
        if entry["status"] == "NOT RUN":
            recheck = read(run / "provenance/cogact-public-16bit-recheck.json")
            require(key == "cogact/C" and recheck["revision"] == PUBLIC_REV and
                    all(row["error"].startswith("Unknown config: cogact") for row in recheck["checks"]) and
                    {row["use_fp16"] for row in recheck["checks"]} == {False, True}, "CogACT C public registry")
            report["arms"][key] = dict(status="NOT RUN", reason=entry["reason"],
                                       evidence="provenance/cogact-public-16bit-recheck.json")
            source_files["provenance/cogact-public-16bit-upstream.json"] = c16 / "provenance/cogact-public-16bit-upstream.json"
            continue
        require(entry["status"] == "PASS", (key, entry["status"]))
        source = (c16 / entry["samples"]).resolve().parent
        config_path = source / "config.json"
        if not config_path.exists():
            config_path = source / "actual-config.json"
        config = read(config_path)
        _, action_check = check_arm(c16, entry, frozen)
        trace = trace_proof(source)
        check = {"pi05": pi05_check, "groot": groot_check, "cogact": cogact_check}[model]
        params = [code, source, config, frozen["observations"], trace]
        if model == "cogact":
            params.append(native)
        details = check(*params)
        destination = f"controls/{key}"
        files = {p.name: p for p in source.iterdir() if p.is_file()}
        for label, raw in entry.get("evidence", {}).items():
            original = (c16 / raw).resolve()
            if original.is_file() and original.parent != source and raw.endswith((".log", "manifest.json", "checkpoint.json")):
                files.setdefault(original.name, original)
        report["arms"][key] = dict(status="PASS", origin=str(source.relative_to(history)),
                                   samples=f"{destination}/samples.json", action_verification=action_check,
                                   latency_field=entry.get("latency_field", "wall_ms"), config=details,
                                   trace=trace, files={name: sha(p) for name, p in sorted(files.items())})
        source_files.update({f"{destination}/{name}": path for name, path in files.items()})
    require(set(report["arms"]) == {f"{model}/{arm}" for model in MODELS for arm in "ABC"},
            "Controls inventory")
    if args.snapshot:
        for rel, source in source_files.items():
            target = run / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                shutil.copy2(source, target)
            require(sha(source) == sha(target), f"Snapshot differs {rel}")
    (run / "provenance/abc-audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                                   encoding="utf-8")
    print(json.dumps({key: value["status"] for key, value in report["arms"].items()}))


if __name__ == "__main__":
    main()
