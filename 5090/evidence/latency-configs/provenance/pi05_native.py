"""Measure the OpenPI LIBERO Eager path and compiled BF16 CUDA Graph."""

import argparse
from collections import Counter
import dataclasses
import hashlib
import inspect
import json
import os
from pathlib import Path
import textwrap
import time
import types
from unittest.mock import patch

import jax
import numpy as np
import torch


def digest(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def install_capture_rewrites(model, method, replacements):
    """Replace audited host scalar constructions with equivalent device fills."""
    native = inspect.unwrap(getattr(model, method).__func__)
    source = textwrap.dedent(inspect.getsource(native))
    for before, after in replacements.items():
        if source.count(before) != 1:
            raise ValueError(("Pinned OpenPI source changed", method, before))
        source = source.replace(before, after)
    namespace = dict(native.__globals__)
    exec(compile(source, f"<OpenPI CUDA Graph {method}>", "exec"), namespace)
    setattr(model, method, types.MethodType(namespace[native.__name__], model))
    return source


class NativeGraph:
    def __init__(self, model, out, scope):
        self.graph = None
        self.replays = 0
        self.compiles = []
        self.scope = scope
        self.out = out
        self.model = model
        self.native_sample = model.sample_actions
        self.native_denoise = model.denoise_step
        (out / "captured_sampler.py.txt").write_text(install_capture_rewrites(model, "sample_actions", {
            "while time >= -dt / 2:": "for _ in range(num_steps):",
            "dt = torch.tensor(dt, dtype=torch.float32, device=device)": "dt = torch.full((), dt, dtype=torch.float32, device=device)",
            "time = torch.tensor(1.0, dtype=torch.float32, device=device)": "time = torch.ones((), dtype=torch.float32, device=device)",
        }))
        (out / "captured_prefix.py.txt").write_text(install_capture_rewrites(model, "embed_prefix", {
            "torch.tensor(att_masks, dtype=torch.bool, device=pad_masks.device)":
                "torch.zeros(len(att_masks), dtype=torch.bool, device=pad_masks.device)",
        }))
        from torch._inductor import config as inductor_config
        inductor_config.triton.cudagraphs = False
        backend = torch._dynamo.lookup_backend("inductor")

        def tracked_compile(graph, example_inputs):
            started = time.perf_counter()
            compiled = backend(graph, example_inputs)
            self.compiles.append(dict(nodes=len(list(graph.graph.nodes)),
                                      backend_seconds=time.perf_counter() - started))
            print("Inductor compile", self.compiles[-1], flush=True)
            return compiled

        def compile_fn(fn):
            return torch.compile(fn, backend=tracked_compile, dynamic=False, fullgraph=False)

        if scope == "denoise":
            model.denoise_step = compile_fn(model.denoise_step)
        else:
            for name in ("action_in_proj", "action_out_proj", "time_mlp_in", "time_mlp_out"):
                linear = getattr(model, name)
                linear.forward = compile_fn(linear.forward)

    def copy_inputs(self, observation, noise):
        self.static_noise.copy_(noise)
        jax.tree.map(lambda pinned, live: pinned.copy_(live), self.static_observation, observation)

    def __call__(self, device, observation, noise, num_steps):
        if num_steps != 10:
            raise ValueError("Expected ten denoising steps")
        if self.graph is None:
            init = time.perf_counter()
            self.static_observation = jax.tree.map(torch.clone, observation)
            self.static_noise = noise.clone()
            torch.cuda.synchronize()
            with patch.object(self.model, "denoise_step", self.native_denoise):
                reference = self.native_sample(device, observation, noise, num_steps)
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(3):
                    warm = self.model.sample_actions(device, self.static_observation, self.static_noise, num_steps)
            side.synchronize()
            self.warm_compile_s = time.perf_counter() - init
            self.loop_max_abs = float((reference - warm).abs().max().item())
            if not torch.isfinite(warm).all() or self.loop_max_abs > 0.05 or not self.compiles:
                raise RuntimeError(f"Compiled native warmup failed: {self.loop_max_abs=}, {self.compiles=}")
            capture = time.perf_counter()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=side):
                self.static_action = self.model.sample_actions(device, self.static_observation, self.static_noise, num_steps)
            self.capture_s = time.perf_counter() - capture
        self.copy_inputs(observation, noise)
        self.graph.replay()
        self.replays += 1
        return self.static_action


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("A", "B"))
    parser.add_argument("run", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("norm_dir", type=Path)
    parser.add_argument("--compile-scope", choices=("denoise", "projections"), default="denoise")
    args = parser.parse_args()
    from openpi.training import config
    from openpi.shared import normalize
    from openpi.models_pytorch.pi0_pytorch import PI0Pytorch
    from openpi_local_policy_config import create_trained_policy

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name() != "NVIDIA GeForce RTX 5090":
        raise RuntimeError("Expected a single Xubo RTX 5090")
    fixture = args.run / "inputs/requests.npz"
    manifest = json.loads(fixture.with_name("manifest.json").read_text())
    fixture_sha = file_sha(fixture)
    if fixture_sha != manifest["archive_sha256"]:
        raise ValueError("Frozen input archive SHA-256 differs")
    with np.load(fixture, allow_pickle=False) as loaded:
        requests = dict(loaded)
    receipt = json.loads((args.checkpoint / "checkpoint-verification.json").read_text())
    checkpoint_sha = file_sha(args.checkpoint / "model.safetensors")
    norm_sha = file_sha(args.norm_dir / "norm_stats.json")
    if (receipt["status"], receipt["sha256"], receipt["normalization_sha256"]) != ("PASS", checkpoint_sha, norm_sha):
        raise ValueError("OpenPI checkpoint or normalization differs from verification")
    initial = time.perf_counter()
    spec = config.get_config("pi05_libero")
    spec = dataclasses.replace(spec, model=dataclasses.replace(spec.model, pytorch_compile_mode=None))
    assert spec.model.action_horizon == 10 and not spec.model.discrete_state_input
    original_init = PI0Pytorch.__init__

    def initialize_without_unused_head(model, config):
        original_init(model, config)
        # The official JAX source has no action-expert vocabulary head.
        # Native policy sampling reads the expert hidden states directly.
        model.paligemma_with_expert.gemma_expert.lm_head = None

    with patch.object(PI0Pytorch, "__init__", initialize_without_unused_head):
        policy = create_trained_policy(spec, args.checkpoint, norm_stats=normalize.load(args.norm_dir),
                                       pytorch_device="cuda:0", sample_kwargs={"num_steps": 10})
    model = policy._model
    load_s = time.perf_counter() - initial
    graph_fn = NativeGraph(model, args.out, args.compile_scope) if args.arm == "B" else None
    native = policy._sample_actions
    observed = []
    if graph_fn:
        policy._sample_actions = graph_fn

    def query(index):
        observation = {"observation/image": requests["front224"][index],
                       "observation/wrist_image": requests["wrist224"][index],
                       "observation/state": requests["state"][index],
                       "prompt": str(requests["instruction"][index])}
        noise = requests["noise_pi05"][index]
        return policy.infer(observation, noise=noise)["actions"]

    def audit(device, observation, noise, num_steps):
        graph_or_native = graph_fn or native
        result = graph_or_native(device, observation, noise, num_steps)
        used = dict(images={name: digest(value.detach().cpu().numpy()) for name, value in observation.images.items()},
                    masks={name: value.tolist() for name, value in observation.image_masks.items()},
                    noise_sha256=digest(noise.detach().cpu().numpy()),
                    prompt_token_ids=observation.tokenized_prompt[observation.tokenized_prompt_mask].tolist(),
                    input_noise_shape=list(noise.shape), raw_output_shape=list(result.shape), num_steps=num_steps)
        observed.append(used)
        return result

    warm = time.perf_counter()
    policy._sample_actions = audit
    for index, row in enumerate(manifest["observations"]):
        output = query(index)
        if output.shape != (10, 7) or not np.isfinite(output).all():
            raise ValueError((index, output.shape))
        current = observed[-1]
        if (
            current["noise_sha256"] != row["sha256"]["noise_pi05"]
            or current["input_noise_shape"] != [1, 10, 32]
            or current["raw_output_shape"] != [1, 10, 32]
            or sum(sum(values) for values in current["masks"].values()) != 2
        ):
            raise ValueError((index, current))
        current["observation"] = index
        current["source_sha256"] = row["sha256"]
    policy._sample_actions = graph_fn or native
    torch.cuda.synchronize()
    warm_s = time.perf_counter() - warm
    rows, actions = [], {}
    graph_before = graph_fn.replays if graph_fn else 0
    for rep in range(manifest["repetitions"]):
        for index, meta in enumerate(manifest["observations"]):
            torch.cuda.synchronize()
            start = time.perf_counter_ns()
            action = query(index)
            elapsed = (time.perf_counter_ns() - start) / 1e6
            if action.shape != (10, 7) or not np.isfinite(action).all():
                raise ValueError((index, action.shape))
            key = f"rep{rep}-obs{index}"
            rows.append(dict(rep=rep, index=index, sequence=meta["sequence"], frame=meta["frame"],
                             seed=meta["seed"], wall_ms=elapsed, action=key))
            actions[key] = action.copy()
    graph_count = graph_fn.replays - graph_before if graph_fn else 0
    if graph_fn and graph_count != len(rows):
        raise ValueError("CUDA Graph did not replay for every timed query")
    if graph_fn:
        from torch.profiler import profile, ProfilerActivity
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            query(0)
            torch.cuda.synchronize()
        prof.export_chrome_trace(str(args.out / "graph-trace.json"))
        apis = sorted({e.key for e in prof.key_averages() if "GraphLaunch" in e.key})
        if not apis:
            raise ValueError("No CUDA Graph launch recorded by the diagnostic profiler")
    else:
        apis = []
    save(args.out / "samples.json", rows)
    np.savez_compressed(args.out / "actions.npz", **actions)
    save(args.out / "inputs-read.json", observed)
    save(args.out / "config.json", dict(
        status="PASS", model="pi05", arm=args.arm, implementation="OpenPI PyTorch PI0Pytorch",
        checkpoint_load_adapter="Removed the unused expert vocabulary head absent from the official JAX source, then strict load",
        source_revision=receipt["openpi_revision"], checkpoint_sha256=checkpoint_sha, norm_sha256=norm_sha,
        fixture_sha256=fixture_sha, num_steps=10, internal_shape=[1, 10, 32], output_shape=[10, 7],
        observed_cuda_device=torch.cuda.get_device_name(), torch=torch.__version__, torch_cuda=torch.version.cuda,
        visible_cuda_devices=os.environ.get("CUDA_VISIBLE_DEVICES"), resident_parameter_dtypes={
            str(dtype): count for dtype, count in Counter(p.dtype for p in model.parameters()).items()},
        load_seconds=load_s, input_warmup_seconds=warm_s, graph_replays=graph_count, graph_launch_apis=apis,
        compile_scope=args.compile_scope if graph_fn else None, inductor_graphs=graph_fn.compiles if graph_fn else [],
        graph_capture_seconds=graph_fn.capture_s if graph_fn else None,
        compile_warmup_seconds=graph_fn.warm_compile_s if graph_fn else None,
        inductor_backend_seconds=sum(item["backend_seconds"] for item in graph_fn.compiles) if graph_fn else None,
        warmup_excluding_inductor_backend_and_capture_seconds=(
            warm_s - graph_fn.capture_s - sum(item["backend_seconds"] for item in graph_fn.compiles)
            if graph_fn else warm_s
        ),
        eager_vs_static_warmup_max_abs=graph_fn.loop_max_abs if graph_fn else None,
    ))
    print(args.arm, "PASS", len(rows), "P50", float(np.median([row["wall_ms"] for row in rows])), flush=True)


if __name__ == "__main__":
    main()
