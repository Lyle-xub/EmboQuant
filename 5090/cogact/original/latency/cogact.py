"""Run CogACT Base on frozen LIBERO inputs on RTX 5090."""

import argparse
from collections.abc import Mapping
from contextlib import ExitStack, contextmanager
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from cogact_base import load_checkpoint, native_predict


HERE = Path(__file__).resolve().parent
NATIVE = Path(os.environ.get("QMQ_COGACT_NATIVE_GRAPH_ROOT", os.environ.get("VLA_NATIVE_RUNTIME", str(HERE))))
MODELS = Path(os.environ["QMQ_COGACT_MODELS_ROOT"])
REVISION = "6550bf0992f162fc5d74f14ffee30771a9433363"
CHECKPOINT = Path(os.environ.get("QMQ_COGACT_CHECKPOINT", MODELS / "weights/cogact/checkpoints/CogACT-Base.pt"))
if CHECKPOINT.is_dir():
    CHECKPOINT /= "checkpoints/CogACT-Base.pt"
STEPS = 10
CFG = 1.5
UNNORM = "fractal20220817_data"


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def digest(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def write(path, value):
    temporary = path.with_suffix(".pending")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def load_requests(path):
    with np.load(path, allow_pickle=False) as data:
        front, noise, state = (data[k].copy() for k in ("front", "noise_cogact", "state"))
        instructions, sequences, frames, seeds = (data[k].tolist() for k in
                                                  ("instruction", "sequence", "frame", "seed"))
    assert front.dtype == np.uint8 and front.ndim == 4 and front.shape[-1] == 3
    assert noise.dtype == np.float32 and noise.shape == (len(front), 16, 7)
    assert len(state) == len(front)
    requests = []
    for i, (image, eps, robot, prompt, sequence, frame, seed) in enumerate(
        zip(front, noise, state, instructions, sequences, frames, seeds, strict=True)
    ):
        boundary = i == 0 or sequence != sequences[i-1]
        query = 0 if boundary else query + 1
        stride = 1 if boundary else frame - frames[i-1]
        assert stride > 0 and isinstance(prompt, str) and prompt
        metadata = dict(index=i, sequence=str(sequence), query=query, frame=int(frame),
                        stride=int(stride), seed=int(seed), instruction=prompt,
                        instruction_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                        front_sha256=digest(image), state_sha256=digest(robot), noise_sha256=digest(eps),
                        sequence_start=boundary)
        pil = Image.fromarray(image)
        assert digest(np.asarray(pil)) == metadata["front_sha256"]
        requests.append((metadata, pil, image, robot, torch.from_numpy(eps[None])))
    return requests


def checkpoint_identity():
    metadata = MODELS / "weights/cogact/pinned_hub_file_metadata.json"
    source = json.loads(metadata.read_bytes())
    file = next(row for row in source["siblings"] if row["rfilename"] == "checkpoints/CogACT-Base.pt")
    actual = dict(repo=source["id"], revision=source["sha"], path=str(CHECKPOINT),
                  byte_size=CHECKPOINT.stat().st_size, sha256=sha(CHECKPOINT))
    assert actual["repo"] == "CogACT/CogACT-Base" and actual["revision"] == REVISION
    assert (actual["byte_size"], actual["sha256"]) == (file["size"], file["lfs"]["sha256"])
    actual["support_files"] = {
        str(path.relative_to(MODELS)): sha(path)
        for path in (CHECKPOINT.parent.parent / "config.json",
                     CHECKPOINT.parent.parent / "config.yaml",
                     CHECKPOINT.parent.parent / "dataset_statistics.json",
                     *sorted(path for path in (MODELS / "assets/cog_tokenizer").rglob("*") if path.is_file()))
    }
    return actual


def load_policy(checkpoint=CHECKPOINT):
    core = load_checkpoint(MODELS, Path(checkpoint))
    model_checkpoint = next(parameter for parameter in core.action_model.net.parameters())
    assert model_checkpoint.dtype == torch.float32
    core.action_model.create_ddim(ddim_step=STEPS)
    assert core.action_model.ddim_diffusion.num_timesteps == STEPS
    assert (core.future_action_window_size + 1, core.action_model.in_channels) == (16, 7)
    return core


class NativeSession:
    """Keep the published eager or compiled-Graph model resident across requests."""

    def __init__(self, core, arm):
        self.core, self.arm = core, arm
        self.prompt = None
        self.eager = native_predict(core)
        self.graphs = {}
        if arm == "B":
            from cogact_graph import source_functions

            self.net = core.action_model.net.to(dtype=torch.bfloat16)
            self.prepare, self.resident = source_functions(core)
            self.denoiser = torch.compile(self.net.forward, fullgraph=True, dynamic=False)

    def set_prompt(self, instruction):
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("Supply a CogACT task instruction")
        self.prompt = instruction

    def _denoise(self, x, t, z):
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            return self.denoiser(x, t, z)

    @torch.inference_mode()
    def infer(self, observation, instruction=None, *, initial_noise=None):
        if isinstance(observation, Mapping):
            instruction = observation.get("instruction", instruction)
            observation = observation["front"]
        instruction = self.prompt if instruction is None else instruction
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("Supply a CogACT task instruction")
        rgb = np.asarray(observation)
        if rgb.ndim != 3 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8 or not rgb.size:
            raise ValueError("Expected a nonempty uint8 RGB camera image")
        image = Image.fromarray(np.ascontiguousarray(rgb))
        if initial_noise is not None:
            initial_noise = torch.as_tensor(initial_noise)
            if initial_noise.shape == (16, 7):
                initial_noise = initial_noise.unsqueeze(0)
            if initial_noise.dtype != torch.float32 or initial_noise.shape != (1, 16, 7):
                raise ValueError("Expected FP32 CogACT initial noise shaped [16,7] or [1,16,7]")
        if self.arm == "A":
            return self.eager(image, instruction, unnorm_key=UNNORM, cfg_scale=CFG, use_ddim=True,
                              num_ddim_steps=STEPS, initial_noise=initial_noise)[0]

        from cogact_graph import all_camera_prefill, decode, freeze_solver_constants
        from native_graph import Captured, signature

        device = next(self.net.parameters()).device
        noise = torch.randn((1, 16, 7), device=device) if initial_noise is None else initial_noise.to(device)
        values = (*self.prepare(image, instruction), noise)
        key = signature(values)
        if key not in self.graphs:
            with (patch.object(self.net, "forward", self._denoise), freeze_solver_constants(self.core) as resources,
                  all_camera_prefill(self.core), torch._inductor.config.patch({"triton.cudagraphs": False})):
                embedder = self.net.t_embedder
                embedder.timestep_embedding(torch.zeros(2, dtype=torch.long, device=device),
                                             embedder.frequency_embedding_size)
                self.graphs[key] = Captured(self.resident, values), resources
        graph, _ = self.graphs[key]
        return decode(self.core, graph(values).float())

    __call__ = infer
    forward = infer
    predict = infer

    def close(self):
        self.graphs.clear()
        self.core = self.eager = self.net = self.prepare = self.resident = self.denoiser = None


def load_session(spec):
    arm = spec.get("arm", spec["config"]).upper()
    if arm not in ("A", "B"):
        raise ValueError("Native CogACT session requires A or B")
    checkpoint = Path(spec["checkpoint"])
    if checkpoint.is_dir():
        checkpoint = checkpoint / "checkpoints/CogACT-Base.pt"
    return NativeSession(load_policy(checkpoint), arm)


def protocol(core):
    sampler = core.action_model.ddim_diffusion
    return dict(internal_action_shape=[1, core.future_action_window_size + 1, core.action_model.in_channels],
                cfg_action_shape=[2, 16, 7], output_shape=[16, 7], denoiser_steps=STEPS,
                ddim_timestep_map=sampler.timestep_map, cfg_scale=CFG, unnorm_key=UNNORM,
                camera="LIBERO front RGB", neural_inputs=["front RGB", "instruction", "initial noise"],
                source_noise_dtype="float32",
                vlm_parameter_dtype=str(next(core.vlm.parameters()).dtype),
                denoiser_parameter_dtype=str(next(core.action_model.net.parameters()).dtype),
                tf32_matmul=torch.backends.cuda.matmul.allow_tf32, tf32_cudnn=torch.backends.cudnn.allow_tf32)


@contextmanager
def check_initial_noise(core, expected, result):
    sampler = core.action_model.ddim_diffusion
    original = sampler.ddim_sample_loop

    def check(denoise, shape, noise, **kwargs):
        assert tuple(shape) == tuple(noise.shape) == (2, 16, 7)
        assert kwargs["eta"] == 0.0 and kwargs["model_kwargs"]["cfg_scale"] == CFG
        assert torch.equal(noise[0], noise[1])
        actual = noise[:1].detach().float().cpu().numpy()
        rounded = expected.to(dtype=noise.dtype).float().numpy()
        assert np.array_equal(actual, rounded)
        result.update(initial_noise_shape=list(noise.shape), noise_dtype=str(noise.dtype),
                      actual_noise_sha256=digest(actual), source_noise_sha256=digest(expected.numpy()))
        return original(denoise, shape, noise, **kwargs)

    with patch.object(sampler, "ddim_sample_loop", check):
        yield
    if not result:
        raise RuntimeError("No DDIM sampler consumed the frozen noise")


def trace_replay(out, query):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                            torch.profiler.ProfilerActivity.CUDA]) as prof:
        query()
        torch.cuda.synchronize()
    prof.export_chrome_trace(str(out / "graph-trace.json.gz"))
    kernels = [event.name for event in prof.events() if event.device_type == torch.autograd.DeviceType.CUDA]
    launches = [event.name for event in prof.events() if "cudagraphlaunch" in event.name.casefold()]
    if not kernels or not launches:
        raise RuntimeError("Profiler did not observe a device Graph launch")
    return dict(cuda_events=len(kernels), cuda_graph_launches=len(launches),
                graph_launch_names=sorted(set(launches)), kernel_names=sorted(set(kernels)))


def measure(out, requests, reps, query, graph=False, after=None):
    rows, actions = [], {}
    for rep in range(reps):
        for request in requests:
            meta = request[0]
            torch.cuda.synchronize()
            start = time.perf_counter_ns()
            y, evidence = query(request, rep)
            torch.cuda.synchronize()
            ms = (time.perf_counter_ns() - start) / 1e6
            if y.shape != (16, 7) or not np.isfinite(y).all():
                np.save(out / "invalid-action.npy", y)
                raise RuntimeError(f"Invalid action in rep {rep} query {meta['index']}: "
                                   f"shape={y.shape}, dtype={y.dtype}, finite={np.isfinite(y).sum()}/{y.size}")
            if graph and evidence.get("graph_replays", 0) < 1:
                raise RuntimeError("No Graph replay in a timed query")
            key = f"r{rep}-q{meta['index']}"
            actions[key] = y.copy()
            if after is not None:
                evidence.update(after())
            rows.append(dict(rep=rep, index=meta["index"], sequence=meta["sequence"],
                             frame=meta["frame"], seed=meta["seed"], ms=ms, action=key, **evidence))
    np.savez_compressed(out / "actions.npz", **actions)
    write(out / "samples.json", rows)
    values = [row["ms"] for row in rows]
    return rows, {"n": len(values), "p50_ms": float(np.percentile(values, 50)),
                  "p95_ms": float(np.percentile(values, 95)), "min_ms": min(values), "max_ms": max(values)}


def run_a(core, out, requests, reps):
    from native_graph import no_flashrt

    predict = native_predict(core)

    def query(request, _):
        _, image, _, _, noise = request
        return predict(image, request[0]["instruction"], unnorm_key=UNNORM, cfg_scale=CFG,
                       use_ddim=True, num_ddim_steps=STEPS, initial_noise=noise)[0], {}

    proof = []
    started = time.perf_counter()
    for request in requests:
        evidence = {}
        with check_initial_noise(core, request[-1], evidence):
            query(request, -1)
        proof.append(dict(index=request[0]["index"], **evidence))
    torch.cuda.synchronize()
    warmup = time.perf_counter() - started
    _, stats = measure(out, requests, reps, query)
    no_flashrt()
    write(out / "noise-proof.json", proof)
    return dict(actual_mode="official CogACT native eager predict_action", warmup_s=warmup, **stats)


def run_b(core, out, requests, reps):
    from cogact_graph import all_camera_prefill, decode, freeze_solver_constants, source_functions
    from native_graph import Captured, no_flashrt, signature
    from torch._dynamo.backends.registry import lookup_backend

    net = core.action_model.net.to(dtype=torch.bfloat16)
    proof = []
    compiled_graphs = []
    original = net.forward
    backend = lookup_backend("inductor")

    def compile_backend(graph, inputs):
        started = time.perf_counter()
        print(f"Compiling CogACT DiT graph with {len(graph.graph.nodes)} FX nodes", flush=True)
        executable = backend(graph, inputs)
        compiled_graphs.append(dict(backend="inductor", nodes=len(graph.graph.nodes),
                                    compile_s=time.perf_counter() - started))
        return executable

    compiled = torch.compile(original, backend=compile_backend, fullgraph=True, dynamic=False)

    def denoise(x, t, z):
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            return compiled(x, t, z)

    prepare, resident = source_functions(core)
    captures = {}
    capture_times = []

    def inputs(request):
        meta, image, _, _, noise = request
        return (*prepare(image, meta["instruction"]), noise.to("cuda"))

    def query(request, _):
        values = inputs(request)
        output = captures[signature(values)](values)
        return decode(core, output.float()), dict(graph_replays=1)

    started = time.perf_counter()
    predict = native_predict(core)
    with (patch.object(net, "forward", denoise), freeze_solver_constants(core), ExitStack() as staging,
          torch._inductor.config.patch({"triton.cudagraphs": False})):
        # The archived graph helper lazily populates the cosine frequency table.
        # Populate it without Dynamo before the first compiled DiT call.
        net.t_embedder.timestep_embedding(torch.zeros(2, dtype=torch.long, device="cuda"),
                                          net.t_embedder.frequency_embedding_size)
        native_actions = [predict(image, meta["instruction"], unnorm_key=UNNORM, cfg_scale=CFG, use_ddim=True,
                                  num_ddim_steps=STEPS, initial_noise=noise)[0]
                          for meta, image, _, _, noise in requests]
        staging.enter_context(all_camera_prefill(core))
        for request, native in zip(requests, native_actions, strict=True):
            values = inputs(request)
            evidence = {}
            with check_initial_noise(core, request[-1], evidence):
                plain = decode(core, resident(*values).float())
            key = signature(values)
            if key not in captures:
                capture_start = time.perf_counter()
                print(f"Capturing native CogACT resident graph for prompt shape {tuple(values[0].shape)}", flush=True)
                captures[key] = Captured(resident, values)
                capture_times.append(time.perf_counter() - capture_start)
            replay = decode(core, captures[key](values).float())
            difference = np.abs(plain - replay)
            assert plain.shape == replay.shape == native.shape == (16, 7), (plain.shape, replay.shape, native.shape)
            assert np.isfinite(replay).all() and difference.max() <= 1e-5
            proof.append(dict(index=request[0]["index"], max_abs_graph_vs_compiled_eager=float(difference.max()),
                              max_abs_graph_vs_native_entry_same_compiled_dit=float(np.abs(replay - native).max()),
                              mask_shape=list(values[2].shape), token_ids_shape=list(values[0].shape), **evidence))
        torch.cuda.synchronize()
        warmup = time.perf_counter() - started
        compiled_count = len(compiled_graphs)
        if not compiled_count:
            raise RuntimeError("TorchInductor was never called")
        write(out / "noise-proof.json", proof)
        write(out / "compiled-and-captured.json", dict(captures=len(captures),
                                                       capture_preparation_times_s=capture_times,
                                                       compiler_graphs=compiled_graphs))
        _, stats = measure(out, requests, reps, query, graph=True)
        assert len(compiled_graphs) == compiled_count
        prof = trace_replay(out, lambda: query(requests[0], -2))

    no_flashrt()
    write(out / "noise-proof.json", proof)
    write(out / "graph-proof.json", dict(captures=len(captures), capture_preparation_times_s=capture_times,
                                         compiler_graphs=compiled_graphs, **prof))
    return dict(actual_mode="native BF16, TorchInductor for the DiT forward, whole-device CUDA Graph",
                parameter_dtype="torch.bfloat16", compile_scope="CogACT.action_model.net.forward",
                graph_scope="vision, language prefill, CFG, all 10 DDIM steps",
                compiled_graphs=compiled_count, graph_captures=len(captures),
                compile_s=sum(row["compile_s"] for row in compiled_graphs),
                graph_capture_preparation_s=sum(capture_times), total_untimed_preparation_s=warmup, **stats)


def run_d(core, parent, requests, reps, load_s):
    release = Path(os.environ["QMQ_COGACT_A16_ROOT"])
    policy = release / "repo/flashrt_a16/full_policy"
    artifacts = release / "source-built-v3"
    study = policy / "runtime" / json.loads((policy / "layout.json").read_bytes())["study"]
    os.environ.update(VLA_FULL_POLICY_WORKSPACE=os.environ["VLA_CODE_ROOT"],
                      VLA_FULL_POLICY_FRAGMENT_BIN=str(artifacts / "fragments/bin"),
                      VLA_FULL_POLICY_KERNEL_LIB_DIR=str(artifacts),
                      VLA_PREVIOUS=str(MODELS.parent),
                      FLASHRT_POLICY_KERNEL_LIB=str(artifacts / "libflashrt_slice_policy.so"))
    sys.path[:0] = [str(study / part) for part in ("FlashRT", "campaign", "stream")]
    from support import init, DEPTHS
    inventory = init("cogact")
    from combined import make_controller
    from install_policy import install
    from run import attached
    from runtime import Runtime
    from flash_rt.models.cogact.slice_dit import install_policy_stages
    from flash_rt.core.interop_graph import StageGraph, use_flashrt_graphs
    from cogact_vlm_graph import report_targets

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    predict = native_predict(core)
    state = make_controller("cogact", DEPTHS["cogact"])
    started = time.perf_counter()
    packed, _ = install(core, "cogact", "flashpaddedmix", state, inventory)
    keys = ("id", "members", "category", "K", "M", "has_bias", "depths", "canonical_planes_sha256",
            "physical_code_bytes", "bank_backend", "padded_fragment", "selected_routes")
    identity = {key: packed[key] for key in ("backend", "depth_plan", "logical_projections", "physical_banks")}
    identity["declared_banks"] = [{key: row[key] for key in keys} for row in packed["declared_banks"]]
    expected = json.loads((policy / "reference/cogact/installation.json").read_bytes())
    if identity != expected:
        raise RuntimeError("Original CogACT A16 bank or bitwidth selection differs from its frozen release")
    stages = install_policy_stages(core, "cogact")
    torch.cuda.synchronize()
    setup = time.perf_counter() - started
    write(parent / "installation.json", packed)
    write(parent / "stages.json", stages)
    for arm in ("D2", "D1"):
        out = parent / arm
        out.mkdir()
        enabled = arm == "D1"
        state.arm(enabled)
        with use_flashrt_graphs(model="cogact") as counters:
            engine = Runtime(core, "cogact", state)
            capture_times = []
            old_begin, old_end = StageGraph.capture_begin, StageGraph.capture_end

            def record_begin(graph, *args, **kwargs):
                graph.record_start = time.perf_counter()
                return old_begin(graph, *args, **kwargs)

            def record_end(graph):
                result = old_end(graph)
                capture_times.append(time.perf_counter() - graph.record_start)
                return result

            def query(request, rep):
                meta, pil, image, robot, noise = request
                if meta["sequence_start"]:
                    state.clear()
                before = counters["replays"]
                state.begin(rep, meta, (image,), robot)
                y = predict(pil, meta["instruction"], unnorm_key=UNNORM, cfg_scale=CFG, use_ddim=True,
                            num_ddim_steps=STEPS, initial_noise=noise)[0]
                routes = [event["route"] for event in state.events]
                bits = [event["bits"] for event in state.events]
                assert routes == state.plan and bits == list(DEPTHS["cogact"]) and len(routes) == STEPS
                state.publish()
                return y, dict(routes=routes, bits=bits, denoise_steps=len(routes),
                               graph_replays=counters["replays"] - before,
                               step_hits=routes.count("step"), chunk_hits=routes.count("chunk"),
                               chunk_gate=state.chunk_ok, chunk_distance=state.observation_distance,
                               skipped_blocks=sum(event["physical_blocks_skipped"] for event in state.events),
                               chunk_source_queries={str(step): source[2] for step, source in state.sources.items()})

            with (patch.object(StageGraph, "capture_begin", record_begin),
                  patch.object(StageGraph, "capture_end", record_end),
                  attached(engine, "cogact", "graph", True)):
                started = time.perf_counter()
                proof = []
                for request in requests:
                    evidence = {}
                    with check_initial_noise(core, request[-1], evidence):
                        query(request, -1)
                    proof.append(dict(index=request[0]["index"], **evidence))
                torch.cuda.synchronize()
                warmup = time.perf_counter() - started
                captures = counters["captures"]
                rows, stats = measure(out, requests, reps, query, graph=True)
                if captures != counters["captures"]:
                    raise RuntimeError("Untimed warmup did not cover all Graph signatures")
                step, chunk = (sum(row[field] for row in rows) for field in ("step_hits", "chunk_hits"))
                if (step > 0, chunk > 0) != (enabled, enabled):
                    raise RuntimeError(f"Unexpected {arm} residual reuse counts: {step}, {chunk}")
                assert not any(row["chunk_hits"] for row in rows if requests[row["index"]][0]["sequence_start"])
                measured_counters = dict(counters)
                def replay():
                    for request in requests[:2]:
                        query(request, -2)
                prof = trace_replay(out, replay)
            write(out / "noise-proof.json", proof)
            write(out / "graph-proof.json", dict(flashrt_graphs=measured_counters,
                                                   capture_times_s=capture_times,
                                                   ae_builds=engine.pool.builds, ae_replays=engine.pool.replays,
                                                   vlm=report_targets([(name, wrapper) for name, _, wrapper in
                                                                       engine.cog_targets]), **prof))
            write(out / "actual-config.json", dict(**protocol(core), reuse_enabled=enabled, bits=DEPTHS["cogact"],
                                                     scheduler_metadata="Frozen state enters the original reuse gate only",
                                                     installation_path="../installation.json",
                                                     installation_sha256=sha(parent / "installation.json"),
                                                     stages_sha256=sha(parent / "stages.json")))
            write(out / "status.json", dict(status="PASS", arm=arm, actual_mode="original A16 FlashRT staged Graph",
                                            checkpoint_load_s=load_s, quantization_and_stage_setup_s=setup,
                                            total_untimed_preparation_s=warmup, graph_capture_s=sum(capture_times),
                                            step_hits=step, chunk_hits=chunk,
                                            graph_captures=captures, **stats))
            engine.pool.entries.clear()
            del engine
        torch.cuda.empty_cache()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("A", "B", "D", "checkpoint"))
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reps", type=int, default=3)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    if args.arm == "checkpoint":
        write(args.out / "checkpoint.json", checkpoint_identity())
        return
    sys.path.append(str(NATIVE))
    assert torch.cuda.get_device_name() == "NVIDIA GeForce RTX 5090"
    torch.set_num_threads(4)
    torch.manual_seed(8721)
    requests = load_requests(args.inputs)
    write(args.out / "inputs-read.json", dict(file=str(args.inputs), sha256=sha(args.inputs),
                                              rows=[request[0] for request in requests]))
    start = time.perf_counter()
    core = load_policy()
    torch.cuda.synchronize()
    load_s = time.perf_counter() - start
    print(f"CogACT {args.arm} {len(requests)} queries checkpoint loaded in {load_s:.1f}s", flush=True)
    if args.arm == "D":
        run_d(core, args.out, requests, args.reps, load_s)
    else:
        function = run_a if args.arm == "A" else run_b
        stats = function(core, args.out, requests, args.reps)
        write(args.out / "actual-config.json", protocol(core))
        write(args.out / "status.json", dict(status="PASS", arm=args.arm, checkpoint_load_s=load_s, **stats))


if __name__ == "__main__":
    main()
