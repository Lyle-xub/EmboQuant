"""GR00T LIBERO-10 native and original-A16 runs on frozen requests."""

import argparse
from collections import Counter
from contextlib import ExitStack, contextmanager
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch

import numpy as np
import torch


NATIVE_GRAPH = os.environ.get("VLA_GROOT_NATIVE_GRAPH_SOURCE") or os.environ.get("VLA_NATIVE_RUNTIME")
MODEL_ROOT = Path(os.environ.get("VLA_GROOT_MODEL_ROOT") or (
    Path(os.environ.get("VLA_SHARED_ROOT", ".")) / "models_native"
))
MODEL_REPO = MODEL_ROOT / "Isaac-GR00T"
A16_RELEASE = Path(os.environ.get("VLA_GROOT_A16_RELEASE") or (
    Path(os.environ.get("VLA_CURRENT_ROOT", ".")) / "original-a16-release-side-20261128"
))
FULL_POLICY = Path(os.environ.get("VLA_GROOT_A16_POLICY") or A16_RELEASE / "repo/flashrt_a16/full_policy")
A16 = Path(os.environ.get("VLA_GROOT_A16_ROOT") or A16_RELEASE / "source-built-v3")
INTERNAL = (1, 40, 132)
OUTPUT = (16, 7)
NATIVE_DTYPE = torch.bfloat16
CAMERAS = {"image": "front", "wrist_image": "wrist"}


def digest(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def file_digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(path, value):
    temp = path.with_suffix(".writing")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def native_source_identity():
    root = MODEL_ROOT / "assets"
    identity = json.loads((root / "metadata_identity.json").read_text())
    files = {}
    for name, wanted in identity["equal_blob_ids"].items():
        payload = (root / "qwen" / name).read_bytes()
        blob = hashlib.sha1(f"blob {len(payload)}\0".encode() + payload).hexdigest()
        if blob != wanted:
            raise RuntimeError(f"Released NVIDIA/Qwen processor metadata changed: {name}")
        files[name] = {"git_blob": blob, "sha256": hashlib.sha256(payload).hexdigest()}
    head = subprocess.check_output(["git", "-C", MODEL_REPO, "rev-parse", "HEAD"], text=True).strip()
    return {"isaac_gr00t_git_head": head, "cosmos_processor": identity["Cosmos"], "processor_files": files}


def load_policy(checkpoint):
    sys.path.append(str(MODEL_ROOT))
    from factory_groot import checkpoint_backbone, register_inference

    register_inference()
    from gr00t.policy.gr00t_policy import Gr00tPolicy
    from transformers import AutoModel

    original = AutoModel.from_pretrained
    load_details = []

    def checked(*args, **kwargs):
        net, details = original(*args, output_loading_info=True, **kwargs)
        load_details.append(details)
        if any(details.values()):
            raise RuntimeError(f"Unmatched GR00T checkpoint tensors: {details}")
        return net

    with checkpoint_backbone(), patch.object(AutoModel, "from_pretrained", side_effect=checked):
        policy = Gr00tPolicy("libero_sim", str(checkpoint), device="cuda:0")
    policy.model.backbone._reset_rotary_inv_freq()
    if len(load_details) != 1:
        raise RuntimeError(f"Unexpected checkpoint model loader calls: {len(load_details)}")
    return policy, load_details[0]


def requests(run, policy):
    path = run / "inputs/requests.npz"
    state_path = MODEL_REPO / "demo_data/libero_demo/meta/modality.json"
    schema = json.loads(state_path.read_text())["state"]
    files = ("front", "wrist", "state", "instruction", "sequence", "frame", "seed", "noise_groot")
    with np.load(path, allow_pickle=False) as archive:
        rows = {key: archive[key] for key in files}
    if rows["noise_groot"].shape != (8, *INTERNAL[1:]) or rows["state"].shape != (8, 8):
        raise ValueError("Unexpected frozen LIBERO request shape")
    if list(policy.modality_configs["video"].modality_keys) != list(CAMERAS):
        raise ValueError("Native checkpoint camera metadata differs")
    if list(policy.modality_configs["video"].delta_indices) != [0]:
        raise ValueError("Expected the LIBERO single-frame history")
    seq_index = {}
    payload = []
    for i in range(8):
        state = rows["state"][i]
        video = {name: np.ascontiguousarray(rows[key][i][None, None]) for name, key in CAMERAS.items()}
        states = {
            key: np.ascontiguousarray(state[schema[key]["start"]:schema[key]["end"]][None, None])
            for key in policy.modality_configs["state"].modality_keys
        }
        text = str(rows["instruction"][i])
        sequence = str(rows["sequence"][i])
        query = seq_index.get(sequence, 0)
        metadata = {
            "index": i,
            "sequence": sequence,
            "query": query,
            "frame": int(rows["frame"][i]),
            "stride": 1,
            "instruction": text,
            "embodiment": "libero_sim",
            "seed": int(rows["seed"][i]),
            "rgb_sha256": {key: digest(value) for key, value in video.items()},
            "state_sha256": digest(state),
            "state_fields_sha256": {key: digest(value) for key, value in states.items()},
            "instruction_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "noise_fp32_sha256": digest(rows["noise_groot"][i]),
        }
        noise_cpu = torch.from_numpy(rows["noise_groot"][i][None]).to(dtype=NATIVE_DTYPE)
        metadata["noise_bf16_sha256"] = digest(noise_cpu.view(torch.uint16).numpy())
        payload.append((metadata, {"video": video, "state": states, "language": {policy.language_key: [[text]]}},
                        noise_cpu, state))
        seq_index[sequence] = query + 1
    if list(seq_index.values()) != [4, 4] or [p[0]["query"] for p in payload] != list(range(4)) * 2:
        raise ValueError("Expected two ordered four-frame LIBERO sequences")
    return payload, file_digest(path)


class ExplicitNoise:
    def __init__(self):
        self.actual = torch.randn
        self.noise = None
        self.calls = 0
        self.device_noise = None

    def __call__(self, *args, **kwargs):
        shape = kwargs.get("size", ())
        if not isinstance(shape, (tuple, list, torch.Size)) or tuple(shape) != INTERNAL:
            return self.actual(*args, **kwargs)
        if kwargs["dtype"] != NATIVE_DTYPE or torch.device(kwargs["device"]).type != "cuda":
            raise ValueError("Native GR00T noise dtype or device differs")
        if self.noise is None:
            raise ValueError("No frozen request noise staged")
        self.calls += 1
        self.device_noise = self.noise if self.noise.is_cuda else self.noise.to("cuda")
        return self.device_noise

    def query(self, policy, observation, noise):
        self.noise = noise
        prior = self.calls
        model_action = policy.model.get_action
        applied = []

        def checked_result(*args, **kwargs):
            result = model_action(*args, **kwargs)
            shape = tuple(result["action_pred"].shape)
            if shape != INTERNAL:
                raise ValueError(f"Native GR00T produced an invalid normalized action: {shape}")
            applied.append(shape)
            return result

        with patch.object(torch, "randn", self), patch.object(policy.model, "get_action", checked_result):
            actions = policy.get_action(observation)[0]
        if self.calls != prior + 1 or applied != [INTERNAL]:
            raise ValueError("The native forward did not read exactly one frozen initial-action noise tensor")
        return action_array(policy, actions)


def action_array(policy, actions):
    keys = policy.modality_configs["action"].modality_keys
    action = np.concatenate([actions[key] for key in keys], axis=-1)
    if action.shape != (1, *OUTPUT) or not np.isfinite(action).all():
        raise ValueError(f"Invalid returned decoded action: {action.shape}")
    return action[0].copy()


def profile(path, fn, minimum_launches=1):
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
    ) as trace:
        fn()
        torch.cuda.synchronize()
    trace.export_chrome_trace(str(path))
    with gzip.open(path, "rt") as exported:
        events = json.load(exported)["traceEvents"]
    names = [e.get("name", "") for e in events]
    graph_launches = sum(name.startswith("cudaGraphLaunch") for name in names)
    if graph_launches < minimum_launches:
        raise RuntimeError(f"Expected CUDA Graph replays, observed {graph_launches}")
    return {
        "cuda_graph_launches": graph_launches,
        "trace": path.name,
        "inductor_symbols": sorted({name for name in names if name.startswith(("triton_poi", "triton_red", "Torch-Compiled"))}),
    }


@contextmanager
def timed_cuda_capture(durations):
    original = torch.cuda.graph

    @contextmanager
    def timed(*args, **kwargs):
        begin = time.perf_counter()
        with original(*args, **kwargs):
            yield
        durations.append(time.perf_counter() - begin)

    with patch.object(torch.cuda, "graph", timed):
        yield


def prepare_compile(policy, *, fullgraph):
    from torch._dynamo.backends.registry import lookup_backend

    backend = lookup_backend("inductor")
    partitions = []
    durations = []

    def verified_backend(graph_module, example_inputs):
        begin = time.perf_counter()
        compiled = backend(graph_module, example_inputs)
        durations.append(time.perf_counter() - begin)
        partitions.append(len(list(graph_module.graph.nodes)))
        return compiled

    mod = policy.model.action_head.model
    mod.forward = torch.compile(mod.forward, backend=verified_backend, fullgraph=fullgraph, dynamic=False)
    return partitions, durations


class NativeGraph:
    def __init__(self, policy, warm_noise):
        self.policy = policy
        self.replays = 0
        self.geometries = {}
        self.buckets = {}
        self.noise_dtype = warm_noise.dtype
        self.noise_injector = ExplicitNoise()

    def run_gpu(self, inputs, noise, options=None):
        from groot_bench import VLM_KEYS
        from groot_capture import FixedImageGrid
        from native_graph import Captured, signature
        from transformers.feature_extraction_utils import BatchFeature

        if options is not None or noise.dtype != self.noise_dtype or tuple(noise.shape) != INTERNAL:
            raise ValueError("Unexpected native graph input or noise")
        core = self.policy.model
        backbone, action = core.prepare_input(inputs)
        vision_inputs = {key: backbone[key] for key in VLM_KEYS}
        action_inputs = {key: value for key, value in action.items() if key not in VLM_KEYS}
        grid = vision_inputs["image_grid_thw"]
        key = tuple(tuple(row) for row in grid.detach().cpu().tolist())
        if key not in self.geometries:
            self.geometries[key] = FixedImageGrid(core.backbone.model.model, grid)
        geometry = self.geometries[key]
        staged_position = geometry.stage(vision_inputs)
        layout = (*staged_position, geometry.causal_mask(vision_inputs, staged_position[0]))

        def run(images, action_state, positions, eps):
            self.noise_injector.noise = eps
            with geometry.apply(positions), patch.object(torch, "randn", self.noise_injector):
                features = core.backbone(BatchFeature(data=images))
                return core.action_head.get_action(features, BatchFeature(data=action_state), None)["action_pred"]

        current = (vision_inputs, action_inputs, layout, noise)
        graph_key = (key, signature(current))
        if graph_key not in self.buckets:
            self.buckets[graph_key] = Captured(run, current)
        output = self.buckets[graph_key](current)
        self.replays += 1
        return BatchFeature(data={"action_pred": output})

    def query(self, observation, noise):
        def checked(inputs, options=None):
            output = self.run_gpu(inputs, noise.to("cuda"), options)
            if tuple(output["action_pred"].shape) != INTERNAL:
                raise ValueError(f"Invalid normalized Graph action shape {output['action_pred'].shape}")
            return output

        with patch.object(self.policy.model, "get_action", checked):
            actions = self.policy.get_action(observation)[0]
        return action_array(self.policy, actions)


def native_runner(arm, policy, payload, fullgraph):
    if arm == "A":
        injector = ExplicitNoise()
        return (
            lambda i: injector.query(policy, payload[i][1], payload[i][2]),
            lambda: {"initial_noise_draws": injector.calls},
            None,
        )
    compiled, compile_times = ([], []) if arm == "G" else prepare_compile(policy, fullgraph=fullgraph)
    graph = NativeGraph(policy, payload[0][2])

    def evidence():
        if arm == "B" and not compiled:
            raise RuntimeError("No torch.compile Inductor partition executed")
        return {
            "compile_backend": None if arm == "G" else "inductor",
            "compile_fullgraph": None if arm == "G" else fullgraph,
            "compile_scope": None if arm == "G" else "native GR00T DiT forward",
            "compiled_partition_nodes": list(compiled),
            "inductor_backend_s": sum(compile_times),
            "inductor_backend_by_partition_s": compile_times,
            "capture_scope": "Qwen visual/language backbone and four action denoise steps",
            "outside_capture": "native CPU preprocessing, Qwen image geometry, native action decode",
            "graph_buckets": len(graph.buckets),
            "runner_replays": graph.replays,
        }

    return lambda i: graph.query(payload[i][1], payload[i][2]), evidence, graph


def measure(out, payload, call, *, reps, start_sequence=None, positions=None):
    rows, action_values = [], {}
    for rep in range(reps):
        for i, (meta, *_) in enumerate(payload):
            if start_sequence is not None and meta["query"] == 0:
                start_sequence()
            torch.cuda.synchronize()
            start = time.perf_counter_ns()
            value = call(i, rep)
            torch.cuda.synchronize()
            elapsed = (time.perf_counter_ns() - start) / 1e6
            key = f"r{rep}_q{i}"
            action_values[key] = value
            row = {k: meta[k] for k in ("index", "sequence", "query", "frame", "seed")}
            row.update(rep=rep, ms=elapsed, action=key)
            if positions:
                row.update(positions())
            rows.append(row)
    save(out / "samples.json", rows)
    with (out / "samples.csv").open("w", newline="") as handle:
        swap = csv.DictWriter(handle, fieldnames=list(rows[0]))
        swap.writeheader()
        swap.writerows(rows)
    np.savez_compressed(out / "actions.npz", **action_values)
    return rows


def run_native(arm, out, payload, policy, config, reps, fullgraph):
    from native_graph import no_flashrt

    no_flashrt()
    original = ExplicitNoise()
    head_model = policy.model.action_head.model
    native_dit = head_model.forward
    call, evidence, graph = native_runner(arm, policy, payload, fullgraph)
    start = time.perf_counter()
    checks = []
    captures = []
    first_compiled_query = None
    if graph is not None:
        # Prime Inductor with the real native shapes before entering CUDA capture.
        begin = time.perf_counter()
        original.query(policy, payload[0][1], payload[0][2])
        torch.cuda.synchronize()
        first_compiled_query = time.perf_counter() - begin
    with timed_cuda_capture(captures):
        for i in range(len(payload)):
            result = call(i)
            if graph is not None:
                with patch.object(head_model, "forward", native_dit):
                    eager = original.query(policy, payload[i][1], payload[i][2])
                diff = np.abs(result - eager)
                checks.append({"index": i, "mae": float(diff.mean()), "max_abs": float(diff.max())})
    torch.cuda.synchronize()
    config["compile_graph_and_warmup_s"] = time.perf_counter() - start
    if graph is not None:
        buckets = len(graph.buckets)
        if not buckets or len(captures) != buckets:
            raise RuntimeError("GR00T Graph capture count differs from the phase timer")
        config["graph_vs_eager"] = checks
    ref_obs, noise = payload[0][1:3]
    alternate = {**ref_obs, "video": payload[-1][1]["video"]}
    predict = (
        (lambda obs: original.query(policy, obs, noise)) if graph is None
        else (lambda obs: graph.query(obs, noise))
    )
    before, changed, after = (predict(obs) for obs in (ref_obs, alternate, ref_obs))
    camera_delta = float(np.abs(before - changed).mean())
    if camera_delta <= float(np.abs(before - after).mean()):
        raise ValueError("Changing only the cameras did not reach the native action output")
    config["camera_change_only_action_mae"] = camera_delta
    setup_evidence = evidence()
    before_timed_replays = graph.replays if graph is not None else 0
    rows = measure(out, payload, lambda i, _: call(i), reps=reps, start_sequence=policy.reset)
    if graph is not None:
        config["timed_graph_replays"] = graph.replays - before_timed_replays
        if config["timed_graph_replays"] != len(rows):
            raise RuntimeError("Each timed request must replay one CUDA Graph")
    if graph is not None:
        if len(graph.buckets) != buckets:
            raise RuntimeError("Recaptured during the timed requests")
        if setup_evidence["compiled_partition_nodes"] != evidence()["compiled_partition_nodes"]:
            raise RuntimeError("Inductor compiled during the timed requests")
        config.update(profile(out / "graph-trace.json.gz", lambda: call(0)))
        if arm == "G":
            if config["inductor_symbols"] or config["cuda_graph_launches"] != 1:
                raise RuntimeError("Graph-only trace contains compiled symbols or an unexpected replay count")
            config["torch_compile_calls"] = 0
    config.update(evidence())
    config["setup_phase_timing"] = {
        "inductor_backend_s": config.get("inductor_backend_s"),
        "cuda_graph_capture_s": sum(captures) if graph is not None else None,
        "cuda_graph_capture_each_s": captures,
        "warmup_and_eager_validation_s": config["compile_graph_and_warmup_s"]
        - (config.get("inductor_backend_s") or 0) - sum(captures),
        "first_compile_and_native_query_wall_s": None if arm == "G" else first_compiled_query,
        "first_uncompiled_native_query_wall_s": first_compiled_query if arm == "G" else None,
    }
    no_flashrt()
    return rows


def original_a16(checkpoint):
    workspace = Path(os.environ["VLA_FULL_POLICY_WORKSPACE"])
    os.environ["VLA_FULL_POLICY_FRAGMENT_BIN"] = str(A16 / "fragments/bin")
    os.environ["VLA_FULL_POLICY_KERNEL_LIB_DIR"] = str(A16)
    os.environ["FLASHRT_POLICY_KERNEL_LIB"] = str(A16 / "libflashrt_slice_policy.so")
    layout = json.loads((FULL_POLICY / "layout.json").read_text())
    study = FULL_POLICY / "runtime" / layout["study"]
    sys.path[:0] = [str(study / name) for name in ("FlashRT", "campaign", "stream")]
    sys.path.append(str(FULL_POLICY))
    from launch import verify
    from support import init

    # Verify immutable A16 binaries and the historical source receipt. The
    # measurement below uses and attests to the new LIBERO-10 inputs separately.
    verified = argparse.Namespace(workspace=workspace, artifacts=A16)
    verify(verified, FULL_POLICY / "reference/groot", study)
    inventory = init("groot")
    categories = json.loads((checkpoint / "embodiment_id.json").read_text())
    category = categories["libero_sim"]
    return [
        {**layer, "category": category} if layer["category"] is not None else layer
        for layer in inventory
    ], category


def audit_physical_a16(one, engine, views, state, schedule, depth_plan, declared_banks, attached):
    counts, routes = Counter(), {}

    def hook(index, width):
        def record(module, values):
            source = values[0]
            stage = state.current
            bank = declared_banks[index]
            expected = depth_plan[bank["members"][0]][0] if stage < 0 else schedule[stage]
            if width != expected:
                raise ValueError(f"Physical A16 width {width} differs from expected width {expected} in stage {stage}")
            token_rows = source.numel() // source.size(-1)
            key = (stage, index, width, token_rows)
            counts[key] += 1
            if key not in routes:
                routes[key] = module.bank.describe(source, width)
        return record

    with ExitStack() as context:
        for index, group in enumerate(views):
            for width, view in group.items():
                context.callback(view.register_forward_pre_hook(hook(index, width)).remove)
        context.enter_context(attached(engine, "groot", "eager", True))
        state.clear()
        for i in range(4):
            one(i, -3)
        torch.cuda.synchronize()
    if not counts or {key[0] for key in counts} != {-1, 0, 1, 2, 3}:
        raise RuntimeError("The untimed A16 audit missed a live projection stage")
    return [
        {"step": step, "bank": index, "bits": width, "T": token_rows, "calls": count,
         "kernel": routes[(step, index, width, token_rows)]}
        for (step, index, width, token_rows), count in sorted(counts.items())
    ]


def a16_runner(policy, payload, config, output_root, checkpoint, reps):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    inventory, category = original_a16(checkpoint)
    from combined import make_controller
    from flash_rt.core.interop_graph import use_flashrt_graphs
    from flash_rt.models.cogact.slice_dit import install_policy_stages
    from groot_layout import GeometryState
    from install_policy import install
    from model_shell import install_shell
    from run import attached
    from runtime import Runtime
    from support import DEPTHS

    head = policy.model.action_head
    width_table = DEPTHS["groot"]
    if len(width_table) != head.num_inference_timesteps:
        raise ValueError("Width table differs from native denoising step count")
    state = make_controller("groot", width_table)
    injector = ExplicitNoise()
    start = time.perf_counter()
    installation, views = install(policy.model, "groot", "flashportedmix", state, inventory)
    shell = install_shell(policy.model, "groot", "all")
    stages = install_policy_stages(policy.model, "groot")
    torch.cuda.synchronize()
    config.update(
        original_a16_release=str(FULL_POLICY),
        original_a16_artifacts=str(A16),
        embodiment_category=category,
        denoise_widths=width_table,
        projection_prepare_s=time.perf_counter() - start,
        shell=shell,
        stages=stages,
        tf32=False,
    )

    for arm in ("D2", "D1"):
        out = output_root / arm
        out.mkdir(exist_ok=False)
        save(out / "installation.json", installation)
        state.arm(arm == "D1")
        engine = Runtime(policy.model, "groot", state)
        engine.geometry = GeometryState(policy.model)

        def one(i, rep):
            meta, observation, noise, robot_state = payload[i]
            images = tuple(observation["video"][key][0, 0] for key in CAMERAS)
            state.begin(rep, meta, images, robot_state)
            result = injector.query(policy, observation, noise)
            if len(state.events) != len(width_table) or [e["bits"] for e in state.events] != width_table:
                raise ValueError("The actual A16 denoiser path differs from the frozen precision schedule")
            state.publish()
            return result

        def positions():
            return {
                "schedule": list(width_table),
                "reuse_routes": [e["route"] for e in state.events],
                "actual_denoise_steps": len(state.events),
                "skipped_blocks": sum(e["physical_blocks_skipped"] for e in state.events),
                "source_queries": {str(i): entry[2] for i, entry in state.sources.items()},
                "chunk_gate": state.chunk_ok,
                "chunk_distance": state.observation_distance,
            }

        with use_flashrt_graphs(model="groot") as graph_stats, attached(engine, "groot", "graph", True):
            warmup = time.perf_counter()
            capture_durations = []
            with timed_cuda_capture(capture_durations):
                for i, (meta, *_) in enumerate(payload):
                    if meta["query"] == 0:
                        state.clear()
                    one(i, -1)
            captures = len(engine.pool.builds)
            if len(capture_durations) != captures:
                raise ValueError("A16 capture timers do not match the captured stage count")
            arm_config = {**config, "arm": arm, "reuse_enabled": arm == "D1",
                          "compile_graph_and_warmup_s": time.perf_counter() - warmup}
            arm_config["setup_phase_timing"] = {
                "inductor_backend_s": None,
                "cuda_graph_capture_s": sum(capture_durations),
                "cuda_graph_capture_each_s": capture_durations,
                "warmup_s": arm_config["compile_graph_and_warmup_s"] - sum(capture_durations),
            }
            rows = measure(out, payload, one, reps=reps, start_sequence=state.clear, positions=positions)
            if len(engine.pool.builds) != captures:
                raise RuntimeError("A16 recaptured during timed requests")
            arm_config.update(profile(out / "graph-trace.json.gz", lambda: one(0, -2)))
            arm_config["flashrt_graphs"] = dict(graph_stats)
            arm_config["graph_captures"] = engine.pool.builds
        routes = [r for row in rows for r in row["reuse_routes"]]
        hits = {key: routes.count(key) for key in ("step", "chunk")}
        condition = all(hits.values()) if arm == "D1" else not any(hits.values())
        arm_config.update(reuse_hits=hits, reuse_hits_match_arm=condition)
        projection_routes = audit_physical_a16(
            one, engine, views, state, width_table, installation["depth_plan"],
            installation["declared_banks"], attached,
        )
        save(out / "projection-audit.json", projection_routes)
        save(out / "config.json", arm_config)
        save_status(out, rows, arm, condition, "Observed reuse routes differ from the requested arm")
        engine.pool.entries.clear()
        del engine
        torch.cuda.empty_cache()


def save_status(out, rows, arm, condition=True, reason=None):
    measurements = np.asarray([r["ms"] for r in rows], dtype=np.float64)
    status = {
        "model": "groot",
        "arm": arm,
        "status": "PASS" if condition else "FAILED",
        "reason": None if condition else reason,
        "n": len(measurements),
        "p50_ms": float(np.percentile(measurements, 50)),
        "p95_ms": float(np.percentile(measurements, 95)),
    }
    save(out / "status.json", status)
    print(status, flush=True)


@torch.inference_mode()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path)
    cli.add_argument("arm", choices=("A", "B", "G", "D"))
    cli.add_argument("output_root", type=Path)
    cli.add_argument("--reps", type=int, default=3)
    cli.add_argument("--allow-graph-breaks", action="store_true")
    a = cli.parse_args()
    checkpoint = Path(os.environ.get("VLA_GROOT_CHECKPOINT") or a.run / "checkpoints/groot-libero_10")
    receipt = checkpoint / "manifest.json"
    if not receipt.is_file():
        raise FileNotFoundError("The pinned LIBERO-10 checkpoint has not completed verification")
    spec = json.loads(receipt.read_text())
    if spec["subfolder"] != "libero_10" or spec["revision"] != "2ea293aa20ba7cf5bbf3ba17a5fbcb1a01cbfe21":
        raise ValueError("Unexpected GR00T checkpoint attestation")
    if torch.cuda.get_device_name() != "NVIDIA GeForce RTX 5090":
        raise RuntimeError("This experiment requires a physical RTX 5090")
    torch.set_num_threads(4)
    start = time.perf_counter()
    source = native_source_identity()
    policy, load_details = load_policy(checkpoint)
    head = policy.model.action_head
    actual_internal = (1, head.config.action_horizon, head.action_dim)
    if actual_internal != INTERNAL:
        raise ValueError(f"Internal action tensor mismatch {actual_internal}")
    head.num_inference_timesteps = 4
    payload, input_receipt = requests(a.run, policy)
    config = {
        "model": "groot",
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "dtype": str(policy.model.dtype),
        "parameter_dtypes": sorted({str(p.dtype) for p in policy.model.parameters()}),
        "checkpoint": str(checkpoint),
        "checkpoint_files": spec,
        "checkpoint_loading_info": load_details,
        "checkpoint_manifest_sha256": file_digest(receipt),
        "libero_request_archive_sha256": input_receipt,
        "native_source_sha256": file_digest(MODEL_REPO / "gr00t/policy/gr00t_policy.py"),
        "native_source": source,
        "experiment_source_sha256": file_digest(Path(__file__)),
        "denoise_steps": head.num_inference_timesteps,
        "embodiment": policy.embodiment_tag.value,
        "internal_action_shape": list(actual_internal[1:]),
        "decoded_action_shape": list(OUTPUT),
        "decoded_action_fields": list(policy.modality_configs["action"].modality_keys),
        "model_load_s": time.perf_counter() - start,
        "observation_hashes": [meta for meta, *_ in payload],
        "measurement_boundary": "decoded CPU LIBERO observations to decoded CPU actions",
    }
    print({k: config[k] for k in ("model", "dtype", "model_load_s", "internal_action_shape", "decoded_action_shape")}, flush=True)
    if a.arm == "D":
        a16_runner(policy, payload, config, a.output_root, checkpoint, a.reps)
    else:
        out = a.output_root / a.arm
        out.mkdir(exist_ok=False)
        save(out / "config.json", config)
        rows = run_native(a.arm, out, payload, policy, config, a.reps, not a.allow_graph_breaks)
        save(out / "config.json", config)
        save_status(out, rows, a.arm)


if __name__ == "__main__":
    if NATIVE_GRAPH:
        sys.path.append(NATIVE_GRAPH)
    if len(sys.argv) >= 3 and sys.argv[2] == "G":
        with patch.object(torch, "compile", side_effect=RuntimeError("torch.compile called in G")):
            main()
    else:
        main()
