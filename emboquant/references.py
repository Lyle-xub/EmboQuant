"""Adapters for externally supplied native and 16-bit FlashRT policies."""

from collections import Counter
from collections.abc import Mapping
from contextlib import ExitStack
import importlib
import importlib.util
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np

from .models.libero_io import QueryResult


_FIELDS = ("x", "y", "z", "roll", "pitch", "yaw", "gripper")


def _insert_path(resources, path):
    if path is not None and (directory := str(path)) not in sys.path:
        sys.path.insert(0, directory)
        resources.callback(sys.path.remove, directory)


def _module(path):
    name = f"_emboquant_reference_{path.stem}"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import the reference at {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(name, None)
    return module


def _env(resources, key, value):
    previous = os.environ.get(key)
    if previous is None:
        resources.callback(os.environ.pop, key, None)
    else:
        resources.callback(os.environ.__setitem__, key, previous)
    os.environ[key] = str(value)


def _observation(query, model, language_key=None):
    if model == "groot" and language_key is not None:
        return {
            "video": {"image": query.front[None, None], "wrist_image": query.wrist[None, None]},
            "state": {key: query.state[i:i + 1 if i < 6 else 8][None, None] for i, key in enumerate(_FIELDS)},
            "language": {language_key: [[query.instruction]]},
        }
    return {"image": query.front224 if model == "pi05" else query.front,
            "wrist_image": query.wrist224 if model == "pi05" else query.wrist,
            "state": query.state, "instruction": query.instruction}


class ReferencePolicy:
    def __init__(self, resources, invoke):
        self._resources = resources
        self._invoke = invoke

    def run_query(self, query):
        import torch

        start = time.perf_counter_ns()
        with torch.inference_mode():
            action = self._invoke(query)
        if isinstance(action, QueryResult):
            return action
        if isinstance(action, Mapping):
            action = action["actions"]
        if isinstance(action, torch.Tensor):
            action = action.detach().float().cpu().numpy()
        actions = np.asarray(action)
        if actions.ndim == 3 and actions.shape[0] == 1 and query.decode_actions:
            actions = actions[0]
        if not np.isfinite(actions).all() or query.decode_actions and (actions.ndim != 2 or actions.shape[-1] != 7):
            raise RuntimeError(f"the reference returned an invalid action chunk {actions.shape}")
        return QueryResult(actions.copy(), (time.perf_counter_ns() - start) / 1e6, 0., 0., False, actions[0].copy())

    def close(self):
        self._invoke = None
        self._resources.close()


def _external_session(preset, profile, checkpoint, embodiment, work_dir, resources):
    path = profile.path("session_loader")
    _insert_path(resources, path.parent)
    loader = _module(path)
    policy = loader.load_session({
        "config": preset.config, "hardware": preset.hardware, "arm": preset.name,
        "mode": preset.name, "checkpoint": str(checkpoint),
        "assets": str(profile.file) if profile.file is not None else None,
        "work_dir": str(work_dir) if work_dir is not None else None,
        "num_views": preset.num_views, "embodiment_tag": embodiment,
    })
    if callable(close := getattr(policy, "close", None)):
        resources.callback(close)
    if callable(query := getattr(policy, "run_query", None)):
        def direct(record):
            result = query(record)
            return result.actions if isinstance(result, QueryResult) else result

        return direct

    def infer(record):
        if record.prepared is not None and record.normalized_state is not None:
            policy.set_prompt(record.instruction or None, aux=record.prepared)
            return policy.infer(record.normalized_state, aux=record.prepared, initial_noise=record.noise)
        policy.set_prompt(record.instruction)
        observation = _observation(record, preset.model, getattr(policy, "language_key", None))
        predict = getattr(policy, "predict", None) or policy.infer
        return predict(observation, initial_noise=record.noise)

    return infer


def _native(preset, profile, checkpoint, resources):
    if preset.model == "smolvla":
        companion = profile.path("processor", required=False) or profile.path("tokenizer")
        runner = load_smolvla_native(checkpoint, companion, tokenizer=profile.path("tokenizer", required=False),
                                     compiled=preset.name == "B")
        resources.callback(runner.close)
        return runner.run_query
    script = profile.path("script")
    _insert_path(resources, script.parent)
    root = profile.path("xubo_root")
    load = importlib.import_module("native_models").load_model
    policy = load(preset.model, checkpoint, [], "native" if preset.name == "A" else "bf16", xubo_root=root)
    if preset.name == "A":
        return policy.query
    harness = _module(script)
    compiler = harness.Compiler()
    if preset.model == "pi05":
        from native_openpi import pi05_graph

        runtime = pi05_graph(policy, compiler)
        steps = 1
    else:
        runtime = harness.staged_graph(preset.model, policy, profile.path("graph_source"), compiler)
        steps = policy.protocol["steps"]
    run, receipts, _ = resources.enter_context(runtime)

    def replay(query):
        actions, replays = run(query)
        if not compiler.graphs or not receipts()["capture_count"] or replays != steps:
            raise RuntimeError("native reference B did not replay its captured denoiser")
        return actions

    return replay


def load_smolvla_native(checkpoint, companion, *, tokenizer=None, compiled=False):
    """Use stock LeRobot with local checkpoint weights and saved LIBERO processors."""
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from safetensors.torch import load_file

    checkpoint = Path(checkpoint)
    if checkpoint.is_file():
        checkpoint = checkpoint.parent
    config = PreTrainedConfig.from_pretrained(checkpoint)
    config.compile_model = False
    config.gradient_checkpointing = False
    config.device = "cuda"
    config.load_vlm_weights = False
    config.vlm_model_name = str(companion)
    if config.use_amp:
        raise ValueError("The Native SmolVLA reference requires the LIBERO checkpoint with AMP disabled")

    with torch.inference_mode():
        policy = SmolVLAPolicy.from_pretrained(checkpoint, config=config).to(config.device).eval()
        policy.load_state_dict(load_file(checkpoint / "model.safetensors", device="cpu"), strict=True)
        policy.requires_grad_(False)
        pre, post = make_pre_post_processors(
            config,
            checkpoint,
            preprocessor_overrides={
                "device_processor": {"device": config.device},
                "tokenizer_processor": {"tokenizer_name": str(tokenizer or companion)},
            },
        )
        return _NativeSmolVLA(policy, pre, post, compiled)


class _NativeSmolVLA:
    def __init__(self, policy, pre, post, compiled):
        import torch

        self.policy = policy
        self.model = policy.model
        self.device = next(policy.parameters()).device
        self.pre = pre
        self.post = post
        self._events = tuple(torch.cuda.Event(enable_timing=True) for _ in range(5))
        self._first_step = True
        self._compiled = compiled
        self.metadata = {
            "parameter_dtype_counts": dict(Counter(str(weight.dtype) for weight in policy.parameters())),
            "use_amp": False,
            "compiled": compiled,
            "compile_scope": "denoise_step" if compiled else None,
            "compile_mode": "reduce-overhead" if compiled else None,
            "strict_checkpoint_load": True,
        }
        denoise = self.model.denoise_step
        if compiled:
            denoise = torch.compile(denoise, mode="reduce-overhead", dynamic=False)

        def timed_denoise(*args, **kwargs):
            if self._first_step:
                self._events[2].record()
                self._first_step = False
            return denoise(*args, **kwargs)

        self.model.denoise_step = timed_denoise

    def run_query(self, query):
        import torch

        begin, staged, prefix_done, action_done, complete = self._events
        with torch.inference_mode(), torch.cuda.device(self.device):
            start = time.perf_counter_ns()
            begin.record()
            batch = self.pre({
                "observation.images.image": torch.from_numpy(query.front).permute(2, 0, 1).float() / 255,
                "observation.images.image2": torch.from_numpy(query.wrist).permute(2, 0, 1).float() / 255,
                "observation.state": torch.as_tensor(query.state, dtype=torch.float32),
                "task": query.instruction,
            })
            noise = torch.as_tensor(query.noise, dtype=torch.float32, device=self.device)
            staged.record()
            self._first_step = True
            chunk = self.policy.predict_action_chunk(batch, noise=noise)
            action_done.record()
            if query.decode_actions:
                chunk = self.post(chunk)
            actions = chunk[0].detach().float().cpu().numpy().copy()
            complete.record()
            complete.synchronize()
            elapsed = (time.perf_counter_ns() - start) / 1e6
        expected = (self.policy.config.chunk_size, self.policy.config.action_feature.shape[0])
        if actions.shape != expected or not np.isfinite(actions).all() or self._first_step:
            raise RuntimeError(f"Native SmolVLA returned an invalid action chunk {actions.shape}")
        return QueryResult(actions, elapsed, staged.elapsed_time(prefix_done), prefix_done.elapsed_time(action_done),
                           False, actions[0].copy(), begin.elapsed_time(staged), action_done.elapsed_time(complete))

    def close(self):
        if self.model is not None:
            del self.model.denoise_step
        self.model = self.policy = self.pre = self.post = None


def _flashrt(preset, profile, checkpoint, embodiment, resources):
    import torch

    upstream = profile.path("upstream", required=False) or profile.path("flashrt")
    _insert_path(resources, upstream)
    script = profile.path("script")
    _insert_path(resources, script.parent)
    if tokenizer := profile.path("tokenizer", required=False):
        _env(resources, "FLASH_RT_PALIGEMMA_TOKENIZER", tokenizer)
    if "CUTE_DSL_ARCH" not in os.environ:
        _env(resources, "CUTE_DSL_ARCH", "sm_101a")
    loader = _module(script)
    flashrt = importlib.import_module("flash_rt")
    if not Path(flashrt.__file__).resolve().is_relative_to(upstream):
        raise ImportError("the active flash_rt module is outside the configured upstream checkout")
    if preset.model == "pi05":
        _, prepare, invoke, _ = loader.create_pi05(checkpoint, full_16bit=True)
        prompt = None

        def predict(query):
            nonlocal prompt
            if prompt != query.instruction:
                prepare([query])
                prompt = query.instruction
            return invoke(query)

        return predict

    if embodiment not in (None, "libero_sim"):
        raise ValueError("the FlashRT 16-bit GR00T reference uses the libero_sim embodiment")
    root = profile.path("xubo_root")
    prompt = None
    invoke = None
    prepared_frontend = None

    def predict(query):
        nonlocal prompt, invoke, prepared_frontend
        if query.prepared is not None and query.normalized_state is not None:
            if prepared_frontend is None or prompt != query.instruction:
                model = flashrt.load_model(
                    str(checkpoint), config="groot_n17", hardware="thor", framework="torch",
                    num_views=2, embodiment_tag="libero_sim", **loader.FULL_16BIT,
                )
                prepared_frontend = model.pipeline
                if prepared_frontend._KBB_USE_FP8 or prepared_frontend._DIT_USE_FP8 or prepared_frontend._DIT_QUANT == "fp4":
                    raise RuntimeError("the FlashRT GR00T 16-bit frontend selected a quantized path")
                static = {key: torch.as_tensor(query.prepared[key], device=prepared_frontend.device) for key in
                          ("input_ids", "grid_thw", "visual_pos_masks", "rope_cos", "rope_sin", "pixel_values")}
                prepared_frontend.set_prompt(aux=static, prompt=query.instruction)
                prompt, invoke = query.instruction, None
            pixels = torch.as_tensor(query.prepared["pixel_values"], device=prepared_frontend.device)
            prepared_frontend._backbone_features = prepared_frontend.run_backbone_graph({"pixel_values": pixels})
            state = torch.as_tensor(query.normalized_state, device=prepared_frontend.device).reshape(1, 1, 132).bfloat16()
            noise = torch.as_tensor(query.noise, device=prepared_frontend.device).bfloat16()
            result = prepared_frontend.infer(state, initial_noise=noise, num_inference_timesteps=4, action_horizon=40)
            if not query.decode_actions:
                return result
            raw_state = _observation(query, "groot", "language")["state"]
            values = prepared_frontend.denormalize_action(result, state_dict=raw_state)
            return np.concatenate([values[name] for name in _FIELDS], axis=-1)[0]
        if invoke is None or prompt != query.instruction:
            invoke, prepared_frontend = None, None
            aux = loader.capture_groot_aux(root, upstream, checkpoint, [[query]])[query.instruction]
            _, invoke, _, _ = loader.create_groot(root, checkpoint, aux, [query], full_16bit=True)
            prompt = query.instruction
        return invoke(query)

    return predict


def load_reference_policy(preset, profile, checkpoint, embodiment, work_dir):
    import torch
    from .launch import ROOT, scoped_environment

    checkpoint = checkpoint or profile.path("checkpoint")
    with ExitStack() as resources, torch.inference_mode():
        parent = work_dir or ROOT / "build" / "tmp"
        parent.mkdir(parents=True, exist_ok=True)
        scratch = Path(resources.enter_context(TemporaryDirectory(prefix="reference-", dir=parent)))
        for key, value in {**profile.environment(), **scoped_environment(scratch)}.items():
            _env(resources, key, value)
        if "session_loader" in profile.values:
            invoke = _external_session(preset, profile, checkpoint, embodiment, scratch, resources)
        elif preset.backend == "native":
            invoke = _native(preset, profile, checkpoint, resources)
        else:
            invoke = _flashrt(preset, profile, checkpoint, embodiment, resources)
        return ReferencePolicy(resources.pop_all(), invoke)


def benchmark_reference(preset, profile, manifest, *, checkpoint=None, tokenizer=None, processor=None,
                        model_config=None, actions_path=None):
    """Benchmark a reference against the same ordered LIBERO query fixture."""
    from .measurement import distribution
    from .models.libero_io import load_libero_queries, load_reference, paired_accuracy
    from .sdk import load_model

    records = load_libero_queries(manifest, preset.model)
    try:
        native, _ = load_reference(manifest, preset.model, records)
    except FileNotFoundError:
        native = None
    actions, samples = [], []
    with load_model(checkpoint, config=preset.config, hardware=preset.hardware, mode=preset.name,
                    tokenizer=tokenizer, processor=processor, model_config=model_config,
                    assets=profile.file) as reference:
        # Warm graph capture and lazy extension initialization before timing.
        for record in records[:8]:
            reference.run_query(record)
        for record in records:
            result = reference.run_query(record)
            actions.append(result.actions)
            samples.append(dict(query=record.id, repetition=record.repetition, sequence=record.sequence,
                                frame=record.frame, latency_ms=result.elapsed_ms))
    paired = np.stack(actions)
    if actions_path is not None:
        actions_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(actions_path, paired, allow_pickle=False)
    summary = dict(queries=len(samples), wall_ms=distribution([row["latency_ms"] for row in samples]),
                   action_shape=list(actions[0].shape),
                   accuracy=paired_accuracy(paired, native) if native is not None else None)
    return summary, samples
