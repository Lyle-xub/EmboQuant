"""Load a Thor policy and run decoded queries in the calling process or a worker."""

import importlib.util
import os
import sys
from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from .assets import Assets, resolve_assets_path
from .model_config import MODEL_PATHS, _merge, load_model_config
from .presets import resolve


_VIEWS = {"pi05": 2, "groot": 2, "cogact": 1, "smolvla": 2}
_STATE_FIELDS = ("x", "y", "z", "roll", "pitch", "yaw", "gripper")
_CALIBRATION_SIZE = 8


def _array(value, dtype=None):
    import numpy as np

    torch = sys.modules.get("torch")
    if torch is not None and isinstance(value, torch.Tensor):
        value = value.detach().cpu()
        if value.dtype == torch.bfloat16:
            value = value.float()
        value = value.numpy()
    return np.asarray(value, dtype=dtype)


def _state(value, *sizes):
    import numpy as np

    if isinstance(value, Mapping):
        value = np.concatenate([_array(value[key]).reshape(-1) for key in _STATE_FIELDS])
    state = _array(value, np.float32).reshape(-1)
    if state.size not in sizes or not np.isfinite(state).all():
        raise ValueError(f"expected a finite robot state with one of these sizes {sizes}")
    return state


def _rgb(value, size):
    import numpy as np
    from PIL import Image

    image = _array(value)
    while image.ndim > 3 and image.shape[0] == 1:
        image = image[0]
    if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8 or not image.size:
        raise ValueError("expected a nonempty uint8 RGB image in HWC order")
    if image.shape[:2] == (size, size):
        return np.ascontiguousarray(image)
    return np.array(Image.fromarray(image).resize((size, size), Image.Resampling.BILINEAR))


def _first(mapping, *keys):
    return next((mapping[key] for key in keys if key in mapping and mapping[key] is not None), None)


def _prompt(value):
    if isinstance(value, Mapping):
        value = next(iter(value.values()), None)
    while isinstance(value, (list, tuple)):
        value = value[0] if value else None
    if value is not None and (not isinstance(value, str) or not value.strip()):
        raise ValueError("instruction must be a nonempty string")
    return value


def _images(observation):
    images = _first(observation, "video", "images")
    if isinstance(images, Mapping):
        return _first(images, "front", "image", "front_rgb", "camera1"), _first(
            images, "wrist", "wrist_image", "camera2")
    if isinstance(images, (list, tuple)) and len(images) in (1, 2):
        return images[0], images[1] if len(images) == 2 else None
    return _first(
        observation, "front", "image", "front_rgb", "front224", "observation/image",
        "camera1", "observation.images.camera1"
    ), _first(
        observation, "wrist", "wrist_image", "wrist224", "observation/wrist_image",
        "camera2", "observation.images.camera2"
    )


def _noise(value, model, rng):
    import numpy as np
    from .models.libero_io import NOISE_SHAPES

    shape = NOISE_SHAPES[model]
    if value is None:
        return rng.standard_normal((1, *shape), dtype=np.float32)
    noise = _array(value, np.float32)
    if noise.shape not in (shape, (1, *shape)) or not np.isfinite(noise).all():
        raise ValueError(f"expected finite initial noise with shape {shape} or {(1, *shape)}")
    return np.ascontiguousarray(noise.reshape(1, *shape))


def _selected_profile(profile, preset):
    name = {"native": "native_reference", "flashrt": "flashrt_reference"}.get(preset.backend)
    return profile.section(name) if name in profile.values else profile


def _model_options(config, preset):
    keys = MODEL_PATHS | {"python_paths", "embodiment_tag", "unnorm_key"}
    models = config.get("models", {})
    return {**{key: config[key] for key in keys if key in config},
            **models.get(preset.config, {}), **models.get(preset.model, {})}


def _path(value):
    return Path(value).expanduser().resolve(strict=True)


def _resolve_checkpoint(checkpoint, options, profile):
    supplied = checkpoint if checkpoint is not None else options.get("checkpoint")
    resolved = _path(supplied) if supplied is not None else profile.path("checkpoint", required=False)
    if resolved is None:
        raise ValueError("Pass checkpoint=... to load_model")
    return resolved


def _discover_companion(checkpoint, model, key):
    directory = checkpoint if checkpoint.is_dir() else checkpoint.parent
    if model == "pi05" and key == "tokenizer":
        candidates = (directory / "paligemma_tokenizer.model", directory / "tokenizer.model",
                      directory.parent / "paligemma_tokenizer.model")
        return next((candidate for candidate in candidates if candidate.is_file()), None)
    if model == "cogact" and key == "tokenizer":
        tokenizer = directory / "tokenizer"
        if tokenizer.is_dir():
            return tokenizer
        if any((directory / filename).is_file() for filename in ("tokenizer.model", "tokenizer_config.json")):
            return directory
    if model == "groot" and key == "processor" and (
        (directory / "processor_config.json").is_file() or (directory / "experiment_cfg").is_dir()
        or (directory / "config.json").is_file()
    ):
        return directory
    if model == "smolvla":
        marker = "tokenizer_config.json" if key == "tokenizer" else "processor_config.json"
        candidates = (directory / "smolvlm", directory.parent / "smolvlm", directory)
        return next((candidate for candidate in candidates if (candidate / marker).is_file()), None)
    return None


def _model_files(preset, profile, options, checkpoint, tokenizer, processor):
    paths = {key: value for key, value in options.items() if value is not None}
    paths["checkpoint"] = str(checkpoint)
    for key, explicit in (("tokenizer", tokenizer), ("processor", processor)):
        supplied = explicit if explicit is not None else options.get(key)
        path = _path(supplied) if supplied is not None else (
            _discover_companion(checkpoint, preset.model, key) or profile.path(key, required=False)
        )
        if path is not None:
            paths[key] = str(path)
    if preset.model == "smolvla" and "tokenizer" not in paths and "processor" in paths:
        candidate = Path(paths["processor"])
        if (candidate / "tokenizer_config.json").is_file():
            paths["tokenizer"] = str(candidate)
    return paths


def _adapter_config(preset, profile, checkpoint, model_config, embodiment, *, tokenizer=None, processor=None,
                    calibration=None):
    config = load_model_config(preset.model_config, preset.model)
    if model_config is not None:
        default_router = config.get("router")
        config = _merge(config, load_model_config(model_config, preset.model))
        if default_router is not None:
            config["_router_calibration_base"] = default_router
    options = _model_options(config, preset)
    checkpoint = _resolve_checkpoint(checkpoint, options, profile)
    paths = _model_files(preset, profile, options, checkpoint, tokenizer, processor)
    # A GR00T checkpoint can contain its processor configuration while
    # keeping the Cosmos tokenizer and image processor in another directory.
    if (preset.model == "groot" and processor is None and options.get("processor") is None
            and paths.get("processor") == str(checkpoint) and "groot_backbone" not in paths
            and not (checkpoint / "tokenizer_config.json").is_file()
            and (backbone := profile.path("processor", required=False)) is not None and backbone != checkpoint):
        paths["groot_backbone"] = str(backbone)
    keys = ("groot_source", "python") if calibration is not None else ("request_manifest", "groot_source", "python")
    for key in keys:
        if paths.get(key) is None and (path := profile.path(key, required=False)) is not None:
            paths[key] = str(path)
    if "python_paths" not in paths:
        paths["python_paths"] = [str(path) for path in profile.paths("python_paths")]
    if embodiment is not None:
        paths["embodiment_tag"] = embodiment
    config["models"] = {preset.model: paths}
    return config


def _calibration_batch(queries):
    """Fill an eight-query batch while preserving each source query's token layout."""
    import numpy as np

    rng = np.random.default_rng(0)
    batch = list(queries[:_CALIBRATION_SIZE])
    for index in range(len(batch), _CALIBRATION_SIZE):
        query = queries[index % len(queries)]
        shift = rng.integers(-12, 13, size=3, dtype=np.int16)
        views = {}
        for key in ("front", "wrist", "front224", "wrist224"):
            if (image := getattr(query, key)) is not None:
                views[key] = np.clip(image.astype(np.int16) + shift, 0, 255).astype(np.uint8)
        prepared = query.prepared
        if prepared is not None:
            pixels = _array(prepared["pixel_values"], np.float32)
            prepared = {**prepared, "pixel_values": pixels + np.float32(rng.uniform(-.05, .05))}
        batch.append(replace(query, id=f"{query.id}-calibration-{index}", seed=index,
                             noise=rng.standard_normal(query.noise.shape, dtype=np.float32),
                             prepared=prepared, **views))
    if len({query.id for query in batch}) != _CALIBRATION_SIZE:
        batch = [replace(query, id=f"calibration-{index}") for index, query in enumerate(batch)]
    return tuple(batch)


class InProcessSession:
    """Own a loaded policy, its CUDA graphs and its current episode."""

    def __init__(self, preset, profile, checkpoint, model_config, router, embodiment, work_dir,
                 *, tokenizer=None, processor=None, calibration=None):
        import numpy as np

        self._preset = preset
        self._prompt = None
        self._aux = None
        self._episode = 0
        self._frame = 0
        self._rng = np.random.default_rng()
        self._resources = ExitStack()
        self._adapter = None
        self._router = router
        self._calibrated = False
        self._captured = False
        try:
            self._resources.enter_context(profile.gpu_guard())
            self._activate_profile(profile)
            if preset.backend != "emboquant":
                if router is not None:
                    raise ValueError("router applies to EmboQuant modes")
                from .references import load_reference_policy

                options = _model_options(model_config or {}, preset)
                values = _model_files(preset, profile, options, checkpoint, tokenizer, processor)
                profile = Assets(profile.file, {**profile.values, **values}, model=profile.model,
                                 inherited_env=profile.inherited_env)
                self._adapter = load_reference_policy(preset, profile, checkpoint, embodiment, work_dir)
                return
            from .models import create_adapter, load_libero_queries

            effective = _adapter_config(preset, profile, checkpoint, model_config, embodiment,
                                        tokenizer=tokenizer, processor=processor, calibration=calibration)
            if calibration is None:
                calibration = effective["models"][preset.model].get("request_manifest")
            queries = None
            if isinstance(calibration, (str, Path)):
                queries = load_libero_queries(calibration, preset.model)[:_CALIBRATION_SIZE]
            elif calibration is not None:
                queries = tuple(self._query(obs, None, None, None, None) for obs in calibration)
            self._adapter = create_adapter(preset.model, effective)
            if queries:
                self._ensure_ready(queries[0], queries=queries)
        except BaseException:
            self.close()
            raise

    def _activate_profile(self, profile):
        for path in reversed(profile.paths("python_paths")):
            location = str(path)
            if location not in sys.path:
                sys.path.insert(0, location)
                self._resources.callback(sys.path.remove, location)

    def _policy(self):
        if self._adapter is None:
            raise RuntimeError("the EmboQuant model session is closed")
        return self._adapter

    def _ensure_ready(self, first_query, *, queries=None):
        policy = self._policy()
        if not self._calibrated:
            calibration = _calibration_batch(queries if queries is not None else (first_query,))
            policy.calibrate(calibration, reserve_layout=True)
            self._calibrated = True
        layout = policy.query_layout(first_query)
        if layout != policy.current_query_layout:
            policy.release_graphs()
            self._captured = False
            policy.reserve_query_layout(layout)
        if not self._captured:
            try:
                if self._router is not None:
                    policy.set_router(self._router)
                policy.capture(first_query)
            except BaseException:
                policy.release_graphs()
                raise
            self._captured = True

    def set_prompt(self, prompt=None, *, aux=None):
        self._policy()
        if aux is not None and not isinstance(aux, Mapping):
            raise TypeError("aux must be a mapping")
        metadata = (aux or {}).get("metadata") or {}
        prompt = _prompt(prompt or (aux or {}).get("instruction") or metadata.get("instruction"))
        if prompt != self._prompt:
            self.reset_episode()
        self._prompt, self._aux = prompt, aux

    def _query(self, observation, instruction, aux, state, initial_noise):
        import numpy as np
        from .models.libero_io import QueryRecord

        model = self._preset.model
        aux = {**(self._aux or {}), **(aux or {})}
        if isinstance(observation, QueryRecord):
            updates = {}
            if instruction is not None:
                updates["instruction"] = _prompt(instruction)
            if initial_noise is not None:
                updates["noise"] = _noise(initial_noise, model, self._rng)
            if state is not None:
                updates["state"] = _state(state, 8) if model in ("groot", "smolvla") else _array(state)
                updates["decode_actions"] = True
            return replace(observation, **updates) if updates else observation

        normalized = None
        prepared = aux if model == "groot" and "pixel_values" in aux else None
        if model == "groot" and not isinstance(observation, Mapping):
            normalized = _state(observation, 8, 132)
            observation = aux.get("observation") or aux
            if isinstance(observation, QueryRecord):
                observation = dict(front=observation.front, wrist=observation.wrist, state=observation.state,
                                   instruction=observation.instruction, noise=observation.noise)
        if not isinstance(observation, Mapping):
            if model != "cogact":
                raise TypeError("expected a camera observation or a prepared GR00T state")
            observation = {"image": observation}
        prompt = _prompt(instruction or _first(observation, "instruction", "language", "prompt", "task")
                         or self._prompt)
        if prompt is None:
            if prepared is None:
                raise ValueError("supply a task instruction or call set_prompt")
            prompt = ""

        front, wrist = _images(observation)
        if front is None and (nested := aux.get("observation")) is not None:
            if isinstance(nested, QueryRecord):
                front, wrist = nested.front, nested.wrist
            elif isinstance(nested, Mapping):
                front, wrist = _images(nested)
        if prepared is None and (front is None or wrist is None and _VIEWS[model] == 2):
            raise ValueError(f"{self._preset.config} requires {_VIEWS[model]} RGB camera view(s)")
        front224 = _rgb(front, 224) if front is not None else None
        wrist224 = _rgb(wrist, 224) if wrist is not None else None
        front = _rgb(front, 256) if front is not None else None
        wrist = _rgb(wrist, 256) if wrist is not None else None

        raw_state = state if state is not None else _first(
            observation, "unnormalized_state", "state", "observation/state", "observation.state")
        if raw_state is None:
            raw_state = aux.get("unnormalized_state")
        nested = aux.get("observation")
        if raw_state is None and isinstance(nested, QueryRecord):
            raw_state = nested.state
        if normalized is None and model == "groot":
            normalized_input = _first(observation, "state_normalized", "normalized_state")
            if normalized_input is None:
                normalized_input = _first(aux, "state_normalized", "normalized_state")
            if normalized_input is not None:
                normalized = _state(normalized_input, 8, 132)
        decode = model != "groot" or raw_state is not None
        if model == "groot" and raw_state is None and normalized is None:
            raise ValueError("GR00T requires raw or normalized robot state")
        if model == "smolvla" and raw_state is None:
            raise ValueError("SmolVLA requires an eight-component robot state")
        raw_state = (_state(raw_state, 8) if model in ("groot", "smolvla") and raw_state is not None else
                     np.zeros(8, np.float32) if raw_state is None else _array(raw_state))

        if initial_noise is None:
            initial_noise = _first(observation, "initial_noise", "noise")
        return QueryRecord(
            id=f"episode-{self._episode}-frame-{self._frame}",
            sequence=self._episode,
            frame=self._frame,
            sequence_start=self._frame == 0,
            seed=0,
            instruction=prompt,
            front=front,
            wrist=wrist,
            front224=front224,
            wrist224=wrist224,
            state=raw_state,
            noise=_noise(initial_noise, model, self._rng),
            source=({"router_context": observation["router_context"]} if "router_context" in observation else {}),
            normalized_state=normalized,
            prepared=prepared,
            decode_actions=decode,
        )

    def _run_query(self, query, *, aux=None):
        policy = self._policy()
        if self._preset.backend == "emboquant":
            context = None
            for value in ((self._aux or {}).get("router_context"), (aux or {}).get("router_context")):
                if value is not None:
                    if not isinstance(value, Mapping):
                        raise TypeError("router_context must be a mapping")
                    context = {**(context or {}), **value}
            self._ensure_ready(query)
            return policy.run_query(query, self._preset.adapter_mode, router_context=context)
        return policy.run_query(query)

    def run_query(self, query):
        """Return a decoded query result and the runtime's stage timings."""
        return self._run_query(self._query(query, None, None, None, None))

    def infer(self, observation_or_state, instruction=None, *, aux=None, state=None, initial_noise=None):
        self._policy()
        query = self._query(observation_or_state, instruction, aux, state, initial_noise)
        actions = self._run_query(query, aux=aux).actions
        self._frame += 1
        return actions

    def predict(self, observation, *, initial_noise=None):
        self._policy()
        query = self._query(observation, None, None, None, initial_noise)
        if not query.decode_actions:
            raise ValueError("predict requires the unnormalized GR00T state for action decoding")
        actions = self._run_query(query).actions
        self._frame += 1
        return actions

    def set_router(self, router):
        if self._preset.backend != "emboquant":
            raise ValueError("router replacement applies to EmboQuant modes")
        policy = self._policy()
        if self._calibrated:
            policy.set_router(router)
        self._router = router

    def set_router_context(self, context):
        """Set persistent metadata for custom routers, or clear it with None."""
        if self._preset.backend != "emboquant":
            raise ValueError("router context applies to EmboQuant modes")
        self._policy().set_router_context(context)

    def set_unnorm_key(self, key):
        """Select CogACT action normalization for subsequent queries."""
        policy = self._policy()
        if self._preset.model != "cogact" or self._preset.backend != "emboquant":
            raise ValueError("set_unnorm_key applies to EmboQuant CogACT modes")
        previous = policy.unnorm_key
        policy.set_unnorm_key(key)
        if policy.unnorm_key != previous:
            self.reset_episode()

    def audit_slice_banks(self):
        if self._preset.backend != "emboquant":
            return {}
        from .slice_bank import audit_slice_banks

        return audit_slice_banks(self._policy())

    def collect_route_histogram(self):
        """Count the routed projections executed by the most recent query."""
        policy = self._policy()
        if self._calibrated:
            return policy.collect_route_histogram()
        return {f"W{bits}": 0 for bits in (2, 4, 6, 8)}

    def verify_minimum_route_bits(self, minimum):
        """Verify every producer uses a signed force that guarantees the given width."""
        policy = self._policy()
        if not self._calibrated:
            raise RuntimeError("calibrate the EmboQuant policy before checking producer precision")
        policy.router.verify_minimum_bits(minimum)

    def route_summary(self):
        counts = self.collect_route_histogram()
        total = sum(counts.values())
        mean = sum(int(key[1:]) * value for key, value in counts.items()) / total if total else 0.0
        return {**counts, "histogram": counts, "mean_effective_bits": mean,
                "graph_replayed": self.last_graph_replayed, "capture_count": self.capture_count}

    @property
    def last_graph_replayed(self):
        return getattr(self._policy(), "last_graph_replayed", False)

    @property
    def capture_count(self):
        return getattr(self._policy(), "capture_count", 0)

    def reset_episode(self):
        policy = self._policy()
        reset = getattr(policy, "reset_sequence", None)
        if reset is not None:
            reset()
        self._episode += 1
        self._frame = 0

    def close(self):
        adapter, self._adapter = self._adapter, None
        close = None
        try:
            if adapter is not None:
                close = getattr(adapter, "close", None) or getattr(adapter, "release_graphs", None)
                if close is not None:
                    close()
                import torch

                if torch.cuda.is_initialized():
                    torch.cuda.synchronize(getattr(adapter, "device", None))
        finally:
            try:
                # Drop weights before giving the GPU lock to another process.
                loaded = adapter is not None
                del adapter, close
                if loaded:
                    import torch
                    if torch.cuda.is_initialized():
                        torch.cuda.empty_cache()
            finally:
                self._resources.close()

    def __enter__(self):
        self._policy()
        return self

    def __exit__(self, *_):
        self.close()


def _matching_environment(profile, preset):
    if os.environ.get("EMBOQUANT_IN_PROCESS") == "1":
        current = os.environ.get("EMBOQUANT_MODEL")
        return current is None or resolve(current, preset.hardware).model == preset.model
    if not any(key in profile.values for key in ("launcher", "python")):
        return True
    python = profile.path("python", required=False)
    if python is not None:
        executable = Path(sys.executable).absolute()
        # A venv's executable often symlinks to system Python. Compare the
        # bin directories as well, so sharing that binary is not a match.
        return python == executable or (
            python.parent.resolve() == executable.parent.resolve()
            and python.is_file() and executable.is_file() and python.samefile(executable)
        )
    if importlib.util.find_spec("torch") is None:
        return False
    import torch

    dependencies = {"pi05": ("sentencepiece",), "groot": ("gr00t",), "cogact": ("transformers",),
                    "smolvla": ("transformers", "safetensors")}
    if preset.backend == "native" and preset.model == "pi05":
        dependencies["pi05"] = ("sentencepiece", "jax", "openpi")
    if preset.backend == "native" and preset.model == "smolvla":
        dependencies["smolvla"] += ("lerobot",)
    return bool(torch.version.cuda) and all(importlib.util.find_spec(module) is not None
                                            for module in dependencies[preset.model])


def load_model(
    checkpoint=None, *, config="groot_n17", hardware="thor", mode="D2", router=None,
    tokenizer=None, processor=None, calibration=None,
    model_config=None, assets=None, work_dir=None, embodiment_tag=None, num_views=None, in_process=None,
):
    """Load a policy and use a calibration manifest, observations, or the first inference input."""
    preset = resolve(config, hardware, mode)
    if num_views is not None and num_views != _VIEWS[preset.model]:
        raise ValueError(f"{preset.config} requires {_VIEWS[preset.model]} camera views")
    if embodiment_tag is not None and preset.model != "groot":
        raise ValueError("embodiment_tag applies to GR00T N1.7")
    if model_config is not None:
        source = model_config if isinstance(model_config, Mapping) else _path(model_config)
        model_config = load_model_config(source, preset.model)
    if calibration is not None:
        if isinstance(calibration, (str, Path)):
            calibration = _path(calibration)
        elif isinstance(calibration, Sequence) and calibration:
            calibration = tuple(calibration[:_CALIBRATION_SIZE])
        else:
            raise ValueError("calibration must be a manifest path or a nonempty sequence of observations")
    if in_process is not None and not isinstance(in_process, bool):
        raise TypeError("in_process must be a bool or None")
    explicit_assets = assets is not None or bool(os.environ.get("EMBOQUANT_ASSETS", "").strip())
    profile_path = resolve_assets_path(assets, preset.hardware, required=False)
    profile = (Assets.load(profile_path, model=preset.config, require_model=explicit_assets)
               if profile_path is not None else Assets.empty(model=preset.config))
    profile = _selected_profile(profile, preset)
    checkpoint = _resolve_checkpoint(checkpoint, _model_options(model_config or {}, preset), profile)
    if work_dir is not None:
        work_dir = Path(work_dir).expanduser().resolve()
    local = _matching_environment(profile, preset) if in_process is None else in_process
    if local:
        if work_dir is not None:
            work_dir.mkdir(parents=True, exist_ok=True)
        return InProcessSession(preset, profile, checkpoint, model_config, router, embodiment_tag, work_dir,
                                tokenizer=tokenizer, processor=processor, calibration=calibration)

    from .launch import ROOT
    from .worker import WorkerSession

    parent = work_dir or ROOT / "build" / "tmp"
    if profile.values.get("launcher") and not parent.is_relative_to(ROOT):
        # Container launchers can access the repository mount for session files.
        parent = ROOT / "build" / "tmp"
    parent.mkdir(parents=True, exist_ok=True)
    temporary = TemporaryDirectory(prefix="emboquant-", dir=parent)
    try:
        options = {
            "checkpoint": checkpoint, "config": preset.config, "hardware": preset.hardware, "mode": preset.name,
            "router": router, "calibration": calibration,
            "tokenizer": _path(tokenizer) if tokenizer is not None else None,
            "processor": _path(processor) if processor is not None else None,
            "model_config": model_config, "assets": profile_path, "work_dir": Path(temporary.name),
            "embodiment_tag": embodiment_tag, "in_process": True,
        }
        return WorkerSession(profile, options, temporary)
    except BaseException:
        temporary.cleanup()
        raise
