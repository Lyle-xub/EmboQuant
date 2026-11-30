"""QMQ C sessions use the installed FlashRT 16-bit frontends and their CUDA Graphs."""

from collections.abc import Mapping
from contextlib import ExitStack
import csv
from functools import wraps
import gc
import importlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter_ns


ROOT = Path(__file__).resolve().parents[2]
MODELS = {"pi05": "pi05", "groot": "groot_n17", "groot_n17": "groot_n17"}
FRONTENDS = {
    ("pi05", "thor"): "Pi05TorchFrontendThor",
    ("pi05", "rtx_sm120"): "Pi05TorchFrontendRtxFP16",
    ("groot_n17", "thor"): "GrootN17TorchFrontendThorFP16",
    ("groot_n17", "rtx_sm120"): "GrootN17TorchFrontendRtxFP16",
}


def prepare_session(profile, model, hardware):
    if (MODELS.get(model), hardware) not in FRONTENDS:
        raise ValueError(f"The installed FlashRT C release has no 16-bit {model} model on {hardware}")
    upstream = profile.path("upstream")
    if not (upstream / "flash_rt/__init__.py").is_file():
        raise FileNotFoundError(f"Expected an installed FlashRT source tree at {upstream}")
    extra = profile.values.get("env", {})
    if not isinstance(extra, dict) or any(not isinstance(value, str) for value in extra.values()):
        raise ValueError("FlashRT reference env values must be strings")
    paths = (upstream, *profile.paths("python_paths"))
    env = {
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTHONDONTWRITEBYTECODE": "1",
        **extra, "QMQ_C_UPSTREAM": str(upstream), "PYTHONPATH": os.pathsep.join(map(str, paths)),
    }
    if hardware == "thor":
        env.setdefault("CUTE_DSL_ARCH", "sm_101a")
    if cuda := profile.path("cuda_home", required=False):
        library = cuda / "lib64"
        if not (library / "libcudart.so").is_file():
            raise FileNotFoundError(f"Missing CUDA runtime library in {library}")
        current = profile.environment().get("LD_LIBRARY_PATH", os.environ.get("LD_LIBRARY_PATH", ""))
        env["CUDA_HOME"] = str(cuda)
        env["LD_LIBRARY_PATH"] = os.pathsep.join(path for path in (str(library), current) if path)
    if (fa4 := upstream / "csrc/attention/flash_attn_4_src").is_dir():
        env.setdefault("LINGBOT_FA4_SRC", str(fa4))
    if tokenizer := profile.path("tokenizer", required=False):
        env.setdefault("FLASH_RT_PALIGEMMA_TOKENIZER", str(tokenizer))
    native = profile.path("native_root", required=False)
    if native is None and (xubo := profile.path("xubo_root", required=False)):
        native = xubo / "groot"
    if native is not None:
        env["QMQ_C_GR00T_NATIVE_ROOT"] = str(native)
    return Path(__file__).resolve(), env


def _flashrt():
    expected = Path(os.environ["QMQ_C_UPSTREAM"]).resolve(strict=True)
    module = importlib.import_module("flash_rt")
    if not Path(module.__file__).resolve().is_relative_to(expected):
        raise ValueError(f"Wrong FlashRT runtime loaded: {module.__file__}")
    return module


def _inference(method):
    @wraps(method)
    def invoke(*args, **kwargs):
        import torch

        with torch.inference_mode():
            return method(*args, **kwargs)

    return invoke


class _HalfDeviceView:
    """Present a pipeline-owned FP16 pointer as a tensor without owning its memory."""

    def __init__(self, address, shape):
        self.__cuda_array_interface__ = {
            "shape": tuple(shape), "typestr": "<f2", "data": (address, False), "version": 3,
        }


class Pi05Session:
    def __init__(self, model, frontend, hardware):
        self.model = model
        self.frontend = frontend
        self.hardware = hardware
        self.prompt = None

    @_inference
    def set_prompt(self, prompt):
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Supply a π0.5 task instruction")
        if self.prompt != prompt:
            self.model.set_prompt(prompt)
            self.prompt = prompt

    @_inference
    def infer(self, observation, *, initial_noise=None):
        import numpy as np
        import torch

        if self.prompt is None:
            raise RuntimeError("Call set_prompt before π0.5 inference")
        if not isinstance(observation, Mapping):
            raise ValueError("Supply a π0.5 observation mapping with two cameras")
        images = observation.get("images")
        if images is None:
            images = (observation["image"], observation["wrist_image"])
        if len(images) != 2 or any(tuple(image.shape) != (224, 224, 3) for image in images):
            raise ValueError("π0.5 C requires two 224×224 RGB frames")
        if initial_noise is not None:
            noise = torch.as_tensor(initial_noise)
            if noise.shape not in ((10, 32), (1, 10, 32)) or not noise.dtype.is_floating_point:
                raise ValueError("π0.5 initial noise must have shape [10,32] or [1,10,32]")
        if self.hardware == "rtx_sm120" and not self.frontend.graph_recorded:
            self.frontend.calibrate_with_real_data([observation])
        if initial_noise is None:
            return {"actions": np.asarray(self.model.infer(observation)["actions"])}
        if self.hardware == "rtx_sm120":
            raw = self._rtx(observation, noise.reshape(10, 32))
        else:
            raw = self._thor(images, noise.reshape(10, 32))
        from flash_rt.core.utils.actions import unnormalize_actions

        return {"actions": unnormalize_actions(raw, self.frontend.norm_stats)[:, :7]}

    def _rtx(self, observation, noise):
        import torch

        frontend = self.frontend
        stream = frontend._graph_torch_stream
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            frontend._fill_img_buf(observation)
            frontend._noise_buf.copy_(noise.to(frontend._noise_buf))
            frontend._copy_tensor_to_pipeline_buf_stream(frontend._noise_buf, frontend.pipeline.input_noise_buf,
                                                        stream.cuda_stream)
            frontend._copy_tensor_to_pipeline_buf_stream(frontend._img_buf, frontend.pipeline.input_images_buf,
                                                        stream.cuda_stream)
            address = frontend.pipeline.forward()
            result = torch.as_tensor(_HalfDeviceView(address, frontend._noise_out.shape),
                                     device=frontend._noise_out.device)
            frontend._noise_out.copy_(result)
        stream.synchronize()
        return frontend._noise_out.float().cpu().numpy()

    def _thor(self, images, noise):
        import numpy as np
        import torch

        frontend = self.frontend
        if all(isinstance(image, np.ndarray) and image.dtype == np.uint8 for image in images):
            for dst, image in zip(frontend._infer_images_u8_np, images, strict=True):
                np.copyto(dst, image)
            frontend._img_u8_buf.upload(frontend._infer_images_u8_np)
            frontend._siglip_u8_graph.replay()
        else:
            for dst, image in zip(frontend._infer_images_np, images, strict=True):
                if isinstance(image, torch.Tensor):
                    image = image.detach().cpu().numpy() if image.dtype == torch.uint8 else image.half().cpu().numpy()
                if image.dtype == np.uint8:
                    np.take(frontend._infer_uint8_to_fp16, image, out=dst)
                else:
                    np.copyto(dst, image if image.dtype == np.float16 else image.astype(np.float32) / 127.5 - 1.0)
            frontend._img_buf.upload(frontend._infer_images_np)
            frontend._siglip_graph.replay()
        frontend._g_noise.view(-1, 32).copy_(noise.to(frontend._g_noise))
        frontend._enc_ae_graph.replay()
        torch.cuda.synchronize()
        return frontend._g_noise.float().cpu().numpy()

    predict = infer


_DIT = {
    "_dit_q_w": "attn1.to_q", "_dit_k_w": "attn1.to_k", "_dit_v_w": "attn1.to_v",
    "_dit_o_w": "attn1.to_out.0", "_dit_ada_w": "norm1.linear",
    "_dit_ff_proj_w": "ff.net.0.proj", "_dit_ff_down_w": "ff.net.2",
}
_MISC = {
    "_ts_lin1_w": "timestep_encoder.timestep_embedder.linear_1",
    "_ts_lin2_w": "timestep_encoder.timestep_embedder.linear_2",
    "_proj_out_1_w": "proj_out_1", "_proj_out_2_w": "proj_out_2",
}


def _restore_rtx_dit(frontend, checkpoint):
    """Load the original DiT matrices into FlashRT's existing FP16 layout."""
    import torch
    from safetensors import safe_open

    index = json.loads((checkpoint / "model.safetensors.index.json").read_bytes())["weight_map"]
    with ExitStack() as stack:
        shards = {}

        def restore(previous, name):
            shard = index[name]
            if shard not in shards:
                shards[shard] = stack.enter_context(safe_open(checkpoint / shard, framework="pt", device="cpu"))
            value = shards[shard].get_tensor(name).T.contiguous().to(torch.float16)
            if previous.shape != value.shape:
                raise ValueError(f"Unexpected GR00T DiT weight layout for {name}")
            if previous.dtype != torch.float16:
                return value.to(frontend.device)
            previous.copy_(value)
            return previous

        for attr, suffix in _DIT.items():
            values = getattr(frontend, attr)
            if len(values) != 32:
                raise ValueError("Expected 32 GR00T DiT blocks")
            for layer, previous in enumerate(values):
                values[layer] = restore(previous, f"action_head.model.transformer_blocks.{layer}.{suffix}.weight")
        for attr, suffix in _MISC.items():
            setattr(frontend, attr, restore(getattr(frontend, attr), f"action_head.model.{suffix}.weight"))
    frontend._dit_misc_alpha = [1.0] * len(_MISC)


class GrootSession:
    _STATIC = ("input_ids", "grid_thw", "visual_pos_masks", "rope_cos", "rope_sin")

    def __init__(self, model, frontend, hardware, checkpoint, embodiment):
        self.model = model
        self.frontend = frontend
        self.hardware = hardware
        self.checkpoint = checkpoint
        self.embodiment = embodiment
        self.prompt = None
        self.aux = None
        self._native = None
        self._processor = None

    def _tensors(self, aux):
        import torch

        return {name: torch.as_tensor(value, device=self.frontend.device) for name, value in aux.items()
                if name not in ("metadata", "state_normalized")}

    @_inference
    def set_prompt(self, prompt=None, *, aux=None):
        if aux is None:
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError("Supply a GR00T instruction or its prepared auxiliary inputs")
            if self.aux is not None and self.prompt != prompt:
                raise ValueError("Open a fresh FlashRT GR00T C session for another prompt")
            self.prompt = prompt
            return
        self._install_prompt(prompt or aux.get("metadata", {}).get("instruction"), aux)

    def _install_prompt(self, prompt, aux):
        import torch

        prepared = self._tensors(aux)
        if tuple(prepared["grid_thw"].shape) != (2, 3):
            raise ValueError("GR00T C requires two processed camera views")
        if self.aux is not None:
            if prompt != self.prompt or any(not torch.equal(prepared[key], self.aux[key]) for key in self._STATIC):
                raise ValueError("Open a fresh FlashRT GR00T C session for a different prompt or camera geometry")
            return prepared
        self.frontend.set_prompt(aux=prepared, prompt=prompt)
        self.prompt, self.aux = prompt, prepared
        return prepared

    def _run(self, state, aux, initial_noise, prompt=None):
        import torch

        if self.aux is None and aux is None:
            raise RuntimeError("Initialize the GR00T prompt with prepared auxiliary inputs")
        fresh = self.aux if aux is None else self._install_prompt(
            prompt or self.prompt or aux.get("metadata", {}).get("instruction"), aux,
        )
        frontend = self.frontend
        if self.hardware == "thor":
            frontend._backbone_features = frontend.run_backbone_graph({"pixel_values": fresh["pixel_values"]})
        else:
            frontend._backbone_features = frontend._run_kernel_backbone(fresh).half()
            frontend._precompute_dit_cross_kv()
            destinations = (frontend._dit_attn.dit_cross_K, frontend._dit_attn.dit_cross_V)
            values = (frontend._dit_cross_K, frontend._dit_cross_V)
            for group, source_group in zip(destinations, values, strict=True):
                for target, source in zip(group, source_group, strict=True):
                    live = target.view(target.shape[0], -1)[:source.shape[0]]
                    if live.shape != source.shape or live.dtype != source.dtype:
                        raise ValueError("The captured GR00T FP16 cross-attention slots changed layout")
                    live.copy_(source)
        state = torch.as_tensor(state, device=frontend.device).bfloat16()
        if state.shape != (1, 1, 132):
            raise ValueError("Expected padded normalized GR00T state [1,1,132]")
        noise = None if initial_noise is None else torch.as_tensor(initial_noise, device=frontend.device).bfloat16()
        if noise is not None and noise.shape != (1, 40, 132):
            raise ValueError("Expected initial GR00T noise of shape [1,40,132]")
        result = frontend.infer(state, initial_noise=noise, num_inference_timesteps=4, action_horizon=40)
        if tuple(result.shape) != (1, 40, 132):
            raise RuntimeError("Unexpected GR00T C action shape")
        if self.hardware == "rtx_sm120" and len(frontend._dit_graphs) != 4:
            raise RuntimeError("Expected four captured FlashRT FP16 action graphs")
        return result

    @_inference
    def infer(self, state, *, aux=None, initial_noise=None):
        return self._run(state, aux, initial_noise).float().cpu().numpy()

    @_inference
    def predict(self, observation, *, initial_noise=None):
        import numpy as np
        import torch

        if not isinstance(observation, Mapping) or any(key not in observation for key in ("video", "state", "language")):
            raise ValueError("GR00T predict expects a raw observation with video, state and language fields")
        if self.hardware == "thor" and self._processor is None:
            self._processor = _thor_processor(self.frontend)
        if self.aux is None or self.hardware == "rtx_sm120":
            if self._native is None:
                self._native = _load_native(self.checkpoint, self.embodiment, self.hardware)
            prompt = observation["language"][self._native.language_key][0][0]
            fresh, state = _native_aux(self._native, observation)
            if self.hardware == "thor":
                self._native = None
                gc.collect()
                torch.cuda.empty_cache()
        else:
            prompt = observation["language"][self._processor.language_key][0][0]
            if prompt != self.prompt:
                raise ValueError("Open a fresh FlashRT GR00T C session for a different prompt")
            prepared = _processor_input(self._processor, observation)
            if not torch.equal(prepared["input_ids"].to(self.aux["input_ids"]), self.aux["input_ids"]):
                raise ValueError("Per-query GR00T token IDs differ from the captured prompt")
            if not torch.equal(prepared["image_grid_thw"].to(self.aux["grid_thw"]), self.aux["grid_thw"]):
                raise ValueError("Per-query GR00T camera grid differs from the captured geometry")
            fresh = {**self.aux, "pixel_values": prepared["pixel_values"]}
            state = prepared["state"]
        result = self._run(state, fresh, initial_noise, prompt=prompt)
        if self.hardware == "rtx_sm120":
            output = self._native.processor.decode_action(result.cpu().numpy(), self._native.embodiment_tag,
                                                          observation["state"])
            names = self._native.modality_configs["action"].modality_keys
        else:
            output = self.frontend.denormalize_action(result, state_dict=observation["state"])
            names = _LIBERO_ACTIONS
        actions = np.concatenate([output[name] for name in names], axis=-1)
        if actions.shape != (1, 16, 7) or not np.isfinite(actions).all():
            raise ValueError(f"Unexpected decoded GR00T C action shape {actions.shape}")
        return actions[0]


_LIBERO_ACTIONS = ("x", "y", "z", "roll", "pitch", "yaw", "gripper")


def _native_factory():
    root = os.environ.get("QMQ_C_GR00T_NATIVE_ROOT")
    if not root or not (Path(root) / "factory_groot.py").is_file():
        raise ValueError("Configure flashrt_reference.native_root for raw GR00T observations")
    if root not in sys.path:
        sys.path.insert(0, root)
    from factory_groot import checkpoint_backbone, register_inference

    register_inference()
    return checkpoint_backbone


def _load_native(checkpoint, embodiment, hardware):
    checkpoint_backbone = _native_factory()
    from gr00t.policy.gr00t_policy import Gr00tPolicy

    with checkpoint_backbone():
        policy = Gr00tPolicy("LIBERO_PANDA" if hardware == "thor" else embodiment, str(checkpoint), device="cuda:0")
    policy.model.backbone._reset_rotary_inv_freq()
    return policy


def _thor_processor(frontend):
    checkpoint_backbone = _native_factory()
    from gr00t.policy.gr00t_policy import Gr00tPolicy

    with checkpoint_backbone():
        processor = frontend._hf_processor()
    processor.eval()
    shell = Gr00tPolicy.__new__(Gr00tPolicy)
    shell.processor = processor
    shell.embodiment_tag = frontend._hf_embodiment_tag()
    shell.modality_configs = processor.get_modality_configs()[shell.embodiment_tag.value]
    shell.language_key = shell.modality_configs["language"].modality_keys[0]
    return shell


def _processor_input(policy, observation):
    import torch
    from gr00t.policy.gr00t_policy import MessageType, _rec_to_dtype

    entries = policy._unbatch_observation(observation)
    if len(entries) != 1:
        raise ValueError("GR00T C supports one raw observation per query")
    step = policy._to_vla_step_data(entries[0])
    processed = policy.processor([{"type": MessageType.EPISODE_STEP.value, "content": step}])
    collator = getattr(policy, "collate_fn", None) or policy.processor.collator
    return _rec_to_dtype(collator([processed]), dtype=torch.bfloat16)["inputs"]


def _native_aux(policy, observation):
    import torch

    policy.check_observation(observation)
    processed = _processor_input(policy, observation)
    backbone, action = policy.model.prepare_input(dict(processed))
    grid = backbone["image_grid_thw"]
    if grid.shape != (2, 3) or not backbone["attention_mask"].all():
        raise ValueError("GR00T C requires two still-camera views and unpadded tokens")
    qwen = policy.model.backbone.model.model
    patches = []

    def receive_patch(_module, args, kwargs):
        patches.append(args[0] if args else kwargs["hidden_states"])

    hook = qwen.visual.blocks[0].register_forward_pre_hook(receive_patch, with_kwargs=True)
    try:
        features, _ = qwen.get_image_features(backbone["pixel_values"], grid)
    finally:
        hook.remove()
    if len(patches) != 1:
        raise ValueError("GR00T native preprocessing did not read a single image patch batch")
    ids = backbone["input_ids"]
    embeds = qwen.get_input_embeddings()(ids)
    vision = torch.cat(features, dim=0).to(embeds)
    mask, _ = qwen.get_placeholder_mask(ids, inputs_embeds=embeds, image_features=vision)
    embeds = embeds.masked_scatter(mask, vision)
    pos, _ = qwen.get_rope_index(ids, grid, None, attention_mask=backbone["attention_mask"])
    cos, sin = qwen.language_model.rotary_emb(embeds, pos)
    aux = {"input_ids": ids, "llm_input_embeds": embeds, "pixel_features": patches[0],
           "grid_thw": grid, "visual_pos_masks": mask[..., 0], "rope_cos": cos, "rope_sin": sin,
           "pixel_values": processed["pixel_values"]}
    return aux, action["state"]


def load_session(spec):
    import torch

    model = MODELS.get(spec["config"])
    hardware = spec["hardware"]
    expected = FRONTENDS.get((model, hardware))
    if expected is None:
        raise ValueError(f"No published FlashRT C route for {spec['config']} on {hardware}")
    checkpoint = Path(spec["checkpoint"]).resolve(strict=True)
    if spec.get("num_views", 2) != 2:
        raise ValueError("The QMQ C comparison requires two camera views")
    options = {"config": model, "hardware": hardware, "framework": "torch", "num_views": 2,
               "use_fp16": True, "use_fp8": False, "use_fp4": False}
    embodiment = spec.get("embodiment_tag") or "libero_sim"
    if model == "groot_n17":
        if embodiment != "libero_sim":
            raise ValueError("GR00T C is qualified for embodiment_tag='libero_sim'")
        options["embodiment_tag"] = embodiment
    if model == "pi05" and hardware == "rtx_sm120":
        options["num_steps"] = 10
    with torch.inference_mode():
        official = _flashrt().load_model(str(checkpoint), **options)
        frontend = official._pipe
        if type(frontend).__name__ != expected:
            raise ValueError(f"Expected the {expected} frontend, found {type(frontend).__name__}")
        if model == "pi05":
            if getattr(frontend, "use_fp8", False):
                raise ValueError("The selected π0.5 C route uses FP8")
            return Pi05Session(official, frontend, hardware)
        if hardware == "rtx_sm120":
            _restore_rtx_dit(frontend, checkpoint)
        elif frontend._KBB_USE_FP8 or frontend._DIT_USE_FP8 or frontend._DIT_QUANT == "fp4":
            raise ValueError("The selected GR00T C route uses quantized kernels")
        return GrootSession(official, frontend, hardware, checkpoint, embodiment)


def _groot_observation(item, language_key):
    return {"video": {"image": item.front[None, None], "wrist_image": item.wrist[None, None]},
            "state": {name: item.state[i:i + 1 if i < 6 else 8][None, None]
                      for i, name in enumerate(_LIBERO_ACTIONS)},
            "language": {language_key: [[item.instruction]]}}


def _groot_setup(checkpoint, hardware, first):
    import torch

    native = _load_native(checkpoint, "libero_sim", hardware)
    language_key = native.language_key
    source = _groot_observation(first, language_key)
    aux, _ = _native_aux(native, source)
    if hardware == "thor":
        aux = {name: value.detach().cpu() for name, value in aux.items()}
        native = None
        gc.collect()
        torch.cuda.empty_cache()
    return native, aux, language_key


@_inference
def benchmark(model, hardware, checkpoint, manifest_path, output):
    import numpy as np
    import torch

    sys.path.insert(0, str(ROOT / "Kernal"))
    from native_inputs import load_queries

    if model not in ("pi05", "groot"):
        raise ValueError(f"Upstream FlashRT C has no {model} benchmark")
    manifest, queries = load_queries(manifest_path, model)
    if len({item.instruction for item in queries}) != 1:
        raise ValueError("The paired C benchmark expects one frozen task instruction")
    torch.set_num_threads(2 if hardware == "thor" else 4)
    if model == "groot":
        native, prepared, language_key = _groot_setup(checkpoint, hardware, queries[0])
    session = load_session({"config": model, "hardware": hardware, "checkpoint": checkpoint})
    if model == "groot":
        session._native = native
        session.set_prompt(queries[0].instruction, aux=prepared)
        if hardware == "thor":
            session._processor = _thor_processor(session.frontend)
        inputs = [_groot_observation(item, language_key) for item in queries]
    else:
        session.set_prompt(queries[0].instruction)
        inputs = [{"image": item.front224, "wrist_image": item.wrist224, "state": item.state} for item in queries]
    output.mkdir(parents=True, exist_ok=False)

    for _ in range(5):
        for payload, item in zip(inputs, queries, strict=True):
            session.predict(payload, initial_noise=item.noise)

    rows, actions = [], []
    for rep in range(manifest["repetitions"]):
        for index, (payload, item) in enumerate(zip(inputs, queries, strict=True)):
            torch.cuda.synchronize()
            start = perf_counter_ns()
            result = session.predict(payload, initial_noise=item.noise)
            action = np.asarray(result["actions"] if model == "pi05" else result)
            torch.cuda.synchronize()
            elapsed = (perf_counter_ns() - start) / 1e6
            if action.shape != (10 if model == "pi05" else 16, 7) or not np.isfinite(action).all():
                raise ValueError(f"Invalid {model} C action for {item.id}")
            actions.append(action.copy())
            rows.append({"rep": rep, "index": index, "query": item.id, "latency_ms": elapsed,
                         "sequence": item.sequence, "frame": item.frame, "seed": item.seed})
    with (output / "samples.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    (output / "samples.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    np.save(output / "actions.npy", np.stack(actions), allow_pickle=False)
    p10, p50, p90 = np.percentile([row["latency_ms"] for row in rows], [10, 50, 90]).tolist()
    summary = {"status": "PASS", "model": model, "arm": "C", "hardware": hardware, "samples": len(rows),
               "frontend": type(session.frontend).__name__, "precision_options": {"use_fp16": True,
               "use_fp8": False, "use_fp4": False}, "latency_ms": {"p10": p10, "p50": p50, "p90": p90}}
    (output / "status.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("pi05", "groot"))
    parser.add_argument("--hardware", choices=("thor", "rtx_sm120"), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    benchmark(args.model, args.hardware, args.checkpoint, args.manifest, args.output)
