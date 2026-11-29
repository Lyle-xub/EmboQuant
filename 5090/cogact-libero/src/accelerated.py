"""Whole-query CogACT-LIBERO CUDA Graph from fresh camera prefill through DDIM."""

from contextlib import ExitStack, contextmanager, nullcontext
from copy import deepcopy
import inspect
from pathlib import Path
import sys
from textwrap import dedent
from time import perf_counter
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch


def _archived_graph_helpers(native_source_root):
    root = Path(__file__).with_name("reference-native-graph")
    prior = str(root.resolve(strict=True))
    sys.path.insert(0, prior)
    try:
        import cogact_graph
        import native_graph
    finally:
        sys.path.remove(prior)
    for mod in (cogact_graph, native_graph):
        if Path(mod.__file__).resolve().parent != root.resolve():
            raise ValueError(f"Expected the archived native CUDA Graph helper {mod.__name__}")
    source = dedent(inspect.getsource(cogact_graph.freeze_solver_constants))
    edits = {
        "def freeze_solver_constants(core):": "def freeze_solver_constants(core, num_steps):",
        "create_ddim(ddim_step=10)": "create_ddim(ddim_step=num_steps)",
        "        yield\n": "        yield (sampler, table, coefficients, frequencies)\n",
    }
    for original, replacement in edits.items():
        if source.count(original) != 1:
            raise ValueError("The archived CogACT DDIM Graph helper changed")
        source = source.replace(original, replacement)
    environment = dict(cogact_graph.__dict__)
    exec(compile(source, cogact_graph.__file__, "exec"), environment)
    return native_graph, environment["freeze_solver_constants"]


def _native_entry_points(model):
    """Split the publisher preprocessing and expose fixed noise in its eager entry."""
    original = inspect.unwrap(model.predict_action.__func__)
    source = dedent(inspect.getsource(original))
    namespace = dict(original.__globals__)
    start = source.index("    image_transform, tokenizer =")
    middle = source.index("    # Preprocess Image", start)
    stop = source.index("    # Invoke super().generate", middle)
    prompt = "def prepare_prompt(self, instruction):\n" + source[start:middle] + "    return input_ids\n"
    image = ("def prepare_image(self, image):\n"
             "    image_transform = self.vlm.vision_backbone.image_transform\n"
             + source[middle:stop] + "    return pixel_values\n")
    signature = "        **kwargs: str\n" if "        **kwargs: str\n" in source else "    **kwargs: str\n"
    noise = ("torch.randn(B, self.future_action_window_size+1, self.action_model.in_channels, "
             "device=cognition_features.device).to(model_dtype)")
    if source.count(signature) != 1 or source.count(noise) != 1:
        raise ValueError("The native CogACT frozen-noise boundary changed")
    reference = (source.replace(signature, "    *, initial_noise,\n" + signature)
                 .replace(noise, "initial_noise.to(device=cognition_features.device, dtype=model_dtype)"))
    filename = inspect.getsourcefile(original)
    for code in (prompt, image, reference):
        exec(compile(code, filename, "exec"), namespace)
    return tuple(MethodType(namespace[name], model) for name in ("prepare_prompt", "prepare_image", "predict_action"))


class AcceleratedCogACTLiberoPolicy:
    """Whole-query Graph with all visual and text tokens at every language layer."""

    def __init__(self, base, *, compile_dit=True, prefill_context=None, ddim_steps=10, action_dtype="float32",
                 solver=None):
        self.base, self.model, self.profile = base, base.model, base.profile
        original_action = self.model.action_model
        parameter = next(original_action.net.parameters())
        self.device = parameter.device
        self.runtime = self.profile["runtime"]
        self.settings = self.profile["libero"]
        if self.device.type != "cuda" or parameter.dtype != torch.float32:
            raise ValueError("Expected the publisher CUDA policy with its FP32 DiT")
        if self.runtime["cfg_scale"] != 1.5 or self.runtime["ddim_steps"] != 10:
            raise ValueError("Expected publisher CFG 1.5 and ten DDIM steps")
        self.ddim_steps = ddim_steps
        if self.ddim_steps not in (5, 10):
            raise ValueError("Only native DDIM10 and the explicit DDIM5 variant are supported")
        self.solver = solver
        self.denoise_steps = self.ddim_steps if solver is None else int(solver.steps)
        self.sampler_name = f"ddim-{self.ddim_steps}" if solver is None else str(solver.name)
        if self.denoise_steps < 1:
            raise ValueError("Expected at least one denoising step")
        if action_dtype not in ("float32", "bfloat16"):
            raise ValueError("Action dtype must be float32 or bfloat16")
        self.action_dtype = action_dtype
        self.model_dtype = getattr(torch, action_dtype)
        self.action_model = original_action if action_dtype == "float32" else deepcopy(original_action).to(dtype=self.model_dtype)
        self.net = self.action_model.net
        self.prefill_context = prefill_context
        self.native_graph, self.freeze_solver = _archived_graph_helpers(self.runtime["native_source_root"])
        self.prepare_prompt, self.prepare_image, self.fixed_eager = _native_entry_points(self.model)
        self.captures = {}
        self.prompts = {}
        self.prompt_records = {}
        self.capture_records = []
        self.graph_replays = 0
        self.last_graph = None
        self._dit_calls = 0
        self._closed = False
        self._stats = {suite: self._action_stats(key) for suite, key in self.settings["action_statistics_keys"].items()}
        self.dit_forward = torch.compile(self.net.forward, fullgraph=True, dynamic=False) if compile_dit else self.net.forward
        self.compile_dit = compile_dit

    @property
    def execution_horizon(self):
        return self.base.execution_horizon

    def _action_stats(self, key):
        stats = self.model.get_action_stats(key)
        low, high = (np.asarray(stats[field]) for field in ("q01", "q99"))
        mask = np.asarray(stats.get("mask", np.ones_like(low, dtype=bool)))
        return low, high, mask

    def _image(self, observation):
        image = np.asarray(observation[self.settings["camera"]])
        if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8:
            raise ValueError("Expected raw uint8 LIBERO agentview RGB")
        if self.settings["rotate_raw_agentview_180"]:
            image = image[::-1, ::-1]
        return Image.fromarray(np.ascontiguousarray(image))

    def _checked_noise(self, value):
        if value is None:
            return torch.randn((1, 16, 7), device=self.device)
        noise = torch.as_tensor(value)
        if noise.shape == (16, 7):
            noise = noise.unsqueeze(0)
        if noise.shape != (1, 16, 7) or noise.dtype != torch.float32:
            raise ValueError("Expected explicit FP32 initial noise of shape [1,16,7]")
        return noise.to(self.device)

    def _prompt(self, instruction):
        normalized = instruction.lower()
        if normalized not in self.prompts:
            with torch.inference_mode():
                ids = self.prepare_prompt(instruction)
                generation = self.model.vlm.generation_config
                mask = self.model.vlm._prepare_attention_mask_for_generation(ids, generation.pad_token_id, generation.eos_token_id)
                if ids.shape[0] != 1 or ids.shape[1] <= 2 or not bool(mask.all()):
                    raise ValueError("The original CogACT prompt must be a single unpadded causal sequence")
                if ids[0, -2:].tolist() != [29871, 2]:
                    raise ValueError("The two native assistant/cognition tokens changed")
                self.prompts[normalized] = self.model.vlm.llm_backbone.embed_input_ids(ids)
        return self.prompts[normalized]

    def _prefill(self, embed, pixels):
        vlm = self.model.vlm
        with torch.autocast("cuda", dtype=vlm.llm_backbone.half_precision_dtype, enabled=vlm.enable_mixed_precision_training):
            projection = vlm.projector(vlm.vision_backbone(pixels))
            if tuple(projection.shape[1:]) != (256, 4096):
                raise ValueError(f"Unexpected native CogACT prefill geometry {projection.shape}")
            full = torch.cat((embed[:, :1], projection, embed[:, 1:]), dim=1)
            encoded = vlm.llm_backbone.llm.model(inputs_embeds=full, attention_mask=None, position_ids=None,
                use_cache=False, output_attentions=False, output_hidden_states=False, return_dict=True).last_hidden_state
        return encoded[:, -1:, :].to(self.model_dtype)

    def _resident(self, embed, pixels, noise):
        cognition = self._prefill(embed, pixels)
        noise = noise.to(self.model_dtype)
        batch_noise = torch.cat((noise, noise))
        conditions = torch.cat((cognition, self.net.z_embedder.uncondition.unsqueeze(0).expand(1, 1, -1)))
        model_kwargs = dict(z=conditions, cfg_scale=self.runtime["cfg_scale"])
        if self.solver is not None:
            return self.solver(self.net.forward_with_cfg, batch_noise, model_kwargs=model_kwargs)[0]
        return self.action_model.ddim_diffusion.ddim_sample_loop(
            self.net.forward_with_cfg, batch_noise.shape, batch_noise, clip_denoised=False,
            model_kwargs=model_kwargs, progress=False, device=self.device, eta=0.0)[0]

    def _forward(self, x, t, z):
        self._dit_calls += 1
        if self.model_dtype == torch.bfloat16:
            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                return self.dit_forward(x, t, z)
        return self.dit_forward(x, t, z)

    @contextmanager
    def _patch_capture(self):
        saved = self.action_model.ddim_diffusion
        try:
            with ExitStack() as stack:
                stack.enter_context(patch.object(self.net, "forward", self._forward))
                resources = stack.enter_context(self.freeze_solver(SimpleNamespace(action_model=self.action_model), self.ddim_steps))
                prefill = stack.enter_context(self.prefill_context()) if self.prefill_context is not None else None
                compiler = torch._inductor.config.patch({"triton.cudagraphs": False}) if self.compile_dit else nullcontext()
                stack.enter_context(compiler)
                self.net.t_embedder.timestep_embedding(torch.zeros(2, dtype=torch.long, device=self.device),
                                                       self.net.t_embedder.frequency_embedding_size)
                yield resources, prefill
        finally:
            self.action_model.ddim_diffusion = saved

    def _probe_layers(self, embed, pixels):
        layers = self.model.vlm.llm_backbone.llm.model.layers
        visits = []
        with ExitStack() as hooks:
            for index, layer in enumerate(layers):
                def observe(_module, args, kwargs, _index=index):
                    hidden = args[0] if args else kwargs["hidden_states"]
                    visits.append((_index, tuple(hidden.shape)))
                hooks.callback(layer.register_forward_pre_hook(observe, with_kwargs=True).remove)
            self._prefill(embed, pixels)
        expected = (1, 256 + embed.shape[1], 4096)
        if visits != [(i, expected) for i in range(32)]:
            raise ValueError(("Full 32-layer Llama prefix did not retain all tokens", expected, visits))
        return [shape[1] for _, shape in visits]

    def _capture(self, values, key, instruction):
        start = perf_counter()
        device = self.device.index if self.device.index is not None else torch.cuda.current_device()
        with torch.random.fork_rng(devices=[device]), self._patch_capture() as resources:
            observed_lengths = self._probe_layers(*values[:2])
            before = self._dit_calls
            graph = self.native_graph.Captured(self._resident, values)
            if self._dit_calls - before != 4 * self.denoise_steps:
                raise ValueError("The native Graph capture did not execute the full configured solver")
        # CUDA nodes reference the frozen tables allocated before capture.
        self.captures[key] = graph, resources
        self.prompt_records[instruction] = observed_lengths
        self.capture_records.append(dict(prompt_tokens=values[0].shape[1], visual_tokens=256,
                                         total_prefix_tokens=256 + values[0].shape[1], denoise_steps=self.denoise_steps,
                                         observed_llama_layer_token_counts=observed_lengths,
                                         solver=self.sampler_name,
                                         compile_dit=self.compile_dit, action_dtype=self.action_dtype,
                                         capture_s=perf_counter() - start))
        return graph

    def _finish(self, chunk):
        values = np.asarray(chunk, dtype=np.float64).copy()
        if values.shape != (16, 7) or not np.isfinite(values).all() or not np.isin(values[:, -1], (0., 1.)).all():
            raise ValueError("Expected the original finite LIBERO 16×7 actions and binary open-gripper bit")
        values[:, -1] = self.settings["gripper_bias"] + self.settings["gripper_scale"] * values[:, -1]
        return values

    def _decode(self, values, suite):
        # The publisher clips in FP32 and uses the supplied q01/q99 and mask.
        raw = values.float().cpu().numpy().clip(-1, 1)
        raw[:, -1] = np.where(raw[:, -1] < .5, 0, 1)
        low, high, mask = self._stats[suite]
        return self._finish(np.where(mask, .5 * (raw + 1) * (high - low) + low, raw))

    @torch.inference_mode()
    def reference(self, observation, instruction, suite=None, *, initial_noise=None):
        """Original eager publisher policy, with optional externally supplied noise."""
        if initial_noise is None:
            return self.base.predict_chunk(observation, instruction, suite=suite)
        suite = self.settings["default_suite"] if suite is None else suite
        output, _ = self.fixed_eager(self._image(observation), instruction,
            unnorm_key=self.settings["action_statistics_keys"][suite], cfg_scale=self.runtime["cfg_scale"],
            use_ddim=True, num_ddim_steps=self.runtime["ddim_steps"], do_sample=self.runtime["do_sample"],
            initial_noise=self._checked_noise(initial_noise))
        return self._finish(output)

    @torch.inference_mode()
    def _run(self, observation, instruction, suite, initial_noise, probe_prompt):
        if self._closed:
            raise RuntimeError("This accelerated policy was closed")
        suite = self.settings["default_suite"] if suite is None else suite
        pixels = self.prepare_image(self._image(observation))
        values = self._prompt(instruction), pixels, self._checked_noise(initial_noise)
        key = self.native_graph.signature(values)
        prompt_key = instruction.lower()
        if key not in self.captures:
            graph = self._capture(values, key, prompt_key)
        else:
            graph = self.captures[key][0]
            if probe_prompt and prompt_key not in self.prompt_records:
                prefill = self.prefill_context() if self.prefill_context is not None else nullcontext()
                with prefill:
                    self.prompt_records[prompt_key] = self._probe_layers(*values[:2])
        self.last_graph = graph.graph
        self.graph_replays += 1
        result = graph(values)
        if self.solver is not None and initial_noise is None:
            # Native DDIM10 consumes these zero-effect eta=0 draws after the initial draw.
            native_shape = (2, 16, 7)
            for _ in range(self.runtime["ddim_steps"]):
                torch.randn(native_shape, dtype=torch.float32, device=self.device)
        return self._decode(result, suite)

    def fast(self, observation, instruction, suite=None, *, initial_noise=None):
        """Prepare raw observation, replay the whole device Graph and return CPU controls."""
        return self._run(observation, instruction, suite, initial_noise, probe_prompt=False)

    def warmup(self, observation, instruction, suite=None, *, initial_noise=None):
        return self._run(observation, instruction, suite, initial_noise, probe_prompt=True)

    def predict_chunk(self, observation, instruction, suite=None, *, initial_noise=None):
        return self.fast(observation, instruction, suite, initial_noise=initial_noise)

    def plan(self, observation, instruction, suite=None, *, initial_noise=None):
        return self.fast(observation, instruction, suite, initial_noise=initial_noise)[:self.execution_horizon]

    def close(self):
        self._closed = True
        self.last_graph = None
        self.captures.clear()
        self.prompts.clear()
        self.prefill_context = None
        self.solver = None
        self.action_model = self.net = self.dit_forward = None
