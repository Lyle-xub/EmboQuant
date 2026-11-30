"""Publisher CogACT preprocessing and denoising with explicit input noise."""

from contextlib import contextmanager
from collections.abc import Mapping
from functools import partial
import math
import sys
from types import MethodType
from unittest.mock import patch

import numpy as np
import torch


def load_checkpoint(models, checkpoint):
    sys.path.insert(0, str(models))
    from factory_cogact import upstream_loader

    load_vla = upstream_loader()
    from prismatic.models.backbones.llm.llama2 import LLAMA2_MODELS
    import timm
    from transformers.modeling_utils import no_init_weights

    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    original_create = timm.create_model
    original_load = torch.load

    def create_vision(*args, **kwargs):
        kwargs["pretrained"] = False
        return original_create(*args, **kwargs)

    def load_weights(*args, **kwargs):
        data = original_load(*args, **{**kwargs, "mmap": True, "weights_only": True})
        missing = {"projector", "llm_backbone", "vision_backbone", "action_model"} - data["model"].keys()
        if missing:
            raise ValueError(f"Checkpoint omits required components: {missing}")
        return data

    with (
        patch.dict(LLAMA2_MODELS["llama2-7b-pure"], hf_hub_path=str(models / "assets/cog_tokenizer")),
        patch.object(timm, "create_model", side_effect=create_vision),
        patch.object(torch, "load", side_effect=load_weights),
        no_init_weights(),
    ):
        model = load_vla(str(checkpoint), load_for_training=False, action_model_type="DiT-B",
                         future_action_window_size=15)
    model.vlm.to(dtype=torch.bfloat16)
    return model.to("cuda:0").eval()


def prepare_prompt(core, instruction):
    from transformers import LlamaTokenizerFast

    vlm = core.vlm
    tokenizer = vlm.llm_backbone.tokenizer
    if not isinstance(tokenizer, LlamaTokenizerFast):
        raise ValueError(f"Unsupported CogACT tokenizer: {type(tokenizer)}")
    prompt = vlm.get_prompt_builder()
    prompt.add_turn(role="human", message=f"What action should the robot take to {instruction.lower()}?")
    ids = tokenizer(prompt.get_prompt(), truncation=True, return_tensors="pt").input_ids.to(vlm.device)
    suffix = torch.tensor([[29871, 2]], dtype=ids.dtype, device=vlm.device)
    return torch.cat((ids, suffix), dim=1)


def prepare_image(core, image):
    vlm = core.vlm
    values = vlm.vision_backbone.image_transform(image)
    if isinstance(values, torch.Tensor):
        return values.unsqueeze(0).to(vlm.device)
    if isinstance(values, dict):
        return {name: tensor.unsqueeze(0).to(vlm.device) for name, tensor in values.items()}
    raise ValueError(f"Unsupported CogACT image transform output: {type(values)}")


def sample_actions(core, cognition, initial_noise, cfg_scale, use_ddim, num_ddim_steps):
    if tuple(cognition.shape) != (1, 4096):
        raise ValueError("CogACT expects one 4096-dimensional cognition token")
    action = core.action_model
    dtype = next(action.net.parameters()).dtype
    conditioning = cognition.unsqueeze(1).to(dtype)
    shape = (1, core.future_action_window_size + 1, action.in_channels)
    if initial_noise is None:
        noise = torch.randn(shape, device=cognition.device).to(dtype)
    else:
        if tuple(initial_noise.shape) != shape:
            raise ValueError(f"Expected CogACT initial noise of shape {shape}")
        noise = initial_noise.to(device=cognition.device, dtype=dtype)
    model_kwargs = {"z": conditioning}
    forward = action.net.forward
    if cfg_scale > 1.0:
        noise = torch.cat((noise, noise))
        unconditional = action.net.z_embedder.uncondition.unsqueeze(0).expand(1, 1, -1)
        model_kwargs = {"z": torch.cat((conditioning, unconditional)), "cfg_scale": cfg_scale}
        forward = action.net.forward_with_cfg
    common = dict(clip_denoised=False, model_kwargs=model_kwargs, progress=False, device=cognition.device)
    if use_ddim and num_ddim_steps is not None:
        if action.ddim_diffusion is None:
            action.create_ddim(ddim_step=num_ddim_steps)
        samples = action.ddim_diffusion.ddim_sample_loop(forward, noise.shape, noise, eta=0.0, **common)
    else:
        samples = action.diffusion.p_sample_loop(forward, noise.shape, noise, **common)
    return samples[0]


def decode_actions(core, samples, unnorm_key):
    normal = samples.cpu().numpy().clip(-1, 1)
    normal[:, 6] = np.where(normal[:, 6] < 0.5, 0, 1)
    stats = core.get_action_stats(unnorm_key)
    low, high = np.asarray(stats["q01"]), np.asarray(stats["q99"])
    return np.where(stats.get("mask", np.ones_like(low, dtype=bool)), 0.5 * (normal + 1) * (high - low) + low,
                    normal), normal


@torch.inference_mode()
def predict_action(core, image, instruction, unnorm_key=None, cfg_scale=1.5, use_ddim=False, num_ddim_steps=5,
                   *, initial_noise=None, **generate_kwargs):
    from prismatic.models.vlms.prismatic import PrismaticVLM

    vlm = core.vlm
    input_ids = prepare_prompt(core, instruction)
    pixels = prepare_image(core, image)
    with torch.autocast("cuda", dtype=vlm.llm_backbone.half_precision_dtype, enabled=vlm.enable_mixed_precision_training):
        output = super(PrismaticVLM, vlm).generate(
            input_ids=input_ids, pixel_values=pixels, max_new_tokens=1, output_hidden_states=True,
            return_dict_in_generate=True, **generate_kwargs,
        )
    cognition = output.hidden_states[0][-1][:, -1, :]
    samples = sample_actions(core, cognition, initial_noise, cfg_scale, use_ddim, num_ddim_steps)
    return decode_actions(core, samples, unnorm_key)


def native_predict(core):
    return partial(predict_action, core)


class CogACTSession:
    """A reusable mixed-precision policy with explicit sequence identity for D1."""

    def __init__(self, engine, controller, camera, *, libero=False):
        self.engine = engine
        self.new_controller = controller
        self.camera = camera
        self.libero = libero
        self.prompt = None
        self._closed = False
        self.reset()

    def reset(self):
        self.controller = self.new_controller()
        self.previous = None
        self.last_receipt = None

    def set_prompt(self, instruction):
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("Supply a CogACT task instruction")
        self.prompt = instruction

    @torch.inference_mode()
    def infer(self, observation, instruction=None, *, state=None, initial_noise=None, sequence=None, frame=None):
        from PIL import Image

        if self._closed:
            raise RuntimeError("CogACT session is closed")
        if isinstance(observation, Mapping):
            state = observation.get("state", state)
            instruction = observation.get("instruction", instruction)
            observation = observation[self.camera]
        instruction = self.prompt if instruction is None else instruction
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("Supply a CogACT task instruction")
        rgb = np.asarray(observation)
        if rgb.ndim != 3 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8 or not rgb.size:
            raise ValueError("Expected a nonempty uint8 RGB camera image")
        rgb = np.ascontiguousarray(rgb[::-1, ::-1] if self.libero else rgb)
        robot = np.zeros(1, dtype=np.float32) if state is None else np.asarray(state).copy()
        if robot.ndim != 1 or not robot.size or robot.dtype.kind not in "fiu" or not np.isfinite(robot).all():
            raise ValueError("Expected a finite one-dimensional robot state")
        noise = torch.randn((1, 16, 7)) if initial_noise is None else torch.as_tensor(initial_noise)
        if noise.shape == (16, 7):
            noise = noise.unsqueeze(0)
        if noise.shape != (1, 16, 7) or noise.dtype != torch.float32:
            raise ValueError("Expected FP32 CogACT initial noise shaped [16,7] or [1,16,7]")

        # Cross-query residual reuse depends on real sequential state. A single
        # image without sequence/state metadata remains a fresh physical query.
        previous = self.previous
        contiguous = (previous is not None and sequence is not None and state is not None
                      and previous[0] == sequence and previous[1] == instruction and previous[4] == robot.shape)
        current_frame = int(frame) if frame is not None else previous[2] + 1 if contiguous else 0
        contiguous = contiguous and current_frame > previous[2]
        query = previous[3] + 1 if contiguous else 0
        meta = dict(sequence=str(sequence), query=query, frame=current_frame, instruction=instruction,
                    stride=current_frame - previous[2] if contiguous else 1, sequence_start=not contiguous)
        try:
            action, receipt = self.engine.query((meta, Image.fromarray(rgb), rgb, robot, noise), 0, self.controller)
        except Exception:
            self.reset()
            raise
        self.previous = (sequence, instruction, current_frame, query, robot.shape) if state is not None else None
        self.last_receipt = receipt
        if self.libero:
            action = np.asarray(action, dtype=np.float64).copy()
            action[:, 6] = 1.0 - 2.0 * action[:, 6]
        return action

    __call__ = infer
    forward = infer
    predict = infer
    predict_chunk = infer

    def close(self):
        self._closed = True
        self.engine = self.controller = self.new_controller = None
        self.last_receipt = self.previous = None


def _device_ddim_progressive(sampler, model, shape, noise=None, clip_denoised=True, denoised_fn=None,
                             cond_fn=None, model_kwargs=None, device=None, progress=False, eta=0.0):
    if device is None:
        device = next(model.parameters()).device
    image = torch.randn(tuple(shape), device=device) if noise is None else noise
    indices = range(sampler.num_timesteps - 1, -1, -1)
    if progress:
        from tqdm.auto import tqdm
        indices = tqdm(indices)
    for index in indices:
        step = torch.full((shape[0],), index, dtype=torch.long, device=device)
        with torch.no_grad():
            output = sampler.ddim_sample(model, image, step, clip_denoised=clip_denoised, denoised_fn=denoised_fn,
                                         cond_fn=cond_fn, model_kwargs=model_kwargs, eta=eta)
            yield output
            image = output["sample"]


@contextmanager
def freeze_solver_constants(core, num_steps=10):
    from action_model import gaussian_diffusion, models, respace

    sampler = core.action_model.create_ddim(ddim_step=num_steps)
    if core.action_model.ddim_diffusion is not sampler:
        raise ValueError("CogACT did not install the requested DDIM sampler")
    device = next(core.action_model.net.parameters()).device
    table = torch.tensor(sampler.timestep_map, dtype=torch.long, device=device)
    coefficients = {}
    frequencies = {}

    def coefficient(values, steps, shape):
        key = values.dtype.str, values.shape, values.tobytes()
        if key not in coefficients:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Unwarmed native DDIM coefficient")
            coefficients[key] = torch.from_numpy(values).to(steps.device)
        scaled = coefficients[key][steps].float()
        while scaled.ndim < len(shape):
            scaled = scaled[..., None]
        return scaled + torch.zeros(shape, device=steps.device)

    def wrapped(wrapper, hidden, steps, **kwargs):
        if wrapper.timestep_map is not sampler.timestep_map or steps.dtype != table.dtype:
            raise ValueError("A different diffusion schedule reached the captured query")
        return wrapper.model(hidden, table[steps], **kwargs)

    def time_embedding(steps, dim, max_period=10000):
        key = dim, max_period, steps.device
        if key not in frequencies:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Unwarmed native time-embedding frequency")
            half = dim // 2
            frequencies[key] = torch.exp(-math.log(max_period) * torch.arange(half, dtype=torch.float32) / half).to(steps.device)
        angles = steps[:, None].float() * frequencies[key][None]
        embedding = torch.cat((torch.cos(angles), torch.sin(angles)), dim=-1)
        if dim % 2:
            embedding = torch.cat((embedding, torch.zeros_like(embedding[:, :1])), dim=-1)
        return embedding

    with (patch.object(gaussian_diffusion, "_extract_into_tensor", coefficient),
          patch.object(respace._WrappedModel, "__call__", wrapped),
          patch.object(sampler, "ddim_sample_loop_progressive", MethodType(_device_ddim_progressive, sampler)),
          patch.object(models.TimestepEmbedder, "timestep_embedding", staticmethod(time_embedding))):
        yield sampler, table, coefficients, frequencies
