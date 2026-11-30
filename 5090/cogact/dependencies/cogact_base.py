"""Load the CogACT Base publisher checkpoint and replay its frozen noise."""

import inspect
import sys
from types import FunctionType
from unittest.mock import patch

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


class FrozenNoiseTorch:
    def __init__(self, core):
        self.core = core
        self.noise = None

    def __getattr__(self, name):
        return getattr(torch, name)

    def randn(self, *size, device=None):
        noise = self.noise
        if noise is None or tuple(noise.shape) != size:
            raise RuntimeError(f"Unexpected CogACT initial noise draw for shape {size}")
        self.noise = None
        dtype = next(self.core.action_model.net.parameters()).dtype
        return noise.to(device=device, dtype=dtype)


def native_predict(core):
    original = inspect.unwrap(core.predict_action.__func__)
    if original.__globals__.get("torch") is not torch:
        raise RuntimeError("Expected the publisher's Torch namespace")
    noise_source = FrozenNoiseTorch(core)
    native = FunctionType(original.__code__, {**original.__globals__, "torch": noise_source},
                          original.__name__, original.__defaults__, original.__closure__)
    native.__kwdefaults__ = original.__kwdefaults__

    def predict(*args, initial_noise, **kwargs):
        if noise_source.noise is not None:
            raise RuntimeError("Concurrent CogACT frozen-noise replay")
        noise_source.noise = initial_noise
        try:
            result = native(core, *args, **kwargs)
            if noise_source.noise is not None:
                raise RuntimeError("The native CogACT predictor did not consume frozen noise")
            return result
        finally:
            noise_source.noise = None

    return predict
