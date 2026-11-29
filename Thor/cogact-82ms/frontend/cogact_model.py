"""Load the released CogACT policy with its local checkpoint and tokenizer."""

import importlib.machinery
from pathlib import Path
import sys
import types
from unittest.mock import patch

import torch


def checkpoint_file(path):
    return path/"checkpoints/CogACT-Base.pt" if path.is_dir() else path


def load_cogact(checkpoint, tokenizer, cogact_source, openvla_source):
    for source in (cogact_source, openvla_source):
        if str(source) not in sys.path:
            sys.path.insert(0,str(source))
    # Prismatic's VLA initializer eagerly imports a training-only TensorFlow data loader.
    if "prismatic.vla" not in sys.modules:
        package=types.ModuleType("prismatic.vla")
        package.__path__=[str(openvla_source/"prismatic/vla")]
        package.__package__=package.__name__
        package.__spec__=importlib.machinery.ModuleSpec(package.__name__,loader=None,is_package=True)
        sys.modules[package.__name__]=package
    import timm
    from prismatic.models.backbones.llm.llama2 import LLAMA2_MODELS
    from transformers.modeling_utils import no_init_weights
    from vla import load_vla

    original_create,original_load=timm.create_model,torch.load
    def local_vision(*args,**kwargs):
        return original_create(*args,**{**kwargs,"pretrained":False})
    def state_dict(*args,**kwargs):
        data=original_load(*args,**{**kwargs,"mmap":True,"weights_only":True})
        needed={"projector","llm_backbone","vision_backbone","action_model"}
        if needed-set(data["model"]):
            raise ValueError("Incomplete CogACT checkpoint")
        return data

    with (patch.dict(LLAMA2_MODELS["llama2-7b-pure"],hf_hub_path=str(tokenizer)),
          patch.object(timm,"create_model",side_effect=local_vision),
          patch.object(torch,"load",side_effect=state_dict),no_init_weights()):
        model=load_vla(str(checkpoint_file(checkpoint)),load_for_training=False,
                       action_model_type="DiT-B",future_action_window_size=15)
    if (model.future_action_window_size+1,model.action_model.in_channels)!=(16,7):
        raise ValueError("Unexpected action head geometry")
    model.vlm.to(dtype=torch.bfloat16)
    return model.cuda().eval()
