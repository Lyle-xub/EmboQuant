"""CogACT camera-only prefill and the native CUDA Graph reference."""

from contextlib import contextmanager
from unittest.mock import patch

import torch

from cogact_base import decode_actions, freeze_solver_constants, prepare_image, prepare_prompt, sample_actions


def camera_prefill(vlm, input_ids, pixels, attention_mask):
    # A CogACT query always provides one image. Keep the same fused input and
    # output contract as the all-camera path of PrismaticVLM.forward.
    with torch.set_grad_enabled(vlm.vision_backbone_requires_grad):
        patches = vlm.vision_backbone(pixels)
    visual = vlm.projector(patches)
    text = vlm.llm_backbone.embed_input_ids(input_ids)
    embeddings = torch.cat((text[:, :1], visual, text[:, 1:]), dim=1)
    valid = torch.ones(visual.shape[:2], dtype=attention_mask.dtype, device=attention_mask.device)
    mask = torch.cat((attention_mask[:, :1], valid, attention_mask[:, 1:]), dim=1)
    output = vlm.llm_backbone(input_ids=None, attention_mask=mask, position_ids=None, past_key_values=None,
                              inputs_embeds=embeddings, labels=None, use_cache=True, output_attentions=None,
                              output_hidden_states=True, return_dict=True)
    return output.hidden_states[-1][:, -1, :]


def source_functions(core):
    vlm = core.vlm

    def prepare(image, instruction):
        ids = prepare_prompt(core, instruction)
        inputs = prepare_image(core, image)
        generation = vlm.generation_config
        mask = vlm._prepare_attention_mask_for_generation(ids, generation.pad_token_id, generation.eos_token_id)
        if ids.shape[0] != 1 or not bool(mask.all()):
            raise ValueError("CogACT Graph expects one unpadded language prompt")
        return ids, inputs, mask

    def resident(input_ids, pixel_values, attention_mask, initial_noise, cfg_scale=1.5, use_ddim=True,
                 num_ddim_steps=10):
        with torch.autocast("cuda", dtype=vlm.llm_backbone.half_precision_dtype,
                            enabled=vlm.enable_mixed_precision_training):
            cognition = camera_prefill(vlm, input_ids, pixel_values, attention_mask)
        return sample_actions(core, cognition, initial_noise, cfg_scale, use_ddim, num_ddim_steps)

    return prepare, resident


@contextmanager
def all_camera_prefill(core):
    from transformers.modeling_attn_mask_utils import AttentionMaskConverter

    ignore = AttentionMaskConverter._ignore_causal_mask_sdpa

    def no_padding(attention_mask, *args, **kwargs):
        return ignore(None, *args, **kwargs)

    with patch.object(AttentionMaskConverter, "_ignore_causal_mask_sdpa", staticmethod(no_padding)):
        yield


def decode(core, action):
    return decode_actions(core, action, "fractal20220817_data")[0]
