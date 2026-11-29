"""GR00T processor inputs and Thor FlashAttention pointer ABI."""
from types import ModuleType
import sys
import torch


class PointerTensor:
    def __init__(self, address, shape, strides):
        self.__cuda_array_interface__ = {
            "data": (address, False), "shape": shape, "strides": (*[2 * v for v in strides], 2),
            "typestr": "<f2", "version": 3,
        }

def install_fa2(flash_rt):
    """Implement the West FP16 pointer ABI with Thor's resident FA2 kernel."""
    import flash_attn_2_cuda

    def fwd_fp16(*, Q, K, V, O, batch, seqlen_q, seqlen_k, num_heads_q, num_heads_kv, head_dim,
                 q_strides, k_strides, v_strides, o_strides, softmax_scale, stream, **scratch):
        if stream != torch.cuda.current_stream().cuda_stream:
            raise ValueError("GR00T FA2 received an unexpected CUDA stream")
        query_shape = (batch, seqlen_q, num_heads_q, head_dim)
        kv_shape = (batch, seqlen_k, num_heads_kv, head_dim)
        spec = ((Q, query_shape, q_strides), (K, kv_shape, k_strides),
                (V, kv_shape, v_strides), (O, query_shape, o_strides))
        q, k, v, out = (torch.as_tensor(PointerTensor(*item), device="cuda") for item in spec)
        if out.data_ptr() != O:
            raise ValueError("GR00T FA2 output lost preallocated pointer ownership")
        result = flash_attn_2_cuda.fwd(q, k, v, out, None, 0., softmax_scale, False, -1, -1, 0., False, None)
        if result[0].data_ptr() != O:
            raise ValueError("Thor FA2 did not write the preallocated GR00T output")

    adapter = ModuleType("flash_rt.flash_rt_fa2")
    adapter.fwd_fp16 = fwd_fp16
    flash_rt.flash_rt_fa2 = adapter
    sys.modules[adapter.__name__] = adapter


def host_tensor(policy, observation):
    from gr00t.policy.gr00t_policy import MessageType, _rec_to_dtype

    policy.check_observation(observation)
    single = policy._unbatch_observation(observation)[0]
    step = policy._to_vla_step_data(single)
    item = policy.processor([{"type": MessageType.EPISODE_STEP.value, "content": step}])
    return _rec_to_dtype(policy.collate_fn([item]), dtype=torch.bfloat16)["inputs"]


def prepare_aux(policy, observation):
    """Initialize static grid, positional embeddings and prompt from the checkpoint."""
    prep = host_tensor(policy, observation)
    qwen = policy.model.backbone.model.model
    visual = qwen.visual
    backbone, action = policy.model.prepare_input(dict(prep))
    if "pixel_values_videos" in backbone or backbone["image_grid_thw"].shape!=(2,3):
        raise ValueError("GR00T requires two still-camera views")
    if not backbone["attention_mask"].all():
        raise ValueError("The routed backbone requires unpadded tokens")
    grid = backbone["image_grid_thw"]
    ids = backbone["input_ids"]
    patches = []
    def first_patch(_module, args, kwargs):
        patches.append(args[0] if args else kwargs["hidden_states"])
    hook = visual.blocks[0].register_forward_pre_hook(first_patch, with_kwargs=True)
    try:
        image_embeds, _ = qwen.get_image_features(backbone["pixel_values"], grid)
    finally:
        hook.remove()
    if len(patches)!=1 or tuple(action["state"].shape)!=(1,1,132):
        raise ValueError("Unexpected native GR00T patch/state geometry")
    embeds = qwen.get_input_embeddings()(ids)
    image_embeds = torch.cat(image_embeds,dim=0).to(embeds)
    mask,_ = qwen.get_placeholder_mask(ids,inputs_embeds=embeds,image_features=image_embeds)
    embeds = embeds.masked_scatter(mask,image_embeds)
    pos,_ = qwen.get_rope_index(ids,grid,None,attention_mask=backbone["attention_mask"])
    cos,sin = qwen.language_model.rotary_emb(embeds,pos)
    tensors = dict(input_ids=ids,llm_input_embeds=embeds,pixel_features=patches[0],grid_thw=grid,
                   visual_pos_masks=mask[...,0],rope_cos=cos,rope_sin=sin,pixel_values=prep["pixel_values"],
                   interpolated_pos=visual.fast_pos_embed_interpolate(grid),state_normalized=action["state"])
    result = {key:value.detach().cpu().clone() for key,value in tensors.items()}
    result["metadata"] = {"instruction":observation["language"][policy.language_key][0][0]}
    return result
