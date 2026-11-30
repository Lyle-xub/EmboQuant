# SPDX-License-Identifier: Apache-2.0
"""Graph-safe PI0.5 stages adapted from the Physical Intelligence OpenPI PyTorch model."""

import math

import torch
from torch import Tensor

from openpi.models_pytorch.pi0_pytorch import make_att_2d_masks

@torch.no_grad()
def sample_actions(self, device, observation, noise=None, num_steps=10) -> Tensor:
    """Do a full inference forward and compute the action (batch_size x num_steps x num_motors)"""
    bsize = observation.state.shape[0]
    if noise is None:
        actions_shape = (bsize, self.config.action_horizon, self.config.action_dim)
        noise = self.sample_noise(actions_shape, device)

    images, img_masks, lang_tokens, lang_masks, state = self._preprocess_observation(observation, train=False)

    prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(images, img_masks, lang_tokens, lang_masks)
    prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
    prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1

    # Compute image and language key value cache
    prefix_att_2d_masks_4d = self._prepare_attention_masks_4d(prefix_att_2d_masks)
    self.paligemma_with_expert.paligemma.language_model.config._attn_implementation = "eager"  # noqa: SLF001

    _, past_key_values = self.paligemma_with_expert.forward(
        attention_mask=prefix_att_2d_masks_4d,
        position_ids=prefix_position_ids,
        past_key_values=None,
        inputs_embeds=[prefix_embs, None],
        use_cache=True,
    )

    dt = -1.0 / num_steps
    dt = torch.full((), dt, dtype=torch.float32, device=device)

    x_t = noise
    time = torch.ones((), dtype=torch.float32, device=device)
    for _ in range(num_steps):
        expanded_time = time.expand(bsize)
        v_t = self.denoise_step(
            state,
            prefix_pad_masks,
            past_key_values,
            x_t,
            expanded_time,
        )

        # Euler step - use new tensor assignment instead of in-place operation
        x_t = x_t + dt * v_t
        time += dt
    return x_t


def embed_prefix(
    self, images, img_masks, lang_tokens, lang_masks
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Embed images with SigLIP and language tokens with embedding layer to prepare
    for PaliGemma transformer processing.
    """
    embs = []
    pad_masks = []
    att_masks = []

    # Process images
    for img, img_mask in zip(images, img_masks, strict=True):

        def image_embed_func(img):
            return self.paligemma_with_expert.embed_image(img)

        img_emb = self._apply_checkpoint(image_embed_func, img)

        bsize, num_img_embs = img_emb.shape[:2]

        embs.append(img_emb)
        pad_masks.append(img_mask[:, None].expand(bsize, num_img_embs))

        # Create attention masks so that image tokens attend to each other
        att_masks += [0] * num_img_embs

    # Process language tokens
    def lang_embed_func(lang_tokens):
        lang_emb = self.paligemma_with_expert.embed_language_tokens(lang_tokens)
        lang_emb_dim = lang_emb.shape[-1]
        return lang_emb * math.sqrt(lang_emb_dim)

    lang_emb = self._apply_checkpoint(lang_embed_func, lang_tokens)

    embs.append(lang_emb)
    pad_masks.append(lang_masks)

    # full attention between image and language inputs
    num_lang_embs = lang_emb.shape[1]
    att_masks += [0] * num_lang_embs

    embs = torch.cat(embs, dim=1)
    pad_masks = torch.cat(pad_masks, dim=1)
    att_masks = torch.zeros(len(att_masks), dtype=torch.bool, device=pad_masks.device)

    # Get batch size from the first dimension of the concatenated tensors
    bsize = pad_masks.shape[0]
    att_masks = att_masks[None, :].expand(bsize, len(att_masks))

    return embs, pad_masks, att_masks
