"""Cache exact CogACT token IDs while preparing every camera observation."""

from collections import OrderedDict
import os

import torch


def install_prompt_tokens(engine_class):
    original_prepare = engine_class.prepare
    engine_class.qmq_prompt_tokens_enabled = os.environ.get("QMQ_COGACT_PROMPT_TOKENS") == "1"

    def prepare(self, image, instruction):
        if not self.qmq_prompt_tokens_enabled:
            return original_prepare(self, image, instruction)

        from transformers import LlamaTokenizerFast

        builder = self.vlm.get_prompt_builder()
        builder.add_turn(role="human", message=f"What action should the robot take to {instruction.lower()}?")
        prompt = builder.get_prompt()
        tokenizer = self.vlm.llm_backbone.tokenizer
        if not isinstance(tokenizer, LlamaTokenizerFast):
            raise ValueError("Expected the Llama2 tokenizer")

        device = self.vlm.device
        identity = (tokenizer, device, tokenizer.model_max_length, tokenizer.truncation_side)
        if getattr(self, "qmq_prompt_token_identity", None) != identity:
            self.qmq_prompt_token_identity = identity
            self.qmq_prompt_tokens = OrderedDict()
        tokens = self.qmq_prompt_tokens.get(prompt)
        if tokens is None:
            ids = tokenizer(prompt, truncation=True, return_tensors="pt").input_ids
            tokens = torch.cat((ids, ids.new_tensor([[29871, 2]])), dim=1).to(device)
            self.qmq_prompt_tokens[prompt] = tokens
            if len(self.qmq_prompt_tokens) > 16:
                self.qmq_prompt_tokens.popitem(last=False)
        self.qmq_prompt_tokens.move_to_end(prompt)

        pixels = self.vlm.vision_backbone.image_transform(image)
        if not isinstance(pixels, dict):
            raise ValueError("Expected the DINO/SigLIP vision backbone")
        names = tuple(sorted(pixels))
        return names, tuple(pixels[key].unsqueeze(0).to(device) for key in names), tokens

    engine_class.prepare = prepare
