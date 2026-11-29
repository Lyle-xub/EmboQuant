"""Opt-in GPU pixel geometry for the original fixed CogACT CPU-camera entry point."""

import hashlib

import numpy as np
from PIL import Image
import torch

from .native import Pixels


class GPUFront:
    def __init__(self, original_front, library):
        self.front=original_front
        self.pixels=Pixels(library,original_front.table)
        for geometry in original_front.geometry:
            ops=geometry.transforms
            if (len(ops)!=2 or type(ops[0]).__name__!="Resize" or tuple(ops[0].size)!=(224,224)
                    or ops[0].interpolation.value!="bicubic" or ops[0].antialias is not True
                    or type(ops[1]).__name__!="CenterCrop" or tuple(ops[1].size)!=(224,224)):
                raise ValueError(f"Unsupported visual geometry for exact GPU resize: {geometry}")

    def __call__(self,rgb,instruction):
        if isinstance(rgb,Image.Image):
            eligible=rgb.mode=="RGB" and rgb.size==(256,256)
        else:
            eligible=isinstance(rgb,np.ndarray) and rgb.shape==(256,256,3) and rgb.dtype==np.uint8
        if not eligible:
            return self.front(Image.fromarray(rgb) if isinstance(rgb,np.ndarray) else rgb,instruction)
        # Use the existing prompt cache; frame values are always read from this call.
        if instruction!=self.front.prompt:
            builder=self.front.pipe.vlm.get_prompt_builder()
            builder.add_turn(role="human",message=f"What action should the robot take to {instruction.lower()}?")
            tokenizer=self.front.pipe.vlm.llm_backbone.tokenizer
            ids=tokenizer(builder.get_prompt(),truncation=True,return_tensors="pt").input_ids
            self.front.ids=torch.cat((ids,ids.new_tensor([[29871,2]])),dim=1).to(self.pixels.device)
            self.front.prompt=instruction
        return ("dino","siglip"),self.pixels(rgb),self.front.ids

    @torch.inference_mode()
    def qualify(self,queries):
        probes=[(q.id,q.front,q.instruction) for q in queries]
        changed=queries[0].front.copy()
        changed[32:96,64:112]=255-changed[32:96,64:112]
        probes.append(("changed_pixels_and_prompt",changed,"move the block to the left"))
        out=[]
        for label,frame,prompt in probes:
            expected,images,ids=self.front.original(Image.fromarray(frame),prompt)
            names,tensors,tokens=self(frame,prompt)
            if expected!=names or not torch.equal(ids,tokens):
                raise ValueError(f"Prompt or tower order changed for {label}")
            for ref,got in zip(images,tensors,strict=True):
                if ref.shape!=(1,3,224,224) or not torch.equal(ref.view(torch.int32),got.view(torch.int32)):
                    raise ValueError(f"Full-frame GPU preprocessing differs for {label}")
            out.append({"query":label,"source_sha256":hashlib.sha256(frame.tobytes()).hexdigest(),
                        "tokens":ids.numel(),"tower_float32_bit_differences":0})
        return {"input":"fresh CPU RGB, 256×256", "tower_shapes":[[1,3,224,224]]*2,
                "visual_patches":256,"records":out}
