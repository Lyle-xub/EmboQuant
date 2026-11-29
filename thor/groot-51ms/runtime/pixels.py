"""Recompute two-camera GR00T input from live pixels; only fixed prompt tokens are reusable."""
import ctypes as ct
from pathlib import Path

import numpy as np
import torch

from native_models import groot_observation


class LivePixels:
    def __init__(self, policy, reference, queries, build):
        self.reference=reference
        self.processor=policy.processor
        self.tag=policy.embodiment_tag.value
        self.keys=self.processor.modality_configs[self.tag]["video"].modality_keys
        self.state_keys=self.processor.modality_configs[self.tag]["state"].modality_keys
        if self.processor.training or self.processor.exclude_state or len(self.keys)!=2:
            raise ValueError("Fast pixel adapter requires two deterministic inference views and live state")
        self.lib=ct.CDLL(str(build/"libpixels.so"))
        self.lib.r1_qwen_patches.argtypes=[ct.c_void_p]*4
        self.pixels=torch.empty((2,256,256,3),device="cuda",dtype=torch.uint8)
        self.out=torch.empty((512,1536),device="cuda",dtype=torch.bfloat16)
        self.lut=self.make_lut(policy)
        self.prompts={}
        self.proof=[]
        # Prompt tokens only depend on text and fixed grid. Every image and robot
        # state is still decoded, normalized and packed inside every timed replay.
        for query in queries:
            obs=groot_observation(query,policy.language_key)
            want=reference(policy,obs)
            text=query.instruction
            fixed=self.prompts.setdefault(text,(want["input_ids"].clone(),want["image_grid_thw"].clone()))
            if fixed[1].tolist()!=[[1,16,16],[1,16,16]]:
                raise ValueError("Unsupported Qwen camera grid")
            actual=self(policy,obs)
            matches={name:torch.equal(actual[name].cpu(),want[name].cpu()) for name in actual}
            self.proof.append(dict(query=query.id,bitwise=matches))
            if not all(matches.values()):
                raise ValueError(f"Raw-to-model GR00T input changed for {query.id}, {matches}")

    @staticmethod
    def make_lut(policy):
        image_processor=policy.processor.collator.processor.image_processor
        ramp=torch.arange(256,dtype=torch.uint8).view(1,1,256).expand(3,256,256).contiguous()
        original=image_processor(images=[ramp],return_tensors="pt")["pixel_values"].bfloat16()
        if list(original.shape)!=[256,1536]:
            raise ValueError("Unsupported Qwen patch shape")
        # Pick one copy of every code through the official row/merge permutation.
        lut=torch.empty((3,256),dtype=torch.bfloat16)
        for col in range(256):
            tile=(col//32)*4+(col%32)//16
            for channel in range(3):
                lut[channel,col]=original[tile,channel*512+(col%16)]
        return lut.cuda()

    def __call__(self, policy, observation):
        text=observation["language"][policy.language_key][0][0]
        images=[observation["video"][k] for k in self.keys]
        if text not in self.prompts or any(a.shape!=(1,1,256,256,3) or a.dtype!=np.uint8 for a in images):
            return self.reference(policy,observation)
        policy.check_observation(observation)
        step=policy._to_vla_step_data(policy._unbatch_observation(observation)[0])
        norm,_=self.processor.state_action_processor.apply(state=step.states,action=step.actions,embodiment_tag=self.tag)
        widths=[torch.from_numpy(norm[k]) for k in self.state_keys]
        state=torch.zeros((1,1,self.processor.max_state_dim),dtype=torch.get_default_dtype())
        unpadded=torch.cat(widths,dim=-1)
        state[0,:,:unpadded.shape[-1]]=unpadded
        # Keep the official OpenCV/Albumentations uint8 image geometry.
        cropped=np.stack([self.processor.eval_image_transform(image=a[0,0])["image"] for a in images])
        self.pixels.copy_(torch.from_numpy(cropped))
        rc=self.lib.r1_qwen_patches(self.pixels.data_ptr(),self.lut.data_ptr(),self.out.data_ptr(),
                                    torch.cuda.current_stream().cuda_stream)
        if rc:
            raise RuntimeError(f"GR00T raw-pixel patch kernel returned {rc}")
        ids,grid=self.prompts[text]
        return dict(input_ids=ids,image_grid_thw=grid,pixel_values=self.out,state=state.bfloat16())

