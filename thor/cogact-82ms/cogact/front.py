"""Exact pixel normalization lookup and content-keyed prompt cache."""
import ctypes as ct
import hashlib

import numpy as np
from PIL import Image
import torch
from torchvision.transforms import Compose


class Front:
    def __init__(self,pipe,lib):
        self.original=pipe.prepare
        image=pipe.vlm.vision_backbone.image_transform
        transforms=(image.dino_image_transform.transforms,image.siglip_image_transform.transforms)
        sample=Image.fromarray(np.broadcast_to(np.arange(256,dtype=np.uint8)[None,:,None],(1,256,3)).copy())
        self.geometry=[]
        tables=[]
        for sequence in transforms:
            index=next(i for i,op in enumerate(sequence) if type(op).__name__=="ToTensor")
            before,after=sequence[:index],sequence[index:]
            if any(type(op).__name__ not in ("ToTensor","Normalize") for op in after):
                raise ValueError("Unknown CogACT pixel intensity operation")
            self.geometry.append(Compose(before))
            table=Compose(after)(sample).squeeze(1)
            if table.shape!=(3,256) or table.dtype!=torch.float32:
                raise ValueError("Unexpected CogACT float32 per-channel normalization table")
            tables.append(table)
        self.share_geometry=repr(self.geometry[0])==repr(self.geometry[1])
        self.table=torch.stack(tables).contiguous().cuda()
        self.prompt=None
        self.ids=None
        self.pipe=pipe
        self.call=ct.CDLL(str(lib)).cogact_rgb
        self.call.argtypes=[ct.c_void_p]*4+[ct.c_int,ct.c_void_p]
        self.call.restype=ct.c_int

    def __call__(self,image,instruction):
        if instruction!=self.prompt:
            builder=self.pipe.vlm.get_prompt_builder()
            builder.add_turn(role="human",message=f"What action should the robot take to {instruction.lower()}?")
            tokenizer=self.pipe.vlm.llm_backbone.tokenizer
            ids=tokenizer(builder.get_prompt(),truncation=True,return_tensors="pt").input_ids
            self.ids=torch.cat((ids,ids.new_tensor([[29871,2]])),dim=1).cuda()
            self.prompt=instruction
        first=torch.from_numpy(np.array(self.geometry[0](image),dtype=np.uint8,copy=True)).cuda()
        second=first if self.share_geometry else torch.from_numpy(np.array(self.geometry[1](image),dtype=np.uint8,copy=True)).cuda()
        if first.shape!=(224,224,3) or second.shape!=first.shape:
            raise ValueError("Expected full-frame 224×224 RGB for both CogACT towers")
        norm=torch.empty((2,1,3,224,224),device=first.device,dtype=torch.float32)
        code=self.call(first.data_ptr(),second.data_ptr(),self.table.data_ptr(),norm.data_ptr(),224*224,
                       torch.cuda.current_stream().cuda_stream)
        if code:
            raise RuntimeError(f"CogACT pixel normalization CUDA error {code}")
        return ("dino","siglip"),tuple(norm.unbind(0)),self.ids

    def qualify(self,queries):
        records=[]
        probes=[(q.id,q.front,q.instruction) for q in queries]
        changed=queries[0].front.copy()
        changed[32:96,64:112,:]=255-changed[32:96,64:112,:]
        probes.append(("synthetic_changed_rgb_and_prompt",changed,"move the block to the left"))
        for label,rgb,prompt in probes:
            image=Image.fromarray(rgb)
            names,images,tokens=self.original(image,prompt)
            candidate,pixels,ids=self(image,prompt)
            if candidate!=names or not torch.equal(tokens,ids) or not all(
                    torch.equal(a.view(torch.int32),b.view(torch.int32)) for a,b in zip(images,pixels,strict=True)):
                raise ValueError(f"Optimized full-resolution CogACT frontend differs for {label}")
            records.append(dict(query=label,tokens=ids.numel(),rgb_bytes_per_full_frame=rgb.nbytes,
                                normalization_elements=sum(a.numel() for a in images)))
        return dict(geometries=list(map(str,self.geometry)),share_identical_geometry=self.share_geometry,
                    table_sha256=hashlib.sha256(self.table.cpu().numpy().tobytes()).hexdigest(),exact=records)
