"""Batch-one CogACT-Base vision, language and deterministic DDIM dataflow."""
from types import SimpleNamespace

import numpy as np
import torch



class CogACTPipeline:
    """Run the frozen DiT-B with refreshed camera, instruction and action noise.

    A cache entry owns one allocator-aware CUDA Graph executable for the complete
    on-device action query. The route and prompt shape are part of its key.
    Recreate after changing weights, modules, bit plans or scheduler settings.
    """

    def __init__(self,core,depths,step_state=None):
        self.core=core
        self.vlm=core.vlm
        self.net=core.action_model.net
        self.depths=tuple(depths)
        if (core.training or len(depths)!=10 or len(self.net.blocks)!=12 or
                self.net.in_channels!=7 or core.future_action_window_size!=15):
            raise ValueError("Expected the inference CogACT-Base 16-row, 10-step policy")
        self.state=step_state if step_state is not None else SimpleNamespace(current=-1)
        scheduler=core.action_model.create_ddim(ddim_step=10)
        if scheduler.model_mean_type.name!="EPSILON" or scheduler.model_var_type.name not in ("FIXED_SMALL","FIXED_LARGE"):
            raise ValueError("Expected deterministic epsilon-prediction DDIM")
        device=next(self.net.parameters()).device
        self.steps=[]
        self.time_proof=[]
        for n,j in enumerate(reversed(range(10))):
            self.state.current=n
            mapped=torch.full((2,),int(scheduler.timestep_map[j]),device=device,dtype=torch.long)
            t=self.net.t_embedder(mapped)
            verify=self.net.t_embedder(mapped)
            if not torch.equal(t,verify):raise ValueError(("Nonrepeatable time projection",n))
            f=lambda arr:torch.tensor(float(arr[j]),device=device,dtype=torch.float32)
            alpha_prev=f(scheduler.alphas_cumprod_prev)
            self.steps.append((t.unsqueeze(1),f(scheduler.sqrt_recip_alphas_cumprod),f(scheduler.sqrt_recipm1_alphas_cumprod),
                               alpha_prev.sqrt(),(1-alpha_prev).sqrt()))
            self.time_proof.append(dict(step=n,bits=depths[n],scheduler_index=j,checkpoint_time=int(scheduler.timestep_map[j])))
        self.state.current=-1
        self.entries={}
        self.graph_stats=dict(captures=0,replays=0,nodes=[])

    def prepare(self,image,instruction):
        from transformers import LlamaTokenizerFast
        pb=self.vlm.get_prompt_builder()
        pb.add_turn(role="human",message=f"What action should the robot take to {instruction.lower()}?")
        tokenizer=self.vlm.llm_backbone.tokenizer
        if not isinstance(tokenizer,LlamaTokenizerFast):raise ValueError("Expected the Llama2 tokenizer")
        tokens=tokenizer(pb.get_prompt(),truncation=True,return_tensors="pt").input_ids
        tokens=torch.cat((tokens,tokens.new_tensor([[29871,2]])),dim=1).to(self.vlm.device)
        pixels=self.vlm.vision_backbone.image_transform(image)
        if not isinstance(pixels,dict):raise ValueError("Expected the DINO/SigLIP vision backbone")
        names=tuple(sorted(pixels))
        return names,tuple(pixels[k].unsqueeze(0).to(self.vlm.device) for k in names),tokens

    def condition(self,names,pixels,tokens):
        vlm=self.vlm
        with torch.autocast("cuda",dtype=vlm.llm_backbone.half_precision_dtype,enabled=vlm.enable_mixed_precision_training):
            visual=vlm.projector(vlm.vision_backbone(dict(zip(names,pixels))))
            words=vlm.llm_backbone.embed_input_ids(tokens)
            emb=torch.cat((words[:,:1],visual,words[:,1:]),dim=1)
            # A single unpadded example has exactly this causal mask. The last
            # token hidden state is the only consumed output of HF generate(1).
            llama=vlm.llm_backbone.llm.model
            output=llama(inputs_embeds=emb,use_cache=False,return_dict=True)
            return output.last_hidden_state[:,-1:,:]
