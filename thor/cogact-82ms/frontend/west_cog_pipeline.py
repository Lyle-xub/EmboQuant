"""Batch-one CogACT-Base vision, language and deterministic DDIM dataflow."""
from types import SimpleNamespace

import numpy as np
import torch

from flash_rt.core.interop_graph import StageGraph


class CogACTPipeline:
    """Run the frozen DiT-B with refreshed camera, instruction and action noise.

    A cache entry owns one allocator-aware FlashRT executable for the complete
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

    def compute(self,names,pixels,tokens,noise,skipped):
        self.state.current=-1
        z=self.condition(names,pixels,tokens).to(dtype=self.net.positional_embedding.dtype)
        conditions=torch.cat((z,self.net.z_embedder.uncondition.unsqueeze(0)),dim=0)
        cond_by_width={}
        saved=None
        x=noise
        for n,(t,ra,rb,ca,cb) in enumerate(self.steps):
            self.state.current=n
            bits=self.depths[n]
            if bits not in cond_by_width:
                cond_by_width[bits]=self.net.z_embedder(conditions,False)
            xa=self.net.x_embedder(torch.cat((x,x),dim=0))
            h=torch.cat((t+cond_by_width[bits],xa),dim=1)+self.net.positional_embedding
            if n in skipped:
                if saved is None:raise ValueError("Step reuse lacks a computed source")
                h=h+saved;saved=None
            else:
                initial=h
                for block in self.net.blocks:h=block(h)
                saved=h-initial if n+1 in skipped else None
            eps=self.net.final_layer(h)[:,1:,:7]
            guided=eps[1:]+1.5*(eps[:1]-eps[1:])
            x0=ra*x-rb*guided
            rederived=(ra*x-x0)/rb
            x=x0*ca+cb*rederived
        return x

    def device(self,names,pixels,tokens,noise,mode,skipped=()):
        skipped=frozenset(skipped)
        if any(n<=0 or n>=9 or n-1 in skipped or self.depths[n]!=self.depths[n-1] for n in skipped):
            raise ValueError("Unqualified step reuse")
        if noise.shape!=(1,16,7):raise ValueError("Expected one full 16-row initial noise")
        values=(*pixels,tokens,noise)
        graph_key=(names,tuple((tuple(v.shape),v.dtype,v.device) for v in values),skipped,torch.cuda.current_stream().cuda_stream)
        if mode=="eager":return self.compute(names,pixels,tokens,noise,skipped)
        if mode!="graph":raise ValueError(mode)
        if graph_key not in self.entries:
            stream=torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                static=tuple(x.clone() for x in values)
                def calculate():return self.compute(names,static[:-2],static[-2],static[-1],skipped)
                calculate();calculate()
            torch.cuda.current_stream().wait_stream(stream)
            graph=StageGraph(self.graph_stats)
            with torch.cuda.graph(graph,stream=stream):out=calculate()
            stream.synchronize()
            self.entries[graph_key]=(graph,static,out)
        graph,static,out=self.entries[graph_key]
        for dst,src in zip(static,values):dst.copy_(src)
        graph.replay()
        return out

    def predict(self,image,instruction,noise,mode,skipped=(),unnorm_key="fractal20220817_data"):
        names,pixels,tokens=self.prepare(image,instruction)
        normal=self.device(names,pixels,tokens,noise,mode,skipped)[0].float().cpu().numpy().clip(-1,1)
        normal[:,6]=np.where(normal[:,6]<.5,0,1)
        stats=self.core.get_action_stats(unnorm_key)
        low,high=np.asarray(stats["q01"]),np.asarray(stats["q99"])
        return np.where(stats.get("mask",np.ones_like(low,dtype=bool)),.5*(normal+1)*(high-low)+low,normal)
