"""GR00T model binding for a full four-step flow-matching query."""
import torch
from torch.nn import functional as F


def session_class():
    from flash_rt.models.groot_n17.slice_pipeline import GrootSlicePipeline

    class ActionSession(GrootSlicePipeline):
        def prepare_dynamic(self):
            self.precision="mixed"
            self._table={step:self.conditioning(step) for step in range(4)}
            self.live_actions=torch.empty_like(self.raw_noise)
            self.encoded_state=torch.empty_like(self.dit[:1])
            self.denoise_width=list(self.plan["action_head.model.transformer_blocks.0.attn1.to_q"])
            if self.denoise_width!=[8,4,4,8]:
                raise ValueError("Unexpected GR00T conditioning plan")

        def prefix(self):
            self.step=0
            self.backbone()
            state=self.linear("action_head.state_encoder.layer2",
                              F.relu(self.linear("action_head.state_encoder.layer1",self.state)))
            self.encoded_state.copy_(state)
            self.live_actions.copy_(self.raw_noise)

        def denoise(self,step):
            self.step=step
            features=self.linear("action_head.action_encoder.W1",self.live_actions)
            features=self.linear("action_head.action_encoder.W2",torch.cat((features,self.tau[step]),-1))
            features=self.linear("action_head.action_encoder.W3",F.silu(features))
            self.dit[:1].copy_(self.encoded_state)
            self.dit[1:].copy_(features+self.front._ah_pos_embed_w[:40])
            pairs,_=self._table[step]
            weights=self.ops["dit_forward"][1]["weights"]
            weights["scale_msa"]=[first.data_ptr() for first,_ in pairs]
            weights["shift_msa"]=[second.data_ptr() for _,second in pairs]
            self.run_op("dit_forward")
            shift,scale=self._table[step][1]
            mod=F.layer_norm(self.dit,(1536,),eps=1e-5)*(1+scale)+shift
            h=self.linear("action_head.model.proj_out_2",mod)[1:]
            h=self.linear("action_head.action_decoder.layer2",F.relu(self.linear("action_head.action_decoder.layer1",h)))
            self.live_actions.add_(h*.25)

    return ActionSession
