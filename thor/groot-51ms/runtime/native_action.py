from collections import defaultdict
from dataclasses import dataclass
import re
import torch

WIDTHS = (2, 4, 6, 8)


LAYERS, D, H, M = 32, 1536, 6144, 41


HEADS, HD = 32, 48


SOURCE = "action_head.model.transformer_blocks"


PARTS = {"attn1.to_q":"q", "attn1.to_k":"k", "attn1.to_v":"v", "attn1.to_out.0":"o",
         "ff.net.0.proj":"up", "ff.net.2":"down"}


PROJECTION = re.compile(rf"^{re.escape(SOURCE)}\.(\d+)\.(.+)$")


def check(status, description):
    if status:
        raise RuntimeError(f"Native GR00T {description} returned {status}")


@dataclass(frozen=True)
class Packed:
    data: torch.Tensor
    scale: torch.Tensor

    @property
    def bytes(self):
        return self.data.nbytes + self.scale.nbytes

    def pointers(self):
        return self.data.data_ptr(), self.scale.data_ptr()


@dataclass(frozen=True)
class ActionProjection:
    """A captured native action operand, not an A16 bank fallback."""
    name: str

    def launch_into(self, *_args):
        raise RuntimeError(f"Packed A16 unexpectedly reached native action operand {self.name}")


def act(fp4, rows, cols):
    return Packed(torch.empty((rows,cols//2),dtype=torch.uint8,device="cuda"),
                  torch.zeros(fp4.sfa_size_bytes(rows,cols,False),dtype=torch.uint8,device="cuda"))


class NativeActionFactory:

    def pack(self, weights, stream):
        n,k = weights.shape
        packed = Packed(torch.empty((n,k//2),dtype=torch.uint8,device="cuda"),
                        torch.zeros(self.fp4.sfa_size_bytes(n,k,True),dtype=torch.uint8,device="cuda"))
        check(self.fp4.quantize_fp4_dynamic_sfa_mse_fp16(weights.data_ptr(),*packed.pointers(),n,k,True,stream),
              "offline E2M1/UE4M3 weight preparation")
        return packed


class DITAttention:
    """BF16 FA2 on real GR00T heads, consuming the strided native QKV directly."""
    def __init__(self, context_rows):
        import flash_attn_2_cuda

        self.fa = flash_attn_2_cuda
        self.qkv = torch.empty((1,M,3,HEADS,HD),dtype=torch.bfloat16,device="cuda")
        self.self_triplet = tuple(self.qkv[:,:,i] for i in range(3))
        self.self_output = torch.empty((1,M,HEADS,HD),dtype=torch.bfloat16,device="cuda")
        self.cross_q = torch.empty_like(self.self_output)
        self.cross_output = torch.empty_like(self.self_output)
        self.cross_k = [torch.empty((1,context_rows[j%2],HEADS,HD),dtype=torch.bfloat16,device="cuda")
                         for j in range(LAYERS//2)]
        self.cross_v = [torch.empty_like(k) for k in self.cross_k]

    def tensors(self, site, j):
        if site=="dit_self":
            return *self.self_triplet, self.self_output
        if site=="dit_cross":
            return self.cross_q,self.cross_k[j],self.cross_v[j],self.cross_output
        raise ValueError(f"Unrecognized native GR00T action attention site {site}")

    def get_slot_ptrs(self, site, layer_idx):
        return dict(zip(("Q","K","V","O"),(x.data_ptr() for x in self.tensors(site,layer_idx)),strict=True))

    def run(self, site, layer_idx, q_seq, *, kv_seq=None, stream=0):
        q,k,v,out = self.tensors(site,layer_idx)
        if q_seq!=M or kv_seq!=k.shape[1] or stream!=torch.cuda.current_stream().cuda_stream:
            raise ValueError("GR00T routed DiT attention changed shape or stream")
        result = self.fa.fwd(q,k,v,out,None,0.,HD**-0.5,False,-1,-1,0.,False,None)
        if result[0].data_ptr()!=out.data_ptr():
            raise ValueError("BF16 FA2 did not use its fixed action output allocation")
        return out.data_ptr()


class NativeAction:
    def __init__(self,runtime,fp4,banks,operands,cross_cache=None):
        from flash_rt import flash_rt_kernels
        from flash_rt.models.groot_n17 import pipeline_thor

        self.rt,self.fp4,self.fvk,self.dit = runtime,fp4,flash_rt_kernels,pipeline_thor.dit_forward
        self.banks,self.operands = banks,operands
        self.cross_cache = cross_cache
        self.runtime_bias = {}
        self.bias_keep = []
        self.scales = []
        if tuple(runtime.dit.shape)!=(M,D) or runtime.dit.dtype!=torch.float16:
            raise ValueError("Expected West's FP16 41-row DiT around the native action stage")
        for name,(layer,role,n,_) in self.operands.items():
            bias = runtime.tensor(name+".bias").to(device="cuda",dtype=torch.float16).bfloat16().contiguous()
            if bias.shape!=(n,):
                raise ValueError(f"Invalid native GR00T bias at {name}")
            self.runtime_bias[layer,role] = bias
        for j in range(1,LAYERS,2):
            self.bias_keep.append(torch.cat([self.runtime_bias[j,part] for part in ("q","k","v")]))
        for step in range(4):
            pairs,_ = runtime._table[step]
            if len(pairs)!=LAYERS:
                raise ValueError("Missing routed GR00T AdaLN table")
            self.scales.append([(a.bfloat16().contiguous(),b.bfloat16().contiguous()) for a,b in pairs])
        self.args = {bits:[self.build_weight_dict(bits,step) for step in range(4)] for bits in WIDTHS}
        self.h = torch.empty_like(runtime.dit,dtype=torch.bfloat16)
        self.xn = act(fp4,M,D)
        self.oa = act(fp4,M,D)
        self.hd = act(fp4,M,H)
        self.context_index = (runtime.language.contiguous(),runtime.visual.contiguous())
        self.context_rows = tuple(x.numel() for x in self.context_index)
        self.attn = DITAttention(self.context_rows)
        self.context = torch.empty((runtime.S,2048),dtype=torch.bfloat16,device="cuda")
        self.context_values = [torch.empty((m,2048),dtype=torch.bfloat16,device="cuda") for m in self.context_rows]
        self.context_act = [act(fp4,m,2048) for m in self.context_rows]
        self.dims = dict(Sa=M,D=D,FF=H,Skv_text=self.context_rows[0],Skv_image=self.context_rows[1])
        self.buffers = dict(h=self.h.data_ptr(),xn=0,o_proj_out=0,ff_proj_out=0,
                            xn_fp4=self.xn.data.data_ptr(),xn_sfa=self.xn.scale.data_ptr(),
                            octx_fp4=self.oa.data.data_ptr(),octx_sfa=self.oa.scale.data_ptr(),
                            hid_fp4=self.hd.data.data_ptr(),hid_sfa=self.hd.scale.data_ptr(),
                            qkv_buf=self.attn.qkv.data_ptr(),qkv_strided=True)
        self.entries = defaultdict(int)
        self.install()


    def build_weight_dict(self,bits,step):
        banks = self.banks[bits]
        weights = dict(scale_msa=[pair[0].data_ptr() for pair in self.scales[step]],
                       shift_msa=[pair[1].data_ptr() for pair in self.scales[step]],
                       qkv_b_fp4=[bias.data_ptr() for bias in self.bias_keep])
        for key, part in (("q","q"),("o","o"),("ff_proj","up"),("ff_down","down")):
            weights[f"{key}_b"] = [self.runtime_bias[j,part].data_ptr() for j in range(LAYERS)]
        for key,part,layers in (("qkv","qkv",range(1,LAYERS,2)),("q","q",range(0,LAYERS,2)),
             ("o","o",range(LAYERS)),("ff_proj","up",range(LAYERS)),("ff_down","down",range(LAYERS))):
            weights[f"{key}_w_fp4"] = [banks[j,part].data.data_ptr() for j in layers]
            weights[f"{key}_sfb"] = [banks[j,part].scale.data_ptr() for j in layers]
        return weights

    def choice(self):
        width = self.rt.active_width
        if width not in WIDTHS:
            raise ValueError("Native GR00T DiT must receive the selected physical width")
        return width,torch.cuda.current_stream().cuda_stream

    def stage_receipt(self,cross):
        if self.rt.trace is not None:
            for name,(layer,part,n,k) in self.operands.items():
                is_kv = layer%2==0 and part in ("k","v")
                if is_kv==cross:
                    self.rt.trace.append(dict(key=name,name=name,n=n,k=k,bits=self.rt.active_width,
                        rows=self.context_rows[(layer//2)%2] if is_kv else M,
                        backend="native_nvfp4_cross" if cross else "native_nvfp4_dit"))

    def cross(self):
        width,stream = self.choice()
        if self.cross_cache is not None and self.rt.route_capture is not None:
            return self.cross_cache.conditional(width,self.rt.step,lambda:self.cross_body(width,stream))
        return self.cross_body(width,stream)

    def cross_body(self,width,stream):
        self.fvk.cast_fp16_to_bf16(self.rt.feat.data_ptr(),self.context.data_ptr(),self.rt.S*2048,stream)
        for i,(indices,features,source) in enumerate(zip(self.context_index,self.context_values,self.context_act,strict=True)):
            rows = self.context_rows[i]
            self.fvk.embedding_lookup_bf16(indices.data_ptr(),self.context.data_ptr(),features.data_ptr(),rows,2048,stream)
            check(self.fp4.quantize_fp4_dynamic_sfa_bf16_vec(features.data_ptr(),*source.pointers(),rows,2048,False,stream),
                  "context activation pack")
        for j,(kp,vp) in enumerate(zip(self.attn.cross_k,self.attn.cross_v,strict=True)):
            source = self.context_act[j%2]
            for role,out in (("k",kp),("v",vp)):
                weight = self.banks[width][j*2,role]
                check(self.fp4.cutlass_fp4_gemm_bias_bf16(*source.pointers(),*weight.pointers(),
                    self.runtime_bias[j*2,role].data_ptr(),out.data_ptr(),self.context_rows[j%2],D,2048,stream),
                    "selected-width cross-K/V")
        self.stage_receipt(True)

    def forward(self,*,stream=0,**_west_ops):
        width,actual = self.choice()
        if stream!=actual or not 0<=self.rt.step<4:
            raise ValueError("Unexpected native GR00T action step or stream")
        self.fvk.cast_fp16_to_bf16(self.rt.dit.data_ptr(),self.h.data_ptr(),M*D,stream)
        self.dit(gemm=self.rt.native,fvk=self.fvk,bufs=self.buffers,weights=self.args[width][self.rt.step],
                 dims=self.dims,attn=self.attn,stream=stream,fvk_fp4=self.fp4)
        self.fvk.cast_bf16_to_fp16(self.h.data_ptr(),self.rt.dit.data_ptr(),M*D,stream)
        self.entries[width] += 1
        self.stage_receipt(False)

    def install(self):
        rt = self.rt
        if any(type(rt.banks[name][1][1]) is not ActionProjection for name in self.operands):
            raise ValueError("Native action installation must replace, rather than retain, A16 banks")
        _, arguments = rt.ops["dit_forward"]
        rt.ops["dit_forward"] = self.forward,arguments
        rt.cross = self.cross
        if self.cross_cache is not None and getattr(rt,"cross_cache",None) is not self.cross_cache:
            prefix = rt.prefix

            def reset_and_prefix():
                self.cross_cache.reset()
                return prefix()

            rt.prefix = reset_and_prefix
