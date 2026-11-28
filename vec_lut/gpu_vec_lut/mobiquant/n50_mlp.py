"""P7 opt-in Gate/Up LUT sharing and exact FP32 MLP (no automatic dispatch)."""
import torch
from .. import _nvrtc
from .packed import MoBiPackedWeights,tensor_check
from .official_structured import OfficialStructuredWeights
from .n50_fast import PreparedBinary8V2

def interleave_gate_up(gate,up):
    if not isinstance(gate,OfficialStructuredWeights) or not isinstance(up,OfficialStructuredWeights):raise ValueError('Two verified official structures required')
    g,u=gate.packed,up.packed
    if (g.M,g.K,g.E,g.QG,g.device)!=(u.M,u.K,u.E,u.QG,u.device):raise ValueError('Gate/Up dimensions/device differ')
    codes=torch.stack((g.codes,u.codes),-1).reshape(g.E,g.T,2*g.M)
    scales=torch.stack((g.scales,u.scales),2).reshape(g.E,2*g.M,g.B)
    offsets=torch.stack((g.offsets,u.offsets),2).reshape(g.E,2*g.M,g.B)
    bias=None
    if g.bias is not None or u.bias is not None:
        gb=g.bias if g.bias is not None else torch.zeros(g.M,device=g.device)
        ub=u.bias if u.bias is not None else torch.zeros(u.M,device=u.device)
        bias=torch.stack((gb,ub),-1).reshape(-1)
    meta=dict(g.metadata,joint_gate_up=True)
    p=MoBiPackedWeights(codes,scales,offsets,g.K,2*g.M,g.E,g.g,g.QG,bias,metadata=meta)
    z=torch.stack((gate.z0,up.z0),-1).reshape(g.B,2*g.M)
    return OfficialStructuredWeights(p,p.scales[0].T.contiguous(),z)

def gate_up_epilogue(pair,bf16_boundary=False,strict_tanh=False):
    if pair.ndim!=2 or pair.shape[1]%2:raise ValueError('Interleaved [N,2M] required')
    n,twom=pair.shape;tensor_check(pair,(n,twom),torch.float32,name='Gate/Up pair')
    h=torch.empty((n,twom//2),device=pair.device,dtype=torch.float32)
    source='mobiquant/n50_gate_up_epilogue_strict.cu' if strict_tanh else 'mobiquant/n50_gate_up_epilogue.cu'
    _nvrtc.launch(source,'amv_gate_up_epilogue',[pair,h],[h.numel(),int(bf16_boundary)],((h.numel()+255)//256,1,1),device=pair.device,threads=256)
    return h

class PreparedGateUpLUT:
    def __init__(self,x,gate,up,*,bf16_boundary=False,warps=4,token_reuse=2,m_tile=256,split_k=16,interleaved=False,strict_tanh=False):
        self.originals=(gate,up);self.structure=interleave_gate_up(gate,up)
        self.bf16_boundary=bf16_boundary;self.strict_tanh=strict_tanh
        self.fn=PreparedBinary8V2(x,self.structure,backend='cta_interleaved' if interleaved else 'cta_shared',official=True,prefetch=-1,
                                 warps=warps,token_reuse=token_reuse,m_tile=m_tile,split_k=split_k)
        self.fn.source='mobiquant/n50_gate_up_interleaved.cu' if interleaved else 'mobiquant/n50_gate_up_lut.cu';self.fn.name='amv_gate_up_lut'
        self.fn.resources=_nvrtc.resources(self.fn.source,self.fn.name,x.device,self.fn.definitions,self.fn.shared,warps*32)
        self.resources=self.fn.resources;self.workspace_bytes=self.fn.workspace_bytes
    def raw(self,x,depth):return self.fn(x,depth)
    def __call__(self,x,depth):return gate_up_epilogue(self.raw(x,depth),self.bf16_boundary,self.strict_tanh)

class PreparedV2MLP:
    """The input/output FP32 contract is separate from optional BF16 boundaries."""
    def __init__(self,x,gate,up,down,*,bf16_boundary=False,joint_config=None,down_backend='v2_base',down_config=None):
        if gate.packed.M!=down.packed.K or gate.packed.K!=down.packed.M:raise ValueError('MLP dimensions')
        self.gate_up=PreparedGateUpLUT(x,gate,up,bf16_boundary=bf16_boundary,**(joint_config or {}))
        h=torch.empty(x.shape[0],gate.packed.M,device=x.device)
        self.down=PreparedBinary8V2(h,down,backend=down_backend,**dict(dict(official=True,prefetch=-1,token_reuse=2,split_k=16),**(down_config or {})))
    def __call__(self,x,depth):return self.down(self.gate_up(x,depth),depth)
