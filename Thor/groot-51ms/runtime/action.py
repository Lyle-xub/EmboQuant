from dataclasses import dataclass
import torch
from native_action import ActionProjection, LAYERS, NativeAction, NativeActionFactory, PARTS, PROJECTION, WIDTHS
from policy import make_factory

@dataclass(frozen=True)
class Bank:
    words: torch.Tensor
    scales: torch.Tensor
    centers: torch.Tensor
    n: int
    k: int

    @property
    def bytes(self):
        return self.words.nbytes+self.scales.nbytes+self.centers.nbytes

    @classmethod
    def from_rep(cls,rep):
        return cls(rep.words.transpose(1,2).contiguous(),rep.scale.T.bfloat16().contiguous(),
                   ((2-rep.zero)*rep.scale).T.bfloat16().contiguous(),rep.n,rep.k)

    @classmethod
    def join(cls,parts):
        if not parts or len({b.k for b in parts})!=1:
            raise ValueError("Cannot join distinct QG128 reduction lengths")
        return cls(torch.cat([b.words for b in parts],dim=1),torch.cat([b.scales for b in parts]),
                   torch.cat([b.centers for b in parts]),sum(b.n for b in parts),parts[0].k)

    def pointers(self):
        return self.words.data_ptr(),self.scales.data_ptr(),self.centers.data_ptr()

    def reference(self,bits):
        """v6 Torch affine using identical BF16 metadata and half round points."""
        shifts = 2*torch.arange(16,device=self.words.device,dtype=torch.int32)
        prefix = None
        for plane in self.words[:bits//2]:
            digit = ((plane[...,None]>>shifts)&3).reshape(self.n,self.k//128,128).to(torch.uint8)
            prefix = digit if prefix is None else prefix*4+digit
        step = 4.0**(1-bits//2)
        normalized = prefix.float().mul_(step).sub_(2.0-0.5*step)
        return torch.addcmul(self.centers.float().unsqueeze(-1),normalized,
                             self.scales.float().unsqueeze(-1)).bfloat16().half().reshape(self.n,self.k)


class CanonicalActionFactory:
    def __init__(self,original_factory,weight_audit):
        from flash_rt import flash_rt_fp4

        self.base,self.audit = original_factory,weight_audit
        self.fp4 = flash_rt_fp4
        self.sources,self.pending,self.operands = {},{},{}
        self.join_proof = []

    def __call__(self,name,weight,widths):
        match = PROJECTION.match(name)
        if match is None or match[2] not in PARTS:
            return self.base(name,weight,widths)
        from planes import Planes

        layer,part = int(match[1]),PARTS[match[2]]
        n,k = weight.shape
        if not 0<=layer<LAYERS or n%128 or k%128 or name in self.operands or not weight.is_cuda:
            raise ValueError(f"Incompatible QG128 native action source {name}")
        self.operands[name] = (layer,part,n,k)
        source = Bank.from_rep(Planes.encode(weight))
        if layer%2 and part in ("q","k","v"):
            joint = self.pending.setdefault(layer,{})
            joint[part] = source
            if len(joint)==3:
                combined = Bank.join([joint[x] for x in ("q","k","v")])
                offset = 0
                receipt = []
                for role in ("q","k","v"):
                    origin = joint[role]
                    end = offset+origin.n
                    matches = (torch.equal(combined.words[:,offset:end],origin.words) and
                               torch.equal(combined.scales[offset:end],origin.scales) and
                               torch.equal(combined.centers[offset:end],origin.centers))
                    receipt.append(dict(source=f"{layer}.{role}",begin=offset,end=end,bitwise=matches))
                    if not matches:
                        raise ValueError(f"QKV QG128 row placement changed for layer {layer}, {role}")
                    offset = end
                self.join_proof.append(dict(layer=layer,roles=receipt))
                self.sources[layer,"qkv"] = combined
                del self.pending[layer]
        else:
            self.sources[layer,part] = source
        if self.audit is not None:
            self.audit.append(dict(name=name,n=n,k=k,widths=WIDTHS,backend="CanonicalQG128Action"))
        return ActionProjection(name)

class MixedFactory(CanonicalActionFactory):
    def __init__(self, original, audit):
        super().__init__(original, audit)
        self.fragments = {}
        self.fragment_factory = make_factory([])

    def __call__(self, name, weight, widths):
        placeholder = super().__call__(name, weight, widths)
        match = PROJECTION.match(name)
        if match is not None and match[2] in PARTS:
            # Constructed from the very same checkpoint tensor as Bank.from_rep.
            self.fragments[name] = self.fragment_factory(name, weight, WIDTHS)
            if self.audit is not None:
                self.audit[-1]["backend"]="QG128FragmentWithW8NVFP4Cache"
        return placeholder

    def install(self, runtime, cross_cache):
        if len(self.sources) != 160 or len(self.fragments) != 192 or self.pending:
            raise ValueError("Invalid GR00T native W8 or original fragment coverage")
        stream = torch.cuda.current_stream().cuda_stream
        hot = {key: NativeActionFactory.pack(self, bank.reference(8), stream)
               for key, bank in self.sources.items()}
        # NativeAction builds Python graph-capture argument dictionaries for all
        # slots. Only the W8 SWITCH body has access to the native runner below.
        old_forward, old_args = runtime.ops["dit_forward"]
        old_cross = runtime.cross
        action = NativeAction(runtime,self.fp4,{b:hot for b in WIDTHS},self.operands,cross_cache)
        for name, fragment in self.fragments.items():
            label, (weights, _placeholder), shape = runtime.banks[name]
            runtime.banks[name] = label, (weights, fragment), shape
        self.sources.clear()

        def forward(**kwargs):
            if runtime.active_width == 8:
                return action.forward(**kwargs)
            if runtime.active_width not in (2,4,6):
                raise ValueError("Unsupported direct action route")
            return old_forward(**kwargs)

        def cross():
            if runtime.active_width == 8:
                return action.cross()
            if runtime.active_width not in (2,4,6):
                raise ValueError("Unsupported cross attention route")
            return old_cross()

        runtime.ops["dit_forward"] = forward, old_args
        runtime.cross = cross
        return action
