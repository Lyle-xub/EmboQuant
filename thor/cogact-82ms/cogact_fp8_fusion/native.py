"""Graph-safe high-width E4M3 producers, verified against the archived RTX and prior Thor paths."""

import ctypes as ct
import hashlib
from pathlib import Path
from statistics import median

import torch

from cogact_ffn.native import _load,_call,I,P


class FP8Fusion:
    def __init__(self, build, engine, layers, stock_library=None):
        build=Path(build).resolve()
        self.engine=engine
        self._norm=_load(build/"norm.so","strict_e4m3_norm",[P]*6+[ct.c_float,P])
        self._gate=_load(build/"gate.so","strict_e4m3_gate",[P]*7)
        self._rtxnorm=_load(build/"norm-oracle.so","rtx_norm_reference",[P,P,P,I,P])
        self._rtxnorm.restype=None
        self._rtxgate=_load(build/"gate.so","qg128_port_produce",[P]*5+[I]*5+[P])
        if stock_library is None:
            stock_library=build.parents[2]/"vla-full-query-20261128/Results/comparison-thor/20261129-thor-gr-cog-single-v7/cogact/build/libcogact_opt.so"
        self._swiglu=_load(stock_library,"thor_cog_swiglu_bf16",[P,P,I,I,P])
        self.names={id(getattr(layer,key)):f"{i}.{key}" for i,layer in enumerate(layers)
                    for key in ("input_layernorm","post_attention_layernorm")}
        if len(self.names)!=64:
            raise ValueError("Expected 64 language RMSNorm boundaries")
        dev=engine.device
        self.compact=torch.empty(287*11008,dtype=torch.bfloat16,device=dev)
        self.partial=torch.empty(287,dtype=torch.float32,device=dev)
        self.lut=torch.empty(65536,dtype=torch.bfloat16,device=dev)
        init=_load(build/"gate.so","strict_e4m3_lut",[P,P])
        _call(init,self.lut.data_ptr(),torch.cuda.current_stream(dev).cuda_stream)
        self.proofs={}
        self.timing={}
        self.libs={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
                   (build/"norm.so",build/"gate.so",build/"norm-oracle.so",build/"qg128_port_consumers.cu")}

    def _execute(self,x,norm,packed,gain,stream):
        if x.dtype!=torch.bfloat16 or not x.is_contiguous() or x.device!=self.compact.device:
            raise ValueError("Strict FP8 fusion requires the original contiguous BF16 activations")
        ptrs=(self.compact.data_ptr(),self.partial.data_ptr(),packed.data_ptr(),gain.data_ptr())
        if norm is None:
            if x.shape!=(1,287,22016):
                raise ValueError(f"Unexpected Gate/Up shape {x.shape}")
            _call(self._gate,x.data_ptr(),self.lut.data_ptr(),*ptrs,stream)
        else:
            if x.shape!=(1,287,4096) or norm.weight.dtype!=torch.bfloat16 or norm.weight.shape!=(4096,):
                raise ValueError("Expected the original full 287-row BF16 Llama RMSNorm and gamma")
            _call(self._norm,x.data_ptr(),norm.weight.data_ptr(),*ptrs,norm.variance_epsilon,stream)

    def _materialize(self,x,norm,stream):
        if norm is not None:
            return norm(x).bfloat16().contiguous()
        out=torch.empty((1,287,11008),device=x.device,dtype=torch.bfloat16)
        _call(self._swiglu,x.data_ptr(),out.data_ptr(),287,11008,stream)
        return out

    def _stock(self,x,output,peak,gain,stream):
        m,k=287,x.shape[-1]
        quant=self.engine._vector_quant if (m,k) in self.engine.vector_shapes else self.engine._quant
        _call(quant,x.data_ptr(),output.data_ptr(),peak.data_ptr(),gain.data_ptr(),m,k,1.,0,stream)

    @torch.inference_mode()
    def _warm(self,key,x,norm):
        if key in self.proofs:
            return
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(f"Need one real eager input for {key} before capture")
        stream=torch.cuda.current_stream(x.device).cuda_stream
        source=self._materialize(x,norm,stream)
        n=source.numel()
        pp=lambda:torch.empty(n,dtype=torch.uint8,device=x.device)
        scalar=lambda:torch.empty(1,dtype=torch.float32,device=x.device)
        stock,rtx,got=pp(),pp(),pp()
        gs,gr,gg=scalar(),scalar(),scalar()
        peak=torch.empty(128,dtype=torch.float32,device=x.device)
        self._stock(source,stock,peak,gs,stream)
        checks={}
        for width in (6,8):
            if norm is None:
                g,u=(t.contiguous() for t in x.chunk(2,dim=-1))
                _call(self._rtxgate,g.data_ptr(),u.data_ptr(),rtx.data_ptr(),gr.data_ptr(),peak.data_ptr(),
                      287,11008,width,0,1,stream)
            else:
                self._rtxnorm(source.data_ptr(),rtx.data_ptr(),gr.data_ptr(),n,stream)
            self._execute(x,norm,got,gg,stream)
            counts={"rtx_fp8_byte_differences":int((got!=rtx).sum()),
                    "rtx_gain_bit_differences":int((gr.view(torch.int32)!=gg.view(torch.int32)).sum()),
                    "prior_thor_fp8_byte_differences":int((got!=stock).sum()),
                    "prior_thor_gain_bit_differences":int((gs.view(torch.int32)!=gg.view(torch.int32)).sum()),
                    "prior_bf16_intermediate_differences":int((self.compact[:n].view(torch.int16)!=source.reshape(-1).view(torch.int16)).sum()),
                    "activation_gain":float(gg)}
            if counts["rtx_fp8_byte_differences"] or counts["rtx_gain_bit_differences"] or not bool(torch.isfinite(source).all()):
                raise ValueError(f"Strict W{width} {key} differs from archived RTX producer: {counts}")
            checks[str(width)]=counts
        self.proofs[key]={"shape":list(x.shape),"source_first_128_sha256":
            hashlib.sha256(x.flatten()[:128].view(torch.uint8).cpu().numpy().tobytes()).hexdigest(),"checks":checks}
        kind="gate" if norm is None else "norm"
        if kind not in self.timing:
            self.timing[kind]=self._time(x,norm,key)

    def _time(self,x,norm,key):
        stream=torch.cuda.Stream(device=x.device)
        stream.wait_stream(torch.cuda.current_stream(x.device))
        with torch.cuda.stream(stream):
            packed=torch.empty(287*(11008 if norm is None else 4096),dtype=torch.uint8,device=x.device)
            peak=torch.empty(128,dtype=torch.float32,device=x.device)
            gain=torch.empty(1,dtype=torch.float32,device=x.device)
            s=stream.cuda_stream
            def original():
                self._stock(self._materialize(x,norm,s),packed,peak,gain,s)
            graphs=[]
            for fn in (original,lambda:self._execute(x,norm,packed,gain,s)):
                fn()
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph,stream=stream):
                    fn()
                graphs.append(graph)
            samples=[[],[]]
            begin,end=(torch.cuda.Event(enable_timing=True) for _ in range(2))
            for i in range(12):
                for j in (i%2,1-i%2):
                    begin.record();graphs[j].replay();end.record();end.synchronize()
                    samples[j].append(begin.elapsed_time(end))
        return {"key":key,"prior_thor_ms":samples[0],"strict_fused_ms":samples[1],
                "prior_p50":median(samples[0]),"fused_p50":median(samples[1]),
                "wins":sum(b<a for a,b in zip(*samples))}

    def warm_norm(self,x,normalizer):
        self._warm("norm."+self.names[id(normalizer)],x,normalizer)

    def warm_gate(self,joined,slot_label):
        self._warm("gate."+str(slot_label),joined,None)

    def norm(self,x,normalizer,packed,peaks,gain,stream):
        self.warm_norm(x,normalizer)
        self._execute(x,normalizer,packed,gain,stream)

    def gate(self,joined,slot_label,packed,peaks,gain,stream):
        self.warm_gate(joined,slot_label)
        self._execute(joined,None,packed,gain,stream)

    def evidence(self):
        return {"scope":"W6/W8 E4M3, exact RTX activation operands; W2/W4 managed by the independent native low branch",
                "norm_boundaries":sum(k.startswith("norm.") for k in self.proofs),
                "gate_boundaries":sum(k.startswith("gate.") for k in self.proofs),
                "buffers_bytes":sum(t.nbytes for t in (self.compact,self.partial,self.lut)),
                "library_sha256":self.libs,"paired_operator_observations":self.timing,"actual_inputs":self.proofs}
