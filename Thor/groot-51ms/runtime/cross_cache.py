"""Guard GR00T fixed-context cross K/V by the actual previous width."""
import torch

from native_api import operators


class CrossCache:
    def __init__(self,build):
        native = operators(build)
        self.clean = native.thor_cross_cache_reset
        self.split = native.split_cross_cache
        self.resume = native.thor_cross_cache_resume
        self.state = torch.empty(9, device="cuda", dtype=torch.int32)
        self.reset()

    @staticmethod
    def check(code, operation):
        if code:
            raise RuntimeError(f"GR00T cross K/V {operation} CUDA status {code}")

    def reset(self):
        stream = torch.cuda.current_stream().cuda_stream
        self.check(self.clean(self.state.data_ptr(),stream),"reset")

    def conditional(self,width,step,produce):
        stream = torch.cuda.current_stream().cuda_stream
        parent,join,child = self.split(stream,self.state.data_ptr(),width,step)
        produce()
        self.check(self.resume(stream,parent,join,child),"continuation")

    def proof(self,expected):
        values = self.state.cpu().tolist()
        widths = values[1:5]
        hits = values[5:]
        wanted = [0,*[int(a==b) for a,b in zip(expected[:-1],expected[1:],strict=True)]]
        if widths!=expected or hits!=wanted:
            raise ValueError(f"GR00T cross-cache mismatch {widths}, {hits} vs {expected}, {wanted}")
        return dict(widths=widths,hits=hits,projection_pairs_reused=sum(hits)*16)
