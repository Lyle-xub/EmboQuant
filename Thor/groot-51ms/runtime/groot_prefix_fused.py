from groot_prefix_fp8 import check
from native_api import operators


class FusedPrefixTail:
    def __init__(self, root):
        self.native = operators(root).groot_prefix_fused_epilogue
        self.probing = False
        self.shapes = {}

    def offer(self, backend, bank, plain_mm, m, w, out, bias, tail, fvk, stream):
        if m <= 192 or tail not in (0,1):
            return False
        key = m,bank.n,bank.k,tail

        def fused(dst):
            check(self.native(backend.act.data_ptr(),w,dst,bias,m,bank.n,bank.k,backend.alpha.data_ptr(),tail,
                              backend.workspace.data_ptr(),backend.workspace.nbytes,stream), "Native fused FP8 egress")

        if not self.probing and self.shapes.get(key,{}).get("selected",False):
            fused(out.data_ptr())
            return True
        return False



    def metadata(self):
        return list(self.shapes.values())
