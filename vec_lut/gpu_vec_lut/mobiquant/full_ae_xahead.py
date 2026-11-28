"""Experimental complete-AE installer: only FFN X loads change."""
from .full_ae_shared import FullAEInstaller
from .n50_xahead import enable_xahead

class XAheadAEInstaller(FullAEInstaller):
    def install(self,method,depth):
        candidate=method=='lut_xahead'
        modules=super().install('lut_shared_tuned' if candidate else method,depth)
        if candidate:
            for name,_ in self.groups:
                prepared=self.policy.get_submodule(name).prepared
                enable_xahead(prepared.gate_up.fn)
                enable_xahead(prepared.down)
        return modules
