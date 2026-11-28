"""Bind a single progressive FlashRT allocation or matched Humming prefixes."""
import hashlib
import importlib.util
import os
import sys
import time
import torch
from torch import nn
from unittest.mock import patch
from support import ROOT,V1,read,sha


def tensor_hash(t):
    return hashlib.sha256(memoryview(t.detach().contiguous().view(torch.uint8).cpu().numpy()).cast("B")).hexdigest()


class FlashView(nn.Module):
    def __init__(self,bank,bits):
        super().__init__()
        self.bank=bank;self.bits=bits;self.call=bank.bind(bits)

    def forward(self,x):
        return self.call(x)


def install(core,model,method,state,inventory):
    if method=="native":return dict(backend=method),[]
    spec=importlib.util.spec_from_file_location("frozen_slice_installer",V1/"policy/install.py")
    previous=importlib.util.module_from_spec(spec);spec.loader.exec_module(previous)
    import bind
    bind.original=previous
    precision="dynamic" if method.endswith("mix") else "4"
    if method.startswith("stock"):
        binder=bind.Bind("stockhost",precision)
        info=binder(core,model,state,inventory)
        info["backend"]=method
        return info,binder.installer.views
    sys.path[:0]=[str(previous.MATRIX/"policy"),str(previous.PREV/"mobi")]
    import integration as it
    from flash_rt.core.slice_aware import SliceAwareLinear
    rows,by_name=previous.plans(model,inventory,state.depths,precision=="dynamic")
    frozen=ROOT/"evidence/kernel/frozen.json"
    routes=[r for r in read(frozen)["routes"] if r["model"]==model]
    padded=method=="flashpaddedmix"
    ported=method.startswith("flashported") or padded
    original_catalog=ROOT/"evidence/kernel/fragment/catalog.json"
    port_catalog=ROOT/"evidence/kernel/fragment-bias-tail/catalog.json" if padded else original_catalog
    row_counts={}
    if ported:
        from flash_rt.core.fragment_slice import FragmentSliceLinear
        if padded:
            from flash_rt.core.padded_fragment_slice import PaddedFragmentSliceLinear
            proof=read(port_catalog.parent/"accepted.json")
            if (proof["status"]!="PASS" or proof["catalog_sha256"]!=sha(port_catalog) or
                    proof["base_catalog_sha256"]!=sha(original_catalog) or not proof["original_bias_once"]):
                raise ValueError("Padded fragment source or bias qualification changed")
        widths=read(ROOT/"evidence/campaign"/model/"stockmix-b1/kernel-paths.json")
        for r in widths:row_counts.setdefault(r["bank"],set()).add(r["T"])
    banks=[];all_views=[]
    def prepare(w,b,depths,names,category):
        canonical=it.Planes.encode(w)
        witness={k:tensor_hash(getattr(canonical,k)) for k in ("words","scale","zero")}
        args=canonical.words,canonical.scale,canonical.zero,canonical.k,b
        target=padded and b is not None and tuple(w.shape) in ((4304,1152),(1152,4304))
        if target and row_counts.get(len(banks))!={256}:raise ValueError(("Unexpected real vision token count",names,row_counts.get(len(banks))))
        if ported:
            factory=PaddedFragmentSliceLinear if target else FragmentSliceLinear
            with patch.dict(os.environ,{"FLASHRT_FRAGMENT_CATALOG":str(port_catalog if target else original_catalog)}):
                bank=factory.from_packed_planes(*args,model=model,rows=256 if target else sorted(row_counts.get(len(banks),())) or None)
        else:bank=SliceAwareLinear.from_packed_planes(*args)
        bank.prepare(depths)
        if target and not isinstance(bank,PaddedFragmentSliceLinear):raise ValueError(("Missing padded physical ABI",names))
        direct=type(bank) is SliceAwareLinear
        selected=[r for r in routes if direct and (r["K"],r["M"],r["bias"])==(w.shape[1],w.shape[0],b is not None) and r["bits"] in depths]
        for row in selected:bank.set_route(row["T"],row["bits"],row["variant"])
        views={width:FlashView(bank,width) for width in depths}
        if any(v.bank is not bank for v in views.values()):raise ValueError("Duplicated FlashRT bank")
        words=(bank.bank if target else bank).words
        size=words.untyped_storage().nbytes()
        contracts={}
        for width in views:
            active=words[:width//2]
            if active.data_ptr()!=words.data_ptr() or active.nbytes*8!=size*width:raise ValueError("Width view")
            contracts[str(width)]=dict(pointer=active.data_ptr(),active_bytes=active.nbytes)
        banks.append(dict(id=len(banks),members=list(names),category=category,K=w.shape[1],M=w.shape[0],
                          has_bias=b is not None,depths=list(depths),canonical_planes_sha256=witness,
                          physical_code_bytes=size,one_bank_ptr=words.data_ptr(),views=contracts,selected_routes=selected,
                          bank_backend=type(bank).__name__,padded_fragment=target))
        all_views.append(views)
        return views
    start=time.perf_counter()
    details=it.install_rows(core,rows,"joint_bank",state,pi=model=="pi05",pi_plans=by_name,prepare_physical=prepare)
    from fastpath import _dispatch
    shells=0
    for module in list(core.modules()):
        name=type(module).__name__
        if name in ("PiProjection","QuantLinear"):
            module.forward=_dispatch(module,{int(k):v for k,v in module.paths.items()},name=="PiProjection")
            shells+=1
    torch.cuda.synchronize()
    info=dict(backend=method,depth_plan={k:list(v) for k,v in by_name.items()},groups=details["horizontal_groups"],
              logical_projections=len(rows),physical_banks=len(banks),declared_banks=banks,
              code_bytes=sum(r["physical_code_bytes"] for r in banks),
              prebound_logical_shells=shells,setup_s_including_provenance=time.perf_counter()-start,frozen_sha256=sha(frozen))
    if ported:
        info["port_catalog_sha256"]=sha(port_catalog)
        info["original_catalog_sha256"]=sha(original_catalog)
        info["ported_banks"]=sum(b["bank_backend"]!="SliceAwareLinear" for b in banks)
        info["padded_banks"]=sum(b["padded_fragment"] for b in banks)
    return info,all_views
