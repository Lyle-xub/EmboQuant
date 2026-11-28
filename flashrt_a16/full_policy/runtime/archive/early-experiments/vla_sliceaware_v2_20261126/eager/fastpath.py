"""Prebind the public Humming slice calls inside the existing physical projection layout."""
import hashlib
from pathlib import Path
import torch
from humming import eager as public_eager
from humming.eager import load_bound_projection as extension

HERE=Path(__file__).resolve().parent


def sources():
    lib=Path(public_eager.__file__).resolve().parent
    return (HERE/"fastpath.py",lib/"eager.py",lib/"csrc/bound_projection.cpp")


class WidthCall:
    def __init__(self,view,bank,prepared,calls):
        self.view=view
        self.bank=bank
        self.prepared=prepared
        self.calls=calls

    def __call__(self,x):
        b=self.view.bits
        op=self.calls.get(b)
        if op is None:
            op=self.calls[b]=self.bank.bind(b,prepared=self.prepared)
        return op(x)


class PrefixCall:
    def __init__(self,module,prepared):
        self.module=module
        self.prepared=prepared
        self.refresh()

    def refresh(self):
        m=self.module
        if m._configs is None or m.dtype!=torch.bfloat16:raise ValueError("Expected a CUDA BF16 prefix")
        g=m.gemm
        self.values=m._values
        self.context=extension().BoundProjection(m._configs,g.weight,g.weight_scale,g.zero_point,
            getattr(g,"bias",None),m.in_features,m.out_features,g.shape_k,g.locks.numel(),self.prepared)
        self.call=self.context.run

    def __call__(self,x):
        if self.module._values is not self.values:self.refresh()
        return self.call(x)


def _view_bank(module):
    bank=module._modules.get("module")
    if bank is not None and hasattr(module,"bits") and hasattr(bank,"_entries") and hasattr(bank,"words"):
        return bank
    return None


def _dispatch(shell, calls, pi):
    if pi:
        plan=shell.plan
        if len(set(plan))==1:return calls[plan[0]]
        step=shell.step
        return lambda x:calls[plan[step.current]](x)
    state=shell.state
    fixed=shell.fixed_bits
    pick=calls[fixed] if fixed is not None else None
    def call(x):
        y=(pick if pick is not None else calls[state.bits])(x)
        dtype=torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled() else x.dtype
        return y if y.dtype==dtype else y.to(dtype)
    return call


def install_fast(core, model, installer=None, *, level="full"):
    """Install host-only binding after packing, fusion and optional CUDA table routing."""
    if level not in ("bound","standard_launcher","full"):raise ValueError(level)
    modules=list(core.modules())
    calls={}
    banks={}
    for module in modules:
        bank=_view_bank(module)
        if bank is not None:
            key=id(bank)
            if key not in banks:
                banks[key]={b:bank.bind(b,prepared=level=="full") for b in bank._entries}
            bound=WidthCall(module,bank,level=="full",banks[key])
        elif type(module).__name__=="PreboundAffine":
            bound=PrefixCall(module,prepared=level=="full")
        else:continue
        module.forward=bound
        calls[id(module)]=bound
    if not calls:raise ValueError("No installed Humming projections")
    shells=0
    if level!="bound":
        for shell in modules:
            actual=type(shell).__name__
            if actual not in ("QuantLinear","PiProjection"):continue
            by_width={}
            for width,child in shell.paths.items():
                # Call the original grouped-head logic. Its scope, identity checks,
                # guard against repeated heads and split order remain unchanged.
                if id(child) not in calls and type(child).__name__!="Head":
                    raise TypeError(f"Unrecognized installed projection {type(child)}")
                by_width[int(width)]=child
            shell.forward=_dispatch(shell,by_width,actual=="PiProjection")
            shells+=1
    return dict(host_dispatch=level,physical_width_views=len(calls),logical_shells=shells,
                cuda_launcher="prepared" if level=="full" else "standard",graph_replay_in_eager=False,
                source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sources()})
