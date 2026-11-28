import os
"""Install one storage-sharing Humming bank per physical VLA projection."""
import json
from pathlib import Path
import sys
import time

import torch
from torch import nn

WORKSPACE_STUDY_PARENT = Path(__file__).resolve().parents[2]
WORKSPACE_GROUPED_LAYOUT = WORKSPACE_STUDY_PARENT.parent.name in {'experiments', 'archive'}
WORKSPACE_CODE_ROOT = WORKSPACE_STUDY_PARENT.parents[1] if WORKSPACE_GROUPED_LAYOUT else WORKSPACE_STUDY_PARENT

ROOT=Path(__file__).resolve().parents[1]
OLD=Path(os.environ["VLA_FULL_POLICY_WORKSPACE"])/"dependencies/mobiquant-vla"
PREV=ROOT.parent/"vla_native_kernels_20261126"
REVIEW=ROOT.parent/"vla_humming_review_20261126"
MATRIX=ROOT.parent/"vla_matrix_20261126"
BITS=(2,4,6,8)


def plans(model,inventory,schedule,mixed):
    previous=MATRIX/"evidence/models"/model/"joint-frozen-dynamic"/"physical-routes.json"
    frozen=json.loads(previous.read_bytes())["projection_banks"] if mixed else []
    vl_bits={n:row["depths"][0] for row in frozen for n in row["names"] if len(row["depths"])==1}
    rows=[];by_name={}
    for rec in inventory:
        name=rec["name"]
        if not mixed:values=(schedule[0],)
        elif rec["area"]=="vlm":values=(vl_bits[name],)
        elif model=="groot" and name.startswith("action_head.state_encoder."):values=(schedule[0],)
        else:values=tuple(schedule)
        row=dict(name=name,M=rec["shape"][0],K=rec["shape"][1],area=rec["area"],depths=sorted(set(values)))
        if rec["category"] is not None:row["embodiments"]=[int(rec["category"])]
        rows.append(row);by_name[name]=values
    return rows,by_name


def storage_records(views):
    out={}
    for b,view in views.items():
        tensors=list(view.named_parameters())+list(view.named_buffers())
        entries={}
        for name,t in tensors:
            if t.device.type!="cuda" or t.numel()==0:continue
            s=t.untyped_storage()
            entries[name]=dict(ptr=s.data_ptr(),bytes=s.nbytes(),offset=t.storage_offset(),element_bytes=t.element_size(),
                               logical_shape=list(t.shape),dtype=str(t.dtype))
        out[str(b)]=entries
    return out


class SwitchView(nn.Module):
    """The global-switch probe changes its host index only between complete queries."""
    def __init__(self,views,owner):
        super().__init__()
        self.paths=nn.ModuleDict({str(bit):op for bit,op in views.items()})
        self.owner=owner

    def forward(self,x):
        return self.paths[str(self.owner.switch_width)](x)


class PublicHummingView(nn.Module):
    def __init__(self,module,bits):
        super().__init__();self.module=module;self.bits=bits

    def forward(self,x):
        return self.module(x,self.bits)

    def storage_metadata(self):
        h=self.module
        plane_bytes=h.words[0].nbytes
        return dict(word_ptr=h.words.data_ptr(),passed_word_ptr=h._entries[self.bits][1].data_ptr(),
                    scale_ptr=h.scale.data_ptr(),center_ptr=h.center.data_ptr(),bits=self.bits,
                    code_bytes=h.words.untyped_storage().nbytes(),plane_offsets_bytes=[i*plane_bytes for i in range(4)],
                    addressable_code_bytes=h._entries[self.bits][1].nbytes,mover="Humming heuristics")


class Installer:
    def __init__(self,method,layout,precision):
        self.method=method;self.layout=layout;self.precision=precision
        self.banks=[];self.views=[];self.switch_width=4

    def __call__(self,core,model,state,inventory):
        if self.method=="native":
            return dict(method="native",published_topology=True,quantized_projections=0)
        if self.method in ("official","official_aligned"):
            sys.path.insert(0,str(ROOT/"official"))
            import baseline
            callback=baseline.install_official if self.method=="official" else baseline.install_official_aligned
            return callback(core,model,state,inventory)
        if self.method=="author_w4":return self.author_w4(core,model,inventory)
        sys.path[:0]=[str(MATRIX/"policy"),str(PREV/"mobi")]
        import integration as it
        sliced=self.method.startswith("slice") or self.method=="fork"
        overlay_id="upstream"
        if self.method=="fork":
            import humming.mobiquant as public
            if not Path(public.__file__).resolve().is_relative_to(ROOT/"humming-source"):
                raise ValueError("Expected the opt-in public Humming checkout")
            overlay_id="public-humming-config"
        elif sliced:
            frozen=ROOT/"frozen_native";sys.path.insert(0,str(frozen if frozen.exists() else ROOT/"native"))
            import slice_bank
            kernel_dir=slice_bank.activate()
            overlay_id=kernel_dir.name
            contract=ROOT/"evidence/protocol/frozen.json"
            if contract.exists() and kernel_dir.name!=json.loads(contract.read_bytes())["humming_overlay"]:
                raise ValueError(("Unexpected compiled kernel overlay",kernel_dir))
        rows,by_name=plans(model,inventory,state.depths,self.precision=="dynamic")
        def prepare(w,b,depths,names,category):
            if self.method=="fork":
                base=it.Planes.encode(w)
                layer=public.MoBiQuantLinear.from_packed_planes(base.words,base.scale,base.zero,base.k,b).prepare(depths)
                all_views={d:PublicHummingView(layer,d) for d in depths}
            elif sliced:
                phases=BITS if self.method=="slice_switch" else tuple(depths)
                all_views=slice_bank.build_shared(w,b,phases)
            elif self.method in ("prefix","prefix_switch"):
                bank=it.Planes.encode(w)
                all_views={}
                for d in (BITS if self.method=="prefix_switch" else depths):
                    q,s,offset=bank.unpack(d)
                    all_views[d]=it.PreboundAffine(it.build(q,s,offset,d,torch.bfloat16,b))
            else:raise ValueError(self.method)
            stores=storage_records(all_views)
            record=dict(id=len(self.banks),members=list(names),category=category,K=w.shape[1],M=w.shape[0],
                        has_bias=b is not None,depths=list(all_views),storage=stores)
            if sliced:
                contracts={str(width):op.storage_metadata() for width,op in all_views.items()}
                core_fields=("word_ptr","scale_ptr","center_ptr","code_bytes")
                if any(len({v[f] for v in contracts.values()})!=1 for f in core_fields):
                    raise ValueError(("Different backing allocation across widths",names))
                for width,info in contracts.items():
                    if (info["passed_word_ptr"]!=info["word_ptr"] or
                        info["addressable_code_bytes"]*8!=int(width)*info["code_bytes"]):
                        raise ValueError(("Unexpected active prefix view",names,info))
                    if info["plane_offsets_bytes"]!=[i*(info["code_bytes"]//4) for i in range(4)]:
                        raise ValueError(("Unverified physical plane offsets",names))
                record["slice_contracts"]=contracts
                record["weight_code_bytes"]=next(iter(contracts.values()))["code_bytes"]
            else:
                pointers={op.gemm.weight.untyped_storage().data_ptr():op.gemm.weight.untyped_storage().nbytes()
                          for op in all_views.values()}
                record["weight_code_bytes"]=sum(pointers.values())
            self.banks.append(record);self.views.append(all_views)
            if self.method in ("slice_switch","prefix_switch"):
                select=SwitchView(all_views,self)
                return {d:select for d in depths}
            return all_views
        start=time.perf_counter()
        details=it.install_rows(core,rows,"joint_bank" if self.layout=="joint" else "bank",state,
                                pi=model=="pi05",pi_plans=by_name,prepare_physical=prepare)
        torch.cuda.synchronize()
        storages={t["ptr"]:t["bytes"] for r in self.banks for view in r["storage"].values() for t in view.values()}
        return dict(method=self.method,layout=self.layout,precision=self.precision,prepare_s=time.perf_counter()-start,
                    kernel_overlay=overlay_id,
                    declared_banks=self.banks,registered_cuda_storage_bytes=sum(storages.values()),
                    depth_plan={k:list(v) for k,v in by_name.items()},groups=details["horizontal_groups"],
                    weight_code_bytes=sum(r["weight_code_bytes"] for r in self.banks),
                    logical_projections=len(rows),physical_banks=len(self.banks))

    def author_w4(self,core,model,inventory):
        sys.path.insert(0,str(REVIEW/"gptq"))
        from review_bank import GPTQBank
        src=GPTQBank(model)
        n=0;start=time.perf_counter()
        with torch.no_grad():
            for row in inventory:
                mod=core.get_submodule(row["name"])
                cat=row["category"]
                target=mod.weight if cat is None else mod.W[cat].T
                q,s,o=src.load([row["name"]],cat,4,target)
                z=torch.where(s!=0,(-o/s).round(),0)
                if not torch.equal(-z*s,o):raise ValueError(("GPTQ W4 group zero",row["name"]))
                # Match the author's quant.py dequantization operation and restore the
                # original parameter dtype, without replacing the official forward.
                for i in range(0,q.shape[0],512):
                    codes=q[i:i+512];scale=s[i:i+512].repeat_interleave(128,dim=1)[:,:q.shape[1]]
                    zero=z[i:i+512].repeat_interleave(128,dim=1)[:,:q.shape[1]]
                    target[i:i+512].copy_(((codes.float()-zero)*scale).to(target.dtype))
                n+=1
        torch.cuda.synchronize()
        return dict(method="author_w4",backing="original model parameter and forward",logical_projections=n,
                    native_module_replacements=0,cache=False,prepare_s=time.perf_counter()-start,
                    source=src.audit())
