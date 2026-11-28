"""Install identical joint projections, optionally changing the GPU table and host launch path."""
import hashlib
import json
from pathlib import Path
import sys
from collections import Counter
from contextlib import ExitStack
from unittest.mock import patch
import torch

R2=Path(__file__).resolve().parents[1]
R1=R2.parent/"vla_sliceaware_20261126"
sys.path.insert(0,str(R1/"policy"))
import install as original


def digest_tensor(tensor):
    raw=tensor.detach().contiguous().view(torch.uint8).cpu().numpy()
    return hashlib.sha256(memoryview(raw).cast("B")).hexdigest()


class Bind:
    def __init__(self,method,width,*,prepare_all=False):
        self.method,self.width=method,width
        self.prepare_all=prepare_all

    def __call__(self,core,model,state,inventory):
        if self.method=="official":
            return original.Installer("official","separate","4")(core,model,state,inventory)
        new=self.method in ("host","gpu","combined","stockhost")
        repo_root=R2 if new else R1
        sys.path.insert(0,str(repo_root/"humming-source"))
        import humming
        if not Path(humming.__file__).resolve().is_relative_to(repo_root/"humming-source"):
            raise RuntimeError("Unexpected public Humming checkout")
        sys.path.insert(0,str(original.PREV/"mobi"))
        from planes import Planes
        encode=Planes.encode
        codes=[]
        def record(cls,weight):
            bank=encode(weight)
            codes.append({"words":digest_tensor(bank.words),"scale":digest_tensor(bank.scale),"zero":digest_tensor(bank.zero)})
            return bank
        name="prefix" if self.method in ("stock","stockhost") else "fork"
        install=original.Installer(name,"joint",str(self.width))
        with patch.object(original,"ROOT",repo_root),patch.object(Planes,"encode",classmethod(record)):
            info=install(core,model,state,inventory)
        if len(codes)!=len(install.banks):
            raise ValueError("Unmatched source banks")
        for r,c in zip(install.banks,codes):r["canonical_planes_sha256"]=c
        info["method"]=self.method
        info["humming_path"]=str(humming.__file__)
        if self.prepare_all:
            for views in install.views:
                next(iter(views.values())).module.prepare(original.BITS)
        if self.method in ("gpu","combined"):
            from humming.mobiquant_dispatch import apply_slice_routes
            table=R2/"evidence/kernel/frozen.json"
            manifest=json.loads(table.read_bytes())
            applied=[]
            for bank,views in zip(install.banks,install.views):
                op=next(iter(views.values())).module
                before=op.words.data_ptr()
                target=(model,op.in_features,op.out_features,op.bias is not None)
                relevant=[r for r in manifest["routes"] if r["bits"] in op._entries and
                          (r["model"],r["K"],r["M"],r["has_bias"])==target]
                old={b:e[0] for b,e in op._entries.items()}
                apply_slice_routes(op,manifest["routes"],model=model)
                if before!=op.words.data_ptr():raise ValueError("GPU dispatch replaced resident weights")
                if relevant:
                    def chosen(table,tokens):
                        return next(int(kid) for lo,hi,kid,sms in table.reshape(-1,4).tolist()
                                    if lo<tokens<=(hi if hi>0 else 1<<30))
                    updates=[dict(bits=r["bits"],T=r["T"],previous=chosen(old[r["bits"]],r["T"]),
                                  current=chosen(op._entries[r["bits"]][0],r["T"])) for r in relevant]
                    applied.append(dict(bank_id=bank["id"],shapes=updates))
            info["gpu_dispatch"]=dict(sha256=hashlib.sha256(table.read_bytes()).hexdigest(),applied=applied)
        self.installer=install
        if self.method in ("host","combined","stockhost"):
            sys.path.insert(0,str(R2/"eager"))
            from fastpath import install_fast
            info["host_fastpath"]=install_fast(core,model,install,level="full")
            ready=R2/"evidence/eager/ready.json"
            frozen=json.loads(ready.read_bytes())["source"]
            observed=info["host_fastpath"]["source_sha256"]
            if set(observed)!={"fastpath.py","eager.py","bound_projection.cpp"} or any(observed[k]!=frozen.get(k) for k in observed):
                raise ValueError("Actual host source differs from qualified release")
            info["host_fastpath"]["ready_sha256"]=hashlib.sha256(ready.read_bytes()).hexdigest()
        return info

    def observe(self,folder,replay,queries=3):
        """Independent non-timed reconstruction of each physical launch interval and CUBIN."""
        if not hasattr(self,"installer"):return
        from humming.kernel.humming import HummingKernel
        counts=Counter()
        configs={}
        for index,views in enumerate(self.installer.views):
            view=views[self.width]
            configs[index]=(view._configs if self.method in ("stock","stockhost")
                            else view.module._entries[self.width][0]).reshape(-1).tolist()
        with ExitStack() as stack:
            for index,views in enumerate(self.installer.views):
                def fired(module,args,j=index):
                    x=args[0]
                    counts[j,x.numel()//x.shape[-1],str(x.dtype)]+=1
                stack.callback(views[self.width].register_forward_pre_hook(fired).remove)
            replay()
        emitted=[];hashes={}
        for (j,t,dtype),n in sorted(counts.items()):
            table=configs[j]
            if len(table)<=2:identifier=table[0]
            else:
                identifier=next(table[i+2] for i in range(0,len(table),4) if table[i]<t<=(table[i+1] if table[i+1]>0 else 1<<30))
            kernel=HummingKernel._id2kernel[identifier]
            binary=str(kernel.kernel_filename)
            if binary not in hashes:hashes[binary]=hashlib.sha256(Path(binary).read_bytes()).hexdigest()
            row=self.installer.banks[j]
            emitted.append(dict(bank_id=j,T=t,K=row["K"],M=row["M"],bits=self.width,input_dtype=dtype,calls=n,
                                cubin_sha256=hashes[binary],block=kernel.block_shape,warp=kernel.warp_shape,
                                stages=kernel.num_stages,use_tma_b=kernel.use_tma_b))
        if not emitted:raise ValueError("Physical projection observation was empty")
        filename="observed-dispatch.json" if queries==3 else "all-query-dispatch.json"
        (folder/filename).write_text(json.dumps(dict(queries=queries,scope="standalone eager diagnostic queries after timing",rows=emitted),indent=2))
