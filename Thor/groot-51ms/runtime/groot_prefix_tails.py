import torch

STAGES = ("qwen3vl_vit_forward", "qwen3vl_llm_forward", "vl_self_attn_forward", "deepstack_merge_forward", "vlln_forward")


VECTOR = {
    "residual_add_fp16_vec": "residual_add_fp16",
    "layer_norm_fp16_vec": "layer_norm_fp16",
    "rms_norm_fp16_vec": "rms_norm_fp16",
    "rope_rotate_half_fp16_vec": "rope_rotate_half_fp16",
    "gpu_repeat_interleave_heads_vec": "gpu_repeat_interleave_heads",
}


def geometry(name, args):
    """Return FP16 output pointer index, element shape, and alias input positions."""
    if name == "residual_add_fp16_vec":
        return 0, (1, int(args[2])), (1,)
    if name == "rope_rotate_half_fp16_vec":
        return 0, (int(args[3]), int(args[4])*int(args[5])), ()
    if name == "layer_norm_fp16_vec":
        return 3, (int(args[4]), int(args[5])), (0,)
    if name == "rms_norm_fp16_vec":
        return 2, (int(args[3]), int(args[4])), (0,)
    if name == "gpu_repeat_interleave_heads_vec":
        return 1, (int(args[2]), int(args[3])*int(args[4])*int(args[5])), (0,)
    raise ValueError(f"Unsupported vector tail {name}")


class VectorTails:
    def __init__(self, name, original, owner):
        self.name, self.original, self.owner = name, original, owner
        self.wrapped = {k: self.wrap(k) for k in VECTOR}
        # West collects the RTX FP16 Python stages on Thor. Those stages
        # call the scalar names even when the vector CUDA symbols exist.
        self.wrapped.update({scalar: self.wrapped[vec] for vec, scalar in VECTOR.items()})

    def __getattr__(self, name):
        if name in self.wrapped:
            return self.wrapped[name]
        return getattr(self.original, name)

    def wrap(self, name):
        before = getattr(self.original, VECTOR[name])
        after = getattr(self.original, name, None)

        def launch(*args):
            dest, shape, possible_aliases = geometry(name, args)
            key = self.name, name, shape
            selected = self.owner.vector_proof.get(key, {}).get("selected", False)
            if selected and after is None:
                raise RuntimeError(f"Missing selected Thor vector kernel {name}")
            op = after if selected else before
            return op(*args)

        return launch


class AttentionTails:
    def __init__(self, site, original, dims, owner):
        self.site, self.original, self.dims, self.owner = site, original, dims, owner
        self.total = int(dims["S"] if site == "vit" else dims["T"])
        self.nh, self.hd = int(dims["NH"]), int(dims["HD"])

    def __getattr__(self, name):
        return getattr(self.original, name)

    def tensors(self, layer, q_seq, kv_seq):
        if int(q_seq) != int(kv_seq) or self.total % int(q_seq):
            raise ValueError("West FA4 expects the actual full self-attention geometry")
        batch = self.total // int(q_seq)
        stride = self.nh * self.hd
        slots = self.original.get_slot_ptrs(self.site, layer)
        # West exposes four independently allocated contiguous FP16 slots.
        if len({slots[x] for x in ("Q","K","V","O")}) != 4:
            raise ValueError("West attention slots alias")
        prefix = "vit_" if self.site == "vit" else "vlsa_"
        result = []
        for part in ("Q","K","V","O"):
            tensor = getattr(self.original, prefix + part, None)
            if (tensor is None or tensor.data_ptr() != slots[part] or tensor.dtype != torch.float16 or
                    not tensor.is_contiguous() or tensor.numel() != self.total * stride):
                raise ValueError("West attention slots are not matching owned contiguous FP16 tensors")
            result.append(tensor.view(batch,int(q_seq),self.nh,self.hd))
        return result

    def run(self, site, layer, q_seq, *, kv_seq=None, stream=0, **options):
        kwargs = {"kv_seq": kv_seq, "stream": stream, **options}
        if site != self.site:
            return self.original.run(site,layer,q_seq,**kwargs)
        key = (site, int(q_seq), int(kv_seq or q_seq))
        if not self.owner.probing and self.owner.attention_proof.get(key, {}).get("selected", False):
            if stream != torch.cuda.current_stream().cuda_stream:
                raise ValueError("FA4 received a mismatched CUDA capture stream")
            q,k,v,out = self.tensors(layer,key[1],key[2])
            self.run_fa4(q,k,v,out)
            return out.data_ptr()
        return self.original.run(site,layer,q_seq,**kwargs)

    def run_fa4(self, q,k,v,out):
        res = self.owner.fa4(q,k,v,causal=False,pack_gqa=False,out=out)
        output = res[0] if isinstance(res,tuple) else res
        if output.data_ptr() != out.data_ptr():
            raise RuntimeError("FA4 did not use the original output buffer")


class BackboneTails:
    def __init__(self, runtime, vectors=True, fa4=True):
        from flash_rt.models.groot_n17.slice_pipeline import _view
        from flash_rt.hardware.thor.fa4_backend import fa4_fwd, status

        self.view = _view
        self.probing = False
        self.vector_proof, self.attention_proof = {}, {}
        self.fa4 = fa4_fwd() if fa4 else None
        self.fa4_status = status() if fa4 else "disabled by experiment"
        roles = {"qwen3vl_vit_forward": "vit", "vl_self_attn_forward": "vl_self_attn"}
        installed = {}
        self.vector_bindings = {}
        self.stage_modules = {}
        for stage in STAGES:
            if stage not in runtime.ops:
                continue
            fn, args = runtime.ops[stage]
            self.stage_modules[stage] = fn.__module__
            args = dict(args)
            args["dims"] = dict(args["dims"])
            record = []
            if vectors:
                self.vector_bindings[stage] = {name: hasattr(args["fvk"], name) for name in VECTOR}
                args["fvk"] = VectorTails(stage,args["fvk"],self)
                record.append("vector_fp16")
            if self.fa4 is not None and stage in roles:
                args["attn"] = AttentionTails(roles[stage],args["attn"],args["dims"],self)
                record.append("fa4_existing_output")
            runtime.ops[stage] = fn,args
            installed[stage] = record
        self.installed = installed


    def metadata(self):
        return {
            "source": "One actual West eager query with preexisting physical FP16 buffers; numerical checks outside timed Graph",
            "fa4_status": self.fa4_status, "installed_adapters": self.installed,
            "exported_vector_bindings": self.vector_bindings, "stage_modules": self.stage_modules,
            "vector": list(self.vector_proof.values()), "attention": list(self.attention_proof.values()),
        }
