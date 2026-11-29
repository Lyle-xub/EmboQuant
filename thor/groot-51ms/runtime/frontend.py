from collections import Counter
import hashlib, json, os, sys, time
from types import ModuleType
import numpy as np
import torch
from torch.nn import functional as F
from pathlib import Path
from native_inputs import array_sha, file_sha
from native_models import groot_actions


class PointerTensor:
    def __init__(self, address, shape, strides):
        self.__cuda_array_interface__ = {
            "data": (address, False), "shape": shape, "strides": (*[2 * v for v in strides], 2),
            "typestr": "<f2", "version": 3,
        }

def install_fa2(flash_rt):
    """Implement the West FP16 pointer ABI with Thor's resident FA2 kernel."""
    import flash_attn_2_cuda
    import flash_attn

    def fwd_fp16(*, Q, K, V, O, batch, seqlen_q, seqlen_k, num_heads_q, num_heads_kv, head_dim,
                 q_strides, k_strides, v_strides, o_strides, softmax_scale, stream, **scratch):
        if stream != torch.cuda.current_stream().cuda_stream:
            raise ValueError("West FA2 received an unexpected CUDA stream")
        query_shape = (batch, seqlen_q, num_heads_q, head_dim)
        kv_shape = (batch, seqlen_k, num_heads_kv, head_dim)
        spec = ((Q, query_shape, q_strides), (K, kv_shape, k_strides),
                (V, kv_shape, v_strides), (O, query_shape, o_strides))
        q, k, v, out = (torch.as_tensor(PointerTensor(*item), device="cuda") for item in spec)
        if out.data_ptr() != O:
            raise ValueError("West FA2 output lost preallocated pointer ownership")
        result = flash_attn_2_cuda.fwd(q, k, v, out, None, 0., softmax_scale, False, -1, -1, 0., False, None)
        if result[0].data_ptr() != O:
            raise ValueError("Thor FA2 did not write the preallocated West output")

    adapter = ModuleType("flash_rt.flash_rt_fa2")
    adapter.fwd_fp16 = fwd_fp16
    flash_rt.flash_rt_fa2 = adapter
    sys.modules[adapter.__name__] = adapter
    return {"implementation": "Thor FlashAttention-2 fwd with explicit output tensor",
            "package_version": flash_attn.__version__, "binary_path": flash_attn_2_cuda.__file__,
            "binary_sha256": file_sha(flash_attn_2_cuda.__file__)}

def prepare_overlay(west, upstream, a16, out, catalog):
    sys.path.insert(0, str(a16))
    from thor_a16_pi05_optin import activate, declarations

    activate(a16, a16 / "capsule", out, "gr-cog-sm110a-catalog", 156)
    if catalog is None:
        catalog = a16 / "gr-cog-sm110a-catalog/catalog.json"
    os.environ["FLASHRT_FRAGMENT_CATALOG"] = str(catalog)
    target = out / "flashrt-opt-in/flash_rt"
    core = upstream / "flash_rt"
    for source in core.rglob("*"):
        if "__pycache__" in source.parts:
            continue
        dest = target / source.relative_to(core)
        if source.is_dir():
            dest.mkdir(parents=True, exist_ok=True)
        elif not dest.exists():
            dest.symlink_to(source.resolve())
    provenance = json.loads((west / "west-source-sha256.json").read_text())
    relative = "runtime/FlashRT/flash_rt/"
    for name, expected in provenance.items():
        source = west / name
        if file_sha(source) != expected:
            raise ValueError(f"Changed Xubo West source: {name}")
        if name.startswith(relative):
            dest = target / name[len(relative):]
            if dest.is_symlink():
                dest.unlink()
            with dest.open("xb") as stream:
                stream.write(source.read_bytes())
    import flash_rt
    import flash_rt.flash_rt_kernels as kernels

    fa2 = install_fa2(flash_rt)
    stage_code = west / "code/groot/groot_sbq.py"
    aux_code = west / "code/groot/groot_upstream.py"
    namespace = {"Counter": Counter, "torch": torch, "F": F, "hashlib": hashlib, "json": json,
                 "np": np, "digest": array_sha, "time": time, "Path": Path, "os": os,
                 "action_array": lambda _, value: groot_actions(value), "NATIVE_DTYPE": torch.bfloat16}
    namespace.update(declarations(aux_code, {"AuxAdapter"}, namespace))
    route = declarations(stage_code, {"host_tensor", "release_aux", "session_class"}, namespace)
    record = {
        "west_exact_source_sha256": provenance,
        "xubo_sbq_adapter_sha256": file_sha(stage_code), "xubo_aux_adapter_sha256": file_sha(aux_code),
        "sm110a_fused_core": {"path": str(Path(kernels.__file__).resolve()), "sha256": file_sha(kernels.__file__)},
        "attention_device_adapter": fa2,
    }
    return route, record, file_sha(catalog)
