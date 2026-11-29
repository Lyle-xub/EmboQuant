"""Load the archived CogACT residual/normalization scheduler on SM110a."""
import ast
import ctypes as ct
import hashlib
from types import SimpleNamespace

import torch
from west_cog_slice_dit import pointwise,short_attention


def install(pipeline,out):
    source=out/"qg128_port_model_fusions.py"
    if hashlib.sha256(source.read_bytes()).hexdigest()!="8a886da42b08ff878f34d0f5e38962a7eb2d7b902590f10766b2818401a05c7e":
        raise ValueError("Original CogACT fused action scheduler changed")
    # The archived file also imports the x86-only GR00T projection backend.
    # This function's only globals are torch and the CUDA status-check helper.
    tree=ast.parse(source.read_text())
    tree.body=[f for f in tree.body if isinstance(f,ast.FunctionDef) and f.name=="cogact_action_chain"]
    def call(fn,*args):
        code=fn(*args)
        if code: raise RuntimeError(f"5090 residual chain failed with CUDA status {code}")
    env=dict(torch=torch,call=call)
    exec(compile(tree,str(source),"exec"),env)
    p,i=ct.c_void_p,ct.c_int
    fn=ct.CDLL(str(out/"action-chain.so")).qg128_cogact_resnorm
    fn.argtypes=[p]*6+[i]*8+[ct.c_float,p]
    fn.restype=i
    port=SimpleNamespace(cogact_resnorm=fn,action_chain_checks={})
    env["cogact_action_chain"](pipeline,port,short_attention,pointwise)
    return port.action_chain_checks
