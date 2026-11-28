"""Small, deterministic launch set for compute-sanitizer memcheck/racecheck."""
from pathlib import Path
import sys
import argparse
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from gpu_vec_lut import pack_weights, vec_lut_mm, direct_ternary_mm, FusedConfig
from gpu_vec_lut.v2 import V2Config, fused_v2

parser=argparse.ArgumentParser()
parser.add_argument("--quick",action="store_true",help="Short K for instrumented race/sync checks")
args=parser.parse_args()

if not torch.cuda.is_available():
    raise SystemExit("NOT RUN: no usable CUDA GPU")
torch.backends.cuda.matmul.allow_tf32 = False
torch.manual_seed(812)
for g in (3,4,5):
    shapes=((1,1,1),(7,33,17),(33,67,127),(65,5,17)) if args.quick else ((1,1,1),(7,129,1027),(33,67,127),(65,5,17))
    for n,m,k in shapes:
        x = torch.randint(-2,3,(n,k),device="cuda").float()
        w = torch.randint(-1,2,(m,k),device="cuda",dtype=torch.int8)
        p = pack_weights(w,g)
        expected = x @ w.float().T
        for impl in ("direct_naive","direct_tiled","direct_split","direct_tuned"):
            torch.testing.assert_close(direct_ternary_mm(x,p,impl=impl),expected,rtol=0,atol=0)
        for impl in ("global_lut","fused_v1","fused_tiled","fused_s2","fused_topo","fused_staged","fused_fp16lut",
                     "fused_v2_full","fused_factorized","fused_batched","fused_coalesced","fused_split","fused_fast"):
            torch.testing.assert_close(vec_lut_mm(x,p,impl=impl),expected,rtol=0,atol=0)
        for cfg in (FusedConfig(8,4,2,builder="topo"), FusedConfig(64,128,1,row_major=True),
                    FusedConfig(16,32,2,row_major=True,lut_dtype="float16")):
            torch.testing.assert_close(vec_lut_mm(x,p,impl="fused_tiled",config=cfg),expected,rtol=0,atol=0)
        for cfg in (V2Config(4,512,4,True,True,16,True),
                    V2Config(8,128,4,True,False,16,True)):
            torch.testing.assert_close(fused_v2(x,p,cfg),expected,rtol=0,atol=0)
torch.cuda.synchronize()
print("All probe outputs match; sanitizer status must be read from the external tool log.")
