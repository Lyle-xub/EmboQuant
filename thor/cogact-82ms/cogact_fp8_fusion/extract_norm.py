"""Compile the pinned BF16-to-FP8 original device quantizer without unrelated model kernels."""
import hashlib
from pathlib import Path
import sys

source,out=map(Path,sys.argv[1:])
raw=source.read_bytes()
if hashlib.sha256(raw).hexdigest()!="618755fd22fd2338556e286b7419c26d77b1249df9af10ae2a42bbdc55f1a310":
    raise ValueError("Expected the pinned FlashRT quantize.cu revision")
txt=raw.decode()
names=("template<typename T>\n__global__ void absmax_kernel(",
       "template<typename T>\n__global__ void quantize_fp8_kernel_generic(",
       "__global__ void compute_scale_kernel(","void quantize_fp8_device(")
pieces=['#include "common.cuh"']
for prefix in names:
    begin=txt.index(prefix)
    pos=txt.index("{",begin)
    depth=1
    while depth:
        pos+=1
        depth+=(txt[pos]=="{")-(txt[pos]=="}")
    pieces.append(txt[begin:pos+1])
pieces.append('extern "C" void rtx_norm_reference(const __nv_bfloat16* x, __nv_fp8_e4m3* y, '
              'float* gain,int n,cudaStream_t stream) {quantize_fp8_device(x,y,gain,n,stream);}')
out.write_text("\n".join(pieces)+"\n")
