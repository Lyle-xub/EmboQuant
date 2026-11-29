"""Build the action I/O variants from the pinned grouped/shared-A Thor kernel."""

import argparse
from pathlib import Path


def prepare(source: str) -> str:
    def replace(original: str, new: str, count: int = 1) -> None:
        nonlocal source
        if source.count(original) != count:
            raise ValueError(f"The pinned Thor action kernel changed near {original!r}")
        source = source.replace(original, new)

    replace("#include <type_traits>", '#include <type_traits>\n#include "action_io.cuh"')
    replace("bool Fuse,bool Early>", "bool Fuse,bool Early,bool InputFp8>")
    replace("bf* y,float* scratch,int* blocks,int n,int k)",
            "void* y,float* scratch,int* blocks,int n,int k,float scale_a)")
    replace("    for (int i=threadIdx.x;i<16*(chunk/8);i+=W*32) {", """    if constexpr (InputFp8) {
        action_io::stage_e4m3(x, buffered, k, first, chunk, pitch, scale_a, W*32, M);
    } else {
        for (int i=threadIdx.x;i<16*(chunk/8);i+=W*32) {""")
    replace("""        const int r=i/(chunk/8),d=8*(i%(chunk/8));
        const bool live=r<M;
        const bf* source=live?x+r*k+first*128+d:x;
        cp_async_16(buffered+r*pitch+d,source,live);
    }
    asm volatile("cp.async.commit_group;\\ncp.async.wait_group 0;" ::);""",
            """            const int r=i/(chunk/8),d=8*(i%(chunk/8));
            const bool live=r<M;
            const bf* source=live?x+r*k+first*128+d:x;
            cp_async_16(buffered+r*pitch+d,source,live);
        }
        asm volatile("cp.async.commit_group;\\ncp.async.wait_group 0;" ::);
    }""")
    replace("y[pos/2]=geglu(", "static_cast<bf*>(y)[pos/2]=geglu(", count=2)
    replace("*reinterpret_cast<__nv_bfloat162*>(y+pos)=__floats2bfloat162_rn(lo,hi);",
            "action_io::store_fp16(y,pos,lo,hi);")
    replace("*reinterpret_cast<__nv_bfloat162*>(y+pos)=__floats2bfloat162_rn(a.x+b.x,a.y+b.y);",
            "action_io::store_fp16(y,pos,a.x+b.x,a.y+b.y);")
    replace("template<int D,int W,int Tiles,bool Fuse>", "template<int D,int W,int Tiles,bool Fuse,bool InputFp8>")
    replace("template<int D,bool Fuse>", "template<int D,bool Fuse,bool InputFp8>")
    replace("bf* y,float* temp,int* counters,", "void* y,float* temp,int* counters,")
    replace("bf* y,float* tmp,int* ctr,", "void* y,float* tmp,int* ctr,")
    replace("bool early,cudaStream_t stream)", "bool early,float scale_a,cudaStream_t stream)", count=2)
    replace("thor_action_register_gemm<D,W,Tiles,Fuse,false>",
            "thor_action_register_gemm<D,W,Tiles,Fuse,false,InputFp8>", count=2)
    replace("thor_action_register_gemm<D,W,Tiles,Fuse,true>",
            "thor_action_register_gemm<D,W,Tiles,Fuse,true,InputFp8>", count=2)
    replace("(x,packed,s,z,y,temp,counters,n,k)", "(x,packed,s,z,y,temp,counters,n,k,scale_a)")
    replace(",x,packed,s,z,y,temp,counters,n,k);", ",x,packed,s,z,y,temp,counters,n,k,scale_a);")
    replace("launch<D,W,T,Fuse>(x,p,s,z,y,tmp,ctr,n,k,split,early,stream)",
            "launch<D,W,T,Fuse,InputFp8>(x,p,s,z,y,tmp,ctr,n,k,split,early,scale_a,stream)")
    source = source[:source.index('extern "C" int thor_action_register(')]
    return source + """extern "C" int thor_action_register_fused(const void* x,const uint2* p,const __nv_bfloat16* s,
    const __nv_bfloat16* z,void* y,float* tmp,int* counters,int n,int k,int bits,int shape,int split,
    int input_fp8,float scale_a,cudaStream_t stream) {
    using namespace action_register;
    if (!x || !p || !s || !z || !y || n<=0 || k<=0 || k%128 || split<1 || split>k/128
        || (split>1 && (!tmp || !counters))) return cudaErrorInvalidValue;
    const auto* input = static_cast<const bf*>(x);
    #define RUN(D,F) return variant<D,false,F>(input,p,s,z,y,tmp,counters,n,k,shape,split,false,scale_a,stream)
    #define WIDTH(D) if (input_fp8) { RUN(D,true); } else { RUN(D,false); }
    switch (bits) {
        case 2: WIDTH(1);
        case 4: WIDTH(2);
        case 6: WIDTH(3);
        case 8: WIDTH(4);
        default: return cudaErrorInvalidValue;
    }
    #undef WIDTH
    #undef RUN
}
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(prepare(args.source.read_text()), newline="\n")
