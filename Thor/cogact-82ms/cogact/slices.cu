#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

// QG128 little-endian 2-bit digits, physically transposed once at load time.
// A thread owns one 16-weight word in one output row. Padding is never read by GEMM.
__global__ void cogact_qg128_to_bf16(const uint32_t* planes, const __nv_bfloat16* scale,
    const __nv_bfloat16* center, __nv_bfloat16* out, const int* selected,
    const int* cached, int* receipt, int n, int k) {
    const int bits = *selected;
    const int start = blockIdx.x * blockDim.x + threadIdx.x;
    if (start == 0 && receipt) *receipt = bits;
    if (cached && *cached == bits) return;
    const int kw = (k + 15) / 16, words = n * kw;
    const int depth = bits / 2;
    if (depth < 1 || depth > 4) return;
    const float unit = 1.f / float(1 << (2*(depth-1)));
    for (int word=start; word<words; word+=gridDim.x*blockDim.x) {
        const int row = word / kw, offset = (word % kw) * 16;
        const int group = row * ((k + 127) / 128) + offset / 128;
        const float s = __bfloat162float(scale[group]), c = __bfloat162float(center[group]);
        uint32_t digits[4] = {};
        for (int i=0; i<depth; ++i) digits[i] = planes[i * words + word];
        union { __nv_bfloat16 a[8]; uint4 vec; } packet;
        for (int j=0; j<16; ++j) {
            unsigned code = 0;
            for (int i=0; i<depth; ++i) code = (code << 2) | ((digits[i] >> (2*j)) & 3u);
            const auto value = __float2bfloat16_rn(fmaf(float(code)*unit-(2.f-.5f*unit), s, c));
            if ((k & 7) == 0) {
                packet.a[j%8] = value;
                if (j%8 == 7 && offset+j < k)
                    reinterpret_cast<uint4*>(out)[(row*k+offset+j-7)/8] = packet.vec;
            } else if (offset+j < k) out[row*k+offset+j] = value;
        }
    }
}

extern "C" int cogact_decode(const uint32_t* words, const __nv_bfloat16* scale,
    const __nv_bfloat16* center,__nv_bfloat16* out,const int* selected,
    const int* cached,int* receipt,int n,int k,cudaStream_t stream) {
    const int blocks = (n*((k+15)/16)+255)/256;
    cogact_qg128_to_bf16<<<blocks>768?768:blocks,256,0,stream>>>(
        words,scale,center,out,selected,cached,receipt,n,k);
    return int(cudaGetLastError());
}

__global__ void cogact_qkv_rope(const __nv_bfloat16* qkv,const __nv_bfloat16* cos,
    const __nv_bfloat16* sin,__nv_bfloat16* out,int tokens,int heads,int dim) {
    const int count=tokens*heads*dim;
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<count;i+=gridDim.x*blockDim.x) {
        const int lane=i%dim, head=(i/dim)%heads, token=i/(dim*heads);
        const int offset=(token*3*heads+head)*dim;
        const int other=(lane+dim/2)%dim;
        const int dest=(head*tokens+token)*dim+lane;
        const __nv_bfloat16 c=cos[token*dim+lane], s=sin[token*dim+lane];
        #pragma unroll
        for(int p=0;p<2;++p) {
            const __nv_bfloat16* x=qkv+offset+p*heads*dim;
            const __nv_bfloat16 rot=lane<dim/2?__ushort_as_bfloat16(__bfloat16_as_ushort(x[other])^0x8000u):x[other];
            // HF materializes both BF16 products before adding them. Explicit
            // round-to-nearest intrinsics prohibit BF16 FMA contraction here.
            out[p*count+dest]=__hadd_rn(__hmul_rn(x[lane],c),__hmul_rn(rot,s));
        }
        out[2*count+dest]=qkv[offset+2*heads*dim+lane];
    }
}

extern "C" int cogact_rope(const __nv_bfloat16* qkv,const __nv_bfloat16* cos,
    const __nv_bfloat16* sin,__nv_bfloat16* out,int tokens,int heads,int dim,cudaStream_t stream) {
    const int blocks=(tokens*heads*dim+255)/256;
    cogact_qkv_rope<<<blocks,256,0,stream>>>(qkv,cos,sin,out,tokens,heads,dim);
    return int(cudaGetLastError());
}

__global__ void cogact_rotary_pairs(__nv_bfloat16* qkv,const __nv_bfloat16* cos,const __nv_bfloat16* sin,
                                    int tokens,int heads,int dim) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    const int half=dim/2;
    if(i>=tokens*heads*half) return;
    const int lane=i%half,head=(i/half)%heads,token=i/(heads*half);
    const int j=(token*3*heads+head)*dim+lane;
    const int pos=token*dim+lane;
    for(int part=0;part<2;part++) {
        auto* pair=qkv+j+part*heads*dim;
        const auto a=pair[0],b=pair[half];
        const auto neg_b=__ushort_as_bfloat16(__bfloat16_as_ushort(b)^0x8000u);
        pair[0]=__hadd_rn(__hmul_rn(a,cos[pos]),__hmul_rn(neg_b,sin[pos]));
        pair[half]=__hadd_rn(__hmul_rn(b,cos[pos+half]),__hmul_rn(a,sin[pos+half]));
    }
}

extern "C" int cogact_rope_in_place(__nv_bfloat16* qkv,const __nv_bfloat16* cos,const __nv_bfloat16* sin,
                                    int tokens,int heads,int dim,cudaStream_t stream) {
    if (!qkv || !cos || !sin || tokens<=0 || heads<=0 || dim!=128) return cudaErrorInvalidValue;
    const int blocks=(tokens*heads*(dim/2)+255)/256;
    cogact_rotary_pairs<<<blocks,256,0,stream>>>(qkv,cos,sin,tokens,heads,dim);
    return int(cudaGetLastError());
}

__global__ void cogact_rgb_normalize(const uint8_t* a,const uint8_t* b,const float* table,
                                     float* outputs,int pixels) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=pixels) return;
    for (int channel=0;channel<3;++channel) {
        outputs[channel*pixels+i]=table[channel*256+a[i*3+channel]];
        outputs[(3+channel)*pixels+i]=table[(3+channel)*256+b[i*3+channel]];
    }
}
extern "C" int cogact_rgb(const uint8_t* a,const uint8_t* b,const float* lut,float* out,
                          int pixels,cudaStream_t stream) {
    cogact_rgb_normalize<<<(pixels+255)/256,256,0,stream>>>(a,b,lut,out,pixels);
    return int(cudaGetLastError());
}
