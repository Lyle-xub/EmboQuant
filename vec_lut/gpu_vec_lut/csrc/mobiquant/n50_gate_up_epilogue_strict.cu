// Separate FP32 GELU implementation: native tanh, no libdevice explicit FMA.
// Same GELU(tanh) formula; approximation/rounding errors tested and reported.
__device__ __forceinline__ float round_bf16(float x){
 unsigned u=__float_as_uint(x);return __uint_as_float((u+0x7fffu+((u>>16)&1u))&0xffff0000u);
}
// Float model uses exact FP32 boundaries. Native-mixed comparison explicitly
// rounds Gate/Up, GELU output and product like the original BF16 model.
extern "C" __global__ void amv_gate_up_epilogue(const float* GU,float* H,int size,int bf16_boundary){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=size)return;
 float g=GU[2*i],u=GU[2*i+1];
 if(bf16_boundary){g=round_bf16(g);u=round_bf16(u);}
 float z=.7978845608028654f*(g+.044715f*g*g*g),t;
 asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(z));
 float a=.5f*g*(1.0f+t);
 if(bf16_boundary)a=round_bf16(a);
 float h=a*u;H[i]=bf16_boundary?round_bf16(h):h;
}
