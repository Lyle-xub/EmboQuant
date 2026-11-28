// EXPERIMENTAL: Action-Chunk aligned vector LUT (factorized base-4, g=4).
// Each warp has 32 action-token lanes and a shared output-channel index.
// This is an alternative to the existing warp-lanes=output-channels kernels.
// A single [T,32,Npad] global LUT is built once per layer invocation and
// reused by ALL output-channel CTAs and ALL active MoBiSlices.
// No assumption of persistent LUT reuse across denoising steps: X changes.
#ifndef AMV_CHUNK_WARPS
#define AMV_CHUNK_WARPS 4
#endif
#ifndef AMV_CHUNK_OUTS_PER_WARP
#define AMV_CHUNK_OUTS_PER_WARP 2
#endif

extern "C" __global__ void amv_chunk_vec_build(
    const float* __restrict__ XT,
    float* __restrict__ L,
    int N, int K, int Npad) {
  const int t = int(blockIdx.x), n = int(threadIdx.x);
  if (n >= Npad) return;  // Block launched with Npad threads, <= 64 in v1.
  const int k = t * 4;
  const float x0 = (n < N && k     < K) ? XT[(k    )*N+n] : 0.0f;
  const float x1 = (n < N && k + 1 < K) ? XT[(k + 1)*N+n] : 0.0f;
  const float x2 = (n < N && k + 2 < K) ? XT[(k + 2)*N+n] : 0.0f;
  const float x3 = (n < N && k + 3 < K) ? XT[(k + 3)*N+n] : 0.0f;
  #pragma unroll
  for (int idx = 0; idx < 16; ++idx) {
    L[(t*32 + idx)*Npad + n] = float(idx & 3)*x0 + float(idx >> 2)*x1;
    L[(t*32 + 16 + idx)*Npad + n] = float(idx & 3)*x2 + float(idx >> 2)*x3;
  }
}

extern "C" __global__ void amv_chunk_vec_sum(
    const float* __restrict__ XT,
    float* __restrict__ U,
    int N, int K, int QG, int Npad) {
  const int b = int(blockIdx.x), n = int(threadIdx.x);
  if (n >= Npad) return;
  float total = 0.0f;
  if (n < N) {
    for (int j = 0; j < QG && b*QG+j < K; ++j)
      total += XT[(b*QG+j)*N+n];
  }
  U[b*Npad+n] = total;
}

extern "C" __global__ void amv_chunk_vec_lookup(
    const float* __restrict__ L,
    const float* __restrict__ U,
    const unsigned char* __restrict__ P,
    const float* __restrict__ S,
    const float* __restrict__ A,
    const float* __restrict__ Bias,
    const int* __restrict__ Depth,
    float* __restrict__ Output,
    int N, int M, int K, int E, int QG, int Npad, int Splits) {
  constexpr int C = AMV_CHUNK_OUTS_PER_WARP;
  const int warp = int(threadIdx.x) / 32;
  const int lane = int(threadIdx.x) % 32;
  const int n = int(blockIdx.y)*32 + lane;
  if (n >= N) return; // no inter-thread sync in lookup phase
  const int B = (K + QG - 1)/QG, T = (K + 3)/4, TG = QG/4;
  const int first = (B*int(blockIdx.z))/Splits;
  const int last  = (B*(int(blockIdx.z)+1))/Splits;
  const int depth = Depth[0];
  // Depth supplied by a verified chunk plan. Avoid silently computing a wrong
  // prefix when the input is invalid; the Python planner enforces 1 <= depth <= E.
  if (depth < 1 || depth > E) return;
  float accum[C];
  #pragma unroll
  for (int c=0;c<C;++c) {
    const int m=int(blockIdx.x)*(AMV_CHUNK_WARPS*C) + warp + c*AMV_CHUNK_WARPS;
    accum[c]=(m<M && blockIdx.z==0 && Bias) ? Bias[m] : 0.0f;
  }
  for (int b=first;b<last;++b) {
    const float sumX=U[b*Npad+n];
    for (int e=0;e<depth;++e) {
      float raw[C]={};
      #pragma unroll
      for (int c=0;c<C;++c) {
        const int m=int(blockIdx.x)*(AMV_CHUNK_WARPS*C)+warp+c*AMV_CHUNK_WARPS;
        if (m >= M) continue;
        float local=0.0f;
        for (int j=0;j<TG && b*TG+j<T;++j) {
          const int t=b*TG+j;
          const unsigned code=P[(e*T+t)*M+m];  // broadcast within warp
          const float a=L[(t*32+(code&15))*Npad+n];
          const float h=L[(t*32+16+(code>>4))*Npad+n];
          local += a + h;
        }
        raw[c]=local;
        const int idx=(e*M+m)*B+b;
        accum[c]+=S[idx]*raw[c]+A[idx]*sumX;
      }
    }
  }
  #pragma unroll
  for(int c=0;c<C;++c) {
    const int m=int(blockIdx.x)*(AMV_CHUNK_WARPS*C)+warp+c*AMV_CHUNK_WARPS;
    if(m<M) Output[(int(blockIdx.z)*N+n)*M+m]=accum[c];
  }
}

extern "C" __global__ void amv_chunk_vec_reduce(
    const float* __restrict__ P,
    float* __restrict__ Y,
    int size,int splits) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i<size) {float total=0;for(int s=0;s<splits;++s)total+=P[s*size+i];Y[i]=total;}
}
