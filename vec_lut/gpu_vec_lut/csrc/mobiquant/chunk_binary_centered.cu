// Centered Binary8: 128 entries using complement antisymmetry.
// F(i)=sum_j (2*bit_j(i)-1)*X_j with bit7=0; F(~i)=-F(i).
// q dot X = 0.5*F(low) + F(high) + 1.5*sum(X).
// Generic affine becomes offset+1.5*scale. Official beta=(2-z0)*s0.
// Still two shared lookups per eight K/Slice; signs/index math are not free.
// A warp reads one common weight index, bank(address) == lane for NT=32/64.
// No layer-global LUT. All padded lanes participate in every CTA barrier.
extern "C" __global__ void amv_chunk_binary(
 const float* __restrict__ X,const unsigned short* __restrict__ P,
 const float* __restrict__ S,const float* __restrict__ A,const float* __restrict__ Bias,
 const int* __restrict__ Depth,float* Y,int N,int M,int K,int E,int Splits){
 constexpr int R=CB_NT/32,C=CB_C;
 extern __shared__ float Buffer[];
 float* L=Buffer;float* U=Buffer+CB_KT*128*CB_NT;
 const int lane=threadIdx.x%32,w=threadIdx.x/32,nb=blockIdx.y*CB_NT;
 const int mb=blockIdx.x*CB_W*C+w,T=(K+7)/8,B=(K+127)/128,depth=Depth[0];
 const int first=B*blockIdx.z/Splits,last=B*(blockIdx.z+1)/Splits;
 float acc[R][C];
 #pragma unroll
 for(int r=0;r<R;++r){
   #pragma unroll
   for(int c=0;c<C;++c){int m=mb+c*CB_W;acc[r][c]=Bias&&m<M&&blockIdx.z==0?Bias[m]:0;}
 }
 for(int b=first;b<last;++b){
   float usum[R]={};
   #if CB_FOLD
   float raw[1][R][C]={};
   #else
   float raw[4][R][C]={};
   #endif
   for(int start=0;start<16;start+=CB_KT){
     #if CB_BUILD==0
     for(int tile=w;tile<CB_KT;tile+=CB_W){
       const int t=b*16+start+tile;
       #pragma unroll
       for(int r=0;r<R;++r){const int n=nb+lane+32*r;float x[8];
         #pragma unroll
         for(int j=0;j<8;++j){int k=t*8+j;x[j]=n<N&&k<K?X[k*N+n]:0;usum[r]+=x[j];}
         for(int idx=0;idx<128;++idx){float v=0;
           #pragma unroll
           for(int j=0;j<8;++j)v+=float((idx>>j)&1)*x[j];
           float sx=0;
           #pragma unroll
           for(int j=0;j<8;++j)sx+=x[j];
           L[(tile*128+idx)*CB_NT+lane+32*r]=2.0f*v-sx;
         }
       }
     }
     #else
     // All warps share table construction. Constant low-half subsets avoid
     // recomputing eight products per entry; each table address has one writer.
     const int tile=w%CB_KT,part=w/CB_KT,parts=CB_W/CB_KT,t=b*16+start+tile;
     #pragma unroll
     for(int r=0;r<R;++r){const int n=nb+lane+32*r;float x[8];
       #pragma unroll
       for(int j=0;j<8;++j){int k=t*8+j;x[j]=n<N&&k<K?X[k*N+n]:0;if(part==0)usum[r]+=x[j];}
       float sx=0;
       #pragma unroll
       for(int j=0;j<8;++j)sx+=x[j];
       for(int hi=part;hi<8;hi+=parts){
         float hv=0;
         #pragma unroll
         for(int j=0;j<4;++j)hv+=float((hi>>j)&1)*x[j+4];
         #pragma unroll
         for(int lo=0;lo<16;++lo){
           float lv=0;
           #pragma unroll
           for(int j=0;j<4;++j)lv+=float((lo>>j)&1)*x[j];
           L[(tile*128+16*hi+lo)*CB_NT+lane+32*r]=2.0f*(lv+hv)-sx;
         }
       }
     }
     #endif
     if(start+CB_KT==16){
       #pragma unroll
       for(int r=0;r<R;++r)U[w*CB_NT+lane+32*r]=usum[r];
     }
     __syncthreads();
     #pragma unroll
     for(int e=0;e<4;++e)if(e<depth&&e<E){
       #pragma unroll
       for(int c=0;c<C;++c){const int m=mb+c*CB_W;
         if(m<M){
           #pragma unroll
           for(int tile=0;tile<CB_KT;++tile){const int t=b*16+start+tile;
             if(t<T){const unsigned code=P[(e*T+t)*M+m];
               #pragma unroll
               for(int r=0;r<R;++r){const int n=lane+32*r;
                 const unsigned lo=code&255,hi=code>>8;
                 const unsigned li=(lo&128)?(~lo&127):lo,hiidx=(hi&128)?(~hi&127):hi;
                 const float ls=(lo&128)?-0.5f:0.5f,hs=(hi&128)?-1.0f:1.0f;
                 float v=ls*L[(tile*128+li)*CB_NT+n]+hs*L[(tile*128+hiidx)*CB_NT+n];
                 #if CB_FOLD
                 const float factor=e==0?1.0f:e==1?0.25f:e==2?0.0625f:0.015625f;
                 raw[0][r][c]+=v*factor;
                 #else
                 raw[e][r][c]+=v;
                 #endif
               }
             }
           }
         }
       }
     }
     __syncthreads();
   }
   float total[R]={};
   #pragma unroll
   for(int r=0;r<R;++r){
     #pragma unroll
     for(int i=0;i<CB_W;++i)total[r]+=U[i*CB_NT+lane+32*r];
   }
   #pragma unroll
   for(int c=0;c<C;++c){const int m=mb+c*CB_W;if(m<M){
     #if CB_FOLD
     const float s=S[b*M+m],z=A[b*M+m];float beta=(2.0f-z)*s;
     #pragma unroll
     for(int r=0;r<R;++r)acc[r][c]+=s*raw[0][r][c]+beta*total[r];
     #else
     #pragma unroll
     for(int e=0;e<4;++e)if(e<depth&&e<E){
       const float s=S[(e*B+b)*M+m],a=A[(e*B+b)*M+m]+1.5f*s;
       #pragma unroll
       for(int r=0;r<R;++r)acc[r][c]+=s*raw[e][r][c]+a*total[r];
     }
     #endif
   }}
   __syncthreads(); // protect U before the next quantization group
 }
 #pragma unroll
 for(int r=0;r<R;++r){int n=nb+lane+32*r;if(n<N){
   #pragma unroll
   for(int c=0;c<C;++c){int m=mb+c*CB_W;if(m<M)Y[(blockIdx.z*N+n)*M+m]=acc[r][c];}
 }}
}
