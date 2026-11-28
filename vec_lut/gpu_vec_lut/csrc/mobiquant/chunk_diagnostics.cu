// Deliberately unfused decomposition for measurement, not a production speedup.
// Raw slice/group dots are materialized; this extra traffic changes the workload.
extern "C" __global__ void amv_chunk_probe_raw(
 const float* L,const unsigned char* P,const int* Depth,float* Raw,
 int N,int M,int K,int NP){
 int n=blockIdx.y*32+threadIdx.x%32,m=blockIdx.x*4+threadIdx.x/32;
 int B=(K+127)/128,T=(K+3)/4,b=blockIdx.z;
 if(n>=N||m>=M)return;
 for(int e=0;e<Depth[0];++e){float acc=0;
  for(int j=0;j<32&&b*32+j<T;++j){int t=b*32+j;unsigned c=P[(e*T+t)*M+m];
   acc+=L[(t*32+(c&15))*NP+n]+L[(t*32+16+(c>>4))*NP+n];}
  Raw[((e*B+b)*M+m)*N+n]=acc;
 }
}
extern "C" __global__ void amv_chunk_probe_affine(
 const float* Raw,const float* U,const float* S,const float* A,const float* Bias,
 const int* Depth,float* Partial,int N,int M,int K,int NP,int Splits){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=N*M)return;
 int n=i/M,m=i%M,B=(K+127)/128,first=B*blockIdx.y/Splits,last=B*(blockIdx.y+1)/Splits;
 float v=blockIdx.y==0&&Bias?Bias[m]:0;
 for(int b=first;b<last;++b)for(int e=0;e<Depth[0];++e){int si=(e*M+m)*B+b;
  v+=S[si]*Raw[((e*B+b)*M+m)*N+n]+A[si]*U[b*NP+n];}
 Partial[blockIdx.y*N*M+i]=v;
}
