extern "C" __global__ void amv_dense_route(const float* V,const unsigned char* Mask,const float* Bias,float* Y,int N,int M){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<N*M){int n=i/M,m=i%M;float v=0;
 for(int e=0;e<4;++e)if(!Mask||Mask[n*4+e])v+=V[(n*4+e)*M+m];
 Y[i]=v+(Bias?Bias[m]:0);}
}
