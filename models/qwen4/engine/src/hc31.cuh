#pragma once
namespace vfhc31 {
using namespace nvcuda;
constexpr int M=272,K=8192,N=512;
template<int R,int C,int D,int P,int ORDER,int LIMIT=272> __global__ __launch_bounds__(128)
void kernel(const half* __restrict__ x,const half* __restrict__ w,float* __restrict__ y){
 constexpr int S=D+P, FR=R/32,FC=C/32, LX=R*D/1024, LW=C*D/1024;
 static_assert(LX>=1&&LW>=1);
 __shared__ __align__(32) half sh[2][(R+C)*S];

 int l=threadIdx.x,warp=l>>5;
 int r=(ORDER ? blockIdx.x : blockIdx.y)*R;
 int c=(ORDER ? blockIdx.y : blockIdx.x)*C;
 int row=(warp/2)*R/2,col=(warp%2)*C/2;
 using A=wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major>;
 using B=wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::col_major>;
 wmma::fragment<wmma::accumulator,16,16,16,float> acc[FR][FC];
 #pragma unroll
 for(int i=0;i<FR;i++)for(int j=0;j<FC;j++)wmma::fill_fragment(acc[i][j],0.f);
 uint4 ax[LX],bw[LW];
 int off=l%(D/8)*8, rr=l/(D/8);
 #pragma unroll
 for(int i=0;i<LX;i++)ax[i]=*(const uint4*)(x+(r+rr+i*1024/D)*K+off);
 #pragma unroll
 for(int i=0;i<LW;i++){
  int idx=c+rr+i*1024/D;
  bw[i]=idx<LIMIT?*(const uint4*)(w+idx*K+off):uint4{};
 }
 #pragma unroll 2
 for(int k=0;k<K;k+=D){
   half* a=sh[(k/D)&1];half* b=a+R*S;
   #pragma unroll
   for(int i=0;i<LX;i++)*(uint4*)(a+(rr+i*1024/D)*S+off)=ax[i];
   #pragma unroll
   for(int i=0;i<LW;i++)*(uint4*)(b+(rr+i*1024/D)*S+off)=bw[i];
   __syncthreads();
   if(k+D<K){
    #pragma unroll
    for(int i=0;i<LX;i++)ax[i]=*(const uint4*)(x+(r+rr+i*1024/D)*K+k+D+off);
    #pragma unroll
    for(int i=0;i<LW;i++){
     int idx=c+rr+i*1024/D;
     bw[i]=idx<LIMIT?*(const uint4*)(w+idx*K+k+D+off):uint4{};
    }
   }
   #pragma unroll
   for(int t=0;t<D;t+=16){
    A X[FR];B W[FC];
    #pragma unroll
    for(int i=0;i<FR;i++)wmma::load_matrix_sync(X[i],a+(row+16*i)*S+t,S);
    #pragma unroll
    for(int i=0;i<FC;i++)wmma::load_matrix_sync(W[i],b+(col+16*i)*S+t,S);
    #pragma unroll
    for(int i=0;i<FR;i++)for(int j=0;j<FC;j++)wmma::mma_sync(acc[i][j],X[i],W[j],acc[i][j]);
   }
 }
 #pragma unroll
 for(int i=0;i<FR;i++)for(int j=0;j<FC;j++){
   int dst=c+col+16*j;
   if(dst<M)wmma::store_matrix_sync(y+(r+row+16*i)*M+dst,acc[i][j],M,wmma::mem_row_major);
 }
}


}
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
