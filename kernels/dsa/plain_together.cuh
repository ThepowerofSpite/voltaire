#pragma once
// The plain BF16 projections of a sparse block in one launch, for 1 to 8 rows. Needs kernels/common/common.cuh; used by models/mistral5/dsa.cu only.
// A warp computes one output row for all inputs as vf_bf16_gemv_kernel does: same lanes, same order, same warp sum, so the same bits. What is new: the output rows of several matrices stand behind each
// other in one grid. Their five launches are short, so most of their time was starting them one after the other.
// VF_PLAIN_TOGETHER=0: a launch for each matrix, as in engine-b54. Any other value but 1 ends the program. More than 8 rows: the launches as before in both cases.
#include <atomic>
#include <cstdio>
#include <cstdlib>
namespace m5 {
inline int plain_together_asked(const char* e) { return !e ? 1 : (*e=='0'||*e=='1')&&!e[1] ? *e-'0' : -1; }   // -1: not a value
inline int& plain_together_value() {
    static int v=[] { const char* e=getenv("VF_PLAIN_TOGETHER"); const int n=plain_together_asked(e); if(n<0) { fprintf(stderr,"VF_PLAIN_TOGETHER is \"%s\", it can be 0 or 1\n",e); exit(2); } return n; }();
    return v;
}
inline std::atomic<size_t> plain_together_taken{0};                        // sparse blocks so far; two host threads count
struct PlainPart { const uint16_t *x,*w; uint16_t* y; int rows; };         // y[M][rows] = x[M][K] times w[rows][K]. rows 0: nothing to do
struct PlainParts { PlainPart at[5]; };
template<int MMAX> __global__ void __launch_bounds__(256,2) plain_together_kernel(const PlainParts p,int M,int K) {
    extern __shared__ uint16_t plain_sx[]; const int tid=threadIdx.x,lane=tid&31; int b=blockIdx.x,i=0; while(b>=(p.at[i].rows+7)/8) b-=(p.at[i++].rows+7)/8;
    const PlainPart a=p.at[i]; for(int j=tid;j<M*K;j+=256) plain_sx[j]=a.x[j];
    __syncthreads(); const int row=b*8+(tid>>5); if(row>=a.rows) return;
    const uint16_t* w=a.w+size_t(row)*K; float acc[MMAX];
#pragma unroll
    for(int m=0;m<MMAX;++m) acc[m]=0.f;
    for(int base=lane*2;base<K;base+=64) {
        const uint32_t v=*reinterpret_cast<const uint32_t*>(w+base); const float w0=vf_bf16_to_f32(uint16_t(v&0xFFFF)),w1=vf_bf16_to_f32(uint16_t(v>>16));
#pragma unroll
        for(int m=0;m<MMAX;++m) if(m<M) { const uint32_t u=*reinterpret_cast<const uint32_t*>(plain_sx+size_t(m)*K+base); acc[m]=fmaf(w0,vf_bf16_to_f32(uint16_t(u&0xFFFF)),acc[m]); acc[m]=fmaf(w1,vf_bf16_to_f32(uint16_t(u>>16)),acc[m]); }
    }
#pragma unroll
    for(int m=0;m<MMAX;++m) if(m<M) { const float v=vf_common_warp_sum(acc[m]); if(!lane) a.y[size_t(m)*a.rows+row]=vf_bf16_rne(v); }
}
// Exactly where vf_bf16_linear takes its kernel for up to 8 rows; above, and with VF_ROWS_LARGE=1, that function has other bits and stays
inline bool plain_together_takes(int M,int K) { return plain_together_value()&&M>=1&&M<=8&&!vf_rows_large()&&K%64==0&&size_t(M)*K*2<=48*1024; }
inline void plain_together(const PlainParts& p,int M,int K,cudaStream_t st) {
    int blocks=0; for(const PlainPart& a:p.at) blocks+=(a.rows+7)/8;
    const size_t sh=size_t(M)*K*2; ++plain_together_taken;
    if(M==1) plain_together_kernel<1><<<blocks,256,sh,st>>>(p,M,K); else if(M<=4) plain_together_kernel<4><<<blocks,256,sh,st>>>(p,M,K); else plain_together_kernel<8><<<blocks,256,sh,st>>>(p,M,K);
}
}
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
