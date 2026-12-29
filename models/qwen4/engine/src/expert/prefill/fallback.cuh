#pragma once
// Optional specialized layer-1 TP2 fallback for the unchanged raw IQ1_M.
#include "../tpstripe/direct.cuh"
#include "ternary.cuh"
namespace vfexpert { namespace ternary {
namespace t=::vfexpert::tpstripe;
template<int P>
static __device__ __forceinline__ void project(const d::block_iq1_m* up,const d::block_iq1_m* gate,
            const U* x,const int* ids,float* out,const int* work,const U* grid) {
    int lane=threadIdx.x&31,row=blockIdx.x*4+threadIdx.x/32;
    const int e=ids[work[0]];
    float u[P]={},a[P]={};
    if(unsigned(e)<256u) {
        int base=e*2048+row*8;
#pragma unroll
        for(int i=lane;i<64;i+=32) {
            auto w=group(up[base+i/8],i&7),v=group(gate[base+i/8],i&7);
            int ul[P]={},uh[P]={},al[P]={},ah[P]={};
#pragma unroll
            for(int j=0;j<4;++j) {
                auto p=get(grid,w,j),q=get(grid,v,j);
#pragma unroll
                for(int k=0;k<P;++k) {
                    int slot=work[k];
                    if constexpr(P>4)slot=slot<0?0:slot;
                    const U* src=x+slot/8*576+i+128*j;
                    int lo=int(src[0]),hi=int(src[64]);
                    int &b=j<2?ul[k]:uh[k],&c=j<2?al[k]:ah[k];
                    b=__dp4a(int(p.hi),hi,__dp4a(int(p.lo),lo,b));
                    c=__dp4a(int(q.hi),hi,__dp4a(int(q.lo),lo,c));
                }
            }
#pragma unroll
            for(int k=0;k<P;++k) {
                int slot=work[k];
                if constexpr(P>4)slot=slot<0?0:slot;
                float dx=__uint_as_float(x[slot/8*576+i+512]);
                u[k]+=(w.d0*dx)*(score(w,ul[k],uh[k])*.125f);
                a[k]+=(v.d0*dx)*(score(v,al[k],ah[k])*.125f);
            }
        }
#ifdef VFE_DP_SCATTER
        ::vfexpert::butterfly::finish<32,256,true>(u,a,row,work,out);
        return;
#endif
#pragma unroll
        for(int k=0;k<P;++k){u[k]=d::reduce<32>(u[k]);a[k]=d::reduce<32>(a[k]);}
    }
    if(!lane) {
#pragma unroll
        for(int k=0;k<P;++k)
            if(work[k]>=0)out[work[k]*256+row]=d::silu_mul(a[k],u[k]);
    }
}
template<bool Stage,int P>
static __global__ __launch_bounds__(128) void jobs(const void* up,const void* gate,const U* x,
                                 const int* ids,float* out,const int* q) {
    const int count=q[0];
    if(blockIdx.y>=unsigned(count))return;
    __shared__ U table[Stage?2048:1];
    if constexpr(Stage) {
#pragma unroll
        for(int j=0;j<2048;j+=128)table[threadIdx.x+j]=d::iq1s_grid_gpu[threadIdx.x+j];
        __syncthreads();
    }
    const U* grid=Stage?table:d::iq1s_grid_gpu;
    auto w=static_cast<const d::block_iq1_m*>(up),g=static_cast<const d::block_iq1_m*>(gate);
    for(int i=blockIdx.y;i<count;i+=gridDim.y) {
        auto work=q+1+P*i;
#define VFE_I1(N) project<N>(w,g,x,ids,out,work,grid)
        if(work[1]<0)VFE_I1(1);
        else if(work[2]<0)VFE_I1(2);
        else if(work[3]<0)VFE_I1(3);
        else if constexpr(P==8) {
            if(work[4]<0)VFE_I1(4);
            else if(work[6]<0)VFE_I1(6);
            else VFE_I1(8);
        } else VFE_I1(4);
#undef VFE_I1
    }
}
constexpr bool four(int mode){return mode==6||mode==7||mode==9;}
inline void first(cudaStream_t s,int n,const float* x,const int* ids,const void* gate,const void* up,
                  float* out,void* scratch,int mode) {
    auto a=static_cast<U *>(scratch);
    auto q=reinterpret_cast<int *>(a+n*576);
    if(!mode) {
        auto raw=static_cast<d::Q8 *>(scratch);
        d::quantize<false><<<n*8,256,0,s>>>(x,nullptr,raw);
        d::schedule<<<1,256,0,s>>>(ids,n*8,q);
        d::tp_dispatch<2048,true>(s,n,29,up,gate,raw,ids,out,q);
        return;
    }
    t::prepare<64,false><<<n*8,256,0,s>>>(x,a);
    if(four(mode))t::schedule<<<1,256,0,s>>>(ids,n*8,q);
    else d::schedule<<<1,256,0,s>>>(ids,n*8,q);
    int y=mode==2?16:mode==3||mode==6?32:mode==4||mode==7?64:mode==8?128:n;
    const dim3 grid(64,y);
#define VFE_JOB(S,W) jobs<S,W><<<grid,128,0,s>>>(up,gate,a,ids,out,q)
    if(mode==1)VFE_JOB(false,8);
    else if(mode==9)VFE_JOB(false,4);
    else if(four(mode))VFE_JOB(true,4);
    else VFE_JOB(true,8);
#undef VFE_JOB
}
inline void launch(cudaStream_t stream,int n,const float* x,const int* ids,const void* gate,int tg,
                   const void* up,int tu,const void* down,int td,float* out,void* scratch,int mode) {
    if(!mode||n<=16||n>max_tokens||tg!=29||tu!=29||(td!=direct_iq2&&td!=2016)) {
        tplaunch(stream,n,x,ids,gate,tg,up,tu,down,td,out,scratch);
        return;
    }
    if(!x||!ids||!gate||!up||!down||!out||!scratch||mode<1||mode>9)
        d::invalid("ternary TP2 arguments");
    first(stream,n,x,ids,gate,up,out,scratch,mode);
    auto a=static_cast<d::Q8 *>(scratch);
    auto q=reinterpret_cast<int *>(a+n*64);
    d::quantize<false><<<n*8,256,0,stream>>>(out,nullptr,a);
    if(four(mode)) {
        dim3 grid(128,n*2);
#define VFE_I1_D(T) d::grouped<T,256,false,4,2><<<grid,128,0,stream>>>(down,nullptr,a,ids,out,q)
        if(td==direct_iq2)VFE_I1_D(d::IQ2Direct);
        else VFE_I1_D(d::Compact<d::block_iq2_xxs>);
#undef VFE_I1_D
    } else d::tp_dispatch<256,false>(stream,n,td,down,nullptr,a,ids,out,q);
}
} } // namespace vfexpert::ternary
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
