#pragma once
// Share a loaded index key across successive verification rows of one
// sequence. Keep the original per-row FP32 dot-product reduction order.
#include "prefill.cuh"
#ifndef VFQSA_F32
namespace vftemporal {
using vfqsa::detail::State;
template<int W,int Q> static __global__ void score(State m,int spans) {
    static_assert(W==8 || W==16 || W==32);
    static_assert(Q>=2 && Q<=4);
    constexpr int copies=32/W,block_keys=128/W;
    const int b=blockIdx.y/spans,t=(blockIdx.y-b*spans)*Q,first=b*m.p.T+t;
    const int rows=m.p.T-t<Q ? m.p.T-t : Q;
    const int last=vfqsa::detail::length(m,first+rows-1);
    const int n=last/4;
    if (n<=vfqsa::detail::top) return;
    const int lane=threadIdx.x&31,small=lane&(W-1);
    int base=blockIdx.x*block_keys+(threadIdx.x>>5)*copies;
    if (base>=n) return;
    float4 q[Q][4][copies];
    #pragma unroll
    for (int u=0;u<Q;u++) {
        int row=first+(u<rows ? u : 0);
        #pragma unroll
        for (int h=0;h<4;h++) {
            #pragma unroll
            for (int j=0;j<copies;j++)
                q[u][h][j]=reinterpret_cast<const float4*>(m.iq+(row*4+h)*128)[small+j*W];
        }
    }
    for (;base<n;base+=gridDim.x*block_keys) {
        int i=base+lane/W;
        auto src=reinterpret_cast<const __half2*>(m.pk+(m.p.pk_slot(b)+(i<n ? i : 0))*128);
        float4 key[copies];
        #pragma unroll
        for (int j=0;j<copies;j++) {
            float2 a=__half22float2(src[2*(small+j*W)]);
            float2 v=__half22float2(src[2*(small+j*W)+1]);
            key[j]=make_float4(a.x,a.y,v.x,v.y);
        }
        #pragma unroll
        for (int u=0;u<Q;u++) {
            float total=0;
            #pragma unroll
            for (int h=0;h<4;h++) {
                float a[copies];
                #pragma unroll
                for (int j=0;j<copies;j++) {
                    auto x=q[u][h][j],k=key[j];
                    a[j]=fmaf(x.w,k.w,fmaf(x.z,k.z,fmaf(x.y,k.y,x.x*k.x)));
                }
                #pragma unroll
                for (int step=copies/2;step;step/=2) {
                    #pragma unroll
                    for (int j=0;j<step;j++) a[j]+=a[j+step];
                }
                float v=a[0];
                #pragma unroll
                for (int d=W/2;d;d>>=1) v+=__shfl_xor_sync(0xffffffffu,v,d,W);
                total+=fmaxf(v,0.f);
            }
            int groups=(last+1+u-rows)/4;
            if (!small && u<rows && groups>vfqsa::detail::top && i<groups) {
                total*=.08838834764831844f;
                m.score[(first+u)*m.p.G+i]=total;
                atomicAdd(m.hist+(first+u)*vfqsa::detail::bins+vfqsa::detail::bucket(total),1u);
            }
        }
    }
}
template<int W,int Q> inline void dispatch(State m,cudaStream_t stream) {
    int spans=(m.p.T+Q-1)/Q,grid_y=spans*m.p.B,keys=128/W;
    int blocks=(m.p.G+keys-1)/keys;
    if (blocks>2048/grid_y) blocks=2048/grid_y;
    score<W,Q><<<dim3(blocks,grid_y),128,0,stream>>>(m,spans);
}
// The selector code is ten times the lane count plus rows per loaded key,
// e.g. 162 = 16 lanes and two rows. 0 is the accepted width-eight baseline.
inline bool allowed(int algorithm,int T) {
    if (!algorithm) return true;
    if (T<2 || T>4 || algorithm%10>T) return false;
    return algorithm==82 || algorithm==83 || algorithm==162 || algorithm==163 ||
           algorithm==164 || algorithm==322 || algorithm==323 || algorithm==324;
}
inline void index(State m,int algorithm,cudaStream_t stream) {
    auto& p=m.p;
    int rows=p.B*p.T;
    if (!algorithm) {vfprefill::index(m,rows,8,stream);return;}
    if (p.C<2052) return;
    switch (algorithm) {
        case 82: dispatch<8,2>(m,stream);break;
        case 83: dispatch<8,3>(m,stream);break;
        case 162:dispatch<16,2>(m,stream);break;
        case 163:dispatch<16,3>(m,stream);break;
        case 164:dispatch<16,4>(m,stream);break;
        case 322:dispatch<32,2>(m,stream);break;
        case 323:dispatch<32,3>(m,stream);break;
        case 324:dispatch<32,4>(m,stream);break;
    }
    vfqsa::detail::cutoff<<<rows,256,0,stream>>>(m);
    vfqsa::detail::mark<<<dim3((p.G+255)/256,rows),256,0,stream>>>(m);
    vfqsa::detail::finish_ids<<<rows,256,0,stream>>>(m);
}
} // namespace vftemporal
#endif
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
