#pragma once
// Ordered 4-head index scorer. Multiple keys per subgroup, with a shared
// query panel. Every output still follows the baseline FP32 reduction tree.
#include "qsa_shared.cuh"
#ifndef VFQSA_F32
namespace vfblock {
using vfqsa::detail::State;
namespace q=vfqsa::detail;
template<int W,int Q,int K> static __global__ void score(State m) {
    static_assert((W==8 || W==16) && (Q==2 || Q==4 || Q==8) && (K==1 || K==2 || K==4));
    constexpr int copies=32/W,keys=128/W*K;
    int first=blockIdx.y*Q,last=q::length(m,first+Q-1);
    int count=last/4;
    if(count<=q::top)return;
    int seq=(m.first+first)/m.p.T;
    __shared__ float4 panel[Q*128];
    #pragma unroll
    for(int u=0;u<Q;u++)
        panel[u*128+threadIdx.x]=reinterpret_cast<const float4*>(m.iq)[(first+u)*128+threadIdx.x];
    __syncthreads();
    int lane=threadIdx.x&31,local=lane&(W-1);
    int base=blockIdx.x*keys+(threadIdx.x/W)*K;
    auto cache=reinterpret_cast<const uint2*>(m.pk+m.p.pk_slot(seq)*128);
    for(;base-int((lane/W)*K)<count;base+=gridDim.x*keys) {
        float4 key[K][copies];
        #pragma unroll
        for(int k=0;k<K;k++) {
            int i=base+k<count ? base+k : 0;
            #pragma unroll
            for(int j=0;j<copies;j++) {
                uint2 v=cache[i*32+j*W+local];
                auto a=__half22float2(*reinterpret_cast<const __half2*>(&v.x));
                auto b=__half22float2(*reinterpret_cast<const __half2*>(&v.y));
                key[k][j]=make_float4(a.x,a.y,b.x,b.y);
            }
        }
        #pragma unroll 1
        for(int u=0;u<Q;u++) {
            float total[K]={};
            #pragma unroll
            for(int h=0;h<4;h++) {
                float f[K][copies];
                #pragma unroll
                for(int j=0;j<copies;j++) {
                    float4 a=panel[(u*4+h)*32+j*W+local];
                    #pragma unroll
                    for(int k=0;k<K;k++) {
                        float4 b=key[k][j];
                        f[k][j]=fmaf(a.w,b.w,fmaf(a.z,b.z,fmaf(a.y,b.y,a.x*b.x)));
                    }
                }
                #pragma unroll
                for(int stride=copies/2;stride;stride/=2) {
                    #pragma unroll
                    for(int k=0;k<K;k++) {
                        #pragma unroll
                        for(int j=0;j<stride;j++) f[k][j]+=f[k][j+stride];
                    }
                }
                #pragma unroll
                for(int stride=W/2;stride;stride/=2) {
                    #pragma unroll
                    for(int k=0;k<K;k++) f[k][0]+=__shfl_xor_sync(0xffffffffu,f[k][0],stride,W);
                }
                #pragma unroll
                for(int k=0;k<K;k++) total[k]+=fmaxf(0.f,f[k][0]);
            }
            int n=(last+1+u-Q)/4,i=base+local;
            float v=total[0];
            #pragma unroll
            for(int k=1;k<K;k++) if(local==k)v=total[k];
            if(local<K && n>q::top && i<n) {
                v*=.08838834764831844f;
                m.score[(first+u)*m.p.G+i]=v;
                atomicAdd(m.hist+(first+u)*q::bins+q::bucket(v),1u);
            }
        }
    }
}
template<int W,int Q,int K> inline void dispatch(State m,int rows,cudaStream_t s) {
    constexpr int keys=128/W*K;
    int y=rows/Q,blocks=(m.p.G+keys-1)/keys;
    if(blocks>2048/y)blocks=2048/y;
    score<W,Q,K><<<dim3(blocks,y),128,0,s>>>(m);
}
inline void index(State m,int rows,int alg,cudaStream_t s) {
    if(m.p.C<2052)return;
    if(alg==82) {vfshared::index(m,rows,82,s);return;}
    switch(alg) {
        case 821:dispatch<8,2,1>(m,rows,s);break;
        case 822:dispatch<8,2,2>(m,rows,s);break;
        case 824:dispatch<8,2,4>(m,rows,s);break;
        case 841:dispatch<8,4,1>(m,rows,s);break;
        case 842:dispatch<8,4,2>(m,rows,s);break;
        case 844:dispatch<8,4,4>(m,rows,s);break;
        case 882:dispatch<8,8,2>(m,rows,s);break;
        case 884:dispatch<8,8,4>(m,rows,s);break;
        case 1642:dispatch<16,4,2>(m,rows,s);break;
        case 1644:dispatch<16,4,4>(m,rows,s);break;
        case 1684:dispatch<16,8,4>(m,rows,s);break;
    }
    q::cutoff<<<rows,256,0,s>>>(m);
    q::mark<<<dim3((m.p.G+255)/256,rows),256,0,s>>>(m);
    q::finish_ids<<<rows,256,0,s>>>(m);
}
} // namespace vfblock
#endif
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
