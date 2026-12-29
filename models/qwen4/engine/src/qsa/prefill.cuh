#pragma once
// Isolated exact prefill experiments. No changes to qsa.cuh or qsa_compat.cuh.
#include "qsa_compat.cuh"
#ifndef VFQSA_F32
namespace vfprefill {
struct Block {int x,split,rh;};
template<int order,bool pv>
static __device__ __forceinline__ Block location(int H) {
    int x=blockIdx.x,s=pv ? blockIdx.y : 0,rh=pv ? blockIdx.z : blockIdx.y;
    int rows=(pv ? gridDim.z : gridDim.y)/H;
    if constexpr (order==1) {
        int h=rh/rows;
        rh=(rh-h*rows)*H+h;
    } else if constexpr (order>=2) {
        constexpr int stripe=order==2 ? 8 : 32;
        if ((rows&(stripe-1))==0) {
            // Contiguous groups of queries on one KV head visit the same
            // ordinal tile before proceeding across the selected context.
            int inside=rh&(stripe-1);
            int q=x+int(gridDim.x)*inside;
            x=q/stripe;
            int row=(rh/stripe/H)*stripe+(q&(stripe-1));
            int h=(rh/stripe)%H;
            rh=row*H+h;
        }
    }
    return {x,s,rh};
}
} // namespace vfprefill
#include "prefill_kernels.cuh"

namespace vfprefill {
using vfqsa::detail::State;
using vfcache::wire::Address;
using vfcache::wire::Layout;
using vfcache::Config;
using vfqsa::Proj;
using vfqsa::Norms;

// The original warp owns one 128-channel index key. Interleave W thread lanes
// per key. The first log2(32/W) levels of the *same* XOR reduction tree now
// fold in registers, preserving the association and the four ordered ReLUs.
template<int W> static __global__ void score(State m) {
    static_assert(W==4 || W==8 || W==16 || W==32);
    constexpr int copies=32/W,block_keys=128/W;
    int r=blockIdx.y,n=vfqsa::detail::full(vfqsa::detail::length(m,r));
    if (n<=vfqsa::detail::top) return;
    int b=(m.first+r)/m.p.T,lane=threadIdx.x&31,small=lane&(W-1);
    int base=blockIdx.x*block_keys+(threadIdx.x>>5)*copies;
    if (base>=n) return;
    float4 q[4][copies];
    #pragma unroll
    for (int h=0;h<4;h++) {
        #pragma unroll
        for (int j=0;j<copies;j++)
            q[h][j]=reinterpret_cast<const float4*>(m.iq+(r*4+h)*128)[small+j*W];
    }
    for (;base<n;base+=gridDim.x*block_keys) {
        int i=base+lane/W;
        auto src=reinterpret_cast<const __half2*>(m.pk+(m.p.pk_slot(b)+(i<n ? i : 0))*128);
        float4 key[copies];
        #pragma unroll
        for (int j=0;j<copies;j++) {
            float2 a=__half22float2(src[2*(small+j*W)]);
            float2 t=__half22float2(src[2*(small+j*W)+1]);
            key[j]=make_float4(a.x,a.y,t.x,t.y);
        }
        float total=0;
        #pragma unroll
        for (int h=0;h<4;h++) {
            float a[copies];
            #pragma unroll
            for (int j=0;j<copies;j++) {
                float4 x=q[h][j],k=key[j];
                a[j]=fmaf(x.w,k.w,fmaf(x.z,k.z,fmaf(x.y,k.y,x.x*k.x)));
            }
            #pragma unroll
            for (int step=copies/2;step;step/=2) {
                #pragma unroll
                for (int j=0;j<step;j++) a[j]+=a[j+step];
            }
            float v=a[0];
            #pragma unroll
            for (int step=W/2;step;step/=2) v+=__shfl_xor_sync(0xffffffffu,v,step,W);
            total+=fmaxf(v,0.f);
        }
        if (!small && i<n) {
            total*=.08838834764831844f;
            m.score[r*m.p.G+i]=total;
            atomicAdd(m.hist+r*vfqsa::detail::bins+vfqsa::detail::bucket(total),1u);
        }
    }
}
inline void index(State m,int rows,int width,cudaStream_t stream) {
    if (m.p.C<2052) return;
    int keys=128/width;
    int blocks=(m.p.G+keys-1)/keys;
    if (blocks>2048/rows) blocks=2048/rows;
    dim3 grid(blocks,rows);
    if (width==4) score<4><<<grid,128,0,stream>>>(m);
    else if (width==8) score<8><<<grid,128,0,stream>>>(m);
    else if (width==16) score<16><<<grid,128,0,stream>>>(m);
    else vfqsa::detail::index_score<<<grid,128,0,stream>>>(m);
    vfqsa::detail::cutoff<<<rows,256,0,stream>>>(m);
    vfqsa::detail::mark<<<dim3((m.p.G+255)/256,rows),256,0,stream>>>(m);
    vfqsa::detail::finish_ids<<<rows,256,0,stream>>>(m);
}
template<int K,int order> inline void attention(State m,Address a,int rows,int vwarps,cudaStream_t stream) {
    int heads=rows*m.p.H,qw=heads>=16 ? 1 : 2;
    dim3 qgrid((65+qw-1)/qw,heads),vgrid(8/vwarps,m.p.S,heads);
    if constexpr (K==16) {
        vfqsa::detail::pf::qk<order><<<qgrid,32*qw,0,stream>>>(m);
    } else {
        vfcache::wire::partition<<<(rows+63)/64,64,0,stream>>>(m,a,rows);
        vfcache::wire::pf::logits<K,order><<<qgrid,32*qw,0,stream>>>(m,a);
    }
    vfqsa::detail::normalize<<<heads*8,256,0,stream>>>(m);
    if constexpr (K==16) {
        vfqsa::detail::pf::pv<order><<<vgrid,32*vwarps,0,stream>>>(m);
        vfqsa::detail::finish<<<dim3(heads,8),256,0,stream>>>(m);
    } else {
        vfcache::wire::pf::values<order><<<vgrid,32*vwarps,0,stream>>>(m,a);
        vfcache::wire::combine<<<dim3(heads,8),256,0,stream>>>(m);
    }
}
template<int K> inline void run(State m,Address a,int width,int order,int vw,cudaStream_t stream) {
    const auto& p=m.p;
    for (int first=0;first<p.B*p.T;first+=p.R) {
        m.first=first;
        const int rows=p.B*p.T-first<p.R ? p.B*p.T-first : p.R;
        if constexpr (K==16) {
            vfqsa::detail::prepare<<<dim3((9*p.H+9)/4,rows),128,0,stream>>>(m);
        } else {
            vfcache::wire::append<<<dim3((9*p.H+9)/4,rows),128,0,stream>>>(m,a);
            vfcache::wire::evict<K><<<dim3(p.H,rows),256,0,stream>>>(m,a);
        }
        index(m,rows,width,stream);
        if (order==1) attention<K,1>(m,a,rows,vw,stream);
        else if (order==2) attention<K,2>(m,a,rows,vw,stream);
        else if (order==3) attention<K,3>(m,a,rows,vw,stream);
        else attention<K,0>(m,a,rows,vw,stream);
    }
    if (p.T>vfqsa::detail::ring-3) vfqsa::detail::stash_tail<<<dim3(16,p.B),128,0,stream>>>(m);
}
inline cudaError_t launch(Config cfg,Proj x,Norms w,float* out,const int* positions,void* cache,void* scratch,
                          int B,int T,int C,cudaStream_t stream,int H,int first_slot,int num_slots,
                          int width,int order,int vw) {
    Layout z=vfcache::wire::layout(cfg,B,T,C,H,first_slot,num_slots);
    if (!z.p.cache || !vfcache::wire::supported(x,w,out,positions,cache,scratch,false) ||
        (width!=4 && width!=8 && width!=16 && width!=32) || order<0 || order>3 ||
        (vw!=1 && vw!=2 && vw!=4 && vw!=8)) return cudaErrorInvalidValue;
    auto m=vfqsa::detail::bind(z.p,x,w,out,positions,cache,scratch);
    auto a=vfcache::wire::address(z,cache);
    if (!z.cold) run<16>(m,a,width,order,vw,stream);
    else if (z.kbits==6) run<6>(m,a,width,order,vw,stream);
    else run<8>(m,a,width,order,vw,stream);
    return cudaPeekAtLastError();
}
} // namespace vfprefill
#endif
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
