#pragma once
// Isolated tiled sparse attention. Exact learned selector, separate local maxima
// and a single global reduction. FP16 probability rounding changes association.
#include "qsa_layers.cuh"
#include "fused_layout.hpp"
#ifndef VFQSA_F32
namespace vfcache { namespace wire { namespace fused {
template<int mode>
static __device__ __forceinline__ Segments runs(const State& m,int r,int len) {
    if constexpr (mode==16) return {0,(visible(len)+3)/4,0,0,0};
    return table(m)[r];
}
template<int mode>
static __device__ __forceinline__ void cold_qk(float (&c)[8],const uint4* q,Address a,
        std::size_t ix,int slot) {
    #pragma unroll 1
    for (int t=0;t<8;t++) {
        auto block=ix*8+t;
        auto s=__half2half2(a.ks[block*4+slot]);
        if constexpr (mode==44) {
            auto u=reinterpret_cast<const uint4*>(a.ck)[block*4+slot];
            unsigned low[4]={u.x,u.y,u.z,u.w};
            #pragma unroll
            for (int w=0;w<4;w++) {
                unsigned x=low[w];
                auto k=make_uint4(tier::decode4(x,s),tier::decode4(x>>4,s),
                                  tier::decode4(x>>8,s),tier::decode4(x>>12,s));
                product(c,q[t*4+w],k);
            }
        } else if constexpr (mode==66) {
            auto u=reinterpret_cast<const uint4*>(a.ck)[block*6+slot];
            auto hi=reinterpret_cast<const uint2*>(a.ck)[block*12+8+slot];
            unsigned low[4]={u.x,u.y,u.z,u.w};
            #pragma unroll
            for (int w=0;w<4;w++) {
                unsigned x=low[w],y=upper(x,w<2 ? hi.x : hi.y,w);
                auto k=make_uint4(decode<6>(x,s),decode<6>(x>>6,s),decode<6>(y>>4,s),decode<6>(y>>10,s));
                product(c,q[t*4+w],k);
            }
        } else {
            #pragma unroll
            for (int w=0;w<4;w++) {
                auto u=reinterpret_cast<const uint2*>(a.ck)[(block*4+slot)*4+w];
                auto k=make_uint4(decode<8>(u.x,s),decode<8>(u.x>>8,s),decode<8>(u.y,s),decode<8>(u.y>>8,s));
                product(c,q[t*4+w],k);
            }
        }
    }
}
template<int mode>
static __device__ __forceinline__ uint2 cold_v(Address a,std::size_t block,int row) {
    auto s=reinterpret_cast<const uint2*>(a.vs)[block];
    auto s0=*reinterpret_cast<const __half2*>(&s.x),s1=*reinterpret_cast<const __half2*>(&s.y);
    if constexpr (mode==44) {
        unsigned x=reinterpret_cast<const unsigned short*>(a.cv)[block*32+row];
        return make_uint2(tier::decode4(x|(x<<12),s0),tier::decode4((x>>8)|(x<<4),s1));
    } else if constexpr (mode==88) {
        unsigned x=reinterpret_cast<const unsigned*>(a.cv)[block*32+row];
        return make_uint2(decode<8>(x,s0),decode<8>(x>>8,s1));
    } else {
        unsigned low=reinterpret_cast<const unsigned short*>(a.cv)[block*48+row];
        unsigned high=a.cv[block*96+64+row];
        return make_uint2(decode<6>(low|(low<<10),s0),decode<6>((low>>12)|(high<<4)|(high<<14),s1));
    }
}

template<int mode,int L> static __global__ void tile(State m,Address a) {
    constexpr int G=L/4;
    const int rh=blockIdx.y,r=rh/m.p.H,h=rh-r*m.p.H,b=(m.first+r)/m.p.T;
    const int len=length(m,r),part=blockIdx.x;
    Segments z=runs<mode>(m,r,len);
    const int hot=(z.hot+G-1)/G;
    const bool cold=mode!=16 && part>=hot;
    const int offset=(cold ? part-hot : part)*G;
    const int count=(cold ? 4*z.cold : 4*z.hot-((-len)&3))-4*offset;
    if (count<=0) return;
    const int live=count<L ? count : L;
    const int lane=threadIdx.x&31,warp=threadIdx.x>>5,row=row_lane(lane);
    const int head=(lane&3)+4*(lane>>4);
    __shared__ float score[8][L+8];
    __shared__ uint2 p[8][G];
    if (warp*32<live) {
        int i=warp*32+row;
        if (i>=live) i=0;
        int j=z.index(cold,offset+i/4);
        int g=chosen_group(m,r,len,j),slot=i&3;
        auto q=reinterpret_cast<const uint4*>((cold ? rotated_q(m) : m.q)+(rh*8+head)*256);
        float c[8]={};
        if (cold) {
            cold_qk<mode>(c,q,a,a.cold(m.p,b,h,g),slot);
        } else {
            auto ix=mode==16 ? vfqsa::detail::group_at(m.p,b,h,g) : a.hot(m.p,b,h,g);
            auto k=reinterpret_cast<const uint4*>(m.k+ix*1024)+slot;
            #pragma unroll 4
            for (int i=0;i<32;i++) product(c,q[i],k[i*4]);
        }
        #pragma unroll
        for (int i=0;i<8;i+=2) {
            int y=mma_row(lane,i),x=warp*32+mma_col(lane,i);
            *reinterpret_cast<float2*>(&score[y][x])=make_float2(c[i]*.0625f,c[i+1]*.0625f);
        }
    }
    __syncthreads();
    float peaks[L/32],peak=-CUDART_INF_F;
    #pragma unroll
    for (int i=0;i<L/32;i++) {
        int j=lane+32*i;
        peaks[i]=j<live ? score[warp][j] : -CUDART_INF_F;
        peak=fmaxf(peak,peaks[i]);
    }
    peak=max32(peak);
    float den=0;
    #pragma unroll
    for (int i=0;i<L/32;i++) {
        float w=__expf(peaks[i]-peak);
        den+=w;
        reinterpret_cast<__half*>(p[warp])[lane+i*32]=__float2half_rn(w*1024.f);
    }
    den=vfqsa::detail::sum32(den);
    if (!lane) reinterpret_cast<float2*>(m.logits)[(rh*m.p.S+part)*8+warp]=make_float2(peak,den);
    __syncthreads();
    float c[8]={};
    if (cold) {
        #pragma unroll 4
        for (int i=0;i<(live+3)/4;i++) {
            int j=z.left+offset+i;
            int g=chosen_group(m,r,len,j);
            auto block=a.cold(m.p,b,h,g)*8+warp;
            mma(c,p[head][i],cold_v<mode>(a,block,row));
        }
    } else {
        auto src=reinterpret_cast<const uint2*>(m.v);
        #pragma unroll 4
        for (int i=0;i<(live+3)/4;i++) {
            int j=z.index(false,offset+i);
            int g=chosen_group(m,r,len,j);
            auto ix=mode==16 ? vfqsa::detail::group_at(m.p,b,h,g) : a.hot(m.p,b,h,g);
            mma(c,p[head][i],src[ix*256+warp*32+row]);
        }
    }
    float* dst=m.partial+(rh*m.p.S+part)*2048;
    #pragma unroll
    for (int i=0;i<8;i+=2) {
        int y=mma_row(lane,i),x=warp*32+mma_col(lane,i);
        *reinterpret_cast<float2*>(dst+y*256+x)=make_float2(c[i],c[i+1]);
    }
}

template<bool packed> static __global__ void finish(State m,int groups) {
    const int rh=blockIdx.x,r=rh/m.p.H,h=blockIdx.y,d=threadIdx.x;
    const int len=length(m,r);
    auto z=runs<(packed ? 66 : 16)>(m,r,len);
    const int hot=(z.hot+groups-1)/groups;
    const int count=hot+(z.cold+groups-1)/groups;
    auto off=(std::size_t(m.first)*m.p.H*8+rh*8+h)*256;
    if (!count) {m.out[off+d]=CUDART_NAN_F;return;}
    __shared__ float weights[64];
    if (d<32) {
        auto s=reinterpret_cast<const float2*>(m.logits)+(rh*m.p.S)*8+h;
        auto u=d<count ? s[d*8] : make_float2(-CUDART_INF_F,0.f);
        auto v=d+32<count ? s[(d+32)*8] : make_float2(-CUDART_INF_F,0.f);
        float peak=max32(fmaxf(u.x,v.x));
        float a=__expf(u.x-peak),b=__expf(v.x-peak);
        float den=vfqsa::detail::sum32(a*u.y+b*v.y);
        weights[d]=a/den;weights[d+32]=b/den;
    }
    __syncthreads();
    float direct=0,encoded=0;
    auto x=m.partial+((rh*m.p.S)*8+h)*256+d;
    #pragma unroll 4
    for (int i=0;i<hot;i++) direct=fmaf(x[i*2048],weights[i],direct);
    if (packed && z.cold) {
        #pragma unroll 4
        for (int i=hot;i<count;i++) encoded=fmaf(x[i*2048],weights[i],encoded);
        #pragma unroll
        for (int bit=1;bit<=16;bit*=2) {
            float y=__shfl_xor_sync(0xffffffffu,encoded,bit);
            encoded=(d&bit) ? y-encoded : encoded+y;
        }
        __shared__ float tmp[256];
        #pragma unroll
        for (int bit=32;bit<=128;bit*=2) {
            tmp[d]=encoded;__syncthreads();
            float y=tmp[d^bit];__syncthreads();
            encoded=(d&bit) ? y-encoded : encoded+y;
        }
        encoded*=sign(d,1)*.0625f;
    }
    m.out[off+d]=((direct+encoded)*(1.f/1024.f))/(1.f+__expf(-m.x.qg[off*2+256+d]));
}
template<int mode> inline void run(State m,Address a,int width,cudaStream_t stream) {
    const Plan& p=m.p;
    for (int first=0;first<p.B*p.T;first+=p.R) {
        m.first=first;
        int rows=p.B*p.T-first<p.R ? p.B*p.T-first : p.R,heads=rows*p.H;
        if constexpr (mode==16) {
            vfqsa::detail::prepare<<<dim3((9*p.H+9)/4,rows),128,0,stream>>>(m);
        } else {
            append<<<dim3((9*p.H+9)/4,rows),128,0,stream>>>(m,a);
            if constexpr (mode==44 || mode==88)
                tier::evict<mode/11><<<dim3(p.H,rows),256,0,stream>>>(m,a);
            else evict<mode/10><<<dim3(p.H,rows),256,0,stream>>>(m,a);
        }
        vfprefill::index(m,rows,8,stream);
        if constexpr (mode!=16) partition<<<(rows+63)/64,64,0,stream>>>(m,a,rows);
        dim3 grid(p.S,heads);
        if (width==64) tile<mode,64><<<grid,256,0,stream>>>(m,a);
        else if (width==128) tile<mode,128><<<grid,256,0,stream>>>(m,a);
        else tile<mode,256><<<grid,256,0,stream>>>(m,a);
        finish<(mode!=16)><<<dim3(heads,8),256,0,stream>>>(m,width/4);
    }
    if (p.T>vfqsa::detail::ring-3) vfqsa::detail::stash_tail<<<dim3(16,p.B),128,0,stream>>>(m);
}
} } } // namespace vfcache::wire::fused
namespace vffused {
inline cudaError_t launch_config(Config cfg,Proj x,Norms w,float* out,const int* positions,
        void* cache,void* scratch,int B,int T,int C,cudaStream_t stream,int H=2,
        int first_slot=0,int num_slots=0,int tile=256) {
    auto z=vffused::layout(cfg,B,T,C,H,first_slot,num_slots,tile);
    if (!z.p.cache || !vfcache::wire::supported(x,w,out,positions,cache,scratch,false))
        return cudaErrorInvalidValue;
    auto m=vfqsa::detail::bind(z.p,x,w,out,positions,cache,scratch);
    auto a=vfcache::wire::address(z,cache);
    using vfcache::wire::fused::run;
    if (!z.cold) run<16>(m,a,tile,stream);
    else if (cfg.bits==44) run<44>(m,a,tile,stream);
    else if (cfg.bits==66 || cfg.bits==6) run<66>(m,a,tile,stream);
    else if (cfg.bits==86) run<86>(m,a,tile,stream);
    else if (cfg.bits==88) run<88>(m,a,tile,stream);
    else return cudaErrorInvalidValue;
    return cudaPeekAtLastError();
}
inline cudaError_t launch_at(int layer,Proj x,Norms w,float* out,const int* positions,
        void* cache,void* scratch,int B,int T,int C,cudaStream_t stream,int H=2,
        int first_slot=0,int num_slots=0,int tile=256) {
    return vffused::launch_config(vflayer::select(vflayer::settings(),layer),x,w,out,positions,
            cache,scratch,B,T,C,stream,H,first_slot,num_slots,tile);
}
} // namespace vffused
#endif
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
