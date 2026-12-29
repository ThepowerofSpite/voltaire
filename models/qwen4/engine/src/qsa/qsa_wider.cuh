#pragma once
// Read several adjacent V tiles while the sparse address and softmax fragment
// are resident. All reductions follow the same per-channel sequence.
#include "blocked.cuh"
#ifndef VFQSA_F32
namespace vfwider {
namespace wire=vfcache::wire;
namespace q=vfqsa::detail;
using vfcache::Config;
using vfcache::Proj;
using vfcache::Norms;
using q::State;

template<int bits> static __device__ __forceinline__
uint2 cold_v(wire::Address a,std::size_t block,int row) {
    auto s=reinterpret_cast<const uint2*>(a.vs)[block];
    auto s0=*reinterpret_cast<const __half2*>(&s.x),s1=*reinterpret_cast<const __half2*>(&s.y);
    if constexpr (bits==4) {
        unsigned x=reinterpret_cast<const unsigned short*>(a.cv)[block*32+row];
        return make_uint2(wire::tier::decode4(x|(x<<12),s0),wire::tier::decode4((x>>8)|(x<<4),s1));
    } else if constexpr(bits==6) {
        unsigned lo=reinterpret_cast<const unsigned short*>(a.cv)[block*48+row],hi=a.cv[block*96+64+row];
        return make_uint2(wire::decode<6>(lo|(lo<<10),s0),wire::decode<6>((lo>>12)|(hi<<4)|(hi<<14),s1));
    } else {
        unsigned x=reinterpret_cast<const unsigned*>(a.cv)[block*32+row];
        return make_uint2(wire::decode<8>(x,s0),wire::decode<8>(x>>8,s1));
    }
}
template<int bits,int W> static __global__ void values(State m,wire::Address a) {
    static_assert(W==2 || W==4);
    auto block=vfprefill::location<bits==16 ? 1 : 3,true>(m.p.H);
    const int rh=block.rh,r=rh/m.p.H,h=rh-r*m.p.H,b=(m.first+r)/m.p.T;
    const int lane=threadIdx.x&31,tile=(block.x*(blockDim.x/32)+(threadIdx.x>>5))*W;
    const int len=q::length(m,r),part=block.split;
    wire::Segments z{};
    bool cold=false;
    int sp,groups,i;
    if constexpr (bits!=16) {
        z=wire::table(m)[r];
        if(part>=z.parts)return;
        cold=part>=z.hot_parts;
        sp=cold ? z.parts-z.hot_parts : z.hot_parts;
        i=cold ? part-z.hot_parts : part;
        groups=cold ? z.cold : z.hot;
    } else {
        groups=(q::visible(len)+3)/4;
        sp=groups<m.p.S ? groups : m.p.S;
        if (part>=sp)return;
        i=part;
    }
    const int lo=groups*i/sp,hi=groups*(i+1)/sp;
    const int row=q::row_lane(lane),qq=(lane&3)+4*(lane>>4);
    auto p=reinterpret_cast<const uint2*>(m.prob+(rh*8+qq)*q::pitch);
    float c[W][8]={};
    if(cold) {
        #pragma unroll 2
        for(int j=lo;j<hi;j++) {
            const int idx=z.left+j,g=q::chosen_group(m,r,len,idx);
            const auto base=a.cold(m.p,b,h,g)*8+tile;
            uint2 u=p[idx];
            #pragma unroll
            for(int k=0;k<W;k++)q::mma(c[k],u,cold_v<bits>(a,base+k,row));
        }
    } else {
        auto v=reinterpret_cast<const uint2*>(m.v);
        #pragma unroll 4
        for(int j=lo;j<hi;j++) {
            const int idx=bits==16 ? j : z.index(false,j),g=q::chosen_group(m,r,len,idx);
            const auto base=bits==16 ? q::group_at(m.p,b,h,g) : a.hot(m.p,b,h,g);
            uint2 u=p[idx];
            #pragma unroll
            for(int k=0;k<W;k++)q::mma(c[k],u,v[base*256+(tile+k)*32+row]);
        }
    }
    auto dst=m.partial+(rh*m.p.S+part)*2048;
    #pragma unroll
    for(int k=0;k<W;k++) {
        #pragma unroll
        for(int j=0;j<8;j+=2) {
            int y=q::mma_row(lane,j),x=(tile+k)*32+q::mma_col(lane,j);
            *reinterpret_cast<float2*>(dst+y*256+x)=make_float2(c[k][j],c[k][j+1]);
        }
    }
}
template<int bits> inline void reduce(State m,wire::Address a,int heads,int width,cudaStream_t stream) {
    if(width==32) {
        dim3 grid(2,m.p.S,heads);
        if constexpr(bits==16)q::pf::pv<1><<<grid,128,0,stream>>>(m);
        else if constexpr(bits==6)wire::pf::values<3><<<grid,128,0,stream>>>(m,a);
        else wire::tier::values<bits,3><<<grid,128,0,stream>>>(m,a);
    }
    else if(width==128) values<bits,4><<<dim3(1,m.p.S,heads),64,0,stream>>>(m,a);
    else if(width==65) values<bits,2><<<dim3(2,m.p.S,heads),64,0,stream>>>(m,a);
    else values<bits,2><<<dim3(1,m.p.S,heads),128,0,stream>>>(m,a);
}
template<int mode> inline void run(State m,wire::Address a,int width,cudaStream_t stream) {
    const auto& p=m.p;
    for(int first=0;first<p.B*p.T;first+=p.R) {
        m.first=first;
        const int rows=p.B*p.T-first<p.R ? p.B*p.T-first : p.R,heads=rows*p.H;
        if constexpr(mode==16)q::prepare<<<dim3((9*p.H+9)/4,rows),128,0,stream>>>(m);
        else {
            wire::append<<<dim3((9*p.H+9)/4,rows),128,0,stream>>>(m,a);
            if constexpr(mode==44 || mode==88)
                wire::tier::evict<mode/11><<<dim3(p.H,rows),256,0,stream>>>(m,a);
            else wire::evict<mode/10><<<dim3(p.H,rows),256,0,stream>>>(m,a);
        }
        vfblock::index(m,rows,p.T%8==0 ? 884 : p.T%4==0 ? 844 : 82,stream);
        int qw=heads>=16 ? 1 : 2;
        dim3 grid((65+qw-1)/qw,heads);
        if constexpr(mode==16)q::pf::qk<1><<<grid,32*qw,0,stream>>>(m);
        else {
            wire::partition<<<(rows+63)/64,64,0,stream>>>(m,a,rows);
            if constexpr(mode==44 || mode==88)
                wire::tier::logits<mode/11,3><<<grid,32*qw,0,stream>>>(m,a);
            else wire::pf::logits<mode/10,3><<<grid,32*qw,0,stream>>>(m,a);
        }
        q::normalize<<<heads*8,256,0,stream>>>(m);
        reduce<mode==16 ? 16 : mode%10>(m,a,heads,width,stream);
        if constexpr(mode==16)q::finish<<<dim3(heads,8),256,0,stream>>>(m);
        else wire::combine<<<dim3(heads,8),256,0,stream>>>(m);
    }
    if(p.T>q::ring-3)q::stash_tail<<<dim3(16,p.B),128,0,stream>>>(m);
}
inline cudaError_t launch_config(Config cfg,Proj x,Norms w,float* out,const int* positions,
        void* cache,void* scratch,int B,int T,int C,cudaStream_t stream,int H=2,
        int first_slot=0,int num_slots=0,int width=64) {
    if(width==0)return vfshared::launch_config(cfg,x,w,out,positions,cache,scratch,
                                                B,T,C,stream,H,first_slot,num_slots,82);
    auto z=vflayer::layout(cfg,B,T,C,H,first_slot,num_slots);
    if(!z.p.cache || !wire::supported(x,w,out,positions,cache,scratch,false) ||
       (width!=32 && width!=64 && width!=65 && width!=128) || T%2 || z.p.R%2)return cudaErrorInvalidValue;
    auto m=q::bind(z.p,x,w,out,positions,cache,scratch);
    auto a=wire::address(z,cache);
    if(!z.cold)vfwider::run<16>(m,a,width,stream);
    else if(cfg.bits==44)vfwider::run<44>(m,a,width,stream);
    else if(cfg.bits==66 || cfg.bits==6)vfwider::run<66>(m,a,width,stream);
    else if(cfg.bits==86)vfwider::run<86>(m,a,width,stream);
    else if(cfg.bits==88)vfwider::run<88>(m,a,width,stream);
    else return cudaErrorInvalidValue;
    return cudaPeekAtLastError();
}
inline cudaError_t launch_at(int layer,Proj x,Norms w,float* out,const int* positions,
        void* cache,void* scratch,int B,int T,int C,cudaStream_t stream,int H=2,
        int first_slot=0,int num_slots=0,int width=64) {
    return vfwider::launch_config(vflayer::select(vflayer::settings(),layer),x,w,out,positions,
            cache,scratch,B,T,C,stream,H,first_slot,num_slots,width);
}
}
#endif
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
