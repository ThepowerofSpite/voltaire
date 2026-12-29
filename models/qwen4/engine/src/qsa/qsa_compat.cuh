#pragma once
// Optional mixed-basis rolling KV. The ordinary FP16 path comes from qsa.cuh.
// The first and recent groups stay in the original basis, so switching from a
// dense to a sparse kernel does not require a retrofit or double buffering.
#include "qsa_short.cuh"
#include "qsa_pack.hpp"
#ifndef VFQSA_F32
namespace vfcache {
namespace wire {
using vfqsa::detail::State;
using vfqsa::detail::Plan;
using vfqsa::detail::length;
using vfqsa::detail::full;
using vfqsa::detail::visible;
using vfqsa::detail::selected;
using vfqsa::detail::chosen_group;
using vfqsa::detail::row_lane;
using vfqsa::detail::mma;
using vfqsa::detail::mma_row;
using vfqsa::detail::mma_col;
using vfqsa::detail::pitch;
using vfqsa::detail::top;
using vfqsa::detail::max32;

static __device__ __forceinline__ void rotate(float (&x)[8],int lane,int side) {
    #pragma unroll
    for (int j=0;j<8;j++) {
        float f=x[j]*sign(lane+32*j,side);
        #pragma unroll
        for (int k=1;k<=16;k<<=1) {
            float y=__shfl_xor_sync(0xffffffffu,f,k);
            f=(lane&k) ? y-f : f+y;
        }
        x[j]=f;
    }
    #pragma unroll
    for (int k=1;k<8;k*=2) {
        #pragma unroll
        for (int j=0;j<8;j++) if (!(j&k)) {
            float a=x[j],b=x[j+k];x[j]=a+b;x[j+k]=a-b;
        }
    }
    #pragma unroll
    for (int j=0;j<8;j++) x[j]*=.0625f;
}
static __device__ __forceinline__ __half* rotated_q(const State& m) {
    // The FP16 path allocates the FP32 diagnostic width and uses the lower half.
    return m.q+m.p.R*m.p.H*2048;
}
struct Address {
    int front,tail,span,blocks;
    unsigned char *ck,*cv;
    __half *ks,*vs;
#ifdef VF_COLD_ALIAS
    vfcold::Map alias{};
#endif
    int cold_base[16]{},cold_len[16]{};
    int tiered=0;
    __device__ __forceinline__ std::size_t hot(const Plan& p,int b,int h,int g) const {
        int i=g<span ? g : front+(g-front)%(span-front);
        return (std::size_t(b)*p.H+h)*span+i;
    }
    __device__ __forceinline__ std::size_t cold(const Plan& p,int b,int h,int g) const {
#ifdef VF_COLD_ALIAS
        if(alias.shared)return alias.id(b,h,g);
#endif
        if(tiered)return std::size_t(cold_base[b])*p.H+std::size_t(h)*cold_len[b]+(g-front);
        return (std::size_t(b)*p.H+h)*blocks+(g-front);
    }
    __device__ __forceinline__ void query(const State& m,float (&v)[8],int r,int id,int lane,int len) const {
        if (full(len)<=front+tail) return;
        rotate(v,lane,0);
        auto dst=rotated_q(m)+(r*8*m.p.H+id)*256;
        #pragma unroll
        for (int j=0;j<8;j++) dst[lane+j*32]=__float2half_rn(v[j]);
    }
};
inline Address address(const Layout& z,void* cache) {
    auto u=static_cast<unsigned char*>(cache);
    Address a{};
    a.front=z.front;a.tail=z.tail;a.span=z.hot;a.blocks=z.cold;
#ifdef VF_COLD_ALIAS
    if(z.alias.shared) {
        auto skip=z.alias.skip();
        a.ck=u+z.ck-skip*z.kbits*128;a.cv=u+z.cv-skip*z.alias_vbits*128;
        a.ks=(__half*)(u+z.ks-skip*64);a.vs=(__half*)(u+z.vs-skip*64);
        a.alias=z.alias;
        return a;
    }
#endif
    a.ck=u+z.ck;a.cv=u+z.cv;a.ks=(__half*)(u+z.ks);a.vs=(__half*)(u+z.vs);
    a.tiered=z.tiered;
    if(z.tiered){for(int i=0;i<16;++i){a.cold_base[i]=z.cold_base[i];a.cold_len[i]=z.cold_len[i];}}
    return a;
}
static __global__ void append(State m,Address a) {
    vfqsa::detail::prepare_body(m,a);
}
// A group becomes cold exactly once as four more tokens complete. A whole
// projected chunk is already staged in the ring, whose 33 extra groups keep
// those eviction sources alive even for the first query in a 128-row chunk.
template<int KB> static __global__ void evict(State m,Address a) {
    int h=blockIdx.x,r=blockIdx.y,len=length(m,r);
    int g=full(len)-a.tail-1;
    if ((len&3) || g<a.front) return;
    int b=(m.first+r)/m.p.T;
    const auto source=a.hot(m.p,b,h,g),dest=a.cold(m.p,b,h,g);
    int tid=threadIdx.x,lane=tid&31,warp=tid>>5,side=warp/4,slot=warp&3;
    float v[8];
    #pragma unroll
    for (int j=0;j<8;j++) {
        const int d=lane+j*32;
        v[j]=__half2float(side ? m.v[vfqsa::detail::val_at(source,slot,d)]
                               : m.k[vfqsa::detail::key_at(source,slot,d)]);
    }
    rotate(v,lane,side);
    __shared__ unsigned char code[8][256];
    const int bits=side ? 6 : KB,peak=(1<<(bits-1))-1;
    #pragma unroll
    for (int j=0;j<8;j++) {
        float x=__half2float(__float2half_rn(v[j]));
        float high=max32(fabsf(x));
        float scale=high>0 ? fminf(bits==6 ? 2112.f : 515.5f,fmaxf(0x1p-24f,__fdiv_rn(high,float(peak)))) : 0.f;
        __half s=__float2half_rn(scale);
        if (!lane) (side ? a.vs : a.ks)[(dest*8+j)*4+slot]=s;
        float f=__half2float(s);
        int q=f>0.f ? __float2int_rn(__fdiv_rn(x,f)) : 0;
        int z=q>peak ? peak : (q< -peak ? -peak : q);
        code[warp][j*32+lane]=static_cast<unsigned char>(z+peak+1);
    }
    __syncthreads();
    // PV is packed down the four rows while QK is packed across channels.
    const auto vtile=dest*8+warp;
    unsigned vc=four(code[4][tid],code[5][tid],code[6][tid],code[7][tid]);
    reinterpret_cast<unsigned short*>(a.cv)[vtile*48+lane]=static_cast<unsigned short>(vc);
    a.cv[vtile*96+64+lane]=static_cast<unsigned char>(vc>>16);
    if constexpr (KB==6) {
        if (tid<32) {
            const auto ktile=dest*8+(tid>>2);
            int s=tid&3;
            Key6 k=pack(&code[s][(tid>>2)*32]);
            reinterpret_cast<uint4*>(a.ck)[ktile*6+s]=make_uint4(k.lo[0],k.lo[1],k.lo[2],k.lo[3]);
            reinterpret_cast<uint2*>(a.ck)[ktile*12+8+s]=make_uint2(k.hi[0],k.hi[1]);
        }
    } else {
        if (tid<128) {
            const auto ktile=dest*8+(tid>>4);
            const unsigned char* c=&code[(tid>>2)&3][(tid>>4)*32+(tid&3)*8];
            unsigned u=unsigned(c[0])|(unsigned(c[2])<<8)|(unsigned(c[1])<<16)|(unsigned(c[3])<<24);
            unsigned v2=unsigned(c[4])|(unsigned(c[6])<<8)|(unsigned(c[5])<<16)|(unsigned(c[7])<<24);
            reinterpret_cast<uint2*>(a.ck)[ktile*16+(tid&15)]=make_uint2(u,v2);
        }
    }
}
static __device__ __forceinline__ int boundary(const State& m,int r,int n,int threshold) {
    if (threshold<=0) return 0;
    if (n<=top) return n<threshold ? n : threshold;
    int lo=0,hi=top;
    while (lo<hi) {
        int mid=(lo+hi)>>1;
        if (int(m.ids[r*top+mid])<threshold) lo=mid+1;
        else hi=mid;
    }
    return lo;
}
static __device__ __forceinline__ Segments* table(const State& m) {
    // Selection scratch is dead after the chronological ID scan.
    return reinterpret_cast<Segments*>(m.hist);
}
static __global__ void partition(State m,Address a,int rows) {
    int r=blockIdx.x*blockDim.x+threadIdx.x;
    if (r>=rows) return;
    int len=length(m,r),n=full(len);
    int left=boundary(m,r,n,a.front);
    int right=n>a.front+a.tail ? boundary(m,r,n,n-a.tail) : left;
    table(m)[r]=segments(left,right-left,selected(len)+int((len&3)!=0),m.p.S);
}
template<int Bits> static __device__ __forceinline__ unsigned decode(unsigned x,__half2 s) {
    unsigned u=(x&(Bits==6 ? 0x003f003fu : 0x00ff00ffu))|0x64006400u;
    __half2 y=__hsub2(*reinterpret_cast<const __half2*>(&u),__float2half2_rn(Bits==6 ? 1056.f : 1152.f));
    y=__hmul2(y,s);
    return *reinterpret_cast<unsigned*>(&y);
}
static __device__ __forceinline__ void product(float (&d)[8],uint4 lhs,uint4 rhs) {
    mma(d,make_uint2(lhs.x,lhs.y),make_uint2(rhs.x,rhs.y));
    mma(d,make_uint2(lhs.z,lhs.w),make_uint2(rhs.z,rhs.w));
}

// Keep one basis per HMMA warp. Write back in chronological order, so both
// sets share an unchanged FP32 softmax and every GQA head sees all live rows.
template<int KB> static __global__ void logits(State m,Address a) {
    const int rh=blockIdx.y,r=rh/m.p.H,h=rh-r*m.p.H,b=(m.first+r)/m.p.T;
    const int lane=threadIdx.x&31,tile=blockIdx.x*(blockDim.x/32)+(threadIdx.x>>5);
    const Segments z=table(m)[r];
    const int hot_tiles=(z.hot+7)/8;
    const bool cold=tile>=hot_tiles;
    const int base=(cold ? tile-hot_tiles : tile)*8;
    const int n=cold ? z.cold : z.hot;
    if (base>=n) return;
    const int len=length(m,r),row=row_lane(lane);
    const int local=base+row/4;
    const int j=z.index(cold,local<n ? local : 0),slot=row&3;
    const int g=chosen_group(m,r,len,j);
    const int valid=4*j+slot<visible(len) ? slot : 0;
    int qrow=(lane&3)+4*(lane>>4);
    const auto q=reinterpret_cast<const uint4*>((cold ? rotated_q(m) : m.q)+(rh*8+qrow)*256);
    float c[8]={};
    if (cold) {
        const auto ix=a.cold(m.p,b,h,g);
        #pragma unroll 1
        for (int t=0;t<8;t++) {
            const auto block=ix*8+t;
            auto s=__half2half2(a.ks[block*4+valid]);
            if constexpr (KB==6) {
                uint4 low=reinterpret_cast<const uint4*>(a.ck)[block*6+valid];
                uint2 hi=reinterpret_cast<const uint2*>(a.ck)[block*12+8+valid];
                unsigned u[4]={low.x,low.y,low.z,low.w};
                #pragma unroll
                for (int w=0;w<4;w++) {
                    unsigned x=u[w],y=upper(x,w<2 ? hi.x : hi.y,w);
                    auto k=make_uint4(decode<6>(x,s),decode<6>(x>>6,s),decode<6>(y>>4,s),decode<6>(y>>10,s));
                    product(c,q[t*4+w],k);
                }
            } else {
                #pragma unroll
                for (int w=0;w<4;w++) {
                    auto u=reinterpret_cast<const uint2*>(a.ck)[(block*4+valid)*4+w];
                    auto k=make_uint4(decode<8>(u.x,s),decode<8>(u.x>>8,s),decode<8>(u.y,s),decode<8>(u.y>>8,s));
                    product(c,q[t*4+w],k);
                }
            }
        }
    } else {
        auto k=reinterpret_cast<const uint4*>(m.k+a.hot(m.p,b,h,g)*1024)+valid;
        #pragma unroll 4
        for (int t=0;t<32;t++) product(c,q[t],k[t*4]);
    }
    #pragma unroll
    for (int i=0;i<8;i+=2) {
        int y=mma_row(lane,i),col=mma_col(lane,i),id=base+col/4;
        if (id<n) {
            int u=4*z.index(cold,id)+(col&3);
            auto dst=reinterpret_cast<float2*>(m.logits+(rh*8+y)*pitch+u);
            *dst=make_float2(c[i]*.0625f,c[i+1]*.0625f);
        }
    }
}
static __global__ void values(State m,Address a) {
    const int rh=blockIdx.z,r=rh/m.p.H,h=rh-r*m.p.H,b=(m.first+r)/m.p.T;
    const int lane=threadIdx.x&31,tile=blockIdx.x*(blockDim.x/32)+(threadIdx.x>>5);
    const int len=length(m,r);
    const Segments z=table(m)[r];
    const int part=blockIdx.y;
    if (part>=z.parts) return;
    bool cold=part>=z.hot_parts;
    int sp=cold ? z.parts-z.hot_parts : z.hot_parts;
    int i=cold ? part-z.hot_parts : part;
    int groups=cold ? z.cold : z.hot;
    int lo=groups*i/sp,hi=groups*(i+1)/sp;
    int row=row_lane(lane),qq=(lane&3)+4*(lane>>4);
    auto p=reinterpret_cast<const uint2*>(m.prob+(rh*8+qq)*pitch);
    float c[8]={};
    if (cold) {
        #pragma unroll 4
        for (int j=lo;j<hi;j++) {
            int idx=z.left+j;
            int g=chosen_group(m,r,len,idx);
            const auto block=a.cold(m.p,b,h,g)*8+tile;
            unsigned low=reinterpret_cast<const unsigned short*>(a.cv)[block*48+row];
            unsigned high=a.cv[block*96+64+row];
            auto s=reinterpret_cast<const uint2*>(a.vs)[block];
            unsigned v0=low|(low<<10),v1=(low>>12)|(high<<4)|(high<<14);
            auto u=make_uint2(decode<6>(v0,*reinterpret_cast<const __half2*>(&s.x)),
                              decode<6>(v1,*reinterpret_cast<const __half2*>(&s.y)));
            mma(c,p[idx],u);
        }
    } else {
        auto v=reinterpret_cast<const uint2*>(m.v);
        #pragma unroll 4
        for (int j=lo;j<hi;j++) {
            int idx=z.index(false,j);
            int g=chosen_group(m,r,len,idx);
            auto ix=a.hot(m.p,b,h,g);
            mma(c,p[idx],v[ix*256+tile*32+row]);
        }
    }
    float* dst=m.partial+(rh*m.p.S+part)*2048;
    #pragma unroll
    for (int j=0;j<8;j+=2) {
        int y=mma_row(lane,j),x=tile*32+mma_col(lane,j);
        *reinterpret_cast<float2*>(dst+y*256+x)=make_float2(c[j],c[j+1]);
    }
}
static __global__ void combine(State m) {
    const int rh=blockIdx.x,r=rh/m.p.H,h=blockIdx.y,d=threadIdx.x;
    auto z=table(m)[r];
    float direct=0,encoded=0;
    #pragma unroll 4
    for (int i=0;i<z.hot_parts;i++) direct+=m.partial[((rh*m.p.S+i)*8+h)*256+d];
    if (z.cold) {
        #pragma unroll 4
        for (int i=z.hot_parts;i<z.parts;i++) encoded+=m.partial[((rh*m.p.S+i)*8+h)*256+d];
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
    auto off=(std::size_t(m.first)*m.p.H*8+rh*8+h)*256;
    float gate=m.x.qg[off*2+256+d];
    m.out[off+d]=((direct+encoded)*(1.f/1024.f))/(1.f+__expf(-gate));
}
inline bool supported(Proj x,Norms w,float* out,const int* positions,void* cache,void* scratch,bool dense) {
    return cache && scratch && x.qg && x.k && x.v && (dense || x.iq) && x.ik && w.q && w.k &&
        (dense || w.iq) && w.ik && out && positions && !(reinterpret_cast<std::uintptr_t>(cache)&15u) &&
        !(reinterpret_cast<std::uintptr_t>(scratch)&15u);
}
template<int KB> inline void run(State m,Address a,cudaStream_t stream) {
    const auto& p=m.p;
    for (int first=0;first<p.B*p.T;first+=p.R) {
        m.first=first;
        int rows=p.B*p.T-first<p.R ? p.B*p.T-first : p.R, heads=rows*p.H;
        append<<<dim3((9*p.H+9)/4,rows),128,0,stream>>>(m,a);
        evict<KB><<<dim3(p.H,rows),256,0,stream>>>(m,a);
        if (p.C>=2052) {
            int blocks=(p.G+3)/4;
            if (blocks>2048/rows) blocks=2048/rows;
            vfqsa::detail::index_score<<<dim3(blocks,rows),128,0,stream>>>(m);
            vfqsa::detail::cutoff<<<rows,256,0,stream>>>(m);
            vfqsa::detail::mark<<<dim3((p.G+255)/256,rows),256,0,stream>>>(m);
            vfqsa::detail::finish_ids<<<rows,256,0,stream>>>(m);
        }
        partition<<<(rows+63)/64,64,0,stream>>>(m,a,rows);
        int qw=heads>=16 ? 1 : 2;
        logits<KB><<<dim3((65+qw-1)/qw,heads),32*qw,0,stream>>>(m,a);
        vfqsa::detail::normalize<<<heads*8,256,0,stream>>>(m);
        values<<<dim3(2,p.S,heads),128,0,stream>>>(m,a);
        combine<<<dim3(heads,8),256,0,stream>>>(m);
    }
    if (p.T>vfqsa::detail::ring-3) vfqsa::detail::stash_tail<<<dim3(16,p.B),128,0,stream>>>(m);
}
} // namespace wire

inline cudaError_t launch_config(Config cfg,Proj x,Norms w,float* out,const int* positions,
        void* cache,void* scratch,int B,int T,int C,cudaStream_t stream,int H=2,
        int first_slot=0,int num_slots=0) {
    auto z=wire::layout(cfg,B,T,C,H,first_slot,num_slots);
    if (!z.p.cache || !wire::supported(x,w,out,positions,cache,scratch,false)) return cudaErrorInvalidValue;
    if (!z.cold) return vfqsa::launch_at(x,w,out,positions,cache,scratch,B,T,C,stream,H,first_slot,num_slots);
    auto m=vfqsa::detail::bind(z.p,x,w,out,positions,cache,scratch);
    auto a=wire::address(z,cache);
    if (z.kbits==6) wire::run<6>(m,a,stream);
    else wire::run<8>(m,a,stream);
    return cudaPeekAtLastError();
}
inline cudaError_t launch_at(Proj x,Norms w,float* out,const int* positions,
        void* cache,void* scratch,int B,int T,int C,cudaStream_t stream,int H=2,
        int first_slot=0,int num_slots=0) {
    return launch_config(settings(),x,w,out,positions,cache,scratch,B,T,C,stream,H,first_slot,num_slots);
}
inline cudaError_t launch(Proj x,Norms w,float* out,const int* positions,
        void* cache,void* scratch,int B,int T,int C,cudaStream_t stream,int H=2) {
    return vfcache::launch_at(x,w,out,positions,cache,scratch,B,T,C,stream,H,0,B);
}
inline cudaError_t short_config(Config cfg,Proj x,Norms w,float* out,const int* positions,
        void* cache,void* scratch,int B,int T,int C,cudaStream_t stream,int H=2,
        int first_slot=0,int num_slots=0,int max_visible=2048,int tile=0) {
    auto z=wire::layout(cfg,B,T,C,H,first_slot,num_slots);
    if (!z.p.cache || !wire::supported(x,w,out,positions,cache,scratch,true) || T>2 ||
        max_visible<T || max_visible>2048) return cudaErrorInvalidValue;
    if (!z.cold) return vfqsa::launch_short(x,w,out,positions,cache,scratch,B,T,C,stream,H,
                                            first_slot,num_slots,max_visible,tile);
    if (max_visible>C) max_visible=C;
    if (max_visible>cfg.first+cfg.tail) return cudaErrorInvalidValue;
    int rows=B*T,heads=rows*H;
    if (tile==0) tile=vfqsa::detail::tile_for(heads,max_visible,z.p.S);
    if ((tile!=32 && tile!=64 && tile!=128 && tile!=256) || tile*z.p.S<max_visible)
        return cudaErrorInvalidValue;
    x.iq=nullptr;
    auto m=vfqsa::detail::bind(z.p,x,w,out,positions,cache,scratch);
    auto a=wire::address(z,cache);
    wire::append<<<dim3((9*H+9)/4,rows),128,0,stream>>>(m,a);
    // Before the first cold transition the hot slots are contiguous, and all
    // other addressing in the dense kernel is independent of the pooled-key stride.
    m.p.G=z.hot;
    if (tile==32) vfqsa::detail::dense_run<32>(m,max_visible,stream);
    else if (tile==64) vfqsa::detail::dense_run<64>(m,max_visible,stream);
    else if (tile==128) vfqsa::detail::dense_run<128>(m,max_visible,stream);
    else vfqsa::detail::dense_run<256>(m,max_visible,stream);
    return cudaPeekAtLastError();
}
inline cudaError_t launch_short(Proj x,Norms w,float* out,const int* positions,
        void* cache,void* scratch,int B,int T,int C,cudaStream_t stream,int H=2,
        int first_slot=0,int num_slots=0,int max_visible=2048,int tile=0) {
    return short_config(settings(),x,w,out,positions,cache,scratch,B,T,C,stream,H,first_slot,
                        num_slots,max_visible,tile);
}
} // namespace vfcache
#else
// The diagnostic build is deliberately restricted to all-FP16 cache storage.
namespace vfcache {
using vfqsa::launch_at;
using vfqsa::launch;
}
#endif
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
