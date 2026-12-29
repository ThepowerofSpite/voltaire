#pragma once
// Standalone selector experiment. Only selected IDs are promised exact.
// Softmax and attention do not consume the temporary screening scores.
// No heap allocations. All temporary storage aliases pre-attention scratch.
#include "blocked.cuh"
#ifndef VFQSA_F32
namespace vfintidx {
namespace q=vfqsa::detail;
using q::State;
constexpr int limit=1024;
constexpr float inv=0.08838834764831844f;
struct Temp {
    uint4 *kt,*qt;
    float2 *caps;
    unsigned *count;
    float *ks,*qs,*eps;
    unsigned short *ids;
    std::size_t bytes;
};
// Each prefill staging chunk must start and finish at sequence boundaries.
inline Temp temp(State m,int rows) {
    Temp z{};
    const auto& p=m.p;
    if (!rows || rows>p.R || p.T%8 || rows%p.T || m.first%p.T ||
        m.first+rows>p.B*p.T || p.G%32 || p.G>65536 || p.C<2052) return z;
    int seqs=rows/p.T,keys=seqs*p.G;
    auto begin=reinterpret_cast<unsigned char*>(m.logits);
    std::size_t pos=0;
    auto take=[&](std::size_t n) {
        auto off=pos;
        pos=(pos+n+255)&~std::size_t(255);
        return off;
    };
    auto kt=take(std::size_t(keys)*256),qt=take(std::size_t(rows)*1024);
    auto caps=take(seqs*8+rows*4),ks=take(keys*4),qs=take(rows*16);
    auto eps=take(rows*4),ids=take(rows*limit*2);
    if (pos>p.scratch-p.logits) return z;
    z.kt=reinterpret_cast<uint4*>(begin+kt);
    z.qt=reinterpret_cast<uint4*>(begin+qt);
    z.caps=reinterpret_cast<float2*>(begin+caps);
    z.count=reinterpret_cast<unsigned*>(z.caps+seqs);
    z.ks=reinterpret_cast<float*>(begin+ks);
    z.qs=reinterpret_cast<float*>(begin+qs);
    z.eps=reinterpret_cast<float*>(begin+eps);
    z.ids=reinterpret_cast<unsigned short*>(begin+ids);
    z.bytes=pos;
    return z;
}
struct Quant {
    float scale,norm,error;
    float4 h,e;
    uint2 packed;
};
static __device__ __forceinline__ float dot4(float4 x) {
    return fmaf(x.w,x.w,fmaf(x.z,x.z,fmaf(x.y,x.y,x.x*x.x)));
}
static __device__ __forceinline__ float max4(float4 x) {
    return fmaxf(fmaxf(fabsf(x.x),fabsf(x.y)),fmaxf(fabsf(x.z),fabsf(x.w)));
}
static __device__ __forceinline__ float coord(float x,bool& ok) {
    bool safe=fabsf(x)<32768.f && (x==0.f || fabsf(x)>=0x1p-55f);
    ok=ok&&safe;
    return safe ? x : 0.f;
}
static __device__ __forceinline__ float round_grid(float x,float is) {
    return float(__float2int_rn(fmaxf(-2047.f,fminf(2047.f,x*is))));
}
static __device__ __forceinline__ Quant quant(float4 x) {
    bool ok=true;
    x.x=coord(x.x,ok); x.y=coord(x.y,ok); x.z=coord(x.z,ok); x.w=coord(x.w,ok);
    float norm=sqrtf(q::sum32(dot4(x)));
    float s=fmaxf(0x1p-50f,fmaxf(q::max32(max4(x))*(1.f/2047.f),norm*(1.f/4088.f)));
    float is=__frcp_rn(s);
    float4 v=make_float4(round_grid(x.x,is),round_grid(x.y,is),
                         round_grid(x.z,is),round_grid(x.w,is));
    // Nonnegative integer partials. A rounded value >= 2^24 can never
    // decrease below it. A passing sum is therefore an exact integer.
    float sq=q::sum32(dot4(v));
    bool safe=__all_sync(~0u,ok) && sq<16777216.f;
    float4 h=make_float4(s*v.x,s*v.y,s*v.z,s*v.w);
    float4 e=make_float4(fmaf(-s,v.x,x.x),fmaf(-s,v.y,x.y),
                         fmaf(-s,v.z,x.z),fmaf(-s,v.w,x.w));
    float err=sqrtf(q::sum32(dot4(e)));
    __half2 a=__floats2half2_rn(v.x,v.y),b=__floats2half2_rn(v.z,v.w);
    uint2 packed=make_uint2(*reinterpret_cast<unsigned*>(&a),*reinterpret_cast<unsigned*>(&b));
    return {s,safe ? norm : CUDART_INF_F,err,h,e,packed};
}
static __global__ void pack_k(State m,Temp z) {
    int s=blockIdx.y,n=q::length(m,(s+1)*m.p.T-1)/4;
    int base=blockIdx.x*8,t=threadIdx.x,l=t&31,w=t>>5;
    // Pad the final 32-key tile with zero. Unwritten future keys are never read.
    if(n<=q::top || base>=((n+31)&~31))return;
    int key=base+w;
    uint2 u=make_uint2(0,0);
    if(key<n) {
        auto pk=reinterpret_cast<const uint2*>(m.pk);
        u=pk[(m.p.pk_slot(m.first/m.p.T+s)+key)*32+l];
    }
    float2 a=__half22float2(*reinterpret_cast<__half2*>(&u.x));
    float2 b=__half22float2(*reinterpret_cast<__half2*>(&u.y));
    auto g=quant(make_float4(a.x,a.y,b.x,b.y));
    __shared__ uint2 tile[8][33];
    __shared__ float2 maxima[8];
    if(!l) {
        maxima[w]=make_float2(g.norm,g.error);
        z.ks[s*m.p.G+key]=g.scale*inv;
    }
    tile[w][l]=g.packed;
    __syncthreads();
    if(!w) {
        float2 item=maxima[l&7];
        float nk=q::max32(item.x),ek=q::max32(item.y);
        if(!l) {
            auto cap=reinterpret_cast<unsigned*>(z.caps+s);
            atomicMax(cap,__float_as_uint(nk));
            atomicMax(cap+1,__float_as_uint(ek));
        }
    }
    if(t<128) {
        int dim=t/8,j=t%8;
        uint2 low=tile[j][2*dim],hi=tile[j][2*dim+1];
        z.kt[((s*m.p.G+base)/32*16+dim)*32+(base&31)+j]=make_uint4(low.x,low.y,hi.x,hi.y);
    }
}
static __global__ void pack_q(State m,Temp z) {
    int r=blockIdx.x,t=threadIdx.x,l=t&31,w=t>>5;
    int last=(r/m.p.T+1)*m.p.T-1;
    if(q::length(m,last)/4<=q::top)return;
    auto g=quant(reinterpret_cast<const float4*>(m.iq)[r*128+t]);
    __shared__ float4 err[4][32],hat[4][32];
    __shared__ float norm[4],de[16],dh[16];
    __shared__ uint2 bits[4][32];
    err[w][l]=g.e;hat[w][l]=g.h;bits[w][l]=g.packed;
    if(!l) {norm[w]=g.norm;z.qs[r*4+w]=g.scale;}
    __syncthreads();
    if(t<64) {
        auto a=bits[t%4][2*(t/4)],b=bits[t%4][2*(t/4)+1];
        z.qt[r*64+t]=make_uint4(a.x,a.y,b.x,b.y);
    }
    // sum ReLU(x_h) = max_{M subset of four heads} sum_{h in M} x_h
    #pragma unroll
    for(int j=0;j<4;j++) {
        int mask=w*4+j;
        float4 e={},h={};
        #pragma unroll
        for(int i=0;i<4;i++) if(mask&(1<<i)) {
            auto a=err[i][l],b=hat[i][l];
            e.x+=a.x;e.y+=a.y;e.z+=a.z;e.w+=a.w;
            h.x+=b.x;h.y+=b.y;h.z+=b.z;h.w+=b.w;
        }
        float en=q::sum32(dot4(e)),hn=q::sum32(dot4(h));
        if(!l) {de[mask]=en;dh[mask]=hn;}
    }
    __syncthreads();
    if(!w) {
        float eq=sqrtf(q::max32(de[l&15])),nq=sqrtf(q::max32(dh[l&15]));
        if(!l) {
            auto cap=z.caps[r/m.p.T];
            float sum=norm[0]+norm[1]+norm[2]+norm[3];
            float eps=((eq+1.e-5f*sum)*cap.x+nq*cap.y)*(1.002f*inv)+1.e-6f;
            z.eps[r]=isfinite(eps) ? eps : -1.f;
        }
    }
}
template<int Q> static __global__ void centers(State m,Temp z) {
    static_assert(Q==4 || Q==8 || Q==16);
    int l=threadIdx.x&31,base=(blockIdx.x*4+(threadIdx.x>>5))*32;
    int first=blockIdx.y*Q,last=q::length(m,first+Q-1),s=first/m.p.T;
    if(last/4<=q::top || base>=last/4)return;
    int half=l>>4;
    auto key=z.kt+((s*m.p.G+base)/32)*512+q::row_lane(l);
    auto query=z.qt+(first+half)*64+(l&3);
    float d[Q/2][8]={};
    #pragma unroll 4
    for(int j=0;j<16;j++) {
        uint4 x=__ldg(key+j*32);
        #pragma unroll
        for(int t=0;t<Q/2;t++) {
            uint4 a=__ldg(query+t*128+j*4);
            q::mma(d[t],make_uint2(a.x,a.y),make_uint2(x.x,x.y));
            q::mma(d[t],make_uint2(a.z,a.w),make_uint2(x.z,x.w));
        }
    }
    int i=base+(l&3)+2*(l&12);
    float k0=z.ks[s*m.p.G+i],k1=z.ks[s*m.p.G+i+4];
    #pragma unroll
    for(int t=0;t<Q/2;t++) {
        int r=first+2*t+half,n=(last+1+2*t+half-Q)/4;
        float a=z.qs[r*4+(l&1)],b=z.qs[r*4+(l&1)+2];
        #pragma unroll
        for(int j=0;j<8;j+=4) {
            float p=a*fmaxf(0.f,d[t][j])+b*fmaxf(0.f,d[t][j+2]);
            float v=a*fmaxf(0.f,d[t][j+1])+b*fmaxf(0.f,d[t][j+3]);
            float first_pair=l&1 ? v : p,partner=l&1 ? p : v;
            float y=(first_pair+__shfl_xor_sync(~0u,partner,1))*(j ? k1 : k0);
            if(n>q::top && i+j<n) {
                m.score[r*m.p.G+i+j]=y;
                atomicAdd(m.hist+r*q::bins+q::bucket(y),1u);
            }
        }
    }
}
static __global__ void classify(State m,Temp z) {
    int r=blockIdx.y,n=q::length(m,r)/4,l=threadIdx.x&31;
    int i=blockIdx.x*256+threadIdx.x;
    if(n<=q::top || i-l>=n)return;
    unsigned tag=m.cut[r].tag;
    float eps=z.eps[r],c=i<n ? m.score[r*m.p.G+i] : -1.f;
    float a=__uint_as_float((tag+111*64)<<17),b=__uint_as_float((tag+1+111*64)<<17);
    bool unsafe=eps<0.f || tag==0 || tag==q::bins-1;
    bool open=i<n && (unsafe || (c>=__fsub_rd(a,2*eps) && c<=__fadd_ru(b,2*eps)));
    unsigned mask=__ballot_sync(~0u,open);
    if(mask) {
        unsigned off=0;
        if(!l) off=atomicAdd(z.count+r,__popc(mask));
        off=__shfl_sync(~0u,off,0)+__popc(mask&((1u<<l)-1));
        if(open && off<limit)z.ids[r*limit+off]=static_cast<unsigned short>(i);
    }
}
// Replay an ambiguous dot in the original multiply, FMA and balanced-tree order.
// The old histogram can be corrected by moving only changed buckets.
template<int W> static __global__ void refine(State m,Temp z) {
    static_assert(W==8 || W==16 || W==32);
    constexpr int copies=32/W;
    int r=blockIdx.y,n=q::length(m,r)/4,l=threadIdx.x&31,b=(m.first+r)/m.p.T;
    if(n<=q::top)return;
    int total=z.count[r],count=total>limit ? n : total;
    int j=(blockIdx.x*128+threadIdx.x)/W;
    if(j-l/W>=count)return;
    float4 query[4][copies];
    #pragma unroll
    for(int h=0;h<4;h++) {
        #pragma unroll
        for(int a=0;a<copies;a++)
            query[h][a]=reinterpret_cast<const float4*>(m.iq)[(r*4+h)*32+a*W+l%W];
    }
    for(;j-l/W<count;j+=gridDim.x*(128/W)) {
        int i=j>=count ? 0 : total>limit ? j : z.ids[r*limit+j];
        auto k=reinterpret_cast<const uint2*>(m.pk+(m.p.pk_slot(b)+i)*128);
        float4 kv[copies];
        #pragma unroll
        for(int a=0;a<copies;a++) {
            uint2 u=k[a*W+l%W];
            auto x=__half22float2(*reinterpret_cast<__half2*>(&u.x));
            auto y=__half22float2(*reinterpret_cast<__half2*>(&u.y));
            kv[a]=make_float4(x.x,x.y,y.x,y.y);
        }
        float s=0;
        #pragma unroll
        for(int h=0;h<4;h++) {
            float v[copies];
            #pragma unroll
            for(int a=0;a<copies;a++) {
                auto x=query[h][a],y=kv[a];
                v[a]=fmaf(x.w,y.w,fmaf(x.z,y.z,fmaf(x.y,y.y,x.x*y.x)));
            }
            #pragma unroll
            for(int d=copies/2;d;d/=2) {
                #pragma unroll
                for(int a=0;a<d;a++)v[a]+=v[a+d];
            }
            #pragma unroll
            for(int d=W/2;d;d/=2)v[0]+=__shfl_xor_sync(~0u,v[0],d,W);
            s+=fmaxf(0.f,v[0]);
        }
        if(!(l%W) && j<count) {
            float& old=m.score[r*m.p.G+i];
            unsigned from=q::bucket(old),to=q::bucket(s*=inv);
            old=s;
            if(from!=to) {
                atomicSub(m.hist+r*q::bins+from,1u);
                atomicAdd(m.hist+r*q::bins+to,1u);
            }
        }
    }
}
inline void screen(State m,Temp z,int rows,int alg,cudaStream_t stream) {
    int seqs=rows/m.p.T;
    cudaMemsetAsync(z.caps,0,seqs*8+rows*4,stream);
    pack_k<<<dim3(m.p.G/8,seqs),256,0,stream>>>(m,z);
    pack_q<<<rows,128,0,stream>>>(m,z);
    int blocks=(m.p.G+127)/128;
    if(alg==4)centers<4><<<dim3(blocks,rows/4),128,0,stream>>>(m,z);
    else if(alg==16)centers<16><<<dim3(blocks,rows/16),128,0,stream>>>(m,z);
    else centers<8><<<dim3(blocks,rows/8),128,0,stream>>>(m,z);
    q::cutoff<<<rows,256,0,stream>>>(m);
    classify<<<dim3((m.p.G+255)/256,rows),256,0,stream>>>(m,z);
}
inline void finish(State m,Temp z,int rows,int alg,cudaStream_t stream) {
    if(alg==88)refine<16><<<dim3(24,rows),128,0,stream>>>(m,z);
    else refine<8><<<dim3(16,rows),128,0,stream>>>(m,z);
    q::cutoff<<<rows,256,0,stream>>>(m);
    q::mark<<<dim3((m.p.G+255)/256,rows),256,0,stream>>>(m);
    q::finish_ids<<<rows,256,0,stream>>>(m);
}
inline void index(State m,int rows,int alg,cudaStream_t stream) {
    auto z=temp(m,rows);
    // This experiment is called from the existing T-divisible-by-eight branch.
    if(!z.bytes || (alg==16 && m.p.T%16)) {vfblock::index(m,rows,884,stream);return;}
    screen(m,z,rows,alg,stream);
    finish(m,z,rows,alg,stream);
}
} // namespace vfintidx
#endif
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
