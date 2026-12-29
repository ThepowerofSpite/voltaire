#pragma once
// Qwen4exp token mixer, from raw FP32 projections to the gated input to Wo.
// All buffers are on the current CUDA device. No host reads or synchronization.
// Define VFQSA_F32 to keep Q, probabilities and both products in FP32 for checks.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include "qsa_layout.hpp"

namespace vfqsa {
namespace detail {
#ifdef VFQSA_F32
using Work=float;
#else
using Work=__half;
#endif
struct State {
    Plan p;
    Proj x;
    Norms w;
    float *out;
    const int *starts;
    int first;
    __half *k,*v,*pk,*rk;
    Work *q;
    float *iq,*score;
    unsigned *hist;
    Decision *cut;
    unsigned *mask,*ids;
    float *logits;
    Work *prob;
    float *partial;
};
inline State bind(const Plan& p,Proj x,Norms w,float* out,const int* positions,void* cache,void* scratch) {
    auto c=static_cast<unsigned char*>(cache),s=static_cast<unsigned char*>(scratch);
    return {p,x,w,out,positions,0,
        (__half*)(c+p.k),(__half*)(c+p.v),(__half*)(c+p.pk),(__half*)(c+p.rk),
        (Work*)(s+p.q),(float*)(s+p.iq),(float*)(s+p.score),
        (unsigned*)(s+p.hist),(Decision*)(s+p.cut),(unsigned*)(s+p.mask),(unsigned*)(s+p.ids),
        (float*)(s+p.logits),(Work*)(s+p.prob),(float*)(s+p.partial)};
}
static __device__ __forceinline__ float sum32(float a) {
    #pragma unroll
    for (int i=16;i>0;i>>=1) a+=__shfl_xor_sync(0xffffffffu,a,i);
    return a;
}
static __device__ __forceinline__ float max32(float a) {
    #pragma unroll
    for (int i=16;i>0;i>>=1) a=fmaxf(a,__shfl_xor_sync(0xffffffffu,a,i));
    return a;
}
static __device__ __forceinline__ int length(const State& m,int r) {
    int row=m.first+r,b=row/m.p.T,start=m.starts[b];
    return unsigned(start)<=unsigned(m.p.C-m.p.T) ? start+row-b*m.p.T+1 : 0;
}
static __device__ __forceinline__ int chosen_group(const State& m,int r,int len,int j) {
    if (j>=selected(len)) return full(len);
    if (full(len)<=top) return j;
    return int(m.ids[r*top+j]);
}
// Text IMRoPE sections [11,11,10,0] share the position on all axes.
// Rounded FP32 pow(pow(1.e7f,-2.f/64),i) for i=0..31. A table avoids dependence
// on fast-math powf rounding at long positions.
static __device__ const float frequencies[32]={
    1.f,.6042963862f,.3651741147f,.2206733972f,.1333521456f,.08058421314f,
    .04869674891f,.02942726947f,.01778279245f,.01074607763f,.006493815687f,
    .003924189601f,.002371373586f,.001433012425f,.000865964219f,.000523299037f,
    .000316227728f,.0001910952706f,.0001154781858f,6.978304737e-05f,4.216964589e-05f,
    2.54829647e-05f,1.539926234e-05f,9.305718777e-06f,5.623412562e-06f,
    3.398207809e-06f,2.053524668e-06f,1.240937536e-06f,7.498940704e-07f,
    4.531582647e-07f,2.738419198e-07f,1.654816799e-07f
};
static __device__ __forceinline__ int rope_pos(const State& m,int b,int pos,int lane) {
    if (m.x.mrope) {
        const int r=lane%3;
        return m.x.mrope[pos*3+r];
    }
    return pos+(m.x.rope_delta ? m.x.rope_delta[b] : 0);
}
template<int U> static __device__ __forceinline__
void transform(float (&v)[U],const float* gamma,int pos,int lane) {
    float norm=0;
    #pragma unroll
    for (int j=0;j<U;j++) norm=fmaf(v[j],v[j],norm);
    float inv=rsqrtf(sum32(norm)*(1.f/(32*U))+1.e-6f);
    #pragma unroll
    for (int j=0;j<U;j++) v[j]=(v[j]*inv)*gamma[lane+j*32];
    const float theta=pos*frequencies[lane];
    // Reduce in two explicit FMA steps so the fast SFU sees an angle in [-pi,pi].
    float turns=nearbyintf(theta*0.15915494309189535f);
    float a=__fmaf_rn(-turns,6.2831854820251465f,theta);
    a=__fmaf_rn(turns,1.7484555314695172e-7f,a);
    float sn,cs;
    __sincosf(a,&sn,&cs);
    const float x=v[0],y=v[1];
    v[0]=x*cs-y*sn; v[1]=x*sn+y*cs;
}
static __device__ __forceinline__ void stash(const State& m,int b,int t,int pos,int lane) {
    const float *src=m.x.ik+std::size_t(b*m.p.T+t)*128;
    __half *dst=m.rk+(b*ring+(pos&(ring-1)))*128;
    #pragma unroll
    for (int i=0;i<128;i+=32) dst[lane+i]=__float2half_rn(src[lane+i]);
}
// A warp per query, KV head or index head. Pool directly from the current raw
// projections. For a straddling group only 1..3 older raw keys are read.
struct DirectAddress {
    __device__ __forceinline__ std::size_t hot(const Plan& p,int b,int h,int g) const {
        return group_at(p,b,h,g);
    }
    __device__ __forceinline__ void query(const State&,float (&)[8],int,int,int,int) const {}
};
template<class Address>
static __device__ __forceinline__ void prepare_body(State m,Address address) {
    const int lane=threadIdx.x&31,id=blockIdx.x*4+(threadIdx.x>>5),r=blockIdx.y;
    const int row=m.first+r,b=row/m.p.T,t=row-b*m.p.T;
    const int len=length(m,r),pos=len-1,H=m.p.H;
    if (!len) return;
    if (full(len)>top) {
        for (int i=blockIdx.x*blockDim.x+threadIdx.x;i<bins;i+=gridDim.x*blockDim.x)
            m.hist[r*bins+i]=0u;
    }
    if (id<8*H) {
        float v[8];
        const float *src=m.x.qg+(std::size_t(row)*8*H+id)*512;
        #pragma unroll
        for (int j=0;j<8;j++) v[j]=src[lane+j*32];
        transform(v,m.w.q,rope_pos(m,b,pos,lane),lane);
        Work *dst=m.q+(r*8*H+id)*256;
        #pragma unroll
        for (int j=0;j<8;j++) dst[lane+j*32]=Work(v[j]);
        address.query(m,v,r,id,lane,len);
    } else if (id<9*H) {
        const int h=id-8*H,slot=pos&3;
        const auto group=address.hot(m.p,b,h,pos>>2);
        const auto off=(std::size_t(row)*H+h)*256;
        float v[8];
        #pragma unroll
        for (int j=0;j<8;j++) v[j]=m.x.k[off+lane+j*32];
        transform(v,m.w.k,rope_pos(m,b,pos,lane),lane);
        #pragma unroll
        for (int j=0;j<8;j++) {
            const int d=lane+j*32;
            m.k[key_at(group,slot,d)]=__float2half_rn(v[j]);
            m.v[val_at(group,slot,d)]=__float2half_rn(m.x.v[off+d]);
            // A final partial group is read as a vector in PV. Never multiply
            // zero probability by uninitialized memory or a rejected future row.
            if (t==m.p.T-1 || r+1==int(gridDim.y)) {
                #pragma unroll
                for (int s=1;s<=3;s++) if (s>slot)
                    m.v[val_at(group,s,d)]=__float2half_rn(0.f);
            }
        }
    } else if (id<9*H+4) {
        if (!m.x.iq) return; // Dense-only path preserves raw and pooled keys.
        const int h=id-9*H;
        float v[4];
        const float *src=m.x.iq+(std::size_t(row)*4+h)*128;
        #pragma unroll
        for (int j=0;j<4;j++) v[j]=src[lane+j*32];
        transform(v,m.w.iq,rope_pos(m,b,pos,lane),lane);
        #pragma unroll
        for (int j=0;j<4;j++) m.iq[(r*4+h)*128+lane+j*32]=v[j];
    } else if (id==9*H+4 && (pos&3)==3) {
        float v[4]={};
        #pragma unroll
        for (int a=0;a<4;a++) {
            const int rel=t+a-3,abs=pos+a-3;
            #pragma unroll
            for (int j=0;j<4;j++) {
                const int d=lane+j*32;
                __half x;
                if (rel>=0) x=__float2half_rn(m.x.ik[std::size_t(row+a-3)*128+d]);
                else x=m.rk[(b*ring+(abs&(ring-1)))*128+d];
                v[j]+=__half2float(x);
            }
        }
        #pragma unroll
        for (int j=0;j<4;j++) v[j]*=.25f;
        transform(v,m.w.ik,rope_pos(m,b,pos-3,lane),lane);
        #pragma unroll
        for (int j=0;j<4;j++) m.pk[(m.p.pk_slot(b)+(pos>>2))*128+lane+j*32]=__float2half_rn(v[j]);
    } else if (id==9*H+5 && m.p.T<=ring-3) stash(m,b,t,pos,lane);
}
static __global__ void prepare(State m) {prepare_body(m,DirectAddress{});}
// Long prefills defer the ring write until the whole chunk has read its history.
static __global__ void stash_tail(State m) {
    int i=blockIdx.x*4+(threadIdx.x>>5),b=blockIdx.y,start=m.starts[b];
    int t=m.p.T-1-i;
    if (t>=0 && unsigned(start)<=unsigned(m.p.C-m.p.T))
        stash(m,b,t,start+t,threadIdx.x&31);
}

static __device__ __forceinline__ unsigned bucket(float x) {
    return unsigned(bucket_bits(__float_as_uint(x)));
}
// Exact sparse selection. The histogram finds one boundary cohort. The original
// FP32 scores decide within it, with the lower chronological group winning ties.
static __global__ void index_score(State m) {
    int r=blockIdx.y,n=full(length(m,r));
    if (n<=top) return;
    int lane=threadIdx.x&31,b=(m.first+r)/m.p.T;
    int i=blockIdx.x*4+(threadIdx.x>>5);
    if (i>=n) return;
    float4 q[4];
    #pragma unroll
    for (int h=0;h<4;h++) q[h]=reinterpret_cast<const float4*>(m.iq+(r*4+h)*128)[lane];
    for (;i<n;i+=gridDim.x*4) {
        const auto k=m.pk+(m.p.pk_slot(b)+i)*128;
        const float2 a=__half22float2(reinterpret_cast<const __half2*>(k)[2*lane]);
        const float2 v=__half22float2(reinterpret_cast<const __half2*>(k)[2*lane+1]);
        float s=0;
        #pragma unroll
        for (int h=0;h<4;h++) {
            float x=fmaf(q[h].w,v.y,fmaf(q[h].z,v.x,fmaf(q[h].y,a.y,q[h].x*a.x)));
            s+=fmaxf(0.f,sum32(x));
        }
        if (!lane) {
            s*=0.08838834764831844f;
            m.score[r*m.p.G+i]=s;
            atomicAdd(m.hist+r*bins+bucket(s),1u);
        }
    }
}
// Fixed 256-thread CTA exclusive scan. Also returns the block total everywhere.
static __device__ __forceinline__ unsigned scan(unsigned value,unsigned *warps,unsigned &total) {
    int t=threadIdx.x,l=t&31,w=t>>5;
    unsigned x=value;
    #pragma unroll
    for (int j=1;j<32;j*=2) {
        unsigned y=__shfl_up_sync(0xffffffffu,x,j);
        if (l>=j) x+=y;
    }
    if (l==31) warps[w]=x;
    __syncthreads();
    unsigned a=l<8 ? warps[l] : 0;
    #pragma unroll
    for (int j=1;j<=4;j*=2) {
        unsigned y=__shfl_up_sync(0xffffffffu,a,j);
        if (l>=j) a+=y;
    }
    total=__shfl_sync(0xffffffffu,a,7);
    unsigned prev=__shfl_sync(0xffffffffu,a,(w+7)&7);
    __syncthreads();
    return x-value+(w==0 ? 0 : prev);
}
static __global__ void cutoff(State m) {
    int r=blockIdx.x;
    if (full(length(m,r))<=top) return;
    const unsigned *hist=m.hist+r*bins;
    int hi=bins-1-8*threadIdx.x;
    unsigned count=0,total;
    #pragma unroll
    for (int i=0;i<8;i++) count+=hist[hi-i];
    __shared__ unsigned sums[8];
    unsigned before=scan(count,sums,total);
    if (before<top && before+count>=top) {
        for (int i=0;i<8;i++) {
            unsigned c=hist[hi-i];
            if (before+c>=top) {
                auto &d=m.cut[r];
                d.tag=hi-i; d.need=top-before; d.count=c; d.filled=0;
                break;
            }
            before+=c;
        }
    }
}
static __global__ void mark(State m) {
    const int r=blockIdx.y,n=full(length(m,r));
    if (n<=top) return;
    auto &d=m.cut[r];
    if (d.count>cohort) return;
    int lane=threadIdx.x&31;
    for (int i=blockIdx.x*256+threadIdx.x;i-lane<n;i+=gridDim.x*256) {
        bool valid=i<n;
        unsigned tag=valid ? bucket(m.score[r*m.p.G+i]) : 0;
        unsigned win=__ballot_sync(0xffffffffu,valid && tag>d.tag);
        unsigned eq=__ballot_sync(0xffffffffu,valid && tag==d.tag);
        if (!lane) m.mask[r*m.p.words+i/32]=win;
        if (eq) {
            unsigned base=0;
            if (!lane) base=atomicAdd(&d.filled,__popc(eq));
            base=__shfl_sync(0xffffffffu,base,0);
            if (valid && tag==d.tag) d.boundary[base+__popc(eq&((1u<<lane)-1))]=i;
        }
    }
}
// Rare collisions including the all-zero ReLU case. Four byte passes produce
// an exact FP32 pivot and the required number of tied entries above the cut.
static __device__ __forceinline__ void radix_mask(const float* s,unsigned* mask,int n,
                                                 unsigned *hist,unsigned *sums,unsigned *pivot) {
    const int t=threadIdx.x,lane=t&31;
    unsigned need=top,k=0,match=0;
    for (int shift=24;shift>=0;shift-=8) {
        hist[t]=0;
        __syncthreads();
        for (int i=t;i<n;i+=256) {
            unsigned v=__float_as_uint(s[i]);
            if ((v&match)==k) atomicAdd(hist+((v>>shift)&255),1u);
        }
        __syncthreads();
        unsigned total,c=hist[255-t],skip=scan(c,sums,total);
        if (skip<need && skip+c>=need) {
            pivot[0]=k|(unsigned(255-t)<<shift);
            pivot[1]=need-skip;
        }
        __syncthreads();
        k=pivot[0]; need=pivot[1]; match|=255u<<shift;
        __syncthreads();
    }
    unsigned equal=0;
    for (int base=0;base<n;base+=256) {
        int i=base+t;
        unsigned v=i<n ? __float_as_uint(s[i]) : 0;
        unsigned total,prev=scan(i<n && v==k,sums,total);
        unsigned bits=__ballot_sync(0xffffffffu,i<n && (v>k || (v==k && equal+prev<need)));
        if (!lane && i<n) mask[i>>5]=bits;
        equal+=total;
    }
}
static __global__ void finish_ids(State m) {
    int r=blockIdx.x,n=full(length(m,r)),t=threadIdx.x;
    if (n<=top) return;
    const auto &d=m.cut[r];
    const float *s=m.score+r*m.p.G;
    unsigned *mask=m.mask+r*m.p.words;
    __shared__ unsigned keys[cohort],ids[cohort],sums[8];
    if (d.count<=cohort) {
        if (unsigned(t)<d.count) {
            unsigned id=d.boundary[t]; ids[t]=id; keys[t]=__float_as_uint(s[id]);
        }
        __syncthreads();
        if (unsigned(t)<d.count) {
            unsigned rank=0,k=keys[t],id=ids[t];
            for (unsigned j=0;j<d.count;j++) rank+=keys[j]>k || (keys[j]==k && ids[j]<id);
            if (rank<d.need) atomicOr(mask+(id>>5),1u<<(id&31));
        }
    } else {
        radix_mask(s,mask,n,keys,sums,ids);
    }
    __syncthreads();
    unsigned written=0;
    for (int base=0;base*32<n;base+=1024) {
        unsigned local[4],count=0,total;
        #pragma unroll
        for (int j=0;j<4;j++) {
            int word=base+t*4+j;
            local[j]=word*32<n ? mask[word] : 0;
            count+=__popc(local[j]);
        }
        unsigned off=written+scan(count,sums,total);
        #pragma unroll
        for (int j=0;j<4;j++) {
            for (unsigned x=local[j];x;x&=x-1)
                m.ids[r*top+off++]=(base+t*4+j)*32+__ffs(x)-1;
        }
        written+=total;
    }
}

#ifndef VFQSA_F32
// One Volta warp computes four 8x8 products sharing the eight query heads.
// These two kernels require sm_70 mma.m8n8k4 with FP32 destination registers.
static __device__ __forceinline__ void mma(float (&c)[8],uint2 a,uint2 b) {
    asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]),
        "+f"(c[4]),"+f"(c[5]),"+f"(c[6]),"+f"(c[7])
      : "r"(a.x),"r"(a.y),"r"(b.x),"r"(b.y));
}
static __global__ void qk(State m) {
    const int rh=blockIdx.y,r=rh/m.p.H,h=rh-r*m.p.H,b=(m.first+r)/m.p.T;
    const int lane=threadIdx.x&31,tile=blockIdx.x*(blockDim.x/32)+(threadIdx.x>>5);
    const int len=length(m,r),n=visible(len);
    if (tile*32>=n) return;
    // Invalid lanes still participate, duplicating a live key. The softmax
    // masks those logits and never reads a complete future or uninitialized group.
    const int ix=tile*32+row_lane(lane);
    const int i=ix<n ? ix : 0;
    const int group=chosen_group(m,r,len,i/4),slot=i&3;
    auto gi=group_at(m.p,b,h,group);
    int qhead=(lane&3)+4*(lane>>4);
    auto q=reinterpret_cast<const uint4*>(m.q+(rh*8+qhead)*256);
    auto k=reinterpret_cast<const uint4*>(m.k+gi*1024)+slot;
    float c[8]={};
    #pragma unroll 4
    for (int j=0;j<32;j++) {
        uint4 u=q[j],v=k[j*4];
        mma(c,make_uint2(u.x,u.y),make_uint2(v.x,v.y));
        mma(c,make_uint2(u.z,u.w),make_uint2(v.z,v.w));
    }
    #pragma unroll
    for (int j=0;j<8;j+=2) {
        const int y=mma_row(lane,j),x=tile*32+mma_col(lane,j);
        auto dst=reinterpret_cast<float2*>(m.logits+(rh*8+y)*pitch+x);
        *dst=make_float2(c[j]*.0625f,c[j+1]*.0625f);
    }
}
static __global__ void pv(State m) {
    const int rh=blockIdx.z,r=rh/m.p.H,h=rh-r*m.p.H,b=(m.first+r)/m.p.T;
    const int lane=threadIdx.x&31,tile=blockIdx.x*(blockDim.x/32)+(threadIdx.x>>5);
    const int len=length(m,r),n=(visible(len)+3)/4,part=blockIdx.y;
    int splits=n<m.p.S ? n : m.p.S;
    if (part>=splits) return;
    const int lo=n*part/splits,hi=n*(part+1)/splits;
    const int qhead=(lane&3)+4*(lane>>4),col=tile*32+row_lane(lane);
    const auto p=reinterpret_cast<const uint2*>(m.prob+(rh*8+qhead)*pitch);
    const auto v=reinterpret_cast<const uint2*>(m.v);
    float c[8]={};
    #pragma unroll 4
    for (int j=lo;j<hi;j++) {
        auto g=group_at(m.p,b,h,chosen_group(m,r,len,j));
        mma(c,p[j],v[g*256+col]);
    }
    float* dst=m.partial+(rh*m.p.S+part)*2048;
    #pragma unroll
    for (int j=0;j<8;j+=2) {
        int y=mma_row(lane,j),x=tile*32+mma_col(lane,j);
        *reinterpret_cast<float2*>(dst+y*256+x)=make_float2(c[j],c[j+1]);
    }
}
#else
// Precise differential path. Each warp consumes one token across the eight
// grouped heads. Use the same cache, selector, scaling and causal geometry.
static __global__ void qk(State m) {
    int rh=blockIdx.y,r=rh/m.p.H,h=rh-r*m.p.H,b=(m.first+r)/m.p.T;
    int lane=threadIdx.x&31,i=blockIdx.x*4+(threadIdx.x>>5);
    const int len=length(m,r);
    if (i>=visible(len)) return;
    const auto gi=group_at(m.p,b,h,chosen_group(m,r,len,i/4));
    float k[8];
    #pragma unroll
    for (int j=0;j<8;j++) k[j]=__half2float(m.k[key_at(gi,i&3,lane*8+j)]);
    #pragma unroll
    for (int u=0;u<8;u++) {
        float x=0;
        #pragma unroll
        for (int j=0;j<8;j++) x=fmaf(m.q[(rh*8+u)*256+lane*8+j],k[j],x);
        float z=sum32(x);
        if (!lane) m.logits[(rh*8+u)*pitch+i]=z*.0625f;
    }
}
static __global__ void pv(State m) {
    const int rh=blockIdx.z,r=rh/m.p.H,h=rh-r*m.p.H,b=(m.first+r)/m.p.T;
    const int len=length(m,r),n=(visible(len)+3)/4,part=blockIdx.y;
    int splits=n<m.p.S ? n : m.p.S;
    if (part>=splits) return;
    const int lo=n*part/splits,hi=n*(part+1)/splits;
    int d=blockIdx.x*blockDim.x+threadIdx.x;
    float c[8]={};
    for (int j=lo;j<hi;j++) {
        auto g=group_at(m.p,b,h,chosen_group(m,r,len,j));
        #pragma unroll
        for (int t=0;t<4;t++) {
            float v=__half2float(m.v[val_at(g,t,d)]);
            #pragma unroll
            for (int u=0;u<8;u++) c[u]=fmaf(v,m.prob[(rh*8+u)*pitch+4*j+t],c[u]);
        }
    }
    #pragma unroll
    for (int u=0;u<8;u++) m.partial[((rh*m.p.S+part)*8+u)*256+d]=c[u];
}
#endif

static __global__ void normalize(State m) {
    int h=blockIdx.x,r=h/(8*m.p.H),t=threadIdx.x,warp=t>>5,lane=t&31;
    const int n=visible(length(m,r));
    if (n==0) return;
    const float *s=m.logits+h*pitch;
    Work *p=m.prob+h*pitch;
    float y[9],peak=-CUDART_INF_F;
    #pragma unroll
    for (int j=0;j<9;j++) {
        const int i=t+j*256;
        y[j]=i<n ? s[i] : -CUDART_INF_F;
        peak=fmaxf(peak,y[j]);
    }
    __shared__ float bins8[8];
    peak=max32(peak);
    if (!lane) bins8[warp]=peak;
    __syncthreads();
    peak=max32(bins8[lane&7]);
    __syncthreads();
    float total=0;
    #pragma unroll
    for (int j=0;j<9;j++) { y[j]=__expf(y[j]-peak); total+=y[j]; }
    total=sum32(total);
    if (!lane) bins8[warp]=total;
    __syncthreads();
    total=sum32(lane<8 ? bins8[lane] : 0.f);
    // Exact power-of-two lift preserves small probabilities in half precision.
    #pragma unroll
    for (int j=0;j<9;j++) {
        int i=t+256*j;
        if (i<((n+3)&~3)) p[i]=Work(y[j]*(1024.f/total));
    }
}
static __global__ void finish(State m) {
    const int rh=blockIdx.x,r=rh/m.p.H,h=blockIdx.y,d=threadIdx.x;
    const int n=(visible(length(m,r))+3)/4,splits=n<m.p.S ? n : m.p.S;
    const auto dest=(std::size_t(m.first)*8*m.p.H+rh*8+h)*256;
    float y=0;
    #pragma unroll 8
    for (int i=0;i<splits;i++) y+=m.partial[((rh*m.p.S+i)*8+h)*256+d];
    float gate=m.x.qg[dest*2+256+d];
    m.out[dest+d]=(y*(1.f/1024.f))/(1.f+__expf(-gate));
}

inline void run(State m,cudaStream_t stream) {
    const Plan& p=m.p;
    for (int first=0;first<p.B*p.T;first+=p.R) {
        m.first=first;
        const int rows=p.B*p.T-first<p.R ? p.B*p.T-first : p.R;
        const int heads=rows*p.H;
        prepare<<<dim3((9*p.H+9)/4,rows),128,0,stream>>>(m);
        if (p.C>=2052) {
            // prepare also clears the histogram of every sparse row.
            // A full query consumes scores only through floor(visible length/4).
            constexpr int max_cta=2048;
            int blocks=(p.G+3)/4;
            if (blocks>max_cta/rows) blocks=max_cta/rows;
            index_score<<<dim3(blocks,rows),128,0,stream>>>(m);
            cutoff<<<rows,256,0,stream>>>(m);
            mark<<<dim3((p.G+255)/256,rows),256,0,stream>>>(m);
            finish_ids<<<rows,256,0,stream>>>(m);
        }
        const int nmax=p.C>2051 ? 2051 : p.C;
#ifndef VFQSA_F32
        const int qw=heads>=16 ? 1 : 2;
        qk<<<dim3((nmax+qw*32-1)/(qw*32),heads),32*qw,0,stream>>>(m);
#else
        qk<<<dim3((nmax+3)/4,heads),128,0,stream>>>(m);
#endif
        normalize<<<heads*8,256,0,stream>>>(m);
        pv<<<dim3(2,p.S,heads),128,0,stream>>>(m);
        finish<<<dim3(heads,8),256,0,stream>>>(m);
    }
    if (p.T>ring-3) stash_tail<<<dim3(ring/4,p.B),128,0,stream>>>(m);
}
} // namespace detail

// Position[b] is the next cache index for row b*T. The next T consecutive
// tokens are causal. The caller updates positions after all layers. The cache
// needs no initialization when resetting to position 0. A rewind of up to
// 61 tokens from the furthest provisional write is safe for every alignment.
// launch_at writes [first_slot, first_slot+B) of a cache sized with
// cache_bytes(num_slots,C,H). Positions and projections still start at row 0.
inline cudaError_t launch_at(Proj x,Norms w,float* out,const int* positions,void* cache,void* scratch,
                             int B,int T,int C,cudaStream_t stream,int H=2,
                             int first_slot=0,int num_slots=0) {
    auto p=detail::slot_plan(B,T,C,H,first_slot,num_slots);
    if (!p.cache || !cache || !scratch || !x.qg || !x.k || !x.v || !x.iq || !x.ik ||
        !w.q || !w.k || !w.iq || !w.ik || !out || !positions ||
        (reinterpret_cast<std::uintptr_t>(cache)&15u) || (reinterpret_cast<std::uintptr_t>(scratch)&15u))
        return cudaErrorInvalidValue;
    auto m=detail::bind(p,x,w,out,positions,cache,scratch);
    detail::run(m,stream);
    return cudaPeekAtLastError();
}
inline cudaError_t launch(Proj x,Norms w,float* out,const int* positions,void* cache,void* scratch,
                          int B,int T,int C,cudaStream_t stream,int H=2) {
    return launch_at(x,w,out,positions,cache,scratch,B,T,C,stream,H,0,B);
}
} // namespace vfqsa
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
