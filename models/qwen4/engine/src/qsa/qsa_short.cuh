#pragma once
// Optional fused dense decode for known visible length <=2048, including T.
// Keeps exactly the same persistent FP16 cache as qsa.cuh.
#include "qsa.cuh"
#ifndef VFQSA_F32
namespace vfqsa {
namespace detail {
static __device__ __forceinline__ float short_gate(float y,float x) {
    return y/(1.f+__expf(-x));
}
inline int tile_for(int heads,int bound,int splits) {
    // Calibrated for SM70 from nqshort-time. The active rows include T and H.
    int tile=64;
    if (bound<=64) tile=64;
    else if (bound<=256) tile=heads<=4 ? 32 : (heads>=32 ? 256 : 64);
    else if (heads<=4) tile=bound>1024 && heads>=2 ? 128 : 64;
    else if (bound<=1024 && heads<=8) tile=128;
    else tile=256;
    while (tile*splits<bound) tile*=2;
    return tile;
}
template<int L> static __global__ void dense_tile(State m,int bound) {
    static_assert(L==32 || L==64 || L==128 || L==256,"dense tile width");
    const int rh=blockIdx.y,r=rh/m.p.H,h=rh-r*m.p.H,b=r/m.p.T;
    const int len=length(m,r);
    const int z=blockIdx.x,base=z*L;
    const int lane=threadIdx.x&31,warp=threadIdx.x>>5;
    if (!len || len>bound) {
        if (z==0) {
            #pragma unroll
            for (int i=0;i<8;i++) m.out[rh*2048+256*i+threadIdx.x]=CUDART_NAN_F;
        }
        return;
    }
    if (base>=len) return;
    const int live=len-base<L ? len-base : L;
    const int head=(lane&3)+4*(lane>>4);
    const int row=row_lane(lane);
    const auto group=group_at(m.p,b,h,base>>2);
    __shared__ float score[8][L+8];
    __shared__ uint2 p[8][L/4];
    if (warp*32<live) {
        const int ix=warp*32+row;
        const int i=ix<live ? ix : 0;
        auto q=reinterpret_cast<const uint4*>(m.q+(rh*8+head)*256);
        auto k=reinterpret_cast<const uint4*>(m.k+(group+i/4)*1024)+(i&3);
        float acc[8]={};
        #pragma unroll 4
        for (int j=0;j<32;j++) {
            uint4 a=q[j],w=k[j*4];
            mma(acc,make_uint2(a.x,a.y),make_uint2(w.x,w.y));
            mma(acc,make_uint2(a.z,a.w),make_uint2(w.z,w.w));
        }
        #pragma unroll
        for (int j=0;j<8;j+=2) {
            int y=mma_row(lane,j),x=warp*32+mma_col(lane,j);
            *reinterpret_cast<float2*>(&score[y][x])=make_float2(acc[j]*.0625f,acc[j+1]*.0625f);
        }
    }
    __syncthreads();
    // Each head gets independent local normalization. Store a max and sum per
    // tile to recover the global softmax without materializing global logits.
    float a[L/32],peak=-CUDART_INF_F;
    #pragma unroll
    for (int j=0;j<L/32;j++) {
        const int i=lane+j*32;
        a[j]=i<live ? score[warp][i] : -CUDART_INF_F;
        peak=fmaxf(peak,a[j]);
    }
    peak=max32(peak);
    float den=0;
    #pragma unroll
    for (int j=0;j<L/32;j++) {a[j]=__expf(a[j]-peak);den+=a[j];}
    den=sum32(den);
    const bool single=len<=L;
    if (!single && !lane)
        reinterpret_cast<float2*>(m.logits)[(rh*m.p.S+z)*8+warp]=make_float2(peak,den);
    const float lift=single ? 1024.f/den : 1024.f;
    #pragma unroll
    for (int j=0;j<L/32;j++) reinterpret_cast<__half*>(p[warp])[lane+j*32]=__float2half_rn(a[j]*lift);
    __syncthreads();

    const auto v=reinterpret_cast<const uint2*>(m.v)+group*256+warp*32+row;
    float accum[8]={};
    #pragma unroll 4
    for (int j=0;j<(live+3)/4;j++) mma(accum,p[head][j],v[j*256]);
    if (single) {
        #pragma unroll
        for (int j=0;j<8;j++) {
            int y=mma_row(lane,j),x=warp*32+mma_col(lane,j);
            int off=(rh*8+y)*256;
            m.out[off+x]=short_gate(accum[j]*(1.f/1024.f),m.x.qg[off*2+256+x]);
        }
    } else {
        auto dst=m.partial+(rh*m.p.S+z)*2048;
        #pragma unroll
        for (int j=0;j<8;j+=2) {
            int y=mma_row(lane,j),x=warp*32+mma_col(lane,j);
            *reinterpret_cast<float2*>(dst+y*256+x)=make_float2(accum[j],accum[j+1]);
        }
    }
}
template<int L> static __global__ void dense_finish(State m,int bound) {
    const int rh=blockIdx.x,r=rh/m.p.H,h=blockIdx.y,d=threadIdx.x;
    const int len=length(m,r);
    if (len<=L || len>bound) return;
    int count=(len+L-1)/L;
    __shared__ float weights[64];
    if (d<32) {
        auto src=reinterpret_cast<const float2*>(m.logits)+rh*m.p.S*8+h;
        float2 x=d<count ? src[d*8] : make_float2(-CUDART_INF_F,0.f);
        float2 y=d+32<count ? src[(d+32)*8] : make_float2(-CUDART_INF_F,0.f);
        float peak=max32(fmaxf(x.x,y.x));
        float a=__expf(x.x-peak),b=__expf(y.x-peak);
        float denom=sum32(a*x.y+b*y.y);
        float factor=(1.f/1024.f)/denom;
        weights[d]=a*factor;weights[d+32]=b*factor;
    }
    __syncthreads();
    float sum=0;
    #pragma unroll 4
    for (int i=0;i<count;i++) sum=fmaf(m.partial[((rh*m.p.S+i)*8+h)*256+d],weights[i],sum);
    int off=(rh*8+h)*256;
    m.out[off+d]=short_gate(sum,m.x.qg[off*2+256+d]);
}
template<int L> inline void dense_run(State m,int bound,cudaStream_t stream) {
    m.p.S=(bound+L-1)/L;
    int heads=m.p.B*m.p.T*m.p.H;
    dense_tile<L><<<dim3(m.p.S,heads),256,0,stream>>>(m,bound);
    if (m.p.S>1) dense_finish<L><<<dim3(heads,8),256,0,stream>>>(m,bound);
}
} // namespace detail

// max_visible is any caller-known bound on max_b(positions[b]+T). The location
// of each sequence is still read on device. Too small a bound poisons the row.
// Passing x.iq and w.iq as nullptr saves a projection. Keep x.ik and w.ik.
// tile=0 chooses a width automatically. tile=-1 is a same-shape unfused control.
inline cudaError_t launch_short(Proj x,Norms w,float* out,const int* positions,void* cache,void* scratch,
                                int B,int T,int C,cudaStream_t stream,int H=2,
                                int first_slot=0,int num_slots=0,int max_visible=2048,int tile=0) {
    auto p=detail::slot_plan(B,T,C,H,first_slot,num_slots);
    if (!p.cache || T>2 || !cache || !scratch || !x.qg || !x.k || !x.v || !x.ik ||
        !w.q || !w.k || !w.ik || !out || !positions || max_visible<T || max_visible>2048 ||
        (reinterpret_cast<std::uintptr_t>(cache)&15u) || (reinterpret_cast<std::uintptr_t>(scratch)&15u))
        return cudaErrorInvalidValue;
    if (max_visible>C) max_visible=C;
    const int rows=B*T,heads=rows*H;
    if (tile==0) tile=detail::tile_for(heads,max_visible,p.S);
    if (tile!=-1 && ((tile!=32 && tile!=64 && tile!=128 && tile!=256) || tile*p.S<max_visible))
        return cudaErrorInvalidValue;
    x.iq=nullptr;
    auto m=detail::bind(p,x,w,out,positions,cache,scratch);
    detail::prepare<<<dim3((9*H+9)/4,rows),128,0,stream>>>(m);
    if (tile==-1) {
        // Control deliberately keeps the original full-width grid. Require
        // actual lengths <=2048 since there is no sparse selection on this path.
        const int qw=heads>=16 ? 1 : 2;
        detail::qk<<<dim3(2048/(32*qw),heads),32*qw,0,stream>>>(m);
        detail::normalize<<<heads*8,256,0,stream>>>(m);
        detail::pv<<<dim3(2,p.S,heads),128,0,stream>>>(m);
        detail::finish<<<dim3(heads,8),256,0,stream>>>(m);
    } else if (tile==32) detail::dense_run<32>(m,max_visible,stream);
    else if (tile==64) detail::dense_run<64>(m,max_visible,stream);
    else if (tile==128) detail::dense_run<128>(m,max_visible,stream);
    else detail::dense_run<256>(m,max_visible,stream);
    return cudaPeekAtLastError();
}
} // namespace vfqsa
#endif
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
