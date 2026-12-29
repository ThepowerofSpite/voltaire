#pragma once
// Include after tp.cuh. Fold the original FP32 lane-XOR tree and scatter
// independent route outputs across lanes. For width 32 and 8 routes, each
// lane retains four, two, then one value before the two final additions.
namespace vfexpert { namespace butterfly {
namespace d=::vfexpert::detail;
template<int W,int P>
static __device__ __forceinline__ float reduce(const float (&v)[P],int lane) {
    static_assert(W>=P&&(P&(P-1))==0);
    if constexpr(P==1)return d::reduce<W>(v[0]);
    else {
        float next[P/2];
#pragma unroll
        for(int j=0;j<P/2;++j) {
            bool high=(lane&(W/2))!=0;
            float keep=high?v[j+P/2]:v[j],send=high?v[j]:v[j+P/2];
            next[j]=keep+__shfl_xor_sync(0xffffffffu,send,W/2,W);
        }
        return reduce<W/2,P/2>(next,lane);
    }
}
template<int W,int M,bool Fused,int P>
static __device__ __forceinline__ void finish(const float (&u)[P],const float (&a)[P],
                    int row,const int* work,float* out) {
    constexpr int span=P<=1?1:P<=2?2:P<=4?4:8;
    static_assert(P>0&&P<=8&&W>=span);
    int lane=threadIdx.x%W;
    // Padding exists only in the reduction registers, never in the input.
    float v[span]={},g[span]={};
#pragma unroll
    for(int j=0;j<P;++j){v[j]=u[j];if constexpr(Fused)g[j]=a[j];}
    float z=reduce<W,span>(v,lane);
    float t=0.f;
    if constexpr(Fused)t=reduce<W,span>(g,lane);
    constexpr int owners=W/span;
    int route=lane/owners;
    if((lane%owners)==0 && route<P) {
        int slot=work[route];
        if(slot>=0) {
            if constexpr(Fused)z=d::silu_mul(t,z);
            out[slot*M+row]=z;
        }
    }
}
} } // namespace vfexpert::butterfly
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
