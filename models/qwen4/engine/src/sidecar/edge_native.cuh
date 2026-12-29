#pragma once
#include "edge.cuh"
#ifdef VF_EDGE_WIDE
#include "wide_ops.cuh"
#endif
#ifdef VF_EDGE_SHARE
#include "share_ops.cuh"
#endif
#if defined(VF_EDGE_SHARE64) || defined(VF_EDGE_KEYS)
#include "share64_ops.cuh"
#endif
#ifdef VF_EDGE_KEYS
#include "key_ops.cuh"
#endif
// Replacement for vfnativehead::Head<> with the same strict selector API.
// This version stores approximate pivot scores and upward-rounded upper
// bounds in v.score. Do not feed this compressed scratch to full::verify.
namespace edge {
namespace detail {
#if defined(VF_EDGE_SHARE64) || defined(VF_EDGE_KEYS)
// Select the scratch format once for the entire call. Never mix formats
// inside sequence when it handles an unmeasured width by splitting.
template<int Mode>
inline int panel(int n,int rows){
    if constexpr(Mode!=0)return 0;
    switch(n){
#ifdef VF_EDGE_KEYS
        case 8:case 24:case 28:return 1;
        case 12:case 20:return 2;
        case 40:case 56:return 3;
        case 48:return rows==V?3:163;
        case 16:case 32:case 64:return 163;
#else
        case 16:case 32:case 48:case 64:return 163;
        case 40:case 56:return rows==V?241:163;
#endif
        default:return 0;
    }
}
inline bool compact(int shape){return shape==163||shape==1||shape==2||shape==3;}
inline void parallel_panels(cudaStream_t s,View v,int n,int shape){
    switch(n){
        case 16: return share64::launch<16,163>(s,v);
        case 32: return share64::launch<32,163>(s,v);
#ifdef VF_EDGE_KEYS
        case 8: return keys::launch<8,1>(s,v);
        case 12:return keys::launch<12,2>(s,v);
        case 20:return keys::launch<20,2>(s,v);
        case 24:return keys::launch<24,1>(s,v);
        case 28:return keys::launch<28,1>(s,v);
        case 40:return keys::launch<40,3>(s,v);
        case 48:
            if(shape==3)return keys::launch<48,3>(s,v);
            return share64::launch<48,163>(s,v);
        case 56:return keys::launch<56,3>(s,v);
#else
        case 40:
            if(shape==241)return share64::launch<40,241>(s,v);
            return share64::launch<40,163>(s,v);
        case 48:return share64::launch<48,163>(s,v);
        case 56:
            if(shape==241)return share64::launch<56,241>(s,v);
            return share64::launch<56,163>(s,v);
#endif
        case 64:return share64::launch<64,163>(s,v);
        default:vf::require(false,"unhandled edge panel");
    }
}
#endif
template<int N,bool Byte>
inline void chunk(cudaStream_t s,View v) {
    constexpr int tail=Byte?(N<=8?N:N-8):0;
    constexpr int unroll=N<=8?2:1;
    // List storage is dead until filtering and is always at least one
    // vocabulary shard. Reuse the first few KiB for the signed queries.
    int* scratch=v.list;
    if constexpr(Byte&&N<=8)one_query<<<tail,K/8,0,s>>>(v.qz,scratch);
    if constexpr(Byte&&N>8)vfside::pack_signed<<<tail,K/8,0,s>>>(v.qz,scratch);
    project<N,tail,true,unroll><<<v.rows/128,128,0,s>>>(v,scratch);
}
template<int N,int Mode>
inline void execute(cudaStream_t s,View v) {
    // Mode 1 tests fixed-shape HMMA only. Mode 2 uses byte rows for an
    // octet or fewer and a mixed final octet for larger shapes.
    constexpr bool use=Mode==2||(Mode==0&&(N<=4||(N>8&&N<=14)));
    chunk<N,use>(s,v);
}
template<int Mode>
inline void sequence(cudaStream_t s,View v,int n){
    while(n>16){
#ifdef VF_EDGE_SHARE
        if constexpr(Mode==0){
            if(n==28){share::run_project<28,161>(s,v);return;}
            if(n==32){share::run_project<32,161>(s,v);return;}
        }
#endif
#ifdef VF_EDGE_WIDE
        // Only use the single-traversal shapes that beat the split
        // selector. A leading 16-row pass may expose a wide remainder.
        if constexpr(Mode==0){
            switch(n){
                case 17: wide::fit<17,1>(s,v);return;
                case 20: wide::fit<20,4>(s,v);return;
                case 24: wide::fit<24,0>(s,v);return;
                case 25: wide::fit<25,1>(s,v);return;
            }
        }
#endif
        execute<16,Mode>(s,v);
        n-=16;v.qz+=16*(K/2);v.in+=16;v.score+=16*v.rows;
    }
    #define VF_EDGE_CASE(N) case N: execute<N,Mode>(s,v); break
    switch(n){
        VF_EDGE_CASE(1);VF_EDGE_CASE(2);VF_EDGE_CASE(3);VF_EDGE_CASE(4);
        VF_EDGE_CASE(5);VF_EDGE_CASE(6);VF_EDGE_CASE(7);VF_EDGE_CASE(8);
        VF_EDGE_CASE(9);VF_EDGE_CASE(10);VF_EDGE_CASE(11);VF_EDGE_CASE(12);
        VF_EDGE_CASE(13);VF_EDGE_CASE(14);VF_EDGE_CASE(15);VF_EDGE_CASE(16);
    }
    #undef VF_EDGE_CASE
}
} // detail
template<int Mode=0>
struct Selector: Full {
    static_assert(Mode>=0&&Mode<=2);
    const float* predict(cudaStream_t s,int n,const float* x) const {
        vf::require(x&&n>=1&&n<=limit,"edge head input");
        vf::aq<<<8*n,256,0,s>>>(x,v.qx,n*64);
        vfhead::detail::project<true,false,4,true><<<n,256,0,s>>>(v,true);
#if defined(VF_EDGE_SHARE64) || defined(VF_EDGE_KEYS)
        int shape=detail::panel<Mode>(n,v.rows);
        if(shape)detail::parallel_panels(s,v,n,shape);
        else detail::sequence<Mode>(s,v,n);
        if(detail::compact(shape))share64::reduce<<<dim3(blocks,n),32,0,s>>>(v);
        else stage<<<dim3(blocks,n),256,0,s>>>(v);
#else
        detail::sequence<Mode>(s,v,n);
        stage<<<dim3(blocks,n),256,0,s>>>(v);
#endif
        vfnativehead::ops::choose<<<n,32,0,s>>>(v);
        if(expanded)vfhead::detail::anchor<true><<<n,32,0,s>>>(v);
        else vfhead::detail::anchor<false><<<n,32,0,s>>>(v);
        return v.lower;
    }
    const vfnativehead::Winner* verify(cudaStream_t s,int n,const float* peer_lower=nullptr,float eta=1.f) const {
        vf::require(n>=1&&n<=limit&&eta==1.f,"edge head strict verification");
#if defined(VF_EDGE_SHARE64) || defined(VF_EDGE_KEYS)
        if(detail::compact(detail::panel<Mode>(n,v.rows)))
            share64::keep<<<dim3(v.rows/256,n),256,0,s>>>(v,peer_lower);
        else
#endif
            filter<<<dim3(v.rows/256,n),256,0,s>>>(v,peer_lower);
        if(expanded)vfhead::detail::rerank<true><<<dim3(blocks,n),256,0,s>>>(v);
        else vfhead::detail::rerank<false><<<dim3(blocks,n),256,0,s>>>(v);
        vfnativehead::ops::finish<<<n,32,0,s>>>(v,first,output,second_out);
        return output;
    }
    const vfnativehead::Winner* verify_peer(cudaStream_t s,int n,const float* remote,float eta=1.f)const{
        vf::require(bound_copy&&remote&&n>0&&n<=limit,"edge peer lower");
        vfnativehead::ops::import_bound<<<1,64,0,s>>>(remote,bound_copy,n);
        return verify(s,n,bound_copy,eta);
    }
    void select(cudaStream_t s,int n,const float* x,int* winners,float* scores=nullptr,float eta=1.f)const{
        vf::require(v.rows==V,"full-vocabulary select");
        predict(s,n,x);verify(s,n,nullptr,eta);merge(s,n,nullptr,winners,scores);
    }
};
using Head=Selector<0>;
} // namespace edge
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
