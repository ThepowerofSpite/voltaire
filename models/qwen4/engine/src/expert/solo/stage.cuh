#pragma once
#include "bits.cuh"
#include "qstripe.cuh"
namespace vfexpert { namespace solo { namespace stage {
template<class T>
struct Grid {
    using Value=std::conditional_t<bits::s3<T> || bits::x3<T>,U,uint64_t>;
    static constexpr int count=bits::s3<T> || bits::xs<T> ? 512 : bits::s2<T> ? 1024 : 256;
    const Value * p;
    static __device__ __forceinline__ Value entry(int i) {
        if constexpr(bits::s3<T>)return d::iq3s_grid[i];
        else if constexpr(bits::x3<T>)return d::iq3xxs_grid[i];
        else if constexpr(bits::s2<T>)return d::iq2s_grid[i];
        else if constexpr(bits::xs<T>)return d::iq2xs_grid[i];
        else return d::iq2xxs_grid[i];
    }
    template<class Raw>
    __device__ __forceinline__ d::HBytes bytes(d::HWords w,int j) const {
        static_assert(std::is_same_v<T,Raw>);
        U a,b,signs=w.aux;
        if constexpr(!bits::s2<T> && !bits::s3<T>)signs=bits::restore_parity(signs);
        if constexpr(bits::s3<T>) {
            a=p[bits::index9(w,2*j)];b=p[bits::index9(w,2*j+1)];
        } else if constexpr(bits::x3<T>) {
            const U pair=(j<2 ? w.lo : w.hi)>>(16*(j&1));
            a=p[pair&255u];b=p[(pair>>8)&255u];
        } else {
            U index;
            if constexpr(bits::s2<T>)index=j<3 ? ((w.lo>>(10*j))&1023u) : bits::funnel(w.lo,w.h,30);
            else if constexpr(bits::x2<T>)index=(w.lo>>(8*j))&255u;
            else index=j<3 ? ((w.lo>>(9*j))&511u) : ((w.lo>>27)|((w.aux>>28)<<5));
            const uint64_t v=p[index];
            a=U(v);b=U(v>>32);
        }
        const U m=bits::column_mask(signs,j),n=bits::column_mask(signs,j+4);
        if constexpr(bits::s3<T>)return {a^(m&0xfefefefeu),b^(n&0xfefefefeu)};
        else return {bits::sign(a,m),bits::sign(b,n)};
    }
};
template<class T,int K>
static __global__ __launch_bounds__(cta) void project(
    const void * weights,const void * gate,const U * x,const int * ids,float * out,const int * queue) {
    using C=Grid<T>;
    __shared__ typename C::Value tile[C::count];
    const int count=queue[0];
    if(blockIdx.y>=unsigned(count))return;
#pragma unroll
    for(int i=0;i<C::count;i+=cta)tile[threadIdx.x+i]=C::entry(threadIdx.x+i);
    __syncthreads();
    const C codec{tile};
    for(int i=blockIdx.y;i<count;i+=gridDim.y) {
        const int * w=queue+1+i*4;
        if(w[1]<0)rows<T,K,1,cta,C>(weights,gate,x,ids,out,w,codec);
        else if(w[2]<0)rows<T,K,2,cta,C>(weights,gate,x,ids,out,w,codec);
        else if(w[3]<0)rows<T,K,3,cta,C>(weights,gate,x,ids,out,w,codec);
        else rows<T,K,4,cta,C>(weights,gate,x,ids,out,w,codec);
    }
}
template<int K>
static inline void execute(cudaStream_t s,int y,bool stage,int t,const void * weights,const void * gate,
                           const U * x,const int * ids,float * out,const int * queue) {
    if(!stage) {
        dispatch<K,4,bits::Format<true>,true>(s,y,t,weights,gate,x,ids,out,queue);
        return;
    }
    const dim3 grid((K==2048 ? 512*32 : 2048*16)/cta,y);
#define VFE_STAGE(N,T) case N: project<d::T,K><<<grid,cta,0,s>>>(weights,gate,x,ids,out,queue);break
    switch(t) {
        VFE_STAGE(2016,block_iq2_xxs); VFE_STAGE(2017,block_iq2_xs);
        VFE_STAGE(2018,block_iq3_xxs); VFE_STAGE(2021,block_iq3_s);
        VFE_STAGE(2022,block_iq2_s);
        default:d::invalid("staged compact type");
    }
#undef VFE_STAGE
}
static inline bool try_run(cudaStream_t s,int n,const float * x,const int * ids,
           const void * gate,int tg,const void * up,int tu,const void * down,int td,
           float * out,void * scratch,int mode) {
    if(n<d::group_min || n>16 || tg!=tu || !compact(tu) || !compact(td))return false;
    auto * q=static_cast<U *>(scratch);
    auto * jobs=reinterpret_cast<int *>(q+n*8*16*9);
    const bool stage=mode>=29;
    const int y=mode==18 ? n*(n==16 ? 2 : 4) : 4<<((mode-25)%4);
    stripe<64><<<n*8,256,0,s>>>(x,q);
    schedule<4><<<1,256,0,s>>>(ids,n*8,jobs);
    execute<2048>(s,y,stage,tu,up,gate,q,ids,out,jobs);
    stripe<16><<<n*16,256,0,s>>>(out,q);
    execute<512>(s,y,stage,td,down,nullptr,q,ids,out,jobs);
    return true;
}
} } } // namespace vfexpert::solo::stage
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
