#pragma once
// Optional read-only, per-rank FP16 copies. Decode and unknown prompt
// shapes continue to use stock storage. See WARM.md for the engine hooks.
#if !defined(VF_WARM_CACHE) || !defined(VF_PROMPT_LAB)
#error "warm.cuh requires both VF_WARM_CACHE and VF_PROMPT_LAB"
#endif
#include "warm_plan.hpp"
#include "../tensor.cuh"
#include <chrono>

namespace vfwarm {
struct Cache{
    ~Cache();
    Directory directory;
    vf::Byte* base=nullptr;
    size_t used=0;
    cudaStream_t stream{};
    size_t hits=0,misses=0,references=0;
    unsigned long long avoided=0;
    int rank=-1;
    std::array<size_t,6> by_family{};
    void report(int device)const{
        if(!base)return;
        std::fprintf(stderr,"warm rank=%d used_bytes=%zu hits=%zu misses=%zu logical_weight_bytes=%llu "
                   "hc=%zu shared=%zu out=%zu in=%zu router=%zu auxiliary=%zu audit_calls=%zu\n",
                   device,used,hits,misses,avoided,by_family[0],by_family[1],by_family[2],
                   by_family[3],by_family[4],by_family[5],references);
    }
};
inline thread_local Cache* current=nullptr;
inline Cache::~Cache(){
    if(current==this){current=nullptr;vf::before_mm=nullptr;}
}

// Same converters and the same original type tag as tensor::apply. The
// scratch pad for M=260 is appended to each cache entry once, on its owner.
inline void expand(cudaStream_t s,const Item& a,half* dst){
    int count=a.k*a.m;
    const auto* data=static_cast<const vf::Byte*>(a.key);
    switch(a.type){
#define VF_WARM_EXPAND(t) case t:vf::tensor::unroll<t><<<count/256,256,0,s>>>(data,dst,count);break
        VF_WARM_EXPAND(0);VF_WARM_EXPAND(30);
        VF_WARM_EXPAND(8);VF_WARM_EXPAND(12);VF_WARM_EXPAND(13);
        VF_WARM_EXPAND(14);VF_WARM_EXPAND(23);
        VF_WARM_EXPAND(1108);VF_WARM_EXPAND(1112);VF_WARM_EXPAND(1113);
        VF_WARM_EXPAND(1114);VF_WARM_EXPAND(1123);
#undef VF_WARM_EXPAND
        default:vf::require(false,"unrecognized warm dense matrix");
    }
    if(a.m==260)vf::check(cudaMemsetAsync(dst+count,0,size_t(12)*a.k*sizeof(half),s),"pad cached HC");
    vf::check(cudaGetLastError(),"warm expansion launch");
}
inline const half* lookup(cudaStream_t s,int n,int k,int m,const void* data,int t){
    auto* c=current;
    if(!c||!c->base||!vfplan::active(bit)||!vfplan::active(vfplan::dense)||
       vf::tensor::mode!=1||n<vf::tensor::minimum||!vfplan::ctx||
       s!=c->stream||vfplan::choose(n,k,m)==-2)return nullptr;
    auto* e=c->directory.find(data,k,m,t);
    if(!e){++c->misses;return nullptr;}
    ++c->hits;c->avoided+=bytes(k,m);
    ++c->by_family[__builtin_ctz(e->family)];
    return reinterpret_cast<const half*>(c->base+e->offset);
}
struct NativeOnly{
    int prior;
    NativeOnly():prior(vfplan::current){vfplan::current&=~(bit|vfplan::dense);}
    ~NativeOnly(){vfplan::current=prior;}
};
// Replaces the call to tensor::apply in Engine::mat and its before_mm
// hook. A miss delegates to that implementation without changing inputs.
inline bool apply(cudaStream_t s,int n,int k,int m,const float* src,const void* data,int t,float* dst){
    auto* w=lookup(s,n,k,m,data,t);
    if(!w)return vf::tensor::apply(s,n,k,m,src,data,t,dst);
    auto& ctx=*vfplan::ctx;
    vf::require(vf::tensor::buf&&ctx.handle.h&&ctx.padded&&k%256==0&&
                size_t(k)*n<=vf::tensor::capacity,"warm GEMM scratch");
    if(ctx.reference){
        // Regenerate the stock activation AND transient weight before
        // writing dst. Re-evaluating src later would be wrong if aliased.
        NativeOnly ordinary;
        vf::require(vf::tensor::apply(s,n,k,m,src,data,t,ctx.reference),"warm native reference");
        ++current->references;
    }
    half* x=vf::tensor::buf+vf::tensor::max_w;
    if(quantized_input(t))vf::tensor::prepare_x<true><<<n*k/256,256,0,s>>>(src,x);
    else vf::tensor::prepare_x<false><<<n*k/256,256,0,s>>>(src,x);
    if(m==260){
        // vfplan::multiply would try to append zeros to transient buf.
        // Here w already contains 272 physical rows, with zero tail.
        ++ctx.calls;++ctx.padded_calls;ctx.values+=size_t(n)*m;
        vfblas::ok(vfblas::multiply(ctx.handle.h,n,k,272,x,w,ctx.padded,vfplan::choose(n,k,m)),"warm padded HC");
        vfplan::trim<<<(n*65+255)/256,256,0,s>>>(n,reinterpret_cast<const float4*>(ctx.padded),
                                                 reinterpret_cast<float4*>(dst));
    }else{
        vf::require(vfplan::multiply(s,n,k,m,x,w,vf::tensor::buf,dst),"warm BLAS selection");
    }
    if(ctx.reference)
        vfplan::compare<<<(n*m+255)/256,256,0,s>>>(n*m,ctx.reference,dst,ctx.errors);
    return true;
}
inline void bind(Cache& c){
    current=&c;
    // HC/PLE go through this callback, dense projections call apply directly.
    vf::before_mm=vf::tensor::mode?(c.base?apply:vf::tensor::apply):nullptr;
}

// Allocate the identical selection on both devices. Only an allocation
// failure retries with a smaller cap. All other runtime errors propagate.
template<class Twin>
inline void init_pair(Twin& t){
    auto start=std::chrono::steady_clock::now();
    auto* d0=t.dev[0];auto* d1=t.dev[1];
    if(!(d0->enabled&bit))return;
    vf::require(d0->enabled==d1->enabled&&d0->rank==0&&d1->rank==1&&
                d0->model.id==d1->model.id&&d0->layers==40&&d1->layers==40&&
                d0->limit==d1->limit&&!d0->warm.base&&!d1->warm.base,"warm requires two matched IQ3 ranks");
    for(int bits:{vf::option("VF_PROMPT_PLAN",0),vf::option("VF_OTHER_PLAN",0)})
        vf::require(!(bits&bit)||(bits&vfplan::dense),"warm requires dense bit 1");
    const int cap=vf::option("VF_WARM_MIB",512),keep=vf::option("VF_WARM_KEEP_MIB",512);
    const int mask=vf::option("VF_WARM_MASK",int(all)),order=vf::option("VF_WARM_LARGE",0);
    vf::require(cap>=0&&keep>=0&&mask>=0&&mask<=int(all)&&(order==0||order==1),"warm selection settings");
    size_t free[2],total;
    for(int j:{0,1}){
        auto& e=*t.dev[j];e.select();
        vf::check(cudaMemGetInfo(free+j,&total),"warm capacity");
        e.mem.alloc.reserve(e.mem.alloc.size()+1);
    }
    size_t budget=ceiling(size_t(cap)*mib,size_t(keep)*mib,free[0],free[1]);
    // No trained cuBLAS shapes exist in this branch below 128 rows.
    if(d0->limit<128)budget=0;
    for(;;){
        Selection a=select_weights(d0->model.weights,budget,unsigned(mask),order!=0);
        Selection b=select_weights(d1->model.weights,budget,unsigned(mask),order!=0);
        vf::require(a.agrees(b),"asymmetric warm plan");
        if(!a.used){
            std::fprintf(stderr,"warm inactive cap_mib=%d keep_mib=%d mask=%d budget=%zu\n",cap,keep,mask,budget);
            d0->select();return;
        }
        for(auto& r:a.items)
            vf::require(vfplan::choose(512,r.k,r.m)!=-2&&vfplan::choose(256,r.k,r.m)!=-2&&
                        vfplan::choose(128,r.k,r.m)!=-2,"warm unexpected shape");
        void* p[2]={};
        auto take=[&](int j,size_t amount){
            t.dev[j]->select();
            auto status=cudaMalloc(&p[j],amount);
            if(status==cudaErrorMemoryAllocation){
                (void)cudaGetLastError();
                return false;
            }
            vf::check(status,"warm allocation");return true;
        };
        auto remaining=[&](int j){
            t.dev[j]->select();
            vf::check(cudaMemGetInfo(free+j,&total),"warm remaining");
            return free[j];
        };
        auto undo=[&](int j){
            t.dev[j]->select();
            vf::check(cudaFree(p[j]),"undo warm allocation");
        };
        if(!reserve_pair(a.used,size_t(keep)*mib,take,remaining,undo)){
            budget=a.used/2;
            std::fprintf(stderr,"warm retry cap_bytes=%zu\n",budget);
            continue;
        }
        // Both ownership records are committed before conversion. Normal
        // engine teardown then owns both allocations even on a kernel error.
        for(int j:{0,1}){
            t.dev[j]->mem.alloc.push_back(p[j]);
            t.dev[j]->mem.used+=a.used;
        }
        for(int j:{0,1}){
            auto& e=*t.dev[j];e.select();auto& c=e.warm;
            const auto& selected=j?b:a;
            c.directory.build(selected);
            c.rank=j;c.stream=e.queue;c.used=selected.used;c.base=static_cast<vf::Byte*>(p[j]);
            for(const auto& r:selected.items)expand(c.stream,r,reinterpret_cast<half*>(c.base+r.offset));
        }
        for(int j:{0,1}){
            auto& e=*t.dev[j];e.select();
            vf::check(cudaStreamSynchronize(e.queue),"warm initialization");
            std::fprintf(stderr,"warm rank=%d items=%zu used_mib=%.5f free_mib=%.5f probe=%zu\n",
                         j,a.items.size(),double(a.used)/mib,double(free[j])/mib,e.warm.directory.max_probe);
        }
        auto ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        std::fprintf(stderr,"warm setup_ms=%.4f cap_mib=%d keep_mib=%d mask=%d large=%d\n",ms,cap,keep,mask,order);
        d0->select();return;
    }
}
} // namespace vfwarm
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
