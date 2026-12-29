#pragma once
// Two TP2 ranks, eager prefill. The peer contributes its original K shard.
// Wire format is the reversible representation of tensor::prepare_x<true>.
#ifndef VF_PROMPT_LAB
#error "mirror.cuh expects VF_PROMPT_LAB"
#endif
#include "../partition.hpp"
#include "before.cuh"
#ifdef VF_WARM_CACHE
#include "warm.cuh"
#endif

namespace vflink {
constexpr int mirror_bit=8;
struct Mirror {
    using Byte=vf::Byte;
    static constexpr int K=2048,M=2048,W=K*M;
    static_assert(vf::tensor::max_w>=5*W,"mirror scratch");
    static_assert(sizeof(half)==2 && sizeof(float)==4);
    struct Slot {
        const void* other=nullptr;
        int type=0;
    };
    Slot slot[40]{};
    Mirror* peer=nullptr;
    int rank=-1,store=0,limit=0;
    bool active=false;
    int index=-1;
    signed char* incoming=nullptr;
    cudaStream_t tx{};
    cudaEvent_t ready{},sent{},unrolled{};
    unsigned long long calls=0,bytes=0;
    float* truth=nullptr;
    half* qtruth=nullptr;
    static bool accepts(int type){return type==12||type==13||type==14||type==23;}
    static void materialize(cudaStream_t s,int type,const void* data,half* out){
        switch(type){
#define VF_MIRROR_UNROLL(tag) case tag: vf::tensor::unroll<tag><<<W/256,256,0,s>>>((const Byte*)data,out,W);return
            VF_MIRROR_UNROLL(12); VF_MIRROR_UNROLL(13); VF_MIRROR_UNROLL(14); VF_MIRROR_UNROLL(23);
            VF_MIRROR_UNROLL(1112); VF_MIRROR_UNROLL(1113); VF_MIRROR_UNROLL(1114); VF_MIRROR_UNROLL(1123);
#undef VF_MIRROR_UNROLL
        }
        vf::require(false,"unsupported mirror type");
    }
    // Run once per rank after the normal loader has restored the raw host
    // pointers. The descriptor recovers the original dimensions and byte
    // count, including for an expanded local weight or authenticated overlay.
    template<class Engine>
    void init(Engine& e,Mirror& remote){
        if(!(e.enabled&mirror_bit))return;
        vf::require(e.rank>=0&&e.rank<=1 && e.layers==40 && e.model.id==0 &&
                    (e.enabled&vfplan::dense)&&e.tc_base&&!peer,"mirror needs an IQ3 TP2 dense plan");
        rank=e.rank;limit=e.limit;peer=&remote;
        store=vf::option("VF_MIRROR_STORE",1);
        vf::require(store>=1&&store<=3,"VF_MIRROR_STORE expects 1,2,3");
        cudaStream_t s=e.queue;
        auto start=e.mem.used;
        incoming=reinterpret_cast<signed char*>(e.mem.take(size_t(limit)*K*17/16));
        if(e.plan.reference){
            truth=e.mem.template data<float>(size_t(limit)*M);
            qtruth=e.mem.template data<half>(size_t(limit)*K);
        }
        vf::check(cudaStreamCreateWithFlags(&tx,cudaStreamNonBlocking),"mirror stream");
        for(auto* event:{&ready,&sent,&unrolled})
            vf::check(cudaEventCreateWithFlags(event,cudaEventDisableTiming),"mirror event");
        std::vector<Byte> host;
        for(int i=0;i<40;++i){
            auto name=vf::key(i,(i&3)==3?"attn_output.weight":"ssm_out.weight");
            const auto& local=e.model.weights.at(name);
            vf::Location source{};
            for(const auto& desc:vf::descriptors)if(name==desc.name){
                vf::require(desc.k==2*K&&desc.m==M&&desc.l==1,"mirror descriptor shape");
                source=desc.loc[e.model.id];break;
            }
            vf::require(local.host&&local.dev&&local.k==K&&local.m==M&&local.l==1&&
                        accepts(source.type)&&source.n&&(source.n%2==0)&&
                        (source.type==local.type||source.type+vf::expand::tag==local.type),
                        "mirror loaded weight");
            vf::Weight raw{local.host,nullptr,source.n,2*K,M,1,source.type};
            auto slice=vf::partition(name,raw,rank);
            vf::require(slice.reduce_k&&slice.bands==((i&3)==3?M:2*M),"mirror partition");
            host.resize(raw.bytes/2);
            slice.copy(raw,1-rank,host.data());
            if(store==2){
                vf::require(host.size()<=2*size_t(W),"mirror staging bounds");
                auto* dst=e.mem.template data<half>(W);
                vf::check(cudaMemcpyAsync(e.tc_base,host.data(),host.size(),cudaMemcpyHostToDevice,s),"mirror upload");
                materialize(s,raw.type,e.tc_base,dst);
                slot[i]={dst,raw.type};
            }else{
                auto* dst=e.mem.take(host.size());
                vf::check(cudaMemcpyAsync(dst,host.data(),host.size(),cudaMemcpyHostToDevice,s),"mirror upload");
                slot[i]={dst,raw.type};
            }
            vf::check(cudaStreamSynchronize(s),"mirror weight barrier");
        }
        std::fprintf(stderr,"mirror rank=%d store=%d MiB=%.5f audit=%d\n",rank,store,
                     double(e.mem.used-start)/(1u<<20),int(truth!=nullptr));
    }
    void release(){
        if(tx){
            std::fprintf(stderr,"mirror rank=%d calls=%llu sent_bytes=%llu\n",rank,calls,bytes);
            cudaStreamDestroy(tx);
        }
        for(auto h:{ready,sent,unrolled})if(h)cudaEventDestroy(h);
        tx=nullptr;ready=sent=unrolled=nullptr;
    }
    // tensor::buf contains 48 MiB of cold weights during these operations.
    // [0,8) local W, [8,16) peer W, [16,18) received X, [18,20) TX,
    // [24,28) peer partial. Local prepared X starts at 48 MiB, as usual.
    static half* rx(){return vf::tensor::buf+2*W;}
    static signed char* outgoing(){return reinterpret_cast<signed char*>(rx()+W/4);}
    static float* partial(){return reinterpret_cast<float*>(vf::tensor::buf+3*W);}
    static void check_x(cudaStream_t s,const half* a,const half* b,int count,unsigned long long* errors);
    bool begin(cudaStream_t s,int i,int n,const float* input,const vf::Weight& local,float* dest){
        active=false;
        if(!vfplan::active(mirror_bit)||i<0||i>=40||(n!=512&&n!=256)||
           vf::tensor::mode!=1||n<vf::tensor::minimum)return false;
        vf::require(peer&&peer->peer==this&&peer->incoming&&peer->store==store&&
                    vfplan::active(vfplan::dense)&&n<=limit&&n<=peer->limit&&
                    local.k==K&&local.m==M&&local.l==1&&vf::tensor::buf&&
                    size_t(n)*K<=vf::tensor::capacity,"unpaired mirror");
        if(n==256&&store!=2)return false;
        const auto& meta=slot[i];
        vf::require(local.type==meta.type||local.type==meta.type+vf::expand::tag,"mirror type change");
        active=true;index=i;++calls;
        auto* w=vf::tensor::buf;
        auto* x=w+vf::tensor::max_w;
        auto* out=outgoing();
        auto count=size_t(n)*K*17/16;
        bytes+=count;
        before::pack<<<n*K/256,256,0,s>>>(input,x,out,reinterpret_cast<half*>(out+n*K));
        vf::check(cudaEventRecord(ready,s),"mirror pack");
        vf::check(cudaStreamWaitEvent(tx,ready,0),"mirror pack wait");
        vf::check(cudaMemcpyPeerAsync(peer->incoming,1-rank,out,rank,count,tx),"mirror send");
        vf::check(cudaEventRecord(sent,tx),"mirror sent");
        const half* local_half=nullptr;
#ifdef VF_WARM_CACHE
        local_half=vfwarm::lookup(s,n,K,M,local.dev,local.type);
        if(local_half&&truth)++vfwarm::current->references;
#endif
        // In audit mode always regenerate the independent owner reference.
        if(!local_half||truth)materialize(s,local.type,local.dev,w);
        if(!local_half)local_half=w;
        vf::require(vfplan::multiply(s,n,K,M,x,local_half,w,dest),"missing mirror local GEMM");
        if(store==1)materialize(s,meta.type,meta.other,w+W);
        if(store==3){
            materialize(tx,meta.type,meta.other,w+W);
            vf::check(cudaEventRecord(unrolled,tx),"peer weight expansion");
        }
        if(truth){
            vf::tensor::prepare_x<true><<<n*K/256,256,0,s>>>(input,qtruth);
            before::dot(s,n,qtruth,w,truth);
            check_x(s,qtruth,x,n*K,vfplan::ctx->errors);
            vfplan::compare<<<n*M/256,256,0,s>>>(n*M,truth,dest,vfplan::ctx->errors);
        }
        // Keep the original inter-rank ready/wait barrier in Twin::stage.
        // The signal now means both the local tensor and the peer inbox are ready.
        vf::check(cudaStreamWaitEvent(s,sent,0),"local mirror send drain");
        vf::check(cudaGetLastError(),"mirror producer");
        return true;
    }
    // Called after waiting on the usual opposite-rank producer event.
    // Never read from a peer's transient tensor scratch. The subsequent FF
    // barrier protects the inbox and audit references from the next layer.
    void finish(cudaStream_t s,int n,float*& p0,float*& p1){
        if(!active)return;
        vf::require(peer&&peer->active&&peer->index==index&&(peer->truth!=nullptr)==(truth!=nullptr),
                    "mirror sequence mismatch");
        const auto& meta=slot[index];
        auto* x=rx();
        auto* w=vf::tensor::buf;
        auto* out=partial();
        before::unpack<<<n*K/256,256,0,s>>>(incoming,reinterpret_cast<const half*>(incoming+n*K),x);
        if(store==3)vf::check(cudaStreamWaitEvent(s,unrolled,0),"peer expansion drain");
        const half* pw=store==2?static_cast<const half*>(meta.other):w+W;
        vf::require(vfplan::multiply(s,n,K,M,x,pw,w,out),"missing mirror remote GEMM");
        if(truth){
            check_x(s,peer->qtruth,x,n*K,vfplan::ctx->errors);
            vfplan::compare<<<n*M/256,256,0,s>>>(n*M,peer->truth,out,vfplan::ctx->errors);
        }
        if(rank)p0=out;else p1=out;
        vf::check(cudaGetLastError(),"mirror consumer");
    }
};
static __global__ void compare_half(const half* ref,const half* x,unsigned long long* errors){
    int j=blockIdx.x*256+threadIdx.x;
    bool bad=!isfinite(__half2float(x[j]))||__half_as_ushort(ref[j])!=__half_as_ushort(x[j]);
    auto mask=__ballot_sync(0xffffffffu,bad);
    if(!(j&31)&&mask)atomicAdd(errors,static_cast<unsigned long long>(__popc(mask)));
}
inline void Mirror::check_x(cudaStream_t s,const half* a,const half* b,int n,unsigned long long* errors){
    compare_half<<<n/256,256,0,s>>>(a,b,errors);
}
} // namespace vflink
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
