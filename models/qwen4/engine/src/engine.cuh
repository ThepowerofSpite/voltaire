#pragma once
#ifdef VF_KV_VMM
#include "../../../../core/kv_vmm.hpp"
#endif
#include "gdn.cuh"
#if defined(VF_FRONT_LAB) && defined(VF_PROMPT_LAB)
#include "gdn_split/front.cuh"
#endif
#if defined(VF_VERIFY_GDN) && defined(VF_TP) && defined(VF_LOOKAHEAD8)
#include "gdn_split/verify_wide.cuh"
#endif
#ifdef VF_SPLIT_GDN
#include "gdn_split/dispatch.cuh"
#endif
#ifdef VF_DELTA_TAPE
#include "gdn_split/tape.cuh"
#endif
#include "partition.hpp"
#ifdef VF_TP
#include "expert/tp.cuh"
#ifdef VF_NV4
#include "nv_loader.cuh"
#endif
#endif
#include "ops.cuh"
#include "route.cuh"
#include "shared.cuh"
#include "hc/fast.cuh"
#include "hc/reflect.cuh"
#include "hc/transpose.cuh"
#include "hc/mmstripe.cuh"
#include "qsa/qsa_layers.cuh"
#include "qsa/static_dense.cuh"
#include "qsa/qsa_fused.cuh"
#include "qsa/qsa_shared.cuh"
#include "qsa/width_policy.hpp"
#ifdef VF_WIDE_QSA
#include "qsa/qsa_span.cuh"
#endif
#include "head/native.cuh"
#ifdef VF_EDGE
#include "sidecar/edge_native.cuh"
#endif
#include "tensor.cuh"
#ifdef VF_PROMPT_LAB
#include "expand_tiles/tiles.cuh"
#include "hc_chronos/hc56.cuh"
#include "expand_math/bias.cuh"
#include "hc_mad/butterfly.cuh"
#endif
#include "expert/expert.cuh"
#include "qsa/qsa.cuh"
#include "trace.hpp"
#include "probe.cuh"
#ifdef VF_PROMPT_LAB
#include "peer/overlap.cuh"
#include "peer/mirror.cuh"
#include "hc/next.hpp"
#include "expert/prefill/exchange.cuh"
#endif
#ifdef VF_GROUP_DECODE
#include "expert/prefill/compact_exchange.cuh"
#ifdef VF_TAIL_MOE
#include "expert/tail/policy.cuh"
#endif
#endif
#ifdef VF_HARVEST
#include "expert/prefill_trace.cuh"
#endif
#include <chrono>
#include "state_proof.hpp"
#include "lamq/loader.cuh"

namespace vf {
static_assert(vfhc::ring>=9+tails,"PLE rollback requires nine prior positions plus all rejected writes");
// The prompt uses the original arithmetic policy irrespective of the
// configured speculative depth. Restore the verifier policy on scope exit.
struct PromptArithmetic {
    const int previous=tensor::minimum;
    const bool old=vfhc::prompt_arithmetic;
#ifdef VF_PROMPT_LAB
    const bool prior_stage=vfplan::prompting;
#endif
    PromptArithmetic(){
#ifdef VF_PROMPT_LAB
        vfplan::prompting=true;
#endif
#ifdef VF_LOOKAHEAD8
        if(option("VF_STABLE_PROMPT",1)){
            vfhc::prompt_arithmetic=true;
            tensor::minimum=option("VF_TC_MIN",64);
        }
#endif
    }
    ~PromptArithmetic(){
        tensor::minimum=previous;vfhc::prompt_arithmetic=old;
#ifdef VF_PROMPT_LAB
        vfplan::prompting=prior_stage;
#endif
    }
};
struct Arena {
    vector<void*> alloc;
    size_t used=0;
    Arena()=default;
    Arena(const Arena&)=delete;
    ~Arena(){for(auto p:alloc)cudaFree(p);}
    Byte* take(size_t bytes){
        require(bytes>0,"empty allocation");
        void* p=nullptr;
        check(cudaMalloc(&p,bytes),"device allocation");
        used+=bytes;alloc.push_back(p);return (Byte*)p;
    }
    template<typename T> T* data(size_t n){return (T*)take(n*sizeof(T));}
};
struct Pin {
    vector<void*> alloc;
    Pin()=default;
    Pin(const Pin&)=delete;
    template<typename T> T* data(size_t n){
        void* p=nullptr;
        check(cudaMallocHost(&p,n*sizeof(T)),"pinned allocation");
        alloc.push_back(p);return (T*)p;
    }
    ~Pin(){for(auto p:alloc)cudaFreeHost(p);}
};
struct Stream {
    cudaStream_t stream=nullptr;
    Stream(){check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"create stream");}
    ~Stream(){cudaStreamDestroy(stream);}
    operator cudaStream_t()const{return stream;}
    void sync(){check(cudaStreamSynchronize(stream),"wait on execution");}
};
struct Layer {
    Weight *q=nullptr,*k=nullptr,*v=nullptr,*iq=nullptr,*ik=nullptr;
    Weight *out=nullptr,*ba=nullptr;
    const float *conv=nullptr,*bias=nullptr,*a=nullptr,*norm=nullptr;
    Weight *router=nullptr,*g=nullptr,*u=nullptr,*d=nullptr;
    Weight *sg=nullptr,*su=nullptr,*sd=nullptr,*route_s=nullptr;
    vfhc::HC attn{},ffn{};
    vfcache::Norms ns{};
    Byte* cache=nullptr;
    Recurrent rec{};
    bool linear=false;
};
inline vfhc::HC load_hc(Model& m,int i,string role,bool reduce=false){
    auto& n=m.get(i,(role+"_norm.weight").c_str(),8192);
    auto& d=m.get(i,(role+(reduce?"_down.weight":"_down_inject.weight")).c_str(),8192,reduce?256:260);
    auto& u=m.get(i,(role+"_up.weight").c_str(),256,8192);
    return {n.f32(),d.dev,u.dev,d.type,u.type};
}
#ifndef VF_TP
// Steering on one card (twin.cuh has the two-card one, the same arithmetic): after a join each of a row's four streams loses
// pull * (stream . d) * d. Rows are sequence-major, so row b belongs to slot + b/T. A row whose share is 0 is not written.
static __global__ void steer_streams(float* __restrict__ r,const float* __restrict__ d,const float* __restrict__ pull,int T,int slot){
    const int g=blockIdx.x,t=threadIdx.x;
    const float s=pull[slot+(g>>2)/T];
    if(s==0.f)return;
    float* x=r+size_t(g)*2048;
    __shared__ float part[256];
    float a=0.f;
    for(int k=0;k<8;k++)a=fmaf(x[t+k*256],d[t+k*256],a);
    part[t]=a;__syncthreads();
    for(int w=128;w;w>>=1){if(t<w)part[t]+=part[t+w];__syncthreads();}
    const float c=-s*part[0];
    for(int k=0;k<8;k++)x[t+k*256]=fmaf(c,d[t+k*256],x[t+k*256]);
}
#endif
struct Engine {
    Stream queue;
    Arena mem;
    Pin host;
    Model& model;
    Table& table;
    std::unique_ptr<Trace> trace;
    int slots,C,limit,layers,maxout,fast_hc;
    bool draft;
    int short_qsa=option("VF_SHORT",0);
#ifdef VF_WIDE_QSA
    int wide_qsa=option("VF_WIDE",0);
#endif
    int fixed_tile=option("VF_FIXED_TILE",0);
    int static_qsa=option("VF_STATIC",0);
    int screen=option("VF_SCREEN",0);
    int nvlink_push=option("VF_NVLINK_PUSH",0);
    int qsa_shared=option("VF_QSA_SHARED",0);
    float* peer_block=nullptr;
    bool pushed_block=false;
#if defined(VF_VERIFY_GDN) && defined(VF_TP) && defined(VF_LOOKAHEAD8)
    int verify_mode=option("VF_VERIFY_GDN",0);
#endif
#ifdef VF_EDGE
    edge::Head filter;
#else
    vfnativehead::Head<> filter;
#endif
    int prepack=option("VF_PREPACK",0);
#ifdef VF_PROMPT_LAB
    vfplan::Context plan;
    // 0 stock, 1 QKVZ, 2 all full waves, 3 all W7 waves, 4 layout control, 5 folded at N56
    int product_mode=option("VF_DECODE_PRODUCT",0);
    unsigned long long product_built=0,hc_built=0;
    unsigned long long plain_built=0;
    int plain_mode=option("VF_DECODE_PLAIN",0);
    bool use_sink(int n) const {
        return (plain_mode&2)&&!vfplan::prompting&&!vfhc::prompt_arithmetic&&n>=7&&n<=56&&
               n%7==0&&(!tensor::mode||n<tensor::minimum);
    }
    int mixer_mode=option("VF_DECODE_MIXER",0);
    int enabled=option("VF_PROMPT_PLAN",0)|option("VF_OTHER_PLAN",0);
    vflink::Overlap ff_send;
    vflink::Mirror mirror;
#ifdef VF_WARM_CACHE
    vfwarm::Cache warm;
#endif
    float* ff_peer=nullptr;
    bool sent_ff=false;
    vfnext::Gather next_rows;
    float *next_word=nullptr,*next_emb=nullptr;
    unsigned long long prepared=0,embedding_checks=0,embedding_us=0;
    bool verify_prefetch=option("VF_GATHER_AUDIT",0);
    void stage(int b,int t,const int* tokens,vfhc::History* history){
        auto start=std::chrono::steady_clock::now();
        require(rank==0&&next_word&&next_emb&&b*t<=limit,"next prompt size");
        std::vector<vfhc::History> prior;
        if(verify_prefetch)prior.assign(history,history+b);
        for(int n=0;n<b*t;++n)model.embedding(tokens[n],next_word+2048*n);
        const int* ple_tok=tokens;
        if(model.has_pictures()){
            ple_tokens.resize(b*t);
            for(int n=0;n<b*t;++n)ple_tokens[n]=tokens[n]>=Model::PIC_BASE?248056:tokens[n];
            ple_tok=ple_tokens.data();
        }
        if(table.sharded)
            vfhc::gather_sharded_bf16(b,t,ple_tok,history,table.shard_ptrs.data(),table.shard_ptrs.size(),table.rows_per_shard,next_emb);
        else if(vfplan::active(vfplan::unique))
            next_rows.unique(b,t,ple_tok,history,table.data,table.type,next_emb);
        else vfhc::gather(b,t,ple_tok,history,table.data,table.type,next_emb);
        ++prepared;
        embedding_us+=std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now()-start).count();
        if(verify_prefetch){
            std::vector<float> ref(size_t(b*t)*2048);
            vfhc::gather(b,t,ple_tok,prior.data(),table.data,table.type,ref.data());
            require(memcmp(next_emb,ref.data(),ref.size()*sizeof(float))==0,"PLE prefetch mismatch");
            for(int j=0;j<b;j++)require(prior[j].last==history[j].last&&prior[j].older==history[j].older,
                                         "PLE predicted history");
            embedding_checks+=ref.size();
        }
    }
#endif
#ifdef VF_GROUP_DECODE
    int group_mode=option("VF_GROUP_PLAN",0);
#ifdef VF_TAIL_MOE
    int tail_plan=option("VF_TAIL_PLAN",0);
#endif
    int prompt_group=option("VF_GROUP_PROMPT",0);
#endif
    int stripe=option("VF_STRIPE",0);
    int routing=option("VF_ROUTE",0),shared_gate=option("VF_SHARED",0),shared_tile=option("VF_SHARED_TILE",8);
    int formats=option("VF_EXPAND",0),tile=option("VF_TILE",8);
    int layout(const string& name,const Weight& w)const{
        if(w.l!=1||!expand::packed(w.type))return 0;
        if(name=="output.weight")return formats&16;
        if(name.find("hc_")!=string::npos||name.find("nextn.")!=string::npos||name.find("ple_")!=string::npos)return 0;
        return formats&(w.type==8?8:w.type==14?4:w.type==23?2:1);
    }
    size_t packed_size(const Weight& w)const{
#if defined(VFEXPERT_TPDIRECT) && defined(VF_TP)
        int bit=w.type==21?1:w.type==18?2:4;
        if(w.l==256&&(prepack&bit))return vfexpert::tp_prepack_bytes(w.type);
#endif
        return 0;
    }
    void mat(cudaStream_t s,int n,const float* x,const Weight& w,float* y,float* peer=nullptr){
#ifdef VF_WARM_CACHE
        if(tensor::mode&&n>=tensor::minimum&&vfwarm::apply(s,n,w.k,w.m,x,w.dev,w.type,y))return;
#else
        if(tensor::mode&&n>=tensor::minimum&&tensor::apply(s,n,w.k,w.m,x,w.dev,w.type,y))return;
#endif
#ifdef VF_PROMPT_LAB
        if(product_mode && !vfplan::prompting && tile==8 && w.type>=expand::tag &&
           w.k==2048 && (w.m==6144 || w.m==4096 || w.m==2048) &&
           (n==56 || ((product_mode==3||product_mode==5) && n>0 && n<56 && n%7==0)) &&
           (product_mode!=1 || w.m==6144)){
            const int t=w.type-expand::tag, nk=n*2048, count=n*w.m;
            require(product_mode>=1 && product_mode<=5 && expand::packed(t) &&
                    tmpq && size_t(nk)*5/4<=tmpcount*sizeof(QuantRow),"decode product");
            auto* packed=(Byte*)tmpq;
            auto* weights=(const Byte*)w.dev;
            expand::make_x<<<nk/256,256,0,s>>>(x,packed,(float2*)(packed+nk),nk);
            if(plan.reference){
                expand::run<2048>(s,n,w.m,t,weights,packed,plan.reference,8);
                check(cudaMemsetAsync(y,255,size_t(count)*sizeof(float),s),"poison product");
            }
            if(product_mode==5&&n==56){
                int kind=expand::affine(t)?2:t==14?1:0;
                check(vfexpandmath::launch_bias(s,n,w.m,kind,(const int4*)packed,
                    (const float2*)(packed+nk),(const int4*)weights,
                    (const float*)(weights+size_t(w.m)*2048),y,3,peer),"folded product");
            }else if(product_mode==4)expand_tiles::call<8,2,true>(s,n,w.m,t,weights,packed,y,peer);
            else expand_tiles::call<8,2,true,8,true>(s,n,w.m,t,weights,packed,y,peer);
            if(peer)pushed_block=true;
            if(plan.reference)
                vfplan::compare<<<(count+255)/256,256,0,s>>>(count,plan.reference,y,plan.errors);
            ++product_built;
            return;
        }
#endif
        if(w.type>=expand::tag){
            expand::mat(s,n,x,w,y,tile,peer);
            if(peer)pushed_block=true;
            return;
        }
#ifdef VF_PROMPT_LAB
        if((plain_mode&1)&&(stripe&2)&&!vfplan::prompting&&!vfhc::prompt_arithmetic&&
           n>=7&&n<=56&&n%7==0&&w.l==1&&w.k==2048&&(w.type==0||w.type==30)&&
           (w.m==256||w.m==512||w.m==128||(w.m==32&&n>=21)||w.m==1)){
            int count=n*w.m;
            if(plan.reference){
                vfhc::stripe_mat(s,n,x,w,plan.reference,stripe);
                check(cudaMemsetAsync(y,255,count*sizeof(float),s),"poison plain");
            }
            bool ok=vfhc::mad::launch(s,n,w.k,w.m,x,w.dev,w.type,y,w.m==1?14:w.m==32?5:9);
            require(ok,"plain dispatch");
            if(plan.reference)
                vfplan::compare<<<(count+255)/256,256,0,s>>>(count,plan.reference,y,plan.errors);
            ++plain_built;
            return;
        }
#endif
        vfhc::stripe_mat(s,n,x,w,y,stripe);
    }
    vector<Layer> layer;
    std::unique_ptr<lamq::LamqStore> lamq_store;
    bool is_lamq()const{return lamq_store!=nullptr;}
#ifdef VF_NV4
    rad::Experts nv4;
#endif
    vfhc::PLE ple{};
    vfhc::EH eh{};
    vfhc::HC final_head{},mtp_head{};
    Weight* output=nullptr;
    float *word,*emb,*r,*mixed,*coeff,*scratch,*block,*p,*z,*y,*ba,*gb;
    float *ple_history,*logits,*partial,*hword,*hemb;
    float *states,*carry,*draft_in,*target_r,*margins=nullptr,*hmargin=nullptr;
    int *pos,*pending,*ids,*winners,*partial_id,*hpos,*hpending,*hwinners;
    int *rope_delta=nullptr,*hrope_delta=nullptr;
    const int *mrope=nullptr;
    std::vector<int> ple_tokens;
    Byte* qsa_pool;
#ifdef VF_KV_VMM
    vfkv::Pool kv;
    void map_qsa(int i,Byte* base){
        const auto cfg=vflayer::select(vflayer::settings(),i);
        require(!static_qsa && qsa_heads==1 && (cfg.bits==44||cfg.bits==66||cfg.bits==88),
                "VMM requires TP2 packed attention");
        for(int slot=0;slot<slots;slot++){
            const auto z=vflayer::layout(cfg,1,1,C,qsa_heads,slot,slots);
#ifdef VF_COLD_ALIAS
            require(z.alias.shared==0,"VMM does not support cold aliasing");
#endif
            require(z.cold && z.front>=4 && (!z.tiered || z.cold_len[0]==C/4-z.front-z.tail),
                    "VMM requires a uniform full-address layout");
            // Even idle rows of a captured decode graph write the hot rings
            // and the first pooled index keys. Keep those addresses live.
            kv.span(slot,base+z.p.k,size_t(z.hot)*2048);
            kv.span(slot,base+z.p.v,size_t(z.hot)*2048);
            kv.span(slot,base+z.p.rk,vfqsa::detail::ring*256);
            kv.span(slot,base+z.p.pk,4*256);
            kv.span(slot,base+z.p.pk,size_t(z.p.G)*256,256,4);
            const size_t groups=z.tiered?z.cold_len[0]:z.cold;
            const size_t packed=size_t(z.kbits)*128;
            kv.span(slot,base+z.ck,groups*packed,packed,4);
            kv.span(slot,base+z.cv,groups*packed,packed,4);
            kv.span(slot,base+z.ks,groups*64,64,4);
            kv.span(slot,base+z.vs,groups*64,64,4);
        }
    }
#endif
    void *aux;
#ifdef VF_HARVEST
    int* queue_sample=nullptr;
#endif
#if defined(VF_TAIL_IDS) && defined(VF_TP)
    int* tail_buffer=nullptr;
#endif
#ifdef VF_TOKEN_TRACE
    int* token_records=nullptr;
#endif
#ifdef VF_PREFILL_TRACE
    int* prompt_records=nullptr;
#endif
    size_t rec_bytes=0;
    int ls=0,le=40,rank=-1;
    size_t aux_bytes=0;
    half* tc_base=nullptr;
    void select(){
        if(rank>=0)check(cudaSetDevice(rank),"select tensor rank");
        bind_q(aux,aux_bytes);tensor::buf=tc_base;
#ifdef VF_PROMPT_LAB
        vfplan::ctx=&plan;
#ifdef VF_WARM_CACHE
        vfwarm::bind(warm);
#endif
#endif
    }
    double mib(){return double(mem.used+(lamq_store?lamq_store->weight_bytes:0))/(1u<<20);}
    Engine(Model& m,Table& t,int b,int cap,int maxN,bool spec,int nl,int device=-1,int width=2):
        model(m),table(t),slots(b),C(cap),limit(maxN),layers(nl),maxout(b*(spec?width:1)),
        fast_hc(option("VF_FAST_HC",0)),draft(spec),layer(41) {
        require(width>=1&&width<=max_width&&maxout<=out_rows,"decode width");
        if(fixed_tile==1)fixed_tile=vfstability::verification_tile(b,C,qsa_heads);
        require(fixed_tile==0||fixed_tile==64||fixed_tile==128||fixed_tile==256,"fixed attention width");
        require(nl>=1&&nl<=40&&b>=1&&b<=16&&cap>=1&&cap<=1048576&&
            maxN>=maxout&&maxN<=512&&(!draft||nl==40),"engine bounds");
        rank=device;require((splits==2&&(rank==0||rank==1))||(splits==1&&rank==-1),"rank selection");
        le=layers;
#if defined(VF_VERIFY_GDN) && defined(VF_TP) && defined(VF_LOOKAHEAD8)
        require(verify_mode==0||verify_mode==1,"GDN verifier mode");
        if(verify_mode)fprintf(stderr,"GDN verification rank=%d batch=%d width=%d mode=%d\n",rank,b,width,vfgdn::wide_verify_choice(b,width));
#endif
        require(static_qsa>=0&&static_qsa<=3&&screen>=0&&screen<=1,"attention and screen options");
        if(C>vfstatic::max_dense)static_qsa=0;
        if(const char* tap=getenv("VF_TRACE"))trace=std::make_unique<Trace>(tap);
        size_t size=0;int rcount=0,qcount=0;
        if(m.is_lamq){
            // Disable GGUF-specific knobs when running LookAtMyQuant
            formats=0;prepack=0;screen=0;stripe=0;fast_hc=0;
            if(!getenv("VF_ROUTE"))routing=3;       // bit-exact 256-thread rank_route (~2.5 us vs 10.6 us top8!)
            if(!getenv("VF_NVLINK_PUSH"))nvlink_push=1; // fused NVLink peer_block push across all 80 stages!
#ifdef VF_GROUP_DECODE
            group_mode=0;prompt_group=0;
#ifdef VF_TAIL_MOE
            tail_plan=0;
#endif
#endif
#if defined(VF_VERIFY_GDN) && defined(VF_TP) && defined(VF_LOOKAHEAD8)
            verify_mode=0;
#endif
#ifdef VF_PROMPT_LAB
            product_mode=0;plain_mode=0;mixer_mode=0;enabled=0;
#endif
            lamq_store=std::make_unique<lamq::LamqStore>();
            vfcache::Norms qsa_norms_tmp[41]{};
            lamq_store->load(queue,m.lamq_dir,rank,nl,draft,maxN,maxout,qsa_norms_tmp);
            for(int i=0;i<nl+draft;i++){
                auto& l=layer[i];
                l.linear=lamq_store->layers[i].linear;
                if(l.linear)++rcount;
                else{l.ns=qsa_norms_tmp[i];++qcount;}
            }
        }else{
        // Leave the random-access vocabulary and PLE tables on the CPU.
        auto resident=[&](const string& s){
            int i=layer_of(s);
#ifdef VF_NV4
            if(nv4.enabled(i)&&m.weights.at(s).l==256)return false;
#endif
            return i>=0 ? i<nl||(i==40&&draft) : nl==40&&s!="token_embd.weight";
        };
        size_t wp=0;
        for(auto& kv:m.weights)if(resident(kv.first)){
            auto w=kv.second;partition(kv.first,w,rank).shape(w);
            size_t ep=packed_size(w);
            wp+=align256(ep?ep:layout(kv.first,w)?expand::bytes(w.type,size_t(w.k)*w.m):w.bytes);
        }
        size_t avail,total;
        check(cudaMemGetInfo(&avail,&total),"device memory");
        fprintf(stderr,"native weights_mib=%.2f free_mib=%.2f\n",wp/1048576.,avail/1048576.);
        auto* dst=mem.take(wp);
        vector<Byte> staged;
        Byte* temp=nullptr;constexpr size_t capbytes=16u<<20;
        if(formats||prepack)check(cudaMalloc((void**)&temp,capbytes),"staging");
        for(auto& kv:m.weights)if(resident(kv.first)){
            auto& w=kv.second;w.dev=dst;
            auto shard=partition(kv.first,w,rank);
            const auto* source=w.host;
            if(shard.bands){
                if(shard.bands==1)w.host+=rank*(w.bytes/2);
                else{
                    staged.resize(w.bytes/2);
                    shard.copy(w,rank,staged.data());
                    w.host=staged.data();
                }
                shard.shape(w);
            }
#if defined(VFEXPERT_TPDIRECT) && defined(VF_TP)
            if(auto ep=packed_size(w)){
                w.type=vfexpert::tp_stage(queue,w.host,w.type,w.dev,temp,capbytes);
                w.bytes=ep;
            }else
#endif
            if(layout(kv.first,w))expand::stage(queue,w,temp,capbytes);
            else check(cudaMemcpyAsync(dst,w.host,w.bytes,cudaMemcpyHostToDevice,queue),"upload");
            if(shard.bands>1)queue.sync();
            w.host=source;
#ifdef VFEXPERT_COMPACT
            if(w.l==256&&w.type<1000&&option("VF_COMPACT",0)){
#ifdef VF_TP
                w.type=vfexpert::tp_compact_inplace(queue,w.dev,w.type);
#else
#ifdef VFEXPERT_DIRECT4
                if(w.type==12){vfexpert::compact_q4_inplace(queue,w.dev);w.type=vfexpert::compact_q4_k;}
                else
#endif
                    w.type=vfexpert::compact_inplace(queue,w.dev,w.type);
#endif
            }
#endif
            dst+=align256(w.bytes);
        }
        if(temp){queue.sync();check(cudaFree(temp),"free staging");}
#ifdef VF_NV4
        nv4.load(rank,nl,draft,mem,queue);
#endif
        for(int i=0;i<nl+draft;i++){
            auto& l=layer[i];
            auto W=[&](const char* name,int d,int f=1,int e=1){
                auto full=key(i,name);
                Weight spec{nullptr,nullptr,size_t(d)*f*e*4,d,f,e,0};
                partition(full,spec,rank).shape(spec);
                return &m.get(i,name,spec.k,spec.m,spec.l);
            };
            l.attn=load_hc(m,i,"hc_attn");l.ffn=load_hc(m,i,"hc_ffn");
            l.linear=i<40&&(i%4)!=3;
            if(l.linear){
                l.q=W("attn_qkv_gate.weight",2048,12288);
                l.ba=W("ssm_beta_alpha.weight",2048,64);
                l.conv=W("ssm_conv1d.weight",4,8192)->f32();
                l.a=W("ssm_a",32)->f32();l.bias=W("ssm_dt.bias",32)->f32();
                l.norm=W("ssm_norm.weight",128)->f32();
                l.out=W("ssm_out.weight",4096,2048);
                ++rcount;
            }else{
                l.q=W("attn_q.weight",2048,8192);
                l.k=W("attn_k.weight",2048,512);l.v=W("attn_v.weight",2048,512);
                l.iq=W("indexer.q_proj.weight",2048,512);l.ik=W("indexer.k_proj.weight",2048,128);
                l.ns={W("attn_q_norm.weight",256)->f32(),W("attn_k_norm.weight",256)->f32(),
                      W("indexer.q_norm.weight",128)->f32(),W("indexer.k_norm.weight",128)->f32()};
                l.out=W("attn_output.weight",4096,2048);++qcount;
            }
            l.router=W("ffn_gate_inp.weight",2048,256);
#ifdef VF_NV4
            if(!nv4.enabled(i))
#endif
            {
            l.g=W("ffn_gate_exps.weight",2048,512,256);
            l.u=W("ffn_up_exps.weight",2048,512,256);
            l.d=W("ffn_down_exps.weight",512,2048,256);
            }
            l.sg=W("ffn_gate_shexp.weight",2048,512);l.su=W("ffn_up_shexp.weight",2048,512);
            l.sd=W("ffn_down_shexp.weight",512,2048);l.route_s=W("ffn_gate_inp_shexp.weight",2048);
#ifdef VF_TP
            if(l.g)require(vfexpert::tp_supported(l.g->type)&&vfexpert::tp_supported(l.u->type)&&vfexpert::tp_supported(l.d->type),"TP expert format");
#else
            require(vfexpert::supported(l.g->type)&&vfexpert::supported(l.u->type)&&vfexpert::supported(l.d->type),"expert format");
#endif
            if(i==1){
                auto* key=W("ple_key.weight",2048,8192);auto* value=W("ple_value.weight",2048,2048);auto* cv=W("ple_conv1d.weight",4,8192);
                ple={W("ple_norm_key.weight",8192)->f32(),W("ple_norm_query.weight",8192)->f32(),W("ple_norm_conv.weight",8192)->f32(),
                     key->dev,value->dev,cv->dev,key->type,value->type,cv->type};
            }
            if(i==40){
                auto* proj=W("nextn.eh_proj.weight",4096,2048);
                eh={W("nextn.enorm.weight",2048)->f32(),W("nextn.hnorm.weight",8192)->f32(),proj->dev,proj->type};
                mtp_head=load_hc(m,40,"nextn.hc_head",true);
            }
        }
        if(nl==40){
            final_head=load_hc(m,-1,"output_hc",true);
            output=&m.get(-1,"output.weight",2048,248320/splits);
            if(screen){
                require(!trace&&(stripe==0||stripe==2),"strict greedy screen needs original reduction");
                filter.prepare(queue,mem,*output,rank,maxout);
            }
        }
        } // end !m.is_lamq
        // A decode pass reads at most two rows per active lane. Prefill can
        // use more input rows but only needs each prompt's last full logits.
        size_t recsize=Recurrent::count(b),qs=related_cache_bytes(qcount);
        rec_bytes=sizeof(float)*recsize*rcount;
        states=mem.data<float>(std::max<size_t>(1,recsize*rcount));
        require(!qcount||qs,"invalid cache layout");
#ifdef VF_KV_VMM
        qsa_pool=reinterpret_cast<Byte*>(kv.reserve(rank,qs));
#else
        qsa_pool=mem.take(std::max<size_t>(1,qs));
#endif
        int gr=0,qa=0;
        for(int i=0;i<nl+draft;i++){
            auto& l=layer[i];
            if(l.linear)l.rec=Recurrent::bind(states+gr++*recsize,b);
            else {
                l.cache=qsa_pool+related_cache_bytes(qa++);
#ifdef VF_KV_VMM
                map_qsa(i,l.cache);
#endif
            }
        }
#ifdef VF_KV_VMM
        kv.resize(0,0,true);
#endif
        ple_history=mem.data<float>(vfhc::history_floats(b));
        int n=maxN;
        auto f=[&](int cols){return mem.data<float>(size_t(cols)*n);};
        r=f(8192);mixed=f(2048);coeff=f(4);block=f(2048);
        word=f(2048);emb=f(2048);p=f(12288);z=f(8192);y=f(4096);ba=f(64);gb=f(64);
        scratch=f(18432);
        if(draft){carry=mem.data<float>(b*8192);draft_in=f(8192);target_r=f(8192);}
#ifdef VF_TOKEN_TRACE
        require(b==4 && (width==4 || width==1) && maxout==4*width,"VFT1 requires width 1 or 4, C4");
        token_records=mem.data<int>(40*vfexpert::token::words(maxout));
#endif
#ifdef VF_HARVEST
        if(option("VF_SAMPLE_ROWS",0))queue_sample=mem.data<int>(40*vfexpert::prefill::words(maxout));
#endif
#if defined(VF_TAIL_IDS) && defined(VF_TP)
        if(option("VF_CAPTURE_TAIL",0))tail_buffer=mem.data<int>(40*8*maxout);
#endif
        ids=mem.data<int>(n*8);pending=mem.data<int>(b);pos=mem.data<int>(b);
        rope_delta=mem.data<int>(b);
        winners=mem.data<int>(maxout);margins=mem.data<float>(maxout);
        if(!screen){
            partial_id=mem.data<int>(maxout*128);partial=mem.data<float>(maxout*128);
            logits=mem.data<float>(size_t(maxout)*(m.is_lamq?124160:248320));
        }else{partial_id=nullptr;partial=logits=nullptr;}
        hpos=host.data<int>(b);hpending=host.data<int>(b);hrope_delta=host.data<int>(b);
        hwinners=host.data<int>(maxout);hmargin=host.data<float>(maxout);
        hword=host.data<float>(n*2048);hemb=host.data<float>(n*2048);
#ifdef VF_TP
        size=std::max(mm_bytes(n),vfexpert::tp_scratch_bytes(n));
#ifdef VF_NV4
        if(nv4.prefix)size=std::max(size,vfexpert::nv4::scratch_bytes(n));
#endif
#else
        size=std::max(mm_bytes(n),vfexpert::scratch_bytes(n));
#endif
        for(int rows=1;rows<=std::min(128,n);rows++)
            size=std::max(size,vfcache::scratch_bytes(1,rows,std::max(C,rows),qsa_heads));
        aux=mem.take(size);
        bind_q(aux,size);aux_bytes=size;
        tensor::mode=m.is_lamq?0:option("VF_TC",0);tensor::minimum=option("VF_TC_MIN",64);
        // Dense prefill WMMA and sparse decode use different arithmetic.
        // Do not switch arithmetic when 8-stream verification reaches 64 rows.
        if(max_width>4&&maxout>=64)tensor::minimum=std::max(tensor::minimum,65);
        require(tensor::mode>=0&&tensor::mode<=2&&tensor::minimum>=16,"tensor core mode");
        if(tensor::mode){
            tensor::capacity=size_t(n)*16384;
            tensor::buf=(half*)mem.take(tensor::bytes(n));before_mm=tensor::apply;
        }else {tensor::buf=nullptr;before_mm=nullptr;}
        tc_base=tensor::buf;
#ifdef VF_PROMPT_LAB
        vfplan::current=m.is_lamq?0:option("VF_PROMPT_PLAN",0);
        vfplan::audit=option("VF_BLAS_AUDIT",0);
#ifdef VF_WARM_CACHE
#ifdef VF_FRONT_LAB
        require(enabled>=0 && !(enabled&~(255|vf_front::both)) && (!enabled||tensor::mode==1),"unsupported prefill plan");
        for(auto profile:{vfplan::current,m.is_lamq?0:option("VF_OTHER_PLAN",0)})
            require((profile&vf_front::both)!=vf_front::both,"choose a single convolution method");
#else
        require(enabled>=0 && enabled<256 && (!enabled||tensor::mode==1),"unsupported prefill plan");
#endif
#else
        require(enabled>=0 && enabled<128 && (!enabled||tensor::mode==1),"unsupported prefill plan");
#endif
        if(enabled&vfplan::next && rank==0){
            next_word=host.data<float>(size_t(n)*2048);
            next_emb=host.data<float>(size_t(n)*2048);
            next_rows.init(n);
        }
        require(!(enabled&vfplan::unique)||(enabled&vfplan::next),"unique gather needs lookahead");
        const int wide_hc=m.is_lamq?0:option("VF_HC_WIDE",0);
        require(wide_hc==0 || (wide_hc==1 && (enabled&vfplan::dense)), "VF_HC_WIDE requires dense prefill");
        plan.use_wide=wide_hc==1;
        plan.init(queue,mem,n,enabled,vfplan::audit);
        vfplan::ctx=&plan;
#endif
#ifdef VF_GROUP_DECODE
#ifdef VF_TAIL_MOE
        require(!tail_plan||(tail_plan==1&&group_mode==2&&slots==8&&maxout==56&&prepack==3),"expected W7 B8 mask3 for expert tails");
#endif
        require(group_mode>=0 && group_mode<=6 && (!group_mode||prepack==3),"unsupported grouped decode plan");
        require(prompt_group>=0 && prompt_group<=2 && (!prompt_group||prepack==3||prepack==7),"unsupported grouped prompt plan");
#endif
        queue.sync();
        fprintf(stderr,"native allocated_mib=%.2f recurrent_mib=%.2f cache_mib=%.2f B=%d C=%d N=%d\n",mib(),rec_bytes/1048576.,qs/1048576.,b,C,n);
        reset();
    }
    size_t related_cache_bytes(int count)const{
        if(!count)return 0;
        if(static_qsa)return size_t(count)*vfstatic::cache_bytes(slots,C,qsa_heads);
        return vflayer::total_bytes(count,slots,C,qsa_heads);
    }
    void reset(){
#if defined(VF_STATE_PROOF) && defined(VF_TP)
        if(vfproof::level()){
#ifdef VF_KV_VMM
            require(false,"VF_STATE_PROOF is not supported with VF_KV_VMM");
#else
            require(layers==40,"full state proof only");
            check(cudaMemsetAsync(qsa_pool,0,related_cache_bytes(10+draft),queue),"clear proof KV");
            check(cudaMemsetAsync(ple_history,0,vfhc::history_floats(slots)*sizeof(float),queue),"clear proof PLE");
#endif
        }
#endif
        if(rec_bytes)check(cudaMemsetAsync(states,0,rec_bytes,queue),"clear recurrence");
        if(draft)check(cudaMemsetAsync(carry,0,slots*8192*sizeof(float),queue),"clear carry");
        std::fill_n(hpending,slots,0);std::fill_n(hpos,slots,0);std::fill_n(hrope_delta,slots,0);
        check(cudaMemsetAsync(rope_delta,0,slots*sizeof(int),queue),"clear rope_delta");
        mrope=nullptr;
        queue.sync();
    }
    template<class T> void cmp(const char* name,int i,T* x,int n,bool restore=true){
        if(trace)trace->compare(queue,i>=0?string(name)+"-"+std::to_string(i):name,x,n,restore);
    }
    template<class T> void upload(T* dst,const T* src,size_t n){
        check(cudaMemcpyAsync(dst,src,n*sizeof(T),cudaMemcpyHostToDevice,queue),"input");
    }
    void begin(int B,int T){
        VF_SCOPE("input_init",0,rank);
        upload(pos,hpos,B);upload(pending,hpending,B);upload(rope_delta,hrope_delta,B);
        upload(word,hword,B*T*2048);upload(emb,hemb,B*T*2048);
        if(trace)trace->next();
        cmp("model.input_embed",-1,word,B*T*2048);
        cmp("ple_embd",-1,emb,B*T*2048);
        vfhc::init(queue,B*T,word,r);
        cmp("hc_init",-1,r,B*T*8192);
    }
    void share(int i,int N,bool attn){
        VF_SCOPE(attn?"mix_attention":"mix_ffn",i,rank);
        if(is_lamq()){
            auto& ll=lamq_store->layers[i];
            lamq::hc_mix(queue,N,attn?ll.attn_hc:ll.ffn_hc,r,mixed,coeff,scratch,lamq_store->dsc);
            cmp("hc_mixed",i,mixed,N*2048);
            return;
        }
        auto& l=layer[i];
        auto hc=attn?l.attn:l.ffn;
        if(tensor::mode&&N>=tensor::minimum)vfhc::mix(queue,N,hc,r,mixed,coeff,scratch);
#ifdef VF_PROMPT_LAB
        else if(fast_hc==4 && mixer_mode && !vfplan::prompting && N==56 &&
                hc.down_type==8 && hc.up_type==8){
            if(plan.reference){
                vfhc::transpose_mix(queue,N,hc,r,plan.reference,plan.reference+N*2048,scratch);
                check(cudaMemsetAsync(mixed,255,N*2048*sizeof(float),queue),"poison mixer");
                check(cudaMemsetAsync(coeff,255,N*4*sizeof(float),queue),"poison coeff");
            }
            hc56::mix(queue,N,hc,r,mixed,coeff,scratch,2,8);
            if(plan.reference){
                vfplan::compare<<<N*8,256,0,queue>>>(N*2048,plan.reference,mixed,plan.errors);
                vfplan::compare<<<1,256,0,queue>>>(N*4,plan.reference+N*2048,coeff,plan.errors);
            }
            ++hc_built;
        }
#endif
        else if(fast_hc==4)vfhc::transpose_mix(queue,N,hc,r,mixed,coeff,scratch);
        else if(fast_hc==2||fast_hc==3)vfhc::reflect(queue,N,hc,r,mixed,coeff,scratch,fast_hc==2);
        else if(fast_hc)vfhc::fast_mix(queue,N,hc,r,mixed,coeff,scratch,2,1);
        else vfhc::mix(queue,N,hc,r,mixed,coeff,scratch);
        cmp("hc_mixed",i,mixed,N*2048);
    }
    void linear(int i,int B,int T,int slot,bool verify){
        VF_SCOPE("recurrent_attention",i,rank);
        auto& l=layer[i];auto rec=l.rec;
        rec.state+=slot*vh*128*128;rec.history+=slot*conv_ring*channels;
        rec.tail_k+=slot*tails*hk;rec.tail_u+=slot*tails*hv;rec.tail_g+=slot*tails*vh;
        int N=B*T;
        if(is_lamq()){
            auto& ll=lamq_store->layers[i];
            auto& dsc=lamq_store->dsc;
            // dsc.x_fp16 ALREADY holds FP16(mixed) from k_hc_collapse_f16!
            lamq::matmul(queue,N,mixed,ll.gdn_qkvz,p,dsc,0,0,true);
            lamq::matmul(queue,N,mixed,ll.gdn_ba,ba,dsc,0,0,true);
            conv<<<dim3(vh,B),256,0,queue>>>(T,pos,p,(const float4*)ll.gdn_conv,rec.history,z);
            factors<<<dim3(vh/4,N),128,0,queue>>>((float4*)z,ba,ll.gdn_bias,ll.gdn_a,gb);
            if(verify){
                require(T>=2&&T<=max_width,"verify width");
                if(T==2)recur<2,true><<<dim3(vh*32,B),128,0,queue>>>(T,pending,z,gb,rec,y);
                if(T==3)recur<3,true><<<dim3(vh*32,B),128,0,queue>>>(T,pending,z,gb,rec,y);
                if(T==4)recur<4,true><<<dim3(vh*32,B),128,0,queue>>>(T,pending,z,gb,rec,y);
#ifdef VF_LOOKAHEAD8
                if(T==5)recur<5,true><<<dim3(vh*32,B),128,0,queue>>>(T,pending,z,gb,rec,y);
                if(T==6)recur<6,true><<<dim3(vh*32,B),128,0,queue>>>(T,pending,z,gb,rec,y);
                if(T==7)recur<7,true><<<dim3(vh*32,B),128,0,queue>>>(T,pending,z,gb,rec,y);
                if(T==8)recur<8,true><<<dim3(vh*32,B),128,0,queue>>>(T,pending,z,gb,rec,y);
#endif
                save_tail<<<dim3(hk/256,B,T-1),256,0,queue>>>(rec,z,gb);
            }else{
                recur<0,true><<<dim3(vh*32,B),128,0,queue>>>(T,nullptr,z,gb,rec,y);
            }
            gated<<<N*vh/4,128,0,queue>>>((float4*)y,(const float4*)p,(const float4*)ll.gdn_norm);
            if(block&&lamq::matmul(queue,N,y,ll.out,block,dsc,0,0,false,false,peer_block))pushed_block=true;
            return;
        }
        mat(queue,N,mixed,*l.q,p);cmp("linear_attn_qkvz",i,p,N*projection);
        mat(queue,N,mixed,*l.ba,ba);cmp("beta_alpha",i,ba,N*vh*2);
#if defined(VF_FRONT_LAB) && defined(VF_PROMPT_LAB)
        if(verify||!vfplan::prompting||!vf_front::run(vfplan::current,B,T,pos,p,(const float4*)l.conv,
                                                     rec.history,z,ba,l.bias,l.a,gb,queue))
#endif
        {
            conv<<<dim3(vh,B),256,0,queue>>>(T,pos,p,(const float4*)l.conv,rec.history,z);
            cmp("conv_output_silu",i,z,N*channels);
            factors<<<dim3(vh/4,N),128,0,queue>>>((float4*)z,ba,l.bias,l.a,gb);
        }
        if(verify){
            require(T>=2&&T<=max_width,"verify width");
#if defined(VF_VERIFY_GDN) && defined(VF_TP) && defined(VF_LOOKAHEAD8)
            if(!vfgdn::launch_verify_wide(verify_mode,B,T,pending,z,gb,rec,y,queue))
#endif
            {
            if(T==2)recur<2><<<dim3(vh*32,B),128,0,queue>>>(T,pending,z,gb,rec,y);
            if(T==3)recur<3><<<dim3(vh*32,B),128,0,queue>>>(T,pending,z,gb,rec,y);
            if(T==4)recur<4><<<dim3(vh*32,B),128,0,queue>>>(T,pending,z,gb,rec,y);
#ifdef VF_LOOKAHEAD8
            if(T==5)recur<5><<<dim3(vh*32,B),128,0,queue>>>(T,pending,z,gb,rec,y);
            if(T==6)recur<6><<<dim3(vh*32,B),128,0,queue>>>(T,pending,z,gb,rec,y);
            if(T==7)recur<7><<<dim3(vh*32,B),128,0,queue>>>(T,pending,z,gb,rec,y);
            if(T==8)recur<8><<<dim3(vh*32,B),128,0,queue>>>(T,pending,z,gb,rec,y);
#endif
            }
            save_tail<<<dim3(hk/256,B,T-1),256,0,queue>>>(rec,z,gb);
        }else {
#if defined(VF_SPLIT_GDN) && defined(VF_PROMPT_LAB)
            if(!vfgdn::launch(vfplan::active(16),B,T,z,gb,rec,y,queue))
#endif
                recur<0><<<dim3(vh*32,B),128,0,queue>>>(T,nullptr,z,gb,rec,y);
        }
#ifdef VF_DELTA_TAPE
        if(!verify)vftape::record(queue,i,rank,B,T,hpos[0],z,gb,y,scratch);
#endif
        cmp("attn_output",i,y,N*hv);
        gated<<<N*vh/4,128,0,queue>>>((float4*)y,(const float4*)p,(const float4*)l.norm);
        cmp("final_output",i,y,N*hv);
#ifdef VF_PROMPT_LAB
        if(!mirror.begin(queue,i,N,y,*l.out,block))
#endif
            mat(queue,N,y,*l.out,block,peer_block);
        cmp("linear_attn_out",i,block,N*2048);
    }
    void attention(int i,int B,int T,int slot,const int* positions){
        VF_SCOPE("attention",i,rank);
        auto& l=layer[i];
        int N=B*T;
        float* k=p+N*8192,*v=k+N*512,*iq=v+N*512,*ik=iq+N*512;
        if(is_lamq()){
            auto& ll=lamq_store->layers[i];
            auto& dsc=lamq_store->dsc;
            // Fused 5-in-1 QSA projection [5248, 2048] using pre-converted FP16(mixed) in dsc.x_fp16!
            lamq::matmul(queue,N,mixed,ll.qsa_all,scratch,dsc,0,0,true);
            int n4 = N * (5248 / 4);
            lamq::k_split_qsa_5248<<<(n4 + 255) / 256, 256, 0, queue>>>(
                N, (const float4*)scratch, (float4*)p, (float4*)k, (float4*)v, (float4*)iq, (float4*)ik);
        }else{
            mat(queue,N,mixed,*l.q,p);cmp("Qcur_full",i,p,N*8192);
            mat(queue,N,mixed,*l.k,k);cmp("Kcur_raw",i,k,N*512);
            mat(queue,N,mixed,*l.v,v);cmp("Vcur",i,v,N*512);
        }
        bool pinned=fixed_tile&&T<=(vfhc::prompt_arithmetic?4:max_width);
        bool dense=!pinned&&short_qsa&&C<=2048&&T<=2;
        const int* mr=(B==1)?mrope:nullptr;
        if(static_qsa){
            int tile=pinned?fixed_tile:(static_qsa==1||(static_qsa==3&&T>2))?-1:0;
            check(vfstatic::launch_at({p,k,v,nullptr,nullptr,rope_delta,mr},l.ns,y,positions,l.cache,aux,B,T,C,queue,qsa_heads,slot,slots,0,tile),"bounded attention");
        }else{
        if(!dense&&!is_lamq()){
            mat(queue,N,mixed,*l.iq,iq);cmp("indexer_q_raw",i,iq,N*512);
        }
        if(!is_lamq()){
            mat(queue,N,mixed,*l.ik,ik);cmp("indexer_k_raw",i,ik,N*128);
        }
        vfcache::Proj qproj{p,k,v,iq,ik,rope_delta,mr};
        if(!pinned&&!dense&&qsa_shared==2&&T>4&&(T&1)==0)
            check(vfshared::launch_at(i,qproj,l.ns,y,positions,l.cache,aux,B,T,C,queue,qsa_heads,slot,slots,82),"shared prefill QSA");
        else
#ifdef VF_WIDE_QSA
        if(pinned&&(wide_qsa&1)&&C>=32768)
            check(vfspan::launch_at(i,qproj,l.ns,y,positions,l.cache,aux,B,T,C,queue,qsa_heads,slot,slots,fixed_tile),"grouped fixed QSA");
        else if(!pinned&&(wide_qsa&2)&&C>=32768&&T%8==0)
            check(vfspan::prefill_at(i,qproj,l.ns,y,positions,l.cache,aux,B,T,C,queue,qsa_heads,slot,slots),"grouped prefill QSA");
        else
#endif
        if(pinned)check(vffused::launch_at(i,qproj,l.ns,y,positions,l.cache,aux,B,T,C,queue,qsa_heads,slot,slots,fixed_tile),"fixed QSA");
        else if(dense)check(vflayer::launch_short(i,{p,k,v,nullptr,ik,rope_delta,mr},l.ns,y,positions,l.cache,aux,B,T,C,queue,qsa_heads,slot,slots,C,short_qsa==1?0:short_qsa),"dense attention");
        else if(qsa_shared&&T>4&&(T&1)==0)
            check(vfshared::launch_at(i,qproj,l.ns,y,positions,l.cache,aux,B,T,C,queue,qsa_heads,slot,slots,82),"shared prefill QSA");
        else check(vflayer::launch_at(i,qproj,l.ns,y,positions,l.cache,aux,B,T,C,queue,qsa_heads,slot,slots),"QSA");
        }
        cmp("attn_gated",i,y,N*4096);
        if(is_lamq()){
            if(block&&lamq::matmul(queue,N,y,lamq_store->layers[i].out,block,lamq_store->dsc,0,0,false,false,peer_block))pushed_block=true;
            return;
        }
#ifdef VF_PROMPT_LAB
        if(!mirror.begin(queue,i,N,y,*l.out,block))
#endif
            mat(queue,N,y,*l.out,block,peer_block);
        cmp("attn_output",i,block,N*2048);
    }
    void feed(int i,int N,int active=0,int width=0){
        auto& l=layer[i];
        share(i,N,false);
        if(is_lamq()){
            auto& ll=lamq_store->layers[i];
            auto& dsc=lamq_store->dsc;
            auto& ms=lamq_store->msc;
            cudaStream_t sh_s=ms.aux_s[3];
            // Overlap k_fwht_2048_f16(mixed) on aux_s[3] IN PARALLEL with mlp_fused + mlp_prep + route + group_routes!
            bool fwht_async = (sh_s != nullptr);
            if(fwht_async){
                check(cudaEventRecord(ms.fwht_fork_ev,queue),"fwht_fork_ev");
                check(cudaStreamWaitEvent(sh_s,ms.fwht_fork_ev,0),"fwht_fork_wait");
                lamq::launch_fwht_in_f16(sh_s,N,2048,mixed,ll.exp.gu_s_in,ms.xr_gu_f16,ms.rowscale_gu);
                check(cudaEventRecord(ms.fwht_done_ev,sh_s),"fwht_done_ev");
            }
            {VF_SCOPE("router_top8",i,rank);
            // Fused 4-in-1 MLP input projection [1288, 2048] = [sg(512)|su(512)|router(256)|route_s(1)|pad(7)]
            // using pre-converted FP16(mixed) in dsc.x_fp16!
            lamq::matmul(queue,N,mixed,ll.mlp_fused,scratch,dsc,0,0,true);
            lamq::k_mlp_prep_1288<<<N,256,0,queue>>>(scratch,dsc.x_fp16_aux,p,ba);
            route::launch(queue,N,p,ids,gb,N<=64?routing:0);}
            {VF_SCOPE("lamq_ep2_moe",i,rank);
            // Fork shared expert down_proj (pre_scaled FP16 in dsc.x_fp16_aux!) onto aux_s[3] IN PARALLEL with MoE!
            if(sh_s){
                check(cudaEventRecord(ms.sh_fork_ev,queue),"sh_fork_ev");
                check(cudaStreamWaitEvent(sh_s,ms.sh_fork_ev,0),"sh_fork_wait");
                lamq::matmul_stream(sh_s,dsc.cublas_aux,dsc.x_fp16_aux,N,nullptr,ll.sd,y,dsc,dsc.cublas_ws_aux,0,0,true);
            }
            lamq::run_moe_ep2(queue,N,rank,mixed,ids,gb,ll.exp,ms,scratch,block,peer_block,fwht_async);
            if(peer_block)pushed_block=true;
            if(sh_s){
                check(cudaEventRecord(ms.join_ev[3],sh_s),"sh_join_ev");
                check(cudaStreamWaitEvent(queue,ms.join_ev[3],0),"sh_join_wait");
            }else{
                lamq::matmul_stream(queue,dsc.cublas,dsc.x_fp16_aux,N,nullptr,ll.sd,y,dsc,dsc.cublas_ws,0,0,true);
            }}
            return;
        }
        {VF_SCOPE("router_top8",i,rank);
        mat(queue,N,mixed,*l.router,p);cmp("ffn_moe_logits",i,p,N*256);
        route::launch(queue,N,p,ids,gb,N<=64?routing:0);
        cmp("ffn_moe_topk",i,ids,N*8);cmp("ffn_moe_weights_norm",i,gb,N*8);}
#if defined(VF_STATE_PROOF) && defined(VF_TP)
        if(vfproof::level()==2){
            vfproof::routes[rank].add(ids,size_t(N)*8*sizeof(int),queue);
            vfproof::scores[rank].add(gb,size_t(N)*8*sizeof(float),queue);
        }
#endif
#if defined(VF_TAIL_IDS) && defined(VF_TP)
        if(tail_buffer&&i<40&&N<=maxout)
            check(cudaMemcpyAsync(tail_buffer+i*8*maxout,ids,size_t(N)*8*sizeof(int),cudaMemcpyDeviceToDevice,queue),
                  "anonymized route snapshot");
#endif
        {VF_SCOPE("group_experts_scatter",i,rank);
#ifdef VF_TP
#ifdef VF_NV4
        if(nv4.enabled(i))nv4.feed(queue,i,N,mixed,ids,scratch,aux);
        else
#endif
#ifdef VF_GROUP_DECODE
#ifdef VF_TAIL_MOE
        if(tail_plan==1&&group_mode==2&&prepack==3&&slots==8&&maxout==56&&i<40&&
           !vfhc::prompt_arithmetic
#ifdef VF_PROMPT_LAB
           &&!vfplan::prompting
#endif
           &&vfexpert::tail::eligible(active,width,N))
            vfexpert::tail::measured(queue,N,mixed,ids,l.g->dev,l.g->type,l.u->dev,l.u->type,l.d->dev,l.d->type,scratch,aux);
        else
#endif
        if(group_mode&&N>=12&&N<=56&&!vfhc::prompt_arithmetic
#ifdef VF_PROMPT_LAB
           && !vfplan::prompting
#endif
        )
            vfexpert::combined::launch(queue,N,mixed,ids,l.g->dev,l.g->type,l.u->dev,l.u->type,l.d->dev,l.d->type,scratch,aux,group_mode);
        else
#endif
#ifdef VF_PROMPT_LAB
        if(vfplan::active(vfplan::exchange) && N>=128){
            // Count eligible prompt matrices across all storage modes.
            const int tg=l.g->type,tu=l.u->type,td=l.d->type;
            const bool aligned=((uintptr_t(mixed)|uintptr_t(scratch)|uintptr_t(aux))&15u)==0;
            const bool direct=tg==tu && aligned && vfexpert::local::eligible(tu) && vfexpert::local::eligible(td);
            if(direct)++plan.expert_calls;
#ifdef VF_GROUP_DECODE
            if(prompt_group && (N==128||N==256||N==512)){
                const auto ok=[](int type){return vfexpert::compact_exchange::extra(type)||vfexpert::local::eligible(type);};
                if(!direct&&tg==tu){
                    if(tg==29&&(td==vfexpert::direct_iq2||td==2016))++plan.expert_ternary;
                    else if(prompt_group==2 && aligned && ok(tu)&&ok(td))++plan.expert_compact;
                }
                vfexpert::compact_exchange::launch(queue,N,mixed,ids,l.g->dev,tg,l.u->dev,tu,l.d->dev,td,scratch,aux,prompt_group);
            }else
#endif
                vfexpert::exchange::launch(queue,N,mixed,ids,l.g->dev,tg,l.u->dev,tu,l.d->dev,td,scratch,aux,5);
        }else
#endif
        vfexpert::tplaunch(queue,N,mixed,ids,l.g->dev,l.g->type,l.u->dev,l.u->type,l.d->dev,l.d->type,scratch,aux);
#else
        vfexpert::launch(queue,N,mixed,ids,l.g->dev,l.g->type,l.u->dev,l.u->type,l.d->dev,l.d->type,scratch,aux);
#endif
        }
#ifdef VF_PREFILL_TRACE
        if(prompt_records&&i<40){
            VF_SCOPE("prefill_snapshot",i,rank);
            vfexpert::prefill::snapshot(queue,N,mixed,ids,gb,l.g->type,l.u->type,l.d->type,scratch,aux,
                                        prompt_records+i*vfexpert::prefill::words(N));
        }
#endif
#ifdef VF_TOKEN_TRACE
        if(i<40&&N==maxout){
            VF_SCOPE("snapshot",i,rank);
            vfexpert::token::snapshot(queue,N,ids,l.g->type,l.u->type,l.d->type,aux,
                                      token_records+i*vfexpert::token::words(N));
        }
#endif
#ifdef VF_HARVEST
        if(queue_sample&&N==maxout&&i<40)
            vfexpert::prefill::snapshot(queue,N,mixed,ids,gb,l.g->type,l.u->type,l.d->type,scratch,aux,
                                        queue_sample+i*vfexpert::prefill::words(N));
#endif
        {VF_SCOPE("weighted_sum",i,rank);
        if(peer_block){
            weight8_push<<<N*8,256,0,queue>>>(scratch,gb,block,peer_block);
            pushed_block=true;
        }else{
            weight8<<<N*8,256,0,queue>>>(scratch,gb,block);
        }
        cmp("ffn_moe_out",i,block,N*2048);}
#ifdef VF_PROMPT_LAB
        sent_ff=!pushed_block && vfplan::active(vfplan::early_ff) && ff_peer && N>=128 && i<40;
        if(sent_ff){
            ++plan.ff_calls;
            ff_send.start(queue,N,block,ff_peer);
        }
#endif
        VF_SCOPE("shared_expert",i,rank);
        if((tensor::mode&&N>=tensor::minimum)||!shared::apply(queue,N,mixed,*l.sg,*l.su,p,shared_gate,shared_tile)){
            mat(queue,N,mixed,*l.sg,p);mat(queue,N,mixed,*l.su,z);
            swiglu<<<N*2,256,0,queue>>>(p,z);
        }
        mat(queue,N,p,*l.sd,y);mat(queue,N,mixed,*l.route_s,ba);
#ifdef VF_TP
#ifdef VF_PROMPT_LAB
        if(sent_ff)ff_send.finish(queue);
#endif
        return; // both ranks apply the shared expert once after the join
#else
        add_shared<<<N*8,256,0,queue>>>(block,y,ba);
        cmp("ffn_shexp_gated",i,y,N*2048,false);
        cmp("ffn_out",i,block,N*2048);
        vfhc::combine(queue,N,r,block,coeff);cmp("l_last",i,r,N*8192);
        steer_join(N,i);
#endif
    }
    void head(int N,const float* src,bool mtp=false){
        require(output&&N>=1&&N<=maxout,"head size");
        vfhc::mix(queue,N,mtp?mtp_head:final_head,src,mixed,nullptr,scratch);
        cmp("result_norm",-1,mixed,N*2048);
        if(screen)filter.select(queue,N,mixed,winners);
        else{
        mat(queue,N,mixed,*output,logits);cmp("result_output",-1,logits,N*248320,false);
        argmax<true><<<dim3(128,N),256,0,queue>>>(logits,partial_id,partial,winners);
        argmax<false><<<dim3(1,N),256,0,queue>>>(logits,partial_id,partial,winners);
        }
        check(cudaMemcpyAsync(hwinners,winners,N*sizeof(int),cudaMemcpyDeviceToHost,queue),"winners");
    }
    // Launch target rows in sequence-major order. For ordinary prompt chunks
    // without a draft only the final position requires layer 39's experts.
#ifndef VF_TP
    // Steering (VF_STEER) on one card: null when no direction is loaded, and then no steering kernel is ever launched.
    // steer_T and steer_slot say whose rows the next join holds (set by target and draft_next).
    float* steer_dir=nullptr;float* steer_pull=nullptr;
    int steer_T=1,steer_slot=0,steer_lo=0,steer_hi=40;
    FILE* steer_dump=nullptr;bool steer_dump_now=false;
    ~Engine(){
        if(steer_dump){fclose(steer_dump);steer_dump=nullptr;}
        if(steer_dir){cudaFree(steer_dir);steer_dir=nullptr;}
        if(steer_pull){cudaFree(steer_pull);steer_pull=nullptr;}
    }
    bool steer_loaded()const{return steer_dir!=nullptr;}
    void steer_setup(const float* v,int lo,int hi){
        select();
        check(cudaMalloc(&steer_dir,2048*sizeof(float)),"steer direction");
        check(cudaMalloc(&steer_pull,16*sizeof(float)),"steer shares");
        check(cudaMemcpy(steer_dir,v,2048*sizeof(float),cudaMemcpyHostToDevice),"steer direction");
        check(cudaMemset(steer_pull,0,16*sizeof(float)),"steer shares");
        steer_lo=lo;steer_hi=hi;
    }
    // Called when a request takes a slot, between steps: nothing is running that reads the old share.
    void steer_set(int slot,float pull){
        if(!steer_dir)return;
        require(slot>=0&&slot<16,"steer slot");
        sync();
        check(cudaMemcpy(steer_pull+slot,&pull,sizeof(float),cudaMemcpyHostToDevice),"steer share");
    }
    void steer_join(int N,int layer_index){
        if(steer_dir&&layer_index>=steer_lo&&layer_index<=steer_hi)
            steer_streams<<<N*4,256,0,queue>>>(r,steer_dir,steer_pull,steer_T,steer_slot);
    }
    void steer_dump_row(int layer,int row){
        std::vector<float> v(8192);
        check(cudaMemcpyAsync(v.data(),r+size_t(row)*8192,8192*sizeof(float),cudaMemcpyDeviceToHost,queue),"steer dump");
        queue.sync();
        require(fwrite(&layer,4,1,steer_dump)==1&&fwrite(v.data(),4,8192,steer_dump)==8192,"steer dump write");
        if(layer==39)fflush(steer_dump);
    }
#endif
    void target(int B,int T,int slot,bool verify,bool need_logits){
        require(B>0&&T>0&&slot>=0&&slot+B<=slots&&T<=C&&B*T<=limit,"target shape");
        int N=B*T;
        begin(B,T);
#ifndef VF_TP
        steer_slot=slot;
#endif
        for(int i=ls;i<le;i++){
#ifndef VF_TP
            steer_T=T;
#endif
            if(i==1)vfhc::ple(queue,B,T,ple,pos,emb,r,ple_history+vfhc::history_floats(slot),scratch);
            share(i,N,true);
            if(layer[i].linear)linear(i,B,T,slot,verify);
            else attention(i,B,T,slot,pos);
            vfhc::combine(queue,N,r,block,coeff);
#ifndef VF_TP
            steer_join(N,i);
#endif
            if(i==39&&!draft){
                if(!need_logits)return;
                if(T>1){
                    last<<<B*32,256,0,queue>>>(T,8192,r,scratch);
                    cmp("hc_combine",i,scratch,B*8192);
                    check(cudaMemcpyAsync(r,scratch,B*8192*sizeof(float),cudaMemcpyDeviceToDevice,queue),"prompt tail");
#ifndef VF_TP
                    steer_T=1;   // one row for each conversation from here on
#endif
                    feed(i,B);
#ifndef VF_TP
                    if(steer_dump&&steer_dump_now&&B==1)steer_dump_row(i,0);
#endif
                    head(B,r);return;
                }
            }
            cmp("hc_combine",i,r,N*8192);
            feed(i,N);
#ifndef VF_TP
            if(steer_dump&&steer_dump_now&&B==1)steer_dump_row(i,T-1);
#endif
        }
        if(layers==40&&need_logits){
            if(verify||T==1)head(N,r);
            else{last<<<B*32,256,0,queue>>>(T,8192,r,z);head(B,z);}
        }
    }
    void sync(){
        check(cudaGetLastError(),"launch");
        queue.sync();
    }
    void inputs(int B,int T,const int* tokens,vfhc::History* history){
        require(B*T<=limit,"input size");
        for(int n=0;n<B*T;n++)model.embedding(tokens[n],hword+2048*n);
        const int* ple_tok=tokens;
        if(model.has_pictures()){
            ple_tokens.resize(B*T);
            for(int n=0;n<B*T;n++)ple_tokens[n]=tokens[n]>=Model::PIC_BASE?248056:tokens[n];
            ple_tok=ple_tokens.data();
        }
        if(table.sharded)
            vfhc::gather_sharded_bf16(B,T,ple_tok,history,table.shard_ptrs.data(),table.shard_ptrs.size(),table.rows_per_shard,hemb);
        else
            vfhc::gather(B,T,ple_tok,history,table.data,table.type,hemb);
    }
};
} // namespace vf
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
