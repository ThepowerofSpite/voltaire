#pragma once
#include "draft.cuh"
#ifdef VF_SPLIT_QSA
#include "qsa/twin_split.cuh"
#endif
namespace vf {
struct Win { float score;int id; };
static __global__ void choose_half(const float* logits,int* ids,float* vals,Win* winner,int rank){
    constexpr int half_vocab=248320/2;
    int t=threadIdx.x,b=blockIdx.y;
    __shared__ Win part[8];
    int col=half_vocab;
    float best=-CUDART_INF_F;
    for(int j=blockIdx.x*256+t;j<half_vocab;j+=128*256){
        float x=logits[b*half_vocab+j];
        if(x>best){best=x;col=j;}
    }
    max_pair(best,col);
    if(!(t&31))part[t>>5]={best,col};
    __syncthreads();
    if(t<32){
        float a=t<8?part[t].score:-CUDART_INF_F;
        int j=t<8?part[t].id:half_vocab;
        max_pair(a,j);
        if(!t){ids[b*128+blockIdx.x]=(j<half_vocab)?(j+rank*half_vocab):248320;vals[b*128+blockIdx.x]=a;}
    }
}
static __global__ void pick128(const int* ids,const float* scores,Win* out){
    int l=threadIdx.x,b=blockIdx.x,k=248320;
    float a=-CUDART_INF_F;
    #pragma unroll
    for(int j=l;j<128;j+=32){
        float f=scores[b*128+j];int i=ids[b*128+j];
        if(f>a||(f==a&&i<k)){a=f;k=i;}
    }
    max_pair(a,k);if(!l)out[b]={a,k};
}
static __global__ void global_winner(int N,const Win* a,const Win* b,int* ids){
    int t=threadIdx.x;
    if(t<N){
        Win x=a[t],y=b[t];
        if(x.id>=248320&&y.id>=248320)ids[t]=248320;
        else if(y.id>=248320)ids[t]=x.id;
        else if(x.id>=248320)ids[t]=y.id;
        else ids[t]=(x.score>y.score||(x.score==y.score&&x.id<y.id))?x.id:y.id;
    }
}
// Each rank reads one 2048-element peer contribution after both producers
// finish. Separate attention and expert buffers protect reads across joins.
// A producer cannot reuse one until the intervening join has consumed it.
template<bool FF>
static __global__ void apply_parts(const float* __restrict__ p0,const float* __restrict__ p1,
                        const float* __restrict__ shared,const float* __restrict__ gate,
                        const float* __restrict__ coeff,float* __restrict__ r){
    int j=blockIdx.x*256+threadIdx.x,b=j/2048,k=j&2047;
    float v=p0[j]+p1[j];
    if constexpr(FF)v=fmaf(shared[j],sigmoid(gate[b]),v);
    #pragma unroll
    for(int i=0;i<4;i++){
        int m=(b*4+i)*2048+k;
        r[m]=fmaf(coeff[b*4+i],v,r[m]);
    }
}
// Steering: d, a direction of length 1 in the 2048 space; pull[s], the share of it taken out of slot s. After a join every one of
// a row's four streams loses pull * (stream . d) * d. A row whose slot has share 0 is not written, so it keeps its bits beside a
// steered one. One CTA for each stream of each row; the sum is taken in a fixed order, so both cards and every run agree.
// Rows are sequence-major: row b belongs to slot + b / T.
static __global__ void steer_streams(float* __restrict__ r,const float* __restrict__ d,const float* __restrict__ pull,int T,int slot){
    const int g=blockIdx.x,t=threadIdx.x;
    const float s=pull[slot+(g>>2)/T];
    if(s==0.f)return;
    float* x=r+size_t(g)*2048;
    __shared__ float part[256];
    float a=0.f;
    #pragma unroll
    for(int k=0;k<8;k++)a=fmaf(x[t+k*256],d[t+k*256],a);
    part[t]=a;__syncthreads();
    for(int w=128;w;w>>=1){if(t<w)part[t]+=part[t+w];__syncthreads();}
    const float c=-s*part[0];
    #pragma unroll
    for(int k=0;k<8;k++)x[t+k*256]=fmaf(c,d[t+k*256],x[t+k*256]);
}
struct Event {
    cudaEvent_t h{};
    void create(){check(cudaEventCreateWithFlags(&h,cudaEventDisableTiming),"create event");}
    void mark(Engine& e){check(cudaEventRecord(h,e.queue),"signal");}
    void wait(Engine& e){check(cudaStreamWaitEvent(e.queue,h,0),"cross wait");}
    void release(){if(h)cudaEventDestroy(h);h=nullptr;}
};
struct Twin:Engine{
#include "qsa/twin.inc"
    std::unique_ptr<Model> second;
    std::unique_ptr<Engine> partner;
    Engine* dev[2]{};
    Event ready[2],ready2[2],start,finish;
    Win* pair[2]{};
    float* piece[2][2]{};
    float* inbox[2][2]{};
    // Steering (VF_STEER): the direction and each slot's share on both cards; null when no direction is loaded, and then no
    // steering kernel is ever launched. steer_T and steer_slot say whose rows the next join holds (set by target and draft_next).
    float* steer_dir[2]{};float* steer_pull[2]{};
    int steer_T=1,steer_slot=0,steer_lo=0,steer_hi=40;
    FILE* steer_dump=nullptr;bool steer_dump_now=false;   // VF_STEER_DUMP: the last prompt row's streams after every layer
    bool steer_loaded()const{return steer_dir[0]!=nullptr;}
    void steer_setup(const float* v,int lo,int hi){
        for(int j=0;j<2;j++){
            dev[j]->select();
            check(cudaMalloc(&steer_dir[j],2048*sizeof(float)),"steer direction");
            check(cudaMalloc(&steer_pull[j],16*sizeof(float)),"steer shares");
            check(cudaMemcpy(steer_dir[j],v,2048*sizeof(float),cudaMemcpyHostToDevice),"steer direction");
            check(cudaMemset(steer_pull[j],0,16*sizeof(float)),"steer shares");
        }
        select();steer_lo=lo;steer_hi=hi;
    }
    // Called when a request takes a slot, between steps: nothing is running that reads the old share.
    void steer_set(int slot,float pull){
        if(!steer_dir[0])return;
        require(slot>=0&&slot<16,"steer slot");
        sync();
        for(int j=0;j<2;j++){
            dev[j]->select();
            check(cudaMemcpy(steer_pull[j]+slot,&pull,sizeof(float),cudaMemcpyHostToDevice),"steer share");
        }
        select();
    }
    void steer_dump_row(int layer,int row){
        std::vector<float> v(8192);
        dev[0]->select();
        check(cudaMemcpyAsync(v.data(),dev[0]->r+size_t(row)*8192,8192*sizeof(float),cudaMemcpyDeviceToHost,dev[0]->queue),"steer dump");
        dev[0]->queue.sync();
        require(fwrite(&layer,4,1,steer_dump)==1&&fwrite(v.data(),4,8192,steer_dump)==8192,"steer dump write");
        if(layer==39)fflush(steer_dump);
        select();
    }
    static void enable(int i){
        check(cudaSetDevice(i),"choose peer");
        int p=0;check(cudaDeviceCanAccessPeer(&p,i,1-i),"query peer");
        require(p!=0,"two GPUs with peer access required");
        cudaError_t st=cudaDeviceEnablePeerAccess(1-i,0);
        if(st==cudaErrorPeerAccessAlreadyEnabled)cudaGetLastError();
        else check(st,"enable peer");
    }
    static Model& init(Model& m){
        int ng=0;check(cudaGetDeviceCount(&ng),"device count");require(ng==2,"set two visible devices for TP2");
        enable(1);enable(0);return m;
    }
    Twin(Model& model,Table& table,int B,int C,int n,bool draft,int layers,const char* filename,int width=2)
        :Engine(init(model),table,B,C,n,draft,layers,0,width){
        require(!trace&&layers==40,"TP2 target settings");
        second=std::make_unique<Model>(filename);
        if(auto* path=getenv("VF_TRUNK_OVERLAY"))second->overlay(path);
        check(cudaSetDevice(1),"switch");
        partner=std::make_unique<Engine>(*second,table,B,C,n,draft,layers,1,width);
        dev[0]=this;dev[1]=partner.get();
        // Host buffers are page-locked, immutable while either stream is active.
        partner->hword=hword;partner->hemb=hemb;partner->hpos=hpos;partner->hpending=hpending;
        partner->hrope_delta=hrope_delta;
        for(int i=0;i<2;i++){
            Engine& e=*dev[i];e.select();ready[i].create();ready2[i].create();
            (i?finish:start).create();
            piece[i][0]=e.block;piece[i][1]=e.mem.data<float>(size_t(n)*2048);
            inbox[i][0]=e.mem.data<float>(size_t(n)*2048);
            inbox[i][1]=e.mem.data<float>(size_t(n)*2048);
            pair[i]=e.mem.data<Win>(maxout);
#ifdef VF_PROMPT_LAB
            e.mirror.init(e,dev[1-i]->mirror);
            if(e.enabled&vfplan::early_ff){
                e.ff_send.init(i);
                // FF residuals only need N*2048 of the allocated N*4096 y
                // values. Both attention producers are done before either
                // FF producer can reach the send, protecting the second half.
                e.ff_peer=dev[1-i]->y+size_t(dev[1-i]->limit)*2048;
            }
#endif
        }
        select();
#ifdef VF_SPLIT_QSA
        if(!is_lamq())init_split();
#endif
#ifdef VF_WARM_CACHE
        vfwarm::init_pair(*this);
#endif
    }
    ~Twin(){
        if(steer_dump){fclose(steer_dump);steer_dump=nullptr;}
        for(int j=1;j>=0;j--){
            cudaSetDevice(j);
            if(steer_dir[j]){cudaFree(steer_dir[j]);steer_dir[j]=nullptr;}
            if(steer_pull[j]){cudaFree(steer_pull[j]);steer_pull[j]=nullptr;}
        }
#ifdef VF_PROMPT_LAB
        for(int j=1;j>=0;j--){cudaSetDevice(j);dev[j]->ff_send.release();dev[j]->mirror.release();}
#endif
        if(partner){
            cudaSetDevice(1);ready[1].release();ready2[1].release();finish.release();partner.reset();
        }
        cudaSetDevice(0);start.release();ready[0].release();ready2[0].release();
    }
    void fork(){
        select();start.mark(*this);
        partner->select();start.wait(*partner);
    }
    void join(){
        partner->select();finish.mark(*partner);
        select();finish.wait(*this);
    }
    void reset(){
        partner->select();partner->reset();
        select();Engine::reset();
    }
    void sync(){
        partner->select();partner->sync();
        select();Engine::sync();
    }
    long free_mib(){
        size_t a,b,t;partner->select();check(cudaMemGetInfo(&b,&t),"peer memory");
        select();check(cudaMemGetInfo(&a,&t),"local memory");
        return long(std::min(a,b)>>20);
    }
    template<bool ff,class F> void stage(int N,F run,int layer_index=40){
        for(int j=0;j<2;j++){
            auto& e=*dev[j];e.select();
#ifdef VF_PROMPT_LAB
            if constexpr(!ff)e.mirror.active=false;
#endif
            e.block=piece[j][ff];
            e.peer_block=e.nvlink_push?inbox[1-j][ff]:nullptr;
            e.pushed_block=false;
            run(e);
            e.peer_block=nullptr;
#ifdef VF_HARVEST
            if(N==512&&e.hpos[0]==384&&(layer_index==18||layer_index==19)&&option("VF_SAMPLE_PEER",0)){
                // Public generated input only. These scratch values remain on
                // the benchmark host. Never enable in a throughput comparison.
                vector<float> vals(size_t(N)*2048);
                check(cudaMemcpyAsync(vals.data(),e.block,vals.size()*4,cudaMemcpyDeviceToHost,e.queue),"sample partial");
                e.sync();
                string f=string(ff?"ff":"att")+std::to_string(j)+(layer_index==18?"b":"")+".f32";
                FILE* fp=fopen(f.c_str(),"wbx");
                require(fp&&fwrite(vals.data(),4,vals.size(),fp)==vals.size()&&!fclose(fp),"peer samples");
            }
#endif
            ready[j].mark(e);
        }
        // Wait after all producers are enqueued. There are no spinning CTAs.
        // Both GGUF and LAMQ column-shard out_proj ([2048, 2048]/rank), so BOTH
        // use the exact same single-barrier apply_parts<ff> reduction!
        for(int j=0;j<2;j++){
            auto& e=*dev[j];e.select();
            VF_SCOPE(ff?"join_ffn":"join_attention",layer_index,j);
            ready[1-j].wait(e);
            auto *p0=piece[0][ff], *p1=piece[1][ff];
#ifdef VF_PROMPT_LAB
            if constexpr(!ff){
                require(e.mirror.active==dev[1-j]->mirror.active,"asymmetric projected inputs");
                e.mirror.finish(e.queue,N,p0,p1);
            }
            if constexpr(ff){
                require(e.sent_ff==dev[1-j]->sent_ff,"asymmetric FF delivery");
                if(e.sent_ff){
                    float *ff_in=e.y+size_t(e.limit)*2048;
                    if(j)p0=ff_in;else p1=ff_in;
                }
            }
#endif
            if(dev[1-j]->pushed_block){
                if(j)p0=inbox[1][ff];else p1=inbox[0][ff];
            }
            apply_parts<ff><<<N*8,256,0,e.queue>>>(p0,p1,e.y,e.ba,e.coeff,e.r);
            if(steer_dir[j]&&layer_index>=steer_lo&&layer_index<=steer_hi)
                steer_streams<<<N*4,256,0,e.queue>>>(e.r,steer_dir[j],steer_pull[j],steer_T,steer_slot);
        }
    }
    void split_head(int B,int T,bool all,bool mtp=false){
        VF_SCOPE(mtp?"draft_head":"target_head");
        int N=all?B*T:B;
        require(N<=maxout,"split head size");
        for(int j=0;j<2;j++){
            auto& e=*dev[j];e.select();
            const float* src=e.r;
            if(!all&&T>1){last<<<B*32,256,0,e.queue>>>(T,8192,e.r,e.z);src=e.z;}
            if(e.is_lamq()){
                lamq::hc_mix(e.queue,N,mtp?e.lamq_store->mtp_head:e.lamq_store->final_head,
                             src,e.mixed,nullptr,e.scratch,e.lamq_store->dsc);
                e.lamq_store->head.predict(e.queue,N,e.mixed);
                ready[j].mark(e);
                continue;
            }
            vfhc::mix(e.queue,N,mtp?e.mtp_head:e.final_head,src,e.mixed,nullptr,e.scratch
#ifdef VF_PROMPT_LAB
                ,e.use_sink(N)
#endif
                );
            if(screen){
                e.filter.predict(e.queue,N,e.mixed);
                ready[j].mark(e);
                continue;
            }
            e.mat(e.queue,N,e.mixed,*e.output,e.logits);
#if defined(VF_STATE_PROOF) && defined(VF_TP)
            // Level 3 checks all head calls without comparing omitted prefix routes.
            if(vfproof::level()>=2)vfproof::logits[j].add(e.logits,size_t(N)*124160*sizeof(float),e.queue);
#endif
            choose_half<<<dim3(128,N),256,0,e.queue>>>(e.logits,e.partial_id,e.partial,pair[j],j);
            pick128<<<N,32,0,e.queue>>>(e.partial_id,e.partial,pair[j]);
        }
        if(is_lamq()){
            static float draft_eta=-1.f;
            if(draft_eta<0.f){const char* de=getenv("VF_DRAFT_ETA");draft_eta=(de&&*de)?strtof(de,nullptr):0.25f;}
            for(int j=0;j<2;j++){
                auto& e=*dev[j];e.select();
                ready[1-j].wait(e);
                e.lamq_store->head.verify(e.queue,N,dev[1-j]->lamq_store->head.lower,mtp?draft_eta:1.0f);
            }
            join();
            lamq::k_head_global_top2<<<1,64,0,queue>>>(N,dev[0]->lamq_store->head.best,
                dev[1]->lamq_store->head.best,winners,mtp?margins:nullptr);
            check(cudaMemcpyAsync(hwinners,winners,sizeof(int)*N,cudaMemcpyDeviceToHost,queue),"LAMQ TP winner");
            if(mtp)check(cudaMemcpyAsync(hmargin,margins,sizeof(float)*N,cudaMemcpyDeviceToHost,queue),"LAMQ TP margin");
            return;
        }
        if(screen){
            for(int j=0;j<2;j++){
                auto& e=*dev[j];e.select();
                ready[1-j].wait(e);
                e.filter.verify_peer(e.queue,N,dev[1-j]->filter.v.lower);
            }
        }
        join();
        if(screen)filter.merge(queue,N,partner->filter.output,winners,nullptr,partner->filter.second_out,mtp?margins:nullptr);
        else global_winner<<<1,64,0,queue>>>(N,pair[0],pair[1],winners);
        check(cudaMemcpyAsync(hwinners,winners,sizeof(int)*N,cudaMemcpyDeviceToHost,queue),"TP winner");
        if(screen&&mtp)check(cudaMemcpyAsync(hmargin,margins,sizeof(float)*N,cudaMemcpyDeviceToHost,queue),"TP margin");
    }
    void target(int B,int T,int slot,bool verify,bool need_logits){
        require(B>0&&T>0&&slot>=0&&slot+B<=slots&&T<=C&&B*T<=limit,"TP target shape");
        int N=B*T;
        fork();
        for(int j=0;j<2;j++){auto& e=*dev[j];e.select();e.begin(B,T);}
        steer_slot=slot;
        for(int i=0;i<40;i++){
            steer_T=T;
#ifdef VF_SPLIT_QSA
            if(is_lamq()||!maybe_split(i,B,T,slot))
#endif
            stage<false>(N,[&](Engine& e){
                if(i==1){
                    VF_SCOPE("ple",i,e.rank);
                    if(e.is_lamq())
                        lamq::ple_run(e.queue,B,T,e.lamq_store->ple,e.pos,e.emb,e.r,
                                      e.ple_history+vfhc::history_floats(slot),e.scratch,e.lamq_store->dsc);
                    else
                        vfhc::ple(e.queue,B,T,e.ple,e.pos,e.emb,e.r,e.ple_history+vfhc::history_floats(slot),e.scratch
#ifdef VF_PROMPT_LAB
                        ,e.use_sink(N)
#endif
                        );
                }
                e.share(i,N,true);
                if(e.layer[i].linear)e.linear(i,B,T,slot,verify);
                else e.attention(i,B,T,slot,e.pos);
            },i);
            if(i==39&&!draft&&!need_logits){join();return;}
            bool crop=(i==39&&!draft&&T>1);
            if(crop)steer_T=1;   // one row for each conversation from here on
            stage<true>(crop?B:N,[&](Engine& e){
                if(crop){
                    last<<<B*32,256,0,e.queue>>>(T,8192,e.r,e.scratch);
                    check(cudaMemcpyAsync(e.r,e.scratch,size_t(B)*8192*4,cudaMemcpyDeviceToDevice,e.queue),"TP tail");
                }
                e.feed(i,crop?B:N,verify&&!crop?B:0,T);
            },i);
            if(steer_dump&&steer_dump_now&&B==1)steer_dump_row(i,crop?0:T-1);
        }
        if(need_logits)split_head(B,draft?T:1,verify);
        else join();
    }
};
inline void seed_carry(Twin& t,int B,int W){
    t.fork();
    for(auto* e:t.dev){e->select();expand_carry<<<B*W*32,256,0,e->queue>>>(e->carry,e->r,W);}
    t.join();
}
inline void save_live_r(Twin& t,int B,int W){
    t.fork();
    size_t bytes=size_t(B)*W*8192*sizeof(float);
    for(auto* e:t.dev){
        e->select();
        check(cudaMemcpyAsync(e->target_r,e->r,bytes,cudaMemcpyDeviceToDevice,e->queue),"save live r");
    }
    t.join();
}
inline void restore_live_r(Twin& t,int B,int W){
    t.fork();
    size_t bytes=size_t(B)*W*8192*sizeof(float);
    for(auto* e:t.dev){
        e->select();
        check(cudaMemcpyAsync(e->r,e->target_r,bytes,cudaMemcpyDeviceToDevice,e->queue),"restore live r");
    }
    t.join();
}
inline void seed_carry_slot(Twin& t,int slot,int W){
    t.fork();
    for(auto* e:t.dev){
        e->select();
        expand_carry_slot<<<W*32,256,0,e->queue>>>(e->carry+size_t(slot)*8192,e->r+size_t(slot)*W*8192);
    }
    t.join();
}
inline void feed_draft(Twin& t,int B,int T,int slot){
    t.fork();
    for(auto* e:t.dev){e->select();vf::feed_draft(*e,B,T,slot);}
    t.join();
}
inline void draft_next(Twin& t,int B,int W=2){
    t.fork();
    t.steer_slot=0;t.steer_T=W;
    t.stage<false>(W*B,[&](Engine& e){
        e.upload(e.pos,e.hpos,B);
        e.upload(e.pending,e.hpending,B);
        e.upload(e.rope_delta,e.hrope_delta,B);
        e.upload(e.word,e.hword,B*W*2048);
        if(e.is_lamq())lamq::eh_run(e.queue,B*W,e.lamq_store->eh,e.word,e.r,e.r,e.scratch,e.lamq_store->dsc);
        else vfhc::eh(e.queue,B*W,e.eh,e.word,e.r,e.r,e.scratch);
        e.share(40,B*W,true);
        e.attention(40,B,W,0,e.pos);
    },40);
    t.steer_T=1;
    t.stage<true>(B,[&](Engine& e){
        if(W>1){
            pick_verified<<<B*32,256,0,e.queue>>>(e.r,e.pending,e.scratch,W);
            check(cudaMemcpyAsync(e.r,e.scratch,size_t(B)*8192*4,cudaMemcpyDeviceToDevice,e.queue),"TP MTP select");
        }
        e.feed(40,B);
    });
    t.split_head(B,1,false,true);
}
} // namespace vf
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
