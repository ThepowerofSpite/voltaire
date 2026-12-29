#pragma once
#include "engine.cuh"
namespace vf {
// Construct the MTP input (word at t, target representation at t-1).
// The previous chunk's last representation is per slot, including ragged prompts.
static __global__ void shift_rows(const float* h,const float* carry,float* in,int T){
    int i=blockIdx.x*256+threadIdx.x,n=i/8192,b=n/T;
    in[i]=n==b*T?carry[b*8192+(i&8191)]:h[i-8192];
}
static __global__ void expand_carry(const float* carry,float* dst,int W){
    int i=blockIdx.x*256+threadIdx.x;
    dst[i]=carry[(i/(8192*W))*8192+(i&8191)];
}
static __global__ void expand_carry_slot(const float* carry_slot,float* dst_slot){
    int i=blockIdx.x*256+threadIdx.x;
    dst_slot[i]=carry_slot[i&8191];
}
static __global__ void pick_verified(const float* in,const int* idx,float* out,int W){
    int i=blockIdx.x*256+threadIdx.x,b=i/8192;
    out[i]=in[i+(b*(W-1)+idx[b])*8192];
}
inline void feed_draft(Engine& e,int B,int T,int slot){
    auto s=e.queue.stream;
    int N=B*T;
    float* c=e.carry+8192*slot;
    shift_rows<<<N*32,256,0,s>>>(e.r,c,e.draft_in,T);
    last<<<B*32,256,0,s>>>(T,8192,e.r,c);
    if(e.is_lamq())lamq::eh_run(s,N,e.lamq_store->eh,e.word,e.draft_in,e.r,e.scratch,e.lamq_store->dsc);
    else vfhc::eh(s,N,e.eh,e.word,e.draft_in,e.r,e.scratch);
    e.share(40,N,true);
    e.attention(40,B,T,slot,e.pos);
    // Only layer 40 attention keys, values and indexer are needed for the
    // prefix. Its FFN and logits have no descendants here.
}
inline void draft_next(Engine& e,int B,int W=2){
    auto s=e.queue.stream;
    e.upload(e.pos,e.hpos,B);
    e.upload(e.pending,e.hpending,B);
    e.upload(e.rope_delta,e.hrope_delta,B);
    e.upload(e.word,e.hword,B*W*2048);
    // Rebuild all accepted drafts from target states before predicting more.
    // Rows after pending[b] are overwritten on the next attention step.
    // All input norm reads finish before the projection can overwrite r.
    if(e.is_lamq())lamq::eh_run(s,B*W,e.lamq_store->eh,e.word,e.r,e.r,e.scratch,e.lamq_store->dsc);
    else vfhc::eh(s,B*W,e.eh,e.word,e.r,e.r,e.scratch);
    e.share(40,B*W,true);
    e.attention(40,B,W,0,e.pos);
    vfhc::combine(s,B*W,e.r,e.block,e.coeff);
#ifndef VF_TP
    e.steer_slot=0;e.steer_T=W;e.steer_join(B*W,40);
#endif
    if(W>1){
        pick_verified<<<B*32,256,0,s>>>(e.r,e.pending,e.scratch,W);
        check(cudaMemcpyAsync(e.r,e.scratch,size_t(B)*8192*4,cudaMemcpyDeviceToDevice,s),"select MTP row");
    }
#ifndef VF_TP
    e.steer_T=1;
#endif
    e.feed(40,B);
    e.head(B,e.r,true);
}
struct Replay {
    cudaGraph_t graph=nullptr;
    cudaGraphExec_t exec=nullptr;
    Replay()=default;
    Replay(const Replay&)=delete;
    template<typename F> void build(Engine& e,F run){
        check(cudaStreamBeginCapture(e.queue,cudaStreamCaptureModeGlobal),"capture");
        run();
        check(cudaStreamEndCapture(e.queue,&graph),"end capture");
        size_t n=0;check(cudaGraphGetNodes(graph,nullptr,&n),"graph nodes");
        check(cudaGraphInstantiate(&exec,graph,nullptr,nullptr,0),"instantiate");
        check(cudaGraphUpload(exec,e.queue),"upload graph");e.queue.sync();
        fprintf(stderr,"native graph nodes=%zu\n",n);
    }
    void launch(Engine& e){check(cudaGraphLaunch(exec,e.queue),"run graph");}
    ~Replay(){if(exec)cudaGraphExecDestroy(exec);if(graph)cudaGraphDestroy(graph);}
};
}
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
