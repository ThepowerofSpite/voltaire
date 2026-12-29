#include "../../core/kv_vmm.hpp"
namespace m5 { extern vfkv::Pool* kv_cards; }
// The draft head of the engine: the model's own MTP layer (kernels/tail/mtp_head.cuh, m5-mtp) with its own key and value store, on GPU 1.
// Column c of the store belongs to the token at position c+1, paired with the main model's normed hidden row of position c.
#include "project.cuh"
// every system header that mtp_head.cuh and the files behind it include, so that the name below changes only our own kernels
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
// The head's experts have rate 200, like moe200.o. This kernel template reads a constant table (c_clamp) that belongs to one object file, and the linker keeps one kernel per name:
// without a name of its own the engine's rate-200 layers ran with the head's table, which is empty on GPU 0 (engine-h7, found 2026-12-19; merged.sh reports it).
#define multiply multiply_draft
#include "../../kernels/tail/mtp_head.cuh"
#undef multiply
namespace m5 {
using namespace cfg;
static constexpr int WAIT=256;                                             // accepted rows a conversation can have that the head has not read yet
struct DraftHead::Impl {
    mtp::MtpHead h; vf::Gpu& g; int chunk;
    struct Conv { size_t prompt; int length,first; std::vector<int> ids; };   // where its prompt lies in d_prompt, its tokens, the column of the first waiting row, the waiting tokens
    std::vector<Conv> convs;
    u16 *rows,*wait; int *d_prompt=nullptr,*d_chunks,*d_in,*d_out,*in,*out;   // d_in, in: column, count, WAIT tokens
    explicit Impl(vf::Gpu& gpu):g(gpu) {}
    ~Impl() { g.use(); g.sync(); cudaFreeHost(in); }
    u16* waiting(int conv,int row) { return wait+(size_t(conv)*WAIT+row)*DIM; }
    void step(int conv,int W,cudaStream_t st,const std::function<bool(int)>* more=nullptr) {                            // all waiting rows go into the store; W>0: the last of them proposes W tokens into d_out
        Conv& c=convs[conv]; const int n=c.ids.size(); if(n<1||n>WAIT) vf::fail("draft head: no waiting row"); in[0]=c.first; in[1]=n; std::copy(c.ids.begin(),c.ids.end(),in+2);
        VCK(cudaMemcpyAsync(d_in,in,(2+n)*4,cudaMemcpyHostToDevice,st));
        if(!h.step(conv,1,n,W,d_in+2,waiting(conv,0),d_in,W ? d_in+1 : nullptr,W ? d_out : nullptr,st,nullptr,more)) vf::fail("draft head refused its arguments");
        c.first+=n; c.ids.clear(); }
};
DraftHead::DraftHead(vf::Gpu& g,const std::string& weights,const std::string& experts,const std::string& embed,const u16* table,const Readout& r,const std::vector<std::vector<int>>& ids,int slots,int capacity,int chunk):p(new Impl(g)) {
    static_assert(DIM==mtp::D&&VOCAB==mtp::VOCAB,"the draft head belongs to another model");
    const size_t before=g.free_bytes(); Impl& x=*p; x.chunk=chunk; if(slots<int(ids.size())||slots>8) vf::fail("draft head: at most 8 conversations"); if(chunk>x.h.max_rows) vf::fail("draft head: chunk too long");
    const DenseWeight w=dense_weight(r.out); const vf_tail::VfRot rot{r.out.signs,r.out.paley,r.out.H,r.out.P,r.out.pow2};
    g.sync(); if(!x.h.init(weights,experts,embed,g.id,slots,capacity,WIDTH,&w,&rot,table)) vf::fail("draft head: init"); g.use();
    store=size_t(slots)*x.h.cap_cols*(2*mtp::HDIM+mtp::ID)*2;
    x.rows=reinterpret_cast<u16*>(g.alloc(size_t(chunk)*DIM*2,"draft head")); x.wait=reinterpret_cast<u16*>(g.alloc(ids.size()*WAIT*DIM*2,"draft head"));
    x.d_in=reinterpret_cast<int*>(g.alloc((2+WAIT)*4,"draft head")); x.d_out=reinterpret_cast<int*>(g.alloc(WIDTH*4,"draft head")); VCK(cudaHostAlloc(reinterpret_cast<void**>(&x.in),(2+WAIT+WIDTH+1)*4,cudaHostAllocDefault)); x.out=x.in+2+WAIT;
    std::vector<int> all,starts; int longest=0; for(auto& v:ids) { x.convs.push_back({all.size(),int(v.size()),0,{}}); all.insert(all.end(),v.begin(),v.end()); longest=std::max(longest,int(v.size())); } for(int at=0;at<longest;at+=chunk) starts.push_back(at);
    auto put=[&](const std::vector<int>& v) { int* d=reinterpret_cast<int*>(g.alloc(v.size()*4,"draft head")); VCK(cudaMemcpy(d,v.data(),v.size()*4,cudaMemcpyHostToDevice)); return d; }; x.d_prompt=put(all); x.d_chunks=put(starts);
    // every kernel of the head once on an idle card, before anything is timed; the prompt overwrites these columns
    VCK(cudaMemset(x.wait,0,ids.size()*WAIT*DIM*2));
    VCK(cudaDeviceSynchronize());                                          // uploads and clears above may still be under way: they run in the default stream, the steps below do not wait for it
    for(const int n:{1,4,8}) { x.convs[0].ids.assign(n,0); x.convs[0].first=0; x.step(0,WIDTH,g.st); g.sync(); } x.convs[0].ids.assign(4,0); x.convs[0].first=0; x.step(0,0,g.st); g.sync();
    bytes=before-std::min(before,g.free_bytes());
}
DraftHead::~DraftHead() {}
void DraftHead::prompt(Readout& r,const u16* streams,int conv,int at,int T,cudaStream_t st) {
    Impl& x=*p; Impl::Conv& c=x.convs[conv]; if(at%x.chunk||T>x.chunk) vf::fail("draft head: chunk"); r.normed(streams,T,x.rows,st);
    const int n=std::min(T,c.length-1-at);                                 // the last row of the prompt waits for the first generated token
    if(n>0&&!x.h.step(conv,1,n,0,x.d_prompt+c.prompt+at+1,x.rows,x.d_chunks+at/x.chunk,nullptr,nullptr,st)) vf::fail("draft head refused the prompt");
    if(n<T) { VCK(cudaMemcpyAsync(x.waiting(conv,0),x.rows+size_t(n)*DIM,DIM*2,cudaMemcpyDeviceToDevice,st)); c.first=c.length-1; c.ids.clear(); } }
void DraftHead::start(int conv,int id) { p->convs[conv].ids.assign(1,id); }
void DraftHead::took(const u16* normed,int conv,const int* ids,int n,cudaStream_t st) {
    Impl& x=*p; Impl::Conv& c=x.convs[conv]; if(n>WAIT) vf::fail("draft head: pass too wide"); if(int(c.ids.size())+n>WAIT) { x.step(conv,0,st); VCK(cudaStreamSynchronize(st)); }   // the host side of d_in is used again
    VCK(cudaMemcpyAsync(x.waiting(conv,c.ids.size()),normed,size_t(n)*DIM*2,cudaMemcpyDeviceToDevice,st)); c.ids.insert(c.ids.end(),ids,ids+n); }
void DraftHead::launch(int conv,int W,cudaStream_t st) { if(W<1||W>WIDTH) vf::fail("draft head: width"); p->step(conv,W,st); }
int DraftHead::launch(int conv,int W,float least,vf::Clock& clock,size_t& asked,cudaStream_t st) {
    if(W<1||W>WIDTH) vf::fail("draft head: width"); int made=W; float run=1; float* odds=reinterpret_cast<float*>(p->out+WIDTH);   // behind the ids, pinned host memory the card writes to
    const std::function<bool(int)> more=[&](int w) { ++asked; clock.time("draft chance",st,[&]{ p->h.chance(odds,st); VCK(cudaStreamSynchronize(st)); }); if(!(*odds>0&&*odds<=1.0001f)) vf::fail("draft head: not a probability"); run*=*odds; if(run>=least) return true; made=w; return false; };
    p->step(conv,W,st,&more); return made; }
void DraftHead::read(int* ids,int W,cudaStream_t st) { VCK(cudaMemcpyAsync(p->out,p->d_out,W*4,cudaMemcpyDeviceToHost,st)); VCK(cudaStreamSynchronize(st)); VCK(cudaGetLastError()); std::copy(p->out,p->out+W,ids); }
}
#include "head_long.inc"
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
