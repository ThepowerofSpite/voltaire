// Appended to draft.cu by patch_head.py, so both heads share one copy of mtp_head.cuh's kernels.
#include "head_long.hpp"
namespace m5 {
struct LongHead::Impl {
    static constexpr int WAIT=64,RING=8;                                   // accepted rows a lane may have that are not in the store yet; pinned buffers for what goes up
    mtp::MtpHead h; vf::Gpu& g; int chunk,most;                            // most: ints in one buffer
    struct Lane { int first=0; std::vector<int> ids; };                    // the column of the first waiting row, the tokens of the waiting rows
    std::vector<Lane> lanes;
    u16 *rows,*wait; int *d_in,*d_out,*out; int* up[RING]; cudaEvent_t sent[RING]; bool used[RING]{}; int turn=0;
    explicit Impl(vf::Gpu& gpu):g(gpu) {}
    ~Impl() { g.use(); g.sync(); for(int i=0;i<RING;++i) { cudaFreeHost(up[i]); cudaEventDestroy(sent[i]); } cudaFreeHost(out); }
    u16* waiting(int lane,int row) { return wait+(size_t(lane)*WAIT+row)*DIM; }
    // column, count and n tokens go to d_in through a buffer nobody else is using: the copy before it in the same buffer is over
    void send(int column,const int* ids,int n,cudaStream_t st) {
        if(2+n>most) vf::fail("draft head: too many tokens"); const int i=turn++%RING; if(used[i]) VCK(cudaEventSynchronize(sent[i])); used[i]=true;
        up[i][0]=column; up[i][1]=n; std::copy(ids,ids+n,up[i]+2);
        VCK(cudaMemcpyAsync(d_in,up[i],size_t(2+n)*4,cudaMemcpyHostToDevice,st)); VCK(cudaEventRecord(sent[i],st)); }
    void step(int lane,int W,cudaStream_t st) {                            // all waiting rows go into the store; W>0: the last of them proposes W tokens into d_out
        Lane& c=lanes[lane]; const int n=c.ids.size(); if(n<1||n>WAIT) vf::fail("draft head: no waiting row"); if(W>0) h.sync_vocab_extra(st); send(c.first,c.ids.data(),n,st);
        if(!h.step(lane,1,n,W,d_in+2,waiting(lane,0),d_in,W ? d_in+1 : nullptr,W ? d_out : nullptr,st)) vf::fail("draft head refused its arguments");
        c.first+=n; c.ids.clear(); }
};
LongHead::LongHead(vf::Gpu& g,const std::string& weights,const std::string& experts,const std::string& embed,const u16* table,const Readout& r,int lanes,int capacity,int chunk):p(new Impl(g)) {
    static_assert(DIM==mtp::D&&VOCAB==mtp::VOCAB,"the draft head belongs to another model");
    const size_t before=g.free_bytes(); Impl& x=*p; x.chunk=chunk; x.most=2+std::max(chunk,int(Impl::WAIT)); if(lanes<1||lanes>8) vf::fail("draft head: 1 to 8 lanes");
    const DenseWeight w=dense_weight(r.out); const vf_tail::VfRot rot{r.out.signs,r.out.paley,r.out.H,r.out.P,r.out.pow2};
    g.sync(); if(!x.h.init(weights,experts,embed,g.id,lanes,capacity,WIDTH,&w,&rot,table)) vf::fail("draft head: init"); g.use();
    x.h.vocab_shortlist=true;
    store=size_t(lanes)*body_bytes(); x.lanes.resize(lanes);
    x.rows=reinterpret_cast<u16*>(g.alloc(size_t(chunk)*DIM*2,"draft head")); x.wait=reinterpret_cast<u16*>(g.alloc(size_t(lanes)*Impl::WAIT*DIM*2,"draft head"));
    x.d_in=reinterpret_cast<int*>(g.alloc(size_t(x.most)*4,"draft head")); x.d_out=reinterpret_cast<int*>(g.alloc(WIDTH*4,"draft head"));
    for(int i=0;i<Impl::RING;++i) { VCK(cudaHostAlloc(reinterpret_cast<void**>(&x.up[i]),size_t(x.most)*4,cudaHostAllocDefault)); VCK(cudaEventCreateWithFlags(&x.sent[i],cudaEventDisableTiming)); }
    VCK(cudaHostAlloc(reinterpret_cast<void**>(&x.out),WIDTH*4,cudaHostAllocDefault));
    VCK(cudaMemset(x.wait,0,size_t(lanes)*Impl::WAIT*DIM*2)); VCK(cudaMemset(x.rows,0,size_t(chunk)*DIM*2)); VCK(cudaDeviceSynchronize());
    // every kernel of the head once on an idle card, before anything is timed; a prompt overwrites these columns
    for(const int n:{1,4,8}) { x.lanes[0].first=0; x.lanes[0].ids.assign(n,0); x.step(0,WIDTH,g.st); g.sync(); }
    { const int m=std::min(chunk,x.h.max_rows); std::vector<int> zero(m,0); x.send(0,zero.data(),m,g.st); if(!x.h.step(0,1,m,0,x.d_in+2,x.rows,x.d_in,nullptr,nullptr,g.st)) vf::fail("draft head refused its warm-up"); g.sync(); }
    x.lanes[0]=Impl::Lane{};
    bytes=before-std::min(before,g.free_bytes());
}
LongHead::~LongHead() {}
size_t LongHead::body_bytes() const { return size_t(p->h.cap_cols)*(2*mtp::HDIM+mtp::ID)*2; }
void LongHead::body(int lane,int from,int to,char* host,bool out,cudaStream_t st) {
    Impl& x=*p; const size_t cols=x.h.cap_cols; if(from<0) from=0; if(to>int(cols)) to=cols; if(to<=from) return;
    auto part=[&](u16* dev,int width,char* h) { char* d=reinterpret_cast<char*>(dev+(size_t(lane)*cols+from)*width); h+=size_t(from)*width*2; const size_t n=size_t(to-from)*width*2;
        if(out) VCK(cudaMemcpyAsync(h,d,n,cudaMemcpyDeviceToHost,st)); else VCK(cudaMemcpyAsync(d,h,n,cudaMemcpyHostToDevice,st)); };
    part(x.h.store_k,mtp::HDIM,host); part(x.h.store_v,mtp::HDIM,host+cols*mtp::HDIM*2); part(x.h.store_ik,mtp::ID,host+cols*mtp::HDIM*4); }
void LongHead::open(int lane,int start) { p->lanes[lane].first=start; p->lanes[lane].ids.clear(); }
void LongHead::prompt(Readout& r,const u16* streams,int lane,int at,int T,const int* next,int n,cudaStream_t st) {
    Impl& x=*p; Impl::Lane& c=x.lanes[lane]; if(T<1||T>x.chunk||n<0||n>T||at+T>x.h.capacity) vf::fail("draft head: chunk"); r.normed(streams,T,x.rows,st);
    if(n>0) x.h.note_tokens(next,n); for(int o=0;o<n;) { const int m=std::min(n-o,x.h.max_rows);              // the head stores at most max_rows rows a step
        x.send(at+o,next+o,m,st); if(!x.h.step(lane,1,m,0,x.d_in+2,x.rows+size_t(o)*DIM,x.d_in,nullptr,nullptr,st)) vf::fail("draft head refused the prompt"); o+=m; }
    c.first=at+n; c.ids.clear();
    if(n<T) VCK(cudaMemcpyAsync(x.waiting(lane,0),x.rows+size_t(n)*DIM,DIM*2,cudaMemcpyDeviceToDevice,st)); }   // the last row of the prompt waits for the first written token
void LongHead::first(int lane,int id) { p->h.note_tokens(&id,1); p->lanes[lane].ids.assign(1,id); }
void LongHead::took(const u16* normed,int lane,const int* ids,int n,cudaStream_t st) {
    Impl& x=*p; Impl::Lane& c=x.lanes[lane]; if(n<1||n>Impl::WAIT/2) vf::fail("draft head: pass too wide");
    if(int(c.ids.size())+n>Impl::WAIT) x.step(lane,0,st);
    x.h.note_tokens(ids,n); VCK(cudaMemcpyAsync(x.waiting(lane,c.ids.size()),normed,size_t(n)*DIM*2,cudaMemcpyDeviceToDevice,st)); c.ids.insert(c.ids.end(),ids,ids+n); }
void LongHead::propose(int lane,int W,int* ids,cudaStream_t st) {
    Impl& x=*p; if(W<1||W>WIDTH) vf::fail("draft head: width"); x.step(lane,W,st);
    VCK(cudaMemcpyAsync(x.out,x.d_out,W*4,cudaMemcpyDeviceToHost,st)); VCK(cudaStreamSynchronize(st)); VCK(cudaGetLastError()); std::copy(x.out,x.out+W,ids); }
void LongHead::flush(int lane,cudaStream_t st) { if(!p->lanes[lane].ids.empty()) p->step(lane,0,st); }
}
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
