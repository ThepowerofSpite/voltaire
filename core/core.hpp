#pragma once
// VoltaFlow core: one GPU's memory and stream, conversation state, the block runner and its clock. No model knowledge.
// One host thread per GPU: a Gpu, its Stage and its ExpertSource belong to one thread at a time; only Handoff is shared. Every launch goes to the stream the caller passes, never to stream 0.
#include <cuda_runtime.h>
#include <algorithm>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>
#define VCK(x) do { cudaError_t e_=(x); if(e_!=cudaSuccess) { fprintf(stderr,"%s:%d %s\n",__FILE__,__LINE__,cudaGetErrorString(e_)); exit(1); } } while(0)
namespace vf {
[[noreturn]] inline void fail(const std::string& m) { fprintf(stderr,"%s\n",m.c_str()); exit(1); }

struct Gpu {                                                               // a card, its compute stream and what was allocated on it
    int id; cudaStream_t st; std::vector<void*> own; std::map<std::string,size_t> bytes;
    explicit Gpu(int i):id(i) { use(); VCK(cudaStreamCreateWithFlags(&st,cudaStreamNonBlocking)); }
    Gpu(const Gpu&)=delete; ~Gpu() { use(); sync(); for(void* p:own) cudaFree(p); cudaStreamDestroy(st); }
    void use() const { VCK(cudaSetDevice(id)); }
    void sync() const { VCK(cudaStreamSynchronize(st)); VCK(cudaGetLastError()); }
    char* alloc(size_t n,const std::string& what) { use(); void* p; if(cudaMalloc(&p,n)!=cudaSuccess) fail("GPU "+std::to_string(id)+": no memory for "+what+", "+std::to_string(n>>20)+" MiB"); own.push_back(p); bytes[what]+=n; return static_cast<char*>(p); }
    size_t free_bytes() const { use(); size_t f,t; VCK(cudaMemGetInfo(&f,&t)); return f; }
};
// Cuts arrays out of one buffer at 256-byte steps. With base null it only counts.
struct Carver { char* base; size_t at=0;
    template<class T> T* take(size_t n) { at=(at+255)&~size_t(255); T* p=base ? reinterpret_cast<T*>(base+at) : nullptr; at+=n*sizeof(T); return p; }
};
struct Limits { int convs,capacity,rows,pass=0; bool marks=false; };    // conversations, tokens per conversation, tokens in one step over all conversations; most tokens per conversation in a pass with drafts, 0: no such passes; room for one mark()
// T new tokens for each of the conversations first..first+B-1, conversation first+i starting at position pos[i].
// streams: one row per token, updated in place. Element type, stream count and width are the model's business: its operations cast it.
// keep set: a pass whose last tokens may be rejected. keep[i] tokens of the conversation's previous pass were right; the others never happened, and pos[i] is where the right ones end.
// After plain steps, keep[i] is 0. d_pos, d_keep: copies of both in device memory, made by Stage::run_all.
struct Step { int first,B,T; const int* pos; void* streams; const int* keep=nullptr; const int* d_pos=nullptr; const int* d_keep=nullptr; int rows() const { return B*T; } };

struct Op {                                                                // one half of a block: a mixer or a feed-forward
    virtual ~Op() {}
    virtual size_t state_bytes(const Limits&) const { return 0; }          // for all conversations; zero means a new conversation
    virtual size_t work_bytes(const Limits&) const=0;                      // scratch, shared with other blocks
    virtual void bind(char* state,char* work,const Limits&)=0;
    virtual void move(int,int,int,cudaStream_t) {}                          // copies the state of one conversation, of which so many tokens are stored, over another's: from, to, tokens
    // For a pass on a guess: mark() keeps what such a pass of this conversation overwrites and the next one could not repair, back() puts it back. One mark at a time, Limits::marks must be set.
    virtual size_t tail_bytes() const { return 0; } virtual void tail(int,char*,bool,int,cudaStream_t) {}        // conversation, host memory, true: card to host, tokens of its last pass that stay (-1: no pass)
    virtual size_t body_bytes() const { return 0; } virtual void body(int,int,int,char*,bool,cudaStream_t) {}    // conversation, tokens from, to, host memory of a whole conversation, true: card to host
    virtual void mark(int,cudaStream_t) {}
    virtual void back(int,cudaStream_t) {}
    virtual std::vector<char> saved(int,int,int,cudaStream_t) { return {}; }   // for tests: the state of one conversation as bytes: conversation, tokens stored, tokens of its last pass that stay (-1: no pass)
    virtual void before(const Step&,cudaStream_t) {}                       // runs before the block's mixer (shortcut routing)
    virtual void run(const Step&,cudaStream_t)=0;
};
struct ExpertOp : Op {                                                     // a feed-forward whose weights may be partly absent
    virtual int layer() const=0; virtual int count() const=0; virtual size_t record_bytes() const=0;
    virtual size_t w1_bytes() const { return 0; }
    virtual void set_waits(bool,cudaEvent_t,cudaEvent_t) {}
    virtual void set(int expert,const uint8_t* p,cudaStream_t)=0; virtual void set_all(const std::vector<const uint8_t*>&,cudaStream_t)=0;
    using Pointers=std::vector<std::pair<int,const uint8_t*>>;
    virtual void set_some(const Pointers& v,cudaStream_t st) { for(auto& [e,p]:v) set(e,p,st); }
    virtual std::vector<int> missing() const=0;                            // after before(): experts these tokens need that have no pointer
    // The same work in two halves, so that the experts can run on a second stream beside the mixer. Order: fork (home), route (side), then shared (home, after the mixer) and
    // routed (side, after provide) in any order, then join (home) when both are done. The halves share no scratch.
    virtual bool splits(const Step&) const { return false; }
    virtual void fork(const Step&,cudaStream_t) {}                         // keeps what route() reads, before the mixer overwrites the streams
    virtual void route(const Step&,cudaStream_t) {}
    virtual void shared(const Step&,cudaStream_t) {}
    virtual void routed(const Step&,cudaStream_t) {}
    virtual void join(const Step&,cudaStream_t) {}                         // writes both results into the streams
    // For a guest (below): where join() of the block at home reads the routed result, and where routed() of its guest writes it.
    virtual void* result() { return nullptr; }
    virtual void write_to(void*) {}
};
struct ExpertSource {                                                      // where missing experts come from
    virtual ~ExpertSource() {}
    virtual void provide(ExpertOp&,cudaStream_t)=0;                        // after before(): set every missing pointer, make the stream wait for the copies
    virtual void release(ExpertOp&,cudaStream_t)=0;                        // after run(): the fetched records may be overwritten once the stream gets here
};
// The routed half of a block on ANOTHER card: routing, experts and the projections around them. The block at home keeps mixer, shared half and join. All its work runs on st, a stream of that card;
// the streams are copied there and the result is written straight back, so both cards can reach each other's memory. Guests of one stage share st and their scratch: they run one after the other.
struct Guest { Gpu& gpu; cudaStream_t st; cudaEvent_t forked=nullptr,joined=nullptr; std::unique_ptr<ExpertOp> op; ExpertSource* from=nullptr;   // forked belongs to the home card, joined to the guest's. from: the store of the guest's card
    Guest(Gpu& g,cudaStream_t s,Gpu& home,ExpertOp* o):gpu(g),st(s),op(o) { gpu.use(); VCK(cudaEventCreateWithFlags(&joined,cudaEventDisableTiming)); home.use(); VCK(cudaEventCreateWithFlags(&forked,cudaEventDisableTiming)); }
    Guest(const Guest&)=delete; ~Guest() { cudaEventDestroy(forked); cudaEventDestroy(joined); } };
struct Block { int id; std::string name; std::unique_ptr<Op> mixer,ffn; std::unique_ptr<Guest> guest; };

class Clock {                                                              // GPU time per name, from event pairs
    struct Span { std::string name; cudaEvent_t a,b; }; std::vector<Span> open; std::vector<cudaEvent_t> pool;
    cudaEvent_t event() { cudaEvent_t e; if(pool.empty()) VCK(cudaEventCreate(&e)); else { e=pool.back(); pool.pop_back(); } return e; }
public:
    std::map<std::string,std::vector<double>> ms; bool on=true; size_t spans=0;   // off: no time stamps, every one costs the card 2.6 us. spans: parts timed
    size_t steps=0,most=SIZE_MAX; void step() { if(++steps>most) on=false; }              // called before every step of the card: beyond most steps no more stamps, so their memory stops growing
    Clock()=default;
    Clock(const Clock&)=delete;
    Clock& operator=(const Clock&)=delete;
    ~Clock() { for(auto& s:open) { cudaEventDestroy(s.a); cudaEventDestroy(s.b); } for(auto e:pool) cudaEventDestroy(e); }
    template<class F> void time(const std::string& name,cudaStream_t st,F f) { if(!on) { f(); VCK(cudaGetLastError()); return; } ++spans; Span s{name,event(),event()}; VCK(cudaEventRecord(s.a,st)); f(); VCK(cudaGetLastError()); VCK(cudaEventRecord(s.b,st)); open.push_back(s); }
    void collect() { for(auto& s:open) { float t; VCK(cudaEventSynchronize(s.b)); VCK(cudaEventElapsedTime(&t,s.a,s.b)); ms[s.name].push_back(t); pool.push_back(s.a); pool.push_back(s.b); } open.clear(); }
    static double median(std::vector<double> v) { if(v.empty()) return 0; std::sort(v.begin(),v.end()); return v[v.size()/2]; }
};

struct Stage {                                                             // the blocks of one GPU with their state and scratch
    Gpu& gpu; Limits lim; std::vector<Block> blocks; Clock clock; char* state=nullptr; size_t state_size=0; int* table=nullptr;
    cudaStream_t side=nullptr; cudaEvent_t forked=nullptr,joined=nullptr; int side_rows=0; size_t split=0;  // steps of up to side_rows rows use a second stream for the routed experts, null: everything in one stream. split: times a block really did
    static constexpr int SLICES=8; static constexpr int STAGED=16; struct Staged { int* at=nullptr; cudaEvent_t copied=nullptr; } staged[STAGED]; unsigned turn=0;   // host side of table
    size_t crossed=0; bool late=false; cudaStream_t guest_st=nullptr; int guest_dev=-1;                                      // blocks whose routed half ran on the other card. late, for tests: the guest sees the streams AFTER the mixer, which is wrong
    Stage(Gpu& g,const Limits& l):gpu(g),lim(l) {
        gpu.use();
        for(auto& h:staged) {
            VCK(cudaHostAlloc(&h.at,size_t(lim.convs)*8,cudaHostAllocDefault));
            std::fill(h.at,h.at+2*lim.convs,0);
            VCK(cudaEventCreateWithFlags(&h.copied,cudaEventDisableTiming));
        }
    }
    Stage(const Stage&)=delete;
    void open_side(int rows) { gpu.use(); side_rows=rows; VCK(cudaStreamCreateWithFlags(&side,cudaStreamNonBlocking)); for(auto* e:{&forked,&joined}) VCK(cudaEventCreateWithFlags(e,cudaEventDisableTiming)); }
    ~Stage() { gpu.use(); cudaStreamSynchronize(gpu.st); if(side) { cudaStreamSynchronize(side); cudaEventDestroy(forked); cudaEventDestroy(joined); cudaStreamDestroy(side); } if(guest_st) { cudaSetDevice(guest_dev); cudaStreamSynchronize(guest_st); cudaStreamDestroy(guest_st); gpu.use(); } for(auto& h:staged) { cudaEventDestroy(h.copied); cudaFreeHost(h.at); } }
    static size_t up(size_t n) { return (n+255)&~size_t(255); }
    struct Need { size_t state=0,mix=0,ffn=0; };                           // bytes prepare() will allocate for these limits
    Need need() const { Need n; for(auto& b:blocks) { n.state+=up(b.mixer->state_bytes(lim)); n.mix=std::max(n.mix,up(b.mixer->work_bytes(lim))); if(b.ffn) n.ffn=std::max(n.ffn,up(b.ffn->work_bytes(lim))); } return n; }
    void prepare() {
        const Need n=need(); const size_t mix=n.mix,ffn=n.ffn; state_size=n.state;
        state=gpu.alloc(std::max<size_t>(state_size,256),"conversation state"); char* work=gpu.alloc(mix+ffn,"scratch"); size_t at=0; table=reinterpret_cast<int*>(gpu.alloc(size_t(lim.convs)*8*SLICES+256,"step table"));   // routing results live in the ffn part while the mixer runs
        for(auto& b:blocks) { b.mixer->bind(state+at,work,lim); at+=up(b.mixer->state_bytes(lim)); if(b.ffn) b.ffn->bind(nullptr,work+mix,lim); }
        gpu.use(); VCK(cudaDeviceSynchronize()); reset();                  // everything the constructors uploaded has arrived, whatever stream it used
    }
    void reset() { gpu.use(); VCK(cudaMemsetAsync(state,0,state_size,gpu.st)); }
    void run(Block& b,const Step& s,ExpertSource* from=nullptr) {          // from null: every expert the tokens need is already set
        gpu.use(); const cudaStream_t st=gpu.st; auto* e=b.ffn ? dynamic_cast<ExpertOp*>(b.ffn.get()) : nullptr;
        if(b.guest) { ++crossed; run_crossed(b,*e,s); return; }
        if(e&&side&&s.rows()<=side_rows&&e->splits(s)) { ++split; run_split(b,*e,s,from); return; }
        if(b.ffn) clock.time(b.name+" before",st,[&]{ b.ffn->before(s,st); });
        clock.time(b.name+" mixer",st,[&]{ b.mixer->run(s,st); });
        if(!b.ffn) return;
        if(e&&from) clock.time(b.name+" fetch",st,[&]{ from->provide(*e,st); });   // how long the compute stream stands still: the host's wait for the routing result and the copies not yet here
        clock.time(b.name+" ffn",st,[&]{ b.ffn->run(s,st); });
        if(e&&from) from->release(*e,st);
    }
    // Mixer and shared half on the card's stream, routing and routed half on the side stream. Everything the side stream does for a block, the release of fetched experts included,
    // lies before joined, so the next block, or a step that does not split, finds it done.
    void run_split(Block& b,ExpertOp& e,const Step& s,ExpertSource* from) {
        const cudaStream_t st=gpu.st;
        clock.time(b.name+" mixer",st,[&]{
            e.fork(s,st);
            VCK(cudaEventRecord(forked,st));
            VCK(cudaStreamWaitEvent(side,forked,0));
            e.route(s,side);
            b.mixer->run(s,st); });
        clock.time(b.name+" ffn",st,[&]{
            e.shared(s,st);
            if(from) from->provide(e,side);                                // not timed: it runs beside the shared half, and as a row of its own it would count twice
            e.routed(s,side);
            if(from) from->release(e,side);
            VCK(cudaEventRecord(joined,side));
            VCK(cudaStreamWaitEvent(st,joined,0));
            e.join(s,st); });
    }
    // The same order with the routed half on the other card, at every number of rows. Every launch there needs that card to be current in this thread.
    void run_crossed(Block& b,ExpertOp& e,const Step& s) {
        const cudaStream_t st=gpu.st; Guest& g=*b.guest;
        clock.time(b.name+" mixer",st,[&]{
            if(late) b.mixer->run(s,st);
            g.op->fork(s,st);                                              // copied by the home stream, so in order with the block before
            VCK(cudaEventRecord(g.forked,st));
            g.gpu.use();
            VCK(cudaStreamWaitEvent(g.st,g.forked,0));
            g.op->route(s,g.st);
            gpu.use();
            if(!late) b.mixer->run(s,st); });
        clock.time(b.name+" ffn",st,[&]{
            e.shared(s,st);
            g.gpu.use();
            if(g.from) g.from->provide(*g.op,g.st);
            g.op->routed(s,g.st);
            if(g.from) g.from->release(*g.op,g.st);
            VCK(cudaEventRecord(g.joined,g.st));
            gpu.use();
            VCK(cudaStreamWaitEvent(st,g.joined,0));
            e.join(s,st); });
    }
    void move(int from,int to,int tokens) { gpu.use(); for(auto& b:blocks) b.mixer->move(from,to,tokens,gpu.st); VCK(cudaGetLastError()); }
    size_t tail_bytes() const { size_t n=0; for(auto& b:blocks) n+=b.mixer->tail_bytes(); return n; }
    size_t body_bytes() const { size_t n=0; for(auto& b:blocks) n+=b.mixer->body_bytes(); return n; }
    void tail(int conv,char* host,bool out,int keep=-1) { gpu.use(); for(auto& b:blocks) { b.mixer->tail(conv,host,out,keep,gpu.st); host+=b.mixer->tail_bytes(); } }
    void body(int conv,int from,int to,char* host,bool out) { gpu.use(); if(to>from) for(auto& b:blocks) { b.mixer->body(conv,from,to,host,out,gpu.st); host+=b.mixer->body_bytes(); } }
    void mark(int conv) { gpu.use(); for(auto& b:blocks) b.mixer->mark(conv,gpu.st); VCK(cudaGetLastError()); }
    void back(int conv) { gpu.use(); for(auto& b:blocks) b.mixer->back(conv,gpu.st); VCK(cudaGetLastError()); }
    // The step with pos and keep in device memory. The copy is ordered in the stream, so a step still running reads its own values; the host side is pinned and not written again before its copy is done.
    Step placed(Step s,int slice=0) {
        if(s.B<0 || s.B>lim.convs) fail("step batch exceeds lim.convs");
        gpu.use(); int* const table=this->table+size_t(slice)*2*lim.convs;
        Staged& h=staged[turn++%STAGED];
        VCK(cudaEventSynchronize(h.copied));
        std::copy(s.pos,s.pos+s.B,h.at);
        if(s.keep) std::copy(s.keep,s.keep+s.B,h.at+lim.convs);
        VCK(cudaMemcpyAsync(table,h.at,size_t(lim.convs)*8,cudaMemcpyHostToDevice,gpu.st));
        VCK(cudaEventRecord(h.copied,gpu.st));
        s.d_pos=table;
        if(s.keep) s.d_keep=table+lim.convs;
        return s;
    }
    void run_all(Step s,ExpertSource* from=nullptr) { s=placed(s); for(auto& b:blocks) run(b,s,from); }
    // n steps that follow each other in one conversation, block by block: block k has seen all of them before block k+1 starts. The same work in another order,
    // since a block keeps nothing from one step to the next but its conversation state.
    void run_slices(Step* v,int n,ExpertSource* from=nullptr) { if(n<1||n>SLICES) fail("too many slices"); for(int i=0;i<n;++i) v[i]=placed(v[i],i); for(auto& b:blocks) for(int i=0;i<n;++i) run(b,v[i],from); }
};
// Residual streams from one GPU to the next, for one sending and one receiving host thread (they may be the same thread while at most
// one copy is under way). Two buffers on the receiver, so the sender goes on with the next chunk meanwhile. The host gates both
// directions: waiting for an event that nobody has recorded yet would pass at once.
class Handoff {
    Gpu &from,&to; char* buf[2]; cudaEvent_t sent[2],freed[2]; size_t bytes; std::mutex m; std::condition_variable cv; unsigned out=0,in=0,back=0;   // sends, receives and returns so far
public:
    Handoff(Gpu& f,Gpu& t,size_t n):from(f),to(t),bytes(n) {
        for(auto& b:buf) b=t.alloc(n,"handoff"); for(auto& e:freed) { t.use(); VCK(cudaEventCreateWithFlags(&e,cudaEventDisableTiming)); } for(auto& e:sent) { f.use(); VCK(cudaEventCreateWithFlags(&e,cudaEventDisableTiming)); } }
    ~Handoff() { for(auto& e:freed) cudaEventDestroy(e); for(auto& e:sent) cudaEventDestroy(e); }
    void send(const void* p,size_t n) {                                    // blocks while both buffers are in use
        if(n>bytes) fail("handoff too large"); { std::unique_lock<std::mutex> l(m); cv.wait(l,[&]{ return out-back<2; }); } const unsigned i=out&1;
        from.use(); VCK(cudaStreamWaitEvent(from.st,freed[i],0)); VCK(cudaMemcpyPeerAsync(buf[i],to.id,p,from.id,n,from.st)); VCK(cudaEventRecord(sent[i],from.st));
        { std::lock_guard<std::mutex> l(m); ++out; } cv.notify_all(); }
    char* receive() {                                                      // blocks until the next copy is enqueued; the receiver's stream then waits for the data
        { std::unique_lock<std::mutex> l(m); cv.wait(l,[&]{ return in!=out; }); } const unsigned i=in++&1; to.use(); VCK(cudaStreamWaitEvent(to.st,sent[i],0)); return buf[i]; }
    void done() { to.use(); VCK(cudaEventRecord(freed[back&1],to.st)); { std::lock_guard<std::mutex> l(m); ++back; } cv.notify_all(); }   // the receiver's work on its oldest copy is enqueued
};
}
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
