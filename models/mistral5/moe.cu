// Routed experts: kernels/expert/moe.cuh with Mistral's tensors. Compiled once per rate (-DRATE=200|225|250|275|300).
#define JOIN2(a,b) a##b
#define JOIN(a,b) JOIN2(a,b)
// These kernel templates read constant tables that belong to one object file. Their names are equal in all five builds, so the linker
// would keep one of them and a layer could run with tables that were never filled. A name per rate prevents that.
#define rotate768 JOIN(rotate768_r,RATE)
#define rotate4096 JOIN(rotate4096_r,RATE)
#include "../../kernels/expert/moe.cuh"
#include "../../kernels/expert/host.h"
#include "bank.hpp"
namespace m5 {
namespace JOIN(rate,RATE) {                                                // one class per build. Not an anonymous namespace: nvcc names it after the file, so the linker kept one Moe for all five rates
typedef ExpertLayer<RATE,(RATE<=250 ? T_PAIR : T_SMEM)> Layer; typedef MoeFfn<Layer> Ffn;
static_assert(Layer::LAT==cfg::LATENT&&Layer::HID==cfg::EXPERT_HIDDEN&&Layer::TOPK==cfg::TOP_K&&Layer::NEXP==cfg::EXPERTS,"expert.cuh is compiled for other sizes");
struct Moe : vf::ExpertOp {
    static constexpr int D=cfg::DIM,SH=cfg::EXPERT_HIDDEN,S=cfg::STREAMS,LAT=Layer::LAT,TOPK=Layer::TOPK,NEXP=Layer::NEXP;
    static constexpr int SPLIT_ROWS=64;                                    // most rows of a step that runs in two halves
    Ffn f; MoeWeights<NEXP> w{}; MoeWork k{},h{}; u16* streams_copy=nullptr;   // h: scratch of the shared half when it runs beside the routed one, for SPLIT_ROWS rows
    ExpertTable<NEXP> table; int id;
    bool w1_hot_done=false,has_cold_waits=false; cudaEvent_t wait_w1=nullptr,wait_w2=nullptr;
    enum Part { WHOLE,HOME,GUEST } part=WHOLE; u16* target=nullptr;        // HOME: the routed half runs as a guest on the other card. GUEST: it is that half, its result goes to target, memory of the home card
    void tables(Bank& b) {                                                 // what the routed half needs beside its weights, on the card of b
        vf::Gpu& g=b.gpu;
        table.dev=reinterpret_cast<const u8**>(g.alloc(NEXP*sizeof(u8*),"expert tables")); table.set_all(std::vector<const u8*>(NEXP,nullptr),g.st); w.experts=&table; w.tables=Tables{b.table(RATE),b.pair_table(RATE),nullptr};
        k.e.sign4096=reinterpret_cast<u32*>(g.alloc(512,"tables")); rotation_setup(k.e.sign4096); Layer::setup(g.st); Ffn::setup(); CK(cudaEventCreate(&k.routed_at));
        CK(cudaHostAlloc(&k.miss_count,4,cudaHostAllocMapped)); CK(cudaHostAlloc(&k.miss,NEXP*sizeof(Missing),cudaHostAllocMapped)); *k.miss_count=0;
    }
    Moe(Bank& b,Moe& home):id(home.id),part(GUEST) {                       // b: the other card. The weights are copied from the home card, so they are the same bits
        vf::Gpu& g=b.gpu; g.use(); f.c=home.f.c; w.layer=id; home.part=HOME;
        auto over=[&](const auto* p,size_t n) { typedef std::remove_const_t<std::remove_pointer_t<decltype(p)>> T; T* q=reinterpret_cast<T*>(g.alloc(n*sizeof(T),"routing weights kept twice")); CK(cudaMemcpyAsync(q,p,n*sizeof(T),cudaMemcpyDeviceToDevice,g.st)); return q; };
        auto half=[&](const HalfMatrix& a) { HalfMatrix q=a; q.w=over(a.w,size_t(a.rows)*a.cols); q.scale=over(a.scale,a.rows); return q; };
        w.read_in=over(home.w.read_in,S); w.norm_in=over(home.w.norm_in,D); w.gate=over(home.w.gate,size_t(NEXP)*D); w.bias=over(home.w.bias,NEXP); w.norm_latent=over(home.w.norm_latent,LAT); w.down=half(home.w.down); w.up=half(home.w.up);
        tables(b); g.sync();
    }
    Moe(Bank& b,int i):id(i) {
        vf::Gpu& g=b.gpu; g.use(); const std::string p="layers."+std::to_string(i)+".",c=p+"ffn_connection."; w.layer=i; f.c=MoeShape{S,D,SH,cfg::NORM_EPS,cfg::ROUTED_SCALE,cfg::CLAMP,cfg::MAX_FORGET};
        w.read_in=b.bf(p+"shortcut_moe_reader.read_logit"); w.norm_in=b.bf(p+"shortcut_moe_pre_norm.weight"); w.gate=b.bf(p+"gate.weight"); w.bias=reinterpret_cast<const float*>(b.raw(p+"router_biases"));
        w.norm_latent=b.bf(p+"routed_expert_norm.weight"); w.read_mid=b.bf(c+"reader.read_logit"); w.norm_mid=b.bf(p+"ffn_norm.weight"); w.write_logit=b.bf(c+"writer.write_logit"); w.keep_logit=b.bf(c+"writer.discount.retention_logit");
        auto half=[&](const std::string& n,int rows,int cols) {            // BF16 -> FP16 with row scales, in place in the spine image: once per loaded bank
            std::vector<u16> v(size_t(rows)*cols),h; std::vector<float> s; u16* at=b.bf(p+n); CK(cudaMemcpy(v.data(),at,v.size()*2,cudaMemcpyDeviceToHost));
            if(const size_t lost=half_rows(v.data(),rows,cols,h,s)) vf::fail(p+n+": "+std::to_string(lost)+" weights are not exact in FP16");
            float* ds=reinterpret_cast<float*>(g.alloc(rows*4,"row scales")); CK(cudaMemcpyAsync(at,h.data(),h.size()*2,cudaMemcpyHostToDevice,g.st)); CK(cudaMemcpyAsync(ds,s.data(),rows*4,cudaMemcpyHostToDevice,g.st)); g.sync();
            return HalfMatrix{reinterpret_cast<const __half*>(at),ds,rows,cols}; };
        w.down=half("routed_expert_down_proj.weight",LAT,D); w.up=half("routed_expert_up_proj.weight",D,LAT);
        auto mat=[&](const char* n,DenseWeight& m,Rotated& r) { const Packed q=b.packed(p+n); m=DenseWeight{q.codes,q.scales,q.table,q.rows,q.cols,q.rate}; r=Rotated{q.signs,q.paley,q.H,q.P,q.pow2}; };
        mat("shared_experts.w1",w.w1,w.r1); mat("shared_experts.w2",w.w2,w.r2);
        tables(b);
    }
    ~Moe() { cudaEventDestroy(k.routed_at); cudaFreeHost(k.miss_count); cudaFreeHost(k.miss); }
    size_t layout(const vf::Limits& l,char* base) {
        const size_t n=l.rows,s=Layer::slots(l.rows); vf::Carver c{base};
        if(part==HOME) { h.mix=c.take<u16>(n*D); h.x=c.take<u16>(n*D); h.z=c.take<__half>(n*std::max(D,SH)); h.zs=c.take<float>(n); h.hidden=c.take<u16>(n*SH); h.shared=c.take<u16>(n*D); h.routed=c.take<u16>(n*D); return c.at; }
        k.mix=c.take<u16>(n*D); k.x=c.take<u16>(n*D); k.z=c.take<__half>(n*std::max(D,SH)); k.zs=c.take<float>(n); k.logits=c.take<float>(n*NEXP); k.ids=c.take<u16>(n*TOPK); k.weight=c.take<float>(n*TOPK);
        k.latent=c.take<u16>(n*LAT); k.latent_sum=c.take<u16>(n*LAT); k.latent_norm=c.take<u16>(n*LAT); if(part==GUEST) k.routed=target; else { k.routed=c.take<u16>(n*D); k.hidden=c.take<u16>(n*SH); k.shared=c.take<u16>(n*D); }
        Work& e=k.e; e.xr=c.take<u16>(n*LAT); e.xs=c.take<u16>(s*LAT); e.hidden=c.take<u16>(s*SH); e.y=c.take<u16>(s*LAT); e.hist=c.take<int>(NEXP); e.cursor=c.take<int>(NEXP);
        e.order=c.take<int>(s); e.where=c.take<int>(n*TOPK); e.jobs=c.take<Job>(s/8+NEXP); e.plan=c.take<Plan>(1);
        if(part==GUEST) { streams_copy=c.take<u16>(n*S*D); return c.at; }
        const size_t m=std::min(l.rows,SPLIT_ROWS); streams_copy=c.take<u16>(m*S*D);
        h.mix=c.take<u16>(m*D); h.x=c.take<u16>(m*D); h.z=c.take<__half>(m*std::max(D,SH)); h.zs=c.take<float>(m); h.hidden=c.take<u16>(m*SH); h.shared=c.take<u16>(m*D); h.routed=k.routed; return c.at;
    }
    size_t work_bytes(const vf::Limits& l) const override { return const_cast<Moe*>(this)->layout(l,nullptr); }
    void bind(char*,char* p,const vf::Limits& l) override { layout(l,p); }
    void tap(const vf::Step& s,cudaStream_t st) { if(s.B==1) if(u16* to=route_tap(id,s.first,s.pos[0],s.T)) CK(cudaMemcpyAsync(to,k.ids,size_t(s.T)*TOPK*2,cudaMemcpyDeviceToHost,st)); }
    void before(const vf::Step& s,cudaStream_t st) override { w1_hot_done=false; has_cold_waits=false; wait_w1=nullptr; wait_w2=nullptr; f.small=s.rows()<=8&&!vf_rows_large(); f.route(s.rows(),bf16_streams(s),w,k,st); tap(s,st); }
    void run(const vf::Step& s,cudaStream_t st) override {
        const int n=s.rows(); const bool cold=has_cold_waits; const cudaEvent_t e1=wait_w1,e2=wait_w2;
        w1_hot_done=false; has_cold_waits=false; wait_w1=nullptr; wait_w2=nullptr;
        if(cold) {
            if(!f.missing(w,k).empty()) vf::fail("layer "+std::to_string(id)+": experts are missing, nothing was run");
            const u8* const* p=w.experts->dev; const bool t1=(n<=8);
            f.e.rot1(n,k.latent,k.e,st); f.e.w1_hot(p,w.tables,k.e,st,t1);
            f.read_mid(n,bf16_streams(s),w,k,st); f.shared1(n,w,k,st); f.shared_act(n,k,st); f.shared2(n,w,k,st);
            if(e1) CK(cudaStreamWaitEvent(st,e1,0));
            f.e.w1_cold(p,w.tables,k.e,st,t1);
            f.e.rot2(n,k.e,st);
            f.e.w2_hot(p,w.tables,k.e,st,t1);
            if(e2) CK(cudaStreamWaitEvent(st,e2,0));
            f.e.w2_cold(p,w.tables,k.e,st,t1);
            f.e.sum(n,k.weight,k.e,k.latent_sum,st); f.norm_latent(n,w,k,st); f.up(n,w,k,st);
            f.write(n,bf16_streams(s),w,k,bf16_streams(s),st);
        } else {
            if(!f.experts_split(n,w,k,st,false,false,nullptr,nullptr)) vf::fail("layer "+std::to_string(id)+": experts are missing, nothing was run");
            f.e.sum(n,k.weight,k.e,k.latent_sum,st); f.norm_latent(n,w,k,st); f.up(n,w,k,st);
            f.read_mid(n,bf16_streams(s),w,k,st); f.shared1(n,w,k,st); f.shared_act(n,k,st); f.shared2(n,w,k,st); f.write(n,bf16_streams(s),w,k,bf16_streams(s),st);
        } }
    bool splits(const vf::Step& s) const override { return s.rows()<=SPLIT_ROWS; }
    void fork(const vf::Step& s,cudaStream_t st) override { CK(cudaMemcpyAsync(streams_copy,s.streams,size_t(s.rows())*S*D*2,cudaMemcpyDeviceToDevice,st)); }
    void route(const vf::Step& s,cudaStream_t st) override {
        has_cold_waits=false; wait_w1=nullptr; wait_w2=nullptr;
        f.small=s.rows()<=8&&!vf_rows_large(); f.route(s.rows(),streams_copy,w,k,st); tap(s,st);
        f.e.rot1(s.rows(),k.latent,k.e,st); f.e.w1_hot(w.experts->dev,w.tables,k.e,st,s.rows()<=8); w1_hot_done=true; }
    void shared(const vf::Step& s,cudaStream_t st) override { const int n=s.rows(); if(part==HOME) f.small=n<=8&&!vf_rows_large(); f.shared_fused(n,bf16_streams(s),w,h,st); }
    void routed(const vf::Step& s,cudaStream_t st) override {
        const int n=s.rows(); const bool done=w1_hot_done,cold=has_cold_waits; const cudaEvent_t e1=wait_w1,e2=wait_w2;
        w1_hot_done=false; has_cold_waits=false; wait_w1=nullptr; wait_w2=nullptr;
        if(!f.routed_split_fused(n,w,k,st,done,cold,e1,e2)) vf::fail("layer "+std::to_string(id)+": experts are missing, nothing was run"); }
    void join(const vf::Step& s,cudaStream_t st) override { f.write(s.rows(),bf16_streams(s),w,h,bf16_streams(s),st); }
    void* result() override { return h.routed; }
    void write_to(void* p) override { target=k.routed=static_cast<u16*>(p); }
    int layer() const override { return id; }
    int count() const override { return NEXP; }
    size_t record_bytes() const override { return Rtr<RATE>::record(); }
    size_t w1_bytes() const override { return Layer::OFF2; }
    void set_waits(bool cold,cudaEvent_t e1,cudaEvent_t e2) override { has_cold_waits=cold; wait_w1=e1; wait_w2=e2; }
    void set(int e,const u8* p,cudaStream_t st) override { table.set(e,p,st); }
    void set_some(const Pointers& v,cudaStream_t st) override { table.set_some(v,st); }
    void set_all(const std::vector<const u8*>& p,cudaStream_t st) override { table.set_all(p,st); }
    std::vector<int> missing() const override { return f.missing(w,k); }
};
}
vf::ExpertOp* JOIN(make_moe_,RATE)(Bank& b,int i) { return new JOIN(rate,RATE)::Moe(b,i); }
vf::ExpertOp* JOIN(make_guest_,RATE)(Bank& b,vf::ExpertOp& home) { auto* h=dynamic_cast<JOIN(rate,RATE)::Moe*>(&home); if(!h) vf::fail("a guest of another rate"); return new JOIN(rate,RATE)::Moe(b,*h); }
}
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
