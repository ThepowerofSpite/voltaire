// Delta-rule mixer: kernels/gdp/gdp_layer.cuh (m5-gdp) with Mistral's sizes and tensors.
#include "project.cuh"
#include "../../kernels/gdp/gdp_layer.cuh"
#include "gdp_pass.cuh"
namespace m5 {
using namespace cfg;
struct Gdp : vf::Op {
    static constexpr int C=LIN_HEADS*(KEY_DIM+STEPS*(KEY_DIM+VALUE_DIM)); GdpLayerArgs a; u16 *window=nullptr,*raw=nullptr; float *acc=nullptr,*coef=nullptr; int depth=0,spare=-1,*ask=nullptr;   // raw, coef: what the last pass left, see gdp_pass.cuh
    vf::Gpu& gpu; std::vector<char> open;                                  // open: the conversation's last step was a pass, so its state lacks the tokens that stay
    static constexpr size_t WIN=size_t(CONV-1)*C,ACC=size_t(LIN_HEADS)*KEY_DIM*VALUE_DIM;
    Gdp(Bank& b,int i):gpu(b.gpu) {
        const std::string p="layers."+std::to_string(i)+".",q=p+"attention.",c=p+"attention_connection.";
        a.D=DIM; a.H=LIN_HEADS; a.K=KEY_DIM; a.V=VALUE_DIM; a.R=STEPS; a.conv_k=CONV; a.S=STREAMS; a.norm_eps=NORM_EPS; a.max_forget=MAX_FORGET;
        a.attn_norm_w=b.bf(p+"attention_norm.weight"); a.read_logit=b.bf(c+"reader.read_logit"); a.write_logit=b.bf(c+"writer.write_logit"); a.retention_logit=b.bf(c+"writer.discount.retention_logit");
        auto mat=[&](const char* n,DenseWeight& w,GdpRotSpec& r) { const Packed m=b.packed(q+n); w=dense_weight(m); r.signs=m.signs; r.paleyB=m.paley; r.H=m.H; r.P=m.P; r.p_pow2=m.pow2; };
        mat("wq",a.wq,a.rot_wq); mat("wk",a.wk,a.rot_wk); mat("wv",a.wv,a.rot_wv); mat("wo_gate",a.wo_gate,a.rot_wo_gate); mat("wo",a.wo,a.rot_wo);
        a.w_decay_w=b.bf(q+"w_decay.weight"); a.w_beta_w=b.bf(q+"w_beta.weight"); a.a_log=b.bf(q+"decay.A_log"); a.dt_bias=b.bf(q+"decay.dt_bias"); a.o_norm_w=b.bf(q+"o_norm.weight");
        u16* conv=reinterpret_cast<u16*>(b.gpu.alloc(size_t(C)*CONV*2,"convolution weights")); size_t at=0;                                   // q, k, v one after the other
        const std::pair<const char*,int> part[]={{"q",LIN_HEADS*KEY_DIM},{"k",LIN_HEADS*STEPS*KEY_DIM},{"v",LIN_HEADS*STEPS*VALUE_DIM}};
        for(auto [n,rows]:part) { VCK(cudaMemcpyAsync(conv+at,b.raw(q+n+"_conv1d.weight"),size_t(rows)*CONV*2,cudaMemcpyDeviceToDevice,b.gpu.st)); at+=size_t(rows)*CONV; }
        a.conv_w=conv;
    }
    static size_t places(const vf::Limits& l) { return l.convs+(l.marks ? 1 : 0); }   // the last one holds the mark
    size_t state_bytes(const vf::Limits& l) const override { return places(l)*(WIN*2+ACC*4+gdp_pass::coef_count(a,l.pass)*4+gdp_pass::raw_count(a,l.pass)*2); }
    size_t layout(const vf::Limits& l,char* base) { vf::Carver c{base}; GdpLayerArgs t=a; t.B=1; t.T=l.rows; a.update_out=c.take<u16>(size_t(l.rows)*DIM); a.workspace_bytes=vf_gdp_mixer_workspace_bytes(t); a.workspace=c.take<char>(a.workspace_bytes); return c.at; }
    size_t work_bytes(const vf::Limits& l) const override { return const_cast<Gdp*>(this)->layout(l,nullptr); }
    void bind(char* s,char* w,const vf::Limits& l) override { acc=reinterpret_cast<float*>(s); depth=l.pass; coef=acc+places(l)*ACC; window=reinterpret_cast<u16*>(coef+places(l)*gdp_pass::coef_count(a,depth)); raw=window+places(l)*WIN; spare=l.marks ? l.convs : -1; layout(l,w);
        if(depth>gdp_pass::PASS_MAX) vf::fail("gdp: more tokens per pass than one launch can take");
        open.assign(places(l),0); if(depth) ask=reinterpret_cast<int*>(gpu.alloc(256,"step table")); }
    void pass(int first,int B,int T,const int* keep,int most,void* streams,cudaStream_t st,uint32_t cmask=0) {
        GdpLayerArgs r=a; r.B=B; r.T=T; r.window=window+first*WIN; r.state=acc+first*ACC; r.streams_in=r.streams_out=static_cast<u16*>(streams);
        if(!gdp_pass::forward(r,keep,most,raw+first*gdp_pass::raw_count(a,depth),coef+first*gdp_pass::coef_count(a,depth),depth,st,cmask)) vf::fail("gdp pass refused its arguments");
    }
    std::vector<char> saved(int conv,int,int keep,cudaStream_t st) override {   // applies the kept tokens first, so the conversation cannot go on with a pass afterwards
        if(keep>=0) {
            const int eff=open[conv] ? (keep-1) : keep;
            if(eff<0) vf::fail("gdp: saved() keep<1 after committed token 0");
            if(eff>0) { VCK(cudaMemcpyAsync(ask,&keep,4,cudaMemcpyHostToDevice,st)); pass(conv,1,0,ask,eff,nullptr,st,open[conv] ? 1u : 0u); }
        }
        std::vector<char> v(ACC*4+WIN*2);
        VCK(cudaMemcpyAsync(v.data(),acc+conv*ACC,ACC*4,cudaMemcpyDeviceToHost,st)); VCK(cudaMemcpyAsync(v.data()+ACC*4,window+conv*WIN,WIN*2,cudaMemcpyDeviceToHost,st)); VCK(cudaStreamSynchronize(st));
        return v;
    }
    void move(int from,int to,int,cudaStream_t st) override {
        VCK(cudaMemcpyAsync(acc+to*ACC,acc+from*ACC,ACC*4,cudaMemcpyDeviceToDevice,st)); VCK(cudaMemcpyAsync(window+to*WIN,window+from*WIN,WIN*2,cudaMemcpyDeviceToDevice,st));
        open[to]=open[from];
        if(!depth) return;
        const size_t n=gdp_pass::raw_count(a,depth),m=gdp_pass::coef_count(a,depth);
        VCK(cudaMemcpyAsync(raw+to*n,raw+from*n,n*2,cudaMemcpyDeviceToDevice,st)); VCK(cudaMemcpyAsync(coef+to*m,coef+from*m,m*4,cudaMemcpyDeviceToDevice,st)); }
    size_t tail_bytes() const override { return ACC*4+WIN*2; }
    void tail(int conv,char* h,bool out,int keep,cudaStream_t st) override {
        if(out&&open[conv]) {                                              // token 0 was already committed; only apply draft tokens 1..keep-1 if any
            if(keep<1) vf::fail("gdp: tail() after a pass needs keep>=1");
            if(keep>1) { VCK(cudaMemcpyAsync(ask,&keep,4,cudaMemcpyHostToDevice,st)); pass(conv,1,0,ask,keep-1,nullptr,st,1u); }
            open[conv]=0; }
        auto copy=[&](void* card,char* host,size_t n) { VCK(out ? cudaMemcpyAsync(host,card,n,cudaMemcpyDeviceToHost,st) : cudaMemcpyAsync(card,host,n,cudaMemcpyHostToDevice,st)); };
        copy(acc+conv*ACC,h,ACC*4); copy(window+conv*WIN,h+ACC*4,WIN*2); if(!out) open[conv]=0; }
    void mark(int conv,cudaStream_t st) override { if(spare<0) vf::fail("gdp: no room for a mark"); move(conv,spare,0,st); }
    void back(int conv,cudaStream_t st) override { if(spare<0) vf::fail("gdp: no room for a mark"); move(spare,conv,0,st); }
    void run(const vf::Step& s,cudaStream_t st) override {
        uint32_t cmask=0; int most=0;
        for(int i=0;i<s.B;++i) {
            char& o=open[s.first+i];
            if(s.keep ? s.keep[i]<0||s.keep[i]>depth||(s.keep[i]&&!o)||(o&&s.keep[i]<1) : o&&s.pos[i]) vf::fail("gdp: this step does not follow from the conversation's last one");
            if(s.keep) { if(o) cmask|=(1u<<i); most=std::max(most,s.keep[i]-(o ? 1 : 0)); }
            o=(s.keep!=nullptr && s.T>0);
        }
        if(s.keep) { pass(s.first,s.B,s.T,s.d_keep,most,s.streams,st,cmask); return; }
        GdpLayerArgs r=a; r.B=s.B; r.T=s.T; r.window=window+s.first*WIN; r.state=acc+s.first*ACC; r.streams_in=r.streams_out=bf16_streams(s); if(!vf_gdp_mixer_forward(r,st)) vf::fail("gdp mixer refused its arguments");
    }
};
vf::Op* make_gdp(Bank& b,int i) { return new Gdp(b,i); }
bool split_mixer() { return vf_gdp_split_on(); }
size_t split_steps() { return vf_gdp_split_steps; }
size_t split_passes() { return vf_gdp_split_passes; }
}
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
