// Embedding, dense feed-forward and read-out of the engine on kernels/tail (m5-tail).
#include "project.cuh"
#include "../../kernels/tail/tail.cuh"
namespace m5 {
using namespace cfg; using namespace vf_tail;
static VfRot rot_of(const Packed& m) { return VfRot{m.signs,m.paley,m.H,m.P,m.pow2}; }
struct DenseFfn : vf::Op {
    VfDenseFfnArgs a;
    DenseFfn(Bank& b,int i) {
        const std::string p="layers."+std::to_string(i)+".",c=p+"ffn_connection."; const Packed w1=b.packed(p+"ffn.ffn.w1"),w2=b.packed(p+"ffn.ffn.w2");
        a.S=STREAMS; a.D=DIM; a.norm_eps=NORM_EPS; a.clamp=CLAMP; a.max_forget=MAX_FORGET; a.read_logit=b.bf(c+"reader.read_logit"); a.norm_w=b.bf(p+"ffn_norm.weight"); a.write_logit=b.bf(c+"writer.write_logit"); a.retention_logit=b.bf(c+"writer.discount.retention_logit");
        a.w1=dense_weight(w1); a.w2=dense_weight(w2); a.rot_w1=rot_of(w1); a.rot_w2=rot_of(w2);
    }
    size_t work_bytes(const vf::Limits& l) const override { VfDenseFfnArgs r=a; r.N=l.rows; return vf_dense_ffn_workspace_bytes(r); }
    void bind(char*,char* w,const vf::Limits& l) override { a.workspace=w; a.workspace_bytes=work_bytes(l); }
    void run(const vf::Step& s,cudaStream_t st) override { VfDenseFfnArgs r=a; r.N=s.rows(); r.streams_in=r.streams_out=bf16_streams(s); if(!vf_dense_ffn_forward(r,st)) vf::fail("dense feed-forward refused its arguments"); }
};
vf::Op* make_dense_ffn(Bank& b,int i) { return new DenseFfn(b,i); }
int wide_blocks() { return vf_wide_blocks(); }
size_t wide_block_launches() { return vf_wide_blocks_taken; }
size_t shared_together() { return vf_shared_together; }
int wide_one() { return vf_wide_one(); }
size_t wide_one_launches() { return vf_wide_one_taken; }
bool whole_top() { static const bool on=[] { const char* e=getenv("VF_TOP_WHOLE"); if(!e||!*e||!strcmp(e,"1")) return true; if(strcmp(e,"0")) vf::fail("VF_TOP_WHOLE is 0 or 1"); return false; }(); return on; }
static size_t whole_taken=0; size_t whole_tops() { return whole_taken; }

struct Embedding::Impl { VfEmbedTable t; };
Embedding::Embedding(vf::Gpu& g,const std::string& path,int max_rows):p(new Impl),rows(max_rows) {
    g.use(); if(!p->t.open(path,VOCAB,DIM)||!p->t.ensure(rows)) vf::fail("embedding: "+p->t.error); if(!p->t.error.empty()) fprintf(stderr,"embedding: %s\n",p->t.error.c_str()); }
void Embedding::load(const int* ids,int n,u16* streams,cudaStream_t st) {
    if(n>rows) vf::fail("too many embedding rows"); for(int i=0;i<n;++i) if(ids[i]<0||ids[i]>=VOCAB) vf::fail("token id out of range");
    if(!p->t.lookup(ids,false,n,STREAMS,streams,size_t(STREAMS)*DIM,st)) vf::fail("embedding: "+p->t.error); }
Embedding::~Embedding() {}
const u16* Embedding::shared() const { return p->t.zero_copy&&p->t.pinned_copy ? p->t.d_table : nullptr; }
// One block per row: logit[target] - logsumexp. The largest logit is taken out first, so exp stays in range.
static __global__ __launch_bounds__(256) void target_logprob(const float* y,const int* target,float* lp,int V) {
    __shared__ float sv[256]; __shared__ double sd[256]; const int t=threadIdx.x,r=blockIdx.x; const float* row=y+size_t(r)*V;
    float v=-INFINITY; for(int i=t;i<V;i+=256) v=fmaxf(v,row[i]);
    sv[t]=v; __syncthreads(); for(int d=128;d;d>>=1) { if(t<d) sv[t]=fmaxf(sv[t],sv[t+d]); __syncthreads(); }
    const float first=sv[0]; double s=0; for(int i=t;i<V;i+=256) s+=expf(row[i]-first);
    sd[t]=s; __syncthreads(); for(int d=128;d;d>>=1) { if(t<d) sd[t]+=sd[t+d]; __syncthreads(); }
    if(!t) lp[r]=float(double(row[target[r]])-first-log(sd[0]));
}
Readout::Readout(Bank& b):out(b.packed("output")),read(b.bf("wide_residual_readout.read_logit")),norm(b.bf("norm.weight")) {
    const size_t n=BATCH; work_size=n*DIM*2*8+(2<<20)+n*VOCAB*4; work=b.gpu.alloc(work_size,"read-out"); char* s=b.gpu.alloc(n*8+1024,"read-out"); vf::Carver c{s}; d_target=c.take<int>(n); d_lp=c.take<float>(n);
}
void Readout::normed(const u16* streams,int n,u16* h,cudaStream_t st) { vf_final_readout(streams,read,norm,h,n,STREAMS,DIM,NORM_EPS,st); }
// The fast product picks CAND candidates, the exact re-check orders them: top and value are the exact ones. logprob comes from the fast product.
void Readout::score(const u16* streams,int n,const int* target,int* top,float* value,float* logprob,cudaStream_t st) {
    constexpr int CAND=64; const DenseWeight w=dense_weight(out); const VfRot rot=rot_of(out);
    vf::Carver c{work}; u16* h=c.take<u16>(size_t(BATCH)*DIM); const size_t sb=std::max({vf_head_scratch_bytes(BATCH,DIM),vf_head_recheck_scratch_bytes(BATCH,DIM,CAND),vf_topk_scratch_bytes(BATCH,CAND),vf_topk_whole_scratch_bytes(VF_TOP_WHOLE_ROWS)}); char* scratch=c.take<char>(sb);
    int *cand=c.take<int>(BATCH*CAND),*ids=c.take<int>(BATCH*CAND); float *fast=c.take<float>(BATCH*CAND),*exact=c.take<float>(BATCH*CAND),*err=c.take<float>(BATCH),*y=c.take<float>(size_t(BATCH)*VOCAB); if(c.at>work_size) vf::fail("read-out workspace");
    std::vector<int> hi(size_t(BATCH)*CAND); std::vector<float> hv(hi.size());
    for(int a=0;a<n;a+=BATCH) { const int m=std::min(BATCH,n-a); vf_final_readout(streams+size_t(a)*STREAMS*DIM,read,norm,h,m,STREAMS,DIM,NORM_EPS,st);
        const bool whole=whole_top()&&m<=VF_TOP_WHOLE_ROWS; whole_taken+=whole;
        if(!vf_head_logits(w,rot,h,m,y,scratch,sb,st)||!(whole ? vf_topk_whole : vf_topk)(y,m,VOCAB,VOCAB,CAND,cand,fast,scratch,sb,st)||!vf_head_recheck(w,rot,h,m,cand,fast,CAND,ids,exact,err,scratch,sb,st)) vf::fail("read-out refused its arguments");
        if(target) { VCK(cudaMemcpyAsync(d_target,target+a,m*4,cudaMemcpyHostToDevice,st)); target_logprob<<<m,256,0,st>>>(y,d_target,d_lp,VOCAB); VCK(cudaMemcpyAsync(logprob+a,d_lp,m*4,cudaMemcpyDeviceToHost,st)); }
        VCK(cudaMemcpyAsync(hi.data(),ids,size_t(m)*CAND*4,cudaMemcpyDeviceToHost,st)); VCK(cudaMemcpyAsync(hv.data(),exact,size_t(m)*CAND*4,cudaMemcpyDeviceToHost,st)); VCK(cudaStreamSynchronize(st)); VCK(cudaGetLastError());
        for(int i=0;i<m;++i) for(int k=0;k<TOP;++k) { top[size_t(a+i)*TOP+k]=hi[size_t(i)*CAND+k]; value[size_t(a+i)*TOP+k]=hv[size_t(i)*CAND+k]; } }
}
}
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
