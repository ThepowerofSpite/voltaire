#include "../../core/kv_vmm.hpp"
namespace m5 { extern vfkv::Pool* kv_cards; }
// TEMPORARY whole sparse-attention mixer until kernels/dsa (m5-dsa) delivers one: projections, FP8 key/value store, index, then
// m5-dsa's verified scoring, selection and attention kernels (dsa2.cu), tile by tile. Only the parts written here are mine:
// LayerNorm, FP8 packing, widening, and the order of the steps (arch.py DSA.forward, Indexer.forward).
#define DSA2_NO_MAIN
#include "../../kernels/dsa/dsa2.cu"
#include "../../kernels/dsa/select_wide.cuh"
#include <atomic>
#include "project.cuh"
#include "../../kernels/dsa/plain_together.cuh"
namespace m5 {
typedef uint8_t u8;
static_assert(cfg::INDEX_TOPK==TOPK&&cfg::INDEX_HEADS==IH&&cfg::INDEX_DIM==ID&&cfg::HEADS==AH&&cfg::HEAD_DIM==AD,"dsa2.cu is compiled for other sizes");
constexpr int D=cfg::DIM,S=cfg::STREAMS,TILE=512,UNIT=128;                 // TILE: queries per scoring step. UNIT: values sharing one FP8 scale
// F.layer_norm in FP32 with BF16 weight and bias, BF16 result. One block per row, 256 threads.
static __global__ void layer_norm(const u16* x,const u16* w,const u16* b,u16* y,int K,float eps) {
    __shared__ float r[256]; const int t=threadIdx.x; const u16* p=x+size_t(blockIdx.x)*K; float s=0;
    auto total=[&](float v) { r[t]=v; __syncthreads(); for(int d=128;d;d>>=1) { if(t<d) r[t]+=r[t+d]; __syncthreads(); } const float o=r[0]; __syncthreads(); return o; };
    for(int i=t;i<K;i+=256) s+=vf_bf16_to_f32(p[i]);
    const float mean=total(s)/K; s=0; for(int i=t;i<K;i+=256) { const float v=vf_bf16_to_f32(p[i])-mean; s+=v*v; }
    const float f=rsqrtf(total(s)/K+eps); for(int i=t;i<K;i+=256) y[size_t(blockIdx.x)*K+i]=vf_bf16_rne((vf_bf16_to_f32(p[i])-mean)*f*vf_bf16_to_f32(w[i])+vf_bf16_to_f32(b[i]));
}
// fp8_round(x,UNIT): E4M3 codes and one power-of-two scale per unit, and optionally the rounded values. One warp per unit.
static __device__ __forceinline__ void fp8_unit(const u16* x,int lane,u8* code,float* scale,float* value) {   // one unit, by one warp
    float v[UNIT/32],m=0;
#pragma unroll
    for(int i=0;i<UNIT/32;++i) { v[i]=vf_bf16_to_f32(x[i*32+lane]); m=fmaxf(m,fabsf(v[i])); }
#pragma unroll
    for(int d=16;d;d>>=1) m=fmaxf(m,__shfl_xor_sync(~0u,m,d));
    float s=__uint_as_float((__float_as_uint(m/448.0f)+0x7fffffu)&0x7f800000u);
    if(s==0) s=1;
    if(!lane&&scale) *scale=s;
#pragma unroll
    for(int i=0;i<UNIT/32;++i) {
        const float z=v[i]/s,a=fminf(fabsf(z),448.0f);
        unsigned c;
        if(a<0.015625f) c=unsigned(rintf(a*512.0f)); else { const unsigned b=__float_as_uint(a); c=((b+0x7ffffu+((b>>20)&1))>>20)-(120u<<3); }   // nearest even in both ranges
        c|=(__float_as_uint(z)>>24)&0x80;
        if(code) code[i*32+lane]=u8(c);
        if(value) value[i*32+lane]=fp8_value(c)*s;
    }
}
static __global__ void fp8_pack(const u16* x,u8* code,float* scale,float* value,int units) {
    const int lane=threadIdx.x&31,u=blockIdx.x*(blockDim.x/32)+(threadIdx.x>>5);
    if(u>=units) return;
    const size_t at=size_t(u)*UNIT;
    fp8_unit(x+at,lane,code ? code+at : nullptr,scale ? scale+u : nullptr,value ? value+at : nullptr);
}
static __global__ void widen(const u16* x,float* y,size_t n) { for(size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=size_t(gridDim.x)*blockDim.x) y[i]=vf_bf16_to_f32(x[i]); }
static __global__ void narrow(const float* x,u16* y,size_t n) { for(size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=size_t(gridDim.x)*blockDim.x) y[i]=vf_bf16_rne(x[i]); }
static unsigned blocks_for(size_t n) { return unsigned(std::min<size_t>((n+255)/256,4096)); }
struct Store { u8 *ik,*kb,*vb; float *is,*ks,*vs; };                       // one conversation's index keys, keys and values
// Where the conversations live, for kernels that serve a batch of them (decode): one entry per conversation, in device memory. Fixed after bind().
struct Places { u8 **ik,**kb,**vb; float **is,**ks,**vs; };
// One decode step or pass of T tokens per conversation: the new keys, index keys and values go into each conversation's own store. One block per token, one warp per unit of 128 values.
// Rejected tokens need no care: no later token sees a key beyond its own position, and the right tokens are written over them.
constexpr int BATCH_ROWS=64,BATCH_T=64;                                    // most tokens over all conversations, and per conversation, in one batched step; others go conversation by conversation
#ifndef BATCH_FROM
#define BATCH_FROM 1                                                       // fewest tokens for the batched step
#endif
static __global__ void append(const u16* ik,const u16* k,const u16* v,Places p,const int* at,int T,int* count,float* gaps) {
    static_assert(ID==UNIT&&AD%UNIT==0);
    constexpr int U=AD/UNIT;
    const int b=blockIdx.x,t=blockIdx.y,row=b*T+t,lane=threadIdx.x&31,warp=threadIdx.x>>5,u=(warp-1)%U,pos=at[b]+t;
    if(threadIdx.x==0) {
        gaps[row]=0;                                                       // a gap of 0: score every key exactly
        if(t==0) count[b]=pos+T;
    }
    if(warp==0) { fp8_unit(ik+size_t(row)*ID,lane,p.ik[b]+size_t(pos)*ID,p.is[b]+pos,nullptr); return; }
    const size_t to=size_t(pos)*AD+u*UNIT,from=size_t(row)*AD+u*UNIT;
    if(warp<=U) fp8_unit(k+from,lane,p.kb[b]+to,p.ks[b]+size_t(pos)*U+u,nullptr);
    else fp8_unit(v+from,lane,p.vb[b]+to,p.vs[b]+size_t(pos)*U+u,nullptr);
}
constexpr int FINE_ROWS=32;                                               // up to so many rows p*v runs in 16 blocks a row instead of 4. Same bits
constexpr int SCORE_TILE=256;                                              // keys per scoring block of a batched step
static std::atomic<size_t> wide_taken{0};
size_t wide_selections() { return wide_taken; }
bool projections_together() { return plain_together_value(); }
size_t projection_blocks() { return plain_together_taken; }
int select_from() { static const int from=[] { const char* s=getenv("VF_SELECT_FROM"); return s&&*s ? atoi(s) : SELECT_FROM; }(); return from; }
struct Dsa : vf::Op {
    vf::Gpu& gpu; Places places{}; int *chosen=nullptr,*counts=nullptr;                    // chosen [conversations][TOPK]: the keys the latest token of each conversation selected
    const u16 *read,*norm,*write,*keep,*wk,*wv,*iwk,*iwq,*iww,*kn,*kb,*qn,*qb; Packed wq,wo; vf::Limits lim{}; char* state=nullptr; size_t stride=0;
    u16 *mix,*x,*bq,*bk,*bv,*ik,*ikn,*xn,*iqb,*iwb,*att,*upd; float *aq,*iq,*iw,*out,*zs; __half* z; OptWorkspace o; size_t score_words=0;
    Dsa(Bank& b,int i):gpu(b.gpu) {
        const std::string p="layers."+std::to_string(i)+".",q=p+"attention.",c=p+"attention_connection.",n=q+"indexer.";
        read=b.bf(c+"reader.read_logit"); norm=b.bf(p+"attention_norm.weight"); write=b.bf(c+"writer.write_logit"); keep=b.bf(c+"writer.discount.retention_logit");
        wq=b.packed(q+"wq"); wo=b.packed(q+"wo"); wk=b.bf(q+"wk.weight"); wv=b.bf(q+"wv.weight"); iwk=b.bf(n+"wk.weight"); iwq=b.bf(n+"wq_b.weight"); iww=b.bf(n+"weights_proj.weight");
        kn=b.bf(n+"k_norm.weight"); kb=b.bf(n+"k_norm.bias"); qn=b.bf(n+"q_input_norm.weight"); qb=b.bf(n+"q_input_norm.bias");
    }
    static size_t lay(Store& s,size_t cap,char* base) {
        vf::Carver c{base}; s.ik=c.take<u8>(cap*ID); s.kb=c.take<u8>(cap*AD); s.vb=c.take<u8>(cap*AD); s.is=c.take<float>(cap); s.ks=c.take<float>(cap*(AD/UNIT)); s.vs=c.take<float>(cap*(AD/UNIT)); return (c.at+255)&~size_t(255);
    }
    size_t state_bytes(const vf::Limits& l) const override { return l.convs*size_t(TOPK)*4; }
    size_t layout(const vf::Limits& l,char* base) {
        const size_t n=l.rows,t=(std::min(l.rows,TILE)+63)/64*64; static_assert(BATCH_ROWS<=64,"scratch is sized for at least 64 rows"); vf::Carver c{base};
        mix=c.take<u16>(n*D); x=c.take<u16>(n*D); bq=c.take<u16>(n*AH*AD); bk=c.take<u16>(n*AD); bv=c.take<u16>(n*AD); ik=c.take<u16>(n*ID); ikn=c.take<u16>(n*ID);
        xn=c.take<u16>(n*D); iqb=c.take<u16>(n*IH*ID); iwb=c.take<u16>(n*IH); att=c.take<u16>(n*AH*AD); upd=c.take<u16>(n*D);
        aq=c.take<float>(n*AH*AD); iq=c.take<float>(n*IH*ID); iw=c.take<float>(n*IH); out=c.take<float>(n*AH*AD); z=c.take<__half>(n*std::max(D,AH*AD)); zs=c.take<float>(n);
        score_words=t*l.capacity; o.base.scores=c.take<float>(score_words); o.base.ids=c.take<int>(t*TOPK); o.logits=c.take<float>(t*AH*TOPK); o.probs=c.take<__half>(t*AH*TOPK);
        o.q_half=c.take<__half>(t*IH*ID); o.q_half_count=t*IH*ID; o.gaps=c.take<float>(t); o.corrected=c.take<int>(t); return c.at;
    }
    size_t work_bytes(const vf::Limits& l) const override { return const_cast<Dsa*>(this)->layout(l,nullptr); }
    void bind(char* s,char* w,const vf::Limits& l) override { Store t; lim=l; stride=lay(t,l.capacity,nullptr); layout(l,w); chosen=reinterpret_cast<int*>(s);
        auto& pool=m5::kv_cards[gpu.id];
        state=s=pool.reserve(gpu.id,size_t(l.convs)*stride);
        for(int i=0;i<l.convs;i++) {
            lay(t,l.capacity,state+size_t(i)*stride);
            auto part=[&](void* p,size_t width){pool.span(i,p,size_t(l.capacity)*width,width);};
            part(t.ik,ID); part(t.kb,AD); part(t.vb,AD);
            part(t.is,4); part(t.ks,4*(AD/UNIT)); part(t.vs,4*(AD/UNIT));
        }
        const size_t n=l.convs; vf::Carver c{gpu.alloc(8*(n*8+256),"attention tables")}; std::vector<void*> h(n);
        auto table=[&](auto Store::*part) { for(size_t i=0;i<n;++i) { lay(t,l.capacity,s+i*stride); h[i]=t.*part; } void** d=c.take<void*>(n); VCK(cudaMemcpy(d,h.data(),n*8,cudaMemcpyHostToDevice)); return d; };
        places.ik=reinterpret_cast<u8**>(table(&Store::ik)); places.kb=reinterpret_cast<u8**>(table(&Store::kb)); places.vb=reinterpret_cast<u8**>(table(&Store::vb));
        places.is=reinterpret_cast<float**>(table(&Store::is)); places.ks=reinterpret_cast<float**>(table(&Store::ks)); places.vs=reinterpret_cast<float**>(table(&Store::vs)); counts=c.take<int>(n); }
    std::vector<char> saved(int conv,int tokens,int,cudaStream_t st) override {   // tokens covers those of the last pass that stay
        Store k; lay(k,lim.capacity,state+conv*stride); const size_t n=tokens,u=AD/UNIT; std::vector<char> v;
        auto add=[&](const void* p,size_t bytes) { const size_t at=v.size(); v.resize(at+bytes); VCK(cudaMemcpyAsync(v.data()+at,p,bytes,cudaMemcpyDeviceToHost,st)); VCK(cudaStreamSynchronize(st)); };
        add(k.ik,n*ID); add(k.kb,n*AD); add(k.vb,n*AD); add(k.is,n*4); add(k.ks,n*u*4); add(k.vs,n*u*4);
        return v;
    }
    size_t tail_bytes() const override { return size_t(TOPK)*4; } size_t body_bytes() const override { return stride; }
    void tail(int conv,char* h,bool out,int,cudaStream_t st) override { char* card=reinterpret_cast<char*>(chosen+size_t(conv)*TOPK); VCK(out ? cudaMemcpyAsync(h,card,size_t(TOPK)*4,cudaMemcpyDeviceToHost,st) : cudaMemcpyAsync(card,h,size_t(TOPK)*4,cudaMemcpyHostToDevice,st)); }
    void body(int conv,int from,int to,char* host,bool out,cudaStream_t st) override {
        Store a,h; lay(a,lim.capacity,state+conv*stride); lay(h,lim.capacity,host); const size_t f=from,n=to-from,u=AD/UNIT;
        auto copy=[&](void* card,void* mem,size_t each) { char *c=static_cast<char*>(card)+f*each,*m=static_cast<char*>(mem)+f*each; VCK(out ? cudaMemcpyAsync(m,c,n*each,cudaMemcpyDeviceToHost,st) : cudaMemcpyAsync(c,m,n*each,cudaMemcpyHostToDevice,st)); };
        copy(a.ik,h.ik,ID); copy(a.kb,h.kb,AD); copy(a.vb,h.vb,AD); copy(a.is,h.is,4); copy(a.ks,h.ks,u*4); copy(a.vs,h.vs,u*4); }
    void move(int from,int to,int tokens,cudaStream_t st) override {
        Store a,b; lay(a,lim.capacity,state+from*stride); lay(b,lim.capacity,state+to*stride); const size_t n=tokens,u=AD/UNIT;
        auto copy=[&](void* d,const void* s,size_t bytes) { VCK(cudaMemcpyAsync(d,s,bytes,cudaMemcpyDeviceToDevice,st)); };
        copy(b.ik,a.ik,n*ID); copy(b.kb,a.kb,n*AD); copy(b.vb,a.vb,n*AD); copy(b.is,a.is,n*4); copy(b.ks,a.ks,n*u*4); copy(b.vs,a.vs,n*u*4); copy(chosen+size_t(to)*TOPK,chosen+size_t(from)*TOPK,size_t(TOPK)*4); }
    void pack(const u16* v,u8* code,float* scale,float* value,size_t units,cudaStream_t st) { fp8_pack<<<unsigned((units+7)/8),256,0,st>>>(v,code,scale,value,int(units)); }
    // T tokens for each of s.B conversations in one set of launches: the kernels of dsa2.cu with a batch, on tables of pointers. Every key is scored exactly, so the ids are those of
    // the one by one path, which scores only the rows with a narrow cut exactly. Conversations of at most TOPK tokens take every key, as there.
    void step(const vf::Step& s,bool search,cudaStream_t st) {
        const int f=s.first;
        const Places q{places.ik+f,places.kb+f,places.vb+f,places.is+f,places.ks+f,places.vs+f};
        append<<<dim3(s.B,s.T),32*(1+2*(AD/UNIT)),0,st>>>(ikn,bk,bv,q,s.d_pos,s.T,counts+f,o.gaps);
        OptWorkspace k=o;
        auto& w=k.base;
        w.T=s.T;
        w.n=lim.capacity;                                                  // rows of scores are this long; each conversation ends at its own count
        w.start=0;
        w.batch=s.B;
        w.starts=s.d_pos;
        w.counts=counts+f;
        w.ik_ptrs=q.ik;
        w.is_ptrs=q.is;
        w.kb_ptrs=q.kb;
        w.ks_ptrs=q.ks;
        w.vb_ptrs=q.vb;
        w.vs_ptrs=q.vs;
        w.iq=iq;
        w.weights=iw;
        w.aq=aq;
        w.out=out;
        int longest=0;
        for(int b=0;b<s.B;++b) longest=std::max(longest,s.pos[b]+s.T);
        // The scores are sized for a prefill tile; the rows a step leaves free are the scratch of the whole-card selection.
        const size_t used=size_t(s.rows())*w.n;
        const bool fits=w.n<=wide::TILES*wide::TILE&&used+select_wide_words(s.rows(),w.n)<=score_words;
        const bool use_wide=search&&longest>=select_from()&&fits;
        bool fused_groups=false;
        if(search) {
            unsigned* best_out=use_wide ? reinterpret_cast<unsigned*>(w.scores+used) : nullptr;
            if(launch_decode_score_wide(w,TOPK,INDEX_SCALE,best_out,longest,st)) fused_groups=use_wide;
            else launch_decode_score<IH,ID,MistralFP8Format>(k,TOPK,INDEX_SCALE,st,SCORE_TILE,longest);
        }
        if(use_wide) { launch_select_wide(w,w.scores+used,longest,st,fused_groups); ++wide_taken; }
        else launch_select_parallel(w,st,nullptr,nullptr,nullptr,nullptr,nullptr,w.counts);
        launch_attention_hmma(k,st,s.rows()<=FINE_ROWS);                   // needs w.counts and the pointer tables
        VCK(cudaGetLastError());
        VCK(cudaMemcpy2DAsync(chosen+size_t(f)*TOPK,size_t(TOPK)*4,w.ids+size_t(s.T-1)*TOPK,size_t(s.T)*TOPK*4,size_t(TOPK)*4,s.B,cudaMemcpyDeviceToDevice,st));   // of each conversation's last token
    }
    void run(const vf::Step& s,cudaStream_t st) override {
        const int n=s.rows(); u16* x3=bf16_streams(s); vf_residual_read(x3,read,mix,n,S,D,st); vf_rms_norm(mix,norm,x,n,D,cfg::NORM_EPS,st);
        project(wq,x,n,z,zs,bq,false,st); widen<<<blocks_for(size_t(n)*AH*AD),256,0,st>>>(bq,aq,size_t(n)*AH*AD);
        bool search=false; for(int b=0;b<s.B;++b) { if(s.pos[b]+s.T>lim.capacity) vf::fail("conversation longer than its key store"); search|=s.pos[b]+s.T>TOPK; }
        const bool together=plain_together_takes(n,D); if(search) layer_norm<<<n,256,0,st>>>(x,qn,qb,xn,D,cfg::INDEX_EPS);
        if(together) plain_together({{{x,wk,bk,AD},{x,wv,bv,AD},{x,iwk,ik,ID},{xn,iwq,iqb,search ? IH*ID : 0},{x,iww,iwb,search ? IH : 0}}},n,D,st);
        else { vf_bf16_linear(x,wk,bk,n,AD,D,st); vf_bf16_linear(x,wv,bv,n,AD,D,st); vf_bf16_linear(x,iwk,ik,n,ID,D,st); }
        layer_norm<<<n,256,0,st>>>(ik,kn,kb,ikn,ID,cfg::INDEX_EPS);
        if(search) {
            if(!together) { vf_bf16_linear(xn,iwq,iqb,n,IH*ID,D,st); vf_bf16_linear(x,iww,iwb,n,IH,D,st); }
            pack(iqb,nullptr,nullptr,iq,size_t(n)*IH*ID/UNIT,st); widen<<<blocks_for(size_t(n)*IH),256,0,st>>>(iwb,iw,size_t(n)*IH);
        }
        if(s.d_pos&&(s.T==1||s.keep)&&s.T<=BATCH_T&&n>=BATCH_FROM&&n<=BATCH_ROWS) step(s,search,st);   // a short prefill chunk is no pass: it takes the tiles
        else for(int b=0;b<s.B;++b) {
            const size_t row=size_t(b)*s.T,p=s.pos[b]; Store k; lay(k,lim.capacity,state+(s.first+b)*stride);
            pack(ikn+row*ID,k.ik+p*ID,k.is+p,nullptr,size_t(s.T)*ID/UNIT,st);
            pack(bk+row*AD,k.kb+p*AD,k.ks+p*(AD/UNIT),nullptr,size_t(s.T)*AD/UNIT,st); pack(bv+row*AD,k.vb+p*AD,k.vs+p*(AD/UNIT),nullptr,size_t(s.T)*AD/UNIT,st);
            for(int a=0;a<s.T;a+=TILE) {                                   // the last key a tile may see is its own last token
                const int t=std::min(TILE,s.T-a); auto& w=o.base; w.T=t; w.start=int(p)+a; w.n=w.start+t; w.batch=1; w.starts=nullptr;
                w.iq=iq+(row+a)*IH*ID; w.weights=iw+(row+a)*IH; w.aq=aq+(row+a)*AH*AD; w.out=out+(row+a)*AH*AD; w.ik=k.ik; w.is=k.is; w.kb=k.kb; w.ks=k.ks; w.vb=k.vb; w.vs=k.vs;
                if(w.n<=TOPK) { launch_select_parallel(w,st); launch_attention_hmma(o,st); }   // every earlier token, no scores needed
                else launch_stage(o,::Stage::FullDense,st);
                VCK(cudaGetLastError());
                if(a+t==s.T) VCK(cudaMemcpyAsync(chosen+size_t(s.first+b)*TOPK,w.ids+size_t(t-1)*TOPK,size_t(TOPK)*4,cudaMemcpyDeviceToDevice,st));
            }
        }
        narrow<<<blocks_for(size_t(n)*AH*AD),256,0,st>>>(out,att,size_t(n)*AH*AD); project(wo,att,n,z,zs,upd,false,st);
        vf_residual_write(x3,upd,write,keep,cfg::MAX_FORGET,x3,n,S,D,st);
    }
};
vf::Op* make_dsa(Bank& b,int i) { return new Dsa(b,i); }
}
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
