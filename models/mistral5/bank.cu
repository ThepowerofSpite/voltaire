// Weights of the spine through the loader (tools/loader, m5-qwen), rotations through the dense kernels' factors, codebooks from kernels/expert.
#include "bank.hpp"
#include "../../tools/loader/loader.cuh"
#include "../../kernels/dense/dense.cuh"
#include <random>
#include <cstring>
namespace m5 {
namespace L=vf::loader;
template<class T> static T* upload(vf::Gpu& g,const std::vector<T>& v,const char* what) { T* p=reinterpret_cast<T*>(g.alloc(v.size()*sizeof(T),what)); VCK(cudaMemcpyAsync(p,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice,g.st)); g.sync(); return p; }
static std::vector<u16> read_u16(const std::string& path,size_t n) { std::vector<u16> v(n); FILE* f=fopen(path.c_str(),"rb"); if(!f||fread(v.data(),2,n,f)!=n||fgetc(f)!=EOF) vf::fail("not "+std::to_string(n)+" values: "+path); fclose(f); return v; }
struct Bank::Impl {
    std::vector<std::unique_ptr<L::SpineImage>> image; const u16 *lm8,*lm6; std::map<int,const u16*> rtr; std::map<int,const uint32_t*> pair;
    std::map<std::pair<int,uint32_t>,const int8_t*> sign; std::map<int,std::pair<Factors,const int8_t*>> factor;
};
Bank::Bank(vf::Gpu& g,const std::string& dir,const std::string& cb,const std::vector<int>& stages,int cut):p(new Impl),gpu(g) {
    g.use(); for(int s:stages) { p->image.emplace_back(new L::SpineImage(s,dir,8,cut)); g.bytes["spine"]+=p->image.back()->total(); }
    p->lm8=upload(g,read_u16(cb+"/7.bin",256),"tables"); p->lm6=upload(g,read_u16(cb+"/6.bin",64),"tables");
    const int rates[]={200,225,250,275,300};
    for(int i=0;i<5;++i) { const auto t=read_u16(cb+"/"+std::to_string(i)+".bin",4096); std::vector<uint32_t> q(16384); for(int k=0;k<16384;++k) q[k]=t[k>>2]|uint32_t(t[k&4095])<<16;
        p->rtr[rates[i]]=upload(g,t,"tables"); p->pair[rates[i]]=upload(g,q,"tables"); }
    for(std::size_t i=0;i<L::QUANT_MATRIX_COUNT;++i) {                     // rotations used by the matrices that are here
        const auto& m=L::QUANT_MATRICES[i]; bool here=false; for(auto& im:p->image) here|=im->lookup(std::string(m.name)+".codes")!=nullptr; if(!here) continue;
        const int n=m.cols; if(!p->factor.count(n)) { Factors f=make_factors(n); const int8_t* b=f.p_pow2 ? nullptr : upload(g,f.B,"tables"); p->factor[n]={f,b}; }
        auto& s=p->sign[{n,m.seed}]; if(s) continue;
        std::mt19937 r(m.seed); std::vector<int8_t> v(n); for(auto& x:v) { const uint32_t hi=r(); r(); x=(hi>>20)&1 ? 1 : -1; } s=upload(g,v,"tables");   // torch.rand(n,float64,manual_seed(seed))<0.5 -> -1
    }
}
Bank::~Bank() {}
char* Bank::raw(const std::string& n) const { for(auto& im:p->image) if(char* q=im->lookup(n)) return q; vf::fail("tensor not on this GPU: "+n); }
Packed Bank::packed(const std::string& name) const {
    for(std::size_t i=0;i<L::QUANT_MATRIX_COUNT;++i) { const auto& m=L::QUANT_MATRICES[i]; if(m.name!=name+".weight") continue;
        const auto& f=p->factor.at(m.cols); const int rate=int(m.rate); if(rate!=8&&rate!=6) vf::fail("rate of "+name);
        return Packed{reinterpret_cast<const uint8_t*>(raw(name+".weight.codes")),bf(name+".weight.scales"),rate==8 ? p->lm8 : p->lm6,p->sign.at({int(m.cols),m.seed}),f.second,f.first.H,f.first.P,f.first.p_pow2,int(m.rows),int(m.cols),rate}; }
    vf::fail("no compressed matrix "+name);
}
const u16* Bank::table(int r) const { return p->rtr.at(r); }
const uint32_t* Bank::pair_table(int r) const { return p->pair.at(r); }
size_t add_guests(vf::Stage& s,Bank& there,bool late,int cut) {
    vf::Gpu& g=there.gpu; cudaStream_t st; size_t n=0; s.late=late;
    for(int d:{0,1}) { VCK(cudaSetDevice(d)); const cudaError_t e=cudaDeviceEnablePeerAccess(1-d,0); if(e!=cudaErrorPeerAccessAlreadyEnabled) VCK(e); }   // the result is written straight into the home card's memory
    g.use(); VCK(cudaStreamCreateWithFlags(&st,cudaStreamNonBlocking)); s.guest_st=st; s.guest_dev=g.id;
    for(auto& b:s.blocks) if(auto* x=dynamic_cast<vf::ExpertOp*>(b.ffn.get()); x&&!stays_home(x->layer(),cut)) {
        b.guest.reset(new vf::Guest(g,st,s.gpu,make_guest(there,*x)));
        n=std::max(n,vf::Stage::up(b.guest->op->work_bytes(s.lim))); }
    return n;
}
void bind_guests(vf::Stage& s,vf::Gpu& there,size_t bytes) {
    char* work=there.alloc(bytes,"guests' scratch");
    for(auto& b:s.blocks) if(b.guest) { b.guest->op->bind(nullptr,work,s.lim); b.guest->op->write_to(dynamic_cast<vf::ExpertOp&>(*b.ffn).result()); }
}
const std::vector<ExpertFile>& expert_files() {
    static const std::vector<ExpertFile> v=[]{ std::vector<ExpertFile> o; for(std::size_t i=0;i<L::EXPERT_LAYER_COUNT;++i) { const auto& e=L::EXPERT_LAYERS[i]; o.push_back({e.layer,int(e.rate_bp100),int(e.n_records),size_t(e.record_bytes)}); } return o; }(); return v;
}
std::vector<uint8_t> read_expert_layer(const std::string& dir,int layer) {
    for(auto& e:expert_files()) if(e.layer==layer) {
        char name[64]; snprintf(name,sizeof name,"/experts_layer_%02d.vft",layer); const size_t n=e.record_bytes*e.records,T=8; std::vector<uint8_t> v(n); const int fd=L::open_ro(dir+name); if(fd<0) vf::fail("expert file");
        std::vector<std::thread> th; for(size_t t=0;t<T;++t) th.emplace_back([&,t]{ const size_t a=n*t/T,b=n*(t+1)/T; L::pread_exact(fd,v.data()+a,b-a,a); }); for(auto& t:th) t.join(); ::close(fd); return v; }
    vf::fail("layer "+std::to_string(layer)+" has no experts");
}
std::vector<vf::Block> make_blocks(Bank& b,int first,int last) {
    std::vector<vf::Block> v; const char* p=cfg::PATTERN;
    for(int i=0;i<cfg::LAYERS;++i) { if((p[i]!='M'&&p[i]!='*')||i<first||i>last) continue;
        vf::Block x; x.id=i; const char f=p[i+1]; x.name=(i<10 ? "0" : "")+std::to_string(i)+(p[i]=='M' ? " gdp" : " dsa")+(f=='E' ? "+experts" : f=='-' ? "+dense" : "");
        x.mixer.reset(p[i]=='M' ? make_gdp(b,i) : make_dsa(b,i)); if(f=='E') x.ffn.reset(make_moe(b,i)); else if(f=='-') x.ffn.reset(make_dense_ffn(b,i+1)); v.push_back(std::move(x)); }
    return v;
}
}
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
