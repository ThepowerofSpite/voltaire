#pragma once
// Opt-in diagnostics. Compare exact bytes across offline replays. Never use
// timings collected while enabled as a performance result. Hashes only.
#if defined(VF_STATE_PROOF) && defined(VF_TP)
namespace vfproof {
inline int level(){static int mode=vf::option("VF_STATE_PROOF",0);return mode;}
struct Hash {
    std::array<vf::Byte,32> sum{};
    std::size_t bytes=0;
    void add(const void* data,std::size_t size,cudaStream_t stream){
        constexpr size_t limit=8*1024*1024;
        static thread_local std::vector<vf::Byte> buf;
        if(!size)return;
        const auto* p=static_cast<const vf::Byte*>(data);
        vf::require(data!=nullptr,"null proof input");
        buf.resize(32+std::min(limit,size));
        while(size){
            const size_t n=std::min(limit,size);
            std::copy(sum.begin(),sum.end(),buf.data());
            vf::check(cudaMemcpyAsync(buf.data()+32,p,n,cudaMemcpyDeviceToHost,stream),"proof copy");
            vf::check(cudaStreamSynchronize(stream),"proof sync");
            vf::require(SHA256(buf.data(),32+n,sum.data())==sum.data(),"proof SHA256");
            bytes+=n;p+=n;size-=n;
        }
    }
    std::string text()const{
        std::string s;const char* digits="0123456789abcdef";
        for(auto b:sum){s+=digits[b>>4];s+=digits[b&15];}return s;
    }
};
inline thread_local Hash routes[2],scores[2],logits[2];
inline void restart(){
    for(int i=0;i<2;++i){routes[i]={};scores[i]={};logits[i]={};}
}
template<class T> void inspect(T& e,int rank,int batch,const char* phase){
    e.select();
    Hash states,history,carry,kv;
    states.add(e.states,e.rec_bytes,e.queue);
    history.add(e.ple_history,vfhc::history_floats(e.slots)*sizeof(float),e.queue);
    if(e.draft)carry.add(e.carry,size_t(e.slots)*8192*sizeof(float),e.queue);
    kv.add(e.qsa_pool,e.related_cache_bytes(10+e.draft),e.queue);
    fprintf(stderr,"proof phase=%s batch=%d rank=%d states=%s history=%s carry=%s kv=%s kv_bytes=%zu routes=%s score=%s logits=%s route_bytes=%zu logits_bytes=%zu\n",
        phase,batch,rank,states.text().c_str(),history.text().c_str(),carry.text().c_str(),kv.text().c_str(),kv.bytes,
        routes[rank].text().c_str(),scores[rank].text().c_str(),logits[rank].text().c_str(),routes[rank].bytes,logits[rank].bytes);
}
template<class T> void both(T& e,int batch,const char* phase){
    if(!level())return;
    e.sync();
    for(int r=1;r>=0;--r)inspect(*e.dev[r],r,batch,phase);
}
} // namespace vfproof
#endif
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
