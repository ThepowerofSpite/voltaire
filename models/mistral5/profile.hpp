#pragma once
// Built in only with PROFILE=1: every kernel and copy on both cards, from the start of serving to its end, added up by name into profile.csv.
// After Codex's activity.hpp for Qwen4. For one conversation and one written token this is the prompt reading. It slows the run a little: never time with it.
#include <cupti.h>
#include <cxxabi.h>
#include <algorithm>
#include <map>
#include <mutex>
#include <string>
#include <vector>
#include <cstdio>
#include <cstdlib>
namespace prof {
struct Rec { uint64_t a, b; int name; };
struct Sum { uint64_t n=0, ns=0, bytes=0; };
inline std::mutex lock; inline std::map<std::string,int> ids; inline std::vector<Rec> recs[2]; inline std::map<int,Sum> sums[2]; inline size_t dropped=0; inline uint64_t t0=0;
inline void ok(CUptiResult r) { if (r==CUPTI_SUCCESS) return; const char* s=""; cuptiGetResultString(r,&s); fprintf(stderr,"FAIL cupti %s\n",s); exit(17); }
inline void put(const std::string& n, unsigned dev, uint64_t a, uint64_t b, uint64_t bytes) {
    if (dev>1 || !a || b<a) { ++dropped; return; }
    const int id=ids.emplace(n,int(ids.size())).first->second;
    recs[dev].push_back({a,b,id}); Sum& s=sums[dev][id]; ++s.n; s.ns+=b-a; s.bytes+=bytes;
}
inline void CUPTIAPI request(uint8_t** p, size_t* n, size_t* most) { *n=8<<20; *most=0; if (posix_memalign((void**)p,8,*n)) abort(); }
inline void CUPTIAPI complete(CUcontext c, uint32_t s, uint8_t* p, size_t, size_t valid) {
    std::lock_guard<std::mutex> hold(lock); CUpti_Activity* r=nullptr;
    while (valid && cuptiActivityGetNextRecord(p,valid,&r)==CUPTI_SUCCESS) {
        if (r->kind==CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) { auto& k=*(CUpti_ActivityKernel9*)r; put(std::string(k.name?k.name:"kernel")+" #grid "+std::to_string(k.gridX)+"x"+std::to_string(k.gridY)+"x"+std::to_string(k.gridZ)+" block "+std::to_string(k.blockX*k.blockY*k.blockZ)+" shared "+std::to_string(k.staticSharedMemory+k.dynamicSharedMemory),k.deviceId,k.start,k.end,0); }
        else if (r->kind==CUPTI_ACTIVITY_KIND_MEMCPY) { auto& m=*(CUpti_ActivityMemcpy6*)r; put(m.copyKind==1?"COPY from host":m.copyKind==2?"COPY to host":"COPY other",m.deviceId,m.start,m.end,m.bytes); }
        else if (r->kind==CUPTI_ACTIVITY_KIND_MEMCPY2) { auto& m=*(CUpti_ActivityMemcpyPtoP4*)r; put("COPY card "+std::to_string(m.srcDeviceId)+" to "+std::to_string(m.dstDeviceId),m.deviceId,m.start,m.end,m.bytes); }
    }
    size_t d=0; cuptiActivityGetNumDroppedRecords(c,s,&d); dropped+=d; free(p);
}
inline const CUpti_ActivityKind kinds[]={CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL,CUPTI_ACTIVITY_KIND_MEMCPY,CUPTI_ACTIVITY_KIND_MEMCPY2};
inline void begin() { ok(cuptiActivityRegisterCallbacks(request,complete)); for (auto k:kinds) ok(cuptiActivityEnable(k)); ok(cuptiGetTimestamp(&t0)); }
inline void end(const char* path) {
    ok(cuptiActivityFlushAll(1)); for (auto k:kinds) ok(cuptiActivityDisable(k));
    std::lock_guard<std::mutex> hold(lock); std::vector<std::string> name(ids.size()); for (auto& i:ids) name[i.second]=i.first;
    FILE* f=fopen(path,"w"); if (!f) { fprintf(stderr,"FAIL %s\n",path); return; }
    fprintf(f,"card\tname\tcalls\tms\tMB\n"); uint64_t lo=~0ull, hi=0;
    for (auto& v:recs) for (auto& r:v) { lo=std::min(lo,r.a); hi=std::max(hi,r.b); }
    for (int g=0; g<2; ++g) {
        std::sort(recs[g].begin(),recs[g].end(),[](const Rec& x, const Rec& y){ return x.a<y.a; });
        uint64_t all=0, kern=0, copy=0, ea=lo, ek=lo, ec=lo;             // time covered by anything, by kernels, by copies
        auto cover=[](uint64_t& sum, uint64_t& end, const Rec& r){ if (r.b>end) { sum+=r.b-std::max(end,r.a); end=r.b; } };
        for (auto& r:recs[g]) { cover(all,ea,r); if (name[r.name].rfind("COPY",0)==0) cover(copy,ec,r); else cover(kern,ek,r); }
        fprintf(stderr,"profile card=%d span_ms=%.1f kernels_ms=%.1f copies_ms=%.1f copies_alone_ms=%.1f idle_ms=%.1f records=%zu dropped=%zu\n",
            g,(hi-lo)/1e6,kern/1e6,copy/1e6,(all-kern)/1e6,(hi-lo-all)/1e6,recs[g].size(),dropped);
        for (auto& s:sums[g]) { int bad=1; char* d=abi::__cxa_demangle(name[s.first].c_str(),nullptr,nullptr,&bad); std::string n=bad?name[s.first]:d; free(d);
            fprintf(f,"%d\t%s\t%llu\t%.3f\t%.1f\n",g,n.substr(0,150).c_str(),(unsigned long long)s.second.n,s.second.ns/1e6,s.second.bytes/1e6); }
    }
    fclose(f);
}
}
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
