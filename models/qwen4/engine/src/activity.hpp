#pragma once
// Optional process-local CUDA activity trace. Use short profiling runs only.
// Export aggregate times, never kernel arguments, trace IDs or host addresses.
#ifdef VF_CUPTI
#include <cupti.h>
#include <mutex>
#include <map>
#include <cxxabi.h>
#include <tuple>
#include <set>
namespace events {
using Key=tuple<string,uint32_t,uint32_t,uint32_t,uint32_t,uint32_t,uint32_t>;
struct Event {uint64_t a,b;uint32_t dev,id;};
struct Total {uint64_t count=0,duration=0;};
static mutex lock;
static map<Key,uint32_t> keys;
static vector<Event> got;
static uint64_t t0=0,t1=0,t2=0,t3=0;
static size_t dropped=0;
static bool enabled;
static void ok(CUptiResult rc){
    if(rc==CUPTI_SUCCESS)return;
    const char* result=nullptr;cuptiGetResultString(rc,&result);
    fprintf(stderr,"CUPTI activity error %d %s\n",int(rc),result?result:"unspecified");exit(17);
}
static void CUPTIAPI request(uint8_t** buf,size_t* n,size_t* cap){
    *n=8<<20;*cap=0;*buf=(uint8_t*)malloc(*n);
    if(!*buf)abort();
}
static void put(uint64_t a,uint64_t b,uint32_t dev,Key key){
    if(!a||b<a||got.size()>=3000000){dropped++;return;}
    auto it=keys.emplace(std::move(key),uint32_t(keys.size()));
    got.push_back({a,b,dev,it.first->second});
}
static void CUPTIAPI complete(CUcontext ctx,uint32_t stream,uint8_t* buf,size_t n,size_t valid){
    (void)n;
    {
        lock_guard<mutex> lk(lock);
        CUpti_Activity* rec=nullptr;
        while(valid){
            auto ret=cuptiActivityGetNextRecord(buf,valid,&rec);
            if(ret==CUPTI_ERROR_MAX_LIMIT_REACHED)break;
            ok(ret);
            if(rec->kind==CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL||rec->kind==CUPTI_ACTIVITY_KIND_KERNEL){
                auto& k=*(CUpti_ActivityKernel9*)rec;
                put(k.start,k.end,k.deviceId,{k.name?k.name:"kernel",uint32_t(k.gridX),uint32_t(k.gridY),uint32_t(k.gridZ),uint32_t(k.blockX),uint32_t(k.blockY),uint32_t(k.blockZ)});
            }else if(rec->kind==CUPTI_ACTIVITY_KIND_MEMCPY){
                auto& v=*(CUpti_ActivityMemcpy6*)rec;
                put(v.start,v.end,v.deviceId,{"copy"+to_string(int(v.copyKind)),uint32_t(min<uint64_t>(uint64_t(v.bytes),UINT32_MAX)),0,0,0,0,0});
            }
        }
        size_t d=0;ok(cuptiActivityGetNumDroppedRecords(ctx,stream,&d));dropped+=d;
    }
    free(buf);
}
static void init(){
    enabled=setting("VF_PROFILE",0);
    if(!enabled)return;
    ok(cuptiActivityRegisterCallbacks(request,complete));
    ok(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));
    ok(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_MEMCPY));
}
static void mark(int i){
    if(!enabled)return;
    ok(cuptiGetTimestamp(i==0?&t0:i==1?&t1:i==2?&t2:&t3));
}
static void report(int run){
    if(!enabled)return;
    ok(cuptiActivityFlushAll(0));
    lock_guard<mutex> lk(lock);
    need(t0&&t0<t1&&t1<t2&&t2<t3,"profile requires more than VF_SKIP rounds");
    vector<Key> bank(keys.size());
    for(auto& it:keys)bank[it.second]=it.first;
    sort(got.begin(),got.end(),[](auto& a,auto& b){return a.a<b.a;});
    ofstream out(string(getenv("VF_PROFOUT")?getenv("VF_PROFOUT"):"profile")+to_string(run)+".csv");
    out<<"stage,rank,op,gx,gy,gz,bx,by,bz,calls,duration_ns,wall_ns,busy_ns,dropped\n";
    for(int stage=0;stage<=1;stage++){
        uint64_t lo=stage?t2:t0,hi=stage?t3:t1;
        map<pair<int,uint32_t>,Total> totals;
        map<int,uint64_t> until,busy;
        for(auto& e:got)if(e.a>=lo&&e.b<=hi){
            auto& z=totals[{int(e.dev),e.id}];z.count++;z.duration+=e.b-e.a;
            if(e.b>until[e.dev]){busy[e.dev]+=e.b-max(until[e.dev],e.a);until[e.dev]=e.b;}
        }
        for(auto& it:totals){
            int dev=it.first.first;
            auto [name,gx,gy,gz,bx,by,bz]=bank[it.first.second];
            int valid=-1;char* dec=abi::__cxa_demangle(name.c_str(),nullptr,nullptr,&valid);
            if(valid==0&&dec)name=dec;
            free(dec);
            name=name.substr(0,name.find('('));replace(name.begin(),name.end(),',','|');
            out<<(stage?"decode":"pp")<<','<<dev<<','<<name<<','<<gx<<','<<gy<<','<<gz<<','<<bx<<','<<by<<','<<bz<<','
               <<it.second.count<<','<<it.second.duration<<','<<hi-lo<<','<<busy[dev]<<','<<dropped<<'\n';
        }
        fprintf(stderr,"profile stage=%d elapsed_us=%lu dropped=%zu keys=%zu\n",stage,(hi-lo)/1000,dropped,totals.size());
    }
    need(out.good(),"profile write");got.clear();dropped=0;t0=t1=t2=t3=0;
}
static void finish(){
    if(!enabled)return;
    ok(cuptiActivityDisable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));
    ok(cuptiActivityDisable(CUPTI_ACTIVITY_KIND_MEMCPY));ok(cuptiActivityFlushAll(0));
}
}
#else
namespace events {
static inline void init(){}
static inline void mark(int){}
static inline void report(int){}
static inline void finish(){}
}
#endif
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
