#pragma once
#include "kv_pages.hpp"
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <string>
#include <utility>

namespace vfkv {
inline void check(CUresult r, const char* action) {
    if (r == CUDA_SUCCESS) return;
    const char* message=nullptr;
    cuGetErrorString(r,&message);
    std::string err=std::string("[kv] ")+action+": "+(message ? message : "CUDA driver failure");
    std::fprintf(stderr,"%s\n",err.c_str());
    throw std::runtime_error(err);
}
inline void runtime(cudaError_t r) {
    if (r != cudaSuccess) {
        std::string err=std::string("[kv] CUDA: ")+cudaGetErrorString(r);
        std::fprintf(stderr,"%s\n",err.c_str());
        throw std::runtime_error(err);
    }
}
struct Select {
    int previous=-1;
    explicit Select(int d) { runtime(cudaGetDevice(&previous)); if(d!=previous) runtime(cudaSetDevice(d)); }
    ~Select() noexcept { if(previous>=0) cudaSetDevice(previous); }
};

// One per rank. The whole virtual range remains stable across graph replay.
// Only turns admitted by the server use host spill. No GPU work may race an unmap.
class Pool {
    struct Region {
        Plan plan;
        CUdeviceptr base;
        std::vector<unsigned char> backing;  // 0 unmapped, 1 VRAM, 2 pinned system memory
    };
    int device=-1;
    size_t page=0, resident=0, on_host=0;
    CUmemAllocationProp gpu{},host{};
    CUmemAccessDesc access{};
    std::vector<Region> regions;
    int demand[lanes]{};
    void init(int d) {
        CUmemAllocationProp gprop{},hprop{};
        CUmemAccessDesc acc{};
        gprop.type=CU_MEM_ALLOCATION_TYPE_PINNED;
        gprop.location.type=CU_MEM_LOCATION_TYPE_DEVICE;
        gprop.location.id=d;
        hprop.type=CU_MEM_ALLOCATION_TYPE_PINNED;
        hprop.location.type=CU_MEM_LOCATION_TYPE_HOST_NUMA;
        int numa_id=0;
        if(cuDeviceGetAttribute(&numa_id,CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID,d)!=CUDA_SUCCESS || numa_id<0) numa_id=0;
        hprop.location.id=numa_id;
        acc.location=gprop.location;
        acc.flags=CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        size_t a=0,b=0;
        check(cuMemGetAllocationGranularity(&a,&gprop,CU_MEM_ALLOC_GRANULARITY_MINIMUM),"GPU granularity");
        check(cuMemGetAllocationGranularity(&b,&hprop,CU_MEM_ALLOC_GRANULARITY_MINIMUM),"RAM granularity");
        size_t p=std::lcm(a,b);
        if (!p || p>(16u<<20)) throw std::runtime_error("Unsupported KV page granularity");
        gpu=gprop; host=hprop; access=acc; page=p; device=d;
        std::fprintf(stderr,"[kv] card=%d page=%zu numa=%d\n",d,page,numa_id);
    }
    void map(Region& r, size_t i, bool spill) {
        CUmemGenericAllocationHandle handle{};
        CUresult result=cuMemCreate(&handle,page,spill ? &host : &gpu,0);
        if (!spill && result==CUDA_ERROR_OUT_OF_MEMORY) {
            spill=true;
            result=cuMemCreate(&handle,page,&host,0);
        }
        check(result,"allocating KV");
        auto address=r.base+i*page;
        CUresult mr=cuMemMap(address,page,0,handle,0);
        if (mr!=CUDA_SUCCESS) {
            cuMemRelease(handle);
            check(mr,"mapping KV");
        }
        CUresult rr=cuMemRelease(handle);
        if (rr!=CUDA_SUCCESS) {
            cuMemUnmap(address,page);
            check(rr,"releasing allocation handle");
        }
        CUresult ar=cuMemSetAccess(address,page,&access,1);
        if (ar!=CUDA_SUCCESS) {
            cuMemUnmap(address,page);
            check(ar,"granting KV access");
        }
        CUresult zr=cuMemsetD8Async(address,0,page,nullptr);
        if (zr!=CUDA_SUCCESS) {
            cuMemUnmap(address,page);
            check(zr,"zeroing KV");
        }
        r.backing[i]=spill ? 2 : 1;
        (spill ? on_host : resident)+=page;
    }
    void drop(Region& r,size_t i) {
        check(cuMemUnmap(r.base+i*page,page),"unmapping KV");
        (r.backing[i]==2 ? on_host : resident)-=page;
        r.backing[i]=0;
    }
public:
    Pool()=default;
    Pool(const Pool&)=delete;
    Pool& operator=(const Pool&)=delete;
    ~Pool() noexcept {
        if(regions.empty() || device<0) return;
        int prev=-1;
        if(cudaGetDevice(&prev)==cudaSuccess && prev!=device) cudaSetDevice(device);
        cudaDeviceSynchronize();
        for(auto& r:regions) {
            for(size_t i=0;i<r.backing.size();i++) if(r.backing[i]) {
                cuMemUnmap(r.base+i*page,page);
                (r.backing[i]==2 ? on_host : resident)-=page;
                r.backing[i]=0;
            }
            cuMemAddressFree(r.base,r.backing.size()*page);
        }
        if(prev>=0 && prev!=device) cudaSetDevice(prev);
    }
    char* reserve(int d,size_t bytes) {
        Select select(d);
        if(device<0) init(d);
        if(device!=d || !bytes) throw std::runtime_error("Invalid KV reservation");
        size_t count=(bytes+page-1)/page;
        CUdeviceptr base=0;
        check(cuMemAddressReserve(&base,count*page,page,0,0),"reserving KV range");
        regions.push_back({{bytes,page,{}},base,std::vector<unsigned char>(count)});
        return reinterpret_cast<char*>(base);
    }
    void span(int slot, const void* ptr, size_t bytes, size_t unit=0, int group=1) {
        const auto address=reinterpret_cast<CUdeviceptr>(ptr);
        for(auto& r:regions) if(address>=r.base && address-r.base<r.plan.size) {
            r.plan.add(slot,address-r.base,bytes,unit,group);
            return;
        }
        throw std::out_of_range("KV pointer outside reserved range");
    }
    int size(int slot) const {
        if(slot<0 || slot>=lanes) throw std::out_of_range("Invalid KV slot");
        return demand[slot];
    }
    size_t physical() const {return resident+on_host;}
    // Predict the union before allocating, including pages shared by lanes.
    size_t projected(int slot,int tokens) const {
        if(slot<0 || slot>=lanes || tokens<0) throw std::out_of_range("Invalid KV projection");
        int next[lanes];
        std::copy_n(demand,lanes,next);
        next[slot]=tokens;
        size_t bytes=0;
        for(const auto& r:regions) {
            const auto mask=r.plan.pages(next);
            bytes+=page*std::count(mask.begin(),mask.end(),1);
        }
        return bytes;
    }
    // Calling code drains any worker threads which can still enqueue kernels.
    void resize(int slot,int tokens,bool initial=false) {
        if(slot<0 || slot>=lanes || tokens<0) throw std::out_of_range("Invalid KV resize");
        if(!initial && tokens==demand[slot]) return;
        Select select(device);
        runtime(cudaDeviceSynchronize());
        const int prev_demand=demand[slot];
        demand[slot]=tokens;
        size_t free=0,total=0;
        runtime(cudaMemGetInfo(&free,&total));
        constexpr size_t safety=192u<<20;
        std::vector<std::pair<size_t,size_t>> added;
        try {
            for(size_t ri=0;ri<regions.size();++ri) {
                auto& r=regions[ri];
                auto mask=r.plan.pages(demand);
                for(size_t i=0;i<mask.size();i++) {
                    if(mask[i] && !r.backing[i]) {
                        const bool want_spill=free<safety+page;
                        map(r,i,want_spill);
                        added.push_back({ri,i});
                        if (r.backing[i]==1) free-=page;
                        else if (!want_spill) free=0;
                    } else if(!mask[i] && r.backing[i]) drop(r,i);
                }
            }
            runtime(cudaDeviceSynchronize());
        } catch(...) {
            cudaDeviceSynchronize();
            for(auto it=added.rbegin();it!=added.rend();++it) {
                auto& r=regions[it->first];
                if(r.backing[it->second]) {
                    cuMemUnmap(r.base+it->second*page,page);
                    (r.backing[it->second]==2 ? on_host : resident)-=page;
                    r.backing[it->second]=0;
                }
            }
            demand[slot]=prev_demand;
            cudaDeviceSynchronize();
            throw;
        }
        std::fprintf(stderr,"[kv] card=%d slot=%d positions=%d gpu=%zu host=%zu\n",device,slot,tokens,resident,on_host);
    }
    // Qwen checkpoints already include the hot rings, but their cold prefix
    // and index tables also need saving before reclaiming those pages.
    void transfer(int slot,int tokens,std::vector<unsigned char>& saved,bool out) {
        if(slot<0 || slot>=lanes || tokens<0) throw std::out_of_range("Invalid KV transfer");
        if(tokens>demand[slot]) throw std::runtime_error("KV checkpoint size mismatch");
        Select select(device);
        runtime(cudaDeviceSynchronize());
        size_t total=0;
        for(auto& r:regions) for(auto s:r.plan.spans)
            if(s.slot==slot && s.unit) total+=s.used(tokens);
        if(!out && saved.size()!=total) throw std::runtime_error("KV checkpoint size mismatch");
        if(out) saved.resize(total);
        size_t pos=0;
        for(auto& r:regions) for(auto s:r.plan.spans) if(s.slot==slot && s.unit) {
            size_t n=s.used(tokens);
            if(n==0) continue;
            if(out) check(cuMemcpyDtoH(saved.data()+pos,r.base+s.start,n),"parking KV");
            else check(cuMemcpyHtoD(r.base+s.start,saved.data()+pos,n),"restoring KV");
            pos+=n;
        }
        if(!out) std::vector<unsigned char>().swap(saved);
    }
};
}
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
