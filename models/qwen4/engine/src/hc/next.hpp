#pragma once
#include "host.hpp"
#include <vector>
#include <algorithm>
namespace vfnext {
// Unknown tokens are never guessed. A whole prompt is already available,
// including each preceding word. A bounded second pinned buffer decouples
// the host lookup for block j+1 from the GPU reading block j.
struct Gather {
    using U=std::uint32_t;
    static constexpr U empty=~U(0);
    struct Item {U id;int index;};
    std::vector<Item> map;
    std::vector<U> requested;
    std::vector<int> inverse;
    int limit=0;
    unsigned long long hits=0,rows=0,chunks=0;
    void init(int n){
        if(n<1||n>512)throw std::invalid_argument("unsupported gather size");
        limit=n;
        unsigned cap=2;
        while(cap<unsigned(n*32))cap*=2;
        map.resize(cap);requested.resize(n*16);inverse.resize(n*16);
    }
    void unique(int B,int T,const int* token,vfhc::History* past,const void* base,int type,float* dest){
        if(B<=0 || B>16 || T<=0 || T>limit/B || !token || !past || !base || !dest)
            throw std::invalid_argument("bad unique gather");
        const int n=B*T;
        for(int i=0;i<n;++i)if(unsigned(token[i])>=vfhc::vocab)throw std::out_of_range("gather id");
        for(int i=0;i<B;++i)if(past[i].last>=vfhc::vocab||past[i].older>=vfhc::vocab)
            throw std::out_of_range("gather predecessor");
        const auto stride=vfhc::row_bytes(type);
        const auto* data=static_cast<const unsigned char*>(base);
        std::fill(map.begin(),map.end(),Item{empty,-1});
        const unsigned mask=map.size()-1;
        rows+=size_t(n)*16;++chunks;
        for(int b=0;b<B;b++){
            auto h=past[b];
            for(int t=0;t<T;t++){
                int k=b*T+t,x=token[k];
                vfhc::RowIds ids;
                vfhc::hash(x,h,ids);
                for(int j=0;j<16;j++){
                    int out=k*16+j;
                    unsigned id=ids[j],pos=((id^(id>>13))*0x9e3779b9u)&mask;
                    requested[out]=id;
                    while(map[pos].id!=empty && map[pos].id!=id)pos=(pos+1)&mask;
                    if(map[pos].id==empty)map[pos]={id,out};
                    else ++hits;
                    inverse[out]=map[pos].index;
                }
                h=x==vfhc::eos?vfhc::History{}:vfhc::History{x,h.last};
            }
            past[b]=h;
        }
        // A duplicate points strictly backward into completed output. Prefetch
        // one token ahead and interleave address work with unpacking.
        auto request=[&](int i){
            if(inverse[i]!=i)return;
            auto* p=data+stride*requested[i];
            __builtin_prefetch(p,0,1);__builtin_prefetch(p+64,0,1);
            if(stride>=136)__builtin_prefetch(p+128,0,1);
        };
        for(int i=0;i<16;++i)request(i);
        for(int i=0;i<n*16;++i){
            if(i+16<n*16)request(i+16);
            if(inverse[i]==i)vfhc::unpack(data+stride*requested[i],type,dest+128*i);
            else std::memcpy(dest+128*i,dest+128*inverse[i],128*sizeof(float));
        }
    }
};
} // namespace vfnext
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
