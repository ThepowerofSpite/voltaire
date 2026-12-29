#pragma once
// CPU-only reservation and lookup, independent of CUDA and host weight data.
#include "../partition.hpp"
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace vfwarm {
using std::size_t;
constexpr int bit=128;
constexpr unsigned hc=1,shared=2,output=4,input=8,router=16,thin=32,all=63;
constexpr size_t mib=size_t(1)<<20;
constexpr int physical(int m){return m==260?272:m;}
constexpr size_t bytes(int k,int m){return size_t(k)*physical(m)*2;}
constexpr bool quantized_input(int t){return t!=0&&t!=1&&t!=30;}
constexpr bool available_type(int t){
    return t==0||t==30||t==8||t==12||t==13||t==14||t==23||
           t==1108||t==1112||t==1113||t==1114||t==1123;
}
inline unsigned role(const std::string& name){
    int i=vf::layer_of(name);
    if(i<0||i>=40)return 0;
    auto p=name.find('.',4);
    if(p==std::string::npos)return 0;
    auto s=name.substr(p+1);
    if(s=="hc_attn_down_inject.weight"||s=="hc_ffn_down_inject.weight"||
       s=="hc_attn_up.weight"||s=="hc_ffn_up.weight")return hc;
    if(s=="ffn_gate_shexp.weight"||s=="ffn_up_shexp.weight"||s=="ffn_down_shexp.weight")return shared;
    if(s=="ssm_out.weight"||s=="attn_output.weight")return output;
    if(s=="attn_qkv_gate.weight"||s=="attn_q.weight")return input;
    if(s=="ffn_gate_inp.weight")return router;
    if(s=="ssm_beta_alpha.weight"||s=="attn_k.weight"||s=="attn_v.weight"||
       s=="indexer.q_proj.weight"||s=="indexer.k_proj.weight"||
       s=="ple_key.weight"||s=="ple_value.weight")return thin;
    return 0;
}
inline size_t ceiling(size_t request,size_t guard,size_t free0,size_t free1){
    size_t least=std::min(free0,free1);
    return least<=guard?0:std::min(request,least-guard);
}
// All-or-nothing reservation. A recoverable shortage returns false.
// A device or allocator error unwinds both reservations before propagation.
template<class Acquire,class Remaining,class Undo>
inline bool reserve_pair(size_t amount,size_t keep,Acquire take,Remaining free_bytes,Undo undo){
    if(!amount)return false;
    int owned=0;
    try{
        while(owned<2&&take(owned,amount))++owned;
        if(owned==2&&free_bytes(0)>=keep&&free_bytes(1)>=keep)return true;
    }catch(...){
        while(owned)undo(--owned);
        throw;
    }
    while(owned)undo(--owned);
    return false;
}
struct Item{
    std::string name;
    const void* key;
    int k,m,type;
    unsigned family;
    size_t offset=0;
    size_t size()const{return bytes(k,m);}
};
struct Selection{
    std::vector<Item> items;
    size_t used=0;
    size_t budget=0;
    bool agrees(const Selection& other)const{
        if(items.size()!=other.items.size()||used!=other.used||budget!=other.budget)return false;
        for(size_t j=0;j<items.size();++j){
            const auto& a=items[j];const auto& b=other.items[j];
            if(a.name!=b.name||a.k!=b.k||a.m!=b.m||a.type!=b.type||
               a.family!=b.family||a.offset!=b.offset)return false;
        }
        return true;
    }
};
template<class Mapping>
inline Selection select_weights(const Mapping& weights,size_t budget,unsigned mask=all,bool largest=false){
    vf::require(!(mask&~all),"warm family mask");
    std::vector<Item> candidates;
    for(const auto& kv:weights){
        const auto& w=kv.second;
        auto family=role(kv.first);
        if(!(mask&family)||!w.dev||w.l!=1||!available_type(w.type))continue;
        if(w.k<=0||w.k%256||w.k>8192||w.m<32||w.m>8192||size_t(w.k)*w.m>12288ull*2048)continue;
        candidates.push_back({kv.first,w.dev,w.k,w.m,w.type,family});
    }
    std::sort(candidates.begin(),candidates.end(),[largest](const Item& a,const Item& b){
        if(a.size()!=b.size())return largest?a.size()>b.size():a.size()<b.size();
        return a.name<b.name;
    });
    Selection result;
    result.budget=budget;
    for(auto a:candidates){
        if(a.size()>budget-result.used)continue;
        a.offset=result.used;
        result.used+=a.size();
        result.items.push_back(a);
    }
    return result;
}
struct Directory{
    static constexpr size_t count=1024;
    struct Entry{
        const void* key=nullptr;
        size_t offset=0;
        int k=0,m=0,type=0;
        unsigned family=0;
    };
    std::array<Entry,count> data{};
    size_t max_probe=0;
    static size_t position(const void* p){
        uint64_t x=uint64_t(reinterpret_cast<uintptr_t>(p))>>8;
        x^=x>>27;
        return (x*0x9e3779b97f4a7c15ull)>>54;
    }
    void build(const Selection& plan){
        data.fill(Entry{});max_probe=0;
        vf::require(plan.items.size()<=count/2,"warm directory capacity");
        for(const auto& a:plan.items){
            size_t i=position(a.key),steps=1;
            vf::require(a.key&&a.offset<=plan.used&&a.size()<=plan.used-a.offset&&
                        a.offset%256==0&&a.size()%256==0,"warm directory range");
            while(data[i].key){
                vf::require(data[i].key!=a.key,"warm duplicate device weight");
                i=(i+1)&(count-1);++steps;
            }
            data[i]={a.key,a.offset,a.k,a.m,a.type,a.family};
            max_probe=std::max(steps,max_probe);
        }
    }
    const Entry* find(const void* key,int k,int m,int t)const{
        size_t i=position(key);
        for(size_t n=0;n<max_probe;++n){
            const auto& a=data[i];
            if(!a.key)return nullptr;
            if(a.key==key)return a.k==k&&a.m==m&&a.type==t?&a:nullptr;
            i=(i+1)&(count-1);
        }
        return nullptr;
    }
};
} // namespace vfwarm
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
