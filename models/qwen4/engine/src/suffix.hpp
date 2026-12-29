#pragma once
#include <algorithm>
#include <vector>
#include <unordered_map>
#include <cstdint>
namespace vf {
// Per-request CPU proposal cache. Only committed tokens are inserted.
// A speculative query may extend the current suffix but never modifies the
// chains. The packed key contains the actual two tokens so equality is exact.
struct Suffix {
    using u64=std::uint64_t;
    std::unordered_map<u64,int> head;
    std::vector<int> token,previous;
    static u64 key(int x,int y){return (u64(unsigned(x))<<32)|unsigned(y);}
    void append(int id){
        int n=int(token.size());
        if(n>=2){
            auto k=key(token[n-2],token[n-1]);
            auto p=head.emplace(k,n);
            previous.push_back(p.second?-1:p.first->second);
            p.first->second=n;
        }else previous.push_back(-1);
        token.push_back(id);
    }
    int predict(const int* extension,int m,int fallback)const{
        int n=int(token.size()),t=n+m;
        auto get=[&](int i){return i<n?token[i]:extension[i-n];};
        if(t<2)return fallback;
        auto it=head.find(key(get(t-2),get(t-1)));
        if(it==head.end())return fallback;
        int best=1,count=0,id=fallback,seen=0,words[24],votes[24];
        for(int i=it->second;i>=2&&seen++<24;i=previous[i]){
            int match=2;
            while(match<48&&match<i&&match<t&&get(t-1-match)==token[i-1-match])++match;
            if(match<best)continue;
            if(match>best){count=0;best=match;}
            int d=0;while(d<count&&words[d]!=token[i])++d;
            if(d==count){words[d]=token[i];votes[d]=0;count++;}
            votes[d]++;
        }
        int v=0;
        for(int i=0;i<count;i++)if(votes[i]>v){v=votes[i];id=words[i];}
        return id;
    }
};
} // vf
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
