#pragma once
#include "mm.cuh"
namespace vf {
// Differential checks only. No pointer to a reference is created in timing runs.
struct Trace {
    struct Record {const float* data;size_t count;};
    using Index=std::map<string,vector<Record>>;
    File f;
    vector<Index> passes;
    bool replace;
    int pass=-1;
    std::map<string,int> seen;
    explicit Trace(const char* file):f(file),replace(option("VF_FORCE",0)){
        size_t p=0;
        Index index;
        while(p<f.n){
            char name[64];
            memcpy(name,f.at(p,64),64);p+=64;
            require(!name[63],"trace name");
            size_t n=1;
            for(int j=0;j<4;j++){
                uint64_t d;memcpy(&d,f.at(p,8),8);p+=8;
                require(d>0&&d<(1<<22)&&n<=(1<<22)/d,"trace dimensions");n*=d;
            }
            index[name].push_back({(const float*)f.at(p,n*4),n});
            p+=n*4;
            if(string(name)=="result_output"){passes.push_back(std::move(index));index.clear();}
        }
        require(!passes.empty()&&index.empty(),"trace completeness");
        fprintf(stderr,"pass,role,occurrence,n,relative_rms,peak,reference_peak,nonfinite,unequal,top_same,forced\n");
    }
    void next(){seen.clear();pass++;require(pass<(int)passes.size(),"trace ended");}
    template<class T> void compare(cudaStream_t s,const string& name,T* p,int n,bool force=true){
        auto& records=passes.at(pass)[name];
        int j=seen[name]++;
        require(j<int(records.size()),"missing trace "+name);
        auto r=records[j];
        require(size_t(n)==r.count,"trace shape "+name+" expected "+std::to_string(r.count)+" got "+std::to_string(n));
        vector<T> v(n);
        check(cudaStreamSynchronize(s),"trace sync");
        check(cudaMemcpy(v.data(),p,n*sizeof(T),cudaMemcpyDeviceToHost),"trace read");
        size_t bad=0,neq=0;double sum=0,norm=0,mx=0,peak=0;int ri=0,vi=0;
        for(int i=0;i<n;i++){
            double a=r.data[i],b=v[i],e=a-b;
            require(std::isfinite(a),"nonfinite reference");
            bad+=!std::isfinite(b);neq+=a!=b;
            sum+=e*e;norm+=a*a;peak=std::max(peak,fabs(a));mx=std::max(mx,fabs(e));
            if(a>r.data[ri])ri=i;if(b>v[vi])vi=i;
        }
        fprintf(stderr,"%d,%s,%d,%d,%.7g,%.7g,%.7g,%zu,%zu,%d,%d\n",pass,name.c_str(),j,n,sqrt(sum/std::max(norm,1e-38)),mx,peak,bad,neq,ri==vi,replace&&force);
        require(!bad,"nonfinite "+name);
        if(replace&&force){
            for(int i=0;i<n;i++)v[i]=T(r.data[i]);
            check(cudaMemcpyAsync(p,v.data(),n*sizeof(T),cudaMemcpyHostToDevice,s),"conditioning");
            check(cudaStreamSynchronize(s),"trace restore");
        }
    }
};
}
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
