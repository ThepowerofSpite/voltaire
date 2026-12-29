#pragma once
// Host helpers: files, FP16, threads, timing.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <vector>
#include <string>
#include <thread>
#include <atomic>
#include <random>
#include <algorithm>
#define CK(x) do { cudaError_t e_=(x); if(e_) { fprintf(stderr,"%s:%d %s\n",__FILE__,__LINE__,cudaGetErrorString(e_)); exit(1); } } while(0)

template<class T> struct Dev {
    T* p=nullptr; size_t n=0;
    Dev() {} explicit Dev(size_t m) { alloc(m); }
    Dev(const Dev&)=delete; Dev& operator=(const Dev&)=delete;
    ~Dev() { if(p) cudaFree(p); }
    void alloc(size_t m) { if(p) cudaFree(p); n=m; CK(cudaMalloc(&p,m*sizeof(T))); }
    void put(const std::vector<T>& v) { if(v.size()>n) { fprintf(stderr,"Dev::put too large\n"); exit(1); }
        CK(cudaMemcpy(p,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice)); CK(cudaDeviceSynchronize());   // cudaMemcpy may return before its last piece has arrived, and non-blocking streams do not wait for it
    }
    void get(T* h,size_t m) const { CK(cudaMemcpy(h,p,m*sizeof(T),cudaMemcpyDeviceToHost)); }
    std::vector<T> vec() const { std::vector<T> v(n); get(v.data(),n); return v; }
    void zero() { CK(cudaMemset(p,0,n*sizeof(T))); CK(cudaDeviceSynchronize()); }
};
template<class T> static std::vector<T> read_file(const std::string& path,size_t n) {
    std::vector<T> v(n); FILE* f=fopen(path.c_str(),"rb");
    if(!f || fread(v.data(),sizeof(T),n,f)!=n) { fprintf(stderr,"cannot read %zu items from %s\n",n,path.c_str()); exit(1); }
    fclose(f); return v;
}
template<class F> static void parallel(int n,F f) {
    std::atomic<int> next{0}; std::vector<std::thread> th; const int c=std::max(1u,std::thread::hardware_concurrency());
    for(int t=0;t<std::min(c,n);++t) th.emplace_back([&]{ for(int i;(i=next++)<n;) f(i); });
    for(auto& t:th) t.join();
}
static std::vector<uint8_t> load_or_random(const char* file,size_t bytes) {
    if(strcmp(file,"random")) return read_file<uint8_t>(file,bytes);
    std::vector<uint8_t> v(bytes); const size_t blk=1<<20;
    parallel(int((bytes+blk-1)/blk),[&](int i) {
        std::mt19937_64 g(1000+i); const size_t a=i*blk,b=std::min(bytes,a+blk);
        for(size_t j=a;j<b;j+=8) { uint64_t x=g(); memcpy(&v[j],&x,std::min<size_t>(8,b-j)); }
    });
    return v;
}
static inline float half_value(uint16_t h) {
    const int e=(h>>10)&31,m=h&1023; const float s=h>>15 ? -1.f : 1.f;
    return s*(e==0 ? ldexpf(float(m),-24) : e==31 ? (m ? NAN : INFINITY) : ldexpf(float(m+1024),e-25));
}
static inline uint16_t half_bits(float f) {                                // round to nearest even
    const uint16_t s=std::signbit(f) ? 0x8000 : 0; const float a=fabsf(f);
    if(std::isnan(f)) return s|0x7e00;
    if(a>=65520.f) return s|0x7c00;
    if(a<6.103515625e-05f) return s|uint16_t(lrintf(a*16777216.f));        // subnormal; 1024 rolls into the first normal
    int e; frexpf(a,&e); const long m=lrintf(ldexpf(a,11-e));              // 1024..2048
    return s|uint16_t(((e+14)<<10)+(m-1024));
}
static double med(std::vector<double> v) { std::sort(v.begin(),v.end()); return v[v.size()/2]; }
// The tests' stream. Non-blocking, so work left on stream 0 by mistake is not ordered with it and shows up as a failure.
static cudaStream_t test_stream() { static cudaStream_t s=[]{ cudaStream_t q; CK(cudaStreamCreateWithFlags(&q,cudaStreamNonBlocking)); return q; }(); return s; }
// Milliseconds of GPU time around f only: two warm-up runs, then seven timed runs.
template<class F,class G> static std::vector<double> timed(F f,G before,int reps=7) {
    cudaEvent_t a,b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b)); std::vector<double> t;
    for(int i=0;i<reps+2;++i) {
        before(); CK(cudaDeviceSynchronize());
        CK(cudaEventRecord(a,test_stream())); f(); CK(cudaGetLastError()); CK(cudaEventRecord(b,test_stream())); CK(cudaEventSynchronize(b));
        float ms; CK(cudaEventElapsedTime(&ms,a,b)); if(i>1) t.push_back(ms);
    }
    cudaEventDestroy(a); cudaEventDestroy(b); return t;
}
template<class F> static std::vector<double> timed(F f) { return timed(f,[]{}); }
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
