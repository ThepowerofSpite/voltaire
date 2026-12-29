#pragma once
// Optional SM70 prefill policy. The application controls enabled bits at clean
// prompt boundaries. There is no GPU synchronization or branch on route counts
// in host code. Always compiled out in the stock benchmark.
#if !defined(VF_TP) || defined(VF_NV4)
#error "VF_PROMPT_LAB requires two IQ ranks"
#endif
#include "blas.cuh"
namespace vfplan {
inline thread_local int current=0;
inline thread_local bool prompting=false;
inline thread_local int audit=0;
constexpr int dense=1, early_ff=2, exchange=4, next=32, unique=64;
inline bool active(int bit){return prompting && (current&bit);}
struct Context {
    vfblas::Handle handle;
    bool use_wide=false,wide_ready=false;
    float *wide_request=nullptr;
    unsigned long long wide_calls=0,lower_calls=0;
    float *padded=nullptr, *reference=nullptr;
    unsigned long long *errors=nullptr;
    unsigned long long values=0,calls=0,padded_calls=0,ff_calls=0,expert_calls=0;
    unsigned long long expert_compact=0,expert_ternary=0;
    template<typename Arena>
    void init(cudaStream_t s,Arena& mem,int rows,int enable,int verify){
        if(!(enable&dense))return;
        handle.init(s);
        int version=0;
        vfblas::ok(cublasGetVersion(handle.h,&version),"query");
        vf::require(version==120805,"measured cuBLAS 12.8.5 required for VF_PROMPT_PLAN dense");
        padded=mem.template data<float>(size_t(rows)*272);
        if(verify){
            reference=mem.template data<float>(size_t(rows)*8192);
            errors=mem.template data<unsigned long long>(1);
            vf::check(cudaMemsetAsync(errors,0,8,s),"clear dense audit");
        }
    }
    void report(int rank){
        unsigned long long mismatch=0;
        if(errors)vf::check(cudaMemcpy(&mismatch,errors,8,cudaMemcpyDeviceToHost),"read comparison");
        fprintf(stderr,"vfplan rank=%d mode=%d calls=%llu pad=%llu ff=%llu expert=%llu checked=%llu mismatch=%llu\n",
           rank,current,calls,padded_calls,ff_calls,expert_calls,reference?values:0,mismatch);
        fprintf(stderr,"prompt_groups rank=%d direct=%llu compact=%llu ternary=%llu\n",rank,expert_calls,expert_compact,expert_ternary);
        fprintf(stderr,"wide rank=%d issued=%llu consumed=%llu\n",rank,wide_calls,lower_calls);
        vf::require(wide_calls==lower_calls&&!wide_request&&!wide_ready,"HC wide count");
        vf::require(!mismatch,"dense differential failed");
        if(reference)vf::require(calls&&values,"no tested dense shapes");
    }
};
inline thread_local Context* ctx=nullptr;
// Only shapes independently replayed with CUBLAS_COMPUTE_32F. Set -2 to use
// the original 64x64 kernel. N=64 and other verification sizes stay untouched.
inline int choose(int n,int k,int m){
    if(n!=128 && n!=256 && n!=512)return -2;
    if(k==8192 && m==260)return 100; // 272-column physical output
    if(k==256 && m==8192)return n==128?102:103;
    if(k==2048){
        switch(m){
            case 32:case 128:case 256:case 512:return 100;
            case 2048:return n==512?102:100;
            case 4096:return n==512?99:102;
            case 6144:return n==128?102:99;
            case 8192:return n==128?103:99;
        }
    }
    if(k==512 && m==2048)return n==128?100:n==256?102:103;
    if(k==4096 && m==2048)return n==512?99:100;
    return -2;
}
static __global__ void trim(int n,const float4* pad,float4* dest){
    int i=blockIdx.x*256+threadIdx.x;
    if(i<n*65)dest[i]=pad[i+3*(i/65)];
}
static __global__ void compare(int n,const float* ref,const float* out,unsigned long long* errors){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    bool bad=j<n && (!isfinite(ref[j])||!isfinite(out[j])||
                    __float_as_uint(ref[j])!=__float_as_uint(out[j]));
    int count=__popc(__ballot_sync(0xffffffffu,bad));
    if(!(j&31)&&count)atomicAdd(errors,(unsigned long long)count);
}
inline bool multiply(cudaStream_t s,int n,int k,int m,const half* x,const half* w,half* buf,float* dst){
    if(!active(dense))return false;
    int algo=choose(n,k,m);
    if(algo==-2 || (m==260 && w!=buf))return false;
    vf::require(ctx&&ctx->handle.h&&ctx->padded,"missing prompt BLAS context");
    ++ctx->calls;ctx->values+=size_t(n)*m;
    // Extend only a transient weight matrix, never the resident GGUF tensor.
    if(m==260){
        ++ctx->padded_calls;
        vf::check(cudaMemsetAsync(buf+260*k,0,12*k*sizeof(half),s),"pad hyperconnection rows");
        vfblas::ok(vfblas::multiply(ctx->handle.h,n,k,272,x,w,ctx->padded,algo),"padded dense");
        trim<<<(65*n+255)/256,256,0,s>>>(n,(const float4*)ctx->padded,(float4*)dst);
    }else vfblas::ok(vfblas::multiply(ctx->handle.h,n,k,m,x,w,dst,algo),"dense");
    return true;
}
} // namespace vfplan
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
