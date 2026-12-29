#pragma once
#include <cublas_v2.h>
namespace vfblas {
inline void ok(cublasStatus_t err,const char* phase){
    if(err!=CUBLAS_STATUS_SUCCESS) throw std::runtime_error(std::string(phase)+" cuBLAS code "+std::to_string(int(err)));
}
struct Handle {
    cublasHandle_t h{};
    void init(cudaStream_t s){
        ok(cublasCreate(&h),"create");
        ok(cublasSetStream(h,s),"bind");
        ok(cublasSetMathMode(h,CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION),"FP32 reduction");
        ok(cublasSetAtomicsMode(h,CUBLAS_ATOMICS_NOT_ALLOWED),"fixed reduction");
    }
    ~Handle(){if(h)cublasDestroy(h);}
};
inline cublasStatus_t multiply(cublasHandle_t h,int N,int K,int M,const half* x,const half* w,float* y,int algo){
    const float one=1.f,zero=0.f;
    // Row-major X,W. Ask for Y^T = W X^T, W read as a column-major K by M matrix.
    return cublasGemmEx(h,CUBLAS_OP_T,CUBLAS_OP_N,M,N,K,&one,w,CUDA_R_16F,K,x,CUDA_R_16F,K,
                &zero,y,CUDA_R_32F,M,CUBLAS_COMPUTE_32F,cublasGemmAlgo_t(algo));
}
} // namespace vfblas
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
