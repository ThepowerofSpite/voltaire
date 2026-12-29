#pragma once
// y[n,rows] = x[n,cols] * W^T for a compressed matrix: rotate the input, then the decode kernel up to 8 rows and the prefill kernel above.
#include "bank.hpp"
#include "../../kernels/common/common.cuh"
#include "../../kernels/dense/dense.cuh"
namespace m5 {
inline DenseWeight dense_weight(const Packed& m) { return DenseWeight{m.codes,m.scales,m.table,m.rows,m.cols,m.rate}; }
inline void project(const Packed& m,const u16* x,int n,__half* z,float* zs,void* y,bool fp32,cudaStream_t st) {
    const DenseWeight w=dense_weight(m); vf_dense_rotate_launch(x,z,zs,n,m.cols,m.signs,m.paley,m.H,m.P,m.pow2,st);
    if(!vf_dense_decode_launch(w,z,zs,y,n,fp32,-1,0,st)) vf_dense_prefill_launch(w,z,zs,y,n,fp32,-1,0,st);
}
}
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
