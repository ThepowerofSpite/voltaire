#pragma once
#include <cuda_runtime_api.h>
#include <cstddef>

// Host API for the separately compiled expert.cu. CUDA callers can instead
// include expert.cuh directly. Use one integration style per executable.
namespace vfexpert {
inline constexpr int direct_iq3_s = 1021;
inline constexpr int max_tokens = 512;
#ifdef VFEXPERT_DIRECT2
inline constexpr int direct_iq2 = 1022;
size_t prepack_iq2_bytes();
void prepack_iq2(cudaStream_t stream,const void * raw,int type,void * packed);
#endif
#ifdef VFEXPERT_COMPACT
// Raw resident tensor only. Returns its new private tag. Unsupported raw
// types are unchanged. Never transform a tensor twice, or touch host GGUF.
int compact_inplace(cudaStream_t stream,void * resident,int rawtype);
#endif
#ifdef VFEXPERT_DIRECT3
inline constexpr int direct_iq3_xxs = 1018;
void prepack_iq3_xxs(cudaStream_t stream,const void * raw,void * packed);
#endif
#ifdef VFEXPERT_DIRECT4
inline constexpr int direct_q4_k = 1012;
inline constexpr int compact_q4_k = 2012;
void compact_q4_inplace(cudaStream_t stream,void * resident);
size_t prepack_q4_bytes();
void prepack_q4_k(cudaStream_t stream,const void * raw,void * packed);
#endif
size_t scratch_bytes(int maxN);
bool supported(int type);
void launch(cudaStream_t stream,int N,const float * x,const int * ids,
            const void * gate,int tgate,const void * up,int tup,const void * down,int tdown,
            float * out,void * scratch);
size_t prepack_bytes();
void prepack_iq3_s(cudaStream_t stream,const void * raw,void * packed);
}
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
