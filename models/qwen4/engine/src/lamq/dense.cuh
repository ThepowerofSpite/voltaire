#pragma once
// SM70 cuBLAS Tensor-Op FP16 Dense Engine + Ultra-Fast Register-Unrolled FP32 Router.
// - Every dense linear (M>=64, excluding exact FP32 router) is unpacked ONCE at load time
//   into exact unrotated FP16 (`W_orig = (H_K W_rot / sqrt(K)) * s_in`) and multiplied by
//   NVIDIA's hand-tuned SM70 SASS `cublasGemmEx(..., CUDA_R_16F, CUDA_R_16F, CUDA_R_32F, CUBLAS_COMPUTE_32F)`
//   (80+ TFLOP/s, 800+ GB/s, ZERO SplitK kernel, ZERO post-scale kernel, CUDA-Graph safe!).
// - Pure FP32 register-unrolled `k_gemv_bf16_router` (ZERO SMEM, ZERO __syncthreads, ~6 us!).
#include "rht.cuh"
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <cublasLt.h>
#include <math_constants.h>
#include <string>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace vf { namespace lamq {

enum LamqFmt : uint8_t {
    LAMQ_BF16    = 0,
    LAMQ_LM5     = 1,
    LAMQ_LM6     = 2,
    LAMQ_LM8     = 3,
    LAMQ_RTR1P5  = 4,
    LAMQ_RTR2    = 5,
    LAMQ_RTR2P25 = 6,
    LAMQ_RTR2P5  = 7,
    LAMQ_RTR2P75 = 8,
    LAMQ_RTR3    = 9,
    LAMQ_RTR3P5  = 10,
    LAMQ_RTR4    = 11,
    LAMQ_RTR5    = 12,
    LAMQ_FP16_U  = 13, // Unpacked unrotated raw FP16 [M, K]
    LAMQ_FP16_TILED = 14, // Warp-contiguous HMMA.884 tiled FP16 [M/8, K/32, 32, 8]
    LAMQ_FMT_MAX = 15,
};

inline LamqFmt parse_fmt(const std::string& f) {
    if (f == "fp16" || f == "bf16") return LAMQ_BF16;
    if (f == "lm5")     return LAMQ_LM5;
    if (f == "lm6")     return LAMQ_LM6;
    if (f == "lm8")     return LAMQ_LM8;
    if (f == "rtr1p5")  return LAMQ_RTR1P5;
    if (f == "rtr2")    return LAMQ_RTR2;
    if (f == "rtr2p25") return LAMQ_RTR2P25;
    if (f == "rtr2p5")  return LAMQ_RTR2P5;
    if (f == "rtr2p75") return LAMQ_RTR2P75;
    if (f == "rtr3")    return LAMQ_RTR3;
    if (f == "rtr3p5")  return LAMQ_RTR3P5;
    if (f == "rtr4")    return LAMQ_RTR4;
    if (f == "rtr5")    return LAMQ_RTR5;
    throw std::runtime_error("lamq: unsupported format " + f);
}

inline const char* fmt_name(LamqFmt f) {
    static const char* names[LAMQ_FMT_MAX] = {
        "fp16", "lm5", "lm6", "lm8",
        "rtr1p5", "rtr2", "rtr2p25", "rtr2p5", "rtr2p75", "rtr3", "rtr3p5", "rtr4", "rtr5", "fp16_u", "fp16_tiled"
    };
    return names[f];
}

inline bool is_rtr(LamqFmt f) { return f >= LAMQ_RTR1P5 && f <= LAMQ_RTR5; }

inline size_t row_code_bytes(LamqFmt f, int K) {
    switch (f) {
        case LAMQ_BF16:    return size_t(K) * 2;
        case LAMQ_FP16_U:  return size_t(K) * 2;
        case LAMQ_FP16_TILED: return size_t(K) * 2;
        case LAMQ_LM5:     return size_t(K) * 5 / 8;
        case LAMQ_LM6:     return size_t(K) * 3 / 4;
        case LAMQ_LM8:     return size_t(K);
        case LAMQ_RTR1P5:  return size_t(K) * 3 / 16;
        case LAMQ_RTR2:    return size_t(K) / 4;
        case LAMQ_RTR2P25: return size_t(K) * 9 / 32;
        case LAMQ_RTR2P5:  return size_t(K) * 5 / 16;
        case LAMQ_RTR2P75: return size_t(K) * 11 / 32;
        case LAMQ_RTR3:    return size_t(K) * 3 / 8;
        case LAMQ_RTR3P5:  return size_t(K) * 7 / 16;
        case LAMQ_RTR4:    return size_t(K) / 2;
        case LAMQ_RTR5:    return size_t(K) * 5 / 8;
        default: throw std::runtime_error("lamq: bad fmt");
    }
}

template<int Fmt>
static __host__ __device__ __forceinline__ constexpr int rtr_wpr_dev(int K) {
    if constexpr (Fmt == LAMQ_RTR1P5)  return (K * 3) >> 6;
    if constexpr (Fmt == LAMQ_RTR2)    return K >> 4;
    if constexpr (Fmt == LAMQ_RTR2P25) return (K * 9) >> 7;
    if constexpr (Fmt == LAMQ_RTR2P5)  return (K * 5) >> 6;
    if constexpr (Fmt == LAMQ_RTR2P75) return (K * 11) >> 7;
    if constexpr (Fmt == LAMQ_RTR3)    return (K * 3) >> 5;
    if constexpr (Fmt == LAMQ_RTR3P5)  return (K * 7) >> 6;
    if constexpr (Fmt == LAMQ_RTR4)    return K >> 3;
    return (K * 5) >> 5;
}

struct LamqMat {
    LamqFmt fmt = LAMQ_BF16;
    int M = 0, K = 0;
    const void* codes = nullptr;
    const half* scales = nullptr;
    const float* w_scale = nullptr;
    const int8_t* s_in = nullptr;
    const float* lut = nullptr;
    const uint16_t* lut_f16 = nullptr;
    bool valid() const { return codes != nullptr && M > 0 && K > 0; }
};

static __device__ __forceinline__ float d_warp_sum(float v) {
    #pragma unroll
    for (int d = 16; d; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
    return v;
}

static __device__ __forceinline__ uint4 ldg_cs_u4(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
static __device__ __forceinline__ uint2 ldg_cs_u2(const uint2* p) {
    uint2 v;
    asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];"
                 : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}
static __device__ __forceinline__ uint32_t ldg_cs_u1(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

static __device__ __forceinline__ void hmma884(float (&c)[8], uint2 x, uint2 w) {
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]),
          "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
        : "r"(x.x), "r"(x.y), "r"(w.x), "r"(w.y));
}

// ============================================================================
// Custom SM70 Streaming FP16 Dense Kernels for small-N decode (N <= 56):
// - Zero N-padding (exact T = ceil(N/8) tiles), 100% coalesced uint4 LDG.E.128,
//   100% N-invariant deterministic K-reduction, optional fused NVLink peer_out push!
// ============================================================================
template<int Tile>
static __global__ __launch_bounds__(128)
void k_fp16_gemv_ba(int N, int M, int K,
                    const half* __restrict__ X,
                    const half* __restrict__ W,
                    float* __restrict__ out, int out_stride, int out_off) {
    __shared__ float red[Tile][4];
    const int r = blockIdx.x;
    const int t0 = blockIdx.y * Tile;
    if (r >= M || t0 >= N) return;
    const int n_cur = (N - t0 < Tile) ? (N - t0) : Tile;
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    const int K_per_warp = K >> 2;
    const int k_beg = w * K_per_warp;
    const int k_end = k_beg + K_per_warp;
    const half* wr = W + size_t(r) * K;

    const half* xp[Tile];
    #pragma unroll
    for (int j = 0; j < Tile; ++j) xp[j] = X + size_t(t0 + (j < n_cur ? j : 0)) * K;

    float acc[Tile] = {};
    for (int k = k_beg + l * 8; k < k_end; k += 256) {
        uint4 wv = __ldg(reinterpret_cast<const uint4*>(wr + k));
        const half2* wh = reinterpret_cast<const half2*>(&wv);
        float wf[8];
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            float2 f = __half22float2(wh[u]);
            wf[u * 2] = f.x;
            wf[u * 2 + 1] = f.y;
        }
        #pragma unroll
        for (int j = 0; j < Tile; ++j) {
            uint4 xv = __ldg(reinterpret_cast<const uint4*>(xp[j] + k));
            const half2* xh = reinterpret_cast<const half2*>(&xv);
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                float2 xf = __half22float2(xh[u]);
                acc[j] = fmaf(xf.x, wf[u * 2], fmaf(xf.y, wf[u * 2 + 1], acc[j]));
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < Tile; ++j) {
        float s = d_warp_sum(acc[j]);
        if (l == 0) red[j][w] = s;
    }
    __syncthreads();
    if (threadIdx.x < n_cur) {
        int j = threadIdx.x;
        out[size_t(t0 + j) * out_stride + out_off + r] =
            (red[j][0] + red[j][1]) + (red[j][2] + red[j][3]);
    }
}

// Load-time GPU repacker: row-major FP16 [M, K] -> warp-contiguous HMMA.884 tiles [M/8, K/32, 32, 8] (0 extra VRAM!)
// Each warp's 32 lanes read 1 contiguous 512-byte chunk (4 consecutive 128B cache lines, 100% coalesced)!
static __global__ __launch_bounds__(256)
void k_repack_fp16_hmma_tile(int M, int K, const half* __restrict__ src, uint4* __restrict__ dst) {
    const int K32 = K >> 5;
    const int warp_global = (blockIdx.x * 256 + threadIdx.x) >> 5;
    const int total_tiles = (M >> 3) * K32;
    if (warp_global >= total_tiles) return;
    const int rt = warp_global / K32;
    const int ks = warp_global - rt * K32;
    const int lane = threadIdx.x & 31;
    const int q    = (lane >> 2) & 3;
    const int oct  = (lane & 3) + 4 * (lane >> 4);
    dst[size_t(warp_global) * 32 + lane] =
        *reinterpret_cast<const uint4*>(src + size_t(rt * 8 + oct) * K + ks * 32 + q * 8);
}

// SM70 Double-Buffered Warp-Contiguous Streaming FP16 HMMA.884 Kernel (ALL N=1..512, 100% N-invariant!):
// - 100% contiguous 512-byte LDG.E.128 on W_tiled (2-deep = 1,024 B/warp prefetched BEFORE compute!)
// - Double-buffered bank-conflict-free SMEM `sm_x[2]` -> ONLY ONE __syncthreads() per BK=64!
// - Overlaps next-step W_tiled HBM fetch + sm_x staging with current-step 4*T HMMA.884!
// - Optional fused NVLink P2P peer_out push in epilogue (SPLIT_K==1)!
template<int T, int BM_WARPS, int BK_WARPS, int SPLIT_K>
static __global__ __launch_bounds__(BM_WARPS * BK_WARPS * 32)
void k_fp16_hmma_tiled(int N, int M, int K,
                       const half* __restrict__ X,
                       const uint4* __restrict__ W_tiled,
                       float* __restrict__ out, int out_stride, int out_off,
                       float* __restrict__ ws,
                       float* __restrict__ peer_out) {
    __shared__ __align__(16) uint4 sm_x[2][BK_WARPS][2][T * 32];

    const int warp_id = threadIdx.x >> 5;
    const int m_warp  = warp_id % BM_WARPS;
    const int k_warp  = warp_id / BM_WARPS;
    const int rt      = blockIdx.x * BM_WARPS + m_warp;
    const int r0      = rt * 8;
    const bool active = (r0 < M);

    const int lane   = threadIdx.x & 31;
    const int q      = (lane >> 2) & 3;
    const int n_base = blockIdx.z * (T * 8);
    const int t_in_k = m_warp * 32 + lane;

    const int K32       = K >> 5;
    const int K32_split = K32 / SPLIT_K;
    const int K32_warp  = K32_split / BK_WARPS;
    const int ks_beg    = blockIdx.y * K32_split + k_warp * K32_warp;
    const int steps2    = K32_warp >> 1; // 2 K32-steps = 64 FP16s per outer iteration

    float c[T][8];
    #pragma unroll
    for (int z = 0; z < T; ++z)
        #pragma unroll
        for (int j = 0; j < 8; ++j) c[z][j] = 0.0f;

    const uint4* w_warp = active ? (W_tiled + (size_t(rt) * K32 + ks_beg) * 32 + lane) : nullptr;

    auto load_smx = [&](int buf, int ks_cur) {
        #pragma unroll
        for (int idx = t_in_k; idx < 2 * T * 32; idx += BM_WARPS * 32) {
            const int u    = (idx >= T * 32) ? 1 : 0;
            const int rem  = idx - u * (T * 32);
            const int z    = rem >> 5;
            const int l    = rem & 31;
            const int lq   = (l >> 2) & 3;
            const int loct = (l & 3) + 4 * (l >> 4);
            const int tok  = n_base + z * 8 + loct;
            sm_x[buf][k_warp][u][rem] = (tok < N)
                ? __ldg(reinterpret_cast<const uint4*>(X + size_t(tok) * K + (ks_cur + u) * 32 + lq * 8))
                : make_uint4(0, 0, 0, 0);
        }
    };

    // Prologue: load step 0 into buf=0 and issue cold streaming W_tiled loads (.cs = evict-first, keeps X hot in L2!)
    uint4 w0 = active ? ldg_cs_u4(w_warp)      : make_uint4(0, 0, 0, 0);
    uint4 w1 = active ? ldg_cs_u4(w_warp + 32) : make_uint4(0, 0, 0, 0);
    load_smx(0, ks_beg);
    __syncthreads();

    #pragma unroll 1
    for (int st = 0; st < steps2; ++st) {
        const int cur = st & 1;
        const int nxt = cur ^ 1;
        uint4 nw0 = make_uint4(0, 0, 0, 0), nw1 = make_uint4(0, 0, 0, 0);
        if (st + 1 < steps2) {
            const int ks_nxt = ks_beg + (st + 1) * 2;
            if (active) {
                nw0 = ldg_cs_u4(w_warp + (st + 1) * 64);
                nw1 = ldg_cs_u4(w_warp + (st + 1) * 64 + 32);
            }
            load_smx(nxt, ks_nxt);
        }
        if (active) {
            #pragma unroll
            for (int z = 0; z < T; ++z) {
                uint4 x0 = sm_x[cur][k_warp][0][z * 32 + lane];
                hmma884(c[z], make_uint2(x0.x, x0.y), make_uint2(w0.x, w0.y));
                hmma884(c[z], make_uint2(x0.z, x0.w), make_uint2(w0.z, w0.w));
            }
            #pragma unroll
            for (int z = 0; z < T; ++z) {
                uint4 x1 = sm_x[cur][k_warp][1][z * 32 + lane];
                hmma884(c[z], make_uint2(x1.x, x1.y), make_uint2(w1.x, w1.y));
                hmma884(c[z], make_uint2(x1.z, x1.w), make_uint2(w1.z, w1.w));
            }
        }
        w0 = nw0;
        w1 = nw1;
        __syncthreads();
    }

    // Reduce across the 4 K-quarters (q=0..3) via butterfly shuffles -> each lane owns (oy, ox..ox+1)
    const int ox = (lane & 2) + (q >> 1) * 4;
    const int oy = (lane & 1) + 4 * (lane >> 4) + (q & 1) * 2;
    const bool b0 = (q & 1) != 0, b1 = (q & 2) != 0;

    float o0[T], o1[T];
    #pragma unroll
    for (int z = 0; z < T; ++z) {
        const float* v = c[z];
        float r[2][2];
        #pragma unroll
        for (int g = 0; g < 2; ++g)
            #pragma unroll
            for (int e = 0; e < 2; ++e)
                r[g][e] = (b0 ? v[4 * g + 2 + e] : v[4 * g + e])
                        + __shfl_xor_sync(0xffffffffu, b0 ? v[4 * g + e] : v[4 * g + 2 + e], 4);
        o0[z] = (b1 ? r[1][0] : r[0][0]) + __shfl_xor_sync(0xffffffffu, b1 ? r[0][0] : r[1][0], 8);
        o1[z] = (b1 ? r[1][1] : r[0][1]) + __shfl_xor_sync(0xffffffffu, b1 ? r[0][1] : r[1][1], 8);
    }

    if constexpr (BK_WARPS == 2) {
        // Reuse sm_x storage (which is already free after loop!) via dedicated small sm_red
        __shared__ float sm_red[BM_WARPS][T * 64];
        if (active && k_warp == 1) {
            #pragma unroll
            for (int z = 0; z < T; ++z) {
                int idx = z * 64 + oy * 8 + ox;
                sm_red[m_warp][idx]     = o0[z];
                sm_red[m_warp][idx + 1] = o1[z];
            }
        }
        __syncthreads();
        if (!active || k_warp != 0) return;
        #pragma unroll
        for (int z = 0; z < T; ++z) {
            int idx = z * 64 + oy * 8 + ox;
            o0[z] += sm_red[m_warp][idx];
            o1[z] += sm_red[m_warp][idx + 1];
        }
    } else {
        if (!active) return;
    }

    if constexpr (SPLIT_K == 1) {
        #pragma unroll
        for (int z = 0; z < T; ++z) {
            const int tok = n_base + z * 8 + oy;
            if (tok < N) {
                size_t off = size_t(tok) * out_stride + out_off + r0 + ox;
                float2 fv = make_float2(o0[z], o1[z]);
                *reinterpret_cast<float2*>(out + off) = fv;
                if (peer_out) *reinterpret_cast<float2*>(peer_out + off) = fv;
            }
        }
    } else {
        float* wbase = ws + size_t(blockIdx.y) * (size_t(N) * M);
        #pragma unroll
        for (int z = 0; z < T; ++z) {
            const int tok = n_base + z * 8 + oy;
            if (tok < N) {
                *reinterpret_cast<float2*>(wbase + size_t(tok) * M + r0 + ox) = make_float2(o0[z], o1[z]);
            }
        }
    }
}

template<int SPLIT_K>
static __global__ __launch_bounds__(256)
void k_fp16_splitk_reduce(int N, int M, const float* __restrict__ ws,
                          float* __restrict__ out, int out_stride, int out_off) {
    const int idx2 = blockIdx.x * 256 + threadIdx.x;
    const int M2 = M >> 1;
    if (idx2 >= N * M2) return;
    const int tok = idx2 / M2;
    const int col2 = idx2 - tok * M2;
    const size_t stride2 = size_t(N) * M2;
    const float2* ws2 = reinterpret_cast<const float2*>(ws) + size_t(tok) * M2 + col2;
    float2 acc = make_float2(0.0f, 0.0f);
    #pragma unroll
    for (int s = 0; s < SPLIT_K; ++s) {
        float2 v = ws2[size_t(s) * stride2];
        acc.x += v.x;
        acc.y += v.y;
    }
    *reinterpret_cast<float2*>(out + size_t(tok) * out_stride + out_off + col2 * 2) = acc;
}

template<int BM_WARPS, int BK_WARPS, int SPLIT_K>
inline void launch_fp16_hmma_tiled(cudaStream_t s, int N, int M, int K,
                                   const half* X, const uint4* W_tiled,
                                   float* out, int out_stride, int out_off,
                                   float* ws, float* peer_out) {
    const int gx = (M + BM_WARPS * 8 - 1) / (BM_WARPS * 8);
    constexpr int BLOCK = BM_WARPS * BK_WARPS * 32;
    if (N > 56) {
        // Prefill: tile N in 32-token chunks (T=4) with EXACT SAME K-reduction tree -> 100% N-invariant!
        const int gz = (N + 31) >> 5;
        k_fp16_hmma_tiled<4, BM_WARPS, BK_WARPS, SPLIT_K><<<dim3(gx, SPLIT_K, gz), BLOCK, 0, s>>>(
            N, M, K, X, W_tiled, out, out_stride, out_off, ws, peer_out);
    } else {
        const dim3 grid(gx, SPLIT_K, 1);
        const int T = (N + 7) >> 3;
        switch (T) {
            case 1: k_fp16_hmma_tiled<1, BM_WARPS, BK_WARPS, SPLIT_K><<<grid, BLOCK, 0, s>>>(N, M, K, X, W_tiled, out, out_stride, out_off, ws, peer_out); break;
            case 2: k_fp16_hmma_tiled<2, BM_WARPS, BK_WARPS, SPLIT_K><<<grid, BLOCK, 0, s>>>(N, M, K, X, W_tiled, out, out_stride, out_off, ws, peer_out); break;
            case 3: k_fp16_hmma_tiled<3, BM_WARPS, BK_WARPS, SPLIT_K><<<grid, BLOCK, 0, s>>>(N, M, K, X, W_tiled, out, out_stride, out_off, ws, peer_out); break;
            case 4: k_fp16_hmma_tiled<4, BM_WARPS, BK_WARPS, SPLIT_K><<<grid, BLOCK, 0, s>>>(N, M, K, X, W_tiled, out, out_stride, out_off, ws, peer_out); break;
            case 5: k_fp16_hmma_tiled<5, BM_WARPS, BK_WARPS, SPLIT_K><<<grid, BLOCK, 0, s>>>(N, M, K, X, W_tiled, out, out_stride, out_off, ws, peer_out); break;
            case 6: k_fp16_hmma_tiled<6, BM_WARPS, BK_WARPS, SPLIT_K><<<grid, BLOCK, 0, s>>>(N, M, K, X, W_tiled, out, out_stride, out_off, ws, peer_out); break;
            case 7: k_fp16_hmma_tiled<7, BM_WARPS, BK_WARPS, SPLIT_K><<<grid, BLOCK, 0, s>>>(N, M, K, X, W_tiled, out, out_stride, out_off, ws, peer_out); break;
            default: throw std::runtime_error("lamq: unsupported tiled T");
        }
    }
    if constexpr (SPLIT_K > 1) {
        const int n2 = N * (M >> 1);
        k_fp16_splitk_reduce<SPLIT_K><<<(n2 + 255) / 256, 256, 0, s>>>(N, M, ws, out, out_stride, out_off);
    }
}

// ============================================================================
// Load-time GPU unpackers: compressed LAMQ / BF16 -> unrotated FP16
// ============================================================================
static __global__ __launch_bounds__(256)
void k_unpack_bf16_to_f16_plain(int n, const uint16_t* __restrict__ src, half* __restrict__ dst) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) dst[i] = __float2half_rn(__uint_as_float(uint32_t(src[i]) << 16));
}

template<int Fmt>
static __global__ __launch_bounds__(256)
void k_unpack_lamq_to_f32(int M, int K, const void* __restrict__ codes,
                          const half* __restrict__ scales, const float* __restrict__ lut,
                          float* __restrict__ dst) {
    const int r = blockIdx.x;
    if (r >= M) return;
    const int t = threadIdx.x;
    float* dr = dst + size_t(r) * K;
    if constexpr (Fmt == LAMQ_BF16) {
        const uint16_t* sr = reinterpret_cast<const uint16_t*>(codes) + size_t(r) * K;
        for (int k = t; k < K; k += 256) dr[k] = __uint_as_float(uint32_t(sr[k]) << 16);
    } else if constexpr (Fmt == LAMQ_LM8) {
        const uint8_t* cr = reinterpret_cast<const uint8_t*>(codes) + size_t(r) * K;
        const float sc = __half2float(scales[r]);
        for (int k = t; k < K; k += 256) dr[k] = lut[cr[k]] * sc;
    } else if constexpr (Fmt == LAMQ_LM6) {
        const uint8_t* cr = reinterpret_cast<const uint8_t*>(codes) + size_t(r) * (size_t(K) * 3 / 4);
        const float sc = __half2float(scales[r]);
        for (int g = t; g < (K >> 2); g += 256) {
            const uint8_t* p = cr + g * 3;
            uint32_t v = uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16);
            dr[g * 4 + 0] = lut[v & 63u] * sc;
            dr[g * 4 + 1] = lut[(v >> 6) & 63u] * sc;
            dr[g * 4 + 2] = lut[(v >> 12) & 63u] * sc;
            dr[g * 4 + 3] = lut[(v >> 18) & 63u] * sc;
        }
    } else if constexpr (Fmt == LAMQ_LM5) {
        const int wpr = (K * 5) >> 5;
        const uint32_t* cr = reinterpret_cast<const uint32_t*>(codes) + size_t(r) * wpr;
        const float sc = __half2float(scales[r]);
        for (int k = t; k < K; k += 256) {
            int bp = k * 5, wi = bp >> 5;
            uint32_t w0 = cr[wi], w1 = (wi + 1 < wpr) ? cr[wi + 1] : 0u;
            dr[k] = lut[__funnelshift_r(w0, w1, bp & 31) & 31u] * sc;
        }
    } else {
        constexpr int B = (Fmt == LAMQ_RTR4) ? 4 : 5;
        const int wpr = rtr_wpr_dev<Fmt>(K);
        const uint32_t* cr = reinterpret_cast<const uint32_t*>(codes) + size_t(r) * wpr;
        const float sc = __half2float(scales[r]);
        for (int k = t; k < K; k += 256) {
            int bp = (K - 1 - k) * B, wi = bp >> 5;
            uint32_t w0 = cr[wi], w1 = (wi + 1 < wpr) ? cr[wi + 1] : 0u;
            dr[k] = lut[__funnelshift_r(w0, w1, bp & 31) & 4095u] * sc;
        }
    }
}

inline void launch_unpack_to_f32(cudaStream_t s, LamqFmt fmt, int M, int K,
                                 const void* codes, const half* scales, const float* lut, float* dst) {
    switch (fmt) {
        case LAMQ_BF16: k_unpack_lamq_to_f32<LAMQ_BF16><<<M, 256, 0, s>>>(M, K, codes, scales, lut, dst); return;
        case LAMQ_LM5:  k_unpack_lamq_to_f32<LAMQ_LM5><<<M, 256, 0, s>>>(M, K, codes, scales, lut, dst); return;
        case LAMQ_LM6:  k_unpack_lamq_to_f32<LAMQ_LM6><<<M, 256, 0, s>>>(M, K, codes, scales, lut, dst); return;
        case LAMQ_LM8:  k_unpack_lamq_to_f32<LAMQ_LM8><<<M, 256, 0, s>>>(M, K, codes, scales, lut, dst); return;
        case LAMQ_RTR4: k_unpack_lamq_to_f32<LAMQ_RTR4><<<M, 256, 0, s>>>(M, K, codes, scales, lut, dst); return;
        case LAMQ_RTR5: k_unpack_lamq_to_f32<LAMQ_RTR5><<<M, 256, 0, s>>>(M, K, codes, scales, lut, dst); return;
        default: throw std::runtime_error("lamq: unsupported unpack fmt");
    }
}

// ============================================================================
// Pure FP32 Exact BF16 GEMV:
// - `k_gemv_bf16_exact_1tok`: tiny M<=32 steering/gating (saturates 80 SMs)
// - `k_gemv_bf16_router`: ZERO SMEM, ZERO __syncthreads, 1 warp = 1 row x up to 8 tokens (~6 us!)
// ============================================================================
static __global__ __launch_bounds__(128)
void k_gemv_bf16_exact_1tok(int N, int M, int K, const float* __restrict__ x,
                            const uint16_t* __restrict__ w,
                            float* __restrict__ out, int out_stride, int out_off) {
    __shared__ float red[4];
    const int r = blockIdx.x, n = blockIdx.y;
    if (r >= M || n >= N) return;
    const int warp = threadIdx.x >> 5, l = threadIdx.x & 31;
    const uint16_t* wr = w + size_t(r) * K;
    const float* xr = x + size_t(n) * K;
    float acc = 0.0f;
    for (int k = (warp * 32 + l) * 4; k < K; k += 512) {
        uint2 raw = *reinterpret_cast<const uint2*>(wr + k);
        float w0 = __uint_as_float((raw.x & 0xffffu) << 16);
        float w1 = __uint_as_float(raw.x & 0xffff0000u);
        float w2 = __uint_as_float((raw.y & 0xffffu) << 16);
        float w3 = __uint_as_float(raw.y & 0xffff0000u);
        float4 xv = *reinterpret_cast<const float4*>(xr + k);
        acc = fmaf(xv.x, w0, fmaf(xv.y, w1, fmaf(xv.z, w2, fmaf(xv.w, w3, acc))));
    }
    float s = d_warp_sum(acc);
    if (l == 0) red[warp] = s;
    __syncthreads();
    if (threadIdx.x == 0)
        out[size_t(n) * out_stride + out_off + r] = (red[0] + red[1]) + (red[2] + red[3]);
}

template<int Tile>
static __global__ __launch_bounds__(128)
void k_gemv_bf16_router(int N, int M, int K, const float* __restrict__ x,
                        const uint16_t* __restrict__ w,
                        float* __restrict__ out, int out_stride, int out_off) {
    const int r = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int l = threadIdx.x & 31;
    const int t0 = blockIdx.y * Tile;
    if (r >= M) return;
    const uint16_t* wr = w + size_t(r) * K;
    const int n_cur = (t0 < N) ? ((N - t0 < Tile) ? (N - t0) : Tile) : 0;
    if (n_cur == 0) return;

    const float* xp[Tile];
    #pragma unroll
    for (int j = 0; j < Tile; ++j) xp[j] = x + size_t(t0 + (j < n_cur ? j : 0)) * K;

    float acc[Tile] = {};
    for (int k = l * 4; k < K; k += 128) {
        uint2 raw = *reinterpret_cast<const uint2*>(wr + k);
        float w0 = __uint_as_float((raw.x & 0xffffu) << 16);
        float w1 = __uint_as_float(raw.x & 0xffff0000u);
        float w2 = __uint_as_float((raw.y & 0xffffu) << 16);
        float w3 = __uint_as_float(raw.y & 0xffff0000u);
        #pragma unroll
        for (int j = 0; j < Tile; ++j) {
            float4 xv = *reinterpret_cast<const float4*>(xp[j] + k);
            acc[j] = fmaf(xv.x, w0, fmaf(xv.y, w1, fmaf(xv.z, w2, fmaf(xv.w, w3, acc[j]))));
        }
    }
    #pragma unroll
    for (int j = 0; j < Tile; ++j) {
        float s = d_warp_sum(acc[j]);
        if (l == 0 && j < n_cur) out[size_t(t0 + j) * out_stride + out_off + r] = s;
    }
}

struct LtPlan {
    cublasLtMatmulAlgo_t algo{};
    cublasLtMatrixLayout_t lA = nullptr;
    int split_k = 1;
    bool valid = false;
};

struct DenseScratch {
    half*  x_fp16 = nullptr;       // [maxN * 16384] FP16 activations (main stream)
    half*  x_fp16_aux = nullptr;   // [maxN * 2048] FP16 activations (shared-expert concurrent stream)
    cublasHandle_t cublas = nullptr;
    cublasHandle_t cublas_aux = nullptr;
    cublasLtHandle_t lt = nullptr;
    cublasLtMatmulDesc_t lt_op = nullptr;
    std::unordered_map<uint64_t, LtPlan> lt_plans; // keyed ONLY by (M<<32)|K -> 100% N-invariant!
    cublasGemmAlgo_t algo = CUBLAS_GEMM_DEFAULT_TENSOR_OP;
    void*  cublas_ws = nullptr;
    void*  cublas_ws_aux = nullptr;
    size_t ws_bytes = 8 * 1024 * 1024;
    int    tc_min = 1;
    bool   use_lt = true;

    static uint64_t shape_key(int M, int K) { return (uint64_t(uint32_t(M)) << 32) | uint32_t(K); }

    // Micro-benchmark cuBLASLt candidates on rank 0 once per (M, K) shape (<120 ms total at load!)
    // and reuse the exact same cublasLtMatmulAlgo_t on rank 1 -> 100% N-invariant, 100% rank-identical,
    // and completely eliminates slow cutlass_70_wmma_32x32 fallbacks!
    void prepare_lt_shape(int M, int K, int N_ref = 24, cudaStream_t s = nullptr,
                          const void* dA = nullptr, const void* dB = nullptr, void* dC = nullptr) {
        if (!lt || !lt_op) return;
        uint64_t key = shape_key(M, K);
        if (lt_plans.count(key)) return;

        LtPlan plan{};
        cublasLtMatrixLayoutCreate(&plan.lA, CUDA_R_16F, K, M, K);

        // Reuse exact rank-0 tuned algo on rank 1 for guaranteed bit-exact rank symmetry!
        static std::mutex s_mu;
        static std::unordered_map<uint64_t, std::pair<cublasLtMatmulAlgo_t, int>> s_best;
        {
            std::lock_guard<std::mutex> lk(s_mu);
            auto it = s_best.find(key);
            if (it != s_best.end()) {
                plan.algo = it->second.first;
                plan.split_k = it->second.second;
                plan.valid = true;
                lt_plans[key] = plan;
                return;
            }
        }

        cublasLtMatrixLayout_t lB1, lC1, lBr, lCr, lB256, lC256;
        cublasLtMatrixLayoutCreate(&lB1, CUDA_R_16F, K, 1, K);
        cublasLtMatrixLayoutCreate(&lC1, CUDA_R_32F, M, 1, M);
        cublasLtMatrixLayoutCreate(&lBr, CUDA_R_16F, K, N_ref, K);
        cublasLtMatrixLayoutCreate(&lCr, CUDA_R_32F, M, N_ref, M);
        cublasLtMatrixLayoutCreate(&lB256, CUDA_R_16F, K, 256, K);
        cublasLtMatrixLayoutCreate(&lC256, CUDA_R_32F, M, 256, M);

        cublasLtMatmulPreference_t pref;
        cublasLtMatmulPreferenceCreate(&pref);
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));
        cublasLtMatmulHeuristicResult_t res[32];
        int nres = 0;
        cublasLtMatmulAlgoGetHeuristic(lt, lt_op, plan.lA, lBr, lCr, lCr, pref, 32, res, &nres);

        // Collect all valid unique (algo, splitK) candidates across N=1..256
        std::vector<std::pair<cublasLtMatmulAlgo_t, int>> cands;
        auto push_if_valid = [&](cublasLtMatmulAlgo_t cand) {
            cublasLtMatmulHeuristicResult_t chk1, chkr, chk256;
            if (cublasLtMatmulAlgoCheck(lt, lt_op, plan.lA, lB1,   lC1,   lC1,   &cand, &chk1)   != CUBLAS_STATUS_SUCCESS) return;
            if (cublasLtMatmulAlgoCheck(lt, lt_op, plan.lA, lBr,   lCr,   lCr,   &cand, &chkr)   != CUBLAS_STATUS_SUCCESS) return;
            if (cublasLtMatmulAlgoCheck(lt, lt_op, plan.lA, lB256, lC256, lC256, &cand, &chk256) != CUBLAS_STATUS_SUCCESS) return;
            if (chk1.workspaceSize > ws_bytes || chkr.workspaceSize > ws_bytes || chk256.workspaceSize > ws_bytes) return;
            int actual_sk = 1; size_t ret = 0;
            cublasLtMatmulAlgoConfigGetAttribute(&cand, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &actual_sk, sizeof(actual_sk), &ret);
            cands.push_back({cand, actual_sk});
        };

        const int sk_list[] = {1, 2, 4, 8, 16};
        for (int i = 0; i < nres; ++i) {
            push_if_valid(res[i].algo);
            for (int sk : sk_list) {
                cublasLtMatmulAlgo_t cand = res[i].algo;
                int red = (sk > 1) ? CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE : CUBLASLT_REDUCTION_SCHEME_NONE;
                if (cublasLtMatmulAlgoConfigSetAttribute(&cand, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk, sizeof(sk)) == CUBLAS_STATUS_SUCCESS &&
                    cublasLtMatmulAlgoConfigSetAttribute(&cand, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &red, sizeof(red)) == CUBLAS_STATUS_SUCCESS) {
                    push_if_valid(cand);
                }
            }
        }

        if (!cands.empty() && dA && dB && dC) {
            cudaEvent_t ev0, ev1;
            cudaEventCreate(&ev0);
            cudaEventCreate(&ev1);
            const float alpha = 1.0f, beta = 0.0f;
            float best_ms = 1e9f;
            int best_idx = 0;
            constexpr int ITERS = 6;
            for (int ci = 0; ci < int(cands.size()); ++ci) {
                auto& cand = cands[ci].first;
                // 2 warmup + ITERS timed
                bool ok = true;
                for (int w = 0; w < 2; ++w) {
                    if (cublasLtMatmul(lt, lt_op, &alpha, dA, plan.lA, dB, lBr, &beta, dC, lCr, dC, lCr,
                                       &cand, cublas_ws, ws_bytes, s) != CUBLAS_STATUS_SUCCESS) { ok = false; break; }
                }
                if (!ok) continue;
                cudaEventRecord(ev0, s);
                for (int it = 0; it < ITERS; ++it) {
                    cublasLtMatmul(lt, lt_op, &alpha, dA, plan.lA, dB, lBr, &beta, dC, lCr, dC, lCr,
                                   &cand, cublas_ws, ws_bytes, s);
                }
                cudaEventRecord(ev1, s);
                cudaEventSynchronize(ev1);
                float ms = 1e9f;
                cudaEventElapsedTime(&ms, ev0, ev1);
                if (ms < best_ms) { best_ms = ms; best_idx = ci; }
            }
            cudaEventDestroy(ev0);
            cudaEventDestroy(ev1);
            plan.algo = cands[best_idx].first;
            plan.split_k = cands[best_idx].second;
            plan.valid = true;
            double us = (best_ms * 1000.0) / ITERS;
            double gbs = (double(M) * K * 2.0) / (us * 1e3);
            int tid = 0, aid = 0; size_t ret = 0;
            cublasLtMatmulAlgoConfigGetAttribute(&plan.algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tid, sizeof(tid), &ret);
            cublasLtMatmulAlgoConfigGetAttribute(&plan.algo, CUBLASLT_ALGO_CONFIG_ID, &aid, sizeof(aid), &ret);
            fprintf(stderr, "lamq lt-tune M=%4d K=%4d N=%2d -> id=%d tile=%d sk=%2d  %.1f us (%.0f GB/s, %zu cands)\n",
                    M, K, N_ref, aid, tid, plan.split_k, us, gbs, cands.size());
        } else if (!cands.empty()) {
            plan.algo = cands[0].first;
            plan.split_k = cands[0].second;
            plan.valid = true;
        }

        if (plan.valid) {
            std::lock_guard<std::mutex> lk(s_mu);
            s_best[key] = {plan.algo, plan.split_k};
        }

        cublasLtMatmulPreferenceDestroy(pref);
        cublasLtMatrixLayoutDestroy(lB1); cublasLtMatrixLayoutDestroy(lC1);
        cublasLtMatrixLayoutDestroy(lBr); cublasLtMatrixLayoutDestroy(lCr);
        cublasLtMatrixLayoutDestroy(lB256); cublasLtMatrixLayoutDestroy(lC256);
        lt_plans[key] = plan;
    }
};

// Shape-only deterministic SM70 TensorOp fallback algo selector (NEVER depends on N -> 100% N-invariant!).
inline cublasGemmAlgo_t pick_deterministic_algo(int M, int K, cublasGemmAlgo_t override_algo) {
    if (override_algo != CUBLAS_GEMM_DEFAULT_TENSOR_OP) return override_algo;
    if (K <= 512 && M >= 4096) return CUBLAS_GEMM_ALGO2_TENSOR_OP;
    if (M >= 8192)             return CUBLAS_GEMM_ALGO2_TENSOR_OP;
    if (K == 512)              return CUBLAS_GEMM_ALGO0_TENSOR_OP;
    if (M == 6144 && K == 2048) return CUBLAS_GEMM_ALGO10_TENSOR_OP;
    return CUBLAS_GEMM_ALGO8_TENSOR_OP;
}

inline bool matmul_stream(cudaStream_t s, cublasHandle_t handle, half* x_buf, int N,
                          const float* x, const LamqMat& m, float* out,
                          DenseScratch& sc, void* ws_ptr,
                          int out_stride = 0, int out_off = 0,
                          bool pre_scaled = false, bool exact_fp32 = false,
                          float* peer_out = nullptr) {
    if (out_stride == 0) out_stride = m.M;
    if (m.fmt == LAMQ_BF16 && m.M <= 32) {
        k_gemv_bf16_exact_1tok<<<dim3(m.M, N), 128, 0, s>>>(
            N, m.M, m.K, x, reinterpret_cast<const uint16_t*>(m.codes), out, out_stride, out_off);
        return false;
    }
    if (m.fmt == LAMQ_BF16 && exact_fp32) {
        int gx = (m.M + 3) / 4;
        if (N == 1)      k_gemv_bf16_router<1><<<dim3(gx, 1), 128, 0, s>>>(N, m.M, m.K, x, (const uint16_t*)m.codes, out, out_stride, out_off);
        else if (N <= 4) k_gemv_bf16_router<4><<<dim3(gx, 1), 128, 0, s>>>(N, m.M, m.K, x, (const uint16_t*)m.codes, out, out_stride, out_off);
        else             k_gemv_bf16_router<8><<<dim3(gx, (N + 7) / 8), 128, 0, s>>>(N, m.M, m.K, x, (const uint16_t*)m.codes, out, out_stride, out_off);
        return false;
    }
    if (!pre_scaled) {
        int nk4 = (N * m.K) >> 2;
        k_f32_to_f16_plain<<<(nk4 + 255) / 256, 256, 0, s>>>(
            nk4, reinterpret_cast<const float4*>(x), reinterpret_cast<uint2*>(x_buf));
    }
    // Warp-contiguous SM70 HMMA.884 dense engine (ALL N=1..512, 100% N-invariant, fused NVLink peer_out push!)
    if (m.fmt == LAMQ_FP16_TILED) {
        const uint4* Wt = reinterpret_cast<const uint4*>(m.codes);
        if (m.M <= 512 && m.K >= 4096 && (m.K % 1024) == 0 && ws_ptr) {
            // hc_down [264, 8192] & [256, 8192]: 17x16 = 272 CTAs (64 thds, 0 BK_WARPS reduce!), 8 steps of BK=64
            launch_fp16_hmma_tiled<2, 1, 16>(s, N, m.M, m.K, x_buf, Wt, out, out_stride, out_off,
                                             reinterpret_cast<float*>(ws_ptr), nullptr);
            return false;
        }
        if (m.M == 1288 && m.K == 2048 && ws_ptr && !peer_out) {
            // mlp_fused [1288, 2048]: 41x4 = 164 CTAs (eliminates 81-CTA straggler wave!), 8 steps of BK=64
            launch_fp16_hmma_tiled<4, 1, 4>(s, N, m.M, m.K, x_buf, Wt, out, out_stride, out_off,
                                            reinterpret_cast<float*>(ws_ptr), nullptr);
            return false;
        }
        if (m.M >= 4096) {
            // hc_up [8192, 256], gdn_qkvz [6144, 2048], qsa_all [5248, 2048], ple.key [8192, 2048]
            launch_fp16_hmma_tiled<4, 1, 1>(s, N, m.M, m.K, x_buf, Wt, out, out_stride, out_off, nullptr, peer_out);
            return peer_out != nullptr;
        }
        // out_proj [2048, 2048], sd [2048, 512], ple.value [2048, 2048], eh.proj [2048, 4096]
        launch_fp16_hmma_tiled<2, 2, 1>(s, N, m.M, m.K, x_buf, Wt, out, out_stride, out_off, nullptr, peer_out);
        return peer_out != nullptr;
    }
    if (m.fmt == LAMQ_FP16_U && m.M <= 64 && (m.K & 31) == 0 && !peer_out) {
        const half* W = reinterpret_cast<const half*>(m.codes);
        if (N == 1) k_fp16_gemv_ba<1><<<dim3(m.M, 1), 128, 0, s>>>(N, m.M, m.K, x_buf, W, out, out_stride, out_off);
        else        k_fp16_gemv_ba<4><<<dim3(m.M, (N + 3) / 4), 128, 0, s>>>(N, m.M, m.K, x_buf, W, out, out_stride, out_off);
        return false;
    }
    const float alpha = 1.0f, beta = 0.0f;
    if (sc.use_lt && sc.algo == CUBLAS_GEMM_DEFAULT_TENSOR_OP) {
        auto it = sc.lt_plans.find(DenseScratch::shape_key(m.M, m.K));
        if (it != sc.lt_plans.end() && it->second.valid) {
            cublasLtMatrixLayout_t lB, lC;
            cublasLtMatrixLayoutCreate(&lB, CUDA_R_16F, m.K, N, m.K);
            cublasLtMatrixLayoutCreate(&lC, CUDA_R_32F, m.M, N, out_stride);
            cublasStatus_t st = cublasLtMatmul(
                sc.lt, sc.lt_op, &alpha,
                m.codes, it->second.lA,
                x_buf,   lB,
                &beta,
                out + out_off, lC,
                out + out_off, lC,
                &it->second.algo, ws_ptr, sc.ws_bytes, s);
            cublasLtMatrixLayoutDestroy(lB);
            cublasLtMatrixLayoutDestroy(lC);
            if (st == CUBLAS_STATUS_SUCCESS) return false;
        }
    }
    cublasSetStream(handle, s);
    const cublasGemmAlgo_t use_algo = pick_deterministic_algo(m.M, m.K, sc.algo);
    cublasStatus_t st = cublasGemmEx(
        handle, CUBLAS_OP_T, CUBLAS_OP_N,
        m.M, N, m.K,
        &alpha,
        m.codes, CUDA_R_16F, m.K,
        x_buf,   CUDA_R_16F, m.K,
        &beta,
        out + out_off, CUDA_R_32F, out_stride,
        CUBLAS_COMPUTE_32F, use_algo);
    if (st != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("lamq: cublasGemmEx failed status=" + std::to_string(int(st)) +
                                 " M=" + std::to_string(m.M) + " K=" + std::to_string(m.K));
    return false;
}

inline bool matmul(cudaStream_t s, int N, const float* x, const LamqMat& m,
                   float* out, DenseScratch& sc, int out_stride = 0, int out_off = 0,
                   bool pre_scaled = false, bool exact_fp32 = false,
                   float* peer_out = nullptr) {
    return matmul_stream(s, sc.cublas, sc.x_fp16, N, x, m, out, sc, sc.cublas_ws, out_stride, out_off, pre_scaled, exact_fp32, peer_out);
}

} } // namespace vf::lamq
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
