// Parameterized dense-tile scoring op for sparse attention.
// Shapes, tile sizes, storage types, and decode policies are caller supplied.
#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <math_constants.h>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <type_traits>

#ifndef DSA_DENSE_CHECK
#define DSA_DENSE_CHECK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  std::fprintf(stderr, "DSA dense CUDA error %s:%d: %s\n", __FILE__, __LINE__, \
               cudaGetErrorString(e_)); std::exit(2); } } while (0)
#endif

namespace dsa_dense {
namespace wmma = nvcuda::wmma;

__device__ __forceinline__ float dsa_dense_fp8_decode(uint32_t c) {
  const uint32_t abs_c = c & 0x7fu;
  if (abs_c == 0x7fu) return 0.0f;
  const uint32_t sign = (c & 0x80u) << 24;
  const uint32_t exp = abs_c >> 3;
  const uint32_t mant = abs_c & 7u;
  if (exp == 0u) {
    const float f = __int2float_rn((int)mant) * 0.001953125f;
    return __uint_as_float(__float_as_uint(f) | sign);
  }
  return __uint_as_float(sign | ((exp + 120u) << 23) | (mant << 20));
}

__device__ __forceinline__ uint32_t dsa_dense_pack_h2(float a, float b) {
  const __half2 h = __halves2half2(__float2half_rn(a), __float2half_rn(b));
  return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ void dsa_dense_decode16_to_h2(uint4 kb, float sc, uint4& o0, uint4& o1) {
  auto dec4 = [&](uint32_t w, uint32_t& p0, uint32_t& p1) {
    const float f0 = dsa_dense_fp8_decode(w & 0xffu) * sc;
    const float f1 = dsa_dense_fp8_decode((w >> 8) & 0xffu) * sc;
    const float f2 = dsa_dense_fp8_decode((w >> 16) & 0xffu) * sc;
    const float f3 = dsa_dense_fp8_decode(w >> 24) * sc;
    p0 = dsa_dense_pack_h2(f0, f1);
    p1 = dsa_dense_pack_h2(f2, f3);
  };
  dec4(kb.x, o0.x, o0.y);
  dec4(kb.y, o0.z, o0.w);
  dec4(kb.z, o1.x, o1.y);
  dec4(kb.w, o1.z, o1.w);
}

__device__ __forceinline__ uint32_t dsa_dense_ld_cs_u8(const uint8_t* p) {
  uint32_t v;
  asm("ld.global.cs.u8 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

__device__ __forceinline__ float dsa_dense_ld_cs_f32(const float* p) {
  float v;
  asm("ld.global.cs.f32 %0, [%1];" : "=f"(v) : "l"(p));
  return v;
}

// 100% bit-identical fast dense index scorer for BM=64, BN=64, IH=4, ID=128, FP8 keys.
// 8 warps/block (4 in M x 2 in N), decodes 64x128 keys ONCE into smem, stages q in smem (unioned with os -> 35 KB),
// accumulates 4 heads in registers (no score[64*64] smem), 16 warps/SM (was 4 warps/SM).
__global__ void __launch_bounds__(256, 2)
score_dense_fast_kernel(
    const __half* __restrict__ q,
    const uint8_t* __restrict__ key_bytes,
    const float* __restrict__ key_scales,
    const float* __restrict__ weights,
    float* __restrict__ scores,
    float index_scale, int T, int n,
    const int* __restrict__ counts,
    const uint8_t* const* __restrict__ key_ptrs,
    const float* const* __restrict__ scale_ptrs) {
  constexpr int Q_LD = 136, B_LD = 136;
  __shared__ __align__(16) __half btile[64 * B_LD];  // 17,408 B
  __shared__ __align__(16) uint4 u_raw[(64 * Q_LD * sizeof(__half)) / 16];  // 17,408 B (>= 64*64*4)
  __shared__ float wpanel[64 * 4];                   //  1,024 B
  __half* qtile = reinterpret_cast<__half*>(u_raw);
  float* os = reinterpret_cast<float*>(u_raw);

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int warp_m = warp >> 1;  // 0..3 (16 rows each)
  const int warp_n = warp & 1;   // 0..1 (32 cols each)
  const int m0 = blockIdx.x * 64;
  const int n0 = blockIdx.y * 64;
  const int b = blockIdx.z;
  const int n_b = counts ? counts[b] : n;
  const __half* q_b = q + (size_t)b * T * 512;
  const uint8_t* key_bytes_b = key_ptrs ? key_ptrs[b] : key_bytes + (size_t)b * n * 128;
  const float* key_scales_b = scale_ptrs ? scale_ptrs[b] : key_scales + (size_t)b * n;
  const float* weights_b = weights + (size_t)b * T * 4;
  float* scores_b = scores + (size_t)b * T * n;

  // Load weights into smem (256 threads x 1 float)
  {
    const int row = tid >> 2, h = tid & 3, query = m0 + row;
    wpanel[tid] = (query < T) ? (weights_b[(size_t)query * 4 + h] * index_scale) : 0.0f;
  }

  // Decode 64x128 FP8 keys ONCE into btile via uint4 + register FP8 decode
  {
    const int k_row = tid >> 2;  // 0..63
    const int k_seg = tid & 3;   // 0..3 (32 bytes = 2 uint4)
    const int key = n0 + k_row;
    const bool k_ok = (key < n_b);
    uint4 o0 = make_uint4(0, 0, 0, 0), o1 = make_uint4(0, 0, 0, 0);
    uint4 o2 = make_uint4(0, 0, 0, 0), o3 = make_uint4(0, 0, 0, 0);
    if (k_ok) {
      const float sc = key_scales_b[key];
      const uint8_t* kp = key_bytes_b + (size_t)key * 128 + k_seg * 32;
      const uint4 kb0 = *reinterpret_cast<const uint4*>(kp);
      const uint4 kb1 = *reinterpret_cast<const uint4*>(kp + 16);
      dsa_dense_decode16_to_h2(kb0, sc, o0, o1);
      dsa_dense_decode16_to_h2(kb1, sc, o2, o3);
    }
    uint4* dst = reinterpret_cast<uint4*>(&btile[k_row * B_LD + k_seg * 32]);
    dst[0] = o0; dst[1] = o1; dst[2] = o2; dst[3] = o3;
  }

  float total[16];
#pragma unroll
  for (int r = 0; r < 16; ++r) total[r] = 0.0f;

  const int q_row = tid >> 2, q_seg = tid & 3;
  const int gm_ld = m0 + q_row;
  const bool q_ok = (gm_ld < T);
  const int wm_base = warp_m * 16;
  const int wn_base = warp_n * 32;
  const bool active_m = (m0 + wm_base < T);

  __syncthreads();

#pragma unroll
  for (int h = 0; h < 4; ++h) {
    // Stage 64x128 q for head h into qtile (4 uint4 per thread)
    uint4* qdst = reinterpret_cast<uint4*>(&qtile[q_row * Q_LD + q_seg * 32]);
    if (q_ok) {
      const uint4* qsrc = reinterpret_cast<const uint4*>(q_b + (size_t)gm_ld * 512 + h * 128 + q_seg * 32);
      qdst[0] = qsrc[0]; qdst[1] = qsrc[1]; qdst[2] = qsrc[2]; qdst[3] = qsrc[3];
    } else {
      const uint4 z = make_uint4(0, 0, 0, 0);
      qdst[0] = z; qdst[1] = z; qdst[2] = z; qdst[3] = z;
    }
    __syncthreads();

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc0, acc1;
    wmma::fill_fragment(acc0, 0.0f);
    wmma::fill_fragment(acc1, 0.0f);
    if (active_m) {
#pragma unroll
      for (int k = 0; k < 128; k += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb0, fb1;
        wmma::load_matrix_sync(fa, &qtile[wm_base * Q_LD + k], Q_LD);
        wmma::load_matrix_sync(fb0, &btile[(wn_base + 0) * B_LD + k], B_LD);
        wmma::load_matrix_sync(fb1, &btile[(wn_base + 16) * B_LD + k], B_LD);
        wmma::mma_sync(acc0, fa, fb0, acc0);
        wmma::mma_sync(acc1, fa, fb1, acc1);
      }
    }
    __syncthreads();

    wmma::store_matrix_sync(&os[wm_base * 64 + wn_base + 0], acc0, 64, wmma::mem_row_major);
    wmma::store_matrix_sync(&os[wm_base * 64 + wn_base + 16], acc1, 64, wmma::mem_row_major);
    __syncwarp();

#pragma unroll
    for (int r = 0; r < 16; ++r) {
      const float val = os[(wm_base + r) * 64 + wn_base + lane];
      const float w = wpanel[(wm_base + r) * 4 + h];
      total[r] = __fadd_rn(total[r], __fmul_rn(fmaxf(val, 0.0f), w));
    }
    if (h < 3) __syncthreads();
  }

  const int gn = n0 + wn_base + lane;
  if (gn < n_b) {
#pragma unroll
    for (int r = 0; r < 16; ++r) {
      const int gm = m0 + wm_base + r;
      if (gm < T) scores_b[(size_t)gm * n + gn] = total[r];
    }
  }
}

// Compact active small-gap rows (T <= 512, batch == 1) and mark corrected[t] in 1 block (~2 us).
__global__ void rescore_compact_rows_kernel(const float* __restrict__ gaps,
                                            int* __restrict__ corrected,
                                            int* __restrict__ act_buf,
                                            int T, int start, int topk,
                                            float threshold,
                                            const int* __restrict__ starts) {
  __shared__ unsigned s_cnt[8], s_pref[8], s_total;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int base_start = starts ? starts[0] : start;
  if (tid == 0) s_total = 0u;
  __syncthreads();
  for (int base = 0; base < T; base += 256) {
    const int t = base + tid;
    const bool valid = (t < T);
    const bool need = valid && (base_start + t >= topk) && !(gaps[t] >= threshold);
    if (valid) corrected[t] = need ? 1 : 0;
    const unsigned mask = __ballot_sync(0xffffffffu, need);
    if (lane == 0) s_cnt[warp] = __popc(mask);
    __syncthreads();
    if (tid == 0) {
      unsigned p = s_total;
#pragma unroll
      for (int w = 0; w < 8; ++w) { s_pref[w] = p; p += s_cnt[w]; }
      s_total = p;
    }
    __syncthreads();
    if (need) {
      const unsigned idx = s_pref[warp] + __popc(mask & ((1u << lane) - 1u));
      act_buf[1 + idx] = t;
    }
    __syncthreads();
  }
  if (tid == 0) act_buf[0] = (int)s_total;
}

// Batch up to 8 active small-gap prefill rows per block, reading and decoding each FP8 key ONCE across all 8 rows & 4 heads.
// 100% bit-identical to rescore_small_gap_kernel (exact lane+32*r FMA order and warp reduction tree).
__global__ void __launch_bounds__(256)
rescore_small_gap_batch8_kernel(const float* __restrict__ q,
                                const uint8_t* __restrict__ key_bytes,
                                const float* __restrict__ key_scales,
                                const float* __restrict__ weights,
                                float* __restrict__ scores,
                                const int* __restrict__ act_buf,
                                int n, int start, int key_tile, float index_scale,
                                const int* __restrict__ starts,
                                const int* __restrict__ counts,
                                uint8_t* const* __restrict__ key_ptrs,
                                float* const* __restrict__ scale_ptrs) {
  const int num_active = act_buf[0];
  const int g_start = blockIdx.y * 8;
  if (g_start >= num_active) return;
  const int cnt = (num_active - g_start < 8) ? (num_active - g_start) : 8;

  __shared__ float qpanel[8 * 512];
  __shared__ float wpanel[8 * 4];
  __shared__ float s_scores[8][256];
  __shared__ int s_t[8], s_end[8];

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int base_start = starts ? starts[0] : start;
  const int n_b = counts ? counts[0] : n;
  if (tid < cnt) {
    const int t = act_buf[1 + g_start + tid];
    s_t[tid] = t;
    const int p1 = base_start + t + 1;
    s_end[tid] = (p1 < n_b) ? p1 : n_b;
  }
  __syncthreads();

  int end_max = 0;
  for (int r = 0; r < cnt; ++r) end_max = (s_end[r] > end_max) ? s_end[r] : end_max;
  const int tile_base = blockIdx.x * key_tile;
  if (tile_base >= end_max) return;

  for (int r = 0; r < cnt; ++r) {
    const float* qr = q + (size_t)s_t[r] * 512;
    const float* wr = weights + (size_t)s_t[r] * 4;
    qpanel[r * 512 + tid] = qr[tid];
    qpanel[r * 512 + tid + 256] = qr[tid + 256];
    if (tid < 4) wpanel[r * 4 + tid] = wr[tid] * index_scale;
  }
  __syncthreads();

  const uint8_t* key_bytes_row = key_ptrs ? key_ptrs[0] : key_bytes;
  const float* key_scales_row = scale_ptrs ? scale_ptrs[0] : key_scales;

  for (int chunk = 0; chunk < key_tile; chunk += 256) {
    const int j0 = tile_base + chunk + warp * 32;
    if (j0 >= end_max) break;
    const int k_lim = (end_max - j0 < 32) ? (end_max - j0) : 32;
    const float sc_lane = (lane < k_lim) ? dsa_dense_ld_cs_f32(key_scales_row + j0 + lane) : 0.0f;

    for (int k = 0; k < k_lim; ++k) {
      const int j = j0 + k;
      const uint8_t* kp = key_bytes_row + (size_t)j * 128 + lane;
      const uint32_t b0 = dsa_dense_ld_cs_u8(kp);
      const uint32_t b1 = dsa_dense_ld_cs_u8(kp + 32);
      const uint32_t b2 = dsa_dense_ld_cs_u8(kp + 64);
      const uint32_t b3 = dsa_dense_ld_cs_u8(kp + 96);
      const float sc = __shfl_sync(0xffffffffu, sc_lane, k);
      const float kv0 = dsa_dense_fp8_decode(b0) * sc;
      const float kv1 = dsa_dense_fp8_decode(b1) * sc;
      const float kv2 = dsa_dense_fp8_decode(b2) * sc;
      const float kv3 = dsa_dense_fp8_decode(b3) * sc;

      auto eval_row = [&](int r) {
        const float* qt = qpanel + r * 512 + lane;
        float x0 = __fmaf_rn(qt[0 * 128 + 0], kv0, 0.0f);
        x0 = __fmaf_rn(qt[0 * 128 + 32], kv1, x0);
        x0 = __fmaf_rn(qt[0 * 128 + 64], kv2, x0);
        x0 = __fmaf_rn(qt[0 * 128 + 96], kv3, x0);

        float x1 = __fmaf_rn(qt[1 * 128 + 0], kv0, 0.0f);
        x1 = __fmaf_rn(qt[1 * 128 + 32], kv1, x1);
        x1 = __fmaf_rn(qt[1 * 128 + 64], kv2, x1);
        x1 = __fmaf_rn(qt[1 * 128 + 96], kv3, x1);

        float x2 = __fmaf_rn(qt[2 * 128 + 0], kv0, 0.0f);
        x2 = __fmaf_rn(qt[2 * 128 + 32], kv1, x2);
        x2 = __fmaf_rn(qt[2 * 128 + 64], kv2, x2);
        x2 = __fmaf_rn(qt[2 * 128 + 96], kv3, x2);

        float x3 = __fmaf_rn(qt[3 * 128 + 0], kv0, 0.0f);
        x3 = __fmaf_rn(qt[3 * 128 + 32], kv1, x3);
        x3 = __fmaf_rn(qt[3 * 128 + 64], kv2, x3);
        x3 = __fmaf_rn(qt[3 * 128 + 96], kv3, x3);

#pragma unroll
        for (int off = 16; off; off >>= 1) {
          x0 = __fadd_rn(x0, __shfl_xor_sync(0xffffffffu, x0, off));
          x1 = __fadd_rn(x1, __shfl_xor_sync(0xffffffffu, x1, off));
          x2 = __fadd_rn(x2, __shfl_xor_sync(0xffffffffu, x2, off));
          x3 = __fadd_rn(x3, __shfl_xor_sync(0xffffffffu, x3, off));
        }
        if (lane == 0) {
          float acc = __fadd_rn(0.0f, __fmul_rn(fmaxf(x0, 0.0f), wpanel[r * 4 + 0]));
          acc = __fadd_rn(acc, __fmul_rn(fmaxf(x1, 0.0f), wpanel[r * 4 + 1]));
          acc = __fadd_rn(acc, __fmul_rn(fmaxf(x2, 0.0f), wpanel[r * 4 + 2]));
          acc = __fadd_rn(acc, __fmul_rn(fmaxf(x3, 0.0f), wpanel[r * 4 + 3]));
          s_scores[r][warp * 32 + k] = acc;
        }
      };

      if (cnt == 8) {
#pragma unroll
        for (int r = 0; r < 8; ++r) eval_row(r);
      } else {
        for (int r = 0; r < cnt; ++r) eval_row(r);
      }
    }
    __syncwarp();
    const int i = j0 + lane;
    for (int r = 0; r < cnt; ++r) {
      if (i < s_end[r]) scores[(size_t)s_t[r] * n + i] = s_scores[r][warp * 32 + lane];
    }
    __syncwarp();
  }
}

template<class QueryStorage, class QueryDecode>
__global__ void query_to_half_kernel(const QueryStorage* __restrict__ q,
                                     __half* __restrict__ out, size_t count,
                                     QueryDecode decode) {
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
       i < count; i += (size_t)blockDim.x * gridDim.x)
    out[i] = __float2half_rn(decode(q[i]));
}

template<class Format>
inline void launch_query_to_half(const typename Format::QueryStorage* q,
                                 __half* out, int count, cudaStream_t stream = 0) {
  const int blocks = (count + 255) / 256;
  query_to_half_kernel<typename Format::QueryStorage,
                       typename Format::QueryDecode><<<blocks, 256, 0, stream>>>(
      q, out, (size_t)count, typename Format::QueryDecode{});
}

// BM/BN are query/key tile sizes, BK is the packed-key K tile, PBS is its
// padded shared leading dimension.  IH/ID and all storage/format policies are
// template parameters; no model dimensions are embedded in this kernel.
template<int BM, int BN, int BK, int PBS, int IH, int ID, class Format>
__global__ void score_dense_kernel(
    const __half* __restrict__ q,
    const typename Format::KeyStorage* __restrict__ key_bytes,
    const typename Format::ScaleStorage* __restrict__ key_scales,
    const typename Format::WeightStorage* __restrict__ weights,
    float* __restrict__ scores,
    typename Format::KeyDecode key_decode,
    typename Format::WeightDecode weight_decode,
    float index_scale, int T, int n,
    const int* __restrict__ counts,
    const typename Format::KeyStorage* const* __restrict__ key_ptrs,
    const typename Format::ScaleStorage* const* __restrict__ scale_ptrs) {
  static_assert(BM % 32 == 0 && BN % 32 == 0 && BK % 16 == 0 &&
                PBS >= BK && PBS % 16 == 0 && ID % BK == 0,
                "invalid dense score tile geometry");
  constexpr int WM = BM / 32;
  extern __shared__ unsigned char raw_shared[];
  __half* btile = reinterpret_cast<__half*>(raw_shared);
  float* os = reinterpret_cast<float*>(btile + BN * PBS);
  float* score = os + BM * BN;
  float* lut = score + BM * BN;
  float* wpanel = lut + Format::KeyDecode::LUT_SIZE;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int warp_m = warp % WM;
  const int warp_n = warp / WM;
  const int m0 = blockIdx.y * BM;
  const int n0 = blockIdx.x * BN;
  const int b = blockIdx.z;
  const int n_b = counts ? counts[b] : n;
  const __half* q_b = q + (size_t)b * T * IH * ID;
  const auto* key_bytes_b = key_ptrs ? key_ptrs[b] : key_bytes + (size_t)b * n * ID;
  const auto* key_scales_b = scale_ptrs ? scale_ptrs[b] : key_scales + (size_t)b * n;
  const auto* weights_b = weights + (size_t)b * T * IH;
  float* scores_b = scores + (size_t)b * T * n;
  for (int i = tid; i < Format::KeyDecode::LUT_SIZE; i += blockDim.x)
    key_decode.init_lut(i, lut);
  for (int i = tid; i < BM * BN; i += blockDim.x) score[i] = 0.0f;
  for (int i = tid; i < BM * IH; i += blockDim.x) {
    const int row = i / IH, h = i % IH, query = m0 + row;
    wpanel[i] = query < T ? weight_decode(weights_b[(size_t)query * IH + h]) * index_scale : 0.0f;
  }
  __syncthreads();

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[IH][2][2];
  #pragma unroll
  for (int h = 0; h < IH; ++h)
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
      #pragma unroll
      for (int ni = 0; ni < 2; ++ni) wmma::fill_fragment(acc[h][mi][ni], 0.0f);

  // Decode each key tile once, then reuse its B fragments for every index head.
  for (int kt = 0; kt < ID / BK; ++kt) {
    for (int i = tid; i < BN * BK; i += blockDim.x) {
      const int row = i / BK, d = i % BK, key = n0 + row;
      const float x = key < n_b ?
          key_decode(key_bytes_b[(size_t)key * ID + kt * BK + d], key_scales_b[key], lut) : 0.0f;
      btile[row * PBS + d] = __float2half_rn(x);
    }
    __syncthreads();
    #pragma unroll
    for (int kk = 0; kk < BK; kk += 16) {
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b[2];
      #pragma unroll
      for (int ni = 0; ni < 2; ++ni)
        wmma::load_matrix_sync(b[ni], btile + (warp_n * 32 + ni * 16) * PBS + kk, PBS);
      #pragma unroll
      for (int h = 0; h < IH; ++h) {
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          const int gm = m0 + warp_m * 32 + mi * 16;
          if (gm < T) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
            if (gm + 16 <= T) {
              const __half* ap = q_b + (size_t)gm * IH * ID + h * ID + kt * BK + kk;
              wmma::load_matrix_sync(a, ap, IH * ID);
            } else {
              // Partial tail tile: stage valid rows into unused `os` scratch to avoid OOB reads.
              __half* atile = reinterpret_cast<__half*>(os) + warp * 256;
              const int lane = tid & 31;
              const int valid_rows = T - gm;
              for (int idx = lane; idx < 256; idx += 32) {
                const int r = idx >> 4, c = idx & 15;
                atile[idx] = (r < valid_rows)
                    ? q_b[(size_t)(gm + r) * IH * ID + h * ID + kt * BK + kk + c]
                    : __float2half_rn(0.0f);
              }
              __syncwarp();
              wmma::load_matrix_sync(a, atile, 16);
              __syncwarp();
            }
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni)
              wmma::mma_sync(acc[h][mi][ni], a, b[ni], acc[h][mi][ni]);
          }
        }
      }
    }
    __syncthreads();
  }

  // ReLU and the per-head weights are applied only after the complete dot.
  #pragma unroll
  for (int h = 0; h < IH; ++h) {
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
      #pragma unroll
      for (int ni = 0; ni < 2; ++ni)
        wmma::store_matrix_sync(os + (warp_m * 32 + mi * 16) * BN +
                                    warp_n * 32 + ni * 16,
                                acc[h][mi][ni], BN, wmma::mem_row_major);
    __syncthreads();
    for (int i = tid; i < BM * BN; i += blockDim.x) {
      const int row = i / BN;
      score[i] = __fadd_rn(score[i], __fmul_rn(fmaxf(os[i], 0.0f), wpanel[row * IH + h]));
    }
    __syncthreads();
  }
  for (int i = tid; i < BM * BN; i += blockDim.x) {
    const int row = i / BN, col = i % BN;
    const int query = m0 + row, key = n0 + col;
    if (query < T && key < n_b) scores_b[(size_t)query * n + key] = score[i];
  }
}

template<int BM, int BN, int BK, int PBS, int IH, int ID, class Format>
inline void launch_score_dense(const __half* q,
                               const typename Format::KeyStorage* key_bytes,
                               const typename Format::ScaleStorage* key_scales,
                               const typename Format::WeightStorage* weights,
                               float* scores, int T, int n, float index_scale,
                               cudaStream_t stream = 0, int batch = 1,
                               const int* counts = nullptr,
                               const typename Format::KeyStorage* const* key_ptrs = nullptr,
                               const typename Format::ScaleStorage* const* scale_ptrs = nullptr) {
  if constexpr (BM == 64 && BN == 64 && IH == 4 && ID == 128 &&
                std::is_same_v<typename Format::KeyStorage, uint8_t> &&
                std::is_same_v<typename Format::ScaleStorage, float> &&
                std::is_same_v<typename Format::WeightStorage, float>) {
    dim3 grid((T + 63) / 64, (n + 63) / 64, batch);
    score_dense_fast_kernel<<<grid, 256, 0, stream>>>(
        q, key_bytes, key_scales, weights, scores, index_scale, T, n, counts, key_ptrs, scale_ptrs);
    return;
  }
  constexpr int threads = (BM / 32) * (BN / 32) * 32;
  constexpr int LUT_SIZE = Format::KeyDecode::LUT_SIZE;
  constexpr size_t shared_bytes = (size_t)BN * PBS * sizeof(__half) +
      (size_t)(2 * BM * BN + BM * IH + LUT_SIZE) * sizeof(float);
  auto kernel = score_dense_kernel<BM, BN, BK, PBS, IH, ID, Format>;
  static bool done[16] = {};
  int device = 0;
  DSA_DENSE_CHECK(cudaGetDevice(&device));
  if (!done[device]) {
    DSA_DENSE_CHECK(cudaFuncSetAttribute(kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes));
    done[device] = true;
  }
  dim3 grid((n + BN - 1) / BN, (T + BM - 1) / BM, batch);
  kernel<<<grid, threads, shared_bytes, stream>>>(
      q, key_bytes, key_scales, weights, scores,
      typename Format::KeyDecode{}, typename Format::WeightDecode{},
      index_scale, T, n, counts, key_ptrs, scale_ptrs);
}
// Cut-gap measurement for the exact-rescore path.  The selected mask is a
// shared bitset; topk and all tensor sizes are runtime parameters.
__global__ void cut_gap_kernel(const float* __restrict__ scores,
                               const int* __restrict__ ids, float* __restrict__ gaps,
                               int T, int n, int start, int topk,
                               const int* __restrict__ starts,
                               const int* __restrict__ counts) {
  extern __shared__ unsigned selected_words[];
  __shared__ float s_min[8], s_max[8];
  __shared__ float s_result;
  const int b = blockIdx.y, t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int row = b * T + t;
  const int pos = (starts ? starts[b] : start) + t;
  const int n_b = counts ? counts[b] : n;
  const float* score_row = scores + (size_t)row * n;
  const int* id_row = ids + (size_t)row * topk;
  float* gap_row = gaps + row;
  if (pos < topk) {
    if (tid == 0) gap_row[0] = CUDART_INF_F;
    return;
  }
  const int limit = (pos + 1 < n_b) ? (pos + 1) : n_b;
  constexpr int CHUNK_KEYS = 524288;            // 64 KiB bitset — fits SM70 96 KiB limit for arbitrary n
  float lo = CUDART_INF_F, hi = -CUDART_INF_F;
  for (int base = 0; base < limit; base += CHUNK_KEYS) {
    const int pass_end = (base + CHUNK_KEYS < limit) ? (base + CHUNK_KEYS) : limit;
    const int pass_words = ((pass_end - base) + 31) >> 5;
    for (int i = tid; i < pass_words; i += blockDim.x) selected_words[i] = 0;
    __syncthreads();
    for (int j = tid; j < topk; j += blockDim.x) {
      const int id = id_row[j];
      if (id >= base && id < pass_end) {
        const int rel = id - base;
        atomicOr(&selected_words[rel >> 5], 1u << (rel & 31));
      }
    }
    __syncthreads();
    for (int i = base + tid; i < pass_end; i += blockDim.x) {
      const int rel = i - base;
      const float s = score_row[i];
      if ((selected_words[rel >> 5] >> (rel & 31)) & 1u) lo = fminf(lo, s);
      else hi = fmaxf(hi, s);
    }
    __syncthreads();
  }
  #pragma unroll
  for (int off = 16; off; off >>= 1) {
    lo = fminf(lo, __shfl_xor_sync(0xffffffffu, lo, off));
    hi = fmaxf(hi, __shfl_xor_sync(0xffffffffu, hi, off));
  }
  if (lane == 0) { s_min[warp] = lo; s_max[warp] = hi; }
  __syncthreads();
  if (tid == 0) {
    float a = s_min[0], b = s_max[0];
    #pragma unroll
    for (int w = 1; w < 8; ++w) { a = fminf(a, s_min[w]); b = fmaxf(b, s_max[w]); }
    s_result = a - b;
  }
  __syncthreads();
  if (tid == 0) gap_row[0] = s_result;
}

inline void launch_cut_gap(const float* scores, const int* ids, float* gaps,
                           int T, int n, int start, int topk, cudaStream_t stream = 0,
                           int batch = 1, const int* starts = nullptr,
                           const int* counts = nullptr) {
  const int words = (n > 524288) ? (524288 >> 5) : ((n + 31) >> 5);
  const size_t bytes = (size_t)words * sizeof(unsigned);
  static bool done[16] = {};
  int device = 0;
  DSA_DENSE_CHECK(cudaGetDevice(&device));
  if (!done[device]) {
    DSA_DENSE_CHECK(cudaFuncSetAttribute(cut_gap_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize, 90 * 1024));
    done[device] = true;
  }
  dim3 grid(T, batch);
  cut_gap_kernel<<<grid, 256, bytes, stream>>>(scores, ids, gaps, T, n, start, topk, starts, counts);
}

// Recompute only queries with a small cut gap, using the baseline FP32 warp
// reduction.  Query/key/weight storage and decoding remain format parameters.
template<int IH, int ID, class Format>
__global__ void rescore_small_gap_kernel(const typename Format::QueryStorage* __restrict__ q,
                                         const typename Format::KeyStorage* __restrict__ key_bytes,
                                         const typename Format::ScaleStorage* __restrict__ key_scales,
                                         const typename Format::WeightStorage* __restrict__ weights,
                                         float* __restrict__ scores,
                                         const float* __restrict__ gaps,
                                         int* __restrict__ corrected,
                                         int T, int n, int start, int topk, int key_tile,
                                         float threshold, float index_scale,
                                         const int* __restrict__ starts,
                                         const int* __restrict__ fallback,
                                         const int* __restrict__ counts,
                                         typename Format::KeyStorage* const* __restrict__ key_ptrs,
                                         typename Format::ScaleStorage* const* __restrict__ scale_ptrs,
                                         typename Format::QueryDecode query_decode,
                                         typename Format::KeyDecode key_decode,
                                         typename Format::WeightDecode weight_decode) {
  __shared__ float lut[Format::KeyDecode::LUT_SIZE];
  __shared__ float qpanel[IH * ID];
  __shared__ float wpanel[IH];
  const int tile = blockIdx.x, t = blockIdx.y, b = blockIdx.z;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int row = b * T + t;
  const int pos = (starts ? starts[b] : start) + t;
  const int n_b = counts ? counts[b] : n;
  if (fallback && fallback[row] == 0) return;
  const auto* q_row = q + (size_t)row * IH * ID;
  const auto* key_bytes_row = key_ptrs ? key_ptrs[b] : key_bytes + (size_t)b * n * ID;
  const auto* key_scales_row = scale_ptrs ? scale_ptrs[b] : key_scales + (size_t)b * n;
  const auto* weights_row = weights + (size_t)row * IH;
  float* score_row = scores + (size_t)row * n;
  const float* gap_row = gaps + row;
  int* corrected_row = corrected + row;
  if (pos < topk || gap_row[0] >= threshold) {
    if (tile == 0 && tid == 0) corrected_row[0] = 0;
    return;
  }
  for (int i = tid; i < Format::KeyDecode::LUT_SIZE; i += blockDim.x)
    key_decode.init_lut(i, lut);
  for (int i = tid; i < IH * ID; i += blockDim.x)
    qpanel[i] = query_decode(q_row[i]);
  if (tid < IH) wpanel[tid] = weight_decode(weights_row[tid]) * index_scale;
  __syncthreads();
  // Eight warps independently score keys.  Each key's bytes are decoded once
  // per lane and reused across all four heads before the baseline warp reduce.
  for (int j = tile * key_tile + warp; j <= pos && j < n_b && j < (tile + 1) * key_tile; j += 8) {
    float kv[IH][4];
    #pragma unroll
    for (int h = 0; h < IH; ++h)
      #pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int d = lane + 32 * r;
        kv[h][r] = key_decode(key_bytes_row[(size_t)j * ID + d], key_scales_row[j], lut);
      }
    float acc = 0.0f;
    #pragma unroll
    for (int h = 0; h < IH; ++h) {
      float x = 0.0f;
      #pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int d = lane + 32 * r;
        x = __fmaf_rn(qpanel[h * ID + d], kv[h][r], x);
      }
      #pragma unroll
      for (int off = 16; off; off >>= 1)
        x = __fadd_rn(x, __shfl_xor_sync(0xffffffffu, x, off));
      if (lane == 0) acc = __fadd_rn(acc, __fmul_rn(fmaxf(x, 0.0f), wpanel[h]));
    }
    if (lane == 0) score_row[j] = acc;
  }
  if (tile == 0 && tid == 0) corrected_row[0] = 1;
}

template<int IH, int ID, class Format>
inline void launch_rescore_small_gap(const typename Format::QueryStorage* q,
                                     const typename Format::KeyStorage* key_bytes,
                                     const typename Format::ScaleStorage* key_scales,
                                     const typename Format::WeightStorage* weights,
                                     float* scores, const float* gaps, int* corrected,
                                     int T, int n, int start, int topk,
                                     float threshold, float index_scale,
                                     cudaStream_t stream = 0, int batch = 1,
                                     const int* starts = nullptr, int key_tile = 1024,
                                     const int* fallback = nullptr, const int* counts = nullptr,
                                     typename Format::KeyStorage* const* key_ptrs = nullptr,
                                     typename Format::ScaleStorage* const* scale_ptrs = nullptr,
                                     int longest = 0) {  // keys in the longest conversation; 0: n.  No blocks beyond it.
  if constexpr (IH == 4 && ID == 128 &&
                std::is_same_v<typename Format::QueryStorage, float> &&
                std::is_same_v<typename Format::KeyStorage, uint8_t> &&
                std::is_same_v<typename Format::ScaleStorage, float> &&
                std::is_same_v<typename Format::WeightStorage, float>) {
    if (batch == 1 && !fallback && T > 0 && T <= 512) {
      static int* d_act_buf[16] = {};
      int dev = 0;
      DSA_DENSE_CHECK(cudaGetDevice(&dev));
      if (!d_act_buf[dev]) DSA_DENSE_CHECK(cudaMalloc(&d_act_buf[dev], 520 * sizeof(int)));
      rescore_compact_rows_kernel<<<1, 256, 0, stream>>>(
          gaps, corrected, d_act_buf[dev], T, start, topk, threshold, starts);
      const int n_lim = longest ? longest : n;
      const int kt = 1024;
      dim3 grid((n_lim + kt - 1) / kt, (T + 7) / 8);
      rescore_small_gap_batch8_kernel<<<grid, 256, 0, stream>>>(
          q, key_bytes, key_scales, weights, scores, d_act_buf[dev],
          n, start, kt, index_scale, starts, counts, key_ptrs, scale_ptrs);
      return;
    }
  }
  dim3 grid(((longest ? longest : n) + key_tile - 1) / key_tile, T, batch);
  rescore_small_gap_kernel<IH, ID, Format><<<grid, 256, 0, stream>>>(
      q, key_bytes, key_scales, weights, scores, gaps, corrected,
      T, n, start, topk, key_tile, threshold, index_scale, starts, fallback, counts, key_ptrs, scale_ptrs,
      typename Format::QueryDecode{}, typename Format::KeyDecode{},
      typename Format::WeightDecode{});
}
} // namespace dsa_dense
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
