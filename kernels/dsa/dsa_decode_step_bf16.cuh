// Batched T=1 DSA mixer step for a BF16-K/V variant (MTP draft head):
// post-attention-norm input -> indexer -> top-k -> sparse attention -> WO,
// for B conversations with independent key counts.  The attention K/V store
// is BF16 [max_keys][ad] (no scales); the indexer keys are FP8-rounded values
// stored as BF16 [max_keys][id] (no scales).  Weights use DenseWeight (lm6 or
// lm8) and BF16 small projections.  Frozen separately from dsa_decode_step.cuh.
//
// Setup (once per device / graph key):
//   size_t bytes = dsa_decode::dsa_decode_workspace_bytes(B, max_keys, shape);
//   void* arena = nullptr; cudaMalloc(&arena, bytes);        // setup only
//   auto* ws = dsa_decode::dsa_decode_init(B, max_keys, shape, arena, bytes);
//   // build weight/state pointer arrays (device memory) here
//
// Step (no allocation, no host synchronization, no host reads):
//   dsa_decode::dsa_decode_step(ws, weights, state, output, stream);
//
// All changing values (positions, key counts, cache pointers, previous ids)
// live in device memory. Launch geometry depends only on B, max_keys and shape.
// Every workspace region has a 256-byte guard after it; dsa_decode_check_guards
// checks them (host helper for tests/setup only, not for replay).
#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <math_constants.h>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include "common.cuh"
#include "dense.cuh"
#include "dsa_dense.cuh"

#ifndef DSA_STEP_CHECK
#define DSA_STEP_CHECK(x)                                                     \
  do {                                                                        \
    cudaError_t e_ = (x);                                                     \
    if (e_ != cudaSuccess) {                                                  \
      std::fprintf(stderr, "DSA step CUDA error %s:%d: %s\n", __FILE__,       \
                   __LINE__, cudaGetErrorString(e_));                         \
      std::exit(2);                                                           \
    }                                                                         \
  } while (0)
#endif

namespace dsa_decode_bf16 {

using ::DenseWeight; // also visible as dsa_decode_bf16::DenseWeight
namespace wmma = nvcuda::wmma;

struct DsaDecodeShape {
  int topk = 2048;
  int ih = 4, id = 128;
  int ah = 16, ad = 256;
  int model_dim = 3072;
  int scale_block = 128; // E4M3 scale block size (format parameter)
  float index_scale = 0.04419417382415922f;
  float attn_scale = 0.0625f;
  float norm_eps = 1.0e-6f;
};

struct DsaDecodePackedWeight {
  DenseWeight dense; // codes, scales, table16, rows, cols, rate (lm8/lm6)
  const int8_t* signs = nullptr;
  const int8_t* B = nullptr; // Paley matrix when !p_pow2
  int H = 1, P = 1;
  bool p_pow2 = true;
};

// att_out is attention output BEFORE wo; wo_out is AFTER wo (BF16).
struct DsaDecodeWeights {
  const uint16_t *wk = nullptr, *wv = nullptr;
  const uint16_t *index_k = nullptr, *index_q = nullptr, *weights = nullptr;
  const uint16_t *q_norm_w = nullptr, *q_norm_b = nullptr;
  const uint16_t *k_norm_w = nullptr, *k_norm_b = nullptr;
  DsaDecodePackedWeight wq, wo;
};

struct DsaDecodeState {
  const uint16_t* x = nullptr;        // [B, model_dim] BF16
  int* key_counts = nullptr;          // [B] updated in place to pos+1; optional
  const int* positions = nullptr;     // [B] device, current position per conv
  uint16_t* const* index_k_ptrs = nullptr;  // [B] device ptr array -> BF16 [max_keys][id]
  uint16_t* const* attn_k_ptrs = nullptr;   // [B] -> BF16 [max_keys][ad]
  uint16_t* const* attn_v_ptrs = nullptr;   // [B] -> BF16 [max_keys][ad]
  int* previous_ids = nullptr;        // optional [B*topk], read+updated in place
};

struct DsaDecodeOutput {
  uint16_t* wo_out = nullptr;         // [B, model_dim] BF16 required
  float* att_out = nullptr;           // optional [B, ah*ad] FP32
  int* selected_ids = nullptr;        // optional [B*topk]
};

static constexpr size_t DSA_DECODE_GUARD_BYTES = 256;
static constexpr int DSA_DECODE_MAX_GUARDS = 40;

struct DsaDecodeWorkspace {
  int B = 0, max_keys = 0, topk = 0;
  DsaDecodeShape shape{};
  void* arena = nullptr;
  size_t arena_bytes = 0;

  float *iq = nullptr, *wfloat = nullptr, *aq = nullptr;
  uint16_t *wk = nullptr, *wv = nullptr, *index_k = nullptr, *index_q = nullptr;
  uint16_t *weights = nullptr, *q_norm = nullptr, *index_k_norm = nullptr;
  uint16_t *att_bf16 = nullptr, *dense_out = nullptr;
  float *att_float = nullptr, *scores = nullptr, *gaps = nullptr;
  float *seed_thresholds = nullptr, *logits = nullptr;
  int *ids = nullptr, *corrected = nullptr, *candidate_map = nullptr;
  int *fallback = nullptr, *candidate_count = nullptr, *counts = nullptr;
  __half *probs = nullptr, *z = nullptr;
  float *zscale = nullptr;

  int guard_count = 0;
  size_t guard_offset[DSA_DECODE_MAX_GUARDS]{};
  size_t guard_length[DSA_DECODE_MAX_GUARDS]{};
};

struct DsaDecodeLayout {
  size_t total = 0;
  size_t q_norm = 0, index_k = 0, index_k_norm = 0, index_q = 0, weights = 0;
  size_t wk = 0, wv = 0;
  size_t aq = 0, iq = 0, wfloat = 0, z = 0, zscale = 0, dense_out = 0;
  size_t att_bf16 = 0, att_float = 0, scores = 0, ids = 0, logits = 0, probs = 0;
  size_t gaps = 0, corrected = 0, candidate_map = 0, fallback = 0;
  size_t candidate_count = 0, counts = 0, seed_thresholds = 0;
  int guard_count = 0;
  size_t guard_offset[DSA_DECODE_MAX_GUARDS]{};
  size_t guard_length[DSA_DECODE_MAX_GUARDS]{};
};

inline size_t dsa_align(size_t x, size_t alignment = 256) {
  return (x + alignment - 1) & ~(alignment - 1);
}

inline size_t dsa_layout_alloc(DsaDecodeLayout& l, size_t bytes) {
  const size_t off = dsa_align(l.total, 256);
  if (bytes == 0) bytes = 1;
  const size_t guard_off = off + bytes;
  if (l.guard_count < DSA_DECODE_MAX_GUARDS) {
    l.guard_offset[l.guard_count] = guard_off;
    l.guard_length[l.guard_count] = DSA_DECODE_GUARD_BYTES;
    l.guard_count++;
  }
  l.total = guard_off + DSA_DECODE_GUARD_BYTES;
  return off;
}

inline DsaDecodeLayout dsa_decode_layout(int B, int max_keys,
                                         const DsaDecodeShape& shape) {
  if (B < 1 || max_keys < 1 || shape.topk < 1 || shape.ih < 1 ||
      shape.id < 1 || shape.ah < 1 || shape.ad < 1 || shape.model_dim < 1 ||
      shape.scale_block < 1 || (shape.ad % shape.scale_block) != 0 ||
      shape.id != 128 || shape.ih != 4 || shape.scale_block != 128 ||
      (shape.topk % 16) != 0 || (shape.ad % 64) != 0 ||
      (shape.ah * shape.ad) % 8 != 0) {
    std::fprintf(stderr, "dsa_decode_layout: invalid/unsupported geometry B=%d max_keys=%d\n",
                 B, max_keys);
    std::exit(2);
  }
  DsaDecodeLayout l;
  const size_t rows = (size_t)B;
  const size_t ah_ad = (size_t)shape.ah * shape.ad;
  const size_t max_width = (size_t)shape.model_dim > ah_ad ?
                           (size_t)shape.model_dim : ah_ad;
  l.q_norm = dsa_layout_alloc(l, rows * shape.model_dim * sizeof(uint16_t));
  l.index_k = dsa_layout_alloc(l, rows * shape.id * sizeof(uint16_t));
  l.index_k_norm = dsa_layout_alloc(l, rows * shape.id * sizeof(uint16_t));
  l.index_q = dsa_layout_alloc(l, rows * shape.ih * shape.id * sizeof(uint16_t));
  l.weights = dsa_layout_alloc(l, rows * shape.ih * sizeof(uint16_t));
  l.wk = dsa_layout_alloc(l, rows * shape.ad * sizeof(uint16_t));
  l.wv = dsa_layout_alloc(l, rows * shape.ad * sizeof(uint16_t));
  l.aq = dsa_layout_alloc(l, rows * ah_ad * sizeof(float));
  l.iq = dsa_layout_alloc(l, rows * shape.ih * shape.id * sizeof(float));
  l.wfloat = dsa_layout_alloc(l, rows * shape.ih * sizeof(float));
  l.z = dsa_layout_alloc(l, rows * max_width * sizeof(__half));
  l.zscale = dsa_layout_alloc(l, rows * sizeof(float));
  l.dense_out = dsa_layout_alloc(l, rows * max_width * sizeof(uint16_t));
  l.att_bf16 = dsa_layout_alloc(l, rows * ah_ad * sizeof(uint16_t));
  l.att_float = dsa_layout_alloc(l, rows * ah_ad * sizeof(float));
  l.scores = dsa_layout_alloc(l, rows * (size_t)max_keys * sizeof(float));
  l.ids = dsa_layout_alloc(l, rows * shape.topk * sizeof(int));
  l.logits = dsa_layout_alloc(l, rows * shape.ah * (size_t)shape.topk * sizeof(float));
  l.probs = dsa_layout_alloc(l, rows * shape.ah * (size_t)shape.topk * sizeof(__half));
  l.gaps = dsa_layout_alloc(l, rows * sizeof(float));
  l.corrected = dsa_layout_alloc(l, rows * sizeof(int));
  l.candidate_map = dsa_layout_alloc(l, rows * (size_t)max_keys * sizeof(int));
  l.fallback = dsa_layout_alloc(l, rows * sizeof(int));
  l.candidate_count = dsa_layout_alloc(l, rows * sizeof(int));
  l.counts = dsa_layout_alloc(l, rows * sizeof(int));
  l.seed_thresholds = dsa_layout_alloc(l, rows * sizeof(float));
  return l;
}

inline size_t dsa_decode_workspace_bytes(int B, int max_keys,
                                         const DsaDecodeShape& shape) {
  return dsa_decode_layout(B, max_keys, shape).total;
}

inline DsaDecodeWorkspace* dsa_decode_init(int B, int max_keys,
                                           const DsaDecodeShape& shape,
                                           void* arena, size_t arena_bytes) {
  const DsaDecodeLayout l = dsa_decode_layout(B, max_keys, shape);
  if (!arena || arena_bytes < l.total) {
    std::fprintf(stderr, "dsa_decode_init: arena too small (%zu < %zu)\n",
                 arena_bytes, l.total);
    return nullptr;
  }
  DsaDecodeWorkspace* ws = new DsaDecodeWorkspace();
  ws->B = B;
  ws->max_keys = max_keys;
  ws->topk = shape.topk;
  ws->shape = shape;
  ws->arena = arena;
  ws->arena_bytes = l.total;
  char* base = static_cast<char*>(arena);
  ws->q_norm = reinterpret_cast<uint16_t*>(base + l.q_norm);
  ws->index_k = reinterpret_cast<uint16_t*>(base + l.index_k);
  ws->index_k_norm = reinterpret_cast<uint16_t*>(base + l.index_k_norm);
  ws->index_q = reinterpret_cast<uint16_t*>(base + l.index_q);
  ws->weights = reinterpret_cast<uint16_t*>(base + l.weights);
  ws->wk = reinterpret_cast<uint16_t*>(base + l.wk);
  ws->wv = reinterpret_cast<uint16_t*>(base + l.wv);
  ws->aq = reinterpret_cast<float*>(base + l.aq);
  ws->iq = reinterpret_cast<float*>(base + l.iq);
  ws->wfloat = reinterpret_cast<float*>(base + l.wfloat);
  ws->z = reinterpret_cast<__half*>(base + l.z);
  ws->zscale = reinterpret_cast<float*>(base + l.zscale);
  ws->dense_out = reinterpret_cast<uint16_t*>(base + l.dense_out);
  ws->att_bf16 = reinterpret_cast<uint16_t*>(base + l.att_bf16);
  ws->att_float = reinterpret_cast<float*>(base + l.att_float);
  ws->scores = reinterpret_cast<float*>(base + l.scores);
  ws->ids = reinterpret_cast<int*>(base + l.ids);
  ws->logits = reinterpret_cast<float*>(base + l.logits);
  ws->probs = reinterpret_cast<__half*>(base + l.probs);
  ws->gaps = reinterpret_cast<float*>(base + l.gaps);
  ws->corrected = reinterpret_cast<int*>(base + l.corrected);
  ws->candidate_map = reinterpret_cast<int*>(base + l.candidate_map);
  ws->fallback = reinterpret_cast<int*>(base + l.fallback);
  ws->candidate_count = reinterpret_cast<int*>(base + l.candidate_count);
  ws->counts = reinterpret_cast<int*>(base + l.counts);
  ws->seed_thresholds = reinterpret_cast<float*>(base + l.seed_thresholds);
  ws->guard_count = l.guard_count;
  for (int i = 0; i < l.guard_count; ++i) {
    ws->guard_offset[i] = l.guard_offset[i];
    ws->guard_length[i] = l.guard_length[i];
    DSA_STEP_CHECK(cudaMemset(base + l.guard_offset[i], 0xA5,
                              l.guard_length[i]));
  }
  DSA_STEP_CHECK(cudaMemset(ws->gaps, 0, (size_t)B * sizeof(float)));
  vf_dense_init();
  return ws;
}

inline void dsa_decode_destroy(DsaDecodeWorkspace* ws) { delete ws; }

// Host helper for tests/setup: counts guard bytes that no longer read 0xA5.
// Not graph-safe (copies from device); never call inside a captured step.
inline size_t dsa_decode_check_guards(const DsaDecodeWorkspace* ws) {
  size_t bad = 0;
  unsigned char buf[DSA_DECODE_GUARD_BYTES];
  for (int i = 0; i < ws->guard_count; ++i) {
    const size_t n = ws->guard_length[i];
    DSA_STEP_CHECK(cudaMemcpy(buf, static_cast<char*>(ws->arena) +
                              ws->guard_offset[i], n, cudaMemcpyDeviceToHost));
    for (size_t j = 0; j < n; ++j)
      if (buf[j] != 0xA5) ++bad;
  }
  return bad;
}

// ---------------------------------------------------------------------------
// Device helpers
// ---------------------------------------------------------------------------
__host__ __device__ inline float e4m3_value(unsigned b) {
  const unsigned sign = b & 0x80u;
  const unsigned e = (b >> 3) & 15u;
  const unsigned m = b & 7u;
  if (e == 15 && m == 7) return 0.0f;
  const float v = e == 0 ? (float)m * 0.001953125f
                         : (float)(8 + m) * exp2f((float)e - 10.0f);
  return sign ? -v : v;
}

__device__ __forceinline__ unsigned dsa_order_key(float x) {
  unsigned bits = __float_as_uint(x);
  if ((bits & 0x7fffffffu) == 0) bits = 0;
  return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

struct E4M3Format {
  static constexpr int LUT_SIZE = 127;
  static constexpr int BLOCK = 128; // scale block width for this format
  __device__ static float value(unsigned code) { return e4m3_value(code); }
  __device__ static unsigned quantize(float z, const float* lut) {
    const bool negative = (__float_as_uint(z) & 0x80000000u) != 0;
    float a = fabsf(z);
    if (a > 448.0f) a = 448.0f;
    int lo = 0, hi = 126;
    while (lo < hi) {
      const int mid = (lo + hi) >> 1;
      if (lut[mid] < a) lo = mid + 1;
      else hi = mid;
    }
    const int upper = lo;
    int chosen;
    if (upper == 0 || lut[upper] == a) chosen = upper;
    else {
      const int lower = upper - 1;
      const float dl = a - lut[lower], du = lut[upper] - a;
      if (dl < du) chosen = lower;
      else if (du < dl) chosen = upper;
      else chosen = (lower & 1) == 0 ? lower : upper;
    }
    return negative ? (chosen | 0x80) : chosen;
  }
};

struct IdentityQueryDecode {
  __device__ __forceinline__ float operator()(float x) const { return x; }
};
struct DsaFP8KeyDecode {
  static constexpr int LUT_SIZE = 256;
  __device__ __forceinline__ void init_lut(int i, float* lut) const {
    lut[i] = e4m3_value((unsigned)i);
  }
  __device__ __forceinline__ float operator()(uint8_t code, float scale,
                                              const float* lut) const {
    return lut[code] * scale;
  }
};
struct IdentityWeightDecode {
  __device__ __forceinline__ float operator()(float x) const { return x; }
};
struct DsaFP8Format {
  using QueryStorage = float;
  using KeyStorage = uint8_t;
  using ScaleStorage = float;
  using WeightStorage = float;
  using QueryDecode = IdentityQueryDecode;
  using KeyDecode = DsaFP8KeyDecode;
  using WeightDecode = IdentityWeightDecode;
};

__device__ __forceinline__ float bf16_decode(uint16_t x) {
  return __uint_as_float((uint32_t)x << 16);
}
struct Bf16Decode {
  __device__ __forceinline__ float operator()(uint16_t x) const {
    return bf16_decode(x);
  }
};

template<int WIDTH, class InputStorage, class InputDecode, class Fp8Format>
__device__ void fp8_round_row_device(const InputStorage* __restrict__ input,
                                     uint8_t* __restrict__ packed,
                                     float* __restrict__ scale_out,
                                     float* __restrict__ dequant,
                                     float* vals, float* lut, float* max_warps,
                                     float* scale_shared, InputDecode decode) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  float maximum = 0.0f;
  for (int i = tid; i < WIDTH; i += blockDim.x) {
    const float x = decode(input[i]);
    vals[i] = x;
    maximum = fmaxf(maximum, fabsf(x));
  }
  #pragma unroll
  for (int off = 16; off; off >>= 1)
    maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, off));
  if (lane == 0) max_warps[warp] = maximum;
  __syncthreads();
  if (tid == 0) {
    float m = max_warps[0];
    #pragma unroll
    for (int w = 1; w < 8; ++w) m = fmaxf(m, max_warps[w]);
    const float ratio = m / 448.0f;
    unsigned bits = (__float_as_uint(ratio) + 0x007fffffu) & 0x7f800000u;
    float scale = __uint_as_float(bits);
    scale_shared[0] = scale == 0.0f ? 1.0f : scale;
  }
  __syncthreads();
  const float scale = scale_shared[0];
  const int d = tid;
  if (d < WIDTH) {
    float z = vals[d] / scale;
    z = fmaxf(-448.0f, fminf(448.0f, z));
    const unsigned code = Fp8Format::quantize(z, lut);
    packed[d] = (uint8_t)code;
    if (dequant) dequant[d] = Fp8Format::value(code) * scale;
    if (d == 0 && scale_out) *scale_out = scale;
  }
  __syncthreads();
}

template<int WIDTH, class InputStorage, class InputDecode, class Fp8Format>
__device__ void fp8_round_row_bf16_device(const InputStorage* __restrict__ input,
                                          uint16_t* __restrict__ out_bf16,
                                          float* vals, float* lut, float* max_warps,
                                          float* scale_shared, InputDecode decode) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  float maximum = 0.0f;
  for (int i = tid; i < WIDTH; i += blockDim.x) {
    const float x = decode(input[i]);
    vals[i] = x;
    maximum = fmaxf(maximum, fabsf(x));
  }
  #pragma unroll
  for (int off = 16; off; off >>= 1)
    maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, off));
  if (lane == 0) max_warps[warp] = maximum;
  __syncthreads();
  if (tid == 0) {
    float m = max_warps[0];
    #pragma unroll
    for (int w = 1; w < 8; ++w) m = fmaxf(m, max_warps[w]);
    const float ratio = m / 448.0f;
    unsigned bits = (__float_as_uint(ratio) + 0x007fffffu) & 0x7f800000u;
    float scale = __uint_as_float(bits);
    scale_shared[0] = scale == 0.0f ? 1.0f : scale;
  }
  __syncthreads();
  const float scale = scale_shared[0];
  const int d = tid;
  if (d < WIDTH) {
    float z = vals[d] / scale;
    z = fmaxf(-448.0f, fminf(448.0f, z));
    const unsigned code = Fp8Format::quantize(z, lut);
    out_bf16[d] = vf_bf16_rne(Fp8Format::value(code) * scale);
  }
  __syncthreads();
}

__global__ void layer_norm_kernel(const uint16_t* __restrict__ x,
                                  const uint16_t* __restrict__ w,
                                  const uint16_t* __restrict__ b,
                                  uint16_t* __restrict__ out, int D, float eps) {
  __shared__ float sums[8], sumsq[8];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int row = blockIdx.x;
  const uint16_t* xr = x + (size_t)row * D;
  float sum = 0.0f, sumsq_local = 0.0f;
  for (int i = tid; i < D; i += blockDim.x) {
    const float v = bf16_decode(xr[i]);
    sum += v;
    sumsq_local = fmaf(v, v, sumsq_local);
  }
  #pragma unroll
  for (int off = 16; off; off >>= 1) {
    sum += __shfl_xor_sync(0xffffffffu, sum, off);
    sumsq_local += __shfl_xor_sync(0xffffffffu, sumsq_local, off);
  }
  if (lane == 0) { sums[warp] = sum; sumsq[warp] = sumsq_local; }
  __syncthreads();
  if (tid == 0) {
    float a = sums[0], c = sumsq[0];
    #pragma unroll
    for (int w = 1; w < 8; ++w) { a += sums[w]; c += sumsq[w]; }
    const float mean = a / D;
    const float var = c / D - mean * mean;
    sums[0] = mean;
    sumsq[0] = rsqrtf(var + eps);
  }
  __syncthreads();
  const float mean = sums[0], inv = sumsq[0];
  uint16_t* outr = out + (size_t)row * D;
  for (int i = tid; i < D; i += blockDim.x) {
    float v = (bf16_decode(xr[i]) - mean) * inv;
    v = v * bf16_decode(w[i]) + bf16_decode(b[i]);
    outr[i] = vf_bf16_rne(v);
  }
}

template<class Fp8Format>
__global__ void prepare_decode_kernel(
    const uint16_t* __restrict__ wq, const uint16_t* __restrict__ wk,
    const uint16_t* __restrict__ wv, const uint16_t* __restrict__ index_k,
    const uint16_t* __restrict__ index_q, const uint16_t* __restrict__ weights,
    float* __restrict__ aq, float* __restrict__ iq, float* __restrict__ wfloat,
    uint16_t* const* __restrict__ ik_ptrs,
    uint16_t* const* __restrict__ kb_ptrs,
    uint16_t* const* __restrict__ vb_ptrs,
    const int* __restrict__ positions, int* __restrict__ counts,
    DsaDecodeShape shape) {
  __shared__ float vals[256], lut[Fp8Format::LUT_SIZE], max_warps[8], scale_shared[1];
  __shared__ uint8_t codes[256];
  const int b = blockIdx.x, tid = threadIdx.x;
  const int pos = positions[b];
  if (counts) counts[b] = pos + 1;
  const int IH = shape.ih, ID = shape.id, AD = shape.ad, AH = shape.ah;
  uint16_t* ik_base = ik_ptrs[b];
  uint16_t* k_base = kb_ptrs[b];
  uint16_t* v_base = vb_ptrs[b];
  for (int i = tid; i < Fp8Format::LUT_SIZE; i += blockDim.x)
    lut[i] = Fp8Format::value(i);
  const size_t q_width = (size_t)AH * AD;
  const uint16_t* wq_row = wq + (size_t)b * q_width;
  const uint16_t* weights_row = weights + (size_t)b * IH;
  for (size_t i = tid; i < q_width; i += blockDim.x)
    aq[(size_t)b * q_width + i] = bf16_decode(wq_row[i]);
  if (tid < IH) wfloat[(size_t)b * IH + tid] = bf16_decode(weights_row[tid]);
  __syncthreads();
  const uint16_t* iq_in = index_q + (size_t)b * IH * ID;
  float* iq_out = iq + (size_t)b * IH * ID;
  for (int h = 0; h < IH; ++h)
    fp8_round_row_device<Fp8Format::BLOCK, uint16_t, Bf16Decode, Fp8Format>(
        iq_in + h * ID, codes, nullptr, iq_out + h * ID,
        vals, lut, max_warps, scale_shared, Bf16Decode{});
  if (ID == Fp8Format::BLOCK) {
    fp8_round_row_bf16_device<Fp8Format::BLOCK, uint16_t, Bf16Decode, Fp8Format>(
        index_k + (size_t)b * ID, ik_base + (size_t)pos * ID,
        vals, lut, max_warps, scale_shared, Bf16Decode{});
  }
  for (int i = tid; i < AD; i += blockDim.x) {
    k_base[(size_t)pos * AD + i] = wk[(size_t)b * AD + i];
    v_base[(size_t)pos * AD + i] = wv[(size_t)b * AD + i];
  }
}

// The same choice over the whole card, for one row a conversation: the TOPK largest order keys, those equal to the last one in its top 24 bits
// in any order, the ids in any order. Three passes of WSEL keys a block: a histogram of the top 12 bits, one of the next 12 among the keys
// in the bin that holds the TOPK-th, then every key above that 24-bit value and as many equal to it as are still needed.
// state, 8 words a conversation: the bin, keys needed from it, the 24-bit value, keys needed equal to it, taken above, taken equal. hist: 4096 a conversation, zero between uses.
constexpr int WSEL = 4096;
__device__ __forceinline__ int wsel_end(const int* starts, const int* counts, int n, int b) { const int e = starts[b] + 1, c = counts ? counts[b] : n; return e < c ? e : c; }
__global__ void __launch_bounds__(256) wsel_hist_kernel(const float* __restrict__ scores, int n, const int* __restrict__ starts, const int* __restrict__ counts,
                                                        unsigned* __restrict__ hist, const unsigned* __restrict__ state, int pass, int TOPK) {
  const int b = blockIdx.y, end = wsel_end(starts, counts, n, b);
  if (starts[b] < TOPK) return;
  const unsigned bin = state[b * 8];
  for (int i = blockIdx.x * WSEL + threadIdx.x; i < (blockIdx.x + 1) * WSEL && i < end; i += 256) {
    const unsigned k = dsa_order_key(scores[(size_t)b * n + i]);
    if (!pass) atomicAdd(&hist[b * 4096 + (k >> 20)], 1u);
    else if ((k >> 20) == bin) atomicAdd(&hist[b * 4096 + ((k >> 8) & 4095)], 1u);
  }
}
__global__ void __launch_bounds__(256) wsel_pick_kernel(unsigned* __restrict__ hist, unsigned* __restrict__ state, const int* __restrict__ starts, int pass, int TOPK) {
  __shared__ unsigned sum[256], at, left;
  const int b = blockIdx.x, tid = threadIdx.x;
  if (starts[b] < TOPK) return;
  unsigned* h = hist + b * 4096; unsigned* s = state + b * 8;
  unsigned mine = 0;
  for (int k = 0; k < 16; ++k) mine += h[tid * 16 + k];
  sum[tid] = mine;
  __syncthreads();
  if (!tid) {
    unsigned need = pass ? s[1] : (unsigned)TOPK, skip = 0; int g = 255;
    for (; g > 0 && skip + sum[g] < need; --g) skip += sum[g];
    int k = g * 16 + 15;
    for (; k > g * 16 && skip + h[k] < need; --k) skip += h[k];
    at = k; left = need - skip;
    if (!pass) { s[0] = k; s[1] = left; } else { s[2] = (s[0] << 12) | (unsigned)k; s[3] = left; s[4] = 0; s[5] = 0; }
  }
  __syncthreads();
  for (int k = 0; k < 16; ++k) h[tid * 16 + k] = 0;
}
__global__ void __launch_bounds__(256) wsel_take_kernel(const float* __restrict__ scores, int n, const int* __restrict__ starts, const int* __restrict__ counts,
                                                        int* __restrict__ ids, unsigned* __restrict__ state, int TOPK) {
  const int b = blockIdx.y, end = wsel_end(starts, counts, n, b);
  int* out = ids + (size_t)b * TOPK;
  if (starts[b] < TOPK) { for (int j = blockIdx.x * WSEL + threadIdx.x; j < (blockIdx.x + 1) * WSEL && j < TOPK; j += 256) out[j] = j; return; }
  unsigned* s = state + b * 8;
  const unsigned last = s[2], equal = s[3];
  for (int i = blockIdx.x * WSEL + threadIdx.x; i < (blockIdx.x + 1) * WSEL && i < end; i += 256) {
    const unsigned k = dsa_order_key(scores[(size_t)b * n + i]) >> 8;
    if (k > last) { const unsigned j = atomicAdd(&s[4], 1u); if (j < (unsigned)TOPK) out[j] = i; }
    else if (k == last) { const unsigned j = atomicAdd(&s[5], 1u); if (j < equal) out[TOPK - 1 - j] = i; }
  }
}
inline void wsel_launch(const float* scores, int n, int B, const int* starts, const int* counts, int* ids, int TOPK, cudaStream_t st) {
  static unsigned *hist = nullptr, *state = nullptr; static int made = 0;
  if (made < B) {                                                           // once: the head lives on one card
    if (hist) { cudaFree(hist); cudaFree(state); }
    if (cudaMalloc(&hist, (size_t)B * 4096 * 4) != cudaSuccess || cudaMalloc(&state, (size_t)B * 32) != cudaSuccess) { std::fprintf(stderr, "wsel: no memory\n"); std::exit(2); }
    cudaMemset(hist, 0, (size_t)B * 4096 * 4); cudaMemset(state, 0, (size_t)B * 32); cudaDeviceSynchronize(); made = B;
  }
  const dim3 g((n + WSEL - 1) / WSEL, B);
  wsel_hist_kernel<<<g, 256, 0, st>>>(scores, n, starts, counts, hist, state, 0, TOPK);
  wsel_pick_kernel<<<B, 256, 0, st>>>(hist, state, starts, 0, TOPK);
  wsel_hist_kernel<<<g, 256, 0, st>>>(scores, n, starts, counts, hist, state, 1, TOPK);
  wsel_pick_kernel<<<B, 256, 0, st>>>(hist, state, starts, 1, TOPK);
  wsel_take_kernel<<<g, 256, 0, st>>>(scores, n, starts, counts, ids, state, TOPK);
}

__global__ void select_parallel_kernel(const float* __restrict__ scores, int n,
                                       int T, int start, int* __restrict__ ids,
                                       const int* __restrict__ starts,
                                       const int* __restrict__ skip_rows,
                                       const int* __restrict__ previous_ids,
                                       int* __restrict__ fallback_out,
                                       int* __restrict__ survivor_counts,
                                       int* __restrict__ selected_map,
                                       const int* __restrict__ counts,
                                       float* __restrict__ threshold_out,
                                       DsaDecodeShape shape) {
  const int TOPK = shape.topk;
  const int b = blockIdx.y;
  const int t = blockIdx.x;
  const int row = b * T + t;
  const int pos = (starts ? starts[b] : start) + t;
  const int n_b = counts ? counts[b] : n;
  const float* score_row = scores + (size_t)row * n;
  int* id_row = ids + (size_t)row * TOPK;
  if (skip_rows && skip_rows[row] == 0) return;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  if (pos < TOPK) {
    for (int j = tid; j < TOPK; j += blockDim.x) id_row[j] = j;
    if (threshold_out && tid == 0) threshold_out[row] = -CUDART_INF_F;
    return;
  }
  __shared__ float seed_threshold, warp_min[8];
  __shared__ int warp_valid[8], survivors, seed_valid;
  if (tid == 0) {
    seed_threshold = -CUDART_INF_F;
    survivors = TOPK;
    seed_valid = 0;
    if (fallback_out) fallback_out[row] = 0;
    if (threshold_out) threshold_out[row] = -CUDART_INF_F;
  }
  __syncthreads();
  if (previous_ids && selected_map) {
    __shared__ float warp_max[8], max_excluded;
    __shared__ int warp_max_pos[8], max_excluded_pos, max_selected_tied_pos, warp_selected_pos[8];
    __shared__ int fast_accept, need_tiebreak;
    for (int i = tid; i <= pos && i < n_b; i += blockDim.x)
      selected_map[(size_t)row * n + i] = 0;
    __syncthreads();
    float local_min = CUDART_INF_F;
    int local_valid = 0;
    for (int j = warp; j < TOPK; j += 8) {
      const int id = previous_ids[row * TOPK + j];
      if (id >= 0 && id <= pos && id < n_b) {
        selected_map[(size_t)row * n + id] = 1;
        const float s = score_row[id];
        if (lane == 0) { local_min = fminf(local_min, s); ++local_valid; }
      }
    }
    #pragma unroll
    for (int off = 16; off; off >>= 1)
      local_min = fminf(local_min, __shfl_xor_sync(0xffffffffu, local_min, off));
    if (lane == 0) { warp_min[warp] = local_min; warp_valid[warp] = local_valid; }
    __syncthreads();
    if (tid == 0) {
      float m = CUDART_INF_F;
      int valid = 0;
      #pragma unroll
      for (int w = 0; w < 8; ++w) { m = fminf(m, warp_min[w]); valid += warp_valid[w]; }
      seed_valid = valid;
      seed_threshold = valid ? m : -CUDART_INF_F;
      if (threshold_out) threshold_out[row] = seed_threshold;
    }
    __syncthreads();
    float local_max = -CUDART_INF_F;
    int local_max_pos = -1;
    for (int i = tid; i <= pos && i < n_b; i += blockDim.x) {
      if (selected_map[(size_t)row * n + i] == 0) {
        const float s = score_row[i];
        if (s > local_max || (s == local_max && i > local_max_pos)) {
          local_max = s;
          local_max_pos = i;
        }
      }
    }
    #pragma unroll
    for (int off = 16; off; off >>= 1) {
      const float other = __shfl_xor_sync(0xffffffffu, local_max, off);
      const int other_pos = __shfl_xor_sync(0xffffffffu, local_max_pos, off);
      if (other > local_max || (other == local_max && other_pos > local_max_pos)) {
        local_max = other;
        local_max_pos = other_pos;
      }
    }
    if (lane == 0) { warp_max[warp] = local_max; warp_max_pos[warp] = local_max_pos; }
    __syncthreads();
    if (tid == 0) {
      float mx = -CUDART_INF_F;
      int mx_pos = -1;
      #pragma unroll
      for (int w = 0; w < 8; ++w) {
        if (warp_max[w] > mx || (warp_max[w] == mx && warp_max_pos[w] > mx_pos)) {
          mx = warp_max[w];
          mx_pos = warp_max_pos[w];
        }
      }
      max_excluded = mx;
      max_excluded_pos = mx_pos;
      fast_accept = seed_valid > 0 && max_excluded < seed_threshold;
      need_tiebreak = seed_valid > 0 && max_excluded == seed_threshold;
    }
    __syncthreads();
    if (need_tiebreak) {
      int local_selected_pos = -1;
      for (int j = warp; j < TOPK; j += 8) {
        const int id = previous_ids[row * TOPK + j];
        if (id >= 0 && id <= pos && id < n_b && score_row[id] == seed_threshold && lane == 0)
          local_selected_pos = max(local_selected_pos, id);
      }
      #pragma unroll
      for (int off = 16; off; off >>= 1)
        local_selected_pos = max(local_selected_pos,
                                 __shfl_xor_sync(0xffffffffu, local_selected_pos, off));
      if (lane == 0) warp_selected_pos[warp] = local_selected_pos;
      __syncthreads();
      if (tid == 0) {
        int mp = -1;
        #pragma unroll
        for (int w = 0; w < 8; ++w) mp = max(mp, warp_selected_pos[w]);
        max_selected_tied_pos = mp;
        fast_accept = max_excluded_pos > max_selected_tied_pos;
      }
      __syncthreads();
    }
    if (tid == 0) {
      if (fast_accept) {
        for (int j = 1; j < TOPK; ++j) {
          if (previous_ids[row * TOPK + j - 1] > previous_ids[row * TOPK + j]) {
            fast_accept = 0;
            break;
          }
        }
      }
      if (!fast_accept) {
        seed_threshold = -CUDART_INF_F;
        survivors = TOPK;
        if (fallback_out) fallback_out[row] = 1;
        if (threshold_out) threshold_out[row] = -CUDART_INF_F;
      }
    }
    __syncthreads();
    if (fast_accept) {
      for (int j = tid; j < TOPK; j += blockDim.x) id_row[j] = previous_ids[row * TOPK + j];
      if (survivor_counts && tid == 0) survivor_counts[row] = TOPK;
      return;
    }
  } else if (previous_ids) {
    seed_threshold = -CUDART_INF_F;
    survivors = TOPK;
    if (fallback_out) fallback_out[row] = 1;
    if (threshold_out && tid == 0) threshold_out[row] = -CUDART_INF_F;
  } else if (survivor_counts && tid == 0) {
    survivor_counts[row] = TOPK;
  }
  __shared__ unsigned hist[256];
  __shared__ unsigned prefix, need;
  for (int attempt = 0; attempt < 2; ++attempt) {
    if (tid == 0) {
      prefix = 0;
      need = TOPK;
      if (attempt == 0 && previous_ids) survivors = 0;
    }
    __syncthreads();
    for (int shift = 24; shift >= 0; shift -= 8) {
      if (tid < 256) hist[tid] = 0;
      __syncthreads();
      const unsigned mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
      for (int i = tid; i <= pos && i < n_b; i += blockDim.x) {
        const float s = score_row[i];
        const bool active = s >= seed_threshold;
        const unsigned key = active ? dsa_order_key(s) : 0;
        if (active && (key & mask) == prefix)
          atomicAdd(&hist[(key >> shift) & 255], 1u);
        if (shift == 24 && attempt == 0 && previous_ids && active)
          atomicAdd(&survivors, 1);
      }
      __syncthreads();
      if (tid == 0) {
        unsigned skip = 0, chosen = 0;
        for (int bkt = 255; bkt >= 0; --bkt) {
          const unsigned count = hist[bkt];
          if (count && skip + count >= need) { chosen = (unsigned)bkt; break; }
          skip += count;
        }
        prefix = (prefix & mask) | (chosen << shift);
        need -= skip;
      }
      __syncthreads();
    }
    if (attempt == 0) {
      if (tid == 0) {
        if (survivor_counts) survivor_counts[row] = survivors;
        if (seed_valid == 0 && fallback_out) fallback_out[row] = 1;
        if (survivors < TOPK) {
          seed_threshold = -CUDART_INF_F;
          if (fallback_out) fallback_out[row] = 1;
          if (threshold_out) threshold_out[row] = -CUDART_INF_F;
        }
      }
      __syncthreads();
      if (survivors < TOPK) continue;
    }
    __shared__ unsigned written, equal_before, chunk_base;
    __shared__ unsigned equal_count[8], take_count[8];
    __shared__ unsigned equal_prefix[8], take_prefix[8];
    __shared__ unsigned chunk_equal_total;
    if (tid == 0) { written = 0; equal_before = 0; }
    __syncthreads();
    const unsigned full = 0xffffffffu;
    for (int base = 0; base <= pos && base < n; base += 256) {
      const int i = base + tid;
      const bool valid = i <= pos && i < n_b;
      const float s = score_row[i];
      const bool active = valid && s >= seed_threshold;
      const unsigned key = active ? dsa_order_key(s) : 0;
      const bool greater = active && key > prefix;
      const bool equal = active && key == prefix;
      const unsigned eb = __ballot_sync(full, equal);
      if (lane == 0) equal_count[warp] = __popc(eb);
      __syncthreads();
      if (tid == 0) {
        unsigned ep = 0;
        for (int w = 0; w < 8; ++w) { equal_prefix[w] = ep; ep += equal_count[w]; }
        chunk_equal_total = ep;
      }
      __syncthreads();
      const unsigned equal_rank = equal_before + equal_prefix[warp] +
                                  __popc(eb & ((1u << lane) - 1u));
      const bool take_equal = equal && equal_rank < need;
      const bool take = greater || take_equal;
      const unsigned tb = __ballot_sync(full, take);
      if (lane == 0) take_count[warp] = __popc(tb);
      __syncthreads();
      if (tid == 0) {
        unsigned tp = 0;
        chunk_base = written;
        for (int w = 0; w < 8; ++w) { take_prefix[w] = tp; tp += take_count[w]; }
        written += tp;
        equal_before += chunk_equal_total;
      }
      __syncthreads();
      if (take) {
        const unsigned out = chunk_base + take_prefix[warp] +
                             __popc(tb & ((1u << lane) - 1u));
        id_row[out] = i;
      }
    }
    __syncthreads();
    if (attempt == 0 && written != TOPK) {
      if (tid == 0) {
        seed_threshold = -CUDART_INF_F;
        if (fallback_out) fallback_out[row] = 1;
        if (threshold_out) threshold_out[row] = -CUDART_INF_F;
      }
      __syncthreads();
      continue;
    }
    if (attempt == 1 && written != TOPK && fallback_out) fallback_out[row] = 1;
    break;
  }
}

__global__ void attn_qk_hmma_kernel(const float* __restrict__ q,
                                    uint16_t* const* __restrict__ k_ptrs,
                                    const int* __restrict__ ids,
                                    float* __restrict__ logits,
                                    int T, int n, int start,
                                    const int* __restrict__ starts,
                                    const int* __restrict__ counts,
                                    DsaDecodeShape shape) {
  const int TOPK = shape.topk, AH = shape.ah, AD = shape.ad;
  const float ATTN_SCALE = shape.attn_scale;
  constexpr int N = 16;
  extern __shared__ __align__(16) unsigned char qk_raw[];
  __half* qtile = reinterpret_cast<__half*>(qk_raw);
  __half* ktile = qtile + (size_t)AH * AD;
  float* dot = reinterpret_cast<float*>(ktile + (size_t)N * AD);
  const int tid = threadIdx.x;
  const int b = blockIdx.z, t = blockIdx.y;
  const int row = b * T + t;
  const int j0 = blockIdx.x * N;
  const int pos = (starts ? starts[b] : start) + t;
  const int n_b = counts ? counts[b] : n;
  const float* q_row = q + (size_t)row * AH * AD;
  const uint16_t* k_bytes_b = k_ptrs[b];
  const int* ids_row = ids + (size_t)row * TOPK;
  float* logits_row = logits + (size_t)row * AH * TOPK;
  for (int i = tid; i < AH * AD; i += blockDim.x) {
    const int h = i / AD, d = i % AD;
    qtile[i] = __float2half_rn(q_row[(size_t)h * AD + d]);
  }
  for (int i = tid; i < N * AD; i += blockDim.x) {
    const int r = i / AD, d = i % AD;
    const int id = ids_row[j0 + r];
    float x = id >= 0 && id < n_b ?
        bf16_decode(k_bytes_b[(size_t)id * AD + d]) : 0.0f;
    ktile[i] = __float2half_rn(x);
  }
  __syncthreads();
  if (tid < 32) {
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);
    for (int k = 0; k < AD / 16; ++k) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> bf;
      wmma::load_matrix_sync(a, qtile + k * 16, AD);
      wmma::load_matrix_sync(bf, ktile + k * 16, AD);
      wmma::mma_sync(acc, a, bf, acc);
    }
    wmma::store_matrix_sync(dot, acc, N, wmma::mem_row_major);
  }
  __syncthreads();
  for (int i = tid; i < AH * N; i += blockDim.x) {
    const int h = i / N, j = i % N;
    const int id = ids_row[j0 + j];
    logits_row[(size_t)h * TOPK + j0 + j] =
        id >= 0 && id <= pos ? dot[i] * ATTN_SCALE : -CUDART_INF_F;
  }
}

__global__ void attn_softmax_kernel(const float* __restrict__ logits,
                                    __half* __restrict__ probs, int T,
                                    DsaDecodeShape shape) {
  const int TOPK = shape.topk, AH = shape.ah;
  extern __shared__ float smem[];
  float* s_logits = smem;
  float* s_wmax = s_logits + TOPK;
  float* s_wsum = s_wmax + 8;
  float* s_scalars = s_wsum + 8; // [0]=max [1]=total
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int b = blockIdx.y, th = blockIdx.x, t = th / AH, h = th % AH;
  const int row = b * T + t;
  const size_t base = ((size_t)row * AH + h) * TOPK;
  for (int j = tid; j < TOPK; j += blockDim.x) s_logits[j] = logits[base + j];
  __syncthreads();
  float peak = -CUDART_INF_F;
  for (int j = tid; j < TOPK; j += blockDim.x) peak = fmaxf(peak, s_logits[j]);
  #pragma unroll
  for (int off = 16; off; off >>= 1)
    peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, off));
  if (lane == 0) s_wmax[warp] = peak;
  __syncthreads();
  if (tid == 0) {
    float m = s_wmax[0];
    #pragma unroll
    for (int w = 1; w < 8; ++w) m = fmaxf(m, s_wmax[w]);
    s_scalars[0] = m;
  }
  __syncthreads();
  const float s_max = s_scalars[0];
  float sum = 0.0f;
  for (int j = tid; j < TOPK; j += blockDim.x) {
    const float p = expf(s_logits[j] - s_max);
    sum = __fadd_rn(sum, p);
  }
  #pragma unroll
  for (int off = 16; off; off >>= 1)
    sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, off));
  if (lane == 0) s_wsum[warp] = sum;
  __syncthreads();
  if (tid == 0) {
    float z = s_wsum[0];
    #pragma unroll
    for (int w = 1; w < 8; ++w) z = __fadd_rn(z, s_wsum[w]);
    s_scalars[1] = z;
  }
  __syncthreads();
  const float s_total = s_scalars[1];
  for (int j = tid; j < TOPK; j += blockDim.x)
    probs[base + j] = __float2half_rn(
        __fmul_rn(__fdiv_rn(expf(s_logits[j] - s_max), s_total), 1024.0f));
}

__global__ void attn_pv_hmma_kernel(const __half* __restrict__ probs,
                                    uint16_t* const* __restrict__ v_ptrs,
                                    const int* __restrict__ ids,
                                    float* __restrict__ out, int T, int n,
                                    const int* __restrict__ counts,
                                    DsaDecodeShape shape) {
  const int TOPK = shape.topk, AH = shape.ah, AD = shape.ad;
  constexpr int DG = 64, N = 16, FRAGS = DG / 16;
  __shared__ __align__(16) __half vtile[N * DG];
  const int tid = threadIdx.x;
  const int groups = AD / DG;
  const int b = blockIdx.y, t = blockIdx.x / groups;
  const int row = b * T + t;
  const int n_b = counts ? counts[b] : n;
  const int group = blockIdx.x % groups;
  const int d0 = group * DG;
  const int* ids_row = ids + (size_t)row * TOPK;
  const __half* probs_row = probs + (size_t)row * AH * TOPK;
  const uint16_t* v_bytes_b = v_ptrs[b];
  float* out_row = out + (size_t)row * AH * AD;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[FRAGS];
  if (tid < 32) {
    #pragma unroll
    for (int g = 0; g < FRAGS; ++g) wmma::fill_fragment(acc[g], 0.0f);
  }
  for (int j0 = 0; j0 < TOPK; j0 += N) {
    for (int i = tid; i < N * DG; i += blockDim.x) {
      const int r = i / DG, d = i % DG;
      const int id = ids_row[j0 + r];
      const int dim = d0 + d;
      float x = id >= 0 && id < n_b ?
          bf16_decode(v_bytes_b[(size_t)id * AD + dim]) : 0.0f;
      vtile[i] = __float2half_rn(x);
    }
    __syncthreads();
    if (tid < 32) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
      wmma::load_matrix_sync(a, probs_row + j0, TOPK);
      #pragma unroll
      for (int g = 0; g < FRAGS; ++g) {
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> bf;
        wmma::load_matrix_sync(bf, vtile + g * 16, DG);
        wmma::mma_sync(acc[g], a, bf, acc[g]);
      }
    }
    __syncthreads();
  }
  if (tid < 32) {
    #pragma unroll
    for (int g = 0; g < FRAGS; ++g) {
      #pragma unroll
      for (int e = 0; e < 8; ++e)
        acc[g].x[e] = __fmul_rn(acc[g].x[e], 0.0009765625f);
      wmma::store_matrix_sync(out_row + d0 + g * 16, acc[g], AD,
                              wmma::mem_row_major);
    }
  }
}

__global__ void float_to_bf16_kernel(const float* __restrict__ in,
                                     uint16_t* __restrict__ out, size_t count) {
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
       i < count; i += (size_t)blockDim.x * gridDim.x)
    out[i] = vf_bf16_rne(in[i]);
}


template<int IH, int ID>
__global__ void rescore_bf16_kernel(const float* __restrict__ q,
                                    uint16_t* const* __restrict__ key_ptrs,
                                    const float* __restrict__ weights,
                                    float* __restrict__ scores,
                                    const float* __restrict__ gaps,
                                    int* __restrict__ corrected,
                                    int T, int n, int start, int topk, int key_tile,
                                    float threshold, float index_scale,
                                    const int* __restrict__ starts,
                                    const int* __restrict__ fallback,
                                    const int* __restrict__ counts) {
  __shared__ float qpanel[IH * ID];
  __shared__ float wpanel[IH];
  const int tile = blockIdx.x, t = blockIdx.y, b = blockIdx.z;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int row = b * T + t;
  const int pos = (starts ? starts[b] : start) + t;
  const int n_b = counts ? counts[b] : n;
  if (fallback && fallback[row] == 0) return;
  const auto* q_row = q + (size_t)row * IH * ID;
  const auto* key_bytes_row = key_ptrs[b];
  const auto* weights_row = weights + (size_t)row * IH;
  float* score_row = scores + (size_t)row * n;
  const float* gap_row = gaps + row;
  int* corrected_row = corrected + row;
  if (pos < topk || gap_row[0] >= threshold) {
    if (tile == 0 && tid == 0) corrected_row[0] = 0;
    return;
  }
  for (int i = tid; i < IH * ID; i += blockDim.x) qpanel[i] = q_row[i];
  if (tid < IH) wpanel[tid] = weights_row[tid] * index_scale;
  __syncthreads();
  for (int j = tile * key_tile + warp;
       j <= pos && j < n_b && j < (tile + 1) * key_tile; j += 8) {
    float acc = 0.0f;
    #pragma unroll
    for (int h = 0; h < IH; ++h) {
      float x = 0.0f;
      #pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int d = lane + 32 * r;
        x = __fmaf_rn(qpanel[h * ID + d],
                      bf16_decode(key_bytes_row[(size_t)j * ID + d]), x);
      }
      #pragma unroll
      for (int off = 16; off; off >>= 1)
        x = __fadd_rn(x, __shfl_xor_sync(0xffffffffu, x, off));
      if (lane == 0)
        acc = __fadd_rn(acc, __fmul_rn(fmaxf(x, 0.0f), wpanel[h]));
    }
    if (lane == 0) score_row[j] = acc;
  }
  if (tile == 0 && tid == 0) corrected_row[0] = 1;
}


// Fast BF16 index scorer: holds q[4][4] in registers, 1 coalesced uint2 .cs load per key, coalesced smem score store.
__global__ void __launch_bounds__(256)
rescore_bf16_fast_kernel(const float* __restrict__ q,
                         uint16_t* const* __restrict__ key_ptrs,
                         const float* __restrict__ weights,
                         float* __restrict__ scores,
                         const float* __restrict__ gaps,
                         int* __restrict__ corrected,
                         int n, int topk, float threshold, float index_scale,
                         const int* __restrict__ starts,
                         const int* __restrict__ counts) {
  const int tile = blockIdx.x, b = blockIdx.z;
  const int pos = starts[b];
  const int n_b = counts ? counts[b] : n;
  const int base_j = tile * 256;
  if (pos < topk || gaps[b] >= threshold) {
    if (tile == 0 && threadIdx.x == 0) corrected[b] = 0;
    return;
  }
  if (base_j > pos || base_j >= n_b) return;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const float* q_row = q + (size_t)b * 512;
  const float* w_row = weights + (size_t)b * 4;
  const uint16_t* key_row = key_ptrs[b];
  float* score_row = scores + (size_t)b * n;
  const float w0 = w_row[0] * index_scale, w1 = w_row[1] * index_scale;
  const float w2 = w_row[2] * index_scale, w3 = w_row[3] * index_scale;
  const int d0 = lane * 4;
  const float4 q0 = *reinterpret_cast<const float4*>(q_row + 0 * 128 + d0);
  const float4 q1 = *reinterpret_cast<const float4*>(q_row + 1 * 128 + d0);
  const float4 q2 = *reinterpret_cast<const float4*>(q_row + 2 * 128 + d0);
  const float4 q3 = *reinterpret_cast<const float4*>(q_row + 3 * 128 + d0);
  __shared__ float s_scores[256];
  const int j_end = min(min(pos + 1, n_b), base_j + 256);
  for (int j = base_j + warp; j < j_end; j += 8) {
    uint2 kv;
    const void* kp = key_row + (size_t)j * 128 + d0;
    asm("ld.global.cs.v2.u32 {%0,%1}, [%2];" : "=r"(kv.x), "=r"(kv.y) : "l"(kp));
    const float k0 = bf16_decode(kv.x & 0xffffu);
    const float k1 = bf16_decode(kv.x >> 16);
    const float k2 = bf16_decode(kv.y & 0xffffu);
    const float k3 = bf16_decode(kv.y >> 16);
    float s0 = fmaf(q0.w, k3, fmaf(q0.z, k2, fmaf(q0.y, k1, q0.x * k0)));
    float s1 = fmaf(q1.w, k3, fmaf(q1.z, k2, fmaf(q1.y, k1, q1.x * k0)));
    float s2 = fmaf(q2.w, k3, fmaf(q2.z, k2, fmaf(q2.y, k1, q2.x * k0)));
    float s3 = fmaf(q3.w, k3, fmaf(q3.z, k2, fmaf(q3.y, k1, q3.x * k0)));
#pragma unroll
    for (int off = 16; off; off >>= 1) {
      s0 += __shfl_xor_sync(0xffffffffu, s0, off);
      s1 += __shfl_xor_sync(0xffffffffu, s1, off);
      s2 += __shfl_xor_sync(0xffffffffu, s2, off);
      s3 += __shfl_xor_sync(0xffffffffu, s3, off);
    }
    if (lane == 0) {
      float acc = fmaxf(s0, 0.0f) * w0;
      acc = fmaf(fmaxf(s1, 0.0f), w1, acc);
      acc = fmaf(fmaxf(s2, 0.0f), w2, acc);
      acc = fmaf(fmaxf(s3, 0.0f), w3, acc);
      s_scores[j - base_j] = acc;
    }
  }
  __syncthreads();
  const int j_out = base_j + tid;
  if (j_out < j_end) score_row[j_out] = s_scores[tid];
  if (tile == 0 && tid == 0) corrected[b] = 1;
}

// 4-warp N=64 BF16 sparse QK HMMA (32 blocks x 128 threads for TOPK=2048).
__global__ void __launch_bounds__(128)
attn_qk_hmma_fast_kernel(const float* __restrict__ q,
                         uint16_t* const* __restrict__ k_ptrs,
                         const int* __restrict__ ids,
                         float* __restrict__ logits,
                         int n, const int* __restrict__ starts,
                         const int* __restrict__ counts,
                         DsaDecodeShape shape) {
  constexpr int AH = 16, AD = 256, TOPK = 2048;
  __shared__ __align__(16) __half qtile[AH * AD];
  __shared__ __align__(16) __half ktile[4][16 * 64];
  __shared__ __align__(16) float dot[4][AH * 16];
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int b = blockIdx.z;
  const int j0 = blockIdx.x * 64 + wid * 16;
  const int pos = starts[b];
  const int n_b = counts ? counts[b] : n;
  const float* q_row = q + (size_t)b * AH * AD;
  const uint16_t* k_base = k_ptrs[b];
  const int* ids_row = ids + (size_t)b * TOPK;
  float* logits_row = logits + (size_t)b * AH * TOPK;
  for (int i = tid * 2; i < AH * AD; i += 256) {
    const float2 qf = *reinterpret_cast<const float2*>(q_row + i);
    *reinterpret_cast<__half2*>(qtile + i) = __floats2half2_rn(qf.x, qf.y);
  }
  __syncthreads();
  auto bf2_to_h2 = [](uint32_t u) -> uint32_t {
    const __half2 h = __floats2half2_rn(bf16_decode(u & 0xffffu), bf16_decode(u >> 16));
    return *reinterpret_cast<const uint32_t*>(&h);
  };
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
  wmma::fill_fragment(acc, 0.0f);
  const int r_lo = lane >> 3, c8 = (lane & 7) * 8;
  for (int d0 = 0; d0 < AD; d0 += 64) {
#pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
      const int r = sub * 4 + r_lo;
      const int id = ids_row[j0 + r];
      uint4 hv = make_uint4(0, 0, 0, 0);
      if (id >= 0 && id < n_b) {
        const uint4 raw = *reinterpret_cast<const uint4*>(k_base + (size_t)id * AD + d0 + c8);
        hv = make_uint4(bf2_to_h2(raw.x), bf2_to_h2(raw.y), bf2_to_h2(raw.z), bf2_to_h2(raw.w));
      }
      *reinterpret_cast<uint4*>(&ktile[wid][r * 64 + c8]) = hv;
    }
    __syncwarp();
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> bf;
      wmma::load_matrix_sync(a, qtile + d0 + k * 16, AD);
      wmma::load_matrix_sync(bf, &ktile[wid][k * 16], 64);
      wmma::mma_sync(acc, a, bf, acc);
    }
    __syncwarp();
  }
  wmma::store_matrix_sync(&dot[wid][0], acc, 16, wmma::mem_row_major);
  __syncwarp();
  const float scale = shape.attn_scale;
#pragma unroll
  for (int i = lane; i < AH * 16; i += 32) {
    const int h = i >> 4, j = i & 15;
    const int id = ids_row[j0 + j];
    logits_row[(size_t)h * TOPK + j0 + j] = (id >= 0 && id <= pos) ? (dot[wid][i] * scale) : -CUDART_INF_F;
  }
}

// Single-expf register-cached softmax over TOPK=2048.
__global__ void __launch_bounds__(256)
attn_softmax_fast_kernel(const float* __restrict__ logits, __half* __restrict__ probs) {
  constexpr int TOPK = 2048, AH = 16;
  __shared__ float s_wmax[8], s_wsum[8], s_max, s_inv;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int b = blockIdx.y, h = blockIdx.x;
  const size_t base = ((size_t)b * AH + h) * TOPK;
  float vals[8];
  float peak = -CUDART_INF_F;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float v = logits[base + tid + i * 256];
    vals[i] = v;
    peak = fmaxf(peak, v);
  }
#pragma unroll
  for (int off = 16; off; off >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, off));
  if (lane == 0) s_wmax[warp] = peak;
  __syncthreads();
  if (tid == 0) {
    float m = s_wmax[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) m = fmaxf(m, s_wmax[w]);
    s_max = m;
  }
  __syncthreads();
  const float mx = s_max;
  float sum = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float e = expf(vals[i] - mx);
    vals[i] = e;
    sum = __fadd_rn(sum, e);
  }
#pragma unroll
  for (int off = 16; off; off >>= 1) sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, off));
  if (lane == 0) s_wsum[warp] = sum;
  __syncthreads();
  if (tid == 0) {
    float z = s_wsum[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) z = __fadd_rn(z, s_wsum[w]);
    s_inv = z;
  }
  __syncthreads();
  const float tot = s_inv;
#pragma unroll
  for (int i = 0; i < 8; ++i)
    probs[base + tid + i * 256] = __float2half_rn(__fmul_rn(__fdiv_rn(vals[i], tot), 1024.0f));
}

// 128-block (16 col-groups x 8 K-splits) x 4-warp split-K BF16 PV HMMA (512 warps vs 4 warps!).
// Writes partial [8, 16, 256] FP32 into scratch (reusing dead ws->scores), then reduces directly to att_bf16.
__global__ void __launch_bounds__(128)
attn_pv_splitk_bf16_kernel(const __half* __restrict__ probs,
                           uint16_t* const* __restrict__ v_ptrs,
                           const int* __restrict__ ids,
                           float* __restrict__ partial,
                           int n, const int* __restrict__ counts) {
  constexpr int TOPK = 2048, AH = 16, AD = 256;
  __shared__ __align__(16) __half vtile[4][16 * 16];
  __shared__ __align__(16) float wout[4][16 * 16];
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int d0 = blockIdx.x * 16;
  const int split = blockIdx.y;
  const int base_k = split * 256 + wid * 64;
  const int n_b = counts ? counts[0] : n;
  const uint16_t* v_base = v_ptrs[0];
  auto bf2_to_h2 = [](uint32_t u) -> uint32_t {
    const __half2 h = __floats2half2_rn(bf16_decode(u & 0xffffu), bf16_decode(u >> 16));
    return *reinterpret_cast<const uint32_t*>(&h);
  };
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
  wmma::fill_fragment(acc, 0.0f);
  const int r = lane >> 1, c8 = (lane & 1) * 8;
#pragma unroll
  for (int step = 0; step < 4; ++step) {
    const int j0 = base_k + step * 16;
    const int id = ids[j0 + r];
    uint4 hv = make_uint4(0, 0, 0, 0);
    if (id >= 0 && id < n_b) {
      const uint4 raw = *reinterpret_cast<const uint4*>(v_base + (size_t)id * AD + d0 + c8);
      hv = make_uint4(bf2_to_h2(raw.x), bf2_to_h2(raw.y), bf2_to_h2(raw.z), bf2_to_h2(raw.w));
    }
    *reinterpret_cast<uint4*>(&vtile[wid][r * 16 + c8]) = hv;
    __syncwarp();
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> bf;
    wmma::load_matrix_sync(a, probs + j0, TOPK);
    wmma::load_matrix_sync(bf, &vtile[wid][0], 16);
    wmma::mma_sync(acc, a, bf, acc);
    __syncwarp();
  }
  wmma::store_matrix_sync(&wout[wid][0], acc, 16, wmma::mem_row_major);
  __syncthreads();
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int e = tid + i * 128;
    const int h = e >> 4, c = e & 15;
    const float s = wout[0][e] + wout[1][e] + wout[2][e] + wout[3][e];
    partial[((size_t)split * AH + h) * AD + d0 + c] = s;
  }
}

__global__ void __launch_bounds__(256)
attn_pv_reduce_bf16_kernel(const float* __restrict__ partial, uint16_t* __restrict__ att_bf16) {
  constexpr int AH = 16, AD = 256;
  const int h = blockIdx.x, d = threadIdx.x;
  float s = 0.0f;
#pragma unroll
  for (int k = 0; k < 8; ++k) s += partial[((size_t)k * AH + h) * AD + d];
  att_bf16[(size_t)h * AD + d] = vf_bf16_rne(__fmul_rn(s, 0.0009765625f));
}

inline void launch_packed(const DsaDecodePackedWeight& p, const uint16_t* x,
                          __half* z, float* zscale, void* out, int B,
                          cudaStream_t stream) {
  vf_dense_rotate_launch(x, z, zscale, B, p.dense.cols, p.signs, p.B,
                         p.H, p.P, p.p_pow2, stream);
  // The MMAX<=8 decode kernel is bit-consistent across batch sizes 1..8.
  // vf_dense_decode_launch falls back to wmma16/prefill when it does not fit.
  vf_dense_decode_launch(p.dense, z, zscale, out, B, false,
                         p.dense.rows, 0, stream);
}

// ---------------------------------------------------------------------------
// The step: one fixed-grid launch per stage over all B conversations.
// ---------------------------------------------------------------------------
inline void dsa_decode_step(const DsaDecodeWorkspace* ws,
                            const DsaDecodeWeights& w,
                            const DsaDecodeState& st,
                            const DsaDecodeOutput& out,
                            cudaStream_t stream = 0) {
  const int B = ws->B;
  const int MK = ws->max_keys;
  const DsaDecodeShape shape = ws->shape;
  const int IH = shape.ih, ID = shape.id, AH = shape.ah, AD = shape.ad;
  const int D = shape.model_dim, TOPK = shape.topk;
  int* counts_ptr = st.key_counts ? st.key_counts : ws->counts;
  int* active_ids = st.previous_ids ? st.previous_ids : ws->ids;
  float* att_dst = out.att_out ? out.att_out : ws->att_float;

  // Projection + norm stage.
  layer_norm_kernel<<<B, 256, 0, stream>>>(
      st.x, w.q_norm_w, w.q_norm_b, ws->q_norm, D, shape.norm_eps);
  vf_bf16_linear(st.x, w.index_k, ws->index_k, B, ID, D, stream);
  layer_norm_kernel<<<B, 256, 0, stream>>>(
      ws->index_k, w.k_norm_w, w.k_norm_b, ws->index_k_norm, ID, shape.norm_eps);
  vf_bf16_linear(ws->q_norm, w.index_q, ws->index_q, B, IH * ID, D, stream);
  vf_bf16_linear(st.x, w.weights, ws->weights, B, IH, D, stream);
  vf_bf16_linear(st.x, w.wk, ws->wk, B, AD, D, stream);
  vf_bf16_linear(st.x, w.wv, ws->wv, B, AD, D, stream);
  launch_packed(w.wq, st.x, ws->z, ws->zscale, ws->dense_out, B, stream);

  // Append this token's packed K/V and prepare FP32 query vectors.
  prepare_decode_kernel<E4M3Format><<<B, 256, 0, stream>>>(
      ws->dense_out, ws->wk, ws->wv, ws->index_k_norm, ws->index_q, ws->weights,
      ws->aq, ws->iq, ws->wfloat,
      st.index_k_ptrs, st.attn_k_ptrs, st.attn_v_ptrs,
      st.positions, counts_ptr, shape);

  // Exact index score + top-k selection over all conversations.
  if (IH != 4 || ID != 128) {
    std::fprintf(stderr, "dsa_decode_step: rescore path requires ih=4 id=128\n");
    std::exit(2);
  }
  if (st.positions) {
    dim3 rescore_grid((MK + 255) / 256, 1, B);
    rescore_bf16_fast_kernel<<<rescore_grid, 256, 0, stream>>>(
        ws->iq, st.index_k_ptrs, ws->wfloat, ws->scores, ws->gaps, ws->corrected,
        MK, TOPK, std::numeric_limits<float>::infinity(),
        shape.index_scale, st.positions, counts_ptr);
  } else {
    dim3 rescore_grid((MK + 1024 - 1) / 1024, 1, B);
    rescore_bf16_kernel<4, 128><<<rescore_grid, 256, 0, stream>>>(
        ws->iq, st.index_k_ptrs, ws->wfloat, ws->scores, ws->gaps, ws->corrected,
        1, MK, 0, TOPK, 1024, std::numeric_limits<float>::infinity(),
        shape.index_scale, st.positions, nullptr, counts_ptr);
  }
  dim3 sel_grid(1, B);
  if (!st.previous_ids && st.positions) wsel_launch(ws->scores, MK, B, st.positions, counts_ptr, active_ids, TOPK, stream);
  else select_parallel_kernel<<<sel_grid, 256, 0, stream>>>(
      ws->scores, MK, 1, 0, active_ids, st.positions, nullptr,
      st.previous_ids, st.previous_ids ? ws->fallback : nullptr,
      st.previous_ids ? ws->candidate_count : nullptr,
      st.previous_ids ? ws->candidate_map : nullptr,
      counts_ptr, ws->seed_thresholds, shape);

  // Sparse attention.
  if (B == 1 && st.positions && AH == 16 && AD == 256 && TOPK == 2048 && !out.att_out && MK >= 8 * AH * AD) {
    attn_qk_hmma_fast_kernel<<<dim3(TOPK / 64, 1, 1), 128, 0, stream>>>(
        ws->aq, st.attn_k_ptrs, active_ids, ws->logits, MK, st.positions, counts_ptr, shape);
    attn_softmax_fast_kernel<<<dim3(AH, 1), 256, 0, stream>>>(ws->logits, ws->probs);
    attn_pv_splitk_bf16_kernel<<<dim3(AD / 16, 8), 128, 0, stream>>>(
        ws->probs, st.attn_v_ptrs, active_ids, ws->scores, MK, counts_ptr);
    attn_pv_reduce_bf16_kernel<<<AH, AD, 0, stream>>>(ws->scores, ws->att_bf16);
    launch_packed(w.wo, ws->att_bf16, ws->z, ws->zscale, out.wo_out, B, stream);
  } else {
    const size_t qk_smem = (size_t)(AH * AD + 16 * AD) * sizeof(__half) +
                           (size_t)(AH * 16) * sizeof(float);
    dim3 qk_grid(TOPK / 16, 1, B);
    attn_qk_hmma_kernel<<<qk_grid, 256, qk_smem, stream>>>(
        ws->aq, st.attn_k_ptrs, active_ids, ws->logits,
        1, MK, 0, st.positions, counts_ptr, shape);
    const size_t smem_bytes = (size_t)(TOPK + 18) * sizeof(float);
    dim3 softmax_grid(AH, B);
    attn_softmax_kernel<<<softmax_grid, 256, smem_bytes, stream>>>(
        ws->logits, ws->probs, 1, shape);
    dim3 pv_grid(AD / 64, B);
    attn_pv_hmma_kernel<<<pv_grid, 256, 0, stream>>>(
        ws->probs, st.attn_v_ptrs, active_ids, att_dst,
        1, MK, counts_ptr, shape);
    const int att_count = B * AH * AD;
    float_to_bf16_kernel<<<(att_count + 255) / 256, 256, 0, stream>>>(
        att_dst, ws->att_bf16, (size_t)att_count);
    launch_packed(w.wo, ws->att_bf16, ws->z, ws->zscale, out.wo_out, B, stream);
  }

  if (out.selected_ids && out.selected_ids != active_ids)
    DSA_STEP_CHECK(cudaMemcpyAsync(out.selected_ids, active_ids,
                                   (size_t)B * TOPK * sizeof(int),
                                   cudaMemcpyDeviceToDevice, stream));
}

} // namespace dsa_decode_bf16
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
