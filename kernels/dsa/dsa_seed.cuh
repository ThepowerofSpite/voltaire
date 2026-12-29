// Previous-selection-seeded exact top-k.  Fast rows compact only scores above
// a seed threshold; rows without enough survivors use the full-cut fallback.
#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include <cstddef>
#include <cstdint>

namespace dsa_seed {

template<int IH, int ID, class Format>
__device__ __forceinline__ float score_key(const float* qpanel, const float* wpanel,
    const typename Format::KeyStorage* key_bytes, const typename Format::ScaleStorage* key_scales,
    const float* lut, int j, int lane, typename Format::KeyDecode key_decode) {
  float kv[IH][4];
  #pragma unroll
  for (int h = 0; h < IH; ++h)
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int d = lane + 32 * r;
      kv[h][r] = key_decode(key_bytes[(size_t)j * ID + d], key_scales[j], lut);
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
  return acc;
}

template<int IH, int ID, class Format>
__global__ void threshold_kernel(const typename Format::QueryStorage* __restrict__ q,
    const typename Format::KeyStorage* __restrict__ key_bytes,
    const typename Format::ScaleStorage* __restrict__ key_scales,
    const typename Format::WeightStorage* __restrict__ weights,
    const int* __restrict__ previous_ids, float* __restrict__ thresholds,
    int* __restrict__ candidate_count, int* __restrict__ overflow, int* __restrict__ fallback,
    int T, int n, int start, int topk, const int* __restrict__ starts,
    float index_scale, typename Format::QueryDecode query_decode, typename Format::KeyDecode key_decode,
    typename Format::WeightDecode weight_decode) {
  __shared__ float qpanel[IH * ID], wpanel[IH], lut[Format::KeyDecode::LUT_SIZE];
  __shared__ float warp_min[8];
  __shared__ int warp_valid[8];
  const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int b = row / T, t = row % T;
  const int pos = (starts ? starts[b] : start) + t;
  const auto* q_row = q + (size_t)row * IH * ID;
  const auto* key_bytes_row = key_bytes + (size_t)b * n * ID;
  const auto* key_scales_row = key_scales + (size_t)b * n;
  const auto* weights_row = weights + (size_t)row * IH;
  for (int i = tid; i < Format::KeyDecode::LUT_SIZE; i += blockDim.x) key_decode.init_lut(i, lut);
  for (int i = tid; i < IH * ID; i += blockDim.x) qpanel[i] = query_decode(q_row[i]);
  if (tid < IH) wpanel[tid] = weight_decode(weights_row[tid]) * index_scale;
  __syncthreads();
  float local_min = CUDART_INF_F;
  int local_valid = 0;
  for (int j = warp; j < topk; j += 8) {
    const int id = previous_ids[(size_t)row * topk + j];
    if (id >= 0 && id <= pos && id < n) {
      const float s = score_key<IH, ID, Format>(qpanel, wpanel, key_bytes_row,
                                                key_scales_row, lut, id, lane, key_decode);
      if (lane == 0) { local_min = fminf(local_min, s); ++local_valid; }
    }
  }
  #pragma unroll
  for (int off = 16; off; off >>= 1) local_min = fminf(local_min, __shfl_xor_sync(0xffffffffu, local_min, off));
  if (lane == 0) { warp_min[warp] = local_min; warp_valid[warp] = local_valid; }
  __syncthreads();
  if (tid == 0) {
    float m = CUDART_INF_F;
    int valid = 0;
    #pragma unroll
    for (int w = 0; w < 8; ++w) { m = fminf(m, warp_min[w]); valid += warp_valid[w]; }
    thresholds[row] = valid ? m : -CUDART_INF_F;
    candidate_count[row] = 0;
    overflow[row] = 0;
    fallback[row] = 0;
  }
}

template<int IH, int ID, class Format>
__global__ void compact_score_kernel(const typename Format::QueryStorage* __restrict__ q,
    const typename Format::KeyStorage* __restrict__ key_bytes,
    const typename Format::ScaleStorage* __restrict__ key_scales,
    const typename Format::WeightStorage* __restrict__ weights,
    const float* __restrict__ thresholds, float* __restrict__ candidate_scores,
    int* __restrict__ candidate_map, int* __restrict__ candidate_count,
    int* __restrict__ overflow, int* __restrict__ fallback,
    int T, int n, int start, int topk, const int* __restrict__ starts,
    int key_tile, int candidate_capacity, float index_scale,
    typename Format::QueryDecode query_decode, typename Format::KeyDecode key_decode,
    typename Format::WeightDecode weight_decode) {
  __shared__ float qpanel[IH * ID], wpanel[IH], lut[Format::KeyDecode::LUT_SIZE];
  const int tile = blockIdx.x, row = blockIdx.y, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int b = row / T, t = row % T;
  const int pos = (starts ? starts[b] : start) + t;
  const auto* q_row = q + (size_t)row * IH * ID;
  const auto* key_bytes_row = key_bytes + (size_t)b * n * ID;
  const auto* key_scales_row = key_scales + (size_t)b * n;
  const auto* weights_row = weights + (size_t)row * IH;
  const float threshold = thresholds[row];
  if (threshold == -CUDART_INF_F) {
    if (tid == 0) { fallback[row] = 1; overflow[row] = 1; }
    return;
  }
  for (int i = tid; i < Format::KeyDecode::LUT_SIZE; i += blockDim.x) key_decode.init_lut(i, lut);
  for (int i = tid; i < IH * ID; i += blockDim.x) qpanel[i] = query_decode(q_row[i]);
  if (tid < IH) wpanel[tid] = weight_decode(weights_row[tid]) * index_scale;
  __syncthreads();
  const int base = tile * key_tile;
  for (int j = base + warp; j <= pos && j < n && j < base + key_tile; j += 8) {
    const float s = score_key<IH, ID, Format>(qpanel, wpanel, key_bytes_row,
                                               key_scales_row, lut, j, lane, key_decode);
    if (lane == 0) {
      candidate_map[(size_t)row * n + j] = -1;
      if (s >= threshold) {
        const int index = atomicAdd(&candidate_count[row], 1);
        if (index < candidate_capacity) {
          candidate_scores[(size_t)row * candidate_capacity + index] = s;
          candidate_map[(size_t)row * n + j] = index;
        } else overflow[row] = 1;
      }
    }
  }
}

__global__ void select_compact_kernel(const float* __restrict__ candidate_scores,
    const int* __restrict__ candidate_map, const int* __restrict__ candidate_count,
    const int* __restrict__ overflow, int* __restrict__ fallback, int* __restrict__ ids,
    int T, int n, int start, int topk, const int* __restrict__ starts,
    int candidate_capacity) {
  __shared__ unsigned hist[256], prefix, need;
  __shared__ unsigned written, equal_before, chunk_base;
  __shared__ unsigned equal_count[8], take_count[8], equal_prefix[8], take_prefix[8];
  __shared__ unsigned chunk_equal_total;
  const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int b = row / T, t = row % T;
  const int pos = (starts ? starts[b] : start) + t;
  int* id_row = ids + (size_t)row * topk;
  const int count = candidate_count[row];
  if (overflow[row] || count < topk) {
    if (tid == 0) fallback[row] = 1;
    return;
  }
  const float* scores = candidate_scores + (size_t)row * candidate_capacity;
  const int* map = candidate_map + (size_t)row * n;
  if (tid == 0) { prefix = 0; need = topk; written = 0; equal_before = 0; }
  __syncthreads();
  for (int shift = 24; shift >= 0; shift -= 8) {
    if (tid < 256) hist[tid] = 0;
    __syncthreads();
    const unsigned mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
    for (int i = tid; i < count; i += blockDim.x) {
      const unsigned key = order_key(scores[i]);
      if ((key & mask) == prefix) atomicAdd(&hist[(key >> shift) & 255], 1u);
    }
    __syncthreads();
    if (tid == 0) {
      unsigned skip = 0, chosen = 0;
      for (int bkt = 255; bkt >= 0; --bkt) {
        const unsigned c = hist[bkt];
        if (c && skip + c >= need) { chosen = (unsigned)bkt; break; }
        skip += c;
      }
      prefix = (prefix & mask) | (chosen << shift);
      need -= skip;
    }
    __syncthreads();
  }
  const unsigned full = 0xffffffffu;
  for (int base = 0; base <= pos && base < n; base += 256) {
    const int i = base + tid;
    const bool valid = i <= pos && i < n;
    const int candidate = valid ? map[i] : -1;
    const unsigned key = candidate >= 0 ? order_key(scores[candidate]) : 0;
    const bool greater = candidate >= 0 && key > prefix;
    const bool equal = candidate >= 0 && key == prefix;
    const unsigned eb = __ballot_sync(full, equal);
    if (lane == 0) equal_count[warp] = __popc(eb);
    __syncthreads();
    if (tid == 0) {
      unsigned ep = 0;
      for (int w = 0; w < 8; ++w) { equal_prefix[w] = ep; ep += equal_count[w]; }
      chunk_equal_total = ep;
    }
    __syncthreads();
    const unsigned equal_rank = equal_before + equal_prefix[warp] + __popc(eb & ((1u << lane) - 1u));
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
      const unsigned out = chunk_base + take_prefix[warp] + __popc(tb & ((1u << lane) - 1u));
      id_row[out] = i;
    }
  }
}

template<int IH, int ID, class Format>
inline void launch_seeded_select(OptWorkspace& d, int topk, int candidate_extra,
                                 int key_tile, float index_scale, cudaStream_t stream = 0) {
  const int rows = d.base.T * d.base.batch;
  const int candidate_capacity = topk + candidate_extra;
  if (d.candidate_capacity != candidate_capacity) {
    cudaFree(d.seed_thresholds); cudaFree(d.candidate_scores); cudaFree(d.candidate_map);
    cudaFree(d.candidate_count); cudaFree(d.overflow); cudaFree(d.fallback);
    d.seed_thresholds = nullptr; d.candidate_scores = nullptr; d.candidate_map = nullptr;
    d.candidate_count = nullptr; d.overflow = nullptr; d.fallback = nullptr;
    d.candidate_capacity = candidate_capacity;
  }
  if (!d.seed_thresholds) DSA_DENSE_CHECK(cudaMalloc(&d.seed_thresholds, (size_t)rows * sizeof(float)));
  if (!d.candidate_scores) DSA_DENSE_CHECK(cudaMalloc(&d.candidate_scores, (size_t)rows * candidate_capacity * sizeof(float)));
  if (!d.candidate_map) DSA_DENSE_CHECK(cudaMalloc(&d.candidate_map, (size_t)rows * d.base.n * sizeof(int)));
  if (!d.candidate_count) DSA_DENSE_CHECK(cudaMalloc(&d.candidate_count, (size_t)rows * sizeof(int)));
  if (!d.overflow) DSA_DENSE_CHECK(cudaMalloc(&d.overflow, (size_t)rows * sizeof(int)));
  if (!d.fallback) DSA_DENSE_CHECK(cudaMalloc(&d.fallback, (size_t)rows * sizeof(int)));
  if (!d.gaps) {
    DSA_DENSE_CHECK(cudaMalloc(&d.gaps, (size_t)rows * sizeof(float)));
    DSA_DENSE_CHECK(cudaMemsetAsync(d.gaps, 0, (size_t)rows * sizeof(float), stream));
  }
  if (!d.corrected) DSA_DENSE_CHECK(cudaMalloc(&d.corrected, (size_t)rows * sizeof(int)));
  threshold_kernel<IH, ID, Format><<<rows, 256, 0, stream>>>(
      d.base.iq, d.base.ik, d.base.is, d.base.weights, d.base.ids, d.seed_thresholds,
      d.candidate_count, d.overflow, d.fallback, d.base.T, d.base.n, d.base.start, topk, d.base.starts,
      index_scale, typename Format::QueryDecode{}, typename Format::KeyDecode{},
      typename Format::WeightDecode{});
  dim3 score_grid((d.base.n + key_tile - 1) / key_tile, rows);
  compact_score_kernel<IH, ID, Format><<<score_grid, 256, 0, stream>>>(
      d.base.iq, d.base.ik, d.base.is, d.base.weights, d.seed_thresholds, d.candidate_scores, d.candidate_map,
      d.candidate_count, d.overflow, d.fallback, d.base.T, d.base.n, d.base.start, topk, d.base.starts,
      key_tile, candidate_capacity, index_scale, typename Format::QueryDecode{},
      typename Format::KeyDecode{}, typename Format::WeightDecode{});
  select_compact_kernel<<<rows, 256, 0, stream>>>(
      d.candidate_scores, d.candidate_map, d.candidate_count, d.overflow, d.fallback, d.base.ids,
      d.base.T, d.base.n, d.base.start, topk, d.base.starts, candidate_capacity);
  dsa_dense::launch_rescore_small_gap<IH, ID, Format>(d.base.iq, d.base.ik, d.base.is, d.base.weights, d.base.scores,
      d.gaps, d.corrected, d.base.T, d.base.n, d.base.start, topk,
      std::numeric_limits<float>::infinity(), index_scale, stream, d.base.batch, d.base.starts,
      key_tile, d.fallback, d.base.counts, d.base.ik_ptrs, d.base.is_ptrs);
  launch_select_parallel(d.base, stream, d.fallback, nullptr, nullptr, nullptr, nullptr, d.base.counts);
}
} // namespace dsa_seed
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
