// Stage C experiments.  The accepted stage A+B implementation remains in
// dsa.cu; this file includes it only to reuse its host reference and baseline
// kernels, then adds one optimized component at a time.
#define main dsa_original_main
#include "dsa.cu"
#undef main
#include <mma.h>
#include <thread>
#include "dsa_dense.cuh"

namespace wmma = nvcuda::wmma;

namespace {

// ---------- Parallel, position-ordered top-k emitter ----------
__global__ void select_parallel_kernel(const float* __restrict__ scores, int n,
                                       int T, int start, int* __restrict__ ids,
                                       const int* __restrict__ starts,
                                       const int* __restrict__ skip_rows,
                                       const int* __restrict__ previous_ids,
                                       int* __restrict__ fallback_out,
                                       int* __restrict__ survivor_counts,
                                       int* __restrict__ selected_map,
                                       const int* __restrict__ counts) {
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
    for (int j = tid; j < TOPK; j += blockDim.x)
      id_row[j] = j;
    return;
  }
  __shared__ float seed_threshold, warp_min[8];
  __shared__ int warp_valid[8], survivors, seed_valid;
  if (tid == 0) {
    seed_threshold = -CUDART_INF_F;
    survivors = TOPK;
    seed_valid = 0;
    if (fallback_out) fallback_out[row] = 0;
  }
  __syncthreads();
  if (previous_ids && selected_map) {
    __shared__ float warp_max[8], max_excluded;
    __shared__ int warp_max_pos[8], max_excluded_pos, max_selected_tied_pos, warp_selected_pos[8];
    __shared__ int fast_accept, need_tiebreak;
    for (int i = tid; i <= pos && i < n_b; i += blockDim.x) selected_map[(size_t)row * n + i] = 0;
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
        local_selected_pos = max(local_selected_pos, __shfl_xor_sync(0xffffffffu, local_selected_pos, off));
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
      const unsigned key = active ? order_key(s) : 0;
      if (active && (key & mask) == prefix) atomicAdd(&hist[(key >> shift) & 255], 1u);
      if (shift == 24 && attempt == 0 && previous_ids && active) atomicAdd(&survivors, 1);
    }
    __syncthreads();
    if (tid == 0) {
      unsigned skip = 0, chosen = 0;
      for (int b = 255; b >= 0; --b) {
        const unsigned count = hist[b];
        if (count && skip + count >= need) { chosen = (unsigned)b; break; }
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
    const float s = valid ? score_row[i] : -CUDART_INF_F;
    const bool active = valid && s >= seed_threshold;
    const unsigned key = active ? order_key(s) : 0;
    const bool greater = active && key > prefix;
    const bool equal = active && key == prefix;
    const unsigned eb = __ballot_sync(full, equal);
    if (lane == 0) equal_count[warp] = __popc(eb);
    __syncthreads();
    if (tid == 0) {
      unsigned ep = 0;
      for (int w = 0; w < 8; ++w) {
        equal_prefix[w] = ep;
        ep += equal_count[w];
      }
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
      for (int w = 0; w < 8; ++w) {
        take_prefix[w] = tp;
        tp += take_count[w];
      }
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
    }
    __syncthreads();
    continue;
  }
  if (attempt == 1 && written != TOPK && fallback_out) fallback_out[row] = 1;
  break;
  }
}

// ---------- HMMA index scoring: 64 queries per packed key tile ----------
__global__ void score_hmma_kernel(const float* __restrict__ q,
                                  const uint8_t* __restrict__ key_bytes,
                                  const float* __restrict__ key_scales,
                                  const float* __restrict__ weights,
                                  float* __restrict__ scores, int T, int n) {
  constexpr int Q = 64, N = 16;
  __shared__ __align__(16) __half qtile[Q * ID];
  __shared__ __align__(16) __half keys[N * ID];
  __shared__ float dot[Q * N];
  __shared__ float accum[Q * N];
  __shared__ float lut[256];
  const int tid = threadIdx.x;
  const int q0 = blockIdx.y * Q;
  const int k0 = blockIdx.x * N;
  for (int i = tid; i < 256; i += blockDim.x) lut[i] = fp8_value(i);
  __syncthreads();
  for (int i = tid; i < N * ID; i += blockDim.x) {
    const int k = i / ID, d = i % ID, key = k0 + k;
    float x = key < n ? lut[key_bytes[(size_t)key * ID + d]] * key_scales[key] : 0.0f;
    keys[i] = __float2half_rn(x);
  }
  for (int i = tid; i < Q * N; i += blockDim.x) accum[i] = 0.0f;
  __syncthreads();
  const int warp = tid >> 5;
  for (int h = 0; h < IH; ++h) {
    for (int i = tid; i < Q * ID; i += blockDim.x) {
      const int row = i / ID, d = i % ID, query = q0 + row;
      const float x = query < T ? q[((size_t)query * IH + h) * ID + d] : 0.0f;
      qtile[i] = __float2half_rn(x);
    }
    __syncthreads();
    if (warp < Q / 16) {
      wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
      wmma::fill_fragment(acc, 0.0f);
      #pragma unroll
      for (int k = 0; k < ID / 16; ++k) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b;
        wmma::load_matrix_sync(a, qtile + warp * 16 * ID + k * 16, ID);
        wmma::load_matrix_sync(b, keys + k * 16, ID);
        wmma::mma_sync(acc, a, b, acc);
      }
      wmma::store_matrix_sync(dot + warp * 16 * N, acc, N, wmma::mem_row_major);
    }
    __syncthreads();
    for (int i = tid; i < Q * N; i += blockDim.x) {
      const int row = i / N, query = q0 + row;
      const float w = query < T ? weights[(size_t)query * IH + h] * INDEX_SCALE : 0.0f;
      accum[i] = __fadd_rn(accum[i], __fmul_rn(fmaxf(dot[i], 0.0f), w));
    }
    __syncthreads();
  }
  for (int i = tid; i < Q * N; i += blockDim.x) {
    const int row = i / N, col = i % N;
    const int query = q0 + row, key = k0 + col;
    if (query < T && key < n) scores[(size_t)query * n + key] = accum[i];
  }
}

// ---------- Shared-tile HMMA attention ----------
__global__ void attn_qk_hmma_kernel(const float* __restrict__ q,
                                    const uint8_t* __restrict__ k_bytes,
                                    const float* __restrict__ k_scales,
                                    const int* __restrict__ ids,
                                    float* __restrict__ logits, int T, int n, int start,
                                    const int* __restrict__ starts,
                                    const int* __restrict__ counts,
                                    uint8_t* const* __restrict__ k_ptrs,
                                    float* const* __restrict__ k_scale_ptrs) {
  constexpr int N = 16;
  __shared__ __align__(16) __half qtile[AH * AD];
  __shared__ __align__(16) __half ktile[N * AD];
  __shared__ float dot[AH * N];
  __shared__ float lut[256];
  const int tid = threadIdx.x;
  const int b = blockIdx.z, t = blockIdx.y;
  const int row = b * T + t;
  const int j0 = blockIdx.x * N;
  const int pos = (starts ? starts[b] : start) + t;
  const int n_b = counts ? counts[b] : n;
  const float* q_row = q + (size_t)row * AH * AD;
  const uint8_t* k_bytes_b = k_ptrs ? k_ptrs[b] : k_bytes + (size_t)b * n * AD;
  const float* k_scales_b = k_scale_ptrs ? k_scale_ptrs[b] : k_scales + (size_t)b * n * 2;
  const int* ids_row = ids + (size_t)row * TOPK;
  float* logits_row = logits + (size_t)row * AH * TOPK;
  for (int i = tid; i < 256; i += blockDim.x) lut[i] = fp8_value(i);
  __syncthreads();  // the whole table before anyone reads it: a key byte may be any entry
  __syncthreads();  // the whole table before anyone reads it: a key byte may be any entry
  for (int i = tid; i < AH * AD; i += blockDim.x) {
    const int h = i / AD, d = i % AD;
    qtile[i] = __float2half_rn(q_row[(size_t)h * AD + d]);
  }
  for (int i = tid; i < N * AD; i += blockDim.x) {
    const int row = i / AD, d = i % AD;
    const int id = ids_row[j0 + row];
    float x = id >= 0 && id < n_b ?
        lut[k_bytes_b[(size_t)id * AD + d]] * k_scales_b[id * 2 + (d >> 7)] : 0.0f;
    ktile[i] = __float2half_rn(x);
  }
  __syncthreads();
  if (tid < 32) {
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);
    #pragma unroll
    for (int k = 0; k < AD / 16; ++k) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b;
      wmma::load_matrix_sync(a, qtile + k * 16, AD);
      wmma::load_matrix_sync(b, ktile + k * 16, AD);
      wmma::mma_sync(acc, a, b, acc);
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
                                    __half* __restrict__ probs, int T) {
  __shared__ float s_logits[TOPK];
  __shared__ float s_wmax[8], s_wsum[8];
  __shared__ float s_max, s_total;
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
    s_max = m;
  }
  __syncthreads();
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
    s_total = z;
  }
  __syncthreads();
  for (int j = tid; j < TOPK; j += blockDim.x)
    probs[base + j] = __float2half_rn(__fmul_rn(__fdiv_rn(expf(s_logits[j] - s_max), s_total), 1024.0f));
}

__global__ void attn_pv_hmma_kernel(const __half* __restrict__ probs,
                                    const uint8_t* __restrict__ v_bytes,
                                    const float* __restrict__ v_scales,
                                    const int* __restrict__ ids,
                                    float* __restrict__ out, int T, int n, int start,
                                    const int* __restrict__ counts,
                                    uint8_t* const* __restrict__ v_ptrs,
                                    float* const* __restrict__ v_scale_ptrs) {
  constexpr int DG = 64, N = 16, GROUPS = AD / DG;
  __shared__ __align__(16) __half vtile[N * DG];
  __shared__ float lut[256];
  const int tid = threadIdx.x;
  const int b = blockIdx.y, t = blockIdx.x / GROUPS;
  const int row = b * T + t;
  const int n_b = counts ? counts[b] : n;
  const int group = blockIdx.x % GROUPS;
  const int d0 = group * DG;
  const int* ids_row = ids + (size_t)row * TOPK;
  const __half* probs_row = probs + (size_t)row * AH * TOPK;
  const uint8_t* v_bytes_b = v_ptrs ? v_ptrs[b] : v_bytes + (size_t)b * n * AD;
  const float* v_scales_b = v_scale_ptrs ? v_scale_ptrs[b] : v_scales + (size_t)b * n * 2;
  float* out_row = out + (size_t)row * AH * AD;
  (void)start;
  for (int i = tid; i < 256; i += blockDim.x) lut[i] = fp8_value(i);
  __syncthreads();
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[4];
  if (tid < 32) {
    #pragma unroll
    for (int g = 0; g < 4; ++g) wmma::fill_fragment(acc[g], 0.0f);
  }
  for (int j0 = 0; j0 < TOPK; j0 += N) {
    for (int i = tid; i < N * DG; i += blockDim.x) {
      const int row = i / DG, d = i % DG;
      const int id = ids_row[j0 + row];
      const int dim = d0 + d;
      float x = id >= 0 && id < n_b ?
          lut[v_bytes_b[(size_t)id * AD + dim]] * v_scales_b[id * 2 + (dim >> 7)] : 0.0f;
      vtile[i] = __float2half_rn(x);
    }
    __syncthreads();
    if (tid < 32) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
      wmma::load_matrix_sync(a, probs_row + j0, TOPK);
      #pragma unroll
      for (int g = 0; g < 4; ++g) {
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b;
        wmma::load_matrix_sync(b, vtile + g * 16, DG);
        wmma::mma_sync(acc[g], a, b, acc[g]);
      }
    }
    __syncthreads();
  }
  if (tid < 32) {
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
      // Softmax probabilities were lifted by 1024 before FP16 rounding.
      #pragma unroll
      for (int e = 0; e < 8; ++e) acc[g].x[e] = __fmul_rn(acc[g].x[e], 0.0009765625f);
      wmma::store_matrix_sync(out_row + d0 + g * 16,
                              acc[g], AD, wmma::mem_row_major);
    }
  }
}

// attn_pv_hmma_kernel for few rows: 16 columns a block instead of 64, so 16 blocks a row instead of 4, and 64 keys decoded at a time instead of 16.
// Every group of 16 columns is still one warp's sum over the same blocks of 16 keys in the same order, so every bit of the result is the same.
__global__ void attn_pv_fine_kernel(const __half* __restrict__ probs, const int* __restrict__ ids, float* __restrict__ out, int T,
                                    const int* __restrict__ counts, uint8_t* const* __restrict__ v_ptrs, float* const* __restrict__ v_scale_ptrs) {
  constexpr int KEYS = 64, DG = 16, GROUPS = AD / DG;
  static_assert(TOPK % KEYS == 0 && AD % DG == 0);
  __shared__ __align__(16) __half vtile[KEYS * DG];
  __shared__ float lut[256];
  const int tid = threadIdx.x, b = blockIdx.y, row = b * T + blockIdx.x / GROUPS, d0 = blockIdx.x % GROUPS * DG, n_b = counts[b];
  const int* ids_row = ids + (size_t)row * TOPK;
  const __half* probs_row = probs + (size_t)row * AH * TOPK;
  const uint8_t* v_bytes = v_ptrs[b];
  const float* v_scales = v_scale_ptrs[b];
  for (int i = tid; i < 256; i += blockDim.x) lut[i] = fp8_value(i);
  __syncthreads();
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
  if (tid < 32) wmma::fill_fragment(acc, 0.0f);
  for (int j0 = 0; j0 < TOPK; j0 += KEYS) {
    for (int i = tid; i < KEYS * DG; i += blockDim.x) {
      const int id = ids_row[j0 + i / DG], dim = d0 + i % DG;
      vtile[i] = __float2half_rn(id >= 0 && id < n_b ? lut[v_bytes[(size_t)id * AD + dim]] * v_scales[id * 2 + (dim >> 7)] : 0.0f);
    }
    __syncthreads();
    if (tid < 32) {
      for (int k = 0; k < KEYS; k += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> p;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> v;
        wmma::load_matrix_sync(p, probs_row + j0 + k, TOPK);
        wmma::load_matrix_sync(v, vtile + k * DG, DG);
        wmma::mma_sync(acc, p, v, acc);
      }
    }
    __syncthreads();
  }
  if (tid < 32) {
    for (int e = 0; e < 8; ++e) acc.x[e] = __fmul_rn(acc.x[e], 0.0009765625f);  // the probabilities were lifted by 1024
    wmma::store_matrix_sync(out + (size_t)row * AH * AD + d0, acc, AD, wmma::mem_row_major);
  }
}


// Bit-exact FP8 E4M3 decode matching fp8_value(b) for all 256 byte values (0/256 mismatches incl. -0.0f and NaN->+0.0f).
__device__ __forceinline__ float attn_fp8_decode(uint32_t c) {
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

__device__ __forceinline__ uint32_t attn_pack_h2(float a, float b) {
  const __half2 h = __halves2half2(__float2half_rn(a), __float2half_rn(b));
  return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ void attn_decode16_to_h2(uint4 kb, float sc, uint4& o0, uint4& o1) {
  auto dec4 = [&](uint32_t w, uint32_t& p0, uint32_t& p1) {
    const float f0 = attn_fp8_decode(w & 0xffu) * sc;
    const float f1 = attn_fp8_decode((w >> 8) & 0xffu) * sc;
    const float f2 = attn_fp8_decode((w >> 16) & 0xffu) * sc;
    const float f3 = attn_fp8_decode(w >> 24) * sc;
    p0 = attn_pack_h2(f0, f1);
    p1 = attn_pack_h2(f2, f3);
  };
  dec4(kb.x, o0.x, o0.y);
  dec4(kb.y, o0.z, o0.w);
  dec4(kb.z, o1.x, o1.y);
  dec4(kb.w, o1.z, o1.w);
}

// 4 warps/block (128 threads), N=64 keys/block (16 keys/warp). Exact same 16x16x16 WMMA order as attn_qk_hmma_kernel.
__global__ void __launch_bounds__(128)
attn_qk_hmma_fast_kernel(const float* __restrict__ q,
                         const uint8_t* __restrict__ k_bytes,
                         const float* __restrict__ k_scales,
                         const int* __restrict__ ids,
                         float* __restrict__ logits, int T, int n, int start,
                         const int* __restrict__ starts,
                         const int* __restrict__ counts,
                         uint8_t* const* __restrict__ k_ptrs,
                         float* const* __restrict__ k_scale_ptrs) {
  __shared__ __align__(16) __half qtile[AH * AD];       // 8 KB
  __shared__ __align__(16) __half ktile[4][16 * 64];    // 8 KB (per warp: 16 keys x 64 dims)
  __shared__ __align__(16) float dot[4][AH * 16];       // 4 KB (per warp: 16 heads x 16 keys)
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int b = blockIdx.z, t = blockIdx.y;
  const int row = b * T + t;
  const int j0_w = blockIdx.x * 64 + warp * 16;
  const int pos = (starts ? starts[b] : start) + t;
  const int n_b = counts ? counts[b] : n;
  const float* q_row = q + (size_t)row * AH * AD;
  const uint8_t* k_bytes_b = k_ptrs ? k_ptrs[b] : k_bytes + (size_t)b * n * AD;
  const float* k_scales_b = k_scale_ptrs ? k_scale_ptrs[b] : k_scales + (size_t)b * n * 2;
  const int* ids_row = ids + (size_t)row * TOPK;
  float* logits_row = logits + (size_t)row * AH * TOPK;

  // Load q_row [16, 256] FP32 -> qtile FP16 via float4 (128 threads x 8 float4 = 4096 floats)
  const float4* q4 = reinterpret_cast<const float4*>(q_row);
  uint2* qt4 = reinterpret_cast<uint2*>(qtile);
#pragma unroll
  for (int i = tid; i < (AH * AD) / 4; i += 128) {
    const float4 v = q4[i];
    qt4[i] = make_uint2(attn_pack_h2(v.x, v.y), attn_pack_h2(v.z, v.w));
  }
  __syncthreads();

  // Each warp owns 16 keys (j0_w..j0_w+15): 2 lanes per key (k_loc = lane>>1, half_c = lane&1) load 32 bytes/chunk.
  const int k_loc = lane >> 1, half_c = lane & 1;
  const int my_id = ids_row[j0_w + k_loc];
  const bool valid = (my_id >= 0 && my_id < n_b);
  const float sc0 = valid ? k_scales_b[(size_t)my_id * 2 + 0] : 0.0f;
  const float sc1 = valid ? k_scales_b[(size_t)my_id * 2 + 1] : 0.0f;
  const uint8_t* kptr = valid ? (k_bytes_b + (size_t)my_id * AD) : nullptr;

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
  wmma::fill_fragment(acc, 0.0f);

#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const int d_off = c * 64 + half_c * 32;
    const float sc = (c < 2) ? sc0 : sc1;
    uint4 o0 = make_uint4(0, 0, 0, 0), o1 = make_uint4(0, 0, 0, 0);
    uint4 o2 = make_uint4(0, 0, 0, 0), o3 = make_uint4(0, 0, 0, 0);
    if (valid) {
      const uint4 kb0 = *reinterpret_cast<const uint4*>(kptr + d_off);
      const uint4 kb1 = *reinterpret_cast<const uint4*>(kptr + d_off + 16);
      attn_decode16_to_h2(kb0, sc, o0, o1);
      attn_decode16_to_h2(kb1, sc, o2, o3);
    }
    uint4* dst = reinterpret_cast<uint4*>(&ktile[warp][k_loc * 64 + half_c * 32]);
    dst[0] = o0; dst[1] = o1; dst[2] = o2; dst[3] = o3;
    __syncwarp();
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
      wmma::load_matrix_sync(fa, qtile + c * 64 + k * 16, AD);
      wmma::load_matrix_sync(fb, &ktile[warp][k * 16], 64);
      wmma::mma_sync(acc, fa, fb, acc);
    }
    __syncwarp();
  }
  wmma::store_matrix_sync(&dot[warp][0], acc, 16, wmma::mem_row_major);
  __syncwarp();
  // Coalesced store: lanes 0..15 write j=0..15 for even heads, lanes 16..31 write j=0..15 for odd heads
  const int j = lane & 15;
  const int id_j = ids_row[j0_w + j];
  const bool ok = (id_j >= 0 && id_j <= pos);
  const int h0 = lane >> 4;
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    const int h = h0 + r * 2;
    logits_row[(size_t)h * TOPK + j0_w + j] = ok ? dot[warp][h * 16 + j] * ATTN_SCALE : -CUDART_INF_F;
  }
}

// Register-cached softmax: exact same reduction order and __fadd_rn/__fdiv_rn/__fmul_rn as attn_softmax_kernel, 1 expf/elem.
__global__ void __launch_bounds__(256)
attn_softmax_fast_kernel(const float* __restrict__ logits,
                         __half* __restrict__ probs, int T) {
  static_assert(TOPK == 2048);
  __shared__ float s_wmax[8], s_wsum[8];
  __shared__ float s_max, s_total;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int b = blockIdx.y, th = blockIdx.x, t = th / AH, h = th % AH;
  const int row = b * T + t;
  const size_t base = ((size_t)row * AH + h) * TOPK;
  float v[8];
  float peak = -CUDART_INF_F;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const float x = logits[base + tid + k * 256];
    v[k] = x;
    peak = fmaxf(peak, x);
  }
#pragma unroll
  for (int off = 16; off; off >>= 1)
    peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, off));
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
  for (int k = 0; k < 8; ++k) {
    const float p = expf(v[k] - mx);
    v[k] = p;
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
    s_total = z;
  }
  __syncthreads();
  const float tot = s_total;
#pragma unroll
  for (int k = 0; k < 8; ++k)
    probs[base + tid + k * 256] = __float2half_rn(__fmul_rn(__fdiv_rn(v[k], tot), 1024.0f));
}

// Double-buffered 64-thread (2-warp) attn_pv_fine: 1 uint4 V load/thread, 1 barrier/64 keys, overlapped loads + WMMA.
__global__ void __launch_bounds__(64)
attn_pv_fine_fast_kernel(const __half* __restrict__ probs, const int* __restrict__ ids, float* __restrict__ out, int T,
                         const int* __restrict__ counts, uint8_t* const* __restrict__ v_ptrs, float* const* __restrict__ v_scale_ptrs) {
  constexpr int KEYS = 64, DG = 16, GROUPS = AD / DG;
  static_assert(TOPK % KEYS == 0 && AD % DG == 0);
  __shared__ __align__(16) __half vtile[2][KEYS * DG];  // 4 KB double-buffered
  const int tid = threadIdx.x, b = blockIdx.y, row = b * T + blockIdx.x / GROUPS;
  const int d0 = (blockIdx.x % GROUPS) * DG, n_b = counts[b], sidx = d0 >> 7;
  const int* ids_row = ids + (size_t)row * TOPK;
  const __half* probs_row = probs + (size_t)row * AH * TOPK;
  const uint8_t* v_bytes = v_ptrs[b];
  const float* v_scales = v_scale_ptrs[b];

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
  if (tid < 32) wmma::fill_fragment(acc, 0.0f);

  auto load_raw = [&](int j0, uint4& kb, float& sc, bool& ok) {
    const int id = ids_row[j0 + tid];
    ok = (id >= 0 && id < n_b);
    if (ok) {
      kb = *reinterpret_cast<const uint4*>(v_bytes + (size_t)id * AD + d0);
      sc = v_scales[(size_t)id * 2 + sidx];
    }
  };
  auto store_tile = [&](int buf, uint4 kb, float sc, bool ok) {
    uint4 o0 = make_uint4(0, 0, 0, 0), o1 = make_uint4(0, 0, 0, 0);
    if (ok) attn_decode16_to_h2(kb, sc, o0, o1);
    uint4* dst = reinterpret_cast<uint4*>(&vtile[buf][tid * DG]);
    dst[0] = o0; dst[1] = o1;
  };

  uint4 kb; float sc = 0.0f; bool ok = false;
  load_raw(0, kb, sc, ok);
  store_tile(0, kb, sc, ok);
  __syncthreads();

  constexpr int STEPS = TOPK / KEYS;
#pragma unroll 1
  for (int step = 0; step < STEPS; ++step) {
    const int buf = step & 1;
    const int j0 = step * KEYS;
    const bool has_next = (step + 1 < STEPS);
    if (has_next) load_raw(j0 + KEYS, kb, sc, ok);
    if (tid < 32) {
#pragma unroll
      for (int k = 0; k < KEYS; k += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> p;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> v;
        wmma::load_matrix_sync(p, probs_row + j0 + k, TOPK);
        wmma::load_matrix_sync(v, &vtile[buf][k * DG], DG);
        wmma::mma_sync(acc, p, v, acc);
      }
    }
    if (has_next) {
      store_tile(buf ^ 1, kb, sc, ok);
      __syncthreads();
    }
  }
  if (tid < 32) {
#pragma unroll
    for (int e = 0; e < 8; ++e) acc.x[e] = __fmul_rn(acc.x[e], 0.0009765625f);
    wmma::store_matrix_sync(out + (size_t)row * AH * AD + d0, acc, AD, wmma::mem_row_major);
  }
}


__device__ __forceinline__ float select_ld_cs_f32(const float* p) {
  float v;
  asm("ld.global.cs.f32 %0, [%1];" : "=f"(v) : "l"(p));
  return v;
}

// 100% bit-identical fast top-k selector for prefill (no previous_ids/fallback/survivor_counts/selected_map, TOPK=2048).
// 2 HBM passes when candidate count <= 4608 (99.9%+ of rows), with exact 4-pass HBM fallback on overflow.
__global__ void __launch_bounds__(256)
select_parallel_fast_kernel(const float* __restrict__ scores, int n,
                            int T, int start, int* __restrict__ ids,
                            const int* __restrict__ starts,
                            const int* __restrict__ skip_rows,
                            const int* __restrict__ counts) {
  static_assert(TOPK == 2048);
  constexpr int MAX_CAND = 4608;
  const int b = blockIdx.y;
  const int t = blockIdx.x;
  const int row = b * T + t;
  if (skip_rows && skip_rows[row] == 0) return;
  const int pos = (starts ? starts[b] : start) + t;
  const int n_b = counts ? counts[b] : n;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  int* id_row = ids + (size_t)row * TOPK;
  if (pos < TOPK) {
    for (int j = tid; j < TOPK; j += 256) id_row[j] = j;
    return;
  }
  const int len = (pos + 1 < n_b) ? (pos + 1) : n_b;
  if (len <= TOPK) {
    for (int j = tid; j < len; j += 256) id_row[j] = j;
    return;
  }
  const float* score_row = scores + (size_t)row * n;

  __shared__ unsigned hist[2048];
  __shared__ unsigned cand_key[MAX_CAND];
  __shared__ int      cand_idx[MAX_CAND];
  __shared__ unsigned s_warp[8];
  __shared__ unsigned s_chosen, s_skip, s_chosen_cnt;
  __shared__ unsigned s_written, s_eq_before, s_chunk_base, s_eq_total;
  __shared__ unsigned s_eq_cnt[8], s_tk_cnt[8], s_eq_pref[8], s_tk_pref[8];

  auto warp_hist_add_full = [&](unsigned bin) {
    const unsigned same = __match_any_sync(0xffffffffu, bin);
    if (lane == (__ffs(same) - 1)) atomicAdd(&hist[bin], __popc(same));
  };
  auto warp_hist_add = [&](unsigned bin, bool valid) {
    const unsigned active = __ballot_sync(0xffffffffu, valid);
    if (valid) {
      const unsigned same = __match_any_sync(active, bin);
      if (lane == (__ffs(same) - 1)) atomicAdd(&hist[bin], __popc(same));
    }
  };
  auto find_bin = [&](int num_bins, unsigned target_need, unsigned& out_bin, unsigned& out_skip, unsigned& out_cnt) {
    const int per_t = num_bins >> 8;
    const int chunk = 255 - tid;
    unsigned my_sum = 0;
#pragma unroll
    for (int k = 0; k < per_t; ++k) my_sum += hist[chunk * per_t + k];
    unsigned v = my_sum;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const unsigned u = __shfl_up_sync(0xffffffffu, v, off);
      if (lane >= off) v += u;
    }
    if (lane == 31) s_warp[warp] = v;
    __syncthreads();
    if (warp == 0) {
      unsigned wv = (lane < 8) ? s_warp[lane] : 0u;
#pragma unroll
      for (int off = 1; off < 8; off <<= 1) {
        const unsigned u = __shfl_up_sync(0xffffffffu, wv, off);
        if (lane >= off) wv += u;
      }
      if (lane < 8) s_warp[lane] = wv;
    }
    __syncthreads();
    const unsigned warp_before = (warp > 0) ? s_warp[warp - 1] : 0u;
    const unsigned before_me = warp_before + (v - my_sum);
    if (before_me < target_need && before_me + my_sum >= target_need) {
      unsigned sk = before_me;
      for (int k = per_t - 1; k >= 0; --k) {
        const unsigned c = hist[chunk * per_t + k];
        if (c && sk + c >= target_need) {
          s_chosen = (unsigned)(chunk * per_t + k);
          s_skip = sk;
          s_chosen_cnt = c;
          break;
        }
        sk += c;
      }
    }
    __syncthreads();
    out_bin = s_chosen;
    out_skip = s_skip;
    out_cnt = s_chosen_cnt;
  };

  // Pass 1: 11-bit top histogram over score_row[0..len-1]
#pragma unroll
  for (int k = 0; k < 8; ++k) hist[tid + k * 256] = 0u;
  __syncthreads();
  int base = 0;
  for (; base + 1024 <= len; base += 1024) {
    const float s0 = select_ld_cs_f32(score_row + base + tid);
    const float s1 = select_ld_cs_f32(score_row + base + tid + 256);
    const float s2 = select_ld_cs_f32(score_row + base + tid + 512);
    const float s3 = select_ld_cs_f32(score_row + base + tid + 768);
    warp_hist_add_full(order_key(s0) >> 21);
    warp_hist_add_full(order_key(s1) >> 21);
    warp_hist_add_full(order_key(s2) >> 21);
    warp_hist_add_full(order_key(s3) >> 21);
  }
  for (; base < len; base += 256) {
    const int i = base + tid;
    const bool valid = (i < len);
    const unsigned bin = valid ? (order_key(select_ld_cs_f32(score_row + i)) >> 21) : 0u;
    warp_hist_add(bin, valid);
  }
  __syncthreads();

  unsigned top_bin = 0u, top_skip = 0u, top_cnt = 0u;
  find_bin(2048, TOPK, top_bin, top_skip, top_cnt);
  const unsigned total_cand = top_skip + top_cnt;
  const unsigned need_after_top = TOPK - top_skip;

  if (total_cand <= MAX_CAND) {
    // Fast path: Pass 2 compacts all candidates (key>>21 >= top_bin) in ascending index order into smem
    if (tid == 0) s_written = 0u;
    __syncthreads();
    for (int cb = 0; cb < len; cb += 256) {
      const int i = cb + tid;
      const bool valid = (i < len);
      const unsigned key = valid ? order_key(select_ld_cs_f32(score_row + i)) : 0u;
      const bool take = valid && ((key >> 21) >= top_bin);
      const unsigned tb = __ballot_sync(0xffffffffu, take);
      if (lane == 0) s_tk_cnt[warp] = __popc(tb);
      if (!__syncthreads_or(take)) continue;
      if (tid == 0) {
        unsigned tp = 0u;
        s_chunk_base = s_written;
#pragma unroll
        for (int w = 0; w < 8; ++w) { s_tk_pref[w] = tp; tp += s_tk_cnt[w]; }
        s_written += tp;
      }
      __syncthreads();
      if (take) {
        const unsigned out = s_chunk_base + s_tk_pref[warp] + __popc(tb & ((1u << lane) - 1u));
        cand_key[out] = key;
        cand_idx[out] = i;
      }
    }
    __syncthreads();

    // On-chip 11-bit middle radix pass (bits 20..10)
#pragma unroll
    for (int k = 0; k < 8; ++k) hist[tid + k * 256] = 0u;
    __syncthreads();
    for (unsigned cb = 0; cb < total_cand; cb += 256) {
      const unsigned c = cb + tid;
      const bool valid = (c < total_cand);
      const unsigned key = valid ? cand_key[c] : 0u;
      const bool m = valid && ((key >> 21) == top_bin);
      warp_hist_add((key >> 10) & 2047u, m);
    }
    __syncthreads();
    unsigned mid_bin = 0u, mid_skip = 0u, mid_cnt = 0u;
    find_bin(2048, need_after_top, mid_bin, mid_skip, mid_cnt);
    const unsigned top_mid = (top_bin << 11) | mid_bin;
    const unsigned need_after_mid = need_after_top - mid_skip;

    // On-chip 10-bit low radix pass (bits 9..0)
#pragma unroll
    for (int k = 0; k < 4; ++k) hist[tid + k * 256] = 0u;
    __syncthreads();
    for (unsigned cb = 0; cb < total_cand; cb += 256) {
      const unsigned c = cb + tid;
      const bool valid = (c < total_cand);
      const unsigned key = valid ? cand_key[c] : 0u;
      const bool m = valid && ((key >> 10) == top_mid);
      warp_hist_add(key & 1023u, m);
    }
    __syncthreads();
    unsigned lo_bin = 0u, lo_skip = 0u, lo_cnt = 0u;
    find_bin(1024, need_after_mid, lo_bin, lo_skip, lo_cnt);
    const unsigned final_prefix = (top_mid << 10) | lo_bin;
    const unsigned final_need = need_after_mid - lo_skip;

    // On-chip ascending-index emit
    if (tid == 0) { s_written = 0u; s_eq_before = 0u; }
    __syncthreads();
    for (unsigned cb = 0; cb < total_cand; cb += 256) {
      const unsigned c = cb + tid;
      const bool valid = (c < total_cand);
      const unsigned key = valid ? cand_key[c] : 0u;
      const bool greater = valid && (key > final_prefix);
      const bool equal = valid && (key == final_prefix);
      const unsigned eb = __ballot_sync(0xffffffffu, equal);
      if (lane == 0) s_eq_cnt[warp] = __popc(eb);
      __syncthreads();
      if (tid == 0) {
        unsigned ep = 0u;
#pragma unroll
        for (int w = 0; w < 8; ++w) { s_eq_pref[w] = ep; ep += s_eq_cnt[w]; }
        s_eq_total = ep;
      }
      __syncthreads();
      const unsigned eq_rank = s_eq_before + s_eq_pref[warp] + __popc(eb & ((1u << lane) - 1u));
      const bool take = greater || (equal && eq_rank < final_need);
      const unsigned tb = __ballot_sync(0xffffffffu, take);
      if (lane == 0) s_tk_cnt[warp] = __popc(tb);
      __syncthreads();
      if (tid == 0) {
        unsigned tp = 0u;
        s_chunk_base = s_written;
#pragma unroll
        for (int w = 0; w < 8; ++w) { s_tk_pref[w] = tp; tp += s_tk_cnt[w]; }
        s_written += tp;
        s_eq_before += s_eq_total;
      }
      __syncthreads();
      if (take) {
        const unsigned out = s_chunk_base + s_tk_pref[warp] + __popc(tb & ((1u << lane) - 1u));
        id_row[out] = cand_idx[c];
      }
    }
    return;
  }

  // Exact HBM fallback (4 passes total) if boundary bin + above > MAX_CAND
#pragma unroll
  for (int k = 0; k < 8; ++k) hist[tid + k * 256] = 0u;
  __syncthreads();
  for (int cb = 0; cb < len; cb += 256) {
    const int i = cb + tid;
    const bool valid = (i < len);
    const unsigned key = valid ? order_key(select_ld_cs_f32(score_row + i)) : 0u;
    const bool m = valid && ((key >> 21) == top_bin);
    warp_hist_add((key >> 10) & 2047u, m);
  }
  __syncthreads();
  unsigned mid_bin = 0u, mid_skip = 0u, mid_cnt = 0u;
  find_bin(2048, need_after_top, mid_bin, mid_skip, mid_cnt);
  const unsigned top_mid = (top_bin << 11) | mid_bin;
  const unsigned need_after_mid = need_after_top - mid_skip;

#pragma unroll
  for (int k = 0; k < 4; ++k) hist[tid + k * 256] = 0u;
  __syncthreads();
  for (int cb = 0; cb < len; cb += 256) {
    const int i = cb + tid;
    const bool valid = (i < len);
    const unsigned key = valid ? order_key(select_ld_cs_f32(score_row + i)) : 0u;
    const bool m = valid && ((key >> 10) == top_mid);
    warp_hist_add(key & 1023u, m);
  }
  __syncthreads();
  unsigned lo_bin = 0u, lo_skip = 0u, lo_cnt = 0u;
  find_bin(1024, need_after_mid, lo_bin, lo_skip, lo_cnt);
  const unsigned final_prefix = (top_mid << 10) | lo_bin;
  const unsigned final_need = need_after_mid - lo_skip;

  if (tid == 0) { s_written = 0u; s_eq_before = 0u; }
  __syncthreads();
  for (int cb = 0; cb < len; cb += 256) {
    const int i = cb + tid;
    const bool valid = (i < len);
    const unsigned key = valid ? order_key(select_ld_cs_f32(score_row + i)) : 0u;
    const bool greater = valid && (key > final_prefix);
    const bool equal = valid && (key == final_prefix);
    const unsigned eb = __ballot_sync(0xffffffffu, equal);
    if (lane == 0) s_eq_cnt[warp] = __popc(eb);
    __syncthreads();
    if (tid == 0) {
      unsigned ep = 0u;
#pragma unroll
      for (int w = 0; w < 8; ++w) { s_eq_pref[w] = ep; ep += s_eq_cnt[w]; }
      s_eq_total = ep;
    }
    __syncthreads();
    const unsigned eq_rank = s_eq_before + s_eq_pref[warp] + __popc(eb & ((1u << lane) - 1u));
    const bool take = greater || (equal && eq_rank < final_need);
    const unsigned tb = __ballot_sync(0xffffffffu, take);
    if (lane == 0) s_tk_cnt[warp] = __popc(tb);
    __syncthreads();
    if (tid == 0) {
      unsigned tp = 0u;
      s_chunk_base = s_written;
#pragma unroll
      for (int w = 0; w < 8; ++w) { s_tk_pref[w] = tp; tp += s_tk_cnt[w]; }
      s_written += tp;
      s_eq_before += s_eq_total;
    }
    __syncthreads();
    if (take) {
      const unsigned out = s_chunk_base + s_tk_pref[warp] + __popc(tb & ((1u << lane) - 1u));
      id_row[out] = i;
    }
  }
}


// Software 4-word or.b32 zero-test + 16-head per-key nonzero mask over a 16-key tile (NEVER hardware LDS.U.128.ZD).
__device__ __forceinline__ uint32_t pv_tile16_mask(const __half* __restrict__ probs_row, int j0, int lane,
                                                   __half* __restrict__ ptile_out) {
  const int ph = lane >> 1, phi = lane & 1;
  const uint4 pv = *reinterpret_cast<const uint4*>(probs_row + (size_t)ph * TOPK + j0 + phi * 8);
  uint32_t zo;
  asm("or.b32 %0, %1, %2; or.b32 %0, %0, %3; or.b32 %0, %0, %4;"
      : "=r"(zo) : "r"(pv.x), "r"(pv.y), "r"(pv.z), "r"(pv.w));
  if (!__any_sync(0xffffffffu, zo != 0u)) return 0u;
  if (ptile_out) *reinterpret_cast<uint4*>(ptile_out + ph * 16 + phi * 8) = pv;
  uint32_t m0 = pv.x, m1 = pv.y, m2 = pv.z, m3 = pv.w;
#pragma unroll
  for (int off = 2; off < 32; off <<= 1) {
    m0 |= __shfl_xor_sync(0xffffffffu, m0, off);
    m1 |= __shfl_xor_sync(0xffffffffu, m1, off);
    m2 |= __shfl_xor_sync(0xffffffffu, m2, off);
    m3 |= __shfl_xor_sync(0xffffffffu, m3, off);
  }
  uint32_t km8 = 0u;
  if (lane < 2) {
    if (m0 & 0xffffu) km8 |= 1u << 0;
    if (m0 >> 16)     km8 |= 1u << 1;
    if (m1 & 0xffffu) km8 |= 1u << 2;
    if (m1 >> 16)     km8 |= 1u << 3;
    if (m2 & 0xffffu) km8 |= 1u << 4;
    if (m2 >> 16)     km8 |= 1u << 5;
    if (m3 & 0xffffu) km8 |= 1u << 6;
    if (m3 >> 16)     km8 |= 1u << 7;
  }
  const uint32_t km_lo = __shfl_sync(0xffffffffu, km8, 0);
  const uint32_t km_hi = __shfl_sync(0xffffffffu, km8, 1);
  return km_lo | (km_hi << 8);
}

// 4-warp double-buffered prefill P*V with software 4-word or.b32 zero-skip + smem ptile + per-key V skip.
// 100% bit-identical to attn_pv_hmma_kernel (0 mismatches across all sparsities).
__global__ void __launch_bounds__(128)
attn_pv_hmma_fast_kernel(const __half* __restrict__ probs,
                         const uint8_t* __restrict__ v_bytes,
                         const float* __restrict__ v_scales,
                         const int* __restrict__ ids,
                         float* __restrict__ out, int T, int n, int start,
                         const int* __restrict__ counts,
                         uint8_t* const* __restrict__ v_ptrs,
                         float* const* __restrict__ v_scale_ptrs) {
  constexpr int DG = 64, N = 32, GROUPS = AD / DG;
  static_assert(AD == 256 && AH == 16 && TOPK == 2048);
  __shared__ __align__(16) __half vtile[2][N * DG];     // 8 KB double-buffered
  __shared__ __align__(16) __half ptile[2][2][16 * 16]; // 2 KB double-buffered
  __shared__ uint16_t s_all_km[128];
  __shared__ uint8_t  s_act_list[128];
  __shared__ int      s_n_act;
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int b = blockIdx.y, t = blockIdx.x / GROUPS;
  const int row = b * T + t;
  const int n_b = counts ? counts[b] : n;
  const int group = blockIdx.x % GROUPS;
  const int d0 = group * DG;
  const int sidx = d0 >> 7;
  const int* ids_row = ids + (size_t)row * TOPK;
  const __half* probs_row = probs + (size_t)row * AH * TOPK;
  const uint8_t* v_bytes_b = v_ptrs ? v_ptrs[b] : v_bytes + (size_t)b * n * AD;
  const float* v_scales_b = v_scale_ptrs ? v_scale_ptrs[b] : v_scales + (size_t)b * n * 2;
  float* out_row = out + (size_t)row * AH * AD;
  (void)start;

  const int k_loc = tid >> 2;
  const int g_loc = tid & 3;
  const int d_off = d0 + g_loc * 16;

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
  wmma::fill_fragment(acc, 0.0f);

#pragma unroll 4
  for (int tbase = 0; tbase < 128; tbase += 4) {
    const int t_idx = tbase + wid;
    const uint32_t km = pv_tile16_mask(probs_row, t_idx * 16, lane, nullptr);
    if (lane == 0) s_all_km[t_idx] = (uint16_t)km;
  }
  __syncthreads();
  if (tid == 0) {
    int na = 0;
    for (int ti = 0; ti < 128; ++ti)
      if (s_all_km[ti]) s_act_list[na++] = (uint8_t)ti;
    s_n_act = na;
  }
  __syncthreads();

  const int n_act = s_n_act;
  if (n_act == 0) {
    wmma::store_matrix_sync(out_row + d0 + wid * 16, acc, AD, wmma::mem_row_major);
    return;
  }

  const int n_pairs = (n_act + 1) >> 1;
  auto load_pair_raw = [&](int pi, uint4& kb, float& sc, bool& ok) {
    const int half_idx = k_loc >> 4;
    const int sub_k = k_loc & 15;
    const int ai = pi * 2 + half_idx;
    ok = false;
    if (ai < n_act) {
      const int tile = (int)s_act_list[ai];
      const uint32_t km = (uint32_t)s_all_km[tile];
      if ((km >> sub_k) & 1u) {
        const int id = ids_row[tile * 16 + sub_k];
        ok = (id >= 0 && id < n_b);
        if (ok) {
          kb = *reinterpret_cast<const uint4*>(v_bytes_b + (size_t)id * AD + d_off);
          sc = v_scales_b[(size_t)id * 2 + sidx];
        }
      }
    }
  };
  auto store_pair = [&](int buf, int pi, uint4 kb, float sc, bool ok) {
    uint4 o0 = make_uint4(0, 0, 0, 0), o1 = make_uint4(0, 0, 0, 0);
    if (ok) attn_decode16_to_h2(kb, sc, o0, o1);
    uint4* dst = reinterpret_cast<uint4*>(&vtile[buf][k_loc * DG + g_loc * 16]);
    dst[0] = o0; dst[1] = o1;
    if (wid < 2) {
      const int ai = pi * 2 + wid;
      if (ai < n_act) {
        const int tile = (int)s_act_list[ai];
        const int ph = lane >> 1, phi = lane & 1;
        *reinterpret_cast<uint4*>(&ptile[buf][wid][ph * 16 + phi * 8]) =
            *reinterpret_cast<const uint4*>(probs_row + (size_t)ph * TOPK + tile * 16 + phi * 8);
      }
    }
  };

  uint4 kb; float sc = 0.0f; bool ok = false;
  load_pair_raw(0, kb, sc, ok);
  store_pair(0, 0, kb, sc, ok);
  __syncthreads();

#pragma unroll 1
  for (int pi = 0; pi < n_pairs; ++pi) {
    const int buf = pi & 1;
    const bool has_next = (pi + 1 < n_pairs);
    if (has_next) load_pair_raw(pi + 1, kb, sc, ok);
    {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> vb;
      wmma::load_matrix_sync(a, &ptile[buf][0][0], 16);
      wmma::load_matrix_sync(vb, &vtile[buf][0 * DG + wid * 16], DG);
      wmma::mma_sync(acc, a, vb, acc);
    }
    if (pi * 2 + 1 < n_act) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> vb;
      wmma::load_matrix_sync(a, &ptile[buf][1][0], 16);
      wmma::load_matrix_sync(vb, &vtile[buf][16 * DG + wid * 16], DG);
      wmma::mma_sync(acc, a, vb, acc);
    }
    if (has_next) {
      store_pair(buf ^ 1, pi + 1, kb, sc, ok);
      __syncthreads();
    }
  }
#pragma unroll
  for (int e = 0; e < 8; ++e) acc.x[e] = __fmul_rn(acc.x[e], 0.0009765625f);
  wmma::store_matrix_sync(out_row + d0 + wid * 16, acc, AD, wmma::mem_row_major);
}

// Parameterized op for the two-model engine.  Mistral shapes are supplied by
// the caller as template arguments; the kernel contains no model dimensions.
// Key decoding is a functor, so another weight format can be plugged in without
// changing the HMMA multiply.
struct IdentityQueryDecode {
  __device__ __forceinline__ float operator()(float x) const { return x; }
};
struct FP8KeyDecode {
  static constexpr int LUT_SIZE = 256;
  __device__ __forceinline__ void init_lut(int i, float* lut) const { lut[i] = fp8_value(i); }
  __device__ __forceinline__ float operator()(uint8_t code, float scale, const float* lut) const {
    return lut[code] * scale;
  }
};
struct IdentityWeightDecode {
  __device__ __forceinline__ float operator()(float x) const { return x; }
};
struct MistralFP8Format {
  using QueryStorage = float;
  using KeyStorage = uint8_t;
  using ScaleStorage = float;
  using WeightStorage = float;
  using QueryDecode = IdentityQueryDecode;
  using KeyDecode = FP8KeyDecode;
  using WeightDecode = IdentityWeightDecode;
};

template<int Q, int N, int IH, int ID, class Format, int SPLITS = 4>
__global__ void score_hmma_param_kernel(
    const typename Format::QueryStorage* __restrict__ q,
    const typename Format::KeyStorage* __restrict__ key_bytes,
    const typename Format::ScaleStorage* __restrict__ key_scales,
    const typename Format::WeightStorage* __restrict__ weights,
    float* __restrict__ scores,
    typename Format::QueryDecode query_decode,
    typename Format::KeyDecode key_decode,
    typename Format::WeightDecode weight_decode,
    float index_scale, int T, int n) {
  static_assert(Q % 16 == 0 && N == 16 && ID % 16 == 0 &&
                (ID / 16) % SPLITS == 0,
                "WMMA tiles require 16-row queries, 16 columns, and divisible K steps");
  extern __shared__ unsigned char raw_shared[];
  __half* qtile = reinterpret_cast<__half*>(raw_shared);
  __half* keys = qtile + Q * ID;
  float* dot = reinterpret_cast<float*>(keys + N * ID);
  float* accum = dot + SPLITS * Q * N;
  float* lut = accum + Q * N;
  const int tid = threadIdx.x;
  const int q0 = blockIdx.y * Q;
  const int k0 = blockIdx.x * N;
  const int batch_index = blockIdx.z;
  const auto* q_b = q + (size_t)batch_index * T * IH * ID;
  const auto* key_bytes_b = key_bytes + (size_t)batch_index * n * ID;
  const auto* key_scales_b = key_scales + (size_t)batch_index * n;
  const auto* weights_b = weights + (size_t)batch_index * T * IH;
  float* scores_b = scores + (size_t)batch_index * T * n;
  for (int i = tid; i < Format::KeyDecode::LUT_SIZE; i += blockDim.x) key_decode.init_lut(i, lut);
  __syncthreads();
  for (int i = tid; i < N * ID; i += blockDim.x) {
    const int k = i / ID, d = i % ID, key = k0 + k;
    const float x = key < n ? key_decode(key_bytes_b[(size_t)key * ID + d], key_scales_b[key], lut) : 0.0f;
    keys[i] = __float2half_rn(x);
  }
  for (int i = tid; i < Q * N; i += blockDim.x) accum[i] = 0.0f;
  __syncthreads();
  const int warp = tid >> 5;
  const int query_warp = warp / SPLITS;
  const int split = warp % SPLITS;
  for (int h = 0; h < IH; ++h) {
    for (int i = tid; i < Q * ID; i += blockDim.x) {
      const int row = i / ID, d = i % ID, query = q0 + row;
      const float x = query < T ? query_decode(q_b[((size_t)query * IH + h) * ID + d]) : 0.0f;
      qtile[i] = __float2half_rn(x);
    }
    __syncthreads();
    if (query_warp < Q / 16) {
      wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
      wmma::fill_fragment(acc, 0.0f);
      constexpr int K_STEPS = ID / 16;
      constexpr int PER_SPLIT = K_STEPS / SPLITS;
      #pragma unroll
      for (int kk = 0; kk < PER_SPLIT; ++kk) {
        const int k = split * PER_SPLIT + kk;
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b;
        wmma::load_matrix_sync(a, qtile + query_warp * 16 * ID + k * 16, ID);
        wmma::load_matrix_sync(b, keys + k * 16, ID);
        wmma::mma_sync(acc, a, b, acc);
      }
      wmma::store_matrix_sync(dot + (split * Q + query_warp * 16) * N,
                              acc, N, wmma::mem_row_major);
    }
    __syncthreads();
    for (int i = tid; i < Q * N; i += blockDim.x) {
      const int row = i / N, query = q0 + row;
      float d = 0.0f;
      #pragma unroll
      for (int s = 0; s < SPLITS; ++s) d = __fadd_rn(d, dot[s * Q * N + i]);
      const float w = query < T ? weight_decode(weights_b[(size_t)query * IH + h]) * index_scale : 0.0f;
      accum[i] = __fadd_rn(accum[i], __fmul_rn(fmaxf(d, 0.0f), w));
    }
    __syncthreads();
  }
  for (int i = tid; i < Q * N; i += blockDim.x) {
    const int row = i / N, col = i % N;
    const int query = q0 + row, key = k0 + col;
    if (query < T && key < n) scores_b[(size_t)query * n + key] = accum[i];
  }
}

template<int Q, int N, int IH, int ID, class Format, int SPLITS = 4>
void launch_score_hmma_param(const DeviceWorkspace& d, float index_scale,
                             cudaStream_t stream = 0, int batch = 1) {
  constexpr int threads = (Q / 16) * 32 * SPLITS;
  constexpr int LUT_SIZE = Format::KeyDecode::LUT_SIZE;
  constexpr size_t shared_bytes = (size_t)(Q * ID + N * ID) * sizeof(__half) +
                                  (size_t)((SPLITS + 1) * Q * N + LUT_SIZE) * sizeof(float);
  auto kernel = score_hmma_param_kernel<Q, N, IH, ID, Format, SPLITS>;
  static bool done[16] = {};
  int device = 0;
  CK(cudaGetDevice(&device));
  if (!done[device]) {
    CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes));
    done[device] = true;
  }
  dim3 grid((d.n + N - 1) / N, (d.T + Q - 1) / Q, batch);
  kernel<<<grid, threads, shared_bytes, stream>>>(
      d.iq, d.ik, d.is, d.weights, d.scores,
      typename Format::QueryDecode{}, typename Format::KeyDecode{},
      typename Format::WeightDecode{}, index_scale, d.T, d.n);
}

struct OptWorkspace {
  DeviceWorkspace base;
  float* logits = nullptr;
  __half* probs = nullptr;
  __half* q_half = nullptr;
  size_t q_half_count = 0;
  float* gaps = nullptr;
  int* corrected = nullptr;
  float* seed_thresholds = nullptr;
  float* candidate_scores = nullptr;
  int* candidate_map = nullptr;
  int* candidate_count = nullptr;
  int* overflow = nullptr;
  int* fallback = nullptr;
  int candidate_capacity = 0;
  void alloc_upload(const Inputs& in) {
    base.alloc_upload(in);
    CK(cudaMalloc(&logits, (size_t)base.T * base.batch * AH * TOPK * sizeof(float)));
    CK(cudaMalloc(&probs, (size_t)base.T * base.batch * AH * TOPK * sizeof(__half)));
  }
  void release() {
    cudaFree(logits); cudaFree(probs); cudaFree(q_half); cudaFree(gaps); cudaFree(corrected);
    cudaFree(seed_thresholds); cudaFree(candidate_scores); cudaFree(candidate_map);
    cudaFree(candidate_count); cudaFree(overflow); cudaFree(fallback);
    base.release();
  }
};

void launch_score_hmma(const DeviceWorkspace& d, cudaStream_t stream = 0) {
  dim3 grid((d.n + 15) / 16, (d.T + 63) / 64);
  score_hmma_kernel<<<grid, 128, 0, stream>>>(
      d.iq, d.ik, d.is, d.weights, d.scores, d.T, d.n);
}
void launch_select_parallel(const DeviceWorkspace& d, cudaStream_t stream = 0,
                            const int* skip_rows = nullptr, const int* previous_ids = nullptr,
                            int* fallback_out = nullptr, int* survivor_counts = nullptr,
                            int* selected_map = nullptr, const int* counts = nullptr) {
  dim3 grid(d.T, d.batch);
  if (!previous_ids && !fallback_out && !survivor_counts && !selected_map && TOPK == 2048) {
    select_parallel_fast_kernel<<<grid, 256, 0, stream>>>(
        d.scores, d.n, d.T, d.start, d.ids, d.starts, skip_rows, counts);
    return;
  }
  select_parallel_kernel<<<grid, 256, 0, stream>>>(
      d.scores, d.n, d.T, d.start, d.ids, d.starts, skip_rows,
      previous_ids, fallback_out, survivor_counts, selected_map, counts);
}
// fine: p*v in 16 blocks a row, same bits, faster for few rows. Needs counts, vb_ptrs and vs_ptrs.
void launch_attention_hmma(OptWorkspace& d, cudaStream_t stream = 0, bool fine = false) {
  if (TOPK % 64 == 0 && AD == 256 && AH == 16) {
    dim3 qk_grid(TOPK / 64, d.base.T, d.base.batch);
    attn_qk_hmma_fast_kernel<<<qk_grid, 128, 0, stream>>>(
        d.base.aq, d.base.kb, d.base.ks, d.base.ids, d.logits,
        d.base.T, d.base.n, d.base.start, d.base.starts,
        d.base.counts, d.base.kb_ptrs, d.base.ks_ptrs);
  } else {
    dim3 qk_grid(TOPK / 16, d.base.T, d.base.batch);
    attn_qk_hmma_kernel<<<qk_grid, 256, 0, stream>>>(
        d.base.aq, d.base.kb, d.base.ks, d.base.ids, d.logits,
        d.base.T, d.base.n, d.base.start, d.base.starts,
        d.base.counts, d.base.kb_ptrs, d.base.ks_ptrs);
  }
  dim3 softmax_grid(d.base.T * AH, d.base.batch);
  if (TOPK == 2048)
    attn_softmax_fast_kernel<<<softmax_grid, 256, 0, stream>>>(d.logits, d.probs, d.base.T);
  else
    attn_softmax_kernel<<<softmax_grid, 256, 0, stream>>>(d.logits, d.probs, d.base.T);
  if (fine) {
    attn_pv_fine_fast_kernel<<<dim3(d.base.T * (AD / 16), d.base.batch), 64, 0, stream>>>(
        d.probs, d.base.ids, d.base.out, d.base.T, d.base.counts, d.base.vb_ptrs, d.base.vs_ptrs);
    return;
  }
  dim3 pv_grid(d.base.T * 4, d.base.batch);
  if (AD == 256 && AH == 16 && TOPK % 32 == 0) {
    attn_pv_hmma_fast_kernel<<<pv_grid, 128, 0, stream>>>(
        d.probs, d.base.vb, d.base.vs, d.base.ids, d.base.out,
        d.base.T, d.base.n, d.base.start,
        d.base.counts, d.base.vb_ptrs, d.base.vs_ptrs);
  } else {
    attn_pv_hmma_kernel<<<pv_grid, 256, 0, stream>>>(
        d.probs, d.base.vb, d.base.vs, d.base.ids, d.base.out,
        d.base.T, d.base.n, d.base.start,
        d.base.counts, d.base.vb_ptrs, d.base.vs_ptrs);
  }
}

#include "dsa_seed.cuh"

template<int BM, int BN, int BK, int PBS, int IH, int ID, class Format>
void launch_dense_score(OptWorkspace& d, float index_scale, cudaStream_t stream = 0) {
  const int count = d.base.T * d.base.batch * IH * ID;
  if (d.q_half_count < (size_t)count) {
    cudaFree(d.q_half);
    DSA_DENSE_CHECK(cudaMalloc(&d.q_half, (size_t)count * sizeof(__half)));
    d.q_half_count = count;
  }
  dsa_dense::launch_query_to_half<Format>(d.base.iq, d.q_half, count, stream);
  dsa_dense::launch_score_dense<BM, BN, BK, PBS, IH, ID, Format>(
      d.q_half, d.base.ik, d.base.is, d.base.weights, d.base.scores,
      d.base.T, d.base.n, index_scale, stream, d.base.batch,
      d.base.counts, d.base.ik_ptrs, d.base.is_ptrs);
}

template<int IH, int ID, class Format>
void launch_dense_select(OptWorkspace& d, int topk, float threshold,
                         float index_scale, cudaStream_t stream = 0) {
  if (!d.gaps) DSA_DENSE_CHECK(cudaMalloc(&d.gaps, (size_t)d.base.T * d.base.batch * sizeof(float)));
  if (!d.corrected) DSA_DENSE_CHECK(cudaMalloc(&d.corrected, (size_t)d.base.T * d.base.batch * sizeof(int)));
  launch_select_parallel(d.base, stream, nullptr, nullptr, nullptr, nullptr, nullptr, d.base.counts);
  dsa_dense::launch_cut_gap(d.base.scores, d.base.ids, d.gaps,
                            d.base.T, d.base.n, d.base.start, topk, stream,
                            d.base.batch, d.base.starts, d.base.counts);
  dsa_dense::launch_rescore_small_gap<IH, ID, Format>(
      d.base.iq, d.base.ik, d.base.is, d.base.weights, d.base.scores,
      d.gaps, d.corrected, d.base.T, d.base.n, d.base.start, topk,
      threshold, index_scale, stream, d.base.batch, d.base.starts,
      1024, nullptr, d.base.counts, d.base.ik_ptrs, d.base.is_ptrs);
  launch_select_parallel(d.base, stream, d.corrected, nullptr, nullptr, nullptr, nullptr, d.base.counts);
}

// ---------- Real-size CPU reference ----------
template<class F>
void parallel_for(int count, F&& fn) {
  if (count <= 0) return;
  unsigned hw = std::thread::hardware_concurrency();
  int nt = (int)std::max(1u, std::min(16u, hw ? hw : 4u));
  nt = std::min(nt, count);
  std::vector<std::thread> threads;
  threads.reserve(nt);
  for (int p = 0; p < nt; ++p)
    threads.emplace_back([&, p] { for (int i = p; i < count; i += nt) fn(i); });
  for (auto& thread : threads) thread.join();
}

float cpu_dot_warp_float(const float* a, const float* b) {
  float x[32];
  for (int lane = 0; lane < 32; ++lane) {
    float s = 0.0f;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int d = lane + 32 * r;
      s = std::fmaf(a[d], b[d], s);
    }
    x[lane] = s;
  }
  #pragma unroll
  for (int off = 16; off; off >>= 1) {
    float old[32];
    std::memcpy(old, x, sizeof(old));
    for (int lane = 0; lane < 32; ++lane) x[lane] = old[lane] + old[lane ^ off];
  }
  return x[0];
}

std::vector<float> cpu_scores_real(const Inputs& in, bool hmma, float weight_scale = INDEX_SCALE) {
  std::vector<float> keys;
  dequantize(in.ik, in.is, in.n, ID, keys);
  std::vector<float> scores((size_t)in.T * in.n);
  const int total = in.T * in.n;
  parallel_for(total, [&](int index) {
    const int t = index / in.n, j = index % in.n;
    float acc = 0.0f;
    for (int h = 0; h < IH; ++h) {
      float dot = 0.0f;
      if (hmma) {
        for (int d = 0; d < ID; ++d) {
          const float a = cpu_half_value(cpu_half_bits(
              in.iq[((size_t)t * IH + h) * ID + d]));
          const float b = cpu_half_value(cpu_half_bits(keys[(size_t)j * ID + d]));
          dot = std::fmaf(a, b, dot);
        }
      } else {
        dot = cpu_dot_warp_float(in.iq.data() + ((size_t)t * IH + h) * ID,
                                 keys.data() + (size_t)j * ID);
      }
      const float r = dot > 0.0f ? dot : 0.0f;
      const float w = in.weights[(size_t)t * IH + h] * weight_scale;
      const float product = std::fmaf(r, w, 0.0f);
      acc = acc + product;
    }
    scores[(size_t)t * in.n + j] = acc;
  });
  return scores;
}

std::vector<std::vector<int>> cpu_all_topk_real(const std::vector<float>& scores,
                                                 const Inputs& in) {
  std::vector<std::vector<int>> result(in.T);
  parallel_for(in.T, [&](int t) {
    const int pos = in.start + t;
    if (pos < TOPK) {
      result[t].resize(TOPK);
      std::iota(result[t].begin(), result[t].end(), 0);
      return;
    }
    std::vector<int> order(pos + 1);
    std::iota(order.begin(), order.end(), 0);
    const float* sp = scores.data() + (size_t)t * in.n;
    std::sort(order.begin(), order.end(), [&](int a, int b) {
      if (sp[a] != sp[b]) return sp[a] > sp[b];
      return a < b;
    });
    result[t].assign(order.begin(), order.begin() + TOPK);
  });
  return result;
}

std::vector<float> cpu_attention_real(const Inputs& in, const std::vector<int>& ids,
                                      bool hmma) {
  std::vector<float> out((size_t)in.T * AH * AD);
  parallel_for(in.T, [&](int t) {
    const int pos = in.start + t;
    std::vector<float> ksel((size_t)TOPK * AD), vsel((size_t)TOPK * AD);
    std::vector<float> qpanel((size_t)AH * AD);
    for (int h = 0; h < AH; ++h)
      for (int d = 0; d < AD; ++d) {
        float x = in.aq[((size_t)t * AH + h) * AD + d];
        qpanel[h * AD + d] = hmma ? cpu_half_value(cpu_half_bits(x)) : x;
      }
    for (int j = 0; j < TOPK; ++j) {
      const int id = ids[(size_t)t * TOPK + j];
      for (int d = 0; d < AD; ++d) {
        float k = 0.0f, v = 0.0f;
        if (id >= 0 && id < in.n) {
          k = fp8_value(in.kb[(size_t)id * AD + d]) * in.ks[id * 2 + (d >> 7)];
          v = fp8_value(in.vb[(size_t)id * AD + d]) * in.vs[id * 2 + (d >> 7)];
          if (hmma) {
            k = cpu_half_value(cpu_half_bits(k));
            v = cpu_half_value(cpu_half_bits(v));
          }
        }
        ksel[(size_t)j * AD + d] = k;
        vsel[(size_t)j * AD + d] = v;
      }
    }
    std::vector<float> logits(TOPK), probs(TOPK);
    for (int h = 0; h < AH; ++h) {
      float peak = -std::numeric_limits<float>::infinity();
      for (int j = 0; j < TOPK; ++j) {
        const int id = ids[(size_t)t * TOPK + j];
        if (id >= 0 && id <= pos && id < in.n) {
          float dot = 0.0f;
          for (int d = 0; d < AD; ++d)
            dot = std::fmaf(qpanel[h * AD + d], ksel[(size_t)j * AD + d], dot);
          logits[j] = dot * ATTN_SCALE;
          peak = std::fmax(peak, logits[j]);
        } else logits[j] = -std::numeric_limits<float>::infinity();
      }
      float total = 0.0f;
      for (int j = 0; j < TOPK; ++j) {
        probs[j] = std::exp(logits[j] - peak);
        total += probs[j];
      }
      for (int j = 0; j < TOPK; ++j) {
        probs[j] /= total;
        if (hmma) probs[j] = cpu_half_value(cpu_half_bits(probs[j] * 1024.0f));
      }
      for (int d = 0; d < AD; ++d) {
        float acc = 0.0f;
        for (int j = 0; j < TOPK; ++j) {
          const int id = ids[(size_t)t * TOPK + j];
          if (id >= 0 && id <= pos && id < in.n)
            acc = std::fmaf(probs[j], vsel[(size_t)j * AD + d], acc);
        }
        out[((size_t)t * AH + h) * AD + d] = hmma ? acc * 0.0009765625f : acc;
      }
    }
  });
  return out;
}

Inputs make_skew_inputs(int T, int n, int start, uint32_t seed) {
  Inputs in = make_inputs(T, n, start, seed);
  std::mt19937 rng(seed ^ 0xa53cu);
  auto skew = [&](std::vector<uint8_t>& bytes, int width) {
    const int dims = width == ID ? 4 : 8;
    for (int row = 0; row < n; ++row) {
      std::fill(bytes.begin() + (size_t)row * width,
                bytes.begin() + (size_t)(row + 1) * width, 0);
      for (int j = 0; j < dims; ++j) {
        const int d = width == ID ? j : (j < 4 ? j : 128 + j - 4);
        unsigned code = rng() & 255u;
        if ((code & 0x7fu) == 0x7fu) code = 0;
        bytes[(size_t)row * width + d] = (uint8_t)code;
      }
    }
  };
  skew(in.ik, ID);
  skew(in.kb, AD);
  return in;
}

enum class Stage { Baseline, Select, Score, Attend, Full, ScoreParam, FullParam, DenseScore, FullDense, Seeded };
Stage parse_stage(const char* s) {
  const std::string x(s);
  if (x == "baseline") return Stage::Baseline;
  if (x == "select") return Stage::Select;
  if (x == "score") return Stage::Score;
  if (x == "attend") return Stage::Attend;
  if (x == "full") return Stage::Full;
  if (x == "scoreparam") return Stage::ScoreParam;
  if (x == "fullparam") return Stage::FullParam;
  if (x == "densescore") return Stage::DenseScore;
  if (x == "fulldense") return Stage::FullDense;
  if (x == "seeded") return Stage::Seeded;
  std::fprintf(stderr, "unknown stage %s\n", s);
  std::exit(2);
}
const char* stage_name(Stage s) {
  switch (s) {
    case Stage::Baseline: return "baseline";
    case Stage::Select: return "select";
    case Stage::Score: return "score";
    case Stage::Attend: return "attend";
    case Stage::Full: return "full";
    case Stage::ScoreParam: return "scoreparam";
    case Stage::FullParam: return "fullparam";
    case Stage::DenseScore: return "densescore";
    case Stage::FullDense: return "fulldense";
    case Stage::Seeded: return "seeded";
  }
  return "unknown";
}

template<int IH, int ID, class Format>
void launch_decode_score(OptWorkspace& d, int topk, float index_scale,
                         cudaStream_t stream = 0, int key_tile = 1024, int longest = 0) {
  const size_t count = (size_t)d.base.T * d.base.batch;
  if (!d.gaps) {
    DSA_DENSE_CHECK(cudaMalloc(&d.gaps, count * sizeof(float)));
    DSA_DENSE_CHECK(cudaMemsetAsync(d.gaps, 0, count * sizeof(float), stream));
  }
  if (!d.corrected) DSA_DENSE_CHECK(cudaMalloc(&d.corrected, count * sizeof(int)));
  dsa_dense::launch_rescore_small_gap<IH, ID, Format>(
      d.base.iq, d.base.ik, d.base.is, d.base.weights, d.base.scores,
      d.gaps, d.corrected, d.base.T, d.base.n, d.base.start, topk,
      std::numeric_limits<float>::infinity(), index_scale, stream,
      d.base.batch, d.base.starts, key_tile, nullptr, d.base.counts, d.base.ik_ptrs, d.base.is_ptrs, longest);
}

void launch_stage(OptWorkspace& d, Stage stage, cudaStream_t stream = 0) {
  if (!d.base.decode && (d.base.start < 0 || d.base.T < 0 || d.base.start + d.base.T > d.base.n)) {
    std::fprintf(stderr, "invalid DSA geometry: start=%d T=%d n=%d\n", d.base.start, d.base.T, d.base.n);
    std::exit(2);
  }
  const bool param_score = stage == Stage::ScoreParam || stage == Stage::FullParam;
  const bool dense_score = stage == Stage::DenseScore || stage == Stage::FullDense;
  const bool hmma_score = stage == Stage::Score || stage == Stage::Full || param_score || dense_score;
  const bool parallel_select = stage != Stage::Baseline || d.base.batch > 1;
  const bool hmma_attn = stage == Stage::Attend || stage == Stage::Full ||
                         stage == Stage::FullParam || stage == Stage::FullDense;
  if (d.base.seeded) {
    const size_t rows = (size_t)d.base.T * d.base.batch;
    if (!d.fallback) DSA_DENSE_CHECK(cudaMalloc(&d.fallback, rows * sizeof(int)));
    if (!d.candidate_count) DSA_DENSE_CHECK(cudaMalloc(&d.candidate_count, rows * sizeof(int)));
    if (!d.candidate_map) DSA_DENSE_CHECK(cudaMalloc(&d.candidate_map, rows * d.base.n * sizeof(int)));
    launch_decode_score<4, 128, MistralFP8Format>(d, TOPK, INDEX_SCALE, stream);
    launch_select_parallel(d.base, stream, nullptr, d.base.ids, d.fallback, d.candidate_count, d.candidate_map, d.base.counts);
    if (hmma_attn) launch_attention_hmma(d, stream);
    else launch_attention(d.base, stream);
    return;
  }
  if (d.base.decode) {
    launch_decode_score<4, 128, MistralFP8Format>(d, TOPK, INDEX_SCALE, stream);
    launch_select_parallel(d.base, stream);
    if (hmma_attn) launch_attention_hmma(d, stream);
    else launch_attention(d.base, stream);
    return;
  }
  if (dense_score) {
    launch_dense_score<64, 64, 32, 48, 4, 128, MistralFP8Format>(d, INDEX_SCALE, stream);
    launch_dense_select<4, 128, MistralFP8Format>(d, TOPK, 1.0e-4f, INDEX_SCALE, stream);
  } else {
    if (param_score)
      launch_score_hmma_param<64, 16, 4, 128, MistralFP8Format>(
          d.base, INDEX_SCALE, stream, d.base.batch);
    else if (hmma_score) {
      if (d.base.batch > 1) launch_dense_score<64, 64, 32, 48, 4, 128, MistralFP8Format>(d, INDEX_SCALE, stream);
      else launch_score_hmma(d.base, stream);
    } else {
      if (d.base.batch > 1) launch_dense_score<64, 64, 32, 48, 4, 128, MistralFP8Format>(d, INDEX_SCALE, stream);
      else launch_score<false>(d.base, stream);
    }
    if (parallel_select) launch_select_parallel(d.base, stream);
    else launch_select(d.base, stream);
  }
  if (hmma_attn) launch_attention_hmma(d, stream);
  else launch_attention(d.base, stream);
}

constexpr double DSA_ATTENTION_MAX_ABS = 0.01;
constexpr double DSA_ATTENTION_MAX_REL_RMS = 5.0e-4;

struct ErrorStats {
  double max_abs = 0.0, rel_rms = 0.0;
};

ErrorStats error_stats(const std::vector<float>& got, const std::vector<float>& ref) {
  ErrorStats e;
  double error2 = 0.0, ref2 = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    const double d = (double)got[i] - (double)ref[i];
    e.max_abs = std::max(e.max_abs, std::fabs(d));
    error2 += d * d;
    ref2 += (double)ref[i] * (double)ref[i];
  }
  e.rel_rms = ref2 > 0 ? std::sqrt(error2 / ref2) : std::sqrt(error2 / ref.size());
  return e;
}

bool run_real(int n, bool skew, Stage stage) {
  constexpr int T = 256;
  const int start = n - T;
  if (start < 0 || start + T > n) {
    std::printf("REAL_FAIL invalid geometry start=%d T=%d n=%d\n", start, T, n);
    return false;
  }
  Inputs in = skew ? make_skew_inputs(T, n, start, 0x7731u + (uint32_t)n)
                   : make_inputs(T, n, start, 0x7731u + (uint32_t)n);
  const bool hmma_score = stage == Stage::Score || stage == Stage::Full || stage == Stage::ScoreParam || stage == Stage::FullParam;
  std::printf("REAL_START stage=%s n=%d T=%d skew=%d\n", stage_name(stage), n, T, (int)skew);
  const std::vector<float> ref_scores = cpu_scores_real(in, hmma_score);
  const auto ref_ids = cpu_all_topk_real(ref_scores, in);
  OptWorkspace d;
  d.alloc_upload(in);
  d.base.seeded = stage == Stage::Seeded;
  launch_stage(d, stage);
  CK(cudaGetLastError());
  CK(cudaDeviceSynchronize());
  std::vector<int> got_ids((size_t)T * TOPK);
  std::vector<float> got_scores((size_t)T * n), got_out((size_t)T * AH * AD);
  CK(cudaMemcpy(got_ids.data(), d.base.ids, got_ids.size() * sizeof(int), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(got_scores.data(), d.base.scores, got_scores.size() * sizeof(float), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(got_out.data(), d.base.out, got_out.size() * sizeof(float), cudaMemcpyDeviceToHost));
  std::vector<std::vector<int>> got_rows(T), ref_rows(T);
  for (int t = 0; t < T; ++t) {
    got_rows[t] = gpu_ids_host(got_ids, t);
    ref_rows[t] = ref_ids[t];
  }
  const int changed = compare_id_sets(got_rows, ref_rows);
  std::printf("REAL_IDS stage=%s n=%d skew=%d mismatched_queries=%d\n",
              stage_name(stage), n, (int)skew, changed);
  float_error("real_index_score", got_scores, ref_scores, T, n);
  // The pass/fail reference is always FP32 and does not copy the kernel's
  // FP16/HMMA rounding or probability lift.
  const std::vector<float> ref_out = cpu_attention_real(in, got_ids, false);
  float_error("real_attention_fp32_reference", got_out, ref_out, T, AH * AD);
  const ErrorStats attention_error = error_stats(got_out, ref_out);
  const bool attention_ok = attention_error.max_abs <= DSA_ATTENTION_MAX_ABS &&
                            attention_error.rel_rms <= DSA_ATTENTION_MAX_REL_RMS;
  std::printf("REAL_ATTENTION_LIMIT max_abs_limit=%.9g rel_rms_limit=%.9g max_abs=%.9g rel_rms=%.9g pass=%d\n",
              DSA_ATTENTION_MAX_ABS, DSA_ATTENTION_MAX_REL_RMS, attention_error.max_abs,
              attention_error.rel_rms, (int)attention_ok);
  std::printf("REAL_ATTENTION_SHAPE stage=%s n=%d logical=[%d,16,256] flat=[%d,4096]\n",
              stage_name(stage), n, T, T);
  d.release();
  const bool pass = changed == 0 && attention_ok;
  std::printf("REAL_%s stage=%s n=%d skew=%d\n", pass ? "PASS" : "FAIL",
              stage_name(stage), n, (int)skew);
  return pass;
}

float median2(std::vector<float> x) {
  std::sort(x.begin(), x.end());
  return x[x.size() / 2];
}

bool run_bench2(int n, int T, Stage stage) {
  const int start = n - T;
  if (start < 0 || start + T > n) {
    std::fprintf(stderr, "invalid benchmark geometry start=%d T=%d n=%d\n", start, T, n);
    return false;
  }
  Inputs in = make_inputs(T, n, start, 0x991cu + (uint32_t)n + (uint32_t)T);
  OptWorkspace d;
  d.alloc_upload(in);
  d.base.seeded = stage == Stage::Seeded;
  launch_stage(d, stage);
  CK(cudaGetLastError());
  CK(cudaDeviceSynchronize());
  cudaEvent_t sb, se, xb, xe, ab, ae;
  CK(cudaEventCreate(&sb)); CK(cudaEventCreate(&se));
  CK(cudaEventCreate(&xb)); CK(cudaEventCreate(&xe));
  CK(cudaEventCreate(&ab)); CK(cudaEventCreate(&ae));
  std::vector<float> sr, xr, ar;
  constexpr int repeats = 5;
  for (int r = 0; r < repeats; ++r) {
    CK(cudaEventRecord(sb));
    const bool hmma_score = stage == Stage::Score || stage == Stage::Full || stage == Stage::ScoreParam || stage == Stage::FullParam;
    const bool param_score = stage == Stage::ScoreParam || stage == Stage::FullParam;
    const bool dense_score = stage == Stage::DenseScore || stage == Stage::FullDense;
    if (stage == Stage::Seeded) {
      launch_decode_score<4, 128, MistralFP8Format>(d, TOPK, INDEX_SCALE);
    } else {
      if (dense_score)
        launch_dense_score<64, 64, 32, 48, 4, 128, MistralFP8Format>(d, INDEX_SCALE);
      else if (param_score)
        launch_score_hmma_param<64, 16, 4, 128, MistralFP8Format>(d.base, INDEX_SCALE, 0, d.base.batch);
      else if (hmma_score) {
        if (d.base.batch > 1) launch_dense_score<64, 64, 32, 48, 4, 128, MistralFP8Format>(d, INDEX_SCALE);
        else launch_score_hmma(d.base);
      } else {
        if (d.base.batch > 1) launch_dense_score<64, 64, 32, 48, 4, 128, MistralFP8Format>(d, INDEX_SCALE);
        else launch_score<false>(d.base);
      }
    }
    CK(cudaEventRecord(se));
    CK(cudaEventRecord(xb));
    if (stage == Stage::Seeded) {
      const size_t rows = (size_t)d.base.T * d.base.batch;
      if (!d.fallback) DSA_DENSE_CHECK(cudaMalloc(&d.fallback, rows * sizeof(int)));
      if (!d.candidate_count) DSA_DENSE_CHECK(cudaMalloc(&d.candidate_count, rows * sizeof(int)));
      if (!d.candidate_map) DSA_DENSE_CHECK(cudaMalloc(&d.candidate_map, rows * d.base.n * sizeof(int)));
      launch_select_parallel(d.base, 0, nullptr, d.base.ids, d.fallback, d.candidate_count, d.candidate_map, d.base.counts);
    } else if (dense_score)
      launch_dense_select<4, 128, MistralFP8Format>(d, TOPK, 1.0e-4f, INDEX_SCALE);
    else if (stage != Stage::Baseline || d.base.batch > 1) launch_select_parallel(d.base);
    else launch_select(d.base);
    CK(cudaEventRecord(xe));
    CK(cudaEventRecord(ab));
    const bool hmma_attn = stage == Stage::Attend || stage == Stage::Full || stage == Stage::FullParam || stage == Stage::FullDense;
    if (hmma_attn) launch_attention_hmma(d); else launch_attention(d.base);
    CK(cudaEventRecord(ae));
    CK(cudaEventSynchronize(ae));
    float a = 0, b = 0, c = 0;
    CK(cudaEventElapsedTime(&a, sb, se));
    CK(cudaEventElapsedTime(&b, xb, xe));
    CK(cudaEventElapsedTime(&c, ab, ae));
    sr.push_back(a); xr.push_back(b); ar.push_back(c);
  }
  const float sm = median2(sr), xm = median2(xr), am = median2(ar);
  std::printf("BENCH2 binary=dsa2 stage=%s mode=staged shape=[1,%d,%d] topk=%d repeats=%d warmup=1\n",
              stage_name(stage), T, n, TOPK, repeats);
  std::printf("n=%d T=%d score_ms_median=%.6f select_ms_median=%.6f gather_attend_ms_median=%.6f sum_of_medians_ms=%.6f\n",
              n, T, sm, xm, am, sm + xm + am);
  std::printf("score_runs_ms="); for (float x : sr) std::printf("%.6f,", x);
  std::printf("\nselect_runs_ms="); for (float x : xr) std::printf("%.6f,", x);
  std::printf("\nattend_runs_ms="); for (float x : ar) std::printf("%.6f,", x);
  std::printf("\n");
  CK(cudaEventDestroy(sb)); CK(cudaEventDestroy(se));
  CK(cudaEventDestroy(xb)); CK(cudaEventDestroy(xe));
  CK(cudaEventDestroy(ab)); CK(cudaEventDestroy(ae));
  d.release();
  return true;
}
} // namespace

#ifndef DSA2_NO_MAIN
int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  init_fp8_table();
  if (argc >= 5 && std::string(argv[1]) == "real") {
    const int n = std::atoi(argv[2]);
    const bool skew = std::string(argv[3]) == "skew";
    return run_real(n, skew, parse_stage(argv[4])) ? 0 : 1;
  }
  if (argc >= 5 && std::string(argv[1]) == "bench2") {
    const int n = std::atoi(argv[2]);
    const int T = std::atoi(argv[3]);
    return run_bench2(n, T, parse_stage(argv[4])) ? 0 : 1;
  }
  std::fprintf(stderr, "usage: %s real N random|skew baseline|select|score|attend|full | bench2 N T STAGE\n", argv[0]);
  return 2;
}
#endif
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
