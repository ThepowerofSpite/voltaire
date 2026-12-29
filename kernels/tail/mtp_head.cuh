// MTP draft head, standalone CUDA unit (Mistral 5 Nano rtr2 companion).
// One MTP layer (mtp_linear, DSA with BF16 K/V, ShortcutMoE with 10 rtr2 experts + lm6 shared expert),
// its own per-conversation BF16 K/V/indexer-key store, and the main model output head (lm6) + greedy argmax.
// Interface agreed with m5-expert (2026-12-18):
//   step(first, B, T, W, tokens[B*T], hidden[B*T*D], column[B], count[B], drafts[B*W], st)
//   row t of conversation b = tokens[b*T+t] with the main final normed hidden of the position before it,
//   stored in column[b]+t. Rows t >= count[b] are padding: sanitized to zero and never change a valid row.
//   W==0: prompt fill of the store from T rows (up to 2048); no attention/FFN/head.
//   W>0: the last valid row of each conversation gives draft 1; drafts 2..W are generated serially with
//   the draft layer's own cache. Output drafts are written [B,W] int32 greedy argmax ids.
//   move(from,to,columns,st) copies `columns` store columns from slot from to slot to.
// Reuses accepted kernels: kernels/dense/dense.cuh (lm6 products), kernels/tail/tail.cuh (head/argmax/embedding),
// kernels/common/common.cuh, kernels/expert/{moe,expert,route_small,linear,rotate}.cuh (experts rate 200 = rtr2).
// Only this file (and the test harness) are in kernels/tail.
#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>
#include <thread>
#include <random>
#include <fstream>
#include <sstream>
#include "tail.cuh"
#include "../expert/moe.cuh"
#include "mtp_attn_bf16.h"

namespace mtp {

using vf_tail::VfRot;
using vf_tail::VfEmbedTable;

static constexpr int D = 3072, HEADS = 16, HDIM = 256, IH = 4, ID = 128, TOPK = 2048;
static constexpr int VOCAB = 262144, LAT = 768, HID = 4096, NEXP = 512, ETOPK = 10;
static constexpr int NORM_EPS100 = 100;  // 1e-5 *10000
static constexpr float EPS_NORM = 1e-5f, EPS_INDEX = 1e-6f;
static constexpr float ROUTED_SCALE = 3.16f, CLAMP = 16.0f;
static constexpr float ATTN_SCALE = 0.0625f, INDEX_SCALE = 0.04419417382415922f;
static constexpr int RATE = 200;
using ExpertLayerT = ExpertLayer<RATE, T_PAIR>;
static constexpr size_t EXPERT_REC = Rtr<RATE>::record();
static constexpr int MAX_QUERY_B = 8;

struct __align__(16) DraftKV {
  uint16_t k[HDIM];
  uint16_t v[HDIM];
  uint16_t ik[ID];
};
static_assert(sizeof(DraftKV) == 1280, "DraftKV stride");

struct Mat {
  DenseWeight w{};
  VfRot rot{};
  int rows = 0, cols = 0;
};

inline void ck(cudaError_t e, const char* what) {
  if (e != cudaSuccess) {
    fprintf(stderr, "mtp: %s: %s\n", what, cudaGetErrorString(e));
    exit(2);
  }
}
#define MT_CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "mtp:%d %s: %s\n", __LINE__, #x, cudaGetErrorString(e_)); exit(2); } } while (0)

// ---- small custom kernels -------------------------------------------------
__global__ void mtp_sanitize_kernel(const int* tokens, const uint16_t* hidden,
                                    const int* count, int B, int T, int D_, bool fill_all,
                                    int* tok_san, uint16_t* h_san) {
  const int r = blockIdx.x;
  const int b = r / T, t = r % T;
  const bool valid = fill_all || (t < count[b]);
  if (threadIdx.x == 0) {
    int id = valid ? tokens[r] : 0;
    if (id < 0 || id >= VOCAB) id = 0;
    tok_san[r] = id;
  }
  const uint16_t* src = hidden + (size_t)r * D_;
  uint16_t* dst = h_san + (size_t)r * D_;
  if (!valid) {
    for (int d = threadIdx.x; d < D_; d += blockDim.x) dst[d] = 0;
  } else {
    for (int d = threadIdx.x; d < D_; d += blockDim.x) dst[d] = src[d];
  }
}

__global__ void mtp_concat2_kernel(const uint16_t* a, const uint16_t* b, uint16_t* out,
                                   int rows, int D_) {
  const size_t n = (size_t)rows * 2 * D_;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    const size_t r = i / (2 * D_);
    const int col = int(i % (2 * D_));
    out[i] = col < D_ ? a[(size_t)r * D_ + col] : b[(size_t)r * D_ + (col - D_)];
  }
}

__global__ void mtp_ln_bias_kernel(const uint16_t* x, const uint16_t* w, const uint16_t* b,
                                   uint16_t* y, int N, int K, float eps) {
  const int row = blockIdx.x, tid = threadIdx.x;
  __shared__ float ssum[8], svar[8];
  const uint16_t* xr = x + (size_t)row * K;
  float s = 0.f;
  for (int i = tid; i < K; i += blockDim.x) s += vf_bf16_to_f32(xr[i]);
#pragma unroll
  for (int off = 16; off; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
  if ((tid & 31) == 0) ssum[tid >> 5] = s;
  __syncthreads();
  float mean = 0.f;
  if (tid == 0) { float tot = 0.f; for (int i = 0; i < 8; ++i) tot += ssum[i]; mean = tot / K; ssum[0] = mean; }
  __syncthreads();
  mean = ssum[0];
  float v = 0.f;
  for (int i = tid; i < K; i += blockDim.x) { float d = vf_bf16_to_f32(xr[i]) - mean; v += d * d; }
#pragma unroll
  for (int off = 16; off; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
  if ((tid & 31) == 0) svar[tid >> 5] = v;
  __syncthreads();
  if (tid == 0) { float tot = 0.f; for (int i = 0; i < 8; ++i) tot += svar[i]; svar[0] = rsqrtf(tot / K + eps); }
  __syncthreads();
  const float inv = svar[0];
  uint16_t* yr = y + (size_t)row * K;
  for (int i = tid; i < K; i += blockDim.x) {
    float val = (vf_bf16_to_f32(xr[i]) - mean) * inv;
    val = val * vf_bf16_to_f32(w[i]) + vf_bf16_to_f32(b[i]);
    yr[i] = vf_bf16_rne(val);
  }
}

// fp8_round(x, 128) on BF16 rows, output BF16 (as arch.fp8_round -> .to(dtype)), optional float output.
__global__ void mtp_fp8_round128_kernel(const uint16_t* in, uint16_t* out_bf, float* out_f,
                                        int rows, int cols) {
  const int row = blockIdx.x, blk = blockIdx.y;
  const int tid = threadIdx.x;  // 0..127
  __shared__ float smax[4];
  const size_t base = (size_t)row * cols + blk * ID;
  float x = vf_bf16_to_f32(in[base + tid]);
  float m = fabsf(x);
#pragma unroll
  for (int off = 16; off; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
  if ((tid & 31) == 0) smax[tid >> 5] = m;
  __syncthreads();
  if (tid == 0) { float mm = fmaxf(fmaxf(smax[0], smax[1]), fmaxf(smax[2], smax[3])); smax[0] = mm; }
  __syncthreads();
  float r = fp8_round_max(x, smax[0]);
  if (out_bf) out_bf[base + tid] = vf_bf16_rne(r);
  if (out_f) out_f[base + tid] = vf_bf16_to_f32(vf_bf16_rne(r));
}

// mode 0: all T rows (prompt fill); mode 1: only t < count[b]-1 (decode rows before the query row);
// mode 2: explicit B rows at column[b].
__global__ void mtp_store_kv_kernel(const uint16_t* K, const uint16_t* V, const uint16_t* IK,
                                    uint16_t* store_k, uint16_t* store_v, uint16_t* store_ik,
                                    int first, int B, int T, const int* column, const int* count,
                                    int cap_cols, int mode) {
  const int r = blockIdx.x;
  const int b = r / T, t = r % T;
  if (mode == 1 && t >= count[b] - 1) return;
  const int col = (mode == 2) ? column[b] : (column[b] + t);
  if (col < 0 || col >= cap_cols) return;
  const size_t off = (size_t)(first + b) * cap_cols + col;
  uint16_t* dk = store_k + off * HDIM;
  uint16_t* dv = store_v + off * HDIM;
  uint16_t* di = store_ik + off * ID;
  const uint16_t* kr = K + (size_t)r * HDIM;
  const uint16_t* vr = V + (size_t)r * HDIM;
  const uint16_t* ir = IK + (size_t)r * ID;
  for (int i = threadIdx.x; i < HDIM; i += blockDim.x) { dk[i] = kr[i]; dv[i] = vr[i]; }
  for (int i = threadIdx.x; i < ID; i += blockDim.x) di[i] = ir[i];
}

__global__ void mtp_gather_query_kernel(const uint16_t* x_all, const uint16_t* xn_all,
                                        const int* count, const int* column, int B, int T,
                                        uint16_t* xq, uint16_t* xnq, int* colq) {
  const int b = blockIdx.x, tid = threadIdx.x;
  int t = count[b] - 1; if (t < 0) t = 0; if (t >= T) t = T - 1;
  const int r = b * T + t;
  if (tid == 0) colq[b] = column[b] + t;
  for (int d = tid; d < D; d += blockDim.x) {
    xq[(size_t)b * D + d] = x_all[(size_t)r * D + d];
    xnq[(size_t)b * D + d] = xn_all[(size_t)r * D + d];
  }
}

__global__ void mtp_make_cols_kernel(const int* column, const int* count, int offset, int B, int* cols) {
  const int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b < B) cols[b] = column[b] + count[b] + offset;
}
__global__ void mtp_count_cols_kernel(const int* colq, int B, int* counts) {
  const int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b < B) counts[b] = colq[b] + 1;
}
__global__ void mtp_copy_col_kernel(const int* src, int* drafts, int B, int W, int w) {
  const int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b < B) drafts[(size_t)b * W + w] = src[b];
}

// Indexer scores: scores[b, k] for k <= pos, using BF16 stored indexer keys (already fp8-rounded values).
__global__ void mtp_index_scores_kernel(const float* iq, const float* wts,
                                        const DraftKV* store, int first, int cap_cols,
                                        const int* cols, int B, float* scores) {
  const int b = blockIdx.y;
  const int pos = cols[b];
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k > pos) return;
  const DraftKV* kv = store + ((size_t)(first + b) * cap_cols + k);
  const float* iqb = iq + (size_t)b * IH * ID;
  const float* wt = wts + (size_t)b * IH;
  float sum = 0.f;
  for (int h = 0; h < IH; ++h) {
    float dot = 0.f;
    const float* q = iqb + h * ID;
    for (int d = 0; d < ID; ++d) dot = fmaf(q[d], vf_bf16_to_f32(kv->ik[d]), dot);
    if (dot > 0.f) sum = fmaf(dot, wt[h], sum);
  }
  scores[(size_t)b * cap_cols + k] = sum;
}

__device__ __forceinline__ unsigned mtp_order_key(float x) {
  unsigned bits = __float_as_uint(x);
  if ((bits & 0x7fffffffu) == 0) bits = 0;
  return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

// Exact top-2048 selection, same threshold algorithm as dsa_decode select_parallel_kernel.
// ids layout [B,TOPK]. If pos < TOPK the reference rule returns positions 0..TOPK-1.
__global__ void mtp_select_topk_kernel(const float* scores, int nstride, int* ids,
                                       const int* cols, const int* counts, int B, int nblocks) {
  const int b = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int pos = cols[b], n_b = counts[b];
  const float* score_row = scores + (size_t)b * nstride;
  int* id_row = ids + (size_t)b * TOPK;
  if (pos < TOPK) {
    for (int j = tid; j < TOPK; j += blockDim.x) id_row[j] = j;
    return;
  }
  __shared__ unsigned hist[256];
  __shared__ unsigned prefix, need;
  if (tid == 0) { prefix = 0; need = TOPK; }
  __syncthreads();
  for (int shift = 24; shift >= 0; shift -= 8) {
    hist[tid] = 0;
    __syncthreads();
    const unsigned mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
    for (int i = tid; i <= pos && i < n_b; i += blockDim.x) {
      const unsigned key = mtp_order_key(score_row[i]);
      if ((key & mask) == prefix) atomicAdd(&hist[(key >> shift) & 255], 1u);
    }
    __syncthreads();
    if (tid == 0) {
      unsigned skip = 0, chosen = 0;
      for (int k = 255; k >= 0; --k) {
        unsigned c = hist[k];
        if (c && skip + c >= need) { chosen = (unsigned)k; break; }
        skip += c;
      }
      prefix = (prefix & mask) | (chosen << shift);
      need -= skip;
    }
    __syncthreads();
  }
  __shared__ unsigned equal_count[8], take_count[8], equal_prefix[8], take_prefix[8];
  __shared__ unsigned written, equal_before, chunk_base, chunk_equal_total;
  if (tid == 0) { written = 0; equal_before = 0; }
  __syncthreads();
  const unsigned full = 0xffffffffu;
  for (int base = 0; base <= pos; base += 256) {
    const int i = base + tid;
    const bool valid = i <= pos && i < n_b;
    unsigned key = valid ? mtp_order_key(score_row[i]) : 0u;
    const bool greater = valid && key > prefix;
    const bool equal = valid && key == prefix;
    const unsigned eb = __ballot_sync(full, equal);
    if (lane == 0) equal_count[warp] = __popc(eb);
    __syncthreads();
    if (tid == 0) {
      unsigned ep = 0;
      for (int w = 0; w < 8; ++w) { equal_prefix[w] = ep; ep += equal_count[w]; }
      chunk_equal_total = ep;
    }
    __syncthreads();
    const unsigned er = equal_before + equal_prefix[warp] + __popc(eb & ((1u << lane) - 1u));
    const bool take_equal = equal && er < need;
    const bool take = greater || take_equal;
    const unsigned tb = __ballot_sync(full, take);
    if (lane == 0) take_count[warp] = __popc(tb);
    __syncthreads();
    if (tid == 0) {
      unsigned tp = 0; chunk_base = written;
      for (int w = 0; w < 8; ++w) { take_prefix[w] = tp; tp += take_count[w]; }
      written += tp; equal_before += chunk_equal_total;
    }
    __syncthreads();
    if (take) {
      const unsigned out = chunk_base + take_prefix[warp] + __popc(tb & ((1u << lane) - 1u));
      id_row[out] = i;
    }
  }
}

// Sparse attention: one block (256 threads) per (conversation row, head).
__global__ void mtp_attn_kernel(const uint16_t* q, const int* ids, const DraftKV* store,
                                int first, int cap_cols, const int* cols, int B,
                                uint16_t* att_bf16) {
  const int b = blockIdx.y, h = blockIdx.x, tid = threadIdx.x;
  const int pos = cols[b];
  const int* id_row = ids + (size_t)b * TOPK;
  const DraftKV* slot = store + (size_t)(first + b) * cap_cols;
  const uint16_t* qrow = q + ((size_t)b * HEADS + h) * HDIM;
  extern __shared__ float smem[];  // [HDIM] q + [TOPK] scores + [8] warp + [2] scalar
  float* sq = smem;
  float* sc = sq + HDIM;
  float* sw = sc + TOPK;
  float* ss = sw + 8;
  sq[tid] = vf_bf16_to_f32(qrow[tid]);
  __syncthreads();
  float mx = -INFINITY;
  for (int j = tid; j < TOPK; j += blockDim.x) {
    const int id = id_row[j];
    float s = -INFINITY;
    if (id >= 0 && id <= pos) {
      const uint16_t* k = slot[id].k;
      float dot = 0.f;
      for (int d = 0; d < HDIM; ++d) dot = fmaf(sq[d], vf_bf16_to_f32(k[d]), dot);
      s = dot * ATTN_SCALE;
    }
    sc[j] = s;
    mx = fmaxf(mx, s);
  }
#pragma unroll
  for (int off = 16; off; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
  if ((tid & 31) == 0) sw[tid >> 5] = mx;
  __syncthreads();
  if (tid == 0) { float m = sw[0]; for (int w = 1; w < 8; ++w) m = fmaxf(m, sw[w]); ss[0] = m; }
  __syncthreads();
  const float smax = ss[0];
  float sum = 0.f;
  for (int j = tid; j < TOPK; j += blockDim.x) {
    float e = expf(sc[j] - smax);
    sc[j] = e;
    sum = __fadd_rn(sum, e);
  }
#pragma unroll
  for (int off = 16; off; off >>= 1) sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, off));
  if ((tid & 31) == 0) sw[tid >> 5] = sum;
  __syncthreads();
  if (tid == 0) { float z = sw[0]; for (int w = 1; w < 8; ++w) z = __fadd_rn(z, sw[w]); float inv = 1.f / z; for (int j = 0; j < TOPK; ++j) sc[j] *= inv; }
  __syncthreads();
  const int d = tid;  // 0..255
  float acc = 0.f;
  for (int j = 0; j < TOPK; ++j) {
    const int id = id_row[j];
    if (id < 0 || id > pos) continue;
    acc = fmaf(sc[j], vf_bf16_to_f32(slot[id].v[d]), acc);
  }
  att_bf16[((size_t)b * HEADS + h) * HDIM + d] = vf_bf16_rne(acc);
}

__global__ void mtp_add2_kernel(const uint16_t* a, const uint16_t* b, uint16_t* out, size_t n) {
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    out[i] = vf_bf16_rne(vf_bf16_to_f32(a[i]) + vf_bf16_to_f32(b[i]));
}
__global__ void mtp_add3_kernel(const uint16_t* x, const uint16_t* routed, const uint16_t* shared,
                                uint16_t* out, size_t n) {
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    float rs = vf_bf16_to_f32(vf_bf16_rne(vf_bf16_to_f32(routed[i]) + vf_bf16_to_f32(shared[i])));
    out[i] = vf_bf16_rne(vf_bf16_to_f32(x[i]) + rs);
  }
}
__global__ void mtp_weights_scale_kernel(const uint16_t* in, float* out, int n, float scale) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
    out[i] = vf_bf16_to_f32(in[i]) * scale;
}

// Whole-card argmax: group best over 1024 groups (128 blocks x 8 warps), then reduce 1024 entries per row.
__global__ __launch_bounds__(256) void mtp_argmax_group_kernel(const float* __restrict__ logits, int V, int ld,
                                                               int gs, unsigned long long* __restrict__ best) {
  const int row = blockIdx.y, g = blockIdx.x * 8 + (threadIdx.x >> 5);
  if (g >= 1024) return;
  const int lane = threadIdx.x & 31;
  const float* x = logits + (size_t)row * ld;
  const int start = g * gs, end = min(V, start + gs);
  unsigned long long m = 0ull;
  for (int i = start + lane; i < end; i += 32) {
    unsigned long long p = vf_tail::entry_pack(vf_tail::f32_key(x[i]), (uint32_t)i);
    if (p > m) m = p;
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) {
    unsigned long long q = __shfl_xor_sync(0xffffffffu, m, o);
    if (q > m) m = q;
  }
  if (lane == 0) best[(size_t)row * 1024 + g] = m;
}
__global__ __launch_bounds__(256) void mtp_argmax_reduce_kernel(const unsigned long long* __restrict__ best,
                                                                int* __restrict__ out) {
  const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  unsigned long long m = 0ull;
  for (int g = tid; g < 1024; g += 256) { unsigned long long p = best[(size_t)row * 1024 + g]; if (p > m) m = p; }
#pragma unroll
  for (int o = 16; o; o >>= 1) { unsigned long long q = __shfl_xor_sync(0xffffffffu, m, o); if (q > m) m = q; }
  __shared__ unsigned long long red[8];
  if (lane == 0) red[wid] = m;
  __syncthreads();
  if (wid == 0) {
    m = lane < 8 ? red[lane] : 0ull;
#pragma unroll
    for (int o = 16; o; o >>= 1) { unsigned long long q = __shfl_xor_sync(0xffffffffu, m, o); if (q > m) m = q; }
    if (lane == 0) out[row] = (int)(0xFFFFFFFFu - (uint32_t)m);
  }
}
inline void mtp_argmax_whole(const float* logits, int B, int V, unsigned long long* best, int* out, cudaStream_t st) {
  const int gs = (V + 1023) / 1024;
  mtp_argmax_group_kernel<<<dim3(128, B), 256, 0, st>>>(logits, V, V, gs, best);
  mtp_argmax_reduce_kernel<<<B, 256, 0, st>>>(best, out);
}

// The head's own probability of its draft, exp(logit - logsumexp) over the whole card, for ONE row: every block sums exp(x - x_draft) over its share, then one block adds the sums. FP32; all terms are at most 1.
__global__ __launch_bounds__(256) void mtp_chance_group_kernel(const float* __restrict__ logits, int V, const int* __restrict__ draft, float* __restrict__ part) {
  const int each = (V + gridDim.x - 1) / gridDim.x, start = blockIdx.x * each, end = min(V, start + each), lane = threadIdx.x & 31;
  const float top = logits[*draft]; float sum = 0.f;
  for (int i = start + threadIdx.x; i < end; i += 256) sum += expf(logits[i] - top);
#pragma unroll
  for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
  __shared__ float red[8]; if (lane == 0) red[threadIdx.x >> 5] = sum;
  __syncthreads();
  if (threadIdx.x == 0) { for (int w = 1; w < 8; ++w) sum += red[w]; part[blockIdx.x] = sum; }
}
__global__ __launch_bounds__(128) void mtp_chance_sum_kernel(const float* __restrict__ part, float* __restrict__ out) {   // 128 sums. out may be host memory
  float sum = part[threadIdx.x];
#pragma unroll
  for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
  __shared__ float red[4]; if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = sum;
  __syncthreads();
  if (threadIdx.x == 0) *out = 1.f / (red[0] + red[1] + red[2] + red[3]);
}

// Build arm-a forced key ids on the device for all W depths from the main layer's chosen list.
// chosen[b*TOPK + k] are main token positions. Shift to the draft cache: id j -> column j-1
// (id <= 0 dropped). Always add the current draft token and every earlier draft of the pass,
// i.e. columns col0..col0+w for depth w. When the set exceeds TOPK, evict the oldest selected
// main keys (smallest shifted positions), independent of the chosen list's array order.
__global__ void mtp_build_forced_shift_kernel(const int* __restrict__ chosen,
                                              const int* __restrict__ cols, int B, int W,
                                              int* __restrict__ out) {
  // 256 threads, 8 chosen entries per thread (TOPK=2048). Deterministic output order:
  // required columns first, then selected main keys in their array order.
  const int b = blockIdx.x, w = blockIdx.y;
  if (b >= B || w >= W) return;
  const int t = threadIdx.x;
  const int* src = chosen + (size_t)b * TOPK;
  int* dst = out + ((size_t)w * B + b) * TOPK;
  const int col0 = cols[b];
  const int ccur = col0 + w;
  int vs[8];
  unsigned char valid[8];
  int vcnt = 0;
  for (int j = 0; j < 8; ++j) {
    const int id = src[t * 8 + j];
    vs[j] = id - 1;
    const bool ok = id > 0 && vs[j] >= 0 && vs[j] <= ccur &&
                    !(vs[j] >= col0 && vs[j] <= ccur);
    valid[j] = (unsigned char)ok;
    if (ok) ++vcnt;
  }
  __shared__ int red[256], drop[8], off[256];
  red[t] = vcnt;
  __syncthreads();
  if (t == 0) { int nv = 0; for (int i = 0; i < 256; ++i) nv += red[i]; red[0] = nv; }
  __syncthreads();
  const int nvalid = red[0];
  int nreq = ccur - col0 + 1;
  if (nreq < 0) nreq = 0;
  if (nreq > TOPK) nreq = TOPK;
  int evict = nreq + nvalid - TOPK;
  if (evict < 0) evict = 0;
  if (evict > 8) evict = 8;
  int prev = -1;
  for (int r = 0; r < evict; ++r) {
    int best = 0x7fffffff;
    for (int j = 0; j < 8; ++j)
      if (valid[j] && vs[j] > prev && vs[j] < best) best = vs[j];
    red[t] = best;
    __syncthreads();
    if (t == 0) {
      int m = 0x7fffffff;
      for (int i = 0; i < 256; ++i) if (red[i] < m) m = red[i];
      drop[r] = m; red[0] = m;
    }
    __syncthreads();
    prev = drop[r];
  }
  int kcnt = 0;
  for (int j = 0; j < 8; ++j) {
    if (!valid[j]) continue;
    bool dropped = false;
    for (int r = 0; r < evict; ++r) if (vs[j] == drop[r]) { dropped = true; break; }
    if (!dropped) ++kcnt;
  }
  red[t] = kcnt;
  __syncthreads();
  if (t == 0) {
    int run = 0;
    for (int i = 0; i < 256; ++i) { off[i] = run; run += red[i]; }
  }
  for (int i = t; i < TOPK; i += blockDim.x) dst[i] = -1;
  __syncthreads();
  if (t == 0) {
    int n = 0;
    for (int c = col0; c <= ccur && c >= 0 && n < TOPK; ++c) dst[n++] = c;
  }
  int pos = nreq + off[t];
  for (int j = 0; j < 8; ++j) {
    if (!valid[j]) continue;
    bool dropped = false;
    for (int r = 0; r < evict; ++r) if (vs[j] == drop[r]) { dropped = true; break; }
    if (!dropped && pos < TOPK) dst[pos++] = vs[j];
  }
}

__device__ __forceinline__ float mtp_half_to_bf16_round(float v) { return vf_bf16_to_f32(vf_bf16_rne(v)); }
// 256 threads, block per row. Computes xa=x+attn, shortcut=rms(x,shortcut_norm), xfn=rms(xa,ffn_norm),
// and the row-scaled FP16 copy of shortcut for the BF16 down projection. Dynamic smem: 2*D*2 bytes.
__global__ __launch_bounds__(256) void mtp_post_attn_kernel(const uint16_t* __restrict__ x, const uint16_t* __restrict__ attn,
    const uint16_t* __restrict__ shortcut_w, const uint16_t* __restrict__ ffn_w,
    uint16_t* __restrict__ xa_out, uint16_t* __restrict__ shortcut_out, uint16_t* __restrict__ xfn_out,
    __half* __restrict__ zhalf, float* __restrict__ zscale, int B, int D, float eps) {
  extern __shared__ uint16_t smem_pa[];  // [2][D]: sxa, ssc
  uint16_t* sxa = smem_pa; uint16_t* ssc = smem_pa + D;
  __shared__ float red[24];
  const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const uint16_t* xr = x + (size_t)row * D;
  const uint16_t* ar = attn + (size_t)row * D;
  float sx = 0.f, sa = 0.f;
  for (int i = tid; i < D; i += 256) {
    const float xf = vf_bf16_to_f32(xr[i]);
    const uint16_t xb = vf_bf16_rne(xf + vf_bf16_to_f32(ar[i]));
    const float xa = vf_bf16_to_f32(xb);
    sxa[i] = xb;
    sx = fmaf(xf, xf, sx);
    sa = fmaf(xa, xa, sa);
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) { sx += __shfl_xor_sync(0xffffffffu, sx, o); sa += __shfl_xor_sync(0xffffffffu, sa, o); }
  if (lane == 0) { red[wid] = sx; red[8 + wid] = sa; }
  __syncthreads();
  if (tid == 0) {
    float tx = 0.f, ta = 0.f;
    for (int w = 0; w < 8; ++w) { tx += red[w]; ta += red[8 + w]; }
    red[16] = rsqrtf(tx / D + eps);
    red[17] = rsqrtf(ta / D + eps);
  }
  __syncthreads();
  const float invx = red[16], inva = red[17];
  uint16_t* xo = xa_out + (size_t)row * D;
  uint16_t* so = shortcut_out + (size_t)row * D;
  uint16_t* fo = xfn_out + (size_t)row * D;
  unsigned maxu = 0;
  for (int i = tid; i < D; i += 256) {
    const float xf = vf_bf16_to_f32(xr[i]);
    const uint16_t xab = sxa[i];
    const float xaf = vf_bf16_to_f32(xab);
    xo[i] = xab;
    const uint16_t scb = vf_bf16_rne(xf * invx * vf_bf16_to_f32(shortcut_w[i]));
    ssc[i] = scb;
    so[i] = scb;
    fo[i] = vf_bf16_rne(xaf * inva * vf_bf16_to_f32(ffn_w[i]));
    maxu = max(maxu, (unsigned)(scb & 0x7fffu));
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) maxu = max(maxu, __shfl_xor_sync(0xffffffffu, maxu, o));
  if (lane == 0) red[8 + wid] = (float)maxu;
  __syncthreads();
  if (tid == 0) { unsigned m = 0; for (int w = 0; w < 8; ++w) m = max(m, (unsigned)red[8 + w]); red[16] = (float)m; }
  __syncthreads();
  const unsigned m = (unsigned)red[16];
  const int ex = m ? max((int)(m >> 7), 16) : 141;
  const float up = __uint_as_float((uint32_t)min(127 + 141 - ex, 254) << 23);
  const float down = __uint_as_float((uint32_t)max(ex - 14, 1) << 23);
  __half* zh = zhalf + (size_t)row * D;
  for (int i = tid; i < D; i += 256) zh[i] = __float2half_rn(vf_bf16_to_f32(ssc[i]) * up);
  if (tid == 0) zscale[row] = down;
}

// rms_norm(latent_sum, routed_norm) -> BF16 latent_norm (kept) and FP16 row-scaled copy for the up projection.
__global__ __launch_bounds__(256) void mtp_latent_half_kernel(const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
    uint16_t* __restrict__ norm_out, __half* __restrict__ zhalf, float* __restrict__ zscale,
    int B, int L, float eps) {
  extern __shared__ uint16_t smem_lh[];
  __shared__ float red[24];
  const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const uint16_t* xr = x + (size_t)row * L;
  float s = 0.f;
  for (int i = tid; i < L; i += 256) { float v = vf_bf16_to_f32(xr[i]); s = fmaf(v, v, s); }
#pragma unroll
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  if (lane == 0) red[wid] = s;
  __syncthreads();
  if (tid == 0) { float t = 0.f; for (int i = 0; i < 8; ++i) t += red[i]; red[16] = rsqrtf(t / L + eps); }
  __syncthreads();
  const float inv = red[16];
  uint16_t* no = norm_out + (size_t)row * L;
  unsigned maxu = 0;
  for (int i = tid; i < L; i += 256) {
    uint16_t b = vf_bf16_rne(vf_bf16_to_f32(xr[i]) * inv * vf_bf16_to_f32(w[i]));
    smem_lh[i] = b; no[i] = b; maxu = max(maxu, (unsigned)(b & 0x7fffu));
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) maxu = max(maxu, __shfl_xor_sync(0xffffffffu, maxu, o));
  if (lane == 0) red[8 + wid] = (float)maxu;
  __syncthreads();
  if (tid == 0) { unsigned m = 0; for (int i = 0; i < 8; ++i) m = max(m, (unsigned)red[8 + i]); red[16] = (float)m; }
  __syncthreads();
  const unsigned m = (unsigned)red[16];
  const int ex = m ? max((int)(m >> 7), 16) : 141;
  const float up = __uint_as_float((uint32_t)min(127 + 141 - ex, 254) << 23);
  const float down = __uint_as_float((uint32_t)max(ex - 14, 1) << 23);
  __half* zh = zhalf + (size_t)row * L;
  for (int i = tid; i < L; i += 256) zh[i] = __float2half_rn(vf_bf16_to_f32(smem_lh[i]) * up);
  if (tid == 0) zscale[row] = down;
}

// x = xa + bf16(routed + shared); write xq_out and h = rms(x, mtp_norm). Dynamic smem: D*2 bytes.
__global__ __launch_bounds__(256) void mtp_final_norm_kernel(const uint16_t* __restrict__ x, const uint16_t* __restrict__ routed,
    const uint16_t* __restrict__ shared, const uint16_t* __restrict__ norm_w,
    uint16_t* __restrict__ xout, uint16_t* __restrict__ hout, int B, int D, float eps) {
  extern __shared__ uint16_t smem_fn[];
  __shared__ float red[8];
  const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const size_t base = (size_t)row * D;
  float s = 0.f;
  for (int i = tid; i < D; i += 256) {
    const float rs = vf_bf16_to_f32(vf_bf16_rne(vf_bf16_to_f32(routed[base + i]) + vf_bf16_to_f32(shared[base + i])));
    const uint16_t xb = vf_bf16_rne(vf_bf16_to_f32(x[base + i]) + rs);
    smem_fn[i] = xb; xout[base + i] = xb;
    const float v = vf_bf16_to_f32(xb); s = fmaf(v, v, s);
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  if (lane == 0) red[wid] = s;
  __syncthreads();
  if (tid == 0) { float t = 0.f; for (int i = 0; i < 8; ++i) t += red[i]; red[0] = rsqrtf(t / D + eps); }
  __syncthreads();
  const float inv = red[0];
  for (int i = tid; i < D; i += 256)
    hout[base + i] = vf_bf16_rne(vf_bf16_to_f32(smem_fn[i]) * inv * vf_bf16_to_f32(norm_w[i]));
}

// Exact argmax over the full vocabulary, one block per row; ties to the lower id.
// (The base tail.cuh vf_argmax has a broken stride on 2026-12-18; do not call it here.)
__global__ void mtp_argmax_kernel(const float* __restrict__ logits, int V, int ld, int* __restrict__ out) {
  const int row = blockIdx.x;
  const float* x = logits + (size_t)row * ld;
  unsigned long long best = 0ull;
  for (int i = threadIdx.x; i < V; i += blockDim.x) {
    const unsigned long long p = vf_tail::entry_pack(vf_tail::f32_key(x[i]), (uint32_t)i);
    if (p > best) best = p;
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const unsigned long long n = __shfl_xor_sync(0xffffffffu, best, o);
    if (n > best) best = n;
  }
  __shared__ unsigned long long red[8];
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  if (lane == 0) red[wid] = best;
  __syncthreads();
  if (wid == 0) {
    best = (lane < 8) ? red[lane] : 0ull;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const unsigned long long n = __shfl_xor_sync(0xffffffffu, best, o);
      if (n > best) best = n;
    }
    if (lane == 0) out[row] = (int)(0xFFFFFFFFu - (uint32_t)best);
  }
}

// ---- host class -----------------------------------------------------------

// Fused B=1 MoE routing + T=1 scheduling (replaces route_topk + 2 memsets + sched_count + sched_plan + sched_scatter).
template<int NEXP_, int TOPK_>
__global__ void __launch_bounds__(256)
mtp_route_sched_b1_kernel(const float* __restrict__ logits, const float* __restrict__ bias, float scale,
                          u16* __restrict__ ids, float* __restrict__ weight,
                          int* __restrict__ order, int* __restrict__ where, Job* __restrict__ jobs, Plan* __restrict__ plan) {
  const int t = threadIdx.x;
  if (t < 32) topk_row<NEXP_, TOPK_>(logits, bias, scale, ids, weight);
  __syncthreads();
  constexpr int SLOTS_B1 = TOPK_ * 8;
  if (t < SLOTS_B1) order[t] = -1;
  __syncthreads();
  if (t < TOPK_) {
    const int e = (int)ids[t];
    jobs[t] = Job{e, t * 8, 1, t};
    order[t * 8] = t;
    where[t] = t * 8;
  }
  if (t == 0) *plan = Plan{TOPK_, TOPK_, SLOTS_B1, 0, TOPK_, TOPK_, 0, 0, 0, 0};
}

// Fast B=1 HalfMatrix GEMV with .cs uint4 loads (8 rows/block, 1 warp/row -> 96 blocks for down_h, 384 for up_h).
__global__ void __launch_bounds__(256)
mtp_half_row_b1_kernel(const __half* __restrict__ z, const float* __restrict__ zs,
                       const __half* __restrict__ W, const float* __restrict__ wscale,
                       uint16_t* __restrict__ out, int N, int K) {
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  const int row = blockIdx.x * 8 + wid;
  if (row >= N) return;
  const uint4* wp = reinterpret_cast<const uint4*>(W + (size_t)row * K);
  const uint4* zp = reinterpret_cast<const uint4*>(z);
  const int k8 = K >> 3;
  float acc0 = 0.f, acc1 = 0.f;
  for (int i = lane; i < k8; i += 32) {
    uint4 wv;
    asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(wv.x), "=r"(wv.y), "=r"(wv.z), "=r"(wv.w) : "l"(wp + i));
    const uint4 zv = zp[i];
    const float2 w0 = __half22float2(*reinterpret_cast<const __half2*>(&wv.x));
    const float2 z0 = __half22float2(*reinterpret_cast<const __half2*>(&zv.x));
    const float2 w1 = __half22float2(*reinterpret_cast<const __half2*>(&wv.y));
    const float2 z1 = __half22float2(*reinterpret_cast<const __half2*>(&zv.y));
    const float2 w2 = __half22float2(*reinterpret_cast<const __half2*>(&wv.z));
    const float2 z2 = __half22float2(*reinterpret_cast<const __half2*>(&zv.z));
    const float2 w3 = __half22float2(*reinterpret_cast<const __half2*>(&wv.w));
    const float2 z3 = __half22float2(*reinterpret_cast<const __half2*>(&zv.w));
    acc0 = fmaf(w0.x, z0.x, acc0); acc1 = fmaf(w0.y, z0.y, acc1);
    acc0 = fmaf(w1.x, z1.x, acc0); acc1 = fmaf(w1.y, z1.y, acc1);
    acc0 = fmaf(w2.x, z2.x, acc0); acc1 = fmaf(w2.y, z2.y, acc1);
    acc0 = fmaf(w3.x, z3.x, acc0); acc1 = fmaf(w3.y, z3.y, acc1);
  }
  float sum = acc0 + acc1;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
  if (lane == 0) out[row] = vf_bf16_rne(sum * wscale[row] * zs[0]);
}

// Fused M=1 LM6 vocabulary GEMV + block-local argmax over [0..N) plus optional indirect extra_ids[0..n_extra).
__global__ void __launch_bounds__(512)
mtp_head_argmax_lm6_kernel(const __half* __restrict__ z, const float* __restrict__ zscale,
                           const uint8_t* __restrict__ codes, const uint16_t* __restrict__ scales,
                           const uint16_t* __restrict__ table16, int N,
                           const int* __restrict__ extra_ids, int n_extra, int K,
                           unsigned long long* __restrict__ block_best) {
  extern __shared__ __half sxh[];
  __shared__ float tab[64];
  __shared__ unsigned long long sbest[16];
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  if (tid < 64) tab[tid] = __half2float(*reinterpret_cast<const __half*>(&table16[tid]));
  for (int k = tid; k < K; k += 512) {
    const int blk = k >> 9, r = k & 511, j = r & 15, l = r >> 4;
    sxh[(blk << 9) + ((j >> 1) << 6) + (l << 1) + (j & 1)] = z[k];
  }
  __syncthreads();
  const float zs = zscale[0];
  const int rowbytes = LM6::rowbytes(K);
  const int nwarps = gridDim.x * 16;
  const int wg = blockIdx.x * 16 + wid;
  unsigned long long best = 0ull;
  for (int row = wg * 2; row < N; row += nwarps * 2) {
    if (row + 1 < N) {
      const uint8_t* cw0 = codes + (size_t)row * rowbytes;
      const uint8_t* cw1 = cw0 + rowbytes;
      float a00 = 0.f, a01 = 0.f, a10 = 0.f, a11 = 0.f;
      LM6::Raw16 r0 = LM6::load16_cs(cw0, 0, lane);
      LM6::Raw16 r1 = LM6::load16_cs(cw1, 0, lane);
      for (int base = 0; base < K; base += 512) {
        LM6::Raw16 n0 = r0, n1 = r1;
        if (base + 512 < K) {
          n0 = LM6::load16_cs(cw0, base + 512, lane);
          n1 = LM6::load16_cs(cw1, base + 512, lane);
        }
        float w0[16], w1[16];
        LM6::decode16_raw(r0, tab, w0);
        LM6::decode16_raw(r1, tab, w1);
        const __half2* xp = reinterpret_cast<const __half2*>(sxh + base);
#pragma unroll
        for (int jp = 0; jp < 8; ++jp) {
          const float2 f = __half22float2(xp[jp * 32 + lane]);
          a00 = fmaf(w0[2 * jp], f.x, a00);
          a01 = fmaf(w0[2 * jp + 1], f.y, a01);
          a10 = fmaf(w1[2 * jp], f.x, a10);
          a11 = fmaf(w1[2 * jp + 1], f.y, a11);
        }
        r0 = n0; r1 = n1;
      }
      float v0 = a00 + a01, v1 = a10 + a11;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        v0 += __shfl_xor_sync(0xffffffffu, v0, o);
        v1 += __shfl_xor_sync(0xffffffffu, v1, o);
      }
      if (lane == 0) {
        const float y0 = v0 * __half2float(*reinterpret_cast<const __half*>(&scales[row])) * zs;
        const float y1 = v1 * __half2float(*reinterpret_cast<const __half*>(&scales[row + 1])) * zs;
        const unsigned long long p0 = vf_tail::entry_pack(vf_tail::f32_key(y0), (uint32_t)row);
        const unsigned long long p1 = vf_tail::entry_pack(vf_tail::f32_key(y1), (uint32_t)(row + 1));
        if (p0 > best) best = p0;
        if (p1 > best) best = p1;
      }
    } else {
      const uint8_t* cw = codes + (size_t)row * rowbytes;
      float a0 = 0.f, a1 = 0.f;
      for (int base = 0; base < K; base += 512) {
        float w[16];
        LM6::decode16(cw, base, lane, tab, w);
        const __half2* xp = reinterpret_cast<const __half2*>(sxh + base);
#pragma unroll
        for (int jp = 0; jp < 8; ++jp) {
          const float2 f = __half22float2(xp[jp * 32 + lane]);
          a0 = fmaf(w[2 * jp], f.x, a0);
          a1 = fmaf(w[2 * jp + 1], f.y, a1);
        }
      }
      float v = a0 + a1;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      if (lane == 0) {
        const float y = v * __half2float(*reinterpret_cast<const __half*>(&scales[row])) * zs;
        const unsigned long long p = vf_tail::entry_pack(vf_tail::f32_key(y), (uint32_t)row);
        if (p > best) best = p;
      }
    }
  }
  for (int idx = wg * 2; idx < n_extra; idx += nwarps * 2) {
    if (idx + 1 < n_extra) {
      const int row0 = extra_ids[idx], row1 = extra_ids[idx + 1];
      const uint8_t* cw0 = codes + (size_t)row0 * rowbytes;
      const uint8_t* cw1 = codes + (size_t)row1 * rowbytes;
      float a00 = 0.f, a01 = 0.f, a10 = 0.f, a11 = 0.f;
      LM6::Raw16 r0 = LM6::load16_cs(cw0, 0, lane);
      LM6::Raw16 r1 = LM6::load16_cs(cw1, 0, lane);
      for (int base = 0; base < K; base += 512) {
        LM6::Raw16 n0 = r0, n1 = r1;
        if (base + 512 < K) {
          n0 = LM6::load16_cs(cw0, base + 512, lane);
          n1 = LM6::load16_cs(cw1, base + 512, lane);
        }
        float w0[16], w1[16];
        LM6::decode16_raw(r0, tab, w0);
        LM6::decode16_raw(r1, tab, w1);
        const __half2* xp = reinterpret_cast<const __half2*>(sxh + base);
#pragma unroll
        for (int jp = 0; jp < 8; ++jp) {
          const float2 f = __half22float2(xp[jp * 32 + lane]);
          a00 = fmaf(w0[2 * jp], f.x, a00);
          a01 = fmaf(w0[2 * jp + 1], f.y, a01);
          a10 = fmaf(w1[2 * jp], f.x, a10);
          a11 = fmaf(w1[2 * jp + 1], f.y, a11);
        }
        r0 = n0; r1 = n1;
      }
      float v0 = a00 + a01, v1 = a10 + a11;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        v0 += __shfl_xor_sync(0xffffffffu, v0, o);
        v1 += __shfl_xor_sync(0xffffffffu, v1, o);
      }
      if (lane == 0) {
        const float y0 = v0 * __half2float(*reinterpret_cast<const __half*>(&scales[row0])) * zs;
        const float y1 = v1 * __half2float(*reinterpret_cast<const __half*>(&scales[row1])) * zs;
        const unsigned long long p0 = vf_tail::entry_pack(vf_tail::f32_key(y0), (uint32_t)row0);
        const unsigned long long p1 = vf_tail::entry_pack(vf_tail::f32_key(y1), (uint32_t)row1);
        if (p0 > best) best = p0;
        if (p1 > best) best = p1;
      }
    } else {
      const int row = extra_ids[idx];
      const uint8_t* cw = codes + (size_t)row * rowbytes;
      float a0 = 0.f, a1 = 0.f;
      for (int base = 0; base < K; base += 512) {
        float w[16];
        LM6::decode16(cw, base, lane, tab, w);
        const __half2* xp = reinterpret_cast<const __half2*>(sxh + base);
#pragma unroll
        for (int jp = 0; jp < 8; ++jp) {
          const float2 f = __half22float2(xp[jp * 32 + lane]);
          a0 = fmaf(w[2 * jp], f.x, a0);
          a1 = fmaf(w[2 * jp + 1], f.y, a1);
        }
      }
      float v = a0 + a1;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      if (lane == 0) {
        const float y = v * __half2float(*reinterpret_cast<const __half*>(&scales[row])) * zs;
        const unsigned long long p = vf_tail::entry_pack(vf_tail::f32_key(y), (uint32_t)row);
        if (p > best) best = p;
      }
    }
  }
  if (lane == 0) sbest[wid] = best;
  __syncthreads();
  if (wid == 0) {
    unsigned long long m = (lane < 16) ? sbest[lane] : 0ull;
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) {
      const unsigned long long q = __shfl_xor_sync(0xffffffffu, m, o);
      if (q > m) m = q;
    }
    if (lane == 0) block_best[blockIdx.x] = m;
  }
}

__global__ void __launch_bounds__(256)
mtp_argmax_reduce_n_kernel(const unsigned long long* __restrict__ best, int n, int* __restrict__ out) {
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  unsigned long long m = (tid < n) ? best[tid] : 0ull;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const unsigned long long q = __shfl_xor_sync(0xffffffffu, m, o);
    if (q > m) m = q;
  }
  __shared__ unsigned long long red[8];
  if (lane == 0) red[wid] = m;
  __syncthreads();
  if (wid == 0) {
    m = (lane < 8) ? red[lane] : 0ull;
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) {
      const unsigned long long q = __shfl_xor_sync(0xffffffffu, m, o);
      if (q > m) m = q;
    }
    if (lane == 0) out[0] = (int)(0xFFFFFFFFu - (uint32_t)m);
  }
}

// The router's product for one row: 4 outputs a block, 64 threads an output.
__global__ void __launch_bounds__(256) mtp_route_row_kernel(const uint16_t* __restrict__ x, const uint16_t* __restrict__ W, float* __restrict__ y, int N, int K) {
  __shared__ float part[8];
  const int tid = threadIdx.x, o = blockIdx.x * 4 + (tid >> 6);
  float a = 0.f;
  if (o < N) { const uint16_t* w = W + (size_t)o * K; for (int k = tid & 63; k < K; k += 64) a = fmaf(vf_bf16_to_f32(x[k]), vf_bf16_to_f32(w[k]), a); }
#pragma unroll
  for (int off = 16; off; off >>= 1) a += __shfl_xor_sync(0xffffffffu, a, off);
  if ((tid & 31) == 0) part[tid >> 5] = a;
  __syncthreads();
  if ((tid & 63) == 0 && o < N) y[o] = part[tid >> 5] + part[(tid >> 5) + 1];
}

struct MtpHead {
  int dev = 0, max_B = 8, capacity = 16384, max_width = 3, cap_cols = 16388;
  std::vector<void*> owned;
  VfEmbedTable embed;
  DenseWeight out_w{};
  VfRot out_rot{}, lin_rot{}, wq_rot{}, wo_rot{}, sh1_rot{}, sh2_rot{};
  DenseWeight lin_w{}, wq_w{}, wo_w{}, sh1_w{}, sh2_w{};
  const uint16_t *norm_e = nullptr, *norm_h = nullptr, *mtp_norm_w = nullptr;
  const uint16_t *attn_norm = nullptr, *ffn_norm = nullptr, *shortcut_norm = nullptr, *routed_norm = nullptr;
  const uint16_t *wk = nullptr, *wv = nullptr, *iwk = nullptr, *iwq = nullptr, *iww = nullptr;
  const uint16_t *kn_w = nullptr, *kn_b = nullptr, *qn_w = nullptr, *qn_b = nullptr, *gate = nullptr;
  const float* router_bias = nullptr;
  HalfMatrix down_h{}, up_h{};
  const uint16_t* lm6_table = nullptr;
  const uint16_t* rtr_table = nullptr;
  const uint32_t* pair_table = nullptr;
  ExpertLayerT expert_layer;
  ExpertTable<NEXP> extable;
  Tables tables{};
  Work exp_work{};
  int exp_max_slots = 0;
  uint16_t *store_k = nullptr, *store_v = nullptr, *store_ik = nullptr;
  uint16_t **k_ptrs_dev = nullptr, **v_ptrs_dev = nullptr, **ik_ptrs_dev = nullptr;
  MtpAttnCtx* attn_ctx[9]{};
  MtpAttnPacked wq_pack{}, wo_pack{};
  // Sparse-attention experiment switches (0 = exact indexer topk every depth, 1 = score at depth 1 and
  // reuse its ids at depths 2..3, 2 = use forced_ids_dev per depth: layout [W?][B][TOPK], stride B*TOPK).
  int sparse_arm = 1;  // arm b (depth-1 selection reused at depths 2..3) is the default; 0 = exact
  int *sel_scratch = nullptr, *forced_ids_dev = nullptr;

  // workspace
  int max_rows = 2048;
  int* tok_san = nullptr;
  uint16_t *h_san = nullptr, *emb = nullptr, *enorm = nullptr, *hnorm = nullptr, *pairbuf = nullptr;
  uint16_t *x_all = nullptr, *xn_all = nullptr, *k_all = nullptr, *v_all = nullptr;
  uint16_t *ik_raw = nullptr, *ik_ln = nullptr, *ik_rd = nullptr, *emb_d = nullptr, *xq = nullptr;
  __half* zbig = nullptr;
  float* rsbig = nullptr;
  int *colq = nullptr, *col_extra = nullptr, *counts_q = nullptr, *cur_tok = nullptr, *ids_topk = nullptr;
  float* scores = nullptr;
  uint16_t *xqbuf = nullptr, *xnqbuf = nullptr, *shortcut = nullptr, *xa = nullptr, *xfn = nullptr;
  uint16_t *q_bf = nullptr, *iq_in = nullptr, *iwq_bf = nullptr, *w_bf = nullptr, *att_bf = nullptr;
  float *iq_f = nullptr, *w_f = nullptr, *route_logits = nullptr, *exp_weights = nullptr;
  uint16_t *exp_ids = nullptr, *latent = nullptr, *latent_sum = nullptr, *latent_norm = nullptr;
  uint16_t *routed = nullptr, *shared_pre = nullptr, *shared_act = nullptr, *shared_out_bf16 = nullptr;
  uint16_t *h_out = nullptr, *h_prev = nullptr;
  __half* zhalf = nullptr; float* zscale = nullptr;
  uint16_t *x_extra = nullptr, *xn_extra = nullptr, *emb_tmp = nullptr;
  float* head_logits = nullptr; char* head_scratch = nullptr; size_t head_scratch_bytes = 0;
  unsigned long long* argmax_pack = nullptr;
  unsigned long long* argmax_best = nullptr;
  uint16_t *xq_out = nullptr, *attn_out = nullptr;
  static constexpr int VOCAB_CORE = 65536, EXTRA_CAP = 32768;
  bool vocab_shortlist = false;
  int* vocab_extra_dev = nullptr;
  int* vocab_extra_pin = nullptr;
  std::vector<uint64_t> vocab_seen;
  int vocab_extra_n = 0, vocab_extra_uploaded = 0;
  bool vocab_extra_overflow = false;

  void* alloc(size_t n) {
    void* p = nullptr;
    cudaSetDevice(dev);
    MT_CK(cudaMalloc(&p, n < 16 ? 16 : n));
    owned.push_back(p);
    return p;
  }
  uint16_t* load_raw_u16(const std::string& path, size_t bytes) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) { fprintf(stderr, "mtp: cannot open %s\n", path.c_str()); exit(2); }
    std::vector<uint8_t> h(bytes);
    if (fread(h.data(), 1, bytes, f) != bytes) { fprintf(stderr, "mtp: short read %s\n", path.c_str()); exit(2); }
    fclose(f);
    uint16_t* p = (uint16_t*)alloc(bytes);
    MT_CK(cudaMemcpy(p, h.data(), bytes, cudaMemcpyHostToDevice));
    return p;
  }
  uint8_t* load_codes(const std::string& path, size_t bytes) {
    return (uint8_t*)load_raw_u16(path, bytes);
  }
  uint16_t* load_scales(const std::string& path, size_t rows) {
    return load_raw_u16(path, rows * 2);
  }
  void make_rot(const std::string& rname, int width, uint32_t seed, int block, VfRot& rot) {
    (void)rname; (void)block;
    Factors F = make_factors(width);
    std::mt19937 r(seed);
    std::vector<int8_t> s(width);
    for (int i = 0; i < width; ++i) { uint32_t hi = r(); r(); s[i] = ((hi >> 20) & 1) ? 1 : -1; }
    int8_t* ds = (int8_t*)alloc(width);
    MT_CK(cudaMemcpy(ds, s.data(), width, cudaMemcpyHostToDevice));
    rot.signs = ds; rot.H = F.H; rot.P = F.P; rot.p_pow2 = F.p_pow2;
    if (!F.p_pow2) {
      int8_t* db = (int8_t*)alloc(F.B.size());
      MT_CK(cudaMemcpy(db, F.B.data(), F.B.size(), cudaMemcpyHostToDevice));
      rot.paleyB = db;
    } else rot.paleyB = nullptr;
  }

  bool init(const std::string& wdir, const std::string& experts_path, const std::string& embed_path,
            int device, int Bmax, int cap, int Wmax,
            const DenseWeight* shared_out = nullptr, const VfRot* shared_out_rot = nullptr,
            const uint16_t* shared_table = nullptr) {
    dev = device; max_B = Bmax; capacity = cap; max_width = Wmax; cap_cols = capacity + max_width + 1;
    cudaSetDevice(dev);
    auto wp = wdir + "/";
    // parse meta.txt
    struct MM { std::string name, rate; int rows=0, cols=0; long seed=0; int block=0; };
    std::vector<MM> mats;
    {
      std::ifstream f(wp + "meta.txt");
      std::string line;
      while (std::getline(f, line)) {
        if (line.rfind("matrix\t", 0) != 0) continue;
        std::stringstream ss(line);
        std::string tag, name, rate; int rows, cols, block; long seed;
        char tab;
        ss >> tag; ss.ignore(1);  // tab
        // parse by tabs simply
        std::vector<std::string> tok; std::string cur;
        for (char c : line) { if (c == '\t') { tok.push_back(cur); cur.clear(); } else cur += c; }
        tok.push_back(cur);
        if (tok.size() < 7) continue;
        MM m; m.name = tok[1]; m.rows = std::stoi(tok[2]); m.cols = std::stoi(tok[3]); m.rate = tok[4];
        m.seed = std::stol(tok[5]); m.block = std::stoi(tok[6]);
        mats.push_back(m);
      }
    }
    auto find_mat = [&](const std::string& n) -> const MM& {
      for (auto& m : mats) if (m.name == n) return m;
      fprintf(stderr, "mtp: matrix %s not in meta.txt\n", n.c_str()); exit(2);
    };
    // lm6 table: prep wrote lm6.f32 (64); convert to fp16 u16
    {
      std::vector<float> t(64);
      FILE* f = fopen((wp + "lm6.f32").c_str(), "rb");
      if (!f || fread(t.data(), 4, 64, f) != 64) { fprintf(stderr, "mtp: lm6.f32\n"); exit(2); }
      fclose(f);
      std::vector<uint16_t> h(64);
      for (int i = 0; i < 64; ++i) { __half x = __float2half_rn(t[i]); memcpy(&h[i], &x, 2); }
      lm6_table = (uint16_t*)alloc(128);
      MT_CK(cudaMemcpy((void*)lm6_table, h.data(), 128, cudaMemcpyHostToDevice));
    }
    // expert rtr2 fp16 table and pair table
    {
      std::string rp = wp + "rtr2_f16.u16";
      FILE* f = fopen(rp.c_str(), "rb");
      if (!f) { fprintf(stderr, "mtp: missing %s\n", rp.c_str()); exit(2); }
      std::vector<uint16_t> t(4096);
      if (fread(t.data(), 2, 4096, f) != 4096) { fprintf(stderr, "mtp: short rtr2_f16\n"); exit(2); }
      fclose(f);
      rtr_table = (uint16_t*)alloc(4096 * 2);
      MT_CK(cudaMemcpy((void*)rtr_table, t.data(), 4096 * 2, cudaMemcpyHostToDevice));
      std::vector<uint32_t> q(16384);
      for (int k = 0; k < 16384; ++k) q[k] = t[k >> 2] | (uint32_t(t[k & 4095]) << 16);
      pair_table = (const uint32_t*)alloc(16384 * 4);
      MT_CK(cudaMemcpy((void*)pair_table, q.data(), 16384 * 4, cudaMemcpyHostToDevice));
      tables = Tables{rtr_table, pair_table, nullptr};
    }
    auto load_dense = [&](const std::string& name, Mat& M) {
      const MM& mm = find_mat(name);
      if (mm.rate != "lm6") { fprintf(stderr, "mtp: %s rate %s not lm6\n", name.c_str(), mm.rate.c_str()); exit(2); }
      int rows = mm.rows, cols = mm.cols;
      int rowbytes = cols * 6 / 8;
      M.rows = rows; M.cols = cols;
      M.w.codes = load_codes(wp + name + ".codes", (size_t)rows * rowbytes);
      M.w.scales = load_scales(wp + name + ".scales", rows);
      M.w.table16 = lm6_table; M.w.rows = rows; M.w.cols = cols; M.w.rate = 6;
      make_rot(name, cols, (uint32_t)mm.seed, mm.block, M.rot);
    };
    Mat m_lin, m_wq, m_wo, m_sh1, m_sh2, m_out;
    load_dense("mtp_linear.weight", m_lin);
    load_dense("mtp_layers.0.attention.wq.weight", m_wq);
    load_dense("mtp_layers.0.attention.wo.weight", m_wo);
    load_dense("mtp_layers.0.shared_experts.w1.weight", m_sh1);
    load_dense("mtp_layers.0.shared_experts.w2.weight", m_sh2);
    lin_w = m_lin.w; lin_rot = m_lin.rot;
    wq_w = m_wq.w; wq_rot = m_wq.rot;
    wo_w = m_wo.w; wo_rot = m_wo.rot;
    sh1_w = m_sh1.w; sh1_rot = m_sh1.rot;
    sh2_w = m_sh2.w; sh2_rot = m_sh2.rot;
    if (shared_out || shared_out_rot) {
      if (!shared_out || !shared_out_rot) {
        fprintf(stderr, "mtp: shared_out and shared_out_rot must both be provided\n"); return false;
      }
      if (shared_out->rows != VOCAB || shared_out->cols != D || shared_out->rate != 6 ||
          !shared_out->codes || !shared_out->scales || !shared_out->table16 || !shared_out_rot->signs) {
        fprintf(stderr, "mtp: shared output head shape/format mismatch (want %d x %d lm6)\n", VOCAB, D); return false;
      }
      out_w = *shared_out;
      out_rot = *shared_out_rot;
    } else {
      load_dense("output.weight", m_out);
      out_w = m_out.w; out_rot = m_out.rot;
    }

    // plain tensors
    auto load_u16 = [&](const std::string& n, size_t bytes) { return load_raw_u16(wp + n + ".raw", bytes); };
    norm_e = load_u16("mtp_norm_e.weight", D * 2);
    norm_h = load_u16("mtp_norm_h.weight", D * 2);
    mtp_norm_w = load_u16("mtp_norm.weight", D * 2);
    attn_norm = load_u16("mtp_layers.0.attention_norm.weight", D * 2);
    ffn_norm = load_u16("mtp_layers.0.ffn_norm.weight", D * 2);
    shortcut_norm = load_u16("mtp_layers.0.shortcut_moe_pre_norm.weight", D * 2);
    routed_norm = load_u16("mtp_layers.0.routed_expert_norm.weight", LAT * 2);
    wk = load_u16("mtp_layers.0.attention.wk.weight", HDIM * D * 2);
    wv = load_u16("mtp_layers.0.attention.wv.weight", HDIM * D * 2);
    iwk = load_u16("mtp_layers.0.attention.indexer.wk.weight", ID * D * 2);
    iwq = load_u16("mtp_layers.0.attention.indexer.wq_b.weight", (IH * ID) * D * 2);
    iww = load_u16("mtp_layers.0.attention.indexer.weights_proj.weight", IH * D * 2);
    kn_w = load_u16("mtp_layers.0.attention.indexer.k_norm.weight", ID * 2);
    kn_b = load_u16("mtp_layers.0.attention.indexer.k_norm.bias", ID * 2);
    qn_w = load_u16("mtp_layers.0.attention.indexer.q_input_norm.weight", D * 2);
    qn_b = load_u16("mtp_layers.0.attention.indexer.q_input_norm.bias", D * 2);
    gate = load_u16("mtp_layers.0.gate.weight", NEXP * D * 2);
    {
      uint16_t* rb = load_u16("mtp_layers.0.router_biases", NEXP * 4);
      router_bias = reinterpret_cast<const float*>(rb);
    }
    // down/up BF16 -> HalfMatrix via half_rows
    auto load_half = [&](const std::string& n, int rows, int cols, HalfMatrix& hm) {
      std::string path = wp + n + ".raw";
      FILE* f = fopen(path.c_str(), "rb");
      if (!f) { fprintf(stderr, "mtp: %s\n", path.c_str()); exit(2); }
      std::vector<u16> bf((size_t)rows * cols);
      if (fread(bf.data(), 2, bf.size(), f) != bf.size()) { fprintf(stderr, "mtp: short %s\n", path.c_str()); exit(2); }
      fclose(f);
      std::vector<u16> h; std::vector<float> sc;
      size_t lost = half_rows(bf.data(), rows, cols, h, sc);
      if (lost) { fprintf(stderr, "mtp: %s had %zu inexact half rows\n", n.c_str(), lost); exit(2); }
      uint16_t* dh = (uint16_t*)alloc(h.size() * 2);
      float* dsc = (float*)alloc(sc.size() * 4);
      MT_CK(cudaMemcpy(dh, h.data(), h.size() * 2, cudaMemcpyHostToDevice));
      MT_CK(cudaMemcpy(dsc, sc.data(), sc.size() * 4, cudaMemcpyHostToDevice));
      hm.w = reinterpret_cast<const __half*>(dh); hm.scale = dsc; hm.rows = rows; hm.cols = cols;
    };
    load_half("mtp_layers.0.routed_expert_down_proj.weight", LAT, D, down_h);
    load_half("mtp_layers.0.routed_expert_up_proj.weight", D, LAT, up_h);

    // expert records retiled from checkpoint record format
    {
      FILE* f = fopen(experts_path.c_str(), "rb");
      if (!f) { fprintf(stderr, "mtp: open experts %s\n", experts_path.c_str()); exit(2); }
      std::vector<uint8_t> src((size_t)NEXP * EXPERT_REC), dst((size_t)NEXP * EXPERT_REC);
      if (fread(src.data(), 1, src.size(), f) != src.size()) { fprintf(stderr, "mtp: short experts\n"); exit(2); }
      fclose(f);
      int nt = 16;
      std::vector<std::thread> th;
      for (int t = 0; t < nt; ++t) th.emplace_back([&, t] {
        for (int e = t; e < NEXP; e += nt)
          pack_record<RATE, LAT, HID>(src.data() + (size_t)e * EXPERT_REC, dst.data() + (size_t)e * EXPERT_REC);
      });
      for (auto& x : th) x.join();
      uint8_t* dexp = (uint8_t*)alloc(dst.size());
      MT_CK(cudaMemcpy(dexp, dst.data(), dst.size(), cudaMemcpyHostToDevice));
      void* devp = nullptr;
      MT_CK(cudaMalloc(&devp, NEXP * sizeof(uint8_t*)));
      owned.push_back(devp);
      extable.dev = reinterpret_cast<const uint8_t**>(devp);
      std::vector<const uint8_t*> ptrs(NEXP);
      for (int e = 0; e < NEXP; ++e) ptrs[e] = dexp + (size_t)e * EXPERT_REC;
      extable.set_all(ptrs, 0);
    }
    // embedding table (host pinned copy, 1.5 GiB host; not on GPU). A non-null shared_table
    // is the engine's pinned BF16 [VOCAB, D] host table (mapped/readable from card 1); the head
    // fills its own VfEmbedTable metadata, opens no file, and ensure() allocates only d_ids.
    if (shared_table) {
      embed.vocab = VOCAB; embed.dim = D; embed.mode = 1;
      embed.d_table = shared_table; embed.zero_copy = true; embed.pinned_copy = true;
      if (!embed.ensure(max_rows)) { fprintf(stderr, "mtp: shared embed ensure: %s\n", embed.error.c_str()); exit(2); }
    } else {
      if (!embed.open(embed_path, VOCAB, D, 1)) { fprintf(stderr, "mtp: embed: %s\n", embed.error.c_str()); exit(2); }
      if (!embed.ensure(max_rows)) { fprintf(stderr, "mtp: embed ensure: %s\n", embed.error.c_str()); exit(2); }
    }

    // expert work buffers and setup
    exp_max_slots = slots_max(max_B, ETOPK, NEXP);
    {
      exp_work.xr = (u16*)alloc((size_t)max_B * LAT * 2);
      exp_work.xs = (u16*)alloc((size_t)exp_max_slots * LAT * 2);
      exp_work.hidden = (u16*)alloc((size_t)exp_max_slots * HID * 2);
      exp_work.y = (u16*)alloc((size_t)exp_max_slots * LAT * 2);
      exp_work.hist = (int*)alloc(NEXP * 4);
      exp_work.cursor = (int*)alloc(NEXP * 4);
      exp_work.order = (int*)alloc((size_t)exp_max_slots * 4);
      exp_work.where = (int*)alloc((size_t)max_B * ETOPK * 4);
      exp_work.jobs = (Job*)alloc((size_t)(exp_max_slots / 8 + NEXP) * sizeof(Job));
      exp_work.plan = (Plan*)alloc(sizeof(Plan));
      exp_work.sign4096 = (u32*)alloc(128 * 4);
    }
    rotation_setup(exp_work.sign4096);
    ExpertLayerT::setup(0, CLAMP);
    MT_CK(cudaDeviceSynchronize());

    // store: separate BF16 K, V, index-key arrays per conversation slot, plus device pointer tables
    auto& pool=m5::kv_cards[dev];
    auto kv_array=[&](size_t width){
      const size_t stride=size_t(cap_cols)*width*2;
      char* base=pool.reserve(dev,max_B*stride);
      for(int i=0;i<max_B;i++)pool.span(i,base+i*stride,stride,width*2);
      return reinterpret_cast<uint16_t*>(base);
    };
    store_k=kv_array(HDIM); store_v=kv_array(HDIM); store_ik=kv_array(ID);
    pool.resize(0,vfkv::quantum); // one lane for the draft head warmup
    k_ptrs_dev = (uint16_t**)alloc((size_t)max_B * sizeof(uint16_t*));
    v_ptrs_dev = (uint16_t**)alloc((size_t)max_B * sizeof(uint16_t*));
    ik_ptrs_dev = (uint16_t**)alloc((size_t)max_B * sizeof(uint16_t*));
    {
      std::vector<uint16_t*> hp(max_B);
      for (int i = 0; i < max_B; ++i) { hp[i] = store_k + (size_t)i * cap_cols * HDIM; }
      MT_CK(cudaMemcpy(k_ptrs_dev, hp.data(), (size_t)max_B * 8, cudaMemcpyHostToDevice));
      for (int i = 0; i < max_B; ++i) { hp[i] = store_v + (size_t)i * cap_cols * HDIM; }
      MT_CK(cudaMemcpy(v_ptrs_dev, hp.data(), (size_t)max_B * 8, cudaMemcpyHostToDevice));
      for (int i = 0; i < max_B; ++i) { hp[i] = store_ik + (size_t)i * cap_cols * ID; }
      MT_CK(cudaMemcpy(ik_ptrs_dev, hp.data(), (size_t)max_B * 8, cudaMemcpyHostToDevice));
    }
    wq_pack = MtpAttnPacked{wq_w.codes, wq_w.scales, wq_w.table16, wq_w.rows, wq_w.cols, wq_w.rate,
                            wq_rot.signs, wq_rot.paleyB, wq_rot.H, wq_rot.P, wq_rot.p_pow2 ? 1 : 0};
    wo_pack = MtpAttnPacked{wo_w.codes, wo_w.scales, wo_w.table16, wo_w.rows, wo_w.cols, wo_w.rate,
                            wo_rot.signs, wo_rot.paleyB, wo_rot.H, wo_rot.P, wo_rot.p_pow2 ? 1 : 0};
    for (int b = 1; b <= max_B; ++b) {
      attn_ctx[b] = mtp_attn_create(b, cap_cols);
      if (!attn_ctx[b]) { fprintf(stderr, "mtp: attn workspace create failed B=%d\n", b); exit(2); }
    }

    // workspace
    max_rows = 2048;
    if ((size_t)max_B * (max_width + 1) > (size_t)max_rows) max_rows = max_B * (max_width + 1);
    tok_san = (int*)alloc((size_t)max_rows * 4);
    h_san = (u16*)alloc((size_t)max_rows * D * 2);
    emb = (u16*)alloc((size_t)max_rows * D * 2);
    enorm = (u16*)alloc((size_t)max_rows * D * 2);
    hnorm = (u16*)alloc((size_t)max_rows * D * 2);
    pairbuf = (u16*)alloc((size_t)max_rows * 2 * D * 2);
    x_all = (u16*)alloc((size_t)max_rows * D * 2);
    xn_all = (u16*)alloc((size_t)max_rows * D * 2);
    k_all = (u16*)alloc((size_t)max_rows * HDIM * 2);
    v_all = (u16*)alloc((size_t)max_rows * HDIM * 2);
    ik_raw = (u16*)alloc((size_t)max_rows * ID * 2);
    ik_ln = (u16*)alloc((size_t)max_rows * ID * 2);
    ik_rd = (u16*)alloc((size_t)max_rows * ID * 2);
    emb_d = (u16*)alloc((size_t)max_B * D * 2);
    xq = (u16*)alloc((size_t)max_B * D * 2);
    zbig = (__half*)alloc((size_t)max_rows * 6144 * 2);
    rsbig = (float*)alloc((size_t)max_rows * 4);
    colq = (int*)alloc(max_B * 4);
    col_extra = (int*)alloc(max_B * 4);
    counts_q = (int*)alloc(max_B * 4);
    cur_tok = (int*)alloc(max_B * 4);
    ids_topk = (int*)alloc((size_t)max_B * TOPK * 4);
    scores = (float*)alloc((size_t)max_B * cap_cols * 4);
    xqbuf = (u16*)alloc((size_t)max_B * D * 2);
    xnqbuf = (u16*)alloc((size_t)max_B * D * 2);
    shortcut = (u16*)alloc((size_t)max_B * D * 2);
    xa = (u16*)alloc((size_t)max_B * D * 2);
    xfn = (u16*)alloc((size_t)max_B * D * 2);
    q_bf = (u16*)alloc((size_t)max_B * HEADS * HDIM * 2);
    iq_in = (u16*)alloc((size_t)max_B * D * 2);
    iwq_bf = (u16*)alloc((size_t)max_B * IH * ID * 2);
    w_bf = (u16*)alloc((size_t)max_B * IH * 2);
    att_bf = (u16*)alloc((size_t)max_B * HEADS * HDIM * 2);
    iq_f = (float*)alloc((size_t)max_B * IH * ID * 4);
    w_f = (float*)alloc((size_t)max_B * IH * 4);
    route_logits = (float*)alloc((size_t)max_B * NEXP * 4);
    exp_weights = (float*)alloc((size_t)max_B * ETOPK * 4);
    exp_ids = (u16*)alloc((size_t)max_B * ETOPK * 2);
    latent = (u16*)alloc((size_t)max_B * LAT * 2);
    latent_sum = (u16*)alloc((size_t)max_B * LAT * 2);
    latent_norm = (u16*)alloc((size_t)max_B * LAT * 2);
    routed = (u16*)alloc((size_t)max_B * D * 2);
    shared_pre = (u16*)alloc((size_t)max_B * HID * 2);
    shared_act = (u16*)alloc((size_t)max_B * HID * 2);
    shared_out_bf16 = (u16*)alloc((size_t)max_B * D * 2);
    h_out = (u16*)alloc((size_t)max_B * D * 2);
    h_prev = (u16*)alloc((size_t)max_B * D * 2);
    zhalf = (__half*)alloc((size_t)max_B * D * 2);
    zscale = (float*)alloc(max_B * 4);
    x_extra = (u16*)alloc((size_t)max_B * D * 2);
    xn_extra = (u16*)alloc((size_t)max_B * D * 2);
    emb_tmp = (u16*)alloc((size_t)max_B * D * 2);
    head_logits = (float*)alloc((size_t)max_B * VOCAB * 4);
    head_scratch_bytes = vf_tail::vf_head_scratch_bytes(max_B, D);
    head_scratch = (char*)alloc(head_scratch_bytes);
    argmax_pack = (unsigned long long*)alloc(max_B * 8);
    argmax_best = (unsigned long long*)alloc((size_t)max_B * 1024 * 8);
    sel_scratch = (int*)alloc((size_t)max_B * TOPK * 4);
    forced_ids_dev = (int*)alloc((size_t)max_B * max_width * TOPK * 4);
    xq_out = (u16*)alloc((size_t)max_B * D * 2);
    attn_out = (u16*)alloc((size_t)max_B * D * 2);
    vocab_extra_dev = (int*)alloc((size_t)EXTRA_CAP * sizeof(int));
    MT_CK(cudaHostAlloc((void**)&vocab_extra_pin, (size_t)EXTRA_CAP * sizeof(int), cudaHostAllocDefault));
    vocab_seen.assign((VOCAB + 63) / 64, 0ull);
    vocab_extra_n = 0; vocab_extra_uploaded = 0; vocab_extra_overflow = false;
    return true;
  }

  ~MtpHead() {
    cudaSetDevice(dev);
    embed.close();
    for (int b = 1; b <= max_B; ++b) if (attn_ctx[b]) mtp_attn_destroy(attn_ctx[b]);
    if (vocab_extra_pin) { cudaFreeHost(vocab_extra_pin); vocab_extra_pin = nullptr; }
    for (auto* p : owned) cudaFree(p);
  }
  void note_tokens(const int* ids, int n) {
    if (!vocab_shortlist || vocab_extra_overflow || !ids || n <= 0) return;
    for (int i = 0; i < n; ++i) {
      const int id = ids[i];
      if (id >= VOCAB_CORE && id < VOCAB) {
        const size_t w = (size_t)id >> 6;
        const uint64_t bit = 1ull << (id & 63);
        if (!(vocab_seen[w] & bit)) {
          if (vocab_extra_n >= EXTRA_CAP) { vocab_extra_overflow = true; return; }
          vocab_seen[w] |= bit;
          vocab_extra_pin[vocab_extra_n++] = id;
        }
      }
    }
  }
  void sync_vocab_extra(cudaStream_t st) {
    if (!vocab_shortlist || vocab_extra_overflow) return;
    if (vocab_extra_n > vocab_extra_uploaded) {
      const int delta = vocab_extra_n - vocab_extra_uploaded;
      MT_CK(cudaMemcpyAsync(vocab_extra_dev + vocab_extra_uploaded, vocab_extra_pin + vocab_extra_uploaded,
                            (size_t)delta * sizeof(int), cudaMemcpyHostToDevice, st));
      vocab_extra_uploaded = vocab_extra_n;
    }
  }

  void dense_proj(const DenseWeight& W, const VfRot& rot, const u16* x, int M,
                  uint16_t* out, bool out_f32, cudaStream_t st) {
    if (M <= 0) return;
    if (M <= 8 && !vf_dense_decode_fits(W, M)) {
      // e.g. mtp_linear cols=6144: rows*cols*2 > 90 KiB; do groups of 4.
      // out is uint16_t* for BF16 but points at floats when out_f32 is true.
      for (int i = 0; i < M; i += 4) {
        const int m = std::min(4, M - i);
        char* dst = (char*)out + (size_t)i * W.rows * (out_f32 ? 4u : 2u);
        vf_dense_proj(W, rot, x + (size_t)i * W.cols, m, zbig, rsbig, dst, out_f32, st);
      }
    } else {
      vf_dense_proj(W, rot, x, M, zbig, rsbig, out, out_f32, st);
    }
  }

  void pair_x(int rows, const u16* emb_rows, const u16* hidden_rows, u16* xout, cudaStream_t st) {
    vf_rms_norm(emb_rows, norm_e, enorm, rows, D, EPS_NORM, st);
    vf_rms_norm(hidden_rows, norm_h, hnorm, rows, D, EPS_NORM, st);
    const int blocks = (int)std::min<size_t>((((size_t)rows * 2 * D + 255) / 256), 4096);
    mtp_concat2_kernel<<<blocks, 256, 0, st>>>(enorm, hnorm, pairbuf, rows, D);
    dense_proj(lin_w, lin_rot, pairbuf, rows, xout, false, st);
  }

  // x_rows [rows,D] -> xn_out [rows,D], append K/V/IK at store columns (T-row layout with explicit column/count).
  void project_store_dense(int B, int T, int first, const u16* x_rows, const int* column,
                           const int* count, bool fill_all, cudaStream_t st) {
    const int rows = B * T;
    vf_rms_norm(x_rows, attn_norm, xn_all, rows, D, EPS_NORM, st);
    vf_bf16_linear(xn_all, wk, k_all, rows, HDIM, D, st);
    vf_bf16_linear(xn_all, wv, v_all, rows, HDIM, D, st);
    vf_bf16_linear(xn_all, iwk, ik_raw, rows, ID, D, st);
    mtp_ln_bias_kernel<<<rows, 256, 0, st>>>(ik_raw, kn_w, kn_b, ik_ln, rows, ID, EPS_INDEX);
    dim3 g(rows, 1);
    mtp_fp8_round128_kernel<<<g, 128, 0, st>>>(ik_ln, ik_rd, nullptr, rows, ID);
    mtp_store_kv_kernel<<<rows, 256, 0, st>>>(k_all, v_all, ik_rd, store_k, store_v, store_ik,
                                              first, B, T, column, count, cap_cols, fill_all ? 0 : 1);
  }

  // Explicit B rows at device cols[b] (used only for extra draft rows if dsa step did not write them).
  void store_explicit(int B, int first, const u16* K, const u16* V, const u16* IK,
                      const int* cols_dev, cudaStream_t st) {
    mtp_store_kv_kernel<<<B, 256, 0, st>>>(K, V, IK, store_k, store_v, store_ik,
                                           first, B, 1, cols_dev, nullptr, cap_cols, 2);
  }

  // Attention + FFN + final norm + head argmax for B query rows (one per conversation).
  // forced_ids != nullptr skips indexer score/select and attends over those ids; selected_out
  // receives the exact selected ids when non-null.
  void layer_query(int B, int first, const u16* x_q, const u16* xn_q, const int* cols_q,
                   uint16_t* h_out_buf, int* tok_out, cudaStream_t st,
                   const int* forced_ids = nullptr, int* selected_out = nullptr,
                   bool need_logits = true) {
    // DSA with BF16 K/V and indexer: m5-dsa2's frozen dsa_decode_step_bf16 (also appends this row's K/V/IK at cols_q)
    int arc = 0;
    if (forced_ids || selected_out) {
      arc = mtp_attn_step_mode(attn_ctx[B], xn_q, wk, wv, iwk, iwq, iww, qn_w, qn_b, kn_w, kn_b,
                      wq_pack, wo_pack, ik_ptrs_dev + first, k_ptrs_dev + first, v_ptrs_dev + first,
                      cols_q, counts_q, forced_ids, selected_out, attn_out, st);
    } else {
      arc = mtp_attn_step(attn_ctx[B], xn_q, wk, wv, iwk, iwq, iww, qn_w, qn_b, kn_w, kn_b,
                      wq_pack, wo_pack, ik_ptrs_dev + first, k_ptrs_dev + first, v_ptrs_dev + first,
                      cols_q, counts_q, attn_out, st);
    }
    if (arc != 0) {
      fprintf(stderr, "mtp_attn_step failed\n"); exit(2);
    }
    // fused: xa=x+attn, shortcut=rms(x), xfn=rms(xa), half copy of shortcut for the down projection
    mtp_post_attn_kernel<<<B, 256, (size_t)2 * D * 2, st>>>(x_q, attn_out, shortcut_norm, ffn_norm,
        xa, shortcut, xfn, zhalf, zscale, B, D, EPS_NORM);
    // router
    if (B == 1) mtp_route_row_kernel<<<(NEXP + 3) / 4, 256, 0, st>>>(shortcut, gate, route_logits, NEXP, D);
    else float_linear(shortcut, gate, route_logits, B, NEXP, D, st);
    if (B == 1) {
      mtp_route_sched_b1_kernel<NEXP, ETOPK><<<1, 256, 0, st>>>(
          route_logits, router_bias, ROUTED_SCALE, exp_ids, exp_weights,
          exp_work.order, exp_work.where, exp_work.jobs, exp_work.plan);
      mtp_half_row_b1_kernel<<<(down_h.rows + 7) / 8, 256, 0, st>>>(
          zhalf, zscale, down_h.w, down_h.scale, latent, down_h.rows, down_h.cols);
      const u8* const* ep = extable.dev;
      expert_layer.rot1(1, latent, exp_work, st);
      expert_layer.w1_fast(ep, tables, exp_work, st, true);
      expert_layer.rot2(1, exp_work, st);
      expert_layer.w2_fast(ep, tables, exp_work, st, true);
      expert_layer.sum(1, exp_weights, exp_work, latent_sum, st);
      mtp_latent_half_kernel<<<1, 256, (size_t)LAT * 2, st>>>(latent_sum, routed_norm, latent_norm, zhalf, zscale, 1, LAT, EPS_NORM);
      mtp_half_row_b1_kernel<<<(up_h.rows + 7) / 8, 256, 0, st>>>(
          zhalf, zscale, up_h.w, up_h.scale, routed, up_h.rows, up_h.cols);
    } else {
      route_topk<NEXP, ETOPK><<<1, 256, 0, st>>>(route_logits, router_bias, ROUTED_SCALE, exp_ids, exp_weights, B);
      half_linear<OutBf16>(down_h, zhalf, zscale, latent, B, st);
      const u8* const* ep = extable.dev;
      expert_layer.schedule(B, exp_ids, exp_work, st);
      expert_layer.rot1(B, latent, exp_work, st);
      expert_layer.w1(ep, tables, exp_work, st);
      expert_layer.rot2(B, exp_work, st);
      expert_layer.w2(ep, tables, exp_work, st);
      expert_layer.sum(B, exp_weights, exp_work, latent_sum, st);
      mtp_latent_half_kernel<<<B, 256, (size_t)LAT * 2, st>>>(latent_sum, routed_norm, latent_norm, zhalf, zscale, B, LAT, EPS_NORM);
      half_linear<OutBf16>(up_h, zhalf, zscale, routed, B, st);
    }
    // shared expert on ffn_norm(xa) (xfn already computed in the fused post-attention kernel)
    dense_proj(sh1_w, sh1_rot, xfn, B, shared_pre, false, st);
    vf_clamped_relu2(shared_pre, shared_act, (size_t)B * HID, CLAMP, false, st);
    dense_proj(sh2_w, sh2_rot, shared_act, B, shared_out_bf16, false, st);
    // x = xa + bf16(routed + shared); final norm -> draft hidden (fused)
    mtp_final_norm_kernel<<<B, 256, (size_t)D * 2, st>>>(xa, routed, shared_out_bf16, mtp_norm_w, xq_out, h_out_buf, B, D, EPS_NORM);
    // main output head fast product + argmax (fused block-local argmax when B==1 and logits not needed)
    if (B == 1 && !need_logits && out_w.rate == 6 && out_w.cols == D) {
      __half* hz = (__half*)head_scratch;
      float* hzs = (float*)((char*)head_scratch + vf_tail::align256((size_t)D * 2));
      vf_dense_rotate_launch(h_out_buf, hz, hzs, 1, D, out_rot.signs, out_rot.paleyB, out_rot.H, out_rot.P, out_rot.p_pow2, st);
      const bool use_short = vocab_shortlist && !vocab_extra_overflow && out_w.rows > VOCAB_CORE;
      const int n_core = use_short ? VOCAB_CORE : out_w.rows;
      const int n_extra = use_short ? vocab_extra_uploaded : 0;
      mtp_head_argmax_lm6_kernel<<<160, 512, (size_t)D * 2, st>>>(
          hz, hzs, out_w.codes, out_w.scales, out_w.table16, n_core, vocab_extra_dev, n_extra, D, argmax_best);
      mtp_argmax_reduce_n_kernel<<<1, 256, 0, st>>>(argmax_best, 160, tok_out);
    } else {
      if (!vf_tail::vf_head_logits(out_w, out_rot, h_out_buf, B, head_logits, head_scratch, head_scratch_bytes, st)) {
        fprintf(stderr, "mtp: vf_head_logits failed\n"); exit(2);
      }
      mtp_argmax_whole(head_logits, B, VOCAB, argmax_best, tok_out, st);
    }
  }

  // Right after a draft of one conversation: its probability goes to out, which may be pinned host memory. The sums use the scratch of the argmax, which is done by then.
  void chance(float* out, cudaStream_t st) {
    float* part = (float*)argmax_best;
    mtp_chance_group_kernel<<<128, 256, 0, st>>>(head_logits, VOCAB, cur_tok, part);
    mtp_chance_sum_kernel<<<1, 128, 0, st>>>(part, out);
  }

  // Main entry point. All pointers are device pointers for `dev`.
  bool step(int first, int B, int T, int W, const int* tokens, const uint16_t* hidden,
            const int* column, const int* count, int* drafts, cudaStream_t st,
            const int* chosen = nullptr, const std::function<bool(int)>* more = nullptr) {   // more: asked after each draft but the last, w drafts are made then; false ends the chain. Null: all W at once, as ever
    if (B < 1 || B > max_B || first < 0 || first + B > max_B || T < 1 || W < 0 || W > max_width) {
      fprintf(stderr, "mtp step: bad args first=%d B=%d T=%d W=%d\n", first, B, T, W); return false;
    }
    if (W > 0 && !count) {
      fprintf(stderr, "mtp step: null count is only accepted for W==0 prompt fill\n"); return false;
    }
    if (W > 0 && T * B > max_rows) { fprintf(stderr, "mtp step: too many rows\n"); return false; }
    if (T * B > max_rows) { fprintf(stderr, "mtp step: rows > max_rows (%d)\n", T * B); return false; }
    cudaSetDevice(dev);
    const int rows = B * T;
    const bool fill_all = (W == 0);
    mtp_sanitize_kernel<<<rows, 256, 0, st>>>(tokens, hidden, count, B, T, D, fill_all, tok_san, h_san);
    if (!embed.lookup(tok_san, true, rows, 1, emb, D, st)) {
      fprintf(stderr, "mtp embed lookup: %s\n", embed.error.c_str()); return false;
    }
    pair_x(rows, emb, h_san, x_all, st);
    if (W == 0) {
      // prompt fill: K/V/indexer keys only; attention, experts and head skipped
      project_store_dense(B, T, first, x_all, column, count, true, st);
      return true;
    }
    // decode: store K/V/IK for all rows (valid rows matter; padding rows are zero)
    project_store_dense(B, T, first, x_all, column, count, false, st);
    // last valid row of each conversation -> xq, xnq, colq
    mtp_gather_query_kernel<<<B, 256, 0, st>>>(x_all, xn_all, count, column, B, T, xqbuf, xnqbuf, colq);
    // Arm selection: a non-null chosen list selects arm a (main layer-64 selection, shifted);
    // a null list uses sparse_arm (0 = exact, 1 = arm b, the default).
    const bool use_a = (chosen != nullptr);
    const int arm = use_a ? 2 : (sparse_arm == 0 ? 0 : 1);
    if (use_a) mtp_build_forced_shift_kernel<<<dim3(B, W), 256, 0, st>>>(chosen, colq, B, W, forced_ids_dev);
    const bool need_logits = (more != nullptr);
    u16 *h_cur = h_out, *h_nxt = h_prev;
    // draft 1
    if (arm == 2) layer_query(B, first, xqbuf, xnqbuf, colq, h_cur, cur_tok, st, forced_ids_dev, nullptr, need_logits);
    else if (arm == 1) layer_query(B, first, xqbuf, xnqbuf, colq, h_cur, cur_tok, st, nullptr, sel_scratch, need_logits);
    else layer_query(B, first, xqbuf, xnqbuf, colq, h_cur, cur_tok, st, nullptr, nullptr, need_logits);
    mtp_copy_col_kernel<<<1, 64, 0, st>>>(cur_tok, drafts, B, W, 0);
    // drafts 2..W: serial extra applications using draft token/hidden (ping-pong h_cur/h_nxt)
    for (int w = 1; w < W; ++w) {
      if (more && !(*more)(w)) return true;
      if (!embed.lookup(cur_tok, true, B, 1, emb_tmp, D, st)) {
        fprintf(stderr, "mtp embed draft: %s\n", embed.error.c_str()); return false;
      }
      pair_x(B, emb_tmp, h_cur, x_extra, st);
      mtp_make_cols_kernel<<<1, 64, 0, st>>>(column, count, w - 1, B, col_extra);
      vf_rms_norm(x_extra, attn_norm, xn_extra, B, D, EPS_NORM, st);
      if (arm == 2) layer_query(B, first, x_extra, xn_extra, col_extra, h_nxt, cur_tok, st,
                                forced_ids_dev + (size_t)w * B * TOPK, nullptr, need_logits);
      else if (arm == 1) layer_query(B, first, x_extra, xn_extra, col_extra, h_nxt, cur_tok, st, sel_scratch, nullptr, need_logits);
      else layer_query(B, first, x_extra, xn_extra, col_extra, h_nxt, cur_tok, st, nullptr, nullptr, need_logits);
      std::swap(h_cur, h_nxt);
      mtp_copy_col_kernel<<<1, 64, 0, st>>>(cur_tok, drafts, B, W, w);
    }
    return true;
  }

  void move(int from, int to, int columns, cudaStream_t st) {
    if (columns <= 0 || from == to) return;
    if (columns > cap_cols) columns = cap_cols;
    cudaSetDevice(dev);
    const size_t off_from = (size_t)from * cap_cols, off_to = (size_t)to * cap_cols;
    MT_CK(cudaMemcpyAsync(store_k + off_to * HDIM, store_k + off_from * HDIM, (size_t)columns * HDIM * 2, cudaMemcpyDeviceToDevice, st));
    MT_CK(cudaMemcpyAsync(store_v + off_to * HDIM, store_v + off_from * HDIM, (size_t)columns * HDIM * 2, cudaMemcpyDeviceToDevice, st));
    MT_CK(cudaMemcpyAsync(store_ik + off_to * ID, store_ik + off_from * ID, (size_t)columns * ID * 2, cudaMemcpyDeviceToDevice, st));
  }
};

} // namespace mtp
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
