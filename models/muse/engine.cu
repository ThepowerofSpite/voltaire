#include <array>
#include <cstdarg>
// Muse on two cards: every layer split over both, real weights, real tokens. Against llama.cpp's own greedy answers, then timed.
//   engine MODEL.gguf REF.txt      REF: count, then per case "np ng", prompt ids, generated ids, llama.cpp's top-1 margin at each
#include <climits>
#include <cmath>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include "elastic_cuda.hpp"
#include "draft.cuh"
#include "read.cuh"
#include "load.hpp"
constexpr int LAYERS = 52, VOCAB = 202048, HV = VOCAB / 2, FF = 9984, QO = 4352, NM = 32, NR = 512, TMAX = 131072 + 64, SESS = 4, RCAP = 2560, SEG = 4096, RSEG = 256;
static bool elastic = false;
static int window_tokens = TMAX - muse_kv::guard;
constexpr int KV_ARRAYS = 2 * (LAYERS / 4);
using KVPages = muse_kv::VirtualKV<SESS, KV_ARRAYS, HD * sizeof(half)>;
static muse_kv::Pool<SESS, KV_ARRAYS, KVPages> shared_kv;
static_assert(muse_kv::guard >= NM + CK && LAYERS % 4 == 0);

static int option(const char *name, int fallback, int upper) {
  const char *v = getenv(name);
  if (!v) return fallback;
  char *end;
  long x = strtol(v, &end, 10);
  if (end == v || *end || x < 0 || x > upper) {
    fprintf(stderr, "invalid %s\n", name); exit(2);
  }
  return int(x);
}
static void init_elastic() {
  elastic = option("MUSE_ELASTIC", 0, 1);
  if (!elastic) return;
  window_tokens = option("MUSE_ELASTIC_WINDOW", 131072, 1048576);
  if (window_tokens != 131072 && window_tokens != 262144 && window_tokens != 1048576) {
    fprintf(stderr, "MUSE_ELASTIC_WINDOW must be 131072, 262144 or 1048576\n"); exit(2);
  }
  shared_kv.backing.init(shared_kv.budget, window_tokens);
}
static void size_elastic() {
  auto &b = shared_kv.budget;
  b.ceiling = option("MUSE_KV_MAX_MIB", 0, 65536) * muse_kv::MiB;
  for (int d = 0; d < 2; ++d) {
    CK(cudaSetDevice(d)); CK(cudaDeviceSynchronize());
    size_t free_bytes, total;
    CK(cudaMemGetInfo(&free_bytes, &total));
    const size_t keep = option(d ? "MUSE_KEEP_MIB_1" : "MUSE_KEEP_MIB_0", d ? 3072 : 512, 65536) * muse_kv::MiB;
    b.available[d] = free_bytes > keep ? free_bytes - keep : 0;
  }
  fprintf(stderr, "[elastic] available %zu/%zu MiB, %d blocks of %d tokens (%zu bytes per GPU)\n",
          b.available[0] / muse_kv::MiB, b.available[1] / muse_kv::MiB, b.capacity(), b.block_tokens, b.block_bytes);
  if (window_tokens == 1048576) shared_kv.backing.enable_host(b, window_tokens);
  if (b.capacity() < 1) { fprintf(stderr, "[elastic] insufficient VRAM\n"); exit(2); }
}

constexpr int S_Q = 2, S_O = 2, S_D = 3, S_H = 1, S_OR = 3;         // input splits, fixed for every pass size
struct Layer { Loaded q, k, v, g, o, up, gate, down; float *n1, *p1, *n2, *p2; half *K[SESS + 1], *V[SESS + 1]; };                     // place SESS: a spare for the window layers only
struct Top { int id; float a, b; };                       // best token, its score, the runner-up's score

template <class T> __device__ __forceinline__ T to(float v) { return v; }
template <> __device__ __forceinline__ half to<half>(float v) { return __float2half_rn(v); }
#ifndef SWAP
#define SWAP half                                          // what crosses the link; both cards round both halves alike
#endif
// splits added up in a fixed order; the total goes to this card and straight into the other one's memory
static bool ODDS = false;                               // tops() also brings home each row's best 64 words, for picking at random
constexpr int KMAX = 64;
static int STAGE = 63; static double t_embed = 0, t_issue = 0;   // STAGE: timing only, stop each layer early
template <class T, bool COUNT = false> __global__ __launch_bounds__(208) void k_sum(const float *y, int splits, int N, T *tot, T *far) { core_mark<COUNT>();
  int row = blockIdx.x / JB, b = blockIdx.x % JB;
#pragma unroll
  for (int i = 0; i < JN / 208; i++) { size_t c = (size_t)row * D_MODEL + b * JN + i * 208 + threadIdx.x; float v = 0; for (int p = 0; p < splits; p++) v += y[(size_t)p * N * D_MODEL + c]; T h = to<T>(v); tot[c] = h; far[c] = h; }
}
// Chained v2 k_sum: 100% bit-exact float4 (128-bit) reads + uint2 (64-bit, 4x half) write, eliminating duplicate write when far==tot!
__global__ __launch_bounds__(208) void k_sum_half_chain(const float * __restrict__ y, int splits, int N, half * __restrict__ tot, half *far) {
  int row = blockIdx.x / JB, b = blockIdx.x % JB;
  size_t c4 = (size_t)row * (D_MODEL / 4) + b * (JN / 4) + threadIdx.x;
  size_t stride4 = (size_t)N * (D_MODEL / 4);
  const float4 *y4 = reinterpret_cast<const float4 *>(y);
  float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
  for (int p = 0; p < splits; p++) {
    float4 q = y4[(size_t)p * stride4 + c4];
    v.x += q.x; v.y += q.y; v.z += q.z; v.w += q.w;
  }
  uint2 h = make_uint2(u(__floats2half2_rn(v.x, v.y)), u(__floats2half2_rn(v.z, v.w)));
  reinterpret_cast<uint2 *>(tot)[c4] = h;
  if (far != tot) reinterpret_cast<uint2 *>(far)[c4] = h;
}
// Chained v4 row-sliced k_sum for NVLink Dual-Pipe (overlaps half-0 DMA with half-1 k_sum & half-0 join!)
__global__ __launch_bounds__(208) void k_sum_half_slice_chain(const float * __restrict__ y, int splits, int N, int row0, half * __restrict__ tot) {
  int row = row0 + blockIdx.x / JB, b = blockIdx.x % JB;
  size_t c4 = (size_t)row * (D_MODEL / 4) + b * (JN / 4) + threadIdx.x;
  size_t stride4 = (size_t)N * (D_MODEL / 4);
  const float4 *y4 = reinterpret_cast<const float4 *>(y);
  float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
  for (int p = 0; p < splits; p++) {
    float4 q = y4[(size_t)p * stride4 + c4];
    v.x += q.x; v.y += q.y; v.z += q.z; v.w += q.w;
  }
  uint2 h = make_uint2(u(__floats2half2_rn(v.x, v.y)), u(__floats2half2_rn(v.z, v.w)));
  reinterpret_cast<uint2 *>(tot)[c4] = h;
}
static inline int pass_dma_mode() {
  static const int m = getenv("MUSE_PASS_DMA") ? atoi(getenv("MUSE_PASS_DMA")) : 0;
  return m;
}
static inline int fused_join_on() {
  static const int m = getenv("MUSE_FUSED_JOIN") ? atoi(getenv("MUSE_FUSED_JOIN")) : 0;
  return m;
}
static inline int head_opt_on() {
  static const int m = getenv("MUSE_HEAD_OPT") ? atoi(getenv("MUSE_HEAD_OPT")) : 1;
  return m;
}
static inline int nvlink_mbox_on() {
  static const int m = getenv("MUSE_NVLINK_MBOX") ? atoi(getenv("MUSE_NVLINK_MBOX")) : 1;
  return m;
}
static inline int qkv_na2_on() {
  static const int m = getenv("MUSE_QKV_NA2") ? atoi(getenv("MUSE_QKV_NA2")) : 1;
  return m;
}
static inline int o_na2_on() {
  static const int m = getenv("MUSE_O_NA2") ? atoi(getenv("MUSE_O_NA2")) : 1;
  return m;
}
static inline int cuda_graph_on() {
  static const int m = getenv("MUSE_CUDA_GRAPH") ? atoi(getenv("MUSE_CUDA_GRAPH")) : 1;
  return m;
}
static inline int fused_sum_join_on() {
  static const int m = getenv("MUSE_FUSED_SUM_JOIN") ? atoi(getenv("MUSE_FUSED_SUM_JOIN")) : 1;
  return m;
}
static inline int draft_na2_on() {
  static const int m = getenv("MUSE_DRAFT_NA2") ? atoi(getenv("MUSE_DRAFT_NA2")) : 1;
  return m;
}
static inline int defer_v_mode() {
  static const int m = getenv("MUSE_DEFER_V") ? atoi(getenv("MUSE_DEFER_V")) : 1;
  return m;
}
static inline int epilogue_nvlink_on() {
  static const int m = getenv("MUSE_EPILOGUE_NVLINK") ? atoi(getenv("MUSE_EPILOGUE_NVLINK")) : 1;
  return m;
}
static inline int interleave_pair_on() {
  static const int m = getenv("MUSE_INTERLEAVE_PAIR") ? atoi(getenv("MUSE_INTERLEAVE_PAIR")) : 1;
  return m;
}
static inline int draft_vec_on() {
  static const int m = getenv("MUSE_DRAFT_VEC") ? atoi(getenv("MUSE_DRAFT_VEC")) : 1;
  return m;
}
__global__ void k_interleave_pair(const uint32_t * __restrict__ up, const uint32_t * __restrict__ gate, uint32_t * __restrict__ dst, size_t ntiles) {
  const size_t ti = blockIdx.x;
  if (ti >= ntiles) return;
  constexpr int W4 = TILE_W / 4;
  const uint4 *u4 = reinterpret_cast<const uint4 *>(up + ti * TILE_W);
  const uint4 *g4 = reinterpret_cast<const uint4 *>(gate + ti * TILE_W);
  uint4 *du4 = reinterpret_cast<uint4 *>(dst + (2 * ti) * TILE_W);
  uint4 *dg4 = reinterpret_cast<uint4 *>(dst + (2 * ti + 1) * TILE_W);
  for (int i = threadIdx.x; i < W4; i += blockDim.x) {
    du4[i] = u4[i];
    dg4[i] = g4[i];
  }
}
static void maybe_interleave(Loaded &up, Loaded &gate, int kt) {
  if (!chain_opt_on() || !interleave_pair_on()) return;
  if (up.t.fmt != AFF4 || gate.t.fmt != AFF4 || up.t.mt != gate.t.mt) return;
  const size_t ntiles = (size_t)up.t.mt * kt;
  uint32_t *buf = nullptr;
  CK(cudaMalloc(&buf, ntiles * 2 * TILE_W * sizeof(uint32_t)));
  k_interleave_pair<<<(unsigned)ntiles, 256>>>(up.t.t, gate.t.t, buf, ntiles);
  CK(cudaDeviceSynchronize());
  CK(cudaFree(const_cast<uint32_t *>(up.t.t)));
  CK(cudaFree(const_cast<uint32_t *>(gate.t.t)));
  up.t.t = buf; up.t.stride_w = 2 * TILE_W;
  gate.t.t = buf + TILE_W; gate.t.stride_w = 2 * TILE_W;
}
constexpr int RD64_MEM = 2 * sizeof(RBuf<8, 8>);

// Chained v6 Exotic Block-Level NVLink Epoch Mailbox k_sum:
// Writes 1,664 bytes to local `tot` and remote `far`, flushes block's NVLink writes via MEMBAR.SYS + CTA barrier,
// then stamps `far_flag[blockIdx.x] = epoch` with st.release.sys so remote `k_join1_mbox_chain` block wakes up immediately!
__global__ __launch_bounds__(208) void k_sum_mbox_chain(const float * __restrict__ y, int splits, int N, half * __restrict__ tot, half * __restrict__ far, uint32_t * __restrict__ far_flag, uint32_t epoch) {
  const int bid = blockIdx.x, row = bid / JB, b = bid % JB;
  const size_t c4 = (size_t)row * (D_MODEL / 4) + b * (JN / 4) + threadIdx.x;
  const size_t stride4 = (size_t)N * (D_MODEL / 4);
  const float4 *y4 = reinterpret_cast<const float4 *>(y);
  float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
  for (int p = 0; p < splits; p++) {
    float4 q = y4[(size_t)p * stride4 + c4];
    v.x += q.x; v.y += q.y; v.z += q.z; v.w += q.w;
  }
  const uint2 h = make_uint2(u(__floats2half2_rn(v.x, v.y)), u(__floats2half2_rn(v.z, v.w)));
  reinterpret_cast<uint2 *>(tot)[c4] = h;
  reinterpret_cast<uint2 *>(far)[c4] = h;
  __threadfence_system();
  __syncthreads();
  if (threadIdx.x == 0) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(far_flag + bid), "r"(epoch) : "memory");
  }
}
__global__ __launch_bounds__(208) void k_sum_mbox_chain_g(const float * __restrict__ y, int splits, int N, half * __restrict__ tot, half * __restrict__ far, uint32_t * __restrict__ far_flag, const uint32_t * __restrict__ d_ep_base, uint32_t ep_off) {
  const int bid = blockIdx.x, row = bid / JB, b = bid % JB;
  const size_t c4 = (size_t)row * (D_MODEL / 4) + b * (JN / 4) + threadIdx.x;
  const size_t stride4 = (size_t)N * (D_MODEL / 4);
  const float4 *y4 = reinterpret_cast<const float4 *>(y);
  float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
  for (int p = 0; p < splits; p++) {
    float4 q = y4[(size_t)p * stride4 + c4];
    v.x += q.x; v.y += q.y; v.z += q.z; v.w += q.w;
  }
  const uint2 h = make_uint2(u(__floats2half2_rn(v.x, v.y)), u(__floats2half2_rn(v.z, v.w)));
  reinterpret_cast<uint2 *>(tot)[c4] = h;
  reinterpret_cast<uint2 *>(far)[c4] = h;
  __threadfence_system();
  __syncthreads();
  if (threadIdx.x == 0) {
    const uint32_t epoch = (*d_ep_base) + ep_off;
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(far_flag + bid), "r"(epoch) : "memory");
  }
}
__global__ __launch_bounds__(256) void k_top(const float *y, int n, int base, Top *out) {
  __shared__ Top t[256]; const float *r = y + (size_t)blockIdx.x * n; Top m{-1, -INFINITY, -INFINITY};
  auto add = [](Top &m, int id, float v) { if (v > m.a) { m.b = m.a; m.a = v; m.id = id; } else if (v > m.b) m.b = v; };
  for (int i = threadIdx.x; i < n; i += 256) add(m, base + i, r[i]);
  t[threadIdx.x] = m;
  for (int k = 128; k; k >>= 1) { __syncthreads(); if (threadIdx.x < k) { Top &u = t[threadIdx.x], v = t[threadIdx.x + k]; if (v.a > u.a || (v.a == u.a && v.id < u.id)) { v.b = fmaxf(v.b, u.a); u = v; } else u.b = fmaxf(u.b, v.a); } }
  if (threadIdx.x == 0) out[blockIdx.x] = t[0];
}
__device__ __forceinline__ void top_merge(Top &u, const Top &v) {
  if (v.a > u.a || (v.a == u.a && v.id < u.id)) { float b = fmaxf(v.b, u.a); u = v; u.b = b; }
  else u.b = fmaxf(u.b, v.a);
}
__device__ __forceinline__ Top warp_reduce_top(Top m) {
#pragma unroll
  for (int k = 16; k; k >>= 1) {
    Top o;
    o.id = __shfl_down_sync(0xffffffffu, m.id, k);
    o.a  = __shfl_down_sync(0xffffffffu, m.a, k);
    o.b  = __shfl_down_sync(0xffffffffu, m.b, k);
    top_merge(m, o);
  }
  return m;
}
// Chained v3 k_top: 128-bit float4 (.EF) + 1-barrier warp-shuffle reduction, 100% bit-exact!
__global__ __launch_bounds__(256) void k_top_chain(const float * __restrict__ y, int n, int base, Top * __restrict__ out) {
  __shared__ Top wt[8];
  const float4 *r4 = reinterpret_cast<const float4 *>(y + (size_t)blockIdx.x * n);
  const int n4 = n >> 2;
  Top m{-1, -INFINITY, -INFINITY};
  auto add = [](Top &m, int id, float v) { if (v > m.a || (v == m.a && id < m.id)) { m.b = m.a; m.a = v; m.id = id; } else if (v > m.b) m.b = v; };
  for (int i = threadIdx.x; i < n4; i += 256) {
    float4 v = __ldg(r4 + i);
    const int idx = base + (i << 2);
    add(m, idx,     v.x);
    add(m, idx + 1, v.y);
    add(m, idx + 2, v.z);
    add(m, idx + 3, v.w);
  }
  m = warp_reduce_top(m);
  if ((threadIdx.x & 31) == 0) wt[threadIdx.x >> 5] = m;
  __syncthreads();
  if (threadIdx.x == 0) {
    Top best = wt[0];
#pragma unroll
    for (int w = 1; w < 8; w++) top_merge(best, wt[w]);
    out[blockIdx.x] = best;
  }
}
// Chained v3 fused k_top + d_top<BEST>: ONE pass for top + threshold, cuts lg HBM2 reads 3x -> 1.25x, 128-bit float4 .EF!
template <int BEST> __global__ __launch_bounds__(256) void k_top_odds_chain(const float * __restrict__ y, int n, int base, Top * __restrict__ out_top, TopList * __restrict__ out_tl) {
  __shared__ Top wt[8];
  __shared__ float g[256], cut;
  const float4 *r4 = reinterpret_cast<const float4 *>(y + (size_t)blockIdx.x * n);
  const int n4 = n >> 2;
  TopList &o = out_tl[blockIdx.x];
  if (threadIdx.x == 0) o.n = 0;
  Top m{-1, -INFINITY, -INFINITY};
  auto add = [](Top &m, int id, float v) { if (v > m.a || (v == m.a && id < m.id)) { m.b = m.a; m.a = v; m.id = id; } else if (v > m.b) m.b = v; };
  for (int i = threadIdx.x; i < n4; i += 256) {
    float4 v = __ldg(r4 + i);
    const int idx = base + (i << 2);
    add(m, idx,     v.x);
    add(m, idx + 1, v.y);
    add(m, idx + 2, v.z);
    add(m, idx + 3, v.w);
  }
  const float maxv = m.a;
  g[threadIdx.x] = maxv;
  Top wm = warp_reduce_top(m);
  if ((threadIdx.x & 31) == 0) wt[threadIdx.x >> 5] = wm;
  __syncthreads();
  if (threadIdx.x == 0) {
    Top best = wt[0];
#pragma unroll
    for (int w = 1; w < 8; w++) top_merge(best, wt[w]);
    out_top[blockIdx.x] = best;
  }
  int rank = 0;
  for (int i = 0; i < 256; i++) rank += g[i] > maxv || (g[i] == maxv && i < threadIdx.x);
  if (rank == BEST - 1) cut = maxv;
  __syncthreads();
  const float c = cut;
  if (maxv >= c) {
    for (int i = threadIdx.x; i < n4; i += 256) {
      float4 v = __ldg(r4 + i);
      const int idx = base + (i << 2);
      if (v.x >= c) { int k = atomicAdd(&o.n, 1); if (k < TOPCAP) { o.e[k].id = idx;     o.e[k].v = v.x; } }
      if (v.y >= c) { int k = atomicAdd(&o.n, 1); if (k < TOPCAP) { o.e[k].id = idx + 1; o.e[k].v = v.y; } }
      if (v.z >= c) { int k = atomicAdd(&o.n, 1); if (k < TOPCAP) { o.e[k].id = idx + 2; o.e[k].v = v.z; } }
      if (v.w >= c) { int k = atomicAdd(&o.n, 1); if (k < TOPCAP) { o.e[k].id = idx + 3; o.e[k].v = v.w; } }
    }
  }
}

// Reading: up to NR rows at once. NR = 512 is what the window layers' ring can take: 2048 seen by the first row + 512 new = RCAP.
constexpr int RD_MEM = 2 * sizeof(RBuf<8, 16>); static_assert(WINDOW + NR <= RCAP, "a chunk would overwrite what its first row still sees");
template <bool PAIR, class Y, bool COUNT = false> static constexpr auto rd = k_read<4, 4, 2, 4, PAIR, PAIR ? (int)AFF4 : MIXED, Y, COUNT>;
template <bool COUNT = false> static constexpr auto rd5 = k_read<4, 4, 2, 4, true, (int)AFF5, half, COUNT>;      // feed-forward pair at five bits
template <bool PAIR, class Y> static constexpr auto rd_chain = k_read_chain<4, 4, 2, 4, PAIR, PAIR ? (int)AFF4 : MIXED, Y>;
static constexpr auto rd5_chain = k_read_chain<4, 4, 2, 4, true, (int)AFF5, half>;
static int RA = 1;                                          // 0: read with the writing attention
struct Rows { int sess, pos0; std::vector<int> ids, up; };                    // up: the row each row follows (rival guesses); empty: each follows the one before
struct DLayer { Loaded ca, cf, q, k, v, o, up, gate, down; float *ba, *bf, *na, *nf; };
// Strip length of the full-memory layers in a writing pass. Short strips keep a whole card busy on a short conversation (3,000 tokens: 58 us a layer
// instead of 435). It changes how sums round, so it follows the position alone, and a pass never crosses an edge: same text in any company.
constexpr int EDGE[] = {6144, 20480}, STRIP[] = {256, 512};
// From EDGE[1] on the memory is cut into 80 strips at most, one, two or four full rounds of blocks on 80 cores. Powers of two left them idle: 64 strips
// are 3.2 rounds, paid as 4 (131,000 tokens, 4 x 8: 1,295 us a layer against 1,020).
constexpr int FULL = 80 * CK;
// Keep the existing 128K scratch footprint. Longer prefills increase segment length
// instead of allocating a partial output for every extra 4K of the context.
static constexpr int read_segment(int end) {
  return end <= 131072 ? SEG : end <= 262144 ? 2 * SEG : end <= 524288 ? 4 * SEG : 8 * SEG;
}
static int strip(int pos) { return pos < EDGE[1] ? STRIP[pos >= EDGE[0]] : (pos / FULL + 1) * CK; }
static int to_edge(int pos) { return pos < EDGE[1] ? EDGE[pos >= EDGE[0]] - pos : FULL - pos % FULL; }
static int STRIPE_DMA = 1;
// ---- what the cards spend a pass on: time stamps taken by the cards themselves. A pass with stamps takes 3 ms longer, so it is one pass a second,
// and only while somebody has the map open (the server touches MUSE_LIVE.map). MUSE_MAP=n: one pass in n instead, always; 0: never ----
enum Step : int { M_START = -1, M_QKV, M_ATTN, M_O, M_SWAP, M_JOIN, M_PAIR, M_DOWN, M_HEAD, M_DRAFT, M_TELL, STEPS };
static int MAP_EVERY = getenv("MUSE_MAP") ? atoi(getenv("MUSE_MAP")) : -1;
static bool watched(const char *what) {                      // a file next to MUSE_LIVE that was touched in the last 10 s
  static const char *f = getenv("MUSE_LIVE"); struct stat s; return f && !stat((std::string(f) + what).c_str(), &s) && time(nullptr) - s.st_mtime < 10;
}
struct Turn { long n = 0; double last = 0; bool now_() { if (MAP_EVERY >= 0) return MAP_EVERY && n++ % MAP_EVERY == 0; timespec t; clock_gettime(CLOCK_MONOTONIC, &t); const double s = t.tv_sec + t.tv_nsec * 1e-9; if (s - last < 1) return false; last = s; return watched(".map"); } };
struct Seen { long n = 0; int rows = 0; float us[2][STEPS] = {}, layer[2][LAYERS] = {}; };
static Seen SEEN[3];                                         // the last measured writing pass, reading chunk, drafter turn
struct Stamps { std::vector<cudaEvent_t> e; std::vector<std::pair<int, int>> what; bool on = false; int kind = 0, rows = 0; };
static const char *STEER = getenv("MUSE_STEER"); static int S_LO = 0, S_HI = LAYERS - 1;      // see setup_steer()
static const int TAPS[5] = {2, 14, 26, 38, 50};
struct Card {
  std::vector<DLayer> D; Loaded fc, sel; float *nenc, *ndout, *nq, *nk, *anchor, *maskrow, *dyn, *han, *hgate; half *feat, *x2, *KD, *VD; TopList *tl, *htl; int slot = 0;
  Stamps tm;
  void start(int kind, int rows, bool on) { tm.on = on; tm.what.clear(); tm.kind = kind; tm.rows = rows; mark(M_START, 0); }
  void mark(int step, int layer) { if (!tm.on) return; const size_t i = tm.what.size(); if (i == tm.e.size()) { cudaEvent_t e; CK(cudaEventCreate(&e)); tm.e.push_back(e); } CK(cudaEventRecord(tm.e[i], st)); tm.what.push_back({step, layer}); }
  void harvest() {                                           // only when the stream has finished
    if (!tm.on) return; tm.on = false; Seen &s = SEEN[tm.kind]; for (auto &u : s.us[id]) u = 0; for (auto &u : s.layer[id]) u = 0; s.rows = tm.rows; if (id == 0) s.n++;
    for (size_t i = 1; i < tm.what.size(); i++) { float ms = 0; CK(cudaEventElapsedTime(&ms, tm.e[i - 1], tm.e[i])); s.us[id][tm.what[i].first] += ms * 1e3f; s.layer[id][tm.what[i].second] += ms * 1e3f; }
  }
  int id; cudaStream_t st, st_dma = nullptr; cudaEvent_t ev[2], ev_sum[2][2] = {}, ev_dma[2][2] = {}; uint32_t *mbox_flag[2] = {}; uint32_t *epi_cnt = nullptr; std::vector<Layer> L; Loaded head; float *nout; Card *other = nullptr;
  Attn *d_attn = nullptr, *h_attn = nullptr; uint32_t *d_ep_base = nullptr, *h_ep_base = nullptr;
  struct GraphKey {
    int N, b_win, b_glob, G_win, G_glob, tap, odds;
    bool operator==(const GraphKey &o) const {
      return N == o.N && b_win == o.b_win && b_glob == o.b_glob && G_win == o.G_win && G_glob == o.G_glob && tap == o.tap && odds == o.odds;
    }
  };
  struct GraphEntry { GraphKey k; cudaGraphExec_t exec; uint64_t used; };
  std::vector<GraphEntry> graphs; uint64_t graph_tick = 0;
  half *x, *xo, *ff, *q; float *y, *tot, *in[2], *z, *part, *r, *ones, *pm, *pl, *po, *lg; double *rope, *norope; Top *top, *htop; float *hr; half *hx;
  template <int NT, int NA, int G> void many(std::vector<const Loaded *> t, const half *i, int xs, int kt, int N, int split, float *out, int ys) {
    Many a{}; int mt = 0; bool all_aff4 = true, all_aff5 = true, all_q45 = true;
    for (auto *l : t) { a.t[a.nt++] = l->t; mt += l->t.mt; all_aff4 &= (l->t.fmt == AFF4); all_aff5 &= (l->t.fmt == AFF5); all_q45 &= (l->t.fmt == AFF4 || l->t.fmt == AFF5); }
    a.x = i; a.xs = xs; a.kt = kt; a.N = N; a.y = out; a.ys = ys;
    if (chain_opt_on() && !CORE_ON) {
      static const int once = std::fprintf(stderr, "MUSE_CHAIN_MANY active\n"); (void)once;
      if (all_aff4) k_many_chain_aff4<NT, NA, G><<<dim3(mt / NA / G, (N + NT * 8 - 1) / (NT * 8), split), 128 * G, 0, st>>>(a);
      else if (all_aff5) k_many_chain_aff5<NT, NA, G><<<dim3(mt / NA / G, (N + NT * 8 - 1) / (NT * 8), split), 128 * G, 0, st>>>(a);
      else if (all_q45) k_many_chain_q45<NT, NA, G><<<dim3(mt / NA / G, (N + NT * 8 - 1) / (NT * 8), split), 128 * G, 0, st>>>(a);
      else k_many_chain<NT, NA, G><<<dim3(mt / NA / G, (N + NT * 8 - 1) / (NT * 8), split), 128 * G, 0, st>>>(a);
    } else {
      TWINS(k_many, NT, NA, G)<<<dim3(mt / NA / G, (N + NT * 8 - 1) / (NT * 8), split), 128 * G, 0, st>>>(a);
    }
  }
  template <int NT, int NA, int G> void manyt(const std::vector<Table> &t, const half *i, int xs, int kt, int N, int split, float *out, int ys) {
    Many a{}; int mt = 0; bool all_aff4 = true, all_aff5 = true, all_q45 = true;
    for (auto &l : t) { a.t[a.nt++] = l; mt += l.mt; all_aff4 &= (l.fmt == AFF4); all_aff5 &= (l.fmt == AFF5); all_q45 &= (l.fmt == AFF4 || l.fmt == AFF5); }
    a.x = i; a.xs = xs; a.kt = kt; a.N = N; a.y = out; a.ys = ys;
    if (chain_opt_on() && !CORE_ON) {
      if (all_aff4) k_many_chain_aff4<NT, NA, G><<<dim3(mt / NA / G, (N + NT * 8 - 1) / (NT * 8), split), 128 * G, 0, st>>>(a);
      else if (all_aff5) k_many_chain_aff5<NT, NA, G><<<dim3(mt / NA / G, (N + NT * 8 - 1) / (NT * 8), split), 128 * G, 0, st>>>(a);
      else if (all_q45) k_many_chain_q45<NT, NA, G><<<dim3(mt / NA / G, (N + NT * 8 - 1) / (NT * 8), split), 128 * G, 0, st>>>(a);
      else k_many_chain<NT, NA, G><<<dim3(mt / NA / G, (N + NT * 8 - 1) / (NT * 8), split), 128 * G, 0, st>>>(a);
    } else {
      TWINS(k_many, NT, NA, G)<<<dim3(mt / NA / G, (N + NT * 8 - 1) / (NT * 8), split), 128 * G, 0, st>>>(a);
    }
  }
  void any(const std::vector<Table> &t, const half *i, int xs, int kt, int N, int split, float *out, int ys) {
    if (chain_opt_on() && head_opt_on() && !CORE_ON && N > 32 && t.size() <= 4) {
      ReadJob j{}; int mt = 0; for (auto &l : t) { j.t[j.nt++] = l; mt += l.mt; }
      j.x = i; j.xs = xs; j.kt = kt; j.N = N; j.y = out; j.ys = ys; j.scale = 1.f;
      static const int once64 = std::fprintf(stderr, "MUSE_CHAIN_DRAFT64 active\n"); (void)once64;
      k_draft64_chain<false, MIXED, float><<<dim3((mt + 7) / 8, (N + 63) / 64, split), 256, RD64_MEM, st>>>(j);
      return;
    }
    if (chain_opt_on() && draft_na2_on() && !CORE_ON && N <= 16) {
      int mt = 0; for (auto &l : t) mt += l.mt;
      if ((mt & 1) == 0) {
        static const int once_dn = std::fprintf(stderr, "MUSE_CHAIN_DRAFT_NA2 active\n"); (void)once_dn;
        if (N <= 8) manyt<1, 2, 1>(t, i, xs, kt, N, split, out, ys);
        else manyt<2, 2, 1>(t, i, xs, kt, N, split, out, ys);
        return;
      }
    }
    if (N <= 8) manyt<1, 1, 1>(t, i, xs, kt, N, split, out, ys); else if (N <= 16) manyt<2, 1, 1>(t, i, xs, kt, N, split, out, ys); else manyt<4, 1, 2>(t, i, xs, kt, N, split, out, ys);
  }
  void head_proj(int N, bool allow_draft64 = false) {
    if (chain_opt_on() && head_opt_on() && !CORE_ON && head.t.fmt == AFF4) {
      static const int once_h = std::fprintf(stderr, "MUSE_CHAIN_HEAD active\n"); (void)once_h;
      if (allow_draft64 && N > 32) {
        ReadJob j{{head.t}, 1, x, D_MODEL, 26, N, lg, HV, 1.f};
        k_draft64_chain<false, AFF4, float><<<dim3((head.t.mt + 7) / 8, (N + 63) / 64, 1), 256, RD64_MEM, st>>>(j);
        return;
      }
      Many a{}; a.t[0] = head.t; a.nt = 1; a.x = x; a.xs = D_MODEL; a.kt = 26; a.N = N; a.y = lg; a.ys = HV;
      if (N <= 8)       k_head_chain_aff4<1, 2, 1><<<dim3((head.t.mt + 1) / 2, 1, 1), 128, 0, st>>>(a);
      else if (N <= 16) k_head_chain_aff4<2, 2, 2><<<dim3((head.t.mt + 3) / 4, 1, 1), 256, 0, st>>>(a);
      else              k_head_chain_aff4<4, 2, 2><<<dim3((head.t.mt + 3) / 4, (N + 31) / 32, 1), 256, 0, st>>>(a);
      return;
    }
    std::vector<const Loaded *> t{&head};
    if (N <= 8) many<1, 1, 1>(t, x, D_MODEL, 26, N, S_H, lg, HV);
    else if (N <= 16) many<2, 1, 1>(t, x, D_MODEL, 26, N, S_H, lg, HV);
    else many<4, 1, 1>(t, x, D_MODEL, 26, N, S_H, lg, HV);
  }
  void sum_swap(int N, int splits, int slot) {
    if (chain_opt_on() && !CORE_ON) k_sum_half_chain<<<N * JB, 208, 0, st>>>(y, splits, N, (half *)tot, (half *)other->in[slot]);
    else TWINS(k_sum, SWAP)<<<N * JB, 208, 0, st>>>(y, splits, N, (SWAP *)tot, (SWAP *)other->in[slot]);
    CK(cudaEventRecord(ev[slot], st));
  }
  void swap(int N, int splits, int slot) {
    if (STRIPE_DMA) {
      if (chain_opt_on() && !CORE_ON) k_sum_half_chain<<<N * JB, 208, 0, st>>>(y, splits, N, (half *)tot, (half *)tot);
      else TWINS(k_sum, SWAP)<<<N * JB, 208, 0, st>>>(y, splits, N, (SWAP *)tot, (SWAP *)tot);
      CK(cudaMemcpyPeerAsync(other->in[slot], other->id, tot, id, (size_t)N * D_MODEL * sizeof(SWAP), st));
      CK(cudaEventRecord(ev[slot], st));
    } else sum_swap(N, splits, slot);
  }
  void swap_pass(int N, int splits, int slot, uint32_t epoch = 0) {
    if (chain_opt_on() && !CORE_ON) {
      if (nvlink_mbox_on() && N <= NM && epoch != 0 && other->mbox_flag[slot]) {
        static const int once_mb = std::fprintf(stderr, "MUSE_CHAIN_MBOX active\n"); (void)once_mb;
        k_sum_mbox_chain<<<N * JB, 208, 0, st>>>(y, splits, N, (half *)tot, (half *)other->in[slot], other->mbox_flag[slot], epoch);
        return;
      }
      const int dm = pass_dma_mode();
      if (dm == 2 && N >= 16 && st_dma) {
        static const int once_p = std::fprintf(stderr, "MUSE_CHAIN_PIPE_DMA active\n"); (void)once_p;
        const int n0 = N >> 1, n1 = N - n0;
        const size_t b0 = (size_t)n0 * D_MODEL * sizeof(SWAP);
        const size_t b1 = (size_t)n1 * D_MODEL * sizeof(SWAP);
        k_sum_half_slice_chain<<<n0 * JB, 208, 0, st>>>(y, splits, N, 0, (half *)tot);
        CK(cudaEventRecord(ev_sum[slot][0], st));
        CK(cudaStreamWaitEvent(st_dma, ev_sum[slot][0], 0));
        CK(cudaMemcpyPeerAsync(other->in[slot], other->id, tot, id, b0, st_dma));
        CK(cudaEventRecord(ev_dma[slot][0], st_dma));
        k_sum_half_slice_chain<<<n1 * JB, 208, 0, st>>>(y, splits, N, n0, (half *)tot);
        CK(cudaEventRecord(ev_sum[slot][1], st));
        CK(cudaStreamWaitEvent(st_dma, ev_sum[slot][1], 0));
        CK(cudaMemcpyPeerAsync((char *)other->in[slot] + b0, other->id, (char *)tot + b0, id, b1, st_dma));
        CK(cudaEventRecord(ev_dma[slot][1], st_dma));
        return;
      }
      if (dm >= 1) {
        static const int once_d = std::fprintf(stderr, "MUSE_CHAIN_PASS_DMA active\n"); (void)once_d;
        swap(N, splits, slot);
        return;
      }
    }
    sum_swap(N, splits, slot);
  }
  float *st_v = nullptr; Steer sg{};                          // steering: the direction on this card, and this pass's rows
  void join(int N, int slot, const float *post, const float *pre, int il, bool from_pass = false, uint32_t epoch = 0) {
    const bool steered = sg.n && il >= S_LO && il <= S_HI;       // a steered pass takes the plain way here: one wait, the two steering launches
    Join j{tot, in[slot], 1, N, z, part, r, post, pre, x, 1.f};
    if (!steered && chain_opt_on() && !CORE_ON && from_pass && nvlink_mbox_on() && N <= NM && epoch != 0 && mbox_flag[slot]) {
      static const int once = std::fprintf(stderr, "MUSE_CHAIN_JOIN active\n"); (void)once;
      k_join1_mbox_chain<<<N * JB, 208, 0, st>>>(j, mbox_flag[slot], epoch);
      k_join2_chain<<<N * JB, 208, 0, st>>>(j);
      return;
    }
    if (!steered && chain_opt_on() && !CORE_ON && from_pass && pass_dma_mode() == 2 && N >= 16 && other->st_dma) {
      const int n0 = N >> 1, n1 = N - n0;
      CK(cudaStreamWaitEvent(st, other->ev_dma[slot][0], 0));
      if (fused_join_on()) {
        static const int once_fj = std::fprintf(stderr, "MUSE_CHAIN_FUSED_JOIN active\n"); (void)once_fj;
        k_join_fused_chain<SWAP><<<n0, 416, 0, st>>>(j, 0);
      } else {
        k_join1_chain<SWAP><<<n0 * JB, 208, 0, st>>>(j); k_join2_chain<<<n0 * JB, 208, 0, st>>>(j);
      }
      CK(cudaStreamWaitEvent(st, other->ev_dma[slot][1], 0));
      if (fused_join_on()) {
        k_join_fused_chain<SWAP><<<n1, 416, 0, st>>>(j, n0);
      } else {
        // Fallback if fused_join=0: wait both then full join
        k_join1_chain<SWAP><<<N * JB, 208, 0, st>>>(j); k_join2_chain<<<N * JB, 208, 0, st>>>(j);
      }
      return;
    }
    CK(cudaStreamWaitEvent(st, other->ev[slot], 0));
    if (steered) { (CORE_ON ? k_join1_steer<SWAP, true> : k_join1_steer<SWAP, false>)<<<N * JB, 208, 0, st>>>(j, sg); (CORE_ON ? k_join2_steer<true> : k_join2_steer<false>)<<<N * JB, 208, 0, st>>>(j, sg); return; }
    if (chain_opt_on() && !CORE_ON) {
      static const int once = std::fprintf(stderr, "MUSE_CHAIN_JOIN active\n"); (void)once;
      if (fused_join_on() && N <= NM) {
        static const int once_fj = std::fprintf(stderr, "MUSE_CHAIN_FUSED_JOIN active\n"); (void)once_fj;
        k_join_fused_chain<SWAP><<<N, 416, 0, st>>>(j, 0);
      } else {
        k_join1_chain<SWAP><<<N * JB, 208, 0, st>>>(j); k_join2_chain<<<N * JB, 208, 0, st>>>(j);
      }
    } else {
      TWINS(k_join1, SWAP)<<<N * JB, 208, 0, st>>>(j); TWIN(k_join2)<<<N * JB, 208, 0, st>>>(j);
    }
  }
  void attention(int il, const std::vector<Rows> &w, int N, bool keep_only = false) {
    bool global = il % 4 == 3, even = true, far = false; for (auto &e : w) even &= e.ids.size() % 8 == 0, far |= e.pos0 >= EDGE[1]; int G = N > NM ? (RA ? 3 : 4) : global ? (!even || !far ? 2 : 4) : (w.size() == 1 && N <= 16 ? 1 : 2), row = 0, p = 0, b = 0; Attn a{}; Layer &l = L[il];
    for (auto &e : w) { int n = e.ids.size(), T = e.pos0 + n, sg = !global ? RSEG : N > NM ? read_segment(T) : strip(e.pos0), ns = global ? (T + sg - 1) / sg : RCAP / sg;
      a.s[a.ns++] = {l.K[e.sess], l.V[e.sess], row, n, e.pos0, global ? 0 : RCAP, sg, ns, b, p, (n * NH + 32 * G - 1) / (32 * G)}; b += (n * NH + 32 * G - 1) / (32 * G) * ns; p += ns * n * NH; row += n; }
    a.y = y; a.splits = S_Q; a.N = N; a.q = q; a.pm = pm; a.pl = pl; a.po = po; a.freq = global ? norope : rope; a.xo = xo;      // the global layers have no rotation
    for (auto &e : w) a.tree |= !e.up.empty();
    if (a.tree) for (int i = 0; i < a.ns; i++) for (int r = 0; r < a.s[i].rows; r++) { const int up = r == 0 ? -1 : w[i].up.empty() ? r - 1 : w[i].up[r], o = a.s[i].row0; a.dep[o + r] = r ? a.dep[o + up] + 1 : 0; a.see[o + r] = (r ? a.see[o + up] : 0u) | 1u << r; }
    if (chain_opt_on() && !CORE_ON) k_prep_chain<<<N * 18, 128, 0, st>>>(a); else TWIN(k_prep)<<<N * 18, 128, 0, st>>>(a);
    if (keep_only) return;
    if (N > NM && RA) {
      if (chain_opt_on() && !CORE_ON) {
        static const int once = std::fprintf(stderr, "MUSE_CHAIN_READ_ATTN active\n"); (void)once;
        k_read_attn_chain<3><<<b, 512, sizeof(Score<3>), st>>>(a);
      } else TWINS(k_read_attn, 3)<<<b, 512, sizeof(Score<3>), st>>>(a);
    } else
    if (chain_opt_on() && !CORE_ON) {
      static const int once = std::fprintf(stderr, "MUSE_CHAIN_ATTN active\n"); (void)once;
      if (G == 1) k_attn_chain<1, NH, false><<<b, 128, sizeof(Score<1>), st>>>(a);
      else if (global && defer_v_mode() > 0 && (defer_v_mode() >= 2 || [&]{ int mp = 0; for (auto &e : w) mp = std::max(mp, e.pos0); return mp >= 4096; }())) {
        static const int once_dv = std::fprintf(stderr, "MUSE_CHAIN_DEFER_V active\n"); (void)once_dv;
        if (G == 2) k_attn_deferv_chain<2, NH, false><<<b, 256, sizeof(Score<2>), st>>>(a);
        else k_attn_deferv_chain<4, NH, false><<<b, 512, sizeof(Score<4>), st>>>(a);
      } else if (G == 2) k_attn_chain<2, NH, false><<<b, 256, sizeof(Score<2>), st>>>(a); else k_attn_chain<4, NH, false><<<b, 512, sizeof(Score<4>), st>>>(a);
    } else
    if (G == 1) TWINS(k_attn, 1, NH, false)<<<b, 128, sizeof(Score<1>), st>>>(a); else if (G == 2) TWINS(k_attn, 2, NH, false)<<<b, 256, sizeof(Score<2>), st>>>(a); else TWINS(k_attn, 4, NH, false)<<<b, 512, sizeof(Score<4>), st>>>(a);
    TWIN(k_out)<<<N * NH, 128, 0, st>>>(a);
  }
  void rows(std::vector<const Loaded *> t, const half *i, int xs, int kt, int N, int split) {
    ReadJob j{}; int mt = 0; for (auto *l : t) { j.t[j.nt++] = l->t; mt += l->t.mt; } j.x = i; j.xs = xs; j.kt = kt; j.N = N; j.y = y; j.ys = t.size() > 1 ? QO : D_MODEL; j.scale = 1.f;
    TWINS(rd, false, float)<<<dim3(mt / 8, (N + 127) / 128, split), 256, RD_MEM, st>>>(j);
  }
  void qkvg(const Layer &l, int N) { if (N > NM) return rows({&l.q, &l.k, &l.v, &l.g}, x, D_MODEL, 26, N, S_Q); std::vector<const Loaded *> t{&l.q, &l.k, &l.v, &l.g};
    if (chain_opt_on() && qkv_na2_on() && !CORE_ON) {
      static const int once_q = std::fprintf(stderr, "MUSE_CHAIN_QKV_NA2 active\n"); (void)once_q;
      if (N <= 8) many<1, 2, 1>(t, x, D_MODEL, 26, N, S_Q, y, QO);
      else if (N <= 16) many<2, 2, 1>(t, x, D_MODEL, 26, N, S_Q, y, QO);
      else many<4, 2, 1>(t, x, D_MODEL, 26, N, S_Q, y, QO);
      return;
    }
    if (N <= 8) many<1, 1, 1>(t, x, D_MODEL, 26, N, S_Q, y, QO); else if (N <= 16) many<2, 1, 1>(t, x, D_MODEL, 26, N, S_Q, y, QO); else many<4, 1, 2>(t, x, D_MODEL, 26, N, S_Q, y, QO); }
  void o(const Layer &l, int N) { if (N > NM) return rows({&l.o}, xo, 2048, 8, N, S_OR);
    if (N <= 8) many<1, 2, 1>({&l.o}, xo, 2048, 8, N, S_O, y, D_MODEL);
    else if (N <= 16) many<2, 2, 1>({&l.o}, xo, 2048, 8, N, S_O, y, D_MODEL);
    else if (chain_opt_on() && o_na2_on() && !CORE_ON) {
      static const int once_o = std::fprintf(stderr, "MUSE_CHAIN_O_NA2 active\n"); (void)once_o;
      many<4, 2, 1>({&l.o}, xo, 2048, 8, N, S_O, y, D_MODEL);
    } else many<4, 1, 2>({&l.o}, xo, 2048, 8, N, S_O, y, D_MODEL); }
  void down(const Layer &l, int N) { if (N > NM) return rows({&l.down}, ff, FF, 39, N, S_D); if (N <= 8) many<1, 2, 1>({&l.down}, ff, FF, 39, N, S_D, y, D_MODEL); else if (N <= 16) many<2, 2, 2>({&l.down}, ff, FF, 39, N, S_D, y, D_MODEL); else many<4, 2, 2>({&l.down}, ff, FF, 39, N, S_D, y, D_MODEL); }
  template <int NT, int NA, int G> void many_epi(const Loaded &l, const half *i, int xs, int kt, int N, int split, float *out, int ys, int slot) {
    static const int once_e = std::fprintf(stderr, "MUSE_CHAIN_EPILOGUE_NVLINK active\n"); (void)once_e;
    Many a{}; a.t[0] = l.t; a.nt = 1; a.x = i; a.xs = xs; a.kt = kt; a.N = N; a.y = out; a.ys = ys;
    const dim3 g(l.t.mt / NA / G, 1, split);
    if (l.t.fmt == AFF4) k_many_chain_epi_aff4<NT, NA, G><<<g, 128 * G, 0, st>>>(a, (half *)tot, (half *)other->in[slot], epi_cnt);
    else if (l.t.fmt == AFF5) k_many_chain_epi_aff5<NT, NA, G><<<g, 128 * G, 0, st>>>(a, (half *)tot, (half *)other->in[slot], epi_cnt);
    else k_many_chain_epi<NT, NA, G><<<g, 128 * G, 0, st>>>(a, (half *)tot, (half *)other->in[slot], epi_cnt);
    CK(cudaEventRecord(ev[slot], st));
  }
  void o_epi(const Layer &l, int N, int slot) {
    if (N <= 8) many_epi<1, 2, 1>(l.o, xo, 2048, 8, N, S_O, y, D_MODEL, slot);
    else if (N <= 16) many_epi<2, 2, 1>(l.o, xo, 2048, 8, N, S_O, y, D_MODEL, slot);
    else many_epi<4, 1, 2>(l.o, xo, 2048, 8, N, S_O, y, D_MODEL, slot);
  }
  void down_epi(const Layer &l, int N, int slot) {
    if (N <= 8) many_epi<1, 2, 1>(l.down, ff, FF, 39, N, S_D, y, D_MODEL, slot);
    else if (N <= 16) many_epi<2, 2, 2>(l.down, ff, FF, 39, N, S_D, y, D_MODEL, slot);
    else many_epi<4, 2, 2>(l.down, ff, FF, 39, N, S_D, y, D_MODEL, slot);
  }
  void pair(const Layer &l, int N) { if (N > NM) { ReadJob j{{l.up.t, l.gate.t}, 2, x, D_MODEL, 26, N, ff, FF, 1.f}; const dim3 rg(78, (N + 127) / 128);
    if (l.up.t.fmt == AFF5) TWIN(rd5)<<<rg, 256, RD_MEM, st>>>(j); else TWINS(rd, true, half)<<<rg, 256, RD_MEM, st>>>(j); return; }
    Pair a{l.up.t, l.gate.t, x, D_MODEL, 26, N, ff, FF, 1.f}; int nt = N <= 8 ? 1 : N <= 16 ? 2 : 4; dim3 g(l.up.t.mt / 2, (N + nt * 8 - 1) / (nt * 8));
    if (nt == 1) go_pair<1>(g, st, a); else if (nt == 2) go_pair<2>(g, st, a); else go_pair<4>(g, st, a); }
  void tops(int N) { head_proj(N, false);
    if (chain_opt_on() && !CORE_ON) {
      if (ODDS) {
        k_top_odds_chain<KMAX><<<N, 256, 0, st>>>(lg, HV, id * HV, top, tl);
        CK(cudaMemcpyAsync(htop, top, N * sizeof(Top), cudaMemcpyDeviceToHost, st));
        CK(cudaMemcpyAsync(htl, tl, N * sizeof(TopList), cudaMemcpyDeviceToHost, st));
      } else {
        k_top_chain<<<N, 256, 0, st>>>(lg, HV, id * HV, top);
        CK(cudaMemcpyAsync(htop, top, N * sizeof(Top), cudaMemcpyDeviceToHost, st));
      }
      return;
    }
    k_top<<<N, 256, 0, st>>>(lg, HV, id * HV, top); CK(cudaMemcpyAsync(htop, top, N * sizeof(Top), cudaMemcpyDeviceToHost, st));
    if (ODDS) { d_top<KMAX><<<N, 256, 0, st>>>(lg, HV, id * HV, tl); CK(cudaMemcpyAsync(htl, tl, N * sizeof(TopList), cudaMemcpyDeviceToHost, st)); } }
  void fill_attn(const std::vector<Rows> &w, int N, int &b_win, int &b_glob, int &G_win, int &G_glob) {
    bool even = true, far = false;
    for (auto &e : w) even &= e.ids.size() % 8 == 0, far |= e.pos0 >= EDGE[1];
    G_win = (w.size() == 1 && N <= 16) ? 1 : 2;
    G_glob = (!even || !far) ? 2 : 4;
    auto build_tmpl = [&](bool global, int G, int &b_out) {
      Attn a{}; int row = 0, p = 0, b = 0;
      for (auto &e : w) {
        int n = e.ids.size(), T = e.pos0 + n, sg = !global ? RSEG : strip(e.pos0), ns = global ? (T + sg - 1) / sg : RCAP / sg;
        a.s[a.ns++] = {nullptr, nullptr, row, n, e.pos0, global ? 0 : RCAP, sg, ns, b, p, (n * NH + 32 * G - 1) / (32 * G)};
        b += (n * NH + 32 * G - 1) / (32 * G) * ns; p += ns * n * NH; row += n;
      }
      a.y = y; a.splits = S_Q; a.N = N; a.q = q; a.pm = pm; a.pl = pl; a.po = po; a.freq = global ? norope : rope; a.xo = xo;
      for (auto &e : w) a.tree |= !e.up.empty();
      if (a.tree) for (int i = 0; i < a.ns; i++) for (int r = 0; r < a.s[i].rows; r++) {
        const int up = r == 0 ? -1 : w[i].up.empty() ? r - 1 : w[i].up[r], o = a.s[i].row0;
        a.dep[o + r] = r ? a.dep[o + up] + 1 : 0; a.see[o + r] = (r ? a.see[o + up] : 0u) | 1u << r;
      }
      b_out = b; return a;
    };
    Attn win_a = build_tmpl(false, G_win, b_win);
    Attn glob_a = build_tmpl(true, G_glob, b_glob);
    for (int il = 0; il < LAYERS; il++) {
      Attn &dst = h_attn[il];
      dst = (il % 4 == 3) ? glob_a : win_a;
      Layer &l = L[il];
      for (int i = 0; i < dst.ns; i++) { dst.s[i].K = l.K[w[i].sess]; dst.s[i].V = l.V[w[i].sess]; }
    }
  }
  void attention_g(int il, int N, int G, int b) {
    static const int once_a = std::fprintf(stderr, "MUSE_CHAIN_ATTN active\n"); (void)once_a;
    k_prep_chain_g<<<N * 18, 128, 0, st>>>(d_attn, il);
    if (G == 1) k_attn_chain_g<1, NH, false><<<b, 128, sizeof(Score<1>), st>>>(d_attn, il);
    else if (G == 2) k_attn_chain_g<2, NH, false><<<b, 256, sizeof(Score<2>), st>>>(d_attn, il);
    else k_attn_chain_g<4, NH, false><<<b, 512, sizeof(Score<4>), st>>>(d_attn, il);
    k_out_g<<<N * NH, 128, 0, st>>>(d_attn, il);
  }
  void swap_pass_g(int N, int splits, int slot, uint32_t ep_off) {
    static const int once_mb = std::fprintf(stderr, "MUSE_CHAIN_MBOX active\n"); (void)once_mb;
    k_sum_mbox_chain_g<<<N * JB, 208, 0, st>>>(y, splits, N, (half *)tot, (half *)other->in[slot], other->mbox_flag[slot], d_ep_base + slot, ep_off);
  }
  void join_g(int N, int slot, const float *post, const float *pre, uint32_t ep_off) {
    static const int once_j = std::fprintf(stderr, "MUSE_CHAIN_JOIN active\n"); (void)once_j;
    Join j{tot, in[slot], 1, N, z, part, r, post, pre, x, 1.f};
    k_join1_mbox_chain_g<<<N * JB, 208, 0, st>>>(j, mbox_flag[slot], d_ep_base + slot, ep_off);
    k_join2_chain<<<N * JB, 208, 0, st>>>(j);
  }
  void fused_sum_join_g(int N, int splits, int slot, const float *post, const float *pre, uint32_t ep_off) {
    static const int once_mb = std::fprintf(stderr, "MUSE_CHAIN_MBOX active\n"); (void)once_mb;
    static const int once_j = std::fprintf(stderr, "MUSE_CHAIN_JOIN active\n"); (void)once_j;
    static const int once_fsj = std::fprintf(stderr, "MUSE_CHAIN_FUSED_SUM_JOIN active\n"); (void)once_fsj;
    Join j{tot, in[slot], 1, N, z, part, r, post, pre, x, 1.f};
    k_sum_join1_mbox_chain_impl<true><<<N * JB, 208, 0, st>>>(y, splits, (half *)other->in[slot], other->mbox_flag[slot], j, mbox_flag[slot], d_ep_base + slot, ep_off);
    k_join2_chain<<<N * JB, 208, 0, st>>>(j);
  }
  void fused_sum_join_pass(int N, int splits, int slot, const float *post, const float *pre, uint32_t epoch) {
    static const int once_mb = std::fprintf(stderr, "MUSE_CHAIN_MBOX active\n"); (void)once_mb;
    static const int once_j = std::fprintf(stderr, "MUSE_CHAIN_JOIN active\n"); (void)once_j;
    static const int once_fsj = std::fprintf(stderr, "MUSE_CHAIN_FUSED_SUM_JOIN active\n"); (void)once_fsj;
    Join j{tot, in[slot], 1, N, z, part, r, post, pre, x, 1.f};
    k_sum_join1_mbox_chain_impl<false><<<N * JB, 208, 0, st>>>(y, splits, (half *)other->in[slot], other->mbox_flag[slot], j, mbox_flag[slot], nullptr, epoch);
    k_join2_chain<<<N * JB, 208, 0, st>>>(j);
  }
  cudaGraphExec_t get_or_capture_pass_graph(const GraphKey &gk, const float *hr_src, const half *hx_src) {
    for (auto &e : graphs) if (e.k == gk) { e.used = ++graph_tick; return e.exec; }
    if (graphs.size() >= 32) {
      auto it = std::min_element(graphs.begin(), graphs.end(), [](const GraphEntry &a, const GraphEntry &b) { return a.used < b.used; });
      CK(cudaGraphExecDestroy(it->exec));
      graphs.erase(it);
    }
    cudaGraph_t graph = nullptr;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    CK(cudaMemcpyAsync(r, hr_src, (size_t)gk.N * D_MODEL * 4, cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(x, hx_src, (size_t)gk.N * D_MODEL * 2, cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(d_attn, h_attn, LAYERS * sizeof(Attn), cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(d_ep_base, h_ep_base, 2 * sizeof(uint32_t), cudaMemcpyHostToDevice, st));
    for (int i = 0; i < LAYERS; i++) {
      Layer &l = L[i];
      if (gk.tap) for (int t = 0; t < 5; t++) if (TAPS[t] == i) d_tap<<<dim3(gk.N, 26), 256, 0, st>>>(r, t, id, gk.N, feat);
      qkvg(l, gk.N);
      const bool global = (i % 4 == 3);
      attention_g(i, gk.N, global ? gk.G_glob : gk.G_win, global ? gk.b_glob : gk.b_win);
      o(l, gk.N);
      if (fused_sum_join_on()) fused_sum_join_g(gk.N, S_O, 0, l.p1, l.n2, (uint32_t)(i + 1));
      else { swap_pass_g(gk.N, S_O, 0, (uint32_t)(i + 1)); join_g(gk.N, 0, l.p1, l.n2, (uint32_t)(i + 1)); }
      pair(l, gk.N);
      down(l, gk.N);
      if (fused_sum_join_on()) fused_sum_join_g(gk.N, S_D, 1, l.p2, i + 1 < LAYERS ? L[i + 1].n1 : nout, (uint32_t)(i + 1));
      else { swap_pass_g(gk.N, S_D, 1, (uint32_t)(i + 1)); join_g(gk.N, 1, l.p2, i + 1 < LAYERS ? L[i + 1].n1 : nout, (uint32_t)(i + 1)); }
      if (i + 1 == LAYERS) tops(gk.N);
    }
    CK(cudaStreamEndCapture(st, &graph));
    cudaGraphExec_t exec = nullptr;
    CK(cudaGraphInstantiate(&exec, graph, 0));
    CK(cudaGraphDestroy(graph));
    graphs.push_back({gk, exec, ++graph_tick});
    return exec;
  }
};
static Card C[2], B[2]; static int PLACES = SESS + 1;      // serving needs no spare place
 static Src emb; static std::vector<float> npre0;
template <class T> static T *zero(size_t n) { return put<T>(nullptr, n * sizeof(T)); }
static float *vec(const std::string &n) { Src s = find(n); return put<float>(s.d, D_MODEL * 4); }
static void setup(int d) {
  Card &c = C[d]; c.id = d; CK(cudaSetDevice(d)); CK(cudaDeviceEnablePeerAccess(1 - d, 0)); { int lo, hi; CK(cudaDeviceGetStreamPriorityRange(&lo, &hi)); CK(cudaStreamCreateWithPriority(&c.st, 0, hi)); CK(cudaStreamCreateWithPriority(&c.st_dma, 0, hi)); } for (auto &e : c.ev) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming)); for (int a = 0; a < 2; a++) for (int b = 0; b < 2; b++) { CK(cudaEventCreateWithFlags(&c.ev_sum[a][b], cudaEventDisableTiming)); CK(cudaEventCreateWithFlags(&c.ev_dma[a][b], cudaEventDisableTiming)); }
  for (auto k : {k_attn<1, NH, false, false>, k_attn<1, NH, false, true>, k_attn_chain<1, NH, false>}) CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(Score<1>))); for (auto k : {k_attn<2, NH, false, false>, k_attn<2, NH, false, true>, k_attn_chain<2, NH, false>}) CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(Score<2>))); for (auto k : {k_attn<4, NH, false, false>, k_attn<4, NH, false, true>, k_attn_chain<4, NH, false>}) CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(Score<4>)));
  CK(cudaFuncSetAttribute(k_attn_chain_g<1, NH, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(Score<1>)));
  CK(cudaFuncSetAttribute(k_attn_chain_g<2, NH, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(Score<2>)));
  CK(cudaFuncSetAttribute(k_attn_chain_g<4, NH, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(Score<4>)));
  CK(cudaFuncSetAttribute(k_attn_deferv_chain<2, NH, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(Score<2>)));
  CK(cudaFuncSetAttribute(k_attn_deferv_chain<4, NH, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(Score<4>)));
  for (auto k : {k_read_attn<3, false>, k_read_attn<3, true>, k_read_attn_chain<3>}) CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(Score<3>)));
  for (auto k : {rd<false, float, false>, rd<false, float, true>, rd_chain<false, float>}) CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, RD_MEM)); for (auto k : {rd<true, half, false>, rd<true, half, true>, rd5<false>, rd5<true>, rd_chain<true, half>, rd5_chain}) CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, RD_MEM));
  size_t b0 = dev_bytes; int h = d * 2048, kv = d * 128, f0 = d * FF;
  for (int i = 0; i < LAYERS; i++) { std::string b = "blk." + std::to_string(i) + "."; Layer l;
    l.q = load(b + "attn_q.weight", h, h + 2048, 0, D_MODEL, 0); l.k = load(b + "attn_k.weight", kv, kv + 128, 0, D_MODEL, 2048); l.v = load(b + "attn_v.weight", kv, kv + 128, 0, D_MODEL, 2176);
    l.g = load(b + "attn_gate.weight", h, h + 2048, 0, D_MODEL, 2304); l.o = load(b + "attn_output.weight", 0, D_MODEL, h, h + 2048, 0);
    l.up = load(b + "ffn_up.weight", f0, f0 + FF, 0, D_MODEL, 0); l.gate = load(b + "ffn_gate.weight", f0, f0 + FF, 0, D_MODEL, 0); l.down = load(b + "ffn_down.weight", 0, D_MODEL, f0, f0 + FF, 0);
    if (!pair_ok(l.up.t, l.gate.t)) { puts("ffn_up and ffn_gate must both be 4-bit or both 5-bit"); exit(1); }
    maybe_interleave(l.up, l.gate, 26);
    l.n1 = vec(b + "attn_norm.weight"); l.p1 = vec(b + "post_attention_norm.weight"); l.n2 = vec(b + "ffn_norm.weight"); l.p2 = vec(b + "post_ffw_norm.weight"); c.L.push_back(l); }
  c.head = load("output.weight", d * HV, d * HV + HV, 0, D_MODEL, 0); c.nout = vec("output_norm.weight"); size_t wb = dev_bytes - b0;
  for (int i = 0; i < LAYERS; i++) for (int s = 0; s < (i % 4 != 3 ? PLACES : SESS); s++) {
    if (elastic && i % 4 == 3) {
      const int a = (i / 4) * 2;
      c.L[i].K[s] = reinterpret_cast<half *>(shared_kv.backing.ptr(d, s, a));
      c.L[i].V[s] = reinterpret_cast<half *>(shared_kv.backing.ptr(d, s, a + 1));
    } else {
      size_t n = (size_t)(i % 4 == 3 ? TMAX : RCAP) * HD;
      c.L[i].K[s] = zero<half>(n); c.L[i].V[s] = zero<half>(n);
    }
  }
  size_t kb = dev_bytes - b0 - wb;
  const int BR = NR; c.x = zero<half>(BR * D_MODEL); c.xo = zero<half>(BR * 2048); c.ff = zero<half>(BR * FF); c.q = zero<half>(BR * 2048); c.y = zero<float>((size_t)3 * BR * D_MODEL); c.tot = (float *)zero<SWAP>(BR * D_MODEL);
  for (auto &p : c.in) p = (float *)zero<SWAP>(BR * D_MODEL); for (auto &p : c.mbox_flag) p = zero<uint32_t>(BR * JB); c.epi_cnt = zero<uint32_t>(256); c.d_attn = zero<Attn>(LAYERS); c.d_ep_base = zero<uint32_t>(2); c.z = zero<float>(BR * D_MODEL); c.part = zero<float>(BR * JB * 6); c.r = zero<float>(BR * D_MODEL); size_t mp = (size_t)(TMAX / SEG + 2) * NR * NH; c.pm = zero<float>(mp); c.pl = zero<float>(mp); c.po = zero<float>(mp * HD);
  c.lg = zero<float>((size_t)S_H * DROWS * HV); c.top = zero<Top>(NM); double f[64]; for (int i = 0; i < 64; i++) f[i] = pow(500000., -2. * i / 128); c.rope = put<double>(f, 512); c.norope = zero<double>(64);
  CK(cudaMallocHost(&c.htop, NM * sizeof(Top))); CK(cudaMallocHost(&c.hr, NR * D_MODEL * 4)); CK(cudaMallocHost(&c.hx, NR * D_MODEL * 2)); CK(cudaMallocHost(&c.h_attn, LAYERS * sizeof(Attn))); CK(cudaMallocHost(&c.h_ep_base, 2 * sizeof(uint32_t)));
  if (elastic) printf("card %d: weights %.2f GB, fixed rings %.2f GB, work space %.2f GB\n", d, wb / 1e9, kb / 1e9, (dev_bytes - b0 - wb - kb) / 1e9);
  else printf("card %d: weights %.2f GB, memory for %d sessions of %d tokens %.2f GB, work space %.2f GB\n", d, wb / 1e9, SESS, TMAX, kb / 1e9, (dev_bytes - b0 - wb - kb) / 1e9);
}
// the cores: counted only while someone looks (MUSE_LIVE.cores), or with MUSE_CORES=1
static uint32_t *CORES[2]; static uint32_t CORE_N[2][128]; static long core_seen = 0;
static void cores(bool on, Card *P) {                        // on P's streams alone, which must have finished; the other lane may go on (a few of its blocks may be missed)
  for (int d = 0; d < 2; d++) { CK(cudaSetDevice(d)); if (!on) continue; if (!CORES[d]) { CK(cudaMalloc(&CORES[d], 512)); uint32_t *p = CORES[d]; CK(cudaMemcpyToSymbol(CORE, &p, sizeof p)); }
    if (CORE_ON) CK(cudaMemcpyAsync(CORE_N[d], CORES[d], 512, cudaMemcpyDeviceToHost, P[d].st)); CK(cudaMemsetAsync(CORES[d], 0, 512, P[d].st)); CK(cudaStreamSynchronize(P[d].st)); }
  if (on && CORE_ON) core_seen++; CORE_ON = on; if (!on) core_seen = 0;
}
static bool cores_wanted() { static const bool always = getenv("MUSE_CORES") && atoi(getenv("MUSE_CORES")); return always || watched(".cores"); }
static void cores_turn(Card *P) { static double looked = 0; static const bool test = getenv("MAPTEST"); if (test || now() - looked < 1) return; looked = now(); if (const bool y = cores_wanted(); y || CORE_ON) cores(y, P); }   // once a second
static bool LOOK = false; static float big_ff = 0, big_y = 0;
static void look(Card &c, int N) { CK(cudaSetDevice(c.id)); CK(cudaStreamSynchronize(c.st)); std::vector<half> h((size_t)N * FF); CK(cudaMemcpy(h.data(), c.ff, h.size() * 2, cudaMemcpyDeviceToHost)); for (auto e : h) { float a = fabsf((float)e); if (!(a <= big_ff)) big_ff = a; } }
static double lo_rms = 1e30, hi_abs = 0;
static void half_range(Card &c, int N) { CK(cudaStreamSynchronize(c.st)); std::vector<float> y((size_t)S_D * N * D_MODEL); CK(cudaMemcpy(y.data(), c.y, y.size() * 4, cudaMemcpyDeviceToHost));
  for (int n = 0; n < N; n++) { double s = 0; for (int i = 0; i < D_MODEL; i++) { double v = 0; for (int k = 0; k < S_D; k++) v += y[((size_t)k * N + n) * D_MODEL + i]; s += v * v; hi_abs = std::max(hi_abs, fabs(v)); } lo_rms = std::min(lo_rms, sqrt(s / D_MODEL)); } }
static bool TAP = false;
// A picture's rows are token numbers past the vocabulary: VOCAB + serial * 2048 + row, kept by see.cpp in the file MUSE_PICTURES.
constexpr int SLOTS = 256, SROWS = 2048;
static const float *picture_row(int id) {
  static const float *store = [] { const char *n = getenv("MUSE_PICTURES"); int fd = n ? open(n, O_RDONLY) : -1; if (fd < 0) return (const float *)nullptr; void *p = mmap(nullptr, (size_t)SLOTS * SROWS * D_MODEL * 4, PROT_READ, MAP_SHARED, fd, 0); return p == MAP_FAILED ? (const float *)nullptr : (const float *)p; }();
  const int k = id - VOCAB; return store ? store + ((size_t)(k / SROWS % SLOTS) * SROWS + k % SROWS) * D_MODEL : nullptr;
}
static void embed(Card &c, const std::vector<int> &ids) {     // embedding, norm, and the first layer's input
  const int N = ids.size();
#pragma omp parallel for num_threads(N > NM ? 32 : 8) schedule(static, 1)
  for (int n = 0; n < N; n++) {
    float *r = c.hr + (size_t)n * D_MODEL; half *x = c.hx + (size_t)n * D_MODEL; if (ids[n] < VOCAB) floats(emb, ids[n], 0, D_MODEL, r); else memcpy(r, picture_row(ids[n]), D_MODEL * 4);
    for (int k = 0; k < 2; k++) { double s = 0; for (int i = 0; i < D_MODEL; i++) s += (double)r[i] * r[i]; float c = 1 / sqrtf(s / D_MODEL + 1e-5f);
      if (k == 0) for (int i = 0; i < D_MODEL; i++) r[i] *= c; else for (int i = 0; i < D_MODEL; i++) x[i] = __float2half_rn(r[i] * c * npre0[i]); } }
}
// ASIDE: a chunk is on its way in lane B while others write in lane C, whose blocks go first (stream priority).
// Reading with two chunks on the way at once, on lanes with work space of their own. The later chunk enters a layer's memory only when the one before it
// has finished its attention there, so both see exactly what they would see alone. settle() before anything else touches the cards.
static cudaEvent_t KVE[2][2][LAYERS]; static int LANE = 0; static bool FLYING = false, ASIDE = false; static int STRIPE = getenv("MUSE_STRIPE") ? atoi(getenv("MUSE_STRIPE")) : 1;
static cudaStream_t FRONT[2], PLAIN[2];                      // lane C's two streams: ahead of lane B for writing, its equal for reading
static bool landed() { for (int d = 0; d < 2; d++) { cudaError_t e = cudaStreamQuery(B[d].st); if (e == cudaErrorNotReady) return false; CK(e); } return true; }
static void settle() { if (!FLYING || ASIDE) return; for (Card *P : {C, B}) for (int d = 0; d < 2; d++) { CK(cudaStreamSynchronize(P[d].st)); P[d].harvest(); } for (int d = 0; d < 2; d++) C[d].st = FRONT[d]; FLYING = false; }
static void setup_lane(int d) {
  size_t b0 = dev_bytes; CK(cudaSetDevice(d)); Card &c = B[d]; c = C[d]; c.graphs.clear(); c.tm = Stamps(); FRONT[d] = C[d].st; CK(cudaStreamCreateWithPriority(&PLAIN[d], 0, 0)); c.other = &B[1 - d]; CK(cudaStreamCreateWithPriority(&c.st, 0, 0)); for (auto &e : c.ev) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
  for (auto &l : KVE) for (auto &e : l[d]) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
  const size_t R = NR, mp = (size_t)(TMAX / SEG + 2) * NR * NH; c.x = zero<half>(R * D_MODEL); c.xo = zero<half>(R * 2048); c.ff = zero<half>(R * FF); c.q = zero<half>(R * 2048); c.y = zero<float>(3 * R * D_MODEL); c.tot = (float *)zero<SWAP>(R * D_MODEL);
  for (auto &p : c.in) p = (float *)zero<SWAP>(R * D_MODEL); c.z = zero<float>(R * D_MODEL); c.part = zero<float>(R * JB * 6); c.r = zero<float>(R * D_MODEL); c.pm = zero<float>(mp); c.pl = zero<float>(mp); c.po = zero<float>(mp * HD);
  c.feat = zero<half>(R * FEAT); CK(cudaMallocHost(&c.hr, R * D_MODEL * 4)); CK(cudaMallocHost(&c.hx, R * D_MODEL * 2)); printf("card %d: second reading lane %.2f GB\n", d, (dev_bytes - b0) / 1e9);
}
// ---- steering: a direction taken out of the running notes after every join, while reading and while writing ----
// MUSE_STEER names a file of 6,656 numbers (length 1). A request asks for it with "steer SHARE" at the end of its line; without that the plain kernels
// run. The memory of a conversation is made with one share, so the share belongs to the conversation: another share means reading again, and texts
// with different shares never copy from each other. MUSE_STEER_LAYERS="FIRST LAST": only after these layers.
struct Snap { int pos = -1; bool end = false; half *h[2] = {nullptr, nullptr}; };
struct Kept { std::vector<int> tok; std::vector<Snap> snap; float pull = 0; };
static Kept KEPT[SESS];
static void setup_steer() {
  if (!STEER) return; std::vector<float> v(D_MODEL); FILE *f = fopen(STEER, "rb"); if (!f || fread(v.data(), 4, D_MODEL, f) != (size_t)D_MODEL || fgetc(f) != EOF) { fprintf(stderr, "MUSE_STEER: %s does not hold %d numbers\n", STEER, D_MODEL); exit(2); } fclose(f);
  double n = 0; for (float e : v) n += (double)e * e; if (!(fabs(n - 1) < 1e-3)) { fprintf(stderr, "MUSE_STEER: length %.4f, not 1\n", sqrt(n)); exit(2); }
  if (const char *l = getenv("MUSE_STEER_LAYERS")) if (sscanf(l, "%d %d", &S_LO, &S_HI) != 2 || S_LO < 0 || S_HI < S_LO || S_HI >= LAYERS) { fprintf(stderr, "MUSE_STEER_LAYERS: \"FIRST LAST\", 0 to %d\n", LAYERS - 1); exit(2); }
  for (int d = 0; d < 2; d++) { CK(cudaSetDevice(d)); C[d].st_v = put<float>(v.data(), D_MODEL * 4); }
}
static Steer steering(const std::vector<Rows> &w, const Card &c) {      // whose rows are steered, and by how much; n = 0: nobody's
  Steer s{c.st_v}; bool any = false; int row = 0; if (!c.st_v) return s; if (w.size() > 4) abort();
  for (auto &e : w) { s.end[s.n] = row += e.ids.size(); any |= (s.pull[s.n++] = KEPT[e.sess].pull) != 0; } if (!any) s.n = 0; return s;
}
static void feed(const Rows &e, bool tap = false) {
  if (!FLYING) for (auto &c : C) CK(cudaStreamSynchronize(c.st));      // rings may still be on their way back from host memory
  const std::vector<Rows> w{e}; const int N = e.ids.size(), k = LANE; LANE ^= 1; Card *P = k ? B : C; if (!k) for (int d = 0; d < 2; d++) C[d].st = PLAIN[d]; for (int d = 0; d < 2; d++) { CK(cudaStreamSynchronize(P[d].st)); P[d].harvest(); } cores_turn(P); FLYING = true; embed(P[0], e.ids); static Turn turn; const bool stamp = turn.now_();
  auto both = [&](auto f) { for (int d = 0; d < 2; d++) { CK(cudaSetDevice(d)); f(P[d]); } };
  both([&](Card &c) { CK(cudaMemcpyAsync(c.r, P[0].hr, (size_t)N * D_MODEL * 4, cudaMemcpyHostToDevice, c.st)); CK(cudaMemcpyAsync(c.x, P[0].hx, (size_t)N * D_MODEL * 2, cudaMemcpyHostToDevice, c.st)); });
  both([&](Card &c) { c.sg = steering(w, c); c.start(1, N, stamp); });
  for (int i = 0; i < LAYERS; i++) { const bool last = i + 1 == LAYERS;
    both([&](Card &c) { Layer &l = c.L[i]; if (tap && !last) for (int t = 0; t < 5; t++) if (TAPS[t] == i) d_tap<<<dim3(N, 26), 256, 0, c.st>>>(c.r, t, c.id, N, c.feat); c.qkvg(l, N); c.mark(M_QKV, i); CK(cudaStreamWaitEvent(c.st, KVE[!k][c.id][i], 0)); c.attention(i, w, N, last); CK(cudaEventRecord(KVE[k][c.id][i], c.st)); c.mark(M_ATTN, i); if (!last) { c.o(l, N); c.mark(M_O, i); c.swap(N, N > NM ? S_OR : S_O, 0); c.mark(M_SWAP, i); } }); if (last) break;
    both([&](Card &c) { Layer &l = c.L[i]; c.join(N, 0, l.p1, l.n2, i); c.mark(M_JOIN, i); c.pair(l, N); c.mark(M_PAIR, i); c.down(l, N); c.mark(M_DOWN, i); c.swap(N, S_D, 1); c.mark(M_SWAP, i); });
    both([&](Card &c) { c.join(N, 1, c.L[i].p2, c.L[i + 1].n1, i); c.mark(M_JOIN, i); }); }
}
static std::vector<Top> pass(const std::vector<Rows> &w, bool want) {
  settle(); double ta = now(); std::vector<int> ids; for (auto &e : w) ids.insert(ids.end(), e.ids.begin(), e.ids.end()); const int N = ids.size();
  embed(C[0], ids);
  auto both = [&](auto f) { for (auto &c : C) { CK(cudaSetDevice(c.id)); f(c); } };
  static Turn turn; const bool stamp = turn.now_(); both([&](Card &c) { c.sg = steering(w, c); }); const bool steers = C[0].sg.n;
  static uint32_t MBOX_EPOCH[2] = {0, 0};
  const bool use_graph = !elastic && !steers && chain_opt_on() && !CORE_ON && nvlink_mbox_on() && cuda_graph_on() &&
                         want && N <= NM && STAGE == 63 && !LOOK && !stamp && C[0].d_attn && C[1].d_attn;
  if (use_graph) {
    static const int once_cg = std::fprintf(stderr, "MUSE_CHAIN_GRAPH active\n"); (void)once_cg;
    const uint32_t base0 = MBOX_EPOCH[0], base1 = MBOX_EPOCH[1];
    MBOX_EPOCH[0] += LAYERS; MBOX_EPOCH[1] += LAYERS;
    Card::GraphKey gk{};
    for (int d = 0; d < 2; d++) {
      int bw = 0, bg = 0, Gw = 0, Gg = 0;
      C[d].fill_attn(w, N, bw, bg, Gw, Gg);
      C[d].h_ep_base[0] = base0;
      C[d].h_ep_base[1] = base1;
      if (d == 0) gk = {N, bw, bg, Gw, Gg, TAP ? 1 : 0, ODDS ? 1 : 0};
    }
    double tb = now(); t_embed = tb - ta;
    cudaGraphExec_t ex[2];
    for (int d = 0; d < 2; d++) { CK(cudaSetDevice(d)); ex[d] = C[d].get_or_capture_pass_graph(gk, C[0].hr, C[0].hx); }
    for (int d = 0; d < 2; d++) { CK(cudaSetDevice(d)); CK(cudaGraphLaunch(ex[d], C[d].st)); }
    t_issue = now() - tb; for (auto &c : C) { CK(cudaStreamSynchronize(c.st)); c.harvest(); } cores_turn(C); std::vector<Top> t(N);
    for (size_t i = 0; i < t.size(); i++) { Top a = C[0].htop[i], b = C[1].htop[i]; if (b.a > a.a) std::swap(a, b); a.b = std::max(a.b, b.a); t[i] = a; } return t;
  }
  both([&](Card &c) { CK(cudaMemcpyAsync(c.r, C[0].hr, (size_t)N * D_MODEL * 4, cudaMemcpyHostToDevice, c.st)); CK(cudaMemcpyAsync(c.x, C[0].hx, (size_t)N * D_MODEL * 2, cudaMemcpyHostToDevice, c.st)); });
  both([&](Card &c) { c.start(0, N, stamp); });
  double tb = now(); t_embed = tb - ta;
  for (int i = 0; i < LAYERS; i++) {
    if (i + 1 == LAYERS && !want && STAGE == 63) { both([&](Card &c) { c.qkvg(c.L[i], N); c.attention(i, w, N, true); }); break; }   // reading: the last layer only has to remember
    // two landing places used in turn: a card is never more than one swap ahead
    const uint32_t ep0 = (STAGE & 8) && N <= NM ? ++MBOX_EPOCH[0] : 0;
    const uint32_t ep1 = (STAGE & 8) && N <= NM ? ++MBOX_EPOCH[1] : 0;
    const bool use_epi = chain_opt_on() && !CORE_ON && !nvlink_mbox_on() && epilogue_nvlink_on() && (STAGE == 63) && N <= NM && !LOOK && C[0].epi_cnt && C[1].epi_cnt;
    if (use_epi) {
      both([&](Card &c) { Layer &l = c.L[i]; if (TAP) for (int t = 0; t < 5; t++) if (TAPS[t] == i) d_tap<<<dim3(N, 26), 256, 0, c.st>>>(c.r, t, c.id, N, c.feat); c.qkvg(l, N); c.mark(M_QKV, i); c.attention(i, w, N); c.mark(M_ATTN, i); c.o_epi(l, N, 0); c.mark(M_O, i); });
      both([&](Card &c) { Layer &l = c.L[i]; c.join(N, 0, l.p1, l.n2, i); c.mark(M_JOIN, i); c.pair(l, N); c.mark(M_PAIR, i); c.down_epi(l, N, 1); c.mark(M_DOWN, i); });
      both([&](Card &c) { c.join(N, 1, c.L[i].p2, i + 1 < LAYERS ? c.L[i + 1].n1 : c.nout, i); c.mark(M_JOIN, i); if (i + 1 == LAYERS && want) { c.tops(N); c.mark(M_HEAD, i); } });
      continue;
    }
    const bool fsj = !steers && chain_opt_on() && !CORE_ON && nvlink_mbox_on() && fused_sum_join_on() && (STAGE & 8) && N <= NM && ep0 != 0 && !LOOK;
    if (fsj) {
      both([&](Card &c) { Layer &l = c.L[i]; if (TAP) for (int t = 0; t < 5; t++) if (TAPS[t] == i) d_tap<<<dim3(N, 26), 256, 0, c.st>>>(c.r, t, c.id, N, c.feat); if (STAGE & 1) c.qkvg(l, N); c.mark(M_QKV, i); if (STAGE & 2) c.attention(i, w, N); c.mark(M_ATTN, i); if (STAGE & 4) c.o(l, N); c.mark(M_O, i); c.fused_sum_join_pass(N, S_O, 0, l.p1, l.n2, ep0); c.mark(M_JOIN, i); if (STAGE & 16) c.pair(l, N); c.mark(M_PAIR, i); if (STAGE & 32) c.down(l, N); c.mark(M_DOWN, i); c.fused_sum_join_pass(N, S_D, 1, l.p2, i + 1 < LAYERS ? c.L[i + 1].n1 : c.nout, ep1); c.mark(M_JOIN, i); if (i + 1 == LAYERS && want) { c.tops(N); c.mark(M_HEAD, i); } });
      continue;
    }
    both([&](Card &c) { Layer &l = c.L[i]; if (TAP) for (int t = 0; t < 5; t++) if (TAPS[t] == i) d_tap<<<dim3(N, 26), 256, 0, c.st>>>(c.r, t, c.id, N, c.feat); if (STAGE & 1) c.qkvg(l, N); c.mark(M_QKV, i); if (STAGE & 2) c.attention(i, w, N); c.mark(M_ATTN, i); if (STAGE & 4) c.o(l, N); c.mark(M_O, i); if (STAGE & 8) c.swap_pass(N, N > NM ? S_OR : S_O, 0, ep0); c.mark(M_SWAP, i); });
    both([&](Card &c) { Layer &l = c.L[i]; if (STAGE & 8) c.join(N, 0, l.p1, l.n2, i, true, ep0); c.mark(M_JOIN, i); if (STAGE & 16) c.pair(l, N); c.mark(M_PAIR, i); if (LOOK) look(c, N); if (STAGE & 32) c.down(l, N); c.mark(M_DOWN, i); if (STAGE & 8) c.swap_pass(N, S_D, 1, ep1); c.mark(M_SWAP, i); if (LOOK) half_range(c, N); });
    both([&](Card &c) { if (STAGE & 8) c.join(N, 1, c.L[i].p2, i + 1 < LAYERS ? c.L[i + 1].n1 : c.nout, i, true, ep1); c.mark(M_JOIN, i); if (i + 1 == LAYERS && want) { c.tops(N); c.mark(M_HEAD, i); } });
  }
  t_issue = now() - tb; for (auto &c : C) { CK(cudaStreamSynchronize(c.st)); c.harvest(); } cores_turn(C); std::vector<Top> t(want ? N : 0);
  for (size_t i = 0; i < t.size(); i++) { Top a = C[0].htop[i], b = C[1].htop[i]; if (b.a > a.a) std::swap(a, b); a.b = std::max(a.b, b.a); t[i] = a; } return t;
}
// ---- drafter ----
static Src s_pred, s_succ; static constexpr int MASK = 201818; static double t_draft = 0, t_pass = 0, t_inject = 0;
static void setup_draft(int d) {
  Card &c = C[d]; CK(cudaSetDevice(d)); size_t b0 = dev_bytes; int h = d * 2048, kv = d * 512, f0 = d * FF; for (auto k : {k_attn<2, 4, true, false>, k_attn<2, 4, true, true>, k_attn_chain<2, 4, true>}) CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(Score<2>)));
  auto raw = [](const std::string &n, int k) { Src s = find(n); return put<float>(s.d, (size_t)k * 4); }; std::vector<float> nq, nk;
  for (int i = 0; i < DL; i++) { std::string b = "blk." + std::to_string(i) + "."; DLayer l;
    l.ca = load(b + "attn_conv_proj.weight", 0, CONV, 0, D_MODEL, 0); l.cf = load(b + "ffn_conv_proj.weight", 0, CONV, 0, D_MODEL, 0); l.q = load(b + "attn_q.weight", h, h + 2048, 0, D_MODEL, 0); l.k = load(b + "attn_k.weight", kv, kv + 512, 0, D_MODEL, 2048); l.v = load(b + "attn_v.weight", kv, kv + 512, 0, D_MODEL, 2560);
    l.o = load(b + "attn_output.weight", 0, D_MODEL, h, h + 2048, 0); l.up = load(b + "ffn_up.weight", f0, f0 + FF, 0, D_MODEL, 0); l.gate = load(b + "ffn_gate.weight", f0, f0 + FF, 0, D_MODEL, 0); l.down = load(b + "ffn_down.weight", 0, D_MODEL, f0, f0 + FF, 0);
    maybe_interleave(l.up, l.gate, 26);
    l.ba = raw(b + "attn_conv_base", 4 * D_MODEL); l.bf = raw(b + "ffn_conv_base", 4 * D_MODEL); l.na = vec(b + "attn_norm.weight"); l.nf = vec(b + "ffn_norm.weight"); const float *w = (const float *)find(b + "attn_q_norm.weight").d; nq.insert(nq.end(), w, w + HD); w = (const float *)find(b + "attn_k_norm.weight").d; nk.insert(nk.end(), w, w + HD); c.D.push_back(l); }
  c.fc = load("fc.weight", 0, D_MODEL, d * FEAT, d * FEAT + FEAT, 0); if (d == 0) c.sel = load("selector_hidden.weight", 0, 256, 0, D_MODEL, 0); c.nenc = vec("enc.output_norm.weight"); c.ndout = vec("output_norm.weight"); c.nq = put<float>(nq.data(), nq.size() * 4); c.nk = put<float>(nk.data(), nk.size() * 4);
  size_t m = (size_t)PLACES * DL * 4 * DCAP * HD; c.KD = zero<half>(m); c.VD = zero<half>(m); c.feat = zero<half>((size_t)NR * FEAT); c.x2 = zero<half>(DROWS * D_MODEL); c.dyn = zero<float>(DROWS * CONV); c.anchor = zero<float>(SESS * D_MODEL); c.tl = zero<TopList>(DROWS);
  std::vector<float> mk(D_MODEL); floats(emb, MASK, 0, D_MODEL, mk.data()); c.maskrow = put<float>(mk.data(), D_MODEL * 4); CK(cudaMallocHost(&c.htl, DROWS * sizeof(TopList))); CK(cudaMallocHost(&c.han, SESS * D_MODEL * 4)); CK(cudaMallocHost(&c.hgate, DROWS * 256 * 4));
  if (d == 0) { s_pred = find("selector_predecessor.weight"); s_succ = find("selector_successor.weight"); } printf("card %d: drafter %.2f GB\n", d, (dev_bytes - b0) / 1e9);
}
template <class Fn> static void both(Fn f) { for (auto &c : C) { CK(cudaSetDevice(c.id)); f(c); } }
static void wait_other(Card &c, int slot) { CK(cudaStreamWaitEvent(c.st, c.other->ev[slot], 0)); }
static void inject(const std::vector<Rows> &w, int at = 0, Card *P = C) {           // rows of the last pass(), whose residuals are in feat from row `at` on
  auto both = [&](auto f) { for (int d = 0; d < 2; d++) { CK(cudaSetDevice(d)); f(P[d]); } };
  DPrep a{}; int N = 0; for (auto &e : w) for (size_t i = 0; i < e.ids.size(); i++) { a.m.pos[N] = e.pos0 + i; a.m.sess[N++] = e.sess; }
  both([&](Card &c) { c.any({c.fc.t}, c.feat + (size_t)at * FEAT, FEAT, 65, N, 3, c.y, D_MODEL); if (chain_opt_on() && !CORE_ON) c.swap(N, 3, 0); else c.sum_swap(N, 3, 0); });
  both([&](Card &c) { wait_other(c, 0);
    if (chain_opt_on() && draft_vec_on() && !CORE_ON) d_norm_chain<<<N, 416, 0, c.st>>>((SWAP *)c.tot, (SWAP *)c.in[0], c.nenc, c.x);
    else d_norm<<<N, 512, 0, c.st>>>((SWAP *)c.tot, (SWAP *)c.in[0], c.nenc, c.x); std::vector<Table> t; for (int i = 0; i < DL; i++) { Table k = c.D[i].k.t, v = c.D[i].v.t; k.out = i * 1024; v.out = i * 1024 + 512; t.push_back(k); t.push_back(v); }
    c.any(t, c.x, D_MODEL, 26, N, 1, c.y, DL * 1024); DPrep b = a; b.y = c.y; b.splits = 1; b.N = N; b.ys = DL * 1024; b.kv_at = 0; b.layer = 0; b.q = nullptr; b.K = c.KD; b.V = c.VD; b.nq = c.nq; b.nk = c.nk; b.freq = c.rope; d_prep<<<dim3(N * 8, DL), 128, 0, c.st>>>(b); });
  both([&](Card &c) { CK(cudaEventRecord(c.ev[1], c.st)); }); both([&](Card &c) { wait_other(c, 1); });    // the next swap may land in the same place
}
struct Dice { float t = 0, p = 1; int k = KMAX; uint64_t seed = 0; };
// The dice: every word at every place has its own random number, made from the seed alone. Muse takes the word whose log odds + number is largest, which
// picks each word with exactly its odds. The drafter guesses with ITS odds and the SAME numbers, so where the two agree about the odds they agree about
// the word, however even the race. The text depends on Muse and the seed only.
static double luck_of(uint64_t seed, int pos, int id) {
  uint64_t z = seed + 0x9E3779B97F4A7C15ull * (uint64_t)(pos + 1); auto mix = [](uint64_t z) { z = (z ^ z >> 30) * 0xBF58476D1CE4E5B9ull; z = (z ^ z >> 27) * 0x94D049BB133111EBull; return z ^ z >> 31; };
  z = mix(mix(z) + 0xD1B54A32D192ED03ull * (uint64_t)(id + 1)); return -log(-log(((z >> 11) + 0.5) * 0x1p-53));
}
static const int SHARED = getenv("MUSE_DICE") ? atoi(getenv("MUSE_DICE")) : 1;     // 0: the drafter bets on its best word
struct Ask { int sess, pos, last; Dice dice; };
struct Guess { std::vector<int> up;                          // up: 0 follows the last known word, n the nth guess; empty: one line
  std::vector<int> id; std::vector<float> p, lead; };          // p: how likely the drafter thinks all guesses so far are right
static const int BRANCH = getenv("MUSE_BRANCH") ? atoi(getenv("MUSE_BRANCH")) : 1;   // 0: one line of guesses
// Rival guesses, likeliest first, all from one run of the drafter: its last layer scores a word by the word before it, so another line costs a few products.
static void grow(const Ask &w, int s, int B, const std::vector<std::vector<std::pair<float, int>>> &cand, Guess &g) {
  struct Node { int up, depth, id, rank; float p; }; std::vector<Node> open, got; open.reserve(64); got.reserve(32); static const float SH[4] = {0, 0.36f, 0.12f, 0.06f};
  // Cache dequantized s_succ rows per depth (avoids re-dequantizing the same 16 candidates 10-20x per tree!)
  bool q_ready[DB] = {};
  float q_cache[DB][TOPN][256];
  auto expand = [&](int up, int depth, int last, float p) {
    if (depth >= B - 1) return;
    const auto &t = cand[depth]; const int m = t.size();
    float P[256], sc[TOPN];
    floats(s_pred, last, 0, 256, P);
    const int n = s * B + depth + 1;
    const float *hg = C[0].hgate + n * 256;
    for (int k = 0; k < 256; k++) P[k] *= hg[k];
    if (!q_ready[depth]) {
      for (int j = 0; j < m; j++) floats(s_succ, t[j].second, 0, 256, q_cache[depth][j]);
      q_ready[depth] = true;
    }
    float best = -1e30f;
    for (int j = 0; j < m; j++) {
      const float *Q = q_cache[depth][j];
      float v = t[j].first;
      for (int k = 0; k < 256; k++) v += P[k] * Q[k];
      sc[j] = v; best = std::max(best, v);
    }
    int o[TOPN]; for (int j = 0; j < m; j++) o[j] = j; std::sort(o, o + m, [&](int a, int b) { return sc[a] > sc[b]; });
    double all = 0, in = 0; for (int j = 0; j < m; j++) all += exp((sc[j] - best) / w.dice.t);
    std::pair<double, int> al[TOPN]; int nal = 0;
    for (int j = 0; j < std::min(m, w.dice.k) && (j == 0 || in < w.dice.p * all); j++) {
      const int c = o[j]; in += exp((sc[c] - best) / w.dice.t);
      al[nal++] = {-(sc[c] / w.dice.t + luck_of(w.dice.seed, w.pos + depth, t[c].second)), t[c].second};
    }
    std::sort(al, al + nal); const float lead = nal > 1 ? std::min(al[1].first - al[0].first, 30.) : 30.f, f = 0.94f - 0.65f * expf(-0.37f * lead);
    for (int r = 0; r < std::min<int>(4, nal); r++) open.push_back({up, depth, al[r].second, r, p * (r ? (1 - f) * SH[r] : f)});
  };
  expand(-1, 0, w.last, 1); while (!open.empty() && got.size() < 31) { size_t b = 0; for (size_t i = 1; i < open.size(); i++) if (open[i].p > open[b].p) b = i; Node n = open[b]; open.erase(open.begin() + b); got.push_back(n); expand(got.size() - 1, n.depth + 1, n.id, n.p); }
  g.id.clear(), g.p.clear(), g.up.clear(); for (auto &n : got) g.id.push_back(n.id), g.p.push_back(n.p), g.up.push_back(n.up + 1);
}
static double LONG = 0;
static std::vector<Guess> draft(const std::vector<Ask> &w, int B = DB) { settle(); LONG = 0; for (auto &e : w) LONG += e.pos / 1e3 / w.size();   // B - 1 guesses for each session
  const int S = w.size(), N = S * B; DPrep a{}; for (int s = 0; s < S; s++) { floats(emb, w[s].last, 0, D_MODEL, C[0].han + (size_t)s * D_MODEL); for (int i = 0; i < B; i++) a.m.pos[s * B + i] = w[s].pos + i, a.m.sess[s * B + i] = w[s].sess; }
  both([&](Card &c) { CK(cudaMemcpyAsync(c.anchor, C[0].han, (size_t)S * D_MODEL * 4, cudaMemcpyHostToDevice, c.st));
    if (chain_opt_on() && draft_vec_on() && !CORE_ON) { static const int once_dv2 = std::fprintf(stderr, "MUSE_CHAIN_DRAFT_VEC active\n"); (void)once_dv2; d_start_chain<<<N, 416, 0, c.st>>>(c.anchor, c.maskrow, c.D[0].na, c.r, c.x, B); }
    else d_start<<<N, 512, 0, c.st>>>(c.anchor, c.maskrow, c.D[0].na, c.r, c.x, B); });
  for (int i = 0; i < DL; i++) {
    both([&](Card &c) { DLayer &l = c.D[i]; c.any({l.ca.t}, c.x, D_MODEL, 26, N, 1, c.dyn, CONV);
      if (chain_opt_on() && !CORE_ON) d_conv_chain<<<dim3(N, 13), 128, 0, c.st>>>(c.x, c.dyn, l.ba, c.x2, B);
      else d_conv<<<dim3(N, 26), 256, 0, c.st>>>(c.x, c.dyn, l.ba, c.x2, B);
      c.any({l.q.t, l.k.t, l.v.t}, c.x2, D_MODEL, 26, N, 2, c.y, 3072);
      DPrep b = a; b.y = c.y; b.splits = 2; b.N = N; b.ys = 3072; b.kv_at = 2048; b.layer = i; b.q = c.q; b.K = c.KD; b.V = c.VD; b.nq = c.nq; b.nk = c.nk; b.freq = c.rope; d_prep<<<N * 24, 128, 0, c.st>>>(b);
      Attn t{}; int bl = 0, p = 0, ns = DCAP / RSEG; for (int s = 0; s < S; s++) for (int j = 0; j < 4; j++) { size_t m = d_mem(w[s].sess, i, j); t.s[t.ns++] = {c.KD + m, c.VD + m, j * N + s * B, B, w[s].pos, DCAP, RSEG, ns, bl, p, 1}; bl += ns; p += ns * B * 4; }
      t.N = N; t.q = c.q; t.pm = c.pm; t.pl = c.pl; t.po = c.po; t.xo = c.xo;
      if (chain_opt_on() && !CORE_ON) {
        static const int once_da = std::fprintf(stderr, "MUSE_CHAIN_DRAFT_ATTN active\n"); (void)once_da;
        k_attn_chain<2, 4, true><<<bl, 256, sizeof(Score<2>), c.st>>>(t);
      } else TWINS(k_attn, 2, 4, true)<<<bl, 256, sizeof(Score<2>), c.st>>>(t);
      d_out<<<N * 16, 128, 0, c.st>>>(t, N, B); c.any({l.o.t}, c.xo, 2048, 8, N, 2, c.y, D_MODEL);
      if (chain_opt_on() && !CORE_ON) c.swap(N, 2, 0); else c.sum_swap(N, 2, 0); });
    both([&](Card &c) { DLayer &l = c.D[i]; wait_other(c, 0);
      if (chain_opt_on() && draft_vec_on() && !CORE_ON) d_post_chain<<<N, 416, 0, c.st>>>((SWAP *)c.tot, (SWAP *)c.in[0], c.dyn, l.ba, l.nf, c.r, c.x, B);
      else d_post<<<N, 512, 0, c.st>>>((SWAP *)c.tot, (SWAP *)c.in[0], c.dyn, l.ba, l.nf, c.r, c.x, B); c.any({l.cf.t}, c.x, D_MODEL, 26, N, 1, c.dyn, CONV);
      if (chain_opt_on() && !CORE_ON) d_conv_chain<<<dim3(N, 13), 128, 0, c.st>>>(c.x, c.dyn, l.bf, c.x2, B);
      else d_conv<<<dim3(N, 26), 256, 0, c.st>>>(c.x, c.dyn, l.bf, c.x2, B);
      Pair q{l.up.t, l.gate.t, c.x2, D_MODEL, 26, N, c.ff, FF, 1.f};
      if (chain_opt_on() && head_opt_on() && !CORE_ON && N > 32) {
        ReadJob rj{{l.up.t, l.gate.t}, 2, c.x2, D_MODEL, 26, N, c.ff, FF, 1.f};
        if (l.up.t.fmt == AFF5) k_draft64_chain<true, AFF5, half><<<dim3((l.up.t.mt + 3) / 4, (N + 63) / 64, 1), 256, RD64_MEM, c.st>>>(rj);
        else k_draft64_chain<true, AFF4, half><<<dim3((l.up.t.mt + 3) / 4, (N + 63) / 64, 1), 256, RD64_MEM, c.st>>>(rj);
      } else {
        int nt = (chain_opt_on() && head_opt_on() && N <= 8) ? 1 : (N <= 16 ? 2 : 4);
        dim3 g(l.up.t.mt / 2, (N + nt * 8 - 1) / (nt * 8));
        if (nt == 1) go_pair<1>(g, c.st, q); else if (nt == 2) go_pair<2>(g, c.st, q); else go_pair<4>(g, c.st, q);
      }
      c.any({l.down.t}, c.ff, FF, 39, N, 3, c.y, D_MODEL);
      if (chain_opt_on() && !CORE_ON) c.swap(N, 3, 1); else c.sum_swap(N, 3, 1); });
    both([&](Card &c) { DLayer &l = c.D[i]; wait_other(c, 1);
      if (chain_opt_on() && draft_vec_on() && !CORE_ON) d_post_chain<<<N, 416, 0, c.st>>>((SWAP *)c.tot, (SWAP *)c.in[1], c.dyn, l.bf, i + 1 < DL ? c.D[i + 1].na : c.ndout, c.r, c.x, B);
      else d_post<<<N, 512, 0, c.st>>>((SWAP *)c.tot, (SWAP *)c.in[1], c.dyn, l.bf, i + 1 < DL ? c.D[i + 1].na : c.ndout, c.r, c.x, B); });
  }
  both([&](Card &c) { c.head_proj(N, true);
    if (chain_opt_on() && !CORE_ON) d_top_chain<TOPN><<<N, 256, 0, c.st>>>(c.lg, HV, c.id * HV, c.tl);
    else d_top<TOPN><<<N, 256, 0, c.st>>>(c.lg, HV, c.id * HV, c.tl);
    CK(cudaMemcpyAsync(c.htl, c.tl, N * sizeof(TopList), cudaMemcpyDeviceToHost, c.st));
    if (c.id == 0) { c.any({c.sel.t}, c.x, D_MODEL, 26, N, 1, c.y, 256); CK(cudaMemcpyAsync(c.hgate, c.y, N * 1024, cudaMemcpyDeviceToHost, c.st)); } });
  for (auto &c : C) CK(cudaStreamSynchronize(c.st));
  std::vector<Guess> out(S);
#pragma omp parallel for num_threads(S) if(chain_opt_on() && S > 1)
  for (int s = 0; s < S; s++) { std::vector<float> P(256), Q(256); const bool many = BRANCH && SHARED && w[s].dice.t > 0; std::vector<std::vector<std::pair<float, int>>> cand; int last = w[s].last; for (int i = 1; i < B; i++) { int n = s * B + i; std::vector<std::pair<float, int>> t; for (auto &c : C) { auto &l = c.htl[n]; if (l.n > TOPCAP) { puts("candidate list full"); exit(1); } for (int k = 0; k < l.n; k++) t.push_back({l.e[k].v, l.e[k].id}); }
      int m = std::min<int>(TOPN, t.size()); std::partial_sort(t.begin(), t.begin() + m, t.end(), [](auto &a, auto &b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
      if (many) { t.resize(m); cand.push_back(t); continue; }
      floats(s_pred, last, 0, 256, P.data()); for (int k = 0; k < 256; k++) P[k] *= C[0].hgate[n * 256 + k]; float best = -INFINITY, sc[TOPN], sum = 0; int id = -1;
      for (int j = 0; j < m; j++) { floats(s_succ, t[j].second, 0, 256, Q.data()); float v = t[j].first; for (int k = 0; k < 256; k++) v += P[k] * Q[k]; sc[j] = v; if (v > best) best = v, id = t[j].second; }
      for (int j = 0; j < m; j++) sum += expf(sc[j] - best);
      if (const Dice &dc = w[s].dice; SHARED && dc.t > 0) {        // the same dice as roll(): keep what holds P of the odds, then odds and luck
        static const float SOFT = getenv("MUSE_SOFT") ? atof(getenv("MUSE_SOFT")) : 1; const float dt = dc.t * SOFT;      // the drafter is surer than it should be
        std::vector<int> o(m); for (int j = 0; j < m; j++) o[j] = j; std::sort(o.begin(), o.end(), [&](int a, int b) { return sc[a] > sc[b]; }); double all = 0, in = 0; for (int j = 0; j < m; j++) all += exp((sc[j] - best) / dt);
        double b1 = -1e30, b2 = -1e30; for (int j = 0; j < std::min(m, dc.k) && (j == 0 || in < dc.p * all); j++) { const int c = o[j]; in += exp((sc[c] - best) / dt); const double v = sc[c] / dt + luck_of(dc.seed, w[s].pos + i - 1, t[c].second); if (v > b1) b2 = b1, b1 = v, id = t[c].second; else b2 = std::max(b2, v); }
        const float lead = std::min(b1 - b2, 30.); out[s].lead.push_back(lead); sum = 1 / (0.94f - 0.65f * expf(-0.37f * lead)); }          // how often the two agreed at such a lead, measured
      out[s].id.push_back(id); out[s].p.push_back((i > 1 ? out[s].p.back() : 1.f) / sum); last = id; }
    if (many) grow(w[s], s, B, cand, out[s]); }
  return out;
}
// Shares the rows of a pass by confidence: units of 4 rows (what an attention block takes), 8, 16 or 32 in all, whichever promises most tokens a second
static const int TUNE = getenv("MUSE_TUNE") ? atoi(getenv("MUSE_TUNE")) : 3;
static const int MS = getenv("MUSE_MS") ? atoi(getenv("MUSE_MS")) : 2;           // 2: whole rounds as measured on 23 December and what length adds, 1: without length, 0: the older table
// mean length of the conversations drafted for, in thousands: a row costs 3.1 us more for each (13 layers, attn_bench)
static double ms_of(int S, int rows) { if (MS) return (MS > 1 ? 0.0031 * rows * LONG : 0) + (rows <= 8 ? 18.1 : rows <= 16 ? 21.5 : 29.4) + (S ? 2.1 + 1.1 * S : 0.3); return TUNE ? (rows <= 8 ? 22.5 : rows <= 16 ? 25.8 : 33.0) + (S ? 2.0 + 1.9 * S : 0.3) : (rows <= 8 ? 23.5 : rows <= 16 ? 27.8 : 36.5) + (S > 1 ? 8.0 : S ? 4.0 : 0.3); }   // S: sessions the drafter worked for
static std::vector<int> share(const std::vector<Guess> &g, int drafted) {
  const int S = g.size(); std::vector<int> best(S, 4); double top = 0;
  for (int total : {8, 16, 32}) { if (total < 4 * S) continue; std::vector<int> n(S, 4); double e = 0; auto gain = [&](int s, int from) { double v = 0; for (int i = from; i < from + 4; i++) v += i ? g[s].p[i - 1] : 1; return v; }; for (int s = 0; s < S; s++) e += gain(s, 0);
    for (int left = total / 4 - S; left > 0; left--) { int b = -1; double bv = 0; for (int s = 0; s < S; s++) if (n[s] <= (int)g[s].id.size() - 3 && gain(s, n[s]) > bv) bv = gain(s, n[s]), b = s; if (b < 0) break; n[b] += 4; e += bv; }
    if (e / ms_of(drafted, total) > top) top = e / ms_of(drafted, total), best = n; }
  return best;
}
// Guesses copied from the session's own text: the longest earlier place that ends like the text does now, and what came after it there.
static int COPY = 16;                                      // shortest match worth using (shorter ones guess worse than the drafter); 0: off
struct Finder {
  std::vector<int> t, prev; std::unordered_map<uint64_t, int> head;
  void add(int id) { t.push_back(id); int n = t.size(); prev.push_back(-1); if (n < 4) return; uint64_t h = 0; for (int i = n - 4; i < n; i++) h = h * 0x9E3779B97F4A7C15ull + t[i] + 1; auto e = head.emplace(h, n - 1); if (!e.second) { prev[n - 1] = e.first->second; e.first->second = n - 1; } }
  int find(Guess &g, int most) const {                     // length of the match; ties go to the latest place
    int n = t.size(), best = 0, at = -1; if (n < 5) return 0; int p = prev[n - 1]; for (int c = 0; p >= 0 && c < 128; p = prev[p], c++) { int m = 0; while (m < 64 && p - m >= 0 && t[p - m] == t[n - 1 - m]) m++; if (m > best) best = m, at = p; if (best == 64) break; }
    if (best < std::max(COPY, 4)) return 0; g.id.clear(); g.p.clear(); float q = 1; for (int i = 0; i < most && at + 1 + i < n; i++) { q *= sure(best + i); g.id.push_back(t[at + 1 + i]); g.p.push_back(q); } return g.id.size() >= 3 ? best : 0; }
  static float sure(int m) { return m < 8 ? .65f : m < 16 ? .50f : m < 32 ? .90f : .97f; }
};
struct Case { std::vector<int> p, g; }; static std::vector<std::vector<int>> *TEXTS = nullptr;
static int KNOWN = 0;                                      // tokens of every prompt that are already in the session memory
static int CHUNK = NR;
// ---- only read what is new ----
// The global layers remember every position, so going back costs them nothing. The window layers and the drafter keep a ring of 2,560, so a session can
// step back a little by itself; for more, copies of the rings lie in host memory: one at the end of every prompt and one every SNAP tokens.
constexpr int SNAP = 16384, SNAPS = 12, BACK = RCAP - WINDOW - DB * 2;
static bool CACHE = false; static int n_read = 0, n_from = 0; static double t_read = 0;
static void ring_copy(Card &c, int sess, half *h, bool save) {
  auto cp = [&](half *d, size_t n) { CK(save ? cudaMemcpyAsync(h, d, n * 2, cudaMemcpyDeviceToHost, c.st) : cudaMemcpyAsync(d, h, n * 2, cudaMemcpyHostToDevice, c.st)); h += n; };
  for (int i = 0; i < LAYERS; i++) if (i % 4 != 3) { cp(c.L[i].K[sess], (size_t)RCAP * HD); cp(c.L[i].V[sess], (size_t)RCAP * HD); }
  size_t b = d_mem(1, 0, 0); cp(c.KD + b * sess, b); cp(c.VD + b * sess, b);
}
static std::vector<Snap> SPARE;                               // memory of copies nobody needs now
constexpr size_t SNAP_BYTES = ((size_t)LAYERS / 4 * 3 * 2 * RCAP * HD + 2 * (size_t)DL * 4 * DCAP * HD) * 2;
static void snapshot(int sess, int pos, bool end) { settle();
  auto &v = KEPT[sess].snap; for (auto &e : v) if (e.pos == pos) { e.end |= end; return; }
  Snap n; int old = -1; for (int i = 0; i < (int)v.size(); i++) if (v[i].pos < 0) old = i; if (old >= 0) { n = v[old]; v.erase(v.begin() + old); }
  else if ((int)v.size() < SNAPS && !SPARE.empty()) { n = SPARE.back(); SPARE.pop_back(); }
  else if ((int)v.size() < SNAPS) for (int d = 0; d < 2; d++) { CK(cudaSetDevice(d)); if (SNAP_BYTES != ((size_t)LAYERS / 4 * 3 * 2 * RCAP * HD + 2 * d_mem(1, 0, 0)) * 2) abort(); CK(cudaMallocHost(&n.h[d], SNAP_BYTES)); }
  else { std::sort(v.begin(), v.end(), [](auto &a, auto &b) { return a.pos < b.pos; }); int best = 0, gap = 1 << 30; for (int i = 0; i + 2 < SNAPS; i++) { int g = v[i + 1].pos - (i ? v[i - 1].pos : 0); if (g < gap) gap = g, best = i; } n = v[best]; v.erase(v.begin() + best); }
  n.pos = pos; n.end = end; both([&](Card &c) { ring_copy(c, sess, n.h[c.id], true); }); for (auto &c : C) CK(cudaStreamSynchronize(c.st)); v.push_back(n);
}
static int resume(int sess, const std::vector<int> &p) { settle();      // how many tokens of p this session already holds, rings put right
  Kept &k = KEPT[sess]; int same = 0, most = std::min<int>(k.tok.size(), p.size() - 1); while (same < most && k.tok[same] == p[same]) same++;
  for (auto &e : k.snap) if (e.pos > same) e.pos = -1;                               // of a text that is gone
  int at = 0; if ((int)k.tok.size() - same <= BACK) at = same; else { Snap *b = nullptr; for (auto &e : k.snap) if (e.pos > 0 && (!b || e.pos > b->pos)) b = &e; if (b) { at = b->pos; both([&](Card &c) { ring_copy(c, sess, b->h[c.id], false); }); } }
  k.tok.assign(p.begin(), p.begin() + at); return at;
}
static int STOP = 0;                                         // where others will copy this session from (0: nowhere): the drafter needs the 2,100 before it as well
static void chunk(int sess, const std::vector<int> &p, int i, int n, bool lanes) {    // rows i to i + n of a prompt; the drafter gets its last 2,100
  const int np = p.size(); auto near = [&](int x) { return x > np - 2100 || (x > STOP - 2100 && x <= STOP); }; const bool tap = near(i + n); Rows r{sess, i, {p.begin() + i, p.begin() + i + n}}; Card *P = C; TAP = tap; if (lanes) { P = LANE ? B : C; feed(r, tap); } else pass({r}, false);
  if (tap) for (int k = 0; k < n; k += NM) { int m = std::min(NM, n - k); if (near(i + k + m)) inject({{sess, i + k, {p.begin() + i + k, p.begin() + i + k + m}}}, k, P); } TAP = true;
}
static void read_prompt(int sess, const std::vector<int> &p) {
  double t0 = now(); int np = p.size(), from = CACHE ? resume(sess, p) : KNOWN; for (int i = from, n; i < np - 1; i += n) { n = std::min(CHUNK, np - 1 - i); if (CACHE) n = std::min(n, SNAP - i % SNAP); chunk(sess, p, i, n, STRIPE);
    if (CACHE && (i + n) % SNAP == 0) snapshot(sess, i + n, false); }
  if (CACHE) { snapshot(sess, np - 1, true); KEPT[sess].tok.assign(p.begin(), p.end() - 1); }
  settle(); TAP = true; n_from = from; n_read = np - 1 - from; t_read = now() - t0; }
// session `to` continues from `from`: the window memories (Muse's and the drafter's) and, unless n is 0, n tokens of the global layers.
// Going back needs n = 0 only: global slots past the end are never read, but a window that has moved on has lost its oldest tokens.
static void copy_session(int from, int to, int n) { settle();
  both([&](Card &c) { auto cp = [&](half *d, const half *s, size_t b) { CK(cudaMemcpyAsync(d, s, b, cudaMemcpyDeviceToDevice, c.st)); };
    for (int i = 0; i < LAYERS; i++) { bool g = i % 4 == 3; if (g && !n) continue; size_t b = (size_t)(g ? (n + 7) / 8 * 8 : RCAP) * HD * 2; cp(c.L[i].K[to], c.L[i].K[from], b); cp(c.L[i].V[to], c.L[i].V[from], b); }
    size_t b = d_mem(1, 0, 0); cp(c.KD + b * to, c.KD + b * from, b * 2); cp(c.VD + b * to, c.VD + b * from, b * 2); });
  for (auto &c : C) CK(cudaStreamSynchronize(c.st));
}
// writes `want` tokens for each session: draft, check `rows` rows a session in one pass, keep what Muse itself would have said
static bool write(const std::vector<Case> &cs, const std::vector<int> &which, int rows, int want) {
  static const int END = getenv("END") ? atoi(getenv("END")) : -1; struct St { int pos, last; std::vector<int> out; bool done = false; }; /* END: the token that ends an answer */ std::vector<St> s; for (size_t i = 0; i < which.size(); i++) { auto &p = cs[which[i]].p; read_prompt(i, p); s.push_back({(int)p.size() - 1, p.back(), {}}); }
  std::vector<Finder> fi(s.size()); if (COPY && !rows) for (size_t i = 0; i < s.size(); i++) for (int id : cs[which[i]].p) fi[i].add(id); int cseen[5] = {}, cright[5] = {}, copied = 0;
  int passes = 0, turns = 0, seen[10] = {}, right[10] = {}; double td = 0, tp = 0, ti = 0, t0 = now();
  for (;;) { std::vector<Ask> ask; std::vector<int> who; for (size_t i = 0; i < s.size(); i++) if (!s[i].done && (int)s[i].out.size() < want) ask.push_back({(int)i, s[i].pos, s[i].last}), who.push_back(i); if (ask.empty()) break;
    double a = now(); std::vector<Guess> d(who.size()); std::vector<int> ml(who.size(), 0); std::vector<Ask> need; for (size_t i = 0; i < who.size(); i++) { if (COPY && !rows) ml[i] = fi[who[i]].find(d[i], NM - 1 - 4 * ((int)who.size() - 1)); if (!ml[i]) need.push_back(ask[i]); }
    if (!need.empty()) { auto g = draft(need); for (size_t i = 0, k = 0; i < who.size(); i++) if (!ml[i]) d[i] = g[k++]; } copied += who.size() - need.size();
    double b = now(); std::vector<int> nr = rows ? std::vector<int>(who.size(), rows) : share(d, need.size()), at; for (size_t i = 0; i < who.size() && !rows; i++) nr[i] = std::min(nr[i], to_edge(s[who[i]].pos)); int N = 0;
    std::vector<Rows> w; for (size_t i = 0; i < who.size(); i++) { Rows r{who[i], s[who[i]].pos, {s[who[i]].last}}; r.ids.insert(r.ids.end(), d[i].id.begin(), d[i].id.begin() + nr[i] - 1); w.push_back(r); at.push_back(N); N += nr[i]; }
    auto t = pass(w, true); double e = now(); inject(w); passes++; turns += who.size(); td += b - a; tp += e - b;
    for (size_t i = 0; i < who.size(); i++) { St &x = s[who[i]]; int k = 0; for (;; k++) { int id = t[at[i] + k].id; x.out.push_back(id); x.last = id; if (id == END) { x.done = true; break; } if (COPY && !rows) fi[who[i]].add(id); if (ml[i]) { if (k + 1 < nr[i]) { int m = ml[i] + k, b = m < 8 ? 0 : m < 16 ? 1 : m < 32 ? 2 : m < 64 ? 3 : 4; cseen[b]++; cright[b] += d[i].id[k] == id; } } else if (k + 1 < DB) { float q = d[i].p[k] / (k ? d[i].p[k - 1] : 1.f); if (k + 1 < nr[i]) { int b = std::min(9, (int)(q * 10)); seen[b]++; right[b] += d[i].id[k] == id; } } if (k + 1 >= nr[i] || d[i].id[k] != id) break; } x.pos += k + 1; } ti += now() - e; }
  for (auto &c : C) CK(cudaStreamSynchronize(c.st)); double el = now() - t0; size_t n = 0;
  if (CACHE) for (size_t i = 0; i < s.size(); i++) { auto t = cs[which[i]].p; t.insert(t.end(), s[i].out.begin(), s[i].out.end()); t.resize(s[i].pos); KEPT[i].tok = t; } bool ok = true; int match = 0, of = 0;
  for (size_t i = 0; i < s.size(); i++) { n += s[i].out.size(); auto &g = cs[which[i]].g; int m = 0; while (m < (int)g.size() && m < (int)s[i].out.size() && s[i].out[m] == g[m]) m++; match += m; of += std::min(g.size(), s[i].out.size()); }
  if (TEXTS) for (auto &x : s) TEXTS->push_back(x.out); printf("%zu session(s), %2d rows each (0: shared by confidence): %4zu tokens in %.2f s = %.1f tok/s; %.2f tokens a session and pass; draft %.2f ms, pass %.2f, feed %.2f; same as the reference up to its first difference: %d of %d\n", s.size(), rows, n, el, n / el, (double)n / turns, td / passes * 1e3, tp / passes * 1e3, ti / passes * 1e3, match, of); if (!rows) { printf("  drafter's confidence and how often it was right:"); for (int b = 0; b < 10; b++) if (seen[b]) printf(" %d%%+ %d of %d;", b * 10, right[b], seen[b]); if (COPY) printf(" copied guesses in %d of %d turns, right by match length 6+ %d/%d, 8+ %d/%d, 16+ %d/%d, 32+ %d/%d, 64+ %d/%d", copied, turns, cright[0], cseen[0], cright[1], cseen[1], cright[2], cseen[2], cright[3], cseen[3], cright[4], cseen[4]); puts(""); } fflush(stdout); return ok;
}
// ---- serving: the line protocol of serve/backend_pipe.py on stdin and stdout ----
//   in:  "SLOT N id... MAX [TEMPERATURE TOP_P TOP_K SEED]" (a blank line ends a submission), "SLOT cancel"     out: "caps cancel join reject", "SLOT id", "SLOT end stop|length|cancel"
// Random picks: temperature, then the best K (64 at most), then the smallest set holding P of the odds. The random number depends only on the
// seed and the place in the text, so neither guesses nor other sessions change what a seed writes. A guess counts only if it equals the pick.
static float LSCALE = 1, LCAP = 0;                       // the head's raw scores become scale, then cap * tanh(x / cap); the order never changes, the odds do
static float MARGIN = 0;                                  // by how much the last pick won
static int roll(int row, const Dice &d, int pos) {
  struct E { float v; int id; }; std::vector<E> e; for (auto &c : C) { const TopList &l = c.htl[row]; for (int i = 0; i < std::min(l.n, TOPCAP); i++) e.push_back({l.e[i].v, l.e[i].id}); }
  const int k = std::min<int>(e.size(), std::max(1, std::min(d.k, KMAX))); std::partial_sort(e.begin(), e.begin() + k, e.end(), [](const E &a, const E &b) { return a.v > b.v || (a.v == b.v && a.id < b.id); });
  auto real = [](double v) { v *= LSCALE; return LCAP > 0 ? LCAP * tanh(v / LCAP) : v; };
  std::vector<double> w(k); double all = 0; for (int i = 0; i < k; i++) all += w[i] = exp((real(e[i].v) - real(e[0].v)) / d.t);
  int n = 0; double in = 0; while (n < k && (n == 0 || in < d.p * all)) in += w[n++];
  int best = 0; double top = -1e300, two = -1e300; for (int i = 0; i < n; i++) { const double v = log(w[i]) + luck_of(d.seed, pos, e[i].id); if (v > top) two = top, top = v, best = i; else two = std::max(two, v); }
  double edge = 1e9, cum = 0; for (int i = 0; i < k; i++) { cum += w[i]; if (i + 1 < n + 1) edge = std::min(edge, fabs(cum / all - d.p)); } MARGIN = std::min(top - two, edge * 10); return e[best].id;   // or how near the cut at P was to falling elsewhere
}
struct Live { float pull = 0; int stop = 0; Live *lead = nullptr; float luck = 8; Dice dice; int slot, sess = -1, max = 0, i = 0, from = 0, pos = 0, last = 0, made = 0, turns = 0; std::vector<int> p; Finder f; bool reading = true, over = false; double t0 = 0, t1 = 0; };
static uint64_t used[SESS], tick = 0;
static int common(const std::vector<int> &a, const std::vector<int> &b) { int n = std::min(a.size(), b.size() - 1), i = 0; while (i < n && a[i] == b[i]) i++; return i; }
static int reach(const Kept &k, const std::vector<int> &p, float pull) { if (k.pull != pull) return 0;     // where resume() would start, without touching anything
  int same = common(k.tok, p); if ((int)k.tok.size() - same <= BACK) return same; int at = 0; for (auto &e : k.snap) if (e.pos <= same) at = std::max(at, e.pos); return at;
}
// Parking: a conversation that must give up its place on the cards waits in system memory. The global layers' keys and values go to 16 MB pieces,
// the window rings are its last copies (snapshots). MUSE_PARK_GB: how much memory, half of the machine's if not given, 0 for none.
struct Parked { Kept k; std::vector<char *> piece[2]; uint64_t used = 0; size_t bytes() const { return (piece[0].size() + piece[1].size()) * PIECE + k.snap.size() * 2 * SNAP_BYTES; } static constexpr size_t PIECE = 16 << 20; };
static std::vector<Parked> PARKED; static std::vector<char *> PIECES;
// ---- live status for a monitor: MUSE_LIVE names a file (best in /dev/shm) that is replaced at most 20 times a second. Numbers only, never any text. ----
static const char *LIVEFILE = getenv("MUSE_LIVE");
struct Pulse { long read = 0, wrote = 0, rounds = 0, offered = 0, hit = 0, turns = 0, seq = 0; double draft = 0, check = 0; int rows = 0, writers = 0; std::vector<std::array<long, 4>> rd; std::vector<std::pair<long, std::string>> ev; };
static Pulse PU;
static void say(const char *fmt, ...) {                                // one line in the log, and one in the monitor
  char b[400]; va_list a; va_start(a, fmt); vsnprintf(b, sizeof b, fmt, a); va_end(a); fprintf(stderr, "[muse] %s\n", b); if (!LIVEFILE) return;
  for (char *c = b; *c; c++) if (*c == '"' || *c == '\\' || (unsigned char)*c < 32) *c = ' '; PU.ev.push_back({++PU.seq, b}); if (PU.ev.size() > 40) PU.ev.erase(PU.ev.begin());
}
static size_t park_limit() { static const size_t n = [] { const char *e = getenv("MUSE_PARK_GB"); return e ? (size_t)(atof(e) * 1e9) : (size_t)sysconf(_SC_PHYS_PAGES) * sysconf(_SC_PAGESIZE) / 2; }(); return n; }
static void piece_copy(int sess, int n, std::vector<char *> (&piece)[2], bool save) {   // the first n tokens of the global layers
  const size_t b = (size_t)(n + 7) / 8 * 8 * HD * 2, P = Parked::PIECE;
  both([&](Card &c) { size_t at = 0; for (int i = 3; i < LAYERS; i += 4) for (half *m : {c.L[i].K[sess], c.L[i].V[sess]}) for (size_t o = 0; o < b;) {
    size_t g = std::min(b - o, P - at % P); char *h = piece[c.id][at / P] + at % P, *d = (char *)m + o; CK(save ? cudaMemcpyAsync(h, d, g, cudaMemcpyDeviceToHost, c.st) : cudaMemcpyAsync(d, h, g, cudaMemcpyHostToDevice, c.st)); o += g; at += g; } });
}
static void drop(Parked &p) { for (auto &v : p.piece) { PIECES.insert(PIECES.end(), v.begin(), v.end()); v.clear(); } for (auto &e : p.k.snap) SPARE.push_back(e); p.k = {}; }
static void park(int sess) { settle();                                 // afterwards the place is empty
  Kept &k = KEPT[sess]; const int n = k.tok.size(); const double t = now(); const size_t need = ((size_t)(n + 7) / 8 * 8 * HD * 2 * (LAYERS / 4 * 2) + Parked::PIECE - 1) / Parked::PIECE;
  if (n < 1024 || need * 2 * Parked::PIECE + 8 * SNAP_BYTES > park_limit()) { k.tok.clear(); for (auto &e : k.snap) e.pos = -1; return; }
  snapshot(sess, n, true); Parked p; p.used = used[sess]; p.k.tok = std::move(k.tok); p.k.pull = k.pull; k.tok.clear();
  std::sort(k.snap.begin(), k.snap.end(), [](auto &a, auto &b) { return a.pos < b.pos; }); std::vector<Snap> good; for (auto &e : k.snap) (e.pos > 0 ? good : SPARE).push_back(e); k.snap.clear();
  for (size_t i = 0; i < good.size(); i++) (i == 0 || i + 3 >= good.size() ? p.k.snap : SPARE).push_back(good[i]);      // the earliest copy serves new texts with the same beginning
  auto bytes = [&] { size_t b = need * 2 * Parked::PIECE + p.k.snap.size() * 2 * SNAP_BYTES; for (auto &e : PARKED) b += e.bytes(); return b; };
  while (!PARKED.empty() && bytes() > park_limit()) { auto o = std::min_element(PARKED.begin(), PARKED.end(), [](auto &a, auto &b) { return a.used < b.used; }); say("forgot a parked text of %zu tokens", o->k.tok.size()); drop(*o); PARKED.erase(o); }
  for (int d = 0; d < 2; d++) while (p.piece[d].size() < need) { if (PIECES.empty()) { char *h; CK(cudaMallocHost(&h, Parked::PIECE)); PIECES.push_back(h); } p.piece[d].push_back(PIECES.back()); PIECES.pop_back(); }
  piece_copy(sess, n, p.piece, true); for (auto &c : C) CK(cudaStreamSynchronize(c.st)); PARKED.push_back(std::move(p)); say("parked session %d: %d tokens in %.2f s, %zu parked, %.1f GB", sess, n, now() - t, PARKED.size(), [] { size_t b = 0; for (auto &e : PARKED) b += e.bytes(); return b; }() / 1e9);
}
static void unpark(int at, int sess, const std::vector<int> &text, int n) {   // into an empty place: all of it, or a copy of its first n tokens if the text goes another way soon
  Parked &p = PARKED[at]; Kept &k = KEPT[sess]; const double t = now(); const int len = p.k.tok.size(); const bool whole = n >= len / 2;
  // A short follow-up may refer to a much longer parked prefix. A partial
  // restore without a matching ring snapshot would corrupt the continuation.
  if (elastic && whole && shared_kv.budget.blocks(len) > shared_kv.mapped[sess]) return;
  // pieces are laid out for len tokens; a copy of the beginning reads the start of each layer's part
  const size_t b = (size_t)(len + 7) / 8 * 8 * HD * 2, g = (size_t)((whole ? len : n) + 7) / 8 * 8 * HD * 2, P = Parked::PIECE;
  both([&](Card &c) { size_t part = 0; for (int i = 3; i < LAYERS; i += 4) for (half *m : {c.L[i].K[sess], c.L[i].V[sess]}) { for (size_t o = 0; o < g;) { size_t a = part + o, z = std::min(g - o, P - a % P); CK(cudaMemcpyAsync((char *)m + o, p.piece[c.id][a / P] + a % P, z, cudaMemcpyHostToDevice, c.st)); o += z; } part += b; } });
  const int want = whole ? len : n; for (auto &e : p.k.snap) if (e.pos == want) both([&](Card &c) { ring_copy(c, sess, e.h[c.id], false); }); for (auto &c : C) CK(cudaStreamSynchronize(c.st));
  if (whole) { for (auto &e : k.snap) SPARE.push_back(e); k = std::move(p.k); p.k = {}; drop(p); PARKED.erase(PARKED.begin() + at); }
  else { p.used = ++tick; k.tok.assign(text.begin(), text.begin() + n); snapshot(sess, n, true); }
  say("%s parked text into session %d: %d tokens in %.2f s", whole ? "brought back a" : "copied the beginning of a", sess, want, now() - t);
}
static void borrow(int src, int to, const std::vector<int> &p, int n) {    // the first n tokens of p, which session src holds (n from reach())
  Kept &a = KEPT[src], &b = KEPT[to]; const bool live = (int)a.tok.size() - n <= BACK;
  copy_session(src, to, n); if (!live) for (auto &e : a.snap) if (e.pos == n) both([&](Card &c) { ring_copy(c, to, e.h[c.id], false); }); for (auto &c : C) CK(cudaStreamSynchronize(c.st)); b.tok.assign(p.begin(), p.begin() + n); snapshot(to, n, true);
}
// Called only at scheduler boundaries, never from inside overlapped decode.
// settle() alone does not cover all DMA, speculative writes and other streams.
static void drain_kv() {
  assert(!ASIDE);
  settle();
  both([](Card &) { CK(cudaDeviceSynchronize()); });
}
static void release_unused(const std::vector<Live> &live) {
  bool busy[SESS] = {};
  for (auto &l : live) if (l.sess >= 0 && !l.over) busy[l.sess] = true;
  bool drained = false;
  for (int s = 0; s < SESS; ++s) if (!busy[s]) {
    const int keep = shared_kv.budget.blocks(int(KEPT[s].tok.size()));
    if (shared_kv.mapped[s] <= keep) continue;
    if (!drained) { drain_kv(); drained = true; }
    shared_kv.trim(s, keep);
  }
}
static void voice_hold(const char *cmd, const std::vector<Live> &live, FILE *out) {
  // Local pipe only. Both numbers are absolute MiB on the respective GPU.
  unsigned long x, y; char trailing;
  if (sscanf(cmd, "voice %lu %lu %c", &x, &y, &trailing) != 2 || x > 65536 || y > 65536) {
    fputs("voice invalid\n", out); return;
  }
  bool busy[SESS] = {};
  for (auto &l : live) if (l.sess >= 0 && !l.over) busy[l.sess] = true;
  const muse_kv::Bytes hold{x * muse_kv::MiB, y * muse_kv::MiB};
  drain_kv();
  if (!shared_kv.reserve(hold, busy, used, park)) fputs("voice busy\n", out);
  else fprintf(out, "voice ready %d\n", shared_kv.budget.capacity());
}
static muse_kv::Result place(Live &l, const std::vector<Live> &all) { settle();  // the free session that holds most of this text, unless a parked or a busy one holds clearly more
  bool busy[SESS] = {}; for (auto &e : all) if (e.sess >= 0) busy[e.sess] = true; int best = -1, bn = -1, lru = -1, src, sn, pi, pn;
  for (int s = 0; s < SESS; s++) if (!busy[s]) { int n = reach(KEPT[s], l.p, l.pull); if (n > bn) bn = n, best = s; if (lru < 0 || used[s] < used[lru]) lru = s; }
  auto look = [&] { src = pi = -1; sn = pn = 0; for (int s = 0; s < SESS; s++) if (s != best) { int n = reach(KEPT[s], l.p, l.pull); if (n > sn) sn = n, src = s; } for (size_t i = 0; i < PARKED.size(); i++) { int n = reach(PARKED[i].k, l.p, l.pull); if (n > pn) pn = n, pi = i; } };
  const int want = elastic ? shared_kv.budget.blocks(int(l.p.size()) + l.max) : 0;
  if (elastic) {
    auto status = shared_kv.check(want, busy);
    if (status != muse_kv::Result::ready) return status;
  }
  look();
  // a text that shares only its beginning (system prompt, tools) must not wipe out a long conversation
  const bool replace = bn < (int)KEPT[best].tok.size() / 2 || std::max(sn, pn) > bn + 256;
  if (replace) best = lru;
  if (elastic) {
    drain_kv();
    auto status = shared_kv.grant(best, want, busy, used, park);
    if (status != muse_kv::Result::ready) return status;
  }
  if (replace) { park(best); KEPT[best].pull = l.pull; look();
    if (pn > sn && pn > 256) unpark(pi, best, l.p, pn);
    else if (sn > 256) borrow(src, best, l.p, sn); }
  if (Kept &k = KEPT[best]; k.pull != l.pull) { k.tok.clear(); for (auto &e : k.snap) e.pos = -1; k.pull = l.pull; }      // its memory was made with another share
  l.sess = best; used[best] = ++tick; l.i = l.from = resume(best, l.p); for (int id : l.p) l.f.add(id); l.pos = l.p.size() - 1; l.last = l.p.back(); l.reading = l.i < l.pos;
  if (elastic) shared_kv.trim(best, want);
  return muse_kv::Result::ready;
}
static int some(const Live &l) { return std::min({CHUNK, (int)l.p.size() - 1 - l.i, SNAP - l.i % SNAP}); }
// Texts that begin alike and are read at the same time (workers started together: same system prompt, tools and files): the one that is furthest reads
// the common part, the others wait and copy it at its last whole piece, so that all pieces, and with them the rounding, stay as if each had read alone. MUSE_TOGETHER=0: everybody reads for himself.
static void together(std::vector<Live> &live) {
  static const bool on = !getenv("MUSE_TOGETHER") || atoi(getenv("MUSE_TOGETHER")); auto reads = [](const Live &l) { return !l.over && l.sess >= 0 && l.reading; };
  for (auto &l : live) l.stop = 0, l.lead = nullptr;
  if (!on) return;
  auto whole = [](const Kept &k, const std::vector<int> &p) { const int same = common(k.tok, p), at = same - same % CHUNK; if ((int)k.tok.size() - at <= BACK) return at; int b = 0; for (auto &e : k.snap) if (e.pos <= same && e.pos % CHUNK == 0) b = std::max(b, e.pos); return b; };
  for (auto &l : live) if (reads(l)) {
    int src = -1, n = l.i + 256; for (auto &e : live) if (&e != &l && !e.over && e.sess >= 0 && e.pull == l.pull) { int m = whole(KEPT[e.sess], l.p); if (m > n) n = m, src = e.sess; }
    const int have = src >= 0 ? n : l.i; int most = 0;               // somebody who is there already and reads on in common text is worth waiting for
    for (auto &e : live) if (&e != &l && reads(e) && e.pull == l.pull && (e.i > have || (e.i == have && (src >= 0 || &e < &l)))) { const int c = std::min(common(e.p, l.p), e.pos); if (e.i + some(e) <= c && c > l.i + 256 && c > most) most = c, l.lead = &e; }
    if (l.lead || src < 0) continue;
    settle(); const double t = now(); borrow(src, l.sess, l.p, n); say("slot %d copied %d tokens that session %d had just read, %.2f s", l.slot, n - l.i, src, now() - t); l.from += n - l.i; l.i = n; if (l.i >= l.pos) { l.reading = false; l.t1 = now(); } }
  for (auto &l : live) if (l.lead) { Live &e = *l.lead; const int c = std::min(common(e.p, l.p), e.pos); if (!e.stop || c < e.stop) e.stop = c; }
}
static void booked(Live &l, int n) {                         // a chunk of n is in: remember it
  const int np = l.p.size(), i = l.i; l.i += n; PU.read += n; auto &t = KEPT[l.sess].tok; t.insert(t.end(), l.p.begin() + i, l.p.begin() + i + n); if (l.i % SNAP == 0) snapshot(l.sess, l.i, false); if (l.i == np - 1) { snapshot(l.sess, l.i, true); l.reading = false; l.t1 = now(); }
}
static void read_some(Live &l, bool lanes) { const int n = some(l); STOP = l.stop; chunk(l.sess, l.p, l.i, n, lanes); booked(l, n); }   // one chunk of a prompt
static void pulse(const std::vector<Live> &live, bool now_please = false) {
  if (!LIVEFILE) return; static double last = 0; const double t = now(); if (!now_please && t - last < 0.05) return; last = t;
  static const double born = t; static const std::string tmp = std::string(LIVEFILE) + ".new"; FILE *f = fopen(tmp.c_str(), "w"); if (!f) return;
  fprintf(f, "{\"v\":1,\"t\":%.3f,\"up\":%.1f,\"read\":%ld,\"wrote\":%ld,\"rounds\":%ld,\"offered\":%ld,\"hit\":%ld,\"turns\":%ld,\"draft_ms\":%.2f,\"check_ms\":%.2f,\"rows\":%d,\"writers\":%d,\"cap\":%d,\"sess\":[", t, t - born, PU.read, PU.wrote, PU.rounds, PU.offered, PU.hit, PU.turns, PU.draft, PU.check, PU.rows, PU.writers, window_tokens);
  for (int i = 0; i < SESS; i++) fprintf(f, "%s%zu", i ? "," : "", KEPT[i].tok.size()); fputs("],\"parked\":[", f); size_t b = 0; for (size_t i = 0; i < PARKED.size(); i++) { b += PARKED[i].bytes(); fprintf(f, "%s%zu", i ? "," : "", PARKED[i].k.tok.size()); }
  fprintf(f, "],\"parked_gb\":%.2f,\"park_gb\":%.1f,\"live\":[", b / 1e9, park_limit() / 1e9); bool one = false;
  for (auto &l : live) { if (l.over) continue; fprintf(f, "%s{\"slot\":%d,\"sess\":%d,\"state\":\"%s\",\"prompt\":%zu,\"i\":%d,\"from\":%d,\"made\":%d,\"max\":%d,\"rounds\":%d,\"temp\":%.2f,\"age\":%.2f,\"wrote_s\":%.2f}", one ? "," : "", l.slot, l.sess, l.sess < 0 ? "wait" : l.reading ? "read" : "write", l.p.size(), l.i, l.from, l.made, l.max, l.turns, l.dice.t, t - l.t0, l.reading ? 0. : t - l.t1); one = true; }
  if (elastic) {
    const auto &b = shared_kv.budget;
    fprintf(f, "],\"elastic\":{\"solo_blocks\":%d,\"gpu_blocks\":%d,\"block_tokens\":%d,\"block_bytes_per_gpu\":%zu,\"budget_blocks\":%d,\"mapped_blocks\":%d,\"voice_mib\":[%zu,%zu],\"lanes\":[",
            b.solo_blocks, b.capacity(), b.block_tokens, b.block_bytes, std::max(b.capacity(), shared_kv.used()), shared_kv.used(), b.voice[0] / muse_kv::MiB, b.voice[1] / muse_kv::MiB);
    for (int i = 0; i < SESS; ++i) fprintf(f, "%s%d", i ? "," : "", shared_kv.mapped[i]);
    fputs("]},\"rd\":[", f);
  } else fputs("],\"rd\":[", f);
  for (size_t i = 0; i < PU.rd.size(); i++) fprintf(f, "%s[%ld,%ld,%ld,%ld]", i ? "," : "", PU.rd[i][0], PU.rd[i][1], PU.rd[i][2], PU.rd[i][3]);
  fputs("],\"ev\":[", f); for (size_t i = 0; i < PU.ev.size(); i++) fprintf(f, "%s[%ld,\"%s\"]", i ? "," : "", PU.ev[i].first, PU.ev[i].second.c_str());
  auto row = [&](const float *v, int n) { fputc('[', f); for (int i = 0; i < n; i++) fprintf(f, "%s%.0f", i ? "," : "", v[i]); fputc(']', f); }; fputs("],\"map\":{", f);      // microseconds of the last measured pass, a list for each card
  const char *kind[2] = {"write", "read"}; for (int k = 0; k < 2; k++) { const Seen &s = SEEN[k]; fprintf(f, "%s\"%s\":{\"n\":%ld,\"rows\":%d,\"us\":[", k ? "," : "", kind[k], s.n, s.rows); row(s.us[0], STEPS); fputc(',', f); row(s.us[1], STEPS); fputs("],\"layer\":[", f); row(s.layer[0], LAYERS); fputc(',', f); row(s.layer[1], LAYERS); fputs("]}", f); }
  if (CORE_ON && core_seen) { fprintf(f, ",\"cores\":{\"n\":%ld,\"blocks\":[", core_seen); for (int d = 0; d < 2; d++) { fputs(d ? ",[" : "[", f); for (int i = 0; i < 128; i++) fprintf(f, "%s%u", i ? "," : "", CORE_N[d][i]); fputc(']', f); } fputs("]}", f); }
  fputs("}}\n", f);
  if (!fclose(f)) rename(tmp.c_str(), LIVEFILE);
}
static int serve(FILE *out) {
  CACHE = true; std::mutex mu; std::condition_variable cv; std::vector<std::string> in; bool eof = false; std::vector<Live> live;
  std::thread rd([&] { std::string line; int ch; while ((ch = getchar_unlocked()) != EOF) if (ch != '\n') line += (char)ch; else { if (!line.empty()) { std::lock_guard<std::mutex> g(mu); in.push_back(std::move(line)); cv.notify_one(); } line.clear(); } std::lock_guard<std::mutex> g(mu); eof = true; cv.notify_one(); }); rd.detach();
  fprintf(out, "caps cancel join reject sample%s%s\n", STEER ? " steer" : "", elastic ? " elastic voice" : ""); fflush(out);
  auto finish = [&](Live &l, const char *why) { fprintf(out, "%d end %s\n", l.slot, why); l.over = true; double t = now(); PU.turns++; say("slot %d session %d%s: %zu tokens, %d kept, read in %.2f s; wrote %d in %.2f s = %.1f tok/s, %.2f a pass; %s", l.slot, l.sess, l.pull ? " steered" : "", l.p.size(), l.from, (l.reading ? t : l.t1) - l.t0, l.made, l.reading ? 0. : t - l.t1, l.reading ? 0. : l.made / (t - l.t1), l.turns ? (double)l.made / l.turns : 0., why); };
  for (;;) {
    pulse(live, live.empty()); std::vector<std::string> got; { std::unique_lock<std::mutex> g(mu); if (live.empty()) cv.wait(g, [&] { return !in.empty() || eof; }); got.swap(in); if (got.empty() && live.empty() && eof) return 0; }
    for (auto &s : got) {
      if (elastic && !s.compare(0, 6, "voice ")) { voice_hold(s.c_str(), live, out); continue; }
      char *e; const char *q = s.c_str(); int slot = strtol(q, &e, 10); if (e == q) continue; while (*e == ' ') e++;
      if (!strncmp(e, "cancel", 6)) { for (auto &l : live) if (l.slot == slot && !l.over) finish(l, "cancel"); continue; }
      Live l; l.slot = slot; l.t0 = l.t1 = now(); long n = strtol(e, &e, 10); bool ok = n > 0 && n <= window_tokens && (int)live.size() < SESS + 4; for (long i = 0; ok && i < n; i++) { char *b = e; long id = strtol(b, &e, 10); ok = e != b && id >= 0 && id <= INT_MAX && (id < VOCAB || picture_row(id)); l.p.push_back(id); } if (ok) {
        long max_new = strtol(e, &e, 10);
        if (max_new <= 0 || max_new > INT_MAX) ok = false;
        else l.max = int(max_new);
      } while (*e == ' ') e++; if (ok && *e && *e != 's') { l.dice.t = strtof(e, &e); l.dice.p = strtof(e, &e); l.dice.k = strtol(e, &e, 10); l.dice.seed = strtoull(e, &e, 10); ok = l.dice.t >= 0 && l.dice.t <= 10 && l.dice.p > 0 && l.dice.p <= 1 && l.dice.k > 0; while (*e == ' ') e++; }
        if (ok && *e) { ok = STEER && !strncmp(e, "steer ", 6); if (ok) { l.pull = strtof(e + 6, &e); ok = l.pull >= 0 && l.pull <= 2 && !*e; } }
      if (!ok || l.max < 1) { fprintf(out, "reject %d %s\n", slot, n > window_tokens ? "capacity" : "bad_request"); continue; }
      if (elastic && l.max > window_tokens - n) { fprintf(out, "reject %d capacity\n", slot); continue; }
      live.push_back(std::move(l)); }
    live.erase(std::remove_if(live.begin(), live.end(), [](auto &l) { return l.over; }), live.end());
    if (elastic) release_unused(live);
    for (auto &l : live) if (l.sess < 0) {
      int on = 0; for (auto &e : live) on += e.sess >= 0;
      if (on >= SESS) break;
      auto result = place(l, live);
      if (result == muse_kv::Result::wait) break; // oldest waiting turn gets the next grant
      if (result == muse_kv::Result::ready) continue;
      fprintf(out, "reject %d %s\n", l.slot, result == muse_kv::Result::too_large ? "capacity" : "cache_memory");
      l.over = true;
    }
    if (elastic) {
      live.erase(std::remove_if(live.begin(), live.end(), [](auto &l) { return l.over; }), live.end());
      fflush(out);
    }
    // Short reads (4,096 tokens or less) go first, shortest first: a turn of a few hundred tokens must not wait behind somebody's 20,000. Among long ones
    // a second of waiting counts like 200 tokens less, and one that has waited two minutes goes before everything. Chosen on 214 real turns.
    const double clock = now(); auto due = [&](const Live &l) { double left = l.pos - l.i, w = clock - l.t0; return w > 120 ? -1e9 - w : left <= CHUNK * 8 ? left - 1e6 : left - 200 * w; };
    together(live); std::vector<double> when; for (auto &l : live) when.push_back(due(l));                     // whoever waits for another's reading lends it his turn
    for (int k = 0; k < SESS; k++) for (size_t i = 0; i < live.size(); i++) if (live[i].lead) { double &d = when[live[i].lead - &live[0]]; d = std::min(d, when[i]); }
    Live *r = nullptr; std::vector<Live *> w; for (auto &l : live) if (l.sess >= 0) { if (!l.reading) w.push_back(&l); else if (!l.lead && (!r || when[size_t(&l - &live[0])] < when[size_t(r - &live[0])])) r = &l; }
    // Writers go on between the chunks: two rounds while a short read finishes, FAIR of the time during a long one.
    static const double FAIR = getenv("MUSE_FAIR") ? atof(getenv("MUSE_FAIR")) : 0.4; const bool longread = r && r->pos - r->i > 4096;
    static const int BESIDE = getenv("MUSE_BESIDE") ? atoi(getenv("MUSE_BESIDE")) : 1; const bool aside = r && !w.empty() && STRIPE && BESIDE; const int an = aside ? some(*r) : 0;
    if (aside) { settle(); LANE = 1; STOP = r->stop; chunk(r->sess, r->p, r->i, an, true); ASIDE = true; } else if (r) read_some(*r, STRIPE && w.empty());
    const double mid = now(), until = mid + (longread ? (mid - clock) * FAIR / (1 - FAIR) : 0);
    for (int go = 0; (aside ? !landed() : go < (r ? 2 : 1) || (longread && now() < until)) && !w.empty(); go++) {
      static FILE *trace = getenv("MUSE_TRACE") ? fopen(getenv("MUSE_TRACE"), "w") : nullptr; const double q0 = now();
      static double prev = 0; if (trace) fprintf(trace, "G %.2f\n", (q0 - prev) * 1e3); prev = q0;      // the round before, start to start
      std::vector<Guess> d(w.size()); std::vector<int> ml(w.size()), at; std::vector<Ask> need; for (size_t i = 0; i < w.size(); i++) { ml[i] = w[i]->f.find(d[i], NM - 1 - 4 * ((int)w.size() - 1)); if (!ml[i]) need.push_back({w[i]->sess, w[i]->pos, w[i]->last, w[i]->dice}); }
      if (!need.empty()) { bool big = TUNE < 2; for (size_t i = 0; TUNE == 3 && i < w.size(); i++) big |= !ml[i] && w[i]->luck > 6; auto g = draft(need, big ? DB : DB / 2); for (size_t i = 0, k = 0; i < w.size(); i++) if (!ml[i]) { d[i] = g[k++]; if (TUNE && d[i].lead.empty() && d[i].up.empty()) for (auto &p : d[i].p) p = 0.96f * powf(p, 1.5f); } }
      const double q1 = now(); auto nr = share(d, need.size()); for (size_t i = 0; i < w.size(); i++) nr[i] = std::min(nr[i], to_edge(w[i]->pos)); std::vector<Rows> rows; int N = 0; for (size_t i = 0; i < w.size(); i++) { Rows q{w[i]->sess, w[i]->pos, {w[i]->last}}; q.ids.insert(q.ids.end(), d[i].id.begin(), d[i].id.begin() + nr[i] - 1); if (!d[i].up.empty()) { q.up.assign(1, -1); q.up.insert(q.up.end(), d[i].up.begin(), d[i].up.begin() + nr[i] - 1); } rows.push_back(q); at.push_back(N); N += nr[i]; }
      ODDS = false; for (auto *l : w) ODDS |= l->dice.t > 0; auto t = pass(rows, true); ODDS = false; const double q2 = now(); PU.draft = (q1 - q0) * 1e3; PU.check = (q2 - q1) * 1e3; PU.rows = N; PU.writers = w.size(); PU.rounds++; const bool tree = std::any_of(rows.begin(), rows.end(), [](auto &e) { return !e.up.empty(); }); std::vector<Rows> kept; Moves feats{}; if (!tree) inject(rows); if (trace) fprintf(trace, "P %zu %zu %d %.2f %.2f\n", w.size(), need.size(), N, (q1 - q0) * 1e3, (q2 - q1) * 1e3);
      for (size_t i = 0; i < w.size(); i++) { Live &l = *w[i]; const char *why = nullptr; int k = 0, cur = 0; std::vector<int> path{0}; const auto &up = rows[i].up; const int made0 = l.made; l.turns++; auto &tok = KEPT[l.sess].tok; tok.push_back(l.last);
        for (;; k++) { int id = l.dice.t > 0 ? roll(at[i] + cur, l.dice, l.pos + k) : t[at[i] + cur].id; l.last = id; if (trace) fprintf(trace, "M %d %d %d %.5f\n", l.slot, l.pos + k, id, MARGIN); if (id == 200008 || id == 200001) { why = "stop"; break; } fprintf(out, "%d %d\n", l.slot, id); l.f.add(id); if (++l.made >= l.max || l.pos + k + 2 >= window_tokens) { why = "length"; break; } int nx = -1; if (up.empty()) nx = k + 1 < nr[i] && d[i].id[k] == id ? k + 1 : -1; else for (int r = cur + 1; r < nr[i] && nx < 0; r++) if (up[r] == cur && rows[i].ids[r] == id) nx = r;
          if (nx < 0) break; cur = nx; path.push_back(cur); tok.push_back(id); }
        if (tree) { Rows q{l.sess, l.pos, {}}; Moves m{}; for (int j = 0; j < (int)path.size(); j++) { q.ids.push_back(rows[i].ids[path[j]]); feats.from[feats.n] = at[i] + path[j]; feats.to[feats.n] = feats.n; feats.n++; if (path[j] != j) m.from[m.n] = path[j], m.to[m.n++] = j; } kept.push_back(q);
          if (m.n) for (auto &c : C) { Rings g{}; g.pos0 = l.pos; g.cap = RCAP; for (int y = 0; y < LAYERS; y++) g.K[y] = c.L[y].K[l.sess], g.V[y] = c.L[y].V[l.sess]; CK(cudaSetDevice(c.id)); k_move<<<LAYERS, HD, 0, c.st>>>(g, m); } }
        if (trace) { fprintf(trace, "S %d %d %d %d", l.slot, ml[i] > 0, nr[i], k + 1); for (float v : d[i].p) fprintf(trace, " %.3f", v); if (!d[i].lead.empty()) { fputs(" L", trace); for (float v : d[i].lead) fprintf(trace, " %.2f", v); } fputc('\n', trace); }
        PU.wrote += l.made - made0; PU.offered += nr[i] - 1; PU.hit += (int)path.size() - 1; if (LIVEFILE) { PU.rd.push_back({PU.rounds, l.slot, nr[i] - 1, (long)path.size() - 1}); if (PU.rd.size() > 64) PU.rd.erase(PU.rd.begin()); }
        if (!ml[i]) l.luck += ((k + 1 == nr[i] ? k + 4 : k + 1) - l.luck) * 0.3f; l.pos += k + 1; if (why) finish(l, why); }
      if (tree) { for (auto &c : C) { CK(cudaSetDevice(c.id)); if (chain_opt_on() && !CORE_ON) k_gather_chain<<<(FEAT / 8 + 255) / 256, 256, 0, c.st>>>(c.feat, FEAT, feats); else k_gather<<<FEAT / 256, 256, 0, c.st>>>(c.feat, FEAT, feats); } inject(kept); }
      fflush(out); pulse(live); w.erase(std::remove_if(w.begin(), w.end(), [](Live *l) { return l->over; }), w.end());
    }
    if (aside) { ASIDE = false; settle(); booked(*r, an); }
    fflush(out); live.erase(std::remove_if(live.begin(), live.end(), [](auto &l) { return l.over; }), live.end());
    if (elastic) release_unused(live);
  }
}
// Keep the target and draft mappings alive for the full inference process.
static File open_model(const char *path) {
  File file{};
  int fd = open(path, O_RDONLY | O_CLOEXEC);
  struct stat sb{};
  if (fd < 0 || fstat(fd, &sb) || !S_ISREG(sb.st_mode) || sb.st_size < 8) {
    fprintf(stderr, "Missing or invalid GGUF: %s\n", path);
    if (fd >= 0) close(fd);
    exit(2);
  }
  file.base = static_cast<const uint8_t *>(mmap(nullptr, sb.st_size, PROT_READ, MAP_SHARED, fd, 0));
  close(fd);
  if (file.base == MAP_FAILED) {
    perror(path);
    exit(2);
  }
  gguf_init_params params{true, &file.c};
  file.g = gguf_init_from_file(path, params);
  if (!file.g || !file.c) {
    fprintf(stderr, "Cannot parse GGUF: %s\n", path);
    exit(2);
  }
  const size_t bytes = static_cast<size_t>(sb.st_size);
  const size_t data = gguf_get_data_offset(file.g);
  for (int64_t i = 0; i < gguf_get_n_tensors(file.g); ++i) {
    const size_t offset = gguf_get_tensor_offset(file.g, i);
    const auto *tensor = ggml_get_tensor(file.c, gguf_get_tensor_name(file.g, i));
    if (!tensor || data > bytes || offset > bytes - data || ggml_nbytes(tensor) > bytes - data - offset) {
      fprintf(stderr, "Truncated tensor data: %s\n", path);
      exit(2);
    }
  }
  return file;
}

int main(int c, char **v) {
  const bool serving = c == 5 && std::string(v[4]) == "serve";
  if (c < 3 || (std::string(v[2]) == "-") != serving ||
      (c > 4 && std::string(v[4]) == "serve" && !serving) ||
      (c == 5 && std::string(v[4]) == "turns")) {
    fprintf(stderr, "usage: engine MODEL.gguf - DRAFT.gguf serve  |  engine MODEL.gguf REF.txt [MODE]\n");
    return 2;
  }
  F = open_model(v[1]);
  File draft_file{};
  if (serving || (c > 3 && std::string(v[3]) != "r" && std::string(v[3]) != "s" && std::string(v[3]) != "q"))
    draft_file = open_model(v[3]);
  if (gguf_find_tensor(F.g, "token_embd.weight") < 0 ||
      (draft_file.g && gguf_find_tensor(draft_file.g, "selector_predecessor.weight") < 0)) {
    fprintf(stderr, "Expected a Muse model and its DFlash draft\n");
    return 2;
  }
  FILE *proto = nullptr;
  if (serving) {
    proto = fdopen(dup(1), "w");
    if (!proto || dup2(2, 1) < 0) { perror("serve pipe"); return 2; }
    PLACES = SESS;
    init_elastic();
  }
  bool quick = c > 3;
  auto meta = [](const char *k, float none) { auto i = gguf_find_key(F.g, k); return i < 0 ? none : gguf_get_val_f32(F.g, i); }; LSCALE = meta("muse-glimmer.logit_scale", 1); LCAP = meta("muse-glimmer.final_logit_softcapping", 0);
  double t0 = now(); C[0].other = &C[1]; C[1].other = &C[0]; setup(0); setup(1); setup_steer(); emb = find("token_embd.weight"); { Src s = find("blk.0.attn_norm.weight"); npre0.assign((const float *)s.d, (const float *)s.d + D_MODEL); } printf("loaded in %.1f s\n", now() - t0);
  if (getenv("COPY")) COPY = atoi(getenv("COPY"));
  if (getenv("CHUNK")) CHUNK = atoi(getenv("CHUNK"));
  if (!serving && c > 3 && std::string(v[3]) == "s") { setup_lane(0); setup_lane(1);                  // reading in a row, plain against two lanes; the memory must come out the same to the bit
    const int R = 10; for (int at : {0, 32768, 122880}) { std::vector<char> ref; for (int m = 0; m < 3; m++) { for (auto &c : C) { CK(cudaSetDevice(c.id)); for (int i = 0; i < LAYERS; i++) if (i % 4 != 3) for (half *q : {c.L[i].K[0], c.L[i].V[0]}) CK(cudaMemset(q, 0, (size_t)RCAP * HD * 2)); CK(cudaDeviceSynchronize()); } double t = now(); for (int k = 0; k < R; k++) { Rows w{0, at + k * NR, {}}; for (int i = 0; i < NR; i++) w.ids.push_back(1000 + (k * NR + i) * 37 % 190000); if (m == 2) feed(w); else pass({w}, false); } settle(); t = now() - t;
      std::vector<char> h; for (int d = 0; d < 2; d++) for (int l : {0, 3, 27, 50, 51}) for (half *q : {C[d].L[l].K[0], C[d].L[l].V[0]}) { size_t n = (size_t)(l % 4 == 3 ? R * NR : RCAP) * HD * 2, o = h.size(); h.resize(o + n); CK(cudaMemcpy(h.data() + o, q + (l % 4 == 3 ? (size_t)at * HD : 0), n, cudaMemcpyDeviceToHost)); }
      if (!m) ref = h; printf("after %6d: %-22s %6.0f tok/s, %.1f ms a chunk%s\n", at, m == 0 ? "plain" : m == 1 ? "plain again" : "two lanes", R * NR / t, t / R * 1e3, !m ? "" : h == ref ? ", SAME BITS" : ", DIFFERENT"); fflush(stdout); } } puts("DONE"); return 0; }
  if (!serving && c > 3 && std::string(v[3]) == "r") {                  // reading, one part at a time: made-up tokens after `at` old ones, median of 5
    const char *nm[7] = {"q/k/v/gate", "attention", "o", "swap and join", "up+gate", "down", "everything"}; for (int at : {2048, 32768, 65536, 130560}) { std::vector<int> ids(NR); for (int i = 0; i < NR; i++) ids[i] = 1000 + i * 37; printf("512 rows after %6d:", at); for (int s = 0; s < 7; s++) { STAGE = s == 6 ? 63 : 1 << s; std::vector<double> t; for (int k = 0; k < 5; k++) { double a = now(); pass({{0, at, ids}}, false); t.push_back(now() - a); } std::sort(t.begin(), t.end()); printf(" %s %.1f ms;", nm[s], t[2] * 1e3); if (s == 6) printf(" = %.0f tok/s; embedding %.1f ms\n", NR / t[2], t_embed * 1e3); } fflush(stdout); } puts("DONE"); return 0; }
  if (serving || (c > 3 && std::string(v[3]) != "q")) {                  // engine MODEL REF DRAFTER.gguf: real writing
    F = draft_file; setup_draft(0); setup_draft(1); if (STRIPE) { setup_lane(0); setup_lane(1); } if (proto) {
      if (elastic) size_elastic();
      fflush(stdout);
      int rc = serve(proto);
      if (elastic) {
        drain_kv();
        for (int i = 0; i < SESS; ++i) shared_kv.trim(i, 0);
        shared_kv.backing.close();
      }
      return rc;
    }
    FILE *f = fopen(v[2], "r"); int nc; if (!f || fscanf(f, "%d", &nc) != 1 || nc <= 0) return 2; std::vector<Case> cs(nc); for (auto &e : cs) { int np, ng; float m; if (fscanf(f, "%d %d", &np, &ng) != 2 || np <= 0 || ng < 0) return 2; e.p.resize(np); e.g.resize(ng); for (auto &i : e.p) if (fscanf(f, "%d", &i) != 1) return 2; for (auto &i : e.g) if (fscanf(f, "%d", &i) != 1) return 2; for (int i = 0; i < ng; i++) if (fscanf(f, "%f", &m) != 1) return 2; }
    if (c > 4 && std::string(v[4]) == "turns") {             // engine MODEL REF DRAFTER.gguf turns SIZE [check]: a session over several turns, against reading everything again
      int size = atoi(v[5]); if (size < 1 || cs[0].p.size() < 10500 || (size_t)size > cs[0].p.size()) return 2; bool check = c > 6; const std::vector<int> t = cs[0].p; std::vector<int> p1(t.begin(), t.begin() + size), x2(t.begin() + 5000, t.begin() + 7000), x3(t.begin() + 9000, t.begin() + 10500), o1;
      auto turn = [&](const char *name, const std::vector<int> &p) { std::vector<Case> one{{p, {}}}; std::vector<std::vector<int>> a, b; CACHE = true; TEXTS = &a; write(one, {0}, 0, 128);
        printf("TURN %-44s %6zu tokens, %6d kept, %6d read in %.2f s", name, p.size(), n_from, n_read, t_read); if (check) { Kept keep; std::swap(keep.tok, KEPT[0].tok); /* session 1 reads it all, no copies */ CACHE = false; std::vector<Case> two{{p, {}}};
          TEXTS = &b; for (auto &c : C) { for (auto &l : c.L) { std::swap(l.K[0], l.K[1]); std::swap(l.V[0], l.V[1]); } } write(two, {0}, 0, 128); for (auto &c : C) for (auto &l : c.L) { std::swap(l.K[0], l.K[1]); std::swap(l.V[0], l.V[1]); } CACHE = true; std::swap(keep.tok, KEPT[0].tok);
          size_t m = 0; while (m < 128 && a[0][m] == b[0][m]) m++; printf("; TURN CHECK read again in %.2f s, same answer for %zu of 128", t_read, m); } puts(""); fflush(stdout); return a[0]; };
      o1 = turn("1: first prompt", p1); std::vector<int> p2 = p1; p2.insert(p2.end(), o1.begin(), o1.begin() + 100); p2.insert(p2.end(), x2.begin(), x2.end()); auto o2 = turn("2: answer and 2,000 new tokens added", p2);
      std::vector<int> p3 = p2; p3.insert(p3.end(), x3.begin(), x3.end()); turn("3: answer dropped, 1,500 new tokens added", p3); turn("4: turn 2 asked again", p2);
      std::vector<int> p5(p1.begin(), p1.begin() + size * 3 / 4); p5.insert(p5.end(), x3.begin(), x3.end()); turn("5: text changed three quarters in", p5); puts("DONE"); return 0; }
    if (c > 4) {                                             // engine MODEL REF DRAFTER.gguf SHARED: all cases begin with the same SHARED tokens
      int sh = atoi(v[4]); for (const auto &e : cs) if (sh < 0 || (size_t)sh >= e.p.size()) return 2; double t = now(); std::vector<int> b(cs[0].p.begin(), cs[0].p.begin() + sh + 1); for (auto &e : cs) if (memcmp(e.p.data(), b.data(), sh * 4)) { puts("beginnings differ"); return 1; }
      read_prompt(0, b); for (auto &c : C) CK(cudaStreamSynchronize(c.st)); printf("read %d tokens in %.1f s = %.0f tok/s (%d at a time)\n", sh, now() - t, sh / (now() - t), CHUNK); fflush(stdout); t = now(); for (int i = 1; i < SESS; i++) copy_session(0, i, sh); printf("copied to 3 more sessions in %.0f ms\n", (now() - t) * 1e3); KNOWN = sh; copy_session(0, SESS, 0); auto clean = [&] { for (int i = 0; i < SESS; i++) copy_session(SESS, i, 0); };
      const int W = getenv("WANT") ? atoi(getenv("WANT")) : 256; std::vector<std::vector<int>> alone, all; const int cp = COPY;
      for (int i = 0; i < nc; i++) { TEXTS = &alone; COPY = 0; clean(); write(cs, {i}, 0, W); cs[i].g.assign(alone[i].begin(), alone[i].begin() + std::min<size_t>(W, alone[i].size())); TEXTS = nullptr; if (cp) { COPY = cp; clean(); write(cs, {i}, 0, W); } }
      if (const char *d = getenv("DUMP")) { FILE *o = fopen(d, "w"); for (auto &e : cs) { for (int id : e.g) fprintf(o, "%d ", id); fputs("\n", o); } fclose(o); }
      for (int k : {0, cp}) { COPY = k; clean(); write(cs, {0, 1, 2, 3}, 0, W); } puts("DONE"); return 0; }
    for (int i = 0; i < nc; i++) for (int r : {16, 0}) write(cs, {i}, r, 256); for (int r : {8, 0}) write(cs, {0, 1, 2, 0}, r, 256); puts("DONE"); return 0; }
  FILE *f = fopen(v[2], "r"); int nc; if (!f || fscanf(f, "%d", &nc) != 1 || nc <= 0) return 2; bool ok = true;
  for (int k = 0; k < (quick ? 1 : nc); k++) { int np, ng; if (fscanf(f, "%d %d", &np, &ng) != 2 || np <= 0 || ng < 0) return 2; std::vector<int> p(np), g(ng); std::vector<float> mg(ng); for (auto &e : p) if (fscanf(f, "%d", &e) != 1) return 2; for (auto &e : g) if (fscanf(f, "%d", &e) != 1) return 2; for (auto &e : mg) if (fscanf(f, "%f", &e) != 1) return 2;
    t0 = now(); for (int i = 0; i < np - 1; i += CHUNK) { int n = std::min(CHUNK, np - 1 - i); LOOK = k == 0 && i < 64; pass({{0, i, {p.begin() + i, p.begin() + i + n}}}, false); } LOOK = false; double tr = now() - t0;
    std::vector<int> in{p.back()}; in.insert(in.end(), g.begin(), g.end() - 1); std::vector<std::vector<Top>> runs;
    for (int w : {16, 1, 8, 32}) { std::vector<Top> o; for (int i = 0; i < ng; i += w) { int n = std::min(w, ng - i); auto t = pass({{0, np - 1 + i, {in.begin() + i, in.begin() + i + n}}}, true); o.insert(o.end(), t.begin(), t.end()); } runs.push_back(o); }
    int same = 0; float worst = 0; std::string miss; for (int i = 0; i < ng; i++) if (runs[0][i].id == g[i]) same++; else { worst = std::max(worst, mg[i]); char s[80]; snprintf(s, 80, " [%d: margin %.3f, here %.3f]", i, mg[i], runs[0][i].a - runs[0][i].b); if (miss.size() < 400) miss += s; }
    bool bits = true; for (auto &r : runs) bits &= !memcmp(r.data(), runs[0].data(), r.size() * sizeof(Top)); ok &= bits && same >= ng * 95 / 100;
    printf("prompt %5d (read in %.2f s): %d of %d next tokens as llama.cpp, passes of 16, 1, 8 and 32: %s%s%s\n", np, tr, same, ng, bits ? "same bits" : "DIFFERENT", miss.empty() ? "" : "; misses:", miss.c_str()); fflush(stdout); }
  if (getenv("CHECK_ONLY")) { puts(ok ? "ENGINE RIGHT" : "ENGINE WRONG"); return !ok; } printf("halves of ffn_down: smallest row rms %.2e, largest value %.1f\n", lo_rms, hi_abs); printf("largest feed-forward middle value %.1f (FP16 stops at 65504)\n", big_ff); if (!ok) { puts("ENGINE WRONG, no timing"); return 1; }
  std::vector<int> some(32); for (int i = 0; i < 32; i++) some[i] = 1000 + i * 37;
  if (getenv("MAPTEST")) {                                 // what looking costs: the four settings in turn, 40 passes each
    for (auto s : std::vector<std::pair<int, int>>{{1, 1}, {1, 16}, {4, 8}}) { std::vector<Rows> w; for (int i = 0; i < s.first; i++) w.push_back(Rows{i, 131000, std::vector<int>(some.begin(), some.begin() + s.second)}); std::vector<double> t[4]; std::vector<Top> first; bool same = true;
      for (int r = 0; r < 5; r++) for (int m = 0; m < 4; m++) { MAP_EVERY = m == 0 ? 0 : m == 1 ? 8 : 1; cores(m == 3, C); for (int i = 0; i < 9; i++) { double a = now(); auto o = pass(w, true); if (m == 3) cores(true, C); if (i) t[m].push_back(now() - a); if (first.empty()) first = o; same &= !memcmp(o.data(), first.data(), o.size() * sizeof(Top)); } }
      cores(false, C); const char *nm[4] = {"off", "1 pass in 8", "every pass", "every pass + cores"}; double b = 0; for (int m = 0; m < 4; m++) { double sum = 0; for (double v : t[m]) sum += v; sum /= t[m].size(); std::sort(t[m].begin(), t[m].end()); if (!m) b = sum; printf("MAP %d x %2d %-20s mean %.3f median %.3f ms  %+.2f%%\n", s.first, s.second, nm[m], sum * 1e3, t[m][t[m].size() / 2] * 1e3, (sum / b - 1) * 100); } printf("MAP answers %s\n", same ? "same bits" : "DIFFERENT");
      for (int d = 0; d < 2; d++) { printf("MAP card %d us:", d); float all = 0; for (float v : SEEN[0].us[d]) { printf(" %.0f", v); all += v; } printf(" = %.0f; layers 0-7:", all); for (int i = 0; i < 8; i++) printf(" %.0f", SEEN[0].layer[d][i]); int n = 0, top = 0; uint32_t lo = ~0u, hi = 0; for (int i = 0; i < 128; i++) if (CORE_N[d][i]) { n++; top = i; lo = std::min(lo, CORE_N[d][i]); hi = std::max(hi, CORE_N[d][i]); } printf("; cores %d, highest number %d, blocks %u to %u\n", n, top, lo, hi); } fflush(stdout); }
    puts("DONE"); return 0; }
  for (int T : {4000, 131000}) if (!quick) for (auto s : std::vector<std::pair<int, int>>{{1, 1}, {1, 8}, {1, 16}, {1, 32}, {4, 1}, {4, 4}, {4, 8}}) { std::vector<Rows> w; for (int i = 0; i < s.first; i++) w.push_back(Rows{i, T, std::vector<int>(some.begin(), some.begin() + s.second)}); std::vector<double> t; for (int i = 0; i < 17; i++) { double a = now(); pass(w, true); if (i > 1) t.push_back(now() - a); } std::sort(t.begin(), t.end());
    printf("%6d tokens before, %d session(s) x %2d rows: %.2f ms a pass (fastest %.2f, slowest %.2f)\n", T, s.first, s.second, t[7] * 1e3, t[0] * 1e3, t.back() * 1e3); }
  puts("one part at a time, ms a pass at 131000 tokens: issue time of the whole pass, then all, q/k/v/gate, attention, o, swap and join, pair, down, head only");
  for (auto s : std::vector<std::pair<int, int>>{{1, 1}, {1, 16}, {4, 8}}) { std::vector<Rows> w; for (int i = 0; i < s.first; i++) w.push_back(Rows{i, 131000, std::vector<int>(some.begin(), some.begin() + s.second)}); printf("%d x %2d:", s.first, s.second);
    for (int m : {63, 1, 2, 4, 8, 16, 32, 0}) { STAGE = m; std::vector<double> t; for (int i = 0; i < 9; i++) { double a = now(); pass(w, m == 63 || m == 0); if (i > 1) t.push_back(now() - a); } std::sort(t.begin(), t.end()); if (m == 63) printf(" embed %.2f issue %.2f | %.2f", t_embed * 1e3, t_issue * 1e3, t[3] * 1e3); else printf(" %.2f", t[3] * 1e3); } puts(""); }
  STAGE = 63; puts("DONE");
}
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
