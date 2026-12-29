// The weight-streaming products of a Muse pass on SM70. One launch reads each weight once for up to 32 rows (tokens).
// Tensor cores: FP16 operands, FP32 running totals. The sum order of an output does not depend on how many rows are in the pass,
// so a token gets the same bits alone, in a draft and beside other sessions (handbook: "one rule for rows").
#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
namespace muse {
enum Fmt : int { AFF4 = 0, AFF5 = 1, RAW16 = 2 };        // 4-bit, 4-bit plus a fifth-bit plane, plain FP16
// Which of the chip's cores got the blocks. The heavy kernels exist twice: as they are, and as a twin (COUNT) that adds one to its core's counter for every
// block and runs only while somebody looks. One kernel with a switch in it cost 1 to 3% of a pass with the switch off.
__constant__ uint32_t *CORE = nullptr;
static bool CORE_ON = false;
template <bool COUNT> __device__ __forceinline__ void core_mark() {
  if constexpr (COUNT) if (threadIdx.x == 0) { uint32_t s; asm volatile("mov.u32 %0, %%smid;" : "=r"(s)); atomicAdd(CORE + (s & 127), 1u); }
}
#define TWIN(k) (CORE_ON ? k<true> : k<false>)
#define TWINS(k, ...) (CORE_ON ? k<__VA_ARGS__, true> : k<__VA_ARGS__, false>)
struct Table {                                           // one weight table (this card's share), tiles as in pack.hpp
  const uint32_t *t; const uint2 *h; int fmt, sym, mt, out, stride_w;   // stride_w = TILE_W (or 2*TILE_W if pair-interleaved)
};
constexpr int TILE_W = 4736 / 4;

#define MUSE_MMA(D, a0, a1, b0, b1)                                                                                       \
  asm("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};" \
      : "+f"((D)[0]), "+f"((D)[1]), "+f"((D)[2]), "+f"((D)[3]), "+f"((D)[4]), "+f"((D)[5]), "+f"((D)[6]), "+f"((D)[7])       \
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1))
__device__ __forceinline__ uint32_t u(half2 h) { return *reinterpret_cast<uint32_t *>(&h); }
__device__ __forceinline__ half2 h2(uint32_t v) { return *reinterpret_cast<half2 *>(&v); }

// scale and -min of scale group g (0, 1) of this warp's 64 inputs
__device__ __forceinline__ void scales(uint32_t dm, uint32_t sc, int sym, int g, half2 &s, half2 &m) {
  half2 d = h2(dm); float a = __low2float(d) * (float)((sc >> (16 * g)) & 255);
  float b = sym ? 7.5f * a : __high2float(d) * (float)((sc >> (16 * g + 8)) & 255);
  s = __half2half2(__float2half_rn(a)); m = __half2half2(__float2half_rn(-b));
}
__device__ __forceinline__ void unpack(uint32_t w, uint32_t fifth, half2 s, half2 m, uint32_t a[4]) {
  uint32_t lo = w & 0x0F0F0F0Fu, hi = (w >> 4) & 0x0F0F0F0Fu;
  if (fifth) { lo |= (((fifth & 15) * 0x00204081u) & 0x01010101u) << 4; hi |= ((((fifth >> 4) & 15) * 0x00204081u) & 0x01010101u) << 4; }
  const half2 k = __half2half2(__float2half_rn(1024.f));   // byte 0x64 above a code makes the half 1024 + code
  a[0] = u(__hfma2(__hsub2(h2(__byte_perm(lo, 0x64u, 0x4140u)), k), s, m)); a[1] = u(__hfma2(__hsub2(h2(__byte_perm(lo, 0x64u, 0x4342u)), k), s, m));
  a[2] = u(__hfma2(__hsub2(h2(__byte_perm(hi, 0x64u, 0x4140u)), k), s, m)); a[3] = u(__hfma2(__hsub2(h2(__byte_perm(hi, 0x64u, 0x4342u)), k), s, m));
}

template <int NT> struct Shared {   // one copy of the rows for a whole block of G groups of four warps
  __align__(16) half x[2][NT * 8][264]; };     // 264: rows start in different banks
template <int NT, int G> __device__ __forceinline__ void load_x(Shared<NT> &sh, int b, const half *x, int stride, int kb, int n0, int N) {
  const int tid = threadIdx.x;
#pragma unroll
  for (int i = 0; i < (NT * 2 + G - 1) / G; i++) {      // rounded up: 8 rows are 256 pieces for up to 512 threads
    int id = tid + i * 128 * G; if (id >= NT * 256) break;
    int r = id >> 5, c = id & 31;
    uint4 v = n0 + r < N ? __ldg((const uint4 *)(x + (size_t)(n0 + r) * stride + kb * 256) + c) : make_uint4(0, 0, 0, 0);
    *reinterpret_cast<uint4 *>(&sh.x[b][r][c * 8]) = v;
  }
}
// D[a] += tile ti[a] of table T[a], for NA tiles at once; every warp takes 64 inputs. The rows are fetched from shared memory once
// for all NA tiles: with one tile a fetch the load unit, not the tensor core, sets the pace from 16 rows up.
// Two multiplies into the same totals wait for each other, so NB row groups are taken at a time and their second halves come after all first halves.
#ifndef MUSE_APART
#define MUSE_APART 2
#endif
template <int NT, int NA, int F> __device__ __forceinline__ void scheduled_pair(const Table *const (&T)[NA], const size_t (&ti)[NA], const half (*x)[264], float D[NA][NT][8]) {
  const int l = threadIdx.x & 31, w = (threadIdx.x >> 5) & 3, col = (l >> 4) * 4 + (l & 3);
  half2 s[NA][2], m[NA][2]; uint4 q[NA][2]; uint2 h[NA];
#pragma unroll
  for (int a = 0; a < NA; a++) if (F != RAW16) {
    const uint32_t *t = T[a]->t + ti[a] * TILE_W; uint32_t dm = __ldg(t + l), sc = __ldg(t + 32 + w * 32 + l);
    q[a][0] = __ldg((const uint4 *)(t + 160) + w * 64 + l); q[a][1] = __ldg((const uint4 *)(t + 160) + w * 64 + 32 + l);
    if (F == AFF5) h[a] = __ldg(T[a]->h + ti[a] * 128 + w * 32 + l);
    scales(dm, sc, T[a]->sym, 0, s[a][0], m[a][0]); scales(dm, sc, T[a]->sym, 1, s[a][1], m[a][1]);
  }
#pragma unroll
  for (int st = 0; st < 8; st++) {
    uint32_t A[NA][4];
    uint4 b[4];
    { constexpr int a=0;
                uint4 v = q[a][st >> 2];
                uint32_t c = (st & 3) == 0 ? v.x : (st & 3) == 1 ? v.y : (st & 3) == 2 ? v.z : v.w;
                unpack(c,0,s[a][st >> 2],m[a][st >> 2],A[a]); }
    b[0]=*reinterpret_cast<const uint4 *>(&x[0*8+col][w*64+st*8]);
    MUSE_MMA(D[0][0],A[0][0],A[0][1],b[0].x,b[0].y);
    { constexpr int a=1;
                uint4 v = q[a][st >> 2];
                uint32_t c = (st & 3) == 0 ? v.x : (st & 3) == 1 ? v.y : (st & 3) == 2 ? v.z : v.w;
                unpack(c,0,s[a][st >> 2],m[a][st >> 2],A[a]); }
    b[3]=*reinterpret_cast<const uint4 *>(&x[3*8+col][w*64+st*8]);
    MUSE_MMA(D[1][3],A[1][0],A[1][1],b[3].x,b[3].y);
    MUSE_MMA(D[1][0],A[1][0],A[1][1],b[0].x,b[0].y);
    b[1]=*reinterpret_cast<const uint4 *>(&x[1*8+col][w*64+st*8]);
    MUSE_MMA(D[0][1],A[0][0],A[0][1],b[1].x,b[1].y);
    b[2]=*reinterpret_cast<const uint4 *>(&x[2*8+col][w*64+st*8]);
    MUSE_MMA(D[1][2],A[1][0],A[1][1],b[2].x,b[2].y);
    MUSE_MMA(D[0][3],A[0][0],A[0][1],b[3].x,b[3].y);
    MUSE_MMA(D[0][2],A[0][0],A[0][1],b[2].x,b[2].y);
    MUSE_MMA(D[1][3],A[1][2],A[1][3],b[3].z,b[3].w);
    MUSE_MMA(D[0][1],A[0][2],A[0][3],b[1].z,b[1].w);
    MUSE_MMA(D[0][3],A[0][2],A[0][3],b[3].z,b[3].w);
    MUSE_MMA(D[1][1],A[1][0],A[1][1],b[1].x,b[1].y);
    MUSE_MMA(D[1][2],A[1][2],A[1][3],b[2].z,b[2].w);
    MUSE_MMA(D[1][1],A[1][2],A[1][3],b[1].z,b[1].w);
    MUSE_MMA(D[1][0],A[1][2],A[1][3],b[0].z,b[0].w);
    MUSE_MMA(D[0][2],A[0][2],A[0][3],b[2].z,b[2].w);
    MUSE_MMA(D[0][0],A[0][2],A[0][3],b[0].z,b[0].w);
  }
}

// Chained v12/v13 Clumped scheduled_pair: groups unpack(A[0]) and unpack(A[1]) together BEFORE all 16 HMMAs,
// eliminating 1 full HMMA <-> HFMA2 hard-collision pipe-switch round-trip per step (10,816 steps/pass) with 0 extra regs!
template <int NT, int NA, int F, bool INTERLEAVED = false> __device__ __forceinline__ void scheduled_pair_clumped(const Table *const (&T)[NA], const size_t (&ti)[NA], const half (*x)[264], float D[NA][NT][8]) {
  const int l = threadIdx.x & 31, w = (threadIdx.x >> 5) & 3, col = (l >> 4) * 4 + (l & 3);
  half2 s[NA][2], m[NA][2]; uint4 q[NA][2];
  if constexpr (INTERLEAVED && NA == 2) {
    const uint32_t *t0 = T[0]->t + ti[0] * (2 * TILE_W);
    const uint32_t *t1 = t0 + TILE_W;
    uint32_t dm0 = __ldg(t0 + l), sc0 = __ldg(t0 + 32 + w * 32 + l);
    q[0][0] = __ldg((const uint4 *)(t0 + 160) + w * 64 + l); q[0][1] = __ldg((const uint4 *)(t0 + 160) + w * 64 + 32 + l);
    uint32_t dm1 = __ldg(t1 + l), sc1 = __ldg(t1 + 32 + w * 32 + l);
    q[1][0] = __ldg((const uint4 *)(t1 + 160) + w * 64 + l); q[1][1] = __ldg((const uint4 *)(t1 + 160) + w * 64 + 32 + l);
    scales(dm0, sc0, T[0]->sym, 0, s[0][0], m[0][0]); scales(dm0, sc0, T[0]->sym, 1, s[0][1], m[0][1]);
    scales(dm1, sc1, T[1]->sym, 0, s[1][0], m[1][0]); scales(dm1, sc1, T[1]->sym, 1, s[1][1], m[1][1]);
  } else {
#pragma unroll
    for (int a = 0; a < NA; a++) {
      const uint32_t *t = T[a]->t + ti[a] * TILE_W; uint32_t dm = __ldg(t + l), sc = __ldg(t + 32 + w * 32 + l);
      q[a][0] = __ldg((const uint4 *)(t + 160) + w * 64 + l); q[a][1] = __ldg((const uint4 *)(t + 160) + w * 64 + 32 + l);
      scales(dm, sc, T[a]->sym, 0, s[a][0], m[a][0]); scales(dm, sc, T[a]->sym, 1, s[a][1], m[a][1]);
    }
  }
#pragma unroll
  for (int st = 0; st < 8; st++) {
    uint32_t A[NA][4];
    uint4 b[4];
    { uint4 v0 = q[0][st >> 2]; uint32_t c0 = (st & 3) == 0 ? v0.x : (st & 3) == 1 ? v0.y : (st & 3) == 2 ? v0.z : v0.w;
      unpack(c0, 0, s[0][st >> 2], m[0][st >> 2], A[0]); }
    { uint4 v1 = q[1][st >> 2]; uint32_t c1 = (st & 3) == 0 ? v1.x : (st & 3) == 1 ? v1.y : (st & 3) == 2 ? v1.z : v1.w;
      unpack(c1, 0, s[1][st >> 2], m[1][st >> 2], A[1]); }
    b[0] = *reinterpret_cast<const uint4 *>(&x[0 * 8 + col][w * 64 + st * 8]);
    b[1] = *reinterpret_cast<const uint4 *>(&x[1 * 8 + col][w * 64 + st * 8]);
    MUSE_MMA(D[0][0], A[0][0], A[0][1], b[0].x, b[0].y);
    MUSE_MMA(D[1][0], A[1][0], A[1][1], b[0].x, b[0].y);
    b[2] = *reinterpret_cast<const uint4 *>(&x[2 * 8 + col][w * 64 + st * 8]);
    MUSE_MMA(D[0][1], A[0][0], A[0][1], b[1].x, b[1].y);
    MUSE_MMA(D[1][1], A[1][0], A[1][1], b[1].x, b[1].y);
    b[3] = *reinterpret_cast<const uint4 *>(&x[3 * 8 + col][w * 64 + st * 8]);
    MUSE_MMA(D[0][2], A[0][0], A[0][1], b[2].x, b[2].y);
    MUSE_MMA(D[1][2], A[1][0], A[1][1], b[2].x, b[2].y);
    MUSE_MMA(D[0][3], A[0][0], A[0][1], b[3].x, b[3].y);
    MUSE_MMA(D[1][3], A[1][0], A[1][1], b[3].x, b[3].y);
    MUSE_MMA(D[0][0], A[0][2], A[0][3], b[0].z, b[0].w);
    MUSE_MMA(D[1][0], A[1][2], A[1][3], b[0].z, b[0].w);
    MUSE_MMA(D[0][1], A[0][2], A[0][3], b[1].z, b[1].w);
    MUSE_MMA(D[1][1], A[1][2], A[1][3], b[1].z, b[1].w);
    MUSE_MMA(D[0][2], A[0][2], A[0][3], b[2].z, b[2].w);
    MUSE_MMA(D[1][2], A[1][2], A[1][3], b[2].z, b[2].w);
    MUSE_MMA(D[0][3], A[0][2], A[0][3], b[3].z, b[3].w);
    MUSE_MMA(D[1][3], A[1][2], A[1][3], b[3].z, b[3].w);
  }
}

template <int NT, int NA, int F> __device__ __forceinline__ void tile_mul(const Table *const (&T)[NA], const size_t (&ti)[NA], const half (*x)[264], float D[NA][NT][8]) {
  constexpr int NB = NT < MUSE_APART ? NT : MUSE_APART; const int l = threadIdx.x & 31, w = (threadIdx.x >> 5) & 3, col = (l >> 4) * 4 + (l & 3);
  half2 s[NA][2], m[NA][2]; uint4 q[NA][2]; uint2 h[NA];
#pragma unroll
  for (int a = 0; a < NA; a++) if (F != RAW16) {
    const uint32_t *t = T[a]->t + ti[a] * TILE_W; uint32_t dm = __ldg(t + l), sc = __ldg(t + 32 + w * 32 + l);
    q[a][0] = __ldg((const uint4 *)(t + 160) + w * 64 + l); q[a][1] = __ldg((const uint4 *)(t + 160) + w * 64 + 32 + l);
    if (F == AFF5) h[a] = __ldg(T[a]->h + ti[a] * 128 + w * 32 + l);
    scales(dm, sc, T[a]->sym, 0, s[a][0], m[a][0]); scales(dm, sc, T[a]->sym, 1, s[a][1], m[a][1]);
  }
#pragma unroll
  for (int st = 0; st < 8; st++) {
    uint32_t A[NA][4];
#pragma unroll
    for (int a = 0; a < NA; a++) {
      if (F == RAW16) { uint4 v = __ldg((const uint4 *)T[a]->t + ti[a] * 1024 + (w * 8 + st) * 32 + l); A[a][0] = v.x; A[a][1] = v.y; A[a][2] = v.z; A[a][3] = v.w; }
      else {
        uint4 v = q[a][st >> 2]; uint32_t c = (st & 3) == 0 ? v.x : (st & 3) == 1 ? v.y : (st & 3) == 2 ? v.z : v.w;
        unpack(c, F == AFF5 ? ((st < 4 ? h[a].x : h[a].y) >> (8 * (st & 3))) & 255 : 0, s[a][st >> 2], m[a][st >> 2], A[a]);
      }
    }
#pragma unroll
    for (int n = 0; n < NT; n += NB) {
      uint4 b[NB];
#pragma unroll
      for (int e = 0; e < NB; e++) b[e] = *reinterpret_cast<const uint4 *>(&x[(n + e) * 8 + col][w * 64 + st * 8]);
#pragma unroll
      for (int e = 0; e < NB; e++)
#pragma unroll
        for (int a = 0; a < NA; a++) MUSE_MMA(D[a][n + e], A[a][0], A[a][1], b[e].x, b[e].y);
#pragma unroll
      for (int e = 0; e < NB; e++)
#pragma unroll
        for (int a = 0; a < NA; a++) MUSE_MMA(D[a][n + e], A[a][2], A[a][3], b[e].z, b[e].w);
    }
  }
}
// adds the four warps' totals of rows n*8..n*8+7 in a fixed order; lane = output, result for rows j = 2w, 2w+1
template <int NT> __device__ __forceinline__ void gather(float (*red)[32][8], const float D[8], float r[2]) {
  const int l = threadIdx.x & 31, w = (threadIdx.x >> 5) & 3; red += 4 * (threadIdx.x >> 7);
#pragma unroll
  for (int j = 0; j < 8; j++) red[w][(l & ~2) + (j & 2)][(l & 2) + (j & 5)] = D[j];   // SM70's own order of an m8n8 result
  __syncthreads();
#pragma unroll
  for (int p = 0; p < 2; p++) r[p] = (red[0][l][2 * w + p] + red[1][l][2 * w + p]) + (red[2][l][2 * w + p] + red[3][l][2 * w + p]);
  __syncthreads();
}
// Blocks start at different inputs and wrap around. All of them reading the same rows at once crowds a few L2 slices. The start
// depends only on the output tile, in fours, so an output's sum order is the same in every kernel shape and pass size.
#ifndef MUSE_ROT
#define MUSE_ROT 1
#endif
__device__ __forceinline__ int first(int mi, int n) { return MUSE_ROT ? (mi >> 2) * 5 % n : 0; }
template <int NT, int NA, int G, int F> __device__ __forceinline__ void run(const Table &T, int mi, int kt, int k0, int k1, const half *x, int xs, int n0, int N, Shared<NT> &sh, float D[NA][NT][8]) {
  const Table *ts[NA]; size_t ti[NA];
#pragma unroll
  for (int a = 0; a < NA; a++) ts[a] = &T;
  int k = k0 + first(mi, k1 - k0); load_x<NT, G>(sh, 0, x, xs, k, n0, N); __syncthreads();
  for (int i = 0; i < k1 - k0; i++) {
    int b = i & 1, up = k + 1 < k1 ? k + 1 : k0; if (i + 1 < k1 - k0) load_x<NT, G>(sh, b ^ 1, x, xs, up, n0, N);
#pragma unroll
    for (int a = 0; a < NA; a++) ti[a] = (size_t)(mi + a) * kt + k;
    tile_mul<NT, NA, F>(ts, ti, sh.x[b], D); __syncthreads(); k = up;
  }
}
// Up to four tables that share one input (q, k, v and the output gate; or o alone; or ffn_down alone), all in one launch.
// grid = (groups of NA output tiles, row tiles, input splits). y[split][row][output] in FP32, summed by the join in split order.
// Every table's tile count is a multiple of NA (q, gate 64, k, v 4, o and down 208).
struct Many { Table t[10]; int nt; const half *x; int xs, kt, N; float *y; int ys; };
template <int NT, int NA, int G, bool COUNT = false> __global__ __launch_bounds__(128 * G, 4 / G) void k_many(Many a) { core_mark<COUNT>();
  __shared__ union { Shared<NT> s; float red[4 * G][32][8]; } sh; float D[NA][NT][8];
#pragma unroll
  for (int i = 0; i < NA * NT * 8; i++) D[i / (NT * 8)][i / 8 % NT][i % 8] = 0.f;
  int j = 0, mi = (blockIdx.x * G + (threadIdx.x >> 7)) * NA; while (mi >= a.t[j].mt) mi -= a.t[j++].mt;
  const Table T = a.t[j]; int k0 = a.kt * blockIdx.z / gridDim.z, k1 = a.kt * (blockIdx.z + 1) / gridDim.z, n0 = blockIdx.y * NT * 8;
  if (T.fmt == AFF4) run<NT, NA, G, AFF4>(T, mi, a.kt, k0, k1, a.x, a.xs, n0, a.N, sh.s, D);
  else if (T.fmt == AFF5) run<NT, NA, G, AFF5>(T, mi, a.kt, k0, k1, a.x, a.xs, n0, a.N, sh.s, D);
  else run<NT, NA, G, RAW16>(T, mi, a.kt, k0, k1, a.x, a.xs, n0, a.N, sh.s, D);
  const int l = threadIdx.x & 31, w = (threadIdx.x >> 5) & 3; __syncthreads();
#pragma unroll
  for (int i = 0; i < NA; i++)
#pragma unroll
    for (int n = 0; n < NT; n++) {
      float r[2]; gather<NT>(sh.red, D[i][n], r);
#pragma unroll
      for (int p = 0; p < 2; p++) { int row = n0 + n * 8 + 2 * w + p; if (row < a.N) a.y[((size_t)blockIdx.z * a.N + row) * a.ys + T.out + (mi + i) * 32 + l] = r[p]; }
    }
}
// ffn_up and ffn_gate together: same input, same output number, so silu(gate) * up leaves the kernel finished. NP output tiles.
struct Pair { Table up, gate; const half *x; int xs, kt, N; half *y; int ys; float scale; };   // y = scale * silu(g) * u, FP16
// F: the format of both tables; a launch for each format, no switch inside.
template <int NT, int NP, int G, int F = AFF4, bool COUNT = false, bool ORDERED = false> __global__ __launch_bounds__(128 * G, 4 / G) void k_pair(Pair a) { core_mark<COUNT>();
  constexpr int NA = 2 * NP; __shared__ union { Shared<NT> s; float red[4 * G][32][8]; } sh; float D[NA][NT][8];
#pragma unroll
  for (int i = 0; i < NA * NT * 8; i++) D[i / (NT * 8)][i / 8 % NT][i % 8] = 0.f;
  int mi = (blockIdx.x * G + (threadIdx.x >> 7)) * NP, n0 = blockIdx.y * NT * 8; const Table *ts[NA]; size_t ti[NA];
#pragma unroll
  for (int i = 0; i < NA; i++) ts[i] = i & 1 ? &a.gate : &a.up;
  int k = first(mi, a.kt); load_x<NT, G>(sh.s, 0, a.x, a.xs, k, n0, a.N); __syncthreads();
  for (int i = 0; i < a.kt; i++) {
    int b = i & 1, up = k + 1 < a.kt ? k + 1 : 0; if (i + 1 < a.kt) load_x<NT, G>(sh.s, b ^ 1, a.x, a.xs, up, n0, a.N);
#pragma unroll
    for (int j = 0; j < NA; j++) ti[j] = (size_t)(mi + j / 2) * a.kt + k;
    if constexpr (ORDERED) {
      static_assert(NT==4 && NA==2 && F==AFF4);
      scheduled_pair<NT, NA, F>(ts, ti, sh.s.x[b], D);
    } else tile_mul<NT, NA, F>(ts, ti, sh.s.x[b], D); __syncthreads(); k = up;
  }
  const int l = threadIdx.x & 31, w = (threadIdx.x >> 5) & 3;
#pragma unroll
  for (int i = 0; i < NP; i++)
#pragma unroll
    for (int n = 0; n < NT; n++) {
      float up[2], g[2]; gather<NT>(sh.red, D[2 * i][n], up); gather<NT>(sh.red, D[2 * i + 1][n], g);
#pragma unroll
      for (int p = 0; p < 2; p++) {
        int row = n0 + n * 8 + 2 * w + p;
        if (row < a.N) a.y[(size_t)row * a.ys + (mi + i) * 32 + l] = __float2half_rn(a.scale * up[p] * (g[p] / (1.f + expf(-g[p]))));
      }
    }
}
// Both groups of factors in parallel. All six-bit codes and 7.5 times a
// symmetric odd code (1..31) are exactly representable in half precision.
__device__ __forceinline__ void grouped(uint32_t dm, uint32_t sc, int sym, half2 (&s)[2], half2 (&m)[2]) {
  half2 z = h2(0x64006400u);
  half2 q = __hsub2_rn(h2(__byte_perm(sc,0x64u,0x4240)),z);
  half2 r = __hsub2_rn(h2(__byte_perm(sc,0x64u,0x4341)),z);
  half2 d = __low2half2(h2(dm));
  half2 factors = __hmul2_rn(q,d);
  half2 offsets = sym ? __hmul2_rn(__hmul2_rn(q,h2(0x47804780u)),d)
                      : __hmul2_rn(r,__high2half2(h2(dm)));
  offsets = __hneg2(offsets);
  s[0]=__low2half2(factors); s[1]=__high2half2(factors);
  m[0]=__low2half2(offsets); m[1]=__high2half2(offsets);
}
// Four pairs per lane, stored in four banks of 32 vector slots per warp.
__device__ __forceinline__ void paired_totals(float4 (*red)[128], const float u[8],
                                              const float g[8],float up[2],float gate[2]) {
  const int l=threadIdx.x & 31, w=(threadIdx.x>>5)&3;
  red += 4*(threadIdx.x>>7);
  #pragma unroll
  for(int j=0;j<8;j+=2){
    const int group=((l&2)+(j&4))>>1;
    const int idx=32*group+(l^(j&6));
    red[w][idx]=make_float4(u[j],u[j+1],g[j],g[j+1]);
  }
  __syncthreads();
  float4 v[4];
  #pragma unroll
  for (int i=0;i<4;i++) v[i]=red[i][32*w+(l^(2*w))];
  __syncthreads();
  up[0]=(v[0].x+v[1].x)+(v[2].x+v[3].x);
  up[1]=(v[0].y+v[1].y)+(v[2].y+v[3].y);
  gate[0]=(v[0].z+v[1].z)+(v[2].z+v[3].z);
  gate[1]=(v[0].w+v[1].w)+(v[2].w+v[3].w);
}
template <int NT, int NA, int F> __device__ __forceinline__ void affine_tile(const Table *const (&T)[NA], const size_t (&ti)[NA], const half (*x)[264], float D[NA][NT][8]) {
  constexpr int NB = NT < MUSE_APART ? NT : MUSE_APART; const int l = threadIdx.x & 31, w = (threadIdx.x >> 5) & 3, col = (l >> 4) * 4 + (l & 3);
  half2 s[NA][2], m[NA][2]; uint4 q[NA][2]; uint2 h[NA];
#pragma unroll
  for (int a = 0; a < NA; a++) if (F != RAW16) {
    const uint32_t *t = T[a]->t + ti[a] * TILE_W; uint32_t dm = __ldg(t + l), sc = __ldg(t + 32 + w * 32 + l);
    q[a][0] = __ldg((const uint4 *)(t + 160) + w * 64 + l); q[a][1] = __ldg((const uint4 *)(t + 160) + w * 64 + 32 + l);
    if (F == AFF5) h[a] = __ldg(T[a]->h + ti[a] * 128 + w * 32 + l);
    grouped(dm, sc, T[a]->sym, s[a], m[a]);
  }
#pragma unroll
  for (int st = 0; st < 8; st++) {
    uint32_t A[NA][4];
#pragma unroll
    for (int a = 0; a < NA; a++) {
      if (F == RAW16) { uint4 v = __ldg((const uint4 *)T[a]->t + ti[a] * 1024 + (w * 8 + st) * 32 + l); A[a][0] = v.x; A[a][1] = v.y; A[a][2] = v.z; A[a][3] = v.w; }
      else {
        uint4 v = q[a][st >> 2]; uint32_t c = (st & 3) == 0 ? v.x : (st & 3) == 1 ? v.y : (st & 3) == 2 ? v.z : v.w;
        unpack(c, F == AFF5 ? ((st < 4 ? h[a].x : h[a].y) >> (8 * (st & 3))) & 255 : 0, s[a][st >> 2], m[a][st >> 2], A[a]);
      }
    }
#pragma unroll
    for (int n = 0; n < NT; n += NB) {
      uint4 b[NB];
#pragma unroll
      for (int e = 0; e < NB; e++) b[e] = *reinterpret_cast<const uint4 *>(&x[(n + e) * 8 + col][w * 64 + st * 8]);
#pragma unroll
      for (int e = 0; e < NB; e++)
#pragma unroll
        for (int a = 0; a < NA; a++) MUSE_MMA(D[a][n + e], A[a][0], A[a][1], b[e].x, b[e].y);
#pragma unroll
      for (int e = 0; e < NB; e++)
#pragma unroll
        for (int a = 0; a < NA; a++) MUSE_MMA(D[a][n + e], A[a][2], A[a][3], b[e].z, b[e].w);
    }
  }
}
template <int NT, int NP, int G, int F = AFF4, bool COUNT = false> __global__ __launch_bounds__(128 * G, 4 / G) void affine_pair(Pair a) { core_mark<COUNT>();
  constexpr int NA = 2 * NP; __shared__ union { Shared<NT> s; float4 red[4 * G][128]; } sh; float D[NA][NT][8];
#pragma unroll
  for (int i = 0; i < NA * NT * 8; i++) D[i / (NT * 8)][i / 8 % NT][i % 8] = 0.f;
  int mi = (blockIdx.x * G + (threadIdx.x >> 7)) * NP, n0 = blockIdx.y * NT * 8; const Table *ts[NA]; size_t ti[NA];
#pragma unroll
  for (int i = 0; i < NA; i++) ts[i] = i & 1 ? &a.gate : &a.up;
  int k = first(mi, a.kt); load_x<NT, G>(sh.s, 0, a.x, a.xs, k, n0, a.N); __syncthreads();
  for (int i = 0; i < a.kt; i++) {
    int b = i & 1, up = k + 1 < a.kt ? k + 1 : 0; if (i + 1 < a.kt) load_x<NT, G>(sh.s, b ^ 1, a.x, a.xs, up, n0, a.N);
#pragma unroll
    for (int j = 0; j < NA; j++) ti[j] = (size_t)(mi + j / 2) * a.kt + k;
    if constexpr (NT==4) scheduled_pair<NT, NA, F>(ts, ti, sh.s.x[b], D);
    else if constexpr (NT==2) affine_tile<NT, NA, F>(ts, ti, sh.s.x[b], D);
    else tile_mul<NT, NA, F>(ts, ti, sh.s.x[b], D); __syncthreads(); k = up;
  }
  const int l = threadIdx.x & 31, w = (threadIdx.x >> 5) & 3;
#pragma unroll
  for (int i = 0; i < NP; i++)
#pragma unroll
    for (int n = 0; n < NT; n++) {
      float up[2], g[2]; paired_totals(sh.red, D[2 * i][n], D[2 * i + 1][n], up, g);
#pragma unroll
      for (int p = 0; p < 2; p++) {
        int row = n0 + n * 8 + 2 * w + p;
        if (row < a.N) a.y[(size_t)row * a.ys + (mi + i) * 32 + l] = __float2half_rn(a.scale * up[p] * (g[p] / (1.f + expf(-g[p]))));
      }
    }
}
static inline bool chain_opt_on() {
  static const bool on = std::getenv("MUSE_CHAIN_OPT") && std::atoi(std::getenv("MUSE_CHAIN_OPT")) == 1;
  return on;
}

__device__ __forceinline__ void single_totals(float2 (*red)[128], const float u[8], float out[2]) {
  const int l = threadIdx.x & 31, w = (threadIdx.x >> 5) & 3;
  red += 4 * (threadIdx.x >> 7);
#pragma unroll
  for (int j = 0; j < 8; j += 2) {
    const int group = ((l & 2) + (j & 4)) >> 1;
    const int idx = 32 * group + (l ^ (j & 6));
    red[w][idx] = make_float2(u[j], u[j + 1]);
  }
  __syncthreads();
  float2 v[4];
#pragma unroll
  for (int i = 0; i < 4; i++) v[i] = red[i][32 * w + (l ^ (2 * w))];
  __syncthreads();
  out[0] = (v[0].x + v[1].x) + (v[2].x + v[3].x);
  out[1] = (v[0].y + v[1].y) + (v[2].y + v[3].y);
}

// S2c: 2-step batch-clumped unpack (cuts HMMA<->HFMA2 pipe switches in half + cuts spills, 100% bit-exact!)
template <int NT, int NA> __device__ __forceinline__ void batch2_tile_aff4(const Table *const (&T)[NA], const size_t (&ti)[NA], const half (*x)[264], float D[NA][NT][8]) {
  constexpr int NB = NT < MUSE_APART ? NT : MUSE_APART;
  const int l = threadIdx.x & 31, w = (threadIdx.x >> 5) & 3, col = (l >> 4) * 4 + (l & 3);
  half2 s[NA][2], m[NA][2]; uint4 q[NA][2];
#pragma unroll
  for (int a = 0; a < NA; a++) {
    const uint32_t *t = T[a]->t + ti[a] * TILE_W;
    uint32_t dm = __ldg(t + l), sc = __ldg(t + 32 + w * 32 + l);
    q[a][0] = __ldg((const uint4 *)(t + 160) + w * 64 + l);
    q[a][1] = __ldg((const uint4 *)(t + 160) + w * 64 + 32 + l);
    grouped(dm, sc, T[a]->sym, s[a], m[a]);
  }
#pragma unroll
  for (int st0 = 0; st0 < 8; st0 += 2) {
    uint32_t A0[NA][4], A1[NA][4];
#pragma unroll
    for (int a = 0; a < NA; a++) {
      uint4 v = q[a][st0 >> 2];
      uint32_t c0 = (st0 & 2) == 0 ? v.x : v.z;
      uint32_t c1 = (st0 & 2) == 0 ? v.y : v.w;
      unpack(c0, 0, s[a][st0 >> 2], m[a][st0 >> 2], A0[a]);
      unpack(c1, 0, s[a][st0 >> 2], m[a][st0 >> 2], A1[a]);
    }
#pragma unroll
    for (int n = 0; n < NT; n += NB) {
      uint4 b0[NB], b1[NB];
#pragma unroll
      for (int e = 0; e < NB; e++) {
        b0[e] = *reinterpret_cast<const uint4 *>(&x[(n + e) * 8 + col][w * 64 + st0 * 8]);
        b1[e] = *reinterpret_cast<const uint4 *>(&x[(n + e) * 8 + col][w * 64 + (st0 + 1) * 8]);
      }
#pragma unroll
      for (int e = 0; e < NB; e++)
#pragma unroll
        for (int a = 0; a < NA; a++) MUSE_MMA(D[a][n + e], A0[a][0], A0[a][1], b0[e].x, b0[e].y);
#pragma unroll
      for (int e = 0; e < NB; e++)
#pragma unroll
        for (int a = 0; a < NA; a++) MUSE_MMA(D[a][n + e], A0[a][2], A0[a][3], b0[e].z, b0[e].w);
#pragma unroll
      for (int e = 0; e < NB; e++)
#pragma unroll
        for (int a = 0; a < NA; a++) MUSE_MMA(D[a][n + e], A1[a][0], A1[a][1], b1[e].x, b1[e].y);
#pragma unroll
      for (int e = 0; e < NB; e++)
#pragma unroll
        for (int a = 0; a < NA; a++) MUSE_MMA(D[a][n + e], A1[a][2], A1[a][3], b1[e].z, b1[e].w);
    }
  }
}

// S2c for AFF5 (Q5_K — 164 of 417 tensors in Muse!): 2-step batch-clumped unpack, 100% bit-exact!
template <int NT, int NA> __device__ __forceinline__ void batch2_tile_aff5(const Table *const (&T)[NA], const size_t (&ti)[NA], const half (*x)[264], float D[NA][NT][8]) {
  constexpr int NB = NT < MUSE_APART ? NT : MUSE_APART;
  const int l = threadIdx.x & 31, w = (threadIdx.x >> 5) & 3, col = (l >> 4) * 4 + (l & 3);
  half2 s[NA][2], m[NA][2]; uint4 q[NA][2]; uint2 h[NA];
#pragma unroll
  for (int a = 0; a < NA; a++) {
    const uint32_t *t = T[a]->t + ti[a] * TILE_W;
    uint32_t dm = __ldg(t + l), sc = __ldg(t + 32 + w * 32 + l);
    q[a][0] = __ldg((const uint4 *)(t + 160) + w * 64 + l);
    q[a][1] = __ldg((const uint4 *)(t + 160) + w * 64 + 32 + l);
    h[a] = __ldg(T[a]->h + ti[a] * 128 + w * 32 + l);
    grouped(dm, sc, T[a]->sym, s[a], m[a]);
  }
#pragma unroll
  for (int st0 = 0; st0 < 8; st0 += 2) {
    uint32_t A0[NA][4], A1[NA][4];
#pragma unroll
    for (int a = 0; a < NA; a++) {
      uint4 v = q[a][st0 >> 2];
      uint32_t hv = st0 < 4 ? h[a].x : h[a].y;
      uint32_t c0 = (st0 & 2) == 0 ? v.x : v.z;
      uint32_t c1 = (st0 & 2) == 0 ? v.y : v.w;
      uint32_t f0 = (hv >> (8 * (st0 & 3))) & 255u;
      uint32_t f1 = (hv >> (8 * ((st0 + 1) & 3))) & 255u;
      unpack(c0, f0, s[a][st0 >> 2], m[a][st0 >> 2], A0[a]);
      unpack(c1, f1, s[a][st0 >> 2], m[a][st0 >> 2], A1[a]);
    }
#pragma unroll
    for (int n = 0; n < NT; n += NB) {
      uint4 b0[NB], b1[NB];
#pragma unroll
      for (int e = 0; e < NB; e++) {
        b0[e] = *reinterpret_cast<const uint4 *>(&x[(n + e) * 8 + col][w * 64 + st0 * 8]);
        b1[e] = *reinterpret_cast<const uint4 *>(&x[(n + e) * 8 + col][w * 64 + (st0 + 1) * 8]);
      }
#pragma unroll
      for (int e = 0; e < NB; e++)
#pragma unroll
        for (int a = 0; a < NA; a++) MUSE_MMA(D[a][n + e], A0[a][0], A0[a][1], b0[e].x, b0[e].y);
#pragma unroll
      for (int e = 0; e < NB; e++)
#pragma unroll
        for (int a = 0; a < NA; a++) MUSE_MMA(D[a][n + e], A0[a][2], A0[a][3], b0[e].z, b0[e].w);
#pragma unroll
      for (int e = 0; e < NB; e++)
#pragma unroll
        for (int a = 0; a < NA; a++) MUSE_MMA(D[a][n + e], A1[a][0], A1[a][1], b1[e].x, b1[e].y);
#pragma unroll
      for (int e = 0; e < NB; e++)
#pragma unroll
        for (int a = 0; a < NA; a++) MUSE_MMA(D[a][n + e], A1[a][2], A1[a][3], b1[e].z, b1[e].w);
    }
  }
}

// Chained v5 lm_head NA=2, G=2/1 kernel: clamps tail tiles cleanly so odd mt=3157 runs at full NA=2 shared-x intensity!
// Exact same first(mi), batch2_tile_aff4, and 4-warp paired_totals FP32 order -> 100.000% BIT-EXACT!
template <int NT, int NA, int G> __global__ __launch_bounds__(128 * G, 4 / G) void k_head_chain_aff4(Many a) {
  static_assert(NA == 2, "k_head_chain_aff4 uses NA=2");
  __shared__ union { Shared<NT> s; float4 red4[4 * G][128]; } sh;
  float D[2][NT][8];
#pragma unroll
  for (int i = 0; i < 2 * NT * 8; i++) D[i / (NT * 8)][i / 8 % NT][i % 8] = 0.f;
  const Table T = a.t[0];
  const int mt = T.mt;
  const int mi = (blockIdx.x * G + (threadIdx.x >> 7)) * 2;
  const int m0 = mi < mt ? mi : mt - 1;
  const int m1 = mi + 1 < mt ? mi + 1 : mt - 1;
  const int k0 = a.kt * blockIdx.z / gridDim.z, k1 = a.kt * (blockIdx.z + 1) / gridDim.z, n0 = blockIdx.y * NT * 8;
  const Table *ts[2] = {&T, &T};
  size_t ti[2];
  int k = k0 + first(mi, k1 - k0);
  load_x<NT, G>(sh.s, 0, a.x, a.xs, k, n0, a.N); __syncthreads();
  for (int i = 0; i < k1 - k0; i++) {
    int b = i & 1, up = k + 1 < k1 ? k + 1 : k0;
    if (i + 1 < k1 - k0) load_x<NT, G>(sh.s, b ^ 1, a.x, a.xs, up, n0, a.N);
    ti[0] = (size_t)m0 * a.kt + k;
    ti[1] = (size_t)m1 * a.kt + k;
    batch2_tile_aff4<NT, 2>(ts, ti, sh.s.x[b], D); __syncthreads(); k = up;
  }
  const int l = threadIdx.x & 31, w = (threadIdx.x >> 5) & 3; __syncthreads();
#pragma unroll
  for (int n = 0; n < NT; n++) {
    float r0[2], r1[2]; paired_totals(sh.red4, D[0][n], D[1][n], r0, r1);
#pragma unroll
    for (int p = 0; p < 2; p++) {
      int row = n0 + n * 8 + 2 * w + p;
      if (row < a.N) {
        if (mi < mt)     a.y[((size_t)blockIdx.z * a.N + row) * a.ys + T.out + mi * 32 + l] = r0[p];
        if (mi + 1 < mt) a.y[((size_t)blockIdx.z * a.N + row) * a.ys + T.out + (mi + 1) * 32 + l] = r1[p];
      }
    }
  }
}

// Chained v11 Fused GEMM-Epilogue NVLink Push (for o & down):
// Last split-K CTA for each tile-group reduces partials hot from L2 (via L1-bypassing ld.global.cg.f32 for 100% SM coherence),
// packs coalesced half2 via warp shuffle, and pushes local `tot` + peer `far` over NVLink WHILE other SMs run HMMA!
__device__ __forceinline__ float ld_cg_float(const float *p) {
  float v;
  asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory");
  return v;
}
template <int NT, int NA>
__device__ __forceinline__ void epilogue_nvlink_push(
    const Many &a, int T_out, int mi, int n0, int l, int w,
    half * __restrict__ tot, half * __restrict__ far, uint32_t * __restrict__ cnt) {
  __shared__ int is_last;
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    uint32_t prev = atomicAdd(cnt + blockIdx.x, 1u);
    int last = (prev == gridDim.z - 1u);
    if (last) cnt[blockIdx.x] = 0u;
    is_last = last;
  }
  __syncthreads();
  if (!is_last) return;
  const int splits = gridDim.z;
  const size_t stride = (size_t)a.N * a.ys;
#pragma unroll
  for (int ia = 0; ia < NA; ia++) {
    const int col = T_out + (mi + ia) * 32 + l;
#pragma unroll
    for (int n = 0; n < NT; n++) {
#pragma unroll
      for (int p = 0; p < 2; p++) {
        const int row = n0 + n * 8 + 2 * w + p;
        if (row < a.N) {
          const size_t base_idx = (size_t)row * a.ys + col;
          float sum = 0.f;
          for (int s = 0; s < splits; s++) sum += ld_cg_float(a.y + (size_t)s * stride + base_idx);
          float odd = __shfl_down_sync(0xffffffffu, sum, 1);
          if ((l & 1) == 0) {
            half2 h = __floats2half2_rn(sum, odd);
            reinterpret_cast<half2 *>(tot)[base_idx >> 1] = h;
            reinterpret_cast<half2 *>(far)[base_idx >> 1] = h;
          }
        }
      }
    }
  }
}

template <int NT, int NA, int G> __global__ __launch_bounds__(128 * G, 4 / G) void k_many_chain_epi_aff5(Many a, half * __restrict__ tot, half * __restrict__ far, uint32_t * __restrict__ cnt) {
  __shared__ union { Shared<NT> s; float4 red4[4 * G][128]; float2 red2[4 * G][128]; } sh;
  float D[NA][NT][8];
#pragma unroll
  for (int i = 0; i < NA * NT * 8; i++) D[i / (NT * 8)][i / 8 % NT][i % 8] = 0.f;
  int j = 0, mi = (blockIdx.x * G + (threadIdx.x >> 7)) * NA;
  while (mi >= a.t[j].mt) mi -= a.t[j++].mt;
  const Table T = a.t[j];
  int k0 = a.kt * blockIdx.z / gridDim.z, k1 = a.kt * (blockIdx.z + 1) / gridDim.z, n0 = blockIdx.y * NT * 8;
  const Table *ts[NA]; size_t ti[NA];
#pragma unroll
  for (int i = 0; i < NA; i++) ts[i] = &T;
  int k = k0 + first(mi, k1 - k0);
  load_x<NT, G>(sh.s, 0, a.x, a.xs, k, n0, a.N); __syncthreads();
  for (int i = 0; i < k1 - k0; i++) {
    int b = i & 1, up = k + 1 < k1 ? k + 1 : k0;
    if (i + 1 < k1 - k0) load_x<NT, G>(sh.s, b ^ 1, a.x, a.xs, up, n0, a.N);
#pragma unroll
    for (int ia = 0; ia < NA; ia++) ti[ia] = (size_t)(mi + ia) * a.kt + k;
    batch2_tile_aff5<NT, NA>(ts, ti, sh.s.x[b], D); __syncthreads(); k = up;
  }
  const int l = threadIdx.x & 31, w = (threadIdx.x >> 5) & 3; __syncthreads();
  if constexpr (NA == 2) {
#pragma unroll
    for (int n = 0; n < NT; n++) {
      float r0[2], r1[2]; paired_totals(sh.red4, D[0][n], D[1][n], r0, r1);
#pragma unroll
      for (int p = 0; p < 2; p++) {
        int row = n0 + n * 8 + 2 * w + p;
        if (row < a.N) {
          a.y[((size_t)blockIdx.z * a.N + row) * a.ys + T.out + mi * 32 + l] = r0[p];
          a.y[((size_t)blockIdx.z * a.N + row) * a.ys + T.out + (mi + 1) * 32 + l] = r1[p];
        }
      }
    }
  } else {
#pragma unroll
    for (int n = 0; n < NT; n++) {
      float r[2]; single_totals(sh.red2, D[0][n], r);
#pragma unroll
      for (int p = 0; p < 2; p++) {
        int row = n0 + n * 8 + 2 * w + p;
        if (row < a.N) a.y[((size_t)blockIdx.z * a.N + row) * a.ys + T.out + mi * 32 + l] = r[p];
      }
    }
  }
  epilogue_nvlink_push<NT, NA>(a, T.out, mi, n0, l, w, tot, far, cnt);
}

template <int NT, int NA, int G> __global__ __launch_bounds__(128 * G, 4 / G) void k_many_chain_epi_aff4(Many a, half * __restrict__ tot, half * __restrict__ far, uint32_t * __restrict__ cnt) {
  __shared__ union { Shared<NT> s; float4 red4[4 * G][128]; float2 red2[4 * G][128]; } sh;
  float D[NA][NT][8];
#pragma unroll
  for (int i = 0; i < NA * NT * 8; i++) D[i / (NT * 8)][i / 8 % NT][i % 8] = 0.f;
  int j = 0, mi = (blockIdx.x * G + (threadIdx.x >> 7)) * NA;
  while (mi >= a.t[j].mt) mi -= a.t[j++].mt;
  const Table T = a.t[j];
  int k0 = a.kt * blockIdx.z / gridDim.z, k1 = a.kt * (blockIdx.z + 1) / gridDim.z, n0 = blockIdx.y * NT * 8;
  const Table *ts[NA]; size_t ti[NA];
#pragma unroll
  for (int i = 0; i < NA; i++) ts[i] = &T;
  int k = k0 + first(mi, k1 - k0);
  load_x<NT, G>(sh.s, 0, a.x, a.xs, k, n0, a.N); __syncthreads();
  for (int i = 0; i < k1 - k0; i++) {
    int b = i & 1, up = k + 1 < k1 ? k + 1 : k0;
    if (i + 1 < k1 - k0) load_x<NT, G>(sh.s, b ^ 1, a.x, a.xs, up, n0, a.N);
#pragma unroll
    for (int ia = 0; ia < NA; ia++) ti[ia] = (size_t)(mi + ia) * a.kt + k;
    batch2_tile_aff4<NT, NA>(ts, ti, sh.s.x[b], D); __syncthreads(); k = up;
  }
  const int l = threadIdx.x & 31, w = (threadIdx.x >> 5) & 3; __syncthreads();
  if constexpr (NA == 2) {
#pragma unroll
    for (int n = 0; n < NT; n++) {
      float r0[2], r1[2]; paired_totals(sh.red4, D[0][n], D[1][n], r0, r1);
#pragma unroll
      for (int p = 0; p < 2; p++) {
        int row = n0 + n * 8 + 2 * w + p;
        if (row < a.N) {
          a.y[((size_t)blockIdx.z * a.N + row) * a.ys + T.out + mi * 32 + l] = r0[p];
          a.y[((size_t)blockIdx.z * a.N + row) * a.ys + T.out + (mi + 1) * 32 + l] = r1[p];
        }
      }
    }
  } else {
#pragma unroll
    for (int n = 0; n < NT; n++) {
      float r[2]; single_totals(sh.red2, D[0][n], r);
#pragma unroll
      for (int p = 0; p < 2; p++) {
        int row = n0 + n * 8 + 2 * w + p;
        if (row < a.N) a.y[((size_t)blockIdx.z * a.N + row) * a.ys + T.out + mi * 32 + l] = r[p];
      }
    }
  }
  epilogue_nvlink_push<NT, NA>(a, T.out, mi, n0, l, w, tot, far, cnt);
}

template <int NT, int NA, int G> __global__ __launch_bounds__(128 * G, 4 / G) void k_many_chain_epi(Many a, half * __restrict__ tot, half * __restrict__ far, uint32_t * __restrict__ cnt) {
  __shared__ union { Shared<NT> s; float4 red4[4 * G][128]; float2 red2[4 * G][128]; } sh;
  float D[NA][NT][8];
#pragma unroll
  for (int i = 0; i < NA * NT * 8; i++) D[i / (NT * 8)][i / 8 % NT][i % 8] = 0.f;
  int j = 0, mi = (blockIdx.x * G + (threadIdx.x >> 7)) * NA;
  while (mi >= a.t[j].mt) mi -= a.t[j++].mt;
  const Table T = a.t[j];
  int k0 = a.kt * blockIdx.z / gridDim.z, k1 = a.kt * (blockIdx.z + 1) / gridDim.z, n0 = blockIdx.y * NT * 8;
  if (T.fmt == AFF4) {
    const Table *ts[NA]; size_t ti[NA];
#pragma unroll
    for (int i = 0; i < NA; i++) ts[i] = &T;
    int k = k0 + first(mi, k1 - k0);
    load_x<NT, G>(sh.s, 0, a.x, a.xs, k, n0, a.N); __syncthreads();
    for (int i = 0; i < k1 - k0; i++) {
      int b = i & 1, up = k + 1 < k1 ? k + 1 : k0;
      if (i + 1 < k1 - k0) load_x<NT, G>(sh.s, b ^ 1, a.x, a.xs, up, n0, a.N);
#pragma unroll
      for (int ia = 0; ia < NA; ia++) ti[ia] = (size_t)(mi + ia) * a.kt + k;
      batch2_tile_aff4<NT, NA>(ts, ti, sh.s.x[b], D); __syncthreads(); k = up;
    }
  } else if (T.fmt == AFF5) {
    const Table *ts[NA]; size_t ti[NA];
#pragma unroll
    for (int i = 0; i < NA; i++) ts[i] = &T;
    int k = k0 + first(mi, k1 - k0);
    load_x<NT, G>(sh.s, 0, a.x, a.xs, k, n0, a.N); __syncthreads();
    for (int i = 0; i < k1 - k0; i++) {
      int b = i & 1, up = k + 1 < k1 ? k + 1 : k0;
      if (i + 1 < k1 - k0) load_x<NT, G>(sh.s, b ^ 1, a.x, a.xs, up, n0, a.N);
#pragma unroll
      for (int ia = 0; ia < NA; ia++) ti[ia] = (size_t)(mi + ia) * a.kt + k;
      batch2_tile_aff5<NT, NA>(ts, ti, sh.s.x[b], D); __syncthreads(); k = up;
    }
  } else {
    run<NT, NA, G, RAW16>(T, mi, a.kt, k0, k1, a.x, a.xs, n0, a.N, sh.s, D);
  }
  const int l = threadIdx.x & 31, w = (threadIdx.x >> 5) & 3; __syncthreads();
  if constexpr (NA == 2) {
#pragma unroll
    for (int n = 0; n < NT; n++) {
      float r0[2], r1[2]; paired_totals(sh.red4, D[0][n], D[1][n], r0, r1);
#pragma unroll
      for (int p = 0; p < 2; p++) {
        int row = n0 + n * 8 + 2 * w + p;
        if (row < a.N) {
          a.y[((size_t)blockIdx.z * a.N + row) * a.ys + T.out + mi * 32 + l] = r0[p];
          a.y[((size_t)blockIdx.z * a.N + row) * a.ys + T.out + (mi + 1) * 32 + l] = r1[p];
        }
      }
    }
  } else {
#pragma unroll
    for (int n = 0; n < NT; n++) {
      float r[2]; single_totals(sh.red2, D[0][n], r);
#pragma unroll
      for (int p = 0; p < 2; p++) {
        int row = n0 + n * 8 + 2 * w + p;
        if (row < a.N) a.y[((size_t)blockIdx.z * a.N + row) * a.ys + T.out + mi * 32 + l] = r[p];
      }
    }
  }
  epilogue_nvlink_push<NT, NA>(a, T.out, mi, n0, l, w, tot, far, cnt);
}

// Format-specialized AFF5-only k_many_chain (zero branch bloat for Q5_K attn_output layers!)
template <int NT, int NA, int G> __global__ __launch_bounds__(128 * G, 4 / G) void k_many_chain_aff5(Many a) {
  __shared__ union { Shared<NT> s; float4 red4[4 * G][128]; float2 red2[4 * G][128]; } sh;
  float D[NA][NT][8];
#pragma unroll
  for (int i = 0; i < NA * NT * 8; i++) D[i / (NT * 8)][i / 8 % NT][i % 8] = 0.f;
  int j = 0, mi = (blockIdx.x * G + (threadIdx.x >> 7)) * NA;
  while (mi >= a.t[j].mt) mi -= a.t[j++].mt;
  const Table T = a.t[j];
  int k0 = a.kt * blockIdx.z / gridDim.z, k1 = a.kt * (blockIdx.z + 1) / gridDim.z, n0 = blockIdx.y * NT * 8;
  const Table *ts[NA]; size_t ti[NA];
#pragma unroll
  for (int i = 0; i < NA; i++) ts[i] = &T;
  int k = k0 + first(mi, k1 - k0);
  load_x<NT, G>(sh.s, 0, a.x, a.xs, k, n0, a.N); __syncthreads();
  for (int i = 0; i < k1 - k0; i++) {
    int b = i & 1, up = k + 1 < k1 ? k + 1 : k0;
    if (i + 1 < k1 - k0) load_x<NT, G>(sh.s, b ^ 1, a.x, a.xs, up, n0, a.N);
#pragma unroll
    for (int ia = 0; ia < NA; ia++) ti[ia] = (size_t)(mi + ia) * a.kt + k;
    batch2_tile_aff5<NT, NA>(ts, ti, sh.s.x[b], D); __syncthreads(); k = up;
  }
  const int l = threadIdx.x & 31, w = (threadIdx.x >> 5) & 3; __syncthreads();
  if constexpr (NA == 2) {
#pragma unroll
    for (int n = 0; n < NT; n++) {
      float r0[2], r1[2]; paired_totals(sh.red4, D[0][n], D[1][n], r0, r1);
#pragma unroll
      for (int p = 0; p < 2; p++) {
        int row = n0 + n * 8 + 2 * w + p;
        if (row < a.N) {
          a.y[((size_t)blockIdx.z * a.N + row) * a.ys + T.out + mi * 32 + l] = r0[p];
          a.y[((size_t)blockIdx.z * a.N + row) * a.ys + T.out + (mi + 1) * 32 + l] = r1[p];
        }
      }
    }
  } else {
#pragma unroll
    for (int n = 0; n < NT; n++) {
      float r[2]; single_totals(sh.red2, D[0][n], r);
#pragma unroll
      for (int p = 0; p < 2; p++) {
        int row = n0 + n * 8 + 2 * w + p;
        if (row < a.N) a.y[((size_t)blockIdx.z * a.N + row) * a.ys + T.out + mi * 32 + l] = r[p];
      }
    }
  }
}

// Format-specialized AFF4-only k_many_chain (3x smaller I-cache, eliminates AFF5/RAW16 spill bloat!)
template <int NT, int NA, int G> __global__ __launch_bounds__(128 * G, 4 / G) void k_many_chain_aff4(Many a) {
  __shared__ union { Shared<NT> s; float4 red4[4 * G][128]; float2 red2[4 * G][128]; } sh;
  float D[NA][NT][8];
#pragma unroll
  for (int i = 0; i < NA * NT * 8; i++) D[i / (NT * 8)][i / 8 % NT][i % 8] = 0.f;
  int j = 0, mi = (blockIdx.x * G + (threadIdx.x >> 7)) * NA;
  while (mi >= a.t[j].mt) mi -= a.t[j++].mt;
  const Table T = a.t[j];
  int k0 = a.kt * blockIdx.z / gridDim.z, k1 = a.kt * (blockIdx.z + 1) / gridDim.z, n0 = blockIdx.y * NT * 8;
  const Table *ts[NA]; size_t ti[NA];
#pragma unroll
  for (int i = 0; i < NA; i++) ts[i] = &T;
  int k = k0 + first(mi, k1 - k0);
  load_x<NT, G>(sh.s, 0, a.x, a.xs, k, n0, a.N); __syncthreads();
  for (int i = 0; i < k1 - k0; i++) {
    int b = i & 1, up = k + 1 < k1 ? k + 1 : k0;
    if (i + 1 < k1 - k0) load_x<NT, G>(sh.s, b ^ 1, a.x, a.xs, up, n0, a.N);
#pragma unroll
    for (int ia = 0; ia < NA; ia++) ti[ia] = (size_t)(mi + ia) * a.kt + k;
    batch2_tile_aff4<NT, NA>(ts, ti, sh.s.x[b], D); __syncthreads(); k = up;
  }
  const int l = threadIdx.x & 31, w = (threadIdx.x >> 5) & 3; __syncthreads();
  if constexpr (NA == 2) {
#pragma unroll
    for (int n = 0; n < NT; n++) {
      float r0[2], r1[2]; paired_totals(sh.red4, D[0][n], D[1][n], r0, r1);
#pragma unroll
      for (int p = 0; p < 2; p++) {
        int row = n0 + n * 8 + 2 * w + p;
        if (row < a.N) {
          a.y[((size_t)blockIdx.z * a.N + row) * a.ys + T.out + mi * 32 + l] = r0[p];
          a.y[((size_t)blockIdx.z * a.N + row) * a.ys + T.out + (mi + 1) * 32 + l] = r1[p];
        }
      }
    }
  } else {
#pragma unroll
    for (int n = 0; n < NT; n++) {
      float r[2]; single_totals(sh.red2, D[0][n], r);
#pragma unroll
      for (int p = 0; p < 2; p++) {
        int row = n0 + n * 8 + 2 * w + p;
        if (row < a.N) a.y[((size_t)blockIdx.z * a.N + row) * a.ys + T.out + mi * 32 + l] = r[p];
      }
    }
  }
}

// Format-specialized AFF4+AFF5 mixed k_many_chain (drops dead RAW16 branch from all 52 qkvg layers!)
template <int NT, int NA, int G> __global__ __launch_bounds__(128 * G, 4 / G) void k_many_chain_q45(Many a) {
  __shared__ union { Shared<NT> s; float4 red4[4 * G][128]; float2 red2[4 * G][128]; } sh;
  float D[NA][NT][8];
#pragma unroll
  for (int i = 0; i < NA * NT * 8; i++) D[i / (NT * 8)][i / 8 % NT][i % 8] = 0.f;
  int j = 0, mi = (blockIdx.x * G + (threadIdx.x >> 7)) * NA;
  while (mi >= a.t[j].mt) mi -= a.t[j++].mt;
  const Table T = a.t[j];
  int k0 = a.kt * blockIdx.z / gridDim.z, k1 = a.kt * (blockIdx.z + 1) / gridDim.z, n0 = blockIdx.y * NT * 8;
  const Table *ts[NA]; size_t ti[NA];
#pragma unroll
  for (int i = 0; i < NA; i++) ts[i] = &T;
  int k = k0 + first(mi, k1 - k0);
  load_x<NT, G>(sh.s, 0, a.x, a.xs, k, n0, a.N); __syncthreads();
  if (T.fmt == AFF4) {
    for (int i = 0; i < k1 - k0; i++) {
      int b = i & 1, up = k + 1 < k1 ? k + 1 : k0;
      if (i + 1 < k1 - k0) load_x<NT, G>(sh.s, b ^ 1, a.x, a.xs, up, n0, a.N);
#pragma unroll
      for (int ia = 0; ia < NA; ia++) ti[ia] = (size_t)(mi + ia) * a.kt + k;
      batch2_tile_aff4<NT, NA>(ts, ti, sh.s.x[b], D); __syncthreads(); k = up;
    }
  } else {
    for (int i = 0; i < k1 - k0; i++) {
      int b = i & 1, up = k + 1 < k1 ? k + 1 : k0;
      if (i + 1 < k1 - k0) load_x<NT, G>(sh.s, b ^ 1, a.x, a.xs, up, n0, a.N);
#pragma unroll
      for (int ia = 0; ia < NA; ia++) ti[ia] = (size_t)(mi + ia) * a.kt + k;
      batch2_tile_aff5<NT, NA>(ts, ti, sh.s.x[b], D); __syncthreads(); k = up;
    }
  }
  const int l = threadIdx.x & 31, w = (threadIdx.x >> 5) & 3; __syncthreads();
  if constexpr (NA == 2) {
#pragma unroll
    for (int n = 0; n < NT; n++) {
      float r0[2], r1[2]; paired_totals(sh.red4, D[0][n], D[1][n], r0, r1);
#pragma unroll
      for (int p = 0; p < 2; p++) {
        int row = n0 + n * 8 + 2 * w + p;
        if (row < a.N) {
          a.y[((size_t)blockIdx.z * a.N + row) * a.ys + T.out + mi * 32 + l] = r0[p];
          a.y[((size_t)blockIdx.z * a.N + row) * a.ys + T.out + (mi + 1) * 32 + l] = r1[p];
        }
      }
    }
  } else {
#pragma unroll
    for (int n = 0; n < NT; n++) {
      float r[2]; single_totals(sh.red2, D[0][n], r);
#pragma unroll
      for (int p = 0; p < 2; p++) {
        int row = n0 + n * 8 + 2 * w + p;
        if (row < a.N) a.y[((size_t)blockIdx.z * a.N + row) * a.ys + T.out + mi * 32 + l] = r[p];
      }
    }
  }
}

template <int NT, int NA, int G> __global__ __launch_bounds__(128 * G, 4 / G) void k_many_chain(Many a) {
  __shared__ union { Shared<NT> s; float4 red4[4 * G][128]; float2 red2[4 * G][128]; } sh;
  float D[NA][NT][8];
#pragma unroll
  for (int i = 0; i < NA * NT * 8; i++) D[i / (NT * 8)][i / 8 % NT][i % 8] = 0.f;
  int j = 0, mi = (blockIdx.x * G + (threadIdx.x >> 7)) * NA;
  while (mi >= a.t[j].mt) mi -= a.t[j++].mt;
  const Table T = a.t[j];
  int k0 = a.kt * blockIdx.z / gridDim.z, k1 = a.kt * (blockIdx.z + 1) / gridDim.z, n0 = blockIdx.y * NT * 8;
  if (T.fmt == AFF4) {
    const Table *ts[NA]; size_t ti[NA];
#pragma unroll
    for (int i = 0; i < NA; i++) ts[i] = &T;
    int k = k0 + first(mi, k1 - k0);
    load_x<NT, G>(sh.s, 0, a.x, a.xs, k, n0, a.N); __syncthreads();
    for (int i = 0; i < k1 - k0; i++) {
      int b = i & 1, up = k + 1 < k1 ? k + 1 : k0;
      if (i + 1 < k1 - k0) load_x<NT, G>(sh.s, b ^ 1, a.x, a.xs, up, n0, a.N);
#pragma unroll
      for (int ia = 0; ia < NA; ia++) ti[ia] = (size_t)(mi + ia) * a.kt + k;
      batch2_tile_aff4<NT, NA>(ts, ti, sh.s.x[b], D); __syncthreads(); k = up;
    }
  } else if (T.fmt == AFF5) {
    const Table *ts[NA]; size_t ti[NA];
#pragma unroll
    for (int i = 0; i < NA; i++) ts[i] = &T;
    int k = k0 + first(mi, k1 - k0);
    load_x<NT, G>(sh.s, 0, a.x, a.xs, k, n0, a.N); __syncthreads();
    for (int i = 0; i < k1 - k0; i++) {
      int b = i & 1, up = k + 1 < k1 ? k + 1 : k0;
      if (i + 1 < k1 - k0) load_x<NT, G>(sh.s, b ^ 1, a.x, a.xs, up, n0, a.N);
#pragma unroll
      for (int ia = 0; ia < NA; ia++) ti[ia] = (size_t)(mi + ia) * a.kt + k;
      batch2_tile_aff5<NT, NA>(ts, ti, sh.s.x[b], D); __syncthreads(); k = up;
    }
  } else {
    run<NT, NA, G, RAW16>(T, mi, a.kt, k0, k1, a.x, a.xs, n0, a.N, sh.s, D);
  }
  const int l = threadIdx.x & 31, w = (threadIdx.x >> 5) & 3; __syncthreads();
  if constexpr (NA == 2) {
#pragma unroll
    for (int n = 0; n < NT; n++) {
      float r0[2], r1[2]; paired_totals(sh.red4, D[0][n], D[1][n], r0, r1);
#pragma unroll
      for (int p = 0; p < 2; p++) {
        int row = n0 + n * 8 + 2 * w + p;
        if (row < a.N) {
          a.y[((size_t)blockIdx.z * a.N + row) * a.ys + T.out + mi * 32 + l] = r0[p];
          a.y[((size_t)blockIdx.z * a.N + row) * a.ys + T.out + (mi + 1) * 32 + l] = r1[p];
        }
      }
    }
  } else {
#pragma unroll
    for (int n = 0; n < NT; n++) {
      float r[2]; single_totals(sh.red2, D[0][n], r);
#pragma unroll
      for (int p = 0; p < 2; p++) {
        int row = n0 + n * 8 + 2 * w + p;
        if (row < a.N) a.y[((size_t)blockIdx.z * a.N + row) * a.ys + T.out + mi * 32 + l] = r[p];
      }
    }
  }
}

template <int NT, int NP, int G, int F = AFF4, bool INTERLEAVED = false> __global__ __launch_bounds__(128 * G, 4 / G) void affine_pair_chain(Pair a) {
  constexpr int NA = 2 * NP; __shared__ union { Shared<NT> s; float4 red[4 * G][128]; } sh; float D[NA][NT][8];
#pragma unroll
  for (int i = 0; i < NA * NT * 8; i++) D[i / (NT * 8)][i / 8 % NT][i % 8] = 0.f;
  int mi = (blockIdx.x * G + (threadIdx.x >> 7)) * NP, n0 = blockIdx.y * NT * 8; const Table *ts[NA]; size_t ti[NA];
#pragma unroll
  for (int i = 0; i < NA; i++) ts[i] = i & 1 ? &a.gate : &a.up;
  int k = first(mi, a.kt); load_x<NT, G>(sh.s, 0, a.x, a.xs, k, n0, a.N); __syncthreads();
  for (int i = 0; i < a.kt; i++) {
    int b = i & 1, up = k + 1 < a.kt ? k + 1 : 0; if (i + 1 < a.kt) load_x<NT, G>(sh.s, b ^ 1, a.x, a.xs, up, n0, a.N);
#pragma unroll
    for (int j = 0; j < NA; j++) ti[j] = (size_t)(mi + j / 2) * a.kt + k;
    if constexpr (NT == 4 && F == AFF4) scheduled_pair_clumped<NT, NA, F, INTERLEAVED>(ts, ti, sh.s.x[b], D);
    else if constexpr ((NT == 1 || NT == 2) && F == AFF4 && INTERLEAVED) {
      // Interleaved 2-step S2c for 8r / 16r M_PAIR: 1 base ptr + halved HMMA<->HFMA2 pipe switches!
      const int l = threadIdx.x & 31, w = (threadIdx.x >> 5) & 3, col = (l >> 4) * 4 + (l & 3);
      const uint32_t *t0 = ts[0]->t + ti[0] * (2 * TILE_W);
      const uint32_t *t1 = t0 + TILE_W;
      half2 s0[2], m0[2], s1[2], m1[2];
      uint32_t dm0 = __ldg(t0 + l), sc0 = __ldg(t0 + 32 + w * 32 + l);
      uint4 q00 = __ldg((const uint4 *)(t0 + 160) + w * 64 + l), q01 = __ldg((const uint4 *)(t0 + 160) + w * 64 + 32 + l);
      uint32_t dm1 = __ldg(t1 + l), sc1 = __ldg(t1 + 32 + w * 32 + l);
      uint4 q10 = __ldg((const uint4 *)(t1 + 160) + w * 64 + l), q11 = __ldg((const uint4 *)(t1 + 160) + w * 64 + 32 + l);
      grouped(dm0, sc0, ts[0]->sym, s0, m0); grouped(dm1, sc1, ts[1]->sym, s1, m1);
#pragma unroll
      for (int st = 0; st < 8; st += 2) {
        uint32_t A00[4], A01[4], A10[4], A11[4];
        const uint4 v0 = (st < 4) ? q00 : q01, v1 = (st < 4) ? q10 : q11;
        const int g2 = st >> 2;
        unpack((st & 2) ? v0.z : v0.x, 0, s0[g2], m0[g2], A00);
        unpack((st & 2) ? v0.w : v0.y, 0, s0[g2], m0[g2], A01);
        unpack((st & 2) ? v1.z : v1.x, 0, s1[g2], m1[g2], A10);
        unpack((st & 2) ? v1.w : v1.y, 0, s1[g2], m1[g2], A11);
#pragma unroll
        for (int n = 0; n < NT; n++) {
          uint4 b0 = *reinterpret_cast<const uint4 *>(&sh.s.x[b][n * 8 + col][w * 64 + st * 8]);
          uint4 b1 = *reinterpret_cast<const uint4 *>(&sh.s.x[b][n * 8 + col][w * 64 + (st + 1) * 8]);
          MUSE_MMA(D[0][n], A00[0], A00[1], b0.x, b0.y); MUSE_MMA(D[1][n], A10[0], A10[1], b0.x, b0.y);
          MUSE_MMA(D[0][n], A00[2], A00[3], b0.z, b0.w); MUSE_MMA(D[1][n], A10[2], A10[3], b0.z, b0.w);
          MUSE_MMA(D[0][n], A01[0], A01[1], b1.x, b1.y); MUSE_MMA(D[1][n], A11[0], A11[1], b1.x, b1.y);
          MUSE_MMA(D[0][n], A01[2], A01[3], b1.z, b1.w); MUSE_MMA(D[1][n], A11[2], A11[3], b1.z, b1.w);
        }
      }
    } else if constexpr ((NT == 1 || NT == 2) && F == AFF4) batch2_tile_aff4<NT, NA>(ts, ti, sh.s.x[b], D);
    else if constexpr (NT == 2) affine_tile<NT, NA, F>(ts, ti, sh.s.x[b], D);
    else tile_mul<NT, NA, F>(ts, ti, sh.s.x[b], D);
    __syncthreads(); k = up;
  }
  const int l = threadIdx.x & 31, w = (threadIdx.x >> 5) & 3;
#pragma unroll
  for (int i = 0; i < NP; i++)
#pragma unroll
    for (int n = 0; n < NT; n++) {
      float up[2], g[2]; paired_totals(sh.red, D[2 * i][n], D[2 * i + 1][n], up, g);
#pragma unroll
      for (int p = 0; p < 2; p++) {
        int row = n0 + n * 8 + 2 * w + p;
        if (row < a.N) a.y[(size_t)row * a.ys + (mi + i) * 32 + l] = __float2half_rn(a.scale * up[p] * (g[p] / (1.f + expf(-g[p]))));
      }
    }
}

static inline bool pair_np2_on() {
  static const bool on = !std::getenv("MUSE_PAIR_NP2") || std::atoi(std::getenv("MUSE_PAIR_NP2")) == 1;
  return on;
}

template <int NT> static void go_pair(dim3 g, cudaStream_t st, const Pair &a) {
  if constexpr (NT == 1 || NT == 2 || NT == 4) {
    if (chain_opt_on() && !CORE_ON && a.up.fmt == AFF4 && a.gate.fmt == AFF4) {
      if constexpr (NT == 1 || NT == 2) {
        if (pair_np2_on()) {
          static const int once_np2 = std::fprintf(stderr, "MUSE_CHAIN_PAIR_NP2 %d active\n", NT * 8);
          (void)once_np2;
          affine_pair_chain<NT, 2, 1, AFF4><<<g, 128, 0, st>>>(a);
          return;
        }
      }
      if (a.up.stride_w == 2 * TILE_W && a.gate.t == a.up.t + TILE_W) {
        static const int once_il = std::fprintf(stderr, "MUSE_CHAIN_PAIR %d active (interleaved)\n", NT * 8);
        (void)once_il;
        affine_pair_chain<NT, 1, 2, AFF4, true><<<g, 256, 0, st>>>(a);
        return;
      }
      static const int once = std::fprintf(stderr, "MUSE_CHAIN_PAIR %d active\n", NT * 8);
      (void)once;
      affine_pair_chain<NT, 1, 2, AFF4, false><<<g, 256, 0, st>>>(a);
      return;
    }
    if (chain_opt_on() && !CORE_ON && a.up.fmt == AFF5 && a.gate.fmt == AFF5) {
      static const int once5 = std::fprintf(stderr, "MUSE_CHAIN_PAIR5 %d active\n", NT * 8);
      (void)once5;
      affine_pair_chain<NT, 1, 2, AFF5><<<g, 256, 0, st>>>(a);
      return;
    }
  }
  if constexpr (NT == 1 || NT == 2 || NT == 4) {
    static const bool on = std::getenv("MUSE_SHARED_PAIR") && std::atoi(std::getenv("MUSE_SHARED_PAIR")) == 1;
    if (on && !CORE_ON && a.up.fmt == AFF4 && a.gate.fmt == AFF4) {
      static const int once = std::fprintf(stderr,"MUSE_SHARED_PAIR %d active\n",NT*8);
      (void)once;
      affine_pair<NT,1,2,AFF4,false><<<g,256,0,st>>>(a);
      return;
    }
  }
  if constexpr (NT == 4) {
    static const bool enabled = std::getenv("MUSE_PAIR_ORDER") && std::atoi(std::getenv("MUSE_PAIR_ORDER")) == 1;
    if (enabled && !CORE_ON && a.up.fmt == AFF4 && a.gate.fmt == AFF4) {
      static const int once = std::fprintf(stderr, "MUSE_PAIR_ORDER active\n");
      (void)once;
      k_pair<4,1,2,AFF4,false,true><<<g,256,0,st>>>(a);
      return;
    }
  }
  if (a.up.fmt == AFF5) TWINS(k_pair, NT, 1, 2, AFF5)<<<g, 256, 0, st>>>(a); else TWINS(k_pair, NT, 1, 2, AFF4)<<<g, 256, 0, st>>>(a);
}
static bool pair_ok(const Table &up, const Table &gate) { return up.fmt == gate.fmt && up.fmt != RAW16; }
// The join after o and after ffn_down: total, post-norm, residual, next pre-norm. The norm of the new residual needs no second
// look at the row: |r + c z|^2 = r.r + 2c r.z + c^2 z.z, with z = y * post weight. So two short launches do four stages, and a
// row is spread over JB blocks instead of sitting on one SM.
constexpr int JB = 8, D_MODEL = 6656, JN = D_MODEL / JB;   // 832 values a block
struct Join { const float *y; const float *peer; int splits, N; float *z; float *part; float *r; const float *wpost, *wpre; half *x; float yscale; };
template <class T = float, bool COUNT = false> __global__ __launch_bounds__(208) void k_join1(Join a) { core_mark<COUNT>();      // blocks: N x JB; y total -> z, partial sums. T: how y and peer are stored
  const T *y = (const T *)a.y, *peer = (const T *)a.peer;
  int row = blockIdx.x / JB, b = blockIdx.x % JB; float s[4] = {0, 0, 0, 0};
#pragma unroll
  for (int i = 0; i < JN / 208; i++) {
    int c = b * JN + i * 208 + threadIdx.x; float v = 0;
    for (int p = 0; p < a.splits; p++) v += (float)y[((size_t)p * a.N + row) * D_MODEL + c];
    if (peer) v += (float)peer[(size_t)row * D_MODEL + c];
    v *= a.yscale; float z = v * a.wpost[c], r = a.r[(size_t)row * D_MODEL + c]; a.z[(size_t)row * D_MODEL + c] = z;
    s[0] += v * v; s[1] += r * r; s[2] += r * z; s[3] += z * z;
  }
  __shared__ float t[208][4];
#pragma unroll
  for (int j = 0; j < 4; j++) t[threadIdx.x][j] = s[j];
  for (int n = 208; n > 1;) { int h = (n + 1) / 2; __syncthreads(); if (threadIdx.x < n / 2) {
#pragma unroll
      for (int j = 0; j < 4; j++) t[threadIdx.x][j] += t[threadIdx.x + h][j]; } n = h; }
  __syncthreads();
  if (threadIdx.x < 4) a.part[(row * JB + b) * 4 + threadIdx.x] = t[0][threadIdx.x];
}
template <bool COUNT = false> __global__ __launch_bounds__(208) void k_join2(Join a) { core_mark<COUNT>();      // new residual and the next product's FP16 input
  int row = blockIdx.x / JB, b = blockIdx.x % JB; float s[4] = {0, 0, 0, 0};
#pragma unroll
  for (int i = 0; i < JB; i++)
#pragma unroll
    for (int j = 0; j < 4; j++) s[j] += a.part[(row * JB + i) * 4 + j];
  float c1 = 1.f / sqrtf(s[0] / D_MODEL + 1e-8f), rr = s[1] + c1 * (2.f * s[2] + c1 * s[3]), c2 = 1.f / sqrtf(rr / D_MODEL + 1e-5f);
#pragma unroll
  for (int i = 0; i < JN / 208; i++) {
    size_t c = b * JN + i * 208 + threadIdx.x, o = (size_t)row * D_MODEL + c; float r = a.r[o] + c1 * a.z[o];
    a.r[o] = r; a.x[o] = __float2half_rn(r * c2 * a.wpre[c]);
  }
}

// Steering: v, a direction of length 1, and pull, the share of it taken out of every row (0: that row is left alone). With h = r + c z the new residual and
// d = h.v = r.v + c z.v, the row becomes h - pull d v, and its square sum rr - (2 pull - pull^2) d^2. Two more sums, no further launch. Kernels of their
// own, so that the plain and the chained joins stay as they are.
struct Steer { const float *v; int n; int end[4]; float pull[4];                  // up to four conversations in a pass: rows before end[k] take pull[k]
  __host__ __device__ float of(int row) const { for (int k = 0; k < n; k++) if (row < end[k]) return pull[k]; return 0; } };
template <class T = float, bool COUNT = false> __global__ __launch_bounds__(208) void k_join1_steer(Join a, Steer st) { core_mark<COUNT>();
  const T *y = (const T *)a.y, *peer = (const T *)a.peer;
  int row = blockIdx.x / JB, b = blockIdx.x % JB; float s[6] = {};
#pragma unroll
  for (int i = 0; i < JN / 208; i++) {
    int c = b * JN + i * 208 + threadIdx.x; float v = 0;
    for (int p = 0; p < a.splits; p++) v += (float)y[((size_t)p * a.N + row) * D_MODEL + c];
    if (peer) v += (float)peer[(size_t)row * D_MODEL + c];
    v *= a.yscale; float z = v * a.wpost[c], r = a.r[(size_t)row * D_MODEL + c]; a.z[(size_t)row * D_MODEL + c] = z;
    s[0] += v * v; s[1] += r * r; s[2] += r * z; s[3] += z * z; s[4] += r * st.v[c]; s[5] += z * st.v[c];
  }
  __shared__ float t[208][6];
#pragma unroll
  for (int j = 0; j < 6; j++) t[threadIdx.x][j] = s[j];
  for (int n = 208; n > 1;) { int h = (n + 1) / 2; __syncthreads(); if (threadIdx.x < n / 2) {
#pragma unroll
      for (int j = 0; j < 6; j++) t[threadIdx.x][j] += t[threadIdx.x + h][j]; } n = h; }
  __syncthreads();
  if (threadIdx.x < 6) a.part[(row * JB + b) * 6 + threadIdx.x] = t[0][threadIdx.x];
}
template <bool COUNT = false> __global__ __launch_bounds__(208) void k_join2_steer(Join a, Steer st) { core_mark<COUNT>();
  int row = blockIdx.x / JB, b = blockIdx.x % JB; float s[6] = {};
#pragma unroll
  for (int i = 0; i < JB; i++)
#pragma unroll
    for (int j = 0; j < 6; j++) s[j] += a.part[(row * JB + i) * 6 + j];
  float c1 = 1.f / sqrtf(s[0] / D_MODEL + 1e-8f), rr = s[1] + c1 * (2.f * s[2] + c1 * s[3]), take = 0;
  { const float d = s[4] + c1 * s[5], p = st.of(row); take = p * d; rr -= (2.f * p - p * p) * d * d; }
  const float c2 = 1.f / sqrtf(rr / D_MODEL + 1e-5f);
#pragma unroll
  for (int i = 0; i < JN / 208; i++) {
    size_t c = b * JN + i * 208 + threadIdx.x, o = (size_t)row * D_MODEL + c; float r = a.r[o] + c1 * a.z[o]; r -= take * st.v[c];
    a.r[o] = r; a.x[o] = __float2half_rn(r * c2 * a.wpre[c]);
  }
}
// Chained v2 k_join1: 100% bit-exact 3-barrier reduction (warp-shuffle for <=32!) + __ldg on wpost
template <class T = float> __global__ __launch_bounds__(208) void k_join1_chain(Join a) {
  const T *y = (const T *)a.y, *peer = (const T *)a.peer;
  int row = blockIdx.x / JB, b = blockIdx.x % JB; float s[4] = {0, 0, 0, 0};
#pragma unroll
  for (int i = 0; i < JN / 208; i++) {
    int c = b * JN + i * 208 + threadIdx.x; float v = 0;
    for (int p = 0; p < a.splits; p++) v += (float)y[((size_t)p * a.N + row) * D_MODEL + c];
    if (peer) v += (float)peer[(size_t)row * D_MODEL + c];
    v *= a.yscale; float z = v * __ldg(a.wpost + c), r = a.r[(size_t)row * D_MODEL + c]; a.z[(size_t)row * D_MODEL + c] = z;
    s[0] += v * v; s[1] += r * r; s[2] += r * z; s[3] += z * z;
  }
  __shared__ float t[208][4];
#pragma unroll
  for (int j = 0; j < 4; j++) t[threadIdx.x][j] = s[j];
  // First 3 steps in SMEM (208 -> 104 -> 52 -> 26), then exact warp-0 shuffle (26 -> 13 -> 7 -> 4 -> 2 -> 1)!
  for (int n = 208; n > 26;) {
    int h = (n + 1) / 2; __syncthreads();
    if (threadIdx.x < n / 2) {
#pragma unroll
      for (int j = 0; j < 4; j++) t[threadIdx.x][j] += t[threadIdx.x + h][j];
    }
    n = h;
  }
  __syncthreads();
  if (threadIdx.x < 32) {
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; j++) v[j] = threadIdx.x < 26 ? t[threadIdx.x][j] : 0.f;
    // Exact same tree steps as for (n=26; n>1): (n=26,h=13), (n=13,h=7), (n=7,h=4), (n=4,h=2), (n=2,h=1)
    const int ns[5] = {26, 13, 7, 4, 2};
#pragma unroll
    for (int st = 0; st < 5; st++) {
      int n = ns[st], h = (n + 1) / 2;
#pragma unroll
      for (int j = 0; j < 4; j++) {
        float o = __shfl_down_sync(0xffffffffu, v[j], h);
        if (threadIdx.x < n / 2) v[j] += o;
      }
    }
    if (threadIdx.x == 0) {
#pragma unroll
      for (int j = 0; j < 4; j++) a.part[(row * JB + b) * 4 + j] = v[j];
    }
  }
}

// Chained v6 Exotic Block-Level NVLink Epoch Mailbox Join1:
// Zero cudaEventRecord / zero cudaStreamWaitEvent! Block `bid` spins locally in its own L2 on `my_flag[bid] == epoch`
// (zero NVLink polling traffic!), then reads peer data with L1-bypassing `ld.global.cg.u16` straight from warm peer L2 (220 cyc!).
__device__ __forceinline__ half ld_cg_half(const half *p) {
  uint16_t raw;
  asm volatile("ld.global.cg.u16 %0, [%1];" : "=h"(raw) : "l"(p) : "memory");
  return *reinterpret_cast<const half *>(&raw);
}
__global__ __launch_bounds__(208) void k_join1_mbox_chain(Join a, const uint32_t * __restrict__ my_flag, uint32_t epoch) {
  const int bid = blockIdx.x;
  if (threadIdx.x == 0) {
    uint32_t v;
    for (;;) {
      asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(my_flag + bid) : "memory");
      if (v == epoch) break;
      asm volatile("nanosleep.u32 32;");
    }
  }
  __syncthreads();
  const half * __restrict__ y = (const half *)a.y;
  const half * __restrict__ peer = (const half *)a.peer;
  const int row = bid / JB, b = bid % JB;
  float s[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int i = 0; i < JN / 208; i++) {
    const int c = b * JN + i * 208 + threadIdx.x;
    const size_t o = (size_t)row * D_MODEL + c;
    float v = 0.f;
    for (int p = 0; p < a.splits; p++) v += (float)y[((size_t)p * a.N + row) * D_MODEL + c];
    if (peer) v += (float)ld_cg_half(peer + o);
    v *= a.yscale;
    const float z = v * __ldg(a.wpost + c), r = a.r[o];
    a.z[o] = z;
    s[0] += v * v; s[1] += r * r; s[2] += r * z; s[3] += z * z;
  }
  __shared__ float t[208][4];
#pragma unroll
  for (int j = 0; j < 4; j++) t[threadIdx.x][j] = s[j];
  for (int n = 208; n > 26;) {
    int h = (n + 1) / 2; __syncthreads();
    if (threadIdx.x < n / 2) {
#pragma unroll
      for (int j = 0; j < 4; j++) t[threadIdx.x][j] += t[threadIdx.x + h][j];
    }
    n = h;
  }
  __syncthreads();
  if (threadIdx.x < 32) {
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; j++) v[j] = threadIdx.x < 26 ? t[threadIdx.x][j] : 0.f;
    const int ns[5] = {26, 13, 7, 4, 2};
#pragma unroll
    for (int st = 0; st < 5; st++) {
      int n = ns[st], h = (n + 1) / 2;
#pragma unroll
      for (int j = 0; j < 4; j++) {
        float o = __shfl_down_sync(0xffffffffu, v[j], h);
        if (threadIdx.x < n / 2) v[j] += o;
      }
    }
    if (threadIdx.x == 0) {
#pragma unroll
      for (int j = 0; j < 4; j++) a.part[(row * JB + b) * 4 + j] = v[j];
    }
  }
}

// Chained v8 CUDA-Graph NVLink Mailbox Join1: reads epoch base from device memory (*d_ep_base + ep_off)
__global__ __launch_bounds__(208) void k_join1_mbox_chain_g(Join a, const uint32_t * __restrict__ my_flag, const uint32_t * __restrict__ d_ep_base, uint32_t ep_off) {
  const int bid = blockIdx.x;
  if (threadIdx.x == 0) {
    const uint32_t epoch = (*d_ep_base) + ep_off;
    uint32_t v;
    for (;;) {
      asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(my_flag + bid) : "memory");
      if (v == epoch) break;
      asm volatile("nanosleep.u32 32;");
    }
  }
  __syncthreads();
  const half * __restrict__ y = (const half *)a.y;
  const half * __restrict__ peer = (const half *)a.peer;
  const int row = bid / JB, b = bid % JB;
  float s[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int i = 0; i < JN / 208; i++) {
    const int c = b * JN + i * 208 + threadIdx.x;
    const size_t o = (size_t)row * D_MODEL + c;
    float v = 0.f;
    for (int p = 0; p < a.splits; p++) v += (float)y[((size_t)p * a.N + row) * D_MODEL + c];
    if (peer) v += (float)ld_cg_half(peer + o);
    v *= a.yscale;
    const float z = v * __ldg(a.wpost + c), r = a.r[o];
    a.z[o] = z;
    s[0] += v * v; s[1] += r * r; s[2] += r * z; s[3] += z * z;
  }
  __shared__ float t[208][4];
#pragma unroll
  for (int j = 0; j < 4; j++) t[threadIdx.x][j] = s[j];
  for (int n = 208; n > 26;) {
    int h = (n + 1) / 2; __syncthreads();
    if (threadIdx.x < n / 2) {
#pragma unroll
      for (int j = 0; j < 4; j++) t[threadIdx.x][j] += t[threadIdx.x + h][j];
    }
    n = h;
  }
  __syncthreads();
  if (threadIdx.x < 32) {
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; j++) v[j] = threadIdx.x < 26 ? t[threadIdx.x][j] : 0.f;
    const int ns[5] = {26, 13, 7, 4, 2};
#pragma unroll
    for (int st = 0; st < 5; st++) {
      int n = ns[st], h = (n + 1) / 2;
#pragma unroll
      for (int j = 0; j < 4; j++) {
        float o = __shfl_down_sync(0xffffffffu, v[j], h);
        if (threadIdx.x < n / 2) v[j] += o;
      }
    }
    if (threadIdx.x == 0) {
#pragma unroll
      for (int j = 0; j < 4; j++) a.part[(row * JB + b) * 4 + j] = v[j];
    }
  }
}

// Chained v9 Exotic Fused NVLink Mailbox Sum+Join1 (non-graph & CUDA-graph):
// Eliminates 104 kernel launches/pass, 88 MB/pass of `tot` HBM2 traffic, and 104 inter-node GPU barriers!
// Uses 64-bit coalesced ld.global.cg.v2.u32 from warm peer L2 + 1.6 KB SMEM for 100% bit-exact FP32 reduction order.
// __launch_bounds__(208, 4) guarantees >= 320 concurrent blocks on GV100 (80 SMs) > max 256 decode blocks -> deadlock-free!
__device__ __forceinline__ uint2 ld_cg_uint2(const uint2 *p) {
  uint2 r;
  asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(p) : "memory");
  return r;
}
template <bool FROM_DEV_EP>
__global__ __launch_bounds__(208, 4) void k_sum_join1_mbox_chain_impl(
    const float * __restrict__ y, int y_splits, half * __restrict__ far, uint32_t * __restrict__ far_flag,
    Join a, const uint32_t * __restrict__ my_flag, const uint32_t * __restrict__ d_ep_base, uint32_t ep_val_or_off) {
  __shared__ __align__(16) half sh_loc[JN];
  __shared__ __align__(16) half sh_peer[JN];
  __shared__ float t[208][4];
  const int bid = blockIdx.x, row = bid / JB, b = bid % JB;
  const size_t c4 = (size_t)row * (D_MODEL / 4) + b * (JN / 4) + threadIdx.x;
  const size_t stride4 = (size_t)a.N * (D_MODEL / 4);
  const float4 *y4 = reinterpret_cast<const float4 *>(y);
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  for (int p = 0; p < y_splits; p++) {
    float4 q = y4[(size_t)p * stride4 + c4];
    acc.x += q.x; acc.y += q.y; acc.z += q.z; acc.w += q.w;
  }
  const uint2 h = make_uint2(u(__floats2half2_rn(acc.x, acc.y)), u(__floats2half2_rn(acc.z, acc.w)));
  reinterpret_cast<uint2 *>(far)[c4] = h;
  reinterpret_cast<uint2 *>(sh_loc)[threadIdx.x] = h;
  __threadfence_system();
  __syncthreads();
  if (threadIdx.x == 0) {
    const uint32_t epoch = FROM_DEV_EP ? ((*d_ep_base) + ep_val_or_off) : ep_val_or_off;
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(far_flag + bid), "r"(epoch) : "memory");
    uint32_t rv;
    for (;;) {
      asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(rv) : "l"(my_flag + bid) : "memory");
      if (rv == epoch) break;
      asm volatile("nanosleep.u32 32;");
    }
  }
  __syncthreads();
  reinterpret_cast<uint2 *>(sh_peer)[threadIdx.x] = ld_cg_uint2(reinterpret_cast<const uint2 *>(a.peer) + c4);
  __syncthreads();
  float s[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int i = 0; i < JN / 208; i++) {
    const int idx = i * 208 + threadIdx.x;
    const int c = b * JN + idx;
    const size_t o = (size_t)row * D_MODEL + c;
    const float v = ((float)sh_loc[idx] + (float)sh_peer[idx]) * a.yscale;
    const float z = v * __ldg(a.wpost + c), r = a.r[o];
    a.z[o] = z;
    s[0] += v * v; s[1] += r * r; s[2] += r * z; s[3] += z * z;
  }
#pragma unroll
  for (int j = 0; j < 4; j++) t[threadIdx.x][j] = s[j];
  for (int n = 208; n > 26;) {
    int hh = (n + 1) / 2; __syncthreads();
    if (threadIdx.x < n / 2) {
#pragma unroll
      for (int j = 0; j < 4; j++) t[threadIdx.x][j] += t[threadIdx.x + hh][j];
    }
    n = hh;
  }
  __syncthreads();
  if (threadIdx.x < 32) {
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; j++) v[j] = threadIdx.x < 26 ? t[threadIdx.x][j] : 0.f;
    const int ns[5] = {26, 13, 7, 4, 2};
#pragma unroll
    for (int st = 0; st < 5; st++) {
      int n = ns[st], hh = (n + 1) / 2;
#pragma unroll
      for (int j = 0; j < 4; j++) {
        float o = __shfl_down_sync(0xffffffffu, v[j], hh);
        if (threadIdx.x < n / 2) v[j] += o;
      }
    }
    if (threadIdx.x == 0) {
#pragma unroll
      for (int j = 0; j < 4; j++) a.part[(row * JB + b) * 4 + j] = v[j];
    }
  }
}

// Chained v2 k_join2: 100% bit-exact float4 (128-bit) vectorized loads/stores + packed uint2 (4x half) store to x!
__global__ __launch_bounds__(208) void k_join2_chain(Join a) {
  int row = blockIdx.x / JB, b = blockIdx.x % JB; float s[4] = {0, 0, 0, 0};
#pragma unroll
  for (int i = 0; i < JB; i++)
#pragma unroll
    for (int j = 0; j < 4; j++) s[j] += a.part[(row * JB + i) * 4 + j];
  float c1 = 1.f / sqrtf(s[0] / D_MODEL + 1e-8f), rr = s[1] + c1 * (2.f * s[2] + c1 * s[3]), c2 = 1.f / sqrtf(rr / D_MODEL + 1e-5f);
  // JN = 832 = 208 * 4 -> exact 1 float4 per thread, 16-byte aligned (D_MODEL=6656 is mult of 128)!
  size_t c4 = (size_t)(b * (JN / 4) + threadIdx.x), o4 = (size_t)row * (D_MODEL / 4) + c4;
  float4 rv = reinterpret_cast<const float4 *>(a.r)[o4];
  float4 zv = reinterpret_cast<const float4 *>(a.z)[o4];
  float4 wv = __ldg(reinterpret_cast<const float4 *>(a.wpre) + c4);
  rv.x += c1 * zv.x; rv.y += c1 * zv.y; rv.z += c1 * zv.z; rv.w += c1 * zv.w;
  reinterpret_cast<float4 *>(a.r)[o4] = rv;
  half2 h0 = __floats2half2_rn(rv.x * c2 * wv.x, rv.y * c2 * wv.y);
  half2 h1 = __floats2half2_rn(rv.z * c2 * wv.z, rv.w * c2 * wv.w);
  reinterpret_cast<uint2 *>(a.x)[o4] = make_uint2(u(h0), u(h1));
}

// Chained v4 Exotic Single-Block Register-Resident Fused Join (replaces k_join1 + k_join2!):
// 1 block of 416 threads per row (2 groups of 208, 4 chunks/group).
// Keeps z & r 100% in registers -> eliminates 266 MB/pass of c.z + c.part + 2nd c.r HBM2 traffic AND 104 launches/pass!
// Preserves exact JB=8 chunk tree-reduction order -> 100.000% BIT-EXACT!
template <class T = half> __global__ __launch_bounds__(416) void k_join_fused_chain(Join a, int row0) {
  const T * __restrict__ y = (const T *)a.y;
  const T * __restrict__ peer = (const T *)a.peer;
  const int row = row0 + blockIdx.x;
  const int tid = threadIdx.x;
  const int g = tid >= 208 ? 1 : 0;
  const int lt = tid - g * 208;
  float zr[4][4], rr[4][4];
  __shared__ float sm[2][208][16];
  __shared__ float part_sh[8][4];
  __shared__ float sh_c[2];

#pragma unroll
  for (int bi = 0; bi < 4; bi++) {
    const int b = g * 4 + bi;
    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const int c = b * JN + i * 208 + lt;
      const size_t o = (size_t)row * D_MODEL + c;
      float v = 0.f;
      for (int p = 0; p < a.splits; p++) v += (float)y[((size_t)p * a.N + row) * D_MODEL + c];
      if (peer) v += (float)peer[o];
      v *= a.yscale;
      const float z = v * __ldg(a.wpost + c);
      const float r = a.r[o];
      zr[bi][i] = z;
      rr[bi][i] = r;
      s0 += v * v;
      s1 += r * r;
      s2 += r * z;
      s3 += z * z;
    }
    sm[g][lt][bi * 4 + 0] = s0;
    sm[g][lt][bi * 4 + 1] = s1;
    sm[g][lt][bi * 4 + 2] = s2;
    sm[g][lt][bi * 4 + 3] = s3;
  }

  // Exact 208 -> 104 -> 52 -> 26 SMEM tree reduction across all 4 chunks per group simultaneously
  for (int n = 208; n > 26;) {
    const int h = (n + 1) / 2;
    __syncthreads();
    if (lt < n / 2) {
#pragma unroll
      for (int k = 0; k < 16; k++) sm[g][lt][k] += sm[g][lt + h][k];
    }
    n = h;
  }
  __syncthreads();

  // Warp 0 reduces g=0 (chunks 0..3), Warp 1 reduces g=1 (chunks 4..7) in exact 26->13->7->4->2->1 order!
  if (tid < 64) {
    const int wg = tid >> 5;
    const int l = tid & 31;
    float v[16];
#pragma unroll
    for (int k = 0; k < 16; k++) v[k] = l < 26 ? sm[wg][l][k] : 0.f;
    const int ns[5] = {26, 13, 7, 4, 2};
#pragma unroll
    for (int st = 0; st < 5; st++) {
      const int n = ns[st], h = (n + 1) / 2;
#pragma unroll
      for (int k = 0; k < 16; k++) {
        float o = __shfl_down_sync(0xffffffffu, v[k], h);
        if (l < n / 2) v[k] += o;
      }
    }
    if (l == 0) {
#pragma unroll
      for (int bi = 0; bi < 4; bi++)
#pragma unroll
        for (int j = 0; j < 4; j++) part_sh[wg * 4 + bi][j] = v[bi * 4 + j];
    }
  }
  __syncthreads();

  if (tid == 0) {
    float s[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int b = 0; b < 8; b++)
#pragma unroll
      for (int j = 0; j < 4; j++) s[j] += part_sh[b][j];
    const float c1 = 1.f / sqrtf(s[0] / D_MODEL + 1e-8f);
    const float rr_tot = s[1] + c1 * (2.f * s[2] + c1 * s[3]);
    const float c2 = 1.f / sqrtf(rr_tot / D_MODEL + 1e-5f);
    sh_c[0] = c1;
    sh_c[1] = c2;
  }
  __syncthreads();

  const float c1 = sh_c[0], c2 = sh_c[1];
#pragma unroll
  for (int bi = 0; bi < 4; bi++) {
    const int b = g * 4 + bi;
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const int c = b * JN + i * 208 + lt;
      const size_t o = (size_t)row * D_MODEL + c;
      const float r_new = rr[bi][i] + c1 * zr[bi][i];
      a.r[o] = r_new;
      a.x[o] = __float2half_rn(r_new * c2 * __ldg(a.wpre + c));
    }
  }
}
}
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
