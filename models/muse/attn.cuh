// Attention of a writing pass, one card's half: 16 query heads that all share ONE key/value head. Session memory in FP16.
// k_prep: totals of the splits, q and k norm, rotation, q kept, k and v appended.  k_attn: scores, softmax, value sums over one
// segment of the memory.  k_out: adds the segments, times sigmoid(gate), writes the FP16 input of attention-output.
// One rule for rows: segments and chunks sit at fixed memory slots, masked keys add exactly 0, all totals are FP32.
#pragma once
#include "product.cuh"
namespace muse {
constexpr int HD = 128, NH = 16, QOUT = 4352, CK = 32;                          // CK keys a chunk
constexpr float QW = 3.869999885559082f;                                        // attn_q_norm, one value in all 52 layers; k is 1
struct Sess { half *K, *V; int row0, rows, pos0, cap, seg, nseg, b0, p0, ng; };       // cap 0: all positions; else a ring, window 2048
// ng: groups of queries. Blocks go strip by strip, so the groups on one strip run side by side and share what the L2 holds.
// K[slot][128]. V[slot / 8][dim][slot % 8], so 8 keys of one dimension are one load.
constexpr int WINDOW = 2048, MAXS = 16;
// tree: rows of a session may be rival guesses. Row r stands at position pos0 + dep[r] and sees, among the new rows, those in see[r]; slots go by row number.
struct Attn { Sess s[MAXS]; int ns; bool tree; unsigned see[32]; short dep[32]; const float *y; int splits, N; half *q; float *pm, *pl, *po; const double *freq; half *xo; };
__device__ __forceinline__ int sess_of_row(const Attn &a, int row) { int i = 0; while (i + 1 < a.ns && row >= a.s[i + 1].row0) i++; return i; }

template <bool COUNT = false> __global__ __launch_bounds__(128) void k_prep(Attn a) { core_mark<COUNT>();                          // blocks: N x 18: 16 query heads, k, v
  const int row = blockIdx.x / 18, h = blockIdx.x % 18, d = threadIdx.x; __shared__ float t[HD], n[HD];
  float v = 0; for (int p = 0; p < a.splits; p++) v += a.y[((size_t)p * a.N + row) * QOUT + h * HD + d];
  const Sess &s = a.s[sess_of_row(a, row)]; int pos = s.pos0 + row - s.row0, slot = s.cap ? pos % s.cap : pos;
  if (h == 17) { s.V[((size_t)(slot >> 3) * HD + d) * 8 + (slot & 7)] = __float2half_rn(v); return; }
  if (a.tree) pos = s.pos0 + a.dep[row];
  t[d] = v; n[d] = v * v;
#pragma unroll
  for (int k = 64; k; k >>= 1) { __syncthreads(); if (d < k) n[d] += n[d + k]; }
  __syncthreads();
  float c = (h < 16 ? QW : 1.f) / sqrtf(n[0] / HD + 1e-5f); double ang = fmod(pos * a.freq[d >> 1], 6.283185307179586); float sn, cs; sincosf((float)ang, &sn, &cs);
  float o = d & 1 ? t[d - 1] * sn + t[d] * cs : t[d] * cs - t[d + 1] * sn; half r = __float2half_rn(o * c);
  if (h < 16) a.q[((size_t)row * NH + h) * HD + d] = r; else s.K[(size_t)slot * HD + d] = r;
}

// Chained v2 k_prep: 100% bit-exact 3-barrier reduction (warp-shuffle for k=16..1!)
__global__ __launch_bounds__(128) void k_prep_chain(Attn a) {
  const int row = blockIdx.x / 18, h = blockIdx.x % 18, d = threadIdx.x; __shared__ float t[HD], n[HD];
  float v = 0; for (int p = 0; p < a.splits; p++) v += a.y[((size_t)p * a.N + row) * QOUT + h * HD + d];
  const Sess &s = a.s[sess_of_row(a, row)]; int pos = s.pos0 + row - s.row0, slot = s.cap ? pos % s.cap : pos;
  if (h == 17) { s.V[((size_t)(slot >> 3) * HD + d) * 8 + (slot & 7)] = __float2half_rn(v); return; }
  if (a.tree) pos = s.pos0 + a.dep[row];
  t[d] = v; n[d] = v * v;
  __syncthreads();
  if (d < 64) n[d] += n[d + 64];
  __syncthreads();
  if (d < 32) {
    float sum = n[d] + n[d + 32];
#pragma unroll
    for (int k = 16; k; k >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, k);
    if (d == 0) n[0] = sum;
  }
  __syncthreads();
  float c = (h < 16 ? QW : 1.f) / sqrtf(n[0] / HD + 1e-5f); double ang = fmod(pos * a.freq[d >> 1], 6.283185307179586); float sn, cs; sincosf((float)ang, &sn, &cs);
  float o = d & 1 ? t[d - 1] * sn + t[d] * cs : t[d] * cs - t[d + 1] * sn; half r = __float2half_rn(o * c);
  if (h < 16) a.q[((size_t)row * NH + h) * HD + d] = r; else s.K[(size_t)slot * HD + d] = r;
}

// A multiply leaves lane l with 4 keys (l&2)+(j&5) of queries (l&~2)+(j&2), and the value sums live in the same lanes for the same two
// queries. So softmax happens where the scores land; only maxima and the finished weights cross shared memory.
template <int G> struct Score { union { struct { half p[G * 32][CK]; float m[G * 32][8]; }; float x[G * 4][32][8]; }; };        // dynamic: static memory stops at 48 KB
// H: query heads a row on this key/value head. ALL: rows see each other both ways (the drafter's block)
template <int G, int H = NH, bool ALL = false, bool COUNT = false> __global__ __launch_bounds__(128 * G, 4 / G) void k_attn(Attn a) { core_mark<COUNT>();   // G groups of 32 queries share each chunk of keys
  int si = 0; while (si + 1 < a.ns && (int)blockIdx.x >= a.s[si + 1].b0) si++;
  const Sess s = a.s[si]; const int b = blockIdx.x - s.b0, seg = b / s.ng, qg = b % s.ng;
  const int l = threadIdx.x & 31, w = (threadIdx.x >> 5) & 3, g = threadIdx.x >> 7, col = (l >> 4) * 4 + (l & 3), qi = g * 32 + l, q = qg * 32 * G + qi;
  const int row = q / H, qpos = s.pos0 + row, last = s.pos0 + s.rows - 1; const bool live = row < s.rows;
  __shared__ __align__(16) half K[2][CK][136]; __shared__ __align__(16) half V[2][CK / 8][HD][8];
  extern __shared__ __align__(16) char dyn[]; Score<G> &P = *(Score<G> *)dyn;
  uint4 Q[16]; float O[4][8], m[2] = {-INFINITY, -INFINITY}, tot[2] = {0, 0}; const int q0 = g * 32 + (l & ~2), part = w * 2 + (l >> 1 & 1);
#pragma unroll
  for (int d = 0; d < 16; d++) Q[d] = live ? __ldg((const uint4 *)a.q + ((size_t)(s.row0 + row) * H + q % H) * 16 + d) : make_uint4(0, 0, 0, 0);
#pragma unroll
  for (int i = 0; i < 32; i++) O[i >> 3][i & 7] = 0;
  const int slots = s.cap ? s.cap : last + 1, from = seg * s.seg, nc = (min(slots, from + s.seg) - from + CK - 1) / CK;
  auto load = [&](int f, int c) {                                               // 512 + 512 pieces of 16 bytes
#pragma unroll
    for (int i = 0; i < 4 / G; i++) { int e = threadIdx.x + i * 128 * G; size_t at = from + c * CK;
      uint4 k = __ldg((const uint4 *)(s.K + at * HD) + e), v = __ldg((const uint4 *)(s.V + at * HD) + e);
      *(uint4 *)&K[f][e >> 4][(e & 15) * 8] = k; *(uint4 *)&V[f][e >> 7][e & 127][0] = v; }
  };
  load(0, 0); __syncthreads();
  const int lap = s.cap ? last / s.cap * s.cap : 0, span = s.cap ? WINDOW : 1 << 30;
  for (int c = 0; c < nc; c++) {
    const int f = c & 1; if (c + 1 < nc) load(f ^ 1, c + 1);
    // Position of this chunk's first slot on the ring's present lap; a slot past `last` still holds the lap before.
    const int first = from + c * CK + lap;
    const bool open = first + CK - 1 <= (ALL ? last : s.pos0) && first > last - span;            // every key visible to every row: no mask at all
    float D[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int d = 0; d < 16; d++) { uint4 k = *(const uint4 *)&K[f][w * 8 + col][d * 8]; MUSE_MMA(D, Q[d].x, Q[d].y, k.x, k.y); MUSE_MMA(D, Q[d].z, Q[d].w, k.z, k.w); }
#pragma unroll
    for (int j = 0; j < 8; j++) D[j] *= 0.08838834764831845f;
    if (!open) {
#pragma unroll
      for (int j = 0; j < 8; j++) { int slot = first + w * 8 + (l & 2) + (j & 5), pos = slot > last && s.cap ? slot - s.cap : slot, qr = (qg * 32 * G + q0 + (j & 2)) / H, qp = s.pos0 + qr; bool hid = !ALL && pos > qp;
        if (!ALL && a.tree) { const int r = s.row0 + min(qr, s.rows - 1); qp = s.pos0 + a.dep[r]; hid = pos > last || (pos >= s.pos0 && !(a.see[r] >> (pos - s.pos0) & 1)); }
        if (pos < 0 || hid || pos <= qp - span) D[j] = -INFINITY; }
    }
#pragma unroll
    for (int r = 0; r < 2; r++) P.m[q0 + r * 2][part] = fmaxf(fmaxf(D[r * 2], D[r * 2 + 1]), fmaxf(D[r * 2 + 4], D[r * 2 + 5]));
    __syncthreads();
    float sc[2];
#pragma unroll
    for (int r = 0; r < 2; r++) {
      const float4 x = *(const float4 *)&P.m[q0 + r * 2][0], y = *(const float4 *)&P.m[q0 + r * 2][4];
      const float mn = fmaxf(m[r], fmaxf(fmaxf(fmaxf(x.x, x.y), fmaxf(x.z, x.w)), fmaxf(fmaxf(y.x, y.y), fmaxf(y.z, y.w)))), lo = fmaxf(mn, -1e30f);
      sc[r] = m[r] == mn ? 1.f : __expf(m[r] - mn); m[r] = mn; float sum = 0;     // lo: with every key masked, exp(-inf) is still 0
#pragma unroll
      for (int k = 0; k < 8; k += 4) { float p0 = __expf(D[r * 2 + k] - lo), p1 = __expf(D[r * 2 + k + 1] - lo); sum += p0 + p1;
        *(half2 *)&P.p[q0 + r * 2][w * 8 + (l & 2) + k] = __floats2half2_rn(p0, p1); }
      tot[r] = tot[r] * sc[r] + sum;
    }
#pragma unroll
    for (int i = 0; i < 32; i++) O[i >> 3][i & 7] *= sc[i >> 1 & 1];
    __syncthreads();
#pragma unroll
    for (int kb = 0; kb < CK / 8; kb++) { uint4 p = *(const uint4 *)&P.p[qi][kb * 8];
#pragma unroll
      for (int n = 0; n < 4; n++) { uint4 v = *(const uint4 *)&V[f][kb][w * 32 + n * 8 + col][0]; MUSE_MMA(O[n], p.x, p.y, v.x, v.y); MUSE_MMA(O[n], p.z, p.w, v.z, v.w); } }
    __syncthreads();
  }
  P.m[q0][part] = tot[0]; P.m[q0 + 2][part] = tot[1]; __syncthreads();
  const size_t pt = s.p0 + (size_t)seg * s.rows * H;                            // partials: [segment][query]
  if (w == 0 && live) { a.pm[pt + q] = m[l >> 1 & 1]; const float *t = P.m[qi]; a.pl[pt + q] = ((t[0] + t[1]) + (t[2] + t[3])) + ((t[4] + t[5]) + (t[6] + t[7])); }
  __syncthreads(); auto &X = P.x[threadIdx.x >> 5];                             // turned round first: whole 32-byte pieces go out, not 8 bytes here and there
#pragma unroll
  for (int n = 0; n < 4; n++) {
#pragma unroll
    for (int j = 0; j < 8; j++) X[(l & ~2) + (j & 2)][(l & 2) + (j & 5)] = O[n][j];
    __syncwarp();
#pragma unroll
    for (int i = l; i < 64; i += 32) { const int t = qg * 32 * G + g * 32 + (i >> 1); if (t < s.rows * H) *(float4 *)&a.po[(pt + t) * HD + w * 32 + n * 8 + (i & 1) * 4] = *(const float4 *)&X[i >> 1][(i & 1) * 4]; }
    __syncwarp();
  }
}

// Chained GV100 Silicon Attention: exact k_attn + hardware LDS.U.128.ZD zero-skip (SASS-patched) + K/V .EF cache policy!
template <int G, int H = NH, bool ALL = false> __global__ __launch_bounds__(128 * G, 4 / G) void k_attn_chain(Attn a) {
  int si = 0; while (si + 1 < a.ns && (int)blockIdx.x >= a.s[si + 1].b0) si++;
  const Sess s = a.s[si]; const int b = blockIdx.x - s.b0, seg = b / s.ng, qg = b % s.ng;
  const int l = threadIdx.x & 31, w = (threadIdx.x >> 5) & 3, g = threadIdx.x >> 7, col = (l >> 4) * 4 + (l & 3), qi = g * 32 + l, q = qg * 32 * G + qi;
  const int row = q / H, qpos = s.pos0 + row, last = s.pos0 + s.rows - 1; const bool live = row < s.rows;
  __shared__ __align__(16) half K[2][CK][136]; __shared__ __align__(16) half V[2][CK / 8][HD][8];
  extern __shared__ __align__(16) char dyn[]; Score<G> &P = *(Score<G> *)dyn;
  uint4 Q[16]; float O[4][8], m[2] = {-INFINITY, -INFINITY}, tot[2] = {0, 0}; const int q0 = g * 32 + (l & ~2), part = w * 2 + (l >> 1 & 1);
#pragma unroll
  for (int d = 0; d < 16; d++) Q[d] = live ? __ldg((const uint4 *)a.q + ((size_t)(s.row0 + row) * H + q % H) * 16 + d) : make_uint4(0, 0, 0, 0);
#pragma unroll
  for (int i = 0; i < 32; i++) O[i >> 3][i & 7] = 0;
  const int slots = s.cap ? s.cap : last + 1, from = seg * s.seg, nc = (min(slots, from + s.seg) - from + CK - 1) / CK;
  auto load = [&](int f, int c) {
#pragma unroll
    for (int i = 0; i < 4 / G; i++) { int e = threadIdx.x + i * 128 * G; size_t at = from + c * CK;
      uint4 k = __ldg((const uint4 *)(s.K + at * HD) + e), v = __ldg((const uint4 *)(s.V + at * HD) + e);
      *(uint4 *)&K[f][e >> 4][(e & 15) * 8] = k; *(uint4 *)&V[f][e >> 7][e & 127][0] = v; }
  };
  load(0, 0); __syncthreads();
  const int lap = s.cap ? last / s.cap * s.cap : 0, span = s.cap ? WINDOW : 1 << 30;
  for (int c = 0; c < nc; c++) {
    const int f = c & 1; if (c + 1 < nc) load(f ^ 1, c + 1);
    const int first = from + c * CK + lap;
    const bool open = first + CK - 1 <= (ALL ? last : s.pos0) && first > last - span;
    float D[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int d = 0; d < 16; d++) { uint4 k = *(const uint4 *)&K[f][w * 8 + col][d * 8]; MUSE_MMA(D, Q[d].x, Q[d].y, k.x, k.y); MUSE_MMA(D, Q[d].z, Q[d].w, k.z, k.w); }
#pragma unroll
    for (int j = 0; j < 8; j++) D[j] *= 0.08838834764831845f;
    if (!open) {
#pragma unroll
      for (int j = 0; j < 8; j++) { int slot = first + w * 8 + (l & 2) + (j & 5), pos = slot > last && s.cap ? slot - s.cap : slot, qr = (qg * 32 * G + q0 + (j & 2)) / H, qp = s.pos0 + qr; bool hid = !ALL && pos > qp;
        if (!ALL && a.tree) { const int r = s.row0 + min(qr, s.rows - 1); qp = s.pos0 + a.dep[r]; hid = pos > last || (pos >= s.pos0 && !(a.see[r] >> (pos - s.pos0) & 1)); }
        if (pos < 0 || hid || pos <= qp - span) D[j] = -INFINITY; }
    }
#pragma unroll
    for (int r = 0; r < 2; r++) P.m[q0 + r * 2][part] = fmaxf(fmaxf(D[r * 2], D[r * 2 + 1]), fmaxf(D[r * 2 + 4], D[r * 2 + 5]));
    __syncthreads();
    float sc[2];
#pragma unroll
    for (int r = 0; r < 2; r++) {
      const float4 x = *(const float4 *)&P.m[q0 + r * 2][0], y = *(const float4 *)&P.m[q0 + r * 2][4];
      const float mn = fmaxf(m[r], fmaxf(fmaxf(fmaxf(x.x, x.y), fmaxf(x.z, x.w)), fmaxf(fmaxf(y.x, y.y), fmaxf(y.z, y.w)))), lo = fmaxf(mn, -1e30f);
      sc[r] = m[r] == mn ? 1.f : __expf(m[r] - mn); m[r] = mn; float sum = 0;
#pragma unroll
      for (int k = 0; k < 8; k += 4) { float p0 = __expf(D[r * 2 + k] - lo), p1 = __expf(D[r * 2 + k + 1] - lo); sum += p0 + p1;
        *(half2 *)&P.p[q0 + r * 2][w * 8 + (l & 2) + k] = __floats2half2_rn(p0, p1); }
      tot[r] = tot[r] * sc[r] + sum;
    }
    if (__any_sync(0xffffffffu, sc[0] != 1.f || sc[1] != 1.f)) {
#pragma unroll
      for (int i = 0; i < 32; i++) O[i >> 3][i & 7] *= sc[i >> 1 & 1];
    }
    __syncthreads();
#pragma unroll
    for (int kb = 0; kb < CK / 8; kb++) {
      uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&P.p[qi][kb * 8]));
      uint32_t p0, p1, p2, p3; int is_zero;
      asm volatile(
        "{\n\t"
        "  .reg .pred zp; .reg .u32 zo;\n\t"
        "  ld.shared.v4.u32 {%0,%1,%2,%3}, [%5];\n\t"
        "  or.b32 zo, %0, %1; or.b32 zo, zo, %2; or.b32 zo, zo, %3;\n\t"
        "  setp.eq.u32 zp, zo, 0;\n\t"
        "  selp.s32 %4, 1, 0, zp;\n\t"
        "}"
        : "=r"(p0), "=r"(p1), "=r"(p2), "=r"(p3), "=r"(is_zero) : "r"(addr));
      if (!__all_sync(0xffffffffu, is_zero)) {
#pragma unroll
        for (int n = 0; n < 4; n++) { uint4 v = *(const uint4 *)&V[f][kb][w * 32 + n * 8 + col][0]; MUSE_MMA(O[n], p0, p1, v.x, v.y); MUSE_MMA(O[n], p2, p3, v.z, v.w); }
      }
    }
    __syncthreads();
  }
  P.m[q0][part] = tot[0]; P.m[q0 + 2][part] = tot[1]; __syncthreads();
  const size_t pt = s.p0 + (size_t)seg * s.rows * H;
  if (w == 0 && live) { a.pm[pt + q] = m[l >> 1 & 1]; const float *t = P.m[qi]; a.pl[pt + q] = ((t[0] + t[1]) + (t[2] + t[3])) + ((t[4] + t[5]) + (t[6] + t[7])); }
  __syncthreads(); auto &X = P.x[threadIdx.x >> 5];
#pragma unroll
  for (int n = 0; n < 4; n++) {
#pragma unroll
    for (int j = 0; j < 8; j++) X[(l & ~2) + (j & 2)][(l & 2) + (j & 5)] = O[n][j];
    __syncwarp();
#pragma unroll
    for (int i = l; i < 64; i += 32) { const int t = qg * 32 * G + g * 32 + (i >> 1); if (t < s.rows * H) *(float4 *)&a.po[(pt + t) * HD + w * 32 + n * 8 + (i & 1) * 4] = *(const float4 *)&X[i >> 1][(i & 1) * 4]; }
    __syncwarp();
  }
}

// Chained v11 Deferred-V Zero-Skip Global Attention:
// Double-buffers ONLY K; uses hardware BAR.SYNC.OR (__syncthreads_or) on live-query FP16 softmax weights
// to skip BOTH the HBM2 load of V AND V HMMA math whenever a 32-key chunk rounds to exact 0.0! 100% bit-exact!
template <int G, int H = NH, bool ALL = false> __global__ __launch_bounds__(128 * G, 4 / G) void k_attn_deferv_chain(Attn a) {
  int si = 0; while (si + 1 < a.ns && (int)blockIdx.x >= a.s[si + 1].b0) si++;
  const Sess s = a.s[si]; const int b = blockIdx.x - s.b0, seg = b / s.ng, qg = b % s.ng;
  const int l = threadIdx.x & 31, w = (threadIdx.x >> 5) & 3, g = threadIdx.x >> 7, col = (l >> 4) * 4 + (l & 3), qi = g * 32 + l, q = qg * 32 * G + qi;
  const int row = q / H, last = s.pos0 + s.rows - 1; const bool live = row < s.rows;
  __shared__ __align__(16) half K[2][CK][136]; __shared__ __align__(16) half V[CK / 8][HD][8];
  extern __shared__ __align__(16) char dyn[]; Score<G> &P = *(Score<G> *)dyn;
  uint4 Q[16]; float O[4][8], m[2] = {-INFINITY, -INFINITY}, tot[2] = {0, 0}; const int q0 = g * 32 + (l & ~2), part = w * 2 + (l >> 1 & 1);
#pragma unroll
  for (int d = 0; d < 16; d++) Q[d] = live ? __ldg((const uint4 *)a.q + ((size_t)(s.row0 + row) * H + q % H) * 16 + d) : make_uint4(0, 0, 0, 0);
#pragma unroll
  for (int i = 0; i < 32; i++) O[i >> 3][i & 7] = 0;
  const int slots = s.cap ? s.cap : last + 1, from = seg * s.seg, nc = (min(slots, from + s.seg) - from + CK - 1) / CK;
  auto load_k = [&](int f, int c) {
#pragma unroll
    for (int i = 0; i < 4 / G; i++) { int e = threadIdx.x + i * 128 * G; size_t at = from + c * CK;
      uint4 k = __ldg((const uint4 *)(s.K + at * HD) + e);
      *(uint4 *)&K[f][e >> 4][(e & 15) * 8] = k; }
  };
  auto load_v = [&](int c) {
#pragma unroll
    for (int i = 0; i < 4 / G; i++) { int e = threadIdx.x + i * 128 * G; size_t at = from + c * CK;
      uint4 v = __ldg((const uint4 *)(s.V + at * HD) + e);
      *(uint4 *)&V[e >> 7][e & 127][0] = v; }
  };
  load_k(0, 0); __syncthreads();
  const int lap = s.cap ? last / s.cap * s.cap : 0, span = s.cap ? WINDOW : 1 << 30;
  for (int c = 0; c < nc; c++) {
    const int f = c & 1; if (c + 1 < nc) load_k(f ^ 1, c + 1);
    const int first = from + c * CK + lap;
    const bool open = first + CK - 1 <= (ALL ? last : s.pos0) && first > last - span;
    float D[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int d = 0; d < 16; d++) { uint4 k = *(const uint4 *)&K[f][w * 8 + col][d * 8]; MUSE_MMA(D, Q[d].x, Q[d].y, k.x, k.y); MUSE_MMA(D, Q[d].z, Q[d].w, k.z, k.w); }
#pragma unroll
    for (int j = 0; j < 8; j++) D[j] *= 0.08838834764831845f;
    if (!open) {
#pragma unroll
      for (int j = 0; j < 8; j++) { int slot = first + w * 8 + (l & 2) + (j & 5), pos = slot > last && s.cap ? slot - s.cap : slot, qr = (qg * 32 * G + q0 + (j & 2)) / H, qp = s.pos0 + qr; bool hid = !ALL && pos > qp;
        if (!ALL && a.tree) { const int r = s.row0 + min(qr, s.rows - 1); qp = s.pos0 + a.dep[r]; hid = pos > last || (pos >= s.pos0 && !(a.see[r] >> (pos - s.pos0) & 1)); }
        if (pos < 0 || hid || pos <= qp - span) D[j] = -INFINITY; }
    }
#pragma unroll
    for (int r = 0; r < 2; r++) P.m[q0 + r * 2][part] = fmaxf(fmaxf(D[r * 2], D[r * 2 + 1]), fmaxf(D[r * 2 + 4], D[r * 2 + 5]));
    __syncthreads();
    float sc[2];
    uint32_t nz_bits = 0;
#pragma unroll
    for (int r = 0; r < 2; r++) {
      const bool rlive = (qg * 32 * G + q0 + r * 2) < s.rows * H;
      const float4 x = *(const float4 *)&P.m[q0 + r * 2][0], y = *(const float4 *)&P.m[q0 + r * 2][4];
      const float mn = fmaxf(m[r], fmaxf(fmaxf(fmaxf(x.x, x.y), fmaxf(x.z, x.w)), fmaxf(fmaxf(y.x, y.y), fmaxf(y.z, y.w)))), lo = fmaxf(mn, -1e30f);
      sc[r] = m[r] == mn ? 1.f : __expf(m[r] - mn); m[r] = mn; float sum = 0;
#pragma unroll
      for (int k = 0; k < 8; k += 4) { float p0 = __expf(D[r * 2 + k] - lo), p1 = __expf(D[r * 2 + k + 1] - lo); sum += p0 + p1;
        half2 hp = __floats2half2_rn(p0, p1);
        if (rlive) nz_bits |= u(hp);
        *(half2 *)&P.p[q0 + r * 2][w * 8 + (l & 2) + k] = hp; }
      tot[r] = tot[r] * sc[r] + sum;
    }
    if (__any_sync(0xffffffffu, sc[0] != 1.f || sc[1] != 1.f)) {
#pragma unroll
      for (int i = 0; i < 32; i++) O[i >> 3][i & 7] *= sc[i >> 1 & 1];
    }
    if (__syncthreads_or(nz_bits != 0u)) {
      load_v(c);
      __syncthreads();
#pragma unroll
      for (int kb = 0; kb < CK / 8; kb++) {
        uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&P.p[qi][kb * 8]));
        uint32_t p0, p1, p2, p3; int is_zero;
        asm volatile(
          "{\n\t"
          "  .reg .pred zp; .reg .u32 zo;\n\t"
          "  ld.shared.v4.u32 {%0,%1,%2,%3}, [%5];\n\t"
          "  or.b32 zo, %0, %1; or.b32 zo, zo, %2; or.b32 zo, zo, %3;\n\t"
        "  setp.eq.u32 zp, zo, 0;\n\t"
          "  selp.s32 %4, 1, 0, zp;\n\t"
          "}"
          : "=r"(p0), "=r"(p1), "=r"(p2), "=r"(p3), "=r"(is_zero) : "r"(addr));
        if (!__all_sync(0xffffffffu, is_zero)) {
#pragma unroll
          for (int n = 0; n < 4; n++) { uint4 v = *(const uint4 *)&V[kb][w * 32 + n * 8 + col][0]; MUSE_MMA(O[n], p0, p1, v.x, v.y); MUSE_MMA(O[n], p2, p3, v.z, v.w); }
        }
      }
    }
    __syncthreads();
  }
  P.m[q0][part] = tot[0]; P.m[q0 + 2][part] = tot[1]; __syncthreads();
  const size_t pt = s.p0 + (size_t)seg * s.rows * H;
  if (w == 0 && live) { a.pm[pt + q] = m[l >> 1 & 1]; const float *t = P.m[qi]; a.pl[pt + q] = ((t[0] + t[1]) + (t[2] + t[3])) + ((t[4] + t[5]) + (t[6] + t[7])); }
  __syncthreads(); auto &X = P.x[threadIdx.x >> 5];
#pragma unroll
  for (int n = 0; n < 4; n++) {
#pragma unroll
    for (int j = 0; j < 8; j++) X[(l & ~2) + (j & 2)][(l & 2) + (j & 5)] = O[n][j];
    __syncwarp();
#pragma unroll
    for (int i = l; i < 64; i += 32) { const int t = qg * 32 * G + g * 32 + (i >> 1); if (t < s.rows * H) *(float4 *)&a.po[(pt + t) * HD + w * 32 + n * 8 + (i & 1) * 4] = *(const float4 *)&X[i >> 1][(i & 1) * 4]; }
    __syncwarp();
  }
}

// the rows that came true move next to each other: from[i] >= to[i], both rising, so nothing is overwritten before it is read
struct Moves { int n; short from[32], to[32]; };
struct Rings { half *K[52], *V[52]; int pos0, cap; };                            // every fourth layer keeps all positions, the others a ring
__global__ void k_move(Rings r, Moves m) {                                       // blocks: 52 layers
  const int l = blockIdx.x, d = threadIdx.x, cap = l % 4 == 3 ? 1 << 30 : r.cap; half *K = r.K[l], *V = r.V[l];
  for (int i = 0; i < m.n; i++) { const int a = (r.pos0 + m.from[i]) % cap, b = (r.pos0 + m.to[i]) % cap; K[(size_t)b * HD + d] = K[(size_t)a * HD + d]; V[((size_t)(b >> 3) * HD + d) * 8 + (b & 7)] = V[((size_t)(a >> 3) * HD + d) * 8 + (a & 7)]; }
}
__global__ void k_gather(half *x, int width, Moves m) { for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < width; j += gridDim.x * blockDim.x) for (int i = 0; i < m.n; i++) x[(size_t)m.to[i] * width + j] = x[(size_t)m.from[i] * width + j]; }
__global__ void k_gather_chain(half *x, int width, Moves m) {
  const int w8 = width >> 3;
  uint4 *x4 = reinterpret_cast<uint4 *>(x);
  for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < w8; j += gridDim.x * blockDim.x)
    for (int i = 0; i < m.n; i++) x4[(size_t)m.to[i] * w8 + j] = x4[(size_t)m.from[i] * w8 + j];
}

template <bool COUNT = false> __global__ __launch_bounds__(128) void k_out(Attn a) { core_mark<COUNT>();                           // blocks: N x 16 heads
  const int row = blockIdx.x / NH, h = blockIdx.x % NH, d = threadIdx.x; const Sess &s = a.s[sess_of_row(a, row)]; const int q = (row - s.row0) * NH + h;
  float m = -INFINITY, t = 0, o = 0, gt = 0;
#pragma unroll 8
  for (int i = 0; i < s.nseg; i++) m = fmaxf(m, a.pm[s.p0 + (size_t)i * s.rows * NH + q]);
  for (int i = 0; i < s.nseg; i += 8) { float e[8], u[8], v[8];                   // eight strips are fetched together, then added in order
#pragma unroll
    for (int k = 0; k < 8; k++) { const bool in = i + k < s.nseg; const size_t p = s.p0 + (size_t)(in ? i + k : i) * s.rows * NH + q; e[k] = in ? a.pm[p] : -INFINITY; u[k] = a.pl[p]; v[k] = a.po[p * HD + d]; }
#pragma unroll
    for (int k = 0; k < 8; k++) { const float f = expf(e[k] - m); t += f * u[k]; o += f * v[k]; } }
  for (int p = 0; p < a.splits; p++) gt += a.y[((size_t)p * a.N + row) * QOUT + 2304 + h * HD + d];
  a.xo[((size_t)row * NH + h) * HD + d] = __float2half_rn(o / t / (1.f + expf(-gt)));
}

// Chained v3 k_out: identical FP32 math, dedicated symbol so ELF patcher applies .EF to streaming a.po loads!
__global__ __launch_bounds__(128) void k_out_chain(Attn a) {
  const int row = blockIdx.x / NH, h = blockIdx.x % NH, d = threadIdx.x; const Sess &s = a.s[sess_of_row(a, row)]; const int q = (row - s.row0) * NH + h;
  float m = -INFINITY, t = 0, o = 0, gt = 0;
#pragma unroll 8
  for (int i = 0; i < s.nseg; i++) m = fmaxf(m, a.pm[s.p0 + (size_t)i * s.rows * NH + q]);
  for (int i = 0; i < s.nseg; i += 8) { float e[8], u[8], v[8];
#pragma unroll
    for (int k = 0; k < 8; k++) { const bool in = i + k < s.nseg; const size_t p = s.p0 + (size_t)(in ? i + k : i) * s.rows * NH + q; e[k] = in ? a.pm[p] : -INFINITY; u[k] = a.pl[p]; v[k] = __ldg(&a.po[p * HD + d]); }
#pragma unroll
    for (int k = 0; k < 8; k++) { const float f = expf(e[k] - m); t += f * u[k]; o += f * v[k]; } }
  for (int p = 0; p < a.splits; p++) gt += a.y[((size_t)p * a.N + row) * QOUT + 2304 + h * HD + d];
  a.xo[((size_t)row * NH + h) * HD + d] = __float2half_rn(o / t / (1.f + expf(-gt)));
}

// Chained v8 CUDA-Graph attention kernels: load per-layer Attn struct from device memory da[il]
// so the entire 52-layer decode pass replays from a single per-card cudaGraphExec_t!
__global__ __launch_bounds__(128) void k_prep_chain_g(const Attn * __restrict__ da, int il) {
  const Attn &a = da[il];
  const int row = blockIdx.x / 18, h = blockIdx.x % 18, d = threadIdx.x; __shared__ float t[HD], n[HD];
  float v = 0; for (int p = 0; p < a.splits; p++) v += a.y[((size_t)p * a.N + row) * QOUT + h * HD + d];
  const Sess &s = a.s[sess_of_row(a, row)]; int pos = s.pos0 + row - s.row0, slot = s.cap ? pos % s.cap : pos;
  if (h == 17) { s.V[((size_t)(slot >> 3) * HD + d) * 8 + (slot & 7)] = __float2half_rn(v); return; }
  if (a.tree) pos = s.pos0 + a.dep[row];
  t[d] = v; n[d] = v * v;
  __syncthreads();
  if (d < 64) n[d] += n[d + 64];
  __syncthreads();
  if (d < 32) {
    float sum = n[d] + n[d + 32];
#pragma unroll
    for (int k = 16; k; k >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, k);
    if (d == 0) n[0] = sum;
  }
  __syncthreads();
  float c = (h < 16 ? QW : 1.f) / sqrtf(n[0] / HD + 1e-5f); double ang = fmod(pos * a.freq[d >> 1], 6.283185307179586); float sn, cs; sincosf((float)ang, &sn, &cs);
  float o = d & 1 ? t[d - 1] * sn + t[d] * cs : t[d] * cs - t[d + 1] * sn; half r = __float2half_rn(o * c);
  if (h < 16) a.q[((size_t)row * NH + h) * HD + d] = r; else s.K[(size_t)slot * HD + d] = r;
}

struct AttnGSh {
  half *K, *V;
  float *pm, *pl, *po;
  int row0, rows, pos0, cap, seg, p0, b, ng;
  bool tree;
  unsigned see[32];
  short dep[32];
};

template <int G, int H = NH, bool ALL = false> __global__ __launch_bounds__(128 * G, 4 / G) void k_attn_chain_g(const Attn * __restrict__ da, int il) {
  __shared__ __align__(16) AttnGSh sh;
  __shared__ __align__(16) half K[2][CK][136]; __shared__ __align__(16) half V[2][CK / 8][HD][8];
  extern __shared__ __align__(16) char dyn[]; Score<G> &P = *(Score<G> *)dyn;
  if (threadIdx.x == 0) {
    const Attn &a = da[il];
    int si = 0; while (si + 1 < a.ns && (int)blockIdx.x >= a.s[si + 1].b0) si++;
    const Sess &s = a.s[si];
    sh.K = s.K; sh.V = s.V; sh.pm = a.pm; sh.pl = a.pl; sh.po = a.po;
    sh.row0 = s.row0; sh.rows = s.rows; sh.pos0 = s.pos0; sh.cap = s.cap;
    sh.seg = s.seg; sh.p0 = s.p0; sh.b = (int)blockIdx.x - s.b0; sh.ng = s.ng;
    sh.tree = a.tree;
  }
  if (threadIdx.x < 32) {
    const Attn &a = da[il];
    sh.see[threadIdx.x] = a.see[threadIdx.x];
    sh.dep[threadIdx.x] = a.dep[threadIdx.x];
  }
  __syncthreads();
  const int seg = sh.b / sh.ng, qg = sh.b % sh.ng;
  const int l = threadIdx.x & 31, w = (threadIdx.x >> 5) & 3, g = threadIdx.x >> 7, col = (l >> 4) * 4 + (l & 3), qi = g * 32 + l, q = qg * 32 * G + qi;
  const int row = q / H, last = sh.pos0 + sh.rows - 1; const bool live = row < sh.rows;
  uint4 Q[16]; float O[4][8], m[2] = {-INFINITY, -INFINITY}, tot[2] = {0, 0}; const int q0 = g * 32 + (l & ~2), part = w * 2 + (l >> 1 & 1);
  const half * __restrict__ aq = da[il].q;
#pragma unroll
  for (int d = 0; d < 16; d++) Q[d] = live ? __ldg((const uint4 *)aq + ((size_t)(sh.row0 + row) * H + q % H) * 16 + d) : make_uint4(0, 0, 0, 0);
#pragma unroll
  for (int i = 0; i < 32; i++) O[i >> 3][i & 7] = 0;
  const int slots = sh.cap ? sh.cap : last + 1, from = seg * sh.seg, nc = (min(slots, from + sh.seg) - from + CK - 1) / CK;
  auto load = [&](int f, int c) {
#pragma unroll
    for (int i = 0; i < 4 / G; i++) { int e = threadIdx.x + i * 128 * G; size_t at = from + c * CK;
      uint4 k = __ldg((const uint4 *)(sh.K + at * HD) + e), v = __ldg((const uint4 *)(sh.V + at * HD) + e);
      *(uint4 *)&K[f][e >> 4][(e & 15) * 8] = k; *(uint4 *)&V[f][e >> 7][e & 127][0] = v; }
  };
  load(0, 0); __syncthreads();
  const int lap = sh.cap ? last / sh.cap * sh.cap : 0, span = sh.cap ? WINDOW : 1 << 30;
  for (int c = 0; c < nc; c++) {
    const int f = c & 1; if (c + 1 < nc) load(f ^ 1, c + 1);
    const int first = from + c * CK + lap;
    const bool open = first + CK - 1 <= (ALL ? last : sh.pos0) && first > last - span;
    float D[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int d = 0; d < 16; d++) { uint4 k = *(const uint4 *)&K[f][w * 8 + col][d * 8]; MUSE_MMA(D, Q[d].x, Q[d].y, k.x, k.y); MUSE_MMA(D, Q[d].z, Q[d].w, k.z, k.w); }
#pragma unroll
    for (int j = 0; j < 8; j++) D[j] *= 0.08838834764831845f;
    if (!open) {
#pragma unroll
      for (int j = 0; j < 8; j++) { int slot = first + w * 8 + (l & 2) + (j & 5), pos = slot > last && sh.cap ? slot - sh.cap : slot, qr = (qg * 32 * G + q0 + (j & 2)) / H, qp = sh.pos0 + qr; bool hid = !ALL && pos > qp;
        if (!ALL && sh.tree) { const int r = sh.row0 + min(qr, sh.rows - 1); qp = sh.pos0 + sh.dep[r]; hid = pos > last || (pos >= sh.pos0 && !(sh.see[r] >> (pos - sh.pos0) & 1)); }
        if (pos < 0 || hid || pos <= qp - span) D[j] = -INFINITY; }
    }
#pragma unroll
    for (int r = 0; r < 2; r++) P.m[q0 + r * 2][part] = fmaxf(fmaxf(D[r * 2], D[r * 2 + 1]), fmaxf(D[r * 2 + 4], D[r * 2 + 5]));
    __syncthreads();
    float sc[2];
#pragma unroll
    for (int r = 0; r < 2; r++) {
      const float4 x = *(const float4 *)&P.m[q0 + r * 2][0], y = *(const float4 *)&P.m[q0 + r * 2][4];
      const float mn = fmaxf(m[r], fmaxf(fmaxf(fmaxf(x.x, x.y), fmaxf(x.z, x.w)), fmaxf(fmaxf(y.x, y.y), fmaxf(y.z, y.w)))), lo = fmaxf(mn, -1e30f);
      sc[r] = m[r] == mn ? 1.f : __expf(m[r] - mn); m[r] = mn; float sum = 0;
#pragma unroll
      for (int k = 0; k < 8; k += 4) { float p0 = __expf(D[r * 2 + k] - lo), p1 = __expf(D[r * 2 + k + 1] - lo); sum += p0 + p1;
        *(half2 *)&P.p[q0 + r * 2][w * 8 + (l & 2) + k] = __floats2half2_rn(p0, p1); }
      tot[r] = tot[r] * sc[r] + sum;
    }
    if (__any_sync(0xffffffffu, sc[0] != 1.f || sc[1] != 1.f)) {
#pragma unroll
      for (int i = 0; i < 32; i++) O[i >> 3][i & 7] *= sc[i >> 1 & 1];
    }
    __syncthreads();
#pragma unroll
    for (int kb = 0; kb < CK / 8; kb++) {
      uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&P.p[qi][kb * 8]));
      uint32_t p0, p1, p2, p3; int is_zero;
      asm volatile(
        "{\n\t"
        "  .reg .pred zp; .reg .u32 zo;\n\t"
        "  ld.shared.v4.u32 {%0,%1,%2,%3}, [%5];\n\t"
        "  or.b32 zo, %0, %1; or.b32 zo, zo, %2; or.b32 zo, zo, %3;\n\t"
        "  setp.eq.u32 zp, zo, 0;\n\t"
        "  selp.s32 %4, 1, 0, zp;\n\t"
        "}"
        : "=r"(p0), "=r"(p1), "=r"(p2), "=r"(p3), "=r"(is_zero) : "r"(addr));
      if (!__all_sync(0xffffffffu, is_zero)) {
#pragma unroll
        for (int n = 0; n < 4; n++) { uint4 v = *(const uint4 *)&V[f][kb][w * 32 + n * 8 + col][0]; MUSE_MMA(O[n], p0, p1, v.x, v.y); MUSE_MMA(O[n], p2, p3, v.z, v.w); }
      }
    }
    __syncthreads();
  }
  P.m[q0][part] = tot[0]; P.m[q0 + 2][part] = tot[1]; __syncthreads();
  const size_t pt = sh.p0 + (size_t)seg * sh.rows * H;
  if (w == 0 && live) { sh.pm[pt + q] = m[l >> 1 & 1]; const float *t = P.m[qi]; sh.pl[pt + q] = ((t[0] + t[1]) + (t[2] + t[3])) + ((t[4] + t[5]) + (t[6] + t[7])); }
  __syncthreads(); auto &X = P.x[threadIdx.x >> 5];
#pragma unroll
  for (int n = 0; n < 4; n++) {
#pragma unroll
    for (int j = 0; j < 8; j++) X[(l & ~2) + (j & 2)][(l & 2) + (j & 5)] = O[n][j];
    __syncwarp();
#pragma unroll
    for (int i = l; i < 64; i += 32) { const int t = qg * 32 * G + g * 32 + (i >> 1); if (t < sh.rows * H) *(float4 *)&sh.po[(pt + t) * HD + w * 32 + n * 8 + (i & 1) * 4] = *(const float4 *)&X[i >> 1][(i & 1) * 4]; }
    __syncwarp();
  }
}

__global__ __launch_bounds__(128) void k_out_g(const Attn * __restrict__ da, int il) {
  const Attn &a = da[il];
  const int row = blockIdx.x / NH, h = blockIdx.x % NH, d = threadIdx.x; const Sess &s = a.s[sess_of_row(a, row)]; const int q = (row - s.row0) * NH + h;
  float m = -INFINITY, t = 0, o = 0, gt = 0;
#pragma unroll 8
  for (int i = 0; i < s.nseg; i++) m = fmaxf(m, a.pm[s.p0 + (size_t)i * s.rows * NH + q]);
  for (int i = 0; i < s.nseg; i += 8) { float e[8], u[8], v[8];
#pragma unroll
    for (int k = 0; k < 8; k++) { const bool in = i + k < s.nseg; const size_t p = s.p0 + (size_t)(in ? i + k : i) * s.rows * NH + q; e[k] = in ? a.pm[p] : -INFINITY; u[k] = a.pl[p]; v[k] = a.po[p * HD + d]; }
#pragma unroll
    for (int k = 0; k < 8; k++) { const float f = expf(e[k] - m); t += f * u[k]; o += f * v[k]; } }
  for (int p = 0; p < a.splits; p++) gt += a.y[((size_t)p * a.N + row) * QOUT + 2304 + h * HD + d];
  a.xo[((size_t)row * NH + h) * HD + d] = __float2half_rn(o / t / (1.f + expf(-gt)));
}
}
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
