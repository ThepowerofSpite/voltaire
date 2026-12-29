// The products for READING a prompt: many rows at once. A block unpacks a square of weights into shared memory once and uses it for all its rows.
// Warp = NA weight tiles (32 outputs each) x NT groups of 8 rows; block = WA x WN such warps, 32 inputs at a time.
#pragma once
#include "attn.cuh"
namespace muse {
template <int TA, int R8> struct RBuf { uint4 a[TA][4][32]; uint4 x[4][R8 * 8]; };      // both in the order the tensor core wants them
struct ReadJob { Table t[4]; int nt; const half *x; int xs, kt, N; void *y; int ys; float scale; };   // PAIR: t[0] up, t[1] gate; else tables side by side
struct Raw { uint4 q[4]; uint32_t dm, sc, h; };            // a lane's part of 32 inputs x 32 outputs, as it comes from memory
template <int F> __device__ __forceinline__ void r_fetch(const Table &T, size_t ti, int c, int l, Raw &r) {   // c = which 32 of the 256 inputs
  const int w = c >> 1;
  if (F == RAW16) {
#pragma unroll
    for (int st = 0; st < 4; st++) r.q[st] = __ldg((const uint4 *)T.t + ti * 1024 + (c * 4 + st) * 32 + l);
    return; }
  const uint32_t *t = T.t + ti * T.stride_w; r.dm = __ldg(t + l); r.sc = __ldg(t + 32 + w * 32 + l); r.q[0] = __ldg((const uint4 *)(t + 160) + c * 32 + l);
  if (F == AFF5) { uint2 v = __ldg(T.h + ti * 128 + w * 32 + l); r.h = c & 1 ? v.y : v.x; }
}
template <int F> __device__ __forceinline__ void r_file(const Raw &r, int sym, int c, int l, uint4 (*to)[32]) {
  half2 s, m; if (F != RAW16) scales(r.dm, r.sc, sym, c & 1, s, m); const uint4 q = r.q[0];
#pragma unroll
  for (int st = 0; st < 4; st++) { if (F == RAW16) { to[st][l] = r.q[st]; continue; }
    uint32_t A[4]; unpack(st == 0 ? q.x : st == 1 ? q.y : st == 2 ? q.z : q.w, F == AFF5 ? (r.h >> (8 * st)) & 255 : 0, s, m, A); to[st][l] = make_uint4(A[0], A[1], A[2], A[3]); }
}
#ifndef LATE
#define LATE 1      // 1: ask memory for the next 32 inputs, multiply, and only then file them, so the wait is hidden
#endif
#ifndef APART
#define APART 1     // 1: two multiplies into the same totals never follow each other directly
#endif
// grid = (output tiles / tiles a block (tiles count up and gate), ceil(N / rows a block), input splits: y[split][row][output])
// F: the format of every table, or MIXED
constexpr int MIXED = -1;
template <int NA, int NT, int WA, int WN, bool PAIR, int F, class Y, bool COUNT = false> __global__ __launch_bounds__(32 * WA * WN) void k_read(ReadJob j) { core_mark<COUNT>();
  constexpr int TA = NA * WA, R8 = NT * WN, TH = 32 * WA * WN, OUT = PAIR ? TA / 2 : TA; extern __shared__ __align__(16) char mem[]; RBuf<TA, R8> *sh = (RBuf<TA, R8> *)mem;
  const int tid = threadIdx.x, l = tid & 31, wp = tid >> 5, wa = wp % WA, wn = wp / WA, col = (l >> 4) * 4 + (l & 3), m0 = blockIdx.x * OUT, n0 = blockIdx.y * R8 * 8, kb = j.kt * blockIdx.z / gridDim.z * 8, ke = j.kt * (blockIdx.z + 1) / gridDim.z * 8, K = ke - kb;
  float D[NA][NT][8];
#pragma unroll
  for (int i = 0; i < NA * NT * 8; i++) D[i / (NT * 8)][i / 8 % NT][i % 8] = 0.f;
  constexpr int AT = (TA + WA * WN - 1) / (WA * WN), XT = (R8 * 32 + TH - 1) / TH; Raw ra[AT]; uint4 rx[XT];
  auto table = [&](int t, int &mi) -> const Table & { if (PAIR) { mi = m0 + (t >> 1); return j.t[t & 1]; } mi = m0 + t; int i = 0; while (i + 1 < j.nt && mi >= j.t[i].mt) mi -= j.t[i++].mt; return j.t[i]; };
  auto fetch = [&](int k) {
#pragma unroll
    for (int i = 0; i < AT; i++) { int t = wp + i * WA * WN; if (t < TA) { int mi; const Table &T = table(t, mi); const size_t ti = (size_t)mi * j.kt + (k >> 3); const int f = F == MIXED ? T.fmt : F; if (f == AFF4) r_fetch<AFF4>(T, ti, k & 7, l, ra[i]); else if (f == AFF5) r_fetch<AFF5>(T, ti, k & 7, l, ra[i]); else r_fetch<RAW16>(T, ti, k & 7, l, ra[i]); } }
#pragma unroll
    for (int i = 0; i < XT; i++) { int id = tid + i * TH, r = id >> 2; rx[i] = id < R8 * 32 && n0 + r < j.N ? __ldg((const uint4 *)(j.x + (size_t)(n0 + r) * j.xs + k * 32) + (id & 3)) : make_uint4(0, 0, 0, 0); }
  };
  auto file = [&](RBuf<TA, R8> &s, int k) {
#pragma unroll
    for (int i = 0; i < AT; i++) { int t = wp + i * WA * WN; if (t < TA) { int mi; const Table &T = table(t, mi); const int f = F == MIXED ? T.fmt : F; if (f == AFF4) r_file<AFF4>(ra[i], T.sym, k & 7, l, s.a[t]); else if (f == AFF5) r_file<AFF5>(ra[i], T.sym, k & 7, l, s.a[t]); else r_file<RAW16>(ra[i], T.sym, k & 7, l, s.a[t]); } }
#pragma unroll
    for (int i = 0; i < XT; i++) { int id = tid + i * TH; if (id < R8 * 32) s.x[id & 3][id >> 2] = rx[i]; }
  };
  int k = kb + first(m0, K / 8) * 8; fetch(k); file(sh[0], k); __syncthreads();
  for (int i = 0; i < K; i++) {
    const RBuf<TA, R8> &s = sh[i & 1]; int up = k + 1 < ke ? k + 1 : kb; const bool more = i + 1 < K; if (more) { fetch(up); if (!LATE) file(sh[~i & 1], up); }
#pragma unroll
    for (int st = 0; st < 4; st++) { uint4 A[NA];
#pragma unroll
      for (int a = 0; a < NA; a++) A[a] = s.a[wa * NA + a][st][l];
      constexpr int NB = APART && NA * NT > 1 ? (NA > 2 ? 1 : 2) : 1;                    // rows taken at a time
#pragma unroll
      for (int n = 0; n < NT; n += NB) { uint4 b[NB];
#pragma unroll
        for (int e = 0; e < NB; e++) b[e] = s.x[st][(wn * NT + n + e) * 8 + col];
        if (APART) {
#pragma unroll
          for (int e = 0; e < NB; e++)
#pragma unroll
            for (int a = 0; a < NA; a++) MUSE_MMA(D[a][n + e], A[a].x, A[a].y, b[e].x, b[e].y);
#pragma unroll
          for (int e = 0; e < NB; e++)
#pragma unroll
            for (int a = 0; a < NA; a++) MUSE_MMA(D[a][n + e], A[a].z, A[a].w, b[e].z, b[e].w);
        } else {
#pragma unroll
          for (int a = 0; a < NA; a++) { MUSE_MMA(D[a][n], A[a].x, A[a].y, b[0].x, b[0].y); MUSE_MMA(D[a][n], A[a].z, A[a].w, b[0].z, b[0].w); } } } }
    if (LATE && more) file(sh[~i & 1], up);
    __syncthreads(); k = up;
  }
#pragma unroll
  for (int n = 0; n < NT; n++)
#pragma unroll
    for (int e = 0; e < 8; e++) { int row = n0 + (wn * NT + n) * 8 + (l & 2) + (e & 5), o = (l & ~2) + (e & 2); if (row >= j.N) continue; Y *y = (Y *)j.y + ((size_t)blockIdx.z * j.N + row) * j.ys;
#pragma unroll
      for (int a = 0; a < NA; a += PAIR ? 2 : 1) { float v = D[a][n][e]; if (PAIR) { float g = D[a + PAIR][n][e]; v *= j.scale * (g / (1.f + expf(-g))); } int mi; const Table &T = table(wa * NA + a, mi); y[(PAIR ? 0 : T.out) + mi * 32 + o] = (Y)v; } }
}
// Chained v3 k_read: exact prefill GEMM, dedicated symbol so ELF patcher applies .EF to weight r_fetch & .EL to activation rx!
template <int NA, int NT, int WA, int WN, bool PAIR, int F, class Y> __global__ __launch_bounds__(32 * WA * WN) void k_read_chain(ReadJob j) {
  constexpr int TA = NA * WA, R8 = NT * WN, TH = 32 * WA * WN, OUT = PAIR ? TA / 2 : TA; extern __shared__ __align__(16) char mem[]; RBuf<TA, R8> *sh = (RBuf<TA, R8> *)mem;
  const int tid = threadIdx.x, l = tid & 31, wp = tid >> 5, wa = wp % WA, wn = wp / WA, col = (l >> 4) * 4 + (l & 3), m0 = blockIdx.x * OUT, n0 = blockIdx.y * R8 * 8, kb = j.kt * blockIdx.z / gridDim.z * 8, ke = j.kt * (blockIdx.z + 1) / gridDim.z * 8, K = ke - kb;
  float D[NA][NT][8];
#pragma unroll
  for (int i = 0; i < NA * NT * 8; i++) D[i / (NT * 8)][i / 8 % NT][i % 8] = 0.f;
  constexpr int AT = (TA + WA * WN - 1) / (WA * WN), XT = (R8 * 32 + TH - 1) / TH; Raw ra[AT]; uint4 rx[XT];
  auto table = [&](int t, int &mi) -> const Table & { if (PAIR) { mi = m0 + (t >> 1); return j.t[t & 1]; } mi = m0 + t; int i = 0; while (i + 1 < j.nt && mi >= j.t[i].mt) mi -= j.t[i++].mt; return j.t[i]; };
  auto fetch = [&](int k) {
#pragma unroll
    for (int i = 0; i < AT; i++) { int t = wp + i * WA * WN; if (t < TA) { int mi; const Table &T = table(t, mi); const size_t ti = (size_t)mi * j.kt + (k >> 3); const int f = F == MIXED ? T.fmt : F; if (f == AFF4) r_fetch<AFF4>(T, ti, k & 7, l, ra[i]); else if (f == AFF5) r_fetch<AFF5>(T, ti, k & 7, l, ra[i]); else r_fetch<RAW16>(T, ti, k & 7, l, ra[i]); } }
#pragma unroll
    for (int i = 0; i < XT; i++) { int id = tid + i * TH, r = id >> 2; rx[i] = id < R8 * 32 && n0 + r < j.N ? __ldg((const uint4 *)(j.x + (size_t)(n0 + r) * j.xs + k * 32) + (id & 3)) : make_uint4(0, 0, 0, 0); }
  };
  auto file = [&](RBuf<TA, R8> &s, int k) {
#pragma unroll
    for (int i = 0; i < AT; i++) { int t = wp + i * WA * WN; if (t < TA) { int mi; const Table &T = table(t, mi); const int f = F == MIXED ? T.fmt : F; if (f == AFF4) r_file<AFF4>(ra[i], T.sym, k & 7, l, s.a[t]); else if (f == AFF5) r_file<AFF5>(ra[i], T.sym, k & 7, l, s.a[t]); else r_file<RAW16>(ra[i], T.sym, k & 7, l, s.a[t]); } }
#pragma unroll
    for (int i = 0; i < XT; i++) { int id = tid + i * TH; if (id < R8 * 32) s.x[id & 3][id >> 2] = rx[i]; }
  };
  int k = kb + first(m0, K / 8) * 8; fetch(k); file(sh[0], k); __syncthreads();
  for (int i = 0; i < K; i++) {
    const RBuf<TA, R8> &s = sh[i & 1]; int up = k + 1 < ke ? k + 1 : kb; const bool more = i + 1 < K; if (more) { fetch(up); if (!LATE) file(sh[~i & 1], up); }
#pragma unroll
    for (int st = 0; st < 4; st++) { uint4 A[NA];
#pragma unroll
      for (int a = 0; a < NA; a++) A[a] = s.a[wa * NA + a][st][l];
      constexpr int NB = APART && NA * NT > 1 ? (NA > 2 ? 1 : 2) : 1;
#pragma unroll
      for (int n = 0; n < NT; n += NB) { uint4 b[NB];
#pragma unroll
        for (int e = 0; e < NB; e++) b[e] = s.x[st][(wn * NT + n + e) * 8 + col];
        if (APART) {
#pragma unroll
          for (int e = 0; e < NB; e++)
#pragma unroll
            for (int a = 0; a < NA; a++) MUSE_MMA(D[a][n + e], A[a].x, A[a].y, b[e].x, b[e].y);
#pragma unroll
          for (int e = 0; e < NB; e++)
#pragma unroll
            for (int a = 0; a < NA; a++) MUSE_MMA(D[a][n + e], A[a].z, A[a].w, b[e].z, b[e].w);
        } else {
#pragma unroll
          for (int a = 0; a < NA; a++) { MUSE_MMA(D[a][n], A[a].x, A[a].y, b[0].x, b[0].y); MUSE_MMA(D[a][n], A[a].z, A[a].w, b[0].z, b[0].w); } } } }
    if (LATE && more) file(sh[~i & 1], up);
    __syncthreads(); k = up;
  }
#pragma unroll
  for (int n = 0; n < NT; n++)
#pragma unroll
    for (int e = 0; e < 8; e++) { int row = n0 + (wn * NT + n) * 8 + (l & 2) + (e & 5), o = (l & ~2) + (e & 2); if (row >= j.N) continue; Y *y = (Y *)j.y + ((size_t)blockIdx.z * j.N + row) * j.ys;
#pragma unroll
      for (int a = 0; a < NA; a += PAIR ? 2 : 1) { float v = D[a][n][e]; if (PAIR) { float g = D[a + PAIR][n][e]; v *= j.scale * (g / (1.f + expf(-g))); } int mi; const Table &T = table(wa * NA + a, mi); y[(PAIR ? 0 : T.out) + mi * 32 + o] = (Y)v; } }
}
// Chained v5 1-pass 64-row draft GEMM (handles odd mt=3157 for c.head and all 5 drafter layers in ONE weight read for N<=64!)
// Grid = (ceil(total_mt / 8), 1, split), block = 256, SMEM = 2 * sizeof(RBuf<8, 8>) = 40 KB (2 blocks/SM, .EF weights for gridDim.y=1!).
template <bool PAIR, int F, class Y> __global__ __launch_bounds__(256) void k_draft64_chain(ReadJob j) {
  constexpr int NA = 4, NT = 2, WA = 2, WN = 4;
  constexpr int TA = NA * WA, R8 = NT * WN, TH = 32 * WA * WN, OUT = PAIR ? TA / 2 : TA;
  extern __shared__ __align__(16) char mem[]; RBuf<TA, R8> *sh = (RBuf<TA, R8> *)mem;
  const int tid = threadIdx.x, l = tid & 31, wp = tid >> 5, wa = wp % WA, wn = wp / WA, col = (l >> 4) * 4 + (l & 3);
  const int m0 = blockIdx.x * OUT, n0 = blockIdx.y * R8 * 8, kb = j.kt * blockIdx.z / gridDim.z * 8, ke = j.kt * (blockIdx.z + 1) / gridDim.z * 8, K = ke - kb;
  int total_mt = 0;
  if constexpr (PAIR) total_mt = j.t[0].mt;
  else for (int i = 0; i < j.nt; i++) total_mt += j.t[i].mt;
  float D[NA][NT][8];
#pragma unroll
  for (int i = 0; i < NA * NT * 8; i++) D[i / (NT * 8)][i / 8 % NT][i % 8] = 0.f;
  Raw ra; uint4 rx;
  auto table = [&](int t, int &mi, bool &valid) -> const Table & {
    if constexpr (PAIR) {
      int idx = m0 + (t >> 1);
      valid = idx < total_mt;
      mi = valid ? idx : total_mt - 1;
      return j.t[t & 1];
    } else {
      int idx = m0 + t;
      valid = idx < total_mt;
      mi = valid ? idx : total_mt - 1;
      int i = 0;
      while (i + 1 < j.nt && mi >= j.t[i].mt) mi -= j.t[i++].mt;
      return j.t[i];
    }
  };
  auto fetch = [&](int k) {
    int mi; bool valid;
    const Table &T = table(wp, mi, valid);
    const size_t ti = (size_t)mi * j.kt + (k >> 3);
    const int f = F == MIXED ? T.fmt : F;
    if (f == AFF4) r_fetch<AFF4>(T, ti, k & 7, l, ra);
    else if (f == AFF5) r_fetch<AFF5>(T, ti, k & 7, l, ra);
    else r_fetch<RAW16>(T, ti, k & 7, l, ra);
    int r = tid >> 2;
    rx = n0 + r < j.N ? __ldg((const uint4 *)(j.x + (size_t)(n0 + r) * j.xs + k * 32) + (tid & 3)) : make_uint4(0, 0, 0, 0);
  };
  auto file = [&](RBuf<TA, R8> &s, int k) {
    int mi; bool valid;
    const Table &T = table(wp, mi, valid);
    const int f = F == MIXED ? T.fmt : F;
    if (f == AFF4) r_file<AFF4>(ra, T.sym, k & 7, l, s.a[wp]);
    else if (f == AFF5) r_file<AFF5>(ra, T.sym, k & 7, l, s.a[wp]);
    else r_file<RAW16>(ra, T.sym, k & 7, l, s.a[wp]);
    s.x[tid & 3][tid >> 2] = rx;
  };
  int k = kb + first(m0, K / 8) * 8; fetch(k); file(sh[0], k); __syncthreads();
  for (int i = 0; i < K; i++) {
    const RBuf<TA, R8> &s = sh[i & 1]; int up = k + 1 < ke ? k + 1 : kb; const bool more = i + 1 < K;
    if (more) fetch(up);
#pragma unroll
    for (int st = 0; st < 4; st++) {
      uint4 A[NA];
#pragma unroll
      for (int a = 0; a < NA; a++) A[a] = s.a[wa * NA + a][st][l];
#pragma unroll
      for (int n = 0; n < NT; n++) {
        uint4 b = s.x[st][(wn * NT + n) * 8 + col];
#pragma unroll
        for (int a = 0; a < NA; a++) MUSE_MMA(D[a][n], A[a].x, A[a].y, b.x, b.y);
#pragma unroll
        for (int a = 0; a < NA; a++) MUSE_MMA(D[a][n], A[a].z, A[a].w, b.z, b.w);
      }
    }
    if (more) file(sh[~i & 1], up);
    __syncthreads(); k = up;
  }
#pragma unroll
  for (int n = 0; n < NT; n++)
#pragma unroll
    for (int e = 0; e < 8; e++) {
      int row = n0 + (wn * NT + n) * 8 + (l & 2) + (e & 5), o = (l & ~2) + (e & 2);
      if (row >= j.N) continue;
      Y *y = (Y *)j.y + ((size_t)blockIdx.z * j.N + row) * j.ys;
#pragma unroll
      for (int a = 0; a < NA; a += PAIR ? 2 : 1) {
        int mi; bool valid;
        const Table &T = table(wa * NA + a, mi, valid);
        if (!valid) continue;
        float v = D[a][n][e];
        if constexpr (PAIR) { float g = D[a + 1][n][e]; v *= j.scale * (g / (1.f + expf(-g))); }
        y[(PAIR ? 0 : T.out) + mi * 32 + o] = (Y)v;
      }
    }
}
// k_attn with four warps that do nothing but fetch: they ask for the next keys and values at the start of a chunk and file them at its end,
// so the G groups of four warps that multiply never wait for memory.
template <int G, bool COUNT = false> __global__ __launch_bounds__(128 * G + 128, 1) void k_read_attn(Attn a) { core_mark<COUNT>();
  constexpr int H = NH; constexpr bool ALL = false;
  int si = 0; while (si + 1 < a.ns && (int)blockIdx.x >= a.s[si + 1].b0) si++;
  const Sess s = a.s[si]; const int b = blockIdx.x - s.b0, seg = b % s.nseg, qg = b / s.nseg;
  const int l = threadIdx.x & 31, w = (threadIdx.x >> 5) & 3, g = threadIdx.x >> 7, col = (l >> 4) * 4 + (l & 3), qi = g * 32 + l, q = qg * 32 * G + qi;
  const int row = q / H, qpos = s.pos0 + row, last = s.pos0 + s.rows - 1; const bool live = row < s.rows;
  __shared__ __align__(16) half K[2][CK][136]; __shared__ __align__(16) half V[2][CK / 8][HD][8];
  extern __shared__ __align__(16) char dyn[]; Score<G> &P = *(Score<G> *)dyn;
  const int slots = s.cap ? s.cap : last + 1, from = seg * s.seg, nc = (min(slots, from + s.seg) - from + CK - 1) / CK;
  if (g == G) {                                                                   // the fetchers: 1,024 pieces of 16 bytes, eight each
    uint4 k[4], v[4]; const int e0 = threadIdx.x & 127;
    for (int c = -1; c < nc; c++) {
      if (c + 1 < nc) { const size_t at = (size_t)(from + (c + 1) * CK) * HD;
#pragma unroll
        for (int i = 0; i < 4; i++) { k[i] = __ldg((const uint4 *)(s.K + at) + e0 + i * 128); v[i] = __ldg((const uint4 *)(s.V + at) + e0 + i * 128); } }
      if (c >= 0) { __syncthreads(); __syncthreads(); }
      if (c + 1 < nc) { const int f = ~c & 1 ? 1 : 0;
#pragma unroll
        for (int i = 0; i < 4; i++) { const int e = e0 + i * 128; *(uint4 *)&K[f][e >> 4][(e & 15) * 8] = k[i]; *(uint4 *)&V[f][e >> 7][e & 127][0] = v[i]; } }
      __syncthreads();
    }
    __syncthreads(); return;
  }
  uint4 Q[16]; float O[4][8], m[2] = {-INFINITY, -INFINITY}, tot[2] = {0, 0}; const int q0 = g * 32 + (l & ~2), part = w * 2 + (l >> 1 & 1);
#pragma unroll
  for (int d = 0; d < 16; d++) Q[d] = live ? __ldg((const uint4 *)a.q + ((size_t)(s.row0 + row) * H + q % H) * 16 + d) : make_uint4(0, 0, 0, 0);
#pragma unroll
  for (int i = 0; i < 32; i++) O[i >> 3][i & 7] = 0;
  __syncthreads();
  const int lap = s.cap ? last / s.cap * s.cap : 0, span = s.cap ? WINDOW : 1 << 30;
  for (int c = 0; c < nc; c++) {
    const int f = c & 1;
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
      for (int j = 0; j < 8; j++) { int slot = first + w * 8 + (l & 2) + (j & 5), pos = slot > last && s.cap ? slot - s.cap : slot, qp = s.pos0 + (qg * 32 * G + q0 + (j & 2)) / H;
        if (pos < 0 || (!ALL && pos > qp) || pos <= qp - span) D[j] = -INFINITY; }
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
#pragma unroll
  for (int i = 0; i < 32; i++) { int n = i >> 3, j = i & 7, t = qg * 32 * G + g * 32 + (l & ~2) + (j & 2); if (t < s.rows * H) a.po[(pt + t) * HD + w * 32 + n * 8 + (l & 2) + (j & 5)] = O[n][j]; }
}

// Chained v2 k_read_attn: exact k_read_attn + hardware LDS.U.128.ZD zero-skip (SASS-patched) + K/V .EF!
template <int G> __global__ __launch_bounds__(128 * G + 128, 1) void k_read_attn_chain(Attn a) {
  constexpr int H = NH; constexpr bool ALL = false;
  int si = 0; while (si + 1 < a.ns && (int)blockIdx.x >= a.s[si + 1].b0) si++;
  const Sess s = a.s[si]; const int b = blockIdx.x - s.b0, seg = b % s.nseg, qg = b / s.nseg;
  const int l = threadIdx.x & 31, w = (threadIdx.x >> 5) & 3, g = threadIdx.x >> 7, col = (l >> 4) * 4 + (l & 3), qi = g * 32 + l, q = qg * 32 * G + qi;
  const int row = q / H, last = s.pos0 + s.rows - 1; const bool live = row < s.rows;
  __shared__ __align__(16) half K[2][CK][136]; __shared__ __align__(16) half V[2][CK / 8][HD][8];
  extern __shared__ __align__(16) char dyn[]; Score<G> &P = *(Score<G> *)dyn;
  const int slots = s.cap ? s.cap : last + 1, from = seg * s.seg, nc = (min(slots, from + s.seg) - from + CK - 1) / CK;
  if (g == G) {
    uint4 k[4], v[4]; const int e0 = threadIdx.x & 127;
    for (int c = -1; c < nc; c++) {
      if (c + 1 < nc) { const size_t at = (size_t)(from + (c + 1) * CK) * HD;
#pragma unroll
        for (int i = 0; i < 4; i++) { k[i] = __ldg((const uint4 *)(s.K + at) + e0 + i * 128); v[i] = __ldg((const uint4 *)(s.V + at) + e0 + i * 128); } }
      if (c >= 0) { __syncthreads(); __syncthreads(); }
      if (c + 1 < nc) { const int f = ~c & 1 ? 1 : 0;
#pragma unroll
        for (int i = 0; i < 4; i++) { const int e = e0 + i * 128; *(uint4 *)&K[f][e >> 4][(e & 15) * 8] = k[i]; *(uint4 *)&V[f][e >> 7][e & 127][0] = v[i]; } }
      __syncthreads();
    }
    __syncthreads(); return;
  }
  uint4 Q[16]; float O[4][8], m[2] = {-INFINITY, -INFINITY}, tot[2] = {0, 0}; const int q0 = g * 32 + (l & ~2), part = w * 2 + (l >> 1 & 1);
#pragma unroll
  for (int d = 0; d < 16; d++) Q[d] = live ? __ldg((const uint4 *)a.q + ((size_t)(s.row0 + row) * H + q % H) * 16 + d) : make_uint4(0, 0, 0, 0);
#pragma unroll
  for (int i = 0; i < 32; i++) O[i >> 3][i & 7] = 0;
  __syncthreads();
  const int lap = s.cap ? last / s.cap * s.cap : 0, span = s.cap ? WINDOW : 1 << 30;
  for (int c = 0; c < nc; c++) {
    const int f = c & 1;
    const int first = from + c * CK + lap;
    const bool open = first + CK - 1 <= (ALL ? last : s.pos0) && first > last - span;
    float D[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int d = 0; d < 16; d++) { uint4 k = *(const uint4 *)&K[f][w * 8 + col][d * 8]; MUSE_MMA(D, Q[d].x, Q[d].y, k.x, k.y); MUSE_MMA(D, Q[d].z, Q[d].w, k.z, k.w); }
#pragma unroll
    for (int j = 0; j < 8; j++) D[j] *= 0.08838834764831845f;
    if (!open) {
#pragma unroll
      for (int j = 0; j < 8; j++) { int slot = first + w * 8 + (l & 2) + (j & 5), pos = slot > last && s.cap ? slot - s.cap : slot, qp = s.pos0 + (qg * 32 * G + q0 + (j & 2)) / H;
        if (pos < 0 || (!ALL && pos > qp) || pos <= qp - span) D[j] = -INFINITY; }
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
#pragma unroll
  for (int i = 0; i < 32; i++) { int n = i >> 3, j = i & 7, t = qg * 32 * G + g * 32 + (l & ~2) + (j & 2); if (t < s.rows * H) a.po[(pt + t) * HD + w * 32 + n * 8 + (l & 2) + (j & 5)] = O[n][j]; }
}

}
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
