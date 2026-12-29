// The DFlash-2 drafter on the same two cards: 5 layers, a block of 16 (last token, then masks), every row sees the whole block.
// Its session memory is made from Muse's own residuals at layers 2, 14, 26, 38 and 50, for tokens Muse has already read.
#pragma once
#include "attn.cuh"
namespace muse {
constexpr int DL = 5, DB = 16, DROWS = 64, DCAP = 2560, FEAT = 5 * D_MODEL / 2, CONV_G = 416, CONV = 4 * CONV_G, TOPN = 16, TOPCAP = 255;
struct TopList { int n, pad; struct { int id; float v; } e[TOPCAP]; };
struct RowMap { int pos[DROWS]; short sess[DROWS]; };
__device__ __forceinline__ float rms_scale(float (&t)[512], float s, float eps) {     // 512 threads, one row of D_MODEL
  t[threadIdx.x] = s;
#pragma unroll
  for (int k = 256; k >= 64; k >>= 1) { __syncthreads(); if (threadIdx.x < k) t[threadIdx.x] += t[threadIdx.x + k]; }
  __syncthreads();
  if (threadIdx.x < 32) {
    float v = t[threadIdx.x] + t[threadIdx.x + 32];
#pragma unroll
    for (int k = 16; k; k >>= 1) v += __shfl_down_sync(0xffffffffu, v, k);
    if (threadIdx.x == 0) t[0] = v;
  }
  __syncthreads(); return 1.f / sqrtf(t[0] / D_MODEL + eps);
}
// this card's half of the 5 residuals side by side, the input of the feature projection
__global__ void d_tap(const float *r, int tap, int card, int N, half *feat) {
  int row = blockIdx.x, c = blockIdx.y * 256 + threadIdx.x, o = tap * D_MODEL + c - card * FEAT; if (o >= 0 && o < FEAT) feat[(size_t)row * FEAT + o] = __float2half_rn(r[(size_t)row * D_MODEL + c]);
}
__global__ __launch_bounds__(512) void d_norm(const half *a, const half *b, const float *w, half *x) {       // both halves, norm, weight
  __shared__ float t[512]; size_t o = (size_t)blockIdx.x * D_MODEL; float s = 0;
  for (int c = threadIdx.x; c < D_MODEL; c += 512) { float v = (float)a[o + c] + (float)b[o + c]; s += v * v; }
  float m = rms_scale(t, s, 1e-5f); for (int c = threadIdx.x; c < D_MODEL; c += 512) x[o + c] = __float2half_rn(((float)a[o + c] + (float)b[o + c]) * m * w[c]);
}
__global__ __launch_bounds__(512) void d_start(const float *anchor, const float *mask, const float *w, float *r, half *x, int db) {
  __shared__ float t[512]; int row = blockIdx.x; size_t o = (size_t)row * D_MODEL; const float *e = row % db ? mask : anchor + (size_t)(row / db) * D_MODEL; float s = 0;
  for (int c = threadIdx.x; c < D_MODEL; c += 512) s += e[c] * e[c];
  float m = rms_scale(t, s, 1e-5f); for (int c = threadIdx.x; c < D_MODEL; c += 512) { r[o + c] = e[c]; x[o + c] = __float2half_rn(e[c] * m * w[c]); }
}
// short convolution along the block, taps now and one back. dyn: [row][side][tap][group of 16], base: [side][tap][D_MODEL]
__device__ __forceinline__ float tap_w(const float *dyn, const float *base, int row, int side, int tap, int c) { return dyn[(size_t)row * CONV + (side * 2 + tap) * CONV_G + c / 16] + base[(side * 2 + tap) * D_MODEL + c]; }
__global__ __launch_bounds__(256) void d_conv(const half *x, const float *dyn, const float *base, half *out, int db) {
  int row = blockIdx.x, c = blockIdx.y * 256 + threadIdx.x; size_t o = (size_t)row * D_MODEL + c;
  float v = tap_w(dyn, base, row, 0, 0, c) * (float)x[o]; if (row % db) v += tap_w(dyn, base, row, 0, 1, c) * (float)x[o - D_MODEL]; out[o] = __float2half_rn(v);
}
// Chained v3 d_conv: 64-bit uint2 (4x half) loads/stores, 100% bit-exact, 4x fewer memory ops!
// Grid = (N, 13), block = 128 -> 13 * 128 * 4 = 6656 = D_MODEL exact!
__global__ __launch_bounds__(128) void d_conv_chain(const half * __restrict__ x, const float * __restrict__ dyn, const float * __restrict__ base, half * __restrict__ out, int db) {
  const int row = blockIdx.x, c4 = blockIdx.y * 128 + threadIdx.x, c = c4 * 4, g = c >> 4;
  const size_t o4 = (size_t)row * (D_MODEL / 4) + c4;
  const uint2 x0 = reinterpret_cast<const uint2 *>(x)[o4];
  const half2 h0 = h2(x0.x), h1 = h2(x0.y);
  const float d0 = dyn[(size_t)row * CONV + g];
  const float4 b0 = reinterpret_cast<const float4 *>(base)[c4];
  float v0 = (d0 + b0.x) * __low2float(h0);
  float v1 = (d0 + b0.y) * __high2float(h0);
  float v2 = (d0 + b0.z) * __low2float(h1);
  float v3 = (d0 + b0.w) * __high2float(h1);
  if (row % db) {
    const uint2 xp = reinterpret_cast<const uint2 *>(x)[o4 - (D_MODEL / 4)];
    const half2 p0 = h2(xp.x), p1 = h2(xp.y);
    const float d1 = dyn[(size_t)row * CONV + CONV_G + g];
    const float4 b1 = reinterpret_cast<const float4 *>(base + D_MODEL)[c4];
    v0 += (d1 + b1.x) * __low2float(p0);
    v1 += (d1 + b1.y) * __high2float(p0);
    v2 += (d1 + b1.z) * __low2float(p1);
    v3 += (d1 + b1.w) * __high2float(p1);
  }
  reinterpret_cast<uint2 *>(out)[o4] = make_uint2(u(__floats2half2_rn(v0, v1)), u(__floats2half2_rn(v2, v3)));
}
// after attention-output or ffn_down: both halves, second convolution, residual, next norm
__global__ __launch_bounds__(512) void d_post(const half *a, const half *b, const float *dyn, const float *base, const float *w, float *r, half *x, int db) {
  __shared__ float t[512]; int row = blockIdx.x; size_t o = (size_t)row * D_MODEL; float s = 0, k[D_MODEL / 512]; int i = 0;
  for (int c = threadIdx.x; c < D_MODEL; c += 512, i++) { float v = tap_w(dyn, base, row, 1, 0, c) * ((float)a[o + c] + (float)b[o + c]);
    if (row % db) v += tap_w(dyn, base, row, 1, 1, c) * ((float)a[o + c - D_MODEL] + (float)b[o + c - D_MODEL]); v += r[o + c]; r[o + c] = v; k[i] = v; s += v * v; }
  float m = rms_scale(t, s, 1e-5f); i = 0; for (int c = threadIdx.x; c < D_MODEL; c += 512, i++) x[o + c] = __float2half_rn(k[i] * m * w[c]);
}

// Chained v13 Vectorized Drafter Helpers (416 threads x 4 float4/uint2 = 6656 exact -> 4x fewer memory ops!)
__device__ __forceinline__ float rms_scale_416(float (&wsum)[16], float s, float eps) {
  const int l = threadIdx.x & 31, wp = threadIdx.x >> 5;
#pragma unroll
  for (int k = 16; k; k >>= 1) s += __shfl_down_sync(0xffffffffu, s, k);
  if (l == 0) wsum[wp] = s;
  __syncthreads();
  if (wp == 0) {
    float v = (l < 13) ? wsum[l] : 0.f;
#pragma unroll
    for (int k = 8; k; k >>= 1) v += __shfl_down_sync(0xffffffffu, v, k);
    if (l == 0) wsum[0] = 1.f / sqrtf(v / D_MODEL + eps);
  }
  __syncthreads();
  return wsum[0];
}
__global__ __launch_bounds__(416) void d_norm_chain(const half * __restrict__ a, const half * __restrict__ b, const float * __restrict__ w, half * __restrict__ x) {
  __shared__ float wsum[16];
  const size_t row4 = (size_t)blockIdx.x * (D_MODEL / 4);
  const uint2 *a2 = reinterpret_cast<const uint2 *>(a) + row4;
  const uint2 *b2 = reinterpret_cast<const uint2 *>(b) + row4;
  const float4 *w4 = reinterpret_cast<const float4 *>(w);
  uint2 *x2 = reinterpret_cast<uint2 *>(x) + row4;
  float4 v[4]; float s = 0.f;
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const int c4 = i * 416 + threadIdx.x;
    const uint2 qa = a2[c4], qb = b2[c4];
    const half2 ha0 = h2(qa.x), ha1 = h2(qa.y), hb0 = h2(qb.x), hb1 = h2(qb.y);
    v[i].x = __low2float(ha0) + __low2float(hb0);
    v[i].y = __high2float(ha0) + __high2float(hb0);
    v[i].z = __low2float(ha1) + __low2float(hb1);
    v[i].w = __high2float(ha1) + __high2float(hb1);
    s += v[i].x * v[i].x + v[i].y * v[i].y + v[i].z * v[i].z + v[i].w * v[i].w;
  }
  const float m = rms_scale_416(wsum, s, 1e-5f);
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const int c4 = i * 416 + threadIdx.x;
    const float4 wv = __ldg(w4 + c4);
    x2[c4] = make_uint2(u(__floats2half2_rn(v[i].x * m * wv.x, v[i].y * m * wv.y)),
                        u(__floats2half2_rn(v[i].z * m * wv.z, v[i].w * m * wv.w)));
  }
}
__global__ __launch_bounds__(416) void d_start_chain(const float * __restrict__ anchor, const float * __restrict__ mask, const float * __restrict__ w, float * __restrict__ r, half * __restrict__ x, int db) {
  __shared__ float wsum[16];
  const int row = blockIdx.x;
  const float4 *e4 = reinterpret_cast<const float4 *>(row % db ? mask : anchor + (size_t)(row / db) * D_MODEL);
  const float4 *w4 = reinterpret_cast<const float4 *>(w);
  float4 *r4 = reinterpret_cast<float4 *>(r) + (size_t)row * (D_MODEL / 4);
  uint2 *x2 = reinterpret_cast<uint2 *>(x) + (size_t)row * (D_MODEL / 4);
  float4 v[4]; float s = 0.f;
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const int c4 = i * 416 + threadIdx.x;
    v[i] = e4[c4];
    r4[c4] = v[i];
    s += v[i].x * v[i].x + v[i].y * v[i].y + v[i].z * v[i].z + v[i].w * v[i].w;
  }
  const float m = rms_scale_416(wsum, s, 1e-5f);
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const int c4 = i * 416 + threadIdx.x;
    const float4 wv = __ldg(w4 + c4);
    x2[c4] = make_uint2(u(__floats2half2_rn(v[i].x * m * wv.x, v[i].y * m * wv.y)),
                        u(__floats2half2_rn(v[i].z * m * wv.z, v[i].w * m * wv.w)));
  }
}
__global__ __launch_bounds__(416) void d_post_chain(const half * __restrict__ a, const half * __restrict__ b, const float * __restrict__ dyn, const float * __restrict__ base, const float * __restrict__ w, float * __restrict__ r, half * __restrict__ x, int db) {
  __shared__ float wsum[16];
  const int row = blockIdx.x;
  const size_t row4 = (size_t)row * (D_MODEL / 4);
  const uint2 *a2 = reinterpret_cast<const uint2 *>(a) + row4;
  const uint2 *b2 = reinterpret_cast<const uint2 *>(b) + row4;
  const float4 *b0 = reinterpret_cast<const float4 *>(base + 2 * D_MODEL);
  const float4 *b1 = reinterpret_cast<const float4 *>(base + 3 * D_MODEL);
  const float *d0 = dyn + (size_t)row * CONV + 2 * CONV_G;
  const float *d1 = dyn + (size_t)row * CONV + 3 * CONV_G;
  const float4 *w4 = reinterpret_cast<const float4 *>(w);
  float4 *r4 = reinterpret_cast<float4 *>(r) + row4;
  uint2 *x2 = reinterpret_cast<uint2 *>(x) + row4;
  const bool has_prev = (row % db) != 0;
  float4 k[4]; float s = 0.f;
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const int c4 = i * 416 + threadIdx.x;
    const int g = c4 >> 2;  // c / 16 == (4*c4) / 16 == c4 >> 2!
    const float dw0 = d0[g];
    const float4 bw0 = __ldg(b0 + c4);
    const uint2 qa = a2[c4], qb = b2[c4];
    const half2 ha0 = h2(qa.x), ha1 = h2(qa.y), hb0 = h2(qb.x), hb1 = h2(qb.y);
    float4 v;
    v.x = (dw0 + bw0.x) * (__low2float(ha0) + __low2float(hb0));
    v.y = (dw0 + bw0.y) * (__high2float(ha0) + __high2float(hb0));
    v.z = (dw0 + bw0.z) * (__low2float(ha1) + __low2float(hb1));
    v.w = (dw0 + bw0.w) * (__high2float(ha1) + __high2float(hb1));
    if (has_prev) {
      const float dw1 = d1[g];
      const float4 bw1 = __ldg(b1 + c4);
      const uint2 pa = a2[c4 - (D_MODEL / 4)], pb = b2[c4 - (D_MODEL / 4)];
      const half2 pa0 = h2(pa.x), pa1 = h2(pa.y), pb0 = h2(pb.x), pb1 = h2(pb.y);
      v.x += (dw1 + bw1.x) * (__low2float(pa0) + __low2float(pb0));
      v.y += (dw1 + bw1.y) * (__high2float(pa0) + __high2float(pb0));
      v.z += (dw1 + bw1.z) * (__low2float(pa1) + __low2float(pb1));
      v.w += (dw1 + bw1.w) * (__high2float(pa1) + __high2float(pb1));
    }
    const float4 rv = r4[c4];
    v.x += rv.x; v.y += rv.y; v.z += rv.z; v.w += rv.w;
    r4[c4] = v; k[i] = v;
    s += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
  }
  const float m = rms_scale_416(wsum, s, 1e-5f);
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const int c4 = i * 416 + threadIdx.x;
    const float4 wv = __ldg(w4 + c4);
    x2[c4] = make_uint2(u(__floats2half2_rn(k[i].x * m * wv.x, k[i].y * m * wv.y)),
                        u(__floats2half2_rn(k[i].z * m * wv.z, k[i].w * m * wv.w)));
  }
}
// q (block only), k and v of 4 key/value heads a card: norm, rotation (pairs d, d + 64; Muse itself pairs neighbours), into the session memory. grid = (rows x items, layers)
struct DPrep { const float *y; int splits, N, ys, kv_at, layer; half *q, *K, *V; const float *nq, *nk; const double *freq; RowMap m; };
__host__ __device__ __forceinline__ size_t d_mem(int sess, int layer, int j) { return (size_t)((sess * DL + layer) * 4 + j) * DCAP * HD; }
__global__ __launch_bounds__(128) void d_prep(DPrep a) {
  const int items = a.q ? 24 : 8, row = blockIdx.x / items, it = blockIdx.x % items, layer = a.layer + blockIdx.y, d = threadIdx.x, kv = a.q ? it - 16 : it; const bool q = a.q && it < 16, val = !q && kv >= 4;
  __shared__ float t[HD], n[HD]; int at = q ? it * HD : a.kv_at + blockIdx.y * 1024 + kv * HD; float v = 0; for (int p = 0; p < a.splits; p++) v += a.y[((size_t)p * a.N + row) * a.ys + at + d];
  const int pos = a.m.pos[row], slot = pos % DCAP;
  if (val) { a.V[d_mem(a.m.sess[row], layer, kv - 4) + ((size_t)(slot >> 3) * HD + d) * 8 + (slot & 7)] = __float2half_rn(v); return; }
  n[d] = v * v; t[d] = v;
  __syncthreads();
  if (d < 64) n[d] += n[d + 64];
  __syncthreads();
  if (d < 32) {
    float sum = n[d] + n[d + 32];
#pragma unroll
    for (int k = 16; k; k >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, k);
    if (d == 0) n[0] = sum;
  }
  __syncthreads(); const float *w = (q ? a.nq : a.nk) + layer * HD; float c = 1.f / sqrtf(n[0] / HD + 1e-5f); double ang = fmod(pos * a.freq[d & 63], 6.283185307179586); float sn, cs; sincosf((float)ang, &sn, &cs);
  float me = t[d] * w[d], ot = t[d ^ 64] * w[d ^ 64]; half h = __float2half_rn((d & 64 ? ot * sn + me * cs : me * cs - ot * sn) * c);
  if (q) a.q[((size_t)((it >> 2) * a.N + row) * 4 + (it & 3)) * HD + d] = h; else a.K[d_mem(a.m.sess[row], layer, kv) + (size_t)slot * HD + d] = h;
}
// adds the segments of each query. Attn a: entry 4 * session + key/value head; writes the input of attention-output
__global__ __launch_bounds__(128) void d_out(Attn a, int N, int db) {
  const int row = blockIdx.x / 16, h = blockIdx.x % 16, d = threadIdx.x; const Sess &s = a.s[row / db * 4 + (h >> 2)]; const int q = row % db * 4 + (h & 3); float m = -INFINITY, t = 0, o = 0;
  for (int i = 0; i < s.nseg; i++) m = fmaxf(m, a.pm[s.p0 + (size_t)i * s.rows * 4 + q]);
  for (int i = 0; i < s.nseg; i++) { size_t p = s.p0 + (size_t)i * s.rows * 4 + q; float e = a.pm[p]; if (e == -INFINITY) continue; e = expf(e - m); t += e * a.pl[p]; o += e * a.po[p * HD + d]; }
  a.xo[((size_t)row * 16 + h) * HD + d] = __float2half_rn(o / t);
}
// every score that can be in the best BEST: at least the BEST-th largest of 256 groups' maxima. The host sorts the few that pass.
template <int BEST> __global__ __launch_bounds__(256) void d_top(const float *y, int n, int base, TopList *out) {
  __shared__ float g[256], cut; const float *r = y + (size_t)blockIdx.x * n; TopList &o = out[blockIdx.x]; float m = -INFINITY; if (threadIdx.x == 0) o.n = 0;
  for (int i = threadIdx.x; i < n; i += 256) m = fmaxf(m, r[i]);
  g[threadIdx.x] = m; __syncthreads(); int rank = 0; for (int i = 0; i < 256; i++) rank += g[i] > m || (g[i] == m && i < threadIdx.x);
  if (rank == BEST - 1) cut = m; __syncthreads(); const float c = cut;
  if (m >= c) for (int i = threadIdx.x; i < n; i += 256) if (r[i] >= c) { int k = atomicAdd(&o.n, 1); if (k < TOPCAP) { o.e[k].id = base + i; o.e[k].v = r[i]; } }
}
// Chained v3 d_top: 128-bit float4 coalesced loads (ELF-patched to .EF), 4x fewer LDGs + zero L2 pollution!
template <int BEST> __global__ __launch_bounds__(256) void d_top_chain(const float * __restrict__ y, int n, int base, TopList * __restrict__ out) {
  __shared__ float g[256], cut;
  const float4 *r4 = reinterpret_cast<const float4 *>(y + (size_t)blockIdx.x * n);
  const int n4 = n >> 2;
  TopList &o = out[blockIdx.x];
  float m = -INFINITY;
  if (threadIdx.x == 0) o.n = 0;
  for (int i = threadIdx.x; i < n4; i += 256) {
    float4 v = __ldg(r4 + i);
    m = fmaxf(m, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
  }
  g[threadIdx.x] = m; __syncthreads();
  int rank = 0; for (int i = 0; i < 256; i++) rank += g[i] > m || (g[i] == m && i < threadIdx.x);
  if (rank == BEST - 1) cut = m; __syncthreads();
  const float c = cut;
  if (m >= c) {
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
}
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
