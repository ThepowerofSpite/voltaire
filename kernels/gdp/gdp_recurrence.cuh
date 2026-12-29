// Gated DeltaProduct recurrence, parameterised for engine reuse (no model
// constants): K (key dim), V (value dim), R (Householder steps) are template
// parameters supplied by the caller from the layer's sizes; H, B and T are
// runtime values.
//
// Semantics (arch.py delta_product): unit-norm q/k with 1e-6, q scaled by
// K^-0.5; for each token: state *= exp(g); for j in 0..R-1:
//   delta = beta_j * (v_j - state . k_j); state += k_j (x) delta
// then y = state . q.
//
// Warp layout: the state is [K][V] FP32; each warp owns all K key rows of
// `COLS` neighbouring value columns (lane l holds key rows l*K/32..), so one
// 32-lane reduction covers the key axis and value columns are independent.
// The per-step decay is folded into the j==0 rank-1 update (verified against
// the explicit chain in kernels/gdp/RESULTS.md).
#pragma once
#define VF_GDP_RECURRENCE_VERSION 2026121802
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#ifdef VF_GDP_LAYER_VERSION
static_assert(VF_GDP_RECURRENCE_VERSION == VF_GDP_LAYER_VERSION,
              "GDP mixer files are from different sets (recurrence vs layer)");
#endif

#ifndef VF_CUDA_CHECK
#define VF_CUDA_CHECK(x)                                                       \
  do {                                                                         \
    cudaError_t e_ = (x);                                                      \
    if (e_ != cudaSuccess) {                                                   \
      fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_),      \
              __FILE__, __LINE__);                                             \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)
#endif

template <int COLS>
__device__ __forceinline__ void vf_warp_sum_n(float (&x)[COLS]) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
#pragma unroll
    for (int c = 0; c < COLS; c++) x[c] += __shfl_xor_sync(0xffffffffu, x[c], o);
}

__device__ __forceinline__ float vf_warp_sum(float x) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
  return x;
}

// Interleaved reduction of four independent values (same xor butterfly order
// per value as vf_warp_sum; hides the shuffle latency across the four).
__device__ __forceinline__ void vf_warp_sum4(float& a, float& b, float& c,
                                             float& d) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    a += __shfl_xor_sync(0xffffffffu, a, o);
    b += __shfl_xor_sync(0xffffffffu, b, o);
    c += __shfl_xor_sync(0xffffffffu, c, o);
    d += __shfl_xor_sync(0xffffffffu, d, o);
  }
}

// ---------------------------------------------------------------------------
// q/k normalization precompute for prefill (T > 1): one warp per (token,head),
// same lane mapping and reduction order as the recurrence kernel, so the
// resulting iq / ik[j] are bit-identical to computing them inside the scan.
// Layout: norms[(tok*H + h)*4 + {0=iq, 1..3=ik_j}].
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256)
vf_gdp_norms_kernel(const float* __restrict__ q, const float* __restrict__ kk,
                    float* __restrict__ norms, int N, int H, int K, int R,
                    float qscale) {
  const int warp = (blockIdx.x * 8) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (warp >= N * H) return;
  const int tok = warp / H, h = warp % H;
  const int rpl = K / 32;
  const float* qrow = q + (size_t)tok * H * K + (size_t)h * K;
  float qs = 0.f;
  for (int i = 0; i < rpl; i++) {
    const float x = qrow[lane * rpl + i];
    qs = fmaf(x, x, qs);
  }
  qs = vf_warp_sum(qs);
  const float iq = rsqrtf(qs + 1e-6f) * qscale;
  float ik[3] = {0.f, 0.f, 0.f};
  for (int j = 0; j < R; j++) {
    const float* krow = kk + ((size_t)tok * H + h) * R * K + (size_t)j * K;
    float ks = 0.f;
    for (int i = 0; i < rpl; i++) {
      const float x = krow[lane * rpl + i];
      ks = fmaf(x, x, ks);
    }
    ks = vf_warp_sum(ks);
    ik[j] = rsqrtf(ks + 1e-6f);
  }
  if (lane == 0) {
    float* out = norms + (size_t)warp * 4;
    out[0] = iq;
    out[1] = ik[0];
    out[2] = ik[1];
    out[3] = ik[2];
  }
}

inline bool vf_gdp_norms_fits(int K) { return K % 32 == 0 && K >= 128; }

inline bool vf_gdp_norms_launch(const float* q, const float* kk, float* norms,
                                int N, int H, int K, int R, cudaStream_t st = 0) {
  if (R > 3 || !vf_gdp_norms_fits(K)) return false;
  const int warps = N * H;
  const int blocks = (warps + 7) / 8;
  vf_gdp_norms_kernel<<<blocks, 256, 0, st>>>(q, kk, norms, N, H, K, R,
                                              rsqrtf((float)K));
  VF_CUDA_CHECK(cudaGetLastError());
  return true;
}

template <int COLS, int K_T, int V_T, int R_T, bool Y_F32, bool USE_NORMS>
__global__ void __launch_bounds__(128)
vf_gdp_recurrence_kernel(const float* __restrict__ q,
                         const float* __restrict__ kk,
                         const float* __restrict__ vv,
                         const float* __restrict__ gg,
                         const float* __restrict__ bb,
                         const float* __restrict__ sin_,
                         __half* __restrict__ yy, float* __restrict__ y32,
                         float* __restrict__ sout, int H, int T,
                         const float* __restrict__ norms) {
  static_assert(K_T % 32 == 0, "K must be a multiple of 32");
  constexpr int RPL = K_T / 32;      // key rows per lane
  constexpr int H2N = RPL / 2;       // half2 loads per row
  static_assert(RPL % 2 == 0, "K/32 must be even");
  const int lane = threadIdx.x & 31;
  const int b = blockIdx.z;
  const int h = blockIdx.y;
  const int c0 = (blockIdx.x * 4 + (threadIdx.x >> 5)) * COLS;
  const int r0 = lane * RPL;

  const size_t sbase = ((size_t)(b * H + h) * K_T + r0) * V_T + c0;

  float m[RPL][COLS];
#pragma unroll
  for (int i = 0; i < RPL; i++)
#pragma unroll
    for (int c = 0; c < COLS; c++)
      m[i][c] = (c0 + c < V_T) ? sin_[sbase + (size_t)i * V_T + c] : 0.f;

  const float qscale = rsqrtf((float)K_T);

  // Prefetch registers for one token (loaded while the previous token's math
  // runs).  q/k/v arrive as FP32 (BF16-rounded conv outputs) so the recurrent
  // step needs no FP16->FP32 conversions; each lane loads one float4 per q/k
  // row (RPL=4 for K=128).
  struct Raw {
    float q[RPL];
    float k[R_T][RPL];
    float v[R_T][COLS];
    float g;
    float beta[R_T];
    float iq;
    float ik[R_T];
  };
  auto load_tok = [&](int t, Raw& r) {
    const size_t tok = (size_t)b * T + t;
    const size_t grow = tok * H + h;
    r.g = gg[grow];
#pragma unroll
    for (int j = 0; j < R_T; j++) r.beta[j] = bb[grow * R_T + j];
    if constexpr (USE_NORMS) {
      const float* nv = norms + grow * 4;
      r.iq = nv[0];
#pragma unroll
      for (int j = 0; j < R_T; j++) r.ik[j] = nv[1 + j];
    }
    const float* qrow = q + tok * H * K_T + (size_t)h * K_T;
#pragma unroll
    for (int z = 0; z < RPL; z++) r.q[z] = qrow[r0 + z];
#pragma unroll
    for (int j = 0; j < R_T; j++) {
      const float* krow = kk + (tok * H + h) * R_T * K_T + (size_t)j * K_T;
#pragma unroll
      for (int z = 0; z < RPL; z++) r.k[j][z] = krow[r0 + z];
      const float* vrow = vv + (tok * H + h) * R_T * V_T + (size_t)j * V_T;
#pragma unroll
      for (int c = 0; c < COLS; c++)
        r.v[j][c] = (c0 + c < V_T) ? vrow[c0 + c] : 0.f;
    }
  };

  auto step = [&](int t, const Raw& r) {
    const size_t tok = (size_t)b * T + t;
    const size_t grow = tok * H + h;
    const float eg = expf(r.g);

    float qn[RPL];
    float kn[R_T][RPL];
    float iq;
    if constexpr (USE_NORMS) {
      iq = r.iq;
#pragma unroll
      for (int i = 0; i < RPL; i++) qn[i] = r.q[i] * iq;
#pragma unroll
      for (int j = 0; j < R_T; j++) {
        const float ik = r.ik[j];
#pragma unroll
        for (int i = 0; i < RPL; i++) kn[j][i] = r.k[j][i] * ik;
      }
    } else {
      float qs = 0.f;
#pragma unroll
      for (int i = 0; i < RPL; i++) qs = fmaf(r.q[i], r.q[i], qs);
      float ks[R_T];
#pragma unroll
      for (int j = 0; j < R_T; j++) {
        float ksum = 0.f;
#pragma unroll
        for (int i = 0; i < RPL; i++) ksum = fmaf(r.k[j][i], r.k[j][i], ksum);
        ks[j] = ksum;
      }
      // Reduce q-norm sum and all k-norm sums together (independent chains).
      if constexpr (R_T == 3) {
        vf_warp_sum4(qs, ks[0], ks[1], ks[2]);
      } else if constexpr (R_T == 1) {
        qs = vf_warp_sum(qs);
        ks[0] = vf_warp_sum(ks[0]);
      } else {
        qs = vf_warp_sum(qs);
#pragma unroll
        for (int j = 0; j < R_T; j++) ks[j] = vf_warp_sum(ks[j]);
      }
      iq = rsqrtf(qs + 1e-6f) * qscale;
#pragma unroll
      for (int i = 0; i < RPL; i++) qn[i] = r.q[i] * iq;
#pragma unroll
      for (int j = 0; j < R_T; j++) {
        const float ik = rsqrtf(ks[j] + 1e-6f);
#pragma unroll
        for (int i = 0; i < RPL; i++) kn[j][i] = r.k[j][i] * ik;
      }
    }

#pragma unroll
    for (int j = 0; j < R_T; j++) {
      float pred[COLS];
#pragma unroll
      for (int c = 0; c < COLS; c++) pred[c] = 0.f;
#pragma unroll
      for (int i = 0; i < RPL; i++)
#pragma unroll
        for (int c = 0; c < COLS; c++) pred[c] = fmaf(m[i][c], kn[j][i], pred[c]);
      vf_warp_sum_n<COLS>(pred);
      if (j == 0) {
#pragma unroll
        for (int c = 0; c < COLS; c++) pred[c] *= eg;
      }
      const float beta = r.beta[j];
      float delta[COLS];
#pragma unroll
      for (int c = 0; c < COLS; c++) {
        const float vin = (c0 + c < V_T) ? r.v[j][c] : 0.f;
        delta[c] = beta * (vin - pred[c]);
      }
      const float gf = (j == 0) ? eg : 1.f;
#pragma unroll
      for (int i = 0; i < RPL; i++)
#pragma unroll
        for (int c = 0; c < COLS; c++) m[i][c] = fmaf(kn[j][i], delta[c], gf * m[i][c]);
    }

    float out[COLS];
#pragma unroll
    for (int c = 0; c < COLS; c++) out[c] = 0.f;
#pragma unroll
    for (int i = 0; i < RPL; i++)
#pragma unroll
      for (int c = 0; c < COLS; c++) out[c] = fmaf(m[i][c], qn[i], out[c]);
    vf_warp_sum_n<COLS>(out);
    if (lane == 0) {
      if constexpr (Y_F32) {
        float* yp = y32 + (tok * H + h) * V_T + c0;
#pragma unroll
        for (int c = 0; c < COLS; c++)
          if (c0 + c < V_T) yp[c] = out[c];
      } else {
        __half* yp = yy + (tok * H + h) * V_T + c0;
#pragma unroll
        for (int c = 0; c < COLS; c++)
          if (c0 + c < V_T) yp[c] = __float2half_rn(out[c]);
      }
    }
  };

  // Software-pipelined loop: prefetch token t+1 while computing token t.
  Raw ra, rb;
  load_tok(0, ra);
  int t = 0;
  while (t < T) {
    if (t + 1 < T) load_tok(t + 1, rb);
    step(t, ra);
    t++;
    if (t >= T) break;
    if (t + 1 < T) load_tok(t + 1, ra);
    step(t, rb);
    t++;
  }

#pragma unroll
  for (int i = 0; i < RPL; i++)
#pragma unroll
    for (int c = 0; c < COLS; c++)
      if (c0 + c < V_T) sout[sbase + (size_t)i * V_T + c] = m[i][c];
}

// ---------------------------------------------------------------------------
// Host API
// ---------------------------------------------------------------------------
struct GdpRecurrenceArgs {
  const float* q = nullptr;     // [B*T, H, K] FP32 (BF16-rounded values)
  const float* k = nullptr;     // [B*T, H, R, K] FP32
  const float* v = nullptr;     // [B*T, H, R, V] FP32
  const float* g = nullptr;     // [B*T, H] fp32 log-decay
  const float* beta = nullptr;  // [B*T, H, R] fp32
  const float* state_in = nullptr;  // [B, H, K, V] fp32
  __half* y = nullptr;              // [B*T, H, V] fp16 (when y_f32 == false)
  float* y32 = nullptr;             // [B*T, H, V] fp32 (when y_f32 == true)
  bool y_f32 = false;
  float* state_out = nullptr;       // [B, H, K, V] fp32, may alias state_in
  const float* norms = nullptr;     // optional precomputed [B*T*H,4] iq,ik.. ; null = compute inside
  int B = 0, T = 0, H = 0, K = 0, V = 0, R = 0;
  int cols = 2;  // value columns per warp (1, 2, 4, 8)
};

// Returns true on launch; false if the (K,V,R,cols) combination has no
// instantiation (add a line to the dispatch below).
inline bool vf_gdp_recurrence_launch(const GdpRecurrenceArgs& a,
                                     cudaStream_t st = 0) {
#define VF_GDP_CASE(KK, VV, RR, CC)                                            \
  if (a.K == KK && a.V == VV && a.R == RR && a.cols == CC) {                   \
    const dim3 grid((VV + 4 * CC - 1) / (4 * CC), a.H, a.B);                   \
    if (a.norms != nullptr && a.R <= 3 && RR == 3) {                          \
      if (a.y_f32)                                                             \
        vf_gdp_recurrence_kernel<CC, KK, VV, RR, true, true><<<grid, 128, 0, st>>>( \
            a.q, a.k, a.v, a.g, a.beta, a.state_in, a.y, a.y32, a.state_out,   \
            a.H, a.T, a.norms);                                                \
      else                                                                     \
        vf_gdp_recurrence_kernel<CC, KK, VV, RR, false, true><<<grid, 128, 0, st>>>( \
            a.q, a.k, a.v, a.g, a.beta, a.state_in, a.y, a.y32, a.state_out,   \
            a.H, a.T, a.norms);                                                \
    } else if (a.y_f32)                                                        \
      vf_gdp_recurrence_kernel<CC, KK, VV, RR, true, false><<<grid, 128, 0, st>>>( \
          a.q, a.k, a.v, a.g, a.beta, a.state_in, a.y, a.y32, a.state_out,     \
          a.H, a.T, nullptr);                                                  \
    else                                                                       \
      vf_gdp_recurrence_kernel<CC, KK, VV, RR, false, false><<<grid, 128, 0, st>>>( \
          a.q, a.k, a.v, a.g, a.beta, a.state_in, a.y, a.y32, a.state_out,     \
          a.H, a.T, nullptr);                                                  \
    VF_CUDA_CHECK(cudaGetLastError());                                         \
    return true;                                                               \
  }
  VF_GDP_CASE(128, 64, 3, 1)
  VF_GDP_CASE(128, 64, 3, 2)
  VF_GDP_CASE(128, 64, 3, 4)
  VF_GDP_CASE(128, 64, 3, 8)
  VF_GDP_CASE(128, 128, 3, 1)
  VF_GDP_CASE(128, 128, 3, 2)
  VF_GDP_CASE(128, 128, 1, 1)
  VF_GDP_CASE(128, 128, 1, 2)
  VF_GDP_CASE(128, 64, 1, 2)
#undef VF_GDP_CASE
  return false;
}
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
