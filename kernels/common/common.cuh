// Shared SM70 building blocks for the VoltaFlow Mistral 5 / Qwen4 engine:
//   rms_norm, wide_residual_read, wide_residual_write, bf16_linear,
//   clamped_relu2.
// All sizes are function parameters (no model constants), all inputs/outputs
// are BF16 stored as uint16_t, all maths is FP32 with the rounding point of
// the LAMQ reference (arch.py): outputs are rounded to BF16 with RNE.
// Include with:  #include "common.cuh"   (header-only, host + device).
#pragma once
#include "rows.hpp"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cmath>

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

// ---------------------------------------------------------------------------
// BF16 helpers (RNE, matching torch .to(torch.bfloat16))
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint16_t vf_bf16_rne(float f) {
  uint32_t u = __float_as_uint(f);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return (uint16_t)(u >> 16);
}
__device__ __forceinline__ float vf_bf16_to_f32(uint16_t b) {
  return __uint_as_float((uint32_t)b << 16);
}
__device__ __forceinline__ float vf_sigmoid(float x) {
  return 1.f / (1.f + expf(-x));
}
__device__ __forceinline__ float vf_silu(float x) { return x * vf_sigmoid(x); }

// ---------------------------------------------------------------------------
// RMSNorm: out[n,i] = bf16( x[n,i] * rsqrt(mean_j x[n,j]^2 + eps) * w[i] )
// One block per row.  256 threads, any D.
// ---------------------------------------------------------------------------
template <int BLOCK = 256>
__global__ void __launch_bounds__(BLOCK)
vf_rms_norm_kernel(const uint16_t* __restrict__ x,
                   const uint16_t* __restrict__ w,  // may be null
                   uint16_t* __restrict__ out, int D, float eps) {
  __shared__ float red[BLOCK / 32];
  const int tid = threadIdx.x;
  const int lane = tid & 31, wid = tid >> 5;
  const int row = blockIdx.x;
  const uint16_t* xr = x + (size_t)row * D;
  float ss = 0.f;
  for (int i = tid; i < D; i += BLOCK) {
    const float v = vf_bf16_to_f32(xr[i]);
    ss = fmaf(v, v, ss);
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    ss += __shfl_xor_sync(0xffffffffu, ss, o);
  if (lane == 0) red[wid] = ss;
  __syncthreads();
  if (wid == 0) {
    float v = (lane < BLOCK / 32) ? red[lane] : 0.f;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
      v += __shfl_xor_sync(0xffffffffu, v, o);
    if (lane == 0) red[0] = v;
  }
  __syncthreads();
  const float inv = rsqrtf(red[0] / (float)D + eps);
  uint16_t* orow = out + (size_t)row * D;
  for (int i = tid; i < D; i += BLOCK) {
    float v = vf_bf16_to_f32(xr[i]) * inv;
    if (w) v *= vf_bf16_to_f32(w[i]);
    orow[i] = vf_bf16_rne(v);
  }
}

inline void vf_rms_norm(const uint16_t* x, const uint16_t* w, uint16_t* out,
                        int N, int D, float eps, cudaStream_t st = 0) {
  vf_rms_norm_kernel<256><<<N, 256, 0, st>>>(x, w, out, D, eps);
}

// ---------------------------------------------------------------------------
// WideResidual.read: fixed stream order, BF16-rounded sigmoid factors.
//   factors[s] = bf16(sigmoid(logit[s].float()))
//   mix = x0*f0 + x1*f1 + ... in FP32, rounded to BF16.
// streams [N, S, D], logit [S] bf16, out [N, D] bf16.
// ---------------------------------------------------------------------------
static const int VF_MAX_STREAMS = 8;

__global__ void vf_residual_read_kernel(const uint16_t* __restrict__ streams,
                                        const uint16_t* __restrict__ logit,
                                        uint16_t* __restrict__ out, int S, int D) {
  __shared__ float fac[VF_MAX_STREAMS];
  const int tid = threadIdx.x;
  if (tid < S)
    fac[tid] = vf_bf16_to_f32(vf_bf16_rne(vf_sigmoid(vf_bf16_to_f32(logit[tid]))));
  __syncthreads();
  const size_t row = blockIdx.y;
  const uint16_t* x = streams + row * (size_t)S * D;
  uint16_t* o = out + row * (size_t)D;
  for (int d = blockIdx.x * blockDim.x + tid; d < D; d += gridDim.x * blockDim.x) {
    float mix = vf_bf16_to_f32(x[d]) * fac[0];
    for (int s = 1; s < S; s++)
      mix = fmaf(vf_bf16_to_f32(x[(size_t)s * D + d]), fac[s], mix);
    o[d] = vf_bf16_rne(mix);
  }
}

inline void vf_residual_read(const uint16_t* streams, const uint16_t* logit,
                             uint16_t* out, int N, int S, int D,
                             cudaStream_t st = 0) {
  if (S > VF_MAX_STREAMS) {
    fprintf(stderr, "vf_residual_read: S=%d > %d\n", S, VF_MAX_STREAMS);
    exit(1);
  }
  const int gx = (D + 255) / 256;
  vf_residual_read_kernel<<<dim3(gx, N), 256, 0, st>>>(streams, logit, out, S, D);
}

// ---------------------------------------------------------------------------
// WideResidual.write (fused=True reference path: both branches in FP32):
//   write[s] = 2 * sigmoid(write_logit[s].float())
//   keep[s]  = 1 - max_forget * sigmoid(-retention_logit[s].float())
//   out[n,s,d] = bf16( streams[n,s,d]*keep[s] + update[n,d]*write[s] )
// out may alias streams (each (n,d) is read and written by one thread).
// streams/out [N, S, D], update [N, D], logits [S] bf16.
// ---------------------------------------------------------------------------
__global__ void vf_residual_write_kernel(const uint16_t* __restrict__ streams,
                                         const uint16_t* __restrict__ update,
                                         const uint16_t* __restrict__ wlogit,
                                         const uint16_t* __restrict__ rlogit,
                                         float max_forget,
                                         uint16_t* __restrict__ out, int S, int D) {
  __shared__ float wf[VF_MAX_STREAMS], kp[VF_MAX_STREAMS];
  const int tid = threadIdx.x;
  if (tid < S) {
    wf[tid] = 2.f * vf_sigmoid(vf_bf16_to_f32(wlogit[tid]));
    kp[tid] = 1.f - max_forget * vf_sigmoid(-vf_bf16_to_f32(rlogit[tid]));
  }
  __syncthreads();
  const size_t row = blockIdx.y;
  const uint16_t* x = streams + row * (size_t)S * D;
  const uint16_t* up = update + row * (size_t)D;
  uint16_t* o = out + row * (size_t)S * D;
  for (int d = blockIdx.x * blockDim.x + tid; d < D; d += gridDim.x * blockDim.x) {
    const float u = vf_bf16_to_f32(up[d]);
    for (int s = 0; s < S; s++) {
      const float xv = vf_bf16_to_f32(x[(size_t)s * D + d]);
      o[(size_t)s * D + d] = vf_bf16_rne(fmaf(u, wf[s], xv * kp[s]));
    }
  }
}

inline void vf_residual_write(const uint16_t* streams, const uint16_t* update,
                              const uint16_t* wlogit, const uint16_t* rlogit,
                              float max_forget, uint16_t* out, int N, int S,
                              int D, cudaStream_t st = 0) {
  if (S > VF_MAX_STREAMS) {
    fprintf(stderr, "vf_residual_write: S=%d > %d\n", S, VF_MAX_STREAMS);
    exit(1);
  }
  const int gx = (D + 255) / 256;
  vf_residual_write_kernel<<<dim3(gx, N), 256, 0, st>>>(
      streams, update, wlogit, rlogit, max_forget, out, S, D);
}

// WideResidual.write with an FP32 update (arch.py: DecoderBlock's
// `routed.float() + shared.float()` is kept in FP32 until the write):
//   out[n,s,d] = bf16( streams[n,s,d]*keep[s] + update_f32[n,d]*write[s] )
// Same factors and FP32 branches as vf_residual_write; update may also be the
// sum of two BF16 tensors computed in FP32 before the multiply (see
// vf_residual_write_2). out may alias streams.
__global__ void vf_residual_write_f32_kernel(const uint16_t* __restrict__ streams,
                                             const float* __restrict__ update,
                                             const uint16_t* __restrict__ wlogit,
                                             const uint16_t* __restrict__ rlogit,
                                             float max_forget,
                                             uint16_t* __restrict__ out, int S, int D) {
  __shared__ float wf[VF_MAX_STREAMS], kp[VF_MAX_STREAMS];
  const int tid = threadIdx.x;
  if (tid < S) {
    wf[tid] = 2.f * vf_sigmoid(vf_bf16_to_f32(wlogit[tid]));
    kp[tid] = 1.f - max_forget * vf_sigmoid(-vf_bf16_to_f32(rlogit[tid]));
  }
  __syncthreads();
  const size_t row = blockIdx.y;
  const uint16_t* x = streams + row * (size_t)S * D;
  const float* up = update + row * (size_t)D;
  uint16_t* o = out + row * (size_t)S * D;
  for (int d = blockIdx.x * blockDim.x + tid; d < D; d += gridDim.x * blockDim.x) {
    const float u = up[d];
    for (int s = 0; s < S; s++) {
      const float xv = vf_bf16_to_f32(x[(size_t)s * D + d]);
      o[(size_t)s * D + d] = vf_bf16_rne(fmaf(u, wf[s], xv * kp[s]));
    }
  }
}

inline void vf_residual_write_f32(const uint16_t* streams,
                                  const float* update, const uint16_t* wlogit,
                                  const uint16_t* rlogit, float max_forget,
                                  uint16_t* out, int N, int S, int D,
                                  cudaStream_t st = 0) {
  if (S > VF_MAX_STREAMS) {
    fprintf(stderr, "vf_residual_write_f32: S=%d > %d\n", S, VF_MAX_STREAMS);
    exit(1);
  }
  const int gx = (D + 1023) / 1024;
  vf_residual_write_f32_kernel<<<dim3(gx, N), 256, 0, st>>>(
      streams, update, wlogit, rlogit, max_forget, out, S, D);
}

// Two BF16 update parts (routed + shared) summed in FP32 = the reference's
// `routed.float() + shared.float()`; identical to calling
// vf_residual_write_f32 with an FP32 buffer holding that sum.
__global__ void vf_residual_write_2_kernel(const uint16_t* __restrict__ streams,
                                           const uint16_t* __restrict__ upd_a,
                                           const uint16_t* __restrict__ upd_b,
                                           const uint16_t* __restrict__ wlogit,
                                           const uint16_t* __restrict__ rlogit,
                                           float max_forget,
                                           uint16_t* __restrict__ out, int S, int D) {
  __shared__ float wf[VF_MAX_STREAMS], kp[VF_MAX_STREAMS];
  const int tid = threadIdx.x;
  if (tid < S) {
    wf[tid] = 2.f * vf_sigmoid(vf_bf16_to_f32(wlogit[tid]));
    kp[tid] = 1.f - max_forget * vf_sigmoid(-vf_bf16_to_f32(rlogit[tid]));
  }
  __syncthreads();
  const size_t row = blockIdx.y;
  const uint16_t* x = streams + row * (size_t)S * D;
  const uint16_t* a = upd_a + row * (size_t)D;
  const uint16_t* b = upd_b + row * (size_t)D;
  uint16_t* o = out + row * (size_t)S * D;
  for (int d = blockIdx.x * blockDim.x + tid; d < D; d += gridDim.x * blockDim.x) {
    const float u = vf_bf16_to_f32(a[d]) + vf_bf16_to_f32(b[d]);
    for (int s = 0; s < S; s++) {
      const float xv = vf_bf16_to_f32(x[(size_t)s * D + d]);
      o[(size_t)s * D + d] = vf_bf16_rne(fmaf(u, wf[s], xv * kp[s]));
    }
  }
}

inline void vf_residual_write_2(const uint16_t* streams, const uint16_t* upd_a,
                                const uint16_t* upd_b, const uint16_t* wlogit,
                                const uint16_t* rlogit, float max_forget,
                                uint16_t* out, int N, int S, int D,
                                cudaStream_t st = 0) {
  if (S > VF_MAX_STREAMS) {
    fprintf(stderr, "vf_residual_write_2: S=%d > %d\n", S, VF_MAX_STREAMS);
    exit(1);
  }
  const int gx = (D + 1023) / 1024;
  vf_residual_write_2_kernel<<<dim3(gx, N), 256, 0, st>>>(
      streams, upd_a, upd_b, wlogit, rlogit, max_forget, out, S, D);
}

// Small-M plain BF16 linear (decode): one warp per output row, x cached in
// shared as BF16, weights streamed once (2 values per lane per step).
__device__ __forceinline__ float vf_common_warp_sum(float x) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
  return x;
}

template <int MMAX>
__global__ void __launch_bounds__(256)
vf_bf16_gemv_kernel(const uint16_t* __restrict__ x, const uint16_t* __restrict__ W,
                    uint16_t* __restrict__ y, int M, int N, int K) {
  extern __shared__ uint16_t sf_gemv_sx[];
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  for (int i = tid; i < M * K; i += blockDim.x) sf_gemv_sx[i] = x[i];
  __syncthreads();
  for (int row = blockIdx.x * 8 + wid; row < N; row += gridDim.x * 8) {
    const uint16_t* wr = W + (size_t)row * K;
    float acc[MMAX];
#pragma unroll
    for (int m = 0; m < MMAX; m++) acc[m] = 0.f;
    for (int base = lane * 2; base < K; base += 64) {
      if (base + 1 < K) {
        const uint32_t wv = *reinterpret_cast<const uint32_t*>(wr + base);
        const float w0 = vf_bf16_to_f32((uint16_t)(wv & 0xFFFF));
        const float w1 = vf_bf16_to_f32((uint16_t)(wv >> 16));
#pragma unroll
        for (int m = 0; m < MMAX; m++) {
          if (m < M) {
            const uint32_t xv = *reinterpret_cast<const uint32_t*>(sf_gemv_sx + (size_t)m * K + base);
            acc[m] = fmaf(w0, vf_bf16_to_f32((uint16_t)(xv & 0xFFFF)), acc[m]);
            acc[m] = fmaf(w1, vf_bf16_to_f32((uint16_t)(xv >> 16)), acc[m]);
          }
        }
      } else if (base < K) {
        const float w0 = vf_bf16_to_f32(wr[base]);
#pragma unroll
        for (int m = 0; m < MMAX; m++)
          if (m < M)
            acc[m] = fmaf(w0, vf_bf16_to_f32(sf_gemv_sx[(size_t)m * K + base]), acc[m]);
      }
    }
#pragma unroll
    for (int m = 0; m < MMAX; m++) {
      if (m < M) {
        const float v = vf_common_warp_sum(acc[m]);
        if (lane == 0) y[(size_t)m * N + row] = vf_bf16_rne(v);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Plain BF16 linear: y[M,N] = bf16( x[M,K] @ W[N,K]^T ), FP32 accumulation.
// (w_decay / w_beta / any non-quantised projection.)  Tile 32x32x32, 256
// threads, each thread 2x2 outputs.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256)
vf_bf16_linear_kernel(const uint16_t* __restrict__ x,
                      const uint16_t* __restrict__ W,
                      uint16_t* __restrict__ y, int M, int N, int K) {
  __shared__ __align__(16) uint16_t sx[32][40], sw[32][40];
  const int tid = threadIdx.x;
  const int tm = tid & 15, tn = tid >> 4;
  const int m0 = blockIdx.y * 32, n0 = blockIdx.x * 32;
  float acc[2][2] = {{0.f, 0.f}, {0.f, 0.f}};
  const int lr = tid >> 3, lc = (tid & 7) * 4;  // 32 rows x 8 groups of 4
  for (int k0 = 0; k0 < K; k0 += 32) {
    {
      const int gm = m0 + lr, gn = n0 + lr, gk = k0 + lc;
      uint2 xv = make_uint2(0, 0), wv = make_uint2(0, 0);
      if (gm < M && gk + 4 <= K)
        xv = *reinterpret_cast<const uint2*>(x + (size_t)gm * K + gk);
      else if (gm < M) {
        uint16_t t4[4];
        for (int q = 0; q < 4; q++) t4[q] = (gk + q < K) ? x[(size_t)gm * K + gk + q] : 0;
        xv = *reinterpret_cast<const uint2*>(t4);
      }
      if (gn < N && gk + 4 <= K)
        wv = *reinterpret_cast<const uint2*>(W + (size_t)gn * K + gk);
      else if (gn < N) {
        uint16_t t4[4];
        for (int q = 0; q < 4; q++) t4[q] = (gk + q < K) ? W[(size_t)gn * K + gk + q] : 0;
        wv = *reinterpret_cast<const uint2*>(t4);
      }
      *reinterpret_cast<uint2*>(&sx[lr][lc]) = xv;
      *reinterpret_cast<uint2*>(&sw[lr][lc]) = wv;
    }
    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < 32; kk += 2) {
      // raw BF16 pairs (two uint16 bits in one 32-bit shared load)
      const uint32_t px0 = *reinterpret_cast<const uint32_t*>(&sx[tm * 2 + 0][kk]);
      const uint32_t px1 = *reinterpret_cast<const uint32_t*>(&sx[tm * 2 + 1][kk]);
      const uint32_t pw0 = *reinterpret_cast<const uint32_t*>(&sw[tn * 2 + 0][kk]);
      const uint32_t pw1 = *reinterpret_cast<const uint32_t*>(&sw[tn * 2 + 1][kk]);
      const float x0a = vf_bf16_to_f32((uint16_t)(px0 & 0xFFFF));
      const float x0b = vf_bf16_to_f32((uint16_t)(px0 >> 16));
      const float x1a = vf_bf16_to_f32((uint16_t)(px1 & 0xFFFF));
      const float x1b = vf_bf16_to_f32((uint16_t)(px1 >> 16));
      const float w0a = vf_bf16_to_f32((uint16_t)(pw0 & 0xFFFF));
      const float w0b = vf_bf16_to_f32((uint16_t)(pw0 >> 16));
      const float w1a = vf_bf16_to_f32((uint16_t)(pw1 & 0xFFFF));
      const float w1b = vf_bf16_to_f32((uint16_t)(pw1 >> 16));
      acc[0][0] = fmaf(x0a, w0a, acc[0][0]);
      acc[0][1] = fmaf(x0a, w1a, acc[0][1]);
      acc[1][0] = fmaf(x1a, w0a, acc[1][0]);
      acc[1][1] = fmaf(x1a, w1a, acc[1][1]);
      acc[0][0] = fmaf(x0b, w0b, acc[0][0]);
      acc[0][1] = fmaf(x0b, w1b, acc[0][1]);
      acc[1][0] = fmaf(x1b, w0b, acc[1][0]);
      acc[1][1] = fmaf(x1b, w1b, acc[1][1]);
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < 2; i++)
#pragma unroll
    for (int j = 0; j < 2; j++) {
      const int gm = m0 + tm * 2 + i, gn = n0 + tn * 2 + j;
      if (gm < M && gn < N)
        y[(size_t)gm * N + gn] = vf_bf16_rne(acc[i][j]);
    }
}


template <int RM, int WM, int WN, int MINB>
__global__ void __launch_bounds__(WM * WN * 32, MINB)
vf_bf16_linear_fp32_fast_kernel(const uint16_t* __restrict__ x,
                                const uint16_t* __restrict__ W,
                                uint16_t* __restrict__ y, int M, int N, int K) {
  constexpr int BM = WM * 4 * RM;
  constexpr int BN = WN * 32;
  constexpr int NT = WM * WN * 32;
  constexpr int BK = 16;
  constexpr int PA = BM + 4;
  constexpr int PB = BN + 4;

  __shared__ __align__(16) float shA[2][BK][PA];
  __shared__ __align__(16) float shB[2][BK][PB];

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wm = warp % WM, wn = warp / WM;
  const int lm = lane & 3, ln = lane >> 2;
  const int a_off0 = wm * (4 * RM) + lm * 4;
  const int a_off1 = a_off0 + 16;
  const int b_off0 = wn * 32 + ln * 4;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;

  constexpr int A_ITERS = (BM * 4 + NT - 1) / NT;
  constexpr int B_ITERS = (BN * 4 + NT - 1) / NT;
  uint2 av[A_ITERS], bv[B_ITERS];

  auto fetch = [&](int k0) {
#pragma unroll
    for (int i = 0; i < A_ITERS; ++i) {
      const int idx = tid + i * NT;
      if (idx < BM * 4) {
        const int r = idx >> 2, c = (idx & 3) * 4;
        av[i] = (m0 + r < M) ? *reinterpret_cast<const uint2*>(x + (size_t)(m0 + r) * K + k0 + c) : make_uint2(0, 0);
      }
    }
#pragma unroll
    for (int i = 0; i < B_ITERS; ++i) {
      const int idx = tid + i * NT;
      if (idx < BN * 4) {
        const int r = idx >> 2, c = (idx & 3) * 4;
        bv[i] = (n0 + r < N) ? *reinterpret_cast<const uint2*>(W + (size_t)(n0 + r) * K + k0 + c) : make_uint2(0, 0);
      }
    }
  };
  auto commit = [&](int buf) {
#pragma unroll
    for (int i = 0; i < A_ITERS; ++i) {
      const int idx = tid + i * NT;
      if (idx < BM * 4) {
        const int r = idx >> 2, c = (idx & 3) * 4;
        const uint2 v = av[i];
        shA[buf][c + 0][r] = vf_bf16_to_f32((uint16_t)(v.x & 0xffffu));
        shA[buf][c + 1][r] = vf_bf16_to_f32((uint16_t)(v.x >> 16));
        shA[buf][c + 2][r] = vf_bf16_to_f32((uint16_t)(v.y & 0xffffu));
        shA[buf][c + 3][r] = vf_bf16_to_f32((uint16_t)(v.y >> 16));
      }
    }
#pragma unroll
    for (int i = 0; i < B_ITERS; ++i) {
      const int idx = tid + i * NT;
      if (idx < BN * 4) {
        const int r = idx >> 2, c = (idx & 3) * 4;
        const uint2 v = bv[i];
        shB[buf][c + 0][r] = vf_bf16_to_f32((uint16_t)(v.x & 0xffffu));
        shB[buf][c + 1][r] = vf_bf16_to_f32((uint16_t)(v.x >> 16));
        shB[buf][c + 2][r] = vf_bf16_to_f32((uint16_t)(v.y & 0xffffu));
        shB[buf][c + 3][r] = vf_bf16_to_f32((uint16_t)(v.y >> 16));
      }
    }
  };

  float acc[RM][4];
#pragma unroll
  for (int i = 0; i < RM; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[i][j] = 0.f;

  fetch(0);
  commit(0);
  __syncthreads();
  int buf = 0;
  float4 ra0[2], ra1[2], rb0[2];
  ra0[0] = *reinterpret_cast<const float4*>(&shA[0][0][a_off0]);
  if constexpr (RM == 8) ra1[0] = *reinterpret_cast<const float4*>(&shA[0][0][a_off1]);
  rb0[0] = *reinterpret_cast<const float4*>(&shB[0][0][b_off0]);

  for (int k0 = 0; k0 < K; k0 += BK) {
    const bool has_next = (k0 + BK < K);
    if (has_next) fetch(k0 + BK);
#pragma unroll
    for (int kk = 0; kk < BK; ++kk) {
      const int c = kk & 1;
      if (kk + 1 < BK) {
        const int nx = c ^ 1;
        ra0[nx] = *reinterpret_cast<const float4*>(&shA[buf][kk + 1][a_off0]);
        if constexpr (RM == 8) ra1[nx] = *reinterpret_cast<const float4*>(&shA[buf][kk + 1][a_off1]);
        rb0[nx] = *reinterpret_cast<const float4*>(&shB[buf][kk + 1][b_off0]);
      }
      const float b[4] = {rb0[c].x, rb0[c].y, rb0[c].z, rb0[c].w};
      const float a0[4] = {ra0[c].x, ra0[c].y, ra0[c].z, ra0[c].w};
#pragma unroll
      for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(a0[i], b[j], acc[i][j]);
      if constexpr (RM == 8) {
        const float a1[4] = {ra1[c].x, ra1[c].y, ra1[c].z, ra1[c].w};
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
          for (int j = 0; j < 4; ++j) acc[i + 4][j] = fmaf(a1[i], b[j], acc[i + 4][j]);
      }
    }
    if (has_next) {
      buf ^= 1;
      commit(buf);
      __syncthreads();
      ra0[0] = *reinterpret_cast<const float4*>(&shA[buf][0][a_off0]);
      if constexpr (RM == 8) ra1[0] = *reinterpret_cast<const float4*>(&shA[buf][0][a_off1]);
      rb0[0] = *reinterpret_cast<const float4*>(&shB[buf][0][b_off0]);
    }
  }

  auto store4 = [&](int gm, int gn0, float v0, float v1, float v2, float v3) {
    if (gm < M) {
      if (gn0 + 4 <= N) {
        uint2 o = make_uint2((uint32_t)vf_bf16_rne(v0) | ((uint32_t)vf_bf16_rne(v1) << 16),
                             (uint32_t)vf_bf16_rne(v2) | ((uint32_t)vf_bf16_rne(v3) << 16));
        *reinterpret_cast<uint2*>(y + (size_t)gm * N + gn0) = o;
      } else {
        float vs[4] = {v0, v1, v2, v3};
        for (int q = 0; q < 4; ++q)
          if (gn0 + q < N) y[(size_t)gm * N + gn0 + q] = vf_bf16_rne(vs[q]);
      }
    }
  };
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    store4(m0 + a_off0 + i, n0 + b_off0, acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
    if constexpr (RM == 8)
      store4(m0 + a_off1 + i, n0 + b_off0, acc[i + 4][0], acc[i + 4][1], acc[i + 4][2], acc[i + 4][3]);
  }
}

inline void vf_bf16_linear(const uint16_t* x, const uint16_t* W, uint16_t* y,
                           int M, int N, int K, cudaStream_t st = 0) {
  if (M <= 0 || N <= 0) return;
  if (M <= 8 && !vf_rows_large() && (K & 1) == 0 && (size_t)M * K * 2 <= 48 * 1024) {
    const int mcase = M == 1 ? 1 : (M <= 4 ? 4 : 8);
    const int grid = (N + 7) / 8;
    const size_t sh = (size_t)M * K * 2;
    if (mcase == 1)
      vf_bf16_gemv_kernel<1><<<grid, 256, sh, st>>>(x, W, y, M, N, K);
    else if (mcase == 4)
      vf_bf16_gemv_kernel<4><<<grid, 256, sh, st>>>(x, W, y, M, N, K);
    else
      vf_bf16_gemv_kernel<8><<<grid, 256, sh, st>>>(x, W, y, M, N, K);
    return;
  }
  if (M >= 256 && N >= 256 && (K & 15) == 0) {
    if (N >= 512)
      vf_bf16_linear_fp32_fast_kernel<8, 2, 2, 4><<<dim3((N + 63) / 64, (M + 63) / 64), 128, 0, st>>>(x, W, y, M, N, K);
    else
      vf_bf16_linear_fp32_fast_kernel<4, 4, 1, 4><<<dim3((N + 31) / 32, (M + 63) / 64), 128, 0, st>>>(x, W, y, M, N, K);
    return;
  }
  dim3 grid((N + 31) / 32, (M + 31) / 32);
  vf_bf16_linear_kernel<<<grid, 256, 0, st>>>(x, W, y, M, N, K);
}

// ---------------------------------------------------------------------------
// clamped_relu2(x, scale) = relu(tanh(x.float()/scale)*scale)^2 -> BF16.
// routed=false (dense FFN): square in FP32 then round once.
// routed=true (experts):    tanh*scale rounded to BF16 before relu/square.
// ---------------------------------------------------------------------------
__global__ void vf_clamped_relu2_kernel(const uint16_t* __restrict__ x,
                                        uint16_t* __restrict__ y, size_t n,
                                        float scale, int routed) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n;
       i += (size_t)blockDim.x * gridDim.x) {
    float t = tanhf(vf_bf16_to_f32(x[i]) / scale) * scale;
    if (routed) t = vf_bf16_to_f32(vf_bf16_rne(t));
    t = fmaxf(t, 0.f);
    y[i] = vf_bf16_rne(t * t);
  }
}

inline void vf_clamped_relu2(const uint16_t* x, uint16_t* y, size_t n,
                             float scale, bool routed, cudaStream_t st = 0) {
  const int blocks = (int)std::min<size_t>((n + 255) / 256, 4096);
  vf_clamped_relu2_kernel<<<blocks, 256, 0, st>>>(x, y, n, scale, routed ? 1 : 0);
}
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
