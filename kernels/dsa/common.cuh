// Shared SM70 building blocks for the VoltaFlow Mistral 5 / Qwen4 engine:
//   rms_norm, wide_residual_read, wide_residual_write, bf16_linear,
//   clamped_relu2.
// All sizes are function parameters (no model constants), all inputs/outputs
// are BF16 stored as uint16_t, all maths is FP32 with the rounding point of
// the LAMQ reference (arch.py): outputs are rounded to BF16 with RNE.
// Include with:  #include "common.cuh"   (header-only, host + device).
#pragma once
#include <cuda_runtime.h>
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
  const int gx = (D + 1023) / 1024;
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
  const int gx = (D + 1023) / 1024;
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

// ---------------------------------------------------------------------------
// Plain BF16 linear: y[M,N] = bf16( x[M,K] @ W[N,K]^T ), FP32 accumulation.
// (w_decay / w_beta / any non-quantised projection.)  Tile 32x32x32, 256
// threads, each thread 2x2 outputs.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256)
vf_bf16_linear_kernel(const uint16_t* __restrict__ x,
                      const uint16_t* __restrict__ W,
                      uint16_t* __restrict__ y, int M, int N, int K) {
  __shared__ uint16_t sx[32][33], sw[32][33];
  const int tid = threadIdx.x;
  const int tm = tid & 15, tn = tid >> 4;
  const int m0 = blockIdx.y * 32, n0 = blockIdx.x * 32;
  float acc[2][2] = {{0.f, 0.f}, {0.f, 0.f}};
  for (int k0 = 0; k0 < K; k0 += 32) {
#pragma unroll
    for (int l = 0; l < 4; l++) {
      const int idx = tid * 4 + l;
      const int r = idx >> 5, c = idx & 31;
      const int gm = m0 + r, gk = k0 + c;
      sx[r][c] = (gm < M && gk < K) ? x[(size_t)gm * K + gk] : 0;
      const int gn = n0 + r;
      sw[r][c] = (gn < N && gk < K) ? W[(size_t)gn * K + gk] : 0;
    }
    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < 32; kk++) {
      const float x0 = vf_bf16_to_f32(sx[tm * 2 + 0][kk]);
      const float x1 = vf_bf16_to_f32(sx[tm * 2 + 1][kk]);
      const float w0 = vf_bf16_to_f32(sw[tn * 2 + 0][kk]);
      const float w1 = vf_bf16_to_f32(sw[tn * 2 + 1][kk]);
      acc[0][0] = fmaf(x0, w0, acc[0][0]);
      acc[0][1] = fmaf(x0, w1, acc[0][1]);
      acc[1][0] = fmaf(x1, w0, acc[1][0]);
      acc[1][1] = fmaf(x1, w1, acc[1][1]);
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

// One row: 4 outputs a block, 64 threads an output.
__global__ void __launch_bounds__(256)
vf_bf16_row_kernel(const uint16_t* __restrict__ x, const uint16_t* __restrict__ W, uint16_t* __restrict__ y, int N, int K) {
  __shared__ float part[8];
  const int tid = threadIdx.x, o = blockIdx.x * 4 + (tid >> 6);
  float a = 0.f;
  if (o < N) { const uint16_t* w = W + (size_t)o * K; for (int k = tid & 63; k < K; k += 64) a = fmaf(vf_bf16_to_f32(x[k]), vf_bf16_to_f32(w[k]), a); }
#pragma unroll
  for (int off = 16; off; off >>= 1) a += __shfl_xor_sync(0xffffffffu, a, off);
  if ((tid & 31) == 0) part[tid >> 5] = a;
  __syncthreads();
  if ((tid & 63) == 0 && o < N) y[o] = vf_bf16_rne(part[tid >> 5] + part[(tid >> 5) + 1]);
}

inline void vf_bf16_linear(const uint16_t* x, const uint16_t* W, uint16_t* y,
                           int M, int N, int K, cudaStream_t st = 0) {
  if (M <= 0 || N <= 0) return;
  if (M == 1) { vf_bf16_row_kernel<<<(N + 3) / 4, 256, 0, st>>>(x, W, y, N, K); return; }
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
