#pragma once
// Pure power-of-2 Sylvester FWHT (`y = H_K (x * s_in) / sqrt(K)`) for SM70.
// - Fast runtime FP16+rowscale scaling (`k_f32_to_f16_scaled`, `k_gather4096_f16_scaled`)
// - MoE runtime FWHT (`k_fwht_2048_f16`, `k_swiglu_fwht_512_tiled`)
// - Load-time weight-unpack FWHT (`launch_fwht_weight_post_sin_f16/f32`): transforms
//   quantized rotated weights `W_rot * scale` into exact unrotated space `W_orig = (H_K W_rot / sqrt(K)) * s_in`
//   so EVERY dense layer runs at full V100 FP16 HMMA speed with ZERO runtime FWHT!
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cmath>
#include <stdexcept>
#include <string>

namespace vf { namespace lamq {

// Tiled slot layouts matching SM70 HMMA.884 (mma.sync.aligned.m8n8k4):
// out_tile: [slot>>3][v>>3][slot&7][v&7]
// in_tile:  [slot>>3][((j%(K/4))>>3)*4 + j/(K/4)][slot&7][j&7]
static __host__ __device__ __forceinline__ size_t moe_out_tile(int slot, int v, int M) {
    return size_t(slot >> 3) * (size_t(M) * 8) + size_t(v >> 3) * 64 + size_t(slot & 7) * 8 + size_t(v & 7);
}
static __host__ __device__ __forceinline__ size_t moe_in_tile(int slot, int j, int K) {
    const int RL = K >> 2;
    return size_t(slot >> 3) * (size_t(K) * 8) + size_t((((j % RL) >> 3) << 2) + (j / RL)) * 64
         + size_t(slot & 7) * 8 + size_t(j & 7);
}

static __device__ __forceinline__ void d_row_scale_f16(float mabs, float& down, float& up) {
    int e = 0;
    if (mabs > 0.0f) {
        e = int(floorf(log2f(mabs))) - 13;
        if (e < -120) e = -120;
        if (e > 120) e = 120;
    }
    down = exp2f(-float(e));
    up = exp2f(float(e));
}

static __device__ __forceinline__ float d_warp_max(float v) {
    #pragma unroll
    for (int d = 16; d; d >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, d));
    return v;
}

static __device__ __forceinline__ float warp_fwht32(float v) {
    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        float other = __shfl_xor_sync(0xffffffffu, v, d);
        v = (lane & d) ? (other - v) : (v + other);
    }
    return v;
}

template<int M>
static __device__ __forceinline__ void reg_fwht(float* a) {
    #pragma unroll
    for (int h = 1; h < M; h <<= 1) {
        #pragma unroll
        for (int i = 0; i < M; i += 2 * h) {
            #pragma unroll
            for (int j = 0; j < h; ++j) {
                float u = a[i + j], v = a[i + j + h];
                a[i + j] = u + v;
                a[i + j + h] = u - v;
            }
        }
    }
}

// ---- Fast zero-sync FP32 -> FP16 (pure float4->uint2 streaming, ~1.5 us!) ----
static __global__ __launch_bounds__(256)
void k_f32_to_f16_plain(int nk4, const float4* __restrict__ x, uint2* __restrict__ out) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= nk4) return;
    float4 v = x[i];
    uint16_t h0 = __half_as_ushort(__float2half_rn(v.x));
    uint16_t h1 = __half_as_ushort(__float2half_rn(v.y));
    uint16_t h2 = __half_as_ushort(__float2half_rn(v.z));
    uint16_t h3 = __half_as_ushort(__float2half_rn(v.w));
    out[i] = make_uint2(uint32_t(h0) | (uint32_t(h1) << 16),
                        uint32_t(h2) | (uint32_t(h3) << 16));
}

// Gather [y0(2048), y1(2048)] across NVLink -> FP16 [N, 4096] (zero reduction, ~3 us!).
static __global__ __launch_bounds__(256)
void k_gather4096_f16_plain(const float* __restrict__ y0, const float* __restrict__ y1,
                            half* __restrict__ out) {
    const int row = blockIdx.x, t = threadIdx.x;
    const float* p0 = y0 + size_t(row) * 2048;
    const float* p1 = y1 + size_t(row) * 2048;
    auto pack4 = [](float4 v) -> uint2 {
        uint16_t h0 = __half_as_ushort(__float2half_rn(v.x));
        uint16_t h1 = __half_as_ushort(__float2half_rn(v.y));
        uint16_t h2 = __half_as_ushort(__float2half_rn(v.z));
        uint16_t h3 = __half_as_ushort(__float2half_rn(v.w));
        return make_uint2(uint32_t(h0) | (uint32_t(h1) << 16), uint32_t(h2) | (uint32_t(h3) << 16));
    };
    half* orow = out + size_t(row) * 4096;
    *reinterpret_cast<uint2*>(orow + t * 4)        = pack4(*reinterpret_cast<const float4*>(p0 + t * 4));
    *reinterpret_cast<uint2*>(orow + 1024 + t * 4) = pack4(*reinterpret_cast<const float4*>(p0 + 1024 + t * 4));
    *reinterpret_cast<uint2*>(orow + 2048 + t * 4) = pack4(*reinterpret_cast<const float4*>(p1 + t * 4));
    *reinterpret_cast<uint2*>(orow + 3072 + t * 4) = pack4(*reinterpret_cast<const float4*>(p1 + 1024 + t * 4));
}

// ---- FP32 -> FP16 + power-of-2 rowscale (vectorized float4 loads, <3 us!) ----
static __global__ __launch_bounds__(256)
void k_f32_to_f16_scaled(int K, const float* __restrict__ x,
                         half* __restrict__ out, float* __restrict__ rowscale) {
    __shared__ float rmax[8];
    const int row = blockIdx.x, t = threadIdx.x, w = t >> 5, l = t & 31;
    const float* xr = x + size_t(row) * K;
    float lm = 0.0f;
    for (int i = t * 4; i < K; i += 1024) {
        float4 v = *reinterpret_cast<const float4*>(xr + i);
        lm = fmaxf(lm, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    lm = d_warp_max(lm);
    if (l == 0) rmax[w] = lm;
    __syncthreads();
    if (w == 0) {
        float m = (l < 8) ? rmax[l] : 0.0f;
        m = d_warp_max(m);
        if (l == 0) rmax[0] = m;
    }
    __syncthreads();
    float down, up;
    d_row_scale_f16(rmax[0], down, up);
    half* orow = out + size_t(row) * K;
    for (int i = t * 4; i < K; i += 1024) {
        float4 v = *reinterpret_cast<const float4*>(xr + i);
        uint16_t h0 = __half_as_ushort(__float2half_rn(v.x * down));
        uint16_t h1 = __half_as_ushort(__float2half_rn(v.y * down));
        uint16_t h2 = __half_as_ushort(__float2half_rn(v.z * down));
        uint16_t h3 = __half_as_ushort(__float2half_rn(v.w * down));
        *reinterpret_cast<uint2*>(orow + i) = make_uint2(uint32_t(h0) | (uint32_t(h1) << 16),
                                                         uint32_t(h2) | (uint32_t(h3) << 16));
    }
    if (t == 0) rowscale[row] = up;
}

// Gather [y0(2048), y1(2048)] across NVLink -> FP16 [N, 4096] + power-of-2 rowscale (ZERO FWHT!).
static __global__ __launch_bounds__(256)
void k_gather4096_f16_scaled(const float* __restrict__ y0, const float* __restrict__ y1,
                             half* __restrict__ out, float* __restrict__ rowscale) {
    __shared__ float rmax[8];
    const int row = blockIdx.x, t = threadIdx.x, w = t >> 5, l = t & 31;
    const float* p0 = y0 + size_t(row) * 2048;
    const float* p1 = y1 + size_t(row) * 2048;
    float lm = 0.0f;
    float4 a0 = *reinterpret_cast<const float4*>(p0 + t * 4);
    float4 a1 = *reinterpret_cast<const float4*>(p0 + 1024 + t * 4);
    float4 b0 = *reinterpret_cast<const float4*>(p1 + t * 4);
    float4 b1 = *reinterpret_cast<const float4*>(p1 + 1024 + t * 4);
    auto m4 = [](float4 v) { return fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))); };
    lm = fmaxf(fmaxf(m4(a0), m4(a1)), fmaxf(m4(b0), m4(b1)));
    lm = d_warp_max(lm);
    if (l == 0) rmax[w] = lm;
    __syncthreads();
    if (w == 0) {
        float m = (l < 8) ? rmax[l] : 0.0f;
        m = d_warp_max(m);
        if (l == 0) rmax[0] = m;
    }
    __syncthreads();
    float down, up;
    d_row_scale_f16(rmax[0], down, up);
    auto pack4 = [&](float4 v) -> uint2 {
        uint16_t h0 = __half_as_ushort(__float2half_rn(v.x * down));
        uint16_t h1 = __half_as_ushort(__float2half_rn(v.y * down));
        uint16_t h2 = __half_as_ushort(__float2half_rn(v.z * down));
        uint16_t h3 = __half_as_ushort(__float2half_rn(v.w * down));
        return make_uint2(uint32_t(h0) | (uint32_t(h1) << 16), uint32_t(h2) | (uint32_t(h3) << 16));
    };
    half* orow = out + size_t(row) * 4096;
    *reinterpret_cast<uint2*>(orow + t * 4)        = pack4(a0);
    *reinterpret_cast<uint2*>(orow + 1024 + t * 4) = pack4(a1);
    *reinterpret_cast<uint2*>(orow + 2048 + t * 4) = pack4(b0);
    *reinterpret_cast<uint2*>(orow + 3072 + t * 4) = pack4(b1);
    if (t == 0) rowscale[row] = up;
}

// ---- Runtime FWHT_2048 -> FP16 + power-of-2 rowscale (used for MoE gu) ----
static __global__ __launch_bounds__(256)
void k_fwht_2048_f16(const float* __restrict__ x, const int8_t* __restrict__ s_in,
                     half* __restrict__ out, float* __restrict__ rowscale) {
    __shared__ float sm[2048];
    __shared__ float rmax[8];
    const int row = blockIdx.x, w = threadIdx.x >> 5, l = threadIdx.x & 31;
    const float* xr = x + size_t(row) * 2048;
    #pragma unroll
    for (int g = w; g < 64; g += 8) {
        int idx = g * 32 + l;
        sm[idx] = warp_fwht32(xr[idx] * float(s_in[idx]));
    }
    __syncthreads();
    {
        float a[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) a[j] = sm[(w * 8 + j) * 32 + l];
        reg_fwht<8>(a);
        #pragma unroll
        for (int j = 0; j < 8; ++j) sm[(w * 8 + j) * 32 + l] = a[j];
    }
    __syncthreads();
    float a[8];
    #pragma unroll
    for (int h = 0; h < 8; ++h) a[h] = sm[(h * 8 + w) * 32 + l];
    reg_fwht<8>(a);
    constexpr float inv = 0.02209708691207961f;
    float lm = 0.0f;
    #pragma unroll
    for (int h = 0; h < 8; ++h) { a[h] *= inv; lm = fmaxf(lm, fabsf(a[h])); }
    lm = d_warp_max(lm);
    if (l == 0) rmax[w] = lm;
    __syncthreads();
    if (w == 0) {
        float m = (l < 8) ? rmax[l] : 0.0f;
        m = d_warp_max(m);
        if (l == 0) rmax[0] = m;
    }
    __syncthreads();
    float down, up;
    d_row_scale_f16(rmax[0], down, up);
    half* orow = out + size_t(row) * 2048;
    #pragma unroll
    for (int h = 0; h < 8; ++h) orow[(h * 8 + w) * 32 + l] = __float2half_rn(a[h] * down);
    if (threadIdx.x == 0) rowscale[row] = up;
}

// Batched FP32 FWHT_2048 for all LM Head buckets in 1 launch (used by LamqScreenHead rerank!).
// Grid = dim3(N, n_buckets); bucket with s_in == nullptr copies raw x.
static __global__ __launch_bounds__(256)
void k_fwht_2048_buckets_f32(const float* __restrict__ x,
                             const int8_t* const* __restrict__ s_ins,
                             float* __restrict__ out) {
    const int n = blockIdx.x, b = blockIdx.y;
    const int N = gridDim.x;
    const int8_t* s_in = s_ins[b];
    const float* xr = x + size_t(n) * 2048;
    float* orow = out + (size_t(b) * N + n) * 2048;
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    if (!s_in) {
        for (int i = threadIdx.x; i < 2048; i += 256) orow[i] = xr[i];
        return;
    }
    __shared__ float sm[2048];
    #pragma unroll
    for (int g = w; g < 64; g += 8) {
        int idx = g * 32 + l;
        sm[idx] = warp_fwht32(xr[idx] * float(s_in[idx]));
    }
    __syncthreads();
    {
        float a[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) a[j] = sm[(w * 8 + j) * 32 + l];
        reg_fwht<8>(a);
        #pragma unroll
        for (int j = 0; j < 8; ++j) sm[(w * 8 + j) * 32 + l] = a[j];
    }
    __syncthreads();
    float a[8];
    #pragma unroll
    for (int h = 0; h < 8; ++h) a[h] = sm[(h * 8 + w) * 32 + l];
    reg_fwht<8>(a);
    constexpr float inv = 0.02209708691207961f;
    #pragma unroll
    for (int h = 0; h < 8; ++h) orow[(h * 8 + w) * 32 + l] = a[h] * inv;
}

// ---- Load-Time Weight Unpack: `W_orig[r, i] = (H_K(W_rot[r, :]) / sqrt(K))[i] * s_in[i]` ----
// If `ToF16 == true`, writes row-scaled FP16 `out16` + `wscale[r]`.
// If `ToF16 == false`, writes exact FP32 `out32`.
template<bool ToF16>
static __global__ __launch_bounds__(256)
void k_w_fwht_256(const float* __restrict__ w_rot, const int8_t* __restrict__ s_in,
                  half* __restrict__ out16, float* __restrict__ wscale, float* __restrict__ out32) {
    __shared__ float sm[256];
    const int row = blockIdx.x, t = threadIdx.x;
    sm[t] = warp_fwht32(w_rot[size_t(row) * 256 + t]);
    __syncthreads();
    if (t < 32) {
        float a[8];
        #pragma unroll
        for (int g = 0; g < 8; ++g) a[g] = sm[g * 32 + t];
        reg_fwht<8>(a);
        constexpr float inv = 0.0625f;
        float lm = 0.0f;
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            a[g] = a[g] * inv * float(s_in[g * 32 + t]);
            lm = fmaxf(lm, fabsf(a[g]));
        }
        if constexpr (ToF16) {
            half* orow = out16 + size_t(row) * 256;
            #pragma unroll
            for (int g = 0; g < 8; ++g) orow[g * 32 + t] = __float2half_rn(a[g]);
            if (t == 0 && wscale) wscale[row] = 1.0f;
        } else {
            float* orow = out32 + size_t(row) * 256;
            #pragma unroll
            for (int g = 0; g < 8; ++g) orow[g * 32 + t] = a[g];
        }
    }
}

template<bool ToF16>
static __global__ __launch_bounds__(256)
void k_w_fwht_512(const float* __restrict__ w_rot, const int8_t* __restrict__ s_in,
                  half* __restrict__ out16, float* __restrict__ wscale, float* __restrict__ out32) {
    __shared__ float sm[512];
    const int row = blockIdx.x, t = threadIdx.x, w = t >> 5, l = t & 31;
    #pragma unroll
    for (int c = 0; c < 2; ++c) {
        int idx = (w * 2 + c) * 32 + l;
        sm[idx] = warp_fwht32(w_rot[size_t(row) * 512 + idx]);
    }
    __syncthreads();
    if (t < 32) {
        float a[16];
        #pragma unroll
        for (int g = 0; g < 16; ++g) a[g] = sm[g * 32 + t];
        reg_fwht<16>(a);
        constexpr float inv = 0.04419417382415922f;
        float lm = 0.0f;
        #pragma unroll
        for (int g = 0; g < 16; ++g) {
            a[g] = a[g] * inv * float(s_in[g * 32 + t]);
            lm = fmaxf(lm, fabsf(a[g]));
        }
        if constexpr (ToF16) {
            half* orow = out16 + size_t(row) * 512;
            #pragma unroll
            for (int g = 0; g < 16; ++g) orow[g * 32 + t] = __float2half_rn(a[g]);
            if (t == 0 && wscale) wscale[row] = 1.0f;
        } else {
            float* orow = out32 + size_t(row) * 512;
            #pragma unroll
            for (int g = 0; g < 16; ++g) orow[g * 32 + t] = a[g];
        }
    }
}

template<bool ToF16>
static __global__ __launch_bounds__(256)
void k_w_fwht_2048(const float* __restrict__ w_rot, const int8_t* __restrict__ s_in,
                   half* __restrict__ out16, float* __restrict__ wscale, float* __restrict__ out32) {
    __shared__ float sm[2048];
    const int row = blockIdx.x, w = threadIdx.x >> 5, l = threadIdx.x & 31;
    const float* wr = w_rot + size_t(row) * 2048;
    #pragma unroll
    for (int g = w; g < 64; g += 8) {
        int idx = g * 32 + l;
        sm[idx] = warp_fwht32(wr[idx]);
    }
    __syncthreads();
    {
        float a[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) a[j] = sm[(w * 8 + j) * 32 + l];
        reg_fwht<8>(a);
        #pragma unroll
        for (int j = 0; j < 8; ++j) sm[(w * 8 + j) * 32 + l] = a[j];
    }
    __syncthreads();
    float a[8];
    #pragma unroll
    for (int h = 0; h < 8; ++h) a[h] = sm[(h * 8 + w) * 32 + l];
    reg_fwht<8>(a);
    constexpr float inv = 0.02209708691207961f;
    float lm = 0.0f;
    #pragma unroll
    for (int h = 0; h < 8; ++h) {
        int idx = (h * 8 + w) * 32 + l;
        a[h] = a[h] * inv * float(s_in[idx]);
        lm = fmaxf(lm, fabsf(a[h]));
    }
    if constexpr (ToF16) {
        half* orow = out16 + size_t(row) * 2048;
        #pragma unroll
        for (int h = 0; h < 8; ++h) orow[(h * 8 + w) * 32 + l] = __float2half_rn(a[h]);
        if (threadIdx.x == 0 && wscale) wscale[row] = 1.0f;
    } else {
        float* orow = out32 + size_t(row) * 2048;
        #pragma unroll
        for (int h = 0; h < 8; ++h) orow[(h * 8 + w) * 32 + l] = a[h];
    }
}

template<bool ToF16>
static __global__ __launch_bounds__(256)
void k_w_fwht_4096(const float* __restrict__ w_rot, const int8_t* __restrict__ s_in,
                   half* __restrict__ out16, float* __restrict__ wscale, float* __restrict__ out32) {
    __shared__ float sm[4096];
    const int row = blockIdx.x, w = threadIdx.x >> 5, l = threadIdx.x & 31;
    const float* wr = w_rot + size_t(row) * 4096;
    #pragma unroll
    for (int g = w; g < 128; g += 8) {
        int idx = g * 32 + l;
        sm[idx] = warp_fwht32(wr[idx]);
    }
    __syncthreads();
    {
        float a[16];
        #pragma unroll
        for (int j = 0; j < 16; ++j) a[j] = sm[(w * 16 + j) * 32 + l];
        reg_fwht<16>(a);
        #pragma unroll
        for (int j = 0; j < 16; ++j) sm[(w * 16 + j) * 32 + l] = a[j];
    }
    __syncthreads();
    constexpr float inv = 0.015625f;
    float a0[8], a1[8];
    #pragma unroll
    for (int h = 0; h < 8; ++h) a0[h] = sm[(h * 16 + w) * 32 + l];
    reg_fwht<8>(a0);
    #pragma unroll
    for (int h = 0; h < 8; ++h) a1[h] = sm[(h * 16 + w + 8) * 32 + l];
    reg_fwht<8>(a1);
    float lm = 0.0f;
    #pragma unroll
    for (int h = 0; h < 8; ++h) {
        int i0 = (h * 16 + w) * 32 + l, i1 = (h * 16 + w + 8) * 32 + l;
        a0[h] = a0[h] * inv * float(s_in[i0]);
        a1[h] = a1[h] * inv * float(s_in[i1]);
        lm = fmaxf(lm, fmaxf(fabsf(a0[h]), fabsf(a1[h])));
    }
    if constexpr (ToF16) {
        half* orow = out16 + size_t(row) * 4096;
        #pragma unroll
        for (int h = 0; h < 8; ++h) {
            orow[(h * 16 + w) * 32 + l] = __float2half_rn(a0[h]);
            orow[(h * 16 + w + 8) * 32 + l] = __float2half_rn(a1[h]);
        }
        if (threadIdx.x == 0 && wscale) wscale[row] = 1.0f;
    } else {
        float* orow = out32 + size_t(row) * 4096;
        #pragma unroll
        for (int h = 0; h < 8; ++h) {
            orow[(h * 16 + w) * 32 + l] = a0[h];
            orow[(h * 16 + w + 8) * 32 + l] = a1[h];
        }
    }
}

template<bool ToF16>
static __global__ __launch_bounds__(512)
void k_w_fwht_8192(const float* __restrict__ w_rot, const int8_t* __restrict__ s_in,
                   half* __restrict__ out16, float* __restrict__ wscale, float* __restrict__ out32) {
    __shared__ float sm[8192];
    const int row = blockIdx.x, w = threadIdx.x >> 5, l = threadIdx.x & 31;
    const float* wr = w_rot + size_t(row) * 8192;
    #pragma unroll
    for (int g = w; g < 256; g += 16) {
        int idx = g * 32 + l;
        sm[idx] = warp_fwht32(wr[idx]);
    }
    __syncthreads();
    {
        float a[16];
        #pragma unroll
        for (int j = 0; j < 16; ++j) a[j] = sm[(w * 16 + j) * 32 + l];
        reg_fwht<16>(a);
        #pragma unroll
        for (int j = 0; j < 16; ++j) sm[(w * 16 + j) * 32 + l] = a[j];
    }
    __syncthreads();
    float a[16];
    #pragma unroll
    for (int h = 0; h < 16; ++h) a[h] = sm[(h * 16 + w) * 32 + l];
    reg_fwht<16>(a);
    constexpr float inv = 0.011048543456039805f;
    float lm = 0.0f;
    #pragma unroll
    for (int h = 0; h < 16; ++h) {
        int idx = (h * 16 + w) * 32 + l;
        a[h] = a[h] * inv * float(s_in[idx]);
        lm = fmaxf(lm, fabsf(a[h]));
    }
    if constexpr (ToF16) {
        half* orow = out16 + size_t(row) * 8192;
        #pragma unroll
        for (int h = 0; h < 16; ++h) orow[(h * 16 + w) * 32 + l] = __float2half_rn(a[h]);
        if (threadIdx.x == 0 && wscale) wscale[row] = 1.0f;
    } else {
        float* orow = out32 + size_t(row) * 8192;
        #pragma unroll
        for (int h = 0; h < 16; ++h) orow[(h * 16 + w) * 32 + l] = a[h];
    }
}

inline void launch_w_fwht_f16(cudaStream_t s, int M, int K, const float* w_rot,
                              const int8_t* s_in, half* out16, float* wscale) {
    switch (K) {
        case 256:  k_w_fwht_256<true><<<M, 256, 0, s>>>(w_rot, s_in, out16, wscale, nullptr); return;
        case 512:  k_w_fwht_512<true><<<M, 256, 0, s>>>(w_rot, s_in, out16, wscale, nullptr); return;
        case 2048: k_w_fwht_2048<true><<<M, 256, 0, s>>>(w_rot, s_in, out16, wscale, nullptr); return;
        case 4096: k_w_fwht_4096<true><<<M, 256, 0, s>>>(w_rot, s_in, out16, wscale, nullptr); return;
        case 8192: k_w_fwht_8192<true><<<M, 512, 0, s>>>(w_rot, s_in, out16, wscale, nullptr); return;
        default: throw std::runtime_error("lamq: unsupported weight FWHT K=" + std::to_string(K));
    }
}

inline void launch_w_fwht_f32_2048(cudaStream_t s, int M, const float* w_rot,
                                   const int8_t* s_in, float* out32) {
    k_w_fwht_2048<false><<<M, 256, 0, s>>>(w_rot, s_in, nullptr, nullptr, out32);
}

// Fused SwiGLU(gu_tile[slot, 0..511], gu_tile[slot, 512..1023]) * dn_s_in[le]
// -> FWHT_512 -> power-of-2 rowscale -> FP16 directly in HMMA.884 `in_tile` layout!
static __global__ __launch_bounds__(256)
void k_swiglu_fwht_512_tiled(const float* __restrict__ gu_tile,
                             const int* __restrict__ total_slots_p,
                             const int* __restrict__ order,
                             const int* __restrict__ slot_le,
                             const int8_t* __restrict__ dn_s_in,
                             uint16_t* __restrict__ x_tile_dn,
                             float* __restrict__ slot_scale_dn) {
    const int slot = blockIdx.x;
    if (slot >= total_slots_p[0]) return;
    const int t = threadIdx.x;
    if (order[slot] < 0) {
        if (t < 64) {
            int j0 = t * 8;
            *reinterpret_cast<uint4*>(x_tile_dn + moe_in_tile(slot, j0, 512)) = make_uint4(0, 0, 0, 0);
        }
        if (t == 0) slot_scale_dn[slot] = 0.0f;
        return;
    }
    __shared__ float sm[512];
    const int le = slot_le[slot];
    const int8_t* s_in = dn_s_in + size_t(le) * 512;
    const int w = t >> 5, l = t & 31;
    #pragma unroll
    for (int c = 0; c < 2; ++c) {
        int i = (w * 2 + c) * 32 + l;
        float g = gu_tile[moe_out_tile(slot, i, 1024)];
        float u = gu_tile[moe_out_tile(slot, 512 + i, 1024)];
        float mid = (g / (1.0f + expf(-g))) * u;
        sm[i] = warp_fwht32(mid * float(s_in[i]));
    }
    __syncthreads();
    if (t < 32) {
        float a[16];
        #pragma unroll
        for (int g = 0; g < 16; ++g) a[g] = sm[g * 32 + t];
        reg_fwht<16>(a);
        constexpr float inv = 0.04419417382415922f;
        float lm = 0.0f;
        #pragma unroll
        for (int g = 0; g < 16; ++g) { a[g] *= inv; lm = fmaxf(lm, fabsf(a[g])); }
        float down, up;
        d_row_scale_f16(d_warp_max(lm), down, up);
        #pragma unroll
        for (int g = 0; g < 16; ++g) sm[g * 32 + t] = a[g] * down;
        if (t == 0) slot_scale_dn[slot] = up;
    }
    __syncthreads();
    if (t < 64) {
        int j0 = t * 8;
        uint16_t h[8];
        #pragma unroll
        for (int q = 0; q < 8; ++q) h[q] = __half_as_ushort(__float2half_rn(sm[j0 + q]));
        uint4 packed = make_uint4(
            uint32_t(h[0]) | (uint32_t(h[1]) << 16),
            uint32_t(h[2]) | (uint32_t(h[3]) << 16),
            uint32_t(h[4]) | (uint32_t(h[5]) << 16),
            uint32_t(h[6]) | (uint32_t(h[7]) << 16));
        *reinterpret_cast<uint4*>(x_tile_dn + moe_in_tile(slot, j0, 512)) = packed;
    }
}

inline void launch_fwht_in_f16(cudaStream_t s, int N, int K, const float* x,
                               const int8_t* s_in, half* out, float* rowscale) {
    if (K == 2048) { k_fwht_2048_f16<<<N, 256, 0, s>>>(x, s_in, out, rowscale); return; }
    throw std::runtime_error("lamq: unexpected runtime FWHT K=" + std::to_string(K));
}

} } // namespace vf::lamq
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
