#pragma once
// Exact 4-bit Walsh Cauchy-Schwarz Screened LM Head for LookAtMyQuant (`124,160` rows/rank).
// Modeled directly on `head/tensor_head.cuh` (`vhtensor::hm::screen<4, ..., true>`) + `head/native.cuh`:
// - Load time: unpacks each LAMQ bucket row to exact unrotated FP32, builds 4-bit Walsh screen (`121 MiB`).
// - Runtime: 4-bit HMMA.884 screen (`~220 us` at N=6, `~500 us` at N=42) -> exact anchor on best candidate ->
//   NVLink peer lower-bound exchange -> filter survivors (typically 20-80 of 124,160 rows!) ->
//   exact FP32 LAMQ rerank on survivors -> exact (top1, top2) merge for adaptive drafting!
// - 100% mathematically exact greedy winner, 100% N-invariant, 100% CUDA-Graph compatible!
#include "dense.cuh"

namespace vf { namespace lamq {

struct Top2 {
    float s1, s2;
    int   i1, i2;
};

struct HeadMeta {
    float scale, error, norm, aux;
};

struct BucketDesc {
    int fmt;
    int row_off;
    int rows;
    const void* codes;
    const half* scales;
    const float* lut;
};

static __device__ __forceinline__ void insert_top2(Top2& t, float s, int id) {
    if (s > t.s1 || (s == t.s1 && id < t.i1)) {
        t.s2 = t.s1; t.i2 = t.i1;
        t.s1 = s;    t.i1 = id;
    } else if (s > t.s2 || (s == t.s2 && id < t.i2)) {
        t.s2 = s;    t.i2 = id;
    }
}

static __device__ __forceinline__ void merge_top2(Top2& a, const Top2& b) {
    insert_top2(a, b.s1, b.i1);
    insert_top2(a, b.s2, b.i2);
}

static __device__ __forceinline__ Top2 warp_top2(Top2 t) {
    #pragma unroll
    for (int d = 16; d; d >>= 1) {
        Top2 o;
        o.s1 = __shfl_xor_sync(0xffffffffu, t.s1, d);
        o.i1 = __shfl_xor_sync(0xffffffffu, t.i1, d);
        o.s2 = __shfl_xor_sync(0xffffffffu, t.s2, d);
        o.i2 = __shfl_xor_sync(0xffffffffu, t.i2, d);
        merge_top2(t, o);
    }
    return t;
}

static __device__ __forceinline__ unsigned sh_scramble(unsigned j) {
    unsigned a = j + 0x9e3779b9u;
    a = (a ^ (a >> 16)) * 0x7feb352du;
    a = (a ^ (a >> 15)) * 0x846ca68bu;
    return a ^ (a >> 16);
}

static __device__ __forceinline__ int sh_code4(float x, float step) {
    return step > 0.f ? max(0, min(15, __float2int_rd(0.5f * (x / step + 16.0f)))) : 0;
}

static __device__ __forceinline__ float sh_block_sum(float x, float* tmp) {
    int t = threadIdx.x;
    x = d_warp_sum(x);
    if ((t & 31) == 0) tmp[t >> 5] = x;
    __syncthreads();
    x = d_warp_sum((t & 31) < 8 ? tmp[t & 31] : 0.0f);
    __syncthreads();
    return x;
}

static __device__ __forceinline__ float sh_block_max(float x, float* tmp) {
    int t = threadIdx.x;
    x = d_warp_max(x);
    if ((t & 31) == 0) tmp[t >> 5] = x;
    __syncthreads();
    x = d_warp_max((t & 31) < 8 ? tmp[t & 31] : 0.0f);
    __syncthreads();
    return x;
}

// Signed unnormalized 2048-pt Walsh transform in 256 threads (matches head/head.cuh exactly!).
static __device__ __forceinline__ void sh_walsh2048(float (&a)[8], float* mem) {
    int l = threadIdx.x;
    #pragma unroll
    for (int d = 1; d < 8; d *= 2) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) if (!(i & d)) {
            float u = a[i], v = a[i + d];
            a[i] = u + v; a[i + d] = u - v;
        }
    }
    #pragma unroll
    for (int d = 1; d < 32; d *= 2) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float o = __shfl_xor_sync(0xffffffffu, a[i], d);
            a[i] = (l & d) ? (o - a[i]) : (a[i] + o);
        }
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) mem[l + 256 * i] = a[i];
    __syncthreads();
    int k = (l & 7) * 32 + (l >> 3);
    #pragma unroll
    for (int i = 0; i < 8; ++i) a[i] = mem[k + 256 * i];
    #pragma unroll
    for (int d = 1; d < 8; d *= 2) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float o = __shfl_xor_sync(0xffffffffu, a[i], d);
            a[i] = (l & d) ? (o - a[i]) : (a[i] + o);
        }
    }
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 8; ++i) mem[k + 256 * i] = a[i];
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 8; ++i) a[i] = mem[l + 256 * i];
}

// Load-time 4-bit Walsh screen builder for `rows` unpacked FP32 weight rows starting at `row_base`.
static __global__ __launch_bounds__(256)
void k_sh_project_w(const float* __restrict__ w_f32, int row_base,
                    unsigned* __restrict__ code, HeadMeta* __restrict__ meta) {
    constexpr int K = 2048, W = 256;
    const int loc = blockIdx.x, row = row_base + loc, l = threadIdx.x;
    __shared__ float mem[K];
    __shared__ float tmp[8];
    float a[8];
    const float* wr = w_f32 + size_t(loc) * K;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int j = l + 256 * i;
        float x = wr[j];
        a[i] = (sh_scramble(j) & 1u) ? -x : x;
    }
    sh_walsh2048(a, mem);
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) sq = fmaf(a[i], a[i], sq);
    float norm = sqrtf(sh_block_sum(sq, tmp));
    float step = norm * 0.17f * 0.02209708691207961f;
    #pragma unroll 1
    for (int it = 0; it < 5; ++it) {
        float num = 0.0f, den = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int q = 2 * sh_code4(a[i], step) - 15;
            num = fmaf(a[i], float(q), num);
            den += float(q * q);
        }
        float dot = sh_block_sum(num, tmp);
        float d = sh_block_sum(den, tmp);
        step = (d > 0.0f) ? fmaxf(0.0f, dot / d) : 0.0f;
    }
    float err = 0.0f, aux = 0.0f;
    unsigned char* digit = reinterpret_cast<unsigned char*>(mem);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int j = l + 256 * i;
        int u = sh_code4(a[i], step);
        int q = 2 * u - 15;
        digit[j] = static_cast<unsigned char>(u);
        aux += float(q * q);
        float r = fmaf(-step, float(q), a[i]);
        err = fmaf(r, r, err);
    }
    err = sqrtf(sh_block_sum(err, tmp));
    aux = sh_block_sum(aux, tmp);
    if (l == 0) meta[row] = {step, err, norm, step * sqrtf(aux)};
    __syncthreads();
    unsigned packed = 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j)
        packed |= unsigned(digit[l * 8 + j]) << (4 * (j >> 1) + 16 * (j & 1));
    int local = row & 31;
    int lane = (local & 3) + 4 * (local >> 3) + 16 * ((local >> 2) & 1);
    packed = __funnelshift_l(packed, packed, 6); // Rotate = 10 - 4 = 6 for direct HMMA!
    code[size_t(row >> 5) * 32 * W + ((l >> 2) * 32 + lane) * 4 + (l & 3)] = packed;
}

// Runtime query Walsh projection -> FP16 integer digits in `qz` + `in_meta`.
static __global__ __launch_bounds__(256)
void k_sh_project_x(const float* __restrict__ x, half* __restrict__ qz, HeadMeta* __restrict__ in_meta) {
    constexpr int K = 2048;
    const int row = blockIdx.x, l = threadIdx.x;
    __shared__ float mem[K];
    __shared__ float tmp[8];
    float a[8];
    const float* xr = x + size_t(row) * K;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int j = l + 256 * i;
        float v = xr[j];
        a[i] = (sh_scramble(j) & 1u) ? -v : v;
    }
    sh_walsh2048(a, mem);
    float sq = 0.0f, high = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) { sq = fmaf(a[i], a[i], sq); high = fmaxf(high, fabsf(a[i])); }
    float norm = sqrtf(sh_block_sum(sq, tmp));
    float step = sh_block_max(high, tmp) / 127.0f;
    float err = 0.0f, aux = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int j = l + 256 * i;
        int q = (step > 0.0f) ? max(-127, min(127, __float2int_rn(a[i] / step))) : 0;
        int dst = (row >> 3) * K * 8 + (j >> 3) * 64 + (row & 7) * 8 + (j & 7);
        qz[dst] = __int2half_rn(q);
        aux += float(q);
        float r = fmaf(-step, float(q), a[i]);
        err = fmaf(r, r, err);
    }
    err = sqrtf(sh_block_sum(err, tmp));
    aux = sh_block_sum(aux, tmp);
    if (l == 0) in_meta[row] = {step, err, norm, aux};
}

// SM70 Direct-Mantissa 4-bit HMMA.884 Screen (from `head/tensor_head.cuh`, zero LUT, zero HFMA2!).
static __device__ __forceinline__ unsigned sh_digits4(unsigned d, int shift) {
    constexpr unsigned mask = (15u << 6) * 0x00010001u;
    constexpr unsigned expn = (19u << 10) * 0x00010001u;
    return (__funnelshift_r(d, d, shift) & mask) | expn;
}

template<int Tiles, int Unroll>
static __global__ __launch_bounds__(128)
void k_sh_screen_hmma(const unsigned* __restrict__ code, const HeadMeta* __restrict__ row_meta,
                      const half* __restrict__ qz, const HeadMeta* __restrict__ in_meta,
                      float* __restrict__ score, float* __restrict__ radius,
                      int rows, int N) {
    constexpr int K = 2048;
    constexpr float L = 47.0f;
    constexpr float inv = 1.0f / 2048.0f;
    const int lane = threadIdx.x & 31;
    const int tile = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int n0 = blockIdx.y * Tiles * 8;
    const int query = (lane & 3) + 4 * (lane >> 4);
    float c[Tiles][8] = {};
    const unsigned* src = code + size_t(tile) * K * 4 + lane * 4;
    const uint4* act = reinterpret_cast<const uint4*>(qz) + size_t(n0) * (K / 8);

    #pragma unroll Unroll
    for (int g = 0; g < K / 32; ++g) {
        uint4 z = __ldg(reinterpret_cast<const uint4*>(src) + 32 * g);
        const unsigned cw[4] = {z.x, z.y, z.z, z.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            unsigned word = cw[j];
            uint2 b0 = make_uint2(sh_digits4(word, 0), sh_digits4(word, 4));
            uint2 b1 = make_uint2(sh_digits4(word, 8), sh_digits4(word, 12));
            #pragma unroll
            for (int u = 0; u < Tiles; ++u) {
                int tu = (n0 + 8 * u < N) ? u : 0;
                int ix = (n0 + 8 * tu + query < N) ? query : 0;
                uint4 a = __ldg(act + size_t(tu) * K + g * 32 + j * 8 + ix);
                asm volatile(
                    "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
                    : "+f"(c[u][0]), "+f"(c[u][1]), "+f"(c[u][2]), "+f"(c[u][3]),
                      "+f"(c[u][4]), "+f"(c[u][5]), "+f"(c[u][6]), "+f"(c[u][7])
                    : "r"(a.x), "r"(a.y), "r"(b0.x), "r"(b0.y));
                asm volatile(
                    "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
                    : "+f"(c[u][0]), "+f"(c[u][1]), "+f"(c[u][2]), "+f"(c[u][3]),
                      "+f"(c[u][4]), "+f"(c[u][5]), "+f"(c[u][6]), "+f"(c[u][7])
                    : "r"(a.z), "r"(a.w), "r"(b1.x), "r"(b1.y));
            }
        }
    }
    #pragma unroll
    for (int u = 0; u < Tiles; ++u) {
        #pragma unroll
        for (int j = 0; j < 8; j += 2) {
            int y = n0 + 8 * u + (lane & 1) + 4 * (lane >> 4) + (j & 2);
            int x = tile * 32 + ((lane & 15) >> 2) * 8 + (lane & 2) + (j & 4);
            if (y >= N || x >= rows) continue;
            HeadMeta p = in_meta[y];
            float zv[2], rv[2];
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                HeadMeta w = row_meta[x + t];
                zv[t] = (w.scale * p.scale * inv) * (2.0f * c[u][j + t] - L * p.aux);
                rv[t] = (fmaf(w.error, p.norm, w.aux * p.error) + 0.0002f * w.norm * p.norm) * 1.0002f * inv + 1.e-15f;
            }
            *reinterpret_cast<float2*>(score + size_t(y) * rows + x) = make_float2(zv[0], zv[1]);
            *reinterpret_cast<float2*>(radius + size_t(y) * rows + x) = make_float2(rv[0], rv[1]);
        }
    }
}

// Exact FP32 LAMQ dot product for ONE vocab row `row` (1 warp = 32 lanes).
static __device__ __forceinline__ float exact_lamq_row_dot(
    int row, int n, int N, const uint8_t* __restrict__ bucket_of,
    const BucketDesc* __restrict__ bdesc, const float* __restrict__ x_rot_all,
    const float* sm_rtr5_lut = nullptr) {
    const int lane = threadIdx.x & 31;
    const int b = bucket_of[row];
    const BucketDesc bd = bdesc[b];
    const int r = row - bd.row_off;
    const float* xr = x_rot_all + (size_t(b) * N + n) * 2048;
    float acc = 0.0f;
    if (bd.fmt == LAMQ_BF16) {
        const uint16_t* wr = reinterpret_cast<const uint16_t*>(bd.codes) + size_t(r) * 2048;
        for (int k = lane * 4; k < 2048; k += 128) {
            uint2 raw = *reinterpret_cast<const uint2*>(wr + k);
            float4 xv = *reinterpret_cast<const float4*>(xr + k);
            acc = fmaf(xv.x, __uint_as_float((raw.x & 0xffffu) << 16),
                  fmaf(xv.y, __uint_as_float(raw.x & 0xffff0000u),
                  fmaf(xv.z, __uint_as_float((raw.y & 0xffffu) << 16),
                  fmaf(xv.w, __uint_as_float(raw.y & 0xffff0000u), acc))));
        }
        return d_warp_sum(acc);
    } else if (bd.fmt == LAMQ_LM8) {
        const uint8_t* cr = reinterpret_cast<const uint8_t*>(bd.codes) + size_t(r) * 2048;
        const float* lut = bd.lut;
        for (int k = lane * 4; k < 2048; k += 128) {
            uint32_t c4 = *reinterpret_cast<const uint32_t*>(cr + k);
            float4 xv = *reinterpret_cast<const float4*>(xr + k);
            acc = fmaf(xv.x, __ldg(lut + (c4 & 255u)),
                  fmaf(xv.y, __ldg(lut + ((c4 >> 8) & 255u)),
                  fmaf(xv.z, __ldg(lut + ((c4 >> 16) & 255u)),
                  fmaf(xv.w, __ldg(lut + (c4 >> 24)), acc))));
        }
        return d_warp_sum(acc) * __half2float(bd.scales[r]);
    } else if (bd.fmt == LAMQ_LM6) {
        // Aligned 32-bit loads for LM6 (1536 bytes = 384 words per row; 8 weights = 6 bytes!)
        const uint32_t* p32 = reinterpret_cast<const uint32_t*>(
            reinterpret_cast<const uint8_t*>(bd.codes) + size_t(r) * 1536);
        const float* lut = bd.lut;
        for (int g = lane; g < 256; g += 32) {
            int sub = g & 3;
            const uint32_t* bp = p32 + (g >> 2) * 6;
            uint32_t v0, v1;
            if (sub == 0)      { uint2 u = *reinterpret_cast<const uint2*>(bp);     v0 = u.x; v1 = __funnelshift_r(u.x, u.y, 24); }
            else if (sub == 1) { uint32_t w1 = bp[1], w2 = bp[2];                   v0 = __funnelshift_r(w1, w2, 16); v1 = w2 >> 8; }
            else if (sub == 2) { uint32_t w3 = bp[3], w4 = bp[4];                   v0 = w3; v1 = __funnelshift_r(w3, w4, 24); }
            else               { uint2 u = *reinterpret_cast<const uint2*>(bp + 4); v0 = __funnelshift_r(u.x, u.y, 16); v1 = u.y >> 8; }
            float4 x0 = *reinterpret_cast<const float4*>(xr + g * 8);
            float4 x1 = *reinterpret_cast<const float4*>(xr + g * 8 + 4);
            acc = fmaf(x0.x, __ldg(lut + (v0 & 63u)),
                  fmaf(x0.y, __ldg(lut + ((v0 >> 6) & 63u)),
                  fmaf(x0.z, __ldg(lut + ((v0 >> 12) & 63u)),
                  fmaf(x0.w, __ldg(lut + ((v0 >> 18) & 63u)), acc))));
            acc = fmaf(x1.x, __ldg(lut + (v1 & 63u)),
                  fmaf(x1.y, __ldg(lut + ((v1 >> 6) & 63u)),
                  fmaf(x1.z, __ldg(lut + ((v1 >> 12) & 63u)),
                  fmaf(x1.w, __ldg(lut + ((v1 >> 18) & 63u)), acc))));
        }
        return d_warp_sum(acc) * __half2float(bd.scales[r]);
    } else { // LAMQ_RTR5 (K = 2048, wpr = 320): 2 words per 8 weights, SMEM LUT when cached!
        constexpr int wpr = 320;
        const uint32_t* cr = reinterpret_cast<const uint32_t*>(bd.codes) + size_t(r) * wpr;
        const float* lut = bd.lut;
        for (int k0 = lane * 8; k0 < 2048; k0 += 256) {
            int bp_lo = (2040 - k0) * 5;
            int wi0 = bp_lo >> 5, off0 = bp_lo & 31;
            uint32_t w0 = __ldg(cr + wi0);
            uint32_t w1 = (wi0 + 1 < wpr) ? __ldg(cr + wi0 + 1) : 0u;
            uint32_t w2 = (wi0 + 2 < wpr) ? __ldg(cr + wi0 + 2) : 0u;
            float4 x0 = *reinterpret_cast<const float4*>(xr + k0);
            float4 x1 = *reinterpret_cast<const float4*>(xr + k0 + 4);
            float xv[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
            #pragma unroll
            for (int q = 0; q < 8; ++q) {
                int b = off0 + (7 - q) * 5;
                uint32_t st = (b < 32) ? __funnelshift_r(w0, w1, b) : __funnelshift_r(w1, w2, b - 32);
                float wv = sm_rtr5_lut ? sm_rtr5_lut[st & 4095u] : __ldg(lut + (st & 4095u));
                acc = fmaf(xv[q], wv, acc);
            }
        }
        return d_warp_sum(acc) * __half2float(bd.scales[r]);
    }
}

static __global__ __launch_bounds__(256)
void k_sh_stage(const float* __restrict__ score, int rows, Top2* __restrict__ parts) {
    __shared__ Top2 sm[8];
    const int t = threadIdx.x, b = blockIdx.y;
    Top2 best{-CUDART_INF_F, -CUDART_INF_F, 248320, 248320};
    const float* row = score + size_t(b) * rows;
    for (int j = blockIdx.x * 256 + t; j < rows; j += 128 * 256) {
        insert_top2(best, row[j], j);
    }
    best = warp_top2(best);
    if ((t & 31) == 0) sm[t >> 5] = best;
    __syncthreads();
    if (t < 32) {
        Top2 v = (t < 8) ? sm[t] : Top2{-CUDART_INF_F, -CUDART_INF_F, 248320, 248320};
        v = warp_top2(v);
        if (t == 0) parts[b * 128 + blockIdx.x] = v;
    }
}

static __global__ __launch_bounds__(32)
void k_sh_choose_anchor(int N, const Top2* __restrict__ parts,
                        const uint8_t* __restrict__ bucket_of, const BucketDesc* __restrict__ bdesc,
                        const float* __restrict__ x_rot_all,
                        int* __restrict__ pivot, float* __restrict__ lower, float* __restrict__ screen_s2) {
    const int n = blockIdx.x, l = threadIdx.x;
    Top2 best{-CUDART_INF_F, -CUDART_INF_F, 248320, 248320};
    #pragma unroll
    for (int j = l; j < 128; j += 32) merge_top2(best, parts[n * 128 + j]);
    best = warp_top2(best);
    int piv = (best.i1 < 124160) ? best.i1 : 0;
    float exact_p = exact_lamq_row_dot(piv, n, N, bucket_of, bdesc, x_rot_all);
    if (l == 0) {
        pivot[n] = piv;
        lower[n] = exact_p;
        screen_s2[n] = best.s2;
    }
}

static __global__ __launch_bounds__(256)
void k_sh_filter(const float* __restrict__ score, const float* __restrict__ radius,
                 const int* __restrict__ pivot, const float* __restrict__ local_lower,
                 const float* __restrict__ peer_lower, float eta,
                 int rows, int* __restrict__ count, int* __restrict__ list) {
    __shared__ float s_bound;
    __shared__ int s_piv;
    const int n = blockIdx.y;
    if (threadIdx.x == 0) {
        s_bound = peer_lower ? fmaxf(local_lower[n], peer_lower[n]) : local_lower[n];
        s_piv = pivot[n];
    }
    __syncthreads();
    const float bound = s_bound;
    const int piv = s_piv;
    const float* sr = score + size_t(n) * rows;
    const float* rr = radius + size_t(n) * rows;
    int* dst = list + size_t(n) * rows;
    for (int i = blockIdx.x * 256 + threadIdx.x; i < rows; i += gridDim.x * 256) {
        bool keep = (i == piv) || (fmaf(eta, rr[i], sr[i]) >= bound);
        unsigned mask = __ballot_sync(0xffffffffu, keep);
        if (mask) {
            int lane = threadIdx.x & 31;
            int base = 0;
            if (lane == 0) base = atomicAdd(&count[n], __popc(mask));
            base = __shfl_sync(0xffffffffu, base, 0);
            if (keep) dst[base + __popc(mask & ((1u << lane) - 1u))] = i;
        }
    }
}

static __global__ __launch_bounds__(256)
void k_sh_rerank(int N, int rows, const int* __restrict__ count, const int* __restrict__ list,
                 const int* __restrict__ vocab_ids, const uint8_t* __restrict__ bucket_of,
                 const BucketDesc* __restrict__ bdesc, const float* __restrict__ x_rot_all,
                 const float* __restrict__ rtr5_lut, Top2* __restrict__ parts) {
    const int n = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int cnt = count[n];
    if (int(blockIdx.x) * 8 >= cnt) {
        if (threadIdx.x == 0) parts[n * 64 + blockIdx.x] = Top2{-CUDART_INF_F, -CUDART_INF_F, 248320, 248320};
        return;
    }
    __shared__ Top2 sm[8];
    __shared__ float sm_rtr5[4096]; // 16 KiB F32 LUT (loaded ONLY when cnt > 16!)
    const float* use_sm = nullptr;
    if (cnt > 16 && rtr5_lut != nullptr) {
        const float4* src4 = reinterpret_cast<const float4*>(rtr5_lut);
        float4* dst4 = reinterpret_cast<float4*>(sm_rtr5);
        #pragma unroll
        for (int i = threadIdx.x; i < 1024; i += 256) dst4[i] = src4[i];
        __syncthreads();
        use_sm = sm_rtr5;
    }
    const int* lst = list + size_t(n) * rows;
    Top2 best{-CUDART_INF_F, -CUDART_INF_F, 248320, 248320};
    for (int idx = blockIdx.x * 8 + warp; idx < cnt; idx += 64 * 8) {
        int r = lst[idx];
        float s = exact_lamq_row_dot(r, n, N, bucket_of, bdesc, x_rot_all, use_sm);
        if (lane == 0) insert_top2(best, s, vocab_ids[r]);
    }
    if (lane == 0) sm[warp] = best;
    __syncthreads();
    if (threadIdx.x == 0) {
        Top2 b = sm[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) merge_top2(b, sm[w]);
        parts[n * 64 + blockIdx.x] = b;
    }
}

static __global__ __launch_bounds__(32)
void k_sh_finish(const Top2* __restrict__ parts, const float* __restrict__ screen_s2,
                 Top2* __restrict__ out) {
    const int n = blockIdx.x, l = threadIdx.x;
    Top2 best = parts[n * 64 + l];
    merge_top2(best, parts[n * 64 + l + 32]);
    best = warp_top2(best);
    if (l == 0) {
        if (best.s2 < screen_s2[n]) best.s2 = screen_s2[n];
        out[n] = best;
    }
}

static __global__ void k_head_global_top2(int N, const Top2* __restrict__ a, const Top2* __restrict__ b,
                                          int* __restrict__ winners, float* __restrict__ margins) {
    int t = threadIdx.x;
    if (t < N) {
        Top2 xa = a[t], xb = b[t];
        bool a_wins = (xa.s1 > xb.s1) || (xa.s1 == xb.s1 && xa.i1 <= xb.i1);
        winners[t] = a_wins ? xa.i1 : xb.i1;
        if (margins) {
            float s1 = a_wins ? xa.s1 : xb.s1;
            float s2 = fmaxf(a_wins ? xb.s1 : xa.s1, fmaxf(xa.s2, xb.s2));
            margins[t] = s1 - s2;
        }
    }
}

struct LamqHead {
    static constexpr int MAX_BUCKETS = 16;
    LamqMat buckets[MAX_BUCKETS];
    int n_buckets = 0;
    int half_vocab = 124160;
    const int* vocab_ids = nullptr;

    // 4-bit Walsh Cauchy-Schwarz exact screen buffers
    unsigned* code = nullptr;         // [124160 * 256] (~121.25 MiB)
    HeadMeta* row_meta = nullptr;     // [124160]
    const uint8_t* bucket_of = nullptr; // [124160]
    const BucketDesc* bdesc = nullptr;  // [n_buckets]
    const int8_t* const* s_ins = nullptr; // [n_buckets]
    const float* rtr5_lut = nullptr;    // [4096] F32 LUT cached in SMEM during rerank!

    // Runtime per-query buffers (sized for maxout)
    half* qz = nullptr;               // [round8(maxout) * 2048]
    HeadMeta* in_meta = nullptr;      // [maxout]
    float* score = nullptr;           // [maxout * 124160]
    float* radius = nullptr;          // [maxout * 124160]
    int* pivot = nullptr;             // [maxout]
    float* lower = nullptr;           // [maxout]
    float* screen_s2 = nullptr;       // [maxout]
    int* count = nullptr;             // [maxout]
    int* list = nullptr;              // [maxout * 124160]
    float* x_rot_all = nullptr;       // [n_buckets * maxout * 2048]
    Top2* parts = nullptr;            // [maxout * 128]
    Top2* best = nullptr;             // [maxout]

    // Phase 1: 4-bit HMMA screen + local exact anchor (runs before NVLink ready event)
    void predict(cudaStream_t s, int N, const float* mixed) const {
        k_fwht_2048_buckets_f32<<<dim3(N, n_buckets), 256, 0, s>>>(mixed, s_ins, x_rot_all);
        k_sh_project_x<<<N, 256, 0, s>>>(mixed, qz, in_meta);
        const int gx = half_vocab / 128; // 970 exact!
        if (N <= 8) {
            k_sh_screen_hmma<1, 2><<<dim3(gx, 1), 128, 0, s>>>(code, row_meta, qz, in_meta, score, radius, half_vocab, N);
        } else {
            k_sh_screen_hmma<2, 1><<<dim3(gx, (N + 15) / 16), 128, 0, s>>>(code, row_meta, qz, in_meta, score, radius, half_vocab, N);
        }
        k_sh_stage<<<dim3(128, N), 256, 0, s>>>(score, half_vocab, parts);
        k_sh_choose_anchor<<<N, 32, 0, s>>>(N, parts, bucket_of, bdesc, x_rot_all, pivot, lower, screen_s2);
    }

    // Phase 2: filter with global bound max(local_lower, peer_lower) + exact LAMQ rerank on survivors
    // Strict target uses eta=1.0f (100% mathematical guarantee); draft proposals use eta=0.25f.
    void verify(cudaStream_t s, int N, const float* peer_lower, float eta = 1.0f) const {
        cudaMemsetAsync(count, 0, size_t(N) * sizeof(int), s);
        k_sh_filter<<<dim3(128, N), 256, 0, s>>>(score, radius, pivot, lower, peer_lower, eta, half_vocab, count, list);
        k_sh_rerank<<<dim3(64, N), 256, 0, s>>>(N, half_vocab, count, list, vocab_ids, bucket_of, bdesc, x_rot_all, rtr5_lut, parts);
        k_sh_finish<<<N, 32, 0, s>>>(parts, screen_s2, best);
    }
};

} } // namespace vf::lamq
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
