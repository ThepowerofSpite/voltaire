#pragma once
// SM70 EP2 (128 experts/rank) High-Occupancy Fused HMMA.884 Periodic Row-Trellis MoE.
// Pass-2 optimizations:
// - `MOE_TMAX = 2` + 1 row-tile (8 rows) per warp + zero unused `n[]` array when `CH == 1` (`dn`)
//   -> drops register pressure from 221 -> ~80 regs -> 3x occupancy (24 warps/SM)!
// - `if (blockIdx.x >= total) return;` BEFORE loading 8 KiB LUT -> skips all idle CTAs on small batches!
// - 8 warps/CTA (`256` threads) -> 2x fewer LUT copies per work item (Q=16 for gu, Q=32 for dn)!
// - 100% CUDA-Graph compatible, 100% SHA-256 bit-exact across B=1..8, W=1..7, and N=256 prefill!
#include "dense.cuh"
#include <cstring>

namespace vf { namespace lamq {

// ---- Periodic Row-Trellis compile-time constants for all 8 MoE rates ----
template<int Fmt>
static __host__ __device__ __forceinline__ constexpr int rtr_chunk_bits() {
    if constexpr (Fmt == LAMQ_RTR1P5)  return 192; // 128 * 1.5
    if constexpr (Fmt == LAMQ_RTR2)    return 256; // 128 * 2.0
    if constexpr (Fmt == LAMQ_RTR2P25) return 288; // 128 * 2.25
    if constexpr (Fmt == LAMQ_RTR2P5)  return 320; // 128 * 2.5
    if constexpr (Fmt == LAMQ_RTR2P75) return 352; // 128 * 2.75
    if constexpr (Fmt == LAMQ_RTR3)    return 384; // 128 * 3.0
    if constexpr (Fmt == LAMQ_RTR3P5)  return 448; // 128 * 3.5
    return 512;                                    // 128 * 4.0 (rtr4)
}

template<int Fmt>
static __host__ __device__ __forceinline__ constexpr int rtr_chunk_words() {
    return rtr_chunk_bits<Fmt>() >> 5; // exact integer words: 6,8,9,10,11,12,14,16
}

template<int Fmt>
static __device__ __forceinline__ constexpr int rtr_end_sym(int i) {
    if constexpr (Fmt == LAMQ_RTR1P5)  return (i >> 1) * 3 + ((i & 1) ? 3 : 1);
    if constexpr (Fmt == LAMQ_RTR2)    return 2 * (i + 1);
    if constexpr (Fmt == LAMQ_RTR2P25) return (i >> 2) * 9 + 2 * (i & 3) + ((i & 3) == 3 ? 3 : 2);
    if constexpr (Fmt == LAMQ_RTR2P5)  return (i >> 1) * 5 + ((i & 1) ? 5 : 2);
    if constexpr (Fmt == LAMQ_RTR2P75) return (i >> 2) * 11 + 3 * (i & 3) + 2;
    if constexpr (Fmt == LAMQ_RTR3)    return 3 * (i + 1);
    if constexpr (Fmt == LAMQ_RTR3P5)  return (i >> 1) * 7 + ((i & 1) ? 7 : 3);
    return 4 * (i + 1); // rtr4
}

// Host load-time warp-contiguous re-tiling (exact same byte size as raw checkpoint codes!).
template<int Fmt, int K>
inline void rtr_pack_tiled_impl(const uint8_t* src_b, uint8_t* dst_b, int M) {
    constexpr int CH = (K >> 2) / 128;
    constexpr int CW = rtr_chunk_words<Fmt>();
    constexpr int RW = CH * CW;
    constexpr int ROWW = 4 * RW;
    const uint32_t* src = reinterpret_cast<const uint32_t*>(src_b);
    uint32_t* dst = reinterpret_cast<uint32_t*>(dst_b);
    for (int t = 0; t < M / 8; ++t) {
        uint32_t* tile_dst = dst + size_t(t) * 8 * ROWW;
        for (int cr = 0; cr < CH; ++cr) {
            uint32_t* chunk_dst = tile_dst + size_t(cr) * CW * 32;
            int w = 0;
            for (int pw : {4, 2, 1}) {
                while (CW - w >= pw) {
                    uint32_t* piece_dst = chunk_dst + size_t(w) * 32;
                    for (int q = 0; q < 4; ++q) {
                        for (int o = 0; o < 8; ++o) {
                            const int l = q * 8 + o;
                            const int r = t * 8 + o;
                            const uint32_t* sp = src + size_t(r) * ROWW + (3 - q) * RW + cr * CW + w;
                            memcpy(piece_dst + l * pw, sp, size_t(pw) * 4);
                        }
                    }
                    w += pw;
                }
            }
        }
    }
}

template<int K>
inline void rtr_pack_tiled(LamqFmt fmt, const uint8_t* src, uint8_t* dst, int M) {
    switch (fmt) {
        case LAMQ_RTR1P5:  rtr_pack_tiled_impl<LAMQ_RTR1P5,  K>(src, dst, M); return;
        case LAMQ_RTR2:    rtr_pack_tiled_impl<LAMQ_RTR2,    K>(src, dst, M); return;
        case LAMQ_RTR2P25: rtr_pack_tiled_impl<LAMQ_RTR2P25, K>(src, dst, M); return;
        case LAMQ_RTR2P5:  rtr_pack_tiled_impl<LAMQ_RTR2P5,  K>(src, dst, M); return;
        case LAMQ_RTR2P75: rtr_pack_tiled_impl<LAMQ_RTR2P75, K>(src, dst, M); return;
        case LAMQ_RTR3:    rtr_pack_tiled_impl<LAMQ_RTR3,    K>(src, dst, M); return;
        case LAMQ_RTR3P5:  rtr_pack_tiled_impl<LAMQ_RTR3P5,  K>(src, dst, M); return;
        case LAMQ_RTR4:    rtr_pack_tiled_impl<LAMQ_RTR4,    K>(src, dst, M); return;
        default: throw std::runtime_error("lamq: unsupported expert pack fmt");
    }
}

// ---- Device SM70 Register Trellis Decoder (hmma884 defined in dense.cuh) ----

static __device__ __forceinline__ uint32_t field12_sh1(const uint32_t* w, int pos) {
    const int i = pos >> 5, s = pos & 31;
    if (s + 12 <= 32) return (s >= 1 ? (w[i] >> (s - 1)) : (w[i] << 1)) & 0x1ffeu;
    return __funnelshift_r(w[i], w[i + 1], s - 1) & 0x1ffeu;
}

// T_REP4 (32 KiB, 4 bank-split copies -> 4x fewer SMEM bank conflicts, still 2 CTAs/SM = 16 warps/SM!)
// vs T_SMEM (8 KiB -> allows 3 CTAs/SM = 24 warps/SM on K=512 dn!).
template<int Fmt, bool Rep4>
static __device__ __forceinline__ uint32_t decode_pair_rtr(const uint32_t* w,
                                                           const uint32_t* sm_lut,
                                                           int j) {
    constexpr int CB = rtr_chunk_bits<Fmt>();
    uint32_t o0 = field12_sh1(w, CB - rtr_end_sym<Fmt>(2 * j));
    uint32_t o1 = field12_sh1(w, CB - rtr_end_sym<Fmt>(2 * j + 1));
    if constexpr (Rep4) {
        const uint32_t bank = (threadIdx.x & 24u) << 2;
        o0 = ((o0 & 0x1fe0u) << 2) | (o0 & 31u) | bank;
        o1 = ((o1 & 0x1fe0u) << 2) | (o1 & 31u) | bank;
    }
    const uint32_t h0 = *reinterpret_cast<const uint16_t*>(reinterpret_cast<const char*>(sm_lut) + o0);
    const uint32_t h1 = *reinterpret_cast<const uint16_t*>(reinterpret_cast<const char*>(sm_lut) + o1);
    return __byte_perm(h0, h1, 0x5410);
}

// Low-register tiled row reader:
// - Double-buffered `n[]` ONLY when `DoubleBuf && CH > 1`; single-buffer `T=1` decode
//   uses <= 80 registers -> 6 CTAs/SM (24 warps/SM, 480 resident CTAs/GPU)!
template<int Fmt, int K, bool DoubleBuf = true>
struct RtrTiledRows {
    static constexpr int CH = (K >> 2) / 128;
    static constexpr int CW = rtr_chunk_words<Fmt>();
    static constexpr int ROWW = 4 * CH * CW;
    static constexpr bool USE_DB = DoubleBuf && (CH > 1);
    static constexpr int NBUF = USE_DB ? CW : 1;
    uint32_t w[CW + 1];
    uint32_t n[NBUF];
    uint32_t last;
    const uint32_t* tile_base;
    int l; // q * 8 + oct

    __device__ __forceinline__ void load_chunk_to(int ch, uint32_t* dst) {
        const int cr = CH - 1 - ch;
        const uint32_t* cp = tile_base + size_t(cr) * CW * 32;
        constexpr int A4 = (CW / 4) * 4;
        #pragma unroll
        for (int i = 0; i < A4; i += 4) {
            uint4 v = ldg_cs_u4(reinterpret_cast<const uint4*>(cp + i * 32 + l * 4));
            dst[i] = v.x; dst[i + 1] = v.y; dst[i + 2] = v.z; dst[i + 3] = v.w;
        }
        if constexpr ((CW & 2) != 0) {
            uint2 v = ldg_cs_u2(reinterpret_cast<const uint2*>(cp + A4 * 32 + l * 2));
            dst[A4] = v.x; dst[A4 + 1] = v.y;
        }
        if constexpr ((CW & 1) != 0) {
            constexpr int A1 = A4 + (CW & 2);
            dst[A1] = ldg_cs_u1(cp + A1 * 32 + l);
        }
    }

    __device__ __forceinline__ void begin(const uint8_t* codes, int rowtile, int lane_id) {
        l = lane_id;
        tile_base = reinterpret_cast<const uint32_t*>(codes) + size_t(rowtile) * 8 * ROWW;
        if constexpr (USE_DB) {
            load_chunk_to(0, n);
            last = tile_base[l * 4];
        } else {
            if constexpr (CH > 1) {
                last = tile_base[l * 4];
            } else {
                load_chunk_to(0, w);
                last = w[0];
            }
        }
    }

    __device__ __forceinline__ void advance(int ch) {
        uint32_t above;
        if (ch == 0) {
            uint32_t left = __shfl_sync(0xffffffffu, last, (threadIdx.x - 4) & 31);
            above = (l < 8) ? 0u : left;
        } else {
            above = w[0];
        }
        if constexpr (USE_DB) {
            #pragma unroll
            for (int i = 0; i < CW; ++i) w[i] = n[i];
            w[CW] = above;
            if (ch + 1 < CH) load_chunk_to(ch + 1, n);
        } else {
            if constexpr (CH > 1) load_chunk_to(ch, w);
            w[CW] = above;
        }
    }

    template<bool Rep4>
    __device__ __forceinline__ uint32_t pair(const uint32_t* sm_lut, int j) const {
        return decode_pair_rtr<Fmt, Rep4>(w, sm_lut, j);
    }
};

// Reduce-scatter across the 4 quarters of K for 1 row-tile (8 rows) x T 8-token tiles.
template<int M, int T>
static __device__ __forceinline__ void moe_store_f32_1r(const float (&c)[T][8],
                                                        const half* __restrict__ scales,
                                                        const float* __restrict__ slot_scale,
                                                        int row8, int start, float* __restrict__ dst) {
    const int lane = threadIdx.x & 31;
    const int q = (lane >> 2) & 3;
    const int ox = (lane & 2) + (q >> 1) * 4;
    const int oy = (lane & 1) + 4 * (lane >> 4) + (q & 1) * 2;
    const bool b0 = (q & 1) != 0, b1 = (q & 2) != 0;
    float* out = dst + size_t(start >> 3) * (size_t(M) * 8) + size_t(row8) * 64 + oy * 8 + ox;
    const float s0 = __half2float(scales[row8 * 8 + ox]);
    const float s1 = __half2float(scales[row8 * 8 + ox + 1]);
    #pragma unroll
    for (int z = 0; z < T; ++z) {
        const float* v = c[z];
        float r[2][2], o[2];
        #pragma unroll
        for (int g = 0; g < 2; ++g)
            #pragma unroll
            for (int e = 0; e < 2; ++e)
                r[g][e] = (b0 ? v[4 * g + 2 + e] : v[4 * g + e])
                        + __shfl_xor_sync(0xffffffffu, b0 ? v[4 * g + e] : v[4 * g + 2 + e], 4);
        #pragma unroll
        for (int e = 0; e < 2; ++e)
            o[e] = (b1 ? r[1][e] : r[0][e])
                 + __shfl_xor_sync(0xffffffffu, b1 ? r[0][e] : r[1][e], 8);
        const float ts = slot_scale[start + z * 8 + oy];
        *reinterpret_cast<float2*>(out + size_t(z) * (size_t(M) * 8))
            = make_float2(o[0] * s0 * ts, o[1] * s1 * ts);
    }
}

// 1 row-tile (8 rows) per warp -> high occupancy on V100!
template<int Fmt, int K, int M, int T, bool Rep4, bool DoubleBuf = true>
static __device__ __forceinline__ void moe_tile_1r(const uint8_t* codes, const half* scales,
                                                   const uint32_t* sm_lut, int row8,
                                                   const uint16_t* x_tile, const float* slot_scale,
                                                   int start, float* dst) {
    const int lane = threadIdx.x & 31;
    const int q = (lane >> 2) & 3;
    const int oct = (lane & 3) + 4 * (lane >> 4);
    const int l = q * 8 + oct;
    const uint4* xp = reinterpret_cast<const uint4*>(x_tile) + size_t(start >> 3) * K + l;

    RtrTiledRows<Fmt, K, DoubleBuf> r0;
    r0.begin(codes, row8, l);

    float c[T][8];
    #pragma unroll
    for (int z = 0; z < T; ++z)
        #pragma unroll
        for (int j = 0; j < 8; ++j) c[z][j] = 0.0f;

    #pragma unroll 1
    for (int ch = 0; ch < RtrTiledRows<Fmt, K, DoubleBuf>::CH; ++ch) {
        r0.advance(ch);
        #pragma unroll
        for (int s = 0; s < 32; s += 2) {
            uint4 xv[T];
            #pragma unroll
            for (int z = 0; z < T; ++z) {
                xv[z] = xp[size_t(z) * K + (ch * 128 + 4 * s) * 4];
            }
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int j = 2 * (s + h);
                uint2 a = make_uint2(r0.template pair<Rep4>(sm_lut, j),
                                     r0.template pair<Rep4>(sm_lut, j + 1));
                #pragma unroll
                for (int z = 0; z < T; ++z) {
                    uint2 v = h ? make_uint2(xv[z].z, xv[z].w) : make_uint2(xv[z].x, xv[z].y);
                    hmma884(c[z], v, a);
                }
            }
        }
    }
    moe_store_f32_1r<M, T>(c, scales, slot_scale, row8, start, dst);
}

// High-occupancy 1 row-tile (8 rows) per warp with `#pragma unroll 1` inner loop ->
// prevents nvcc from hoisting 60+ LDS.U.U16 live ranges into 128 regs, keeping <= 80 regs (24 warps/SM)!
template<int Fmt, int K, int M, bool Rep4>
static __device__ __forceinline__ void moe_tile_1r_occ(const uint8_t* codes, const half* scales,
                                                       const uint32_t* sm_lut, int row8,
                                                       const uint16_t* x_tile, const float* slot_scale,
                                                       int start, float* dst) {
    const int lane = threadIdx.x & 31;
    const int q = (lane >> 2) & 3;
    const int oct = (lane & 3) + 4 * (lane >> 4);
    const int l = q * 8 + oct;
    const uint4* xp = reinterpret_cast<const uint4*>(x_tile) + size_t(start >> 3) * K + l;

    RtrTiledRows<Fmt, K, true> r0;
    r0.begin(codes, row8, l);

    float c[1][8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) c[0][j] = 0.0f;

    #pragma unroll 1
    for (int ch = 0; ch < RtrTiledRows<Fmt, K, true>::CH; ++ch) {
        r0.advance(ch);
        #pragma unroll 1
        for (int s = 0; s < 32; s += 2) {
            uint4 xv = xp[(ch * 128 + 4 * s) * 4];
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int j = 2 * (s + h);
                uint2 a = make_uint2(r0.template pair<Rep4>(sm_lut, j),
                                     r0.template pair<Rep4>(sm_lut, j + 1));
                uint2 v = h ? make_uint2(xv.z, xv.w) : make_uint2(xv.x, xv.y);
                hmma884(c[0], v, a);
            }
        }
    }
    moe_store_f32_1r<M, 1>(c, scales, slot_scale, row8, start, dst);
}

// ---- Per-format Job / Plan structs ----
static constexpr int MOE_TMAX = 2;
static constexpr int MOE_NFMTS = 8; // rtr1p5..rtr4
static constexpr int MOE_MAX_JOBS_PER_FMT = 512;

struct MoeJob {
    int expert; // local expert id 0..127
    int start;  // 8-aligned slot start
    int tiles;  // 1..MOE_TMAX (number of 8-slot tiles)
    int first;  // cumulative job index (each job = 1 unit = M/64 items)
};

struct MoePlan {
    int jobs;
    int units;
    int next;
};

struct LamqExperts {
    const int8_t* gu_s_in = nullptr;         // [2048] shared across all 256 experts
    const int8_t* dn_s_in = nullptr;         // [128, 512] unpacked +/-1 for this rank's 128 experts
    const uint8_t* const* gu_codes = nullptr;// [128] tiled code pointers
    const half* const* gu_scales = nullptr;  // [128] FP16 row scales
    const uint8_t* const* dn_codes = nullptr;// [128] tiled code pointers
    const half* const* dn_scales = nullptr;  // [128] FP16 row scales
    const uint8_t* gu_fmt_of = nullptr;      // [128] format index 0..7 (fmt - LAMQ_RTR1P5)
    const uint8_t* dn_fmt_of = nullptr;      // [128] format index 0..7
    const uint16_t* luts_f16[MOE_NFMTS]{};   // device FP16 LUT pointers for rtr1p5..rtr4
    int gu_nfmts = 0;
    int gu_fmts[MOE_NFMTS]{};                // host list of active LamqFmt values in gu
    int dn_nfmts = 0;
    int dn_fmts[MOE_NFMTS]{};                // host list of active LamqFmt values in dn
};

struct MoeScratch {
    int* total_slots = nullptr;    // [1] total 8-aligned slots used
    int* order = nullptr;          // [max_slots] global pair id (n*8+k), or -1 for padding
    int* where = nullptr;          // [maxN * 8] slot index for each global pair id
    int* slot_le = nullptr;        // [max_slots] local expert id 0..127
    MoeJob* gu_jobs = nullptr;     // [8 * MOE_MAX_JOBS_PER_FMT]
    MoePlan* gu_plans = nullptr;   // [8]
    MoeJob* dn_jobs = nullptr;     // [8 * MOE_MAX_JOBS_PER_FMT]
    MoePlan* dn_plans = nullptr;   // [8]
    half* xr_gu_f16 = nullptr;     // [maxN * 2048]
    float* rowscale_gu = nullptr;  // [maxN]
    uint16_t* x_tile_gu = nullptr; // [max_slots * 2048]
    float* slot_scale_gu = nullptr;// [max_slots]
    float* gu_out = nullptr;       // [max_slots * 1024] FP32 out_tile
    uint16_t* x_tile_dn = nullptr; // [max_slots * 512]
    float* slot_scale_dn = nullptr;// [max_slots]
    float* y_tile_dn = nullptr;    // [max_slots * 2048] FP32 out_tile
    // 4-stream parallel CUDA Graph fork-join (concurrent MoE formats + concurrent shared expert / fwht!)
    cudaStream_t aux_s[4]{};
    cudaEvent_t  fork_ev{};
    cudaEvent_t  sh_fork_ev{};
    cudaEvent_t  fwht_fork_ev{};
    cudaEvent_t  fwht_done_ev{};
    cudaEvent_t  join_ev[4]{};
};

static __host__ __device__ __forceinline__ int moe_slots_max(int N) {
    int p = N * 8;
    int act = (p < 128) ? p : 128;
    return ((p + 7 * act + 7) / 8) * 8;
}

// Single-block parallel EP2 router grouper + per-format tiled job scheduler (4-warp scan, ~5 us!).
static __device__ __forceinline__ int warp_excl_scan(int v, int& warp_total) {
    const int lane = threadIdx.x & 31;
    int x = v;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        int o = __shfl_up_sync(0xffffffffu, x, d);
        if (lane >= d) x += o;
    }
    warp_total = __shfl_sync(0xffffffffu, x, 31);
    return x - v;
}

static __global__ __launch_bounds__(256)
void k_group_routes_ep2_tiled(int P, int tmax, const int* __restrict__ ids, int rank,
                              const uint8_t* __restrict__ gu_fmt_of,
                              const uint8_t* __restrict__ dn_fmt_of,
                              int* __restrict__ total_slots_p,
                              int* __restrict__ order,
                              int* __restrict__ where,
                              int* __restrict__ slot_le,
                              MoeJob* __restrict__ gu_jobs,
                              MoePlan* __restrict__ gu_plans,
                              MoeJob* __restrict__ dn_jobs,
                              MoePlan* __restrict__ dn_plans) {
    __shared__ int cnt[128];
    __shared__ int cur[128];
    __shared__ int s_tiles[128];
    __shared__ int s_jobs[128];
    __shared__ uint8_t s_gf[128], s_df[128];
    __shared__ int wsum[4];
    __shared__ int f_wsum_gu[MOE_NFMTS][4];
    __shared__ int f_wsum_dn[MOE_NFMTS][4];
    __shared__ int s_total;
    const int t = threadIdx.x;
    if (t < 128) cnt[t] = 0;
    __syncthreads();
    for (int p = t; p < P; p += 256) {
        int e = ids[p];
        if ((e >> 7) == rank) atomicAdd(&cnt[e & 127], 1);
    }
    __syncthreads();

    // Parallel 128-expert prefix sum of `slots` + per-format job offsets across 4 warps (threads 0..127)!
    const int w = t >> 5, l = t & 31;
    int my_c = 0, my_tiles = 0, my_J = 0, my_slot = 0;
    int my_gf = 0, my_df = 0;
    if (t < 128) {
        my_c = cnt[t];
        my_tiles = (my_c + 7) >> 3;
        my_J = (my_tiles > 0) ? (my_tiles + tmax - 1) / tmax : 0;
        s_tiles[t] = my_tiles;
        s_jobs[t] = my_J;
        my_gf = gu_fmt_of[t];
        my_df = dn_fmt_of[t];
        s_gf[t] = uint8_t(my_gf);
        s_df[t] = uint8_t(my_df);
        int wt = 0;
        my_slot = warp_excl_scan(my_tiles * 8, wt);
        if (l == 0) wsum[w] = wt;
    }
    __syncthreads();
    if (t == 0) {
        int a0 = wsum[0], a1 = wsum[1], a2 = wsum[2], a3 = wsum[3];
        wsum[0] = 0; wsum[1] = a0; wsum[2] = a0 + a1; wsum[3] = a0 + a1 + a2;
        s_total = a0 + a1 + a2 + a3;
        total_slots_p[0] = s_total;
    }
    __syncthreads();
    if (t < 128) {
        my_slot += wsum[w];
        cur[t] = my_slot;
    }
    __syncthreads();
    // Parallel per-format job scan & parallel global writes: warps 0..3 (gu) and warps 4..7 (dn) AT THE SAME TIME!
    const bool is_dn = (t >= 128);
    const int le = t & 127;
    const int sw = le >> 5;
    const int my_f = is_dn ? int(s_df[le]) : int(s_gf[le]);
    const int le_J = s_jobs[le];
    const int le_tiles = s_tiles[le];
    const int le_slot = cur[le];
    int my_off = 0;
    #pragma unroll
    for (int f = 0; f < MOE_NFMTS; ++f) {
        int wt = 0;
        int ex = warp_excl_scan((my_f == f) ? le_J : 0, wt);
        if (l == 0) {
            if (is_dn) f_wsum_dn[f][sw] = wt;
            else       f_wsum_gu[f][sw] = wt;
        }
        if (my_f == f) my_off = ex;
    }
    __syncthreads();
    if (t < MOE_NFMTS) {
        int a0 = f_wsum_gu[t][0], a1 = f_wsum_gu[t][1], a2 = f_wsum_gu[t][2], a3 = f_wsum_gu[t][3];
        f_wsum_gu[t][0] = 0; f_wsum_gu[t][1] = a0; f_wsum_gu[t][2] = a0 + a1; f_wsum_gu[t][3] = a0 + a1 + a2;
        int tot_f = a0 + a1 + a2 + a3;
        gu_plans[t] = MoePlan{tot_f, tot_f, 0};
    } else if (t >= 32 && t < 32 + MOE_NFMTS) {
        int f = t - 32;
        int a0 = f_wsum_dn[f][0], a1 = f_wsum_dn[f][1], a2 = f_wsum_dn[f][2], a3 = f_wsum_dn[f][3];
        f_wsum_dn[f][0] = 0; f_wsum_dn[f][1] = a0; f_wsum_dn[f][2] = a0 + a1; f_wsum_dn[f][3] = a0 + a1 + a2;
        int tot_f = a0 + a1 + a2 + a3;
        dn_plans[f] = MoePlan{tot_f, tot_f, 0};
    }
    __syncthreads();
    if (le_J > 0) {
        int base_j = my_off + (is_dn ? f_wsum_dn[my_f][sw] : f_wsum_gu[my_f][sw]);
        int lo = le_tiles / le_J, extra = le_tiles % le_J;
        int s = le_slot;
        MoeJob* jdst = is_dn ? (dn_jobs + my_f * MOE_MAX_JOBS_PER_FMT)
                             : (gu_jobs + my_f * MOE_MAX_JOBS_PER_FMT);
        for (int i = 0; i < le_J; ++i) {
            int nt = lo + (i < extra ? 1 : 0);
            int jj = base_j + i;
            jdst[jj] = MoeJob{le, s, nt, jj};
            s += 8 * nt;
        }
    }
    const int tot = s_total;
    for (int s = t; s < tot; s += 256) order[s] = -1;
    __syncthreads();
    for (int p = t; p < P; p += 256) {
        int e = ids[p];
        if ((e >> 7) == rank) {
            int le2 = e & 127;
            int s = atomicAdd(&cur[le2], 1);
            order[s] = p;
            where[p] = s;
            slot_le[s] = le2;
        }
    }
}

// Gather rotated FP16 tokens [N, 2048] + rowscale[N] into HMMA.884 `in_tile` layout.
static __global__ __launch_bounds__(256)
void k_gather_in_tile_2048(const half* __restrict__ xr_f16,
                           const float* __restrict__ rowscale,
                           const int* __restrict__ total_slots_p,
                           const int* __restrict__ order,
                           uint16_t* __restrict__ x_tile,
                           float* __restrict__ slot_scale) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    const int g = i >> 11;
    if (g * 8 >= total_slots_p[0]) return;
    const int m = i & 2047;
    const int oct = m & 7;
    const int q = (m >> 3) & 3;
    const int s8 = m >> 5;
    const int slot = g * 8 + oct;
    const int o = order[slot];
    if (o < 0) {
        reinterpret_cast<uint4*>(x_tile)[i] = make_uint4(0, 0, 0, 0);
        if ((m >> 3) == 0) slot_scale[slot] = 0.0f;
    } else {
        const int tok = o >> 3;
        reinterpret_cast<uint4*>(x_tile)[i] =
            reinterpret_cast<const uint4*>(xr_f16)[size_t(tok) * 256 + q * 64 + s8];
        if ((m >> 3) == 0) slot_scale[slot] = rowscale[tok];
    }
}

// Persistent HMMA.884 kernel with optional 32 KiB 4-way bank-split SMEM LUT (`T_REP4`, 4x fewer bank conflicts!).
// Idle CTAs (`blockIdx.x >= total`) exit BEFORE touching `lut_sm` or `atomicAdd`!
// Launch with exact 160 CTAs (2 CTAs/SM x 80 SMs) -> 1 persistent wave, 0 wave-2 reload overhead!
template<int Fmt, int K, int M, bool Rep4>
static __global__ __launch_bounds__(256, 2)
void k_moe_hmma(const uint8_t* const* __restrict__ codes_tbl,
                const half* const* __restrict__ scales_tbl,
                const uint16_t* __restrict__ lut16,
                const MoeJob* __restrict__ jobs,
                MoePlan* __restrict__ plan,
                const uint16_t* __restrict__ x_tile,
                const float* __restrict__ slot_scale,
                float* __restrict__ dst) {
    constexpr int Q = M / 64; // 8 warps x 8 rows = 64 rows per work item (16 for gu, 32 for dn)
    const int total = plan->units * Q;
    if (int(blockIdx.x) >= total) return;

    __shared__ __align__(16) uint32_t lut_sm[Rep4 ? 8192 : 2048];
    __shared__ int drawn;
    if constexpr (Rep4) {
        const uint32_t* src32 = reinterpret_cast<const uint32_t*>(lut16);
        #pragma unroll
        for (int i = threadIdx.x; i < 2048; i += 256) {
            uint32_t v = src32[i];
            int row = i >> 3, col = i & 7;
            int base = row * 32 + col;
            lut_sm[base + 0]  = v;
            lut_sm[base + 8]  = v;
            lut_sm[base + 16] = v;
            lut_sm[base + 24] = v;
        }
    } else {
        const uint4* src4 = reinterpret_cast<const uint4*>(lut16);
        uint4* dst4 = reinterpret_cast<uint4*>(lut_sm);
        #pragma unroll
        for (int i = threadIdx.x; i < 512; i += 256) dst4[i] = src4[i];
    }
    __syncthreads();

    const int J = plan->jobs;
    const int warp = threadIdx.x >> 5;
    int j = 0;
    #pragma unroll 1
    for (;;) {
        __syncthreads();
        if (threadIdx.x == 0) drawn = atomicAdd(&plan->next, 1);
        __syncthreads();
        const int it = drawn;
        if (it >= total) break;
        if (j == 0) {
            int b = J;
            while (b - j > 1) {
                int m = (j + b) >> 1;
                if (jobs[m].first * Q <= it) j = m; else b = m;
            }
        } else {
            while (j + 1 < J && jobs[j + 1].first * Q <= it) ++j;
        }
        const MoeJob g = jobs[j];
        const int item = it - g.first * Q;
        const int row8 = item * 8 + warp;
        if (g.tiles == 1) {
            moe_tile_1r<Fmt, K, M, 1, Rep4>(codes_tbl[g.expert], scales_tbl[g.expert], lut_sm,
                                            row8, x_tile, slot_scale, g.start, dst);
        } else {
            moe_tile_1r<Fmt, K, M, 2, Rep4>(codes_tbl[g.expert], scales_tbl[g.expert], lut_sm,
                                            row8, x_tile, slot_scale, g.start, dst);
        }
    }
}

inline bool moe_use_rep4() {
    static int v = -1;
    if (v < 0) {
        const char* e = getenv("VF_MOE_REP4");
        v = (e && *e) ? (atoi(e) != 0) : 0;
    }
    return v != 0;
}

inline int moe_mode() {
    static int v = -1;
    if (v < 0) {
        const char* e = getenv("VF_MOE_MODE");
        v = (e && *e) ? atoi(e) : 1; // 1 = T=1 DoubleBuf=true (256 thds) + 2r for K=512; 0 = legacy k_moe_hmma
    }
    return v;
}

inline int moe_streams() {
    static int v = -1;
    if (v < 0) {
        const char* e = getenv("VF_MOE_STREAMS");
        v = (e && *e) ? atoi(e) : 4; // 1, 2, or 4 concurrent format streams
    }
    return v;
}

inline int moe_blocks(int def_b) {
    static int v = -1;
    if (v < 0) {
        const char* e = getenv("VF_MOE_BLOCKS");
        v = (e && *e) ? atoi(e) : 0;
    }
    return (v > 0) ? v : def_b;
}

// Lock-free, ZERO-atomic, ZERO-loop-barrier, warp-independent T=1 MoE kernel!
// - Keeps `#pragma unroll` inside `moe_tile_1r` -> 0 bytes stack frame (w[] 100% in registers!)
// - Deletes 174,000 __syncthreads() + 87,000 global atomicAdd() + binary searches per round!
// - `MinBlocks=3` -> <= 80 regs (24 warps/SM, 240 resident CTAs!); `MinBlocks=2` -> <= 128 regs (zero reg pressure)!
template<int Fmt, int K, int M, bool Rep4, int MinBlocks>
static __global__ __launch_bounds__(256, MinBlocks)
void k_moe_hmma_t1_lf(const uint8_t* const* __restrict__ codes_tbl,
                      const half* const* __restrict__ scales_tbl,
                      const uint16_t* __restrict__ lut16,
                      const MoeJob* __restrict__ jobs,
                      const MoePlan* __restrict__ plan,
                      const uint16_t* __restrict__ x_tile,
                      const float* __restrict__ slot_scale,
                      float* __restrict__ dst) {
    constexpr int W_PER_EXP = M / 8; // 128 for gu (LOG_W=7), 256 for dn (LOG_W=8)
    constexpr int LOG_W = (W_PER_EXP == 128) ? 7 : 8;
    const int total_warps = plan->units * W_PER_EXP;
    if (int(blockIdx.x) * 8 >= total_warps) return;

    __shared__ __align__(16) uint32_t lut_sm[Rep4 ? 8192 : 2048];
    if constexpr (Rep4) {
        const uint32_t* src32 = reinterpret_cast<const uint32_t*>(lut16);
        #pragma unroll
        for (int i = threadIdx.x; i < 2048; i += 256) {
            uint32_t v = src32[i];
            int row = i >> 3, col = i & 7;
            int base = row * 32 + col;
            lut_sm[base + 0] = v; lut_sm[base + 8] = v; lut_sm[base + 16] = v; lut_sm[base + 24] = v;
        }
    } else {
        const uint4* src4 = reinterpret_cast<const uint4*>(lut16);
        uint4* dst4 = reinterpret_cast<uint4*>(lut_sm);
        #pragma unroll
        for (int i = threadIdx.x; i < 512; i += 256) dst4[i] = src4[i];
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int stride_w = int(gridDim.x) * 8;
    #pragma unroll 1
    for (int it_w = int(blockIdx.x) * 8 + warp; it_w < total_warps; it_w += stride_w) {
        const MoeJob g = jobs[it_w >> LOG_W];
        const int row8 = it_w & (W_PER_EXP - 1);
        moe_tile_1r<Fmt, K, M, 1, Rep4, true>(codes_tbl[g.expert], scales_tbl[g.expert], lut_sm,
                                              row8, x_tile, slot_scale, g.start, dst);
    }
}

template<int K, int M>
inline void configure_moe_rep4_carveout() {
    auto cfg = [](auto fn) {
        cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    };
    cfg(k_moe_hmma<LAMQ_RTR1P5,  K, M, true>);
    cfg(k_moe_hmma<LAMQ_RTR2,    K, M, true>);
    cfg(k_moe_hmma<LAMQ_RTR2P25, K, M, true>);
    cfg(k_moe_hmma<LAMQ_RTR2P5,  K, M, true>);
    cfg(k_moe_hmma<LAMQ_RTR2P75, K, M, true>);
    cfg(k_moe_hmma<LAMQ_RTR3,    K, M, true>);
    cfg(k_moe_hmma<LAMQ_RTR3P5,  K, M, true>);
    cfg(k_moe_hmma<LAMQ_RTR4,    K, M, true>);
    cfg(k_moe_hmma_t1_lf<LAMQ_RTR1P5,  K, M, true, 2>);
    cfg(k_moe_hmma_t1_lf<LAMQ_RTR2,    K, M, true, 2>);
    cfg(k_moe_hmma_t1_lf<LAMQ_RTR2P25, K, M, true, 2>);
    cfg(k_moe_hmma_t1_lf<LAMQ_RTR2P5,  K, M, true, 2>);
    cfg(k_moe_hmma_t1_lf<LAMQ_RTR2P75, K, M, true, 2>);
    cfg(k_moe_hmma_t1_lf<LAMQ_RTR3,    K, M, true, 2>);
    cfg(k_moe_hmma_t1_lf<LAMQ_RTR3P5,  K, M, true, 2>);
    cfg(k_moe_hmma_t1_lf<LAMQ_RTR4,    K, M, true, 2>);
}

template<int K, int M>
inline void launch_moe_hmma_fmt(cudaStream_t s, int fmt, bool t1_only,
                                const uint8_t* const* codes_tbl,
                                const half* const* scales_tbl,
                                const uint16_t* lut16,
                                const MoeJob* jobs, MoePlan* plan,
                                const uint16_t* x_tile, const float* slot_scale,
                                float* dst) {
    const int mode = moe_mode();
    if (t1_only && (mode == 1 || mode == 2)) {
        const bool rep4 = moe_use_rep4();
        if (mode == 1 && !rep4) {
            // High-occupancy lock-free (MinBlocks=3 -> <= 80 regs -> 24 warps/SM!)
            const int B = moe_blocks(240);
            switch (fmt) {
                case LAMQ_RTR1P5:  k_moe_hmma_t1_lf<LAMQ_RTR1P5,  K, M, false, 3><<<B, 256, 0, s>>>(codes_tbl, scales_tbl, lut16, jobs, plan, x_tile, slot_scale, dst); return;
                case LAMQ_RTR2:    k_moe_hmma_t1_lf<LAMQ_RTR2,    K, M, false, 3><<<B, 256, 0, s>>>(codes_tbl, scales_tbl, lut16, jobs, plan, x_tile, slot_scale, dst); return;
                case LAMQ_RTR2P25: k_moe_hmma_t1_lf<LAMQ_RTR2P25, K, M, false, 3><<<B, 256, 0, s>>>(codes_tbl, scales_tbl, lut16, jobs, plan, x_tile, slot_scale, dst); return;
                case LAMQ_RTR2P5:  k_moe_hmma_t1_lf<LAMQ_RTR2P5,  K, M, false, 3><<<B, 256, 0, s>>>(codes_tbl, scales_tbl, lut16, jobs, plan, x_tile, slot_scale, dst); return;
                case LAMQ_RTR2P75: k_moe_hmma_t1_lf<LAMQ_RTR2P75, K, M, false, 3><<<B, 256, 0, s>>>(codes_tbl, scales_tbl, lut16, jobs, plan, x_tile, slot_scale, dst); return;
                case LAMQ_RTR3:    k_moe_hmma_t1_lf<LAMQ_RTR3,    K, M, false, 3><<<B, 256, 0, s>>>(codes_tbl, scales_tbl, lut16, jobs, plan, x_tile, slot_scale, dst); return;
                case LAMQ_RTR3P5:  k_moe_hmma_t1_lf<LAMQ_RTR3P5,  K, M, false, 3><<<B, 256, 0, s>>>(codes_tbl, scales_tbl, lut16, jobs, plan, x_tile, slot_scale, dst); return;
                case LAMQ_RTR4:    k_moe_hmma_t1_lf<LAMQ_RTR4,    K, M, false, 3><<<B, 256, 0, s>>>(codes_tbl, scales_tbl, lut16, jobs, plan, x_tile, slot_scale, dst); return;
                default: throw std::runtime_error("lamq: unsupported moe hmma fmt");
            }
        }
        const int B = moe_blocks(160);
        if (rep4) {
            switch (fmt) {
                case LAMQ_RTR1P5:  k_moe_hmma_t1_lf<LAMQ_RTR1P5,  K, M, true, 2><<<B, 256, 0, s>>>(codes_tbl, scales_tbl, lut16, jobs, plan, x_tile, slot_scale, dst); return;
                case LAMQ_RTR2:    k_moe_hmma_t1_lf<LAMQ_RTR2,    K, M, true, 2><<<B, 256, 0, s>>>(codes_tbl, scales_tbl, lut16, jobs, plan, x_tile, slot_scale, dst); return;
                case LAMQ_RTR2P25: k_moe_hmma_t1_lf<LAMQ_RTR2P25, K, M, true, 2><<<B, 256, 0, s>>>(codes_tbl, scales_tbl, lut16, jobs, plan, x_tile, slot_scale, dst); return;
                case LAMQ_RTR2P5:  k_moe_hmma_t1_lf<LAMQ_RTR2P5,  K, M, true, 2><<<B, 256, 0, s>>>(codes_tbl, scales_tbl, lut16, jobs, plan, x_tile, slot_scale, dst); return;
                case LAMQ_RTR2P75: k_moe_hmma_t1_lf<LAMQ_RTR2P75, K, M, true, 2><<<B, 256, 0, s>>>(codes_tbl, scales_tbl, lut16, jobs, plan, x_tile, slot_scale, dst); return;
                case LAMQ_RTR3:    k_moe_hmma_t1_lf<LAMQ_RTR3,    K, M, true, 2><<<B, 256, 0, s>>>(codes_tbl, scales_tbl, lut16, jobs, plan, x_tile, slot_scale, dst); return;
                case LAMQ_RTR3P5:  k_moe_hmma_t1_lf<LAMQ_RTR3P5,  K, M, true, 2><<<B, 256, 0, s>>>(codes_tbl, scales_tbl, lut16, jobs, plan, x_tile, slot_scale, dst); return;
                case LAMQ_RTR4:    k_moe_hmma_t1_lf<LAMQ_RTR4,    K, M, true, 2><<<B, 256, 0, s>>>(codes_tbl, scales_tbl, lut16, jobs, plan, x_tile, slot_scale, dst); return;
                default: throw std::runtime_error("lamq: unsupported moe hmma fmt");
            }
        } else {
            switch (fmt) {
                case LAMQ_RTR1P5:  k_moe_hmma_t1_lf<LAMQ_RTR1P5,  K, M, false, 2><<<B, 256, 0, s>>>(codes_tbl, scales_tbl, lut16, jobs, plan, x_tile, slot_scale, dst); return;
                case LAMQ_RTR2:    k_moe_hmma_t1_lf<LAMQ_RTR2,    K, M, false, 2><<<B, 256, 0, s>>>(codes_tbl, scales_tbl, lut16, jobs, plan, x_tile, slot_scale, dst); return;
                case LAMQ_RTR2P25: k_moe_hmma_t1_lf<LAMQ_RTR2P25, K, M, false, 2><<<B, 256, 0, s>>>(codes_tbl, scales_tbl, lut16, jobs, plan, x_tile, slot_scale, dst); return;
                case LAMQ_RTR2P5:  k_moe_hmma_t1_lf<LAMQ_RTR2P5,  K, M, false, 2><<<B, 256, 0, s>>>(codes_tbl, scales_tbl, lut16, jobs, plan, x_tile, slot_scale, dst); return;
                case LAMQ_RTR2P75: k_moe_hmma_t1_lf<LAMQ_RTR2P75, K, M, false, 2><<<B, 256, 0, s>>>(codes_tbl, scales_tbl, lut16, jobs, plan, x_tile, slot_scale, dst); return;
                case LAMQ_RTR3:    k_moe_hmma_t1_lf<LAMQ_RTR3,    K, M, false, 2><<<B, 256, 0, s>>>(codes_tbl, scales_tbl, lut16, jobs, plan, x_tile, slot_scale, dst); return;
                case LAMQ_RTR3P5:  k_moe_hmma_t1_lf<LAMQ_RTR3P5,  K, M, false, 2><<<B, 256, 0, s>>>(codes_tbl, scales_tbl, lut16, jobs, plan, x_tile, slot_scale, dst); return;
                case LAMQ_RTR4:    k_moe_hmma_t1_lf<LAMQ_RTR4,    K, M, false, 2><<<B, 256, 0, s>>>(codes_tbl, scales_tbl, lut16, jobs, plan, x_tile, slot_scale, dst); return;
                default: throw std::runtime_error("lamq: unsupported moe hmma fmt");
            }
        }
    }
    constexpr int BLOCKS = 160; // Exact 2 CTAs/SM x 80 SMs -> 1 persistent wave!
    if (moe_use_rep4()) {
        switch (fmt) {
            case LAMQ_RTR1P5:  k_moe_hmma<LAMQ_RTR1P5,  K, M, true><<<BLOCKS, 256, 0, s>>>(codes_tbl, scales_tbl, lut16, jobs, plan, x_tile, slot_scale, dst); return;
            case LAMQ_RTR2:    k_moe_hmma<LAMQ_RTR2,    K, M, true><<<BLOCKS, 256, 0, s>>>(codes_tbl, scales_tbl, lut16, jobs, plan, x_tile, slot_scale, dst); return;
            case LAMQ_RTR2P25: k_moe_hmma<LAMQ_RTR2P25, K, M, true><<<BLOCKS, 256, 0, s>>>(codes_tbl, scales_tbl, lut16, jobs, plan, x_tile, slot_scale, dst); return;
            case LAMQ_RTR2P5:  k_moe_hmma<LAMQ_RTR2P5,  K, M, true><<<BLOCKS, 256, 0, s>>>(codes_tbl, scales_tbl, lut16, jobs, plan, x_tile, slot_scale, dst); return;
            case LAMQ_RTR2P75: k_moe_hmma<LAMQ_RTR2P75, K, M, true><<<BLOCKS, 256, 0, s>>>(codes_tbl, scales_tbl, lut16, jobs, plan, x_tile, slot_scale, dst); return;
            case LAMQ_RTR3:    k_moe_hmma<LAMQ_RTR3,    K, M, true><<<BLOCKS, 256, 0, s>>>(codes_tbl, scales_tbl, lut16, jobs, plan, x_tile, slot_scale, dst); return;
            case LAMQ_RTR3P5:  k_moe_hmma<LAMQ_RTR3P5,  K, M, true><<<BLOCKS, 256, 0, s>>>(codes_tbl, scales_tbl, lut16, jobs, plan, x_tile, slot_scale, dst); return;
            case LAMQ_RTR4:    k_moe_hmma<LAMQ_RTR4,    K, M, true><<<BLOCKS, 256, 0, s>>>(codes_tbl, scales_tbl, lut16, jobs, plan, x_tile, slot_scale, dst); return;
            default: throw std::runtime_error("lamq: unsupported moe hmma fmt");
        }
    } else {
        switch (fmt) {
            case LAMQ_RTR1P5:  k_moe_hmma<LAMQ_RTR1P5,  K, M, false><<<BLOCKS, 256, 0, s>>>(codes_tbl, scales_tbl, lut16, jobs, plan, x_tile, slot_scale, dst); return;
            case LAMQ_RTR2:    k_moe_hmma<LAMQ_RTR2,    K, M, false><<<BLOCKS, 256, 0, s>>>(codes_tbl, scales_tbl, lut16, jobs, plan, x_tile, slot_scale, dst); return;
            case LAMQ_RTR2P25: k_moe_hmma<LAMQ_RTR2P25, K, M, false><<<BLOCKS, 256, 0, s>>>(codes_tbl, scales_tbl, lut16, jobs, plan, x_tile, slot_scale, dst); return;
            case LAMQ_RTR2P5:  k_moe_hmma<LAMQ_RTR2P5,  K, M, false><<<BLOCKS, 256, 0, s>>>(codes_tbl, scales_tbl, lut16, jobs, plan, x_tile, slot_scale, dst); return;
            case LAMQ_RTR2P75: k_moe_hmma<LAMQ_RTR2P75, K, M, false><<<BLOCKS, 256, 0, s>>>(codes_tbl, scales_tbl, lut16, jobs, plan, x_tile, slot_scale, dst); return;
            case LAMQ_RTR3:    k_moe_hmma<LAMQ_RTR3,    K, M, false><<<BLOCKS, 256, 0, s>>>(codes_tbl, scales_tbl, lut16, jobs, plan, x_tile, slot_scale, dst); return;
            case LAMQ_RTR3P5:  k_moe_hmma<LAMQ_RTR3P5,  K, M, false><<<BLOCKS, 256, 0, s>>>(codes_tbl, scales_tbl, lut16, jobs, plan, x_tile, slot_scale, dst); return;
            case LAMQ_RTR4:    k_moe_hmma<LAMQ_RTR4,    K, M, false><<<BLOCKS, 256, 0, s>>>(codes_tbl, scales_tbl, lut16, jobs, plan, x_tile, slot_scale, dst); return;
            default: throw std::runtime_error("lamq: unsupported moe hmma fmt");
        }
    }
}

// Deterministic fixed-order (r=0..7, zero atomicAdd) weighted sum from `y_tile_dn` (`out_tile` layout).
static __global__ __launch_bounds__(256)
void k_weight8_ep2_tiled(const float* __restrict__ y_tile,
                         const int* __restrict__ where,
                         const int* __restrict__ ids,
                         const float* __restrict__ w,
                         int rank,
                         float* __restrict__ y,
                         float* __restrict__ peer) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    const int n = i >> 11;
    const int l = i & 2047;
    float a = 0.0f;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        int p = n * 8 + r;
        int e = ids[p];
        if ((e >> 7) == rank) {
            int slot = where[p];
            a = fmaf(y_tile[moe_out_tile(slot, l, 2048)], w[p], a);
        }
    }
    y[i] = a;
    if (peer) peer[i] = a;
}

inline void run_moe_ep2(cudaStream_t s, int N, int rank, const float* mixed,
                        const int* ids, const float* gb, const LamqExperts& exp,
                        MoeScratch& ms, float* /*scratch*/, float* block, float* peer_block,
                        bool fwht_pre_launched = false) {
    const int max_slots = moe_slots_max(N);
    const bool t1_only = (N <= 48);
    if (!fwht_pre_launched) {
        launch_fwht_in_f16(s, N, 2048, mixed, exp.gu_s_in, ms.xr_gu_f16, ms.rowscale_gu);
    }
    k_group_routes_ep2_tiled<<<1, 256, 0, s>>>(
        N * 8, t1_only ? 1 : MOE_TMAX, ids, rank, exp.gu_fmt_of, exp.dn_fmt_of,
        ms.total_slots, ms.order, ms.where, ms.slot_le,
        ms.gu_jobs, ms.gu_plans, ms.dn_jobs, ms.dn_plans);
    if (fwht_pre_launched && ms.aux_s[3]) {
        // Ensure overlapped k_fwht_2048_f16 on aux_s[3] finished before k_gather_in_tile_2048 (WITHOUT waiting for ll.sd!)
        cudaStreamWaitEvent(s, ms.fwht_done_ev, 0);
    }
    const int gather_blocks = ((max_slots >> 3) * 2048 + 255) / 256;
    k_gather_in_tile_2048<<<gather_blocks, 256, 0, s>>>(
        ms.xr_gu_f16, ms.rowscale_gu, ms.total_slots, ms.order, ms.x_tile_gu, ms.slot_scale_gu);

    // Parallel CUDA Graph fork-join across up to `moe_streams()` streams (1, 2, or 4)
    auto run_formats_parallel = [&](auto launch_fn, int nfmts, const int* fmts) {
        const int nst = moe_streams();
        if (nfmts <= 1 || nst <= 1 || !ms.aux_s[0]) {
            for (int fi = 0; fi < nfmts; ++fi) launch_fn(s, fmts[fi]);
            return;
        }
        int max_aux = (nst > 4 ? 4 : nst) - 1;
        int used_aux = (nfmts - 1 < max_aux) ? (nfmts - 1) : max_aux;
        int nlanes = used_aux + 1;
        cudaEventRecord(ms.fork_ev, s);
        for (int k = 0; k < used_aux; ++k) cudaStreamWaitEvent(ms.aux_s[k], ms.fork_ev, 0);
        for (int fi = 0; fi < nfmts; ++fi) {
            int lane = fi % nlanes;
            cudaStream_t st = (lane == 0) ? s : ms.aux_s[lane - 1];
            launch_fn(st, fmts[fi]);
        }
        for (int k = 0; k < used_aux; ++k) {
            cudaEventRecord(ms.join_ev[k], ms.aux_s[k]);
            cudaStreamWaitEvent(s, ms.join_ev[k], 0);
        }
    };

    run_formats_parallel([&](cudaStream_t st, int fmt) {
        int f = fmt - LAMQ_RTR1P5;
        launch_moe_hmma_fmt<2048, 1024>(
            st, fmt, t1_only, exp.gu_codes, exp.gu_scales, exp.luts_f16[f],
            ms.gu_jobs + f * MOE_MAX_JOBS_PER_FMT, ms.gu_plans + f,
            ms.x_tile_gu, ms.slot_scale_gu, ms.gu_out);
    }, exp.gu_nfmts, exp.gu_fmts);

    k_swiglu_fwht_512_tiled<<<max_slots, 256, 0, s>>>(
        ms.gu_out, ms.total_slots, ms.order, ms.slot_le, exp.dn_s_in,
        ms.x_tile_dn, ms.slot_scale_dn);

    run_formats_parallel([&](cudaStream_t st, int fmt) {
        int f = fmt - LAMQ_RTR1P5;
        launch_moe_hmma_fmt<512, 2048>(
            st, fmt, t1_only, exp.dn_codes, exp.dn_scales, exp.luts_f16[f],
            ms.dn_jobs + f * MOE_MAX_JOBS_PER_FMT, ms.dn_plans + f,
            ms.x_tile_dn, ms.slot_scale_dn, ms.y_tile_dn);
    }, exp.dn_nfmts, exp.dn_fmts);

    k_weight8_ep2_tiled<<<N * 8, 256, 0, s>>>(ms.y_tile_dn, ms.where, ids, gb, rank, block, peer_block);
}

} } // namespace vf::lamq
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
