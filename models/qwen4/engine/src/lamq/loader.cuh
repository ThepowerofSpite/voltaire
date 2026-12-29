#pragma once
// TP2 + EP2 weight loader for LookAtMyQuant `qwen4-packed-1` (+ companion `qwen4-mtp-1`).
// - Unpacks ALL dense linears (M>=64, excluding exact FP32 router) ONCE at load time on GPU
//   into exact unrotated row-scaled FP16 (`W_orig = (H_K W_rot / sqrt(K)) * s_in`) ->
//   ZERO runtime dense FWHT, ZERO dense LUT/decode, 8x tighter precision than BF16!
// - Keeps EP2 (128 experts/rank) compressed in warp-contiguous periodic Row Trellis (`rtr1p5..rtr4`),
//   parallelized with OpenMP for fast startup (~5s).
// - Builds exact 4-bit Walsh Cauchy-Schwarz screen (`121 MiB`) for TP2 50/50 bucket-split LM Head.
#include "expert.cuh"
#include "screen_head.cuh"
#include "safetensors.hpp"
#include "../hc/hc.cuh"
#include <cstdio>
#include <cstdlib>
#include <algorithm>

namespace vf { namespace lamq {

struct LamqHC {
    const float* norm = nullptr; // [8192] F32 (+1.0f already folded)
    LamqMat down{};              // [264, 8192] FP16_U (down[256] + inject[4] + pad[4]) or [256, 8192] if no inject
    LamqMat up{};                // [8192, 256] FP16_U
};

struct LamqPLE {
    LamqMat key{};               // [8192, 2048] FP16_U
    LamqMat value{};             // [2048, 2048] FP16_U
    vfhc::PLE hc_ple{};          // norms (F32 +1.0f) + conv1d (BF16 [8192, 1, 4], type=30)
};

struct LamqEH {
    const float* enorm = nullptr; // [2048] F32 (+1.0f)
    const float* hnorm = nullptr; // [8192] F32 (+1.0f)
    LamqMat proj{};               // [2048, 4096] FP16_U = [fc_embedding | fc_hidden]
};

struct LamqLayer {
    bool linear = false;
    LamqHC attn_hc{}, ffn_hc{};
    // GDN (linear=true): fused gdn_qkvz [6144, 2048] + gdn_ba [32, 2048] FP16_U
    LamqMat gdn_qkvz{}; // [6144, 2048] FP16_U = [qkv(4096) | z(2048)]
    LamqMat gdn_ba{};   // [32, 2048] FP16_U
    const float* gdn_conv = nullptr; // [4096, 4] F32
    const float* gdn_a = nullptr;    // [16] F32 = -exp(A_log)
    const float* gdn_bias = nullptr; // [16] F32 = dt_bias
    const float* gdn_norm = nullptr; // [128] F32 RAW (NO +1.0f!)
    // QSA (linear=false): fused qsa_all [5248, 2048] FP16_U = [q(4096)|k(256)|v(256)|iq(512)|ik(128)]
    LamqMat qsa_all{};  // [5248, 2048] FP16_U
    // Shared output projection (row-sharded: 1024 rows/rank, K=4096)
    LamqMat out{};      // [1024, 4096] FP16_U
    // Fused MLP input projection: [sg(512)|su(512)|router(256)|route_s(1)|pad(7)] = [1288, 2048] FP16_U
    LamqMat mlp_fused{};// [1288, 2048] FP16_U
    LamqMat sd{};       // [2048, 512] FP16_U
    LamqExperts exp{};  // EP2: 128 local experts (compressed periodic Row Trellis)
};

// Group-2048 MTP hidden norm matching Qwen4NativeMTPCUDA (mtp.py:130).
static __global__ __launch_bounds__(512)
void k_ehnorm_group2048(const float* __restrict__ old, const float* __restrict__ gain, float* __restrict__ cat) {
    __shared__ float sum[16];
    const int row = blockIdx.x;
    const int n = row >> 2, s = row & 3, t = threadIdx.x;
    float4 v = reinterpret_cast<const float4*>(old)[row * 512 + t];
    float sq = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    float inv = rsqrtf(vfhc::detail::reduce<512>(sq, sum) * (1.0f / 2048.0f) + 1.e-6f);
    float4 g = reinterpret_cast<const float4*>(gain)[s * 512 + t];
    float4 out = make_float4((v.x * inv) * g.x, (v.y * inv) * g.y, (v.z * inv) * g.z, (v.w * inv) * g.w);
    reinterpret_cast<float4*>(cat)[(n * 4 + s) * 1024 + 512 + t] = out;
}

static __global__ void k_apply_parts_concat(const float* __restrict__ p0,
                                            const float* __restrict__ p1,
                                            const float* __restrict__ coeff,
                                            float* __restrict__ r) {
    const int j = blockIdx.x * 256 + threadIdx.x;
    const int b = j >> 11;
    const int k = j & 2047;
    const float v = (k < 1024) ? p0[size_t(b) * 1024 + k] : p1[size_t(b) * 1024 + (k - 1024)];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int m = (b * 4 + i) * 2048 + k;
        r[m] = fmaf(coeff[b * 4 + i], v, r[m]);
    }
}

// Fused HC kernels writing FP16 directly to `dsc.x_fp16` (deletes ~250 k_f32_to_f16_plain launches/round!).
static __device__ __forceinline__ uint2 pack_f4_to_u2(float4 v) {
    uint16_t h0 = __half_as_ushort(__float2half_rn(v.x));
    uint16_t h1 = __half_as_ushort(__float2half_rn(v.y));
    uint16_t h2 = __half_as_ushort(__float2half_rn(v.z));
    uint16_t h3 = __half_as_ushort(__float2half_rn(v.w));
    return make_uint2(uint32_t(h0) | (uint32_t(h1) << 16), uint32_t(h2) | (uint32_t(h3) << 16));
}

static __global__ __launch_bounds__(512)
void k_hc_norm_f16(const float* __restrict__ x, const float* __restrict__ gain,
                   float* __restrict__ z, half* __restrict__ z16) {
    __shared__ float sum[16];
    int i = blockIdx.x * 512 + threadIdx.x;
    float4 v = reinterpret_cast<const float4*>(x)[i];
    float scale = rsqrtf(vfhc::detail::reduce<512>(vfhc::detail::sq(v), sum) * (1.f / 2048.f) + 1.e-6f);
    float4 o = vfhc::detail::apply(v, reinterpret_cast<const float4*>(gain)[i & 2047], scale);
    reinterpret_cast<float4*>(z)[i] = o;
    reinterpret_cast<uint2*>(z16)[i] = pack_f4_to_u2(o);
}

template<bool WithInject, int Pitch>
static __global__ __launch_bounds__(256)
void k_hc_lower_f16(const float* __restrict__ lo, half* __restrict__ h16, float* __restrict__ coeff) {
    int n = blockIdx.x, t = threadIdx.x;
    const float* row = lo + size_t(n) * Pitch;
    h16[size_t(n) * 256 + t] = __float2half_rn(vfhc::detail::silu(0.25f * row[t]));
    if constexpr (WithInject) {
        if (t < 4) coeff[4 * n + t] = 2.0f * vfhc::detail::sigmoid(0.25f * row[256 + t]);
    }
}

static __global__ __launch_bounds__(128)
void k_hc_collapse_f16(const float* __restrict__ z, const float* __restrict__ gates,
                       float* __restrict__ out, half* __restrict__ out16) {
    // float2-vectorized collapse: N*8 blocks of 128 threads -> 192 blocks at N=24 (2x more warps hiding SFU sigmoid!)
    int j2 = blockIdx.x * 128 + threadIdx.x;
    int n = j2 >> 10, c2 = j2 & 1023;
    int base = n * 4096 + c2;
    const float2* z2 = reinterpret_cast<const float2*>(z);
    const float2* g2 = reinterpret_cast<const float2*>(gates);
    float2 acc = make_float2(0.f, 0.f);
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int idx = base + r * 1024;
        float2 zv = z2[idx], gv = g2[idx];
        acc.x = fmaf(zv.x, vfhc::detail::sigmoid(gv.x), acc.x);
        acc.y = fmaf(zv.y, vfhc::detail::sigmoid(gv.y), acc.y);
    }
    acc.x *= 0.25f; acc.y *= 0.25f;
    reinterpret_cast<float2*>(out)[j2] = acc;
    uint16_t h0 = __half_as_ushort(__float2half_rn(acc.x));
    uint16_t h1 = __half_as_ushort(__float2half_rn(acc.y));
    reinterpret_cast<uint32_t*>(out16)[j2] = uint32_t(h0) | (uint32_t(h1) << 16);
}

// Split fused QSA projection [N, 5248] -> (q[4096], k[256], v[256], iq[512], ik[128]) in 1 float4 pass (~2 us!).
static __global__ __launch_bounds__(256)
void k_split_qsa_5248(int N, const float4* __restrict__ src,
                      float4* __restrict__ q, float4* __restrict__ k, float4* __restrict__ v,
                      float4* __restrict__ iq, float4* __restrict__ ik) {
    constexpr int S4 = 5248 / 4; // 1312
    const int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= N * S4) return;
    const int n = idx / S4, c = idx - n * S4;
    const float4 val = src[idx];
    if (c < 1024)       q[size_t(n) * 1024 + c] = val;
    else if (c < 1088)  k[size_t(n) * 64   + (c - 1024)] = val;
    else if (c < 1152)  v[size_t(n) * 64   + (c - 1088)] = val;
    else if (c < 1280) iq[size_t(n) * 128  + (c - 1152)] = val;
    else               ik[size_t(n) * 32   + (c - 1280)] = val;
}

// Fused MLP prep from [N, 1288] = [sg(512)|su(512)|router(256)|route_s(1)|pad(7)]:
// - computes SwiGLU(sg, su) directly into FP16 `sd_x16[N, 512]` (pre_scaled for ll.sd!)
// - copies router[256] -> `router_out[N, 256]`
// - copies route_s[1] -> `ba_out[N]`
static __global__ __launch_bounds__(256)
void k_mlp_prep_1288(const float* __restrict__ src,
                     half* __restrict__ sd_x16,
                     float* __restrict__ router_out,
                     float* __restrict__ ba_out) {
    const int n = blockIdx.x, t = threadIdx.x;
    const float* row = src + size_t(n) * 1288;
    #pragma unroll
    for (int c = 0; c < 2; ++c) {
        int i = c * 256 + t;
        float g = row[i], u = row[512 + i];
        sd_x16[size_t(n) * 512 + i] = __float2half_rn((g / (1.0f + expf(-g))) * u);
    }
    router_out[size_t(n) * 256 + t] = row[1024 + t];
    if (t == 0) ba_out[n] = row[1280];
}

inline void hc_mix(cudaStream_t s, int N, const LamqHC& hc, const float* residual,
                   float* mixed, float* coeff, float* scratch, DenseScratch& dsc) {
    float* z = scratch;
    float* gate = z + size_t(8192) * N;
    float* lo = gate + size_t(8192) * N;
    k_hc_norm_f16<<<4 * N, 512, 0, s>>>(residual, hc.norm, z, dsc.x_fp16);
    matmul(s, N, z, hc.down, lo, dsc, 0, 0, true);
    if (coeff) {
        k_hc_lower_f16<true, 264><<<N, 256, 0, s>>>(lo, dsc.x_fp16, coeff);
    } else {
        k_hc_lower_f16<false, 256><<<N, 256, 0, s>>>(lo, dsc.x_fp16, nullptr);
    }
    matmul(s, N, nullptr, hc.up, gate, dsc, 0, 0, true);
    k_hc_collapse_f16<<<8 * N, 128, 0, s>>>(z, gate, mixed, dsc.x_fp16);
}

inline void ple_run(cudaStream_t s, int B, int T, const LamqPLE& ple, const int* pos,
                    const float* emb, float* residual, float* history, float* scratch, DenseScratch& dsc) {
    const int N = B * T;
    float* key = scratch;
    float* value = key + size_t(8192) * N;
    float* gate = value + size_t(2048) * N;
    matmul(s, N, emb, ple.key, key, dsc);
    matmul(s, N, emb, ple.value, value, dsc, 0, 0, true);
    vfhc::detail::pregate<<<4 * N, 512, 0, s>>>(key, value, residual, ple.hc_ple, gate);
    vfhc::detail::run_ple<30>(s, B, T, ple.hc_ple, pos, residual, history, key, value, gate);
}

inline void eh_run(cudaStream_t s, int N, const LamqEH& eh, const float* word,
                   const float* hidden, float* residual, float* scratch, DenseScratch& dsc) {
    vfhc::detail::eword<<<N, 512, 0, s>>>(word, eh.enorm, scratch);
    k_ehnorm_group2048<<<4 * N, 512, 0, s>>>(hidden, eh.hnorm, scratch);
    matmul(s, N * 4, scratch, eh.proj, residual, dsc);
}

// ---- Per-rank GPU Weight Store ----
struct LamqStore {
    vector<void*> allocs;
    size_t weight_bytes = 0;

    const float* luts[LAMQ_FMT_MAX]{};
    const uint16_t* luts_f16[LAMQ_FMT_MAX]{};
    const float* mtp_luts[LAMQ_FMT_MAX]{};
    const uint16_t* mtp_luts_f16[LAMQ_FMT_MAX]{};

    // Temporary load-time GPU staging buffers (freed at end of `load()` -> 0 permanent VRAM!)
    float*  tmp_f32 = nullptr; // [8192 * 2048] (64 MiB)
    Byte*   tmp_raw = nullptr; // [8192 * 2048 * 2] (32 MiB)
    half*   tmp_sc  = nullptr; // [8192]
    int8_t* tmp_sin = nullptr; // [8192]

    LamqLayer layers[41];
    LamqPLE ple{};
    LamqEH eh{};
    LamqHC final_head{}, mtp_head{};
    LamqHead head{};
    DenseScratch dsc{};
    MoeScratch msc{};
    bool has_mtp = false;

    ~LamqStore() {
        if (tmp_f32) cudaFree(tmp_f32);
        if (tmp_raw) cudaFree(tmp_raw);
        if (tmp_sc)  cudaFree(tmp_sc);
        if (tmp_sin) cudaFree(tmp_sin);
        for (auto& kv : dsc.lt_plans) if (kv.second.lA) cublasLtMatrixLayoutDestroy(kv.second.lA);
        if (dsc.lt_op) cublasLtMatmulDescDestroy(dsc.lt_op);
        if (dsc.lt) cublasLtDestroy(dsc.lt);
        if (dsc.cublas) cublasDestroy(dsc.cublas);
        if (dsc.cublas_aux) cublasDestroy(dsc.cublas_aux);
        for (int k = 0; k < 4; ++k) {
            if (msc.aux_s[k]) cudaStreamDestroy(msc.aux_s[k]);
            if (msc.join_ev[k]) cudaEventDestroy(msc.join_ev[k]);
        }
        if (msc.fork_ev) cudaEventDestroy(msc.fork_ev);
        if (msc.sh_fork_ev) cudaEventDestroy(msc.sh_fork_ev);
        if (msc.fwht_fork_ev) cudaEventDestroy(msc.fwht_fork_ev);
        if (msc.fwht_done_ev) cudaEventDestroy(msc.fwht_done_ev);
        for (void* p : allocs) cudaFree(p);
    }

    Byte* dev_alloc(size_t bytes) {
        check_ok(bytes > 0, "empty dev_alloc");
        void* p = nullptr;
        cudaError_t e = cudaMalloc(&p, bytes);
        if (e != cudaSuccess) throw std::runtime_error(string("lamq cudaMalloc: ") + cudaGetErrorString(e));
        allocs.push_back(p);
        weight_bytes += bytes;
        return static_cast<Byte*>(p);
    }

    template<typename T>
    T* upload_vec(cudaStream_t s, const vector<T>& v) {
        size_t bytes = v.size() * sizeof(T);
        T* d = reinterpret_cast<T*>(dev_alloc(bytes));
        cudaError_t e = cudaMemcpyAsync(d, v.data(), bytes, cudaMemcpyHostToDevice, s);
        if (e != cudaSuccess) throw std::runtime_error(string("lamq upload_vec: ") + cudaGetErrorString(e));
        return d;
    }

    void* upload_raw(cudaStream_t s, const void* src, size_t bytes) {
        Byte* d = dev_alloc(bytes);
        cudaError_t e = cudaMemcpyAsync(d, src, bytes, cudaMemcpyHostToDevice, s);
        if (e != cudaSuccess) throw std::runtime_error(string("lamq upload_raw: ") + cudaGetErrorString(e));
        return d;
    }

    static void copy_h2d_sync(cudaStream_t s, void* dst, const void* src, size_t bytes) {
        cudaError_t e = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, s);
        if (e != cudaSuccess) throw std::runtime_error(string("lamq h2d: ") + cudaGetErrorString(e));
    }

    // Unpack host BF16 [M, K] directly into pre-allocated FP16_U destination `dst_w16`.
    void unpack_bf16_into(cudaStream_t s, const uint16_t* src, int M, int K, half* dst_w16) {
        check_ok(size_t(M) * K * 2 <= size_t(8192) * 2048 * 2, "tmp_raw bf16 overflow");
        copy_h2d_sync(s, tmp_raw, src, size_t(M) * K * 2);
        int n = M * K;
        k_unpack_bf16_to_f16_plain<<<(n + 255) / 256, 256, 0, s>>>(n, reinterpret_cast<const uint16_t*>(tmp_raw), dst_w16);
        cudaStreamSynchronize(s);
    }

    void load_bf16_into(cudaStream_t s, const Safetensors& st, const string& key, int M, int K,
                        half* dst_w16, int row_start = 0, int row_count = -1) {
        if (row_count < 0) row_count = M;
        auto v = st.read_bf16(key);
        check_ok(v.size() == size_t(M) * K, "bf16 mat shape " + key);
        check_ok(row_start >= 0 && row_start + row_count <= M, "bf16 row slice " + key);
        unpack_bf16_into(s, v.data() + size_t(row_start) * K, row_count, K, dst_w16);
    }

    // Column-sharded output projection: unpacks full [M=2048, K=4096] -> FWHT_4096 -> keeps [2048, 2048]
    // for this rank's local half of y (eliminates 40 NVLink gather4096 + 40 ready2 barriers/step!).
    LamqMat load_packed_lin_col_slice(cudaStream_t s, const Safetensors& st, const Json& meta_linears,
                                      const string& sub, const float* const* lut_tbl,
                                      int col_start, int col_count) {
        const auto& info = meta_linears.at(sub);
        LamqFmt fmt = parse_fmt(info.at("fmt").as_str());
        int M = int(info.at("shape").as_arr()[0].as_i64());
        int K = int(info.at("shape").as_arr()[1].as_i64());
        check_ok(!info.has("out_rot") || !info.at("out_rot").as_bool(), "unexpected out_rot=true in " + sub);
        check_ok(col_start >= 0 && col_start + col_count <= K, "col slice bounds " + sub);
        check_ok(size_t(M) * K <= size_t(8192) * 2048, "col slice tmp_f32 overflow " + sub);
        check_ok(size_t(M) * K * 2 <= size_t(8192) * 2048 * 2, "col slice tmp_raw overflow " + sub);
        string pref = "lin." + sub + ".";
        half* full_w16 = reinterpret_cast<half*>(tmp_raw);
        if (fmt == LAMQ_BF16) {
            auto v = st.read_bf16(pref + "dense");
            check_ok(v.size() == size_t(M) * K, "bf16 col slice shape " + sub);
            // Stage BF16 -> tmp_f32 buffer (reinterpreted as uint16_t) -> unpack to full_w16
            copy_h2d_sync(s, tmp_f32, v.data(), size_t(M) * K * 2);
            int n = M * K;
            k_unpack_bf16_to_f16_plain<<<(n + 255) / 256, 256, 0, s>>>(n, reinterpret_cast<const uint16_t*>(tmp_f32), full_w16);
        } else {
            const auto& ctv = st.get(pref + "codes");
            const auto& stv = st.get(pref + "scales");
            const auto& itv = st.get(pref + "s_in");
            size_t rb = row_code_bytes(fmt, K);
            check_ok(ctv.bytes == size_t(M) * rb, "col slice codes size " + sub);
            check_ok(stv.bytes == size_t(M) * 2 && stv.dtype == "F16", "col slice scales size " + sub);
            check_ok(itv.bytes == size_t(K) && itv.dtype == "I8", "col slice s_in size " + sub);
            check_ok(lut_tbl[fmt] != nullptr, "missing LUT for " + string(fmt_name(fmt)));
            copy_h2d_sync(s, tmp_raw, ctv.ptr, size_t(M) * rb);
            copy_h2d_sync(s, tmp_sc,  stv.ptr, size_t(M) * 2);
            copy_h2d_sync(s, tmp_sin, itv.ptr, size_t(K));
            launch_unpack_to_f32(s, fmt, M, K, tmp_raw, tmp_sc, lut_tbl[fmt], tmp_f32);
            launch_w_fwht_f16(s, M, K, tmp_f32, tmp_sin, full_w16, nullptr);
        }
        half* dst_w16 = reinterpret_cast<half*>(dev_alloc(size_t(M) * col_count * 2));
        cudaError_t ce = cudaMemcpy2DAsync(
            dst_w16, size_t(col_count) * 2,
            full_w16 + col_start, size_t(K) * 2,
            size_t(col_count) * 2, size_t(M),
            cudaMemcpyDeviceToDevice, s);
        if (ce != cudaSuccess) throw std::runtime_error(string("lamq col slice copy2d: ") + cudaGetErrorString(ce));
        cudaStreamSynchronize(s);
        return make_fp16_mat_tiled(s, M, col_count, dst_w16);
    }

    void load_packed_lin_into(cudaStream_t s, const Safetensors& st, const Json& meta_linears,
                              const string& sub, const float* const* lut_tbl, half* dst_w16,
                              int row_start = 0, int row_count = -1) {
        const auto& info = meta_linears.at(sub);
        LamqFmt fmt = parse_fmt(info.at("fmt").as_str());
        int M = int(info.at("shape").as_arr()[0].as_i64());
        int K = int(info.at("shape").as_arr()[1].as_i64());
        check_ok(!info.has("out_rot") || !info.at("out_rot").as_bool(), "unexpected out_rot=true in " + sub);
        if (row_count < 0) row_count = M;
        check_ok(row_start >= 0 && row_start + row_count <= M, "lin row slice " + sub);
        string pref = "lin." + sub + ".";
        if (fmt == LAMQ_BF16) {
            load_bf16_into(s, st, pref + "dense", M, K, dst_w16, row_start, row_count);
            return;
        }
        const auto& ctv = st.get(pref + "codes");
        const auto& stv = st.get(pref + "scales");
        const auto& itv = st.get(pref + "s_in");
        size_t rb = row_code_bytes(fmt, K);
        check_ok(ctv.bytes == size_t(M) * rb, "codes size " + sub);
        check_ok(stv.bytes == size_t(M) * 2 && stv.dtype == "F16", "scales size " + sub);
        check_ok(itv.bytes == size_t(K) && itv.dtype == "I8", "s_in size " + sub);
        check_ok(size_t(row_count) * K <= size_t(8192) * 2048, "tmp_f32 overflow " + sub);
        check_ok(lut_tbl[fmt] != nullptr, "missing LUT for " + string(fmt_name(fmt)));
        copy_h2d_sync(s, tmp_raw, ctv.ptr + size_t(row_start) * rb, size_t(row_count) * rb);
        copy_h2d_sync(s, tmp_sc,  stv.ptr + size_t(row_start) * 2,  size_t(row_count) * 2);
        copy_h2d_sync(s, tmp_sin, itv.ptr, size_t(K));
        launch_unpack_to_f32(s, fmt, row_count, K, tmp_raw, tmp_sc, lut_tbl[fmt], tmp_f32);
        launch_w_fwht_f16(s, row_count, K, tmp_f32, tmp_sin, dst_w16, nullptr);
        cudaStreamSynchronize(s);
    }

    void load_qkv_sharded_into(cudaStream_t s, const Safetensors& st, const Json& meta_linears,
                               int rank, const float* const* lut_tbl, half* dst_w16) {
        const string sub = "linear_attn.in_proj_qkv";
        const auto& info = meta_linears.at(sub);
        LamqFmt fmt = parse_fmt(info.at("fmt").as_str());
        int M = int(info.at("shape").as_arr()[0].as_i64());
        int K = int(info.at("shape").as_arr()[1].as_i64());
        check_ok(M == 8192 && K == 2048, "in_proj_qkv shape");
        string pref = "lin." + sub + ".";
        size_t rb = row_code_bytes(fmt, K);
        const int starts[3] = { rank * 1024, 2048 + rank * 1024, 4096 + rank * 2048 };
        const int lens[3]   = { 1024, 1024, 2048 };
        vector<Byte> cbuf(4096 * rb);
        const auto& ctv = st.get(pref + (fmt == LAMQ_BF16 ? "dense" : "codes"));
        if (fmt == LAMQ_BF16) {
            auto v = st.read_bf16(pref + "dense");
            check_ok(v.size() == size_t(8192) * 2048, "qkv bf16 size");
            vector<uint16_t> bbuf(size_t(4096) * 2048);
            size_t dst_el = 0;
            for (int b = 0; b < 3; ++b) {
                memcpy(bbuf.data() + dst_el, v.data() + size_t(starts[b]) * 2048, size_t(lens[b]) * 2048 * 2);
                dst_el += size_t(lens[b]) * 2048;
            }
            unpack_bf16_into(s, bbuf.data(), 4096, 2048, dst_w16);
            return;
        }
        check_ok(ctv.bytes == size_t(8192) * rb, "qkv codes size");
        size_t dst_off = 0;
        for (int b = 0; b < 3; ++b) {
            memcpy(cbuf.data() + dst_off, ctv.ptr + size_t(starts[b]) * rb, size_t(lens[b]) * rb);
            dst_off += size_t(lens[b]) * rb;
        }
        const auto& stv = st.get(pref + "scales");
        const auto& itv = st.get(pref + "s_in");
        check_ok(stv.bytes == size_t(8192) * 2 && stv.dtype == "F16", "qkv scales size");
        check_ok(itv.bytes == 2048 && itv.dtype == "I8", "qkv s_in size");
        vector<uint16_t> sbuf(4096);
        size_t soff = 0;
        for (int b = 0; b < 3; ++b) {
            memcpy(sbuf.data() + soff, stv.ptr + size_t(starts[b]) * 2, size_t(lens[b]) * 2);
            soff += size_t(lens[b]);
        }
        copy_h2d_sync(s, tmp_raw, cbuf.data(), cbuf.size());
        copy_h2d_sync(s, tmp_sc,  sbuf.data(), 4096 * 2);
        copy_h2d_sync(s, tmp_sin, itv.ptr, 2048);
        launch_unpack_to_f32(s, fmt, 4096, 2048, tmp_raw, tmp_sc, lut_tbl[fmt], tmp_f32);
        launch_w_fwht_f16(s, 4096, 2048, tmp_f32, tmp_sin, dst_w16, nullptr);
        cudaStreamSynchronize(s);
    }

    LamqMat make_fp16_mat(int M, int K, half* ptr) {
        LamqMat m; m.fmt = LAMQ_FP16_U; m.M = M; m.K = K; m.codes = ptr; return m;
    }

    // In-place load-time warp-contiguous HMMA.884 tiling using tmp_raw scratch (0 extra VRAM!).
    LamqMat make_fp16_mat_tiled(cudaStream_t s, int M, int K, half* ptr) {
        const bool k_ok = (M >= 4096) ? ((K & 63) == 0) : ((K & 127) == 0);
        if (M >= 256 && (M & 7) == 0 && k_ok && size_t(M) * K * 2 <= size_t(8192) * 2048 * 2) {
            const int total_tiles = (M >> 3) * (K >> 5);
            const int blocks = (total_tiles + 7) >> 3; // 8 warps = 256 threads per block
            k_repack_fp16_hmma_tile<<<blocks, 256, 0, s>>>(M, K, ptr, reinterpret_cast<uint4*>(tmp_raw));
            cudaMemcpyAsync(ptr, tmp_raw, size_t(M) * K * 2, cudaMemcpyDeviceToDevice, s);
            cudaStreamSynchronize(s);
            LamqMat m; m.fmt = LAMQ_FP16_TILED; m.M = M; m.K = K; m.codes = ptr; return m;
        }
        return make_fp16_mat(M, K, ptr);
    }

    // Unpack host BF16 [M, K] to either exact BF16 (keep_bf16=true) or tiled/raw unrotated FP16.
    LamqMat unpack_bf16_buf(cudaStream_t s, const uint16_t* src, int M, int K, bool keep_bf16) {
        LamqMat mat;
        mat.M = M; mat.K = K;
        if (keep_bf16) {
            mat.fmt = LAMQ_BF16;
            mat.codes = upload_raw(s, src, size_t(M) * K * 2);
            return mat;
        }
        check_ok(size_t(M) * K * 2 <= size_t(8192) * 2048 * 2, "tmp_raw bf16 overflow");
        copy_h2d_sync(s, tmp_raw, src, size_t(M) * K * 2);
        half* w16 = reinterpret_cast<half*>(dev_alloc(size_t(M) * K * 2));
        int n = M * K;
        k_unpack_bf16_to_f16_plain<<<(n + 255) / 256, 256, 0, s>>>(n, reinterpret_cast<const uint16_t*>(tmp_raw), w16);
        cudaStreamSynchronize(s);
        return make_fp16_mat_tiled(s, M, K, w16);
    }

    LamqMat load_bf16_mat(cudaStream_t s, const Safetensors& st, const string& key, int M, int K,
                          int row_start = 0, int row_count = -1, bool keep_bf16 = false) {
        if (row_count < 0) row_count = M;
        auto v = st.read_bf16(key);
        check_ok(v.size() == size_t(M) * K, "bf16 mat shape " + key);
        check_ok(row_start >= 0 && row_start + row_count <= M, "bf16 row slice " + key);
        return unpack_bf16_buf(s, v.data() + size_t(row_start) * K, row_count, K, keep_bf16);
    }

    // Load a quantized (or fp16/bf16) linear and unpack ONCE on GPU into exact unrotated FP16_U!
    LamqMat load_packed_lin(cudaStream_t s, const Safetensors& st, const Json& meta_linears,
                            const string& sub, const float* const* lut_tbl,
                            int row_start = 0, int row_count = -1) {
        const auto& info = meta_linears.at(sub);
        LamqFmt fmt = parse_fmt(info.at("fmt").as_str());
        int M = int(info.at("shape").as_arr()[0].as_i64());
        int K = int(info.at("shape").as_arr()[1].as_i64());
        check_ok(!info.has("out_rot") || !info.at("out_rot").as_bool(), "unexpected out_rot=true in " + sub);
        if (row_count < 0) row_count = M;
        check_ok(row_start >= 0 && row_start + row_count <= M, "lin row slice " + sub);

        string pref = "lin." + sub + ".";
        if (fmt == LAMQ_BF16) {
            return load_bf16_mat(s, st, pref + "dense", M, K, row_start, row_count, false);
        }
        const auto& ctv = st.get(pref + "codes");
        const auto& stv = st.get(pref + "scales");
        const auto& itv = st.get(pref + "s_in");
        size_t rb = row_code_bytes(fmt, K);
        check_ok(ctv.bytes == size_t(M) * rb, "codes size " + sub);
        check_ok(stv.bytes == size_t(M) * 2 && stv.dtype == "F16", "scales size " + sub);
        check_ok(itv.bytes == size_t(K) && itv.dtype == "I8", "s_in size " + sub);
        check_ok(size_t(row_count) * K <= size_t(8192) * 2048, "tmp_f32 overflow " + sub);
        check_ok(lut_tbl[fmt] != nullptr, "missing LUT for " + string(fmt_name(fmt)));

        copy_h2d_sync(s, tmp_raw, ctv.ptr + size_t(row_start) * rb, size_t(row_count) * rb);
        copy_h2d_sync(s, tmp_sc,  stv.ptr + size_t(row_start) * 2,  size_t(row_count) * 2);
        copy_h2d_sync(s, tmp_sin, itv.ptr, size_t(K));

        half* w16 = reinterpret_cast<half*>(dev_alloc(size_t(row_count) * K * 2));
        launch_unpack_to_f32(s, fmt, row_count, K, tmp_raw, tmp_sc, lut_tbl[fmt], tmp_f32);
        launch_w_fwht_f16(s, row_count, K, tmp_f32, tmp_sin, w16, nullptr);
        cudaStreamSynchronize(s);

        return make_fp16_mat_tiled(s, row_count, K, w16);
    }

    // Load 3-band sharded in_proj_qkv: [Q_r(1024), K_r(1024), V_r(2048)] -> unpacked unrotated FP16_U!
    LamqMat load_qkv_sharded(cudaStream_t s, const Safetensors& st, const Json& meta_linears,
                             int rank, const float* const* lut_tbl) {
        const string sub = "linear_attn.in_proj_qkv";
        const auto& info = meta_linears.at(sub);
        LamqFmt fmt = parse_fmt(info.at("fmt").as_str());
        int M = int(info.at("shape").as_arr()[0].as_i64());
        int K = int(info.at("shape").as_arr()[1].as_i64());
        check_ok(M == 8192 && K == 2048, "in_proj_qkv shape");
        string pref = "lin." + sub + ".";
        size_t rb = row_code_bytes(fmt, K);

        const int starts[3] = { rank * 1024, 2048 + rank * 1024, 4096 + rank * 2048 };
        const int lens[3]   = { 1024, 1024, 2048 };

        vector<Byte> cbuf(4096 * rb);
        const auto& ctv = st.get(pref + (fmt == LAMQ_BF16 ? "dense" : "codes"));
        if (fmt == LAMQ_BF16) {
            auto v = st.read_bf16(pref + "dense");
            check_ok(v.size() == size_t(8192) * 2048, "qkv bf16 size");
            vector<uint16_t> bbuf(size_t(4096) * 2048);
            size_t dst_el = 0;
            for (int b = 0; b < 3; ++b) {
                memcpy(bbuf.data() + dst_el, v.data() + size_t(starts[b]) * 2048, size_t(lens[b]) * 2048 * 2);
                dst_el += size_t(lens[b]) * 2048;
            }
            return unpack_bf16_buf(s, bbuf.data(), 4096, 2048, false);
        }
        check_ok(ctv.bytes == size_t(8192) * rb, "qkv codes size");
        size_t dst_off = 0;
        for (int b = 0; b < 3; ++b) {
            memcpy(cbuf.data() + dst_off, ctv.ptr + size_t(starts[b]) * rb, size_t(lens[b]) * rb);
            dst_off += size_t(lens[b]) * rb;
        }
        const auto& stv = st.get(pref + "scales");
        const auto& itv = st.get(pref + "s_in");
        check_ok(stv.bytes == size_t(8192) * 2 && stv.dtype == "F16", "qkv scales size");
        check_ok(itv.bytes == 2048 && itv.dtype == "I8", "qkv s_in size");
        vector<uint16_t> sbuf(4096);
        size_t soff = 0;
        for (int b = 0; b < 3; ++b) {
            memcpy(sbuf.data() + soff, stv.ptr + size_t(starts[b]) * 2, size_t(lens[b]) * 2);
            soff += size_t(lens[b]);
        }
        copy_h2d_sync(s, tmp_raw, cbuf.data(), cbuf.size());
        copy_h2d_sync(s, tmp_sc,  sbuf.data(), 4096 * 2);
        copy_h2d_sync(s, tmp_sin, itv.ptr, 2048);

        half* w16 = reinterpret_cast<half*>(dev_alloc(size_t(4096) * 2048 * 2));
        launch_unpack_to_f32(s, fmt, 4096, 2048, tmp_raw, tmp_sc, lut_tbl[fmt], tmp_f32);
        launch_w_fwht_f16(s, 4096, 2048, tmp_f32, tmp_sin, w16, nullptr);
        cudaStreamSynchronize(s);

        LamqMat mat;
        mat.fmt = LAMQ_FP16_U;
        mat.M = 4096;
        mat.K = 2048;
        mat.codes = w16;
        return mat;
    }

    // Load EP2 routed experts (rank 0 -> eids 0..127, rank 1 -> eids 128..255)
    // with OpenMP-parallel load-time warp-contiguous 8-row re-tiling (`rtr_pack_tiled`).
    LamqExperts load_experts_ep2(cudaStream_t s, const Safetensors& st, const Json& em,
                                 int rank, const uint16_t* const* lut16_tbl) {
        LamqExperts ex;
        for (int f = 0; f < MOE_NFMTS; ++f) ex.luts_f16[f] = lut16_tbl[LAMQ_RTR1P5 + f];

        const auto& gu_s = st.get("exp.gu.s_in");
        check_ok(gu_s.bytes == 2048 && gu_s.dtype == "I8", "exp.gu.s_in");
        ex.gu_s_in = reinterpret_cast<const int8_t*>(upload_raw(s, gu_s.ptr, 2048));

        vector<int8_t> dn_sin_all(128 * 512, 1);
        vector<const uint8_t*> gu_codes_h(128, nullptr), dn_codes_h(128, nullptr);
        vector<const half*>    gu_scales_h(128, nullptr), dn_scales_h(128, nullptr);
        vector<uint8_t>        gu_fmt_h(128, 0), dn_fmt_h(128, 0);
        vector<bool> gu_seen(128, false), dn_seen(128, false);

        auto load_side = [&](const string& side, const Json& fmts_obj, int M, int K,
                             vector<const uint8_t*>& codes_h, vector<const half*>& scales_h,
                             vector<uint8_t>& fmt_h, vector<bool>& seen,
                             int& nfmts_out, int* fmts_out) {
            nfmts_out = 0;
            for (const auto& kv : fmts_obj.as_obj()) {
                const string& fname = kv.first;
                LamqFmt fmt = parse_fmt(fname);
                check_ok(fmt >= LAMQ_RTR1P5 && fmt <= LAMQ_RTR4, "unsupported expert format " + fname);
                if (kv.second.has("out_rot")) check_ok(!kv.second.at("out_rot").as_bool(), "expert out_rot=true");
                string pref = "exp." + side + "." + fname + ".";
                const auto& eids_tv = st.get(pref + "eids");
                const auto& codes_tv = st.get(pref + "codes");
                const auto& scales_tv = st.get(pref + "scales");
                int64_t cnt64 = eids_tv.numel();
                check_ok(eids_tv.dtype == "I32" && cnt64 >= 0 && cnt64 <= 256 &&
                         eids_tv.bytes == size_t(cnt64) * 4, "exp eids " + pref);
                int cnt_total = int(cnt64);
                const int32_t* eids = reinterpret_cast<const int32_t*>(eids_tv.ptr);
                size_t rb = row_code_bytes(fmt, K);
                size_t exp_cbytes = size_t(M) * rb;
                size_t exp_sbytes = size_t(M) * 2;
                check_ok(codes_tv.bytes == size_t(cnt_total) * exp_cbytes, "exp codes size " + pref);
                check_ok(scales_tv.dtype == "F16" && scales_tv.bytes == size_t(cnt_total) * exp_sbytes, "exp scales size " + pref);

                const Byte* sin_bits = nullptr;
                if (side == "dn") {
                    const auto& sin_tv = st.get(pref + "s_in_bits");
                    check_ok(sin_tv.bytes == size_t(cnt_total) * 64, "exp s_in_bits size " + pref);
                    sin_bits = sin_tv.ptr;
                }

                vector<int> keep_src;
                vector<int> keep_le;
                for (int idx = 0; idx < cnt_total; ++idx) {
                    int e = eids[idx];
                    if ((e >> 7) == rank) {
                        keep_src.push_back(idx);
                        keep_le.push_back(e & 127);
                    }
                }
                if (keep_src.empty()) continue;

                fmts_out[nfmts_out++] = int(fmt);
                int c_loc = int(keep_src.size());
                vector<Byte> cbuf(size_t(c_loc) * exp_cbytes);
                vector<Byte> sbuf(size_t(c_loc) * exp_sbytes);
                #pragma omp parallel for schedule(static)
                for (int j = 0; j < c_loc; ++j) {
                    int src = keep_src[j];
                    const uint8_t* raw_c = codes_tv.ptr + size_t(src) * exp_cbytes;
                    uint8_t* tiled_c = cbuf.data() + size_t(j) * exp_cbytes;
                    if (K == 2048) rtr_pack_tiled<2048>(fmt, raw_c, tiled_c, M);
                    else           rtr_pack_tiled<512>(fmt, raw_c, tiled_c, M);
                    memcpy(sbuf.data() + size_t(j) * exp_sbytes, scales_tv.ptr + size_t(src) * exp_sbytes, exp_sbytes);
                    if (sin_bits) {
                        int le = keep_le[j];
                        const Byte* bits = sin_bits + size_t(src) * 64;
                        int8_t* dst_s = dn_sin_all.data() + size_t(le) * 512;
                        for (int k = 0; k < 512; ++k) {
                            dst_s[k] = ((bits[k >> 3] >> (k & 7)) & 1) ? int8_t(1) : int8_t(-1);
                        }
                    }
                }
                const Byte* d_codes = upload_vec(s, cbuf);
                const Byte* d_scales = upload_vec(s, sbuf);
                check_ok(lut16_tbl[fmt] != nullptr, "missing FP16 LUT for expert " + fname);
                for (int j = 0; j < c_loc; ++j) {
                    int le = keep_le[j];
                    seen[le] = true;
                    codes_h[le] = d_codes + size_t(j) * exp_cbytes;
                    scales_h[le] = reinterpret_cast<const half*>(d_scales + size_t(j) * exp_sbytes);
                    fmt_h[le] = uint8_t(fmt - LAMQ_RTR1P5);
                }
            }
            for (int le = 0; le < 128; ++le) check_ok(seen[le], "missing local expert " + side + " " + std::to_string(le));
        };

        load_side("gu", em.at("gu_formats"), 1024, 2048, gu_codes_h, gu_scales_h, gu_fmt_h, gu_seen, ex.gu_nfmts, ex.gu_fmts);
        load_side("dn", em.at("dn_formats"), 2048, 512,  dn_codes_h, dn_scales_h, dn_fmt_h, dn_seen, ex.dn_nfmts, ex.dn_fmts);
        ex.gu_codes  = upload_vec(s, gu_codes_h);
        ex.gu_scales = upload_vec(s, gu_scales_h);
        ex.dn_codes  = upload_vec(s, dn_codes_h);
        ex.dn_scales = upload_vec(s, dn_scales_h);
        ex.gu_fmt_of = upload_vec(s, gu_fmt_h);
        ex.dn_fmt_of = upload_vec(s, dn_fmt_h);
        ex.dn_s_in   = upload_vec(s, dn_sin_all);
        return ex;
    }

    void load_luts_file(cudaStream_t s, const string& path, const float** dst, const uint16_t** dst16) {
        Safetensors st(path);
        for (const auto& kv : st.tensors) {
            if (kv.first == "lm4" || kv.first == "rtr1") continue;
            LamqFmt f = parse_fmt(kv.first);
            auto v = st.read_f32(kv.first, false);
            dst[f] = upload_vec(s, v);
            vector<uint16_t> v16(v.size());
            for (size_t i = 0; i < v.size(); ++i) {
                __half h = __float2half_rn(v[i]);
                memcpy(&v16[i], &h, 2);
            }
            dst16[f] = upload_vec(s, v16);
        }
    }

    static string resolve_mtp_dir(const string& model_dir) {
        if (const char* env = getenv("VF_MTP_DIR"); env && *env) return string(env);
        string sub = model_dir + "/mtp";
        if (file_exists(sub + "/manifest.json")) return sub;
        string clean = model_dir;
        while (clean.size() > 1 && clean.back() == '/') clean.pop_back();
        auto slash = clean.rfind('/');
        if (slash != string::npos) {
            string sib = clean.substr(0, slash) + "/mtp";
            if (file_exists(sib + "/manifest.json")) return sib;
        }
        return "";
    }

    void load(cudaStream_t s, const string& model_dir, int rank, int nl, bool draft, int maxN, int maxout,
              vfcache::Norms* qsa_norms_out) {
        check_ok(rank == 0 || rank == 1, "LAMQ requires TP2 (rank 0 or 1)");
        check_ok(nl == 40, "LAMQ requires 40 layers");

        // Allocate temporary load-time GPU scratch (freed before returning!)
        check_ok(cudaMalloc(&tmp_f32, size_t(8192) * 2048 * sizeof(float)) == cudaSuccess, "tmp_f32 alloc");
        check_ok(cudaMalloc(&tmp_raw, size_t(8192) * 2048 * 2) == cudaSuccess, "tmp_raw alloc");
        check_ok(cudaMalloc(&tmp_sc,  size_t(8192) * sizeof(half)) == cudaSuccess, "tmp_sc alloc");
        check_ok(cudaMalloc(&tmp_sin, size_t(8192)) == cudaSuccess, "tmp_sin alloc");

        load_luts_file(s, model_dir + "/luts.safetensors", luts, luts_f16);
        Safetensors steering(model_dir + "/steering.safetensors");

        auto load_layer_common = [&](int li, const Safetensors& st, const Json& meta,
                                     const Safetensors& steer, const string& pref,
                                     const float* const* lut_tbl, const uint16_t* const* lut16_tbl, bool is_mtp) {
            LamqLayer& L = layers[li];
            L.linear = !is_mtp && ((li % 4) != 3);
            const auto& lins = meta.at("linears");

            auto load_hc_blk = [&](const string& hname) -> LamqHC {
                LamqHC hc;
                hc.norm = upload_vec(s, steer.read_f32(pref + "." + hname + ".hc_norm.weight", true));
                // Fused [264, 8192] FP16_U: down[256] + inject[4] + zero_pad[4] (1 GEMM instead of 2!)
                half* w_di = reinterpret_cast<half*>(dev_alloc(size_t(264) * 8192 * 2));
                cudaMemsetAsync(w_di + size_t(260) * 8192, 0, size_t(4) * 8192 * 2, s);
                load_packed_lin_into(s, st, lins, hname + ".input_mix_weight_down", lut_tbl, w_di);
                load_bf16_into(s, steer, pref + "." + hname + ".block_inject_weight.weight", 4, 8192, w_di + size_t(256) * 8192);
                hc.down = make_fp16_mat_tiled(s, 264, 8192, w_di);
                hc.up = load_packed_lin(s, st, lins, hname + ".input_mix_weight_up", lut_tbl);
                return hc;
            };
            L.attn_hc = load_hc_blk("attn_hyper_connection");
            L.ffn_hc  = load_hc_blk("mlp_hyper_connection");

            if (L.linear) {
                // Fused gdn_qkvz [6144, 2048] FP16_TILED = [qkv(4096) | z(2048)]
                half* w_qkvz = reinterpret_cast<half*>(dev_alloc(size_t(6144) * 2048 * 2));
                load_qkv_sharded_into(s, st, lins, rank, lut_tbl, w_qkvz);
                load_packed_lin_into(s, st, lins, "linear_attn.in_proj_z", lut_tbl, w_qkvz + size_t(4096) * 2048, rank * 2048, 2048);
                L.gdn_qkvz = make_fp16_mat_tiled(s, 6144, 2048, w_qkvz);

                auto vb = steer.read_bf16(pref + ".linear_attn.in_proj_b.weight");
                auto va = steer.read_bf16(pref + ".linear_attn.in_proj_a.weight");
                check_ok(vb.size() == 32 * 2048 && va.size() == 32 * 2048, "in_proj_a/b size");
                vector<uint16_t> ba(32 * 2048);
                memcpy(ba.data(), vb.data() + size_t(rank * 16) * 2048, 16 * 2048 * 2);
                memcpy(ba.data() + 16 * 2048, va.data() + size_t(rank * 16) * 2048, 16 * 2048 * 2);
                L.gdn_ba = unpack_bf16_buf(s, ba.data(), 32, 2048, false);

                auto vc = steer.read_f32(pref + ".linear_attn.conv1d.weight", false);
                check_ok(vc.size() == 8192 * 4, "conv1d size");
                vector<float> conv_r(4096 * 4);
                memcpy(conv_r.data() + 0 * 4,    vc.data() + (rank * 1024) * 4,        1024 * 4 * 4);
                memcpy(conv_r.data() + 1024 * 4, vc.data() + (2048 + rank * 1024) * 4, 1024 * 4 * 4);
                memcpy(conv_r.data() + 2048 * 4, vc.data() + (4096 + rank * 2048) * 4, 2048 * 4 * 4);
                L.gdn_conv = upload_vec(s, conv_r);

                auto alog = steer.read_f32(pref + ".linear_attn.A_log", false);
                auto dtb  = steer.read_f32(pref + ".linear_attn.dt_bias", false);
                check_ok(alog.size() == 32 && dtb.size() == 32, "A_log/dt_bias size");
                vector<float> a_r(16), b_r(16);
                for (int h = 0; h < 16; ++h) {
                    a_r[h] = -std::exp(alog[rank * 16 + h]);
                    b_r[h] = dtb[rank * 16 + h];
                }
                L.gdn_a = upload_vec(s, a_r);
                L.gdn_bias = upload_vec(s, b_r);

                auto gn = steer.read_f32(pref + ".linear_attn.norm.weight", false);
                check_ok(gn.size() == 128, "gdn norm size");
                L.gdn_norm = upload_vec(s, gn);

                L.out = load_packed_lin_col_slice(s, st, lins, "linear_attn.out_proj", lut_tbl, rank * 2048, 2048);
            } else {
                // Fused qsa_all [5248, 2048] FP16_U = [q(4096)|k(256)|v(256)|iq(512)|ik(128)] (1 GEMM instead of 5!)
                half* w_qsa = reinterpret_cast<half*>(dev_alloc(size_t(5248) * 2048 * 2));
                load_packed_lin_into(s, st, lins, "self_attn.q_proj", lut_tbl, w_qsa, rank * 4096, 4096);
                if (is_mtp) {
                    load_bf16_into(s, steer, pref + ".self_attn.k_proj.weight", 512, 2048, w_qsa + size_t(4096) * 2048, rank * 256, 256);
                    load_bf16_into(s, steer, pref + ".self_attn.v_proj.weight", 512, 2048, w_qsa + size_t(4352) * 2048, rank * 256, 256);
                } else {
                    load_packed_lin_into(s, st, lins, "self_attn.k_proj", lut_tbl, w_qsa + size_t(4096) * 2048, rank * 256, 256);
                    load_packed_lin_into(s, st, lins, "self_attn.v_proj", lut_tbl, w_qsa + size_t(4352) * 2048, rank * 256, 256);
                }
                load_bf16_into(s, steer, pref + ".self_attn.indexer.index_qk_proj.weight", 640, 2048, w_qsa + size_t(4608) * 2048, 0, 640);
                L.qsa_all = make_fp16_mat_tiled(s, 5248, 2048, w_qsa);
                qsa_norms_out[li] = {
                    upload_vec(s, steer.read_f32(pref + ".self_attn.q_norm.weight", true)),
                    upload_vec(s, steer.read_f32(pref + ".self_attn.k_norm.weight", true)),
                    upload_vec(s, steer.read_f32(pref + ".self_attn.indexer.q_layernorm.weight", true)),
                    upload_vec(s, steer.read_f32(pref + ".self_attn.indexer.k_layernorm.weight", true)),
                };
                L.out = load_packed_lin_col_slice(s, st, lins, "self_attn.o_proj", lut_tbl, rank * 2048, 2048);
            }

            if (!is_mtp && li == 1) {
                ple.key   = load_packed_lin(s, st, lins, "ple.key_proj", lut_tbl);
                ple.value = load_packed_lin(s, st, lins, "ple.value_proj", lut_tbl);
                auto pconv = steer.read_bf16(pref + ".ple.conv1d.weight");
                check_ok(pconv.size() == 8192 * 4, "ple.conv1d size");
                ple.hc_ple = {
                    upload_vec(s, steer.read_f32(pref + ".ple.norm_key.weight", true)),
                    upload_vec(s, steer.read_f32(pref + ".ple.norm_query.weight", true)),
                    upload_vec(s, steer.read_f32(pref + ".ple.norm_conv.weight", true)),
                    nullptr, nullptr,
                    upload_vec(s, pconv),
                    0, 0, 30
                };
            }

            // Fused mlp_fused [1288, 2048] FP16_U = [sg(512)|su(512)|router(256)|route_s(1)|pad(7)] (1 GEMM instead of 4!)
            half* w_mlp = reinterpret_cast<half*>(dev_alloc(size_t(1288) * 2048 * 2));
            cudaMemsetAsync(w_mlp + size_t(1281) * 2048, 0, size_t(7) * 2048 * 2, s);
            load_packed_lin_into(s, st, lins, "mlp.shared_expert.gate_proj", lut_tbl, w_mlp);
            load_packed_lin_into(s, st, lins, "mlp.shared_expert.up_proj", lut_tbl, w_mlp + size_t(512) * 2048);
            load_bf16_into(s, steer, pref + ".mlp.gate.weight", 256, 2048, w_mlp + size_t(1024) * 2048);
            load_bf16_into(s, steer, pref + ".mlp.shared_expert_gate.weight", 1, 2048, w_mlp + size_t(1280) * 2048);
            L.mlp_fused = make_fp16_mat_tiled(s, 1288, 2048, w_mlp);
            L.sd = load_packed_lin(s, st, lins, "mlp.shared_expert.down_proj", lut_tbl);
            L.exp = load_experts_ep2(s, st, meta.at("experts"), rank, lut16_tbl);
        };

        for (int li = 0; li < nl; ++li) {
            char buf[64];
            snprintf(buf, sizeof(buf), "/layer_%02d_packed.safetensors", li);
            Safetensors st(model_dir + buf);
            snprintf(buf, sizeof(buf), "/layer_%02d_meta.json", li);
            Json meta = parse_json_file(model_dir + buf);
            load_layer_common(li, st, meta, steering, "model.language_model.layers." + std::to_string(li), luts, luts_f16, false);
        }

        // Final head HC mixer (unpacked to FP16_U!)
        final_head.norm = upload_vec(s, steering.read_f32("model.language_model.hyper_connection_mixer.hc_norm.weight", true));
        final_head.down = load_bf16_mat(s, steering, "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", 256, 8192, 0, -1, false);
        final_head.up   = load_bf16_mat(s, steering, "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", 8192, 256, 0, -1, false);

        // Bucket-split LM Head (50/50 split -> 124,160 rows/rank) + Exact 4-bit Walsh Screen!
        {
            Safetensors hst(model_dir + "/head_packed.safetensors");
            Json hmeta = parse_json_file(model_dir + "/head_meta.json");
            const auto& bks = hmeta.at("buckets").as_arr();
            head.n_buckets = 0;
            head.half_vocab = 124160;
            vector<int> vids;
            vids.reserve(124160);
            vector<uint8_t> b_of;
            b_of.reserve(124160);
            vector<BucketDesc> bdesc_h;
            vector<const int8_t*> sins_h;

            head.code     = reinterpret_cast<unsigned*>(dev_alloc(size_t(124160) * 256 * sizeof(unsigned)));
            head.row_meta = reinterpret_cast<HeadMeta*>(dev_alloc(size_t(124160) * sizeof(HeadMeta)));

            float* tmp_rot  = tmp_f32;
            float* tmp_orig = tmp_f32 + size_t(4096) * 2048;

            int row_cursor = 0;
            for (const auto& bm : bks) {
                int kb = int(bm.at("bucket").as_i64());
                LamqFmt fmt = parse_fmt(bm.at("fmt").as_str());
                check_ok(fmt == LAMQ_BF16 || fmt == LAMQ_LM8 || fmt == LAMQ_LM6 || fmt == LAMQ_RTR5,
                         "unsupported head bucket format " + bm.at("fmt").as_str());
                int m = int(bm.at("rows").as_i64());
                check_ok(m > 0 && (m & 1) == 0, "bad head bucket rows");
                int half_m = m / 2;
                check_ok(row_cursor + half_m <= 124160, "head bucket rows exceed half_vocab");
                int r0 = rank * half_m;
                string bp = "b" + std::to_string(kb) + ".";

                const auto& rtv = hst.get(bp + "rows");
                check_ok(rtv.bytes == size_t(m) * 4 && rtv.dtype == "I32", "head rows");
                const int32_t* rptr = reinterpret_cast<const int32_t*>(rtv.ptr);
                check_ok(head.n_buckets < LamqHead::MAX_BUCKETS, "too many head buckets");
                int bidx = head.n_buckets++;
                for (int i = 0; i < half_m; ++i) {
                    vids.push_back(rptr[r0 + i]);
                    b_of.push_back(uint8_t(bidx));
                }

                LamqMat& hm = head.buckets[bidx];
                hm.fmt = fmt;
                hm.M = half_m;
                hm.K = 2048;
                size_t rb = row_code_bytes(fmt, 2048);
                if (fmt == LAMQ_BF16) {
                    auto dv = hst.read_bf16(bp + "dense");
                    check_ok(dv.size() == size_t(m) * 2048, "head dense");
                    hm.codes = upload_raw(s, dv.data() + size_t(r0) * 2048, size_t(half_m) * 2048 * 2);
                } else {
                    const auto& ctv = hst.get(bp + "codes");
                    const auto& stv = hst.get(bp + "scales");
                    const auto& itv = hst.get(bp + "s_in");
                    check_ok(ctv.bytes == size_t(m) * rb, "head codes");
                    check_ok(stv.dtype == "F16" && stv.bytes == size_t(m) * 2, "head scales");
                    check_ok(itv.dtype == "I8" && itv.bytes == 2048, "head s_in");
                    hm.codes = upload_raw(s, ctv.ptr + size_t(r0) * rb, size_t(half_m) * rb);
                    hm.scales = reinterpret_cast<const half*>(upload_raw(s, stv.ptr + size_t(r0) * 2, size_t(half_m) * 2));
                    hm.s_in = reinterpret_cast<const int8_t*>(upload_raw(s, itv.ptr, 2048));
                    hm.lut = luts[fmt];
                    check_ok(hm.lut != nullptr, "head LUT");
                }
                bdesc_h.push_back(BucketDesc{int(fmt), row_cursor, half_m, hm.codes, hm.scales, hm.lut});
                sins_h.push_back(hm.s_in);

                // Project bucket rows in chunks of 4096 into the 4-bit Walsh Cauchy-Schwarz screen!
                for (int off = 0; off < half_m; off += 4096) {
                    int mc = std::min(4096, half_m - off);
                    const Byte* cptr = reinterpret_cast<const Byte*>(hm.codes) + size_t(off) * rb;
                    const half* sptr = hm.scales ? (hm.scales + off) : nullptr;
                    launch_unpack_to_f32(s, fmt, mc, 2048, cptr, sptr, hm.lut, tmp_rot);
                    const float* w_use = tmp_rot;
                    if (fmt != LAMQ_BF16) {
                        launch_w_fwht_f32_2048(s, mc, tmp_rot, hm.s_in, tmp_orig);
                        w_use = tmp_orig;
                    }
                    k_sh_project_w<<<mc, 256, 0, s>>>(w_use, row_cursor + off, head.code, head.row_meta);
                }
                row_cursor += half_m;
            }
            check_ok(vids.size() == 124160 && row_cursor == 124160, "head half_vocab mismatch");
            head.vocab_ids = upload_vec(s, vids);
            head.bucket_of = upload_vec(s, b_of);
            head.bdesc     = upload_vec(s, bdesc_h);
            head.s_ins     = upload_vec(s, sins_h);
            head.rtr5_lut  = luts[LAMQ_RTR5];
        }

        // Optional MTP layer 40 (`qwen4-mtp-1`)
        if (draft) {
            string mdir = resolve_mtp_dir(model_dir);
            check_ok(!mdir.empty() && file_exists(mdir + "/layer_00_packed.safetensors"),
                     "draft=true requires MTP directory (set VF_MTP_DIR or place ../mtp)");
            for (int f = 0; f < LAMQ_FMT_MAX; ++f) { mtp_luts[f] = luts[f]; mtp_luts_f16[f] = luts_f16[f]; }
            load_luts_file(s, mdir + "/luts.safetensors", mtp_luts, mtp_luts_f16);
            Safetensors mst(mdir + "/layer_00_packed.safetensors");
            Safetensors msteer(mdir + "/steering.safetensors");
            Json mmeta = parse_json_file(mdir + "/layer_00_meta.json");
            load_layer_common(40, mst, mmeta, msteer, "mtp.layers.0", mtp_luts, mtp_luts_f16, true);

            eh.enorm = upload_vec(s, msteer.read_f32("mtp.pre_fc_norm_embedding.weight", true));
            eh.hnorm = upload_vec(s, msteer.read_f32("mtp.pre_fc_norm_hidden.weight", true));
            auto fce = msteer.read_bf16("mtp.fc_embedding.weight");
            auto fch = msteer.read_bf16("mtp.fc_hidden.weight");
            check_ok(fce.size() == 2048 * 2048 && fch.size() == 2048 * 2048, "mtp fc shape");
            vector<uint16_t> proj(2048 * 4096);
            for (int r = 0; r < 2048; ++r) {
                memcpy(proj.data() + size_t(r) * 4096,        fce.data() + size_t(r) * 2048, 2048 * 2);
                memcpy(proj.data() + size_t(r) * 4096 + 2048, fch.data() + size_t(r) * 2048, 2048 * 2);
            }
            eh.proj = unpack_bf16_buf(s, proj.data(), 2048, 4096, false);

            mtp_head.norm = upload_vec(s, msteer.read_f32("mtp.hyper_connection_mixer.hc_norm.weight", true));
            mtp_head.down = load_bf16_mat(s, msteer, "mtp.hyper_connection_mixer.input_mix_weight_down.weight", 256, 8192, 0, -1, false);
            mtp_head.up   = load_bf16_mat(s, msteer, "mtp.hyper_connection_mixer.input_mix_weight_up.weight", 8192, 256, 0, -1, false);
            has_mtp = true;
        }

        // Free temporary load-time GPU scratch (keep tmp_f32/tmp_raw briefly if needed? No: tune right before freeing!)
        // Dense runtime scratch (12 MiB workspaces fit SPLIT_K=16 up to N=512 prefill!)
        dsc.ws_bytes      = 12 * 1024 * 1024;
        dsc.x_fp16        = reinterpret_cast<half*>(dev_alloc(size_t(maxN) * 16384 * sizeof(half)));
        dsc.x_fp16_aux    = reinterpret_cast<half*>(dev_alloc(size_t(maxN) * 2048 * sizeof(half)));
        dsc.cublas_ws     = dev_alloc(dsc.ws_bytes);
        dsc.cublas_ws_aux = dev_alloc(dsc.ws_bytes);
        check_ok(cublasCreate(&dsc.cublas) == CUBLAS_STATUS_SUCCESS, "cublasCreate main");
        check_ok(cublasCreate(&dsc.cublas_aux) == CUBLAS_STATUS_SUCCESS, "cublasCreate aux");
        check_ok(cublasLtCreate(&dsc.lt) == CUBLAS_STATUS_SUCCESS, "cublasLtCreate");
        check_ok(cublasLtMatmulDescCreate(&dsc.lt_op, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS, "lt_op");
        {
            cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
            cublasLtMatmulDescSetAttribute(dsc.lt_op, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
            cublasLtMatmulDescSetAttribute(dsc.lt_op, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
        }
        cublasSetMathMode(dsc.cublas, CUBLAS_TENSOR_OP_MATH);
        cublasSetMathMode(dsc.cublas_aux, CUBLAS_TENSOR_OP_MATH);
        cublasSetPointerMode(dsc.cublas, CUBLAS_POINTER_MODE_HOST);
        cublasSetPointerMode(dsc.cublas_aux, CUBLAS_POINTER_MODE_HOST);
        cublasSetWorkspace(dsc.cublas, dsc.cublas_ws, dsc.ws_bytes);
        cublasSetWorkspace(dsc.cublas_aux, dsc.cublas_ws_aux, dsc.ws_bytes);
        if (const char* ea = getenv("VF_CUBLAS_ALGO"); ea && *ea) {
            int aid = atoi(ea);
            if (aid >= 0 && aid <= 15) dsc.algo = cublasGemmAlgo_t(int(CUBLAS_GEMM_ALGO0_TENSOR_OP) + aid);
        }
        if (const char* elt = getenv("VF_CUBLAS_LT"); elt && *elt && atoi(elt) == 0) dsc.use_lt = false;
        dsc.tc_min = 1;
        // All dense linears are LAMQ_FP16_TILED (100% deterministic HMMA.884 across N=1..512 -> no cuBLASLt autotune jitter!)

        // Free temporary load-time GPU scratch before allocating permanent MoE/head scratch!
        cudaStreamSynchronize(s);
        cudaFree(tmp_f32); tmp_f32 = nullptr;
        cudaFree(tmp_raw); tmp_raw = nullptr;
        cudaFree(tmp_sc);  tmp_sc  = nullptr;
        cudaFree(tmp_sin); tmp_sin = nullptr;

        size_t w_mib = weight_bytes;
        // Maximize V100 SMEM carveout (96 KiB/SM) for 2-CTA/SM T_REP4 (32 KiB 4-way bank-split LUT)!
        configure_moe_rep4_carveout<2048, 1024>();
        configure_moe_rep4_carveout<512, 2048>();

        // 4 non-blocking streams + events for parallel CUDA Graph fork-join (MoE formats + shared expert!)
        check_ok(cudaEventCreateWithFlags(&msc.fork_ev, cudaEventDisableTiming) == cudaSuccess, "fork_ev");
        check_ok(cudaEventCreateWithFlags(&msc.sh_fork_ev, cudaEventDisableTiming) == cudaSuccess, "sh_fork_ev");
        check_ok(cudaEventCreateWithFlags(&msc.fwht_fork_ev, cudaEventDisableTiming) == cudaSuccess, "fwht_fork_ev");
        check_ok(cudaEventCreateWithFlags(&msc.fwht_done_ev, cudaEventDisableTiming) == cudaSuccess, "fwht_done_ev");
        for (int k = 0; k < 4; ++k) {
            check_ok(cudaStreamCreateWithFlags(&msc.aux_s[k], cudaStreamNonBlocking) == cudaSuccess, "aux_s");
            check_ok(cudaEventCreateWithFlags(&msc.join_ev[k], cudaEventDisableTiming) == cudaSuccess, "join_ev");
        }

        // MoE HMMA.884 tiled scratch
        const int max_slots = moe_slots_max(maxN);
        msc.total_slots   = reinterpret_cast<int*>(dev_alloc(sizeof(int)));
        msc.order         = reinterpret_cast<int*>(dev_alloc(size_t(max_slots) * sizeof(int)));
        msc.where         = reinterpret_cast<int*>(dev_alloc(size_t(maxN) * 8 * sizeof(int)));
        msc.slot_le       = reinterpret_cast<int*>(dev_alloc(size_t(max_slots) * sizeof(int)));
        msc.gu_jobs       = reinterpret_cast<MoeJob*>(dev_alloc(size_t(MOE_NFMTS) * MOE_MAX_JOBS_PER_FMT * sizeof(MoeJob)));
        msc.gu_plans      = reinterpret_cast<MoePlan*>(dev_alloc(size_t(MOE_NFMTS) * sizeof(MoePlan)));
        msc.dn_jobs       = reinterpret_cast<MoeJob*>(dev_alloc(size_t(MOE_NFMTS) * MOE_MAX_JOBS_PER_FMT * sizeof(MoeJob)));
        msc.dn_plans      = reinterpret_cast<MoePlan*>(dev_alloc(size_t(MOE_NFMTS) * sizeof(MoePlan)));
        msc.xr_gu_f16     = reinterpret_cast<half*>(dev_alloc(size_t(maxN) * 2048 * sizeof(half)));
        msc.rowscale_gu   = reinterpret_cast<float*>(dev_alloc(size_t(maxN) * sizeof(float)));
        msc.x_tile_gu     = reinterpret_cast<uint16_t*>(dev_alloc(size_t(max_slots) * 2048 * sizeof(uint16_t)));
        msc.slot_scale_gu = reinterpret_cast<float*>(dev_alloc(size_t(max_slots) * sizeof(float)));
        msc.gu_out        = reinterpret_cast<float*>(dev_alloc(size_t(max_slots) * 1024 * sizeof(float)));
        msc.x_tile_dn     = reinterpret_cast<uint16_t*>(dev_alloc(size_t(max_slots) * 512 * sizeof(uint16_t)));
        msc.slot_scale_dn = reinterpret_cast<float*>(dev_alloc(size_t(max_slots) * sizeof(float)));
        msc.y_tile_dn     = reinterpret_cast<float*>(dev_alloc(size_t(max_slots) * 2048 * sizeof(float)));

        // Screened LM Head runtime buffers (pad qz to 16 rows for Tiles=2 HMMA)
        const int maxout16 = ((maxout + 15) / 16) * 16;
        head.qz        = reinterpret_cast<half*>(dev_alloc(size_t(maxout16) * 2048 * sizeof(half)));
        head.in_meta   = reinterpret_cast<HeadMeta*>(dev_alloc(size_t(maxout) * sizeof(HeadMeta)));
        head.score     = reinterpret_cast<float*>(dev_alloc(size_t(maxout) * 124160 * sizeof(float)));
        head.radius    = reinterpret_cast<float*>(dev_alloc(size_t(maxout) * 124160 * sizeof(float)));
        head.pivot     = reinterpret_cast<int*>(dev_alloc(size_t(maxout) * sizeof(int)));
        head.lower     = reinterpret_cast<float*>(dev_alloc(size_t(maxout) * sizeof(float)));
        head.screen_s2 = reinterpret_cast<float*>(dev_alloc(size_t(maxout) * sizeof(float)));
        head.count     = reinterpret_cast<int*>(dev_alloc(size_t(maxout) * sizeof(int)));
        head.list      = reinterpret_cast<int*>(dev_alloc(size_t(maxout) * 124160 * sizeof(int)));
        head.x_rot_all = reinterpret_cast<float*>(dev_alloc(size_t(head.n_buckets) * maxout * 2048 * sizeof(float)));
        head.parts     = reinterpret_cast<Top2*>(dev_alloc(size_t(maxout) * 128 * sizeof(Top2)));
        head.best      = reinterpret_cast<Top2*>(dev_alloc(size_t(maxout) * sizeof(Top2)));

        cudaError_t se = cudaStreamSynchronize(s);
        if (se != cudaSuccess) throw std::runtime_error(string("lamq load sync: ") + cudaGetErrorString(se));
        fprintf(stderr, "lamq rank=%d weights_mib=%.2f total_lamq_mib=%.2f mtp=%d fp16_dense=1 screen_head=1\n",
                rank, double(w_mib) / 1048576.0, double(weight_bytes) / 1048576.0, int(has_mtp));
    }
};

} } // namespace vf::lamq
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
