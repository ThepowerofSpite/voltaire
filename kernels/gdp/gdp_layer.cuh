// Complete GDP mixer (K3 stage B + layer forward) for Mistral 5 Nano, reusable
// by the engine for any GDP layer of either model: every size, count and
// format is a field of GdpLayerArgs or a template/policy parameter supplied by
// the caller.
//
// Reference order (arch.py GDP.forward + Weights.read/write):
//   residual read (BF16 factors, fixed order) -> RMSNorm -> wq/wk/wv (lm8 dense)
//   -> w_decay/w_beta (plain BF16 linear) -> log_decay / sigmoid beta
//   -> causal conv (kernel CK) + SiLU (BF16 rounding point) -> recurrence
//   -> output gate * SiLU -> grouped RMSNorm (per head) -> wo_gate (lm8)
//   -> wo (lm8) -> residual write (FP32 branches, BF16 store).
//
// The mixer itself does residual read/write of the attention branch; FFN /
// MoE blocks are the caller's next step (a full ordinary block can be built
// from vf_residual_read/write + vf_rms_norm + dense + FFN activation).
#pragma once
#define VF_GDP_LAYER_VERSION 2026121802
#include "../common/common.cuh"
#include "../dense/dense.cuh"
#include "gdp_recurrence.cuh"

struct GdpRotSpec {
  const int8_t* signs = nullptr;   // [K] device, +1/-1
  const int8_t* paleyB = nullptr;  // P*P int8 if !p_pow2, else null
  int H = 0, P = 0;                // Hadamard factors of K = H*P
  int p_pow2 = 1;
};

struct GdpLayerArgs {
  // ---- sizes ----
  int B = 0, T = 0;              // tokens = B*T
  int D = 0;                     // model dim (hidden)
  int H = 0;                     // linear heads
  int K = 0;                     // key dim
  int V = 0;                     // value dim
  int R = 0;                     // Householder product steps
  int conv_k = 4;                // causal conv width (>= 2)
  int S = 0;                     // residual streams
  float norm_eps = 1e-5f;
  float max_forget = 0.1f;
  int conv_t_chunk = 64;         // tokens per conv block
  int rec_cols = 2;              // recurrence COLS
  int y_bf16_round = 1;          // round fp32 recurrence y to BF16 before the
                                 // gate (reference delta_product .to(v.dtype))
  int fused_decode = 1;          // T=1: use the 4-launch fused decode path
                                 // when supported; 0 = unfused reference
  // ---- weights / constants (device) ----
  const uint16_t* attn_norm_w = nullptr;    // bf16 [D]
  const uint16_t* read_logit = nullptr;     // bf16 [S]
  const uint16_t* write_logit = nullptr;    // bf16 [S]
  const uint16_t* retention_logit = nullptr;// bf16 [S]
  DenseWeight wq, wk, wv, wo_gate, wo;      // rows/cols/rate + compressed buffers
  GdpRotSpec rot_wq, rot_wk, rot_wv, rot_wo_gate, rot_wo;
  const uint16_t* w_decay_w = nullptr;      // bf16 [H, D]
  const uint16_t* w_beta_w = nullptr;       // bf16 [H*R, D]
  const uint16_t* a_log = nullptr;          // bf16 [H]
  const uint16_t* dt_bias = nullptr;        // bf16 [H]
  const uint16_t* conv_w = nullptr;         // bf16 [C, conv_k], C = Cq+Ck+Cv
  const uint16_t* o_norm_w = nullptr;       // bf16 [H*V]
  // ---- state (in/out) ----
  uint16_t* window = nullptr;    // bf16 [B, conv_k-1, C]
  float* state = nullptr;        // fp32 [B, H, K, V], updated in place
  // ---- io ----
  const uint16_t* streams_in = nullptr;  // bf16 [B*T, S, D]
  uint16_t* streams_out = nullptr;       // bf16 [B*T, S, D], may alias streams_in
  uint16_t* update_out = nullptr;        // bf16 [B*T, D] (wo output)
  // ---- workspace ----
  void* workspace = nullptr;
  size_t workspace_bytes = 0;
};

// ---------------------------------------------------------------------------
// stage B kernels
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint2 vf_ld4(uint2 v) { return v; }

template <int CK>
__global__ void __launch_bounds__(256)
vf_gdp_conv_kernel(const uint16_t* __restrict__ qkv,   // [B*T, C] raw bf16
                   const uint16_t* __restrict__ convw, // [C, CK] bf16
                   const uint16_t* __restrict__ win,   // [B, CK-1, C] bf16
                   float* __restrict__ y_q, float* __restrict__ y_k,
                   float* __restrict__ y_v, int B, int T, int C, int Cq, int Ck,
                   int Cv, int t_chunk) {
  const int b = blockIdx.z;
  const int t0 = blockIdx.y * t_chunk;
  const int t1 = min(T, t0 + t_chunk);
  if (t0 >= T) return;
  const int c = (blockIdx.x * 256 + threadIdx.x) * 4;  // 4 channels per thread
  if (c >= C) return;
  float* ybase;
  int ystride, ycl;
  if (c < Cq) {
    ybase = y_q; ystride = Cq; ycl = c;
  } else if (c < Cq + Ck) {
    ybase = y_k; ystride = Ck; ycl = c - Cq;
  } else {
    ybase = y_v; ystride = Cv; ycl = c - Cq - Ck;
  }
  float w[4][CK];
#pragma unroll
  for (int u = 0; u < 4; u++)
#pragma unroll
    for (int j = 0; j < CK; j++)
      w[u][j] = vf_bf16_to_f32(convw[(size_t)(c + u) * CK + j]);

  auto load4f = [&](int r, float out[4]) {
    const uint16_t* src;
    if (r < 0)
      src = win + ((size_t)b * (CK - 1) + (CK - 1 + r)) * C + c;
    else
      src = qkv + ((size_t)(b * T + r)) * C + c;
    const uint2 raw = *reinterpret_cast<const uint2*>(src);
    const uint32_t v[2] = {raw.x, raw.y};
#pragma unroll
    for (int p = 0; p < 2; p++) {
      out[2 * p] = vf_bf16_to_f32((uint16_t)(v[p] & 0xFFFF));
      out[2 * p + 1] = vf_bf16_to_f32((uint16_t)(v[p] >> 16));
    }
  };
  float p[CK - 1][4];
#pragma unroll
  for (int j = 0; j < CK - 1; j++) load4f(t0 - (CK - 1) + j, p[j]);
  for (int t = t0; t < t1; t++) {
    float cur[4];
    load4f(t, cur);
    float sr[4];
#pragma unroll
    for (int u = 0; u < 4; u++) {
      float s = w[u][CK - 1] * cur[u];
#pragma unroll
      for (int j = 0; j < CK - 1; j++) s = fmaf(w[u][j], p[j][u], s);
      const float yv = s / (1.f + expf(-s));  // SiLU in FP32
      const uint16_t bf = vf_bf16_rne(yv);    // reference BF16 rounding point
      sr[u] = vf_bf16_to_f32(bf);
    }
    *reinterpret_cast<float4*>(ybase + ((size_t)(b * T + t)) * ystride + ycl) =
        make_float4(sr[0], sr[1], sr[2], sr[3]);
#pragma unroll
    for (int j = 0; j < CK - 2; j++)
#pragma unroll
      for (int u = 0; u < 4; u++) p[j][u] = p[j + 1][u];
#pragma unroll
    for (int u = 0; u < 4; u++) p[CK - 2][u] = cur[u];
  }
}

template <int CK>
__global__ void __launch_bounds__(256)
vf_gdp_window_kernel(const uint16_t* __restrict__ qkv, uint16_t* __restrict__ win,
                     int B, int T, int C) {
  // In-place safe: output row j reads old window row idx = T+j (>= j+1).
  const int b = blockIdx.y;
  const int c = (blockIdx.x * 256 + threadIdx.x) * 4;
  if (c >= C) return;
#pragma unroll
  for (int j = 0; j < CK - 1; j++) {
    const int idx = T + j;
    const uint16_t* src =
        (idx < CK - 1)
            ? (win + ((size_t)b * (CK - 1) + idx) * C + c)
            : (qkv + ((size_t)(b * T + (idx - (CK - 1)))) * C + c);
    uint16_t* dst = win + ((size_t)b * (CK - 1) + j) * C + c;
    *reinterpret_cast<uint2*>(dst) = *reinterpret_cast<const uint2*>(src);
  }
}

__global__ void vf_gdp_log_decay_kernel(const uint16_t* __restrict__ decay,  // bf16 [N,H]
                                        const uint16_t* __restrict__ a_log,  // bf16 [H]
                                        const uint16_t* __restrict__ dt_bias,// bf16 [H]
                                        float* __restrict__ g, int N, int H) {
  const int h = blockIdx.x * blockDim.x + threadIdx.x;
  const int row = blockIdx.y;
  if (h >= H || row >= N) return;
  const float d = vf_bf16_to_f32(decay[(size_t)row * H + h]);
  const float a = vf_bf16_to_f32(a_log[h]);
  const float dtb = vf_bf16_to_f32(dt_bias[h]);
  const float x = d + dtb;
  const float sp = (x > 20.f) ? x : log1pf(expf(x));  // torch softplus default
  g[(size_t)row * H + h] = -expf(a) * sp;
}

__global__ void vf_gdp_beta_sigmoid_kernel(const uint16_t* __restrict__ bf,
                                           float* __restrict__ out, size_t n) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n;
       i += (size_t)blockDim.x * gridDim.x)
    out[i] = vf_sigmoid(vf_bf16_to_f32(bf[i]));
}

// y [N, H, V] FP32 (recurrence output, reference FP32) * SiLU(gate bf16) ->
// grouped RMSNorm over V with weight [H*V] -> bf16 [N, H*V].
__global__ void __launch_bounds__(256)
vf_gdp_gate_norm_kernel(const float* __restrict__ y,
                        const uint16_t* __restrict__ gate,
                        const uint16_t* __restrict__ w,
                        uint16_t* __restrict__ out, int H, int V, float eps,
                        int y_bf16_round) {
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  const int h = blockIdx.y * 8 + wid;
  if (h >= H) return;
  const size_t tok = blockIdx.x;
  const float* yp = y + (tok * H + h) * V;
  const uint16_t* gp = gate + tok * (size_t)H * V + (size_t)h * V;
  const uint16_t* wp = w + (size_t)h * V;
  uint16_t* op = out + tok * (size_t)H * V + (size_t)h * V;
  float z[8];
  float ss = 0.f;
#pragma unroll
  for (int k = 0; k < 8; k++) {
    const int v = lane + 32 * k;
    if (v < V) {
      const float gv = vf_bf16_to_f32(gp[v]);
      const float gs = gv / (1.f + expf(-gv));
      const float yv = y_bf16_round
                           ? vf_bf16_to_f32(vf_bf16_rne(yp[v]))
                           : yp[v];
      z[k] = yv * gs;
      ss = fmaf(z[k], z[k], ss);
    } else {
      z[k] = 0.f;
    }
  }
  ss = vf_warp_sum(ss);
  const float inv = rsqrtf(ss / (float)V + eps);
#pragma unroll
  for (int k = 0; k < 8; k++) {
    const int v = lane + 32 * k;
    if (v < V) op[v] = vf_bf16_rne(z[k] * inv * vf_bf16_to_f32(wp[v]));
  }
}

// ---------------------------------------------------------------------------
// host launch wrappers
// ---------------------------------------------------------------------------
inline bool vf_gdp_conv_launch(const uint16_t* qkv, const uint16_t* convw,
                               const uint16_t* win, float* y_q, float* y_k,
                               float* y_v, int B, int T, int C, int Cq, int Ck,
                               int Cv, int CK, int t_chunk, cudaStream_t st = 0) {
  if ((Cq % 4) || (Ck % 4) || (Cv % 4) || (C % 4)) return false;
  const dim3 grid((C + 1023) / 1024, (T + t_chunk - 1) / t_chunk, B);
#define VF_CONV_CASE(K_)                                                       \
  if (CK == K_) {                                                              \
    vf_gdp_conv_kernel<K_><<<grid, 256, 0, st>>>(qkv, convw, win, y_q, y_k,    \
                                                 y_v, B, T, C, Cq, Ck, Cv,     \
                                                 t_chunk);                     \
    VF_CUDA_CHECK(cudaGetLastError());                                         \
    return true;                                                               \
  }
  VF_CONV_CASE(2) VF_CONV_CASE(3) VF_CONV_CASE(4) VF_CONV_CASE(5) VF_CONV_CASE(8)
#undef VF_CONV_CASE
  return false;
}

inline bool vf_gdp_window_launch(const uint16_t* qkv, uint16_t* win, int B,
                                 int T, int C, int CK, cudaStream_t st = 0) {
  if (C % 4) return false;
  const dim3 grid((C + 1023) / 1024, B);
#define VF_WIN_CASE(K_)                                                        \
  if (CK == K_) {                                                              \
    vf_gdp_window_kernel<K_><<<grid, 256, 0, st>>>(qkv, win, B, T, C);         \
    VF_CUDA_CHECK(cudaGetLastError());                                         \
    return true;                                                               \
  }
  VF_WIN_CASE(2) VF_WIN_CASE(3) VF_WIN_CASE(4) VF_WIN_CASE(5) VF_WIN_CASE(8)
#undef VF_WIN_CASE
  return false;
}

inline void vf_gdp_log_decay_launch(const uint16_t* decay, const uint16_t* a_log,
                                    const uint16_t* dt_bias, float* g, int N,
                                    int H, cudaStream_t st = 0) {
  dim3 grid((H + 255) / 256, N);
  vf_gdp_log_decay_kernel<<<grid, 256, 0, st>>>(decay, a_log, dt_bias, g, N, H);
}

inline void vf_gdp_beta_sigmoid_launch(const uint16_t* bf, float* out, size_t n,
                                       cudaStream_t st = 0) {
  const int blocks = (int)std::min<size_t>((n + 255) / 256, 4096);
  vf_gdp_beta_sigmoid_kernel<<<blocks, 256, 0, st>>>(bf, out, n);
}

inline bool vf_gdp_gate_norm_launch(const float* y, const uint16_t* gate,
                                    const uint16_t* w, uint16_t* out, int N,
                                    int H, int V, float eps, int y_bf16_round = 1,
                                    cudaStream_t st = 0) {
  if (V > 256) return false;
  dim3 grid(N, (H + 7) / 8);
  vf_gdp_gate_norm_kernel<<<grid, 256, 0, st>>>(y, gate, w, out, H, V, eps,
                                                y_bf16_round);
  VF_CUDA_CHECK(cudaGetLastError());
  return true;
}

// ---------------------------------------------------------------------------
// workspace map
// ---------------------------------------------------------------------------
inline size_t vf_gdp_align256(size_t x) { return (x + 255) & ~(size_t)255; }

struct GdpWorkspace {
  uint16_t* x_raw;   // [N, D] bf16
  uint16_t* x;       // [N, D] bf16 (after RMSNorm)
  __half* z;         // [N, max(D, H*V, H*K)] fp16 (rotated activation)
  float* rowscale;   // [N]
  uint16_t* qkv;     // [N, C] bf16
  float* y_q;        // [N, Cq] FP32 (BF16-rounded conv outputs)
  float* y_k;        // [N, Ck] FP32
  float* y_v;        // [N, Cv] FP32
  uint16_t* gate;    // [N, H*V] bf16
  uint16_t* z_norm;  // [N, H*V] bf16
  uint16_t* decay_b; // [N, H] bf16
  uint16_t* beta_b;  // [N, H*R] bf16
  float* g;          // [N, H] fp32
  float* beta;       // [N, H*R] fp32
  float* y32;        // [N, H*V] fp32
  float* norms;      // [N*H, 4] fp32 q/k inverse norms for prefill recurrence
};

inline size_t vf_gdp_workspace_map(void* base, const GdpLayerArgs& a,
                                   GdpWorkspace* w, bool assign) {
  const size_t N = (size_t)a.B * a.T;
  const size_t Cq = (size_t)a.H * a.K;
  const size_t Ck = (size_t)a.H * a.R * a.K;
  const size_t Cv = (size_t)a.H * a.R * a.V;
  const size_t C = Cq + Ck + Cv;
  const size_t HV = (size_t)a.H * a.V;
  const size_t zcols = std::max({(size_t)a.D, HV, Cq});
  size_t off = 0;
  auto take = [&](size_t bytes) -> void* {
    off = vf_gdp_align256(off);
    void* p = (void*)((char*)base + off);
    off += bytes;
    return p;
  };
  if (assign) w->x_raw = (uint16_t*)take(N * a.D * 2);
  else take(N * a.D * 2);
  if (assign) w->x = (uint16_t*)take(N * a.D * 2);
  else take(N * a.D * 2);
  if (assign) w->z = (__half*)take(N * zcols * 2);
  else take(N * zcols * 2);
  if (assign) w->rowscale = (float*)take(N * 4);
  else take(N * 4);
  if (assign) w->qkv = (uint16_t*)take(N * C * 2);
  else take(N * C * 2);
  if (assign) w->y_q = (float*)take(N * Cq * 4);
  else take(N * Cq * 4);
  if (assign) w->y_k = (float*)take(N * Ck * 4);
  else take(N * Ck * 4);
  if (assign) w->y_v = (float*)take(N * Cv * 4);
  else take(N * Cv * 4);
  if (assign) w->gate = (uint16_t*)take(N * HV * 2);
  else take(N * HV * 2);
  if (assign) w->z_norm = (uint16_t*)take(N * HV * 2);
  else take(N * HV * 2);
  if (assign) w->decay_b = (uint16_t*)take(N * a.H * 2);
  else take(N * a.H * 2);
  if (assign) w->beta_b = (uint16_t*)take(N * a.H * a.R * 2);
  else take(N * a.H * a.R * 2);
  if (assign) w->g = (float*)take(N * a.H * 4);
  else take(N * a.H * 4);
  if (assign) w->beta = (float*)take(N * a.H * a.R * 4);
  else take(N * a.H * a.R * 4);
  if (assign) w->y32 = (float*)take(N * HV * 4);
  else take(N * HV * 4);
  if (assign) w->norms = (float*)take(N * a.H * 4 * 4);
  else take(N * a.H * 4 * 4);
  return off;
}

inline size_t vf_gdp_mixer_workspace_bytes(const GdpLayerArgs& a) {
  return vf_gdp_workspace_map(nullptr, a, nullptr, false);
}

inline void vf_gdp_dense_proj(const DenseWeight& W, const GdpRotSpec& rot,
                              const uint16_t* x, int N, __half* z,
                              float* rowscale, void* out, int out_ld, int out_off,
                              bool out_f32, cudaStream_t st) {
  vf_dense_rotate_launch(x, z, rowscale, N, W.cols, rot.signs, rot.paleyB,
                         rot.H, rot.P, rot.p_pow2 != 0, st);
  if (vf_dense_decode_fits(W, N)) {
    if (!vf_dense_decode_launch(W, z, rowscale, out, N, out_f32, out_ld, out_off, st))
      vf_dense_prefill_launch(W, z, rowscale, out, N, out_f32, out_ld, out_off, st);
  } else if (vf_dense_wmma16_fits(W, N)) {
    vf_dense_wmma16_launch(W, z, rowscale, out, N, out_f32, out_ld, out_off, st);
  } else {
    vf_dense_prefill_launch(W, z, rowscale, out, N, out_f32, out_ld, out_off, st);
  }
}

#include "gdp_decode_fused.cuh"
#include "gdp_split.cuh"

static_assert(VF_GDP_LAYER_VERSION == VF_GDP_RECURRENCE_VERSION &&
                  VF_GDP_LAYER_VERSION == VF_GDP_FUSED_VERSION,
              "GDP mixer files are from different sets (layer/recurrence/fused)");

// ---------------------------------------------------------------------------
// full mixer forward
// ---------------------------------------------------------------------------
inline bool vf_gdp_mixer_forward(const GdpLayerArgs& a, cudaStream_t st = 0) {
  const int N = a.B * a.T;
  const int Cq = a.H * a.K, Ck = a.H * a.R * a.K, Cv = a.H * a.R * a.V;
  const int C = Cq + Ck + Cv;
  const int HV = a.H * a.V;
  if (a.conv_k < 2 || a.V > 256) return false;
  if (a.wq.rows != Cq || a.wq.cols != a.D || a.wk.cols != a.D ||
      a.wv.cols != a.D || a.wo_gate.rows != HV || a.wo_gate.cols != a.D ||
      a.wo.rows != a.D || a.wo.cols != HV)
    return false;
  const size_t need = vf_gdp_mixer_workspace_bytes(a);
  if (!a.workspace || a.workspace_bytes < need) return false;
  GdpWorkspace w;
  vf_gdp_workspace_map(a.workspace, a, &w, true);
  if (a.fused_decode && a.T == 1 && vf_gdp_split_takes(a, a.B))
    return vf_gdp_split_step(a, w, st);
  if (a.fused_decode && a.T == 1 && vf_gdp_fused_supported(a))
    return vf_gdp_mixer_decode_fused(a, w, st);

  // 1. residual read -> RMSNorm
  vf_residual_read(a.streams_in, a.read_logit, w.x_raw, N, a.S, a.D, st);
  vf_rms_norm(w.x_raw, a.attn_norm_w, w.x, N, a.D, a.norm_eps, st);
  // 2. projections wq/wk/wv into qkv [N, C] (concatenated columns)
  vf_gdp_dense_proj(a.wq, a.rot_wq, w.x, N, w.z, w.rowscale, w.qkv, C, 0, false, st);
  vf_gdp_dense_proj(a.wk, a.rot_wk, w.x, N, w.z, w.rowscale, w.qkv, C, Cq, false, st);
  vf_gdp_dense_proj(a.wv, a.rot_wv, w.x, N, w.z, w.rowscale, w.qkv, C, Cq + Ck, false, st);
  // 3. w_decay / w_beta plain BF16 linear -> log decay, beta
  vf_bf16_linear(w.x, a.w_decay_w, w.decay_b, N, a.H, a.D, st);
  vf_bf16_linear(w.x, a.w_beta_w, w.beta_b, N, a.H * a.R, a.D, st);
  vf_gdp_log_decay_launch(w.decay_b, a.a_log, a.dt_bias, w.g, N, a.H, st);
  vf_gdp_beta_sigmoid_launch(w.beta_b, w.beta, (size_t)N * a.H * a.R, st);
  // 4. conv + SiLU front end per section, then window update from raw qkv
  const int tchunk = a.conv_t_chunk > 0 ? a.conv_t_chunk : 256;
  if (!vf_gdp_conv_launch(w.qkv, a.conv_w, a.window, w.y_q, w.y_k, w.y_v, a.B,
                          a.T, C, Cq, Ck, Cv, a.conv_k, tchunk, st))
    return false;
  if (!vf_gdp_window_launch(w.qkv, a.window, a.B, a.T, C, a.conv_k, st))
    return false;
  // 5. recurrence (FP32 y for the reference gate path)
  {
    GdpRecurrenceArgs ra;
    ra.q = w.y_q;
    ra.k = w.y_k;
    ra.v = w.y_v;
    ra.g = w.g;
    ra.beta = w.beta;
    ra.state_in = a.state;
    ra.state_out = a.state;
    ra.y = nullptr;
    ra.y32 = w.y32;
    ra.y_f32 = true;
    ra.B = a.B;
    ra.T = a.T;
    ra.H = a.H;
    ra.K = a.K;
    ra.V = a.V;
    ra.R = a.R;
    ra.cols = a.rec_cols;
    if (a.T > 1 && a.R <= 3 && vf_gdp_norms_fits(a.K) &&
        vf_gdp_norms_launch(w.y_q, w.y_k, w.norms, N, a.H, a.K, a.R, st))
      ra.norms = w.norms;
    if (!vf_gdp_recurrence_launch(ra, st)) return false;
  }
  // 6. output gate (wo_gate) + grouped RMSNorm
  vf_gdp_dense_proj(a.wo_gate, a.rot_wo_gate, w.x, N, w.z, w.rowscale, w.gate,
                    HV, 0, false, st);
  if (!vf_gdp_gate_norm_launch(w.y32, w.gate, a.o_norm_w, w.z_norm, N, a.H, a.V,
                               a.norm_eps, a.y_bf16_round, st))
    return false;
  // 7. wo -> update, then residual write of the attention branch
  vf_gdp_dense_proj(a.wo, a.rot_wo, w.z_norm, N, w.z, w.rowscale, a.update_out,
                    a.D, 0, false, st);
  vf_residual_write(a.streams_in, a.update_out, a.write_logit, a.retention_logit,
                    a.max_forget, a.streams_out, N, a.S, a.D, st);
  return true;
}
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
