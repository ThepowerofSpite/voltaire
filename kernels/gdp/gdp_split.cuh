// The delta-rule mixer's decode step and pass with the rotations in launches of their own, for 1 to 32 rows (a row: one new token of one conversation).
// Included by gdp_layer.cuh after gdp_decode_fused.cuh. On; VF_GDP_SPLIT=0 turns it off. It takes every step and pass of at most 32 rows.
// The kernels are m5-gdp's (kernels/gdp2/gdp_decode_fused.cuh, split path); m5-mad put them beside the accepted ones. Differences from gdp2: names; vsh has a place for each of the
// three keys; rotated inputs lie in y_k and norms, which a step does not use, so the workspace is the old one; the pass with drafts uses them too.
// Same bits as the accepted kernels up to 8 rows: every output row is summed by one warp over the same lanes in the same order. Above 8 rows the bits stay those of up to 8 rows
// (the accepted path takes the prefill kernels there, with other bits).
// Why it is faster: the accepted kernel computes read, norm and rotation again in each of its 80 blocks; here 4 blocks a row do it once. From 5 rows on a warp also does two output rows at a time.
#pragma once
#include <atomic>
inline bool& vf_gdp_split_on() { static bool v = [] { const char* e = getenv("VF_GDP_SPLIT"); return !(e && *e == '0' && !e[1]); }(); return v; }
inline std::atomic<size_t> vf_gdp_split_steps{0}, vf_gdp_split_passes{0};       // launched so far, one for each block; two host threads count
constexpr int VF_GDP_SPLIT_ROWS = 32;

__device__ __forceinline__ uint4 vf_ld_cs_u4(const void* p) {
  uint4 v;
  asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

// Half-layout single-row kernel (used by the split path for B=1).
template <int MMAX>
__device__ __forceinline__ void vf_fused_dense_row_half_lm8(
    const uint8_t* __restrict__ cw, int K, int lane, const float* tab,
    const __half* zh, const float* zscale, const uint16_t* __restrict__ scales,
    int row, uint16_t* __restrict__ out, int out_ld, int out_off, int M) {
  float acc0[MMAX], acc1[MMAX];
#pragma unroll
  for (int m = 0; m < MMAX; m++) { acc0[m] = 0.f; acc1[m] = 0.f; }
  const int nblk = K >> 9;
  uint4 raw = vf_ld_cs_u4(cw + lane * 16);
  for (int bi = 0; bi < nblk; bi++) {
    const int base = bi << 9;
    uint4 next = raw;
    if (bi + 1 < nblk)
      next = vf_ld_cs_u4(cw + ((bi + 1) << 9) + lane * 16);
    float w[16];
    vf_decode16_lm8_raw(raw, tab, w);
#pragma unroll
    for (int m = 0; m < MMAX; m++) {
      if (m < M) {
        const __half2* xp = reinterpret_cast<const __half2*>(zh + m * K + base);
#pragma unroll
        for (int jp = 0; jp < 8; jp++) {
          const float2 f = __half22float2(xp[jp * 32 + lane]);
          acc0[m] = fmaf(w[2 * jp], f.x, acc0[m]);
          acc1[m] = fmaf(w[2 * jp + 1], f.y, acc1[m]);
        }
      }
    }
    raw = next;
  }
  float sum[MMAX];
#pragma unroll
  for (int m = 0; m < MMAX; m++) {
    float v = acc0[m] + acc1[m];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    sum[m] = v;
  }
  if (lane == 0) {
    const float sc = __half2float(*reinterpret_cast<const __half*>(&scales[row]));
    for (int m = 0; m < M; m++)
      out[(size_t)m * out_ld + out_off + row] = vf_bf16_rne(sum[m] * sc * zscale[m]);
  }
}

// Two output rows per warp (M > 1): shares the activation half2 load and
// conversion across the two rows; weights/accumulators stay per row.  Same
// per-row FMA/decode order as vf_fused_dense_row_lm8.
template <int MMAX>
__device__ __forceinline__ void vf_fused_dense_rows2_lm8(
    const uint8_t* __restrict__ cw0, const uint8_t* __restrict__ cw1, int K,
    int lane, const float* tab, const __half* zh, const float* zscale,
    const uint16_t* __restrict__ scales, int row0, int row1,
    uint16_t* __restrict__ out, int out_ld, int out_off, int M) {
  float a00[MMAX], a01[MMAX], a10[MMAX], a11[MMAX];
#pragma unroll
  for (int m = 0; m < MMAX; m++) { a00[m] = a01[m] = a10[m] = a11[m] = 0.f; }
  const int nblk = K >> 9;
  uint4 raw0 = vf_ld_cs_u4(cw0 + lane * 16);
  uint4 raw1 = vf_ld_cs_u4(cw1 + lane * 16);
  for (int bi = 0; bi < nblk; bi++) {
    const int base = bi << 9;
    uint4 next0 = raw0, next1 = raw1;
    if (bi + 1 < nblk) {
      next0 = vf_ld_cs_u4(cw0 + ((bi + 1) << 9) + lane * 16);
      next1 = vf_ld_cs_u4(cw1 + ((bi + 1) << 9) + lane * 16);
    }
    float w0[16], w1[16];
    vf_decode16_lm8_raw(raw0, tab, w0);
    vf_decode16_lm8_raw(raw1, tab, w1);
#pragma unroll
    for (int m = 0; m < MMAX; m++) {
      if (m < M) {
        const __half2* xp = reinterpret_cast<const __half2*>(zh + m * K + base);
#pragma unroll
        for (int jp = 0; jp < 8; jp++) {
          const float2 f = __half22float2(xp[jp * 32 + lane]);
          a00[m] = fmaf(w0[2 * jp], f.x, a00[m]);
          a01[m] = fmaf(w0[2 * jp + 1], f.y, a01[m]);
          a10[m] = fmaf(w1[2 * jp], f.x, a10[m]);
          a11[m] = fmaf(w1[2 * jp + 1], f.y, a11[m]);
        }
      }
    }
    raw0 = next0;
    raw1 = next1;
  }
  float sum0[MMAX], sum1[MMAX];
#pragma unroll
  for (int m = 0; m < MMAX; m++) {
    float v0 = a00[m] + a01[m], v1 = a10[m] + a11[m];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      v0 += __shfl_xor_sync(0xffffffffu, v0, o);
      v1 += __shfl_xor_sync(0xffffffffu, v1, o);
    }
    sum0[m] = v0; sum1[m] = v1;
  }
  if (lane == 0) {
    const float sc0 = __half2float(*reinterpret_cast<const __half*>(&scales[row0]));
    const float sc1 = __half2float(*reinterpret_cast<const __half*>(&scales[row1]));
    for (int m = 0; m < M; m++) {
      out[(size_t)m * out_ld + out_off + row0] = vf_bf16_rne(sum0[m] * sc0 * zscale[m]);
      out[(size_t)m * out_ld + out_off + row1] = vf_bf16_rne(sum1[m] * sc1 * zscale[m]);
    }
  }
}


// conv and window update, recurrence, gate and norm: one block per conversation and head
template <int CK>
__global__ void __launch_bounds__(256, 3)
vf_gdp_split_recgate_kernel(const uint16_t* __restrict__ qkv,
                             uint16_t* __restrict__ window,
                             const uint16_t* __restrict__ convw,
                             const float* __restrict__ g,
                             const float* __restrict__ beta,
                             float* __restrict__ state,
                             const uint16_t* __restrict__ gate,
                             const uint16_t* __restrict__ o_norm_w,
                             float* __restrict__ y32,
                             uint16_t* __restrict__ z_norm, int B, int H,
                             int Cq, int Ck, int Cv, int C, float eps,
                             int y_bf16_round) {
  constexpr int K_T = 128, V_T = 64, R_T = 3, COLS = 8, RPL = K_T / 32;
  constexpr int LOCAL = K_T * (1 + R_T) + R_T * V_T;  // 704 channels per head
  const int h = blockIdx.x, b = blockIdx.y;
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const int c0 = wid * COLS;
  const int r0 = lane * RPL;
  __shared__ float y_s[V_T];
  __shared__ uint16_t s_raw[LOCAL];
  __shared__ uint16_t s_win[(CK - 1) * LOCAL];
  __shared__ uint16_t s_cw[LOCAL * CK];
  __shared__ float qk_sh[4 * K_T];
  __shared__ float vsh[R_T][8 * 8];  // 8 warps x COLS=8 v channels, a place for each j: a lane may still read j when lanes 0 and 1 write j+1

  const uint16_t* qrow = qkv + (size_t)b * C;
  uint16_t* wbase = window + (size_t)b * (CK - 1) * C;
  // local channel index (0..LOCAL-1) -> global channel index
  auto gch = [&](int li) -> int {
    if (li < K_T) return h * K_T + li;
    if (li < K_T * (1 + R_T)) {
      const int t = li - K_T;
      const int j = t / K_T, r = t % K_T;
      return Cq + (h * R_T + j) * K_T + r;
    }
    const int t = li - K_T * (1 + R_T);
    const int j = t / V_T, c = t % V_T;
    return Cq + Ck + (h * R_T + j) * V_T + c;
  };
  // stage raw qkv row, window rows and conv weights of this head in shared
  constexpr int LOCAL4 = LOCAL / 4;
  for (int q = tid; q < LOCAL4; q += 256) {
    const int li = q * 4;
    *reinterpret_cast<uint2*>(&s_raw[li]) =
        *reinterpret_cast<const uint2*>(qrow + gch(li));
  }
#pragma unroll
  for (int j = 0; j < CK - 1; j++)
    for (int q = tid; q < LOCAL4; q += 256) {
      const int li = q * 4;
      *reinterpret_cast<uint2*>(&s_win[j * LOCAL + li]) =
          *reinterpret_cast<const uint2*>(wbase + (size_t)j * C + gch(li));
    }
  if constexpr (CK == 4) {
    for (int ch = tid; ch < LOCAL; ch += 256)
      *reinterpret_cast<uint2*>(&s_cw[ch * 4]) =
          *reinterpret_cast<const uint2*>(convw + (size_t)gch(ch) * 4);
  } else {
    for (int i = tid; i < LOCAL * CK; i += 256) {
      const int ch = i / CK, tap = i % CK;
      s_cw[i] = convw[(size_t)gch(ch) * CK + tap];
    }
  }
  __syncthreads();

  auto conv4s = [&](int lch, float out[4]) {
    float cr[4], p[CK - 1][4], wt[4][CK];
    vf_u2_bf16x4(*reinterpret_cast<const uint2*>(&s_raw[lch]), cr);
#pragma unroll
    for (int j = 0; j < CK - 1; j++)
      vf_u2_bf16x4(*reinterpret_cast<const uint2*>(&s_win[j * LOCAL + lch]), p[j]);
#pragma unroll
    for (int u = 0; u < 4; u++)
#pragma unroll
      for (int j = 0; j < CK; j++)
        wt[u][j] = vf_bf16_to_f32(s_cw[(lch + u) * CK + j]);
#pragma unroll
    for (int u = 0; u < 4; u++) {
      float s = wt[u][CK - 1] * cr[u];
#pragma unroll
      for (int j = 0; j < CK - 1; j++) s = fmaf(wt[u][j], p[j][u], s);
      const float yv = s / (1.f + expf(-s));
      const uint16_t bf = vf_bf16_rne(yv);
      out[u] = vf_bf16_to_f32(bf);
    }
  };

  // q and the three k_j vectors: one warp per vector writes conv results to
  // shared (each lane covers 4 channels with r0=lane*4); all warps read them.
  if (wid < 1 + R_T) {
    float t[4];
    const int j = wid - 1;
    conv4s(wid == 0 ? r0 : K_T + j * K_T + r0, t);
#pragma unroll
    for (int c = 0; c < 4; c++) qk_sh[wid * K_T + r0 + c] = t[c];
  }
  __syncthreads();  // q/k shared ready; all warps done with old window rows in shared

  // ---- window update from staged shared rows (disjoint channels per warp) ----
  auto win_store4 = [&](int lch) {
    const int ch = gch(lch);
    uint2 v0, v1, vr;
    v0 = *reinterpret_cast<const uint2*>(&s_win[0 * LOCAL + lch]);
    v1 = *reinterpret_cast<const uint2*>(&s_win[1 * LOCAL + lch]);
    vr = *reinterpret_cast<const uint2*>(&s_raw[lch]);
    // CK is 2..8; general shift: rows 0..CK-2 <- old 1..CK-1, last <- raw
    // (for CK general we read shared rows into registers first)
    uint2 oldv[8];
#pragma unroll
    for (int j = 0; j < CK - 1; j++)
      oldv[j] = *reinterpret_cast<const uint2*>(&s_win[j * LOCAL + lch]);
#pragma unroll
    for (int j = 0; j < CK - 2; j++)
      *reinterpret_cast<uint2*>(wbase + (size_t)j * C + ch) = oldv[j + 1];
    *reinterpret_cast<uint2*>(wbase + (size_t)(CK - 2) * C + ch) = vr;
    (void)v0; (void)v1;
  };
  if (wid == R_T) win_store4(r0);
#pragma unroll
  for (int j = 0; j < R_T; j++)
    if (wid == j) win_store4(K_T + j * K_T + r0);
  if (lane < 2 * R_T) {
    const int j = lane >> 1, grp = lane & 1;
    win_store4(K_T * (1 + R_T) + j * V_T + c0 + grp * 4);
  }

  // ---- recurrence (single token), identical order to gdp_recurrence ----
  const size_t sbase = ((size_t)(b * H + h) * K_T + r0) * V_T + c0;
  float m_[RPL][COLS];
  {
    const float4* sp = reinterpret_cast<const float4*>(state + sbase);
#pragma unroll
    for (int i = 0; i < RPL; i++) {
      const float4 a = sp[i * (V_T / 4) + 0];
      const float4 bq = sp[i * (V_T / 4) + 1];
      m_[i][0] = a.x; m_[i][1] = a.y; m_[i][2] = a.z; m_[i][3] = a.w;
      m_[i][4] = bq.x; m_[i][5] = bq.y; m_[i][6] = bq.z; m_[i][7] = bq.w;
    }
  }

  const float qscale = rsqrtf((float)K_T);
  const size_t grow = (size_t)b * H + h;
  const float eg = expf(g[grow]);

  float qf[RPL];
#pragma unroll
  for (int i = 0; i < RPL; i++) qf[i] = qk_sh[r0 + i];
  float kn[RPL], qn[RPL];
  {
    float qs = 0.f;
#pragma unroll
    for (int i = 0; i < RPL; i++) qs = fmaf(qf[i], qf[i], qs);
    qs = vf_warp_sum(qs);
    const float iq = rsqrtf(qs + 1e-6f) * qscale;
#pragma unroll
    for (int i = 0; i < RPL; i++) qn[i] = qf[i] * iq;
  }
#pragma unroll
  for (int j = 0; j < R_T; j++) {
    float kf[RPL];
#pragma unroll
    for (int i = 0; i < RPL; i++) kf[i] = qk_sh[(1 + j) * K_T + r0 + i];
    // v conv depends only on this warp's 8 columns, not on lane: lanes 0 and 1
    // compute the two 4-channel chunks once per warp into shared.
    if (lane < 2) {
      float tv[4];
      conv4s(K_T * (1 + R_T) + j * V_T + c0 + lane * 4, tv);
#pragma unroll
      for (int c = 0; c < 4; c++) vsh[j][wid * 8 + lane * 4 + c] = tv[c];
    }
    __syncwarp();
    float ksum = 0.f;
#pragma unroll
    for (int i = 0; i < RPL; i++) ksum = fmaf(kf[i], kf[i], ksum);
    ksum = vf_warp_sum(ksum);
    const float ik = rsqrtf(ksum + 1e-6f);
#pragma unroll
    for (int i = 0; i < RPL; i++) kn[i] = kf[i] * ik;
    float pred[COLS];
#pragma unroll
    for (int c = 0; c < COLS; c++) pred[c] = 0.f;
#pragma unroll
    for (int i = 0; i < RPL; i++)
#pragma unroll
      for (int c = 0; c < COLS; c++) pred[c] = fmaf(m_[i][c], kn[i], pred[c]);
    vf_warp_sum_n<COLS>(pred);
    if (j == 0) {
#pragma unroll
      for (int c = 0; c < COLS; c++) pred[c] *= eg;
    }
    const float bj = beta[grow * R_T + j];
    float delta[COLS];
#pragma unroll
    for (int c = 0; c < COLS; c++) {
      const float vv = vsh[j][wid * 8 + c];
      const float vin = (c0 + c < V_T) ? vv : 0.f;
      delta[c] = bj * (vin - pred[c]);
    }
    const float gf = (j == 0) ? eg : 1.f;
#pragma unroll
    for (int i = 0; i < RPL; i++)
#pragma unroll
      for (int c = 0; c < COLS; c++)
        m_[i][c] = fmaf(kn[i], delta[c], gf * m_[i][c]);
  }
  float out[COLS];
#pragma unroll
  for (int c = 0; c < COLS; c++) out[c] = 0.f;
#pragma unroll
  for (int i = 0; i < RPL; i++)
#pragma unroll
    for (int c = 0; c < COLS; c++) out[c] = fmaf(m_[i][c], qn[i], out[c]);
  vf_warp_sum_n<COLS>(out);
  if (lane == 0) {
    float* yp = y32 + (size_t)b * H * V_T + (size_t)h * V_T + c0;
#pragma unroll
    for (int c = 0; c < COLS; c++) {
      if (c0 + c < V_T) {
        yp[c] = out[c];
        y_s[c0 + c] = out[c];
      }
    }
  }
  {
    float4* sp = reinterpret_cast<float4*>(state + sbase);
#pragma unroll
    for (int i = 0; i < RPL; i++) {
      sp[i * (V_T / 4) + 0] = make_float4(m_[i][0], m_[i][1], m_[i][2], m_[i][3]);
      sp[i * (V_T / 4) + 1] = make_float4(m_[i][4], m_[i][5], m_[i][6], m_[i][7]);
    }
  }
  __syncthreads();

  // ---- gate * SiLU + grouped RMSNorm (warp 0, one head, V=64) ----
  if (wid == 0) {
    const uint16_t* gp = gate + (size_t)b * H * V_T + (size_t)h * V_T;
    const uint16_t* wp = o_norm_w + (size_t)h * V_T;
    uint16_t* op = z_norm + (size_t)b * H * V_T + (size_t)h * V_T;
    float z[2];
    float ss = 0.f;
#pragma unroll
    for (int k = 0; k < 2; k++) {
      const int v = lane + 32 * k;
      if (v < V_T) {
        const float gv = vf_bf16_to_f32(gp[v]);
        const float gs = gv / (1.f + expf(-gv));
        const float yv = y_bf16_round ? vf_bf16_to_f32(vf_bf16_rne(y_s[v])) : y_s[v];
        z[k] = yv * gs;
        ss = fmaf(z[k], z[k], ss);
      } else {
        z[k] = 0.f;
      }
    }
    ss = vf_warp_sum(ss);
    const float inv = rsqrtf(ss / (float)V_T + eps);
#pragma unroll
    for (int k = 0; k < 2; k++) {
      const int v = lane + 32 * k;
      if (v < V_T) op[v] = vf_bf16_rne(z[k] * inv * vf_bf16_to_f32(wp[v]));
    }
  }
}

struct VfSplitRotIn {
  const uint16_t *streams_in, *read_logit, *attn_norm_w;
  const int8_t *signs[4], *paleyB;
  uint16_t* x_bf16;
  __half* rot;
  float* rot_scale;
  int B, D, S, Hf, Pf, pow2, zcols;
  float eps;
};

__global__ void __launch_bounds__(256)
vf_gdp_split_rot_in_kernel(const VfSplitRotIn a) {
  extern __shared__ float sm[];
  __shared__ float fac[8], red[8];
  const int b = blockIdx.x, mi = blockIdx.y;
  const int tid = threadIdx.x;
  float* tmp = sm;
  if (tid < a.S)
    fac[tid] = vf_bf16_to_f32(vf_bf16_rne(vf_sigmoid(vf_bf16_to_f32(a.read_logit[tid]))));
  __syncthreads();
  const uint16_t* row = a.streams_in + (size_t)b * a.S * a.D;
  vf_fused_read_norm(row, fac, a.S, a.D, a.attn_norm_w, a.eps, tmp, red);
  if (mi == 0) {
    uint16_t* xo = a.x_bf16 + (size_t)b * a.D;
    for (int i = tid; i < a.D; i += 256) xo[i] = vf_bf16_rne(tmp[i]);
  }
  float down, up;
  vf_fused_rotate_core(tmp, a.signs[mi], a.paleyB, a.D, a.Hf, a.Pf, a.pow2, red, &down, &up);
  __half* dst = a.rot + ((size_t)(mi * a.B + b)) * a.zcols;
  for (int k = tid; k < a.D; k += 256) dst[k] = __float2half_rn(tmp[k] * down);
  if (tid == 0) a.rot_scale[mi * a.B + b] = up;
}

struct VfSplitRotWo {
  const uint16_t* z_norm;
  const int8_t *signs, *paleyB;
  __half* rot;
  float* rot_scale;
  int B, W, Hf, Pf, pow2, zcols;
};

__global__ void __launch_bounds__(256)
vf_gdp_split_rot_wo_kernel(const VfSplitRotWo a) {
  extern __shared__ float sm[];
  __shared__ float red[8];
  const int b = blockIdx.x;
  const int tid = threadIdx.x;
  const uint16_t* row = a.z_norm + (size_t)b * a.W;
  for (int k = tid; k < a.W; k += 256) sm[k] = vf_bf16_to_f32(row[k]);
  __syncthreads();
  float down, up;
  vf_fused_rotate_core(sm, a.signs, a.paleyB, a.W, a.Hf, a.Pf, a.pow2, red, &down, &up);
  __half* dst = a.rot + (size_t)b * a.zcols;
  for (int k = tid; k < a.W; k += 256) dst[k] = __float2half_rn(sm[k] * down);
  if (tid == 0) a.rot_scale[b] = up;
}


__global__ void __launch_bounds__(384)
vf_gdp_split_rot_in_fast_kernel(const VfSplitRotIn a) {
  // Specialized for D=3072, S=3, H=256, P=12 (Mistral 5). Exact same read_norm reduction order as 256-thread path.
  __shared__ float sm[12 * 256];
  __shared__ float fac[8], red[8];
  __shared__ uint32_t pmask[12];
  const int b = blockIdx.x, mi = blockIdx.y, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  if (tid < 3) fac[tid] = vf_bf16_to_f32(vf_bf16_rne(vf_sigmoid(vf_bf16_to_f32(a.read_logit[tid]))));
  if (tid < 12) {
    uint32_t m = 0;
#pragma unroll
    for (int j = 0; j < 12; ++j) if (a.paleyB[tid * 12 + j] < 0) m |= (1u << j);
    pmask[tid] = m;
  }
  __syncthreads();
  const uint16_t* row = a.streams_in + (size_t)b * 3 * 3072;
  if (tid < 256) {
    uint2 A[3], Bq[3], Cq[3];
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      const int d0 = c * 1024 + tid * 4;
      A[c] = *reinterpret_cast<const uint2*>(row + d0);
      Bq[c] = *reinterpret_cast<const uint2*>(row + 3072 + d0);
      Cq[c] = *reinterpret_cast<const uint2*>(row + 6144 + d0);
    }
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      const int d0 = c * 1024 + tid * 4;
      float f0[4], f1[4], f2[4];
      vf_u2_bf16x4(A[c], f0); vf_u2_bf16x4(Bq[c], f1); vf_u2_bf16x4(Cq[c], f2);
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        float mix = f0[u] * fac[0];
        mix = fmaf(f1[u], fac[1], mix);
        mix = fmaf(f2[u], fac[2], mix);
        sm[d0 + u] = vf_bf16_to_f32(vf_bf16_rne(mix));
      }
    }
  }
  __syncthreads();
  if (tid < 256) {
    float ss = 0.f;
    for (int i = tid; i < 3072; i += 256) { const float v = sm[i]; ss = fmaf(v, v, ss); }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (lane == 0) red[wid] = ss;
  }
  __syncthreads();
  if (wid == 0) {
    float x = (lane < 8) ? red[lane] : 0.f;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
    if (lane == 0) red[0] = rsqrtf(x / 3072.0f + a.eps);
  }
  __syncthreads();
  const float inv_rms = red[0];
  const int8_t* sg = a.signs[mi];
  uint16_t* xo = (mi == 0) ? (a.x_bf16 + (size_t)b * 3072) : nullptr;
  // Normalize + apply signs and transpose sm[i*12+j] -> register v[0..7] for warp wid = j!
  // First normalize in place into sm[0..3071] (and write x_bf16 if mi==0), then warp j reads column j.
  for (int i = tid; i < 3072; i += 384) {
    float v = sm[i] * inv_rms;
    v *= vf_bf16_to_f32(a.attn_norm_w[i]);
    const uint16_t bf = vf_bf16_rne(v);
    if (xo) xo[i] = bf;
    sm[i] = vf_bf16_to_f32(bf) * (float)sg[i];
  }
  __syncthreads();
  // Read column j=wid from sm[i*12 + wid] into v[0..7], then run H=256 in registers + warp shuffle!
  // Wait: to avoid bank conflicts when reading sm[(lane+32*k)*12 + wid], note (lane*12)%32 has gcd(12,32)=4 (4-way).
  // Still 4x fewer smem accesses than 8 radix-2 passes, and 0 barriers across all 8 stages!
  float v[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) v[k] = sm[(lane + k * 32) * 12 + wid];
#pragma unroll
  for (int s = 0; s < 5; ++s) {
    const int m = 1 << s;
    const bool hi = (lane & m) != 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const float o = __shfl_xor_sync(0xffffffffu, v[k], m);
      v[k] = hi ? (o - v[k]) : (v[k] + o);
    }
  }
#pragma unroll
  for (int step = 1; step < 8; step <<= 1) {
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      if (!(k & step)) {
        const float va = v[k], vb = v[k | step];
        v[k] = va + vb; v[k | step] = va - vb;
      }
    }
  }
  __syncthreads();
#pragma unroll
  for (int k = 0; k < 8; ++k) sm[wid * 256 + lane + k * 32] = v[k];
  __syncthreads();
  const float inv = __uint_as_float(0x3c93cd3au); // exact sm_70 rsqrtf((float)3072)
  float res[12], lmax = 0.f;
  if (tid < 256) {
    float w[12];
#pragma unroll
    for (int j = 0; j < 12; ++j) w[j] = sm[j * 256 + tid];
#pragma unroll
    for (int m = 0; m < 12; ++m) {
      const uint32_t mk = pmask[m];
      float s = 0.f;
#pragma unroll
      for (int j = 0; j < 12; ++j) s = fmaf(w[j], ((mk >> j) & 1u) ? -1.f : 1.f, s);
      const float val = s * inv;
      res[m] = val;
      lmax = fmaxf(lmax, fabsf(val));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, o));
    if (lane == 0) red[wid] = lmax;
  }
  __syncthreads();
  if (wid == 0) {
    float mx = (lane < 8) ? red[lane] : 0.f;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (lane == 0) red[0] = mx;
  }
  __syncthreads();
  const float mabs = red[0];
  int e = 0;
  if (mabs > 0.f) { e = (int)floorf(log2f(mabs)) - 13; if (e < -120) e = -120; if (e > 120) e = 120; }
  const float down = exp2f(-(float)e), up = exp2f((float)e);
  __half* dst = a.rot + ((size_t)(mi * a.B + b)) * a.zcols;
  if (tid < 256) {
#pragma unroll
    for (int m = 0; m < 12; ++m) dst[tid * 12 + m] = __float2half_rn(res[m] * down);
    if (tid == 0) a.rot_scale[mi * a.B + b] = up;
  }
}

__global__ void __launch_bounds__(384)
vf_gdp_split_rot_wo_fast_kernel(const VfSplitRotWo a) {
  // Specialized for W=1536, H=128, P=12 (Mistral 5). All 384 threads active in both WHT and Paley-12!
  __shared__ float sm[12 * 128];
  __shared__ uint32_t pmask[12];
  __shared__ float red[12];
  const int b = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  if (tid < 12) {
    uint32_t m = 0;
#pragma unroll
    for (int j = 0; j < 12; ++j) if (a.paleyB[tid * 12 + j] < 0) m |= (1u << j);
    pmask[tid] = m;
  }
  const uint16_t* row = a.z_norm + (size_t)b * 1536;
#pragma unroll
  for (int idx = tid; idx < 1536; idx += 384) {
    const float v = vf_bf16_to_f32(row[idx]) * (float)a.signs[idx];
    const int i = idx / 12, j = idx - i * 12;
    sm[j * 128 + i] = v;
  }
  __syncthreads();
  float v[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) v[k] = sm[wid * 128 + lane + k * 32];
#pragma unroll
  for (int s = 0; s < 5; ++s) {
    const int m = 1 << s;
    const bool hi = (lane & m) != 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float o = __shfl_xor_sync(0xffffffffu, v[k], m);
      v[k] = hi ? (o - v[k]) : (v[k] + o);
    }
  }
  {
    const float a0 = v[0], a1 = v[1], a2 = v[2], a3 = v[3];
    const float b0 = a0 + a1, b1 = a0 - a1, b2 = a2 + a3, b3 = a2 - a3;
    v[0] = b0 + b2; v[1] = b1 + b3; v[2] = b0 - b2; v[3] = b1 - b3;
  }
#pragma unroll
  for (int k = 0; k < 4; ++k) sm[wid * 128 + lane + k * 32] = v[k];
  __syncthreads();
  // Paley-12: 384 threads = 3 threads per row (r = tid / 3, part = tid % 3 -> 4 outputs each)
  const int r = tid / 3, part = tid - r * 3;
  const float inv = __uint_as_float(0x3cd105ebu); // exact sm_70 rsqrtf((float)1536)
  float w[12], res[4], lmax = 0.f;
#pragma unroll
  for (int j = 0; j < 12; ++j) w[j] = sm[j * 128 + r];
#pragma unroll
  for (int u = 0; u < 4; ++u) {
    const uint32_t mk = pmask[part * 4 + u];
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < 12; ++j) s = fmaf(w[j], ((mk >> j) & 1u) ? -1.f : 1.f, s);
    const float val = s * inv;
    res[u] = val;
    lmax = fmaxf(lmax, fabsf(val));
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, o));
  if (lane == 0) red[wid] = lmax;
  __syncthreads();
  if (wid == 0) {
    float mx = (lane < 12) ? red[lane] : 0.f;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (lane == 0) red[0] = mx;
  }
  __syncthreads();
  const float mabs = red[0];
  int e = 0;
  if (mabs > 0.f) { e = (int)floorf(log2f(mabs)) - 13; if (e < -120) e = -120; if (e > 120) e = 120; }
  const float down = exp2f(-(float)e), up = exp2f((float)e);
  __half* dst = a.rot + (size_t)b * a.zcols;
#pragma unroll
  for (int u = 0; u < 4; ++u) dst[r * 12 + part * 4 + u] = __float2half_rn(res[u] * down);
  if (tid == 0) a.rot_scale[b] = up;
}

struct VfSplitProj {
  const uint8_t* codes[4];
  const uint16_t* scales[4];
  const uint16_t* table16;
  const uint16_t* x_bf16;
  const __half* rot;
  const float* rot_scale;
  uint16_t *qkv, *gate;
  float *g, *beta;
  const uint16_t *w_decay_w, *w_beta_w, *a_log, *dt_bias;
  int B, D, H, K, V, R, S, Cq, Ck, Cv, C, HV, zcols;
  int blk_start[4], nblk[4], ndense;
};

template <int MMAX, int MINB, int THREADS = 256>
__global__ void __launch_bounds__(THREADS, MINB)
vf_gdp_split_proj_kernel(const VfSplitProj a) {
  extern __shared__ __align__(16) unsigned char dyn[];
  __shared__ float tab[256];
  __shared__ float rs[8];
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  constexpr int WPB = THREADS / 32;
  const int nplain = (a.H + a.H * a.R + WPB - 1) / WPB;
  const bool dense = (int)blockIdx.x >= nplain;
  const int dbid = (int)blockIdx.x - nplain;
  __half* zh = reinterpret_cast<__half*>(dyn);
  uint16_t* xsh = reinterpret_cast<uint16_t*>(dyn);
  if (tid < 256) tab[tid] = __half2float(*reinterpret_cast<const __half*>(&a.table16[tid]));
  __syncthreads();
  constexpr int MB = (MMAX == 1) ? 1 : (MMAX < 8 ? MMAX : 8);
  if (dense) {
    int mi = 0;
    while (mi < 3 && dbid >= a.blk_start[mi] + a.nblk[mi]) mi++;
    const int local_bid = dbid - a.blk_start[mi];
    const int rows = (mi == 3) ? (a.H * a.V) : (mi == 0 ? a.Cq : (mi == 1 ? a.Ck : a.Cv));
    uint16_t* out = (mi == 3) ? a.gate : a.qkv;
    const int out_ld = (mi == 3) ? (a.H * a.V) : a.C;
    const int out_off = (mi == 0) ? 0 : (mi == 3 ? 0 : (mi == 1 ? a.Cq : a.Cq + a.Ck));
    const int nwarps = a.nblk[mi] * WPB;
    const int wg = local_bid * WPB + wid;
    for (int mb = 0; mb < a.B; mb += MB) {
      const int mg = (a.B - mb < MB) ? (a.B - mb) : MB;
      for (int m = 0; m < mg; m++) {
        const __half* src = a.rot + ((size_t)(mi * a.B + mb + m)) * a.zcols;
        __half* dst = zh + (size_t)m * a.D;
        for (int i = tid; i < a.D; i += THREADS) dst[vf_planar_half_off(i)] = src[i];
        if (tid == 0) rs[m] = a.rot_scale[mi * a.B + mb + m];
      }
      __syncthreads();
      uint16_t* outg = out + (size_t)mb * out_ld;
      for (int r = wg * 2; r < rows; r += nwarps * 2) {
        if (r + 1 < rows) {
          const uint8_t* c0 = a.codes[mi] + (size_t)r * a.D;
          const uint8_t* c1 = c0 + a.D;
          vf_fused_dense_rows2_lm8<MMAX>(c0, c1, a.D, lane, tab, zh, rs,
                                         a.scales[mi], r, r + 1, outg, out_ld,
                                         out_off, mg);
        } else {
          const uint8_t* c0 = a.codes[mi] + (size_t)r * a.D;
          vf_fused_dense_row_half_lm8<MMAX>(c0, a.D, lane, tab, zh, rs,
                                            a.scales[mi], r, outg, out_ld, out_off, mg);
        }
      }
      if (a.B > MB) __syncthreads();
    }
  } else {
    const int prow = (int)blockIdx.x * WPB + wid;
    const int nH = a.H, nHR = a.H * a.R;
    for (int mb = 0; mb < a.B; mb += MB) {
      const int mg = (a.B - mb < MB) ? (a.B - mb) : MB;
      for (int i = tid; i < mg * a.D; i += THREADS)
        xsh[i] = a.x_bf16[(size_t)mb * a.D + i];
      __syncthreads();
      if (prow < nH + nHR) {
        const uint16_t* wr = (prow < nH) ? (a.w_decay_w + (size_t)prow * a.D)
                                         : (a.w_beta_w + (size_t)(prow - nH) * a.D);
        float acc[MMAX];
#pragma unroll
        for (int m = 0; m < MMAX; m++) acc[m] = 0.f;
        for (int base = lane * 2; base < a.D; base += 64) {
          if (base + 1 < a.D) {
            const uint32_t wv = *reinterpret_cast<const uint32_t*>(wr + base);
            const float w0 = vf_bf16_to_f32((uint16_t)(wv & 0xFFFF));
            const float w1 = vf_bf16_to_f32((uint16_t)(wv >> 16));
#pragma unroll
            for (int m = 0; m < MMAX; m++) {
              if (m < mg) {
                const uint32_t xv = *reinterpret_cast<const uint32_t*>(xsh + (size_t)m * a.D + base);
                acc[m] = fmaf(w0, vf_bf16_to_f32((uint16_t)(xv & 0xFFFF)), acc[m]);
                acc[m] = fmaf(w1, vf_bf16_to_f32((uint16_t)(xv >> 16)), acc[m]);
              }
            }
          } else if (base < a.D) {
            const float w0 = vf_bf16_to_f32(wr[base]);
#pragma unroll
            for (int m = 0; m < MMAX; m++)
              if (m < mg)
                acc[m] = fmaf(w0, vf_bf16_to_f32(xsh[(size_t)m * a.D + base]), acc[m]);
          }
        }
#pragma unroll
        for (int m = 0; m < MMAX; m++) {
          if (m < mg) {
            float v = acc[m];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0) {
              const float yr = vf_bf16_to_f32(vf_bf16_rne(v));
              if (prow < nH) {
                const float al = vf_bf16_to_f32(a.a_log[prow]);
                const float dtb = vf_bf16_to_f32(a.dt_bias[prow]);
                const float x = yr + dtb;
                const float sp = (x > 20.f) ? x : log1pf(expf(x));
                a.g[(size_t)(mb + m) * nH + prow] = -expf(al) * sp;
              } else {
                const int hr = prow - nH;
                a.beta[(size_t)(mb + m) * nHR + hr] = vf_sigmoid(yr);
              }
            }
          }
        }
      }
      if (a.B > MB) __syncthreads();
    }
  }
}

struct VfSplitWo {
  const uint8_t* codes;
  const uint16_t *scales, *table16;
  const __half* rot;
  const float* rot_scale;
  uint16_t* update;
  int B, D, W, zcols;
};

template <int MMAX, int THREADS = 256>
__global__ void __launch_bounds__(THREADS)
vf_gdp_split_wo_kernel(const VfSplitWo a) {
  extern __shared__ __align__(16) unsigned char dyn[];
  __shared__ float tab[256];
  __shared__ float rs[8];
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  constexpr int WPB = THREADS / 32;
  __half* zh = reinterpret_cast<__half*>(dyn);
  if (tid < 256) tab[tid] = __half2float(*reinterpret_cast<const __half*>(&a.table16[tid]));
  __syncthreads();
  constexpr int MB = (MMAX == 1) ? 1 : (MMAX < 8 ? MMAX : 8);
  const int nwarps = gridDim.x * WPB;
  for (int mb = 0; mb < a.B; mb += MB) {
    const int mg = (a.B - mb < MB) ? (a.B - mb) : MB;
    for (int m = 0; m < mg; m++) {
      const __half* src = a.rot + (size_t)(mb + m) * a.zcols;
      __half* dst = zh + (size_t)m * a.W;
      for (int i = tid; i < a.W; i += THREADS) dst[vf_planar_half_off(i)] = src[i];
      if (tid == 0) rs[m] = a.rot_scale[mb + m];
    }
    __syncthreads();
    uint16_t* outg = a.update + (size_t)mb * a.D;
    const int wg = blockIdx.x * WPB + wid;
    for (int r = wg * 2; r < a.D; r += nwarps * 2) {
      if (r + 1 < a.D) {
        const uint8_t* c0 = a.codes + (size_t)r * a.W;
        const uint8_t* c1 = c0 + a.W;
        vf_fused_dense_rows2_lm8<MMAX>(c0, c1, a.W, lane, tab, zh, rs,
                                       a.scales, r, r + 1, outg, a.D, 0, mg);
      } else {
        const uint8_t* c0 = a.codes + (size_t)r * a.W;
        vf_fused_dense_row_half_lm8<MMAX>(c0, a.W, lane, tab, zh, rs,
                                          a.scales, r, outg, a.D, 0, mg);
      }
    }
    if (a.B > MB) __syncthreads();
  }
}

// Fused decode residual write: same arithmetic as vf_residual_write_f32_kernel
// (common.cuh) but one d per thread over D/256 blocks for more SM parallelism.
__global__ void __launch_bounds__(256)
vf_gdp_split_write_kernel(const uint16_t* __restrict__ streams,
                           const uint16_t* __restrict__ update,
                           const uint16_t* __restrict__ wlogit,
                           const uint16_t* __restrict__ rlogit,
                           float max_forget, uint16_t* __restrict__ out,
                           int S, int D) {
  __shared__ float wf[16], kp[16];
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
  const int d = blockIdx.x * 256 + tid;
  if (d < D) {
    const float u = vf_bf16_to_f32(up[d]);
    for (int s = 0; s < S; s++) {
      const float xv = vf_bf16_to_f32(x[(size_t)s * D + d]);
      o[(size_t)s * D + d] = vf_bf16_rne(fmaf(u, wf[s], xv * kp[s]));
    }
  }
}

// ---------------------------------------------------------------------------
// host side
// ---------------------------------------------------------------------------
// N rows; a.B and a.T are not looked at
inline bool vf_gdp_split_takes(const GdpLayerArgs& a, int N) {
  if (!vf_gdp_split_on() || vf_rows_large() || N < 1 || N > VF_GDP_SPLIT_ROWS) return false;
  GdpLayerArgs one = a; one.B = one.T = 1;
  const size_t y_k = (size_t)a.H * a.R * a.K * 4, norms = (size_t)a.H * 16;   // bytes a row in the workspace; borrowed for four rotated inputs (FP16) and their four scales (FP32)
  return a.H * a.V <= a.D && y_k >= (size_t)a.D * 4 * 2 && norms >= 4 * 4 && vf_gdp_fused_supported(one);
}
inline void vf_gdp_split_init() {
  static bool done[16] = {}; int dev = 0; VF_CUDA_CHECK(cudaGetDevice(&dev)); if (dev < 0 || dev >= 16) dev = 15; if (done[dev]) return; done[dev] = true;
  auto room = [](auto k) { VF_CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, 90 * 1024)); };
  room(vf_gdp_split_proj_kernel<1, 3, 256>); room(vf_gdp_split_proj_kernel<4, 3, 256>); room(vf_gdp_split_proj_kernel<8, 1, 512>);
  room(vf_gdp_split_wo_kernel<1, 256>); room(vf_gdp_split_wo_kernel<4, 256>); room(vf_gdp_split_wo_kernel<8, 512>);
}
// streams -> qkv, gate, g, beta of N rows
inline void vf_gdp_split_in(const GdpLayerArgs& a, const GdpWorkspace& w, int N, cudaStream_t st) {
  vf_gdp_split_init();
  const GdpRotSpec* rot[4] = {&a.rot_wq, &a.rot_wk, &a.rot_wv, &a.rot_wo_gate}; const DenseWeight* mat[4] = {&a.wq, &a.wk, &a.wv, &a.wo_gate};
  VfSplitRotIn r{}; r.streams_in = a.streams_in; r.read_logit = a.read_logit; r.attn_norm_w = a.attn_norm_w; r.paleyB = a.rot_wq.paleyB; r.x_bf16 = w.x;
  r.rot = reinterpret_cast<__half*>(w.y_k); r.rot_scale = w.norms; r.B = N; r.D = r.zcols = a.D; r.S = a.S; r.Hf = a.rot_wq.H; r.Pf = a.rot_wq.P; r.pow2 = a.rot_wq.p_pow2; r.eps = a.norm_eps;
  VfSplitProj p{}; p.table16 = a.wq.table16; p.x_bf16 = w.x; p.rot = r.rot; p.rot_scale = r.rot_scale; p.qkv = w.qkv; p.gate = w.gate; p.g = w.g; p.beta = w.beta;
  p.w_decay_w = a.w_decay_w; p.w_beta_w = a.w_beta_w; p.a_log = a.a_log; p.dt_bias = a.dt_bias; p.B = N; p.D = p.zcols = a.D; p.H = a.H; p.K = a.K; p.V = a.V; p.R = a.R; p.S = a.S;
  p.HV = a.H * a.V; p.Cq = a.H * a.K; p.Ck = p.Cq * a.R; p.Cv = p.HV * a.R; p.C = p.Cq + p.Ck + p.Cv;
  const int wpb = N <= 4 ? 8 : 16;
  const int nplain = (a.H + a.H * a.R + wpb - 1) / wpb;
  p.ndense = (N <= 4 ? 240 : 80) - nplain;                                   // exact 240 (3/SM) or 80 (1/SM) total grid: zero tail wave
  const int rows[4] = {p.Cq, p.Ck, p.Cv, p.HV};
  for (int i = 0, from = 0; i < 4; i++) {
    r.signs[i] = rot[i]->signs; p.codes[i] = mat[i]->codes; p.scales[i] = mat[i]->scales; p.blk_start[i] = from;
    p.nblk[i] = (i == 3) ? std::max(1, p.ndense - from) : std::max(1, (int)((long long)p.ndense * rows[i] / (p.C + p.HV)));
    from += p.nblk[i];
  }
  if (a.D == 3072 && a.S == 3 && !r.pow2 && r.Hf == 256 && r.Pf == 12) vf_gdp_split_rot_in_fast_kernel<<<dim3(N, 4), 384, 0, st>>>(r);
  else vf_gdp_split_rot_in_kernel<<<dim3(N, 4), 256, (size_t)a.D * 4, st>>>(r);
  const int grid = p.ndense + nplain; const size_t sh = (size_t)std::min(N, 8) * a.D * 2;
  if (N == 1) vf_gdp_split_proj_kernel<1, 3, 256><<<grid, 256, sh, st>>>(p);
  else if (N <= 4) vf_gdp_split_proj_kernel<4, 3, 256><<<grid, 256, sh, st>>>(p);
  else vf_gdp_split_proj_kernel<8, 1, 512><<<grid, 512, sh, st>>>(p);
}
// z_norm -> update_out and streams of N rows
inline void vf_gdp_split_out(const GdpLayerArgs& a, const GdpWorkspace& w, int N, cudaStream_t st) {
  vf_gdp_split_init();
  const int HV = a.H * a.V;
  VfSplitRotWo r{}; r.z_norm = w.z_norm; r.signs = a.rot_wo.signs; r.paleyB = a.rot_wo.paleyB; r.rot = reinterpret_cast<__half*>(w.y_k); r.rot_scale = w.norms;
  r.B = N; r.W = r.zcols = HV; r.Hf = a.rot_wo.H; r.Pf = a.rot_wo.P; r.pow2 = a.rot_wo.p_pow2;
  VfSplitWo o{}; o.codes = a.wo.codes; o.scales = a.wo.scales; o.table16 = a.wo.table16; o.rot = r.rot; o.rot_scale = r.rot_scale; o.update = a.update_out; o.B = N; o.D = a.D; o.W = o.zcols = HV;
  if (HV == 1536 && !r.pow2 && r.Hf == 128 && r.Pf == 12) vf_gdp_split_rot_wo_fast_kernel<<<N, 384, 0, st>>>(r);
  else vf_gdp_split_rot_wo_kernel<<<N, 256, (size_t)HV * 4, st>>>(r);
  const size_t sh = (size_t)std::min(N, 8) * HV * 2;
  if (N == 1) vf_gdp_split_wo_kernel<1, 256><<<160, 256, sh, st>>>(o);
  else if (N <= 4) vf_gdp_split_wo_kernel<4, 256><<<160, 256, sh, st>>>(o);
  else vf_gdp_split_wo_kernel<8, 512><<<80, 512, sh, st>>>(o);
  vf_gdp_split_write_kernel<<<dim3((a.D + 255) / 256, N), 256, 0, st>>>(a.streams_in, a.update_out, a.write_logit, a.retention_logit, a.max_forget, a.streams_out, a.S, a.D);
}
// one token for each of a.B conversations
inline bool vf_gdp_split_step(const GdpLayerArgs& a, const GdpWorkspace& w, cudaStream_t st) {
  const int Cq = a.H * a.K, Ck = Cq * a.R, Cv = a.H * a.R * a.V;
  ++vf_gdp_split_steps;
  vf_gdp_split_in(a, w, a.B, st);
  vf_gdp_split_recgate_kernel<4><<<dim3(a.H, a.B), 256, 0, st>>>(w.qkv, a.window, a.conv_w, w.g, w.beta, a.state, w.gate, a.o_norm_w, w.y32, w.z_norm, a.B, a.H, Cq, Ck, Cv, Cq + Ck + Cv, a.norm_eps, a.y_bf16_round);
  vf_gdp_split_out(a, w, a.B, st);
  return cudaGetLastError() == cudaSuccess;
}
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
