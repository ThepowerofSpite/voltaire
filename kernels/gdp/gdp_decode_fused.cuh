// Fused T=1 (one new token per conversation, B conversations <= 8) GDP mixer.
// Included by gdp_layer.cuh after DenseWeight/GdpLayerArgs/GdpWorkspace are
// defined.  Four launches total:
//   A. front + input projections: per block, x = bf16(rmsnorm(bf16(read(streams))))
//      is computed, the four lm8 input matrices (wq,wk,wv,wo_gate) each rotate x
//      in shared memory with their own signs/Paley matrix and stream their rows
//      from the compressed weights; a few extra blocks compute w_decay/w_beta
//      (plain BF16 linear) and log_decay/beta directly (BF16 rounding point then
//      FP32 decay/sigmoid).
//   B. one block per (batch, head): causal conv + SiLU (inline, BF16 rounding
//      point, FP16 roundtrip as in the unfused path), window update, full
//      recurrence step (FP32 state[y]), BF16-round y, gate * SiLU, grouped
//      RMSNorm -> z_norm BF16.
//   C. wo: rotate z_norm in shared memory and stream wo rows -> update_out.
//   D. common residual write.
// Every arithmetic sequence replicates the unfused kernels (same FMA order,
// same block reductions, same rounding points), so results should match bit for
// bit; the unfused path stays the reference.
#pragma once
#define VF_GDP_FUSED_VERSION 2026121802

#ifdef VF_GDP_LAYER_VERSION
static_assert(VF_GDP_FUSED_VERSION == VF_GDP_LAYER_VERSION,
              "GDP mixer files are from different sets (decode_fused vs layer)");
#endif

// ---------------------------------------------------------------------------
// small helpers
// ---------------------------------------------------------------------------
__device__ unsigned long long vf_fused_prof[16];

__device__ __forceinline__ void vf_u2_bf16x4(uint2 v, float f[4]) {
  f[0] = vf_bf16_to_f32((uint16_t)(v.x & 0xFFFF));
  f[1] = vf_bf16_to_f32((uint16_t)(v.x >> 16));
  f[2] = vf_bf16_to_f32((uint16_t)(v.y & 0xFFFF));
  f[3] = vf_bf16_to_f32((uint16_t)(v.y >> 16));
}

__device__ __forceinline__ uint2 vf_pack_half4(const float s[4]) {
  const __half2 h01 = __floats2half2_rn(s[0], s[1]);
  const __half2 h23 = __floats2half2_rn(s[2], s[3]);
  uint2 out;
  out.x = *reinterpret_cast<const uint32_t*>(&h01);
  out.y = *reinterpret_cast<const uint32_t*>(&h23);
  return out;
}

// 4-channel conv+SiLU group for one token.  raw/w0/w1/w2 are pointers to the
// 4 BF16 channel values in (newest raw row, oldest..newest window rows).
// Matches the unfused conv kernel operation order exactly.
template <int CK>
__device__ __forceinline__ void vf_fused_conv4(const uint16_t* __restrict__ raw,
                                               const uint16_t* __restrict__ w0,
                                               const uint16_t* __restrict__ w1,
                                               const uint16_t* __restrict__ w2,
                                               const uint16_t* __restrict__ cw,
                                               float out[4]) {
  float cr[4], p[CK - 1][4];
  vf_u2_bf16x4(*reinterpret_cast<const uint2*>(raw), cr);
  if (CK >= 2) vf_u2_bf16x4(*reinterpret_cast<const uint2*>(w0), p[0]);
  if (CK >= 3) vf_u2_bf16x4(*reinterpret_cast<const uint2*>(w1), p[1]);
  if (CK >= 4) vf_u2_bf16x4(*reinterpret_cast<const uint2*>(w2), p[2]);
  float wt[4][CK];
#pragma unroll
  for (int u = 0; u < 4; u++)
#pragma unroll
    for (int j = 0; j < CK; j++) wt[u][j] = vf_bf16_to_f32(cw[u * CK + j]);
#pragma unroll
  for (int u = 0; u < 4; u++) {
    float s = wt[u][CK - 1] * cr[u];
#pragma unroll
    for (int j = 0; j < CK - 1; j++) s = fmaf(wt[u][j], p[j][u], s);
    const float yv = s / (1.f + expf(-s));
    const uint16_t bf = vf_bf16_rne(yv);
    out[u] = vf_bf16_to_f32(bf);
  }
}

// ---------------------------------------------------------------------------
// shared-memory rotation (pow2 P or Paley(12)); same order as rotate_kernel
// ---------------------------------------------------------------------------
__device__ __forceinline__ float vf_fused_block_max(float v, float* red) {
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  if (lane == 0) red[wid] = v;
  __syncthreads();
  if (wid == 0) {
    float x = (lane < 8) ? red[lane] : 0.f;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
      x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, o));
    if (lane == 0) red[0] = x;
  }
  __syncthreads();
  return red[0];
}

__device__ __forceinline__ float vf_fused_block_sum(float v, float* red) {
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  if (lane == 0) red[wid] = v;
  __syncthreads();
  if (wid == 0) {
    float x = (lane < 8) ? red[lane] : 0.f;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
    if (lane == 0) red[0] = x;
  }
  __syncthreads();
  return red[0];
}

// sm[0..K) holds x (in float, BF16 values).  Applies signs, H butterflies,
// 1/sqrt(K), P transform, maxabs; returns down=2^-e, up=2^e and leaves
// sm[i] = transformed*inv (like rotate_kernel).  Requires P pow2 or P==12.
__device__ __forceinline__ void vf_fused_rotate_core(float* sm,
                                                     const int8_t* __restrict__ signs,
                                                     const int8_t* __restrict__ Bmat,
                                                     int K, int H, int P, int pow2,
                                                     float* red, float* down_out,
                                                     float* up_out) {
  const int tid = threadIdx.x;
  for (int i = tid; i < K; i += 256) sm[i] *= (float)signs[i];
  __syncthreads();
  const int logH = __ffs(H) - 1;
  for (int s = 0; s < logH; s++) {
    const int m = 1 << s;
    for (int p = tid; p < K / 2; p += 256) {
      int j, t;
      if (pow2) {
        const int logP = __ffs(P) - 1;
        j = p & (P - 1);
        t = p >> logP;
      } else {
        j = p % 12;
        t = p / 12;
      }
      const int i0 = (t & (m - 1)) | ((t & ~(m - 1)) << 1);
      const int i1 = i0 | m;
      const int e0 = i0 * P + j, e1 = i1 * P + j;
      const float a = sm[e0], b = sm[e1];
      sm[e0] = a + b;
      sm[e1] = a - b;
    }
    __syncthreads();
  }
  if (pow2) {
    const int logP = __ffs(P) - 1;
    const int half = P >> 1;
    for (int s = 0; s < logP; s++) {
      const int m = 1 << s;
      for (int p = tid; p < K / 2; p += 256) {
        const int i = p >> (logP - 1);
        const int jj = p & (half - 1);
        const int j0 = (jj & (m - 1)) | ((jj & ~(m - 1)) << 1);
        const int e0 = i * P + j0, e1 = e0 + m;
        const float a = sm[e0], b = sm[e1];
        sm[e0] = a + b;
        sm[e1] = a - b;
      }
      __syncthreads();
    }
  } else {
    for (int i = tid; i < H; i += 256) {
      float w[12];
#pragma unroll
      for (int j = 0; j < 12; j++) w[j] = sm[i * 12 + j];
#pragma unroll 3
      for (int m = 0; m < 12; m++) {
        float s = 0.f;
#pragma unroll
        for (int j = 0; j < 12; j++)
          s = fmaf(w[j], (float)__ldg(Bmat + m * 12 + j), s);
        sm[i * 12 + m] = s;
      }
    }
    __syncthreads();
  }
  const float inv = rsqrtf((float)K);
  float lmax = 0.f;
  for (int i = tid; i < K; i += 256) {
    const float v = sm[i] * inv;
    sm[i] = v;
    lmax = fmaxf(lmax, fabsf(v));
  }
  const float mabs = vf_fused_block_max(lmax, red);
  int e = 0;
  if (mabs > 0.f) {
    e = (int)floorf(log2f(mabs)) - 13;
    if (e < -120) e = -120;
    if (e > 120) e = 120;
  }
  *down_out = exp2f(-(float)e);
  *up_out = exp2f((float)e);
}

// x = bf16(rmsnorm(bf16(read(streams row)))) into tmp[0..D) (BF16 values as
// float).  Same operation order and reduction as common residual_read/rms_norm.
__device__ __forceinline__ void vf_fused_read_norm(const uint16_t* __restrict__ row,
                                                   const float* fac, int S, int D,
                                                   const uint16_t* __restrict__ norm_w,
                                                   float eps, float* tmp, float* red) {
  const int tid = threadIdx.x;
  // 256 threads x 4 elements per chunk (uint2 = 8 bytes); up to 4 chunks
  // (D <= 4096) issued as independent loads before the dependent math.
  const int nch = (D + 1023) >> 10;
  if (S == 3 && nch <= 4 && (D & 3) == 0) {
    // 3-stream fast path: 1-D register arrays (compile-time indices) so no
    // local-memory stack frame; 3*nch uint2 loads issued before the math.
    uint2 A[4], Bq[4], Cq[4];
#pragma unroll
    for (int c = 0; c < 4; c++) {
      const int d0 = c * 1024 + tid * 4;
      if (c < nch && d0 < D) {
        A[c] = *reinterpret_cast<const uint2*>(row + d0);
        Bq[c] = *reinterpret_cast<const uint2*>(row + (size_t)D + d0);
        Cq[c] = *reinterpret_cast<const uint2*>(row + (size_t)2 * D + d0);
      }
    }
#pragma unroll
    for (int c = 0; c < 4; c++) {
      const int d0 = c * 1024 + tid * 4;
      if (c < nch && d0 < D) {
        float f0[4], f1[4], f2[4];
        vf_u2_bf16x4(A[c], f0);
        vf_u2_bf16x4(Bq[c], f1);
        vf_u2_bf16x4(Cq[c], f2);
#pragma unroll
        for (int u = 0; u < 4; u++) {
          float mix = f0[u] * fac[0];
          mix = fmaf(f1[u], fac[1], mix);
          mix = fmaf(f2[u], fac[2], mix);
          tmp[d0 + u] = vf_bf16_to_f32(vf_bf16_rne(mix));
        }
      }
    }
  } else if (nch <= 4 && (D & 3) == 0) {
    // generic S > 1 path (vectorized, 1-D arrays)
    uint2 raw[4][8];
#pragma unroll
    for (int c = 0; c < 4; c++) {
      const int d0 = c * 1024 + tid * 4;
      if (c < nch && d0 < D)
        for (int s = 0; s < S; s++)
          raw[c][s] = *reinterpret_cast<const uint2*>(row + (size_t)s * D + d0);
    }
#pragma unroll
    for (int c = 0; c < 4; c++) {
      const int d0 = c * 1024 + tid * 4;
      if (c < nch && d0 < D) {
        float f[VF_MAX_STREAMS][4];
        for (int s = 0; s < S; s++) vf_u2_bf16x4(raw[c][s], f[s]);
#pragma unroll
        for (int u = 0; u < 4; u++) {
          float mix = f[0][u] * fac[0];
          for (int s = 1; s < S; s++) mix = fmaf(f[s][u], fac[s], mix);
          tmp[d0 + u] = vf_bf16_to_f32(vf_bf16_rne(mix));
        }
      }
    }
  } else {
    for (int d = tid; d < D; d += 256) {
      float mix = vf_bf16_to_f32(row[d]) * fac[0];
      for (int s = 1; s < S; s++)
        mix = fmaf(vf_bf16_to_f32(row[(size_t)s * D + d]), fac[s], mix);
      tmp[d] = vf_bf16_to_f32(vf_bf16_rne(mix));
    }
  }
  __syncthreads();  // vectorized fill writes elements owned by other threads
  float ss = 0.f;
  for (int i = tid; i < D; i += 256) {
    const float v = tmp[i];
    ss = fmaf(v, v, ss);
  }
  const float tot = vf_fused_block_sum(ss, red);
  const float inv = rsqrtf(tot / (float)D + eps);
  for (int c = 0; c < nch; c++) {
    const int d0 = c * 1024 + tid * 4;
    if (d0 < D) {
#pragma unroll
      for (int u = 0; u < 4; u++) {
        float v = tmp[d0 + u] * inv;
        v *= vf_bf16_to_f32(norm_w[d0 + u]);
        tmp[d0 + u] = vf_bf16_to_f32(vf_bf16_rne(v));
      }
    }
  }
  __syncthreads();
}

// ---------------------------------------------------------------------------
// dense row decoder (LM8) over the shared rotated activation; identical
// arithmetic to dense_decode_kernel<LM8, false, MMAX>.
// ---------------------------------------------------------------------------
__device__ __forceinline__ void vf_decode16_lm8_raw(uint4 raw, const float* tab,
                                                     float w[16]) {
  const uint32_t vv[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
  for (int g = 0; g < 4; g++) {
    w[4 * g + 0] = tab[vv[g] & 255];
    w[4 * g + 1] = tab[(vv[g] >> 8) & 255];
    w[4 * g + 2] = tab[(vv[g] >> 16) & 255];
    w[4 * g + 3] = tab[(vv[g] >> 24) & 255];
  }
}

template <int MMAX>
__device__ __forceinline__ void vf_fused_dense_row_lm8(
    const uint8_t* __restrict__ cw, int K, int lane, const float* tab,
    const float* zf, const __half* zh, const float* zscale,
    const uint16_t* __restrict__ scales, int row, uint16_t* out, int out_ld,
    int out_off, int M) {
  float acc0[MMAX], acc1[MMAX];
#pragma unroll
  for (int m = 0; m < MMAX; m++) {
    acc0[m] = 0.f;
    acc1[m] = 0.f;
  }
  const int nblk = K >> 9;
  uint4 raw = *reinterpret_cast<const uint4*>(cw + lane * 16);
  for (int bi = 0; bi < nblk; bi++) {
    const int base = bi << 9;
    uint4 next = raw;
    if (bi + 1 < nblk)
      next = *reinterpret_cast<const uint4*>(cw + ((bi + 1) << 9) + lane * 16);
    float w[16];
    vf_decode16_lm8_raw(raw, tab, w);
    if (MMAX == 1) {
      const float* xp = zf + base + lane;
#pragma unroll
      for (int j = 0; j < 16; j += 2) {
        acc0[0] = fmaf(w[j], xp[j * 32], acc0[0]);
        acc1[0] = fmaf(w[j + 1], xp[(j + 1) * 32], acc1[0]);
      }
    } else {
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
    for (int m = 0; m < M; m++) {
      const float y = (MMAX == 1) ? sum[m] * sc : sum[m] * sc * zscale[m];
      out[(size_t)m * out_ld + out_off + row] = vf_bf16_rne(y);
    }
  }
}

// permuted layouts (match dense decode):
// MMAX==1 float: column k = base + l*16 + s -> index base + s*32 + l
// MMAX>1  half : column k = base + l*16 + s -> half2 index base + (s>>1)*64 + l*2 + (s&1)
__device__ __forceinline__ int vf_planar_off(int k) {
  const int blk = k >> 9, r = k & 511;
  const int l = r >> 4, s = r & 15;
  return (blk << 9) + (s << 5) + l;
}
__device__ __forceinline__ int vf_planar_half_off(int k) {
  const int blk = k >> 9, r = k & 511;
  const int l = r >> 4, s = r & 15;
  return (blk << 9) + ((s >> 1) << 6) + (l << 1) + (s & 1);
}

// ---------------------------------------------------------------------------
// Kernel A: read+norm+rotate (per matrix block) and input projections
// ---------------------------------------------------------------------------
struct VfFusedA {
  const uint16_t *streams_in, *read_logit, *attn_norm_w;
  const int8_t *signs[4], *paleyB;
  const uint8_t *codes[4];
  const uint16_t *scales[4], *table16;
  const uint16_t *w_decay_w, *w_beta_w, *a_log, *dt_bias;
  uint16_t *qkv, *gate;
  float *g, *beta;
  int B, D, H, K, V, R, S, Cq, Ck, Cv, C;
  int Hf, Pf, pow2;
  int blk_start[4], nblk[4];
  int ndense, nplain;
  float eps;
  int prof;
};

template <int MMAX>
__global__ void __launch_bounds__(256)
vf_gdp_decode_proj_kernel(const VfFusedA a) {
  extern __shared__ float smem[];
  __shared__ float tab[256];
  __shared__ float fac[8], red[8], rs[8];
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const bool dense = (int)blockIdx.x < a.ndense;
  float* tmp = smem;
  float* zf = smem + a.D;
  __half* zh = reinterpret_cast<__half*>(smem + a.D);
  uint16_t* xsh = reinterpret_cast<uint16_t*>(smem + a.D);

  if (tid < 256) tab[tid] = __half2float(*reinterpret_cast<const __half*>(&a.table16[tid]));
  if (tid < a.S)
    fac[tid] = vf_bf16_to_f32(vf_bf16_rne(vf_sigmoid(vf_bf16_to_f32(a.read_logit[tid]))));
  __syncthreads();
  if (a.prof && tid == 0 && blockIdx.x == 0) vf_fused_prof[0] = clock64();

  if (dense) {
    int mi = 0;
    while (mi < 3 && (int)blockIdx.x >= a.blk_start[mi] + a.nblk[mi]) mi++;
    const int local_bid = (int)blockIdx.x - a.blk_start[mi];
    // --- per token: x = read+norm, then this matrix's rotation ---
    for (int m = 0; m < a.B; m++) {
      const uint16_t* row = a.streams_in + (size_t)m * a.S * a.D;
      vf_fused_read_norm(row, fac, a.S, a.D, a.attn_norm_w, a.eps, tmp, red);
      if (a.prof && tid == 0 && blockIdx.x == 0 && m == 0) vf_fused_prof[9] = clock64();
      float down, up;
      vf_fused_rotate_core(tmp, a.signs[mi], a.paleyB, a.D, a.Hf, a.Pf, a.pow2,
                           red, &down, &up);
      if (a.prof && tid == 0 && blockIdx.x == 0 && m == 0) vf_fused_prof[10] = clock64();
      if (MMAX == 1) {
        for (int k = tid; k < a.D; k += 256) {
          const float v = tmp[k] * down;
          const float r = __half2float(__float2half_rn(v)) * up;
          zf[vf_planar_off(k)] = r;
        }
      } else {
        for (int k = tid; k < a.D; k += 256)
          zh[m * a.D + vf_planar_half_off(k)] = __float2half_rn(tmp[k] * down);
        if (tid == 0) rs[m] = up;
      }
      __syncthreads();
    }
    if (a.prof && tid == 0 && blockIdx.x == 0) vf_fused_prof[1] = clock64();
    // --- stream compressed rows ---
    const int rows = (mi == 3) ? (a.H * a.V) : (mi == 0 ? a.Cq : (mi == 1 ? a.Ck : a.Cv));
    uint16_t* out = (mi == 3) ? a.gate : a.qkv;
    const int out_ld = (mi == 3) ? (a.H * a.V) : a.C;
    const int out_off = (mi == 0) ? 0 : (mi == 3 ? 0 : (mi == 1 ? a.Cq : a.Cq + a.Ck));
    const int nwarps = a.nblk[mi] * 8;
    const int wg = local_bid * 8 + wid;
    for (int r = wg; r < rows; r += nwarps) {
      const uint8_t* cw = a.codes[mi] + (size_t)r * a.D;
      vf_fused_dense_row_lm8<MMAX>(cw, a.D, lane, tab, zf, zh, rs, a.scales[mi],
                                   r, out, out_ld, out_off, a.B);
    }
    if (a.prof && tid == 0 && blockIdx.x == 0) vf_fused_prof[2] = clock64();
  } else {
    // plain linear w_decay / w_beta + log_decay / beta
    // x for all tokens as BF16 in xsh[m*D..]
    for (int m = 0; m < a.B; m++) {
      const uint16_t* row = a.streams_in + (size_t)m * a.S * a.D;
      vf_fused_read_norm(row, fac, a.S, a.D, a.attn_norm_w, a.eps, tmp, red);
      for (int i = tid; i < a.D; i += 256) xsh[m * a.D + i] = vf_bf16_rne(tmp[i]);
      __syncthreads();
    }
    const int prow = ((int)blockIdx.x - a.ndense) * 8 + wid;
    const int nH = a.H, nHR = a.H * a.R;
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
            if (m < a.B) {
              const uint32_t xv = *reinterpret_cast<const uint32_t*>(xsh + (size_t)m * a.D + base);
              acc[m] = fmaf(w0, vf_bf16_to_f32((uint16_t)(xv & 0xFFFF)), acc[m]);
              acc[m] = fmaf(w1, vf_bf16_to_f32((uint16_t)(xv >> 16)), acc[m]);
            }
          }
        } else if (base < a.D) {
          const float w0 = vf_bf16_to_f32(wr[base]);
#pragma unroll
          for (int m = 0; m < MMAX; m++)
            if (m < a.B)
              acc[m] = fmaf(w0, vf_bf16_to_f32(xsh[(size_t)m * a.D + base]), acc[m]);
        }
      }
#pragma unroll
      for (int m = 0; m < MMAX; m++) {
        if (m < a.B) {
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
              a.g[(size_t)m * nH + prow] = -expf(al) * sp;
            } else {
              const int hr = prow - nH;
              a.beta[(size_t)m * nHR + hr] = vf_sigmoid(yr);
            }
          }
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Kernel B: conv(+window update) + recurrence + gate/RMSNorm, one block per
// (batch, head).  256 threads = 8 warps, COLS = V/8 (8 for V=64), K=128, R=3.
// ---------------------------------------------------------------------------
template <int CK>
__global__ void __launch_bounds__(256)
vf_gdp_decode_recgate_kernel(const uint16_t* __restrict__ qkv,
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
                             int y_bf16_round, int prof) {
  constexpr int K_T = 128, V_T = 64, R_T = 3, COLS = 8, RPL = K_T / 32;
  constexpr int LOCAL = K_T * (1 + R_T) + R_T * V_T;  // 704 channels per head
  const int h = blockIdx.x, b = blockIdx.y;
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const int c0 = wid * COLS;
  const int r0 = lane * RPL;
  __shared__ float y_s[V_T];
  __shared__ float red[8];
  __shared__ uint16_t s_raw[LOCAL];
  __shared__ uint16_t s_win[(CK - 1) * LOCAL];
  __shared__ uint16_t s_cw[LOCAL * CK];
  if (prof && tid == 0 && b == 0 && h == 0) vf_fused_prof[3] = clock64();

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
  for (int i = tid; i < LOCAL; i += 256) s_raw[i] = qrow[gch(i)];
#pragma unroll
  for (int j = 0; j < CK - 1; j++)
    for (int i = tid; i < LOCAL; i += 256)
      s_win[j * LOCAL + i] = wbase[(size_t)j * C + gch(i)];
  for (int i = tid; i < LOCAL * CK; i += 256) {
    const int ch = i / CK, tap = i % CK;
    s_cw[i] = convw[(size_t)gch(ch) * CK + tap];
  }
  __syncthreads();
  if (prof && tid == 0 && b == 0 && h == 0) vf_fused_prof[4] = clock64();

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

  float qf[RPL];
  float kf[R_T][RPL];
  float vf[R_T][COLS];
  conv4s(r0, qf);
#pragma unroll
  for (int j = 0; j < R_T; j++) conv4s(K_T + j * K_T + r0, kf[j]);
#pragma unroll
  for (int j = 0; j < R_T; j++) {
    float t0[4], t1[4];
    const int lch = K_T * (1 + R_T) + j * V_T + c0;
    conv4s(lch, t0);
    conv4s(lch + 4, t1);
#pragma unroll
    for (int c = 0; c < 4; c++) {
      vf[j][c] = t0[c];
      vf[j][c + 4] = t1[c];
    }
  }
  __syncthreads();  // all warps done with old window rows in shared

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
    float ks = 0.f;
#pragma unroll
    for (int i = 0; i < RPL; i++) ks = fmaf(kf[j][i], kf[j][i], ks);
    ks = vf_warp_sum(ks);
    const float ik = rsqrtf(ks + 1e-6f);
#pragma unroll
    for (int i = 0; i < RPL; i++) kn[i] = kf[j][i] * ik;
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
      const float vin = (c0 + c < V_T) ? vf[j][c] : 0.f;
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
  if (prof && tid == 0 && b == 0 && h == 0) vf_fused_prof[5] = clock64();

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
  (void)red;
}

// ---------------------------------------------------------------------------
// Kernel C: rotate z_norm (wo width) in shared memory + dense wo rows
// ---------------------------------------------------------------------------
struct VfFusedC {
  const uint16_t *z_norm, *o_norm_unused;  // z_norm [B, W]
  const int8_t *signs, *paleyB;
  const uint8_t *codes;
  const uint16_t *scales, *table16;
  uint16_t *update;
  int B, D, W, Hf, Pf, pow2;
  int prof;
};

template <int MMAX>
__global__ void __launch_bounds__(256)
vf_gdp_decode_wo_kernel(const VfFusedC a) {
  extern __shared__ float smem[];
  __shared__ float tab[256];
  __shared__ float red[8], rs[8];
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  float* tmp = smem;
  float* zf = smem + a.W;
  __half* zh = reinterpret_cast<__half*>(smem + a.W);
  if (tid < 256) tab[tid] = __half2float(*reinterpret_cast<const __half*>(&a.table16[tid]));
  __syncthreads();
  if (a.prof && tid == 0 && blockIdx.x == 0) vf_fused_prof[6] = clock64();
  for (int m = 0; m < a.B; m++) {
    const uint16_t* row = a.z_norm + (size_t)m * a.W;
    for (int k = tid; k < a.W; k += 256) tmp[k] = vf_bf16_to_f32(row[k]);
    __syncthreads();
    float down, up;
    vf_fused_rotate_core(tmp, a.signs, a.paleyB, a.W, a.Hf, a.Pf, a.pow2, red,
                         &down, &up);
    if (MMAX == 1) {
      for (int k = tid; k < a.W; k += 256) {
        const float v = tmp[k] * down;
        zf[vf_planar_off(k)] = __half2float(__float2half_rn(v)) * up;
      }
    } else {
      for (int k = tid; k < a.W; k += 256)
        zh[m * a.W + vf_planar_half_off(k)] = __float2half_rn(tmp[k] * down);
      if (tid == 0) rs[m] = up;
    }
    __syncthreads();
  }
  if (a.prof && tid == 0 && blockIdx.x == 0) vf_fused_prof[7] = clock64();
  const int nwarps = gridDim.x * 8;
  for (int r = blockIdx.x * 8 + wid; r < a.D; r += nwarps) {
    const uint8_t* cw = a.codes + (size_t)r * a.W;
    vf_fused_dense_row_lm8<MMAX>(cw, a.W, lane, tab, zf, zh, rs, a.scales, r,
                                 a.update, a.D, 0, a.B);
  }
  if (a.prof && tid == 0 && blockIdx.x == 0) vf_fused_prof[8] = clock64();
}

// ---------------------------------------------------------------------------
// host launcher
// ---------------------------------------------------------------------------
inline bool vf_gdp_fused_supported(const GdpLayerArgs& a) {
  if (a.T != 1 || a.B < 1 || a.B > 8) return false;
  if (a.K != 128 || a.V != 64 || a.R != 3) return false;
  if (a.conv_k != 4) return false;
  if (a.wq.rate != 8 || a.wk.rate != 8 || a.wv.rate != 8 ||
      a.wo_gate.rate != 8 || a.wo.rate != 8)
    return false;
  if (a.wq.cols != a.D || a.wk.cols != a.D || a.wv.cols != a.D ||
      a.wo_gate.cols != a.D || a.wo.cols != a.H * a.V)
    return false;
  if ((a.D % 512) != 0 || ((a.H * a.V) % 512) != 0) return false;
  if ((a.H * a.K) % 8 || (a.H * a.K * a.R) % 8 || (a.H * a.V * a.R) % 8) return false;
  if (a.S > VF_MAX_STREAMS) return false;
  // rotation factors come from the caller's RotSpec (no host factor build here)
  auto okr = [&](const GdpRotSpec& r, int width) {
    return r.signs && (r.p_pow2 || r.P == 12) && r.H * r.P == width;
  };
  if (!okr(a.rot_wq, a.D) || !okr(a.rot_wk, a.D) || !okr(a.rot_wv, a.D) ||
      !okr(a.rot_wo_gate, a.D) || !okr(a.rot_wo, a.H * a.V))
    return false;
  // all four input matrices must share the same Hadamard factors for width D
  if (a.rot_wq.H != a.rot_wk.H || a.rot_wq.P != a.rot_wk.P ||
      a.rot_wq.p_pow2 != a.rot_wk.p_pow2 || a.rot_wq.H != a.rot_wv.H ||
      a.rot_wq.P != a.rot_wv.P || a.rot_wq.p_pow2 != a.rot_wv.p_pow2 ||
      a.rot_wq.H != a.rot_wo_gate.H || a.rot_wq.P != a.rot_wo_gate.P ||
      a.rot_wq.p_pow2 != a.rot_wo_gate.p_pow2)
    return false;
  return true;
}

// Setup hook: call once per device before CUDA graph capture (sets the
// shared-memory opt-in attributes for the fused decode kernels on this device).
inline void vf_gdp_fused_init() {
  static bool done[16] = {};
  int dev = 0;
  VF_CUDA_CHECK(cudaGetDevice(&dev));
  if (dev < 0 || dev >= 16) dev = 15;
  if (done[dev]) return;
  done[dev] = true;
  VF_CUDA_CHECK(cudaFuncSetAttribute(vf_gdp_decode_proj_kernel<1>,
      cudaFuncAttributeMaxDynamicSharedMemorySize, 90 * 1024));
  VF_CUDA_CHECK(cudaFuncSetAttribute(vf_gdp_decode_proj_kernel<4>,
      cudaFuncAttributeMaxDynamicSharedMemorySize, 90 * 1024));
  VF_CUDA_CHECK(cudaFuncSetAttribute(vf_gdp_decode_proj_kernel<8>,
      cudaFuncAttributeMaxDynamicSharedMemorySize, 90 * 1024));
  VF_CUDA_CHECK(cudaFuncSetAttribute(vf_gdp_decode_wo_kernel<1>,
      cudaFuncAttributeMaxDynamicSharedMemorySize, 90 * 1024));
  VF_CUDA_CHECK(cudaFuncSetAttribute(vf_gdp_decode_wo_kernel<4>,
      cudaFuncAttributeMaxDynamicSharedMemorySize, 90 * 1024));
  VF_CUDA_CHECK(cudaFuncSetAttribute(vf_gdp_decode_wo_kernel<8>,
      cudaFuncAttributeMaxDynamicSharedMemorySize, 90 * 1024));
}

inline bool vf_gdp_mixer_decode_fused(const GdpLayerArgs& a, const GdpWorkspace& w,
                                      cudaStream_t st) {
  if (!vf_gdp_fused_supported(a)) return false;
  vf_gdp_fused_init();
  const int prof = 0;  // profiling hooks are inert; keep graph-safe host path
  (void)prof;
  const int B = a.B;
  const int Cq = a.H * a.K, Ck = a.H * a.R * a.K, Cv = a.H * a.R * a.V;
  const int C = Cq + Ck + Cv;
  const int HV = a.H * a.V;
  const int D = a.D;
  const int mcase = (B == 1) ? 1 : (B <= 4 ? 4 : 8);

  // ---- setup static attributes once ----
  // ---- block allocation for the 4 dense matrices ----
  const int rows[4] = {Cq, Ck, Cv, HV};
  const int ndense = 80;
  int nblk[4], blk_start[4];
  {
    int total_rows = rows[0] + rows[1] + rows[2] + rows[3];
    int assigned = 0;
    for (int i = 0; i < 4; i++) {
      int nb = (int)((long long)ndense * rows[i] / total_rows);
      if (nb < 1) nb = 1;
      nblk[i] = nb;
      blk_start[i] = assigned;
      assigned += nb;
    }
    if (assigned < ndense) nblk[3] += (ndense - assigned);
  }
  const int nplain = (a.H + a.H * a.R + 7) / 8;

  VfFusedA fa{};
  fa.streams_in = a.streams_in;
  fa.read_logit = a.read_logit;
  fa.attn_norm_w = a.attn_norm_w;
  fa.signs[0] = a.rot_wq.signs; fa.signs[1] = a.rot_wk.signs;
  fa.signs[2] = a.rot_wv.signs; fa.signs[3] = a.rot_wo_gate.signs;
  fa.Hf = a.rot_wq.H; fa.Pf = a.rot_wq.P; fa.pow2 = a.rot_wq.p_pow2;
  fa.paleyB = a.rot_wq.paleyB;
  fa.codes[0] = a.wq.codes; fa.codes[1] = a.wk.codes;
  fa.codes[2] = a.wv.codes; fa.codes[3] = a.wo_gate.codes;
  fa.scales[0] = a.wq.scales; fa.scales[1] = a.wk.scales;
  fa.scales[2] = a.wv.scales; fa.scales[3] = a.wo_gate.scales;
  fa.table16 = a.wq.table16;
  fa.w_decay_w = a.w_decay_w; fa.w_beta_w = a.w_beta_w;
  fa.a_log = a.a_log; fa.dt_bias = a.dt_bias;
  fa.qkv = w.qkv; fa.gate = w.gate; fa.g = w.g; fa.beta = w.beta;
  fa.B = B; fa.D = D; fa.H = a.H; fa.K = a.K; fa.V = a.V; fa.R = a.R; fa.S = a.S;
  fa.Cq = Cq; fa.Ck = Ck; fa.Cv = Cv; fa.C = C;
  fa.ndense = ndense; fa.nplain = nplain;
  for (int i = 0; i < 4; i++) { fa.blk_start[i] = blk_start[i]; fa.nblk[i] = nblk[i]; }
  fa.eps = a.norm_eps;
  fa.prof = prof ? 1 : 0;
  const size_t shA = (size_t)D * 4 + ((B == 1) ? (size_t)D * 4 : (size_t)B * D * 2);
  {
    const dim3 grid(ndense + nplain);
    if (mcase == 1) {
      vf_gdp_decode_proj_kernel<1><<<grid, 256, shA, st>>>(fa);
    } else if (mcase == 4) {
      vf_gdp_decode_proj_kernel<4><<<grid, 256, shA, st>>>(fa);
    } else {
      vf_gdp_decode_proj_kernel<8><<<grid, 256, shA, st>>>(fa);
    }
  }
  // ---- Kernel B: conv+window+recurrence+gate ----
  {
    const dim3 grid(a.H, B);
    vf_gdp_decode_recgate_kernel<4><<<grid, 256, 0, st>>>(
        w.qkv, a.window, a.conv_w, w.g, w.beta, a.state, w.gate, a.o_norm_w,
        w.y32, w.z_norm, B, a.H, Cq, Ck, Cv, C, a.norm_eps, a.y_bf16_round,
        prof ? 1 : 0);
  }
  // ---- Kernel C: rotate + wo ----
  {
    VfFusedC fc{};
    fc.z_norm = w.z_norm;
    fc.signs = a.rot_wo.signs;
    fc.paleyB = a.rot_wo.paleyB;
    fc.Hf = a.rot_wo.H; fc.Pf = a.rot_wo.P; fc.pow2 = a.rot_wo.p_pow2;
    fc.codes = a.wo.codes; fc.scales = a.wo.scales; fc.table16 = a.wo.table16;
    fc.update = a.update_out;
    fc.B = B; fc.D = D; fc.W = HV; fc.prof = prof ? 1 : 0;
    const int ndwo = 80;
    const size_t shC = (size_t)HV * 4 + ((B == 1) ? (size_t)HV * 4 : (size_t)B * HV * 2);
    const dim3 grid(ndwo);
    if (mcase == 1) {
      vf_gdp_decode_wo_kernel<1><<<grid, 256, shC, st>>>(fc);
    } else if (mcase == 4) {
      vf_gdp_decode_wo_kernel<4><<<grid, 256, shC, st>>>(fc);
    } else {
      vf_gdp_decode_wo_kernel<8><<<grid, 256, shC, st>>>(fc);
    }
  }
  // ---- Kernel D: residual write ----
  vf_residual_write(a.streams_in, a.update_out, a.write_logit, a.retention_logit,
                    a.max_forget, a.streams_out, B, a.S, D, st);
  VF_CUDA_CHECK(cudaGetLastError());
  return true;
}
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
