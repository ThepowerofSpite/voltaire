// K2 dense kernels (header for engine reuse): rotate, compressed lm8/lm6
// prefill GEMM (SM70 wmma/HMMA.884) and small-M decode GEMV.
// Shapes are runtime values; formats are Decoder policies (LM8/LM6).
#pragma once
#include "../common/rows.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#ifndef VF_CUDA_CHECK
#define VF_CUDA_CHECK(x)                                                        \
  do {                                                                       \
    cudaError_t e_ = (x);                                                    \
    if (e_ != cudaSuccess) {                                                 \
      fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_),    \
              __FILE__, __LINE__);                                           \
      exit(1);                                                               \
    }                                                                        \
  } while (0)
#endif
#ifndef CUDA_CHECK
#define CUDA_CHECK VF_CUDA_CHECK
#endif

static uint16_t f32_to_bf16_host(float f) {
  uint32_t u;
  memcpy(&u, &f, 4);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return (uint16_t)(u >> 16);
}
static float bf16_to_f32_host(uint16_t b) {
  uint32_t u = (uint32_t)b << 16;
  float f;
  memcpy(&f, &u, 4);
  return f;
}
static float f16_to_f32_host(uint16_t h) {
  __half x;
  memcpy(&x, &h, 2);
  return __half2float(x);
}
static uint16_t f32_to_f16_host(float f) {
  __half x = __float2half_rn(f);
  uint16_t h;
  memcpy(&h, &x, 2);
  return h;
}
static float f16_bits_to_f32_host(uint16_t h) { return f16_to_f32_host(h); }

static bool is_prime(int q) {
  if (q <= 1) return false;
  for (int d = 2; d * d <= q; d++)
    if (q % d == 0) return false;
  return true;
}
struct Factors {
  int width = 0, H = 0, P = 0;
  bool p_pow2 = true;
  std::vector<int8_t> B;  // P*P when !p_pow2
  std::vector<float> A;   // not materialised; WHT is used
};
static int floor_log2(int n) { int r = 0; while ((1 << (r + 1)) <= n) r++; return r; }
static Factors make_factors(int n) {
  Factors F;
  F.width = n;
  int a_exp = -1, p = 0;
  for (int a = floor_log2(n); a >= 0; a--) {
    if (n % (1 << a)) continue;
    int pp = n >> a;
    if (pp == 1 || pp == 2 || (is_prime(pp - 1) && (pp - 1) % 4 == 3)) {
      a_exp = a;
      p = pp;
      break;
    }
  }
  if (a_exp < 0) {
    fprintf(stderr, "no Hadamard construction for %d\n", n);
    exit(1);
  }
  int h_exp, p_exp;
  if (p == 1) {
    h_exp = (a_exp <= 1) ? a_exp : a_exp / 2;
    p_exp = a_exp - h_exp;
    F.H = 1 << h_exp;
    F.P = 1 << p_exp;
    F.p_pow2 = true;
  } else if (p == 2) {
    F.H = 1 << a_exp;
    F.P = 2;
    F.p_pow2 = true;
  } else {
    F.H = 1 << a_exp;
    F.P = p;
    F.p_pow2 = false;
    const int q = p - 1;
    std::vector<int> squares(q, 0);
    for (int x = 1; x < q; x++) squares[(x * x) % q] = 1;
    std::vector<int> chi(q, 0);
    for (int r = 1; r < q; r++) chi[r] = squares[r] ? 1 : -1;
    // S[i][j]: S[0][j+1]=1, S[i+1][0]=-1, S[i+1][j+1]=chi[(j-i)%q], plus I
    F.B.assign((size_t)p * p, 0);
    auto at = [&](int i, int j) -> int {
      int v = 0;
      if (i == 0 && j >= 1) v = 1;
      else if (j == 0 && i >= 1) v = -1;
      else if (i >= 1 && j >= 1) v = chi[((j - 1) - (i - 1) + q) % q];
      if (i == j) v += 1;
      return v;
    };
    for (int i = 0; i < p; i++)
      for (int j = 0; j < p; j++) F.B[(size_t)i * p + j] = (int8_t)at(i, j);
  }
  return F;
}

// ---------------------------------------------------------------------------
// device helpers
// ---------------------------------------------------------------------------
__device__ __forceinline__ float d_silu_unused(float x) { return x / (1.f + expf(-x)); }

__device__ __forceinline__ uint16_t d_f32_to_bf16_rne(float f) {
  uint32_t u = __float_as_uint(f);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return (uint16_t)(u >> 16);
}

// Weight-format decoder policies.  The multiply kernels below are format
// agnostic; a new packed format only needs another policy with these members.
struct LM8 {
  static constexpr int TABLE = 256;
  static constexpr int BITS = 8;
  static __device__ __forceinline__ int rowbytes(int K) { return K; }
  // 4 consecutive codes of one row, packed into one uint32
  static __device__ __forceinline__ uint32_t load_chunk(const uint8_t* codes,
                                                        size_t rowbase,
                                                        int k0, int kc) {
    return *reinterpret_cast<const uint32_t*>(codes + rowbase + k0 + kc * 4);
  }
  // 4 codes -> 4 fp16 table entries as 8 bytes (two half2)
  static __device__ __forceinline__ uint2 decode4(const uint16_t* tab, uint32_t cv) {
    const uint32_t lo =
        (uint32_t)tab[cv & 255] | ((uint32_t)tab[(cv >> 8) & 255] << 16);
    const uint32_t hi =
        (uint32_t)tab[(cv >> 16) & 255] | ((uint32_t)tab[(cv >> 24) & 255] << 16);
    return make_uint2(lo, hi);
  }
  struct Raw16 { uint4 v; };
  static __device__ __forceinline__ Raw16 load16_cs(const uint8_t* cw, int base, int lane) {
    Raw16 r;
    const void* p = cw + base + lane * 16;
    asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.v.x), "=r"(r.v.y), "=r"(r.v.z), "=r"(r.v.w) : "l"(p));
    return r;
  }
  static __device__ __forceinline__ void decode16_raw(const Raw16& r, const float* tabf, float w[16]) {
    const uint32_t vv[4] = {r.v.x, r.v.y, r.v.z, r.v.w};
#pragma unroll
    for (int g = 0; g < 4; g++) {
      w[4 * g + 0] = tabf[vv[g] & 255];
      w[4 * g + 1] = tabf[(vv[g] >> 8) & 255];
      w[4 * g + 2] = tabf[(vv[g] >> 16) & 255];
      w[4 * g + 3] = tabf[(vv[g] >> 24) & 255];
    }
  }
  // 16 consecutive codes of one row -> 16 float table values
  static __device__ __forceinline__ void decode16(const uint8_t* cw, int base,
                                                  int lane, const float* tabf,
                                                  float w[16]) {
    decode16_raw(load16_cs(cw, base, lane), tabf, w);
  }
};
struct LM6 {
  static constexpr int TABLE = 64;
  static constexpr int BITS = 6;
  static __device__ __forceinline__ int rowbytes(int K) { return K * 3 / 4; }
  static __device__ __forceinline__ uint32_t load_chunk(const uint8_t* codes,
                                                        size_t rowbase,
                                                        int k0, int kc) {
    const uint8_t* pp = codes + rowbase + (size_t)k0 * 3 / 4 + (size_t)kc * 3;
    return (uint32_t)pp[0] | ((uint32_t)pp[1] << 8) | ((uint32_t)pp[2] << 16);
  }
  static __device__ __forceinline__ uint2 decode4(const uint16_t* tab, uint32_t cv) {
    const uint32_t lo =
        (uint32_t)tab[cv & 63] | ((uint32_t)tab[(cv >> 6) & 63] << 16);
    const uint32_t hi =
        (uint32_t)tab[(cv >> 12) & 63] | ((uint32_t)tab[(cv >> 18) & 63] << 16);
    return make_uint2(lo, hi);
  }
  struct Raw16 { uint32_t p0, p1, p2; };
  static __device__ __forceinline__ Raw16 load16_cs(const uint8_t* cw, int base, int lane) {
    const size_t off = (size_t)(base / 4) * 3 + (size_t)lane * 12;
    Raw16 r;
    asm("ld.global.cs.u32 %0, [%1];" : "=r"(r.p0) : "l"(cw + off));
    asm("ld.global.cs.u32 %0, [%1];" : "=r"(r.p1) : "l"(cw + off + 4));
    asm("ld.global.cs.u32 %0, [%1];" : "=r"(r.p2) : "l"(cw + off + 8));
    return r;
  }
  static __device__ __forceinline__ void decode16_raw(const Raw16& r, const float* tabf, float w[16]) {
    const uint32_t p0 = r.p0, p1 = r.p1, p2 = r.p2;
    w[0]  = tabf[p0 & 63u];
    w[1]  = tabf[(p0 >> 6) & 63u];
    w[2]  = tabf[(p0 >> 12) & 63u];
    w[3]  = tabf[(p0 >> 18) & 63u];
    w[4]  = tabf[(p0 >> 24) & 63u];
    w[5]  = tabf[((p0 >> 30) | (p1 << 2)) & 63u];
    w[6]  = tabf[(p1 >> 4) & 63u];
    w[7]  = tabf[(p1 >> 10) & 63u];
    w[8]  = tabf[(p1 >> 16) & 63u];
    w[9]  = tabf[(p1 >> 22) & 63u];
    w[10] = tabf[((p1 >> 28) | (p2 << 4)) & 63u];
    w[11] = tabf[(p2 >> 2) & 63u];
    w[12] = tabf[(p2 >> 8) & 63u];
    w[13] = tabf[(p2 >> 14) & 63u];
    w[14] = tabf[(p2 >> 20) & 63u];
    w[15] = tabf[(p2 >> 26) & 63u];
  }
  static __device__ __forceinline__ void decode16(const uint8_t* cw, int base,
                                                  int lane, const float* tabf,
                                                  float w[16]) {
    decode16_raw(load16_cs(cw, base, lane), tabf, w);
  }
};

// ---------------------------------------------------------------------------
// rotate kernel: one block per token row, BLOCK threads, dynamic fp32 smem[K]
// PMODE: 0 = P is a power of two (WHT over P), 12 = Paley(12), 1 = generic
// Paley matrix Bmat (P x P); the generic path needs smem for input and output
// (2*K floats) because the transform cannot be done in place for runtime P.
// ---------------------------------------------------------------------------
template <int BLOCK, int PMODE>
__global__ void __launch_bounds__(BLOCK)
rotate_kernel(const uint16_t* __restrict__ xbf,  // bf16 [M, K]
              const int8_t* __restrict__ signs,  // [K]
              const int8_t* __restrict__ Bmat,   // P*P when PMODE==1, else null
              __half* __restrict__ z,            // fp16 [M, K]
              float* __restrict__ rowscale,      // [M]
              int K, int H, int P) {
  extern __shared__ float sm[];
  __shared__ float red[BLOCK / 32];
  __shared__ int8_t sB[256];  // paley matrix copy for PMODE 12 (144 entries)
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int row = blockIdx.x;
  const int nwarps = BLOCK / 32;
  // PMODE 0: P is a power of two, log2(P) known at runtime (shifts only);
  // PMODE 12: Paley(12), P is the compile-time constant 12;
  // PMODE 1: generic Paley matrix Bmat, runtime P.
  const int logP = __ffs(P) - 1;
  const int Pc = (PMODE == 12) ? 12 : P;

  if constexpr (PMODE == 12) {
    if (tid < 144) sB[tid] = Bmat[tid];
  }
  const uint16_t* xr = xbf + (size_t)row * K;
  for (int i = tid; i < K; i += BLOCK) {
    const float v = __uint_as_float((uint32_t)xr[i] << 16);
    sm[i] = v * (float)signs[i];
  }
  __syncthreads();

  const int logH = __ffs(H) - 1;
  for (int s = 0; s < logH; s++) {
    const int m = 1 << s;
    for (int p = tid; p < K / 2; p += BLOCK) {
      int j, t;
      if constexpr (PMODE == 0) {
        j = p & (P - 1);
        t = p >> logP;
      } else if constexpr (PMODE == 12) {
        j = p % 12;
        t = p / 12;
      } else {
        j = p % P;
        t = p / P;
      }
      const int i0 = (t & (m - 1)) | ((t & ~(m - 1)) << 1);
      const int i1 = i0 | m;
      const int e0 = i0 * Pc + j, e1 = i1 * Pc + j;
      const float a = sm[e0], b = sm[e1];
      sm[e0] = a + b;
      sm[e1] = a - b;
    }
    __syncthreads();
  }
  float* res = sm;
  if constexpr (PMODE == 0) {
    for (int s = 0; s < logP; s++) {
      const int m = 1 << s;
      const int half = P >> 1;
      const int loghalf = logP - 1;
      for (int p = tid; p < K / 2; p += BLOCK) {
        const int i = p >> loghalf;
        const int jj = p & (half - 1);
        const int j0 = (jj & (m - 1)) | ((jj & ~(m - 1)) << 1);
        const int e0 = i * P + j0, e1 = e0 + m;
        const float a = sm[e0], b = sm[e1];
        sm[e0] = a + b;
        sm[e1] = a - b;
      }
      __syncthreads();
    }
  } else if constexpr (PMODE == 12) {
    // 12 input values in registers, 3 independent output chains at a time.
    for (int i = tid; i < H; i += BLOCK) {
      float w[12];
#pragma unroll
      for (int j = 0; j < 12; j++) w[j] = sm[i * 12 + j];
#pragma unroll 3
      for (int m = 0; m < 12; m++) {
        float s = 0.f;
#pragma unroll
        for (int j = 0; j < 12; j++) s = fmaf(w[j], (float)sB[m * 12 + j], s);
        sm[i * 12 + m] = s;
      }
    }
    __syncthreads();
  } else {
    float* out = sm + K;
    for (int i = tid; i < H; i += BLOCK) {
      for (int m = 0; m < P; m++) {
        float s = 0.f;
        for (int j = 0; j < P; j++)
          s = fmaf(sm[i * P + j], (float)__ldg(Bmat + m * P + j), s);
        out[i * P + m] = s;
      }
    }
    __syncthreads();
    res = out;
  }

  const float inv = rsqrtf((float)K);
  float lmax = 0.f;
  for (int i = tid; i < K; i += BLOCK) {
    const float v = res[i] * inv;
    res[i] = v;
    lmax = fmaxf(lmax, fabsf(v));
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, o));
  if (lane == 0) red[wid] = lmax;
  __syncthreads();
  float mabs = 0.f;
  if (wid == 0) {
    float v = (lane < nwarps) ? red[lane] : 0.f;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
      v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    if (lane == 0) red[0] = v;
  }
  __syncthreads();
  mabs = red[0];

  // Scale the row so max|z| lands in [2^13, 2^14): large rows are scaled down,
  // small rows are scaled UP (so small activations stay in FP16's normal range
  // instead of falling into subnormals). Power-of-two scaling does not change
  // the mantissa rounding; rowscale is undone in FP32.
  int e = 0;
  if (mabs > 0.f) {
    e = (int)floorf(log2f(mabs)) - 13;
    if (e < -120) e = -120;
    if (e > 120) e = 120;
  }
  const float down = exp2f(-(float)e);
  const float up = exp2f((float)e);
  __half* zr = z + (size_t)row * K;
  for (int i = tid; i < K; i += BLOCK)
    zr[i] = __float2half_rn(res[i] * down);
  if (tid == 0) rowscale[row] = up;
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// dense prefill kernel: SM70 wmma 16x16x16, BM tokens x BN=64 rows x BK cols.
// Weights are decoded once per block into shared memory and reused over BM
// tokens; A is prefetched to registers while the tensor cores run and committed
// alongside the decoded B tile (double-buffered shared memory).
// Template config: BM tokens, NW warps, BK=16/32, shared strides PA/PB,
// MINB minimum blocks/SM (launch_bounds).  The epilogue stages one 16-row-slice
// per warp group at a time, so shared memory does not need a BM x 64 FP32 tile.
// ---------------------------------------------------------------------------
static const int PBN = 64;

template <int NW> __host__ __device__ constexpr int pf_mgroups() {
  return (NW <= 8) ? 4 : ((NW == 16) ? 8 : 16);
}

template <int BM, int NW, int BK, int PA, int PB>
struct __align__(32) PrefillSharedT2 {
  union {
    struct {
      __half A[2][BM * PA];
      __half B[2][PBN * PB];
    } w;
    float os[pf_mgroups<NW>() * 16 * PBN];
  };
  uint32_t tab[256];
  float rowscale[BM];
  float nscale[PBN];
};

// decode 4 codes using a 32-bit-per-entry shared table.
template <class DEC>
__device__ __forceinline__ uint2 decode4_u32(const uint32_t* __restrict__ tab,
                                             uint32_t cv) {
  int c0, c1, c2, c3;
  if constexpr (DEC::BITS == 8) {
    c0 = cv & 255; c1 = (cv >> 8) & 255; c2 = (cv >> 16) & 255; c3 = (cv >> 24) & 255;
  } else {
    c0 = cv & 63; c1 = (cv >> 6) & 63; c2 = (cv >> 12) & 63; c3 = (cv >> 18) & 63;
  }
  const uint32_t t0 = tab[c0], t1 = tab[c1], t2 = tab[c2], t3 = tab[c3];
  return make_uint2(t0 | (t1 << 16), t2 | (t3 << 16));
}

template <class DEC, bool OUT_F32, int BM, int NW, int BK, int PA, int PB, int MINB>
__global__ void __launch_bounds__(NW * 32, MINB)
dense_prefill_kernel(const __half* __restrict__ z, const float* __restrict__ zscale,
                     const uint8_t* __restrict__ codes,
                     const uint16_t* __restrict__ scales,
                     const uint16_t* __restrict__ table16,
                     void* __restrict__ out, int M, int N, int K, int out_ld,
                     int out_off) {
  static_assert(NW * 32 >= DEC::TABLE, "every thread loads one table entry");
  using namespace nvcuda;
  using Shared = PrefillSharedT2<BM, NW, BK, PA, PB>;
  extern __shared__ __align__(32) unsigned char dyn_smem[];
  Shared& sh = *reinterpret_cast<Shared*>(dyn_smem);
  constexpr int PNTHREADS = NW * 32;
  constexpr int MGROUPS = pf_mgroups<NW>();
  constexpr int MTPW = BM / (MGROUPS * 16);
  static_assert(MTPW >= 1, "too many warps for BM");
  constexpr int ACHUNK_PER_ROW = BK / 8;  // uint4 = 8 halfs
  constexpr int ACHUNKS = BM * ACHUNK_PER_ROW;
  constexpr int CA = ACHUNKS / PNTHREADS;
  static_assert(CA >= 1 && ACHUNKS % PNTHREADS == 0, "bad A chunk split");
  constexpr int BCHUNKS = PBN * (BK / 4);  // 4 codes per chunk
  constexpr int CB = (BCHUNKS + PNTHREADS - 1) / PNTHREADS;
  constexpr bool BDENSE = (BCHUNKS >= PNTHREADS && BCHUNKS % PNTHREADS == 0);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int warp_m = warp & (MGROUPS - 1);
  const int warp_n = warp / MGROUPS;
  const int m0 = blockIdx.y * BM;
  const int n0 = blockIdx.x * PBN;
  const int rowbytes = DEC::rowbytes(K);
  const int KT = K / BK;
  const int tabsize = DEC::TABLE;

  if (tid < tabsize) sh.tab[tid] = table16[tid];
  if (tid < BM)
    sh.rowscale[tid] = (m0 + tid < M) ? zscale[m0 + tid] : 0.f;
  if (tid < PBN)
    sh.nscale[tid] = (n0 + tid < N) ? __half2float(*reinterpret_cast<const __half*>(&scales[n0 + tid])) : 0.f;
  __syncthreads();

  constexpr int A_ROW_STEP = PNTHREADS / ACHUNK_PER_ROW;
  constexpr int B_CPR = BK / 4;
  constexpr int B_ROW_STEP = PNTHREADS / B_CPR;
  const int a_row0 = tid / ACHUNK_PER_ROW;
  const int a_k = (tid % ACHUNK_PER_ROW) * 8;
  const int b_r0 = tid / B_CPR;
  const int b_k = (tid % B_CPR) * 4;

  struct Prep {
    uint4 av[CA];
    uint32_t cv[CB];
  };
  auto prefetch = [&](int kt, Prep& p) {
    const int k0 = kt * BK;
#pragma unroll
    for (int i = 0; i < CA; i++) {
      const int m = a_row0 + i * A_ROW_STEP;
      if (m0 + m < M)
        p.av[i] = *reinterpret_cast<const uint4*>(z + (size_t)(m0 + m) * K + k0 + a_k);
      else
        p.av[i] = make_uint4(0, 0, 0, 0);
    }
#pragma unroll
    for (int i = 0; i < CB; i++) {
      if (BDENSE || (tid + i * PNTHREADS < BCHUNKS)) {
        const int r = b_r0 + i * B_ROW_STEP;
        if (n0 + r < N)
          p.cv[i] = DEC::load_chunk(codes, (size_t)(n0 + r) * rowbytes, k0, b_k / 4);
        else
          p.cv[i] = 0;
      }
    }
  };
  auto commit_tile = [&](const Prep& p, int buf) {
#pragma unroll
    for (int i = 0; i < CA; i++) {
      const int m = a_row0 + i * A_ROW_STEP;
      *reinterpret_cast<uint4*>(&sh.w.A[buf][m * PA + a_k]) = p.av[i];
    }
#pragma unroll
    for (int i = 0; i < CB; i++) {
      if (BDENSE || (tid + i * PNTHREADS < BCHUNKS)) {
        const int r = b_r0 + i * B_ROW_STEP;
        uint2 val = make_uint2(0, 0);
        if (n0 + r < N) val = decode4_u32<DEC>(sh.tab, p.cv[i]);
        *reinterpret_cast<uint2*>(&sh.w.B[buf][r * PB + b_k]) = val;
      }
    }
  };

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[MTPW][2];
#pragma unroll
  for (int mi = 0; mi < MTPW; mi++)
#pragma unroll
    for (int ni = 0; ni < 2; ni++) wmma::fill_fragment(acc[mi][ni], 0.f);

  Prep cur;
  prefetch(0, cur);
  commit_tile(cur, 0);
  __syncthreads();
  int buf = 0;

  for (int kt = 0; kt < KT; kt++) {
    Prep nxt;
    if (kt + 1 < KT) prefetch(kt + 1, nxt);
    if constexpr (BK == 32) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> af0[MTPW], af1[MTPW];
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> bf0[2], bf1[2];
#pragma unroll
      for (int mi = 0; mi < MTPW; mi++)
        wmma::load_matrix_sync(af0[mi],
                               &sh.w.A[buf][(warp_m * MTPW * 16 + mi * 16) * PA + 0], PA);
      wmma::load_matrix_sync(bf0[0], &sh.w.B[buf][(warp_n * 32 + 0) * PB + 0], PB);
      wmma::load_matrix_sync(bf0[1], &sh.w.B[buf][(warp_n * 32 + 16) * PB + 0], PB);
#pragma unroll
      for (int mi = 0; mi < MTPW; mi++)
        wmma::load_matrix_sync(af1[mi],
                               &sh.w.A[buf][(warp_m * MTPW * 16 + mi * 16) * PA + 16], PA);
      wmma::load_matrix_sync(bf1[0], &sh.w.B[buf][(warp_n * 32 + 0) * PB + 16], PB);
      wmma::load_matrix_sync(bf1[1], &sh.w.B[buf][(warp_n * 32 + 16) * PB + 16], PB);
#pragma unroll
      for (int mi = 0; mi < MTPW; mi++)
#pragma unroll
        for (int ni = 0; ni < 2; ni++)
          wmma::mma_sync(acc[mi][ni], af0[mi], bf0[ni], acc[mi][ni]);
#pragma unroll
      for (int mi = 0; mi < MTPW; mi++)
#pragma unroll
        for (int ni = 0; ni < 2; ni++)
          wmma::mma_sync(acc[mi][ni], af1[mi], bf1[ni], acc[mi][ni]);
    } else {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> af[MTPW];
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> bf[2];
#pragma unroll
      for (int mi = 0; mi < MTPW; mi++)
        wmma::load_matrix_sync(af[mi],
                               &sh.w.A[buf][(warp_m * MTPW * 16 + mi * 16) * PA + 0], PA);
      wmma::load_matrix_sync(bf[0], &sh.w.B[buf][(warp_n * 32 + 0) * PB + 0], PB);
      wmma::load_matrix_sync(bf[1], &sh.w.B[buf][(warp_n * 32 + 16) * PB + 0], PB);
#pragma unroll
      for (int mi = 0; mi < MTPW; mi++)
#pragma unroll
        for (int ni = 0; ni < 2; ni++)
          wmma::mma_sync(acc[mi][ni], af[mi], bf[ni], acc[mi][ni]);
    }
    if (kt + 1 < KT) commit_tile(nxt, buf ^ 1);
    __syncthreads();
    buf ^= 1;
  }

  // epilogue: one mi slice at a time (MGROUPS*16 rows x 64 cols FP32)
  constexpr int EROWS = MGROUPS * 16;
  float* os = sh.os;
#pragma unroll
  for (int mi = 0; mi < MTPW; mi++) {
#pragma unroll
    for (int ni = 0; ni < 2; ni++)
      wmma::store_matrix_sync(os + (warp_m * 16) * PBN + (warp_n * 32 + ni * 16),
                              acc[mi][ni], PBN, wmma::mem_row_major);
    __syncthreads();
    for (int idx = tid; idx < EROWS * PBN; idx += PNTHREADS) {
      const int m_local = idx / PBN, n = idx % PBN;
      const int m = (m_local >> 4) * MTPW * 16 + mi * 16 + (m_local & 15);
      const int gm = m0 + m, gn = n0 + n;
      if (gm >= M || gn >= N) continue;
      const float v = os[idx] * sh.rowscale[m] * sh.nscale[n];
      const size_t oi = (size_t)gm * out_ld + out_off + gn;
      if (OUT_F32) {
        reinterpret_cast<float*>(out)[oi] = v;
      } else {
        reinterpret_cast<uint16_t*>(out)[oi] = d_f32_to_bf16_rne(v);
      }
    }
    __syncthreads();
  }
}

// ---------------------------------------------------------------------------

__device__ __forceinline__ void vf_mma_m8n8k4_f32(
    float d[8], const uint32_t a[2], const uint32_t b[2]) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3, %4, %5, %6, %7}, "
      "{%8, %9}, {%10, %11}, "
      "{%0, %1, %2, %3, %4, %5, %6, %7};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
        "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a[0]), "r"(a[1]), "r"(b[0]), "r"(b[1]));
}

// 100% bit-identical SM70 HMMA.884 K-outer interleaved dense prefill kernel (BM=128, BN=128, BK=32, 2 blk/SM).
template <class DEC, bool OUT_F32>
__global__ void __launch_bounds__(256, 2)
dense_prefill_mma884_kernel(const __half* __restrict__ z, const float* __restrict__ zscale,
                            const uint8_t* __restrict__ codes,
                            const uint16_t* __restrict__ scales,
                            const uint16_t* __restrict__ table16,
                            void* __restrict__ out, int M, int N, int K, int out_ld,
                            int out_off) {
  constexpr int BM = 128, BN = 128, BK = 32, PA = 36, PB = 36;
  constexpr int WM_TILES = 4, WN_TILES = 2;

  __shared__ __align__(16) __half shA[2][BM * PA];   // 18,432 B
  __shared__ __align__(16) __half shB[2][BN * PB];   // 18,432 B
  __shared__ uint32_t tab[256];                      //  1,024 B
  __shared__ float rowscale[BM];                     //    512 B
  __shared__ float nscale[BN];                       //    512 B (38,912 B -> 2 blk/SM = 76 KB <= 96 KB)

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int warp_m = warp & 1;   // 0..1 (64 rows each)
  const int warp_n = warp >> 1;  // 0..3 (32 cols each)
  const int m0 = blockIdx.y * BM;
  const int n0 = blockIdx.x * BN;
  const int rowbytes = DEC::rowbytes(K);
  const int KT = K / BK;

  if (tid < DEC::TABLE) tab[tid] = table16[tid];
  if (tid < BM) rowscale[tid] = (m0 + tid < M) ? zscale[m0 + tid] : 0.f;
  if (tid < BN) nscale[tid] = (n0 + tid < N) ? __half2float(*reinterpret_cast<const __half*>(&scales[n0 + tid])) : 0.f;

  // A loads: 128 rows x 32 half = 512 uint4 -> 2 uint4/thread
  const int a_r0 = tid >> 2;
  const int a_r1 = a_r0 + 64;
  const int a_c  = (tid & 3) * 8;
  const bool a_ok0 = (m0 + a_r0 < M);
  const bool a_ok1 = (m0 + a_r1 < M);
  const __half* a_p0 = z + (size_t)(m0 + a_r0) * K + a_c;
  const __half* a_p1 = z + (size_t)(m0 + a_r1) * K + a_c;

  // B loads: 128 rows x 32 codes -> 2 threads/row (16 codes/thread)
  const int b_r = tid >> 1;
  const int b_seg = tid & 1;
  const bool b_ok = (n0 + b_r < N);
  const uint8_t* b_base = codes + (size_t)(n0 + b_r) * rowbytes;

  // SM70 m8n8k4 quadpair lane mapping
  const int a0 = lane & 1;
  const int a1 = (lane >> 1) & 1;
  const int q0 = (lane >> 2) & 1;
  const int q1 = (lane >> 3) & 1;
  const int lb = (lane >> 4) & 1;
  const int t_loc = (lane & 3) | (lb << 2);
  const int wm_row0 = warp_m * 64 + q0 * 8 + t_loc;
  const int wn_row0 = warp_n * 32 + q1 * 8 + t_loc;

  auto fetch_a = [&](int kt, uint4& av0, uint4& av1) {
    const int k0 = kt * BK;
    av0 = a_ok0 ? *reinterpret_cast<const uint4*>(a_p0 + k0) : make_uint4(0, 0, 0, 0);
    av1 = a_ok1 ? *reinterpret_cast<const uint4*>(a_p1 + k0) : make_uint4(0, 0, 0, 0);
  };
  auto commit_a = [&](int buf, uint4 av0, uint4 av1) {
    uint2* d0 = reinterpret_cast<uint2*>(&shA[buf][a_r0 * PA + a_c]);
    uint2* d1 = reinterpret_cast<uint2*>(&shA[buf][a_r1 * PA + a_c]);
    d0[0] = make_uint2(av0.x, av0.y);
    d0[1] = make_uint2(av0.z, av0.w);
    d1[0] = make_uint2(av1.x, av1.y);
    d1[1] = make_uint2(av1.z, av1.w);
  };

  struct BPref { uint32_t w[4]; };
  auto fetch_b = [&](int kt, BPref& bp) {
    bp.w[0] = bp.w[1] = bp.w[2] = bp.w[3] = 0u;
    if (!b_ok) return;
    if constexpr (DEC::BITS == 8) {
      const uint4 v = *reinterpret_cast<const uint4*>(b_base + kt * 32 + b_seg * 16);
      bp.w[0] = v.x; bp.w[1] = v.y; bp.w[2] = v.z; bp.w[3] = v.w;
    } else {
      const uint8_t* p = b_base + kt * 24 + b_seg * 12;
      bp.w[0] = *reinterpret_cast<const uint32_t*>(p + 0);
      bp.w[1] = *reinterpret_cast<const uint32_t*>(p + 4);
      bp.w[2] = *reinterpret_cast<const uint32_t*>(p + 8);
    }
  };
  auto commit_b_part = [&](int buf, const BPref& bp, int half_part) {
    const int c_off = b_seg * 16 + half_part * 8;
    uint2 v0 = make_uint2(0, 0), v1 = make_uint2(0, 0);
    if (b_ok) {
      if constexpr (DEC::BITS == 8) {
        v0 = decode4_u32<DEC>(tab, bp.w[half_part * 2 + 0]);
        v1 = decode4_u32<DEC>(tab, bp.w[half_part * 2 + 1]);
      } else {
        uint32_t cv0, cv1;
        if (half_part == 0) {
          cv0 = bp.w[0] & 0xffffffu;
          cv1 = (bp.w[0] >> 24) | ((bp.w[1] & 0xffffu) << 8);
        } else {
          cv0 = (bp.w[1] >> 16) | ((bp.w[2] & 0xffu) << 16);
          cv1 = bp.w[2] >> 8;
        }
        v0 = decode4_u32<DEC>(tab, cv0);
        v1 = decode4_u32<DEC>(tab, cv1);
      }
    }
    *reinterpret_cast<uint2*>(&shB[buf][b_r * PB + c_off + 0]) = v0;
    *reinterpret_cast<uint2*>(&shB[buf][b_r * PB + c_off + 4]) = v1;
  };

  float acc[WM_TILES][WN_TILES][8];
#pragma unroll
  for (int mi = 0; mi < WM_TILES; ++mi)
#pragma unroll
    for (int ni = 0; ni < WN_TILES; ++ni)
#pragma unroll
      for (int e = 0; e < 8; ++e) acc[mi][ni][e] = 0.f;

  uint4 av0, av1;
  BPref bp;
  fetch_a(0, av0, av1);
  fetch_b(0, bp);
  __syncthreads();
  commit_a(0, av0, av1);
  commit_b_part(0, bp, 0);
  commit_b_part(0, bp, 1);
  __syncthreads();

  int buf = 0;
  for (int kt = 0; kt < KT; ++kt) {
    const bool has_next = (kt + 1 < KT);
    if (has_next) {
      fetch_a(kt + 1, av0, av1);
      fetch_b(kt + 1, bp);
    }

    uint32_t fa[2][WM_TILES][2];
    uint32_t fb[2][WN_TILES][2];
    auto load_ab = [&](int reg_buf, int k4) {
#pragma unroll
      for (int mi = 0; mi < WM_TILES; ++mi) {
        const uint2 v = *reinterpret_cast<const uint2*>(&shA[buf][(wm_row0 + mi * 16) * PA + k4]);
        fa[reg_buf][mi][0] = v.x; fa[reg_buf][mi][1] = v.y;
      }
#pragma unroll
      for (int ni = 0; ni < WN_TILES; ++ni) {
        const uint2 v = *reinterpret_cast<const uint2*>(&shB[buf][(wn_row0 + ni * 16) * PB + k4]);
        fb[reg_buf][ni][0] = v.x; fb[reg_buf][ni][1] = v.y;
      }
    };

    load_ab(0, 0);
#pragma unroll
    for (int step = 0; step < 8; ++step) {
      const int cur_r = step & 1;
      if (step + 1 < 8) load_ab(cur_r ^ 1, (step + 1) * 4);
      if (has_next && step == 4) commit_a(buf ^ 1, av0, av1);
      if (has_next && step == 5) commit_b_part(buf ^ 1, bp, 0);
      if (has_next && step == 6) commit_b_part(buf ^ 1, bp, 1);
#pragma unroll
      for (int mi = 0; mi < WM_TILES; ++mi)
#pragma unroll
        for (int ni = 0; ni < WN_TILES; ++ni)
          vf_mma_m8n8k4_f32(acc[mi][ni], fa[cur_r][mi], fb[cur_r][ni]);
    }
    if (has_next) __syncthreads();
    buf ^= 1;
  }

  // Direct coalesced epilogue (zero epilogue smem, zero barriers)
  const int r_base = warp_m * 64 + q0 * 8 + a0 + 4 * lb;
  const int c_base = warp_n * 32 + q1 * 8 + 2 * a1;
#pragma unroll
  for (int mi = 0; mi < WM_TILES; ++mi) {
    const int mr0 = r_base + mi * 16;
    const int mr1 = mr0 + 2;
    const float rs0 = rowscale[mr0];
    const float rs1 = rowscale[mr1];
    const int gm0 = m0 + mr0;
    const int gm1 = m0 + mr1;
#pragma unroll
    for (int ni = 0; ni < WN_TILES; ++ni) {
      const int nc0 = c_base + ni * 16;
      const int nc1 = nc0 + 4;
      const float ns0 = nscale[nc0 + 0], ns1 = nscale[nc0 + 1];
      const float ns2 = nscale[nc1 + 0], ns3 = nscale[nc1 + 1];
      const int gn0 = n0 + nc0;
      const int gn1 = n0 + nc1;
      auto store_pair = [&](int gm, int gn, float v0, float v1) {
        if (gm >= M) return;
        const size_t oi = (size_t)gm * out_ld + out_off + gn;
        if constexpr (OUT_F32) {
          if (gn + 1 < N && ((oi & 1) == 0)) {
            *reinterpret_cast<float2*>(reinterpret_cast<float*>(out) + oi) = make_float2(v0, v1);
          } else {
            if (gn < N) reinterpret_cast<float*>(out)[oi] = v0;
            if (gn + 1 < N) reinterpret_cast<float*>(out)[oi + 1] = v1;
          }
        } else {
          if (gn + 1 < N && ((oi & 1) == 0)) {
            const uint32_t pk = (uint32_t)d_f32_to_bf16_rne(v0) | ((uint32_t)d_f32_to_bf16_rne(v1) << 16);
            *reinterpret_cast<uint32_t*>(reinterpret_cast<uint16_t*>(out) + oi) = pk;
          } else {
            if (gn < N) reinterpret_cast<uint16_t*>(out)[oi] = d_f32_to_bf16_rne(v0);
            if (gn + 1 < N) reinterpret_cast<uint16_t*>(out)[oi + 1] = d_f32_to_bf16_rne(v1);
          }
        }
      };
      store_pair(gm0, gn0, acc[mi][ni][0] * rs0 * ns0, acc[mi][ni][1] * rs0 * ns1);
      store_pair(gm1, gn0, acc[mi][ni][2] * rs1 * ns0, acc[mi][ni][3] * rs1 * ns1);
      store_pair(gm0, gn1, acc[mi][ni][4] * rs0 * ns2, acc[mi][ni][5] * rs0 * ns3);
      store_pair(gm1, gn1, acc[mi][ni][6] * rs1 * ns2, acc[mi][ni][7] * rs1 * ns3);
    }
  }
}

// dense decode kernel: one warp per output row, 16 columns per lane per step
// ---------------------------------------------------------------------------
template <class DEC, bool OUT_F32, int MMAX>
__global__ void __launch_bounds__(256)
dense_decode_kernel(const __half* __restrict__ z, const float* __restrict__ zscale,
                    const uint8_t* __restrict__ codes,
                    const uint16_t* __restrict__ scales,
                    const uint16_t* __restrict__ table16,
                    void* __restrict__ out, int M, int N, int K, int out_ld,
                    int out_off) {
  static_assert(256 >= DEC::TABLE, "every thread loads one table entry");
  // MMAX == 1: FP32 activation tile in shared memory (fastest single token).
  // MMAX > 1: the rotated activation is already FP16 (power-of-two scaled), so
  //   it is stored as __half in a half2 permuted layout (fits 8 x 3072 x 2 B).
  extern __shared__ float sx[];  // see layouts below
  __half* sxh = reinterpret_cast<__half*>(sx);
  __shared__ float tab[256];
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const int tabsize = DEC::TABLE;
  if (tid < tabsize) tab[tid] = __half2float(*reinterpret_cast<const __half*>(&table16[tid]));
  if (MMAX == 1) {
    for (int i = tid; i < M * K; i += blockDim.x) {
      const int m = i / K, k = i % K;
      const int blk = k / 512, r = k % 512;
      const int j = r / 16, l = r % 16;
      // physical layout: [m][blk][step=l][lane=j] -> lane reads stride-1
      const int phys = m * K + blk * 512 + l * 32 + j;
      sx[phys] = __half2float(z[(size_t)m * K + k]) * zscale[m];
    }
  } else {
    for (int i = tid; i < M * K; i += blockDim.x) {
      const int m = i / K, k = i % K;
      const int blk = k / 512, r = k % 512;
      const int j = r % 16, l = r / 16;  // l = lane, j = step inside lane's 16
      // half2 layout: [m][blk][jp=j/2][lane] holds steps (2jp, 2jp+1)
      const int phys = m * K + blk * 512 + (j >> 1) * 64 + l * 2 + (j & 1);
      sxh[phys] = z[(size_t)m * K + k];
    }
  }
  __syncthreads();
  const int rowbytes = DEC::rowbytes(K);

  for (int row = blockIdx.x * 8 + wid; row < N; row += gridDim.x * 8) {
    const uint8_t* cw = codes + (size_t)row * rowbytes;
    float acc0[MMAX], acc1[MMAX];
#pragma unroll
    for (int m = 0; m < MMAX; m++) {
      acc0[m] = 0.f;
      acc1[m] = 0.f;
    }
    for (int base = 0; base < K; base += 512) {
      float w[16];
      DEC::decode16(cw, base, lane, tab, w);
      if (MMAX == 1) {
        const float* xp = sx + base + lane;
#pragma unroll
        for (int j = 0; j < 16; j += 2) {
          acc0[0] = fmaf(w[j], xp[j * 32], acc0[0]);
          acc1[0] = fmaf(w[j + 1], xp[(j + 1) * 32], acc1[0]);
        }
      } else {
#pragma unroll
        for (int m = 0; m < MMAX; m++) {
          if (m < M) {
            const __half2* xp = reinterpret_cast<const __half2*>(sxh + m * K + base);
#pragma unroll
            for (int jp = 0; jp < 8; jp++) {
              const float2 f = __half22float2(xp[jp * 32 + lane]);
              acc0[m] = fmaf(w[2 * jp], f.x, acc0[m]);
              acc1[m] = fmaf(w[2 * jp + 1], f.y, acc1[m]);
            }
          }
        }
      }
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
        const size_t oi = (size_t)m * out_ld + out_off + row;
        if (OUT_F32)
          reinterpret_cast<float*>(out)[oi] = y;
        else
          reinterpret_cast<uint16_t*>(out)[oi] = d_f32_to_bf16_rne(y);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Host API (engine-facing).  All shapes are runtime values from the caller;
// the packed weight format is selected by DenseWeight::rate (8 = lm8, 6 = lm6).
// ---------------------------------------------------------------------------
struct DenseWeight {
  const uint8_t* codes = nullptr;   // device codes [rows, rowbytes(cols)]
  const uint16_t* scales = nullptr; // device fp16 row scales [rows]
  const uint16_t* table16 = nullptr;// device fp16 codebook [256 or 64]
  int rows = 0, cols = 0;
  int rate = 8;
};

// ---------------------------------------------------------------------------
// wmma16 M-tile dense kernel (M <= 16 tokens, BN=64 rows per block of 128
// threads): uses the SM70 tensor cores for decode at M > 4 / when the shared
// decode tile does not fit (e.g. K=12288 at B=8).  Same semantics as prefill:
// FP16 z and FP16 table entries, FP32 accumulate, rowscale * row scale after.
// ---------------------------------------------------------------------------
struct __align__(32) Wmma16Shared {
  __half A[16 * 48];
  __half B[64 * 48];
  float os[16 * 64];
  uint32_t tab[256];
};

template <class DEC, bool OUT_F32>
__global__ void __launch_bounds__(128)
dense_wmma16_kernel(const __half* __restrict__ z, const float* __restrict__ rowscale,
                    const uint8_t* __restrict__ codes,
                    const uint16_t* __restrict__ scales,
                    const uint16_t* __restrict__ table16,
                    void* __restrict__ out, int M, int N, int K, int out_ld,
                    int out_off) {
  using namespace nvcuda;
  __shared__ Wmma16Shared sh;
  const int tid = threadIdx.x, wid = tid >> 5;
  const int n0 = blockIdx.x * 64;
  const int tabsize = DEC::TABLE;
  for (int i = tid; i < tabsize; i += 128) sh.tab[i] = table16[i];  // 128 threads, up to 256 entries
  __syncthreads();
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
  wmma::fill_fragment(acc, 0.f);
  const int rowbytes = DEC::rowbytes(K);
  for (int k0 = 0; k0 < K; k0 += 32) {
#pragma unroll
    for (int it = 0; it < 4; it++) {
      const int c = tid + it * 128;
      const int r = c >> 3, kc = c & 7;
      uint2 v = make_uint2(0, 0);
      if (n0 + r < N) {
        const uint32_t cv = DEC::load_chunk(codes, (size_t)(n0 + r) * rowbytes, k0, kc);
        v = decode4_u32<DEC>(sh.tab, cv);
      }
      *reinterpret_cast<uint2*>(&sh.B[r * 48 + kc * 4]) = v;
    }
    if (tid < 64) {
      const int r = tid >> 2, kc8 = tid & 3;
      uint4 av = make_uint4(0, 0, 0, 0);
      if (r < M)
        av = *reinterpret_cast<const uint4*>(z + (size_t)r * K + k0 + kc8 * 8);
      *reinterpret_cast<uint4*>(&sh.A[r * 48 + kc8 * 8]) = av;
    }
    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < 32; kk += 16) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> af;
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> bf;
      wmma::load_matrix_sync(af, &sh.A[kk], 48);
      wmma::load_matrix_sync(bf, &sh.B[(wid * 16) * 48 + kk], 48);
      wmma::mma_sync(acc, af, bf, acc);
    }
    __syncthreads();
  }
  wmma::store_matrix_sync(&sh.os[wid * 16], acc, 64, wmma::mem_row_major);
  __syncthreads();
  for (int idx = tid; idx < 16 * 64; idx += 128) {
    const int m = idx >> 6, nc = idx & 63, row = n0 + nc;
    if (m >= M || row >= N) continue;
    float v = sh.os[idx] * rowscale[m];
    v *= __half2float(*reinterpret_cast<const __half*>(&scales[row]));
    const size_t oi = (size_t)m * out_ld + out_off + row;
    if (OUT_F32)
      reinterpret_cast<float*>(out)[oi] = v;
    else
      reinterpret_cast<uint16_t*>(out)[oi] = d_f32_to_bf16_rne(v);
  }
}

inline bool vf_dense_wmma16_fits(const DenseWeight& W, int M) {
  return M >= 1 && M <= 16 && (W.rate == 8 || W.rate == 6) && (W.cols % 32) == 0;
}

inline bool vf_dense_wmma16_launch(const DenseWeight& W, const __half* z,
                                   const float* rowscale, void* out, int M,
                                   bool out_f32, int out_ld = -1, int out_off = 0,
                                   cudaStream_t st = 0) {
  if (!vf_dense_wmma16_fits(W, M)) return false;
  if (out_ld < 0) out_ld = W.rows;
  const int blocks = (W.rows + 63) / 64;
  if (W.rate == 8 && !out_f32)
    dense_wmma16_kernel<LM8, false><<<blocks, 128, 0, st>>>(
        z, rowscale, W.codes, W.scales, W.table16, out, M, W.rows, W.cols, out_ld, out_off);
  else if (W.rate == 8 && out_f32)
    dense_wmma16_kernel<LM8, true><<<blocks, 128, 0, st>>>(
        z, rowscale, W.codes, W.scales, W.table16, out, M, W.rows, W.cols, out_ld, out_off);
  else if (W.rate == 6 && !out_f32)
    dense_wmma16_kernel<LM6, false><<<blocks, 128, 0, st>>>(
        z, rowscale, W.codes, W.scales, W.table16, out, M, W.rows, W.cols, out_ld, out_off);
  else
    dense_wmma16_kernel<LM6, true><<<blocks, 128, 0, st>>>(
        z, rowscale, W.codes, W.scales, W.table16, out, M, W.rows, W.cols, out_ld, out_off);
  VF_CUDA_CHECK(cudaGetLastError());
  return true;
}



inline int vf_dense_rowbytes(int rate, int cols) {
  return rate == 8 ? cols : cols * 6 / 8;
}

#include "dense_wide.cuh"

// Dynamic shared-memory opt-in for the rotation and decode kernels.
inline void vf_dense_init() {
  static bool done[16] = {};
  int dev = 0;
  VF_CUDA_CHECK(cudaGetDevice(&dev));
  if (dev < 0 || dev >= 16) dev = 15;
  if (done[dev]) return;
  done[dev] = true;
  VF_CUDA_CHECK(cudaFuncSetAttribute(rotate_kernel<256, 0>,
      cudaFuncAttributeMaxDynamicSharedMemorySize, 90 * 1024));
  VF_CUDA_CHECK(cudaFuncSetAttribute(rotate_kernel<256, 12>,
      cudaFuncAttributeMaxDynamicSharedMemorySize, 90 * 1024));
  VF_CUDA_CHECK(cudaFuncSetAttribute(rotate_kernel<256, 1>,
      cudaFuncAttributeMaxDynamicSharedMemorySize, 90 * 1024));
#define VF_DEC_ATTR(DEC_, OUT_, MM_)                                          \
  VF_CUDA_CHECK(cudaFuncSetAttribute(dense_decode_kernel<DEC_, OUT_, MM_>,      \
      cudaFuncAttributeMaxDynamicSharedMemorySize, 90 * 1024));
  VF_DEC_ATTR(LM8, false, 1) VF_DEC_ATTR(LM8, true, 1)
  VF_DEC_ATTR(LM8, false, 4) VF_DEC_ATTR(LM8, true, 4)
  VF_DEC_ATTR(LM8, false, 8) VF_DEC_ATTR(LM8, true, 8)
  VF_DEC_ATTR(LM6, false, 1) VF_DEC_ATTR(LM6, true, 1)
  VF_DEC_ATTR(LM6, false, 4) VF_DEC_ATTR(LM6, true, 4)
  VF_DEC_ATTR(LM6, false, 8) VF_DEC_ATTR(LM6, true, 8)
#undef VF_DEC_ATTR
  vf_dense_wide_init();
#define VF_PF_ATTR1(DEC_, OUT_, BM_, NW_, BK_, PA_, PB_, MINB_)                \
  do {                                                                         \
    constexpr int SH_ = (int)sizeof(PrefillSharedT2<BM_, NW_, BK_, PA_, PB_>); \
    VF_CUDA_CHECK(cudaFuncSetAttribute(                                        \
        dense_prefill_kernel<DEC_, OUT_, BM_, NW_, BK_, PA_, PB_, MINB_>,      \
        cudaFuncAttributePreferredSharedMemoryCarveout, 100));                 \
    VF_CUDA_CHECK(cudaFuncSetAttribute(                                        \
        dense_prefill_kernel<DEC_, OUT_, BM_, NW_, BK_, PA_, PB_, MINB_>,      \
        cudaFuncAttributeMaxDynamicSharedMemorySize, SH_));                    \
  } while (0)
#define VF_PF_CFG4(BM_, NW_, BK_, PA_, PB_, MINB_)                             \
  VF_PF_ATTR1(LM8, false, BM_, NW_, BK_, PA_, PB_, MINB_);                     \
  VF_PF_ATTR1(LM8, true, BM_, NW_, BK_, PA_, PB_, MINB_);                      \
  VF_PF_ATTR1(LM6, false, BM_, NW_, BK_, PA_, PB_, MINB_);                     \
  VF_PF_ATTR1(LM6, true, BM_, NW_, BK_, PA_, PB_, MINB_);
  VF_PF_ATTR1(LM8, false, 128, 8, 32, 48, 48, 1);
  VF_PF_ATTR1(LM8, true, 128, 8, 32, 48, 48, 1);
  VF_PF_ATTR1(LM6, false, 128, 8, 32, 48, 48, 1);
  VF_PF_ATTR1(LM6, true, 128, 8, 32, 48, 48, 1);
  VF_PF_CFG4(256, 8, 32, 48, 48, 1)
  VF_PF_CFG4(256, 8, 32, 32, 32, 2)
  VF_PF_CFG4(256, 8, 16, 24, 24, 2)
  VF_PF_CFG4(256, 8, 32, 40, 40, 1)
  VF_PF_CFG4(256, 16, 32, 48, 48, 1)
  VF_PF_CFG4(512, 16, 32, 40, 40, 1)
  VF_PF_CFG4(512, 16, 32, 32, 32, 1)
  VF_PF_CFG4(512, 16, 16, 24, 24, 1)
#undef VF_PF_CFG4
#undef VF_PF_ATTR1
  VF_CUDA_CHECK(cudaFuncSetAttribute(dense_prefill_mma884_kernel<LM8, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
  VF_CUDA_CHECK(cudaFuncSetAttribute(dense_prefill_mma884_kernel<LM8, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100));
  VF_CUDA_CHECK(cudaFuncSetAttribute(dense_prefill_mma884_kernel<LM6, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
  VF_CUDA_CHECK(cudaFuncSetAttribute(dense_prefill_mma884_kernel<LM6, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100));
}


// Fast bit-identical K=3072 (H=256, P=12) rotation: 12 warps (384 threads), warp j owns column j (256 elems = 8/lane).
// All 8 stages of H=256 run in 5 warp shuffles + 3 register butterflies with ZERO barriers and ZERO bank conflicts.
__global__ void __launch_bounds__(384)
rotate_3072_p12_kernel(const uint16_t* __restrict__ xbf,
                       const int8_t* __restrict__ signs,
                       const int8_t* __restrict__ Bmat,
                       __half* __restrict__ z,
                       float* __restrict__ rowscale) {
  __shared__ float sm[12 * 256];
  __shared__ uint32_t pmask[12];
  __shared__ float red[8];
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, row = blockIdx.x;
  if (tid < 12) {
    uint32_t m = 0;
#pragma unroll
    for (int j = 0; j < 12; ++j) if (Bmat[tid * 12 + j] < 0) m |= (1u << j);
    pmask[tid] = m;
  }
  const uint16_t* xr = xbf + (size_t)row * 3072;
#pragma unroll
  for (int idx = tid; idx < 3072; idx += 384) {
    const float v = __uint_as_float((uint32_t)xr[idx] << 16) * (float)signs[idx];
    const int i = idx / 12, j = idx - i * 12;
    sm[j * 256 + i] = v;
  }
  __syncthreads();
  // Warp wid owns column j = wid: elements i = lane + 32*k (k=0..7), bank-conflict-free!
  float v[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) v[k] = sm[wid * 256 + lane + k * 32];
  // Stages s = 0..4 (m = 1,2,4,8,16) via warp shuffle: exact a+b (even), a-b (odd)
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
  // Stages s = 5, 6, 7 (m = 32, 64, 128) in registers
#pragma unroll
  for (int step = 1; step < 8; step <<= 1) {
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      if (!(k & step)) {
        const float a = v[k], b = v[k | step];
        v[k] = a + b;
        v[k | step] = a - b;
      }
    }
  }
#pragma unroll
  for (int k = 0; k < 8; ++k) sm[wid * 256 + lane + k * 32] = v[k];
  __syncthreads();
  // Paley-12: threads 0..255 own rows i = 0..255 (reads sm[j*256 + i] bank-conflict-free!)
  const float inv = __uint_as_float(0x3c93cd3au); // exact sm_70 rsqrtf((float)3072)
  float res[12];
  float lmax = 0.f;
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
  if (mabs > 0.f) {
    e = (int)floorf(log2f(mabs)) - 13;
    if (e < -120) e = -120;
    if (e > 120) e = 120;
  }
  const float down = exp2f(-(float)e), up = exp2f((float)e);
  __half* zr = z + (size_t)row * 3072;
  if (tid < 256) {
#pragma unroll
    for (int m = 0; m < 12; ++m) zr[tid * 12 + m] = __float2half_rn(res[m] * down);
    if (tid == 0) rowscale[row] = up;
  }
}

// Fast bit-identical K=4096 (H=64, P=64) rotation: 256 threads, padded sm[64*65], 3 barriers total instead of 15.
__global__ void __launch_bounds__(256)
rotate_4096_p64_kernel(const uint16_t* __restrict__ xbf,
                       const int8_t* __restrict__ signs,
                       __half* __restrict__ z,
                       float* __restrict__ rowscale) {
  __shared__ float sm[64 * 65];
  __shared__ float red[8];
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, row = blockIdx.x;
  const uint16_t* xr = xbf + (size_t)row * 4096;
#pragma unroll
  for (int idx = tid; idx < 4096; idx += 256) {
    const float v = __uint_as_float((uint32_t)xr[idx] << 16) * (float)signs[idx];
    const int i = idx >> 6, j = idx & 63;
    sm[j * 65 + i] = v;
  }
  __syncthreads();
  // Stage H=64: j = tid >> 2 (0..63), g = tid & 3 (0..3), elements i = g + 4*k (k=0..15)
  const int grp = tid >> 2, g = tid & 3;
  float v[16];
#pragma unroll
  for (int k = 0; k < 16; ++k) v[k] = sm[grp * 65 + g + k * 4];
  // s=0,1 via warp shuffle (offset 1, 2 within the 4 adjacent lanes sharing grp)
#pragma unroll
  for (int s = 0; s < 2; ++s) {
    const int m = 1 << s;
    const bool hi = (g & m) != 0;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      const float o = __shfl_xor_sync(0xffffffffu, v[k], m);
      v[k] = hi ? (o - v[k]) : (v[k] + o);
    }
  }
  // s=2,3,4,5 in registers (radix-16)
#pragma unroll
  for (int step = 1; step < 16; step <<= 1) {
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      if (!(k & step)) {
        const float a = v[k], b = v[k | step];
        v[k] = a + b;
        v[k | step] = a - b;
      }
    }
  }
#pragma unroll
  for (int k = 0; k < 16; ++k) sm[grp * 65 + g + k * 4] = v[k];
  __syncthreads();
  // Stage P=64: i = tid >> 2 (0..63), g = tid & 3 (0..3), elements j = g + 4*k (k=0..15)
#pragma unroll
  for (int k = 0; k < 16; ++k) v[k] = sm[(g + k * 4) * 65 + grp];
#pragma unroll
  for (int s = 0; s < 2; ++s) {
    const int m = 1 << s;
    const bool hi = (g & m) != 0;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      const float o = __shfl_xor_sync(0xffffffffu, v[k], m);
      v[k] = hi ? (o - v[k]) : (v[k] + o);
    }
  }
#pragma unroll
  for (int step = 1; step < 16; step <<= 1) {
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      if (!(k & step)) {
        const float a = v[k], b = v[k | step];
        v[k] = a + b;
        v[k | step] = a - b;
      }
    }
  }
  const float inv = rsqrtf(4096.0f);
  float lmax = 0.f;
#pragma unroll
  for (int k = 0; k < 16; ++k) { v[k] *= inv; lmax = fmaxf(lmax, fabsf(v[k])); }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, o));
  if (lane == 0) red[wid] = lmax;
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
  if (mabs > 0.f) {
    e = (int)floorf(log2f(mabs)) - 13;
    if (e < -120) e = -120;
    if (e > 120) e = 120;
  }
  const float down = exp2f(-(float)e), up = exp2f((float)e);
  __half* zr = z + (size_t)row * 4096;
#pragma unroll
  for (int k = 0; k < 16; ++k) zr[grp * 64 + g + k * 4] = __float2half_rn(v[k] * down);
  if (tid == 0) rowscale[row] = up;
}

// x BF16 [M, K] -> z FP16 [M, K] scaled by rowscale[M] (power of two).
inline void vf_dense_rotate_launch(const uint16_t* x, __half* z, float* rowscale,
                                   int M, int K, const int8_t* signs,
                                   const int8_t* paleyB, int H, int P,
                                   bool p_pow2, cudaStream_t st = 0) {
  vf_dense_init();
  const size_t sh = (size_t)K * 4 * ((p_pow2 || P == 12) ? 1 : 2);
  if (p_pow2 && K == 4096 && H == 64 && P == 64)
    rotate_4096_p64_kernel<<<M, 256, 0, st>>>(x, signs, z, rowscale);
  else if (!p_pow2 && K == 3072 && H == 256 && P == 12)
    rotate_3072_p12_kernel<<<M, 384, 0, st>>>(x, signs, paleyB, z, rowscale);
  else if (p_pow2)
    rotate_kernel<256, 0><<<M, 256, sh, st>>>(x, signs, nullptr, z, rowscale, K, H, P);
  else if (P == 12)
    rotate_kernel<256, 12><<<M, 256, sh, st>>>(x, signs, paleyB, z, rowscale, K, H, P);
  else
    rotate_kernel<256, 1><<<M, 256, sh, st>>>(x, signs, paleyB, z, rowscale, K, H, P);
  VF_CUDA_CHECK(cudaGetLastError());
}

// Prefill GEMM: out[M, rows] (row stride out_ld, column offset out_off).
inline int vf_dense_prefill_cfg() {
  const char* e = getenv("VF_DENSE_PREFILL_CFG");
  if (!e) return 0;
  return atoi(e);
}

template <class DEC, bool OUT_F32, int BM, int NW, int BK, int PA, int PB, int MINB>
inline void vf_pf_gotype(const DenseWeight& W, const __half* z,
                         const float* rowscale, void* out, int M, int out_ld,
                         int out_off, cudaStream_t st) {
  const dim3 grid((W.rows + PBN - 1) / PBN, (M + BM - 1) / BM);
  constexpr int SH = (int)sizeof(PrefillSharedT2<BM, NW, BK, PA, PB>);
  dense_prefill_kernel<DEC, OUT_F32, BM, NW, BK, PA, PB, MINB>
      <<<grid, NW * 32, SH, st>>>(z, rowscale, W.codes, W.scales, W.table16,
                                  out, M, W.rows, W.cols, out_ld, out_off);
}

#define VF_PF_CFG(C_CFG, BM_, NW_, BK_, PA_, PB_, MINB_)                      \
  case C_CFG:                                                                 \
    if (W.rate == 8 && !out_f32)                                              \
      vf_pf_gotype<LM8, false, BM_, NW_, BK_, PA_, PB_, MINB_>(               \
          W, z, rowscale, out, M, out_ld, out_off, st);                       \
    else if (W.rate == 8 && out_f32)                                          \
      vf_pf_gotype<LM8, true, BM_, NW_, BK_, PA_, PB_, MINB_>(                \
          W, z, rowscale, out, M, out_ld, out_off, st);                       \
    else if (W.rate == 6 && !out_f32)                                         \
      vf_pf_gotype<LM6, false, BM_, NW_, BK_, PA_, PB_, MINB_>(               \
          W, z, rowscale, out, M, out_ld, out_off, st);                       \
    else                                                                      \
      vf_pf_gotype<LM6, true, BM_, NW_, BK_, PA_, PB_, MINB_>(                \
          W, z, rowscale, out, M, out_ld, out_off, st);                       \
    break;

inline void vf_dense_prefill_launch(const DenseWeight& W, const __half* z,
                                    const float* rowscale, void* out, int M,
                                    bool out_f32, int out_ld = -1,
                                    int out_off = 0, cudaStream_t st = 0) {
  vf_dense_init();
  if (out_ld < 0) out_ld = W.rows;
  if (M <= 128) {
    if (W.rate == 8 && !out_f32)
      vf_pf_gotype<LM8, false, 128, 8, 32, 48, 48, 1>(W, z, rowscale, out, M, out_ld, out_off, st);
    else if (W.rate == 8 && out_f32)
      vf_pf_gotype<LM8, true, 128, 8, 32, 48, 48, 1>(W, z, rowscale, out, M, out_ld, out_off, st);
    else if (W.rate == 6 && !out_f32)
      vf_pf_gotype<LM6, false, 128, 8, 32, 48, 48, 1>(W, z, rowscale, out, M, out_ld, out_off, st);
    else
      vf_pf_gotype<LM6, true, 128, 8, 32, 48, 48, 1>(W, z, rowscale, out, M, out_ld, out_off, st);
    VF_CUDA_CHECK(cudaGetLastError());
    return;
  }
  const int cfg = vf_dense_prefill_cfg();
  if (cfg == 0 && (W.cols % 32) == 0 && (W.rate == 8 || W.rate == 6)) {
    const dim3 grid((W.rows + 127) / 128, (M + 127) / 128);
    if (W.rate == 8 && !out_f32)
      dense_prefill_mma884_kernel<LM8, false><<<grid, 256, 0, st>>>(
          z, rowscale, W.codes, W.scales, W.table16, out, M, W.rows, W.cols, out_ld, out_off);
    else if (W.rate == 8 && out_f32)
      dense_prefill_mma884_kernel<LM8, true><<<grid, 256, 0, st>>>(
          z, rowscale, W.codes, W.scales, W.table16, out, M, W.rows, W.cols, out_ld, out_off);
    else if (W.rate == 6 && !out_f32)
      dense_prefill_mma884_kernel<LM6, false><<<grid, 256, 0, st>>>(
          z, rowscale, W.codes, W.scales, W.table16, out, M, W.rows, W.cols, out_ld, out_off);
    else
      dense_prefill_mma884_kernel<LM6, true><<<grid, 256, 0, st>>>(
          z, rowscale, W.codes, W.scales, W.table16, out, M, W.rows, W.cols, out_ld, out_off);
    VF_CUDA_CHECK(cudaGetLastError());
    return;
  }
  switch (cfg) {
    VF_PF_CFG(0, 256, 8, 32, 48, 48, 1)
    VF_PF_CFG(1, 256, 8, 32, 32, 32, 2)
    VF_PF_CFG(2, 256, 8, 16, 24, 24, 2)
    VF_PF_CFG(3, 256, 8, 32, 40, 40, 1)
    VF_PF_CFG(4, 256, 16, 32, 48, 48, 1)
    VF_PF_CFG(5, 512, 16, 32, 40, 40, 1)
    VF_PF_CFG(6, 512, 16, 32, 32, 32, 1)
    VF_PF_CFG(7, 512, 16, 16, 24, 24, 1)
    default: {
      if (W.rate == 8 && !out_f32)
        vf_pf_gotype<LM8, false, 256, 8, 32, 48, 48, 1>(W, z, rowscale, out, M, out_ld, out_off, st);
      else if (W.rate == 8 && out_f32)
        vf_pf_gotype<LM8, true, 256, 8, 32, 48, 48, 1>(W, z, rowscale, out, M, out_ld, out_off, st);
      else if (W.rate == 6 && !out_f32)
        vf_pf_gotype<LM6, false, 256, 8, 32, 48, 48, 1>(W, z, rowscale, out, M, out_ld, out_off, st);
      else
        vf_pf_gotype<LM6, true, 256, 8, 32, 48, 48, 1>(W, z, rowscale, out, M, out_ld, out_off, st);
      break;
    }
  }
#undef VF_PF_CFG
  VF_CUDA_CHECK(cudaGetLastError());
}

// Small-M decode GEMV (M <= 8): M=1 uses the FP32 shared tile, M=2..8 the
// FP16 half2 tile; requires K % 512 == 0 and the shared tile to fit ~90 KiB.
// Rows per launch: M when all fit at once, fewer when only a part fits (the one rule, rows.hpp), 0 when the decode kernel does not take this product.
inline int vf_dense_decode_rows(const DenseWeight& W, int M) {
  constexpr size_t LIMIT = 90 * 1024;
  if (M < 1 || M > 8 || (W.rate != 8 && W.rate != 6) || (W.cols % 512) != 0)
    return 0;
  if (vf_rows_large()) return 0;
  const int rows = vf_row_groups() ? M : vf_rows_for_choice(M);
  if ((size_t)rows * W.cols * (rows == 1 ? 4 : 2) <= LIMIT) return M;
  if (!vf_row_groups()) return 0;
  const int most = int(LIMIT / ((size_t)W.cols * 2));  // rows that fit together, 2 bytes each
  if (most < 2) return 0;                              // a single row needs 4 bytes
  const int groups = (M + most - 1) / most;
  return (M + groups - 1) / groups;                    // groups of nearly the same size
}
inline bool vf_dense_decode_fits(const DenseWeight& W, int M) {
  return vf_dense_decode_rows(W, M) > 0;
}

// Launch the small-M decode kernel; if it does not fit, fall back to the
// prefill kernel here so a false return can never silently skip the work.
// Returns true if a compute kernel was launched (decode or prefill).
inline bool vf_dense_decode_launch(const DenseWeight& W, const __half* z,
                                   const float* rowscale, void* out, int M,
                                   bool out_f32, int out_ld = -1, int out_off = 0,
                                   cudaStream_t st = 0) {
  vf_dense_init();
  if (!vf_dense_decode_fits(W, M)) {
    if (W.rows <= 0 || (W.cols % 32) != 0) return false;
    if (vf_dense_wmma16_fits(W, M))
      return vf_dense_wmma16_launch(W, z, rowscale, out, M, out_f32, out_ld, out_off, st);
    vf_dense_prefill_launch(W, z, rowscale, out, M, out_f32, out_ld, out_off, st);
    return true;
  }
  if (out_ld < 0) out_ld = W.rows;
  const int together = vf_dense_decode_rows(W, M);
  if (together < M) {
    for (int at = 0; at < M; at += together)
      if (!vf_dense_decode_launch(W, z + (size_t)at * W.cols, rowscale + at,
                                  static_cast<char*>(out) + (size_t)at * out_ld * (out_f32 ? 4 : 2),
                                  M - at < together ? M - at : together, out_f32, out_ld, out_off, st))
        return false;
    return true;
  }
  if (vf_wide_blocks() && (M > 1 || vf_wide_one())) { vf_dense_wide_launch(W, z, rowscale, out, M, out_f32, out_ld, out_off, st); return true; }
  const int mcase = M == 1 ? 1 : (M <= 4 ? 4 : 8);
  const size_t sh = (size_t)M * W.cols * (mcase == 1 ? 4 : 2);
  int blocks = (W.rows + 7) / 8;
  if (blocks > 160) blocks = 160;
#define VF_DEC_LAUNCH(DEC_, OUT_, MM_)                                        \
  dense_decode_kernel<DEC_, OUT_, MM_><<<blocks, 256, sh, st>>>(              \
      z, rowscale, W.codes, W.scales, W.table16, out, M, W.rows, W.cols,      \
      out_ld, out_off)
  if (W.rate == 8 && !out_f32) {
    if (mcase == 1) VF_DEC_LAUNCH(LM8, false, 1);
    else if (mcase == 4) VF_DEC_LAUNCH(LM8, false, 4);
    else VF_DEC_LAUNCH(LM8, false, 8);
  } else if (W.rate == 8 && out_f32) {
    if (mcase == 1) VF_DEC_LAUNCH(LM8, true, 1);
    else if (mcase == 4) VF_DEC_LAUNCH(LM8, true, 4);
    else VF_DEC_LAUNCH(LM8, true, 8);
  } else if (W.rate == 6 && !out_f32) {
    if (mcase == 1) VF_DEC_LAUNCH(LM6, false, 1);
    else if (mcase == 4) VF_DEC_LAUNCH(LM6, false, 4);
    else VF_DEC_LAUNCH(LM6, false, 8);
  } else {
    if (mcase == 1) VF_DEC_LAUNCH(LM6, true, 1);
    else if (mcase == 4) VF_DEC_LAUNCH(LM6, true, 4);
    else VF_DEC_LAUNCH(LM6, true, 8);
  }
#undef VF_DEC_LAUNCH
  VF_CUDA_CHECK(cudaGetLastError());
  return true;
}
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
