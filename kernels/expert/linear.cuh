#pragma once
// BF16 matrix times BF16 activations through SM70 HMMA with FP32 accumulation. All shapes are function parameters.
// BF16 has 8 significant bits and FP16 has 11, so after a power-of-two scale per row the conversion is exact for every value
// down to about 2^-31 of the row's maximum; half_rows counts the values below that. The scales are undone in FP32.
#include "rotate.cuh"
#include <mma.h>
struct HalfMatrix { const __half* w; const float* scale; int rows,cols; };   // value = w*scale[row]

// Host: BF16 [rows,cols] -> FP16 and row scales. Returns how many values did not convert exactly.
static size_t half_rows(const u16* b,int rows,int cols,std::vector<u16>& h,std::vector<float>& scale) {
    h.resize(size_t(rows)*cols); scale.resize(rows); std::atomic<size_t> lost{0};
    parallel(rows,[&](int r) {
        auto val=[&](int c) { const u32 u=u32(b[size_t(r)*cols+c])<<16; float f; memcpy(&f,&u,4); return f; };
        float m=0; for(int c=0;c<cols;++c) m=std::max(m,fabsf(val(c)));
        int e=0; if(m>0) { frexpf(m,&e); e-=15; } size_t bad=0;             // scaled maximum in [2^14,2^15)
        for(int c=0;c<cols;++c) { const u16 x=half_bits(ldexpf(val(c),-e)); h[size_t(r)*cols+c]=x; bad+=ldexpf(half_value(x),e)!=val(c); }
        scale[r]=ldexpf(1.0f,e); lost+=bad;
    });
    return lost;
}
// Device: the same for activations, one block per row.
static __global__ void to_half(const u16* x,__half* z,float* scale,int K) {
    __shared__ u32 red[8]; const int t=threadIdx.x,row=blockIdx.x; const u16* r=x+size_t(row)*K; u32 m=0;
    for(int i=t;i<K;i+=256) m=max(m,u32(r[i])&0x7fffu);                    // BF16 magnitudes order like integers
#pragma unroll
    for(int s=16;s;s>>=1) m=max(m,__shfl_xor_sync(~0u,m,s));
    if(!(t&31)) red[t>>5]=m;
    __syncthreads();
#pragma unroll
    for(int i=0;i<8;++i) m=max(m,red[i]);
    const int ex=m ? max(int(m>>7),16) : 141;                              // biased exponent of the maximum; 141 = 2^14
    const float up=__uint_as_float(u32(min(127+141-ex,254))<<23),down=__uint_as_float(u32(max(ex-14,1))<<23);
    for(int i=t;i<K;i+=256) z[size_t(row)*K+i]=__float2half_rn(bf16_value(r[i])*up);
    if(!t) scale[row]=down;
}
struct OutBf16 { typedef u16 T; DEV static T make(float v) { return bf16_bits(v); } };
struct OutFp32 { typedef float T; DEV static T make(float v) { return v; } };
// y[M,N] = z[M,K] * w[N,K]^T. A block makes 128 x 64 results, a warp 32 x 32. Tiles of 32 k, double buffered.
constexpr int GM=128,GN=64,GK=32,GP=48;                                    // GP: padded row stride, keeps the warps' loads in different banks
struct __align__(16) GShared { union { struct { __half A[2][GM*GP],B[2][GN*GP]; } w; float os[GM*GN]; }; float ms[GM],ns[GN]; };
template<class OUT> __global__ __launch_bounds__(256,2) void half_gemm(const __half* z,const float* zs,const __half* w,const float* ws,typename OUT::T* y,int M,int N,int K) {
    using namespace nvcuda; __shared__ GShared sh;
    const int t=threadIdx.x,wm=(t>>5)&3,wn=t>>7,m0=blockIdx.y*GM,n0=blockIdx.x*GN;
    if(t<GM) sh.ms[t]=m0+t<M ? zs[m0+t] : 0.0f;
    if(t<GN) sh.ns[t]=n0+t<N ? ws[n0+t] : 0.0f;
    uint4 a[2],b;
    auto fetch=[&](int k0) {
#pragma unroll
        for(int i=0;i<2;++i) { const int p=t+256*i,m=m0+(p>>2); a[i]=m<M ? *reinterpret_cast<const uint4*>(z+size_t(m)*K+k0+(p&3)*8) : make_uint4(0,0,0,0); }
        const int n=n0+(t>>2); b=n<N ? *reinterpret_cast<const uint4*>(w+size_t(n)*K+k0+(t&3)*8) : make_uint4(0,0,0,0);
    };
    auto commit=[&](int buf) {
#pragma unroll
        for(int i=0;i<2;++i) { const int p=t+256*i; *reinterpret_cast<uint4*>(&sh.w.A[buf][(p>>2)*GP+(p&3)*8])=a[i]; }
        *reinterpret_cast<uint4*>(&sh.w.B[buf][(t>>2)*GP+(t&3)*8])=b;
    };
    wmma::fragment<wmma::accumulator,16,16,16,float> acc[2][2];
#pragma unroll
    for(int i=0;i<4;++i) wmma::fill_fragment(acc[i>>1][i&1],0.0f);
    fetch(0); commit(0); __syncthreads();
    for(int k=0;k<K;k+=GK) {
        const int buf=(k/GK)&1; if(k+GK<K) fetch(k+GK);
#pragma unroll
        for(int kk=0;kk<GK;kk+=16) {
            wmma::fragment<wmma::matrix_a,16,16,16,__half,wmma::row_major> af[2]; wmma::fragment<wmma::matrix_b,16,16,16,__half,wmma::col_major> bf[2];
#pragma unroll
            for(int i=0;i<2;++i) { wmma::load_matrix_sync(af[i],&sh.w.A[buf][(wm*32+16*i)*GP+kk],GP); wmma::load_matrix_sync(bf[i],&sh.w.B[buf][(wn*32+16*i)*GP+kk],GP); }
#pragma unroll
            for(int i=0;i<4;++i) wmma::mma_sync(acc[i>>1][i&1],af[i>>1],bf[i&1],acc[i>>1][i&1]);
        }
        if(k+GK<K) commit(buf^1);
        __syncthreads();
    }
#pragma unroll
    for(int i=0;i<4;++i) wmma::store_matrix_sync(sh.os+(wm*32+(i>>1)*16)*GN+wn*32+(i&1)*16,acc[i>>1][i&1],GN,wmma::mem_row_major);
    __syncthreads();
    for(int i=t;i<GM*GN;i+=256) { const int m=i/GN,n=i%GN; if(m0+m<M && n0+n<N) y[size_t(m0+m)*N+n0+n]=OUT::make(sh.os[i]*sh.ms[m]*sh.ns[n]); }
}
static void half_activations(const u16* x,__half* z,float* zs,int n,int K,cudaStream_t st) { to_half<<<n,256,0,st>>>(x,z,zs,K); }
template<class OUT> __global__ __launch_bounds__(32) void half_gemm_small(
        const __half* __restrict__ z, const float* __restrict__ zs,
        const __half* __restrict__ w, const float* __restrict__ ws,
        typename OUT::T* __restrict__ y, int M, int N, int K) {
    using namespace nvcuda;
    constexpr int SGN = 16, SGK = 64, SGP = 72;
    __shared__ __align__(16) __half A[2][16 * SGP];
    __shared__ __align__(16) __half B[2][SGN * SGP];
    __shared__ __align__(16) float os[16 * SGN];
    const int t = threadIdx.x, n0 = blockIdx.x * SGN;
    uint4 av[4], bv[4];
    auto fetch = [&](int k0) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int p = t + 32 * i, r = p >> 3, c = (p & 7) * 8;
            av[i] = (r < M) ? *reinterpret_cast<const uint4*>(z + (size_t)r * K + k0 + c) : make_uint4(0, 0, 0, 0);
            if (n0 + r < N) {
                const void* wp = w + (size_t)(n0 + r) * K + k0 + c;
                asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(bv[i].x), "=r"(bv[i].y), "=r"(bv[i].z), "=r"(bv[i].w) : "l"(wp));
            } else bv[i] = make_uint4(0, 0, 0, 0);
        }
    };
    auto commit = [&](int buf) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int p = t + 32 * i, r = p >> 3, c = (p & 7) * 8;
            *reinterpret_cast<uint4*>(&A[buf][r * SGP + c]) = av[i];
            *reinterpret_cast<uint4*>(&B[buf][r * SGP + c]) = bv[i];
        }
    };
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);
    fetch(0); commit(0); __syncwarp();
    for (int k = 0; k < K; k += SGK) {
        const int buf = (k / SGK) & 1;
        if (k + SGK < K) fetch(k + SGK);
#pragma unroll
        for (int kk = 0; kk < SGK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> af;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> bf;
            wmma::load_matrix_sync(af, &A[buf][kk], SGP);
            wmma::load_matrix_sync(bf, &B[buf][kk], SGP);
            wmma::mma_sync(acc, af, bf, acc);
        }
        if (k + SGK < K) commit(buf ^ 1);
        __syncwarp();
    }
    wmma::store_matrix_sync(os, acc, SGN, wmma::mem_row_major);
    __syncwarp();
    for (int i = t; i < M * SGN; i += 32) {
        const int m = i >> 4, c = i & 15;
        if (n0 + c < N) y[(size_t)m * N + n0 + c] = OUT::make(os[i] * zs[m] * ws[n0 + c]);
    }
}

static __device__ __forceinline__ void vf_lin_mma_m8n8k4(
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

// 100% bit-identical SM70 K-outer HMMA.884 half_gemm (128x128, 2 blk/SM, REG:124, STACK:0).
template <class OUT>
__global__ void __launch_bounds__(256, 2)
half_gemm_mma884_kernel(const __half* __restrict__ z, const float* __restrict__ zs,
                        const __half* __restrict__ w, const float* __restrict__ ws,
                        typename OUT::T* __restrict__ y, int M, int N, int K) {
  constexpr int BM = 128, BN = 128, BK = 32, PA = 36, PB = 36;
  __shared__ __align__(16) __half shA[2][BM * PA];
  __shared__ __align__(16) __half shB[2][BN * PB];
  __shared__ float ms[BM], ns[BN];

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int warp_m = warp & 1, warp_n = warp >> 1;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
  const int KT = K / BK;

  if (tid < BM) ms[tid] = (m0 + tid < M) ? zs[m0 + tid] : 0.f;
  if (tid < BN) ns[tid] = (n0 + tid < N) ? ws[n0 + tid] : 0.f;

  const int r0 = tid >> 2, r1 = r0 + 64, c = (tid & 3) * 8;
  const bool a_ok0 = (m0 + r0 < M), a_ok1 = (m0 + r1 < M);
  const bool b_ok0 = (n0 + r0 < N), b_ok1 = (n0 + r1 < N);
  const __half* ap0 = z + (size_t)(m0 + r0) * K + c;
  const __half* ap1 = z + (size_t)(m0 + r1) * K + c;
  const __half* bp0 = w + (size_t)(n0 + r0) * K + c;
  const __half* bp1 = w + (size_t)(n0 + r1) * K + c;

  const int a0 = lane & 1, a1 = (lane >> 1) & 1, q0 = (lane >> 2) & 1, q1 = (lane >> 3) & 1, lb = (lane >> 4) & 1;
  const int t_loc = (lane & 3) | (lb << 2);
  const int wm_row0 = warp_m * 64 + q0 * 8 + t_loc;
  const int wn_row0 = warp_n * 32 + q1 * 8 + t_loc;

  auto fetch = [&](int kt, uint4& av0, uint4& av1, uint4& bv0, uint4& bv1) {
    const int k0 = kt * BK;
    av0 = a_ok0 ? *reinterpret_cast<const uint4*>(ap0 + k0) : make_uint4(0, 0, 0, 0);
    av1 = a_ok1 ? *reinterpret_cast<const uint4*>(ap1 + k0) : make_uint4(0, 0, 0, 0);
    bv0 = b_ok0 ? *reinterpret_cast<const uint4*>(bp0 + k0) : make_uint4(0, 0, 0, 0);
    bv1 = b_ok1 ? *reinterpret_cast<const uint4*>(bp1 + k0) : make_uint4(0, 0, 0, 0);
  };
  auto commit = [&](int buf, uint4 av0, uint4 av1, uint4 bv0, uint4 bv1) {
    uint2* da0 = reinterpret_cast<uint2*>(&shA[buf][r0 * PA + c]);
    uint2* da1 = reinterpret_cast<uint2*>(&shA[buf][r1 * PA + c]);
    uint2* db0 = reinterpret_cast<uint2*>(&shB[buf][r0 * PB + c]);
    uint2* db1 = reinterpret_cast<uint2*>(&shB[buf][r1 * PB + c]);
    da0[0] = make_uint2(av0.x, av0.y); da0[1] = make_uint2(av0.z, av0.w);
    da1[0] = make_uint2(av1.x, av1.y); da1[1] = make_uint2(av1.z, av1.w);
    db0[0] = make_uint2(bv0.x, bv0.y); db0[1] = make_uint2(bv0.z, bv0.w);
    db1[0] = make_uint2(bv1.x, bv1.y); db1[1] = make_uint2(bv1.z, bv1.w);
  };

  float acc[4][2][8];
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int ni = 0; ni < 2; ++ni)
#pragma unroll
      for (int e = 0; e < 8; ++e) acc[mi][ni][e] = 0.f;

  uint4 av0, av1, bv0, bv1;
  fetch(0, av0, av1, bv0, bv1);
  commit(0, av0, av1, bv0, bv1);
  __syncthreads();

  int buf = 0;
  for (int kt = 0; kt < KT; ++kt) {
    const bool has_next = (kt + 1 < KT);
    if (has_next) fetch(kt + 1, av0, av1, bv0, bv1);
#pragma unroll
    for (int k4 = 0; k4 < BK; k4 += 4) {
      uint2 fa[4], fb[2];
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) fa[mi] = *reinterpret_cast<const uint2*>(&shA[buf][(wm_row0 + mi * 16) * PA + k4]);
#pragma unroll
      for (int ni = 0; ni < 2; ++ni) fb[ni] = *reinterpret_cast<const uint2*>(&shB[buf][(wn_row0 + ni * 16) * PB + k4]);
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        const uint32_t ar[2] = {fa[mi].x, fa[mi].y};
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
          const uint32_t br[2] = {fb[ni].x, fb[ni].y};
          vf_lin_mma_m8n8k4(acc[mi][ni], ar, br);
        }
      }
    }
    if (has_next) {
      buf ^= 1;
      commit(buf, av0, av1, bv0, bv1);
      __syncthreads();
    }
  }

  const int row_base = warp_m * 64 + q0 * 8 + lb * 4 + a0;
  const int col_base = warp_n * 32 + q1 * 8 + a1 * 2;
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    const int rm0 = row_base + mi * 16;
    const int rm1 = rm0 + 2;
    const int gm0 = m0 + rm0, gm1 = m0 + rm1;
    const float rs0 = (gm0 < M) ? ms[rm0] : 0.f;
    const float rs1 = (gm1 < M) ? ms[rm1] : 0.f;
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
      const int cn0 = col_base + ni * 16;
      const int gn0 = n0 + cn0, gn1 = gn0 + 1, gn4 = gn0 + 4, gn5 = gn0 + 5;
      const float* c = acc[mi][ni];
      if (gm0 < M) {
        if (gn0 < N) y[(size_t)gm0 * N + gn0] = OUT::make(c[0] * rs0 * ns[cn0 + 0]);
        if (gn1 < N) y[(size_t)gm0 * N + gn1] = OUT::make(c[1] * rs0 * ns[cn0 + 1]);
        if (gn4 < N) y[(size_t)gm0 * N + gn4] = OUT::make(c[4] * rs0 * ns[cn0 + 4]);
        if (gn5 < N) y[(size_t)gm0 * N + gn5] = OUT::make(c[5] * rs0 * ns[cn0 + 5]);
      }
      if (gm1 < M) {
        if (gn0 < N) y[(size_t)gm1 * N + gn0] = OUT::make(c[2] * rs1 * ns[cn0 + 0]);
        if (gn1 < N) y[(size_t)gm1 * N + gn1] = OUT::make(c[3] * rs1 * ns[cn0 + 1]);
        if (gn4 < N) y[(size_t)gm1 * N + gn4] = OUT::make(c[6] * rs1 * ns[cn0 + 4]);
        if (gn5 < N) y[(size_t)gm1 * N + gn5] = OUT::make(c[7] * rs1 * ns[cn0 + 5]);
      }
    }
  }
}

// 100% bit-identical FP32 SGEMM for float_gemm (exact TK=32 chunked sum -> acc += part).
// BM=64, BN=128, 256T (WM=2, WN=4), 128 regs, 0 spills, 1.54x faster on 2048x512x3072.
template <int BM, int BN, int WM, int WN, int MINB>
static __global__ void __launch_bounds__(WM * WN * 32, MINB)
float_gemm_fp32_fast_kernel(const u16* __restrict__ x, const u16* __restrict__ W,
                            float* __restrict__ y, int M, int N, int K) {
  static_assert(BM == WM * 32 && BN == WN * 32);
  constexpr int NT = WM * WN * 32;
  constexpr int BK = 16;
  constexpr int PA = BM + 4;
  constexpr int PB = BN + 4;

  __shared__ __align__(16) float shA[2][BK][PA];
  __shared__ __align__(16) float shB[2][BK][PB];

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wm = warp % WM, wn = warp / WM;
  const int lm = lane & 3, ln = lane >> 2;
  const int a_off0 = wm * 32 + lm * 4;
  const int a_off1 = a_off0 + 16;
  const int b_off0 = wn * 32 + ln * 4;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;

  constexpr int A_ITERS = (BM * 4) / NT;
  constexpr int B_ITERS = (BN * 4) / NT;
  uint2 av[A_ITERS], bv[B_ITERS];

  auto fetch = [&](int k0) {
#pragma unroll
    for (int i = 0; i < A_ITERS; ++i) {
      const int idx = tid + i * NT, r = idx >> 2, c = (idx & 3) * 4;
      av[i] = (m0 + r < M) ? *reinterpret_cast<const uint2*>(x + (size_t)(m0 + r) * K + k0 + c) : make_uint2(0, 0);
    }
#pragma unroll
    for (int i = 0; i < B_ITERS; ++i) {
      const int idx = tid + i * NT, r = idx >> 2, c = (idx & 3) * 4;
      bv[i] = (n0 + r < N) ? *reinterpret_cast<const uint2*>(W + (size_t)(n0 + r) * K + k0 + c) : make_uint2(0, 0);
    }
  };
  auto commit = [&](int buf) {
#pragma unroll
    for (int i = 0; i < A_ITERS; ++i) {
      const int idx = tid + i * NT, r = idx >> 2, c = (idx & 3) * 4;
      const uint2 v = av[i];
      shA[buf][c + 0][r] = bf16_value(v.x & 0xffffu); shA[buf][c + 1][r] = bf16_value(v.x >> 16);
      shA[buf][c + 2][r] = bf16_value(v.y & 0xffffu); shA[buf][c + 3][r] = bf16_value(v.y >> 16);
    }
#pragma unroll
    for (int i = 0; i < B_ITERS; ++i) {
      const int idx = tid + i * NT, r = idx >> 2, c = (idx & 3) * 4;
      const uint2 v = bv[i];
      shB[buf][c + 0][r] = bf16_value(v.x & 0xffffu); shB[buf][c + 1][r] = bf16_value(v.x >> 16);
      shB[buf][c + 2][r] = bf16_value(v.y & 0xffffu); shB[buf][c + 3][r] = bf16_value(v.y >> 16);
    }
  };

  float acc[8][4];
#pragma unroll
  for (int i = 0; i < 8; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[i][j] = 0.f;

  fetch(0);
  commit(0);
  __syncthreads();
  int buf = 0;
  float4 ra0[2], ra1[2], rb0[2];
  ra0[0] = *reinterpret_cast<const float4*>(&shA[0][0][a_off0]);
  ra1[0] = *reinterpret_cast<const float4*>(&shA[0][0][a_off1]);
  rb0[0] = *reinterpret_cast<const float4*>(&shB[0][0][b_off0]);

  for (int k0 = 0; k0 < K; k0 += 32) {
    float part[8][4];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
      for (int j = 0; j < 4; ++j) part[i][j] = 0.f;

    auto step16 = [&](int cur_buf, bool fetch_next, int next_k) {
      if (fetch_next) fetch(next_k);
#pragma unroll
      for (int kk = 0; kk < 16; ++kk) {
        const int c = kk & 1;
        if (kk + 1 < 16) {
          const int nx = c ^ 1;
          ra0[nx] = *reinterpret_cast<const float4*>(&shA[cur_buf][kk + 1][a_off0]);
          ra1[nx] = *reinterpret_cast<const float4*>(&shA[cur_buf][kk + 1][a_off1]);
          rb0[nx] = *reinterpret_cast<const float4*>(&shB[cur_buf][kk + 1][b_off0]);
        }
        const float a[8] = {ra0[c].x, ra0[c].y, ra0[c].z, ra0[c].w,
                            ra1[c].x, ra1[c].y, ra1[c].z, ra1[c].w};
        const float b[4] = {rb0[c].x, rb0[c].y, rb0[c].z, rb0[c].w};
#pragma unroll
        for (int i = 0; i < 8; ++i)
#pragma unroll
          for (int j = 0; j < 4; ++j) part[i][j] = fmaf(a[i], b[j], part[i][j]);
      }
      if (fetch_next) {
        buf ^= 1;
        commit(buf);
        __syncthreads();
        ra0[0] = *reinterpret_cast<const float4*>(&shA[buf][0][a_off0]);
        ra1[0] = *reinterpret_cast<const float4*>(&shA[buf][0][a_off1]);
        rb0[0] = *reinterpret_cast<const float4*>(&shB[buf][0][b_off0]);
      }
    };

    step16(buf, true, k0 + 16);
    step16(buf, (k0 + 32 < K), k0 + 32);

#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
      for (int j = 0; j < 4; ++j) acc[i][j] += part[i][j];
  }

  auto store4 = [&](int gm, int gn0, float v0, float v1, float v2, float v3) {
    if (gm < M) {
      if (gn0 + 4 <= N) *reinterpret_cast<float4*>(y + (size_t)gm * N + gn0) = make_float4(v0, v1, v2, v3);
      else {
        float vs[4] = {v0, v1, v2, v3};
        for (int q = 0; q < 4; ++q)
          if (gn0 + q < N) y[(size_t)gm * N + gn0 + q] = vs[q];
      }
    }
  };
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    store4(m0 + a_off0 + i, n0 + b_off0, acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
    store4(m0 + a_off1 + i, n0 + b_off0, acc[i + 4][0], acc[i + 4][1], acc[i + 4][2], acc[i + 4][3]);
  }
}

template<class OUT> static void half_linear(const HalfMatrix& a,const __half* z,const float* zs,typename OUT::T* y,int n,cudaStream_t st) {   // cols%32==0
    if (n <= 16 && (a.cols & 63) == 0) {
        half_gemm_small<OUT><<<(a.rows + 15) / 16, 32, 0, st>>>(z, zs, a.w, a.scale, y, n, a.rows, a.cols);
        return;
    }
    if (n >= 64 && a.rows >= 64 && (a.cols & 31) == 0) {
        half_gemm_mma884_kernel<OUT><<<dim3((a.rows + 127) / 128, (n + 127) / 128), 256, 0, st>>>(z, zs, a.w, a.scale, y, n, a.rows, a.cols);
        return;
    }
    half_gemm<OUT><<<dim3((a.rows+GN-1)/GN,(n+GM-1)/GM),256,0,st>>>(z,zs,a.w,a.scale,y,n,a.rows,a.cols);
}
// y[M,N] = x[M,K] * w[N,K]^T entirely in FP32: BF16 operands widened, products and sums in FP32 (arch.py: F.linear(x.float(),gate.float())).
// Each group of 32 products is summed on its own first, so the rounding error grows with K/32 and not with K. 32 x 64 results per block.
static __global__ __launch_bounds__(256) void float_gemm(const u16* x,const u16* w,float* y,int M,int N,int K) {
    constexpr int TM=32,TN=64,TK=32; __shared__ __align__(16) float sx[TK][TM],sw[TK][TN];  // k first: the threads of a warp read different banks
    const int t=threadIdx.x,tm=t&15,tn=t>>4,m0=blockIdx.y*TM,n0=blockIdx.x*TN; float acc[2][4]={};
    for(int k=0;k<K;k+=TK) {
        auto row=[&](const u16* p,int r,int R,float* s,int stride,int c) { uint2 v=make_uint2(0,0); if(r<R) v=*reinterpret_cast<const uint2*>(p+size_t(r)*K+k+c);
            s[c*stride]=bf16_value(v.x&0xffff); s[(c+1)*stride]=bf16_value(v.x>>16); s[(c+2)*stride]=bf16_value(v.y&0xffff); s[(c+3)*stride]=bf16_value(v.y>>16); };
        row(x,m0+(t>>3),M,&sx[0][t>>3],TM,(t&7)*4);
#pragma unroll
        for(int i=0;i<2;++i) { const int q=t+256*i; row(w,n0+(q>>3),N,&sw[0][q>>3],TN,(q&7)*4); }
        __syncthreads(); float part[2][4]={};
#pragma unroll
        for(int j=0;j<TK;++j) {
            const float a[2]={sx[j][tm*2],sx[j][tm*2+1]}; const float4 b=*reinterpret_cast<const float4*>(&sw[j][tn*4]);
#pragma unroll
            for(int i=0;i<2;++i) { part[i][0]=fmaf(a[i],b.x,part[i][0]); part[i][1]=fmaf(a[i],b.y,part[i][1]); part[i][2]=fmaf(a[i],b.z,part[i][2]); part[i][3]=fmaf(a[i],b.w,part[i][3]); }
        }
#pragma unroll
        for(int i=0;i<8;++i) acc[i>>2][i&3]+=part[i>>2][i&3];
        __syncthreads();
    }
#pragma unroll
    for(int i=0;i<8;++i) { const int m=m0+tm*2+(i>>2),n=n0+tn*4+(i&3); if(m<M && n<N) y[size_t(m)*N+n]=acc[i>>2][i&3]; }
}
static void float_linear(const u16* x,const u16* w,float* y,int M,int N,int K,cudaStream_t st) {   // K%32==0
    if (M >= 128 && N >= 128 && (K & 31) == 0) {
        float_gemm_fp32_fast_kernel<64, 128, 2, 4, 2><<<dim3((N + 127) / 128, (M + 63) / 64), 256, 0, st>>>(x, w, y, M, N, K);
        return;
    }
    float_gemm<<<dim3((N+63)/64,(M+31)/32),256,0,st>>>(x,w,y,M,N,K);
}
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
