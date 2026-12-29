// dense_decode_kernel for 2 to 8 rows with 512 or 1,024 threads a block instead of 256. Included by dense.cuh after that kernel.
// VF_WIDE_BLOCKS=2, the default: larger blocks, and the shared expert takes 5 to 8 rows in one launch (kernels/expert/moe.cuh). =1: larger blocks, the shared expert in groups of 4. =0: the launches
// of engine-b52. Any other value ends the program. More than 8 rows are launched as before in every case.
// One row: VF_WIDE_ONE=1, the default: blocks of 512 threads, the input as FP16. =0, or with VF_WIDE_BLOCKS=0: dense_decode_kernel. Any other value ends the program.
// Why: a block keeps one copy of its input rows in shared memory, 48 KB at 8 rows of 3,072, so one block fits an SM and only 8 warps use that copy. Here 16 or 32 warps use it.
// Same bits as dense_decode_kernel: an output row is still one warp's sum over the same columns in the same order; only which warp gets which row changes.
#pragma once
#include <atomic>
inline int vf_wide_blocks_asked(const char* e) { return !e ? 2 : *e >= '0' && *e <= '2' && !e[1] ? *e - '0' : -1; }   // -1: not a value
inline int& vf_wide_blocks() {
  static int v = [] { const char* e = getenv("VF_WIDE_BLOCKS"); const int n = vf_wide_blocks_asked(e); if (n < 0) { fprintf(stderr, "VF_WIDE_BLOCKS is \"%s\", it can be 0, 1 or 2\n", e); exit(2); } return n; }();
  return v;
}
inline int vf_wide_one_asked(const char* e) { return !e ? 1 : (*e == '0' || *e == '1') && !e[1] ? *e - '0' : -1; }
inline int& vf_wide_one() {
  static int v = [] { const char* e = getenv("VF_WIDE_ONE"); const int n = vf_wide_one_asked(e); if (n < 0) { fprintf(stderr, "VF_WIDE_ONE is \"%s\", it can be 0 or 1\n", e); exit(2); } return n; }();
  return v;
}
inline std::atomic<size_t> vf_wide_one_taken{0};                                // launches of one row so far; not in vf_wide_blocks_taken
inline std::atomic<size_t> vf_wide_blocks_taken{0}, vf_shared_together{0};      // launches so far, and those of the shared expert with 5 to 8 rows; two host threads count
inline int vf_dense_shared_rows() { return vf_wide_blocks() > 1 ? 8 : 4; }      // most rows in one launch of the shared expert
template <class DEC, bool OUT_F32, int MMAX, int THREADS, bool EXACT_M = false>
__global__ void __launch_bounds__(THREADS)
dense_decode_wide_kernel(const __half* __restrict__ z, const float* __restrict__ zscale, const uint8_t* __restrict__ codes, const uint16_t* __restrict__ scales,
                         const uint16_t* __restrict__ table16, void* __restrict__ out, int M, int N, int K, int out_ld, int out_off) {
  extern __shared__ float sx[];
  __half* sxh = reinterpret_cast<__half*>(sx);
  __shared__ float tab[256];
  __shared__ float zs_s[8];
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  if (tid < DEC::TABLE) tab[tid] = __half2float(*reinterpret_cast<const __half*>(&table16[tid]));
  if (tid < M) zs_s[tid] = zscale[tid];
  const int m_eff = EXACT_M ? MMAX : M;
  for (int i = tid; i < m_eff * K; i += THREADS) {                              // the half2 layout of dense_decode_kernel
    const int m = i / K, k = i % K, blk = k >> 9, r = k & 511, j = r & 15, l = r >> 4;
    sxh[m * K + (blk << 9) + ((j >> 1) << 6) + (l << 1) + (j & 1)] = z[(size_t)m * K + k];
  }
  __syncthreads();
  const int rowbytes = DEC::rowbytes(K);
  const int nwarps = gridDim.x * (THREADS / 32);
  const int wg = blockIdx.x * (THREADS / 32) + wid;
  for (int row = wg * 2; row < N; row += nwarps * 2) {
    if (row + 1 < N) {
      const uint8_t* cw0 = codes + (size_t)row * rowbytes;
      const uint8_t* cw1 = cw0 + rowbytes;
      float a00[MMAX], a01[MMAX], a10[MMAX], a11[MMAX];
#pragma unroll
      for (int m = 0; m < MMAX; m++) a00[m] = a01[m] = a10[m] = a11[m] = 0.f;
      typename DEC::Raw16 r0 = DEC::load16_cs(cw0, 0, lane);
      typename DEC::Raw16 r1 = DEC::load16_cs(cw1, 0, lane);
      for (int base = 0; base < K; base += 512) {
        typename DEC::Raw16 n0 = r0, n1 = r1;
        if (base + 512 < K) {
          n0 = DEC::load16_cs(cw0, base + 512, lane);
          n1 = DEC::load16_cs(cw1, base + 512, lane);
        }
        float w0[16], w1[16];
        DEC::decode16_raw(r0, tab, w0);
        DEC::decode16_raw(r1, tab, w1);
#pragma unroll
        for (int m = 0; m < MMAX; m++)
          if (EXACT_M || m < M) {
            const __half2* xp = reinterpret_cast<const __half2*>(sxh + m * K + base);
#pragma unroll
            for (int jp = 0; jp < 8; jp++) {
              const float2 f = __half22float2(xp[jp * 32 + lane]);
              a00[m] = fmaf(w0[2 * jp], f.x, a00[m]);
              a01[m] = fmaf(w0[2 * jp + 1], f.y, a01[m]);
              a10[m] = fmaf(w1[2 * jp], f.x, a10[m]);
              a11[m] = fmaf(w1[2 * jp + 1], f.y, a11[m]);
            }
          }
        r0 = n0; r1 = n1;
      }
      float sum0[MMAX], sum1[MMAX];
#pragma unroll
      for (int m = 0; m < MMAX; m++) {
        if (EXACT_M || m < M) {
          float v0 = a00[m] + a01[m], v1 = a10[m] + a11[m];
#pragma unroll
          for (int o = 16; o > 0; o >>= 1) {
            v0 += __shfl_xor_sync(0xffffffffu, v0, o);
            v1 += __shfl_xor_sync(0xffffffffu, v1, o);
          }
          sum0[m] = v0; sum1[m] = v1;
        }
      }
      if (lane == 0) {
        const float sc0 = __half2float(*reinterpret_cast<const __half*>(&scales[row]));
        const float sc1 = __half2float(*reinterpret_cast<const __half*>(&scales[row + 1]));
#pragma unroll
        for (int m = 0; m < MMAX; m++) if (EXACT_M || m < M) {
          const float y0 = sum0[m] * sc0 * zs_s[m];
          const float y1 = sum1[m] * sc1 * zs_s[m];
          const size_t oi = (size_t)m * out_ld + out_off + row;
          if (OUT_F32) { reinterpret_cast<float*>(out)[oi] = y0; reinterpret_cast<float*>(out)[oi + 1] = y1; }
          else { reinterpret_cast<uint16_t*>(out)[oi] = d_f32_to_bf16_rne(y0); reinterpret_cast<uint16_t*>(out)[oi + 1] = d_f32_to_bf16_rne(y1); }
        }
      }
    } else {
      const uint8_t* cw = codes + (size_t)row * rowbytes;
      float a0[MMAX], a1[MMAX];
#pragma unroll
      for (int m = 0; m < MMAX; m++) a0[m] = a1[m] = 0.f;
      for (int base = 0; base < K; base += 512) {
        float w[16];
        DEC::decode16(cw, base, lane, tab, w);
#pragma unroll
        for (int m = 0; m < MMAX; m++)
          if (EXACT_M || m < M) {
            const __half2* xp = reinterpret_cast<const __half2*>(sxh + m * K + base);
#pragma unroll
            for (int jp = 0; jp < 8; jp++) {
              const float2 f = __half22float2(xp[jp * 32 + lane]);
              a0[m] = fmaf(w[2 * jp], f.x, a0[m]);
              a1[m] = fmaf(w[2 * jp + 1], f.y, a1[m]);
            }
          }
      }
      float sum[MMAX];
#pragma unroll
      for (int m = 0; m < MMAX; m++) {
        if (EXACT_M || m < M) {
          float v = a0[m] + a1[m];
#pragma unroll
          for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
          sum[m] = v;
        }
      }
      if (lane == 0) {
        const float sc = __half2float(*reinterpret_cast<const __half*>(&scales[row]));
#pragma unroll
        for (int m = 0; m < MMAX; m++) if (EXACT_M || m < M) {
          const float y = sum[m] * sc * zs_s[m];
          const size_t oi = (size_t)m * out_ld + out_off + row;
          if (OUT_F32) reinterpret_cast<float*>(out)[oi] = y;
          else reinterpret_cast<uint16_t*>(out)[oi] = d_f32_to_bf16_rne(y);
        }
      }
    }
  }
}
inline void vf_dense_wide_init() {                                              // once per GPU, from vf_dense_init
#define VF_WIDE_ATTR(DEC_, OUT_)                                                                                                                        \
  VF_CUDA_CHECK(cudaFuncSetAttribute(dense_decode_wide_kernel<DEC_, OUT_, 1, 512, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, 90 * 1024));      \
  VF_CUDA_CHECK(cudaFuncSetAttribute(dense_decode_wide_kernel<DEC_, OUT_, 2, 512, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, 90 * 1024));      \
  VF_CUDA_CHECK(cudaFuncSetAttribute(dense_decode_wide_kernel<DEC_, OUT_, 3, 512, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, 90 * 1024));      \
  VF_CUDA_CHECK(cudaFuncSetAttribute(dense_decode_wide_kernel<DEC_, OUT_, 4, 512, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, 90 * 1024));      \
  VF_CUDA_CHECK(cudaFuncSetAttribute(dense_decode_wide_kernel<DEC_, OUT_, 8, 512, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 90 * 1024));
  VF_WIDE_ATTR(LM8, false) VF_WIDE_ATTR(LM8, true) VF_WIDE_ATTR(LM6, false) VF_WIDE_ATTR(LM6, true)
#undef VF_WIDE_ATTR
}
// 1 to 8 rows that fit a block's shared memory together (vf_dense_decode_rows).
template <class DEC, bool OUT_F32>
inline void vf_dense_wide_go(const DenseWeight& W, const __half* z, const float* zs, void* out, int M, int out_ld, int out_off, cudaStream_t st) {
  const size_t sh = (size_t)M * W.cols * 2;
  const int most = 2 * (sh + 1536) <= 96 * 1024 ? 160 : 80;                     // two 512T blocks per SM if smem fits, else one
  const int grid = min(most, (W.rows + 31) / 32);                               // 16 warps x 2 rows = 32 rows per block
  if (M == 1)
    dense_decode_wide_kernel<DEC, OUT_F32, 1, 512, true><<<grid, 512, sh, st>>>(z, zs, W.codes, W.scales, W.table16, out, 1, W.rows, W.cols, out_ld, out_off);
  else if (M == 2)
    dense_decode_wide_kernel<DEC, OUT_F32, 2, 512, true><<<grid, 512, sh, st>>>(z, zs, W.codes, W.scales, W.table16, out, 2, W.rows, W.cols, out_ld, out_off);
  else if (M == 3)
    dense_decode_wide_kernel<DEC, OUT_F32, 3, 512, true><<<grid, 512, sh, st>>>(z, zs, W.codes, W.scales, W.table16, out, 3, W.rows, W.cols, out_ld, out_off);
  else if (M == 4)
    dense_decode_wide_kernel<DEC, OUT_F32, 4, 512, true><<<grid, 512, sh, st>>>(z, zs, W.codes, W.scales, W.table16, out, 4, W.rows, W.cols, out_ld, out_off);
  else
    dense_decode_wide_kernel<DEC, OUT_F32, 8, 512, false><<<grid, 512, sh, st>>>(z, zs, W.codes, W.scales, W.table16, out, M, W.rows, W.cols, out_ld, out_off);
}
inline void vf_dense_wide_launch(const DenseWeight& W, const __half* z, const float* zs, void* out, int M, bool out_f32, int out_ld, int out_off, cudaStream_t st) {
  ++(M == 1 ? vf_wide_one_taken : vf_wide_blocks_taken);
  if (W.rate == 8) { if (out_f32) vf_dense_wide_go<LM8, true>(W, z, zs, out, M, out_ld, out_off, st); else vf_dense_wide_go<LM8, false>(W, z, zs, out, M, out_ld, out_off, st); }
  else             { if (out_f32) vf_dense_wide_go<LM6, true>(W, z, zs, out, M, out_ld, out_off, st); else vf_dense_wide_go<LM6, false>(W, z, zs, out, M, out_ld, out_off, st); }
  VF_CUDA_CHECK(cudaGetLastError());
}
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
