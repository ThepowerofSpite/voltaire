// K5 tail pieces for the VoltaFlow engine (header for engine reuse):
//   1. embedding lookup   (host / disk table -> the residual streams),
//   2. dense FFN layer    (read+norm -> w1 -> tanh clamp, relu^2 -> w2 -> write),
//   3. final read-out     (wide residual read -> final RMSNorm),
//   4. output product     (lm6 compressed matrix -> FP32 logits) + argmax,
//      top-k (ties to the lower id) and temperature / min-p sampling
//      with the law of runtime_cuda/mistral5/mtp.py `sample_logits`.
// Every size, count and constant is a parameter supplied by the caller (the
// same code serves Mistral 5 Nano and Qwen4); the weight format is the
// DenseWeight policy of ../dense/dense.cuh (lm8 / lm6, others plug in there).
// Nothing here calls cudaFuncSetAttribute.  The dense rotate / decode kernels
// get their attributes from vf_dense_init() in dense.cuh, which keeps ONE flag
// per process: in a two-GPU process that flag must be kept per device.
// Rounding points follow arch.py / golden.py: BF16 storage, FP32 maths,
// BF16 RNE after every reference `.to(x.dtype)`.
#pragma once
#include <cuda_runtime.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <fcntl.h>
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "../common/common.cuh"
#include "../dense/dense.cuh"

namespace vf_tail {

// ---------------------------------------------------------------------------
// rotation of one compressed matrix's input (signs + Hadamard factors)
// ---------------------------------------------------------------------------
struct VfRot {
  const int8_t* signs = nullptr;   // device [K], +1 / -1
  const int8_t* paleyB = nullptr; // device P*P int8 when P is neither a power of two nor 12, else null
  int H = 0, P = 0;                // Hadamard factors of K = H*P
  bool p_pow2 = true;
};

inline size_t align256(size_t x) { return (x + 255) & ~(size_t)255; }

// ---------------------------------------------------------------------------
// 1. embedding lookup
// ---------------------------------------------------------------------------
// rows[n, d] (BF16) -> out[n * dst_stride + s * D + d] for every stream s.
__global__ void __launch_bounds__(256)
vf_embed_broadcast_kernel(const uint16_t* __restrict__ rows, uint16_t* __restrict__ out,
                          int S, int D, size_t dst_stride) {
  const int n = blockIdx.x;
  const uint16_t* r = rows + (size_t)n * D;
  uint16_t* o = out + (size_t)n * dst_stride;
  // 16-byte loads and stores only when every address involved is 16-byte aligned
  if ((D & 7) == 0 && (dst_stride & 7) == 0 &&
      ((((uintptr_t)r | (uintptr_t)o) & 15) == 0)) {
    for (int d = threadIdx.x; d * 8 < D; d += blockDim.x) {
      const uint4 v = *reinterpret_cast<const uint4*>(r + d * 8);
      for (int s = 0; s < S; s++)
        *reinterpret_cast<uint4*>(o + (size_t)s * D + d * 8) = v;
    }
  } else {
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
      const uint16_t v = r[d];
      for (int s = 0; s < S; s++) o[(size_t)s * D + d] = v;
    }
  }
}

// Gather straight from a host table registered with the GPU (zero copy):
// one block per token, the row is read over PCIe and written to all streams.
// ids must be in [0, vocab): not checked here.
__global__ void __launch_bounds__(256)
vf_embed_gather_kernel(const uint16_t* __restrict__ table, const int* __restrict__ ids,
                       uint16_t* __restrict__ out, int S, int D, size_t dst_stride) {
  const int n = blockIdx.x;
  const uint16_t* r = table + (size_t)ids[n] * D;
  uint16_t* o = out + (size_t)n * dst_stride;
  if ((D & 7) == 0 && (dst_stride & 7) == 0 &&
      ((((uintptr_t)r | (uintptr_t)o) & 15) == 0)) {
    for (int d = threadIdx.x; d * 8 < D; d += blockDim.x) {
      const uint4 v = *reinterpret_cast<const uint4*>(r + d * 8);
      for (int s = 0; s < S; s++)
        *reinterpret_cast<uint4*>(o + (size_t)s * D + d * 8) = v;
    }
  } else {
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
      const uint16_t v = r[d];
      for (int s = 0; s < S; s++) o[(size_t)s * D + d] = v;
    }
  }
}

// Host table in a file (BF16 rows, [vocab, dim]).  Only the rows asked for
// are read; the file is mmapped, so warm rows come from the page cache and
// cold rows are read from disk on demand.
//   mode 0: gather rows on the host into a pinned buffer, async H2D, broadcast.
//   mode 1: register the mapping with the GPU; one kernel gathers + broadcasts
//           (no host work).  Falls back to mode 0 if registration is refused.
//   mode 2: pread() the rows into the pinned buffer (same as 0 without mmap).
struct VfEmbedTable {
  std::string path, error;
  int vocab = 0, dim = 0, mode = 1;
  size_t bytes = 0;
  int fd = -1;
  const uint8_t* map = nullptr;
  uint16_t* staging = nullptr;   // pinned host [staging_rows, dim]
  size_t staging_rows = 0;
  uint16_t* d_rows = nullptr;    // device [d_rows_elems / dim, dim]
  size_t d_rows_elems = 0;
  int* d_ids = nullptr;          // device [d_ids_cap]
  size_t d_ids_cap = 0;
  bool zero_copy = false;        // mode 1 active: a kernel gathers from host memory
  bool pinned_copy = false;      // ... from a pinned host copy of the file (registration of the mapping refused)
  uint16_t* pinned = nullptr;     // pinned host [vocab, dim]
  const uint16_t* d_table = nullptr;

  VfEmbedTable() = default;
  VfEmbedTable(const VfEmbedTable&) = delete;
  VfEmbedTable& operator=(const VfEmbedTable&) = delete;
  ~VfEmbedTable() { close(); }

  void close() {
    if (map) {
      if (zero_copy && !pinned_copy) cudaHostUnregister((void*)map);
      munmap((void*)map, bytes);
    }
    map = nullptr;
    zero_copy = false;
    pinned_copy = false;
    d_table = nullptr;
    if (pinned) cudaFreeHost(pinned);
    pinned = nullptr;
    if (fd >= 0) ::close(fd);
    fd = -1;
    if (staging) cudaFreeHost(staging);
    staging = nullptr;
    staging_rows = 0;
    if (d_rows) cudaFree(d_rows);
    d_rows = nullptr;
    d_rows_elems = 0;
    if (d_ids) cudaFree(d_ids);
    d_ids = nullptr;
    d_ids_cap = 0;
  }

  size_t row_bytes() const { return (size_t)dim * 2; }

  bool open(const std::string& p, int vocab_, int dim_, int mode_ = 1) {
    close();
    path = p;
    vocab = vocab_;
    dim = dim_;
    mode = mode_;
    bytes = (size_t)vocab * dim * 2;
    fd = ::open(p.c_str(), O_RDONLY);
    if (fd < 0) {
      error = "cannot open " + p + ": " + strerror(errno);
      return false;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || (size_t)st.st_size != bytes) {
      error = "size mismatch for " + p;
      return false;
    }
    if (mode != 2) {
      void* m = mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE, fd, 0);
      if (m == MAP_FAILED) {
        error = "mmap failed for " + p + ": " + strerror(errno);
        return false;
      }
      map = (const uint8_t*)m;
    }
    if (mode == 1) {
      // A. the mapping itself, registered with the GPU
      cudaError_t e = cudaHostRegister((void*)map, bytes, cudaHostRegisterMapped);
      void* dp = nullptr;
      if (e == cudaSuccess) e = cudaHostGetDevicePointer(&dp, (void*)map, 0);
      if (e == cudaSuccess) {
        d_table = (const uint16_t*)dp;
        zero_copy = true;
        return true;
      }
      cudaGetLastError();  // drop the refused call's sticky error
      // B. refused (file mapping cannot be pinned here): read the file into
      //    pinned host memory once; the kernel then gathers from that copy.
      munmap((void*)map, bytes);
      map = nullptr;
      cudaError_t e2 = cudaHostAlloc((void**)&pinned, bytes, cudaHostAllocMapped);
      if (e2 != cudaSuccess) {
        error = std::string("cudaHostRegister refused (") + cudaGetErrorString(e) +
                ") and cudaHostAlloc refused (" + cudaGetErrorString(e2) + "): falling back to mode 0";
        mode = 0;
        return true;
      }
      size_t got = 0;
      while (got < bytes) {
        ssize_t r = pread(fd, (char*)pinned + got, std::min<size_t>(bytes - got, 1u << 28), (off_t)got);
        if (r <= 0) {
          cudaFreeHost(pinned);
          pinned = nullptr;
          error = "short read of the embedding file into pinned memory";
          return false;
        }
        got += (size_t)r;
      }
      e2 = cudaHostGetDevicePointer(&dp, pinned, 0);
      if (e2 != cudaSuccess) {
        cudaFreeHost(pinned);
        pinned = nullptr;
        error = std::string("cudaHostGetDevicePointer failed (") + cudaGetErrorString(e2) + "): falling back to mode 0";
        mode = 0;
        return true;
      }
      d_table = (const uint16_t*)dp;
      zero_copy = true;
      pinned_copy = true;
      error = "file mapping not pinnable here (" + std::string(cudaGetErrorString(e)) +
              "): table read into pinned host memory, kernel gathers from there";
    }
    return true;
  }

  // room for n rows (pinned staging, device scratch).  Call with the stream idle.
  bool ensure(size_t n) {
    if (!zero_copy && staging_rows < n) {
      if (staging) cudaFreeHost(staging);
      staging = nullptr;
      staging_rows = 0;
      cudaError_t e = cudaHostAlloc((void**)&staging, n * row_bytes(), cudaHostAllocDefault);
      if (e != cudaSuccess) {
        error = std::string("cudaHostAlloc: ") + cudaGetErrorString(e);
        return false;
      }
      staging_rows = n;
    }
    const size_t elems = n * (size_t)dim;
    if (!zero_copy && d_rows_elems < elems) {
      if (d_rows) cudaFree(d_rows);
      d_rows = nullptr;
      d_rows_elems = 0;
      cudaError_t e = cudaMalloc((void**)&d_rows, std::max<size_t>(elems, 1) * 2);
      if (e != cudaSuccess) {
        error = std::string("cudaMalloc d_rows: ") + cudaGetErrorString(e);
        return false;
      }
      d_rows_elems = elems;
    }
    if (zero_copy && d_ids_cap < n) {
      if (d_ids) cudaFree(d_ids);
      d_ids = nullptr;
      d_ids_cap = 0;
      cudaError_t e = cudaMalloc((void**)&d_ids, std::max<size_t>(n, 1) * sizeof(int));
      if (e != cudaSuccess) {
        error = std::string("cudaMalloc d_ids: ") + cudaGetErrorString(e);
        return false;
      }
      d_ids_cap = n;
    }
    return true;
  }

  // host part of modes 0 / 2: copy the rows into the pinned buffer.
  bool gather_host(const int* ids, size_t n) {
    for (size_t i = 0; i < n; i++) {
      if (ids[i] < 0 || ids[i] >= vocab) {
        error = "token id out of range";
        return false;
      }
      const off_t off = (off_t)ids[i] * (off_t)row_bytes();
      uint16_t* dst = staging + i * (size_t)dim;
      if (map)
        memcpy(dst, map + off, row_bytes());
      else {
        ssize_t got = pread(fd, dst, row_bytes(), off);
        if (got != (ssize_t)row_bytes()) {
          error = "pread failed";
          return false;
        }
      }
    }
    return true;
  }

  // rows -> streams.  dst points at the first token's stream slot, token n
  // sits at dst + n * dst_stride (BF16 elements); contiguous [N, S, D] needs
  // dst_stride = S * D.  Ids may live on the host or the device.
  bool lookup(const int* ids, bool ids_on_device, int n, int S, uint16_t* dst,
              size_t dst_stride, cudaStream_t st = 0) {
    if (n <= 0) return true;
    if (!ensure((size_t)n)) return false;
    cudaGetLastError();  // report only errors of this call
    std::vector<int> tmp;
    if (zero_copy) {
      if (ids_on_device) {
        vf_embed_gather_kernel<<<n, 256, 0, st>>>(d_table, ids, dst, S, dim, dst_stride);
      } else {
        cudaMemcpyAsync(d_ids, ids, (size_t)n * sizeof(int), cudaMemcpyHostToDevice, st);
        vf_embed_gather_kernel<<<n, 256, 0, st>>>(d_table, d_ids, dst, S, dim, dst_stride);
      }
    } else {
      if (ids_on_device) {  // engine note: pass host ids to avoid this sync
        tmp.resize(n);
        cudaMemcpyAsync(tmp.data(), ids, (size_t)n * sizeof(int), cudaMemcpyDeviceToHost, st);
        cudaStreamSynchronize(st);
        ids = tmp.data();
      }
      if (!gather_host(ids, (size_t)n)) return false;
      cudaMemcpyAsync(d_rows, staging, (size_t)n * row_bytes(), cudaMemcpyHostToDevice, st);
      vf_embed_broadcast_kernel<<<n, 256, 0, st>>>(d_rows, dst, S, dim, dst_stride);
    }
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
      error = std::string("embedding launch: ") + cudaGetErrorString(e);
      return false;
    }
    return true;
  }
};

// ---------------------------------------------------------------------------
// 2. dense feed-forward layer (arch.py DenseFFN inside DecoderBlock, ffn='-')
//   residual read -> RMSNorm -> w1 (compressed) -> BF16
//   -> tanh(x/clamp)*clamp, relu, square -> BF16  (clamped_relu2, routed=False)
//   -> w2 (compressed) -> BF16 -> residual write
// ---------------------------------------------------------------------------
struct VfDenseFfnArgs {
  int N = 0;             // tokens
  int S = 0, D = 0;      // residual streams, model width
  float norm_eps = 1e-5f;
  float clamp = 16.f;
  float max_forget = 0.1f;
  const uint16_t* read_logit = nullptr;      // bf16 [S]
  const uint16_t* norm_w = nullptr;          // bf16 [D]
  const uint16_t* write_logit = nullptr;     // bf16 [S]
  const uint16_t* retention_logit = nullptr; // bf16 [S]
  DenseWeight w1, w2;                       // w1: [hidden, D], w2: [D, hidden]
  VfRot rot_w1, rot_w2;
  const uint16_t* streams_in = nullptr;     // bf16 [N, S, D], after the mixer write
  uint16_t* streams_out = nullptr;           // bf16 [N, S, D], may alias streams_in
  void* workspace = nullptr;
  size_t workspace_bytes = 0;
};

struct VfDenseFfnWork {
  uint16_t *x_raw, *x;   // [N, D]
  __half* z;             // [N, max(D, hidden)] rotated activation
  float* rowscale;       // [N]
  uint16_t *pre, *act;   // [N, hidden]
  uint16_t* y;           // [N, D]
};

inline size_t vf_dense_ffn_workspace_map(const VfDenseFfnArgs& a, void* base,
                                         VfDenseFfnWork* w) {
  const size_t N = (size_t)a.N;
  const size_t hid = (size_t)std::max(a.w1.rows, a.w2.cols);
  const size_t zc = std::max((size_t)a.D, hid);
  size_t off = 0;
  auto take = [&](size_t bytes, void** p) {
    off = align256(off);
    if (p) *p = (char*)base + off;
    off += bytes;
  };
  take(N * a.D * 2, (void**)&w->x_raw);
  take(N * a.D * 2, (void**)&w->x);
  take(N * zc * 2, (void**)&w->z);
  take(N * 4, (void**)&w->rowscale);
  take(N * hid * 2, (void**)&w->pre);
  take(N * hid * 2, (void**)&w->act);
  take(N * a.D * 2, (void**)&w->y);
  return off;
}

inline size_t vf_dense_ffn_workspace_bytes(const VfDenseFfnArgs& a) {
  VfDenseFfnWork w;
  return vf_dense_ffn_workspace_map(a, nullptr, &w);
}

// rotate + compressed product; decode kernel for small N, prefill else.
inline void vf_dense_proj(const DenseWeight& W, const VfRot& rot, const uint16_t* x,
                          int N, __half* z, float* rowscale, void* out, bool out_f32,
                          cudaStream_t st = 0) {
  vf_dense_rotate_launch(x, z, rowscale, N, W.cols, rot.signs, rot.paleyB, rot.H,
                         rot.P, rot.p_pow2, st);
  if (!vf_dense_decode_fits(W, N) ||
      !vf_dense_decode_launch(W, z, rowscale, out, N, out_f32, W.rows, 0, st))
    vf_dense_prefill_launch(W, z, rowscale, out, N, out_f32, W.rows, 0, st);
}

inline bool vf_dense_ffn_forward(const VfDenseFfnArgs& a, cudaStream_t st = 0) {
  if (a.N <= 0 || a.S <= 0 || a.D <= 0 || a.w1.cols != a.D || a.w2.rows != a.D ||
      a.w1.rows != a.w2.cols)
    return false;
  const size_t need = vf_dense_ffn_workspace_bytes(a);
  if (!a.workspace || a.workspace_bytes < need) return false;
  VfDenseFfnWork w;
  vf_dense_ffn_workspace_map(a, a.workspace, &w);
  const size_t N = (size_t)a.N, hid = (size_t)a.w1.rows;
  vf_residual_read(a.streams_in, a.read_logit, w.x_raw, a.N, a.S, a.D, st);
  vf_rms_norm(w.x_raw, a.norm_w, w.x, a.N, a.D, a.norm_eps, st);
  vf_dense_proj(a.w1, a.rot_w1, w.x, a.N, w.z, w.rowscale, w.pre, false, st);
  vf_clamped_relu2(w.pre, w.act, N * hid, a.clamp, false, st);
  vf_dense_proj(a.w2, a.rot_w2, w.act, a.N, w.z, w.rowscale, w.y, false, st);
  vf_residual_write(a.streams_in, w.y, a.write_logit, a.retention_logit, a.max_forget,
                    a.streams_out, a.N, a.S, a.D, st);
  return true;
}

// ---------------------------------------------------------------------------
// 3. final read-out: wide_residual_readout read -> final RMSNorm
//    streams [N, S, D] bf16 -> hidden [N, D] bf16
// ---------------------------------------------------------------------------
inline void vf_final_readout(const uint16_t* streams, const uint16_t* read_logit,
                             const uint16_t* norm_w, uint16_t* hidden, int N, int S,
                             int D, float eps, cudaStream_t st = 0) {
  vf_residual_read(streams, read_logit, hidden, N, S, D, st);
  vf_rms_norm(hidden, norm_w, hidden, N, D, eps, st);
}

// ---------------------------------------------------------------------------
// 4. output product: hidden [M, D] bf16 -> logits [M, V] FP32
//    scratch: z (fp16 [M, K]) + rowscale (fp32 [M]); K = W.cols
// ---------------------------------------------------------------------------
inline size_t vf_head_scratch_bytes(int M, int K) {
  return align256((size_t)M * K * 2) + align256((size_t)M * 4);
}

inline bool vf_head_logits(const DenseWeight& W, const VfRot& rot, const uint16_t* hidden,
                           int M, float* logits, void* scratch, size_t scratch_bytes,
                           cudaStream_t st = 0) {
  if (M <= 0 || scratch_bytes < vf_head_scratch_bytes(M, W.cols)) return false;
  __half* z = (__half*)scratch;
  float* rowscale = (float*)((char*)scratch + align256((size_t)M * W.cols * 2));
  vf_dense_rotate_launch(hidden, z, rowscale, M, W.cols, rot.signs, rot.paleyB, rot.H,
                         rot.P, rot.p_pow2, st);
  if (!vf_dense_decode_fits(W, M) ||
      !vf_dense_decode_launch(W, z, rowscale, logits, M, true, W.rows, 0, st))
    vf_dense_prefill_launch(W, z, rowscale, logits, M, true, W.rows, 0, st);
  return true;
}

__device__ __forceinline__ uint32_t f32_key(float f) {
  uint32_t u = __float_as_uint(f);
  if (u == 0x80000000u) u = 0u;  // -0.0 orders with +0.0 (a tie), as in a value comparison
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__device__ __forceinline__ float key_f32(uint32_t k) {
  const uint32_t u = (k & 0x80000000u) ? (k & 0x7FFFFFFFu) : ~k;
  return __uint_as_float(u);
}
__device__ __forceinline__ unsigned long long entry_pack(uint32_t key, uint32_t id) {
  return ((unsigned long long)key << 32) | (unsigned long long)(0xFFFFFFFFu - id);
}

// ---------------------------------------------------------------------------
// exact re-check of the leading candidates of the output product.
// The fast product rounds the rotated activation to FP16 (about 2e-4 relative
// before the output rounding).  For a few leading candidates the logit is
// recomputed with the reference's maths: rotation in FP32 (the same butterfly
// order as the dense rotate kernel, no FP16 step), weight = table * row scale
// (exact in FP32 for lm6 / lm8), and a double accumulation.  The result carries
// only the reference's own FP32 noise (about 1e-6 relative).
// ---------------------------------------------------------------------------
template <int BLOCK, int PMODE>
__global__ void __launch_bounds__(BLOCK)
vf_rotate_f32_kernel(const uint16_t* __restrict__ xbf, const int8_t* __restrict__ signs,
                     const int8_t* __restrict__ Bmat, float* __restrict__ z, int K, int H,
                     int P) {
  extern __shared__ float sm[];
  __shared__ int8_t sB[256];
  const int tid = threadIdx.x;
  const int row = blockIdx.x;
  const int logP = __ffs(P) - 1;
  const int Pc = (PMODE == 12) ? 12 : P;
  if constexpr (PMODE == 12)
    if (tid < 144) sB[tid] = Bmat[tid];
  const uint16_t* xr = xbf + (size_t)row * K;
  for (int i = tid; i < K; i += BLOCK) sm[i] = vf_bf16_to_f32(xr[i]) * (float)signs[i];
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
  float* zr = z + (size_t)row * K;
  for (int i = tid; i < K; i += BLOCK) zr[i] = res[i] * inv;
}

// one warp per (hidden row, candidate): double accumulation of z32 * table[code] * scale
template <class DEC, int NT>
__global__ void __launch_bounds__(NT)
vf_recheck_dot_kernel(const float* __restrict__ z32, const uint8_t* __restrict__ codes,
                      const uint16_t* __restrict__ scales,
                      const uint16_t* __restrict__ table16,
                      const int* __restrict__ cand, int C, int K,
                      float* __restrict__ out) {
  const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int j = blockIdx.x * (NT / 32) + wid;
  if (j >= C) return;
  const int m = blockIdx.y;
  const int row = cand[(size_t)m * C + j];
  const uint8_t* p = codes + (size_t)row * DEC::rowbytes(K);
  const float* z = z32 + (size_t)m * K;
  __half hs;
  hs = *reinterpret_cast<const __half*>(&scales[row]);
  const double sc = (double)__half2float(hs);
  double acc = 0.0;
  for (int g = lane; g < K / 4; g += 32) {
    const uint2 v = DEC::decode4(table16, DEC::load_chunk(p, 0, 0, g));  // 4 codes of group g
    const __half2 lo = *reinterpret_cast<const __half2*>(&v.x);
    const __half2 hi = *reinterpret_cast<const __half2*>(&v.y);
    const float2 f0 = __half22float2(lo), f1 = __half22float2(hi);
    acc += ((double)f0.x * z[4 * g] + (double)f0.y * z[4 * g + 1] +
            (double)f1.x * z[4 * g + 2] + (double)f1.y * z[4 * g + 3]) *
           sc;
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
  if (lane == 0) out[(size_t)m * C + j] = (float)acc;
}

// candidates of each row, best first by the exact logit, ties to the lower id
template <int NT>
__global__ void __launch_bounds__(NT)
vf_recheck_sort_kernel(const int* __restrict__ cand, const float* __restrict__ exact,
                       const float* __restrict__ approx, int C, int P,
                       int* __restrict__ ids, float* __restrict__ vals,
                       float* __restrict__ maxerr) {
  extern __shared__ unsigned long long s[];
  const int row = blockIdx.x;
  for (int i = threadIdx.x; i < P; i += NT) {
    unsigned long long e = 0ull;
    if (i < C)
      e = entry_pack(f32_key(exact[(size_t)row * C + i]), (uint32_t)cand[(size_t)row * C + i]);
    s[i] = e;
  }
  __syncthreads();
  for (int size = 2; size <= P; size <<= 1) {
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
      for (int i = threadIdx.x; i < P; i += NT) {
        const int j = i ^ stride;
        if (j > i) {
          const unsigned long long a = s[i], b = s[j];
          if ((a > b) == ((i & size) == 0)) {
            s[i] = b;
            s[j] = a;
          }
        }
      }
      __syncthreads();
    }
  }
  for (int j = threadIdx.x; j < C; j += NT) {
    const unsigned long long p = s[P - 1 - j];
    ids[(size_t)row * C + j] = (int)(0xFFFFFFFFu - (uint32_t)p);
    vals[(size_t)row * C + j] = key_f32((uint32_t)(p >> 32));
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float e = 0.f;
    if (approx)
      for (int i = 0; i < C; i++)
        e = fmaxf(e, fabsf(exact[(size_t)row * C + i] - approx[(size_t)row * C + i]));
    maxerr[row] = e;
  }
}

// scratch: z32 fp32 [M, K] | exact fp32 [M, C] | packs [M, C]
inline size_t vf_head_recheck_scratch_bytes(int M, int K, int C) {
  return align256((size_t)M * K * 4) + align256((size_t)M * C * 4) + align256((size_t)M * C * 8);
}

// cand [M, C]: candidate ids in any order; cand_approx [M, C]: their fast logits
// (or null).  out: ids [M, C] best first by exact logit, vals [M, C] exact
// logits, maxerr [M] = largest |exact - fast| over the candidates.
inline bool vf_head_recheck(const DenseWeight& W, const VfRot& rot, const uint16_t* hidden,
                            int M, const int* cand, const float* cand_approx, int C, int* ids,
                            float* vals, float* maxerr, void* scratch, size_t bytes,
                            cudaStream_t st = 0) {
  if (M <= 0 || M > 65535 || C <= 0 || C > 1024 || (W.cols % 4) != 0 ||
      bytes < vf_head_recheck_scratch_bytes(M, W.cols, C))
    return false;
  float* z32 = (float*)scratch;
  float* exact = (float*)((char*)scratch + align256((size_t)M * W.cols * 4));
  unsigned long long* packs = (unsigned long long*)((char*)scratch + align256((size_t)M * W.cols * 4) +
                                                    align256((size_t)M * C * 4));
  const int K = W.cols;
  const size_t sh = (size_t)K * 4 * ((rot.p_pow2 || rot.P == 12) ? 1 : 2);
  if (rot.p_pow2)
    vf_rotate_f32_kernel<256, 0><<<M, 256, sh, st>>>(hidden, rot.signs, nullptr, z32, K, rot.H, rot.P);
  else if (rot.P == 12)
    vf_rotate_f32_kernel<256, 12><<<M, 256, sh, st>>>(hidden, rot.signs, rot.paleyB, z32, K, rot.H, rot.P);
  else
    vf_rotate_f32_kernel<256, 1><<<M, 256, sh, st>>>(hidden, rot.signs, rot.paleyB, z32, K, rot.H, rot.P);
  constexpr int NT = 256;
  const dim3 grid((C + NT / 32 - 1) / (NT / 32), M);
  if (W.rate == 8)
    vf_recheck_dot_kernel<LM8, NT><<<grid, NT, 0, st>>>(z32, W.codes, W.scales, W.table16, cand, C, K, exact);
  else if (W.rate == 6)
    vf_recheck_dot_kernel<LM6, NT><<<grid, NT, 0, st>>>(z32, W.codes, W.scales, W.table16, cand, C, K, exact);
  else
    return false;
  int P = 1;
  while (P < C) P <<= 1;
  vf_recheck_sort_kernel<NT><<<M, NT, (size_t)P * 8, st>>>(cand, exact, cand_approx, C, P, ids, vals, maxerr);
  cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) {
    fprintf(stderr, "vf_head_recheck: %s\n", cudaGetErrorString(e));
    return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// argmax / top-k / sampling
// ---------------------------------------------------------------------------
// Sortable key of an FP32 value (order preserving), and the entry pack used
// for ordering: larger pack = larger value, then lower id.
// pack = (key << 32) | (0xFFFFFFFF - id)
// argmax, ties to the lower id.  pack must be zero before the launch.
__global__ void __launch_bounds__(256)
vf_argmax_kernel(const float* __restrict__ logits, int V, int ld,
                 unsigned long long* __restrict__ pack) {
  const int row = blockIdx.y;
  const float* x = logits + (size_t)row * ld;
  unsigned long long best = 0ull;
  // grid-stride over all values: start and step use the same stride (256 threads per block).
  // (Until 2026-12-18 this started at blockIdx.x * 1024 + threadIdx.x with a step of
  // gridDim.x * 256, so for a 262,144-wide row only ids with id % 1024 < 256 were read; found by m5-mad.)
  for (int i = blockIdx.x * 256 + threadIdx.x; i < V; i += gridDim.x * 256) {
    const unsigned long long p = entry_pack(f32_key(x[i]), (uint32_t)i);
    if (p > best) best = p;
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const unsigned long long n = __shfl_xor_sync(0xffffffffu, best, o);
    if (n > best) best = n;
  }
  __shared__ unsigned long long red[8];
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  if (lane == 0) red[wid] = best;
  __syncthreads();
  if (wid == 0) {
    best = (lane < 8) ? red[lane] : 0ull;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const unsigned long long n = __shfl_xor_sync(0xffffffffu, best, o);
      if (n > best) best = n;
    }
    if (lane == 0 && best > 0ull) atomicMax(pack + row, best);
  }
}

__global__ void vf_argmax_unpack_kernel(const unsigned long long* __restrict__ pack, int n,
                                        int* __restrict__ ids, float* __restrict__ vals) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const unsigned long long p = pack[i];
  ids[i] = (int)(0xFFFFFFFFu - (uint32_t)p);
  if (vals) vals[i] = key_f32((uint32_t)(p >> 32));
}

// logits [B, V] fp32 (row stride ld) -> greedy ids [B] (and values).
inline void vf_argmax(const float* logits, int B, int V, int ld, int* ids, float* vals,
                      unsigned long long* pack, cudaStream_t st = 0) {
  cudaMemsetAsync(pack, 0, (size_t)B * 8, st);
  const int blocks = std::max(1, std::min(256, (V + 255) / 256));
  vf_argmax_kernel<<<dim3(blocks, B), 256, 0, st>>>(logits, V, ld, pack);
  vf_argmax_unpack_kernel<<<(B + 255) / 256, 256, 0, st>>>(pack, B, ids, vals);
}

// Pass 1: the k-th largest key of each row by 8-bit radix passes (4 passes
// over the row), one block per row, per-warp histograms.  out[row] = {thr, below}
// with below = number of keys strictly greater than thr.
template <int NT>
__global__ void __launch_bounds__(NT)
vf_topk_select_kernel(const float* __restrict__ logits, int V, int ld, int k,
                      uint32_t* __restrict__ out) {
  constexpr int NW = NT / 32;
  __shared__ uint32_t hist[NW][256];
  __shared__ uint32_t red[256];
  __shared__ uint32_t s_prefix, s_below;
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const float* x = logits + (size_t)blockIdx.x * ld;
  uint32_t prefix = 0, below = 0;
  if (tid == 0) {
    s_prefix = 0;
    s_below = 0;
  }
  __syncthreads();
  for (int pass = 0; pass < 4; pass++) {
    const int done = 8 * pass;
#pragma unroll
    for (int j = tid; j < NW * 256; j += NT) ((uint32_t*)hist)[j] = 0;
    __syncthreads();
    for (int i = tid; i < V; i += NT) {
      const uint32_t key = f32_key(x[i]);
      if (done == 0 || (key >> (32 - done)) == (prefix >> (32 - done)))
        atomicAdd(&hist[wid][(key >> (24 - 8 * pass)) & 255], 1u);
    }
    __syncthreads();
    if (tid < 256) {
      uint32_t s = 0;
#pragma unroll
      for (int w = 0; w < NW; w++) s += hist[w][tid];
      red[tid] = s;
    }
    __syncthreads();
    if (tid < 256) {
      uint32_t above = 0;
      for (int d = tid + 1; d < 256; d++) above += red[d];
      const uint32_t lo = below + above;  // keys strictly above this bin
      if (red[tid] > 0u && lo < (uint32_t)k && lo + red[tid] >= (uint32_t)k) {
        s_prefix = prefix | ((uint32_t)tid << (24 - 8 * pass));  // one thread qualifies; all must continue from it
        s_below = lo;
      }
    }
    __syncthreads();
    prefix = s_prefix;
    below = s_below;
    __syncthreads();
  }
  if (tid == 0) {
    out[2 * blockIdx.x] = prefix;
    out[2 * blockIdx.x + 1] = below;
  }
}

// Pass 2: collect the k candidates of each row: every key > thr plus the
// lowest (k - below) keys == thr.  One block per row, each thread owns a
// contiguous id range so equal keys are collected in id order.
template <int NT>
__global__ void __launch_bounds__(NT)
vf_topk_gather_kernel(const float* __restrict__ logits, int V, int ld,
                      const uint32_t* __restrict__ sel, int k,
                      unsigned long long* __restrict__ cand) {
  constexpr int NW = NT / 32;
  static_assert(NW == 32, "gather uses a full warp for the scan");
  __shared__ uint32_t winc[NW], wbase[NW], ctr;
  const int row = blockIdx.x;
  const uint32_t thr = sel[2 * row], below = sel[2 * row + 1];
  const float* x = logits + (size_t)row * ld;
  unsigned long long* c = cand + (size_t)row * k;
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const int chunk = (V + NT - 1) / NT;
  const int i0 = tid * chunk, i1 = min(V, i0 + chunk);
  uint32_t cnt = 0;
  for (int i = i0; i < i1; i++) cnt += (f32_key(x[i]) == thr) ? 1u : 0u;
  uint32_t inc = cnt;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const uint32_t n = __shfl_up_sync(0xffffffffu, inc, o);
    if (lane >= o) inc += n;
  }
  if (lane == 31) winc[wid] = inc;  // inclusive scan: the last lane holds the warp total
  __syncthreads();
  if (wid == 0) {
    uint32_t v = winc[lane];
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const uint32_t n = __shfl_up_sync(0xffffffffu, v, o);
      if (lane >= o) v += n;
    }
    wbase[lane] = v - winc[lane];
  }
  __syncthreads();
  uint32_t excl = wbase[wid] + inc - cnt;  // equal keys with a lower id in this row
  const uint32_t need = (uint32_t)k - below;
  if (tid == 0) ctr = 0;
  __syncthreads();
  for (int i = i0; i < i1; i++) {
    const uint32_t key = f32_key(x[i]);
    if (key == thr) {
      if (excl < need) c[below + excl] = entry_pack(key, (uint32_t)i);
      excl++;
    } else if (key > thr) {
      c[atomicAdd(&ctr, 1u)] = entry_pack(key, (uint32_t)i);
    }
  }
}

// Pass 3: sort the k candidates of each row, largest first, ties to the lower
// id (ascending sort of the packs, read back to front).  P = power of two >= k.
template <int NT>
__global__ void __launch_bounds__(NT)
vf_topk_sort_kernel(const unsigned long long* __restrict__ cand, int k, int P,
                    int* __restrict__ ids, float* __restrict__ vals) {
  extern __shared__ unsigned long long s[];
  const unsigned long long* c = cand + (size_t)blockIdx.x * k;
  for (int i = threadIdx.x; i < P; i += NT) s[i] = (i < k) ? c[i] : 0ull;
  __syncthreads();
  for (int size = 2; size <= P; size <<= 1) {
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
      for (int i = threadIdx.x; i < P; i += NT) {
        const int j = i ^ stride;
        if (j > i) {
          const unsigned long long a = s[i], b = s[j];
          if ((a > b) == ((i & size) == 0)) {
            s[i] = b;
            s[j] = a;
          }
        }
      }
      __syncthreads();
    }
  }
  int* ri = ids + (size_t)blockIdx.x * k;
  float* rv = vals ? vals + (size_t)blockIdx.x * k : nullptr;
  for (int j = threadIdx.x; j < k; j += NT) {
    const unsigned long long p = s[P - 1 - j];
    ri[j] = (int)(0xFFFFFFFFu - (uint32_t)p);
    if (rv) rv[j] = key_f32((uint32_t)(p >> 32));
  }
}

// scratch layout: [B][2] uint32 (thr, below) | [B][k] packs
inline size_t vf_topk_scratch_bytes(int B, int k) {
  return align256((size_t)B * 8) + align256((size_t)B * k * 8);
}

// top-k of logits [B, V] fp32 (row stride ld): ids [B, k] int32 best first,
// vals [B, k] fp32.  Exact; equal values are ordered by ascending id.
// k must be in 1..1024.  Returns false on a bad argument or launch error.
inline bool vf_topk(const float* logits, int B, int V, int ld, int k, int* ids, float* vals,
                    void* scratch, size_t scratch_bytes, cudaStream_t st = 0) {
  if (B <= 0 || k <= 0 || k > 1024 || k > V || scratch_bytes < vf_topk_scratch_bytes(B, k))
    return false;
  uint32_t* sel = (uint32_t*)scratch;
  unsigned long long* cand = (unsigned long long*)((char*)scratch + align256((size_t)B * 8));
  int P = 1;
  while (P < k) P <<= 1;
  vf_topk_select_kernel<1024><<<B, 1024, 0, st>>>(logits, V, ld, k, sel);
  vf_topk_gather_kernel<1024><<<B, 1024, 0, st>>>(logits, V, ld, sel, k, cand);
  const size_t sh = (size_t)P * 8;
  if (P <= 256)
    vf_topk_sort_kernel<256><<<B, 256, sh, st>>>(cand, k, P, ids, vals);
  else
    vf_topk_sort_kernel<1024><<<B, 1024, sh, st>>>(cand, k, P, ids, vals);
  cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) {
    fprintf(stderr, "vf_topk: %s\n", cudaGetErrorString(e));
    return false;
  }
  return true;
}

// The same list for a few rows, with the whole card: vf_topk gives each row one block, so one row keeps one SM busy.
// Two launches: (1) the best entry of each of 1024 groups of ids; (2) one block a row takes the k-th best of these as
// threshold t and scans only the k groups whose best is >= t. Exact: entries (value, then lower id) all differ; k of
// them are >= t, and an entry >= t can only lie in one of those k groups. k up to 512, V at least k groups.
constexpr int VF_TOP_GROUPS = 1024, VF_TOP_WHOLE_ROWS = 8;  // groups, and threads of launch 2 | most rows
__global__ void __launch_bounds__(256)
vf_top_groups_kernel(const float* __restrict__ y, int V, int ld, int gs, int groups, unsigned long long* __restrict__ best) {
  const int lane = threadIdx.x & 31, g = blockIdx.x * 8 + (threadIdx.x >> 5);
  if (g >= groups) return;
  const float* x = y + (size_t)blockIdx.y * ld;
  const int end = min(V, (g + 1) * gs);
  unsigned long long m = 0;
  for (int i = g * gs + lane; i < end; i += 32) { const unsigned long long p = entry_pack(f32_key(x[i]), (uint32_t)i); if (p > m) m = p; }
#pragma unroll
  for (int o = 16; o; o >>= 1) { const unsigned long long p = __shfl_xor_sync(0xFFFFFFFFu, m, o); if (p > m) m = p; }
  if (!lane) best[(size_t)blockIdx.y * VF_TOP_GROUPS + g] = m;
}
__device__ __forceinline__ void vf_top_sort(unsigned long long* s) {  // ascending, one thread per entry
  const int i = threadIdx.x;
  __syncthreads();
  for (int size = 2; size <= VF_TOP_GROUPS; size <<= 1)
    for (int stride = size >> 1; stride; stride >>= 1) {
      const int j = i ^ stride;
      if (j > i) { const unsigned long long a = s[i], b = s[j]; if ((a > b) == ((i & size) == 0)) { s[i] = b; s[j] = a; } }
      __syncthreads();
    }
}
__global__ void __launch_bounds__(VF_TOP_GROUPS)
vf_top_pick_kernel(const float* __restrict__ y, int V, int ld, int gs, int groups, const unsigned long long* __restrict__ best, int k, int* __restrict__ ids, float* __restrict__ vals) {
  __shared__ unsigned long long s[VF_TOP_GROUPS];
  __shared__ int group[VF_TOP_GROUPS / 2];
  __shared__ unsigned count;
  const int i = threadIdx.x, row = blockIdx.x;
  const float* x = y + (size_t)row * ld;
  s[i] = i < groups ? best[(size_t)row * VF_TOP_GROUPS + i] : 0;
  vf_top_sort(s);
  unsigned long long t = s[VF_TOP_GROUPS - k];
  if (i < k) group[i] = int(~unsigned(s[VF_TOP_GROUPS - 1 - i])) / gs;
  if (!i) count = 0;
  __syncthreads();
  const int total = k * gs;
  int at = i;
  for (;;) {  // one round unless more than 1024 entries pass; then keep the k best and go on
    while (at < total) {
      const int e = group[at / gs] * gs + at % gs;
      if (e < V) { const unsigned long long p = entry_pack(f32_key(x[e]), (uint32_t)e); if (p >= t) { const unsigned to = atomicAdd(&count, 1u); if (to >= VF_TOP_GROUPS) break; s[to] = p; } }
      at += VF_TOP_GROUPS;
    }
    __syncthreads();
    const unsigned n = count;
    __syncthreads();
    if (i >= int(n)) s[i] = 0;
    vf_top_sort(s);
    if (n <= VF_TOP_GROUPS) break;
    t = s[VF_TOP_GROUPS - k];
    const unsigned long long keep = i < k ? s[VF_TOP_GROUPS - 1 - i] : 0;
    __syncthreads();
    if (i < k) s[i] = keep;
    if (!i) count = k;
    __syncthreads();
  }
  if (i < k) { const unsigned long long p = s[VF_TOP_GROUPS - 1 - i]; ids[(size_t)row * k + i] = int(~unsigned(p)); vals[(size_t)row * k + i] = key_f32(unsigned(p >> 32)); }
}
inline size_t vf_topk_whole_scratch_bytes(int B) { return (size_t)B * VF_TOP_GROUPS * 8; }
inline bool vf_topk_whole(const float* logits, int B, int V, int ld, int k, int* ids, float* vals, void* scratch, size_t scratch_bytes, cudaStream_t st = 0) {
  const int gs = (V + VF_TOP_GROUPS - 1) / VF_TOP_GROUPS, groups = gs > 0 ? (V + gs - 1) / gs : 0;
  if (B < 1 || B > VF_TOP_WHOLE_ROWS || k < 1 || k > VF_TOP_GROUPS / 2 || groups < k || scratch_bytes < vf_topk_whole_scratch_bytes(B)) return false;
  unsigned long long* best = (unsigned long long*)scratch;
  vf_top_groups_kernel<<<dim3((groups + 7) / 8, B), 256, 0, st>>>(logits, V, ld, gs, groups, best);
  vf_top_pick_kernel<<<B, VF_TOP_GROUPS, 0, st>>>(logits, V, ld, gs, groups, best, k, ids, vals);
  const cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) { fprintf(stderr, "vf_topk_whole: %s\n", cudaGetErrorString(e)); return false; }
  return true;
}

// Sampling law of mtp.py probabilities() + categorical(), in FP64:
//   p_i = exp((x_i - max) / T); p_i < min_p -> 0; renormalise;
//   cumulative in token-id order, first index with cdf > u * total.
// Done on the top-k list: exact as long as the k-th largest p is below min_p
// (then no token outside the list has p >= min_p).  `covered` reports that.
// ids / vals: the value-sorted top-k list ([B, k]).  P = power of two >= k.
template <int NT>
__global__ void __launch_bounds__(NT)
vf_sample_kernel(const int* __restrict__ ids, const float* __restrict__ vals, int k, int P,
                const double* __restrict__ uniform, double temperature, double min_p,
                int vocab, int* __restrict__ out, int* __restrict__ covered) {
  extern __shared__ unsigned long long sp[];  // [P] (id << 32 | value bits), then [P] doubles
  double* sd = (double*)(sp + P);              // [P] probabilities in id order
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const double m = (double)vals[(size_t)row * k];  // largest value
  if (tid == 0) {
    const double pk = exp(((double)vals[(size_t)row * k + k - 1] - m) / temperature);
    covered[row] = (pk < min_p) ? 1 : 0;
  }
  for (int i = tid; i < P; i += NT)
    sp[i] = (i < k) ? (((unsigned long long)(uint32_t)ids[(size_t)row * k + i] << 32) |
                       (unsigned long long)__float_as_uint(vals[(size_t)row * k + i]))
                    : 0xFFFFFFFFFFFFFFFFull;
  __syncthreads();
  for (int size = 2; size <= P; size <<= 1) {  // ascending by id
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
      for (int i = tid; i < P; i += NT) {
        const int j = i ^ stride;
        if (j > i) {
          const unsigned long long a = sp[i], b = sp[j];
          if ((a > b) == ((i & size) == 0)) {
            sp[i] = b;
            sp[j] = a;
          }
        }
      }
      __syncthreads();
    }
  }
  for (int i = tid; i < P; i += NT) {
    double p = (i < k) ? exp(((double)__uint_as_float((uint32_t)sp[i]) - m) / temperature) : 0.0;
    sd[i] = (p < min_p) ? 0.0 : p;
  }
  __syncthreads();
  if (tid == 0) {  // at most 1024 entries: cumulative in token order, as torch cumsum
    double total = 0.0;
    for (int i = 0; i < k; i++) total += sd[i];
    const double target = uniform[row] * total;
    double run = 0.0;
    int found = k;
    for (int i = 0; i < k; i++) {
      run += sd[i];
      if (run > target) {
        found = i;
        break;
      }
    }
    out[row] = (found < k) ? (int)(uint32_t)(sp[found] >> 32) : vocab - 1;
  }
}

// uniforms [B] in [0, 1).  temperature must be > 0 (0 means greedy: use
// vf_argmax).  out ids [B]; covered [B] = 1 when the top-k list holds every
// token with p >= min_p (the sample follows the reference law exactly).
inline bool vf_sample(const int* ids, const float* vals, int B, int k, const double* uniform,
                      double temperature, double min_p, int vocab, int* out, int* covered,
                      cudaStream_t st = 0) {
  if (B <= 0 || k <= 0 || k > 1024 || !(temperature > 0.0) || !(min_p >= 0.0) || min_p > 1.0)
    return false;
  constexpr int NT = 256;
  int P = 1;
  while (P < k) P <<= 1;
  const size_t sh = sizeof(unsigned long long) * P + sizeof(double) * P;
  vf_sample_kernel<NT><<<B, NT, sh, st>>>(ids, vals, k, P, uniform, temperature, min_p, vocab,
                                          out, covered);
  cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) {
    fprintf(stderr, "vf_sample: %s\n", cudaGetErrorString(e));
    return false;
  }
  return true;
}

}  // namespace vf_tail
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
