// K4 stage A+B: Mistral 5 Nano sparse attention.
// One sequence, one KV head, 16 query heads x 256, index 4 heads x 128.
// The index key and attention K/V rows are packed E4M3 with one scale per
// 128-value row.  The host reference is deliberately independent of CUDA.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

#define CK(x) do { cudaError_t e__ = (x); if (e__ != cudaSuccess) { \
  std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, \
               cudaGetErrorString(e__)); std::exit(2); } } while (0)

namespace {
constexpr int TOPK = 2048;
constexpr int IH = 4;
constexpr int ID = 128;
constexpr int AH = 16;
constexpr int AD = 256;
constexpr int QTILE = 8;
constexpr int KTILE = 32;
constexpr float INDEX_SCALE = 0.04419417382415922f; // (4*128)^-0.5
constexpr float ATTN_SCALE = 0.0625f;              // 256^-0.5

__host__ __device__ inline float fp8_value(unsigned b) {
  const unsigned sign = b & 0x80u;
  const unsigned e = (b >> 3) & 15u;
  const unsigned m = b & 7u;
  // NaN encodings are excluded by the input generator.  Returning zero keeps
  // this helper total without affecting any finite input used here.
  if (e == 15 && m == 7) return 0.0f;
  const float v = e == 0 ? (float)m * 0.001953125f
                         : (float)(8 + m) * exp2f((float)e - 10.0f);
  return sign ? -v : v;
}

__device__ __forceinline__ unsigned order_key(float x) {
  unsigned bits = __float_as_uint(x);
  // Make both signed zeros tie exactly as they do in a stable sort.
  if ((bits & 0x7fffffffu) == 0) bits = 0;
  // Larger unsigned key means larger floating-point value.  Negative values
  // are reversed by the complement; positive values retain their ordering.
  return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

__global__ void select_kernel(const float* __restrict__ scores, int n, int T,
                              int start, int* __restrict__ ids) {
  const int t = blockIdx.x;
  const int pos = start + t;
  const int lane = threadIdx.x & 31;
  (void)lane;
  if (pos < TOPK) {
    // This is the explicit early-row behavior in LAMQ _index_topk.
    for (int j = threadIdx.x; j < TOPK; j += blockDim.x)
      ids[(size_t)t * TOPK + j] = j;
    return;
  }

  __shared__ unsigned hist[256];
  __shared__ unsigned prefix;
  __shared__ unsigned need;
  if (threadIdx.x == 0) {
    prefix = 0;
    need = TOPK;
  }
  __syncthreads();

  // Four radix passes find the cut.  No full sort is performed.  At the last
  // pass prefix is the cut key and need is the number of tied entries to take.
  for (int shift = 24; shift >= 0; shift -= 8) {
    if (threadIdx.x < 256) hist[threadIdx.x] = 0;
    __syncthreads();
    const unsigned mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
    for (int i = threadIdx.x; i <= pos; i += blockDim.x) {
      if (i >= n) break;
      const unsigned key = order_key(scores[(size_t)t * n + i]);
      if ((key & mask) == prefix)
        atomicAdd(&hist[(key >> shift) & 255], 1u);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      unsigned skip = 0;
      unsigned chosen = 0;
      for (int b = 255; b >= 0; --b) {
        const unsigned count = hist[b];
        if (count && skip + count >= need) {
          chosen = (unsigned)b;
          break;
        }
        skip += count;
      }
      prefix = (prefix & mask) | (chosen << shift);
      need -= skip;
    }
    __syncthreads();
  }

  // Emit in chronological order.  The required result is the selected SET;
  // attention is invariant to this order mathematically.  In particular this
  // makes the earliest positions win every cut tie without another sort.
  if (threadIdx.x == 0) {
    unsigned equal_seen = 0;
    int out = 0;
    for (int i = 0; i <= pos && i < n; ++i) {
      const unsigned key = order_key(scores[(size_t)t * n + i]);
      if (key > prefix) {
        ids[(size_t)t * TOPK + out++] = i;
      } else if (key == prefix) {
        if (equal_seen < need) ids[(size_t)t * TOPK + out++] = i;
        ++equal_seen;
      }
    }
  }
}

template<bool FP16>
__global__ void score_kernel(const float* __restrict__ q,
                             const uint8_t* __restrict__ key_bytes,
                             const float* __restrict__ key_scales,
                             const float* __restrict__ weights,
                             float* __restrict__ scores, int T, int n) {
  using Work = typename std::conditional<FP16, __half, float>::type;
  __shared__ Work qpanel[QTILE * IH * ID];
  __shared__ Work keys[KTILE * ID];
  __shared__ float lut[256];
  __shared__ float wpanel[QTILE * IH];

  const int tid = threadIdx.x;
  const int q0 = blockIdx.y * QTILE;
  const int k0 = blockIdx.x * KTILE;
  for (int i = tid; i < 256; i += blockDim.x) lut[i] = fp8_value(i);
  __syncthreads();

  // Load a shared query panel and a packed-key tile.  Thus each key tile is
  // reused by QTILE queries, rather than reloading it for every query.
  for (int i = tid; i < QTILE * IH * ID; i += blockDim.x) {
    const int u = i / (IH * ID);
    const int rem = i % (IH * ID);
    const int h = rem / ID;
    const int d = rem % ID;
    const int query = q0 + u;
    float x = query < T ? q[((size_t)query * IH + h) * ID + d] : 0.0f;
    if constexpr (FP16) qpanel[i] = __float2half_rn(x);
    else qpanel[i] = x;
  }
  for (int i = tid; i < KTILE * ID; i += blockDim.x) {
    const int k = i / ID;
    const int d = i % ID;
    const int key = k0 + k;
    float x = 0.0f;
    if (key < n) x = lut[key_bytes[(size_t)key * ID + d]] * key_scales[key];
    if constexpr (FP16) keys[i] = __float2half_rn(x);
    else keys[i] = x;
  }
  for (int i = tid; i < QTILE * IH; i += blockDim.x) {
    const int u = i / IH;
    const int h = i % IH;
    const int query = q0 + u;
    wpanel[i] = query < T ? weights[(size_t)query * IH + h] * INDEX_SCALE : 0.0f;
  }
  __syncthreads();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  constexpr int dots = QTILE * KTILE;
  for (int dot_id = warp; dot_id < dots; dot_id += 8) {
    const int u = dot_id / KTILE;
    const int k = dot_id % KTILE;
    const int query = q0 + u;
    const int key = k0 + k;
    float acc = 0.0f;
    for (int h = 0; h < IH; ++h) {
      float x = 0.0f;
      #pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int d = lane + 32 * r;
        const Work a = qpanel[(u * IH + h) * ID + d];
        const Work b = keys[k * ID + d];
        if constexpr (FP16) {
          const float p = __half2float(__hmul(a, b));
          x = __fadd_rn(x, p);
        } else {
          x = __fmaf_rn(a, b, x);
        }
      }
      #pragma unroll
      for (int off = 16; off; off >>= 1)
        x = __fadd_rn(x, __shfl_xor_sync(0xffffffffu, x, off));
      if (lane == 0) acc = __fadd_rn(acc, __fmul_rn(fmaxf(x, 0.0f), wpanel[u * IH + h]));
    }
    if (lane == 0 && query < T && key < n)
      scores[(size_t)query * n + key] = acc;
  }
}

__global__ void attention_kernel(const float* __restrict__ q,
                                 const uint8_t* __restrict__ k_bytes,
                                 const float* __restrict__ k_scales,
                                 const uint8_t* __restrict__ v_bytes,
                                 const float* __restrict__ v_scales,
                                 const int* __restrict__ ids,
                                 float* __restrict__ out, int T, int n, int start) {
  (void)n;
  __shared__ float s_q[AD];
  __shared__ float s_logits[TOPK];
  __shared__ float s_probs[TOPK];
  __shared__ float s_lut[256];
  __shared__ float s_wmax[8];
  __shared__ float s_wsum[8];
  __shared__ float s_max;
  __shared__ float s_total;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int t = blockIdx.x / AH;
  const int h = blockIdx.x % AH;
  const int pos = start + t;
  for (int i = tid; i < 256; i += blockDim.x) {
    s_lut[i] = fp8_value(i);
    s_q[i] = q[((size_t)t * AH + h) * AD + i];
  }
  __syncthreads();

  // One warp per selected key gives coalesced packed-K reads and an FP32
  // dot product.  Future selected IDs are masked exactly as in LAMQ.
  for (int j = warp; j < TOPK; j += 8) {
    const int id = ids[(size_t)t * TOPK + j];
    float x = 0.0f;
    if (id >= 0 && id <= pos) {
      #pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int d = lane + 32 * r;
        const float kv = s_lut[k_bytes[(size_t)id * AD + d]] *
                         k_scales[id * 2 + (d >> 7)];
        x = __fmaf_rn(s_q[d], kv, x);
      }
    }
    #pragma unroll
    for (int off = 16; off; off >>= 1)
      x = __fadd_rn(x, __shfl_xor_sync(0xffffffffu, x, off));
    if (lane == 0) s_logits[j] = (id >= 0 && id <= pos) ? x * ATTN_SCALE : -CUDART_INF_F;
  }
  __syncthreads();

  float peak = -CUDART_INF_F;
  for (int j = tid; j < TOPK; j += blockDim.x) peak = fmaxf(peak, s_logits[j]);
  #pragma unroll
  for (int off = 16; off; off >>= 1)
    peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, off));
  if (lane == 0) s_wmax[warp] = peak;
  __syncthreads();
  if (tid == 0) {
    float m = s_wmax[0];
    #pragma unroll
    for (int w = 1; w < 8; ++w) m = fmaxf(m, s_wmax[w]);
    s_max = m;
  }
  __syncthreads();

  float sum = 0.0f;
  for (int j = tid; j < TOPK; j += blockDim.x) {
    const float p = expf(s_logits[j] - s_max);
    s_probs[j] = p;
    sum = __fadd_rn(sum, p);
  }
  #pragma unroll
  for (int off = 16; off; off >>= 1)
    sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, off));
  if (lane == 0) s_wsum[warp] = sum;
  __syncthreads();
  if (tid == 0) {
    float z = s_wsum[0];
    #pragma unroll
    for (int w = 1; w < 8; ++w) z = __fadd_rn(z, s_wsum[w]);
    s_total = z;
  }
  __syncthreads();
  for (int j = tid; j < TOPK; j += blockDim.x)
    s_probs[j] = __fdiv_rn(s_probs[j], s_total);
  __syncthreads();

  // Each thread owns one output dimension.  At a given selected row the V
  // reads are contiguous across the 256 threads, while probabilities are a
  // shared broadcast.
  const int d = tid;
  float acc = 0.0f;
  for (int j = 0; j < TOPK; ++j) {
    const int id = ids[(size_t)t * TOPK + j];
    if (id >= 0 && id <= pos) {
      const float v = s_lut[v_bytes[(size_t)id * AD + d]] *
                      v_scales[id * 2 + (d >> 7)];
      acc = __fmaf_rn(s_probs[j], v, acc);
    }
  }
  out[((size_t)t * AH + h) * AD + d] = acc;
}

// ---------- Host-side reference and input generation ----------

std::array<float, 127> g_fp8_positive;

void init_fp8_table() {
  for (int i = 0; i < 127; ++i) g_fp8_positive[i] = fp8_value(i);
}

uint32_t float_bits(float x) {
  uint32_t u;
  std::memcpy(&u, &x, sizeof(u));
  return u;
}
float float_from_bits(uint32_t u) {
  float x;
  std::memcpy(&x, &u, sizeof(x));
  return x;
}

int quantize_fp8(float x) {
  const bool negative = std::signbit(x);
  float a = std::fabs(x);
  if (a > 448.0f) a = 448.0f;
  int lo = 0, hi = 126;
  while (lo < hi) {
    const int mid = (lo + hi) >> 1;
    if (g_fp8_positive[mid] < a) lo = mid + 1;
    else hi = mid;
  }
  const int upper = lo;
  if (upper == 0 || g_fp8_positive[upper] == a)
    return negative ? (upper | 0x80) : upper;
  const int lower = upper - 1;
  const float dl = a - g_fp8_positive[lower];
  const float du = g_fp8_positive[upper] - a;
  int chosen;
  if (dl < du) chosen = lower;
  else if (du < dl) chosen = upper;
  else chosen = (lower & 1) == 0 ? lower : upper; // ties to even mantissa
  return negative ? (chosen | 0x80) : chosen;
}

// A direct CPU implementation of LAMQ fp8_round for one 128-value row.
void fp8_round_row(const float* in, float* out, uint8_t* codes, float* scale_out) {
  float max_abs = 0.0f;
  for (int i = 0; i < ID; ++i) max_abs = std::fmax(max_abs, std::fabs(in[i]));
  const float ratio = max_abs / 448.0f;
  uint32_t sb = (float_bits(ratio) + 0x007fffffu) & 0x7f800000u;
  float scale = float_from_bits(sb);
  if (scale == 0.0f) scale = 1.0f;
  if (scale_out) *scale_out = scale;
  for (int i = 0; i < ID; ++i) {
    float z = in[i] / scale;
    z = std::max(-448.0f, std::min(448.0f, z));
    const int code = quantize_fp8(z);
    if (codes) codes[i] = (uint8_t)code;
    out[i] = fp8_value(code) * scale;
  }
}

struct Inputs {
  int T = 0, n = 0, start = 0;
  int batch = 1;
  std::vector<int> start_values;
  std::vector<float> iq;       // [T,4,128], already fp8_round dequantized
  std::vector<uint8_t> ik;     // [n,128]
  std::vector<float> is;       // [n], one scale per index-key row
  std::vector<float> weights;  // [T,4], before INDEX_SCALE
  std::vector<float> aq;       // [T,16,256]
  std::vector<uint8_t> kb, vb; // [n,256]
  std::vector<float> ks, vs;   // [n,2]
};

void fill_packed(std::vector<uint8_t>& bytes, std::vector<float>& scales,
                 int n, int width, std::mt19937& rng) {
  bytes.resize((size_t)n * width);
  scales.resize((size_t)n * (width / ID));
  for (int row = 0; row < n; ++row) {
    for (int block = 0; block < width / ID; ++block) {
      const float scale = std::ldexp(1.0f, -8 + (int)(rng() % 5));
      scales[row * (width / ID) + block] = scale;
      for (int d = 0; d < ID; ++d) {
        unsigned code = rng() & 255u;
        if ((code & 0x7fu) == 0x7fu) code = 0; // exclude E4M3 NaNs
        bytes[(size_t)row * width + block * ID + d] = (uint8_t)code;
      }
    }
  }
}

Inputs make_inputs(int T, int n, int start, uint32_t seed, bool zero_weights = false) {
  Inputs in;
  in.T = T; in.n = n; in.start = start;
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> unit(-1.0f, 1.0f);
  in.iq.resize((size_t)T * IH * ID);
  for (float& x : in.iq) x = unit(rng);
  for (int t = 0; t < T; ++t)
    for (int h = 0; h < IH; ++h)
      fp8_round_row(in.iq.data() + ((size_t)t * IH + h) * ID,
                    in.iq.data() + ((size_t)t * IH + h) * ID, nullptr, nullptr);
  fill_packed(in.ik, in.is, n, ID, rng);
  in.weights.resize((size_t)T * IH);
  for (float& x : in.weights) x = zero_weights ? 0.0f : unit(rng);
  in.aq.resize((size_t)T * AH * AD);
  for (float& x : in.aq) x = unit(rng) * 0.5f;
  fill_packed(in.kb, in.ks, n, AD, rng);
  fill_packed(in.vb, in.vs, n, AD, rng);
  return in;
}

// CPU IEEE-binary16 conversion, used only by the independent FP16-multiply
// reference.  The device path uses __float2half_rn/__hmul.
uint16_t cpu_half_bits(float x) {
  const uint32_t u = float_bits(x);
  const uint16_t sign = (uint16_t)((u >> 16) & 0x8000u);
  int e = (int)((u >> 23) & 255u) - 127 + 15;
  uint32_t m = u & 0x7fffffu;
  if (e >= 31) return sign | 0x7c00u;
  if (e <= 0) {
    if (e < -10) return sign;
    m |= 0x800000u;
    const int shift = 14 - e;
    uint32_t h = m >> shift;
    const uint32_t rem = m & ((1u << shift) - 1u);
    const uint32_t halfway = 1u << (shift - 1);
    if (rem > halfway || (rem == halfway && (h & 1))) ++h;
    return sign | (uint16_t)h;
  }
  uint32_t h = ((uint32_t)e << 10) | (m >> 13);
  const uint32_t rem = m & 0x1fffu;
  if (rem > 0x1000u || (rem == 0x1000u && (h & 1))) ++h;
  return sign | (uint16_t)h;
}

float cpu_half_value(uint16_t h) {
  const int sign = h & 0x8000 ? -1 : 1;
  const int e = (h >> 10) & 31;
  const int m = h & 1023;
  if (e == 0) return sign * std::ldexp((float)m, -24);
  if (e == 31) return std::numeric_limits<float>::quiet_NaN();
  return sign * std::ldexp(1.0f + (float)m / 1024.0f, e - 15);
}

float cpu_half_mul(float a, float b) {
  const float af = cpu_half_value(cpu_half_bits(a));
  const float bf = cpu_half_value(cpu_half_bits(b));
  return cpu_half_value(cpu_half_bits(af * bf));
}

void dequantize(const std::vector<uint8_t>& bytes, const std::vector<float>& scales,
                int n, int width, std::vector<float>& out) {
  out.resize((size_t)n * width);
  for (int row = 0; row < n; ++row)
    for (int block = 0; block < width / ID; ++block) {
      const float s = scales[row * (width / ID) + block];
      for (int d = 0; d < ID; ++d)
        out[(size_t)row * width + block * ID + d] =
            fp8_value(bytes[(size_t)row * width + block * ID + d]) * s;
    }
}

std::vector<float> cpu_scores(const Inputs& in, bool fp16) {
  std::vector<float> keys;
  dequantize(in.ik, in.is, in.n, ID, keys);
  std::vector<float> scores((size_t)in.T * in.n);
  for (int t = 0; t < in.T; ++t) {
    for (int j = 0; j < in.n; ++j) {
      float acc = 0.0f;
      for (int h = 0; h < IH; ++h) {
        float dot = 0.0f;
        for (int d = 0; d < ID; ++d) {
          const float a = in.iq[((size_t)t * IH + h) * ID + d];
          const float b = keys[(size_t)j * ID + d];
          if (fp16) dot += cpu_half_mul(a, b);
          else dot = std::fmaf(a, b, dot);
        }
        const float r = dot > 0.0f ? dot : 0.0f;
        const float w = in.weights[(size_t)t * IH + h] * INDEX_SCALE;
        acc += r * w;
      }
      scores[(size_t)t * in.n + j] = acc;
    }
  }
  return scores;
}

std::vector<int> cpu_topk(const std::vector<float>& scores, const Inputs& in, int t) {
  const int pos = in.start + t;
  std::vector<int> result(TOPK);
  if (pos < TOPK) {
    std::iota(result.begin(), result.end(), 0);
    return result;
  }
  std::vector<int> order(pos + 1);
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
    const float x = scores[(size_t)t * in.n + a];
    const float y = scores[(size_t)t * in.n + b];
    if (x > y) return true;
    if (x < y) return false;
    return a < b;
  });
  order.resize(TOPK);
  return order;
}

std::vector<std::vector<int>> cpu_all_topk(const std::vector<float>& scores,
                                            const Inputs& in) {
  std::vector<std::vector<int>> result(in.T);
  for (int t = 0; t < in.T; ++t) result[t] = cpu_topk(scores, in, t);
  return result;
}

std::vector<int> gpu_ids_host(const std::vector<int>& flat, int t) {
  return std::vector<int>(flat.begin() + (size_t)t * TOPK,
                          flat.begin() + (size_t)(t + 1) * TOPK);
}

int symmetric_count(const std::vector<int>& x, const std::vector<int>& y) {
  size_t i = 0, j = 0;
  int count = 0;
  while (i < x.size() && j < y.size()) {
    if (x[i] < y[j]) { ++i; ++count; }
    else if (y[j] < x[i]) { ++j; ++count; }
    else { ++i; ++j; }
  }
  return count + (int)(x.size() - i) + (int)(y.size() - j);
}

int compare_id_sets(const std::vector<std::vector<int>>& a,
                    const std::vector<std::vector<int>>& b, int* symmetric = nullptr) {
  int changed = 0;
  int sym = 0;
  for (size_t t = 0; t < a.size(); ++t) {
    std::vector<int> x = a[t], y = b[t];
    std::sort(x.begin(), x.end());
    std::sort(y.begin(), y.end());
    if (x != y) {
      ++changed;
      sym += symmetric_count(x, y);
    }
  }
  if (symmetric) *symmetric = sym;
  return changed;
}

void float_error(const char* label, const std::vector<float>& got,
                 const std::vector<float>& ref, int T, int n) {
  double max_abs = 0.0, error2 = 0.0, ref2 = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    const double e = (double)got[i] - (double)ref[i];
    max_abs = std::max(max_abs, std::fabs(e));
    error2 += e * e;
    ref2 += (double)ref[i] * (double)ref[i];
  }
  const double rel = ref2 > 0 ? std::sqrt(error2 / ref2) : std::sqrt(error2 / ref.size());
  std::printf("%s shape=[%d,%d] max_abs=%.9g rel_rms=%.9g\n",
              label, T, n, max_abs, rel);
}

std::vector<float> cpu_attention(const Inputs& in, const std::vector<int>& ids) {
  std::vector<float> k, v;
  dequantize(in.kb, in.ks, in.n, AD, k);
  dequantize(in.vb, in.vs, in.n, AD, v);
  std::vector<float> out((size_t)in.T * AH * AD);
  std::vector<float> logits(TOPK), probs(TOPK);
  for (int t = 0; t < in.T; ++t) {
    const int pos = in.start + t;
    for (int h = 0; h < AH; ++h) {
      float peak = -std::numeric_limits<float>::infinity();
      for (int j = 0; j < TOPK; ++j) {
        const int id = ids[(size_t)t * TOPK + j];
        if (id >= 0 && id <= pos) {
          float dot = 0.0f;
          for (int d = 0; d < AD; ++d)
            dot = std::fmaf(in.aq[((size_t)t * AH + h) * AD + d],
                            k[(size_t)id * AD + d], dot);
          logits[j] = dot * ATTN_SCALE;
          peak = std::fmax(peak, logits[j]);
        } else {
          logits[j] = -std::numeric_limits<float>::infinity();
        }
      }
      float total = 0.0f;
      for (int j = 0; j < TOPK; ++j) {
        probs[j] = std::exp(logits[j] - peak);
        total += probs[j];
      }
      for (float& p : probs) p /= total;
      for (int d = 0; d < AD; ++d) {
        float acc = 0.0f;
        for (int j = 0; j < TOPK; ++j) {
          const int id = ids[(size_t)t * TOPK + j];
          if (id >= 0 && id <= pos)
            acc = std::fmaf(probs[j], v[(size_t)id * AD + d], acc);
        }
        out[((size_t)t * AH + h) * AD + d] = acc;
      }
    }
  }
  return out;
}

float cut_gap(const std::vector<float>& scores, const Inputs& in, int t,
              const std::vector<int>& selected) {
  const int pos = in.start + t;
  if (pos < TOPK) return std::numeric_limits<float>::quiet_NaN();
  std::vector<char> chosen(pos + 1, 0);
  for (int id : selected) if (id >= 0 && id <= pos) chosen[id] = 1;
  float low = std::numeric_limits<float>::infinity();
  float high = -std::numeric_limits<float>::infinity();
  for (int i = 0; i <= pos; ++i) {
    const float s = scores[(size_t)t * in.n + i];
    if (chosen[i]) low = std::fmin(low, s);
    else high = std::fmax(high, s);
  }
  return low - high;
}

// ---------- Device workspace and launchers ----------

struct DeviceWorkspace {
  int T = 0, n = 0, start = 0;
  int batch = 1;
  const int* starts = nullptr;
  int* counts = nullptr;
  uint8_t* const* ik_ptrs = nullptr;
  float* const* is_ptrs = nullptr;
  uint8_t* const* kb_ptrs = nullptr;
  float* const* ks_ptrs = nullptr;
  uint8_t* const* vb_ptrs = nullptr;
  float* const* vs_ptrs = nullptr;
  bool owns_starts = false;
  bool decode = false;
  bool seeded = false;
  float *iq = nullptr, *weights = nullptr, *aq = nullptr;
  uint8_t *ik = nullptr, *kb = nullptr, *vb = nullptr;
  float *is = nullptr, *ks = nullptr, *vs = nullptr;
  float *scores = nullptr, *out = nullptr;
  int* ids = nullptr;

  void alloc_upload(const Inputs& in) {
    T = in.T; n = in.n; start = in.start; batch = in.batch;
    if (owns_starts) { cudaFree((void*)starts); owns_starts = false; }
    starts = nullptr;
    const size_t rows = (size_t)T * batch, keys = (size_t)n * batch;
    CK(cudaMalloc(&iq, rows * IH * ID * sizeof(float)));
    CK(cudaMalloc(&weights, rows * IH * sizeof(float)));
    CK(cudaMalloc(&aq, rows * AH * AD * sizeof(float)));
    CK(cudaMalloc(&ik, keys * ID));
    CK(cudaMalloc(&is, keys * sizeof(float)));
    CK(cudaMalloc(&kb, keys * AD));
    CK(cudaMalloc(&ks, keys * 2 * sizeof(float)));
    CK(cudaMalloc(&vb, keys * AD));
    CK(cudaMalloc(&vs, keys * 2 * sizeof(float)));
    CK(cudaMalloc(&scores, rows * n * sizeof(float)));
    CK(cudaMalloc(&ids, rows * TOPK * sizeof(int)));
    CK(cudaMalloc(&out, rows * AH * AD * sizeof(float)));
    if (!in.start_values.empty()) {
      if ((int)in.start_values.size() != batch) {
        std::fprintf(stderr, "start_values size does not match batch\n");
        std::exit(2);
      }
      int* starts_mutable = nullptr;
      CK(cudaMalloc(&starts_mutable, (size_t)batch * sizeof(int)));
      CK(cudaMemcpy(starts_mutable, in.start_values.data(), (size_t)batch * sizeof(int), cudaMemcpyHostToDevice));
      starts = starts_mutable;
      owns_starts = true;
    }
    CK(cudaMemcpy(iq, in.iq.data(), rows * IH * ID * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(weights, in.weights.data(), rows * IH * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(aq, in.aq.data(), rows * AH * AD * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(ik, in.ik.data(), keys * ID, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(is, in.is.data(), keys * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(kb, in.kb.data(), keys * AD, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(ks, in.ks.data(), keys * 2 * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(vb, in.vb.data(), keys * AD, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(vs, in.vs.data(), keys * 2 * sizeof(float), cudaMemcpyHostToDevice));
  }
  void release() {
    if (owns_starts) { cudaFree((void*)starts); owns_starts = false; }
    cudaFree(iq); cudaFree(weights); cudaFree(aq); cudaFree(ik); cudaFree(is);
    cudaFree(kb); cudaFree(ks); cudaFree(vb); cudaFree(vs); cudaFree(scores);
    cudaFree(ids); cudaFree(out);
  }
};

template<bool FP16>
void launch_score(const DeviceWorkspace& d, cudaStream_t stream = 0) {
  dim3 grid((d.n + KTILE - 1) / KTILE, (d.T + QTILE - 1) / QTILE);
  score_kernel<FP16><<<grid, 256, 0, stream>>>(
      d.iq, d.ik, d.is, d.weights, d.scores, d.T, d.n);
}

void launch_select(const DeviceWorkspace& d, cudaStream_t stream = 0) {
  select_kernel<<<d.T, 256, 0, stream>>>(d.scores, d.n, d.T, d.start, d.ids);
}

void launch_attention(const DeviceWorkspace& d, cudaStream_t stream = 0) {
  attention_kernel<<<d.T * AH, 256, 0, stream>>>(
      d.aq, d.kb, d.ks, d.vb, d.vs, d.ids, d.out, d.T, d.n, d.start);
}

template<bool FP16>
void launch_score_select(const DeviceWorkspace& d, cudaStream_t stream = 0) {
  launch_score<FP16>(d, stream);
  launch_select(d, stream);
}

bool run_correctness() {
  // The first eight rows exercise the position<2048 special case; the next
  // eight exercise the radix cut and causal masking.
  Inputs in = make_inputs(16, 4096, 2040, 0x5a17u);
  DeviceWorkspace d;
  d.alloc_upload(in);

  const std::vector<float> ref32 = cpu_scores(in, false);
  const std::vector<float> ref16 = cpu_scores(in, true);
  const auto ref_ids32 = cpu_all_topk(ref32, in);
  const auto ref_ids16 = cpu_all_topk(ref16, in);

  launch_score_select<false>(d);
  CK(cudaGetLastError());
  CK(cudaDeviceSynchronize());
  std::vector<float> got32((size_t)in.T * in.n), got16((size_t)in.T * in.n);
  std::vector<int> got_ids32((size_t)in.T * TOPK), got_ids16((size_t)in.T * TOPK);
  CK(cudaMemcpy(got32.data(), d.scores, got32.size() * sizeof(float), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(got_ids32.data(), d.ids, got_ids32.size() * sizeof(int), cudaMemcpyDeviceToHost));

  launch_score_select<true>(d);
  CK(cudaGetLastError());
  CK(cudaDeviceSynchronize());
  CK(cudaMemcpy(got16.data(), d.scores, got16.size() * sizeof(float), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(got_ids16.data(), d.ids, got_ids16.size() * sizeof(int), cudaMemcpyDeviceToHost));

  auto gpu_ids32_rows = std::vector<std::vector<int>>(in.T);
  auto gpu_ids16_rows = std::vector<std::vector<int>>(in.T);
  auto ref32_rows = std::vector<std::vector<int>>(in.T);
  auto ref16_rows = std::vector<std::vector<int>>(in.T);
  for (int t = 0; t < in.T; ++t) {
    gpu_ids32_rows[t] = gpu_ids_host(got_ids32, t);
    gpu_ids16_rows[t] = gpu_ids_host(got_ids16, t);
    ref32_rows[t] = ref_ids32[t];
    ref16_rows[t] = ref_ids16[t];
  }
  int sym32 = 0, sym16 = 0;
  const int exact32_changed = compare_id_sets(gpu_ids32_rows, ref32_rows, &sym32);
  const int exact16_changed = compare_id_sets(gpu_ids16_rows, ref16_rows, &sym16);
  std::printf("index_fp32_set_mismatches=%d symmetric_difference=%d\n", exact32_changed, sym32);
  std::printf("index_fp16_set_mismatches=%d symmetric_difference=%d\n", exact16_changed, sym16);
  float_error("index_score_fp32", got32, ref32, in.T, in.n);
  float_error("index_score_fp16", got16, ref16, in.T, in.n);

  int changed_queries = 0, changed_sym = 0;
  double max_score_delta = 0.0;
  float min_gap32 = std::numeric_limits<float>::infinity();
  float max_gap32 = -std::numeric_limits<float>::infinity();
  float min_gap16 = std::numeric_limits<float>::infinity();
  float max_gap16 = -std::numeric_limits<float>::infinity();
  float max_changed_gap_delta = 0.0f;
  for (size_t i = 0; i < ref32.size(); ++i)
    max_score_delta = std::max(max_score_delta, (double)std::fabs(ref32[i] - ref16[i]));
  for (int t = 0; t < in.T; ++t) {
    const float g32 = cut_gap(ref32, in, t, ref32_rows[t]);
    const float g16 = cut_gap(ref16, in, t, ref16_rows[t]);
    if (std::isfinite(g32)) {
      min_gap32 = std::min(min_gap32, g32); max_gap32 = std::max(max_gap32, g32);
      min_gap16 = std::min(min_gap16, g16); max_gap16 = std::max(max_gap16, g16);
    }
    std::vector<int> a = ref32_rows[t], b = ref16_rows[t];
    std::sort(a.begin(), a.end()); std::sort(b.begin(), b.end());
    if (a != b) {
      ++changed_queries;
      changed_sym += symmetric_count(a, b);
      if (std::isfinite(g32) && std::isfinite(g16))
        max_changed_gap_delta = std::max(max_changed_gap_delta, std::fabs(g32 - g16));
    }
  }
  std::printf("fp16_vs_fp32 changed_queries=%d/%d symmetric_difference=%d max_abs_score_delta=%.9g\n",
              changed_queries, in.T, changed_sym, max_score_delta);
  std::printf("cut_gap_fp32 min=%.9g max=%.9g; cut_gap_fp16 min=%.9g max=%.9g; changed_max_gap_delta=%.9g\n",
              min_gap32, max_gap32, min_gap16, max_gap16, max_changed_gap_delta);

  // Attention is compared with the CPU using the same selected ID sequence,
  // isolating gather/softmax/PV from the already-checked set selection.
  CK(cudaMemcpy(d.ids, got_ids32.data(), got_ids32.size() * sizeof(int), cudaMemcpyHostToDevice));
  launch_attention(d);
  CK(cudaGetLastError());
  CK(cudaDeviceSynchronize());
  std::vector<float> got_out((size_t)in.T * AH * AD);
  CK(cudaMemcpy(got_out.data(), d.out, got_out.size() * sizeof(float), cudaMemcpyDeviceToHost));
  const std::vector<float> ref_out = cpu_attention(in, got_ids32);
  float_error("attention_fp32_softmax", got_out, ref_out, in.T, AH * AD);

  // A separate all-zero-weight case makes every score tied.  The earliest
  // 2048 visible positions must win, including the early-row special case.
  Inputs tie = in;
  std::fill(tie.weights.begin(), tie.weights.end(), 0.0f);
  CK(cudaMemcpy(d.weights, tie.weights.data(), tie.weights.size() * sizeof(float), cudaMemcpyHostToDevice));
  launch_score_select<false>(d);
  CK(cudaGetLastError());
  CK(cudaDeviceSynchronize());
  std::vector<int> tie_ids((size_t)in.T * TOPK);
  CK(cudaMemcpy(tie_ids.data(), d.ids, tie_ids.size() * sizeof(int), cudaMemcpyDeviceToHost));
  const std::vector<float> tie_scores = cpu_scores(tie, false);
  const auto tie_ref = cpu_all_topk(tie_scores, tie);
  std::vector<std::vector<int>> tie_got_rows(in.T);
  for (int t = 0; t < in.T; ++t) tie_got_rows[t] = gpu_ids_host(tie_ids, t);
  const int tie_changed = compare_id_sets(tie_got_rows, tie_ref);
  std::printf("tie_set_mismatches=%d\n", tie_changed);

  d.release();
  const bool pass = exact32_changed == 0 && exact16_changed == 0 && tie_changed == 0;
  std::printf("CORRECTNESS %s\n", pass ? "PASS" : "FAIL");
  return pass;
}

float median(std::vector<float> x) {
  std::sort(x.begin(), x.end());
  return x[x.size() / 2];
}

bool run_bench(int n) {
  constexpr int T = 256;
  constexpr int repeats = 5;
  const int start = n - T;
  Inputs in = make_inputs(T, n, start, 0x1234u + (uint32_t)n);
  DeviceWorkspace d;
  d.alloc_upload(in);
  launch_score_select<true>(d);
  launch_attention(d);
  CK(cudaGetLastError());
  CK(cudaDeviceSynchronize());

  cudaEvent_t score_begin, score_end, select_begin, select_end, attn_begin, attn_end;
  CK(cudaEventCreate(&score_begin)); CK(cudaEventCreate(&score_end));
  CK(cudaEventCreate(&select_begin)); CK(cudaEventCreate(&select_end));
  CK(cudaEventCreate(&attn_begin)); CK(cudaEventCreate(&attn_end));
  std::vector<float> score_runs, select_runs, attn_runs;
  for (int r = 0; r < repeats; ++r) {
    CK(cudaEventRecord(score_begin));
    launch_score<true>(d);
    CK(cudaEventRecord(score_end));
    CK(cudaEventRecord(select_begin));
    launch_select(d);
    CK(cudaEventRecord(select_end));
    CK(cudaEventRecord(attn_begin));
    launch_attention(d);
    CK(cudaEventRecord(attn_end));
    CK(cudaEventSynchronize(attn_end));
    float a = 0, b = 0, c = 0;
    CK(cudaEventElapsedTime(&a, score_begin, score_end));
    CK(cudaEventElapsedTime(&b, select_begin, select_end));
    CK(cudaEventElapsedTime(&c, attn_begin, attn_end));
    score_runs.push_back(a); select_runs.push_back(b); attn_runs.push_back(c);
  }
  const float sm = median(score_runs), xm = median(select_runs), am = median(attn_runs);
  std::printf("BENCH binary=dsa_bench mode=fp16_multiply_fp32_accum shape=[1,%d,%d] topk=%d repeats=%d warmup=1\n",
              T, n, TOPK, repeats);
  std::printf("n=%d score_ms_median=%.6f select_ms_median=%.6f gather_attend_ms_median=%.6f sum_of_medians_ms=%.6f\n",
              n, sm, xm, am, sm + xm + am);
  std::printf("score_runs_ms=");
  for (float x : score_runs) std::printf("%.6f,", x);
  std::printf("\nselect_runs_ms=");
  for (float x : select_runs) std::printf("%.6f,", x);
  std::printf("\nattend_runs_ms=");
  for (float x : attn_runs) std::printf("%.6f,", x);
  std::printf("\n");

  CK(cudaEventDestroy(score_begin)); CK(cudaEventDestroy(score_end));
  CK(cudaEventDestroy(select_begin)); CK(cudaEventDestroy(select_end));
  CK(cudaEventDestroy(attn_begin)); CK(cudaEventDestroy(attn_end));
  d.release();
  return true;
}
} // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  init_fp8_table();
  if (argc >= 2 && std::string(argv[1]) == "correct") return run_correctness() ? 0 : 1;
  if (argc >= 3 && std::string(argv[1]) == "bench") {
    const int n = std::atoi(argv[2]);
    if (n < TOPK || n <= 256) return 2;
    return run_bench(n) ? 0 : 1;
  }
  std::fprintf(stderr, "usage: %s correct | bench N\n", argv[0]);
  return 2;
}
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
