// Reads a Muse GGUF and puts one card's share of a table on the current card. Shared by pass_bench and engine.
#pragma once
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <string>
#include <vector>
#include "gguf.h"
#include "pack.hpp"
#include "product.cuh"
#define CK(e) do { cudaError_t r_ = (e); if (r_ != cudaSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(r_)); exit(1); } } while (0)
using namespace muse;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
struct File { gguf_context *g; ggml_context *c; const uint8_t *base; } F;
static size_t dev_bytes = 0;
template <class T> T *put(const void *p, size_t n) { T *d; CK(cudaMalloc(&d, n)); if (p) CK(cudaMemcpy(d, p, n, cudaMemcpyHostToDevice)); else CK(cudaMemset(d, 0, n)); dev_bytes += n; return d; }
struct Src { const uint8_t *d; int ty, K, M; };
static Src find(const std::string &n) {
  int64_t i = gguf_find_tensor(F.g, n.c_str()); if (i < 0) { fprintf(stderr, "no %s\n", n.c_str()); exit(1); }
  ggml_tensor *t = ggml_get_tensor(F.c, n.c_str()); return {F.base + gguf_get_data_offset(F.g) + gguf_get_tensor_offset(F.g, i), t->type, (int)t->ne[0], (int)t->ne[1]};
}
static void floats(const Src &s, int m, int k0, int k1, float *o) {
  const uint8_t *src = s.d + ggml_row_size((ggml_type)s.ty, s.K) * m;
  if (k0 == 0 && k1 == s.K) { ggml_get_type_traits((ggml_type)s.ty)->to_float(src, o, s.K); return; }
  std::vector<float> f(s.K); ggml_get_type_traits((ggml_type)s.ty)->to_float(src, f.data(), s.K); std::copy(f.begin() + k0, f.begin() + k1, o);
}
struct Loaded { Table t; Src s; int r0, r1, k0, k1; size_t bytes; };
static Loaded load(const std::string &n, int r0, int r1, int k0, int k1, int out) {
  Loaded L; L.s = find(n); L.r0 = r0; L.r1 = r1; L.k0 = k0; L.k1 = k1; L.t.out = out; L.t.mt = (r1 - r0 + 31) / 32; L.t.h = nullptr; L.t.sym = 0; L.t.stride_w = TILE_W; size_t b0 = dev_bytes;
  if (can_pack(L.s.ty)) {
    Packed P = pack(L.s.ty, L.s.d, L.s.K, r0, r1, k0, k1); L.t.fmt = P.five ? AFF5 : AFF4; L.t.sym = P.sym;
    L.t.t = put<uint32_t>(P.t.data(), P.t.size() * sizeof(Tile4)); if (P.five) L.t.h = put<uint2>(P.h.data(), P.h.size() * sizeof(Hi));
  } else {                                                // Q6_K, 0.1 GB of the file: plain FP16
    int kt = (k1 - k0) / 256; std::vector<uint16_t> r((size_t)L.t.mt * kt * 8192, 0);
#pragma omp parallel for
    for (int m = 0; m < r1 - r0; m++) { std::vector<float> f(k1 - k0); floats(L.s, r0 + m, k0, k1, f.data());
      for (int k = 0; k < k1 - k0; k++) r[((size_t)(m / 32) * kt + k / 256) * 8192 + ((k & 255) / 8 * 32 + (m & 31)) * 8 + (k & 7)] = GGML_FP32_TO_FP16(f[k]); }
    L.t.fmt = RAW16; L.t.t = put<uint32_t>(r.data(), r.size() * 2);
  }
  L.bytes = dev_bytes - b0; return L;
}
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
