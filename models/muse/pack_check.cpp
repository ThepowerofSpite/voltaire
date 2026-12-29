// usage: pack_check FILE [PART PARTS]. Repacks EVERY table the pass streams, from the real file, and compares each weight with ggml's own decoder.
#include <cmath>
#include <cstdio>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include "gguf.h"
#include "pack.hpp"
int main(int c, char **v) {
  gguf_init_params ip{true, nullptr}; ggml_context *ctx = nullptr; ip.ctx = &ctx; gguf_context *g = gguf_init_from_file(v[1], ip); if (!g) return 2;
  int fd = open(v[1], O_RDONLY); struct stat st; fstat(fd, &st); auto *base = (const uint8_t *)mmap(nullptr, st.st_size, PROT_READ, MAP_SHARED, fd, 0);
  struct Sum { long n = 0, bad = 0, tables = 0; double e2 = 0, w2 = 0, in = 0, out = 0; } S[GGML_TYPE_COUNT]; int skipped = 0, part = c > 3 ? atoi(v[2]) : 0, parts = c > 3 ? atoi(v[3]) : 1, seen = 0;
  for (int64_t i = 0; i < gguf_get_n_tensors(g); i++) {
    const char *nm = gguf_get_tensor_name(g, i); ggml_tensor *t = ggml_get_tensor(ctx, nm); if (ggml_n_dims(t) != 2 || !strcmp(nm, "token_embd.weight")) continue;
    if (!muse::can_pack(t->type)) { skipped++; continue; }
    if (seen++ % parts != part) continue;
    int K = t->ne[0], M = t->ne[1]; const uint8_t *d = base + gguf_get_data_offset(g) + gguf_get_tensor_offset(g, i);
    muse::Packed P = muse::pack(t->type, d, K, 0, M, 0, K); auto to = ggml_get_type_traits(t->type)->to_float; size_t row = ggml_row_size(t->type, K);
    long bad = 0; double e2 = 0, w2 = 0;
#pragma omp parallel for reduction(+ : bad, e2, w2) schedule(static)
    for (int m = 0; m < M; m++) {
      std::vector<float> f(K); float h[32]; ggml_fp16_t hh[32]; to(d + row * m, f.data(), K);
      for (int k = 0; k < K; k += 32) {   // 32 inputs share a scale: work it out once, then compare every weight
        muse::Scale q = muse::scale_of(P, m, k); alignas(32) float c[32]; for (int j = 0; j < 32; j++) c[j] = muse::code(P, m, k + j);
        for (int j = 0; j < 32; j++) { float w = q.s * c[j] - q.m; bad += w != f[k + j]; h[j] = q.hs * c[j] - q.hm; }
        ggml_fp32_to_fp16_row(h, hh, 32); ggml_fp16_to_fp32_row(hh, h, 32);
        for (int j = 0; j < 32; j++) { double e = h[j] - (double)f[k + j]; e2 += e * e; w2 += (double)f[k + j] * f[k + j]; }
      }
    }
    Sum &s = S[t->type]; s.n += (long)M * K; s.bad += bad; s.tables++; s.e2 += e2; s.w2 += w2; s.in += ggml_nbytes(t); s.out += P.t.size() * sizeof(muse::Tile4) + P.h.size() * sizeof(muse::Hi);
    madvise((void *)((uintptr_t)d & ~4095ul), ggml_nbytes(t), MADV_DONTNEED);
  }
  long bad = 0;
  for (int t = 0; t < GGML_TYPE_COUNT; t++) if (S[t].tables) { auto &s = S[t]; bad += s.bad;
    printf("%-6s tables %3ld weights %.3fe9 wrong %ld | GB in %.3f out %.3f | FP16 rounding, relative rms %.2e\n", ggml_type_name((ggml_type)t), s.tables, s.n / 1e9, s.bad, s.in / 1e9, s.out / 1e9, sqrt(s.e2 / s.w2)); }
  printf("tables left for the FP16 path: %d\n%s\n", skipped, bad ? "FAILED" : "ALL EXACT"); return bad != 0;
}
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
