// Pictures for Muse: llama.cpp's image reader (libmtmd, MIT) as a helper process.
//   see MODEL.gguf MMPROJ.gguf STORE     stdin: "SERIAL PATH" a line     stdout: "ready", then "SERIAL ROWS WIDTH HEIGHT" or "SERIAL 0"
// The rows (6656 FP32 each) go to STORE at row (SERIAL % SLOTS) * SROWS. The engine reads them there; see picture_row() in engine.cu.
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <unistd.h>
constexpr long SLOTS = 256, SROWS = 2048, DIM = 6656;
int main(int c, char **v) {
  if (c < 4) return 2; FILE *out = fdopen(dup(1), "w"); dup2(2, 1); int fd = open(v[3], O_WRONLY); if (fd < 0) return 2;
  llama_backend_init(); auto mp = llama_model_default_params(); mp.vocab_only = true; llama_model *m = llama_model_load_from_file(v[1], mp); if (!m) return 3;
  auto p = mtmd_context_params_default(); p.use_gpu = true; p.print_timings = false; mtmd_context *x = mtmd_init_from_file(v[2], m, p); if (!x) return 3;
  fputs("ready\n", out); fflush(out); char line[4096];
  while (fgets(line, sizeof line, stdin)) {
    char *e; long id = strtol(line, &e, 10); while (*e == ' ') e++; e[strcspn(e, "\n")] = 0; long rows = 0; unsigned w = 0, h = 0;
    auto b = mtmd_helper_bitmap_init_from_file(x, e, false, mtmd_helper_init_opt_default());
    if (b.bitmap && !mtmd_bitmap_is_audio(b.bitmap)) {
      w = mtmd_bitmap_get_nx(b.bitmap); h = mtmd_bitmap_get_ny(b.bitmap); mtmd_input_chunks *q = mtmd_input_chunks_init(); const char *t = mtmd_default_marker(); mtmd_input_text in{t, strlen(t), false, true}; const mtmd_bitmap *bm = b.bitmap;
      if (mtmd_tokenize(x, q, &in, &bm, 1) == 0) for (size_t i = 0; i < mtmd_input_chunks_size(q); i++) { auto k = mtmd_input_chunks_get(q, i);
        if (mtmd_input_chunk_get_type(k) == MTMD_INPUT_CHUNK_TYPE_TEXT) { size_t n; auto *a = mtmd_input_chunk_get_tokens_text(k, &n); for (size_t j = 0; j < n; j++) fprintf(stderr, "[see] marker %d\n", a[j]); continue; }
        long n = mtmd_input_chunk_get_n_tokens(k); if (rows + n > SROWS || mtmd_encode_chunk(x, k)) { rows = 0; break; }
        const char *d = (const char *)mtmd_get_output_embd(x); size_t len = n * DIM * 4, at = (id % SLOTS * SROWS + rows) * DIM * 4; while (len) { ssize_t g = pwrite(fd, d, len, at); if (g <= 0) { n = 0; rows = 0; break; } d += g; at += g; len -= g; } rows += n; }
      mtmd_input_chunks_free(q);
    }
    if (b.bitmap) mtmd_bitmap_free(b.bitmap); fprintf(out, "%ld %ld %u %u\n", id, rows, w, h); fflush(out);
  }
}
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
