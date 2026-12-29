// Muse Glimmer weights: every 3, 4 and 5-bit GGUF table repacked into ONE form the tensor cores can stream.
//   weight = scale * code - min,   code 0..15 (or 0..31 with a fifth-bit plane), one scale and min per 32 inputs
// Q4_K and Q5_K already are that. IQ3_S is too: its weights are d*(1+2s)*{+-1,+-3..+-15} = 2d(1+2s) * (code - 7.5), exactly.
// A tile is 32 outputs x 256 inputs. Lane = output, warp w = inputs 64w..64w+63:
//   dm[32]      two FP16: d, dmin          (sym tables: 2d, unused)
//   sc[4][32]   four 8-bit fields: scale0, min0, scale1, min1
//   q[4][2][32] uint4: 8 words, one word = 8 inputs; inputs 0-3 in the low nibbles of bytes 0-3, inputs 4-7 in the high
//   h[4][32]    uint2, only 5-bit tables: byte s = the fifth bits of step s
#pragma once
#include <cstdint>
#include <cstring>
#include <vector>
#include "ggml.h"
#include "ggml-quants.h"
#include "ggml-impl.h"
extern "C" { extern const uint32_t iq3s_grid_muse[512]; }

namespace muse {
constexpr int TR = 32, TK = 256;
struct Tile4 { uint32_t dm[32]; uint32_t sc[4][32]; uint32_t q[4][2][32][4]; };          // 4736 bytes, 4.625 bits a weight
static_assert(sizeof(Tile4) == 4736, "tile");
struct Hi { uint32_t h[4][32][2]; };                                                     // 1024 bytes, one more bit
struct Packed { int M = 0, K = 0; bool sym = false, five = false; std::vector<Tile4> t; std::vector<Hi> h; };
inline bool can_pack(int ty) { return ty == GGML_TYPE_Q4_K || ty == GGML_TYPE_Q5_K || ty == GGML_TYPE_IQ3_S; }

// codes, scale and min numbers of one 256-input block
struct Block { uint8_t c[256], s[8], m[8]; uint16_t d, dmin; };
inline void k_scales(const uint8_t *q, uint8_t *s, uint8_t *m) {
  for (int j = 0; j < 4; j++) {
    s[j] = q[j] & 63; m[j] = q[j + 4] & 63;
    s[j + 4] = (q[j + 8] & 15) | ((q[j] >> 6) << 4); m[j + 4] = (q[j + 8] >> 4) | ((q[j + 4] >> 6) << 4);
  }
}
inline void read_block(int ty, const void *p, Block &b) {
  if (ty == GGML_TYPE_Q4_K) {
    auto *x = (const block_q4_K *)p; k_scales(x->scales, b.s, b.m); b.d = x->d; b.dmin = x->dmin;
    for (int g = 0; g < 4; g++) for (int i = 0; i < 32; i++) { uint8_t v = x->qs[g * 32 + i]; b.c[g * 64 + i] = v & 15; b.c[g * 64 + 32 + i] = v >> 4; }
  } else if (ty == GGML_TYPE_Q5_K) {
    auto *x = (const block_q5_K *)p; k_scales(x->scales, b.s, b.m); b.d = x->d; b.dmin = x->dmin;
    for (int g = 0; g < 4; g++) for (int i = 0; i < 32; i++) {
      uint8_t v = x->qs[g * 32 + i], h = x->qh[i];
      b.c[g * 64 + i] = (v & 15) | (((h >> (2 * g)) & 1) << 4); b.c[g * 64 + 32 + i] = (v >> 4) | (((h >> (2 * g + 1)) & 1) << 4);
    }
  } else {
    auto *x = (const block_iq3_s *)p;
    b.d = GGML_FP32_TO_FP16(2.f * GGML_FP16_TO_FP32(x->d)); b.dmin = 0;
    for (int g = 0; g < 8; g++) {
      b.s[g] = 1 + 2 * ((x->scales[g / 2] >> (4 * (g & 1))) & 15); b.m[g] = 0;
      for (int l = 0; l < 8; l++) {
        uint32_t e = iq3s_grid_muse[x->qs[g * 8 + l] | (((x->qh[g] >> l) & 1) << 8)];
        for (int j = 0; j < 4; j++) {
          int mag = (e >> (8 * j)) & 255, neg = (x->signs[g * 4 + l / 2] >> ((l & 1) * 4 + j)) & 1;
          b.c[g * 32 + l * 4 + j] = (uint8_t)(((neg ? -mag : mag) + 15) >> 1);
        }
      }
    }
  }
}
// rows [r0, r1) and inputs [k0, k1) of a table: one card's share
inline Packed pack(int ty, const uint8_t *data, int K, int r0, int r1, int k0, int k1) {
  Packed P; P.M = r1 - r0; P.K = k1 - k0; P.sym = ty == GGML_TYPE_IQ3_S; P.five = ty == GGML_TYPE_Q5_K;
  int mt = (P.M + 31) / 32, kt = P.K / 256; size_t bs = ggml_type_size((ggml_type)ty), row = bs * (K / 256);
  P.t.resize((size_t)mt * kt); memset(P.t.data(), 0, P.t.size() * sizeof(Tile4));
  if (P.five) { P.h.resize((size_t)mt * kt); memset(P.h.data(), 0, P.h.size() * sizeof(Hi)); }
#pragma omp parallel for schedule(static)
  for (int mi = 0; mi < mt; mi++) for (int ki = 0; ki < kt; ki++) for (int l = 0; l < 32 && mi * 32 + l < P.M; l++) {
    Block b; read_block(ty, data + row * (r0 + mi * 32 + l) + bs * (k0 / 256 + ki), b);
    Tile4 &t = P.t[(size_t)mi * kt + ki]; t.dm[l] = b.d | (uint32_t)b.dmin << 16;
    for (int w = 0; w < 4; w++) {
      t.sc[w][l] = b.s[2 * w] | b.m[2 * w] << 8 | b.s[2 * w + 1] << 16 | (uint32_t)b.m[2 * w + 1] << 24;
      for (int s = 0; s < 8; s++) {
        uint32_t v = 0, h = 0;
        for (int j = 0; j < 8; j++) { uint32_t c = b.c[w * 64 + s * 8 + j]; v |= (c & 15) << ((j & 3) * 8 + (j >> 2) * 4); h |= (c >> 4) << j; }
        t.q[w][s / 4][l][s & 3] = v;
        if (P.five) P.h[(size_t)mi * kt + ki].h[w][l][s / 4] |= h << (8 * (s & 3));
      }
    }
  }
  return P;
}
// the kernel's view of a weight: exact scale and min, and the same two rounded to FP16 as the tensor cores get them
struct Scale { float s, m, hs, hm; };
inline const Tile4 &tile_of(const Packed &P, int m, int k) { return P.t[(size_t)(m / 32) * (P.K / 256) + k / 256]; }
inline Scale scale_of(const Packed &P, int m, int k) {
  const Tile4 &t = tile_of(P, m, k); int l = m & 31; uint32_t f = t.sc[(k & 255) / 64][l] >> (16 * ((k & 63) / 32)); Scale r;
  r.s = GGML_FP16_TO_FP32(t.dm[l] & 0xffff) * (f & 255); r.m = P.sym ? 7.5f * r.s : GGML_FP16_TO_FP32(t.dm[l] >> 16) * ((f >> 8) & 255);
  r.hs = GGML_FP16_TO_FP32(GGML_FP32_TO_FP16(r.s)); r.hm = GGML_FP16_TO_FP32(GGML_FP32_TO_FP16(r.m)); return r;
}
inline int code(const Packed &P, int m, int k) {
  const Tile4 &t = tile_of(P, m, k); int l = m & 31, w = (k & 255) / 64, s = (k & 63) / 8, j = k & 7;
  int c = (t.q[w][s / 4][l][s & 3] >> ((j & 3) * 8 + (j >> 2) * 4)) & 15;
  if (P.five) c |= ((P.h[(size_t)(m / 32) * (P.K / 256) + k / 256].h[w][l][s / 4] >> (8 * (s & 3) + j)) & 1) << 4;
  return c;
}
}
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
