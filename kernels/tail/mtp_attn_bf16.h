// C interface to m5-dsa2's frozen BF16-K/V DSA decode step (kernels/dsa/dsa_decode_step_bf16.cuh).
// Kept in a separate translation unit so its kernels/dsa/dense.cuh does not collide with kernels/dense/dense.cuh.
#pragma once
#include <cuda_runtime.h>
#include <cstdint>

struct MtpAttnPacked {
  const uint8_t* codes;
  const uint16_t* scales;
  const uint16_t* table16;
  int rows, cols, rate;
  const int8_t* signs;
  const int8_t* B;
  int H, P, p_pow2;
};

struct MtpAttnCtx;
extern "C" MtpAttnCtx* mtp_attn_create(int B, int max_keys);
extern "C" void mtp_attn_destroy(MtpAttnCtx* c);
extern "C" int mtp_attn_step(MtpAttnCtx* c,
                             const uint16_t* x,
                             const uint16_t* wk, const uint16_t* wv,
                             const uint16_t* index_k, const uint16_t* index_q, const uint16_t* weights,
                             const uint16_t* q_norm_w, const uint16_t* q_norm_b,
                             const uint16_t* k_norm_w, const uint16_t* k_norm_b,
                             MtpAttnPacked wq, MtpAttnPacked wo,
                             uint16_t* const* index_k_ptrs,
                             uint16_t* const* attn_k_ptrs,
                             uint16_t* const* attn_v_ptrs,
                             const int* positions, int* key_counts,
                             uint16_t* wo_out, cudaStream_t st);
// forced_ids != nullptr: skip indexer rescore/select and attend over forced_ids [B*TOPK];
// the row's K, V and FP8-rounded indexer key are appends (no stale store column).
// selected_out != nullptr: copy the selected IDs of the (normal) selection to selected_out [B*TOPK].
extern "C" int mtp_attn_step_mode(MtpAttnCtx* c,
                             const uint16_t* x,
                             const uint16_t* wk, const uint16_t* wv,
                             const uint16_t* index_k, const uint16_t* index_q, const uint16_t* weights,
                             const uint16_t* q_norm_w, const uint16_t* q_norm_b,
                             const uint16_t* k_norm_w, const uint16_t* k_norm_b,
                             MtpAttnPacked wq, MtpAttnPacked wo,
                             uint16_t* const* index_k_ptrs,
                             uint16_t* const* attn_k_ptrs,
                             uint16_t* const* attn_v_ptrs,
                             const int* positions, int* key_counts,
                             const int* forced_ids, int* selected_out,
                             uint16_t* wo_out, cudaStream_t st);
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
