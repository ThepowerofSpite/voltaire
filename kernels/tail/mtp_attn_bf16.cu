#include "mtp_attn_bf16.h"
#include "../dsa/dsa_decode_step_bf16.cuh"

struct MtpAttnCtx {
  int B, max_keys;
  void* arena;
  dsa_decode_bf16::DsaDecodeWorkspace* ws;
};

extern "C" MtpAttnCtx* mtp_attn_create(int B, int max_keys) {
  auto* c = new MtpAttnCtx();
  c->B = B; c->max_keys = max_keys;
  dsa_decode_bf16::DsaDecodeShape shape;
  size_t bytes = dsa_decode_bf16::dsa_decode_workspace_bytes(B, max_keys, shape);
  if (cudaMalloc(&c->arena, bytes) != cudaSuccess) { delete c; return nullptr; }
  c->ws = dsa_decode_bf16::dsa_decode_init(B, max_keys, shape, c->arena, bytes);
  if (!c->ws) { cudaFree(c->arena); delete c; return nullptr; }
  return c;
}

extern "C" void mtp_attn_destroy(MtpAttnCtx* c) {
  if (!c) return;
  dsa_decode_bf16::dsa_decode_destroy(c->ws);
  cudaFree(c->arena);
  delete c;
}

static dsa_decode_bf16::DenseWeight to_dense(const MtpAttnPacked& p) {
  dsa_decode_bf16::DenseWeight w;
  w.codes = p.codes; w.scales = p.scales; w.table16 = p.table16;
  w.rows = p.rows; w.cols = p.cols; w.rate = p.rate;
  return w;
}
static dsa_decode_bf16::DsaDecodePackedWeight to_packed(const MtpAttnPacked& p) {
  dsa_decode_bf16::DsaDecodePackedWeight w;
  w.dense = to_dense(p);
  w.signs = p.signs; w.B = p.B; w.H = p.H; w.P = p.P; w.p_pow2 = p.p_pow2 != 0;
  return w;
}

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
                             uint16_t* wo_out, cudaStream_t st) {
  dsa_decode_bf16::DsaDecodeWeights w;
  w.wk = wk; w.wv = wv; w.index_k = index_k; w.index_q = index_q; w.weights = weights;
  w.q_norm_w = q_norm_w; w.q_norm_b = q_norm_b; w.k_norm_w = k_norm_w; w.k_norm_b = k_norm_b;
  w.wq = to_packed(wq); w.wo = to_packed(wo);
  dsa_decode_bf16::DsaDecodeState s;
  s.x = x; s.key_counts = key_counts; s.positions = positions;
  s.index_k_ptrs = index_k_ptrs; s.attn_k_ptrs = attn_k_ptrs; s.attn_v_ptrs = attn_v_ptrs;
  dsa_decode_bf16::DsaDecodeOutput o;
  o.wo_out = wo_out;
  dsa_decode_bf16::dsa_decode_step(c->ws, w, s, o, st);
  return 0;
}

namespace dsa_decode_bf16 {
template<class Fp8Format>
__global__ void mtp_prepare_decode_kv_kernel(const uint16_t* __restrict__ wq_out,
                                             const uint16_t* __restrict__ wk,
                                             const uint16_t* __restrict__ wv,
                                             const uint16_t* __restrict__ ik_norm,
                                             float* __restrict__ aq,
                                             uint16_t* const* __restrict__ k_ptrs,
                                             uint16_t* const* __restrict__ v_ptrs,
                                             uint16_t* const* __restrict__ ik_ptrs,
                                             const int* __restrict__ positions,
                                             int* __restrict__ counts,
                                             DsaDecodeShape shape) {
  __shared__ float vals[256], lut[Fp8Format::LUT_SIZE], max_warps[8], scale_shared[1];
  const int b = blockIdx.x, tid = threadIdx.x;
  const int pos = positions[b];
  if (counts) counts[b] = pos + 1;
  for (int i = tid; i < Fp8Format::LUT_SIZE; i += blockDim.x)
    lut[i] = Fp8Format::value(i);
  __syncthreads();
  const size_t q_width = (size_t)shape.ah * shape.ad;
  const uint16_t* wq_row = wq_out + (size_t)b * q_width;
  uint16_t* k_base = k_ptrs[b];
  uint16_t* v_base = v_ptrs[b];
  for (size_t i = tid; i < q_width; i += blockDim.x)
    aq[(size_t)b * q_width + i] = bf16_decode(wq_row[i]);
  for (int i = tid; i < shape.ad; i += blockDim.x) {
    k_base[(size_t)pos * shape.ad + i] = wk[(size_t)b * shape.ad + i];
    v_base[(size_t)pos * shape.ad + i] = wv[(size_t)b * shape.ad + i];
  }
  // Append this row's FP8-rounded indexer key too, so later exact/arm-b scoring sees no stale column.
  fp8_round_row_bf16_device<Fp8Format::BLOCK, uint16_t, Bf16Decode, Fp8Format>(
      ik_norm + (size_t)b * shape.id, ik_ptrs[b] + (size_t)pos * shape.id,
      vals, lut, max_warps, scale_shared, Bf16Decode{});
}
} // namespace dsa_decode_bf16

// Forced-id fast path: append K/V (no indexer projections, score, or selection) and attend
// over the caller's [B, TOPK] device ids. Q comes from the same wq product as the exact path.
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
                             uint16_t* wo_out, cudaStream_t st) {
  using namespace dsa_decode_bf16;
  dsa_decode_bf16::DsaDecodeWeights w;
  w.wk = wk; w.wv = wv; w.index_k = index_k; w.index_q = index_q; w.weights = weights;
  w.q_norm_w = q_norm_w; w.q_norm_b = q_norm_b; w.k_norm_w = k_norm_w; w.k_norm_b = k_norm_b;
  w.wq = to_packed(wq); w.wo = to_packed(wo);
  dsa_decode_bf16::DsaDecodeState s;
  s.x = x; s.key_counts = key_counts; s.positions = positions;
  s.index_k_ptrs = index_k_ptrs; s.attn_k_ptrs = attn_k_ptrs; s.attn_v_ptrs = attn_v_ptrs;
  if (!forced_ids) {
    // Exact path: the frozen step itself, copying the selected ids when requested.
    dsa_decode_bf16::DsaDecodeOutput o;
    o.wo_out = wo_out; o.selected_ids = selected_out;
    dsa_decode_bf16::dsa_decode_step(c->ws, w, s, o, st);
    return 0;
  }
  const DsaDecodeWorkspace* ws = c->ws;
  const int B = ws->B, MK = ws->max_keys, TOPK = ws->shape.topk;
  const int AH = ws->shape.ah, AD = ws->shape.ad, ID = ws->shape.id;
  int* counts_ptr = s.key_counts ? s.key_counts : ws->counts;
  int* active_ids = forced_ids ? const_cast<int*>(forced_ids) : ws->ids;
  float* att_dst = ws->att_float;

  // Q product + BF16 K/V projections + indexer key (queries/weights and scoring are skipped).
  vf_bf16_linear(s.x, w.wk, ws->wk, B, AD, ws->shape.model_dim, st);
  vf_bf16_linear(s.x, w.wv, ws->wv, B, AD, ws->shape.model_dim, st);
  vf_bf16_linear(s.x, w.index_k, ws->index_k, B, ID, ws->shape.model_dim, st);
  layer_norm_kernel<<<B, 256, 0, st>>>(ws->index_k, w.k_norm_w, w.k_norm_b,
                                       ws->index_k_norm, ID, ws->shape.norm_eps);
  launch_packed(w.wq, s.x, ws->z, ws->zscale, ws->dense_out, B, st);
  mtp_prepare_decode_kv_kernel<E4M3Format><<<B, 256, 0, st>>>(
      ws->dense_out, ws->wk, ws->wv, ws->index_k_norm, ws->aq,
      s.attn_k_ptrs, s.attn_v_ptrs, s.index_k_ptrs, s.positions, counts_ptr, ws->shape);

  // Sparse attention over the provided 2048 key ids.
  if (B == 1 && s.positions && AH == 16 && AD == 256 && TOPK == 2048 && MK >= 8 * AH * AD) {
    attn_qk_hmma_fast_kernel<<<dim3(TOPK / 64, 1, 1), 128, 0, st>>>(
        ws->aq, s.attn_k_ptrs, active_ids, ws->logits, MK, s.positions, counts_ptr, ws->shape);
    attn_softmax_fast_kernel<<<dim3(AH, 1), 256, 0, st>>>(ws->logits, ws->probs);
    attn_pv_splitk_bf16_kernel<<<dim3(AD / 16, 8), 128, 0, st>>>(
        ws->probs, s.attn_v_ptrs, active_ids, ws->scores, MK, counts_ptr);
    attn_pv_reduce_bf16_kernel<<<AH, AD, 0, st>>>(ws->scores, ws->att_bf16);
    launch_packed(w.wo, ws->att_bf16, ws->z, ws->zscale, wo_out, B, st);
  } else {
    const size_t qk_smem = (size_t)(AH * AD + 16 * AD) * sizeof(__half) + (size_t)(AH * 16) * sizeof(float);
    dim3 qk_grid(TOPK / 16, 1, B);
    attn_qk_hmma_kernel<<<qk_grid, 256, qk_smem, st>>>(
        ws->aq, s.attn_k_ptrs, active_ids, ws->logits, 1, MK, 0, s.positions, counts_ptr, ws->shape);
    const size_t smem_bytes = (size_t)(TOPK + 18) * sizeof(float);
    dim3 softmax_grid(AH, B);
    attn_softmax_kernel<<<softmax_grid, 256, smem_bytes, st>>>(ws->logits, ws->probs, 1, ws->shape);
    dim3 pv_grid(AD / 64, B);
    attn_pv_hmma_kernel<<<pv_grid, 256, 0, st>>>(ws->probs, s.attn_v_ptrs, active_ids, att_dst, 1, MK, counts_ptr, ws->shape);
    const int att_count = B * AH * AD;
    float_to_bf16_kernel<<<(att_count + 255) / 256, 256, 0, st>>>(att_dst, ws->att_bf16, (size_t)att_count);
    launch_packed(w.wo, ws->att_bf16, ws->z, ws->zscale, wo_out, B, st);
  }
  return 0;
}
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
