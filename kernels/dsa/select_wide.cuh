#pragma once
// Exact top TOPK of a decode step over the whole card, for long contexts. Include after dsa2.cu.
// Same ids in the same order as select_parallel_kernel: in order of position, keys equal to the last chosen one from the lowest position up, +0 equal to -0.
// That kernel is one block per row and reads all scores five times. Here:
//  1. groups:  the best order_key of every group of g neighbouring keys. g is a power of two with at least 8,192 groups if there are so many keys.
//  2. bound:   the TOPK-th best of these, low 16 bits cleared. At least TOPK keys are >= it, so it is <= the last chosen key: every chosen key and every key equal to the last one is >= it.
//  3. collect: the keys >= bound, tile by tile in order of position
//  4. choose:  the radix search and the ordered output of select_parallel_kernel, on the few that are left
// It reads the scores, starts and counts and writes ids and its scratch. The scratch is written before it is read: nothing is carried from one step to the next.
namespace {
namespace wide {
constexpr int TILE=2048,GMAX=16384,TILES=256;                              // up to TILES*TILE = 524,288 keys
static_assert(TOPK<=8192);
__device__ __forceinline__ int group_size(int end) { int g=1; while(g<32&&end/(g*2)>=8192) g*=2; return g; }
// Radix search for the TOPK-th largest of `count` keys, the top 8*PASSES bits of it: all 256 threads of a block. need: how many of the keys equal to it are taken.
template<int PASSES,class F> __device__ __forceinline__ void radix(F key_at,int count,unsigned* hist,unsigned& prefix,unsigned& need) {
    const int tid=threadIdx.x;
    if(!tid) { prefix=0; need=TOPK; }
    __syncthreads();
    for(int shift=24;shift>24-8*PASSES;shift-=8) {
        hist[tid]=0;
        __syncthreads();
        const unsigned mask=shift==24 ? 0u : 0xffffffffu<<(shift+8),pre=prefix;
        for(int i=tid;i<count;i+=256) { const unsigned k=key_at(i); if((k&mask)==pre) atomicAdd(&hist[(k>>shift)&255],1u); }
        __syncthreads();
        if(!tid) {
            unsigned skip=0,chosen=0;
            for(int b=255;b>=0;--b) { if(hist[b]&&skip+hist[b]>=need) { chosen=b; break; } skip+=hist[b]; }
            prefix=(pre&mask)|(chosen<<shift); need-=skip;
        }
        __syncthreads();
    }
}
struct Rows { const float* scores; int n,T; const int *starts,*counts; };
struct Where { int row,pos,end; };                                         // end: one past the last key this row sees
__device__ __forceinline__ Where where(const Rows& r,int t,int b) { const int pos=r.starts[b]+t; return {b*r.T+t,pos,min(pos+1,r.counts[b])}; }
__global__ void groups(Rows r,unsigned* best) {
    const Where w=where(r,blockIdx.y,blockIdx.z);
    if(w.pos<TOPK) return;
    const int tid=threadIdx.x,lane=tid&31,g=group_size(w.end),from=blockIdx.x*TILE; const float* p=r.scores+size_t(w.row)*r.n; unsigned* out=best+size_t(w.row)*GMAX;
    for(int i=from+tid;i<from+TILE&&i-lane<w.end;i+=256) {
        unsigned k=i<w.end ? order_key(p[i]) : 0;
        for(int o=g>>1;o;o>>=1) k=max(k,__shfl_xor_sync(~0u,k,o));
        if(!(lane&(g-1))&&i<w.end) out[i/g]=k;
    }
}
__global__ void bound(Rows r,const unsigned* best,unsigned* least) {
    const Where w=where(r,blockIdx.x,blockIdx.y);
    if(w.pos<TOPK) return;
    __shared__ unsigned hist[256],prefix,need; const int g=group_size(w.end); const unsigned* p=best+size_t(w.row)*GMAX;
    radix<2>([&](int i) { return p[i]; },(w.end+g-1)/g,hist,prefix,need);
    if(!threadIdx.x) least[w.row]=prefix;
}
__global__ void collect(Rows r,const unsigned* least,int* id,unsigned* key,int* found) {
    const Where w=where(r,blockIdx.y,blockIdx.z);
    if(w.pos<TOPK) return;
    const int tid=threadIdx.x,lane=tid&31,warp=tid>>5,from=blockIdx.x*TILE; const float* p=r.scores+size_t(w.row)*r.n;
    const size_t base=size_t(w.row)*r.n+from; const unsigned lim=least[w.row]; __shared__ int cnt[8],at[8]; int written=0;
    for(int a=from;a<from+TILE&&a<w.end;a+=256) {
        const int i=a+tid; const unsigned k=i<w.end ? order_key(p[i]) : 0; const bool take=i<w.end&&k>=lim; const unsigned v=__ballot_sync(~0u,take);
        if(!lane) cnt[warp]=__popc(v);
        __syncthreads();
        if(!tid) { int s=0; for(int j=0;j<8;++j) { at[j]=s; s+=cnt[j]; } }
        __syncthreads();
        if(take) { const size_t o=base+written+at[warp]+__popc(v&((1u<<lane)-1)); id[o]=i; key[o]=k; }
        written+=at[7]+cnt[7];
        __syncthreads();
    }
    if(!tid) found[size_t(w.row)*TILES+blockIdx.x]=written;
}
__global__ void choose(Rows r,const int* id,const unsigned* key,const int* found,int* cid,unsigned* ckey,int* ids) {
    const Where w=where(r,blockIdx.x,blockIdx.y); const int tid=threadIdx.x,lane=tid&31,warp=tid>>5; int* out=ids+size_t(w.row)*TOPK;
    if(w.pos<TOPK) { for(int j=tid;j<TOPK;j+=256) out[j]=j; return; }      // a short conversation takes every key, as in select_parallel_kernel
    const int M=(w.end+TILE-1)/TILE; __shared__ int off[TILES+1]; __shared__ unsigned hist[256],prefix,need; const size_t base=size_t(w.row)*r.n; cid+=base; ckey+=base;
    if(tid<M) off[tid]=found[size_t(w.row)*TILES+tid];
    __syncthreads();
    if(!tid) { int s=0; for(int j=0;j<M;++j) { const int c=off[j]; off[j]=s; s+=c; } off[M]=s; }
    __syncthreads();
    for(int o=tid,all=off[M];o<all;o+=256) {                                // the o-th kept key lies in the last tile whose running total is <= o
        int lo=0,hi=M-1; while(lo<hi) { const int mid=(lo+hi+1)>>1; if(off[mid]<=o) lo=mid; else hi=mid-1; }
        const size_t f=base+size_t(lo)*TILE+(o-off[lo]); cid[o]=id[f]; ckey[o]=key[f];
    }
    __syncthreads();
    const int C=off[M]; const volatile unsigned* ck=ckey; const volatile int* ci=cid;
    radix<4>([&](int i) { return ck[i]; },C,hist,prefix,need);
    __shared__ int eq[8],tk[8],ea[8],ta[8]; int written=0,before=0; const unsigned cut=prefix,left=need;
    for(int a=0;a<C;a+=256) {
        const int i=a+tid; const unsigned k=i<C ? ck[i] : 0; const bool greater=i<C&&k>cut,equal=i<C&&k==cut; const unsigned e=__ballot_sync(~0u,equal);
        if(!lane) eq[warp]=__popc(e);
        __syncthreads();
        if(!tid) { int s=0; for(int j=0;j<8;++j) { ea[j]=s; s+=eq[j]; } }
        __syncthreads();
        const bool take=greater||(equal&&unsigned(before+ea[warp]+__popc(e&((1u<<lane)-1)))<left); const unsigned v=__ballot_sync(~0u,take); before+=ea[7]+eq[7];
        if(!lane) tk[warp]=__popc(v);
        __syncthreads();
        if(!tid) { int s=0; for(int j=0;j<8;++j) { ta[j]=s; s+=tk[j]; } }
        __syncthreads();
        if(take) out[written+ta[warp]+__popc(v&((1u<<lane)-1))]=ci[i];
        written+=ta[7]+tk[7];
        __syncthreads();
    }
}

// Bit-exact FP8 E4M3 -> FP32 decode in registers (matches fp8_value on all 256 byte values, including -0.0 and NaN->+0.0).
__device__ __forceinline__ float neon_fp8_e4m3_to_f32(uint32_t b) {
    const uint32_t s = (b & 0x80u) << 24;
    const uint32_t mag = b & 0x7Fu;
    const uint32_t norm = s | ((mag + 960u) << 20);
    const float sub = __uint_as_float(0x46800000u | mag) - 16384.0f;
    const uint32_t sub_b = __float_as_uint(sub) | s;
    uint32_t bits = (mag >= 8u) ? norm : sub_b;
    if (mag == 127u) bits = 0u;
    return __uint_as_float(bits);
}
__device__ __forceinline__ uint32_t neon_ld_cs_u8(const uint8_t* p) {
    uint32_t v;
    asm("ld.global.cs.u8 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}
__device__ __forceinline__ float neon_ld_cs_f32(const float* p) {
    float v;
    asm("ld.global.cs.f32 %0, [%1];" : "=f"(v) : "l"(p));
    return v;
}

// Multi-T exact decode index scorer with fused wide::groups output.
// Each block processes key_tile keys (multiple of 256) for conversation b across ALL T queries (T <= TMAX),
// reading and decoding each key ONCE. Each warp owns 32 contiguous keys per 256-key chunk, so stores are
// coalesced 128-byte lines and every wide::groups group (g in {1,2,4,8,16,32}) reduces completely in-warp.
template<int TMAX, bool EXACT_T>
__global__ void __launch_bounds__(256)
decode_score_wide_kernel(
    const float* __restrict__ q,
    uint8_t* const* __restrict__ key_ptrs,
    float* const* __restrict__ scale_ptrs,
    const float* __restrict__ weights,
    float* __restrict__ scores,
    unsigned* __restrict__ best,
    const int* __restrict__ starts,
    const int* __restrict__ counts,
    int T, int n, int topk, int key_tile, float index_scale) {
    const int b = blockIdx.y;
    const int start_b = starts[b], n_b = counts[b];
    const int end_max = min(start_b + T, n_b);
    const int tile_base = blockIdx.x * key_tile;
    if (tile_base >= end_max || start_b + T - 1 < topk) return;

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const uint8_t* key_bytes_b = key_ptrs[b];
    const float* key_scales_b = scale_ptrs[b];
    const float* q_b = q + (size_t)b * T * 512;
    const float* w_b = weights + (size_t)b * T * 4;

    __shared__ float s_scores[TMAX][256];

    if constexpr (TMAX == 1) {
        float q0[4], q1[4], q2[4], q3[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int d = lane + 32 * r;
            q0[r] = q_b[0 * 128 + d];
            q1[r] = q_b[1 * 128 + d];
            q2[r] = q_b[2 * 128 + d];
            q3[r] = q_b[3 * 128 + d];
        }
        const float wp0 = w_b[0] * index_scale;
        const float wp1 = w_b[1] * index_scale;
        const float wp2 = w_b[2] * index_scale;
        const float wp3 = w_b[3] * index_scale;
        const int end_0 = end_max;
        const int g_0 = best ? group_size(end_0) : 1;
        float* score_row = scores + (size_t)b * n;
        unsigned* best_row = best ? (best + (size_t)b * GMAX) : nullptr;

        for (int chunk = 0; chunk < key_tile; chunk += 256) {
            const int j0 = tile_base + chunk + warp * 32;
            if (j0 >= end_0) break;
            const int k_lim = min(32, end_0 - j0);
            const float sc_lane = (lane < k_lim) ? neon_ld_cs_f32(key_scales_b + j0 + lane) : 0.0f;
            for (int k = 0; k < k_lim; ++k) {
                const int j = j0 + k;
                const uint8_t* kp = key_bytes_b + (size_t)j * 128 + lane;
                const uint32_t b0 = neon_ld_cs_u8(kp);
                const uint32_t b1 = neon_ld_cs_u8(kp + 32);
                const uint32_t b2 = neon_ld_cs_u8(kp + 64);
                const uint32_t b3 = neon_ld_cs_u8(kp + 96);
                const float sc = __shfl_sync(0xffffffffu, sc_lane, k);
                const float kv0 = neon_fp8_e4m3_to_f32(b0) * sc;
                const float kv1 = neon_fp8_e4m3_to_f32(b1) * sc;
                const float kv2 = neon_fp8_e4m3_to_f32(b2) * sc;
                const float kv3 = neon_fp8_e4m3_to_f32(b3) * sc;

                float x0 = __fmaf_rn(q0[0], kv0, 0.0f);
                x0 = __fmaf_rn(q0[1], kv1, x0);
                x0 = __fmaf_rn(q0[2], kv2, x0);
                x0 = __fmaf_rn(q0[3], kv3, x0);

                float x1 = __fmaf_rn(q1[0], kv0, 0.0f);
                x1 = __fmaf_rn(q1[1], kv1, x1);
                x1 = __fmaf_rn(q1[2], kv2, x1);
                x1 = __fmaf_rn(q1[3], kv3, x1);

                float x2 = __fmaf_rn(q2[0], kv0, 0.0f);
                x2 = __fmaf_rn(q2[1], kv1, x2);
                x2 = __fmaf_rn(q2[2], kv2, x2);
                x2 = __fmaf_rn(q2[3], kv3, x2);

                float x3 = __fmaf_rn(q3[0], kv0, 0.0f);
                x3 = __fmaf_rn(q3[1], kv1, x3);
                x3 = __fmaf_rn(q3[2], kv2, x3);
                x3 = __fmaf_rn(q3[3], kv3, x3);

#pragma unroll
                for (int off = 16; off; off >>= 1) {
                    x0 = __fadd_rn(x0, __shfl_xor_sync(0xffffffffu, x0, off));
                    x1 = __fadd_rn(x1, __shfl_xor_sync(0xffffffffu, x1, off));
                    x2 = __fadd_rn(x2, __shfl_xor_sync(0xffffffffu, x2, off));
                    x3 = __fadd_rn(x3, __shfl_xor_sync(0xffffffffu, x3, off));
                }
                if (lane == 0) {
                    float acc = __fadd_rn(0.0f, __fmul_rn(fmaxf(x0, 0.0f), wp0));
                    acc = __fadd_rn(acc, __fmul_rn(fmaxf(x1, 0.0f), wp1));
                    acc = __fadd_rn(acc, __fmul_rn(fmaxf(x2, 0.0f), wp2));
                    acc = __fadd_rn(acc, __fmul_rn(fmaxf(x3, 0.0f), wp3));
                    s_scores[0][warp * 32 + k] = acc;
                }
            }
            __syncwarp();
            const int i = j0 + lane;
            const float val = (lane < k_lim) ? s_scores[0][warp * 32 + lane] : 0.0f;
            if (i < end_0) score_row[i] = val;
            if (best_row) {
                unsigned ok = (i < end_0) ? order_key(val) : 0u;
                for (int o = g_0 >> 1; o; o >>= 1)
                    ok = max(ok, __shfl_xor_sync(0xffffffffu, ok, o));
                if (!(lane & (g_0 - 1)) && i < end_0)
                    best_row[i / g_0] = ok;
            }
            __syncwarp();
        }
    } else {
        __shared__ float qpanel[TMAX * 512];
        __shared__ float wpanel[TMAX * 4];
        const int nq = EXACT_T ? (TMAX * 512) : (T * 512);
        for (int i = tid; i < nq; i += 256) qpanel[i] = q_b[i];
        const int nw = EXACT_T ? (TMAX * 4) : (T * 4);
        if (tid < nw) wpanel[tid] = w_b[tid] * index_scale;
        __syncthreads();

        for (int chunk = 0; chunk < key_tile; chunk += 256) {
            const int j0 = tile_base + chunk + warp * 32;
            if (j0 >= end_max) break;
            const int k_lim = min(32, end_max - j0);
            const float sc_lane = (lane < k_lim) ? neon_ld_cs_f32(key_scales_b + j0 + lane) : 0.0f;
            for (int k = 0; k < k_lim; ++k) {
                const int j = j0 + k;
                const uint8_t* kp = key_bytes_b + (size_t)j * 128 + lane;
                const uint32_t b0 = neon_ld_cs_u8(kp);
                const uint32_t b1 = neon_ld_cs_u8(kp + 32);
                const uint32_t b2 = neon_ld_cs_u8(kp + 64);
                const uint32_t b3 = neon_ld_cs_u8(kp + 96);
                const float sc = __shfl_sync(0xffffffffu, sc_lane, k);
                const float kv0 = neon_fp8_e4m3_to_f32(b0) * sc;
                const float kv1 = neon_fp8_e4m3_to_f32(b1) * sc;
                const float kv2 = neon_fp8_e4m3_to_f32(b2) * sc;
                const float kv3 = neon_fp8_e4m3_to_f32(b3) * sc;

#pragma unroll
                for (int t = 0; t < TMAX; ++t) {
                    if constexpr (!EXACT_T) if (t >= T) break;
                    const float* qt = qpanel + t * 512 + lane;
                    float x0 = __fmaf_rn(qt[0 * 128 + 0], kv0, 0.0f);
                    x0 = __fmaf_rn(qt[0 * 128 + 32], kv1, x0);
                    x0 = __fmaf_rn(qt[0 * 128 + 64], kv2, x0);
                    x0 = __fmaf_rn(qt[0 * 128 + 96], kv3, x0);

                    float x1 = __fmaf_rn(qt[1 * 128 + 0], kv0, 0.0f);
                    x1 = __fmaf_rn(qt[1 * 128 + 32], kv1, x1);
                    x1 = __fmaf_rn(qt[1 * 128 + 64], kv2, x1);
                    x1 = __fmaf_rn(qt[1 * 128 + 96], kv3, x1);

                    float x2 = __fmaf_rn(qt[2 * 128 + 0], kv0, 0.0f);
                    x2 = __fmaf_rn(qt[2 * 128 + 32], kv1, x2);
                    x2 = __fmaf_rn(qt[2 * 128 + 64], kv2, x2);
                    x2 = __fmaf_rn(qt[2 * 128 + 96], kv3, x2);

                    float x3 = __fmaf_rn(qt[3 * 128 + 0], kv0, 0.0f);
                    x3 = __fmaf_rn(qt[3 * 128 + 32], kv1, x3);
                    x3 = __fmaf_rn(qt[3 * 128 + 64], kv2, x3);
                    x3 = __fmaf_rn(qt[3 * 128 + 96], kv3, x3);

#pragma unroll
                    for (int off = 16; off; off >>= 1) {
                        x0 = __fadd_rn(x0, __shfl_xor_sync(0xffffffffu, x0, off));
                        x1 = __fadd_rn(x1, __shfl_xor_sync(0xffffffffu, x1, off));
                        x2 = __fadd_rn(x2, __shfl_xor_sync(0xffffffffu, x2, off));
                        x3 = __fadd_rn(x3, __shfl_xor_sync(0xffffffffu, x3, off));
                    }
                    if (lane == 0) {
                        float acc = __fadd_rn(0.0f, __fmul_rn(fmaxf(x0, 0.0f), wpanel[t * 4 + 0]));
                        acc = __fadd_rn(acc, __fmul_rn(fmaxf(x1, 0.0f), wpanel[t * 4 + 1]));
                        acc = __fadd_rn(acc, __fmul_rn(fmaxf(x2, 0.0f), wpanel[t * 4 + 2]));
                        acc = __fadd_rn(acc, __fmul_rn(fmaxf(x3, 0.0f), wpanel[t * 4 + 3]));
                        s_scores[t][warp * 32 + k] = acc;
                    }
                }
            }
            __syncwarp();
            const int i = j0 + lane;
#pragma unroll
            for (int t = 0; t < TMAX; ++t) {
                if constexpr (!EXACT_T) if (t >= T) break;
                const int pos_t = start_b + t;
                if (pos_t >= topk) {
                    const int end_t = min(pos_t + 1, n_b);
                    const int row = b * T + t;
                    const float val = (lane < k_lim) ? s_scores[t][warp * 32 + lane] : 0.0f;
                    if (i < end_t)
                        scores[(size_t)row * n + i] = val;
                    if (best) {
                        const int g = group_size(end_t);
                        unsigned ok = (i < end_t) ? order_key(val) : 0u;
                        for (int o = g >> 1; o; o >>= 1)
                            ok = max(ok, __shfl_xor_sync(0xffffffffu, ok, o));
                        if (!(lane & (g - 1)) && i < end_t)
                            best[(size_t)row * GMAX + (i / g)] = ok;
                    }
                }
            }
            __syncwarp();
        }
    }
}
}
// 4-byte words of scratch for `rows` rows of scores that are n long
inline size_t select_wide_words(size_t rows,size_t n) { return rows*(wide::GMAX+1+wide::TILES+4*n); }
// longest: keys in the longest conversation, at most d.n. d.starts and d.counts must be set.

inline bool launch_decode_score_wide(const DeviceWorkspace& d, int topk, float index_scale,
                                     unsigned* best_out, int longest, cudaStream_t stream) {
    if (d.T < 1 || d.T > 8 || !d.starts || !d.counts || !d.ik_ptrs || !d.is_ptrs) return false;
    const int n_keys = longest ? longest : d.n;
    const int key_tile = (n_keys >= 65536) ? 512 : 256;
    const dim3 grid((n_keys + key_tile - 1) / key_tile, d.batch);
    if (d.T == 1)
        wide::decode_score_wide_kernel<1, true><<<grid, 256, 0, stream>>>(
            d.iq, d.ik_ptrs, d.is_ptrs, d.weights, d.scores, best_out, d.starts, d.counts,
            1, d.n, topk, key_tile, index_scale);
    else if (d.T == 2)
        wide::decode_score_wide_kernel<2, true><<<grid, 256, 0, stream>>>(
            d.iq, d.ik_ptrs, d.is_ptrs, d.weights, d.scores, best_out, d.starts, d.counts,
            2, d.n, topk, key_tile, index_scale);
    else if (d.T == 3)
        wide::decode_score_wide_kernel<3, true><<<grid, 256, 0, stream>>>(
            d.iq, d.ik_ptrs, d.is_ptrs, d.weights, d.scores, best_out, d.starts, d.counts,
            3, d.n, topk, key_tile, index_scale);
    else if (d.T == 4)
        wide::decode_score_wide_kernel<4, true><<<grid, 256, 0, stream>>>(
            d.iq, d.ik_ptrs, d.is_ptrs, d.weights, d.scores, best_out, d.starts, d.counts,
            4, d.n, topk, key_tile, index_scale);
    else
        wide::decode_score_wide_kernel<8, false><<<grid, 256, 0, stream>>>(
            d.iq, d.ik_ptrs, d.is_ptrs, d.weights, d.scores, best_out, d.starts, d.counts,
            d.T, d.n, topk, key_tile, index_scale);
    return true;
}
inline void launch_select_wide(const DeviceWorkspace& d,void* scratch,int longest,cudaStream_t stream,bool have_groups=false) {
    const size_t rows=size_t(d.T)*d.batch,all=rows*d.n; unsigned* u=static_cast<unsigned*>(scratch);
    unsigned *best=u,*least=best+rows*wide::GMAX,*key=least+rows,*ckey=key+all; int *id=reinterpret_cast<int*>(ckey+all),*cid=id+all,*found=cid+all;
    const wide::Rows r{d.scores,d.n,d.T,d.starts,d.counts}; const dim3 tiles((longest+wide::TILE-1)/wide::TILE,d.T,d.batch),each(d.T,d.batch);
    if(!have_groups) wide::groups<<<tiles,256,0,stream>>>(r,best);
    wide::bound<<<each,256,0,stream>>>(r,best,least);
    wide::collect<<<tiles,256,0,stream>>>(r,least,id,key,found);
    wide::choose<<<each,256,0,stream>>>(r,id,key,found,cid,ckey,d.ids);
}
}
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
