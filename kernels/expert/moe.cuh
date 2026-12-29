#pragma once
// The feed-forward half of a routed-expert layer (arch.py ShortcutMoE + DecoderBlock): router, experts, shared expert, residual write.
// Order in the engine: route() from the streams before attention, missing() and the fetches while attention runs, then finish() on the
// streams after the attention write. Streams, weights of every plain matrix and all intermediate activations are BF16.
#include "../common/common.cuh"
#include "../dense/dense.cuh"
#include "expert.cuh"
#include "linear.cuh"

struct Missing { int layer,expert; };
// Record pointers of one layer: the table the kernels read and its host mirror, kept equal by set(). null = not on the GPU.
// The mirror is what lets experts() refuse without another GPU round trip.
template<int NEXP> struct ExpertTable {
    const u8** dev=nullptr; std::vector<const u8*> host=std::vector<const u8*>(NEXP,nullptr); int nulls=NEXP;
    void set(int e,const u8* p,cudaStream_t st) { nulls+=(p==nullptr)-(host[e]==nullptr); host[e]=p; CK(cudaMemcpyAsync(dev+e,&host[e],sizeof(p),cudaMemcpyHostToDevice,st)); }
    // As set(), the source is pageable and under 64 KB: the driver takes its copy before the call returns, so the mirror may change at once.
    void push(cudaStream_t st) { static_assert(NEXP*sizeof(u8*)<=65536); CK(cudaMemcpyAsync(dev,host.data(),NEXP*sizeof(u8*),cudaMemcpyHostToDevice,st)); }
    template<class V> void set_some(const V& v,cudaStream_t st) { for(auto& [e,p]:v) { nulls+=(p==nullptr)-(host[e]==nullptr); host[e]=p; } if(!v.empty()) push(st); }
    void set_all(const std::vector<const u8*>& p,cudaStream_t st) { host=p; nulls=int(std::count(p.begin(),p.end(),nullptr)); CK(cudaMemcpyAsync(dev,host.data(),NEXP*sizeof(u8*),cudaMemcpyHostToDevice,st)); CK(cudaStreamSynchronize(st)); }
};
// Top TOPK of sigmoid(logit)+bias, ties to the lower id, best first. Weight = sigmoid / sum of the chosen sigmoids * scale. One warp per token.
template<int NEXP,int TOPK> DEV void topk_row(const float* row,const float* bias,float scale,u16* ids,float* weight) {   // called by the 32 threads of a warp
    static_assert(NEXP%32==0 && TOPK<=32); constexpr int P=NEXP/32; const int lane=threadIdx.x&31; float s[P]; int mine=0;
#pragma unroll
    for(int i=0;i<P;++i) s[i]=vf_sigmoid(row[i*32+lane])+bias[i*32+lane];
#pragma unroll 1
    for(int k=0;k<TOPK;++k) {
        float v=s[0]; int id=lane;
#pragma unroll
        for(int i=1;i<P;++i) if(s[i]>v) { v=s[i]; id=i*32+lane; }
#pragma unroll
        for(int d=16;d;d>>=1) { const float u=__shfl_xor_sync(~0u,v,d); const int o=__shfl_xor_sync(~0u,id,d); if(u>v||(u==v&&o<id)) { v=u; id=o; } }
#pragma unroll
        for(int i=0;i<P;++i) if(id==i*32+lane) s[i]=-INFINITY;
        if(lane==k) mine=id;
    }
    const float g=lane<TOPK ? vf_sigmoid(row[mine]) : 0.0f; float sum=g;
#pragma unroll
    for(int d=16;d;d>>=1) sum+=__shfl_xor_sync(~0u,sum,d);
    if(lane<TOPK) { ids[lane]=mine; weight[lane]=g/sum*scale; }
}
template<int NEXP,int TOPK> __global__ void route_topk(const float* logit,const float* bias,float scale,u16* ids,float* weight,int n) {
    const int tok=blockIdx.x*(blockDim.x/32)+(threadIdx.x>>5); if(tok<n) topk_row<NEXP,TOPK>(logit+size_t(tok)*NEXP,bias,scale,ids+tok*TOPK,weight+tok*TOPK);
}
// Experts with tokens but a null record pointer, ascending. count and list may be pinned host memory. One block, one thread per expert.
template<int NEXP> DEV void missing_block(const int* hist,const u8* const* experts,int layer,int* count,Missing* list) {
    static_assert(NEXP%32==0 && NEXP<=1024);
    constexpr int NW=NEXP/32;
    __shared__ int ws[NW];
    const int e=threadIdx.x, lane=e&31, wid=e>>5;
    const int need=(hist[e]>0 && !experts[e]) ? 1 : 0;
    int x=need;
#pragma unroll
    for(int d=1;d<32;d<<=1) { int o=__shfl_up_sync(~0u,x,d); if(lane>=d) x+=o; }
    if(lane==31) ws[wid]=x;
    __syncthreads();
    if(wid==0) {
        int y=(lane<NW) ? ws[lane] : 0;
#pragma unroll
        for(int d=1;d<NW;d<<=1) { int o=__shfl_up_sync(~0u,y,d); if(lane>=d) y+=o; }
        if(lane<NW) ws[lane]=y;
    }
    __syncthreads();
    if(wid>0) x+=ws[wid-1];
    if(need) list[x-1]=Missing{layer,e};
    if(e==NEXP-1) *count=ws[NW-1];
}
template<int NEXP> __global__ __launch_bounds__(NEXP) void find_missing(const int* hist,const u8* const* experts,int layer,int* count,Missing* list) { missing_block<NEXP>(hist,experts,layer,count,list); }
// streams*keep + (u0+u1)*write. The two BF16 updates are added in FP32 and not rounded in between (arch.py: routed.float()+shared.float()).
static __global__ void residual_write2(const u16* x,const u16* u0,const u16* u1,const u16* wlogit,const u16* rlogit,float max_forget,u16* out,int S,int D) {
    __shared__ float wf[VF_MAX_STREAMS],kp[VF_MAX_STREAMS]; const int t=threadIdx.x;
    if(t<S) { wf[t]=2.f*vf_sigmoid(bf16_value(wlogit[t])); kp[t]=1.f-max_forget*vf_sigmoid(-bf16_value(rlogit[t])); }
    __syncthreads(); const size_t row=blockIdx.y;
    for(int d=blockIdx.x*blockDim.x+t;d<D;d+=gridDim.x*blockDim.x) {
        const float u=bf16_value(u0[row*D+d])+bf16_value(u1[row*D+d]);
        for(int s=0;s<S;++s) out[(row*S+s)*D+d]=bf16_bits(fmaf(u,wf[s],bf16_value(x[(row*S+s)*D+d])*kp[s]));
    }
}


// Fused weighted_sum + rms_norm + to_half for MoE routed epilogue (LAT=768, 1 block of 256 threads per token).
// Exact same FP32 sum, RMSNorm reduction order (stride 256), and BF16 -> FP16 power-of-two scaling as the 3 kernels.
__global__ void __launch_bounds__(256)
moe_sum_norm_half_kernel(const u16* __restrict__ y, const int* __restrict__ where,
                         const float* __restrict__ weight, const u16* __restrict__ norm_w,
                         __half* __restrict__ z, float* __restrict__ zscale,
                         int topk, int D, float eps) {
    __shared__ float red[8];
    __shared__ u32 ured[8];
    __shared__ u16 tmp[768];
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, n = blockIdx.x;
    // Step 1: weighted_sum (96 threads do 8 consecutive elems each = 768 elems, matching weighted_sum<u16> exactly)
    if (tid < (D >> 3)) {
        float a[8] = {};
        for (int j = 0; j < topk; ++j) {
            const uint4 v = *reinterpret_cast<const uint4*>(y + out_tile(where[n * topk + j], tid * 8, D));
            const float w = weight[n * topk + j];
            const u32 b[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const u32 h = (k & 1) ? (b[k >> 1] >> 16) : (b[k >> 1] & 0xffffu);
                a[k] += w * (BF16 ? bf16_value(h) : __half2float(__ushort_as_half(h)));
            }
        }
        auto two = [&](int k) { return bf16_bits(a[k]) | (bf16_bits(a[k + 1]) << 16); };
        reinterpret_cast<uint4*>(tmp)[tid] = make_uint4(two(0), two(2), two(4), two(6));
    }
    __syncthreads();
    // Step 2: rms_norm (exact same stride-256 reduction as vf_rms_norm_kernel<256>)
    float ss = 0.f;
    for (int i = tid; i < D; i += 256) {
        const float v = vf_bf16_to_f32(tmp[i]);
        ss = fmaf(v, v, ss);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (lane == 0) red[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? red[lane] : 0.f;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) red[0] = v;
    }
    __syncthreads();
    const float inv = rsqrtf(red[0] / (float)D + eps);
    u32 m = 0;
    u16 nv[3];
#pragma unroll
    for (int c = 0; c < 3; ++c) {
        const int i = tid + c * 256;
        float v = vf_bf16_to_f32(tmp[i]) * inv;
        v *= vf_bf16_to_f32(norm_w[i]);
        nv[c] = vf_bf16_rne(v);
        m = max(m, u32(nv[c]) & 0x7fffu);
    }
    // Step 3: to_half (exact same exponent logic as to_half kernel)
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) m = max(m, __shfl_xor_sync(0xffffffffu, m, s));
    if (lane == 0) ured[wid] = m;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 8; ++i) m = max(m, ured[i]);
    const int ex = m ? max(int(m >> 7), 16) : 141;
    const float up = __uint_as_float(u32(min(127 + 141 - ex, 254)) << 23);
    const float down = __uint_as_float(u32(max(ex - 14, 1)) << 23);
    __half* zr = z + (size_t)n * D;
#pragma unroll
    for (int c = 0; c < 3; ++c) zr[tid + c * 256] = __float2half_rn(bf16_value(nv[c]) * up);
    if (tid == 0) zscale[n] = down;
}

// Fused MoE shared1 prologue: residual_read(S=3,D=3072) + rms_norm + rotate_3072_p12 (3 launches -> 1, 0 global round-trips).
__global__ void __launch_bounds__(384)
moe_read_norm_rot_3072_p12_kernel(const u16* __restrict__ streams,
                                  const u16* __restrict__ read_logit,
                                  const u16* __restrict__ norm_w,
                                  float eps,
                                  const int8_t* __restrict__ signs,
                                  const int8_t* __restrict__ Bmat,
                                  __half* __restrict__ z,
                                  float* __restrict__ rowscale) {
    __shared__ float sm[12 * 256];
    __shared__ float fac[8], red[8];
    __shared__ uint32_t pmask[12];
    const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    if (tid < 3) fac[tid] = vf_bf16_to_f32(vf_bf16_rne(vf_sigmoid(vf_bf16_to_f32(read_logit[tid]))));
    if (tid < 12) {
        uint32_t m = 0;
#pragma unroll
        for (int j = 0; j < 12; ++j) if (Bmat[tid * 12 + j] < 0) m |= (1u << j);
        pmask[tid] = m;
    }
    __syncthreads();
    const u16* xr = streams + (size_t)row * 3 * 3072;
    if (tid < 256) {
#pragma unroll
        for (int c = 0; c < 3; ++c) {
            const int d0 = c * 1024 + tid * 4;
            const uint2 a0 = *reinterpret_cast<const uint2*>(xr + d0);
            const uint2 a1 = *reinterpret_cast<const uint2*>(xr + 3072 + d0);
            const uint2 a2 = *reinterpret_cast<const uint2*>(xr + 6144 + d0);
            const uint32_t p0[2] = {a0.x, a0.y}, p1[2] = {a1.x, a1.y}, p2[2] = {a2.x, a2.y};
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const float f0 = vf_bf16_to_f32((u16)((u & 1) ? (p0[u >> 1] >> 16) : (p0[u >> 1] & 0xffffu)));
                const float f1 = vf_bf16_to_f32((u16)((u & 1) ? (p1[u >> 1] >> 16) : (p1[u >> 1] & 0xffffu)));
                const float f2 = vf_bf16_to_f32((u16)((u & 1) ? (p2[u >> 1] >> 16) : (p2[u >> 1] & 0xffffu)));
                float mix = f0 * fac[0];
                mix = fmaf(f1, fac[1], mix);
                mix = fmaf(f2, fac[2], mix);
                sm[d0 + u] = vf_bf16_to_f32(vf_bf16_rne(mix));
            }
        }
    }
    __syncthreads();
    if (tid < 256) {
        float ss = 0.f;
        for (int i = tid; i < 3072; i += 256) { const float v = sm[i]; ss = fmaf(v, v, ss); }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        if (lane == 0) red[wid] = ss;
    }
    __syncthreads();
    if (wid == 0) {
        float x = (lane < 8) ? red[lane] : 0.f;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
        if (lane == 0) red[0] = rsqrtf(x / 3072.0f + eps);
    }
    __syncthreads();
    const float inv_rms = red[0];
    for (int i = tid; i < 3072; i += 384) {
        float v = sm[i] * inv_rms;
        v *= vf_bf16_to_f32(norm_w[i]);
        sm[i] = vf_bf16_to_f32(vf_bf16_rne(v)) * (float)signs[i];
    }
    __syncthreads();
    float v[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) v[k] = sm[(lane + k * 32) * 12 + wid];
#pragma unroll
    for (int s = 0; s < 5; ++s) {
        const int m = 1 << s;
        const bool hi = (lane & m) != 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float o = __shfl_xor_sync(0xffffffffu, v[k], m);
            v[k] = hi ? (o - v[k]) : (v[k] + o);
        }
    }
#pragma unroll
    for (int step = 1; step < 8; step <<= 1) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (!(k & step)) {
                const float va = v[k], vb = v[k | step];
                v[k] = va + vb; v[k | step] = va - vb;
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < 8; ++k) sm[wid * 256 + lane + k * 32] = v[k];
    __syncthreads();
    const float inv = __uint_as_float(0x3c93cd3au); // exact sm_70 rsqrtf((float)3072)
    float res[12], lmax = 0.f;
    if (tid < 256) {
        float w[12];
#pragma unroll
        for (int j = 0; j < 12; ++j) w[j] = sm[j * 256 + tid];
#pragma unroll
        for (int m = 0; m < 12; ++m) {
            const uint32_t mk = pmask[m];
            float s = 0.f;
#pragma unroll
            for (int j = 0; j < 12; ++j) s = fmaf(w[j], ((mk >> j) & 1u) ? -1.f : 1.f, s);
            const float val = s * inv;
            res[m] = val;
            lmax = fmaxf(lmax, fabsf(val));
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, o));
        if (lane == 0) red[wid] = lmax;
    }
    __syncthreads();
    if (wid == 0) {
        float mx = (lane < 8) ? red[lane] : 0.f;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        if (lane == 0) red[0] = mx;
    }
    __syncthreads();
    const float mabs = red[0];
    int e = 0;
    if (mabs > 0.f) { e = (int)floorf(log2f(mabs)) - 13; if (e < -120) e = -120; if (e > 120) e = 120; }
    const float down = exp2f(-(float)e), up = exp2f((float)e);
    __half* zr = z + (size_t)row * 3072;
    if (tid < 256) {
#pragma unroll
        for (int m = 0; m < 12; ++m) zr[tid * 12 + m] = __float2half_rn(res[m] * down);
        if (tid == 0) rowscale[row] = up;
    }
}

// Fused MoE shared2 prologue: clamped_relu2(routed=false, K=4096) + rotate_4096_p64 (2 launches -> 1, 0 global round-trip).
__global__ void __launch_bounds__(256)
moe_relu2_rot_4096_p64_kernel(const u16* __restrict__ xbf,
                              float clamp,
                              const int8_t* __restrict__ signs,
                              __half* __restrict__ z,
                              float* __restrict__ rowscale) {
    __shared__ float sm[64 * 65];
    __shared__ float red[8];
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, row = blockIdx.x;
    const u16* xr = xbf + (size_t)row * 4096;
#pragma unroll
    for (int idx = tid; idx < 4096; idx += 256) {
        float t = fmaxf(tanhf(vf_bf16_to_f32(xr[idx]) / clamp) * clamp, 0.f);
        const float v = vf_bf16_to_f32(vf_bf16_rne(t * t)) * (float)signs[idx];
        const int i = idx >> 6, j = idx & 63;
        sm[j * 65 + i] = v;
    }
    __syncthreads();
    const int grp = tid >> 2, g = tid & 3;
    float v[16];
#pragma unroll
    for (int k = 0; k < 16; ++k) v[k] = sm[grp * 65 + g + k * 4];
#pragma unroll
    for (int s = 0; s < 2; ++s) {
        const int m = 1 << s;
        const bool hi = (g & m) != 0;
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            const float o = __shfl_xor_sync(0xffffffffu, v[k], m);
            v[k] = hi ? (o - v[k]) : (v[k] + o);
        }
    }
#pragma unroll
    for (int step = 1; step < 16; step <<= 1) {
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            if (!(k & step)) {
                const float a = v[k], b = v[k | step];
                v[k] = a + b; v[k | step] = a - b;
            }
        }
    }
#pragma unroll
    for (int k = 0; k < 16; ++k) sm[grp * 65 + g + k * 4] = v[k];
    __syncthreads();
#pragma unroll
    for (int k = 0; k < 16; ++k) v[k] = sm[(g + k * 4) * 65 + grp];
#pragma unroll
    for (int s = 0; s < 2; ++s) {
        const int m = 1 << s;
        const bool hi = (g & m) != 0;
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            const float o = __shfl_xor_sync(0xffffffffu, v[k], m);
            v[k] = hi ? (o - v[k]) : (v[k] + o);
        }
    }
#pragma unroll
    for (int step = 1; step < 16; step <<= 1) {
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            if (!(k & step)) {
                const float a = v[k], b = v[k | step];
                v[k] = a + b; v[k | step] = a - b;
            }
        }
    }
    const float inv = rsqrtf(4096.0f);
    float lmax = 0.f;
#pragma unroll
    for (int k = 0; k < 16; ++k) { v[k] *= inv; lmax = fmaxf(lmax, fabsf(v[k])); }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, o));
    if (lane == 0) red[wid] = lmax;
    __syncthreads();
    if (wid == 0) {
        float mx = (lane < 8) ? red[lane] : 0.f;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        if (lane == 0) red[0] = mx;
    }
    __syncthreads();
    const float mabs = red[0];
    int e = 0;
    if (mabs > 0.f) { e = (int)floorf(log2f(mabs)) - 13; if (e < -120) e = -120; if (e > 120) e = 120; }
    const float down = exp2f(-(float)e), up = exp2f((float)e);
    __half* zr = z + (size_t)row * 4096;
#pragma unroll
    for (int k = 0; k < 16; ++k) zr[grp * 64 + g + k * 4] = __float2half_rn(v[k] * down);
    if (tid == 0) rowscale[row] = up;
}

struct Rotated { const int8_t *sign,*paley; int H,P; bool pow2; };          // rotation of one dense matrix's input
struct MoeShape { int streams,dim,shared_hidden; float eps,routed_scale,clamp,max_forget; };
template<int NEXP> struct MoeWeights {
    const u16 *read_in,*norm_in,*gate; HalfMatrix down,up; const float* bias; const u16* norm_latent;
    const u16 *read_mid,*norm_mid,*write_logit,*keep_logit; DenseWeight w1,w2; Rotated r1,r2;
    ExpertTable<NEXP>* experts; Tables tables; int layer;
};
struct MoeWork {                                                           // rows: n tokens. z: max(dim,shared_hidden) wide
    u16 *mix,*x; __half* z; float *zs,*logits; u16* ids; float* weight; u16 *latent,*latent_sum,*latent_norm,*routed,*hidden,*shared; Work e; int* miss_count; Missing* miss; cudaEvent_t routed_at;   // miss_count, miss: host-mapped, valid once routed_at has completed
};
// Every call takes the stream it launches on; there is no default on purpose.
#include "route_small.cuh"
template<class EXPERTS> struct MoeFfn {
    EXPERTS e; MoeShape c; bool small=false;                               // small: at most 8 tokens. Routing in two launches, the shared expert in the dense decode kernel (vf_dense_shared_rows() tokens per launch)
    static constexpr int NEXP=EXPERTS::NEXP, TOPK=EXPERTS::TOPK, LAT=EXPERTS::LAT;
    typedef MoeWeights<NEXP> W; typedef cudaStream_t St;
    // before attention
    void read_in(int n,const u16* streams,const W& w,const MoeWork& k,St st) const { vf_residual_read(streams,w.read_in,k.mix,n,c.streams,c.dim,st); vf_rms_norm(k.mix,w.norm_in,k.x,n,c.dim,c.eps,st); }
    void router(int n,const W& w,const MoeWork& k,St st) const { float_linear(k.x,w.gate,k.logits,n,NEXP,c.dim,st); route_topk<NEXP,TOPK><<<(n+7)/8,256,0,st>>>(k.logits,w.bias,c.routed_scale,k.ids,k.weight,n); }
    void down(int n,const W& w,const MoeWork& k,St st) const { half_activations(k.x,k.z,k.zs,n,c.dim,st); half_linear<OutBf16>(w.down,k.z,k.zs,k.latent,n,st); }
    void schedule(int n,const W& w,const MoeWork& k,St st) const {
        e.schedule(n,k.ids,k.e,st,w.experts->dev); find_missing<NEXP><<<1,NEXP,0,st>>>(k.e.hist,w.experts->dev,w.layer,k.miss_count,k.miss); CK(cudaEventRecord(k.routed_at,st)); }
    static void setup() { route_small_setup<NEXP,TOPK>(); }                // once per GPU
    void route(int n,const u16* streams,const W& w,const MoeWork& k,St st) const {
        if(small&&n<=ROUTE_SMALL) { route_small<NEXP,TOPK>(n,streams,w,k,c,EXPERTS::slots(n),st); CK(cudaEventRecord(k.routed_at,st)); return; }
        read_in(n,streams,w,k,st); router(n,w,k,st); down(n,w,k,st); schedule(n,w,k,st); }
    // Experts of the last route() that still have no pointer. Waits for route() on the host, except when the whole layer is on the GPU.
    std::vector<int> missing(const W& w,const MoeWork& k) const {
        std::vector<int> m; if(!w.experts->nulls) return m;
        CK(cudaEventSynchronize(k.routed_at)); for(int i=0;i<*k.miss_count;++i) if(!w.experts->host[k.miss[i].expert]) m.push_back(k.miss[i].expert);
        return m;
    }
    // Launches nothing and returns false while an expert these tokens need has no pointer.
    [[nodiscard]] bool experts(int n,const W& w,const MoeWork& k,St st) const {
        if(!missing(w,k).empty()) return false;
        const u8* const* p=w.experts->dev; e.rot1(n,k.latent,k.e,st); e.w1(p,w.tables,k.e,st); e.rot2(n,k.e,st); e.w2(p,w.tables,k.e,st); e.sum(n,k.weight,k.e,k.latent_sum,st); return true;
    }
    [[nodiscard]] bool routed_fused(int n,const W& w,const MoeWork& k,St st) const {
        if(!missing(w,k).empty()) return false;
        const u8* const* p=w.experts->dev; e.rot1(n,k.latent,k.e,st); e.w1(p,w.tables,k.e,st); e.rot2(n,k.e,st); e.w2(p,w.tables,k.e,st);
        if (LAT == 768) {
            moe_sum_norm_half_kernel<<<n, 256, 0, st>>>(k.e.y, k.e.where, k.weight, w.norm_latent, k.z, k.zs, TOPK, LAT, c.eps);
            half_linear<OutBf16>(w.up, k.z, k.zs, k.routed, n, st);
        } else {
            e.sum(n,k.weight,k.e,k.latent_sum,st); norm_latent(n,w,k,st); up(n,w,k,st);
        }
        return true;
    }
    [[nodiscard]] bool experts_split(int n,const W& w,const MoeWork& k,St st,bool w1_hot_done,bool has_cold,cudaEvent_t ev_w1,cudaEvent_t ev_w2) const {
        if(!missing(w,k).empty()) return false;
        const u8* const* p=w.experts->dev; const bool t1=(n<=8);
        if(!has_cold) {
            if(!w1_hot_done) { e.rot1(n,k.latent,k.e,st); e.w1_fast(p,w.tables,k.e,st,t1); }
            e.rot2(n,k.e,st); e.w2_fast(p,w.tables,k.e,st,t1);
        } else {
            if(!w1_hot_done) { e.rot1(n,k.latent,k.e,st); e.w1_hot(p,w.tables,k.e,st,t1); }
            if(ev_w1) CK(cudaStreamWaitEvent(st,ev_w1,0));
            e.w1_cold(p,w.tables,k.e,st,t1);
            e.rot2(n,k.e,st);
            e.w2_hot(p,w.tables,k.e,st,t1);
            if(ev_w2) CK(cudaStreamWaitEvent(st,ev_w2,0));
            e.w2_cold(p,w.tables,k.e,st,t1);
        }
        return true;
    }
    [[nodiscard]] bool routed_split_fused(int n,const W& w,const MoeWork& k,St st,bool w1_hot_done,bool has_cold,cudaEvent_t ev_w1,cudaEvent_t ev_w2) const {
        if(!experts_split(n,w,k,st,w1_hot_done,has_cold,ev_w1,ev_w2)) return false;
        if (LAT == 768) {
            moe_sum_norm_half_kernel<<<n, 256, 0, st>>>(k.e.y, k.e.where, k.weight, w.norm_latent, k.z, k.zs, TOPK, LAT, c.eps);
            half_linear<OutBf16>(w.up, k.z, k.zs, k.routed, n, st);
        } else {
            e.sum(n,k.weight,k.e,k.latent_sum,st); norm_latent(n,w,k,st); up(n,w,k,st);
        }
        return true;
    }
    void norm_latent(int n,const W& w,const MoeWork& k,St st) const { vf_rms_norm(k.latent_sum,w.norm_latent,k.latent_norm,n,LAT,c.eps,st); }
    void up(int n,const W& w,const MoeWork& k,St st) const { half_activations(k.latent_norm,k.z,k.zs,n,LAT,st); half_linear<OutBf16>(w.up,k.z,k.zs,k.routed,n,st); }
    // after the attention write
    void read_mid(int n,const u16* streams,const W& w,const MoeWork& k,St st) const { vf_residual_read(streams,w.read_mid,k.mix,n,c.streams,c.dim,st); vf_rms_norm(k.mix,w.norm_mid,k.x,n,c.dim,c.eps,st); }
    void dense(int n,const u16* x,const DenseWeight& a,const Rotated& r,u16* y,const MoeWork& k,St st) const {
        vf_dense_rotate_launch(x,k.z,k.zs,n,a.cols,r.sign,r.paley,r.H,r.P,r.pow2,st);
        if(!small) { vf_dense_prefill_launch(a,k.z,k.zs,y,n,false,-1,0,st); return; }
        const int g=vf_dense_shared_rows(); if(g>4&&n>4) ++vf_shared_together;
        for(int i=0;i<n;i+=g) vf_dense_decode_launch(a,k.z+size_t(i)*a.cols,k.zs+i,y+size_t(i)*a.rows,std::min(g,n-i),false,-1,0,st);
    }
    void dense_after_rot(int n,const DenseWeight& a,u16* y,const MoeWork& k,St st) const {
        if(!small) { vf_dense_prefill_launch(a,k.z,k.zs,y,n,false,-1,0,st); return; }
        const int g=vf_dense_shared_rows(); if(g>4&&n>4) ++vf_shared_together;
        for(int i=0;i<n;i+=g) vf_dense_decode_launch(a,k.z+size_t(i)*a.cols,k.zs+i,y+size_t(i)*a.rows,std::min(g,n-i),false,-1,0,st);
    }
    void shared1(int n,const W& w,const MoeWork& k,St st) const { dense(n,k.x,w.w1,w.r1,k.hidden,k,st); }
    void shared_act(int n,const MoeWork& k,St st) const { vf_clamped_relu2(k.hidden,k.hidden,size_t(n)*c.shared_hidden,c.clamp,false,st); }
    void shared2(int n,const W& w,const MoeWork& k,St st) const { dense(n,k.hidden,w.w2,w.r2,k.shared,k,st); }
    void shared_fused(int n,const u16* streams,const W& w,const MoeWork& k,St st) const {
        if (c.streams == 3 && c.dim == 3072 && !w.r1.pow2 && w.r1.H == 256 && w.r1.P == 12) {
            moe_read_norm_rot_3072_p12_kernel<<<n, 384, 0, st>>>(streams, w.read_mid, w.norm_mid, c.eps, w.r1.sign, w.r1.paley, k.z, k.zs);
            dense_after_rot(n, w.w1, k.hidden, k, st);
        } else {
            read_mid(n, streams, w, k, st); shared1(n, w, k, st);
        }
        if (c.shared_hidden == 4096 && w.r2.pow2 && w.r2.H == 64 && w.r2.P == 64) {
            moe_relu2_rot_4096_p64_kernel<<<n, 256, 0, st>>>(k.hidden, c.clamp, w.r2.sign, k.z, k.zs);
            dense_after_rot(n, w.w2, k.shared, k, st);
        } else {
            shared_act(n, k, st); shared2(n, w, k, st);
        }
    }
    void write(int n,const u16* streams,const W& w,const MoeWork& k,u16* out,St st) const {    // out may be streams
        residual_write2<<<dim3((c.dim+255)/256,n),256,0,st>>>(streams,k.routed,k.shared,w.write_logit,w.keep_logit,c.max_forget,out,c.streams,c.dim);
    }
    // Launches in route() + finish(): 2 read_in, 2 router, 2 down, 4 schedule+missing, 6 experts, 1 norm, 2 up, 2 read_mid, 5 shared expert, 1 write. Plus 4 memsets. small: route() is 2 launches, no memset.
    int launches(int n) const { const int g=vf_dense_shared_rows(); return 27+(small ? 2*((n+g-1)/g-1)-8 : 0); }
    [[nodiscard]] bool finish(int n,const u16* streams,const W& w,const MoeWork& k,u16* out,St st) const {
        if(!experts(n,w,k,st)) return false;
        norm_latent(n,w,k,st); up(n,w,k,st); read_mid(n,streams,w,k,st); shared1(n,w,k,st); shared_act(n,k,st); shared2(n,w,k,st); write(n,streams,w,k,out,st); return true;
    }
};
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
