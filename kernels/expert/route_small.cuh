#pragma once
// route() for at most ROUTE_SMALL tokens (decode) in two launches instead of ten and two memsets. Included by moe.cuh.
// 1. route_products: every block rebuilds the normalized shortcut input of all n tokens for itself (same operations and roundings as
//    vf_residual_read and vf_rms_norm), then multiplies ROWS rows of the gate or of the down projection. In FP32.
// 2. route_choose: one block picks the experts, plans the jobs and lists the missing experts.
constexpr int ROUTE_SMALL=8,ROUTE_ROWS=16,ROUTE_THREADS=256;
extern __shared__ __align__(16) u16 route_x[];                                           // [n][D] BF16
template<int NEXP,int MMAX=ROUTE_SMALL,bool EXACT=false> __global__ __launch_bounds__(ROUTE_THREADS) void route_products(const u16* streams,const u16* read_logit,const u16* norm_w,const u16* gate,
        const __half* down,const float* down_scale,int LAT,float* logits,u16* latent,int n,int S,int D,float eps) {
    static_assert(NEXP%ROUTE_ROWS==0); __shared__ float fac[VF_MAX_STREAMS],red[MMAX][8],inv[MMAX]; const int t=threadIdx.x,lane=t&31,warp=t>>5;
    if(t<S) fac[t]=bf16_value(vf_bf16_rne(vf_sigmoid(bf16_value(read_logit[t]))));
    __syncthreads();
    const int ne=EXACT ? MMAX : n;
#pragma unroll
    for(int m=0;m<MMAX;++m) if(EXACT||m<n) {
        const u16* x=streams+size_t(m)*S*D; float ss=0;
        for(int d=t;d<D;d+=ROUTE_THREADS) {
            float mix=bf16_value(x[d])*fac[0]; for(int s=1;s<S;++s) mix=fmaf(bf16_value(x[size_t(s)*D+d]),fac[s],mix);
            const u16 r=vf_bf16_rne(mix); route_x[m*D+d]=r; const float v=bf16_value(r); ss=fmaf(v,v,ss);
        }
#pragma unroll
        for(int o=16;o;o>>=1) ss+=__shfl_xor_sync(~0u,ss,o);
        if(!lane) red[m][warp]=ss;
    }
    __syncthreads();
    if(warp<ne) {                                                          // warp m finishes the norm of token m
        float v=lane<8 ? red[warp][lane] : 0.0f;
#pragma unroll
        for(int o=16;o;o>>=1) v+=__shfl_xor_sync(~0u,v,o);
        if(!lane) inv[warp]=rsqrtf(v/float(D)+eps);
    }
    __syncthreads();
#pragma unroll
    for(int m=0;m<MMAX;++m) if(EXACT||m<n) for(int d=t;d<D;d+=ROUTE_THREADS) { float v=bf16_value(route_x[m*D+d])*inv[m]; v*=bf16_value(norm_w[d]); route_x[m*D+d]=vf_bf16_rne(v); }
    __syncthreads();
    const bool is_gate=int(blockIdx.x)<NEXP/ROUTE_ROWS; const int first=blockIdx.x*ROUTE_ROWS-(is_gate ? 0 : NEXP),rows=is_gate ? NEXP : LAT;
    for(int q=0;q<ROUTE_ROWS/8;++q) {                                      // one row per warp at a time; a lane takes 4 neighbouring columns of every 128
        const int r=first+q*8+warp; if(r>=rows) break; float acc[MMAX]={};
        const u16* row=is_gate ? gate+size_t(r)*D : reinterpret_cast<const u16*>(down)+size_t(r)*D;
        for(int d=0;d<D;d+=512) {                                          // D%512==0: four .cs streaming loads in flight
            uint2 w[4];
#pragma unroll
            for(int i=0;i<4;++i) {
                const void* wp=row+d+i*128+lane*4;
                asm("ld.global.cs.v2.u32 {%0,%1}, [%2];" : "=r"(w[i].x), "=r"(w[i].y) : "l"(wp));
            }
#pragma unroll
            for(int i=0;i<4;++i) {
                float a[4]; const u32 b[4]={w[i].x&0xffff,w[i].x>>16,w[i].y&0xffff,w[i].y>>16};
                if(is_gate) {
#pragma unroll
                    for(int j=0;j<4;++j) a[j]=bf16_value(b[j]);
                } else {
#pragma unroll
                    for(int j=0;j<4;++j) { __half h; *reinterpret_cast<u16*>(&h)=u16(b[j]); a[j]=__half2float(h); }
                }
#pragma unroll
                for(int m=0;m<MMAX;++m) if(EXACT||m<n) {
                    const uint2 x=*reinterpret_cast<const uint2*>(route_x+m*D+d+i*128+lane*4);
                    acc[m]=fmaf(a[3],bf16_value(x.y>>16),fmaf(a[2],bf16_value(x.y&0xffff),fmaf(a[1],bf16_value(x.x>>16),fmaf(a[0],bf16_value(x.x&0xffff),acc[m]))));
                }
            }
        }
#pragma unroll
        for(int m=0;m<MMAX;++m) if(EXACT||m<n) {
            float v=acc[m];
#pragma unroll
            for(int o=16;o;o>>=1) v+=__shfl_xor_sync(~0u,v,o);
            if(!lane) { if(is_gate) logits[size_t(m)*NEXP+r]=v; else latent[size_t(m)*LAT+r]=bf16_bits(v*down_scale[r]); }
        }
    }
}
template<int NEXP,int TOPK> __global__ __launch_bounds__(NEXP) void route_choose(const float* logits,const float* bias,float scale,u16* ids,float* weight,int n,
        int* order,int slots,int* where,Job* jobs,Plan* plan,const u8* const* experts,int layer,int* count,Missing* list) {
    static_assert(NEXP/32>=ROUTE_SMALL&&ROUTE_SMALL*TOPK<=NEXP); __shared__ int hist[NEXP],cursor[NEXP]; const int t=threadIdx.x,m=t>>5;
    hist[t]=0; for(int i=t;i<slots;i+=NEXP) order[i]=-1;
    if(m<n) topk_row<NEXP,TOPK>(logits+size_t(m)*NEXP,bias,scale,ids+m*TOPK,weight+m*TOPK);
    __syncthreads(); const int id=t<n*TOPK ? ids[t] : -1; if(id>=0) atomicAdd(&hist[id],1);
    __syncthreads(); plan_block<NEXP>(hist,cursor,jobs,plan,experts); missing_block<NEXP>(hist,experts,layer,count,list);
    __syncthreads(); if(id>=0) { const int s=atomicAdd(&cursor[id],1); order[s]=t; where[t]=s; }
}
template<int NEXP,int TOPK> static void route_small_setup() {
    CK(cudaFuncSetAttribute(route_products<NEXP,1,true>,cudaFuncAttributeMaxDynamicSharedMemorySize,64*1024));
    CK(cudaFuncSetAttribute(route_products<NEXP,4,true>,cudaFuncAttributeMaxDynamicSharedMemorySize,64*1024));
    CK(cudaFuncSetAttribute(route_products<NEXP,4,false>,cudaFuncAttributeMaxDynamicSharedMemorySize,64*1024));
    CK(cudaFuncSetAttribute(route_products<NEXP,ROUTE_SMALL,false>,cudaFuncAttributeMaxDynamicSharedMemorySize,64*1024));
}
template<int NEXP,int TOPK> static void route_small(int n,const u16* streams,const MoeWeights<NEXP>& w,const MoeWork& k,const MoeShape& c,int slots,cudaStream_t st) {
    if(c.dim%512||c.streams>VF_MAX_STREAMS) { fprintf(stderr,"route_small: unsupported width or stream count\n"); exit(1); }
    const int gx=(NEXP+w.down.rows+ROUTE_ROWS-1)/ROUTE_ROWS; const size_t sh=size_t(n)*c.dim*2;
    if(n==1) route_products<NEXP,1,true><<<gx,ROUTE_THREADS,sh,st>>>(streams,w.read_in,w.norm_in,w.gate,w.down.w,w.down.scale,w.down.rows,k.logits,k.latent,1,c.streams,c.dim,c.eps);
    else if(n==4) route_products<NEXP,4,true><<<gx,ROUTE_THREADS,sh,st>>>(streams,w.read_in,w.norm_in,w.gate,w.down.w,w.down.scale,w.down.rows,k.logits,k.latent,4,c.streams,c.dim,c.eps);
    else if(n<4) route_products<NEXP,4,false><<<gx,ROUTE_THREADS,sh,st>>>(streams,w.read_in,w.norm_in,w.gate,w.down.w,w.down.scale,w.down.rows,k.logits,k.latent,n,c.streams,c.dim,c.eps);
    else route_products<NEXP,ROUTE_SMALL,false><<<gx,ROUTE_THREADS,sh,st>>>(streams,w.read_in,w.norm_in,w.gate,w.down.w,w.down.scale,w.down.rows,k.logits,k.latent,n,c.streams,c.dim,c.eps);
    route_choose<NEXP,TOPK><<<1,NEXP,0,st>>>(k.logits,w.bias,c.routed_scale,k.ids,k.weight,n,k.e.order,slots,k.e.where,k.e.jobs,k.e.plan,w.experts->dev,w.layer,k.miss_count,k.miss);
}
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
