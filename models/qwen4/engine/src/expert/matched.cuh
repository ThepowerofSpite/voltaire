#pragma once
// Deterministic expert grouping for Volta. Launch exactly one 256-thread
// CTA per queue, with 1..4096 slots. A lane is one original top-8 slot.
#include <cuda_runtime.h>
#include <math_constants.h>
namespace vfexpert { namespace routing {
constexpr int cta=256,warps=8,bins=257;
template<int P,bool tails>
static __device__ __forceinline__ int jobs(int n) {
    if constexpr(tails)return (n+P-1)/P;
    return n/P+n%P;
}
template<int P,bool tails>
static __device__ __forceinline__ void scatter(int first,int count,int rank,int slot,int * queue) {
    int * row=queue+1+first*P;
    if constexpr(tails) {
        row[rank]=slot;
        if(rank+1==count)
            for(int i=rank+1;i%P;++i)row[i]=-1;
    } else {
        const int full=(count/P)*P;
        if(rank<full)row[rank]=slot;
        else {
            row+=full+(rank-full)*P;
            row[0]=slot;
#pragma unroll
            for(int i=1;i<P;++i)row[i]=-1;
        }
    }
}
static __device__ __forceinline__ int inclusive(int v,int lane) {
#pragma unroll
    for(int d=1;d<32;d<<=1) {
        const int a=__shfl_up_sync(0xffffffffu,v,d);
        if(lane>=d)v+=a;
    }
    return v;
}
// Four warp histograms share one 32-bit cell per expert. Each field can
// hold all 32 lanes, so concurrent additions never carry between fields.
// One signed DP4A then reads the exact sum or a prefix of these counts.
template<int P,bool tails>
static __device__ __forceinline__ void build_decode(const int * ids,int slots,int * queue) {
    __shared__ unsigned freq[bins];
    __shared__ int start[bins],totals[warps];
    const int t=threadIdx.x,w=t>>5,l=t&31;
    freq[t]=0;
    if(!t)freq[256]=0;
    __syncthreads();
    const int id=t<slots ? ids[t] : -1;
    const int e=t>=slots ? 257 : unsigned(id)>=256u ? 256 : id;
    const unsigned equal=__match_any_sync(0xffffffffu,e);
    const int earlier=__popc(equal&((1u<<l)-1));
    if(!earlier && t<slots)atomicAdd(&freq[e],unsigned(__popc(equal))<<(8*w));
    __syncthreads();
    const int local=jobs<P,tails>(__dp4a(int(freq[t]),0x01010101,0));
    const int end=inclusive(local,l);
    if(l==31)totals[w]=end;
    __syncthreads();
    int prefix=0;
#pragma unroll
    for(int u=0;u<warps;++u)if(u<w)prefix+=totals[u];
    start[t]=prefix+end-local;
    if(t==255) {
        start[256]=prefix+end;
        const int n=__dp4a(int(freq[256]),0x01010101,0);
        queue[0]=prefix+end+jobs<P,tails>(n);
    }
    __syncthreads();
    if(t<slots) {
        const unsigned packed=freq[e];
        const int rank=__dp4a(int(packed&((1u<<(8*w))-1u)),0x01010101,earlier);
        const int n=__dp4a(int(packed),0x01010101,0);
        scatter<P,tails>(start[e],n,rank,t,queue);
    }
}
template<int P,bool tails=true>
static __global__ void schedule_decode(const int * ids,int slots,int * queue) {
    build_decode<P,tails>(ids,slots,queue);
}
template<int P,bool tails>
static __device__ __forceinline__ void build(const int * ids,int slots,int * queue) {
    static_assert(P>=2 && P<=32);
#ifdef VFEXPERT_PACKED_QUEUE
    if(slots<=128) {
        build_decode<P,tails>(ids,slots,queue);
        return;
    }
#endif
    // Consecutive chunks belong to each warp. Warp-private bins mean that
    // atomic ordering across different warps cannot change a slot's rank.
    __shared__ int prior[warps][bins],count[bins],start[bins],totals[warps];
    __shared__ unsigned short key[4096];
    const int t=threadIdx.x,w=t>>5,l=t&31;
    const int chunks=(slots+255)>>8;
    const int active=(slots+32*chunks-1)/(32*chunks);
    for(int j=t;j<active*bins;j+=cta)prior[j/bins][j%bins]=0;
    __syncthreads();
    const unsigned lower=(1u<<l)-1;
    for(int tile=0;tile<chunks;++tile) {
        const int i=(w*chunks+tile)*32+l;
        const int id=i<slots ? ids[i] : -1;
        const int e=i>=slots ? 257 : unsigned(id)>=256u ? 256 : id;
        const unsigned match=__match_any_sync(0xffffffffu,e);
        const int leader=__ffs(match)-1;
        int base=0;
        if(l==leader && i<slots)base=atomicAdd(&prior[w][e],__popc(match));
        base=__shfl_sync(0xffffffffu,base,leader);
        if(i<slots)key[i]=base+__popc(match&lower);
    }
    __syncthreads();
    // Expert-local exclusive prefixes. Include one pooled invalid bin.
    for(int e=t;e<bins;e+=cta) {
        int n=0;
#pragma unroll
        for(int u=0;u<warps;++u)if(u<active) {
            const int k=prior[u][e];
            prior[u][e]=n;
            n+=k;
        }
        count[e]=n;
    }
    const int local=jobs<P,tails>(count[t]);
    const int end=inclusive(local,l);
    if(l==31)totals[w]=end;
    __syncthreads();
    int prefix=0;
#pragma unroll
    for(int u=0;u<warps;++u)if(u<w)prefix+=totals[u];
    start[t]=prefix+end-local;
    if(t==255) {
        start[256]=prefix+end;
        queue[0]=prefix+end+jobs<P,tails>(count[256]);
    }
    __syncthreads();
    for(int tile=0;tile<chunks;++tile) {
        const int i=(w*chunks+tile)*32+l;
        if(i<slots) {
            const int e=unsigned(ids[i])<256u ? ids[i] : 256;
            const int rank=prior[w][e]+key[i];
            scatter<P,tails>(start[e],count[e],rank,i,queue);
        }
    }
}
template<int P,bool tails=true>
static __global__ void schedule(const int * ids,int slots,int * queue) {
    build<P,tails>(ids,slots,queue);
}

// Each lane owns a contiguous run of eight logits. The smallest winning lane
// and then the smallest local index implement the expected global tie break.
static __device__ __forceinline__ void select_row(const float * scores,int * ids,float * weights) {
    const int lane=threadIdx.x&31;
    float4 a=reinterpret_cast<const float4 *>(scores)[lane*2];
    float4 b=reinterpret_cast<const float4 *>(scores)[lane*2+1];
    float x[8]={a.x,a.y,a.z,a.w,b.x,b.y,b.z,b.w};
    float z=0.f,hi=0.f,my_weight=0.f;
#pragma unroll
    for(int j=0;j<8;++j) {
        float best=-CUDART_INF_F;
        int id=256;
#pragma unroll
        for(int r=0;r<8;++r)if(x[r]>best) {
            best=x[r];id=8*lane+r;
        }
        float maximum=best;
#pragma unroll
        for(int d=16;d>0;d>>=1)
            maximum=fmaxf(maximum,__shfl_xor_sync(0xffffffffu,maximum,d));
        const int winner=__ffs(__ballot_sync(0xffffffffu,best==maximum))-1;
        const int chosen=__shfl_sync(0xffffffffu,id,winner);
        const float value=__shfl_sync(0xffffffffu,best,winner);
        if(lane==j)ids[j]=chosen;
#pragma unroll
        for(int r=0;r<8;++r)if(chosen==8*lane+r)x[r]=-CUDART_INF_F;
        if(!j)hi=value;
        const float v=expf(value-hi);
        z+=v;
        if(lane==j)my_weight=v;
    }
    if(lane<8)weights[lane]=my_weight/z;
}
static __global__ void top8(const float * scores,int * ids,float * weights) {
    const int row=blockIdx.x;
    select_row(scores+256*row,ids+8*row,weights+8*row);
}
template<int P,bool tails=true,bool packed=false>
static __global__ void top8_queue(const float * scores,int * ids,float * weights,int n,int * queue) {
    // Fused decode only. One CTA covers up to 16 rows with a stable queue.
    __shared__ int route[128];
    const int t=threadIdx.x;
    for(int row=t>>5;row<n;row+=warps)
        select_row(scores+256*row,route+8*row,weights+8*row);
    __syncthreads();
    if(t<n*8)ids[t]=route[t];
    if constexpr(packed)build_decode<P,tails>(route,n*8,queue);
    else build<P,tails>(route,n*8,queue);
}
} } // namespace vfexpert::routing
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
