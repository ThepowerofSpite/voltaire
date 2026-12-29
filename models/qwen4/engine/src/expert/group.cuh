#pragma once
// Included in vfexpert::detail. Jobs can execute in any order because each
// selected route owns a distinct output slice and there is no cross-slot sum.
static_assert(VFEXPERT_GROUP==2 || VFEXPERT_GROUP==4 || VFEXPERT_GROUP==8);
constexpr int group_factor=VFEXPERT_GROUP;
#ifdef VFEXPERT_GROUP_MIN
constexpr int group_min=VFEXPERT_GROUP_MIN;
#elif defined(VFEXPERT_ADAPTIVE)
constexpr int group_min=4;
#else
constexpr int group_min=group_factor==2 ? 8 : 32;
#endif
static_assert(group_min>=1 && group_min<=max_tokens);
constexpr size_t queue_bytes(int n) {
    return n<group_min ? 0 : sizeof(int)*(1+size_t(n)*8*group_factor);
}
#ifdef VFEXPERT_ADAPTIVE
#ifdef VFEXPERT_TAILS
constexpr int small_factor=group_factor==2 ? 2 : 4;
#else
constexpr int small_factor=2;
#endif
#else
constexpr int small_factor=group_factor;
#endif
template<int P>
static __device__ __forceinline__ void make_queue(const int * ids,int slots,int * queue) {
#ifdef VFEXPERT_WARP_QUEUE
#ifdef VFEXPERT_TAILS
    ::vfexpert::routing::build<P,true>(ids,slots,queue);
#else
    ::vfexpert::routing::build<P,false>(ids,slots,queue);
#endif
#else
    // One CTA, bounded to 8*512 rows. Bin 256 collects skipped IDs.
    __shared__ int counts[257], start[257], key[8*max_tokens], jobs;
    const int t=threadIdx.x;
    if (t==0) jobs=0;
    for (int e=t;e<257;e+=blockDim.x) counts[e]=0;
    __syncthreads();
    for (int i=t;i<slots;i+=blockDim.x) {
        int e=ids[i];
        if (unsigned(e)>=256u) e=256;
        const int j=atomicAdd(counts+e,1);
        key[i]=(e<<16)|j;
    }
    __syncthreads();
    for (int e=t;e<257;e+=blockDim.x) {
        const int n=counts[e];
#ifdef VFEXPERT_TAILS
        const int k=(n+P-1)/P;
#else
        const int k=n/P+n%P;
#endif
        if (n) start[e]=atomicAdd(&jobs,k);
    }
    __syncthreads();
    if (t==0) queue[0]=jobs;
    for (int i=t;i<slots;i+=blockDim.x) {
        const int e=key[i]>>16,rank=key[i]&65535;
#ifdef VFEXPERT_TAILS
        int * row=queue+1+P*start[e];
        row[rank]=i;
        if (rank+1==counts[e]) {
            for (int j=rank+1;j%P!=0;++j) row[j]=-1;
        }
#else
        const int full=counts[e]/P;
        if (rank<full*P) {
            queue[1+P*start[e]+rank]=i;
        } else {
            int * row=queue+1+P*(start[e]+full+rank-full*P);
            row[0]=i;
            row[1]=-1;
        }
#endif
    }
#endif
}
static __global__ void schedule(const int * ids,int slots,int * queue) {
    if constexpr (small_factor!=group_factor) {
        if (slots<=16*8) {
            make_queue<small_factor>(ids,slots,queue);
            return;
        }
    }
    make_queue<group_factor>(ids,slots,queue);
}
template<class T,int K,bool fused,int n,int TP=1>
static __device__ __forceinline__ void group_rows(
        const void * w,const void * gate,const Q8 * x,const int * ids,float * out,const int * jobs) {
    static_assert((TP==1 || TP==2) && (K==2048 || K==512/TP));
    constexpr int width=K==2048 ? 32 : K/32, M=K==2048 ? 512/TP : 2048;
    const int lane=threadIdx.x%width, row=blockIdx.x*(threads/width)+threadIdx.x/width;
    const int expert=ids[jobs[0]];
    float u[n]={},a[n]={};
    if (unsigned(expert)<256u) {
        const int base=expert*(4096/TP)+row*(K/256);
#pragma unroll
        for (int i=lane;i<K/32;i+=width) {
#pragma unroll
            for (int j=0;j<n;++j) {
                int slot=jobs[j];
#ifdef VFEXPERT_TAILS
                if constexpr (n>=4) slot=slot<0 ? 0 : slot;
#endif
                const int input=K==2048 ? slot/8 : slot;
                const Q8 & y=x[input*(K/32)+i];
                u[j]+=partial<T,TP>(w,base+i/8,i&7,y);
                if constexpr (fused) a[j]+=partial<T,TP>(gate,base+i/8,i&7,y);
            }
        }
#pragma unroll
        for (int j=0;j<n;++j) {
            u[j]=reduce<width>(u[j]);
            if constexpr (fused) a[j]=reduce<width>(a[j]);
        }
    }
    if (lane==0) {
#pragma unroll
        for (int j=0;j<n;++j) {
#ifdef VFEXPERT_TAILS
            if constexpr (n>=4) if (jobs[j]<0) continue;
#endif
            if constexpr (fused) u[j]=silu_mul(a[j],u[j]);
            out[jobs[j]*M+row]=u[j];
        }
    }
}
template<class T,int K,bool fused,int P,int TP=1>
static __global__ __launch_bounds__(threads) void grouped(
        const void * w,const void * gate,const Q8 * x,const int * ids,float * out,const int * queue) {
    const int count=queue[0];
    for (int i=blockIdx.y;i<count;i+=gridDim.y) {
        const int * work=queue+1+P*i;
        if (work[1]<0) {
            group_rows<T,K,fused,1,TP>(w,gate,x,ids,out,work);
            continue;
        }
#ifdef VFEXPERT_TAILS
        if constexpr (P>=4) {
            if (work[2]<0) {
                group_rows<T,K,fused,2,TP>(w,gate,x,ids,out,work);
                continue;
            }
        }
        if constexpr (P>=8) {
            if (work[4]<0) {
                group_rows<T,K,fused,4,TP>(w,gate,x,ids,out,work);
                continue;
            }
        }
#endif
        group_rows<T,K,fused,P,TP>(w,gate,x,ids,out,work);
    }
}
template<class T,int K,bool fused>
static inline void submit(dim3 grid,cudaStream_t stream,const void * w,const void * gate,
                          const Q8 * x,const int * ids,float * out,const int * queue) {
    if constexpr (fused || K==512) {
        if (queue) {
            if constexpr (small_factor!=group_factor) {
                if (grid.y<=16*8) {
                    grid.y/=small_factor;
                    grouped<T,K,fused,small_factor><<<grid,threads,0,stream>>>(w,gate,x,ids,out,queue);
                    return;
                }
            }
            grid.y/=group_factor;
            grouped<T,K,fused,group_factor><<<grid,threads,0,stream>>>(w,gate,x,ids,out,queue);
            return;
        }
    }
    project<T,K,fused><<<grid,threads,0,stream>>>(w,gate,x,ids,out);
}
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
