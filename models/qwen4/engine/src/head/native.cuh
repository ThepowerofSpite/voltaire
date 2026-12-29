#pragma once
#include "tensor_head.cuh"
// Strict greedy output selection. Build once before graph capture, then use
// predict, verify and merge on the engine stream. Input must be the final
// F32 hidden vector that would otherwise go to vf::mm or vf::expand::mat.
namespace vfnativehead {
using vfhead::K;
using vfhead::V;
using vfhead::blocks;
using vfhead::View;
using vfhead::Meta;
using vf::Byte;
using vf::require;
constexpr int half_rows=V/2;
struct alignas(8) Winner{float score;int id;};
static_assert(sizeof(Winner)==8);
inline vf::Weight host_slice(vf::Weight w,int rank){
    require(w.type==14&&w.k==K&&w.m==V&&w.l==1&&rank>=0&&rank<=1&&w.host,"split output weight");
    w.dev=nullptr;w.m=half_rows;w.bytes/=2;
    w.host+=w.bytes*rank;
    return w;
}
namespace ops {
static __global__ void ones(float* d){d[blockIdx.x*256+threadIdx.x]=1.f;}
static __global__ void import_bound(const float* src,float* dst,int n){
    if(threadIdx.x<n)dst[threadIdx.x]=src[threadIdx.x];
}
static __global__ void stage(View v){
    int n=blockIdx.y,r=blockIdx.x;
    int lane=threadIdx.x&31,warp=threadIdx.x>>5;
    float a=-CUDART_INF_F;int k=V;
    for(int i=r*256+threadIdx.x;i<v.rows;i+=blocks*256){
        float x=v.score[n*v.rows+i];
        if(x>a||(x==a&&i<k)){k=i;a=x;}
    }
    vf::max_pair(a,k);
    __shared__ float val[8];__shared__ int id[8];
    if(!lane){val[warp]=a;id[warp]=k;}
    __syncthreads();
    if(!warp){
        a=lane<8?val[lane]:-CUDART_INF_F;
        k=lane<8?id[lane]:V;
        vf::max_pair(a,k);
        if(!lane){v.index[n*blocks+r]=k;v.value[n*blocks+r]=a;}
    }
}
static __global__ void choose(View v){
    int n=blockIdx.x,t=threadIdx.x;
    float a=-CUDART_INF_F,a2=-CUDART_INF_F;int k=V;
    #pragma unroll
    for(int j=t;j<blocks;j+=32){
        float x=v.value[n*blocks+j];int i=v.index[n*blocks+j];
        if(x>a||(x==a&&i<k)){a2=a;k=i;a=x;}
        else if(x>a2){a2=x;}
    }
    float best=a;int best_k=k;
    vf::max_pair(best,best_k);
    int win_k=__shfl_sync(0xffffffffu,best_k,0);
    float s2=(k!=win_k)?a:-CUDART_INF_F;
    s2=vf::warpMax(fmaxf(s2,a2));
    if(!t){
        v.pivot[n]=best_k<v.rows?best_k:0;
        if(v.second)v.second[n]=s2;
    }
}
static __global__ void finish(View v,int first,Winner* output,float* second_out=nullptr){
    int n=blockIdx.x,t=threadIdx.x;
    int k=V;float a=-CUDART_INF_F,a2=-CUDART_INF_F;
    #pragma unroll
    for(int j=t;j<blocks;j+=32){
        int i=v.index[n*blocks+j];
        float x=v.value[n*blocks+j];
        if(x>a||(x==a&&i<k)){a2=a;a=x;k=i;}
        else if(x>a2){a2=x;}
        if(v.second_block)a2=fmaxf(a2,v.second_block[n*blocks+j]);
    }
    float best=a;int best_k=k;
    vf::max_pair(best,best_k);
    int win_k=__shfl_sync(0xffffffffu,best_k,0);
    float s2=(k!=win_k)?a:-CUDART_INF_F;
    s2=vf::warpMax(fmaxf(s2,a2));
    if(!t){
        output[n]={best,best_k+first};
        if(second_out)second_out[n]=fmaxf(s2,v.second?v.second[n]:-CUDART_INF_F);
    }
}
static __global__ void merge(const Winner* local,const Winner* peer,int n,int* winners,float* scores,
                             const float* local_s2=nullptr,const float* peer_s2=nullptr,float* margins=nullptr){
    int i=threadIdx.x;
    if(i<n){
        Winner a=local[i];
        float s2=local_s2?local_s2[i]:-CUDART_INF_F;
        if(peer){
            Winner b=peer[i];
            float bs2=peer_s2?peer_s2[i]:-CUDART_INF_F;
            if(b.score>a.score||(b.score==a.score&&b.id<a.id)){
                s2=fmaxf(a.score,fmaxf(s2,bs2));
                a=b;
            }else{
                s2=fmaxf(b.score,fmaxf(s2,bs2));
            }
        }
        winners[i]=a.id;
        if(scores)scores[i]=a.score;
        if(margins)margins[i]=a.score-s2;
    }
}
} // ops
// Bits=4, eta=1 for strict selection. Bits=2, eta<1 is suitable only for
// optional proposals whose accepted tokens will be checked by a strict target.
template<int Bits=4,bool Direct=true>
struct Head {
    static_assert(Bits==2||Bits==4);
    View v{};
    Winner* output=nullptr;
    float* second_out=nullptr;
    float* bound_copy=nullptr;
    int limit=0,first=0;
    bool expanded=false;
    // rank = -1 for full vocabulary. For rank = 0 or 1, a full original
    // matrix or the corresponding locally resident half are both accepted.
    template<class Arena>
    void prepare(cudaStream_t s,Arena& mem,const vf::Weight& w,int rank,int max_n){
        require(!limit&&rank>=-1&&rank<=1&&max_n>0&&max_n<=64,"head limits");
        expanded=w.type==vf::expand::tag+14;
        require(w.dev&&(expanded||w.type==14)&&w.l==1&&w.k==K,"head requires native raw or expanded Q6_K");
        limit=max_n;first=rank<0?0:rank*half_rows;
        int rows=rank<0?V:half_rows;
        require(w.m==V||w.m==rows,"vocabulary slice shape");
        int base=w.m==V?first:0;
        auto* payload=static_cast<const Byte*>(w.dev);
        v.w=payload+std::size_t(base)*(expanded?K:1680);
        if(expanded)v.scales=reinterpret_cast<const float*>(payload+std::size_t(w.m)*K)+base*128;
        v.rows=v.list_pitch=rows;
        v.code=mem.template data<unsigned>(std::size_t(rows)*(K*Bits/32));
        v.row=mem.template data<Meta>(rows);v.diag=mem.template data<float>(K);
        v.qx=mem.template data<vf::QuantRow>(64*limit);
        v.qz=mem.template data<int>(((limit+15)/16)*16*(K/2));
        v.in=mem.template data<Meta>(limit);
        v.score=mem.template data<float>(rows*limit);v.radius=mem.template data<float>(rows*limit);
        v.index=mem.template data<int>(blocks*limit);v.value=mem.template data<float>(blocks*limit);
        v.pivot=mem.template data<int>(limit);v.lower=mem.template data<float>(limit);
        v.count=mem.template data<int>(limit);v.list=mem.template data<int>(rows*limit);
        v.second=mem.template data<float>(limit);
        v.second_block=mem.template data<float>(blocks*limit);
        output=mem.template data<Winner>(limit);
        second_out=mem.template data<float>(limit);
        if(rank>=0)bound_copy=mem.template data<float>(limit);
        ops::ones<<<K/256,256,0,s>>>(v.diag);
        if(expanded)vfhead::detail::project<false,true,Bits,true,(Direct?10-Bits:0)><<<rows,256,0,s>>>(v,true);
        else vfhead::detail::project<false,false,Bits,true,(Direct?10-Bits:0)><<<rows,256,0,s>>>(v,true);
    }
    const float* predict(cudaStream_t s,int n,const float* x)const{
        require(n>0&&n<=limit&&x,"head input");
        vf::aq<<<8*n,256,0,s>>>(x,v.qx,n*64);
        vfhead::detail::project<true,false,Bits,true><<<n,256,0,s>>>(v,true);
        // Never read uninitialized slots from a partially filled final tile.
        // A final partial second octet can mirror its first live query.
        // This keeps 9..15 and 25..31 from rereading the weight tile.
        int pairs=(n+7)/16;
        if(pairs)vhtensor::hm::screen<Bits,2,1,Direct><<<dim3(v.rows/128,pairs),128,0,s>>>(v,n,1.f/K);
        if(n>pairs*16){
            View tail=v;
            int skip=pairs*16;
            tail.qz+=skip*(K/2);tail.in+=skip;
            tail.score+=skip*v.rows;tail.radius+=skip*v.rows;
            vhtensor::hm::screen<Bits,1,2,Direct><<<v.rows/128,128,0,s>>>(tail,n-skip,1.f/K);
        }
        ops::stage<<<dim3(blocks,n),256,0,s>>>(v);
        ops::choose<<<n,32,0,s>>>(v);
        if(expanded)vfhead::detail::anchor<true><<<n,32,0,s>>>(v);
        else vfhead::detail::anchor<false><<<n,32,0,s>>>(v);
        return v.lower;
    }
    // Optional peer lower must be a stable readable device array, valid
    // through completion of filter. Its values are exact logits of this same
    // input evaluated by the other shard. Missing it only changes the work.
    const Winner* verify(cudaStream_t s,int n,const float* peer_lower=nullptr,float eta=1.f)const{
        require(n>0&&n<=limit&&eta>0.f&&eta<=1.f&&(Bits==2||eta==1.f),"head verification");
        vfhead::detail::filter<<<dim3(v.rows/256,n),256,0,s>>>(v,eta,peer_lower);
        dim3 grid(blocks,n);
        if(expanded)vfhead::detail::rerank<true><<<grid,256,0,s>>>(v);
        else vfhead::detail::rerank<false><<<grid,256,0,s>>>(v);
        ops::finish<<<n,32,0,s>>>(v,first,output,second_out);
        return output;
    }
    // Call after the peer predict event. Peer storage may not be reused
    // until import_bound completes. The subsequent pair exchange ensures it
    // when both streams join before starting the next prediction.
    const Winner* verify_peer(cudaStream_t s,int n,const float* remote,float eta=1.f)const{
        require(bound_copy&&remote&&n>0&&n<=limit,"peer lower copy");
        ops::import_bound<<<1,64,0,s>>>(remote,bound_copy,n);
        return verify(s,n,bound_copy,eta);
    }
    void merge(cudaStream_t s,int n,const Winner* peer,int* winners,float* scores=nullptr,
               const float* peer_second=nullptr,float* margins=nullptr)const{
        require(n>0&&n<=limit&&winners&&(v.rows==V?!peer:peer!=nullptr),"head merge");
        ops::merge<<<1,64,0,s>>>(output,peer,n,winners,scores,second_out,peer_second,margins);
    }
    void select(cudaStream_t s,int n,const float* x,int* winners,float* scores=nullptr,float eta=1.f)const{
        require(v.rows==V,"full-vocabulary select");
        predict(s,n,x);verify(s,n,nullptr,eta);merge(s,n,nullptr,winners,scores);
    }
};
} // vfnativehead
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
