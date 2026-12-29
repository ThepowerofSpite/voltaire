#pragma once
// Greedy only. The original Q6 payload or the native expanded payload stays
// resident. The screen is a separately allocated 2/4-bit integer projection.
#include "../ops.cuh"
#include "../expand.cuh"
namespace vfhead {
using vf::Byte;
using vf::QuantRow;
constexpr int V=248320,K=2048,blocks=128;
#ifndef VF_HEAD_CAP
constexpr int cap=8192;
#else
constexpr int cap=VF_HEAD_CAP;
static_assert(cap>=1&&cap<=V);
#endif
struct Meta {float scale,error,norm,aux;};
struct View {
    const Byte* w;
    unsigned* code;
    Meta* row;
    float* diag;
    QuantRow* qx;
    int* qz;
    Meta* in;
    float* score;
    float* radius;
    int* index;
    float* value;
    int* pivot;
    float* lower;
    int* count;
    int* list;
    int* win;
    float* exact;
    const float* scales=nullptr; // optional subview into an expanded payload
    int rows=V;
    int list_pitch=cap;
    float* second=nullptr;       // optional per-query screen runner-up score
    float* second_block=nullptr; // optional [limit*blocks] exact runner-up per rerank block
};
constexpr std::size_t code_bytes(int bits){return std::size_t(V)*(K/8)*bits;}
constexpr std::size_t metadata_bytes(){return std::size_t(V)*sizeof(Meta)+K*sizeof(float);}
namespace detail {
static __device__ __forceinline__ float reduce(float x,float* tmp){
    int t=threadIdx.x;
    x=vf::warpSum(x);
    if(!(t&31))tmp[t/32]=x;
    __syncthreads();
    x=vf::warpSum((t&31)<8?tmp[t&31]:0.f);
    __syncthreads();
    return x;
}
static __device__ __forceinline__ float maxval(float x,float* tmp){
    int t=threadIdx.x;
    x=vf::warpMax(x);
    if(!(t&31))tmp[t/32]=x;
    __syncthreads();
    x=vf::warpMax((t&31)<8?tmp[t&31]:0.f);
    __syncthreads();
    return x;
}
static __device__ __forceinline__ unsigned scramble(unsigned j){
    unsigned a=j+0x9e3779b9u;
    a=(a^(a>>16))*0x7feb352du;
    a=(a^(a>>15))*0x846ca68bu;
    return a^(a>>16);
}
template<bool X,bool Expanded>
static __device__ __forceinline__ float source(View v,int row,int j){
    if constexpr(X){
        auto& q=v.qx[row*64+j/32];
        return q.d*float(reinterpret_cast<const signed char*>(q.q)[j&31]);
    }else if constexpr(Expanded){
        int i=row*K+j;
        auto* scale=v.scales?v.scales:reinterpret_cast<const float*>(v.w+std::size_t(V)*K);
        return scale[i/16]*float(int(static_cast<signed char>(v.w[i])));
    }else{
        auto p=vf::expand::unpack<14>(v.w,row*K+j);
        return p.a*p.q;
    }
}
static __device__ __forceinline__ int code(float x,float step,int l){
    return step>0.f?max(0,min(l,__float2int_rd(.5f*(x/step+float(l+1))))):0;
}
// All warps must take the same branch. The unnormalized Hadamard transform
// introduces a shared factor of 2048, removed once when scoring.
template<bool X,bool Expanded,int Bits,bool Matrix=false,int Rotate=0>
static __global__ void project(View v,bool walsh){
    constexpr int L=(1<<Bits)-1,P=8/Bits,W=K/(4*P);
    int row=blockIdx.x,l=threadIdx.x;
    __shared__ float mem[K];
    __shared__ float tmp[8];
    float a[8];
    #pragma unroll
    for(int i=0;i<8;++i){
        int j=l+256*i;
        float x=source<X,Expanded>(v,row,j);
        x=X?x/v.diag[j]:x*v.diag[j];
        a[i]=(walsh&&(scramble(j)&1))?-x:x;
    }
    if(walsh){
        #pragma unroll
        for(int d=1;d<8;d*=2){
            #pragma unroll
            for(int i=0;i<8;++i)if(!(i&d)){
                float left=a[i],right=a[i+d];
                a[i]=left+right;a[i+d]=left-right;
            }
        }
        #pragma unroll
        for(int d=1;d<32;d*=2){
            #pragma unroll
            for(int i=0;i<8;++i){
                float other=__shfl_xor_sync(0xffffffffu,a[i],d);
                a[i]=(l&d)?other-a[i]:a[i]+other;
            }
        }
        #pragma unroll
        for(int i=0;i<8;++i)mem[l+256*i]=a[i];
        __syncthreads();
        // Transpose the warp number into a lane dimension for the final
        // three butterfly levels, then restore ordinary contiguous order.
        int k=(l&7)*32+(l>>3);
        #pragma unroll
        for(int i=0;i<8;++i)a[i]=mem[k+256*i];
        #pragma unroll
        for(int d=1;d<8;d*=2){
            #pragma unroll
            for(int i=0;i<8;++i){
                float other=__shfl_xor_sync(0xffffffffu,a[i],d);
                a[i]=(l&d)?other-a[i]:a[i]+other;
            }
        }
        __syncthreads();
        #pragma unroll
        for(int i=0;i<8;++i)mem[k+256*i]=a[i];
        __syncthreads();
        #pragma unroll
        for(int i=0;i<8;++i)a[i]=mem[l+256*i];
    }
    float sq=0.f,high=0.f;
    #pragma unroll
    for(int i=0;i<8;++i){sq=fmaf(a[i],a[i],sq);high=fmaxf(high,fabsf(a[i]));}
    float norm=sqrtf(reduce(sq,tmp));
    float step;
    if constexpr(X)step=maxval(high,tmp)/127.f;
    else {
        step=norm*(Bits==2?.50f:.17f)*.02209708691207961f;
        #pragma unroll 1
        for(int it=0;it<5;++it){
            float num=0.f,den=0.f;
            #pragma unroll
            for(int i=0;i<8;++i){
                int q=2*code(a[i],step,L)-L;
                num=fmaf(a[i],float(q),num);
                den+=q*q;
            }
            float dot=reduce(num,tmp);
            step=fmaxf(0.f,dot/reduce(den,tmp));
        }
    }
    float err=0.f,aux=0.f;
    unsigned char* digit=reinterpret_cast<unsigned char*>(mem);
    #pragma unroll
    for(int i=0;i<8;++i){
        int j=l+256*i,q;
        if constexpr(X){
            q=step>0.f?max(-127,min(127,__float2int_rn(a[i]/step))):0;
            if constexpr(Matrix){
                int dst=(row/8)*K*8+(j/8)*64+(row&7)*8+(j&7);
                reinterpret_cast<half*>(v.qz)[dst]=__int2half_rn(q);
            }else reinterpret_cast<signed char*>(v.qz)[row*K+j]=static_cast<signed char>(q);
            aux+=q;
        } else {
            int u=code(a[i],step,L);q=2*u-L;
            digit[j]=static_cast<unsigned char>(u);
            aux+=q*q;
        }
        float r=fmaf(-step,float(q),a[i]);
        err=fmaf(r,r,err);
    }
    err=sqrtf(reduce(err,tmp));
    aux=reduce(aux,tmp);
    if constexpr(X){
        if(!l)v.in[row]={step,err,norm,aux};
    }else{
        if(!l)v.row[row]={step,err,norm,step*sqrtf(aux)};
        __syncthreads();
        if(l<W){
            unsigned packed=0;
            #pragma unroll
            for(int j=0;j<(Matrix?32/Bits:P);++j){
                if constexpr(Matrix)packed|=unsigned(digit[l*(32/Bits)+j])<<(Bits*(j>>1)+16*(j&1));
                else packed|=reinterpret_cast<unsigned*>(digit)[l+W*j]<<(j*Bits);
            }
            if constexpr(Matrix){
                int local=row&31,lane=(local&3)+4*(local>>3)+16*((local>>2)&1);
                if constexpr(Rotate)packed=__funnelshift_l(packed,packed,Rotate);
                v.code[(row/32)*32*W+((l/Bits)*32+lane)*Bits+l%Bits]=packed;
            }else v.code[row*W+l]=packed;
        }
    }
}
template<int Bits,int Tile>
static __global__ __launch_bounds__(128) void screen(View v,int N,float inverse){
    constexpr int P=8/Bits,W=K/(4*P),L=(1<<Bits)-1;
    constexpr unsigned mask=0x01010101u*L;
    int lane=threadIdx.x&31,row=blockIdx.x*4+(threadIdx.x>>5),n0=blockIdx.y*Tile;
    int sum[Tile]={};
    #pragma unroll
    for(int k=0;k<W;k+=32){
        unsigned z=v.code[row*W+lane+k];
        #pragma unroll
        for(int j=0;j<P;++j){
            int q=int((z>>(Bits*j))&mask);
            #pragma unroll
            for(int t=0;t<Tile;++t)if(n0+t<N)
                sum[t]=__dp4a(q,v.qz[(n0+t)*512+lane+k+W*j],sum[t]);
        }
    }
    #pragma unroll
    for(int t=0;t<Tile;++t){
        int n=n0+t;
        float f=vf::warpSum(float(sum[t]));
        if(lane==0&&n<N){
            Meta w=v.row[row],x=v.in[n];
            float z=(w.scale*x.scale*inverse)*(2.f*f-L*x.aux);
            // Deterministic bound for eta=1. Includes FHT and reference
            // arithmetic guard under normal finite F32 and FMA evaluation.
            float e=(fmaf(w.error,x.norm,w.aux*x.error)+.0002f*w.norm*x.norm)*1.0002f*inverse+1.e-15f;
            v.score[n*V+row]=z;v.radius[n*V+row]=e;
        }
    }
}
template<bool Expanded>
static __device__ __forceinline__ float exact_score(View v,int n,int row){
    int lane=threadIdx.x&31;
    auto* x=v.qx+n*64;
    float f=0.f;
    if constexpr(Expanded){
        auto* w=reinterpret_cast<const int4*>(v.w)+row*128;
        auto* scale=(v.scales?v.scales:reinterpret_cast<const float*>(v.w+std::size_t(V)*K))+row*128;
        #pragma unroll
        for(int i=lane;i<128;i+=32){
            const auto& q=x[i/2];
            auto* u=q.q+4*(i&1);
            int4 a=make_int4(u[0],u[1],u[2],u[3]);
            int p=vf::expand::dot(w[i],a);
            f=fmaf(q.d*scale[i],float(p),f);
        }
    } else {
        #pragma unroll 1
        for(int p=0;p<8;++p)
            f+=vf::packed8<14>(v.w+(std::size_t(row)*8+p)*210,x+p*8,lane);
    }
    return vf::warpSum(f);
}
template<bool Expanded>
static __global__ void anchor(View v){
    int n=blockIdx.x;
    float s=exact_score<Expanded>(v,n,v.pivot[n]);
    if(!threadIdx.x){v.lower[n]=s;v.count[n]=0;}
}
static __global__ void filter(View v,float eta,const float* peer){
    int n=blockIdx.y,i=blockIdx.x*256+threadIdx.x,lane=threadIdx.x&31;
    float a=v.score[n*v.rows+i],b=v.radius[n*v.rows+i],pivot=v.lower[n];
    if(peer)pivot=fmaxf(pivot,peer[n]);
    bool keep=i==v.pivot[n]||!(fmaf(eta,b,a)<pivot);
    unsigned mask=__ballot_sync(0xffffffffu,keep);
    if(mask){
        int base=0;
        if(!lane)base=atomicAdd(v.count+n,__popc(mask));
        int pos=__shfl_sync(0xffffffffu,base,0)+__popc(mask&((1u<<lane)-1));
        if(keep&&pos<v.list_pitch)v.list[n*v.list_pitch+pos]=i;
    }
}
template<bool Expanded>
static __global__ void rerank(View v){
    int n=blockIdx.y,lane=threadIdx.x&31,warp=threadIdx.x>>5,cnt=v.count[n];
    bool overflow=cnt>v.list_pitch;
    if(overflow)cnt=v.rows;
    int k=V;float best=-CUDART_INF_F,best2=-CUDART_INF_F;
    for(int i=blockIdx.x*8+warp;i<cnt;i+=blocks*8){
        int row=overflow?i:v.list[n*v.list_pitch+i];
        float s=exact_score<Expanded>(v,n,row);
        if(s>best||(s==best&&row<k)){best2=best;best=s;k=row;}
        else if(s>best2){best2=s;}
    }
    __shared__ int keys[8];__shared__ float scores[8];__shared__ float scores2[8];
    if(!lane){keys[warp]=k;scores[warp]=best;scores2[warp]=best2;}
    __syncthreads();
    if(!warp){
        k=lane<8?keys[lane]:V;
        best=lane<8?scores[lane]:-CUDART_INF_F;
        best2=lane<8?scores2[lane]:-CUDART_INF_F;
        vf::max_pair(best,k);
        int w_id=__shfl_sync(0xffffffffu,k,0);
        float c2=(lane<8&&keys[lane]!=w_id)?scores[lane]:-CUDART_INF_F;
        c2=fmaxf(c2,best2);
        c2=vf::warpMax(c2);
        if(!lane){
            v.index[n*blocks+blockIdx.x]=k;
            v.value[n*blocks+blockIdx.x]=best;
            if(v.second_block)v.second_block[n*blocks+blockIdx.x]=c2;
        }
    }
}
static __global__ void finish(View v){
    int n=blockIdx.x,lane=threadIdx.x;
    int id=V;float value=-CUDART_INF_F;
    #pragma unroll
    for(int i=lane;i<blocks;i+=32){
        int j=v.index[n*blocks+i];
        float a=v.value[n*blocks+i];
        if(a>value||(a==value&&j<id)){value=a;id=j;}
    }
    vf::max_pair(value,id);
    if(!lane){v.win[n]=id;v.exact[n]=value;}
}
} // namespace detail
template<bool Expanded,int Bits>
inline void build(cudaStream_t stream,View v,bool walsh){
    detail::project<false,Expanded,Bits><<<V,256,0,stream>>>(v,walsh);
}
template<bool Expanded,int Bits>
inline void predict(cudaStream_t stream,View v,const float* x,int n,bool walsh,int tile=8){
    vf::aq<<<8*n,256,0,stream>>>(x,v.qx,n*64);
    detail::project<true,Expanded,Bits><<<n,256,0,stream>>>(v,walsh);
    float inv=walsh?1.f/2048.f:1.f;
    if(n==1)detail::screen<Bits,1><<<V/4,128,0,stream>>>(v,n,inv);
    else if(n<=4||tile==4)detail::screen<Bits,4><<<dim3(V/4,(n+3)/4),128,0,stream>>>(v,n,inv);
    else detail::screen<Bits,8><<<dim3(V/4,(n+7)/8),128,0,stream>>>(v,n,inv);
    vf::argmax<true><<<dim3(blocks,n),256,0,stream>>>(v.score,v.index,v.value,v.pivot);
    vf::argmax<false><<<dim3(1,n),256,0,stream>>>(v.score,v.index,v.value,v.pivot);
    detail::anchor<Expanded><<<n,32,0,stream>>>(v);
}
template<bool Expanded>
inline void verify(cudaStream_t stream,View v,int n,float eta){
    detail::filter<<<dim3(V/256,n),256,0,stream>>>(v,eta,nullptr);
    detail::rerank<Expanded><<<dim3(blocks,n),256,0,stream>>>(v);
    detail::finish<<<n,32,0,stream>>>(v);
}
template<bool Expanded,int Bits>
inline void select(cudaStream_t stream,View v,const float* x,int n,bool walsh,float eta,int tile=8){
    predict<Expanded,Bits>(stream,v,x,n,walsh,tile);
    verify<Expanded>(stream,v,n,eta);
}
} // namespace vfhead
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
