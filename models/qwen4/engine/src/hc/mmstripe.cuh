#pragma once
// Optional SM70 summation order for the native dense path.
// Include at global scope after mm.cuh. No allocations or graph-time reads.
#include "../mm.cuh"
namespace vfhc {
namespace order {
using vf::Byte;
using vf::QuantRow;
template<int Type>
static __device__ __forceinline__ float term(const Byte* p,const QuantRow* a,int lane){
    if constexpr(Type==8){
        return vf::packed8<8>(p,a,lane);
    }else if constexpr(Type==12||Type==13){
        // Sixteen lanes own a block. Each lane combines bytes j and j+16
        // before scaling the dot and the column sum.
        int pair=lane>>2,j=lane&3;
        auto* scales=p+4;
        auto* nib=p+(Type==12?16:48)+pair*32+4*j;
        unsigned q0=vf::read4(nib),q1=vf::read4(nib+16);
        unsigned h0=0,h1=0;
        if constexpr(Type==13){h0=vf::read4(p+16+4*j);h1=vf::read4(p+32+4*j);}
        float sum=0.f,off=0.f;
        #pragma unroll
        for(int half=0;half<2;++half){
            int g=2*pair+half;
            int sc=g<4?(scales[g]&63):((scales[g+4]&15)|((scales[g-4]>>6)<<4));
            int bias=g<4?(scales[g+4]&63):((scales[g+4]>>4)|((scales[g]>>6)<<4));
            unsigned x=(q0>>(4*half))&0x0f0f0f0fu,y=(q1>>(4*half))&0x0f0f0f0fu;
            if constexpr(Type==13){
                x|=((h0>>g)&0x01010101u)<<4;
                y|=((h1>>g)&0x01010101u)<<4;
            }
            int aa=a[g].q[j],bb=a[g].q[j+4];
            int dot=__dp4a(int(x),aa,__dp4a(int(y),bb,0));
            int total=__dp4a(0x01010101,aa,__dp4a(0x01010101,bb,0));
            sum+=a[g].d*(dot*sc);
            off+=a[g].d*(total*bias);
        }
        return vf::halfat(p)*sum-vf::halfat(p+2)*off;
    }else if constexpr(Type==14){
        int i=2*lane,block=i>>4,pair=(i>>3)&1,j=i&7;
        unsigned n0=vf::read4(p+4*i),n1=vf::read4(p+4*i+4);
        unsigned b0=vf::read4(p+128+block*32+4*j),b1=vf::read4(p+132+block*32+4*j);
        float sum=0.f;
        #pragma unroll
        for(int half=0;half<2;++half){
            int g=4*block+pair+2*half;
            int scale=int(static_cast<signed char>(p[192+2*g+(j>>2)]));
            int bits=2*pair+4*half;
            int x=int(((n0>>(4*half))&0x0f0f0f0fu)|(((b0>>bits)&0x03030303u)<<4));
            int y=int(((n1>>(4*half))&0x0f0f0f0fu)|(((b1>>bits)&0x03030303u)<<4));
            int aa=a[g].q[j],bb=a[g].q[j+1];
            int dot=__dp4a(x,aa,__dp4a(y,bb,0));
            dot=__dp4a(int(0xe0e0e0e0u),aa,__dp4a(int(0xe0e0e0e0u),bb,dot));
            sum+=a[g].d*(scale*dot);
        }
        return vf::halfat(p+208)*sum;
    }else{
        static_assert(Type==23);
        int g=lane;
        unsigned upper=*reinterpret_cast<const unsigned short*>(p+2);
        int scale=int(((p[4+g/2]>>(4*(g&1)))&15)|(((upper>>(2*g))&3)<<4))-32;
        int sum=0;
        #pragma unroll
        for(int j=0;j<4;++j){
            unsigned q=vf::read4(p+8+16*g+j*4);
            sum=__dp4a(vf::iqtable(q),a[g].q[j],sum);
            sum=__dp4a(vf::iqtable(q>>4),a[g].q[j+4],sum);
        }
        return (vf::halfat(p)*a[g].d)*float(scale*sum);
    }
}
template<int Type,int Tile,int Parts>
static __global__ void packed(int N,int K,int M,const QuantRow* x,const Byte* w,float* y){
    constexpr int step=Type==8?272:(Type==12?144:(Type==13?176:(Type==14?210:136)));
    constexpr int group=Type==8?32:(Type==23?8:16);
    constexpr int panels=32/group;
    int row=blockIdx.x*4+(threadIdx.x>>5),lane=threadIdx.x&31,n0=blockIdx.y*Tile;
    if(row>=M)return;
    // Represent the original independent warp accumulators in registers
    // of one warp. Preserves panel sequence and stripe merge order.
    float acc[Parts][Tile]={};
    int count=K/256;
    for(int j=lane/group;j<count;j+=Parts*panels){
        #pragma unroll
        for(int part=0;part<Parts;++part){
            int index=j+part*panels;
            if(index<count){
                auto* p=w+(std::size_t(row)*count+index)*step;
                #pragma unroll
                for(int t=0;t<Tile;++t){
                    int n=n0+t;
                    if(n<N)acc[part][t]+=term<Type>(p,x+(n*count+index)*8,lane%group);
                }
            }
        }
    }
    #pragma unroll
    for(int t=0;t<Tile;++t){
        float s=acc[0][t];
        #pragma unroll
        for(int j=1;j<Parts;++j)s+=acc[j][t];
        s=vf::warpSum(s);
        if(!lane&&n0+t<N)y[(n0+t)*M+row]=s;
    }
}
template<int Type,int Tile>
static inline void launch(cudaStream_t s,int N,int K,int M,const Byte* w,float* y){
    dim3 grid((M+3)/4,(N+Tile-1)/Tile);
    bool dual=N>4||(N==1&&Type>=12&&Type<=14);
    if(dual)packed<Type,Tile,2><<<grid,128,0,s>>>(N,K,M,vf::tmpq,w,y);
    else packed<Type,Tile,4><<<grid,128,0,s>>>(N,K,M,vf::tmpq,w,y);
}
template<int Threads,int Tile>
static __global__ void plain(int N,int K,int M,const float* x,const void* w,int type,float* y){
    int i=blockIdx.x,t=threadIdx.x,lane=t&31,n0=blockIdx.y*Tile;
    __shared__ float partial[Tile][Threads/32];
    float sums[Tile]={};
    for(int j=t;j<K/2;j+=Threads){
        int k=i*(K/2)+j;
        float2 value;
        if(type==0)value=static_cast<const float2*>(w)[k];
        else {
            unsigned q=static_cast<const unsigned*>(w)[k];
            value=make_float2(__uint_as_float(q<<16),__uint_as_float(q&0xffff0000u));
        }
        #pragma unroll
        for(int c=0;c<Tile;++c){
            int n=n0+c;
            if(n<N){
                float2 v=reinterpret_cast<const float2*>(x)[n*(K/2)+j];
                sums[c]=fmaf(value.x,v.x,sums[c]);
                sums[c]=fmaf(value.y,v.y,sums[c]);
            }
        }
    }
    #pragma unroll
    for(int c=0;c<Tile;++c){
        float sum=vf::warpSum(sums[c]);
        if(!lane)partial[c][t/32]=sum;
    }
    __syncthreads();
    int c=t/32;
    if(c<Tile&&n0+c<N){
        float a=vf::warpSum(lane<Threads/32?partial[c][lane]:0.f);
        if(!lane)y[(n0+c)*M+i]=a;
    }
}
template<int Tile>
static inline bool dispatch(cudaStream_t s,int N,int K,int M,const float* x,const void* w,int type,float* out,int mask){
    if((type==0||type==30)&&(mask&2)){
        dim3 grid(M,(N+Tile-1)/Tile);
        if(K==256)plain<128,Tile><<<grid,128,0,s>>>(N,K,M,x,w,type,out);
        else plain<256,Tile><<<grid,256,0,s>>>(N,K,M,x,w,type,out);
        return true;
    }
    if(!(mask&1)||(type!=8&&type!=12&&type!=13&&type!=14&&type!=23))return false;
    int groups=N*(K/32);
    vf::require(vf::tmpq&&std::size_t(groups)<=vf::tmpcount,"ordered MM scratch");
    vf::aq<<<(groups+7)/8,256,0,s>>>(x,vf::tmpq,groups);
    auto* data=static_cast<const Byte*>(w);
    switch(type){
        case 8:launch<8,Tile>(s,N,K,M,data,out);break;
        case 12:launch<12,Tile>(s,N,K,M,data,out);break;
        case 13:launch<13,Tile>(s,N,K,M,data,out);break;
        case 14:launch<14,Tile>(s,N,K,M,data,out);break;
        case 23:launch<23,Tile>(s,N,K,M,data,out);break;
    }
    return true;
}
} // namespace order
inline thread_local bool prompt_arithmetic=false;
inline bool stripe_dispatch(cudaStream_t s,int N,int K,int M,const float* x,const void* w,int type,float* out,int mask){
    // Keep the FP32 summation tree stable for 8 streams x 8 verifier rows.
#ifdef VF_LOOKAHEAD8
    // The width-eight extension must not change the FP32 reduction
    // order on a 33..63 row remainder of a variable-length prompt.
    const int decode_cap=prompt_arithmetic?32:64;
#else
    constexpr int decode_cap=32;
#endif
    if(mask==0||N<1||N>decode_cap||K<256||K%256)return false;
    if(N>8&&type!=0&&type!=30)return false;
    if(N==1)return order::dispatch<1>(s,N,K,M,x,w,type,out,mask);
    return order::dispatch<4>(s,N,K,M,x,w,type,out,mask);
}
inline void stripe_mm(cudaStream_t s,int N,int K,int M,const float* x,const void* w,int type,float* out,int mask=3){
    if(!stripe_dispatch(s,N,K,M,x,w,type,out,mask))vf::mm(s,N,K,M,x,w,type,out);
}
inline void stripe_mat(cudaStream_t s,int n,const float* x,const vf::Weight& w,float* y,int mask=3){
    vf::require(w.l==1,"ordered MM weight rank");
    stripe_mm(s,n,w.k,w.m,x,w.dev,w.type,y,mask);
}
} // namespace vfhc
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
