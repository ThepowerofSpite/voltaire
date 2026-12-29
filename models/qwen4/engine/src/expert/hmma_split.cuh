#pragma once
// Included inside vfexpert::detail. Keep a single 8xP register tile per
// Volta octet. Two octets cooperate on K when H=2. The two half-warps
// compute corresponding gate/up channels and exchange epilogue values.
constexpr int hmma_split=VFEXPERT_HSPLIT;
static_assert(hmma_split==1 || hmma_split==2);
template<int K> constexpr int thin_rows=(K==2048 ? 16 : 32)/hmma_split;
template<class T,int K,int P,int TP=1>
static __global__ __launch_bounds__(threads) void hmma_thin(
        const void * w,const void * gate,bool compact,const __half * x,const int * ids,
        const int * queue,void * dst) {
    constexpr bool fused=K==2048;
    static_assert((TP==1 || TP==2) && (K==2048 || K==512/TP));
    constexpr int M=fused ? 512/TP : 2048;
    constexpr int H=hmma_split;
    constexpr int parts=P/8;
    const int job=blockIdx.y;
    if(job>=queue[0]) return;
    const int * work=queue+1+job*P;
    const int expert=ids[work[0]];
    const int lane=threadIdx.x&31,quad=(lane>>2)&3;
    const int oct=(lane&3)+4*(lane>>4);
    const int row=(blockIdx.x*(threads/32)+(threadIdx.x/32))*thin_rows<K>
                 +(fused ? quad%2 : quad)/H*8;
    const void * weights=fused && quad>=2 ? gate : w;
    float c[parts][8]={};
    if(unsigned(expert)<256u) {
        const int base=expert*(4096/TP)+(row+oct)*(K/256);
        const uint4 * act[parts];
#pragma unroll
        for(int z=0;z<parts;++z) {
            const int slot=work[8*z+oct];
            const int input=slot<0 ? 0 : fused ? slot/8 : slot;
            act[z]=reinterpret_cast<const uint4 *>(x+input*K);
        }
#pragma unroll 1
        for(int g=quad%H;g<K/32;g+=H) {
            const HWords u=hmma_view<T,TP>(weights,base+g/8,g&7,compact);
#pragma unroll
            for(int j=0;j<4;++j) {
                uint2 a,b;
                hmma_eight<T>(u,j,a,b);
#pragma unroll
                for(int z=0;z<parts;++z) {
                    const uint4 q=act[z][4*g+j];
                    vol_mma(c[z],make_uint2(q.x,q.y),a);
                    vol_mma(c[z],make_uint2(q.z,q.w),b);
                }
            }
        }
    }
#pragma unroll
    for(int z=0;z<parts;++z) {
#pragma unroll
        for(int j=0;j<8;j+=2) {
            float a=c[z][j],b=c[z][j+1];
            if constexpr (H==2) {
                a+=__shfl_xor_sync(0xffffffffu,a,4);
                b+=__shfl_xor_sync(0xffffffffu,b,4);
            }
            const int oy=8*z+(lane&1)+4*(lane>>4)+(j&2);
            const int ox=row+(lane&2)+(j&4);
            const int slot=work[oy];
            if constexpr(fused) {
                const float d=__shfl_xor_sync(0xffffffffu,a,8);
                const float e=__shfl_xor_sync(0xffffffffu,b,8);
                if(quad<2 && quad%H==0 && slot>=0) {
#ifdef VFEXPERT_HQ8
                    auto * h=static_cast<float *>(dst)+slot*M+ox;
                    *reinterpret_cast<float2 *>(h)=make_float2(silu_mul(d,a),silu_mul(e,b));
#else
                    auto * h=static_cast<__half *>(dst)+slot*M+ox;
                    *reinterpret_cast<__half2 *>(h)=__floats2half2_rn(silu_mul(d,a),silu_mul(e,b));
#endif
                }
            } else if(quad%H==0 && slot>=0) {
                auto * o=static_cast<float *>(dst)+slot*M+ox;
                *reinterpret_cast<float2 *>(o)=make_float2(a,b);
            }
        }
    }
}
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
