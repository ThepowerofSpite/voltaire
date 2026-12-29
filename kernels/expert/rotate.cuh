#pragma once
// fp8_round(x,32) and the signed Hadamard rotations of codecs.rotate(seed 0) for widths 768 and 4096.
#include "rtr.cuh"
#include "host.h"
#include <random>
#ifndef FP8
#define FP8 1          // fp8_round(x,32) on the inputs of both matrices
#endif
#ifndef BF16
#define BF16 1         // BF16 rounding after W1, after the clamp, after the square and after W2
#endif

// Tiled layouts. Activations live in groups of eight slots. A piece is 8 consecutive values of one slot (16 bytes).
// out_tile: [group][v/8][slot&7][v&7]. One warp store of an 8x8 result block is exactly one 128-byte line.
// in_tile:  [group][(j%(K/4))/8][j/(K/4)][slot&7][j&7]. One warp load (8 slots x 4 quarters) is four adjacent lines.
// For one slot both use the same set of pieces, so a rotation can go from out_tile to in_tile in place.
HD size_t out_tile(int slot,int v,int M) { return size_t(slot>>3)*(M*8)+(v>>3)*64+(slot&7)*8+(v&7); }
HD size_t in_tile(int slot,int j,int K) { const int RL=K/4; return size_t(slot>>3)*(K*8)+(((j%RL)>>3)*4+j/RL)*64+(slot&7)*8+(j&7); }

// ---- host tables. 4096 = Sylvester, 768 = Sylvester 64 x Paley 12 (hadamard_order) ----
// torch.rand(n,float64,seed): two mt19937 draws per value, high word first, low 53 bits kept.
static std::vector<u32> sign_bits(int n,u32 seed) {                        // bit set = factor -1
    std::mt19937 g(seed); std::vector<u32> s(n/32);
    for(int i=0;i<n;++i) { const u32 hi=g(); g(); if(!((hi>>20)&1)) s[i>>5]|=1u<<(i&31); }
    return s;
}
static int paley12(int r,int c) {
    if(r==0 || r==c) return 1;
    if(c==0) return -1;
    const int a=((c-r)%11+11)%11; return a==1||a==3||a==4||a==5||a==9 ? 1 : -1;
}
__constant__ u32 c_sign768[24],c_paley[12];
static void rotation_setup(u32* sign4096) {                               // sign4096: 128 words on the device
    auto a=sign_bits(4096,0),b=sign_bits(768,0); u32 p[12]={};
    for(int r=0;r<12;++r) for(int c=0;c<12;++c) if(paley12(r,c)<0) p[r]|=1u<<c;
    CK(cudaMemcpy(sign4096,a.data(),512,cudaMemcpyHostToDevice)); CK(cudaMemcpyToSymbol(c_sign768,b.data(),96)); CK(cudaMemcpyToSymbol(c_paley,p,48)); CK(cudaDeviceSynchronize());
}

// ---- device pieces ----
DEV u32 bf16_bits(float f) { const u32 b=__float_as_uint(f); return (b+0x7fffu+((b>>16)&1))>>16; }
DEV float bf16_value(u32 b) { return __uint_as_float(b<<16); }
DEV float bf16_round(float f) { return __uint_as_float(bf16_bits(f)<<16); }
// fp8_round(x,32): E4M3 with the smallest power-of-two scale s >= m/448, m = largest magnitude of the 32-value block.
// Round to nearest even. s is a power of two, so rounding at max(exp(x),exp(s)-6)-3 equals rounding x/s.
DEV float fp8_round_max(float x,float m) {
#if FP8
    if(!isfinite(x)||!isfinite(m)) return x;
    const int se=int((__float_as_uint(m/448.0f)+0x7fffffu)>>23);           // biased exponent of s
    if(se<=26) return 0.0f*x;                                              // max below 2^-92: treat as zero
    const int xe=int((__float_as_uint(x)>>23)&255),e=max(xe,se-6);
    if(e>=235) return x;                                                   // avoid e+20>=255 (Inf - Inf = NaN)
    const float M=__uint_as_float(u32(e+20)<<23),a=fabsf(x);
    return copysignf((a+M)-M,x);
#else
    return x;
#endif
}
DEV float fp8_round32(float x) {                                           // the 32 lanes of a warp hold the block
    float m=fabsf(x);
#pragma unroll
    for(int s=16;s;s>>=1) m=fmaxf(m,__shfl_xor_sync(~0u,m,s));
    return fp8_round_max(x,m);
}
template<int N> DEV void hadamard(float* v) {                              // in-register, natural order
#pragma unroll
    for(int h=1;h<N;h*=2)
#pragma unroll
        for(int i=0;i<N;++i) if(!(i&h)) { const float a=v[i],b=v[i|h]; v[i]=a+b; v[i|h]=a-b; }
}

// x [n,768] (BF16 or FP32) -> FP16 rotated rows, in visiting order when PERM.
DEV float in_value(float v) { return v; }
DEV float in_value(u16 b) { return bf16_value(b); }
template<bool PERM,class IN> __global__ __launch_bounds__(256) void rotate768(const IN* x,u16* dst) {
    __shared__ float s[768]; const int t=threadIdx.x,row=blockIdx.x;
#pragma unroll
    for(int i=t;i<768;i+=256) {
        const float v=fp8_round32(in_value(x[size_t(row)*768+i]));
        s[i]=(c_sign768[i>>5]>>(i&31))&1 ? -v : v;
    }
#pragma unroll
    for(int stage=0;stage<2;++stage) {                                     // 64-point over h, index h*12+p
        __syncthreads();
        if(t<96) {
            const int p=t%12,g=t/12; float v[8];                           // g = the other three bits of h
#pragma unroll
            for(int i=0;i<8;++i) v[i]=s[(stage ? i*8+g : g*8+i)*12+p];
            hadamard<8>(v);
#pragma unroll
            for(int i=0;i<8;++i) s[(stage ? i*8+g : g*8+i)*12+p]=v[i];
        }
    }
    __syncthreads();
#pragma unroll
    for(int i=t;i<768;i+=256) {
        const int h=i/12; const u32 m=c_paley[i%12]; float a=0;
#pragma unroll
        for(int c=0;c<12;++c) { const float v=s[h*12+c]; a+=(m>>c)&1 ? -v : v; }
        const int q=i/192,k=i%192,j=!PERM ? k : k==0 ? 0 : k==191 ? 1 : k+1;
        dst[size_t(row)*768+q*192+j]=__half_as_ushort(__float2half_rn(a*0.036084391824351615f));
    }
}
// Rotated rows [n,K] -> one in_tile row per slot. Empty slots (order<0) get zeros. A thread does one 16-byte piece.
static __global__ void gather(const u16* xr,const int* order,u16* dst,int K,int topk) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x,g=i/K,m=i%K,q=(m>>3)&3,s=m>>5,o=order[8*g+(m&7)];
    reinterpret_cast<uint4*>(dst)[i]= o<0 ? make_uint4(0,0,0,0) : reinterpret_cast<const uint4*>(xr)[size_t(o/topk)*(K/8)+q*(K/32)+s];
}
// In place, one block per pair of neighbouring slots: hidden out_tile (BF16 bits, or FP16 when BF16=0) -> FP16 rotated in_tile.
// Lanes 0-15 and 16-31 do the same pieces of slot 0 and 1, so global accesses are whole 32-byte sectors.
// sign: 4096 bits in global memory (set = -1). Radix-16 over index bits 0-3, 4-7, 8-11; the order does not matter for +-1 butterflies.
template<bool PERM> __global__ __launch_bounds__(512) void rotate4096(u16* x,const int* order,const u32* sign) {
    __shared__ float buf[2*4096+16];
    const int lane=threadIdx.x&31,side=lane>>4,slot=2*blockIdx.x+side,u=(threadIdx.x>>5)*16+(lane&15);
    if(order[2*blockIdx.x]<0 && order[2*blockIdx.x+1]<0) return;
    float* s=buf+side*(4096+16); float v[16];                              // the extra 16 words put side 1 in the other banks
    const int lo=u&15,hi=u>>4;
    const u32 sb=reinterpret_cast<const u16*>(sign)[u]; float m=0;
#pragma unroll
    for(int h=0;h<2;++h) {
        const uint4 a=*reinterpret_cast<const uint4*>(x+out_tile(slot,16*u+8*h,4096)); const u32 b[4]={a.x,a.y,a.z,a.w};
#pragma unroll
        for(int i=0;i<8;++i) {
            const u32 c=i&1 ? b[i/2]>>16 : b[i/2]&0xffff;
#if BF16
            v[8*h+i]=bf16_value(c);
#else
            v[8*h+i]=__half2float(__ushort_as_half(c));
#endif
            m=fmaxf(m,fabsf(v[8*h+i]));
        }
    }
    m=fmaxf(m,__shfl_xor_sync(~0u,m,1));                                   // 32-value block = this lane and its neighbour
#pragma unroll
    for(int i=0;i<16;++i) { const float r=fp8_round_max(v[i],m); v[i]=(sb>>i)&1 ? -r : r; }
    hadamard<16>(v);
    auto hashed=[](int low,int mid,int high) { return low*256+high*16+((mid+low)&15); };
#pragma unroll
    for(int i=0;i<16;++i) s[hashed(i,lo,hi)]=v[i];
    __syncthreads();
#pragma unroll
    for(int i=0;i<16;++i) v[i]=s[hashed(lo,i,hi)];
    hadamard<16>(v);
    __syncthreads();
#pragma unroll
    for(int i=0;i<16;++i) s[hi*256+i*16+lo]=v[i];
    __syncthreads();
#pragma unroll
    for(int i=0;i<16;++i) v[i]=s[i*256+hi*16+lo];
    hadamard<16>(v);
    __syncthreads();
#pragma unroll
    for(int i=0;i<16;++i) s[hashed(lo,hi,i)]=v[i];
    __syncthreads();
#pragma unroll
    for(int h=0;h<2;++h) {
        u32 o[4]; const int j=16*u+8*h;
#pragma unroll
        for(int i=0;i<4;++i) {
            float f[2];
#pragma unroll
            for(int e=0;e<2;++e) {
                const int p=j+2*i+e,k=PERM ? (p&~1023)+run_perm(p&1023,1024) : p;
                f[e]=s[hashed(k&15,(k>>4)&15,k>>8)]*0.015625f;
            }
            const __half2 r=__floats2half2_rn(f[0],f[1]); o[i]=*reinterpret_cast<const u32*>(&r);
        }
        *reinterpret_cast<uint4*>(x+in_tile(slot,j,4096))=make_uint4(o[0],o[1],o[2],o[3]);
    }
}
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
