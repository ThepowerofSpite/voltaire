#pragma once
// Trained Qwen4exp PLE metadata. The caller owns a mapped CPU table and a
// page-locked output staging slot. No dependency on CUDA or llama.cpp.
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <stdexcept>
#if defined(__AVX2__) || defined(__F16C__)
#include <immintrin.h>
#endif
namespace vfhc {
constexpr int eos=248044, image_id=248056, vocab=248320;
constexpr int valid_rows=160003086, padded_rows=160003584;
struct History { int last=eos,older=eos; };
using RowIds = std::uint32_t[16];
inline constexpr std::uint64_t layer_mul[3]={23703573157769ULL,20109073645365ULL,8052911324071ULL};
inline constexpr std::uint32_t head_off[16]={0,10000019,20000098,30000201,40000322,50000461,60000602,70000771,
    80000960,90001183,100001412,110001659,120001912,130002173,140002444,150002747};
inline constexpr std::uint32_t head_size[16]={10000019,10000079,10000103,10000121,10000139,10000141,10000169,10000189,
    10000223,10000229,10000247,10000253,10000261,10000271,10000303,10000339};
inline constexpr std::int8_t iq4_table[16]={-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};

inline void hash(int cur,History p,RowIds& ids){
    // An EOS at the current position still uses previous words. Its effect
    // starts at the next token. Missing predecessors are also boundaries.
    if(unsigned(cur)>=vocab||p.last>=vocab||p.older>=vocab)throw std::out_of_range("invalid PLE token");
    if(p.last<0)p.last=eos;
    if(p.older<0||p.last==eos)p.older=eos;
    const auto a=layer_mul[0]*cur ^ layer_mul[1]*p.last;
    const auto b=a ^ layer_mul[2]*p.older;
    for(int i=0;i<16;++i)ids[i]=head_off[i]+std::uint32_t((i<8?a:b)%head_size[i]);
}
inline std::size_t row_bytes(int type){
    switch(type){
        case 20:return 72;   // IQ4_NL, four 18-byte blocks
        case 8:return 136;   // Q8_0, four 34-byte blocks
        case 1:case 30:return 256;
        case 0:return 512;
        default:throw std::invalid_argument("unsupported PLE data type");
    }
}
inline float from_bits(std::uint32_t u){
    float y;std::memcpy(&y,&u,4);return y;
}
inline std::uint16_t word16(const unsigned char* p){
    std::uint16_t u;std::memcpy(&u,p,2);return u;
}
inline float cpu_half(std::uint16_t x){
#if defined(__F16C__) && !defined(VFHC_SCALAR)
    return _cvtsh_ss(x);
#else
    unsigned s=(x&32768u)<<16, e=(x>>10)&31, m=x&1023;
    if(e==0)return (s?-1.0f:1.0f)*float(m)*(1.0f/16777216.0f);
    return from_bits(s|((e==31?255:e+112)<<23)|(m<<13));
#endif
}
inline void unpack(const unsigned char* p,int type,float* out){
    if(type==0){std::memcpy(out,p,512);return;}
    if(type==1||type==30){
        for(int k=0;k<128;++k){
            auto bits=word16(p+2*k);
            out[k]=type==30?from_bits(unsigned(bits)<<16):cpu_half(bits);
        }
        return;
    }
    if(type!=20&&type!=8)throw std::invalid_argument("unsupported PLE row type");
    for(int b=0;b<4;++b,p+=(type==20?18:34),out+=32){
        const float d=cpu_half(word16(p));
        const auto* u=p+2;
#if defined(__AVX2__) && !defined(VFHC_SCALAR)
        const __m256 scale=_mm256_set1_ps(d);
        __m128i lo=_mm_loadu_si128(reinterpret_cast<const __m128i*>(u)),hi;
        if(type==20){
            const auto table=_mm_loadu_si128(reinterpret_cast<const __m128i*>(iq4_table));
            const auto mask=_mm_set1_epi8(15);
            hi=_mm_shuffle_epi8(table,_mm_and_si128(_mm_srli_epi16(lo,4),mask));
            lo=_mm_shuffle_epi8(table,_mm_and_si128(lo,mask));
        } else hi=_mm_loadu_si128(reinterpret_cast<const __m128i*>(u+16));
        for(int i=0;i<2;++i){
            const auto v=i?hi:lo;
            _mm256_storeu_ps(out+i*16,_mm256_mul_ps(scale,_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v))));
            _mm256_storeu_ps(out+i*16+8,_mm256_mul_ps(scale,_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v,8)))));
        }
#else
        if(type==20){
            for(int i=0;i<16;++i){out[i]=d*iq4_table[u[i]&15];out[i+16]=d*iq4_table[u[i]>>4];}
        } else for(int i=0;i<32;++i)out[i]=d*int(std::int8_t(u[i]));
#endif
    }
}
inline void gather(int B,int T,const int* token,History* past,const void* table,int type,float* pinned_dst){
    if(B<=0||B>16||T<=0||T>512||!token||!past||!table||!pinned_dst)
        throw std::invalid_argument("bad CPU PLE input");
    const auto stride=row_bytes(type);
    const auto* data=static_cast<const unsigned char*>(table);
    // Validate before changing even one sequence's history.
    for(int n=0;n<B*T;++n)if(unsigned(token[n])>=vocab)throw std::out_of_range("PLE token");
    for(int b=0;b<B;++b)if(past[b].last>=vocab||past[b].older>=vocab)throw std::out_of_range("PLE predecessor");
    for(int b=0;b<B;++b){
        auto p=past[b];
        for(int t=0;t<T;++t){
            int n=b*T+t;
            RowIds ids;hash(token[n],p,ids);
#if defined(__GNUC__) || defined(__clang__)
            for(int h=0;h<16;++h){
                const auto* row=data+ids[h]*stride;
                __builtin_prefetch(row,0,1);
                __builtin_prefetch(row+64,0,1);
                if(stride>=136)__builtin_prefetch(row+128,0,1);
            }
#endif
            for(int h=0;h<16;++h)unpack(data+ids[h]*stride,type,pinned_dst+n*2048+h*128);
            p=token[n]==eos?History{}:History{token[n],p.last};
        }
        past[b]=p;
    }
}
inline void gather_sharded_bf16(int B,int T,const int* token,History* past,
        const unsigned char* const* shards,std::size_t n_shards,std::uint32_t rows_per_shard,float* pinned_dst){
    if(B<=0||B>16||T<=0||T>512||!token||!past||!shards||!n_shards||!rows_per_shard||!pinned_dst)
        throw std::invalid_argument("bad CPU sharded PLE input");
    for(int n=0;n<B*T;++n)if(unsigned(token[n])>=vocab)throw std::out_of_range("PLE token");
    for(int b=0;b<B;++b)if(past[b].last>=vocab||past[b].older>=vocab)throw std::out_of_range("PLE predecessor");
    for(int b=0;b<B;++b){
        auto p=past[b];
        for(int t=0;t<T;++t){
            int n=b*T+t;
            RowIds ids;hash(token[n],p,ids);
            const unsigned char* rows[16];
            for(int h=0;h<16;++h){
                std::uint32_t si=ids[h]/rows_per_shard;
                std::uint32_t lr=ids[h]-si*rows_per_shard;
                if(si>=n_shards)throw std::out_of_range("PLE shard index");
                rows[h]=shards[si]+std::size_t(lr)*256;
#if defined(__GNUC__) || defined(__clang__)
                __builtin_prefetch(rows[h],0,1);
                __builtin_prefetch(rows[h]+64,0,1);
                __builtin_prefetch(rows[h]+128,0,1);
                __builtin_prefetch(rows[h]+192,0,1);
#endif
            }
            for(int h=0;h<16;++h)unpack(rows[h],30,pinned_dst+n*2048+h*128);
            p=token[n]==eos?History{}:History{token[n],p.last};
        }
        past[b]=p;
    }
}
} // namespace vfhc
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
