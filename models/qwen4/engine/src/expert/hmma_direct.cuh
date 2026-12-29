#pragma once
// Included inside vfexpert::detail after half_four. Direct formats supply
// the same HWords container with one packed group in each of four words.
template<class T,int TP>
static __device__ __forceinline__ HWords hmma_view(const void * src,int b,int g,bool compact) {
#ifdef VFEXPERT_TPDIRECT
    if constexpr (std::is_same_v<T,Direct>
#ifdef VFEXPERT_DIRECT3
                  || std::is_same_v<T,IQ3XXSDirect>
#endif
    ) {
        const auto q=static_cast<const Nibbles *>(src)[b*8+g];
        const auto * a=reinterpret_cast<const Aux *>(static_cast<const uint8_t *>(src)+aux_offset/TP);
        const int sc=(a[b].scales[g/2]>>((g&1)*4))&15;
        const float d=fp16(a[b].d)*(1+2*sc)*(std::is_same_v<T,Direct> ? 1.f : 0.25f);
        return {q.v[0],q.v[1],q.v[2],q.v[3],d,d};
#ifdef VFEXPERT_DIRECT2
    } else if constexpr (std::is_same_v<T,IQ2Direct>) {
        const auto q=static_cast<const IQ2N *>(src)[b*8+g];
        const auto * a=reinterpret_cast<const IQ2Aux *>(static_cast<const uint8_t *>(src)+aux2_offset/TP);
        const int sc=a[b].scales[g];
        const float d=fp16(a[b].d)*0.125f;
        const U last=((q.a>>3)&0x11111111u) | ((q.b>>2)&0x22222222u) | ((q.c>>1)&0x44444444u);
        return {q.a,q.b,q.c,last,d*(1+2*(sc&15)),d*(1+2*(sc>>4))};
#endif
    } else
#endif
#ifdef VFEXPERT_SOLO_REINDEX
    if constexpr(IsCompact<T>::value) return hmma_words<typename T::Raw>(src,b,g,true);
    else
#endif
    return hmma_words<T>(src,b,g,compact);
}
template<class T>
static __device__ __forceinline__ void hmma_eight(HWords w,int j,uint2 & a,uint2 & b) {
    const __half2 s=__float2half2_rn(j<2 ? w.d0 : w.d1);
#ifdef VFEXPERT_TPDIRECT
    const U q=j<2 ? (j==0 ? w.lo : w.hi) : (j==2 ? w.aux : w.h);
    if constexpr (std::is_same_v<T,Direct>) {
        const U lo=((q&0x0f0f0f0fu)*2+0x71717171u)^0x80808080u;
        const U hi=(((q>>4)&0x0f0f0f0fu)*2+0x71717171u)^0x80808080u;
        a=half_four(lo,s);b=half_four(hi,s);
#ifdef VFEXPERT_DIRECT3
    } else if constexpr (std::is_same_v<T,IQ3XXSDirect>) {
        a=half_four(xxs_lut(q),s);b=half_four(xxs_lut(q>>16),s);
#endif
#ifdef VFEXPERT_DIRECT2
    } else if constexpr (std::is_same_v<T,IQ2Direct>) {
        a=half_four(iq2_lookup(q),s);b=half_four(iq2_lookup(q>>16),s);
#endif
    } else
#endif
#ifdef VFEXPERT_SOLO_REINDEX
    if constexpr(IsCompact<T>::value) {
        const auto u=::vfexpert::bits::Resident::bytes<typename T::Raw>(w,j);
        a=half_four(u.lo,s);b=half_four(u.hi,s);
    } else
#endif
    {
#ifdef VFEXPERT_HGRID
        const auto u=half_word<T>(w,j);
        a=scale_grid(u.lo,s);b=scale_grid(u.hi,s);
#else
        const auto u=hmma_bytes<T>(w,j);
        a=half_four(u.lo,s);b=half_four(u.hi,s);
#endif
    }
}
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
