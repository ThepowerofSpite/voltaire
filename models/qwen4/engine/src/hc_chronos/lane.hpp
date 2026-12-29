#pragma once
// The CPU differential and SM70 implementation instantiate these same lane loops.
#if defined(__CUDACC__) || defined(__CUDA__)
#define HC56_INLINE __device__ __forceinline__
#define HC56_UNROLL _Pragma("unroll")
#define HC56_TWO _Pragma("unroll 2")
#else
#define HC56_INLINE inline
#define HC56_UNROLL
#define HC56_TWO
#endif
namespace hc56 {
constexpr int N=56, width=2048, streams=4, down=260, panels=32;
struct Eight { float d; int lo,hi; };

// Four tokens and Rows adjacent output rows per warp. Traverse all 32
// panels in original order. The live QuantRow fragment feeds both rows.
template<int Rows,class Reader>
HC56_INLINE void lower_lane(Reader data,int row,int n0,int lane,float (&sum)[Rows][4]){
    static_assert(Rows==1 || Rows==2);
    HC56_TWO
    for(int k=0;k<panels;++k){
        Eight w[Rows];
        HC56_UNROLL
        for(int j=0;j<Rows;++j)w[j]=data.weight((row+j)*panels+k,lane);
        HC56_UNROLL
        for(int t=0;t<4;++t){
            Eight a=data.activation((n0+t)*256+k*8,lane);
            HC56_UNROLL
            for(int j=0;j<Rows;++j){
                float scale=data.mul(w[j].d,a.d);
                sum[j][t]=data.madd(scale,float(data.dot(w[j],a)),sum[j][t]);
            }
        }
    }
}

// Each warp owns one feature across all four streams. Load h only once.
// The upper dot is a rounded product, not an FMA into an accumulator.
template<int Tile,class Reader,class Consumer>
HC56_INLINE void upper_lane(Reader data,int j,int n0,int lane,Consumer& emit){
    static_assert(Tile==4 || Tile==8);
    Eight a[Tile];
    HC56_UNROLL
    for(int t=0;t<Tile;++t)a[t]=data.activation((n0+t)*8,lane);
    HC56_UNROLL
    for(int k=0;k<streams;++k){
        Eight w=data.weight(j+k*width,lane);
        float score[Tile];
        HC56_UNROLL
        for(int t=0;t<Tile;++t){
            float scale=data.mul(w.d,a[t].d);
            score[t]=data.mul(scale,float(data.dot(w,a[t])));
        }
        emit(k,score);
    }
}

// fold<T> partitions adjacent tokens using XOR bits 16, 8, then 4.
// Only lanes divisible by 32 / T own an output.
template<int T> HC56_INLINE int token(int lane){
    return ((lane>>4) | ((lane>>2)&2) | (lane&4)) & (T-1);
}
} // namespace hc56
#undef HC56_INLINE
#undef HC56_UNROLL
#undef HC56_TWO
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
