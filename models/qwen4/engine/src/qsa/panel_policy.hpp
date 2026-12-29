#pragma once
// Recommended selector shapes from the exact 32K, 64K and longer sweeps.
// These choose only how to compute the FP32 index. Keep the externally pinned
// attention tile unchanged. Return zero for the standard selector.
namespace vfpanel {
constexpr int selector(int B,int T,int C,int H) {
    if(C<32768 || T<1 || T>4)return 0;
    int keys=0;
    if(B==8 && H==1) {
        // Near the 64K measurement use four keys at W1. At 128K the simpler
        // two-key shape is slightly faster. All widths keep the same FP32 tree.
        keys=T==1 ? (C>=65536 && C<98304 ? 4 : 2)
             : T==2 ? 4
             : T==3 ? 2
             : (C<65536 || C>=262144 ? 4 : 2);
    } else if(B==4 && H==2) {
        keys=C>=65536 || T==1 ? 4 : 2;
    } else return 0;
    return 800+T*10+keys;
}
constexpr int pv_width(int H,int bits) {return H==2 && bits!=16 ? 32 : 64;}
}
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
