#pragma once
// Host-only adapter to the existing Twin event and projection-join protocol.
// No CUDA types here, so ordering can be tested with a pure host mock.
namespace vfdualqsa {
template<class Pair,class Phase>
inline void paired_stage(Pair& pair,int n,int layer,Phase phase) {
    for(int j=0;j<2;j++) {
        auto& e=*pair.dev[j];e.select();
        e.block=pair.piece[j][0];
        phase(e,false);
        pair.ready[j].mark(e);
    }
    // Enqueue BOTH waits before stage<false> reuses either ready event.
    // Otherwise the second consumer could wait on a newer output event.
    for(int j=0;j<2;j++) {
        auto& e=*pair.dev[j];e.select();
        pair.ready[1-j].wait(e);
    }
    pair.template stage<false>(n,[&](auto& e){phase(e,true);},layer);
}
} // namespace vfdualqsa
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
