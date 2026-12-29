#pragma once
#include "qsa_wider.cuh"
#ifndef VFQSA_F32
namespace vfchunk {
namespace q=vfqsa::detail;
namespace wire=vfcache::wire;
using q::State;
template<int mode> inline void prepare(State m,wire::Address a,int rows,cudaStream_t s) {
    if constexpr(mode==16)q::prepare<<<dim3((9*m.p.H+9)/4,rows),128,0,s>>>(m);
    else {
        wire::append<<<dim3((9*m.p.H+9)/4,rows),128,0,s>>>(m,a);
        if constexpr(mode==44 || mode==88)
            wire::tier::evict<mode/11><<<dim3(m.p.H,rows),256,0,s>>>(m,a);
        else wire::evict<mode/10><<<dim3(m.p.H,rows),256,0,s>>>(m,a);
    }
}
template<int mode> inline void attention(State m,wire::Address a,int rows,cudaStream_t s) {
    // Use the same geometry and numerical order as the existing H1 path.
    int heads=rows*m.p.H,qw=heads>=16 ? 1 : 2;
    dim3 grid((65+qw-1)/qw,heads);
    if constexpr(mode==16)q::pf::qk<1><<<grid,32*qw,0,s>>>(m);
    else {
        wire::partition<<<(rows+63)/64,64,0,s>>>(m,a,rows);
        if constexpr(mode==44 || mode==88)
            wire::tier::logits<mode/11,3><<<grid,32*qw,0,s>>>(m,a);
        else wire::pf::logits<mode/10,3><<<grid,32*qw,0,s>>>(m,a);
    }
    q::normalize<<<heads*8,256,0,s>>>(m);
    vfwider::reduce<mode==16 ? 16 : mode%10>(m,a,heads,64,s);
    if constexpr(mode==16)q::finish<<<dim3(heads,8),256,0,s>>>(m);
    else wire::combine<<<dim3(heads,8),256,0,s>>>(m);
}
} // namespace vfchunk
#endif
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
