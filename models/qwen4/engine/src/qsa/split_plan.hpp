#pragma once
#include "fused_layout.hpp"
// Static row ownership for exact TP2 selector sharing. No device scheduler.
namespace vfdualqsa {
struct Partition {
    int half_rows,rows,passes;
    constexpr int first(int rank,int pass) const {return (2*pass+rank)*rows;}
    constexpr int local(int pass) const {return pass*rows;}
};
constexpr std::size_t mailbox_bytes(int B,int T) {
    return B>=2 && B<=16 && !(B&1) && T>0 && T<=vfqsa::detail::max_capacity
        ? std::size_t(B/2)*T*vfqsa::detail::top*sizeof(unsigned) : 0;
}
constexpr Partition parts(int B,int T,int C,int tile) {
    if(!mailbox_bytes(B,T) || C<2052 || C>vfqsa::detail::max_capacity || T>C)return {};
    const int half_rows=B/2*T;
    if(tile) {
        if((tile!=64 && tile!=128 && tile!=256) || T>8 || B*T>64)return {};
        return {half_rows,half_rows,1};
    }
    if(T%8 || T>vfqsa::detail::chunk)return {};
    int rows=half_rows<vfqsa::detail::chunk ? half_rows : vfqsa::detail::chunk;
    if(rows%T)return {};
    while(rows>T && half_rows%rows)rows-=T;
    if(half_rows%rows)return {};
    return {half_rows,rows,half_rows/rows};
}
constexpr bool eligible(int B,int T,int C,int tile) {return parts(B,T,C,tile).rows>0;}
} // namespace vfdualqsa
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
