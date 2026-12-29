#pragma once
namespace vfstability {
// Keep the same physical batch size for the lifetime of a sequence. A
// 128/256-only policy also fits a full 128-row prefill scratch allocation.
// Do not select by T. Local probability rounding depends on the tile.
constexpr int tile(int slots,int C,int H) {
    return C<=4096 ? 128 : 256;
}
// Optional latency choice only for decode-only launches where W is guaranteed
// 1..4. 64 may exceed the scratch bound on long prefills.
constexpr int verification_tile(int slots,int C,int H) {
    return tile(slots,C,H);
}
} // namespace vfstability
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
