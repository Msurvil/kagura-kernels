#pragma once

#include <cstdint>

namespace dual_moe::detail {

// Read-only global memory on CUDA. A warp commonly requests 32 distinct
// entries, which would serialize accesses to the constant-memory cache.
#if defined(__CUDACC__)
static __device__ const std::uint16_t grid[] = {
#else
inline constexpr std::uint16_t grid[] = {
#endif
#include "iq1s_grid.inc"
};
static_assert(sizeof(grid) == 2048 * sizeof(std::uint16_t));

} // namespace dual_moe::detail
