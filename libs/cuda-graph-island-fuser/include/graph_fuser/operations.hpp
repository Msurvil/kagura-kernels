#pragma once

#include "graph_fuser/replay.hpp"

#if defined(__CUDACC__)
#define GRAPH_FUSER_HD __host__ __device__
#else
#define GRAPH_FUSER_HD
#endif

namespace graph_fuser::detail {

// Unsigned modular arithmetic keeps host and device results bit-exact.
GRAPH_FUSER_HD constexpr Word post_word(Word value, Word bias) noexcept {
    const Word sum = value + bias;
    return ((sum << 7) | (sum >> 25)) * 33u;
}

GRAPH_FUSER_HD constexpr Word pre_word(Word value, Word bias) noexcept {
    return (value ^ bias) * 17u + 13u;
}

constexpr Word route_word(Word value, Word mask) noexcept {
    return (value & 1u) ? (value ^ mask) : (value + mask);
}

} // namespace graph_fuser::detail

#undef GRAPH_FUSER_HD
