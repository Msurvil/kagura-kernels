// SPDX-License-Identifier: MIT
#pragma once

#include <spec_verify/verify.hpp>
#include <cstddef>

#ifdef __CUDACC__
#define SPEC_VERIFY_HD __host__ __device__
#else
#define SPEC_VERIFY_HD
#endif

namespace spec_verify::detail {

SPEC_VERIFY_HD inline std::uint64_t sequence(const Batch& b, std::size_t item) {
    return b.sequence_ids ? b.sequence_ids[item] : b.sequence_base + item;
}

// Evaluate all slot IDs even when all proposals are accepted. A duplicate would
// make rollback ambiguous if it crossed the accept/reject boundary.
template<int M>
SPEC_VERIFY_HD inline Result finish(const Batch& b, std::size_t item, int count, int token) {
    const int steps = M == 0 ? b.steps : M;
    if (count < 0 || token < 0) return {-1, -1, 0};
    if (b.slots == nullptr) {
        return {count, token, (std::uint64_t{1} << steps) - (std::uint64_t{1} << count)};
    }
    std::uint64_t used = 0;
    std::uint64_t rollback = 0;
    for (int i = 0; i < steps; ++i) {
        const auto slot = b.slots[item * steps + i];
        if (slot >= 64) return {-1, -1, 0};
        const auto bit = std::uint64_t{1} << slot;
        if (used & bit) return {-1, -1, 0};
        used |= bit;
        if (i >= count) rollback |= bit;
    }
    return {count, token, rollback};
}

} // namespace spec_verify::detail

#undef SPEC_VERIFY_HD
