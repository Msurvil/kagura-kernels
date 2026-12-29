// SPDX-License-Identifier: MIT
#pragma once

#include "engram/hash.hpp"

namespace engram::detail {

// Keep the scalar and SIMD recurrence in one place. All arithmetic wraps at 64 bits.
template<class Ops>
inline auto avalanche(typename Ops::Value x) noexcept {
    x = Ops::multiply(Ops::template fold<30>(x), Ops::broadcast(0xd6e8feb86659fd93ULL));
    x = Ops::multiply(Ops::template fold<27>(x), Ops::broadcast(0xa24baed4963ee407ULL));
    return Ops::template fold<31>(x);
}

template<class Ops>
void advance(RollingState& state, HashFrame& frame, std::uint32_t token,
             std::size_t length, std::size_t heads) noexcept {
    const auto word = Ops::broadcast(token);
    for (std::size_t i = 0; i < heads; i += Ops::width) {
        const auto factor = Ops::load(state.factor.data() + i);
        // Descending order preserves the previous step's shorter suffixes.
        for (std::size_t n = length; n >= 2; --n) {
            const auto previous = Ops::load(state.suffix[n - 2].data() + i);
            const auto suffix = Ops::add(Ops::multiply(previous, factor), word);
            Ops::store(state.suffix[n - 1].data() + i, suffix);
            const auto domain = Ops::broadcast(0x8cb92baa72f3d8ddULL * n);
            Ops::store(frame.orders[n - 2].hashes.data() + i,
                       avalanche<Ops>(Ops::add(suffix, domain)));
        }
        Ops::store(state.suffix[0].data() + i, Ops::add(Ops::load(state.initial.data() + i), word));
    }
}

#ifdef ENGRAM_HAS_AVX2
void advance_avx2(RollingState&, HashFrame&, std::uint32_t, std::size_t, std::size_t) noexcept;
#endif

} // namespace engram::detail
