// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>

#if defined(__CUDACC__)
#define SPEC_VERIFY_RNG_HD __host__ __device__
#else
#define SPEC_VERIFY_RNG_HD
#endif

namespace spec_verify {

struct Words {
    std::uint32_t x, y, z, w;
};

// Philox-4x32-10. The low word of the 64-bit key is k0.
SPEC_VERIFY_RNG_HD constexpr Words philox(Words counter, std::uint64_t key) noexcept {
    auto k0 = static_cast<std::uint32_t>(key);
    auto k1 = static_cast<std::uint32_t>(key >> 32);
    for (int round = 0; round < 10; ++round) {
        const auto a = std::uint64_t{0xd2511f53u} * counter.x;
        const auto b = std::uint64_t{0xcd9e8d57u} * counter.z;
        counter = {static_cast<std::uint32_t>(b >> 32) ^ counter.y ^ k0,
                   static_cast<std::uint32_t>(b),
                   static_cast<std::uint32_t>(a >> 32) ^ counter.w ^ k1,
                   static_cast<std::uint32_t>(a)};
        k0 += 0x9e3779b9u;
        k1 += 0xbb67ae85u;
    }
    return counter;
}

enum class Draw : std::uint32_t { accept, bonus, proposal };

// Midpoints of 2^52 equal intervals, strictly inside (0, 1).
SPEC_VERIFY_RNG_HD constexpr double uniform(std::uint64_t seed, std::uint64_t sequence,
                                           std::uint32_t step, Draw draw) noexcept {
    const auto r = philox({static_cast<std::uint32_t>(sequence),
                           static_cast<std::uint32_t>(sequence >> 32),
                           step, static_cast<std::uint32_t>(draw)}, seed);
    const auto bits = (std::uint64_t{r.x} << 20) | (r.y >> 12);
    return static_cast<double>((bits << 1) | 1u) * 0x1p-53;
}

} // namespace spec_verify

#undef SPEC_VERIFY_RNG_HD
