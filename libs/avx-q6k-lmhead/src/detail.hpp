// SPDX-License-Identifier: MIT
#pragma once

#include "avx_q6k_lmhead.hpp"

#include <bit>
#include <cstring>
#include <limits>

namespace q6k::detail {

static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

// Keep helpers local to each ISA so a debug linker cannot substitute an
// AVX-compiled copy for the baseline scalar implementation.
static inline float from_half(std::uint16_t bits) noexcept {
    const unsigned exponent = (bits >> 10) & 31;
    const unsigned fraction = bits & 1023;
    if (exponent == 0) {
        return static_cast<float>(fraction) * ((bits & 0x8000) ? -0x1p-24f : 0x1p-24f);
    }
    const auto sign = static_cast<std::uint32_t>(bits & 0x8000) << 16;
    const auto exp32 = exponent == 31 ? 255u : exponent + 112u;
    return std::bit_cast<float>(sign | (exp32 << 23) | (fraction << 13));
}

static inline float block_scale(const std::byte* bytes) noexcept {
    std::uint16_t bits;
    std::memcpy(&bits, bytes + offsetof(BlockQ6K, d), sizeof(bits));
    return from_half(bits);
}

// Within each 128-weight half, four 32-wide planes share high bits.
static inline int unpack(const BlockQ6K& block, std::size_t i) noexcept {
    const auto plane = (i / 32) % 4;
    const int low = block.ql[(i / 128) * 64 + i % 64] >> ((plane / 2) * 4);
    const int high = block.qh[(i / 128) * 32 + i % 32] >> (2 * plane);
    return ((low & 15) | ((high & 3) << 4)) - 32;
}

// Compute n consecutive vocabulary rows into an [m,n] tile with float pitch.
using Kernel = void(const std::byte* weights, std::size_t stride,
                    const BlockQ8K* x, std::size_t blocks, std::size_t m,
                    std::size_t n, float* output, std::size_t pitch) noexcept;
Kernel scalar;
Kernel avx2;
Kernel avx_vnni;
Kernel* resolve(Backend backend) noexcept;

}  // namespace q6k::detail
