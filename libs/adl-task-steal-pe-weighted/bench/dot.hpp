// SPDX-License-Identifier: MIT
#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>

namespace example {

// A quantized projection. Accumulation wraps modulo 2^32, including the
// unsigned-to-signed interpretation of the final bit pattern.
using Dot = std::int32_t (*)(const std::uint8_t*, const std::int8_t*, std::size_t) noexcept;

constexpr std::int32_t scalar(const std::uint8_t* a, const std::int8_t* b, std::size_t n) noexcept {
    std::uint32_t sum = 0;
    for (std::size_t i = 0; i < n; ++i)
        sum += static_cast<std::uint32_t>(static_cast<int>(a[i]) * b[i]);
    return std::bit_cast<std::int32_t>(sum);
}

struct Kernels {
    Dot avx2 = nullptr;
    Dot vnni = nullptr;

    Dot fastest() const noexcept { return vnni ? vnni : (avx2 ? avx2 : scalar); }
    const char* name() const noexcept { return vnni ? "AVX-VNNI" : (avx2 ? "AVX2" : "scalar"); }
};

Kernels detect() noexcept;

} // namespace example
