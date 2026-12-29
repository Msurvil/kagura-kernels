// SPDX-License-Identifier: MIT
#pragma once

#include "dot_internal.hpp"

#include <algorithm>
#include <immintrin.h>

namespace t25::detail {

// Even the sum of all absolute products per block fits in a signed dword.
// Widen between blocks so the result stays exact for long expert rows.
template<std::size_t Width, class Step>
std::int64_t dot_blocks(const std::uint8_t* a, const std::int8_t* w,
                        std::size_t n, Step step) noexcept {
    std::int64_t total = 0;
    while (n >= Width) {
        const auto count = std::min<std::size_t>(n - n % Width, 32768);
        __m256i sum = _mm256_setzero_si256();
        for (std::size_t i = 0; i < count; i += Width) {
            sum = step(sum, a + i, w + i);
        }
        alignas(32) std::int32_t lanes[8];
        _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), sum);
        for (auto lane : lanes) {
            total += lane;
        }
        a += count;
        w += count;
        n -= count;
    }
    return total + dot_scalar(a, w, n);
}

} // namespace t25::detail
