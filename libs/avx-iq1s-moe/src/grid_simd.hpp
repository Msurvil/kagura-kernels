// Copyright (c) 2026 Cleanroom Contributors
// SPDX-License-Identifier: MIT
#pragma once

#include "iq1s_moe/iq1s.hpp"

#include <immintrin.h>

namespace iq1s_moe {

// Four adjacent grid indices share one high word, scale and delta.
struct GridSubBlock {
    GridSubBlock(const IQ1SBlock &block, std::size_t sub) noexcept
        : low(block.qs + sub * 4U), high(block.qh[sub]) {}

    [[nodiscard]] __m128i load(std::size_t within) const noexcept {
        const auto extension = (high >> (3U * within)) & 7U;
        const auto &grid = kStandardGrid[low[within] | (extension << 8U)];
        // Read exactly eight bytes, including for the last grid entry.
        return _mm_loadl_epi64(reinterpret_cast<const __m128i *>(grid.data()));
    }

    [[nodiscard]] int multiplier() const noexcept {
        return 2 * static_cast<int>((high >> 12U) & 7U) + 1;
    }

    [[nodiscard]] unsigned sign() const noexcept { return high >> 15U; }

private:
    const std::uint8_t *low;
    unsigned high;
};

} // namespace iq1s_moe
