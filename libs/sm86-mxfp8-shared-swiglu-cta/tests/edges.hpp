#pragma once

#include "fixture.hpp"

namespace sample {

// Logical coordinates and independent physical offsets for a sparse product.
// Cross both 16-byte vectors of a scale block, a scale boundary and both tails.
inline std::vector<float> sparse(Fixture& data) {
    std::vector<float> expected(data.y.size());
    constexpr int indices[]{0, 15, 16, 31, 32, 63, 64, 1535};
    constexpr int columns[]{5119, 15, 16, 31, 32, 63, 64, 0};
    constexpr int rows[]{5119, 0, 31, 32, 255, 256, 511, 512};
    for (int j = 0; j < 8; ++j) {
        const int i = indices[j], k = columns[j], h = rows[j];
        const int offset = i * hidden + k;
        data.gate.values[offset] = j % 2 ? 0xb8 : 0x38; // -1 or +1
        data.gate.exponents[offset / 32] = 126;
        data.up.values[offset] = 0x40; // +2
        data.up.exponents[offset / 32] = 128;
        data.down.values[(i / 16) * hidden * 16 + 16 * h + i % 16] = 0xbc; // -1.5
        data.down.exponents[(i / 32) * hidden + h] = 129;
        for (int m = 0; m < max_tokens; ++m) {
            const float x = j >= 6 ? 256.0f : (m - 3) * 0.25f;
            data.x[m * hidden + k] = x;
            const double g = (j % 2 ? -0.5 : 0.5) * x;
            expected[m * hidden + h] = static_cast<float>(-6 * g / (1 + std::exp(-g)) * 4 * x);
        }
    }
    // Reciprocal extreme scales keep all dot products normal. A flushed
    // E8M0 minimum, a saturated maximum or a lost E4M3 subnormal is visible.
    for (int j = 0; j < 2; ++j) {
        const int i = 128 + j, k = 480 + 32 * j, h = hidden - 2 - j;
        const int pos = i * hidden + k;
        data.gate.values[pos] = 0x38;
        data.up.values[pos] = j ? 1 : 0x38;
        data.gate.exponents[pos / 32] = data.up.exponents[pos / 32] = j ? 254 : 0;
        data.down.values[8 * hidden * 16 + 16 * h + j] = j ? 0x7e : 1;
        data.down.exponents[4 * hidden + h] = j ? 128 : 136;
        for (int m = 0; m < max_tokens; ++m) {
            data.x[m * hidden + k] = j ? 0x1p-127f : 0x1p127f;
            expected[m * hidden + h] = static_cast<float>((j ? 1.75 : 1.0) / (1 + std::exp(-1.0)));
        }
    }
    return expected;
}

inline void check_sparse(std::span<const float> y, std::span<const float> expected) {
    require(y.size() == expected.size(), "bad sparse lengths");
    for (std::size_t j = 0; j < y.size(); ++j) {
        const float bound = 1e-6f + 2e-6f * std::abs(expected[j]);
        require(std::abs(y[j] - expected[j]) <= bound, "incorrect sparse projection");
    }
}

} // namespace sample
