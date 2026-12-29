// SPDX-License-Identifier: MIT
#pragma once

#include <mxfp4/mxfp4.hpp>
#include <algorithm>
#include <cmath>
#include <vector>

namespace reference {

using namespace mxfp4;
using Floats = std::vector<float>;
using Weights = std::vector<Block>;
using Doubles = std::vector<double>;

struct Random {
    std::uint32_t seed = 0x738a6d15;

    std::uint32_t next() {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        return seed;
    }

    Floats inputs(std::size_t count) {
        Floats x(count);
        for (auto& v : x)
            v = static_cast<float>(next() >> 8) * 0x1p-23f - 1.0f;
        return x;
    }

    Weights weights(std::size_t rows, std::size_t width) {
        Weights w(rows * blocks(width));
        const int base = 126 - static_cast<int>(std::log2(static_cast<double>(width)) / 2);
        for (auto& b : w) {
            b.exponent = static_cast<std::uint8_t>(base - static_cast<int>(next() % 3));
            for (auto& x : b.data) x = static_cast<std::uint8_t>(next());
        }
        return w;
    }
};

// Independent direct evaluation, using the original float input. No library
// decoder, Q8 rounding, integer dots or blocked activation layout here.
inline double weight(const Block& block, std::size_t k) {
    constexpr double lut[]{0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6};
    const auto code = (block.data[k / 2] >> (4 * (k % 2))) & 15;
    return std::ldexp(lut[code], static_cast<int>(block.exponent) - 127);
}

inline Doubles matmul(std::span<const Block> w, std::size_t rows, std::size_t width,
                      std::size_t tokens, std::span<const double> x) {
    Doubles result(rows * tokens);
    for (std::size_t r = 0; r < rows; ++r) {
        double sums[max_tokens]{};
        for (std::size_t k = 0; k < width; ++k) {
            const double value = weight(w[r * ((width + 31) / 32) + k / 32], k % 32);
            for (std::size_t m = 0; m < tokens; ++m)
                sums[m] += value * x[m * width + k];
        }
        for (std::size_t m = 0; m < tokens; ++m) result[m * rows + r] = sums[m];
    }
    return result;
}

inline Doubles expert(Shape s, Expert w, const Floats& input) {
    const Doubles x(input.begin(), input.end());
    auto g = matmul(w.gate, s.intermediate, s.hidden, s.tokens, x);
    auto u = matmul(w.up, s.intermediate, s.hidden, s.tokens, x);
    for (std::size_t i = 0; i < g.size(); ++i)
        g[i] = g[i] * u[i] / (1 + std::exp(-g[i]));
    return matmul(w.down, s.hidden, s.intermediate, s.tokens, g);
}

inline double min_cosine(const Floats& output, std::span<const double> ref, std::size_t width) {
    double worst = 1;
    for (std::size_t first = 0; first < ref.size(); first += width) {
        double xy = 0, xx = 0, yy = 0;
        for (std::size_t k = first; k < first + width; ++k) {
            const double x = output[k], y = ref[k];
            xy += x * y;
            xx += x * x;
            yy += y * y;
        }
        const double cosine = xy / std::sqrt(xx * yy);
        if (!std::isfinite(cosine)) return -1;
        worst = std::min(worst, cosine);
    }
    return worst;
}

} // namespace reference
