#pragma once

#include "kernel.hpp"

#include <algorithm>
#include <cmath>
#include <type_traits>

namespace vision_patch_norm::detail {
namespace {

// Also compiled in the FMA translation unit so the scalar benchmark can
// use native scalar fused operations when the host supports them.
inline double vertical_sample(const Row& row, std::size_t x) noexcept {
    const double base = row.source[x];
    double sum = base;
    for (std::size_t i = 1; i < row.vertical.count; ++i) {
        const double sample = row.source[i * row.stride + x];
        sum = std::fma(sample - base, row.vertical.weights[i], sum);
    }
    return sum;
}

template <class T>
void scalar_row(const Row& row, void* output) noexcept {
    for (std::size_t i = 0; i < row.samples; ++i) {
        row.filtered[i] = vertical_sample(row, i);
    }

    const auto width = static_cast<std::size_t>(row.options.width);
    for (std::size_t block = 0; block < width / row.block_width; ++block) {
        T* dest = static_cast<T*>(output) + block * 3 * row.plane_size;
        const auto* windows = row.horizontal + block * row.block_width;
        for (std::size_t x = 0; x < row.block_width; ++x) {
            const auto& window = windows[x];
            const double* input = row.filtered + 3 * window.first;
            for (std::size_t c = 0; c < 3; ++c) {
                const double base = input[c];
                double sum = base;
                for (std::size_t i = 1; i < window.count; ++i) {
                    sum = std::fma(input[3 * i + c] - base, window.weights[i], sum);
                }
                const double unit = std::clamp(sum, 0.0, 255.0) / 255.0;
                const auto centered = unit - row.options.mean[c];
                const float value = static_cast<float>(centered / row.options.stddev[c]);
                if constexpr (std::is_same_v<T, float>) {
                    dest[c * row.plane_size + x] = value;
                } else {
                    dest[c * row.plane_size + x] = to_bfloat16(value);
                }
            }
        }
    }
}

} // namespace
} // namespace vision_patch_norm::detail
