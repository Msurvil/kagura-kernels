// SPDX-License-Identifier: MIT
#pragma once

#include "vision_patch/preprocess.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <type_traits>

namespace vision_patch::detail {

using Byte = std::uint8_t;
using Half = std::uint16_t;

struct Kernels {
    void (*horizontal)(const Byte*, int src_width, int dst_width, Filter, ResizeBlock*, int slot);
    void (*vertical)(Byte*, int dst_width, Filter, const ResizeBlock*, const int* slots, float t);
    void (*pack_f32)(Image, float*, Size patch, const Normalization&);
    void (*pack_f16)(Image, Half*, Size patch, const Normalization&);
};
extern const Kernels scalar;
#ifdef VISION_PATCH_HAS_AVX2
extern const Kernels avx2;
#endif

// Hermite form keeps constant samples exact. Keep this operation order in SIMD.
inline float cubic(float a, float b, float c, float d, float t) noexcept {
    const float delta = c - b;
    const float left = (c - a) * 0.5f;
    const float right = (d - b) * 0.5f;
    const float third = (left + right) - 2.0f * delta;
    const float second = (delta - left) - third;
    return std::fma(t, std::fma(t, std::fma(t, third, second), left), b);
}

inline Half binary16(float value) noexcept {
    const auto bits = std::bit_cast<std::uint32_t>(value);
    const auto sign = (bits >> 16) & 0x8000u;
    const auto mag = bits & 0x7fffffffu;
    if (mag >= 0x47800000u) {
        return static_cast<Half>(sign | (mag > 0x7f800000u ? 0x7e00u : 0x7c00u));
    }
    if (mag < 0x33000000u) return static_cast<Half>(sign);
    // Include the implicit leading one when shifting into the subnormal range.
    const bool small = mag < 0x38800000u;
    const auto shift = small ? 126u - (mag >> 23) : 13u;
    const auto mantissa = small ? ((mag & 0x7fffffu) | 0x800000u) : (mag - 0x38000000u);
    const auto bias = (1u << (shift - 1)) - 1u + ((mantissa >> shift) & 1u);
    return static_cast<Half>(sign | ((mantissa + bias) >> shift));
}

template<class T>
inline T normalized(Byte pixel, const Normalization& norm, int channel) noexcept {
    const auto c = static_cast<std::size_t>(channel);
    const float v = (static_cast<float>(pixel) / 255.0f - norm.mean[c]) / norm.stddev[c];
    if constexpr (std::is_same_v<T, Half>) return binary16(v);
    else return v;
}

// Both backends visit the same spans. A zero patch is the internal planar sentinel.
template<class T, class Converter>
void pack_rows(Image image, T* out, Size patch, const Converter& convert) noexcept {
    const int w = image.size.width;
    const auto height = static_cast<std::size_t>(image.size.height);
    if (patch.width == 0) {
        const auto plane = static_cast<std::size_t>(w) * height;
        for (std::size_t y = 0; y < height; ++y) {
            convert.planar(image.data.data() + image.stride * y, out, w, plane);
            out += w;
        }
    } else {
        const auto step = static_cast<std::size_t>(patch.height);
        for (std::size_t y = 0; y < height; y += step) {
            for (int x = 0; x < w; x += patch.width) {
                for (std::size_t dy = 0; dy < step; ++dy) {
                    const auto* row = image.data.data() + image.stride * (y + dy) + 3 * x;
                    convert.interleaved(row, out, patch.width * 3);
                    out += patch.width * 3;
                }
            }
        }
    }
}

}  // namespace vision_patch::detail
