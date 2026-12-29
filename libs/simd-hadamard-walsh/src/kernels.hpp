// SPDX-License-Identifier: MIT
#pragma once

#include "internal.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <numbers>

namespace shw::detail {

inline constexpr std::size_t block_size = 64;
inline constexpr std::size_t tile_size = 4096;

// All supported scales are powers of two times either 1 or sqrt(2)/2.
inline float normalization(std::size_t n) noexcept {
    static constexpr auto scales = [] {
        std::array<float, std::bit_width(max_size)> table{1.0f, std::numbers::sqrt2_v<float> * 0.5f};
        for (std::size_t i = 2; i < table.size(); ++i) table[i] = table[i - 2] * 0.5f;
        return table;
    }();
    return scales[static_cast<std::size_t>(std::countr_zero(n))];
}

// A radix-4 pass fuses consecutive radix-2 stages, preserving their addition order.
// Only the final stores of the full transform need a normalization multiplier.
template<class Ops, bool Radix4, bool Final>
void pass(float* data, std::size_t n, std::size_t stride, float scale) noexcept {
    const auto multiplier = Ops::broadcast(scale);
    const auto group = stride * (Radix4 ? 4 : 2);
    for (std::size_t base = 0; base < n; base += group) {
        for (std::size_t j = 0; j < stride; j += Ops::width) {
            auto* p = data + base + j;
            const auto a = Ops::load(p);
            const auto b = Ops::load(p + stride);
            const auto s = Ops::add(a, b);
            const auto d = Ops::sub(a, b);
            if constexpr (Radix4) {
                const auto c = Ops::load(p + 2 * stride);
                const auto e = Ops::load(p + 3 * stride);
                const auto t = Ops::add(c, e);
                const auto u = Ops::sub(c, e);
                Ops::template store<Final>(p,              Ops::add(s, t), multiplier);
                Ops::template store<Final>(p + stride,     Ops::add(d, u), multiplier);
                Ops::template store<Final>(p + 2 * stride, Ops::sub(s, t), multiplier);
                Ops::template store<Final>(p + 3 * stride, Ops::sub(d, u), multiplier);
            } else {
                Ops::template store<Final>(p, s, multiplier);
                Ops::template store<Final>(p + stride, d, multiplier);
            }
        }
    }
}

template<class Ops, bool Final>
void combine(float* data, std::size_t n, std::size_t stride, float scale) noexcept {
    while (4 * stride < n) {
        pass<Ops, true, false>(data, n, stride, scale);
        stride *= 4;
    }
    if (2 * stride == n) pass<Ops, false, Final>(data, n, stride, scale);
    else pass<Ops, true, Final>(data, n, stride, scale);
}

template<class Ops, bool Rotate>
void large(const float* input, float* output, const std::uint8_t* signs,
           std::size_t n, float scale) noexcept {
    // Finish all local stages in a 16 KiB tile before moving to the next tile.
    const auto tile = std::min(n, tile_size);
    for (std::size_t i = 0; i < n; i += tile) {
        for (std::size_t j = i; j < i + tile; j += block_size) {
            Ops::template block<block_size, Rotate, false>(
                input + j, output + j, Rotate ? signs + j / 8 : nullptr, 1.0f);
        }
        if (tile == n) combine<Ops, true>(output, n, block_size, scale);
        else combine<Ops, false>(output + i, tile, block_size, 1.0f);
    }
    if (tile < n) combine<Ops, true>(output, n, tile, scale);
}

template<class Ops, bool Rotate, std::size_t N>
void small_rows(const float* input, float* output, const std::uint8_t* signs,
                std::size_t rows, float scale) noexcept {
    for (std::size_t i = 0; i < rows; ++i) {
        Ops::template block<N, Rotate, true>(input + i * N, output + i * N, signs, scale);
    }
}

// Select the sign path and fixed-size kernel once per batch.
template<class Ops, bool Rotate>
void transform(const float* input, float* output, const std::uint8_t* signs,
               std::size_t rows, std::size_t n, bool normalize) noexcept {
    const float scale = normalize ? normalization(n) : 1.0f;
    switch (n) {
        case 8:   return small_rows<Ops, Rotate, 8>(input, output, signs, rows, scale);
        case 16:  return small_rows<Ops, Rotate, 16>(input, output, signs, rows, scale);
        case 32:  return small_rows<Ops, Rotate, 32>(input, output, signs, rows, scale);
        case 64:  return small_rows<Ops, Rotate, 64>(input, output, signs, rows, scale);
        case 128: return small_rows<Ops, Rotate, 128>(input, output, signs, rows, scale);
        default:
            for (std::size_t i = 0; i < rows; ++i) {
                large<Ops, Rotate>(input + i * n, output + i * n, signs, n, scale);
            }
    }
}

} // namespace shw::detail
