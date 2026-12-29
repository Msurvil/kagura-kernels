// SPDX-License-Identifier: MIT
#pragma once

#include <iq3xxs/iq3xxs.hpp>
#include <cstring>

namespace iq3xxs::detail {

using Byte = unsigned char;
using Kernel = void (*)(MatrixView, std::size_t, const BlockQ8K*, float*) noexcept;
void scalar(MatrixView, std::size_t, const BlockQ8K*, float*) noexcept;
void avx2(MatrixView, std::size_t, const BlockQ8K*, float*) noexcept;
void avxvnni(MatrixView, std::size_t, const BlockQ8K*, float*) noexcept;
Kernel resolve(Backend) noexcept;

inline std::size_t row_bytes(MatrixView w) noexcept {
    return w.stride ? w.stride : w.cols / QK_K * sizeof(BlockIQ3XXS);
}

inline const Byte* row_ptr(MatrixView w, std::size_t row) noexcept {
    return static_cast<const Byte*>(w.data) + row * row_bytes(w);
}

// The mapped format is little endian. Rows may be unaligned, including d and
// every other block's scale/sign words.
inline std::uint16_t read_half(const Byte* p) noexcept {
    return static_cast<std::uint16_t>(p[0] | (p[1] << 8));
}

// Fold the common quarter-scale into the exponent of normal binary16
// values. Handle zeros, subnormals and special values via the full decoder.
inline float quarter_scale(const Byte* p) noexcept {
    const std::uint32_t h = read_half(p);
    const auto exp = (h >> 10) & 31;
    if (exp == 0 || exp == 31) return fp16_to_fp32(static_cast<std::uint16_t>(h)) * 0.25f;
    return std::bit_cast<float>(((h & 0x8000u) << 16) | (((h & 0x7fffu) + (110u << 10)) << 13));
}

inline std::uint32_t read_word(const Byte* p) noexcept {
    return std::uint32_t{p[0]} | (std::uint32_t{p[1]} << 8) |
           (std::uint32_t{p[2]} << 16) | (std::uint32_t{p[3]} << 24);
}

inline void write_word(Byte* p, std::uint32_t value) noexcept {
    for (int i = 0; i < 4; ++i)
        p[i] = static_cast<Byte>(value >> (8 * i));
}

inline int magnitude(std::uint32_t grid, int lane) noexcept {
    return static_cast<int>((grid >> (8 * lane)) & 255u);
}

} // namespace iq3xxs::detail
