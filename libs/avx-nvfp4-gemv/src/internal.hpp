// SPDX-License-Identifier: MIT
#pragma once

#include <nvfp4/nvfp4.hpp>

#include <array>
#include <bit>
#include <limits>

namespace nvfp4::detail {

static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

inline constexpr float fp4[16] = {
     0.f,  .5f,  1.f,  1.5f,  2.f,  3.f,  4.f,  6.f,
    -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f
};

inline constexpr auto fp8 = [] {
    std::array<float, 256> table{};
    for (unsigned i = 0; i < table.size(); ++i) {
        const unsigned magnitude = i & 127u;
        const unsigned exponent = magnitude >> 3;
        const unsigned mantissa = magnitude & 7u;
        float value = 0.f;
        if (magnitude == 127) {
            value = std::numeric_limits<float>::quiet_NaN();
        } else if (exponent == 0) {
            value = static_cast<float>(mantissa) / 512.f;
        } else {
            value = std::bit_cast<float>(std::uint32_t{((exponent + 120u) << 23) | (mantissa << 20)});
        }
        table[i] = std::bit_cast<float>(std::bit_cast<std::uint32_t>(value) | ((i & 128u) << 24));
    }
    return table;
}();

// Positive, non-NaN input. The smallest normal is 2^-6 and subnormal
// spacing is 2^-9. For normals, keep three mantissa bits and rebase 127 to 7.
static inline std::uint8_t encode_scale(float value) noexcept {
    if (value >= 448.f) return 126;
    if (value < 0x1p-6f) {
        const float units = value * 512.f;
        const auto whole = static_cast<unsigned>(units);
        const float fraction = units - static_cast<float>(whole);
        const bool up = fraction > .5f || (fraction == .5f && (whole & 1u));
        return static_cast<std::uint8_t>(whole + up);
    }
    const auto bits = std::bit_cast<std::uint32_t>(value);
    const auto rounded = bits + 0x7ffffu + ((bits >> 20) & 1u);
    return static_cast<std::uint8_t>((rounded >> 20) - (120u << 3));
}

// Keep the step of a nonzero block representable in both FP32 and E4M3.
static inline std::uint8_t local_scale(float peak, float six_global) noexcept {
    if (peak == 0.f) return 0;
    constexpr float six_min = 6.f * std::numeric_limits<float>::denorm_min();
    if (peak < six_min) peak = six_min;
    const auto code = encode_scale(peak / six_global);
    return code == 0 ? std::uint8_t{1} : code;
}

struct Kernels {
    float (*amax)(std::span<const float>) noexcept;
    void (*quantize)(std::span<const float>, float, std::span<BlockNVFP4>) noexcept;
    void (*dequantize)(std::span<const BlockNVFP4>, float, std::span<float>) noexcept;
    float (*dot)(std::span<const BlockNVFP4>, float, const float*) noexcept;
    void (*gemv)(MatrixViewNVFP4, const float*, float*, std::size_t) noexcept;
};

#ifdef NVFP4_WITH_AVX2
extern const Kernels avx2;
#endif

}  // namespace nvfp4::detail
