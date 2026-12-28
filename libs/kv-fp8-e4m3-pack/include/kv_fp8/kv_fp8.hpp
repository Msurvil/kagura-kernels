// SPDX-License-Identifier: MIT
#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace kv_fp8 {

static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559,
              "kv_fp8 requires IEEE 754 binary32");

enum class Backend { Auto, Scalar, AVX2 };

// An unavailable AVX2 request falls back to Scalar.
[[nodiscard]] Backend selected_backend(Backend requested = Backend::Auto) noexcept;

namespace detail {
constexpr std::uint32_t round_shift(std::uint32_t value, unsigned shift) noexcept {
    // Just below half an ulp, plus one when the retained integer is odd.
    const auto bias = (1u << (shift - 1)) - 1u + ((value >> shift) & 1u);
    return (value + bias) >> shift;
}
} // namespace detail

// Integer-only rounding preserves the sign of zero and of NaNs. Infinities saturate.
[[nodiscard]] constexpr std::uint8_t fp32_to_e4m3fn(float value) noexcept {
    const auto bits = std::bit_cast<std::uint32_t>(value);
    const auto sign = (bits >> 24) & 0x80u;
    const auto mag = bits & 0x7fffffffu;
    if (mag >= 0x43e00000u) { // 448
        return static_cast<std::uint8_t>(sign | (mag > 0x7f800000u ? 0x7fu : 0x7eu));
    }
    if (mag <= 0x3a800000u) { // 2^-10, halfway to the first subnormal
        return static_cast<std::uint8_t>(sign);
    }
    if (mag < 0x3c800000u) { // subnormals have a fixed step of 2^-9
        const auto significand = (mag & 0x7fffffu) | 0x800000u;
        const auto shift = (127u + 23u - 9u) - (mag >> 23);
        return static_cast<std::uint8_t>(sign | detail::round_shift(significand, shift));
    }
    // Rebase the exponent, then drop 20 fraction bits. Carries advance the exponent.
    const auto rebased = mag - ((127u - 7u) << 23);
    return static_cast<std::uint8_t>(sign | detail::round_shift(rebased, 20));
}

[[nodiscard]] constexpr float e4m3fn_to_fp32(std::uint8_t code) noexcept {
    const auto sign = static_cast<std::uint32_t>(code & 0x80u) << 24;
    const auto mag = static_cast<std::uint32_t>(code & 0x7fu);
    std::uint32_t bits;
    if (mag == 0x7fu) {
        bits = 0x7fc00000u;
    } else if (mag < 8) {
        bits = std::bit_cast<std::uint32_t>(static_cast<float>(mag) * 0x1p-9f);
    } else {
        bits = (mag << 20) + ((127u - 7u) << 23);
    }
    return std::bit_cast<float>(sign | bits);
}

inline constexpr auto e4m3fn_lut = [] {
    std::array<float, 256> table{};
    for (std::size_t i = 0; i < table.size(); ++i) {
        table[i] = e4m3fn_to_fp32(static_cast<std::uint8_t>(i));
    }
    return table;
}();

static_assert([] {
    for (std::size_t i = 0; i < e4m3fn_lut.size(); ++i) {
        if (fp32_to_e4m3fn(e4m3fn_lut[i]) != i) return false;
    }
    return true;
}());

template<std::size_t B>
struct Block {
    static_assert(B == 32 || B == 64, "block length must be 32 or 64");
    float scale = 1.0f;
    std::uint8_t data[B]{};
};
static_assert(sizeof(Block<32>) == 36 && sizeof(Block<64>) == 68);

// Each pointer spans B floats. Inputs and outputs must not overlap.
template<std::size_t B>
void pack_fp32_to_fp8_block(const float* input, Block<B>& output,
                            Backend backend = Backend::Auto) noexcept;

template<std::size_t B>
void unpack_fp8_block_to_fp32(const Block<B>& input, float* output,
                              Backend backend = Backend::Auto) noexcept;

template<std::size_t B>
[[nodiscard]] float dot_fp32_fp8_block(const float* query, const Block<B>& key,
                                        Backend backend = Backend::Auto) noexcept;

// Widen raw BF16 or IEEE binary16 encodings, retaining NaN signs and payload bits.
[[nodiscard]] constexpr float bf16_to_fp32(std::uint16_t bits) noexcept {
    return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16);
}

[[nodiscard]] constexpr float fp16_to_fp32(std::uint16_t bits) noexcept {
    const auto sign = static_cast<std::uint32_t>(bits & 0x8000u) << 16;
    const auto exp = (bits >> 10) & 31u;
    const auto fraction = static_cast<std::uint32_t>(bits & 1023u);
    if (exp == 0) {
        const float magnitude = static_cast<float>(fraction) * 0x1p-24f;
        return std::bit_cast<float>(sign | std::bit_cast<std::uint32_t>(magnitude));
    }
    const auto exponent = (exp == 31u ? 255u : exp + 112u) << 23;
    return std::bit_cast<float>(sign | exponent | (fraction << 13));
}

template<std::size_t D>
constexpr void bf16_head_to_fp32(const std::uint16_t* input, float* output) noexcept {
    static_assert(D == 64 || D == 128 || D == 192 || D == 256);
    for (std::size_t i = 0; i < D; ++i) output[i] = bf16_to_fp32(input[i]);
}

template<std::size_t D>
constexpr void fp16_head_to_fp32(const std::uint16_t* input, float* output) noexcept {
    static_assert(D == 64 || D == 128 || D == 192 || D == 256);
    for (std::size_t i = 0; i < D; ++i) output[i] = fp16_to_fp32(input[i]);
}

} // namespace kv_fp8
