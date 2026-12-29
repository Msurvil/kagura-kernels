// SPDX-License-Identifier: MIT
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace q15_dsp {

using q15_t = std::int16_t;
using q31_t = std::int32_t;

namespace detail {
constexpr q15_t saturate_q15(std::int64_t x) noexcept {
    return static_cast<q15_t>(x < -32768 ? -32768 : x > 32767 ? 32767 : x);
}

// Inputs leave room for the bias. C++20 signed right shift rounds down.
constexpr std::int64_t round_shift(std::int64_t x, unsigned bits) noexcept {
    return (x + (std::int64_t{1} << (bits - 1)) - (x < 0)) >> bits;
}

constexpr q15_t from_q30(std::int64_t x) noexcept {
    return saturate_q15(round_shift(x, 15));
}
} // namespace detail

constexpr q15_t q15_add(q15_t a, q15_t b) noexcept {
    return detail::saturate_q15(static_cast<std::int32_t>(a) + b);
}

constexpr q15_t q15_sub(q15_t a, q15_t b) noexcept {
    return detail::saturate_q15(static_cast<std::int32_t>(a) - b);
}

constexpr q15_t q15_mul_round(q15_t a, q15_t b) noexcept {
    return detail::from_q30(static_cast<std::int32_t>(a) * b);
}

// Fused Q15 accumulator + product, with one rounding and saturation at the end.
constexpr q15_t q15_mac(q15_t acc, q15_t a, q15_t b) noexcept {
    return detail::from_q30(static_cast<std::int64_t>(acc) * 32768
                            + static_cast<std::int32_t>(a) * b);
}

constexpr q31_t q31_mul(q31_t a, q31_t b) noexcept {
    const auto result = detail::round_shift(static_cast<std::int64_t>(a) * b, 31);
    // The least possible product is -2^31 * (2^31 - 1). Only +1 can overflow.
    return result > INT32_MAX ? INT32_MAX : static_cast<q31_t>(result);
}

constexpr q15_t fp32_to_q15(float x) noexcept {
    if (x != x) return 0;
    if (x >= 1.0f) return 32767;
    if (x <= -1.0f) return -32768;
    const double scaled = static_cast<double>(x) * 32768.0;
    return detail::saturate_q15(static_cast<std::int32_t>(scaled + (x < 0 ? -0.5 : 0.5)));
}

constexpr float q15_to_fp32(q15_t x) noexcept {
    return static_cast<float>(x) * (1.0f / 32768.0f);
}

// Unsigned binary phase: 0x0000 = 0, 0x4000 = pi/2, 0x8000 = pi.
[[nodiscard]] q15_t q15_sin(std::uint16_t phase) noexcept;
[[nodiscard]] q15_t q15_cos(std::uint16_t phase) noexcept;

enum class Backend { Auto, Scalar, AVX2 };

// An unavailable backend request falls back to Scalar.
[[nodiscard]] Backend resolve_backend(Backend requested = Backend::Auto) noexcept;

// Exact, unshifted Q30 sum of products. Input lengths must match.
[[nodiscard]] std::int64_t dot_q15_q15(std::span<const q15_t> a, std::span<const q15_t> b,
                                       Backend backend = Backend::Auto);

// Valid lags only: output[i] = dot(signal.subspan(i, pattern.size()), pattern).
void cross_correlate_q15(std::span<const q15_t> signal, std::span<const q15_t> pattern,
                         std::span<std::int64_t> output, Backend backend = Backend::Auto);

class FirState {
public:
    static constexpr std::size_t max_taps = 256;

    // Copies 1..256 coefficients. taps[0] multiplies the current sample.
    explicit FirState(std::span<const q15_t> taps);
    void reset() noexcept;

private:
    friend void fir_filter_q15(FirState&, std::span<const q15_t>, std::span<q15_t>, Backend);
    static constexpr std::size_t block_size = 512;
    std::array<q15_t, max_taps> reversed_{};
    std::array<q15_t, max_taps - 1 + block_size> delay_{};
    std::size_t count_;
    std::size_t offset_ = 0;
    bool fits_i32_;
};

// Filters accept equal-length, disjoint or identical input and output spans.
void fir_filter_q15(FirState& state, std::span<const q15_t> input, std::span<q15_t> output,
                    Backend backend = Backend::Auto);

struct BiquadCoefficients {
    q15_t b0 = 0, b1 = 0, b2 = 0, a1 = 0, a2 = 0;
};

struct BiquadState {
    q15_t x1 = 0, x2 = 0, y1 = 0, y2 = 0;
    void reset() noexcept { *this = {}; }
};

// Direct Form I, normalized a0 = 1, feedback terms are subtracted.
void biquad_iir_q15(const BiquadCoefficients& coeff, BiquadState& state,
                    std::span<const q15_t> input, std::span<q15_t> output,
                    Backend backend = Backend::Auto);

} // namespace q15_dsp
