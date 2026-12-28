// SPDX-License-Identifier: MIT
#include "internal.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <type_traits>

namespace simd_dot {
using detail::u16;
using std::uint32_t;

static_assert(std::numeric_limits<float>::is_iec559 && sizeof(float) == 4);

u16 float_to_bf16(float x) noexcept {
    const auto bits = std::bit_cast<uint32_t>(x);
    if ((bits & 0x7fffffffu) > 0x7f800000u)
        return static_cast<u16>((bits >> 16) | 0x40u);
    const auto bias = 0x7fffu + ((bits >> 16) & 1u);
    return static_cast<u16>((bits + bias) >> 16);
}

float bf16_to_float(u16 bits) noexcept {
    auto word = static_cast<uint32_t>(bits) << 16;
    if ((bits & 0x7fffu) > 0x7f80u) word |= 0x400000u;
    return std::bit_cast<float>(word);
}

u16 float_to_fp16(float x) noexcept {
    const auto bits = std::bit_cast<uint32_t>(x);
    const auto sign = (bits >> 16) & 0x8000u;
    const auto magnitude = bits & 0x7fffffffu;
    if (magnitude > 0x7f800000u)
        return static_cast<u16>(sign | 0x7e00u | ((bits >> 13) & 0x3ffu));
    if (magnitude >= 0x477ff000u) return static_cast<u16>(sign | 0x7c00u); // 65520
    if (magnitude <= 0x33000000u) return static_cast<u16>(sign); // 2^-25

    if (magnitude < 0x38800000u) { // Subnormal in binary16, units of 2^-24.
        const auto significand = 0x800000u | (magnitude & 0x7fffffu);
        const auto shift = 126u - (magnitude >> 23);
        const auto bias = (1u << (shift - 1)) - 1u + ((significand >> shift) & 1u);
        return static_cast<u16>(sign | ((significand + bias) >> shift));
    }
    const auto bias = 0xfffu + ((magnitude >> 13) & 1u);
    return static_cast<u16>(sign | ((magnitude - 0x38000000u + bias) >> 13));
}

float fp16_to_float(u16 bits) noexcept {
    const auto sign = static_cast<uint32_t>(bits & 0x8000u) << 16;
    const auto exponent = (bits >> 10) & 31u;
    const auto fraction = bits & 0x3ffu;
    if (exponent == 0) {
        if (!fraction) return std::bit_cast<float>(sign);
        const auto shift = static_cast<unsigned>(std::countl_zero(fraction) - 21);
        const auto normalized = ((fraction << shift) & 0x3ffu) << 13;
        return std::bit_cast<float>(sign | ((113u - shift) << 23) | normalized);
    }
    if (exponent == 31) {
        const auto payload = fraction ? (fraction << 13) | 0x400000u : 0u;
        return std::bit_cast<float>(sign | 0x7f800000u | payload);
    }
    return std::bit_cast<float>(sign | ((exponent + 112u) << 23) | (fraction << 13));
}

namespace detail {
namespace {

template<auto Convert, class In, class Out>
void convert(const In* src, Out* dst, size_t n) noexcept {
    for (size_t i = 0; i < n; ++i) dst[i] = Convert(src[i]);
}

template<auto Decode, class T>
float dot(const u16* a, const T* b, size_t n) noexcept {
    float sum = 0;
    for (size_t i = 0; i < n; ++i) {
        if constexpr (std::is_same_v<T, float>) sum += Decode(a[i]) * b[i];
        else sum += Decode(a[i]) * Decode(b[i]);
    }
    return sum;
}

template<auto Decode>
void gemv(const u16* w, const float* x, float* y, size_t rows, size_t cols, size_t m) noexcept {
    for (size_t r = 0; r < rows; ++r) {
        float sums[8]{};
        for (size_t c = 0; c < cols; ++c) {
            const float weight = Decode(w[r * cols + c]);
            for (size_t j = 0; j < m; ++j) sums[j] += weight * x[j * cols + c];
        }
        for (size_t j = 0; j < m; ++j) y[j * rows + r] = sums[j];
    }
}

void exp_array(const float* src, float* dst, size_t n) noexcept {
    for (size_t i = 0; i < n; ++i) dst[i] = std::exp(src[i]);
}

float normalize(const float* x, float* out, size_t n) noexcept {
    float maximum = -std::numeric_limits<float>::infinity();
    size_t peak = 0;
    for (size_t i = 0; i < n; ++i) {
        if (std::isnan(x[i])) {
            const float nan = std::numeric_limits<float>::quiet_NaN();
            if (out) std::fill_n(out, n, nan);
            return nan;
        }
        if (x[i] > maximum) {
            maximum = x[i];
            peak = i;
        }
    }
    if (!std::isfinite(maximum)) {
        if (out && n) {
            const auto ties = std::count(x, x + n, maximum);
            const float p = 1.0f / static_cast<float>(ties);
            for (size_t i = 0; i < n; ++i) out[i] = x[i] == maximum ? p : 0.0f;
        }
        return maximum;
    }

    BlockSum total;
    for (size_t start = 0; start < n; start += 256) {
        float lanes[8]{};
        const size_t end = std::min(start + 256, n);
        for (size_t i = start; i < end; ++i) {
            // For log-sum-exp, keep the leading 1 separate for log1p.
            if (!out && i == peak) continue;
            const float e = std::exp(x[i] - maximum);
            if (out) out[i] = e;
            lanes[i % 8] += e;
        }
        float block = 0;
        for (float lane : lanes) block += lane;
        total.add(block);
    }
    if (!out) return maximum + std::log1p(total.sum);
    const float scale = 1.0f / total.sum;
    for (size_t i = 0; i < n; ++i) out[i] *= scale;
    return maximum;
}

} // namespace

const Kernels scalar{
    convert<float_to_bf16>, convert<float_to_fp16>,
    convert<bf16_to_float>, convert<fp16_to_float>,
    dot<bf16_to_float>, dot<fp16_to_float>, dot<bf16_to_float>, dot<fp16_to_float>,
    gemv<bf16_to_float>, gemv<fp16_to_float>, normalize, exp_array
};

} // namespace detail
} // namespace simd_dot
