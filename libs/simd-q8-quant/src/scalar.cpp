// SPDX-License-Identifier: MIT
#include "kernels.h"
#include "activation.h"

#include <algorithm>
#include <bit>

namespace simd_q8::detail {
namespace {

// Input is finite and already saturated to the binary16 range.
std::uint16_t to_half(float x) noexcept {
    const auto bits = std::bit_cast<std::uint32_t>(x);
    const auto sign = (bits >> 16) & 0x8000u;
    const auto magnitude = bits & 0x7fffffffu;
    if (magnitude < 0x38800000u) {
        const auto units = static_cast<unsigned>(std::nearbyint(std::abs(x) * 0x1p24f));
        return static_cast<std::uint16_t>(sign | units);
    }
    // Discard 13 fraction bits, rounding a tie up only for an odd mantissa.
    const auto rounded = magnitude + 0xfffu + ((magnitude >> 13) & 1u);
    return static_cast<std::uint16_t>(sign | ((rounded - 0x38000000u) >> 13));
}

float from_half(std::uint16_t h) noexcept {
    const auto sign = static_cast<std::uint32_t>(h & 0x8000u) << 16;
    const auto exponent = (h >> 10) & 31u;
    const auto fraction = h & 1023u;
    if (!exponent) {
        const float value = static_cast<float>(fraction) * 0x1p-24f;
        return sign ? -value : value;
    }
    const auto e = exponent == 31 ? 255u : exponent + 112u;
    return std::bit_cast<float>(sign | (e << 23) | (fraction << 13));
}

float silu(float x) noexcept {
    if (!(x >= min_gate)) return negative_tail(x);
    const float z = -std::min(x, max_gate);
    const float biased = std::fma(z, log2e, bias);
    const float scale = std::bit_cast<float>(std::bit_cast<std::uint32_t>(biased) << 23);
    const float r = std::fma(bias - biased, ln2, z);
    const float r2 = r * r;
    const float high = std::fma(r, 1.0f / 120, fourth);
    const float low = std::fma(r, 1.0f / 6, 0.5f);
    const float p = std::fma(r2, std::fma(r2, high, low), 1.0f + r);
    return x / std::fma(scale, p, 1.0f);
}

void activate(const float* gate, const float* up, float* out, std::size_t n) noexcept {
    for (std::size_t i = 0; i < n; ++i)
        out[i] = finite_or_zero(silu(gate[i]) * up[i]);
}

}  // namespace

template<class B>
void pack_scalar(const float* x, B& block) noexcept {
    float peak = 0;
    float clean[block_size];
    for (std::size_t i = 0; i < block_size; ++i) {
        clean[i] = finite_or_zero(x[i], input_limit<B>);
        peak = std::max(peak, std::abs(clean[i]));
    }
    constexpr float floor = half_header<B> ? 0x1p-24f : std::numeric_limits<float>::denorm_min();
    if (peak == 0 || (half_header<B> && peak <= 0x1p-25f)) {
        block = {};
        return;
    }
    const float d = std::max(peak / 127.0f, floor);
    const bool tiny = peak < small_peak<B>;
    const float inv = tiny ? 0.0f : 127.0f / peak;
    int sum = 0;
    for (std::size_t i = 0; i < block_size; ++i) {
        const float scaled = tiny ? std::clamp(clean[i] / d, -127.0f, 127.0f) : clean[i] * inv;
        const auto q = static_cast<std::int8_t>(std::nearbyint(scaled));
        block.qs[i] = q;
        sum += q;
    }
    const float s = d * static_cast<float>(sum);
    if constexpr (half_header<B>) {
        block.d = to_half(d);
        block.s = to_half(finite_or_zero(s, half_max));
    } else {
        block.d = d;
        block.s = finite_or_zero(s);
    }
}

template void pack_scalar(const float*, BlockQ8_1&) noexcept;
template void pack_scalar(const float*, BlockQ8_1F32&) noexcept;

namespace {

template<class B>
void fp32(const float* src, B* dst, std::size_t blocks) noexcept {
    for (std::size_t i = 0; i < blocks; ++i)
        pack_scalar(src + i * block_size, dst[i]);
}

template<class B>
void bf16(const std::uint16_t* src, B* dst, std::size_t blocks) noexcept {
    for (std::size_t i = 0; i < blocks; ++i) {
        float x[block_size];
        for (std::size_t j = 0; j < block_size; ++j)
            x[j] = std::bit_cast<float>(static_cast<std::uint32_t>(src[i * block_size + j]) << 16);
        pack_scalar(x, dst[i]);
    }
}

template<class B>
void fused(const float* gate, const float* up, B* dst, std::size_t blocks) noexcept {
    for (std::size_t i = 0; i < blocks; ++i) {
        float x[block_size];
        activate(gate + i * block_size, up + i * block_size, x, block_size);
        pack_scalar(x, dst[i]);
    }
}

template<class B>
void decode(const B* src, float* dst, std::size_t blocks) noexcept {
    for (std::size_t i = 0; i < blocks; ++i) {
        float d;
        if constexpr (half_header<B>) d = from_half(src[i].d);
        else d = src[i].d;
        for (std::size_t j = 0; j < block_size; ++j)
            dst[i * block_size + j] = d * static_cast<float>(src[i].qs[j]);
    }
}

}  // namespace

constinit const Kernels scalar = {
    {fp32, bf16, fused, decode}, {fp32, bf16, fused, decode}, activate
};
}  // namespace simd_q8::detail
