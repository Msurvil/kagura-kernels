#include "validate.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>

namespace swiglu_q8 {
namespace {

float activation(float gate, float up, Precision precision) noexcept {
    if (!std::isfinite(gate) || !std::isfinite(up)) {
        return 0.0f;
    }
    const double x = gate;
    // The negative branch avoids overflow in exp for very negative gates.
    const double e = std::exp(-std::abs(x));
    const double silu = x < 0.0 ? (x * e) / (1.0 + e) : x / (1.0 + e);
    constexpr double limit = std::numeric_limits<float>::max();
    const float value = static_cast<float>(std::clamp(silu * up, -limit, limit));
    if (precision == Precision::fp32) {
        return value;
    }

    // Round the unsigned magnitude with an explicit halfway test.
    const auto bits = std::bit_cast<std::uint32_t>(value);
    auto hi = bits >> 16;
    const auto lo = bits & 0xffffu;
    if (lo > 0x8000u || (lo == 0x8000u && (hi & 1u))) {
        ++hi;
    }
    if ((hi & 0x7fffu) == 0x7f80u) {
        --hi; // Saturate BF16 infinity before quantizing.
    }
    return std::bit_cast<float>(hi << 16);
}

void quantize(const float* values, Block& block) noexcept {
    float peak = 0.0f;
    for (std::size_t i = 0; i < block_size; ++i) {
        peak = std::max(peak, std::abs(values[i]));
    }
    block.d = peak == 0.0f ? 0.0f :
        std::max(peak / 127.0f, std::numeric_limits<float>::denorm_min());
    block.bsums[0] = block.bsums[1] = 0;
    for (std::size_t i = 0; i < block_size; ++i) {
        const float normalized = block.d == 0.0f ? 0.0f : values[i] / block.d;
        const int q = std::clamp(static_cast<int>(std::nearbyint(normalized)), -127, 127);
        block.qs[i] = static_cast<std::int8_t>(q);
        block.uq[i] = static_cast<std::uint8_t>(q + 128);
        block.bsums[i / 16] += static_cast<std::int16_t>(q);
    }
}

} // namespace

bool reference(Batch batch, std::span<Block> output, Precision precision) noexcept {
    if (!detail::valid(batch, output, precision)) {
        return false;
    }
    const auto count = batch.rows * batch.width;
    for (std::size_t base = 0; base < count; base += block_size) {
        float values[block_size];
        for (std::size_t i = 0; i < block_size; ++i) {
            values[i] = activation(batch.gate[base + i], batch.up[base + i], precision);
        }
        quantize(values, output[base / block_size]);
    }
    return true;
}

} // namespace swiglu_q8
