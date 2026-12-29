#include "q80/gemv.hpp"

#include <algorithm>
#include <cmath>

namespace q80 {
namespace {

// The caller supplies a nonnegative finite binary32 value <= 65504.
constexpr std::uint16_t encode_scale(float value) noexcept {
    const auto bits = std::bit_cast<std::uint32_t>(value);
    const auto exponent = bits >> 23;
    if (exponent < 102) { // below half the smallest subnormal
        return 0;
    }
    const auto shift = exponent < 113 ? 126u - exponent : 13u;
    const auto significand = (bits & 0x7fffffu) | 0x800000u;
    const auto base = exponent < 113 ? 0u : (exponent - 113u) << 10;
    const auto kept = significand >> shift;
    const auto halfway = 1u << (shift - 1);
    const auto remainder = significand & ((halfway << 1) - 1);
    const auto round_up = remainder > halfway || (remainder == halfway && (kept & 1u));
    return static_cast<std::uint16_t>(base + kept + round_up);
}

float block_product(const Block& w, const Block& x) noexcept {
    // Every product and partial sum is an exact integer in binary32.
    float dot = 0.0f;
    for (int i = 0; i < block_size; ++i) {
        dot += static_cast<float>(w.qs[i]) * static_cast<float>(x.qs[i]);
    }
    const float scale = decode_scale(w.d) * decode_scale(x.d);
    return dot * scale;
}

} // namespace

bool quantize(std::span<const float> input, std::span<Block> output) noexcept {
    if (input.empty() || input.size() % block_size != 0 ||
        output.size() < input.size() / block_size) {
        return false;
    }
    for (std::size_t b = 0; b < input.size() / block_size; ++b) {
        const auto values = input.subspan(b * block_size, block_size);
        float peak = 0.0f;
        for (const float value : values) {
            if (!std::isfinite(value)) {
                return false;
            }
            peak = (std::max)(peak, std::abs(value));
        }
        const float scale = peak / 127.0f;
        if (scale > 65504.0f) {
            return false;
        }
        Block& block = output[b];
        block.d = encode_scale(scale);
        for (int i = 0; i < block_size; ++i) {
            const float value = block.d == 0 ? 0.0f : values[i] / scale;
            block.qs[i] = static_cast<std::int8_t>(std::round(value));
        }
    }
    return true;
}

bool reference(Shape shape, std::span<const Block> weights,
               std::span<const Block> inputs, std::span<float> output) noexcept {
    if (!shape.valid()) {
        return false;
    }
    const auto blocks = static_cast<std::size_t>(shape.k / block_size);
    const auto rows = static_cast<std::size_t>(shape.n);
    const auto tokens = static_cast<std::size_t>(shape.m);
    if (weights.size() < rows * blocks || inputs.size() < tokens * blocks ||
        output.size() < tokens * rows) {
        return false;
    }
    for (std::size_t token = 0; token < tokens; ++token) {
        for (std::size_t row = 0; row < rows; ++row) {
            float partial[8]{};
            for (std::size_t b = 0; b < blocks; ++b) {
                partial[(b / 4) % 8] += block_product(weights[row * blocks + b],
                                                       inputs[token * blocks + b]);
            }
            // Same four-block stripes and binary tree as the eight groups in a warp.
            for (int offset = 4; offset > 0; offset /= 2) {
                for (int i = 0; i < offset; ++i) {
                    partial[i] += partial[i + offset];
                }
            }
            output[token * rows + row] = partial[0];
        }
    }
    return true;
}

} // namespace q80
