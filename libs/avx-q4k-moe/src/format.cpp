// SPDX-License-Identifier: MIT
#include "detail.hpp"

#include <algorithm>
#include <cmath>

namespace avx_q4k_moe {
namespace {

// Nonnegative, finite scales only. Round subnormals up so the largest
// sub-block still fits in 6 bits, even with very coarse FP16 spacing.
std::uint16_t to_half(float value) noexcept {
    if (value < 0x1p-14f) {
        return static_cast<std::uint16_t>(std::ceil(value * 0x1p24f));
    }
    // Normal scales use nearest, ties to even.
    const auto bits = std::bit_cast<std::uint32_t>(value) - (112u << 23);
    return static_cast<std::uint16_t>((bits + 0xfffu + ((bits >> 13) & 1u)) >> 13);
}

std::uint8_t code(float value, float step, int max_code) noexcept {
    if (step == 0) return 0;
    return static_cast<std::uint8_t>(std::clamp(std::round(value / step),
                                                0.0f, static_cast<float>(max_code)));
}

} // namespace

ScalesMins unpack_scales_mins(const BlockQ4K& block) noexcept {
    return detail::decode(block);
}

void pack_scales_mins(BlockQ4K& block, const ScalesMins& values) noexcept {
    for (int j = 0; j < 4; ++j) {
        const unsigned s = values.scales[j + 4] & 63u;
        const unsigned m = values.mins[j + 4] & 63u;
        block.scales[j] = static_cast<std::uint8_t>((values.scales[j] & 63u) | ((s >> 4) << 6));
        block.scales[j + 4] = static_cast<std::uint8_t>((values.mins[j] & 63u) | ((m >> 4) << 6));
        block.scales[j + 8] = static_cast<std::uint8_t>((s & 15u) | ((m & 15u) << 4));
    }
}

BlockQ4K quantize_q4k(std::span<const float, QK_K> weights) noexcept {
    float steps[8], offsets[8];
    float max_step = 0, max_offset = 0;
    for (int g = 0; g < 8; ++g) {
        const auto* first = weights.data() + g * 32;
        const auto [low, high] = std::minmax_element(first, first + 32);
        offsets[g] = -std::min(0.0f, *low);
        steps[g] = (*high + offsets[g]) / 15.0f;
        max_step = std::max(steps[g], max_step);
        max_offset = std::max(offsets[g], max_offset);
    }
    BlockQ4K block{};
    block.d = to_half(max_step / 63.0f);
    block.dmin = to_half(max_offset / 63.0f);
    const float d = detail::from_half(block.d), dm = detail::from_half(block.dmin);
    ScalesMins fields{};
    for (int g = 0; g < 8; ++g) {
        fields.scales[g] = code(steps[g], d, 63);
        fields.mins[g] = code(offsets[g], dm, 63);
        const float step = d * fields.scales[g], offset = dm * fields.mins[g];
        for (int j = 0; j < 32; ++j) {
            const auto q = code(weights[g * 32 + j] + offset, step, 15);
            block.qs[(g / 2) * 32 + j] |= static_cast<std::uint8_t>(q << (4 * (g % 2)));
        }
    }
    pack_scales_mins(block, fields);
    return block;
}

void dequantize_q4k(const BlockQ4K& block, std::span<float, QK_K> out) noexcept {
    const auto fields = detail::decode(block);
    const float d = detail::from_half(block.d), dm = detail::from_half(block.dmin);
    for (int g = 0; g < 8; ++g) {
        const float scale = d * fields.scales[g], offset = dm * fields.mins[g];
        for (int j = 0; j < 32; ++j) {
            const int q = (block.qs[32 * (g / 2) + j] >> (4 * (g % 2))) & 15;
            out[32 * g + j] = scale * static_cast<float>(q) - offset;
        }
    }
}

void quantize_q8k(std::span<const float, QK_K> input, BlockQ8K& out) noexcept {
    float peak = 0;
    for (float v : input) {
        if (!std::isfinite(v)) {
            // Avoid a non-finite float-to-integer conversion on MLP overflow.
            out = {};
            out.d = std::numeric_limits<float>::quiet_NaN();
            return;
        }
        if (std::abs(v) > std::abs(peak)) peak = v;
    }
    if (peak == 0) {
        out = {};
        return;
    }
    // Map the first signed absolute maximum to -128. The clamp also
    // handles the opposite extreme, for which +128 is unrepresentable.
    out.d = peak * (-1.0f / 128.0f);
    const bool tiny = std::abs(peak) <= 0x1p-119f;
    const float factor = tiny ? 0.0f : -128.0f / peak;
    for (int i = 0; i < 16; ++i) {
        int sum = 0;
        for (int j = i * 16; j < (i + 1) * 16; ++j) {
            const float scaled = tiny ? (input[j] / peak) * -128.0f : input[j] * factor;
            const auto q = static_cast<std::int8_t>(std::clamp(std::nearbyint(scaled), -128.0f, 127.0f));
            out.qs[j] = q;
            sum += q;
        }
        out.bsums[i] = static_cast<std::int16_t>(sum);
    }
}

Status gemv_reference(MatrixView weights, std::size_t rows, std::size_t cols,
                      std::span<const float> input, std::span<float> output) noexcept {
    if (!weights.valid(rows, cols) || input.size() < cols || output.size() < rows) {
        return Status::InvalidArgument;
    }
    float decoded[QK_K];
    for (std::size_t r = 0; r < rows; ++r) {
        float sum = 0;
        for (std::size_t k = 0; k < cols / QK_K; ++k) {
            dequantize_q4k(weights.data[r * weights.row_stride + k], decoded);
            for (std::size_t j = 0; j < QK_K; ++j) sum += decoded[j] * input[k * QK_K + j];
        }
        output[r] = sum;
    }
    return Status::Ok;
}

} // namespace avx_q4k_moe
