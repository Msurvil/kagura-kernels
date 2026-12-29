// SPDX-License-Identifier: MIT
#include "block_ops.hpp"

#include <cmath>

namespace mxfp4::detail {
namespace {

void encode(const float* input, BlockQ8_32& out) noexcept {
    float values[block_size];
    float peak = 0.0f;
    for (std::size_t i = 0; i < block_size; ++i) {
        const auto bits = std::bit_cast<std::uint32_t>(input[i]);
        values[i] = (bits & 0x7f800000u) == 0x7f800000u ? 0.0f : input[i];
        peak = std::max(peak, std::abs(values[i]));
    }
    if (peak == 0.0f) {
        out = {};
        return;
    }
    out.scale = block_scale(peak);
    out.sum = 0;
    for (std::size_t i = 0; i < block_size; ++i) {
        const float rounded = std::nearbyint(values[i] / out.scale);
        out.qs[i] = static_cast<std::int8_t>(std::clamp(rounded, -127.0f, 127.0f));
        out.sum += out.qs[i];
    }
}

struct Scalar {
    using Codes = std::array<std::int8_t, block_size>;

    static Codes unpack(const BlockMXFP4& block) noexcept {
        constexpr std::int8_t table[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
        Codes codes;
        for (std::size_t i = 0; i < block.qs.size(); ++i) {
            codes[i] = table[block.qs[i] & 15];
            codes[i + block_size / 2] = table[block.qs[i] >> 4];
        }
        return codes;
    }

    static std::int32_t dot(const Codes& codes, const BlockQ8_32& a) noexcept {
        std::int32_t sum = 0;
        for (std::size_t i = 0; i < block_size; ++i) sum += codes[i] * a.qs[i];
        return sum;
    }
};

}  // namespace

void quantize_scalar(const float* input, std::size_t tokens, std::size_t width,
                     std::size_t stride, BlockQ8_32* dst) noexcept {
    quantize_batch<encode>(input, tokens, width, stride, dst);
}

void apply_scalar(const BlockQ8_32* cache, std::size_t tokens, std::size_t pitch,
                  const BlockMXFP4* weights, std::size_t rows, float* output) noexcept {
    apply_rows<Scalar>(cache, tokens, pitch, weights, rows, output);
}

}  // namespace mxfp4::detail
