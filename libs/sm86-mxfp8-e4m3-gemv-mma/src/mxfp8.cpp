// SPDX-License-Identifier: MIT
#include "mxfp8/mxfp8.hpp"

#include <algorithm>
#include <type_traits>

namespace mxfp8 {

BlockMXFP8 quantize(std::span<const float, block_size> input) noexcept {
    // OCP shared exponent = floor(log2(amax)) - floor(log2(448)).
    // Ignore NaNs for amax and count infinities as maximal finite inputs.
    unsigned peak = 0;
    for (float value : input) {
        const unsigned mag = std::bit_cast<std::uint32_t>(value) & 0x7fffffffu;
        if (mag <= 0x7f800000u) peak = std::max(peak, mag);
    }
    const unsigned exponent = std::clamp(peak >> 23, 8u, 254u);
    BlockMXFP8 block{};
    block.scale = static_cast<std::uint8_t>(exponent - 8);
    const float inverse = decode_e8m0(static_cast<std::uint8_t>(254 - block.scale));
    for (int i = 0; i < block_size; ++i)
        block.values[i] = encode_e4m3(input[i] * inverse);
    return block;
}

void dequantize(const BlockMXFP8& block, std::span<float, block_size> out) noexcept {
    for (int i = 0; i < block_size; ++i)
        out[i] = dequantize_value(block.values[i], block.scale);
}

void dequantize_bf16(const BlockMXFP8& block, std::span<BFloat16, block_size> out) noexcept {
    for (int i = 0; i < block_size; ++i)
        out[i] = to_bf16(dequantize_value(block.values[i], block.scale));
}

template<class T>
static bool reference(const T* x, const BlockMXFP8* weights, float* y,
                      int m, int n, int k) noexcept {
    if (!x || !weights || !y || m < 1 || n < 1 || k < 1 || k % block_size) return false;
    const std::size_t blocks = k / block_size;
    for (int row = 0; row < m; ++row) {
        const T* input = x + static_cast<std::size_t>(row) * k;
        for (int col = 0; col < n; ++col) {
            const auto* w = weights + static_cast<std::size_t>(col) * blocks;
            float sum = 0;
            for (std::size_t b = 0; b < blocks; ++b) {
                for (int i = 0; i < block_size; ++i) {
                    const auto a = input[b * block_size + i];
                    const float v = dequantize_value(w[b].values[i], w[b].scale);
                    if constexpr (std::is_same_v<T, BFloat16>)
                        sum += from_bf16(a) * from_bf16(to_bf16(v));
                    else
                        sum += a * v;
                }
            }
            y[static_cast<std::size_t>(row) * n + col] = sum;
        }
    }
    return true;
}

bool reference_gemm(const float* x, const BlockMXFP8* weights, float* y,
                    int m, int n, int k) noexcept {
    return reference(x, weights, y, m, n, k);
}

bool reference_gemm(const BFloat16* x, const BlockMXFP8* weights, float* y,
                    int m, int n, int k) noexcept {
    return reference(x, weights, y, m, n, k);
}

}  // namespace mxfp8
