// SPDX-License-Identifier: MIT
#include "internal.hpp"

#include <algorithm>
#include <cmath>

namespace mxfp4::detail {
namespace {

std::uint8_t encode(float value, float inverse) noexcept {
    const float v = std::abs(value) * inverse;
    // At a midpoint, the adjacent code with a zero low bit wins.
    const int magnitude = (v > .25f) + (v >= .75f) + (v > 1.25f) + (v >= 1.75f)
                        + (v > 2.5f) + (v >= 3.5f) + (v > 5.f);
    return static_cast<std::uint8_t>(magnitude | (std::signbit(value) ? 8 : 0));
}

void pack(const float* src, BlockMXFP4* dst, std::size_t count) noexcept {
    for (std::size_t b = 0; b < count; ++b, src += block_size) {
        std::uint32_t peak = 0;
        for (std::size_t i = 0; i < block_size; ++i)
            peak = std::max(peak, std::bit_cast<std::uint32_t>(src[i]) & 0x7fffffffu);
        auto& block = dst[b];
        block.e8m0 = choose_exponent(peak);
        if (block.e8m0 == 255) {
            block = {255, {}};
            continue;
        }
        const float inverse = inverse_scale(block.e8m0);
        for (std::size_t i = 0; i < 16; ++i) {
            const int lo = encode(src[i * 2], inverse);
            const int hi = encode(src[i * 2 + 1], inverse);
            block.qs[i] = static_cast<std::uint8_t>(lo | (hi << 4));
        }
    }
}

float decode(const BlockMXFP4& block, std::size_t i, float s) noexcept {
    const unsigned byte = block.qs[i / 2];
    const auto code = (byte >> ((i % 2) * 4)) & 15u;
    return levels[code] * s;
}

void unpack(const BlockMXFP4* src, float* dst, std::size_t count) noexcept {
    for (std::size_t b = 0; b < count; ++b, dst += block_size) {
        const float s = scale(src[b].e8m0);
        for (std::size_t i = 0; i < block_size; ++i) dst[i] = decode(src[b], i, s);
    }
}

// Both kernels accumulate column k into lane k % 8, then use the same tree.
float reduce(const float* a) noexcept {
    const float lo = (a[0] + a[4]) + (a[1] + a[5]);
    const float hi = (a[2] + a[6]) + (a[3] + a[7]);
    return lo + hi;
}

void gemv(const BlockMXFP4* w, const float* x, float* y, std::size_t rows,
          std::size_t stride, std::size_t m) noexcept {
    const std::size_t cols = stride * block_size;
    for (std::size_t r = 0; r < rows; ++r, w += stride) {
        for (std::size_t start = 0; start < m; start += 4) {
            const auto batch = std::min<std::size_t>(4, m - start);
            float acc[4][8]{};
            for (std::size_t b = 0; b < stride; ++b) {
                const float s = scale(w[b].e8m0);
                for (std::size_t i = 0; i < block_size; ++i) {
                    const float value = decode(w[b], i, s);
                    for (std::size_t j = 0; j < batch; ++j) {
                        auto& a = acc[j][i % 8];
                        a = std::fma(value, x[(start + j) * cols + b * block_size + i], a);
                    }
                }
            }
            for (std::size_t j = 0; j < batch; ++j)
                y[(start + j) * rows + r] = reduce(acc[j]);
        }
    }
}

}  // namespace

const Kernels scalar{pack, unpack, gemv};

}  // namespace mxfp4::detail
