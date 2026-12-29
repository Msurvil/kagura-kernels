// SPDX-License-Identifier: MIT
#include "internal.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace iq3s {
std::uint16_t fp32_to_fp16(float value) noexcept {
    const auto bits = std::bit_cast<std::uint32_t>(value);
    const auto sign = static_cast<std::uint16_t>((bits >> 16) & 0x8000);
    const int exp = static_cast<int>((bits >> 23) & 255);
    const unsigned mantissa = bits & 0x7fffff;
    if (exp >= 143) {
        return static_cast<std::uint16_t>(sign | (exp == 255 && mantissa ? 0x7e00 : 0x7c00));
    }
    if (exp < 102) return sign;
    // Include the hidden bit for subnormals. Round halfway cases toward even.
    const int shift = exp < 113 ? 126 - exp : 13;
    const unsigned significand = exp < 113 ? mantissa | 0x800000 : mantissa;
    const unsigned base = exp < 113 ? 0u : static_cast<unsigned>(exp - 112) << 10;
    const unsigned bias = (1u << (shift - 1)) - 1 + ((significand >> shift) & 1);
    return static_cast<std::uint16_t>(sign | (base + ((significand + bias) >> shift)));
}

Status pack_block(std::uint16_t d, const Codes& codes, BlockIQ3S& out) noexcept {
    BlockIQ3S block{};
    block.d = d;
    for (int k = 0; k < 64; ++k) {
        const auto index = codes.indices[k];
        if (index >= 512) return Status::InvalidArgument;
        block.qs[k] = static_cast<std::uint8_t>(index);
        block.qh[k / 8] |= static_cast<std::uint8_t>((index >> 8) << (k % 8));
    }
    for (int g = 0; g < 8; ++g) {
        if (codes.scales[g] > 15) return Status::InvalidArgument;
        block.scales[g / 2] |= static_cast<std::uint8_t>(codes.scales[g] << (4 * (g & 1)));
    }
    std::memcpy(block.signs, codes.signs, sizeof(block.signs));
    out = block;
    return Status::Ok;
}

void dequantize(const BlockIQ3S& block, std::span<float, QK_K> dst) noexcept {
    const float d = fp16_to_fp32(block.d);
    for (int g = 0; g < 8; ++g) {
        std::int8_t weights[32];
        detail::unpack_group(block, g, weights);
        const float scale = d * static_cast<float>(detail::multiplier(block, g));
        for (int k = 0; k < 32; ++k) dst.data()[32 * g + k] = scale * weights[k];
    }
}

Status quantize_q8k(std::span<const float> src, std::span<BlockQ8K> dst) noexcept {
    if (src.size() % QK_K || dst.size() < src.size() / QK_K) return Status::InvalidArgument;
    for (std::size_t b = 0; b < src.size() / QK_K; ++b) {
        const float* x = src.data() + b * QK_K;
        auto& q = dst[b];
        float peak = 0;
        for (std::size_t j = 0; j < QK_K; ++j) {
            if (!std::isfinite(x[j])) return Status::OutOfRange;
            if (std::abs(x[j]) > std::abs(peak)) peak = x[j];
        }
        if (peak == 0) {
            q = {};
            continue;
        }
        // Use the sign of the first absolute maximum as in Q8_K.
        const float inverse = -127.0f / peak;
        q.d = std::isfinite(inverse) ? 1.0f / inverse : peak / -127.0f;
        for (int g = 0; g < 16; ++g) {
            int sum = 0;
            for (int k = 0; k < 16; ++k) {
                const int j = 16 * g + k;
                const float scaled = std::isfinite(inverse) ? x[j] * inverse : (x[j] / peak) * -127.0f;
                const int v = static_cast<int>(std::nearbyint(scaled));
                q.qs[j] = static_cast<std::int8_t>(v);
                sum += v;
            }
            q.bsums[g] = static_cast<std::int16_t>(sum);
        }
    }
    return Status::Ok;
}

namespace {
// Offline encoder. Alternate nearest 4-tuples with a least-squares scale fit.
struct Fit {
    float error = 0;
    float cross = 0;
    float norm = 0;
    std::uint16_t indices[8]{};
};

Fit fit_group(const float* x, float scale) noexcept {
    Fit fit;
    for (int j = 0; j < 8; ++j, x += 4) {
        float best = std::numeric_limits<float>::infinity();
        float cross = 0, norm = 0;
        for (std::size_t i = 0; i < iq3s_grid.size(); ++i) {
            const auto word = iq3s_grid[i];
            float xy = 0, yy = 0, error = 0;
            for (int c = 0; c < 4; ++c) {
                const auto v = static_cast<float>((word >> (8 * c)) & 255);
                const float diff = x[c] - scale * v;
                error += diff * diff;
                xy += x[c] * v;
                yy += v * v;
            }
            if (error < best) {
                best = error;
                cross = xy;
                norm = yy;
                fit.indices[j] = static_cast<std::uint16_t>(i);
            }
        }
        fit.error += best;
        fit.cross += cross;
        fit.norm += norm;
    }
    return fit;
}

Status encode(const float* src, BlockIQ3S& block) noexcept {
    float x[QK_K];
    Codes codes{};
    for (std::size_t k = 0; k < QK_K; ++k) {
        x[k] = std::abs(src[k]);
        if (!(x[k] <= 65504.0f * 31 * 15)) return Status::OutOfRange;
        if (src[k] < 0) codes.signs[k / 8] |= static_cast<std::uint8_t>(1u << (k % 8));
    }

    float local[8]{};
    float largest = 0;
    for (int g = 0; g < 8; ++g) {
        const float* row = x + 32 * g;
        const float peak = *std::max_element(row, row + 32);
        if (peak == 0) continue;
        float best = std::numeric_limits<float>::infinity();
        for (float divisor : {15.f, 12.f, 9.f}) {
            float scale = peak / divisor;
            for (int step = 0; step < 3; ++step) {
                const Fit fit = fit_group(row, scale);
                scale = fit.cross / fit.norm;
                if (fit.error < best) {
                    best = fit.error;
                    local[g] = scale;
                }
            }
        }
        largest = std::max(largest, local[g]);
    }

    const auto half = fp32_to_fp16(std::min(largest / 31, 65504.f));
    const float d = fp16_to_fp32(half);
    if (d == 0) {
        block = {};
        return Status::Ok;
    }
    for (int g = 0; g < 8; ++g) {
        const int center = static_cast<int>(std::min(local[g] / (2 * d), 15.f));
        float best = std::numeric_limits<float>::infinity();
        for (int s = std::max(0, center - 1); s <= std::min(15, center + 1); ++s) {
            const Fit fit = fit_group(x + 32 * g, d * static_cast<float>(1 + 2 * s));
            if (fit.error < best) {
                best = fit.error;
                codes.scales[g] = static_cast<std::uint8_t>(s);
                std::copy_n(fit.indices, 8, codes.indices + 8 * g);
            }
        }
    }
    return pack_block(half, codes, block);
}
} // namespace

Status quantize_iq3s(std::span<const float> src, std::span<BlockIQ3S> dst) noexcept {
    if (src.size() % QK_K || dst.size() < src.size() / QK_K) return Status::InvalidArgument;
    for (std::size_t b = 0; b < src.size() / QK_K; ++b) {
        const auto status = encode(src.data() + b * QK_K, dst[b]);
        if (status != Status::Ok) return status;
    }
    return Status::Ok;
}
} // namespace iq3s
