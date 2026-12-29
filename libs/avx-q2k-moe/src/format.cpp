// SPDX-License-Identifier: MIT
#include "internal.hpp"

#include <algorithm>
#include <cmath>

namespace q2k {
namespace {

// Nonnegative finite scales only. Round to nearest, ties to even, saturating
// at the largest finite binary16 value.
std::uint16_t half_scale(float value) noexcept {
    if (value >= 65504.0f) return 0x7bff;
    if (value < 0x1p-14f) {
        const float scaled = value * 0x1p24f;
        const auto whole = static_cast<unsigned>(scaled);
        const float frac = scaled - static_cast<float>(whole);
        return static_cast<std::uint16_t>(whole + (frac > 0.5f || (frac == 0.5f && (whole & 1u))));
    }
    const auto bits = std::bit_cast<std::uint32_t>(value) - (112u << 23);
    return static_cast<std::uint16_t>((bits + 4095u + ((bits >> 13) & 1u)) >> 13);
}

std::uint8_t rounded_code(float value, float upper) noexcept {
    return static_cast<std::uint8_t>(std::clamp(value, 0.0f, upper) + 0.5f);
}

void decode(const BlockQ2K& block, float* out) noexcept {
    const float d = detail::from_half(block.d);
    const float dmin = detail::from_half(block.dmin);
    for (std::size_t i = 0; i < QK_K; ++i) {
        const auto sm = block.scales[i / 16];
        const auto packed = block.qs[(i / 128) * 32 + i % 32];
        const int q = (packed >> (2 * ((i / 32) % 4))) & 3;
        out[i] = d * static_cast<float>((sm & 15) * q) - dmin * static_cast<float>(sm >> 4);
    }
}

Status quantize_block(const float* x, BlockQ2K& out) noexcept {
    float steps[16], offsets[16];
    float max_step = 0, max_offset = 0;
    for (std::size_t g = 0; g < 16; ++g) {
        float lo = 0, hi = x[g * 16];
        for (std::size_t j = 0; j < 16; ++j) {
            const float v = x[g * 16 + j];
            if (!std::isfinite(v)) return Status::non_finite;
            lo = std::min(lo, v);
            hi = std::max(hi, v);
        }
        offsets[g] = -lo;
        steps[g] = hi / 3.0f - lo / 3.0f;
        max_step = std::max(max_step, steps[g]);
        max_offset = std::max(max_offset, offsets[g]);
    }
    const auto hd = half_scale(max_step / 15);
    const auto hm = half_scale(max_offset / 15);
    const float d = detail::from_half(hd);
    const float dm = detail::from_half(hm);
    std::uint8_t scales[16], codes[QK_K];
    for (std::size_t g = 0; g < 16; ++g) {
        const int s = d > 0 ? rounded_code(steps[g] / d, 15) : 0;
        const int m = dm > 0 ? rounded_code(offsets[g] / dm, 15) : 0;
        scales[g] = static_cast<std::uint8_t>(s | (m << 4));
        const float step = d * static_cast<float>(s);
        const float offset = dm * static_cast<float>(m);
        for (std::size_t j = g * 16; j < (g + 1) * 16; ++j) {
            codes[j] = step > 0 ? rounded_code((x[j] + offset) / step, 3) : 0;
        }
    }
    return pack_q2k(codes, scales, hd, hm, out);
}

}  // namespace

Status pack_q2k(std::span<const std::uint8_t, QK_K> codes,
                std::span<const std::uint8_t, 16> scales, std::uint16_t d,
                std::uint16_t dmin, BlockQ2K& out) noexcept {
    BlockQ2K block{};
    block.d = d;
    block.dmin = dmin;
    std::copy(scales.begin(), scales.end(), block.scales);
    // Two independent halves. Each byte holds one lane from four 32-wide planes.
    for (std::size_t half = 0; half < 2; ++half) {
        for (std::size_t plane = 0; plane < 4; ++plane) {
            for (std::size_t lane = 0; lane < 32; ++lane) {
                const auto q = codes[128 * half + 32 * plane + lane];
                if (q > 3) return Status::invalid_argument;
                block.qs[32 * half + lane] |= static_cast<std::uint8_t>(q << (2 * plane));
            }
        }
    }
    out = block;
    return Status::ok;
}

Status quantize_q2k(std::span<const float> input, std::span<BlockQ2K> out) noexcept {
    if (input.empty() || input.size() % QK_K || input.size() / QK_K > out.size())
        return Status::invalid_argument;
    for (std::size_t b = 0; b < input.size() / QK_K; ++b) {
        const auto status = quantize_block(input.data() + QK_K * b, out[b]);
        if (status != Status::ok) return status;
    }
    return Status::ok;
}

Status dequantize_q2k(std::span<const BlockQ2K> input, std::span<float> out) noexcept {
    if (input.empty() || input.size() > out.size() / QK_K) return Status::invalid_argument;
    for (std::size_t b = 0; b < input.size(); ++b) decode(input[b], out.data() + QK_K * b);
    return Status::ok;
}

Status quantize_q8k(std::span<const float> input, std::span<BlockQ8K> out) noexcept {
    if (input.empty() || input.size() % QK_K || input.size() / QK_K > out.size())
        return Status::invalid_argument;
    for (std::size_t b = 0; b < input.size() / QK_K; ++b) {
        auto& block = out[b];
        const float* x = input.data() + QK_K * b;
        float peak = 0;
        for (std::size_t i = 0; i < QK_K; ++i) {
            if (!std::isfinite(x[i])) return Status::non_finite;
            peak = std::max(peak, std::abs(x[i]));
        }
        block.d = peak / 127.0f;
        for (std::size_t g = 0; g < 16; ++g) {
            int sum = 0;
            for (std::size_t j = 16 * g; j < 16 * (g + 1); ++j) {
                const float v = block.d > 0 ? std::clamp(x[j] / block.d, -127.0f, 127.0f) : 0;
                const auto q = static_cast<std::int8_t>(v + std::copysign(0.5f, v));
                block.qs[j] = q;
                sum += q;
            }
            block.sums[g] = static_cast<std::int16_t>(sum);
        }
    }
    return Status::ok;
}

Status gemv_f32(MatrixView weights, std::span<const float> input, std::span<float> out) noexcept {
    if (!weights.valid() || input.size() < weights.cols || out.size() < weights.rows)
        return Status::invalid_argument;
    for (std::size_t r = 0; r < weights.rows; ++r) {
        const auto* row = weights.data.data() + r * weights.row_stride_bytes;
        float sum = 0;
        for (std::size_t k = 0; k < weights.cols / QK_K; ++k) {
            BlockQ2K block;
            std::memcpy(&block, row + k * sizeof(block), sizeof(block));
            float w[QK_K];
            decode(block, w);
            for (std::size_t i = 0; i < QK_K; ++i) sum += w[i] * input[k * QK_K + i];
        }
        out[r] = sum;
    }
    return Status::ok;
}

}  // namespace q2k
