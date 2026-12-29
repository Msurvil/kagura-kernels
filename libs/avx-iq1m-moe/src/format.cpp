// SPDX-License-Identifier: MIT
#include "internal.hpp"
#include <avx_iq1m/grid.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace avx_iq1m {

bool pack_block(const BlockCodes& codes, BlockIQ1M& dst) noexcept {
    BlockIQ1M result{};
    for (unsigned i = 0; i < 32; ++i) {
        const unsigned index = codes.indices[i];
        if (index >= iq1s_grid.size()) return false;
        const unsigned delta = (codes.negative_delta >> i) & 1u;
        const unsigned nibble = (index >> 8) | (delta << 3);
        result.qs[i] = static_cast<std::uint8_t>(index);
        result.qh[i / 2] |= static_cast<std::uint8_t>(nibble << (4 * (i % 2)));
    }
    for (unsigned i = 0; i < 4; ++i) {
        unsigned word = ((codes.scale_f16 >> (4 * i)) & 15u) << 12;
        for (unsigned j = 0; j < 4; ++j) {
            const unsigned code = codes.scales[4 * i + j];
            if (code > 7) return false;
            word |= code << (3 * j);
        }
        result.scales[2 * i] = static_cast<std::uint8_t>(word);
        result.scales[2 * i + 1] = static_cast<std::uint8_t>(word >> 8);
    }
    dst = result;
    return true;
}

BlockCodes unpack_block(const BlockIQ1M& src) noexcept {
    BlockCodes codes{};
    for (unsigned i = 0; i < 4; ++i) {
        unsigned word = src.scales[2 * i] + 256u * src.scales[2 * i + 1];
        for (unsigned j = 0; j < 4; ++j) {
            codes.scales[4 * i + j] = static_cast<std::uint8_t>(word & 7);
            word >>= 3;
        }
        codes.scale_f16 |= static_cast<std::uint16_t>(word << (4 * i));
    }
    for (unsigned i = 0; i < 32; ++i) {
        const unsigned nibble = (src.qh[i / 2] >> (4 * (i % 2))) & 15u;
        codes.indices[i] = static_cast<std::uint16_t>(src.qs[i] + 256 * (nibble & 7));
        codes.negative_delta |= (nibble >> 3) << i;
    }
    return codes;
}

void dequantize(const BlockIQ1M& src, std::span<float, QK_K> dst) noexcept {
    const BlockCodes c = unpack_block(src);
    const float d = detail::from_half(c.scale_f16);
    for (unsigned i = 0; i < 32; ++i) {
        const float scale = d * (2 * c.scales[i / 2] + 1);
        const float delta = ((c.negative_delta >> i) & 1) ? -0.125f : 0.125f;
        const auto& values = iq1s_grid[c.indices[i]];
        for (unsigned j = 0; j < 8; ++j) dst[i * 8 + j] = scale * (values[j] + delta);
    }
}

namespace {

// Nearest finite nonnegative binary16. Rounding into the next exponent is
// intentional, including at the boundary between subnormals and normals.
std::uint16_t positive_half(double x) noexcept {
    if (x >= 65504) return 0x7bff;
    if (x <= 0) return 0;
    const int e = std::max(-14, std::ilogb(x));
    const int mantissa = static_cast<int>(std::nearbyint(std::ldexp(x, 10 - e)));
    return static_cast<std::uint16_t>((e + 14) * 1024 + mantissa);
}

struct Fit {
    double xy = 0;
    double yy = 0;
    unsigned index = 0;
    bool negative = false;
};

// For a fixed scale a, minimize ||x-a*y||^2 by maximizing 2xy-a*yy.
// The best offset sign comes directly from the sum of the residuals.
Fit fit_eight(const float* x, double a) noexcept {
    double sum = 0;
    for (unsigned i = 0; i < 8; ++i) sum += x[i];
    double best = -std::numeric_limits<double>::infinity();
    Fit fit;
    for (unsigned index = 0; index < iq1s_grid.size(); ++index) {
        int norm = 0, total = 0;
        double dot = 0;
        for (unsigned j = 0; j < 8; ++j) {
            const int v = iq1s_grid[index][j];
            norm += v * v;
            total += v;
            dot += static_cast<double>(x[j]) * v;
        }
        const double delta = sum < a * total ? -0.125 : 0.125;
        const double xy = dot + delta * sum;
        const double yy = norm + 2 * delta * total + 0.125;
        const double score = 2 * xy - a * yy;
        if (score > best) {
            best = score;
            fit = {xy, yy, index, delta < 0};
        }
    }
    return fit;
}

} // namespace

bool quantize_block(std::span<const float, QK_K> src, BlockIQ1M& dst) noexcept {
    double peak_energy = 0;
    for (unsigned i = 0; i < 16; ++i) {
        double energy = 0;
        for (float x : src.subspan(i * 16, 16)) {
            if (!std::isfinite(x)) return false;
            energy += static_cast<double>(x) * x;
        }
        peak_energy = std::max(peak_energy, energy);
    }
    // Initialize from the loudest group, then alternate exact group searches
    // with a least-squares refit of the shared scale.
    BlockCodes codes{};
    codes.scale_f16 = positive_half(1.35 * std::sqrt(peak_energy / 16) / 15);
    if (peak_energy > 0 && codes.scale_f16 == 0) codes.scale_f16 = 1;
    for (int pass = 0; pass < 4 && codes.scale_f16 != 0; ++pass) {
        const double d = detail::from_half(codes.scale_f16);
        double xy = 0, yy = 0;
        codes.negative_delta = 0;
        for (unsigned g = 0; g < 16; ++g) {
            const float* x = src.data() + 16 * g;
            double best = -std::numeric_limits<double>::infinity();
            Fit left, right;
            for (unsigned k = 0; k < 8; ++k) {
                const double a = d * (2 * k + 1);
                const Fit l = fit_eight(x, a);
                const Fit r = fit_eight(x + 8, a);
                const double gain = a * (2 * (l.xy + r.xy) - a * (l.yy + r.yy));
                if (gain > best) {
                    best = gain;
                    left = l;
                    right = r;
                    codes.scales[g] = static_cast<std::uint8_t>(k);
                }
            }
            const double s = 2 * codes.scales[g] + 1;
            xy += s * (left.xy + right.xy);
            yy += s * s * (left.yy + right.yy);
            codes.indices[2 * g] = static_cast<std::uint16_t>(left.index);
            codes.indices[2 * g + 1] = static_cast<std::uint16_t>(right.index);
            const unsigned bits = static_cast<unsigned>(left.negative) + 2u * right.negative;
            codes.negative_delta |= bits << (2 * g);
        }
        const auto next = positive_half(xy / yy);
        if (next == codes.scale_f16 || pass == 3) break;
        codes.scale_f16 = next;
    }
    return pack_block(codes, dst);
}

bool quantize_q8k(std::span<const float> src, std::span<BlockQ8K> dst) noexcept {
    if (src.empty() || src.size() % QK_K || dst.size() != src.size() / QK_K) return false;
    for (auto& block : dst) {
        float peak = 0;
        for (float value : src.first(QK_K)) {
            if (!std::isfinite(value)) return false;
            if (std::fabs(value) > std::fabs(peak)) peak = value;
        }
        block.d = peak == 0 ? 0 : peak / -127.0f;
        const double inv = block.d == 0 ? 0 : -127.0 / static_cast<double>(peak);
        for (unsigned g = 0; g < 16; ++g) {
            int sum = 0;
            for (unsigned j = 0; j < 16; ++j) {
                const unsigned i = 16 * g + j;
                const auto q = static_cast<std::int8_t>(std::nearbyint(src[i] * inv));
                block.qs[i] = q;
                sum += q;
            }
            block.bsums[g] = static_cast<std::int16_t>(sum);
        }
        src = src.subspan(QK_K);
    }
    return true;
}

bool gemv_fp32(MatrixView w, std::span<const float> x, std::span<float> y) noexcept {
    if (!w.valid() || x.size() != w.cols || y.size() != w.rows) return false;
    std::array<float, QK_K> values;
    for (std::size_t r = 0; r < w.rows; ++r) {
        const auto* row = detail::row_ptr(w, r);
        float dot = 0;
        for (std::size_t k = 0; k < w.cols; k += QK_K) {
            BlockIQ1M block;
            std::memcpy(&block, row, sizeof block);
            row += sizeof block;
            dequantize(block, values);
            for (unsigned j = 0; j < QK_K; ++j) dot += x[k + j] * values[j];
        }
        y[r] = dot;
    }
    return true;
}

} // namespace avx_iq1m
