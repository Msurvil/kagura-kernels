// SPDX-License-Identifier: MIT
#include "internal.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>

namespace iq3xxs {

static_assert(std::numeric_limits<float>::is_iec559 && sizeof(float) == 4);

float fp16_to_fp32(std::uint16_t bits) noexcept {
    const auto sign = static_cast<std::uint32_t>(bits & 0x8000u) << 16;
    const unsigned exp = (bits >> 10) & 31u;
    const unsigned mant = bits & 1023u;
    if (exp == 0) {
        const float small = static_cast<float>(mant) * 0x1p-24f;
        return sign ? -small : small;
    }
    const unsigned wide = exp == 31 ? 255 : exp + 112;
    return std::bit_cast<float>(sign | (wide << 23) | (mant << 13));
}

std::uint16_t fp32_to_fp16(float x) noexcept {
    const auto bits = std::bit_cast<std::uint32_t>(x);
    const auto sign = static_cast<std::uint16_t>((bits >> 16) & 0x8000u);
    const auto mant = bits & 0x7fffffu;
    const int exp = static_cast<int>((bits >> 23) & 255u) - 127;
    if (exp == 128 && mant != 0)
        return static_cast<std::uint16_t>(sign | 0x7e00u);
    if (exp > 15) return static_cast<std::uint16_t>(sign | 0x7c00u);
    if (exp < -25) return sign;

    // Round the full significand to nearest, ties to even. A carry can turn
    // a subnormal into a normal or the largest normal into infinity.
    const unsigned shift = exp < -14 ? static_cast<unsigned>(-exp - 1) : 13u;
    const unsigned sig = 0x800000u | mant;
    const unsigned rounded = (sig + (1u << (shift - 1)) - 1 + ((sig >> shift) & 1u)) >> shift;
    const unsigned base = exp < -14 ? 0u : static_cast<unsigned>(exp + 14) << 10;
    return static_cast<std::uint16_t>(sign | (base + rounded));
}

void dequantize_iq3xxs(const BlockIQ3XXS& block, std::span<float, QK_K> output) noexcept {
    const float d = fp16_to_fp32(detail::read_half(reinterpret_cast<const detail::Byte*>(&block)));
    for (int s = 0; s < 8; ++s) {
        const auto word = detail::read_word(block.qs + 64 + 4 * s);
        const float db = d * (0.5f + static_cast<float>(word >> 28)) * 0.5f;
        for (int i = 0; i < 4; ++i) {
            const auto signs = ksigns[(word >> (7 * i)) & 127u];
            for (int k = 0; k < 8; ++k) {
                const auto grid = iq3xxs_grid[block.qs[8 * s + 2 * i + k / 4]];
                const int mag = detail::magnitude(grid, k % 4);
                output[32 * s + 8 * i + k] = db * static_cast<float>((signs >> k) & 1 ? -mag : mag);
            }
        }
    }
}

namespace {

// For a given sub-block scale s the nearest point maximizes
// dot(x,g) - s*||g||^2/2. Sort these lines by slope once, then keep only
// the ones that can win at a positive scale for the current four weights.
struct Point {
    unsigned index;
    float norm;
};

constexpr auto by_norm = [] {
    std::array<Point, 256> points{};
    for (unsigned i = 0; i < points.size(); ++i) {
        unsigned norm = 0;
        for (int k = 0; k < 4; ++k) {
            const auto v = (iq3xxs_grid[i] >> (8 * k)) & 255;
            norm += v * v;
        }
        points[i] = {i, static_cast<float>(norm)};
    }
    std::sort(points.begin(), points.end(), [](Point a, Point b) { return a.norm > b.norm; });
    return points;
}();

struct Line {
    Point point;
    float dot;
    float start;
};

struct Envelope {
    Line lines[256];
    unsigned count = 0;

    void build(const float* x) noexcept {
        for (Point p : by_norm) {
            float dot = 0;
            for (int j = 0; j < 4; ++j)
                dot += x[j] * static_cast<float>(detail::magnitude(iq3xxs_grid[p.index], j));
            float start = 0;
            if (count && p.norm == lines[count - 1].point.norm) {
                if (dot <= lines[count - 1].dot) continue;
                --count;
            }
            while (count) {
                const Line& last = lines[count - 1];
                start = 2 * (last.dot - dot) / (last.point.norm - p.norm);
                if (start > last.start) break;
                --count;
            }
            lines[count] = {p, dot, count ? start : 0.0f};
            ++count;
        }
    }
};

struct Trial {
    BlockIQ3XXS packed{};
    float dot = 0;
    float norm = 0;
};

void fit_group(Trial& trial, const Envelope* curves, unsigned group,
               std::uint32_t signs, float d) noexcept {
    unsigned pos[8]{};
    float best = -std::numeric_limits<float>::infinity();
    float best_dot = 0, best_norm = 0;
    for (unsigned ls = 0; ls < 16; ++ls) {
        const float factor = 0.25f * static_cast<float>(2 * ls + 1);
        float dot = 0, norm = 0;
        for (unsigned i = 0; i < 8; ++i) {
            const auto& c = curves[i];
            while (pos[i] + 1 < c.count && c.lines[pos[i] + 1].start <= d * factor)
                ++pos[i];
            const auto& line = c.lines[pos[i]];
            dot += line.dot;
            norm += line.point.norm;
        }
        dot *= factor;
        norm *= factor * factor;
        const float score = dot - 0.5f * d * norm;
        if (score > best) {
            best = score;
            best_dot = dot;
            best_norm = norm;
            for (unsigned i = 0; i < 8; ++i)
                trial.packed.qs[8 * group + i] =
                    static_cast<std::uint8_t>(curves[i].lines[pos[i]].point.index);
            detail::write_word(trial.packed.qs + 64 + 4 * group, signs | (ls << 28));
        }
    }
    trial.dot += best_dot;
    trial.norm += best_norm;
}

} // namespace

bool quantize_iq3xxs(std::span<const float, QK_K> input, BlockIQ3XXS& block) noexcept {
    float peak = 0;
    for (float v : input) {
        if (!std::isfinite(v)) return false;
        peak = std::max(peak, std::abs(v));
    }
    if (peak > 65504.0f * 7.75f * 62) return false;
    block = {};
    if (peak == 0) return true;

    float mags[QK_K];
    std::uint32_t signs[8]{};
    for (unsigned base = 0; base < QK_K; base += 8) {
        unsigned mask = 0, smallest = 0;
        for (unsigned i = 0; i < 8; ++i) {
            if (input[base + i] < 0) mask |= 1u << i;
            mags[base + i] = std::abs(input[base + i]);
            if (mags[base + i] < mags[base + smallest]) smallest = i;
        }
        if (std::popcount(mask) & 1) {
            // Pay the parity constraint on the smallest component.
            mask ^= 1u << smallest;
            mags[base + smallest] *= -1;
        }
        signs[base / 32] |= (mask & 127u) << (7 * ((base / 8) % 4));
    }

    // Sweep the full range of grid levels, then least-squares refit each
    // assignment and select by squared error using the rounded FP16 scale.
    Trial trials[17]{};
    for (unsigned s = 0; s < 8; ++s) {
        Envelope curves[8];
        for (unsigned i = 0; i < 8; ++i) curves[i].build(mags + 32 * s + 4 * i);
        // The unit level (grid 0, ls=0) also fits uniform magnitudes exactly.
        fit_group(trials[16], curves, s, signs[s], std::min(peak, 65504.0f));
        for (unsigned t = 0; t < 16; ++t) {
            const float d = peak / (31.0f * static_cast<float>(t + 1));
            fit_group(trials[t], curves, s, signs[s], std::min(d, 65504.0f));
        }
    }
    double best = 0; // A zero block can be optimal below FP16 resolution.
    for (const auto& trial : trials) {
        const auto half = fp32_to_fp16(std::clamp(trial.dot / trial.norm, 0.0f, 65504.0f));
        const float d = fp16_to_fp32(half);
        const double score = d * (trial.dot - 0.5 * d * trial.norm);
        if (score > best) {
            best = score;
            block = trial.packed;
            auto* bytes = reinterpret_cast<detail::Byte*>(&block);
            bytes[0] = static_cast<detail::Byte>(half);
            bytes[1] = static_cast<detail::Byte>(half >> 8);
        }
    }
    return true;
}

bool quantize_q8_k(std::span<const float> input, std::span<BlockQ8K> output) noexcept {
    if (input.empty() || input.size() % QK_K || output.size() < input.size() / QK_K)
        return false;
    for (std::size_t b = 0; b < input.size() / QK_K; ++b) {
        const float* x = input.data() + b * QK_K;
        auto& dst = output[b];
        float extremum = 0;
        for (std::size_t i = 0; i < QK_K; ++i) {
            if (!std::isfinite(x[i])) return false;
            if (std::abs(x[i]) > std::abs(extremum)) extremum = x[i];
        }
        if (extremum == 0) {
            dst = {};
            continue;
        }
        dst.d = extremum / -127.0f;
        if (dst.d == 0) dst.d = std::numeric_limits<float>::denorm_min();
        const float inv = 1.0f / dst.d;
        for (int j = 0; j < 16; ++j) {
            int sum = 0;
            for (int k = j * 16; k < j * 16 + 16; ++k) {
                const float v = std::isfinite(inv) ? x[k] * inv : x[k] / dst.d;
                const int q = std::clamp(static_cast<int>(std::round(v)), -127, 127);
                dst.qs[k] = static_cast<std::int8_t>(q);
                sum += q;
            }
            dst.bsums[j] = static_cast<std::int16_t>(sum);
        }
    }
    return true;
}

} // namespace iq3xxs
