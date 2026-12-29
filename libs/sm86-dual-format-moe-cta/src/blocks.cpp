// SPDX-License-Identifier: MIT
#include "sm86/blocks.hpp"
#include "sm86/codebooks.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace sm86 {

float fp16_to_float(std::uint16_t bits) noexcept {
    const auto sign = std::uint32_t{bits & 0x8000u} << 16;
    const auto exponent = (bits >> 10) & 31u;
    const auto fraction = bits & 1023u;
    if (exponent == 0) {
        const float value = static_cast<float>(fraction) * 0x1p-24f;
        return sign ? -value : value;
    }
    const auto e = exponent == 31 ? 255u : exponent + 112u;
    return std::bit_cast<float>(sign | (e << 23) | (fraction << 13));
}

std::uint16_t float_to_fp16(float value) noexcept {
    const auto raw = std::bit_cast<std::uint32_t>(value);
    const auto sign = (raw >> 16) & 0x8000u;
    const auto e = (raw >> 23) & 255u;
    const auto fraction = raw & 0x7fffffu;
    if (e == 255 && fraction != 0)
        return static_cast<std::uint16_t>(sign | 0x7c00u | std::max(1u, fraction >> 13));
    if (e > 142) return static_cast<std::uint16_t>(sign | 0x7c00u);
    if (e < 102) return static_cast<std::uint16_t>(sign);

    // Round an unsigned significand to nearest, ties to even. Carry may promote
    // a subnormal to normal or a normal to the next exponent.
    const auto shift = e < 113 ? 126u - e : 13u;
    const auto mantissa = e < 113 ? fraction | 0x800000u : fraction;
    const auto halfway = 1u << (shift - 1);
    const auto rounded = (mantissa + halfway - 1 + ((mantissa >> shift) & 1u)) >> shift;
    const auto base = e < 113 ? 0u : (e - 112u) << 10;
    return static_cast<std::uint16_t>(sign | (base + rounded));
}

namespace {
constexpr int coordinate(std::uint64_t word, unsigned i) noexcept {
    const auto byte = static_cast<std::uint8_t>(word >> (8 * i));
    return std::bit_cast<std::int8_t>(byte);
}
constexpr float iq2_factor(unsigned scale) noexcept {
    return static_cast<float>(2 * scale + 1) * 0.125f;
}
constexpr float iq1_factor(unsigned scale) noexcept {
    return static_cast<float>(2 * (scale & 7) + 1);
}
constexpr float delta(unsigned scale) noexcept { return (scale & 8) ? -0.125f : 0.125f; }
} // namespace

void dequantize(const BlockIQ2XXS& block, BlockOutput output) noexcept {
    const float d = fp16_to_float(block.d);
    for (unsigned g = 0; g < 8; ++g) {
        const auto* q = block.qs + 8 * g;
        const auto meta = std::uint32_t{q[4]} | (std::uint32_t{q[5]} << 8) |
                          (std::uint32_t{q[6]} << 16) | (std::uint32_t{q[7]} << 24);
        const float scale = d * iq2_factor(meta >> 28);
        for (unsigned v = 0; v < 4; ++v) {
            const auto grid = iq2xxs_grid[q[v]];
            const auto signs = ksigns[(meta >> (7 * v)) & 127];
            for (unsigned j = 0; j < 8; ++j) {
                const float magnitude = static_cast<float>(coordinate(grid, j));
                output[32 * g + 8 * v + j] = scale * ((signs >> j) & 1 ? -magnitude : magnitude);
            }
        }
    }
}

void dequantize(const BlockIQ1S& block, BlockOutput output) noexcept {
    const float d = fp16_to_float(block.d);
    for (unsigned g = 0; g < 8; ++g) {
        const unsigned meta = block.qh[g];
        const float scale = d * iq1_factor(meta >> 12);
        const float bias = delta(meta >> 12);
        for (unsigned v = 0; v < 4; ++v) {
            const auto index = block.qs[4 * g + v] | (((meta >> (3 * v)) & 7) << 8);
            const auto grid = iq1s_grid[index];
            for (unsigned j = 0; j < 8; ++j)
                output[32 * g + 8 * v + j] = scale * (static_cast<float>(coordinate(grid, j)) + bias);
        }
    }
}

namespace {
// Each 32-weight group has sixteen possible metadata nibbles. For a fixed
// binary16 d and nibble, the four 8-weight optimizations are independent.
// Minimize ||x-d*w||^2 minus the constant ||x||^2. Retain the two moments
// to fit a new shared d without ever materializing the reconstructed block.
struct Match {
    double cost = std::numeric_limits<double>::infinity();
    double dot = 0, norm = 0;
    unsigned code = 0;

    void consider(unsigned candidate, double xy, double yy, double scale, double d) noexcept {
        const double error = scale * (scale * d * yy - 2 * xy);
        if (error < cost) *this = {error, scale * xy, scale * scale * yy, candidate};
    }
};
using Choices = std::array<Match, 16>;

Choices match_iq2(const float* x, double d) noexcept {
    Choices best{};
    unsigned signs = 0;
    for (unsigned j = 0; j < 8; ++j) if (x[j] < 0) signs |= 1u << j;
    const bool odd = ksigns[signs & 127] != signs;
    for (unsigned i = 0; i < iq2xxs_grid.size(); ++i) {
        double dot = 0, norm = 0, smallest = std::numeric_limits<double>::infinity();
        unsigned flip = 0;
        for (unsigned j = 0; j < 8; ++j) {
            const int m = coordinate(iq2xxs_grid[i], j);
            const double term = std::abs(static_cast<double>(x[j])) * m;
            dot += term;
            norm += m * m;
            if (term < smallest) {
                smallest = term;
                flip = 1u << j;
            }
        }
        // For odd parity, changing the least costly sign is optimal for this grid.
        if (odd) dot -= 2 * smallest;
        const auto code = i | (((signs ^ (odd ? flip : 0)) & 127) << 8);
        for (unsigned n = 0; n < 16; ++n)
            best[n].consider(code, dot, norm, iq2_factor(n), d);
    }
    return best;
}

Choices match_iq1(const float* x, double d) noexcept {
    Choices best{};
    double sum = 0;
    for (unsigned j = 0; j < 8; ++j) sum += x[j];
    for (unsigned i = 0; i < iq1s_grid.size(); ++i) {
        double dot = 0;
        int norm = 0, total = 0;
        for (unsigned j = 0; j < 8; ++j) {
            const int m = coordinate(iq1s_grid[i], j);
            dot += static_cast<double>(x[j]) * m;
            norm += m * m;
            total += m;
        }
        for (unsigned n = 0; n < 16; ++n) {
            const double bias = delta(n);
            best[n].consider(i, dot + bias * sum, norm + 2 * bias * total + 8 * bias * bias,
                             iq1_factor(n), d);
        }
    }
    return best;
}

using Group = std::array<Choices, 4>;
void pack(BlockIQ2XXS& block, unsigned g, const Group& group, unsigned n) noexcept {
    auto* q = block.qs + 8 * g;
    std::uint32_t meta = n << 28;
    for (unsigned v = 0; v < 4; ++v) {
        const auto code = group[v][n].code;
        q[v] = static_cast<std::uint8_t>(code);
        meta |= (code >> 8) << (7 * v);
    }
    for (unsigned j = 0; j < 4; ++j) q[4 + j] = static_cast<std::uint8_t>(meta >> (8 * j));
}

void pack(BlockIQ1S& block, unsigned g, const Group& group, unsigned n) noexcept {
    unsigned meta = n << 12;
    for (unsigned v = 0; v < 4; ++v) {
        const auto code = group[v][n].code;
        block.qs[4 * g + v] = static_cast<std::uint8_t>(code);
        meta |= (code >> 8) << (3 * v);
    }
    block.qh[g] = static_cast<std::uint16_t>(meta);
}

template<class Block, class Matcher>
double refine(BlockInput x, Block& block, Matcher match) noexcept {
    double dot = 0, norm = 0;
    const double d = fp16_to_float(block.d);
    for (unsigned g = 0; g < 8; ++g) {
        Group group;
        for (unsigned v = 0; v < 4; ++v) group[v] = match(x.data() + g * 32 + v * 8, d);
        double best = std::numeric_limits<double>::infinity();
        unsigned selected = 0;
        for (unsigned n = 0; n < 16; ++n) {
            double cost = 0;
            for (const auto& choices : group) cost += choices[n].cost;
            if (cost < best) {
                best = cost;
                selected = n;
            }
        }
        for (const auto& choices : group) {
            dot += choices[selected].dot;
            norm += choices[selected].norm;
        }
        pack(block, g, group, selected);
    }
    block.d = float_to_fp16(static_cast<float>(std::clamp(dot / norm, 0.0, 65504.0)));
    const double scale = fp16_to_float(block.d);
    return scale * (scale * norm - 2 * dot);
}

template<class Block, class Matcher>
bool fit(BlockInput x, Block& output, std::array<float, 4> levels, Matcher match) noexcept {
    float peak = 0;
    double energy = 0;
    for (const float value : x) {
        if (!std::isfinite(value)) return false;
        peak = std::max(peak, std::abs(value));
        energy += static_cast<double>(value) * value;
    }
    if (peak > 65504.0f * levels.front()) return false;

    // Initialize at several representable levels. Starting only at the largest
    // magnitude traps dense vectors in sparse grids and can underflow tiny d.
    Block best{};
    double cost = 0; // zero block
    std::uint16_t previous = 0;
    for (const float level : levels) {
        if (cost <= -energy) break;
        Block trial{};
        trial.d = std::max<std::uint16_t>(1, float_to_fp16(std::min(65504.0f, peak / level)));
        if (trial.d == previous) continue;
        previous = trial.d;
        for (unsigned pass = 0; pass < 4; ++pass) {
            const auto before = trial.d;
            const double score = refine(x, trial, match);
            if (score < cost) {
                cost = score;
                best = trial;
            }
            if (!trial.d || trial.d == before) break;
        }
    }
    output = best;
    return true;
}
} // namespace

bool quantize(BlockInput x, BlockIQ2XXS& block) noexcept {
    return fit(x, block, {43 * iq2_factor(15), 25 * iq2_factor(15), 8 * iq2_factor(15), 1}, match_iq2);
}
bool quantize(BlockInput x, BlockIQ1S& block) noexcept {
    return fit(x, block, {1.125f * iq1_factor(7), 0.875f * iq1_factor(7), 1.125f, 0.125f}, match_iq1);
}
} // namespace sm86
