// SPDX-License-Identifier: MIT
#include "fused_swiglu/codec.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <iterator>
#include <limits>

namespace fused_swiglu {
namespace {

static_assert(std::endian::native == std::endian::little);
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

constexpr std::uint64_t magnitudes[] = {
#include "iq2xxs_grid.inc"
};
constexpr std::uint16_t trits[] = {
#include "iq1s_grid.inc"
};
static_assert(std::size(magnitudes) == 256 && std::size(trits) == 2048);

constexpr unsigned rounded_shift(unsigned value, int shift) noexcept {
    // Add half a unit minus one, plus the retained parity bit for ties.
    return (value + (1u << (shift - 1)) - 1 + ((value >> shift) & 1u)) >> shift;
}

constexpr unsigned signed_mask(unsigned seven) noexcept {
    return seven | ((std::popcount(seven) & 1u) << 7);
}

constexpr int magnitude(std::uint64_t grid, int j) noexcept {
    return int((grid >> (8 * j)) & 255u);
}

constexpr int ternary(unsigned grid, int j) noexcept {
    return int((grid >> (2 * j)) & 3u) - 1;
}

constexpr unsigned metadata(const IQ2Group& group) noexcept {
    return group.low | (unsigned(group.high) << 16);
}

bool choose_scale(BlockInput input, float limit, std::uint16_t& bits) noexcept {
    float peak = 0;
    for (const float x : input) {
        if (!std::isfinite(x)) return false;
        peak = std::max(peak, std::abs(x));
    }
    bits = to_half(std::min(peak / limit, 65504.f));
    return true;
}

} // namespace

float from_half(std::uint16_t bits) noexcept {
    const unsigned sign = unsigned(bits & 0x8000u) << 16;
    const unsigned exponent = (bits >> 10) & 31u;
    const unsigned fraction = bits & 1023u;
    if (!exponent) {
        const float value = float(fraction) * 0x1p-24f;
        return sign ? -value : value;
    }
    const unsigned exp32 = exponent == 31 ? 255 : exponent + 112;
    return std::bit_cast<float>(sign | (exp32 << 23) | (fraction << 13));
}

std::uint16_t to_half(float value) noexcept {
    const auto bits = std::bit_cast<std::uint32_t>(value);
    const auto sign = (bits >> 16) & 0x8000u;
    const auto exponent = (bits >> 23) & 255u;
    const auto fraction = bits & 0x7fffffu;
    if (exponent == 255 && fraction) return std::uint16_t(sign | 0x7e00u);
    if (exponent > 142) return std::uint16_t(sign | 0x7c00u);
    if (exponent < 102) return std::uint16_t(sign);
    if (exponent < 113) {
        return std::uint16_t(sign | rounded_shift(0x800000u | fraction, 126 - int(exponent)));
    }
    const auto normal = ((exponent - 112) << 10) + rounded_shift(fraction, 13);
    return std::uint16_t(sign | normal);
}

float weight(const BlockIQ2XXS& block, int index) noexcept {
    const auto& group = block.groups[index / 32];
    const int sub = (index % 32) / 8;
    const int j = index % 8;
    const unsigned signs = signed_mask((metadata(group) >> (7 * sub)) & 127u);
    const int q = magnitude(magnitudes[group.grid[sub]], j);
    const float d = from_half(block.d) * (float(group.high >> 12) + 0.5f) * 0.25f;
    return d * float((signs >> j) & 1u ? -q : q);
}

float weight(const BlockIQ1S& block, int index) noexcept {
    const unsigned h = block.qh[index / 32];
    const unsigned code = block.qs[index / 8] + (((h >> (3 * ((index / 8) % 4))) & 7u) << 8);
    const float d = from_half(block.d) * float(1 + 2 * ((h >> 12) & 7u));
    return d * (float(ternary(trits[code], index % 8)) + (h & 0x8000u ? -0.125f : 0.125f));
}

void decode(const BlockIQ2XXS& block, BlockOutput output) noexcept {
    const float base = from_half(block.d) * 0.125f;
    for (int g = 0; g < 8; ++g) {
        const auto& group = block.groups[g];
        const unsigned meta = metadata(group);
        const float d = base * float(2 * (meta >> 28) + 1);
        for (int sub = 0; sub < 4; ++sub) {
            const auto grid = magnitudes[group.grid[sub]];
            const unsigned signs = signed_mask((meta >> (7 * sub)) & 127u);
            for (int j = 0; j < 8; ++j) {
                const float value = d * float(magnitude(grid, j));
                output[32 * g + 8 * sub + j] = (signs & (1u << j)) ? -value : value;
            }
        }
    }
}

void decode(const BlockIQ1S& block, BlockOutput output) noexcept {
    const float base = from_half(block.d);
    for (int g = 0; g < 8; ++g) {
        const unsigned h = block.qh[g];
        const float d = base * float(2 * ((h >> 12) & 7u) + 1);
        const float bias = (h & 0x8000u) ? -1.125f : -0.875f;
        for (int sub = 0; sub < 4; ++sub) {
            const auto code = block.qs[4 * g + sub] | (((h >> (3 * sub)) & 7u) << 8);
            const unsigned grid = trits[code];
            for (int j = 0; j < 8; ++j) {
                const float q = float((grid >> (2 * j)) & 3u);
                output[32 * g + 8 * sub + j] = d * (q + bias);
            }
        }
    }
}

bool encode(BlockInput input, BlockIQ2XXS& block) noexcept {
    BlockIQ2XXS result{};
    if (!choose_scale(input, 43.f * 31.f / 8.f, result.d)) return false;
    const double base = from_half(result.d) / 8.;
    for (int g = 0; base && g < 8; ++g) {
        double best = std::numeric_limits<double>::infinity();
        for (unsigned scale = 0; scale < 16; ++scale) {
            IQ2Group group{};
            unsigned meta = scale << 28;
            const double d = base * (2 * scale + 1);
            double total = 0;
            for (int sub = 0; sub < 4; ++sub) {
                const auto* x = input.data() + 32 * g + 8 * sub;
                unsigned signs = 0;
                for (int j = 0; j < 8; ++j) {
                    if (x[j] < 0) signs |= 1u << j;
                }
                const bool odd = (std::popcount(signs) & 1) != 0;
                double minimum = std::numeric_limits<double>::infinity();
                unsigned chosen = 0;
                for (unsigned k = 0; k < std::size(magnitudes); ++k) {
                    double cost = 0;
                    double penalty = std::numeric_limits<double>::infinity();
                    unsigned flip = 0;
                    for (int j = 0; j < 8; ++j) {
                        const double a = std::abs(x[j]);
                        const double b = d * magnitude(magnitudes[k], j);
                        cost += (a - b) * (a - b);
                        // Only even-parity masks exist. Flipping one sign costs 4ab.
                        if (4 * a * b < penalty) {
                            penalty = 4 * a * b;
                            flip = 1u << j;
                        }
                    }
                    if (odd) cost += penalty;
                    if (cost < minimum) {
                        minimum = cost;
                        group.grid[sub] = std::uint8_t(k);
                        chosen = odd ? signs ^ flip : signs;
                    }
                }
                total += minimum;
                meta |= (chosen & 127u) << (7 * sub);
            }
            if (total < best) {
                best = total;
                group.low = std::uint16_t(meta);
                group.high = std::uint16_t(meta >> 16);
                result.groups[g] = group;
            }
        }
    }
    block = result;
    return true;
}

bool encode(BlockInput input, BlockIQ1S& block) noexcept {
    BlockIQ1S result{};
    if (!choose_scale(input, 15.f * 1.125f, result.d)) return false;
    const double base = from_half(result.d);
    for (int g = 0; base && g < 8; ++g) {
        double best = std::numeric_limits<double>::infinity();
        for (unsigned mode = 0; mode < 16; ++mode) {
            const double d = base * (2 * (mode & 7u) + 1);
            const double delta = mode & 8u ? -0.125 : 0.125;
            unsigned high = mode << 12;
            std::uint8_t low[4]{};
            double total = 0;
            for (int sub = 0; sub < 4; ++sub) {
                const auto* x = input.data() + 32 * g + 8 * sub;
                double minimum = std::numeric_limits<double>::infinity();
                unsigned chosen = 0;
                for (unsigned k = 0; k < std::size(trits); ++k) {
                    double cost = 0;
                    for (int j = 0; j < 8; ++j) {
                        const double diff = x[j] - d * (ternary(trits[k], j) + delta);
                        cost += diff * diff;
                    }
                    if (cost < minimum) {
                        minimum = cost;
                        chosen = k;
                    }
                }
                total += minimum;
                low[sub] = std::uint8_t(chosen);
                high |= (chosen >> 8) << (3 * sub);
            }
            if (total < best) {
                best = total;
                result.qh[g] = std::uint16_t(high);
                std::copy_n(low, 4, result.qs + 4 * g);
            }
        }
    }
    block = result;
    return true;
}

} // namespace fused_swiglu
