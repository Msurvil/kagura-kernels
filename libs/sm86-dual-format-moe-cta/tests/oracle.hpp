// SPDX-License-Identifier: MIT
#pragma once
#include "sm86/codebooks.hpp"
#include "workload.hpp"
#include <bit>
#include <cmath>

// Independent scalar, coordinate-at-a-time wire readers. They use the canonical
// codebooks, but no library unpacking, half conversion, planner or slot helpers.
namespace oracle {
inline unsigned byte(const std::byte* p, unsigned pos) {
    return std::to_integer<unsigned>(p[pos]);
}
inline double scale(const std::byte* p) {
    const auto bits = byte(p, 0) + 256 * byte(p, 1);
    const auto exponent = (bits / 1024) % 32;
    const int mantissa = static_cast<int>(bits % 1024) + (exponent ? 1024 : 0);
    return std::ldexp(static_cast<double>(bits >= 32768 ? -mantissa : mantissa),
                      exponent ? static_cast<int>(exponent) - 25 : -24);
}
inline unsigned bits(const std::byte* p, unsigned offset, unsigned count) {
    unsigned result = 0;
    for (unsigned i = 0; i < count; ++i) {
        const auto bit = offset + i;
        result += ((byte(p, bit / 8) >> (bit % 8)) & 1) << i;
    }
    return result;
}

inline double iq2(const std::byte* p, unsigned i) {
    const auto* group = p + 2 + 8 * (i / 32);
    const unsigned v = i / 8 % 4, j = i % 8;
    const unsigned mask = bits(group, 32 + 7 * v, 7);
    const bool neg = j == 7 ? (std::popcount(mask) % 2 != 0) : (((mask >> j) & 1) != 0);
    const auto word = sm86::iq2xxs_grid[byte(group, v)];
    const auto mag = static_cast<int>((word >> (8 * j)) & 255);
    return scale(p) * (0.5 + bits(group, 60, 4)) / 4 * (neg ? -mag : mag);
}

inline double iq1(const std::byte* p, unsigned i) {
    const auto* meta = p + 34 + 2 * (i / 32);
    const auto hi = bits(meta, (i / 8 % 4) * 3, 3);
    const auto word = sm86::iq1s_grid[byte(p, 2 + i / 8) + 256 * hi];
    const auto raw = static_cast<int>((word >> (8 * (i % 8))) & 255);
    const int digit = raw == 255 ? -1 : raw;
    return scale(p) * (1 + 2 * bits(meta, 12, 3)) * (digit + (bits(meta, 15, 1) ? -0.125 : 0.125));
}

inline std::vector<float> evaluate(const workload::Data& data) {
    const auto& p = data.p;
    std::vector<float> answer(data.output.size());
    for (std::size_t i = 0; i < data.slots.size(); ++i) {
        const auto slot = data.slots[i];
        const bool core = slot < p.experts.n_core;
        const auto* weights = core ? data.core.data() + slot * p.experts.core_expert_stride
            : data.dynamic.data() + (slot - p.experts.n_core) * p.experts.dyn_expert_stride;
        const auto decode = core ? iq2 : iq1;
        for (unsigned r = 0; r < p.rows; ++r) {
            double sum = 0;
            for (unsigned c = 0; c < p.columns; ++c) {
                const auto block = (std::size_t{r} * p.columns + c) / 256;
                sum += data.input[i / p.top_k * p.columns + c] *
                       decode(weights + (core ? 66 : 50) * block, c % 256);
            }
            answer[i * p.rows + r] = static_cast<float>(sum);
        }
    }
    return answer;
}
} // namespace oracle
