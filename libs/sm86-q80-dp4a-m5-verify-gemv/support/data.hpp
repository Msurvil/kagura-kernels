#pragma once

#include "q80/gemv.hpp"

#include <cstdint>
#include <span>

namespace sample {

// Portable deterministic inputs shared by the parity tests and benchmarks.
inline void fill(std::span<q80::Block> blocks, std::uint32_t seed) {
    const auto next = [&seed]() {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        return seed;
    };
    for (auto& block : blocks) {
        block.d = static_cast<std::uint16_t>(0x1800u + (next() & 0x1fffu));
        for (auto& q : block.qs) {
            q = static_cast<std::int8_t>(static_cast<int>(next() >> 24) - 128);
        }
    }
}

inline constexpr int dimension = 5120;

inline double weight_gb_per_second(double microseconds) {
    constexpr auto bytes = dimension * (dimension / q80::block_size) * sizeof(q80::Block);
    return static_cast<double>(bytes) / (microseconds * 1000.0);
}

} // namespace sample
