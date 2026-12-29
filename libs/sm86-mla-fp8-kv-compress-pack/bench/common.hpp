#pragma once

#include <mla/pack.hpp>
#include <algorithm>
#include <array>
#include <cstdio>

namespace bench {

inline constexpr std::uint32_t capacity = 256;
inline constexpr int iterations = 4096;
using Samples = std::array<double, 7>;

inline auto inputs() {
    std::array<mla::Row, mla::max_rows> rows{};
    std::uint32_t seed = 42;
    auto sample = [&] {
        seed = 1664525u * seed + 1013904223u;
        return static_cast<float>(seed >> 8) / 8388608.0f - 1.0f;
    };
    for (auto& row : rows) {
        for (float& x : row.c_kv) x = sample();
        for (float& x : row.k_pe) x = sample();
    }
    return rows;
}

inline void header() {
    std::printf("M   ns/append   input+slot GB/s   slot GB/s\n");
}

inline void report(unsigned count, Samples ns) {
    std::sort(ns.begin(), ns.end());
    const double median = ns[ns.size() / 2];
    std::printf("%u  %10.2f   %15.3f   %9.3f\n", count, median,
                count * (sizeof(mla::Row) + sizeof(mla::Slot)) / median,
                count * sizeof(mla::Slot) / median);
}

} // namespace bench
