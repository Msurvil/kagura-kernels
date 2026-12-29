#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <span>
#include <vector>

namespace outliers {

inline constexpr std::uint64_t rotation_seed = 0x4a53beefULL;

inline std::vector<float> make_row(std::size_t dimension) {
    std::mt19937 rng(817);
    std::vector<float> row(dimension);
    for (float& x : row) {
        x = (rng() & 1) ? 1.0f : -1.0f;
    }
    row[dimension / 2 + 1] = 100.0f;
    return row;
}

struct Stats {
    double crest;
    double kurtosis;
};

inline Stats measure(std::span<const float> row) {
    const double count = static_cast<double>(row.size());
    double sum = 0, energy = 0, peak = 0;
    for (double x : row) {
        sum += x;
        energy += x * x;
        peak = std::max(peak, std::abs(x));
    }
    const double mean = sum / count;
    double m2 = 0, m4 = 0;
    for (double x : row) {
        const double sq = (x - mean) * (x - mean);
        m2 += sq;
        m4 += sq * sq;
    }
    return {peak / std::sqrt(energy / count), count * m4 / (m2 * m2)};
}

} // namespace outliers
