// SPDX-License-Identifier: MIT
#pragma once

#include "simd_softmax_cross_entropy.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>

namespace simd_ce::detail {

// Keep one peak out of the sum so log1p retains the loss of a confident winner.
struct Partition {
    double peak = -std::numeric_limits<double>::infinity();
    double tail = 0;

    void add(double x) noexcept {
        if (!std::isfinite(x)) {
            tail = std::numeric_limits<double>::quiet_NaN();
        } else if (x > peak) {
            tail = (1.0 + tail) * std::exp(peak - x);
            peak = x;
        } else {
            tail += std::exp(x - peak);
        }
    }

    void merge(Partition other) noexcept {
        if (peak < other.peak) {
            std::swap(*this, other);
        }
        tail += (1.0 + other.tail) * std::exp(other.peak - peak);
    }
};

struct Normalizer {
    double peak;
    double log_sum;

    double loss(double x) const noexcept { return (peak - x) + log_sum; }
};

// Entries arrive in ascending index order. Equal values keep the earlier ID.
struct Top5 {
    static constexpr float low = -std::numeric_limits<float>::infinity();
    float values[5] = {low, low, low, low, low};
    std::size_t ids[5] = {};

    void add(float x, std::size_t index) noexcept {
        if (x <= values[4]) {
            return;
        }
        int j = 4;
        while (j > 0 && x > values[j - 1]) {
            values[j] = values[j - 1];
            ids[j] = ids[j - 1];
            --j;
        }
        values[j] = x;
        ids[j] = index;
    }
};

struct Totals {
    double forward = 0, reverse = 0, js = 0;
    double max_diff = 0, squared = 0, dot = 0, xx = 0, yy = 0;
    Top5 ref, cand;

    void add(float x, float y, std::size_t i, Normalizer p, Normalizer q) noexcept;
    LogitMetrics finish(std::size_t n) const noexcept;
};

#ifdef SIMD_CE_HAS_AVX2
Partition partition_avx2(const float* data, std::size_t n, float* snapshot) noexcept;
void output_avx2(const float* data, float* output, std::size_t n, Normalizer norm) noexcept;
LogitMetrics compare_avx2(const float* x, const float* y, std::size_t n,
                          Normalizer p, Normalizer q) noexcept;
#endif

}  // namespace simd_ce::detail
