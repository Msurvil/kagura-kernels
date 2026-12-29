// SPDX-License-Identifier: MIT
#pragma once

#include "simd_alibi_pos_bias.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace pos_bias::detail {

using std::int32_t;
using std::size_t;

struct Rows {
    float* scores;
    size_t heads, query, length;
    size_t first, last; // visible keys [first, last)
    float cap;

    float* mask_and_get(size_t h) const noexcept {
        float* row = scores + h * length;
        constexpr float masked = -std::numeric_limits<float>::infinity();
        std::fill(row, row + first, masked);
        std::fill(row + last, row + length, masked);
        return row;
    }
};

inline float softcap(float score, float cap) noexcept {
    return static_cast<float>(cap * std::tanh(static_cast<double>(score) / cap));
}

inline float alibi(float score, float slope, size_t distance) noexcept {
    return std::fma(-slope, static_cast<float>(distance), score);
}

struct BucketRule {
    int32_t buckets, side, exact, limit;
    double log_range;

    BucketRule(bool bidirectional, int32_t count, int32_t max_distance) noexcept
        : buckets(count), side(bidirectional ? count / 2 : count),
          exact(side / 2), limit(max_distance),
          log_range(valid() ? log_distance(limit) : 0.0) {}

    bool valid() const noexcept { return exact > 0 && limit > exact; }
    bool bidirectional() const noexcept { return side != buckets; }

    double log_distance(int32_t d) const noexcept {
        // log(d / exact), retaining precision when the ratio is near one.
        return std::log1p(static_cast<double>(d - exact) / exact);
    }

    int32_t magnitude(int32_t distance) const noexcept {
        if (distance < exact) return distance;
        if (distance >= limit) return side - 1;
        const double scaled = log_distance(distance) / log_range * (side - exact);
        // At an exact transition the rounded logs and ratio can undershoot
        // the integer by a few ulps, e.g. log(2)/log(32)*5.
        constexpr double guard = 1.0 + 4.0 * std::numeric_limits<double>::epsilon();
        return std::min(side - 1, exact + static_cast<int32_t>(scaled * guard));
    }

    int32_t index(int32_t relative) const noexcept {
        if (relative > 0) return bidirectional() ? side + magnitude(relative) : 0;
        // Clamp before negation, including for INT32_MIN.
        return magnitude(-std::max(relative, -limit));
    }

    int32_t relative(size_t key, size_t query) const noexcept {
        const auto bound = static_cast<size_t>(limit);
        if (key >= query) return static_cast<int32_t>(std::min(key - query, bound));
        return -static_cast<int32_t>(std::min(query - key, bound));
    }
};

// Bucket IDs are shared by all heads. Tile them to keep scratch space fixed
// even for long contexts. Each score is either masked or updated once.
template<class Kernel>
void t5_rows(const Rows& rows, const float* weights, const BucketRule& rule,
             const Kernel& kernel) noexcept {
    for (size_t h = 0; h < rows.heads; ++h) rows.mask_and_get(h);
    alignas(32) int32_t ids[256];
    for (size_t k = rows.first; k < rows.last;) {
        const size_t count = std::min<size_t>(256, rows.last - k);
        kernel.indices(rule, k, rows.query, count, ids);
        for (size_t h = 0; h < rows.heads; ++h) {
            kernel.add(rows.scores + h * rows.length + k,
                       weights + h * static_cast<size_t>(rule.buckets), ids, count, rows.cap);
        }
        k += count;
    }
}

#ifdef POS_BIAS_HAS_AVX2
void alibi_avx2(const Rows&, const float*) noexcept;
void bucket8_avx2(const BucketRule&, const int32_t*, int32_t*) noexcept;
void t5_avx2(const Rows&, const float*, const BucketRule&) noexcept;
#endif

} // namespace pos_bias::detail
