// SPDX-License-Identifier: MIT
#pragma once

#include "moe_route/route.hpp"

#include <bit>
#include <cmath>
#include <limits>

namespace moe_route::detail {

using std::size_t;
using std::uint32_t;
constexpr float neg_inf = -std::numeric_limits<float>::infinity();
static_assert(std::numeric_limits<float>::is_iec559 && sizeof(float) == 4);

// Nearest multiple of ln(2), split so n * ln2_hi is exact for |n| <= 150.
// The degree-seven Taylor remainder on [-ln(2)/2, ln(2)/2] is below 8e-9.
constexpr float log2e = 1.4426950408889634f;
constexpr float ln2_hi = 0.693145751953125f;
constexpr float ln2_lo = 1.428606765330187e-6f;
constexpr float coefficients[] = {1.0f, 1.0f, 0.5f, 1.0f / 6, 1.0f / 24,
                                  1.0f / 120, 1.0f / 720, 1.0f / 5040};

// Input is nonpositive. Split the scale for subnormals to round only once.
inline float exp_negative(float x) noexcept {
    if (x <= -104.0f) return 0.0f;
    const int n = static_cast<int>(x * log2e - 0.5f);
    const float nf = static_cast<float>(n);
    const float r = (x - nf * ln2_hi) - nf * ln2_lo;
    float p = coefficients[7];
    for (int i = 6; i >= 0; --i) p = p * r + coefficients[i];
    if (n < -126) {
        p *= std::bit_cast<float>((n + 126 + 127) << 23);
        return p * std::numeric_limits<float>::min();
    }
    return p * std::bit_cast<float>((n + 127) << 23);
}

inline float sigmoid(float x) noexcept {
    if (std::isnan(x)) return neg_inf;
    const float z = exp_negative(-std::fabs(x));
    return (x < 0.0f ? z : 1.0f) / (1.0f + z);
}

// Groups, when present, are sorted by descending ID. Iterating each range
// backwards lets a candidate replace an equal incumbent unconditionally.
struct Candidates {
    const float* raw;
    const float* bias;
    const GroupScore* groups;
    size_t count;
    size_t width;

    size_t start(size_t i) const noexcept {
        return groups ? groups[i].group_id * width : 0;
    }

    float score(size_t i) const noexcept {
        return bias ? raw[i] + bias[i] : raw[i];
    }
};

struct Kernels {
    bool (*finite_bias)(const float*, size_t) noexcept;
    void (*softmax)(const float*, float*, size_t) noexcept;
    void (*sigmoid)(const float*, float*, size_t) noexcept;
    double (*group_score)(const float*, const float*, size_t, size_t, float*) noexcept;
    void (*select)(Candidates, Route*, size_t) noexcept;
};

extern const Kernels scalar;
#ifdef MOE_ROUTE_HAS_AVX2
extern const Kernels avx2;
#endif

double scalar_group_score(const float*, const float*, size_t, size_t, float*) noexcept;
void scalar_select(Candidates, Route*, size_t) noexcept;

} // namespace moe_route::detail
