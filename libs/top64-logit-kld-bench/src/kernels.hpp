// SPDX-License-Identifier: MIT
#pragma once

#include "top64/top64.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace top64::detail {

struct Entry {
    float value;
    std::uint32_t id;
};

inline bool better(Entry a, Entry b) noexcept {
    return a.value > b.value || (a.value == b.value && a.id < b.id);
}

// The root is the worst retained entry. IDs arrive in increasing order,
// so equality at the threshold can never displace a retained ID.
struct Selection {
    std::array<Entry, k> heap;
    void offer(float value, std::size_t index) noexcept {
        if (value <= heap[0].value) return;
        const Entry next{value, static_cast<std::uint32_t>(index)};
        std::size_t parent = 0;
        while (2 * parent + 1 < k) {
            auto child = 2 * parent + 1;
            if (child + 1 < k && better(heap[child], heap[child + 1])) ++child;
            if (!better(next, heap[child])) break;
            heap[parent] = heap[child];
            parent = child;
        }
        heap[parent] = next;
    }
};

using Ids = std::array<std::uint32_t, k>;
using Logits = std::span<const float>;
using Lanes = std::array<double, 4>;

inline double reduce(const Lanes& lanes) noexcept {
    return (lanes[0] + lanes[2]) + (lanes[1] + lanes[3]);
}

struct Products { double dot, pp, qq; };
struct Kernels {
    float (*select)(Logits, Selection&);
    double (*tail)(Logits, const Ids&, double);
    Products (*products)(const float*, const float*, const float*);
};
const Kernels& kernels(Backend backend);
#ifdef TOP64_X86
extern const Kernels avx2_kernels;
#endif

// exp(x) = 2^n exp(r), |r| <= log(2)/2. Split log(2) for range
// reduction. Both implementations perform the same explicit fused operations.
inline constexpr double log2e = 1.4426950408889634074;
inline constexpr double ln2_hi = 0.69314718036912381649;
inline constexpr double ln2_lo = 1.908214929270587816e-10;
// Keep the tail scaled up until after summation. Even if every omitted
// probability underflows individually, their sum can be representable.
inline constexpr double exp_bias = 1023.0 + 128.0;
inline constexpr double exp_cutoff = -780.0; // UINT32_MAX * exp(-780) rounds to zero.

template<class D, class Fused>
inline D exp_polynomial(D r, D r2, Fused fma_const) noexcept {
    // Even and odd chains can execute concurrently. Through degree 13,
    // the omitted Taylor remainder is below 6e-18 on the reduced interval.
    D even = fma_const(r2, 1.0 / 479001600.0, 1.0 / 3628800.0);
    D odd  = fma_const(r2, 1.0 / 6227020800.0, 1.0 / 39916800.0);
    even = fma_const(r2, even, 1.0 / 40320.0);
    odd  = fma_const(r2, odd, 1.0 / 362880.0);
    even = fma_const(r2, even, 1.0 / 720.0);
    odd  = fma_const(r2, odd, 1.0 / 5040.0);
    even = fma_const(r2, even, 1.0 / 24.0);
    odd  = fma_const(r2, odd, 1.0 / 120.0);
    even = fma_const(r2, even, 0.5);
    odd  = fma_const(r2, odd, 1.0 / 6.0);
    even = fma_const(r2, even, 1.0);
    odd  = fma_const(r2, odd, 1.0);
    return fma_const(r, odd, even);
}

// Exclude the selected IDs before summation. Only batches intersecting a
// selected ID or the end of the input require a temporary copy.
template<class Accumulator>
double sum_tail(Logits values, const Ids& sorted, double maximum) noexcept {
    double total = 0, correction = 0;
    std::size_t next = 0;
    constexpr float skip = -std::numeric_limits<float>::infinity();
    for (std::size_t start = 0; start < values.size();) {
        const auto end = start + std::min<std::size_t>(512, values.size() - start);
        Accumulator acc(maximum);
        for (auto i = start; i < end;) {
            const auto n = std::min<std::size_t>(8, end - i);
            const auto* data = values.data() + i;
            if (n == 8 && (next == k || sorted[next] >= i + n)) {
                acc.add(data);
            } else {
                float masked[8];
                std::copy_n(data, n, masked);
                std::fill(masked + n, masked + 8, skip);
                while (next < k && sorted[next] < i + n) masked[sorted[next++] - i] = skip;
                acc.add(masked);
            }
            i += n;
        }
        const double adjusted = acc.sum() - correction;
        const double updated = total + adjusted;
        correction = (updated - total) - adjusted;
        total = updated;
        start = end;
    }
    return total * 0x1p-128;
}

} // namespace top64::detail
