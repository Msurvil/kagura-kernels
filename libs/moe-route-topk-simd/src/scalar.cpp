// SPDX-License-Identifier: MIT
#include "kernels.hpp"

#include <algorithm>
#include <functional>

namespace moe_route::detail {
namespace {

bool finite_bias(const float* bias, size_t n) noexcept {
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(bias[i])) return false;
    }
    return true;
}

void softmax_row(const float* x, float* raw, size_t n) noexcept {
    float peak = neg_inf;
    for (size_t i = 0; i < n; ++i) peak = std::max(peak, x[i]);
    if (!std::isfinite(peak)) {
        for (size_t i = 0; i < n; ++i) {
            raw[i] = std::isnan(x[i]) ? neg_inf : static_cast<float>(x[i] == peak);
        }
        return;
    }
    for (size_t i = 0; i < n; ++i) {
        raw[i] = std::isnan(x[i]) ? neg_inf : exp_negative(x[i] - peak);
    }
}

void sigmoid_row(const float* x, float* raw, size_t n) noexcept {
    for (size_t i = 0; i < n; ++i) raw[i] = sigmoid(x[i]);
}

bool better(Route a, Route b) noexcept {
    return a.weight > b.weight || (a.weight == b.weight && a.expert_id < b.expert_id);
}

} // namespace

double scalar_group_score(const float* raw, const float* bias, size_t width,
                          size_t m, float* scratch) noexcept {
    const Candidates group{raw, bias, nullptr, 1, width};
    if (m <= 2) {
        float first = neg_inf;
        float second = neg_inf;
        for (size_t i = 0; i < width; ++i) {
            const float v = group.score(i);
            second = std::max(second, std::min(first, v));
            first = std::max(first, v);
        }
        return static_cast<double>(first) + (m == 2 ? second : 0.0f);
    }

    // Bounded min-heap in the caller's extra m floats, then sum largest first.
    constexpr auto compare = std::greater<float>{};
    for (size_t i = 0; i < m; ++i) scratch[i] = group.score(i);
    std::make_heap(scratch, scratch + m, compare);
    for (size_t i = m; i < width; ++i) {
        const float v = group.score(i);
        if (v <= scratch[0]) continue;
        std::pop_heap(scratch, scratch + m, compare);
        scratch[m - 1] = v;
        std::push_heap(scratch, scratch + m, compare);
    }
    std::sort_heap(scratch, scratch + m, compare);
    double sum = 0;
    for (size_t i = 0; i < m; ++i) sum += scratch[i];
    return sum;
}

void scalar_select(Candidates c, Route* out, size_t k) noexcept {
    // Route::weight temporarily stores the ranking score, never the final bias.
    if (k <= 8) {
        std::fill_n(out, k, Route{0, neg_inf});
        for (size_t g = 0; g < c.count; ++g) {
            const size_t start = c.start(g);
            for (size_t i = start + c.width; i-- > start;) {
                const float score = c.score(i);
                if (score < out[k - 1].weight) continue;
                size_t j = k - 1;
                while (j && score >= out[j - 1].weight) {
                    out[j] = out[j - 1];
                    --j;
                }
                out[j] = {static_cast<uint32_t>(i), score};
            }
        }
        return;
    }

    size_t filled = 0;
    for (size_t g = 0; g < c.count; ++g) {
        const size_t start = c.start(g);
        for (size_t i = start; i < start + c.width; ++i) {
            const Route candidate{static_cast<uint32_t>(i), c.score(i)};
            if (filled < k) {
                out[filled++] = candidate;
                if (filled == k) std::make_heap(out, out + k, better);
            } else if (better(candidate, out[0])) {
                std::pop_heap(out, out + k, better);
                out[k - 1] = candidate;
                std::push_heap(out, out + k, better);
            }
        }
    }
    std::sort_heap(out, out + k, better);
}

const Kernels scalar{finite_bias, softmax_row, sigmoid_row, scalar_group_score, scalar_select};

} // namespace moe_route::detail
