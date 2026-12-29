#include "parity/metrics.hpp"

#include <algorithm>
#include <cmath>

namespace parity {
namespace {
constexpr double infinity = std::numeric_limits<double>::infinity();

double relative(double error, double reference) {
    if (reference == 0) return error == 0 ? 0 : infinity;
    return error / std::abs(reference);
}

float to_float(double ref) {
    // Overflow threshold for round-to-nearest binary32.
    constexpr double limit = 0x1.ffffffp127;
    constexpr double largest = std::numeric_limits<float>::max();
    if (std::abs(ref) >= limit) {
        constexpr float inf = std::numeric_limits<float>::infinity();
        return ref < 0 ? -inf : inf;
    }
    return static_cast<float>(std::clamp(ref, -largest, largest));
}

template<class T>
void top(std::vector<std::size_t>& order, std::span<const T> values, std::size_t k) {
    std::partial_sort(order.begin(), order.begin() + k, order.end(),
        [values](std::size_t i, std::size_t j) {
            return values[i] == values[j] ? i < j : values[i] > values[j];
        });
}
} // namespace

void MetricsWorkspace::reserve(std::size_t n) {
    errors_.reserve(n);
    ref_order_.reserve(n);
    test_order_.reserve(n);
    ranks_.reserve(n);
    tree_.reserve(n + 1);
}

template<class T>
ParityMetrics MetricsWorkspace::compute(std::span<const T> ref, std::span<const float> test,
                                        std::size_t k) {
    if (ref.size() != test.size() || !k)
        throw std::invalid_argument("metrics require equal lengths and positive k");
    ParityMetrics m;
    m.samples = ref.size();
    errors_.clear();
    ref_order_.clear();
    reserve(m.samples);
    double ref_max = 0, test_max = 0;
    for (std::size_t i = 0; i < m.samples; ++i) {
        const double a = ref[i], b = test[i];
        if (!std::isfinite(a) || !std::isfinite(b)) {
            m.nan_count += std::isnan(a) + std::isnan(b);
            m.inf_count += std::isinf(a) + std::isinf(b);
            continue;
        }
        const double error = std::abs(a - b);
        ref_max = std::max(ref_max, std::abs(a));
        test_max = std::max(test_max, std::abs(b));
        m.max_abs_err = std::max(m.max_abs_err, error);
        m.max_ulp = std::max(m.max_ulp, ulp_distance(to_float(a), test[i]));
        errors_.push_back(relative(error, a));
        ref_order_.push_back(i);
    }
    m.finite_pairs = ref_order_.size();
    if (!m.finite_pairs) return m;

    // Normalize each vector separately so large or tiny norms remain usable.
    double aa = 0, bb = 0, ab = 0, ee = 0;
    for (auto i : ref_order_) {
        const double a = ref[i], b = test[i];
        const double u = ref_max ? a / ref_max : 0;
        const double v = test_max ? b / test_max : 0;
        const double e = m.max_abs_err ? (a - b) / m.max_abs_err : 0;
        aa += u * u;
        bb += v * v;
        ab += u * v;
        ee += e * e;
    }
    m.cosine = aa && bb ? std::clamp(ab / std::sqrt(aa * bb), -1., 1.) : (aa == bb ? 1. : 0.);
    m.l2_relative_error = aa ? (m.max_abs_err / ref_max) * std::sqrt(ee / aa)
                             : relative(m.max_abs_err, 0);
    const auto p99 = errors_.begin() + (m.finite_pairs - m.finite_pairs / 100 - 1);
    std::nth_element(errors_.begin(), p99, errors_.end());
    m.p99_relative_error = *p99;

    m.top_k = std::min(k, m.finite_pairs);
    test_order_ = ref_order_;
    top(ref_order_, ref, m.top_k);
    top(test_order_, test, m.top_k);
    ranks_.assign(m.samples, m.top_k);
    for (std::size_t i = 0; i < m.top_k; ++i) ranks_[ref_order_[i]] = i;

    // Count inversions within the intersection using prefix counts by rank.
    tree_.assign(m.top_k + 1, 0);
    double discordant = 0;
    for (std::size_t i = 0; i < m.top_k; ++i) {
        const auto rank = ranks_[test_order_[i]];
        if (rank == m.top_k) continue;
        std::size_t earlier = 0;
        for (auto j = rank; j; j &= j - 1) earlier += tree_[j];
        discordant += static_cast<double>(m.common_top_k - earlier);
        ++m.common_top_k;
        for (auto j = rank + 1; j <= m.top_k; j += j & (~j + 1)) ++tree_[j];
    }
    const double common = static_cast<double>(m.common_top_k);
    m.top_k_overlap = common / static_cast<double>(m.top_k);
    m.kendall_tau = common < 2 ? 1. : 1. - 4. * discordant / (common * (common - 1.));
    return m;
}

ParityMetrics MetricsWorkspace::evaluate(std::span<const double> ref, std::span<const float> test,
                                          std::size_t k) {
    return compute(ref, test, k);
}
ParityMetrics MetricsWorkspace::evaluate(std::span<const float> ref, std::span<const float> test,
                                          std::size_t k) {
    return compute(ref, test, k);
}
ParityMetrics evaluate(std::span<const double> ref, std::span<const float> test, std::size_t k) {
    return MetricsWorkspace{}.evaluate(ref, test, k);
}
ParityMetrics evaluate(std::span<const float> ref, std::span<const float> test, std::size_t k) {
    return MetricsWorkspace{}.evaluate(ref, test, k);
}
} // namespace parity
