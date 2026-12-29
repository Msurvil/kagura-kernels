#pragma once

#include <fpverify/metrics.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>

namespace fpverify::detail {

static_assert(std::numeric_limits<float>::is_iec559 && sizeof(float) == 4);
constexpr double ln2 = std::numbers::ln2;

[[noreturn]] inline void nonfinite() {
    throw std::invalid_argument("tensor contains a non-finite value");
}

struct Sums {
    double dot{}, p2{}, q2{}, error{}, max_abs{};

    void add(double p, double q) {
        const double d = p - q;
        dot += p * q;
        p2 += p * p;
        q2 += q * q;
        error += d * d;
        max_abs = std::max(max_abs, std::abs(d));
    }

    VectorMetrics finish(std::size_t n) const {
        // Even SIZE_MAX squared finite binary32 samples fit in binary64.
        if (!std::isfinite(p2 + q2)) nonfinite();
        const double cosine = (p2 == 0 || q2 == 0)
            ? static_cast<double>(p2 == q2)
            : std::clamp(dot / std::sqrt(p2 * q2), -1.0, 1.0);
        return {cosine, std::sqrt(error / static_cast<double>(n)), max_abs};
    }
};

// Insertion in input order preserves the first index on equal values.
struct Top {
    float value[5]{};
    Ranking rank{};
    std::size_t count{};

    void add(float v, std::size_t index) {
        if (count == 5 && v <= value[4]) return;
        std::size_t j = std::min(count, std::size_t{4});
        while (j && v > value[j - 1]) {
            value[j] = value[j - 1];
            rank.indices[j] = rank.indices[j - 1];
            --j;
        }
        value[j] = v;
        rank.indices[j] = index;
        count = std::min(count + 1, std::size_t{5});
    }
};

struct Divergence {
    double kl{}, js_twice{};

    void add(double a, double b, double log_ratio) {
        kl += a * log_ratio;
        // log(2*hi/(a+b)) = log1p(|a-b|/(a+b)). Avoid log(0) after underflow.
        if (a + b > 0)
            js_twice += (a + b) * std::log1p(std::abs(a - b) / (a + b))
                        - std::min(a, b) * std::abs(log_ratio);
    }

    LogitMetrics finish(Top& p, Top& q) const {
        const auto k = p.count;
        std::size_t common = 0;
        if (k > 1) {
            p.rank.margin = static_cast<double>(p.value[0]) - p.value[1];
            q.rank.margin = static_cast<double>(q.value[0]) - q.value[1];
        }
        for (std::size_t i = 0; i < k; ++i)
            for (std::size_t j = 0; j < k; ++j)
                common += p.rank.indices[i] == q.rank.indices[j];
        return {std::max(kl, 0.0), std::clamp(js_twice * 0.5, 0.0, ln2),
                p.rank, q.rank, k, common};
    }
};

VectorMetrics vector_avx2(Values p, Values q);
LogitMetrics logit_avx2(Values p, Values q);
// Test entry point for the same exponential used by both AVX2 softmax passes.
void exp_avx2(const float* four, double* out);

} // namespace fpverify::detail
