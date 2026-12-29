#pragma once

#include <retention_guard/guard.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace retention_guard::detail {

inline void validate_alpha(double alpha) {
    constexpr double limit = std::numeric_limits<double>::max() /
                             (16.0 * std::numeric_limits<float>::max() *
                              double(std::numeric_limits<std::size_t>::max()));
    if (!std::isfinite(alpha) || alpha < 0 || alpha > limit)
        throw std::invalid_argument("scale outside safe arithmetic range");
}

inline void validate_bounds(Bounds bounds) {
    if (!std::isfinite(bounds.kl_cap) || bounds.kl_cap < 0 ||
        !std::isfinite(bounds.top1_floor) || bounds.top1_floor < 0 || bounds.top1_floor > 1 ||
        !std::isfinite(bounds.min_target_shift))
        throw std::invalid_argument("invalid retention bounds");
}

struct Sum {
    double value{};
    double correction{};
    void add(double term) noexcept {
        const double y = term - correction;
        const double t = value + y;
        correction = (t - value) - y;
        value = t;
    }
};

struct Row {
    const float* logits;
    const float* direction;
    const double* probabilities;
    std::size_t size;
    double alpha;
    double peak_logit;
    double peak_direction;

    double centered(std::size_t i) const noexcept {
        return (logits[i] - peak_logit) + alpha * (direction[i] - peak_direction);
    }
};

struct Divergence {
    double kl;
    double jsd;
    double slope;
};

struct Kernel {
    double (*partition)(const Row&);
    Divergence (*reduce)(const Row&, double, double, double);
};

Kernel select_kernel(Backend backend);
extern const Kernel scalar_kernel;
extern const Kernel search_kernel;
#if defined(RETENTION_HAS_AVX2)
extern const Kernel avx_kernel;
#endif

struct Trial {
    double kl;
    double preserve;
    double shift;
    double slope;
};

}  // namespace retention_guard::detail

namespace retention_guard {

struct ProbeSuite::Data {
    struct Baseline {
        std::array<std::size_t, 5> top;
        double log_partition;
        double direction_range;
    };
    struct Prepared {
        Domain domain;
        std::vector<Baseline> rows;
        std::vector<double> probabilities;
    };
    std::vector<Prepared> domains;
    std::size_t samples{};

    static SampleScore score(const Prepared& data, std::size_t index, double alpha,
                             detail::Kernel kernel, double* slope = nullptr);
    detail::Trial trial(double alpha) const;
};

}  // namespace retention_guard
