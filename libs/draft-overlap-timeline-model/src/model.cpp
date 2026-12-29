#include "draft_overlap/model.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace draft_overlap {
namespace {

void validate_costs(const Costs& c) {
    if (c.cpu_threads == 0) {
        throw std::invalid_argument("cpu_threads must be positive");
    }
    for (double value : {c.gpu_launch_us, c.gpu_per_hit_us, c.wddm_launch_us, c.wddm_sync_us,
                         c.doorbell_us, c.vnni_per_miss_us, c.h2d_setup_us, c.h2d_per_miss_us}) {
        if (!std::isfinite(value) || value < 0.0) {
            throw std::invalid_argument("costs must be finite and nonnegative");
        }
    }
}

// Both inequalities are monotone in h. Keep the qualifying side of the bracket.
template<class Predicate>
double first_rate(Predicate qualifies) {
    double low = 0.0;
    double high = 1.0;
    // Continue to adjacent representable values even for roots close to zero.
    for (;;) {
        const double mid = std::midpoint(low, high);
        if (mid == low || mid == high) {
            break;
        }
        if (qualifies(mid)) {
            high = mid;
        } else {
            low = mid;
        }
    }
    return high;
}

} // namespace

LayerModel::LayerModel(std::size_t active, Costs costs) : active_(active) {
    if (active > max_active) {
        throw std::invalid_argument("too many active experts");
    }
    validate_costs(costs);
    const double vnni = costs.vnni_per_miss_us / static_cast<double>(costs.cpu_threads);
    for (std::size_t m = 0; m <= active; ++m) {
        const std::size_t g = active - m;
        const double gpu = g == 0 ? 0.0 :
            costs.gpu_launch_us + costs.wddm_launch_us +
            static_cast<double>(g) * costs.gpu_per_hit_us + costs.wddm_sync_us;
        const double cpu = m == 0 ? 0.0 :
            costs.doorbell_us + static_cast<double>(m) * vnni +
            costs.h2d_setup_us + static_cast<double>(m) * costs.h2d_per_miss_us;
        layers_[m] = {g, m, gpu, cpu};
        // Leave headroom for rounding in the expected serial time.
        if (gpu + cpu > std::numeric_limits<double>::max() / 2.0) {
            throw std::overflow_error("layer times exceed the supported range");
        }
    }
}

Layer LayerModel::layer(std::size_t misses) const {
    if (misses > active_) {
        throw std::out_of_range("misses exceed the active expert count");
    }
    return layers_[misses];
}

Metrics LayerModel::evaluate(const MissDistribution& distribution) const {
    if (distribution.active() != active_) {
        throw std::invalid_argument("distribution and model have different expert counts");
    }
    Metrics result;
    const auto p = distribution.probabilities();
    for (std::size_t m = 0; m <= active_; ++m) {
        const auto& split = layers_[m];
        result.gpu_us += p[m] * split.gpu_us;
        result.cpu_us += p[m] * split.cpu_us;
        if (split.cpu_us > split.gpu_us) {
            result.exposed_cpu_us += p[m] * split.exposed_cpu_us();
            result.exposure_probability += p[m];
        }
    }
    // E[max(G,C)] = E[G] + E[(C-G)+]. Accumulate the tail directly so
    // subtracting two nearly equal expected times cannot discard it.
    result.overlap_us = result.gpu_us + result.exposed_cpu_us;
    result.serial_us = result.gpu_us + result.cpu_us;
    result.exposure_probability = std::min(1.0, result.exposure_probability);
    result.fully_hidden = layers_[distribution.most_misses()].exposed_cpu_us() == 0.0;
    return result;
}

Metrics LayerModel::binomial(double hit_rate) const {
    return evaluate(MissDistribution::binomial(active_, hit_rate));
}

Frontier LayerModel::frontier(double tolerance) const {
    if (!(tolerance >= 0.0 && tolerance <= 1.0)) {
        throw std::invalid_argument("relative tolerance must be in [0, 1]");
    }
    std::size_t hits = 0;
    while (layers_[active_ - hits].exposed_cpu_us() > 0.0) {
        ++hits;
    }
    if (hits == 0) {
        return {0, 0.0, 0.0, 0.0};
    }
    // An all-miss draw exposes CPU work with probability (1-h)^K for h < 1.
    if (layers_[0].gpu_us == 0.0) {
        return {hits, 1.0, 1.0, 1.0};
    }
    const double balance = first_rate([this](double h) {
        const Metrics mean = binomial(h);
        return mean.cpu_us <= mean.gpu_us;
    });
    const double practical = tolerance == 0.0 ? 1.0 : first_rate([this, tolerance](double h) {
        const Metrics mean = binomial(h);
        return mean.exposed_cpu_us <= tolerance * mean.gpu_us;
    });
    return {hits, 1.0, balance, practical};
}

} // namespace draft_overlap
