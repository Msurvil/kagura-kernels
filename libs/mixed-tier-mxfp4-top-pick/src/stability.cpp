#include "detail.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace mxfp4 {
namespace {

// Fixed integer operations and an explicit 53-bit map avoid differences
// between standard library random distribution implementations.
class Noise {
    std::uint64_t state_;
public:
    explicit Noise(std::uint64_t seed) : state_(seed) {}

    double draw() {
        auto x = (state_ += 0x9e3779b97f4a7c15ULL);
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        x ^= x >> 31;
        return static_cast<double>(x >> 11) * 0x1p-52 - 1.0;
    }
};

bool fraction(double x) {
    return x >= 0 && x <= 1;
}

double sampled_delta(const Candidate& c, double noise, double scale) {
    auto d = c.delta_kld;
    if (c.variance) {
        d += noise * scale * std::sqrt(3.0) * std::sqrt(*c.variance);
        if (c.confidence) {
            d = std::clamp(d, c.confidence->lower, c.confidence->upper);
        }
    } else if (c.confidence) {
        const auto bound = noise < 0 ? c.confidence->lower : c.confidence->upper;
        d += std::abs(noise) * scale * (bound - d);
    }
    return std::max(0.0, d);
}

} // namespace

Stability UpgradeSelector::analyze(Strategy strategy, std::uint64_t budget, Drift drift) {
    if (!drift.trials || !fraction(drift.routing_radius) || !fraction(drift.kld_radius) ||
        !fraction(drift.uncertainty_scale)) {
        throw std::invalid_argument("invalid trial count or perturbation radius");
    }
    auto& s = *impl_;
    s.reset_estimates();
    s.solve(strategy, budget);
    std::copy(s.picked.begin(), s.picked.end(), s.baseline.begin());
    Noise noise(drift.seed);
    Stability result{0, 1, 0};
    for (std::size_t t = 0; t < drift.trials; ++t) {
        for (std::size_t i = 0; i < s.items.size(); ++i) {
            const auto& c = s.items[i];
            const double p = std::min(1.0, c.p * (1 + drift.routing_radius * noise.draw()));
            const double d = sampled_delta(c, noise.draw(), drift.uncertainty_scale);
            s.set_estimate(i, p, d * (1 + drift.kld_radius * noise.draw()));
        }
        s.solve(strategy, budget);
        std::size_t intersection = 0, either = 0;
        for (std::size_t i = 0; i < s.items.size(); ++i) {
            intersection += s.picked[i] && s.baseline[i];
            either += s.picked[i] || s.baseline[i];
        }
        const auto overlap = either ? static_cast<double>(intersection) / static_cast<double>(either) : 1.0;
        result.mean_jaccard += overlap;
        result.min_jaccard = std::min(result.min_jaccard, overlap);
        if (strategy != Strategy::exact) s.solve(Strategy::exact, budget);
        const auto regret = s.score(s.picked) - s.score(s.baseline);
        result.worst_regret = std::max(result.worst_regret, regret);
    }
    result.mean_jaccard /= static_cast<double>(drift.trials);
    return result;
}

} // namespace mxfp4
