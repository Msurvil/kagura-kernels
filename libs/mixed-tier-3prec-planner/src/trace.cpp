#include "moe/trace.hpp"
#include "internal.hpp"

#include <algorithm>
#include <random>
#include <stdexcept>

namespace moe {

TraceSampler::TraceSampler(const Problem& problem, const Plan& plan)
    : predicted_(evaluate(problem, plan)) {
    distribution_.reserve(plan.assignments.size());
    long double sum = 0;
    std::size_t i = 0;
    for (const auto& layer : problem.layers) {
        const double mass = detail::layer_mass(layer);
        for (double f : layer.frequencies) {
            const auto a = plan.assignments[i++];
            if (f == 0) {
                continue;
            }
            sum += (f / mass) / static_cast<double>(problem.layers.size());
            const auto loss = layer.sensitivity * problem.precisions[detail::index(a.precision)].distortion;
            distribution_.push_back({std::min(1.0, static_cast<double>(sum)), loss,
                                     a.tier == Tier::FastTier});
        }
    }
    distribution_.back().cumulative = 1;
}

Observations TraceSampler::sample(std::uint64_t draws, std::uint64_t seed) const {
    if (draws == 0 || distribution_.empty()) {
        throw std::invalid_argument("empty trace");
    }
    std::mt19937_64 rng(seed);
    std::uint64_t hits = 0;
    long double mean_loss = 0;
    for (std::uint64_t k = 0; k < draws; ++k) {
        const double u = static_cast<double>(rng() >> 11) * 0x1p-53;
        const auto it = std::upper_bound(distribution_.begin(), distribution_.end(), u,
            [](double value, const Entry& e) { return value < e.cumulative; });
        hits += it->fast;
        mean_loss += (it->loss - mean_loss) / static_cast<long double>(k + 1);
    }
    return {static_cast<double>(hits) / static_cast<double>(draws),
            static_cast<double>(mean_loss)};
}

} // namespace moe
