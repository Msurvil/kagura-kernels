#include "internal.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>

namespace moe {
namespace detail {

void check_lambda(double lambda) {
    if (!std::isfinite(lambda) || lambda < 0) {
        throw std::invalid_argument("lambda must be finite and nonnegative");
    }
}

double layer_mass(const Layer& layer) {
    double mass = 0;
    for (double frequency : layer.frequencies) {
        if (!std::isfinite(frequency) || frequency < 0) {
            throw std::invalid_argument("invalid expert frequency");
        }
        mass += frequency;
    }
    if (!std::isfinite(mass) || mass <= 0) {
        throw std::invalid_argument("each layer needs positive finite frequency mass");
    }
    return mass;
}

void check_capacity(Bytes fast, Bytes host, Bytes smallest, std::size_t count) {
    const Bytes slots = fast / smallest;
    if (slots < count && host / smallest < count - slots) {
        throw std::domain_error("insufficient capacity for the smallest experts");
    }
}

Layout inspect(const Problem& problem) {
    if (problem.layers.empty()) {
        throw std::invalid_argument("no layers");
    }
    const auto& specs = problem.precisions;
    for (std::size_t i = 0; i < specs.size(); ++i) {
        const auto& spec = specs[i];
        if (spec.bytes == 0 || !std::isfinite(spec.distortion) || spec.distortion < 0 ||
            (i && (spec.bytes > specs[i - 1].bytes || spec.distortion < specs[i - 1].distortion))) {
            throw std::invalid_argument("invalid or unordered precision specifications");
        }
    }

    std::size_t count = 0;
    for (const auto& layer : problem.layers) {
        if (!std::isfinite(layer.sensitivity) || layer.sensitivity < 0 ||
            !std::isfinite(layer.sensitivity * specs.back().distortion)) {
            throw std::invalid_argument("invalid layer sensitivity or loss");
        }
        layer_mass(layer);
        if (layer.frequencies.size() > std::numeric_limits<std::size_t>::max() - count) {
            throw std::overflow_error("expert count overflow");
        }
        count += layer.frequencies.size();
    }
    // Check by division before either multiplication, even for UINT64_MAX inputs.
    if (problem.min_dyn_slots > problem.fast_budget / specs.front().bytes / problem.layers.size()) {
        throw std::domain_error("dynamic slots exceed FastTier");
    }
    const Bytes reserve = problem.min_dyn_slots * specs.front().bytes * problem.layers.size();
    const Bytes fast = problem.fast_budget - reserve;
    check_capacity(fast, problem.host_budget, specs.back().bytes, count);
    return {count, reserve, fast, problem.host_budget};
}

std::vector<Item> flatten(const Problem& problem, const Layout& layout) {
    std::vector<Item> items;
    items.reserve(layout.count);
    const auto layers = static_cast<double>(problem.layers.size());
    for (const auto& layer : problem.layers) {
        const double mass = layer_mass(layer);
        for (double f : layer.frequencies) {
            items.push_back({(f / mass) / layers, layer.sensitivity});
        }
    }
    return items;
}

} // namespace detail

double Metrics::objective(double lambda) const {
    detail::check_lambda(lambda);
    const double score = distortion + lambda * latency;
    if (!std::isfinite(score)) {
        throw std::overflow_error("objective overflow");
    }
    return score;
}

Metrics evaluate(const Problem& problem, const Plan& plan) {
    const auto layout = detail::inspect(problem);
    if (plan.assignments.size() != layout.count) {
        throw std::invalid_argument("plan has the wrong number of experts");
    }
    Metrics result;
    result.fast_tier_bytes = result.reserve_bytes = layout.reserve;
    std::size_t i = 0;
    long double distortion = 0, hits = 0, misses = 0;
    for (const auto& layer : problem.layers) {
        const double mass = detail::layer_mass(layer);
        for (double f : layer.frequencies) {
            const auto [precision, tier] = plan.assignments[i++];
            if (detail::index(precision) >= problem.precisions.size() ||
                (tier != Tier::FastTier && tier != Tier::HostTier)) {
                throw std::invalid_argument("invalid assignment");
            }
            const auto& spec = problem.precisions[detail::index(precision)];
            const bool fast = tier == Tier::FastTier;
            auto& used = fast ? result.fast_tier_bytes : result.host_tier_bytes;
            const Bytes budget = fast ? problem.fast_budget : problem.host_budget;
            if (spec.bytes > budget - used) {
                throw std::domain_error(fast ? "FastTier over budget" : "HostTier over budget");
            }
            used += spec.bytes;
            const double p = (f / mass) / static_cast<double>(problem.layers.size());
            (fast ? hits : misses) += p;
            distortion += p * (layer.sensitivity * spec.distortion);
        }
    }
    result.distortion = static_cast<double>(distortion);
    if (!std::isfinite(result.distortion)) {
        throw std::overflow_error("distortion overflow");
    }
    result.fast_hit_rate = static_cast<double>(hits);
    result.latency = static_cast<double>(misses);
    return result;
}

} // namespace moe
