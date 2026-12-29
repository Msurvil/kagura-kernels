#include "draft_overlap/distribution.hpp"

#include <algorithm>
#include <numeric>
#include <random>
#include <stdexcept>

namespace draft_overlap {
namespace {

void validate(std::size_t active, double hit_rate) {
    if (active > max_active) {
        throw std::invalid_argument("too many active experts");
    }
    if (!(hit_rate >= 0.0 && hit_rate <= 1.0)) {
        throw std::invalid_argument("hit rate must be in [0, 1]");
    }
}

} // namespace

void MissDistribution::normalize() {
    const auto bins = probabilities();
    const double total = std::accumulate(bins.begin(), bins.end(), 0.0);
    if (total == 0.0) {
        throw std::invalid_argument("empty empirical distribution");
    }
    for (std::size_t m = 0; m <= active_; ++m) {
        mass_[m] /= total;
    }
}

MissDistribution MissDistribution::binomial(std::size_t active, double hit_rate) {
    validate(active, hit_rate);
    MissDistribution result(active);
    result.most_misses_ = hit_rate == 1.0 ? 0 : active;
    if (hit_rate == 0.0 || hit_rate == 1.0 || active == 0) {
        result.mass_[result.most_misses_] = 1.0;
        return result;
    }

    // Start at a mode. Adjacent mass ratios allow both tails to decay
    // independently, even when one endpoint is too tiny to represent.
    const double q = 1.0 - hit_rate;
    const auto mode = std::min(active, static_cast<std::size_t>(static_cast<double>(active + 1) * q));
    auto& p = result.mass_;
    p[mode] = 1.0;
    for (std::size_t m = mode; m > 0; --m) {
        p[m - 1] = p[m] * static_cast<double>(m) * hit_rate /
                   (static_cast<double>(active - m + 1) * q);
    }
    for (std::size_t m = mode; m < active; ++m) {
        p[m + 1] = p[m] * static_cast<double>(active - m) * q /
                   (static_cast<double>(m + 1) * hit_rate);
    }
    result.normalize();
    return result;
}

MissDistribution MissDistribution::empirical(std::span<const std::uint64_t> counts) {
    if (counts.empty() || counts.size() > max_active + 1) {
        throw std::invalid_argument("a histogram needs K + 1 bins for a supported K");
    }
    MissDistribution result(counts.size() - 1);
    for (std::size_t m = 0; m < counts.size(); ++m) {
        result.mass_[m] = static_cast<double>(counts[m]);
        if (counts[m] != 0) {
            result.most_misses_ = m;
        }
    }
    result.normalize();
    return result;
}

MissDistribution MissDistribution::simulate(std::size_t active, double hit_rate,
                                            std::uint64_t layers, std::uint64_t seed) {
    validate(active, hit_rate);
    if (layers == 0) {
        throw std::invalid_argument("simulation requires at least one layer");
    }
    std::mt19937_64 engine(seed);
    std::array<std::uint64_t, max_active + 1> counts{};
    for (std::uint64_t i = 0; i < layers; ++i) {
        std::size_t misses = 0;
        for (std::size_t j = 0; j < active; ++j) {
            // Fix the integer-to-uniform mapping across standard libraries.
            const double sample = static_cast<double>(engine() >> 11) * 0x1p-53;
            misses += sample >= hit_rate;
        }
        ++counts[misses];
    }
    return empirical({counts.data(), active + 1});
}

} // namespace draft_overlap
