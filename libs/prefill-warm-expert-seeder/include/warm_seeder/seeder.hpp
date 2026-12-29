#pragma once

#include "warm_seeder/histogram.hpp"

#include <cstddef>
#include <limits>
#include <span>
#include <vector>

namespace warm_seeder {

struct LayerLimits {
    std::size_t min_seeds = 0;
    std::size_t max_seeds = std::numeric_limits<std::size_t>::max();
    std::vector<ExpertId> pinned;
};

enum class Ranking { utility, frequency };

// Rows are ordered from highest to lowest priority for initial residency.
using SeedPlan = std::vector<std::vector<ExpertId>>;

class WarmSeeder {
public:
    WarmSeeder(std::size_t experts, std::vector<LayerLimits> limits);

    std::size_t experts() const noexcept { return experts_; }
    std::span<const LayerLimits> limits() const noexcept { return limits_; }

    SeedPlan fixed(const Histogram& histogram, std::span<const std::size_t> counts,
                   Ranking ranking = Ranking::utility) const;
    SeedPlan global(const Histogram& histogram, std::size_t total_dyn_budget,
                    Ranking ranking = Ranking::utility) const;

private:
    void check_shape(const Histogram& histogram) const;

    std::size_t experts_;
    std::vector<LayerLimits> limits_;
    SeedPlan eligible_;
};

} // namespace warm_seeder
