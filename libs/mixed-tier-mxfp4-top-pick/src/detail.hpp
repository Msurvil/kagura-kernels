#pragma once

#include "mxfp4/selector.hpp"

#include <vector>

namespace mxfp4 {

struct UpgradeSelector::Impl {
    struct Layer {
        std::size_t begin, end, floor, cap;
        std::size_t first_bit_row, count_row;
        std::size_t reserve_end = 0;
        std::size_t picked = 0;

        // With no binding cap, counts saturate once the floor is met.
        bool saturated() const { return cap == end - begin; }
        std::size_t last_count() const { return saturated() ? floor : cap; }
        std::size_t transitions() const { return last_count() + (saturated() ? 1 : 0); }
    };

    struct Estimate {
        double p, delta, gain;
    };

    struct Workspace {
        std::uint64_t budget = 0;
        std::vector<std::uint64_t> grid; // Empty for a dense grid in GCD units.
        std::vector<double> values;
        std::vector<std::uint64_t> decisions;
        std::vector<std::size_t> counts;
    };

    std::vector<Candidate> items;
    std::vector<Layer> layers;
    std::vector<std::size_t> layer_of, cheapest, order;
    std::vector<Estimate> estimates;
    std::vector<double> ranks;
    std::vector<unsigned char> picked, baseline;
    std::vector<ExpertKey> keys;
    std::size_t max_dp_bytes;
    std::size_t bit_rows = 0, count_rows = 0, value_rows = 1;
    std::uint64_t unit = 0, total_cost = 0, floor_cost = 0;
    Workspace dp;

    Impl(std::span<const Candidate> input, std::span<const LayerLimit> limits,
         std::size_t max_bytes);
    void set_estimate(std::size_t i, double p, double delta);
    void reset_estimates();
    void solve(Strategy strategy, std::uint64_t budget);
    void rank_and_fill(Strategy strategy, std::uint64_t budget);
    double score(std::span<const unsigned char> mask) const;
    void prepare(std::uint64_t budget);
    void exact(std::uint64_t budget);
};

} // namespace mxfp4
