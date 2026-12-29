#pragma once

#include "moe/planner.hpp"

namespace moe {

struct Observations {
    double fast_hit_rate;
    double distortion;
};

class TraceSampler {
public:
    TraceSampler(const Problem&, const Plan&);
    const Metrics& predicted() const noexcept { return predicted_; }
    // Independent categorical draws with replacement. Does not allocate.
    Observations sample(std::uint64_t draws, std::uint64_t seed) const;

private:
    struct Entry {
        double cumulative;
        double loss;
        bool fast;
    };
    Metrics predicted_;
    std::vector<Entry> distribution_;
};

} // namespace moe
