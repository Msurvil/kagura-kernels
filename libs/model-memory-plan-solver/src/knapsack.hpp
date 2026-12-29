#pragma once

#include "mem_plan/solver.hpp"
#include <cstddef>
#include <vector>

namespace mem_plan::detail {

struct Option {
    Bytes vram, disk;
    double latency, kl, cost;
    Precision precision;
    std::uint32_t core = 0, dynamic = 0;
    double hit = 0;
};

// Multiple-choice knapsack. Each group contains a simultaneous minimum
// for both resources. A group is either dense weights or one expert layout.
class Knapsack {
public:
    void reset(Bytes vram, Bytes disk, bool disk_constrained);
    void add(Option option);
    bool finish_group();
    // Returns cutoff if this layout cannot improve the global solution.
    double optimize(double cutoff);
    const Option& selected(std::size_t group) const { return options_[path_[group]]; }

private:
    struct State {
        Bytes vram, disk;
        double cost;
        std::size_t previous, option;
    };
    struct Group {
        std::size_t begin, end;
        Bytes min_vram, min_disk;
        long double bound = 0;
    };
    struct Prices {
        long double vram = 0, disk = 0;
    };

    Bytes vram_ = 0, disk_ = 0;
    bool constrained_ = false;
    std::vector<Group> groups_;
    std::vector<Option> options_;
    std::vector<std::size_t> path_, trial_, eligible_;
    std::vector<State> trace_, candidates_;
    std::vector<Bytes> keys_;
    std::vector<double> tree_;

    std::size_t pareto();
    Prices relax();
};

} // namespace mem_plan::detail
