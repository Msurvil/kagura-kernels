#pragma once

#include "draft_overlap/model.hpp"

#include <initializer_list>
#include <iosfwd>

namespace draft_overlap {

enum class TableFormat { csv, markdown };
enum class Sweep { baseline, full };

// Baseline uses the supplied costs. Full varies the thread count and both
// WDDM delays independently while holding the remaining costs fixed.
template<class Visitor>
void visit_models(Sweep sweep, Costs costs, Visitor visit) {
    const auto visit_counts = [&] {
        for (std::size_t k = 2; k <= 8; ++k) {
            visit(LayerModel(k, costs), costs);
        }
    };
    if (sweep == Sweep::baseline) {
        visit_counts();
        return;
    }
    for (unsigned threads : {1u, 2u, 4u, 8u, 16u}) {
        costs.cpu_threads = threads;
        for (double launch : {0.0, 8.0}) {
            costs.wddm_launch_us = launch;
            for (double sync : {0.0, 4.0}) {
                costs.wddm_sync_us = sync;
                visit_counts();
            }
        }
    }
}

constexpr unsigned hit_intervals(Sweep sweep) noexcept {
    return sweep == Sweep::baseline ? 10u : 100u;
}

void write_tradeoffs(std::ostream& destination, TableFormat format,
                     Sweep sweep = Sweep::baseline, Costs costs = {});

} // namespace draft_overlap
