#include "wddm/timing.hpp"

#include <algorithm>

namespace wddm {

GpuTimes summarize_blocks(std::span<const BlockTimes> stamps, std::size_t blocks_per_kernel) {
    if (!blocks_per_kernel || stamps.size() % blocks_per_kernel)
        throw std::invalid_argument("invalid block timestamp dimensions");

    GpuTimes times;
    Nanoseconds previous = 0;
    bool first = true;
    while (!stamps.empty()) {
        auto begin = stamps.front().begin;
        auto end = stamps.front().end;
        for (const auto& block : stamps.first(blocks_per_kernel)) {
            if (block.end < block.begin) throw std::invalid_argument("nonmonotonic block timer");
            begin = std::min(begin, block.begin);
            end = std::max(end, block.end);
        }
        if (begin < previous) throw std::invalid_argument("overlapping stream timestamps");
        // Each addition spans a disjoint subinterval of the same device clock.
        times.busy_ns += end - begin;
        if (!first) {
            const auto gap = begin - previous;
            times.idle_ns += gap;
            times.max_gap_ns = std::max(times.max_gap_ns, gap);
        }
        first = false;
        previous = end;
        stamps = stamps.subspan(blocks_per_kernel);
    }
    return times;
}

} // namespace wddm
