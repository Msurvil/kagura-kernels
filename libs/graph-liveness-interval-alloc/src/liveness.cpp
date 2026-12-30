#include <gla/planner.hpp>

#include <algorithm>
#include <bit>

namespace gla {

Status analyze(std::size_t steps, std::span<const Tensor> tensors, std::span<const Use> uses,
               std::span<Interval> intervals) noexcept {
    if (intervals.size() < tensors.size()) return Status::insufficient_storage;
    for (std::size_t id = 0; id < tensors.size(); ++id) {
        const auto& t = tensors[id];
        if (t.producer > steps) return Status::invalid_producer;
        if (!std::has_single_bit(t.alignment)) return Status::invalid_alignment;
        intervals[id] = {t.producer, t.retained ? steps : t.producer, t.bytes, t.alignment};
    }
    for (const auto& use : uses) {
        if (use.tensor >= tensors.size() || use.consumer > steps) return Status::invalid_use;
        auto& range = intervals[use.tensor];
        if (use.consumer <= range.first) return Status::invalid_use;
        range.last = std::max(range.last, use.consumer);
    }
    return Status::ok;
}

} // namespace gla
