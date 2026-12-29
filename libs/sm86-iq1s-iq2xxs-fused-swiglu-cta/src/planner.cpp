// SPDX-License-Identifier: MIT
#include "fused_swiglu/moe.hpp"

#include <algorithm>
#include <limits>

namespace fused_swiglu {

bool Shape::valid() const noexcept {
    if (m < 1 || m > max_tokens || h <= 0 || i <= 0 ||
        h % block_size != 0 || i % block_size != 0) {
        return false;
    }
    // Even the larger W13 must be addressable, including on 32-bit hosts.
    constexpr auto limit = (std::numeric_limits<std::size_t>::max)();
    return std::size_t(h / block_size) <= limit / (2 * sizeof(BlockIQ2XXS)) / i;
}

DualSlotTable::DualSlotTable(std::size_t n_core, std::span<LruEntry> dynamic) noexcept
    : core_(n_core), dynamic_(dynamic) {
    std::fill(dynamic_.begin(), dynamic_.end(), LruEntry{});
}

std::optional<Format> DualSlotTable::format(std::size_t slot) const noexcept {
    if (slot < core_) return Format::iq2_xxs;
    if (slot - core_ < dynamic_.size()) return Format::iq1_s;
    return std::nullopt;
}

std::optional<Placement> DualSlotTable::acquire(std::size_t expert) noexcept {
    if (expert < core_) return Placement{expert, Format::iq2_xxs, true, std::nullopt};
    if (dynamic_.empty()) return std::nullopt;

    std::size_t selected = 0;
    for (std::size_t j = 0; j < dynamic_.size(); ++j) {
        const auto& entry = dynamic_[j];
        if (!entry.expert || entry.expert == expert) {
            selected = j;
            break;
        }
        if (entry.rank > dynamic_[selected].rank) selected = j;
    }
    if (selected > (std::numeric_limits<std::size_t>::max)() - core_) return std::nullopt;
    auto& entry = dynamic_[selected];
    const bool hit = entry.expert == expert;
    const auto previous = entry.expert;
    // Move to the front without a monotonically increasing timestamp.
    const auto old_rank = previous ? entry.rank : dynamic_.size();
    for (auto& other : dynamic_) {
        if (other.expert && other.rank < old_rank) ++other.rank;
    }
    entry = {expert, 0};
    return Placement{core_ + selected, Format::iq1_s, hit, hit ? std::nullopt : previous};
}

bool Plan::valid() const noexcept {
    if (!shape.valid()) return false;
    const auto blocks = shape.matrix_blocks();
    for (int t = 0; t < shape.m; ++t) {
        const auto& e = experts[t];
        if (!e.w13 || !e.w2 || e.w13_blocks < 2 * blocks || e.w2_blocks < blocks ||
            (e.format != Format::iq2_xxs && e.format != Format::iq1_s)) return false;
    }
    return true;
}

std::optional<Plan> make_plan(Shape shape, const DualSlotTable& table,
                              std::span<const ExpertView> slots,
                              std::span<const std::size_t> routes) noexcept {
    if (!shape.valid() || routes.size() != std::size_t(shape.m)) return std::nullopt;
    Plan plan{shape, {}};
    for (std::size_t t = 0; t < routes.size(); ++t) {
        const auto slot = routes[t];
        if (slot >= slots.size() || table.format(slot) != slots[slot].format) return std::nullopt;
        plan.experts[t] = slots[slot];
    }
    if (!plan.valid()) return std::nullopt;
    return plan;
}

} // namespace fused_swiglu
