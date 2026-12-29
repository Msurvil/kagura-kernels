#include "spec_sim/model.hpp"
#include "detail.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace spec_sim {

Tree::Tree(std::span<const unsigned> children) {
    if (children.size() > max_depth) {
        throw std::invalid_argument("tree exceeds eight draft levels");
    }
    for (const auto count : children) {
        if (count == 0 || count > (std::numeric_limits<unsigned>::max() - positions_) / width_) {
            throw std::invalid_argument("zero fanout or tree position overflow");
        }
        children_[depth_++] = count;
        width_ *= count;
        positions_ += width_;
    }
}

std::vector<Tree> enumerate_trees(TreeLimits limits) {
    if (limits.depth > max_depth || !limits.children || !limits.width || !limits.positions) {
        throw std::invalid_argument("invalid tree limits");
    }
    std::array<unsigned, max_depth> path{};
    std::vector<Tree> grid;
    const auto visit = [&](auto& self, unsigned level, unsigned width, unsigned positions) -> void {
        if (level == limits.depth) {
            return;
        }
        const unsigned available = std::min(limits.width, limits.positions - positions);
        const unsigned last = std::min(limits.children, available / width);
        for (unsigned b = 1; b <= last; ++b) {
            path[level] = b;
            grid.emplace_back(std::span<const unsigned>(path.data(), level + 1));
            self(self, level + 1, width * b, positions + width * b);
        }
    };
    visit(visit, 0, 1, 1);
    return grid;
}

namespace {

Allocation fill_target(const Memory& memory, std::uint64_t occupied, std::size_t draft_slots) {
    const auto slots = std::min(memory.max_target_slots,
                                (memory.ceiling_bytes - occupied) / memory.target_slot_bytes);
    return {draft_slots, slots, 0, occupied + slots * memory.target_slot_bytes};
}

bool valid_cost(double us) {
    return std::isfinite(us) && us >= 0.0;
}

double success(double alpha, unsigned count) {
    if (count <= 8) {
        // Each additional sibling gets a chance on the remaining failure mass.
        double combined = alpha;
        for (unsigned i = 1; i < count; ++i) {
            combined += (1.0 - combined) * alpha;
        }
        return combined;
    }
    if (alpha == 0.0 || alpha == 1.0) {
        return alpha;
    }
    // Preserve very low probabilities even when 1 - alpha would round to 1.
    return -std::expm1(static_cast<double>(count) * std::log1p(-alpha));
}

} // namespace

Model::Model(Hardware hardware, Acceptance acceptance)
    : hardware_(hardware), acceptance_(acceptance) {
    const auto& m = hardware.memory;
    if (!m.target_slot_bytes || !m.draft_slot_bytes || m.fixed_bytes > m.ceiling_bytes) {
        throw std::invalid_argument("invalid slot sizes or fixed memory exceeds ceiling");
    }
    target_only_ = fill_target(m, m.fixed_bytes, 0);
    if (target_only_.target_slots < m.min_target_slots) {
        throw std::invalid_argument("target minimum does not fit");
    }
    if (hardware.verify.empty()) {
        throw std::invalid_argument("missing target latency");
    }
    for (const auto& v : hardware.verify) {
        if (!valid_cost(v.base_us) || v.base_us == 0.0 ||
            !std::isfinite(1e6 / v.base_us) || !valid_cost(v.per_lost_target_slot_us)) {
            throw std::invalid_argument("invalid target latency");
        }
    }
    for (const auto& d : hardware.draft) {
        if (!valid_cost(d.step_us) || !valid_cost(d.extra_node_us)) {
            throw std::invalid_argument("invalid draft latency");
        }
    }
    for (double alpha : acceptance) {
        if (!(alpha >= 0.0 && alpha <= 1.0)) {
            throw std::invalid_argument("acceptance outside [0, 1]");
        }
    }
}

Plan Model::baseline() const noexcept {
    const double us = hardware_.verify.front().base_us;
    return {Tree{}, target_only_, 1.0, 0.0, us, 1e6 / us};
}

std::optional<Allocation> Model::allocate(std::size_t draft_slots) const noexcept {
    const auto& m = hardware_.memory;
    if (draft_slots >= hardware_.draft.size() ||
        m.draft_base_bytes > m.ceiling_bytes - m.fixed_bytes) {
        return std::nullopt;
    }
    const auto base = m.fixed_bytes + m.draft_base_bytes;
    if (draft_slots > (m.ceiling_bytes - base) / m.draft_slot_bytes) {
        return std::nullopt;
    }
    auto allocation = fill_target(m, base + draft_slots * m.draft_slot_bytes, draft_slots);
    if (allocation.target_slots < m.min_target_slots) {
        return std::nullopt;
    }
    allocation.lost_target_slots = target_only_.target_slots - allocation.target_slots;
    return allocation;
}

std::optional<detail::Prepared> detail::prepare(const Model& model, const Tree& tree) {
    const auto& hw = model.hardware();
    const unsigned index = hw.axis == VerifyAxis::positions ? tree.positions() : tree.width();
    if (index > hw.verify.size()) {
        return std::nullopt;
    }

    double prefix = 1.0;
    double expected = 1.0;
    std::size_t level = 0;
    for (unsigned count : tree.children()) {
        prefix *= success(model.acceptance()[level++], count);
        expected += prefix;
    }
    return Prepared{expected, hw.verify[index - 1]};
}

Plan detail::score(const Model& model, const Tree& tree, Prepared prepared, Allocation allocation) {
    const auto d = model.hardware().draft[allocation.draft_slots];
    const double draft_us = draft_time(tree, d);
    const double verify_us = prepared.verify.base_us +
        static_cast<double>(allocation.lost_target_slots) * prepared.verify.per_lost_target_slot_us;
    const double rate = 1e6 * prepared.expected_tokens / (draft_us + verify_us);
    if (!std::isfinite(rate) || rate <= 0.0) {
        throw std::overflow_error("unrepresentable cycle time or throughput");
    }
    return {tree, allocation, prepared.expected_tokens, draft_us, verify_us, rate};
}

std::optional<Plan> Model::evaluate(const Tree& tree, std::size_t draft_slots) const {
    if (tree.depth() == 0) {
        if (draft_slots != 0) {
            return std::nullopt;
        }
        return baseline();
    }
    const auto allocation = allocate(draft_slots);
    const auto prepared = detail::prepare(*this, tree);
    if (!allocation || !prepared) {
        return std::nullopt;
    }
    return detail::score(*this, tree, *prepared, *allocation);
}

} // namespace spec_sim
