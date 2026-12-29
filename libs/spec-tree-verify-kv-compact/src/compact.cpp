#include "spec_tree_kv/spec_tree_kv.hpp"

#include <algorithm>
#include <cstring>
#include <limits>

namespace spec_tree_kv {

class Planner {
public:
    static Status build(std::size_t prefix_slots, std::span<const Slot> draft,
                        std::span<const NodeId> accepted,
                        std::span<const std::uint8_t> occupied,
                        CompactionPlan& out) noexcept {
        if (draft.size() > max_nodes || accepted.size() > max_depth ||
            prefix_slots > occupied.size() || accepted.size() > occupied.size() - prefix_slots ||
            (!occupied.empty() && occupied.size() - 1 > std::numeric_limits<Slot>::max())) {
            return Status::invalid_shape;
        }

        CompactionPlan plan;
        plan.prefix_ = prefix_slots;
        plan.committed_ = prefix_slots + accepted.size();
        plan.required_ = plan.committed_;
        for (std::size_t i = 0; i < draft.size(); ++i) {
            const Slot slot = draft[i];
            const auto earlier = draft.first(i);
            if (slot < prefix_slots || slot >= occupied.size() || !occupied[slot] ||
                std::find(earlier.begin(), earlier.end(), slot) != earlier.end()) {
                return Status::invalid_slot;
            }
            plan.required_ = std::max(plan.required_, static_cast<std::size_t>(slot) + 1);
            // Release by final location, even if this slot was an accepted source.
            if (slot >= plan.committed_) {
                plan.released_[plan.release_count_++] = slot;
            }
        }

        std::array<Move, max_depth> pending{};
        Mask seen = 0;
        for (std::size_t i = 0; i < accepted.size(); ++i) {
            const NodeId id = accepted[i];
            if (id >= draft.size() || (seen & (1u << id))) {
                return Status::invalid_path;
            }
            seen |= static_cast<Mask>(1u << id);
            const auto dst = static_cast<Slot>(prefix_slots + i);
            if (occupied[dst] && std::find(draft.begin(), draft.end(), dst) == draft.end()) {
                return Status::occupied_destination;
            }
            pending[i] = {draft[id], dst, false};
        }
        schedule(plan, std::span{pending}.first(accepted.size()));
        out = plan;
        return Status::ok;
    }

private:
    static void schedule(CompactionPlan& plan, std::span<Move> pending) noexcept {
        // Unique sources and destinations form disjoint chains and cycles.
        // Drain chains from their free end before doing any swaps.
        while (!pending.empty()) {
            std::size_t i = 0;
            for (; i < pending.size(); ++i) {
                const auto dst = pending[i].destination;
                if (pending[i].source == dst ||
                    std::none_of(pending.begin(), pending.end(),
                                 [dst](Move m) { return m.source == dst; })) {
                    break;
                }
            }
            if (i == pending.size()) {
                // Every destination is still live. A swap resolves one edge
                // and relocates the source needed by its predecessor.
                i = 0;
                pending[i].swap = true;
                for (auto& m : pending) {
                    if (m.source == pending[i].destination) {
                        m.source = pending[i].source;
                        break;
                    }
                }
            }
            if (pending[i].source != pending[i].destination) {
                plan.moves_[plan.move_count_++] = pending[i];
            }
            pending[i] = pending.back();
            pending = pending.first(pending.size() - 1);
        }
    }
};

Status plan_compaction(std::size_t prefix_slots, std::span<const Slot> draft,
                       std::span<const NodeId> accepted,
                       std::span<const std::uint8_t> occupied,
                       CompactionPlan& result) noexcept {
    return Planner::build(prefix_slots, draft, accepted, occupied, result);
}

Status compact_kv_slots(std::span<std::byte> pool, std::size_t slot_bytes,
                        const CompactionPlan& plan) noexcept {
    if (!plan.fits(pool.size(), slot_bytes)) {
        return Status::invalid_pool;
    }
    for (std::size_t i = 0; i < plan.move_count(); ++i) {
        const auto& move = plan.move(i);
        auto* src = pool.data() + move.source * slot_bytes;
        auto* dst = pool.data() + move.destination * slot_bytes;
        if (move.swap) {
            std::swap_ranges(src, src + slot_bytes, dst);
        } else {
            std::memcpy(dst, src, slot_bytes);
        }
    }
    return Status::ok;
}

Status commit_slots(std::span<std::uint8_t> occupied, const CompactionPlan& plan) noexcept {
    if (occupied.size() < plan.required_slots()) {
        return Status::invalid_pool;
    }
    for (std::size_t slot = plan.old_prefix(); slot < plan.new_prefix(); ++slot) {
        occupied[slot] = 1;
    }
    for (std::size_t i = 0; i < plan.release_count(); ++i) {
        occupied[plan.released(i)] = 0;
    }
    return Status::ok;
}

} // namespace spec_tree_kv
