#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace spec_tree_kv {

inline constexpr std::size_t max_nodes = 16;
inline constexpr std::size_t max_depth = 6;
using NodeId = std::uint8_t;
using Slot = std::uint32_t;

enum class Status {
    ok,
    invalid_tree,
    invalid_shape,
    invalid_distribution,
    invalid_path,
    invalid_slot,
    occupied_destination,
    invalid_pool
};

struct Move {
    Slot source;
    Slot destination;
    bool swap;
};

class Planner;

// The plan owns its short schedule and can be reused for multiple KV layers.
class CompactionPlan {
public:
    std::size_t move_count() const noexcept { return move_count_; }
    const Move& move(std::size_t i) const noexcept { return moves_[i]; }
    std::size_t release_count() const noexcept { return release_count_; }
    Slot released(std::size_t i) const noexcept { return released_[i]; }
    std::size_t old_prefix() const noexcept { return prefix_; }
    std::size_t new_prefix() const noexcept { return committed_; }
    std::size_t required_slots() const noexcept { return required_; }
    bool fits(std::size_t bytes, std::size_t slot_bytes) const noexcept {
        return slot_bytes != 0 && bytes / slot_bytes >= required_;
    }

private:
    friend class Planner;
    std::array<Move, max_depth> moves_{};
    std::array<Slot, max_nodes> released_{};
    std::size_t move_count_{};
    std::size_t release_count_{};
    std::size_t prefix_{};
    std::size_t committed_{};
    std::size_t required_{};
};

} // namespace spec_tree_kv
