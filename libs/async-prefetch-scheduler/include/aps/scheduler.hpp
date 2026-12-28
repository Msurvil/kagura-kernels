// SPDX-License-Identifier: MIT
#pragma once

#include "aps/types.hpp"

#include <vector>

namespace aps {

class ResidentSet {
public:
    explicit ResidentSet(Shape shape);
    Shape shape() const noexcept { return shape_; }
    bool contains(Key key) const;
    void set(Key key, bool resident = true);
    Expert count(Layer layer) const;

private:
    std::size_t index(Key key) const;
    Shape shape_;
    std::vector<std::uint8_t> present_;
    std::vector<Expert> counts_;
};

// The generation distinguishes reuse of a physical slot, even for the same key.
struct Ticket {
    Key key;
    std::size_t slot;
    std::uint64_t generation;

    bool operator==(const Ticket&) const = default;
};

struct Resolution {
    std::span<const Ticket> pinned;     // required, possibly still transferring
    std::span<const Ticket> cancelled;  // unused or now resident
    Route demand;                       // missing IDs without a prefetch
};

struct SlotCounts {
    std::size_t free{};
    std::size_t in_flight{};
    std::size_t ready{};
    std::size_t pinned{}; // includes pins waiting for completion
};

// Single-owner state machine. Serialize completion callbacks with layer operations.
class PrefetchScheduler {
public:
    PrefetchScheduler(Shape shape, std::size_t prefetch_budget_slots);
    PrefetchScheduler(const PrefetchScheduler&) = delete;
    PrefetchScheduler& operator=(const PrefetchScheduler&) = delete;
    PrefetchScheduler(PrefetchScheduler&&) noexcept = default;
    PrefetchScheduler& operator=(PrefetchScheduler&&) noexcept = default;

    // Start at layer zero and visit every layer in order. The returned views
    // remain valid until the next begin_layer. Quiesce cancelled writes before reuse.
    Resolution begin_layer(Layer layer, Route actual, const ResidentSet& resident);

    // Rank order wins. Repeated calls only issue new work up to the bank budget.
    // The returned view remains valid until the next call to plan.
    std::span<const Ticket> plan(Route ranked, const ResidentSet& resident);
    bool complete(const Ticket& ticket) noexcept;
    bool ready(const Ticket& ticket) const noexcept;
    void end_layer();

    SlotCounts counts() const noexcept;
    std::size_t capacity() const noexcept { return slots_.size(); }

private:
    struct Slot {
        Ticket ticket{};
        bool occupied{};
        bool ready{};
        bool pinned{};
    };
    void check_cache(const ResidentSet& resident) const;

    Shape shape_;
    std::size_t budget_;
    Layer layer_{};
    bool active_{};
    std::size_t read_base_{};
    std::size_t written_{};
    std::vector<Slot> slots_;
    std::vector<Ticket> pinned_, cancelled_, issued_;
    std::vector<Expert> demand_;
};

} // namespace aps
