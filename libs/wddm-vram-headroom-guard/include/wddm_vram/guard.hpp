#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

namespace wddm_vram {

using MiB = std::uint32_t;
inline constexpr std::uint64_t bytes_per_mib = 1ULL << 20;

struct Config {
    MiB capacity_mib = 24 * 1024;
    MiB reserve_headroom_mib = 1024;
    MiB moe_slot_mib = 128;
    MiB min_moe_mib = 0;
    MiB kv_block_mib = 16;
    MiB min_kv_mib = 0;
    MiB regrow_hysteresis_mib = 256;
    MiB regrow_step_mib = 128;
    std::uint32_t stable_samples = 4;
};

struct Reservations {
    MiB weights_mib = 0;
    MiB kv_mib = 0;
    MiB moe_mib = 0;
    MiB scratch_mib = 0;
    MiB graph_mib = 0;

    [[nodiscard]] constexpr std::uint64_t total_mib() const noexcept {
        return std::uint64_t{weights_mib} + kv_mib + moe_mib + scratch_mib + graph_mib;
    }
    bool operator==(const Reservations&) const = default;
};

// Credit only bytes known to be included in both CurrentUsage and the ledger.
struct Budget {
    std::uint64_t local_budget_bytes = 0;
    std::uint64_t current_usage_bytes = 0;
    std::uint64_t tracked_usage_bytes = 0;

    [[nodiscard]] static constexpr Budget from_mib(MiB local, MiB untracked = 0) noexcept {
        return {local * bytes_per_mib, untracked * bytes_per_mib, 0};
    }
};

enum class Pool { graph_cache, moe_slots, kv_tail };

struct Resize {
    Pool pool;
    MiB before_mib;
    MiB after_mib;

    [[nodiscard]] constexpr Resize reversed() const noexcept {
        return {pool, after_mib, before_mib};
    }
    bool operator==(const Resize&) const = default;
};

enum class Status {
    ready,           // Fits now. Only try_reserve books a request.
    shrink_required, // Confirm frees, refresh the budget and retry.
    blocked,         // Cannot fit even at the floors. Actions address existing pressure only.
    regrown,         // poll booked one increase before returning.
    invalid          // Inconsistent telemetry or unaligned request.
};

struct Decision {
    Status status = Status::invalid;
    MiB watermark_mib = 0; // Maximum tracked usage after external usage and headroom.
    MiB used_mib = 0;      // Ledger before this operation.

    // The view borrows this decision. Keep it alive throughout iteration.
    [[nodiscard]] std::span<const Resize> actions() const & noexcept {
        return {changes_.data(), count_};
    }
    std::span<const Resize> actions() const && = delete;

private:
    friend class Guard;
    std::array<Resize, 3> changes_{};
    std::size_t count_ = 0;
};

// Single owner. Serialize ledger updates and refresh the budget after every free.
class Guard {
public:
    // Import existing reservations, including those under pressure. Does not allocate.
    [[nodiscard]] static std::optional<Guard> create(Config config = {},
                                                      Reservations existing = {}) noexcept;

    [[nodiscard]] const Reservations& current() const noexcept { return current_; }
    [[nodiscard]] const Reservations& target() const noexcept { return target_; }

    // Pure preview. A proposed shrink never counts as available space.
    [[nodiscard]] Decision check(Budget budget, Reservations request = {}) const noexcept;
    // Book a whole batch only on ready. Call release to roll back a failed allocation.
    [[nodiscard]] Decision try_reserve(Budget budget, Reservations request) noexcept;
    // Sample once per control interval. On regrown the caller may allocate the delta.
    [[nodiscard]] Decision poll(Budget budget) noexcept;

    // After completing a shrink, or with the reversed resize on failed regrowth.
    [[nodiscard]] bool confirm_shrink(Resize change) noexcept;
    // Permanent release also reduces the target. Floors remain protected.
    [[nodiscard]] bool release(Reservations amount) noexcept;
    void forget_regrowth() noexcept;

private:
    Guard(Config config, Reservations existing) noexcept
        : config_(config), current_(existing), target_(existing) {}

    Config config_;
    Reservations current_;
    Reservations target_;
    std::uint32_t stable_ = 0;
    MiB smallest_step_mib_ = 0;
};

} // namespace wddm_vram
