#pragma once

#include "wddm/budget.hpp"

#include <cstdint>

namespace wddm {

enum class PressureState : std::uint8_t {
    Green,
    YellowTrim,
    RedEmergency,
    RegrowCooldown
};

struct Residency {
    std::uint32_t dyn_slots{};
    std::uint32_t kv_pages{};
    bool spec_draft{};

    constexpr bool operator==(const Residency&) const = default;
};

struct GuardConfig {
    std::uint64_t min_headroom_bytes{800 * MiB};
    std::uint64_t regrow_above_bytes{1400 * MiB};
    std::uint32_t cooldown_epochs{3};

    std::uint64_t dyn_slot_bytes{64 * MiB};
    std::uint64_t kv_page_bytes{2 * MiB};
    std::uint64_t spec_draft_bytes{256 * MiB};
    std::uint32_t min_dyn_slots{1};
    std::uint32_t min_kv_pages{1};

    // Returns UINT64_MAX for footprints too large to represent.
    [[nodiscard]] std::uint64_t resident_bytes(Residency current) const noexcept;
};

struct Actions {
    std::uint32_t evict_dyn_expert_slots{};
    std::uint32_t offload_kv_pages{};
    bool disable_spec_draft{};
    std::uint32_t restore_dyn_expert_slots{};
    std::uint32_t reload_kv_pages{};
    bool enable_spec_draft{};

    // Project a successful application to the exact input of step().
    [[nodiscard]] constexpr Residency project(Residency current) const noexcept {
        return {current.dyn_slots - evict_dyn_expert_slots + restore_dyn_expert_slots,
                current.kv_pages - offload_kv_pages + reload_kv_pages,
                enable_spec_draft || (current.spec_draft && !disable_spec_draft)};
    }

    constexpr bool operator==(const Actions&) const = default;
};

struct Decision {
    PressureState state;
    Actions actions;
    // True only if the modeled releases cover spill, reserve and pending bytes.
    bool can_proceed;
};

class WddmPressureGuard {
public:
    // Throws std::invalid_argument for unordered thresholds or zero byte sizes.
    explicit WddmPressureGuard(GuardConfig config = {});

    [[nodiscard]] PressureState state() const noexcept { return state_; }

    // One successful budget query per epoch. The budget includes current
    // residency and excludes pending_bytes. Target only limits restoration.
    [[nodiscard]] Decision step(VramBudget budget, Residency current,
                                Residency target = {},
                                std::uint64_t pending_bytes = 0) noexcept;

private:
    GuardConfig config_;
    PressureState state_{PressureState::Green};
    std::uint32_t quiet_epochs_{};
};

} // namespace wddm
