#pragma once

#include <cstdint>

namespace vision_plan {

inline constexpr std::uint32_t max_ceiling_mib = 24u * 1024u;

struct StaticMemory {
    std::uint32_t non_expert_weights_mib{};
    std::uint32_t static_expert_core_mib{};
    std::uint32_t runtime_scratch_mib{};
    std::uint32_t driver_headroom_mib{};

    [[nodiscard]] constexpr std::uint64_t total_mib() const noexcept {
        return std::uint64_t{non_expert_weights_mib} + static_expert_core_mib
               + runtime_scratch_mib + driver_headroom_mib;
    }
};

struct VisionPeak {
    std::uint32_t weights_mib{};
    std::uint32_t activations_mib{};

    [[nodiscard]] constexpr std::uint64_t total_mib() const noexcept {
        return std::uint64_t{weights_mib} + activations_mib;
    }
};

struct Residency {
    std::uint32_t kv_pages{};
    std::uint32_t dyn_slots{};

    constexpr bool operator==(const Residency&) const noexcept = default;
};

struct Config {
    StaticMemory fixed{};
    // Even the largest valid single allocation fits in 16 bits. Products
    // with arbitrary 32-bit counts and their sum fit comfortably in 64.
    std::uint16_t kv_page_mib{};
    std::uint16_t dyn_slot_mib{};
    std::uint32_t min_active_kv_pages{};
    std::uint32_t min_dyn_slots{};
    std::uint32_t hard_ceiling_mib{max_ceiling_mib};
    std::uint32_t regrow_delay_turns{1};

    [[nodiscard]] constexpr std::uint64_t resident_mib(Residency r) const noexcept {
        return fixed.total_mib() + std::uint64_t{r.kv_pages} * kv_page_mib
               + std::uint64_t{r.dyn_slots} * dyn_slot_mib;
    }
};

enum class Error {
    None,
    InvalidCeiling,
    InvalidUnitSize,
    StaticOverBudget,
    FloorsOverBudget,
    BelowFloor,
    TextOverBudget,
    VisionOverBudget,
    InvalidTransition
};

struct Diagnostic {
    Error code{};
    std::uint64_t shortfall_mib{};

    [[nodiscard]] constexpr bool ok() const noexcept { return code == Error::None; }
};

struct EvictionPlan {
    Diagnostic status{};
    std::uint32_t kv_pages_to_offload{};
    std::uint32_t dyn_slots_to_shrink{};
    std::uint32_t needed_mib{};
    std::uint32_t freed_mib{};
};

// Check text residency and, optionally, whether a peak can fit at both floors.
[[nodiscard]] Diagnostic validate(const Config& config, Residency text,
                                  VisionPeak peak = {}) noexcept;

// Minimize (MiB released, KV pages offloaded), in that order.
[[nodiscard]] EvictionPlan solve_eviction(const Config& config, Residency resident,
                                          VisionPeak peak) noexcept;

} // namespace vision_plan
