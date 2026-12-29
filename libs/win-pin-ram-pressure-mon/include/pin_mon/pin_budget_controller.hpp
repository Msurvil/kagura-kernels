#pragma once

#include "pin_mon/host_ram_sampler.hpp"

#include <atomic>
#include <cstdint>
#include <optional>

namespace pin_mon {

inline constexpr std::uint64_t GiB = 1ULL << 30;

enum class Tier { PinnedLocked, PageableTier25, ColdStorage };

// Enter a lower tier at or below its free-byte threshold. Leave at or above exit.
struct PinBudgetConfig {
    std::uint64_t pin_cap_bytes = 64 * GiB;
    std::uint64_t safety_reserve = 12 * GiB;
    std::uint64_t soft_enter = 20 * GiB;
    std::uint64_t soft_exit = 24 * GiB;
    std::uint64_t hard_enter = 12 * GiB;
    std::uint64_t hard_exit = 16 * GiB;
};

struct PinSnapshot {
    std::optional<HostRamSample> telemetry;
    Tier tier = Tier::ColdStorage;
    std::uint64_t max_pin_bytes{};
    std::uint64_t current_pinned{};
    std::uint64_t peak_pinned{};
    std::uint64_t rejected_attempts{};
    std::uint64_t downgraded_bytes{};

    // Destination for rejected pins and for active pins above the current target.
    [[nodiscard]] Tier fallback_tier() const noexcept {
        return tier == Tier::ColdStorage ? Tier::ColdStorage : Tier::PageableTier25;
    }

    [[nodiscard]] std::uint64_t bytes_to_downgrade() const noexcept {
        const auto target = tier == Tier::PinnedLocked ? max_pin_bytes : 0;
        return current_pinned > target ? current_pinned - target : 0;
    }
};

class PinBudgetController {
public:
    // Starts closed. Throws std::invalid_argument for unordered watermarks.
    explicit PinBudgetController(PinBudgetConfig config = {});

    // Use one sampling loop. OS reads run outside the accounting critical section.
    template<class Sampler>
    PinSnapshot poll(Sampler& sampler) {
        return update(sampler.sample(snapshot().current_pinned));
    }

    PinSnapshot update(std::optional<HostRamSample> sample) noexcept;
    [[nodiscard]] PinSnapshot snapshot() const noexcept;

    // Reserve before locking. Release after unlocking or on a failed lock.
    [[nodiscard]] bool try_reserve_pin(std::uint64_t bytes) noexcept;
    [[nodiscard]] bool release_pin(std::uint64_t bytes) noexcept;

private:
    const PinBudgetConfig config_;
    mutable std::atomic_flag busy_ = ATOMIC_FLAG_INIT;
    PinSnapshot state_{};
};

} // namespace pin_mon
