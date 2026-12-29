#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

namespace hot_lfu {

inline constexpr int miss = -1;

struct Config {
    int experts = 0;
    int slots = 0;
    int ghost_capacity = 0;
    std::uint64_t aging_interval = 1024;  // Expert probes per period, zero disables aging.
};

struct Slot {
    int expert = miss;
    unsigned frequency = 0;
    std::uint64_t last_use = 0;
    bool pinned = false;
};

struct Candidate {
    int expert;
    unsigned frequency;
    std::uint64_t last_use;
};

struct Placement {
    int slot = miss;
    int evicted = miss;

    explicit operator bool() const noexcept { return slot != miss; }
};

struct Telemetry {
    std::uint64_t gpu_hits = 0;
    std::uint64_t cpu_misses = 0;
    std::uint64_t promotions = 0;
    std::uint64_t ghost_rejections = 0;
    std::uint64_t evictions = 0;

    [[nodiscard]] double hit_rate() const noexcept {
        const auto total = gpu_hits + cpu_misses;
        return total ? static_cast<double>(gpu_hits) / static_cast<double>(total) : 0.0;
    }
};

// One layer, with synchronization and VRAM transfers owned by the caller.
class Cache {
public:
    explicit Cache(Config config);
    ~Cache();
    Cache(const Cache&) = delete;
    Cache& operator=(const Cache&) = delete;
    Cache(Cache&&) noexcept;
    Cache& operator=(Cache&&) noexcept;

    // Fill a free slot with score one. Duplicate and full seeds return miss.
    // Pinned slots remain locked for the life of the layer.
    [[nodiscard]] int seed(int expert, bool pinned = false);

    // Write one slot per request without changing residency. Return the number
    // of distinct candidates written, strongest first, newest first on ties.
    // The two int spans can be disjoint or identical. Candidates may be empty.
    std::size_t probe_batch(std::span<const int> expert_ids,
                            std::span<int> out_slots,
                            std::span<Candidate> out_promo_candidates);

    // Recheck admission against the current victim. A failed placement has
    // slot == miss and changes neither mappings nor counters.
    [[nodiscard]] Placement promote(int expert);

    [[nodiscard]] int slot_of(int expert) const;
    [[nodiscard]] Slot slot(int index) const;
    [[nodiscard]] unsigned ghost_frequency(int expert) const;
    [[nodiscard]] int resident_count() const noexcept;
    [[nodiscard]] int ghost_count() const noexcept;

    // The next free slot, otherwise the oldest minimum-frequency unlocked
    // slot, or miss when every slot is locked.
    [[nodiscard]] int victim_slot() const noexcept;
    [[nodiscard]] Telemetry telemetry() const noexcept;

    // Full structural audit for tests and diagnostics.
    [[nodiscard]] bool check_invariants() const noexcept;

private:
    struct State;
    std::unique_ptr<State> state_;
};

}  // namespace hot_lfu
