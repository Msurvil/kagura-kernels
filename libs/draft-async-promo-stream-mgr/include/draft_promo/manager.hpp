#pragma once

#include "draft_promo/stream_event_backend.hpp"

#include <cstddef>
#include <optional>
#include <vector>

namespace draft_promo {

struct Config {
    std::uint32_t layers{1};
    std::uint32_t slots_per_layer{1};
    std::uint32_t max_promos_per_round{1}; // Per layer.
    std::uint64_t min_residency_rounds{1};
    std::uint32_t max_reads_per_slot{8};
};

enum class SlotState { Empty, Promoting, Ready, Reading, EvictPending };

struct SlotInfo {
    SlotState state{SlotState::Empty};
    std::uint32_t expert{};
    std::uint32_t readers{};
    std::uint64_t ready_round{};
};

enum class Status {
    Submitted, AlreadyPresent, NotFound, NotReady, EvictPending, Evicted,
    BudgetExhausted, CoolingDown, Busy, ReadLimit, BackendRejected,
    InvalidLayer, InvalidWork
};

struct Result {
    static constexpr std::uint32_t no_slot = UINT32_MAX;
    Status status;
    std::uint32_t slot{no_slot};
    Fence fence{}; // Valid only for Submitted.
};

// The scheduling thread owns this object. Workers only see copied Jobs.
// The backend and storage used by callbacks must outlive outstanding work.
class PromotionManager {
public:
    PromotionManager(StreamEventBackend& backend, Config config);
    ~PromotionManager();
    PromotionManager(const PromotionManager&) = delete;
    PromotionManager& operator=(const PromotionManager&) = delete;

    // The first round is zero. Only strictly increasing epochs replenish budgets.
    [[nodiscard]] bool begin_round(std::uint64_t epoch) noexcept;
    [[nodiscard]] std::uint64_t round() const noexcept { return round_; }
    [[nodiscard]] std::optional<std::uint32_t> promotions_used(std::uint32_t layer) const noexcept;

    [[nodiscard]] Result try_promote(std::uint32_t layer, std::uint32_t expert, Work copy) noexcept;
    [[nodiscard]] Result try_read(std::uint32_t layer, std::uint32_t expert, Work compute) noexcept;
    [[nodiscard]] Status evict(std::uint32_t layer, std::uint32_t expert) noexcept;

    // Observe completed work. Individual operations also refresh relevant slots.
    void poll() noexcept;
    [[nodiscard]] std::optional<SlotInfo> inspect(std::uint32_t layer, std::uint32_t slot) noexcept;
    void flush_and_drain() noexcept;

private:
    struct Slot {
        SlotInfo info;
        std::uint64_t transfer{};
        std::uint32_t head{};
    };

    void refresh(std::size_t index) noexcept;
    [[nodiscard]] std::size_t base(std::uint32_t layer) const noexcept;
    [[nodiscard]] std::uint32_t find(std::uint32_t layer, std::uint32_t expert) noexcept;
    [[nodiscard]] bool eligible(const SlotInfo& info) const noexcept;

    StreamEventBackend& backend_;
    Config config_;
    std::vector<Slot> slots_;
    std::vector<std::uint64_t> reads_; // One fixed ring of compute sequences per slot.
    std::vector<std::uint32_t> used_;
    std::uint64_t round_{};
    Fence last_transfer_{};
    Fence last_compute_{};
};

} // namespace draft_promo
