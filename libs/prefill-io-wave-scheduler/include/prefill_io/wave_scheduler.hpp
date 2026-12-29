#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace prefill_io {

struct Expert {
    std::uint32_t tok_cnt{};
    std::uint64_t bytes{};
    bool in_vram{};
    bool in_ram{};
};

enum class Residency { VramResident, RamResident, StorageCold };

[[nodiscard]] constexpr Residency classify(const Expert& expert) noexcept {
    if (expert.in_vram) {
        return Residency::VramResident;
    }
    return expert.in_ram ? Residency::RamResident : Residency::StorageCold;
}

struct Limits {
    std::uint64_t max_staging_bytes{};
    std::size_t max_qd{};
};

enum class Status {
    Ok,
    NoPlan,
    CapacityExceeded,
    EmptyFootprint,
    NoReadSlots,
    StagingTooSmall,
    InvalidTiming,
    TimeOverflow
};

// A slice of cold_order(). Start submitting it after the given prefix of
// cold H2D copies has completed. Each submission also needs a free read slot.
struct ReadWave {
    std::size_t first{};
    std::size_t count{};
    std::size_t after_copies{};
    std::uint64_t bytes{};
};

class WaveScheduler {
public:
    explicit WaveScheduler(std::size_t max_experts);
    WaveScheduler(const WaveScheduler&) = delete;
    WaveScheduler& operator=(const WaveScheduler&) = delete;

    // The index in layer is the expert ID. A successful plan owns a snapshot
    // of the layer. All views expire on the next call, including on failure.
    [[nodiscard]] Status plan(std::span<const Expert> layer, Limits limits) noexcept;

    [[nodiscard]] Status status() const noexcept { return status_; }
    [[nodiscard]] Limits limits() const noexcept { return limits_; }
    [[nodiscard]] std::span<const Expert> experts() const noexcept {
        return {experts_.data(), layer_size_};
    }
    [[nodiscard]] std::span<const std::size_t> compute_order() const noexcept {
        return {order_.data(), active_};
    }
    [[nodiscard]] std::span<const std::size_t> vram_order() const noexcept {
        return compute_order().first(vram_count_);
    }
    [[nodiscard]] std::span<const std::size_t> ram_order() const noexcept {
        return compute_order().subspan(vram_count_, cold_begin_ - vram_count_);
    }
    [[nodiscard]] std::span<const std::size_t> cold_order() const noexcept {
        return compute_order().subspan(cold_begin_);
    }
    [[nodiscard]] std::span<const ReadWave> waves() const noexcept {
        return {waves_.data(), wave_count_};
    }

private:
    std::vector<Expert> experts_;
    std::vector<std::size_t> order_;
    std::vector<ReadWave> waves_;
    Limits limits_{};
    Status status_{Status::NoPlan};
    std::size_t layer_size_{};
    std::size_t active_{};
    std::size_t vram_count_{};
    std::size_t cold_begin_{};
    std::size_t wave_count_{};
};

} // namespace prefill_io
