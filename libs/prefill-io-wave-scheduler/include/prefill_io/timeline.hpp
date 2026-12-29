#pragma once

#include "prefill_io/wave_scheduler.hpp"

namespace prefill_io {

// Read bandwidth is per outstanding request. One copy engine and one
// compute engine can run concurrently with those requests.
struct Timing {
    std::uint32_t compute_ns_per_token{};
    std::uint32_t read_bytes_per_us{};
    std::uint32_t h2d_bytes_per_us{};
    std::uint32_t read_latency_ns{};
    std::uint32_t h2d_latency_ns{};
};

enum class Policy {
    Sequential, // expert ID order, no overlap
    IdPrefetch, // expert ID order, same overlap and limits as Waves
    Waves       // residency and compute density order
};

// Intervals are half-open. Unused stages and inactive experts have zeroes.
struct ExpertTimes {
    std::uint64_t read_start_ns{}, read_end_ns{};
    std::uint64_t h2d_start_ns{}, h2d_end_ns{};
    std::uint64_t compute_start_ns{}, compute_end_ns{};

    bool operator==(const ExpertTimes&) const = default;
};

struct Metrics {
    std::uint64_t makespan_ns{};
    std::uint64_t gpu_busy_ns{};
    std::uint64_t peak_staging_bytes{};
    std::size_t peak_qd{};

    [[nodiscard]] double makespan_ms() const noexcept {
        return static_cast<double>(makespan_ns) / 1'000'000.0;
    }
    [[nodiscard]] double gpu_idle_percent() const noexcept {
        return makespan_ns == 0 ? 0.0 :
            100.0 * static_cast<double>(makespan_ns - gpu_busy_ns) /
                static_cast<double>(makespan_ns);
    }
    bool operator==(const Metrics&) const = default;
};

class TimelineEvaluator {
public:
    explicit TimelineEvaluator(std::size_t max_experts);
    TimelineEvaluator(const TimelineEvaluator&) = delete;
    TimelineEvaluator& operator=(const TimelineEvaluator&) = delete;

    [[nodiscard]] Status evaluate(const WaveScheduler& plan, Timing timing,
                                  Policy policy) noexcept;
    [[nodiscard]] Metrics metrics() const noexcept { return metrics_; }
    // Indexed by original expert ID. Empty on failure.
    [[nodiscard]] std::span<const ExpertTimes> timeline() const noexcept {
        return {times_.data(), layer_size_};
    }

private:
    std::vector<ExpertTimes> times_;
    std::vector<std::uint64_t> read_ends_;
    std::vector<std::size_t> staged_ids_;
    std::size_t layer_size_{};
    Metrics metrics_{};
};

} // namespace prefill_io
