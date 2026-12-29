#pragma once

#include "record.hpp"

#include <array>
#include <cstddef>
#include <optional>
#include <span>
#include <string_view>

namespace nvme_telemetry {

inline constexpr std::array<std::string_view, 5> stage_names{
    "queue_wait", "ttfb_io", "io_tail", "h2d_stage", "end_to_end"
};
using StageDeltas = std::array<std::uint64_t, stage_names.size()>;

[[nodiscard]] constexpr std::optional<StageDeltas> stage_deltas(const IoRequestRecord& r) noexcept {
    if (!r.succeeded()) {
        return std::nullopt;
    }
    return StageDeltas{
        r.submit_ns - r.enqueue_ns,
        r.first_subblock_done_ns - r.submit_ns,
        r.last_subblock_done_ns - r.first_subblock_done_ns,
        r.h2d_ready_ns - r.last_subblock_done_ns,
        r.h2d_ready_ns - r.enqueue_ns
    };
}

struct LatencyStats {
    std::uint64_t p50_ns{};
    std::uint64_t p90_ns{};
    std::uint64_t p99_ns{};
    std::uint64_t p999_ns{};
    double mean_ns{};

    bool operator==(const LatencyStats&) const = default;
};

namespace detail {
struct DurationSum {
    std::uint64_t low{};
    std::uint64_t high{};
    void add(std::uint64_t value) noexcept;
    [[nodiscard]] double value() const noexcept;
};
} // namespace detail

// Single-writer histogram. Each power-of-two range from 256 ns up
// has 128 equal-width buckets. Returned percentiles use upper bounds.
class LatencyHistogram {
public:
    void add(std::uint64_t ns) noexcept;
    [[nodiscard]] std::uint64_t count() const noexcept { return count_; }
    [[nodiscard]] std::uint64_t percentile(unsigned per_mille) const;
    [[nodiscard]] LatencyStats stats() const;

private:
    std::array<std::uint64_t, 256 + 56 * 128> buckets_{};
    std::uint64_t count_{};
    std::uint64_t maximum_{};
    detail::DurationSum sum_{};
};

struct Summary {
    std::uint64_t accepted{};
    std::uint64_t excluded{};
    std::uint64_t total_bytes{};
    std::uint64_t span_ns{};
    std::uint64_t busy_ns{};
    double effective_gbps{};
    double overlap_efficiency{};
    std::array<LatencyStats, stage_names.size()> stages{};

    bool operator==(const Summary&) const = default;
};

// Exact nearest ranks over complete, successful, time-ordered requests.
[[nodiscard]] Summary analyze(std::span<const IoRequestRecord> records);

} // namespace nvme_telemetry
