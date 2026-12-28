// SPDX-License-Identifier: MIT
#pragma once

#include <gguf/index.hpp>

namespace gguf {

struct Slice {
    std::uint64_t offset{};
    std::uint64_t length{};
    static Slice from(const Tensor& t) noexcept { return {t.file_offset, t.byte_size}; }
};

struct PlanOptions {
    std::uint64_t sector_size = 4096;
    std::uint64_t max_gap_bytes = 0; // Gap between sector-aligned intervals.
    std::uint64_t max_io_bytes = 8u << 20;
    std::size_t max_queue_depth = 32;
    std::size_t max_segments = 1u << 20;
    std::size_t max_mappings = 1u << 22;
};

struct Mapping {
    std::size_t io_segment_index;
    std::uint64_t offset_within_segment;
    std::uint64_t byte_length;
};

struct Metrics {
    std::uint64_t raw_bytes{}; // Includes repeated requests.
    std::uint64_t aligned_io_bytes{};
    std::size_t io_ops{};
    double read_amplification{};
    std::size_t coalesced_gaps{}; // Positive gaps bridged by a single read.
};

namespace detail { class Planner; }

class Plan {
public:
    std::span<const Slice> segments() const noexcept { return segments_; }
    const Metrics& metrics() const noexcept { return metrics_; }
    // Pieces are consecutive in the original request's byte order.
    std::span<const Mapping> mappings(std::size_t request_index) const noexcept;
    std::size_t batch_count() const noexcept;
    std::span<const Slice> batch(std::size_t batch_index) const noexcept;

private:
    friend class detail::Planner;
    std::size_t depth_ = 1;
    Metrics metrics_{};
    std::vector<Slice> segments_;
    std::vector<std::size_t> starts_;
    std::vector<Mapping> mappings_;
};

// Offsets are absolute file positions. Empty slices produce no reads or mappings.
Result<Plan> plan(std::span<const Slice> requests, PlanOptions options = {}) noexcept;
Result<Plan> plan_tensors(std::span<const Tensor* const> requests,
                          PlanOptions options = {}) noexcept;

} // namespace gguf
