// SPDX-License-Identifier: MIT
#pragma once

#include "check.hpp"

#include <gguf/planner.hpp>

// Check byte-for-byte coverage in original request order, independently of the
// order and granularity chosen for physical reads.
inline void verify(std::span<const gguf::Slice> requests, const gguf::PlanOptions& options,
                   const gguf::Plan& plan) {
    const auto segments = plan.segments();
    std::uint64_t raw = 0, physical = 0, previous_end = 0;
    for (auto s : segments) {
        CHECK(s.offset >= previous_end);
        CHECK(s.length && s.length <= options.max_io_bytes);
        CHECK(s.offset % options.sector_size == 0 && s.length % options.sector_size == 0);
        previous_end = s.offset + s.length;
        CHECK(previous_end > s.offset);
        physical += s.length;
    }
    for (std::size_t i = 0; i < requests.size(); ++i) {
        auto [cursor, remaining] = requests[i];
        raw += remaining;
        for (const auto& piece : plan.mappings(i)) {
            CHECK(piece.io_segment_index < segments.size());
            const auto segment = segments[piece.io_segment_index];
            CHECK(piece.offset_within_segment < segment.length);
            CHECK(piece.byte_length && piece.byte_length <= remaining);
            CHECK(piece.byte_length <= segment.length - piece.offset_within_segment);
            CHECK(segment.offset + piece.offset_within_segment == cursor);
            cursor += piece.byte_length;
            remaining -= piece.byte_length;
        }
        CHECK(remaining == 0);
    }
    CHECK(plan.mappings(requests.size()).empty());
    std::size_t submitted = 0;
    for (std::size_t i = 0; i < plan.batch_count(); ++i) {
        auto batch = plan.batch(i);
        CHECK(batch.size() == (std::min)(options.max_queue_depth, segments.size() - submitted));
        CHECK(batch.data() == segments.data() + submitted);
        submitted += batch.size();
    }
    CHECK(submitted == segments.size() && plan.batch(plan.batch_count()).empty());
    auto metrics = plan.metrics();
    CHECK(metrics.raw_bytes == raw && metrics.aligned_io_bytes == physical);
    CHECK(metrics.io_ops == segments.size());
    CHECK(metrics.read_amplification ==
          (raw ? static_cast<double>(physical) / static_cast<double>(raw) : 0.0));
}
