// SPDX-License-Identifier: MIT
#include "gguf_dual/index.hpp"

#include <algorithm>
#include <tuple>

namespace gguf_dual {
namespace {

constexpr auto mask = sector_bytes - 1;
constexpr auto max_offset = (std::numeric_limits<std::uint64_t>::max)();
constexpr auto max_count = (std::numeric_limits<std::size_t>::max)();

bool before(const ReadSegment& a, const ReadSegment& b) noexcept {
    return std::tie(a.file_handle_id, a.aligned_offset) <
           std::tie(b.file_handle_id, b.aligned_offset);
}

// Compute the union before considering gaps. This makes the physical plan
// independent of input order even when several ranges start in one sector.
std::size_t coalesce(std::span<ReadSegment> ranges, std::uint64_t gap,
                     std::uint64_t limit) noexcept {
    std::sort(ranges.begin(), ranges.end(), before);
    std::size_t used = 0;
    for (auto next : ranges) {
        if (used && ranges[used - 1].file_handle_id == next.file_handle_id) {
            auto& prev = ranges[used - 1];
            const auto end = prev.aligned_offset + prev.aligned_len;
            const auto next_end = next.aligned_offset + next.aligned_len;
            if (next.aligned_offset <= end) {
                prev.aligned_len = (std::max)(end, next_end) - prev.aligned_offset;
                continue;
            }
        }
        ranges[used++] = next;
    }
    if (gap < sector_bytes)
        return used;

    // Bridge a gap only when the next run fits into the last read of
    // the preceding run, without forcing an extra split.
    std::size_t joined = 1;
    for (std::size_t i = 1; i < used; ++i) {
        const auto next = ranges[i];
        auto& prev = ranges[joined - 1];
        const auto end = prev.aligned_offset + prev.aligned_len;
        if (prev.file_handle_id == next.file_handle_id && next.aligned_offset - end <= gap) {
            const auto tail = prev.aligned_offset + (prev.aligned_len - 1) / limit * limit;
            const auto next_end = next.aligned_offset + next.aligned_len;
            if (next_end - tail <= limit) {
                prev.aligned_len = next_end - prev.aligned_offset;
                continue;
            }
        }
        ranges[joined++] = next;
    }
    return joined;
}

} // namespace

PlanResult plan_reads(const DualExpertIndex& index, std::span<const Request> requests,
                      std::span<ReadSegment> scratch, std::span<ReadSegment> segments,
                      std::span<Scatter> scatter, PlanOptions options) noexcept {
    const auto limit = options.max_io_bytes & ~mask;
    if (!limit)
        return {PlanError::InvalidLimit};
    if (requests.empty())
        return {};
    if (requests.size() > scratch.size() / projections.size())
        return {PlanError::ScratchCapacity};

    std::size_t used = 0;
    for (const auto& request : requests) {
        const auto* entry = index.lookup(request.layer, request.expert);
        if (!entry || (request.precision != PrecisionChoice::Core &&
                       request.precision != PrecisionChoice::Tier))
            return {PlanError::InvalidRequest};
        const auto& spans = entry->select(request.precision);
        for (auto projection : projections) {
            const auto& slice = spans[projection];
            // file_offset + byte_len is validated against the file at build time.
            const auto end = slice.file_offset + slice.byte_len;
            if (end > max_offset - mask)
                return {PlanError::Overflow};
            const auto begin = slice.file_offset & ~mask;
            scratch[used++] = {slice.file_handle_id, begin, ((end + mask) & ~mask) - begin};
        }
    }

    auto runs = scratch.first(coalesce(scratch.first(used), options.max_gap_bytes, limit));
    std::size_t count = 0;
    for (const auto& run : runs) {
        const auto n = (run.aligned_len - 1) / limit + 1;
        if (n > max_count - count)
            return {PlanError::Overflow};
        count += static_cast<std::size_t>(n);
    }
    if (count > segments.size())
        return {PlanError::SegmentCapacity, count};

    segments = segments.first(count);
    std::size_t idx = 0;
    for (auto run : runs) {
        while (run.aligned_len) {
            const auto length = (std::min)(run.aligned_len, limit);
            segments[idx++] = {run.file_handle_id, run.aligned_offset, length};
            run.aligned_offset += length;
            run.aligned_len -= length;
        }
    }

    // Find the covering segment in file order. A projection can cross any
    // number of cap boundaries, but never crosses a gap between runs.
    std::size_t parts = 0;
    for (std::size_t i = 0; i < requests.size(); ++i) {
        const auto& request = requests[i];
        const auto& spans = index.lookup(request.layer, request.expert)->select(request.precision);
        for (auto projection : projections) {
            const auto& slice = spans[projection];
            const ReadSegment key{slice.file_handle_id, slice.file_offset, 0};
            const auto after = std::upper_bound(segments.begin(), segments.end(), key, before);
            auto segment_idx = static_cast<std::size_t>(after - segments.begin()) - 1;
            std::uint64_t copied = 0;
            while (copied < slice.byte_len) {
                const auto& segment = segments[segment_idx];
                const auto offset = (slice.file_offset + copied) - segment.aligned_offset;
                const auto length = (std::min)(segment.aligned_len - offset, slice.byte_len - copied);
                if (parts == max_count)
                    return {PlanError::Overflow};
                if (parts < scatter.size())
                    scatter[parts] = {i, projection, segment_idx, offset, length, copied};
                ++parts;
                copied += length;
                ++segment_idx;
            }
        }
    }
    return {parts > scatter.size() ? PlanError::ScatterCapacity : PlanError::None, count, parts};
}

} // namespace gguf_dual
