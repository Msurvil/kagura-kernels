// SPDX-License-Identifier: MIT
#include <safetensors/safetensors.hpp>

#include <algorithm>
#include <limits>

namespace safetensors {
namespace {
constexpr auto max_offset = std::numeric_limits<std::uint64_t>::max();

std::uint64_t align_down(std::uint64_t offset) {
    return offset - offset % sector_size;
}

// Requests arrive in start order. Earlier segments are final, so only the
// last can grow. Charge a gap only when at least one new sector fits after it.
bool append_range(std::vector<Segment>& segments, ByteRange range, const PlanOptions& options) {
    auto next = align_down(range.begin);
    const auto end = align_down(range.end - 1) + sector_size;
    if (!segments.empty()) {
        auto& last = segments.back();
        const auto covered = last.offset + last.size;
        if (end <= covered) return true;
        next = std::max(next, covered);
        const auto gap = next - covered;
        const auto room = options.max_io_bytes - last.size;
        if (gap <= options.max_gap_bytes && room > gap) {
            last.size += std::min(room, end - covered);
            next = last.offset + last.size;
        }
    }

    const auto remaining = end - next;
    const auto count = remaining / options.max_io_bytes + (remaining % options.max_io_bytes != 0);
    if (count > options.max_segments - segments.size() ||
        count > options.max_slices - segments.size()) return false;
    while (next < end) {
        const auto size = std::min(end - next, options.max_io_bytes);
        segments.push_back({next, size, 0});
        next += size;
    }
    return true;
}
} // namespace

Result<ReadPlan> plan_reads(std::span<const ByteRange> requests, std::uint64_t file_size,
                            PlanOptions options) {
    if (options.max_io_bytes == 0 || options.max_io_bytes % sector_size != 0)
        return Error{ErrorCode::invalid_options, 0};

    ReadPlan plan;
    std::vector<std::size_t> order;
    for (std::size_t i = 0; i < requests.size(); ++i) {
        const auto [begin, end] = requests[i];
        if (begin > end) return Error{ErrorCode::invalid_range, i};
        if (end > file_size) return Error{ErrorCode::out_of_bounds, i};
        if (begin == end) continue;
        if (end > align_down(max_offset) || end - begin > max_offset - plan.stats.requested_bytes)
            return Error{ErrorCode::size_overflow, i};
        if (order.size() >= options.max_slices) return Error{ErrorCode::limit_exceeded, i};
        plan.stats.requested_bytes += end - begin;
        order.push_back(i);
    }

    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        return requests[a].begin < requests[b].begin;
    });
    std::uint64_t union_end = 0;
    for (const auto i : order) {
        const auto range = requests[i];
        if (range.end <= union_end) continue;
        plan.stats.unique_bytes += range.end - std::max(range.begin, union_end);
        union_end = range.end;
        if (!append_range(plan.segments, range, options))
            return Error{ErrorCode::limit_exceeded, i};
    }
    for (auto& segment : plan.segments) {
        segment.valid_bytes = std::min(segment.size, file_size - segment.offset);
        plan.stats.io_bytes += segment.size; // Disjoint, with representable endpoints.
    }

    plan.slices.reserve(std::max(order.size(), plan.segments.size()));
    for (std::size_t i = 0; i < requests.size(); ++i) {
        const auto [begin, end] = requests[i];
        if (begin == end) continue;
        auto it = std::lower_bound(plan.segments.begin(), plan.segments.end(), begin,
            [](const Segment& s, std::uint64_t pos) { return s.offset + s.size <= pos; });
        for (; it != plan.segments.end() && it->offset < end; ++it) {
            if (plan.slices.size() >= options.max_slices)
                return Error{ErrorCode::limit_exceeded, i};
            const auto start = std::max(begin, it->offset);
            const auto stop = std::min(end, it->offset + it->size);
            const auto index = static_cast<std::size_t>(it - plan.segments.begin());
            plan.slices.push_back({i, index, start - it->offset, start - begin, stop - start});
        }
    }
    return plan;
}

Result<ReadPlan> plan_tensors(const FileView& file, std::span<const std::string_view> names,
                              PlanOptions options) {
    std::vector<ByteRange> ranges;
    ranges.reserve(names.size());
    for (const auto name : names) {
        const auto* tensor = file.find(name);
        if (!tensor) return Error{ErrorCode::unknown_tensor, ranges.size()};
        ranges.push_back(tensor->file_range);
    }
    return plan_reads(ranges, file.file_size(), options);
}
} // namespace safetensors
