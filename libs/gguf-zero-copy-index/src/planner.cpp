// SPDX-License-Identifier: MIT
#include <gguf/planner.hpp>

#include "checked.hpp"

#include <new>
#include <stdexcept>
#include <utility>

namespace gguf {

std::span<const Mapping> Plan::mappings(std::size_t i) const noexcept {
    if (starts_.empty() || i >= starts_.size() - 1) return {};
    return std::span<const Mapping>(mappings_).subspan(starts_[i], starts_[i + 1] - starts_[i]);
}

std::size_t Plan::batch_count() const noexcept {
    return segments_.empty() ? 0 : 1 + (segments_.size() - 1) / depth_;
}

std::span<const Slice> Plan::batch(std::size_t i) const noexcept {
    if (i >= batch_count()) return {};
    const auto start = i * depth_;
    return segments().subspan(start, (std::min)(depth_, segments_.size() - start));
}

namespace detail {

struct Interval {
    u64 begin, end;
    std::size_t request;
};

class Planner {
    Plan output_;
    PlanOptions options_;
    u64 cap_;

    // Input is sorted. Only the last segment can be extended by the new range.
    bool append(u64 begin, u64 end) {
        auto& segments = output_.segments_;
        if (!segments.empty()) {
            auto& last = segments.back();
            const auto last_end = last.offset + last.length;
            if (end <= last_end) return true;
            const auto gap = begin > last_end ? begin - last_end : 0;
            if (gap <= options_.max_gap_bytes && end - last.offset <= cap_) {
                last.length = end - last.offset;
                if (gap) ++output_.metrics_.coalesced_gaps;
                return true;
            }
            if (begin < last_end) {
                // The union exceeds the cap. Fill the shared read, then split
                // on a sector boundary without reading the overlap twice.
                last.length = cap_;
                begin = last.offset + cap_; // strictly below end
            }
        }
        const u64 needed = 1 + (end - begin - 1) / cap_;
        if (needed > options_.max_segments - segments.size()) return false;
        while (begin < end) {
            const auto length = (std::min)(end - begin, cap_);
            segments.push_back({begin, length});
            begin += length;
        }
        return true;
    }

    // Every nonempty request is covered by consecutive, disjoint segments.
    bool map(Slice slice) {
        auto& pieces = output_.mappings_;
        output_.starts_.push_back(pieces.size());
        if (!slice.length) return true;
        const auto& segments = output_.segments_;
        auto it = std::upper_bound(segments.begin(), segments.end(), slice.offset,
            [](u64 offset, Slice segment) { return offset < segment.offset; });
        --it;
        while (slice.length) {
            if (pieces.size() >= options_.max_mappings) return false;
            const auto within = slice.offset - it->offset;
            const auto length = (std::min)(it->length - within, slice.length);
            pieces.push_back({static_cast<std::size_t>(it - segments.begin()), within, length});
            slice.offset += length;
            slice.length -= length;
            ++it;
        }
        return true;
    }

    static Slice slice_of(Slice request) noexcept { return request; }
    static Slice slice_of(const Tensor* t) noexcept { return Slice::from(*t); }

public:
    explicit Planner(PlanOptions options) noexcept
        : options_(options), cap_(options.max_io_bytes & ~(options.sector_size - 1)) {}

    template<class T> Result<Plan> run(std::span<const T> requests) noexcept try {
        const auto sector = options_.sector_size;
        if (!std::has_single_bit(sector) || !cap_ || !options_.max_queue_depth)
            return {{}, {ErrorCode::invalid_options, 0, "invalid sector, I/O cap or queue depth"}};
        if (requests.size() > options_.max_mappings || requests.size() >= output_.starts_.max_size())
            return {{}, {ErrorCode::limit_exceeded, 0, "request count limit"}};

        output_.depth_ = options_.max_queue_depth;
        std::vector<Interval> ranges;
        ranges.reserve(requests.size());
        auto& stats = output_.metrics_;
        for (std::size_t i = 0; i < requests.size(); ++i) {
            if constexpr (std::is_pointer_v<T>) {
                if (!requests[i]) return {{}, {ErrorCode::invalid_value, i, "null tensor"}};
            }
            const auto slice = slice_of(requests[i]);
            if (!slice.length) continue;
            u64 end{};
            if (!add(slice.offset, slice.length, end) || !round_up(end, sector, end))
                return {{}, {ErrorCode::overflow, i, "request range overflow"}};
            if (!add(stats.raw_bytes, slice.length, stats.raw_bytes))
                return {{}, {ErrorCode::overflow, i, "raw byte count overflow"}};
            ranges.push_back({slice.offset & ~(sector - 1), end, i});
        }

        std::sort(ranges.begin(), ranges.end(), [](Interval a, Interval b) {
            return a.begin < b.begin || (a.begin == b.begin && a.end > b.end);
        });
        output_.segments_.reserve((std::min)(ranges.size(), options_.max_segments));
        for (const auto& range : ranges)
            if (!append(range.begin, range.end))
                return {{}, {ErrorCode::limit_exceeded, range.request, "I/O segment limit"}};

        stats.io_ops = output_.segments_.size();
        for (auto segment : output_.segments_)
            stats.aligned_io_bytes += segment.length; // Disjoint, bounded by the last end.
        if (stats.raw_bytes)
            stats.read_amplification = static_cast<double>(stats.aligned_io_bytes)
                                     / static_cast<double>(stats.raw_bytes);

        output_.starts_.reserve(requests.size() + 1);
        output_.mappings_.reserve(ranges.size());
        for (std::size_t i = 0; i < requests.size(); ++i)
            if (!map(slice_of(requests[i])))
                return {{}, {ErrorCode::limit_exceeded, i, "mapping count limit"}};
        output_.starts_.push_back(output_.mappings_.size());
        return {std::move(output_), {}};
    } catch (const std::bad_alloc&) {
        return {{}, {ErrorCode::allocation_failed, 0, "plan allocation failed"}};
    } catch (const std::length_error&) {
        return {{}, {ErrorCode::limit_exceeded, 0, "plan exceeds container capacity"}};
    }
};

} // namespace detail

Result<Plan> plan(std::span<const Slice> requests, PlanOptions options) noexcept {
    return detail::Planner(options).run(requests);
}

Result<Plan> plan_tensors(std::span<const Tensor* const> requests, PlanOptions options) noexcept {
    return detail::Planner(options).run(requests);
}

} // namespace gguf
