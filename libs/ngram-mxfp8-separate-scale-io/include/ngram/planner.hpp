#pragma once

#include "ngram/layout.hpp"

#include <cstddef>
#include <span>
#include <vector>

namespace ngram {

// Each extent covers a contiguous subrange of ReadPlan::rows().
struct ReadExtent {
    ByteRange bytes;
    std::size_t first_row;
    std::size_t row_count;
};

// One instruction per unique ID. Both offsets are relative to the corresponding
// tensor's extent. Destinations index the caller's original batch order.
struct ScatterRow {
    RowId id;
    std::uint64_t codes_offset;
    std::uint64_t scales_offset;
    std::size_t first_destination;
    std::size_t destination_count;
};

class ReadPlan {
public:
    ReadPlan(const ReadPlan&) = delete;
    ReadPlan& operator=(const ReadPlan&) = delete;

    const SeparateScaleLayout& layout() const noexcept { return layout_; }
    std::span<const ReadExtent> extents(Tensor tensor) const noexcept {
        return tensor == Tensor::codes ? codes_ : scales_;
    }
    std::span<const ScatterRow> rows() const noexcept { return rows_; }
    std::span<const std::size_t> destinations() const noexcept { return destinations_; }
    std::uint64_t max_extent_bytes() const noexcept { return max_extent_; }

private:
    friend class CoalescedReadPlanner;
    explicit ReadPlan(SeparateScaleLayout layout) : layout_(layout) {}

    SeparateScaleLayout layout_;
    std::vector<ReadExtent> codes_;
    std::vector<ReadExtent> scales_;
    std::vector<ScatterRow> rows_;
    std::vector<std::size_t> destinations_;
    std::uint64_t max_extent_ = 0;
};

class CoalescedReadPlanner {
public:
    CoalescedReadPlanner(SeparateScaleLayout layout, std::size_t max_batch);

    // The returned plan belongs to the planner and is replaced on the next
    // successful call. The gap counts unread bytes between aligned windows.
    const ReadPlan& plan(std::span<const RowId> ids, std::uint64_t max_gap_bytes = 0);

private:
    void merge(Tensor tensor, std::vector<ReadExtent>& extents, std::uint64_t gap);

    ReadPlan plan_;
    std::size_t max_batch_;
};

} // namespace ngram
