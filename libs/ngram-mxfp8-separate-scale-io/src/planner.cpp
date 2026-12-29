#include "ngram/planner.hpp"

#include <algorithm>
#include <numeric>
#include <stdexcept>

namespace ngram {

CoalescedReadPlanner::CoalescedReadPlanner(SeparateScaleLayout layout, std::size_t max_batch)
    : plan_(layout), max_batch_(max_batch) {
    plan_.destinations_.reserve(max_batch);
    plan_.rows_.reserve(max_batch);
    plan_.codes_.reserve(max_batch);
    plan_.scales_.reserve(max_batch);
}

const ReadPlan& CoalescedReadPlanner::plan(std::span<const RowId> ids,
                                           std::uint64_t max_gap_bytes) {
    if (ids.size() > max_batch_) {
        throw std::length_error("batch exceeds planner capacity");
    }
    for (const auto id : ids) {
        if (id >= plan_.layout_.rows()) {
            throw std::out_of_range("row outside table");
        }
    }

    auto& order = plan_.destinations_;
    order.resize(ids.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    if (!std::is_sorted(ids.begin(), ids.end())) {
        std::sort(order.begin(), order.end(), [ids](std::size_t a, std::size_t b) {
            return ids[a] == ids[b] ? a < b : ids[a] < ids[b];
        });
    }

    auto& rows = plan_.rows_;
    rows.clear();
    for (std::size_t i = 0; i < order.size(); ++i) {
        const RowId id = ids[order[i]];
        if (rows.empty() || rows.back().id != id) {
            rows.push_back({id, 0, 0, i, 1});
        } else {
            ++rows.back().destination_count;
        }
    }

    plan_.max_extent_ = 0;
    merge(Tensor::codes, plan_.codes_, max_gap_bytes);
    merge(Tensor::scales, plan_.scales_, max_gap_bytes);
    return plan_;
}

void CoalescedReadPlanner::merge(Tensor tensor, std::vector<ReadExtent>& extents,
                                 std::uint64_t gap) {
    extents.clear();
    for (std::size_t i = 0; i < plan_.rows_.size(); ++i) {
        auto& row = plan_.rows_[i];
        const auto slice = plan_.layout_.slice(tensor, row.id);
        const auto start = slice.window.offset;
        const auto end = extents.empty() ? 0 : extents.back().bytes.end();
        if (extents.empty() || (start > end && start - end > gap)) {
            extents.push_back({slice.window, i, 1});
        } else {
            // For fixed-width sorted rows the window ends never decrease.
            auto& last = extents.back();
            last.bytes.size = slice.window.end() - last.bytes.offset;
            ++last.row_count;
        }
        const auto bytes = extents.back().bytes;
        auto& offset = tensor == Tensor::codes ? row.codes_offset : row.scales_offset;
        offset = slice.bytes.offset - bytes.offset;
        plan_.max_extent_ = std::max(plan_.max_extent_, bytes.size);
    }
}

} // namespace ngram
