// SPDX-License-Identifier: MIT
#include "engram/read_planner.hpp"

#include <array>
#include <stdexcept>
#include <utility>

namespace engram {

ReadPlanner::ReadPlanner(std::size_t max_rows, std::size_t row_bytes, std::size_t max_gap_bytes,
                         std::size_t max_io_bytes, std::uint64_t table_offset)
    : row_bytes_(row_bytes), max_gap_(max_gap_bytes), max_io_(max_io_bytes), base_(table_offset) {
    if (max_rows == 0 || row_bytes == 0 || max_io_bytes < sector_bytes) {
        throw std::invalid_argument("Expected positive dimensions and at least one sector per I/O");
    }
    requests_.resize(max_rows);
    scratch_.resize(max_rows);
    segments_.resize(max_rows);
    scatter_.resize(max_rows);
    unique_.resize(max_rows);
}

const ReadPlanner::Request* ReadPlanner::sort(std::span<const std::uint64_t> rows) noexcept {
    std::uint64_t variation = 0;
    for (std::size_t i = 0; i < rows.size(); ++i) {
        requests_[i] = {rows[i], i};
        variation |= rows[i] ^ rows.front();
    }
    // Stable byte-wise radix sort. Equal bytes need no pass, even in sparse 64-bit IDs.
    auto* from = requests_.data();
    auto* to = scratch_.data();
    for (unsigned shift = 0; variation != 0; shift += 8, variation >>= 8) {
        if ((variation & 255) == 0) {
            continue;
        }
        const auto digit = [shift](Request r) { return (r.row >> shift) & 255; };
        std::array<std::size_t, 256> next{};
        for (std::size_t i = 0; i < rows.size(); ++i) {
            ++next[digit(from[i])];
        }
        std::size_t sum = 0;
        for (auto& count : next) {
            const auto start = sum;
            sum += count;
            count = start;
        }
        for (std::size_t i = 0; i < rows.size(); ++i) {
            to[next[digit(from[i])]++] = from[i];
        }
        std::swap(from, to);
    }
    return from;
}

PlanStatus ReadPlanner::plan(std::span<const std::uint64_t> rows) noexcept {
    request_count_ = segment_count_ = unique_count_ = 0;
    if (rows.size() > requests_.size()) {
        return PlanStatus::too_many_rows;
    }
    if (rows.empty()) {
        return PlanStatus::ok;
    }
    const auto* sorted = sort(rows);
    constexpr std::uint64_t mask = sector_bytes - 1;
    constexpr auto last_aligned = UINT64_MAX & ~mask;
    // Check the largest end (including round-up) before any offset arithmetic.
    if (row_bytes_ > last_aligned || base_ > last_aligned - row_bytes_ ||
        sorted[rows.size() - 1].row > (last_aligned - base_ - row_bytes_) / row_bytes_) {
        return PlanStatus::offset_overflow;
    }

    std::size_t segments = 0, unique = 0;
    std::uint64_t previous_end = 0, segment_start = 0, segment_end = 0;
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const auto [row, index] = sorted[i];
        if (i > 0 && sorted[i - 1].row == row) {
            scatter_[index] = scatter_[sorted[i - 1].index];
            continue;
        }
        unique_[unique++] = index;
        const auto start = base_ + row * row_bytes_;
        const auto end = start + row_bytes_;
        const auto aligned_start = start & ~mask;
        const auto aligned_end = (end + mask) & ~mask;
        if (aligned_end - aligned_start > max_io_) {
            return PlanStatus::row_too_large;
        }
        // Always reuse a shared sector when the combined span fits. Otherwise
        // apply the gap to payloads, before the unavoidable sector padding.
        const bool nearby = aligned_start < segment_end || start - previous_end <= max_gap_;
        if (segments == 0 || !nearby || aligned_end - segment_start > max_io_) {
            segment_start = aligned_start;
            ++segments;
        }
        segment_end = aligned_end;
        segments_[segments - 1] = {segment_start, static_cast<std::size_t>(segment_end - segment_start)};
        scatter_[index] = {segments - 1, static_cast<std::size_t>(start - segment_start), row_bytes_};
        previous_end = end;
    }
    segment_count_ = segments;
    unique_count_ = unique;
    request_count_ = rows.size();
    return PlanStatus::ok;
}

} // namespace engram
