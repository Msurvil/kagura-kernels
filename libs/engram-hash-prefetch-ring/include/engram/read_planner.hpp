// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace engram {

struct ReadSegment {
    std::uint64_t offset;
    std::size_t bytes;
};

struct Scatter {
    std::size_t segment_idx;
    std::size_t offset_in_seg;
    std::size_t row_bytes;
};

enum class PlanStatus { ok, too_many_rows, offset_overflow, row_too_large };

class ReadPlanner {
public:
    static constexpr std::size_t sector_bytes = 4096;

    ReadPlanner(std::size_t max_rows, std::size_t row_bytes, std::size_t max_gap_bytes = 0,
                std::size_t max_io_bytes = 1024 * 1024, std::uint64_t table_offset = 0);

    // Replaces all views below. Errors leave every view empty.
    [[nodiscard]] PlanStatus plan(std::span<const std::uint64_t> rows) noexcept;
    [[nodiscard]] std::span<const ReadSegment> segments() const noexcept {
        return {segments_.data(), segment_count_};
    }
    // One descriptor per input position, including repeated rows.
    [[nodiscard]] std::span<const Scatter> scatter() const noexcept {
        return {scatter_.data(), request_count_};
    }
    // First input position of each distinct row, ordered by increasing offset.
    [[nodiscard]] std::span<const std::size_t> unique_indices() const noexcept {
        return {unique_.data(), unique_count_};
    }

private:
    struct Request {
        std::uint64_t row;
        std::size_t index;
    };

    [[nodiscard]] const Request* sort(std::span<const std::uint64_t> rows) noexcept;

    std::size_t row_bytes_;
    std::size_t max_gap_;
    std::size_t max_io_;
    std::uint64_t base_;
    std::vector<Request> requests_;
    std::vector<Request> scratch_;
    std::vector<ReadSegment> segments_;
    std::vector<Scatter> scatter_;
    std::vector<std::size_t> unique_;
    std::size_t segment_count_{};
    std::size_t request_count_{};
    std::size_t unique_count_{};
};

} // namespace engram
