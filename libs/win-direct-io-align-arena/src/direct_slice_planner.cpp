#include "direct_io/direct_slice_planner.hpp"

#include <limits>
#include <utility>

namespace direct_io {

ReadPlan DirectSlicePlanner::plan(std::uint64_t file_offset, std::uint64_t byte_length,
                                  std::uint64_t sector_size) noexcept {
    if (sector_size != 512 && sector_size != 4096) {
        return {SliceError::invalid_sector};
    }

    const auto mask = sector_size - 1;
    const auto start = file_offset & ~mask;
    if (byte_length == 0) {
        return {SliceError::none, start};
    }

    constexpr auto limit = std::numeric_limits<std::uint64_t>::max();
    if (byte_length > limit - file_offset) {
        return {SliceError::overflow};
    }
    const auto end = file_offset + byte_length;
    const auto remainder = end & mask;
    const auto tail = remainder == 0 ? 0 : sector_size - remainder;
    if (tail > limit - end) {
        return {SliceError::overflow};
    }
    return {SliceError::none, start, (end + tail) - start, byte_length, file_offset - start, tail};
}

AlignedSliceView DirectSlicePlanner::try_acquire(AlignedIoArena& arena, std::uint64_t file_offset,
                                                std::uint64_t byte_length,
                                                std::uint64_t sector_size) noexcept {
    const auto read = plan(file_offset, byte_length, sector_size);
    if (!read || read.aligned_length == 0) {
        return {read, {}};
    }
    if (read.aligned_length > arena.block_size()) {
        return {{SliceError::block_too_small}, {}};
    }
    auto lease = arena.try_acquire();
    if (!lease) {
        return {{SliceError::exhausted}, {}};
    }
    return {read, std::move(lease)};
}

AlignedSliceView::AlignedSliceView(ReadPlan plan, IoLease lease) noexcept
    : plan_(plan), lease_(std::move(lease)) {}

AlignedSliceView::AlignedSliceView(AlignedSliceView&& other) noexcept
    : plan_(std::exchange(other.plan_, {})), lease_(std::move(other.lease_)) {}

AlignedSliceView& AlignedSliceView::operator=(AlignedSliceView&& other) noexcept {
    if (this != &other) {
        lease_ = std::move(other.lease_);
        plan_ = std::exchange(other.plan_, {});
    }
    return *this;
}

void AlignedSliceView::reset() noexcept {
    lease_.reset();
    plan_ = {};
}

bool AlignedSliceView::payload_available(std::size_t bytes_read) const noexcept {
    return *this && bytes_read <= raw_len() && bytes_read >= raw_len() - tail_pad();
}

} // namespace direct_io
