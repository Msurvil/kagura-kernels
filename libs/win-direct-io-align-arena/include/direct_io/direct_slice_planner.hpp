#pragma once

#include "direct_io/aligned_io_arena.hpp"

#include <cstddef>
#include <cstdint>
#include <span>

namespace direct_io {

enum class SliceError {
    none,
    inactive,
    invalid_sector,
    overflow,
    block_too_small,
    exhausted
};

// A plan has no arena size limit. Both exclusive ends must fit in uint64_t.
struct ReadPlan {
    SliceError error = SliceError::inactive;
    std::uint64_t aligned_offset = 0;
    std::uint64_t aligned_length = 0;
    std::uint64_t payload_len = 0;
    std::uint64_t head_pad = 0;
    std::uint64_t tail_pad = 0;

    [[nodiscard]] explicit operator bool() const noexcept { return error == SliceError::none; }
};

class AlignedSliceView {
public:
    AlignedSliceView() noexcept = default;
    AlignedSliceView(const AlignedSliceView&) = delete;
    AlignedSliceView& operator=(const AlignedSliceView&) = delete;
    AlignedSliceView(AlignedSliceView&& other) noexcept;
    AlignedSliceView& operator=(AlignedSliceView&& other) noexcept;
    void reset() noexcept;

    [[nodiscard]] explicit operator bool() const noexcept { return static_cast<bool>(plan_); }
    [[nodiscard]] SliceError error() const noexcept { return plan_.error; }
    [[nodiscard]] std::uint64_t aligned_offset() const noexcept { return plan_.aligned_offset; }
    [[nodiscard]] std::byte* raw_base() const noexcept { return lease_.data(); }

    // A nonempty view is created only after the entire read fits a size_t-sized block.
    [[nodiscard]] std::size_t raw_len() const noexcept {
        return static_cast<std::size_t>(plan_.aligned_length);
    }
    [[nodiscard]] std::byte* payload_ptr() const noexcept {
        auto* base = raw_base();
        return base ? base + head_pad() : nullptr;
    }
    [[nodiscard]] std::size_t payload_len() const noexcept {
        return static_cast<std::size_t>(plan_.payload_len);
    }
    [[nodiscard]] std::size_t head_pad() const noexcept {
        return static_cast<std::size_t>(plan_.head_pad);
    }
    [[nodiscard]] std::size_t tail_pad() const noexcept {
        return static_cast<std::size_t>(plan_.tail_pad);
    }

    [[nodiscard]] std::span<std::byte> raw() const noexcept { return {raw_base(), raw_len()}; }
    [[nodiscard]] std::span<std::byte> payload() const noexcept {
        return {payload_ptr(), payload_len()};
    }

    // A short read at EOF can still contain the complete payload.
    [[nodiscard]] bool payload_available(std::size_t bytes_read) const noexcept;

private:
    friend class DirectSlicePlanner;
    AlignedSliceView(ReadPlan plan, IoLease lease) noexcept;
    ReadPlan plan_;
    IoLease lease_;
};

class DirectSlicePlanner {
public:
    [[nodiscard]] static ReadPlan plan(std::uint64_t file_offset, std::uint64_t byte_length,
                                       std::uint64_t sector_size = block_alignment) noexcept;

    // Empty requests succeed without acquiring a block, even when exhausted.
    [[nodiscard]] static AlignedSliceView try_acquire(
        AlignedIoArena& arena, std::uint64_t file_offset, std::uint64_t byte_length,
        std::uint64_t sector_size = block_alignment) noexcept;
};

} // namespace direct_io
