#pragma once

#include <cstddef>
#include <cstdint>

namespace nvme_pipe {

inline constexpr std::size_t sector_size = 4096;
inline constexpr std::size_t min_chunk_size = 64 * 1024;
inline constexpr std::size_t default_chunk_size = 512 * 1024;
inline constexpr std::size_t max_chunk_size = 2 * 1024 * 1024;

struct Subblock {
    std::uint64_t index;
    std::uint64_t read_offset;     // Absolute offset of the aligned storage read
    std::size_t read_size;
    std::size_t slice_offset;      // First requested byte in the read buffer
    std::size_t slice_size;
    std::uint64_t request_offset;  // Destination relative to the parent request
};

// A lazy cursor over length bytes starting at offset. Construction checks the
// padded range as well as the logical range, so next() cannot overflow.
class SubblockSplitter {
public:
    SubblockSplitter(std::uint64_t offset, std::uint64_t length,
                     std::size_t chunk_size = default_chunk_size);

    [[nodiscard]] std::uint64_t count() const noexcept { return count_; }
    [[nodiscard]] std::uint64_t remaining() const noexcept { return count_ - index_; }
    bool next(Subblock& out) noexcept;

private:
    std::uint64_t begin_;
    std::uint64_t end_;
    std::uint64_t position_;
    std::uint64_t padded_end_;
    std::size_t chunk_;
    std::uint64_t count_ = 0;
    std::uint64_t index_ = 0;
};

} // namespace nvme_pipe
