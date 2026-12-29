#include "nvme_pipe/splitter.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace nvme_pipe {

SubblockSplitter::SubblockSplitter(std::uint64_t offset, std::uint64_t length,
                                   std::size_t chunk_size)
    : begin_(offset), end_(offset), position_(offset - offset % sector_size),
      padded_end_(position_), chunk_(chunk_size) {
    if (chunk_ < min_chunk_size || chunk_ > max_chunk_size || chunk_ % sector_size != 0) {
        throw std::invalid_argument("chunk size must be 64 KiB to 2 MiB in whole sectors");
    }
    if (length == 0) {
        return;
    }

    constexpr auto limit = std::numeric_limits<std::uint64_t>::max();
    if (length > limit - offset) {
        throw std::overflow_error("request end exceeds the address space");
    }
    end_ += length;
    const auto padding = (sector_size - end_ % sector_size) % sector_size;
    if (padding > limit - end_) {
        throw std::overflow_error("aligned read end exceeds the address space");
    }
    padded_end_ = end_ + padding;
    count_ = 1 + (padded_end_ - position_ - 1) / chunk_;
}

bool SubblockSplitter::next(Subblock& out) noexcept {
    if (index_ == count_) {
        return false;
    }
    const auto bytes = std::min<std::uint64_t>(chunk_, padded_end_ - position_);
    const auto first = std::max(position_, begin_);
    const auto last = std::min(position_ + bytes, end_);
    out = {index_, position_, static_cast<std::size_t>(bytes),
           static_cast<std::size_t>(first - position_),
           static_cast<std::size_t>(last - first), first - begin_};
    position_ += bytes;
    ++index_;
    return true;
}

} // namespace nvme_pipe
