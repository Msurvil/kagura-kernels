#pragma once

#include <prefill/radix_prefix_cache.hpp>

#include <fstream>
#include <limits>

namespace prefill::detail {

using Slot = std::size_t;

class Slab {
public:
    explicit Slab(const CacheConfig& config);
    [[nodiscard]] std::vector<Slot> store(std::span<const std::byte> pages);
    void release(std::span<const Slot> slots) noexcept;
    void read(DiskExtent extent, std::span<std::byte> output);

    [[nodiscard]] std::uint64_t offset(Slot slot) const noexcept { return slot * width_; }
    [[nodiscard]] std::size_t high_water() const noexcept { return slots_.size(); }
    [[nodiscard]] bool occupied(Slot slot) const noexcept {
        return slot < slots_.size() && slots_[slot].next == busy;
    }
    [[nodiscard]] bool valid(std::size_t live) const noexcept;

private:
    static constexpr Slot end = std::numeric_limits<Slot>::max();
    static constexpr Slot busy = end - 1;
    struct Entry {
        Slot next = busy;
        std::uint32_t crc = 0;
    };

    std::size_t width_;
    std::size_t limit_;
    std::fstream file_;
    std::vector<Entry> slots_;
    Slot free_ = end;
};

} // namespace prefill::detail
