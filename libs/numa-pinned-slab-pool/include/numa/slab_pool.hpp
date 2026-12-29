// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>

namespace numa {

// Advisory snapshot of host memory. May differ from process/container limits.
[[nodiscard]] std::optional<std::uint64_t> available_ram_bytes() noexcept;

struct PoolStats {
    std::size_t allocated_bytes{}; // Active plus cached slab capacity
    std::size_t pinned_bytes{};    // Includes locked cache entries
    std::size_t cached_bytes{};
    std::uint64_t pin_fallbacks{};
    std::size_t peak_bytes{};      // High-water mark of allocated_bytes
    std::size_t active_slabs{};
    std::uint64_t recycle_hits{};
};

namespace detail {
struct Block;
struct PoolState;
} // namespace detail

// A unique lease. The allocation remains valid even if the pool is destroyed.
class AlignedSlab {
public:
    AlignedSlab() noexcept = default;
    ~AlignedSlab();
    AlignedSlab(const AlignedSlab&) = delete;
    AlignedSlab& operator=(const AlignedSlab&) = delete;
    AlignedSlab(AlignedSlab&& other) noexcept;
    AlignedSlab& operator=(AlignedSlab&& other) noexcept;

    [[nodiscard]] explicit operator bool() const noexcept { return block_ != nullptr; }
    [[nodiscard]] std::byte* data() noexcept;
    [[nodiscard]] const std::byte* data() const noexcept;
    [[nodiscard]] std::size_t size() const noexcept; // Rounded capacity in bytes
    [[nodiscard]] bool is_pinned() const noexcept;
    void reset() noexcept;

private:
    friend class PinnedSlabPool;
    AlignedSlab(const std::shared_ptr<detail::PoolState>& owner, detail::Block* block) noexcept;
    std::shared_ptr<detail::PoolState> owner_;
    detail::Block* block_{};
};

class PinnedSlabPool {
public:
    static constexpr std::size_t min_slab_bytes = 64 * 1024;
    static constexpr std::size_t max_slab_bytes = 16 * 1024 * 1024;

    // Both limits are mandatory. Alignment must be 4 KiB, 64 KiB or 2 MiB.
    PinnedSlabPool(std::size_t max_total_bytes, std::size_t max_pinned_bytes,
                   std::size_t alignment = 4096);
    ~PinnedSlabPool();
    PinnedSlabPool(const PinnedSlabPool&) = delete;
    PinnedSlabPool& operator=(const PinnedSlabPool&) = delete;

    // Empty on invalid size, exhausted capacity or allocation failure.
    // Lock refusal alone always returns a usable, unpinned slab.
    [[nodiscard]] AlignedSlab acquire_slab(std::size_t bytes, bool try_lock_pages = false) noexcept;
    // Returns false for empty or foreign leases and leaves them alone.
    bool release_slab(AlignedSlab& slab) noexcept;
    std::size_t trim_unused() noexcept; // Returns the number of bytes freed
    [[nodiscard]] PoolStats stats() const noexcept;

private:
    std::shared_ptr<detail::PoolState> state_;
};

} // namespace numa
