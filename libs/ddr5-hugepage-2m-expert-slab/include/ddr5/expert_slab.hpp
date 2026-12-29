// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <mutex>

namespace ddr5 {

inline constexpr std::size_t huge_page_bytes = 2 * 1024 * 1024;

enum class page_policy { prefer_huge, base_only };
// A successful transparent hint does not establish physical page size.
enum class page_backend { explicit_huge, transparent_hint, base };

struct slab_options {
    std::size_t slot_bytes{};
    std::size_t slot_count{};
    std::size_t byte_ceiling{}; // Includes the free list, alignment and page rounding.
    std::size_t alignment{64};
    page_policy pages{page_policy::prefer_huge};
    std::size_t prefault_threads{}; // Zero selects hardware concurrency.
};

struct slab_layout {
    std::size_t stride;
    std::size_t base_page_bytes;
    std::size_t minimum_bytes;   // Rounded to a native page.
    std::size_t preferred_bytes; // Rounded to 2 MiB if allowed and affordable.
};

// Validates the request without mapping or touching memory. Throws
// std::invalid_argument for invalid geometry and std::length_error for size limits.
[[nodiscard]] slab_layout plan_slab(const slab_options& options);

// Owns one fixed mapping. Allocation, return and accounting are thread-safe.
// Callers must finish using all slots before destroying the slab.
class expert_slab final {
public:
    explicit expert_slab(const slab_options& options);
    ~expert_slab() = default;
    expert_slab(const expert_slab&) = delete;
    expert_slab& operator=(const expert_slab&) = delete;
    expert_slab(expert_slab&&) = delete;
    expert_slab& operator=(expert_slab&&) = delete;

    // Returns nullptr on exhaustion. Reused storage retains its previous contents.
    [[nodiscard]] void* try_allocate() noexcept;
    // Rejects null, foreign, interior and already-free addresses.
    [[nodiscard]] bool deallocate(void* slot) noexcept;
    // Tests for a slot boundary, independent of allocation state.
    [[nodiscard]] bool owns(const void* slot) const noexcept;
    [[nodiscard]] std::size_t in_use() const noexcept;
    [[nodiscard]] std::size_t capacity() const noexcept { return count_; }
    [[nodiscard]] std::size_t slot_bytes() const noexcept { return slot_bytes_; }
    [[nodiscard]] slab_layout layout() const noexcept { return layout_; }
    [[nodiscard]] std::size_t mapped_bytes() const noexcept { return region_.bytes; }
    [[nodiscard]] page_backend backend() const noexcept { return region_.backend; }
    [[nodiscard]] std::size_t prefault_threads() const noexcept { return workers_; }

private:
    struct mapping {
        mapping(const slab_layout& layout, page_policy policy);
        ~mapping();
        mapping(const mapping&) = delete;
        mapping& operator=(const mapping&) = delete;

        std::byte* data{};
        std::size_t bytes{};
        page_backend backend{page_backend::base};
    };

    const std::size_t count_;
    const std::size_t slot_bytes_;
    const slab_layout layout_;
    const mapping region_;
    const std::size_t workers_;
    std::size_t* const next_;
    mutable std::mutex mutex_;
    std::size_t head_{};
    std::size_t used_{};
};

} // namespace ddr5
