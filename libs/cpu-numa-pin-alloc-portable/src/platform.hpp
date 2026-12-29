#pragma once

#include <numa_alloc/portable_aligned_buffer.hpp>

namespace numa_alloc::detail {

struct Region {
    void* base = nullptr;
    std::size_t extent = 0; // A zero extent with a non-null base denotes heap storage.
    std::byte* data = nullptr;
    bool numa = false;
};

Region map_pages(std::size_t bytes, const BufferPolicy& policy, bool large) noexcept;
Region allocate_aligned(std::size_t bytes, std::size_t alignment) noexcept;
bool lock_pages(void* address, std::size_t bytes) noexcept;
void unlock_pages(void* address, std::size_t bytes) noexcept;
void free_region(void* base, std::size_t extent) noexcept;

} // namespace numa_alloc::detail
