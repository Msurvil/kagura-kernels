// SPDX-License-Identifier: MIT
#include <atomic>
#include <cstdlib>
#include <limits>
#include <new>
#ifdef _MSC_VER
#include <malloc.h>
#endif

namespace {
std::atomic<std::size_t> calls{0};

void* allocate(std::size_t size, std::size_t alignment = 0) {
    calls.fetch_add(1, std::memory_order_relaxed);
    if (!size)
        size = 1;
    void* ptr = nullptr;
    if (!alignment) {
        ptr = std::malloc(size);
    } else {
#ifdef _MSC_VER
        ptr = _aligned_malloc(size, alignment);
#else
        const auto extra = alignment - 1;
        if (size > (std::numeric_limits<std::size_t>::max)() - extra)
            throw std::bad_alloc{};
        ptr = std::aligned_alloc(alignment, (size + extra) & ~extra);
#endif
    }
    if (!ptr)
        throw std::bad_alloc{};
    return ptr;
}

void free_aligned(void* ptr) noexcept {
#ifdef _MSC_VER
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}
} // namespace

std::size_t allocation_count() noexcept { return calls.load(std::memory_order_relaxed); }

void* operator new(std::size_t size) { return allocate(size); }
void* operator new[](std::size_t size) { return allocate(size); }
void operator delete(void* ptr) noexcept { std::free(ptr); }
void operator delete[](void* ptr) noexcept { std::free(ptr); }
void operator delete(void* ptr, std::size_t) noexcept { std::free(ptr); }
void operator delete[](void* ptr, std::size_t) noexcept { std::free(ptr); }

void* operator new(std::size_t size, std::align_val_t a) {
    return allocate(size, static_cast<std::size_t>(a));
}
void* operator new[](std::size_t size, std::align_val_t a) {
    return allocate(size, static_cast<std::size_t>(a));
}
void operator delete(void* ptr, std::align_val_t) noexcept { free_aligned(ptr); }
void operator delete[](void* ptr, std::align_val_t) noexcept { free_aligned(ptr); }
void operator delete(void* ptr, std::size_t, std::align_val_t) noexcept { free_aligned(ptr); }
void operator delete[](void* ptr, std::size_t, std::align_val_t) noexcept { free_aligned(ptr); }
