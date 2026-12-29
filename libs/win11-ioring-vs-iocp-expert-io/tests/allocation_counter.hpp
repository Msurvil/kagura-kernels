#pragma once

#include <atomic>
#include <cstdlib>
#include <new>
#ifdef _WIN32
#include <malloc.h>
#endif

// One test translation unit. Count C++ allocations across the owner and workers.
namespace allocations {
inline std::atomic<bool> watching{};
inline std::atomic<unsigned> count{};

inline void record() noexcept {
    if (watching.load(std::memory_order_relaxed)) count.fetch_add(1, std::memory_order_relaxed);
}

inline void release_aligned(void* ptr) noexcept {
#ifdef _WIN32
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}
} // namespace allocations

void* operator new(std::size_t bytes) {
    allocations::record();
    if (auto* p = std::malloc(bytes ? bytes : 1)) return p;
    throw std::bad_alloc();
}
void* operator new[](std::size_t bytes) { return ::operator new(bytes); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { ::operator delete(p); }
void operator delete(void* p, std::size_t) noexcept { ::operator delete(p); }
void operator delete[](void* p, std::size_t) noexcept { ::operator delete(p); }

void* operator new(std::size_t bytes, std::align_val_t alignment) {
    allocations::record();
    const auto align = static_cast<std::size_t>(alignment);
#ifdef _WIN32
    if (auto* p = _aligned_malloc(bytes ? bytes : 1, align)) return p;
#else
    void* p{};
    if (posix_memalign(&p, align, bytes ? bytes : 1) == 0) return p;
#endif
    throw std::bad_alloc();
}
void* operator new[](std::size_t bytes, std::align_val_t align) {
    return ::operator new(bytes, align);
}
void operator delete(void* p, std::align_val_t) noexcept { allocations::release_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { allocations::release_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { allocations::release_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { allocations::release_aligned(p); }
