// SPDX-License-Identifier: MIT
#include <cstdlib>
#include <new>
#ifdef _WIN32
#include <malloc.h>
#endif

// Count on the submitting thread only. Don't include OS/worker startup or
// test diagnostics, and cover over-aligned allocations as well.
namespace audit {
thread_local std::size_t count = 0;
void reset() noexcept { count = 0; }
std::size_t allocations() noexcept { return count; }
} // namespace audit

void* operator new(std::size_t size) {
    ++audit::count;
    if (auto* p = std::malloc(size ? size : 1)) return p;
    throw std::bad_alloc();
}
void* operator new[](std::size_t size) { return ::operator new(size); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { ::operator delete(p); }
void operator delete(void* p, std::size_t) noexcept { ::operator delete(p); }
void operator delete[](void* p, std::size_t) noexcept { ::operator delete(p); }

void* operator new(std::size_t size, std::align_val_t alignment) {
    ++audit::count;
    const auto a = static_cast<std::size_t>(alignment);
#ifdef _WIN32
    if (auto* p = _aligned_malloc(size ? size : 1, a)) return p;
#else
    void* p = nullptr;
    if (posix_memalign(&p, a, size ? size : 1) == 0) return p;
#endif
    throw std::bad_alloc();
}
void* operator new[](std::size_t size, std::align_val_t a) { return ::operator new(size, a); }
void operator delete(void* p, std::align_val_t) noexcept {
#ifdef _WIN32
    _aligned_free(p);
#else
    std::free(p);
#endif
}
void operator delete[](void* p, std::align_val_t a) noexcept { ::operator delete(p, a); }
void operator delete(void* p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }
void operator delete[](void* p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }
