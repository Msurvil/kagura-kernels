// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdlib>
#include <new>

#if defined(_MSC_VER)
#include <malloc.h>
#endif

namespace allocations {

inline bool counting = false;
inline std::size_t count = 0;

inline void* allocate(std::size_t n, std::size_t alignment = 0) {
    if (counting) ++count;
    if (!n) n = 1;
    void* p = nullptr;
    if (!alignment) {
        p = std::malloc(n);
    } else {
#if defined(_MSC_VER)
        p = _aligned_malloc(n, alignment);
#else
        if (n > std::size_t(-1) - (alignment - 1)) throw std::bad_alloc{};
        p = std::aligned_alloc(alignment, (n + alignment - 1) / alignment * alignment);
#endif
    }
    if (!p) throw std::bad_alloc{};
    return p;
}

inline void free_aligned(void* p) noexcept {
#if defined(_MSC_VER)
    _aligned_free(p);
#else
    std::free(p);
#endif
}

} // namespace allocations

void* operator new(std::size_t n) { return allocations::allocate(n); }
void* operator new[](std::size_t n) { return allocations::allocate(n); }
void* operator new(std::size_t n, std::align_val_t a) {
    return allocations::allocate(n, std::size_t(a));
}
void* operator new[](std::size_t n, std::align_val_t a) {
    return allocations::allocate(n, std::size_t(a));
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { allocations::free_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { allocations::free_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { allocations::free_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { allocations::free_aligned(p); }
