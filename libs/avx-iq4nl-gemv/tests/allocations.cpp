// SPDX-License-Identifier: MIT
#include <cstddef>
#include <cstdlib>
#include <new>

#if defined(_WIN32)
#include <malloc.h>
#endif

// Test executable only. The allocation check runs in a single thread.
namespace {
std::size_t calls = 0;
}

std::size_t allocation_count() noexcept {
    return calls;
}

void* operator new(std::size_t size) {
    ++calls;
    if (void* p = std::malloc(size ? size : 1)) {
        return p;
    }
    throw std::bad_alloc{};
}

void* operator new[](std::size_t n) { return ::operator new(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { ::operator delete(p); }
void operator delete(void* p, std::size_t) noexcept { ::operator delete(p); }
void operator delete[](void* p, std::size_t) noexcept { ::operator delete(p); }

void* operator new(std::size_t size, std::align_val_t align) {
    ++calls;
    const auto a = static_cast<std::size_t>(align);
#if defined(_WIN32)
    void* p = _aligned_malloc(size ? size : 1, a);
#else
    const auto rounded = size ? (size + a - 1) / a * a : a;
    void* p = rounded < size ? nullptr : std::aligned_alloc(a, rounded);
#endif
    if (!p) {
        throw std::bad_alloc{};
    }
    return p;
}

void* operator new[](std::size_t n, std::align_val_t a) { return ::operator new(n, a); }
void operator delete(void* p, std::align_val_t) noexcept {
#if defined(_WIN32)
    _aligned_free(p);
#else
    std::free(p);
#endif
}
void operator delete[](void* p, std::align_val_t a) noexcept { ::operator delete(p, a); }
void operator delete(void* p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }
void operator delete[](void* p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }
