// SPDX-License-Identifier: MIT
// Count calls to replaceable C++ allocation functions in the single-threaded host tests.
#include <cstddef>
#include <cstdlib>
#include <limits>
#include <new>
#ifdef _MSC_VER
#include <malloc.h>
#endif

namespace {
std::size_t calls = 0;
}

std::size_t allocation_count() noexcept { return calls; }

void* operator new(std::size_t n) {
    ++calls;
    if (void* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
void* operator new[](std::size_t n) { return ::operator new(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

void* operator new(std::size_t n, std::align_val_t alignment) {
    ++calls;
    const auto a = static_cast<std::size_t>(alignment);
    if (n == 0) n = 1;
#ifdef _MSC_VER
    if (void* p = _aligned_malloc(n, a)) return p;
#else
    if (n > std::numeric_limits<std::size_t>::max() - (a - 1)) throw std::bad_alloc();
    if (void* p = std::aligned_alloc(a, (n + a - 1) / a * a)) return p;
#endif
    throw std::bad_alloc();
}
void* operator new[](std::size_t n, std::align_val_t a) { return ::operator new(n, a); }
void operator delete(void* p, std::align_val_t) noexcept {
#ifdef _MSC_VER
    _aligned_free(p);
#else
    std::free(p);
#endif
}
void operator delete[](void* p, std::align_val_t a) noexcept { ::operator delete(p, a); }
void operator delete(void* p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }
void operator delete[](void* p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }
