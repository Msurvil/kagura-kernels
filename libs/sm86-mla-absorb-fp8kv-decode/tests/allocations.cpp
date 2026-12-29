// SPDX-License-Identifier: MIT
#include <cstdlib>
#include <limits>
#include <new>
#ifdef _MSC_VER
#include <malloc.h>
#endif

namespace {
std::size_t allocations = 0;
}
std::size_t allocation_count() noexcept { return allocations; }

void* operator new(std::size_t bytes) {
    ++allocations;
    if (void* ptr = std::malloc(bytes ? bytes : 1)) return ptr;
    throw std::bad_alloc{};
}
void* operator new[](std::size_t bytes) { return ::operator new(bytes); }
void operator delete(void* ptr) noexcept { std::free(ptr); }
void operator delete[](void* ptr) noexcept { ::operator delete(ptr); }
void operator delete(void* ptr, std::size_t) noexcept { ::operator delete(ptr); }
void operator delete[](void* ptr, std::size_t) noexcept { ::operator delete(ptr); }

void* operator new(std::size_t bytes, std::align_val_t align) {
    ++allocations;
    const auto a = static_cast<std::size_t>(align);
    if (!bytes) bytes = 1;
#ifdef _MSC_VER
    void* ptr = _aligned_malloc(bytes, a);
#else
    if (bytes > std::numeric_limits<std::size_t>::max() - a) throw std::bad_alloc{};
    void* ptr = std::aligned_alloc(a, ((bytes + a - 1) / a) * a);
#endif
    if (ptr) return ptr;
    throw std::bad_alloc{};
}
void* operator new[](std::size_t n, std::align_val_t a) { return ::operator new(n, a); }
void operator delete(void* ptr, std::align_val_t) noexcept {
#ifdef _MSC_VER
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}
void operator delete[](void* ptr, std::align_val_t a) noexcept { ::operator delete(ptr, a); }
void operator delete(void* ptr, std::size_t, std::align_val_t a) noexcept { ::operator delete(ptr, a); }
void operator delete[](void* ptr, std::size_t, std::align_val_t a) noexcept { ::operator delete(ptr, a); }
