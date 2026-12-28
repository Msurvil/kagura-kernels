// Copyright (c) 2026 Cleanroom Contributors
// SPDX-License-Identifier: MIT
// Replace allocation functions only in the ExpertView test executable.
#include <atomic>
#include <cstdlib>
#include <limits>
#include <new>
#if defined(_MSC_VER)
#include <malloc.h>
#endif

namespace {
std::atomic<std::size_t> allocations{0};
}

std::size_t allocation_count() noexcept {
    return allocations.load(std::memory_order_relaxed);
}

void *operator new(std::size_t size) {
    allocations.fetch_add(1U, std::memory_order_relaxed);
    if (auto *p = std::malloc(size == 0U ? 1U : size)) return p;
    throw std::bad_alloc();
}

void *operator new(std::size_t size, std::align_val_t alignment) {
    allocations.fetch_add(1U, std::memory_order_relaxed);
    const auto a = static_cast<std::size_t>(alignment);
    if (size == 0U) size = 1U;
#if defined(_MSC_VER)
    if (auto *p = _aligned_malloc(size, a)) return p;
#else
    if (size <= std::numeric_limits<std::size_t>::max() - (a - 1U)) {
        if (auto *p = std::aligned_alloc(a, (size + a - 1U) / a * a)) return p;
    }
#endif
    throw std::bad_alloc();
}

void *operator new[](std::size_t size) { return ::operator new(size); }
void *operator new[](std::size_t size, std::align_val_t a) { return ::operator new(size, a); }

void operator delete(void *p) noexcept { std::free(p); }
void operator delete(void *p, std::align_val_t) noexcept {
#if defined(_MSC_VER)
    _aligned_free(p);
#else
    std::free(p);
#endif
}
void operator delete(void *p, std::size_t) noexcept { ::operator delete(p); }
void operator delete[](void *p) noexcept { ::operator delete(p); }
void operator delete[](void *p, std::size_t) noexcept { ::operator delete(p); }
void operator delete(void *p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }
void operator delete[](void *p, std::align_val_t a) noexcept { ::operator delete(p, a); }
void operator delete[](void *p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }
