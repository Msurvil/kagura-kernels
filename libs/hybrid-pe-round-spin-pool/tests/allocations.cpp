// SPDX-License-Identifier: MIT
#include "hybrid/round_pool.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <new>

#ifdef _WIN32
#include <malloc.h>
#endif

namespace {
std::atomic<std::size_t> allocations{0};

void* allocate(std::size_t size, std::size_t alignment = 0) {
    allocations.fetch_add(1, std::memory_order_relaxed);
    size = size ? size : 1;
    void* p = nullptr;
    if (!alignment) {
        p = std::malloc(size);
    } else {
#ifdef _WIN32
        p = _aligned_malloc(size, alignment);
#else
        if (size <= std::numeric_limits<std::size_t>::max() - alignment + 1) {
            p = std::aligned_alloc(alignment, (size + alignment - 1) / alignment * alignment);
        }
#endif
    }
    if (!p) {
        throw std::bad_alloc();
    }
    return p;
}

void free_aligned(void* p) noexcept {
#ifdef _WIN32
    _aligned_free(p);
#else
    std::free(p);
#endif
}
}  // namespace

void* operator new(std::size_t n) { return allocate(n); }
void* operator new[](std::size_t n) { return allocate(n); }
void* operator new(std::size_t n, std::align_val_t a) { return allocate(n, std::size_t(a)); }
void* operator new[](std::size_t n, std::align_val_t a) { return allocate(n, std::size_t(a)); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { free_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { free_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { free_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { free_aligned(p); }

int main() {
    hybrid::RoundPool pool(3);
    std::atomic<unsigned> hits{0};
    auto dispatch = [&] {
        pool.dispatch_sync(101, [&](std::size_t) { ++hits; });
        pool.parallel_for(0, 75, 4, [&](std::size_t) { ++hits; });
    };
    const auto before = allocations.load();
    for (unsigned i = 0; i < 100; ++i) {
        dispatch();
        hybrid::ScopedRoundGuard round(pool);
        for (unsigned j = 0; j < 10; ++j) {
            dispatch();
        }
    }
    const auto delta = allocations.load() - before;
    std::printf("%zu allocations in 2200 dispatches including 100 round boundaries\n", delta);
    return delta == 0 && hits == 1100 * 176 ? 0 : 1;
}
