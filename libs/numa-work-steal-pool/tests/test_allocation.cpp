// SPDX-License-Identifier: MIT
#include "check.hpp"
#include "numa_work_steal_pool/work_steal_pool.hpp"

#include <atomic>
#include <cstddef>
#include <cstdlib>
#include <functional>
#include <new>
#ifdef _MSC_VER
#include <malloc.h>
#endif

static std::atomic<std::size_t> allocations{0};

void* operator new(std::size_t n) {
    ++allocations;
    if (void* p = std::malloc(n ? n : 1)) {
        return p;
    }
    throw std::bad_alloc{};
}

void* operator new[](std::size_t n) { return ::operator new(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { ::operator delete(p); }
void operator delete(void* p, std::size_t) noexcept { ::operator delete(p); }
void operator delete[](void* p, std::size_t) noexcept { ::operator delete(p); }

void* operator new(std::size_t n, std::align_val_t alignment) {
    ++allocations;
    const auto a = static_cast<std::size_t>(alignment);
    n = n ? n : 1;
#ifdef _MSC_VER
    void* p = _aligned_malloc(n, a);
#else
    const auto rounded = (n + a - 1) & ~(a - 1);
    void* p = rounded >= n ? std::aligned_alloc(a, rounded) : nullptr;
#endif
    if (p) {
        return p;
    }
    throw std::bad_alloc{};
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

int main() {
    numa::WorkStealPool pool(3, 128);
    using Index = std::size_t;
    Index totals[32]{};
    const auto before = allocations.load();
    for (Index iteration = 0; iteration < 100; ++iteration) {
        pool.parallel_for(0, 32, 1, [&](Index i) {
            totals[i] = pool.parallel_reduce(1, 65, 2, i, [](Index j) { return j; },
                                             std::plus<>{});
        });
        for (Index i = 0; i < 32; ++i) {
            CHECK(totals[i] == 2080 + i);
        }
    }
    CHECK(allocations.load() == before);
}
