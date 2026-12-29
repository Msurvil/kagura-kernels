// SPDX-License-Identifier: MIT
#include <tier_cache/cache.hpp>

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <new>
#ifdef _MSC_VER
#include <malloc.h>
#endif

namespace {
// Each CTest case runs in its own single-threaded process.
std::size_t allocations = 0;

void* allocate(std::size_t n) {
    ++allocations;
    if (void* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}

void* allocate_aligned(std::size_t n, std::align_val_t alignment) {
    ++allocations;
    const auto a = static_cast<std::size_t>(alignment);
#ifdef _MSC_VER
    if (void* p = _aligned_malloc(n ? n : 1, a)) return p;
#else
    const auto size = n ? n : 1;
    const auto rounded = ((size + a - 1) / a) * a;
    if (rounded >= size) {
        if (void* p = std::aligned_alloc(a, rounded)) return p;
    }
#endif
    throw std::bad_alloc();
}

void free_aligned(void* p) noexcept {
#ifdef _MSC_VER
    _aligned_free(p);
#else
    std::free(p);
#endif
}
} // namespace

void* operator new(std::size_t n) { return allocate(n); }
void* operator new[](std::size_t n) { return allocate(n); }
void* operator new(std::size_t n, std::align_val_t a) { return allocate_aligned(n, a); }
void* operator new[](std::size_t n, std::align_val_t a) { return allocate_aligned(n, a); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { free_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { free_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { free_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { free_aligned(p); }

namespace {

template<class Cache>
void audit() {
    const auto before = allocations;
    Cache cache(640, 64);
    const auto start = allocations;
    if (start == before) std::abort(); // positive control
    std::size_t evictions = 0, hits = 0;
    for (unsigned i = 0; i < 100000; ++i) {
        if (i % 10000 == 0 && !cache.pin({9, i}, 10).resident()) std::abort();
        const unsigned id = (i / 3) % 150;
        const tier_cache::Key k{0, id};
        const auto result = cache.access(k, 7 + id % 6);
        hits += result.status == tier_cache::Status::hit;
        evictions += cache.evictions().size();
        if (cache.lookup(k).has_value() != result.resident()) std::abort();
    }
    const auto delta = allocations - start;
    std::printf("100000 requests, %zu hits, %zu evictions, %zu allocations\n",
                hits, evictions, delta);
    if (delta || !hits || !evictions || !cache.check_invariants()) std::abort();
}

} // namespace

void zero_allocations() {
    audit<tier_cache::HybridCache>();
    audit<tier_cache::LruCache>();
}
