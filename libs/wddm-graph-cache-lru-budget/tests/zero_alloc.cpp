// SPDX-License-Identifier: MIT
#include "check.hpp"
#include "wddm/graph_cache.hpp"

#include <array>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <new>

#ifdef _WIN32
#include <malloc.h>
#endif

namespace {

std::size_t allocations{};

void* allocate(std::size_t size) {
    ++allocations;
    if (void* p = std::malloc(size ? size : 1)) {
        return p;
    }
    throw std::bad_alloc{};
}

void* allocate_aligned(std::size_t size, std::align_val_t alignment) {
    ++allocations;
    const auto align = static_cast<std::size_t>(alignment);
    size = size ? size : 1;
#ifdef _WIN32
    void* p = _aligned_malloc(size, align);
#else
    if (size > std::numeric_limits<std::size_t>::max() - (align - 1)) {
        throw std::bad_alloc{};
    }
    void* p = std::aligned_alloc(align, (size + align - 1) / align * align);
#endif
    if (!p) {
        throw std::bad_alloc{};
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

} // namespace

// Replace scalar, array and over-aligned allocation in this executable only.
// The standard nothrow forms call the corresponding throwing replacements.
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

int main() {
    constexpr std::uint32_t count = 64;
    std::array<int, count + 1> handles{};
    std::size_t releases = 0;
    const auto before = allocations;
    wddm::GraphCache cache(count, count, [](void* context, wddm::GraphHandle) noexcept {
        ++*static_cast<std::size_t*>(context);
    }, &releases);
    CHECK(allocations > before);
    const auto baseline = allocations;
    for (std::uint32_t i = 0; i < count; ++i) {
        CHECK(cache.insert({i, 128, 1, 0}, &handles[i], 1, i < 8) == wddm::InsertResult::inserted);
    }
    for (std::uint32_t i = 0; i < 100'000; ++i) {
        const auto index = (i * 17) % count;
        const wddm::GraphKey key{index, 128, 1, 0};
        CHECK(cache.lookup(key) == &handles[index]);
        CHECK(!cache.lookup({index, 128, 1, 1}));
        CHECK(cache.peek(key)->handle == &handles[index]);
        CHECK(cache.get_or_create(key, 1, []() noexcept { return nullptr; }) == &handles[index]);
    }
    CHECK(allocations == baseline);
    CHECK(cache.stats().hits == 200'000 && cache.stats().misses == 100'000);
    // Exercise free-list reuse, eviction and in-place index compaction as well.
    cache.clear();
    for (std::uint32_t i = 0; i < 10'000; ++i) {
        CHECK(cache.insert({1, 128, 1, i}, &handles[i % (count + 1)], 1)
              == wddm::InsertResult::inserted);
    }
    cache.clear();
    CHECK(releases == count + 10'000);
    CHECK(allocations == baseline);
    std::printf("300000 requests plus insertion churn, %zu allocations after setup\n",
                allocations - baseline);
}
