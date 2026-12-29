#include "support.hpp"

#include <array>
#include <limits>
#include <new>

#ifdef _WIN32
#include <malloc.h>
#endif

namespace test {

std::size_t allocations = 0;

void* allocate(std::size_t size) {
    ++allocations;
    if (auto* p = std::malloc(size ? size : 1)) return p;
    throw std::bad_alloc{};
}

void* aligned_allocate(std::size_t size, std::align_val_t alignment) {
    ++allocations;
    const auto a = static_cast<std::size_t>(alignment);
    if (size == 0) size = 1;
#ifdef _WIN32
    auto* p = _aligned_malloc(size, a);
#else
    if (size > std::numeric_limits<std::size_t>::max() - (a - 1)) throw std::bad_alloc{};
    auto* p = std::aligned_alloc(a, ((size + a - 1) / a) * a);
#endif
    if (p) return p;
    throw std::bad_alloc{};
}

void aligned_free(void* p) noexcept {
#ifdef _WIN32
    _aligned_free(p);
#else
    std::free(p);
#endif
}

}  // namespace test

void* operator new(std::size_t n) { return test::allocate(n); }
void* operator new[](std::size_t n) { return test::allocate(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

void* operator new(std::size_t n, std::align_val_t a) { return test::aligned_allocate(n, a); }
void* operator new[](std::size_t n, std::align_val_t a) { return test::aligned_allocate(n, a); }
void operator delete(void* p, std::align_val_t) noexcept { test::aligned_free(p); }
void operator delete[](void* p, std::align_val_t) noexcept { test::aligned_free(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { test::aligned_free(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { test::aligned_free(p); }

int main() {
    const auto initial = test::allocations;
    hot_lfu::Cache cache({128, 16, 32, 127});
    const auto baseline = test::allocations;
    CHECK(baseline > initial);
    for (int i = 0; i < 16; ++i) CHECK(cache.seed(i, i < 2) == i);

    std::array<int, 32> ids{};
    std::array<int, 32> out{};
    std::array<hot_lfu::Candidate, 16> candidates{};
    for (int batch = 0; batch < 4096; ++batch) {
        for (int i = 0; i < 32; ++i) ids[i] = (batch * 7 + i % 16) % 128;
        const auto n = cache.probe_batch(ids, out, candidates);
        for (std::size_t i = 0; i < n; ++i) (void)cache.promote(candidates[i].expert);
    }
    const auto stats = cache.telemetry();
    CHECK(stats.gpu_hits && stats.cpu_misses && stats.evictions && stats.ghost_rejections);
    CHECK(cache.check_invariants());
    CHECK(test::allocations == baseline);
}
