#include "check.hpp"
#include "../bench/synthetic.hpp"

#include <array>
#include <atomic>
#include <cstdlib>
#include <new>

#ifdef _MSC_VER
#include <malloc.h>
#endif

namespace {

std::atomic<unsigned long long> allocations{};

void* allocate_bytes(std::size_t n, std::size_t alignment = 0) {
    allocations.fetch_add(1, std::memory_order_relaxed);
    n = n ? n : 1;
    void* p = nullptr;
    if (!alignment) {
        p = std::malloc(n);
    } else {
#ifdef _MSC_VER
        p = _aligned_malloc(n, alignment);
#else
        const auto rounded = (n + alignment - 1) & ~(alignment - 1);
        if (rounded >= n) {
            p = std::aligned_alloc(alignment, rounded);
        }
#endif
    }
    if (!p) {
        throw std::bad_alloc{};
    }
    return p;
}

void free_aligned(void* p) noexcept {
#ifdef _MSC_VER
    _aligned_free(p);
#else
    std::free(p);
#endif
}

} // namespace

void* operator new(std::size_t n) { return ::allocate_bytes(n); }
void* operator new[](std::size_t n) { return ::allocate_bytes(n); }
void* operator new(std::size_t n, std::align_val_t a) {
    return ::allocate_bytes(n, static_cast<std::size_t>(a));
}
void* operator new[](std::size_t n, std::align_val_t a) {
    return ::allocate_bytes(n, static_cast<std::size_t>(a));
}

void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { ::free_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { ::free_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { ::free_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { ::free_aligned(p); }

int main() {
    moe::Pool pool(8);
    constexpr moe::Shape shape{2, 33, 48, 3, 4};
    synthetic::Data data(shape, std::array{65u, 16u, 16u, 16u});
    moe::Projections op(shape, data.views);
    moe::RoundStats stats{};
    const auto before = allocations.load();
    test::check(before > 0);
    for (unsigned i = 0; i < 500; ++i) {
        const auto mode = i % 2 ? moe::Schedule::two_barrier : moe::Schedule::per_expert;
        pool.run(op.work(), mode, i % 4 < 2 ? &stats : nullptr);
    }
    test::check(allocations.load() == before);
}
