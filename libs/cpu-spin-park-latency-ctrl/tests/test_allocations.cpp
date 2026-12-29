#include "check.hpp"
#include "spin_park/controller.hpp"

#include <atomic>
#include <limits>
#include <new>

#if defined(_WIN32)
#include <malloc.h>
#endif

namespace {
std::atomic<std::size_t> allocations{};

void* allocate(std::size_t bytes, std::size_t alignment = 0) {
    allocations.fetch_add(1, std::memory_order_relaxed);
    bytes = bytes ? bytes : 1;
    void* ptr = nullptr;
    if (!alignment) {
        ptr = std::malloc(bytes);
    } else {
#if defined(_WIN32)
        ptr = _aligned_malloc(bytes, alignment);
#else
        const auto padding = (alignment - bytes % alignment) % alignment;
        if (bytes <= std::numeric_limits<std::size_t>::max() - padding) {
            ptr = std::aligned_alloc(alignment, bytes + padding);
        }
#endif
    }
    if (!ptr) {
        throw std::bad_alloc{};
    }
    return ptr;
}

void free_aligned(void* ptr) noexcept {
#if defined(_WIN32)
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}
} // namespace

void* operator new(std::size_t n) { return ::allocate(n); }
void* operator new[](std::size_t n) { return ::allocate(n); }
void* operator new(std::size_t n, std::align_val_t a) {
    return ::allocate(n, static_cast<std::size_t>(a));
}
void* operator new[](std::size_t n, std::align_val_t a) {
    return ::allocate(n, static_cast<std::size_t>(a));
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
    spin_park::AdaptiveSpinParkController pool(4);
    std::atomic<std::size_t> sum{};
    const auto work = [&](std::size_t i) { sum.fetch_add(i, std::memory_order_relaxed); };
    pool.dispatch_and_wait(4, work);
    pool.end_round();
    CHECK(test::eventually([&] { return pool.parked_workers() == 4; }));
    const auto before = allocations.load();
    CHECK(before > 0);
    for (int i = 0; i < 2048; ++i) {
        pool.dispatch_and_wait(31, work);
        pool.dispatch_and_wait(1, work);
        pool.end_round();
        if (i % 8 == 0) {
            CHECK(test::eventually([&] { return pool.parked_workers() == 4; }));
        }
    }
    CHECK(allocations.load() == before);
    CHECK(sum.load() == 6 + 2048 * 465);
}
