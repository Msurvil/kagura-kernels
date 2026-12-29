#include <ddr5/pin_budget.hpp>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <utility>

#if defined(_WIN32)
#include <malloc.h>
#endif

namespace {
std::atomic<std::size_t> allocations{}, frees{};

void* allocate(std::size_t size, std::size_t alignment = 0) {
    size = size == 0 ? 1 : size;
    void* p = nullptr;
    if (alignment == 0) {
        p = std::malloc(size);
    } else {
#if defined(_WIN32)
        p = _aligned_malloc(size, alignment);
#else
        if (posix_memalign(&p, alignment, size) != 0) {
            p = nullptr;
        }
#endif
    }
    if (!p) {
        throw std::bad_alloc{};
    }
    ++allocations;
    return p;
}

void deallocate(void* p, bool aligned = false) noexcept {
    if (!p) {
        return;
    }
    ++frees;
#if defined(_WIN32)
    if (aligned) {
        _aligned_free(p);
        return;
    }
#else
    (void)aligned;
#endif
    std::free(p);
}
} // namespace

void* operator new(std::size_t n) { return allocate(n); }
void* operator new[](std::size_t n) { return allocate(n); }
void* operator new(std::size_t n, std::align_val_t a) {
    return allocate(n, static_cast<std::size_t>(a));
}
void* operator new[](std::size_t n, std::align_val_t a) {
    return allocate(n, static_cast<std::size_t>(a));
}
void operator delete(void* p) noexcept { deallocate(p); }
void operator delete[](void* p) noexcept { deallocate(p); }
void operator delete(void* p, std::size_t) noexcept { deallocate(p); }
void operator delete[](void* p, std::size_t) noexcept { deallocate(p); }
void operator delete(void* p, std::align_val_t) noexcept { deallocate(p, true); }
void operator delete[](void* p, std::align_val_t) noexcept { deallocate(p, true); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { deallocate(p, true); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { deallocate(p, true); }

int main() {
    using namespace ddr5;
    const auto start_alloc = allocations.load(), start_free = frees.load();
    {
        MockProbe probe({8 * gib, 6 * gib});
        Watchdog w(probe, {0.25, 1, 0.125, std::chrono::seconds{60}});
        const auto before_alloc = allocations.load(), before_free = frees.load();
        for (int i = 0; i < 100000; ++i) {
            if (w.check(gib).tier != Tier::pinned || w.check(3 * gib).tier != Tier::pageable) {
                return 1;
            }
            auto a = w.acquire(gib);
            auto b = w.acquire(2 * gib);
            if (b.decision().tier != Tier::pageable) {
                return 1;
            }
            a.downgrade();
            b = std::move(a);
            b.reset();
            const auto s = w.stats();
            if (s.pinned_leases || s.pageable_leases || s.pinned_bytes || s.pageable_bytes) {
                return 1;
            }
        }
        if (allocations != before_alloc || frees != before_free) {
            std::fprintf(stderr, "Hot path: %zu allocations and %zu frees\n",
                         allocations - before_alloc, frees - before_free);
            return 1;
        }
    }
    const auto allocated = allocations - start_alloc;
    const auto freed = frees - start_free;
    std::printf("100000 iterations, zero hot-path allocations. Lifetime: %zu new, %zu delete\n",
                allocated, freed);
    return allocated > 0 && allocated == freed ? 0 : 1;
}
