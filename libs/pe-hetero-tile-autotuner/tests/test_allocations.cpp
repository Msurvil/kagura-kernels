#include "check.hpp"
#include "pe_tile/calibrator.hpp"
#include "pe_tile/gemv.hpp"

#include <array>
#include <atomic>
#include <cstdlib>
#include <limits>
#include <new>

#ifdef _WIN32
#include <malloc.h>
#endif

namespace test {

std::atomic<std::size_t> allocations{0};

void* counted(void* ptr) {
    if (!ptr) {
        throw std::bad_alloc();
    }
    allocations.fetch_add(1, std::memory_order_relaxed);
    return ptr;
}

void release_aligned(void* ptr) noexcept {
#ifdef _WIN32
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

} // namespace test

void* operator new(std::size_t n) {
    return test::counted(std::malloc(n == 0 ? 1 : n));
}
void* operator new[](std::size_t n) { return ::operator new(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

void* operator new(std::size_t n, std::align_val_t alignment) {
    const auto a = static_cast<std::size_t>(alignment);
    n = n == 0 ? 1 : n;
#ifdef _WIN32
    return test::counted(_aligned_malloc(n, a));
#else
    if (n > std::numeric_limits<std::size_t>::max() - (a - 1)) {
        throw std::bad_alloc();
    }
    return test::counted(std::aligned_alloc(a, ((n + a - 1) / a) * a));
#endif
}
void* operator new[](std::size_t n, std::align_val_t a) { return ::operator new(n, a); }
void operator delete(void* p, std::align_val_t) noexcept { test::release_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { test::release_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { test::release_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { test::release_aligned(p); }

int main() {
    std::array<pe_tile::WorkerCalibrator, 4> workers{};
    std::array<std::size_t, 4> slots{};
    std::array<float, 32 * 64> matrix{};
    std::array<float, 64> x{};
    std::array<float, 32> y{};
    const auto before = test::allocations.load();
    const auto kernel = pe_tile::select_gemv();
    for (std::size_t i = 0; i < workers.size(); ++i) {
        CHECK(workers[i].probe() > 0.0);
    }
    for (std::size_t round = 0; round < 500; ++round) {
        for (std::size_t i = 0; i < workers.size(); ++i) {
            CHECK(workers[i].observe(32, i % 2 == 0 ? 2.0 : 1.0));
        }
        const auto team = pe_tile::classify(workers, slots);
        pe_tile::HeteroTileSplitter plan(5123, 16, team);
        std::size_t total = 0;
        for (const auto slot : slots) {
            total += plan.static_tile(slot).rows;
        }
        CHECK(total == 5123);
        plan.reset();
        total = 0;
        for (std::size_t k = 0; total < 5123; ++k) {
            total += plan.claim(slots[k % slots.size()]).rows;
        }
        CHECK(total == 5123);
        kernel(matrix.data(), x.data(), y.data(), 32, 64);
    }
    CHECK(test::allocations.load() == before);
}
