#include "draft_kl/guard.hpp"
#include "test_support.hpp"

#include <array>
#include <atomic>
#include <cstdlib>
#include <new>
#ifdef _WIN32
#include <malloc.h>
#endif

namespace test {

constinit std::atomic<std::size_t> allocations{0};

void* allocate(std::size_t size) {
    test::allocations.fetch_add(1, std::memory_order_relaxed);
    if (void* p = std::malloc(size == 0 ? 1 : size)) {
        return p;
    }
    throw std::bad_alloc{};
}

void* allocate_aligned(std::size_t size, std::align_val_t value) {
    test::allocations.fetch_add(1, std::memory_order_relaxed);
    const auto alignment = static_cast<std::size_t>(value);
    size = size == 0 ? 1 : size;
#ifdef _WIN32
    void* p = _aligned_malloc(size, alignment);
#else
    if (size > (std::numeric_limits<std::size_t>::max)() - (alignment - 1)) {
        throw std::bad_alloc{};
    }
    void* p = std::aligned_alloc(alignment, (size + alignment - 1) / alignment * alignment);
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

}  // namespace test

void* operator new(std::size_t n) { return test::allocate(n); }
void* operator new[](std::size_t n) { return test::allocate(n); }
void* operator new(std::size_t n, std::align_val_t a) { return test::allocate_aligned(n, a); }
void* operator new[](std::size_t n, std::align_val_t a) { return test::allocate_aligned(n, a); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { test::free_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { test::free_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { test::free_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { test::free_aligned(p); }

int main() {
    std::array<draft_kl::TokenProbability, 64> a{}, b{};
    std::array<double, 64> p{}, q{};
    for (std::size_t i = 0; i < p.size(); ++i) {
        p[i] = 1.0 / 64.0;
        q[i] = (i % 2 == 0 ? 0.9 : 1.1) / 64.0;
        a[i] = {static_cast<std::uint32_t>(i), p[i]};
        b[63 - i] = {static_cast<std::uint32_t>(i), q[i]};
    }
    draft_kl::DriftGuard guard;
    const auto before = test::allocations.load();
    for (int i = 0; i < 10000; ++i) {
        guard.update(draft_kl::measure_dense(p, q));
        guard.update(draft_kl::measure_top_k(a, b));
        CHECK(guard.monitor().window().mean_kl > 0.0);
    }
    CHECK(guard.monitor().lifetime().count == 20000);
    q[0] = std::numeric_limits<double>::quiet_NaN();
    guard.update(draft_kl::measure_dense(p, q));
    CHECK(!guard.drafting_enabled());
    for (int i = 0; i < 8; ++i) {
        guard.skip_round();
    }
    CHECK(guard.probe_due());
    for (int i = 0; i < 3; ++i) {
        guard.update(draft_kl::measure_top_k(a, b));
    }
    CHECK(guard.drafting_enabled());
    guard.reset();
    CHECK(test::allocations.load() == before);
}
