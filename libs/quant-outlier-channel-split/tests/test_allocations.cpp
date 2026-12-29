#include "check.hpp"
#include "ocs/split.hpp"

#include <array>
#include <atomic>
#include <limits>
#include <new>

#ifdef _MSC_VER
#include <malloc.h>
#endif

namespace test {

std::atomic<std::size_t> calls{0};

void* allocate(std::size_t size) {
    calls.fetch_add(1, std::memory_order_relaxed);
    if (void* p = std::malloc(size ? size : 1)) return p;
    throw std::bad_alloc();
}

void* aligned_allocate(std::size_t size, std::align_val_t alignment) {
    calls.fetch_add(1, std::memory_order_relaxed);
    const auto a = static_cast<std::size_t>(alignment);
    if (size == 0) size = 1;
#ifdef _MSC_VER
    if (void* p = _aligned_malloc(size, a)) return p;
#else
    if (size > std::numeric_limits<std::size_t>::max() - (a - 1)) throw std::bad_alloc();
    if (void* p = std::aligned_alloc(a, (size + a - 1) / a * a)) return p;
#endif
    throw std::bad_alloc();
}

void aligned_free(void* p) noexcept {
#ifdef _MSC_VER
    _aligned_free(p);
#else
    std::free(p);
#endif
}

} // namespace test

void* operator new(std::size_t n) { return test::allocate(n); }
void* operator new[](std::size_t n) { return test::allocate(n); }
void* operator new(std::size_t n, std::align_val_t a) { return test::aligned_allocate(n, a); }
void* operator new[](std::size_t n, std::align_val_t a) { return test::aligned_allocate(n, a); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { test::aligned_free(p); }
void operator delete[](void* p, std::align_val_t) noexcept { test::aligned_free(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { test::aligned_free(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { test::aligned_free(p); }

int main() {
    constexpr std::size_t n = 11, d = 129;
    std::mt19937 rng(300);
    const auto w = test::values(rng, n * d), x = test::values(rng, d);
    const auto channels = ocs::detect_channels({w, n, d}, {.top_pct = 9});
    std::vector<float> out(channels.outlier_indices().size()), bulk(channels.bulk_indices().size());
    std::array<float, n> y{};
    CHECK(test::calls.load() > 0);
    for (auto hi : {ocs::OutlierFormat::fp16, ocs::OutlierFormat::bf16}) {
        for (auto lo : {ocs::BulkFormat::q4, ocs::BulkFormat::q2}) {
            const auto p = ocs::repack({w, n, d}, channels, {hi, lo});
            const auto before = test::calls.load();
            for (int i = 0; i < 100; ++i) {
                ocs::split_channels(channels, x, out, bulk);
                ocs::split_gemv(p, out, bulk, y);
                ocs::split_gemv(p, out, bulk, y, ocs::Kernel::scalar);
                if (ocs::avx2_available()) ocs::split_gemv(p, out, bulk, y, ocs::Kernel::avx2);
            }
            CHECK(test::calls.load() == before);
            CHECK(y[0] != 0);
        }
    }
}
