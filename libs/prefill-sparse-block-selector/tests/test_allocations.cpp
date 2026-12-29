#include "test.hpp"

#include <new>
#ifdef _MSC_VER
#include <malloc.h>
#endif

namespace test {

std::size_t allocations = 0;

void* allocate(std::size_t n) {
    ++allocations;
    if (auto* p = std::malloc(n == 0 ? 1 : n)) {
        return p;
    }
    throw std::bad_alloc{};
}

void* aligned(std::size_t n, std::align_val_t alignment) {
    ++allocations;
    const auto a = static_cast<std::size_t>(alignment);
    n = std::max(n, a);
#ifdef _MSC_VER
    auto* p = _aligned_malloc(n, a);
#else
    auto* p = std::aligned_alloc(a, ((n - 1) / a + 1) * a);
#endif
    if (p) {
        return p;
    }
    throw std::bad_alloc{};
}

void release(void* p) noexcept {
#ifdef _MSC_VER
    _aligned_free(p);
#else
    std::free(p);
#endif
}

} // namespace test

void* operator new(std::size_t n) { return test::allocate(n); }
void* operator new[](std::size_t n) { return test::allocate(n); }
void* operator new(std::size_t n, std::align_val_t a) { return test::aligned(n, a); }
void* operator new[](std::size_t n, std::align_val_t a) { return test::aligned(n, a); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { test::release(p); }
void operator delete[](void* p, std::align_val_t) noexcept { test::release(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { test::release(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { test::release(p); }

int main() {
    prefill::Selector index(128, 2, 4096);
    std::array<float, 128> key{};
    std::array<double, 2048> fp64{};
    std::array<float, 2048> fp32{};
    const auto before = test::allocations;
    CHECK(before != 0);
    for (int t = 0; t < 4096; ++t) {
        key[t % key.size()] = static_cast<float>(t);
        index.append(key);
    }
    for (auto mode : {prefill::Score::upper, prefill::Score::centroid}) {
        for (auto backend : test::backends()) {
            index.score_blocks(key, fp64, mode, backend);
            index.score_blocks(key, fp32, mode, backend);
            for (std::size_t k : {0, 1, 32, 2040, 4096}) {
                const auto ids = index.select_blocks(4095, key, k, 2, 6, mode, backend);
                CHECK(ids.size() == std::min<std::size_t>(k + 8, 2047));
            }
        }
    }
    CHECK(test::allocations == before);
}
