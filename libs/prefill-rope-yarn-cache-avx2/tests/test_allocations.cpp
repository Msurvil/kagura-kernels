#include "check.hpp"

#include <array>
#include <new>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <malloc.h>
#endif

namespace {
std::size_t allocations = 0;
}

void* operator new(std::size_t n) {
    ++allocations;
    if (auto* p = std::malloc(n ? n : 1)) {
        return p;
    }
    throw std::bad_alloc();
}

void* operator new[](std::size_t n) {
    return ::operator new(n);
}

void* operator new(std::size_t n, std::align_val_t align) {
    ++allocations;
    const auto a = static_cast<std::size_t>(align);
#if defined(_WIN32)
    auto* p = _aligned_malloc(n ? n : 1, a);
#else
    auto* p = std::aligned_alloc(a, n ? ((n - 1) / a + 1) * a : a);
#endif
    if (p) {
        return p;
    }
    throw std::bad_alloc();
}

void* operator new[](std::size_t n, std::align_val_t align) {
    return ::operator new(n, align);
}

void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { ::operator delete(p); }
void operator delete(void* p, std::size_t) noexcept { ::operator delete(p); }
void operator delete[](void* p, std::size_t) noexcept { ::operator delete(p); }

void operator delete(void* p, std::align_val_t) noexcept {
#if defined(_WIN32)
    _aligned_free(p);
#else
    std::free(p);
#endif
}

void operator delete[](void* p, std::align_val_t align) noexcept { ::operator delete(p, align); }
void operator delete(void* p, std::size_t, std::align_val_t align) noexcept {
    ::operator delete(p, align);
}
void operator delete[](void* p, std::size_t, std::align_val_t align) noexcept {
    ::operator delete(p, align);
}

int main() {
    constexpr std::size_t dim = 130;
    constexpr std::array<std::size_t, 5> ids{33, 3, 7, 33, 14};
    const auto initial = allocations;
    const rope::Cache cache({dim, 10000, 16, 34, rope::Scaling::yarn});
    CHECK(allocations >= initial + 2);
    constexpr auto count = dim * ids.size() * 3;
    std::array<float, count> src{}, dst{};
    std::array<rope::BFloat16, count> bf_src{}, bf_dst{};
    std::array<double, count> fp64_src{}, fp64_dst{};
    for (std::size_t i = 0; i < count; ++i) {
        src[i] = static_cast<float>(i % 17) * 0.125f;
        bf_src[i] = rope::BFloat16(src[i]);
        fp64_src[i] = src[i];
    }
    const auto before = allocations;
    for (auto layout : test::layouts) {
        for (const auto batch : {rope::Batch{5, 3, layout, 29}, rope::Batch{5, 3, layout, 0, ids}}) {
            for (auto backend : {rope::Backend::automatic, rope::Backend::scalar, rope::Backend::avx2}) {
                if (backend == rope::Backend::avx2 && !rope::avx2_available()) {
                    continue;
                }
                for (int i = 0; i < 8; ++i) {
                    rope::rotate(cache, batch, src, dst, backend);
                    rope::rotate_inplace(cache, batch, dst, backend);
                    rope::rotate(cache, batch, bf_src, bf_dst, backend);
                    rope::rotate_inplace(cache, batch, bf_dst, backend);
                }
            }
            rope::rotate_reference(cache, batch, fp64_src, fp64_dst);
        }
    }
    CHECK(before == allocations);
}
