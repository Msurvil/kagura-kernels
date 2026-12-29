// SPDX-License-Identifier: MIT
#include <mxfp4/mxfp4.hpp>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <new>
#if defined(_MSC_VER)
#include <malloc.h>
#endif

namespace {
std::atomic<std::size_t> allocations{0};

void* allocate(std::size_t size) {
    allocations.fetch_add(1, std::memory_order_relaxed);
    if (auto* p = std::malloc(size ? size : 1)) return p;
    throw std::bad_alloc{};
}

void* aligned_allocate(std::size_t size, std::align_val_t alignment) {
    allocations.fetch_add(1, std::memory_order_relaxed);
    const auto a = static_cast<std::size_t>(alignment);
#if defined(_MSC_VER)
    auto* p = _aligned_malloc(size ? size : 1, a);
#else
    auto* p = std::aligned_alloc(a, size ? ((size - 1) / a + 1) * a : a);
#endif
    if (p) return p;
    throw std::bad_alloc{};
}

void aligned_release(void* p) noexcept {
#if defined(_MSC_VER)
    _aligned_free(p);
#else
    std::free(p);
#endif
}
} // namespace

void* operator new(std::size_t n) { return allocate(n); }
void* operator new[](std::size_t n) { return allocate(n); }
void* operator new(std::size_t n, std::align_val_t a) { return aligned_allocate(n, a); }
void* operator new[](std::size_t n, std::align_val_t a) { return aligned_allocate(n, a); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { aligned_release(p); }
void operator delete[](void* p, std::align_val_t) noexcept { aligned_release(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { aligned_release(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { aligned_release(p); }

int main() {
    using namespace mxfp4;
    constexpr std::size_t h = 65, i = 33;
    Block gate[i * blocks(h)]{}, up[i * blocks(h)]{}, down[h * blocks(i)]{};
    for (auto& b : gate) b = Block{127, {2}};
    for (auto& b : up) b = Block{127, {2}};
    for (auto& b : down) b = Block{127, {2}};
    const Expert e{gate, up, down};
    Q8 q[blocks(h) * 8], scratch[(blocks(h) + blocks(i)) * 8];
    float x[h * 8]{1}, y[h * 8]{};
    const auto start = allocations.load();
    for (auto backend : {Backend::automatic, Backend::scalar, Backend::avx2, Backend::vnni}) {
        if (!available(backend)) continue;
        for (auto rows : {Rows::one, Rows::two}) {
            const Options o{backend, rows};
            for (std::size_t m = 1; m <= 8; ++m) {
                if (quantize(h, m, x, q) != Status::ok ||
                    project(i, h, m, gate, q, y, o) != Status::ok ||
                    fused({h, i, m}, e, x, scratch, y, o) != Status::ok ||
                    fused_q8({h, i, m}, e, q, scratch, y, o) != Status::ok || !(y[0] > 0))
                    return 2;
            }
        }
    }
    const auto calls = allocations.load() - start;
    std::printf("Heap allocations in kernel calls = %zu\n", calls);
    return calls == 0 ? 0 : 1;
}
