// SPDX-License-Identifier: MIT
#include <lmhead/lmhead.hpp>

#include <atomic>
#include <cstdlib>
#include <new>
#include <vector>
#ifdef _WIN32
#include <malloc.h>
#endif

namespace {
std::atomic<std::size_t> allocations{0};

void* allocate(std::size_t n, std::size_t alignment = 0) {
    ++allocations;
    if (n == 0) n = 1;
    void* p;
    if (alignment == 0) p = std::malloc(n);
#ifdef _WIN32
    else p = _aligned_malloc(n, alignment);
#else
    else p = std::aligned_alloc(alignment, (n + alignment - 1) / alignment * alignment);
#endif
    if (!p) throw std::bad_alloc();
    return p;
}
void free_aligned(void* p) {
#ifdef _WIN32
    _aligned_free(p);
#else
    std::free(p);
#endif
}
} // namespace

void* operator new(std::size_t n) { return allocate(n); }
void* operator new[](std::size_t n) { return allocate(n); }
void* operator new(std::size_t n, std::align_val_t a) { return allocate(n, std::size_t(a)); }
void* operator new[](std::size_t n, std::align_val_t a) { return allocate(n, std::size_t(a)); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { free_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { free_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { free_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { free_aligned(p); }

bool allocation_audit() {
    using namespace lmhead;
    Projector engine(4);
    std::vector<Q8_0> q(199 * blocks_per_row), packed(max_batch * blocks_per_row);
    std::vector<BF16> bf(199 * hidden_size);
    std::vector<float> x(max_batch * hidden_size, 1);
    std::array<Result, max_batch> y{};
    const auto before = allocations.load();
    for (std::size_t m = 1; m <= max_batch; ++m) {
        const auto rows = std::span(y).first(m);
        const auto states = std::span(x).first(m * hidden_size);
        if (engine.project(q, states, rows) != Status::ok ||
            engine.project(q, std::span(packed).first(m * blocks_per_row), rows) != Status::ok ||
            engine.project(bf, states, rows) != Status::ok) return false;
    }
    return allocations.load() == before;
}
