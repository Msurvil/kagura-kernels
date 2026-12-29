// SPDX-License-Identifier: MIT
#include <adl/task_steal.hpp>

#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <new>

#ifdef _MSC_VER
#include <malloc.h>
#endif

namespace {
constinit std::atomic<std::size_t> calls{0};

void* allocate(std::size_t size, std::size_t alignment = 0) {
    calls.fetch_add(1, std::memory_order_relaxed);
    if (size == 0) size = 1;
    void* p = nullptr;
    if (alignment == 0) {
        p = std::malloc(size);
    } else {
#ifdef _MSC_VER
        p = _aligned_malloc(size, alignment);
#else
        if (size > std::numeric_limits<std::size_t>::max() - (alignment - 1)) throw std::bad_alloc();
        p = std::aligned_alloc(alignment, (size + alignment - 1) & ~(alignment - 1));
#endif
    }
    if (!p) throw std::bad_alloc();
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

using Size = std::size_t;
using Align = std::align_val_t;
using NoThrow = const std::nothrow_t&;

void* operator new(Size n) { return allocate(n); }
void* operator new[](Size n) { return allocate(n); }
void* operator new(Size n, Align a) { return allocate(n, static_cast<Size>(a)); }
void* operator new[](Size n, Align a) { return allocate(n, static_cast<Size>(a)); }
void* operator new(Size n, NoThrow) noexcept {
    try { return ::operator new(n); } catch (...) { return nullptr; }
}
void* operator new[](Size n, NoThrow) noexcept {
    try { return ::operator new[](n); } catch (...) { return nullptr; }
}
void* operator new(Size n, Align a, NoThrow) noexcept {
    try { return ::operator new(n, a); } catch (...) { return nullptr; }
}
void* operator new[](Size n, Align a, NoThrow) noexcept {
    try { return ::operator new[](n, a); } catch (...) { return nullptr; }
}

void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, Size) noexcept { std::free(p); }
void operator delete[](void* p, Size) noexcept { std::free(p); }
void operator delete(void* p, NoThrow) noexcept { std::free(p); }
void operator delete[](void* p, NoThrow) noexcept { std::free(p); }
void operator delete(void* p, Align) noexcept { free_aligned(p); }
void operator delete[](void* p, Align) noexcept { free_aligned(p); }
void operator delete(void* p, Size, Align) noexcept { free_aligned(p); }
void operator delete[](void* p, Size, Align) noexcept { free_aligned(p); }
void operator delete(void* p, Align, NoThrow) noexcept { free_aligned(p); }
void operator delete[](void* p, Align, NoThrow) noexcept { free_aligned(p); }

int main() {
    using namespace adl;
    constexpr auto p = Core::performance, e = Core::efficiency;
    const auto before = calls.load();
    Scheduler s(std::array{p, p, e, e}, {.max_experts = 5});
    const auto baseline = calls.load();
    if (baseline == before) return 2; // verify that the audit intercepts pool construction

    const std::array experts{Expert{13}, Expert{0}, Expert{2, 55}, Expert{75}, Expert{302}};
    std::array<std::uint32_t, 392> output{};
    for (std::uint32_t i = 1; i <= 1000; ++i) {
        for (const auto policy : {Policy::weighted_steal, Policy::weighted_static, Policy::uniform_static}) {
            s.dispatch(experts, i % 31 + 1, [&](std::size_t, Tile tile) noexcept {
                output[tile.index] = i;
            }, policy);
            if (output[0] != i || s.stats(3).end == 0) return 3;
        }
    }
    const auto delta = calls.load() - baseline;
    std::printf("3000 dispatches, %zu global C++ allocations\n", delta);
    return delta != 0;
}
