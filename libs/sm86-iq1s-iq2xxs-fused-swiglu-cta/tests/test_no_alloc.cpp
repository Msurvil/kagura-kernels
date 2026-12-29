// SPDX-License-Identifier: MIT
#include "fixture.hpp"

#include <cstdlib>
#include <new>
#ifdef _MSC_VER
#include <malloc.h>
#endif

namespace {
std::size_t allocations = 0;
void* allocate(std::size_t n, std::size_t alignment = 0) {
    ++allocations;
    if (!n) n = 1;
    void* p;
    if (!alignment) {
        p = std::malloc(n);
    } else {
#ifdef _MSC_VER
        p = _aligned_malloc(n, alignment);
#else
        p = std::aligned_alloc(alignment, (n + alignment - 1) / alignment * alignment);
#endif
    }
    if (!p) throw std::bad_alloc();
    return p;
}
void release_aligned(void* p) noexcept {
#ifdef _MSC_VER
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
void operator delete(void* p, std::align_val_t) noexcept { release_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { release_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { release_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { release_aligned(p); }

int main() {
    namespace fs = fused_swiglu;
    constexpr fs::Shape s{256, 256, 8};
    fixtures::Data data(s);
    std::vector<float> inter(s.inter_size()), one(s.io_size()), two(s.io_size());
    const auto before = allocations;
    fs::LruEntry lru[2];
    fs::DualSlotTable table(1, lru);
    if (!table.acquire(77)) return 1;
    const auto plan = data.plan(s, fixtures::Routing::mixed);
    if (!fs::fused(plan, data.x, one) || !fs::unfused(plan, data.x, inter, two)) return 1;
    return allocations == before && one == two ? 0 : 1;
}
