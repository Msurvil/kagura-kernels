#include "check.hpp"
#include "wave_split/latency.hpp"

#include <cstddef>
#include <cstdlib>
#include <new>

#ifdef _MSC_VER
#include <malloc.h>
#endif

using namespace test;

static std::size_t allocations = 0;

void* operator new(std::size_t bytes) {
    ++allocations;
    if (auto* ptr = std::malloc(bytes ? bytes : 1)) {
        return ptr;
    }
    throw std::bad_alloc{};
}

void* operator new[](std::size_t bytes) { return ::operator new(bytes); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { ::operator delete(p); }
void operator delete(void* p, std::size_t) noexcept { ::operator delete(p); }
void operator delete[](void* p, std::size_t) noexcept { ::operator delete(p); }

void* operator new(std::size_t bytes, std::align_val_t alignment) {
    ++allocations;
    const auto size = bytes ? bytes : 1;
    const auto align = static_cast<std::size_t>(alignment);
#ifdef _MSC_VER
    auto* p = _aligned_malloc(size, align);
#else
    auto* p = std::aligned_alloc(align, ((size - 1) / align + 1) * align);
#endif
    if (p) {
        return p;
    }
    throw std::bad_alloc{};
}

void* operator new[](std::size_t size, std::align_val_t a) { return ::operator new(size, a); }
void operator delete(void* p, std::align_val_t) noexcept {
#ifdef _MSC_VER
    _aligned_free(p);
#else
    std::free(p);
#endif
}
void operator delete[](void* p, std::align_val_t a) noexcept { ::operator delete(p, a); }
void operator delete(void* p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }
void operator delete[](void* p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }

int main() {
    const auto before = allocations;
    Planner planner;
    std::array<ExpertId, 256> routes;
    const ExpertId hot[]{3, 12, 21, 30, 39};
    const Batch batch{routes, 8, 32, hot};
    std::size_t loads = 0;
    for (unsigned i = 1; i <= 32; ++i) {
        for (unsigned j = 0; j < routes.size(); ++j) {
            routes[j] = (j + i) % 143;
        }
        for (const auto algorithm : algorithms) {
            const auto plan = planner.split(batch, i, algorithm);
            const auto cost = estimate_layer(plan);
            CHECK(cost.has_value() && cost->total_ns > 0);
            loads += plan.fetches;
        }
    }
    CHECK(loads > 0);
    CHECK(allocations == before);
}
